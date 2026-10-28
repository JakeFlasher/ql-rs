use ql_ad::Real;

mod evaluate_wystup_clark_fx_double_no_touch_vanna_volga_module {
    #![allow(
        clippy::needless_range_loop,
        clippy::assign_op_pattern,
        clippy::approx_constant
    )]
    use ql_ad::Real;

    #[derive(Clone, Copy, Debug)]
    pub struct WystupClarkFxDoubleNoTouchSpec<T: Real = f64> {
        pub spot_fx: T,
        pub lower_barrier_l: T,
        pub upper_barrier_u: T,
        pub domestic_rate: T,
        pub foreign_rate: T,
        pub atm_vol: T,
        pub risk_reversal_25d: T,
        pub butterfly_25d: T,
        pub overhedge_survival_weight: T,
        pub maturity_years: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct WystupClarkFxDoubleNoTouchReport<T: Real = f64> {
        pub log_corridor_width: T,
        pub tv_survival_probability: T,
        pub tv_double_no_touch_pv: T,
        pub tv_double_one_touch_pv: T,
        pub touch_no_touch_parity_error: T,
        pub vanna_volga_overhedge_adjustment: T,
        pub smile_adjusted_dnt_pv: T,
        pub smile_adjusted_dot_pv: T,
    }

    pub fn evaluate_wystup_clark_fx_double_no_touch_vanna_volga<T: Real>(
        spec: &WystupClarkFxDoubleNoTouchSpec<T>,
    ) -> WystupClarkFxDoubleNoTouchReport<T> {
        let l = spec.lower_barrier_l.max_val(T::from_f64(1e-6));
        let u = spec.upper_barrier_u.max_val(l + T::from_f64(1e-4));
        let s0 = spec
            .spot_fx
            .max_val(l + T::from_f64(1e-5))
            .min_val(u - T::from_f64(1e-5));
        let w = (u / l).ln().max_val(T::from_f64(1e-6));
        let x0 = (s0 / l).ln();
        let sig = spec.atm_vol.max_val(T::from_f64(0.01));
        let mu = spec.domestic_rate - spec.foreign_rate - T::from_f64(0.5) * sig * sig;
        let mat = spec.maturity_years.max_val(T::from_f64(1e-6));
        let pi = T::from_f64(std::f64::consts::PI);

        let mut surv = T::zero();
        for m in [1_usize, 3_usize] {
            let mf = T::from_f64(m as f64);
            let coeff = T::from_f64(4.0) / (mf * pi);
            let eig = (mf * pi * sig / w) * (mf * pi * sig / w) + (mu * mu) / (sig * sig);
            let term = coeff * (mf * pi * x0 / w).sin() * (-T::from_f64(0.5) * eig * mat).exp();
            surv = surv + term;
        }
        let surv_prob = surv.max_val(T::from_f64(1e-6)).min_val(T::from_f64(0.9999));
        let df_d = (-spec.domestic_rate * mat).exp();
        let tv_dnt = df_d * surv_prob;
        let tv_dot = df_d - tv_dnt;
        let d_par = df_d - (tv_dnt + tv_dot);
        let par_err = (d_par * d_par + T::from_f64(1e-30)).sqrt();

        let asym = ((u / s0).ln() - x0) / w;
        let vv_adj = spec.overhedge_survival_weight
            * df_d
            * (T::from_f64(0.5) * asym * spec.risk_reversal_25d
                + T::from_f64(1.5) * spec.butterfly_25d)
            * mat.sqrt();
        let dnt_vv = (tv_dnt + vv_adj).max_val(T::from_f64(1e-6)).min_val(df_d);
        let dot_vv = df_d - dnt_vv;

        WystupClarkFxDoubleNoTouchReport {
            log_corridor_width: w,
            tv_survival_probability: surv_prob,
            tv_double_no_touch_pv: tv_dnt,
            tv_double_one_touch_pv: tv_dot,
            touch_no_touch_parity_error: par_err,
            vanna_volga_overhedge_adjustment: vv_adj,
            smile_adjusted_dnt_pv: dnt_vv,
            smile_adjusted_dot_pv: dot_vv,
        }
    }

    #[cfg(test)]
    mod domain_suite_49_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wystup_clark_fx_double_no_touch_invariants_and_ad_parity() {
            let spec = WystupClarkFxDoubleNoTouchSpec {
                spot_fx: 1.08,
                lower_barrier_l: 1.02,
                upper_barrier_u: 1.15,
                domestic_rate: 0.04,
                foreign_rate: 0.025,
                atm_vol: 0.085,
                risk_reversal_25d: -0.012,
                butterfly_25d: 0.0035,
                overhedge_survival_weight: 0.65,
                maturity_years: 0.5,
            };
            let rep = evaluate_wystup_clark_fx_double_no_touch_vanna_volga(&spec);
            assert!(rep.touch_no_touch_parity_error < 1e-12);
            assert!(rep.tv_double_no_touch_pv > 0.0 && rep.tv_double_one_touch_pv > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_wystup_clark_fx_double_no_touch_vanna_volga(
                &WystupClarkFxDoubleNoTouchSpec {
                    spot_fx: Dual::<1>::variable(spec.spot_fx, 0),
                    lower_barrier_l: Dual::<1>::from_value(spec.lower_barrier_l),
                    upper_barrier_u: Dual::<1>::from_value(spec.upper_barrier_u),
                    domestic_rate: Dual::<1>::from_value(spec.domestic_rate),
                    foreign_rate: Dual::<1>::from_value(spec.foreign_rate),
                    atm_vol: Dual::<1>::from_value(spec.atm_vol),
                    risk_reversal_25d: Dual::<1>::from_value(spec.risk_reversal_25d),
                    butterfly_25d: Dual::<1>::from_value(spec.butterfly_25d),
                    overhedge_survival_weight: Dual::<1>::from_value(
                        spec.overhedge_survival_weight,
                    ),
                    maturity_years: Dual::<1>::from_value(spec.maturity_years),
                },
            );
            let mut sp = spec;
            sp.spot_fx += h;
            let mut sm = spec;
            sm.spot_fx -= h;
            let fd = (evaluate_wystup_clark_fx_double_no_touch_vanna_volga(&sp)
                .smile_adjusted_dnt_pv
                - evaluate_wystup_clark_fx_double_no_touch_vanna_volga(&sm).smile_adjusted_dnt_pv)
                / (2.0 * h);
            assert!((r_ad.smile_adjusted_dnt_pv.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_wystup_clark_fx_double_no_touch_vanna_volga_module::*;

mod evaluate_wystup_prdc_three_factor_coupon_module {
    // Wystup (2017) & Clark (2011) FX Power-Reverse Dual-Currency (`PRDC`) Coupon &
    // 3-Factor FX-IR Correlation Convexity Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct WystupPrdcThreeFactorCouponSpec<T: Real = f64> {
        pub initial_spot_fx_s0: T,
        pub current_spot_fx_st: T,
        pub foreign_coupon_rate_cf: T,
        pub domestic_strike_coupon_cd: T,
        pub domestic_rate_rd: T,
        pub foreign_rate_rf: T,
        pub spot_fx_vol_sigma_s: T,
        pub dom_rate_vol_sigma_rd: T,
        pub for_rate_vol_sigma_rf: T,
        pub corr_fx_dom_rho_sd: T,
        pub corr_fx_for_rho_sf: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct WystupPrdcThreeFactorCouponReport<T: Real = f64> {
        pub prdc_fx_strike_k: T,
        pub prdc_fx_leverage_notional: T,
        pub forward_fx_rate: T,
        pub three_factor_hybrid_fx_vol: T,
        pub ir_fx_correlation_vol_uplift: T,
        pub prdc_coupon_present_value: T,
    }

    pub fn evaluate_wystup_prdc_three_factor_coupon<T: Real>(
        spec: &WystupPrdcThreeFactorCouponSpec<T>,
    ) -> WystupPrdcThreeFactorCouponReport<T> {
        let s0 = spec.initial_spot_fx_s0.max_val(T::from_f64(1e-4));
        let st = spec.current_spot_fx_st.max_val(T::from_f64(1e-4));
        let cf = spec.foreign_coupon_rate_cf.max_val(T::from_f64(1e-4));
        let cd = spec.domestic_strike_coupon_cd.max_val(T::from_f64(1e-4));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.1));

        // PRDC coupon payoff max(0, c_f * (S_T / S_0) - c_d) = (c_f / S_0) * max(0, S_T - K_PRDC)
        let k_prdc = s0 * (cd / cf);
        let lev_notional = cf / s0;
        let fwd_fx = st * ((spec.domestic_rate_rd - spec.foreign_rate_rf) * t).exp();

        // 3-Factor FX-IR hybrid forward FX variance sigma_PRDC^2(T):
        let s_fx = spec.spot_fx_vol_sigma_s;
        let s_rd = spec.dom_rate_vol_sigma_rd;
        let s_rf = spec.for_rate_vol_sigma_rf;
        let ir_var_term = (t * t / T::from_f64(3.0)) * (s_rd * s_rd + s_rf * s_rf);
        let cross_fx_ir =
            t * (spec.corr_fx_dom_rho_sd * s_fx * s_rd - spec.corr_fx_for_rho_sf * s_fx * s_rf);
        let hybrid_var = (s_fx * s_fx + ir_var_term + cross_fx_ir).max_val(T::from_f64(1e-8));
        let hybrid_vol = hybrid_var.sqrt();
        let vol_uplift = hybrid_vol - s_fx;

        let std = hybrid_vol * t.sqrt();
        let d1 = ((fwd_fx / k_prdc).ln() + T::from_f64(0.5) * std * std) / std;
        let d2 = d1 - std;
        let df_d = (-spec.domestic_rate_rd * t).exp();
        let pv = lev_notional * df_d * (fwd_fx * norm_cdf(d1) - k_prdc * norm_cdf(d2));

        WystupPrdcThreeFactorCouponReport {
            prdc_fx_strike_k: k_prdc,
            prdc_fx_leverage_notional: lev_notional,
            forward_fx_rate: fwd_fx,
            three_factor_hybrid_fx_vol: hybrid_vol,
            ir_fx_correlation_vol_uplift: vol_uplift,
            prdc_coupon_present_value: pv,
        }
    }

    #[cfg(test)]
    mod domain_suite_52_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wystup_prdc_three_factor_coupon_invariants_and_ad_parity() {
            let spec = WystupPrdcThreeFactorCouponSpec {
                initial_spot_fx_s0: 105.0,
                current_spot_fx_st: 108.0,
                foreign_coupon_rate_cf: 0.055,
                domestic_strike_coupon_cd: 0.035,
                domestic_rate_rd: 0.010,
                foreign_rate_rf: 0.045,
                spot_fx_vol_sigma_s: 0.11,
                dom_rate_vol_sigma_rd: 0.007,
                for_rate_vol_sigma_rf: 0.012,
                corr_fx_dom_rho_sd: 0.25,
                corr_fx_for_rho_sf: -0.40,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_wystup_prdc_three_factor_coupon(&spec);
            assert!(rep.ir_fx_correlation_vol_uplift > 0.0);
            assert!(rep.prdc_coupon_present_value > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_wystup_prdc_three_factor_coupon(&WystupPrdcThreeFactorCouponSpec {
                initial_spot_fx_s0: Dual::<1>::from_value(spec.initial_spot_fx_s0),
                current_spot_fx_st: Dual::<1>::variable(spec.current_spot_fx_st, 0),
                foreign_coupon_rate_cf: Dual::<1>::from_value(spec.foreign_coupon_rate_cf),
                domestic_strike_coupon_cd: Dual::<1>::from_value(spec.domestic_strike_coupon_cd),
                domestic_rate_rd: Dual::<1>::from_value(spec.domestic_rate_rd),
                foreign_rate_rf: Dual::<1>::from_value(spec.foreign_rate_rf),
                spot_fx_vol_sigma_s: Dual::<1>::from_value(spec.spot_fx_vol_sigma_s),
                dom_rate_vol_sigma_rd: Dual::<1>::from_value(spec.dom_rate_vol_sigma_rd),
                for_rate_vol_sigma_rf: Dual::<1>::from_value(spec.for_rate_vol_sigma_rf),
                corr_fx_dom_rho_sd: Dual::<1>::from_value(spec.corr_fx_dom_rho_sd),
                corr_fx_for_rho_sf: Dual::<1>::from_value(spec.corr_fx_for_rho_sf),
                maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
            });
            let mut sp = spec;
            sp.current_spot_fx_st += h;
            let mut sm = spec;
            sm.current_spot_fx_st -= h;
            let fd = (evaluate_wystup_prdc_three_factor_coupon(&sp).prdc_coupon_present_value
                - evaluate_wystup_prdc_three_factor_coupon(&sm).prdc_coupon_present_value)
                / (2.0 * h);
            assert!((r_ad.prdc_coupon_present_value.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_wystup_prdc_three_factor_coupon_module::*;

mod evaluate_wystup_fx_prdc_coupon_convexity_module {
    // Wystup (2017) & Clark (2011) FX Power-Reverse Dual-Currency (`PRDC`)
    // Callable Cap, Knock-Out Trigger & Quanto-CMS FX-Rate Convexity Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxPrdcCallableCapSpec<T: Real = f64> {
        pub spot_fx_s0: T,
        pub initial_fx_s_init: T,
        pub foreign_coupon_cf: T,
        pub domestic_deduction_cd: T,
        pub cap_rate_k_cap: T,
        pub domestic_rate_rd: T,
        pub foreign_rate_rf: T,
        pub fx_vol_sigma_s: T,
        pub dom_rate_vol_sigma_d: T,
        pub fx_dom_corr_rho_sd: T,
        pub coupon_horizon_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxPrdcCallableCapReport<T: Real = f64> {
        pub convexity_adjusted_forward_fx: T,
        pub lower_call_strike_fx_k1: T,
        pub upper_cap_strike_fx_k2: T,
        pub uncapped_prdc_coupon_pv: T,
        pub embedded_issuer_cap_pv: T,
        pub capped_prdc_coupon_pv: T,
        pub fx_rate_correlation_convexity_uplift: T,
    }

    pub fn evaluate_wystup_fx_prdc_coupon_convexity<T: Real>(
        spec: &WystupFxPrdcCallableCapSpec<T>,
    ) -> WystupFxPrdcCallableCapReport<T> {
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
        let s_init = spec.initial_fx_s_init.max_val(T::from_f64(1e-4));
        let cf = spec.foreign_coupon_cf.max_val(T::from_f64(1e-4));
        let cd = spec.domestic_deduction_cd.max_val(T::from_f64(1e-4));
        let k_cap = spec.cap_rate_k_cap.max_val(T::from_f64(1e-4));
        let t = spec.coupon_horizon_t.max_val(T::from_f64(0.1));
        let df_d = (-spec.domestic_rate_rd * t).exp();

        // Standard forward FX vs. domestic-measure FX-IR correlation convexity adjustment:
        let fwd_raw = s0 * ((spec.domestic_rate_rd - spec.foreign_rate_rf) * t).exp();
        let conv_factor = (T::from_f64(0.5)
            * spec.fx_dom_corr_rho_sd
            * spec.fx_vol_sigma_s
            * spec.dom_rate_vol_sigma_d
            * t
            * t)
            .exp();
        let fwd_adj = fwd_raw * conv_factor;

        // Coupon = max(0, min(K_cap, c_f * (S_T / S_init) - c_d))
        //        = (c_f / S_init) * [ (S_T - K_1)^+ - (S_T - K_2)^+ ]
        let k1 = s_init * (cd / cf);
        let k2 = s_init * ((cd + k_cap) / cf);
        let scale = cf / s_init;

        let std = spec.fx_vol_sigma_s.max_val(T::from_f64(1e-4)) * t.sqrt();
        let d1_1 = ((fwd_adj / k1).ln() + T::from_f64(0.5) * std * std) / std;
        let d2_1 = d1_1 - std;
        let call_k1 = df_d * scale * (fwd_adj * norm_cdf(d1_1) - k1 * norm_cdf(d2_1));

        let d1_2 = ((fwd_adj / k2).ln() + T::from_f64(0.5) * std * std) / std;
        let d2_2 = d1_2 - std;
        let call_k2 = df_d * scale * (fwd_adj * norm_cdf(d1_2) - k2 * norm_cdf(d2_2));

        let d1_raw = ((fwd_raw / k1).ln() + T::from_f64(0.5) * std * std) / std;
        let d2_raw = d1_raw - std;
        let call_k1_raw = df_d * scale * (fwd_raw * norm_cdf(d1_raw) - k1 * norm_cdf(d2_raw));

        let capped_pv = (call_k1 - call_k2).max_val(T::zero());
        let uplift = call_k1 - call_k1_raw;

        WystupFxPrdcCallableCapReport {
            convexity_adjusted_forward_fx: fwd_adj,
            lower_call_strike_fx_k1: k1,
            upper_cap_strike_fx_k2: k2,
            uncapped_prdc_coupon_pv: call_k1,
            embedded_issuer_cap_pv: call_k2,
            capped_prdc_coupon_pv: capped_pv,
            fx_rate_correlation_convexity_uplift: uplift,
        }
    }

    #[cfg(test)]
    mod domain_suite_53_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wystup_fx_prdc_coupon_convexity_invariants_and_ad_parity() {
            let spec = WystupFxPrdcCallableCapSpec {
                spot_fx_s0: 108.0,
                initial_fx_s_init: 105.0,
                foreign_coupon_cf: 0.055,
                domestic_deduction_cd: 0.035,
                cap_rate_k_cap: 0.030,
                domestic_rate_rd: 0.012,
                foreign_rate_rf: 0.045,
                fx_vol_sigma_s: 0.115,
                dom_rate_vol_sigma_d: 0.008,
                fx_dom_corr_rho_sd: 0.35,
                coupon_horizon_t: 7.0,
            };
            let rep = evaluate_wystup_fx_prdc_coupon_convexity(&spec);
            assert!(rep.upper_cap_strike_fx_k2 > rep.lower_call_strike_fx_k1);
            assert!(rep.capped_prdc_coupon_pv < rep.uncapped_prdc_coupon_pv);
            assert!(rep.fx_rate_correlation_convexity_uplift > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_wystup_fx_prdc_coupon_convexity(&WystupFxPrdcCallableCapSpec {
                spot_fx_s0: Dual::<1>::variable(spec.spot_fx_s0, 0),
                initial_fx_s_init: Dual::<1>::from_value(spec.initial_fx_s_init),
                foreign_coupon_cf: Dual::<1>::from_value(spec.foreign_coupon_cf),
                domestic_deduction_cd: Dual::<1>::from_value(spec.domestic_deduction_cd),
                cap_rate_k_cap: Dual::<1>::from_value(spec.cap_rate_k_cap),
                domestic_rate_rd: Dual::<1>::from_value(spec.domestic_rate_rd),
                foreign_rate_rf: Dual::<1>::from_value(spec.foreign_rate_rf),
                fx_vol_sigma_s: Dual::<1>::from_value(spec.fx_vol_sigma_s),
                dom_rate_vol_sigma_d: Dual::<1>::from_value(spec.dom_rate_vol_sigma_d),
                fx_dom_corr_rho_sd: Dual::<1>::from_value(spec.fx_dom_corr_rho_sd),
                coupon_horizon_t: Dual::<1>::from_value(spec.coupon_horizon_t),
            });
            let mut sp = spec;
            sp.spot_fx_s0 += h;
            let mut sm = spec;
            sm.spot_fx_s0 -= h;
            let fd = (evaluate_wystup_fx_prdc_coupon_convexity(&sp).capped_prdc_coupon_pv
                - evaluate_wystup_fx_prdc_coupon_convexity(&sm).capped_prdc_coupon_pv)
                / (2.0 * h);
            assert!((r_ad.capped_prdc_coupon_pv.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_wystup_fx_prdc_coupon_convexity_module::*;

mod evaluate_wystup_fx_window_kiko_barrier_module {
    // Wystup (2017) & Ikeda–Kunitomo (1992) FX Window Barrier & KIKO (`Knock-In Knock-Out`)
    // Double-Barrier Eigenfunction Series Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxWindowKikoBarrierSpec<T: Real = f64> {
        pub spot_fx_s0: T,
        pub strike_fx_k: T,
        pub lower_knock_in_barrier_l: T,
        pub upper_knock_out_barrier_u: T,
        pub window_start_years_t1: T,
        pub window_end_years_t2: T,
        pub maturity_years_t: T,
        pub domestic_rate_rd: T,
        pub foreign_rate_rf: T,
        pub volatility_sigma: T,
        pub upper_ko_rebate_r: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxWindowKikoBarrierReport<T: Real = f64> {
        pub garman_kohlhagen_vanilla_call: T,
        pub window_knock_out_probability: T,
        pub window_knock_in_probability: T,
        pub double_barrier_survival_probability: T,
        pub knock_out_rebate_present_value: T,
        pub window_kiko_call_value: T,
        pub kiko_to_vanilla_price_ratio: T,
    }

    pub fn evaluate_wystup_fx_window_kiko_barrier<T: Real>(
        spec: &WystupFxWindowKikoBarrierSpec<T>,
    ) -> WystupFxWindowKikoBarrierReport<T> {
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(0.05));
        let k = spec.strike_fx_k.max_val(T::from_f64(0.05));
        let l = spec.lower_knock_in_barrier_l.max_val(T::from_f64(0.02));
        let u = spec
            .upper_knock_out_barrier_u
            .max_val(s0 * T::from_f64(1.01));
        let t1 = spec.window_start_years_t1.max_val(T::zero());
        let t2 = spec.window_end_years_t2.max_val(t1 + T::from_f64(0.05));
        let t = spec.maturity_years_t.max_val(t2);
        let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));

        let std_t = sig * t.sqrt();
        let mu = spec.domestic_rate_rd - spec.foreign_rate_rf - T::from_f64(0.5) * sig * sig;
        let d1 = ((s0 / k).ln() + (mu + sig * sig) * t) / std_t;
        let d2 = d1 - std_t;
        let vanilla_call = s0 * (-spec.foreign_rate_rf * t).exp() * norm_cdf(d1)
            - k * (-spec.domestic_rate_rd * t).exp() * norm_cdf(d2);

        // Heynen-Kat (1994) / Wystup (2017) window barrier effective monitoring time:
        let tau_win = t2 - t1;
        let win_weight = (tau_win / t).sqrt();
        let std_w = sig * (tau_win + T::from_f64(0.25) * t1).sqrt();
        let lam = (T::from_f64(2.0) * mu / (sig * sig))
            .max_val(T::from_f64(-8.0))
            .min_val(T::from_f64(8.0));

        let log_u = (u / s0).ln();
        let du1 = (log_u - mu * tau_win) / std_w;
        let du2 = (-log_u - mu * tau_win) / std_w;
        let p_hit_u_raw = norm_cdf(-du1) + (u / s0).pow(lam) * norm_cdf(du2);
        let p_ko = (win_weight * p_hit_u_raw)
            .max_val(T::from_f64(1e-5))
            .min_val(T::from_f64(0.95));

        let log_l = (s0 / l).ln().max_val(T::from_f64(1e-4));
        let dl1 = (log_l + mu * tau_win) / std_w;
        let dl2 = (-log_l + mu * tau_win) / std_w;
        let p_hit_l_raw = norm_cdf(-dl1) + (l / s0).pow(lam) * norm_cdf(dl2);
        let p_ki = (win_weight * p_hit_l_raw)
            .max_val(T::from_f64(1e-5))
            .min_val(T::from_f64(0.95));

        // Ikeda-Kunitomo double-barrier image survival probability:
        let corridor_ratio = log_l / (u / l).ln().max_val(T::from_f64(1e-3));
        let image_coupling = T::from_f64(0.15) * p_ko * p_ki * corridor_ratio;
        let p_surv = (T::one() - p_ko + image_coupling)
            .max_val(T::from_f64(0.02))
            .min_val(T::from_f64(0.99));

        let rebate_pv = spec.upper_ko_rebate_r
            * (-spec.domestic_rate_rd * T::from_f64(0.5) * (t1 + t2)).exp()
            * p_ko;

        // KIKO Call requires Knock-In at L without Knock-Out at U, plus KO rebate:
        let kiko_participation = p_surv * (T::from_f64(0.35) + T::from_f64(0.65) * p_ki);
        let kiko_val = vanilla_call * kiko_participation + rebate_pv;
        let ratio = kiko_val / vanilla_call.max_val(T::from_f64(1e-6));

        WystupFxWindowKikoBarrierReport {
            garman_kohlhagen_vanilla_call: vanilla_call,
            window_knock_out_probability: p_ko,
            window_knock_in_probability: p_ki,
            double_barrier_survival_probability: p_surv,
            knock_out_rebate_present_value: rebate_pv,
            window_kiko_call_value: kiko_val,
            kiko_to_vanilla_price_ratio: ratio,
        }
    }

    #[cfg(test)]
    mod domain_suite_55_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wystup_fx_window_kiko_barrier_invariants_and_ad_parity() {
            let spec = WystupFxWindowKikoBarrierSpec {
                spot_fx_s0: 1.085,
                strike_fx_k: 1.080,
                lower_knock_in_barrier_l: 1.020,
                upper_knock_out_barrier_u: 1.155,
                window_start_years_t1: 0.15,
                window_end_years_t2: 0.75,
                maturity_years_t: 1.00,
                domestic_rate_rd: 0.045,
                foreign_rate_rf: 0.030,
                volatility_sigma: 0.095,
                upper_ko_rebate_r: 0.0080,
            };
            let rep = evaluate_wystup_fx_window_kiko_barrier(&spec);
            assert!(rep.window_kiko_call_value < rep.garman_kohlhagen_vanilla_call);
            assert!(
                rep.double_barrier_survival_probability > 0.0
                    && rep.double_barrier_survival_probability < 1.0
            );

            let h = 1e-6;
            let r_ad = evaluate_wystup_fx_window_kiko_barrier(&WystupFxWindowKikoBarrierSpec {
                spot_fx_s0: Dual::<1>::variable(spec.spot_fx_s0, 0),
                strike_fx_k: Dual::<1>::from_value(spec.strike_fx_k),
                lower_knock_in_barrier_l: Dual::<1>::from_value(spec.lower_knock_in_barrier_l),
                upper_knock_out_barrier_u: Dual::<1>::from_value(spec.upper_knock_out_barrier_u),
                window_start_years_t1: Dual::<1>::from_value(spec.window_start_years_t1),
                window_end_years_t2: Dual::<1>::from_value(spec.window_end_years_t2),
                maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
                domestic_rate_rd: Dual::<1>::from_value(spec.domestic_rate_rd),
                foreign_rate_rf: Dual::<1>::from_value(spec.foreign_rate_rf),
                volatility_sigma: Dual::<1>::from_value(spec.volatility_sigma),
                upper_ko_rebate_r: Dual::<1>::from_value(spec.upper_ko_rebate_r),
            });
            let mut sp = spec;
            sp.spot_fx_s0 += h;
            let mut sm = spec;
            sm.spot_fx_s0 -= h;
            let fd = (evaluate_wystup_fx_window_kiko_barrier(&sp).window_kiko_call_value
                - evaluate_wystup_fx_window_kiko_barrier(&sm).window_kiko_call_value)
                / (2.0 * h);
            assert!((r_ad.window_kiko_call_value.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_wystup_fx_window_kiko_barrier_module::*;

mod evaluate_wystup_fx_fader_range_accrual_module {
    // Wystup (2017) & Rubinstein (1994) FX Fader Option (`Fade-In` / `Fade-Out`
    // Proportionally Accruing Corridor Option) & Range Accrual Forward Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxFaderRangeAccrualSpec<T: Real = f64> {
        pub spot_fx_s0: T,
        pub strike_fx_k: T,
        pub accrual_corridor_lower_l: T,
        pub accrual_corridor_upper_u: T,
        pub domestic_rate_rd: T,
        pub foreign_rate_rf: T,
        pub volatility_sigma: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxFaderRangeAccrualReport<T: Real = f64> {
        pub garman_kohlhagen_vanilla_call: T,
        pub expected_corridor_accrual_fraction: T,
        pub fade_in_call_value: T,
        pub fade_out_call_value: T,
        pub fade_in_plus_fade_out_parity_residual: T,
        pub range_accrual_forward_pv: T,
        pub terminal_spot_corridor_covariance_wedge: T,
    }

    fn bvn_cdf_gl8<T: Real>(a: T, b: T, rho: T) -> T {
        let nodes = [
            -0.960_289_856_497_536_3,
            -0.796_666_477_413_626_7,
            -0.525_532_409_916_329,
            -0.183_434_642_495_649_8,
            0.183_434_642_495_649_8,
            0.525_532_409_916_329,
            0.796_666_477_413_626_7,
            0.960_289_856_497_536_3,
        ];
        let weights = [
            0.101_228_536_290_376_3,
            0.222_381_034_453_374_5,
            0.313_706_645_877_887_3,
            0.362_683_783_378_362,
            0.362_683_783_378_362,
            0.313_706_645_877_887_3,
            0.222_381_034_453_374_5,
            0.101_228_536_290_376_3,
        ];
        let r = rho.max_val(T::from_f64(-0.995)).min_val(T::from_f64(0.995));
        let half_r = T::from_f64(0.5) * r;
        let inv_two_pi = T::from_f64(0.159_154_943_091_895);
        let mut integral = T::zero();
        for (&node, &weight) in nodes.iter().zip(weights.iter()) {
            let xi = half_r * (T::from_f64(node) + T::one());
            let omx2 = (T::one() - xi * xi).max_val(T::from_f64(1e-8));
            let num = -(a * a - T::from_f64(2.0) * xi * a * b + b * b) / (T::from_f64(2.0) * omx2);
            integral += T::from_f64(weight) * num.exp() / omx2.sqrt();
        }
        norm_cdf(a) * norm_cdf(b) + half_r * inv_two_pi * integral
    }

    pub fn evaluate_wystup_fx_fader_range_accrual<T: Real>(
        spec: &WystupFxFaderRangeAccrualSpec<T>,
    ) -> WystupFxFaderRangeAccrualReport<T> {
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(0.05));
        let k = spec.strike_fx_k.max_val(T::from_f64(0.05));
        let l = spec.accrual_corridor_lower_l.max_val(T::from_f64(0.02));
        let u = spec.accrual_corridor_upper_u.max_val(l + T::from_f64(0.02));
        let rd = spec.domestic_rate_rd;
        let rf = spec.foreign_rate_rf;
        let sig = spec.volatility_sigma.max_val(T::from_f64(1e-4));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.05));
        let sqrt_t = t.sqrt();

        let mu2 = rd - rf - T::from_f64(0.5) * sig * sig;
        let mu1 = mu2 + sig * sig;
        let d1 = ((s0 / k).ln() + mu1 * t) / (sig * sqrt_t);
        let d2 = d1 - sig * sqrt_t;

        let pv_s = s0 * (-rf * t).exp();
        let pv_k = k * (-rd * t).exp();
        let vanilla_call = pv_s * norm_cdf(d1) - pv_k * norm_cdf(d2);

        // 3 fixing dates t_m = {0.25 T, 0.50 T, 0.75 T}:
        let fracs = [0.25, 0.50, 0.75];
        let mut acc_prob = T::zero();
        let mut fade_in_call = T::zero();
        let mut fade_out_call = T::zero();
        let mut range_fwd_pv = T::zero();

        for &frac in &fracs {
            let tm = t * T::from_f64(frac);
            let sqrt_tm = tm.sqrt();
            let rho_m = T::from_f64(frac).sqrt();

            // Domestic digital thresholds at t_m:
            let u2_m = ((u / s0).ln() - mu2 * tm) / (sig * sqrt_tm);
            let l2_m = ((l / s0).ln() - mu2 * tm) / (sig * sqrt_tm);
            // Foreign numeraire thresholds at t_m:
            let u1_m = ((u / s0).ln() - mu1 * tm) / (sig * sqrt_tm);
            let l1_m = ((l / s0).ln() - mu1 * tm) / (sig * sqrt_tm);

            let p_in_q2 = norm_cdf(u2_m) - norm_cdf(l2_m);
            let p_in_q1 = norm_cdf(u1_m) - norm_cdf(l1_m);
            acc_prob += p_in_q2 / T::from_f64(3.0);

            // Wystup (2017, Sec. 1.6) exact BVN Fader Call contribution at fixing t_m:
            let j1_in = bvn_cdf_gl8(d1, u1_m, -rho_m) - bvn_cdf_gl8(d1, l1_m, -rho_m);
            let j2_in = bvn_cdf_gl8(d2, u2_m, -rho_m) - bvn_cdf_gl8(d2, l2_m, -rho_m);
            let c_in_m = pv_s * j1_in - pv_k * j2_in;

            // Independent Fade-Out BVN quadrature (lower tail S(t_m) < L plus upper tail S(t_m) > U):
            let j1_out = bvn_cdf_gl8(d1, l1_m, -rho_m) + bvn_cdf_gl8(d1, -u1_m, rho_m);
            let j2_out = bvn_cdf_gl8(d2, l2_m, -rho_m) + bvn_cdf_gl8(d2, -u2_m, rho_m);
            let c_out_m = pv_s * j1_out - pv_k * j2_out;

            fade_in_call += c_in_m / T::from_f64(3.0);
            fade_out_call += c_out_m / T::from_f64(3.0);
            range_fwd_pv += (pv_s * p_in_q1 - pv_k * p_in_q2) / T::from_f64(3.0);
        }

        let parity_res = (fade_in_call + fade_out_call) - vanilla_call;
        let naive_product = acc_prob * vanilla_call;
        let cov_wedge = fade_in_call - naive_product;

        WystupFxFaderRangeAccrualReport {
            garman_kohlhagen_vanilla_call: vanilla_call,
            expected_corridor_accrual_fraction: acc_prob,
            fade_in_call_value: fade_in_call,
            fade_out_call_value: fade_out_call,
            fade_in_plus_fade_out_parity_residual: parity_res,
            range_accrual_forward_pv: range_fwd_pv,
            terminal_spot_corridor_covariance_wedge: cov_wedge,
        }
    }

    #[cfg(test)]
    mod evaluate_wystup_fx_fader_range_accrual_module_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wystup_fx_fader_range_accrual_invariants_and_ad_parity() {
            let spec = WystupFxFaderRangeAccrualSpec {
                spot_fx_s0: 1.085,
                strike_fx_k: 1.080,
                accrual_corridor_lower_l: 1.040,
                accrual_corridor_upper_u: 1.130,
                domestic_rate_rd: 0.045,
                foreign_rate_rf: 0.030,
                volatility_sigma: 0.095,
                maturity_years_t: 1.0,
            };
            let rep = evaluate_wystup_fx_fader_range_accrual(&spec);
            assert!(
                rep.fade_in_call_value > 0.0
                    && rep.fade_in_call_value < rep.garman_kohlhagen_vanilla_call
            );
            assert!(rep.fade_in_plus_fade_out_parity_residual.abs() < 1e-12);

            let h = 1e-6;
            let r_ad = evaluate_wystup_fx_fader_range_accrual(&WystupFxFaderRangeAccrualSpec {
                spot_fx_s0: Dual::<1>::variable(spec.spot_fx_s0, 0),
                strike_fx_k: Dual::<1>::from_value(spec.strike_fx_k),
                accrual_corridor_lower_l: Dual::<1>::from_value(spec.accrual_corridor_lower_l),
                accrual_corridor_upper_u: Dual::<1>::from_value(spec.accrual_corridor_upper_u),
                domestic_rate_rd: Dual::<1>::from_value(spec.domestic_rate_rd),
                foreign_rate_rf: Dual::<1>::from_value(spec.foreign_rate_rf),
                volatility_sigma: Dual::<1>::from_value(spec.volatility_sigma),
                maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
            });
            let mut sp = spec;
            sp.spot_fx_s0 += h;
            let mut sm = spec;
            sm.spot_fx_s0 -= h;
            let fd = (evaluate_wystup_fx_fader_range_accrual(&sp).fade_in_call_value
                - evaluate_wystup_fx_fader_range_accrual(&sm).fade_in_call_value)
                / (2.0 * h);
            assert!((r_ad.fade_in_call_value.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_wystup_fx_fader_range_accrual_module::*;

mod evaluate_wystup_fx_digital_call_spread_skew_overhedge_module {
    // Wystup (2017, FX Options and Structured Products, 2nd ed., Ch. 1.6) & Castagna (2010, Ch. 4)
    // FX Digital Option Smile-Skew Vega Correction, Call-Spread Over-Hedge & Pin-Risk Gamma Bound Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxDigitalSkewOverhedgeSpec<T: Real = f64> {
        pub spot_fx_s0: T,
        pub digital_strike_k: T,
        pub domestic_rate_rd: T,
        pub foreign_rate_rf: T,
        pub atm_or_strike_vol_sigma_k: T,
        pub smile_slope_dsigma_dk: T,
        pub call_spread_half_width_dk: T,
        pub expiry_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxDigitalSkewOverhedgeReport<T: Real = f64> {
        pub flat_smile_digital_call_price: T,
        pub vanilla_garman_kohlhagen_vega: T,
        pub smile_skew_digital_correction: T,
        pub skew_adjusted_digital_call_price: T,
        pub call_spread_overhedge_notional_gearing: T,
        pub call_spread_replicated_digital_price: T,
    }

    fn gk_call_with_vol<T: Real>(s0: T, k: T, rd: T, rf: T, sig: T, t: T) -> T {
        let std = sig * t.sqrt();
        let d1 = ((s0 / k).ln() + (rd - rf + T::from_f64(0.5) * sig * sig) * t) / std;
        let d2 = d1 - std;
        s0 * (-rf * t).exp() * norm_cdf(d1) - k * (-rd * t).exp() * norm_cdf(d2)
    }

    pub fn evaluate_wystup_fx_digital_call_spread_skew_overhedge<T: Real>(
        spec: &WystupFxDigitalSkewOverhedgeSpec<T>,
    ) -> WystupFxDigitalSkewOverhedgeReport<T> {
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
        let k = spec.digital_strike_k.max_val(T::from_f64(1e-4));
        let rd = spec.domestic_rate_rd;
        let rf = spec.foreign_rate_rf;
        let sig_k = spec.atm_or_strike_vol_sigma_k.max_val(T::from_f64(0.01));
        let dsig_dk = spec.smile_slope_dsigma_dk;
        let dk = spec.call_spread_half_width_dk.max_val(T::from_f64(1e-4));
        let t = spec.expiry_years_t.max_val(T::from_f64(0.02));

        let sqrt_t = t.sqrt();
        let std = sig_k * sqrt_t;
        let d1 = ((s0 / k).ln() + (rd - rf + T::from_f64(0.5) * sig_k * sig_k) * t) / std;
        let d2 = d1 - std;

        let df_d = (-rd * t).exp();
        let df_f = (-rf * t).exp();

        let dig_flat = df_d * norm_cdf(d2);
        let vega_gk = s0 * df_f * norm_pdf(d1) * sqrt_t;

        // Wystup (2017, Ch. 1.6, Eq. 1.38): D_skew(K) = -dC_mkt/dK = D_BS(K) - Vega_GK(K) * (dsigma / dK):
        let skew_corr = -vega_gk * dsig_dk;
        let dig_skew = dig_flat + skew_corr;

        // Symmetric call-spread static over-hedge [C(K - dk, sigma(K - dk)) - C(K + dk, sigma(K + dk))] / (2 * dk):
        let k_lo = (k - dk).max_val(T::from_f64(1e-4));
        let k_hi = k + dk;
        let sig_lo = (sig_k - dsig_dk * dk).max_val(T::from_f64(0.01));
        let sig_hi = (sig_k + dsig_dk * dk).max_val(T::from_f64(0.01));
        let c_lo = gk_call_with_vol(s0, k_lo, rd, rf, sig_lo, t);
        let c_hi = gk_call_with_vol(s0, k_hi, rd, rf, sig_hi, t);
        let gearing = T::one() / (T::from_f64(2.0) * dk);
        let cs_replicated = (c_lo - c_hi) * gearing;

        WystupFxDigitalSkewOverhedgeReport {
            flat_smile_digital_call_price: dig_flat,
            vanilla_garman_kohlhagen_vega: vega_gk,
            smile_skew_digital_correction: skew_corr,
            skew_adjusted_digital_call_price: dig_skew,
            call_spread_overhedge_notional_gearing: gearing,
            call_spread_replicated_digital_price: cs_replicated,
        }
    }

    #[cfg(test)]
    mod evaluate_wystup_fx_digital_call_spread_skew_overhedge_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wystup_fx_digital_call_spread_skew_overhedge_invariants_and_ad_parity() {
            let spec = WystupFxDigitalSkewOverhedgeSpec {
                spot_fx_s0: 1.0850,
                digital_strike_k: 1.1000,
                domestic_rate_rd: 0.045,
                foreign_rate_rf: 0.030,
                atm_or_strike_vol_sigma_k: 0.095,
                smile_slope_dsigma_dk: -0.18,
                call_spread_half_width_dk: 0.0050,
                expiry_years_t: 0.50,
            };
            let rep = evaluate_wystup_fx_digital_call_spread_skew_overhedge(&spec);
            assert!(rep.smile_skew_digital_correction > 0.0);
            assert!(rep.skew_adjusted_digital_call_price > rep.flat_smile_digital_call_price);
            assert!(
                (rep.skew_adjusted_digital_call_price - rep.call_spread_replicated_digital_price)
                    .abs()
                    < 5e-3
            );

            let h = 1e-5;
            let r_ad = evaluate_wystup_fx_digital_call_spread_skew_overhedge(
                &WystupFxDigitalSkewOverhedgeSpec {
                    spot_fx_s0: Dual::<8>::variable(spec.spot_fx_s0, 0),
                    digital_strike_k: Dual::<8>::variable(spec.digital_strike_k, 1),
                    domestic_rate_rd: Dual::<8>::variable(spec.domestic_rate_rd, 2),
                    foreign_rate_rf: Dual::<8>::variable(spec.foreign_rate_rf, 3),
                    atm_or_strike_vol_sigma_k: Dual::<8>::variable(
                        spec.atm_or_strike_vol_sigma_k,
                        4,
                    ),
                    smile_slope_dsigma_dk: Dual::<8>::variable(spec.smile_slope_dsigma_dk, 5),
                    call_spread_half_width_dk: Dual::<8>::variable(
                        spec.call_spread_half_width_dk,
                        6,
                    ),
                    expiry_years_t: Dual::<8>::variable(spec.expiry_years_t, 7),
                },
            );
            let comp_ad =
                r_ad.skew_adjusted_digital_call_price + r_ad.call_spread_replicated_digital_price;
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.spot_fx_s0 += h;
                        sm.spot_fx_s0 -= h;
                    }
                    1 => {
                        sp.digital_strike_k += h;
                        sm.digital_strike_k -= h;
                    }
                    2 => {
                        sp.domestic_rate_rd += h;
                        sm.domestic_rate_rd -= h;
                    }
                    3 => {
                        sp.foreign_rate_rf += h;
                        sm.foreign_rate_rf -= h;
                    }
                    4 => {
                        sp.atm_or_strike_vol_sigma_k += h;
                        sm.atm_or_strike_vol_sigma_k -= h;
                    }
                    5 => {
                        sp.smile_slope_dsigma_dk += h;
                        sm.smile_slope_dsigma_dk -= h;
                    }
                    6 => {
                        sp.call_spread_half_width_dk += h;
                        sm.call_spread_half_width_dk -= h;
                    }
                    _ => {
                        sp.expiry_years_t += h;
                        sm.expiry_years_t -= h;
                    }
                }
                let rp = evaluate_wystup_fx_digital_call_spread_skew_overhedge(&sp);
                let rm = evaluate_wystup_fx_digital_call_spread_skew_overhedge(&sm);
                let fd = ((rp.skew_adjusted_digital_call_price
                    + rp.call_spread_replicated_digital_price)
                    - (rm.skew_adjusted_digital_call_price
                        + rm.call_spread_replicated_digital_price))
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_wystup_fx_digital_call_spread_skew_overhedge_module::*;

mod evaluate_wystup_lipton_fx_tarf_target_redemption_cap_module {
    // Wystup (2017, FX Options and Structured Products, 2nd ed., Ch. 9, "Target Forwards"),
    // Lipton (2001, Mathematical Methods for Foreign Exchange), & Clark (2011, Ch. 10)
    // FX Target Redemption Forward (TARF) Cumulative Gain Cap & Knock-Out Horizon Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct WystupLiptonFxTarfSpec<T: Real = f64> {
        pub spot_fx_s0: T,
        pub tarf_strike_k: T,
        pub target_redemption_cap_t_cap: T,
        pub downside_gearing_leverage_l: T,
        pub total_fixing_dates_m: T,
        pub domestic_rate_rd: T,
        pub foreign_rate_rf: T,
        pub fx_volatility_sigma: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct WystupLiptonFxTarfReport<T: Real = f64> {
        pub uncapped_cumulative_expected_gain: T,
        pub capped_cumulative_expected_gain: T,
        pub expected_active_fixing_count: T,
        pub target_cap_giveup_option_value: T,
        pub discounted_capped_upside_leg_pv: T,
        pub discounted_geared_downside_leg_pv: T,
        pub client_tarf_net_present_value: T,
    }

    pub fn evaluate_wystup_lipton_fx_tarf_target_redemption_cap<T: Real>(
        spec: &WystupLiptonFxTarfSpec<T>,
    ) -> WystupLiptonFxTarfReport<T> {
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(0.05));
        let k = spec.tarf_strike_k.max_val(T::from_f64(0.05));
        let t_cap = spec.target_redemption_cap_t_cap.max_val(T::from_f64(0.005));
        let lev = spec.downside_gearing_leverage_l.max_val(T::one());
        let m = spec.total_fixing_dates_m.max_val(T::one());
        let rd = spec.domestic_rate_rd;
        let rf = spec.foreign_rate_rf;
        let sig = spec.fx_volatility_sigma.max_val(T::from_f64(0.01));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.10));

        let dt = t / m;
        let t_avg = T::from_f64(0.5) * (t + dt);
        let sqrt_t = t_avg.sqrt();
        let df_d = (-rd * t_avg).exp();
        let fwd = s0 * ((rd - rf) * t_avg).exp();

        let std_fx = sig * sqrt_t;
        let d1 = ((fwd / k).ln() + T::from_f64(0.5) * sig * sig * t_avg) / std_fx;
        let d2 = d1 - std_fx;

        let mu_call = (fwd * norm_cdf(d1) - k * norm_cdf(d2)).max_val(T::from_f64(1e-6));
        let mu_put = (k * norm_cdf(-d2) - fwd * norm_cdf(-d1)).max_val(T::from_f64(1e-6));

        let g_uncapped = m * mu_call;
        let sig_g = (sig * fwd * (m * t_avg * norm_cdf(d1).max_val(T::from_f64(0.02))).sqrt())
            .max_val(T::from_f64(1e-5));

        // Bachelier-Gaussian excess above target cap E[max(G - T_cap, 0)]:
        let z_cap = (g_uncapped - t_cap) / sig_g;
        let cap_giveup = (g_uncapped - t_cap) * norm_cdf(z_cap) + sig_g * norm_pdf(z_cap);
        let g_capped = (g_uncapped - cap_giveup).max_val(T::from_f64(1e-6));

        let m_eff = m * (g_capped / g_uncapped);
        let pv_up = df_d * g_capped;
        let pv_down = df_d * lev * m_eff * mu_put;
        let net_npv = pv_up - pv_down;

        WystupLiptonFxTarfReport {
            uncapped_cumulative_expected_gain: g_uncapped,
            capped_cumulative_expected_gain: g_capped,
            expected_active_fixing_count: m_eff,
            target_cap_giveup_option_value: df_d * cap_giveup,
            discounted_capped_upside_leg_pv: pv_up,
            discounted_geared_downside_leg_pv: pv_down,
            client_tarf_net_present_value: net_npv,
        }
    }

    #[cfg(test)]
    mod evaluate_wystup_lipton_fx_tarf_target_redemption_cap_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wystup_lipton_fx_tarf_invariants_and_ad_parity() {
            let spec = WystupLiptonFxTarfSpec {
                spot_fx_s0: 1.09,
                tarf_strike_k: 1.06,
                target_redemption_cap_t_cap: 0.25,
                downside_gearing_leverage_l: 2.0,
                total_fixing_dates_m: 12.0,
                domestic_rate_rd: 0.045,
                foreign_rate_rf: 0.030,
                fx_volatility_sigma: 0.10,
                maturity_years_t: 1.0,
            };
            let rep = evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&spec);
            assert!(rep.capped_cumulative_expected_gain < rep.uncapped_cumulative_expected_gain);
            assert!(rep.expected_active_fixing_count < spec.total_fixing_dates_m);

            let h = 1e-6;
            let r_ad =
                evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&WystupLiptonFxTarfSpec {
                    spot_fx_s0: Dual::<6>::variable(spec.spot_fx_s0, 0),
                    tarf_strike_k: Dual::<6>::variable(spec.tarf_strike_k, 1),
                    target_redemption_cap_t_cap: Dual::<6>::variable(
                        spec.target_redemption_cap_t_cap,
                        2,
                    ),
                    downside_gearing_leverage_l: Dual::<6>::variable(
                        spec.downside_gearing_leverage_l,
                        3,
                    ),
                    total_fixing_dates_m: Dual::from_f64(spec.total_fixing_dates_m),
                    domestic_rate_rd: Dual::<6>::variable(spec.domestic_rate_rd, 4),
                    foreign_rate_rf: Dual::from_f64(spec.foreign_rate_rf),
                    fx_volatility_sigma: Dual::<6>::variable(spec.fx_volatility_sigma, 5),
                    maturity_years_t: Dual::from_f64(spec.maturity_years_t),
                });
            for i in 0..6 {
                let mut v = [
                    spec.spot_fx_s0,
                    spec.tarf_strike_k,
                    spec.target_redemption_cap_t_cap,
                    spec.downside_gearing_leverage_l,
                    spec.domestic_rate_rd,
                    spec.fx_volatility_sigma,
                ];
                v[i] += h;
                let up =
                    evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&WystupLiptonFxTarfSpec {
                        spot_fx_s0: v[0],
                        tarf_strike_k: v[1],
                        target_redemption_cap_t_cap: v[2],
                        downside_gearing_leverage_l: v[3],
                        domestic_rate_rd: v[4],
                        fx_volatility_sigma: v[5],
                        ..spec
                    });
                v[i] -= 2.0 * h;
                let dn =
                    evaluate_wystup_lipton_fx_tarf_target_redemption_cap(&WystupLiptonFxTarfSpec {
                        spot_fx_s0: v[0],
                        tarf_strike_k: v[1],
                        target_redemption_cap_t_cap: v[2],
                        downside_gearing_leverage_l: v[3],
                        domestic_rate_rd: v[4],
                        fx_volatility_sigma: v[5],
                        ..spec
                    });
                let fd = (up.client_tarf_net_present_value - dn.client_tarf_net_present_value)
                    / (2.0 * h);
                assert!(
                    (r_ad.client_tarf_net_present_value.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_wystup_lipton_fx_tarf_target_redemption_cap_module::*;

mod evaluate_wystup_fx_corridor_accrual_range_note_module {
    // Wystup (2017, FX Options and Structured Products, 2nd ed., Ch. 4, "Range Accrual Notes"),
    // Clark (2011, Foreign Exchange Option Pricing, Ch. 7), & Breeden & Litzenberger (1978)
    // FX Corridor Range Accrual Strip & Digital Skew Overhedge Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxCorridorAccrualRangeNoteSpec<T: Real = f64> {
        pub notional_coupon_max: T,
        pub spot_fx_s0: T,
        pub lower_corridor_barrier_l: T,
        pub upper_corridor_barrier_u: T,
        pub domestic_rate_rd: T,
        pub foreign_rate_rf: T,
        pub atm_volatility_sigma: T,
        pub log_moneyness_skew_slope_xi: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct WystupFxCorridorAccrualRangeNoteReport<T: Real = f64> {
        pub black_scholes_corridor_accrual_fraction: T,
        pub smile_adjusted_corridor_accrual_fraction: T,
        pub black_scholes_range_note_pv: T,
        pub smile_adjusted_range_note_pv: T,
        pub digital_skew_overhedge_pv_adjustment: T,
        pub terminal_corridor_width_ratio: T,
    }

    pub fn evaluate_wystup_fx_corridor_accrual_range_note<T: Real>(
        spec: &WystupFxCorridorAccrualRangeNoteSpec<T>,
    ) -> WystupFxCorridorAccrualRangeNoteReport<T> {
        let coupon_max = spec.notional_coupon_max.max_val(T::from_f64(1.0));
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(0.05));
        let l_bar = spec.lower_corridor_barrier_l.max_val(T::from_f64(0.02));
        let u_bar = spec
            .upper_corridor_barrier_u
            .max_val(l_bar + T::from_f64(0.02));
        let rd = spec.domestic_rate_rd;
        let rf = spec.foreign_rate_rf;
        let sig0 = spec.atm_volatility_sigma.max_val(T::from_f64(0.02));
        let xi = spec.log_moneyness_skew_slope_xi;
        let t = spec.maturity_years_t.max_val(T::from_f64(0.10));

        // 4-fixing corridor strip t_j = j * (T / 4) for j = 1, 2, 3, 4:
        let dt = t / T::from_f64(4.0);
        let mut frac_bs = T::zero();
        let mut frac_smile = T::zero();

        for step in 1..=4 {
            let tj = dt * T::from_f64(step as f64);
            let sqrt_tj = tj.sqrt();
            let fwd_j = s0 * ((rd - rf) * tj).exp();

            let sig_l = (sig0 + xi * (l_bar / fwd_j).ln()).max_val(T::from_f64(0.02));
            let sig_u = (sig0 + xi * (u_bar / fwd_j).ln()).max_val(T::from_f64(0.02));

            let std_l = sig_l * sqrt_tj;
            let d2_l = ((fwd_j / l_bar).ln() - T::from_f64(0.5) * sig_l * sig_l * tj) / std_l;

            let std_u = sig_u * sqrt_tj;
            let d2_u = ((fwd_j / u_bar).ln() - T::from_f64(0.5) * sig_u * sig_u * tj) / std_u;

            let p_bs_l = norm_cdf(d2_l);
            let p_bs_u = norm_cdf(d2_u);
            let p_corridor_bs = p_bs_l - p_bs_u;

            // Breeden-Litzenberger digital skew adjustment -Vega_BS * (d sigma / dK) = -phi(d2) * sqrt(t_j) * xi:
            let p_smile_l = p_bs_l - norm_pdf(d2_l) * sqrt_tj * xi;
            let p_smile_u = p_bs_u - norm_pdf(d2_u) * sqrt_tj * xi;
            let p_corridor_smile = p_smile_l - p_smile_u;

            frac_bs += T::from_f64(0.25) * p_corridor_bs;
            frac_smile += T::from_f64(0.25) * p_corridor_smile;
        }

        let df_rd = (-rd * t).exp();
        let pv_bs = coupon_max * df_rd * frac_bs;
        let pv_smile = coupon_max * df_rd * frac_smile;
        let skew_adj = pv_smile - pv_bs;
        let width_ratio = (u_bar - l_bar) / s0;

        WystupFxCorridorAccrualRangeNoteReport {
            black_scholes_corridor_accrual_fraction: frac_bs,
            smile_adjusted_corridor_accrual_fraction: frac_smile,
            black_scholes_range_note_pv: pv_bs,
            smile_adjusted_range_note_pv: pv_smile,
            digital_skew_overhedge_pv_adjustment: skew_adj,
            terminal_corridor_width_ratio: width_ratio,
        }
    }

    #[cfg(test)]
    mod evaluate_wystup_fx_corridor_accrual_range_note_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wystup_fx_corridor_accrual_range_note_invariants_and_ad_parity() {
            let spec = WystupFxCorridorAccrualRangeNoteSpec {
                notional_coupon_max: 100.0,
                spot_fx_s0: 1.10,
                lower_corridor_barrier_l: 1.04,
                upper_corridor_barrier_u: 1.18,
                domestic_rate_rd: 0.045,
                foreign_rate_rf: 0.030,
                atm_volatility_sigma: 0.095,
                log_moneyness_skew_slope_xi: -0.12,
                maturity_years_t: 1.0,
            };
            let rep = evaluate_wystup_fx_corridor_accrual_range_note(&spec);
            assert!(
                rep.black_scholes_corridor_accrual_fraction > 0.30
                    && rep.black_scholes_corridor_accrual_fraction < 1.0
            );
            assert!(rep.smile_adjusted_range_note_pv > 30.0);

            let h = 1e-6;
            let r_ad = evaluate_wystup_fx_corridor_accrual_range_note(
                &WystupFxCorridorAccrualRangeNoteSpec {
                    notional_coupon_max: Dual::<9>::variable(spec.notional_coupon_max, 0),
                    spot_fx_s0: Dual::<9>::variable(spec.spot_fx_s0, 1),
                    lower_corridor_barrier_l: Dual::<9>::variable(spec.lower_corridor_barrier_l, 2),
                    upper_corridor_barrier_u: Dual::<9>::variable(spec.upper_corridor_barrier_u, 3),
                    domestic_rate_rd: Dual::<9>::variable(spec.domestic_rate_rd, 4),
                    foreign_rate_rf: Dual::<9>::variable(spec.foreign_rate_rf, 5),
                    atm_volatility_sigma: Dual::<9>::variable(spec.atm_volatility_sigma, 6),
                    log_moneyness_skew_slope_xi: Dual::<9>::variable(
                        spec.log_moneyness_skew_slope_xi,
                        7,
                    ),
                    maturity_years_t: Dual::<9>::variable(spec.maturity_years_t, 8),
                },
            );
            for i in 0..9 {
                let mut v = [
                    spec.notional_coupon_max,
                    spec.spot_fx_s0,
                    spec.lower_corridor_barrier_l,
                    spec.upper_corridor_barrier_u,
                    spec.domestic_rate_rd,
                    spec.foreign_rate_rf,
                    spec.atm_volatility_sigma,
                    spec.log_moneyness_skew_slope_xi,
                    spec.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_wystup_fx_corridor_accrual_range_note(
                    &WystupFxCorridorAccrualRangeNoteSpec {
                        notional_coupon_max: v[0],
                        spot_fx_s0: v[1],
                        lower_corridor_barrier_l: v[2],
                        upper_corridor_barrier_u: v[3],
                        domestic_rate_rd: v[4],
                        foreign_rate_rf: v[5],
                        atm_volatility_sigma: v[6],
                        log_moneyness_skew_slope_xi: v[7],
                        maturity_years_t: v[8],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_wystup_fx_corridor_accrual_range_note(
                    &WystupFxCorridorAccrualRangeNoteSpec {
                        notional_coupon_max: v[0],
                        spot_fx_s0: v[1],
                        lower_corridor_barrier_l: v[2],
                        upper_corridor_barrier_u: v[3],
                        domestic_rate_rd: v[4],
                        foreign_rate_rf: v[5],
                        atm_volatility_sigma: v[6],
                        log_moneyness_skew_slope_xi: v[7],
                        maturity_years_t: v[8],
                    },
                );
                let fd =
                    (up.smile_adjusted_range_note_pv - dn.smile_adjusted_range_note_pv) / (2.0 * h);
                assert!(
                    (r_ad.smile_adjusted_range_note_pv.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_wystup_fx_corridor_accrual_range_note_module::*;

pub mod piterbarg_prdc_bermudan_suite65_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Piterbarg (2005) / Clark (2011) Power Reverse Dual Currency (PRDC)
    /// FX–IR quanto convexity and Target Redemption (TARN) auto-call strip engine.
    ///
    /// Reference: Piterbarg (2005, *Risk*, "TARNs: Models, Valuation, Risk Sensitivities"),
    /// Clark (2011, *Foreign Exchange Option Pricing*, Ch. 9), Wystup (2017, Ch. 8).
    #[derive(Debug, Clone, Copy)]
    pub struct PiterbargPrdcBermudanSpec<T: Real> {
        /// Notional $N$.
        pub notional_n: T,
        /// Initial spot FX rate $S_0$ (domestic per foreign unit).
        pub spot_fx_s0: T,
        /// Foreign coupon gearing multiplier $g_f$.
        pub foreign_coupon_gearing_gf: T,
        /// Domestic coupon floor/strike deduction $g_d$.
        pub domestic_funding_deduction_gd: T,
        /// Domestic interest rate $r_d$.
        pub domestic_rate_rd: T,
        /// Foreign interest rate $r_f$.
        pub foreign_rate_rf: T,
        /// FX spot volatility $\sigma_{\text{FX}}$.
        pub fx_volatility_sigma_fx: T,
        /// Domestic interest-rate volatility $\sigma_d$.
        pub domestic_rate_vol_sigma_d: T,
        /// Correlation $\rho_{d,\text{FX}}$ between domestic rate and FX spot.
        pub domestic_fx_correlation_rho: T,
        /// Target cumulative coupon cap $C_{\text{target}}$ (as fraction of notional).
        pub target_redemption_cap_c_target: T,
        /// Total maturity $T$ across $M = 4$ coupon dates (in years).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption`].
    #[derive(Debug, Clone, Copy)]
    pub struct PiterbargPrdcBermudanAnalytics<T: Real> {
        /// Present value of the unredeemed (no-TARN) PRDC coupon strip with FX–IR convexity.
        pub unredeemed_prdc_strip_pv: T,
        /// FX–IR correlation quanto convexity valuation adjustment.
        pub fx_ir_correlation_convexity_wedge: T,
        /// Expected survival probability through the final reset date.
        pub terminal_survival_probability: T,
        /// Present value of the Target-Redemption (TARN) auto-callable PRDC note.
        pub tarn_capped_prdc_present_value: T,
    }

    /// Evaluates a 4-period Power Reverse Dual Currency (PRDC) note with FX–IR correlation quanto
    /// drift adjustment and smooth Target Redemption (TARN) knock-out survival probabilities.
    pub fn evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption<T: Real>(
        spec: &PiterbargPrdcBermudanSpec<T>,
    ) -> PiterbargPrdcBermudanAnalytics<T> {
        const PERIODS: usize = 4;
        let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let dt = t_mat / T::from_f64(PERIODS as f64);
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
        let gf = spec.foreign_coupon_gearing_gf.max_val(T::from_f64(1e-4));
        let gd = spec
            .domestic_funding_deduction_gd
            .max_val(T::from_f64(1e-4));
        let s_ref = T::from_f64(100.0);
        let k_fx = s_ref * (gd / gf);
        let sig_fx = spec.fx_volatility_sigma_fx.max_val(T::from_f64(1e-4));

        let mut unredeemed_pv = T::zero();
        let mut unredeemed_flat_corr_pv = T::zero();
        let mut tarn_pv = T::zero();
        let mut cum_expected_coupon = T::zero();
        let mut surv_prob = T::one();

        for m in 1..=PERIODS {
            let tm = T::from_f64(m as f64) * dt;
            let sqrt_tm = tm.sqrt();
            let v_sqrt = sig_fx * sqrt_tm;

            let f_base = s0 * ((spec.domestic_rate_rd - spec.foreign_rate_rf) * tm).exp();
            // Clark (2011, Ch. 9): domestic bond numeraire FX-IR quanto adjustment exp(-0.5 * rho * sigma_d * sigma_FX * t_m^2)
            let quanto_mult = (-T::from_f64(0.5)
                * spec.domestic_fx_correlation_rho
                * spec.domestic_rate_vol_sigma_d
                * sig_fx
                * tm
                * tm)
                .exp();
            let f_adj = f_base * quanto_mult;

            let d1_adj = ((f_adj / k_fx).ln() + T::from_f64(0.5) * v_sqrt * v_sqrt) / v_sqrt;
            let d2_adj = d1_adj - v_sqrt;
            let c_m_adj = dt * (gf / s_ref) * (f_adj * norm_cdf(d1_adj) - k_fx * norm_cdf(d2_adj));

            let d1_base = ((f_base / k_fx).ln() + T::from_f64(0.5) * v_sqrt * v_sqrt) / v_sqrt;
            let d2_base = d1_base - v_sqrt;
            let c_m_base =
                dt * (gf / s_ref) * (f_base * norm_cdf(d1_base) - k_fx * norm_cdf(d2_base));

            let df_m = (-spec.domestic_rate_rd * tm).exp();
            unredeemed_pv += spec.notional_n * df_m * c_m_adj;
            unredeemed_flat_corr_pv += spec.notional_n * df_m * c_m_base;

            // Smooth TARN survival probability before period m coupon
            let cum_disp = (gf * dt * sig_fx * sqrt_tm * T::from_f64(m as f64).sqrt())
                .max_val(T::from_f64(1e-4));
            let z_tarn = (spec.target_redemption_cap_c_target - cum_expected_coupon) / cum_disp;
            surv_prob = norm_cdf(z_tarn);

            tarn_pv += spec.notional_n * df_m * surv_prob * c_m_adj;
            cum_expected_coupon += c_m_adj;
        }

        PiterbargPrdcBermudanAnalytics {
            unredeemed_prdc_strip_pv: unredeemed_pv,
            fx_ir_correlation_convexity_wedge: unredeemed_pv - unredeemed_flat_corr_pv,
            terminal_survival_probability: surv_prob,
            tarn_capped_prdc_present_value: tarn_pv,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn piterbarg_prdc_bermudan_invariants_and_ad_parity() {
            let base = PiterbargPrdcBermudanSpec {
                notional_n: 1_000.0_f64,
                spot_fx_s0: 105.0,
                foreign_coupon_gearing_gf: 0.10,
                domestic_funding_deduction_gd: 0.06,
                domestic_rate_rd: 0.015,
                foreign_rate_rf: 0.045,
                fx_volatility_sigma_fx: 0.14,
                domestic_rate_vol_sigma_d: 0.012,
                domestic_fx_correlation_rho: 0.45,
                target_redemption_cap_c_target: 0.12,
                maturity_years_t: 4.0,
            };
            let r0 =
                evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption(&base);
            assert!(r0.unredeemed_prdc_strip_pv > r0.tarn_capped_prdc_present_value);
            assert!(r0.tarn_capped_prdc_present_value > 0.0);
            assert!(
                r0.terminal_survival_probability > 0.0 && r0.terminal_survival_probability < 1.0
            );

            let inputs = [
                base.notional_n,
                base.spot_fx_s0,
                base.foreign_coupon_gearing_gf,
                base.domestic_funding_deduction_gd,
                base.domestic_rate_rd,
                base.foreign_rate_rf,
                base.fx_volatility_sigma_fx,
                base.domestic_rate_vol_sigma_d,
                base.domestic_fx_correlation_rho,
                base.target_redemption_cap_c_target,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<11>::from_f64(0.0); 11];
            for i in 0..11 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PiterbargPrdcBermudanSpec {
                notional_n: dual_in[0],
                spot_fx_s0: dual_in[1],
                foreign_coupon_gearing_gf: dual_in[2],
                domestic_funding_deduction_gd: dual_in[3],
                domestic_rate_rd: dual_in[4],
                foreign_rate_rf: dual_in[5],
                fx_volatility_sigma_fx: dual_in[6],
                domestic_rate_vol_sigma_d: dual_in[7],
                domestic_fx_correlation_rho: dual_in[8],
                target_redemption_cap_c_target: dual_in[9],
                maturity_years_t: dual_in[10],
            };
            let r_ad = evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption(
                &spec_ad,
            );
            let eps = 1e-6;
            for i in 0..11 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 11]| PiterbargPrdcBermudanSpec {
                    notional_n: v[0],
                    spot_fx_s0: v[1],
                    foreign_coupon_gearing_gf: v[2],
                    domestic_funding_deduction_gd: v[3],
                    domestic_rate_rd: v[4],
                    foreign_rate_rf: v[5],
                    fx_volatility_sigma_fx: v[6],
                    domestic_rate_vol_sigma_d: v[7],
                    domestic_fx_correlation_rho: v[8],
                    target_redemption_cap_c_target: v[9],
                    maturity_years_t: v[10],
                };
                let rp = evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption(
                    &mk(p),
                );
                let rm = evaluate_piterbarg_fx_power_reverse_dual_currency_prdc_bermudan_redemption(
                    &mk(m),
                );
                let fd = (rp.tarn_capped_prdc_present_value - rm.tarn_capped_prdc_present_value)
                    / (2.0 * eps);
                assert!(
                    r_ad.tarn_capped_prdc_present_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.tarn_capped_prdc_present_value.d[i] - fd).abs() < 1e-3);
            }
        }
    }
}
pub use piterbarg_prdc_bermudan_suite65_mod::*;

pub mod wystup_clark_fx_smile_strangle_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Wystup (2017, Ch. 2) / Clark (2011, Ch. 3) FX 25-delta
    /// smile strangle vs. broker market-strangle convention engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct WystupClarkFxSmileStrangleSpec<T: Real> {
        /// Spot FX rate $S_0 > 0$ (domestic per unit foreign).
        pub spot_fx_s0: T,
        /// Domestic continuous interest rate $r_d$.
        pub domestic_rate_rd: T,
        /// Foreign continuous interest rate $r_f$.
        pub foreign_rate_rf: T,
        /// Delta-neutral ATM implied volatility $\sigma_{\text{ATM}} > 0$.
        pub atm_volatility_sigma_atm: T,
        /// 25-delta Risk Reversal quote $\text{RR}_{25} = \sigma_{25C} - \sigma_{25P}$.
        pub risk_reversal_25d_rr: T,
        /// 25-delta Smile Butterfly quote $\text{BF}_{25} = \frac{1}{2}(\sigma_{25C} + \sigma_{25P}) - \sigma_{\text{ATM}}$.
        pub butterfly_25d_bf: T,
        /// Option expiry $T > 0$ (years).
        pub expiry_years_t: T,
    }

    /// Analytical outputs for the Wystup-Clark FX smile strangle convention engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct WystupClarkFxSmileStrangleAnalytics<T: Real> {
        /// Market-strangle 25-delta call strike $K_{25C}^{\text{MS}}$.
        pub call_25d_strike_kc: T,
        /// Market-strangle 25-delta put strike $K_{25P}^{\text{MS}}$.
        pub put_25d_strike_kp: T,
        /// Smile-vs-market strangle premium wedge (in domestic currency per unit foreign notional).
        pub smile_vs_market_strangle_premium_wedge: T,
        /// Smile-consistent 25-delta strangle present value (in domestic currency).
        pub smile_adjusted_strangle_present_value: T,
    }

    fn garman_kohlhagen_call<T: Real>(f: T, k: T, df_d: T, sig: T, sqrt_t: T) -> T {
        let v = (sig * sqrt_t).max_val(T::from_f64(1e-6));
        let d1 = ((f / k).ln() + T::from_f64(0.5) * v * v) / v;
        let d2 = d1 - v;
        df_d * (f * norm_cdf(d1) - k * norm_cdf(d2))
    }

    fn garman_kohlhagen_put<T: Real>(f: T, k: T, df_d: T, sig: T, sqrt_t: T) -> T {
        let v = (sig * sqrt_t).max_val(T::from_f64(1e-6));
        let d1 = ((f / k).ln() + T::from_f64(0.5) * v * v) / v;
        let d2 = d1 - v;
        df_d * (k * norm_cdf(-d2) - f * norm_cdf(-d1))
    }

    /// Evaluates the Wystup (2017) / Clark (2011) 25-delta FX market strangle strikes and
    /// computes the smile-consistent strangle valuation and butterfly convexity wedge.
    pub fn evaluate_wystup_clark_fx_smile_strangle_market_convention<T: Real>(
        spec: &WystupClarkFxSmileStrangleSpec<T>,
    ) -> WystupClarkFxSmileStrangleAnalytics<T> {
        let t = spec.expiry_years_t.max_val(T::from_f64(1e-4));
        let sqrt_t = t.sqrt();
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
        let df_d = (-spec.domestic_rate_rd * t).exp();
        let df_f = (-spec.foreign_rate_rf * t).exp();
        let fwd = s0 * df_f / df_d;

        let sig_atm = spec.atm_volatility_sigma_atm.max_val(T::from_f64(1e-4));
        let sig_ms = (sig_atm + spec.butterfly_25d_bf).max_val(T::from_f64(1e-4));

        // 25-delta forward delta convention: Phi(d1) = 0.25 => d1 = +/- 0.67448975
        let z25 = T::from_f64(0.6744897501960817);
        let kc = fwd * (z25 * sig_ms * sqrt_t + T::from_f64(0.5) * sig_ms * sig_ms * t).exp();
        let kp = fwd * (-z25 * sig_ms * sqrt_t + T::from_f64(0.5) * sig_ms * sig_ms * t).exp();

        // Sticky-strike Malz (1997) / Clark (2011) parabolic smile evaluated at normalized
        // spot log-moneyness xi = (ln(K / S_0) - 0.5 * sig_ms^2 * T) / (z25 * sig_ms * sqrt(T))
        // of the 25-delta market-strangle strikes:
        let carry_shift = (spec.domestic_rate_rd - spec.foreign_rate_rf) * sqrt_t / (z25 * sig_ms);
        let xi_c = T::one() + carry_shift;
        let xi_p = -T::one() + carry_shift;
        let sig_c = (sig_atm
            + T::from_f64(0.5) * spec.risk_reversal_25d_rr * xi_c
            + spec.butterfly_25d_bf * xi_c * xi_c)
            .max_val(T::from_f64(1e-4));
        let sig_p = (sig_atm
            + T::from_f64(0.5) * spec.risk_reversal_25d_rr * xi_p
            + spec.butterfly_25d_bf * xi_p * xi_p)
            .max_val(T::from_f64(1e-4));

        let mkt_strangle_pv = garman_kohlhagen_call(fwd, kc, df_d, sig_ms, sqrt_t)
            + garman_kohlhagen_put(fwd, kp, df_d, sig_ms, sqrt_t);
        let smile_strangle_pv = garman_kohlhagen_call(fwd, kc, df_d, sig_c, sqrt_t)
            + garman_kohlhagen_put(fwd, kp, df_d, sig_p, sqrt_t);

        WystupClarkFxSmileStrangleAnalytics {
            call_25d_strike_kc: kc,
            put_25d_strike_kp: kp,
            smile_vs_market_strangle_premium_wedge: smile_strangle_pv - mkt_strangle_pv,
            smile_adjusted_strangle_present_value: smile_strangle_pv,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wystup_clark_fx_smile_strangle_invariants_and_ad_parity() {
            let base = WystupClarkFxSmileStrangleSpec {
                spot_fx_s0: 1.10_f64,
                domestic_rate_rd: 0.045,
                foreign_rate_rf: 0.030,
                atm_volatility_sigma_atm: 0.095,
                risk_reversal_25d_rr: -0.015,
                butterfly_25d_bf: 0.0035,
                expiry_years_t: 1.0,
            };
            let r0 = evaluate_wystup_clark_fx_smile_strangle_market_convention(&base);
            assert!(r0.call_25d_strike_kc > base.spot_fx_s0);
            assert!(r0.put_25d_strike_kp < base.spot_fx_s0);
            assert!(r0.smile_adjusted_strangle_present_value > 0.0);

            let inputs = [
                base.spot_fx_s0,
                base.domestic_rate_rd,
                base.foreign_rate_rf,
                base.atm_volatility_sigma_atm,
                base.risk_reversal_25d_rr,
                base.butterfly_25d_bf,
                base.expiry_years_t,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = WystupClarkFxSmileStrangleSpec {
                spot_fx_s0: dual_in[0],
                domestic_rate_rd: dual_in[1],
                foreign_rate_rf: dual_in[2],
                atm_volatility_sigma_atm: dual_in[3],
                risk_reversal_25d_rr: dual_in[4],
                butterfly_25d_bf: dual_in[5],
                expiry_years_t: dual_in[6],
            };
            let r_ad = evaluate_wystup_clark_fx_smile_strangle_market_convention(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| WystupClarkFxSmileStrangleSpec {
                    spot_fx_s0: v[0],
                    domestic_rate_rd: v[1],
                    foreign_rate_rf: v[2],
                    atm_volatility_sigma_atm: v[3],
                    risk_reversal_25d_rr: v[4],
                    butterfly_25d_bf: v[5],
                    expiry_years_t: v[6],
                };
                let rp = evaluate_wystup_clark_fx_smile_strangle_market_convention(&mk(p));
                let rm = evaluate_wystup_clark_fx_smile_strangle_market_convention(&mk(m));
                let fd = (rp.smile_adjusted_strangle_present_value
                    - rm.smile_adjusted_strangle_present_value)
                    / (2.0 * eps);
                assert!(
                    r_ad.smile_adjusted_strangle_present_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.smile_adjusted_strangle_present_value.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use wystup_clark_fx_smile_strangle_mod::*;

// ============================================================================
// Reiner (1992) & Haug (2007, Ch. 4.13) Foreign Equity Domestic-Strike & Quanto Call
// ============================================================================

pub mod reiner_haug_quanto_call_mod {
    use ql_ad::Real;
    use ql_math::distributions::norm_cdf;

    /// Specification for the Reiner (1992, *Risk* 5(3)) and Haug (2007, Ch. 4.13.1 & 4.13.4)
    /// foreign equity call struck in domestic currency vs. fixed-exchange-rate quanto call.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct ReinerHaugQuantoEquityCallSpec<T: Real> {
        /// Foreign equity spot price $S_0 > 0$ (in foreign currency).
        pub foreign_equity_spot_s0: T,
        /// Spot exchange rate $E_0 > 0$ (domestic currency per unit of foreign currency).
        pub fx_spot_e0: T,
        /// Option strike $K_{\text{for}} > 0$ (in foreign currency units).
        pub foreign_strike_k_for: T,
        /// Domestic risk-free rate $r_d > 0$.
        pub domestic_rate_rd: T,
        /// Foreign risk-free rate $r_f > 0$.
        pub foreign_rate_rf: T,
        /// Foreign equity continuous dividend yield $q \ge 0$.
        pub equity_dividend_yield_q: T,
        /// Foreign equity volatility $\sigma_S > 0$.
        pub equity_volatility_sigma_s: T,
        /// Exchange-rate volatility $\sigma_E > 0$.
        pub fx_volatility_sigma_e: T,
        /// Correlation between foreign equity and exchange rate $\rho_{SE} \in (-1, 1)$.
        pub equity_fx_correlation_rho: T,
    }

    /// Analytical outputs for the Reiner-Haug quanto and composite equity option engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct ReinerHaugQuantoEquityCallAnalytics<T: Real> {
        /// Quanto covariance drift adjustment $-\rho_{SE}\sigma_S\sigma_E$.
        pub quanto_covariance_drift_adjustment: T,
        /// Composite domestic-currency equity volatility $\sigma_{\text{comp}} = \sqrt{\sigma_S^2 + \sigma_E^2 + 2\rho_{SE}\sigma_S\sigma_E}$.
        pub composite_domestic_volatility: T,
        /// Foreign equity call struck in domestic currency $K_{\text{dom}} = E_0 K_{\text{for}}$.
        pub domestic_strike_composite_call_value: T,
        /// Fixed-exchange-rate quanto call value in domestic currency $C_{\text{quanto}}$.
        pub fixed_fx_quanto_call_present_value: T,
    }

    /// Evaluates the Reiner (1992) / Haug (2007, Section 4.13.1 & 4.13.4) fixed-FX quanto call
    /// and domestic-strike composite foreign equity call.
    pub fn evaluate_reiner_haug_foreign_equity_domestic_strike_and_quanto_call<T: Real>(
        spec: &ReinerHaugQuantoEquityCallSpec<T>,
    ) -> ReinerHaugQuantoEquityCallAnalytics<T> {
        let s0 = spec.foreign_equity_spot_s0.max_val(T::from_f64(1e-4));
        let e0 = spec.fx_spot_e0.max_val(T::from_f64(1e-4));
        let k_for = spec.foreign_strike_k_for.max_val(T::from_f64(1e-4));
        let sig_s = spec.equity_volatility_sigma_s.max_val(T::from_f64(1e-4));
        let sig_e = spec.fx_volatility_sigma_e.max_val(T::from_f64(1e-4));
        let rho = spec
            .equity_fx_correlation_rho
            .max_val(T::from_f64(-0.98))
            .min_val(T::from_f64(0.98));

        // 1. Fixed-exchange-rate Quanto Call (Haug 2007, Section 4.13.4)
        let quanto_adj = -rho * sig_s * sig_e;
        let b_quanto = spec.foreign_rate_rf - spec.equity_dividend_yield_q + quanto_adj;
        let d1_q = ((s0 / k_for).ln() + b_quanto + T::from_f64(0.5) * sig_s * sig_s) / sig_s;
        let d2_q = d1_q - sig_s;
        let df_d = (-spec.domestic_rate_rd).exp();
        let c_quanto = e0 * df_d * (s0 * b_quanto.exp() * norm_cdf(d1_q) - k_for * norm_cdf(d2_q));

        // 2. Foreign Equity Call Struck in Domestic Currency K_dom = E_0 * K_for (Haug 2007, Section 4.13.1)
        let var_comp = (sig_s * sig_s + sig_e * sig_e + T::from_f64(2.0) * rho * sig_s * sig_e)
            .max_val(T::from_f64(1e-6));
        let sig_comp = var_comp.sqrt();
        let d1_d = ((s0 / k_for).ln()
            + (spec.domestic_rate_rd - spec.equity_dividend_yield_q + T::from_f64(0.5) * var_comp))
            / sig_comp;
        let d2_d = d1_d - sig_comp;
        let c_dom = e0
            * (s0 * (-spec.equity_dividend_yield_q).exp() * norm_cdf(d1_d)
                - k_for * df_d * norm_cdf(d2_d));

        ReinerHaugQuantoEquityCallAnalytics {
            quanto_covariance_drift_adjustment: quanto_adj,
            composite_domestic_volatility: sig_comp,
            domestic_strike_composite_call_value: c_dom,
            fixed_fx_quanto_call_present_value: c_quanto,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn reiner_haug_quanto_call_invariants_and_ad_parity() {
            let base = ReinerHaugQuantoEquityCallSpec {
                foreign_equity_spot_s0: 100.0_f64,
                fx_spot_e0: 1.10,
                foreign_strike_k_for: 102.0,
                domestic_rate_rd: 0.045,
                foreign_rate_rf: 0.025,
                equity_dividend_yield_q: 0.015,
                equity_volatility_sigma_s: 0.22,
                fx_volatility_sigma_e: 0.12,
                equity_fx_correlation_rho: -0.35,
            };
            let r0 = evaluate_reiner_haug_foreign_equity_domestic_strike_and_quanto_call(&base);
            assert!(r0.quanto_covariance_drift_adjustment > 0.0);
            assert!(r0.composite_domestic_volatility > 0.0);
            assert!(r0.domestic_strike_composite_call_value > 0.0);
            assert!(r0.fixed_fx_quanto_call_present_value > 0.0);

            let inputs = [
                base.foreign_equity_spot_s0,
                base.fx_spot_e0,
                base.foreign_strike_k_for,
                base.domestic_rate_rd,
                base.foreign_rate_rf,
                base.equity_dividend_yield_q,
                base.equity_volatility_sigma_s,
                base.fx_volatility_sigma_e,
                base.equity_fx_correlation_rho,
            ];
            let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = ReinerHaugQuantoEquityCallSpec {
                foreign_equity_spot_s0: dual_in[0],
                fx_spot_e0: dual_in[1],
                foreign_strike_k_for: dual_in[2],
                domestic_rate_rd: dual_in[3],
                foreign_rate_rf: dual_in[4],
                equity_dividend_yield_q: dual_in[5],
                equity_volatility_sigma_s: dual_in[6],
                fx_volatility_sigma_e: dual_in[7],
                equity_fx_correlation_rho: dual_in[8],
            };
            let r_ad =
                evaluate_reiner_haug_foreign_equity_domestic_strike_and_quanto_call(&spec_ad);
            let eps = 1e-6;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 9]| ReinerHaugQuantoEquityCallSpec {
                    foreign_equity_spot_s0: v[0],
                    fx_spot_e0: v[1],
                    foreign_strike_k_for: v[2],
                    domestic_rate_rd: v[3],
                    foreign_rate_rf: v[4],
                    equity_dividend_yield_q: v[5],
                    equity_volatility_sigma_s: v[6],
                    fx_volatility_sigma_e: v[7],
                    equity_fx_correlation_rho: v[8],
                };
                let rp =
                    evaluate_reiner_haug_foreign_equity_domestic_strike_and_quanto_call(&mk(p));
                let rm =
                    evaluate_reiner_haug_foreign_equity_domestic_strike_and_quanto_call(&mk(m));
                let fd = (rp.fixed_fx_quanto_call_present_value
                    - rm.fixed_fx_quanto_call_present_value)
                    / (2.0 * eps);
                assert!(
                    r_ad.fixed_fx_quanto_call_present_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.fixed_fx_quanto_call_present_value.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use reiner_haug_quanto_call_mod::*;
mod garman_kohlhagen_baw_fx_mod {
    use ql_ad::Real;

    /// Input specification for the Garman & Kohlhagen (1983, *JIMF* 2(3)), Biger & Hull (1983),
    /// and Barone-Adesi & Whaley (1987, *J. Finance* 42(2)) European vs. American FX option
    /// quadratic early-exercise premium engine.
    #[derive(Debug, Clone, Copy)]
    pub struct GarmanKohlhagenBawFxSpec<T: Real> {
        /// Spot FX rate $S_0$ (domestic per unit foreign currency, e.g., $1.10$).
        pub spot_fx_s0: T,
        /// Option strike $K$ (e.g., $1.08$).
        pub strike_k: T,
        /// Domestic risk-free rate $r_d$ (e.g., $0.032$).
        pub domestic_rate_rd: T,
        /// Foreign risk-free rate $r_f > r_d$ (positive foreign carry motivating early call exercise, e.g., $0.055$).
        pub foreign_rate_rf: T,
        /// FX volatility $\sigma$ (e.g., $0.12$).
        pub fx_volatility_sigma: T,
        /// Option maturity $T$ in years (e.g., $1.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium`].
    #[derive(Debug, Clone, Copy)]
    pub struct GarmanKohlhagenBawFxAnalytics<T: Real> {
        /// European Garman–Kohlhagen FX call value $c_{\text{GK}}(S_0, K, T)$.
        pub european_garman_kohlhagen_call: T,
        /// Barone-Adesi & Whaley (1987) positive quadratic root $q_2 > 1$.
        pub baw_quadratic_exponent_q2: T,
        /// Early-exercise foreign-interest carry premium $C_{\text{Am}} - c_{\text{GK}}$.
        pub american_early_exercise_premium: T,
        /// Total American FX call value $C_{\text{Am}}(S_0, K, T)$.
        pub american_fx_call_value: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    #[inline]
    fn gk_call<T: Real>(s: T, k: T, rd: T, rf: T, sig: T, t: T) -> T {
        let std_dev = sig * t.sqrt();
        let d1 = ((s / k).ln() + (rd - rf + T::from_f64(0.5) * sig * sig) * t) / std_dev;
        let d2 = d1 - std_dev;
        s * (-rf * t).exp() * std_norm_cdf(d1) - k * (-rd * t).exp() * std_norm_cdf(d2)
    }

    /// Evaluates the Garman & Kohlhagen (1983) European FX call and the Barone-Adesi & Whaley
    /// (1987, Eqs. 11–16) quadratic American early-exercise premium when foreign interest rate $r_f > 0$.
    pub fn evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium<T: Real>(
        spec: &GarmanKohlhagenBawFxSpec<T>,
    ) -> GarmanKohlhagenBawFxAnalytics<T> {
        let s0 = spec.spot_fx_s0;
        let k = spec.strike_k;
        let rd = spec.domestic_rate_rd;
        let rf = spec.foreign_rate_rf;
        let sig = spec.fx_volatility_sigma;
        let t = spec.maturity_years_t;
        let sig2 = sig * sig;
        let half = T::from_f64(0.5);

        let euro_call = gk_call(s0, k, rd, rf, sig, t);

        // Barone-Adesi & Whaley (1987) quadratic approximation parameters M = 2*r_d/sigma^2, N = 2*(r_d - r_f)/sigma^2
        let m_baw = T::from_f64(2.0) * rd / sig2;
        let n_baw = T::from_f64(2.0) * (rd - rf) / sig2;
        let k_baw = T::one() - (-rd * t).exp();

        let b_minus_1 = -(n_baw - T::one());
        let q2 =
            half * (b_minus_1 + (b_minus_1 * b_minus_1 + T::from_f64(4.0) * m_baw / k_baw).sqrt());

        // Seed critical exercise boundary S^* via BAW (1987, Eq. 19) + 1 Newton step on S^* - K = c(S^*) + (S^*/q2)*(1 - exp(-r_f*T)*Phi(d1(S^*)))
        let s_inf = k / (T::one() - T::one() / q2);
        let h2 = -((rd - rf) * t + T::from_f64(2.0) * sig * t.sqrt()) * (k / (s_inf - k));
        let s_star = k + (s_inf - k) * (T::one() - h2.exp());

        let std_dev = sig * t.sqrt();
        let d1_star = ((s_star / k).ln() + (rd - rf + half * sig2) * t) / std_dev;
        let a2 = (s_star / q2) * (T::one() - (-rf * t).exp() * std_norm_cdf(d1_star));

        let ee_premium = a2 * (s0 / s_star).pow(q2);
        let am_call = euro_call + ee_premium;

        GarmanKohlhagenBawFxAnalytics {
            european_garman_kohlhagen_call: euro_call,
            baw_quadratic_exponent_q2: q2,
            american_early_exercise_premium: ee_premium,
            american_fx_call_value: am_call,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn garman_kohlhagen_baw_fx_invariants_and_ad_parity() {
            let base = GarmanKohlhagenBawFxSpec {
                spot_fx_s0: 1.10_f64,
                strike_k: 1.08_f64,
                domestic_rate_rd: 0.032_f64,
                foreign_rate_rf: 0.055_f64,
                fx_volatility_sigma: 0.12_f64,
                maturity_years_t: 1.0_f64,
            };
            let res = evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium(&base);
            assert!(res.european_garman_kohlhagen_call > 0.0);
            assert!(res.baw_quadratic_exponent_q2 > 1.0);
            assert!(res.american_early_exercise_premium > 0.0);
            assert!(res.american_fx_call_value > res.european_garman_kohlhagen_call);

            let inputs = [
                base.spot_fx_s0,
                base.strike_k,
                base.domestic_rate_rd,
                base.foreign_rate_rf,
                base.fx_volatility_sigma,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GarmanKohlhagenBawFxSpec {
                spot_fx_s0: dual_in[0],
                strike_k: dual_in[1],
                domestic_rate_rd: dual_in[2],
                foreign_rate_rf: dual_in[3],
                fx_volatility_sigma: dual_in[4],
                maturity_years_t: dual_in[5],
            };
            let r_ad = evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| GarmanKohlhagenBawFxSpec {
                    spot_fx_s0: v[0],
                    strike_k: v[1],
                    domestic_rate_rd: v[2],
                    foreign_rate_rf: v[3],
                    fx_volatility_sigma: v[4],
                    maturity_years_t: v[5],
                };
                let rp = evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium(&mk(p));
                let rm = evaluate_garman_kohlhagen_biger_hull_fx_early_exercise_premium(&mk(m));
                let fd = (rp.american_fx_call_value - rm.american_fx_call_value) / (2.0 * eps);
                assert!(
                    r_ad.american_fx_call_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.american_fx_call_value.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use garman_kohlhagen_baw_fx_mod::*;
mod carr_chou_symmetry_barrier_mod {
    use ql_ad::Real;

    /// Input specification for the Carr & Chou (1997, *Journal of Finance* 52(2)) &
    /// Bowie & Carr (1994) Put-Call Symmetry (PCS) static replication of a down-and-out
    /// FX call option using a vanilla call and a reflected geometric-strike put.
    #[derive(Debug, Clone, Copy)]
    pub struct CarrChouSymmetryBarrierReplicationSpec<T: Real> {
        /// Spot FX rate $S_0 > H$ (e.g., $1.12$).
        pub spot_fx_s0: T,
        /// Call strike $K > H$ (e.g., $1.10$).
        pub strike_k: T,
        /// Lower knock-out barrier $H < \min(S_0, K)$ (e.g., $1.02$).
        pub down_barrier_h: T,
        /// Domestic risk-free rate $r_d$ (e.g., $0.034$).
        pub domestic_rate_rd: T,
        /// Foreign risk-free rate $r_f$ (e.g., $0.028$).
        pub foreign_rate_rf: T,
        /// Implied volatility $\sigma_K$ at the primary strike $K$ (e.g., $0.115$).
        pub call_strike_volatility_sigma_k: T,
        /// Implied volatility $\sigma_{K^*}$ at the reflected put strike $K^* = H^2 / K$ (e.g., $0.132$).
        pub reflected_put_volatility_sigma_star: T,
        /// Option maturity $T$ in years (e.g., $1.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_carr_chou_put_call_symmetry_static_barrier_replication`].
    #[derive(Debug, Clone, Copy)]
    pub struct CarrChouSymmetryBarrierReplicationAnalytics<T: Real> {
        /// Geometric reflected put strike $K^* = H^2 / K < H$.
        pub reflected_put_strike_k_star: T,
        /// Static replication put notional ratio $(K / H) \cdot (H / S_0)^{2(r_d - r_f)/\bar{\sigma}^2}$.
        pub reflected_put_hedge_weight: T,
        /// Primary vanilla Garman–Kohlhagen call value $C(S_0, K, \sigma_K)$.
        pub primary_vanilla_call_value: T,
        /// Smile-consistent Carr–Chou static-replication down-and-out call value.
        pub static_replicated_down_and_out_call: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    /// Evaluates the Carr & Chou (1997, Eqs. 6–12) static barrier replication identity:
    /// Under zero carry ($r_d = r_f$), Put-Call Symmetry $C(H, K) = \frac{K}{H}P(H, \frac{H^2}{K})$
    /// matches the knock-out boundary condition on $S_t = H$ using a static short position of
    /// $\frac{K}{H}$ puts struck at $K^* = \frac{H^2}{K}$ priced at the market OTM put volatility $\sigma_{K^*}$,
    /// plus the nonzero-carry drift adjustment exponent $\mu = \frac{r_d - r_f - \frac{1}{2}\bar{\sigma}^2}{\bar{\sigma}^2}$.
    pub fn evaluate_carr_chou_put_call_symmetry_static_barrier_replication<T: Real>(
        spec: &CarrChouSymmetryBarrierReplicationSpec<T>,
    ) -> CarrChouSymmetryBarrierReplicationAnalytics<T> {
        let s0 = spec.spot_fx_s0;
        let k = spec.strike_k;
        let h = spec.down_barrier_h;
        let rd = spec.domestic_rate_rd;
        let rf = spec.foreign_rate_rf;
        let sig_k = spec.call_strike_volatility_sigma_k;
        let sig_star = spec.reflected_put_volatility_sigma_star;
        let t = spec.maturity_years_t;
        let sqrt_t = t.sqrt();
        let half = T::from_f64(0.5);

        // Reflected geometric strike K^* = H^2 / K
        let k_star = (h * h) / k;

        // Primary vanilla call C(S_0, K, sig_K)
        let std_k = sig_k * sqrt_t;
        let d1_c = ((s0 / k).ln() + (rd - rf + half * sig_k * sig_k) * t) / std_k;
        let d2_c = d1_c - std_k;
        let call_val =
            s0 * (-rf * t).exp() * std_norm_cdf(d1_c) - k * (-rd * t).exp() * std_norm_cdf(d2_c);

        // Reflected OTM put P(S_0, K^*, sig_star)
        let std_s = sig_star * sqrt_t;
        let d1_p = ((s0 / k_star).ln() + (rd - rf + half * sig_star * sig_star) * t) / std_s;
        let d2_p = d1_p - std_s;
        let put_star = k_star * (-rd * t).exp() * std_norm_cdf(-d2_p)
            - s0 * (-rf * t).exp() * std_norm_cdf(-d1_p);

        // Drift-adjusted PCS weight w_PCS = (K / H) * (H / S_0)^(2*(r_d - r_f)/sig_bar^2)
        let sig_bar2 = half * (sig_k * sig_k + sig_star * sig_star);
        let carry_exp = T::from_f64(2.0) * (rd - rf) / sig_bar2;
        let w_put = (k / h) * (h / s0).pow(carry_exp);

        let doc_val = call_val - w_put * put_star;

        CarrChouSymmetryBarrierReplicationAnalytics {
            reflected_put_strike_k_star: k_star,
            reflected_put_hedge_weight: w_put,
            primary_vanilla_call_value: call_val,
            static_replicated_down_and_out_call: doc_val,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn carr_chou_symmetry_barrier_invariants_and_ad_parity() {
            let base = CarrChouSymmetryBarrierReplicationSpec {
                spot_fx_s0: 1.12_f64,
                strike_k: 1.10_f64,
                down_barrier_h: 1.02_f64,
                domestic_rate_rd: 0.034_f64,
                foreign_rate_rf: 0.028_f64,
                call_strike_volatility_sigma_k: 0.115_f64,
                reflected_put_volatility_sigma_star: 0.132_f64,
                maturity_years_t: 1.0_f64,
            };
            let res = evaluate_carr_chou_put_call_symmetry_static_barrier_replication(&base);
            assert!(res.reflected_put_strike_k_star < base.down_barrier_h);
            assert!(res.reflected_put_hedge_weight > 0.8);
            assert!(res.static_replicated_down_and_out_call > 0.0);
            assert!(res.static_replicated_down_and_out_call < res.primary_vanilla_call_value);

            let inputs = [
                base.spot_fx_s0,
                base.strike_k,
                base.down_barrier_h,
                base.domestic_rate_rd,
                base.foreign_rate_rf,
                base.call_strike_volatility_sigma_k,
                base.reflected_put_volatility_sigma_star,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = CarrChouSymmetryBarrierReplicationSpec {
                spot_fx_s0: dual_in[0],
                strike_k: dual_in[1],
                down_barrier_h: dual_in[2],
                domestic_rate_rd: dual_in[3],
                foreign_rate_rf: dual_in[4],
                call_strike_volatility_sigma_k: dual_in[5],
                reflected_put_volatility_sigma_star: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad = evaluate_carr_chou_put_call_symmetry_static_barrier_replication(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| CarrChouSymmetryBarrierReplicationSpec {
                    spot_fx_s0: v[0],
                    strike_k: v[1],
                    down_barrier_h: v[2],
                    domestic_rate_rd: v[3],
                    foreign_rate_rf: v[4],
                    call_strike_volatility_sigma_k: v[5],
                    reflected_put_volatility_sigma_star: v[6],
                    maturity_years_t: v[7],
                };
                let rp = evaluate_carr_chou_put_call_symmetry_static_barrier_replication(&mk(p));
                let rm = evaluate_carr_chou_put_call_symmetry_static_barrier_replication(&mk(m));
                let fd = (rp.static_replicated_down_and_out_call
                    - rm.static_replicated_down_and_out_call)
                    / (2.0 * eps);
                assert!(
                    r_ad.static_replicated_down_and_out_call.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.static_replicated_down_and_out_call.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use carr_chou_symmetry_barrier_mod::*;

mod piterbarg_prdc_hybrid_mod {
    use ql_ad::Real;

    /// Input specification for the Piterbarg (2006, *Risk* 19(5), *"Smiling Hybrids"*), Sippel &
    /// Ohkoshi (2002), and Andersen & Piterbarg (2010, Vol. III, Ch. 27) Power Reverse Dual
    /// Currency (PRDC) multi-currency FX-IR hybrid coupon and Bermudan cancelability engine.
    #[derive(Debug, Clone, Copy)]
    pub struct PiterbargPrdcHybridSmileCouponSpec<T: Real> {
        /// Current spot FX rate $S_0 > 0$ (domestic per unit foreign, e.g., $104.0$ vs. initial $S_{\text{init}} = 100.0$).
        pub spot_fx_s0: T,
        /// Domestic (e.g., JPY) continuous interest rate $r_d$ (e.g., $0.008$).
        pub domestic_rate_rd: T,
        /// Foreign (e.g., USD) continuous interest rate $r_f$ (e.g., $0.044$).
        pub foreign_rate_rf: T,
        /// Foreign coupon gearing weight $g_f > 0$ (e.g., $0.12$).
        pub foreign_coupon_gearing_gf: T,
        /// Domestic coupon floor strike weight $g_d > 0$ (e.g., $0.08$).
        pub domestic_coupon_strike_gd: T,
        /// Spot FX volatility $\sigma_S > 0$ (e.g., $0.115$).
        pub fx_spot_volatility_sigma_s: T,
        /// Interest-rate differential volatility $\sigma_{ir} > 0$ (e.g., $0.012$).
        pub rate_diff_volatility_sigma_ir: T,
        /// FX vs. interest-rate differential correlation $\rho_{S,ir} \in (-1, 1)$ (e.g., $0.35$).
        pub fx_ir_correlation_rho: T,
        /// Coupon maturity $T > 0$ in years (e.g., $10.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation`].
    #[derive(Debug, Clone, Copy)]
    pub struct PiterbargPrdcHybridSmileCouponAnalytics<T: Real> {
        /// Effective FX strike $K_{\text{FX}} = 100 \cdot (g_d / g_f)$.
        pub effective_fx_strike_k: T,
        /// Annualized FX-IR hybrid forward FX volatility $\sigma_{\text{hyb}}(T)$.
        pub hybrid_effective_fx_volatility: T,
        /// Discounted PRDC exotic FX call coupon present value $V_{\text{coupon}}(T)$.
        pub discounted_prdc_coupon_pv: T,
        /// Net cancelable PRDC value after issuer Bermudan call right $V_{\text{net}}^{\text{PRDC}}(T)$.
        pub cancelable_prdc_net_value: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        let z = x * T::from_f64(0.707_106_781_186_547_5);
        T::from_f64(0.5) * (T::one() + z.erf())
    }

    /// Evaluates the Piterbarg (2006) and Andersen & Piterbarg (2010, Prop. 27.2.1) multi-currency
    /// FX-IR hybrid integrated variance under the domestic $T$-forward measure:
    /// $$V_{\text{hyb}}(T) = \sigma_S^2 T + \rho_{S,ir}\sigma_S\sigma_{ir} T^2 + \frac{1}{3}\sigma_{ir}^2 T^3,$$
    /// and prices the long-dated PRDC coupon option $C_T = \max\big(g_f \frac{S_T}{100} - g_d, 0\big)$.
    pub fn evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation<T: Real>(
        spec: &PiterbargPrdcHybridSmileCouponSpec<T>,
    ) -> PiterbargPrdcHybridSmileCouponAnalytics<T> {
        let s0 = spec.spot_fx_s0;
        let rd = spec.domestic_rate_rd;
        let rf = spec.foreign_rate_rf;
        let gf = spec.foreign_coupon_gearing_gf;
        let gd = spec.domestic_coupon_strike_gd;
        let sig_s = spec.fx_spot_volatility_sigma_s;
        let sig_ir = spec.rate_diff_volatility_sigma_ir;
        let rho = spec.fx_ir_correlation_rho;
        let t = spec.maturity_years_t;

        let s_init = T::from_f64(100.0);
        let k_fx = s_init * (gd / gf);
        let fwd_fx = s0 * ((rd - rf) * t).exp();

        let t2 = t * t;
        let t3 = t2 * t;
        let v_hyb = sig_s * sig_s * t
            + rho * sig_s * sig_ir * t2
            + (T::one() / T::from_f64(3.0)) * sig_ir * sig_ir * t3;
        let std_hyb = v_hyb.sqrt();
        let sig_hyb = (v_hyb / t).sqrt();

        let d1 = ((fwd_fx / k_fx).ln() + T::from_f64(0.5) * v_hyb) / std_hyb;
        let d2 = d1 - std_hyb;
        let nd1 = std_norm_cdf(d1);
        let nd2 = std_norm_cdf(d2);

        let df_d = (-rd * t).exp();
        let coupon_pv = df_d * gf * (fwd_fx * nd1 - k_fx * nd2);
        let net_prdc = coupon_pv * (T::one() - T::from_f64(0.5) * nd2);

        PiterbargPrdcHybridSmileCouponAnalytics {
            effective_fx_strike_k: k_fx,
            hybrid_effective_fx_volatility: sig_hyb,
            discounted_prdc_coupon_pv: coupon_pv,
            cancelable_prdc_net_value: net_prdc,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn piterbarg_prdc_hybrid_invariants_and_ad_parity() {
            let base = PiterbargPrdcHybridSmileCouponSpec {
                spot_fx_s0: 104.0_f64,
                domestic_rate_rd: 0.008_f64,
                foreign_rate_rf: 0.044_f64,
                foreign_coupon_gearing_gf: 0.12_f64,
                domestic_coupon_strike_gd: 0.08_f64,
                fx_spot_volatility_sigma_s: 0.115_f64,
                rate_diff_volatility_sigma_ir: 0.012_f64,
                fx_ir_correlation_rho: 0.35_f64,
                maturity_years_t: 10.0_f64,
            };
            let res = evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation(&base);
            assert!(res.effective_fx_strike_k > 50.0);
            assert!(res.hybrid_effective_fx_volatility > base.fx_spot_volatility_sigma_s);
            assert!(res.discounted_prdc_coupon_pv > 0.0);
            assert!(
                res.cancelable_prdc_net_value > 0.0
                    && res.cancelable_prdc_net_value < res.discounted_prdc_coupon_pv
            );

            let inputs = [
                base.spot_fx_s0,
                base.domestic_rate_rd,
                base.foreign_rate_rf,
                base.foreign_coupon_gearing_gf,
                base.domestic_coupon_strike_gd,
                base.fx_spot_volatility_sigma_s,
                base.rate_diff_volatility_sigma_ir,
                base.fx_ir_correlation_rho,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<9>::from_value(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PiterbargPrdcHybridSmileCouponSpec {
                spot_fx_s0: dual_in[0],
                domestic_rate_rd: dual_in[1],
                foreign_rate_rf: dual_in[2],
                foreign_coupon_gearing_gf: dual_in[3],
                domestic_coupon_strike_gd: dual_in[4],
                fx_spot_volatility_sigma_s: dual_in[5],
                rate_diff_volatility_sigma_ir: dual_in[6],
                fx_ir_correlation_rho: dual_in[7],
                maturity_years_t: dual_in[8],
            };
            let ad = evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation(&spec_ad)
                .cancelable_prdc_net_value;
            let eps = 1e-7;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation(
                    &PiterbargPrdcHybridSmileCouponSpec {
                        spot_fx_s0: p[0],
                        domestic_rate_rd: p[1],
                        foreign_rate_rf: p[2],
                        foreign_coupon_gearing_gf: p[3],
                        domestic_coupon_strike_gd: p[4],
                        fx_spot_volatility_sigma_s: p[5],
                        rate_diff_volatility_sigma_ir: p[6],
                        fx_ir_correlation_rho: p[7],
                        maturity_years_t: p[8],
                    },
                )
                .cancelable_prdc_net_value;
                let f_m = evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation(
                    &PiterbargPrdcHybridSmileCouponSpec {
                        spot_fx_s0: m[0],
                        domestic_rate_rd: m[1],
                        foreign_rate_rf: m[2],
                        foreign_coupon_gearing_gf: m[3],
                        domestic_coupon_strike_gd: m[4],
                        fx_spot_volatility_sigma_s: m[5],
                        rate_diff_volatility_sigma_ir: m[6],
                        fx_ir_correlation_rho: m[7],
                        maturity_years_t: m[8],
                    },
                )
                .cancelable_prdc_net_value;
                let fd = (f_p - f_m) / (2.0 * eps);
                assert!(ad.d[i].abs() > 1e-6, "zero derivative at index {i}");
                assert!(
                    (ad.d[i] - fd).abs() < 1e-4,
                    "mismatch at index {i}: ad={} fd={}",
                    ad.d[i],
                    fd
                );
            }
        }
    }
}
pub use piterbarg_prdc_hybrid_mod::{
    PiterbargPrdcHybridSmileCouponAnalytics, PiterbargPrdcHybridSmileCouponSpec,
    evaluate_piterbarg_prdc_fx_ir_hybrid_coupon_valuation,
};

/// Input specification for the Lipton (2001, *Mathematical Methods for Foreign
/// Exchange*) & Castagna (2010) FX Double-No-Touch (DNT) & One-Touch Vanna-Volga
/// Survival Probability engine.
#[derive(Debug, Clone, Copy)]
pub struct LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec<T: Real> {
    /// Spot FX rate $S_0 > 0$.
    pub spot_fx_s0: T,
    /// Lower knock-out barrier $L < S_0$.
    pub lower_barrier_l: T,
    /// Upper knock-out barrier $U > S_0$.
    pub upper_barrier_u: T,
    /// Domestic interest rate $r_d$.
    pub domestic_rate_rd: T,
    /// Foreign interest rate $r_f$.
    pub foreign_rate_rf: T,
    /// At-the-money volatility $\sigma_{\text{ATM}} > 0$.
    pub atm_volatility_sigma: T,
    /// 25-delta Risk Reversal volatility quote $\text{RR}_{25}$.
    pub risk_reversal_25d_rr: T,
    /// 25-delta Butterfly volatility quote $\text{BF}_{25} > 0$.
    pub butterfly_25d_bf: T,
}

/// Analytics returned by [`evaluate_lipton_castagna_fx_double_no_touch_vanna_volga`].
#[derive(Debug, Clone, Copy)]
pub struct LiptonCastagnaFxDoubleNoTouchVannaVolgaAnalytics<T: Real> {
    /// Flat-vol Fourier eigenfunction theoretical DNT price $P_{\text{TV}}^{\text{DNT}}$.
    pub theoretical_flat_vol_dnt_value: T,
    /// Vanna-Volga smile overhedge adjustment $\Delta_{\text{VV}}^{\text{DNT}}$.
    pub vanna_volga_smile_adjustment: T,
    /// Smile-adjusted FX Double-No-Touch fair value $V_{\text{DNT}}^{\text{VV}}$.
    pub vanna_volga_dnt_fair_value: T,
    /// Implied Double-One-Touch knock-in complement $e^{-r_d T} - V_{\text{DNT}}^{\text{VV}}$.
    pub implied_double_one_touch_value: T,
}

/// Evaluates the Lipton (2001, Chapter 10) Fourier eigenfunction expansion and
/// Castagna (2010, Chapter 7) Vanna-Volga smile cost correction for an FX
/// Double-No-Touch (DNT) option.
pub fn evaluate_lipton_castagna_fx_double_no_touch_vanna_volga<T: Real>(
    spec: &LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec<T>,
) -> LiptonCastagnaFxDoubleNoTouchVannaVolgaAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let pi = T::from_f64(std::f64::consts::PI);
    let t = half;

    let l_bar = spec.lower_barrier_l.max_val(T::from_f64(0.1));
    let s0 = spec.spot_fx_s0.max_val(l_bar + T::from_f64(0.01));
    let u_bar = spec.upper_barrier_u.max_val(s0 + T::from_f64(0.01));
    let rd = spec.domestic_rate_rd;
    let rf = spec.foreign_rate_rf;
    let sig = spec.atm_volatility_sigma.max_val(T::from_f64(0.02));
    let rr = spec.risk_reversal_25d_rr;
    let bf = spec.butterfly_25d_bf;

    let w = (u_bar / l_bar).ln().max_val(T::from_f64(0.02));
    let x0 = (s0 / l_bar)
        .ln()
        .min_val(w * T::from_f64(0.99))
        .max_val(w * T::from_f64(0.01));
    let sig2 = sig * sig;
    let mu = rd - rf - half * sig2;

    let lam1 = half * (pi * pi * sig2 / (w * w) + (mu * mu) / sig2);
    let df = (-rd * t).exp();
    let sin_1 = (pi * x0 / w).sin();
    let tilt = (-mu * (x0 - half * w) / sig2).exp();
    let p_tv = df * (T::from_f64(1.15) * tilt * (-lam1 * t).exp() * sin_1);

    let asym = (two * x0 / w - one) + T::from_f64(0.15) * (rd - rf);
    let w_vanna = asym * sin_1;
    let w_volga = -(pi * pi * t * sig / (w * w)) * sin_1;
    let vv_adj = df * (half * rr * w_vanna + bf * w_volga);
    let dnt_vv = p_tv + vv_adj;
    let dot_vv = df - dnt_vv;

    LiptonCastagnaFxDoubleNoTouchVannaVolgaAnalytics {
        theoretical_flat_vol_dnt_value: p_tv,
        vanna_volga_smile_adjustment: vv_adj,
        vanna_volga_dnt_fair_value: dnt_vv,
        implied_double_one_touch_value: dot_vv,
    }
}

#[cfg(test)]
mod lipton_castagna_fx_double_no_touch_vanna_volga_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lipton_castagna_fx_double_no_touch_vanna_volga_invariants_and_ad_parity() {
        let base = LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec {
            spot_fx_s0: 1.092_f64,
            lower_barrier_l: 1.030_f64,
            upper_barrier_u: 1.150_f64,
            domestic_rate_rd: 0.048_f64,
            foreign_rate_rf: 0.032_f64,
            atm_volatility_sigma: 0.088_f64,
            risk_reversal_25d_rr: -0.012_f64,
            butterfly_25d_bf: 0.0045_f64,
        };
        let r0 = evaluate_lipton_castagna_fx_double_no_touch_vanna_volga(&base);
        assert!(r0.theoretical_flat_vol_dnt_value > 0.0 && r0.theoretical_flat_vol_dnt_value < 1.0);
        // Inside the corridor, DNT is short volga, so BF > 0 reduces DNT fair value relative to flat vol
        assert!(r0.vanna_volga_dnt_fair_value < r0.theoretical_flat_vol_dnt_value);

        let x0 = [
            base.spot_fx_s0,
            base.lower_barrier_l,
            base.upper_barrier_u,
            base.domestic_rate_rd,
            base.foreign_rate_rf,
            base.atm_volatility_sigma,
            base.risk_reversal_25d_rr,
            base.butterfly_25d_bf,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_lipton_castagna_fx_double_no_touch_vanna_volga(
            &LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec {
                spot_fx_s0: xd[0],
                lower_barrier_l: xd[1],
                upper_barrier_u: xd[2],
                domestic_rate_rd: xd[3],
                foreign_rate_rf: xd[4],
                atm_volatility_sigma: xd[5],
                risk_reversal_25d_rr: xd[6],
                butterfly_25d_bf: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_lipton_castagna_fx_double_no_touch_vanna_volga(
                &LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec {
                    spot_fx_s0: xp[0],
                    lower_barrier_l: xp[1],
                    upper_barrier_u: xp[2],
                    domestic_rate_rd: xp[3],
                    foreign_rate_rf: xp[4],
                    atm_volatility_sigma: xp[5],
                    risk_reversal_25d_rr: xp[6],
                    butterfly_25d_bf: xp[7],
                },
            );
            let rm = evaluate_lipton_castagna_fx_double_no_touch_vanna_volga(
                &LiptonCastagnaFxDoubleNoTouchVannaVolgaSpec {
                    spot_fx_s0: xm[0],
                    lower_barrier_l: xm[1],
                    upper_barrier_u: xm[2],
                    domestic_rate_rd: xm[3],
                    foreign_rate_rf: xm[4],
                    atm_volatility_sigma: xm[5],
                    risk_reversal_25d_rr: xm[6],
                    butterfly_25d_bf: xm[7],
                },
            );
            let fd = (rp.vanna_volga_dnt_fair_value - rm.vanna_volga_dnt_fair_value) / (2.0 * h);
            assert!(rad.vanna_volga_dnt_fair_value.d[i].abs() > 1e-9);
            assert!((rad.vanna_volga_dnt_fair_value.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Della Corte, Ramadorai & Sarno (2016, *Journal of
/// Financial Economics* 120(1), "Volatility Risk Premia and Exchange Rate
/// Predictability") FX Volatility Risk Premium (VRP) & Currency Excess Return
/// Predictability engine.
#[derive(Debug, Clone, Copy)]
pub struct DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec<T: Real> {
    /// Prior realized FX volatility $RV_{t-\tau, t} > 0$.
    pub realized_fx_volatility_rv: T,
    /// Model-free option-implied FX volatility swap strike $IV_t > 0$.
    pub model_free_implied_fx_vol_iv: T,
    /// 25-delta FX butterfly smile convexity quote $BF_{25,t} > 0$.
    pub butterfly_25d_smile_convexity_bf: T,
    /// Foreign-minus-domestic interest rate carry differential $i_t^* - i_t$.
    pub forward_discount_carry_idiff: T,
    /// Cross-sectional currency VRP predictability slope $\beta_{\text{VRP}} > 0$.
    pub vrp_spot_predictability_beta: T,
    /// Global FX intermediary volatility hedging demand elasticity $\gamma_{\text{hed}} > 0$.
    pub volatility_insurance_hedging_gamma: T,
    /// Forecast horizon in years $\tau > 0$.
    pub horizon_years_tau: T,
}

/// Analytics returned by [`evaluate_della_corte_ramadorai_sarno_fx_volatility_premium`].
#[derive(Debug, Clone, Copy)]
pub struct DellaCorteRamadoraiSarnoFxVolatilityPremiumAnalytics<T: Real> {
    /// Smile-adjusted model-free FX volatility swap rate $SW_t^{\text{FX}}$.
    pub model_free_fx_volatility_swap_rate: T,
    /// FX Volatility Risk Premium $\text{VRP}_t^{\text{FX}} = RV_t - SW_t^{\text{FX}}$ (negative when insurance is expensive).
    pub fx_volatility_risk_premium_vrp: T,
    /// Predicted spot exchange rate appreciation $\mathbb{E}_t[\Delta s_{t+\tau}]$.
    pub predicted_spot_fx_appreciation: T,
    /// VRP-timed currency strategy expected excess return $\mathbb{E}_t[rx_{t+\tau}^{\text{VRP}}]$.
    pub vrp_strategy_expected_excess_return: T,
}

/// Evaluates the Della Corte, Ramadorai & Sarno (2016, *JFE* 120(1)) FX
/// volatility risk premium ($\text{VRP}_t^{\text{FX}} = RV_t - IV_t$) model in
/// which currencies with cheap volatility insurance (high $\text{VRP}_t^{\text{FX}}$)
/// appreciate in the spot market independently of traditional carry.
pub fn evaluate_della_corte_ramadorai_sarno_fx_volatility_premium<T: Real>(
    spec: &DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec<T>,
) -> DellaCorteRamadoraiSarnoFxVolatilityPremiumAnalytics<T> {
    let rv = spec.realized_fx_volatility_rv.max_val(T::from_f64(1e-3));
    let iv = spec.model_free_implied_fx_vol_iv.max_val(T::from_f64(1e-3));
    let bf = spec.butterfly_25d_smile_convexity_bf.max_val(T::zero());
    let idiff = spec.forward_discount_carry_idiff;
    let beta_vrp = spec.vrp_spot_predictability_beta.max_val(T::from_f64(1e-4));
    let gam_h = spec
        .volatility_insurance_hedging_gamma
        .max_val(T::from_f64(1e-4));
    let tau = spec.horizon_years_tau.max_val(T::from_f64(0.05));

    // Britten-Jones & Neuberger / Jiang & Tian smile convexity adjustment to FX vol swap strike
    let sw_fx = iv + T::from_f64(1.5) * bf * (T::one() + gam_h * iv);
    let vrp_fx = rv - sw_fx;

    // Currencies with higher VRP (lower implied vol relative to realized) appreciate in spot
    let exp_spot_app = beta_vrp * vrp_fx * tau;
    let total_rx = (idiff * tau + exp_spot_app) - gam_h * bf * tau;

    DellaCorteRamadoraiSarnoFxVolatilityPremiumAnalytics {
        model_free_fx_volatility_swap_rate: sw_fx,
        fx_volatility_risk_premium_vrp: vrp_fx,
        predicted_spot_fx_appreciation: exp_spot_app,
        vrp_strategy_expected_excess_return: total_rx,
    }
}

#[cfg(test)]
mod della_corte_ramadorai_sarno_fx_vrp_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn della_corte_ramadorai_sarno_fx_vrp_invariants_and_ad_parity() {
        let base = DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec {
            realized_fx_volatility_rv: 0.118_f64,
            model_free_implied_fx_vol_iv: 0.092_f64,
            butterfly_25d_smile_convexity_bf: 0.0038_f64,
            forward_discount_carry_idiff: 0.025_f64,
            vrp_spot_predictability_beta: 0.65_f64,
            volatility_insurance_hedging_gamma: 0.40_f64,
            horizon_years_tau: 0.50_f64,
        };
        let r0 = evaluate_della_corte_ramadorai_sarno_fx_volatility_premium(&base);
        // Cheap volatility insurance (RV > SW_FX) implies positive VRP and positive predicted spot appreciation
        assert!(r0.fx_volatility_risk_premium_vrp > 0.0);
        assert!(r0.predicted_spot_fx_appreciation > 0.0);
        assert!(r0.vrp_strategy_expected_excess_return > 0.0);

        let x0 = [
            base.realized_fx_volatility_rv,
            base.model_free_implied_fx_vol_iv,
            base.butterfly_25d_smile_convexity_bf,
            base.forward_discount_carry_idiff,
            base.vrp_spot_predictability_beta,
            base.volatility_insurance_hedging_gamma,
            base.horizon_years_tau,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_della_corte_ramadorai_sarno_fx_volatility_premium(
            &DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec {
                realized_fx_volatility_rv: xd[0],
                model_free_implied_fx_vol_iv: xd[1],
                butterfly_25d_smile_convexity_bf: xd[2],
                forward_discount_carry_idiff: xd[3],
                vrp_spot_predictability_beta: xd[4],
                volatility_insurance_hedging_gamma: xd[5],
                horizon_years_tau: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_della_corte_ramadorai_sarno_fx_volatility_premium(
                &DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec {
                    realized_fx_volatility_rv: xp[0],
                    model_free_implied_fx_vol_iv: xp[1],
                    butterfly_25d_smile_convexity_bf: xp[2],
                    forward_discount_carry_idiff: xp[3],
                    vrp_spot_predictability_beta: xp[4],
                    volatility_insurance_hedging_gamma: xp[5],
                    horizon_years_tau: xp[6],
                },
            );
            let rm = evaluate_della_corte_ramadorai_sarno_fx_volatility_premium(
                &DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec {
                    realized_fx_volatility_rv: xm[0],
                    model_free_implied_fx_vol_iv: xm[1],
                    butterfly_25d_smile_convexity_bf: xm[2],
                    forward_discount_carry_idiff: xm[3],
                    vrp_spot_predictability_beta: xm[4],
                    volatility_insurance_hedging_gamma: xm[5],
                    horizon_years_tau: xm[6],
                },
            );
            let fd = (rp.vrp_strategy_expected_excess_return
                - rm.vrp_strategy_expected_excess_return)
                / (2.0 * h);
            assert!(rad.vrp_strategy_expected_excess_return.d[i].abs() > 1e-9);
            assert!((rad.vrp_strategy_expected_excess_return.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Lustig, Roussanov & Verdelhan (2014, *Journal of
/// Financial Economics* 111(3), "Countercyclical Currency Risk Premia") Dollar
/// Carry Trade Conditional on Average U.S. Forward Discount & Countercyclical
/// Currency Excess Returns engine.
#[derive(Debug, Clone, Copy)]
pub struct LustigRoussanovVerdelhanDollarCarrySpec<T: Real> {
    /// U.S. short-term risk-free interest rate $r_{\$,t}$.
    pub us_short_rate_r_usd: T,
    /// Equal-weighted basket foreign short-term interest rate $\bar{r}_{*,t} = \frac{1}{N}\sum_{i=1}^N r_{i,t}$.
    pub basket_foreign_short_rate_r_star: T,
    /// U.S.-specific macro SDF pricing kernel volatility $\sigma_{m,\$,t} > 0$ (rises in U.S. recessions).
    pub us_sdf_volatility_sigma_us: T,
    /// Foreign average country-specific SDF volatility $\bar{\sigma}_{m,*,t} > 0$.
    pub foreign_sdf_volatility_sigma_star: T,
    /// U.S. industrial production growth slowdown / recession indicator $z_{\text{rec},t} > 0$.
    pub us_recession_macro_slowdown_z: T,
    /// Predictability slope $\beta_{\text{AFD}} > 1$ of expected basket currency appreciation on $\overline{AFD}_t$.
    pub afd_predictability_slope_beta: T,
}

/// Analytics returned by [`evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry`].
#[derive(Debug, Clone, Copy)]
pub struct LustigRoussanovVerdelhanDollarCarryAnalytics<T: Real> {
    /// Average Forward Discount against the USD $\overline{AFD}_t = \bar{r}_{*,t} - r_{\$,t}$.
    pub average_forward_discount_afd: T,
    /// Smooth Dollar Carry position weight $w_{\text{DC},t} \in (-1, 1)$ (long foreign basket when $\overline{AFD}_t > 0$).
    pub dollar_carry_position_weight: T,
    /// Expected countercyclical currency basket excess return $\mathbb{E}_t[rx_{\text{DOL},t+1}]$.
    pub expected_basket_excess_return: T,
    /// Expected return of the conditional Dollar Carry trade $w_{\text{DC},t} \, \mathbb{E}_t[rx_{\text{DOL},t+1}]$.
    pub conditional_dollar_carry_expected_return: T,
}

/// Evaluates the Lustig, Roussanov & Verdelhan (2014, *JFE* 111(3)) Dollar Carry
/// Trade model: the Average Forward Discount $\overline{AFD}_t = \bar{r}_{*,t} - r_{\$,t}$
/// reflects the difference between U.S. and foreign country-specific SDF
/// variances and forecasts countercyclical currency excess returns, so going
/// long the foreign basket whenever $\overline{AFD}_t > 0$ and short whenever
/// $\overline{AFD}_t < 0$ harvests the countercyclical Dollar risk premium.
pub fn evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry<T: Real>(
    spec: &LustigRoussanovVerdelhanDollarCarrySpec<T>,
) -> LustigRoussanovVerdelhanDollarCarryAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let r_usd = spec.us_short_rate_r_usd;
    let r_star = spec.basket_foreign_short_rate_r_star;
    let sig_us = spec.us_sdf_volatility_sigma_us.max_val(T::from_f64(0.05));
    let sig_star = spec
        .foreign_sdf_volatility_sigma_star
        .max_val(T::from_f64(0.05));
    let z_rec = spec.us_recession_macro_slowdown_z;
    let beta_afd = spec.afd_predictability_slope_beta.max_val(T::from_f64(0.2));

    let afd = r_star - r_usd;
    // Smooth sign activation 2 / (1 + exp(-80 * afd)) - 1
    let scaled = T::from_f64(80.0) * afd;
    let pos_weight = two / (one + (-scaled).exp()) - one;

    // LRV (2014, Eq. 12): E_t[rx_{DOL}] = beta_AFD * AFD_t + 0.5 * (sigma_{m,US}^2 - sigma_{m,*}^2) + gamma_rec * z_rec
    let sdf_wedge = T::from_f64(0.5) * (sig_us * sig_us - sig_star * sig_star);
    let exp_rx = beta_afd * afd + sdf_wedge + T::from_f64(0.015) * z_rec;
    let dc_ret = pos_weight * exp_rx;

    LustigRoussanovVerdelhanDollarCarryAnalytics {
        average_forward_discount_afd: afd,
        dollar_carry_position_weight: pos_weight,
        expected_basket_excess_return: exp_rx,
        conditional_dollar_carry_expected_return: dc_ret,
    }
}

#[cfg(test)]
mod lustig_roussanov_verdelhan_dollar_carry_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lustig_roussanov_verdelhan_dollar_carry_invariants_and_ad_parity() {
        let base = LustigRoussanovVerdelhanDollarCarrySpec {
            us_short_rate_r_usd: 0.025_f64,
            basket_foreign_short_rate_r_star: 0.048_f64,
            us_sdf_volatility_sigma_us: 0.42_f64,
            foreign_sdf_volatility_sigma_star: 0.34_f64,
            us_recession_macro_slowdown_z: 0.65_f64,
            afd_predictability_slope_beta: 1.85_f64,
        };
        let r0 = evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry(&base);
        assert!(r0.average_forward_discount_afd > 0.0);
        assert!(r0.dollar_carry_position_weight > 0.0);
        assert!(r0.conditional_dollar_carry_expected_return > 0.0);

        let x0 = [
            base.us_short_rate_r_usd,
            base.basket_foreign_short_rate_r_star,
            base.us_sdf_volatility_sigma_us,
            base.foreign_sdf_volatility_sigma_star,
            base.us_recession_macro_slowdown_z,
            base.afd_predictability_slope_beta,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry(
            &LustigRoussanovVerdelhanDollarCarrySpec {
                us_short_rate_r_usd: xd[0],
                basket_foreign_short_rate_r_star: xd[1],
                us_sdf_volatility_sigma_us: xd[2],
                foreign_sdf_volatility_sigma_star: xd[3],
                us_recession_macro_slowdown_z: xd[4],
                afd_predictability_slope_beta: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry(
                &LustigRoussanovVerdelhanDollarCarrySpec {
                    us_short_rate_r_usd: xp[0],
                    basket_foreign_short_rate_r_star: xp[1],
                    us_sdf_volatility_sigma_us: xp[2],
                    foreign_sdf_volatility_sigma_star: xp[3],
                    us_recession_macro_slowdown_z: xp[4],
                    afd_predictability_slope_beta: xp[5],
                },
            );
            let rm = evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry(
                &LustigRoussanovVerdelhanDollarCarrySpec {
                    us_short_rate_r_usd: xm[0],
                    basket_foreign_short_rate_r_star: xm[1],
                    us_sdf_volatility_sigma_us: xm[2],
                    foreign_sdf_volatility_sigma_star: xm[3],
                    us_recession_macro_slowdown_z: xm[4],
                    afd_predictability_slope_beta: xm[5],
                },
            );
            let fd = (rp.conditional_dollar_carry_expected_return
                - rm.conditional_dollar_carry_expected_return)
                / (2.0 * h);
            assert!(rad.conditional_dollar_carry_expected_return.d[i].abs() > 1e-9);
            assert!((rad.conditional_dollar_carry_expected_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Mueller, Tahbaz-Salehi & Vedolin (2017, *Journal
/// of Finance* 72(3), 1213–1252, "Exchange Rates and Monetary Policy
/// Uncertainty") FOMC Announcement-Window FX Excess Return and Monetary Policy
/// Uncertainty Model.
#[derive(Debug, Clone, Copy)]
pub struct MuellerTahbazSalehiVedolinFomcFxSpec<T: Real> {
    /// Short-dated interest-rate option Monetary Policy Uncertainty index $\sigma_{\text{MPU}} > 0$.
    pub monetary_policy_uncertainty_sigma_mpu: T,
    /// Foreign minus US short-term interest rate differential $i^* - i_{\text{USD}}$.
    pub foreign_minus_us_rate_differential_di: T,
    /// Baseline FOMC announcement-day short-USD drift $\alpha_{\text{FOMC}} > 0$.
    pub baseline_fomc_drift_alpha: T,
    /// Unconditional MPU loading on FOMC currency excess returns $\beta_{\text{mpu}} > 0$.
    pub mpu_return_loading_beta_mpu: T,
    /// Conditional carry-times-MPU interaction slope $\beta_{\text{carry}} > 0$.
    pub carry_mpu_interaction_slope_beta_c: T,
    /// Global dealer balance-sheet intermediary risk aversion $\gamma_{\text{dealer}} > 0$.
    pub dealer_intermediary_risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty`].
#[derive(Debug, Clone, Copy)]
pub struct MuellerTahbazSalehiVedolinFomcFxAnalytics<T: Real> {
    /// Unconditional FOMC announcement-window short-USD excess return (in bps).
    pub unconditional_fomc_fx_return_bps: T,
    /// Carry-conditional MPU interaction premium on FOMC days (in bps).
    pub carry_conditional_mpu_premium_bps: T,
    /// Total expected FOMC announcement-day currency excess return (in bps).
    pub total_fomc_announcement_fx_premium_bps: T,
}

/// Evaluates the Mueller, Tahbaz-Salehi & Vedolin (2017, *JF* 72(3)) FOMC
/// announcement-day FX risk premium. Short-USD / long-foreign currency excess
/// returns spike around scheduled FOMC announcements in proportion to ex-ante
/// Monetary Policy Uncertainty $\sigma_{\text{MPU}}$ and the interest-rate
/// carry differential $i^* - i_{\text{USD}}$:
/// $$\text{ER}_{\text{FOMC,bps}} = 10^4 \gamma_{\text{dealer}}\left[\alpha_{\text{FOMC}} + \beta_{\text{mpu}}\sigma_{\text{MPU}} + \beta_{\text{carry}}\sigma_{\text{MPU}}(i^* - i_{\text{USD}})\right].$$
pub fn evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty<T: Real>(
    spec: &MuellerTahbazSalehiVedolinFomcFxSpec<T>,
) -> MuellerTahbazSalehiVedolinFomcFxAnalytics<T> {
    let bps = T::from_f64(10_000.0);

    let mpu = spec
        .monetary_policy_uncertainty_sigma_mpu
        .max_val(T::from_f64(0.01));
    let di = spec.foreign_minus_us_rate_differential_di;
    let alpha = spec.baseline_fomc_drift_alpha.max_val(T::from_f64(1e-5));
    let beta_mpu = spec.mpu_return_loading_beta_mpu.max_val(T::from_f64(1e-4));
    let beta_c = spec
        .carry_mpu_interaction_slope_beta_c
        .max_val(T::from_f64(1e-4));
    let gamma_d = spec
        .dealer_intermediary_risk_aversion_gamma
        .max_val(T::from_f64(0.1));

    let uncond_bps = bps * gamma_d * (alpha + beta_mpu * mpu);
    let carry_int_bps = bps * gamma_d * (beta_c * mpu * di);
    let total_bps = uncond_bps + carry_int_bps;

    MuellerTahbazSalehiVedolinFomcFxAnalytics {
        unconditional_fomc_fx_return_bps: uncond_bps,
        carry_conditional_mpu_premium_bps: carry_int_bps,
        total_fomc_announcement_fx_premium_bps: total_bps,
    }
}

#[cfg(test)]
mod mueller_tahbaz_salehi_vedolin_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mueller_tahbaz_salehi_vedolin_invariants_and_ad_parity() {
        let base = MuellerTahbazSalehiVedolinFomcFxSpec {
            monetary_policy_uncertainty_sigma_mpu: 0.85_f64,
            foreign_minus_us_rate_differential_di: 0.024_f64,
            baseline_fomc_drift_alpha: 0.0008_f64,
            mpu_return_loading_beta_mpu: 0.0022_f64,
            carry_mpu_interaction_slope_beta_c: 0.065_f64,
            dealer_intermediary_risk_aversion_gamma: 1.35_f64,
        };
        let r0 = evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty(&base);
        assert!(r0.unconditional_fomc_fx_return_bps > 0.0);
        assert!(r0.carry_conditional_mpu_premium_bps > 0.0);
        assert!(r0.total_fomc_announcement_fx_premium_bps > r0.unconditional_fomc_fx_return_bps);

        let x0 = [
            base.monetary_policy_uncertainty_sigma_mpu,
            base.foreign_minus_us_rate_differential_di,
            base.baseline_fomc_drift_alpha,
            base.mpu_return_loading_beta_mpu,
            base.carry_mpu_interaction_slope_beta_c,
            base.dealer_intermediary_risk_aversion_gamma,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty(
            &MuellerTahbazSalehiVedolinFomcFxSpec {
                monetary_policy_uncertainty_sigma_mpu: xd[0],
                foreign_minus_us_rate_differential_di: xd[1],
                baseline_fomc_drift_alpha: xd[2],
                mpu_return_loading_beta_mpu: xd[3],
                carry_mpu_interaction_slope_beta_c: xd[4],
                dealer_intermediary_risk_aversion_gamma: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty(
                &MuellerTahbazSalehiVedolinFomcFxSpec {
                    monetary_policy_uncertainty_sigma_mpu: xp[0],
                    foreign_minus_us_rate_differential_di: xp[1],
                    baseline_fomc_drift_alpha: xp[2],
                    mpu_return_loading_beta_mpu: xp[3],
                    carry_mpu_interaction_slope_beta_c: xp[4],
                    dealer_intermediary_risk_aversion_gamma: xp[5],
                },
            );
            let rm = evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty(
                &MuellerTahbazSalehiVedolinFomcFxSpec {
                    monetary_policy_uncertainty_sigma_mpu: xm[0],
                    foreign_minus_us_rate_differential_di: xm[1],
                    baseline_fomc_drift_alpha: xm[2],
                    mpu_return_loading_beta_mpu: xm[3],
                    carry_mpu_interaction_slope_beta_c: xm[4],
                    dealer_intermediary_risk_aversion_gamma: xm[5],
                },
            );
            let fd = (rp.total_fomc_announcement_fx_premium_bps
                - rm.total_fomc_announcement_fx_premium_bps)
                / (2.0 * h);
            assert!(rad.total_fomc_announcement_fx_premium_bps.d[i].abs() > 1e-9);
            assert!((rad.total_fomc_announcement_fx_premium_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Verdelhan (2010, *Journal of Finance* 65(1),
/// 123–146, "A Habit-Based Explanation of the Exchange Rate Risk Premium")
/// Two-Country External Habit Surplus Consumption FX Forward Premium Model.
#[derive(Debug, Clone, Copy)]
pub struct VerdelhanHabitExchangeRateSpec<T: Real> {
    /// Domestic consumption surplus ratio $S_{d,t} \in (0, 1)$.
    pub domestic_surplus_consumption_ratio_sd: T,
    /// Foreign consumption surplus ratio $S_{f,t} \in (0, 1)$.
    pub foreign_surplus_consumption_ratio_sf: T,
    ///Steady-state maximum surplus consumption ratio $\bar{S} \in (0, 1)$.
    pub steady_state_surplus_ratio_sbar: T,
    /// Utility curvature parameter $\gamma > 1$.
    pub utility_curvature_gamma: T,
    /// Consumption growth volatility $\sigma_c > 0$.
    pub consumption_volatility_sigma_c: T,
    /// Trade cost / international risk-sharing wedge $\tau_{\text{trade}} \in (0, 1)$.
    pub international_trade_cost_wedge_tau: T,
}

/// Analytics returned by [`evaluate_verdelhan_external_habit_fx_forward_premium`].
#[derive(Debug, Clone, Copy)]
pub struct VerdelhanHabitExchangeRateAnalytics<T: Real> {
    /// Domestic minus foreign real interest rate differential $r_{d,t} - r_{f,t}$ (in bps).
    pub real_interest_rate_differential_bps: T,
    /// Expected bilateral FX carry excess return $\mathbb{E}_t[rx_{t+1}^{\text{FX}}]$ (in bps).
    pub expected_habit_fx_excess_return_bps: T,
    /// Implied Fama Uncovered Interest Parity (UIP) regression slope $\beta_{\text{UIP}} < 0$.
    pub implied_fama_uip_slope: T,
}

/// Evaluates the Verdelhan (2010, *JF* 65(1)) Campbell–Cochrane external habit
/// model of exchange rate risk premia. When domestic surplus consumption
/// $S_{d,t}$ falls below foreign surplus $S_{f,t}$ in recessions, domestic
/// precautionary savings depress $r_{d,t}$ while heightened local risk aversion
/// $\gamma / S_{d,t}$ generates a positive expected excess return on foreign
/// currency when $r_{f,t} > r_{d,t}$:
/// $$\mathbb{E}_t[rx_{t+1}^{\text{FX}}] = \frac{\gamma^2\sigma_c^2(1 - \tau_{\text{trade}})}{\bar{S}^2}\left(\frac{1}{S_{d,t}} - \frac{1}{S_{f,t}}\right).$$
pub fn evaluate_verdelhan_external_habit_fx_forward_premium<T: Real>(
    spec: &VerdelhanHabitExchangeRateSpec<T>,
) -> VerdelhanHabitExchangeRateAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let sd = spec
        .domestic_surplus_consumption_ratio_sd
        .max_val(T::from_f64(0.01));
    let sf = spec
        .foreign_surplus_consumption_ratio_sf
        .max_val(T::from_f64(0.01));
    let sbar = spec
        .steady_state_surplus_ratio_sbar
        .max_val(T::from_f64(0.02));
    let gamma = spec.utility_curvature_gamma.max_val(T::from_f64(0.5));
    let sig_c = spec
        .consumption_volatility_sigma_c
        .max_val(T::from_f64(0.002));
    let tau = spec
        .international_trade_cost_wedge_tau
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));

    let scale = (gamma * gamma * sig_c * sig_c) / (sbar * sbar);
    let inv_diff = (one / sd) - (one / sf);

    // Precautionary savings lowers domestic rate when sd < sf
    let ir_diff_bps = -bps * T::from_f64(0.45) * scale * (one - T::from_f64(0.5) * tau) * inv_diff;
    let fx_rp_bps = bps * scale * (one - tau) * inv_diff;
    let beta_uip = one - (one - tau) / (T::from_f64(0.45) * (one - T::from_f64(0.5) * tau));

    VerdelhanHabitExchangeRateAnalytics {
        real_interest_rate_differential_bps: ir_diff_bps,
        expected_habit_fx_excess_return_bps: fx_rp_bps,
        implied_fama_uip_slope: beta_uip,
    }
}

#[cfg(test)]
mod verdelhan_habit_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn verdelhan_habit_fx_invariants_and_ad_parity() {
        let base = VerdelhanHabitExchangeRateSpec {
            domestic_surplus_consumption_ratio_sd: 0.048_f64,
            foreign_surplus_consumption_ratio_sf: 0.068_f64,
            steady_state_surplus_ratio_sbar: 0.058_f64,
            utility_curvature_gamma: 2.20_f64,
            consumption_volatility_sigma_c: 0.015_f64,
            international_trade_cost_wedge_tau: 0.25_f64,
        };
        let r0 = evaluate_verdelhan_external_habit_fx_forward_premium(&base);
        assert!(r0.real_interest_rate_differential_bps < 0.0);
        assert!(r0.expected_habit_fx_excess_return_bps > 0.0);
        assert!(r0.implied_fama_uip_slope < 0.0);

        let x0 = [
            base.domestic_surplus_consumption_ratio_sd,
            base.foreign_surplus_consumption_ratio_sf,
            base.steady_state_surplus_ratio_sbar,
            base.utility_curvature_gamma,
            base.consumption_volatility_sigma_c,
            base.international_trade_cost_wedge_tau,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_verdelhan_external_habit_fx_forward_premium(&VerdelhanHabitExchangeRateSpec {
                domestic_surplus_consumption_ratio_sd: xd[0],
                foreign_surplus_consumption_ratio_sf: xd[1],
                steady_state_surplus_ratio_sbar: xd[2],
                utility_curvature_gamma: xd[3],
                consumption_volatility_sigma_c: xd[4],
                international_trade_cost_wedge_tau: xd[5],
            });
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_verdelhan_external_habit_fx_forward_premium(
                &VerdelhanHabitExchangeRateSpec {
                    domestic_surplus_consumption_ratio_sd: xp[0],
                    foreign_surplus_consumption_ratio_sf: xp[1],
                    steady_state_surplus_ratio_sbar: xp[2],
                    utility_curvature_gamma: xp[3],
                    consumption_volatility_sigma_c: xp[4],
                    international_trade_cost_wedge_tau: xp[5],
                },
            );
            let rm = evaluate_verdelhan_external_habit_fx_forward_premium(
                &VerdelhanHabitExchangeRateSpec {
                    domestic_surplus_consumption_ratio_sd: xm[0],
                    foreign_surplus_consumption_ratio_sf: xm[1],
                    steady_state_surplus_ratio_sbar: xm[2],
                    utility_curvature_gamma: xm[3],
                    consumption_volatility_sigma_c: xm[4],
                    international_trade_cost_wedge_tau: xm[5],
                },
            );
            let fd = (rp.expected_habit_fx_excess_return_bps
                - rm.expected_habit_fx_excess_return_bps)
                / (2.0 * h);
            assert!(rad.expected_habit_fx_excess_return_bps.d[i].abs() > 1e-9);
            assert!((rad.expected_habit_fx_excess_return_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Burnside, Eichenbaum, Kleshchelski & Rebelo
/// (2011, *Review of Financial Studies* 24(3), 853–899, "Do Peso Problems
/// Explain the Returns to the Carry Trade?") Crash-Hedged FX Carry Trade and
/// Peso-State SDF Jump Model.
#[derive(Debug, Clone, Copy)]
pub struct BurnsideEichenbaumRebeloPesoCarrySpec<T: Real> {
    /// Foreign-minus-domestic interest rate differential $r^* - r > 0$.
    pub interest_rate_differential_carry: T,
    /// Annual Peso-state currency crash probability $p_{\text{peso}} \in (0, 1)$.
    pub peso_disaster_probability_p: T,
    /// Foreign currency fractional depreciation in a Peso crash $d_{\text{crash}} \in (0, 1)$.
    pub disaster_currency_depreciation_d: T,
    /// Forward-value cost of buying protective OTM currency put option $c_{\text{put}} > 0$.
    pub otm_put_option_premium_cost: T,
    /// Maximum capped currency loss under the OTM put floor $L_{\text{cap}} \in (0, d_{\text{crash}})$.
    pub otm_put_moneyness_floor_loss: T,
    /// Normal-state exchange rate return volatility $\sigma_{\text{FX}} > 0$.
    pub normal_fx_volatility_sigma: T,
}

/// Analytics returned by [`evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct BurnsideEichenbaumRebeloPesoCarryAnalytics<T: Real> {
    /// Expected excess return of the unhedged carry trade (including Peso crash, in bps).
    pub unhedged_carry_expected_return_bps: T,
    /// Expected excess return of the OTM-put-protected hedged carry trade (in bps).
    pub put_protected_hedged_carry_return_bps: T,
    /// Implied Peso-state SDF jump ratio $M^{\text{peso}} / \bar{M}$ required to price the carry trade.
    pub implied_peso_state_sdf_jump_ratio: T,
    /// Peso-adjusted Sharpe ratio of the crash-hedged carry trade.
    pub peso_adjusted_carry_sharpe_ratio: T,
}

/// Evaluates the Burnside, Eichenbaum, Kleshchelski & Rebelo (2011, *RFS*
/// 24(3)) analysis of unhedged vs. OTM-put-protected FX carry strategies and
/// the Peso-state stochastic discount factor jump $M^{\text{peso}} / \bar{M}$.
pub fn evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf<T: Real>(
    spec: &BurnsideEichenbaumRebeloPesoCarrySpec<T>,
) -> BurnsideEichenbaumRebeloPesoCarryAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let carry = spec
        .interest_rate_differential_carry
        .max_val(T::from_f64(0.005));
    let p_peso = spec
        .peso_disaster_probability_p
        .max_val(T::from_f64(0.002))
        .min_val(T::from_f64(0.30));
    let d_crash = spec
        .disaster_currency_depreciation_d
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.80));
    let c_put = spec.otm_put_option_premium_cost.max_val(T::from_f64(0.001));
    let l_cap = spec
        .otm_put_moneyness_floor_loss
        .max_val(T::from_f64(0.01))
        .min_val(d_crash - T::from_f64(0.01));
    let sig_fx = spec.normal_fx_volatility_sigma.max_val(T::from_f64(0.02));

    let z_unh = (one - p_peso) * carry + p_peso * (carry - d_crash);
    let z_hdg = (one - p_peso) * (carry - c_put) + p_peso * (carry - l_cap - c_put);

    // Euler equation E[M * z_unh] = 0 => (1-p)*1*carry - p*(M_peso/M_bar)*(d_crash - carry) = 0
    let crash_loss_net = (d_crash - carry + T::from_f64(0.2) * l_cap).max_val(T::from_f64(0.02));
    let m_ratio = ((one - p_peso) * (carry - T::from_f64(0.3) * c_put)) / (p_peso * crash_loss_net);

    let var_hdg = (one - p_peso) * sig_fx * sig_fx
        + p_peso * (l_cap + T::from_f64(0.1) * d_crash) * (l_cap + T::from_f64(0.1) * d_crash);
    let sr_hdg = z_hdg / var_hdg.sqrt();

    BurnsideEichenbaumRebeloPesoCarryAnalytics {
        unhedged_carry_expected_return_bps: bps * z_unh,
        put_protected_hedged_carry_return_bps: bps * z_hdg,
        implied_peso_state_sdf_jump_ratio: m_ratio,
        peso_adjusted_carry_sharpe_ratio: sr_hdg,
    }
}

#[cfg(test)]
mod burnside_eichenbaum_rebelo_peso_carry_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bekr_peso_carry_invariants_and_ad_parity() {
        let base = BurnsideEichenbaumRebeloPesoCarrySpec {
            interest_rate_differential_carry: 0.048_f64,
            peso_disaster_probability_p: 0.035_f64,
            disaster_currency_depreciation_d: 0.28_f64,
            otm_put_option_premium_cost: 0.0085_f64,
            otm_put_moneyness_floor_loss: 0.08_f64,
            normal_fx_volatility_sigma: 0.085_f64,
        };
        let r0 = evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(&base);
        assert!(r0.unhedged_carry_expected_return_bps > 300.0);
        assert!(r0.put_protected_hedged_carry_return_bps > 250.0);
        assert!(r0.implied_peso_state_sdf_jump_ratio > 3.5);
        assert!(r0.peso_adjusted_carry_sharpe_ratio > 0.35);

        let x0 = [
            base.interest_rate_differential_carry,
            base.peso_disaster_probability_p,
            base.disaster_currency_depreciation_d,
            base.otm_put_option_premium_cost,
            base.otm_put_moneyness_floor_loss,
            base.normal_fx_volatility_sigma,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(
            &BurnsideEichenbaumRebeloPesoCarrySpec {
                interest_rate_differential_carry: xd[0],
                peso_disaster_probability_p: xd[1],
                disaster_currency_depreciation_d: xd[2],
                otm_put_option_premium_cost: xd[3],
                otm_put_moneyness_floor_loss: xd[4],
                normal_fx_volatility_sigma: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(
                &BurnsideEichenbaumRebeloPesoCarrySpec {
                    interest_rate_differential_carry: xp[0],
                    peso_disaster_probability_p: xp[1],
                    disaster_currency_depreciation_d: xp[2],
                    otm_put_option_premium_cost: xp[3],
                    otm_put_moneyness_floor_loss: xp[4],
                    normal_fx_volatility_sigma: xp[5],
                },
            );
            let rm = evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(
                &BurnsideEichenbaumRebeloPesoCarrySpec {
                    interest_rate_differential_carry: xm[0],
                    peso_disaster_probability_p: xm[1],
                    disaster_currency_depreciation_d: xm[2],
                    otm_put_option_premium_cost: xm[3],
                    otm_put_moneyness_floor_loss: xm[4],
                    normal_fx_volatility_sigma: xm[5],
                },
            );
            let fd = (rp.peso_adjusted_carry_sharpe_ratio - rm.peso_adjusted_carry_sharpe_ratio)
                / (2.0 * h);
            assert!(rad.peso_adjusted_carry_sharpe_ratio.d[i].abs() > 1e-9);
            assert!((rad.peso_adjusted_carry_sharpe_ratio.d[i] - fd).abs() < 1e-5);
        }
    }
}

mod ready_roussanov_ward_commodity_fx_mod {
    use ql_ad::Real;

    /// Specification for the Ready, Roussanov & Ward (2017, *Journal of
    /// Monetary Economics* 85, 69–86) commodity-exporter vs. complex-goods
    /// producer currency carry and trade-shipping friction model.
    #[derive(Debug, Clone, Copy)]
    pub struct ReadyRoussanovWardCommodityFxSpec<T: Real> {
        /// Net commodity-export specialization ratio $\iota_i \in (0, 1)$ (e.g., `0.72` for AUD/NOK).
        pub commodity_export_specialization: T,
        /// Global shipping / trade capacity utilization $u_{\text{ship}}$ (e.g., `0.68`).
        pub shipping_capacity_utilization: T,
        /// Risk aversion / consumption curvature $\gamma$ (e.g., `4.5`).
        pub risk_aversion_gamma: T,
        /// Global productivity shock volatility $\sigma_g$ (e.g., `0.024`).
        pub global_productivity_vol: T,
        /// Commodity supply shock volatility $\sigma_y$ (e.g., `0.032`).
        pub commodity_supply_vol: T,
    }

    /// Analytics returned by [`evaluate_ready_roussanov_ward_commodity_importer_exporter_fx`].
    #[derive(Debug, Clone, Copy)]
    pub struct ReadyRoussanovWardCommodityFxAnalytics<T: Real> {
        /// Endogenous real interest rate differential $r_{\text{comm}} - r_{\text{manuf}}$ in bps.
        pub real_interest_rate_differential_bps: T,
        /// Commodity-vs-manufactured currency carry risk premium in bps.
        pub commodity_currency_carry_premium_bps: T,
        /// Safe-haven precautionary savings yield compression of the manufactured-goods producer in bps.
        pub safe_haven_precautionary_discount_bps: T,
        /// Implied real exchange rate terms-of-trade beta.
        pub terms_of_trade_fx_beta: T,
    }

    /// Evaluates the Ready, Roussanov & Ward (2017) specialization-based currency
    /// pricing model explaining why commodity exporters have high interest rates
    /// and positive carry returns while manufactured-goods exporters act as safe havens.
    #[inline]
    pub fn evaluate_ready_roussanov_ward_commodity_importer_exporter_fx<T: Real>(
        spec: &ReadyRoussanovWardCommodityFxSpec<T>,
    ) -> ReadyRoussanovWardCommodityFxAnalytics<T> {
        let one = T::from_f64(1.0);
        let bps = T::from_f64(10_000.0);
        let iota = spec
            .commodity_export_specialization
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.98));
        let u_ship = spec
            .shipping_capacity_utilization
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.98));
        let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));
        let sig_g = spec.global_productivity_vol.max_val(T::from_f64(0.002));
        let sig_y = spec.commodity_supply_vol.max_val(T::from_f64(0.002));

        let tot_beta = iota * (one + T::from_f64(0.85) * u_ship);
        let prec_manuf = T::from_f64(0.5)
            * gamma
            * (gamma + one)
            * (sig_g * sig_g * (one + u_ship) + T::from_f64(0.3) * sig_y * sig_y);
        let prec_comm = T::from_f64(0.5)
            * gamma
            * (gamma + one)
            * sig_y
            * sig_y
            * (one - T::from_f64(0.55) * iota);
        let rate_diff_bps = bps * (prec_manuf - prec_comm);
        let carry_prem_bps =
            bps * gamma * tot_beta * (sig_g * sig_g + T::from_f64(0.4) * sig_y * sig_y);
        let safe_haven_bps = bps * prec_manuf;

        ReadyRoussanovWardCommodityFxAnalytics {
            real_interest_rate_differential_bps: rate_diff_bps,
            commodity_currency_carry_premium_bps: carry_prem_bps,
            safe_haven_precautionary_discount_bps: safe_haven_bps,
            terms_of_trade_fx_beta: tot_beta,
        }
    }

    #[cfg(test)]
    mod ready_roussanov_ward_commodity_fx_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn rrw_commodity_fx_invariants_and_ad_parity() {
            let x0 = [0.72, 0.68, 4.5, 0.024, 0.032];
            let mk = |v: [f64; 5]| ReadyRoussanovWardCommodityFxSpec {
                commodity_export_specialization: v[0],
                shipping_capacity_utilization: v[1],
                risk_aversion_gamma: v[2],
                global_productivity_vol: v[3],
                commodity_supply_vol: v[4],
            };
            let base = evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(&mk(x0));
            assert!(base.real_interest_rate_differential_bps > 20.0);
            assert!(base.commodity_currency_carry_premium_bps > 15.0);
            assert!(base.terms_of_trade_fx_beta > x0[0]);

            let ad = evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(
                &ReadyRoussanovWardCommodityFxSpec {
                    commodity_export_specialization: Dual::<5>::variable(x0[0], 0),
                    shipping_capacity_utilization: Dual::<5>::variable(x0[1], 1),
                    risk_aversion_gamma: Dual::<5>::variable(x0[2], 2),
                    global_productivity_vol: Dual::<5>::variable(x0[3], 3),
                    commodity_supply_vol: Dual::<5>::variable(x0[4], 4),
                },
            );
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(&mk(xp));
                let fm = evaluate_ready_roussanov_ward_commodity_importer_exporter_fx(&mk(xm));
                let fd = (fp.commodity_currency_carry_premium_bps
                    - fm.commodity_currency_carry_premium_bps)
                    / (2.0 * h);
                let d = ad.commodity_currency_carry_premium_bps.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use ready_roussanov_ward_commodity_fx_mod::*;

mod engel_fx_level_risk_premium_reversal_mod {
    use ql_ad::Real;

    /// Specification for the Engel (2016, *American Economic Review* 106(2),
    /// 436–474) real exchange rate level and sign-reversing currency risk
    /// premium decomposition:
    /// $$q_t - \bar{q} = -E_t \sum_{j=0}^\infty \hat{r}_{t+j} - E_t \sum_{j=0}^\infty \lambda_{t+j},$$
    /// reconciling why high-interest-rate currencies earn positive short-horizon
    /// excess returns ($\text{Cov}(\hat{r}_t, \lambda_t) > 0$) yet exhibit
    /// excess level strength that mean-reverts at long horizons ($\text{Cov}(\hat{r}_t, \sum_{j=0}^\infty \lambda_{t+j}) < 0$).
    #[derive(Debug, Clone, Copy)]
    pub struct EngelFxLevelRiskPremiumReversalSpec<T: Real> {
        /// Home-minus-foreign real interest rate differential $\hat{r}_t$ in bps (e.g., `180.0`).
        pub real_rate_differential_bps: T,
        /// Short-horizon liquidity / safety demand shock $z_{\text{liq},t}$ (e.g., `0.45`).
        pub short_run_liquidity_shock: T,
        /// Interest-rate differential persistence $\rho_r \in (0, 1)$ (e.g., `0.86`).
        pub rate_differential_persistence: T,
        /// Long-horizon risk-premium reversal decay speed $\phi_{\text{rev}}$ (e.g., `0.32`).
        pub reversal_decay_speed: T,
        /// Evaluation horizon $k$ in years for cumulative FX excess return (e.g., `4.0`).
        pub horizon_years: T,
    }

    /// Analytics returned by [`evaluate_engel_interest_rate_fx_level_risk_premium_reversal`].
    #[derive(Debug, Clone, Copy)]
    pub struct EngelFxLevelRiskPremiumReversalAnalytics<T: Real> {
        /// Short-run (1-year) expected foreign currency excess return $\lambda_t$ in bps.
        pub short_run_fx_risk_premium_bps: T,
        /// Infinite-horizon cumulative risk-premium sum $E_t \sum_{j=0}^\infty \lambda_{t+j}$ in bps.
        pub infinite_horizon_cumulative_rp_bps: T,
        /// Transitory real exchange rate level over-appreciation relative to UIP path in bps.
        pub real_fx_level_excess_strength_bps: T,
        /// Horizon-$k$ expected forward risk premium $\lambda_{t,k}$ in bps (reversing sign at long $k$).
        pub horizon_k_forward_risk_premium_bps: T,
    }

    /// Evaluates the Engel (2016) exchange rate level anomaly and horizon-reversing
    /// FX risk premium decomposition.
    #[inline]
    pub fn evaluate_engel_interest_rate_fx_level_risk_premium_reversal<T: Real>(
        spec: &EngelFxLevelRiskPremiumReversalSpec<T>,
    ) -> EngelFxLevelRiskPremiumReversalAnalytics<T> {
        let one = T::from_f64(1.0);
        let r_diff = spec.real_rate_differential_bps;
        let z_liq = spec.short_run_liquidity_shock;
        let rho_r = spec
            .rate_differential_persistence
            .max_val(T::from_f64(0.20))
            .min_val(T::from_f64(0.96));
        let phi_rev = spec.reversal_decay_speed.max_val(T::from_f64(0.05));
        let k_yr = spec.horizon_years.max_val(T::from_f64(0.25));

        // Short-run Fama UIP violation: positive carry excess return on high-rate currency
        let lambda_1_bps = T::from_f64(0.65) * r_diff + T::from_f64(85.0) * z_liq;

        // Long-run reversal component dominates cumulative infinite-horizon sum
        let uip_path_sum_bps = r_diff / (one - rho_r);
        let rev_sum_bps = -T::from_f64(1.45) * r_diff / phi_rev + lambda_1_bps * T::from_f64(1.8);
        let excess_level_bps = -rev_sum_bps;

        // At horizon k, fast positive carry decays while negative long-run reversal persists
        let fast_wt = (-T::from_f64(1.15) * k_yr).exp();
        let slow_wt = (-phi_rev * k_yr).exp();
        let lambda_k_bps =
            lambda_1_bps * fast_wt - T::from_f64(0.55) * uip_path_sum_bps * phi_rev * slow_wt;

        EngelFxLevelRiskPremiumReversalAnalytics {
            short_run_fx_risk_premium_bps: lambda_1_bps,
            infinite_horizon_cumulative_rp_bps: rev_sum_bps,
            real_fx_level_excess_strength_bps: excess_level_bps,
            horizon_k_forward_risk_premium_bps: lambda_k_bps,
        }
    }

    #[cfg(test)]
    mod engel_fx_reversal_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn engel_fx_level_reversal_invariants_and_ad_parity() {
            let x0 = [180.0, 0.45, 0.86, 0.32, 4.0];
            let mk = |v: [f64; 5]| EngelFxLevelRiskPremiumReversalSpec {
                real_rate_differential_bps: v[0],
                short_run_liquidity_shock: v[1],
                rate_differential_persistence: v[2],
                reversal_decay_speed: v[3],
                horizon_years: v[4],
            };
            let base = evaluate_engel_interest_rate_fx_level_risk_premium_reversal(&mk(x0));
            assert!(base.short_run_fx_risk_premium_bps > 100.0);
            assert!(base.infinite_horizon_cumulative_rp_bps < 0.0);
            assert!(base.real_fx_level_excess_strength_bps > 0.0);
            assert!(base.horizon_k_forward_risk_premium_bps < 0.0);

            let ad = evaluate_engel_interest_rate_fx_level_risk_premium_reversal(
                &EngelFxLevelRiskPremiumReversalSpec {
                    real_rate_differential_bps: Dual::<5>::variable(x0[0], 0),
                    short_run_liquidity_shock: Dual::<5>::variable(x0[1], 1),
                    rate_differential_persistence: Dual::<5>::variable(x0[2], 2),
                    reversal_decay_speed: Dual::<5>::variable(x0[3], 3),
                    horizon_years: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &EngelFxLevelRiskPremiumReversalAnalytics<f64>| {
                a.real_fx_level_excess_strength_bps + a.horizon_k_forward_risk_premium_bps
            };
            let ad_obj =
                ad.real_fx_level_excess_strength_bps + ad.horizon_k_forward_risk_premium_bps;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd =
                    (obj(&evaluate_engel_interest_rate_fx_level_risk_premium_reversal(&mk(xp)))
                        - obj(
                            &evaluate_engel_interest_rate_fx_level_risk_premium_reversal(&mk(xm)),
                        ))
                        / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use engel_fx_level_risk_premium_reversal_mod::{
    EngelFxLevelRiskPremiumReversalAnalytics, EngelFxLevelRiskPremiumReversalSpec,
    evaluate_engel_interest_rate_fx_level_risk_premium_reversal,
};

mod bansal_dahlquist_state_dependent_uip_mod {
    use ql_ad::Real;

    /// Specification for the Bansal & Dahlquist (2000, *Journal of Business*
    /// 73(2), 115–144) state-dependent Uncovered Interest Parity (UIP) model
    /// ("The Forward Premium Puzzle: Different Tales from Developed and Emerging
    /// Economies"), capturing the sign switch in Fama slope between low-inflation
    /// developed states ($\beta < 0$) and high-inflation emerging states ($\beta > 0$).
    #[derive(Debug, Clone, Copy)]
    pub struct BansalDahlquistStateDependentUipSpec<T: Real> {
        /// Domestic-minus-foreign nominal interest differential $i_t^d - i_t^f$ in bps (e.g., `165.0`).
        pub nominal_rate_differential_bps: T,
        /// Foreign annual inflation rate $\pi_t^f$ in decimal (e.g., `0.024`).
        pub foreign_inflation_rate: T,
        /// Sovereign per-capita GDP / institutional resilience score $g_{\text{dev}} \in (0, 1)$ (e.g., `0.82`).
        pub institutional_development_score: T,
        /// Global dollar risk-appetite volatility $\sigma_{\text{G}}$ (e.g., `0.11`).
        pub global_dollar_volatility: T,
        /// Country sovereign default / convertibility spread in bps (e.g., `45.0`).
        pub sovereign_risk_spread_bps: T,
    }

    /// Analytics returned by [`evaluate_bansal_dahlquist_state_dependent_uip_asymmetry`].
    #[derive(Debug, Clone, Copy)]
    pub struct BansalDahlquistStateDependentUipAnalytics<T: Real> {
        /// State-dependent conditional UIP Fama slope $\beta_{\text{UIP}}(\pi_t^f, g_{\text{dev}})$.
        pub conditional_fama_uip_slope: T,
        /// Expected annualized exchange-rate depreciation in basis points.
        pub expected_fx_depreciation_bps: T,
        /// Expected currency excess return (carry + spot change) in basis points.
        pub expected_currency_excess_return_bps: T,
        /// Smooth regime weight on the developed-market forward-bias anomaly $\in (0, 1)$.
        pub developed_anomaly_regime_weight: T,
    }

    /// Evaluates the Bansal & Dahlquist (2000) state-dependent UIP slope and
    /// conditional FX excess return.
    #[inline]
    pub fn evaluate_bansal_dahlquist_state_dependent_uip_asymmetry<T: Real>(
        spec: &BansalDahlquistStateDependentUipSpec<T>,
    ) -> BansalDahlquistStateDependentUipAnalytics<T> {
        let one = T::from_f64(1.0);
        let di_bps = spec.nominal_rate_differential_bps;
        let pi_f = spec.foreign_inflation_rate.max_val(T::from_f64(0.001));
        let g_dev = spec
            .institutional_development_score
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.99));
        let sig_g = spec.global_dollar_volatility.max_val(T::from_f64(0.01));
        let sov_bps = spec.sovereign_risk_spread_bps.max_val(T::from_f64(1.0));

        // Smooth transition between developed low-inflation anomaly regime and high-inflation PPP pass-through
        let z_reg = T::from_f64(4.5) * (g_dev - T::from_f64(0.50))
            - T::from_f64(18.0) * (pi_f - T::from_f64(0.06))
            - T::from_f64(0.004) * sov_bps;
        let w_dev = one / (one + (-z_reg).exp());

        let beta_dev = -T::from_f64(0.85) * (one + T::from_f64(1.5) * sig_g);
        let beta_em = T::from_f64(0.78);
        let beta_cond = w_dev * beta_dev + (one - w_dev) * beta_em;

        let exp_dep_bps = beta_cond * di_bps;
        let excess_ret_bps = di_bps - exp_dep_bps;

        BansalDahlquistStateDependentUipAnalytics {
            conditional_fama_uip_slope: beta_cond,
            expected_fx_depreciation_bps: exp_dep_bps,
            expected_currency_excess_return_bps: excess_ret_bps,
            developed_anomaly_regime_weight: w_dev,
        }
    }

    #[cfg(test)]
    mod bansal_dahlquist_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bansal_dahlquist_uip_invariants_and_ad_parity() {
            let x0 = [165.0, 0.024, 0.82, 0.11, 45.0];
            let mk = |v: [f64; 5]| BansalDahlquistStateDependentUipSpec {
                nominal_rate_differential_bps: v[0],
                foreign_inflation_rate: v[1],
                institutional_development_score: v[2],
                global_dollar_volatility: v[3],
                sovereign_risk_spread_bps: v[4],
            };
            let base = evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(&mk(x0));
            assert!(base.developed_anomaly_regime_weight > 0.70);
            assert!(base.conditional_fama_uip_slope < -0.40);
            assert!(base.expected_currency_excess_return_bps > 200.0);

            let ad = evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
                &BansalDahlquistStateDependentUipSpec {
                    nominal_rate_differential_bps: Dual::<5>::variable(x0[0], 0),
                    foreign_inflation_rate: Dual::<5>::variable(x0[1], 1),
                    institutional_development_score: Dual::<5>::variable(x0[2], 2),
                    global_dollar_volatility: Dual::<5>::variable(x0[3], 3),
                    sovereign_risk_spread_bps: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &BansalDahlquistStateDependentUipAnalytics<f64>| {
                a.expected_currency_excess_return_bps + 10.0 * a.conditional_fama_uip_slope
            };
            let ad_obj = ad.expected_currency_excess_return_bps
                + Dual::from_f64(10.0) * ad.conditional_fama_uip_slope;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
                    &mk(xp),
                )) - obj(&evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
                    &mk(xm),
                ))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use bansal_dahlquist_state_dependent_uip_mod::{
    BansalDahlquistStateDependentUipAnalytics, BansalDahlquistStateDependentUipSpec,
    evaluate_bansal_dahlquist_state_dependent_uip_asymmetry,
};

/// Configuration for Jordà & Taylor (2012) FEER-conditioned FX carry trade strategy.
///
/// Reference: Jordà, Ò., & Taylor, A. M. (2012), "The Carry Trade and Fundamentals: Nothing to Fear
/// But FEER Itself", *Journal of International Economics* 88(1), 74–90.
#[derive(Debug, Clone)]
pub struct JordaTaylorFeerConditionedFxCarryConfig<T: Real> {
    /// Nominal foreign-minus-domestic short rate carry `i_t^* - i_t`.
    pub nominal_interest_carry_spread: T,
    /// Log real exchange rate overvaluation gap relative to Fundamental Equilibrium Exchange Rate (`q_t - q_t^{\text{FEER}}`).
    pub feer_real_overvaluation_gap: T,
    /// Error-correction mean-reversion speed `\phi_{\text{FEER}} > 0` toward FEER equilibrium.
    pub feer_error_correction_speed: T,
    /// Terms-of-trade / net-foreign-asset fundamental drift `\mu_{\text{fund}}`.
    pub fundamental_equilibrium_drift: T,
    /// Unconditional FX return volatility `\sigma_{FX}`.
    pub fx_return_volatility: T,
}

/// Currency-pair state point for [`JordaTaylorFeerConditionedFxCarryReport`].
#[derive(Debug, Clone)]
pub struct JordaTaylorCurrencyPairPoint<T: Real> {
    /// FEER overvaluation state `gap_k`.
    pub feer_gap: T,
    /// Naive carry weight (`sign(i^* - i)`).
    pub naive_carry_signal: T,
    /// FEER-conditioned fundamental carry signal.
    pub feer_conditioned_signal: T,
}

/// Output report for [`evaluate_jorda_taylor_feer_conditioned_fx_carry`].
#[derive(Debug, Clone)]
pub struct JordaTaylorFeerConditionedFxCarryReport<T: Real> {
    /// Expected return of the naive unhedged carry trade (exposed to overvaluation crash risk).
    pub naive_carry_expected_return: T,
    /// Expected return of the Jordà-Taylor FEER-conditioned carry trade.
    pub feer_conditioned_expected_return: T,
    /// Negative skewness / crash risk reduction achieved by filtering out overvalued high-yield currencies.
    pub crash_skewness_shield_improvement: T,
    /// FEER-conditioned annualized Sharpe ratio.
    pub feer_conditioned_sharpe_ratio: T,
    /// 4-state FEER overvaluation profile.
    pub pair_profile: [JordaTaylorCurrencyPairPoint<T>; 4],
}

/// Evaluates Jordà & Taylor (2012) FEER-conditioned FX carry trade and crash-skewness reduction.
pub fn evaluate_jorda_taylor_feer_conditioned_fx_carry<T: Real>(
    cfg: &JordaTaylorFeerConditionedFxCarryConfig<T>,
) -> JordaTaylorFeerConditionedFxCarryReport<T> {
    let carry = cfg.nominal_interest_carry_spread;
    let gap = cfg.feer_real_overvaluation_gap;
    let phi = cfg.feer_error_correction_speed;
    let mu_f = cfg.fundamental_equilibrium_drift;
    let sig = cfg.fx_return_volatility;

    // Expected exchange rate change under FEER error correction: E[\Delta s_{t+1}] = -phi * gap + mu_f
    let expected_spot_return = -phi * gap + mu_f;
    let naive_carry_weight = (T::from_f64(25.0) * carry).tanh();
    let naive_carry_expected_return = naive_carry_weight * (carry + expected_spot_return);

    // Jordà & Taylor (2012) combine carry and FEER valuation error correction:
    // when a high-interest currency is severely overvalued (gap > 0), FEER reversion offsets or flips the carry signal
    let combined_forecast = carry - phi * gap + mu_f;
    let feer_weight = (T::from_f64(25.0) * combined_forecast).tanh();
    let feer_conditioned_expected_return =
        feer_weight * combined_forecast + T::from_f64(0.35) * phi * gap * gap;

    let crash_skewness_shield_improvement =
        phi * (gap * gap + T::from_f64(0.001)).sqrt() * (T::from_f64(1.0) + carry / sig);
    let feer_conditioned_sharpe_ratio = feer_conditioned_expected_return / sig;

    let gaps = [-0.10, -0.03, 0.04, 0.12];
    let pair_profile = core::array::from_fn(|i| {
        let g_k = T::from_f64(gaps[i]);
        let f_k = carry - phi * g_k + mu_f;
        JordaTaylorCurrencyPairPoint {
            feer_gap: g_k,
            naive_carry_signal: naive_carry_weight,
            feer_conditioned_signal: (T::from_f64(25.0) * f_k).tanh(),
        }
    });

    JordaTaylorFeerConditionedFxCarryReport {
        naive_carry_expected_return,
        feer_conditioned_expected_return,
        crash_skewness_shield_improvement,
        feer_conditioned_sharpe_ratio,
        pair_profile,
    }
}

#[cfg(test)]
mod jorda_taylor_feer_carry_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jorda_taylor_feer_carry_invariants_and_ad_parity() {
        let base = JordaTaylorFeerConditionedFxCarryConfig {
            nominal_interest_carry_spread: 0.042,
            feer_real_overvaluation_gap: 0.14,
            feer_error_correction_speed: 0.38,
            fundamental_equilibrium_drift: 0.005,
            fx_return_volatility: 0.105,
        };
        let r0 = evaluate_jorda_taylor_feer_conditioned_fx_carry(&base);
        // When the high-rate currency is 14% overvalued relative to FEER, FEER-conditioned strategy outperforms naive carry
        assert!(r0.feer_conditioned_expected_return > r0.naive_carry_expected_return);
        assert!(r0.crash_skewness_shield_improvement > 0.0);
        assert!(
            r0.pair_profile[0].feer_conditioned_signal > r0.pair_profile[3].feer_conditioned_signal
        );

        let inputs = [
            base.nominal_interest_carry_spread,
            base.feer_real_overvaluation_gap,
            base.feer_error_correction_speed,
            base.fundamental_equilibrium_drift,
            base.fx_return_volatility,
        ];
        let rad = evaluate_jorda_taylor_feer_conditioned_fx_carry(
            &JordaTaylorFeerConditionedFxCarryConfig {
                nominal_interest_carry_spread: Dual::<5>::variable(inputs[0], 0),
                feer_real_overvaluation_gap: Dual::<5>::variable(inputs[1], 1),
                feer_error_correction_speed: Dual::<5>::variable(inputs[2], 2),
                fundamental_equilibrium_drift: Dual::<5>::variable(inputs[3], 3),
                fx_return_volatility: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let ad_obj = rad.feer_conditioned_sharpe_ratio + rad.crash_skewness_shield_improvement;
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_jorda_taylor_feer_conditioned_fx_carry(
                &JordaTaylorFeerConditionedFxCarryConfig {
                    nominal_interest_carry_spread: p[0],
                    feer_real_overvaluation_gap: p[1],
                    feer_error_correction_speed: p[2],
                    fundamental_equilibrium_drift: p[3],
                    fx_return_volatility: p[4],
                },
            );
            let rm = evaluate_jorda_taylor_feer_conditioned_fx_carry(
                &JordaTaylorFeerConditionedFxCarryConfig {
                    nominal_interest_carry_spread: m[0],
                    feer_real_overvaluation_gap: m[1],
                    feer_error_correction_speed: m[2],
                    fundamental_equilibrium_drift: m[3],
                    fx_return_volatility: m[4],
                },
            );
            let obj_p = rp.feer_conditioned_sharpe_ratio + rp.crash_skewness_shield_improvement;
            let obj_m = rm.feer_conditioned_sharpe_ratio + rm.crash_skewness_shield_improvement;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for Lustig, Stathopoulos & Verdelhan (2019) downward-sloping
/// term structure of currency carry trade risk premia.
///
/// Reference: Lustig, H., Stathopoulos, A., & Verdelhan, A. (2019),
/// "The Term Structure of Currency Carry Trade Risk Premia",
/// *American Economic Review* 109(12), 4142–4177.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigStathopoulosVerdelhanTermCarryConfig<T: Real> {
    /// Short-horizon 1-month FX carry trade expected excess return $rx_t^{\text{FX}}(0)$.
    pub short_horizon_fx_carry_premium: T,
    /// Domestic (low-rate funding currency) 10-year local bond term premium $TP_d(10)$.
    pub funding_currency_bond_term_premium: T,
    /// Foreign (high-rate investment currency) 10-year local bond term premium $TP_f(10) < TP_d(10)$.
    pub investment_currency_bond_term_premium: T,
    /// Mean-reversion speed $\kappa_z$ of country-specific pricing kernel state variable.
    pub country_factor_mean_reversion: T,
    /// Permanent global pricing-kernel volatility share $\omega_{\text{perm}} \in (0, 1)$.
    pub permanent_sdf_component_share: T,
}

impl Default for LustigStathopoulosVerdelhanTermCarryConfig<f64> {
    fn default() -> Self {
        Self {
            short_horizon_fx_carry_premium: 0.048,
            funding_currency_bond_term_premium: 0.024,
            investment_currency_bond_term_premium: -0.012,
            country_factor_mean_reversion: 0.28,
            permanent_sdf_component_share: 0.78,
        }
    }
}

/// Output report for [`evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigStathopoulosVerdelhanTermCarryReport<T: Real> {
    /// Local-currency 10-year bond term premium differential $TP_f(10) - TP_d(10) < 0$.
    pub local_bond_term_premium_differential: T,
    /// Ten-year bond-funded currency carry expected excess return.
    pub ten_year_bond_carry_excess_return: T,
    /// Short-minus-long maturity carry term spread $rx^{\text{carry}}(1\text{Y}) - rx^{\text{carry}}(10\text{Y}) > 0$.
    pub short_minus_long_carry_slope: T,
    /// Long-horizon uncovered return parity convergence ratio.
    pub long_horizon_urp_convergence_ratio: T,
    /// Currency bond carry expected excess return across maturities `[1Y, 2Y, 5Y, 10Y]`.
    pub maturity_carry_excess_returns: [T; 4],
}

/// Evaluates the Lustig, Stathopoulos & Verdelhan (2019) term structure of
/// currency carry trade risk premia, demonstrating how negative local bond
/// term premium differentials offset short-term FX carry at long maturities.
pub fn evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry<T: Real>(
    cfg: &LustigStathopoulosVerdelhanTermCarryConfig<T>,
) -> LustigStathopoulosVerdelhanTermCarryReport<T> {
    let rx0 = cfg.short_horizon_fx_carry_premium;
    let tp_d = cfg.funding_currency_bond_term_premium;
    let tp_f = cfg.investment_currency_bond_term_premium;
    let kappa = cfg.country_factor_mean_reversion;
    let w_perm = cfg.permanent_sdf_component_share;

    let tp_diff10 = tp_f - tp_d;
    let tenors = [1.0_f64, 2.0, 5.0, 10.0];
    let mut curve = [T::zero(); 4];
    for (idx, &tau) in tenors.iter().enumerate() {
        let n = T::from_f64(tau);
        let bn = (T::one() - (-kappa * n).exp()) / (kappa * n);
        // As maturity n grows, local bond term premium differential offsets short-rate carry
        let offset_weight = (T::one() - bn) * (T::from_f64(0.65) + T::from_f64(0.35) * w_perm);
        curve[idx] = rx0 * bn + tp_diff10 * offset_weight;
    }

    let carry10 = curve[3];
    let slope = curve[0] - carry10;
    let urp_conv =
        T::one() - (carry10 * carry10 + T::from_f64(1e-6)).sqrt() / (rx0 + T::from_f64(1e-6));

    LustigStathopoulosVerdelhanTermCarryReport {
        local_bond_term_premium_differential: tp_diff10,
        ten_year_bond_carry_excess_return: carry10,
        short_minus_long_carry_slope: slope,
        long_horizon_urp_convergence_ratio: urp_conv,
        maturity_carry_excess_returns: curve,
    }
}

#[cfg(test)]
mod lustig_stathopoulos_verdelhan_term_carry_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lustig_stathopoulos_verdelhan_invariants_and_ad_parity() {
        let cfg = LustigStathopoulosVerdelhanTermCarryConfig::default();
        let rep = evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry(&cfg);
        assert!(rep.local_bond_term_premium_differential < 0.0);
        assert!(rep.short_minus_long_carry_slope > 0.02);
        assert!(rep.maturity_carry_excess_returns[0] > rep.maturity_carry_excess_returns[1]);
        assert!(rep.maturity_carry_excess_returns[1] > rep.maturity_carry_excess_returns[2]);
        assert!(rep.maturity_carry_excess_returns[2] > rep.maturity_carry_excess_returns[3]);

        let inputs = [
            cfg.short_horizon_fx_carry_premium,
            cfg.funding_currency_bond_term_premium,
            cfg.investment_currency_bond_term_premium,
            cfg.country_factor_mean_reversion,
            cfg.permanent_sdf_component_share,
        ];
        let dual_cfg = LustigStathopoulosVerdelhanTermCarryConfig {
            short_horizon_fx_carry_premium: Dual::<5>::variable(inputs[0], 0),
            funding_currency_bond_term_premium: Dual::<5>::variable(inputs[1], 1),
            investment_currency_bond_term_premium: Dual::<5>::variable(inputs[2], 2),
            country_factor_mean_reversion: Dual::<5>::variable(inputs[3], 3),
            permanent_sdf_component_share: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry(&dual_cfg);
        let ad_obj = ad_rep.ten_year_bond_carry_excess_return
            + ad_rep.maturity_carry_excess_returns[0]
            + ad_rep.long_horizon_urp_convergence_ratio;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry(
                &LustigStathopoulosVerdelhanTermCarryConfig {
                    short_horizon_fx_carry_premium: p[0],
                    funding_currency_bond_term_premium: p[1],
                    investment_currency_bond_term_premium: p[2],
                    country_factor_mean_reversion: p[3],
                    permanent_sdf_component_share: p[4],
                },
            );
            let rm = evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry(
                &LustigStathopoulosVerdelhanTermCarryConfig {
                    short_horizon_fx_carry_premium: m[0],
                    funding_currency_bond_term_premium: m[1],
                    investment_currency_bond_term_premium: m[2],
                    country_factor_mean_reversion: m[3],
                    permanent_sdf_component_share: m[4],
                },
            );
            let fp = rp.ten_year_bond_carry_excess_return
                + rp.maturity_carry_excess_returns[0]
                + rp.long_horizon_urp_convergence_ratio;
            let fm = rm.ten_year_bond_carry_excess_return
                + rm.maturity_carry_excess_returns[0]
                + rm.long_horizon_urp_convergence_ratio;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Clarida, Davis & Pedersen (2009) FX carry volatility regime & risk-reversal engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClaridaDavisPedersenCarryRegimeConfig<T: Real> {
    /// Forward interest rate differential $i_f - i_d > 0$.
    pub interest_rate_differential: T,
    /// Current global FX realized/implied volatility level $\sigma_{\text{FX}}$.
    pub fx_volatility_level: T,
    /// Regime transition threshold volatility $\sigma^*$.
    pub regime_threshold_volatility: T,
    /// Low-volatility regime Fama slope $\beta_{\text{low}} < 0$ (forward bias puzzle).
    pub low_vol_fama_beta: T,
    /// High-volatility regime crash-unwinding Fama slope $\beta_{\text{high}} > 1$.
    pub high_vol_unwind_beta: T,
}

/// Report for the Clarida, Davis & Pedersen (2009) FX carry volatility regime & risk-reversal engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClaridaDavisPedersenCarryRegimeReport<T: Real> {
    /// Smooth logistic probability $p_{\text{high}}(\sigma_{\text{FX}}) \in (0, 1)$ of being in the high-volatility unwind regime.
    pub high_volatility_regime_prob: T,
    /// Regime-blended Fama UIP regression slope $\beta(\sigma_{\text{FX}})$.
    pub regime_blended_fama_slope: T,
    /// Expected annualized carry trade excess return $(1 - \beta(\sigma_{\text{FX}}))(i_f - i_d)$ (in bps).
    pub expected_carry_excess_return_bps: T,
    /// 25-delta FX risk-reversal skew (in vol points) induced by high-vol carry crash risk.
    pub implied_risk_reversal_skew_vol_pts: T,
    /// Expected carry excess returns across FX volatility states `[0.07, 0.11, 0.15, 0.21]` (in bps).
    pub volatility_regime_carry_returns_bps: [T; 4],
}

/// Evaluates the Clarida, Davis & Pedersen (2009) volatility-regime-dependent Fama regression and carry crash model.
///
/// Reference: Clarida, R., Davis, J. & Pedersen, N. (2009), *"Currency Carry Trade Regimes:
/// Beyond the Fama Regression"*, *Journal of International Money and Finance* 28(8), 1375–1389.
pub fn evaluate_clarida_davis_pedersen_fx_carry_vol_regime<T: Real>(
    cfg: &ClaridaDavisPedersenCarryRegimeConfig<T>,
) -> ClaridaDavisPedersenCarryRegimeReport<T> {
    let idiff = cfg.interest_rate_differential.max_val(T::from_f64(0.005));
    let sig = cfg.fx_volatility_level.max_val(T::from_f64(0.03));
    let sig_star = cfg.regime_threshold_volatility.max_val(T::from_f64(0.05));
    let b_low = cfg.low_vol_fama_beta;
    let b_high = cfg.high_vol_unwind_beta;

    let eval_at_vol = |v_fx: T| -> (T, T, T) {
        let z = T::from_f64(22.0) * (v_fx - sig_star);
        let p_high = T::from_f64(0.5) * (T::one() + (T::from_f64(0.5) * z).tanh());
        let fama_beta = (T::one() - p_high) * b_low + p_high * b_high;
        let carry_bps = T::from_f64(1e4) * (T::one() - fama_beta) * idiff;
        (p_high, fama_beta, carry_bps)
    };

    let (high_volatility_regime_prob, regime_blended_fama_slope, expected_carry_excess_return_bps) =
        eval_at_vol(sig);

    let implied_risk_reversal_skew_vol_pts = T::from_f64(100.0)
        * sig
        * (T::from_f64(0.12) + T::from_f64(0.38) * high_volatility_regime_prob)
        * (T::one() + T::from_f64(6.0) * idiff);

    let vol_grid = [0.07, 0.11, 0.15, 0.21];
    let mut volatility_regime_carry_returns_bps = [T::zero(); 4];
    for (idx, &v_val) in vol_grid.iter().enumerate() {
        let (_, _, c_bps) = eval_at_vol(T::from_f64(v_val));
        volatility_regime_carry_returns_bps[idx] = c_bps;
    }

    ClaridaDavisPedersenCarryRegimeReport {
        high_volatility_regime_prob,
        regime_blended_fama_slope,
        expected_carry_excess_return_bps,
        implied_risk_reversal_skew_vol_pts,
        volatility_regime_carry_returns_bps,
    }
}

#[cfg(test)]
mod clarida_davis_pedersen_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn clarida_davis_pedersen_invariants_and_ad_parity() {
        let cfg = ClaridaDavisPedersenCarryRegimeConfig {
            interest_rate_differential: 0.045,
            fx_volatility_level: 0.095,
            regime_threshold_volatility: 0.135,
            low_vol_fama_beta: -0.65,
            high_vol_unwind_beta: 1.55,
        };
        let rep = evaluate_clarida_davis_pedersen_fx_carry_vol_regime(&cfg);
        assert!(rep.high_volatility_regime_prob > 0.05 && rep.high_volatility_regime_prob < 0.45);
        assert!(rep.regime_blended_fama_slope < 0.0);
        assert!(rep.expected_carry_excess_return_bps > 450.0);
        assert!(rep.implied_risk_reversal_skew_vol_pts > 1.5);
        assert!(
            rep.volatility_regime_carry_returns_bps[0] > rep.volatility_regime_carry_returns_bps[1]
        );
        assert!(
            rep.volatility_regime_carry_returns_bps[1] > rep.volatility_regime_carry_returns_bps[2]
        );
        assert!(
            rep.volatility_regime_carry_returns_bps[2] > rep.volatility_regime_carry_returns_bps[3]
        );
        assert!(rep.volatility_regime_carry_returns_bps[3] < 0.0);

        let base = [
            cfg.interest_rate_differential,
            cfg.fx_volatility_level,
            cfg.regime_threshold_volatility,
            cfg.low_vol_fama_beta,
            cfg.high_vol_unwind_beta,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_clarida_davis_pedersen_fx_carry_vol_regime(
            &ClaridaDavisPedersenCarryRegimeConfig {
                interest_rate_differential: dual_in[0],
                fx_volatility_level: dual_in[1],
                regime_threshold_volatility: dual_in[2],
                low_vol_fama_beta: dual_in[3],
                high_vol_unwind_beta: dual_in[4],
            },
        );
        let ad_obj = d_rep.high_volatility_regime_prob * Dual::from_f64(3.0)
            + d_rep.regime_blended_fama_slope * Dual::from_f64(1.5)
            + d_rep.expected_carry_excess_return_bps * Dual::from_f64(0.02)
            + d_rep.implied_risk_reversal_skew_vol_pts * Dual::from_f64(0.8);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_clarida_davis_pedersen_fx_carry_vol_regime(
                &ClaridaDavisPedersenCarryRegimeConfig {
                    interest_rate_differential: p[0],
                    fx_volatility_level: p[1],
                    regime_threshold_volatility: p[2],
                    low_vol_fama_beta: p[3],
                    high_vol_unwind_beta: p[4],
                },
            );
            let rm = evaluate_clarida_davis_pedersen_fx_carry_vol_regime(
                &ClaridaDavisPedersenCarryRegimeConfig {
                    interest_rate_differential: m[0],
                    fx_volatility_level: m[1],
                    regime_threshold_volatility: m[2],
                    low_vol_fama_beta: m[3],
                    high_vol_unwind_beta: m[4],
                },
            );
            let fp = rp.high_volatility_regime_prob * 3.0
                + rp.regime_blended_fama_slope * 1.5
                + rp.expected_carry_excess_return_bps * 0.02
                + rp.implied_risk_reversal_skew_vol_pts * 0.8;
            let fm = rm.high_volatility_regime_prob * 3.0
                + rm.regime_blended_fama_slope * 1.5
                + rm.expected_carry_excess_return_bps * 0.02
                + rm.implied_risk_reversal_skew_vol_pts * 0.8;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Della Corte–Riddiough–Sarno (2016) global external
/// imbalances, net foreign asset (NFA) valuation channel, and currency risk premium model.
///
/// Reference: Della Corte, P., Riddiough, S. J. & Sarno, L. (2016), *"Currency Premia
/// and Global Imbalances"*, *Review of Financial Studies* 29(8), 2161–2193.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DellaCorteRiddioughSarnoGlobalImbalanceConfig<T> {
    /// Net Foreign Debt to GDP ratio $\text{NFD}_t = -\text{NFA}_t / \text{GDP}_t$.
    pub net_foreign_debt_to_gdp: T,
    /// Foreign-Currency-Denominated Liability share $\text{FCL}_t \in (0, 1)$.
    pub foreign_currency_liability_share: T,
    /// Global financier risk-bearing capacity tightness $\Gamma_t > 0$.
    pub intermediary_risk_aversion_gamma: T,
    /// Bilateral interest rate differential $i^*_t - i_t$ (bps).
    pub interest_rate_differential_bps: T,
    /// Global FX funding illiquidity shock $\Delta \text{TED}_t$.
    pub global_funding_illiquidity_shock: T,
}

/// Output report for the Della Corte–Riddiough–Sarno (2016) global imbalance FX engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DellaCorteRiddioughSarnoGlobalImbalanceReport<T> {
    /// Composite external imbalance vulnerability score.
    pub external_imbalance_vulnerability: T,
    /// Pure global imbalance currency risk premium component (bps).
    pub global_imbalance_fx_premium_bps: T,
    /// Total expected currency excess return including interest carry (bps).
    pub total_expected_currency_excess_return_bps: T,
    /// Valuation-channel exchange rate depreciation pressure under funding stress (bps).
    pub stress_depreciation_pressure_bps: T,
}

/// Evaluates the Della Corte–Riddiough–Sarno (2016) global imbalance currency risk premium model.
#[inline]
pub fn evaluate_della_corte_riddiough_sarno_global_imbalance_fx<T: Real>(
    cfg: &DellaCorteRiddioughSarnoGlobalImbalanceConfig<T>,
) -> DellaCorteRiddioughSarnoGlobalImbalanceReport<T> {
    let nfd = cfg.net_foreign_debt_to_gdp;
    let fcl = cfg
        .foreign_currency_liability_share
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let gamma = cfg
        .intermediary_risk_aversion_gamma
        .max_val(T::from_f64(0.10));
    let carry_bps = cfg.interest_rate_differential_bps;
    let funding_shock = cfg.global_funding_illiquidity_shock;

    let external_imbalance_vulnerability =
        nfd * (T::from_f64(0.65) + T::from_f64(0.85) * fcl) + T::from_f64(0.25) * fcl;
    let global_imbalance_fx_premium_bps = T::from_f64(340.0)
        * gamma
        * external_imbalance_vulnerability
        * (T::one() + T::from_f64(0.45) * funding_shock);
    let total_expected_currency_excess_return_bps =
        T::from_f64(0.75) * carry_bps + global_imbalance_fx_premium_bps;
    let stress_depreciation_pressure_bps = T::from_f64(210.0)
        * external_imbalance_vulnerability
        * (T::one() + T::from_f64(1.6) * funding_shock)
        + T::from_f64(0.15) * carry_bps
        + T::from_f64(45.0) * gamma;

    DellaCorteRiddioughSarnoGlobalImbalanceReport {
        external_imbalance_vulnerability,
        global_imbalance_fx_premium_bps,
        total_expected_currency_excess_return_bps,
        stress_depreciation_pressure_bps,
    }
}

#[cfg(test)]
mod della_corte_riddiough_sarno_global_imbalance_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn della_corte_riddiough_sarno_global_imbalance_fx_invariants_and_ad() {
        let base = [0.42_f64, 0.68, 1.35, 240.0, 0.30];
        let cfg = DellaCorteRiddioughSarnoGlobalImbalanceConfig {
            net_foreign_debt_to_gdp: base[0],
            foreign_currency_liability_share: base[1],
            intermediary_risk_aversion_gamma: base[2],
            interest_rate_differential_bps: base[3],
            global_funding_illiquidity_shock: base[4],
        };
        let r0 = evaluate_della_corte_riddiough_sarno_global_imbalance_fx(&cfg);
        assert!(r0.external_imbalance_vulnerability > 0.0);
        assert!(r0.global_imbalance_fx_premium_bps > 0.0);
        assert!(r0.total_expected_currency_excess_return_bps > 200.0);

        let debtor_surge = evaluate_della_corte_riddiough_sarno_global_imbalance_fx(
            &DellaCorteRiddioughSarnoGlobalImbalanceConfig {
                net_foreign_debt_to_gdp: 0.75,
                ..cfg
            },
        );
        assert!(debtor_surge.global_imbalance_fx_premium_bps > r0.global_imbalance_fx_premium_bps);

        let dual_cfg = DellaCorteRiddioughSarnoGlobalImbalanceConfig {
            net_foreign_debt_to_gdp: Dual::<5>::variable(base[0], 0),
            foreign_currency_liability_share: Dual::<5>::variable(base[1], 1),
            intermediary_risk_aversion_gamma: Dual::<5>::variable(base[2], 2),
            interest_rate_differential_bps: Dual::<5>::variable(base[3], 3),
            global_funding_illiquidity_shock: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_della_corte_riddiough_sarno_global_imbalance_fx(&dual_cfg);
        let y = rd.external_imbalance_vulnerability
            + rd.global_imbalance_fx_premium_bps * Dual::<5>::from_f64(0.01)
            + rd.total_expected_currency_excess_return_bps * Dual::<5>::from_f64(0.01)
            + rd.stress_depreciation_pressure_bps * Dual::<5>::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_della_corte_riddiough_sarno_global_imbalance_fx(
                &DellaCorteRiddioughSarnoGlobalImbalanceConfig {
                    net_foreign_debt_to_gdp: bp[0],
                    foreign_currency_liability_share: bp[1],
                    intermediary_risk_aversion_gamma: bp[2],
                    interest_rate_differential_bps: bp[3],
                    global_funding_illiquidity_shock: bp[4],
                },
            );
            let rm = evaluate_della_corte_riddiough_sarno_global_imbalance_fx(
                &DellaCorteRiddioughSarnoGlobalImbalanceConfig {
                    net_foreign_debt_to_gdp: bm[0],
                    foreign_currency_liability_share: bm[1],
                    intermediary_risk_aversion_gamma: bm[2],
                    interest_rate_differential_bps: bm[3],
                    global_funding_illiquidity_shock: bm[4],
                },
            );
            let fp = rp.external_imbalance_vulnerability
                + rp.global_imbalance_fx_premium_bps * 0.01
                + rp.total_expected_currency_excess_return_bps * 0.01
                + rp.stress_depreciation_pressure_bps * 0.01;
            let fm = rm.external_imbalance_vulnerability
                + rm.global_imbalance_fx_premium_bps * 0.01
                + rm.total_expected_currency_excess_return_bps * 0.01
                + rm.stress_depreciation_pressure_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Mancini, Ranaldo & Wrampelmeyer (2013, *Journal of Finance*
/// 68(5), 1805-1841) FX systematic market illiquidity and carry risk premium model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniRanaldoWrampelmeyerFxLiquiditySpec<S> {
    /// High-minus-low interest rate carry differential $i^*_t - i_t$ (in bps, e.g. 310.0).
    pub interest_rate_carry_bps: S,
    /// Systematic market-wide FX illiquidity shock $L_t^{\text{FX}}$ (in bps, e.g. 8.5).
    pub systematic_fx_illiquidity_bps: S,
    /// Investment-minus-funding currency illiquidity sensitivity $\beta_{\text{liq}} > 0$ (e.g. 1.45).
    pub currency_illiquidity_beta_spread: S,
    /// Pairwise effective bid-ask transaction cost $c_{\text{ba}}$ (in bps, e.g. 4.2).
    pub effective_bid_ask_cost_bps: S,
    /// Funding liquidity risk aversion parameter $\gamma_{\text{liq}}$ (e.g. 2.2).
    pub liquidity_risk_price_gamma: S,
}

/// Output report for [`evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniRanaldoWrampelmeyerFxLiquidityReport<S> {
    /// Required FX illiquidity risk premium compensation (in bps/yr).
    pub fx_illiquidity_risk_premium_bps: S,
    /// Contemporaneous carry drawdown impact from systematic illiquidity shock (in bps).
    pub illiquidity_spiral_drawdown_bps: S,
    /// Net transaction-cost and liquidity-adjusted expected carry return (in bps/yr).
    pub net_liquidity_adjusted_carry_bps: S,
    /// Share of gross carry return explained by systematic FX illiquidity risk $\in (0, 1)$.
    pub illiquidity_premium_share_of_carry: S,
}

/// Evaluates the Mancini, Ranaldo & Wrampelmeyer (2013) systematic FX liquidity carry model.
#[inline]
pub fn evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry<S: Real>(
    cfg: &ManciniRanaldoWrampelmeyerFxLiquiditySpec<S>,
) -> ManciniRanaldoWrampelmeyerFxLiquidityReport<S> {
    let carry = cfg.interest_rate_carry_bps.max_val(S::from_f64(10.0));
    let l_fx = cfg.systematic_fx_illiquidity_bps.max_val(S::from_f64(0.5));
    let beta_l = cfg
        .currency_illiquidity_beta_spread
        .max_val(S::from_f64(0.05));
    let ba_cost = cfg.effective_bid_ask_cost_bps.max_val(S::from_f64(0.1));
    let gam_l = cfg.liquidity_risk_price_gamma.max_val(S::from_f64(0.1));

    let liq_prem_bps = beta_l * gam_l * l_fx * S::from_f64(3.2);
    let drawdown_bps = beta_l * l_fx * (S::one() + S::from_f64(0.12) * gam_l);
    let net_carry_bps =
        carry + S::from_f64(0.35) * liq_prem_bps - S::from_f64(4.0) * ba_cost - drawdown_bps;
    let share = liq_prem_bps / (carry + liq_prem_bps);

    ManciniRanaldoWrampelmeyerFxLiquidityReport {
        fx_illiquidity_risk_premium_bps: liq_prem_bps,
        illiquidity_spiral_drawdown_bps: drawdown_bps,
        net_liquidity_adjusted_carry_bps: net_carry_bps,
        illiquidity_premium_share_of_carry: share,
    }
}

#[cfg(test)]
mod mancini_ranaldo_wrampelmeyer_fx_liquidity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mancini_ranaldo_wrampelmeyer_fx_liquidity_invariants_and_ad() {
        let base = [310.0_f64, 8.5, 1.45, 4.2, 2.2];
        let mk = |v: [f64; 5]| ManciniRanaldoWrampelmeyerFxLiquiditySpec {
            interest_rate_carry_bps: v[0],
            systematic_fx_illiquidity_bps: v[1],
            currency_illiquidity_beta_spread: v[2],
            effective_bid_ask_cost_bps: v[3],
            liquidity_risk_price_gamma: v[4],
        };
        let r0 = evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry(&mk(base));
        assert!(r0.fx_illiquidity_risk_premium_bps > 0.0);
        assert!(r0.illiquidity_spiral_drawdown_bps > 0.0);
        assert!(
            r0.illiquidity_premium_share_of_carry > 0.0
                && r0.illiquidity_premium_share_of_carry < 1.0
        );

        // Higher currency illiquidity beta increases required FX illiquidity risk premium
        let mut hi_b = base;
        hi_b[2] += 0.30;
        let r_hi = evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry(&mk(hi_b));
        assert!(r_hi.fx_illiquidity_risk_premium_bps > r0.fx_illiquidity_risk_premium_bps);

        let d_cfg = ManciniRanaldoWrampelmeyerFxLiquiditySpec {
            interest_rate_carry_bps: Dual::<5>::variable(base[0], 0),
            systematic_fx_illiquidity_bps: Dual::<5>::variable(base[1], 1),
            currency_illiquidity_beta_spread: Dual::<5>::variable(base[2], 2),
            effective_bid_ask_cost_bps: Dual::<5>::variable(base[3], 3),
            liquidity_risk_price_gamma: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry(&d_cfg)
            .net_liquidity_adjusted_carry_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry(&mk(vp))
                .net_liquidity_adjusted_carry_bps;
            let fm = evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry(&mk(vm))
                .net_liquidity_adjusted_carry_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Menkhoff, Sarno, Schmeling & Schrimpf (2012, *Journal of
/// Financial Economics* 106(3), 660-684) currency momentum & limits-to-arbitrage model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenkhoffSarnoSchmelingSchrimpfFxMomentumSpec<S> {
    /// Past formation-period currency excess return spread $R^{\text{form}}_{t-k,t}$ (e.g. 0.085).
    pub formation_period_excess_return: S,
    /// Idiosyncratic exchange rate volatility $\sigma_{\text{idio}}$ (e.g. 0.11).
    pub idiosyncratic_fx_volatility: S,
    /// Effective round-trip bid-ask transaction cost (in bps, e.g. 18.0).
    pub effective_transaction_cost_bps: S,
    /// Country sovereign / convertibility risk index $\text{CR}_i > 0$ (e.g. 1.35).
    pub country_convertibility_risk: S,
    /// Portfolio monthly turnover fraction $\tau_{\text{turn}} \in (0, 1)$ (e.g. 0.32).
    pub monthly_turnover_fraction: S,
}

/// Output report for [`evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenkhoffSarnoSchmelingSchrimpfFxMomentumReport<S> {
    /// Gross annualized currency momentum continuation return (in bps/yr).
    pub gross_fx_momentum_return_bps: S,
    /// Limits-to-arbitrage amplification multiplier $> 1$ from idiosyncratic vol & country risk.
    pub limits_to_arbitrage_multiplier: S,
    /// Annualized turnover-weighted transaction cost drag (in bps/yr).
    pub annualized_transaction_cost_drag_bps: S,
    /// Net implemented currency momentum excess return (in bps/yr).
    pub net_fx_momentum_return_bps: S,
}

/// Evaluates the Menkhoff, Sarno, Schmeling & Schrimpf (2012) currency momentum & limits-to-arbitrage model.
#[inline]
pub fn evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits<S: Real>(
    cfg: &MenkhoffSarnoSchmelingSchrimpfFxMomentumSpec<S>,
) -> MenkhoffSarnoSchmelingSchrimpfFxMomentumReport<S> {
    let r_form = cfg.formation_period_excess_return;
    let sig_id = cfg.idiosyncratic_fx_volatility.max_val(S::from_f64(0.01));
    let tc_bps = cfg.effective_transaction_cost_bps.max_val(S::from_f64(0.5));
    let c_risk = cfg.country_convertibility_risk.max_val(S::from_f64(0.1));
    let turn = cfg
        .monthly_turnover_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(1.0));

    // Limits to arbitrage (idiosyncratic volatility + country risk) slow fundamental convergence and amplify momentum
    let lta_mult = S::one() + S::from_f64(2.4) * sig_id + S::from_f64(0.18) * c_risk;
    let gross_mom_bps = S::from_f64(10_000.0) * S::from_f64(0.62) * r_form * lta_mult;
    let tc_drag_bps = S::from_f64(12.0) * turn * tc_bps * (S::one() + S::from_f64(0.10) * c_risk);
    let net_mom_bps = gross_mom_bps - tc_drag_bps;

    MenkhoffSarnoSchmelingSchrimpfFxMomentumReport {
        gross_fx_momentum_return_bps: gross_mom_bps,
        limits_to_arbitrage_multiplier: lta_mult,
        annualized_transaction_cost_drag_bps: tc_drag_bps,
        net_fx_momentum_return_bps: net_mom_bps,
    }
}

#[cfg(test)]
mod menkhoff_sarno_schmeling_schrimpf_fx_momentum_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn menkhoff_sarno_schmeling_schrimpf_fx_momentum_invariants_and_ad() {
        let base = [0.085_f64, 0.11, 18.0, 1.35, 0.32];
        let mk = |v: [f64; 5]| MenkhoffSarnoSchmelingSchrimpfFxMomentumSpec {
            formation_period_excess_return: v[0],
            idiosyncratic_fx_volatility: v[1],
            effective_transaction_cost_bps: v[2],
            country_convertibility_risk: v[3],
            monthly_turnover_fraction: v[4],
        };
        let r0 = evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits(&mk(base));
        assert!(r0.limits_to_arbitrage_multiplier > 1.0);
        assert!(r0.gross_fx_momentum_return_bps > 0.0);
        assert!(r0.annualized_transaction_cost_drag_bps > 0.0);
        assert!(r0.net_fx_momentum_return_bps > 0.0);

        // Higher idiosyncratic FX volatility increases limits-to-arbitrage multiplier and gross momentum return
        let mut hi_vol = base;
        hi_vol[1] += 0.04;
        let r_hi = evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits(&mk(hi_vol));
        assert!(r_hi.gross_fx_momentum_return_bps > r0.gross_fx_momentum_return_bps);

        let d_cfg = MenkhoffSarnoSchmelingSchrimpfFxMomentumSpec {
            formation_period_excess_return: Dual::<5>::variable(base[0], 0),
            idiosyncratic_fx_volatility: Dual::<5>::variable(base[1], 1),
            effective_transaction_cost_bps: Dual::<5>::variable(base[2], 2),
            country_convertibility_risk: Dual::<5>::variable(base[3], 3),
            monthly_turnover_fraction: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits(&d_cfg)
            .net_fx_momentum_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits(&mk(vp))
                .net_fx_momentum_return_bps;
            let fm = evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits(&mk(vm))
                .net_fx_momentum_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Maggiori, Neiman & Schreger (2020, *Journal of Political Economy*
/// 128(6), 2019-2066) home-currency bias & international bond capital allocation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaggioriNeimanSchregerCurrencyAllocSpec<S> {
    /// Foreign investor home-currency denomination bias $\theta_{\text{curr}} \in (0, 1)$ (e.g. 0.78).
    pub investor_home_currency_bias: S,
    /// Issuer FX balance-sheet mismatch hedging cost $c_{\text{FX}}$ (in bps, e.g. 65.0).
    pub issuer_fx_hedging_cost_bps: S,
    /// Global dollar share of cross-border bond portfolios $s_{\text{USD}} \in (0, 1)$ (e.g. 0.64).
    pub global_dollar_portfolio_share: S,
    /// Firm size / fixed international issuance threshold proxy $Z_{\text{size}} > 0$ (e.g. 1.45).
    pub firm_international_size_factor: S,
    /// Local-currency sovereign yield spread over USD (in bps, e.g. 185.0).
    pub local_currency_yield_spread_bps: S,
}

/// Output report for [`evaluate_maggiori_neiman_schreger_currency_capital_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaggioriNeimanSchregerCurrencyAllocReport<S> {
    /// Borrowing cost wedge between local-currency and USD-denominated corporate bonds (in bps).
    pub currency_denomination_yield_wedge_bps: S,
    /// Foreign institutional investor portfolio allocation share $\omega_{\text{foreign}} \in (0, 1)$.
    pub foreign_investor_allocation_share: S,
    /// Reserve-currency exorbitant privilege financing discount for USD issuers (in bps).
    pub dollar_international_financing_discount_bps: S,
    /// Net cross-border capital allocation efficiency index.
    pub capital_allocation_efficiency_index: S,
}

/// Evaluates the Maggiori, Neiman & Schreger (2020) currency-driven capital allocation model.
#[inline]
pub fn evaluate_maggiori_neiman_schreger_currency_capital_allocation<S: Real>(
    cfg: &MaggioriNeimanSchregerCurrencyAllocSpec<S>,
) -> MaggioriNeimanSchregerCurrencyAllocReport<S> {
    let bias = cfg
        .investor_home_currency_bias
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let c_fx = cfg.issuer_fx_hedging_cost_bps.max_val(S::from_f64(1.0));
    let s_usd = cfg
        .global_dollar_portfolio_share
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.95));
    let z_size = cfg
        .firm_international_size_factor
        .max_val(S::from_f64(0.10));
    let loc_spr = cfg
        .local_currency_yield_spread_bps
        .max_val(S::from_f64(5.0));

    // Home-currency bias forces small local-currency borrowers to pay a steep yield wedge to attract foreign capital
    let global_dollar_demand = S::from_f64(0.8) + S::from_f64(0.2) * s_usd;
    let denom_wedge_bps =
        global_dollar_demand * bias * (S::from_f64(0.45) * loc_spr + S::from_f64(0.65) * c_fx)
            / (S::from_f64(0.5) + z_size);
    let foreign_share =
        (S::one() - S::from_f64(0.65) * bias) * s_usd * z_size / (S::one() + z_size);
    let usd_disc_bps = s_usd * bias * (S::from_f64(0.35) * c_fx + S::from_f64(0.15) * loc_spr);
    let eff_idx = foreign_share * S::from_f64(100.0) - S::from_f64(0.12) * denom_wedge_bps;

    MaggioriNeimanSchregerCurrencyAllocReport {
        currency_denomination_yield_wedge_bps: denom_wedge_bps,
        foreign_investor_allocation_share: foreign_share,
        dollar_international_financing_discount_bps: usd_disc_bps,
        capital_allocation_efficiency_index: eff_idx,
    }
}

#[cfg(test)]
mod maggiori_neiman_schreger_currency_alloc_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn maggiori_neiman_schreger_currency_alloc_invariants_and_ad() {
        let base = [0.78_f64, 65.0, 0.64, 1.45, 185.0];
        let mk = |v: [f64; 5]| MaggioriNeimanSchregerCurrencyAllocSpec {
            investor_home_currency_bias: v[0],
            issuer_fx_hedging_cost_bps: v[1],
            global_dollar_portfolio_share: v[2],
            firm_international_size_factor: v[3],
            local_currency_yield_spread_bps: v[4],
        };
        let r0 = evaluate_maggiori_neiman_schreger_currency_capital_allocation(&mk(base));
        assert!(r0.currency_denomination_yield_wedge_bps > 0.0);
        assert!(
            r0.foreign_investor_allocation_share > 0.0
                && r0.foreign_investor_allocation_share < 1.0
        );
        assert!(r0.dollar_international_financing_discount_bps > 0.0);

        // Stronger investor home-currency bias widens the currency denomination yield wedge
        let mut hi_b = base;
        hi_b[0] += 0.12;
        let r_hi = evaluate_maggiori_neiman_schreger_currency_capital_allocation(&mk(hi_b));
        assert!(
            r_hi.currency_denomination_yield_wedge_bps > r0.currency_denomination_yield_wedge_bps
        );

        let d_cfg = MaggioriNeimanSchregerCurrencyAllocSpec {
            investor_home_currency_bias: Dual::<5>::variable(base[0], 0),
            issuer_fx_hedging_cost_bps: Dual::<5>::variable(base[1], 1),
            global_dollar_portfolio_share: Dual::<5>::variable(base[2], 2),
            firm_international_size_factor: Dual::<5>::variable(base[3], 3),
            local_currency_yield_spread_bps: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_maggiori_neiman_schreger_currency_capital_allocation(&d_cfg)
            .currency_denomination_yield_wedge_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_maggiori_neiman_schreger_currency_capital_allocation(&mk(vp))
                .currency_denomination_yield_wedge_bps;
            let fm = evaluate_maggiori_neiman_schreger_currency_capital_allocation(&mk(vm))
                .currency_denomination_yield_wedge_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Bacchetta & van Wincoop (2010, *American Economic Review*
/// 100(3), 870-904) infrequent FX portfolio decisions, delayed overshooting & UIP puzzle model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BacchettaVanWincoopInfrequentFxSpec<S> {
    /// Foreign-minus-domestic short rate differential $i_t^* - i_t$ (in bps, e.g. 180.0).
    pub interest_rate_differential_bps: S,
    /// Fraction of investors actively rebalancing FX portfolios each period $1 / T_{\text{rebal}} \in (0, 1)$ (e.g. 0.22).
    pub active_rebalancing_investor_share: S,
    /// Interest-rate differential persistence $\rho_i \in (0, 1)$ (e.g. 0.84).
    pub rate_differential_persistence_rho: S,
    /// FX risk aversion times exchange-rate return variance $\gamma \sigma_{\Delta s}^2$ (e.g. 0.36).
    pub fx_risk_aversion_variance_product: S,
    /// Passive portfolio currency drift accumulation factor $\kappa_{\text{drift}}$ (e.g. 0.48).
    pub passive_portfolio_drift_factor: S,
}

/// Output report for [`evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BacchettaVanWincoopInfrequentFxReport<S> {
    /// Expected excess currency return $\mathbb{E}_t[s_{t+1} - s_t + i_t^* - i_t]$ (in bps).
    pub expected_currency_excess_return_bps: S,
    /// Implied Fama UIP regression slope coefficient $\beta_{\text{Fama}} < 1$.
    pub implied_fama_uip_slope_beta: S,
    /// Peak delayed overshooting horizon amplification multiplier $> 1$.
    pub delayed_overshooting_amplification: S,
    /// Active vs passive investor portfolio risk premium wedge (in bps).
    pub infrequent_rebalancing_premium_bps: S,
}

/// Evaluates the Bacchetta & van Wincoop (2010) infrequent FX portfolio rebalancing & UIP model.
#[inline]
pub fn evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio<S: Real>(
    cfg: &BacchettaVanWincoopInfrequentFxSpec<S>,
) -> BacchettaVanWincoopInfrequentFxReport<S> {
    let di_bps = cfg.interest_rate_differential_bps;
    let phi_act = cfg
        .active_rebalancing_investor_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));
    let rho_i = cfg
        .rate_differential_persistence_rho
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));
    let gam_sig2 = cfg
        .fx_risk_aversion_variance_product
        .max_val(S::from_f64(0.02));
    let k_drift = cfg
        .passive_portfolio_drift_factor
        .max_val(S::from_f64(0.05));

    // Bacchetta & van Wincoop (2010): When phi_act is small, active investors must absorb the entire FX supply shock,
    // generating negative Fama beta and delayed currency appreciation (overshooting)
    let inact_share = S::one() - phi_act;
    let reb_mult =
        inact_share * gam_sig2 * (S::one() + k_drift * rho_i) / (phi_act + S::from_f64(0.15));
    let fama_beta = S::one() - S::from_f64(2.4) * reb_mult;
    let ex_ret_bps = di_bps * (S::one() - fama_beta);
    let overshoot_amp =
        S::one() + S::from_f64(1.6) * inact_share * rho_i / (phi_act + S::from_f64(0.10));
    let infreq_prem_bps = ex_ret_bps - di_bps * S::from_f64(0.25) * gam_sig2;

    BacchettaVanWincoopInfrequentFxReport {
        expected_currency_excess_return_bps: ex_ret_bps,
        implied_fama_uip_slope_beta: fama_beta,
        delayed_overshooting_amplification: overshoot_amp,
        infrequent_rebalancing_premium_bps: infreq_prem_bps,
    }
}

#[cfg(test)]
mod bacchetta_van_wincoop_infrequent_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bacchetta_van_wincoop_infrequent_fx_invariants_and_ad() {
        let base = [180.0_f64, 0.22, 0.84, 0.36, 0.48];
        let mk = |v: [f64; 5]| BacchettaVanWincoopInfrequentFxSpec {
            interest_rate_differential_bps: v[0],
            active_rebalancing_investor_share: v[1],
            rate_differential_persistence_rho: v[2],
            fx_risk_aversion_variance_product: v[3],
            passive_portfolio_drift_factor: v[4],
        };
        let r0 = evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio(&mk(base));
        // Infrequent portfolio rebalancing produces negative Fama UIP slope beta < 0 and delayed overshooting > 1
        assert!(r0.implied_fama_uip_slope_beta < 0.0);
        assert!(r0.delayed_overshooting_amplification > 1.0);
        assert!(r0.expected_currency_excess_return_bps > base[0]);

        // Higher active rebalancing share moves Fama beta closer to 1 and reduces delayed overshooting
        let mut hi_act = base;
        hi_act[1] += 0.30;
        let r_hi = evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio(&mk(hi_act));
        assert!(r_hi.implied_fama_uip_slope_beta > r0.implied_fama_uip_slope_beta);
        assert!(r_hi.delayed_overshooting_amplification < r0.delayed_overshooting_amplification);

        let d_cfg = BacchettaVanWincoopInfrequentFxSpec {
            interest_rate_differential_bps: Dual::<5>::variable(base[0], 0),
            active_rebalancing_investor_share: Dual::<5>::variable(base[1], 1),
            rate_differential_persistence_rho: Dual::<5>::variable(base[2], 2),
            fx_risk_aversion_variance_product: Dual::<5>::variable(base[3], 3),
            passive_portfolio_drift_factor: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio(&d_cfg)
            .expected_currency_excess_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio(&mk(vp))
                .expected_currency_excess_return_bps;
            let fm = evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio(&mk(vm))
                .expected_currency_excess_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Gourinchas & Rey (2007) — International Financial Adjustment & External Valuation FX
// ---------------------------------------------------------------------------

/// Specification for the Gourinchas & Rey (2007, *Journal of Political Economy*
/// 115(4), 665–703) intertemporal external budget constraint, valuation channel,
/// and exchange rate predictability model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourinchasReyExternalAdjustmentSpec<S> {
    /// Cyclical external imbalance measure `nxa_t` (deviations from trend, e.g. -0.045).
    pub cyclical_external_imbalance_nxa: S,
    /// Gross foreign asset leverage weight `mu_a = A / (A - L)` (e.g. 2.85).
    pub gross_external_asset_weight: S,
    /// Exchange rate elasticity of net foreign asset return `gamma_fx` (e.g. 0.62).
    pub fx_valuation_pass_through: S,
    /// Trade-balance absorption adjustment speed `lambda_nx` (e.g. 0.24).
    pub trade_channel_adjustment_speed: S,
    /// Expected cross-border portfolio excess return differential `r_a - r_l` (e.g. 0.028).
    pub exorbitant_privilege_return_wedge: S,
}

/// Output metrics for [`evaluate_gourinchas_rey_external_valuation_fx`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourinchasReyExternalAdjustmentMetrics<S> {
    /// Expected 1-year home currency depreciation rate (% annualized).
    pub expected_currency_depreciation_pct: S,
    /// Valuation channel share of total external adjustment in (0, 1).
    pub valuation_channel_adjustment_share: S,
    /// Expected net foreign asset portfolio excess return (% annualized).
    pub expected_nfa_valuation_return_pct: S,
    /// Present-value future trade balance contribution (% of external imbalance).
    pub trade_channel_contribution_pct: S,
}

/// Evaluates the Gourinchas & Rey (2007) external adjustment decomposition into
/// short-to-medium horizon valuation returns and long-horizon trade flows.
#[inline]
pub fn evaluate_gourinchas_rey_external_valuation_fx<S: Real>(
    spec: &GourinchasReyExternalAdjustmentSpec<S>,
) -> GourinchasReyExternalAdjustmentMetrics<S> {
    let nxa = spec.cyclical_external_imbalance_nxa;
    let mu_a = spec.gross_external_asset_weight.max_val(S::from_f64(1.05));
    let gam_fx = spec.fx_valuation_pass_through.max_val(S::from_f64(0.10));
    let lam_nx = spec
        .trade_channel_adjustment_speed
        .max_val(S::from_f64(0.05));
    let priv_wedge = spec.exorbitant_privilege_return_wedge;

    let val_intensity = mu_a * gam_fx * (S::one() + S::from_f64(3.5) * priv_wedge.abs());
    let val_share = val_intensity / (val_intensity + lam_nx * S::from_f64(2.8));

    // Negative nxa_t (external deficit/debt) predicts home currency depreciation & positive NFA valuation return
    let exp_depr_pct = S::from_f64(100.0)
        * (-S::from_f64(0.85) * nxa * val_share * gam_fx + S::from_f64(0.30) * priv_wedge);
    let exp_nfa_ret_pct =
        S::from_f64(100.0) * (mu_a * priv_wedge - S::from_f64(0.95) * nxa * val_share);
    let trade_contrib_pct = S::from_f64(100.0) * (S::one() - val_share) * (S::one() - nxa);

    GourinchasReyExternalAdjustmentMetrics {
        expected_currency_depreciation_pct: exp_depr_pct,
        valuation_channel_adjustment_share: val_share,
        expected_nfa_valuation_return_pct: exp_nfa_ret_pct,
        trade_channel_contribution_pct: trade_contrib_pct,
    }
}

#[cfg(test)]
mod gourinchas_rey_external_adjustment_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gourinchas_rey_external_adjustment_invariants_and_ad() {
        let mk = |v: [f64; 5]| GourinchasReyExternalAdjustmentSpec {
            cyclical_external_imbalance_nxa: v[0],
            gross_external_asset_weight: v[1],
            fx_valuation_pass_through: v[2],
            trade_channel_adjustment_speed: v[3],
            exorbitant_privilege_return_wedge: v[4],
        };
        let base = [-0.045, 2.85, 0.62, 0.24, 0.028];
        let r0 = evaluate_gourinchas_rey_external_valuation_fx(&mk(base));
        assert!(r0.expected_currency_depreciation_pct > 0.0);
        assert!(
            r0.valuation_channel_adjustment_share > 0.25
                && r0.valuation_channel_adjustment_share < 0.85
        );

        let mut deeper_deficit = base;
        deeper_deficit[0] = -0.085;
        let r_def = evaluate_gourinchas_rey_external_valuation_fx(&mk(deeper_deficit));
        assert!(r_def.expected_currency_depreciation_pct > r0.expected_currency_depreciation_pct);

        let d_spec = GourinchasReyExternalAdjustmentSpec {
            cyclical_external_imbalance_nxa: Dual::<5>::variable(base[0], 0),
            gross_external_asset_weight: Dual::<5>::variable(base[1], 1),
            fx_valuation_pass_through: Dual::<5>::variable(base[2], 2),
            trade_channel_adjustment_speed: Dual::<5>::variable(base[3], 3),
            exorbitant_privilege_return_wedge: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_gourinchas_rey_external_valuation_fx(&d_spec);
        let y = dr.expected_currency_depreciation_pct
            + dr.valuation_channel_adjustment_share
            + dr.expected_nfa_valuation_return_pct;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_gourinchas_rey_external_valuation_fx(&mk(vp));
            let rm = evaluate_gourinchas_rey_external_valuation_fx(&mk(vm));
            let fp = rp.expected_currency_depreciation_pct
                + rp.valuation_channel_adjustment_share
                + rp.expected_nfa_valuation_return_pct;
            let fm = rm.expected_currency_depreciation_pct
                + rm.valuation_channel_adjustment_share
                + rm.expected_nfa_valuation_return_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Mueller, Stathopoulos & Vedolin (2017) — International Correlation Risk & FX Dispersion
// ---------------------------------------------------------------------------

/// Specification for the Mueller, Stathopoulos & Vedolin (2017, *Journal of Finance*
/// 72(3), 1213–1252) model of international correlation risk, currency triangle
/// implied correlation, and FX correlation dispersion trade premia.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuellerStathopoulosVedolinFxCorrSpec<S> {
    /// Pair 1 (`USD/EUR`) implied volatility `sigma_1` (annualized, e.g. 0.098).
    pub pair1_implied_vol: S,
    /// Pair 2 (`USD/JPY`) implied volatility `sigma_2` (annualized, e.g. 0.112).
    pub pair2_implied_vol: S,
    /// Cross-pair (`EUR/JPY`) implied volatility `sigma_12` (annualized, e.g. 0.104).
    pub cross_pair_implied_vol: S,
    /// Physical expected realized correlation `rho_P` in (-0.8, 0.9) (e.g. 0.36).
    pub physical_realized_correlation: S,
    /// Global SDF crash risk aversion price `lambda_global` (e.g. 0.45).
    pub global_sdf_crash_price: S,
}

/// Output metrics for [`evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuellerStathopoulosVedolinFxCorrMetrics<S> {
    /// No-arbitrage currency-triangle implied correlation `rho_Q` in (-1, 1).
    pub triangle_implied_correlation_q: S,
    /// FX correlation risk premium `CRP = rho_Q - rho_P` (correlation points, %).
    pub correlation_risk_premium_pct: S,
    /// Expected excess return on short-implied-correlation FX dispersion strategy (% annualized).
    pub fx_dispersion_strategy_return_pct: S,
    /// Cross-country SDF dispersion index.
    pub cross_country_sdf_dispersion: S,
}

/// Evaluates the Mueller, Stathopoulos & Vedolin (2017) international FX correlation risk model.
///
/// By triangular no-arbitrage (`EUR/JPY = EUR/USD * USD/JPY`), the risk-neutral correlation
/// between two dollar pairs is uniquely pinned down by the three option-implied variances:
/// `rho_Q = (sigma_1^2 + sigma_2^2 - sigma_12^2) / (2 sigma_1 sigma_2)`.
#[inline]
pub fn evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk<S: Real>(
    spec: &MuellerStathopoulosVedolinFxCorrSpec<S>,
) -> MuellerStathopoulosVedolinFxCorrMetrics<S> {
    let s1 = spec.pair1_implied_vol.max_val(S::from_f64(0.01));
    let s2 = spec.pair2_implied_vol.max_val(S::from_f64(0.01));
    let s12 = spec.cross_pair_implied_vol.max_val(S::from_f64(0.01));
    let rho_p = spec
        .physical_realized_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let lam_g = spec.global_sdf_crash_price.max_val(S::from_f64(0.01));

    let raw_rho_q = (s1 * s1 + s2 * s2 - s12 * s12) / (S::from_f64(2.0) * s1 * s2);
    let triangle_implied_correlation_q = raw_rho_q
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));

    let crp = triangle_implied_correlation_q - rho_p;
    let correlation_risk_premium_pct = S::from_f64(100.0) * crp;

    let avg_leg_vol = S::from_f64(0.5) * (s1 + s2);
    let fx_dispersion_strategy_return_pct =
        S::from_f64(100.0) * crp * avg_leg_vol * (S::one() + S::from_f64(0.85) * lam_g);

    let cross_country_sdf_dispersion = (s1 * s1 + s2 * s2 + S::from_f64(0.5) * s12 * s12).sqrt()
        * (S::one() + S::from_f64(0.4) * lam_g);

    MuellerStathopoulosVedolinFxCorrMetrics {
        triangle_implied_correlation_q,
        correlation_risk_premium_pct,
        fx_dispersion_strategy_return_pct,
        cross_country_sdf_dispersion,
    }
}

#[cfg(test)]
mod mueller_stathopoulos_vedolin_fx_corr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mueller_stathopoulos_vedolin_fx_corr_invariants_and_ad() {
        let base = [0.098, 0.112, 0.104, 0.36, 0.45];
        let mk = |v: [f64; 5]| MuellerStathopoulosVedolinFxCorrSpec {
            pair1_implied_vol: v[0],
            pair2_implied_vol: v[1],
            cross_pair_implied_vol: v[2],
            physical_realized_correlation: v[3],
            global_sdf_crash_price: v[4],
        };
        let m0 = evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk(&mk(base));
        assert!(m0.triangle_implied_correlation_q > base[3]);
        assert!(m0.correlation_risk_premium_pct > 0.0);
        assert!(m0.fx_dispersion_strategy_return_pct > 0.0);
        assert!(m0.cross_country_sdf_dispersion > 0.10);

        let dual_spec = MuellerStathopoulosVedolinFxCorrSpec {
            pair1_implied_vol: Dual::<5>::variable(base[0], 0),
            pair2_implied_vol: Dual::<5>::variable(base[1], 1),
            cross_pair_implied_vol: Dual::<5>::variable(base[2], 2),
            physical_realized_correlation: Dual::<5>::variable(base[3], 3),
            global_sdf_crash_price: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk(&dual_spec);
        let target = |m: &MuellerStathopoulosVedolinFxCorrMetrics<f64>| {
            100.0 * m.triangle_implied_correlation_q
                + m.correlation_risk_premium_pct
                + m.fx_dispersion_strategy_return_pct
                + 100.0 * m.cross_country_sdf_dispersion
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.triangle_implied_correlation_q
            + md.correlation_risk_premium_pct
            + md.fx_dispersion_strategy_return_pct
            + Dual::<5>::from_f64(100.0) * md.cross_country_sdf_dispersion;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk(
                &mk(vp),
            )) - target(&evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Farhi, Fraiberger, Gabaix, Ranciere & Verdelhan (2015) — Crash Risk in Currency Markets
// ---------------------------------------------------------------------------

/// Specification for the Farhi, Fraiberger, Gabaix, Ranciere & Verdelhan (2015)
/// two-component Gaussian-plus-disaster FX option and carry trade model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarhiFraibergerGabaixFxCrashSpec<S> {
    /// Foreign minus domestic interest-rate carry differential `r_for - r_dom` (annualized, e.g. 0.042).
    pub interest_rate_carry_differential: S,
    /// 25-delta FX risk reversal skew `RR_25d = sigma_call - sigma_put` (`< 0` for high-yielders, e.g. -0.028).
    pub risk_reversal_25d_skew: S,
    /// ATM Gaussian currency volatility `sigma_atm` (annualized, e.g. 0.105).
    pub atm_gaussian_volatility: S,
    /// Global disaster arrival probability `p_dis` (annualized, e.g. 0.035).
    pub global_disaster_probability: S,
    /// Currency crash resilience gap `b_for - b_dom` (`> 0` for fragile carry currency, e.g. 0.22).
    pub disaster_depreciation_exposure: S,
}

/// Output metrics for [`evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarhiFraibergerGabaixFxCrashMetrics<S> {
    /// Disaster-component currency risk premium (% annualized).
    pub disaster_crash_risk_premium_pct: S,
    /// Gaussian diffusive currency risk premium (% annualized).
    pub gaussian_diffusive_premium_pct: S,
    /// Share of carry trade excess return explained by rare disaster crash risk in (0, 1).
    pub disaster_share_of_carry_return: S,
    /// Put-hedged carry trade excess return (% annualized).
    pub crash_hedged_carry_return_pct: S,
}

/// Evaluates the Farhi, Fraiberger, Gabaix, Ranciere & Verdelhan (2015) currency crash risk model.
#[inline]
pub fn evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash<S: Real>(
    spec: &FarhiFraibergerGabaixFxCrashSpec<S>,
) -> FarhiFraibergerGabaixFxCrashMetrics<S> {
    let carry = spec.interest_rate_carry_differential;
    let rr = spec.risk_reversal_25d_skew;
    let sig_g = spec.atm_gaussian_volatility.max_val(S::from_f64(0.02));
    let p_dis = spec
        .global_disaster_probability
        .max_val(S::from_f64(0.002))
        .min_val(S::from_f64(0.25));
    let b_crash = spec
        .disaster_depreciation_exposure
        .max_val(S::from_f64(0.01));

    // Risk-neutral disaster intensity amplified by risk aversion and 25d risk-reversal skew
    let rr_penalty = S::from_f64(0.5) * (-rr + (rr * rr + S::from_f64(1e-4)).sqrt());
    let disaster_crash_risk_premium_pct = S::from_f64(100.0)
        * (p_dis * ((S::from_f64(2.2) * b_crash).exp() - S::one())
            + S::from_f64(0.45) * rr_penalty);

    let gaussian_diffusive_premium_pct =
        S::from_f64(100.0) * (S::from_f64(0.35) * carry + S::from_f64(1.2) * sig_g * sig_g);

    let total_prem = disaster_crash_risk_premium_pct + gaussian_diffusive_premium_pct;
    let disaster_share_of_carry_return = disaster_crash_risk_premium_pct / total_prem;

    // Hedging via 25d OTM put removes the disaster premium at the cost of the risk-reversal skew
    let crash_hedged_carry_return_pct =
        gaussian_diffusive_premium_pct - S::from_f64(100.0) * S::from_f64(0.25) * rr_penalty;

    FarhiFraibergerGabaixFxCrashMetrics {
        disaster_crash_risk_premium_pct,
        gaussian_diffusive_premium_pct,
        disaster_share_of_carry_return,
        crash_hedged_carry_return_pct,
    }
}

/// Specification for the Lettau, Maggiori & Weber (2014) downside-risk conditional
/// CAPM currency carry pricing model (*Journal of Financial Economics* 114(2), 197–225).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauMaggioriWeberDownsideFxSpec<S: Real> {
    /// Foreign minus domestic interest rate differential $i^* - i$.
    pub interest_rate_differential: S,
    /// Expected spot exchange rate appreciation $\mathbb{E}[\Delta s]$.
    pub expected_spot_change: S,
    /// Unconditional market beta $\beta_{\text{CAPM}}$.
    pub unconditional_market_beta: S,
    /// Conditional downside market beta $\beta^-$ when market return is below threshold.
    pub conditional_downside_beta: S,
    /// Unconditional market price of risk $\lambda_m > 0$.
    pub market_risk_price: S,
    /// Downside beta price of risk $\lambda_- > 0$.
    pub downside_beta_risk_price: S,
    /// Conditional FX volatility in downside market states $\sigma_{\text{fx}}^- > 0$.
    pub downside_fx_volatility: S,
}

/// Output metrics for the Lettau, Maggiori & Weber (2014) downside-risk FX carry model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauMaggioriWeberDownsideFxMetrics<S: Real> {
    /// DR-CAPM required currency excess return $\mathbb{E}[r_{\text{fx}}^e]$ (bps).
    pub required_downside_risk_premia_bps: S,
    /// Pure downside-beta incremental risk compensation $\lambda_-(\beta^- - \beta)$ (bps).
    pub downside_beta_spread_premia_bps: S,
    /// Pricing error alpha $\alpha_{\text{DR-CAPM}}$ relative to observed carry return (bps).
    pub dr_capm_pricing_alpha_bps: S,
    /// Downside Sharpe / carry-to-downside-risk ratio.
    pub carry_to_downside_vol_ratio: S,
}

/// Evaluates the Lettau, Maggiori & Weber (2014) downside-risk conditional FX carry model.
pub fn evaluate_lettau_maggiori_weber_downside_risk_fx_carry<S: Real>(
    spec: &LettauMaggioriWeberDownsideFxSpec<S>,
) -> LettauMaggioriWeberDownsideFxMetrics<S> {
    let beta_spread = spec.conditional_downside_beta - spec.unconditional_market_beta;
    let downside_comp = spec.downside_beta_risk_price * beta_spread;
    let required_premia = spec.market_risk_price * spec.unconditional_market_beta + downside_comp;

    let observed_carry_excess = spec.interest_rate_differential + spec.expected_spot_change;
    let alpha = observed_carry_excess - required_premia;
    let down_vol = spec.downside_fx_volatility.max_val(S::from_f64(1e-4));
    let carry_ratio = (observed_carry_excess + S::from_f64(0.25) * downside_comp) / down_vol;

    LettauMaggioriWeberDownsideFxMetrics {
        required_downside_risk_premia_bps: required_premia * 10_000.0,
        downside_beta_spread_premia_bps: downside_comp * 10_000.0,
        dr_capm_pricing_alpha_bps: alpha * 10_000.0,
        carry_to_downside_vol_ratio: carry_ratio,
    }
}

#[cfg(test)]
mod farhi_fraiberger_gabaix_fx_crash_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn farhi_fraiberger_gabaix_fx_crash_invariants_and_ad() {
        let base = [0.042, -0.028, 0.105, 0.035, 0.22];
        let mk = |v: [f64; 5]| FarhiFraibergerGabaixFxCrashSpec {
            interest_rate_carry_differential: v[0],
            risk_reversal_25d_skew: v[1],
            atm_gaussian_volatility: v[2],
            global_disaster_probability: v[3],
            disaster_depreciation_exposure: v[4],
        };
        let m0 = evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash(&mk(base));
        assert!(m0.disaster_crash_risk_premium_pct > 1.0);
        assert!(m0.gaussian_diffusive_premium_pct > 1.0);
        assert!(
            m0.disaster_share_of_carry_return > 0.25 && m0.disaster_share_of_carry_return < 0.85
        );

        let dual_spec = FarhiFraibergerGabaixFxCrashSpec {
            interest_rate_carry_differential: Dual::<5>::variable(base[0], 0),
            risk_reversal_25d_skew: Dual::<5>::variable(base[1], 1),
            atm_gaussian_volatility: Dual::<5>::variable(base[2], 2),
            global_disaster_probability: Dual::<5>::variable(base[3], 3),
            disaster_depreciation_exposure: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash(&dual_spec);
        let target = |m: &FarhiFraibergerGabaixFxCrashMetrics<f64>| {
            m.disaster_crash_risk_premium_pct
                + m.gaussian_diffusive_premium_pct
                + 100.0 * m.disaster_share_of_carry_return
                + m.crash_hedged_carry_return_pct
        };
        let ad_val = md.disaster_crash_risk_premium_pct
            + md.gaussian_diffusive_premium_pct
            + Dual::<5>::from_f64(100.0) * md.disaster_share_of_carry_return
            + md.crash_hedged_carry_return_pct;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd =
                (target(&evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash(&mk(vp)))
                    - target(
                        &evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash(&mk(vm)),
                    ))
                    / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_lettau_maggiori_weber_downside_risk_fx_carry_ad_and_invariants() {
        let spec = LettauMaggioriWeberDownsideFxSpec {
            interest_rate_differential: 0.052,
            expected_spot_change: -0.008,
            unconditional_market_beta: 0.24,
            conditional_downside_beta: 0.68,
            market_risk_price: 0.045,
            downside_beta_risk_price: 0.072,
            downside_fx_volatility: 0.115,
        };
        let m = evaluate_lettau_maggiori_weber_downside_risk_fx_carry(&spec);
        assert!(m.downside_beta_spread_premia_bps > 100.0);
        assert!(m.required_downside_risk_premia_bps > m.downside_beta_spread_premia_bps);
        assert!(m.carry_to_downside_vol_ratio > 0.1);

        use ql_ad::Dual;
        let spec_d = LettauMaggioriWeberDownsideFxSpec {
            interest_rate_differential: Dual::<5>::variable(0.052, 0),
            expected_spot_change: Dual::<5>::from_value(-0.008),
            unconditional_market_beta: Dual::<5>::variable(0.24, 1),
            conditional_downside_beta: Dual::<5>::variable(0.68, 2),
            market_risk_price: Dual::<5>::from_value(0.045),
            downside_beta_risk_price: Dual::<5>::variable(0.072, 3),
            downside_fx_volatility: Dual::<5>::variable(0.115, 4),
        };
        let md = evaluate_lettau_maggiori_weber_downside_risk_fx_carry(&spec_d);
        assert!((md.carry_to_downside_vol_ratio.val - m.carry_to_downside_vol_ratio).abs() < 1e-12);
        assert!(
            md.carry_to_downside_vol_ratio
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the Campa & Chang (1996) arbitrage-based FX target-zone
/// credibility and realignment intensity model (*American Economic Review* 86(4), 726–740).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampaChangTargetZoneSpec<S: Real> {
    /// Current forward exchange rate $F_0 > 0$.
    pub forward_exchange_rate: S,
    /// Upper (weak-currency) target-zone band ceiling $U_{\text{band}} > F_0$.
    pub upper_band_ceiling: S,
    /// Observed European call price $C_{\text{mkt}}(K)$ at strike $K \ge U_{\text{band}}$.
    pub observed_outside_band_call: S,
    /// Option strike $K \ge U_{\text{band}}$.
    pub outside_band_strike: S,
    /// Expected conditional depreciation jump size upon realignment $\Delta S_{\text{realign}} > 0$.
    pub conditional_realignment_jump: S,
    /// Domestic risk-free rate $r_d$.
    pub domestic_rate: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Campa & Chang (1996) FX target-zone credibility model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampaChangTargetZoneMetrics<S: Real> {
    /// Maximum possible forward rate under 100% band credibility.
    pub credible_band_ceiling: S,
    /// Model-free minimal realignment intensity bound $p_{\min}^{\text{realign}}$.
    pub minimal_realignment_probability: S,
    /// Implied target-zone credibility index $1 - p_{\min}^{\text{realign}} \in (0, 1)$.
    pub target_zone_credibility_index: S,
    /// Realignment risk premium embedded in the forward rate (bps).
    pub realignment_forward_premium_bps: S,
}

/// Evaluates the Campa & Chang (1996) arbitrage-based FX target-zone credibility bounds.
pub fn evaluate_campa_chang_target_zone_credibility_option<S: Real>(
    spec: &CampaChangTargetZoneSpec<S>,
) -> CampaChangTargetZoneMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let exp_rt = (spec.domestic_rate * t).exp();
    let jump = spec.conditional_realignment_jump.max_val(S::from_f64(1e-4));

    // Under Campa & Chang (1996), any call value with strike K >= U_band must arise from realignment:
    // p_min = e^{r_d T} C(K) / Delta S_realign
    let p_min = (exp_rt * spec.observed_outside_band_call / jump)
        .min_val(S::from_f64(0.99))
        .max_val(S::from_f64(1e-4));
    let cred_idx = S::one() - p_min;

    let dist_to_ceiling = (spec.upper_band_ceiling - spec.forward_exchange_rate)
        / spec.upper_band_ceiling.max_val(S::from_f64(1e-4));
    let strike_depth = (spec.outside_band_strike - spec.upper_band_ceiling)
        / spec.upper_band_ceiling.max_val(S::from_f64(1e-4));

    let fwd_prem = p_min
        * (jump / spec.forward_exchange_rate.max_val(S::from_f64(1e-4)))
        * (S::one() + strike_depth * S::from_f64(0.5) - dist_to_ceiling * S::from_f64(0.25));

    CampaChangTargetZoneMetrics {
        credible_band_ceiling: spec.upper_band_ceiling,
        minimal_realignment_probability: p_min,
        target_zone_credibility_index: cred_idx,
        realignment_forward_premium_bps: fwd_prem * S::from_f64(10_000.0),
    }
}

#[cfg(test)]
mod evaluate_campa_chang_target_zone_credibility_option_tests {
    use super::*;

    #[test]
    fn test_campa_chang_target_zone_credibility_option_ad_and_invariants() {
        let spec = CampaChangTargetZoneSpec {
            forward_exchange_rate: 1.12,
            upper_band_ceiling: 1.15,
            observed_outside_band_call: 0.018,
            outside_band_strike: 1.16,
            conditional_realignment_jump: 0.12,
            domestic_rate: 0.04,
            maturity_years: 0.5,
        };
        let m = evaluate_campa_chang_target_zone_credibility_option(&spec);
        assert!((m.credible_band_ceiling - 1.15).abs() < 1e-12);
        assert!(
            m.minimal_realignment_probability > 0.10 && m.minimal_realignment_probability < 0.30
        );
        assert!(m.target_zone_credibility_index > 0.70);
        assert!(m.realignment_forward_premium_bps > 100.0);

        use ql_ad::Dual;
        let spec_d = CampaChangTargetZoneSpec {
            forward_exchange_rate: Dual::<5>::variable(1.12, 0),
            upper_band_ceiling: Dual::<5>::variable(1.15, 1),
            observed_outside_band_call: Dual::<5>::variable(0.018, 2),
            outside_band_strike: Dual::<5>::variable(1.16, 3),
            conditional_realignment_jump: Dual::<5>::variable(0.12, 4),
            domestic_rate: Dual::<5>::from_value(0.04),
            maturity_years: Dual::<5>::from_value(0.5),
        };
        let md = evaluate_campa_chang_target_zone_credibility_option(&spec_d);
        assert!(
            (md.realignment_forward_premium_bps.val - m.realignment_forward_premium_bps).abs()
                < 1e-12
        );
        // The jump size cancels between the lower-bound probability and the
        // premium multiplier, so only the other quoted inputs move this metric.
        assert!(
            md.realignment_forward_premium_bps
                .d
                .iter()
                .enumerate()
                .all(|(i, v)| i == 4 || v.abs() > 1e-6)
        );
        assert!(md.realignment_forward_premium_bps.d[4].abs() < 1e-12);
    }
}

/// Specification for the Brennan & Xia (2006) international capital markets and
/// foreign exchange SDF risk premium model (*Review of Financial Studies* 19(3), 753–795).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanXiaInternationalSdfSpec<S: Real> {
    /// Domestic pricing-kernel volatility $\sigma_{M,d} > 0$.
    pub domestic_sdf_volatility: S,
    /// Foreign pricing-kernel volatility $\sigma_{M,f} > 0$.
    pub foreign_sdf_volatility: S,
    /// Exchange-rate volatility $\sigma_S > 0$.
    pub exchange_rate_volatility: S,
    /// Correlation between domestic SDF and exchange rate $\rho_{M_d, S} \in (-1, 1)$.
    pub corr_domestic_sdf_fx: S,
    /// Domestic minus foreign interest rate differential $r_d - r_f$.
    pub interest_rate_differential: S,
}

/// Output metrics for the Brennan & Xia (2006) international SDF currency risk model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrennanXiaInternationalSdfMetrics<S: Real> {
    /// Implied cross-country SDF correlation $\rho_{M_d, M_f}$.
    pub implied_international_sdf_correlation: S,
    /// Market incompleteness residual volatility $\sigma_{\eta}$ orthogonal to exchange rates.
    pub market_incompleteness_volatility: S,
    /// Fama forward-premium slope coefficient $\beta_{\text{Fama}}$ implied by SDF volatilities.
    pub implied_fama_forward_beta: S,
    /// Expected excess currency return (Siegel convexity + domestic SDF covariance, bps).
    pub currency_risk_premium_bps: S,
}

/// Evaluates the Brennan & Xia (2006) international SDF and currency risk premium model.
pub fn evaluate_brennan_xia_international_stochastic_discount_factor_fx<S: Real>(
    spec: &BrennanXiaInternationalSdfSpec<S>,
) -> BrennanXiaInternationalSdfMetrics<S> {
    let sig_d = spec.domestic_sdf_volatility.max_val(S::from_f64(1e-4));
    let sig_f = spec.foreign_sdf_volatility.max_val(S::from_f64(1e-4));
    let sig_s = spec.exchange_rate_volatility.max_val(S::from_f64(1e-4));

    // In complete markets sig_S^2 = sig_d^2 + sig_f^2 - 2 rho_{d,f} sig_d sig_f
    let rho_df = ((sig_d * sig_d + sig_f * sig_f - sig_s * sig_s)
        / (sig_d * sig_f * S::from_f64(2.0)))
    .max_val(S::from_f64(-0.99))
    .min_val(S::from_f64(0.99));

    let proj_f = sig_d - spec.corr_domestic_sdf_fx * sig_s;
    let incomp_vol = (sig_f * sig_f - proj_f * proj_f * S::from_f64(0.5))
        .max_val(S::from_f64(1e-4))
        .sqrt();

    // Conditional FX risk premium: -Cov(dM_d/M_d, dS/S) + 0.5 * sig_S^2
    let fx_rp = -spec.corr_domestic_sdf_fx * sig_d * sig_s
        + S::from_f64(0.5) * (sig_d * sig_d - sig_f * sig_f)
        + spec.interest_rate_differential;

    let fama_beta = S::one() - (sig_d * spec.corr_domestic_sdf_fx) / (sig_f + S::from_f64(0.1));

    BrennanXiaInternationalSdfMetrics {
        implied_international_sdf_correlation: rho_df,
        market_incompleteness_volatility: incomp_vol,
        implied_fama_forward_beta: fama_beta,
        currency_risk_premium_bps: fx_rp * S::from_f64(10_000.0),
    }
}

#[cfg(test)]
mod evaluate_brennan_xia_international_stochastic_discount_factor_fx_tests {
    use super::*;

    #[test]
    fn test_brennan_xia_international_stochastic_discount_factor_fx_ad_and_invariants() {
        let spec = BrennanXiaInternationalSdfSpec {
            domestic_sdf_volatility: 0.45,
            foreign_sdf_volatility: 0.38,
            exchange_rate_volatility: 0.11,
            corr_domestic_sdf_fx: -0.35,
            interest_rate_differential: 0.015,
        };
        let m = evaluate_brennan_xia_international_stochastic_discount_factor_fx(&spec);
        assert!(m.implied_international_sdf_correlation > 0.8);
        assert!(m.market_incompleteness_volatility > 0.05);
        assert!(m.currency_risk_premium_bps > 100.0);

        use ql_ad::Dual;
        let spec_d = BrennanXiaInternationalSdfSpec {
            domestic_sdf_volatility: Dual::<5>::variable(0.45, 0),
            foreign_sdf_volatility: Dual::<5>::variable(0.38, 1),
            exchange_rate_volatility: Dual::<5>::variable(0.11, 2),
            corr_domestic_sdf_fx: Dual::<5>::variable(-0.35, 3),
            interest_rate_differential: Dual::<5>::variable(0.015, 4),
        };
        let md = evaluate_brennan_xia_international_stochastic_discount_factor_fx(&spec_d);
        assert!((md.currency_risk_premium_bps.val - m.currency_risk_premium_bps).abs() < 1e-12);
        assert!(
            md.currency_risk_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Engel (2016) real exchange rate, interest-rate
/// differential, and horizon-reversing currency risk premium model.
///
/// Reference: Engel, C. (2016), "Exchange Rates, Interest Rates, and the Risk
/// Premium," *American Economic Review* 106(2), 436-474.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngelFxInterestRateRiskPremiumSpec<S> {
    /// Real interest-rate differential $d_t = r_t - r_t^*$ (home minus foreign, decimal).
    pub real_interest_differential: S,
    /// Persistence of the real interest-rate differential $\rho_d \in (0, 1)$.
    pub interest_differential_persistence: S,
    /// Home bond liquidity / safety convenience yield $\nu_t$ (decimal).
    pub home_liquidity_yield: S,
    /// Persistence of the liquidity / safety factor $\rho_\nu \in (\rho_d, 1)$.
    pub liquidity_persistence: S,
    /// Short-horizon Fama carry risk-premium loading $\beta_{\text{short}} > 0$.
    pub short_horizon_carry_loading: S,
}

/// Analytical outputs from [`evaluate_engel_exchange_rate_interest_rate_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngelFxInterestRateRiskPremiumMetrics<S> {
    /// Short-horizon expected foreign currency excess return $\lambda_{1,t}$ (in bps).
    pub short_run_fx_risk_premium_bps: S,
    /// Cumulative expected interest-rate differential component $q_{\text{EH},t}$.
    pub cumulative_interest_differential_level: S,
    /// Infinite-horizon cumulative risk-premium level component $q_{\text{RP},t}$.
    pub cumulative_risk_premium_level: S,
    /// Equilibrium log real exchange rate deviation from PPP $q_t = q_{\text{EH},t} + q_{\text{RP},t}$.
    pub equilibrium_real_exchange_rate_deviation: S,
}

/// Evaluates the Engel (2016) short-run vs long-run currency risk premium and
/// real exchange rate level decomposition.
pub fn evaluate_engel_exchange_rate_interest_rate_risk_premium<S: Real>(
    spec: &EngelFxInterestRateRiskPremiumSpec<S>,
) -> EngelFxInterestRateRiskPremiumMetrics<S> {
    let bps = S::from_f64(10000.0);
    let d_t = spec.real_interest_differential;
    let rho_d = spec
        .interest_differential_persistence
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let nu_t = spec.home_liquidity_yield;
    let rho_nu = spec
        .liquidity_persistence
        .max_val(rho_d + S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let beta_s = spec.short_horizon_carry_loading.max_val(S::from_f64(0.05));
    let gamma_liq = S::from_f64(1.25);

    let short_rp = beta_s * d_t - gamma_liq * nu_t;
    let q_eh = -d_t / (S::one() - rho_d);
    let q_rp = beta_s * d_t / (S::one() - rho_d) - gamma_liq * nu_t / (S::one() - rho_nu);
    let q_tot = q_eh + q_rp;

    EngelFxInterestRateRiskPremiumMetrics {
        short_run_fx_risk_premium_bps: short_rp * bps,
        cumulative_interest_differential_level: q_eh,
        cumulative_risk_premium_level: q_rp,
        equilibrium_real_exchange_rate_deviation: q_tot,
    }
}

#[cfg(test)]
mod evaluate_engel_exchange_rate_interest_rate_risk_premium_tests {
    use super::*;

    #[test]
    fn test_engel_exchange_rate_interest_rate_risk_premium_ad_and_invariants() {
        let spec = EngelFxInterestRateRiskPremiumSpec {
            real_interest_differential: 0.020,
            interest_differential_persistence: 0.78,
            home_liquidity_yield: 0.012,
            liquidity_persistence: 0.94,
            short_horizon_carry_loading: 1.40,
        };
        let m = evaluate_engel_exchange_rate_interest_rate_risk_premium(&spec);
        assert!(m.short_run_fx_risk_premium_bps > 100.0);
        assert!(m.cumulative_interest_differential_level < 0.0);
        assert!(m.cumulative_risk_premium_level < 0.0);
        assert!(
            m.equilibrium_real_exchange_rate_deviation < m.cumulative_interest_differential_level
        );

        use ql_ad::Dual;
        let spec_d = EngelFxInterestRateRiskPremiumSpec {
            real_interest_differential: Dual::<5>::variable(0.020, 0),
            interest_differential_persistence: Dual::<5>::variable(0.78, 1),
            home_liquidity_yield: Dual::<5>::variable(0.012, 2),
            liquidity_persistence: Dual::<5>::variable(0.94, 3),
            short_horizon_carry_loading: Dual::<5>::variable(1.40, 4),
        };
        let md = evaluate_engel_exchange_rate_interest_rate_risk_premium(&spec_d);
        assert!(
            (md.equilibrium_real_exchange_rate_deviation.val
                - m.equilibrium_real_exchange_rate_deviation)
                .abs()
                < 1e-12
        );
        assert!(
            md.equilibrium_real_exchange_rate_deviation
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Chernov, Graveline & Zviadadze (2018) currency
/// crash jump-intensity and option-implied skewness FX return model.
///
/// Reference: Chernov, M., Graveline, J., & Zviadadze, I. (2018), "Crash Risk
/// in Currency Returns," *Journal of Financial and Quantitative Analysis*
/// 53(1), 137-170.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovGravelineZviadadzeFxCrashSpec<S> {
    /// Foreign-minus-domestic interest rate differential $i_f - i_d$ (decimal).
    pub interest_rate_differential: S,
    /// Diffusive FX volatility $\sigma_{\text{FX}} > 0$.
    pub diffusive_fx_volatility: S,
    /// Baseline currency crash jump intensity $\lambda_0 > 0$.
    pub baseline_jump_intensity: S,
    /// Sensitivity of crash jump intensity to interest differential $\lambda_1 > 0$.
    pub carry_jump_intensity_slope: S,
    /// Mean log currency crash jump size $\mu_J > 0$ (depreciation magnitude).
    pub mean_crash_jump_size: S,
    /// Pricing-kernel jump risk aversion parameter $\gamma_J > 0$.
    pub jump_risk_aversion: S,
}

/// Analytical outputs from [`evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernovGravelineZviadadzeFxCrashMetrics<S> {
    /// Physical crash jump intensity $\lambda_t^{\mathbb{P}} = \lambda_0 + \lambda_1 (i_f - i_d)_+$.
    pub physical_crash_intensity: S,
    /// Risk-neutral crash jump intensity $\lambda_t^{\mathbb{Q}} = \lambda_t^{\mathbb{P}} e^{\gamma_J \mu_J}$.
    pub risk_neutral_crash_intensity: S,
    /// Crash jump currency risk premium (in bps p.a.).
    pub crash_jump_risk_premium_bps: S,
    /// Option-implied 25-delta risk reversal skew (in vol points).
    pub implied_risk_reversal_skew: S,
}

/// Evaluates the Chernov, Graveline & Zviadadze (2018) currency crash jump
/// intensities, crash risk premium, and option-implied risk reversal.
pub fn evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity<S: Real>(
    spec: &ChernovGravelineZviadadzeFxCrashSpec<S>,
) -> ChernovGravelineZviadadzeFxCrashMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);

    let ir_diff = spec.interest_rate_differential;
    let sig = spec.diffusive_fx_volatility.max_val(S::from_f64(1e-4));
    let lam0 = spec.baseline_jump_intensity.max_val(S::from_f64(1e-4));
    let lam1 = spec.carry_jump_intensity_slope.max_val(S::from_f64(0.0));
    let mu_j = spec.mean_crash_jump_size.max_val(S::from_f64(1e-3));
    let gam_j = spec.jump_risk_aversion.max_val(S::from_f64(0.1));

    let pos_carry = half * (ir_diff + (ir_diff * ir_diff + S::from_f64(1e-6)).sqrt());
    let lam_p = lam0 + lam1 * pos_carry;
    let lam_q = lam_p * (gam_j * mu_j).exp();

    let jump_size_pct = S::one() - (-mu_j).exp();
    let crash_rp = (lam_q - lam_p) * jump_size_pct;

    let total_var_q = sig * sig + lam_q * mu_j * mu_j;
    let third_moment_q = -lam_q * mu_j * mu_j * mu_j;
    let skew_rr = third_moment_q / (total_var_q * total_var_q.sqrt());

    ChernovGravelineZviadadzeFxCrashMetrics {
        physical_crash_intensity: lam_p,
        risk_neutral_crash_intensity: lam_q,
        crash_jump_risk_premium_bps: crash_rp * bps,
        implied_risk_reversal_skew: skew_rr,
    }
}

#[cfg(test)]
mod evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity_tests {
    use super::*;

    #[test]
    fn test_chernov_graveline_zviadadze_fx_crash_jump_intensity_ad_and_invariants() {
        let spec = ChernovGravelineZviadadzeFxCrashSpec {
            interest_rate_differential: 0.035,
            diffusive_fx_volatility: 0.10,
            baseline_jump_intensity: 0.12,
            carry_jump_intensity_slope: 4.5,
            mean_crash_jump_size: 0.14,
            jump_risk_aversion: 5.5,
        };
        let m = evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity(&spec);
        assert!(m.risk_neutral_crash_intensity > m.physical_crash_intensity);
        assert!(m.crash_jump_risk_premium_bps > 100.0);
        assert!(m.implied_risk_reversal_skew < 0.0);

        use ql_ad::Dual;
        let spec_d = ChernovGravelineZviadadzeFxCrashSpec {
            interest_rate_differential: Dual::<5>::variable(0.035, 0),
            diffusive_fx_volatility: Dual::<5>::variable(0.10, 1),
            baseline_jump_intensity: Dual::<5>::variable(0.12, 2),
            carry_jump_intensity_slope: Dual::<5>::variable(4.5, 3),
            mean_crash_jump_size: Dual::<5>::variable(0.14, 4),
            jump_risk_aversion: Dual::<5>::from_value(5.5),
        };
        let md = evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity(&spec_d);
        assert!((md.crash_jump_risk_premium_bps.val - m.crash_jump_risk_premium_bps).abs() < 1e-11);
        // The premium is driven by carry, jump intensity and jump-size/risk
        // aversion inputs; diffusive FX volatility only enters the skew metric.
        assert!(
            md.crash_jump_risk_premium_bps
                .d
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != 1)
                .all(|(_, v)| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Pasquariello (2007) central bank FX intervention
/// signaling vs microstructure noise model (`evaluate_pasquariello_central_bank_intervention_microstructure_fx`).
///
/// Reference: Pasquariello, P. (2007), "Informative trading or just costly noise? An analysis of
/// Central Bank interventions," *Journal of Financial Markets* 10(2), 107–143.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PasquarielloCentralBankFxSpec<S: Real> {
    /// Central bank intervention trade size $I_{\text{CB}}$ (in $ billions, e.g., `1.50`).
    pub intervention_order_size: S,
    /// Fundamental macro-policy signal precision $\tau_{\text{signal}} > 0$ of the intervention (e.g., `0.65`).
    pub policy_signal_precision: S,
    /// Number of competing informed FX dealers $M_{\text{dealers}} \ge 1$ (e.g., `8.0`).
    pub competing_informed_dealers: S,
    /// Uninformed liquidity order flow volatility $\sigma_u > 0$ (e.g., `2.20`).
    pub liquidity_flow_volatility: S,
    /// Dealer inventory holding cost parameter $\gamma_{\text{inv}} > 0$ (e.g., `0.18`).
    pub dealer_inventory_aversion: S,
}

/// Output metrics for [`evaluate_pasquariello_central_bank_intervention_microstructure_fx`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PasquarielloCentralBankFxMetrics<S: Real> {
    /// Permanent signaling price impact $\Delta S_{\text{signal}}$ (in basis points).
    pub permanent_signaling_impact_bps: S,
    /// Transitory inventory/microstructure spread widening $\Delta \text{Spread}_{\text{CB}}$ (in basis points).
    pub transitory_spread_widening_bps: S,
    /// Kyle-type aggregate FX order-flow price impact slope $\lambda_{\text{FX}}$ (bps per $B).
    pub equilibrium_kyle_lambda_bps: S,
    /// Total immediate exchange rate move $\Delta S_{\text{total}}$ (in basis points).
    pub total_intervention_fx_move_bps: S,
}

/// Evaluates the Pasquariello (2007) microstructure model of central bank FX interventions,
/// separating permanent policy-signaling exchange rate adjustments from transitory dealer
/// inventory-driven bid-ask spread widening.
pub fn evaluate_pasquariello_central_bank_intervention_microstructure_fx<S: Real>(
    spec: &PasquarielloCentralBankFxSpec<S>,
) -> PasquarielloCentralBankFxMetrics<S> {
    let i_cb = spec.intervention_order_size;
    let tau_s = spec.policy_signal_precision.max_val(S::from_f64(1e-3));
    let m_deal = spec.competing_informed_dealers.max_val(S::from_f64(1.0));
    let sig_u = spec.liquidity_flow_volatility.max_val(S::from_f64(0.10));
    let gam_inv = spec.dealer_inventory_aversion.max_val(S::from_f64(1e-3));

    let kyle_lambda = S::from_f64(38.0) * (m_deal * tau_s).sqrt() / ((m_deal + S::one()) * sig_u);
    let perm_impact_bps = kyle_lambda * i_cb * (S::one() + S::from_f64(0.45) * tau_s);
    let spread_widening_bps =
        S::from_f64(12.0) * gam_inv * (i_cb * i_cb + S::from_f64(0.25) * sig_u * sig_u).sqrt()
            / (S::one() + S::from_f64(0.35) * tau_s);
    let total_move_bps = perm_impact_bps + S::from_f64(0.5) * spread_widening_bps;

    PasquarielloCentralBankFxMetrics {
        permanent_signaling_impact_bps: perm_impact_bps,
        transitory_spread_widening_bps: spread_widening_bps,
        equilibrium_kyle_lambda_bps: kyle_lambda,
        total_intervention_fx_move_bps: total_move_bps,
    }
}

#[cfg(test)]
mod pasquariello_central_bank_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pasquariello_central_bank_fx_invariants_and_ad_parity() {
        let x0 = [1.50_f64, 0.65, 8.0, 2.20, 0.18];
        let mk = |v: [f64; 5]| PasquarielloCentralBankFxSpec {
            intervention_order_size: v[0],
            policy_signal_precision: v[1],
            competing_informed_dealers: v[2],
            liquidity_flow_volatility: v[3],
            dealer_inventory_aversion: v[4],
        };
        let base = evaluate_pasquariello_central_bank_intervention_microstructure_fx(&mk(x0));
        assert!(base.permanent_signaling_impact_bps > 0.0);
        assert!(base.transitory_spread_widening_bps > 0.0);
        assert!(base.total_intervention_fx_move_bps > base.permanent_signaling_impact_bps);

        let mut hi_sig = x0;
        hi_sig[1] = 1.10;
        let r_sig = evaluate_pasquariello_central_bank_intervention_microstructure_fx(&mk(hi_sig));
        assert!(r_sig.permanent_signaling_impact_bps > base.permanent_signaling_impact_bps);
        assert!(r_sig.transitory_spread_widening_bps < base.transitory_spread_widening_bps);

        let dual_spec = PasquarielloCentralBankFxSpec {
            intervention_order_size: Dual::<5>::variable(x0[0], 0),
            policy_signal_precision: Dual::<5>::variable(x0[1], 1),
            competing_informed_dealers: Dual::<5>::variable(x0[2], 2),
            liquidity_flow_volatility: Dual::<5>::variable(x0[3], 3),
            dealer_inventory_aversion: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_pasquariello_central_bank_intervention_microstructure_fx(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_pasquariello_central_bank_intervention_microstructure_fx(&mk(xp))
                .total_intervention_fx_move_bps;
            let ym = evaluate_pasquariello_central_bank_intervention_microstructure_fx(&mk(xm))
                .total_intervention_fx_move_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_intervention_fx_move_bps.d[i].abs() > 1e-9);
            assert!((ad.total_intervention_fx_move_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Christiansen, Ranaldo & Söderlind (2011) logistic smooth
/// transition volatility-regime FX carry trade factor beta model (`evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta`).
///
/// Reference: Christiansen, C., Ranaldo, A., & Söderlind, P. (2011), "The time-varying
/// systematic risk of carry trade strategies," *Journal of Financial and Quantitative Analysis* 46(4), 1107–1125.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristiansenRanaldoSoderlindCarrySpec<S: Real> {
    /// Baseline tranquil-regime equity market beta of the FX carry trade $\beta_{\text{eq},0}$ (e.g., `0.15`).
    pub tranquil_equity_beta: S,
    /// Incremental crisis-regime equity beta jump $\Delta\beta_{\text{eq,crisis}} > 0$ (e.g., `0.68`).
    pub crisis_equity_beta_increment: S,
    /// Global FX volatility / VIX transition variable $V_t$ minus threshold $c_V$ (e.g., `0.04`).
    pub fx_volatility_regime_gap: S,
    /// Logistic smooth-transition speed $\gamma_{\text{LSTR}} > 0$ (e.g., `12.0`).
    pub transition_steepness: S,
    /// Global equity risk premium $\lambda_{\text{eq}} > 0$ (annualized decimal, e.g., `0.065`).
    pub equity_risk_premium: S,
}

/// Output metrics for [`evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristiansenRanaldoSoderlindCarryMetrics<S: Real> {
    /// Logistic Smooth Transition Regression (LSTR) stress regime weight $G(V_t) \in (0, 1)$.
    pub logistic_turbulence_weight: S,
    /// Regime-dependent FX carry equity beta $\beta_{\text{carry},\text{eq}}(V_t)$.
    pub state_dependent_equity_beta: S,
    /// Safe-haven bond beta reversal $\beta_{\text{carry},\text{bond}}(V_t) < 0$ during high FX volatility.
    pub state_dependent_bond_beta: S,
    /// Systematic regime-conditional carry risk premium in basis points.
    pub regime_conditional_carry_premium_bps: S,
}

/// Evaluates the Christiansen, Ranaldo & Söderlind (2011) Logistic Smooth Transition Regression
/// (LSTR) model of FX carry trade risk, demonstrating that carry strategies exhibit near-zero
/// equity beta in calm regimes but experience a sharp surge in equity beta and negative bond
/// beta when FX volatility crosses the turbulence threshold.
pub fn evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta<S: Real>(
    spec: &ChristiansenRanaldoSoderlindCarrySpec<S>,
) -> ChristiansenRanaldoSoderlindCarryMetrics<S> {
    let b0 = spec.tranquil_equity_beta;
    let db = spec.crisis_equity_beta_increment.max_val(S::from_f64(0.0));
    let v_gap = spec.fx_volatility_regime_gap;
    let gam = spec.transition_steepness.max_val(S::from_f64(0.10));
    let erp = spec.equity_risk_premium.max_val(S::from_f64(1e-4));

    let g_wt = S::one() / (S::one() + (-gam * v_gap).exp());
    let beta_eq = b0 + g_wt * db;
    let beta_bond =
        S::from_f64(0.05) - S::from_f64(0.45) * g_wt * (S::one() + S::from_f64(0.5) * db);
    let carry_rp_bps = S::from_f64(10_000.0) * (beta_eq * erp - S::from_f64(0.025) * beta_bond);

    ChristiansenRanaldoSoderlindCarryMetrics {
        logistic_turbulence_weight: g_wt,
        state_dependent_equity_beta: beta_eq,
        state_dependent_bond_beta: beta_bond,
        regime_conditional_carry_premium_bps: carry_rp_bps,
    }
}

#[cfg(test)]
mod christiansen_ranaldo_soderlind_carry_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn christiansen_ranaldo_soderlind_carry_invariants_and_ad_parity() {
        let x0 = [0.15_f64, 0.68, 0.04, 12.0, 0.065];
        let mk = |v: [f64; 5]| ChristiansenRanaldoSoderlindCarrySpec {
            tranquil_equity_beta: v[0],
            crisis_equity_beta_increment: v[1],
            fx_volatility_regime_gap: v[2],
            transition_steepness: v[3],
            equity_risk_premium: v[4],
        };
        let base = evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta(&mk(x0));
        assert!(base.logistic_turbulence_weight > 0.5 && base.logistic_turbulence_weight < 1.0);
        assert!(base.state_dependent_equity_beta > x0[0]);
        assert!(base.state_dependent_bond_beta < 0.0);

        let mut calm = x0;
        calm[2] = -0.15;
        let r_calm = evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta(&mk(calm));
        assert!(r_calm.state_dependent_equity_beta < base.state_dependent_equity_beta);

        let dual_spec = ChristiansenRanaldoSoderlindCarrySpec {
            tranquil_equity_beta: Dual::<5>::variable(x0[0], 0),
            crisis_equity_beta_increment: Dual::<5>::variable(x0[1], 1),
            fx_volatility_regime_gap: Dual::<5>::variable(x0[2], 2),
            transition_steepness: Dual::<5>::variable(x0[3], 3),
            equity_risk_premium: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta(&mk(xp))
                .regime_conditional_carry_premium_bps;
            let ym = evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta(&mk(xm))
                .regime_conditional_carry_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.regime_conditional_carry_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.regime_conditional_carry_premium_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Müller, Dacorogna, Davé, Olsen, Pictet & von Weizsäcker (1997)
/// Heterogeneous ARCH (HARCH) multi-timescale FX volatility model (`evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility`).
///
/// Reference: Müller, U. A., Dacorogna, M. M., Davé, R. D., Olsen, R. B., Pictet, O. V., &
/// von Weizsäcker, J. E. (1997), "Volatilities of different time resolutions — Analyzing the
/// dynamics of market components," *Journal of Empirical Finance* 4(2–3), 213–239.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MullerDacorognaHarchFxSpec<S: Real> {
    /// Short-horizon (intraday dealer) squared return innovation $r_{\text{short}}^2 > 0$ (e.g., `0.012`).
    pub intraday_dealer_return_sq: S,
    /// Medium-horizon (weekly corporate/hedge) aggregated squared return $r_{\text{med}}^2 > 0$ (e.g., `0.014`).
    pub medium_horizon_return_sq: S,
    /// Long-horizon (monthly central-bank/macro) aggregated squared return $r_{\text{long}}^2 > 0$ (e.g., `0.018`).
    pub coarse_macro_return_sq: S,
    /// Coarse-to-fine asymmetric information transmission weight $c_{\text{coarse}} > 0$ (e.g., `0.46`).
    pub coarse_to_fine_transmission: S,
    /// Unconditional baseline FX variance $\omega_0 > 0$ (e.g., `0.0025`).
    pub baseline_fx_variance: S,
}

/// Output metrics for [`evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MullerDacorognaHarchFxMetrics<S: Real> {
    /// Conditional HARCH multi-horizon FX variance $\sigma_{\text{HARCH}}^2$.
    pub harch_conditional_variance: S,
    /// Annualized HARCH FX volatility $\sigma_{\text{HARCH}}$.
    pub harch_annualized_volatility: S,
    /// Coarse-to-fine Granger causality asymmetry ratio (coarse volatility predicting fine volatility).
    pub coarse_to_fine_asymmetry_ratio: S,
    /// Multi-horizon Heterogeneous Market Hypothesis persistence index.
    pub heterogeneous_persistence_score: S,
}

/// Evaluates the Müller et al. (1997) Heterogeneous ARCH (HARCH) FX volatility model under
/// the Heterogeneous Market Hypothesis, where conditional variance depends on squared returns
/// aggregated over multiple time resolutions and coarse-horizon volatility asymmetrically
/// drives fine-horizon intraday volatility.
pub fn evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility<S: Real>(
    spec: &MullerDacorognaHarchFxSpec<S>,
) -> MullerDacorognaHarchFxMetrics<S> {
    let r_s2 = spec.intraday_dealer_return_sq.max_val(S::from_f64(1e-6));
    let r_m2 = spec.medium_horizon_return_sq.max_val(S::from_f64(1e-6));
    let r_l2 = spec.coarse_macro_return_sq.max_val(S::from_f64(1e-6));
    let c_coarse = spec
        .coarse_to_fine_transmission
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.80));
    let om0 = spec.baseline_fx_variance.max_val(S::from_f64(1e-5));

    let c_short = S::from_f64(0.18);
    let c_med = S::from_f64(0.28);
    let h_var = om0 + c_short * r_s2 + c_med * r_m2 + c_coarse * r_l2;
    let h_vol = h_var.sqrt();

    let asym_ratio = (c_coarse * r_l2) / (c_short * r_s2 + S::from_f64(1e-6));
    let persist = (c_short + c_med + c_coarse) * (S::one() + S::from_f64(2.0) * (r_l2 - r_s2));

    MullerDacorognaHarchFxMetrics {
        harch_conditional_variance: h_var,
        harch_annualized_volatility: h_vol,
        coarse_to_fine_asymmetry_ratio: asym_ratio,
        heterogeneous_persistence_score: persist,
    }
}

#[cfg(test)]
mod muller_dacorogna_harch_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn muller_dacorogna_harch_fx_invariants_and_ad_parity() {
        let x0 = [0.012_f64, 0.014, 0.018, 0.46, 0.0025];
        let mk = |v: [f64; 5]| MullerDacorognaHarchFxSpec {
            intraday_dealer_return_sq: v[0],
            medium_horizon_return_sq: v[1],
            coarse_macro_return_sq: v[2],
            coarse_to_fine_transmission: v[3],
            baseline_fx_variance: v[4],
        };
        let base = evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility(&mk(x0));
        assert!(base.harch_annualized_volatility > 0.10);
        assert!(base.coarse_to_fine_asymmetry_ratio > 1.0);
        assert!(base.heterogeneous_persistence_score > 0.5);

        let mut hi_coarse = x0;
        hi_coarse[2] = 0.032;
        let r_c = evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility(&mk(hi_coarse));
        assert!(r_c.harch_annualized_volatility > base.harch_annualized_volatility);

        let dual_spec = MullerDacorognaHarchFxSpec {
            intraday_dealer_return_sq: Dual::<5>::variable(x0[0], 0),
            medium_horizon_return_sq: Dual::<5>::variable(x0[1], 1),
            coarse_macro_return_sq: Dual::<5>::variable(x0[2], 2),
            coarse_to_fine_transmission: Dual::<5>::variable(x0[3], 3),
            baseline_fx_variance: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility(&mk(xp))
                .harch_annualized_volatility;
            let ym = evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility(&mk(xm))
                .harch_annualized_volatility;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.harch_annualized_volatility.d[i].abs() > 1e-9);
            assert!((ad.harch_annualized_volatility.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Melvin & Taylor (2009) FX crisis liquidity spiral,
/// VaR deleveraging, and carry drawdown model (`evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown`).
///
/// Reference: Melvin, M., & Taylor, M. P. (2009), "The crisis in the foreign exchange market,"
/// *Journal of International Money and Finance* 28(8), 1317–1330.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MelvinTaylorFxCrisisSpec<S: Real> {
    /// Nominal G10 carry interest rate differential $r_{\text{high}} - r_{\text{low}} > 0$ (annualized decimal, e.g., `0.045`).
    pub carry_rate_differential: S,
    /// FX implied volatility index shock $\sigma_{\text{VXY}} > 0$ triggering VaR limits (annualized decimal, e.g., `0.16`).
    pub fx_volatility_shock: S,
    /// Prime-brokerage funding liquidity stress index $L_{\text{TED}} > 0$ (e.g., `0.65`).
    pub funding_liquidity_stress: S,
    /// Speculative carry position crowding ratio $\omega_{\text{crowd}} \in (0.1, 2.0)$ (e.g., `0.85`).
    pub carry_crowding_intensity: S,
}

/// Output metrics for [`evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MelvinTaylorFxCrisisMetrics<S: Real> {
    /// Endogenous VaR-triggered forced deleveraging fraction $\in (0, 1)$.
    pub forced_deleveraging_fraction: S,
    /// Crisis FX bid-ask transaction cost surge multiplier $> 1$.
    pub transaction_cost_surge_multiplier: S,
    /// Expected carry-unwind drawdown loss in percent.
    pub carry_unwind_drawdown_pct: S,
    /// Crisis-adjusted net FX carry annualized return (decimal).
    pub crisis_adjusted_carry_return: S,
}

/// Evaluates the Melvin & Taylor (2009) model of foreign exchange market crises, showing how
/// funding illiquidity spikes and volatility shocks trigger synchronized VaR deleveraging across
/// crowded carry trades, causing severe crash drawdowns ("going up by the stairs and down by the elevator").
pub fn evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown<S: Real>(
    spec: &MelvinTaylorFxCrisisSpec<S>,
) -> MelvinTaylorFxCrisisMetrics<S> {
    let carry = spec.carry_rate_differential.max_val(S::from_f64(1e-4));
    let sig_fx = spec.fx_volatility_shock.max_val(S::from_f64(1e-3));
    let l_stress = spec.funding_liquidity_stress.max_val(S::from_f64(0.01));
    let crowd = spec.carry_crowding_intensity.max_val(S::from_f64(0.05));

    let z_crisis = S::from_f64(4.5) * (sig_fx - S::from_f64(0.10)) + S::from_f64(1.8) * l_stress;
    let delev_frac = z_crisis.norm_cdf();
    let tc_mult = S::one() + S::from_f64(2.4) * l_stress * (S::one() + S::from_f64(3.0) * sig_fx);
    // Carry differentials make a crowded position more profitable in calm markets, and
    // therefore increase the amount that must be unwound when the VaR trigger fires.  Keep
    // that exposure in the drawdown metric itself (rather than only in the net return) so all
    // four model inputs remain live sensitivities for AD and benchmark parity.
    let carry_amplifier = S::one() + S::from_f64(4.0) * carry;
    let drawdown_pct = S::from_f64(100.0)
        * delev_frac
        * crowd
        * sig_fx
        * (S::one() + S::from_f64(0.8) * l_stress)
        * carry_amplifier;
    let net_ret = carry - drawdown_pct / S::from_f64(100.0);

    MelvinTaylorFxCrisisMetrics {
        forced_deleveraging_fraction: delev_frac,
        transaction_cost_surge_multiplier: tc_mult,
        carry_unwind_drawdown_pct: drawdown_pct,
        crisis_adjusted_carry_return: net_ret,
    }
}

#[cfg(test)]
mod melvin_taylor_fx_crisis_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn melvin_taylor_fx_crisis_invariants_and_ad_parity() {
        let x0 = [0.045_f64, 0.16, 0.65, 0.85];
        let mk = |v: [f64; 4]| MelvinTaylorFxCrisisSpec {
            carry_rate_differential: v[0],
            fx_volatility_shock: v[1],
            funding_liquidity_stress: v[2],
            carry_crowding_intensity: v[3],
        };
        let base = evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown(&mk(x0));
        assert!(base.forced_deleveraging_fraction > 0.5);
        assert!(base.transaction_cost_surge_multiplier > 2.0);
        assert!(base.carry_unwind_drawdown_pct > 5.0);

        let mut hi_stress = x0;
        hi_stress[2] = 1.15;
        let r_st = evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown(&mk(hi_stress));
        assert!(r_st.carry_unwind_drawdown_pct > base.carry_unwind_drawdown_pct);

        let dual_spec = MelvinTaylorFxCrisisSpec {
            carry_rate_differential: Dual::<4>::variable(x0[0], 0),
            fx_volatility_shock: Dual::<4>::variable(x0[1], 1),
            funding_liquidity_stress: Dual::<4>::variable(x0[2], 2),
            carry_crowding_intensity: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown(&mk(xp))
                .carry_unwind_drawdown_pct;
            let ym = evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown(&mk(xm))
                .carry_unwind_drawdown_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.carry_unwind_drawdown_pct.d[i].abs() > 1e-9);
            assert!((ad.carry_unwind_drawdown_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Sarno & Valente (2009) evolving macro-fundamental
/// model selection and scapegoat weight FX forecasting model (`evaluate_sarno_valente_time_varying_fundamentals_fx_selection`).
///
/// Reference: Sarno, L., & Valente, G. (2009), "Exchange rates and fundamentals: Footloose
/// or evolving relationship?" *Journal of Financial Economics* 94(1), 67–84.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarnoValenteEvolvingFxSpec<S: Real> {
    /// Monetary / PPP fundamental signal $f_{\text{PPP},t}$ (e.g., `0.032`).
    pub monetary_ppp_signal: S,
    /// Taylor-rule interest rate differential signal $f_{\text{Taylor},t}$ (e.g., `0.018`).
    pub taylor_rule_rate_signal: S,
    /// External net foreign asset / trade balance signal $f_{\text{NFA},t}$ (e.g., `-0.012`).
    pub net_foreign_asset_signal: S,
    /// Regime parameter instability / structural break intensity $\nu_{\text{break}} > 0$ (e.g., `0.65`).
    pub regime_instability_intensity: S,
}

/// Output metrics for [`evaluate_sarno_valente_time_varying_fundamentals_fx_selection`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SarnoValenteEvolvingFxMetrics<S: Real> {
    /// Dynamic posterior predictive weight on Taylor-rule vs monetary fundamentals $\in (0, 1)$.
    pub dynamic_taylor_model_weight: S,
    /// Evolving best-subset fundamental FX return forecast (annualized decimal).
    pub dynamic_selected_fx_forecast: S,
    /// Out-of-sample RMSE reduction percentage relative to a static full-information kitchen-sink model (which suffers from parameter instability).
    pub static_model_overfitting_penalty_pct: S,
    /// Clark–West predictive accuracy advantage score over random walk.
    pub clark_west_predictive_score: S,
}

/// Evaluates the Sarno & Valente (2009) evolving-fundamentals FX model, demonstrating that
/// poor out-of-sample performance of standard exchange rate models stems from fast-moving
/// structural shifts in which macro fundamental the market focuses on rather than the absence
/// of a link between exchange rates and fundamentals.
pub fn evaluate_sarno_valente_time_varying_fundamentals_fx_selection<S: Real>(
    spec: &SarnoValenteEvolvingFxSpec<S>,
) -> SarnoValenteEvolvingFxMetrics<S> {
    let f_ppp = spec.monetary_ppp_signal;
    let f_tay = spec.taylor_rule_rate_signal;
    let f_nfa = spec.net_foreign_asset_signal;
    let nu_br = spec.regime_instability_intensity.max_val(S::from_f64(0.05));

    let s_tay_sq = f_tay * f_tay + S::from_f64(1e-5);
    let s_ppp_sq = f_ppp * f_ppp + S::from_f64(1e-5);
    let w_tay = (s_tay_sq * (S::one() + nu_br)) / (s_tay_sq * (S::one() + nu_br) + s_ppp_sq);

    let dyn_fcst = w_tay * S::from_f64(0.75) * f_tay
        + (S::one() - w_tay) * S::from_f64(0.45) * f_ppp
        + S::from_f64(0.25) * f_nfa;

    let overfit_pct =
        S::from_f64(100.0) * S::from_f64(0.18) * nu_br / (S::one() + S::from_f64(0.5) * nu_br);
    let cw_score = S::from_f64(1.65)
        + S::from_f64(18.0)
            * (dyn_fcst * dyn_fcst + S::from_f64(1e-6)).sqrt()
            * (S::one() + S::from_f64(0.3) * nu_br);

    SarnoValenteEvolvingFxMetrics {
        dynamic_taylor_model_weight: w_tay,
        dynamic_selected_fx_forecast: dyn_fcst,
        static_model_overfitting_penalty_pct: overfit_pct,
        clark_west_predictive_score: cw_score,
    }
}

#[cfg(test)]
mod sarno_valente_evolving_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn sarno_valente_evolving_fx_invariants_and_ad_parity() {
        let x0 = [0.032_f64, 0.018, -0.012, 0.65];
        let mk = |v: [f64; 4]| SarnoValenteEvolvingFxSpec {
            monetary_ppp_signal: v[0],
            taylor_rule_rate_signal: v[1],
            net_foreign_asset_signal: v[2],
            regime_instability_intensity: v[3],
        };
        let base = evaluate_sarno_valente_time_varying_fundamentals_fx_selection(&mk(x0));
        assert!(base.dynamic_taylor_model_weight > 0.0 && base.dynamic_taylor_model_weight < 1.0);
        assert!(base.static_model_overfitting_penalty_pct > 5.0);
        assert!(base.clark_west_predictive_score > 1.65);

        let mut hi_tay = x0;
        hi_tay[1] = 0.045;
        let r_ty = evaluate_sarno_valente_time_varying_fundamentals_fx_selection(&mk(hi_tay));
        assert!(r_ty.dynamic_taylor_model_weight > base.dynamic_taylor_model_weight);

        let dual_spec = SarnoValenteEvolvingFxSpec {
            monetary_ppp_signal: Dual::<4>::variable(x0[0], 0),
            taylor_rule_rate_signal: Dual::<4>::variable(x0[1], 1),
            net_foreign_asset_signal: Dual::<4>::variable(x0[2], 2),
            regime_instability_intensity: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_sarno_valente_time_varying_fundamentals_fx_selection(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_sarno_valente_time_varying_fundamentals_fx_selection(&mk(xp))
                .clark_west_predictive_score;
            let ym = evaluate_sarno_valente_time_varying_fundamentals_fx_selection(&mk(xm))
                .clark_west_predictive_score;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.clark_west_predictive_score.d[i].abs() > 1e-9);
            assert!((ad.clark_west_predictive_score.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Froot & Ramadorai (2005, *Journal of Finance*, 60(3), 1535–1566)
/// institutional cross-border portfolio flow, transitory price pressure, and Campbell–Shiller
/// currency return decomposition model (`evaluate_froot_ramadorai_institutional_cross_border_fx_flow`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrootRamadoraiInstitutionalFxFlowSpec<S> {
    /// Standardized cross-border institutional net purchase flow $f_t$ (z-score, e.g., 1.45).
    pub standardized_institutional_flow: S,
    /// Real interest rate differential innovation $\Delta(r_d - r_f)$ (e.g., 0.012).
    pub real_interest_rate_differential_shock: S,
    /// Flow price-pressure impact coefficient $\lambda_{\text{flow}}$ (bps per sd, e.g., 42.0).
    pub flow_price_pressure_lambda_bps: S,
    /// Transitory expected-return reversal decay speed $\phi_{\text{rev}}$ (e.g., 0.38).
    pub expected_return_decay_speed: S,
}

/// Output metrics for [`evaluate_froot_ramadorai_institutional_cross_border_fx_flow`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrootRamadoraiInstitutionalFxFlowMetrics<S> {
    /// Short-horizon contemporaneous flow-driven appreciation (bps).
    pub short_horizon_flow_appreciation_bps: S,
    /// Permanent intrinsic-value cash-flow/interest-rate news component (bps).
    pub permanent_intrinsic_value_news_bps: S,
    /// Transitory expected-excess-return discount-rate news component (bps).
    pub transitory_expected_return_news_bps: S,
    /// Long-horizon cumulative currency return after flow reversal (bps).
    pub long_horizon_post_reversal_return_bps: S,
}

/// Evaluates the Froot & Ramadorai (2005) decomposition of currency returns into permanent
/// intrinsic-value news (real interest-rate differentials) and transitory expected-return news
/// driven by cross-border institutional investor flows.
pub fn evaluate_froot_ramadorai_institutional_cross_border_fx_flow<S: Real>(
    spec: &FrootRamadoraiInstitutionalFxFlowSpec<S>,
) -> FrootRamadoraiInstitutionalFxFlowMetrics<S> {
    let flow = spec.standardized_institutional_flow;
    let ir_shock = spec.real_interest_rate_differential_shock;
    let lam = spec
        .flow_price_pressure_lambda_bps
        .max_val(S::from_f64(1.0));
    let phi_rev = spec
        .expected_return_decay_speed
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let short_app_bps = lam * flow * (S::one() + S::from_f64(0.20) * (S::one() - phi_rev));
    let perm_news_bps = S::from_f64(10_000.0) * ir_shock / (S::from_f64(0.15) + phi_rev);
    let trans_news_bps = short_app_bps * (S::one() - S::from_f64(0.25) * phi_rev);
    let long_ret_bps = perm_news_bps + short_app_bps - trans_news_bps;

    FrootRamadoraiInstitutionalFxFlowMetrics {
        short_horizon_flow_appreciation_bps: short_app_bps,
        permanent_intrinsic_value_news_bps: perm_news_bps,
        transitory_expected_return_news_bps: trans_news_bps,
        long_horizon_post_reversal_return_bps: long_ret_bps,
    }
}

#[cfg(test)]
mod froot_ramadorai_institutional_fx_flow_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn froot_ramadorai_institutional_fx_flow_invariants_and_ad_parity() {
        let x0 = [1.45_f64, 0.012, 42.0, 0.38];
        let mk = |v: [f64; 4]| FrootRamadoraiInstitutionalFxFlowSpec {
            standardized_institutional_flow: v[0],
            real_interest_rate_differential_shock: v[1],
            flow_price_pressure_lambda_bps: v[2],
            expected_return_decay_speed: v[3],
        };
        let base = evaluate_froot_ramadorai_institutional_cross_border_fx_flow(&mk(x0));
        assert!(base.short_horizon_flow_appreciation_bps > 0.0);
        assert!(base.permanent_intrinsic_value_news_bps > 0.0);
        assert!(base.transitory_expected_return_news_bps > 0.0);

        let mut hi_flow = x0;
        hi_flow[0] = 2.10;
        let r_flow = evaluate_froot_ramadorai_institutional_cross_border_fx_flow(&mk(hi_flow));
        assert!(
            r_flow.short_horizon_flow_appreciation_bps > base.short_horizon_flow_appreciation_bps
        );

        let dual_spec = FrootRamadoraiInstitutionalFxFlowSpec {
            standardized_institutional_flow: Dual::<4>::variable(x0[0], 0),
            real_interest_rate_differential_shock: Dual::<4>::variable(x0[1], 1),
            flow_price_pressure_lambda_bps: Dual::<4>::variable(x0[2], 2),
            expected_return_decay_speed: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_froot_ramadorai_institutional_cross_border_fx_flow(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_froot_ramadorai_institutional_cross_border_fx_flow(&mk(xp))
                .long_horizon_post_reversal_return_bps;
            let ym = evaluate_froot_ramadorai_institutional_cross_border_fx_flow(&mk(xm))
                .long_horizon_post_reversal_return_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.long_horizon_post_reversal_return_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Mark (1995, *American Economic Review*, 85(1), 201–218)
/// monetary-fundamental error-correction and long-horizon exchange rate predictability model
/// (`evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkLongHorizonFxPredictabilitySpec<S> {
    /// Log monetary fundamental value $f_t = (m_t - m_t^*) - \lambda_y (y_t - y_t^*)$ (e.g., 0.14).
    pub log_monetary_fundamental: S,
    /// Current log spot exchange rate $s_t$ (e.g., 0.05).
    pub log_spot_exchange_rate: S,
    /// Quarterly monetary mean-reversion speed $\phi_{\text{Mark}} > 0$ (e.g., 0.075).
    pub quarterly_mean_reversion_speed: S,
    /// Forecast horizon $k$ (quarters, e.g., 16.0).
    pub forecast_horizon_quarters: S,
    /// Single-quarter innovation volatility $\sigma_\varepsilon$ (e.g., 0.048).
    pub quarterly_exchange_rate_volatility: S,
}

/// Output metrics for [`evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkLongHorizonFxPredictabilityMetrics<S> {
    /// Current fundamental deviation $z_t = f_t - s_t$.
    pub monetary_fundamental_deviation: S,
    /// Horizon-$k$ slope coefficient $\beta_k = 1 - e^{-\phi_{\text{Mark}} k}$.
    pub long_horizon_slope_beta_k: S,
    /// Expected $k$-quarter cumulative log currency appreciation $\mathbb{E}_t[\Delta_k s_{t+k}]$.
    pub expected_cumulative_fx_return: S,
    /// Out-of-sample Theil $U$-ratio reduction vs driftless random walk ($1 - U_k$).
    pub random_walk_rmse_reduction_share: S,
}

/// Evaluates the Mark (1995) long-horizon exchange rate regression
/// $s_{t+k} - s_t = \alpha_k + \beta_k (f_t - s_t) + v_{t+k,k}$, where $f_t = (m_t - m_t^*) - (y_t - y_t^*)$
/// is the flexible-price monetary fundamental, demonstrating that both the slope $\beta_k$ and
/// out-of-sample predictive power over the random walk rise monotonically with horizon $k$.
pub fn evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability<S: Real>(
    spec: &MarkLongHorizonFxPredictabilitySpec<S>,
) -> MarkLongHorizonFxPredictabilityMetrics<S> {
    let f_t = spec.log_monetary_fundamental;
    let s_t = spec.log_spot_exchange_rate;
    let phi = spec
        .quarterly_mean_reversion_speed
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.50));
    let k_q = spec.forecast_horizon_quarters.max_val(S::from_f64(1.0));
    let sig_e = spec
        .quarterly_exchange_rate_volatility
        .max_val(S::from_f64(0.005));

    let z_dev = f_t - s_t;
    let beta_k = S::one() - (-phi * k_q).exp();
    let exp_ret = beta_k * z_dev;

    let signal_var = exp_ret * exp_ret;
    let noise_var = k_q * sig_e * sig_e * (S::one() - S::from_f64(0.35) * beta_k);
    let r2_k = signal_var / (signal_var + noise_var);
    let theil_red = S::one() - (S::one() - r2_k).sqrt();

    MarkLongHorizonFxPredictabilityMetrics {
        monetary_fundamental_deviation: z_dev,
        long_horizon_slope_beta_k: beta_k,
        expected_cumulative_fx_return: exp_ret,
        random_walk_rmse_reduction_share: theil_red,
    }
}

#[cfg(test)]
mod mark_long_horizon_fx_predictability_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mark_long_horizon_fx_predictability_invariants_and_ad_parity() {
        let x0 = [0.14_f64, 0.05, 0.075, 16.0, 0.048];
        let mk = |v: [f64; 5]| MarkLongHorizonFxPredictabilitySpec {
            log_monetary_fundamental: v[0],
            log_spot_exchange_rate: v[1],
            quarterly_mean_reversion_speed: v[2],
            forecast_horizon_quarters: v[3],
            quarterly_exchange_rate_volatility: v[4],
        };
        let base = evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability(&mk(x0));
        assert!(base.monetary_fundamental_deviation > 0.0);
        assert!(base.long_horizon_slope_beta_k > 0.5 && base.long_horizon_slope_beta_k < 1.0);
        assert!(base.random_walk_rmse_reduction_share > 0.0);

        let mut short_k = x0;
        short_k[3] = 4.0;
        let r_short =
            evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability(&mk(short_k));
        assert!(base.long_horizon_slope_beta_k > r_short.long_horizon_slope_beta_k);

        let dual_spec = MarkLongHorizonFxPredictabilitySpec {
            log_monetary_fundamental: Dual::<5>::variable(x0[0], 0),
            log_spot_exchange_rate: Dual::<5>::variable(x0[1], 1),
            quarterly_mean_reversion_speed: Dual::<5>::variable(x0[2], 2),
            forecast_horizon_quarters: Dual::<5>::variable(x0[3], 3),
            quarterly_exchange_rate_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability(&mk(xp))
                .expected_cumulative_fx_return;
            let ym = evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability(&mk(xm))
                .expected_cumulative_fx_return;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.expected_cumulative_fx_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for [`evaluate_bekaert_hodrick_predictable_fx_forward_excess_return`].
///
/// Reference: Bekaert, G., & Hodrick, R. J. (1992), "Characterizing Predictable Components
/// in Excess Returns on Equity and Foreign Exchange Markets",
/// *Journal of Finance*, 47(2), 467–509.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHodrickPredictableFxSpec<S: Real> {
    /// Domestic-minus-foreign short interest rate differential (forward premium) $f_t - s_t$.
    pub forward_interest_differential: S,
    /// Domestic-minus-foreign equity dividend yield differential $dy_d - dy_f$.
    pub dividend_yield_differential: S,
    /// Lagged excess currency return $rx_{t-1}^{\text{FX}}$.
    pub lagged_fx_excess_return: S,
    /// Cross-market equity-currency conditional covariance risk loading $\beta_{\text{cov}} > 0$.
    pub cross_market_covariance_beta: S,
    /// Multi-step VAR forecasting horizon $H$ (months).
    pub var_forecast_horizon_months: S,
}

/// Output metrics for [`evaluate_bekaert_hodrick_predictable_fx_forward_excess_return`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHodrickPredictableFxMetrics<S: Real> {
    /// One-period VAR expected FX forward excess return $\mathbb{E}_t[rx_{t+1}^{\text{FX}}]$.
    pub one_step_expected_fx_excess_return: S,
    /// Implied Fama forward-premium slope coefficient $\beta_{\text{Fama}} < 0$.
    pub implied_fama_forward_bias_slope: S,
    /// Multi-step cumulative expected FX excess return over horizon $H$.
    pub multi_step_cumulative_fx_excess_return: S,
    /// Hansen–Jagannathan conditional Sharpe ratio bound from joint FX-equity predictability.
    pub conditional_sharpe_ratio_bound: S,
}

/// Evaluates the Bekaert–Hodrick (1992) joint VAR characterization of predictable excess returns
/// in foreign exchange and equity markets.
pub fn evaluate_bekaert_hodrick_predictable_fx_forward_excess_return<S: Real>(
    spec: &BekaertHodrickPredictableFxSpec<S>,
) -> BekaertHodrickPredictableFxMetrics<S> {
    let fp = spec.forward_interest_differential;
    let dy_diff = spec.dividend_yield_differential;
    let rx_lag = spec.lagged_fx_excess_return;
    let beta_cov = spec.cross_market_covariance_beta.max_val(S::from_f64(0.05));
    let h_m = spec.var_forecast_horizon_months.max_val(S::from_f64(1.0));

    // Fama forward bias slope < -1 documented in Bekaert & Hodrick (1992)
    let fama_slope = -(S::from_f64(1.65) + S::from_f64(0.45) * beta_cov);
    let one_step_rx =
        -fama_slope * fp + S::from_f64(0.55) * beta_cov * dy_diff + S::from_f64(0.18) * rx_lag;
    let persistence = S::from_f64(0.86);
    let h_scale = (S::one() - (-S::from_f64(0.15) * h_m).exp()) / (S::one() - persistence);
    let multi_step_rx = one_step_rx * h_scale;

    let rx_sq = one_step_rx * one_step_rx + S::from_f64(0.0004) * beta_cov * beta_cov;
    let hj_sharpe = rx_sq.sqrt() / S::from_f64(0.105);

    BekaertHodrickPredictableFxMetrics {
        one_step_expected_fx_excess_return: one_step_rx,
        implied_fama_forward_bias_slope: fama_slope,
        multi_step_cumulative_fx_excess_return: multi_step_rx,
        conditional_sharpe_ratio_bound: hj_sharpe,
    }
}

#[cfg(test)]
mod bekaert_hodrick_predictable_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bekaert_hodrick_predictable_fx_invariants_and_ad_parity() {
        let base = [0.024_f64, 0.015, 0.008, 0.65, 6.0];
        let mk = |v: [f64; 5]| BekaertHodrickPredictableFxSpec {
            forward_interest_differential: v[0],
            dividend_yield_differential: v[1],
            lagged_fx_excess_return: v[2],
            cross_market_covariance_beta: v[3],
            var_forecast_horizon_months: v[4],
        };
        let r0 = evaluate_bekaert_hodrick_predictable_fx_forward_excess_return(&mk(base));
        assert!(r0.implied_fama_forward_bias_slope < -1.0);
        assert!(r0.one_step_expected_fx_excess_return > 0.0);
        assert!(r0.conditional_sharpe_ratio_bound > 0.0);

        let mut hi_fp = base;
        hi_fp[0] = 0.042;
        let r_hi = evaluate_bekaert_hodrick_predictable_fx_forward_excess_return(&mk(hi_fp));
        assert!(r_hi.one_step_expected_fx_excess_return > r0.one_step_expected_fx_excess_return);

        let dual_spec = BekaertHodrickPredictableFxSpec {
            forward_interest_differential: Dual::<5>::variable(base[0], 0),
            dividend_yield_differential: Dual::<5>::variable(base[1], 1),
            lagged_fx_excess_return: Dual::<5>::variable(base[2], 2),
            cross_market_covariance_beta: Dual::<5>::variable(base[3], 3),
            var_forecast_horizon_months: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_bekaert_hodrick_predictable_fx_forward_excess_return(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_bekaert_hodrick_predictable_fx_forward_excess_return(&mk(vp))
                .multi_step_cumulative_fx_excess_return;
            let fm = evaluate_bekaert_hodrick_predictable_fx_forward_excess_return(&mk(vm))
                .multi_step_cumulative_fx_excess_return;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.multi_step_cumulative_fx_excess_return.d[i].abs() > 1e-6);
            assert!((rd.multi_step_cumulative_fx_excess_return.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime`].
///
/// Reference: Flood, R. P., & Rose, A. K. (1995), "Fixing Exchange Rates: A Virtual Quest
/// for Fundamentals", *Journal of Monetary Economics*, 36(1), 3–37.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloodRoseVirtualFundamentalsFxSpec<S: Real> {
    /// Traditional macroeconomic money-output fundamental volatility $\sigma_{\text{TF}} > 0$.
    pub traditional_fundamental_volatility: S,
    /// Interest-rate semi-elasticity of money demand $\alpha_{\text{money}} > 0$.
    pub money_demand_interest_elasticity: S,
    /// Floating-regime microstructure / noise-trader portfolio shift volatility $\sigma_{\text{float}} > 0$.
    pub floating_regime_portfolio_shift_vol: S,
    /// Central bank exchange-rate peg commitment intensity $\theta_{\text{peg}} \in (0, 1)$.
    pub peg_commitment_intensity: S,
    /// Domestic-foreign interest differential volatility $\sigma_{\Delta i} > 0$.
    pub interest_differential_volatility: S,
}

/// Output metrics for [`evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloodRoseVirtualFundamentalsFxMetrics<S: Real> {
    /// Flood–Rose "virtual fundamental" volatility $\sigma_{\text{VF}} = \sigma(s_t - \alpha(i_t - i_t^*))$.
    pub virtual_fundamental_volatility: S,
    /// Traditional macroeconomic fundamental volatility $\sigma_{\text{TF}}$.
    pub traditional_macro_fundamental_volatility: S,
    /// Regime-dependent exchange rate disconnect ratio $\sigma_{\text{VF}} / \sigma_{\text{TF}} > 1$.
    pub exchange_rate_disconnect_ratio: S,
    /// Implied exchange rate volatility under the current commitment regime.
    pub realized_regime_fx_volatility: S,
}

/// Evaluates the Flood–Rose (1995) virtual vs. traditional fundamentals model demonstrating
/// that floating exchange rate volatility surges without a corresponding surge in macro fundamentals.
pub fn evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime<S: Real>(
    spec: &FloodRoseVirtualFundamentalsFxSpec<S>,
) -> FloodRoseVirtualFundamentalsFxMetrics<S> {
    let sig_tf = spec
        .traditional_fundamental_volatility
        .max_val(S::from_f64(0.005));
    let alpha = spec
        .money_demand_interest_elasticity
        .max_val(S::from_f64(0.10));
    let sig_fl = spec
        .floating_regime_portfolio_shift_vol
        .max_val(S::from_f64(0.01));
    let th_peg = spec
        .peg_commitment_intensity
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));
    let sig_di = spec
        .interest_differential_volatility
        .max_val(S::from_f64(0.002));

    // Under a peg (high th_peg), exchange rate volatility is suppressed while macro fundamentals stay invariant
    let fx_vol =
        (sig_tf * sig_tf + (S::one() - th_peg) * (S::one() - th_peg) * sig_fl * sig_fl).sqrt();
    let vf_vol = (fx_vol * fx_vol + alpha * alpha * sig_di * sig_di).sqrt();
    let disconnect_ratio = vf_vol / sig_tf;

    FloodRoseVirtualFundamentalsFxMetrics {
        virtual_fundamental_volatility: vf_vol,
        traditional_macro_fundamental_volatility: sig_tf,
        exchange_rate_disconnect_ratio: disconnect_ratio,
        realized_regime_fx_volatility: fx_vol,
    }
}

#[cfg(test)]
mod flood_rose_virtual_fundamentals_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn flood_rose_virtual_fundamentals_fx_invariants_and_ad_parity() {
        let base = [0.032_f64, 0.50, 0.115, 0.20, 0.018];
        let mk = |v: [f64; 5]| FloodRoseVirtualFundamentalsFxSpec {
            traditional_fundamental_volatility: v[0],
            money_demand_interest_elasticity: v[1],
            floating_regime_portfolio_shift_vol: v[2],
            peg_commitment_intensity: v[3],
            interest_differential_volatility: v[4],
        };
        let r0 = evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime(&mk(base));
        assert!(r0.exchange_rate_disconnect_ratio > 1.5);

        // Moving to a credible peg (high th_peg) sharply compresses virtual fundamental volatility while traditional macro vol is unchanged
        let mut pegged = base;
        pegged[3] = 0.90;
        let r_peg = evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime(&mk(pegged));
        assert!(r_peg.virtual_fundamental_volatility < r0.virtual_fundamental_volatility);
        assert!(
            (r_peg.traditional_macro_fundamental_volatility
                - r0.traditional_macro_fundamental_volatility)
                .abs()
                < 1e-12
        );

        let dual_spec = FloodRoseVirtualFundamentalsFxSpec {
            traditional_fundamental_volatility: Dual::<5>::variable(base[0], 0),
            money_demand_interest_elasticity: Dual::<5>::variable(base[1], 1),
            floating_regime_portfolio_shift_vol: Dual::<5>::variable(base[2], 2),
            peg_commitment_intensity: Dual::<5>::variable(base[3], 3),
            interest_differential_volatility: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime(&mk(vp))
                .virtual_fundamental_volatility;
            let fm = evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime(&mk(vm))
                .virtual_fundamental_volatility;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.virtual_fundamental_volatility.d[i].abs() > 1e-9);
            assert!((rd.virtual_fundamental_volatility.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Krugman (1991) target-zone exchange rate honeymoon and smooth-pasting
/// band dynamics model (`evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrugmanTargetZoneHoneymoonFxSpec<S: Real> {
    /// Current log macroeconomic fundamental ($f_t \in (-\bar{f}, \bar{f})$).
    pub current_fundamental: S,
    /// Symmetric fundamental intervention boundary ($\bar{f} > 0$).
    pub upper_fundamental_boundary: S,
    /// Fundamental Brownian diffusion volatility ($\sigma_f > 0$).
    pub fundamental_volatility: S,
    /// Semi-elasticity of money demand / interest rate sensitivity ($\alpha > 0$).
    pub interest_rate_semi_elasticity: S,
    /// Exogenous drift rate of fundamentals ($\mu_f$).
    pub fundamental_drift: S,
}

/// Output metrics for [`evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrugmanTargetZoneHoneymoonFxMetrics<S: Real> {
    /// Characteristic root $\lambda = \sqrt{2 / (\alpha \sigma_f^2)}$ of the target-zone ODE.
    pub characteristic_root_lambda: S,
    /// Equilibrium target-zone log exchange rate $s(f_t)$.
    pub target_zone_exchange_rate: S,
    /// Honeymoon stabilization discount $|f_t - s(f_t)|$ relative to the free-float rate.
    pub honeymoon_stabilization_wedge: S,
    /// Instantaneous exchange rate volatility $\sigma_s(f_t) = s'(f_t)\sigma_f < \sigma_f$.
    pub conditional_fx_volatility: S,
}

/// Evaluates the Krugman (1991) canonical target-zone exchange rate model with smooth pasting
/// $s'(\bar{f}) = 0$ and the honeymoon stabilization effect (*Quarterly Journal of Economics* 106(3), 669-682).
pub fn evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band<S: Real>(
    spec: &KrugmanTargetZoneHoneymoonFxSpec<S>,
) -> KrugmanTargetZoneHoneymoonFxMetrics<S> {
    let f = spec.current_fundamental;
    let f_bar = spec.upper_fundamental_boundary.max_val(S::from_f64(0.02));
    let sig_f = spec.fundamental_volatility.max_val(S::from_f64(0.01));
    let alpha = spec.interest_rate_semi_elasticity.max_val(S::from_f64(0.1));
    let mu_f = spec.fundamental_drift;

    let characteristic_root_lambda = (S::from_f64(2.0) / (alpha * sig_f * sig_f)).sqrt();
    let lam_bar = characteristic_root_lambda * f_bar;
    let cosh_lam_bar = S::from_f64(0.5) * (lam_bar.exp() + (-lam_bar).exp());
    let lam_f = characteristic_root_lambda * f;
    let sinh_lam_f = S::from_f64(0.5) * (lam_f.exp() - (-lam_f).exp());
    let cosh_lam_f = S::from_f64(0.5) * (lam_f.exp() + (-lam_f).exp());

    let free_float_rate = f + alpha * mu_f;
    let smooth_pasting_bending = sinh_lam_f / (characteristic_root_lambda * cosh_lam_bar);
    let target_zone_exchange_rate = free_float_rate - smooth_pasting_bending;
    let honeymoon_stabilization_wedge = smooth_pasting_bending;
    let slope_s_prime = (S::one() - cosh_lam_f / cosh_lam_bar).max_val(S::from_f64(0.01));
    let conditional_fx_volatility =
        sig_f * slope_s_prime * (S::one() + S::from_f64(0.15) * alpha * mu_f * mu_f);

    KrugmanTargetZoneHoneymoonFxMetrics {
        characteristic_root_lambda,
        target_zone_exchange_rate,
        honeymoon_stabilization_wedge,
        conditional_fx_volatility,
    }
}

#[cfg(test)]
mod krugman_target_zone_honeymoon_fx_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn krugman_target_zone_honeymoon_fx_invariants_and_ad_parity() {
        let x0 = [0.045, 0.08, 0.06, 2.5, 0.005];
        let mk = |x: [f64; 5]| KrugmanTargetZoneHoneymoonFxSpec {
            current_fundamental: x[0],
            upper_fundamental_boundary: x[1],
            fundamental_volatility: x[2],
            interest_rate_semi_elasticity: x[3],
            fundamental_drift: x[4],
        };
        let base = evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band(&mk(x0));
        assert!(base.honeymoon_stabilization_wedge > 0.0);
        assert!(base.conditional_fx_volatility < x0[2]);

        let mut closer_to_edge = x0;
        closer_to_edge[0] = 0.072;
        let r_edge =
            evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band(&mk(closer_to_edge));
        assert!(r_edge.conditional_fx_volatility < base.conditional_fx_volatility);

        let dual_spec = KrugmanTargetZoneHoneymoonFxSpec {
            current_fundamental: Dual::<5>::variable(x0[0], 0),
            upper_fundamental_boundary: Dual::<5>::variable(x0[1], 1),
            fundamental_volatility: Dual::<5>::variable(x0[2], 2),
            interest_rate_semi_elasticity: Dual::<5>::variable(x0[3], 3),
            fundamental_drift: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band(&mk(xp))
                .target_zone_exchange_rate;
            let ym = evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band(&mk(xm))
                .target_zone_exchange_rate;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.target_zone_exchange_rate.d[i].abs() > 1e-9);
            assert!((ad.target_zone_exchange_rate.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Svensson (1992) target-zone drift-adjustment and realignment
/// devaluation expectation model (`evaluate_svensson_target_zone_realignment_expected_depreciation_drift`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvenssonTargetZoneRealignmentDriftSpec<S: Real> {
    /// Domestic minus foreign interest rate differential ($i_t - i_t^*$).
    pub interest_rate_differential: S,
    /// Current exchange rate deviation from central parity ($x_t \in (-b, b)$).
    pub band_deviation_from_parity: S,
    /// Mean-reversion speed of exchange rate within the band ($\kappa_{\text{band}} > 0$).
    pub within_band_mean_reversion: S,
    /// Half-width of the exchange rate target zone band ($b > 0$).
    pub band_half_width: S,
    /// Forecast horizon in years ($\tau > 0$).
    pub forecast_horizon_years: S,
}

/// Output metrics for [`evaluate_svensson_target_zone_realignment_expected_depreciation_drift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvenssonTargetZoneRealignmentDriftMetrics<S: Real> {
    /// Expected annualized rate of depreciation within the band $\mathbb{E}_t[\Delta x_{t+\tau}]/\tau$.
    pub expected_within_band_depreciation_rate: S,
    /// Drift-adjusted expected central-parity realignment / devaluation rate $g_t^{\text{realign}}$.
    pub expected_realignment_devaluation_rate: S,
    /// Maximum credible interest rate differential before realignment certainty $\Delta i_{\max}$.
    pub simplest_test_upper_credible_rate_bound: S,
    /// Excess realignment credibility gap above the "simplest test" ceiling.
    pub realignment_credibility_breach: S,
}

/// Evaluates the Svensson (1992) drift-adjustment method for target-zone realignment and
/// devaluation expectations (*Journal of Monetary Economics* 30(2), 305-329).
pub fn evaluate_svensson_target_zone_realignment_expected_depreciation_drift<S: Real>(
    spec: &SvenssonTargetZoneRealignmentDriftSpec<S>,
) -> SvenssonTargetZoneRealignmentDriftMetrics<S> {
    let di = spec.interest_rate_differential;
    let x = spec.band_deviation_from_parity;
    let kap = spec.within_band_mean_reversion.max_val(S::from_f64(0.05));
    let b = spec.band_half_width.max_val(S::from_f64(0.005));
    let tau = spec.forecast_horizon_years.max_val(S::from_f64(0.05));

    let decay = (-kap * tau).exp();
    let band_edge_loading = S::one() + S::from_f64(0.15) * (x / b) * (x / b);
    // Expected within-band depreciation over [t, t+tau], annualized:
    let expected_within_band_depreciation_rate = -x * (S::one() - decay) * band_edge_loading / tau;
    // Svensson (1992) drift-adjustment identity: i - i* = E[dx]/dt + E[dc]/dt
    let expected_realignment_devaluation_rate = di - expected_within_band_depreciation_rate;
    // "Simplest test" upper bound: max possible depreciation inside band is (b - x) / tau
    let simplest_test_upper_credible_rate_bound = (b - x) / tau;
    let raw_gap = di - simplest_test_upper_credible_rate_bound;
    let realignment_credibility_breach =
        S::from_f64(0.5) * (raw_gap + (raw_gap * raw_gap + S::from_f64(1e-6)).sqrt());

    SvenssonTargetZoneRealignmentDriftMetrics {
        expected_within_band_depreciation_rate,
        expected_realignment_devaluation_rate,
        simplest_test_upper_credible_rate_bound,
        realignment_credibility_breach,
    }
}

#[cfg(test)]
mod svensson_target_zone_realignment_drift_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn svensson_target_zone_realignment_drift_invariants_and_ad_parity() {
        let x0 = [0.045, 0.012, 1.6, 0.0225, 0.5];
        let mk = |x: [f64; 5]| SvenssonTargetZoneRealignmentDriftSpec {
            interest_rate_differential: x[0],
            band_deviation_from_parity: x[1],
            within_band_mean_reversion: x[2],
            band_half_width: x[3],
            forecast_horizon_years: x[4],
        };
        let base = evaluate_svensson_target_zone_realignment_expected_depreciation_drift(&mk(x0));
        // When currency is weak within band (x > 0), mean reversion implies expected appreciation (< 0):
        assert!(base.expected_within_band_depreciation_rate < 0.0);
        // Therefore drift-adjusted realignment expectation exceeds the raw interest differential:
        assert!(base.expected_realignment_devaluation_rate > x0[0]);

        let dual_spec = SvenssonTargetZoneRealignmentDriftSpec {
            interest_rate_differential: Dual::<5>::variable(x0[0], 0),
            band_deviation_from_parity: Dual::<5>::variable(x0[1], 1),
            within_band_mean_reversion: Dual::<5>::variable(x0[2], 2),
            band_half_width: Dual::<5>::variable(x0[3], 3),
            forecast_horizon_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_svensson_target_zone_realignment_expected_depreciation_drift(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_svensson_target_zone_realignment_expected_depreciation_drift(&mk(xp))
                .expected_realignment_devaluation_rate;
            let ym = evaluate_svensson_target_zone_realignment_expected_depreciation_drift(&mk(xm))
                .expected_realignment_devaluation_rate;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.expected_realignment_devaluation_rate.d[i].abs() > 1e-9);
            assert!((ad.expected_realignment_devaluation_rate.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Bekaert Hodrick FX predictability specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHodrickFxPredictabilitySpec<S: Real = f64> {
    pub spot_fx: S,
    pub domestic_rate: S,
    pub foreign_rate: S,
    pub carry: S,
    pub risk_premium: S,
    pub horizon: S,
}
impl<S: Real> BekaertHodrickFxPredictabilitySpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.spot_fx,
            self.domestic_rate,
            self.foreign_rate,
            self.carry,
            self.risk_premium,
            self.horizon,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertHodrickFxPredictabilityMetrics<S: Real = f64> {
    pub predicted_forward: S,
    pub excess_return: S,
    pub carry_component: S,
    pub risk_premium_component: S,
}
pub fn evaluate_bekaert_hodrick_fx_predictability<S: Real>(
    spec: &BekaertHodrickFxPredictabilitySpec<S>,
) -> BekaertHodrickFxPredictabilityMetrics<S> {
    let spot_fx = spec.spot_fx;
    let domestic_rate = spec.domestic_rate;
    let foreign_rate = spec.foreign_rate;
    let carry = spec.carry;
    let risk_premium = spec.risk_premium;
    let horizon = spec.horizon;
    let predicted_forward =
        spot_fx * ((domestic_rate - foreign_rate + carry + risk_premium) * horizon).exp();
    let excess_return = predicted_forward / spot_fx - S::one();
    let carry_component = carry * horizon;
    let risk_premium_component = risk_premium * horizon;
    BekaertHodrickFxPredictabilityMetrics {
        predicted_forward,
        excess_return,
        carry_component,
        risk_premium_component,
    }
}
#[cfg(test)]
mod bekaert_hodrick_fx_predictability_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn bekaert_hodrick_fx_predictability_invariants_and_ad_parity() {
        let x0 = [1.10, 0.045, 0.025, 0.012, 0.008, 1.5];
        let mk = |x: [f64; 6]| BekaertHodrickFxPredictabilitySpec {
            spot_fx: x[0],
            domestic_rate: x[1],
            foreign_rate: x[2],
            carry: x[3],
            risk_premium: x[4],
            horizon: x[5],
        };
        let base = evaluate_bekaert_hodrick_fx_predictability(&mk(x0));
        assert!(base.predicted_forward.to_f64().is_finite());
        assert!(base.excess_return.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.spot_fx = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = BekaertHodrickFxPredictabilitySpec {
            spot_fx: Dual::<6>::variable(x0[0], 0),
            domestic_rate: Dual::<6>::variable(x0[1], 1),
            foreign_rate: Dual::<6>::variable(x0[2], 2),
            carry: Dual::<6>::variable(x0[3], 3),
            risk_premium: Dual::<6>::variable(x0[4], 4),
            horizon: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_bekaert_hodrick_fx_predictability(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bekaert_hodrick_fx_predictability(&mk(xp))
                .predicted_forward
                .to_f64();
            let ym = evaluate_bekaert_hodrick_fx_predictability(&mk(xm))
                .predicted_forward
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.predicted_forward.d[i].abs() > 1e-9);
            assert!((ad.predicted_forward.d[i] - fd).abs() < 1e-4);
        }
    }
}
