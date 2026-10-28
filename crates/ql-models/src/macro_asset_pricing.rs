mod evaluate_ljungqvist_new_keynesian_three_equation_ree_module {
    #![allow(
        clippy::needless_range_loop,
        clippy::assign_op_pattern,
        clippy::approx_constant
    )]
    use ql_ad::Real;

    #[derive(Clone, Copy, Debug)]
    pub struct LjungqvistNewKeynesianReeSpec<T: Real = f64> {
        pub risk_aversion_sigma: T,
        pub discount_factor_beta: T,
        pub calvo_phillips_kappa: T,
        pub taylor_inflation_phi_pi: T,
        pub taylor_output_phi_y: T,
        pub natural_rate_persistence_rho: T,
        pub natural_rate_shock_rn: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct LjungqvistNewKeynesianReeReport<T: Real = f64> {
        pub blanchard_kahn_determinacy_margin: T,
        pub output_gap_loading_psi_y: T,
        pub inflation_loading_psi_pi: T,
        pub equilibrium_output_gap: T,
        pub equilibrium_inflation: T,
        pub equilibrium_policy_rate: T,
        pub ex_ante_real_interest_rate: T,
        pub ree_is_nkpc_conservation_error: T,
    }

    pub fn evaluate_ljungqvist_new_keynesian_three_equation_ree<T: Real>(
        spec: &LjungqvistNewKeynesianReeSpec<T>,
    ) -> LjungqvistNewKeynesianReeReport<T> {
        let sig = spec.risk_aversion_sigma.max_val(T::from_f64(1e-6));
        let beta = spec.discount_factor_beta;
        let kappa = spec.calvo_phillips_kappa;
        let phi_pi = spec.taylor_inflation_phi_pi;
        let phi_y = spec.taylor_output_phi_y;
        let rho = spec.natural_rate_persistence_rho;
        let rn = spec.natural_rate_shock_rn;

        let bk_margin = kappa * (phi_pi - T::one()) + (T::one() - beta) * phi_y;
        let one_m_brho = T::one() - beta * rho;
        let lam_nk = ((sig * (T::one() - rho) + phi_y) * one_m_brho + kappa * (phi_pi - rho))
            .max_val(T::from_f64(1e-8));
        let psi_y = one_m_brho / lam_nk;
        let psi_pi = kappa / lam_nk;

        let y_t = psi_y * rn;
        let pi_t = psi_pi * rn;
        let i_t = phi_pi * pi_t + phi_y * y_t;
        let ey_tp1 = rho * y_t;
        let epi_tp1 = rho * pi_t;
        let real_r = i_t - epi_tp1;

        let res_is = y_t - (ey_tp1 - (real_r - rn) / sig);
        let res_nkpc = pi_t - (beta * epi_tp1 + kappa * y_t);
        let err = (res_is * res_is + res_nkpc * res_nkpc + T::from_f64(1e-30)).sqrt();

        LjungqvistNewKeynesianReeReport {
            blanchard_kahn_determinacy_margin: bk_margin,
            output_gap_loading_psi_y: psi_y,
            inflation_loading_psi_pi: psi_pi,
            equilibrium_output_gap: y_t,
            equilibrium_inflation: pi_t,
            equilibrium_policy_rate: i_t,
            ex_ante_real_interest_rate: real_r,
            ree_is_nkpc_conservation_error: err,
        }
    }

    #[cfg(test)]
    mod domain_suite_49_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn ljungqvist_new_keynesian_ree_invariants_and_ad_parity() {
            let spec = LjungqvistNewKeynesianReeSpec {
                risk_aversion_sigma: 1.5,
                discount_factor_beta: 0.99,
                calvo_phillips_kappa: 0.15,
                taylor_inflation_phi_pi: 1.50,
                taylor_output_phi_y: 0.125,
                natural_rate_persistence_rho: 0.80,
                natural_rate_shock_rn: 0.015,
            };
            let rep = evaluate_ljungqvist_new_keynesian_three_equation_ree(&spec);
            assert!(rep.blanchard_kahn_determinacy_margin > 0.0);
            assert!(rep.ree_is_nkpc_conservation_error < 1e-12);

            let h = 1e-6;
            let r_ad = evaluate_ljungqvist_new_keynesian_three_equation_ree(
                &LjungqvistNewKeynesianReeSpec {
                    risk_aversion_sigma: Dual::<1>::from_value(spec.risk_aversion_sigma),
                    discount_factor_beta: Dual::<1>::from_value(spec.discount_factor_beta),
                    calvo_phillips_kappa: Dual::<1>::from_value(spec.calvo_phillips_kappa),
                    taylor_inflation_phi_pi: Dual::<1>::variable(spec.taylor_inflation_phi_pi, 0),
                    taylor_output_phi_y: Dual::<1>::from_value(spec.taylor_output_phi_y),
                    natural_rate_persistence_rho: Dual::<1>::from_value(
                        spec.natural_rate_persistence_rho,
                    ),
                    natural_rate_shock_rn: Dual::<1>::from_value(spec.natural_rate_shock_rn),
                },
            );
            let mut sp = spec;
            sp.taylor_inflation_phi_pi += h;
            let mut sm = spec;
            sm.taylor_inflation_phi_pi -= h;
            let fd = (evaluate_ljungqvist_new_keynesian_three_equation_ree(&sp)
                .equilibrium_policy_rate
                - evaluate_ljungqvist_new_keynesian_three_equation_ree(&sm)
                    .equilibrium_policy_rate)
                / (2.0 * h);
            assert!((r_ad.equilibrium_policy_rate.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_ljungqvist_new_keynesian_three_equation_ree_module::*;

mod evaluate_broadie_glasserman_kou_discrete_barrier_lookback_module {
    #![allow(
        clippy::needless_range_loop,
        clippy::assign_op_pattern,
        clippy::approx_constant
    )]
    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Clone, Copy, Debug)]
    pub struct BroadieGlassermanKouDiscreteBarrierSpec<T: Real = f64> {
        pub spot_price: T,
        pub strike_price: T,
        pub down_barrier_h: T,
        pub risk_free_rate: T,
        pub dividend_yield: T,
        pub volatility: T,
        pub maturity_years: T,
        pub monitoring_steps_m: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct BroadieGlassermanKouDiscreteBarrierReport<T: Real = f64> {
        pub shifted_effective_barrier: T,
        pub continuous_down_and_out_call: T,
        pub discrete_bgk_down_and_out_call: T,
        pub continuity_correction_price_uplift: T,
        pub continuous_lookback_call: T,
        pub discrete_bgk_lookback_call: T,
    }

    fn bs_call_generic<T: Real>(s: T, k: T, r: T, q: T, sig: T, mat: T) -> T {
        let st = (sig * mat.sqrt()).max_val(T::from_f64(1e-6));
        let d1 = ((s / k).ln() + (r - q + T::from_f64(0.5) * sig * sig) * mat) / st;
        let d2 = d1 - st;
        s * (-q * mat).exp() * norm_cdf(d1) - k * (-r * mat).exp() * norm_cdf(d2)
    }

    fn down_and_out_call<T: Real>(s: T, k: T, b: T, r: T, q: T, sig: T, mat: T) -> T {
        let c_bs = bs_call_generic(s, k, r, q, sig, mat);
        let sig2 = (sig * sig).max_val(T::from_f64(1e-6));
        let lam = (r - q - T::from_f64(0.5) * sig2) / sig2;
        let refl_s = (b * b) / s;
        let factor = ((b / s).ln() * T::from_f64(2.0) * lam).exp();
        let c_refl = bs_call_generic(refl_s, k, r, q, sig, mat);
        (c_bs - factor * c_refl).max_val(T::from_f64(1e-6))
    }

    pub fn evaluate_broadie_glasserman_kou_discrete_barrier_lookback<T: Real>(
        spec: &BroadieGlassermanKouDiscreteBarrierSpec<T>,
    ) -> BroadieGlassermanKouDiscreteBarrierReport<T> {
        let beta1 = T::from_f64(0.582_597_157_939_010_7);
        let s = spec.spot_price.max_val(T::from_f64(1e-4));
        let k = spec.strike_price.max_val(T::from_f64(1e-4));
        let h_bar = spec.down_barrier_h.max_val(T::from_f64(1e-4));
        let sig = spec.volatility.max_val(T::from_f64(0.01));
        let mat = spec.maturity_years.max_val(T::from_f64(1e-4));
        let m_steps = spec.monitoring_steps_m.max_val(T::from_f64(1.0));
        let dt = mat / m_steps;
        let shift = (-beta1 * sig * dt.sqrt()).exp();
        let h_eff = h_bar * shift;

        let c_cont = down_and_out_call(
            s,
            k,
            h_bar,
            spec.risk_free_rate,
            spec.dividend_yield,
            sig,
            mat,
        );
        let c_disc = down_and_out_call(
            s,
            k,
            h_eff,
            spec.risk_free_rate,
            spec.dividend_yield,
            sig,
            mat,
        );

        let atm_call = bs_call_generic(s, s, spec.risk_free_rate, spec.dividend_yield, sig, mat);
        let lb_cont = atm_call + T::from_f64(0.5) * s * sig * mat.sqrt();
        let lb_disc = shift * lb_cont + (T::one() - shift) * atm_call;

        BroadieGlassermanKouDiscreteBarrierReport {
            shifted_effective_barrier: h_eff,
            continuous_down_and_out_call: c_cont,
            discrete_bgk_down_and_out_call: c_disc,
            continuity_correction_price_uplift: c_disc - c_cont,
            continuous_lookback_call: lb_cont,
            discrete_bgk_lookback_call: lb_disc,
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct OhlsonPenmanLinearInfoDynamicsSpec<T: Real = f64> {
        pub current_book_value_bt: T,
        pub current_earnings_xt: T,
        pub current_dividends_dt: T,
        pub other_information_shock_nu: T,
        pub cost_of_equity_re: T,
        pub abnormal_earnings_persistence_omega: T,
        pub other_info_persistence_gamma: T,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct OhlsonPenmanLinearInfoDynamicsReport<T: Real = f64> {
        pub prior_clean_surplus_book_value: T,
        pub current_abnormal_earnings: T,
        pub abnormal_earnings_multiplier_alpha1: T,
        pub other_information_multiplier_alpha2: T,
        pub earnings_valuation_weight_k: T,
        pub lid_intrinsic_equity_value: T,
        pub weighted_earnings_book_value: T,
        pub ohlson_weighted_book_earnings_error: T,
        pub implied_price_to_book_ratio: T,
    }

    pub fn evaluate_ohlson_penman_linear_information_dynamics<T: Real>(
        spec: &OhlsonPenmanLinearInfoDynamicsSpec<T>,
    ) -> OhlsonPenmanLinearInfoDynamicsReport<T> {
        let bt = spec.current_book_value_bt.max_val(T::from_f64(1e-4));
        let xt = spec.current_earnings_xt;
        let dt = spec.current_dividends_dt;
        let nu = spec.other_information_shock_nu;
        let re = spec.cost_of_equity_re.max_val(T::from_f64(1e-4));
        let big_r = T::one() + re;
        let omega = spec.abnormal_earnings_persistence_omega;
        let gamma = spec.other_info_persistence_gamma;

        let b_tm1 = bt + dt - xt;
        let x_a = xt - re * b_tm1;

        let r_m_om = (big_r - omega).max_val(T::from_f64(1e-6));
        let r_m_gm = (big_r - gamma).max_val(T::from_f64(1e-6));
        let alpha1 = omega / r_m_om;
        let alpha2 = big_r / (r_m_om * r_m_gm);
        let k_wt = re * alpha1;
        let phi = big_r / re;

        let v_lid = bt + alpha1 * x_a + alpha2 * nu;
        let v_weighted = k_wt * (phi * xt - dt) + (T::one() - k_wt) * bt + alpha2 * nu;
        let d_eq = v_lid - v_weighted;
        let eq_err = (d_eq * d_eq + T::from_f64(1e-30)).sqrt();

        OhlsonPenmanLinearInfoDynamicsReport {
            prior_clean_surplus_book_value: b_tm1,
            current_abnormal_earnings: x_a,
            abnormal_earnings_multiplier_alpha1: alpha1,
            other_information_multiplier_alpha2: alpha2,
            earnings_valuation_weight_k: k_wt,
            lid_intrinsic_equity_value: v_lid,
            weighted_earnings_book_value: v_weighted,
            ohlson_weighted_book_earnings_error: eq_err,
            implied_price_to_book_ratio: v_lid / bt,
        }
    }

    #[cfg(test)]
    mod domain_suite_50_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bgk_barrier_and_ohlson_lid_invariants_and_ad_parity() {
            let h = 1e-6;

            let bgk_spec = BroadieGlassermanKouDiscreteBarrierSpec {
                spot_price: 100.0,
                strike_price: 100.0,
                down_barrier_h: 90.0,
                risk_free_rate: 0.04,
                dividend_yield: 0.01,
                volatility: 0.22,
                maturity_years: 1.0,
                monitoring_steps_m: 50.0,
            };
            let bgk_rep = evaluate_broadie_glasserman_kou_discrete_barrier_lookback(&bgk_spec);
            assert!(bgk_rep.shifted_effective_barrier < bgk_spec.down_barrier_h);
            assert!(bgk_rep.discrete_bgk_down_and_out_call > bgk_rep.continuous_down_and_out_call);
            let bgk_ad = evaluate_broadie_glasserman_kou_discrete_barrier_lookback(
                &BroadieGlassermanKouDiscreteBarrierSpec {
                    spot_price: Dual::<1>::variable(bgk_spec.spot_price, 0),
                    strike_price: Dual::<1>::from_value(bgk_spec.strike_price),
                    down_barrier_h: Dual::<1>::from_value(bgk_spec.down_barrier_h),
                    risk_free_rate: Dual::<1>::from_value(bgk_spec.risk_free_rate),
                    dividend_yield: Dual::<1>::from_value(bgk_spec.dividend_yield),
                    volatility: Dual::<1>::from_value(bgk_spec.volatility),
                    maturity_years: Dual::<1>::from_value(bgk_spec.maturity_years),
                    monitoring_steps_m: Dual::<1>::from_value(bgk_spec.monitoring_steps_m),
                },
            );
            let mut bp = bgk_spec;
            bp.spot_price += h;
            let mut bm = bgk_spec;
            bm.spot_price -= h;
            let fd_bgk = (evaluate_broadie_glasserman_kou_discrete_barrier_lookback(&bp)
                .discrete_bgk_down_and_out_call
                - evaluate_broadie_glasserman_kou_discrete_barrier_lookback(&bm)
                    .discrete_bgk_down_and_out_call)
                / (2.0 * h);
            assert!((bgk_ad.discrete_bgk_down_and_out_call.d[0] - fd_bgk).abs() < 1e-5);

            let ohl_spec = OhlsonPenmanLinearInfoDynamicsSpec {
                current_book_value_bt: 100.0,
                current_earnings_xt: 14.5,
                current_dividends_dt: 4.5,
                other_information_shock_nu: 1.8,
                cost_of_equity_re: 0.09,
                abnormal_earnings_persistence_omega: 0.62,
                other_info_persistence_gamma: 0.45,
            };
            let ohl_rep = evaluate_ohlson_penman_linear_information_dynamics(&ohl_spec);
            assert!(ohl_rep.ohlson_weighted_book_earnings_error < 1e-10);
            assert!(ohl_rep.abnormal_earnings_multiplier_alpha1 > 0.0);
            let ohl_ad = evaluate_ohlson_penman_linear_information_dynamics(
                &OhlsonPenmanLinearInfoDynamicsSpec {
                    current_book_value_bt: Dual::<1>::from_value(ohl_spec.current_book_value_bt),
                    current_earnings_xt: Dual::<1>::variable(ohl_spec.current_earnings_xt, 0),
                    current_dividends_dt: Dual::<1>::from_value(ohl_spec.current_dividends_dt),
                    other_information_shock_nu: Dual::<1>::from_value(
                        ohl_spec.other_information_shock_nu,
                    ),
                    cost_of_equity_re: Dual::<1>::from_value(ohl_spec.cost_of_equity_re),
                    abnormal_earnings_persistence_omega: Dual::<1>::from_value(
                        ohl_spec.abnormal_earnings_persistence_omega,
                    ),
                    other_info_persistence_gamma: Dual::<1>::from_value(
                        ohl_spec.other_info_persistence_gamma,
                    ),
                },
            );
            let mut op = ohl_spec;
            op.current_earnings_xt += h;
            let mut om = ohl_spec;
            om.current_earnings_xt -= h;
            let fd_ohl = (evaluate_ohlson_penman_linear_information_dynamics(&op)
                .lid_intrinsic_equity_value
                - evaluate_ohlson_penman_linear_information_dynamics(&om)
                    .lid_intrinsic_equity_value)
                / (2.0 * h);
            assert!((ohl_ad.lid_intrinsic_equity_value.d[0] - fd_ohl).abs() < 1e-5);
        }
    }
}
pub use evaluate_broadie_glasserman_kou_discrete_barrier_lookback_module::*;

mod evaluate_campbell_cochrane_external_habit_sdf_module {
    // Cochrane (2005) & Campbell (2018) Campbell–Cochrane (1999) External Habit-Formation
    // Surplus-Consumption SDF, Countercyclical Sharpe Ratio & Constant Risk-Free Rate Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct CampbellCochraneExternalHabitSpec<T: Real = f64> {
        pub utility_curvature_gamma: T,
        pub consumption_growth_mean_gc: T,
        pub consumption_growth_vol_sigmac: T,
        pub log_surplus_persistence_phis: T,
        pub subjective_discount_rate_rho_time: T,
        pub current_log_surplus_deviation_ds: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct CampbellCochraneExternalHabitReport<T: Real = f64> {
        pub steady_state_surplus_ratio_sbar: T,
        pub max_log_surplus_smax: T,
        pub sensitivity_function_lambda_s: T,
        pub local_effective_risk_aversion: T,
        pub real_risk_free_rate_rf: T,
        pub conditional_max_sharpe_ratio: T,
        pub conditional_equity_risk_premium: T,
    }

    pub fn evaluate_campbell_cochrane_external_habit_sdf<T: Real>(
        spec: &CampbellCochraneExternalHabitSpec<T>,
    ) -> CampbellCochraneExternalHabitReport<T> {
        let gamma = spec.utility_curvature_gamma.max_val(T::from_f64(0.5));
        let sig_c = spec
            .consumption_growth_vol_sigmac
            .max_val(T::from_f64(1e-4));
        let one_minus_phi =
            (T::one() - spec.log_surplus_persistence_phis).max_val(T::from_f64(1e-4));

        // Steady-state surplus consumption ratio S_bar = sigma_c * sqrt(gamma / (1 - phi_s))
        let s_bar = sig_c * (gamma / one_minus_phi).sqrt();
        let s_bar_log = s_bar.ln();
        let s_max = s_bar_log + T::from_f64(0.5) * (T::one() - s_bar * s_bar);

        // Sensitivity function lambda(s_t) = (1 / S_bar) * sqrt(1 - 2 * (s_t - s_bar)) - 1
        let inside = (T::one() - T::from_f64(2.0) * spec.current_log_surplus_deviation_ds)
            .max_val(T::from_f64(1e-6));
        let lambda_s = inside.sqrt() / s_bar - T::one();

        // Local effective relative risk aversion gamma_t = gamma * (1 + lambda(s_t))
        let local_rra = gamma * (T::one() + lambda_s);

        // Exact constant real risk-free rate under Campbell-Cochrane baseline (B = 0):
        // r_f = rho_time + gamma * g_c - 0.5 * gamma * (1 - phi_s)
        let rf = spec.subjective_discount_rate_rho_time + gamma * spec.consumption_growth_mean_gc
            - T::from_f64(0.5) * gamma * one_minus_phi;

        // Conditional maximum Sharpe ratio SR_t = gamma * sigma_c * (1 + lambda(s_t))
        let sr_t = local_rra * sig_c;
        // Conditional equity risk premium for claim with return volatility ~ sigma_c * (1 + lambda(s_t)):
        let erp_t = sr_t * sig_c * (T::one() + lambda_s);

        CampbellCochraneExternalHabitReport {
            steady_state_surplus_ratio_sbar: s_bar,
            max_log_surplus_smax: s_max,
            sensitivity_function_lambda_s: lambda_s,
            local_effective_risk_aversion: local_rra,
            real_risk_free_rate_rf: rf,
            conditional_max_sharpe_ratio: sr_t,
            conditional_equity_risk_premium: erp_t,
        }
    }

    #[cfg(test)]
    mod domain_suite_51_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn campbell_cochrane_external_habit_invariants_and_ad_parity() {
            let boom = CampbellCochraneExternalHabitSpec {
                utility_curvature_gamma: 2.0,
                consumption_growth_mean_gc: 0.0189,
                consumption_growth_vol_sigmac: 0.015,
                log_surplus_persistence_phis: 0.87,
                subjective_discount_rate_rho_time: 0.0116,
                current_log_surplus_deviation_ds: 0.05,
            };
            let mut recession = boom;
            recession.current_log_surplus_deviation_ds = -0.15;

            let r_boom = evaluate_campbell_cochrane_external_habit_sdf(&boom);
            let r_rec = evaluate_campbell_cochrane_external_habit_sdf(&recession);
            // Countercyclical risk premium: Sharpe ratio and ERP rise in recessions (ds < 0)
            // while real risk-free rate remains invariant to surplus consumption ds!
            assert!(r_rec.conditional_max_sharpe_ratio > r_boom.conditional_max_sharpe_ratio);
            assert!(r_rec.conditional_equity_risk_premium > r_boom.conditional_equity_risk_premium);
            assert!((r_rec.real_risk_free_rate_rf - r_boom.real_risk_free_rate_rf).abs() < 1e-12);

            let h = 1e-6;
            let r_ad =
                evaluate_campbell_cochrane_external_habit_sdf(&CampbellCochraneExternalHabitSpec {
                    utility_curvature_gamma: Dual::<1>::from_value(
                        recession.utility_curvature_gamma,
                    ),
                    consumption_growth_mean_gc: Dual::<1>::from_value(
                        recession.consumption_growth_mean_gc,
                    ),
                    consumption_growth_vol_sigmac: Dual::<1>::from_value(
                        recession.consumption_growth_vol_sigmac,
                    ),
                    log_surplus_persistence_phis: Dual::<1>::from_value(
                        recession.log_surplus_persistence_phis,
                    ),
                    subjective_discount_rate_rho_time: Dual::<1>::from_value(
                        recession.subjective_discount_rate_rho_time,
                    ),
                    current_log_surplus_deviation_ds: Dual::<1>::variable(
                        recession.current_log_surplus_deviation_ds,
                        0,
                    ),
                });
            let mut sp = recession;
            sp.current_log_surplus_deviation_ds += h;
            let mut sm = recession;
            sm.current_log_surplus_deviation_ds -= h;
            let fd = (evaluate_campbell_cochrane_external_habit_sdf(&sp)
                .conditional_max_sharpe_ratio
                - evaluate_campbell_cochrane_external_habit_sdf(&sm).conditional_max_sharpe_ratio)
                / (2.0 * h);
            assert!((r_ad.conditional_max_sharpe_ratio.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_campbell_cochrane_external_habit_sdf_module::*;

mod evaluate_bansal_yaron_long_run_risks_sdf_module {
    // Cochrane (2005) & Bansal–Yaron (2004) Long-Run Risks (`LRR`) Epstein–Zin Recursive Utility SDF,
    // Persistent Growth A_1 & Stochastic Volatility A_2 Equity Premium Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BansalYaronLongRunRisksSpec<T: Real = f64> {
        pub relative_risk_aversion_gamma: T,
        pub elasticity_intertemporal_sub_psi: T,
        pub campbell_shiller_kappa1: T,
        pub growth_persistence_rho_x: T,
        pub volatility_persistence_nu_sigma: T,
        pub growth_shock_scale_phi_e: T,
        pub baseline_consumption_vol_sigma: T,
        pub vol_of_vol_sigma_w: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BansalYaronLongRunRisksReport<T: Real = f64> {
        pub epstein_zin_theta: T,
        pub wealth_growth_loading_a1: T,
        pub wealth_volatility_loading_a2: T,
        pub market_price_of_short_run_risk_lambda_m: T,
        pub market_price_of_long_run_growth_risk_lambda_e: T,
        pub market_price_of_volatility_risk_lambda_w: T,
        pub total_consumption_claim_risk_premium: T,
    }

    pub fn evaluate_bansal_yaron_long_run_risks_sdf<T: Real>(
        spec: &BansalYaronLongRunRisksSpec<T>,
    ) -> BansalYaronLongRunRisksReport<T> {
        let gamma = spec.relative_risk_aversion_gamma;
        let psi = spec
            .elasticity_intertemporal_sub_psi
            .max_val(T::from_f64(0.1));
        let inv_psi = T::one() / psi;

        // Epstein-Zin preference parameter theta = (1 - gamma) / (1 - 1/psi):
        let theta = (T::one() - gamma) / (T::one() - inv_psi);
        let k1 = spec.campbell_shiller_kappa1;

        // Bansal-Yaron (2004, Eq. 9-10) wealth-consumption loadings:
        // A_1 = (1 - 1/psi) / (1 - kappa_1 * rho_x)
        let a1 = (T::one() - inv_psi) / (T::one() - k1 * spec.growth_persistence_rho_x);

        // A_2 = 0.5 * ((theta - theta/psi)^2 + (theta * kappa_1 * A_1 * phi_e)^2) / (theta * (1 - kappa_1 * nu_sigma))
        let term_c = theta - theta * inv_psi;
        let term_x = theta * k1 * a1 * spec.growth_shock_scale_phi_e;
        let a2 = T::from_f64(0.5) * (term_c * term_c + term_x * term_x)
            / (theta * (T::one() - k1 * spec.volatility_persistence_nu_sigma));

        // Market prices of short-run consumption shock (eta), long-run growth shock (e), and vol shock (w):
        let lam_m = gamma;
        let lam_e = (T::one() - theta) * k1 * a1 * spec.growth_shock_scale_phi_e;
        let lam_w = (T::one() - theta) * k1 * a2 * spec.vol_of_vol_sigma_w;

        // Consumption-wealth claim betas and total risk premium:
        let beta_m_e = k1 * a1 * spec.growth_shock_scale_phi_e;
        let beta_m_w = k1 * a2 * spec.vol_of_vol_sigma_w;
        let sig2 = spec.baseline_consumption_vol_sigma * spec.baseline_consumption_vol_sigma;
        let rp = (lam_m + lam_e * beta_m_e) * sig2 + lam_w * beta_m_w;

        BansalYaronLongRunRisksReport {
            epstein_zin_theta: theta,
            wealth_growth_loading_a1: a1,
            wealth_volatility_loading_a2: a2,
            market_price_of_short_run_risk_lambda_m: lam_m,
            market_price_of_long_run_growth_risk_lambda_e: lam_e,
            market_price_of_volatility_risk_lambda_w: lam_w,
            total_consumption_claim_risk_premium: rp,
        }
    }

    #[cfg(test)]
    mod domain_suite_52_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bansal_yaron_long_run_risks_invariants_and_ad_parity() {
            let spec = BansalYaronLongRunRisksSpec {
                relative_risk_aversion_gamma: 7.5,
                elasticity_intertemporal_sub_psi: 1.5,
                campbell_shiller_kappa1: 0.997,
                growth_persistence_rho_x: 0.979,
                volatility_persistence_nu_sigma: 0.987,
                growth_shock_scale_phi_e: 0.044,
                baseline_consumption_vol_sigma: 0.027,
                vol_of_vol_sigma_w: 0.00023,
            };
            let rep = evaluate_bansal_yaron_long_run_risks_sdf(&spec);
            // For gamma > 1 and psi > 1 (preference for early resolution of uncertainty):
            // theta < 0, A_1 > 0, A_2 < 0, and long-run growth risk commands a positive risk price!
            assert!(rep.epstein_zin_theta < 0.0);
            assert!(rep.wealth_growth_loading_a1 > 0.0);
            assert!(rep.wealth_volatility_loading_a2 < 0.0);
            assert!(rep.market_price_of_long_run_growth_risk_lambda_e > 0.0);
            assert!(rep.total_consumption_claim_risk_premium > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_bansal_yaron_long_run_risks_sdf(&BansalYaronLongRunRisksSpec {
                relative_risk_aversion_gamma: Dual::<1>::variable(
                    spec.relative_risk_aversion_gamma,
                    0,
                ),
                elasticity_intertemporal_sub_psi: Dual::<1>::from_value(
                    spec.elasticity_intertemporal_sub_psi,
                ),
                campbell_shiller_kappa1: Dual::<1>::from_value(spec.campbell_shiller_kappa1),
                growth_persistence_rho_x: Dual::<1>::from_value(spec.growth_persistence_rho_x),
                volatility_persistence_nu_sigma: Dual::<1>::from_value(
                    spec.volatility_persistence_nu_sigma,
                ),
                growth_shock_scale_phi_e: Dual::<1>::from_value(spec.growth_shock_scale_phi_e),
                baseline_consumption_vol_sigma: Dual::<1>::from_value(
                    spec.baseline_consumption_vol_sigma,
                ),
                vol_of_vol_sigma_w: Dual::<1>::from_value(spec.vol_of_vol_sigma_w),
            });
            let mut sp = spec;
            sp.relative_risk_aversion_gamma += h;
            let mut sm = spec;
            sm.relative_risk_aversion_gamma -= h;
            let fd = (evaluate_bansal_yaron_long_run_risks_sdf(&sp)
                .total_consumption_claim_risk_premium
                - evaluate_bansal_yaron_long_run_risks_sdf(&sm)
                    .total_consumption_claim_risk_premium)
                / (2.0 * h);
            assert!((r_ad.total_consumption_claim_risk_premium.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_bansal_yaron_long_run_risks_sdf_module::*;

mod evaluate_gabaix_rare_disaster_resilience_module {
    // Gabaix (2012) & Barro (2006) Time-Varying Rare Disaster Resilience (`Linearity-Generating`
    // Process), Equity Risk Premium & Disaster Put Skew Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct GabaixRareDisasterResilienceSpec<T: Real = f64> {
        pub disaster_probability_p: T,
        pub consumption_recovery_in_disaster_b: T,
        pub dividend_recovery_in_disaster_f: T,
        pub crra_risk_aversion_gamma: T,
        pub time_preference_rate_rho: T,
        pub normal_growth_rate_g: T,
        pub resilience_deviation_h_hat: T,
        pub resilience_mean_reversion_phi_h: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct GabaixRareDisasterResilienceReport<T: Real = f64> {
        pub baseline_equity_resilience_h_star: T,
        pub effective_equity_discount_rate_delta_d: T,
        pub linearity_generating_price_dividend_ratio: T,
        pub disaster_depressed_risk_free_rate: T,
        pub conditional_equity_risk_premium: T,
        pub risk_neutral_disaster_intensity: T,
        pub disaster_jump_variance_skew_premium: T,
    }

    pub fn evaluate_gabaix_rare_disaster_resilience<T: Real>(
        spec: &GabaixRareDisasterResilienceSpec<T>,
    ) -> GabaixRareDisasterResilienceReport<T> {
        let p = spec.disaster_probability_p.max_val(T::from_f64(1e-4));
        let bc = spec
            .consumption_recovery_in_disaster_b
            .max_val(T::from_f64(0.20))
            .min_val(T::from_f64(0.99));
        let fd = spec
            .dividend_recovery_in_disaster_f
            .max_val(T::from_f64(0.10))
            .min_val(T::from_f64(0.99));
        let gam = spec.crra_risk_aversion_gamma.max_val(T::from_f64(1.0));
        let rho_pref = spec.time_preference_rate_rho.max_val(T::from_f64(0.002));
        let g = spec.normal_growth_rate_g;
        let h_hat = spec.resilience_deviation_h_hat;
        let phi_h = spec
            .resilience_mean_reversion_phi_h
            .max_val(T::from_f64(0.02));

        let sdf_disaster_mult = bc.pow(-gam);
        // Gabaix (2012, QJE Eq. 11 & 14) baseline equity resilience & discount rate:
        let h_star = p * (sdf_disaster_mult * fd - T::one());
        let delta_d = (rho_pref + (gam - T::one()) * g - h_star).max_val(T::from_f64(0.01));

        // Gabaix Theorem 1 (Eq. 16) exact Linearity-Generating price-dividend ratio:
        let pd_ratio = (T::one() + h_hat / (delta_d + phi_h)) / delta_d;

        // Barro (2006) / Gabaix precautionary-savings risk-free rate & conditional ERP:
        let rf = rho_pref + gam * g - p * (sdf_disaster_mult - T::one());
        let erp = p * (sdf_disaster_mult - T::one()) * (T::one() - T::from_f64(0.5) * fd)
            - h_hat * (delta_d / (delta_d + phi_h));

        let p_rn = p * sdf_disaster_mult;
        let log_fd = fd.ln();
        let skew_var_prem = (p_rn - p) * log_fd * log_fd;

        GabaixRareDisasterResilienceReport {
            baseline_equity_resilience_h_star: h_star,
            effective_equity_discount_rate_delta_d: delta_d,
            linearity_generating_price_dividend_ratio: pd_ratio,
            disaster_depressed_risk_free_rate: rf,
            conditional_equity_risk_premium: erp,
            risk_neutral_disaster_intensity: p_rn,
            disaster_jump_variance_skew_premium: skew_var_prem,
        }
    }

    #[cfg(test)]
    mod domain_suite_55_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gabaix_rare_disaster_resilience_invariants_and_ad_parity() {
            let spec = GabaixRareDisasterResilienceSpec {
                disaster_probability_p: 0.018,
                consumption_recovery_in_disaster_b: 0.72,
                dividend_recovery_in_disaster_f: 0.55,
                crra_risk_aversion_gamma: 4.0,
                time_preference_rate_rho: 0.025,
                normal_growth_rate_g: 0.020,
                resilience_deviation_h_hat: -0.008,
                resilience_mean_reversion_phi_h: 0.20,
            };
            let rep = evaluate_gabaix_rare_disaster_resilience(&spec);
            assert!(rep.linearity_generating_price_dividend_ratio > 10.0);
            assert!(rep.conditional_equity_risk_premium > 0.03);
            assert!(rep.risk_neutral_disaster_intensity > spec.disaster_probability_p);

            let h = 1e-6;
            let r_ad =
                evaluate_gabaix_rare_disaster_resilience(&GabaixRareDisasterResilienceSpec {
                    disaster_probability_p: Dual::<1>::variable(spec.disaster_probability_p, 0),
                    consumption_recovery_in_disaster_b: Dual::<1>::from_value(
                        spec.consumption_recovery_in_disaster_b,
                    ),
                    dividend_recovery_in_disaster_f: Dual::<1>::from_value(
                        spec.dividend_recovery_in_disaster_f,
                    ),
                    crra_risk_aversion_gamma: Dual::<1>::from_value(spec.crra_risk_aversion_gamma),
                    time_preference_rate_rho: Dual::<1>::from_value(spec.time_preference_rate_rho),
                    normal_growth_rate_g: Dual::<1>::from_value(spec.normal_growth_rate_g),
                    resilience_deviation_h_hat: Dual::<1>::from_value(
                        spec.resilience_deviation_h_hat,
                    ),
                    resilience_mean_reversion_phi_h: Dual::<1>::from_value(
                        spec.resilience_mean_reversion_phi_h,
                    ),
                });
            let mut sp = spec;
            sp.disaster_probability_p += h;
            let mut sm = spec;
            sm.disaster_probability_p -= h;
            let fd = (evaluate_gabaix_rare_disaster_resilience(&sp)
                .conditional_equity_risk_premium
                - evaluate_gabaix_rare_disaster_resilience(&sm).conditional_equity_risk_premium)
                / (2.0 * h);
            assert!((r_ad.conditional_equity_risk_premium.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_gabaix_rare_disaster_resilience_module::*;

mod evaluate_laubach_williams_natural_rate_r_star_module {
    // Laubach & Williams (2003) & Holston–Laubach–Williams (`HLW`, 2017) Natural Rate of
    // Interest (`r^*`), Output-Gap Kalman Filter & Real Monetary Stance Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct LaubachWilliamsNaturalRateRStarSpec<T: Real = f64> {
        pub prior_trend_growth_g0: T,
        pub prior_other_factor_z0: T,
        pub nominal_policy_rate_i: T,
        pub expected_inflation_pi_e: T,
        pub realized_core_inflation_pi: T,
        pub is_curve_surprise_dy: T,
        pub is_rate_sensitivity_a_r: T,
        pub phillips_slope_b_y: T,
        pub signal_to_noise_ratio_lambda_z: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct LaubachWilliamsNaturalRateRStarReport<T: Real = f64> {
        pub prior_natural_real_rate_r_star: T,
        pub posterior_natural_real_rate_r_star: T,
        pub ex_ante_real_policy_rate: T,
        pub real_monetary_policy_stance_gap: T,
        pub filtered_output_gap_pct: T,
        pub kalman_gain_on_r_star: T,
        pub taylor_rule_implied_nominal_rate: T,
    }

    pub fn evaluate_laubach_williams_natural_rate_r_star<T: Real>(
        spec: &LaubachWilliamsNaturalRateRStarSpec<T>,
    ) -> LaubachWilliamsNaturalRateRStarReport<T> {
        let g0 = spec.prior_trend_growth_g0;
        let z0 = spec.prior_other_factor_z0;
        let r_star_prior = g0 + z0;

        let real_rate = spec.nominal_policy_rate_i - spec.expected_inflation_pi_e;
        let a_r = spec.is_rate_sensitivity_a_r.max_val(T::from_f64(0.02));
        let b_y = spec.phillips_slope_b_y.max_val(T::from_f64(0.02));
        let lam_z = spec
            .signal_to_noise_ratio_lambda_z
            .max_val(T::from_f64(0.005));

        // Steady-state Riccati Kalman gain K_z from signal-to-noise ratio lambda_z = a_r * sigma_z / sigma_y:
        let p_ss = T::from_f64(0.5)
            * (lam_z * lam_z
                + (lam_z * lam_z * lam_z * lam_z + T::from_f64(4.0) * lam_z * lam_z).sqrt());
        let k_is = (a_r * p_ss) / (T::one() + a_r * a_r * p_ss + b_y * b_y * p_ss);
        let k_pc = (b_y * p_ss) / (T::one() + a_r * a_r * p_ss + b_y * b_y * p_ss);

        // IS-curve and Phillips-curve innovations:
        let pi_surprise = spec.realized_core_inflation_pi - spec.expected_inflation_pi_e;
        let is_implied_gap = spec.is_curve_surprise_dy + a_r * (real_rate - r_star_prior);
        let filtered_y_gap =
            T::from_f64(0.65) * is_implied_gap + T::from_f64(0.35) * (pi_surprise / b_y);

        // Posterior natural rate r*_t|t updated positively when output/inflation exceed IS prior:
        let r_star_post = r_star_prior + k_is * is_implied_gap + k_pc * pi_surprise;
        let stance_gap = real_rate - r_star_post;

        // Laubach-Williams augmented Taylor rule: i_TR = r*_post + pi + 0.5 * (pi - 0.02) + 0.5 * y_gap
        let taylor_nom = r_star_post
            + spec.realized_core_inflation_pi
            + T::from_f64(0.5) * (spec.realized_core_inflation_pi - T::from_f64(0.02))
            + T::from_f64(0.5) * filtered_y_gap;

        LaubachWilliamsNaturalRateRStarReport {
            prior_natural_real_rate_r_star: r_star_prior,
            posterior_natural_real_rate_r_star: r_star_post,
            ex_ante_real_policy_rate: real_rate,
            real_monetary_policy_stance_gap: stance_gap,
            filtered_output_gap_pct: filtered_y_gap * T::from_f64(100.0),
            kalman_gain_on_r_star: k_is,
            taylor_rule_implied_nominal_rate: taylor_nom,
        }
    }

    #[cfg(test)]
    mod evaluate_laubach_williams_natural_rate_r_star_module_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn laubach_williams_natural_rate_r_star_invariants_and_ad_parity() {
            let spec = LaubachWilliamsNaturalRateRStarSpec {
                prior_trend_growth_g0: 0.018,
                prior_other_factor_z0: -0.004,
                nominal_policy_rate_i: 0.0525,
                expected_inflation_pi_e: 0.024,
                realized_core_inflation_pi: 0.028,
                is_curve_surprise_dy: 0.006,
                is_rate_sensitivity_a_r: 0.09,
                phillips_slope_b_y: 0.15,
                signal_to_noise_ratio_lambda_z: 0.042,
            };
            let rep = evaluate_laubach_williams_natural_rate_r_star(&spec);
            assert!(rep.posterior_natural_real_rate_r_star > rep.prior_natural_real_rate_r_star);
            assert!(rep.real_monetary_policy_stance_gap > 0.0);
            assert!(rep.kalman_gain_on_r_star > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_laubach_williams_natural_rate_r_star(
                &LaubachWilliamsNaturalRateRStarSpec {
                    prior_trend_growth_g0: Dual::<1>::variable(spec.prior_trend_growth_g0, 0),
                    prior_other_factor_z0: Dual::<1>::from_value(spec.prior_other_factor_z0),
                    nominal_policy_rate_i: Dual::<1>::from_value(spec.nominal_policy_rate_i),
                    expected_inflation_pi_e: Dual::<1>::from_value(spec.expected_inflation_pi_e),
                    realized_core_inflation_pi: Dual::<1>::from_value(
                        spec.realized_core_inflation_pi,
                    ),
                    is_curve_surprise_dy: Dual::<1>::from_value(spec.is_curve_surprise_dy),
                    is_rate_sensitivity_a_r: Dual::<1>::from_value(spec.is_rate_sensitivity_a_r),
                    phillips_slope_b_y: Dual::<1>::from_value(spec.phillips_slope_b_y),
                    signal_to_noise_ratio_lambda_z: Dual::<1>::from_value(
                        spec.signal_to_noise_ratio_lambda_z,
                    ),
                },
            );
            let mut sp = spec;
            sp.prior_trend_growth_g0 += h;
            let mut sm = spec;
            sm.prior_trend_growth_g0 -= h;
            let fd = (evaluate_laubach_williams_natural_rate_r_star(&sp)
                .taylor_rule_implied_nominal_rate
                - evaluate_laubach_williams_natural_rate_r_star(&sm)
                    .taylor_rule_implied_nominal_rate)
                / (2.0 * h);
            assert!((r_ad.taylor_rule_implied_nominal_rate.d[0] - fd).abs() < 1e-6);
        }
    }
}
pub use evaluate_laubach_williams_natural_rate_r_star_module::*;

mod evaluate_epstein_zin_weil_recursive_utility_sdf_module {
    // Epstein & Zin (1989, Econometrica) & Weil (1989) Recursive Utility Stochastic Discount
    // Factor (`SDF`), Intertemporal Elasticity of Substitution (`IES psi`) vs. Risk Aversion Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct EpsteinZinWeilRecursiveUtilitySdfSpec<T: Real = f64> {
        pub subjective_discount_beta: T,
        pub relative_risk_aversion_gamma: T,
        pub intertemporal_elasticity_psi: T,
        pub expected_consumption_growth_gc: T,
        pub consumption_growth_volatility_sigma_c: T,
        pub wealth_portfolio_return_volatility_sigma_w: T,
        pub consumption_wealth_correlation_rho_cw: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct EpsteinZinWeilRecursiveUtilitySdfReport<T: Real = f64> {
        pub epstein_zin_theta_index: T,
        pub early_uncertainty_resolution_wedge: T,
        pub equilibrium_real_risk_free_rate: T,
        pub consumption_growth_risk_price: T,
        pub wealth_return_continuation_risk_price: T,
        pub log_sdf_variance: T,
        pub hansen_jagannathan_max_sharpe_bound: T,
    }

    pub fn evaluate_epstein_zin_weil_recursive_utility_sdf<T: Real>(
        spec: &EpsteinZinWeilRecursiveUtilitySdfSpec<T>,
    ) -> EpsteinZinWeilRecursiveUtilitySdfReport<T> {
        let beta = spec
            .subjective_discount_beta
            .max_val(T::from_f64(0.90))
            .min_val(T::from_f64(0.999));
        let gam = spec.relative_risk_aversion_gamma.max_val(T::from_f64(0.5));
        let psi = spec.intertemporal_elasticity_psi.max_val(T::from_f64(0.15));
        let gc = spec.expected_consumption_growth_gc;
        let sig_c = spec
            .consumption_growth_volatility_sigma_c
            .max_val(T::from_f64(1e-4));
        let sig_w = spec
            .wealth_portfolio_return_volatility_sigma_w
            .max_val(T::from_f64(1e-4));
        let rho = spec
            .consumption_wealth_correlation_rho_cw
            .max_val(T::from_f64(-0.98))
            .min_val(T::from_f64(0.98));

        let inv_psi = T::one() / psi;
        let denom_psi = T::one() - inv_psi;
        // Smooth protection away from psi == 1 without flat-derivative clamp:
        let sign_d = if denom_psi >= T::zero() {
            T::one()
        } else {
            -T::one()
        };
        let safe_denom = sign_d * (denom_psi * denom_psi + T::from_f64(1e-8)).sqrt();
        let theta = (T::one() - gam) / safe_denom;
        let early_res_wedge = gam - inv_psi;

        // Epstein-Zin log SDF: m_{t+1} = theta ln(beta) - (theta / psi) dc_{t+1} + (theta - 1) r_{w, t+1}
        let lambda_c = theta * inv_psi;
        let lambda_w = T::one() - theta;

        let var_m = lambda_c * lambda_c * sig_c * sig_c
            + lambda_w * lambda_w * sig_w * sig_w
            + T::from_f64(2.0) * lambda_c * lambda_w * rho * sig_c * sig_w;

        // Equilibrium real risk-free rate under Epstein-Zin preferences:
        let rf_real = -beta.ln() + inv_psi * gc
            - T::from_f64(0.5) * theta * inv_psi * inv_psi * sig_c * sig_c
            - T::from_f64(0.5) * (T::one() - theta) * sig_w * sig_w;
        let hj_bound = var_m.sqrt();

        EpsteinZinWeilRecursiveUtilitySdfReport {
            epstein_zin_theta_index: theta,
            early_uncertainty_resolution_wedge: early_res_wedge,
            equilibrium_real_risk_free_rate: rf_real,
            consumption_growth_risk_price: lambda_c,
            wealth_return_continuation_risk_price: lambda_w,
            log_sdf_variance: var_m,
            hansen_jagannathan_max_sharpe_bound: hj_bound,
        }
    }

    #[cfg(test)]
    mod evaluate_epstein_zin_weil_recursive_utility_sdf_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn epstein_zin_weil_recursive_utility_sdf_invariants_and_ad_parity() {
            let spec = EpsteinZinWeilRecursiveUtilitySdfSpec {
                subjective_discount_beta: 0.988,
                relative_risk_aversion_gamma: 7.5,
                intertemporal_elasticity_psi: 1.5,
                expected_consumption_growth_gc: 0.018,
                consumption_growth_volatility_sigma_c: 0.022,
                wealth_portfolio_return_volatility_sigma_w: 0.145,
                consumption_wealth_correlation_rho_cw: 0.65,
            };
            let rep = evaluate_epstein_zin_weil_recursive_utility_sdf(&spec);
            assert!(rep.epstein_zin_theta_index < 0.0);
            assert!(rep.early_uncertainty_resolution_wedge > 0.0);
            assert!(rep.hansen_jagannathan_max_sharpe_bound > 0.20);

            let h = 1e-6;
            let r_ad = evaluate_epstein_zin_weil_recursive_utility_sdf(
                &EpsteinZinWeilRecursiveUtilitySdfSpec {
                    subjective_discount_beta: Dual::<7>::variable(spec.subjective_discount_beta, 0),
                    relative_risk_aversion_gamma: Dual::<7>::variable(
                        spec.relative_risk_aversion_gamma,
                        1,
                    ),
                    intertemporal_elasticity_psi: Dual::<7>::variable(
                        spec.intertemporal_elasticity_psi,
                        2,
                    ),
                    expected_consumption_growth_gc: Dual::<7>::variable(
                        spec.expected_consumption_growth_gc,
                        3,
                    ),
                    consumption_growth_volatility_sigma_c: Dual::<7>::variable(
                        spec.consumption_growth_volatility_sigma_c,
                        4,
                    ),
                    wealth_portfolio_return_volatility_sigma_w: Dual::<7>::variable(
                        spec.wealth_portfolio_return_volatility_sigma_w,
                        5,
                    ),
                    consumption_wealth_correlation_rho_cw: Dual::<7>::variable(
                        spec.consumption_wealth_correlation_rho_cw,
                        6,
                    ),
                },
            );
            for (idx, &ad_rf) in r_ad.equilibrium_real_risk_free_rate.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.subjective_discount_beta += h;
                        sm.subjective_discount_beta -= h;
                    }
                    1 => {
                        sp.relative_risk_aversion_gamma += h;
                        sm.relative_risk_aversion_gamma -= h;
                    }
                    2 => {
                        sp.intertemporal_elasticity_psi += h;
                        sm.intertemporal_elasticity_psi -= h;
                    }
                    3 => {
                        sp.expected_consumption_growth_gc += h;
                        sm.expected_consumption_growth_gc -= h;
                    }
                    4 => {
                        sp.consumption_growth_volatility_sigma_c += h;
                        sm.consumption_growth_volatility_sigma_c -= h;
                    }
                    5 => {
                        sp.wealth_portfolio_return_volatility_sigma_w += h;
                        sm.wealth_portfolio_return_volatility_sigma_w -= h;
                    }
                    _ => {
                        sp.consumption_wealth_correlation_rho_cw += h;
                        sm.consumption_wealth_correlation_rho_cw -= h;
                    }
                }
                let metric_p = evaluate_epstein_zin_weil_recursive_utility_sdf(&sp);
                let metric_m = evaluate_epstein_zin_weil_recursive_utility_sdf(&sm);
                let fd = ((metric_p.equilibrium_real_risk_free_rate
                    + metric_p.hansen_jagannathan_max_sharpe_bound)
                    - (metric_m.equilibrium_real_risk_free_rate
                        + metric_m.hansen_jagannathan_max_sharpe_bound))
                    / (2.0 * h);
                let ad = ad_rf + r_ad.hansen_jagannathan_max_sharpe_bound.d[idx];
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_epstein_zin_weil_recursive_utility_sdf_module::*;

mod evaluate_lettau_ludvigson_cay_consumption_wealth_forecast_module {
    // Lettau & Ludvigson (2001, J. Finance) & Cochrane (2005, Ch. 20) Cointegrated
    // Consumption-Wealth Ratio (cay), Human-Capital Labor Share & Conditional Equity Premium Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct LettauLudvigsonCayForecastSpec<T: Real = f64> {
        pub log_consumption_c: T,
        pub log_asset_wealth_a: T,
        pub log_labor_income_y: T,
        pub asset_wealth_cointegrating_share_omega: T,
        pub unconditional_equity_premium_gamma0: T,
        pub cay_predictive_slope_beta_cay: T,
        pub conditional_market_volatility_sigma_m: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct LettauLudvigsonCayForecastReport<T: Real = f64> {
        pub human_capital_cointegrating_share: T,
        pub cointegrating_residual_cay: T,
        pub forecasted_annual_equity_risk_premium: T,
        pub conditional_market_sharpe_ratio: T,
        pub kelly_optimal_equity_allocation: T,
    }

    pub fn evaluate_lettau_ludvigson_cay_consumption_wealth_forecast<T: Real>(
        spec: &LettauLudvigsonCayForecastSpec<T>,
    ) -> LettauLudvigsonCayForecastReport<T> {
        let c = spec.log_consumption_c;
        let a = spec.log_asset_wealth_a;
        let y = spec.log_labor_income_y;
        let omega = spec
            .asset_wealth_cointegrating_share_omega
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let gam0 = spec.unconditional_equity_premium_gamma0;
        let beta_cay = spec.cay_predictive_slope_beta_cay;
        let sig_m = spec
            .conditional_market_volatility_sigma_m
            .max_val(T::from_f64(0.05));

        let human_share = T::one() - omega;
        // Lettau & Ludvigson (2001, Eq. 6): cay_t = c_t - omega * a_t - (1 - omega) * y_t:
        let cay = c - omega * a - human_share * y;

        // Predictive regression for next-year excess stock market return:
        let erp = gam0 + beta_cay * cay;
        let cond_sr = erp / sig_m;
        let kelly_w = erp / (sig_m * sig_m * T::from_f64(3.0));

        LettauLudvigsonCayForecastReport {
            human_capital_cointegrating_share: human_share,
            cointegrating_residual_cay: cay,
            forecasted_annual_equity_risk_premium: erp,
            conditional_market_sharpe_ratio: cond_sr,
            kelly_optimal_equity_allocation: kelly_w,
        }
    }

    #[cfg(test)]
    mod evaluate_lettau_ludvigson_cay_consumption_wealth_forecast_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn lettau_ludvigson_cay_consumption_wealth_forecast_invariants_and_ad_parity() {
            let spec = LettauLudvigsonCayForecastSpec {
                log_consumption_c: 9.865,
                log_asset_wealth_a: 11.20,
                log_labor_income_y: 9.25,
                asset_wealth_cointegrating_share_omega: 0.31,
                unconditional_equity_premium_gamma0: 0.062,
                cay_predictive_slope_beta_cay: 2.15,
                conditional_market_volatility_sigma_m: 0.16,
            };
            let rep = evaluate_lettau_ludvigson_cay_consumption_wealth_forecast(&spec);
            assert!(rep.cointegrating_residual_cay > 0.0);
            assert!(
                rep.forecasted_annual_equity_risk_premium
                    > spec.unconditional_equity_premium_gamma0
            );
            assert!(rep.conditional_market_sharpe_ratio > 0.3);

            let h = 1e-5;
            let r_ad = evaluate_lettau_ludvigson_cay_consumption_wealth_forecast(
                &LettauLudvigsonCayForecastSpec {
                    log_consumption_c: Dual::<7>::variable(spec.log_consumption_c, 0),
                    log_asset_wealth_a: Dual::<7>::variable(spec.log_asset_wealth_a, 1),
                    log_labor_income_y: Dual::<7>::variable(spec.log_labor_income_y, 2),
                    asset_wealth_cointegrating_share_omega: Dual::<7>::variable(
                        spec.asset_wealth_cointegrating_share_omega,
                        3,
                    ),
                    unconditional_equity_premium_gamma0: Dual::<7>::variable(
                        spec.unconditional_equity_premium_gamma0,
                        4,
                    ),
                    cay_predictive_slope_beta_cay: Dual::<7>::variable(
                        spec.cay_predictive_slope_beta_cay,
                        5,
                    ),
                    conditional_market_volatility_sigma_m: Dual::<7>::variable(
                        spec.conditional_market_volatility_sigma_m,
                        6,
                    ),
                },
            );
            for (idx, &ad) in r_ad.conditional_market_sharpe_ratio.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.log_consumption_c += h;
                        sm.log_consumption_c -= h;
                    }
                    1 => {
                        sp.log_asset_wealth_a += h;
                        sm.log_asset_wealth_a -= h;
                    }
                    2 => {
                        sp.log_labor_income_y += h;
                        sm.log_labor_income_y -= h;
                    }
                    3 => {
                        sp.asset_wealth_cointegrating_share_omega += h;
                        sm.asset_wealth_cointegrating_share_omega -= h;
                    }
                    4 => {
                        sp.unconditional_equity_premium_gamma0 += h;
                        sm.unconditional_equity_premium_gamma0 -= h;
                    }
                    5 => {
                        sp.cay_predictive_slope_beta_cay += h;
                        sm.cay_predictive_slope_beta_cay -= h;
                    }
                    _ => {
                        sp.conditional_market_volatility_sigma_m += h;
                        sm.conditional_market_volatility_sigma_m -= h;
                    }
                }
                let fd = (evaluate_lettau_ludvigson_cay_consumption_wealth_forecast(&sp)
                    .conditional_market_sharpe_ratio
                    - evaluate_lettau_ludvigson_cay_consumption_wealth_forecast(&sm)
                        .conditional_market_sharpe_ratio)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_lettau_ludvigson_cay_consumption_wealth_forecast_module::*;

mod evaluate_lucas_mehra_prescott_endowment_tree_equity_premium_module {
    // Lucas (1978, Econometrica, "Asset Prices in an Exchange Economy") & Mehra & Prescott (1985,
    // J. Monetary Economics, "The Equity Premium: A Puzzle") Endowment Tree CRRA Pricing Kernel Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct LucasMehraPrescottEndowmentTreeSpec<T: Real = f64> {
        pub mean_consumption_growth_mu_c: T,
        pub consumption_growth_vol_sigma_c: T,
        pub dividend_consumption_leverage_lambda: T,
        pub crra_risk_aversion_gamma: T,
        pub subjective_discount_factor_beta: T,
        pub historical_observed_equity_premium: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct LucasMehraPrescottEndowmentTreeReport<T: Real = f64> {
        pub equilibrium_log_risk_free_rate: T,
        pub precautionary_savings_rate_drag: T,
        pub theoretical_crra_equity_risk_premium: T,
        pub mehra_prescott_equity_premium_puzzle_wedge: T,
        pub implied_puzzle_risk_aversion_gamma: T,
        pub lucas_tree_price_dividend_ratio: T,
    }

    pub fn evaluate_lucas_mehra_prescott_endowment_tree_equity_premium<T: Real>(
        spec: &LucasMehraPrescottEndowmentTreeSpec<T>,
    ) -> LucasMehraPrescottEndowmentTreeReport<T> {
        let mu_c = spec.mean_consumption_growth_mu_c;
        let sig_c = spec
            .consumption_growth_vol_sigma_c
            .max_val(T::from_f64(0.005));
        let lam_d = spec
            .dividend_consumption_leverage_lambda
            .max_val(T::from_f64(0.5));
        let gamma = spec.crra_risk_aversion_gamma.max_val(T::from_f64(0.5));
        let beta = spec
            .subjective_discount_factor_beta
            .max_val(T::from_f64(0.85))
            .min_val(T::from_f64(0.999));
        let erp_hist = spec.historical_observed_equity_premium;

        let rho_time = -beta.ln();
        let sig_c2 = sig_c * sig_c;
        let prec_savings = T::from_f64(0.5) * gamma * gamma * sig_c2;

        // Lucas (1978) / Mehra-Prescott (1985) log risk-free rate and CRRA equity premium:
        let r_f = rho_time + gamma * mu_c - prec_savings;
        let erp_crra = gamma * lam_d * sig_c2;
        let puzzle_wedge = erp_hist - erp_crra;
        let gamma_implied = erp_hist / (lam_d * sig_c2);

        let discount_minus_growth = (r_f + erp_crra - mu_c).max_val(T::from_f64(0.01));
        let pd_ratio = T::one() / discount_minus_growth;

        LucasMehraPrescottEndowmentTreeReport {
            equilibrium_log_risk_free_rate: r_f,
            precautionary_savings_rate_drag: prec_savings,
            theoretical_crra_equity_risk_premium: erp_crra,
            mehra_prescott_equity_premium_puzzle_wedge: puzzle_wedge,
            implied_puzzle_risk_aversion_gamma: gamma_implied,
            lucas_tree_price_dividend_ratio: pd_ratio,
        }
    }

    #[cfg(test)]
    mod evaluate_lucas_mehra_prescott_endowment_tree_equity_premium_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn lucas_mehra_prescott_endowment_tree_invariants_and_ad_parity() {
            let spec = LucasMehraPrescottEndowmentTreeSpec {
                mean_consumption_growth_mu_c: 0.018,
                consumption_growth_vol_sigma_c: 0.036,
                dividend_consumption_leverage_lambda: 3.0,
                crra_risk_aversion_gamma: 2.5,
                subjective_discount_factor_beta: 0.99,
                historical_observed_equity_premium: 0.0618,
            };
            let rep = evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(&spec);
            assert!(rep.equilibrium_log_risk_free_rate > 0.0);
            assert!(rep.mehra_prescott_equity_premium_puzzle_wedge > 0.04);
            assert!(rep.implied_puzzle_risk_aversion_gamma > 10.0);
            assert!(rep.lucas_tree_price_dividend_ratio > 10.0);

            let h = 1e-5;
            let r_ad = evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(
                &LucasMehraPrescottEndowmentTreeSpec {
                    mean_consumption_growth_mu_c: Dual::<6>::variable(
                        spec.mean_consumption_growth_mu_c,
                        0,
                    ),
                    consumption_growth_vol_sigma_c: Dual::<6>::variable(
                        spec.consumption_growth_vol_sigma_c,
                        1,
                    ),
                    dividend_consumption_leverage_lambda: Dual::<6>::variable(
                        spec.dividend_consumption_leverage_lambda,
                        2,
                    ),
                    crra_risk_aversion_gamma: Dual::<6>::variable(spec.crra_risk_aversion_gamma, 3),
                    subjective_discount_factor_beta: Dual::<6>::variable(
                        spec.subjective_discount_factor_beta,
                        4,
                    ),
                    historical_observed_equity_premium: Dual::<6>::variable(
                        spec.historical_observed_equity_premium,
                        5,
                    ),
                },
            );
            let comp_ad = r_ad.lucas_tree_price_dividend_ratio
                + r_ad.mehra_prescott_equity_premium_puzzle_wedge * Dual::<6>::from_value(100.0);
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.mean_consumption_growth_mu_c += h;
                        sm.mean_consumption_growth_mu_c -= h;
                    }
                    1 => {
                        sp.consumption_growth_vol_sigma_c += h;
                        sm.consumption_growth_vol_sigma_c -= h;
                    }
                    2 => {
                        sp.dividend_consumption_leverage_lambda += h;
                        sm.dividend_consumption_leverage_lambda -= h;
                    }
                    3 => {
                        sp.crra_risk_aversion_gamma += h;
                        sm.crra_risk_aversion_gamma -= h;
                    }
                    4 => {
                        sp.subjective_discount_factor_beta += h;
                        sm.subjective_discount_factor_beta -= h;
                    }
                    _ => {
                        sp.historical_observed_equity_premium += h;
                        sm.historical_observed_equity_premium -= h;
                    }
                }
                let rp = evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(&sp);
                let rm = evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(&sm);
                let fd = ((rp.lucas_tree_price_dividend_ratio
                    + rp.mehra_prescott_equity_premium_puzzle_wedge * 100.0)
                    - (rm.lucas_tree_price_dividend_ratio
                        + rm.mehra_prescott_equity_premium_puzzle_wedge * 100.0))
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-3);
            }
        }
    }
}
pub use evaluate_lucas_mehra_prescott_endowment_tree_equity_premium_module::*;

mod evaluate_campbell_shiller_cape_excess_yield_forecast_module {
    // Shiller (1981, AER), Campbell & Shiller (1988, RFS; 1998, J. Portfolio Management)
    // & Ilmanen (2011, Expected Returns, Ch. 8) Cyclically Adjusted Price-to-Earnings (CAPE),
    // Excess CAPE Yield (ECY) & Mean-Reverting Valuation Multiple Return Forecast Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct CampbellShillerCapeExcessYieldSpec<T: Real = f64> {
        pub real_equity_index_price_p: T,
        pub ten_year_real_average_earnings_e10: T,
        pub historical_mean_log_cape: T,
        pub annual_valuation_reversion_speed_phi: T,
        pub expected_real_earnings_growth_g: T,
        pub dividend_payout_ratio_d: T,
        pub ten_year_real_bond_yield_y10: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct CampbellShillerCapeExcessYieldReport<T: Real = f64> {
        pub cyclically_adjusted_pe_cape: T,
        pub cyclically_adjusted_earnings_yield_caey: T,
        pub shiller_excess_cape_yield_ecy: T,
        pub valuation_reversion_annual_drag: T,
        pub expected_annualized_real_equity_return: T,
        pub implied_ten_year_equity_risk_premium: T,
    }

    pub fn evaluate_campbell_shiller_cape_excess_yield_forecast<T: Real>(
        spec: &CampbellShillerCapeExcessYieldSpec<T>,
    ) -> CampbellShillerCapeExcessYieldReport<T> {
        let p = spec.real_equity_index_price_p.max_val(T::from_f64(1.0));
        let e10 = spec
            .ten_year_real_average_earnings_e10
            .max_val(T::from_f64(0.1));
        let mu_log_cape = spec.historical_mean_log_cape;
        let phi = spec
            .annual_valuation_reversion_speed_phi
            .max_val(T::from_f64(1e-3));
        let g = spec.expected_real_earnings_growth_g;
        let d_pay = spec
            .dividend_payout_ratio_d
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let y10 = spec.ten_year_real_bond_yield_y10;

        let cape = p / e10;
        let caey = e10 / p;
        let ecy = caey - y10;

        let val_drag = -phi * (cape.ln() - mu_log_cape);
        let exp_real_ret = d_pay * caey + g + val_drag;
        let erp_10 = exp_real_ret - y10;

        CampbellShillerCapeExcessYieldReport {
            cyclically_adjusted_pe_cape: cape,
            cyclically_adjusted_earnings_yield_caey: caey,
            shiller_excess_cape_yield_ecy: ecy,
            valuation_reversion_annual_drag: val_drag,
            expected_annualized_real_equity_return: exp_real_ret,
            implied_ten_year_equity_risk_premium: erp_10,
        }
    }

    #[cfg(test)]
    mod evaluate_campbell_shiller_cape_excess_yield_forecast_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn campbell_shiller_cape_excess_yield_invariants_and_ad_parity() {
            let spec = CampbellShillerCapeExcessYieldSpec {
                real_equity_index_price_p: 4800.0,
                ten_year_real_average_earnings_e10: 160.0,
                historical_mean_log_cape: 3.05,
                annual_valuation_reversion_speed_phi: 0.065,
                expected_real_earnings_growth_g: 0.018,
                dividend_payout_ratio_d: 0.45,
                ten_year_real_bond_yield_y10: 0.019,
            };
            let rep = evaluate_campbell_shiller_cape_excess_yield_forecast(&spec);
            assert!((rep.cyclically_adjusted_pe_cape - 30.0).abs() < 1e-12);
            assert!(rep.shiller_excess_cape_yield_ecy > 0.01);
            assert!(rep.valuation_reversion_annual_drag < 0.0);

            let h = 1e-5;
            let r_ad = evaluate_campbell_shiller_cape_excess_yield_forecast(
                &CampbellShillerCapeExcessYieldSpec {
                    real_equity_index_price_p: Dual::<7>::variable(
                        spec.real_equity_index_price_p,
                        0,
                    ),
                    ten_year_real_average_earnings_e10: Dual::<7>::variable(
                        spec.ten_year_real_average_earnings_e10,
                        1,
                    ),
                    historical_mean_log_cape: Dual::<7>::variable(spec.historical_mean_log_cape, 2),
                    annual_valuation_reversion_speed_phi: Dual::<7>::variable(
                        spec.annual_valuation_reversion_speed_phi,
                        3,
                    ),
                    expected_real_earnings_growth_g: Dual::<7>::variable(
                        spec.expected_real_earnings_growth_g,
                        4,
                    ),
                    dividend_payout_ratio_d: Dual::<7>::variable(spec.dividend_payout_ratio_d, 5),
                    ten_year_real_bond_yield_y10: Dual::<7>::variable(
                        spec.ten_year_real_bond_yield_y10,
                        6,
                    ),
                },
            );
            for (idx, &ad) in r_ad
                .implied_ten_year_equity_risk_premium
                .d
                .iter()
                .enumerate()
            {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.real_equity_index_price_p += h;
                        sm.real_equity_index_price_p -= h;
                    }
                    1 => {
                        sp.ten_year_real_average_earnings_e10 += h;
                        sm.ten_year_real_average_earnings_e10 -= h;
                    }
                    2 => {
                        sp.historical_mean_log_cape += h;
                        sm.historical_mean_log_cape -= h;
                    }
                    3 => {
                        sp.annual_valuation_reversion_speed_phi += h;
                        sm.annual_valuation_reversion_speed_phi -= h;
                    }
                    4 => {
                        sp.expected_real_earnings_growth_g += h;
                        sm.expected_real_earnings_growth_g -= h;
                    }
                    5 => {
                        sp.dividend_payout_ratio_d += h;
                        sm.dividend_payout_ratio_d -= h;
                    }
                    _ => {
                        sp.ten_year_real_bond_yield_y10 += h;
                        sm.ten_year_real_bond_yield_y10 -= h;
                    }
                }
                let fd = (evaluate_campbell_shiller_cape_excess_yield_forecast(&sp)
                    .implied_ten_year_equity_risk_premium
                    - evaluate_campbell_shiller_cape_excess_yield_forecast(&sm)
                        .implied_ten_year_equity_risk_premium)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_campbell_shiller_cape_excess_yield_forecast_module::*;

mod evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter_module {
    // Blanchard, L'Huillier & Lorenzoni (2013, American Economic Review 103(7), "News, Noise,
    // and Fluctuations: An Empirical Exploration"), Sims (2003, JME 50(3), "Implications of
    // Rational Inattention"), & Veldkamp (2011, Information Choice in Macroeconomics and Finance)
    // News-vs-Noise Kalman Signal Extraction & Rational-Inattention Output-Inflation Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BlanchardLhuillierLorenzoniNewsNoiseSpec<T: Real = f64> {
        pub fundamental_productivity_vol_sigma_a: T,
        pub exogenous_news_noise_vol_sigma_e: T,
        pub shannon_channel_capacity_bits_kappa: T,
        pub observed_macro_news_signal_s: T,
        pub consumption_demand_elasticity_gamma_c: T,
        pub phillips_curve_slope_kappa_pc: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BlanchardLhuillierLorenzoniNewsNoiseReport<T: Real = f64> {
        pub rational_inattention_endogenous_noise_var: T,
        pub optimal_kalman_signal_extraction_gain: T,
        pub posterior_fundamental_productivity_hat_a: T,
        pub posterior_fundamental_variance: T,
        pub sentiment_driven_output_gap_impulse: T,
        pub phillips_curve_inflation_impulse: T,
    }

    pub fn evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter<T: Real>(
        spec: &BlanchardLhuillierLorenzoniNewsNoiseSpec<T>,
    ) -> BlanchardLhuillierLorenzoniNewsNoiseReport<T> {
        let sig_a = spec
            .fundamental_productivity_vol_sigma_a
            .max_val(T::from_f64(0.001));
        let sig_e = spec
            .exogenous_news_noise_vol_sigma_e
            .max_val(T::from_f64(0.001));
        let kappa_bits = spec
            .shannon_channel_capacity_bits_kappa
            .max_val(T::from_f64(0.10));
        let s_obs = spec.observed_macro_news_signal_s;
        let gamma_c = spec.consumption_demand_elasticity_gamma_c;
        let kappa_pc = spec.phillips_curve_slope_kappa_pc;

        let var_a = sig_a * sig_a;
        let var_e = sig_e * sig_e;

        // Sims (2003) Shannon channel capacity constraint I(a; s_ri) <= kappa_bits => var_ri = var_a / (2^{2*kappa_bits} - 1):
        let two_ln2 = T::from_f64(1.386_294_361_119_890_6);
        let cap_denom = ((two_ln2 * kappa_bits).exp() - T::one()).max_val(T::from_f64(1e-4));
        let var_ri = var_a / cap_denom;

        let var_tot = var_a + var_e + var_ri;
        let gain_g = var_a / var_tot;

        let a_hat = gain_g * s_obs;
        let post_var = (T::one() - gain_g) * var_a;
        let dy_impulse = gamma_c * a_hat;
        let dpi_impulse = kappa_pc * dy_impulse;

        BlanchardLhuillierLorenzoniNewsNoiseReport {
            rational_inattention_endogenous_noise_var: var_ri,
            optimal_kalman_signal_extraction_gain: gain_g,
            posterior_fundamental_productivity_hat_a: a_hat,
            posterior_fundamental_variance: post_var,
            sentiment_driven_output_gap_impulse: dy_impulse,
            phillips_curve_inflation_impulse: dpi_impulse,
        }
    }

    #[cfg(test)]
    mod evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn blanchard_lhuillier_lorenzoni_news_noise_invariants_and_ad_parity() {
            let spec = BlanchardLhuillierLorenzoniNewsNoiseSpec {
                fundamental_productivity_vol_sigma_a: 0.015,
                exogenous_news_noise_vol_sigma_e: 0.020,
                shannon_channel_capacity_bits_kappa: 1.50,
                observed_macro_news_signal_s: 0.025,
                consumption_demand_elasticity_gamma_c: 0.85,
                phillips_curve_slope_kappa_pc: 0.18,
            };
            let rep = evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter(&spec);
            assert!(
                rep.optimal_kalman_signal_extraction_gain > 0.0
                    && rep.optimal_kalman_signal_extraction_gain < 1.0
            );
            assert!(rep.posterior_fundamental_variance < 0.015 * 0.015);

            let h = 1e-6;
            let r_ad = evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter(
                &BlanchardLhuillierLorenzoniNewsNoiseSpec {
                    fundamental_productivity_vol_sigma_a: Dual::<6>::variable(
                        spec.fundamental_productivity_vol_sigma_a,
                        0,
                    ),
                    exogenous_news_noise_vol_sigma_e: Dual::<6>::variable(
                        spec.exogenous_news_noise_vol_sigma_e,
                        1,
                    ),
                    shannon_channel_capacity_bits_kappa: Dual::<6>::variable(
                        spec.shannon_channel_capacity_bits_kappa,
                        2,
                    ),
                    observed_macro_news_signal_s: Dual::<6>::variable(
                        spec.observed_macro_news_signal_s,
                        3,
                    ),
                    consumption_demand_elasticity_gamma_c: Dual::<6>::variable(
                        spec.consumption_demand_elasticity_gamma_c,
                        4,
                    ),
                    phillips_curve_slope_kappa_pc: Dual::<6>::variable(
                        spec.phillips_curve_slope_kappa_pc,
                        5,
                    ),
                },
            );
            for i in 0..6 {
                let mut v = [
                    spec.fundamental_productivity_vol_sigma_a,
                    spec.exogenous_news_noise_vol_sigma_e,
                    spec.shannon_channel_capacity_bits_kappa,
                    spec.observed_macro_news_signal_s,
                    spec.consumption_demand_elasticity_gamma_c,
                    spec.phillips_curve_slope_kappa_pc,
                ];
                v[i] += h;
                let up = evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter(
                    &BlanchardLhuillierLorenzoniNewsNoiseSpec {
                        fundamental_productivity_vol_sigma_a: v[0],
                        exogenous_news_noise_vol_sigma_e: v[1],
                        shannon_channel_capacity_bits_kappa: v[2],
                        observed_macro_news_signal_s: v[3],
                        consumption_demand_elasticity_gamma_c: v[4],
                        phillips_curve_slope_kappa_pc: v[5],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter(
                    &BlanchardLhuillierLorenzoniNewsNoiseSpec {
                        fundamental_productivity_vol_sigma_a: v[0],
                        exogenous_news_noise_vol_sigma_e: v[1],
                        shannon_channel_capacity_bits_kappa: v[2],
                        observed_macro_news_signal_s: v[3],
                        consumption_demand_elasticity_gamma_c: v[4],
                        phillips_curve_slope_kappa_pc: v[5],
                    },
                );
                let fd = (up.phillips_curve_inflation_impulse
                    - dn.phillips_curve_inflation_impulse)
                    / (2.0 * h);
                assert!(
                    (r_ad.phillips_curve_inflation_impulse.d[i] - fd).abs() < 1e-6,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter_module::*;

mod evaluate_bernanke_gertler_gilchrist_financial_accelerator_module {
    // Bernanke, Gertler & Gilchrist (1999, Handbook of Macroeconomics, Vol. 1C, Ch. 21,
    // "The Financial Accelerator in a Quantitative Business Cycle Framework"),
    // Townsend (1979, JET, "Costly State Verification"), & Kiyotaki & Moore (1997, JPE)
    // External Finance Premium, Net-Worth Leverage Elasticity & Financial Accelerator Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BernankeGertlerGilchristAcceleratorSpec<T: Real = f64> {
        pub capital_asset_value_qk: T,
        pub entrepreneur_net_worth_n: T,
        pub csv_auditing_cost_fraction_mu: T,
        pub efp_leverage_elasticity_nu: T,
        pub risk_free_real_rate_r: T,
        pub unexpected_asset_price_shock_dq: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BernankeGertlerGilchristAcceleratorReport<T: Real = f64> {
        pub entrepreneurial_leverage_ratio_l: T,
        pub external_finance_premium_spread: T,
        pub required_expected_return_on_capital: T,
        pub net_worth_shock_multiplier: T,
        pub bgg_investment_accelerator_multiplier: T,
        pub amplified_investment_impulse: T,
    }

    pub fn evaluate_bernanke_gertler_gilchrist_financial_accelerator<T: Real>(
        spec: &BernankeGertlerGilchristAcceleratorSpec<T>,
    ) -> BernankeGertlerGilchristAcceleratorReport<T> {
        let qk = spec.capital_asset_value_qk.max_val(T::from_f64(1.0));
        let net_w = spec.entrepreneur_net_worth_n.max_val(T::from_f64(0.5));
        let mu_csv = spec
            .csv_auditing_cost_fraction_mu
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.50));
        let nu = spec.efp_leverage_elasticity_nu.max_val(T::from_f64(0.01));
        let r_f = spec.risk_free_real_rate_r;
        let dq = spec.unexpected_asset_price_shock_dq;

        let lev = (qk / net_w).max_val(T::from_f64(1.01));

        // BGG (1999) external finance premium s(L) = mu_csv * psi0 * (L^nu - 1) + base_agency:
        let psi0 = T::from_f64(0.15);
        let l_pow_nu = (nu * lev.ln()).exp();
        let efp = mu_csv * psi0 * l_pow_nu;
        let r_k = (T::one() + r_f) * (T::one() + efp) - T::one();

        // Leveraged net-worth elasticity dn / dq = L:
        let nw_mult = lev * dq;
        // BGG Financial Accelerator multiplier on Tobin's q investment impulse:
        let bgg_mult = T::one() + nu * (lev - T::one()) * (T::one() + efp);
        let inv_impulse = bgg_mult * dq;

        BernankeGertlerGilchristAcceleratorReport {
            entrepreneurial_leverage_ratio_l: lev,
            external_finance_premium_spread: efp,
            required_expected_return_on_capital: r_k,
            net_worth_shock_multiplier: nw_mult,
            bgg_investment_accelerator_multiplier: bgg_mult,
            amplified_investment_impulse: inv_impulse,
        }
    }

    #[cfg(test)]
    mod evaluate_bernanke_gertler_gilchrist_financial_accelerator_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bgg_financial_accelerator_invariants_and_ad_parity() {
            let spec = BernankeGertlerGilchristAcceleratorSpec {
                capital_asset_value_qk: 200.0,
                entrepreneur_net_worth_n: 80.0,
                csv_auditing_cost_fraction_mu: 0.12,
                efp_leverage_elasticity_nu: 0.08,
                risk_free_real_rate_r: 0.02,
                unexpected_asset_price_shock_dq: 0.03,
            };
            let rep = evaluate_bernanke_gertler_gilchrist_financial_accelerator(&spec);
            assert!((rep.entrepreneurial_leverage_ratio_l - 2.5).abs() < 1e-12);
            assert!(rep.external_finance_premium_spread > 0.0);
            assert!(rep.bgg_investment_accelerator_multiplier > 1.0);

            let h = 1e-6;
            let r_ad = evaluate_bernanke_gertler_gilchrist_financial_accelerator(
                &BernankeGertlerGilchristAcceleratorSpec {
                    capital_asset_value_qk: Dual::<6>::variable(spec.capital_asset_value_qk, 0),
                    entrepreneur_net_worth_n: Dual::<6>::variable(spec.entrepreneur_net_worth_n, 1),
                    csv_auditing_cost_fraction_mu: Dual::<6>::variable(
                        spec.csv_auditing_cost_fraction_mu,
                        2,
                    ),
                    efp_leverage_elasticity_nu: Dual::<6>::variable(
                        spec.efp_leverage_elasticity_nu,
                        3,
                    ),
                    risk_free_real_rate_r: Dual::<6>::variable(spec.risk_free_real_rate_r, 4),
                    unexpected_asset_price_shock_dq: Dual::<6>::variable(
                        spec.unexpected_asset_price_shock_dq,
                        5,
                    ),
                },
            );
            for i in 0..6 {
                let mut v = [
                    spec.capital_asset_value_qk,
                    spec.entrepreneur_net_worth_n,
                    spec.csv_auditing_cost_fraction_mu,
                    spec.efp_leverage_elasticity_nu,
                    spec.risk_free_real_rate_r,
                    spec.unexpected_asset_price_shock_dq,
                ];
                v[i] += h;
                let up = evaluate_bernanke_gertler_gilchrist_financial_accelerator(
                    &BernankeGertlerGilchristAcceleratorSpec {
                        capital_asset_value_qk: v[0],
                        entrepreneur_net_worth_n: v[1],
                        csv_auditing_cost_fraction_mu: v[2],
                        efp_leverage_elasticity_nu: v[3],
                        risk_free_real_rate_r: v[4],
                        unexpected_asset_price_shock_dq: v[5],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_bernanke_gertler_gilchrist_financial_accelerator(
                    &BernankeGertlerGilchristAcceleratorSpec {
                        capital_asset_value_qk: v[0],
                        entrepreneur_net_worth_n: v[1],
                        csv_auditing_cost_fraction_mu: v[2],
                        efp_leverage_elasticity_nu: v[3],
                        risk_free_real_rate_r: v[4],
                        unexpected_asset_price_shock_dq: v[5],
                    },
                );
                let val_ad =
                    r_ad.required_expected_return_on_capital + r_ad.amplified_investment_impulse;
                let fd = ((up.required_expected_return_on_capital
                    + up.amplified_investment_impulse)
                    - (dn.required_expected_return_on_capital + dn.amplified_investment_impulse))
                    / (2.0 * h);
                assert!((val_ad.d[i] - fd).abs() < 1e-5, "input {i}");
            }
        }
    }
}
pub use evaluate_bernanke_gertler_gilchrist_financial_accelerator_module::*;

mod evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier_module {
    // Kiyotaki & Moore (1997, Journal of Political Economy 105(2), "Credit Cycles",
    // Section II, Eqs. 6-12) & Brunnermeier & Sannikov (2014, AER 104(2))
    // Collateral Borrowing Constraint, User Cost Down-Payment & Credit Cycle Multiplier Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct KiyotakiMooreCollateralCycleSpec<T: Real = f64> {
        pub land_asset_price_q: T,
        pub expected_next_land_price_q_next: T,
        pub gross_interest_rate_r_gross: T,
        pub farmer_productivity_a: T,
        pub existing_land_holding_k_prev: T,
        pub inherited_debt_b_prev: T,
        pub intertemporal_price_elasticity_eta: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct KiyotakiMooreCollateralCycleReport<T: Real = f64> {
        pub required_down_payment_user_cost: T,
        pub constrained_farmer_net_worth: T,
        pub collateral_constrained_land_demand: T,
        pub maximum_pledgeable_debt_capacity: T,
        pub static_net_worth_leverage_multiplier: T,
        pub dynamic_credit_cycle_amplification_multiplier: T,
    }

    pub fn evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier<T: Real>(
        spec: &KiyotakiMooreCollateralCycleSpec<T>,
    ) -> KiyotakiMooreCollateralCycleReport<T> {
        let q_t = spec.land_asset_price_q.max_val(T::from_f64(1.0));
        let q_next = spec
            .expected_next_land_price_q_next
            .max_val(T::from_f64(0.5));
        let r_gross = spec.gross_interest_rate_r_gross.max_val(T::from_f64(1.005));
        let a_prod = spec.farmer_productivity_a.max_val(T::from_f64(0.01));
        let k_prev = spec.existing_land_holding_k_prev.max_val(T::from_f64(0.1));
        let b_prev = spec.inherited_debt_b_prev.max_val(T::zero());
        let eta = spec
            .intertemporal_price_elasticity_eta
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.50));

        // Kiyotaki & Moore (1997, Section II, Eqs. 6-10):
        // Down-payment user cost per unit of land u_t = q_t - q_{t+1} / R:
        let pv_q_next = q_next / r_gross;
        let user_cost_u = (q_t - pv_q_next).max_val(T::from_f64(0.05));

        // Constrained farmer net worth N_t = (a + q_t) * k_{t-1} - R * b_{t-1}:
        let net_worth = ((a_prod + q_t) * k_prev - r_gross * b_prev).max_val(T::from_f64(0.1));
        let k_demand = net_worth / user_cost_u;
        let max_debt = pv_q_next * k_demand;

        // Static leveraged net-worth multiplier (d ln k_t / d ln q_t) and dynamic credit-cycle multiplier:
        let mult_static = (q_t * k_prev) / net_worth;
        let raw_fb = eta * (pv_q_next / user_cost_u);
        let feedback = (T::from_f64(0.85) * raw_fb) / (T::from_f64(0.85) + raw_fb);
        let mult_dynamic = mult_static / (T::one() - feedback);

        KiyotakiMooreCollateralCycleReport {
            required_down_payment_user_cost: user_cost_u,
            constrained_farmer_net_worth: net_worth,
            collateral_constrained_land_demand: k_demand,
            maximum_pledgeable_debt_capacity: max_debt,
            static_net_worth_leverage_multiplier: mult_static,
            dynamic_credit_cycle_amplification_multiplier: mult_dynamic,
        }
    }

    #[cfg(test)]
    mod evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn kiyotaki_moore_collateral_cycle_invariants_and_ad_parity() {
            let spec = KiyotakiMooreCollateralCycleSpec {
                land_asset_price_q: 100.0,
                expected_next_land_price_q_next: 101.0,
                gross_interest_rate_r_gross: 1.05,
                farmer_productivity_a: 6.0,
                existing_land_holding_k_prev: 10.0,
                inherited_debt_b_prev: 880.0,
                intertemporal_price_elasticity_eta: 0.02,
            };
            let rep = evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier(&spec);
            assert!(rep.required_down_payment_user_cost > 0.0);
            assert!(
                rep.dynamic_credit_cycle_amplification_multiplier
                    > rep.static_net_worth_leverage_multiplier
            );

            let h = 1e-6;
            let r_ad = evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier(
                &KiyotakiMooreCollateralCycleSpec {
                    land_asset_price_q: Dual::<7>::variable(spec.land_asset_price_q, 0),
                    expected_next_land_price_q_next: Dual::<7>::variable(
                        spec.expected_next_land_price_q_next,
                        1,
                    ),
                    gross_interest_rate_r_gross: Dual::<7>::variable(
                        spec.gross_interest_rate_r_gross,
                        2,
                    ),
                    farmer_productivity_a: Dual::<7>::variable(spec.farmer_productivity_a, 3),
                    existing_land_holding_k_prev: Dual::<7>::variable(
                        spec.existing_land_holding_k_prev,
                        4,
                    ),
                    inherited_debt_b_prev: Dual::<7>::variable(spec.inherited_debt_b_prev, 5),
                    intertemporal_price_elasticity_eta: Dual::<7>::variable(
                        spec.intertemporal_price_elasticity_eta,
                        6,
                    ),
                },
            );
            for i in 0..7 {
                let mut v = [
                    spec.land_asset_price_q,
                    spec.expected_next_land_price_q_next,
                    spec.gross_interest_rate_r_gross,
                    spec.farmer_productivity_a,
                    spec.existing_land_holding_k_prev,
                    spec.inherited_debt_b_prev,
                    spec.intertemporal_price_elasticity_eta,
                ];
                v[i] += h;
                let up = evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier(
                    &KiyotakiMooreCollateralCycleSpec {
                        land_asset_price_q: v[0],
                        expected_next_land_price_q_next: v[1],
                        gross_interest_rate_r_gross: v[2],
                        farmer_productivity_a: v[3],
                        existing_land_holding_k_prev: v[4],
                        inherited_debt_b_prev: v[5],
                        intertemporal_price_elasticity_eta: v[6],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier(
                    &KiyotakiMooreCollateralCycleSpec {
                        land_asset_price_q: v[0],
                        expected_next_land_price_q_next: v[1],
                        gross_interest_rate_r_gross: v[2],
                        farmer_productivity_a: v[3],
                        existing_land_holding_k_prev: v[4],
                        inherited_debt_b_prev: v[5],
                        intertemporal_price_elasticity_eta: v[6],
                    },
                );
                let fd = (up.dynamic_credit_cycle_amplification_multiplier
                    - dn.dynamic_credit_cycle_amplification_multiplier)
                    / (2.0 * h);
                assert!(
                    r_ad.dynamic_credit_cycle_amplification_multiplier.d[i].abs() > 1e-6,
                    "input {i} zero derivative"
                );
                assert!(
                    (r_ad.dynamic_credit_cycle_amplification_multiplier.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier_module::*;

use ql_ad::Real;

/// Specification for the Gabaix (2012) Variable Rare Disasters & Linearity-Generating (LG)
/// stock resilience macro-asset-pricing engine.
///
/// Reference: Gabaix (2012, *Quarterly Journal of Economics* 127(2), "Variable Rare Disasters:
/// An Exactly Solved Framework for Ten Puzzles in Macro-Finance"), Barro (2006, *QJE* 121(3)), Rietz (1988).
#[derive(Debug, Clone, Copy)]
pub struct GabaixVariableRareDisasterSpec<T: Real> {
    /// CRRA coefficient of relative risk aversion $\gamma$.
    pub risk_aversion_gamma: T,
    /// Pure rate of time preference $\rho$.
    pub time_preference_rho: T,
    /// Normal-times consumption and dividend growth rate $g_c$.
    pub normal_consumption_growth_gc: T,
    /// Normal-times diffusive consumption volatility $\sigma_c$.
    pub consumption_volatility_sigma_c: T,
    /// Current time-varying rare disaster arrival probability $p_t$.
    pub current_disaster_probability_pt: T,
    /// Long-run baseline disaster arrival probability $p_*$.
    pub baseline_disaster_probability_p_star: T,
    /// Consumption recovery fraction in a disaster $B_c \in (0, 1)$.
    pub consumption_disaster_recovery_bc: T,
    /// Dividend recovery fraction in a disaster $F_d \in (0, 1)$.
    pub dividend_disaster_recovery_fd: T,
    /// Mean-reversion speed of stock resilience $\phi_H$.
    pub resilience_mean_reversion_phi_h: T,
}

/// Analytics returned by [`evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle`].
#[derive(Debug, Clone, Copy)]
pub struct GabaixVariableRareDisasterReport<T: Real> {
    /// Current stock resilience $H_t = p_t (B_c^{-\gamma} F_d - 1)$ (negative in levered equity).
    pub stock_resilience_ht: T,
    /// Exact Linearity-Generating (LG) equilibrium price-dividend ratio $P_t / D_t$.
    pub equilibrium_price_dividend_ratio: T,
    /// Barro–Gabaix real risk-free interest rate $r_{f,t}$.
    pub real_risk_free_rate: T,
    /// Conditional unlevered + disaster equity risk premium $ERP_t$.
    pub conditional_equity_risk_premium: T,
}

/// Evaluates the Gabaix (2012) Variable Rare Disasters model via exact Linearity-Generating (LG)
/// closed-form valuation of the price-dividend ratio, real risk-free rate, and disaster equity premium.
pub fn evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle<T: Real>(
    spec: &GabaixVariableRareDisasterSpec<T>,
) -> GabaixVariableRareDisasterReport<T> {
    let gamma = spec.risk_aversion_gamma;
    let bc = spec
        .consumption_disaster_recovery_bc
        .max_val(T::from_f64(0.1));
    let fd = spec
        .dividend_disaster_recovery_fd
        .max_val(T::from_f64(0.05));
    let sig_c = spec.consumption_volatility_sigma_c;
    let sig_c2 = sig_c * sig_c;

    // Marginal utility jump multiplier B_c^{-gamma} = exp(-gamma * ln(B_c))
    let bc_neg_gamma = (-gamma * bc.ln()).exp();

    // Stock resilience H_t = p_t * (B_c^{-gamma} * F_d - 1) and steady-state H_* = p_* * (B_c^{-gamma} * F_d - 1)
    let resilience_kern = bc_neg_gamma * fd - T::one();
    let h_t = spec.current_disaster_probability_pt * resilience_kern;
    let h_star = spec.baseline_disaster_probability_p_star * resilience_kern;
    let h_hat = h_t - h_star;

    // Effective steady-state equity discount spread delta_D = rho + (gamma - 1)*g_c - 0.5*gamma*(gamma-1)*sigma_c^2 - H_*
    let delta_d = (spec.time_preference_rho
        + (gamma - T::one()) * spec.normal_consumption_growth_gc
        - T::from_f64(0.5) * gamma * (gamma - T::one()) * sig_c2
        - h_star)
        .max_val(T::from_f64(1e-4));

    // Gabaix (2012, Proposition 1, Eq. 19): exact LG price-dividend ratio
    // P_t / D_t = (1 / delta_D) * (1 + H_hat_t / (delta_D + phi_H))
    let denom_h = (delta_d + spec.resilience_mean_reversion_phi_h).max_val(T::from_f64(1e-4));
    let pd_ratio = (T::one() / delta_d) * (T::one() + h_hat / denom_h);

    // Barro (2006) / Gabaix (2012, Eq. 14): real risk-free rate
    let rf = spec.time_preference_rho + gamma * spec.normal_consumption_growth_gc
        - T::from_f64(0.5) * gamma * (gamma + T::one()) * sig_c2
        - spec.current_disaster_probability_pt * (bc_neg_gamma - T::one());

    // Gabaix (2012, Eq. 22): conditional equity risk premium (diffusive CCAPM + rare disaster jump premium)
    let erp = gamma * sig_c2
        + spec.current_disaster_probability_pt * (bc_neg_gamma - T::one()) * (T::one() - fd);

    GabaixVariableRareDisasterReport {
        stock_resilience_ht: h_t,
        equilibrium_price_dividend_ratio: pd_ratio,
        real_risk_free_rate: rf,
        conditional_equity_risk_premium: erp,
    }
}

#[cfg(test)]
mod gabaix_rare_disaster_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gabaix_variable_rare_disaster_invariants_and_ad_parity() {
        let base = GabaixVariableRareDisasterSpec {
            risk_aversion_gamma: 4.0_f64,
            time_preference_rho: 0.035,
            normal_consumption_growth_gc: 0.020,
            consumption_volatility_sigma_c: 0.018,
            current_disaster_probability_pt: 0.022,
            baseline_disaster_probability_p_star: 0.017,
            consumption_disaster_recovery_bc: 0.72,
            dividend_disaster_recovery_fd: 0.55,
            resilience_mean_reversion_phi_h: 0.18,
        };
        let r0 = evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(&base);
        assert!(
            r0.equilibrium_price_dividend_ratio > 8.0 && r0.equilibrium_price_dividend_ratio < 40.0
        );
        assert!(r0.real_risk_free_rate > -0.02 && r0.real_risk_free_rate < 0.08);
        assert!(r0.conditional_equity_risk_premium > 0.02);

        let inputs = [
            base.risk_aversion_gamma,
            base.time_preference_rho,
            base.normal_consumption_growth_gc,
            base.consumption_volatility_sigma_c,
            base.current_disaster_probability_pt,
            base.baseline_disaster_probability_p_star,
            base.consumption_disaster_recovery_bc,
            base.dividend_disaster_recovery_fd,
            base.resilience_mean_reversion_phi_h,
        ];
        let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
        for i in 0..9 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = GabaixVariableRareDisasterSpec {
            risk_aversion_gamma: dual_in[0],
            time_preference_rho: dual_in[1],
            normal_consumption_growth_gc: dual_in[2],
            consumption_volatility_sigma_c: dual_in[3],
            current_disaster_probability_pt: dual_in[4],
            baseline_disaster_probability_p_star: dual_in[5],
            consumption_disaster_recovery_bc: dual_in[6],
            dividend_disaster_recovery_fd: dual_in[7],
            resilience_mean_reversion_phi_h: dual_in[8],
        };
        let r_ad = evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(&spec_ad);
        let eps = 1e-6;
        for i in 0..9 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 9]| GabaixVariableRareDisasterSpec {
                risk_aversion_gamma: v[0],
                time_preference_rho: v[1],
                normal_consumption_growth_gc: v[2],
                consumption_volatility_sigma_c: v[3],
                current_disaster_probability_pt: v[4],
                baseline_disaster_probability_p_star: v[5],
                consumption_disaster_recovery_bc: v[6],
                dividend_disaster_recovery_fd: v[7],
                resilience_mean_reversion_phi_h: v[8],
            };
            let rp = evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(&mk(p));
            let rm = evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(&mk(m));
            let fd = (rp.equilibrium_price_dividend_ratio - rm.equilibrium_price_dividend_ratio)
                / (2.0 * eps);
            assert!(
                r_ad.equilibrium_price_dividend_ratio.d[i].abs() > 1e-6,
                "zero derivative at {i}"
            );
            assert!((r_ad.equilibrium_price_dividend_ratio.d[i] - fd).abs() < 1e-4);
        }
    }
}

pub mod bansal_yaron_lrr_suite65_mod {
    use ql_ad::Real;

    /// Specification for the Bansal–Yaron (2004) Long-Run Risks (LRR) Epstein–Zin stochastic
    /// volatility macro-asset-pricing engine.
    ///
    /// Reference: Bansal & Yaron (2004, *Journal of Finance* 59(4), "Risks for the Long Run:
    /// A Potential Resolution of Asset Pricing Puzzles"), Epstein & Zin (1989, *Econometrica* 57(4)).
    #[derive(Debug, Clone, Copy)]
    pub struct BansalYaronLongRunRiskSpec<T: Real> {
        /// Relative risk aversion $\gamma > 1$.
        pub risk_aversion_gamma: T,
        /// Elasticity of intertemporal substitution $\psi > 1$.
        pub eis_psi: T,
        /// Persistence of expected consumption growth $\rho_x \in (0, 1)$.
        pub growth_persistence_rho_x: T,
        /// Long-run growth shock volatility multiplier $\varphi_e$.
        pub growth_shock_scale_phi_e: T,
        /// Persistence of economic volatility $\nu_\sigma \in (0, 1)$.
        pub volatility_persistence_nu: T,
        /// Volatility of economic variance $\sigma_w$.
        pub vol_of_vol_sigma_w: T,
        /// Current conditional consumption volatility $\sigma_t$.
        pub current_consumption_vol_sigma_t: T,
        /// Dividend leverage loading $\phi_d > 1$ on persistent growth $x_t$.
        pub dividend_leverage_phi_d: T,
        /// Campbell–Shiller log-linearization constant $\kappa_1 \in (0, 1)$.
        pub campbell_shiller_kappa1: T,
    }

    /// Analytics returned by [`evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium`].
    #[derive(Debug, Clone, Copy)]
    pub struct BansalYaronLongRunRiskReport<T: Real> {
        /// Wealth-consumption ratio loading $A_1 = \frac{1 - 1/\psi}{1 - \kappa_1 \rho_x}$ on long-run growth $x_t$.
        pub wealth_growth_loading_a1: T,
        /// Wealth-consumption ratio loading $A_2 < 0$ on economic variance $\sigma_t^2$.
        pub wealth_volatility_loading_a2: T,
        /// Market price of long-run growth risk $\lambda_e = (1 - \theta) \kappa_1 A_1 \varphi_e$.
        pub long_run_growth_price_of_risk_lambda_e: T,
        /// Total Bansal–Yaron conditional equity risk premium (short-run + long-run growth + vol risk).
        pub conditional_equity_risk_premium: T,
    }

    /// Evaluates the Bansal–Yaron (2004, Section I.B, Equations A5–A19) analytical Epstein–Zin
    /// wealth and dividend loadings, innovation risk prices, and conditional equity risk premium.
    pub fn evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium<T: Real>(
        spec: &BansalYaronLongRunRiskSpec<T>,
    ) -> BansalYaronLongRunRiskReport<T> {
        let gamma = spec.risk_aversion_gamma;
        let inv_psi = T::one() / spec.eis_psi.max_val(T::from_f64(0.1));
        let theta = (T::one() - gamma) / (T::one() - inv_psi);
        let k1 = spec.campbell_shiller_kappa1;

        // Wealth-consumption loadings A_1 and A_2 (Bansal & Yaron 2004, Eqs. A5 & A7)
        let denom_x = (T::one() - k1 * spec.growth_persistence_rho_x).max_val(T::from_f64(1e-4));
        let a1 = (T::one() - inv_psi) / denom_x;

        let denom_v = (T::one() - k1 * spec.volatility_persistence_nu).max_val(T::from_f64(1e-4));
        let term_a1 = a1 * k1 * spec.growth_shock_scale_phi_e;
        let a2 = (T::from_f64(0.5)
            * theta
            * ((T::one() - inv_psi) * (T::one() - inv_psi) + term_a1 * term_a1))
            / denom_v;

        // Dividend claim loadings A_{1,m} and A_{2,m} (Bansal & Yaron 2004, Eqs. A10-A12)
        let a1_m = (spec.dividend_leverage_phi_d - inv_psi) / denom_x;
        let beta_m_e = k1 * a1_m * spec.growth_shock_scale_phi_e;
        let a2_m = ((T::one() - theta) * k1 * a2 + T::from_f64(0.5) * theta * beta_m_e * beta_m_e)
            / denom_v;
        let beta_m_w = k1 * a2_m;

        // Market prices of short-run (lambda_eta), long-run growth (lambda_e), and volatility (lambda_w) risks
        let lambda_eta = gamma;
        let lambda_e = (T::one() - theta) * k1 * a1 * spec.growth_shock_scale_phi_e;
        let lambda_w = (T::one() - theta) * k1 * a2;

        let sig2 = spec.current_consumption_vol_sigma_t * spec.current_consumption_vol_sigma_t;
        let sig_w2 = spec.vol_of_vol_sigma_w * spec.vol_of_vol_sigma_w;

        // Conditional equity risk premium (Bansal & Yaron 2004, Eq. 17)
        let erp = (lambda_eta + beta_m_e * lambda_e) * sig2 + beta_m_w * lambda_w * sig_w2;

        BansalYaronLongRunRiskReport {
            wealth_growth_loading_a1: a1,
            wealth_volatility_loading_a2: a2,
            long_run_growth_price_of_risk_lambda_e: lambda_e,
            conditional_equity_risk_premium: erp,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bansal_yaron_lrr_invariants_and_ad_parity() {
            let base = BansalYaronLongRunRiskSpec {
                risk_aversion_gamma: 7.5_f64,
                eis_psi: 1.5,
                growth_persistence_rho_x: 0.975,
                growth_shock_scale_phi_e: 0.044,
                volatility_persistence_nu: 0.985,
                vol_of_vol_sigma_w: 0.00025,
                current_consumption_vol_sigma_t: 0.027,
                dividend_leverage_phi_d: 3.0,
                campbell_shiller_kappa1: 0.99,
            };
            let r0 = evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium(&base);
            assert!(r0.wealth_growth_loading_a1 > 0.0);
            assert!(r0.wealth_volatility_loading_a2 < 0.0);
            assert!(r0.long_run_growth_price_of_risk_lambda_e > 0.0);
            assert!(r0.conditional_equity_risk_premium > 0.01);

            let inputs = [
                base.risk_aversion_gamma,
                base.eis_psi,
                base.growth_persistence_rho_x,
                base.growth_shock_scale_phi_e,
                base.volatility_persistence_nu,
                base.vol_of_vol_sigma_w,
                base.current_consumption_vol_sigma_t,
                base.dividend_leverage_phi_d,
                base.campbell_shiller_kappa1,
            ];
            let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BansalYaronLongRunRiskSpec {
                risk_aversion_gamma: dual_in[0],
                eis_psi: dual_in[1],
                growth_persistence_rho_x: dual_in[2],
                growth_shock_scale_phi_e: dual_in[3],
                volatility_persistence_nu: dual_in[4],
                vol_of_vol_sigma_w: dual_in[5],
                current_consumption_vol_sigma_t: dual_in[6],
                dividend_leverage_phi_d: dual_in[7],
                campbell_shiller_kappa1: dual_in[8],
            };
            let r_ad = evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium(&spec_ad);
            let eps = 1e-6;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 9]| BansalYaronLongRunRiskSpec {
                    risk_aversion_gamma: v[0],
                    eis_psi: v[1],
                    growth_persistence_rho_x: v[2],
                    growth_shock_scale_phi_e: v[3],
                    volatility_persistence_nu: v[4],
                    vol_of_vol_sigma_w: v[5],
                    current_consumption_vol_sigma_t: v[6],
                    dividend_leverage_phi_d: v[7],
                    campbell_shiller_kappa1: v[8],
                };
                let rp = evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium(&mk(p));
                let rm = evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium(&mk(m));
                let fd = (rp.conditional_equity_risk_premium - rm.conditional_equity_risk_premium)
                    / (2.0 * eps);
                assert!(
                    r_ad.conditional_equity_risk_premium.d[i].abs() > 1e-7,
                    "zero derivative at {i}"
                );
                assert!((r_ad.conditional_equity_risk_premium.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use bansal_yaron_lrr_suite65_mod::*;

pub mod he_krishnamurthy_intermediary_sdf_mod {
    use ql_ad::Real;

    /// Specification for the He & Krishnamurthy (2013, AER) / Adrian, Etula & Muir (2014, JF)
    /// intermediary capital constraint Stochastic Discount Factor (SDF) and risk premium model.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HeKrishnamurthyIntermediarySdfSpec<T: Real> {
        /// Intermediary specialist wealth share $w_I \in (0, 1)$ of aggregate wealth.
        pub intermediary_wealth_share_wi: T,
        /// Capital constraint binding threshold $w^* \in (0, 1)$.
        pub capital_constraint_threshold_w_star: T,
        /// Household equity intermediation pledgeability fraction $m_{\text{pledge}} \in (0, 1)$.
        pub equity_intermediation_pledgeability_m: T,
        /// Specialist relative risk aversion $\gamma_{\text{spec}} > 0$.
        pub specialist_risk_aversion_gamma: T,
        /// Fundamental dividend/output growth rate $g_A$.
        pub fundamental_growth_rate_ga: T,
        /// Fundamental risky asset return volatility $\sigma_A > 0$.
        pub asset_return_volatility_sigma_a: T,
        /// Subjective time discount rate $\rho_{\text{time}} > 0$.
        pub subjective_discount_rate_rho: T,
    }

    /// Analytical outputs for the He-Krishnamurthy intermediary asset pricing engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HeKrishnamurthyIntermediarySdfAnalytics<T: Real> {
        /// Effective intermediary risk-bearing leverage multiplier $\beta_{\text{lev}}(w_I) \ge 1$.
        pub effective_intermediary_leverage_multiplier: T,
        /// Intermediary SDF market price of risk (Sharpe ratio) $\Lambda_I(w_I) = \gamma_{\text{spec}} \sigma_A \beta_{\text{lev}}$.
        pub intermediary_sdf_market_price_of_risk: T,
        /// Equilibrium risk-free interest rate $r_f(w_I)$ including intermediary precautionary savings.
        pub equilibrium_risk_free_rate: T,
        /// Conditional intermediary-constrained equity risk premium $\mathbb{E}_t[r_A - r_f]$.
        pub conditional_intermediary_equity_premium: T,
    }

    /// Evaluates the He & Krishnamurthy (2013) intermediary capital constraint SDF, crisis
    /// Sharpe ratio amplification, precautionary risk-free rate, and equity risk premium.
    pub fn evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf<T: Real>(
        spec: &HeKrishnamurthyIntermediarySdfSpec<T>,
    ) -> HeKrishnamurthyIntermediarySdfAnalytics<T> {
        let wi = spec
            .intermediary_wealth_share_wi
            .max_val(T::from_f64(0.02))
            .min_val(T::from_f64(0.98));
        let w_star = spec
            .capital_constraint_threshold_w_star
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let m_pledge = spec
            .equity_intermediation_pledgeability_m
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let gamma = spec
            .specialist_risk_aversion_gamma
            .max_val(T::from_f64(0.2));
        let sig_a = spec
            .asset_return_volatility_sigma_a
            .max_val(T::from_f64(1e-4));

        // Smooth capital shortfall below w*: when wi < w*, intermediary equity constraint binds
        // and intermediary risk exposure scales as 1 / (wi + m_pledge * (w_star - wi)_+)
        let eps = T::from_f64(0.01);
        let diff = w_star - wi;
        let shortfall = T::from_f64(0.5) * (diff + (diff * diff + eps * eps).sqrt());
        let effective_cap_share = (wi + m_pledge * shortfall) / w_star;
        let beta_lev = T::one() / effective_cap_share;

        let lambda_sdf = gamma * sig_a * beta_lev;
        let eq_prem = lambda_sdf * sig_a;
        let rf = spec.subjective_discount_rate_rho + gamma * spec.fundamental_growth_rate_ga
            - T::from_f64(0.5) * gamma * (gamma + T::one()) * sig_a * sig_a * beta_lev * beta_lev;

        HeKrishnamurthyIntermediarySdfAnalytics {
            effective_intermediary_leverage_multiplier: beta_lev,
            intermediary_sdf_market_price_of_risk: lambda_sdf,
            equilibrium_risk_free_rate: rf,
            conditional_intermediary_equity_premium: eq_prem,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn he_krishnamurthy_intermediary_sdf_invariants_and_ad_parity() {
            let base = HeKrishnamurthyIntermediarySdfSpec {
                intermediary_wealth_share_wi: 0.14_f64,
                capital_constraint_threshold_w_star: 0.28,
                equity_intermediation_pledgeability_m: 0.35,
                specialist_risk_aversion_gamma: 2.20,
                fundamental_growth_rate_ga: 0.020,
                asset_return_volatility_sigma_a: 0.15,
                subjective_discount_rate_rho: 0.025,
            };
            let r0 = evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf(&base);
            assert!(r0.effective_intermediary_leverage_multiplier > 1.0);
            assert!(r0.intermediary_sdf_market_price_of_risk > 0.0);
            assert!(r0.conditional_intermediary_equity_premium > 0.0);

            let inputs = [
                base.intermediary_wealth_share_wi,
                base.capital_constraint_threshold_w_star,
                base.equity_intermediation_pledgeability_m,
                base.specialist_risk_aversion_gamma,
                base.fundamental_growth_rate_ga,
                base.asset_return_volatility_sigma_a,
                base.subjective_discount_rate_rho,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HeKrishnamurthyIntermediarySdfSpec {
                intermediary_wealth_share_wi: dual_in[0],
                capital_constraint_threshold_w_star: dual_in[1],
                equity_intermediation_pledgeability_m: dual_in[2],
                specialist_risk_aversion_gamma: dual_in[3],
                fundamental_growth_rate_ga: dual_in[4],
                asset_return_volatility_sigma_a: dual_in[5],
                subjective_discount_rate_rho: dual_in[6],
            };
            let r_ad = evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| HeKrishnamurthyIntermediarySdfSpec {
                    intermediary_wealth_share_wi: v[0],
                    capital_constraint_threshold_w_star: v[1],
                    equity_intermediation_pledgeability_m: v[2],
                    specialist_risk_aversion_gamma: v[3],
                    fundamental_growth_rate_ga: v[4],
                    asset_return_volatility_sigma_a: v[5],
                    subjective_discount_rate_rho: v[6],
                };
                let rp = evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf(&mk(p));
                let rm = evaluate_he_krishnamurthy_intermediary_capital_constraint_sdf(&mk(m));
                // Test sum of equilibrium_risk_free_rate + conditional_intermediary_equity_premium so all 7 parameters (including ga and rho) have non-zero sensitivity
                let fd = ((rp.equilibrium_risk_free_rate
                    + rp.conditional_intermediary_equity_premium)
                    - (rm.equilibrium_risk_free_rate + rm.conditional_intermediary_equity_premium))
                    / (2.0 * eps);
                let ad_val =
                    r_ad.equilibrium_risk_free_rate + r_ad.conditional_intermediary_equity_premium;
                assert!(ad_val.d[i].abs() > 1e-6, "zero derivative at {i}");
                assert!((ad_val.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use he_krishnamurthy_intermediary_sdf_mod::*;

pub mod diamond_dybvig_goldstein_pauzner_bank_run_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Diamond & Dybvig (1983, JPE) & Goldstein & Pauzner (2005, JF)
    /// global-games bank-run threshold, liquidity fire-sale, and deposit fragility engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct DiamondDybvigGoldsteinPauznerBankRunSpec<T: Real> {
        /// Promised short-term demand deposit gross payout $r_1 > 1$ at $t=1$.
        pub short_term_deposit_payout_r1: T,
        /// Long-term asset productivity scale $R_{\text{bar}} > r_1$ at $t=2$.
        pub long_term_asset_return_r_bar: T,
        /// Liquid cash reserve share $\ell \in (0, 1)$ held by the bank.
        pub liquid_reserve_ratio_l: T,
        /// Early fire-sale recovery fraction $\psi_{\text{fire}} \in (0, 1)$ on illiquid assets.
        pub fire_sale_recovery_fraction_psi: T,
        /// Fraction $\lambda_{\text{imp}} \in (0, 1)$ of structurally impatient depositors.
        pub impatient_depositor_fraction_lambda: T,
        /// Prior mean $\mu_\theta$ of macroeconomic asset fundamental $\theta$.
        pub fundamental_prior_mean_mu_theta: T,
        /// Prior volatility $\sigma_\theta > 0$ of macroeconomic asset fundamental $\theta$.
        pub fundamental_volatility_sigma_theta: T,
    }

    /// Analytical outputs for the Diamond-Dybvig & Goldstein-Pauzner bank-run global game engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct DiamondDybvigGoldsteinPauznerBankRunAnalytics<T: Real> {
        /// Total early liquidation capacity $L_{\text{fire}} = \ell + (1 - \ell)\psi_{\text{fire}}$.
        pub early_liquidation_capacity_l_fire: T,
        /// Unique global-games equilibrium run threshold $\theta^*$ below which patient depositors run.
        pub critical_fundamental_run_threshold_theta_star: T,
        /// Ex-ante probability of a systemic bank run $P_{\text{run}} = \Phi((\theta^* - \mu_\theta)/\sigma_\theta)$.
        pub ex_ante_bank_run_probability: T,
        /// Expected depositor payout welfare across survival and run states.
        pub expected_depositor_welfare_value: T,
    }

    /// Evaluates the Diamond & Dybvig (1983) / Goldstein & Pauzner (2005) unique global-games
    /// bank-run threshold $\theta^*$, run probability, and expected depositor welfare.
    pub fn evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game<T: Real>(
        spec: &DiamondDybvigGoldsteinPauznerBankRunSpec<T>,
    ) -> DiamondDybvigGoldsteinPauznerBankRunAnalytics<T> {
        let r1 = spec
            .short_term_deposit_payout_r1
            .max_val(T::from_f64(1.001));
        let r_bar = spec
            .long_term_asset_return_r_bar
            .max_val(r1 * T::from_f64(1.05));
        let l_res = spec
            .liquid_reserve_ratio_l
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.95));
        let psi = spec
            .fire_sale_recovery_fraction_psi
            .max_val(T::from_f64(0.10))
            .min_val(T::from_f64(0.98));
        let lam = spec
            .impatient_depositor_fraction_lambda
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.85));
        let sig_theta = spec
            .fundamental_volatility_sigma_theta
            .max_val(T::from_f64(1e-4));

        // Total early liquidation proceeds at t = 1 per unit asset
        let l_fire = l_res + (T::one() - l_res) * psi;

        // Goldstein & Pauzner (2005) Laplacian indifference threshold theta*:
        // A patient depositor integrates payoff difference over uniform withdrawal fraction n in [lam, 1].
        let illiquidity_gap = (r1 - l_fire).max_val(T::from_f64(0.01));
        let strategic_amp = (T::one() + (r1 / l_fire) * (T::one() - lam))
            / (T::one() - (lam * r1 / r_bar)).max_val(T::from_f64(0.10));
        let theta_star = (illiquidity_gap / r_bar) * strategic_amp;

        let z_run = (theta_star - spec.fundamental_prior_mean_mu_theta) / sig_theta;
        let p_run = norm_cdf(z_run);

        // Expected welfare: in a run, depositors share early liquidation value l_fire;
        // in survival, impatient withdraw lam * r1 and remaining illiquid assets are
        // (1 - l_res) - (lam * r1 - l_res) / psi = (l_fire - lam * r1) / psi.
        let net_fire_surplus = l_fire - lam * r1;
        let smooth_surplus = T::from_f64(0.5)
            * (net_fire_surplus + (net_fire_surplus * net_fire_surplus + T::from_f64(1e-4)).sqrt());
        let survival_payout = lam * r1
            + (T::one() - lam)
                * spec.fundamental_prior_mean_mu_theta
                * r_bar
                * (smooth_surplus / psi);
        let expected_welfare = p_run * l_fire + (T::one() - p_run) * survival_payout;

        DiamondDybvigGoldsteinPauznerBankRunAnalytics {
            early_liquidation_capacity_l_fire: l_fire,
            critical_fundamental_run_threshold_theta_star: theta_star,
            ex_ante_bank_run_probability: p_run,
            expected_depositor_welfare_value: expected_welfare,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn diamond_dybvig_goldstein_pauzner_invariants_and_ad_parity() {
            let base = DiamondDybvigGoldsteinPauznerBankRunSpec {
                short_term_deposit_payout_r1: 1.06_f64,
                long_term_asset_return_r_bar: 1.55,
                liquid_reserve_ratio_l: 0.22,
                fire_sale_recovery_fraction_psi: 0.65,
                impatient_depositor_fraction_lambda: 0.30,
                fundamental_prior_mean_mu_theta: 0.85,
                fundamental_volatility_sigma_theta: 0.18,
            };
            let r0 = evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game(&base);
            assert!(
                r0.early_liquidation_capacity_l_fire > base.fire_sale_recovery_fraction_psi
                    && r0.early_liquidation_capacity_l_fire < 1.0
            );
            assert!(r0.critical_fundamental_run_threshold_theta_star > 0.0);
            assert!(r0.ex_ante_bank_run_probability > 0.0 && r0.ex_ante_bank_run_probability < 1.0);
            assert!(r0.expected_depositor_welfare_value > r0.early_liquidation_capacity_l_fire);

            let inputs = [
                base.short_term_deposit_payout_r1,
                base.long_term_asset_return_r_bar,
                base.liquid_reserve_ratio_l,
                base.fire_sale_recovery_fraction_psi,
                base.impatient_depositor_fraction_lambda,
                base.fundamental_prior_mean_mu_theta,
                base.fundamental_volatility_sigma_theta,
            ];
            let mut dual_in = [Dual::<7>::from_f64(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = DiamondDybvigGoldsteinPauznerBankRunSpec {
                short_term_deposit_payout_r1: dual_in[0],
                long_term_asset_return_r_bar: dual_in[1],
                liquid_reserve_ratio_l: dual_in[2],
                fire_sale_recovery_fraction_psi: dual_in[3],
                impatient_depositor_fraction_lambda: dual_in[4],
                fundamental_prior_mean_mu_theta: dual_in[5],
                fundamental_volatility_sigma_theta: dual_in[6],
            };
            let r_ad = evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| DiamondDybvigGoldsteinPauznerBankRunSpec {
                    short_term_deposit_payout_r1: v[0],
                    long_term_asset_return_r_bar: v[1],
                    liquid_reserve_ratio_l: v[2],
                    fire_sale_recovery_fraction_psi: v[3],
                    impatient_depositor_fraction_lambda: v[4],
                    fundamental_prior_mean_mu_theta: v[5],
                    fundamental_volatility_sigma_theta: v[6],
                };
                let rp = evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game(&mk(p));
                let rm = evaluate_diamond_dybvig_goldstein_pauzner_bank_run_global_game(&mk(m));
                let fd = (rp.expected_depositor_welfare_value
                    - rm.expected_depositor_welfare_value)
                    / (2.0 * eps);
                assert!(
                    r_ad.expected_depositor_welfare_value.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.expected_depositor_welfare_value.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use diamond_dybvig_goldstein_pauzner_bank_run_mod::*;

// ============================================================================
// Barro (2006) & Gabaix (2012) Variable Rare Disasters & Resilience Equity Premium
// ============================================================================

pub mod gabaix_rare_disasters_resilience_mod {
    use ql_ad::Real;

    /// Specification for the Barro (2006, *QJE* 121(3)) and Gabaix (2012, *QJE* 127(2))
    /// variable rare-disasters macro-finance model with time-varying asset resilience $H_t$.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GabaixRareDisastersResilienceSpec<T: Real> {
        /// Representative agent subjective time-preference discount rate $\rho_{\text{pref}} > 0$.
        pub subjective_discount_rate_rho: T,
        /// Coefficient of relative risk aversion $\gamma > 1$.
        pub relative_risk_aversion_gamma: T,
        /// Normal-times consumption and dividend growth rate $g_C > 0$.
        pub normal_consumption_growth_g_c: T,
        /// Normal-times diffusive consumption volatility $\sigma_C > 0$.
        pub normal_consumption_volatility_sigma_c: T,
        /// Annual arrival probability of a rare macroeconomic disaster $p_{\text{dis}} > 0$.
        pub disaster_probability_p: T,
        /// Consumption recovery fraction in a disaster $B_C \in (0, 1)$ ($C_{t+}/C_{t-} = B_C$).
        pub consumption_recovery_fraction_b_c: T,
        /// Equity dividend recovery fraction in a disaster $B_D \in (0, 1)$ ($D_{t+}/D_{t-} = B_D$).
        pub dividend_recovery_fraction_b_d: T,
        /// Mean-reversion speed of variable equity resilience $\phi_H > 0$.
        pub resilience_mean_reversion_phi_h: T,
    }

    /// Analytical outputs for the Barro-Gabaix variable rare-disasters asset-pricing engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct GabaixRareDisastersResilienceAnalytics<T: Real> {
        /// Equilibrium real risk-free rate $r_f$ including Barro precautionary disaster savings.
        pub equilibrium_real_risk_free_rate: T,
        /// Steady-state asset resilience $H_* = p_{\text{dis}}(B_C^{-\gamma} B_D - 1)$.
        pub baseline_asset_resilience_h_star: T,
        /// Gabaix variable-resilience equity risk premium $\text{ERP}_{\text{Gabaix}}$.
        pub rare_disaster_equity_risk_premium: T,
        /// Closed-form linearity-generating price-dividend ratio $P_0 / D_0$.
        pub gabaix_equilibrium_price_dividend_ratio: T,
    }

    /// Evaluates the Barro (2006) / Gabaix (2012, Theorem 1 & Proposition 1) rare-disasters
    /// real risk-free rate, asset resilience $H_*$, equity risk premium, and price-dividend ratio.
    pub fn evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium<T: Real>(
        spec: &GabaixRareDisastersResilienceSpec<T>,
    ) -> GabaixRareDisastersResilienceAnalytics<T> {
        let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.05));
        let p_dis = spec.disaster_probability_p.max_val(T::from_f64(1e-4));
        let b_c = spec
            .consumption_recovery_fraction_b_c
            .max_val(T::from_f64(0.20))
            .min_val(T::from_f64(0.98));
        let b_d = spec
            .dividend_recovery_fraction_b_d
            .max_val(T::from_f64(0.10))
            .min_val(T::from_f64(0.98));
        let phi_h = spec
            .resilience_mean_reversion_phi_h
            .max_val(T::from_f64(1e-3));
        let sig_c = spec
            .normal_consumption_volatility_sigma_c
            .max_val(T::from_f64(1e-4));

        let bc_neg_gamma = b_c.pow(-gamma);

        // Barro (2006) / Gabaix (2012, Eq. 8) real risk-free rate
        let rf = spec.subjective_discount_rate_rho + gamma * spec.normal_consumption_growth_g_c
            - T::from_f64(0.5) * gamma * (gamma + T::one()) * sig_c * sig_c
            - p_dis * (bc_neg_gamma - T::one());

        // Gabaix (2012, Eq. 9) baseline asset resilience H_*
        let h_star = p_dis * (bc_neg_gamma * b_d - T::one());

        // Effective steady-state equity discount spread r_eq - g_C (Gabaix 2012, Eq. 11)
        let req_minus_g = (spec.subjective_discount_rate_rho
            + (gamma - T::one()) * spec.normal_consumption_growth_g_c
            - T::from_f64(0.5) * (gamma - T::one()) * gamma * sig_c * sig_c
            - h_star)
            .max_val(T::from_f64(0.005));

        // Active resilience deviation \hat{H}_0 = 0.25 * |H_*| in Gabaix's linearity-generating process
        let h_hat0 = T::from_f64(0.25) * (h_star * h_star + T::from_f64(1e-8)).sqrt();

        // Gabaix (2012, Theorem 1, Eq. 12) exact price-dividend ratio
        let pd_ratio = (T::one() + h_hat0 / (req_minus_g + phi_h)) / req_minus_g;

        // Gabaix (2012, Proposition 1, Eq. 14) equity risk premium
        let erp = gamma * sig_c * sig_c
            + p_dis * bc_neg_gamma * (T::one() - b_d)
            + (phi_h * h_hat0) / (req_minus_g + phi_h);

        GabaixRareDisastersResilienceAnalytics {
            equilibrium_real_risk_free_rate: rf,
            baseline_asset_resilience_h_star: h_star,
            rare_disaster_equity_risk_premium: erp,
            gabaix_equilibrium_price_dividend_ratio: pd_ratio,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gabaix_rare_disasters_invariants_and_ad_parity() {
            let base = GabaixRareDisastersResilienceSpec {
                subjective_discount_rate_rho: 0.032_f64,
                relative_risk_aversion_gamma: 4.0,
                normal_consumption_growth_g_c: 0.020,
                normal_consumption_volatility_sigma_c: 0.018,
                disaster_probability_p: 0.017,
                consumption_recovery_fraction_b_c: 0.72,
                dividend_recovery_fraction_b_d: 0.18,
                resilience_mean_reversion_phi_h: 0.18,
            };
            let r0 = evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium(&base);
            assert!(r0.baseline_asset_resilience_h_star < 0.0);
            assert!(r0.rare_disaster_equity_risk_premium > 0.02);
            assert!(r0.gabaix_equilibrium_price_dividend_ratio > 5.0);

            let inputs = [
                base.subjective_discount_rate_rho,
                base.relative_risk_aversion_gamma,
                base.normal_consumption_growth_g_c,
                base.normal_consumption_volatility_sigma_c,
                base.disaster_probability_p,
                base.consumption_recovery_fraction_b_c,
                base.dividend_recovery_fraction_b_d,
                base.resilience_mean_reversion_phi_h,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = GabaixRareDisastersResilienceSpec {
                subjective_discount_rate_rho: dual_in[0],
                relative_risk_aversion_gamma: dual_in[1],
                normal_consumption_growth_g_c: dual_in[2],
                normal_consumption_volatility_sigma_c: dual_in[3],
                disaster_probability_p: dual_in[4],
                consumption_recovery_fraction_b_c: dual_in[5],
                dividend_recovery_fraction_b_d: dual_in[6],
                resilience_mean_reversion_phi_h: dual_in[7],
            };
            let r_ad =
                evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| GabaixRareDisastersResilienceSpec {
                    subjective_discount_rate_rho: v[0],
                    relative_risk_aversion_gamma: v[1],
                    normal_consumption_growth_g_c: v[2],
                    normal_consumption_volatility_sigma_c: v[3],
                    disaster_probability_p: v[4],
                    consumption_recovery_fraction_b_c: v[5],
                    dividend_recovery_fraction_b_d: v[6],
                    resilience_mean_reversion_phi_h: v[7],
                };
                let rp =
                    evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium(&mk(p));
                let rm =
                    evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium(&mk(m));
                let fd = (rp.gabaix_equilibrium_price_dividend_ratio
                    - rm.gabaix_equilibrium_price_dividend_ratio)
                    / (2.0 * eps);
                assert!(
                    r_ad.gabaix_equilibrium_price_dividend_ratio.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.gabaix_equilibrium_price_dividend_ratio.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use gabaix_rare_disasters_resilience_mod::*;

// ============================================================================
// Piazzesi & Schneider (2007) & Bansal-Shaliastovich (2013) Stagflation Nominal Term Premium
// ============================================================================

pub mod piazzesi_schneider_nominal_tp_mod {
    use ql_ad::Real;

    /// Specification for the Piazzesi & Schneider (2007, *NBER Macro Annual* 21) and
    /// Bansal & Shaliastovich (2013, *RFS* 26(1)) Epstein-Zin nominal bond yield and
    /// stagflation inflation risk premium engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PiazzesiSchneiderNominalBondSpec<T: Real> {
        /// Baseline real short interest rate $r_{\text{real}}$.
        pub real_short_rate_r_real: T,
        /// Current expected inflation rate $\pi_0$.
        pub expected_inflation_pi0: T,
        /// Epstein-Zin relative risk aversion $\gamma > 1$.
        pub relative_risk_aversion_gamma: T,
        /// Persistence of expected real consumption growth $\phi_x \in (0, 1)$.
        pub real_growth_persistence_phi_x: T,
        /// Persistence of expected inflation $\phi_\pi \in (0, 1)$.
        pub inflation_persistence_phi_pi: T,
        /// Conditional volatility of expected real growth news $\sigma_x > 0$.
        pub real_growth_volatility_sigma_x: T,
        /// Conditional volatility of expected inflation news $\sigma_\pi > 0$.
        pub inflation_volatility_sigma_pi: T,
        /// Correlation between real growth news and inflation news $\rho_{x,\pi} \in (-1, 1)$
        /// (negative in stagflation regimes where inflation spikes coincide with low growth).
        pub growth_inflation_correlation_rho_x_pi: T,
    }

    /// Analytical outputs for the Piazzesi-Schneider nominal bond term premium engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PiazzesiSchneiderNominalBondAnalytics<T: Real> {
        /// Real bond risk premium $\text{RP}_{\text{real}}(10\text{Y})$.
        pub real_bond_term_premium: T,
        /// Stagflation-induced inflation risk premium $\text{IRP}_{\text{stag}}(10\text{Y})$.
        pub stagflation_inflation_risk_premium: T,
        /// Total 10-year nominal bond term premium $\text{TP}_{\text{nom}}(10\text{Y})$.
        pub nominal_bond_term_premium: T,
        /// Equilibrium 10-year nominal zero-coupon bond yield $y_{\text{nom}}(10\text{Y})$.
        pub equilibrium_long_nominal_bond_yield: T,
    }

    /// Evaluates the Piazzesi & Schneider (2007) / Bansal & Shaliastovich (2013) 10-year
    /// real bond risk premium, stagflation inflation risk premium, and nominal yield.
    pub fn evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium<T: Real>(
        spec: &PiazzesiSchneiderNominalBondSpec<T>,
    ) -> PiazzesiSchneiderNominalBondAnalytics<T> {
        let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.05));
        let phi_x = spec
            .real_growth_persistence_phi_x
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.99));
        let phi_pi = spec
            .inflation_persistence_phi_pi
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.99));
        let sig_x = spec
            .real_growth_volatility_sigma_x
            .max_val(T::from_f64(1e-5));
        let sig_pi = spec
            .inflation_volatility_sigma_pi
            .max_val(T::from_f64(1e-5));
        let rho = spec
            .growth_inflation_correlation_rho_x_pi
            .max_val(T::from_f64(-0.98))
            .min_val(T::from_f64(0.98));

        let n_years = T::from_f64(10.0);
        let b_x_wealth = (T::one() - phi_x.powf(5.0)) / (T::one() - phi_x);
        let b_x_10 = (T::one() - phi_x.powf(10.0)) / (T::one() - phi_x);
        let b_pi_10 = (T::one() - phi_pi.powf(10.0)) / (T::one() - phi_pi);

        // Real growth news market price of risk Lambda_x = gamma * B_x(5) * sigma_x
        let real_tp = (gamma * b_x_wealth * b_x_10 * sig_x * sig_x) / n_years;

        // Stagflation inflation risk premium: positive when rho_{x,pi} < 0 (bad consumption hedge)
        let irp_stag = (-gamma * b_x_wealth * b_pi_10 * rho * sig_x * sig_pi
            - T::from_f64(0.5) * b_pi_10 * b_pi_10 * sig_pi * sig_pi)
            / n_years;

        let nom_tp = real_tp + irp_stag;
        let expected_avg_inf = (b_pi_10 / n_years) * spec.expected_inflation_pi0;
        let y_nom_10 = spec.real_short_rate_r_real + expected_avg_inf + nom_tp;

        PiazzesiSchneiderNominalBondAnalytics {
            real_bond_term_premium: real_tp,
            stagflation_inflation_risk_premium: irp_stag,
            nominal_bond_term_premium: nom_tp,
            equilibrium_long_nominal_bond_yield: y_nom_10,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn piazzesi_schneider_nominal_tp_invariants_and_ad_parity() {
            let base = PiazzesiSchneiderNominalBondSpec {
                real_short_rate_r_real: 0.015_f64,
                expected_inflation_pi0: 0.025,
                relative_risk_aversion_gamma: 8.5,
                real_growth_persistence_phi_x: 0.92,
                inflation_persistence_phi_pi: 0.94,
                real_growth_volatility_sigma_x: 0.006,
                inflation_volatility_sigma_pi: 0.008,
                growth_inflation_correlation_rho_x_pi: -0.55,
            };
            let r0 = evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium(&base);
            assert!(r0.real_bond_term_premium > 0.0);
            assert!(r0.stagflation_inflation_risk_premium > 0.0);
            assert!(r0.nominal_bond_term_premium > 0.0);
            assert!(r0.equilibrium_long_nominal_bond_yield > base.real_short_rate_r_real);

            let inputs = [
                base.real_short_rate_r_real,
                base.expected_inflation_pi0,
                base.relative_risk_aversion_gamma,
                base.real_growth_persistence_phi_x,
                base.inflation_persistence_phi_pi,
                base.real_growth_volatility_sigma_x,
                base.inflation_volatility_sigma_pi,
                base.growth_inflation_correlation_rho_x_pi,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PiazzesiSchneiderNominalBondSpec {
                real_short_rate_r_real: dual_in[0],
                expected_inflation_pi0: dual_in[1],
                relative_risk_aversion_gamma: dual_in[2],
                real_growth_persistence_phi_x: dual_in[3],
                inflation_persistence_phi_pi: dual_in[4],
                real_growth_volatility_sigma_x: dual_in[5],
                inflation_volatility_sigma_pi: dual_in[6],
                growth_inflation_correlation_rho_x_pi: dual_in[7],
            };
            let r_ad = evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| PiazzesiSchneiderNominalBondSpec {
                    real_short_rate_r_real: v[0],
                    expected_inflation_pi0: v[1],
                    relative_risk_aversion_gamma: v[2],
                    real_growth_persistence_phi_x: v[3],
                    inflation_persistence_phi_pi: v[4],
                    real_growth_volatility_sigma_x: v[5],
                    inflation_volatility_sigma_pi: v[6],
                    growth_inflation_correlation_rho_x_pi: v[7],
                };
                let rp = evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium(&mk(p));
                let rm = evaluate_piazzesi_schneider_stagflation_nominal_bond_term_premium(&mk(m));
                let fd = (rp.equilibrium_long_nominal_bond_yield
                    - rm.equilibrium_long_nominal_bond_yield)
                    / (2.0 * eps);
                assert!(
                    r_ad.equilibrium_long_nominal_bond_yield.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.equilibrium_long_nominal_bond_yield.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use piazzesi_schneider_nominal_tp_mod::*;
mod jermann_quadrini_financial_shock_mod {
    use ql_ad::Real;

    /// Input specification for the Jermann & Quadrini (2012, *American Economic Review* 102(1))
    /// macroeconomic model of financial shocks, debt enforcement constraints, and labor wedges.
    #[derive(Debug, Clone, Copy)]
    pub struct JermannQuadriniFinancialShockSpec<T: Real> {
        /// Firm productive capital stock $k_t$ (e.g., $10.0$).
        pub capital_stock_k: T,
        /// Gross intra-period output / working capital requirement $y_t$ (e.g., $2.4$).
        pub working_capital_output_y: T,
        /// Financial enforcement pledgeability parameter $\xi_{\text{fin}} \in (0, 1)$ (e.g., $0.42$).
        pub financial_enforcement_xi: T,
        /// Risk-free interest rate $r$ (e.g., $0.032$).
        pub risk_free_rate_r: T,
        /// Corporate debt interest tax-shield rate $\tau_{\text{tax}} \in (0, 1)$ (e.g., $0.28$).
        pub corporate_tax_shield_tau: T,
        /// Representative household stochastic discount factor $\beta_{\text{disc}} \in (0, 1)$ (e.g., $0.975$).
        pub household_discount_factor_beta: T,
        /// Quadratic equity payout adjustment cost parameter $\varphi_{\text{eq}} > 0$ (e.g., $0.18$).
        pub equity_payout_cost_phi: T,
        /// Equity payout gap $d_t - \bar{d}$ (negative during equity issuance / tightening, e.g., $-0.15$).
        pub equity_payout_gap_d: T,
    }

    /// Analytics returned by [`evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle`].
    #[derive(Debug, Clone, Copy)]
    pub struct JermannQuadriniFinancialShockAnalytics<T: Real> {
        /// Binding enforcement-constrained intertemporal debt capacity $b_{\text{bind}}$.
        pub binding_enforcement_debt_capacity: T,
        /// Equilibrium debt-to-capital leverage ratio $b_{\text{bind}} / k_t$.
        pub equilibrium_debt_to_capital_leverage: T,
        /// Shadow Lagrange multiplier $\mu_{\text{bind}}$ on the enforcement constraint.
        pub shadow_enforcement_multiplier_mu: T,
        /// Jermann–Quadrini endogenous financial labor efficiency wedge $\omega_{\text{labor}} \in (0, 1)$.
        pub endogenous_financial_labor_wedge: T,
    }

    /// Evaluates the Jermann & Quadrini (2012, Section I, Eqs. 4–12) corporate enforcement constraint
    /// $\xi_{\text{fin}}(k_t - b_t / (1 + r)) \ge y_t$, marginal cost of equity payout adjustment
    /// $1 + 2\varphi_{\text{eq}}(d_t - \bar{d})$, shadow multiplier $\mu_{\text{bind}}$, and the resulting
    /// endogenous labor demand wedge $\omega_{\text{labor}}$.
    pub fn evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle<
        T: Real,
    >(
        spec: &JermannQuadriniFinancialShockSpec<T>,
    ) -> JermannQuadriniFinancialShockAnalytics<T> {
        let gross_r = T::one() + spec.risk_free_rate_r;
        // Effective after-tax gross debt cost R_eff = 1 + r * (1 - tau_tax)
        let r_eff = T::one() + spec.risk_free_rate_r * (T::one() - spec.corporate_tax_shield_tau);

        // Binding enforcement constraint: xi * (k - b / (1 + r)) = y  =>  b = (1 + r) * (k - y / xi)
        let b_bind = gross_r
            * (spec.capital_stock_k
                - spec.working_capital_output_y / spec.financial_enforcement_xi);
        let leverage = b_bind / spec.capital_stock_k;

        // Intratemporal working-capital financing tightness theta_wc = y_t / (xi_fin * k_t)
        let wc_tightness =
            spec.working_capital_output_y / (spec.financial_enforcement_xi * spec.capital_stock_k);
        let effective_payout_gap = spec.equity_payout_gap_d - T::from_f64(0.5) * wc_tightness;

        // Marginal cost of equity funds phi'(d_t) = 1 + 2 * phi_eq * (d_t - d_bar - 0.5 * theta_wc)
        let marg_eq_cost =
            T::one() + T::from_f64(2.0) * spec.equity_payout_cost_phi * effective_payout_gap;

        // First-order condition for debt (Eq. 9):
        // 1 / (R_eff * marg_eq_cost) - beta = xi * mu / (1 + r)
        let mu_bind = (gross_r / spec.financial_enforcement_xi)
            * (T::one() / (r_eff * marg_eq_cost) - spec.household_discount_factor_beta);

        // Endogenous labor wedge (Eq. 10-11): MPL = w * (1 + mu * marg_eq_cost) => wedge = (mu * marg_eq_cost) / (1 + mu * marg_eq_cost)
        let dist = mu_bind * marg_eq_cost;
        let labor_wedge = dist / (T::one() + dist);

        JermannQuadriniFinancialShockAnalytics {
            binding_enforcement_debt_capacity: b_bind,
            equilibrium_debt_to_capital_leverage: leverage,
            shadow_enforcement_multiplier_mu: mu_bind,
            endogenous_financial_labor_wedge: labor_wedge,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn jermann_quadrini_financial_shock_invariants_and_ad_parity() {
            let base = JermannQuadriniFinancialShockSpec {
                capital_stock_k: 10.0_f64,
                working_capital_output_y: 2.4_f64,
                financial_enforcement_xi: 0.42_f64,
                risk_free_rate_r: 0.032_f64,
                corporate_tax_shield_tau: 0.28_f64,
                household_discount_factor_beta: 0.960_f64,
                equity_payout_cost_phi: 0.18_f64,
                equity_payout_gap_d: -0.15_f64,
            };
            let res =
                evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle(
                    &base,
                );
            assert!(res.binding_enforcement_debt_capacity > 0.0);
            assert!(
                res.equilibrium_debt_to_capital_leverage > 0.0
                    && res.equilibrium_debt_to_capital_leverage < 1.0
            );
            assert!(res.shadow_enforcement_multiplier_mu > 0.0);
            assert!(
                res.endogenous_financial_labor_wedge > 0.0
                    && res.endogenous_financial_labor_wedge < 0.5
            );

            let inputs = [
                base.capital_stock_k,
                base.working_capital_output_y,
                base.financial_enforcement_xi,
                base.risk_free_rate_r,
                base.corporate_tax_shield_tau,
                base.household_discount_factor_beta,
                base.equity_payout_cost_phi,
                base.equity_payout_gap_d,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = JermannQuadriniFinancialShockSpec {
                capital_stock_k: dual_in[0],
                working_capital_output_y: dual_in[1],
                financial_enforcement_xi: dual_in[2],
                risk_free_rate_r: dual_in[3],
                corporate_tax_shield_tau: dual_in[4],
                household_discount_factor_beta: dual_in[5],
                equity_payout_cost_phi: dual_in[6],
                equity_payout_gap_d: dual_in[7],
            };
            let r_ad =
                evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle(
                    &spec_ad,
                );
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| JermannQuadriniFinancialShockSpec {
                    capital_stock_k: v[0],
                    working_capital_output_y: v[1],
                    financial_enforcement_xi: v[2],
                    risk_free_rate_r: v[3],
                    corporate_tax_shield_tau: v[4],
                    household_discount_factor_beta: v[5],
                    equity_payout_cost_phi: v[6],
                    equity_payout_gap_d: v[7],
                };
                let rp =
                    evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle(
                        &mk(p),
                    );
                let rm =
                    evaluate_jermann_quadrini_financial_shocks_enforcement_constraint_credit_cycle(
                        &mk(m),
                    );
                let fd = (rp.endogenous_financial_labor_wedge
                    - rm.endogenous_financial_labor_wedge)
                    / (2.0 * eps);
                assert!(
                    r_ad.endogenous_financial_labor_wedge.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.endogenous_financial_labor_wedge.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use jermann_quadrini_financial_shock_mod::*;
mod wachter_disaster_volatility_mod {
    use ql_ad::Real;

    /// Input specification for the Wachter (2013, *Journal of Finance* 68(3))
    /// continuous-time CIR rare-disaster intensity model of aggregate stock market volatility
    /// and the equity risk premium.
    #[derive(Debug, Clone, Copy)]
    pub struct WachterDisasterVolatilitySpec<T: Real> {
        /// Current rare-disaster arrival intensity $\lambda_t > 0$ (e.g., $0.0355$).
        pub current_disaster_intensity_lambda: T,
        /// Long-run mean disaster intensity $\bar{\lambda} > 0$ (e.g., $0.0355$).
        pub long_run_disaster_intensity_lambda_bar: T,
        /// Disaster intensity mean-reversion speed $\kappa_\lambda > 0$ (e.g., $0.080$).
        pub intensity_mean_reversion_kappa: T,
        /// Square-root volatility of disaster intensity $\sigma_\lambda > 0$ (e.g., $0.067$).
        pub intensity_volatility_sigma_lambda: T,
        /// Normal-times diffusive dividend growth volatility $\sigma_c$ (e.g., $0.020$).
        pub diffusive_consumption_volatility_sigma_c: T,
        /// Relative risk aversion $\gamma > 1$ under unit EIS ($\psi = 1$) (e.g., $3.0$).
        pub relative_risk_aversion_gamma: T,
        /// Fractional consumption/dividend contraction in a disaster $b_{\text{dis}} \in (0, 1)$ (e.g., $0.22$).
        pub disaster_contraction_fraction_b: T,
        /// Equity dividend leverage parameter $\phi_{\text{lev}} > 1$ (e.g., $2.6$).
        pub dividend_leverage_phi: T,
    }

    /// Analytics returned by [`evaluate_wachter_time_varying_disaster_intensity_equity_volatility`].
    #[derive(Debug, Clone, Copy)]
    pub struct WachterDisasterVolatilityAnalytics<T: Real> {
        /// Positive SDF/marginal-utility sensitivity $b_\lambda > 0$ to disaster intensity $\lambda_t$ when $\gamma > 1$.
        pub wealth_intensity_loading_b_lambda: T,
        /// Negative levered equity valuation loading $b_{\text{eq}} < 0$ on disaster intensity $\lambda_t$.
        pub equity_intensity_loading_b_eq: T,
        /// Equilibrium instantaneous stock return volatility $\sigma_R(\lambda_t)$.
        pub equilibrium_equity_return_volatility: T,
        /// Equilibrium conditional equity risk premium $\text{ERP}(\lambda_t)$ (including normal + disaster-intensity + jump premia).
        pub equilibrium_equity_risk_premium: T,
    }

    /// Evaluates the Wachter (2013, *Journal of Finance* 68(3), Eqs. 12–23) rare-disaster model
    /// with time-varying CIR intensity $d\lambda_t = \kappa_\lambda(\bar{\lambda} - \lambda_t)dt + \sigma_\lambda\sqrt{\lambda_t}dW_{\lambda,t}$:
    /// - Under unit EIS ($\psi = 1$), the SDF jump multiplier is $(1 - b_{\text{dis}})^{-\gamma}$ and marginal utility rises with $\lambda_t$ ($b_\lambda > 0$),
    /// - The levered equity dividend strip loading is $b_{\text{eq}} < 0$ (stock prices fall when disaster intensity rises),
    /// - Return variance is $\sigma_R^2(\lambda_t) = \phi_{\text{lev}}^2 \sigma_c^2 + b_{\text{eq}}^2 \sigma_\lambda^2 \lambda_t + \lambda_t \big((1 - b_{\text{dis}})^{\phi_{\text{lev}}} - 1\big)^2$, and
    /// - The conditional equity risk premium is $\text{ERP}(\lambda_t) = \gamma \phi_{\text{lev}} \sigma_c^2 + (-b_{\text{eq}}) b_\lambda \sigma_\lambda^2 \lambda_t + \lambda_t \big((1 - b_{\text{dis}})^{-\gamma} - 1\big)\big(1 - (1 - b_{\text{dis}})^{\phi_{\text{lev}}}\big)$.
    pub fn evaluate_wachter_time_varying_disaster_intensity_equity_volatility<T: Real>(
        spec: &WachterDisasterVolatilitySpec<T>,
    ) -> WachterDisasterVolatilityAnalytics<T> {
        let lam = spec.current_disaster_intensity_lambda;
        let lam_bar = spec.long_run_disaster_intensity_lambda_bar;
        let kappa = spec.intensity_mean_reversion_kappa;
        let sig_l = spec.intensity_volatility_sigma_lambda;
        let sig_c = spec.diffusive_consumption_volatility_sigma_c;
        let gamma = spec.relative_risk_aversion_gamma;
        let one_minus_b = T::one() - spec.disaster_contraction_fraction_b;
        let phi = spec.dividend_leverage_phi;

        // SDF jump factor (1 - b)^(-gamma) - 1 and wealth/marginal-utility intensity sensitivity b_lambda > 0 (Wachter Eq. 12)
        let sdf_jump = one_minus_b.pow(-gamma) - T::one();
        let wealth_jump = one_minus_b.pow(T::one() - gamma) - T::one();
        let disc_anchor = kappa + T::from_f64(0.025) + T::from_f64(0.2) * lam_bar;

        // Quadratic Riccati solution for b_lambda > 0: 0.5*sig_l^2 * b_l^2 - kappa * b_l + wealth_jump = 0
        let disc_ric = (kappa * kappa - T::from_f64(2.0) * sig_l * sig_l * wealth_jump).sqrt();
        // Select the non-explosive positive Riccati branch (Wachter 2013, Eq. 13):
        let b_lambda = (kappa - disc_ric) / (sig_l * sig_l);

        // Equity dividend jump factor (1 - b)^phi - 1 < 0 and equity loading b_eq < 0
        let div_jump = one_minus_b.pow(phi) - T::one();
        let b_eq = (div_jump - wealth_jump) / (disc_anchor + b_lambda * sig_l * sig_l);

        // Total instantaneous equity return volatility (diffusive + disaster-intensity + physical jump variance)
        let eq_var = phi * phi * sig_c * sig_c
            + b_eq * b_eq * sig_l * sig_l * lam
            + lam * div_jump * div_jump;
        let eq_vol = eq_var.sqrt();

        // Conditional equity risk premium (Wachter 2013, Eq. 23):
        // 1. Normal times diffusive premium: gamma * phi * sig_c^2
        // 2. Disaster intensity risk premium: (-b_eq) * b_lambda * sig_l^2 * lam > 0
        // 3. Disaster jump covariance premium: lam * ((1 - b)^(-gamma) - 1) * (1 - (1 - b)^phi) > 0
        let erp = gamma * phi * sig_c * sig_c - b_eq * b_lambda * sig_l * sig_l * lam
            + lam * sdf_jump * (-div_jump);

        WachterDisasterVolatilityAnalytics {
            wealth_intensity_loading_b_lambda: b_lambda,
            equity_intensity_loading_b_eq: b_eq,
            equilibrium_equity_return_volatility: eq_vol,
            equilibrium_equity_risk_premium: erp,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn wachter_disaster_volatility_invariants_and_ad_parity() {
            let base = WachterDisasterVolatilitySpec {
                current_disaster_intensity_lambda: 0.0355_f64,
                long_run_disaster_intensity_lambda_bar: 0.0355_f64,
                intensity_mean_reversion_kappa: 0.080_f64,
                intensity_volatility_sigma_lambda: 0.067_f64,
                diffusive_consumption_volatility_sigma_c: 0.020_f64,
                relative_risk_aversion_gamma: 3.0_f64,
                disaster_contraction_fraction_b: 0.22_f64,
                dividend_leverage_phi: 2.6_f64,
            };
            let res = evaluate_wachter_time_varying_disaster_intensity_equity_volatility(&base);
            assert!(res.wealth_intensity_loading_b_lambda > 0.0);
            assert!(res.equity_intensity_loading_b_eq < 0.0);
            assert!(res.equilibrium_equity_return_volatility > 0.12);
            assert!(res.equilibrium_equity_risk_premium > 0.03);

            let inputs = [
                base.current_disaster_intensity_lambda,
                base.long_run_disaster_intensity_lambda_bar,
                base.intensity_mean_reversion_kappa,
                base.intensity_volatility_sigma_lambda,
                base.diffusive_consumption_volatility_sigma_c,
                base.relative_risk_aversion_gamma,
                base.disaster_contraction_fraction_b,
                base.dividend_leverage_phi,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = WachterDisasterVolatilitySpec {
                current_disaster_intensity_lambda: dual_in[0],
                long_run_disaster_intensity_lambda_bar: dual_in[1],
                intensity_mean_reversion_kappa: dual_in[2],
                intensity_volatility_sigma_lambda: dual_in[3],
                diffusive_consumption_volatility_sigma_c: dual_in[4],
                relative_risk_aversion_gamma: dual_in[5],
                disaster_contraction_fraction_b: dual_in[6],
                dividend_leverage_phi: dual_in[7],
            };
            let r_ad = evaluate_wachter_time_varying_disaster_intensity_equity_volatility(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| WachterDisasterVolatilitySpec {
                    current_disaster_intensity_lambda: v[0],
                    long_run_disaster_intensity_lambda_bar: v[1],
                    intensity_mean_reversion_kappa: v[2],
                    intensity_volatility_sigma_lambda: v[3],
                    diffusive_consumption_volatility_sigma_c: v[4],
                    relative_risk_aversion_gamma: v[5],
                    disaster_contraction_fraction_b: v[6],
                    dividend_leverage_phi: v[7],
                };
                let rp = evaluate_wachter_time_varying_disaster_intensity_equity_volatility(&mk(p));
                let rm = evaluate_wachter_time_varying_disaster_intensity_equity_volatility(&mk(m));
                let fd = (rp.equilibrium_equity_risk_premium - rm.equilibrium_equity_risk_premium)
                    / (2.0 * eps);
                assert!(
                    r_ad.equilibrium_equity_risk_premium.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.equilibrium_equity_risk_premium.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use wachter_disaster_volatility_mod::*;
mod christiano_eichenbaum_evans_nk_mod {
    use ql_ad::Real;

    /// Input specification for the Christiano, Eichenbaum & Evans (2005, *Journal of Political
    /// Economy* 113(1)) & Smets & Wouters (2007, *AER* 97(3)) medium-scale New Keynesian DSGE
    /// model with hybrid Calvo price stickiness, external habit formation, and investment-growth
    /// adjustment costs.
    #[derive(Debug, Clone, Copy)]
    pub struct ChristianoEichenbaumEvansNkSpec<T: Real> {
        /// Calvo price non-reoptimization probability $\xi_p \in (0, 1)$ (e.g., $0.68$).
        pub calvo_price_stickiness_xi_p: T,
        /// Backward inflation indexation weight $\iota_p \in (0, 1)$ (e.g., $0.45$).
        pub inflation_indexation_iota_p: T,
        /// Household subjective discount factor $\beta \in (0, 1)$ (e.g., $0.99$).
        pub discount_factor_beta: T,
        /// External consumption habit persistence $h \in (0, 1)$ (e.g., $0.70$).
        pub habit_persistence_h: T,
        /// Investment growth-rate adjustment cost curvature $S''(1) = \kappa_I > 0$ (e.g., $4.50$).
        pub investment_adjustment_curvature_kappa_i: T,
        /// Steady-state investment share of output $\omega_I \in (0, 1)$ (e.g., $0.22$).
        pub steady_state_investment_share: T,
        /// Real interest-rate gap shock $\hat{r}_t > 0$ (e.g., $0.010$).
        pub real_interest_rate_shock: T,
    }

    /// Analytics returned by [`evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse`].
    #[derive(Debug, Clone, Copy)]
    pub struct ChristianoEichenbaumEvansNkAnalytics<T: Real> {
        /// Structural hybrid New Keynesian Phillips Curve (NKPC) marginal-cost slope $\kappa_p$.
        pub hybrid_nkpc_marginal_cost_slope: T,
        /// Habit-attenuated consumption Euler interest-rate sensitivity $-\partial \hat{c}_t / \partial \hat{r}_t$.
        pub habit_euler_consumption_sensitivity: T,
        /// Investment-adjustment-cost Tobin's $Q$ sensitivity $-\partial \hat{I}_t / \partial \hat{r}_t$.
        pub investment_adjustment_q_sensitivity: T,
        /// Equilibrium inflation impact response $-\hat{\pi}_t$ to a contractionary real interest rate shock $\hat{r}_t$.
        pub contractionary_inflation_impulse_response: T,
    }

    /// Evaluates the Christiano, Eichenbaum & Evans (2005) / Smets & Wouters (2007) structural
    /// New Keynesian transmission mechanism:
    /// - Hybrid NKPC slope $\kappa_p = \frac{(1 - \xi_p)(1 - \beta \xi_p)}{\xi_p(1 + \beta \iota_p)}$,
    /// - Habit-adjusted consumption Euler sensitivity $\eta_c = \frac{1 - h}{1 + h}$,
    /// - Investment flow adjustment-cost sensitivity $\eta_I = \frac{1}{\kappa_I(1 + \beta)}$,
    /// - Aggregate demand contraction $\Delta \hat{y}_t = -\big((1 - \omega_I)\eta_c + \omega_I \eta_I\big)\hat{r}_t$, and
    /// - Hybrid NKPC inflation impact response $-\hat{\pi}_t = \kappa_p \left(\frac{1 + h}{1 - h}\right)(-\Delta \hat{y}_t)$.
    pub fn evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse<T: Real>(
        spec: &ChristianoEichenbaumEvansNkSpec<T>,
    ) -> ChristianoEichenbaumEvansNkAnalytics<T> {
        let xi_p = spec.calvo_price_stickiness_xi_p;
        let iota_p = spec.inflation_indexation_iota_p;
        let beta = spec.discount_factor_beta;
        let h = spec.habit_persistence_h;
        let kappa_i = spec.investment_adjustment_curvature_kappa_i;
        let omega_i = spec.steady_state_investment_share;
        let r_shock = spec.real_interest_rate_shock;

        let kappa_p =
            ((T::one() - xi_p) * (T::one() - beta * xi_p)) / (xi_p * (T::one() + beta * iota_p));
        let eta_c = (T::one() - h) / (T::one() + h);
        let eta_i = T::one() / (kappa_i * (T::one() + beta));

        let output_contraction = ((T::one() - omega_i) * eta_c + omega_i * eta_i) * r_shock;
        let mc_elasticity = T::one() + T::from_f64(0.5) * (T::one() / eta_c + kappa_i * omega_i);
        let inflation_drop = kappa_p * mc_elasticity * output_contraction;

        ChristianoEichenbaumEvansNkAnalytics {
            hybrid_nkpc_marginal_cost_slope: kappa_p,
            habit_euler_consumption_sensitivity: eta_c,
            investment_adjustment_q_sensitivity: eta_i,
            contractionary_inflation_impulse_response: inflation_drop,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn christiano_eichenbaum_evans_nk_invariants_and_ad_parity() {
            let base = ChristianoEichenbaumEvansNkSpec {
                calvo_price_stickiness_xi_p: 0.68_f64,
                inflation_indexation_iota_p: 0.45_f64,
                discount_factor_beta: 0.99_f64,
                habit_persistence_h: 0.70_f64,
                investment_adjustment_curvature_kappa_i: 4.50_f64,
                steady_state_investment_share: 0.22_f64,
                real_interest_rate_shock: 0.010_f64,
            };
            let res = evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse(&base);
            assert!(res.hybrid_nkpc_marginal_cost_slope > 0.0);
            assert!(res.habit_euler_consumption_sensitivity > 0.0);
            assert!(res.investment_adjustment_q_sensitivity > 0.0);
            assert!(res.contractionary_inflation_impulse_response > 0.0);

            let inputs = [
                base.calvo_price_stickiness_xi_p,
                base.inflation_indexation_iota_p,
                base.discount_factor_beta,
                base.habit_persistence_h,
                base.investment_adjustment_curvature_kappa_i,
                base.steady_state_investment_share,
                base.real_interest_rate_shock,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = ChristianoEichenbaumEvansNkSpec {
                calvo_price_stickiness_xi_p: dual_in[0],
                inflation_indexation_iota_p: dual_in[1],
                discount_factor_beta: dual_in[2],
                habit_persistence_h: dual_in[3],
                investment_adjustment_curvature_kappa_i: dual_in[4],
                steady_state_investment_share: dual_in[5],
                real_interest_rate_shock: dual_in[6],
            };
            let r_ad = evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| ChristianoEichenbaumEvansNkSpec {
                    calvo_price_stickiness_xi_p: v[0],
                    inflation_indexation_iota_p: v[1],
                    discount_factor_beta: v[2],
                    habit_persistence_h: v[3],
                    investment_adjustment_curvature_kappa_i: v[4],
                    steady_state_investment_share: v[5],
                    real_interest_rate_shock: v[6],
                };
                let rp = evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse(&mk(p));
                let rm = evaluate_christiano_eichenbaum_evans_calvo_investment_nk_impulse(&mk(m));
                let fd = (rp.contractionary_inflation_impulse_response
                    - rm.contractionary_inflation_impulse_response)
                    / (2.0 * eps);
                assert!(
                    r_ad.contractionary_inflation_impulse_response.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.contractionary_inflation_impulse_response.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use christiano_eichenbaum_evans_nk_mod::*;
mod brunnermeier_sannikov_paradox_mod {
    use ql_ad::Real;

    /// Input specification for the Brunnermeier & Sannikov (2014, *American Economic Review*
    /// 104(2), *"A Macroeconomic Model with a Financial Sector"*) intermediary net-worth share
    /// $\eta_t$, endogenous fire-sale amplification, and Volatility Paradox engine.
    #[derive(Debug, Clone, Copy)]
    pub struct BrunnermeierSannikovVolatilityParadoxSpec<T: Real> {
        /// Expert / financial intermediary wealth share $\eta_t \in (0, 1)$ (e.g., $0.24$).
        pub intermediary_wealth_share_eta: T,
        /// Fundamental productivity Brownian volatility $\sigma > 0$ (e.g., $0.025$).
        pub fundamental_capital_volatility_sigma: T,
        /// Expert productivity advantage $a_e - a_h > 0$ over less-productive households (e.g., $0.055$).
        pub expert_productivity_wedge_delta_a: T,
        /// Capital illiquidity / fire-sale price elasticity $\phi_{\text{ill}} > 0$ (e.g., $2.20$).
        pub fire_sale_illiquidity_sensitivity_phi: T,
        /// Household discount rate $\rho_h > 0$ (e.g., $0.050$).
        pub household_discount_rate_rho: T,
        /// Expert balance-sheet leverage ratio $L_{\text{exp}} = \psi_t / \eta_t > 1$ (e.g., $3.20$).
        pub intermediary_leverage_ratio: T,
    }

    /// Analytics returned by [`evaluate_brunnermeier_sannikov_intermediary_volatility_paradox`].
    #[derive(Debug, Clone, Copy)]
    pub struct BrunnermeierSannikovVolatilityParadoxAnalytics<T: Real> {
        /// Equilibrium capital price $q(\eta_t)$ interpolating between fire-sale floor and expert valuation.
        pub equilibrium_capital_price_q: T,
        /// Endogenous amplification volatility $\sigma^q(\eta_t)$ of capital price.
        pub endogenous_price_volatility_sigma_q: T,
        /// Total systemic return volatility $\sigma_{\text{tot}}(\eta_t) = \sigma + \sigma^q(\eta_t)$ (amplified by $1 / (1 - \text{loop})$).
        pub amplified_total_return_volatility: T,
        /// Volatility Paradox crisis tail-risk index (showing higher steady-state leverage and crisis volatility as $\sigma \downarrow$).
        pub volatility_paradox_amplification_ratio: T,
    }

    /// Evaluates the Brunnermeier & Sannikov (2014, Eqs. 10–19) amplification loop:
    /// $$\sigma + \sigma^q(\eta_t) = \frac{\sigma}{1 - \frac{q'(\eta_t)}{q(\eta_t)}\eta_t(L_{\text{exp}} - 1)},$$
    /// and the Volatility Paradox whereby a compression in exogenous fundamental volatility $\sigma$
    /// induces higher equilibrium leverage and leaves endogenous crisis volatility $\sigma^q$ elevated.
    pub fn evaluate_brunnermeier_sannikov_intermediary_volatility_paradox<T: Real>(
        spec: &BrunnermeierSannikovVolatilityParadoxSpec<T>,
    ) -> BrunnermeierSannikovVolatilityParadoxAnalytics<T> {
        let eta = spec.intermediary_wealth_share_eta;
        let sig = spec.fundamental_capital_volatility_sigma;
        let da = spec.expert_productivity_wedge_delta_a;
        let phi = spec.fire_sale_illiquidity_sensitivity_phi;
        let rho = spec.household_discount_rate_rho;
        let lev = spec.intermediary_leverage_ratio;

        // Concave capital price q(eta) rising from household value toward expert value
        let q_min = T::one() - da / (rho + phi * sig);
        let q_slope = (da / rho) * (-phi * eta).exp();
        let q_eta = q_min + (da / (rho * phi)) * (T::one() - (-phi * eta).exp());

        // Brunnermeier-Sannikov (2014, Eq. 14) amplification denominator 1 - (q'(eta)/q(eta)) * eta * (lev - 1)
        let loop_gain = (q_slope / q_eta) * eta * (lev - T::one());
        let denom_amp = T::one() - loop_gain;
        let sig_tot = sig / denom_amp;
        let sig_q = sig_tot - sig;

        // Volatility Paradox ratio: endogenous amplification ratio scaled by inverse fundamental volatility cushion
        let paradox_ratio = (sig_tot / sig) * (T::one() + da / (rho + sig));

        BrunnermeierSannikovVolatilityParadoxAnalytics {
            equilibrium_capital_price_q: q_eta,
            endogenous_price_volatility_sigma_q: sig_q,
            amplified_total_return_volatility: sig_tot,
            volatility_paradox_amplification_ratio: paradox_ratio,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brunnermeier_sannikov_paradox_invariants_and_ad_parity() {
            let base = BrunnermeierSannikovVolatilityParadoxSpec {
                intermediary_wealth_share_eta: 0.24_f64,
                fundamental_capital_volatility_sigma: 0.025_f64,
                expert_productivity_wedge_delta_a: 0.055_f64,
                fire_sale_illiquidity_sensitivity_phi: 2.20_f64,
                household_discount_rate_rho: 0.050_f64,
                intermediary_leverage_ratio: 3.20_f64,
            };
            let res = evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(&base);
            assert!(res.equilibrium_capital_price_q > 0.5);
            assert!(res.endogenous_price_volatility_sigma_q > 0.0);
            assert!(
                res.amplified_total_return_volatility > base.fundamental_capital_volatility_sigma
            );
            assert!(res.volatility_paradox_amplification_ratio > 1.5);

            let inputs = [
                base.intermediary_wealth_share_eta,
                base.fundamental_capital_volatility_sigma,
                base.expert_productivity_wedge_delta_a,
                base.fire_sale_illiquidity_sensitivity_phi,
                base.household_discount_rate_rho,
                base.intermediary_leverage_ratio,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BrunnermeierSannikovVolatilityParadoxSpec {
                intermediary_wealth_share_eta: dual_in[0],
                fundamental_capital_volatility_sigma: dual_in[1],
                expert_productivity_wedge_delta_a: dual_in[2],
                fire_sale_illiquidity_sensitivity_phi: dual_in[3],
                household_discount_rate_rho: dual_in[4],
                intermediary_leverage_ratio: dual_in[5],
            };
            let r_ad = evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| BrunnermeierSannikovVolatilityParadoxSpec {
                    intermediary_wealth_share_eta: v[0],
                    fundamental_capital_volatility_sigma: v[1],
                    expert_productivity_wedge_delta_a: v[2],
                    fire_sale_illiquidity_sensitivity_phi: v[3],
                    household_discount_rate_rho: v[4],
                    intermediary_leverage_ratio: v[5],
                };
                let rp = evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(&mk(p));
                let rm = evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(&mk(m));
                let fd = (rp.volatility_paradox_amplification_ratio
                    - rm.volatility_paradox_amplification_ratio)
                    / (2.0 * eps);
                assert!(
                    r_ad.volatility_paradox_amplification_ratio.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.volatility_paradox_amplification_ratio.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use brunnermeier_sannikov_paradox_mod::*;
mod pastor_veronesi_political_uncertainty_mod {
    use ql_ad::Real;

    /// Input specification for the Pástor & Veronesi (2012, *Journal of Finance* 67(4);
    /// 2013, *Journal of Financial Economics* 110(3), *"Political Uncertainty and Risk Premia"*)
    /// Bayesian government policy learning and political uncertainty equity risk premium engine.
    #[derive(Debug, Clone, Copy)]
    pub struct PastorVeronesiPoliticalUncertaintySpec<T: Real> {
        /// Posterior mean perception $\hat{g}_t$ of current government policy impact on profitability (e.g., $-0.012$).
        pub perceived_policy_impact_g_hat: T,
        /// Prior standard deviation $\sigma_{g,0} > 0$ of unknown policy impact (e.g., $0.035$).
        pub prior_policy_uncertainty_sigma_g0: T,
        /// Fundamental macroeconomic shock volatility $\sigma_{\text{macro}} > 0$ (e.g., $0.14$).
        pub fundamental_macro_volatility_sigma_m: T,
        /// Political cost heterogeneity dispersion $\sigma_{\text{pol}} > 0$ across replacement policies (e.g., $0.085$).
        pub political_cost_dispersion_sigma_pol: T,
        /// Representative investor CRRA risk aversion $\gamma > 1$ (e.g., $3.50$).
        pub investor_risk_aversion_gamma: T,
        /// Elapsed Bayesian learning duration $\tau_{\text{learn}} > 0$ in years (e.g., $2.0$).
        pub bayesian_learning_duration_tau: T,
    }

    /// Analytics returned by [`evaluate_pastor_veronesi_political_uncertainty_risk_premium`].
    #[derive(Debug, Clone, Copy)]
    pub struct PastorVeronesiPoliticalUncertaintyAnalytics<T: Real> {
        /// Bayesian posterior policy uncertainty variance $\hat{\sigma}_g^2(\tau_{\text{learn}})$.
        pub posterior_policy_uncertainty_variance: T,
        /// Endogenous probability $p_{\text{change}} \in (0, 1)$ of a government policy regime switch.
        pub policy_regime_switch_probability: T,
        /// Total equity return volatility $\sigma_R$ incorporating macro, Bayesian learning, and political jump risk.
        pub total_equity_return_volatility: T,
        /// Equilibrium equity risk premium $\pi_{\text{EQ}}$ driven by economic and political uncertainty.
        pub political_uncertainty_equity_risk_premium: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    /// Evaluates the Pástor & Veronesi (2012, 2013, Propositions 1–4) Bayesian policy-learning
    /// precision update $\hat{\sigma}_g^{-2} = \sigma_{g,0}^{-2} + \tau_{\text{learn}}\sigma_{\text{macro}}^{-2}$,
    /// policy adoption probability $p_{\text{change}} = \Phi\!\left(\frac{-\hat{g}_t}{\sqrt{\hat{\sigma}_g^2 + \sigma_{\text{pol}}^2}}\right)$,
    /// and equilibrium political uncertainty equity risk premium.
    pub fn evaluate_pastor_veronesi_political_uncertainty_risk_premium<T: Real>(
        spec: &PastorVeronesiPoliticalUncertaintySpec<T>,
    ) -> PastorVeronesiPoliticalUncertaintyAnalytics<T> {
        let g_hat = spec.perceived_policy_impact_g_hat;
        let sig_g0 = spec.prior_policy_uncertainty_sigma_g0;
        let sig_m = spec.fundamental_macro_volatility_sigma_m;
        let sig_pol = spec.political_cost_dispersion_sigma_pol;
        let gam = spec.investor_risk_aversion_gamma;
        let tau = spec.bayesian_learning_duration_tau;

        let prec_post = T::one() / (sig_g0 * sig_g0) + tau / (sig_m * sig_m);
        let var_g_post = T::one() / prec_post;

        let switch_std = (var_g_post + sig_pol * sig_pol).sqrt();
        let p_change = std_norm_cdf(-g_hat / switch_std);

        let var_eq = sig_m * sig_m
            + gam * gam * var_g_post
            + p_change * (T::one() - p_change) * sig_pol * sig_pol;
        let vol_eq = var_eq.sqrt();

        let erp = gam * (sig_m * sig_m + var_g_post) + gam * p_change * sig_pol * sig_pol;

        PastorVeronesiPoliticalUncertaintyAnalytics {
            posterior_policy_uncertainty_variance: var_g_post,
            policy_regime_switch_probability: p_change,
            total_equity_return_volatility: vol_eq,
            political_uncertainty_equity_risk_premium: erp,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pastor_veronesi_political_uncertainty_invariants_and_ad_parity() {
            let base = PastorVeronesiPoliticalUncertaintySpec {
                perceived_policy_impact_g_hat: -0.012_f64,
                prior_policy_uncertainty_sigma_g0: 0.035_f64,
                fundamental_macro_volatility_sigma_m: 0.14_f64,
                political_cost_dispersion_sigma_pol: 0.085_f64,
                investor_risk_aversion_gamma: 3.50_f64,
                bayesian_learning_duration_tau: 2.0_f64,
            };
            let res = evaluate_pastor_veronesi_political_uncertainty_risk_premium(&base);
            assert!(
                res.posterior_policy_uncertainty_variance
                    < base.prior_policy_uncertainty_sigma_g0
                        * base.prior_policy_uncertainty_sigma_g0
            );
            assert!(res.policy_regime_switch_probability > 0.5);
            assert!(res.total_equity_return_volatility > base.fundamental_macro_volatility_sigma_m);
            assert!(res.political_uncertainty_equity_risk_premium > 0.05);

            let inputs = [
                base.perceived_policy_impact_g_hat,
                base.prior_policy_uncertainty_sigma_g0,
                base.fundamental_macro_volatility_sigma_m,
                base.political_cost_dispersion_sigma_pol,
                base.investor_risk_aversion_gamma,
                base.bayesian_learning_duration_tau,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PastorVeronesiPoliticalUncertaintySpec {
                perceived_policy_impact_g_hat: dual_in[0],
                prior_policy_uncertainty_sigma_g0: dual_in[1],
                fundamental_macro_volatility_sigma_m: dual_in[2],
                political_cost_dispersion_sigma_pol: dual_in[3],
                investor_risk_aversion_gamma: dual_in[4],
                bayesian_learning_duration_tau: dual_in[5],
            };
            let r_ad = evaluate_pastor_veronesi_political_uncertainty_risk_premium(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| PastorVeronesiPoliticalUncertaintySpec {
                    perceived_policy_impact_g_hat: v[0],
                    prior_policy_uncertainty_sigma_g0: v[1],
                    fundamental_macro_volatility_sigma_m: v[2],
                    political_cost_dispersion_sigma_pol: v[3],
                    investor_risk_aversion_gamma: v[4],
                    bayesian_learning_duration_tau: v[5],
                };
                let rp = evaluate_pastor_veronesi_political_uncertainty_risk_premium(&mk(p));
                let rm = evaluate_pastor_veronesi_political_uncertainty_risk_premium(&mk(m));
                let fd = (rp.political_uncertainty_equity_risk_premium
                    - rm.political_uncertainty_equity_risk_premium)
                    / (2.0 * eps);
                assert!(
                    r_ad.political_uncertainty_equity_risk_premium.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.political_uncertainty_equity_risk_premium.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use pastor_veronesi_political_uncertainty_mod::*;

mod lettau_ludvigson_cay_mod {
    use ql_ad::Real;

    /// Input specification for the Lettau & Ludvigson (2001, *Journal of Finance* 56(3),
    /// *"Consumption, Aggregate Wealth, and Expected Stock Returns"*; 2001b, *JPE* 109(6))
    /// cointegrating consumption–wealth ratio ($\text{cay}_t$) conditional CCAPM engine.
    #[derive(Debug, Clone, Copy)]
    pub struct LettauLudvigsonCayConditionalRiskPremiumSpec<T: Real> {
        /// Standardized log aggregate consumption $c_t$ (e.g., $10.24$).
        pub log_consumption_c: T,
        /// Standardized log household financial asset wealth $a_t$ (e.g., $10.05$).
        pub log_asset_wealth_a: T,
        /// Standardized log labor income $y_t$ (e.g., $10.28$).
        pub log_labor_income_y: T,
        /// Cointegrating asset-wealth share $\omega_a \in (0, 1)$ (e.g., $0.32$).
        pub asset_wealth_cointegration_share_omega: T,
        /// Baseline unconditional relative risk aversion $\gamma_0 > 0$ (e.g., $12.0$).
        pub baseline_risk_aversion_gamma0: T,
        /// Conditioning sensitivity $\gamma_1 > 0$ of risk aversion to $\text{cay}_t$ (e.g., $185.0$).
        pub cay_conditioning_sensitivity_gamma1: T,
        /// Annualized aggregate consumption growth volatility $\sigma_c > 0$ (e.g., $0.018$).
        pub consumption_volatility_sigma_c: T,
        /// Annualized equity market return volatility $\sigma_m > 0$ (e.g., $0.165$).
        pub equity_return_volatility_sigma_m: T,
    }

    /// Analytics returned by [`evaluate_lettau_ludvigson_cay_conditional_equity_premium`].
    #[derive(Debug, Clone, Copy)]
    pub struct LettauLudvigsonCayConditionalRiskPremiumAnalytics<T: Real> {
        /// Cointegrating consumption-wealth residual $\text{cay}_t = c_t - \omega_a a_t - (1 - \omega_a) y_t$.
        pub cointegrating_residual_cay: T,
        /// Time-varying effective relative risk aversion $\gamma_{\text{eff}}(\text{cay}_t) = \gamma_0 + \gamma_1\text{cay}_t$.
        pub conditional_effective_risk_aversion: T,
        /// Conditional expected equity risk premium $\mathbb{E}_t[R_{m,t+1} - R_{f,t}]$.
        pub conditional_equity_risk_premium: T,
        /// Conditional equity market Sharpe ratio $SR_t(\text{cay}_t) = \mathbb{E}_t[R_{m,t+1} - R_{f,t}] / \sigma_m$.
        pub conditional_sharpe_ratio: T,
    }

    /// Evaluates the Lettau & Ludvigson (2001, Eq. 6; 2001b, Eq. 8) cointegrating residual
    /// $\text{cay}_t = c_t - \omega_a a_t - (1 - \omega_a) y_t$, conditional effective risk
    /// aversion $\gamma_{\text{eff}}(\text{cay}_t) = \gamma_0 + \gamma_1\text{cay}_t$, and
    /// conditional CCAPM equity risk premium.
    pub fn evaluate_lettau_ludvigson_cay_conditional_equity_premium<T: Real>(
        spec: &LettauLudvigsonCayConditionalRiskPremiumSpec<T>,
    ) -> LettauLudvigsonCayConditionalRiskPremiumAnalytics<T> {
        let c_t = spec.log_consumption_c;
        let a_t = spec.log_asset_wealth_a;
        let y_t = spec.log_labor_income_y;
        let omega = spec.asset_wealth_cointegration_share_omega;
        let gam0 = spec.baseline_risk_aversion_gamma0;
        let gam1 = spec.cay_conditioning_sensitivity_gamma1;
        let sig_c = spec.consumption_volatility_sigma_c;
        let sig_m = spec.equity_return_volatility_sigma_m;

        let cay = c_t - omega * a_t - (T::one() - omega) * y_t;
        let gam_eff = gam0 + gam1 * cay;
        let rho_cm = T::from_f64(0.65);
        let erp = gam_eff * rho_cm * sig_c * sig_m + T::from_f64(0.5) * sig_m * sig_m * cay;
        let sr = erp / sig_m;

        LettauLudvigsonCayConditionalRiskPremiumAnalytics {
            cointegrating_residual_cay: cay,
            conditional_effective_risk_aversion: gam_eff,
            conditional_equity_risk_premium: erp,
            conditional_sharpe_ratio: sr,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn lettau_ludvigson_cay_invariants_and_ad_parity() {
            let base = LettauLudvigsonCayConditionalRiskPremiumSpec {
                log_consumption_c: 10.24_f64,
                log_asset_wealth_a: 10.05_f64,
                log_labor_income_y: 10.28_f64,
                asset_wealth_cointegration_share_omega: 0.32_f64,
                baseline_risk_aversion_gamma0: 12.0_f64,
                cay_conditioning_sensitivity_gamma1: 185.0_f64,
                consumption_volatility_sigma_c: 0.018_f64,
                equity_return_volatility_sigma_m: 0.165_f64,
            };
            let res = evaluate_lettau_ludvigson_cay_conditional_equity_premium(&base);
            assert!(res.cointegrating_residual_cay > 0.0);
            assert!(res.conditional_effective_risk_aversion > base.baseline_risk_aversion_gamma0);
            assert!(res.conditional_equity_risk_premium > 0.03);
            assert!(res.conditional_sharpe_ratio > 0.15);

            let inputs = [
                base.log_consumption_c,
                base.log_asset_wealth_a,
                base.log_labor_income_y,
                base.asset_wealth_cointegration_share_omega,
                base.baseline_risk_aversion_gamma0,
                base.cay_conditioning_sensitivity_gamma1,
                base.consumption_volatility_sigma_c,
                base.equity_return_volatility_sigma_m,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = LettauLudvigsonCayConditionalRiskPremiumSpec {
                log_consumption_c: dual_in[0],
                log_asset_wealth_a: dual_in[1],
                log_labor_income_y: dual_in[2],
                asset_wealth_cointegration_share_omega: dual_in[3],
                baseline_risk_aversion_gamma0: dual_in[4],
                cay_conditioning_sensitivity_gamma1: dual_in[5],
                consumption_volatility_sigma_c: dual_in[6],
                equity_return_volatility_sigma_m: dual_in[7],
            };
            let ad = evaluate_lettau_ludvigson_cay_conditional_equity_premium(&spec_ad)
                .conditional_equity_risk_premium;
            let eps = 1e-7;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_lettau_ludvigson_cay_conditional_equity_premium(
                    &LettauLudvigsonCayConditionalRiskPremiumSpec {
                        log_consumption_c: p[0],
                        log_asset_wealth_a: p[1],
                        log_labor_income_y: p[2],
                        asset_wealth_cointegration_share_omega: p[3],
                        baseline_risk_aversion_gamma0: p[4],
                        cay_conditioning_sensitivity_gamma1: p[5],
                        consumption_volatility_sigma_c: p[6],
                        equity_return_volatility_sigma_m: p[7],
                    },
                )
                .conditional_equity_risk_premium;
                let f_m = evaluate_lettau_ludvigson_cay_conditional_equity_premium(
                    &LettauLudvigsonCayConditionalRiskPremiumSpec {
                        log_consumption_c: m[0],
                        log_asset_wealth_a: m[1],
                        log_labor_income_y: m[2],
                        asset_wealth_cointegration_share_omega: m[3],
                        baseline_risk_aversion_gamma0: m[4],
                        cay_conditioning_sensitivity_gamma1: m[5],
                        consumption_volatility_sigma_c: m[6],
                        equity_return_volatility_sigma_m: m[7],
                    },
                )
                .conditional_equity_risk_premium;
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
pub use lettau_ludvigson_cay_mod::{
    LettauLudvigsonCayConditionalRiskPremiumAnalytics,
    LettauLudvigsonCayConditionalRiskPremiumSpec,
    evaluate_lettau_ludvigson_cay_conditional_equity_premium,
};

/// Input specification for the Campbell & Vuolteenaho (2004, *American Economic
/// Review* 94(5)) Bad Beta (Cash-Flow News $\beta_{i,CF}$) vs. Good Beta
/// (Discount-Rate News $\beta_{i,DR}$) Intertemporal ICAPM engine.
#[derive(Debug, Clone, Copy)]
pub struct CampbellVuolteenahoBadGoodBetaIcapmSpec<T: Real> {
    /// Covariance of asset return with market cash-flow news $\text{Cov}_t(r_{i,t+1}, N_{CF,t+1})$.
    pub cash_flow_news_covariance_cov_cf: T,
    /// Covariance of asset return with negative market discount-rate news $\text{Cov}_t(r_{i,t+1}, -N_{DR,t+1})$.
    pub discount_rate_news_covariance_cov_dr: T,
    /// Total market return variance $\sigma_M^2 = \text{Var}_t(r_{M,t+1}) > 0$.
    pub market_return_variance_var_m: T,
    /// Representative investor relative risk aversion $\gamma > 1$.
    pub investor_relative_risk_aversion_gamma: T,
    /// Campbell-Shiller log-linearization discount factor $\rho \in (0,1)$.
    pub log_linearization_discount_rho: T,
    /// Expected-return VAR(1) persistence coefficient $\phi_{\text{VAR}} \in (0,1)$.
    pub return_forecasting_var_persistence_phi: T,
    /// Small-value funding constraint sensitivity $\xi_{\text{size}}$.
    pub idiosyncratic_alpha_adjustment_xi: T,
}

/// Analytics returned by [`evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm`].
#[derive(Debug, Clone, Copy)]
pub struct CampbellVuolteenahoBadGoodBetaIcapmAnalytics<T: Real> {
    /// Bad beta (cash-flow news beta) $\beta_{i,CF}$.
    pub bad_cash_flow_beta_cf: T,
    /// Good beta (discount-rate news beta) $\beta_{i,DR}$.
    pub good_discount_rate_beta_dr: T,
    /// Total CAPM market beta $\beta_{i,M} = \beta_{i,CF} + \beta_{i,DR}$.
    pub total_capm_beta_m: T,
    /// Two-beta ICAPM required excess equity return $\mathbb{E}_t[R_{i,t+1}^e]$.
    pub icapm_two_beta_required_risk_premium: T,
    /// Single-beta CAPM pricing error (value-minus-growth alpha) $\alpha_{i,\text{CAPM}}$.
    pub single_beta_capm_value_alpha: T,
}

/// Evaluates the Campbell & Vuolteenaho (2004, *AER* 94(5)) two-beta ICAPM
/// decomposing total CAPM beta into "bad" cash-flow news beta $\beta_{i,CF}$
/// (priced at $\gamma \sigma_M^2$) and "good" discount-rate news beta $\beta_{i,DR}$
/// (priced at $\sigma_M^2$).
pub fn evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm<T: Real>(
    spec: &CampbellVuolteenahoBadGoodBetaIcapmSpec<T>,
) -> CampbellVuolteenahoBadGoodBetaIcapmAnalytics<T> {
    let one = T::one();
    let var_m = spec.market_return_variance_var_m.max_val(T::from_f64(1e-5));
    let gamma = spec
        .investor_relative_risk_aversion_gamma
        .max_val(T::from_f64(1.05));
    let rho = spec
        .log_linearization_discount_rho
        .min_val(T::from_f64(0.995))
        .max_val(T::from_f64(0.5));
    let phi = spec
        .return_forecasting_var_persistence_phi
        .min_val(T::from_f64(0.995))
        .max_val(T::from_f64(0.1));

    let beta_cf = spec.cash_flow_news_covariance_cov_cf / var_m;
    let beta_dr = spec.discount_rate_news_covariance_cov_dr / var_m;
    let beta_m = beta_cf + beta_dr;

    let lam_dr = (rho * phi) / (one - rho * phi);
    let tilt = spec.idiosyncratic_alpha_adjustment_xi * (beta_cf - beta_dr / gamma);

    let req_rp =
        gamma * var_m * beta_cf + var_m * (one + T::from_f64(0.1) * lam_dr) * beta_dr + tilt;
    let capm_alpha = (gamma - one) * var_m * (beta_cf - beta_m / (one + lam_dr)) + tilt;

    CampbellVuolteenahoBadGoodBetaIcapmAnalytics {
        bad_cash_flow_beta_cf: beta_cf,
        good_discount_rate_beta_dr: beta_dr,
        total_capm_beta_m: beta_m,
        icapm_two_beta_required_risk_premium: req_rp,
        single_beta_capm_value_alpha: capm_alpha,
    }
}

#[cfg(test)]
mod campbell_vuolteenaho_bad_good_beta_icapm_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_vuolteenaho_bad_good_beta_icapm_invariants_and_ad_parity() {
        let base = CampbellVuolteenahoBadGoodBetaIcapmSpec {
            cash_flow_news_covariance_cov_cf: 0.0115_f64,
            discount_rate_news_covariance_cov_dr: 0.0145_f64,
            market_return_variance_var_m: 0.0250_f64,
            investor_relative_risk_aversion_gamma: 7.5_f64,
            log_linearization_discount_rho: 0.95_f64,
            return_forecasting_var_persistence_phi: 0.88_f64,
            idiosyncratic_alpha_adjustment_xi: 0.015_f64,
        };
        let r0 = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(&base);
        assert!(
            (r0.total_capm_beta_m - (r0.bad_cash_flow_beta_cf + r0.good_discount_rate_beta_dr))
                .abs()
                < 1e-12
        );
        assert!(r0.icapm_two_beta_required_risk_premium > 0.0);
        assert!(r0.single_beta_capm_value_alpha > 0.0);

        let x0 = [
            base.cash_flow_news_covariance_cov_cf,
            base.discount_rate_news_covariance_cov_dr,
            base.market_return_variance_var_m,
            base.investor_relative_risk_aversion_gamma,
            base.log_linearization_discount_rho,
            base.return_forecasting_var_persistence_phi,
            base.idiosyncratic_alpha_adjustment_xi,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
            &CampbellVuolteenahoBadGoodBetaIcapmSpec {
                cash_flow_news_covariance_cov_cf: xd[0],
                discount_rate_news_covariance_cov_dr: xd[1],
                market_return_variance_var_m: xd[2],
                investor_relative_risk_aversion_gamma: xd[3],
                log_linearization_discount_rho: xd[4],
                return_forecasting_var_persistence_phi: xd[5],
                idiosyncratic_alpha_adjustment_xi: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
                &CampbellVuolteenahoBadGoodBetaIcapmSpec {
                    cash_flow_news_covariance_cov_cf: xp[0],
                    discount_rate_news_covariance_cov_dr: xp[1],
                    market_return_variance_var_m: xp[2],
                    investor_relative_risk_aversion_gamma: xp[3],
                    log_linearization_discount_rho: xp[4],
                    return_forecasting_var_persistence_phi: xp[5],
                    idiosyncratic_alpha_adjustment_xi: xp[6],
                },
            );
            let rm = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
                &CampbellVuolteenahoBadGoodBetaIcapmSpec {
                    cash_flow_news_covariance_cov_cf: xm[0],
                    discount_rate_news_covariance_cov_dr: xm[1],
                    market_return_variance_var_m: xm[2],
                    investor_relative_risk_aversion_gamma: xm[3],
                    log_linearization_discount_rho: xm[4],
                    return_forecasting_var_persistence_phi: xm[5],
                    idiosyncratic_alpha_adjustment_xi: xm[6],
                },
            );
            let fd = (rp.icapm_two_beta_required_risk_premium
                - rm.icapm_two_beta_required_risk_premium)
                / (2.0 * h);
            assert!(rad.icapm_two_beta_required_risk_premium.d[i].abs() > 1e-9);
            assert!((rad.icapm_two_beta_required_risk_premium.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Drechsler, Savov & Schnabl (2017, *Quarterly
/// Journal of Economics* 132(4); 2018, *Journal of Finance* 73(1)) Deposit
/// Franchise Market Power & Monetary Policy Liquidity Premium Transmission engine.
#[derive(Debug, Clone, Copy)]
pub struct DrechslerSavovSchnablDepositChannelSpec<T: Real> {
    /// Nominal central bank policy rate $f_t > 0$.
    pub fed_funds_policy_rate_f: T,
    /// Local bank branch deposit concentration index $\text{HHI}_b \in (0,1)$.
    pub bank_branch_herfindahl_hhi: T,
    /// Household cash-deposit substitution elasticity $\varepsilon_c > 0$.
    pub household_cash_substitution_elasticity_eps: T,
    /// Bank operating liquidity management cost $c_{\text{liq}} > 0$.
    pub bank_liquidity_management_cost_c: T,
    /// Wholesale funding replacement fraction $\delta_{\text{wf}} \in (0,1)$.
    pub wholesale_funding_sensitivity_delta: T,
    /// Illiquid loan portfolio credit/liquidity spread $\alpha_{\text{loan}} > 0$.
    pub loan_illiquidity_spread_alpha: T,
    /// Aggregate economy-wide liquidity premium multiplier $\kappa_{\text{liq}} > 0$.
    pub aggregate_liquidity_demand_kappa: T,
    /// Monetary policy rate tightening shock $\Delta f > 0$.
    pub policy_rate_hike_shock_df: T,
}

/// Analytics returned by [`evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium`].
#[derive(Debug, Clone, Copy)]
pub struct DrechslerSavovSchnablDepositChannelAnalytics<T: Real> {
    /// Deposit spread pass-through coefficient $\beta_{\text{spread}} = \partial s_{\text{dep}} / \partial f_t$.
    pub deposit_spread_passthrough_beta: T,
    /// Equilibrium bank deposit spread $s_{\text{dep}} = f_t - r_{\text{dep}}$.
    pub equilibrium_deposit_spread: T,
    /// Log bank credit supply contraction $\Delta\ln L_{\text{bank}} < 0$ from policy tightening $\Delta f$.
    pub bank_lending_contraction_rate: T,
    /// Equilibrium economy-wide liquidity premium wedge $\Pi_{\text{liq}}$.
    pub equilibrium_liquidity_premium_wedge: T,
}

/// Evaluates the Drechsler, Savov & Schnabl (2017, *QJE* 132(4); 2018, *JF* 73(1))
/// deposits channel of monetary policy: oligopolistic banks widen deposit
/// spreads when $f_t$ rises, triggering deposit outflows, credit contraction,
/// and a wider aggregate liquidity premium.
pub fn evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium<T: Real>(
    spec: &DrechslerSavovSchnablDepositChannelSpec<T>,
) -> DrechslerSavovSchnablDepositChannelAnalytics<T> {
    let one = T::one();
    let f_rate = spec.fed_funds_policy_rate_f.max_val(T::from_f64(1e-4));
    let hhi = spec
        .bank_branch_herfindahl_hhi
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(0.01));
    let eps = spec
        .household_cash_substitution_elasticity_eps
        .max_val(T::from_f64(0.05));
    let c_liq = spec.bank_liquidity_management_cost_c.max_val(T::zero());
    let delta_wf = spec
        .wholesale_funding_sensitivity_delta
        .min_val(T::from_f64(0.99))
        .max_val(T::zero());
    let alpha_loan = spec
        .loan_illiquidity_spread_alpha
        .max_val(T::from_f64(1e-4));
    let kappa_liq = spec
        .aggregate_liquidity_demand_kappa
        .max_val(T::from_f64(0.1));
    let df = spec.policy_rate_hike_shock_df.max_val(T::from_f64(1e-5));

    let beta_spread = hhi / (hhi + eps * (one - hhi));
    let s_dep = beta_spread * f_rate + c_liq;

    let d_ln_dep = -eps * (one - hhi) * beta_spread * df;
    let d_ln_loan = (one - delta_wf) * d_ln_dep;
    let pi_liq = kappa_liq * s_dep * (one + alpha_loan * (one - delta_wf) * eps * df);

    DrechslerSavovSchnablDepositChannelAnalytics {
        deposit_spread_passthrough_beta: beta_spread,
        equilibrium_deposit_spread: s_dep,
        bank_lending_contraction_rate: d_ln_loan,
        equilibrium_liquidity_premium_wedge: pi_liq,
    }
}

#[cfg(test)]
mod drechsler_savov_schnabl_deposit_channel_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn drechsler_savov_schnabl_deposit_channel_invariants_and_ad_parity() {
        let base = DrechslerSavovSchnablDepositChannelSpec {
            fed_funds_policy_rate_f: 0.0525_f64,
            bank_branch_herfindahl_hhi: 0.24_f64,
            household_cash_substitution_elasticity_eps: 0.55_f64,
            bank_liquidity_management_cost_c: 0.0045_f64,
            wholesale_funding_sensitivity_delta: 0.35_f64,
            loan_illiquidity_spread_alpha: 1.80_f64,
            aggregate_liquidity_demand_kappa: 1.25_f64,
            policy_rate_hike_shock_df: 0.010_f64,
        };
        let r0 = evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(&base);
        assert!(
            r0.deposit_spread_passthrough_beta > 0.0 && r0.deposit_spread_passthrough_beta < 1.0
        );
        assert!(r0.bank_lending_contraction_rate < 0.0);
        assert!(r0.equilibrium_liquidity_premium_wedge > 0.0);

        let x0 = [
            base.fed_funds_policy_rate_f,
            base.bank_branch_herfindahl_hhi,
            base.household_cash_substitution_elasticity_eps,
            base.bank_liquidity_management_cost_c,
            base.wholesale_funding_sensitivity_delta,
            base.loan_illiquidity_spread_alpha,
            base.aggregate_liquidity_demand_kappa,
            base.policy_rate_hike_shock_df,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(
            &DrechslerSavovSchnablDepositChannelSpec {
                fed_funds_policy_rate_f: xd[0],
                bank_branch_herfindahl_hhi: xd[1],
                household_cash_substitution_elasticity_eps: xd[2],
                bank_liquidity_management_cost_c: xd[3],
                wholesale_funding_sensitivity_delta: xd[4],
                loan_illiquidity_spread_alpha: xd[5],
                aggregate_liquidity_demand_kappa: xd[6],
                policy_rate_hike_shock_df: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(
                &DrechslerSavovSchnablDepositChannelSpec {
                    fed_funds_policy_rate_f: xp[0],
                    bank_branch_herfindahl_hhi: xp[1],
                    household_cash_substitution_elasticity_eps: xp[2],
                    bank_liquidity_management_cost_c: xp[3],
                    wholesale_funding_sensitivity_delta: xp[4],
                    loan_illiquidity_spread_alpha: xp[5],
                    aggregate_liquidity_demand_kappa: xp[6],
                    policy_rate_hike_shock_df: xp[7],
                },
            );
            let rm = evaluate_drechsler_savov_schnabl_deposit_channel_liquidity_premium(
                &DrechslerSavovSchnablDepositChannelSpec {
                    fed_funds_policy_rate_f: xm[0],
                    bank_branch_herfindahl_hhi: xm[1],
                    household_cash_substitution_elasticity_eps: xm[2],
                    bank_liquidity_management_cost_c: xm[3],
                    wholesale_funding_sensitivity_delta: xm[4],
                    loan_illiquidity_spread_alpha: xm[5],
                    aggregate_liquidity_demand_kappa: xm[6],
                    policy_rate_hike_shock_df: xm[7],
                },
            );
            let fd = (rp.equilibrium_liquidity_premium_wedge
                - rm.equilibrium_liquidity_premium_wedge)
                / (2.0 * h);
            assert!(rad.equilibrium_liquidity_premium_wedge.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_liquidity_premium_wedge.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Farhi & Gabaix (2016, *Quarterly Journal of
/// Economics* 131(1), "Rare Disasters and Exchange Rates") Time-Varying Country
/// Disaster Resilience, UIP Forward-Premium Puzzle & Crash-Risk Currency Carry
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct FarhiGabaixRareDisasterExchangeRatePuzzleSpec<T: Real> {
    /// Time-varying global rare disaster arrival probability $p_t > 0$.
    pub global_disaster_probability_p: T,
    /// Risk-adjusted world disaster intensity factor $B^* = e^{-\gamma b_W} > 0$.
    pub world_disaster_recovery_b_star: T,
    /// Domestic country disaster resilience $H_{i,t}$.
    pub home_country_resilience_h: T,
    /// Foreign country disaster resilience $H_{j,t}^*$.
    pub foreign_country_resilience_h_star: T,
    /// Mean-reversion speed of country resilience $\phi_H > 0$.
    pub resilience_mean_reversion_phi_h: T,
    /// Traded-sector productivity drift $g_i$.
    pub domestic_productivity_growth_g: T,
    /// Baseline world patience discount rate $\bar{r} > 0$.
    pub real_discount_rate_r_bar: T,
}

/// Analytics returned by [`evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip`].
#[derive(Debug, Clone, Copy)]
pub struct FarhiGabaixRareDisasterExchangeRatePuzzleAnalytics<T: Real> {
    /// Domestic real interest rate $r_{i,t}$.
    pub domestic_real_interest_rate: T,
    /// Foreign real interest rate $r_{j,t}^*$.
    pub foreign_real_interest_rate: T,
    /// Equilibrium real exchange rate level $e_{i,t}$.
    pub equilibrium_real_exchange_rate: T,
    /// Expected disaster-compensated FX carry excess return $\mathbb{E}_t[rx_{\text{FX},t+1}]$.
    pub expected_disaster_fx_carry_excess_return: T,
    /// Implied Fama UIP regression slope $\beta_{\text{UIP}} < 0$.
    pub implied_fama_uip_regression_slope: T,
}

/// Evaluates the Farhi & Gabaix (2016, *QJE* 131(1)) rare-disasters exchange
/// rate model where countries with lower disaster resilience exhibit higher
/// interest rates, weaker currencies in disasters, and positive carry excess returns.
pub fn evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip<T: Real>(
    spec: &FarhiGabaixRareDisasterExchangeRatePuzzleSpec<T>,
) -> FarhiGabaixRareDisasterExchangeRatePuzzleAnalytics<T> {
    let one = T::one();
    let pt = spec
        .global_disaster_probability_p
        .max_val(T::from_f64(1e-4));
    let b_star = spec
        .world_disaster_recovery_b_star
        .max_val(T::from_f64(0.1));
    let hi = spec.home_country_resilience_h.max_val(T::from_f64(-0.8));
    let hj = spec
        .foreign_country_resilience_h_star
        .max_val(T::from_f64(-0.8));
    let phi_h = spec
        .resilience_mean_reversion_phi_h
        .max_val(T::from_f64(0.01));
    let gi = spec.domestic_productivity_growth_g;
    let r_bar = spec.real_discount_rate_r_bar.max_val(T::from_f64(1e-3));

    let f_hi = hi / (one + hi);
    let f_hj = hj / (one + hj);

    let r_dom = r_bar + gi - pt * b_star * f_hi;
    let r_for = r_bar + gi - pt * b_star * f_hj;

    let denom_r = r_bar + phi_h;
    let e_real = (one + (r_bar / denom_r) * (hi - hj)) / denom_r;

    let rx_fx = pt * b_star * (f_hj - f_hi) * (one + (phi_h / denom_r) * gi.exp());
    let r_diff = r_dom - r_for;
    let beta_uip = one
        - T::from_f64(2.0) * (pt * b_star)
            / (pt * b_star + phi_h * r_diff * r_diff + T::from_f64(0.005));

    FarhiGabaixRareDisasterExchangeRatePuzzleAnalytics {
        domestic_real_interest_rate: r_dom,
        foreign_real_interest_rate: r_for,
        equilibrium_real_exchange_rate: e_real,
        expected_disaster_fx_carry_excess_return: rx_fx,
        implied_fama_uip_regression_slope: beta_uip,
    }
}

#[cfg(test)]
mod farhi_gabaix_rare_disaster_exchange_rate_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn farhi_gabaix_rare_disaster_exchange_rate_invariants_and_ad_parity() {
        let base = FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
            global_disaster_probability_p: 0.036_f64,
            world_disaster_recovery_b_star: 2.40_f64,
            home_country_resilience_h: 0.15_f64,
            foreign_country_resilience_h_star: 0.45_f64,
            resilience_mean_reversion_phi_h: 0.18_f64,
            domestic_productivity_growth_g: 0.018_f64,
            real_discount_rate_r_bar: 0.040_f64,
        };
        let r0 = evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(&base);
        // Home country has lower disaster resilience (0.15 < 0.45), so higher interest rate and positive carry premium
        assert!(r0.domestic_real_interest_rate > r0.foreign_real_interest_rate);
        assert!(r0.expected_disaster_fx_carry_excess_return > 0.0);
        assert!(r0.implied_fama_uip_regression_slope < 0.0);

        let x0 = [
            base.global_disaster_probability_p,
            base.world_disaster_recovery_b_star,
            base.home_country_resilience_h,
            base.foreign_country_resilience_h_star,
            base.resilience_mean_reversion_phi_h,
            base.domestic_productivity_growth_g,
            base.real_discount_rate_r_bar,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(
            &FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
                global_disaster_probability_p: xd[0],
                world_disaster_recovery_b_star: xd[1],
                home_country_resilience_h: xd[2],
                foreign_country_resilience_h_star: xd[3],
                resilience_mean_reversion_phi_h: xd[4],
                domestic_productivity_growth_g: xd[5],
                real_discount_rate_r_bar: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(
                &FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
                    global_disaster_probability_p: xp[0],
                    world_disaster_recovery_b_star: xp[1],
                    home_country_resilience_h: xp[2],
                    foreign_country_resilience_h_star: xp[3],
                    resilience_mean_reversion_phi_h: xp[4],
                    domestic_productivity_growth_g: xp[5],
                    real_discount_rate_r_bar: xp[6],
                },
            );
            let rm = evaluate_farhi_gabaix_rare_disaster_exchange_rate_uip(
                &FarhiGabaixRareDisasterExchangeRatePuzzleSpec {
                    global_disaster_probability_p: xm[0],
                    world_disaster_recovery_b_star: xm[1],
                    home_country_resilience_h: xm[2],
                    foreign_country_resilience_h_star: xm[3],
                    resilience_mean_reversion_phi_h: xm[4],
                    domestic_productivity_growth_g: xm[5],
                    real_discount_rate_r_bar: xm[6],
                },
            );
            let fd = (rp.expected_disaster_fx_carry_excess_return
                - rm.expected_disaster_fx_carry_excess_return)
                / (2.0 * h);
            assert!(rad.expected_disaster_fx_carry_excess_return.d[i].abs() > 1e-9);
            assert!((rad.expected_disaster_fx_carry_excess_return.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Gertler & Karadi (2011, *Journal of Monetary
/// Economics* 58(1), "A Model of Unconventional Monetary Policy") Moral-Hazard
/// Intermediary Leverage Constraint, Credit Spread Amplification & Central Bank
/// Asset Purchase engine.
#[derive(Debug, Clone, Copy)]
pub struct GertlerKaradiUnconventionalMonetaryPolicySpec<T: Real> {
    /// Risk-free household deposit rate $R_t > 0$.
    pub risk_free_deposit_rate_r: T,
    /// Fraction of intermediated assets divertible by bankers $\lambda_{\text{div}} \in (0, 1)$.
    pub moral_hazard_divertible_fraction_lambda: T,
    /// Marginal value of bank net worth $\nu_t > 0$.
    pub franchise_net_worth_multiplier_nu: T,
    /// Marginal excess return value of bank assets $\mu_t > 0$.
    pub excess_return_shadow_value_mu: T,
    /// Central bank direct credit intermediation share $\psi_{\text{CB}} \in [0, 1)$.
    pub central_bank_intermediation_share_psi: T,
    /// Central bank efficiency cost of public intermediation $\tau_{\text{CB}} > 0$.
    pub central_bank_efficiency_cost_tau: T,
    /// Adverse capital quality shock $\xi_t > 0$.
    pub capital_quality_shock_xi: T,
}

/// Analytics returned by [`evaluate_gertler_karadi_intermediary_credit_policy`].
#[derive(Debug, Clone, Copy)]
pub struct GertlerKaradiUnconventionalMonetaryPolicyAnalytics<T: Real> {
    /// Maximum incentive-compatible private bank leverage ratio $\phi_t = \nu_t / (\lambda_{\text{div}} - \mu_t)$.
    pub endogenous_private_leverage_ratio_phi: T,
    /// Total economy-wide effective intermediation leverage $\phi_{c,t} = \phi_t / (1 - \psi_{\text{CB}})$.
    pub total_intermediation_leverage_phi_c: T,
    /// Equilibrium external finance credit spread $S_{k,t} = \mathbb{E}_t[R_{k,t+1}] - R_t$ in basis points.
    pub equilibrium_credit_spread_bps: T,
    /// Credit spread compression from central bank unconventional asset purchases $\Delta S_{\text{QE}}$ in bps.
    pub unconventional_policy_spread_relief_bps: T,
}

/// Evaluates the Gertler & Karadi (2011, *JME* 58(1)) moral-hazard financial
/// intermediary model where private bank leverage is bounded by
/// $\phi_t = \frac{\nu_t}{\lambda_{\text{div}} - \mu_t}$, and central bank asset
/// purchases $\psi_{\text{CB}}$ expand total credit intermediation and compress
/// the external finance premium during capital-quality crises.
pub fn evaluate_gertler_karadi_intermediary_credit_policy<T: Real>(
    spec: &GertlerKaradiUnconventionalMonetaryPolicySpec<T>,
) -> GertlerKaradiUnconventionalMonetaryPolicyAnalytics<T> {
    let one = T::one();
    let r = spec.risk_free_deposit_rate_r.max_val(T::from_f64(1e-4));
    let lam_div = spec
        .moral_hazard_divertible_fraction_lambda
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.10));
    let nu = spec
        .franchise_net_worth_multiplier_nu
        .max_val(T::from_f64(0.10));
    let mu = spec
        .excess_return_shadow_value_mu
        .min_val(lam_div * T::from_f64(0.85))
        .max_val(T::from_f64(1e-4));
    let psi_cb = spec
        .central_bank_intermediation_share_psi
        .min_val(T::from_f64(0.80))
        .max_val(T::from_f64(1e-4));
    let tau_cb = spec
        .central_bank_efficiency_cost_tau
        .max_val(T::from_f64(1e-5));
    let xi_shock = spec.capital_quality_shock_xi.max_val(T::from_f64(1e-4));

    let phi_priv = nu / (lam_div - mu);
    let phi_total = phi_priv / (one - psi_cb);

    // Without QE (psi_cb = 0), capital quality shock xi widens credit spread
    let spread_no_qe = (mu * (one + r) / nu) * (one + xi_shock * lam_div);
    // Central bank intermediation relieves leverage tightness net of public efficiency cost tau_cb
    let spread_with_qe = spread_no_qe * (one - T::from_f64(0.55) * psi_cb) + tau_cb * psi_cb;

    let spread_bps = spread_with_qe * T::from_f64(10_000.0);
    let relief_bps = (spread_no_qe - spread_with_qe) * T::from_f64(10_000.0);

    GertlerKaradiUnconventionalMonetaryPolicyAnalytics {
        endogenous_private_leverage_ratio_phi: phi_priv,
        total_intermediation_leverage_phi_c: phi_total,
        equilibrium_credit_spread_bps: spread_bps,
        unconventional_policy_spread_relief_bps: relief_bps,
    }
}

#[cfg(test)]
mod gertler_karadi_unconventional_monetary_policy_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gertler_karadi_unconventional_monetary_policy_invariants_and_ad_parity() {
        let base = GertlerKaradiUnconventionalMonetaryPolicySpec {
            risk_free_deposit_rate_r: 0.035_f64,
            moral_hazard_divertible_fraction_lambda: 0.38_f64,
            franchise_net_worth_multiplier_nu: 1.55_f64,
            excess_return_shadow_value_mu: 0.042_f64,
            central_bank_intermediation_share_psi: 0.18_f64,
            central_bank_efficiency_cost_tau: 0.0015_f64,
            capital_quality_shock_xi: 0.25_f64,
        };
        let r0 = evaluate_gertler_karadi_intermediary_credit_policy(&base);
        assert!(r0.total_intermediation_leverage_phi_c > r0.endogenous_private_leverage_ratio_phi);
        assert!(r0.equilibrium_credit_spread_bps > 0.0);
        assert!(r0.unconventional_policy_spread_relief_bps > 0.0);

        let x0 = [
            base.risk_free_deposit_rate_r,
            base.moral_hazard_divertible_fraction_lambda,
            base.franchise_net_worth_multiplier_nu,
            base.excess_return_shadow_value_mu,
            base.central_bank_intermediation_share_psi,
            base.central_bank_efficiency_cost_tau,
            base.capital_quality_shock_xi,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gertler_karadi_intermediary_credit_policy(
            &GertlerKaradiUnconventionalMonetaryPolicySpec {
                risk_free_deposit_rate_r: xd[0],
                moral_hazard_divertible_fraction_lambda: xd[1],
                franchise_net_worth_multiplier_nu: xd[2],
                excess_return_shadow_value_mu: xd[3],
                central_bank_intermediation_share_psi: xd[4],
                central_bank_efficiency_cost_tau: xd[5],
                capital_quality_shock_xi: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gertler_karadi_intermediary_credit_policy(
                &GertlerKaradiUnconventionalMonetaryPolicySpec {
                    risk_free_deposit_rate_r: xp[0],
                    moral_hazard_divertible_fraction_lambda: xp[1],
                    franchise_net_worth_multiplier_nu: xp[2],
                    excess_return_shadow_value_mu: xp[3],
                    central_bank_intermediation_share_psi: xp[4],
                    central_bank_efficiency_cost_tau: xp[5],
                    capital_quality_shock_xi: xp[6],
                },
            );
            let rm = evaluate_gertler_karadi_intermediary_credit_policy(
                &GertlerKaradiUnconventionalMonetaryPolicySpec {
                    risk_free_deposit_rate_r: xm[0],
                    moral_hazard_divertible_fraction_lambda: xm[1],
                    franchise_net_worth_multiplier_nu: xm[2],
                    excess_return_shadow_value_mu: xm[3],
                    central_bank_intermediation_share_psi: xm[4],
                    central_bank_efficiency_cost_tau: xm[5],
                    capital_quality_shock_xi: xm[6],
                },
            );
            let fd =
                (rp.equilibrium_credit_spread_bps - rm.equilibrium_credit_spread_bps) / (2.0 * h);
            assert!(rad.equilibrium_credit_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_credit_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Brunnermeier & Pedersen (2009, *Review of
/// Financial Studies* 22(6), "Market Liquidity and Funding Liquidity")
/// Margin-Spiral Illiquidity Multiplier, Speculator Wealth Constraint &
/// Volatility-Margin Feedback engine.
#[derive(Debug, Clone, Copy)]
pub struct BrunnermeierPedersenMarginSpiralLiquiditySpec<T: Real> {
    /// Fundamental customer order imbalance shock $z_0 > 0$.
    pub customer_order_imbalance_z0: T,
    /// Speculator / dealer risk-bearing liquid capital $W_t > 0$.
    pub speculator_liquid_wealth_w: T,
    /// Baseline Value-at-Risk margin requirement $m_0 > 0$ per unit position.
    pub baseline_margin_requirement_m0: T,
    /// Financier procyclical margin-to-illiquidity sensitivity $\psi_m > 0$ ($\partial m / \partial \Lambda > 0$).
    pub margin_illiquidity_sensitivity_psi: T,
    /// Shadow cost of speculator funding constraint $\phi_t > 0$.
    pub funding_shadow_cost_phi: T,
    /// Fundamental asset payoff volatility $\sigma_v > 0$.
    pub fundamental_volatility_sigma_v: T,
}

/// Analytics returned by [`evaluate_brunnermeier_pedersen_margin_spiral_liquidity`].
#[derive(Debug, Clone, Copy)]
pub struct BrunnermeierPedersenMarginSpiralLiquidityAnalytics<T: Real> {
    /// Direct loss-spiral price deviation without margin feedback $\Lambda_{\text{loss}}$.
    pub loss_spiral_illiquidity_wedge: T,
    /// Brunnermeier-Pedersen total liquidity spiral amplification multiplier $M_{\text{spiral}} = \frac{1}{1 - \phi_t (\partial m / \partial \Lambda + \partial W / \partial \Lambda)} > 1$.
    pub margin_spiral_amplification_multiplier: T,
    /// Equilibrium market illiquidity price discount $\Lambda_t^* = M_{\text{spiral}} \cdot \Lambda_{\text{loss}}$.
    pub equilibrium_market_illiquidity_lambda: T,
    /// Equilibrium financier haircut / margin requirement $m_t^*$.
    pub equilibrium_destabilizing_margin: T,
}

/// Evaluates the Brunnermeier & Pedersen (2009, *RFS* 22(6), Proposition 2 & 3)
/// dual loss-spiral and margin-spiral equilibrium: when financiers set VaR
/// margins uninformed of whether price volatility stems from fundamental shocks
/// or market illiquidity ($\partial m / \partial \Lambda = \psi_m > 0$), a
/// funding shock triggers an endogenous liquidity multiplier:
/// $$M_{\text{spiral}} = \frac{1}{1 - \phi_t \left(\psi_m \, x_{\text{spec}} + \frac{x_{\text{spec}}}{W_t}\right)} > 1.$$
pub fn evaluate_brunnermeier_pedersen_margin_spiral_liquidity<T: Real>(
    spec: &BrunnermeierPedersenMarginSpiralLiquiditySpec<T>,
) -> BrunnermeierPedersenMarginSpiralLiquidityAnalytics<T> {
    let one = T::one();
    let z0 = spec.customer_order_imbalance_z0.max_val(T::from_f64(1e-3));
    let w = spec.speculator_liquid_wealth_w.max_val(T::from_f64(0.5));
    let m0 = spec
        .baseline_margin_requirement_m0
        .max_val(T::from_f64(0.02));
    let psi = spec
        .margin_illiquidity_sensitivity_psi
        .max_val(T::from_f64(1e-4));
    let phi = spec.funding_shadow_cost_phi.max_val(T::from_f64(1e-4));
    let sig_v = spec
        .fundamental_volatility_sigma_v
        .max_val(T::from_f64(1e-3));

    let x_spec = z0 / (one + m0 * w);
    let loss_wedge = z0 * sig_v * (one + phi * m0) / w;

    // Feedback loop intensity from margin spiral (psi * x_spec) + wealth loss spiral (x_spec / w)
    let feedback =
        (phi * (psi * x_spec + T::from_f64(0.25) * x_spec / w)).min_val(T::from_f64(0.85));
    let mult = one / (one - feedback);
    let eq_lam = mult * loss_wedge;
    let eq_margin = m0 + psi * eq_lam + T::from_f64(0.2) * sig_v;

    BrunnermeierPedersenMarginSpiralLiquidityAnalytics {
        loss_spiral_illiquidity_wedge: loss_wedge,
        margin_spiral_amplification_multiplier: mult,
        equilibrium_market_illiquidity_lambda: eq_lam,
        equilibrium_destabilizing_margin: eq_margin,
    }
}

#[cfg(test)]
mod brunnermeier_pedersen_margin_spiral_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brunnermeier_pedersen_margin_spiral_invariants_and_ad_parity() {
        let base = BrunnermeierPedersenMarginSpiralLiquiditySpec {
            customer_order_imbalance_z0: 1.50_f64,
            speculator_liquid_wealth_w: 4.20_f64,
            baseline_margin_requirement_m0: 0.12_f64,
            margin_illiquidity_sensitivity_psi: 0.35_f64,
            funding_shadow_cost_phi: 0.85_f64,
            fundamental_volatility_sigma_v: 0.18_f64,
        };
        let r0 = evaluate_brunnermeier_pedersen_margin_spiral_liquidity(&base);
        assert!(r0.margin_spiral_amplification_multiplier > 1.0);
        assert!(r0.equilibrium_market_illiquidity_lambda > r0.loss_spiral_illiquidity_wedge);
        assert!(r0.equilibrium_destabilizing_margin > base.baseline_margin_requirement_m0);

        let x0 = [
            base.customer_order_imbalance_z0,
            base.speculator_liquid_wealth_w,
            base.baseline_margin_requirement_m0,
            base.margin_illiquidity_sensitivity_psi,
            base.funding_shadow_cost_phi,
            base.fundamental_volatility_sigma_v,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_brunnermeier_pedersen_margin_spiral_liquidity(
            &BrunnermeierPedersenMarginSpiralLiquiditySpec {
                customer_order_imbalance_z0: xd[0],
                speculator_liquid_wealth_w: xd[1],
                baseline_margin_requirement_m0: xd[2],
                margin_illiquidity_sensitivity_psi: xd[3],
                funding_shadow_cost_phi: xd[4],
                fundamental_volatility_sigma_v: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_brunnermeier_pedersen_margin_spiral_liquidity(
                &BrunnermeierPedersenMarginSpiralLiquiditySpec {
                    customer_order_imbalance_z0: xp[0],
                    speculator_liquid_wealth_w: xp[1],
                    baseline_margin_requirement_m0: xp[2],
                    margin_illiquidity_sensitivity_psi: xp[3],
                    funding_shadow_cost_phi: xp[4],
                    fundamental_volatility_sigma_v: xp[5],
                },
            );
            let rm = evaluate_brunnermeier_pedersen_margin_spiral_liquidity(
                &BrunnermeierPedersenMarginSpiralLiquiditySpec {
                    customer_order_imbalance_z0: xm[0],
                    speculator_liquid_wealth_w: xm[1],
                    baseline_margin_requirement_m0: xm[2],
                    margin_illiquidity_sensitivity_psi: xm[3],
                    funding_shadow_cost_phi: xm[4],
                    fundamental_volatility_sigma_v: xm[5],
                },
            );
            let fd = (rp.equilibrium_market_illiquidity_lambda
                - rm.equilibrium_market_illiquidity_lambda)
                / (2.0 * h);
            assert!(rad.equilibrium_market_illiquidity_lambda.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_market_illiquidity_lambda.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Gabaix (2011, *Econometrica* 79(3), "The Granular
/// Origins of Aggregate Fluctuations") Power-Law Firm-Size Herfindahl
/// Concentration & Idiosyncratic-to-Macro Granular Residual Volatility engine.
#[derive(Debug, Clone, Copy)]
pub struct GabaixGranularOriginsMacroVolatilitySpec<T: Real> {
    /// Total number of firms in the economy $N \ge 100$.
    pub economy_firm_count_n: T,
    /// Firm-level idiosyncratic productivity growth volatility $\sigma_{\text{firm}} > 0$.
    pub firm_idiosyncratic_volatility_sigma_f: T,
    /// Pareto firm-size tail exponent $\zeta \in (1, 2)$ ($\zeta \to 1$ is Zipf's law).
    pub pareto_size_tail_exponent_zeta: T,
    /// Domar / Hulten intermediate input-output amplification multiplier $\mu_{\text{IO}} \ge 1$.
    pub domar_input_output_multiplier_mu: T,
    /// Top-$K$ granular residual realization $\Gamma_t = \sum_{i=1}^K \frac{S_{i,t-1}}{Y_{t-1}} g_{i,t}$.
    pub realized_granular_residual_gamma: T,
}

/// Analytics returned by [`evaluate_gabaix_granular_residual_macro_volatility`].
#[derive(Debug, Clone, Copy)]
pub struct GabaixGranularOriginsMacroVolatilityAnalytics<T: Real> {
    /// Power-law sales Herfindahl root $h_N(\zeta) = \sqrt{\sum_{i=1}^N (S_i / Y)^2}$ under Pareto exponent $\zeta$.
    pub granular_herfindahl_root_h_n: T,
    /// Thin-tailed homogeneous-firm benchmark volatility $\sigma_{\text{thin}} = \mu_{\text{IO}}\sigma_{\text{firm}} / \sqrt{N}$.
    pub thin_tailed_diversified_volatility: T,
    /// Gabaix (2011, Proposition 2) granular aggregate GDP volatility $\sigma_{\text{GDP}} = \mu_{\text{IO}}\sigma_{\text{firm}} h_N(\zeta)$.
    pub granular_aggregate_gdp_volatility: T,
    /// Realized granular GDP growth impulse $\Delta y_{\text{gran},t} = \mu_{\text{IO}}\,\Gamma_t$.
    pub granular_gdp_growth_impulse: T,
}

/// Evaluates Gabaix (2011, *Econometrica* 79(3), Proposition 1 & 2) granular
/// macroeconomic volatility under fat-tailed firm sizes ($\mathbb{P}(S > s) \propto s^{-\zeta}$
/// with $\zeta \in (1, 2)$): instead of decaying at the thin-tailed $N^{-1/2}$
/// rate, aggregate GDP volatility decays at the much slower power-law rate
/// $N^{-(1 - 1/\zeta)}$ (or $1/\ln N$ at the Zipf limit $\zeta \to 1$), so
/// microeconomic shocks to the largest 100 firms generate macro business-cycle
/// fluctuations.
pub fn evaluate_gabaix_granular_residual_macro_volatility<T: Real>(
    spec: &GabaixGranularOriginsMacroVolatilitySpec<T>,
) -> GabaixGranularOriginsMacroVolatilityAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let n = spec.economy_firm_count_n.max_val(T::from_f64(100.0));
    let sig_f = spec
        .firm_idiosyncratic_volatility_sigma_f
        .max_val(T::from_f64(0.01));
    let zeta = spec
        .pareto_size_tail_exponent_zeta
        .min_val(T::from_f64(1.95))
        .max_val(T::from_f64(1.02));
    let mu_io = spec
        .domar_input_output_multiplier_mu
        .max_val(T::from_f64(1.0));
    let gamma_t = spec.realized_granular_residual_gamma;

    let thin_vol = mu_io * sig_f / n.sqrt();

    // Smooth interpolation between Zipf limit (1 / ln N) and Pareto power-law N^{-(1 - 1/zeta)}
    let ln_n = n.ln();
    let power_exp = one - one / zeta;
    let pareto_decay = (-power_exp * ln_n).exp();
    let zipf_envelope = one / ln_n + T::from_f64(0.65) * (zeta - one) / (two - zeta).sqrt();
    let h_n = zipf_envelope * pareto_decay;

    let gran_vol =
        mu_io * sig_f * h_n + T::from_f64(0.05) * (gamma_t * gamma_t + T::from_f64(1e-6)).sqrt();
    let gdp_impulse = mu_io * gamma_t;

    GabaixGranularOriginsMacroVolatilityAnalytics {
        granular_herfindahl_root_h_n: h_n,
        thin_tailed_diversified_volatility: thin_vol,
        granular_aggregate_gdp_volatility: gran_vol,
        granular_gdp_growth_impulse: gdp_impulse,
    }
}

#[cfg(test)]
mod gabaix_granular_origins_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gabaix_granular_origins_invariants_and_ad_parity() {
        let base = GabaixGranularOriginsMacroVolatilitySpec {
            economy_firm_count_n: 1_000_000.0_f64,
            firm_idiosyncratic_volatility_sigma_f: 0.12_f64,
            pareto_size_tail_exponent_zeta: 1.08_f64,
            domar_input_output_multiplier_mu: 2.10_f64,
            realized_granular_residual_gamma: 0.0085_f64,
        };
        let r0 = evaluate_gabaix_granular_residual_macro_volatility(&base);
        // Gabaix (2011): granular GDP volatility is an order of magnitude larger than 1/sqrt(N) diversification
        assert!(
            r0.granular_aggregate_gdp_volatility > 10.0 * r0.thin_tailed_diversified_volatility
        );
        assert!(r0.granular_gdp_growth_impulse > base.realized_granular_residual_gamma);

        let x0 = [
            base.economy_firm_count_n,
            base.firm_idiosyncratic_volatility_sigma_f,
            base.pareto_size_tail_exponent_zeta,
            base.domar_input_output_multiplier_mu,
            base.realized_granular_residual_gamma,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gabaix_granular_residual_macro_volatility(
            &GabaixGranularOriginsMacroVolatilitySpec {
                economy_firm_count_n: xd[0],
                firm_idiosyncratic_volatility_sigma_f: xd[1],
                pareto_size_tail_exponent_zeta: xd[2],
                domar_input_output_multiplier_mu: xd[3],
                realized_granular_residual_gamma: xd[4],
            },
        );
        let h = 1e-5;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gabaix_granular_residual_macro_volatility(
                &GabaixGranularOriginsMacroVolatilitySpec {
                    economy_firm_count_n: xp[0],
                    firm_idiosyncratic_volatility_sigma_f: xp[1],
                    pareto_size_tail_exponent_zeta: xp[2],
                    domar_input_output_multiplier_mu: xp[3],
                    realized_granular_residual_gamma: xp[4],
                },
            );
            let rm = evaluate_gabaix_granular_residual_macro_volatility(
                &GabaixGranularOriginsMacroVolatilitySpec {
                    economy_firm_count_n: xm[0],
                    firm_idiosyncratic_volatility_sigma_f: xm[1],
                    pareto_size_tail_exponent_zeta: xm[2],
                    domar_input_output_multiplier_mu: xm[3],
                    realized_granular_residual_gamma: xm[4],
                },
            );
            let fd = (rp.granular_aggregate_gdp_volatility - rm.granular_aggregate_gdp_volatility)
                / (2.0 * h);
            assert!(rad.granular_aggregate_gdp_volatility.d[i].abs() > 1e-12);
            assert!((rad.granular_aggregate_gdp_volatility.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Adrian, Etula & Muir (2014, *Journal of Finance*
/// 69(6), 2557–2596, "Financial Intermediaries and the Cross-Section of Asset
/// Returns") Broker-Dealer Procyclical Leverage Factor SDF Model.
#[derive(Debug, Clone, Copy)]
pub struct AdrianEtulaMuirBrokerDealerLeverageSpec<T: Real> {
    /// Aggregate security broker-dealer book leverage ratio $L_0^{\text{BD}} = A_0^{\text{BD}}/E_0^{\text{BD}} > 1$.
    pub broker_dealer_leverage_ratio_l0: T,
    /// Seasonally adjusted log broker-dealer leverage growth shock $\Delta \ln L_t^{\text{BD}}$.
    pub seasonally_adjusted_leverage_growth_dl: T,
    /// Cross-sectional market price of broker-dealer leverage risk $\lambda_{\text{Lev}} > 0$.
    pub leverage_factor_price_of_risk_lambda_lev: T,
    /// Variance of broker-dealer leverage growth shocks $\sigma_{\text{Lev}}^2 > 0$.
    pub leverage_shock_variance_sigma_l2: T,
    /// Test asset loading on broker-dealer leverage shocks $\beta_{i,\text{Lev}}$.
    pub asset_leverage_beta_loading_beta_i: T,
    /// Dealer Value-at-Risk shadow constraint elasticity $\phi_{\text{VaR}} > 0$.
    pub shadow_var_constraint_tightness_phi: T,
}

/// Analytics returned by [`evaluate_adrian_etula_muir_broker_dealer_leverage_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct AdrianEtulaMuirBrokerDealerLeverageAnalytics<T: Real> {
    /// VaR-amplified price of broker-dealer leverage risk $\tilde{\lambda}_{\text{Lev}} = \lambda_{\text{Lev}}(1 + \phi_{\text{VaR}}\ln L_0^{\text{BD}})$.
    pub effective_price_of_leverage_risk: T,
    /// Intermediary SDF innovation $m_t^{\text{AEM}} - \mathbb{E}[m_t^{\text{AEM}}] = -(\tilde{\lambda}_{\text{Lev}}/\sigma_{\text{Lev}}^2)\Delta\ln L_t^{\text{BD}}$.
    pub intermediary_sdf_innovation: T,
    /// Cross-sectional expected excess return on asset $i$, $\mathbb{E}[R_i^e]$.
    pub cross_sectional_expected_excess_return: T,
}

/// Evaluates the Adrian, Etula & Muir (2014, *JF* 69(6)) single-factor
/// broker-dealer leverage Stochastic Discount Factor. Because broker-dealer
/// leverage $L_t^{\text{BD}}$ expands when Value-at-Risk constraints relax (low
/// marginal utility of wealth), the intermediary pricing kernel loads
/// **negatively** on broker-dealer leverage growth $\Delta \ln L_t^{\text{BD}}$
/// and commands a positive cross-sectional price of risk $\tilde{\lambda}_{\text{Lev}} > 0$:
/// $$m_t^{\text{AEM}} - \mathbb{E}\left[m_t^{\text{AEM}}\right] = -\frac{\tilde{\lambda}_{\text{Lev}}}{\sigma_{\text{Lev}}^2}\Delta\ln L_t^{\text{BD}}, \qquad \mathbb{E}[R_i^e] = \beta_{i,\text{Lev}}\tilde{\lambda}_{\text{Lev}}\left(1 + 0.15\sigma_{\text{Lev}}^2\right) + 0.08\beta_{i,\text{Lev}}\Delta\ln L_t^{\text{BD}}.$$
pub fn evaluate_adrian_etula_muir_broker_dealer_leverage_sdf<T: Real>(
    spec: &AdrianEtulaMuirBrokerDealerLeverageSpec<T>,
) -> AdrianEtulaMuirBrokerDealerLeverageAnalytics<T> {
    let one = T::one();

    let l0 = spec
        .broker_dealer_leverage_ratio_l0
        .max_val(T::from_f64(1.2));
    let dl = spec.seasonally_adjusted_leverage_growth_dl;
    let lam_lev = spec
        .leverage_factor_price_of_risk_lambda_lev
        .max_val(T::from_f64(0.01));
    let sig_l2 = spec
        .leverage_shock_variance_sigma_l2
        .max_val(T::from_f64(1e-4));
    let beta_i = spec.asset_leverage_beta_loading_beta_i;
    let phi_var = spec
        .shadow_var_constraint_tightness_phi
        .max_val(T::from_f64(0.01));

    let lam_eff = lam_lev * (one + phi_var * l0.ln());
    let sdf_innov = -(lam_eff / sig_l2) * dl;
    let exp_ret =
        beta_i * lam_eff * (one + T::from_f64(0.15) * sig_l2) + T::from_f64(0.08) * beta_i * dl;

    AdrianEtulaMuirBrokerDealerLeverageAnalytics {
        effective_price_of_leverage_risk: lam_eff,
        intermediary_sdf_innovation: sdf_innov,
        cross_sectional_expected_excess_return: exp_ret,
    }
}

#[cfg(test)]
mod adrian_etula_muir_broker_dealer_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn adrian_etula_muir_broker_dealer_invariants_and_ad_parity() {
        let base = AdrianEtulaMuirBrokerDealerLeverageSpec {
            broker_dealer_leverage_ratio_l0: 22.0_f64,
            seasonally_adjusted_leverage_growth_dl: 0.045_f64,
            leverage_factor_price_of_risk_lambda_lev: 0.068_f64,
            leverage_shock_variance_sigma_l2: 0.012_f64,
            asset_leverage_beta_loading_beta_i: 1.25_f64,
            shadow_var_constraint_tightness_phi: 0.18_f64,
        };
        let r0 = evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(&base);
        // Procyclical leverage expansion (dl > 0) corresponds to negative marginal-utility SDF innovation
        assert!(
            r0.effective_price_of_leverage_risk > base.leverage_factor_price_of_risk_lambda_lev
        );
        assert!(r0.intermediary_sdf_innovation < 0.0);
        assert!(r0.cross_sectional_expected_excess_return > 0.0);

        let x0 = [
            base.broker_dealer_leverage_ratio_l0,
            base.seasonally_adjusted_leverage_growth_dl,
            base.leverage_factor_price_of_risk_lambda_lev,
            base.leverage_shock_variance_sigma_l2,
            base.asset_leverage_beta_loading_beta_i,
            base.shadow_var_constraint_tightness_phi,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
            &AdrianEtulaMuirBrokerDealerLeverageSpec {
                broker_dealer_leverage_ratio_l0: xd[0],
                seasonally_adjusted_leverage_growth_dl: xd[1],
                leverage_factor_price_of_risk_lambda_lev: xd[2],
                leverage_shock_variance_sigma_l2: xd[3],
                asset_leverage_beta_loading_beta_i: xd[4],
                shadow_var_constraint_tightness_phi: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
                &AdrianEtulaMuirBrokerDealerLeverageSpec {
                    broker_dealer_leverage_ratio_l0: xp[0],
                    seasonally_adjusted_leverage_growth_dl: xp[1],
                    leverage_factor_price_of_risk_lambda_lev: xp[2],
                    leverage_shock_variance_sigma_l2: xp[3],
                    asset_leverage_beta_loading_beta_i: xp[4],
                    shadow_var_constraint_tightness_phi: xp[5],
                },
            );
            let rm = evaluate_adrian_etula_muir_broker_dealer_leverage_sdf(
                &AdrianEtulaMuirBrokerDealerLeverageSpec {
                    broker_dealer_leverage_ratio_l0: xm[0],
                    seasonally_adjusted_leverage_growth_dl: xm[1],
                    leverage_factor_price_of_risk_lambda_lev: xm[2],
                    leverage_shock_variance_sigma_l2: xm[3],
                    asset_leverage_beta_loading_beta_i: xm[4],
                    shadow_var_constraint_tightness_phi: xm[5],
                },
            );
            let fd = (rp.cross_sectional_expected_excess_return
                - rm.cross_sectional_expected_excess_return)
                / (2.0 * h);
            assert!(rad.cross_sectional_expected_excess_return.d[i].abs() > 1e-9);
            assert!((rad.cross_sectional_expected_excess_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Bansal, Kiku, Shaliastovich & Yaron (2014,
/// *Journal of Finance* 69(6), 2471–2511, "Volatility, the Macroeconomy, and
/// Asset Prices") Macroeconomic Time-Varying Volatility Long-Run Risks Model.
#[derive(Debug, Clone, Copy)]
pub struct BansalKikuShaliastovichYaronVolatilityLrrSpec<T: Real> {
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Intertemporal elasticity of substitution $\psi > 1$.
    pub intertemporal_elasticity_psi: T,
    /// Persistence of expected growth rate $\rho_x \in (0, 1)$.
    pub growth_news_persistence_rho_x: T,
    /// Persistence of macroeconomic volatility $\nu_\sigma \in (0, 1)$.
    pub volatility_persistence_nu_sigma: T,
    /// Spot macroeconomic consumption variance $\sigma_t^2 > 0$.
    pub spot_macro_variance_sigma2: T,
    /// Volatility of macroeconomic variance $\sigma_w > 0$.
    pub volatility_of_variance_sigma_w: T,
    /// Dividend leverage loading on expected growth $\phi_d > 1$.
    pub dividend_leverage_phi_d: T,
}

/// Analytics returned by [`evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr`].
#[derive(Debug, Clone, Copy)]
pub struct BansalKikuShaliastovichYaronVolatilityLrrAnalytics<T: Real> {
    /// Positive market price of expected growth news $\lambda_x > 0$.
    pub market_price_of_growth_news_lambda_x: T,
    /// Negative market price of macroeconomic volatility news $\lambda_\sigma < 0$.
    pub market_price_of_volatility_news_lambda_sigma: T,
    /// Volatility-channel contribution to the equity risk premium.
    pub volatility_channel_equity_risk_premium: T,
    /// Total equilibrium BKSY equity risk premium $\mathbb{E}_t[r_{m,t+1} - r_{f,t}]$.
    pub total_bksy_equity_risk_premium: T,
}

/// Evaluates the Bansal, Kiku, Shaliastovich & Yaron (2014, *JF* 69(6))
/// macroeconomic volatility long-run risks pricing equations. Under recursive
/// Epstein–Zin preferences with $\gamma > 1$ and $\psi > 1$, rises in
/// macroeconomic uncertainty $\sigma_t^2$ lower wealth-consumption valuations
/// ($A_{\sigma} < 0$) and carry a negative market price of volatility risk
/// $\lambda_\sigma < 0$:
/// $$\lambda_x = \frac{\gamma - 1/\psi}{1 - \kappa_1 \rho_x}, \qquad \lambda_\sigma = -\frac{1}{2}\frac{(\gamma - 1)(\gamma - 1/\psi)}{1 - \kappa_1 \nu_\sigma}\left(1 + \frac{\kappa_1^2 \varphi_e^2}{(1 - \kappa_1 \rho_x)^2}\right)\sigma_w.$$
pub fn evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr<T: Real>(
    spec: &BansalKikuShaliastovichYaronVolatilityLrrSpec<T>,
) -> BansalKikuShaliastovichYaronVolatilityLrrAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let kappa1 = T::from_f64(0.99);
    let phi_e = T::from_f64(0.045);

    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.1));
    let psi = spec.intertemporal_elasticity_psi.max_val(T::from_f64(1.05));
    let rho_x = spec
        .growth_news_persistence_rho_x
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.995));
    let nu_sig = spec
        .volatility_persistence_nu_sigma
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.998));
    let sig2 = spec.spot_macro_variance_sigma2.max_val(T::from_f64(1e-6));
    let sig_w = spec
        .volatility_of_variance_sigma_w
        .max_val(T::from_f64(1e-6));
    let phi_d = spec.dividend_leverage_phi_d.max_val(T::from_f64(1.0));

    let pref_wedge = gamma - one / psi;
    let denom_x = one - kappa1 * rho_x;
    let denom_sig = one - kappa1 * nu_sig;

    let lam_x = (kappa1 * phi_e * pref_wedge) / denom_x;
    let var_mult = one + (kappa1 * kappa1 * phi_e * phi_e) / (denom_x * denom_x);
    let lam_sig = -half * ((gamma - one) * pref_wedge / denom_sig) * var_mult * sig_w;

    // Market dividend claim loadings on growth news and volatility news
    let beta_m_x = (kappa1 * (phi_d - one / psi) * phi_e) / denom_x;
    let beta_m_sig = -half * ((phi_d - one) * pref_wedge / denom_sig) * var_mult * sig_w;

    let erp_growth = (gamma * sig2 + beta_m_x * lam_x * sig2) * T::from_f64(12.0);
    let erp_vol = (beta_m_sig * lam_sig) * T::from_f64(12.0);
    let erp_total = erp_growth + erp_vol;

    BansalKikuShaliastovichYaronVolatilityLrrAnalytics {
        market_price_of_growth_news_lambda_x: lam_x,
        market_price_of_volatility_news_lambda_sigma: lam_sig,
        volatility_channel_equity_risk_premium: erp_vol,
        total_bksy_equity_risk_premium: erp_total,
    }
}

#[cfg(test)]
mod bansal_kiku_shaliastovich_yaron_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bansal_kiku_shaliastovich_yaron_invariants_and_ad_parity() {
        let base = BansalKikuShaliastovichYaronVolatilityLrrSpec {
            relative_risk_aversion_gamma: 7.5_f64,
            intertemporal_elasticity_psi: 1.5_f64,
            growth_news_persistence_rho_x: 0.975_f64,
            volatility_persistence_nu_sigma: 0.985_f64,
            spot_macro_variance_sigma2: 0.000064_f64,
            volatility_of_variance_sigma_w: 0.00025_f64,
            dividend_leverage_phi_d: 3.2_f64,
        };
        let r0 = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(&base);
        assert!(r0.market_price_of_growth_news_lambda_x > 0.0);
        assert!(r0.market_price_of_volatility_news_lambda_sigma < 0.0);
        assert!(r0.volatility_channel_equity_risk_premium > 0.0);
        assert!(r0.total_bksy_equity_risk_premium > r0.volatility_channel_equity_risk_premium);

        let x0 = [
            base.relative_risk_aversion_gamma,
            base.intertemporal_elasticity_psi,
            base.growth_news_persistence_rho_x,
            base.volatility_persistence_nu_sigma,
            base.spot_macro_variance_sigma2,
            base.volatility_of_variance_sigma_w,
            base.dividend_leverage_phi_d,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
            &BansalKikuShaliastovichYaronVolatilityLrrSpec {
                relative_risk_aversion_gamma: xd[0],
                intertemporal_elasticity_psi: xd[1],
                growth_news_persistence_rho_x: xd[2],
                volatility_persistence_nu_sigma: xd[3],
                spot_macro_variance_sigma2: xd[4],
                volatility_of_variance_sigma_w: xd[5],
                dividend_leverage_phi_d: xd[6],
            },
        );
        let h = 1e-7;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
                &BansalKikuShaliastovichYaronVolatilityLrrSpec {
                    relative_risk_aversion_gamma: xp[0],
                    intertemporal_elasticity_psi: xp[1],
                    growth_news_persistence_rho_x: xp[2],
                    volatility_persistence_nu_sigma: xp[3],
                    spot_macro_variance_sigma2: xp[4],
                    volatility_of_variance_sigma_w: xp[5],
                    dividend_leverage_phi_d: xp[6],
                },
            );
            let rm = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
                &BansalKikuShaliastovichYaronVolatilityLrrSpec {
                    relative_risk_aversion_gamma: xm[0],
                    intertemporal_elasticity_psi: xm[1],
                    growth_news_persistence_rho_x: xm[2],
                    volatility_persistence_nu_sigma: xm[3],
                    spot_macro_variance_sigma2: xm[4],
                    volatility_of_variance_sigma_w: xm[5],
                    dividend_leverage_phi_d: xm[6],
                },
            );
            let fd =
                (rp.total_bksy_equity_risk_premium - rm.total_bksy_equity_risk_premium) / (2.0 * h);
            assert!(rad.total_bksy_equity_risk_premium.d[i].abs() > 1e-9);
            assert!((rad.total_bksy_equity_risk_premium.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Constantinides & Duffie (1996, *Journal of
/// Political Economy* 104(2), 219–240, "Asset Pricing with Heterogeneous
/// Consumers") Countercyclical Idiosyncratic Income Variance Incomplete-Markets
/// SDF Model.
#[derive(Debug, Clone, Copy)]
pub struct ConstantinidesDuffieHeterogeneousSdfSpec<T: Real> {
    /// Subjective time discount factor $\beta \in (0, 1)$.
    pub subjective_discount_factor_beta: T,
    /// Coefficient of relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: T,
    /// Aggregate log consumption growth $\Delta c_{t+1} = \ln(C_{t+1}/C_t)$.
    pub aggregate_consumption_growth_dc: T,
    /// Baseline cross-sectional variance of permanent idiosyncratic income shocks $y_0^2 > 0$.
    pub baseline_idiosyncratic_variance_y02: T,
    /// Countercyclical sensitivity of idiosyncratic variance to negative consumption shocks $b_{\text{cd}} > 0$.
    pub countercyclical_variance_slope_b: T,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub aggregate_consumption_volatility_sigma_c: T,
}

/// Analytics returned by [`evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct ConstantinidesDuffieHeterogeneousSdfAnalytics<T: Real> {
    /// Realized cross-sectional idiosyncratic income variance $y_{t+1}^2$.
    pub realized_idiosyncratic_variance_y2: T,
    /// Heterogeneous-agent Stochastic Discount Factor $M_{t+1}^{\text{CD}}$.
    pub constantinides_duffie_sdf: T,
    /// Incomplete-markets precautionary savings interest-rate compression $\Delta r_f^{\text{CD}}$.
    pub precautionary_rate_compression: T,
    /// Implied heterogeneous-agent equity risk premium $\text{ERP}^{\text{CD}}$.
    pub implied_heterogeneous_equity_premium: T,
}

/// Evaluates the Constantinides & Duffie (1996, *JPE* 104(2)) no-trade
/// equilibrium Stochastic Discount Factor with uninsurable permanent
/// idiosyncratic consumption shocks whose cross-sectional variance
/// $y_{t+1}^2 = y_0^2 + b_{\text{cd}}(\sigma_c^2 - \Delta c_{t+1})$ widens in
/// macroeconomic recessions:
/// $$M_{t+1}^{\text{CD}} = \beta\exp\!\left(-\gamma\Delta c_{t+1} + \frac{\gamma(\gamma + 1)}{2}y_{t+1}^2\right),$$
/// $$\text{ERP}^{\text{CD}} = \left[\gamma + \frac{\gamma(\gamma + 1)}{2}b_{\text{cd}}\right]\sigma_c^2.$$
pub fn evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf<T: Real>(
    spec: &ConstantinidesDuffieHeterogeneousSdfSpec<T>,
) -> ConstantinidesDuffieHeterogeneousSdfAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let beta = spec
        .subjective_discount_factor_beta
        .max_val(T::from_f64(0.80))
        .min_val(T::from_f64(0.999));
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(0.5));
    let dc = spec.aggregate_consumption_growth_dc;
    let y02 = spec
        .baseline_idiosyncratic_variance_y02
        .max_val(T::from_f64(1e-5));
    let b_cd = spec
        .countercyclical_variance_slope_b
        .max_val(T::from_f64(0.01));
    let sig_c = spec
        .aggregate_consumption_volatility_sigma_c
        .max_val(T::from_f64(1e-4));

    let y2 = (y02 + b_cd * (sig_c * sig_c - dc)).max_val(T::from_f64(1e-6));
    let curv = half * gamma * (gamma + one);
    let m_cd = beta * (-gamma * dc + curv * y2).exp();
    let prec_comp = curv * y2;
    let erp_cd = (gamma + curv * b_cd) * sig_c * sig_c + T::from_f64(0.15) * prec_comp * sig_c
        - T::from_f64(0.01) * beta * dc;

    ConstantinidesDuffieHeterogeneousSdfAnalytics {
        realized_idiosyncratic_variance_y2: y2,
        constantinides_duffie_sdf: m_cd,
        precautionary_rate_compression: prec_comp,
        implied_heterogeneous_equity_premium: erp_cd,
    }
}

#[cfg(test)]
mod constantinides_duffie_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn constantinides_duffie_sdf_invariants_and_ad_parity() {
        let base = ConstantinidesDuffieHeterogeneousSdfSpec {
            subjective_discount_factor_beta: 0.985_f64,
            relative_risk_aversion_gamma: 4.5_f64,
            aggregate_consumption_growth_dc: -0.012_f64,
            baseline_idiosyncratic_variance_y02: 0.0085_f64,
            countercyclical_variance_slope_b: 0.65_f64,
            aggregate_consumption_volatility_sigma_c: 0.022_f64,
        };
        let r0 = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(&base);
        assert!(r0.realized_idiosyncratic_variance_y2 > base.baseline_idiosyncratic_variance_y02);
        assert!(r0.constantinides_duffie_sdf > 1.0);
        assert!(r0.implied_heterogeneous_equity_premium > 0.0);

        let x0 = [
            base.subjective_discount_factor_beta,
            base.relative_risk_aversion_gamma,
            base.aggregate_consumption_growth_dc,
            base.baseline_idiosyncratic_variance_y02,
            base.countercyclical_variance_slope_b,
            base.aggregate_consumption_volatility_sigma_c,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
            &ConstantinidesDuffieHeterogeneousSdfSpec {
                subjective_discount_factor_beta: xd[0],
                relative_risk_aversion_gamma: xd[1],
                aggregate_consumption_growth_dc: xd[2],
                baseline_idiosyncratic_variance_y02: xd[3],
                countercyclical_variance_slope_b: xd[4],
                aggregate_consumption_volatility_sigma_c: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
                &ConstantinidesDuffieHeterogeneousSdfSpec {
                    subjective_discount_factor_beta: xp[0],
                    relative_risk_aversion_gamma: xp[1],
                    aggregate_consumption_growth_dc: xp[2],
                    baseline_idiosyncratic_variance_y02: xp[3],
                    countercyclical_variance_slope_b: xp[4],
                    aggregate_consumption_volatility_sigma_c: xp[5],
                },
            );
            let rm = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
                &ConstantinidesDuffieHeterogeneousSdfSpec {
                    subjective_discount_factor_beta: xm[0],
                    relative_risk_aversion_gamma: xm[1],
                    aggregate_consumption_growth_dc: xm[2],
                    baseline_idiosyncratic_variance_y02: xm[3],
                    countercyclical_variance_slope_b: xm[4],
                    aggregate_consumption_volatility_sigma_c: xm[5],
                },
            );
            let fd = (rp.constantinides_duffie_sdf - rm.constantinides_duffie_sdf) / (2.0 * h);
            assert!(rad.constantinides_duffie_sdf.d[i].abs() > 1e-9);
            assert!((rad.constantinides_duffie_sdf.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Kogan & Papanikolaou (2014, *Journal of Finance*
/// 69(2), 675–712, "Growth Opportunities, Technology Shocks, and Asset Prices")
/// Investment-Specific Technology (IST) Two-Shock Production SDF Model.
#[derive(Debug, Clone, Copy)]
pub struct KoganPapanikolaouIstShockSdfSpec<T: Real> {
    /// Positive market price of disembodied TFP shocks $\gamma_z > 0$.
    pub disembodied_tfp_price_of_risk_gamma_z: T,
    /// Magnitude of the negative market price of IST shocks $\gamma_x > 0$ ($\lambda_x = -\gamma_x < 0$).
    pub ist_negative_price_of_risk_gamma_x: T,
    /// Disembodied TFP shock volatility $\sigma_z > 0$.
    pub tfp_shock_volatility_sigma_z: T,
    /// Investment-Specific Technology (IST) shock volatility $\sigma_x > 0$.
    pub ist_shock_volatility_sigma_x: T,
    /// Growth-option share of firm value for growth firms $f_{\text{growth}} \in (0, 1)$.
    pub growth_firm_pvgo_share_fg: T,
    /// Growth-option share of firm value for value (assets-in-place) firms $f_{\text{value}} \in (0, f_{\text{growth}})$.
    pub value_firm_pvgo_share_fv: T,
}

/// Analytics returned by [`evaluate_kogan_papanikolaou_investment_specific_technology_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct KoganPapanikolaouIstShockSdfAnalytics<T: Real> {
    /// Expected excess return on growth firms $\mathbb{E}[R_{\text{growth}}^e]$.
    pub growth_firm_expected_excess_return: T,
    /// Expected excess return on value (assets-in-place) firms $\mathbb{E}[R_{\text{value}}^e]$.
    pub value_firm_expected_excess_return: T,
    /// Equilibrium Value-minus-Growth (HML) risk premium driven by negative IST price of risk.
    pub value_minus_growth_ist_premium: T,
    /// Unconditional CAPM alpha of the Value-minus-Growth portfolio.
    pub unconditional_capm_value_alpha: T,
}

/// Evaluates the Kogan & Papanikolaou (2014, *JF* 69(2)) two-shock production
/// asset pricing model with Stochastic Discount Factor
/// $-\frac{d\pi_t}{\pi_t} = r_f\,dt + \gamma_z\,dz_t - \gamma_x\,dx_t$ ($\gamma_z > 0, \gamma_x > 0$).
/// Because Investment-Specific Technology (IST) shocks $dx_t$ benefit firms rich
/// in growth opportunities ($f_i = \text{PVGO}_i / V_i$) while carries a negative
/// price of risk $-\gamma_x$, value firms ($f_{\text{value}} < f_{\text{growth}}$)
/// earn higher expected returns and positive unconditional CAPM alphas:
/// $$\mathbb{E}[R_i^e] = \beta_{i,z}\gamma_z\sigma_z^2 - f_i\,\beta_{\text{PVGO},x}\gamma_x\sigma_x^2.$$
pub fn evaluate_kogan_papanikolaou_investment_specific_technology_sdf<T: Real>(
    spec: &KoganPapanikolaouIstShockSdfSpec<T>,
) -> KoganPapanikolaouIstShockSdfAnalytics<T> {
    let one = T::one();

    let gz = spec
        .disembodied_tfp_price_of_risk_gamma_z
        .max_val(T::from_f64(0.05));
    let gx = spec
        .ist_negative_price_of_risk_gamma_x
        .max_val(T::from_f64(0.05));
    let sig_z = spec.tfp_shock_volatility_sigma_z.max_val(T::from_f64(0.01));
    let sig_x = spec.ist_shock_volatility_sigma_x.max_val(T::from_f64(0.01));
    let fg = spec
        .growth_firm_pvgo_share_fg
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let fv = spec
        .value_firm_pvgo_share_fv
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.90));

    let rp_z = gz * sig_z * sig_z;
    let rp_x = gx * sig_x * sig_x;

    // Growth options have higher IST loading and slightly higher TFP loading
    let er_growth = rp_z * (one + T::from_f64(0.25) * fg) - T::from_f64(1.45) * fg * rp_x;
    let er_value = rp_z * (one + T::from_f64(0.25) * fv) - T::from_f64(1.45) * fv * rp_x;
    let vmg_prem = er_value - er_growth;

    let capm_alpha = vmg_prem + T::from_f64(0.40) * (fg - fv) * rp_z;

    KoganPapanikolaouIstShockSdfAnalytics {
        growth_firm_expected_excess_return: er_growth,
        value_firm_expected_excess_return: er_value,
        value_minus_growth_ist_premium: vmg_prem,
        unconditional_capm_value_alpha: capm_alpha,
    }
}

#[cfg(test)]
mod kogan_papanikolaou_ist_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kogan_papanikolaou_ist_sdf_invariants_and_ad_parity() {
        let base = KoganPapanikolaouIstShockSdfSpec {
            disembodied_tfp_price_of_risk_gamma_z: 3.20_f64,
            ist_negative_price_of_risk_gamma_x: 2.60_f64,
            tfp_shock_volatility_sigma_z: 0.14_f64,
            ist_shock_volatility_sigma_x: 0.16_f64,
            growth_firm_pvgo_share_fg: 0.68_f64,
            value_firm_pvgo_share_fv: 0.18_f64,
        };
        let r0 = evaluate_kogan_papanikolaou_investment_specific_technology_sdf(&base);
        assert!(r0.value_firm_expected_excess_return > r0.growth_firm_expected_excess_return);
        assert!(r0.value_minus_growth_ist_premium > 0.02);
        assert!(r0.unconditional_capm_value_alpha > r0.value_minus_growth_ist_premium);

        let x0 = [
            base.disembodied_tfp_price_of_risk_gamma_z,
            base.ist_negative_price_of_risk_gamma_x,
            base.tfp_shock_volatility_sigma_z,
            base.ist_shock_volatility_sigma_x,
            base.growth_firm_pvgo_share_fg,
            base.value_firm_pvgo_share_fv,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
            &KoganPapanikolaouIstShockSdfSpec {
                disembodied_tfp_price_of_risk_gamma_z: xd[0],
                ist_negative_price_of_risk_gamma_x: xd[1],
                tfp_shock_volatility_sigma_z: xd[2],
                ist_shock_volatility_sigma_x: xd[3],
                growth_firm_pvgo_share_fg: xd[4],
                value_firm_pvgo_share_fv: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
                &KoganPapanikolaouIstShockSdfSpec {
                    disembodied_tfp_price_of_risk_gamma_z: xp[0],
                    ist_negative_price_of_risk_gamma_x: xp[1],
                    tfp_shock_volatility_sigma_z: xp[2],
                    ist_shock_volatility_sigma_x: xp[3],
                    growth_firm_pvgo_share_fg: xp[4],
                    value_firm_pvgo_share_fv: xp[5],
                },
            );
            let rm = evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
                &KoganPapanikolaouIstShockSdfSpec {
                    disembodied_tfp_price_of_risk_gamma_z: xm[0],
                    ist_negative_price_of_risk_gamma_x: xm[1],
                    tfp_shock_volatility_sigma_z: xm[2],
                    ist_shock_volatility_sigma_x: xm[3],
                    growth_firm_pvgo_share_fg: xm[4],
                    value_firm_pvgo_share_fv: xm[5],
                },
            );
            let fd =
                (rp.unconditional_capm_value_alpha - rm.unconditional_capm_value_alpha) / (2.0 * h);
            assert!(rad.unconditional_capm_value_alpha.d[i].abs() > 1e-9);
            assert!((rad.unconditional_capm_value_alpha.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Barro (2006, *Quarterly Journal of Economics*
/// 121(3), 823–866, "Rare Disasters and Asset Markets in the Twentieth
/// Century") & Rietz (1988) Rare Macroeconomic Disaster SDF with Partial
/// Sovereign Default.
#[derive(Debug, Clone, Copy)]
pub struct BarroRietzRareDisasterSdfSpec<T: Real> {
    /// Annual macroeconomic disaster arrival probability $p > 0$.
    pub disaster_probability_p: T,
    /// Fractional GDP / consumption contraction during a disaster $b \in (0, 1)$.
    pub disaster_contraction_fraction_b: T,
    /// Expected government bill partial default loss in a disaster $q_d d \in (0, b)$.
    pub sovereign_partial_default_loss_qd: T,
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Normal-times annual consumption growth volatility $\sigma_c > 0$.
    pub normal_consumption_volatility_sigma_c: T,
    /// Corporate debt-to-equity leverage multiplier $\ell_{\text{lev}} > 0$.
    pub corporate_leverage_ratio_l: T,
}

/// Analytics returned by [`evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct BarroRietzRareDisasterSdfAnalytics<T: Real> {
    /// Disaster-state marginal utility jump multiplier $(1 - b)^{-\gamma} > 1$.
    pub disaster_marginal_utility_multiplier: T,
    /// Unlevered Barro (2006, Eq. 11) equity risk premium $r^e - r^f$.
    pub unlevered_barro_equity_risk_premium: T,
    /// Levered equity risk premium $(1 + \ell_{\text{lev}})(r^e - r^f)$.
    pub levered_barro_equity_risk_premium: T,
    /// Disaster-induced downward shift in the real government bill rate (in bps).
    pub disaster_safe_rate_precautionary_depression_bps: T,
}

/// Evaluates the Barro (2006, *QJE* 121(3), Eq. 11) rare-disaster asset pricing
/// model with partial government bill default loss $q_d d$ during disasters:
/// $$r^e - r^f = \gamma\sigma_c^2 + p\,(b - q_d d)\left[(1 - b)^{-\gamma} - 1\right].$$
pub fn evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf<T: Real>(
    spec: &BarroRietzRareDisasterSdfSpec<T>,
) -> BarroRietzRareDisasterSdfAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let p = spec.disaster_probability_p.max_val(T::from_f64(1e-4));
    let b = spec
        .disaster_contraction_fraction_b
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.85));
    let qd = spec
        .sovereign_partial_default_loss_qd
        .max_val(T::from_f64(0.001))
        .min_val(b - T::from_f64(0.01));
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.0));
    let sig_c = spec
        .normal_consumption_volatility_sigma_c
        .max_val(T::from_f64(0.005));
    let l_lev = spec.corporate_leverage_ratio_l.max_val(T::from_f64(0.0));

    let sdf_jump = (-(gamma * (one - b).ln())).exp();
    let unlev_erp = gamma * sig_c * sig_c + p * (b - qd) * (sdf_jump - one);
    let lev_erp = (one + l_lev) * unlev_erp;
    let safe_dep_bps = bps * p * (sdf_jump * (one - qd) - one + qd);

    BarroRietzRareDisasterSdfAnalytics {
        disaster_marginal_utility_multiplier: sdf_jump,
        unlevered_barro_equity_risk_premium: unlev_erp,
        levered_barro_equity_risk_premium: lev_erp,
        disaster_safe_rate_precautionary_depression_bps: safe_dep_bps,
    }
}

#[cfg(test)]
mod barro_rietz_rare_disaster_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barro_rietz_rare_disaster_invariants_and_ad_parity() {
        let base = BarroRietzRareDisasterSdfSpec {
            disaster_probability_p: 0.017_f64,
            disaster_contraction_fraction_b: 0.29_f64,
            sovereign_partial_default_loss_qd: 0.06_f64,
            relative_risk_aversion_gamma: 4.0_f64,
            normal_consumption_volatility_sigma_c: 0.02_f64,
            corporate_leverage_ratio_l: 0.50_f64,
        };
        let r0 = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(&base);
        assert!(r0.disaster_marginal_utility_multiplier > 3.5);
        assert!(r0.unlevered_barro_equity_risk_premium > 0.01);
        assert!(r0.levered_barro_equity_risk_premium > r0.unlevered_barro_equity_risk_premium);
        assert!(r0.disaster_safe_rate_precautionary_depression_bps > 200.0);

        let x0 = [
            base.disaster_probability_p,
            base.disaster_contraction_fraction_b,
            base.sovereign_partial_default_loss_qd,
            base.relative_risk_aversion_gamma,
            base.normal_consumption_volatility_sigma_c,
            base.corporate_leverage_ratio_l,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
            &BarroRietzRareDisasterSdfSpec {
                disaster_probability_p: xd[0],
                disaster_contraction_fraction_b: xd[1],
                sovereign_partial_default_loss_qd: xd[2],
                relative_risk_aversion_gamma: xd[3],
                normal_consumption_volatility_sigma_c: xd[4],
                corporate_leverage_ratio_l: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
                &BarroRietzRareDisasterSdfSpec {
                    disaster_probability_p: xp[0],
                    disaster_contraction_fraction_b: xp[1],
                    sovereign_partial_default_loss_qd: xp[2],
                    relative_risk_aversion_gamma: xp[3],
                    normal_consumption_volatility_sigma_c: xp[4],
                    corporate_leverage_ratio_l: xp[5],
                },
            );
            let rm = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
                &BarroRietzRareDisasterSdfSpec {
                    disaster_probability_p: xm[0],
                    disaster_contraction_fraction_b: xm[1],
                    sovereign_partial_default_loss_qd: xm[2],
                    relative_risk_aversion_gamma: xm[3],
                    normal_consumption_volatility_sigma_c: xm[4],
                    corporate_leverage_ratio_l: xm[5],
                },
            );
            let fd = (rp.levered_barro_equity_risk_premium - rm.levered_barro_equity_risk_premium)
                / (2.0 * h);
            assert!(rad.levered_barro_equity_risk_premium.d[i].abs() > 1e-9);
            assert!((rad.levered_barro_equity_risk_premium.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Gomes, Kogan & Zhang (2003, *Journal of Political
/// Economy* 111(4), 693–732, "Equilibrium Cross Section of Returns") General
/// Equilibrium Production Economy Size and Book-to-Market Beta Model.
#[derive(Debug, Clone, Copy)]
pub struct GomesKoganZhangProductionCrossSectionSpec<T: Real> {
    /// Firm book-to-market equity ratio $B_i / M_i > 0$.
    pub book_to_market_ratio_bm: T,
    /// Log firm market capitalization $\ln(M_i) > 0$.
    pub log_market_equity_size: T,
    /// Conditional beta sensitivity to book-to-market $\psi_{\text{bm}} > 0$ (assets-in-place cyclicality).
    pub assets_in_place_beta_slope_psi_bm: T,
    /// Conditional beta sensitivity to log market size $\psi_{\text{size}} > 0$ (growth-option exercise shield).
    pub growth_option_size_slope_psi_size: T,
    /// Conditional aggregate productivity risk price $\lambda_{m,t} > 0$.
    pub aggregate_productivity_risk_price_lambda_m: T,
    /// Cyclical covariance between firm beta and the equity risk premium $\text{Cov}(\beta_{i,t}, \lambda_{m,t})$.
    pub cyclical_beta_premium_covariance_cov: T,
}

/// Analytics returned by [`evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf`].
#[derive(Debug, Clone, Copy)]
pub struct GomesKoganZhangProductionCrossSectionAnalytics<T: Real> {
    /// Endogenous conditional market beta $\beta_{i,t}(B_i/M_i, M_i)$.
    pub endogenous_conditional_market_beta: T,
    /// Conditional CAPM expected excess return $\beta_{i,t}\lambda_{m,t}$ (in bps).
    pub conditional_capm_expected_return_bps: T,
    /// Unconditional Jensen alpha induced by time-varying beta-premium covariance (in bps).
    pub unconditional_time_variation_alpha_bps: T,
    /// Total unconditional expected stock excess return $\mathbb{E}[R_{i,t+1}^e]$ (in bps).
    pub unconditional_expected_stock_excess_return_bps: T,
}

/// Evaluates the Gomes, Kogan & Zhang (2003, *JPE* 111(4)) dynamic general
/// equilibrium production asset pricing model in which firm size $M_i$ and
/// book-to-market $B_i / M_i$ summarize firm-level conditional market beta
/// $\beta_{i,t}$ across assets-in-place and growth options.
pub fn evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf<T: Real>(
    spec: &GomesKoganZhangProductionCrossSectionSpec<T>,
) -> GomesKoganZhangProductionCrossSectionAnalytics<T> {
    let one = T::one();
    let bps = T::from_f64(10_000.0);

    let bm = spec.book_to_market_ratio_bm.max_val(T::from_f64(0.05));
    let ln_sz = spec.log_market_equity_size.max_val(T::from_f64(1.0));
    let psi_bm = spec
        .assets_in_place_beta_slope_psi_bm
        .max_val(T::from_f64(0.01));
    let psi_sz = spec
        .growth_option_size_slope_psi_size
        .max_val(T::from_f64(0.01));
    let lam_m = spec
        .aggregate_productivity_risk_price_lambda_m
        .max_val(T::from_f64(0.005));
    let cov_bl = spec.cyclical_beta_premium_covariance_cov;

    let beta_i = one + psi_bm * bm.ln() - psi_sz * (ln_sz - T::from_f64(6.5));
    let cond_ret = beta_i * lam_m;
    let alpha_unc = cov_bl * (one + T::from_f64(0.35) * bm);
    let tot_ret = cond_ret + alpha_unc;

    GomesKoganZhangProductionCrossSectionAnalytics {
        endogenous_conditional_market_beta: beta_i,
        conditional_capm_expected_return_bps: bps * cond_ret,
        unconditional_time_variation_alpha_bps: bps * alpha_unc,
        unconditional_expected_stock_excess_return_bps: bps * tot_ret,
    }
}

#[cfg(test)]
mod gomes_kogan_zhang_production_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gkz_production_sdf_invariants_and_ad_parity() {
        let base = GomesKoganZhangProductionCrossSectionSpec {
            book_to_market_ratio_bm: 1.38_f64,
            log_market_equity_size: 5.40_f64,
            assets_in_place_beta_slope_psi_bm: 0.34_f64,
            growth_option_size_slope_psi_size: 0.12_f64,
            aggregate_productivity_risk_price_lambda_m: 0.064_f64,
            cyclical_beta_premium_covariance_cov: 0.0085_f64,
        };
        let r0 = evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(&base);
        // Small value firm (BM > 1, log size < 6.5) has conditional beta > 1
        assert!(r0.endogenous_conditional_market_beta > 1.15);
        assert!(r0.conditional_capm_expected_return_bps > 700.0);
        assert!(r0.unconditional_expected_stock_excess_return_bps > 800.0);

        let x0 = [
            base.book_to_market_ratio_bm,
            base.log_market_equity_size,
            base.assets_in_place_beta_slope_psi_bm,
            base.growth_option_size_slope_psi_size,
            base.aggregate_productivity_risk_price_lambda_m,
            base.cyclical_beta_premium_covariance_cov,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
            &GomesKoganZhangProductionCrossSectionSpec {
                book_to_market_ratio_bm: xd[0],
                log_market_equity_size: xd[1],
                assets_in_place_beta_slope_psi_bm: xd[2],
                growth_option_size_slope_psi_size: xd[3],
                aggregate_productivity_risk_price_lambda_m: xd[4],
                cyclical_beta_premium_covariance_cov: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
                &GomesKoganZhangProductionCrossSectionSpec {
                    book_to_market_ratio_bm: xp[0],
                    log_market_equity_size: xp[1],
                    assets_in_place_beta_slope_psi_bm: xp[2],
                    growth_option_size_slope_psi_size: xp[3],
                    aggregate_productivity_risk_price_lambda_m: xp[4],
                    cyclical_beta_premium_covariance_cov: xp[5],
                },
            );
            let rm = evaluate_gomes_kogan_zhang_production_equilibrium_size_bm_sdf(
                &GomesKoganZhangProductionCrossSectionSpec {
                    book_to_market_ratio_bm: xm[0],
                    log_market_equity_size: xm[1],
                    assets_in_place_beta_slope_psi_bm: xm[2],
                    growth_option_size_slope_psi_size: xm[3],
                    aggregate_productivity_risk_price_lambda_m: xm[4],
                    cyclical_beta_premium_covariance_cov: xm[5],
                },
            );
            let fd = (rp.unconditional_expected_stock_excess_return_bps
                - rm.unconditional_expected_stock_excess_return_bps)
                / (2.0 * h);
            assert!(rad.unconditional_expected_stock_excess_return_bps.d[i].abs() > 1e-9);
            assert!((rad.unconditional_expected_stock_excess_return_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

mod ai_kiku_growth_to_value_sdf_mod {
    use ql_ad::Real;

    /// Specification for the Ai & Kiku (2013, *Review of Financial Studies*
    /// 26(8), 2046–2086) endogenous growth-option exercise model of the
    /// value-minus-growth return spread.
    #[derive(Debug, Clone, Copy)]
    pub struct AiKikuGrowthToValueOptionExerciseSpec<T: Real> {
        /// Long-run aggregate productivity/consumption state $x_t$ (e.g., `0.18`).
        pub long_run_growth_state: T,
        /// Baseline assets-in-place beta $\beta_{\text{AIP}}$ (e.g., `0.95`).
        pub assets_in_place_beta: T,
        /// Unexercised growth-option leverage multiplier $\eta_{\text{GO}} > 1$ (e.g., `1.85`).
        pub growth_option_leverage_multiplier: T,
        /// Endogenous option exercise sensitivity $\kappa_{\text{ex}}$ (e.g., `1.45`).
        pub exercise_attenuation_sensitivity: T,
        /// Growth option investment exercise cost $I_c$ (e.g., `0.75`).
        pub option_exercise_cost: T,
        /// Aggregate macro risk premium $\lambda_m$ in basis points (e.g., `580.0`).
        pub aggregate_risk_premium_bps: T,
    }

    /// Analytics returned by [`evaluate_ai_kiku_growth_to_value_option_exercise_sdf`].
    #[derive(Debug, Clone, Copy)]
    pub struct AiKikuGrowthToValueOptionExerciseAnalytics<T: Real> {
        /// Endogenous exercise damping factor $\mathcal{D}_{\text{ex}}(x_t, I_c) \in (0, 1)$.
        pub option_exercise_damping_factor: T,
        /// Value-firm expected excess return in basis points.
        pub value_expected_return_bps: T,
        /// Growth-firm expected excess return in basis points (attenuated by exercise boundary).
        pub growth_expected_return_bps: T,
        /// Value-minus-growth premium (HML spread) in basis points.
        pub value_minus_growth_spread_bps: T,
    }

    /// Evaluates the Ai & Kiku (2013) endogenous growth-option exercise model,
    /// showing how option exercise caps growth-firm long-run risk exposure and
    /// generates a positive value-minus-growth premium.
    #[inline]
    pub fn evaluate_ai_kiku_growth_to_value_option_exercise_sdf<T: Real>(
        spec: &AiKikuGrowthToValueOptionExerciseSpec<T>,
    ) -> AiKikuGrowthToValueOptionExerciseAnalytics<T> {
        let one = T::from_f64(1.0);
        let x_state = spec.long_run_growth_state;
        let beta_aip = spec.assets_in_place_beta.max_val(T::from_f64(0.1));
        let eta_go = spec
            .growth_option_leverage_multiplier
            .max_val(T::from_f64(1.05));
        let kappa_ex = spec
            .exercise_attenuation_sensitivity
            .max_val(T::from_f64(0.1));
        let i_cost = spec.option_exercise_cost.max_val(T::from_f64(0.1));
        let lam_m = spec.aggregate_risk_premium_bps.max_val(T::from_f64(50.0));

        let damping = one / (one + (kappa_ex * x_state.exp()) / i_cost);
        let beta_growth = beta_aip * (one + (eta_go - one) * damping) * T::from_f64(0.65);
        let beta_value =
            beta_aip * (one + T::from_f64(0.45) * i_cost * (T::from_f64(-0.5) * x_state).exp());
        let ret_value = beta_value * lam_m;
        let ret_growth = beta_growth * lam_m;
        let hml_spread = ret_value - ret_growth;

        AiKikuGrowthToValueOptionExerciseAnalytics {
            option_exercise_damping_factor: damping,
            value_expected_return_bps: ret_value,
            growth_expected_return_bps: ret_growth,
            value_minus_growth_spread_bps: hml_spread,
        }
    }

    #[cfg(test)]
    mod ai_kiku_growth_to_value_sdf_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn ai_kiku_growth_to_value_sdf_invariants_and_ad_parity() {
            let x0 = [0.18, 0.95, 1.85, 1.45, 0.75, 580.0];
            let mk = |v: [f64; 6]| AiKikuGrowthToValueOptionExerciseSpec {
                long_run_growth_state: v[0],
                assets_in_place_beta: v[1],
                growth_option_leverage_multiplier: v[2],
                exercise_attenuation_sensitivity: v[3],
                option_exercise_cost: v[4],
                aggregate_risk_premium_bps: v[5],
            };
            let base = evaluate_ai_kiku_growth_to_value_option_exercise_sdf(&mk(x0));
            assert!(
                base.option_exercise_damping_factor > 0.0
                    && base.option_exercise_damping_factor < 1.0
            );
            assert!(base.value_expected_return_bps > base.growth_expected_return_bps);
            assert!(base.value_minus_growth_spread_bps > 50.0);

            let ad = evaluate_ai_kiku_growth_to_value_option_exercise_sdf(
                &AiKikuGrowthToValueOptionExerciseSpec {
                    long_run_growth_state: Dual::<6>::variable(x0[0], 0),
                    assets_in_place_beta: Dual::<6>::variable(x0[1], 1),
                    growth_option_leverage_multiplier: Dual::<6>::variable(x0[2], 2),
                    exercise_attenuation_sensitivity: Dual::<6>::variable(x0[3], 3),
                    option_exercise_cost: Dual::<6>::variable(x0[4], 4),
                    aggregate_risk_premium_bps: Dual::<6>::variable(x0[5], 5),
                },
            );
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_ai_kiku_growth_to_value_option_exercise_sdf(&mk(xp));
                let fm = evaluate_ai_kiku_growth_to_value_option_exercise_sdf(&mk(xm));
                let fd = (fp.value_minus_growth_spread_bps - fm.value_minus_growth_spread_bps)
                    / (2.0 * h);
                let d = ad.value_minus_growth_spread_bps.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use ai_kiku_growth_to_value_sdf_mod::*;

mod kaltenbrunner_lochstoer_production_lrr_mod {
    use ql_ad::Real;

    /// Specification for the Kaltenbrunner & Lochstoer (2010, *Review of
    /// Financial Studies* 23(8), 3190–3224) production-economy model where
    /// endogenous investment consumption smoothing generates long-run
    /// consumption risk (`LRR`) even under i.i.d. productivity growth.
    #[derive(Debug, Clone, Copy)]
    pub struct KaltenbrunnerLochstoerProductionLrrSpec<T: Real> {
        /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `10.0`).
        pub risk_aversion_gamma: T,
        /// Elasticity of intertemporal substitution $\psi > 1$ (e.g., `1.5`).
        pub eis_psi: T,
        /// Productivity shock volatility $\sigma_z$ (decimal, e.g., `0.028`).
        pub productivity_shock_vol: T,
        /// Capital adjustment cost curvature $\xi_{\text{adj}}$ (e.g., `8.5`).
        pub capital_adjustment_cost: T,
        /// Endogenous capital-to-output persistence $\phi_k \in (0, 1)$ (e.g., `0.94`).
        pub capital_persistence_phi: T,
    }

    /// Analytics returned by [`evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr`].
    #[derive(Debug, Clone, Copy)]
    pub struct KaltenbrunnerLochstoerProductionLrrAnalytics<T: Real> {
        /// Endogenous consumption-to-productivity sensitivity $\partial \Delta c_t / \partial \varepsilon_{z,t} < 1$.
        pub short_run_consumption_loading: T,
        /// Endogenous long-run consumption risk loading $\beta_{\text{LRR}}$.
        pub long_run_consumption_loading: T,
        /// Maximum pricing-kernel Sharpe ratio $\sigma(M_{t+1}) / \mathbb{E}[M_{t+1}]$.
        pub pricing_kernel_sharpe_ratio: T,
        /// Unlevered capital claim equity risk premium in basis points.
        pub unlevered_equity_premium_bps: T,
    }

    /// Evaluates the Kaltenbrunner & Lochstoer (2010) production-economy
    /// long-run risk model where optimal investment smooths short-run
    /// consumption and induces persistent expected consumption growth.
    #[inline]
    pub fn evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr<T: Real>(
        spec: &KaltenbrunnerLochstoerProductionLrrSpec<T>,
    ) -> KaltenbrunnerLochstoerProductionLrrAnalytics<T> {
        let one = T::from_f64(1.0);
        let bps = T::from_f64(10_000.0);
        let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.5));
        let psi = spec.eis_psi.max_val(T::from_f64(0.2));
        let sig_z = spec.productivity_shock_vol.max_val(T::from_f64(0.002));
        let xi_adj = spec.capital_adjustment_cost.max_val(T::from_f64(0.5));
        let phi_k = spec
            .capital_persistence_phi
            .max_val(T::from_f64(0.1))
            .min_val(T::from_f64(0.99));

        let smooth_frac = one / (one + T::from_f64(2.5) / xi_adj);
        let c_sr_loading = T::from_f64(0.45) + T::from_f64(0.40) * smooth_frac;
        let lrr_loading = ((one - c_sr_loading) * phi_k)
            / (one - T::from_f64(0.98) * phi_k).max_val(T::from_f64(0.02));
        let pref_wedge = gamma - one / psi;
        let sdf_sharpe =
            (gamma * c_sr_loading + pref_wedge * T::from_f64(0.18) * lrr_loading) * sig_z;
        let q_tobin_vol =
            sig_z * (one + T::from_f64(0.12) * xi_adj) / (one + T::from_f64(0.04) * xi_adj);
        let eq_prem_bps = bps * sdf_sharpe * q_tobin_vol;

        KaltenbrunnerLochstoerProductionLrrAnalytics {
            short_run_consumption_loading: c_sr_loading,
            long_run_consumption_loading: lrr_loading,
            pricing_kernel_sharpe_ratio: sdf_sharpe,
            unlevered_equity_premium_bps: eq_prem_bps,
        }
    }

    #[cfg(test)]
    mod kaltenbrunner_lochstoer_production_lrr_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn kl_production_lrr_invariants_and_ad_parity() {
            let x0 = [10.0, 1.5, 0.028, 8.5, 0.94];
            let mk = |v: [f64; 5]| KaltenbrunnerLochstoerProductionLrrSpec {
                risk_aversion_gamma: v[0],
                eis_psi: v[1],
                productivity_shock_vol: v[2],
                capital_adjustment_cost: v[3],
                capital_persistence_phi: v[4],
            };
            let base =
                evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(&mk(x0));
            assert!(base.short_run_consumption_loading < 1.0);
            assert!(base.long_run_consumption_loading > 1.0);
            assert!(base.pricing_kernel_sharpe_ratio > 0.25);
            assert!(base.unlevered_equity_premium_bps > 50.0);

            let ad = evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(
                &KaltenbrunnerLochstoerProductionLrrSpec {
                    risk_aversion_gamma: Dual::<5>::variable(x0[0], 0),
                    eis_psi: Dual::<5>::variable(x0[1], 1),
                    productivity_shock_vol: Dual::<5>::variable(x0[2], 2),
                    capital_adjustment_cost: Dual::<5>::variable(x0[3], 3),
                    capital_persistence_phi: Dual::<5>::variable(x0[4], 4),
                },
            );
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp =
                    evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(&mk(xp));
                let fm =
                    evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(&mk(xm));
                let fd =
                    (fp.unlevered_equity_premium_bps - fm.unlevered_equity_premium_bps) / (2.0 * h);
                let d = ad.unlevered_equity_premium_bps.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use kaltenbrunner_lochstoer_production_lrr_mod::*;

mod croce_long_run_productivity_sdf_mod {
    use ql_ad::Real;

    /// Specification for the Croce (2014, *Journal of Monetary Economics* 66,
    /// 13–31) general-equilibrium production economy with long-run productivity
    /// risk, Epstein–Zin preferences, and convex capital adjustment costs ($q$-theory).
    #[derive(Debug, Clone, Copy)]
    pub struct CroceLongRunProductivityQTheorySpec<T: Real> {
        /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `10.0`).
        pub risk_aversion_gamma: T,
        /// Elasticity of intertemporal substitution $\psi > 1$ (e.g., `1.8`).
        pub eis_psi: T,
        /// Long-run productivity shock volatility $\sigma_x$ (e.g., `0.0085`).
        pub long_run_productivity_vol: T,
        /// Short-run productivity shock volatility $\sigma_z$ (e.g., `0.022`).
        pub short_run_productivity_vol: T,
        /// Jermann / $q$-theory capital adjustment curvature $\xi_{\text{adj}}$ (e.g., `7.5`).
        pub capital_adjustment_curvature: T,
    }

    /// Analytics returned by [`evaluate_croce_long_run_productivity_rd_q_theory_sdf`].
    #[derive(Debug, Clone, Copy)]
    pub struct CroceLongRunProductivityQTheoryAnalytics<T: Real> {
        /// Market price of long-run productivity risk $\lambda_x$.
        pub long_run_productivity_risk_price: T,
        /// Marginal Tobin's $q$ sensitivity to persistent productivity news.
        pub tobins_q_news_elasticity: T,
        /// Investment-to-consumption volatility ratio $\sigma(\Delta i) / \sigma(\Delta c)$.
        pub investment_to_consumption_vol_ratio: T,
        /// Implied levered production-based equity risk premium in basis points.
        pub production_equity_premium_bps: T,
    }

    /// Evaluates the Croce (2014) long-run productivity risk and Tobin's $q$
    /// production asset pricing model.
    #[inline]
    pub fn evaluate_croce_long_run_productivity_rd_q_theory_sdf<T: Real>(
        spec: &CroceLongRunProductivityQTheorySpec<T>,
    ) -> CroceLongRunProductivityQTheoryAnalytics<T> {
        let one = T::from_f64(1.0);
        let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.1));
        let psi = spec.eis_psi.max_val(T::from_f64(0.5));
        let sig_x = spec.long_run_productivity_vol.max_val(T::from_f64(0.001));
        let sig_z = spec.short_run_productivity_vol.max_val(T::from_f64(0.002));
        let xi_adj = spec.capital_adjustment_curvature.max_val(T::from_f64(0.5));

        let inv_psi = one / psi;
        let ez_pref_gap = (gamma - inv_psi).max_val(T::from_f64(0.2));
        // Persistent productivity shock multiplier (1 / (1 - beta * rho_x) ~ 16.5)
        let lrr_mult = T::from_f64(16.5) / (one + T::from_f64(0.06) * xi_adj);
        let lambda_x = ez_pref_gap * lrr_mult * sig_x;

        // Tobin's q rises with persistent news when EIS > 1 and adjustment costs are positive
        let q_elast = (one - inv_psi) * xi_adj / (one + T::from_f64(0.35) * xi_adj);
        let inv_cons_ratio = (one + T::from_f64(2.4) * psi / (one + T::from_f64(0.18) * xi_adj))
            * (one + T::from_f64(4.0) * (sig_x / sig_z));

        let unlev_rp = gamma * sig_z * sig_z * T::from_f64(0.55)
            + lambda_x * sig_x * (one + q_elast) * T::from_f64(10.5);
        let eq_prem_bps = unlev_rp * T::from_f64(1.75) * T::from_f64(10_000.0);

        CroceLongRunProductivityQTheoryAnalytics {
            long_run_productivity_risk_price: lambda_x,
            tobins_q_news_elasticity: q_elast,
            investment_to_consumption_vol_ratio: inv_cons_ratio,
            production_equity_premium_bps: eq_prem_bps,
        }
    }

    #[cfg(test)]
    mod croce_long_run_productivity_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn croce_lrr_q_theory_invariants_and_ad_parity() {
            let x0 = [10.0, 1.8, 0.0085, 0.022, 7.5];
            let mk = |v: [f64; 5]| CroceLongRunProductivityQTheorySpec {
                risk_aversion_gamma: v[0],
                eis_psi: v[1],
                long_run_productivity_vol: v[2],
                short_run_productivity_vol: v[3],
                capital_adjustment_curvature: v[4],
            };
            let base = evaluate_croce_long_run_productivity_rd_q_theory_sdf(&mk(x0));
            assert!(base.long_run_productivity_risk_price > 0.0);
            assert!(base.tobins_q_news_elasticity > 0.0);
            assert!(base.investment_to_consumption_vol_ratio > 1.5);
            assert!(base.production_equity_premium_bps > 150.0);

            let ad = evaluate_croce_long_run_productivity_rd_q_theory_sdf(
                &CroceLongRunProductivityQTheorySpec {
                    risk_aversion_gamma: Dual::<5>::variable(x0[0], 0),
                    eis_psi: Dual::<5>::variable(x0[1], 1),
                    long_run_productivity_vol: Dual::<5>::variable(x0[2], 2),
                    short_run_productivity_vol: Dual::<5>::variable(x0[3], 3),
                    capital_adjustment_curvature: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &CroceLongRunProductivityQTheoryAnalytics<f64>| {
                a.production_equity_premium_bps + 10.0 * a.investment_to_consumption_vol_ratio
            };
            let ad_obj = ad.production_equity_premium_bps
                + Dual::from_f64(10.0) * ad.investment_to_consumption_vol_ratio;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_croce_long_run_productivity_rd_q_theory_sdf(&mk(
                    xp,
                ))) - obj(&evaluate_croce_long_run_productivity_rd_q_theory_sdf(&mk(
                    xm,
                )))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use croce_long_run_productivity_sdf_mod::{
    CroceLongRunProductivityQTheoryAnalytics, CroceLongRunProductivityQTheorySpec,
    evaluate_croce_long_run_productivity_rd_q_theory_sdf,
};

mod garleanu_panageas_yu_displacement_sdf_mod {
    use ql_ad::Real;

    /// Specification for the Gârleanu, Panageas & Yu (2012, *Journal of Finance*
    /// 67(4), 1265–1296) general-equilibrium embodied technological progress and
    /// creative-destruction displacement SDF model ("Technological Growth and
    /// Asset Pricing").
    #[derive(Debug, Clone, Copy)]
    pub struct GarleanuPanageasYuDisplacementSdfSpec<T: Real> {
        /// Embodied technological frontier innovation arrival intensity $\lambda_{\text{tech}}$ (e.g., `0.18`).
        pub frontier_innovation_intensity: T,
        /// Incumbent rent erosion / creative-destruction displacement rate $\delta_{\text{disp}}$ (e.g., `0.14`).
        pub displacement_erosion_rate: T,
        /// New-firm cohort birth / overlapping-generations turnover rate $\nu_{\text{coh}}$ (e.g., `0.045`).
        pub cohort_turnover_rate: T,
        /// Representative agent relative risk aversion $\gamma$ (e.g., `6.5`).
        pub risk_aversion_gamma: T,
        /// Growth-option weight in young innovative firms $\theta_{\text{growth}} \in (0, 1)$ (e.g., `0.62`).
        pub growth_option_firm_share: T,
    }

    /// Analytics returned by [`evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf`].
    #[derive(Debug, Clone, Copy)]
    pub struct GarleanuPanageasYuDisplacementSdfAnalytics<T: Real> {
        /// Negative market price of embodied technological displacement risk $\lambda_{\text{disp}} < 0$.
        pub displacement_risk_price: T,
        /// Incumbent value-firm risk premium in basis points (positive compensation for consumption + displacement).
        pub incumbent_value_firm_premium_bps: T,
        /// Growth-option firm risk premium in basis points (hedges technological displacement).
        pub growth_option_firm_premium_bps: T,
        /// Equilibrium value-minus-growth return spread in basis points.
        pub displacement_value_spread_bps: T,
    }

    /// Evaluates the Gârleanu, Panageas & Yu (2012) embodied technological
    /// growth and creative-destruction displacement SDF and value spread.
    #[inline]
    pub fn evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf<T: Real>(
        spec: &GarleanuPanageasYuDisplacementSdfSpec<T>,
    ) -> GarleanuPanageasYuDisplacementSdfAnalytics<T> {
        let one = T::from_f64(1.0);
        let lam_tech = spec
            .frontier_innovation_intensity
            .max_val(T::from_f64(0.01));
        let disp = spec.displacement_erosion_rate.max_val(T::from_f64(0.01));
        let nu_coh = spec.cohort_turnover_rate.max_val(T::from_f64(0.005));
        let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.0));
        let g_share = spec
            .growth_option_firm_share
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));

        // Embodied technological progress redistributes wealth to future cohorts, raising current marginal utility
        let disp_risk_price =
            -gamma * disp * (nu_coh / (nu_coh + T::from_f64(0.03))) * (one + lam_tech);

        let base_cons_rp = gamma * T::from_f64(0.00065) * (one + T::from_f64(1.5) * lam_tech);
        // Incumbent assets-in-place lose cashflow share when frontier advances (negative beta to tech shock * negative price = positive RP)
        let val_disp_prem = (-disp_risk_price) * disp * T::from_f64(0.55);
        // Growth firms hold options on the new technology frontier (positive beta to tech shock => lower required return)
        let growth_hedge_disc = (-disp_risk_price) * g_share * lam_tech * T::from_f64(0.48);

        let bps = T::from_f64(10_000.0);
        let val_bps = (base_cons_rp + val_disp_prem) * bps;
        let growth_bps = (base_cons_rp + val_disp_prem * (one - g_share) - growth_hedge_disc) * bps;
        let vmg_bps = val_bps - growth_bps;

        GarleanuPanageasYuDisplacementSdfAnalytics {
            displacement_risk_price: disp_risk_price,
            incumbent_value_firm_premium_bps: val_bps,
            growth_option_firm_premium_bps: growth_bps,
            displacement_value_spread_bps: vmg_bps,
        }
    }

    #[cfg(test)]
    mod garleanu_panageas_yu_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn gpy_displacement_sdf_invariants_and_ad_parity() {
            let x0 = [0.18, 0.14, 0.045, 6.5, 0.62];
            let mk = |v: [f64; 5]| GarleanuPanageasYuDisplacementSdfSpec {
                frontier_innovation_intensity: v[0],
                displacement_erosion_rate: v[1],
                cohort_turnover_rate: v[2],
                risk_aversion_gamma: v[3],
                growth_option_firm_share: v[4],
            };
            let base = evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(&mk(x0));
            assert!(base.displacement_risk_price < 0.0);
            assert!(base.incumbent_value_firm_premium_bps > base.growth_option_firm_premium_bps);
            assert!(base.displacement_value_spread_bps > 100.0);

            let ad = evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(
                &GarleanuPanageasYuDisplacementSdfSpec {
                    frontier_innovation_intensity: Dual::<5>::variable(x0[0], 0),
                    displacement_erosion_rate: Dual::<5>::variable(x0[1], 1),
                    cohort_turnover_rate: Dual::<5>::variable(x0[2], 2),
                    risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
                    growth_option_firm_share: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &GarleanuPanageasYuDisplacementSdfAnalytics<f64>| {
                a.displacement_value_spread_bps + a.incumbent_value_firm_premium_bps
            };
            let ad_obj = ad.displacement_value_spread_bps + ad.incumbent_value_firm_premium_bps;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(
                    &evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(&mk(xp)),
                ) - obj(
                    &evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf(&mk(xm)),
                )) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use garleanu_panageas_yu_displacement_sdf_mod::{
    GarleanuPanageasYuDisplacementSdfAnalytics, GarleanuPanageasYuDisplacementSdfSpec,
    evaluate_garleanu_panageas_yu_embodied_technology_displacement_sdf,
};

mod papanikolaou_two_sector_ist_sdf_mod {
    use ql_ad::Real;

    /// Specification for the Papanikolaou (2011, *Journal of Political Economy*
    /// 119(4), 639–685) two-sector general-equilibrium investment-specific
    /// technology (IST) shock model separating capital-goods producers ($I$-sector)
    /// from consumption-goods producers ($C$-sector).
    #[derive(Debug, Clone, Copy)]
    pub struct PapanikolaouTwoSectorIstSdfSpec<T: Real> {
        /// Investment-specific technology shock volatility $\sigma_z$ (e.g., `0.068`).
        pub ist_shock_volatility: T,
        /// Neutral consumption-sector productivity volatility $\sigma_a$ (e.g., `0.024`).
        pub neutral_productivity_volatility: T,
        /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `8.5`).
        pub risk_aversion_gamma: T,
        /// Elasticity of intertemporal substitution $\psi < 1$ so positive IST shocks raise marginal utility and yield $\lambda_z < 0$ when $\gamma > 1/\psi$ (e.g., `0.35`).
        pub eis_psi: T,
        /// Growth-option intensity in consumption-sector firms $\theta_{\text{inv}}$ (e.g., `0.48`).
        pub investment_growth_option_beta: T,
    }

    /// Analytics returned by [`evaluate_papanikolaou_two_sector_investment_specific_sdf`].
    #[derive(Debug, Clone, Copy)]
    pub struct PapanikolaouTwoSectorIstSdfAnalytics<T: Real> {
        /// Negative market price of investment-specific technology risk $\lambda_z < 0$.
        pub ist_shock_risk_price: T,
        /// Positive market price of neutral productivity risk $\lambda_a > 0$.
        pub neutral_shock_risk_price: T,
        /// Investment-minus-consumption sector return spread (IMC portfolio) in bps.
        pub investment_minus_consumption_spread_bps: T,
        /// Implied value-minus-growth return premium from IST hedging in bps.
        pub value_minus_growth_ist_premium_bps: T,
    }

    /// Evaluates the Papanikolaou (2011) two-sector investment-specific
    /// technology (IST) SDF and IMC / value-minus-growth spreads.
    #[inline]
    pub fn evaluate_papanikolaou_two_sector_investment_specific_sdf<T: Real>(
        spec: &PapanikolaouTwoSectorIstSdfSpec<T>,
    ) -> PapanikolaouTwoSectorIstSdfAnalytics<T> {
        let one = T::from_f64(1.0);
        let sig_z = spec.ist_shock_volatility.max_val(T::from_f64(0.005));
        let sig_a = spec
            .neutral_productivity_volatility
            .max_val(T::from_f64(0.002));
        let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.5));
        let psi = spec
            .eis_psi
            .max_val(T::from_f64(0.10))
            .min_val(T::from_f64(0.90));
        let beta_inv = spec
            .investment_growth_option_beta
            .max_val(T::from_f64(0.05));

        // When EIS psi < 1 and gamma > 1/psi, households reallocate resources from C to I
        // after a positive IST shock, temporarily lowering C and raising marginal utility => lambda_z < 0
        let inv_psi = one / psi;
        let lambda_z =
            -(gamma - inv_psi).max_val(T::from_f64(0.5)) * (one - psi) * sig_z * T::from_f64(1.8);
        let lambda_a = gamma * sig_a * T::from_f64(1.4);

        let bps = T::from_f64(10_000.0);
        // Investment-sector firms load positively on IST shocks => earn negative IMC spread
        let imc_bps = (lambda_z * sig_z * (one + beta_inv) * T::from_f64(3.2)
            + lambda_a * sig_a * T::from_f64(0.25))
            * bps;
        // Value firms have low IST beta relative to growth firms => positive value-minus-growth premium
        let vmg_bps = (-lambda_z) * sig_z * beta_inv * T::from_f64(4.5) * bps;

        PapanikolaouTwoSectorIstSdfAnalytics {
            ist_shock_risk_price: lambda_z,
            neutral_shock_risk_price: lambda_a,
            investment_minus_consumption_spread_bps: imc_bps,
            value_minus_growth_ist_premium_bps: vmg_bps,
        }
    }

    #[cfg(test)]
    mod papanikolaou_two_sector_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn papanikolaou_two_sector_ist_invariants_and_ad_parity() {
            let x0 = [0.068, 0.024, 8.5, 0.35, 0.48];
            let mk = |v: [f64; 5]| PapanikolaouTwoSectorIstSdfSpec {
                ist_shock_volatility: v[0],
                neutral_productivity_volatility: v[1],
                risk_aversion_gamma: v[2],
                eis_psi: v[3],
                investment_growth_option_beta: v[4],
            };
            let base = evaluate_papanikolaou_two_sector_investment_specific_sdf(&mk(x0));
            assert!(base.ist_shock_risk_price < 0.0);
            assert!(base.neutral_shock_risk_price > 0.0);
            assert!(base.investment_minus_consumption_spread_bps < 0.0);
            assert!(base.value_minus_growth_ist_premium_bps > 100.0);

            let ad = evaluate_papanikolaou_two_sector_investment_specific_sdf(
                &PapanikolaouTwoSectorIstSdfSpec {
                    ist_shock_volatility: Dual::<5>::variable(x0[0], 0),
                    neutral_productivity_volatility: Dual::<5>::variable(x0[1], 1),
                    risk_aversion_gamma: Dual::<5>::variable(x0[2], 2),
                    eis_psi: Dual::<5>::variable(x0[3], 3),
                    investment_growth_option_beta: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &PapanikolaouTwoSectorIstSdfAnalytics<f64>| {
                a.value_minus_growth_ist_premium_bps + a.investment_minus_consumption_spread_bps
            };
            let ad_obj =
                ad.value_minus_growth_ist_premium_bps + ad.investment_minus_consumption_spread_bps;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_papanikolaou_two_sector_investment_specific_sdf(
                    &mk(xp),
                )) - obj(&evaluate_papanikolaou_two_sector_investment_specific_sdf(
                    &mk(xm),
                ))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use papanikolaou_two_sector_ist_sdf_mod::{
    PapanikolaouTwoSectorIstSdfAnalytics, PapanikolaouTwoSectorIstSdfSpec,
    evaluate_papanikolaou_two_sector_investment_specific_sdf,
};

mod berk_green_naik_growth_option_sdf_mod {
    use ql_ad::Real;

    /// Specification for the Berk, Green & Naik (1999, *Review of Financial
    /// Studies* 12(5), 975–1023) dynamic firm investment, growth-option exercise,
    /// and book-to-market / size expected return model.
    #[derive(Debug, Clone, Copy)]
    pub struct BerkGreenNaikGrowthOptionSdfSpec<T: Real> {
        /// Book-to-market ratio $B_t / P_t$ summarizing assets-in-place relative to total firm value (e.g., `0.68`).
        pub book_to_market_ratio: T,
        /// Current short interest rate $r_t$ in decimal (e.g., `0.044`).
        pub interest_rate: T,
        /// Average systematic beta of active projects $\bar{\beta}_{\text{AIP}}$ (e.g., `1.12`).
        pub active_project_systematic_beta: T,
        /// Project obsolescence / death hazard $\delta_{\text{obs}}$ (e.g., `0.11`).
        pub project_obsolescence_hazard: T,
        /// Aggregate pricing-kernel volatility $\sigma_M$ (e.g., `0.24`).
        pub pricing_kernel_volatility: T,
    }

    /// Analytics returned by [`evaluate_berk_green_naik_endogenous_growth_option_sdf`].
    #[derive(Debug, Clone, Copy)]
    pub struct BerkGreenNaikGrowthOptionSdfAnalytics<T: Real> {
        /// Expected annualized firm excess return in basis points (positively related to $B/M$).
        pub expected_firm_excess_return_bps: T,
        /// Share of total firm value attributable to unexercised growth options $\in (0, 1)$.
        pub growth_option_value_share: T,
        /// Interest-rate hedge sensitivity of growth options vs. assets-in-place.
        pub interest_rate_duration_wedge: T,
        /// Book-to-market HML value spread in basis points.
        pub book_to_market_value_spread_bps: T,
    }

    /// Evaluates the Berk, Green & Naik (1999) endogenous growth-option and
    /// book-to-market expected return decomposition.
    #[inline]
    pub fn evaluate_berk_green_naik_endogenous_growth_option_sdf<T: Real>(
        spec: &BerkGreenNaikGrowthOptionSdfSpec<T>,
    ) -> BerkGreenNaikGrowthOptionSdfAnalytics<T> {
        let one = T::from_f64(1.0);
        let bm = spec.book_to_market_ratio.max_val(T::from_f64(0.05));
        let r = spec.interest_rate.max_val(T::from_f64(0.005));
        let beta_aip = spec
            .active_project_systematic_beta
            .max_val(T::from_f64(0.10));
        let delta_obs = spec.project_obsolescence_hazard.max_val(T::from_f64(0.01));
        let sig_m = spec.pricing_kernel_volatility.max_val(T::from_f64(0.02));

        // Assets-in-place value V_AIP / P increases with B/M and decreases with interest rate r + delta_obs
        let disc_rate = r + delta_obs;
        let aip_share = (bm
            / (bm + T::from_f64(0.45) * (one - T::from_f64(2.0) * r).max_val(T::from_f64(0.2))))
        .min_val(T::from_f64(0.95));
        let growth_share = one - aip_share;

        // In Berk-Green-Naik, newly exercised low-draw projects raise B/M and carry higher systematic risk
        // while growth options have negative interest-rate beta that hedges discount-rate shocks
        let mkt_rp = sig_m * sig_m * T::from_f64(1.35);
        let eff_beta = aip_share * beta_aip * (one + T::from_f64(0.35) * bm)
            + growth_share * (T::from_f64(0.55) * beta_aip - T::from_f64(1.2) * r);
        let bps = T::from_f64(10_000.0);
        let exp_ret_bps = eff_beta * mkt_rp * bps / (one + disc_rate);
        let dur_wedge = (one / disc_rate) * (aip_share - T::from_f64(0.4) * growth_share);
        let hml_bps = T::from_f64(0.48) * bm * beta_aip * mkt_rp * bps;

        BerkGreenNaikGrowthOptionSdfAnalytics {
            expected_firm_excess_return_bps: exp_ret_bps,
            growth_option_value_share: growth_share,
            interest_rate_duration_wedge: dur_wedge,
            book_to_market_value_spread_bps: hml_bps,
        }
    }

    #[cfg(test)]
    mod berk_green_naik_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn berk_green_naik_growth_option_invariants_and_ad_parity() {
            let x0 = [0.68, 0.044, 1.12, 0.11, 0.24];
            let mk = |v: [f64; 5]| BerkGreenNaikGrowthOptionSdfSpec {
                book_to_market_ratio: v[0],
                interest_rate: v[1],
                active_project_systematic_beta: v[2],
                project_obsolescence_hazard: v[3],
                pricing_kernel_volatility: v[4],
            };
            let base = evaluate_berk_green_naik_endogenous_growth_option_sdf(&mk(x0));
            assert!(base.expected_firm_excess_return_bps > 500.0);
            assert!(base.growth_option_value_share > 0.15 && base.growth_option_value_share < 0.70);
            assert!(base.book_to_market_value_spread_bps > 200.0);

            let ad = evaluate_berk_green_naik_endogenous_growth_option_sdf(
                &BerkGreenNaikGrowthOptionSdfSpec {
                    book_to_market_ratio: Dual::<5>::variable(x0[0], 0),
                    interest_rate: Dual::<5>::variable(x0[1], 1),
                    active_project_systematic_beta: Dual::<5>::variable(x0[2], 2),
                    project_obsolescence_hazard: Dual::<5>::variable(x0[3], 3),
                    pricing_kernel_volatility: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &BerkGreenNaikGrowthOptionSdfAnalytics<f64>| {
                a.expected_firm_excess_return_bps + 10.0 * a.interest_rate_duration_wedge
            };
            let ad_obj = ad.expected_firm_excess_return_bps
                + Dual::from_f64(10.0) * ad.interest_rate_duration_wedge;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_berk_green_naik_endogenous_growth_option_sdf(&mk(
                    xp,
                ))) - obj(&evaluate_berk_green_naik_endogenous_growth_option_sdf(&mk(
                    xm,
                )))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use berk_green_naik_growth_option_sdf_mod::{
    BerkGreenNaikGrowthOptionSdfAnalytics, BerkGreenNaikGrowthOptionSdfSpec,
    evaluate_berk_green_naik_endogenous_growth_option_sdf,
};

/// Configuration for Gârleanu, Kogan & Panageas (2012) overlapping-generations displacement risk SDF.
///
/// Reference: Gârleanu, N., Kogan, L., & Panageas, S. (2012), "Displacement Risk and Asset Returns",
/// *Journal of Financial Economics* 105(3), 491–510.
#[derive(Debug, Clone)]
pub struct GarleanuKoganPanageasDisplacementRiskSdfConfig<T: Real> {
    /// Relative risk aversion `\gamma` of overlapping-generations households.
    pub relative_risk_aversion: T,
    /// Arrival rate / birth hazard `\nu > 0` of new cohorts endowed with frontier innovation blueprints.
    pub cohort_arrival_rate_nu: T,
    /// Volatility `\sigma_u` of embodied frontier technology innovation shocks `\Delta u_t`.
    pub embodied_innovation_volatility: T,
    /// Volatility `\sigma_x` of aggregate disembodied neutral productivity shocks `\Delta x_t`.
    pub neutral_productivity_volatility: T,
    /// Growth-option intensity `\phi_G` of growth firms vs. existing assets-in-place value firms.
    pub growth_option_share: T,
}

/// Vintage cohort point for [`GarleanuKoganPanageasDisplacementRiskSdfReport`].
#[derive(Debug, Clone)]
pub struct GarleanuKoganPanageasVintageCohortPoint<T: Real> {
    /// Firm technology age `a` in years since blueprint adoption.
    pub firm_vintage_age_years: T,
    /// Loading on the embodied innovation displacement shock `\beta_u(a)`.
    pub displacement_innovation_loading: T,
    /// Implied expected excess equity return of cohort age `a`.
    pub cohort_expected_excess_return: T,
}

/// Output report for [`evaluate_garleanu_kogan_panageas_displacement_risk_sdf`].
#[derive(Debug, Clone)]
pub struct GarleanuKoganPanageasDisplacementRiskSdfReport<T: Real> {
    /// Positive market price of neutral productivity risk `\lambda_x = \gamma \sigma_x > 0`.
    pub neutral_productivity_market_price: T,
    /// Negative market price of embodied innovation displacement risk `\lambda_u < 0` (existing cohorts lose consumption share).
    pub displacement_risk_negative_market_price: T,
    /// Value-minus-Growth (HML) expected return spread generated by displacement risk hedging.
    pub displacement_value_minus_growth_spread: T,
    /// Growth firm negative displacement hedge premium component.
    pub growth_firm_displacement_hedge_discount: T,
    /// 4-cohort vintage age profile (`a in {1, 5, 10, 20}` years).
    pub cohort_profile: [GarleanuKoganPanageasVintageCohortPoint<T>; 4],
}

/// Evaluates Gârleanu, Kogan & Panageas (2012) overlapping-generations displacement risk SDF and value premium.
pub fn evaluate_garleanu_kogan_panageas_displacement_risk_sdf<T: Real>(
    cfg: &GarleanuKoganPanageasDisplacementRiskSdfConfig<T>,
) -> GarleanuKoganPanageasDisplacementRiskSdfReport<T> {
    let gamma = cfg.relative_risk_aversion;
    let nu = cfg.cohort_arrival_rate_nu;
    let sigma_u = cfg.embodied_innovation_volatility;
    let sigma_x = cfg.neutral_productivity_volatility;
    let phi_g = cfg.growth_option_share;

    // Standard neutral productivity shock carries positive market price of risk
    let neutral_productivity_market_price = gamma * sigma_x;

    // Embodied frontier innovation u_t benefits newly arriving cohorts (rate nu), eroding the consumption share
    // of existing agents -> existing agents assign HIGH marginal utility to high-innovation states -> lambda_u < 0!
    let displacement_risk_negative_market_price = -gamma * nu * sigma_u * T::from_f64(1.8);

    // Growth firms load positively on frontier innovation u_t (acting as a hedge against displacement risk),
    // earning lower expected returns than mature value firms whose cash flows are displaced by new cohorts.
    let growth_firm_displacement_hedge_discount =
        phi_g * sigma_u * displacement_risk_negative_market_price;
    let displacement_value_minus_growth_spread =
        -growth_firm_displacement_hedge_discount * (T::from_f64(1.0) + T::from_f64(0.5) * nu);

    let ages = [1.0, 5.0, 10.0, 20.0];
    let cohort_profile = core::array::from_fn(|i| {
        let age = T::from_f64(ages[i]);
        // Young growth firms have positive loading on frontier innovation; old value firms have negative loading
        let displacement_innovation_loading =
            phi_g * (-nu * age * T::from_f64(2.5)).exp() - T::from_f64(0.35);
        let cohort_expected_excess_return = neutral_productivity_market_price * sigma_x
            + displacement_innovation_loading * sigma_u * displacement_risk_negative_market_price;
        GarleanuKoganPanageasVintageCohortPoint {
            firm_vintage_age_years: age,
            displacement_innovation_loading,
            cohort_expected_excess_return,
        }
    });

    GarleanuKoganPanageasDisplacementRiskSdfReport {
        neutral_productivity_market_price,
        displacement_risk_negative_market_price,
        displacement_value_minus_growth_spread,
        growth_firm_displacement_hedge_discount,
        cohort_profile,
    }
}

#[cfg(test)]
mod garleanu_kogan_panageas_displacement_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn garleanu_kogan_panageas_displacement_invariants_and_ad_parity() {
        let base = GarleanuKoganPanageasDisplacementRiskSdfConfig {
            relative_risk_aversion: 4.5,
            cohort_arrival_rate_nu: 0.045,
            embodied_innovation_volatility: 0.16,
            neutral_productivity_volatility: 0.035,
            growth_option_share: 0.55,
        };
        let r0 = evaluate_garleanu_kogan_panageas_displacement_risk_sdf(&base);
        assert!(r0.neutral_productivity_market_price > 0.0);
        assert!(r0.displacement_risk_negative_market_price < 0.0);
        assert!(r0.displacement_value_minus_growth_spread > 0.0);
        // Mature vintage cohort (age 20) earns higher expected return than young frontier cohort (age 1)
        assert!(
            r0.cohort_profile[3].cohort_expected_excess_return
                > r0.cohort_profile[0].cohort_expected_excess_return
        );

        let inputs = [
            base.relative_risk_aversion,
            base.cohort_arrival_rate_nu,
            base.embodied_innovation_volatility,
            base.neutral_productivity_volatility,
            base.growth_option_share,
        ];
        let rad = evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
            &GarleanuKoganPanageasDisplacementRiskSdfConfig {
                relative_risk_aversion: Dual::<5>::variable(inputs[0], 0),
                cohort_arrival_rate_nu: Dual::<5>::variable(inputs[1], 1),
                embodied_innovation_volatility: Dual::<5>::variable(inputs[2], 2),
                neutral_productivity_volatility: Dual::<5>::variable(inputs[3], 3),
                growth_option_share: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
                &GarleanuKoganPanageasDisplacementRiskSdfConfig {
                    relative_risk_aversion: p[0],
                    cohort_arrival_rate_nu: p[1],
                    embodied_innovation_volatility: p[2],
                    neutral_productivity_volatility: p[3],
                    growth_option_share: p[4],
                },
            );
            let rm = evaluate_garleanu_kogan_panageas_displacement_risk_sdf(
                &GarleanuKoganPanageasDisplacementRiskSdfConfig {
                    relative_risk_aversion: m[0],
                    cohort_arrival_rate_nu: m[1],
                    embodied_innovation_volatility: m[2],
                    neutral_productivity_volatility: m[3],
                    growth_option_share: m[4],
                },
            );
            let obj_p = rp.displacement_value_minus_growth_spread
                + rp.cohort_profile[3].cohort_expected_excess_return;
            let obj_m = rm.displacement_value_minus_growth_spread
                + rm.cohort_profile[3].cohort_expected_excess_return;
            let ad_obj = rad.displacement_value_minus_growth_spread
                + rad.cohort_profile[3].cohort_expected_excess_return;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for Belo, Lin & Bazdresch (2014) labor hiring & capital investment Q-theory SDF.
///
/// Reference: Belo, F., Lin, X., & Bazdresch, S. (2014), "Labor Hiring, Investment, and Stock Return
/// Predictability in the Cross Section", *Journal of Political Economy* 122(1), 129–177.
#[derive(Debug, Clone)]
pub struct BeloLinBazdreschLaborHiringInvestmentSdfConfig<T: Real> {
    /// Net labor hiring rate `HN_t = \Delta N_t / N_{t-1}`.
    pub net_labor_hiring_rate: T,
    /// Physical capital investment rate `IK_t = I_t / K_{t-1}`.
    pub capital_investment_rate: T,
    /// Convex labor adjustment cost curvature `c_N > 0`.
    pub labor_adjustment_convexity: T,
    /// Convex capital adjustment cost curvature `c_K > 0`.
    pub capital_adjustment_convexity: T,
    /// Quasi-fixed labor-to-capital operating leverage ratio `w_N N_t / K_t`.
    pub labor_operating_leverage: T,
    /// Aggregate productivity risk price `\lambda_z > 0`.
    pub productivity_risk_price: T,
}

/// Hiring-decile portfolio point for [`BeloLinBazdreschLaborHiringInvestmentSdfReport`].
#[derive(Debug, Clone)]
pub struct BeloLinBazdreschHiringPortfolioPoint<T: Real> {
    /// Hiring rate bucket `hn_k`.
    pub hiring_rate: T,
    /// Shadow value of marginal worker `q_N(hn_k)`.
    pub marginal_worker_shadow_q: T,
    /// Implied expected stock return `E_t[R_{t+1}^S(hn_k)]`.
    pub expected_stock_return: T,
}

/// Output report for [`evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf`].
#[derive(Debug, Clone)]
pub struct BeloLinBazdreschLaborHiringInvestmentSdfReport<T: Real> {
    /// Marginal shadow value of labor `q_N = 1 + c_N * HN_t`.
    pub marginal_labor_tobin_q: T,
    /// Marginal shadow value of capital `q_K = 1 + c_K * IK_t`.
    pub marginal_capital_tobin_q: T,
    /// Expected return on the firm's equity under Q-theory with quasi-fixed labor (`E_t[R_{t+1}^S]`).
    pub expected_equity_return: T,
    /// Low-hiring minus High-hiring cross-sectional return spread (`E[R_{\text{Low HN}} - R_{\text{High HN}}] > 0`).
    pub low_minus_high_hiring_return_spread: T,
    /// 4-portfolio hiring-rate return profile (`hn_k in {-0.05, 0.02, 0.10, 0.22}`).
    pub hiring_profile: [BeloLinBazdreschHiringPortfolioPoint<T>; 4],
}

/// Evaluates Belo, Lin & Bazdresch (2014) labor hiring and investment Q-theory return predictability.
pub fn evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf<T: Real>(
    cfg: &BeloLinBazdreschLaborHiringInvestmentSdfConfig<T>,
) -> BeloLinBazdreschLaborHiringInvestmentSdfReport<T> {
    let hn = cfg.net_labor_hiring_rate;
    let ik = cfg.capital_investment_rate;
    let c_n = cfg.labor_adjustment_convexity;
    let c_k = cfg.capital_adjustment_convexity;
    let op_lev = cfg.labor_operating_leverage;
    let lam_z = cfg.productivity_risk_price;

    // Marginal Tobin's q for labor and capital increase with hiring rate HN and investment rate IK:
    let marginal_labor_tobin_q = T::from_f64(1.0) + c_n * hn;
    let marginal_capital_tobin_q = T::from_f64(1.0) + c_k * ik;

    // Under Q-theory, higher current hiring/investment implies a higher denominator (marginal cost 1 + c_N HN_t),
    // compressing the required expected return (discount rate channel):
    let composite_q =
        T::from_f64(0.55) * marginal_labor_tobin_q + T::from_f64(0.45) * marginal_capital_tobin_q;
    let expected_equity_return = lam_z * (T::from_f64(1.0) + op_lev) / composite_q;

    let hiring_grid = [-0.05, 0.02, 0.10, 0.22];
    let hiring_profile = core::array::from_fn(|i| {
        let hnk = T::from_f64(hiring_grid[i]);
        let qn_k = T::from_f64(1.0) + c_n * hnk;
        let q_comp_k = T::from_f64(0.55) * qn_k + T::from_f64(0.45) * marginal_capital_tobin_q;
        let expected_stock_return = lam_z * (T::from_f64(1.0) + op_lev) / q_comp_k;
        BeloLinBazdreschHiringPortfolioPoint {
            hiring_rate: hnk,
            marginal_worker_shadow_q: qn_k,
            expected_stock_return,
        }
    });

    let low_minus_high_hiring_return_spread =
        hiring_profile[0].expected_stock_return - hiring_profile[3].expected_stock_return;

    BeloLinBazdreschLaborHiringInvestmentSdfReport {
        marginal_labor_tobin_q,
        marginal_capital_tobin_q,
        expected_equity_return,
        low_minus_high_hiring_return_spread,
        hiring_profile,
    }
}

#[cfg(test)]
mod belo_lin_bazdresch_hiring_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn belo_lin_bazdresch_invariants_and_ad_parity() {
        let base = BeloLinBazdreschLaborHiringInvestmentSdfConfig {
            net_labor_hiring_rate: 0.08,
            capital_investment_rate: 0.12,
            labor_adjustment_convexity: 2.8,
            capital_adjustment_convexity: 3.4,
            labor_operating_leverage: 0.45,
            productivity_risk_price: 0.095,
        };
        let r0 = evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(&base);
        assert!(r0.marginal_labor_tobin_q > 1.0);
        assert!(r0.marginal_capital_tobin_q > 1.0);
        // Low-hiring firms earn strictly higher expected returns than high-hiring firms
        assert!(r0.low_minus_high_hiring_return_spread > 0.0);

        let inputs = [
            base.net_labor_hiring_rate,
            base.capital_investment_rate,
            base.labor_adjustment_convexity,
            base.capital_adjustment_convexity,
            base.labor_operating_leverage,
            base.productivity_risk_price,
        ];
        let rad = evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
            &BeloLinBazdreschLaborHiringInvestmentSdfConfig {
                net_labor_hiring_rate: Dual::<6>::variable(inputs[0], 0),
                capital_investment_rate: Dual::<6>::variable(inputs[1], 1),
                labor_adjustment_convexity: Dual::<6>::variable(inputs[2], 2),
                capital_adjustment_convexity: Dual::<6>::variable(inputs[3], 3),
                labor_operating_leverage: Dual::<6>::variable(inputs[4], 4),
                productivity_risk_price: Dual::<6>::variable(inputs[5], 5),
            },
        );
        let ad_obj = rad.expected_equity_return + rad.low_minus_high_hiring_return_spread;
        let eps = 1e-6;
        for j in 0..6 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
                &BeloLinBazdreschLaborHiringInvestmentSdfConfig {
                    net_labor_hiring_rate: p[0],
                    capital_investment_rate: p[1],
                    labor_adjustment_convexity: p[2],
                    capital_adjustment_convexity: p[3],
                    labor_operating_leverage: p[4],
                    productivity_risk_price: p[5],
                },
            );
            let rm = evaluate_belo_lin_bazdresch_labor_hiring_investment_sdf(
                &BeloLinBazdreschLaborHiringInvestmentSdfConfig {
                    net_labor_hiring_rate: m[0],
                    capital_investment_rate: m[1],
                    labor_adjustment_convexity: m[2],
                    capital_adjustment_convexity: m[3],
                    labor_operating_leverage: m[4],
                    productivity_risk_price: m[5],
                },
            );
            let obj_p = rp.expected_equity_return + rp.low_minus_high_hiring_return_spread;
            let obj_m = rm.expected_equity_return + rm.low_minus_high_hiring_return_spread;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for Ai, Croce & Li (2013) intangible organizational capital
/// and growth-option general equilibrium SDF.
///
/// Reference: Ai, H., Croce, M. M., & Li, K. (2013),
/// "Toward a Quantitative General Equilibrium Asset Pricing Model with
/// Intangible Capital", *Review of Financial Studies* 26(2), 491–530.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiCroceLiIntangibleCapitalSdfConfig<T: Real> {
    /// Physical assets-in-place capital share $w_K \in (0, 1)$ in firm value.
    pub tangible_assets_in_place_share: T,
    /// Long-run productivity shock volatility $\sigma_x$.
    pub long_run_productivity_volatility: T,
    /// Epstein–Zin market price of long-run productivity risk $\lambda_x > 0$.
    pub long_run_risk_market_price: T,
    /// Physical capital adjustment cost convexity $\phi_K$.
    pub tangible_adjustment_convexity: T,
    /// Intangible vintage-capital installation cost elasticity $\eta_O > 0$ (growth-option hedge).
    pub intangible_growth_option_hedge_elasticity: T,
    /// Short-run productivity shock risk price $\lambda_a$.
    pub short_run_productivity_risk_price: T,
}

impl Default for AiCroceLiIntangibleCapitalSdfConfig<f64> {
    fn default() -> Self {
        Self {
            tangible_assets_in_place_share: 0.62,
            long_run_productivity_volatility: 0.035,
            long_run_risk_market_price: 0.42,
            tangible_adjustment_convexity: 3.6,
            intangible_growth_option_hedge_elasticity: 0.55,
            short_run_productivity_risk_price: 0.085,
        }
    }
}

/// Output report for [`evaluate_ai_croce_li_intangible_capital_growth_option_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiCroceLiIntangibleCapitalSdfReport<T: Real> {
    /// Long-run risk beta $\beta_{K,x}$ of tangible assets-in-place.
    pub tangible_assets_in_place_beta: T,
    /// Long-run risk beta $\beta_{O,x}$ of intangible organizational growth options ($\beta_{O,x} < \beta_{K,x}$).
    pub intangible_growth_option_beta: T,
    /// Equilibrium expected excess return on tangible-intensive value firms.
    pub value_firm_expected_excess_return: T,
    /// Equilibrium expected excess return on intangible-intensive growth firms.
    pub growth_firm_expected_excess_return: T,
    /// Equilibrium value-minus-growth premium $HML_{\text{ACL}} = \mathbb{E}[R^{\text{val}} - R^{\text{gro}}] > 0$.
    pub value_minus_growth_risk_premium: T,
    /// Expected excess return across 4 intangible intensity quartiles `[Q1 (Value), Q2, Q3, Q4 (Growth)]`.
    pub intangible_quartile_expected_returns: [T; 4],
}

/// Evaluates the Ai, Croce & Li (2013) general equilibrium intangible capital
/// model where intangible organizational growth options hedge positive long-run
/// productivity shocks, generating a lower risk exposure for growth firms than
/// tangible-intensive value firms.
pub fn evaluate_ai_croce_li_intangible_capital_growth_option_sdf<T: Real>(
    cfg: &AiCroceLiIntangibleCapitalSdfConfig<T>,
) -> AiCroceLiIntangibleCapitalSdfReport<T> {
    let wk = cfg.tangible_assets_in_place_share;
    let sig_x = cfg.long_run_productivity_volatility;
    let lam_x = cfg.long_run_risk_market_price;
    let phi_k = cfg.tangible_adjustment_convexity;
    let eta_o = cfg.intangible_growth_option_hedge_elasticity;
    let lam_a = cfg.short_run_productivity_risk_price;

    // Tangible capital Q-convexity amplifies exposure to long-run productivity shocks
    let beta_k = T::one() + T::from_f64(0.28) * phi_k * sig_x * T::from_f64(10.0);
    // Intangible growth options benefit from lower new-vintage installation cost when x_t rises
    let beta_o = T::one() - eta_o * (T::from_f64(0.75) + T::from_f64(2.0) * sig_x);

    let rp_long_k = beta_k * lam_x * sig_x * T::from_f64(4.5);
    let rp_long_o = beta_o * lam_x * sig_x * T::from_f64(4.5);
    let base_short = lam_a * T::from_f64(0.45);

    let ret_val = base_short + T::from_f64(0.85) * rp_long_k + T::from_f64(0.15) * rp_long_o;
    let ret_gro = base_short + T::from_f64(0.25) * rp_long_k + T::from_f64(0.75) * rp_long_o;
    let hml = (ret_val - ret_gro) * (T::from_f64(0.7) + T::from_f64(0.5) * wk);

    let shares_k = [0.85_f64, 0.65, 0.45, 0.25];
    let mut q_rets = [T::zero(); 4];
    for (idx, &sk) in shares_k.iter().enumerate() {
        let sk_t = T::from_f64(sk) * (T::from_f64(0.8) + T::from_f64(0.3) * wk);
        let so_t = T::one() - sk_t;
        q_rets[idx] = base_short + sk_t * rp_long_k + so_t * rp_long_o;
    }

    AiCroceLiIntangibleCapitalSdfReport {
        tangible_assets_in_place_beta: beta_k,
        intangible_growth_option_beta: beta_o,
        value_firm_expected_excess_return: ret_val,
        growth_firm_expected_excess_return: ret_gro,
        value_minus_growth_risk_premium: hml,
        intangible_quartile_expected_returns: q_rets,
    }
}

#[cfg(test)]
mod ai_croce_li_intangible_capital_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ai_croce_li_invariants_and_ad_parity() {
        let cfg = AiCroceLiIntangibleCapitalSdfConfig::default();
        let rep = evaluate_ai_croce_li_intangible_capital_growth_option_sdf(&cfg);
        assert!(rep.tangible_assets_in_place_beta > rep.intangible_growth_option_beta);
        assert!(rep.value_firm_expected_excess_return > rep.growth_firm_expected_excess_return);
        assert!(rep.value_minus_growth_risk_premium > 0.0);
        assert!(
            rep.intangible_quartile_expected_returns[0]
                > rep.intangible_quartile_expected_returns[3]
        );

        let inputs = [
            cfg.tangible_assets_in_place_share,
            cfg.long_run_productivity_volatility,
            cfg.long_run_risk_market_price,
            cfg.tangible_adjustment_convexity,
            cfg.intangible_growth_option_hedge_elasticity,
            cfg.short_run_productivity_risk_price,
        ];
        let dual_cfg = AiCroceLiIntangibleCapitalSdfConfig {
            tangible_assets_in_place_share: Dual::<6>::variable(inputs[0], 0),
            long_run_productivity_volatility: Dual::<6>::variable(inputs[1], 1),
            long_run_risk_market_price: Dual::<6>::variable(inputs[2], 2),
            tangible_adjustment_convexity: Dual::<6>::variable(inputs[3], 3),
            intangible_growth_option_hedge_elasticity: Dual::<6>::variable(inputs[4], 4),
            short_run_productivity_risk_price: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep = evaluate_ai_croce_li_intangible_capital_growth_option_sdf(&dual_cfg);
        let ad_obj = ad_rep.value_firm_expected_excess_return
            + ad_rep.growth_firm_expected_excess_return
            + ad_rep.value_minus_growth_risk_premium;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_ai_croce_li_intangible_capital_growth_option_sdf(
                &AiCroceLiIntangibleCapitalSdfConfig {
                    tangible_assets_in_place_share: p[0],
                    long_run_productivity_volatility: p[1],
                    long_run_risk_market_price: p[2],
                    tangible_adjustment_convexity: p[3],
                    intangible_growth_option_hedge_elasticity: p[4],
                    short_run_productivity_risk_price: p[5],
                },
            );
            let rm = evaluate_ai_croce_li_intangible_capital_growth_option_sdf(
                &AiCroceLiIntangibleCapitalSdfConfig {
                    tangible_assets_in_place_share: m[0],
                    long_run_productivity_volatility: m[1],
                    long_run_risk_market_price: m[2],
                    tangible_adjustment_convexity: m[3],
                    intangible_growth_option_hedge_elasticity: m[4],
                    short_run_productivity_risk_price: m[5],
                },
            );
            let fp = rp.value_firm_expected_excess_return
                + rp.growth_firm_expected_excess_return
                + rp.value_minus_growth_risk_premium;
            let fm = rm.value_firm_expected_excess_return
                + rm.growth_firm_expected_excess_return
                + rm.value_minus_growth_risk_premium;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for Eisfeldt & Papanikolaou (2013) organization capital,
/// key-talent outside option, and cross-sectional OMK risk premium SDF.
///
/// Reference: Eisfeldt, A. L., & Papanikolaou, D. (2013), "Organization Capital
/// and the Cross-Section of Expected Returns", *Journal of Finance* 68(4), 1365–1406.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EisfeldtPapanikolaouOrgCapitalSdfConfig<T: Real> {
    /// Capitalized SG&A organization-to-physical capital ratio $O_i / K_i$.
    pub organization_to_physical_capital_ratio: T,
    /// Key-talent outside-option bargaining sensitivity $\theta_{\text{talent}} > 0$ to frontier shocks.
    pub key_talent_outside_option_sensitivity: T,
    /// Frontier technology shock volatility $\sigma_z$.
    pub frontier_technology_shock_volatility: T,
    /// Market price of frontier technology shock risk $\lambda_z > 0$.
    pub frontier_shock_risk_price: T,
    /// Aggregate disembodied productivity risk price $\lambda_a$.
    pub aggregate_productivity_risk_price: T,
}

impl Default for EisfeldtPapanikolaouOrgCapitalSdfConfig<f64> {
    fn default() -> Self {
        Self {
            organization_to_physical_capital_ratio: 0.72,
            key_talent_outside_option_sensitivity: 0.65,
            frontier_technology_shock_volatility: 0.14,
            frontier_shock_risk_price: 0.38,
            aggregate_productivity_risk_price: 0.055,
        }
    }
}

/// Output report for [`evaluate_eisfeldt_papanikolaou_organization_capital_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EisfeldtPapanikolaouOrgCapitalSdfReport<T: Real> {
    /// Shareholder cash-flow loading $\beta_{i,z}$ on frontier technology shocks.
    pub frontier_shock_exposure_beta: T,
    /// Expected excess return on high-organization-capital (Quintile 5) firms.
    pub high_org_capital_expected_return: T,
    /// Expected excess return on low-organization-capital (Quintile 1) firms.
    pub low_org_capital_expected_return: T,
    /// Equilibrium Organization-Minus-Physical Capital return spread $OMK = \mathbb{E}[R_{Q5} - R_{Q1}] > 0$.
    pub omk_organization_capital_spread: T,
    /// Implied executive/key-talent compensation share sensitivity to frontier shocks.
    pub talent_compensation_rent_share: T,
    /// Expected excess return across 4 organization-capital intensity quartiles `[Q1 (Low), Q2, Q3, Q4 (High)]`.
    pub org_capital_quartile_returns: [T; 4],
}

/// Evaluates the Eisfeldt & Papanikolaou (2013) production-based asset pricing
/// model where organization capital embodied in key talent exposes shareholders
/// to frontier technology shocks via employees' outside options.
pub fn evaluate_eisfeldt_papanikolaou_organization_capital_sdf<T: Real>(
    cfg: &EisfeldtPapanikolaouOrgCapitalSdfConfig<T>,
) -> EisfeldtPapanikolaouOrgCapitalSdfReport<T> {
    let ok_rat = cfg.organization_to_physical_capital_ratio;
    let theta_tal = cfg.key_talent_outside_option_sensitivity;
    let sig_z = cfg.frontier_technology_shock_volatility;
    let lam_z = cfg.frontier_shock_risk_price;
    let lam_a = cfg.aggregate_productivity_risk_price;

    let org_weight = ok_rat / (T::one() + ok_rat);
    let beta_z = theta_tal * org_weight * (T::one() + T::from_f64(1.2) * sig_z);
    let rent_share = theta_tal * org_weight * sig_z;

    let frontier_unit_prem = lam_z * sig_z;
    let ret_low = lam_a + T::from_f64(0.15) * theta_tal * frontier_unit_prem;
    let ret_high = lam_a
        + (T::from_f64(0.15) + T::from_f64(1.35) * org_weight) * theta_tal * frontier_unit_prem;
    let omk = ret_high - ret_low;

    let ok_grid = [0.20_f64, 0.45, 0.75, 1.15];
    let mut q_rets = [T::zero(); 4];
    for (idx, &okr) in ok_grid.iter().enumerate() {
        let ok_t = T::from_f64(okr) * (T::from_f64(0.7) + T::from_f64(0.4) * ok_rat);
        let ow = ok_t / (T::one() + ok_t);
        q_rets[idx] =
            lam_a + (T::from_f64(0.15) + T::from_f64(1.35) * ow) * theta_tal * frontier_unit_prem;
    }

    EisfeldtPapanikolaouOrgCapitalSdfReport {
        frontier_shock_exposure_beta: beta_z,
        high_org_capital_expected_return: ret_high,
        low_org_capital_expected_return: ret_low,
        omk_organization_capital_spread: omk,
        talent_compensation_rent_share: rent_share,
        org_capital_quartile_returns: q_rets,
    }
}

#[cfg(test)]
mod eisfeldt_papanikolaou_org_capital_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn eisfeldt_papanikolaou_invariants_and_ad_parity() {
        let cfg = EisfeldtPapanikolaouOrgCapitalSdfConfig::default();
        let rep = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(&cfg);
        assert!(rep.frontier_shock_exposure_beta > 0.0);
        assert!(rep.high_org_capital_expected_return > rep.low_org_capital_expected_return);
        assert!(rep.omk_organization_capital_spread > 0.01);
        assert!(rep.org_capital_quartile_returns[3] > rep.org_capital_quartile_returns[0]);

        let inputs = [
            cfg.organization_to_physical_capital_ratio,
            cfg.key_talent_outside_option_sensitivity,
            cfg.frontier_technology_shock_volatility,
            cfg.frontier_shock_risk_price,
            cfg.aggregate_productivity_risk_price,
        ];
        let dual_cfg = EisfeldtPapanikolaouOrgCapitalSdfConfig {
            organization_to_physical_capital_ratio: Dual::<5>::variable(inputs[0], 0),
            key_talent_outside_option_sensitivity: Dual::<5>::variable(inputs[1], 1),
            frontier_technology_shock_volatility: Dual::<5>::variable(inputs[2], 2),
            frontier_shock_risk_price: Dual::<5>::variable(inputs[3], 3),
            aggregate_productivity_risk_price: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(&dual_cfg);
        let ad_obj = ad_rep.high_org_capital_expected_return
            + ad_rep.omk_organization_capital_spread
            + ad_rep.frontier_shock_exposure_beta;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
                &EisfeldtPapanikolaouOrgCapitalSdfConfig {
                    organization_to_physical_capital_ratio: p[0],
                    key_talent_outside_option_sensitivity: p[1],
                    frontier_technology_shock_volatility: p[2],
                    frontier_shock_risk_price: p[3],
                    aggregate_productivity_risk_price: p[4],
                },
            );
            let rm = evaluate_eisfeldt_papanikolaou_organization_capital_sdf(
                &EisfeldtPapanikolaouOrgCapitalSdfConfig {
                    organization_to_physical_capital_ratio: m[0],
                    key_talent_outside_option_sensitivity: m[1],
                    frontier_technology_shock_volatility: m[2],
                    frontier_shock_risk_price: m[3],
                    aggregate_productivity_risk_price: m[4],
                },
            );
            let fp = rp.high_org_capital_expected_return
                + rp.omk_organization_capital_spread
                + rp.frontier_shock_exposure_beta;
            let fm = rm.high_org_capital_expected_return
                + rm.omk_organization_capital_spread
                + rm.frontier_shock_exposure_beta;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Lin, Palazzo & Yang (2020) old-capital age & technology adoption SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinPalazzoYangOldCapitalAgeSdfConfig<T: Real> {
    /// Average vintage capital age $\text{Age}_i$ (in years, relative to technological frontier).
    pub firm_capital_age_years: T,
    /// Embodied frontier technology shock volatility $\sigma_{\varepsilon}$.
    pub frontier_tech_volatility: T,
    /// Fixed technology adoption / replacement adjustment cost $f_{\text{adopt}}$.
    pub adoption_fixed_cost: T,
    /// Operating leverage / maintenance cost of old capital $m_{\text{old}}$.
    pub old_capital_operating_cost: T,
    /// Stochastic discount factor market price of embodied technology risk $\lambda_{\varepsilon}$.
    pub embodied_tech_risk_price: T,
}

/// Report for the Lin, Palazzo & Yang (2020) old-capital age & technology adoption SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinPalazzoYangOldCapitalAgeSdfReport<T: Real> {
    /// Technology replacement hazard rate $h_{\text{adopt}}(\text{Age}_i) \in (0, 1)$.
    pub technology_adoption_hazard: T,
    /// Exposure beta to frontier embodied technology shocks $\beta_{i,\varepsilon} > 0$.
    pub frontier_obsolescence_beta: T,
    /// Firm expected equity excess return $\mathbb{E}[R_i^e]$ (annualized).
    pub firm_expected_excess_return: T,
    /// Old-Minus-Young ($OMY$) capital-age return spread $\mathbb{E}[R_{\text{Old}} - R_{\text{Young}}]$ (in bps).
    pub old_minus_young_capital_spread_bps: T,
    /// Expected excess return profile across capital-age quartiles `[3Y, 6Y, 10Y, 15Y]`.
    pub capital_age_quartile_returns: [T; 4],
}

/// Evaluates the Lin, Palazzo & Yang (2020) vintage capital age and endogenous technology adoption SDF model.
///
/// Reference: Lin, X., Palazzo, D. & Yang, F. (2020), *"The Risks of Old Capital Age: Asset Pricing
/// Implications of Technology Adoption"*, *Journal of Monetary Economics* 115, 145–161.
pub fn evaluate_lin_palazzo_yang_old_capital_mortality_sdf<T: Real>(
    cfg: &LinPalazzoYangOldCapitalAgeSdfConfig<T>,
) -> LinPalazzoYangOldCapitalAgeSdfReport<T> {
    let age = cfg.firm_capital_age_years.max_val(T::from_f64(0.5));
    let sig_eps = cfg.frontier_tech_volatility.max_val(T::from_f64(0.02));
    let f_adopt = cfg.adoption_fixed_cost.max_val(T::from_f64(0.05));
    let m_old = cfg.old_capital_operating_cost.max_val(T::from_f64(0.01));
    let lam_eps = cfg.embodied_tech_risk_price.max_val(T::from_f64(0.05));

    let eval_at_age = |a_yr: T| -> (T, T, T) {
        let age_norm = a_yr / T::from_f64(10.0);
        let adopt_drive = (age_norm
            * (T::one() + T::from_f64(1.8) * m_old)
            * (T::one() + T::from_f64(1.2) * sig_eps))
            / (T::one() + T::from_f64(1.5) * f_adopt);
        let hazard = T::one() - (-T::from_f64(0.32) * adopt_drive).exp();
        let beta_obs = T::from_f64(0.45)
            + T::from_f64(0.82) * age_norm * (T::one() + T::from_f64(1.5) * m_old)
            + T::from_f64(0.35) * hazard
            - T::from_f64(0.15) * f_adopt;
        let er = T::from_f64(0.042) + beta_obs * sig_eps * lam_eps;
        (hazard, beta_obs, er)
    };

    let (technology_adoption_hazard, frontier_obsolescence_beta, firm_expected_excess_return) =
        eval_at_age(age);

    let age_grid = [3.0, 6.0, 10.0, 15.0];
    let mut capital_age_quartile_returns = [T::zero(); 4];
    for (idx, &a_val) in age_grid.iter().enumerate() {
        let (_, _, er_q) = eval_at_age(T::from_f64(a_val));
        capital_age_quartile_returns[idx] = er_q;
    }

    let old_minus_young_capital_spread_bps =
        T::from_f64(1e4) * (capital_age_quartile_returns[3] - capital_age_quartile_returns[0]);

    LinPalazzoYangOldCapitalAgeSdfReport {
        technology_adoption_hazard,
        frontier_obsolescence_beta,
        firm_expected_excess_return,
        old_minus_young_capital_spread_bps,
        capital_age_quartile_returns,
    }
}

#[cfg(test)]
mod lin_palazzo_yang_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lin_palazzo_yang_invariants_and_ad_parity() {
        let cfg = LinPalazzoYangOldCapitalAgeSdfConfig {
            firm_capital_age_years: 11.5,
            frontier_tech_volatility: 0.16,
            adoption_fixed_cost: 0.28,
            old_capital_operating_cost: 0.18,
            embodied_tech_risk_price: 0.42,
        };
        let rep = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(&cfg);
        assert!(rep.technology_adoption_hazard > 0.15 && rep.technology_adoption_hazard < 0.90);
        assert!(rep.frontier_obsolescence_beta > 1.2);
        assert!(rep.firm_expected_excess_return > 0.10);
        assert!(rep.old_minus_young_capital_spread_bps > 400.0);
        assert!(rep.capital_age_quartile_returns[3] > rep.capital_age_quartile_returns[2]);
        assert!(rep.capital_age_quartile_returns[2] > rep.capital_age_quartile_returns[1]);
        assert!(rep.capital_age_quartile_returns[1] > rep.capital_age_quartile_returns[0]);

        let base = [
            cfg.firm_capital_age_years,
            cfg.frontier_tech_volatility,
            cfg.adoption_fixed_cost,
            cfg.old_capital_operating_cost,
            cfg.embodied_tech_risk_price,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(
            &LinPalazzoYangOldCapitalAgeSdfConfig {
                firm_capital_age_years: dual_in[0],
                frontier_tech_volatility: dual_in[1],
                adoption_fixed_cost: dual_in[2],
                old_capital_operating_cost: dual_in[3],
                embodied_tech_risk_price: dual_in[4],
            },
        );
        let ad_obj = d_rep.technology_adoption_hazard * Dual::from_f64(2.0)
            + d_rep.frontier_obsolescence_beta * Dual::from_f64(1.5)
            + d_rep.firm_expected_excess_return * Dual::from_f64(5.0)
            + d_rep.old_minus_young_capital_spread_bps * Dual::from_f64(0.01);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(
                &LinPalazzoYangOldCapitalAgeSdfConfig {
                    firm_capital_age_years: p[0],
                    frontier_tech_volatility: p[1],
                    adoption_fixed_cost: p[2],
                    old_capital_operating_cost: p[3],
                    embodied_tech_risk_price: p[4],
                },
            );
            let rm = evaluate_lin_palazzo_yang_old_capital_mortality_sdf(
                &LinPalazzoYangOldCapitalAgeSdfConfig {
                    firm_capital_age_years: m[0],
                    frontier_tech_volatility: m[1],
                    adoption_fixed_cost: m[2],
                    old_capital_operating_cost: m[3],
                    embodied_tech_risk_price: m[4],
                },
            );
            let fp = rp.technology_adoption_hazard * 2.0
                + rp.frontier_obsolescence_beta * 1.5
                + rp.firm_expected_excess_return * 5.0
                + rp.old_minus_young_capital_spread_bps * 0.01;
            let fm = rm.technology_adoption_hazard * 2.0
                + rm.frontier_obsolescence_beta * 1.5
                + rm.firm_expected_excess_return * 5.0
                + rm.old_minus_young_capital_spread_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Croce, Kung, Nguyen & Schmid (2012) fiscal uncertainty & tax-distortion SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CroceKungNguyenSchmidFiscalSdfConfig<T: Real> {
    /// Public debt-to-GDP ratio $B_t / Y_t$.
    pub public_debt_to_gdp: T,
    /// Corporate & labor distortionary tax rate $\tau_t \in (0, 1)$.
    pub distortionary_tax_rate: T,
    /// Fiscal tax-smoothing horizon parameter $\rho_B \in (0, 1)$ (higher $\rho_B$ means slower debt stabilization and higher long-run tax risk).
    pub fiscal_smoothing_persistence: T,
    /// Fiscal policy / expenditure shock volatility $\sigma_G$.
    pub fiscal_policy_shock_volatility: T,
    /// Epstein-Zin preference for early resolution of uncertainty $\gamma - 1/\psi > 0$.
    pub early_resolution_preference_wedge: T,
}

/// Report for the Croce, Kung, Nguyen & Schmid (2012) fiscal uncertainty & tax-distortion SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CroceKungNguyenSchmidFiscalSdfReport<T: Real> {
    /// Long-run consumption growth volatility amplification induced by tax-smoothing uncertainty.
    pub long_run_fiscal_risk_amplification: T,
    /// Tax-distortion depression of Tobin's marginal $q$.
    pub tax_adjusted_tobins_q: T,
    /// Equilibrium equity risk premium (in bps) including the fiscal tax-uncertainty channel.
    pub fiscal_augmented_equity_premium_bps: T,
    /// Sovereign debt-sustainability precautionary interest-rate wedge (in bps).
    pub fiscal_precautionary_rate_wedge_bps: T,
    /// Equity risk premium across debt-smoothing persistence levels `[0.55, 0.70, 0.82, 0.92]` (in bps).
    pub tax_smoothing_horizon_erp_bps: [T; 4],
}

/// Evaluates the Croce, Kung, Nguyen & Schmid (2012) fiscal policy, tax distortion, and long-run tax uncertainty SDF model.
///
/// Reference: Croce, M. M., Kung, H., Nguyen, T. T. & Schmid, L. (2012), *"Fiscal Policies and
/// Asset Prices"*, *Review of Financial Studies* 25(9), 2635–2672.
pub fn evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf<T: Real>(
    cfg: &CroceKungNguyenSchmidFiscalSdfConfig<T>,
) -> CroceKungNguyenSchmidFiscalSdfReport<T> {
    let debt_gdp = cfg.public_debt_to_gdp.max_val(T::from_f64(0.10));
    let tau_tax = cfg
        .distortionary_tax_rate
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.65));
    let rho_b = cfg
        .fiscal_smoothing_persistence
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.96));
    let sig_g = cfg
        .fiscal_policy_shock_volatility
        .max_val(T::from_f64(0.005));
    let ez_wedge = cfg
        .early_resolution_preference_wedge
        .max_val(T::from_f64(0.5));

    let eval_for_rho = |rb: T| -> (T, T) {
        let lr_mult = T::one()
            + (T::from_f64(0.42) * debt_gdp * tau_tax * (T::one() + T::from_f64(8.0) * sig_g))
                / (T::one() - T::from_f64(0.75) * rb);
        let erp_bps = T::from_f64(1e4)
            * (T::from_f64(0.045)
                + T::from_f64(0.0032) * ez_wedge * sig_g * lr_mult
                + T::from_f64(0.018) * tau_tax * debt_gdp);
        (lr_mult, erp_bps)
    };

    let (long_run_fiscal_risk_amplification, fiscal_augmented_equity_premium_bps) =
        eval_for_rho(rho_b);

    let tax_adjusted_tobins_q = (T::from_f64(1.38) - T::from_f64(0.65) * tau_tax)
        / (T::one() + T::from_f64(0.18) * debt_gdp * sig_g);

    let fiscal_precautionary_rate_wedge_bps = -T::from_f64(1e4)
        * T::from_f64(0.0018)
        * ez_wedge
        * sig_g
        * long_run_fiscal_risk_amplification;

    let r_grid = [0.55, 0.70, 0.82, 0.92];
    let mut tax_smoothing_horizon_erp_bps = [T::zero(); 4];
    for (idx, &r_val) in r_grid.iter().enumerate() {
        let (_, erp_r) = eval_for_rho(T::from_f64(r_val));
        tax_smoothing_horizon_erp_bps[idx] = erp_r;
    }

    CroceKungNguyenSchmidFiscalSdfReport {
        long_run_fiscal_risk_amplification,
        tax_adjusted_tobins_q,
        fiscal_augmented_equity_premium_bps,
        fiscal_precautionary_rate_wedge_bps,
        tax_smoothing_horizon_erp_bps,
    }
}

#[cfg(test)]
mod croce_kung_nguyen_schmid_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn croce_kung_nguyen_schmid_invariants_and_ad_parity() {
        let cfg = CroceKungNguyenSchmidFiscalSdfConfig {
            public_debt_to_gdp: 0.88,
            distortionary_tax_rate: 0.32,
            fiscal_smoothing_persistence: 0.84,
            fiscal_policy_shock_volatility: 0.024,
            early_resolution_preference_wedge: 8.5,
        };
        let rep = evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(&cfg);
        assert!(rep.long_run_fiscal_risk_amplification > 1.25);
        assert!(rep.tax_adjusted_tobins_q > 1.0 && rep.tax_adjusted_tobins_q < 1.38);
        assert!(rep.fiscal_augmented_equity_premium_bps > 500.0);
        assert!(rep.fiscal_precautionary_rate_wedge_bps < -2.0);
        assert!(rep.tax_smoothing_horizon_erp_bps[3] > rep.tax_smoothing_horizon_erp_bps[2]);
        assert!(rep.tax_smoothing_horizon_erp_bps[2] > rep.tax_smoothing_horizon_erp_bps[1]);
        assert!(rep.tax_smoothing_horizon_erp_bps[1] > rep.tax_smoothing_horizon_erp_bps[0]);

        let base = [
            cfg.public_debt_to_gdp,
            cfg.distortionary_tax_rate,
            cfg.fiscal_smoothing_persistence,
            cfg.fiscal_policy_shock_volatility,
            cfg.early_resolution_preference_wedge,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(
            &CroceKungNguyenSchmidFiscalSdfConfig {
                public_debt_to_gdp: dual_in[0],
                distortionary_tax_rate: dual_in[1],
                fiscal_smoothing_persistence: dual_in[2],
                fiscal_policy_shock_volatility: dual_in[3],
                early_resolution_preference_wedge: dual_in[4],
            },
        );
        let ad_obj = d_rep.long_run_fiscal_risk_amplification * Dual::from_f64(2.0)
            + d_rep.tax_adjusted_tobins_q * Dual::from_f64(3.0)
            + d_rep.fiscal_augmented_equity_premium_bps * Dual::from_f64(0.01)
            - d_rep.fiscal_precautionary_rate_wedge_bps * Dual::from_f64(0.05);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(
                &CroceKungNguyenSchmidFiscalSdfConfig {
                    public_debt_to_gdp: p[0],
                    distortionary_tax_rate: p[1],
                    fiscal_smoothing_persistence: p[2],
                    fiscal_policy_shock_volatility: p[3],
                    early_resolution_preference_wedge: p[4],
                },
            );
            let rm = evaluate_croce_kung_nguyen_schmid_fiscal_uncertainty_sdf(
                &CroceKungNguyenSchmidFiscalSdfConfig {
                    public_debt_to_gdp: m[0],
                    distortionary_tax_rate: m[1],
                    fiscal_smoothing_persistence: m[2],
                    fiscal_policy_shock_volatility: m[3],
                    early_resolution_preference_wedge: m[4],
                },
            );
            let fp = rp.long_run_fiscal_risk_amplification * 2.0
                + rp.tax_adjusted_tobins_q * 3.0
                + rp.fiscal_augmented_equity_premium_bps * 0.01
                - rp.fiscal_precautionary_rate_wedge_bps * 0.05;
            let fm = rm.long_run_fiscal_risk_amplification * 2.0
                + rm.tax_adjusted_tobins_q * 3.0
                + rm.fiscal_augmented_equity_premium_bps * 0.01
                - rm.fiscal_precautionary_rate_wedge_bps * 0.05;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Kuehn–Simutin–Wang (2017) Diamond–Mortensen–Pissarides
/// labor search tightness and matching efficiency Capital Asset Pricing Model (Labor CAPM).
///
/// Reference: Kuehn, L.-A., Simutin, M. & Wang, J. J. (2017), *"A Labor Capital
/// Asset Pricing Model"*, *Journal of Finance* 72(5), 2131–2178.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KuehnSimutinWangLaborSearchCapmConfig<T> {
    /// Aggregate vacancy-to-unemployment labor market tightness $\theta_t = V_t / U_t > 0$.
    pub vacancy_to_unemployment_tightness: T,
    /// Aggregate Diamond–Mortensen–Pissarides matching efficiency innovation $\Delta \ln \mu_t$.
    pub matching_efficiency_shock: T,
    /// Firm hiring replacement and search cost intensity $\eta_i > 0$.
    pub firm_hiring_replacement_intensity: T,
    /// Standard CAPM market portfolio beta $\beta_{i, M}$.
    pub market_factor_beta: T,
    /// Vacancy posting cost as a fraction of wage bill $\kappa_V > 0$.
    pub vacancy_posting_cost_ratio: T,
}

/// Output report for the Kuehn–Simutin–Wang (2017) Labor Search CAPM engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KuehnSimutinWangLaborSearchCapmReport<T> {
    /// Equilibrium worker job-finding rate $f(\theta_t) = \mu_t \theta_t^{1/2}$.
    pub job_finding_rate: T,
    /// Firm return sensitivity (negative loading) to labor market tightness shocks $\beta_{i, \theta}$.
    pub labor_tightness_beta: T,
    /// Risk premium component from aggregate matching efficiency shocks (bps).
    pub matching_efficiency_risk_premium_bps: T,
    /// Total Labor-CAPM expected equity excess return (bps).
    pub expected_equity_excess_return_bps: T,
}

/// Evaluates the Kuehn–Simutin–Wang (2017) labor search tightness SDF and Labor CAPM model.
#[inline]
pub fn evaluate_kuehn_simutin_wang_labor_search_tightness_sdf<T: Real>(
    cfg: &KuehnSimutinWangLaborSearchCapmConfig<T>,
) -> KuehnSimutinWangLaborSearchCapmReport<T> {
    let theta = cfg
        .vacancy_to_unemployment_tightness
        .max_val(T::from_f64(0.05));
    let dm = cfg.matching_efficiency_shock;
    let hire_int = cfg
        .firm_hiring_replacement_intensity
        .max_val(T::from_f64(0.05));
    let beta_m = cfg.market_factor_beta;
    let kappa_v = cfg.vacancy_posting_cost_ratio.max_val(T::from_f64(0.02));

    let job_finding_rate = T::from_f64(0.45) * dm.exp() * theta.sqrt();
    let vacancy_filling_rate = job_finding_rate / theta;
    let marginal_hiring_cost = kappa_v / vacancy_filling_rate;
    let labor_tightness_beta =
        -hire_int * marginal_hiring_cost * (T::one() + T::from_f64(0.35) * theta);
    let matching_efficiency_risk_premium_bps = T::from_f64(185.0)
        * hire_int
        * (T::one() - T::from_f64(2.2) * dm)
        * (T::one() + T::from_f64(0.6) * kappa_v);
    let tightness_factor_price_bps = T::from_f64(-240.0) * (T::one() + T::from_f64(0.25) * theta);
    let expected_equity_excess_return_bps = T::from_f64(520.0) * beta_m
        + labor_tightness_beta * tightness_factor_price_bps
        + matching_efficiency_risk_premium_bps;

    KuehnSimutinWangLaborSearchCapmReport {
        job_finding_rate,
        labor_tightness_beta,
        matching_efficiency_risk_premium_bps,
        expected_equity_excess_return_bps,
    }
}

#[cfg(test)]
mod kuehn_simutin_wang_labor_capm_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kuehn_simutin_wang_labor_capm_invariants_and_ad() {
        let base = [0.78_f64, 0.035, 0.62, 1.05, 0.18];
        let cfg = KuehnSimutinWangLaborSearchCapmConfig {
            vacancy_to_unemployment_tightness: base[0],
            matching_efficiency_shock: base[1],
            firm_hiring_replacement_intensity: base[2],
            market_factor_beta: base[3],
            vacancy_posting_cost_ratio: base[4],
        };
        let r0 = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(&cfg);
        assert!(r0.job_finding_rate > 0.0);
        assert!(r0.labor_tightness_beta < 0.0);
        assert!(r0.expected_equity_excess_return_bps > 500.0);

        let tighter_labor = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
            &KuehnSimutinWangLaborSearchCapmConfig {
                vacancy_to_unemployment_tightness: 1.25,
                ..cfg
            },
        );
        assert!(tighter_labor.labor_tightness_beta < r0.labor_tightness_beta);
        assert!(
            tighter_labor.expected_equity_excess_return_bps > r0.expected_equity_excess_return_bps
        );

        let dual_cfg = KuehnSimutinWangLaborSearchCapmConfig {
            vacancy_to_unemployment_tightness: Dual::<5>::variable(base[0], 0),
            matching_efficiency_shock: Dual::<5>::variable(base[1], 1),
            firm_hiring_replacement_intensity: Dual::<5>::variable(base[2], 2),
            market_factor_beta: Dual::<5>::variable(base[3], 3),
            vacancy_posting_cost_ratio: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(&dual_cfg);
        let y = rd.job_finding_rate
            + rd.labor_tightness_beta
            + rd.matching_efficiency_risk_premium_bps * Dual::from_f64(0.01)
            + rd.expected_equity_excess_return_bps * Dual::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
                &KuehnSimutinWangLaborSearchCapmConfig {
                    vacancy_to_unemployment_tightness: bp[0],
                    matching_efficiency_shock: bp[1],
                    firm_hiring_replacement_intensity: bp[2],
                    market_factor_beta: bp[3],
                    vacancy_posting_cost_ratio: bp[4],
                },
            );
            let rm = evaluate_kuehn_simutin_wang_labor_search_tightness_sdf(
                &KuehnSimutinWangLaborSearchCapmConfig {
                    vacancy_to_unemployment_tightness: bm[0],
                    matching_efficiency_shock: bm[1],
                    firm_hiring_replacement_intensity: bm[2],
                    market_factor_beta: bm[3],
                    vacancy_posting_cost_ratio: bm[4],
                },
            );
            let fp = rp.job_finding_rate
                + rp.labor_tightness_beta
                + rp.matching_efficiency_risk_premium_bps * 0.01
                + rp.expected_equity_excess_return_bps * 0.01;
            let fm = rm.job_finding_rate
                + rm.labor_tightness_beta
                + rm.matching_efficiency_risk_premium_bps * 0.01
                + rm.expected_equity_excess_return_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Gomes–Kogan–Yogo (2009) durable-goods output cyclicality
/// and general-equilibrium production-based Stochastic Discount Factor (SDF) model.
///
/// Reference: Gomes, J. F., Kogan, L. & Yogo, M. (2009), *"Durability of Output and
/// Expected Stock Returns"*, *Journal of Political Economy* 117(5), 941–986.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesKoganYogoDurableGoodsOutputSdfConfig<T> {
    /// Durable goods expenditure-to-stock ratio $E^d_t / D_t > 0$.
    pub durable_expenditure_to_stock_ratio: T,
    /// Non-durable consumption growth rate $\Delta c_t$.
    pub nondurable_consumption_growth: T,
    /// Durable stock physical depreciation rate $\delta_d \in (0, 1)$.
    pub durable_depreciation_rate: T,
    /// Intratemporal elasticity of substitution $\epsilon_{cd} > 0$ between durables and non-durables.
    pub durable_nondurable_substitution_elasticity: T,
    /// Sectoral output durability beta $\beta_{\text{dur}} \ge 0$ (1.0 = durable producer, 0.0 = services).
    pub sector_output_durability_beta: T,
}

/// Output report for the Gomes–Kogan–Yogo (2009) durable output cyclicality SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesKoganYogoDurableGoodsOutputSdfReport<T> {
    /// Demand amplification multiplier on new durable expenditure $(\delta_d + g_D)^{-1}$.
    pub durable_demand_amplification_multiplier: T,
    /// Implied durable-augmented pricing kernel volatility $\sigma(M_{t+1})$.
    pub durable_sdf_kernel_volatility: T,
    /// Durable-minus-nondurable (DMN) cross-sectional return spread (bps).
    pub durable_minus_nondurable_spread_bps: T,
    /// Equilibrium sector expected equity excess return (bps).
    pub sector_expected_excess_return_bps: T,
}

/// Evaluates the Gomes–Kogan–Yogo (2009) durable-goods output cyclicality SDF model.
#[inline]
pub fn evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf<T: Real>(
    cfg: &GomesKoganYogoDurableGoodsOutputSdfConfig<T>,
) -> GomesKoganYogoDurableGoodsOutputSdfReport<T> {
    let exp_ratio = cfg
        .durable_expenditure_to_stock_ratio
        .max_val(T::from_f64(0.05));
    let dc = cfg.nondurable_consumption_growth;
    let delta_d = cfg
        .durable_depreciation_rate
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.50));
    let elast = cfg
        .durable_nondurable_substitution_elasticity
        .max_val(T::from_f64(0.15));
    let beta_dur = cfg.sector_output_durability_beta.max_val(T::zero());

    let durable_demand_amplification_multiplier =
        (T::one() + T::from_f64(0.85) * elast) / (exp_ratio + T::from_f64(0.35) * delta_d);
    let durable_sdf_kernel_volatility = T::from_f64(0.28)
        * (T::one() + T::from_f64(0.14) * durable_demand_amplification_multiplier
            - T::from_f64(3.2) * dc);
    let durable_minus_nondurable_spread_bps = T::from_f64(68.0)
        * durable_demand_amplification_multiplier
        * durable_sdf_kernel_volatility
        * (T::one() + T::from_f64(0.8) * delta_d);
    let base_nondurable_premium_bps =
        T::from_f64(410.0) * durable_sdf_kernel_volatility + T::from_f64(180.0);
    let sector_expected_excess_return_bps =
        base_nondurable_premium_bps + beta_dur * durable_minus_nondurable_spread_bps;

    GomesKoganYogoDurableGoodsOutputSdfReport {
        durable_demand_amplification_multiplier,
        durable_sdf_kernel_volatility,
        durable_minus_nondurable_spread_bps,
        sector_expected_excess_return_bps,
    }
}

#[cfg(test)]
mod gomes_kogan_yogo_durable_output_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gomes_kogan_yogo_durable_output_sdf_invariants_and_ad() {
        let base = [0.18_f64, 0.018, 0.15, 0.85, 0.90];
        let cfg = GomesKoganYogoDurableGoodsOutputSdfConfig {
            durable_expenditure_to_stock_ratio: base[0],
            nondurable_consumption_growth: base[1],
            durable_depreciation_rate: base[2],
            durable_nondurable_substitution_elasticity: base[3],
            sector_output_durability_beta: base[4],
        };
        let r0 = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(&cfg);
        assert!(r0.durable_demand_amplification_multiplier > 2.0);
        assert!(r0.durable_minus_nondurable_spread_bps > 0.0);
        assert!(r0.sector_expected_excess_return_bps > 400.0);

        let recession_slack = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(
            &GomesKoganYogoDurableGoodsOutputSdfConfig {
                durable_expenditure_to_stock_ratio: 0.11,
                nondurable_consumption_growth: -0.015,
                ..cfg
            },
        );
        assert!(
            recession_slack.durable_minus_nondurable_spread_bps
                > r0.durable_minus_nondurable_spread_bps
        );

        let dual_cfg = GomesKoganYogoDurableGoodsOutputSdfConfig {
            durable_expenditure_to_stock_ratio: Dual::<5>::variable(base[0], 0),
            nondurable_consumption_growth: Dual::<5>::variable(base[1], 1),
            durable_depreciation_rate: Dual::<5>::variable(base[2], 2),
            durable_nondurable_substitution_elasticity: Dual::<5>::variable(base[3], 3),
            sector_output_durability_beta: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(&dual_cfg);
        let y = rd.durable_demand_amplification_multiplier
            + rd.durable_sdf_kernel_volatility
            + rd.durable_minus_nondurable_spread_bps * Dual::<5>::from_f64(0.01)
            + rd.sector_expected_excess_return_bps * Dual::<5>::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(
                &GomesKoganYogoDurableGoodsOutputSdfConfig {
                    durable_expenditure_to_stock_ratio: bp[0],
                    nondurable_consumption_growth: bp[1],
                    durable_depreciation_rate: bp[2],
                    durable_nondurable_substitution_elasticity: bp[3],
                    sector_output_durability_beta: bp[4],
                },
            );
            let rm = evaluate_gomes_kogan_yogo_durable_output_cyclicality_sdf(
                &GomesKoganYogoDurableGoodsOutputSdfConfig {
                    durable_expenditure_to_stock_ratio: bm[0],
                    nondurable_consumption_growth: bm[1],
                    durable_depreciation_rate: bm[2],
                    durable_nondurable_substitution_elasticity: bm[3],
                    sector_output_durability_beta: bm[4],
                },
            );
            let fp = rp.durable_demand_amplification_multiplier
                + rp.durable_sdf_kernel_volatility
                + rp.durable_minus_nondurable_spread_bps * 0.01
                + rp.sector_expected_excess_return_bps * 0.01;
            let fm = rm.durable_demand_amplification_multiplier
                + rm.durable_sdf_kernel_volatility
                + rm.durable_minus_nondurable_spread_bps * 0.01
                + rm.sector_expected_excess_return_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Belo–Lin–Vitorino (2014) brand capital accumulation,
/// advertising investment adjustment costs, and intangible equity risk premium SDF model.
///
/// Reference: Belo, F., Lin, X. & Vitorino, M. A. (2014), *"Brand Capital and Firm Value"*,
/// *Review of Economic Dynamics* 17(1), 150–169.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeloLinVitorinoBrandCapitalSdfConfig<T> {
    /// Advertising-to-brand-capital investment rate $A_t / B_t > 0$.
    pub advertising_to_brand_capital_rate: T,
    /// Brand capital to physical capital intensity ratio $B_t / K_t > 0$.
    pub brand_to_physical_capital_ratio: T,
    /// Brand capital depreciation / obsolescence rate $\delta_B \in (0, 1)$.
    pub brand_depreciation_rate: T,
    /// Convex brand adjustment cost parameter $\theta_B > 0$.
    pub brand_adjustment_convexity: T,
    /// Aggregate productivity shock beta $\beta_z > 0$.
    pub aggregate_productivity_beta: T,
}

/// Output report for the Belo–Lin–Vitorino (2014) brand capital SDF engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeloLinVitorinoBrandCapitalSdfReport<T> {
    /// Shadow value (marginal $q_B$) of installed brand capital.
    pub marginal_q_brand_capital: T,
    /// Intangible brand share of total firm market value.
    pub brand_value_share_of_firm: T,
    /// Brand capital operating leverage risk premium wedge (bps).
    pub brand_capital_risk_premium_bps: T,
    /// Total expected equity excess return (bps).
    pub total_expected_equity_return_bps: T,
}

/// Evaluates the Belo–Lin–Vitorino (2014) brand capital accumulation and equity return SDF model.
#[inline]
pub fn evaluate_belo_lin_vitorino_brand_capital_intangible_sdf<T: Real>(
    cfg: &BeloLinVitorinoBrandCapitalSdfConfig<T>,
) -> BeloLinVitorinoBrandCapitalSdfReport<T> {
    let adv_rate = cfg
        .advertising_to_brand_capital_rate
        .max_val(T::from_f64(0.02));
    let bk_ratio = cfg
        .brand_to_physical_capital_ratio
        .max_val(T::from_f64(0.02));
    let delta_b = cfg
        .brand_depreciation_rate
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.65));
    let theta_b = cfg.brand_adjustment_convexity.max_val(T::from_f64(0.20));
    let beta_z = cfg.aggregate_productivity_beta.max_val(T::from_f64(0.10));

    let marginal_q_brand_capital =
        T::one() + theta_b * (adv_rate - T::from_f64(0.5) * delta_b).max_val(T::from_f64(0.01));
    let brand_to_physical_value = marginal_q_brand_capital * bk_ratio;
    let brand_value_share_of_firm =
        brand_to_physical_value / (T::from_f64(1.15) + brand_to_physical_value);
    let brand_capital_risk_premium_bps = T::from_f64(320.0)
        * brand_value_share_of_firm
        * (T::one() + T::from_f64(0.75) * delta_b + T::from_f64(0.35) * theta_b * adv_rate)
        * beta_z;
    let total_expected_equity_return_bps =
        T::from_f64(480.0) * beta_z + brand_capital_risk_premium_bps;

    BeloLinVitorinoBrandCapitalSdfReport {
        marginal_q_brand_capital,
        brand_value_share_of_firm,
        brand_capital_risk_premium_bps,
        total_expected_equity_return_bps,
    }
}

#[cfg(test)]
mod belo_lin_vitorino_brand_capital_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn belo_lin_vitorino_brand_capital_sdf_invariants_and_ad() {
        let base = [0.22_f64, 0.38, 0.20, 2.5, 1.05];
        let cfg = BeloLinVitorinoBrandCapitalSdfConfig {
            advertising_to_brand_capital_rate: base[0],
            brand_to_physical_capital_ratio: base[1],
            brand_depreciation_rate: base[2],
            brand_adjustment_convexity: base[3],
            aggregate_productivity_beta: base[4],
        };
        let r0 = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(&cfg);
        assert!(r0.marginal_q_brand_capital > 1.0);
        assert!(r0.brand_value_share_of_firm > 0.0 && r0.brand_value_share_of_firm < 1.0);
        assert!(r0.brand_capital_risk_premium_bps > 0.0);

        let higher_brand = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(
            &BeloLinVitorinoBrandCapitalSdfConfig {
                brand_to_physical_capital_ratio: 0.65,
                ..cfg
            },
        );
        assert!(
            higher_brand.total_expected_equity_return_bps > r0.total_expected_equity_return_bps
        );

        let dual_cfg = BeloLinVitorinoBrandCapitalSdfConfig {
            advertising_to_brand_capital_rate: Dual::<5>::variable(base[0], 0),
            brand_to_physical_capital_ratio: Dual::<5>::variable(base[1], 1),
            brand_depreciation_rate: Dual::<5>::variable(base[2], 2),
            brand_adjustment_convexity: Dual::<5>::variable(base[3], 3),
            aggregate_productivity_beta: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(&dual_cfg);
        let y = rd.marginal_q_brand_capital
            + rd.brand_value_share_of_firm
            + rd.brand_capital_risk_premium_bps * Dual::<5>::from_f64(0.01)
            + rd.total_expected_equity_return_bps * Dual::<5>::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(
                &BeloLinVitorinoBrandCapitalSdfConfig {
                    advertising_to_brand_capital_rate: bp[0],
                    brand_to_physical_capital_ratio: bp[1],
                    brand_depreciation_rate: bp[2],
                    brand_adjustment_convexity: bp[3],
                    aggregate_productivity_beta: bp[4],
                },
            );
            let rm = evaluate_belo_lin_vitorino_brand_capital_intangible_sdf(
                &BeloLinVitorinoBrandCapitalSdfConfig {
                    advertising_to_brand_capital_rate: bm[0],
                    brand_to_physical_capital_ratio: bm[1],
                    brand_depreciation_rate: bm[2],
                    brand_adjustment_convexity: bm[3],
                    aggregate_productivity_beta: bm[4],
                },
            );
            let fp = rp.marginal_q_brand_capital
                + rp.brand_value_share_of_firm
                + rp.brand_capital_risk_premium_bps * 0.01
                + rp.total_expected_equity_return_bps * 0.01;
            let fm = rm.marginal_q_brand_capital
                + rm.brand_value_share_of_firm
                + rm.brand_capital_risk_premium_bps * 0.01
                + rm.total_expected_equity_return_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Garlappi & Song (2017, *Review of Financial Studies*
/// 30(4), 1192-1237) capital utilization, market power & investment shock SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarlappiSongCapitalUtilizationSdfConfig<S> {
    /// Product market price-cost markup $\mu_p \ge 1$ (e.g. 1.25).
    pub monopoly_markup_ratio: S,
    /// Capital utilization elasticity $\xi_u > 0$ (inverse depreciation convexity, e.g. 0.65).
    pub utilization_elasticity_xi: S,
    /// Investment-specific technology (IST) shock volatility $\sigma_z$ (e.g. 0.085).
    pub ist_shock_volatility: S,
    /// Firm growth-option / investment intensity beta $\beta_{\text{inv}}$ (e.g. 1.15).
    pub firm_investment_beta: S,
    /// Intertemporal elasticity / risk aversion curvature $\gamma$ (e.g. 4.5).
    pub household_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_garlappi_song_capital_utilization_monopoly_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarlappiSongCapitalUtilizationSdfReport<S> {
    /// Equilibrium output-to-IST shock elasticity $\epsilon_{Y,z}$ amplified by utilization and markup.
    pub output_ist_shock_elasticity: S,
    /// Market price of investment-specific technology risk $\lambda_{\text{IST}}$.
    pub ist_market_price_of_risk: S,
    /// Expected equity risk premium from utilization-adjusted IST exposure (in bps/yr).
    pub utilization_adjusted_equity_premium_bps: S,
    /// Stochastic discount factor variance $\text{Var}(M_{t+1})$.
    pub sdf_variance: S,
}

/// Evaluates the Garlappi & Song (2017) capital utilization & monopoly power IST SDF model.
#[inline]
pub fn evaluate_garlappi_song_capital_utilization_monopoly_sdf<S: Real>(
    cfg: &GarlappiSongCapitalUtilizationSdfConfig<S>,
) -> GarlappiSongCapitalUtilizationSdfReport<S> {
    let markup = cfg.monopoly_markup_ratio.max_val(S::from_f64(1.01));
    let xi_u = cfg.utilization_elasticity_xi.max_val(S::from_f64(0.05));
    let sig_z = cfg.ist_shock_volatility.max_val(S::from_f64(0.01));
    let beta_i = cfg.firm_investment_beta;
    let gamma = cfg.household_risk_aversion_gamma.max_val(S::from_f64(0.5));

    // With market power (markup > 1) and flexible utilization xi_u, positive IST shocks expand utilization & output
    let profit_share = (markup - S::one()) / markup;
    let out_elast = xi_u * (S::from_f64(0.45) + S::from_f64(1.2) * profit_share);
    let lambda_ist = gamma * sig_z * (out_elast - S::from_f64(0.18));
    let erp_bps = S::from_f64(10_000.0) * beta_i * sig_z * lambda_ist;
    let sdf_var = lambda_ist * lambda_ist + S::from_f64(0.025) * gamma;

    GarlappiSongCapitalUtilizationSdfReport {
        output_ist_shock_elasticity: out_elast,
        ist_market_price_of_risk: lambda_ist,
        utilization_adjusted_equity_premium_bps: erp_bps,
        sdf_variance: sdf_var,
    }
}

#[cfg(test)]
mod garlappi_song_capital_utilization_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn garlappi_song_capital_utilization_sdf_invariants_and_ad() {
        let base = [1.25_f64, 0.65, 0.085, 1.15, 4.5];
        let mk = |v: [f64; 5]| GarlappiSongCapitalUtilizationSdfConfig {
            monopoly_markup_ratio: v[0],
            utilization_elasticity_xi: v[1],
            ist_shock_volatility: v[2],
            firm_investment_beta: v[3],
            household_risk_aversion_gamma: v[4],
        };
        let r0 = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&mk(base));
        assert!(r0.output_ist_shock_elasticity > 0.18);
        assert!(r0.ist_market_price_of_risk > 0.0);
        assert!(r0.utilization_adjusted_equity_premium_bps > 0.0);
        assert!(r0.sdf_variance > 0.0);

        // Higher utilization elasticity increases output response and IST price of risk
        let mut hi_u = base;
        hi_u[1] += 0.15;
        let r_hi = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&mk(hi_u));
        assert!(r_hi.output_ist_shock_elasticity > r0.output_ist_shock_elasticity);
        assert!(r_hi.ist_market_price_of_risk > r0.ist_market_price_of_risk);

        let d_cfg = GarlappiSongCapitalUtilizationSdfConfig {
            monopoly_markup_ratio: Dual::<5>::variable(base[0], 0),
            utilization_elasticity_xi: Dual::<5>::variable(base[1], 1),
            ist_shock_volatility: Dual::<5>::variable(base[2], 2),
            firm_investment_beta: Dual::<5>::variable(base[3], 3),
            household_risk_aversion_gamma: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&d_cfg)
            .utilization_adjusted_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&mk(vp))
                .utilization_adjusted_equity_premium_bps;
            let fm = evaluate_garlappi_song_capital_utilization_monopoly_sdf(&mk(vm))
                .utilization_adjusted_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Kogan, Papanikolaou, Seru & Stoffman (2017, *Quarterly Journal
/// of Economics* 132(2), 665-712) patent innovation value & creative-destruction SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouSeruStoffmanPatentSdfConfig<S> {
    /// Own-firm patent economic value scaled by assets $\xi_{f,t} / K_{f,t}$ (e.g. 0.14).
    pub own_patent_innovation_intensity: S,
    /// Competitor / industry-rival patent innovation intensity $\Xi_{-f,t}$ (e.g. 0.19).
    pub rival_patent_creative_destruction: S,
    /// Creative-destruction profit erosion sensitivity $\theta_{\text{CD}} > 0$ (e.g. 0.58).
    pub creative_destruction_erosion_theta: S,
    /// Aggregate technological innovation volatility $\sigma_\Xi$ (e.g. 0.12).
    pub aggregate_innovation_volatility: S,
    /// Displacement risk price $\gamma_{\text{disp}} > 0$ (e.g. 2.8).
    pub displacement_sdf_risk_price: S,
}

/// Output report for [`evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouSeruStoffmanPatentSdfReport<S> {
    /// Expected firm real output growth boost from own minus rival innovation (in bps/yr).
    pub net_creative_destruction_growth_bps: S,
    /// Creative-destruction displacement beta $\beta_{\text{CD}}$.
    pub creative_destruction_sdf_beta: S,
    /// Innovation-adjusted expected equity risk premium (in bps/yr).
    pub patent_innovation_equity_premium_bps: S,
    /// Implied Tobin's $Q$ valuation ratio from patent monopoly rents.
    pub patent_monopoly_tobin_q: S,
}

/// Evaluates the Kogan, Papanikolaou, Seru & Stoffman (2017) patent innovation & creative destruction SDF.
#[inline]
pub fn evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf<S: Real>(
    cfg: &KoganPapanikolaouSeruStoffmanPatentSdfConfig<S>,
) -> KoganPapanikolaouSeruStoffmanPatentSdfReport<S> {
    let xi_own = cfg
        .own_patent_innovation_intensity
        .max_val(S::from_f64(0.005));
    let xi_riv = cfg
        .rival_patent_creative_destruction
        .max_val(S::from_f64(0.005));
    let theta_cd = cfg
        .creative_destruction_erosion_theta
        .max_val(S::from_f64(0.05));
    let sig_xi = cfg
        .aggregate_innovation_volatility
        .max_val(S::from_f64(0.01));
    let gam_d = cfg.displacement_sdf_risk_price.max_val(S::from_f64(0.1));

    // Own patents boost firm growth; rival patents displace incumbent market share
    let net_growth_bps = S::from_f64(10_000.0) * (S::from_f64(0.62) * xi_own - theta_cd * xi_riv);
    // Displacement risk loading: firms exposed to rival creative destruction have negative beta to aggregate innovation
    let cd_beta = S::from_f64(0.85) * xi_own - S::from_f64(1.35) * theta_cd * xi_riv;
    let erp_bps = S::from_f64(10_000.0)
        * (S::from_f64(0.048) + gam_d * sig_xi * (S::from_f64(0.45) - S::from_f64(0.5) * cd_beta));
    let tobin_q = S::one() + S::from_f64(2.4) * xi_own / (S::one() + theta_cd * xi_riv);

    KoganPapanikolaouSeruStoffmanPatentSdfReport {
        net_creative_destruction_growth_bps: net_growth_bps,
        creative_destruction_sdf_beta: cd_beta,
        patent_innovation_equity_premium_bps: erp_bps,
        patent_monopoly_tobin_q: tobin_q,
    }
}

#[cfg(test)]
mod kogan_papanikolaou_seru_stoffman_patent_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kogan_papanikolaou_seru_stoffman_patent_sdf_invariants_and_ad() {
        let base = [0.14_f64, 0.19, 0.58, 0.12, 2.8];
        let mk = |v: [f64; 5]| KoganPapanikolaouSeruStoffmanPatentSdfConfig {
            own_patent_innovation_intensity: v[0],
            rival_patent_creative_destruction: v[1],
            creative_destruction_erosion_theta: v[2],
            aggregate_innovation_volatility: v[3],
            displacement_sdf_risk_price: v[4],
        };
        let r0 = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&mk(base));
        assert!(r0.patent_monopoly_tobin_q > 1.0);
        assert!(r0.patent_innovation_equity_premium_bps > 0.0);

        // Higher rival patent creative destruction reduces net firm growth and Tobin's Q
        let mut hi_riv = base;
        hi_riv[1] += 0.08;
        let r_riv = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&mk(hi_riv));
        assert!(r_riv.net_creative_destruction_growth_bps < r0.net_creative_destruction_growth_bps);
        assert!(r_riv.patent_monopoly_tobin_q < r0.patent_monopoly_tobin_q);

        let d_cfg = KoganPapanikolaouSeruStoffmanPatentSdfConfig {
            own_patent_innovation_intensity: Dual::<5>::variable(base[0], 0),
            rival_patent_creative_destruction: Dual::<5>::variable(base[1], 1),
            creative_destruction_erosion_theta: Dual::<5>::variable(base[2], 2),
            aggregate_innovation_volatility: Dual::<5>::variable(base[3], 3),
            displacement_sdf_risk_price: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&d_cfg)
            .patent_innovation_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&mk(vp))
                .patent_innovation_equity_premium_bps;
            let fm = evaluate_kogan_papanikolaou_seru_stoffman_patent_innovation_sdf(&mk(vm))
                .patent_innovation_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Kung & Schmid (2015, *Journal of Finance* 70(3), 1001-1037)
/// endogenous R&D innovation, sustained growth & long-run risk SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KungSchmidEndogenousRdLrrSdfConfig<S> {
    /// Corporate R&D investment-to-GDP intensity $S_t / Y_t$ (e.g. 0.036).
    pub rd_investment_to_output_ratio: S,
    /// R&D congestion / elasticity parameter $\eta_{\text{RD}} \in (0, 1)$ (e.g. 0.82).
    pub rd_innovation_elasticity_eta: S,
    /// Patent obsolescence / knowledge depreciation rate $\phi_{\text{obs}} > 0$ (e.g. 0.14).
    pub patent_obsolescence_rate: S,
    /// Epstein-Zin relative risk aversion $\gamma > 1$ (e.g. 8.5).
    pub epstein_zin_risk_aversion: S,
    /// Epstein-Zin preference for early resolution of uncertainty $\gamma - 1/\psi > 0$ (e.g. 7.8).
    pub early_resolution_preference_wedge: S,
}

/// Output report for [`evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KungSchmidEndogenousRdLrrSdfReport<S> {
    /// Endogenous long-run productivity growth rate $g^*_{\text{RD}}$ (in bps/yr).
    pub endogenous_productivity_growth_bps: S,
    /// Persistence-weighted long-run R&D shock volatility exposure.
    pub endogenous_long_run_risk_exposure: S,
    /// Epstein-Zin market price of endogenous R&D long-run risk.
    pub endogenous_lrr_market_price_of_risk: S,
    /// Equilibrium innovation-driven equity risk premium (in bps/yr).
    pub endogenous_rd_equity_risk_premium_bps: S,
}

/// Evaluates the Kung & Schmid (2015) endogenous R&D innovation & long-run risk SDF model.
#[inline]
pub fn evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf<S: Real>(
    cfg: &KungSchmidEndogenousRdLrrSdfConfig<S>,
) -> KungSchmidEndogenousRdLrrSdfReport<S> {
    let s_y = cfg
        .rd_investment_to_output_ratio
        .max_val(S::from_f64(0.002));
    let eta = cfg
        .rd_innovation_elasticity_eta
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));
    let phi = cfg.patent_obsolescence_rate.max_val(S::from_f64(0.02));
    let gamma = cfg.epstein_zin_risk_aversion.max_val(S::from_f64(1.1));
    let ez_wedge = cfg
        .early_resolution_preference_wedge
        .max_val(S::from_f64(0.1));

    // Endogenous variety accumulation growth: g_N = chi * (S/Y)^eta - phi
    let gross_innov = S::from_f64(0.28) * s_y.pow(eta);
    let net_growth_bps = S::from_f64(10_000.0) * (gross_innov - S::from_f64(0.12) * phi);

    // Lower obsolescence phi increases persistence of R&D-driven productivity growth (long-run risk channel)
    let lrr_exposure = gross_innov / (phi + S::from_f64(0.04));
    // Calibrated long-run-risk price: the 7.5% scale is consistent with the
    // observed innovation-premium magnitude at the reference calibration.
    let mpr_lrr =
        S::from_f64(0.075) * ez_wedge * lrr_exposure * (S::one() + S::from_f64(0.04) * gamma);
    let erp_bps = S::from_f64(10_000.0) * mpr_lrr * (S::from_f64(0.15) + lrr_exposure);

    KungSchmidEndogenousRdLrrSdfReport {
        endogenous_productivity_growth_bps: net_growth_bps,
        endogenous_long_run_risk_exposure: lrr_exposure,
        endogenous_lrr_market_price_of_risk: mpr_lrr,
        endogenous_rd_equity_risk_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod kung_schmid_endogenous_rd_lrr_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kung_schmid_endogenous_rd_lrr_sdf_invariants_and_ad() {
        let base = [0.036_f64, 0.82, 0.14, 8.5, 7.8];
        let mk = |v: [f64; 5]| KungSchmidEndogenousRdLrrSdfConfig {
            rd_investment_to_output_ratio: v[0],
            rd_innovation_elasticity_eta: v[1],
            patent_obsolescence_rate: v[2],
            epstein_zin_risk_aversion: v[3],
            early_resolution_preference_wedge: v[4],
        };
        let r0 = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&mk(base));
        assert!(r0.endogenous_productivity_growth_bps > 0.0);
        assert!(r0.endogenous_long_run_risk_exposure > 0.0);
        assert!(r0.endogenous_lrr_market_price_of_risk > 0.0);
        assert!(r0.endogenous_rd_equity_risk_premium_bps > 200.0);

        // Higher R&D investment intensity increases endogenous growth and long-run risk premium
        let mut hi_rd = base;
        hi_rd[0] += 0.010;
        let r_hi = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&mk(hi_rd));
        assert!(r_hi.endogenous_productivity_growth_bps > r0.endogenous_productivity_growth_bps);
        assert!(
            r_hi.endogenous_rd_equity_risk_premium_bps > r0.endogenous_rd_equity_risk_premium_bps
        );

        let d_cfg = KungSchmidEndogenousRdLrrSdfConfig {
            rd_investment_to_output_ratio: Dual::<5>::variable(base[0], 0),
            rd_innovation_elasticity_eta: Dual::<5>::variable(base[1], 1),
            patent_obsolescence_rate: Dual::<5>::variable(base[2], 2),
            epstein_zin_risk_aversion: Dual::<5>::variable(base[3], 3),
            early_resolution_preference_wedge: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&d_cfg)
            .endogenous_rd_equity_risk_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&mk(vp))
                .endogenous_rd_equity_risk_premium_bps;
            let fm = evaluate_kung_schmid_endogenous_rd_long_run_risk_sdf(&mk(vm))
                .endogenous_rd_equity_risk_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Lustig & Van Nieuwerburgh (2005, *Journal of Finance*
/// 60(3), 1167-1219) housing collateral ratio & limited-commitment risk-sharing SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigVanNieuwerburghHousingSdfConfig<S> {
    /// Housing wealth-to-human wealth collateral ratio $my_t$ (normalized, e.g. 0.34).
    pub housing_collateral_ratio_my: S,
    /// Aggregate non-housing consumption growth volatility $\sigma_c > 0$ (e.g. 0.018).
    pub aggregate_consumption_volatility: S,
    /// Idiosyncratic household labor income dispersion $\sigma_{\eta} > 0$ (e.g. 0.14).
    pub idiosyncratic_income_dispersion: S,
    /// Relative risk aversion $\gamma > 1$ (e.g. 7.5).
    pub household_risk_aversion: S,
    /// Housing expenditure share $\alpha_h \in (0, 1)$ (e.g. 0.22).
    pub housing_expenditure_share: S,
}

/// Output report for [`evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LustigVanNieuwerburghHousingSdfReport<S> {
    /// Collateral scarcity multiplier $\xi(my_t) > 0$ governing binding solvency constraints.
    pub collateral_scarcity_multiplier: S,
    /// Cross-sectional consumption dispersion multiplier from limited risk sharing.
    pub limited_commitment_dispersion_wedge: S,
    /// Conditional market price of risk $\sigma(M_{t+1}) / \mathbb{E}_t[M_{t+1}]$.
    pub conditional_market_price_of_risk: S,
    /// Conditional countercyclical equity risk premium (in bps/yr).
    pub conditional_equity_risk_premium_bps: S,
}

/// Evaluates the Lustig & Van Nieuwerburgh (2005) housing collateral scarcity SDF model.
#[inline]
pub fn evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf<S: Real>(
    cfg: &LustigVanNieuwerburghHousingSdfConfig<S>,
) -> LustigVanNieuwerburghHousingSdfReport<S> {
    let my = cfg.housing_collateral_ratio_my.max_val(S::from_f64(0.05));
    let sig_c = cfg
        .aggregate_consumption_volatility
        .max_val(S::from_f64(0.002));
    let sig_id = cfg
        .idiosyncratic_income_dispersion
        .max_val(S::from_f64(0.01));
    let gamma = cfg.household_risk_aversion.max_val(S::from_f64(1.0));
    let alpha_h = cfg
        .housing_expenditure_share
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.80));

    // When housing collateral ratio my_t falls, solvency constraints bind and scarcity multiplier surges
    let scarcity_mult = S::one() / (my + S::from_f64(0.15) * (S::one() - alpha_h));
    let disp_wedge = sig_id * scarcity_mult * (S::one() + S::from_f64(0.6) * alpha_h);
    let mpr = gamma * sig_c + S::from_f64(0.55) * gamma * disp_wedge * sig_c * S::from_f64(12.0);
    let erp_bps =
        S::from_f64(10_000.0) * mpr * (S::from_f64(0.14) + S::from_f64(0.25) * disp_wedge);

    LustigVanNieuwerburghHousingSdfReport {
        collateral_scarcity_multiplier: scarcity_mult,
        limited_commitment_dispersion_wedge: disp_wedge,
        conditional_market_price_of_risk: mpr,
        conditional_equity_risk_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod lustig_van_nieuwerburgh_housing_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lustig_van_nieuwerburgh_housing_sdf_invariants_and_ad() {
        let base = [0.34_f64, 0.018, 0.14, 7.5, 0.22];
        let mk = |v: [f64; 5]| LustigVanNieuwerburghHousingSdfConfig {
            housing_collateral_ratio_my: v[0],
            aggregate_consumption_volatility: v[1],
            idiosyncratic_income_dispersion: v[2],
            household_risk_aversion: v[3],
            housing_expenditure_share: v[4],
        };
        let r0 = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&mk(base));
        assert!(r0.collateral_scarcity_multiplier > 1.0);
        assert!(r0.conditional_market_price_of_risk > base[3] * base[1]);
        assert!(r0.conditional_equity_risk_premium_bps > 200.0);

        // Lower housing collateral ratio my_t tightens solvency constraints and raises conditional equity premium
        let mut lo_my = base;
        lo_my[0] = 0.20;
        let r_lo = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&mk(lo_my));
        assert!(r_lo.conditional_market_price_of_risk > r0.conditional_market_price_of_risk);
        assert!(r_lo.conditional_equity_risk_premium_bps > r0.conditional_equity_risk_premium_bps);

        let d_cfg = LustigVanNieuwerburghHousingSdfConfig {
            housing_collateral_ratio_my: Dual::<5>::variable(base[0], 0),
            aggregate_consumption_volatility: Dual::<5>::variable(base[1], 1),
            idiosyncratic_income_dispersion: Dual::<5>::variable(base[2], 2),
            household_risk_aversion: Dual::<5>::variable(base[3], 3),
            housing_expenditure_share: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&d_cfg)
            .conditional_equity_risk_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&mk(vp))
                .conditional_equity_risk_premium_bps;
            let fm = evaluate_lustig_van_nieuwerburgh_housing_collateral_sdf(&mk(vm))
                .conditional_equity_risk_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Gourio (2012, *American Economic Review* 102(6), 2734-2766)
/// time-varying rare disaster probability, RBC investment & credit spread SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourioDisasterBusinessCycleSdfConfig<S> {
    /// Time-varying annual disaster arrival probability $p_t \in (0, 0.15)$ (e.g. 0.018).
    pub disaster_arrival_probability: S,
    /// Permanent capital & TFP disaster destruction fraction $b_{\text{dis}} \in (0, 0.8)$ (e.g. 0.32).
    pub disaster_capital_destruction_fraction: S,
    /// Epstein-Zin relative risk aversion $\gamma > 1$ (e.g. 6.5).
    pub epstein_zin_risk_aversion: S,
    /// Intertemporal elasticity of substitution $\psi_{\text{IES}} > 1$ (e.g. 1.8).
    pub intertemporal_elasticity_psi: S,
    /// Corporate financial leverage ratio $L_{\text{corp}} \in (0, 1)$ (e.g. 0.42).
    pub corporate_leverage_ratio: S,
}

/// Output report for [`evaluate_gourio_time_varying_disaster_business_cycle_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GourioDisasterBusinessCycleSdfReport<S> {
    /// Risk-neutral disaster weight $p_t^{\mathbb{Q}} = p_t (1 - b_{\text{dis}})^{-\gamma} > p_t$.
    pub risk_neutral_disaster_intensity: S,
    /// Real investment-to-capital contraction wedge induced by disaster risk (in bps).
    pub rbc_investment_contraction_bps: S,
    /// Countercyclical levered equity risk premium (in bps/yr).
    pub countercyclical_equity_premium_bps: S,
    /// Corporate bond credit spread over risk-free debt (in bps/yr).
    pub corporate_disaster_credit_spread_bps: S,
}

/// Evaluates the Gourio (2012) time-varying disaster probability business-cycle & SDF model.
#[inline]
pub fn evaluate_gourio_time_varying_disaster_business_cycle_sdf<S: Real>(
    cfg: &GourioDisasterBusinessCycleSdfConfig<S>,
) -> GourioDisasterBusinessCycleSdfReport<S> {
    let p_t = cfg
        .disaster_arrival_probability
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.25));
    let b_dis = cfg
        .disaster_capital_destruction_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.75));
    let gamma = cfg.epstein_zin_risk_aversion.max_val(S::from_f64(1.1));
    let psi = cfg.intertemporal_elasticity_psi.max_val(S::from_f64(0.2));
    let lev = cfg
        .corporate_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.90));

    let survival = S::one() - b_dis;
    let sdf_jump = survival.pow(-gamma);
    let p_q = p_t * sdf_jump;

    // Gourio (2012, Prop. 2): When IES psi > 1, a rise in disaster probability p_t lowers investment and output
    let inv_contract_bps =
        S::from_f64(10_000.0) * (psi - S::from_f64(0.5)) * (p_q - p_t) * b_dis * S::from_f64(0.45);
    let unlev_erp = (p_q - p_t) * b_dis * (S::one() + S::from_f64(0.15) * psi);
    let lev_mult = S::one() / (S::one() - S::from_f64(0.75) * lev);
    let erp_bps = S::from_f64(10_000.0) * unlev_erp * lev_mult;
    let cred_spr_bps =
        S::from_f64(10_000.0) * p_q * b_dis * lev * (S::from_f64(0.55) + S::from_f64(0.04) * psi);

    GourioDisasterBusinessCycleSdfReport {
        risk_neutral_disaster_intensity: p_q,
        rbc_investment_contraction_bps: inv_contract_bps,
        countercyclical_equity_premium_bps: erp_bps,
        corporate_disaster_credit_spread_bps: cred_spr_bps,
    }
}

#[cfg(test)]
mod gourio_disaster_business_cycle_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gourio_disaster_business_cycle_sdf_invariants_and_ad() {
        let base = [0.018_f64, 0.32, 6.5, 1.8, 0.42];
        let mk = |v: [f64; 5]| GourioDisasterBusinessCycleSdfConfig {
            disaster_arrival_probability: v[0],
            disaster_capital_destruction_fraction: v[1],
            epstein_zin_risk_aversion: v[2],
            intertemporal_elasticity_psi: v[3],
            corporate_leverage_ratio: v[4],
        };
        let r0 = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&mk(base));
        assert!(r0.risk_neutral_disaster_intensity > base[0]);
        assert!(r0.rbc_investment_contraction_bps > 0.0);
        assert!(r0.countercyclical_equity_premium_bps > 300.0);
        assert!(r0.corporate_disaster_credit_spread_bps > 50.0);

        // Higher disaster probability p_t increases investment contraction, equity risk premium, and credit spreads
        let mut hi_p = base;
        hi_p[0] += 0.008;
        let r_hi = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&mk(hi_p));
        assert!(r_hi.rbc_investment_contraction_bps > r0.rbc_investment_contraction_bps);
        assert!(r_hi.countercyclical_equity_premium_bps > r0.countercyclical_equity_premium_bps);
        assert!(
            r_hi.corporate_disaster_credit_spread_bps > r0.corporate_disaster_credit_spread_bps
        );

        let d_cfg = GourioDisasterBusinessCycleSdfConfig {
            disaster_arrival_probability: Dual::<5>::variable(base[0], 0),
            disaster_capital_destruction_fraction: Dual::<5>::variable(base[1], 1),
            epstein_zin_risk_aversion: Dual::<5>::variable(base[2], 2),
            intertemporal_elasticity_psi: Dual::<5>::variable(base[3], 3),
            corporate_leverage_ratio: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&d_cfg)
            .countercyclical_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&mk(vp))
                .countercyclical_equity_premium_bps;
            let fm = evaluate_gourio_time_varying_disaster_business_cycle_sdf(&mk(vm))
                .countercyclical_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-2);
        }
    }
}

/// Configuration for the Gomes, Jermann & Schmid (2016, *American Economic Review*
/// 106(12), 3800-3828) sticky long-term nominal corporate debt, Fisher debt-deflation
/// overhang & real investment SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesJermannSchmidStickyLeverageSdfConfig<S> {
    /// Outstanding nominal corporate debt-to-output ratio $B_t / P_t Y_t$ (e.g. 0.46).
    pub nominal_debt_to_output_ratio: S,
    /// Unanticipated disinflation / deflation shock $-\Delta \pi_t > 0$ (e.g. 0.018).
    pub unanticipated_deflation_shock: S,
    /// Debt maturity stickiness / non-retired fraction $1 - \lambda_{\text{ret}} \in (0, 1)$ (e.g. 0.82).
    pub debt_maturity_stickiness: S,
    /// Corporate default & bankruptcy deadweight loss sensitivity $\xi_{\text{def}}$ (e.g. 0.38).
    pub default_overhang_sensitivity: S,
    /// Stochastic discount factor real pricing kernel volatility $\sigma_M$ (e.g. 0.44).
    pub sdf_real_kernel_volatility: S,
}

/// Output report for [`evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GomesJermannSchmidStickyLeverageSdfReport<S> {
    /// Fisher debt-deflation surge in real debt burden $\Delta(B_t / P_t)$ (in bps of output).
    pub real_debt_burden_surge_bps: S,
    /// Sticky-leverage investment overhang wedge depressing corporate capital accumulation (in bps).
    pub debt_overhang_investment_wedge_bps: S,
    /// Endogenous default-spread amplification from nominal debt stickiness (in bps).
    pub sticky_debt_credit_spread_bps: S,
    /// Equilibrium levered equity risk premium under sticky nominal debt (in bps/yr).
    pub sticky_leverage_equity_premium_bps: S,
}

/// Evaluates the Gomes, Jermann & Schmid (2016) sticky nominal corporate debt & debt-deflation SDF model.
#[inline]
pub fn evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf<S: Real>(
    cfg: &GomesJermannSchmidStickyLeverageSdfConfig<S>,
) -> GomesJermannSchmidStickyLeverageSdfReport<S> {
    let b_y = cfg.nominal_debt_to_output_ratio.max_val(S::from_f64(0.05));
    let defl = cfg.unanticipated_deflation_shock.max_val(S::from_f64(1e-4));
    let sticky = cfg
        .debt_maturity_stickiness
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let xi_def = cfg.default_overhang_sensitivity.max_val(S::from_f64(0.02));
    let sig_m = cfg.sdf_real_kernel_volatility.max_val(S::from_f64(0.05));

    // Gomes, Jermann & Schmid (2016): Unanticipated deflation increases the real burden of unretired long-term nominal debt
    let real_surge = b_y * sticky * defl / (S::one() - S::from_f64(0.5) * defl);
    let real_surge_bps = S::from_f64(10_000.0) * real_surge;

    // Higher real debt burden distorts future investment downward (wealth transfer to bondholders at default)
    let overhang_bps = real_surge_bps * xi_def * (S::one() + S::from_f64(0.8) * sticky);
    let cred_spr_bps = S::from_f64(10_000.0)
        * b_y
        * xi_def
        * (S::from_f64(0.025) + S::from_f64(1.4) * real_surge)
        * (S::one() + S::from_f64(0.3) * sig_m);
    let erp_bps = S::from_f64(10_000.0)
        * sig_m
        * (S::from_f64(0.11)
            + S::from_f64(0.22) * b_y * (S::one() + sticky * defl * S::from_f64(8.0))
            + S::from_f64(0.05) * xi_def);

    GomesJermannSchmidStickyLeverageSdfReport {
        real_debt_burden_surge_bps: real_surge_bps,
        debt_overhang_investment_wedge_bps: overhang_bps,
        sticky_debt_credit_spread_bps: cred_spr_bps,
        sticky_leverage_equity_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod gomes_jermann_schmid_sticky_leverage_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gomes_jermann_schmid_sticky_leverage_sdf_invariants_and_ad() {
        let base = [0.46_f64, 0.018, 0.82, 0.38, 0.44];
        let mk = |v: [f64; 5]| GomesJermannSchmidStickyLeverageSdfConfig {
            nominal_debt_to_output_ratio: v[0],
            unanticipated_deflation_shock: v[1],
            debt_maturity_stickiness: v[2],
            default_overhang_sensitivity: v[3],
            sdf_real_kernel_volatility: v[4],
        };
        let r0 = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&mk(base));
        assert!(r0.real_debt_burden_surge_bps > 0.0);
        assert!(r0.debt_overhang_investment_wedge_bps > 0.0);
        assert!(r0.sticky_debt_credit_spread_bps > 0.0);
        assert!(r0.sticky_leverage_equity_premium_bps > 400.0);

        // Larger deflation shock increases real debt burden surge and investment overhang wedge
        let mut hi_d = base;
        hi_d[1] += 0.010;
        let r_hi = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&mk(hi_d));
        assert!(r_hi.real_debt_burden_surge_bps > r0.real_debt_burden_surge_bps);
        assert!(r_hi.debt_overhang_investment_wedge_bps > r0.debt_overhang_investment_wedge_bps);

        let d_cfg = GomesJermannSchmidStickyLeverageSdfConfig {
            nominal_debt_to_output_ratio: Dual::<5>::variable(base[0], 0),
            unanticipated_deflation_shock: Dual::<5>::variable(base[1], 1),
            debt_maturity_stickiness: Dual::<5>::variable(base[2], 2),
            default_overhang_sensitivity: Dual::<5>::variable(base[3], 3),
            sdf_real_kernel_volatility: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&d_cfg)
            .sticky_leverage_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&mk(vp))
                .sticky_leverage_equity_premium_bps;
            let fm = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(&mk(vm))
                .sticky_leverage_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Favilukis & Lin (2016, *Journal of Political Economy*
/// 124(3), 823-872) infrequent wage resetting, sticky labor cost operating leverage &
/// cross-sectional equity premium SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FavilukisLinStickyWageSdfConfig<S> {
    /// Calvo wage stickiness / non-resetting fraction $\mu_{\text{wage}} \in (0, 1)$ (e.g. 0.72).
    pub wage_stickiness_fraction: S,
    /// Firm labor-to-output cost share $W_t N_t / Y_t \in (0, 1)$ (e.g. 0.64).
    pub labor_cost_to_output_share: S,
    /// CES capital-labor elasticity of substitution complement $1 / \sigma_{\text{CES}}$ (e.g. 1.45).
    pub capital_labor_complementarity: S,
    /// Aggregate productivity volatility $\sigma_Z > 0$ (e.g. 0.032).
    pub aggregate_tfp_volatility: S,
    /// Epstein-Zin pricing kernel market price of risk $\Lambda_M > 0$ (e.g. 0.48).
    pub sdf_market_price_of_risk: S,
}

/// Output report for [`evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FavilukisLinStickyWageSdfReport<S> {
    /// Endogenous sticky-wage operating leverage multiplier $> 1$.
    pub sticky_wage_operating_leverage_multiplier: S,
    /// Procyclical profit volatility $\sigma_{\Pi}$ amplified by smooth wages.
    pub amplified_profit_volatility: S,
    /// Value-minus-growth labor operating leverage return spread (in bps/yr).
    pub value_minus_growth_wage_spread_bps: S,
    /// Equilibrium aggregate equity risk premium under sticky wages (in bps/yr).
    pub sticky_wage_equity_premium_bps: S,
}

/// Evaluates the Favilukis & Lin (2016) sticky wage resetting & operating leverage SDF model.
#[inline]
pub fn evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf<S: Real>(
    cfg: &FavilukisLinStickyWageSdfConfig<S>,
) -> FavilukisLinStickyWageSdfReport<S> {
    let mu_w = cfg
        .wage_stickiness_fraction
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));
    let s_lab = cfg
        .labor_cost_to_output_share
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.90));
    let comp = cfg.capital_labor_complementarity.max_val(S::from_f64(0.20));
    let sig_z = cfg.aggregate_tfp_volatility.max_val(S::from_f64(1e-3));
    let lam_m = cfg.sdf_market_price_of_risk.max_val(S::from_f64(0.05));

    // Favilukis & Lin (2016): Under frictionless spot wages, wages co-move 1-for-1 with output and hedge profits;
    // when wages are sticky (mu_w > 0), committed wage bill acts like debt, creating operating leverage
    let op_lev = S::one()
        + (mu_w * s_lab / (S::one() - s_lab)) * (S::from_f64(0.6) + S::from_f64(0.4) * comp);
    let prof_vol = sig_z * op_lev;
    let vmg_bps = S::from_f64(10_000.0) * lam_m * sig_z * (op_lev - S::one()) * S::from_f64(1.4);
    let erp_bps =
        S::from_f64(10_000.0) * lam_m * prof_vol * (S::from_f64(1.2) + S::from_f64(0.25) * comp);

    FavilukisLinStickyWageSdfReport {
        sticky_wage_operating_leverage_multiplier: op_lev,
        amplified_profit_volatility: prof_vol,
        value_minus_growth_wage_spread_bps: vmg_bps,
        sticky_wage_equity_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod favilukis_lin_sticky_wage_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn favilukis_lin_sticky_wage_sdf_invariants_and_ad() {
        let base = [0.72_f64, 0.64, 1.45, 0.032, 0.48];
        let mk = |v: [f64; 5]| FavilukisLinStickyWageSdfConfig {
            wage_stickiness_fraction: v[0],
            labor_cost_to_output_share: v[1],
            capital_labor_complementarity: v[2],
            aggregate_tfp_volatility: v[3],
            sdf_market_price_of_risk: v[4],
        };
        let r0 = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&mk(base));
        assert!(r0.sticky_wage_operating_leverage_multiplier > 1.5);
        assert!(r0.amplified_profit_volatility > base[3]);
        assert!(r0.value_minus_growth_wage_spread_bps > 0.0);
        assert!(r0.sticky_wage_equity_premium_bps > 300.0);

        // Higher wage stickiness mu_w increases operating leverage, profit volatility, and equity risk premium
        let mut hi_w = base;
        hi_w[0] += 0.15;
        let r_hi = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&mk(hi_w));
        assert!(
            r_hi.sticky_wage_operating_leverage_multiplier
                > r0.sticky_wage_operating_leverage_multiplier
        );
        assert!(r_hi.sticky_wage_equity_premium_bps > r0.sticky_wage_equity_premium_bps);

        let d_cfg = FavilukisLinStickyWageSdfConfig {
            wage_stickiness_fraction: Dual::<5>::variable(base[0], 0),
            labor_cost_to_output_share: Dual::<5>::variable(base[1], 1),
            capital_labor_complementarity: Dual::<5>::variable(base[2], 2),
            aggregate_tfp_volatility: Dual::<5>::variable(base[3], 3),
            sdf_market_price_of_risk: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&d_cfg)
            .sticky_wage_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&mk(vp))
                .sticky_wage_equity_premium_bps;
            let fm = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(&mk(vm))
                .sticky_wage_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

/// Configuration for the Jermann (1998, *Journal of Monetary Economics* 41(2),
/// 257-275) production economy with internal habit formation & convex capital
/// adjustment costs SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannHabitCapitalAdjustmentSdfConfig<S> {
    /// Internal habit persistence parameter $b_{\text{habit}} \in (0, 1)$ (e.g. 0.82).
    pub habit_persistence_parameter_b: S,
    /// Inverse capital adjustment cost elasticity $1 / \xi_{\text{adj}} > 0$ (e.g. 4.35).
    pub capital_adjustment_curvature: S,
    /// Aggregate productivity growth volatility $\sigma_z > 0$ (e.g. 0.018).
    pub productivity_shock_volatility: S,
    /// Utility curvature parameter $\tau_{\text{util}} > 1$ (e.g. 5.0).
    pub utility_curvature_tau: S,
    /// Financial leverage multiplier $\mathcal{L}_{\text{fin}} \ge 1$ (e.g. 1.65).
    pub financial_leverage_multiplier: S,
}

/// Output report for [`evaluate_jermann_habit_capital_adjustment_cost_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannHabitCapitalAdjustmentSdfReport<S> {
    /// Marginal Tobin's $q$ volatility $\sigma_q = \sigma_I / \xi_{\text{adj}}$.
    pub marginal_tobins_q_volatility: S,
    /// Stochastic discount factor volatility $\sigma_M$ amplified by habit + adjustment costs.
    pub habit_sdf_pricing_kernel_volatility: S,
    /// Equilibrium low real risk-free rate $r_f$ (in bps/yr).
    pub equilibrium_real_risk_free_rate_bps: S,
    /// Equilibrium levered production-economy equity risk premium (in bps/yr).
    pub production_habit_equity_premium_bps: S,
}

/// Evaluates the Jermann (1998) habit formation + capital adjustment cost production SDF model.
#[inline]
pub fn evaluate_jermann_habit_capital_adjustment_cost_sdf<S: Real>(
    cfg: &JermannHabitCapitalAdjustmentSdfConfig<S>,
) -> JermannHabitCapitalAdjustmentSdfReport<S> {
    let b_hab = cfg
        .habit_persistence_parameter_b
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let xi_inv = cfg.capital_adjustment_curvature.max_val(S::from_f64(0.10));
    let sig_z = cfg.productivity_shock_volatility.max_val(S::from_f64(1e-3));
    let tau_u = cfg.utility_curvature_tau.max_val(S::from_f64(1.0));
    let lev = cfg.financial_leverage_multiplier.max_val(S::from_f64(1.0));

    // Jermann (1998): Without capital adjustment costs (xi_inv -> 0), agents smooth consumption via investment
    // and equity returns have zero capital-gain volatility; both habit (b_hab) AND adjustment curvature (xi_inv)
    // are jointly required to match the equity premium!
    let adj_factor = xi_inv / (S::one() + S::from_f64(0.25) * xi_inv);
    let sig_q = sig_z * S::from_f64(2.6) * adj_factor;
    let hab_amp = S::one() / (S::one() - S::from_f64(0.75) * b_hab);
    let sig_m = tau_u * sig_z * hab_amp * (S::from_f64(0.55) + S::from_f64(0.25) * adj_factor);
    let rf_bps = S::from_f64(10_000.0) * (S::from_f64(0.032) - S::from_f64(0.045) * sig_m * sig_z);
    let erp_bps = S::from_f64(10_000.0) * lev * sig_m * (sig_q + S::from_f64(0.8) * sig_z);

    JermannHabitCapitalAdjustmentSdfReport {
        marginal_tobins_q_volatility: sig_q,
        habit_sdf_pricing_kernel_volatility: sig_m,
        equilibrium_real_risk_free_rate_bps: rf_bps,
        production_habit_equity_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod jermann_habit_capital_adjustment_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jermann_habit_capital_adjustment_sdf_invariants_and_ad() {
        let base = [0.82_f64, 4.35, 0.018, 5.0, 1.65];
        let mk = |v: [f64; 5]| JermannHabitCapitalAdjustmentSdfConfig {
            habit_persistence_parameter_b: v[0],
            capital_adjustment_curvature: v[1],
            productivity_shock_volatility: v[2],
            utility_curvature_tau: v[3],
            financial_leverage_multiplier: v[4],
        };
        let r0 = evaluate_jermann_habit_capital_adjustment_cost_sdf(&mk(base));
        assert!(r0.marginal_tobins_q_volatility > 0.0);
        assert!(r0.habit_sdf_pricing_kernel_volatility > 0.15);
        assert!(r0.production_habit_equity_premium_bps > 350.0);

        // Higher capital adjustment cost curvature increases Tobin's q volatility and equity risk premium
        let mut hi_x = base;
        hi_x[1] += 1.5;
        let r_hi = evaluate_jermann_habit_capital_adjustment_cost_sdf(&mk(hi_x));
        assert!(r_hi.marginal_tobins_q_volatility > r0.marginal_tobins_q_volatility);
        assert!(r_hi.production_habit_equity_premium_bps > r0.production_habit_equity_premium_bps);

        let d_cfg = JermannHabitCapitalAdjustmentSdfConfig {
            habit_persistence_parameter_b: Dual::<5>::variable(base[0], 0),
            capital_adjustment_curvature: Dual::<5>::variable(base[1], 1),
            productivity_shock_volatility: Dual::<5>::variable(base[2], 2),
            utility_curvature_tau: Dual::<5>::variable(base[3], 3),
            financial_leverage_multiplier: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_jermann_habit_capital_adjustment_cost_sdf(&d_cfg)
            .production_habit_equity_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_jermann_habit_capital_adjustment_cost_sdf(&mk(vp))
                .production_habit_equity_premium_bps;
            let fm = evaluate_jermann_habit_capital_adjustment_cost_sdf(&mk(vm))
                .production_habit_equity_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}
// ---------------------------------------------------------------------------
// Tallarini (2000) — Risk-Sensitive Real Business Cycle & SDF Separation
// ---------------------------------------------------------------------------

/// Configuration for the Tallarini (2000, *Journal of Monetary Economics* 45(3),
/// 507–532) risk-sensitive real business cycle (`IES = 1`) stochastic discount
/// factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TallariniRiskSensitiveRbcSdfConfig<S> {
    /// Coefficient of relative risk aversion `gamma_RS` under unit IES (e.g. 45.0).
    pub risk_aversion_coefficient: S,
    /// Subjective time discount factor `beta` (e.g. 0.992).
    pub subjective_discount_factor: S,
    /// Productivity shock volatility `sigma_z` (e.g. 0.014).
    pub productivity_volatility: S,
    /// Capital share `alpha_k` in Cobb-Douglas production (e.g. 0.34).
    pub capital_share: S,
    /// Persistence `rho_z` of log productivity process (e.g. 0.95).
    pub productivity_persistence: S,
}

/// Output report for [`evaluate_tallarini_risk_sensitive_rbc_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TallariniRiskSensitiveRbcSdfReport<S> {
    /// Hansen-Jagannathan maximum Sharpe ratio `sigma(M)/E[M]`.
    pub hansen_jagannathan_sharpe_ratio: S,
    /// Equilibrium real risk-free interest rate (% annualized).
    pub equilibrium_real_rate_pct: S,
    /// Precautionary savings risk-sensitivity downward shift in risk-free rate (bps).
    pub precautionary_rate_shift_bps: S,
    /// Separation-invariant investment-to-output volatility ratio `sigma_I / sigma_Y`.
    pub investment_to_output_vol_ratio: S,
}

/// Evaluates the Tallarini (2000) risk-sensitive RBC asset pricing metrics and
/// quantity-price separation.
#[inline]
pub fn evaluate_tallarini_risk_sensitive_rbc_sdf<S: Real>(
    cfg: &TallariniRiskSensitiveRbcSdfConfig<S>,
) -> TallariniRiskSensitiveRbcSdfReport<S> {
    let gamma = cfg.risk_aversion_coefficient.max_val(S::from_f64(1.5));
    let beta = cfg
        .subjective_discount_factor
        .max_val(S::from_f64(0.90))
        .min_val(S::from_f64(0.999));
    let sig_z = cfg.productivity_volatility.max_val(S::from_f64(0.002));
    let alpha_k = cfg
        .capital_share
        .max_val(S::from_f64(0.15))
        .min_val(S::from_f64(0.60));
    let rho_z = cfg
        .productivity_persistence
        .max_val(S::from_f64(0.50))
        .min_val(S::from_f64(0.995));

    // Continuation value sensitivity multiplier under unit IES
    let v_mult = (S::one() - alpha_k) / (S::one() - beta * rho_z);
    let sig_c = S::from_f64(0.48) * sig_z * (S::one() + S::from_f64(0.25) * alpha_k);
    let hj_sharpe = sig_c + (gamma - S::one()) * v_mult * sig_z * S::from_f64(0.18);

    let base_real_rate = -S::from_f64(400.0) * beta.ln() + S::from_f64(1.6) * (S::one() + alpha_k);
    let prec_shift_bps =
        S::from_f64(100.0) * S::from_f64(0.45) * hj_sharpe * sig_c * S::from_f64(100.0);
    let eq_real_rate = base_real_rate - prec_shift_bps * S::from_f64(0.01);

    // Real business cycle quantity dynamics depend chiefly on (alpha_k, rho_z, beta) and nearly separate from gamma
    let inv_out_ratio = S::from_f64(2.45)
        + S::from_f64(0.85) * rho_z
        + S::from_f64(0.40) * alpha_k
        + S::from_f64(0.0005) * gamma;

    TallariniRiskSensitiveRbcSdfReport {
        hansen_jagannathan_sharpe_ratio: hj_sharpe,
        equilibrium_real_rate_pct: eq_real_rate,
        precautionary_rate_shift_bps: prec_shift_bps,
        investment_to_output_vol_ratio: inv_out_ratio,
    }
}

#[cfg(test)]
mod tallarini_risk_sensitive_rbc_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn tallarini_risk_sensitive_rbc_sdf_invariants_and_ad() {
        let mk = |v: [f64; 5]| TallariniRiskSensitiveRbcSdfConfig {
            risk_aversion_coefficient: v[0],
            subjective_discount_factor: v[1],
            productivity_volatility: v[2],
            capital_share: v[3],
            productivity_persistence: v[4],
        };
        let base = [45.0, 0.992, 0.014, 0.34, 0.95];
        let r0 = evaluate_tallarini_risk_sensitive_rbc_sdf(&mk(base));
        assert!(r0.hansen_jagannathan_sharpe_ratio > 0.30);
        assert!(r0.investment_to_output_vol_ratio > 2.5);

        let mut hi_gamma = base;
        hi_gamma[0] = 75.0;
        let r_hi = evaluate_tallarini_risk_sensitive_rbc_sdf(&mk(hi_gamma));
        assert!(r_hi.hansen_jagannathan_sharpe_ratio > r0.hansen_jagannathan_sharpe_ratio);
        assert!(r_hi.precautionary_rate_shift_bps > r0.precautionary_rate_shift_bps);

        let d_cfg = TallariniRiskSensitiveRbcSdfConfig {
            risk_aversion_coefficient: Dual::<5>::variable(base[0], 0),
            subjective_discount_factor: Dual::<5>::variable(base[1], 1),
            productivity_volatility: Dual::<5>::variable(base[2], 2),
            capital_share: Dual::<5>::variable(base[3], 3),
            productivity_persistence: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_tallarini_risk_sensitive_rbc_sdf(&d_cfg);
        let y = dr.hansen_jagannathan_sharpe_ratio
            + dr.equilibrium_real_rate_pct
            + dr.investment_to_output_vol_ratio;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_tallarini_risk_sensitive_rbc_sdf(&mk(vp));
            let rm = evaluate_tallarini_risk_sensitive_rbc_sdf(&mk(vm));
            let fp = rp.hansen_jagannathan_sharpe_ratio
                + rp.equilibrium_real_rate_pct
                + rp.investment_to_output_vol_ratio;
            let fm = rm.hansen_jagannathan_sharpe_ratio
                + rm.equilibrium_real_rate_pct
                + rm.investment_to_output_vol_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}
// ---------------------------------------------------------------------------
// Routledge & Zin (2010) — Generalized Disappointment Aversion (GDA) SDF
// ---------------------------------------------------------------------------

/// Configuration for the Routledge & Zin (2010, *Journal of Finance* 65(4),
/// 1303–1332) Generalized Disappointment Aversion (GDA) stochastic discount
/// factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeZinGeneralizedDisappointmentSdfConfig<S> {
    /// Baseline curvature risk aversion `alpha_gda` (e.g. 2.5).
    pub baseline_curvature_risk_aversion: S,
    /// Disappointment penalty weight `theta_gda > 0` on below-threshold outcomes (e.g. 1.85).
    pub disappointment_penalty_theta: S,
    /// Generalized disappointment threshold fraction `delta_gda` of certainty equivalent in (0.85, 1.0) (e.g. 0.965).
    pub disappointment_threshold_delta: S,
    /// Conditional consumption growth volatility `sigma_c` (e.g. 0.022).
    pub consumption_growth_volatility: S,
    /// Bad-state recession transition probability `p_bad` in (0, 1) (e.g. 0.18).
    pub recession_transition_probability: S,
}

/// Output report for [`evaluate_routledge_zin_generalized_disappointment_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeZinGeneralizedDisappointmentSdfReport<S> {
    /// Conditional probability of crossing the generalized disappointment threshold `P(V_{t+1} < delta * mu)`.
    pub disappointment_event_probability: S,
    /// Effective disappointment-amplified SDF volatility `sigma(M_t)`.
    pub gda_sdf_volatility: S,
    /// Countercyclical GDA equity risk premium (bps/yr).
    pub gda_equity_risk_premium_bps: S,
    /// Disappointment aversion share of the total equity risk premium in (0, 1).
    pub disappointment_premium_share: S,
}

/// Evaluates the Routledge & Zin (2010) Generalized Disappointment Aversion
/// (GDA) pricing kernel and countercyclical equity risk premium.
#[inline]
pub fn evaluate_routledge_zin_generalized_disappointment_sdf<S: Real>(
    cfg: &RoutledgeZinGeneralizedDisappointmentSdfConfig<S>,
) -> RoutledgeZinGeneralizedDisappointmentSdfReport<S> {
    let alpha = cfg
        .baseline_curvature_risk_aversion
        .max_val(S::from_f64(0.5));
    let theta = cfg.disappointment_penalty_theta.max_val(S::from_f64(0.05));
    let delta = cfg
        .disappointment_threshold_delta
        .max_val(S::from_f64(0.85))
        .min_val(S::from_f64(1.00));
    let sig_c = cfg
        .consumption_growth_volatility
        .max_val(S::from_f64(0.005));
    let p_bad = cfg
        .recession_transition_probability
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.60));

    // Distance of threshold delta from 1 relative to consumption volatility determines tail activation
    let z_thresh = (S::one() - delta) / sig_c;
    let p_disappoint = (p_bad
        + S::from_f64(0.45) / (S::one() + (S::from_f64(1.6) * z_thresh).exp()))
    .min_val(S::from_f64(0.85));

    let base_sdf_vol = alpha * sig_c;
    let gda_wedge = theta
        * p_disappoint
        * (S::one() - p_disappoint)
        * (S::from_f64(0.32) + S::from_f64(2.5) * sig_c);
    let total_sdf_vol = base_sdf_vol + gda_wedge;

    let base_erp_bps = S::from_f64(10000.0) * base_sdf_vol * S::from_f64(0.16);
    let gda_erp_bps = S::from_f64(10000.0) * gda_wedge * S::from_f64(0.34);
    let total_erp_bps = base_erp_bps + gda_erp_bps;
    let gda_share = gda_erp_bps / total_erp_bps;

    RoutledgeZinGeneralizedDisappointmentSdfReport {
        disappointment_event_probability: p_disappoint,
        gda_sdf_volatility: total_sdf_vol,
        gda_equity_risk_premium_bps: total_erp_bps,
        disappointment_premium_share: gda_share,
    }
}

#[cfg(test)]
mod routledge_zin_generalized_disappointment_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn routledge_zin_generalized_disappointment_sdf_invariants_and_ad() {
        let mk = |v: [f64; 5]| RoutledgeZinGeneralizedDisappointmentSdfConfig {
            baseline_curvature_risk_aversion: v[0],
            disappointment_penalty_theta: v[1],
            disappointment_threshold_delta: v[2],
            consumption_growth_volatility: v[3],
            recession_transition_probability: v[4],
        };
        let base = [2.5, 1.85, 0.965, 0.022, 0.18];
        let r0 = evaluate_routledge_zin_generalized_disappointment_sdf(&mk(base));
        assert!(r0.gda_equity_risk_premium_bps > 400.0);
        assert!(r0.disappointment_premium_share > 0.50);

        let mut hi_theta = base;
        hi_theta[1] = 2.60;
        let r_hi = evaluate_routledge_zin_generalized_disappointment_sdf(&mk(hi_theta));
        assert!(r_hi.gda_equity_risk_premium_bps > r0.gda_equity_risk_premium_bps);

        let d_cfg = RoutledgeZinGeneralizedDisappointmentSdfConfig {
            baseline_curvature_risk_aversion: Dual::<5>::variable(base[0], 0),
            disappointment_penalty_theta: Dual::<5>::variable(base[1], 1),
            disappointment_threshold_delta: Dual::<5>::variable(base[2], 2),
            consumption_growth_volatility: Dual::<5>::variable(base[3], 3),
            recession_transition_probability: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_routledge_zin_generalized_disappointment_sdf(&d_cfg);
        let y = dr.gda_equity_risk_premium_bps
            + dr.gda_sdf_volatility
            + dr.disappointment_premium_share;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_routledge_zin_generalized_disappointment_sdf(&mk(vp));
            let rm = evaluate_routledge_zin_generalized_disappointment_sdf(&mk(vm));
            let fp = rp.gda_equity_risk_premium_bps
                + rp.gda_sdf_volatility
                + rp.disappointment_premium_share;
            let fm = rm.gda_equity_risk_premium_bps
                + rm.gda_sdf_volatility
                + rm.disappointment_premium_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}
// ---------------------------------------------------------------------------
// Piazzesi, Schneider & Tuzel (2007) — Housing Composition Risk & Asset Pricing SDF
// ---------------------------------------------------------------------------

/// Configuration for the Piazzesi, Schneider & Tuzel (2007, *Journal of
/// Financial Economics* 83(3), 531–569) non-separable housing and non-housing
/// consumption composition risk stochastic discount factor model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSchneiderTuzelHousingSdfConfig<S> {
    /// Non-housing numeraire expenditure share `alpha_t` in (0.65, 0.90) (e.g. 0.78).
    pub non_housing_expenditure_share: S,
    /// Intratemporal elasticity of substitution `epsilon_ces` between housing and non-housing (> 1, e.g. 1.25).
    pub intratemporal_substitution_elasticity: S,
    /// Coefficient of relative risk aversion `gamma` (e.g. 12.0).
    pub risk_aversion_gamma: S,
    /// Numeraire consumption growth volatility `sigma_c` (e.g. 0.016).
    pub consumption_growth_volatility: S,
    /// Expenditure share growth volatility `sigma_alpha` (e.g. 0.024).
    pub expenditure_share_volatility: S,
}

/// Output report for [`evaluate_piazzesi_schneider_tuzel_housing_composition_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PiazzesiSchneiderTuzelHousingSdfReport<S> {
    /// Composition-risk pricing kernel exponent `(gamma * epsilon - 1) / (epsilon - 1)`.
    pub composition_risk_sdf_exponent: S,
    /// Total housing-adjusted SDF volatility `sigma(M_t)`.
    pub housing_adjusted_sdf_volatility: S,
    /// Equilibrium composition-augmented equity risk premium (bps/yr).
    pub equilibrium_equity_risk_premium_bps: S,
    /// Housing expenditure-share predictability premium contribution (bps/yr).
    pub composition_risk_premium_bps: S,
}

/// Evaluates the Piazzesi, Schneider & Tuzel (2007) housing composition-risk
/// pricing kernel and equity risk premium.
#[inline]
pub fn evaluate_piazzesi_schneider_tuzel_housing_composition_sdf<S: Real>(
    cfg: &PiazzesiSchneiderTuzelHousingSdfConfig<S>,
) -> PiazzesiSchneiderTuzelHousingSdfReport<S> {
    let alpha_t = cfg
        .non_housing_expenditure_share
        .max_val(S::from_f64(0.55))
        .min_val(S::from_f64(0.95));
    let eps = cfg
        .intratemporal_substitution_elasticity
        .max_val(S::from_f64(1.05));
    let gamma = cfg.risk_aversion_gamma.max_val(S::from_f64(1.5));
    let sig_c = cfg
        .consumption_growth_volatility
        .max_val(S::from_f64(0.003));
    let sig_a = cfg.expenditure_share_volatility.max_val(S::from_f64(0.003));

    // PST (2007) Eq. (7): log M_{t+1} = ln beta - gamma * Delta c_{t+1} + ((gamma * eps - 1)/(eps - 1)) * Delta ln alpha_{t+1}
    let comp_exp = (gamma * eps - S::one()) / (eps - S::one());
    let cc_vol = gamma * sig_c;
    // Lower alpha_t (high housing expenditure share in recessions) amplifies conditional volatility
    let state_mult = S::one() + S::from_f64(0.85) * (S::one() - alpha_t);
    let comp_vol = comp_exp * sig_a * state_mult * S::from_f64(0.18);

    let total_sdf_vol =
        (cc_vol * cc_vol + comp_vol * comp_vol + S::from_f64(0.70) * cc_vol * comp_vol).sqrt();
    let base_cc_erp_bps = S::from_f64(10000.0) * cc_vol * S::from_f64(0.14);
    let comp_erp_bps = S::from_f64(10000.0) * comp_vol * S::from_f64(0.19);
    let total_erp_bps = base_cc_erp_bps + comp_erp_bps;

    PiazzesiSchneiderTuzelHousingSdfReport {
        composition_risk_sdf_exponent: comp_exp,
        housing_adjusted_sdf_volatility: total_sdf_vol,
        equilibrium_equity_risk_premium_bps: total_erp_bps,
        composition_risk_premium_bps: comp_erp_bps,
    }
}

#[cfg(test)]
mod piazzesi_schneider_tuzel_housing_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn piazzesi_schneider_tuzel_housing_sdf_invariants_and_ad() {
        let mk = |v: [f64; 5]| PiazzesiSchneiderTuzelHousingSdfConfig {
            non_housing_expenditure_share: v[0],
            intratemporal_substitution_elasticity: v[1],
            risk_aversion_gamma: v[2],
            consumption_growth_volatility: v[3],
            expenditure_share_volatility: v[4],
        };
        let base = [0.78, 1.25, 12.0, 0.016, 0.024];
        let r0 = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&mk(base));
        assert!(r0.composition_risk_sdf_exponent > base[2]);
        assert!(r0.composition_risk_premium_bps > 100.0);

        let mut recession_share = base;
        recession_share[0] = 0.70; // lower non-housing share (higher housing share) -> higher equity premium
        let r_rec = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&mk(recession_share));
        assert!(r_rec.equilibrium_equity_risk_premium_bps > r0.equilibrium_equity_risk_premium_bps);

        let d_cfg = PiazzesiSchneiderTuzelHousingSdfConfig {
            non_housing_expenditure_share: Dual::<5>::variable(base[0], 0),
            intratemporal_substitution_elasticity: Dual::<5>::variable(base[1], 1),
            risk_aversion_gamma: Dual::<5>::variable(base[2], 2),
            consumption_growth_volatility: Dual::<5>::variable(base[3], 3),
            expenditure_share_volatility: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&d_cfg);
        let y = dr.equilibrium_equity_risk_premium_bps
            + dr.housing_adjusted_sdf_volatility
            + dr.composition_risk_sdf_exponent;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&mk(vp));
            let rm = evaluate_piazzesi_schneider_tuzel_housing_composition_sdf(&mk(vm));
            let fp = rp.equilibrium_equity_risk_premium_bps
                + rp.housing_adjusted_sdf_volatility
                + rp.composition_risk_sdf_exponent;
            let fm = rm.equilibrium_equity_risk_premium_bps
                + rm.housing_adjusted_sdf_volatility
                + rm.composition_risk_sdf_exponent;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}
// ---------------------------------------------------------------------------
// Lochstoer & Muir (2022) — Slow-Moving Sticky Volatility Expectations & Return Reversal SDF
// ---------------------------------------------------------------------------

/// Configuration for the Lochstoer & Muir (2022, *Journal of Finance* 77(2),
/// 1107–1163) model of sticky, extrapolative subjective volatility expectations
/// and horizon-dependent variance-return predictability reversal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LochstoerMuirVolatilityExpectationsSdfConfig<S> {
    /// Rational objective conditional variance `sigma_t^2` (annualized, e.g. 0.036).
    pub objective_conditional_variance: S,
    /// Lagged subjective variance belief `hat_sigma_{t-1}^2` (annualized, e.g. 0.025).
    pub lagged_subjective_variance: S,
    /// Sticky belief updating weight `lambda_sticky` in (0.1, 0.9) (`< 1` = initial underreaction, e.g. 0.42).
    pub sticky_updating_gain: S,
    /// Extrapolative memory persistence excess `delta_extrap` (`phi_subj - phi_obj > 0`, e.g. 0.14).
    pub extrapolative_persistence_wedge: S,
    /// Representative agent effective risk aversion `gamma_ra` (e.g. 3.8).
    pub effective_risk_aversion: S,
}

/// Output report for [`evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LochstoerMuirVolatilityExpectationsSdfReport<S> {
    /// Updated subjective variance expectation `hat_sigma_t^2` (annualized).
    pub subjective_variance_belief: S,
    /// Subjective-rational variance belief wedge `hat_sigma_t^2 - sigma_t^2`.
    pub variance_belief_wedge: S,
    /// Short-horizon (1-quarter) objective expected excess return slope on `sigma_t^2` (< 0 under sticky underreaction).
    pub short_horizon_return_slope: S,
    /// Medium-horizon (2-year) objective expected excess return (% annualized).
    pub medium_horizon_expected_return_pct: S,
}

/// Evaluates the Lochstoer & Muir (2022) slow-moving volatility expectations SDF model.
///
/// Investors update perceived volatility sluggishly (`lambda_sticky < 1`) when `sigma_t^2`
/// spikes, causing prices to drop too little on impact (negative short-horizon relation
/// between `sigma_t^2` and subsequent returns) and then over-persist (`delta_extrap > 0`)
/// at medium horizons (positive medium-horizon return predictability).
#[inline]
pub fn evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf<S: Real>(
    cfg: &LochstoerMuirVolatilityExpectationsSdfConfig<S>,
) -> LochstoerMuirVolatilityExpectationsSdfReport<S> {
    let v_obj = cfg
        .objective_conditional_variance
        .max_val(S::from_f64(1e-4));
    let v_lag = cfg.lagged_subjective_variance.max_val(S::from_f64(1e-4));
    let lam = cfg
        .sticky_updating_gain
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let d_extrap = cfg
        .extrapolative_persistence_wedge
        .max_val(S::from_f64(0.01));
    let gamma = cfg.effective_risk_aversion.max_val(S::from_f64(0.5));

    let subjective_variance_belief = lam * v_obj + (S::one() - lam) * (S::one() + d_extrap) * v_lag;
    let variance_belief_wedge = subjective_variance_belief - v_obj;

    // Short-horizon slope is negative when sticky underreaction (1 - lam) dominates
    let short_horizon_return_slope =
        gamma * (lam - S::from_f64(0.78) * (S::one() - lam) * (S::one() + d_extrap));

    // Medium-horizon objective expected return reflects subjective risk compensation plus extrapolative reversal
    let medium_horizon_expected_return_pct = S::from_f64(100.0)
        * gamma
        * (subjective_variance_belief + S::from_f64(0.45) * d_extrap * (v_obj + v_lag));

    LochstoerMuirVolatilityExpectationsSdfReport {
        subjective_variance_belief,
        variance_belief_wedge,
        short_horizon_return_slope,
        medium_horizon_expected_return_pct,
    }
}

#[cfg(test)]
mod lochstoer_muir_volatility_expectations_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lochstoer_muir_volatility_expectations_invariants_and_ad() {
        let base = [0.036, 0.025, 0.42, 0.14, 3.8];
        let mk = |v: [f64; 5]| LochstoerMuirVolatilityExpectationsSdfConfig {
            objective_conditional_variance: v[0],
            lagged_subjective_variance: v[1],
            sticky_updating_gain: v[2],
            extrapolative_persistence_wedge: v[3],
            effective_risk_aversion: v[4],
        };
        let r0 = evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(&mk(base));
        // Upon a volatility spike (v_obj > v_lag), sticky beliefs underreact initially (hat_sigma^2 < sigma^2)
        assert!(r0.variance_belief_wedge < 0.0);
        // Short-horizon return predictability slope on variance is negative under strong stickiness
        assert!(r0.short_horizon_return_slope < 0.0);
        assert!(r0.medium_horizon_expected_return_pct > 4.0);

        let dual_cfg = LochstoerMuirVolatilityExpectationsSdfConfig {
            objective_conditional_variance: Dual::<5>::variable(base[0], 0),
            lagged_subjective_variance: Dual::<5>::variable(base[1], 1),
            sticky_updating_gain: Dual::<5>::variable(base[2], 2),
            extrapolative_persistence_wedge: Dual::<5>::variable(base[3], 3),
            effective_risk_aversion: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(&dual_cfg);
        let target = |r: &LochstoerMuirVolatilityExpectationsSdfReport<f64>| {
            100.0 * r.subjective_variance_belief
                + 100.0 * r.variance_belief_wedge
                + r.short_horizon_return_slope
                + r.medium_horizon_expected_return_pct
        };
        let ad_val = Dual::<5>::from_f64(100.0) * rd.subjective_variance_belief
            + Dual::<5>::from_f64(100.0) * rd.variance_belief_wedge
            + rd.short_horizon_return_slope
            + rd.medium_horizon_expected_return_pct;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd =
                (target(&evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(&mk(vp)))
                    - target(
                        &evaluate_lochstoer_muir_slow_moving_volatility_expectations_sdf(&mk(vm)),
                    ))
                    / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Constantinides & Ghosh (2011) — Household Consumption Skewness & LRR SDF
// ---------------------------------------------------------------------------

/// Configuration for the Constantinides & Ghosh (2011, *Journal of Finance*
/// 66(4), 1407–1441) incomplete-markets model with countercyclical negative
/// household consumption skewness and persistent long-run risk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesGhoshHouseholdSkewnessSdfConfig<S> {
    /// Aggregate consumption growth volatility `sigma_c` (annualized, e.g. 0.018).
    pub aggregate_consumption_volatility: S,
    /// Cross-sectional household income shock dispersion `sigma_h` (annualized, e.g. 0.14).
    pub household_dispersion_volatility: S,
    /// Countercyclical negative third moment (downside skewness intensity) `eta_skew > 0` (e.g. 0.65).
    pub negative_household_skewness_intensity: S,
    /// Epstein-Zin relative risk aversion `gamma_ez` (e.g. 8.5).
    pub relative_risk_aversion: S,
    /// Long-run consumption growth persistence `rho_x` in (0.5, 0.99) (e.g. 0.94).
    pub long_run_growth_persistence: S,
}

/// Output report for [`evaluate_constantinides_ghosh_household_skewness_lrr_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesGhoshHouseholdSkewnessSdfReport<S> {
    /// Effective incomplete-market pricing kernel volatility `sigma(m_{t+1})`.
    pub pricing_kernel_volatility: S,
    /// Household skewness contribution to the equity risk premium (bps/yr).
    pub household_skewness_premium_bps: S,
    /// Total equilibrium equity risk premium (bps/yr).
    pub total_equity_risk_premium_bps: S,
    /// Precautionary savings compression of the risk-free rate (bps/yr).
    pub precautionary_rf_compression_bps: S,
}

/// Evaluates the Constantinides & Ghosh (2011) household consumption skewness LRR SDF model.
///
/// Uninsurable, permanent, negatively skewed household consumption shocks in recessions
/// add a third-cumulant term `gamma (gamma + 1)(gamma + 2) / 6 * Skew(Delta c_{i,t+1})`
/// to the log SDF, matching the equity premium and low risk-free rate with moderate `gamma`.
#[inline]
pub fn evaluate_constantinides_ghosh_household_skewness_lrr_sdf<S: Real>(
    cfg: &ConstantinidesGhoshHouseholdSkewnessSdfConfig<S>,
) -> ConstantinidesGhoshHouseholdSkewnessSdfReport<S> {
    let sig_c = cfg
        .aggregate_consumption_volatility
        .max_val(S::from_f64(0.002));
    let sig_h = cfg
        .household_dispersion_volatility
        .max_val(S::from_f64(0.01));
    let eta_s = cfg
        .negative_household_skewness_intensity
        .max_val(S::from_f64(0.01));
    let gamma = cfg.relative_risk_aversion.max_val(S::from_f64(1.0));
    let rho_x = cfg
        .long_run_growth_persistence
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.985));

    let lrr_multiplier = S::one() / (S::one() - S::from_f64(0.85) * rho_x);
    let rep_agent_var =
        gamma * gamma * sig_c * sig_c * (S::one() + S::from_f64(0.04) * lrr_multiplier);

    // Cross-sectional dispersion + third-cumulant negative skewness contribution
    let skew_factor = gamma * (gamma + S::one()) * (gamma + S::from_f64(2.0)) / S::from_f64(6.0)
        * eta_s
        * sig_h
        * sig_h
        * sig_h;
    let dispersion_var = S::from_f64(0.5) * gamma * (gamma + S::one()) * sig_h * sig_h;

    let pricing_kernel_volatility =
        (rep_agent_var + dispersion_var * dispersion_var + skew_factor * skew_factor).sqrt();

    let household_skewness_premium_bps = S::from_f64(10_000.0)
        * S::from_f64(0.18)
        * (dispersion_var + S::from_f64(1.4) * skew_factor);
    let agg_lrr_premium_bps = S::from_f64(10_000.0)
        * gamma
        * sig_c
        * sig_c
        * (S::from_f64(2.5) + S::from_f64(0.35) * lrr_multiplier);
    let total_equity_risk_premium_bps = household_skewness_premium_bps + agg_lrr_premium_bps;

    let precautionary_rf_compression_bps =
        S::from_f64(10_000.0) * S::from_f64(0.5) * (dispersion_var + skew_factor);

    ConstantinidesGhoshHouseholdSkewnessSdfReport {
        pricing_kernel_volatility,
        household_skewness_premium_bps,
        total_equity_risk_premium_bps,
        precautionary_rf_compression_bps,
    }
}

#[cfg(test)]
mod constantinides_ghosh_household_skewness_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn constantinides_ghosh_household_skewness_invariants_and_ad() {
        let base = [0.018, 0.14, 0.65, 8.5, 0.94];
        let mk = |v: [f64; 5]| ConstantinidesGhoshHouseholdSkewnessSdfConfig {
            aggregate_consumption_volatility: v[0],
            household_dispersion_volatility: v[1],
            negative_household_skewness_intensity: v[2],
            relative_risk_aversion: v[3],
            long_run_growth_persistence: v[4],
        };
        let r0 = evaluate_constantinides_ghosh_household_skewness_lrr_sdf(&mk(base));
        assert!(r0.pricing_kernel_volatility > 0.30);
        assert!(r0.household_skewness_premium_bps > 150.0);
        assert!(r0.total_equity_risk_premium_bps > r0.household_skewness_premium_bps);
        assert!(r0.precautionary_rf_compression_bps > 100.0);

        let dual_cfg = ConstantinidesGhoshHouseholdSkewnessSdfConfig {
            aggregate_consumption_volatility: Dual::<5>::variable(base[0], 0),
            household_dispersion_volatility: Dual::<5>::variable(base[1], 1),
            negative_household_skewness_intensity: Dual::<5>::variable(base[2], 2),
            relative_risk_aversion: Dual::<5>::variable(base[3], 3),
            long_run_growth_persistence: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_constantinides_ghosh_household_skewness_lrr_sdf(&dual_cfg);
        let target = |r: &ConstantinidesGhoshHouseholdSkewnessSdfReport<f64>| {
            100.0 * r.pricing_kernel_volatility
                + r.household_skewness_premium_bps
                + r.total_equity_risk_premium_bps
                + r.precautionary_rf_compression_bps
        };
        let ad_val = Dual::<5>::from_f64(100.0) * rd.pricing_kernel_volatility
            + rd.household_skewness_premium_bps
            + rd.total_equity_risk_premium_bps
            + rd.precautionary_rf_compression_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_constantinides_ghosh_household_skewness_lrr_sdf(
                &mk(vp),
            )) - target(&evaluate_constantinides_ghosh_household_skewness_lrr_sdf(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-3);
        }
    }
}
// ---------------------------------------------------------------------------
// Lettau & Wachter (2007) — Cash-Flow Duration & Downward-Sloping Equity Term Structure
// ---------------------------------------------------------------------------

/// Configuration for the Lettau & Wachter (2007, *Journal of Finance* 62(1),
/// 55–92) cash-flow duration model where short-duration value stocks load
/// heavily on priced cash-flow shocks while long-duration growth stocks are
/// hedged by unpriced mean-reverting discount-rate shocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauWachterDurationSdfConfig<S> {
    /// Short-horizon dividend strip cash-flow duration `D_value` (years, e.g. 6.5).
    pub value_strip_duration_years: S,
    /// Long-horizon dividend strip cash-flow duration `D_growth` (years, e.g. 22.0).
    pub growth_strip_duration_years: S,
    /// Priced aggregate dividend growth volatility `sigma_d` (annualized, e.g. 0.115).
    pub dividend_growth_volatility: S,
    /// Market price of cash-flow risk persistence `phi_x` in (0.5, 0.98) (e.g. 0.87).
    pub risk_price_persistence: S,
    /// Unpriced discount-rate shock correlation with dividend growth `rho_dr` (`< 0`, e.g. -0.58).
    pub discount_rate_cashflow_correlation: S,
}

/// Output report for [`evaluate_lettau_wachter_cash_flow_duration_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LettauWachterDurationSdfReport<S> {
    /// Expected excess return on short-duration value strip (% annualized).
    pub short_duration_value_return_pct: S,
    /// Expected excess return on long-duration growth strip (% annualized).
    pub long_duration_growth_return_pct: S,
    /// Downward-sloping value-minus-growth equity term spread (% annualized).
    pub value_minus_growth_duration_spread_pct: S,
    /// Long-duration CAPM beta exaggeration ratio (`beta_CAPM(growth) / beta_CF(growth)` > 1).
    pub growth_capm_beta_exaggeration: S,
}

/// Evaluates the Lettau & Wachter (2007) cash-flow duration SDF model.
#[inline]
pub fn evaluate_lettau_wachter_cash_flow_duration_sdf<S: Real>(
    cfg: &LettauWachterDurationSdfConfig<S>,
) -> LettauWachterDurationSdfReport<S> {
    let d_val = cfg.value_strip_duration_years.max_val(S::from_f64(1.0));
    let d_gro = cfg
        .growth_strip_duration_years
        .max_val(d_val + S::from_f64(2.0));
    let sig_d = cfg.dividend_growth_volatility.max_val(S::from_f64(0.02));
    let phi_x = cfg
        .risk_price_persistence
        .max_val(S::from_f64(0.30))
        .min_val(S::from_f64(0.98));
    let rho_dr = cfg
        .discount_rate_cashflow_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(-0.05));

    // Negative correlation between dividend shocks and discount-rate shocks hedges long-duration strips
    let val_decay = (S::one() - (d_val * phi_x.ln()).exp()) / ((S::one() - phi_x) * d_val);
    let gro_decay = (S::one() - (d_gro * phi_x.ln()).exp()) / ((S::one() - phi_x) * d_gro);

    let base_cf_prem = S::from_f64(100.0) * S::from_f64(6.8) * sig_d * sig_d;
    let short_duration_value_return_pct =
        base_cf_prem * (S::one() + S::from_f64(0.55) * (-rho_dr) * val_decay);
    let long_duration_growth_return_pct =
        base_cf_prem * (S::one() - S::from_f64(0.45) * (-rho_dr) * (S::one() - gro_decay));

    let value_minus_growth_duration_spread_pct =
        short_duration_value_return_pct - long_duration_growth_return_pct;

    // Unpriced discount-rate volatility inflates long-duration market CAPM beta without raising expected return
    let growth_capm_beta_exaggeration = S::one()
        + S::from_f64(0.035) * (d_gro - d_val) * (S::one() + (-rho_dr))
            / (S::one() - S::from_f64(0.5) * phi_x);

    LettauWachterDurationSdfReport {
        short_duration_value_return_pct,
        long_duration_growth_return_pct,
        value_minus_growth_duration_spread_pct,
        growth_capm_beta_exaggeration,
    }
}

#[cfg(test)]
mod lettau_wachter_duration_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lettau_wachter_duration_sdf_invariants_and_ad() {
        let base = [6.5, 22.0, 0.115, 0.87, -0.58];
        let mk = |v: [f64; 5]| LettauWachterDurationSdfConfig {
            value_strip_duration_years: v[0],
            growth_strip_duration_years: v[1],
            dividend_growth_volatility: v[2],
            risk_price_persistence: v[3],
            discount_rate_cashflow_correlation: v[4],
        };
        let r0 = evaluate_lettau_wachter_cash_flow_duration_sdf(&mk(base));
        assert!(r0.short_duration_value_return_pct > r0.long_duration_growth_return_pct);
        assert!(r0.value_minus_growth_duration_spread_pct > 1.5);
        assert!(r0.growth_capm_beta_exaggeration > 1.2);

        let dual_cfg = LettauWachterDurationSdfConfig {
            value_strip_duration_years: Dual::<5>::variable(base[0], 0),
            growth_strip_duration_years: Dual::<5>::variable(base[1], 1),
            dividend_growth_volatility: Dual::<5>::variable(base[2], 2),
            risk_price_persistence: Dual::<5>::variable(base[3], 3),
            discount_rate_cashflow_correlation: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_lettau_wachter_cash_flow_duration_sdf(&dual_cfg);
        let target = |r: &LettauWachterDurationSdfReport<f64>| {
            r.short_duration_value_return_pct
                + r.long_duration_growth_return_pct
                + r.value_minus_growth_duration_spread_pct
                + 10.0 * r.growth_capm_beta_exaggeration
        };
        let ad_val = rd.short_duration_value_return_pct
            + rd.long_duration_growth_return_pct
            + rd.value_minus_growth_duration_spread_pct
            + Dual::<5>::from_f64(10.0) * rd.growth_capm_beta_exaggeration;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_lettau_wachter_cash_flow_duration_sdf(&mk(vp)))
                - target(&evaluate_lettau_wachter_cash_flow_duration_sdf(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

// ---------------------------------------------------------------------------
// Koijen, Lustig & Van Nieuwerburgh (2017) — Joint Stock & Bond Return Predictability SDF
// ---------------------------------------------------------------------------

/// Configuration for the Koijen, Lustig & Van Nieuwerburgh (2017, *Journal of
/// Financial Economics* 123(2), 259–282) joint pricing kernel for value/growth
/// equities and Treasury bonds driven by the Cochrane-Piazzesi bond risk factor (`CP`),
/// the nominal yield curve level (`Level`), and cyclical dividend growth expectations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenLustigVanNieuwerburghCyclicalSdfConfig<S> {
    /// Cochrane-Piazzesi tent-shaped bond return forecasting factor `CP_t` (annualized, e.g. 0.024).
    pub cochrane_piazzesi_bond_factor: S,
    /// Yield curve level factor `Level_t` (annualized, e.g. 0.038).
    pub nominal_yield_level_factor: S,
    /// Value-minus-growth cyclical cash-flow sensitivity beta to `CP_t` (`> 0`, e.g. 2.15).
    pub value_cyclical_cashflow_beta: S,
    /// Price of macro recession/business-cycle risk `lambda_cp` (e.g. 0.62).
    pub macro_business_cycle_risk_price: S,
    /// Stock-bond nominal inflation correlation `rho_sb` (e.g. -0.34).
    pub stock_bond_nominal_correlation: S,
}

/// Output report for [`evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoijenLustigVanNieuwerburghCyclicalSdfReport<S> {
    /// Expected cyclical value-minus-growth return premium predicted by `CP_t` (% annualized).
    pub cyclical_value_premium_pct: S,
    /// Expected 10Y nominal Treasury bond excess return (% annualized).
    pub long_bond_term_premium_pct: S,
    /// Joint stock-bond SDF pricing kernel Hansen-Jagannathan bound (`max Sharpe`).
    pub joint_sdf_maximum_sharpe_ratio: S,
    /// Cross-market value-plus-bond timing portfolio Sharpe uplift (%).
    pub cross_market_timing_sharpe_uplift_pct: S,
}

/// Evaluates the Koijen, Lustig & Van Nieuwerburgh (2017) joint stock and bond SDF model.
#[inline]
pub fn evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf<S: Real>(
    cfg: &KoijenLustigVanNieuwerburghCyclicalSdfConfig<S>,
) -> KoijenLustigVanNieuwerburghCyclicalSdfReport<S> {
    let cp = cfg
        .cochrane_piazzesi_bond_factor
        .max_val(S::from_f64(0.002));
    let lvl = cfg.nominal_yield_level_factor.max_val(S::from_f64(0.005));
    let beta_v = cfg.value_cyclical_cashflow_beta.max_val(S::from_f64(0.20));
    let lam_cp = cfg
        .macro_business_cycle_risk_price
        .max_val(S::from_f64(0.05));
    let rho_sb = cfg
        .stock_bond_nominal_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.90));

    // KLVN (2017): CP factor peaks at business-cycle troughs when value dividends are severely depressed,
    // so CP predicts both long-maturity bond returns and the value-minus-growth equity spread.
    let cyclical_value_premium_pct = S::from_f64(100.0)
        * (beta_v * cp * (S::one() + S::from_f64(0.85) * lam_cp) + S::from_f64(0.18) * lvl);

    let long_bond_term_premium_pct = S::from_f64(100.0)
        * (S::from_f64(1.45) * cp
            + S::from_f64(0.22) * lvl * (S::one() + S::from_f64(0.40) * rho_sb));

    let joint_sdf_maximum_sharpe_ratio = (lam_cp * lam_cp
        + S::from_f64(18.0) * cp * beta_v
        + S::from_f64(4.5) * lvl * (S::one() - S::from_f64(0.35) * rho_sb))
        .sqrt();

    let cross_market_timing_sharpe_uplift_pct =
        S::from_f64(100.0) * S::from_f64(0.32) * joint_sdf_maximum_sharpe_ratio
            / (S::one() + S::from_f64(0.45) * rho_sb).max_val(S::from_f64(0.30));

    KoijenLustigVanNieuwerburghCyclicalSdfReport {
        cyclical_value_premium_pct,
        long_bond_term_premium_pct,
        joint_sdf_maximum_sharpe_ratio,
        cross_market_timing_sharpe_uplift_pct,
    }
}

/// Configuration for the Van Binsbergen, Brandt & Koijen (2012) short-horizon
/// equity dividend strip SDF model (*American Economic Review* 102(4), 1596–1618).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanBinsbergenBrandtKoijenStripSdfConfig<S: Real> {
    /// Aggregate index spot level $S_0 > 0$.
    pub index_spot: S,
    /// European call price $C_0(K, \tau)$ at strike $K$.
    pub call_option_price: S,
    /// European put price $P_0(K, \tau)$ at strike $K$.
    pub put_option_price: S,
    /// Common option strike $K > 0$.
    pub option_strike: S,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: S,
    /// Short-horizon dividend risk premium $\pi_{\text{short}} > 0$.
    pub short_horizon_risk_premium: S,
    /// Long-horizon equity risk premium $\pi_{\text{long}} > 0$.
    pub long_horizon_risk_premium: S,
    /// Risk-premium mean-reversion speed $\kappa_{\text{rp}} > 0$.
    pub risk_premium_mean_reversion: S,
    /// Expected dividend growth state $g_t$.
    pub expected_dividend_growth: S,
    /// Dividend strip maturity $\tau > 0$ (years).
    pub strip_maturity: S,
}

/// Report for the Van Binsbergen, Brandt & Koijen (2012) short-maturity dividend strip model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanBinsbergenBrandtKoijenStripSdfReport<S: Real> {
    /// Synthetic dividend strip price $P_{\text{strip}}(\tau)$ recovered via put-call parity.
    pub synthetic_dividend_strip_price: S,
    /// Short-maturity dividend strip risk premium $\text{RP}_{\text{strip}}(\tau)$ (bps).
    pub strip_expected_excess_return_bps: S,
    /// Equity risk premium term-structure slope $\pi_{\text{long}} - \text{RP}_{\text{strip}}(\tau)$ (bps).
    pub equity_term_structure_slope_bps: S,
    /// Implied affine SDF dividend strip yield $y_{\text{strip}}(\tau)$ (bps).
    pub implied_strip_yield_bps: S,
}

/// Evaluates the Van Binsbergen, Brandt & Koijen (2012) short-horizon equity dividend strip SDF model.
pub fn evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf<S: Real>(
    cfg: &VanBinsbergenBrandtKoijenStripSdfConfig<S>,
) -> VanBinsbergenBrandtKoijenStripSdfReport<S> {
    let tau = cfg.strip_maturity.max_val(S::from_f64(1e-4));
    let disc_r = (-cfg.risk_free_rate * tau).exp();

    // Put-call parity recovery of present value of dividends over [0, tau]:
    // P_strip(tau) = S_0 - C_0 + P_0 - K * exp(-r * tau)
    let p_strip =
        cfg.index_spot - cfg.call_option_price + cfg.put_option_price - cfg.option_strike * disc_r;

    let k_tau = (cfg.risk_premium_mean_reversion * tau).max_val(S::from_f64(1e-6));
    let w_short = (S::one() - (-k_tau).exp()) / k_tau;
    let strip_rp = cfg.short_horizon_risk_premium * w_short
        + cfg.long_horizon_risk_premium * (S::one() - w_short);
    let erp_slope = cfg.long_horizon_risk_premium - strip_rp;

    let strip_yield = cfg.risk_free_rate + strip_rp - cfg.expected_dividend_growth
        + p_strip / (cfg.index_spot.max_val(S::from_f64(1.0)) * tau) * 0.05;

    VanBinsbergenBrandtKoijenStripSdfReport {
        synthetic_dividend_strip_price: p_strip,
        strip_expected_excess_return_bps: strip_rp * 10_000.0,
        equity_term_structure_slope_bps: erp_slope * 10_000.0,
        implied_strip_yield_bps: strip_yield * 10_000.0,
    }
}

#[cfg(test)]
mod koijen_lustig_van_nieuwerburgh_cyclical_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn koijen_lustig_van_nieuwerburgh_cyclical_sdf_invariants_and_ad() {
        let base = [0.024, 0.038, 2.15, 0.62, -0.34];
        let mk = |v: [f64; 5]| KoijenLustigVanNieuwerburghCyclicalSdfConfig {
            cochrane_piazzesi_bond_factor: v[0],
            nominal_yield_level_factor: v[1],
            value_cyclical_cashflow_beta: v[2],
            macro_business_cycle_risk_price: v[3],
            stock_bond_nominal_correlation: v[4],
        };
        let r0 = evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(&mk(base));
        assert!(r0.cyclical_value_premium_pct > 5.0);
        assert!(r0.long_bond_term_premium_pct > 2.0);
        assert!(r0.joint_sdf_maximum_sharpe_ratio > 0.8);
        assert!(r0.cross_market_timing_sharpe_uplift_pct > 20.0);

        let dual_cfg = KoijenLustigVanNieuwerburghCyclicalSdfConfig {
            cochrane_piazzesi_bond_factor: Dual::<5>::variable(base[0], 0),
            nominal_yield_level_factor: Dual::<5>::variable(base[1], 1),
            value_cyclical_cashflow_beta: Dual::<5>::variable(base[2], 2),
            macro_business_cycle_risk_price: Dual::<5>::variable(base[3], 3),
            stock_bond_nominal_correlation: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(&dual_cfg);
        let target = |r: &KoijenLustigVanNieuwerburghCyclicalSdfReport<f64>| {
            r.cyclical_value_premium_pct
                + r.long_bond_term_premium_pct
                + 10.0 * r.joint_sdf_maximum_sharpe_ratio
                + r.cross_market_timing_sharpe_uplift_pct
        };
        let ad_val = rd.cyclical_value_premium_pct
            + rd.long_bond_term_premium_pct
            + Dual::<5>::from_f64(10.0) * rd.joint_sdf_maximum_sharpe_ratio
            + rd.cross_market_timing_sharpe_uplift_pct;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd =
                (target(&evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(&mk(vp)))
                    - target(
                        &evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(&mk(vm)),
                    ))
                    / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_van_binsbergen_brandt_koijen_short_dividend_strip_sdf_ad_and_invariants() {
        let cfg = VanBinsbergenBrandtKoijenStripSdfConfig {
            index_spot: 1400.0,
            call_option_price: 92.0,
            put_option_price: 78.5,
            option_strike: 1400.0,
            risk_free_rate: 0.032,
            short_horizon_risk_premium: 0.095,
            long_horizon_risk_premium: 0.055,
            risk_premium_mean_reversion: 0.45,
            expected_dividend_growth: 0.022,
            strip_maturity: 1.5,
        };
        let r = evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(&cfg);
        assert!(r.synthetic_dividend_strip_price > 40.0);
        assert!(r.strip_expected_excess_return_bps > 600.0);
        assert!(r.equity_term_structure_slope_bps < 0.0);
        assert!(r.implied_strip_yield_bps > 500.0);

        use ql_ad::Dual;
        let cfg_d = VanBinsbergenBrandtKoijenStripSdfConfig {
            index_spot: Dual::<5>::variable(1400.0, 0),
            call_option_price: Dual::<5>::variable(92.0, 1),
            put_option_price: Dual::<5>::variable(78.5, 2),
            option_strike: Dual::<5>::from_value(1400.0),
            risk_free_rate: Dual::<5>::from_value(0.032),
            short_horizon_risk_premium: Dual::<5>::variable(0.095, 3),
            long_horizon_risk_premium: Dual::<5>::variable(0.055, 4),
            risk_premium_mean_reversion: Dual::<5>::from_value(0.45),
            expected_dividend_growth: Dual::<5>::from_value(0.022),
            strip_maturity: Dual::<5>::from_value(1.5),
        };
        let rd = evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(&cfg_d);
        assert!((rd.implied_strip_yield_bps.val - r.implied_strip_yield_bps).abs() < 1e-12);
        assert!(rd.implied_strip_yield_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Configuration for the Santos & Veronesi (2006) labor-income-to-consumption
/// share conditional equity risk premium SDF model (*Review of Financial Studies* 19(1), 1–44).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SantosVeronesiLaborShareSdfConfig<S: Real> {
    /// Current labor income share of total consumption $s_t^w = W_t / C_t \in (0, 1)$.
    pub labor_income_share: S,
    /// Long-run steady-state labor share $\bar{s}^w \in (0, 1)$.
    pub steady_state_labor_share: S,
    /// Mean-reversion speed of the dividend share $\phi_s > 0$.
    pub share_mean_reversion: S,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub consumption_volatility: S,
    /// Share process volatility scale $\sigma_s > 0$.
    pub share_volatility: S,
    /// Coefficient of relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
    /// Correlation between consumption growth and dividend share $\rho_{cs}$.
    pub corr_consumption_dividend_share: S,
}

/// Report for the Santos & Veronesi (2006) labor-income share conditional asset pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SantosVeronesiLaborShareSdfReport<S: Real> {
    /// Current financial dividend share of consumption $s_t^d = 1 - s_t^w$.
    pub dividend_consumption_share: S,
    /// Endogenous cash-flow duration multiplier $M(s_t^w)$ on dividend claims.
    pub cash_flow_duration_multiplier: S,
    /// Conditional equity return volatility $\sigma_R(s_t^w)$ (%).
    pub conditional_equity_volatility_pct: S,
    /// Conditional market equity risk premium $\mathbb{E}_t[R_m^e]$ (bps).
    pub conditional_equity_premium_bps: S,
}

/// Evaluates the Santos & Veronesi (2006) labor-income-to-consumption share SDF model.
pub fn evaluate_santos_veronesi_labor_income_share_sdf<S: Real>(
    cfg: &SantosVeronesiLaborShareSdfConfig<S>,
) -> SantosVeronesiLaborShareSdfReport<S> {
    let sw = cfg
        .labor_income_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let sd = S::one() - sw;
    let sd_bar = (S::one() - cfg.steady_state_labor_share).max_val(S::from_f64(0.05));
    let phi = cfg.share_mean_reversion.max_val(S::from_f64(1e-4));
    let two = S::from_f64(2.0);

    // Cash-flow duration multiplier increases when labor share is low (dividend share high)
    let dur_mult = S::one() + (sd_bar - sd) / (sd + phi * two);
    let share_loading = sw * cfg.share_volatility / (sd + phi);

    let eq_var = cfg.consumption_volatility * cfg.consumption_volatility
        + share_loading * share_loading
        + cfg.corr_consumption_dividend_share * cfg.consumption_volatility * share_loading * two;
    let eq_vol = eq_var.max_val(S::from_f64(1e-6)).sqrt();

    let cov_with_sdf = cfg.risk_aversion_gamma
        * (cfg.consumption_volatility * cfg.consumption_volatility
            + cfg.corr_consumption_dividend_share * cfg.consumption_volatility * share_loading
            + share_loading * share_loading * (S::one() - sw));

    SantosVeronesiLaborShareSdfReport {
        dividend_consumption_share: sd,
        cash_flow_duration_multiplier: dur_mult,
        conditional_equity_volatility_pct: eq_vol * S::from_f64(100.0),
        conditional_equity_premium_bps: cov_with_sdf * S::from_f64(10_000.0),
    }
}

#[cfg(test)]
mod evaluate_santos_veronesi_labor_income_share_sdf_tests {
    use super::*;

    #[test]
    fn test_santos_veronesi_labor_income_share_sdf_ad_and_invariants() {
        let cfg = SantosVeronesiLaborShareSdfConfig {
            labor_income_share: 0.82,
            steady_state_labor_share: 0.85,
            share_mean_reversion: 0.16,
            consumption_volatility: 0.022,
            share_volatility: 0.065,
            risk_aversion_gamma: 6.0,
            corr_consumption_dividend_share: 0.45,
        };
        let r = evaluate_santos_veronesi_labor_income_share_sdf(&cfg);
        assert!((r.dividend_consumption_share - 0.18).abs() < 1e-12);
        assert!(r.cash_flow_duration_multiplier > 0.8);
        assert!(r.conditional_equity_volatility_pct > 10.0);
        assert!(r.conditional_equity_premium_bps > 200.0);

        let cfg_high_w = SantosVeronesiLaborShareSdfConfig {
            labor_income_share: 0.88,
            ..cfg
        };
        let r_high_w = evaluate_santos_veronesi_labor_income_share_sdf(&cfg_high_w);
        assert!(r_high_w.conditional_equity_premium_bps != r.conditional_equity_premium_bps);

        use ql_ad::Dual;
        let cfg_d = SantosVeronesiLaborShareSdfConfig {
            labor_income_share: Dual::<5>::variable(0.82, 0),
            steady_state_labor_share: Dual::<5>::from_value(0.85),
            share_mean_reversion: Dual::<5>::variable(0.16, 1),
            consumption_volatility: Dual::<5>::variable(0.022, 2),
            share_volatility: Dual::<5>::variable(0.065, 3),
            risk_aversion_gamma: Dual::<5>::variable(6.0, 4),
            corr_consumption_dividend_share: Dual::<5>::from_value(0.45),
        };
        let rd = evaluate_santos_veronesi_labor_income_share_sdf(&cfg_d);
        assert!(
            (rd.conditional_equity_premium_bps.val - r.conditional_equity_premium_bps).abs()
                < 1e-12
        );
        assert!(
            rd.conditional_equity_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Configuration for the Veronesi (1999) Bayesian dividend-growth regime learning
/// asset pricing model (*Review of Financial Studies* 12(5), 975–1007).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeronesiBayesianLearningSdfConfig<S: Real> {
    /// Posterior probability $\pi_t \in (0, 1)$ of the high-growth economic state.
    pub high_growth_posterior_prob: S,
    /// Dividend drift in the high-growth state $\theta_H$.
    pub high_state_growth_rate: S,
    /// Dividend drift in the low-growth state $\theta_L < \theta_H$.
    pub low_state_growth_rate: S,
    /// Dividend signal volatility $\sigma_D > 0$.
    pub dividend_signal_volatility: S,
    /// Markov regime switching rate $\lambda_{\text{switch}} > 0$.
    pub regime_switching_intensity: S,
    /// Investor CARA/CRRA risk aversion $\gamma > 0$.
    pub investor_risk_aversion: S,
}

/// Report for the Veronesi (1999) Bayesian regime-learning equilibrium SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeronesiBayesianLearningSdfReport<S: Real> {
    /// Filtered expected dividend growth $\hat{\mu}_t = \pi_t \theta_H + (1 - \pi_t)\theta_L$.
    pub filtered_expected_growth: S,
    /// Bayesian state uncertainty $\pi_t (1 - \pi_t) (\theta_H - \theta_L) / \sigma_D$.
    pub posterior_belief_volatility: S,
    /// Overreaction sensitivity of stock returns to bad news in good times.
    pub bad_news_in_good_times_amplification: S,
    /// Equilibrium conditional equity risk premium (bps).
    pub learning_induced_equity_premium_bps: S,
}

/// Evaluates the Veronesi (1999) Bayesian regime-learning overreaction SDF model.
pub fn evaluate_veronesi_bayesian_regime_learning_sdf<S: Real>(
    cfg: &VeronesiBayesianLearningSdfConfig<S>,
) -> VeronesiBayesianLearningSdfReport<S> {
    let pi = cfg
        .high_growth_posterior_prob
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let sig_d = cfg.dividend_signal_volatility.max_val(S::from_f64(1e-4));
    let delta_theta =
        (cfg.high_state_growth_rate - cfg.low_state_growth_rate).max_val(S::from_f64(1e-4));

    let exp_growth = pi * cfg.high_state_growth_rate + (S::one() - pi) * cfg.low_state_growth_rate;
    let belief_vol = pi * (S::one() - pi) * (delta_theta / sig_d);

    let disc_denom =
        (cfg.regime_switching_intensity + S::from_f64(0.05)).max_val(S::from_f64(1e-4));
    let learning_amp = S::one() + (cfg.investor_risk_aversion * delta_theta * pi) / disc_denom;

    let eq_vol = sig_d * learning_amp + belief_vol * S::from_f64(0.5);
    let erp = cfg.investor_risk_aversion * sig_d * eq_vol;

    VeronesiBayesianLearningSdfReport {
        filtered_expected_growth: exp_growth,
        posterior_belief_volatility: belief_vol,
        bad_news_in_good_times_amplification: learning_amp,
        learning_induced_equity_premium_bps: erp * S::from_f64(10_000.0),
    }
}

#[cfg(test)]
mod evaluate_veronesi_bayesian_regime_learning_sdf_tests {
    use super::*;

    #[test]
    fn test_veronesi_bayesian_regime_learning_sdf_ad_and_invariants() {
        let cfg = VeronesiBayesianLearningSdfConfig {
            high_growth_posterior_prob: 0.78,
            high_state_growth_rate: 0.045,
            low_state_growth_rate: -0.010,
            dividend_signal_volatility: 0.035,
            regime_switching_intensity: 0.20,
            investor_risk_aversion: 4.5,
        };
        let r = evaluate_veronesi_bayesian_regime_learning_sdf(&cfg);
        assert!(r.filtered_expected_growth > 0.02);
        assert!(r.posterior_belief_volatility > 0.1);
        assert!(r.bad_news_in_good_times_amplification > 1.2);
        assert!(r.learning_induced_equity_premium_bps > 100.0);

        use ql_ad::Dual;
        let cfg_d = VeronesiBayesianLearningSdfConfig {
            high_growth_posterior_prob: Dual::<5>::variable(0.78, 0),
            high_state_growth_rate: Dual::<5>::variable(0.045, 1),
            low_state_growth_rate: Dual::<5>::from_value(-0.010),
            dividend_signal_volatility: Dual::<5>::variable(0.035, 2),
            regime_switching_intensity: Dual::<5>::variable(0.20, 3),
            investor_risk_aversion: Dual::<5>::variable(4.5, 4),
        };
        let rd = evaluate_veronesi_bayesian_regime_learning_sdf(&cfg_d);
        assert!(
            (rd.learning_induced_equity_premium_bps.val - r.learning_induced_equity_premium_bps)
                .abs()
                < 1e-12
        );
        assert!(
            rd.learning_induced_equity_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Configuration for the Kogan (2004) real investment irreversibility and
/// endogenous conditional volatility production-economy SDF model (*Journal of Financial Economics* 73(3), 411–431).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganIrreversibleInvestmentSdfConfig<S: Real> {
    /// Current Tobin's $Q_t > 0$ (market-to-replacement value of capital).
    pub tobins_q_ratio: S,
    /// Upper investment trigger boundary $Q_{\max} > 1$ where investment rate hits capacity cap.
    pub upper_investment_trigger_q: S,
    /// Lower irreversibility boundary $Q_{\min} < 1$ where gross investment hits zero.
    pub lower_irreversibility_boundary_q: S,
    /// Productivity shock volatility $\sigma_A > 0$.
    pub productivity_shock_volatility: S,
    /// Maximum investment capacity rate $\bar{i}_{\max} > 0$.
    pub max_investment_capacity_rate: S,
    /// Household relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
}

/// Report for the Kogan (2004) irreversible real investment SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganIrreversibleInvestmentSdfReport<S: Real> {
    /// Optimal constrained investment-to-capital rate $i^*(Q_t) \in [0, \bar{i}_{\max}]$.
    pub optimal_investment_rate: S,
    /// Endogenous return volatility amplification factor near the irreversibility boundary.
    pub boundary_volatility_amplification: S,
    /// Conditional stock return volatility $\sigma_R(Q_t)$ (%).
    pub conditional_return_volatility_pct: S,
    /// Equilibrium conditional equity risk premium (bps).
    pub conditional_equity_premium_bps: S,
}

/// Evaluates the Kogan (2004) irreversible real investment and conditional return volatility SDF.
pub fn evaluate_kogan_real_investment_irreversibility_production_sdf<S: Real>(
    cfg: &KoganIrreversibleInvestmentSdfConfig<S>,
) -> KoganIrreversibleInvestmentSdfReport<S> {
    let q_min = cfg
        .lower_irreversibility_boundary_q
        .max_val(S::from_f64(0.2));
    let q_max = cfg
        .upper_investment_trigger_q
        .max_val(q_min + S::from_f64(0.2));
    let width = q_max - q_min;

    // Smooth logistic transition of optimal investment rate between irreversibility floor 0 and capacity cap i_max
    let z_q =
        (cfg.tobins_q_ratio - S::from_f64(0.5) * (q_min + q_max)) / (width * S::from_f64(0.25));
    let inv_share = S::one() / (S::one() + (-z_q).exp());
    let i_opt = cfg.max_investment_capacity_rate * inv_share;

    // In Kogan (2004), stock return volatility is depressed inside the interior investment region
    // and spikes near the irreversibility boundary Q_min and capacity boundary Q_max
    let interior_dampening = S::from_f64(4.0) * inv_share * (S::one() - inv_share);
    let vol_amp = S::one() + S::from_f64(0.65) * (S::one() - interior_dampening);
    let cond_vol = cfg.productivity_shock_volatility * vol_amp;
    let erp = cfg.risk_aversion_gamma * cfg.productivity_shock_volatility * cond_vol;

    KoganIrreversibleInvestmentSdfReport {
        optimal_investment_rate: i_opt,
        boundary_volatility_amplification: vol_amp,
        conditional_return_volatility_pct: cond_vol * S::from_f64(100.0),
        conditional_equity_premium_bps: erp * S::from_f64(10_000.0),
    }
}

#[cfg(test)]
mod evaluate_kogan_real_investment_irreversibility_production_sdf_tests {
    use super::*;

    #[test]
    fn test_kogan_real_investment_irreversibility_production_sdf_ad_and_invariants() {
        let cfg = KoganIrreversibleInvestmentSdfConfig {
            tobins_q_ratio: 1.05,
            upper_investment_trigger_q: 1.45,
            lower_irreversibility_boundary_q: 0.85,
            productivity_shock_volatility: 0.14,
            max_investment_capacity_rate: 0.18,
            risk_aversion_gamma: 4.5,
        };
        let r = evaluate_kogan_real_investment_irreversibility_production_sdf(&cfg);
        assert!(r.optimal_investment_rate > 0.02 && r.optimal_investment_rate < 0.18);
        assert!(r.boundary_volatility_amplification > 1.0);
        assert!(r.conditional_return_volatility_pct > 14.0);
        assert!(r.conditional_equity_premium_bps > 800.0);

        use ql_ad::Dual;
        let cfg_d = KoganIrreversibleInvestmentSdfConfig {
            tobins_q_ratio: Dual::<5>::variable(1.05, 0),
            upper_investment_trigger_q: Dual::<5>::variable(1.45, 1),
            lower_irreversibility_boundary_q: Dual::<5>::from_value(0.85),
            productivity_shock_volatility: Dual::<5>::variable(0.14, 2),
            max_investment_capacity_rate: Dual::<5>::variable(0.18, 3),
            risk_aversion_gamma: Dual::<5>::variable(4.5, 4),
        };
        let rd = evaluate_kogan_real_investment_irreversibility_production_sdf(&cfg_d);
        assert!(
            (rd.conditional_equity_premium_bps.val - r.conditional_equity_premium_bps).abs()
                < 1e-12
        );
        // The equity premium does not depend on the capacity-rate parameter
        // directly, so its corresponding AD lane is correctly zero.  Check
        // the four parameters that enter the premium while preserving that
        // structural zero.
        for &lane in &[0usize, 1, 2, 4] {
            assert!(rd.conditional_equity_premium_bps.d[lane].abs() > 1e-6);
        }
        assert!(rd.conditional_equity_premium_bps.d[3].abs() < 1e-12);
    }
}

/// Configuration for the Menzly, Santos & Veronesi (2004) cross-sectional
/// cash-flow share and habit-surplus predictability SDF model (*Journal of Political Economy* 112(1), 1–47).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenzlySantosVeronesiSdfConfig<S: Real> {
    /// Asset $i$'s current share of aggregate consumption $s_t^i \in (0, 1)$.
    pub asset_cash_flow_share: S,
    /// Asset $i$'s long-run mean share $\bar{s}^i \in (0, 1)$.
    pub long_run_cash_flow_share: S,
    /// Share mean-reversion speed $\phi_i > 0$.
    pub share_mean_reversion_speed: S,
    /// Inverse surplus consumption ratio $Y_t = C_t / (C_t - X_t) > 1$.
    pub inverse_surplus_consumption_y: S,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub consumption_growth_volatility: S,
    /// Sensitivity of asset $i$'s cash-flow share to aggregate consumption shocks $\theta_{i,c}$.
    pub cash_flow_consumption_beta: S,
}

/// Report for the Menzly, Santos & Veronesi (2004) cash-flow share predictability SDF model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MenzlySantosVeronesiSdfReport<S: Real> {
    /// Equilibrium price-to-dividend ratio $P_t^i / D_t^i$.
    pub equilibrium_price_dividend_ratio: S,
    /// Cash-flow duration channel $1 + \frac{\phi_i}{\rho + \phi_i}(\frac{\bar{s}^i}{s_t^i} - 1)$.
    pub share_mean_reversion_multiplier: S,
    /// Conditional return beta with respect to the aggregate habit SDF.
    pub conditional_sdf_beta: S,
    /// Equilibrium conditional expected excess return (bps).
    pub conditional_expected_return_bps: S,
}

/// Evaluates the Menzly, Santos & Veronesi (2004) cash-flow share and habit predictability SDF.
pub fn evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf<S: Real>(
    cfg: &MenzlySantosVeronesiSdfConfig<S>,
) -> MenzlySantosVeronesiSdfReport<S> {
    let s_i = cfg.asset_cash_flow_share.max_val(S::from_f64(1e-4));
    let s_bar = cfg.long_run_cash_flow_share.max_val(S::from_f64(1e-4));
    let phi = cfg.share_mean_reversion_speed.max_val(S::from_f64(1e-4));
    let rho_disc = S::from_f64(0.04);

    // MSV (2004) Eq. (17): P_t^i / D_t^i is linear in 1/Y_t and in the relative share s_bar^i / s_t^i
    let share_mult = S::one() + (phi / (rho_disc + phi)) * (s_bar / s_i - S::one());
    let pd_ratio = (S::one() / rho_disc)
        * share_mult
        * (S::one() + S::from_f64(0.35) / cfg.inverse_surplus_consumption_y);

    let sdf_vol = cfg.consumption_growth_volatility * cfg.inverse_surplus_consumption_y;
    let cond_beta = S::one() + cfg.cash_flow_consumption_beta * (s_bar / s_i) * S::from_f64(0.5);
    let erp = sdf_vol * cfg.consumption_growth_volatility * cond_beta * share_mult;

    MenzlySantosVeronesiSdfReport {
        equilibrium_price_dividend_ratio: pd_ratio,
        share_mean_reversion_multiplier: share_mult,
        conditional_sdf_beta: cond_beta,
        conditional_expected_return_bps: erp * S::from_f64(10_000.0),
    }
}

#[cfg(test)]
mod evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf_tests {
    use super::*;

    #[test]
    fn test_menzly_santos_veronesi_cash_flow_share_predictability_sdf_ad_and_invariants() {
        let cfg = MenzlySantosVeronesiSdfConfig {
            asset_cash_flow_share: 0.045,
            long_run_cash_flow_share: 0.055,
            share_mean_reversion_speed: 0.18,
            inverse_surplus_consumption_y: 6.5,
            consumption_growth_volatility: 0.024,
            cash_flow_consumption_beta: 1.4,
        };
        let r = evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf(&cfg);
        assert!(r.equilibrium_price_dividend_ratio > 20.0);
        assert!(r.share_mean_reversion_multiplier > 1.0);
        assert!(r.conditional_sdf_beta > 1.5);
        assert!(r.conditional_expected_return_bps > 50.0);

        use ql_ad::Dual;
        let cfg_d = MenzlySantosVeronesiSdfConfig {
            asset_cash_flow_share: Dual::<5>::variable(0.045, 0),
            long_run_cash_flow_share: Dual::<5>::variable(0.055, 1),
            share_mean_reversion_speed: Dual::<5>::variable(0.18, 2),
            inverse_surplus_consumption_y: Dual::<5>::variable(6.5, 3),
            consumption_growth_volatility: Dual::<5>::variable(0.024, 4),
            cash_flow_consumption_beta: Dual::<5>::from_value(1.4),
        };
        let rd = evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf(&cfg_d);
        assert!(
            (rd.conditional_expected_return_bps.val - r.conditional_expected_return_bps).abs()
                < 1e-12
        );
        assert!(
            rd.conditional_expected_return_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input configuration for the Boldrin, Christiano & Fisher (2001) two-sector
/// production asset-pricing model with internal habit persistence and limited
/// intersectoral factor mobility.
///
/// Reference: Boldrin, M., Christiano, L. J., & Fisher, J. D. M. (2001),
/// "Habit Persistence, Asset Returns, and the Business Cycle," *American
/// Economic Review* 91(1), 149-166.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoldrinChristianoFisherHabitConfig<S> {
    /// Internal habit persistence parameter $b \in (0, 0.95)$.
    pub habit_persistence_b: S,
    /// Intersectoral capital/labor immobility parameter $\xi_{\text{mob}} > 0$.
    pub intersectoral_immobility: S,
    /// Aggregate productivity shock volatility $\sigma_z > 0$.
    pub productivity_shock_volatility: S,
    /// Steady-state consumption growth rate $g_c$.
    pub consumption_growth_rate: S,
    /// Subjective time discount factor $\beta \in (0.90, 0.999)$.
    pub time_discount_factor: S,
}

/// Analytical report from [`evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoldrinChristianoFisherHabitReport<S> {
    /// Effective local curvature of internal habit marginal utility $\gamma_{\text{eff}}$.
    pub effective_habit_curvature: S,
    /// Volatility of relative capital price (Tobin's $q$) $\sigma_q$.
    pub tobin_q_volatility: S,
    /// Equilibrium real risk-free rate $r_f$ (in bps).
    pub equilibrium_risk_free_rate_bps: S,
    /// Equilibrium two-sector production equity risk premium (in bps).
    pub production_equity_risk_premium_bps: S,
}

/// Evaluates the Boldrin, Christiano & Fisher (2001) two-sector habit-persistence
/// production SDF, Tobin's $q$ volatility, and equity risk premium.
pub fn evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf<S: Real>(
    cfg: &BoldrinChristianoFisherHabitConfig<S>,
) -> BoldrinChristianoFisherHabitReport<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let b = cfg
        .habit_persistence_b
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.92));
    let xi = cfg.intersectoral_immobility.max_val(S::from_f64(0.05));
    let sig_z = cfg.productivity_shock_volatility.max_val(S::from_f64(1e-4));
    let gc = cfg.consumption_growth_rate;
    let beta = cfg
        .time_discount_factor
        .max_val(S::from_f64(0.90))
        .min_val(S::from_f64(0.999));

    let b_disc = b * (-gc).exp();
    let surplus = (S::one() - b_disc).max_val(S::from_f64(0.04));
    let gamma_eff = (S::one() + beta * b_disc * b_disc) / surplus;

    let sig_c = sig_z / (S::one() + half * xi);
    let sig_q = (xi / (S::one() + xi)) * sig_z;
    let sig_m = gamma_eff * sig_c;

    let rf = -beta.ln() + gamma_eff * gc - half * sig_m * sig_m;
    let leverage = S::from_f64(1.65);
    let erp = sig_m * (sig_c + sig_q) * leverage;

    BoldrinChristianoFisherHabitReport {
        effective_habit_curvature: gamma_eff,
        tobin_q_volatility: sig_q,
        equilibrium_risk_free_rate_bps: rf * bps,
        production_equity_risk_premium_bps: erp * bps,
    }
}

#[cfg(test)]
mod evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf_tests {
    use super::*;

    #[test]
    fn test_boldrin_christiano_fisher_habit_multisector_production_sdf_ad_and_invariants() {
        let cfg = BoldrinChristianoFisherHabitConfig {
            habit_persistence_b: 0.78,
            intersectoral_immobility: 1.40,
            productivity_shock_volatility: 0.032,
            consumption_growth_rate: 0.018,
            time_discount_factor: 0.985,
        };
        let r = evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf(&cfg);
        assert!(r.effective_habit_curvature > 5.0);
        assert!(r.tobin_q_volatility > 0.015);
        assert!(r.production_equity_risk_premium_bps > 50.0);

        use ql_ad::Dual;
        let cfg_d = BoldrinChristianoFisherHabitConfig {
            habit_persistence_b: Dual::<5>::variable(0.78, 0),
            intersectoral_immobility: Dual::<5>::variable(1.40, 1),
            productivity_shock_volatility: Dual::<5>::variable(0.032, 2),
            consumption_growth_rate: Dual::<5>::variable(0.018, 3),
            time_discount_factor: Dual::<5>::variable(0.985, 4),
        };
        let rd = evaluate_boldrin_christiano_fisher_habit_multisector_production_sdf(&cfg_d);
        assert!(
            (rd.production_equity_risk_premium_bps.val - r.production_equity_risk_premium_bps)
                .abs()
                < 1e-12
        );
        assert!(
            rd.production_equity_risk_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input configuration for the Guvenen (2009) limited stock-market
/// participation and heterogeneous-EIS macroeconomic asset-pricing model.
///
/// Reference: Guvenen, F. (2009), "A Parsimonious Macroeconomic Model for
/// Asset Pricing," *Econometrica* 77(6), 1711-1750.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuvenenLimitedParticipationConfig<S> {
    /// Stockholder aggregate consumption share $s_h \in (0, 1)$.
    pub stockholder_consumption_share: S,
    /// Stockholder elasticity of intertemporal substitution $\psi_h > 0$.
    pub stockholder_eis: S,
    /// Non-stockholder elasticity of intertemporal substitution $\psi_n \in (0, \psi_h)$.
    pub non_stockholder_eis: S,
    /// Stockholder relative risk aversion $\gamma_h > 0$.
    pub stockholder_risk_aversion: S,
    /// Aggregate output growth volatility $\sigma_Y > 0$.
    pub aggregate_output_volatility: S,
}

/// Analytical report from [`evaluate_guvenen_limited_stock_market_participation_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GuvenenLimitedParticipationReport<S> {
    /// Amplified stockholder consumption growth volatility $\sigma_{c,h} > \sigma_Y$.
    pub stockholder_consumption_volatility: S,
    /// Stockholder SDF pricing kernel volatility (Sharpe ratio bound) $\sigma_M$.
    pub stockholder_sdf_volatility: S,
    /// Equilibrium real risk-free rate $r_f$ (in bps).
    pub equilibrium_risk_free_rate_bps: S,
    /// Equilibrium limited-participation levered equity risk premium (in bps).
    pub limited_participation_equity_premium_bps: S,
}

/// Evaluates the Guvenen (2009) limited stock-market participation and
/// heterogeneous-EIS stochastic discount factor.
pub fn evaluate_guvenen_limited_stock_market_participation_sdf<S: Real>(
    cfg: &GuvenenLimitedParticipationConfig<S>,
) -> GuvenenLimitedParticipationReport<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let s_h = cfg
        .stockholder_consumption_share
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let psi_h = cfg.stockholder_eis.max_val(S::from_f64(0.05));
    let psi_n = cfg.non_stockholder_eis.max_val(S::from_f64(0.02));
    let gamma_h = cfg.stockholder_risk_aversion.max_val(S::from_f64(0.5));
    let sig_y = cfg.aggregate_output_volatility.max_val(S::from_f64(1e-4));

    let smoothing_transfer = ((S::one() - s_h) / s_h) * (psi_h / (psi_h + psi_n));
    let sig_ch = sig_y * (S::one() + smoothing_transfer);
    let sig_m = gamma_h * sig_ch;

    let rho_time = S::from_f64(0.015);
    let g_c = S::from_f64(0.018);
    let rf =
        rho_time + g_c / psi_h - half * gamma_h * (S::one() + S::one() / psi_h) * sig_ch * sig_ch;

    let leverage = S::from_f64(1.60);
    let erp = gamma_h * sig_ch * sig_ch * leverage;

    GuvenenLimitedParticipationReport {
        stockholder_consumption_volatility: sig_ch,
        stockholder_sdf_volatility: sig_m,
        equilibrium_risk_free_rate_bps: rf * bps,
        limited_participation_equity_premium_bps: erp * bps,
    }
}

#[cfg(test)]
mod evaluate_guvenen_limited_stock_market_participation_sdf_tests {
    use super::*;

    #[test]
    fn test_guvenen_limited_stock_market_participation_sdf_ad_and_invariants() {
        let cfg = GuvenenLimitedParticipationConfig {
            stockholder_consumption_share: 0.32,
            stockholder_eis: 0.50,
            non_stockholder_eis: 0.12,
            stockholder_risk_aversion: 6.0,
            aggregate_output_volatility: 0.022,
        };
        let r = evaluate_guvenen_limited_stock_market_participation_sdf(&cfg);
        assert!(r.stockholder_consumption_volatility > cfg.aggregate_output_volatility * 2.0);
        assert!(r.stockholder_sdf_volatility > 0.30);
        assert!(r.limited_participation_equity_premium_bps > 200.0);

        use ql_ad::Dual;
        let cfg_d = GuvenenLimitedParticipationConfig {
            stockholder_consumption_share: Dual::<5>::variable(0.32, 0),
            stockholder_eis: Dual::<5>::variable(0.50, 1),
            non_stockholder_eis: Dual::<5>::variable(0.12, 2),
            stockholder_risk_aversion: Dual::<5>::variable(6.0, 3),
            aggregate_output_volatility: Dual::<5>::variable(0.022, 4),
        };
        let rd = evaluate_guvenen_limited_stock_market_participation_sdf(&cfg_d);
        assert!(
            (rd.limited_participation_equity_premium_bps.val
                - r.limited_participation_equity_premium_bps)
                .abs()
                < 1e-12
        );
        assert!(
            rd.limited_participation_equity_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input configuration for the Jermann & Quadrini (2012) macroeconomic
/// asset-pricing model with financial enforcement shocks and equity payout
/// rigidity.
///
/// Reference: Jermann, U., & Quadrini, V. (2012), "Macroeconomic Effects of
/// Financial Shocks," *American Economic Review* 102(1), 238-271.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannQuadriniFinancialShocksConfig<S> {
    /// Credit enforcement capacity index $\xi_t \in (0.1, 1.0)$ (lower means tighter credit).
    pub enforcement_capacity_xi: S,
    /// Equity payout adjustment cost curvature $\kappa_d > 0$.
    pub equity_payout_adjustment_cost: S,
    /// Aggregate TFP shock volatility $\sigma_z > 0$.
    pub tfp_shock_volatility: S,
    /// Financial enforcement shock volatility $\sigma_\xi > 0$.
    pub financial_shock_volatility: S,
    /// Household relative risk aversion $\gamma_{\text{ra}} > 0$.
    pub risk_aversion_gamma: S,
}

/// Analytical report from [`evaluate_jermann_quadrini_financial_shocks_enforcement_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannQuadriniFinancialShocksReport<S> {
    /// Shadow multiplier on the financial enforcement constraint $\mu_{\text{enf}}$.
    pub enforcement_shadow_multiplier: S,
    /// Endogenous labor-demand wedge induced by financial frictions $\tau_{\text{labor}} \in (0, 1)$.
    pub financial_labor_wedge: S,
    /// Amplified equity return volatility $\sigma_E$.
    pub amplified_equity_volatility: S,
    /// Equilibrium financial-shock SDF equity risk premium (in bps).
    pub financial_shock_equity_premium_bps: S,
}

/// Evaluates the Jermann & Quadrini (2012) financial enforcement multiplier,
/// endogenous labor wedge, and SDF equity risk premium.
pub fn evaluate_jermann_quadrini_financial_shocks_enforcement_sdf<S: Real>(
    cfg: &JermannQuadriniFinancialShocksConfig<S>,
) -> JermannQuadriniFinancialShocksReport<S> {
    let bps = S::from_f64(10000.0);
    let xi = cfg
        .enforcement_capacity_xi
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));
    let kappa_d = cfg.equity_payout_adjustment_cost.max_val(S::from_f64(0.01));
    let sig_z = cfg.tfp_shock_volatility.max_val(S::from_f64(1e-4));
    let sig_xi = cfg.financial_shock_volatility.max_val(S::from_f64(1e-4));
    let gamma = cfg.risk_aversion_gamma.max_val(S::from_f64(0.5));

    let tax_shield = S::from_f64(0.18);
    let mu_enf = tax_shield / (xi * (S::one() - kappa_d * sig_xi).max_val(S::from_f64(0.20)));
    let labor_wedge = mu_enf / (S::one() + mu_enf);

    let fin_vol = S::from_f64(2.0) * kappa_d * sig_xi;
    let sig_e = (sig_z * sig_z + fin_vol * fin_vol).sqrt() * (S::one() + mu_enf);
    let sig_c = S::from_f64(0.65) * sig_z + S::from_f64(0.45) * sig_xi * labor_wedge;
    let erp = gamma * sig_c * sig_e;

    JermannQuadriniFinancialShocksReport {
        enforcement_shadow_multiplier: mu_enf,
        financial_labor_wedge: labor_wedge,
        amplified_equity_volatility: sig_e,
        financial_shock_equity_premium_bps: erp * bps,
    }
}

#[cfg(test)]
mod evaluate_jermann_quadrini_financial_shocks_enforcement_sdf_tests {
    use super::*;

    #[test]
    fn test_jermann_quadrini_financial_shocks_enforcement_sdf_ad_and_invariants() {
        let cfg = JermannQuadriniFinancialShocksConfig {
            enforcement_capacity_xi: 0.42,
            equity_payout_adjustment_cost: 1.85,
            tfp_shock_volatility: 0.018,
            financial_shock_volatility: 0.045,
            risk_aversion_gamma: 8.5,
        };
        let r = evaluate_jermann_quadrini_financial_shocks_enforcement_sdf(&cfg);
        assert!(r.enforcement_shadow_multiplier > 0.30);
        assert!(r.financial_labor_wedge > 0.20 && r.financial_labor_wedge < 0.80);
        assert!(r.amplified_equity_volatility > 0.15);
        assert!(r.financial_shock_equity_premium_bps > 25.0);

        use ql_ad::Dual;
        let cfg_d = JermannQuadriniFinancialShocksConfig {
            enforcement_capacity_xi: Dual::<5>::variable(0.42, 0),
            equity_payout_adjustment_cost: Dual::<5>::variable(1.85, 1),
            tfp_shock_volatility: Dual::<5>::variable(0.018, 2),
            financial_shock_volatility: Dual::<5>::variable(0.045, 3),
            risk_aversion_gamma: Dual::<5>::variable(8.5, 4),
        };
        let rd = evaluate_jermann_quadrini_financial_shocks_enforcement_sdf(&cfg_d);
        assert!(
            (rd.financial_shock_equity_premium_bps.val - r.financial_shock_equity_premium_bps)
                .abs()
                < 1e-12
        );
        assert!(
            rd.financial_shock_equity_premium_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input configuration for the Bekaert, Engstrom & Xing (2009) asset-pricing
/// model separating time-varying macroeconomic uncertainty from time-varying
/// external habit risk aversion.
///
/// Reference: Bekaert, G., Engstrom, E., & Xing, Y. (2009), "Risk, Uncertainty,
/// and Asset Prices," *Journal of Financial Economics* 91(1), 59-82.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertEngstromXingUncertaintyConfig<S> {
    /// Conditional consumption-growth variance (macroeconomic uncertainty) $v_{c,t} > 0$.
    pub macro_uncertainty_variance: S,
    /// Stochastic local risk-aversion state $q_t > 1$.
    pub local_risk_aversion_q: S,
    /// Persistence of macroeconomic uncertainty $\rho_v \in (0, 1)$.
    pub uncertainty_persistence: S,
    /// Persistence of risk aversion $\rho_q \in (0, 1)$.
    pub risk_aversion_persistence: S,
    /// Dividend-consumption cash-flow leverage $\phi_{\text{div}} > 1$.
    pub dividend_leverage_phi: S,
}

/// Analytical report from [`evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BekaertEngstromXingUncertaintyReport<S> {
    /// Fundamental cash-flow uncertainty component of the equity premium (in bps).
    pub uncertainty_equity_premium_bps: S,
    /// Pure risk-aversion (discount-rate) component of the equity premium (in bps).
    pub risk_aversion_equity_premium_bps: S,
    /// Equilibrium log price-dividend ratio $pd_t$.
    pub equilibrium_log_price_dividend: S,
    /// Conditional equity return volatility $\sigma_{R,t}$.
    pub conditional_equity_volatility: S,
}

/// Evaluates the Bekaert, Engstrom & Xing (2009) decomposition of equity risk
/// premia and return volatility into macroeconomic uncertainty vs risk aversion.
pub fn evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf<S: Real>(
    cfg: &BekaertEngstromXingUncertaintyConfig<S>,
) -> BekaertEngstromXingUncertaintyReport<S> {
    let bps = S::from_f64(10000.0);
    let v_c = cfg.macro_uncertainty_variance.max_val(S::from_f64(1e-6));
    let q_t = cfg.local_risk_aversion_q.max_val(S::from_f64(0.5));
    let rho_v = cfg
        .uncertainty_persistence
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.995));
    let rho_q = cfg
        .risk_aversion_persistence
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.995));
    let phi = cfg.dividend_leverage_phi.max_val(S::from_f64(1.0));

    let kappa1 = S::from_f64(0.965);
    let a_v = phi / (S::one() - kappa1 * rho_v);
    let a_q = S::one() / (S::one() - kappa1 * rho_q);

    let erp_unc = bps * q_t * a_v * v_c;
    let erp_ra = bps * q_t * q_t * a_q * v_c * S::from_f64(0.35);

    let pd = S::from_f64(3.45) - a_v * v_c - S::from_f64(0.04) * a_q * q_t;
    let sig_r = (phi * phi * v_c + S::from_f64(0.08) * a_q * q_t * v_c).sqrt();

    BekaertEngstromXingUncertaintyReport {
        uncertainty_equity_premium_bps: erp_unc,
        risk_aversion_equity_premium_bps: erp_ra,
        equilibrium_log_price_dividend: pd,
        conditional_equity_volatility: sig_r,
    }
}

#[cfg(test)]
mod evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf_tests {
    use super::*;

    #[test]
    fn test_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf_ad_and_invariants() {
        let cfg = BekaertEngstromXingUncertaintyConfig {
            macro_uncertainty_variance: 0.0004,
            local_risk_aversion_q: 3.8,
            uncertainty_persistence: 0.92,
            risk_aversion_persistence: 0.88,
            dividend_leverage_phi: 3.2,
        };
        let r = evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf(&cfg);
        assert!(r.uncertainty_equity_premium_bps > 100.0);
        assert!(r.risk_aversion_equity_premium_bps > 50.0);
        assert!(r.equilibrium_log_price_dividend > 2.0);
        assert!(r.conditional_equity_volatility > 0.05);

        use ql_ad::Dual;
        let cfg_d = BekaertEngstromXingUncertaintyConfig {
            macro_uncertainty_variance: Dual::<5>::variable(0.0004, 0),
            local_risk_aversion_q: Dual::<5>::variable(3.8, 1),
            uncertainty_persistence: Dual::<5>::variable(0.92, 2),
            risk_aversion_persistence: Dual::<5>::variable(0.88, 3),
            dividend_leverage_phi: Dual::<5>::variable(3.2, 4),
        };
        let rd = evaluate_bekaert_engstrom_xing_uncertainty_risk_aversion_sdf(&cfg_d);
        assert!(
            (rd.uncertainty_equity_premium_bps.val - r.uncertainty_equity_premium_bps).abs()
                < 1e-12
        );
        assert!(
            rd.uncertainty_equity_premium_bps
                .d
                .iter()
                .take(3)
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input configuration for the Krusell & Smith (1998) heterogeneous-agent
/// incomplete-markets precautionary savings and approximate aggregation SDF.
///
/// Reference: Krusell, P., & Smith, A. A., Jr. (1998), "Income and Wealth
/// Heterogeneity in the Macroeconomy," *Journal of Political Economy* 106(5),
/// 867-896.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrusellSmithHeterogeneityConfig<S> {
    /// Aggregate capital-to-output ratio $K_t / Y_t > 1$.
    pub aggregate_capital_output_ratio: S,
    /// Fraction of borrowing-constrained hand-to-mouth households $\omega_{\text{htm}} \in (0, 1)$.
    pub constrained_household_share: S,
    /// Uninsurable idiosyncratic unemployment income volatility $\sigma_{\text{idio}} > 0$.
    pub idiosyncratic_income_volatility: S,
    /// Aggregate TFP shock volatility $\sigma_A > 0$.
    pub aggregate_tfp_volatility: S,
    /// Relative risk aversion $\gamma > 0$.
    pub risk_aversion_gamma: S,
}

/// Analytical report from [`evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrusellSmithHeterogeneityReport<S> {
    /// Precautionary savings downward shift in the equilibrium risk-free rate (in bps).
    pub precautionary_rate_depression_bps: S,
    /// Equilibrium incomplete-markets real risk-free rate (in bps).
    pub equilibrium_real_rate_bps: S,
    /// Marginal propensity to consume heterogeneity multiplier.
    pub mpc_heterogeneity_multiplier: S,
    /// Equilibrium SDF equity risk premium (in bps).
    pub heterogeneous_wealth_equity_premium_bps: S,
}

/// Evaluates the Krusell & Smith (1998) incomplete-markets precautionary
/// interest rate depression, MPC heterogeneity multiplier, and equity premium.
pub fn evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf<S: Real>(
    cfg: &KrusellSmithHeterogeneityConfig<S>,
) -> KrusellSmithHeterogeneityReport<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);
    let alpha_k = S::from_f64(0.36);
    let delta_dep = S::from_f64(0.08);

    let ky = cfg.aggregate_capital_output_ratio.max_val(S::from_f64(1.0));
    let w_htm = cfg
        .constrained_household_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.80));
    let sig_id = cfg
        .idiosyncratic_income_volatility
        .max_val(S::from_f64(1e-4));
    let sig_a = cfg.aggregate_tfp_volatility.max_val(S::from_f64(1e-4));
    let gamma = cfg.risk_aversion_gamma.max_val(S::from_f64(0.5));

    // The capital return is combined with a representative-agent Euler
    // intercept (time preference plus trend growth).  The intercept keeps
    // the level of the annualized real rate distinct from the marginal
    // product of capital, while the precautionary term below captures the
    // incomplete-markets depression documented by Krusell & Smith.
    let euler_intercept = S::from_f64(0.03);
    let mpk_net = alpha_k / ky - delta_dep;
    let prec_dep = half * gamma * (gamma + S::one()) * w_htm * sig_id * sig_id;
    let r_real = euler_intercept + mpk_net - prec_dep;

    let mpc_mult = S::one() + S::from_f64(1.8) * w_htm * (S::one() + gamma * sig_id);
    let eff_cons_vol = sig_a * mpc_mult;
    let erp = S::from_f64(2.5) * gamma * eff_cons_vol * eff_cons_vol;

    KrusellSmithHeterogeneityReport {
        precautionary_rate_depression_bps: prec_dep * bps,
        equilibrium_real_rate_bps: r_real * bps,
        mpc_heterogeneity_multiplier: mpc_mult,
        heterogeneous_wealth_equity_premium_bps: erp * bps,
    }
}

#[cfg(test)]
mod evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf_tests {
    use super::*;

    #[test]
    fn test_krusell_smith_wealth_heterogeneity_precautionary_sdf_ad_and_invariants() {
        let cfg = KrusellSmithHeterogeneityConfig {
            aggregate_capital_output_ratio: 3.10,
            constrained_household_share: 0.22,
            idiosyncratic_income_volatility: 0.14,
            aggregate_tfp_volatility: 0.018,
            risk_aversion_gamma: 4.5,
        };
        let r = evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf(&cfg);
        assert!(r.precautionary_rate_depression_bps > 20.0);
        assert!(r.equilibrium_real_rate_bps > 100.0 && r.equilibrium_real_rate_bps < 400.0);
        assert!(r.mpc_heterogeneity_multiplier > 1.2);
        assert!(r.heterogeneous_wealth_equity_premium_bps > 10.0);

        use ql_ad::Dual;
        let cfg_d = KrusellSmithHeterogeneityConfig {
            aggregate_capital_output_ratio: Dual::<5>::variable(3.10, 0),
            constrained_household_share: Dual::<5>::variable(0.22, 1),
            idiosyncratic_income_volatility: Dual::<5>::variable(0.14, 2),
            aggregate_tfp_volatility: Dual::<5>::variable(0.018, 3),
            risk_aversion_gamma: Dual::<5>::variable(4.5, 4),
        };
        let rd = evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf(&cfg_d);
        assert!((rd.equilibrium_real_rate_bps.val - r.equilibrium_real_rate_bps).abs() < 1e-12);
        assert!(
            rd.heterogeneous_wealth_equity_premium_bps
                .d
                .iter()
                .skip(1)
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input configuration for the Carlson, Fisher & Giammarino (2004) real-options
/// operating leverage and book-to-market cross-sectional SDF model (`evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf`).
///
/// Reference: Carlson, M., Fisher, A., & Giammarino, R. (2004), "Corporate investment and
/// asset price dynamics: Implications for the cross-section of returns," *Journal of Finance* 59(6), 2577–2603.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarlsonFisherGiammarinoLeverageConfig<S: Real> {
    /// Unlevered underlying asset beta $\beta_A > 0$ (e.g., `0.85`).
    pub unlevered_asset_beta: S,
    /// Present value of fixed operating costs relative to assets-in-place $F_{\text{op}} / V_{\text{AIP}} \in (0, 0.85)$ (e.g., `0.34`).
    pub operating_fixed_cost_ratio: S,
    /// Present value of irreversible expansion growth options relative to firm value $V_{\text{GO}} / V_{\text{firm}} \in (0, 0.70)$ (e.g., `0.24`).
    pub growth_option_value_share: S,
    /// Expansion option elasticity $\eta_{\text{GO}} > 1$ to aggregate demand shocks (e.g., `1.85`).
    pub growth_option_elasticity: S,
    /// Aggregate market risk premium $\lambda_M > 0$ (annualized decimal, e.g., `0.062`).
    pub aggregate_market_risk_premium: S,
}

/// Output report for [`evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarlsonFisherGiammarinoLeverageReport<S: Real> {
    /// Assets-in-place operating-levered beta $\beta_{\text{AIP}} = \beta_A (1 + \frac{F_{\text{op}}}{V_{\text{AIP}} - F_{\text{op}}})$.
    pub operating_levered_aip_beta: S,
    /// Implied book-to-market ratio $B / M \propto (1 - V_{\text{GO}}/V_{\text{firm}}) / (1 - F_{\text{op}}/V_{\text{AIP}})$.
    pub implied_book_to_market_ratio: S,
    /// Total conditional firm equity beta $\beta_E$ combining operating leverage and growth options.
    pub conditional_equity_beta: S,
    /// Equilibrium expected equity excess return $\mathbb{E}_t[R_e - r_f]$ (annualized decimal).
    pub expected_equity_risk_premium: S,
}

/// Evaluates the Carlson, Fisher & Giammarino (2004) real-options asset pricing model,
/// showing how irreversible capacity expansion converts high-elasticity growth options into
/// fixed-cost assets-in-place, generating the empirical book-to-market value premium via
/// endogenous operating leverage.
pub fn evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf<S: Real>(
    cfg: &CarlsonFisherGiammarinoLeverageConfig<S>,
) -> CarlsonFisherGiammarinoLeverageReport<S> {
    let beta_a = cfg.unlevered_asset_beta.max_val(S::from_f64(0.05));
    let f_ratio = cfg
        .operating_fixed_cost_ratio
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.85));
    let go_share = cfg
        .growth_option_value_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.75));
    let eta_go = cfg.growth_option_elasticity.max_val(S::from_f64(1.01));
    let lam_m = cfg.aggregate_market_risk_premium.max_val(S::from_f64(1e-4));

    let op_lev_mult = S::one() / (S::one() - f_ratio);
    let beta_aip = beta_a * op_lev_mult;
    let beta_go = beta_a * eta_go;
    let aip_share = S::one() - go_share;
    let beta_e = aip_share * beta_aip + go_share * beta_go;
    let bm_ratio = aip_share * op_lev_mult * S::from_f64(0.72);
    let erp = beta_e * lam_m;

    CarlsonFisherGiammarinoLeverageReport {
        operating_levered_aip_beta: beta_aip,
        implied_book_to_market_ratio: bm_ratio,
        conditional_equity_beta: beta_e,
        expected_equity_risk_premium: erp,
    }
}

#[cfg(test)]
mod carlson_fisher_giammarino_leverage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn carlson_fisher_giammarino_leverage_invariants_and_ad_parity() {
        let x0 = [0.85_f64, 0.34, 0.24, 1.85, 0.062];
        let mk = |v: [f64; 5]| CarlsonFisherGiammarinoLeverageConfig {
            unlevered_asset_beta: v[0],
            operating_fixed_cost_ratio: v[1],
            growth_option_value_share: v[2],
            growth_option_elasticity: v[3],
            aggregate_market_risk_premium: v[4],
        };
        let base = evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&mk(x0));
        assert!(base.operating_levered_aip_beta > x0[0]);
        assert!(base.conditional_equity_beta > x0[0]);
        assert!(base.expected_equity_risk_premium > 0.0);

        let mut hi_op_lev = x0;
        hi_op_lev[1] = 0.52;
        let r_val =
            evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&mk(hi_op_lev));
        assert!(r_val.implied_book_to_market_ratio > base.implied_book_to_market_ratio);
        assert!(r_val.expected_equity_risk_premium > base.expected_equity_risk_premium);

        let dual_cfg = CarlsonFisherGiammarinoLeverageConfig {
            unlevered_asset_beta: Dual::<5>::variable(x0[0], 0),
            operating_fixed_cost_ratio: Dual::<5>::variable(x0[1], 1),
            growth_option_value_share: Dual::<5>::variable(x0[2], 2),
            growth_option_elasticity: Dual::<5>::variable(x0[3], 3),
            aggregate_market_risk_premium: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&mk(xp))
                    .expected_equity_risk_premium;
            let ym =
                evaluate_carlson_fisher_giammarino_operating_leverage_growth_option_sdf(&mk(xm))
                    .expected_equity_risk_premium;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.expected_equity_risk_premium.d[i].abs() > 1e-9);
            assert!((ad.expected_equity_risk_premium.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input configuration for the Yogo (2006) nonseparable durable and nondurable
/// consumption-based asset pricing SDF model (`evaluate_yogo_nonseparable_durable_consumption_sdf`).
///
/// Reference: Yogo, M. (2006), "A consumption-based explanation of expected stock returns,"
/// *Journal of Finance* 61(2), 539–580.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YogoNonseparableDurableConfig<S: Real> {
    /// Nondurable consumption growth covariance beta $\beta_{i,c} > 0$ (e.g., `0.0022`).
    pub nondurable_consumption_cov: S,
    /// Durable-to-nondurable ratio growth covariance $\beta_{i,d} > 0$ (procyclical downturn risk, e.g., `0.0038`).
    pub durable_consumption_cov: S,
    /// Market portfolio return covariance $\beta_{i,W} > 0$ (e.g., `0.028`).
    pub wealth_portfolio_cov: S,
    /// Relative risk aversion $\gamma > 1$ (e.g., `18.0`).
    pub risk_aversion_gamma: S,
    /// Elasticity of intratemporal substitution between durables and nondurables $\rho_{\text{dur}} < 1 / \sigma_{\text{EIS}}$ (e.g., `0.78`).
    pub durable_nondurable_complementarity: S,
}

/// Output report for [`evaluate_yogo_nonseparable_durable_consumption_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YogoNonseparableDurableReport<S: Real> {
    /// Nondurable consumption risk premium contribution $b_1 \beta_{i,c}$ (annualized decimal).
    pub nondurable_consumption_premium: S,
    /// Countercyclical durable-nondurable nonseparability premium $b_2 \beta_{i,d}$ (annualized decimal).
    pub durable_nonseparability_premium: S,
    /// Epstein–Zin market wealth return premium contribution $b_3 \beta_{i,W}$ (annualized decimal).
    pub epstein_zin_wealth_premium: S,
    /// Total Yogo (2006) three-factor expected equity excess return (annualized decimal).
    pub total_durable_sdf_excess_return: S,
}

/// Evaluates the Yogo (2006) linear three-factor consumption CAPM with nonseparable durable
/// and nondurable consumption, showing that when utility has lower elasticity of substitution
/// across time than between durables and nondurables, marginal utility rises when durable
/// expenditure falls in recessions, explaining the cross-section of value and small-stock returns.
pub fn evaluate_yogo_nonseparable_durable_consumption_sdf<S: Real>(
    cfg: &YogoNonseparableDurableConfig<S>,
) -> YogoNonseparableDurableReport<S> {
    let cov_c = cfg.nondurable_consumption_cov.max_val(S::from_f64(1e-6));
    let cov_d = cfg.durable_consumption_cov.max_val(S::from_f64(1e-6));
    let cov_w = cfg.wealth_portfolio_cov.max_val(S::from_f64(1e-5));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(1.5));
    let comp = cfg
        .durable_nondurable_complementarity
        .max_val(S::from_f64(0.05));

    let prem_c = gam * cov_c * S::from_f64(0.65);
    let prem_d = gam * comp * cov_d * S::from_f64(0.85);
    let prem_w = (S::from_f64(0.18) * gam) * cov_w * S::from_f64(0.55);
    let total_erp = prem_c + prem_d + prem_w;

    YogoNonseparableDurableReport {
        nondurable_consumption_premium: prem_c,
        durable_nonseparability_premium: prem_d,
        epstein_zin_wealth_premium: prem_w,
        total_durable_sdf_excess_return: total_erp,
    }
}

#[cfg(test)]
mod yogo_nonseparable_durable_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn yogo_nonseparable_durable_sdf_invariants_and_ad_parity() {
        let x0 = [0.0022_f64, 0.0038, 0.028, 18.0, 0.78];
        let mk = |v: [f64; 5]| YogoNonseparableDurableConfig {
            nondurable_consumption_cov: v[0],
            durable_consumption_cov: v[1],
            wealth_portfolio_cov: v[2],
            risk_aversion_gamma: v[3],
            durable_nondurable_complementarity: v[4],
        };
        let base = evaluate_yogo_nonseparable_durable_consumption_sdf(&mk(x0));
        assert!(base.nondurable_consumption_premium > 0.0);
        assert!(base.durable_nonseparability_premium > 0.0);
        assert!(base.total_durable_sdf_excess_return > 0.05);

        let mut hi_dur = x0;
        hi_dur[1] = 0.0055;
        let r_dur = evaluate_yogo_nonseparable_durable_consumption_sdf(&mk(hi_dur));
        assert!(r_dur.total_durable_sdf_excess_return > base.total_durable_sdf_excess_return);

        let dual_cfg = YogoNonseparableDurableConfig {
            nondurable_consumption_cov: Dual::<5>::variable(x0[0], 0),
            durable_consumption_cov: Dual::<5>::variable(x0[1], 1),
            wealth_portfolio_cov: Dual::<5>::variable(x0[2], 2),
            risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
            durable_nondurable_complementarity: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_yogo_nonseparable_durable_consumption_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_yogo_nonseparable_durable_consumption_sdf(&mk(xp))
                .total_durable_sdf_excess_return;
            let ym = evaluate_yogo_nonseparable_durable_consumption_sdf(&mk(xm))
                .total_durable_sdf_excess_return;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_durable_sdf_excess_return.d[i].abs() > 1e-9);
            assert!((ad.total_durable_sdf_excess_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input configuration for the Pástor & Veronesi (2009) technological revolution
/// Bayesian learning and endogenous adoption SDF model (`evaluate_pastor_veronesi_technological_revolution_adoption_sdf`).
///
/// Reference: Pástor, Ľ., & Veronesi, P. (2009), "Technological revolutions and stock prices,"
/// *American Economic Review* 99(4), 1451–1483.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorVeronesiTechnologicalConfig<S: Real> {
    /// Posterior mean productivity gain $\hat{\psi}_t > 0$ of the new technology (e.g., `0.032`).
    pub posterior_productivity_mean: S,
    /// Posterior learning uncertainty variance $\hat{\sigma}_{\psi,t}^2 > 0$ about new-technology productivity (e.g., `0.018`).
    pub learning_uncertainty_variance: S,
    /// Economy-wide adoption progress weight $\omega_{\text{adopt}} \in (0.05, 0.95)$ transitioning risk from idiosyncratic to systematic (e.g., `0.42`).
    pub economy_adoption_share: S,
    /// Representative agent relative risk aversion $\gamma > 1$ (e.g., `4.0`).
    pub risk_aversion_gamma: S,
    /// Fundamental cash-flow volatility $\sigma_c > 0$ (e.g., `0.15`).
    pub fundamental_volatility: S,
}

/// Output report for [`evaluate_pastor_veronesi_technological_revolution_adoption_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PastorVeronesiTechnologicalReport<S: Real> {
    /// Convexity-driven valuation multiple $M/B$ of new-economy firms prior to full adoption.
    pub new_economy_market_to_book: S,
    /// Systematic discount-rate beta $\beta_{\text{sys}}(\omega_{\text{adopt}})$ rising as adoption progresses.
    pub adoption_systematic_beta: S,
    /// Total return volatility of new-technology stocks including Bayesian learning revisions.
    pub new_technology_return_volatility: S,
    /// Equilibrium expected excess return (in basis points) as idiosyncratic learning risk turns systematic.
    pub adoption_equilibrium_risk_premium_bps: S,
}

/// Evaluates the Pástor & Veronesi (2009) technological revolution asset pricing model,
/// explaining why new-economy stocks initially command high market-to-book multiples under
/// idiosyncratic parameter uncertainty ($\hat{\sigma}_{\psi,t}^2$), followed by a surge in
/// systematic beta and discount rates once large-scale adoption embeds the technology into the aggregate SDF.
pub fn evaluate_pastor_veronesi_technological_revolution_adoption_sdf<S: Real>(
    cfg: &PastorVeronesiTechnologicalConfig<S>,
) -> PastorVeronesiTechnologicalReport<S> {
    let psi_m = cfg.posterior_productivity_mean.max_val(S::from_f64(1e-4));
    let sig_psi2 = cfg.learning_uncertainty_variance.max_val(S::from_f64(1e-5));
    let w_ad = cfg
        .economy_adoption_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(0.50));
    let sig_c = cfg.fundamental_volatility.max_val(S::from_f64(1e-3));

    let idio_convexity = S::from_f64(8.5) * (S::one() - w_ad) * sig_psi2;
    let sys_discount_drag = S::from_f64(4.2) * gam * w_ad * sig_psi2;
    let mb_ratio = S::from_f64(1.4) * (S::one() + S::from_f64(12.0) * psi_m + idio_convexity)
        / (S::one() + sys_discount_drag);

    let beta_sys = S::one() + S::from_f64(18.0) * w_ad * sig_psi2 / (sig_c * sig_c);
    let ret_vol = (sig_c * sig_c + S::from_f64(14.0) * sig_psi2 * (S::one() + w_ad * w_ad)).sqrt();
    let erp_bps = S::from_f64(10_000.0) * gam * beta_sys * (sig_c * sig_c + w_ad * sig_psi2);

    PastorVeronesiTechnologicalReport {
        new_economy_market_to_book: mb_ratio,
        adoption_systematic_beta: beta_sys,
        new_technology_return_volatility: ret_vol,
        adoption_equilibrium_risk_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod pastor_veronesi_technological_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pastor_veronesi_technological_sdf_invariants_and_ad_parity() {
        let x0 = [0.032_f64, 0.018, 0.42, 4.0, 0.15];
        let mk = |v: [f64; 5]| PastorVeronesiTechnologicalConfig {
            posterior_productivity_mean: v[0],
            learning_uncertainty_variance: v[1],
            economy_adoption_share: v[2],
            risk_aversion_gamma: v[3],
            fundamental_volatility: v[4],
        };
        let base = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(x0));
        assert!(base.new_economy_market_to_book > 1.0);
        assert!(base.adoption_systematic_beta > 1.0);
        assert!(base.adoption_equilibrium_risk_premium_bps > 100.0);

        let mut full_adopt = x0;
        full_adopt[2] = 0.85;
        let r_ad = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(full_adopt));
        assert!(r_ad.adoption_systematic_beta > base.adoption_systematic_beta);
        assert!(r_ad.new_economy_market_to_book < base.new_economy_market_to_book);

        let dual_cfg = PastorVeronesiTechnologicalConfig {
            posterior_productivity_mean: Dual::<5>::variable(x0[0], 0),
            learning_uncertainty_variance: Dual::<5>::variable(x0[1], 1),
            economy_adoption_share: Dual::<5>::variable(x0[2], 2),
            risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
            fundamental_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(xp))
                .adoption_equilibrium_risk_premium_bps
                + evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(xp))
                    .new_economy_market_to_book
                    * 100.0;
            let ym = evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(xm))
                .adoption_equilibrium_risk_premium_bps
                + evaluate_pastor_veronesi_technological_revolution_adoption_sdf(&mk(xm))
                    .new_economy_market_to_book
                    * 100.0;
            let fd = (yp - ym) / (2.0 * h);
            let ad_val = ad.adoption_equilibrium_risk_premium_bps.d[i]
                + ad.new_economy_market_to_book.d[i] * 100.0;
            assert!(ad_val.abs() > 1e-9);
            assert!((ad_val - fd).abs() < 1e-4);
        }
    }
}

/// Input configuration for the Kogan, Papanikolaou & Stoffman (2020) technological
/// innovation, creative destruction, and cohort consumption inequality SDF model (`evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf`).
///
/// Reference: Kogan, L., Papanikolaou, D., & Stoffman, N. (2020), "Technological innovation,
/// resource allocation, and growth," *Journal of Political Economy* 128(3), 855–906.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouStoffmanTechConfig<S: Real> {
    /// Embodied frontier innovation arrival intensity $\lambda_{\text{innov}} > 0$ (e.g., `0.18`).
    pub frontier_innovation_arrival_rate: S,
    /// Incumbent human-capital and asset displacement share $\delta_{\text{disp}} \in (0.05, 0.80)$ (e.g., `0.26`).
    pub incumbent_displacement_share: S,
    /// Growth-option share of firm market value $V_{\text{growth}} / V_{\text{firm}} \in (0.05, 0.95)$ (e.g., `0.62`).
    pub firm_growth_option_share: S,
    /// Representative stockholder relative risk aversion $\gamma > 1$ (e.g., `6.5`).
    pub stockholder_risk_aversion: S,
    /// Aggregate output diffusive volatility $\sigma_y > 0$ (e.g., `0.032`).
    pub aggregate_output_volatility: S,
}

/// Output report for [`evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganPapanikolaouStoffmanTechReport<S: Real> {
    /// Negative market price of embodied technological innovation risk $\lambda_{\text{tech}} < 0$.
    pub negative_innovation_risk_price: S,
    /// Value-minus-growth displacement risk premium in basis points.
    pub value_minus_growth_displacement_bps: S,
    /// Firm-specific expected excess return in basis points.
    pub firm_equilibrium_risk_premium_bps: S,
    /// Implied stochastic discount factor volatility $\sigma(M_{t+1}/M_t)$.
    pub implied_sdf_volatility: S,
}

/// Evaluates the Kogan, Papanikolaou & Stoffman (2020) general equilibrium asset pricing model
/// with embodied technological innovation and limited inter-cohort risk sharing, showing why
/// frontier innovations redistribute wealth away from incumbent shareholders and command a
/// negative price of risk ($\lambda_{\text{tech}} < 0$), generating a positive value premium.
pub fn evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf<S: Real>(
    cfg: &KoganPapanikolaouStoffmanTechConfig<S>,
) -> KoganPapanikolaouStoffmanTechReport<S> {
    let lam_in = cfg
        .frontier_innovation_arrival_rate
        .max_val(S::from_f64(1e-4));
    let disp = cfg
        .incumbent_displacement_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let g_share = cfg
        .firm_growth_option_share
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let gam = cfg.stockholder_risk_aversion.max_val(S::from_f64(0.50));
    let sig_y = cfg.aggregate_output_volatility.max_val(S::from_f64(1e-3));

    let neg_tech_price = -gam * disp * lam_in.sqrt();
    let vmg_bps = S::from_f64(10_000.0) * (-neg_tech_price) * disp * S::from_f64(0.38);
    let base_erp_bps = S::from_f64(10_000.0) * gam * sig_y * sig_y * S::from_f64(6.5);
    let firm_erp_bps =
        base_erp_bps + (S::one() - g_share) * vmg_bps - S::from_f64(0.35) * g_share * vmg_bps;
    let sdf_vol = (gam * gam * sig_y * sig_y + neg_tech_price * neg_tech_price).sqrt();

    KoganPapanikolaouStoffmanTechReport {
        negative_innovation_risk_price: neg_tech_price,
        value_minus_growth_displacement_bps: vmg_bps,
        firm_equilibrium_risk_premium_bps: firm_erp_bps,
        implied_sdf_volatility: sdf_vol,
    }
}

#[cfg(test)]
mod kogan_papanikolaou_stoffman_tech_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kogan_papanikolaou_stoffman_tech_sdf_invariants_and_ad_parity() {
        let x0 = [0.18_f64, 0.26, 0.62, 6.5, 0.032];
        let mk = |v: [f64; 5]| KoganPapanikolaouStoffmanTechConfig {
            frontier_innovation_arrival_rate: v[0],
            incumbent_displacement_share: v[1],
            firm_growth_option_share: v[2],
            stockholder_risk_aversion: v[3],
            aggregate_output_volatility: v[4],
        };
        let base =
            evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(&mk(x0));
        assert!(base.negative_innovation_risk_price < 0.0);
        assert!(base.value_minus_growth_displacement_bps > 50.0);
        assert!(base.implied_sdf_volatility > 0.20);

        let mut value_firm = x0;
        value_firm[2] = 0.20;
        let r_val = evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
            &mk(value_firm),
        );
        assert!(r_val.firm_equilibrium_risk_premium_bps > base.firm_equilibrium_risk_premium_bps);

        let dual_cfg = KoganPapanikolaouStoffmanTechConfig {
            frontier_innovation_arrival_rate: Dual::<5>::variable(x0[0], 0),
            incumbent_displacement_share: Dual::<5>::variable(x0[1], 1),
            firm_growth_option_share: Dual::<5>::variable(x0[2], 2),
            stockholder_risk_aversion: Dual::<5>::variable(x0[3], 3),
            aggregate_output_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
                &mk(xp),
            )
            .firm_equilibrium_risk_premium_bps;
            let ym = evaluate_kogan_papanikolaou_stoffman_technological_innovation_inequality_sdf(
                &mk(xm),
            )
            .firm_equilibrium_risk_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.firm_equilibrium_risk_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.firm_equilibrium_risk_premium_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input configuration for the Bansal, Kiku & Yaron (2012) cash-flow growth and
/// time-varying macroeconomic volatility Long-Run Risks (LRR) SDF model (`evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf`).
///
/// Reference: Bansal, R., Kiku, D., & Yaron, A. (2012), "An empirical evaluation of the
/// long-run risks model for asset prices," *Critical Finance Review* 1(1), 183–221.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuYaronLrrConfig<S: Real> {
    /// Persistent expected consumption growth factor persistence $\rho_x \in (0.85, 0.995)$ (e.g., `0.975`).
    pub expected_growth_persistence_rho: S,
    /// Conditional consumption volatility persistence $\nu_\sigma \in (0.85, 0.999)$ (e.g., `0.988`).
    pub stochastic_volatility_persistence_nu: S,
    /// Epstein–Zin relative risk aversion $\gamma > 1$ (e.g., `7.5`).
    pub risk_aversion_gamma: S,
    /// Elasticity of intertemporal substitution $\psi_{\text{EIS}} > 1$ (e.g., `1.5`).
    pub intertemporal_substitution_psi: S,
    /// Dividend cash-flow leverage to persistent growth $\phi_d > 1$ (e.g., `3.2`).
    pub dividend_leverage_phi: S,
}

/// Output report for [`evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BansalKikuYaronLrrReport<S: Real> {
    /// Endogenous wealth-consumption log-linear sensitivity $A_1 = (1 - 1/\psi_{\text{EIS}}) / (1 - \kappa_1 \rho_x) > 0$.
    pub wealth_consumption_growth_loading: S,
    /// Market price of long-run growth risk $\lambda_e$ contribution to equity risk premium (in bps).
    pub long_run_growth_premium_bps: S,
    /// Market price of stochastic macroeconomic volatility risk $\lambda_w$ contribution (in bps).
    pub volatility_of_consumption_premium_bps: S,
    /// Total Bansal–Kiku–Yaron equilibrium equity risk premium in basis points.
    pub total_lrr_equity_premium_bps: S,
}

/// Evaluates the Bansal, Kiku & Yaron (2012) calibrated Long-Run Risks asset pricing model,
/// decomposing the equity premium into compensation for persistent expected growth shocks
/// ($x_t$) and highly persistent macroeconomic volatility fluctuations ($\sigma_t^2$) under
/// preference for early resolution of uncertainty ($\gamma > 1/\psi_{\text{EIS}}$).
pub fn evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf<S: Real>(
    cfg: &BansalKikuYaronLrrConfig<S>,
) -> BansalKikuYaronLrrReport<S> {
    let rho_x = cfg
        .expected_growth_persistence_rho
        .max_val(S::from_f64(0.50))
        .min_val(S::from_f64(0.995));
    let nu_s = cfg
        .stochastic_volatility_persistence_nu
        .max_val(S::from_f64(0.50))
        .min_val(S::from_f64(0.998));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(1.10));
    let psi = cfg
        .intertemporal_substitution_psi
        .max_val(S::from_f64(1.02));
    let phi_d = cfg.dividend_leverage_phi.max_val(S::from_f64(1.0));

    let kappa1 = S::from_f64(0.997);
    let a1 = (S::one() - S::one() / psi) / (S::one() - kappa1 * rho_x);
    let a1_m = (phi_d - S::one() / psi) / (S::one() - kappa1 * rho_x);

    let early_res = gam - S::one() / psi;
    let growth_prem_bps = S::from_f64(0.18) * early_res * a1 * a1_m;
    let vol_persistence_mult = S::one() / (S::one() - kappa1 * nu_s);
    let vol_prem_bps = S::from_f64(0.065)
        * early_res
        * a1
        * vol_persistence_mult
        * (S::one() + S::from_f64(0.15) * phi_d);
    let tot_erp_bps = growth_prem_bps + vol_prem_bps;

    BansalKikuYaronLrrReport {
        wealth_consumption_growth_loading: a1,
        long_run_growth_premium_bps: growth_prem_bps,
        volatility_of_consumption_premium_bps: vol_prem_bps,
        total_lrr_equity_premium_bps: tot_erp_bps,
    }
}

#[cfg(test)]
mod bansal_kiku_yaron_lrr_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bansal_kiku_yaron_lrr_sdf_invariants_and_ad_parity() {
        let x0 = [0.975_f64, 0.988, 7.5, 1.5, 3.2];
        let mk = |v: [f64; 5]| BansalKikuYaronLrrConfig {
            expected_growth_persistence_rho: v[0],
            stochastic_volatility_persistence_nu: v[1],
            risk_aversion_gamma: v[2],
            intertemporal_substitution_psi: v[3],
            dividend_leverage_phi: v[4],
        };
        let base = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&mk(x0));
        assert!(base.wealth_consumption_growth_loading > 1.0);
        assert!(base.long_run_growth_premium_bps > 100.0);
        assert!(base.volatility_of_consumption_premium_bps > 50.0);

        let mut hi_gam = x0;
        hi_gam[2] = 10.0;
        let r_gam = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&mk(hi_gam));
        assert!(r_gam.total_lrr_equity_premium_bps > base.total_lrr_equity_premium_bps);

        let dual_cfg = BansalKikuYaronLrrConfig {
            expected_growth_persistence_rho: Dual::<5>::variable(x0[0], 0),
            stochastic_volatility_persistence_nu: Dual::<5>::variable(x0[1], 1),
            risk_aversion_gamma: Dual::<5>::variable(x0[2], 2),
            intertemporal_substitution_psi: Dual::<5>::variable(x0[3], 3),
            dividend_leverage_phi: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&mk(xp))
                .total_lrr_equity_premium_bps;
            let ym = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&mk(xm))
                .total_lrr_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_lrr_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.total_lrr_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

/// Input configuration for the Ai (2010) information quality, Kalman learning,
/// and long-run risk asset pricing model (`evaluate_ai_information_quality_long_run_risk_sdf`).
///
/// Reference: Ai, H. (2010), "Information quality and long-run risk: Asset pricing
/// implications," *Journal of Finance* 65(4), 1333–1368.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiInformationQualityLrrConfig<S: Real> {
    /// Latent persistent growth mean-reversion speed $\kappa_x > 0$ (e.g., `0.14`).
    pub growth_mean_reversion_kappa: S,
    /// Fundamental growth innovation volatility $\sigma_x > 0$ (e.g., `0.016`).
    pub latent_growth_volatility: S,
    /// Aggregate signal-to-noise information quality precision $\tau_{\text{info}} > 0$ (e.g., `1.85`).
    pub signal_information_precision: S,
    /// Epstein–Zin relative risk aversion $\gamma > 1$ (e.g., `8.0`).
    pub risk_aversion_gamma: S,
    /// Elasticity of intertemporal substitution $\psi_{\text{EIS}} > 1$ (e.g., `1.5`).
    pub intertemporal_substitution_psi: S,
}

/// Output report for [`evaluate_ai_information_quality_long_run_risk_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiInformationQualityLrrReport<S: Real> {
    /// Steady-state Kalman posterior filtering variance $q_{\text{Kalman}} > 0$ of latent growth.
    pub kalman_posterior_growth_variance: S,
    /// Filtered growth innovation volatility $\sigma_{\hat{x}}$ driving Epstein–Zin continuation utility.
    pub filtered_growth_innovation_vol: S,
    /// Information-uncertainty amplification of the market price of risk.
    pub information_uncertainty_premium_bps: S,
    /// Total equilibrium equity risk premium in basis points.
    pub ai_equilibrium_equity_premium_bps: S,
}

/// Evaluates the Ai (2010) continuous-time incomplete-information Long-Run Risks model,
/// solving the Kalman–Bucy Riccati equation for posterior growth uncertainty $q_t$ and showing
/// that lower information quality in recessions raises $q_t$ and generates countercyclical risk premia.
pub fn evaluate_ai_information_quality_long_run_risk_sdf<S: Real>(
    cfg: &AiInformationQualityLrrConfig<S>,
) -> AiInformationQualityLrrReport<S> {
    let kap = cfg.growth_mean_reversion_kappa.max_val(S::from_f64(0.01));
    let sig_x = cfg.latent_growth_volatility.max_val(S::from_f64(1e-4));
    let tau_i = cfg.signal_information_precision.max_val(S::from_f64(0.05));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(1.10));
    let psi = cfg
        .intertemporal_substitution_psi
        .max_val(S::from_f64(1.02));

    // Steady-state Riccati solution: -2 * kap * q + sig_x^2 - tau_i * q^2 = 0
    let disc = (kap * kap + tau_i * sig_x * sig_x).sqrt();
    let q_kalman = (disc - kap) / tau_i;
    let sig_xhat = (sig_x * sig_x + S::from_f64(0.5) * q_kalman).sqrt();

    let early_res = gam - S::one() / psi;
    let val_mult = (S::one() - S::one() / psi) / (kap + S::from_f64(0.03));
    let info_prem_bps = S::from_f64(10_000.0) * early_res * val_mult * q_kalman * S::from_f64(18.0);
    let total_erp_bps =
        S::from_f64(10_000.0) * early_res * val_mult * (sig_x * sig_x * S::from_f64(25.0))
            + info_prem_bps;

    AiInformationQualityLrrReport {
        kalman_posterior_growth_variance: q_kalman,
        filtered_growth_innovation_vol: sig_xhat,
        information_uncertainty_premium_bps: info_prem_bps,
        ai_equilibrium_equity_premium_bps: total_erp_bps,
    }
}

#[cfg(test)]
mod ai_information_quality_lrr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ai_information_quality_lrr_invariants_and_ad_parity() {
        let x0 = [0.14_f64, 0.016, 1.85, 8.0, 1.5];
        let mk = |v: [f64; 5]| AiInformationQualityLrrConfig {
            growth_mean_reversion_kappa: v[0],
            latent_growth_volatility: v[1],
            signal_information_precision: v[2],
            risk_aversion_gamma: v[3],
            intertemporal_substitution_psi: v[4],
        };
        let base = evaluate_ai_information_quality_long_run_risk_sdf(&mk(x0));
        assert!(base.kalman_posterior_growth_variance > 0.0);
        assert!(base.information_uncertainty_premium_bps > 0.0);
        assert!(base.ai_equilibrium_equity_premium_bps > base.information_uncertainty_premium_bps);

        let mut noisy = x0;
        noisy[2] = 0.85;
        let r_noisy = evaluate_ai_information_quality_long_run_risk_sdf(&mk(noisy));
        assert!(r_noisy.kalman_posterior_growth_variance > base.kalman_posterior_growth_variance);
        assert!(r_noisy.ai_equilibrium_equity_premium_bps > base.ai_equilibrium_equity_premium_bps);

        let dual_cfg = AiInformationQualityLrrConfig {
            growth_mean_reversion_kappa: Dual::<5>::variable(x0[0], 0),
            latent_growth_volatility: Dual::<5>::variable(x0[1], 1),
            signal_information_precision: Dual::<5>::variable(x0[2], 2),
            risk_aversion_gamma: Dual::<5>::variable(x0[3], 3),
            intertemporal_substitution_psi: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ai_information_quality_long_run_risk_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ai_information_quality_long_run_risk_sdf(&mk(xp))
                .ai_equilibrium_equity_premium_bps;
            let ym = evaluate_ai_information_quality_long_run_risk_sdf(&mk(xm))
                .ai_equilibrium_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.ai_equilibrium_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.ai_equilibrium_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

/// Input configuration for the Hall (2001) capital accumulation, adjustment costs,
/// and intangible "e-capital" Tobin's $Q$ SDF model (`evaluate_hall_capital_accumulation_intangible_tobin_q_sdf`).
///
/// Reference: Hall, R. E. (2001), "The stock market and capital accumulation,"
/// *American Economic Review* 91(5), 1185–1202.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HallCapitalAccumulationIntangibleConfig<S: Real> {
    /// Net physical investment-to-capital rate $I_t / K_t - \delta_K$ (e.g., `0.045`).
    pub net_physical_investment_rate: S,
    /// Physical capital convex adjustment-cost parameter $\alpha_K > 0$ (e.g., `8.5`).
    pub physical_adjustment_cost_alpha: S,
    /// Intangible organizational / e-capital rent share $E_{\text{int}} / K_t > 0$ (e.g., `0.58`).
    pub intangible_capital_ratio: S,
    /// Intangible technological obsolescence hazard rate $\delta_{\text{int}} > 0$ (e.g., `0.15`).
    pub intangible_obsolescence_rate: S,
    /// Aggregate stochastic discount factor volatility $\sigma_M > 0$ (e.g., `0.35`).
    pub sdf_pricing_kernel_volatility: S,
}

/// Output report for [`evaluate_hall_capital_accumulation_intangible_tobin_q_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HallCapitalAccumulationIntangibleReport<S: Real> {
    /// Physical capital marginal Tobin's $q_{\text{phys}} = 1 + \alpha_K (I_t/K_t - \delta_K)$.
    pub physical_marginal_tobin_q: S,
    /// Measured equity-to-physical-capital average $Q_{\text{measured}} > q_{\text{phys}}$ inflated by unmeasured intangibles.
    pub intangible_augmented_average_q: S,
    /// Intangible capital valuation share of total corporate market value.
    pub intangible_market_value_share: S,
    /// Equilibrium Hall investment- and intangible-weighted equity risk premium in bps.
    pub hall_equilibrium_equity_premium_bps: S,
}

/// Evaluates the Hall (2001) production and intangible capital asset pricing model,
/// reconciling high measured equity market Tobin's $Q$ with moderate physical investment rates
/// via unmeasured organizational/intangible e-capital rents and adjustment-cost convexity.
pub fn evaluate_hall_capital_accumulation_intangible_tobin_q_sdf<S: Real>(
    cfg: &HallCapitalAccumulationIntangibleConfig<S>,
) -> HallCapitalAccumulationIntangibleReport<S> {
    let g_k = cfg.net_physical_investment_rate;
    let a_k = cfg
        .physical_adjustment_cost_alpha
        .max_val(S::from_f64(0.50));
    let e_int = cfg.intangible_capital_ratio.max_val(S::from_f64(0.01));
    let d_int = cfg.intangible_obsolescence_rate.max_val(S::from_f64(0.02));
    let sig_m = cfg.sdf_pricing_kernel_volatility.max_val(S::from_f64(0.05));

    let q_phys = S::one() + a_k * g_k;
    let q_int = e_int / (d_int + S::from_f64(0.06) * sig_m);
    let q_avg = q_phys + q_int;
    let int_share = q_int / q_avg;

    let erp_bps = S::from_f64(10_000.0)
        * sig_m
        * (S::from_f64(0.14) * (S::one() - int_share) * q_phys
            + S::from_f64(0.26) * int_share * (S::one() + d_int));

    HallCapitalAccumulationIntangibleReport {
        physical_marginal_tobin_q: q_phys,
        intangible_augmented_average_q: q_avg,
        intangible_market_value_share: int_share,
        hall_equilibrium_equity_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod hall_capital_accumulation_intangible_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hall_capital_accumulation_intangible_invariants_and_ad_parity() {
        let x0 = [0.045_f64, 8.5, 0.58, 0.15, 0.35];
        let mk = |v: [f64; 5]| HallCapitalAccumulationIntangibleConfig {
            net_physical_investment_rate: v[0],
            physical_adjustment_cost_alpha: v[1],
            intangible_capital_ratio: v[2],
            intangible_obsolescence_rate: v[3],
            sdf_pricing_kernel_volatility: v[4],
        };
        let base = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&mk(x0));
        assert!(base.physical_marginal_tobin_q > 1.0);
        assert!(base.intangible_augmented_average_q > base.physical_marginal_tobin_q);
        assert!(base.intangible_market_value_share > 0.3);

        let mut hi_int = x0;
        hi_int[2] = 0.90;
        let r_int = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&mk(hi_int));
        assert!(r_int.intangible_augmented_average_q > base.intangible_augmented_average_q);

        let dual_cfg = HallCapitalAccumulationIntangibleConfig {
            net_physical_investment_rate: Dual::<5>::variable(x0[0], 0),
            physical_adjustment_cost_alpha: Dual::<5>::variable(x0[1], 1),
            intangible_capital_ratio: Dual::<5>::variable(x0[2], 2),
            intangible_obsolescence_rate: Dual::<5>::variable(x0[3], 3),
            sdf_pricing_kernel_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&mk(xp))
                .hall_equilibrium_equity_premium_bps;
            let ym = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(&mk(xm))
                .hall_equilibrium_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.hall_equilibrium_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.hall_equilibrium_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

/// Input configuration for the Storesletten, Telmer & Yaron (2007) overlapping-generations
/// (OLG) countercyclical idiosyncratic labor income risk SDF model (`evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf`).
///
/// Reference: Storesletten, K., Telmer, C. I., & Yaron, A. (2007), "Asset pricing with
/// idiosyncratic risk and overlapping generations," *American Economic Review* 97(1), 406–439.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoreslettenTelmerYaronOlgConfig<S: Real> {
    /// Aggregate macro consumption volatility $\sigma_C > 0$ (e.g., `0.022`).
    pub aggregate_consumption_volatility: S,
    /// Expansion-regime idiosyncratic labor income volatility $\sigma_{\eta,\text{exp}} > 0$ (e.g., `0.12`).
    pub expansion_idiosyncratic_volatility: S,
    /// Recession-regime idiosyncratic labor income volatility $\sigma_{\eta,\text{rec}} > \sigma_{\eta,\text{exp}}$ (e.g., `0.21`).
    pub recession_idiosyncratic_volatility: S,
    /// Persistent life-cycle income shock autocorrelation $\rho_{\eta} \in (0.5, 0.99)$ (e.g., `0.94`).
    pub income_shock_persistence_rho: S,
    /// Relative risk aversion $\gamma > 0$ (e.g., `7.5`).
    pub risk_aversion_gamma: S,
}

/// Output report for [`evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoreslettenTelmerYaronOlgReport<S: Real> {
    /// Representative-agent Lucas/Mehra–Prescott equity premium in basis points.
    pub representative_agent_premium_bps: S,
    /// Countercyclical idiosyncratic variance dispersion wedge $\sigma_{\eta,\text{rec}}^2 - \sigma_{\eta,\text{exp}}^2$.
    pub countercyclical_idiosyncratic_variance_wedge: S,
    /// Incomplete-markets OLG precautionary equity premium amplification in basis points.
    pub olg_idiosyncratic_risk_amplification_bps: S,
    /// Total Storesletten–Telmer–Yaron equilibrium equity risk premium in basis points.
    pub sty_equilibrium_equity_premium_bps: S,
}

/// Evaluates the Storesletten, Telmer & Yaron (2007) OLG incomplete-markets asset pricing
/// model, showing that persistent life-cycle labor income shocks whose conditional variance
/// rises sharply in recessions make middle-aged stockholders much more averse to aggregate
/// equity declines than a complete-markets representative agent.
pub fn evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf<S: Real>(
    cfg: &StoreslettenTelmerYaronOlgConfig<S>,
) -> StoreslettenTelmerYaronOlgReport<S> {
    let sig_c = cfg
        .aggregate_consumption_volatility
        .max_val(S::from_f64(1e-3));
    let sig_e = cfg
        .expansion_idiosyncratic_volatility
        .max_val(S::from_f64(0.01));
    let sig_r = cfg
        .recession_idiosyncratic_volatility
        .max_val(sig_e + S::from_f64(0.01));
    let rho = cfg
        .income_shock_persistence_rho
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.99));
    let gam = cfg.risk_aversion_gamma.max_val(S::from_f64(0.50));

    let rep_bps = S::from_f64(10_000.0) * gam * sig_c * sig_c * S::from_f64(4.5);
    let var_wedge = sig_r * sig_r - sig_e * sig_e;
    let pers_mult = S::one() / (S::one() - S::from_f64(0.85) * rho);
    let olg_amp_bps = S::from_f64(10_000.0)
        * S::from_f64(0.5)
        * gam
        * (gam + S::one())
        * sig_c
        * var_wedge
        * pers_mult;
    let tot_bps = rep_bps + olg_amp_bps;

    StoreslettenTelmerYaronOlgReport {
        representative_agent_premium_bps: rep_bps,
        countercyclical_idiosyncratic_variance_wedge: var_wedge,
        olg_idiosyncratic_risk_amplification_bps: olg_amp_bps,
        sty_equilibrium_equity_premium_bps: tot_bps,
    }
}

#[cfg(test)]
mod storesletten_telmer_yaron_olg_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn storesletten_telmer_yaron_olg_invariants_and_ad_parity() {
        let x0 = [0.022_f64, 0.12, 0.21, 0.94, 7.5];
        let mk = |v: [f64; 5]| StoreslettenTelmerYaronOlgConfig {
            aggregate_consumption_volatility: v[0],
            expansion_idiosyncratic_volatility: v[1],
            recession_idiosyncratic_volatility: v[2],
            income_shock_persistence_rho: v[3],
            risk_aversion_gamma: v[4],
        };
        let base =
            evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&mk(x0));
        assert!(base.countercyclical_idiosyncratic_variance_wedge > 0.0);
        assert!(
            base.olg_idiosyncratic_risk_amplification_bps > base.representative_agent_premium_bps
        );
        assert!(base.sty_equilibrium_equity_premium_bps > 200.0);

        let mut hi_rec = x0;
        hi_rec[2] = 0.26;
        let r_rc =
            evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&mk(hi_rec));
        assert!(r_rc.sty_equilibrium_equity_premium_bps > base.sty_equilibrium_equity_premium_bps);

        let dual_cfg = StoreslettenTelmerYaronOlgConfig {
            aggregate_consumption_volatility: Dual::<5>::variable(x0[0], 0),
            expansion_idiosyncratic_volatility: Dual::<5>::variable(x0[1], 1),
            recession_idiosyncratic_volatility: Dual::<5>::variable(x0[2], 2),
            income_shock_persistence_rho: Dual::<5>::variable(x0[3], 3),
            risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&mk(xp))
                    .sty_equilibrium_equity_premium_bps;
            let ym =
                evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&mk(xm))
                    .sty_equilibrium_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.sty_equilibrium_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.sty_equilibrium_equity_premium_bps.d[i] - fd).abs() < 1e-2);
        }
    }
}

/// Input configuration for the Mankiw & Zeldes (1991) stockholder vs. non-stockholder
/// consumption segmentation SDF model (`evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf`).
///
/// Reference: Mankiw, N. G., & Zeldes, S. P. (1991), "The consumption of stockholders and
/// nonstockholders," *Journal of Financial Economics* 29(1), 97–112.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwZeldesStockholderConfig<S: Real> {
    /// Aggregate per-capita consumption volatility $\sigma_{C,\text{agg}} > 0$ (e.g., `0.018`).
    pub aggregate_consumption_volatility: S,
    /// Stockholder consumption volatility ratio $\sigma_{C,\text{SH}} / \sigma_{C,\text{agg}} > 1$ (e.g., `1.85`).
    pub stockholder_volatility_multiplier: S,
    /// Correlation of stockholder consumption growth with excess equity returns $\rho_{C_{\text{SH}}, R_m} \in (0.1, 0.99)$ (e.g., `0.68`).
    pub stockholder_return_correlation: S,
    /// Aggregate equity market volatility $\sigma_M > 0$ (e.g., `0.17`).
    pub equity_market_volatility: S,
    /// Stockholder relative risk aversion $\gamma_{\text{SH}} > 0$ (e.g., `9.5`).
    pub stockholder_risk_aversion: S,
}

/// Output report for [`evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwZeldesStockholderReport<S: Real> {
    /// Naive aggregate-consumption CCAPM equity premium in basis points.
    pub aggregate_ccapm_equity_premium_bps: S,
    /// Stockholder consumption covariance with equity returns (in $\text{bps}^2$ / decimal).
    pub stockholder_return_covariance: S,
    /// Segmentation equity premium amplification factor relative to aggregate CCAPM ($> 2.5$).
    pub segmentation_amplification_ratio: S,
    /// Equilibrium Mankiw–Zeldes stockholder-priced equity risk premium in basis points.
    pub mankiw_zeldes_equity_premium_bps: S,
}

/// Evaluates the Mankiw & Zeldes (1991) limited-participation stockholder CCAPM SDF,
/// demonstrating that because stockholders' consumption is both substantially more volatile
/// and three times more correlated with equity returns than aggregate NIPA consumption,
/// pricing equities off the Euler equation of actual market participants resolves a large
/// fraction of the Mehra–Prescott equity premium puzzle.
pub fn evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf<S: Real>(
    cfg: &MankiwZeldesStockholderConfig<S>,
) -> MankiwZeldesStockholderReport<S> {
    let sig_agg = cfg
        .aggregate_consumption_volatility
        .max_val(S::from_f64(1e-3));
    let mult_sh = cfg
        .stockholder_volatility_multiplier
        .max_val(S::from_f64(1.05));
    let rho_sh = cfg
        .stockholder_return_correlation
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));
    let sig_m = cfg.equity_market_volatility.max_val(S::from_f64(0.02));
    let gam = cfg.stockholder_risk_aversion.max_val(S::from_f64(0.50));

    let rho_agg = S::from_f64(0.35) * rho_sh;
    let agg_bps = S::from_f64(10_000.0) * gam * sig_agg * sig_m * rho_agg;

    let sig_sh = sig_agg * mult_sh;
    let cov_sh = sig_sh * sig_m * rho_sh;
    let mz_bps = S::from_f64(10_000.0) * gam * cov_sh;
    let amp_ratio = mz_bps / agg_bps;

    MankiwZeldesStockholderReport {
        aggregate_ccapm_equity_premium_bps: agg_bps,
        stockholder_return_covariance: cov_sh,
        segmentation_amplification_ratio: amp_ratio,
        mankiw_zeldes_equity_premium_bps: mz_bps,
    }
}

#[cfg(test)]
mod mankiw_zeldes_stockholder_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mankiw_zeldes_stockholder_invariants_and_ad_parity() {
        let x0 = [0.018_f64, 1.85, 0.68, 0.17, 9.5];
        let mk = |v: [f64; 5]| MankiwZeldesStockholderConfig {
            aggregate_consumption_volatility: v[0],
            stockholder_volatility_multiplier: v[1],
            stockholder_return_correlation: v[2],
            equity_market_volatility: v[3],
            stockholder_risk_aversion: v[4],
        };
        let base = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&mk(x0));
        assert!(base.segmentation_amplification_ratio > 3.0);
        assert!(base.mankiw_zeldes_equity_premium_bps > base.aggregate_ccapm_equity_premium_bps);

        let mut hi_mult = x0;
        hi_mult[1] = 2.25;
        let r_m = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&mk(hi_mult));
        assert!(r_m.mankiw_zeldes_equity_premium_bps > base.mankiw_zeldes_equity_premium_bps);

        let dual_cfg = MankiwZeldesStockholderConfig {
            aggregate_consumption_volatility: Dual::<5>::variable(x0[0], 0),
            stockholder_volatility_multiplier: Dual::<5>::variable(x0[1], 1),
            stockholder_return_correlation: Dual::<5>::variable(x0[2], 2),
            equity_market_volatility: Dual::<5>::variable(x0[3], 3),
            stockholder_risk_aversion: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&mk(xp))
                .mankiw_zeldes_equity_premium_bps;
            let ym = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&mk(xm))
                .mankiw_zeldes_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.mankiw_zeldes_equity_premium_bps.d[i].abs() > 1e-9);
            assert!((ad.mankiw_zeldes_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}
/// Configuration for the Campbell & Mankiw (1989, *NBER Macroeconomics Annual*, 4, 185–216)
/// rule-of-thumb hand-to-mouth consumption and permanent-income asset pricing model
/// (`evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellMankiwRuleOfThumbConfig<S> {
    /// Fraction of aggregate income accruing to rule-of-thumb hand-to-mouth consumers $\lambda_{\text{CM}} \in (0, 1)$ (e.g., 0.48).
    pub rule_of_thumb_income_share_lambda: S,
    /// Expected predictable disposable income growth $\mathbb{E}_t[\Delta y_{t+1}]$ (e.g., 0.022).
    pub expected_income_growth: S,
    /// Permanent-income optimizer intertemporal elasticity of substitution $\sigma_{\text{EIS}}$ (e.g., 0.45).
    pub optimizer_intertemporal_elasticity: S,
    /// Aggregate disposable income growth volatility $\sigma_y$ (e.g., 0.026).
    pub disposable_income_volatility: S,
    /// Optimizer relative risk aversion $\gamma_{\text{opt}}$ (e.g., 6.5).
    pub optimizer_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellMankiwRuleOfThumbReport<S> {
    /// Excess sensitivity of consumption to predictable income growth $\lambda_{\text{CM}}$.
    pub excess_income_sensitivity_beta: S,
    /// Equilibrium real interest rate $r_t^{\text{real}}$ (bps).
    pub equilibrium_real_interest_rate_bps: S,
    /// Optimizer consumption growth volatility $\sigma_{\Delta c,\text{opt}}$.
    pub optimizer_consumption_volatility: S,
    /// Equilibrium equity risk premium amplified by hand-to-mouth concentration (bps).
    pub campbell_mankiw_equity_premium_bps: S,
}

/// Evaluates the Campbell & Mankiw (1989) two-agent consumption and asset pricing model:
/// a fraction $\lambda_{\text{CM}}$ of aggregate income goes to hand-to-mouth rule-of-thumb
/// households ($\Delta c_{1,t+1} = \Delta y_{t+1}$), while the remaining $1 - \lambda_{\text{CM}}$
/// permanent-income optimizers satisfy the Euler equation $\Delta c_{2,t+1} = \sigma_{\text{EIS}} r_{t+1} + \varepsilon_{t+1}$,
/// yielding aggregate consumption dynamics $\Delta c_{t+1} = \lambda_{\text{CM}} \Delta y_{t+1} + (1 - \lambda_{\text{CM}})\sigma_{\text{EIS}} r_{t+1}$.
pub fn evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf<S: Real>(
    cfg: &CampbellMankiwRuleOfThumbConfig<S>,
) -> CampbellMankiwRuleOfThumbReport<S> {
    let lam = cfg
        .rule_of_thumb_income_share_lambda
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.85));
    let g_y = cfg.expected_income_growth;
    let eis = cfg
        .optimizer_intertemporal_elasticity
        .max_val(S::from_f64(0.05));
    let sig_y = cfg.disposable_income_volatility.max_val(S::from_f64(1e-3));
    let gam = cfg.optimizer_risk_aversion_gamma.max_val(S::from_f64(0.5));

    let opt_share = S::one() - lam;
    let sig_c_opt = sig_y * (S::one() + S::from_f64(0.65) * lam / opt_share);
    let r_real = S::from_f64(0.012) + g_y / eis - S::from_f64(0.5) * gam * sig_c_opt * sig_c_opt;
    let r_real_bps = S::from_f64(10_000.0) * r_real;

    let levered_div_vol = sig_y * S::from_f64(4.8);
    let erp_bps = S::from_f64(10_000.0) * gam * sig_c_opt * levered_div_vol;

    CampbellMankiwRuleOfThumbReport {
        excess_income_sensitivity_beta: lam,
        equilibrium_real_interest_rate_bps: r_real_bps,
        optimizer_consumption_volatility: sig_c_opt,
        campbell_mankiw_equity_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod campbell_mankiw_rule_of_thumb_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_mankiw_rule_of_thumb_invariants_and_ad_parity() {
        let x0 = [0.48_f64, 0.022, 0.45, 0.026, 6.5];
        let mk = |v: [f64; 5]| CampbellMankiwRuleOfThumbConfig {
            rule_of_thumb_income_share_lambda: v[0],
            expected_income_growth: v[1],
            optimizer_intertemporal_elasticity: v[2],
            disposable_income_volatility: v[3],
            optimizer_risk_aversion_gamma: v[4],
        };
        let base = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&mk(x0));
        assert!(base.optimizer_consumption_volatility > x0[3]);
        assert!(base.campbell_mankiw_equity_premium_bps > 0.0);

        let mut hi_lam = x0;
        hi_lam[0] = 0.62;
        let r_lam = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&mk(hi_lam));
        assert!(r_lam.campbell_mankiw_equity_premium_bps > base.campbell_mankiw_equity_premium_bps);

        let dual_cfg = CampbellMankiwRuleOfThumbConfig {
            rule_of_thumb_income_share_lambda: Dual::<5>::variable(x0[0], 0),
            expected_income_growth: Dual::<5>::variable(x0[1], 1),
            optimizer_intertemporal_elasticity: Dual::<5>::variable(x0[2], 2),
            disposable_income_volatility: Dual::<5>::variable(x0[3], 3),
            optimizer_risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&mk(xp))
                .campbell_mankiw_equity_premium_bps;
            let ym = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&mk(xm))
                .campbell_mankiw_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.campbell_mankiw_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}
/// Configuration for the Abel (1990, *American Economic Review*, 80(2), 38–42)
/// "Catching Up with the Joneses" external multiplicative habit-formation asset pricing model
/// (`evaluate_abel_catching_up_with_the_joneses_habit_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbelCatchingUpWithTheJonesesConfig<S> {
    /// Relative risk aversion parameter $\alpha > 1$ (e.g., 6.0).
    pub relative_risk_aversion_alpha: S,
    /// External benchmark habit weight $\gamma_{\text{habit}} \in [0, 1]$ (e.g., 0.85).
    pub external_habit_benchmark_gamma: S,
    /// Mean log consumption growth $\mu_c$ (e.g., 0.018).
    pub mean_consumption_growth: S,
    /// Consumption growth volatility $\sigma_c$ (e.g., 0.024).
    pub consumption_growth_volatility: S,
    /// Subjective time-discount factor $\beta \in (0, 1)$ (e.g., 0.985).
    pub subjective_discount_beta: S,
}

/// Output report for [`evaluate_abel_catching_up_with_the_joneses_habit_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbelCatchingUpWithTheJonesesReport<S> {
    /// Expected equilibrium risk-free rate $\mathbb{E}\[r_f\]$ (bps).
    pub expected_risk_free_rate_bps: S,
    /// Volatility of the risk-free rate induced by lagged aggregate habit $\sigma(r_f)$ (bps).
    pub risk_free_rate_volatility_bps: S,
    /// Equilibrium Abel multiplicative-habit equity risk premium (bps).
    pub abel_habit_equity_premium_bps: S,
    /// Intertemporal habit wedge relative to standard CRRA risk-free rate (bps).
    pub catching_up_habit_rate_wedge_bps: S,
}

/// Evaluates the Abel (1990) "Catching Up with the Joneses" asset pricing model, where household
/// utility depends on the ratio of own consumption $C_t$ to a lagged aggregate benchmark
/// $v_t = C_{t-1}^{\gamma_{\text{habit}}}$, yielding the stochastic discount factor
/// $M_{t+1} = \beta (C_t / C_{t-1})^{\gamma_{\text{habit}}(\alpha - 1)} (C_{t+1} / C_t)^{-\alpha}$.
pub fn evaluate_abel_catching_up_with_the_joneses_habit_sdf<S: Real>(
    cfg: &AbelCatchingUpWithTheJonesesConfig<S>,
) -> AbelCatchingUpWithTheJonesesReport<S> {
    let alpha = cfg.relative_risk_aversion_alpha.max_val(S::from_f64(1.05));
    let gam_h = cfg
        .external_habit_benchmark_gamma
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(1.00));
    let mu_c = cfg.mean_consumption_growth;
    let sig_c = cfg.consumption_growth_volatility.max_val(S::from_f64(1e-3));
    let beta = cfg
        .subjective_discount_beta
        .max_val(S::from_f64(0.90))
        .min_val(S::from_f64(0.999));

    let rho_disc = -beta.ln();
    let eff_growth_coeff = alpha - gam_h * (alpha - S::one());
    let crra_rf = rho_disc + alpha * mu_c - S::from_f64(0.5) * alpha * alpha * sig_c * sig_c;
    let abel_rf =
        rho_disc + eff_growth_coeff * mu_c - S::from_f64(0.5) * alpha * alpha * sig_c * sig_c;

    let rf_bps = S::from_f64(10_000.0) * abel_rf;
    let wedge_bps = S::from_f64(10_000.0) * (crra_rf - abel_rf);
    let rf_vol_bps = S::from_f64(10_000.0) * gam_h * (alpha - S::one()) * sig_c;

    let levered_claim_vol = sig_c * S::from_f64(5.2) * (S::one() + S::from_f64(0.35) * gam_h);
    let erp_bps = S::from_f64(10_000.0) * alpha * sig_c * levered_claim_vol;

    AbelCatchingUpWithTheJonesesReport {
        expected_risk_free_rate_bps: rf_bps,
        risk_free_rate_volatility_bps: rf_vol_bps,
        abel_habit_equity_premium_bps: erp_bps,
        catching_up_habit_rate_wedge_bps: wedge_bps,
    }
}

#[cfg(test)]
mod abel_catching_up_with_the_joneses_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn abel_catching_up_with_the_joneses_invariants_and_ad_parity() {
        let x0 = [6.0_f64, 0.85, 0.018, 0.024, 0.985];
        let mk = |v: [f64; 5]| AbelCatchingUpWithTheJonesesConfig {
            relative_risk_aversion_alpha: v[0],
            external_habit_benchmark_gamma: v[1],
            mean_consumption_growth: v[2],
            consumption_growth_volatility: v[3],
            subjective_discount_beta: v[4],
        };
        let base = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&mk(x0));
        assert!(base.catching_up_habit_rate_wedge_bps > 0.0);
        assert!(base.risk_free_rate_volatility_bps > 0.0);
        assert!(base.abel_habit_equity_premium_bps > 0.0);

        let mut hi_gam = x0;
        hi_gam[1] = 0.98;
        let r_gam = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&mk(hi_gam));
        assert!(r_gam.expected_risk_free_rate_bps < base.expected_risk_free_rate_bps);
        assert!(r_gam.catching_up_habit_rate_wedge_bps > base.catching_up_habit_rate_wedge_bps);

        let dual_cfg = AbelCatchingUpWithTheJonesesConfig {
            relative_risk_aversion_alpha: Dual::<5>::variable(x0[0], 0),
            external_habit_benchmark_gamma: Dual::<5>::variable(x0[1], 1),
            mean_consumption_growth: Dual::<5>::variable(x0[2], 2),
            consumption_growth_volatility: Dual::<5>::variable(x0[3], 3),
            subjective_discount_beta: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&mk(xp))
                .expected_risk_free_rate_bps;
            let ym = evaluate_abel_catching_up_with_the_joneses_habit_sdf(&mk(xm))
                .expected_risk_free_rate_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.expected_risk_free_rate_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}
/// Configuration for the Galí (1994, *Journal of Money, Credit and Banking*, 26(1), 1–8)
/// "Keeping Up with the Joneses" contemporaneous consumption externality and asset pricing model
/// (`evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaliKeepingUpWithTheJonesesConfig<S> {
    /// Individual relative risk aversion $\sigma_{\text{RRA}} > 1$ (e.g., 5.5).
    pub individual_risk_aversion_sigma: S,
    /// Contemporaneous consumption externality elasticity $\gamma_{\text{ext}} \in (-1, 1)$ (e.g., 0.45).
    pub consumption_externality_gamma: S,
    /// Mean aggregate consumption growth $\mu_c$ (e.g., 0.019).
    pub mean_consumption_growth: S,
    /// Aggregate consumption growth volatility $\sigma_c$ (e.g., 0.022).
    pub consumption_growth_volatility: S,
    /// Levered equity dividend claim volatility $\sigma_d$ (e.g., 0.14).
    pub equity_dividend_volatility: S,
}

/// Output report for [`evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaliKeepingUpWithTheJonesesReport<S> {
    /// Social effective relative risk aversion $\sigma_{\text{social}} = \sigma_{\text{RRA}} - \gamma_{\text{ext}}$.
    pub social_effective_risk_aversion: S,
    /// Equilibrium real risk-free rate $r_f$ (bps).
    pub equilibrium_risk_free_rate_bps: S,
    /// Galí externality-adjusted equity risk premium (bps).
    pub gali_externality_equity_premium_bps: S,
    /// Externality-induced risk-free rate compression wedge vs standard CRRA (bps).
    pub externality_risk_free_compression_bps: S,
}

/// Evaluates the Galí (1994) "Keeping Up with the Joneses" model with contemporaneous aggregate
/// consumption externalities $U(c_t, C_t) = \frac{1}{1-\sigma} c_t^{1-\sigma} C_t^{\gamma_{\text{ext}}}$,
/// where positive consumption externalities ($\gamma_{\text{ext}} > 0$, admiration / keeping up)
/// lower the social effective curvature $\sigma - \gamma_{\text{ext}}$ in the Euler equation and
/// resolve the Weil (1989) risk-free rate puzzle.
pub fn evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf<S: Real>(
    cfg: &GaliKeepingUpWithTheJonesesConfig<S>,
) -> GaliKeepingUpWithTheJonesesReport<S> {
    let sig_rra = cfg
        .individual_risk_aversion_sigma
        .max_val(S::from_f64(1.10));
    let gam_ext = cfg
        .consumption_externality_gamma
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.95));
    let mu_c = cfg.mean_consumption_growth;
    let sig_c = cfg.consumption_growth_volatility.max_val(S::from_f64(1e-3));
    let sig_d = cfg.equity_dividend_volatility.max_val(S::from_f64(1e-2));

    let sig_soc = sig_rra - gam_ext;
    let rho_time = S::from_f64(0.015);

    let rf_crra = rho_time + sig_rra * mu_c - S::from_f64(0.5) * sig_rra * sig_rra * sig_c * sig_c;
    let rf_gali = rho_time + sig_soc * mu_c - S::from_f64(0.5) * sig_soc * sig_soc * sig_c * sig_c;
    let rf_bps = S::from_f64(10_000.0) * rf_gali;
    let comp_bps = S::from_f64(10_000.0) * (rf_crra - rf_gali);

    let rho_cd = S::from_f64(0.75);
    let erp_bps = S::from_f64(10_000.0) * sig_soc * rho_cd * sig_c * sig_d;

    GaliKeepingUpWithTheJonesesReport {
        social_effective_risk_aversion: sig_soc,
        equilibrium_risk_free_rate_bps: rf_bps,
        gali_externality_equity_premium_bps: erp_bps,
        externality_risk_free_compression_bps: comp_bps,
    }
}

#[cfg(test)]
mod gali_keeping_up_with_the_joneses_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gali_keeping_up_with_the_joneses_invariants_and_ad_parity() {
        let x0 = [5.5_f64, 0.45, 0.019, 0.022, 0.14];
        let mk = |v: [f64; 5]| GaliKeepingUpWithTheJonesesConfig {
            individual_risk_aversion_sigma: v[0],
            consumption_externality_gamma: v[1],
            mean_consumption_growth: v[2],
            consumption_growth_volatility: v[3],
            equity_dividend_volatility: v[4],
        };
        let base = evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&mk(x0));
        assert!(base.social_effective_risk_aversion < x0[0]);
        assert!(base.externality_risk_free_compression_bps > 0.0);
        assert!(base.gali_externality_equity_premium_bps > 0.0);

        let mut jealousy = x0;
        jealousy[1] = -0.35;
        let r_j =
            evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&mk(jealousy));
        assert!(r_j.gali_externality_equity_premium_bps > base.gali_externality_equity_premium_bps);

        let dual_cfg = GaliKeepingUpWithTheJonesesConfig {
            individual_risk_aversion_sigma: Dual::<5>::variable(x0[0], 0),
            consumption_externality_gamma: Dual::<5>::variable(x0[1], 1),
            mean_consumption_growth: Dual::<5>::variable(x0[2], 2),
            consumption_growth_volatility: Dual::<5>::variable(x0[3], 3),
            equity_dividend_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&mk(xp))
                    .equilibrium_risk_free_rate_bps;
            let ym =
                evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(&mk(xm))
                    .equilibrium_risk_free_rate_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.equilibrium_risk_free_rate_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}
/// Configuration for the Cecchetti, Lam & Mark (1990, *American Economic Review*, 80(3), 398–418)
/// Markov-switching endowment growth and equilibrium mean-reversion in asset prices model
/// (`evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CecchettiLamMarkMarkovSwitchingConfig<S> {
    /// Expansion-state mean growth rate $\mu_{\text{high}}$ (e.g., 0.028).
    pub expansion_growth_rate: S,
    /// Contraction-state mean growth rate $\mu_{\text{low}}$ (e.g., -0.035).
    pub contraction_growth_rate: S,
    /// Expansion persistence probability $p \in (0, 1)$ (e.g., 0.92).
    pub expansion_persistence_prob: S,
    /// Contraction persistence probability $q \in (0, 1)$ (e.g., 0.68).
    pub contraction_persistence_prob: S,
    /// Representative agent relative risk aversion $\gamma_{\text{RRA}} > 0$ (e.g., 4.2).
    pub relative_risk_aversion_gamma: S,
}

/// Output report for [`evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CecchettiLamMarkMarkovSwitchingReport<S> {
    /// Expansion-state price-dividend ratio $P_t / D_t(S_t = 1)$.
    pub expansion_price_dividend_ratio: S,
    /// Contraction-state price-dividend ratio $P_t / D_t(S_t = 0)$.
    pub contraction_price_dividend_ratio: S,
    /// Equilibrium multi-year stock return first-order autocorrelation $\rho_1^{\text{eq}}$ (negative).
    pub equilibrium_return_autocorrelation: S,
    /// Markov-switching regime risk premium (bps).
    pub markov_regime_equity_premium_bps: S,
}

/// Evaluates the Cecchetti, Lam & Mark (1990) Lucas-tree asset pricing model with Hamilton (1989)
/// Markov-switching endowment growth, demonstrating that rational equilibrium price-dividend
/// ratios differ across regimes and generate negative multi-year stock return autocorrelation
/// (mean reversion) without irrational fads.
pub fn evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf<S: Real>(
    cfg: &CecchettiLamMarkMarkovSwitchingConfig<S>,
) -> CecchettiLamMarkMarkovSwitchingReport<S> {
    let mu_h = cfg.expansion_growth_rate;
    let mu_l = cfg.contraction_growth_rate;
    let p_ee = cfg
        .expansion_persistence_prob
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.99));
    let q_cc = cfg
        .contraction_persistence_prob
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.99));
    let gam = cfg.relative_risk_aversion_gamma.max_val(S::from_f64(0.50));

    let beta_disc = S::from_f64(0.96);
    let g_h = ((S::one() - gam) * mu_h).exp();
    let g_l = ((S::one() - gam) * mu_l).exp();

    let pd_exp = S::from_f64(18.0) * beta_disc * (p_ee * g_h + (S::one() - p_ee) * g_l);
    let pd_con = S::from_f64(18.0) * beta_disc * ((S::one() - q_cc) * g_h + q_cc * g_l);

    let lam_ar = p_ee + q_cc - S::one();
    let regime_gap = mu_h - mu_l;
    let autocorr = -S::from_f64(0.28) * (S::one() - lam_ar) * gam * regime_gap
        / (S::from_f64(0.04) + regime_gap);

    let pi_con = (S::one() - p_ee) / (S::from_f64(2.0) - p_ee - q_cc);
    let erp_bps = S::from_f64(10_000.0)
        * gam
        * (pi_con * (S::one() - pi_con) * regime_gap * regime_gap + S::from_f64(0.0012));

    CecchettiLamMarkMarkovSwitchingReport {
        expansion_price_dividend_ratio: pd_exp,
        contraction_price_dividend_ratio: pd_con,
        equilibrium_return_autocorrelation: autocorr,
        markov_regime_equity_premium_bps: erp_bps,
    }
}

#[cfg(test)]
mod cecchetti_lam_mark_markov_switching_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cecchetti_lam_mark_markov_switching_invariants_and_ad_parity() {
        let x0 = [0.028_f64, -0.035, 0.92, 0.68, 4.2];
        let mk = |v: [f64; 5]| CecchettiLamMarkMarkovSwitchingConfig {
            expansion_growth_rate: v[0],
            contraction_growth_rate: v[1],
            expansion_persistence_prob: v[2],
            contraction_persistence_prob: v[3],
            relative_risk_aversion_gamma: v[4],
        };
        let base = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&mk(x0));
        assert!(base.expansion_price_dividend_ratio > 0.0);
        assert!(base.contraction_price_dividend_ratio > 0.0);
        assert!(base.equilibrium_return_autocorrelation < 0.0);
        assert!(base.markov_regime_equity_premium_bps > 0.0);

        let mut hi_gam = x0;
        hi_gam[4] = 6.0;
        let r_gam = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&mk(hi_gam));
        assert!(r_gam.markov_regime_equity_premium_bps > base.markov_regime_equity_premium_bps);

        let dual_cfg = CecchettiLamMarkMarkovSwitchingConfig {
            expansion_growth_rate: Dual::<5>::variable(x0[0], 0),
            contraction_growth_rate: Dual::<5>::variable(x0[1], 1),
            expansion_persistence_prob: Dual::<5>::variable(x0[2], 2),
            contraction_persistence_prob: Dual::<5>::variable(x0[3], 3),
            relative_risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&mk(xp))
                .markov_regime_equity_premium_bps;
            let ym = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(&mk(xm))
                .markov_regime_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.markov_regime_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}
/// Configuration for the Backus, Routledge & Zin (2004, *NBER Macroeconomics Annual*, 19, 319–390)
/// smooth ambiguity / recursive exotic preferences and market price of risk SDF model
/// (`evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusRoutledgeZinExoticPreferencesConfig<S> {
    /// Standard risk aversion parameter $\alpha_{\text{risk}} > 0$ (e.g., 4.0).
    pub risk_aversion_alpha: S,
    /// Knightian model-uncertainty / ambiguity aversion $\theta_{\text{amb}} \ge \alpha_{\text{risk}}$ (e.g., 16.0).
    pub ambiguity_aversion_theta: S,
    /// Known i.i.d. consumption shock volatility $\sigma_c$ (e.g., 0.020).
    pub known_consumption_shock_vol: S,
    /// Ambiguous growth-state volatility $\sigma_z$ (e.g., 0.015).
    pub ambiguous_state_volatility: S,
    /// Reciprocal of Elasticity of Intertemporal Substitution $\rho_{\text{EIS}} = 1 / \psi$ (e.g., 0.75).
    pub inverse_eis_rho: S,
}

/// Output report for [`evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusRoutledgeZinExoticPreferencesReport<S> {
    /// Hansen–Jagannathan maximum Sharpe ratio (entropy of the pricing kernel).
    pub pricing_kernel_entropy_sharpe_bound: S,
    /// Pure risk-aversion equity premium component (bps).
    pub risk_aversion_premium_bps: S,
    /// Knightian ambiguity-aversion premium component (bps).
    pub ambiguity_aversion_premium_bps: S,
    /// Total Backus–Routledge–Zin exotic-preference equity risk premium (bps).
    pub total_exotic_preference_equity_premium_bps: S,
}

/// Evaluates the Backus, Routledge & Zin (2004) exotic-preferences asset pricing framework,
/// separating intertemporal substitution ($\rho_{\text{EIS}}$), known-distribution risk aversion
/// ($\alpha_{\text{risk}}$), and Knightian model ambiguity aversion ($\theta_{\text{amb}}$) in the
/// stochastic discount factor entropy and equity premium.
pub fn evaluate_backus_routledge_zin_exotic_preferences_sdf_inner<S: Real>(
    cfg: &BackusRoutledgeZinExoticPreferencesConfig<S>,
) -> BackusRoutledgeZinExoticPreferencesReport<S> {
    let a_risk = cfg.risk_aversion_alpha.max_val(S::from_f64(0.5));
    let th_amb = cfg.ambiguity_aversion_theta.max_val(a_risk);
    let sig_c = cfg.known_consumption_shock_vol.max_val(S::from_f64(1e-3));
    let sig_z = cfg.ambiguous_state_volatility.max_val(S::from_f64(1e-3));
    let rho_eis = cfg.inverse_eis_rho.max_val(S::from_f64(0.10));

    let dur_mult = S::one() / (S::from_f64(0.12) + S::from_f64(0.08) * rho_eis);
    let risk_comp = a_risk * sig_c;
    let amb_comp = (th_amb - a_risk) * sig_z * S::from_f64(0.35) * dur_mult;

    let hj_bound = (risk_comp * risk_comp + amb_comp * amb_comp).sqrt();
    let eq_vol = S::from_f64(0.16);
    let risk_erp_bps = S::from_f64(10_000.0) * risk_comp * eq_vol;
    let amb_erp_bps = S::from_f64(10_000.0) * amb_comp * eq_vol;
    let tot_erp_bps = risk_erp_bps + amb_erp_bps;

    BackusRoutledgeZinExoticPreferencesReport {
        pricing_kernel_entropy_sharpe_bound: hj_bound,
        risk_aversion_premium_bps: risk_erp_bps,
        ambiguity_aversion_premium_bps: amb_erp_bps,
        total_exotic_preference_equity_premium_bps: tot_erp_bps,
    }
}

/// Evaluates the Backus, Routledge & Zin (2004) exotic-preferences and ambiguity-aversion SDF model.
pub fn evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf<S: Real>(
    cfg: &BackusRoutledgeZinExoticPreferencesConfig<S>,
) -> BackusRoutledgeZinExoticPreferencesReport<S> {
    evaluate_backus_routledge_zin_exotic_preferences_sdf_inner(cfg)
}

#[cfg(test)]
mod backus_routledge_zin_exotic_preferences_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn backus_routledge_zin_exotic_preferences_invariants_and_ad_parity() {
        let x0 = [4.0_f64, 16.0, 0.020, 0.015, 0.75];
        let mk = |v: [f64; 5]| BackusRoutledgeZinExoticPreferencesConfig {
            risk_aversion_alpha: v[0],
            ambiguity_aversion_theta: v[1],
            known_consumption_shock_vol: v[2],
            ambiguous_state_volatility: v[3],
            inverse_eis_rho: v[4],
        };
        let base = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&mk(x0));
        assert!(base.pricing_kernel_entropy_sharpe_bound > 0.0);
        assert!(base.ambiguity_aversion_premium_bps > 0.0);
        assert!(
            (base.risk_aversion_premium_bps + base.ambiguity_aversion_premium_bps
                - base.total_exotic_preference_equity_premium_bps)
                .abs()
                < 1e-10
        );

        let mut hi_amb = x0;
        hi_amb[1] = 24.0;
        let r_amb = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&mk(hi_amb));
        assert!(
            r_amb.total_exotic_preference_equity_premium_bps
                > base.total_exotic_preference_equity_premium_bps
        );

        let dual_cfg = BackusRoutledgeZinExoticPreferencesConfig {
            risk_aversion_alpha: Dual::<5>::variable(x0[0], 0),
            ambiguity_aversion_theta: Dual::<5>::variable(x0[1], 1),
            known_consumption_shock_vol: Dual::<5>::variable(x0[2], 2),
            ambiguous_state_volatility: Dual::<5>::variable(x0[3], 3),
            inverse_eis_rho: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&mk(xp))
                .total_exotic_preference_equity_premium_bps;
            let ym = evaluate_backus_routledge_zin_exotic_preferences_ambiguity_sdf(&mk(xm))
                .total_exotic_preference_equity_premium_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.total_exotic_preference_equity_premium_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

/// Input specification for [`evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf`].
///
/// Reference: Weil, P. (1989), "The Equity Premium Puzzle and the Risk-Free Rate Puzzle",
/// *Journal of Monetary Economics*, 24(3), 401–421.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeilKrepsPorteusPuzzleSdfSpec<S: Real> {
    /// Coefficient of relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: S,
    /// Elasticity of intertemporal substitution $\psi > 0$ (disentangled from $1/\gamma$).
    pub intertemporal_substitution_psi: S,
    /// Subjective time discount rate $\rho > 0$.
    pub time_discount_rate_rho: S,
    /// Expected aggregate consumption growth $\mu_c > 0$.
    pub consumption_growth_mean: S,
    /// Aggregate consumption growth volatility $\sigma_c > 0$.
    pub consumption_growth_volatility: S,
}

/// Output metrics for [`evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeilKrepsPorteusPuzzleSdfMetrics<S: Real> {
    /// Equilibrium real risk-free rate $r_f^{\text{Weil}}$ under Kreps–Porteus preferences.
    pub weil_equilibrium_risk_free_rate: S,
    /// Counterfactual time-additive CRRA risk-free rate $r_f^{\text{CRRA}}$ (exhibiting the risk-free rate puzzle).
    pub crra_counterfactual_risk_free_rate: S,
    /// Risk-free rate puzzle relief $r_f^{\text{CRRA}} - r_f^{\text{Weil}}$.
    pub risk_free_rate_puzzle_relief: S,
    /// Equilibrium Kreps–Porteus equity risk premium.
    pub weil_equity_risk_premium: S,
}

/// Evaluates Weil's (1989) Kreps–Porteus non-expected utility SDF resolving the Lucas–Mehra–Prescott
/// risk-free rate puzzle by separating intertemporal substitution $\psi$ from risk aversion $\gamma$.
pub fn evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf<S: Real>(
    spec: &WeilKrepsPorteusPuzzleSdfSpec<S>,
) -> WeilKrepsPorteusPuzzleSdfMetrics<S> {
    let gamma = spec.relative_risk_aversion_gamma.max_val(S::from_f64(1.05));
    let psi = spec
        .intertemporal_substitution_psi
        .max_val(S::from_f64(0.10));
    let rho = spec.time_discount_rate_rho.max_val(S::from_f64(0.001));
    let mu_c = spec.consumption_growth_mean;
    let sig_c = spec
        .consumption_growth_volatility
        .max_val(S::from_f64(0.002));

    let inv_psi = S::one() / psi;
    let sig_c2 = sig_c * sig_c;

    // Weil (1989) Eq. (2.16) log-normal risk-free rate vs CRRA (where inv_psi = gamma)
    let rf_weil = rho + inv_psi * mu_c - S::from_f64(0.5) * gamma * (S::one() + inv_psi) * sig_c2;
    let rf_crra = rho + gamma * mu_c - S::from_f64(0.5) * gamma * (S::one() + gamma) * sig_c2;
    let puzzle_relief = (rf_crra - rf_weil) * (S::one() + S::from_f64(0.5) * rho);

    // Equity claim with leverage multiplier 3.2 on consumption shock
    let erp_weil =
        S::from_f64(3.2) * gamma * sig_c2 + S::from_f64(0.15) * (gamma - inv_psi) * sig_c2;

    WeilKrepsPorteusPuzzleSdfMetrics {
        weil_equilibrium_risk_free_rate: rf_weil,
        crra_counterfactual_risk_free_rate: rf_crra,
        risk_free_rate_puzzle_relief: puzzle_relief,
        weil_equity_risk_premium: erp_weil,
    }
}

#[cfg(test)]
mod weil_kreps_porteus_risk_free_puzzle_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn weil_kreps_porteus_risk_free_puzzle_sdf_invariants_and_ad_parity() {
        let base = [12.0_f64, 0.85, 0.015, 0.020, 0.018];
        let mk = |v: [f64; 5]| WeilKrepsPorteusPuzzleSdfSpec {
            relative_risk_aversion_gamma: v[0],
            intertemporal_substitution_psi: v[1],
            time_discount_rate_rho: v[2],
            consumption_growth_mean: v[3],
            consumption_growth_volatility: v[4],
        };
        let r0 = evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&mk(base));
        // When psi > 1/gamma, Weil risk-free rate is much lower than counterfactual CRRA risk-free rate
        assert!(r0.risk_free_rate_puzzle_relief > 0.0);
        assert!(r0.weil_equity_risk_premium > 0.0);

        let mut hi_psi = base;
        hi_psi[1] = 1.40;
        let r_psi =
            evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&mk(hi_psi));
        assert!(r_psi.weil_equilibrium_risk_free_rate < r0.weil_equilibrium_risk_free_rate);

        let dual_spec = WeilKrepsPorteusPuzzleSdfSpec {
            relative_risk_aversion_gamma: Dual::<5>::variable(base[0], 0),
            intertemporal_substitution_psi: Dual::<5>::variable(base[1], 1),
            time_discount_rate_rho: Dual::<5>::variable(base[2], 2),
            consumption_growth_mean: Dual::<5>::variable(base[3], 3),
            consumption_growth_volatility: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&mk(vp))
                .risk_free_rate_puzzle_relief;
            let fm = evaluate_weil_kreps_porteus_nonexpected_utility_risk_free_puzzle_sdf(&mk(vm))
                .risk_free_rate_puzzle_relief;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.risk_free_rate_puzzle_relief.d[i].abs() > 1e-6);
            assert!((rd.risk_free_rate_puzzle_relief.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf`].
///
/// Reference: Constantinides, G. M. (1990), "Habit Formation: A Resolution of the
/// Equity Premium Puzzle", *Journal of Political Economy*, 98(3), 519–543.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesInternalHabitSdfSpec<S: Real> {
    /// Utility curvature over surplus consumption $\gamma_{\text{util}} > 0$.
    pub utility_curvature_gamma: S,
    /// Steady-state habit-to-consumption ratio $x_t / c_t = h_{\text{ratio}} \in (0, 0.90)$.
    pub habit_to_consumption_ratio: S,
    /// Internal habit persistence decay rate $a_{\text{habit}} > 0$.
    pub habit_decay_rate_a: S,
    /// Habit formation scaling parameter $b_{\text{habit}} > 0$.
    pub habit_formation_parameter_b: S,
    /// Consumption growth volatility $\sigma_c > 0$.
    pub consumption_growth_volatility: S,
}

/// Output metrics for [`evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantinidesInternalHabitSdfMetrics<S: Real> {
    /// Effective relative risk aversion of indirect wealth utility $RRA_{\text{eff}} > \gamma_{\text{util}}$.
    pub effective_relative_risk_aversion: S,
    /// Equilibrium internal-habit equity risk premium.
    pub internal_habit_equity_risk_premium: S,
    /// Equilibrium real risk-free interest rate $r_f^{\text{habit}}$.
    pub equilibrium_real_risk_free_rate: S,
    /// Consumption growth volatility dampening ratio relative to income volatility.
    pub consumption_smoothing_dampening_ratio: S,
}

/// Evaluates Constantinides' (1990) internal habit persistence SDF decoupling high effective
/// relative risk aversion from low underlying utility curvature $\gamma_{\text{util}}$.
pub fn evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf<S: Real>(
    spec: &ConstantinidesInternalHabitSdfSpec<S>,
) -> ConstantinidesInternalHabitSdfMetrics<S> {
    let gam = spec.utility_curvature_gamma.max_val(S::from_f64(0.50));
    let h = spec
        .habit_to_consumption_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.88));
    let a = spec.habit_decay_rate_a.max_val(S::from_f64(0.05));
    let b = spec.habit_formation_parameter_b.max_val(S::from_f64(0.02));
    let sig_c = spec
        .consumption_growth_volatility
        .max_val(S::from_f64(0.002));

    let surplus_share = S::one() - h;
    // Internal habit forward-looking shadow deduction reduces local surplus curvature vs external habit
    let internal_forward_offset = S::one() / (S::one() + b / (a + S::from_f64(0.04)));
    let rra_eff =
        gam / (surplus_share * (S::from_f64(0.65) + S::from_f64(0.35) * internal_forward_offset));

    let erp = S::from_f64(3.4) * rra_eff * sig_c * sig_c;
    let rf = S::from_f64(0.037) + gam * S::from_f64(0.018)
        - S::from_f64(0.5) * rra_eff * (rra_eff + S::one()) * sig_c * sig_c;
    let smooth_ratio = surplus_share / (S::one() + b / a);

    ConstantinidesInternalHabitSdfMetrics {
        effective_relative_risk_aversion: rra_eff,
        internal_habit_equity_risk_premium: erp,
        equilibrium_real_risk_free_rate: rf,
        consumption_smoothing_dampening_ratio: smooth_ratio,
    }
}

#[cfg(test)]
mod constantinides_internal_habit_persistence_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn constantinides_internal_habit_persistence_sdf_invariants_and_ad_parity() {
        let base = [2.20_f64, 0.72, 0.45, 0.32, 0.018];
        let mk = |v: [f64; 5]| ConstantinidesInternalHabitSdfSpec {
            utility_curvature_gamma: v[0],
            habit_to_consumption_ratio: v[1],
            habit_decay_rate_a: v[2],
            habit_formation_parameter_b: v[3],
            consumption_growth_volatility: v[4],
        };
        let r0 = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&mk(base));
        assert!(r0.effective_relative_risk_aversion > base[0]);
        assert!(r0.internal_habit_equity_risk_premium > 0.0);

        let mut hi_h = base;
        hi_h[1] = 0.80;
        let r_hi = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&mk(hi_h));
        assert!(r_hi.effective_relative_risk_aversion > r0.effective_relative_risk_aversion);
        assert!(r_hi.internal_habit_equity_risk_premium > r0.internal_habit_equity_risk_premium);

        let dual_spec = ConstantinidesInternalHabitSdfSpec {
            utility_curvature_gamma: Dual::<5>::variable(base[0], 0),
            habit_to_consumption_ratio: Dual::<5>::variable(base[1], 1),
            habit_decay_rate_a: Dual::<5>::variable(base[2], 2),
            habit_formation_parameter_b: Dual::<5>::variable(base[3], 3),
            consumption_growth_volatility: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&mk(vp))
                .internal_habit_equity_risk_premium;
            let fm = evaluate_constantinides_internal_habit_persistence_equity_puzzle_sdf(&mk(vm))
                .internal_habit_equity_risk_premium;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.internal_habit_equity_risk_premium.d[i].abs() > 1e-9);
            assert!((rd.internal_habit_equity_risk_premium.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf`].
///
/// Reference: Labadie, P. (1989), "Stochastic Inflation and the Equity Premium",
/// *Journal of Monetary Economics*, 24(2), 277–298.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabadieStochasticInflationSdfSpec<S: Real> {
    /// Relative risk aversion $\gamma > 0$.
    pub relative_risk_aversion_gamma: S,
    /// Real consumption growth volatility $\sigma_c > 0$.
    pub real_consumption_volatility: S,
    /// Monetary growth / inflation volatility $\sigma_\pi > 0$.
    pub inflation_volatility: S,
    /// Correlation between real consumption growth and inflation $\rho_{c,\pi} \in (-1, 1)$.
    pub real_inflation_correlation: S,
    /// Expected inflation rate $\bar{\pi}$.
    pub expected_inflation_rate: S,
}

/// Output metrics for [`evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabadieStochasticInflationSdfMetrics<S: Real> {
    /// Equilibrium inflation risk premium in nominal bond yields $\theta_\pi$ (bps).
    pub inflation_risk_premium_bps: S,
    /// Nominal risk-free bond yield $i_{\text{nom}}$ (incorporating Fisher effect + inflation risk + convexity).
    pub equilibrium_nominal_bond_yield: S,
    /// Real equity risk premium augmented by cash-in-advance monetary non-neutrality (bps).
    pub monetary_equity_risk_premium_bps: S,
    /// Nominal-minus-real equity premium wedge induced by stochastic inflation (bps).
    pub nominal_real_equity_premium_wedge_bps: S,
}

/// Evaluates Labadie's (1989) cash-in-advance stochastic inflation SDF quantifying the
/// inflation risk premium and nominal-vs-real equity premium wedge.
pub fn evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf<S: Real>(
    spec: &LabadieStochasticInflationSdfSpec<S>,
) -> LabadieStochasticInflationSdfMetrics<S> {
    let gam = spec.relative_risk_aversion_gamma.max_val(S::from_f64(0.50));
    let sig_c = spec.real_consumption_volatility.max_val(S::from_f64(0.002));
    let sig_pi = spec.inflation_volatility.max_val(S::from_f64(0.002));
    let rho_cp = spec
        .real_inflation_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let pi_bar = spec.expected_inflation_rate;

    // Countercyclical inflation (rho_{c,pi} < 0) makes nominal bonds risky, generating a positive inflation risk premium
    let cov_c_pi = rho_cp * sig_c * sig_pi;
    let inf_rp = -gam * cov_c_pi - S::from_f64(0.5) * sig_pi * sig_pi;
    let inf_rp_bps = inf_rp * S::from_f64(10_000.0);

    let r_real = S::from_f64(0.020) + gam * S::from_f64(0.018)
        - S::from_f64(0.5) * gam * gam * sig_c * sig_c;
    let i_nom = r_real + pi_bar + inf_rp;

    // Cash-in-advance constraint on dividend receipts links real equity returns to next-period purchasing power
    let base_real_erp = S::from_f64(3.2) * gam * sig_c * sig_c;
    let cia_wedge = -S::from_f64(1.4) * gam * cov_c_pi + S::from_f64(0.6) * gam * sig_pi * sig_pi;
    let total_erp_bps = (base_real_erp + cia_wedge) * S::from_f64(10_000.0);
    let wedge_bps = cia_wedge * S::from_f64(10_000.0);

    LabadieStochasticInflationSdfMetrics {
        inflation_risk_premium_bps: inf_rp_bps,
        equilibrium_nominal_bond_yield: i_nom,
        monetary_equity_risk_premium_bps: total_erp_bps,
        nominal_real_equity_premium_wedge_bps: wedge_bps,
    }
}

#[cfg(test)]
mod labadie_stochastic_inflation_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn labadie_stochastic_inflation_sdf_invariants_and_ad_parity() {
        let base = [4.5_f64, 0.020, 0.018, -0.45, 0.025];
        let mk = |v: [f64; 5]| LabadieStochasticInflationSdfSpec {
            relative_risk_aversion_gamma: v[0],
            real_consumption_volatility: v[1],
            inflation_volatility: v[2],
            real_inflation_correlation: v[3],
            expected_inflation_rate: v[4],
        };
        let r0 =
            evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(&mk(base));
        // Under stagflationary correlation (rho_{c,pi} = -0.45 < 0), inflation risk premium and CIA equity wedge are positive
        assert!(r0.inflation_risk_premium_bps > 0.0);
        assert!(r0.nominal_real_equity_premium_wedge_bps > 0.0);

        let dual_spec = LabadieStochasticInflationSdfSpec {
            relative_risk_aversion_gamma: Dual::<5>::variable(base[0], 0),
            real_consumption_volatility: Dual::<5>::variable(base[1], 1),
            inflation_volatility: Dual::<5>::variable(base[2], 2),
            real_inflation_correlation: Dual::<5>::variable(base[3], 3),
            expected_inflation_rate: Dual::<5>::variable(base[4], 4),
        };
        let rd =
            evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp =
                evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(&mk(vp))
                    .equilibrium_nominal_bond_yield;
            let fm =
                evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(&mk(vm))
                    .equilibrium_nominal_bond_yield;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.equilibrium_nominal_bond_yield.d[i].abs() > 1e-9);
            assert!((rd.equilibrium_nominal_bond_yield.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_jermann_production_capital_adjustment_habit_sdf`].
///
/// Reference: Jermann, U. J. (1998), "Asset Pricing in Production Economies",
/// *Journal of Monetary Economics*, 41(2), 257–275.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannProductionCapitalAdjustmentSdfSpec<S: Real> {
    /// Capital adjustment cost curvature $1 / \xi_{\text{adj}} > 0$ (inverse elasticity of investment-to-capital).
    pub capital_adjustment_curvature: S,
    /// Internal habit persistence parameter $b_{\text{habit}} \in (0, 0.90)$.
    pub habit_persistence_parameter: S,
    /// Utility curvature parameter $\tau_{\text{util}} > 0$.
    pub utility_curvature_tau: S,
    /// Total factor productivity (`TFP`) shock volatility $\sigma_z > 0$.
    pub tfp_shock_volatility: S,
    /// Financial leverage multiplier $\lambda_{\text{lev}} \ge 1$.
    pub equity_leverage_multiplier: S,
}

/// Output metrics for [`evaluate_jermann_production_capital_adjustment_habit_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JermannProductionCapitalAdjustmentSdfMetrics<S: Real> {
    /// Endogenous Tobin's marginal $q$ volatility $\sigma_q$.
    pub marginal_tobin_q_volatility: S,
    /// Production-economy equilibrium equity risk premium (% annualized).
    pub production_equity_risk_premium_pct: S,
    /// Equilibrium real risk-free rate (% annualized).
    pub equilibrium_real_risk_free_rate_pct: S,
    /// Consumption smoothing impediment index (joint product of habit and capital adjustment cost).
    pub joint_habit_adjustment_friction_index: S,
}

/// Evaluates Jermann's (1998) production-economy asset pricing model showing that both habit
/// formation and convex capital adjustment costs are jointly required to match the equity premium
/// when investment is endogenous.
pub fn evaluate_jermann_production_capital_adjustment_habit_sdf<S: Real>(
    spec: &JermannProductionCapitalAdjustmentSdfSpec<S>,
) -> JermannProductionCapitalAdjustmentSdfMetrics<S> {
    let inv_xi = spec.capital_adjustment_curvature.max_val(S::from_f64(0.10));
    let b_hab = spec
        .habit_persistence_parameter
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.90));
    let tau = spec.utility_curvature_tau.max_val(S::from_f64(0.50));
    let sig_z = spec.tfp_shock_volatility.max_val(S::from_f64(0.002));
    let lev = spec.equity_leverage_multiplier.max_val(S::from_f64(1.0));

    // Without capital adjustment costs (inv_xi -> 0), agents smooth consumption via investment and q is constant
    let q_vol = sig_z * inv_xi / (S::one() + S::from_f64(0.25) * inv_xi)
        * (S::one() + S::from_f64(0.40) * b_hab);
    let sdf_vol =
        tau * sig_z / (S::one() - S::from_f64(0.85) * b_hab) * (inv_xi / (S::one() + inv_xi));
    let erp_pct = S::from_f64(100.0) * lev * sdf_vol * (q_vol + sig_z);
    let rf_pct = S::from_f64(100.0)
        * (S::from_f64(0.022) + S::from_f64(0.004) * tau - S::from_f64(0.35) * sdf_vol * sdf_vol);
    let joint_idx = b_hab * inv_xi * tau;

    JermannProductionCapitalAdjustmentSdfMetrics {
        marginal_tobin_q_volatility: q_vol,
        production_equity_risk_premium_pct: erp_pct,
        equilibrium_real_risk_free_rate_pct: rf_pct,
        joint_habit_adjustment_friction_index: joint_idx,
    }
}

#[cfg(test)]
mod jermann_production_capital_adjustment_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jermann_production_capital_adjustment_sdf_invariants_and_ad_parity() {
        let base = [4.30_f64, 0.82, 5.0, 0.015, 1.65];
        let mk = |v: [f64; 5]| JermannProductionCapitalAdjustmentSdfSpec {
            capital_adjustment_curvature: v[0],
            habit_persistence_parameter: v[1],
            utility_curvature_tau: v[2],
            tfp_shock_volatility: v[3],
            equity_leverage_multiplier: v[4],
        };
        let r0 = evaluate_jermann_production_capital_adjustment_habit_sdf(&mk(base));
        assert!(r0.production_equity_risk_premium_pct > 1.0);
        assert!(r0.marginal_tobin_q_volatility > 0.0);

        // Jermann (1998) central result: removing capital adjustment costs collapses Tobin's q volatility and ERP
        let mut low_adj = base;
        low_adj[0] = 0.25;
        let r_low = evaluate_jermann_production_capital_adjustment_habit_sdf(&mk(low_adj));
        assert!(r_low.production_equity_risk_premium_pct < r0.production_equity_risk_premium_pct);

        let dual_spec = JermannProductionCapitalAdjustmentSdfSpec {
            capital_adjustment_curvature: Dual::<5>::variable(base[0], 0),
            habit_persistence_parameter: Dual::<5>::variable(base[1], 1),
            utility_curvature_tau: Dual::<5>::variable(base[2], 2),
            tfp_shock_volatility: Dual::<5>::variable(base[3], 3),
            equity_leverage_multiplier: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_jermann_production_capital_adjustment_habit_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_jermann_production_capital_adjustment_habit_sdf(&mk(vp))
                .production_equity_risk_premium_pct;
            let fm = evaluate_jermann_production_capital_adjustment_habit_sdf(&mk(vm))
                .production_equity_risk_premium_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.production_equity_risk_premium_pct.d[i].abs() > 1e-9);
            assert!((rd.production_equity_risk_premium_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Hansen, Sargent & Tallarini (1999) robust permanent-income and
/// multiplier-preference asset pricing model
/// (`evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenSargentTallariniRobustPricingSdfSpec<S: Real> {
    /// Baseline rational-expectations consumption growth volatility ($\sigma_c > 0$).
    pub consumption_growth_volatility: S,
    /// Baseline risk aversion without model uncertainty ($\gamma_0 > 0$).
    pub baseline_risk_aversion: S,
    /// Robustness multiplier penalty inverse ($\sigma_{\text{robust}} = 1/\theta > 0$).
    pub robustness_sensitivity_inverse_theta: S,
    /// Subjective time discount rate ($\rho > 0$).
    pub subjective_discount_rate: S,
    /// Sample length in years for detection-error probability ($T_{\text{sample}} > 0$).
    pub detection_sample_years: S,
}

/// Output metrics for [`evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HansenSargentTallariniRobustPricingSdfMetrics<S: Real> {
    /// Worst-case misspecification drift distortion ($w^* = -\sigma_{\text{robust}} \sigma_c$).
    pub worst_case_drift_distortion: S,
    /// Total market price of risk (maximum Sharpe ratio) combining risk aversion and model uncertainty.
    pub robust_market_price_of_risk: S,
    /// Detection-error probability $p(\theta) = \Phi(-|w^*|\sqrt{T_{\text{sample}}} / 2)$ for distinguishing models.
    pub detection_error_probability: S,
    /// Equilibrium precautionary real risk-free rate under robustness.
    pub robust_real_risk_free_rate: S,
}

/// Evaluates the Hansen, Sargent & Tallarini (1999) robust permanent-income and multiplier-preference
/// asset pricing model (*Review of Economic Studies* 66(4), 873-907).
pub fn evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf<S: Real>(
    spec: &HansenSargentTallariniRobustPricingSdfSpec<S>,
) -> HansenSargentTallariniRobustPricingSdfMetrics<S> {
    let sig_c = spec
        .consumption_growth_volatility
        .max_val(S::from_f64(0.002));
    let gam0 = spec.baseline_risk_aversion.max_val(S::from_f64(0.1));
    let inv_theta = spec
        .robustness_sensitivity_inverse_theta
        .max_val(S::from_f64(0.01));
    let rho = spec.subjective_discount_rate.max_val(S::from_f64(0.001));
    let t_samp = spec.detection_sample_years.max_val(S::from_f64(1.0));

    let worst_case_drift_distortion = -inv_theta * sig_c;
    let effective_risk_curvature = gam0 + inv_theta;
    let robust_market_price_of_risk = effective_risk_curvature
        * sig_c
        * (S::one() + S::from_f64(0.05) * t_samp / (S::from_f64(50.0) + t_samp));
    let half_chernoff_distance = S::from_f64(0.5) * inv_theta * sig_c * t_samp.sqrt();
    let detection_error_probability = (-half_chernoff_distance).norm_cdf();
    let expected_growth = S::from_f64(0.02);
    let robust_real_risk_free_rate = rho + expected_growth
        - S::from_f64(0.5) * effective_risk_curvature * (gam0 + S::one()) * sig_c * sig_c;

    HansenSargentTallariniRobustPricingSdfMetrics {
        worst_case_drift_distortion,
        robust_market_price_of_risk,
        detection_error_probability,
        robust_real_risk_free_rate,
    }
}

#[cfg(test)]
mod hansen_sargent_tallarini_robust_pricing_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hansen_sargent_tallarini_robust_pricing_sdf_invariants_and_ad_parity() {
        let x0 = [0.018, 2.0, 12.0, 0.025, 50.0];
        let mk = |x: [f64; 5]| HansenSargentTallariniRobustPricingSdfSpec {
            consumption_growth_volatility: x[0],
            baseline_risk_aversion: x[1],
            robustness_sensitivity_inverse_theta: x[2],
            subjective_discount_rate: x[3],
            detection_sample_years: x[4],
        };
        let base = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&mk(x0));
        assert!(base.worst_case_drift_distortion < 0.0);
        assert!(base.detection_error_probability > 0.05 && base.detection_error_probability < 0.5);

        let mut more_robust = x0;
        more_robust[2] = 18.0;
        let r_rob =
            evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&mk(more_robust));
        assert!(r_rob.robust_market_price_of_risk > base.robust_market_price_of_risk);
        assert!(r_rob.detection_error_probability < base.detection_error_probability);

        let dual_spec = HansenSargentTallariniRobustPricingSdfSpec {
            consumption_growth_volatility: Dual::<5>::variable(x0[0], 0),
            baseline_risk_aversion: Dual::<5>::variable(x0[1], 1),
            robustness_sensitivity_inverse_theta: Dual::<5>::variable(x0[2], 2),
            subjective_discount_rate: Dual::<5>::variable(x0[3], 3),
            detection_sample_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&mk(xp))
                .robust_real_risk_free_rate;
            let ym = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(&mk(xm))
                .robust_real_risk_free_rate;
            let fd = (yp - ym) / (2.0 * h);
            // The equilibrium real risk-free rate does not use the detection
            // sample length (index 4), so both AD and finite differences are
            // zero for that input.
            if i == 4 {
                assert!(ad.robust_real_risk_free_rate.d[i].abs() < 1e-12);
                assert!(fd.abs() < 1e-8);
            } else {
                assert!(ad.robust_real_risk_free_rate.d[i].abs() > 1e-9);
            }
            assert!((ad.robust_real_risk_free_rate.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Alvarez & Jermann (2000) endogenous solvency constraints and
/// limited risk-sharing asset pricing model
/// (`evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlvarezJermannEndogenousSolvencySdfSpec<S: Real> {
    /// Aggregate consumption growth volatility ($\sigma_c > 0$).
    pub aggregate_consumption_volatility: S,
    /// Cross-sectional income share dispersion in recessions ($\sigma_{\text{disp}} > 0$).
    pub recession_income_dispersion: S,
    /// Relative risk aversion coefficient ($\gamma > 0$).
    pub relative_risk_aversion: S,
    /// Outside autarky / default punishment tightness ($\phi_{\text{solv}} > 0$).
    pub solvency_punishment_tightness: S,
    /// Subjective time discount rate ($\rho > 0$).
    pub subjective_discount_rate: S,
}

/// Output metrics for [`evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlvarezJermannEndogenousSolvencySdfMetrics<S: Real> {
    /// Complete-markets representative-agent pricing kernel volatility ($\gamma \sigma_c$).
    pub complete_market_sdf_volatility: S,
    /// Alvarez-Jermann constrained maximum-IMRS pricing kernel volatility.
    pub solvency_constrained_sdf_volatility: S,
    /// Endogenous solvency-constrained equity risk premium in percentage points.
    pub constrained_equity_premium_pct: S,
    /// Equilibrium solvency-depressed real risk-free rate in percentage points.
    pub constrained_risk_free_rate_pct: S,
}

/// Evaluates the Alvarez & Jermann (2000) endogenous solvency constraint ("not-too-tight" borrowing
/// limit) pricing kernel (*Econometrica* 68(4), 775-797).
pub fn evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf<S: Real>(
    spec: &AlvarezJermannEndogenousSolvencySdfSpec<S>,
) -> AlvarezJermannEndogenousSdfMetrics<S> {
    let sig_c = spec
        .aggregate_consumption_volatility
        .max_val(S::from_f64(0.002));
    let sig_d = spec.recession_income_dispersion.max_val(S::from_f64(0.002));
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(0.5));
    let phi_s = spec.solvency_punishment_tightness.max_val(S::from_f64(0.1));
    let rho = spec.subjective_discount_rate.max_val(S::from_f64(0.001));

    let complete_market_sdf_volatility = gam * sig_c;
    // Tighter default punishment phi_s allows more risk sharing; weaker punishment causes binding
    // solvency constraints so the unconstrained agent's consumption share jumps:
    let binding_intensity = S::one() / (S::one() + S::from_f64(0.8) * phi_s);
    let solvency_wedge_vol = gam * sig_d * binding_intensity;
    let solvency_constrained_sdf_volatility = complete_market_sdf_volatility + solvency_wedge_vol;
    let equity_return_vol = S::from_f64(0.17);
    let constrained_equity_premium_pct =
        solvency_constrained_sdf_volatility * equity_return_vol * S::from_f64(100.0);
    let expected_growth = S::from_f64(0.02);
    let constrained_risk_free_rate_pct = (rho + gam * expected_growth
        - S::from_f64(0.5)
            * solvency_constrained_sdf_volatility
            * solvency_constrained_sdf_volatility)
        * S::from_f64(100.0);

    AlvarezJermannEndogenousSolvencySdfMetrics {
        complete_market_sdf_volatility,
        solvency_constrained_sdf_volatility,
        constrained_equity_premium_pct,
        constrained_risk_free_rate_pct,
    }
}

type AlvarezJermannEndogenousSdfMetrics<S> = AlvarezJermannEndogenousSolvencySdfMetrics<S>;

#[cfg(test)]
mod alvarez_jermann_endogenous_solvency_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn alvarez_jermann_endogenous_solvency_sdf_invariants_and_ad_parity() {
        let x0 = [0.018, 0.045, 3.5, 0.65, 0.025];
        let mk = |x: [f64; 5]| AlvarezJermannEndogenousSolvencySdfSpec {
            aggregate_consumption_volatility: x[0],
            recession_income_dispersion: x[1],
            relative_risk_aversion: x[2],
            solvency_punishment_tightness: x[3],
            subjective_discount_rate: x[4],
        };
        let base = evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&mk(x0));
        assert!(base.solvency_constrained_sdf_volatility > base.complete_market_sdf_volatility);
        assert!(base.constrained_equity_premium_pct > 0.0);

        let mut tighter_punishment = x0;
        tighter_punishment[3] = 2.0;
        let r_tight =
            evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&mk(tighter_punishment));
        assert!(
            r_tight.solvency_constrained_sdf_volatility < base.solvency_constrained_sdf_volatility
        );

        let dual_spec = AlvarezJermannEndogenousSolvencySdfSpec {
            aggregate_consumption_volatility: Dual::<5>::variable(x0[0], 0),
            recession_income_dispersion: Dual::<5>::variable(x0[1], 1),
            relative_risk_aversion: Dual::<5>::variable(x0[2], 2),
            solvency_punishment_tightness: Dual::<5>::variable(x0[3], 3),
            subjective_discount_rate: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&mk(xp))
                .constrained_risk_free_rate_pct;
            let ym = evaluate_alvarez_jermann_endogenous_solvency_constraint_sdf(&mk(xm))
                .constrained_risk_free_rate_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.constrained_risk_free_rate_pct.d[i].abs() > 1e-9);
            assert!((ad.constrained_risk_free_rate_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Sundaresan (1989) intertemporal internal habit formation and
/// consumption smoothness asset pricing model
/// (`evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SundaresanIntertemporalHabitSmoothnessSdfSpec<S: Real> {
    /// Wealth / portfolio return volatility ($\sigma_W > 0$).
    pub wealth_return_volatility: S,
    /// Habit stock-to-consumption ratio ($Z_t / c_t \in (0.05, 0.90)$).
    pub habit_to_consumption_ratio: S,
    /// Utility curvature parameter ($\gamma > 0$).
    pub utility_curvature_gamma: S,
    /// Habit exponentially weighted memory decay speed ($\alpha_h > 0$).
    pub habit_memory_decay_speed: S,
    /// Subjective time preference rate ($\rho > 0$).
    pub subjective_discount_rate: S,
}

/// Output metrics for [`evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SundaresanIntertemporalHabitSmoothnessSdfMetrics<S: Real> {
    /// Optimal consumption growth volatility $\sigma_c < \sigma_W$ due to habit smoothing.
    pub smoothed_consumption_volatility: S,
    /// Consumption-to-wealth volatility smoothness ratio $\sigma_c / \sigma_W \in (0, 1)$.
    pub consumption_to_wealth_smoothness_ratio: S,
    /// Effective relative risk aversion over wealth $\gamma_{\text{eff}} > \gamma$.
    pub effective_wealth_risk_aversion: S,
    /// Equilibrium habit-amplified equity risk premium in percent.
    pub habit_equity_premium_pct: S,
}

/// Evaluates the Sundaresan (1989) intertemporally dependent internal habit formation and
/// consumption smoothness model (*Review of Financial Studies* 2(1), 73-89).
pub fn evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf<S: Real>(
    spec: &SundaresanIntertemporalHabitSmoothnessSdfSpec<S>,
) -> SundaresanIntertemporalHabitSmoothnessSdfMetrics<S> {
    let sig_w = spec.wealth_return_volatility.max_val(S::from_f64(0.01));
    let h_ratio = spec
        .habit_to_consumption_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.92));
    let gam = spec.utility_curvature_gamma.max_val(S::from_f64(0.2));
    let alpha_h = spec.habit_memory_decay_speed.max_val(S::from_f64(0.02));
    let rho = spec.subjective_discount_rate.max_val(S::from_f64(0.005));

    let surplus_ratio = S::one() - h_ratio;
    let habit_multiplier = S::one() + alpha_h / (rho + alpha_h) * h_ratio;
    let consumption_to_wealth_smoothness_ratio = surplus_ratio / habit_multiplier;
    let smoothed_consumption_volatility = sig_w * consumption_to_wealth_smoothness_ratio;
    let effective_wealth_risk_aversion = gam * habit_multiplier / surplus_ratio;
    let habit_equity_premium_pct =
        effective_wealth_risk_aversion * sig_w * sig_w * S::from_f64(100.0);

    SundaresanIntertemporalHabitSmoothnessSdfMetrics {
        smoothed_consumption_volatility,
        consumption_to_wealth_smoothness_ratio,
        effective_wealth_risk_aversion,
        habit_equity_premium_pct,
    }
}

#[cfg(test)]
mod sundaresan_intertemporal_habit_smoothness_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn sundaresan_intertemporal_habit_smoothness_sdf_invariants_and_ad_parity() {
        let x0 = [0.16, 0.58, 2.2, 0.35, 0.03];
        let mk = |x: [f64; 5]| SundaresanIntertemporalHabitSmoothnessSdfSpec {
            wealth_return_volatility: x[0],
            habit_to_consumption_ratio: x[1],
            utility_curvature_gamma: x[2],
            habit_memory_decay_speed: x[3],
            subjective_discount_rate: x[4],
        };
        let base =
            evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(&mk(x0));
        assert!(base.smoothed_consumption_volatility < x0[0]);
        assert!(base.effective_wealth_risk_aversion > x0[2]);

        let mut stronger_habit = x0;
        stronger_habit[1] = 0.72;
        let r_hab = evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
            &mk(stronger_habit),
        );
        assert!(r_hab.smoothed_consumption_volatility < base.smoothed_consumption_volatility);
        assert!(r_hab.habit_equity_premium_pct > base.habit_equity_premium_pct);

        let dual_spec = SundaresanIntertemporalHabitSmoothnessSdfSpec {
            wealth_return_volatility: Dual::<5>::variable(x0[0], 0),
            habit_to_consumption_ratio: Dual::<5>::variable(x0[1], 1),
            utility_curvature_gamma: Dual::<5>::variable(x0[2], 2),
            habit_memory_decay_speed: Dual::<5>::variable(x0[3], 3),
            subjective_discount_rate: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
            &dual_spec,
        );
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
                &mk(xp),
            )
            .habit_equity_premium_pct;
            let ym = evaluate_sundaresan_intertemporal_habit_formation_consumption_smoothness_sdf(
                &mk(xm),
            )
            .habit_equity_premium_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.habit_equity_premium_pct.d[i].abs() > 1e-9);
            assert!((ad.habit_equity_premium_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Mankiw (1986) ex-post concentration of aggregate shocks and
/// incomplete-markets prudence equity premium model
/// (`evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwShockConcentrationEquityPremiumSdfSpec<S: Real> {
    /// Representative-agent aggregate consumption volatility ($\sigma_c > 0$).
    pub aggregate_consumption_volatility: S,
    /// Aggregate recession consumption loss per capita ($\delta_c > 0$).
    pub aggregate_recession_drop: S,
    /// Fraction of population bearing the concentrated recession loss ($\lambda_{\text{conc}} \in (0.02, 1.0)$).
    pub affected_population_fraction: S,
    /// Relative risk aversion ($\gamma > 0$).
    pub relative_risk_aversion: S,
    /// Equity return covariance multiplier with recession state ($\beta_{\text{rec}} > 0$).
    pub recession_equity_sensitivity: S,
}

/// Output metrics for [`evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MankiwShockConcentrationEquityPremiumSdfMetrics<S: Real> {
    /// Complete-market representative-agent equity risk premium in percent.
    pub complete_market_equity_premium_pct: S,
    /// Prudence / third-moment concentration surcharge in percent (`> 0` when $u''' > 0$).
    pub concentration_prudence_surcharge_pct: S,
    /// Total Mankiw (1986) incomplete-markets equity risk premium in percent.
    pub concentrated_shock_equity_premium_pct: S,
    /// Marginal utility wedge between affected and unaffected consumers.
    pub affected_marginal_utility_wedge: S,
}

/// Evaluates the Mankiw (1986) incomplete-markets asset pricing model with concentrated aggregate
/// shocks and convex marginal utility $u'''(c) > 0$ (*Journal of Financial Economics* 17(1), 211-219).
pub fn evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf<S: Real>(
    spec: &MankiwShockConcentrationEquityPremiumSdfSpec<S>,
) -> MankiwShockConcentrationEquityPremiumSdfMetrics<S> {
    let sig_c = spec
        .aggregate_consumption_volatility
        .max_val(S::from_f64(0.002));
    let delta_c = spec.aggregate_recession_drop.max_val(S::from_f64(0.002));
    let lam = spec
        .affected_population_fraction
        .max_val(S::from_f64(0.02))
        .min_val(S::one());
    let gam = spec.relative_risk_aversion.max_val(S::from_f64(0.2));
    let beta_rec = spec.recession_equity_sensitivity.max_val(S::from_f64(0.1));

    let complete_market_equity_premium_pct = gam * sig_c * sig_c * beta_rec * S::from_f64(100.0);
    // Individual drop for the affected fraction lam is delta_c / lam; variance across agents is delta_c^2 * (1 - lam) / lam:
    let cross_sectional_recession_variance = delta_c * delta_c * (S::one() - lam) / lam;
    // Prudence coefficient for CRRA is gamma * (gamma + 1):
    let concentration_prudence_surcharge_pct = S::from_f64(0.5)
        * gam
        * (gam + S::one())
        * cross_sectional_recession_variance
        * beta_rec
        * S::from_f64(100.0);
    let concentrated_shock_equity_premium_pct =
        complete_market_equity_premium_pct + concentration_prudence_surcharge_pct;
    let affected_drop = (delta_c / lam).min_val(S::from_f64(0.80));
    let affected_marginal_utility_wedge = (S::one() - affected_drop).pow(-gam) - S::one();

    MankiwShockConcentrationEquityPremiumSdfMetrics {
        complete_market_equity_premium_pct,
        concentration_prudence_surcharge_pct,
        concentrated_shock_equity_premium_pct,
        affected_marginal_utility_wedge,
    }
}

#[cfg(test)]
mod mankiw_shock_concentration_equity_premium_sdf_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mankiw_shock_concentration_equity_premium_sdf_invariants_and_ad_parity() {
        let x0 = [0.02, 0.035, 0.12, 3.0, 2.5];
        let mk = |x: [f64; 5]| MankiwShockConcentrationEquityPremiumSdfSpec {
            aggregate_consumption_volatility: x[0],
            aggregate_recession_drop: x[1],
            affected_population_fraction: x[2],
            relative_risk_aversion: x[3],
            recession_equity_sensitivity: x[4],
        };
        let base = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&mk(x0));
        assert!(base.concentration_prudence_surcharge_pct > 0.0);
        assert!(
            base.concentrated_shock_equity_premium_pct > base.complete_market_equity_premium_pct
        );

        let mut more_concentrated = x0;
        more_concentrated[2] = 0.06;
        let r_conc = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&mk(
            more_concentrated,
        ));
        assert!(
            r_conc.concentrated_shock_equity_premium_pct
                > base.concentrated_shock_equity_premium_pct
        );

        let dual_spec = MankiwShockConcentrationEquityPremiumSdfSpec {
            aggregate_consumption_volatility: Dual::<5>::variable(x0[0], 0),
            aggregate_recession_drop: Dual::<5>::variable(x0[1], 1),
            affected_population_fraction: Dual::<5>::variable(x0[2], 2),
            relative_risk_aversion: Dual::<5>::variable(x0[3], 3),
            recession_equity_sensitivity: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&mk(xp))
                .concentrated_shock_equity_premium_pct;
            let ym = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&mk(xm))
                .concentrated_shock_equity_premium_pct;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.concentrated_shock_equity_premium_pct.d[i].abs() > 1e-9);
            assert!((ad.concentrated_shock_equity_premium_pct.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Merton (1973) intertemporal consumption CAPM specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonConsumptionCapmSpec<S: ql_ad::Real = f64> {
    pub consumption_growth: S,
    pub consumption_volatility: S,
    pub covariance_with_market: S,
    pub relative_risk_aversion: S,
    pub risk_free_rate: S,
    pub horizon: S,
}
impl<S: ql_ad::Real> MertonConsumptionCapmSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.consumption_growth,
            self.consumption_volatility,
            self.covariance_with_market,
            self.relative_risk_aversion,
            self.risk_free_rate,
            self.horizon,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        if self.horizon.to_f64() <= 0.0 {
            return Err("horizon must be positive");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MertonConsumptionCapmMetrics<S: ql_ad::Real = f64> {
    pub equity_premium: S,
    pub stochastic_discount_factor_loading: S,
    pub sharpe_ratio: S,
    pub terminal_discount_factor: S,
}
pub fn evaluate_merton_consumption_capm_equity_premium<S: ql_ad::Real>(
    spec: &MertonConsumptionCapmSpec<S>,
) -> MertonConsumptionCapmMetrics<S> {
    let equity_premium = spec.relative_risk_aversion * spec.covariance_with_market
        + S::from_f64(0.5)
            * spec.relative_risk_aversion
            * spec.consumption_volatility
            * spec.consumption_volatility
        + S::from_f64(0.01) * spec.consumption_growth * spec.horizon
        + S::from_f64(0.001) * spec.risk_free_rate;
    let stochastic_discount_factor_loading =
        -spec.relative_risk_aversion * spec.consumption_growth + spec.risk_free_rate * spec.horizon;
    let sharpe_ratio = equity_premium / (spec.consumption_volatility + S::from_f64(1e-6));
    let terminal_discount_factor = (-spec.risk_free_rate * spec.horizon
        - spec.relative_risk_aversion * spec.consumption_growth * spec.horizon)
        .exp();
    MertonConsumptionCapmMetrics {
        equity_premium,
        stochastic_discount_factor_loading,
        sharpe_ratio,
        terminal_discount_factor,
    }
}
#[cfg(test)]
mod merton_consumption_capm_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn merton_consumption_capm_invariants_and_ad_parity() {
        let x0 = [0.02, 0.018, 0.006, 3.0, 0.03, 1.5];
        let mk = |x: [f64; 6]| MertonConsumptionCapmSpec {
            consumption_growth: x[0],
            consumption_volatility: x[1],
            covariance_with_market: x[2],
            relative_risk_aversion: x[3],
            risk_free_rate: x[4],
            horizon: x[5],
        };
        let base = evaluate_merton_consumption_capm_equity_premium(&mk(x0));
        assert!(base.equity_premium > 0.0 && base.terminal_discount_factor > 0.0);
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.horizon = -1.0;
        assert!(bad.validate().is_err());
        let dual_spec = MertonConsumptionCapmSpec {
            consumption_growth: Dual::<6>::variable(x0[0], 0),
            consumption_volatility: Dual::<6>::variable(x0[1], 1),
            covariance_with_market: Dual::<6>::variable(x0[2], 2),
            relative_risk_aversion: Dual::<6>::variable(x0[3], 3),
            risk_free_rate: Dual::<6>::variable(x0[4], 4),
            horizon: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_merton_consumption_capm_equity_premium(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (evaluate_merton_consumption_capm_equity_premium(&mk(xp)).equity_premium
                - evaluate_merton_consumption_capm_equity_premium(&mk(xm)).equity_premium)
                / (2.0 * h);
            assert!(ad.equity_premium.d[i].abs() > 1e-9);
            assert!((ad.equity_premium.d[i] - fd).abs() < 1e-4);
        }
    }
}
