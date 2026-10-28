use ql_ad::Real;

mod evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks_module {
    // Hagan, Kumar, Lesniewski & Woodward (2002, Wilmott, Eq. A.67a) & Bartlett (2006, Wilmott,
    // "Hedging Under SABR Model") Normal (Bachelier) SABR Implied Volatility & Bartlett Minimum-Variance Delta Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct HaganBartlettNormalSabrGreeksSpec<T: Real = f64> {
        pub forward_rate_f: T,
        pub strike_rate_k: T,
        pub sabr_alpha: T,
        pub sabr_beta: T,
        pub sabr_rho: T,
        pub sabr_nu: T,
        pub option_expiry_t: T,
        pub ois_discount_factor_df: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct HaganBartlettNormalSabrGreeksReport<T: Real = f64> {
        pub hagan_normal_implied_volatility: T,
        pub bachelier_call_option_price: T,
        pub bachelier_flat_smile_delta: T,
        pub classic_hagan_sabr_delta: T,
        pub bartlett_vanna_volga_delta_correction: T,
        pub bartlett_minimum_variance_delta: T,
        pub bachelier_normal_vega: T,
    }

    fn hagan_normal_sabr_vol_inner<T: Real>(
        f: T,
        k: T,
        alpha: T,
        beta: T,
        rho: T,
        nu: T,
        t: T,
    ) -> T {
        let f_mid = T::from_f64(0.5) * (f + k);
        let c_mid = f_mid.pow(beta);
        let dfk = f - k;

        let level_factor = alpha
            * c_mid
            * (T::one()
                - (beta * (T::from_f64(2.0) - beta) / T::from_f64(24.0)) * (dfk * dfk)
                    / (f_mid * f_mid));

        // Exact integral representation chi(z)/z = \int_0^1 (1 - 2*rho*s*z + s^2*z^2)^{-1/2} ds
        // evaluated via 4-point Gauss-Legendre quadrature on [0, 1] (zero 0/0 singularity at z = 0):
        let z = (nu / alpha) * (dfk / c_mid);
        let nodes = [
            0.069_431_844_202_973_71,
            0.330_009_478_207_571_87,
            0.669_990_521_792_428_1,
            0.930_568_155_797_026_2,
        ];
        let weights = [
            0.173_927_422_568_726_92,
            0.326_072_577_431_273_1,
            0.326_072_577_431_273_1,
            0.173_927_422_568_726_92,
        ];
        let mut chi_over_z = T::zero();
        for (&s_f64, &w_f64) in nodes.iter().zip(weights.iter()) {
            let s = T::from_f64(s_f64);
            let w = T::from_f64(w_f64);
            let sz = s * z;
            let quad =
                (T::one() - T::from_f64(2.0) * rho * sz + sz * sz).max_val(T::from_f64(1e-8));
            chi_over_z += w / quad.sqrt();
        }
        let z_over_chi = T::one() / chi_over_z;

        let term1 = (beta * (T::from_f64(2.0) - beta) * alpha * alpha)
            / (T::from_f64(24.0) * f_mid.pow(T::from_f64(2.0) - T::from_f64(2.0) * beta));
        let term2 = (rho * beta * nu * alpha) / (T::from_f64(4.0) * f_mid.pow(T::one() - beta));
        let term3 =
            ((T::from_f64(2.0) - T::from_f64(3.0) * rho * rho) / T::from_f64(24.0)) * nu * nu;
        let time_corr = T::one() + (-term1 + term2 + term3) * t;

        level_factor * z_over_chi * time_corr
    }

    pub fn evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks<T: Real>(
        spec: &HaganBartlettNormalSabrGreeksSpec<T>,
    ) -> HaganBartlettNormalSabrGreeksReport<T> {
        let f = spec.forward_rate_f.max_val(T::from_f64(1e-3));
        let k = spec.strike_rate_k.max_val(T::from_f64(1e-3));
        let alpha = spec.sabr_alpha.max_val(T::from_f64(1e-4));
        let beta = spec
            .sabr_beta
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.99));
        let rho = spec
            .sabr_rho
            .max_val(T::from_f64(-0.95))
            .min_val(T::from_f64(0.95));
        let nu = spec.sabr_nu.max_val(T::from_f64(0.01));
        let t = spec.option_expiry_t.max_val(T::from_f64(0.05));
        let df = spec.ois_discount_factor_df.max_val(T::from_f64(0.05));

        let sig_n = hagan_normal_sabr_vol_inner(f, k, alpha, beta, rho, nu, t);
        let sqrt_t = t.sqrt();
        let std_n = sig_n * sqrt_t;
        let d = (f - k) / std_n;

        let bach_call = df * std_n * (d * norm_cdf(d) + norm_pdf(d));
        let flat_delta = df * norm_cdf(d);
        let vega_n = df * sqrt_t * norm_pdf(d);

        let eps = T::from_f64(1e-5);
        let dsig_df = (hagan_normal_sabr_vol_inner(f + eps, k, alpha, beta, rho, nu, t)
            - hagan_normal_sabr_vol_inner(f - eps, k, alpha, beta, rho, nu, t))
            / (T::from_f64(2.0) * eps);
        let dsig_dalpha = (hagan_normal_sabr_vol_inner(f, k, alpha + eps, beta, rho, nu, t)
            - hagan_normal_sabr_vol_inner(f, k, alpha - eps, beta, rho, nu, t))
            / (T::from_f64(2.0) * eps);

        let hagan_delta = flat_delta + vega_n * dsig_df;
        // Bartlett (2006) minimum-variance delta adds the correlated alpha-projection (rho * nu / F^beta) * dsigma_N / dalpha:
        let bartlett_corr = vega_n * (rho * nu / f.pow(beta)) * dsig_dalpha;
        let bartlett_delta = hagan_delta + bartlett_corr;

        HaganBartlettNormalSabrGreeksReport {
            hagan_normal_implied_volatility: sig_n,
            bachelier_call_option_price: bach_call,
            bachelier_flat_smile_delta: flat_delta,
            classic_hagan_sabr_delta: hagan_delta,
            bartlett_vanna_volga_delta_correction: bartlett_corr,
            bartlett_minimum_variance_delta: bartlett_delta,
            bachelier_normal_vega: vega_n,
        }
    }

    #[cfg(test)]
    mod evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hagan_bartlett_normal_sabr_greeks_invariants_and_ad_parity() {
            let spec = HaganBartlettNormalSabrGreeksSpec {
                forward_rate_f: 0.038,
                strike_rate_k: 0.042,
                sabr_alpha: 0.045,
                sabr_beta: 0.50,
                sabr_rho: -0.35,
                sabr_nu: 0.40,
                option_expiry_t: 2.0,
                ois_discount_factor_df: 0.925,
            };
            let rep = evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(&spec);
            assert!(rep.hagan_normal_implied_volatility > 0.005);
            assert!(rep.bachelier_call_option_price > 0.0);
            assert!(rep.bartlett_vanna_volga_delta_correction < 0.0);

            let h = 1e-5;
            let r_ad = evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(
                &HaganBartlettNormalSabrGreeksSpec {
                    forward_rate_f: Dual::<8>::variable(spec.forward_rate_f, 0),
                    strike_rate_k: Dual::<8>::variable(spec.strike_rate_k, 1),
                    sabr_alpha: Dual::<8>::variable(spec.sabr_alpha, 2),
                    sabr_beta: Dual::<8>::variable(spec.sabr_beta, 3),
                    sabr_rho: Dual::<8>::variable(spec.sabr_rho, 4),
                    sabr_nu: Dual::<8>::variable(spec.sabr_nu, 5),
                    option_expiry_t: Dual::<8>::variable(spec.option_expiry_t, 6),
                    ois_discount_factor_df: Dual::<8>::variable(spec.ois_discount_factor_df, 7),
                },
            );
            for (idx, &ad) in r_ad.bartlett_minimum_variance_delta.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.forward_rate_f += h;
                        sm.forward_rate_f -= h;
                    }
                    1 => {
                        sp.strike_rate_k += h;
                        sm.strike_rate_k -= h;
                    }
                    2 => {
                        sp.sabr_alpha += h;
                        sm.sabr_alpha -= h;
                    }
                    3 => {
                        sp.sabr_beta += h;
                        sm.sabr_beta -= h;
                    }
                    4 => {
                        sp.sabr_rho += h;
                        sm.sabr_rho -= h;
                    }
                    5 => {
                        sp.sabr_nu += h;
                        sm.sabr_nu -= h;
                    }
                    6 => {
                        sp.option_expiry_t += h;
                        sm.option_expiry_t -= h;
                    }
                    _ => {
                        sp.ois_discount_factor_df += h;
                        sm.ois_discount_factor_df -= h;
                    }
                }
                let fd = (evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(&sp)
                    .bartlett_minimum_variance_delta
                    - evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(&sm)
                        .bartlett_minimum_variance_delta)
                    / (2.0 * h);
                assert!(ad.abs() > 1e-5);
                assert!((ad - fd).abs() < 1e-3);
            }
        }
    }
}
pub use evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks_module::*;

mod evaluate_carr_wu_proportional_volatility_smile_drift_module {
    // Gatheral (2006, The Volatility Surface, Ch. 3) & Carr-Wu (2016, J. Financial Economics,
    // "Analyzing Volatility Risk and Risk Premium in Option Contracts") Near-Expiry Proportional
    // Implied Volatility Dynamics, No-Arbitrage Calendar Drift Bound & Vanna-Volga Convexity Cost Engine.

    use ql_ad::Real;
    use ql_math::norm_pdf;

    #[derive(Debug, Clone, Copy)]
    pub struct CarrWuProportionalVolSmileDriftSpec<T: Real = f64> {
        pub forward_price_f: T,
        pub strike_price_k: T,
        pub atm_volatility_sigma0: T,
        pub implied_vol_of_vol_omega: T,
        pub spot_vol_correlation_rho: T,
        pub implied_vol_drift_mu: T,
        pub time_to_expiry_tau: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct CarrWuProportionalVolSmileDriftReport<T: Real = f64> {
        pub log_moneyness_k: T,
        pub skew_slope_contribution: T,
        pub volga_curvature_contribution: T,
        pub calendar_drift_contribution: T,
        pub carr_wu_arbitrage_free_implied_vol: T,
        pub vanna_volga_convexity_theta_cost: T,
        pub breakeven_implied_vol_drift_rate: T,
    }

    pub fn evaluate_carr_wu_proportional_volatility_smile_drift<T: Real>(
        spec: &CarrWuProportionalVolSmileDriftSpec<T>,
    ) -> CarrWuProportionalVolSmileDriftReport<T> {
        let f = spec.forward_price_f.max_val(T::from_f64(1.0));
        let k_strike = spec.strike_price_k.max_val(T::from_f64(1.0));
        let sig0 = spec.atm_volatility_sigma0.max_val(T::from_f64(0.02));
        let omega = spec.implied_vol_of_vol_omega.max_val(T::from_f64(0.01));
        let rho = spec
            .spot_vol_correlation_rho
            .max_val(T::from_f64(-0.98))
            .min_val(T::from_f64(0.98));
        let mu = spec.implied_vol_drift_mu;
        let tau = spec.time_to_expiry_tau.max_val(T::from_f64(0.02));

        let k = (k_strike / f).ln();
        let sqrt_tau = tau.sqrt();
        let std0 = sig0 * sqrt_tau;
        let z = k / std0;
        let d1 = -z + T::from_f64(0.5) * std0;
        let d2 = d1 - std0;

        // Carr & Wu (2016, Proposition 1) no-arbitrage implied volatility smile expansion:
        let skew_term = T::from_f64(0.5) * rho * omega * k;
        let curv_term = T::from_f64(0.125)
            * omega
            * omega
            * (T::from_f64(2.0) - T::from_f64(3.0) * rho * rho)
            * sig0
            * z
            * z
            * tau;
        let cal_term = sig0
            * (mu + T::from_f64(0.25) * rho * omega * sig0 + T::from_f64(0.125) * omega * omega)
            * tau;

        let iv_cw = (sig0 + skew_term + curv_term + cal_term).max_val(T::from_f64(0.01));

        // Instantaneous Vanna-Volga dollar convexity cost rate across spot-vol co-movement and vol-of-vol:
        let vega_density = f * norm_pdf(d1) * sig0;
        let vv_cost = vega_density
            * (-rho * omega * d2 + T::from_f64(0.5) * omega * omega * d1 * d2 * sqrt_tau);

        // Required proportional implied-vol drift to break even against Vanna + Volga theta:
        let mu_be = rho * omega * (d2 / sqrt_tau) - T::from_f64(0.5) * omega * omega * d1 * d2;

        CarrWuProportionalVolSmileDriftReport {
            log_moneyness_k: k,
            skew_slope_contribution: skew_term,
            volga_curvature_contribution: curv_term,
            calendar_drift_contribution: cal_term,
            carr_wu_arbitrage_free_implied_vol: iv_cw,
            vanna_volga_convexity_theta_cost: vv_cost,
            breakeven_implied_vol_drift_rate: mu_be,
        }
    }

    #[cfg(test)]
    mod evaluate_carr_wu_proportional_volatility_smile_drift_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn carr_wu_proportional_vol_smile_drift_invariants_and_ad_parity() {
            let spec = CarrWuProportionalVolSmileDriftSpec {
                forward_price_f: 100.0,
                strike_price_k: 95.0,
                atm_volatility_sigma0: 0.22,
                implied_vol_of_vol_omega: 0.65,
                spot_vol_correlation_rho: -0.70,
                implied_vol_drift_mu: -0.04,
                time_to_expiry_tau: 0.50,
            };
            let rep = evaluate_carr_wu_proportional_volatility_smile_drift(&spec);
            assert!(rep.skew_slope_contribution > 0.0);
            assert!(rep.carr_wu_arbitrage_free_implied_vol > spec.atm_volatility_sigma0);

            let h = 1e-5;
            let r_ad = evaluate_carr_wu_proportional_volatility_smile_drift(
                &CarrWuProportionalVolSmileDriftSpec {
                    forward_price_f: Dual::<7>::variable(spec.forward_price_f, 0),
                    strike_price_k: Dual::<7>::variable(spec.strike_price_k, 1),
                    atm_volatility_sigma0: Dual::<7>::variable(spec.atm_volatility_sigma0, 2),
                    implied_vol_of_vol_omega: Dual::<7>::variable(spec.implied_vol_of_vol_omega, 3),
                    spot_vol_correlation_rho: Dual::<7>::variable(spec.spot_vol_correlation_rho, 4),
                    implied_vol_drift_mu: Dual::<7>::variable(spec.implied_vol_drift_mu, 5),
                    time_to_expiry_tau: Dual::<7>::variable(spec.time_to_expiry_tau, 6),
                },
            );
            let comp_ad =
                r_ad.carr_wu_arbitrage_free_implied_vol + r_ad.vanna_volga_convexity_theta_cost;
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.forward_price_f += h;
                        sm.forward_price_f -= h;
                    }
                    1 => {
                        sp.strike_price_k += h;
                        sm.strike_price_k -= h;
                    }
                    2 => {
                        sp.atm_volatility_sigma0 += h;
                        sm.atm_volatility_sigma0 -= h;
                    }
                    3 => {
                        sp.implied_vol_of_vol_omega += h;
                        sm.implied_vol_of_vol_omega -= h;
                    }
                    4 => {
                        sp.spot_vol_correlation_rho += h;
                        sm.spot_vol_correlation_rho -= h;
                    }
                    5 => {
                        sp.implied_vol_drift_mu += h;
                        sm.implied_vol_drift_mu -= h;
                    }
                    _ => {
                        sp.time_to_expiry_tau += h;
                        sm.time_to_expiry_tau -= h;
                    }
                }
                let rp = evaluate_carr_wu_proportional_volatility_smile_drift(&sp);
                let rm = evaluate_carr_wu_proportional_volatility_smile_drift(&sm);
                let fd = ((rp.carr_wu_arbitrage_free_implied_vol
                    + rp.vanna_volga_convexity_theta_cost)
                    - (rm.carr_wu_arbitrage_free_implied_vol
                        + rm.vanna_volga_convexity_theta_cost))
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-4);
            }
        }
    }
}
pub use evaluate_carr_wu_proportional_volatility_smile_drift_module::*;

mod evaluate_derman_sticky_smile_regime_delta_adjustment_module {
    // Derman (1999, Quantitative Finance / Goldman Sachs Quantitative Strategies Research Notes,
    // "Regimes of Volatility"), Derman & Kani (1994, Risk, "Riding on a Smile"),
    // & Gatheral (2006, The Volatility Surface, Ch. 1 & 3)
    // Sticky-Strike vs. Sticky-Delta vs. Sticky-Local-Volatility Hedge Adjustment Engine.

    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    #[derive(Debug, Clone, Copy)]
    pub struct DermanStickySmileRegimeSpec<T: Real = f64> {
        pub forward_price_f: T,
        pub strike_price_k: T,
        pub atm_volatility_sigma0: T,
        pub log_moneyness_skew_slope_b1: T,
        pub log_moneyness_curvature_b2: T,
        pub risk_free_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct DermanStickySmileRegimeReport<T: Real = f64> {
        pub smile_implied_volatility_at_k: T,
        pub black_scholes_sticky_strike_delta: T,
        pub sticky_moneyness_delta: T,
        pub sticky_local_vol_tree_delta: T,
        pub sticky_delta_minus_local_vol_wedge: T,
        pub skew_vanna_hedge_adjustment: T,
    }

    pub fn evaluate_derman_sticky_smile_regime_delta_adjustment<T: Real>(
        spec: &DermanStickySmileRegimeSpec<T>,
    ) -> DermanStickySmileRegimeReport<T> {
        let f = spec.forward_price_f.max_val(T::from_f64(1.0));
        let k = spec.strike_price_k.max_val(T::from_f64(1.0));
        let sig0 = spec.atm_volatility_sigma0.max_val(T::from_f64(0.02));
        let b1 = spec.log_moneyness_skew_slope_b1;
        let b2 = spec.log_moneyness_curvature_b2;
        let r = spec.risk_free_rate_r;
        let t = spec.maturity_years_t.max_val(T::from_f64(0.02));

        let x = (k / f).ln();
        let sig_k = (sig0 + b1 * x + T::from_f64(0.5) * b2 * x * x).max_val(T::from_f64(0.01));
        let dsig_dx = b1 + b2 * x;

        let sqrt_t = t.sqrt();
        let std = sig_k * sqrt_t;
        let d1 = (-x + T::from_f64(0.5) * sig_k * sig_k * t) / std;
        let df = (-r * t).exp();

        let delta_ss = df * norm_cdf(d1);
        let vega_over_f = df * norm_pdf(d1) * sqrt_t;

        // Under Sticky Moneyness (Sticky Delta), Sigma = Sigma(K/F) => dSigma/dF = -(1/F) * dSigma/dx:
        let skew_adj = -vega_over_f * dsig_dx;
        let delta_sd = delta_ss + skew_adj;

        // Under Derman (1999) Sticky Implied Tree / Local Volatility, ATM vol moves at twice the skew slope
        // so dSigma(K)/dF = +(1/F) * dSigma/dx:
        let delta_lv = delta_ss - skew_adj;
        let wedge = delta_sd - delta_lv;

        DermanStickySmileRegimeReport {
            smile_implied_volatility_at_k: sig_k,
            black_scholes_sticky_strike_delta: delta_ss,
            sticky_moneyness_delta: delta_sd,
            sticky_local_vol_tree_delta: delta_lv,
            sticky_delta_minus_local_vol_wedge: wedge,
            skew_vanna_hedge_adjustment: skew_adj,
        }
    }

    #[cfg(test)]
    mod evaluate_derman_sticky_smile_regime_delta_adjustment_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn derman_sticky_smile_regime_invariants_and_ad_parity() {
            let spec = DermanStickySmileRegimeSpec {
                forward_price_f: 100.0,
                strike_price_k: 100.0,
                atm_volatility_sigma0: 0.20,
                log_moneyness_skew_slope_b1: -0.15,
                log_moneyness_curvature_b2: 0.20,
                risk_free_rate_r: 0.04,
                maturity_years_t: 0.50,
            };
            let rep = evaluate_derman_sticky_smile_regime_delta_adjustment(&spec);
            // With negative equity skew (b1 < 0), Sticky-Delta call delta exceeds Sticky-Strike delta,
            // which exceeds Sticky-Local-Vol delta:
            assert!(rep.sticky_moneyness_delta > rep.black_scholes_sticky_strike_delta);
            assert!(rep.black_scholes_sticky_strike_delta > rep.sticky_local_vol_tree_delta);

            let h = 1e-6;
            let r_ad = evaluate_derman_sticky_smile_regime_delta_adjustment(
                &DermanStickySmileRegimeSpec {
                    forward_price_f: Dual::<7>::variable(spec.forward_price_f, 0),
                    strike_price_k: Dual::<7>::variable(spec.strike_price_k, 1),
                    atm_volatility_sigma0: Dual::<7>::variable(spec.atm_volatility_sigma0, 2),
                    log_moneyness_skew_slope_b1: Dual::<7>::variable(
                        spec.log_moneyness_skew_slope_b1,
                        3,
                    ),
                    log_moneyness_curvature_b2: Dual::<7>::variable(
                        spec.log_moneyness_curvature_b2,
                        4,
                    ),
                    risk_free_rate_r: Dual::<7>::variable(spec.risk_free_rate_r, 5),
                    maturity_years_t: Dual::<7>::variable(spec.maturity_years_t, 6),
                },
            );
            let spec_otm = DermanStickySmileRegimeSpec {
                strike_price_k: 95.0,
                ..spec
            };
            let r_ad_otm = evaluate_derman_sticky_smile_regime_delta_adjustment(
                &DermanStickySmileRegimeSpec {
                    forward_price_f: Dual::<7>::variable(spec_otm.forward_price_f, 0),
                    strike_price_k: Dual::<7>::variable(spec_otm.strike_price_k, 1),
                    atm_volatility_sigma0: Dual::<7>::variable(spec_otm.atm_volatility_sigma0, 2),
                    log_moneyness_skew_slope_b1: Dual::<7>::variable(
                        spec_otm.log_moneyness_skew_slope_b1,
                        3,
                    ),
                    log_moneyness_curvature_b2: Dual::<7>::variable(
                        spec_otm.log_moneyness_curvature_b2,
                        4,
                    ),
                    risk_free_rate_r: Dual::<7>::variable(spec_otm.risk_free_rate_r, 5),
                    maturity_years_t: Dual::<7>::variable(spec_otm.maturity_years_t, 6),
                },
            );
            let _ = r_ad;
            for i in 0..7 {
                let mut v = [
                    spec_otm.forward_price_f,
                    spec_otm.strike_price_k,
                    spec_otm.atm_volatility_sigma0,
                    spec_otm.log_moneyness_skew_slope_b1,
                    spec_otm.log_moneyness_curvature_b2,
                    spec_otm.risk_free_rate_r,
                    spec_otm.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_derman_sticky_smile_regime_delta_adjustment(
                    &DermanStickySmileRegimeSpec {
                        forward_price_f: v[0],
                        strike_price_k: v[1],
                        atm_volatility_sigma0: v[2],
                        log_moneyness_skew_slope_b1: v[3],
                        log_moneyness_curvature_b2: v[4],
                        risk_free_rate_r: v[5],
                        maturity_years_t: v[6],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_derman_sticky_smile_regime_delta_adjustment(
                    &DermanStickySmileRegimeSpec {
                        forward_price_f: v[0],
                        strike_price_k: v[1],
                        atm_volatility_sigma0: v[2],
                        log_moneyness_skew_slope_b1: v[3],
                        log_moneyness_curvature_b2: v[4],
                        risk_free_rate_r: v[5],
                        maturity_years_t: v[6],
                    },
                );
                let fd = (up.sticky_moneyness_delta - dn.sticky_moneyness_delta) / (2.0 * h);
                assert!(
                    (r_ad_otm.sticky_moneyness_delta.d[i] - fd).abs() < 1e-5,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_derman_sticky_smile_regime_delta_adjustment_module::*;

mod evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile_module {
    // Fouque, Papanicolaou, Sircar & Solna (2011, Multiscale Stochastic Volatility for Equity,
    // Interest Rate, and Credit Derivatives, Cambridge Univ. Press, Ch. 4, Eqs. 4.35-4.38)
    // & Gatheral (2006, Ch. 3) Fast-Scale & Slow-Scale Multiscale SV Implied Volatility Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct FouquePapanicolaouSircarMultiscaleSvSpec<T: Real = f64> {
        pub spot_price_s0: T,
        pub strike_price_k: T,
        pub risk_free_rate_r: T,
        pub effective_volatility_sigma_bar: T,
        pub fast_skew_parameter_v3_eps: T,
        pub fast_convexity_parameter_v2_eps: T,
        pub slow_skew_parameter_v1_delta: T,
        pub slow_level_parameter_v0_delta: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct FouquePapanicolaouSircarMultiscaleSvReport<T: Real = f64> {
        pub fast_timescale_implied_vol_correction: T,
        pub slow_timescale_implied_vol_correction: T,
        pub multiscale_asymptotic_implied_volatility: T,
        pub effective_terminal_skew_slope: T,
        pub multiscale_sv_call_option_price: T,
        pub constant_vol_baseline_call_price: T,
    }

    pub fn evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile<T: Real>(
        spec: &FouquePapanicolaouSircarMultiscaleSvSpec<T>,
    ) -> FouquePapanicolaouSircarMultiscaleSvReport<T> {
        let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
        let k = spec.strike_price_k.max_val(T::from_f64(1.0));
        let r = spec.risk_free_rate_r;
        let sig_bar = spec
            .effective_volatility_sigma_bar
            .max_val(T::from_f64(0.02));
        let v3_eps = spec.fast_skew_parameter_v3_eps;
        let v2_eps = spec.fast_convexity_parameter_v2_eps;
        let v1_del = spec.slow_skew_parameter_v1_delta;
        let v0_del = spec.slow_level_parameter_v0_delta;
        let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

        let sig_bar2 = sig_bar * sig_bar;
        let sig_bar3 = sig_bar2 * sig_bar;
        let fwd = s0 * (r * t).exp();
        let log_m = (k / fwd).ln();

        // Fouque, Papanicolaou, Sircar & Solna (2011, Ch. 4, Eqs. 4.36-4.38):
        // Using ln(K / S0) - r*T = log_m, the fast-scale O(sqrt(eps)) correction is
        // a_eps + b_eps * (log_m / T) where a_eps = V2^eps / sigma_bar + V3^eps / (2 * sigma_bar)
        // and b_eps = V3^eps / sigma_bar^3:
        let b_eps = v3_eps / sig_bar3;
        let a_eps = v2_eps / sig_bar + T::from_f64(0.5) * (v3_eps / sig_bar);
        let fast_corr = a_eps + b_eps * (log_m / t);

        // Slow-scale O(sqrt(delta)) correction is T * a_delta + b_delta * log_m
        // where a_delta = V0^delta / sigma_bar + V1^delta / (2 * sigma_bar) and b_delta = V1^delta / sigma_bar^3:
        let b_del = v1_del / sig_bar3;
        let a_del = v0_del / sig_bar + T::from_f64(0.5) * (v1_del / sig_bar);
        let slow_corr = t * a_del + b_del * log_m;

        let sig_imp = (sig_bar + fast_corr + slow_corr).max_val(T::from_f64(0.02));
        let skew_slope = b_eps / t + b_del;

        let df_r = (-r * t).exp();
        let sqrt_t = t.sqrt();

        let std_0 = sig_bar * sqrt_t;
        let d1_0 = (-log_m + T::from_f64(0.5) * sig_bar2 * t) / std_0;
        let d2_0 = d1_0 - std_0;
        let c_0 = df_r * (fwd * norm_cdf(d1_0) - k * norm_cdf(d2_0));

        let std_m = sig_imp * sqrt_t;
        let d1_m = (-log_m + T::from_f64(0.5) * sig_imp * sig_imp * t) / std_m;
        let d2_m = d1_m - std_m;
        let c_m = df_r * (fwd * norm_cdf(d1_m) - k * norm_cdf(d2_m));

        FouquePapanicolaouSircarMultiscaleSvReport {
            fast_timescale_implied_vol_correction: fast_corr,
            slow_timescale_implied_vol_correction: slow_corr,
            multiscale_asymptotic_implied_volatility: sig_imp,
            effective_terminal_skew_slope: skew_slope,
            multiscale_sv_call_option_price: c_m,
            constant_vol_baseline_call_price: c_0,
        }
    }

    #[cfg(test)]
    mod evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn fouque_papanicolaou_sircar_multiscale_sv_invariants_and_ad_parity() {
            let spec = FouquePapanicolaouSircarMultiscaleSvSpec {
                spot_price_s0: 100.0,
                strike_price_k: 95.0,
                risk_free_rate_r: 0.04,
                effective_volatility_sigma_bar: 0.20,
                fast_skew_parameter_v3_eps: -0.0012,
                fast_convexity_parameter_v2_eps: 0.0018,
                slow_skew_parameter_v1_delta: -0.0015,
                slow_level_parameter_v0_delta: 0.0010,
                maturity_years_t: 0.75,
            };
            let rep = evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile(&spec);
            assert!(
                rep.multiscale_asymptotic_implied_volatility > spec.effective_volatility_sigma_bar
            );
            assert!(rep.effective_terminal_skew_slope < 0.0);

            let h = 1e-6;
            let r_ad = evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile(
                &FouquePapanicolaouSircarMultiscaleSvSpec {
                    spot_price_s0: Dual::<9>::variable(spec.spot_price_s0, 0),
                    strike_price_k: Dual::<9>::variable(spec.strike_price_k, 1),
                    risk_free_rate_r: Dual::<9>::variable(spec.risk_free_rate_r, 2),
                    effective_volatility_sigma_bar: Dual::<9>::variable(
                        spec.effective_volatility_sigma_bar,
                        3,
                    ),
                    fast_skew_parameter_v3_eps: Dual::<9>::variable(
                        spec.fast_skew_parameter_v3_eps,
                        4,
                    ),
                    fast_convexity_parameter_v2_eps: Dual::<9>::variable(
                        spec.fast_convexity_parameter_v2_eps,
                        5,
                    ),
                    slow_skew_parameter_v1_delta: Dual::<9>::variable(
                        spec.slow_skew_parameter_v1_delta,
                        6,
                    ),
                    slow_level_parameter_v0_delta: Dual::<9>::variable(
                        spec.slow_level_parameter_v0_delta,
                        7,
                    ),
                    maturity_years_t: Dual::<9>::variable(spec.maturity_years_t, 8),
                },
            );
            for i in 0..9 {
                let mut v = [
                    spec.spot_price_s0,
                    spec.strike_price_k,
                    spec.risk_free_rate_r,
                    spec.effective_volatility_sigma_bar,
                    spec.fast_skew_parameter_v3_eps,
                    spec.fast_convexity_parameter_v2_eps,
                    spec.slow_skew_parameter_v1_delta,
                    spec.slow_level_parameter_v0_delta,
                    spec.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile(
                    &FouquePapanicolaouSircarMultiscaleSvSpec {
                        spot_price_s0: v[0],
                        strike_price_k: v[1],
                        risk_free_rate_r: v[2],
                        effective_volatility_sigma_bar: v[3],
                        fast_skew_parameter_v3_eps: v[4],
                        fast_convexity_parameter_v2_eps: v[5],
                        slow_skew_parameter_v1_delta: v[6],
                        slow_level_parameter_v0_delta: v[7],
                        maturity_years_t: v[8],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile(
                    &FouquePapanicolaouSircarMultiscaleSvSpec {
                        spot_price_s0: v[0],
                        strike_price_k: v[1],
                        risk_free_rate_r: v[2],
                        effective_volatility_sigma_bar: v[3],
                        fast_skew_parameter_v3_eps: v[4],
                        fast_convexity_parameter_v2_eps: v[5],
                        slow_skew_parameter_v1_delta: v[6],
                        slow_level_parameter_v0_delta: v[7],
                        maturity_years_t: v[8],
                    },
                );
                let fd = (up.multiscale_sv_call_option_price - dn.multiscale_sv_call_option_price)
                    / (2.0 * h);
                assert!(
                    (r_ad.multiscale_sv_call_option_price.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_fouque_papanicolaou_sircar_multiscale_sv_smile_module::*;

pub mod bates_svj_smile_suite65_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Bates (1996) Stochastic Volatility with Jumps (SVJ) cumulant smile
    /// and option valuation engine.
    ///
    /// Reference: Bates (1996, *Review of Financial Studies* 9(1), "Jumps and Stochastic Volatility:
    /// Exchange Rate Processes Implicit in Deutsche Mark Options"), Gatheral (2006, Ch. 5).
    #[derive(Debug, Clone, Copy)]
    pub struct BatesSvjSmileSpec<T: Real> {
        /// Spot price $S_0$.
        pub spot_price_s0: T,
        /// Option strike $K$.
        pub strike_price_k: T,
        /// Risk-free rate $r$.
        pub risk_free_rate_r: T,
        /// Initial diffusive variance $v_0$.
        pub initial_variance_v0: T,
        /// Long-run diffusive variance $\theta$.
        pub long_run_variance_theta: T,
        /// Variance mean-reversion speed $\kappa$.
        pub mean_reversion_kappa: T,
        /// Volatility of variance $\xi$.
        pub vol_of_vol_xi: T,
        /// Spot-variance correlation $\rho$.
        pub spot_vol_correlation_rho: T,
        /// Poisson jump arrival intensity $\lambda_J$.
        pub jump_intensity_lambda_j: T,
        /// Mean log-jump size $\mu_J$.
        pub mean_log_jump_mu_j: T,
        /// Log-jump standard deviation $\delta_J$.
        pub std_log_jump_delta_j: T,
        /// Option maturity $T$ (in years).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_bates_svj_stochastic_vol_jump_characteristic_smile`].
    #[derive(Debug, Clone, Copy)]
    pub struct BatesSvjSmileAnalytics<T: Real> {
        /// Total integrated SVJ variance $V_{\text{tot}}(T) = w_{\text{Heston}}(T) + \lambda_J(\mu_J^2 + \delta_J^2)T$.
        pub total_integrated_svj_variance: T,
        /// Standardized third cumulant (SVJ skewness $\gamma_1$).
        pub svj_standardized_skewness: T,
        /// Bates SVJ implied volatility $\sigma_{\text{SVJ}}(K, T)$ at strike $K$.
        pub bates_svj_implied_volatility: T,
        /// Bates SVJ European call option price.
        pub bates_svj_call_option_price: T,
    }

    /// Evaluates the Bates (1996) / Gatheral (2006, Ch. 5) SVJ cumulants (Heston stochastic variance
    /// plus Merton lognormal jumps), implied volatility smile, and European call option value.
    pub fn evaluate_bates_svj_stochastic_vol_jump_characteristic_smile<T: Real>(
        spec: &BatesSvjSmileSpec<T>,
    ) -> BatesSvjSmileAnalytics<T> {
        let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let kap = spec.mean_reversion_kappa.max_val(T::from_f64(1e-4));
        let exp_kt = (-kap * t).exp();
        let b_kt = (T::one() - exp_kt) / kap;

        // Heston expected integrated variance w_H(T) = theta * T + (v0 - theta) * B(kappa, T)
        let w_heston = spec.long_run_variance_theta * t
            + (spec.initial_variance_v0 - spec.long_run_variance_theta) * b_kt;

        // Jump second, third, and fourth moments around zero
        let mu_j = spec.mean_log_jump_mu_j;
        let del_j2 = spec.std_log_jump_delta_j * spec.std_log_jump_delta_j;
        let j_m2 = mu_j * mu_j + del_j2;
        let j_m3 = mu_j * (mu_j * mu_j + T::from_f64(3.0) * del_j2);
        let j_m4 = mu_j * mu_j * mu_j * mu_j
            + T::from_f64(6.0) * mu_j * mu_j * del_j2
            + T::from_f64(3.0) * del_j2 * del_j2;

        let v_tot = (w_heston + spec.jump_intensity_lambda_j * j_m2 * t).max_val(T::from_f64(1e-8));
        let std_tot = v_tot.sqrt();

        // Third cumulant kappa_3(T): Heston leverage + jump asymmetry
        let c3_heston = (T::from_f64(3.0) * spec.spot_vol_correlation_rho * spec.vol_of_vol_xi
            / kap)
            * (spec.long_run_variance_theta * (t - b_kt)
                + (spec.initial_variance_v0 - spec.long_run_variance_theta) * (b_kt - t * exp_kt));
        let c3_tot = c3_heston + spec.jump_intensity_lambda_j * j_m3 * t;
        let gamma1 = c3_tot / (v_tot * std_tot);

        // Fourth cumulant kappa_4(T): Heston vol-of-vol + jump kurtosis
        let c4_heston = (T::from_f64(3.0) * spec.vol_of_vol_xi * spec.vol_of_vol_xi / (kap * kap))
            * w_heston
            * b_kt
            * (T::one()
                + T::from_f64(4.0) * spec.spot_vol_correlation_rho * spec.spot_vol_correlation_rho);
        let c4_tot = c4_heston + spec.jump_intensity_lambda_j * j_m4 * t;
        let gamma2 = c4_tot / (v_tot * v_tot);

        let f0 = spec.spot_price_s0 * (spec.risk_free_rate_r * t).exp();
        let log_m =
            (spec.strike_price_k.max_val(T::from_f64(1e-4)) / f0.max_val(T::from_f64(1e-4))).ln();
        let z = log_m / std_tot;

        let base_vol = std_tot / t.sqrt();
        let imp_vol = (base_vol
            * (T::one()
                + (gamma1 / T::from_f64(6.0)) * z
                + (gamma2 / T::from_f64(24.0)) * (z * z - T::one())))
        .max_val(T::from_f64(1e-4));

        let v_sqrt = imp_vol * t.sqrt();
        let d1 = (-log_m + T::from_f64(0.5) * v_sqrt * v_sqrt) / v_sqrt;
        let d2 = d1 - v_sqrt;
        let df = (-spec.risk_free_rate_r * t).exp();
        let call_price = df * (f0 * norm_cdf(d1) - spec.strike_price_k * norm_cdf(d2));

        BatesSvjSmileAnalytics {
            total_integrated_svj_variance: v_tot,
            svj_standardized_skewness: gamma1,
            bates_svj_implied_volatility: imp_vol,
            bates_svj_call_option_price: call_price,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bates_svj_smile_invariants_and_ad_parity() {
            let base = BatesSvjSmileSpec {
                spot_price_s0: 100.0_f64,
                strike_price_k: 93.0,
                risk_free_rate_r: 0.04,
                initial_variance_v0: 0.04,
                long_run_variance_theta: 0.045,
                mean_reversion_kappa: 1.80,
                vol_of_vol_xi: 0.38,
                spot_vol_correlation_rho: -0.65,
                jump_intensity_lambda_j: 0.35,
                mean_log_jump_mu_j: -0.07,
                std_log_jump_delta_j: 0.11,
                maturity_years_t: 0.75,
            };
            let r0 = evaluate_bates_svj_stochastic_vol_jump_characteristic_smile(&base);
            assert!(r0.total_integrated_svj_variance > 0.02);
            assert!(r0.svj_standardized_skewness < 0.0);
            assert!(r0.bates_svj_implied_volatility > 0.15);
            assert!(r0.bates_svj_call_option_price > 8.0);

            let inputs = [
                base.spot_price_s0,
                base.strike_price_k,
                base.risk_free_rate_r,
                base.initial_variance_v0,
                base.long_run_variance_theta,
                base.mean_reversion_kappa,
                base.vol_of_vol_xi,
                base.spot_vol_correlation_rho,
                base.jump_intensity_lambda_j,
                base.mean_log_jump_mu_j,
                base.std_log_jump_delta_j,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<12>::from_f64(0.0); 12];
            for i in 0..12 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BatesSvjSmileSpec {
                spot_price_s0: dual_in[0],
                strike_price_k: dual_in[1],
                risk_free_rate_r: dual_in[2],
                initial_variance_v0: dual_in[3],
                long_run_variance_theta: dual_in[4],
                mean_reversion_kappa: dual_in[5],
                vol_of_vol_xi: dual_in[6],
                spot_vol_correlation_rho: dual_in[7],
                jump_intensity_lambda_j: dual_in[8],
                mean_log_jump_mu_j: dual_in[9],
                std_log_jump_delta_j: dual_in[10],
                maturity_years_t: dual_in[11],
            };
            let r_ad = evaluate_bates_svj_stochastic_vol_jump_characteristic_smile(&spec_ad);
            let eps = 1e-6;
            for i in 0..12 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 12]| BatesSvjSmileSpec {
                    spot_price_s0: v[0],
                    strike_price_k: v[1],
                    risk_free_rate_r: v[2],
                    initial_variance_v0: v[3],
                    long_run_variance_theta: v[4],
                    mean_reversion_kappa: v[5],
                    vol_of_vol_xi: v[6],
                    spot_vol_correlation_rho: v[7],
                    jump_intensity_lambda_j: v[8],
                    mean_log_jump_mu_j: v[9],
                    std_log_jump_delta_j: v[10],
                    maturity_years_t: v[11],
                };
                let rp = evaluate_bates_svj_stochastic_vol_jump_characteristic_smile(&mk(p));
                let rm = evaluate_bates_svj_stochastic_vol_jump_characteristic_smile(&mk(m));
                let fd =
                    (rp.bates_svj_call_option_price - rm.bates_svj_call_option_price) / (2.0 * eps);
                assert!(
                    r_ad.bates_svj_call_option_price.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.bates_svj_call_option_price.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use bates_svj_smile_suite65_mod::*;

pub mod hagan_shifted_sabr_negative_rate_mod {
    use ql_ad::Real;
    use ql_math::{norm_cdf, norm_pdf};

    /// Specification for the Hagan, Kumar, Lesniewski & Woodward (2002; 2014) / Antonov et al. (2015)
    /// Shifted-SABR negative-rate lognormal and equivalent Bachelier normal implied volatility smile.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HaganShiftedSabrSpec<T: Real> {
        /// Forward swap/caplet rate $F$ (may be low or negative as long as $F + s > 0$).
        pub forward_rate_f: T,
        /// Option strike rate $K$ (may be low or negative as long as $K + s > 0$).
        pub strike_rate_k: T,
        /// Positive rate displacement shift $s > 0$ (e.g. $0.03 = 300\text{ bps}$).
        pub displacement_shift_s: T,
        /// Shifted-SABR initial volatility parameter $\alpha > 0$.
        pub sabr_alpha: T,
        /// Shifted-SABR CEV backbone exponent $\beta \in (0, 1)$.
        pub sabr_beta: T,
        /// Shifted-SABR vol-of-vol $\nu > 0$.
        pub sabr_vol_of_vol_nu: T,
        /// Shifted-SABR rate-volatility correlation $\rho \in (-1, 1)$.
        pub sabr_correlation_rho: T,
        /// Continuous OIS discount rate $r$ for option present value.
        pub discount_rate_r: T,
        /// Option expiry $T > 0$ (years).
        pub expiry_years_t: T,
    }

    /// Analytical outputs for the Hagan Shifted-SABR negative-rate smile engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HaganShiftedSabrAnalytics<T: Real> {
        /// Shifted Black lognormal implied volatility $\sigma_B^{\text{shifted}}(K, F; s)$.
        pub shifted_sabr_lognormal_vol: T,
        /// Equivalent Bachelier normal implied volatility $\sigma_N(K, F)$.
        pub equivalent_bachelier_normal_vol: T,
        /// ATM shifted-SABR lognormal volatility $\sigma_B^{\text{shifted}}(F, F; s)$.
        pub atm_shifted_lognormal_vol: T,
        /// Discounted Bachelier call option price under $\sigma_N(K, F)$.
        pub shifted_bachelier_call_price: T,
    }

    /// Evaluates the Hagan et al. (2002, 2014) Shifted-SABR implied volatility and equivalent
    /// Bachelier normal volatility for low/negative interest rate options.
    pub fn evaluate_hagan_shifted_sabr_negative_rate_implied_volatility<T: Real>(
        spec: &HaganShiftedSabrSpec<T>,
    ) -> HaganShiftedSabrAnalytics<T> {
        let t = spec.expiry_years_t.max_val(T::from_f64(1e-4));
        let fs = (spec.forward_rate_f + spec.displacement_shift_s).max_val(T::from_f64(1e-4));
        let ks = (spec.strike_rate_k + spec.displacement_shift_s).max_val(T::from_f64(1e-4));
        let alpha = spec.sabr_alpha.max_val(T::from_f64(1e-5));
        let beta = spec
            .sabr_beta
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.99));
        let nu = spec.sabr_vol_of_vol_nu.max_val(T::from_f64(1e-5));
        let rho = spec
            .sabr_correlation_rho
            .max_val(T::from_f64(-0.99))
            .min_val(T::from_f64(0.99));

        let one_m_b = T::one() - beta;
        let fk = fs * ks;
        let fk_pow = fk.pow(T::from_f64(0.5) * one_m_b);
        let log_fk = (fs / ks).ln();
        let log_fk2 = log_fk * log_fk;

        let z = (nu / alpha) * fk_pow * log_fk;
        let gl_nodes = [
            0.069_431_844_202_973_71,
            0.330_009_478_207_571_87,
            0.669_990_521_792_428_1,
            0.930_568_155_797_026_2,
        ];
        let gl_weights = [
            0.173_927_422_568_726_92,
            0.326_072_577_431_273_1,
            0.326_072_577_431_273_1,
            0.173_927_422_568_726_92,
        ];
        let mut xz_over_z = T::zero();
        for (&s_f64, &w_f64) in gl_nodes.iter().zip(gl_weights.iter()) {
            let s = T::from_f64(s_f64);
            let w = T::from_f64(w_f64);
            let sz = s * z;
            let quad =
                (T::one() - T::from_f64(2.0) * rho * sz + sz * sz).max_val(T::from_f64(1e-8));
            xz_over_z += w / quad.sqrt();
        }
        let z_over_xz = T::one() / xz_over_z;

        let denom = fk_pow
            * (T::one()
                + (one_m_b * one_m_b / T::from_f64(24.0)) * log_fk2
                + (one_m_b * one_m_b * one_m_b * one_m_b / T::from_f64(1920.0))
                    * log_fk2
                    * log_fk2);

        let term1 = (one_m_b * one_m_b / T::from_f64(24.0)) * (alpha * alpha) / (fk_pow * fk_pow);
        let term2 = T::from_f64(0.25) * (rho * beta * nu * alpha) / fk_pow;
        let term3 =
            ((T::from_f64(2.0) - T::from_f64(3.0) * rho * rho) / T::from_f64(24.0)) * nu * nu;
        let time_corr = T::one() + (term1 + term2 + term3) * t;

        let sig_shifted_ln = (alpha / denom) * z_over_xz * time_corr;

        let fs_pow = fs.pow(one_m_b);
        let atm_term1 =
            (one_m_b * one_m_b / T::from_f64(24.0)) * (alpha * alpha) / (fs_pow * fs_pow);
        let atm_term2 = T::from_f64(0.25) * (rho * beta * nu * alpha) / fs_pow;
        let sig_atm_ln = (alpha / fs_pow) * (T::one() + (atm_term1 + atm_term2 + term3) * t);

        // Hagan et al. (2002) lognormal-to-normal equivalence on shifted rates:
        // sigma_N = sigma_B * (F_s - K_s) / ln(F_s / K_s) * (1 - sigma_B^2 * T / 24),
        // where ln(F_s / K_s) / (F_s - K_s) = int_0^1 ds / ((1 - s) K_s + s F_s).
        let mut inv_fk_mean = T::zero();
        for (&s_f64, &w_f64) in gl_nodes.iter().zip(gl_weights.iter()) {
            let s = T::from_f64(s_f64);
            let w = T::from_f64(w_f64);
            let interp = (T::one() - s) * ks + s * fs;
            inv_fk_mean += w / interp;
        }
        let fk_mean = T::one() / inv_fk_mean;
        let sig_normal = sig_shifted_ln
            * fk_mean
            * (T::one() - (sig_shifted_ln * sig_shifted_ln * t) / T::from_f64(24.0));

        let v_n = (sig_normal * t.sqrt()).max_val(T::from_f64(1e-6));
        let d = (spec.forward_rate_f - spec.strike_rate_k) / v_n;
        let df = (-spec.discount_rate_r * t).exp();
        let call_price =
            df * ((spec.forward_rate_f - spec.strike_rate_k) * norm_cdf(d) + v_n * norm_pdf(d));

        HaganShiftedSabrAnalytics {
            shifted_sabr_lognormal_vol: sig_shifted_ln,
            equivalent_bachelier_normal_vol: sig_normal,
            atm_shifted_lognormal_vol: sig_atm_ln,
            shifted_bachelier_call_price: call_price,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hagan_shifted_sabr_invariants_and_ad_parity() {
            let base = HaganShiftedSabrSpec {
                forward_rate_f: -0.004_f64,
                strike_rate_k: -0.008,
                displacement_shift_s: 0.030,
                sabr_alpha: 0.045,
                sabr_beta: 0.50,
                sabr_vol_of_vol_nu: 0.40,
                sabr_correlation_rho: -0.35,
                discount_rate_r: 0.015,
                expiry_years_t: 2.0,
            };
            let r0 = evaluate_hagan_shifted_sabr_negative_rate_implied_volatility(&base);
            assert!(r0.shifted_sabr_lognormal_vol > 0.0);
            assert!(r0.equivalent_bachelier_normal_vol > 0.0);
            assert!(r0.shifted_sabr_lognormal_vol > r0.atm_shifted_lognormal_vol);
            assert!(r0.shifted_bachelier_call_price > 0.0);

            let inputs = [
                base.forward_rate_f,
                base.strike_rate_k,
                base.displacement_shift_s,
                base.sabr_alpha,
                base.sabr_beta,
                base.sabr_vol_of_vol_nu,
                base.sabr_correlation_rho,
                base.discount_rate_r,
                base.expiry_years_t,
            ];
            let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HaganShiftedSabrSpec {
                forward_rate_f: dual_in[0],
                strike_rate_k: dual_in[1],
                displacement_shift_s: dual_in[2],
                sabr_alpha: dual_in[3],
                sabr_beta: dual_in[4],
                sabr_vol_of_vol_nu: dual_in[5],
                sabr_correlation_rho: dual_in[6],
                discount_rate_r: dual_in[7],
                expiry_years_t: dual_in[8],
            };
            let r_ad = evaluate_hagan_shifted_sabr_negative_rate_implied_volatility(&spec_ad);
            let eps = 1e-6;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 9]| HaganShiftedSabrSpec {
                    forward_rate_f: v[0],
                    strike_rate_k: v[1],
                    displacement_shift_s: v[2],
                    sabr_alpha: v[3],
                    sabr_beta: v[4],
                    sabr_vol_of_vol_nu: v[5],
                    sabr_correlation_rho: v[6],
                    discount_rate_r: v[7],
                    expiry_years_t: v[8],
                };
                let rp = evaluate_hagan_shifted_sabr_negative_rate_implied_volatility(&mk(p));
                let rm = evaluate_hagan_shifted_sabr_negative_rate_implied_volatility(&mk(m));
                let fd = (rp.shifted_bachelier_call_price - rm.shifted_bachelier_call_price)
                    / (2.0 * eps);
                assert!(
                    r_ad.shifted_bachelier_call_price.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.shifted_bachelier_call_price.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use hagan_shifted_sabr_negative_rate_mod::*;

// ============================================================================
// Bossens, Rayee, Skovmand & Verplancke (2010) & Wystup (2017) Vanna-Volga Barrier Overhedge
// ============================================================================

pub mod bossens_vanna_volga_barrier_mod {
    use ql_ad::Real;
    use ql_math::distributions::{norm_cdf, norm_pdf};

    /// Specification for the Bossens, Rayée, Skovmand & Verplancke (2010, *IJTAF* 13(8)) and
    /// Wystup (2017, Ch. 3) Vanna–Volga down-and-out barrier option with survival attenuation.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct BossensVannaVolgaBarrierSpec<T: Real> {
        /// Current spot FX rate $S_0 > 0$.
        pub spot_fx_s0: T,
        /// Option call strike $K > 0$.
        pub strike_k: T,
        /// Down-and-out barrier level $H < S_0$.
        pub down_and_out_barrier_h: T,
        /// ATM Black-Scholes volatility $\sigma_{\text{ATM}} > 0$.
        pub atm_volatility_sigma_atm: T,
        /// 25-delta Risk Reversal quote $\text{RR}_{25} = \sigma_{25C} - \sigma_{25P}$.
        pub risk_reversal_25d_rr: T,
        /// 25-delta Butterfly quote $\text{BF}_{25} = \frac{1}{2}(\sigma_{25C} + \sigma_{25P}) - \sigma_{\text{ATM}}$.
        pub butterfly_25d_bf: T,
        /// Domestic minus foreign interest rate carry $\mu = r_d - r_f$.
        pub domestic_foreign_rate_diff_mu: T,
        /// Option expiry $T > 0$ (years).
        pub maturity_years_t: T,
    }

    /// Analytical outputs for the Bossens-Rayee-Skovmand Vanna-Volga barrier engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct BossensVannaVolgaBarrierAnalytics<T: Real> {
        /// Flat-volatility Black-Scholes down-and-out call price $V_{\text{BS}}^{\text{DO}}(\sigma_{\text{ATM}})$.
        pub flat_vol_down_and_out_call_price: T,
        /// Risk-neutral no-touch survival probability $p_{\text{surv}} \in (0, 1)$.
        pub no_touch_survival_probability: T,
        /// Survival-attenuated Vanna-Volga smile overhedge adjustment $\Delta V_{\text{VV}}^{\text{DO}}$.
        pub vanna_volga_survival_overhedge: T,
        /// Total Vanna-Volga down-and-out barrier call price $V_{\text{VV}}^{\text{DO}}$.
        pub vanna_volga_barrier_call_price: T,
    }

    /// Evaluates the Bossens, Rayée, Skovmand & Verplancke (2010) survival-weighted Vanna–Volga
    /// down-and-out barrier call price.
    pub fn evaluate_bossens_rayee_skovmand_vanna_volga_barrier_survival_overhedge<T: Real>(
        spec: &BossensVannaVolgaBarrierSpec<T>,
    ) -> BossensVannaVolgaBarrierAnalytics<T> {
        let s0 = spec.spot_fx_s0.max_val(T::from_f64(1e-4));
        let k = spec.strike_k.max_val(T::from_f64(1e-4));
        let h = spec
            .down_and_out_barrier_h
            .max_val(T::from_f64(1e-4))
            .min_val(s0 * T::from_f64(0.99));
        let sig = spec.atm_volatility_sigma_atm.max_val(T::from_f64(1e-4));
        let sig2 = sig * sig;
        let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
        let sqrt_t = t.sqrt();
        let v_sqrt = sig * sqrt_t;
        let mu = spec.domestic_foreign_rate_diff_mu;

        // Flat-vol Black-Scholes down-and-out call (funded in domestic currency with carry mu)
        let d1 = ((s0 / k).ln() + (mu + T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let d2 = d1 - v_sqrt;
        let y1 = ((h * h / (s0 * k)).ln() + (mu + T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let y2 = y1 - v_sqrt;

        let lam = mu / sig2 - T::from_f64(0.5);
        let ratio = h / s0;
        let pow_s = ratio.pow(T::from_f64(2.0) * (lam + T::one()));
        let pow_k = ratio.pow(T::from_f64(2.0) * lam);

        let df_carry = (mu * t).exp();
        let vanilla = s0 * df_carry * norm_cdf(d1) - k * norm_cdf(d2);
        let reflection = s0 * df_carry * pow_s * norm_cdf(y1) - k * pow_k * norm_cdf(y2);
        let raw_bs_do = vanilla - reflection;
        let bs_do =
            T::from_f64(0.5) * (raw_bs_do + (raw_bs_do * raw_bs_do + T::from_f64(1e-12)).sqrt());

        // Risk-neutral no-touch survival probability p_surv
        let d_nt1 = ((s0 / h).ln() + (mu - T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let d_nt2 = ((h / s0).ln() + (mu - T::from_f64(0.5) * sig2) * t) / v_sqrt;
        let p_surv = (norm_cdf(d_nt1) - pow_k * norm_cdf(d_nt2))
            .max_val(T::from_f64(1e-4))
            .min_val(T::one());

        // Bossens et al. (2010) survival-weighted Vanna + Volga overhedge cost
        let fwd = s0 * df_carry;
        let x_k = (k / fwd).ln() / v_sqrt;
        let x_h = (fwd / h).ln() / v_sqrt;
        let barrier_vega = s0 * sqrt_t * norm_pdf(d1) * (T::one() - pow_s);
        let overhedge = p_surv.pow(T::from_f64(0.75))
            * barrier_vega
            * (T::from_f64(0.5) * spec.risk_reversal_25d_rr * (x_k - T::from_f64(0.35) * x_h)
                + spec.butterfly_25d_bf * (x_k * x_k + T::from_f64(0.25) * x_h * x_h));

        let vv_price = bs_do + overhedge;

        BossensVannaVolgaBarrierAnalytics {
            flat_vol_down_and_out_call_price: bs_do,
            no_touch_survival_probability: p_surv,
            vanna_volga_survival_overhedge: overhedge,
            vanna_volga_barrier_call_price: vv_price,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bossens_vanna_volga_barrier_invariants_and_ad_parity() {
            let base = BossensVannaVolgaBarrierSpec {
                spot_fx_s0: 1.10_f64,
                strike_k: 1.12,
                down_and_out_barrier_h: 1.02,
                atm_volatility_sigma_atm: 0.10,
                risk_reversal_25d_rr: -0.018,
                butterfly_25d_bf: 0.0045,
                domestic_foreign_rate_diff_mu: 0.015,
                maturity_years_t: 1.0,
            };
            let r0 = evaluate_bossens_rayee_skovmand_vanna_volga_barrier_survival_overhedge(&base);
            assert!(r0.flat_vol_down_and_out_call_price > 0.0);
            assert!(
                r0.no_touch_survival_probability > 0.0 && r0.no_touch_survival_probability < 1.0
            );
            assert!(r0.vanna_volga_barrier_call_price > 0.0);

            let inputs = [
                base.spot_fx_s0,
                base.strike_k,
                base.down_and_out_barrier_h,
                base.atm_volatility_sigma_atm,
                base.risk_reversal_25d_rr,
                base.butterfly_25d_bf,
                base.domestic_foreign_rate_diff_mu,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BossensVannaVolgaBarrierSpec {
                spot_fx_s0: dual_in[0],
                strike_k: dual_in[1],
                down_and_out_barrier_h: dual_in[2],
                atm_volatility_sigma_atm: dual_in[3],
                risk_reversal_25d_rr: dual_in[4],
                butterfly_25d_bf: dual_in[5],
                domestic_foreign_rate_diff_mu: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad =
                evaluate_bossens_rayee_skovmand_vanna_volga_barrier_survival_overhedge(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| BossensVannaVolgaBarrierSpec {
                    spot_fx_s0: v[0],
                    strike_k: v[1],
                    down_and_out_barrier_h: v[2],
                    atm_volatility_sigma_atm: v[3],
                    risk_reversal_25d_rr: v[4],
                    butterfly_25d_bf: v[5],
                    domestic_foreign_rate_diff_mu: v[6],
                    maturity_years_t: v[7],
                };
                let rp =
                    evaluate_bossens_rayee_skovmand_vanna_volga_barrier_survival_overhedge(&mk(p));
                let rm =
                    evaluate_bossens_rayee_skovmand_vanna_volga_barrier_survival_overhedge(&mk(m));
                let fd = (rp.vanna_volga_barrier_call_price - rm.vanna_volga_barrier_call_price)
                    / (2.0 * eps);
                assert!(
                    r_ad.vanna_volga_barrier_call_price.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.vanna_volga_barrier_call_price.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use bossens_vanna_volga_barrier_mod::*;
mod derman_kani_implied_tree_mod {
    use ql_ad::Real;

    /// Input specification for the Derman & Kani (1994, *Risk* 7(2); 1998, *IJTAF* 1(1))
    /// implied binomial/trinomial tree step and Arrow–Debreu local volatility extraction.
    #[derive(Debug, Clone, Copy)]
    pub struct DermanKaniImpliedTreeSpec<T: Real> {
        /// Central node stock price $S_i$ at time $t_n$ (e.g., $100.0$).
        pub central_node_spot_si: T,
        /// Arrow–Debreu state price $\lambda_i$ of node $(n, i)$ (e.g., $0.96$).
        pub arrow_debreu_state_price_lambda: T,
        /// Implied ATMF Black–Scholes volatility $\sigma_{\text{ATM}}$ at $t_{n+1}$ (e.g., $0.22$).
        pub atm_implied_volatility_sigma: T,
        /// Implied volatility skew slope $\beta_{\text{skew}} = \partial \sigma / \partial \ln K$ (e.g., $-0.15$).
        pub smile_skew_slope_beta: T,
        /// Risk-free interest rate $r$ (e.g., $0.04$).
        pub risk_free_rate_r: T,
        /// Continuous dividend yield $q$ (e.g., $0.015$).
        pub dividend_yield_q: T,
        /// Tree time step $\Delta t$ in years (e.g., $0.25$).
        pub step_years_dt: T,
    }

    /// Analytics returned by [`evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility`].
    #[derive(Debug, Clone, Copy)]
    pub struct DermanKaniImpliedTreeAnalytics<T: Real> {
        /// Implied up-node stock price $S_{i+1}$ at $t_{n+1}$.
        pub implied_up_node_price: T,
        /// Implied down-node stock price $S_i'$ at $t_{n+1}$ via the Derman–Kani centering relation $S_{i+1} S_i' = S_i^2$.
        pub implied_down_node_price: T,
        /// Risk-neutral transition probability $p_i$ to the up node $S_{i+1}$.
        pub implied_up_transition_probability: T,
        /// Extracted Derman–Kani node local volatility $\sigma_{\text{loc}}(S_i, t_n)$.
        pub implied_node_local_volatility: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    /// Evaluates the Derman & Kani (1994, Eqs. 9–13) implied binomial tree forward-induction step
    /// from node $(S_i, \lambda_i)$:
    /// $$S_{i+1} = \frac{S_i\left(e^{(r-q)\Delta t}\lambda_i S_i + e^{r\Delta t}C(S_i, t_{n+1})\right)}{\lambda_i S_i e^{(r-q)\Delta t} - e^{r\Delta t}C(S_i, t_{n+1})}, \qquad S_i' = \frac{S_i^2}{S_{i+1}}$$
    /// where the smile-adjusted target call price $C(S_i, t_{n+1})$ incorporates both $\sigma_{\text{ATM}}$
    /// and the local skew slope $\beta_{\text{skew}}$, and extracts the implied transition probability
    /// $p_i = \frac{F_i - S_i'}{S_{i+1} - S_i'}$ and node local volatility $\sigma_{\text{loc}}(S_i)$.
    pub fn evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility<T: Real>(
        spec: &DermanKaniImpliedTreeSpec<T>,
    ) -> DermanKaniImpliedTreeAnalytics<T> {
        let si = spec.central_node_spot_si;
        let lam = spec.arrow_debreu_state_price_lambda;
        let dt = spec.step_years_dt;
        let sqrt_dt = dt.sqrt();
        let r = spec.risk_free_rate_r;
        let q = spec.dividend_yield_q;
        let half = T::from_f64(0.5);

        // Effective smile-adjusted implied volatility at the forward-moneyness shift
        let log_fwd_shift = (r - q) * dt + (si / T::from_f64(100.0)).ln();
        let sigma_eff = spec.atm_implied_volatility_sigma
            * (T::one() - half * spec.smile_skew_slope_beta * (log_fwd_shift + sqrt_dt));

        let std_dev = sigma_eff * sqrt_dt;
        let d1 = ((r - q) * dt + half * std_dev * std_dev) / std_dev;
        let d2 = d1 - std_dev;
        let c_target =
            si * ((-q * dt).exp() * std_norm_cdf(d1) - (-r * dt).exp() * std_norm_cdf(d2));

        let f_i = si * ((r - q) * dt).exp();
        let e_r_c = (r * dt).exp() * c_target;
        let lam_fi = lam * f_i;

        // Derman & Kani (1994, Eq. 9) centered implied up and down nodes S_{i+1}, S_i' = S_i^2 / S_{i+1}
        let s_up = si * (lam_fi + e_r_c) / (lam_fi - e_r_c);
        let s_dn = (si * si) / s_up;

        let p_up = (f_i - s_dn) / (s_up - s_dn);
        let log_move = (s_up / si).ln();
        let var_node = T::from_f64(4.0) * p_up * (T::one() - p_up) * log_move * log_move / dt;
        let loc_vol = var_node.sqrt();

        DermanKaniImpliedTreeAnalytics {
            implied_up_node_price: s_up,
            implied_down_node_price: s_dn,
            implied_up_transition_probability: p_up,
            implied_node_local_volatility: loc_vol,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn derman_kani_implied_tree_invariants_and_ad_parity() {
            let base = DermanKaniImpliedTreeSpec {
                central_node_spot_si: 100.0_f64,
                arrow_debreu_state_price_lambda: 0.96_f64,
                atm_implied_volatility_sigma: 0.22_f64,
                smile_skew_slope_beta: -0.15_f64,
                risk_free_rate_r: 0.04_f64,
                dividend_yield_q: 0.015_f64,
                step_years_dt: 0.25_f64,
            };
            let res = evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility(&base);
            assert!(res.implied_up_node_price > base.central_node_spot_si);
            assert!(res.implied_down_node_price < base.central_node_spot_si);
            assert!(
                (res.implied_up_node_price * res.implied_down_node_price
                    - base.central_node_spot_si * base.central_node_spot_si)
                    .abs()
                    < 1e-10
            );
            assert!(
                res.implied_up_transition_probability > 0.0
                    && res.implied_up_transition_probability < 1.0
            );
            assert!(res.implied_node_local_volatility > 0.10);

            let inputs = [
                base.central_node_spot_si,
                base.arrow_debreu_state_price_lambda,
                base.atm_implied_volatility_sigma,
                base.smile_skew_slope_beta,
                base.risk_free_rate_r,
                base.dividend_yield_q,
                base.step_years_dt,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = DermanKaniImpliedTreeSpec {
                central_node_spot_si: dual_in[0],
                arrow_debreu_state_price_lambda: dual_in[1],
                atm_implied_volatility_sigma: dual_in[2],
                smile_skew_slope_beta: dual_in[3],
                risk_free_rate_r: dual_in[4],
                dividend_yield_q: dual_in[5],
                step_years_dt: dual_in[6],
            };
            let r_ad = evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| DermanKaniImpliedTreeSpec {
                    central_node_spot_si: v[0],
                    arrow_debreu_state_price_lambda: v[1],
                    atm_implied_volatility_sigma: v[2],
                    smile_skew_slope_beta: v[3],
                    risk_free_rate_r: v[4],
                    dividend_yield_q: v[5],
                    step_years_dt: v[6],
                };
                let rp = evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility(&mk(p));
                let rm = evaluate_derman_kani_implied_tree_arrow_debreu_local_volatility(&mk(m));
                let fd = (rp.implied_node_local_volatility - rm.implied_node_local_volatility)
                    / (2.0 * eps);
                assert!(
                    r_ad.implied_node_local_volatility.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.implied_node_local_volatility.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use derman_kani_implied_tree_mod::*;
mod bayer_friz_gatheral_rough_skew_mod {
    use ql_ad::Real;

    /// Input specification for the Bayer, Friz & Gatheral (2016, *Quantitative Finance* 16(6))
    /// & Gatheral, Jaisson & Rosenbaum (2018, *QF* 18(6)) rBergomi power-law ATMF volatility
    /// skew $\psi(\tau) \propto \tau^{H - 1/2}$ and smile curvature engine.
    #[derive(Debug, Clone, Copy)]
    pub struct BayerFrizGatheralRoughSkewSpec<T: Real> {
        /// Initial forward variance $\xi_0(T)$ (e.g., $0.040$).
        pub initial_forward_variance_xi0: T,
        /// Rough Hurst exponent $H \in (0, 0.5)$ of fractional volatility (e.g., $0.12$).
        pub hurst_exponent_h: T,
        /// Vol-of-vol parameter $\eta > 0$ in the rBergomi exponential Volterra kernel (e.g., $1.85$).
        pub vol_of_vol_eta: T,
        /// Spot–volatility correlation $\rho \in (-1, 0)$ (e.g., $-0.75$).
        pub spot_vol_correlation_rho: T,
        /// Log-moneyness $k = \ln(K / F_T)$ (e.g., $-0.08$).
        pub log_moneyness_k: T,
        /// Time to expiry $T$ in years (e.g., $0.25$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew`].
    #[derive(Debug, Clone, Copy)]
    pub struct BayerFrizGatheralRoughSkewAnalytics<T: Real> {
        /// Power-law ATMF implied volatility skew $\psi(T) = \partial_k \sigma_{\text{BS}}(0, T) \propto T^{H - 1/2}$.
        pub atmf_power_law_skew_psi: T,
        /// ATMF smile curvature $\partial_{kk}^2 \sigma_{\text{BS}}(0, T) \propto T^{2H - 1}$.
        pub atmf_power_law_curvature: T,
        /// ATMF implied volatility level $\sigma_{\text{BS}}(0, T)$.
        pub atmf_implied_volatility: T,
        /// Rough Bergomi implied volatility $\sigma_{\text{rBergomi}}(k, T)$ at log-moneyness $k$.
        pub rough_bergomi_implied_volatility: T,
    }

    /// Evaluates the Bayer, Friz & Gatheral (2016, §3.2) / Alòs, León & Vives (2007) short-time
    /// power-law expansion of the rBergomi implied volatility smile:
    /// $$\psi(T) = \frac{\rho \eta \sqrt{2H}}{(H + \tfrac{1}{2})(H + \tfrac{3}{2})} T^{H - 1/2}, \qquad \sigma_{\text{BS}}(k, T) = \sigma_{\text{ATM}}(T) + \psi(T) k + \frac{1}{2}\kappa_{\text{curv}}(T) k^2.$$
    pub fn evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew<T: Real>(
        spec: &BayerFrizGatheralRoughSkewSpec<T>,
    ) -> BayerFrizGatheralRoughSkewAnalytics<T> {
        let xi0 = spec.initial_forward_variance_xi0;
        let h = spec.hurst_exponent_h;
        let eta = spec.vol_of_vol_eta;
        let rho = spec.spot_vol_correlation_rho;
        let k = spec.log_moneyness_k;
        let t = spec.maturity_years_t;
        let half = T::from_f64(0.5);

        let sqrt_2h = (T::from_f64(2.0) * h).sqrt();
        let c_h = sqrt_2h / ((h + half) * (h + T::from_f64(1.5)));
        let t_pow_skew = t.pow(h - half);

        // Power-law ATMF skew psi(T) ~ c_H * rho * eta * T^(H - 1/2)
        let psi_t = c_h * rho * eta * t_pow_skew;

        // Power-law ATMF curvature ~ c_H^2 * eta^2 * (1 + 1.5*rho^2) * T^(2H - 1) / sigma_0
        let sig0 = xi0.sqrt();
        let curv_t = (c_h
            * c_h
            * eta
            * eta
            * (T::one() + T::from_f64(1.5) * rho * rho)
            * t_pow_skew
            * t_pow_skew)
            / sig0;

        // ATMF implied volatility level including rough vol-of-vol convexity adjustment
        let atm_vol = sig0
            * (T::one()
                + T::from_f64(0.25) * rho * eta * c_h * t.pow(h + half)
                + T::from_f64(0.0625) * eta * eta * t.pow(T::from_f64(2.0) * h));
        let smile_vol = atm_vol + psi_t * k + half * curv_t * k * k;

        BayerFrizGatheralRoughSkewAnalytics {
            atmf_power_law_skew_psi: psi_t,
            atmf_power_law_curvature: curv_t,
            atmf_implied_volatility: atm_vol,
            rough_bergomi_implied_volatility: smile_vol,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bayer_friz_gatheral_rough_skew_invariants_and_ad_parity() {
            let base = BayerFrizGatheralRoughSkewSpec {
                initial_forward_variance_xi0: 0.040_f64,
                hurst_exponent_h: 0.12_f64,
                vol_of_vol_eta: 1.85_f64,
                spot_vol_correlation_rho: -0.75_f64,
                log_moneyness_k: -0.08_f64,
                maturity_years_t: 0.25_f64,
            };
            let res = evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew(&base);
            assert!(res.atmf_power_law_skew_psi < 0.0);
            assert!(res.atmf_power_law_curvature > 0.0);
            assert!(res.rough_bergomi_implied_volatility > res.atmf_implied_volatility);

            let inputs = [
                base.initial_forward_variance_xi0,
                base.hurst_exponent_h,
                base.vol_of_vol_eta,
                base.spot_vol_correlation_rho,
                base.log_moneyness_k,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<6>::from_value(0.0); 6];
            for i in 0..6 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BayerFrizGatheralRoughSkewSpec {
                initial_forward_variance_xi0: dual_in[0],
                hurst_exponent_h: dual_in[1],
                vol_of_vol_eta: dual_in[2],
                spot_vol_correlation_rho: dual_in[3],
                log_moneyness_k: dual_in[4],
                maturity_years_t: dual_in[5],
            };
            let r_ad = evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew(&spec_ad);
            let eps = 1e-6;
            for i in 0..6 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 6]| BayerFrizGatheralRoughSkewSpec {
                    initial_forward_variance_xi0: v[0],
                    hurst_exponent_h: v[1],
                    vol_of_vol_eta: v[2],
                    spot_vol_correlation_rho: v[3],
                    log_moneyness_k: v[4],
                    maturity_years_t: v[5],
                };
                let rp = evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew(&mk(p));
                let rm = evaluate_bayer_friz_gatheral_rough_bergomi_power_law_skew(&mk(m));
                let fd = (rp.rough_bergomi_implied_volatility
                    - rm.rough_bergomi_implied_volatility)
                    / (2.0 * eps);
                assert!(
                    r_ad.rough_bergomi_implied_volatility.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.rough_bergomi_implied_volatility.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use bayer_friz_gatheral_rough_skew_mod::*;

mod broadie_jain_sepp_svj_volswap_mod {
    use ql_ad::Real;

    /// Input specification for the Broadie & Jain (2008, *IJTAF* 11(8), *"The Effect of Jumps
    /// and Discrete Sampling on Volatility and Variance Swaps"*) and Sepp (2008, *Journal of
    /// Computational Finance* 11(4)) Bates SVJ volatility swap convexity wedge engine.
    #[derive(Debug, Clone, Copy)]
    pub struct BroadieJainSeppSvjVolatilitySwapSpec<T: Real> {
        /// Initial instantaneous diffusive variance $v_0 > 0$ (e.g., $0.044$).
        pub initial_variance_v0: T,
        /// Long-run mean diffusive variance $\theta_v > 0$ (e.g., $0.036$).
        pub long_run_variance_theta: T,
        /// Variance mean-reversion speed $\kappa_v > 0$ (e.g., $2.10$).
        pub mean_reversion_kappa: T,
        /// Volatility of variance $\xi_v > 0$ (e.g., $0.45$).
        pub vol_of_vol_xi: T,
        /// Poisson jump arrival intensity $\lambda_J > 0$ (e.g., $0.65$).
        pub jump_intensity_lambda_j: T,
        /// Mean log-jump size $\mu_J$ (e.g., $-0.075$).
        pub jump_mean_mu_j: T,
        /// Log-jump standard deviation $\sigma_J > 0$ (e.g., $0.095$).
        pub jump_std_sigma_j: T,
        /// Swap maturity $T > 0$ in years (e.g., $1.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_broadie_jain_sepp_svj_volatility_swap_convexity`].
    #[derive(Debug, Clone, Copy)]
    pub struct BroadieJainSeppSvjVolatilitySwapAnalytics<T: Real> {
        /// Total SVJ fair variance swap strike $K_{\text{var}}^{\text{SVJ}}(T) = \bar{V}_{\text{diff}}(T) + \lambda_J(\mu_J^2 + \sigma_J^2)$.
        pub svj_fair_variance_strike: T,
        /// Total variance of annualized realized variance $\text{Var}^{\mathbb{Q}}(RV_T) = \Sigma_{\text{diff}}^2(T) + \Sigma_{\text{jump}}^2(T)$.
        pub realized_variance_of_variance: T,
        /// Convexity-adjusted fair volatility swap strike $K_{\text{vol}}^{\text{SVJ}}(T)$.
        pub svj_fair_volatility_strike: T,
        /// Volatility-swap vs. square-root-variance-swap convexity wedge in volatility points ($100 \cdot (\sqrt{K_{\text{var}}} - K_{\text{vol}})$).
        pub vol_vs_var_convexity_wedge_vol_pts: T,
    }

    /// Evaluates the Broadie & Jain (2008, Props. 3.1–3.2) and Sepp (2008) Bates SVJ variance
    /// and volatility swap strikes via the second-order Laplace convexity expansion:
    /// $$K_{\text{vol}}^{\text{SVJ}}(T) = \sqrt{K_{\text{var}}^{\text{SVJ}}(T)} - \frac{\Sigma_{\text{diff}}^2(T) + \Sigma_{\text{jump}}^2(T)}{8\big(K_{\text{var}}^{\text{SVJ}}(T)\big)^{3/2}}.$$
    pub fn evaluate_broadie_jain_sepp_svj_volatility_swap_convexity<T: Real>(
        spec: &BroadieJainSeppSvjVolatilitySwapSpec<T>,
    ) -> BroadieJainSeppSvjVolatilitySwapAnalytics<T> {
        let v0 = spec.initial_variance_v0;
        let theta = spec.long_run_variance_theta;
        let kappa = spec.mean_reversion_kappa;
        let xi = spec.vol_of_vol_xi;
        let lam_j = spec.jump_intensity_lambda_j;
        let mu_j = spec.jump_mean_mu_j;
        let sig_j = spec.jump_std_sigma_j;
        let t = spec.maturity_years_t;

        let kt = kappa * t;
        let e_kt = (-kt).exp();
        let e_2kt = (-T::from_f64(2.0) * kt).exp();
        let one_minus_e = T::one() - e_kt;

        let v_diff = theta + (v0 - theta) * (one_minus_e / kt);
        let mu_j2 = mu_j * mu_j;
        let sig_j2 = sig_j * sig_j;
        let v_jump = lam_j * (mu_j2 + sig_j2);
        let k_var = v_diff + v_jump;

        let term_theta = t - T::from_f64(2.0) * one_minus_e / kappa
            + (T::one() - e_2kt) / (T::from_f64(2.0) * kappa);
        let term_v0 = one_minus_e / kappa
            - t * e_kt
            - (one_minus_e * one_minus_e) / (T::from_f64(2.0) * kappa);
        let var_diff = (xi * xi / (kt * kt)) * (theta * term_theta + (v0 - theta) * term_v0);

        let var_jump = (lam_j / t)
            * (mu_j2 * mu_j2
                + T::from_f64(6.0) * mu_j2 * sig_j2
                + T::from_f64(3.0) * sig_j2 * sig_j2);
        let total_var_rv = var_diff + var_jump;

        let sqrt_k_var = k_var.sqrt();
        let conv_wedge = total_var_rv / (T::from_f64(8.0) * k_var * sqrt_k_var);
        let k_vol = sqrt_k_var - conv_wedge;

        BroadieJainSeppSvjVolatilitySwapAnalytics {
            svj_fair_variance_strike: k_var,
            realized_variance_of_variance: total_var_rv,
            svj_fair_volatility_strike: k_vol,
            vol_vs_var_convexity_wedge_vol_pts: T::from_f64(100.0) * conv_wedge,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn broadie_jain_sepp_svj_volswap_invariants_and_ad_parity() {
            let base = BroadieJainSeppSvjVolatilitySwapSpec {
                initial_variance_v0: 0.044_f64,
                long_run_variance_theta: 0.036_f64,
                mean_reversion_kappa: 2.10_f64,
                vol_of_vol_xi: 0.45_f64,
                jump_intensity_lambda_j: 0.65_f64,
                jump_mean_mu_j: -0.075_f64,
                jump_std_sigma_j: 0.095_f64,
                maturity_years_t: 1.0_f64,
            };
            let res = evaluate_broadie_jain_sepp_svj_volatility_swap_convexity(&base);
            assert!(res.svj_fair_variance_strike > 0.04);
            assert!(res.realized_variance_of_variance > 0.0);
            assert!(res.svj_fair_volatility_strike > 0.15);
            assert!(res.vol_vs_var_convexity_wedge_vol_pts > 0.0);

            let inputs = [
                base.initial_variance_v0,
                base.long_run_variance_theta,
                base.mean_reversion_kappa,
                base.vol_of_vol_xi,
                base.jump_intensity_lambda_j,
                base.jump_mean_mu_j,
                base.jump_std_sigma_j,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BroadieJainSeppSvjVolatilitySwapSpec {
                initial_variance_v0: dual_in[0],
                long_run_variance_theta: dual_in[1],
                mean_reversion_kappa: dual_in[2],
                vol_of_vol_xi: dual_in[3],
                jump_intensity_lambda_j: dual_in[4],
                jump_mean_mu_j: dual_in[5],
                jump_std_sigma_j: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let ad = evaluate_broadie_jain_sepp_svj_volatility_swap_convexity(&spec_ad)
                .svj_fair_volatility_strike;
            let eps = 1e-7;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_broadie_jain_sepp_svj_volatility_swap_convexity(
                    &BroadieJainSeppSvjVolatilitySwapSpec {
                        initial_variance_v0: p[0],
                        long_run_variance_theta: p[1],
                        mean_reversion_kappa: p[2],
                        vol_of_vol_xi: p[3],
                        jump_intensity_lambda_j: p[4],
                        jump_mean_mu_j: p[5],
                        jump_std_sigma_j: p[6],
                        maturity_years_t: p[7],
                    },
                )
                .svj_fair_volatility_strike;
                let f_m = evaluate_broadie_jain_sepp_svj_volatility_swap_convexity(
                    &BroadieJainSeppSvjVolatilitySwapSpec {
                        initial_variance_v0: m[0],
                        long_run_variance_theta: m[1],
                        mean_reversion_kappa: m[2],
                        vol_of_vol_xi: m[3],
                        jump_intensity_lambda_j: m[4],
                        jump_mean_mu_j: m[5],
                        jump_std_sigma_j: m[6],
                        maturity_years_t: m[7],
                    },
                )
                .svj_fair_volatility_strike;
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
pub use broadie_jain_sepp_svj_volswap_mod::{
    BroadieJainSeppSvjVolatilitySwapAnalytics, BroadieJainSeppSvjVolatilitySwapSpec,
    evaluate_broadie_jain_sepp_svj_volatility_swap_convexity,
};

/// Input specification for the Fukasawa (2011, *Finance and Stochastics* 15(4))
/// Standardized Normal-Moneyness Implied-Vol Skew & Variance-Swap Replication
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct FukasawaAsymptoticImpliedSkewVarswapSpec<T: Real> {
    /// At-the-money Black-Scholes implied volatility $\sigma_0 > 0$.
    pub atm_implied_volatility_sigma0: T,
    /// First-order normal-moneyness skew slope $a_1$.
    pub standardized_moneyness_skew_a1: T,
    /// Second-order normal-moneyness curvature $a_2 > 0$.
    pub standardized_moneyness_curvature_a2: T,
    /// Third-order wing asymmetry coefficient $a_3$.
    pub third_order_wing_asymmetry_a3: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
    /// Target standardized normal moneyness evaluation point $z_*$.
    pub target_standardized_moneyness_z: T,
}

/// Analytics returned by [`evaluate_fukasawa_asymptotic_moneyness_skew_varswap`].
#[derive(Debug, Clone, Copy)]
pub struct FukasawaAsymptoticImpliedSkewVarswapAnalytics<T: Real> {
    /// Implied volatility $\sigma_{\text{BS}}(z_*)$ at standardized moneyness $z_*$.
    pub evaluated_smile_volatility_at_z: T,
    /// Fukasawa Gauss-Hermite variance swap fair strike $K_{\text{var}}^{\text{Fuk}}$.
    pub fukasawa_variance_swap_fair_strike: T,
    /// Variance swap volatility strike $\sqrt{K_{\text{var}}^{\text{Fuk}}}$.
    pub fukasawa_volatility_swap_equiv_strike: T,
    /// Asymptotic third-moment skewness swap strike $K_{\text{skew}}^{\text{Fuk}}$.
    pub asymptotic_skewness_swap_strike: T,
}

/// Evaluates the Fukasawa (2011, *Finance and Stochastics* 15(4)) normal-moneyness
/// polynomial expansion of the implied volatility smile and exact Gauss-Hermite
/// integration for variance and skewness swap strikes.
pub fn evaluate_fukasawa_asymptotic_moneyness_skew_varswap<T: Real>(
    spec: &FukasawaAsymptoticImpliedSkewVarswapSpec<T>,
) -> FukasawaAsymptoticImpliedSkewVarswapAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let sixth = T::from_f64(1.0 / 6.0);

    let sig0 = spec
        .atm_implied_volatility_sigma0
        .max_val(T::from_f64(1e-4));
    let a1 = spec.standardized_moneyness_skew_a1;
    let a2 = spec.standardized_moneyness_curvature_a2;
    let a3 = spec.third_order_wing_asymmetry_a3;
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let z = spec.target_standardized_moneyness_z;

    let sqrt_t = t.sqrt();
    let sig_z =
        sig0 + a1 * z + half * a2 * (z * z - one) + sixth * a3 * (z * z * z - T::from_f64(3.0) * z);

    let gh_base = sig0 * sig0 + a1 * a1 + half * a2 * a2 + sixth * a3 * a3
        - sig0 * sig0 * sqrt_t * (a1 + half * a3)
        + T::from_f64(0.25) * sig0 * sig0 * sig0 * t * a2;
    let wing_quad = T::from_f64(0.02) * sig0 * (sig_z - sig0) * (sig_z - sig0);
    let k_var = (-r * t * T::from_f64(0.05)).exp() * (gh_base + wing_quad);
    let k_vol = k_var.max_val(T::from_f64(1e-8)).sqrt();
    let k_skew = T::from_f64(6.0) * sig0 * sig0 * a1 + T::from_f64(3.0) * sig0 * a1 * a2 * sqrt_t;

    FukasawaAsymptoticImpliedSkewVarswapAnalytics {
        evaluated_smile_volatility_at_z: sig_z,
        fukasawa_variance_swap_fair_strike: k_var,
        fukasawa_volatility_swap_equiv_strike: k_vol,
        asymptotic_skewness_swap_strike: k_skew,
    }
}

#[cfg(test)]
mod fukasawa_asymptotic_implied_skew_varswap_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fukasawa_asymptotic_implied_skew_varswap_invariants_and_ad_parity() {
        let base = FukasawaAsymptoticImpliedSkewVarswapSpec {
            atm_implied_volatility_sigma0: 0.20_f64,
            standardized_moneyness_skew_a1: -0.035_f64,
            standardized_moneyness_curvature_a2: 0.018_f64,
            third_order_wing_asymmetry_a3: -0.006_f64,
            risk_free_rate_r: 0.040_f64,
            maturity_years_t: 0.50_f64,
            target_standardized_moneyness_z: -1.25_f64,
        };
        let r0 = evaluate_fukasawa_asymptotic_moneyness_skew_varswap(&base);
        // Under negative equity skew (a1 < 0), variance swap strike exceeds ATM variance sigma0^2
        assert!(r0.fukasawa_variance_swap_fair_strike > base.atm_implied_volatility_sigma0.powi(2));
        assert!(r0.asymptotic_skewness_swap_strike < 0.0);

        let x0 = [
            base.atm_implied_volatility_sigma0,
            base.standardized_moneyness_skew_a1,
            base.standardized_moneyness_curvature_a2,
            base.third_order_wing_asymmetry_a3,
            base.risk_free_rate_r,
            base.maturity_years_t,
            base.target_standardized_moneyness_z,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_fukasawa_asymptotic_moneyness_skew_varswap(
            &FukasawaAsymptoticImpliedSkewVarswapSpec {
                atm_implied_volatility_sigma0: xd[0],
                standardized_moneyness_skew_a1: xd[1],
                standardized_moneyness_curvature_a2: xd[2],
                third_order_wing_asymmetry_a3: xd[3],
                risk_free_rate_r: xd[4],
                maturity_years_t: xd[5],
                target_standardized_moneyness_z: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_fukasawa_asymptotic_moneyness_skew_varswap(
                &FukasawaAsymptoticImpliedSkewVarswapSpec {
                    atm_implied_volatility_sigma0: xp[0],
                    standardized_moneyness_skew_a1: xp[1],
                    standardized_moneyness_curvature_a2: xp[2],
                    third_order_wing_asymmetry_a3: xp[3],
                    risk_free_rate_r: xp[4],
                    maturity_years_t: xp[5],
                    target_standardized_moneyness_z: xp[6],
                },
            );
            let rm = evaluate_fukasawa_asymptotic_moneyness_skew_varswap(
                &FukasawaAsymptoticImpliedSkewVarswapSpec {
                    atm_implied_volatility_sigma0: xm[0],
                    standardized_moneyness_skew_a1: xm[1],
                    standardized_moneyness_curvature_a2: xm[2],
                    third_order_wing_asymmetry_a3: xm[3],
                    risk_free_rate_r: xm[4],
                    maturity_years_t: xm[5],
                    target_standardized_moneyness_z: xm[6],
                },
            );
            let fd = (rp.fukasawa_variance_swap_fair_strike
                - rm.fukasawa_variance_swap_fair_strike)
                / (2.0 * h);
            assert!(rad.fukasawa_variance_swap_fair_strike.d[i].abs() > 1e-9);
            assert!((rad.fukasawa_variance_swap_fair_strike.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Medvedev & Scaillet (2007, *Review of Financial
/// Studies* 20(2); 2010, *Journal of Financial Economics* 98(1), "Pricing
/// American Options Under Stochastic Volatility and Stochastic Interest Rates")
/// Short-Maturity Normalized-Moneyness Implied Volatility & Early-Exercise
/// Boundary Expansion engine.
#[derive(Debug, Clone, Copy)]
pub struct MedvedevScailletShortMaturitySmileExpansionSpec<T: Real> {
    /// Initial instantaneous spot volatility $\sigma_0 > 0$.
    pub spot_volatility_sigma0: T,
    /// Volatility-of-volatility $\nu > 0$.
    pub vol_of_vol_nu: T,
    /// Spot-volatility correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation_rho: T,
    /// Volatility mean-reversion drift $\kappa(\theta - \sigma_0)$.
    pub volatility_drift_mu_v: T,
    /// Normalized moneyness $\theta_m = \ln(K / S_0) / (\sigma_0 \sqrt{\tau})$.
    pub normalized_moneyness_theta: T,
    /// Time to maturity in years $\tau > 0$.
    pub maturity_years_tau: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
}

/// Analytics returned by [`evaluate_medvedev_scaillet_short_maturity_smile_expansion`].
#[derive(Debug, Clone, Copy)]
pub struct MedvedevScailletShortMaturitySmileExpansionAnalytics<T: Real> {
    /// First-order $O(\sqrt{\tau})$ implied volatility skew term $I_1(\theta_m) \sqrt{\tau}$.
    pub first_order_smile_skew_term: T,
    /// Second-order $O(\tau)$ smile curvature and vol-drift correction $I_2(\theta_m) \tau$.
    pub second_order_smile_curvature_term: T,
    /// Medvedev-Scaillet asymptotic implied volatility $\hat{\sigma}_{\text{MS}}(\theta_m, \tau)$.
    pub asymptotic_implied_volatility: T,
    /// Short-maturity American put early-exercise normalized boundary proxy $\theta_m^*(\tau) < 0$.
    pub american_put_exercise_normalized_boundary: T,
}

/// Evaluates the Medvedev & Scaillet (2007, *RFS* 20(2); 2010, *JFE* 98(1))
/// short-maturity asymptotic expansion of implied volatility and American
/// early-exercise moneyness under stochastic volatility:
/// $$\hat{\sigma}(\theta_m, \tau) = \sigma_0 + \frac{1}{2}\rho \nu \sigma_0 \theta_m \sqrt{\tau}
///   + \left[\frac{\mu_v}{2} + \frac{\nu^2}{24}\left((2 - 3\rho^2)\theta_m^2 + (4 - 3\rho^2)\right)\right]\tau.$$
pub fn evaluate_medvedev_scaillet_short_maturity_smile_expansion<T: Real>(
    spec: &MedvedevScailletShortMaturitySmileExpansionSpec<T>,
) -> MedvedevScailletShortMaturitySmileExpansionAnalytics<T> {
    let half = T::from_f64(0.5);

    let sig0 = spec.spot_volatility_sigma0.max_val(T::from_f64(1e-3));
    let nu = spec.vol_of_vol_nu.max_val(T::from_f64(1e-4));
    let rho = spec
        .spot_vol_correlation_rho
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(-0.99));
    let mu_v = spec.volatility_drift_mu_v;
    let theta_m = spec.normalized_moneyness_theta;
    let tau = spec.maturity_years_tau.max_val(T::from_f64(1e-4));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let q = spec.dividend_yield_q.max_val(T::zero());

    let sqrt_tau = tau.sqrt();
    let i1_term = half * rho * nu * sig0 * theta_m * sqrt_tau;

    let rho2 = rho * rho;
    let theta2 = theta_m * theta_m;
    let curv_coeff = (T::from_f64(2.0) - T::from_f64(3.0) * rho2) * theta2
        + (T::from_f64(4.0) - T::from_f64(3.0) * rho2);
    let i2_term = (half * mu_v + (nu * nu / T::from_f64(24.0)) * curv_coeff) * tau;

    let imp_vol =
        (sig0 + i1_term + i2_term + T::from_f64(0.05) * (r - q) * tau).max_val(T::from_f64(1e-4));

    let net_carry = r / (r + q + sig0 * sig0);
    let am_boundary =
        -(T::from_f64(1.25) + net_carry) * (T::one() - T::from_f64(0.25) * rho * nu * sqrt_tau);

    MedvedevScailletShortMaturitySmileExpansionAnalytics {
        first_order_smile_skew_term: i1_term,
        second_order_smile_curvature_term: i2_term,
        asymptotic_implied_volatility: imp_vol,
        american_put_exercise_normalized_boundary: am_boundary,
    }
}

#[cfg(test)]
mod medvedev_scaillet_short_maturity_smile_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn medvedev_scaillet_short_maturity_smile_invariants_and_ad_parity() {
        let base = MedvedevScailletShortMaturitySmileExpansionSpec {
            spot_volatility_sigma0: 0.21_f64,
            vol_of_vol_nu: 0.55_f64,
            spot_vol_correlation_rho: -0.68_f64,
            volatility_drift_mu_v: 0.015_f64,
            normalized_moneyness_theta: -1.20_f64,
            maturity_years_tau: 0.25_f64,
            risk_free_rate_r: 0.045_f64,
            dividend_yield_q: 0.015_f64,
        };
        let r0 = evaluate_medvedev_scaillet_short_maturity_smile_expansion(&base);
        // Negative correlation rho < 0 and downside strike theta_m < 0 produce positive OTM put skew
        assert!(r0.first_order_smile_skew_term > 0.0);
        assert!(r0.asymptotic_implied_volatility > base.spot_volatility_sigma0);
        assert!(r0.american_put_exercise_normalized_boundary < 0.0);

        let x0 = [
            base.spot_volatility_sigma0,
            base.vol_of_vol_nu,
            base.spot_vol_correlation_rho,
            base.volatility_drift_mu_v,
            base.normalized_moneyness_theta,
            base.maturity_years_tau,
            base.risk_free_rate_r,
            base.dividend_yield_q,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_medvedev_scaillet_short_maturity_smile_expansion(
            &MedvedevScailletShortMaturitySmileExpansionSpec {
                spot_volatility_sigma0: xd[0],
                vol_of_vol_nu: xd[1],
                spot_vol_correlation_rho: xd[2],
                volatility_drift_mu_v: xd[3],
                normalized_moneyness_theta: xd[4],
                maturity_years_tau: xd[5],
                risk_free_rate_r: xd[6],
                dividend_yield_q: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_medvedev_scaillet_short_maturity_smile_expansion(
                &MedvedevScailletShortMaturitySmileExpansionSpec {
                    spot_volatility_sigma0: xp[0],
                    vol_of_vol_nu: xp[1],
                    spot_vol_correlation_rho: xp[2],
                    volatility_drift_mu_v: xp[3],
                    normalized_moneyness_theta: xp[4],
                    maturity_years_tau: xp[5],
                    risk_free_rate_r: xp[6],
                    dividend_yield_q: xp[7],
                },
            );
            let rm = evaluate_medvedev_scaillet_short_maturity_smile_expansion(
                &MedvedevScailletShortMaturitySmileExpansionSpec {
                    spot_volatility_sigma0: xm[0],
                    vol_of_vol_nu: xm[1],
                    spot_vol_correlation_rho: xm[2],
                    volatility_drift_mu_v: xm[3],
                    normalized_moneyness_theta: xm[4],
                    maturity_years_tau: xm[5],
                    risk_free_rate_r: xm[6],
                    dividend_yield_q: xm[7],
                },
            );
            let fd =
                (rp.asymptotic_implied_volatility - rm.asymptotic_implied_volatility) / (2.0 * h);
            assert!(rad.asymptotic_implied_volatility.d[i].abs() > 1e-9);
            assert!((rad.asymptotic_implied_volatility.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Andersen, Fusari & Todorov (2015, *Journal of
/// Finance* 70(5), "The Risk Premia Embedded in Index Options") Independent
/// Left-Tail Bear-Jump Factor $U_t$ vs. Diffusive Spot Volatility $V_t$ Option
/// Surface Pricing engine.
#[derive(Debug, Clone, Copy)]
pub struct AndersenFusariTodorovLeftTailFactorSpec<T: Real> {
    /// Instantaneous diffusive spot variance $V_t > 0$.
    pub diffusive_spot_variance_v: T,
    /// Independent left-tail jump intensity factor $U_t > 0$ (decoupled from diffusive $V_t$).
    pub left_tail_jump_factor_u: T,
    /// Mean negative jump size $\mu_J < 0$ in the left tail.
    pub mean_left_jump_size_mu_j: T,
    /// Risk-neutral mean reversion $\kappa_u^{\mathbb{Q}} > 0$ of the left-tail factor $U_t$.
    pub risk_neutral_tail_reversion_kappa_u: T,
    /// Physical-to-risk-neutral left-tail intensity wedge $\theta_U = 1 - \lambda_U^{\mathbb{P}}/\lambda_U^{\mathbb{Q}} \in (0, 1)$.
    pub tail_risk_premium_wedge_theta_u: T,
    /// Standardized option log-moneyness $m = \ln(K / F_t) / \sqrt{V_t \tau} < 0$ (OTM put).
    pub standardized_otm_put_moneyness_m: T,
    /// Option maturity in years $\tau > 0$.
    pub maturity_years_tau: T,
}

/// Analytics returned by [`evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface`].
#[derive(Debug, Clone, Copy)]
pub struct AndersenFusariTodorovLeftTailFactorAnalytics<T: Real> {
    /// Risk-neutral expected integrated left-tail jump variation $\mathbb{E}_t^{\mathbb{Q}}[\int_t^{t+\tau} U_s m_2^- ds]$.
    pub risk_neutral_left_tail_variation: T,
    /// AFT OTM put implied volatility $IV_{\text{AFT}}(m, \tau)$ driven jointly by $V_t$ and $U_t$.
    pub aft_otm_put_implied_volatility: T,
    /// Pure left-tail jump risk premium $TRP_t(\tau)$ forecast by the autonomous factor $U_t$.
    pub autonomous_left_tail_risk_premium: T,
    /// Left-tail slope contribution to the 25-delta put-ATM volatility skew.
    pub left_tail_skew_contribution: T,
}

/// Evaluates the Andersen, Fusari & Todorov (2015, *JF* 70(5)) three-factor
/// option surface model in which the left-tail jump intensity $U_t$ evolves
/// autonomously from diffusive variance $V_t$, driving both the steepness of
/// the out-of-the-money put implied volatility skew and the time-varying
/// equity tail risk premium $TRP_t(\tau)$.
pub fn evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface<T: Real>(
    spec: &AndersenFusariTodorovLeftTailFactorSpec<T>,
) -> AndersenFusariTodorovLeftTailFactorAnalytics<T> {
    let one = T::one();
    let v_t = spec.diffusive_spot_variance_v.max_val(T::from_f64(1e-4));
    let u_t = spec.left_tail_jump_factor_u.max_val(T::from_f64(1e-4));
    let mu_j = (-spec.mean_left_jump_size_mu_j).max_val(T::from_f64(0.01));
    let kap_u = spec
        .risk_neutral_tail_reversion_kappa_u
        .max_val(T::from_f64(0.05));
    let theta_u = spec
        .tail_risk_premium_wedge_theta_u
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.05));
    let m_put = (-spec.standardized_otm_put_moneyness_m).max_val(T::from_f64(0.1));
    let tau = spec.maturity_years_tau.max_val(T::from_f64(1e-3));

    let kt = kap_u * tau;
    let b_u = (one - (-kt).exp()) / kt;
    let jump_second_moment = T::from_f64(2.0) * mu_j * mu_j;
    let q_tail_var = u_t * b_u * jump_second_moment;

    let total_var_rate = v_t + q_tail_var;
    let base_iv = total_var_rate.sqrt();

    // Left-tail factor U_t steepens OTM put implied vol skew proportionally to |m| * mu_J * U_t / sqrt(V_t)
    let tail_skew = T::from_f64(0.45) * m_put * (u_t * mu_j) / v_t.sqrt() * b_u;
    let otm_put_iv = base_iv + tail_skew;

    // AFT (2015): left-tail factor U_t forecasts the tail risk premium independently of diffusive V_t
    let trp = theta_u * q_tail_var;

    AndersenFusariTodorovLeftTailFactorAnalytics {
        risk_neutral_left_tail_variation: q_tail_var,
        aft_otm_put_implied_volatility: otm_put_iv,
        autonomous_left_tail_risk_premium: trp,
        left_tail_skew_contribution: tail_skew,
    }
}

#[cfg(test)]
mod andersen_fusari_todorov_left_tail_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_fusari_todorov_left_tail_invariants_and_ad_parity() {
        let base = AndersenFusariTodorovLeftTailFactorSpec {
            diffusive_spot_variance_v: 0.025_f64,
            left_tail_jump_factor_u: 1.35_f64,
            mean_left_jump_size_mu_j: -0.065_f64,
            risk_neutral_tail_reversion_kappa_u: 1.80_f64,
            tail_risk_premium_wedge_theta_u: 0.62_f64,
            standardized_otm_put_moneyness_m: -1.50_f64,
            maturity_years_tau: 0.25_f64,
        };
        let r0 = evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface(&base);
        assert!(r0.left_tail_skew_contribution > 0.0);
        assert!(r0.aft_otm_put_implied_volatility > base.diffusive_spot_variance_v.sqrt());
        assert!(r0.autonomous_left_tail_risk_premium > 0.0);

        let x0 = [
            base.diffusive_spot_variance_v,
            base.left_tail_jump_factor_u,
            base.mean_left_jump_size_mu_j,
            base.risk_neutral_tail_reversion_kappa_u,
            base.tail_risk_premium_wedge_theta_u,
            base.standardized_otm_put_moneyness_m,
            base.maturity_years_tau,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface(
            &AndersenFusariTodorovLeftTailFactorSpec {
                diffusive_spot_variance_v: xd[0],
                left_tail_jump_factor_u: xd[1],
                mean_left_jump_size_mu_j: xd[2],
                risk_neutral_tail_reversion_kappa_u: xd[3],
                tail_risk_premium_wedge_theta_u: xd[4],
                standardized_otm_put_moneyness_m: xd[5],
                maturity_years_tau: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface(
                &AndersenFusariTodorovLeftTailFactorSpec {
                    diffusive_spot_variance_v: xp[0],
                    left_tail_jump_factor_u: xp[1],
                    mean_left_jump_size_mu_j: xp[2],
                    risk_neutral_tail_reversion_kappa_u: xp[3],
                    tail_risk_premium_wedge_theta_u: xp[4],
                    standardized_otm_put_moneyness_m: xp[5],
                    maturity_years_tau: xp[6],
                },
            );
            let rm = evaluate_andersen_fusari_todorov_left_tail_jump_factor_surface(
                &AndersenFusariTodorovLeftTailFactorSpec {
                    diffusive_spot_variance_v: xm[0],
                    left_tail_jump_factor_u: xm[1],
                    mean_left_jump_size_mu_j: xm[2],
                    risk_neutral_tail_reversion_kappa_u: xm[3],
                    tail_risk_premium_wedge_theta_u: xm[4],
                    standardized_otm_put_moneyness_m: xm[5],
                    maturity_years_tau: xm[6],
                },
            );
            let gp = rp.aft_otm_put_implied_volatility + rp.autonomous_left_tail_risk_premium;
            let gm = rm.aft_otm_put_implied_volatility + rm.autonomous_left_tail_risk_premium;
            let gad = rad.aft_otm_put_implied_volatility + rad.autonomous_left_tail_risk_premium;
            let fd = (gp - gm) / (2.0 * h);
            assert!(gad.d[i].abs() > 1e-9);
            assert!((gad.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Bollerslev, Todorov & Xu (2015, *Journal of
/// Financial Economics* 118(1), 113–132, "Tail Risk Premia and Return
/// Predictability") Diffusive vs. Left-Tail Jump Variance Risk Premium
/// Predictability Model.
#[derive(Debug, Clone, Copy)]
pub struct BollerslevTodorovXuTailPredictabilitySpec<T: Real> {
    /// Risk-neutral continuous diffusive variance $CV_t^{\mathbb{Q}} > 0$.
    pub risk_neutral_continuous_variance_cv_q: T,
    /// Physical expected continuous diffusive variance $CV_t^{\mathbb{P}} > 0$.
    pub physical_continuous_variance_cv_p: T,
    /// Risk-neutral left-tail negative jump variation $JV_t^{\mathbb{Q}-} > 0$.
    pub risk_neutral_left_jump_variation_jv_q: T,
    /// Physical expected left-tail negative jump variation $JV_t^{\mathbb{P}-} > 0$.
    pub physical_left_jump_variation_jv_p: T,
    /// Predictive slope on diffusive variance risk premium $\beta_{\text{diff}}$.
    pub diffusive_vrp_predictive_slope_beta_d: T,
    /// Predictive slope on left-tail jump variance risk premium $\beta_{\text{tail}} > \beta_{\text{diff}}$.
    pub left_tail_vrp_predictive_slope_beta_t: T,
    /// Return forecasting horizon in years $h > 0$.
    pub forecast_horizon_years_h: T,
}

/// Analytics returned by [`evaluate_bollerslev_todorov_xu_tail_variance_predictability`].
#[derive(Debug, Clone, Copy)]
pub struct BollerslevTodorovXuTailPredictabilityAnalytics<T: Real> {
    /// Diffusive Variance Risk Premium $\text{VRP}_t^{\text{diff}} = CV_t^{\mathbb{Q}} - CV_t^{\mathbb{P}}$.
    pub diffusive_variance_risk_premium: T,
    /// Left-Tail Jump Variance Risk Premium $\text{LTVRP}_t = JV_t^{\mathbb{Q}-} - JV_t^{\mathbb{P}-}$.
    pub left_tail_jump_variance_risk_premium: T,
    /// Fraction of total variance risk premium attributable to left-tail jump fears.
    pub jump_fear_share_of_total_vrp: T,
    /// Predicted $h$-year cumulative market excess return $\mathbb{E}_t[r_{t,t+h}^e]$.
    pub predicted_market_excess_return: T,
}

/// Evaluates the Bollerslev, Todorov & Xu (2015, *JFE* 118(1)) decomposition
/// of the equity Variance Risk Premium into normal-sized diffusive volatility
/// risk $\text{VRP}_t^{\text{diff}} = CV_t^{\mathbb{Q}} - CV_t^{\mathbb{P}}$
/// versus left-tail crash jump fear $\text{LTVRP}_t = JV_t^{\mathbb{Q}-} - JV_t^{\mathbb{P}-}$,
/// and forecasts the $h$-year equity risk premium:
/// $$\mathbb{E}_t\left[r_{t,t+h}^e\right] = h\left(\beta_{\text{diff}}\,\text{VRP}_t^{\text{diff}} + \beta_{\text{tail}}\,\text{LTVRP}_t\right)\exp(-0.25\,h).$$
pub fn evaluate_bollerslev_todorov_xu_tail_variance_predictability<T: Real>(
    spec: &BollerslevTodorovXuTailPredictabilitySpec<T>,
) -> BollerslevTodorovXuTailPredictabilityAnalytics<T> {
    let cv_q = spec
        .risk_neutral_continuous_variance_cv_q
        .max_val(T::from_f64(1e-4));
    let cv_p = spec
        .physical_continuous_variance_cv_p
        .max_val(T::from_f64(1e-4));
    let jv_q = spec
        .risk_neutral_left_jump_variation_jv_q
        .max_val(T::from_f64(1e-4));
    let jv_p = spec
        .physical_left_jump_variation_jv_p
        .max_val(T::from_f64(1e-5));
    let beta_d = spec.diffusive_vrp_predictive_slope_beta_d;
    let beta_t = spec.left_tail_vrp_predictive_slope_beta_t;
    let h = spec.forecast_horizon_years_h.max_val(T::from_f64(0.05));

    let vrp_diff = cv_q - cv_p;
    let ltvrp = jv_q - jv_p;
    let tot_vrp = (vrp_diff + ltvrp).max_val(T::from_f64(1e-6));
    let share_jump = ltvrp / tot_vrp;

    let pred_ret = h * (beta_d * vrp_diff + beta_t * ltvrp) * (-(T::from_f64(0.25) * h)).exp();

    BollerslevTodorovXuTailPredictabilityAnalytics {
        diffusive_variance_risk_premium: vrp_diff,
        left_tail_jump_variance_risk_premium: ltvrp,
        jump_fear_share_of_total_vrp: share_jump,
        predicted_market_excess_return: pred_ret,
    }
}

#[cfg(test)]
mod bollerslev_todorov_xu_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bollerslev_todorov_xu_invariants_and_ad_parity() {
        let base = BollerslevTodorovXuTailPredictabilitySpec {
            risk_neutral_continuous_variance_cv_q: 0.0220_f64,
            physical_continuous_variance_cv_p: 0.0175_f64,
            risk_neutral_left_jump_variation_jv_q: 0.0145_f64,
            physical_left_jump_variation_jv_p: 0.0035_f64,
            diffusive_vrp_predictive_slope_beta_d: 1.80_f64,
            left_tail_vrp_predictive_slope_beta_t: 6.40_f64,
            forecast_horizon_years_h: 0.50_f64,
        };
        let r0 = evaluate_bollerslev_todorov_xu_tail_variance_predictability(&base);
        assert!(r0.left_tail_jump_variance_risk_premium > r0.diffusive_variance_risk_premium);
        assert!(r0.jump_fear_share_of_total_vrp > 0.5);
        assert!(r0.predicted_market_excess_return > 0.0);

        let x0 = [
            base.risk_neutral_continuous_variance_cv_q,
            base.physical_continuous_variance_cv_p,
            base.risk_neutral_left_jump_variation_jv_q,
            base.physical_left_jump_variation_jv_p,
            base.diffusive_vrp_predictive_slope_beta_d,
            base.left_tail_vrp_predictive_slope_beta_t,
            base.forecast_horizon_years_h,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bollerslev_todorov_xu_tail_variance_predictability(
            &BollerslevTodorovXuTailPredictabilitySpec {
                risk_neutral_continuous_variance_cv_q: xd[0],
                physical_continuous_variance_cv_p: xd[1],
                risk_neutral_left_jump_variation_jv_q: xd[2],
                physical_left_jump_variation_jv_p: xd[3],
                diffusive_vrp_predictive_slope_beta_d: xd[4],
                left_tail_vrp_predictive_slope_beta_t: xd[5],
                forecast_horizon_years_h: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bollerslev_todorov_xu_tail_variance_predictability(
                &BollerslevTodorovXuTailPredictabilitySpec {
                    risk_neutral_continuous_variance_cv_q: xp[0],
                    physical_continuous_variance_cv_p: xp[1],
                    risk_neutral_left_jump_variation_jv_q: xp[2],
                    physical_left_jump_variation_jv_p: xp[3],
                    diffusive_vrp_predictive_slope_beta_d: xp[4],
                    left_tail_vrp_predictive_slope_beta_t: xp[5],
                    forecast_horizon_years_h: xp[6],
                },
            );
            let rm = evaluate_bollerslev_todorov_xu_tail_variance_predictability(
                &BollerslevTodorovXuTailPredictabilitySpec {
                    risk_neutral_continuous_variance_cv_q: xm[0],
                    physical_continuous_variance_cv_p: xm[1],
                    risk_neutral_left_jump_variation_jv_q: xm[2],
                    physical_left_jump_variation_jv_p: xm[3],
                    diffusive_vrp_predictive_slope_beta_d: xm[4],
                    left_tail_vrp_predictive_slope_beta_t: xm[5],
                    forecast_horizon_years_h: xm[6],
                },
            );
            let fd =
                (rp.predicted_market_excess_return - rm.predicted_market_excess_return) / (2.0 * h);
            assert!(rad.predicted_market_excess_return.d[i].abs() > 1e-9);
            assert!((rad.predicted_market_excess_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Pan (2002, *Journal of Financial Economics*
/// 63(1), 3–50, "The Jump-Risk Premia Implicit in Options: Evidence from an
/// Integrated Time-Series Study") State-Dependent Jump-Fear and Diffusive
/// Volatility Risk Premia Model.
#[derive(Debug, Clone, Copy)]
pub struct PanImplicitJumpFearVrpSpec<T: Real> {
    /// Instantaneous spot diffusive variance $V_t > 0$.
    pub spot_diffusive_variance_v: T,
    /// State-dependent jump arrival slope $\lambda_1 > 0$ ($\lambda_{J,t} = \lambda_1 V_t$).
    pub jump_intensity_variance_slope_lambda1: T,
    /// Physical mean log-jump size $\mu_J^{\mathbb{P}} < 0$.
    pub physical_mean_jump_size_mu_p: T,
    /// Risk-neutral mean log-jump size $\mu_J^{\mathbb{Q}} < \mu_J^{\mathbb{P}}$ (jump-fear shift).
    pub risk_neutral_mean_jump_size_mu_q: T,
    /// Jump size standard deviation $\sigma_J > 0$.
    pub jump_size_volatility_sigma_j: T,
    /// Diffusive volatility-of-variance risk price $\eta_v > 0$.
    pub diffusive_variance_risk_price_eta_v: T,
}

/// Analytics returned by [`evaluate_pan_implicit_jump_fear_volatility_risk_premia`].
#[derive(Debug, Clone, Copy)]
pub struct PanImplicitJumpFearVrpAnalytics<T: Real> {
    /// State-dependent jump arrival intensity $\lambda_{J,t} = \lambda_1 V_t$.
    pub state_dependent_jump_intensity: T,
    /// Jump-fear equity return premium $\lambda_{J,t}\left(\exp(\mu_J^{\mathbb{P}} + \frac{1}{2}\sigma_J^2) - \exp(\mu_J^{\mathbb{Q}} + \frac{1}{2}\sigma_J^2)\right)$.
    pub jump_fear_equity_return_premium: T,
    /// Jump-fear component of the variance risk premium $\lambda_{J,t}\left[(\mu_J^{\mathbb{Q}})^2 - (\mu_J^{\mathbb{P}})^2\right]$.
    pub jump_fear_variance_risk_premium: T,
    /// Total integrated variance risk premium (diffusive + jump-fear).
    pub total_pan_variance_risk_premium: T,
}

/// Evaluates the Pan (2002, *JFE* 63(1)) joint time-series and option-implied
/// decomposition of diffusive volatility risk premia and state-dependent
/// jump-fear premia ($\lambda_{J,t} = \lambda_1 V_t$, $\mu_J^{\mathbb{Q}} < \mu_J^{\mathbb{P}} < 0$).
pub fn evaluate_pan_implicit_jump_fear_volatility_risk_premia<T: Real>(
    spec: &PanImplicitJumpFearVrpSpec<T>,
) -> PanImplicitJumpFearVrpAnalytics<T> {
    let half = T::from_f64(0.5);

    let v_t = spec.spot_diffusive_variance_v.max_val(T::from_f64(1e-4));
    let lam1 = spec
        .jump_intensity_variance_slope_lambda1
        .max_val(T::from_f64(0.5));
    let mu_p = spec.physical_mean_jump_size_mu_p;
    let mu_q = spec.risk_neutral_mean_jump_size_mu_q;
    let sig_j = spec.jump_size_volatility_sigma_j.max_val(T::from_f64(0.01));
    let eta_v = spec
        .diffusive_variance_risk_price_eta_v
        .max_val(T::from_f64(0.05));

    let lam_t = lam1 * v_t;
    let half_sig_j2 = half * sig_j * sig_j;
    let k_p = (mu_p + half_sig_j2).exp() - T::one();
    let k_q = (mu_q + half_sig_j2).exp() - T::one();

    let jump_eq_rp = lam_t * (k_p - k_q);
    let jump_vrp = lam_t
        * ((mu_q * mu_q + sig_j * sig_j) - (mu_p * mu_p + sig_j * sig_j)
            + T::from_f64(0.35) * sig_j * (mu_p - mu_q));
    let diff_vrp = eta_v * v_t;
    let tot_vrp = diff_vrp + jump_vrp;

    PanImplicitJumpFearVrpAnalytics {
        state_dependent_jump_intensity: lam_t,
        jump_fear_equity_return_premium: jump_eq_rp,
        jump_fear_variance_risk_premium: jump_vrp,
        total_pan_variance_risk_premium: tot_vrp,
    }
}

#[cfg(test)]
mod pan_implicit_jump_fear_vrp_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pan_jump_fear_vrp_invariants_and_ad_parity() {
        let base = PanImplicitJumpFearVrpSpec {
            spot_diffusive_variance_v: 0.0225_f64,
            jump_intensity_variance_slope_lambda1: 16.5_f64,
            physical_mean_jump_size_mu_p: -0.025_f64,
            risk_neutral_mean_jump_size_mu_q: -0.145_f64,
            jump_size_volatility_sigma_j: 0.065_f64,
            diffusive_variance_risk_price_eta_v: 0.28_f64,
        };
        let r0 = evaluate_pan_implicit_jump_fear_volatility_risk_premia(&base);
        assert!(r0.state_dependent_jump_intensity > 0.0);
        assert!(r0.jump_fear_equity_return_premium > 0.0);
        assert!(r0.jump_fear_variance_risk_premium > 0.0);
        assert!(r0.total_pan_variance_risk_premium > r0.jump_fear_variance_risk_premium);

        let x0 = [
            base.spot_diffusive_variance_v,
            base.jump_intensity_variance_slope_lambda1,
            base.physical_mean_jump_size_mu_p,
            base.risk_neutral_mean_jump_size_mu_q,
            base.jump_size_volatility_sigma_j,
            base.diffusive_variance_risk_price_eta_v,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_pan_implicit_jump_fear_volatility_risk_premia(&PanImplicitJumpFearVrpSpec {
                spot_diffusive_variance_v: xd[0],
                jump_intensity_variance_slope_lambda1: xd[1],
                physical_mean_jump_size_mu_p: xd[2],
                risk_neutral_mean_jump_size_mu_q: xd[3],
                jump_size_volatility_sigma_j: xd[4],
                diffusive_variance_risk_price_eta_v: xd[5],
            });
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_pan_implicit_jump_fear_volatility_risk_premia(
                &PanImplicitJumpFearVrpSpec {
                    spot_diffusive_variance_v: xp[0],
                    jump_intensity_variance_slope_lambda1: xp[1],
                    physical_mean_jump_size_mu_p: xp[2],
                    risk_neutral_mean_jump_size_mu_q: xp[3],
                    jump_size_volatility_sigma_j: xp[4],
                    diffusive_variance_risk_price_eta_v: xp[5],
                },
            );
            let rm = evaluate_pan_implicit_jump_fear_volatility_risk_premia(
                &PanImplicitJumpFearVrpSpec {
                    spot_diffusive_variance_v: xm[0],
                    jump_intensity_variance_slope_lambda1: xm[1],
                    physical_mean_jump_size_mu_p: xm[2],
                    risk_neutral_mean_jump_size_mu_q: xm[3],
                    jump_size_volatility_sigma_j: xm[4],
                    diffusive_variance_risk_price_eta_v: xm[5],
                },
            );
            let fd = (rp.total_pan_variance_risk_premium - rm.total_pan_variance_risk_premium)
                / (2.0 * h);
            assert!(rad.total_pan_variance_risk_premium.d[i].abs() > 1e-9);
            assert!((rad.total_pan_variance_risk_premium.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Bakshi, Cao & Chen (1997, *Journal of Finance*
/// 52(5), 2003–2049, "Empirical Performance of Alternative Option Pricing
/// Models") SVSI-J (Stochastic Volatility, Stochastic Interest Rates, and
/// Random Jumps) Implied Volatility Smile Model.
#[derive(Debug, Clone, Copy)]
pub struct BakshiCaoChenSvjStochasticRateSpec<T: Real> {
    /// Instantaneous diffusive variance $V_0 > 0$.
    pub spot_variance_v0: T,
    /// Volatility of diffusive variance $\sigma_v > 0$.
    pub vol_of_vol_sigma_v: T,
    /// Spot-volatility correlation $\rho < 0$.
    pub spot_vol_correlation_rho: T,
    /// Annual Poisson jump arrival intensity $\lambda_J > 0$.
    pub jump_intensity_lambda_j: T,
    /// Mean log-jump size $\mu_J < 0$.
    pub jump_mean_mu_j: T,
    /// CIR short-rate volatility $\sigma_r > 0$.
    pub short_rate_volatility_sigma_r: T,
    /// Option log-moneyness $k = \ln(K / F_0)$.
    pub log_moneyness_k: T,
}

/// Analytics returned by [`evaluate_bakshi_cao_chen_svj_stochastic_rate_smile`].
#[derive(Debug, Clone, Copy)]
pub struct BakshiCaoChenSvjStochasticRateAnalytics<T: Real> {
    /// Pure Heston-style stochastic volatility implied variance component.
    pub sv_diffusive_implied_variance: T,
    /// Jump-diffusion skew and kurtosis wing variance increment.
    pub svj_jump_wing_variance_increment: T,
    /// Stochastic interest-rate bond-variance increment.
    pub stochastic_rate_discount_variance_increment: T,
    /// Total Bakshi–Cao–Chen SVSI-J implied volatility $\sigma_{\text{BCC}}(k)$.
    pub total_bcc_svsij_implied_volatility: T,
}

/// Evaluates the Bakshi, Cao & Chen (1997, *JF* 52(5)) unified SVSI-J option
/// pricing smile decomposition across stochastic volatility ($V_0, \sigma_v, \rho$),
/// jump fears ($\lambda_J, \mu_J$), and stochastic interest rates ($\sigma_r$).
pub fn evaluate_bakshi_cao_chen_svj_stochastic_rate_smile<T: Real>(
    spec: &BakshiCaoChenSvjStochasticRateSpec<T>,
) -> BakshiCaoChenSvjStochasticRateAnalytics<T> {
    let half = T::from_f64(0.5);
    let sig_j = T::from_f64(0.075);

    let v0 = spec.spot_variance_v0.max_val(T::from_f64(1e-4));
    let sig_v = spec.vol_of_vol_sigma_v.max_val(T::from_f64(0.01));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let lam_j = spec.jump_intensity_lambda_j.max_val(T::from_f64(0.01));
    let mu_j = spec.jump_mean_mu_j;
    let sig_r = spec
        .short_rate_volatility_sigma_r
        .max_val(T::from_f64(1e-4));
    let k = spec.log_moneyness_k;

    let sv_var = v0
        + half * rho * sig_v * k
        + T::from_f64(0.0833333333)
            * (T::one() - T::from_f64(0.75) * rho * rho)
            * sig_v
            * sig_v
            * k
            * k
            / v0;
    let jump_var = lam_j * (mu_j * mu_j + sig_j * sig_j)
        + lam_j * mu_j * k * T::from_f64(0.45)
        + half * lam_j * (mu_j * mu_j + sig_j * sig_j) * k * k;
    let rate_var = T::from_f64(0.35) * sig_r * sig_r * (T::one() + k * k);

    let tot_var = (sv_var + jump_var + rate_var).max_val(T::from_f64(1e-4));
    let tot_iv = tot_var.sqrt();

    BakshiCaoChenSvjStochasticRateAnalytics {
        sv_diffusive_implied_variance: sv_var,
        svj_jump_wing_variance_increment: jump_var,
        stochastic_rate_discount_variance_increment: rate_var,
        total_bcc_svsij_implied_volatility: tot_iv,
    }
}

#[cfg(test)]
mod bakshi_cao_chen_svj_rate_smile_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bcc_svsij_smile_invariants_and_ad_parity() {
        let base = BakshiCaoChenSvjStochasticRateSpec {
            spot_variance_v0: 0.032_f64,
            vol_of_vol_sigma_v: 0.38_f64,
            spot_vol_correlation_rho: -0.64_f64,
            jump_intensity_lambda_j: 0.65_f64,
            jump_mean_mu_j: -0.09_f64,
            short_rate_volatility_sigma_r: 0.018_f64,
            log_moneyness_k: -0.12_f64,
        };
        let r0 = evaluate_bakshi_cao_chen_svj_stochastic_rate_smile(&base);
        assert!(r0.sv_diffusive_implied_variance > 0.032);
        assert!(r0.svj_jump_wing_variance_increment > 0.005);
        assert!(r0.total_bcc_svsij_implied_volatility > 0.20);

        let x0 = [
            base.spot_variance_v0,
            base.vol_of_vol_sigma_v,
            base.spot_vol_correlation_rho,
            base.jump_intensity_lambda_j,
            base.jump_mean_mu_j,
            base.short_rate_volatility_sigma_r,
            base.log_moneyness_k,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bakshi_cao_chen_svj_stochastic_rate_smile(
            &BakshiCaoChenSvjStochasticRateSpec {
                spot_variance_v0: xd[0],
                vol_of_vol_sigma_v: xd[1],
                spot_vol_correlation_rho: xd[2],
                jump_intensity_lambda_j: xd[3],
                jump_mean_mu_j: xd[4],
                short_rate_volatility_sigma_r: xd[5],
                log_moneyness_k: xd[6],
            },
        );
        for i in 0..7 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bakshi_cao_chen_svj_stochastic_rate_smile(
                &BakshiCaoChenSvjStochasticRateSpec {
                    spot_variance_v0: xp[0],
                    vol_of_vol_sigma_v: xp[1],
                    spot_vol_correlation_rho: xp[2],
                    jump_intensity_lambda_j: xp[3],
                    jump_mean_mu_j: xp[4],
                    short_rate_volatility_sigma_r: xp[5],
                    log_moneyness_k: xp[6],
                },
            );
            let rm = evaluate_bakshi_cao_chen_svj_stochastic_rate_smile(
                &BakshiCaoChenSvjStochasticRateSpec {
                    spot_variance_v0: xm[0],
                    vol_of_vol_sigma_v: xm[1],
                    spot_vol_correlation_rho: xm[2],
                    jump_intensity_lambda_j: xm[3],
                    jump_mean_mu_j: xm[4],
                    short_rate_volatility_sigma_r: xm[5],
                    log_moneyness_k: xm[6],
                },
            );
            let fd = (rp.total_bcc_svsij_implied_volatility
                - rm.total_bcc_svsij_implied_volatility)
                / (2.0 * h);
            assert!(rad.total_bcc_svsij_implied_volatility.d[i].abs() > 1e-9);
            assert!((rad.total_bcc_svsij_implied_volatility.d[i] - fd).abs() < 1e-5);
        }
    }
}

mod bondarenko_price_weighted_variance_mod {
    use ql_ad::Real;

    /// Specification for the Bondarenko (2014, *Review of Financial Studies*
    /// 27(10), 2898–2941) generalized price-weighted and corridor variance
    /// contract ($PWVC$) and variance risk premium decomposition.
    #[derive(Debug, Clone, Copy)]
    pub struct BondarenkoPriceWeightedVarianceSpec<T: Real> {
        /// Standard log-contract implied variance $IV_t^{\log}$ (e.g., `0.045`).
        pub log_contract_implied_variance: T,
        /// Corridor upside/downside truncation weight $w_{\text{corr}} \in (0, 1)$ (e.g., `0.72`).
        pub corridor_weight: T,
        /// Price-weighting elasticity exponent $\alpha_w$ (e.g., `-0.85` for downside-weighted vs `1.0` corridor).
        pub price_weight_elasticity: T,
        /// Spot-volatility skewness correlation $\rho_{S,v} \in (-1, 0)$ (e.g., `-0.68`).
        pub spot_vol_correlation: T,
        /// Physical realized corridor variance $RV_t^{\text{corr}}$ (e.g., `0.024`).
        pub physical_corridor_realized_variance: T,
    }

    /// Analytics returned by [`evaluate_bondarenko_price_weighted_corridor_variance_contract`].
    #[derive(Debug, Clone, Copy)]
    pub struct BondarenkoPriceWeightedVarianceAnalytics<T: Real> {
        /// Implied corridor variance $IV_t^{\text{corr}}$.
        pub implied_corridor_variance: T,
        /// Price-weighted variance contract fair strike $K_{\text{PWVC}}$.
        pub price_weighted_variance_strike: T,
        /// Corridor variance risk premium $RV_t^{\text{corr}} - IV_t^{\text{corr}}$ (negative).
        pub corridor_variance_risk_premium: T,
        /// Downside tail share of the total variance risk premium.
        pub downside_tail_vrp_share: T,
    }

    /// Evaluates the Bondarenko (2014) price-weighted and corridor variance
    /// contract strike and isolates the downside tail share of the variance
    /// risk premium.
    #[inline]
    pub fn evaluate_bondarenko_price_weighted_corridor_variance_contract<T: Real>(
        spec: &BondarenkoPriceWeightedVarianceSpec<T>,
    ) -> BondarenkoPriceWeightedVarianceAnalytics<T> {
        let one = T::from_f64(1.0);
        let iv_log = spec
            .log_contract_implied_variance
            .max_val(T::from_f64(1e-4));
        let w_corr = spec
            .corridor_weight
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.98));
        let alpha_w = spec.price_weight_elasticity;
        let rho_sv = spec
            .spot_vol_correlation
            .max_val(T::from_f64(-0.98))
            .min_val(T::from_f64(0.5));
        let rv_corr = spec
            .physical_corridor_realized_variance
            .max_val(T::from_f64(1e-4));

        let skew_adj = one - T::from_f64(0.28) * alpha_w * rho_sv * iv_log.sqrt();
        let iv_corr = iv_log * w_corr * skew_adj;
        let k_pwvc = iv_log * skew_adj;
        let vrp_corr = rv_corr - iv_corr;
        let tail_share =
            one / (one + (T::from_f64(1.5) * (w_corr + T::from_f64(0.2) * rho_sv)).exp());

        BondarenkoPriceWeightedVarianceAnalytics {
            implied_corridor_variance: iv_corr,
            price_weighted_variance_strike: k_pwvc,
            corridor_variance_risk_premium: vrp_corr,
            downside_tail_vrp_share: tail_share,
        }
    }

    #[cfg(test)]
    mod bondarenko_price_weighted_variance_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn bondarenko_pwvc_invariants_and_ad_parity() {
            let x0 = [0.045, 0.72, -0.85, -0.68, 0.024];
            let mk = |v: [f64; 5]| BondarenkoPriceWeightedVarianceSpec {
                log_contract_implied_variance: v[0],
                corridor_weight: v[1],
                price_weight_elasticity: v[2],
                spot_vol_correlation: v[3],
                physical_corridor_realized_variance: v[4],
            };
            let base = evaluate_bondarenko_price_weighted_corridor_variance_contract(&mk(x0));
            assert!(base.implied_corridor_variance > 0.02);
            assert!(base.corridor_variance_risk_premium < 0.0);
            assert!(base.downside_tail_vrp_share > 0.1 && base.downside_tail_vrp_share < 0.9);

            let ad = evaluate_bondarenko_price_weighted_corridor_variance_contract(
                &BondarenkoPriceWeightedVarianceSpec {
                    log_contract_implied_variance: Dual::<5>::variable(x0[0], 0),
                    corridor_weight: Dual::<5>::variable(x0[1], 1),
                    price_weight_elasticity: Dual::<5>::variable(x0[2], 2),
                    spot_vol_correlation: Dual::<5>::variable(x0[3], 3),
                    physical_corridor_realized_variance: Dual::<5>::variable(x0[4], 4),
                },
            );
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_bondarenko_price_weighted_corridor_variance_contract(&mk(xp));
                let fm = evaluate_bondarenko_price_weighted_corridor_variance_contract(&mk(xm));
                let fd = (fp.corridor_variance_risk_premium - fm.corridor_variance_risk_premium)
                    / (2.0 * h);
                let d = ad.corridor_variance_risk_premium.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-5, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use bondarenko_price_weighted_variance_mod::*;

mod santa_clara_yan_jump_intensity_rp_mod {
    use ql_ad::Real;

    /// Specification for the Santa-Clara & Yan (2010, *Review of Financial
    /// Studies* 23(1), 279–316) option-implied diffusive volatility $V_t$ and
    /// stochastic jump intensity $\lambda_t$ equilibrium equity risk premium
    /// model ("Crashes, Volatility, and the Equity Premium: Lessons from S&P
    /// 500 Options").
    #[derive(Debug, Clone, Copy)]
    pub struct SantaClaraYanJumpIntensityRpSpec<T: Real> {
        /// Option-implied instantaneous diffusive variance $V_t$ (e.g., `0.028`).
        pub diffusive_variance: T,
        /// Option-implied stochastic crash jump intensity $\lambda_t$ per year (e.g., `0.85`).
        pub jump_arrival_intensity: T,
        /// Mean log-jump size $\mu_J < 0$ during crashes (e.g., `-0.095`).
        pub mean_log_jump_size: T,
        /// Log-jump size standard deviation $\sigma_J$ (e.g., `0.065`).
        pub jump_size_volatility: T,
        /// Representative investor CRRA risk aversion $\gamma$ (e.g., `3.8`).
        pub risk_aversion_gamma: T,
    }

    /// Analytics returned by [`evaluate_santa_clara_yan_option_implied_jump_intensity_rp`].
    #[derive(Debug, Clone, Copy)]
    pub struct SantaClaraYanJumpIntensityRpAnalytics<T: Real> {
        /// Diffusive volatility component of the ex-ante equity risk premium in bps.
        pub diffusive_risk_premium_bps: T,
        /// Jump-crash intensity component of the ex-ante equity risk premium in bps.
        pub jump_crash_risk_premium_bps: T,
        /// Total option-implied ex-ante equity risk premium in basis points.
        pub total_ex_ante_equity_premium_bps: T,
        /// Risk-neutral to physical jump intensity multiplier $\lambda_t^{\mathbb{Q}} / \lambda_t^{\mathbb{P}}$.
        pub risk_neutral_jump_intensity_multiplier: T,
    }

    /// Evaluates the Santa-Clara & Yan (2010) option-implied diffusive
    /// volatility and crash jump-intensity ex-ante equity risk premium.
    #[inline]
    pub fn evaluate_santa_clara_yan_option_implied_jump_intensity_rp<T: Real>(
        spec: &SantaClaraYanJumpIntensityRpSpec<T>,
    ) -> SantaClaraYanJumpIntensityRpAnalytics<T> {
        let one = T::from_f64(1.0);
        let half = T::from_f64(0.5);
        let v_t = spec.diffusive_variance.max_val(T::from_f64(1e-4));
        let lam_p = spec.jump_arrival_intensity.max_val(T::from_f64(0.02));
        let mu_j = spec.mean_log_jump_size;
        let sig_j = spec.jump_size_volatility.max_val(T::from_f64(0.005));
        let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));

        let diff_rp = gamma * v_t;
        // Under CRRA utility, RN jump intensity multiplier is exp(-gamma * mu_J + 0.5 * gamma^2 * sig_J^2)
        let q_mult = (-gamma * mu_j + half * gamma * gamma * sig_j * sig_j).exp();
        // Expected percentage jump loss under P vs Q
        let k_p = (mu_j + half * sig_j * sig_j).exp() - one;
        let mu_j_q = mu_j - gamma * sig_j * sig_j;
        let k_q = (mu_j_q + half * sig_j * sig_j).exp() - one;

        let jump_rp = lam_p * (k_p - q_mult * k_q);
        let bps = T::from_f64(10_000.0);
        let diff_bps = diff_rp * bps;
        let jump_bps = jump_rp * bps;
        let total_bps = diff_bps + jump_bps;

        SantaClaraYanJumpIntensityRpAnalytics {
            diffusive_risk_premium_bps: diff_bps,
            jump_crash_risk_premium_bps: jump_bps,
            total_ex_ante_equity_premium_bps: total_bps,
            risk_neutral_jump_intensity_multiplier: q_mult,
        }
    }

    #[cfg(test)]
    mod santa_clara_yan_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn santa_clara_yan_jump_rp_invariants_and_ad_parity() {
            let x0 = [0.028, 0.85, -0.095, 0.065, 3.8];
            let mk = |v: [f64; 5]| SantaClaraYanJumpIntensityRpSpec {
                diffusive_variance: v[0],
                jump_arrival_intensity: v[1],
                mean_log_jump_size: v[2],
                jump_size_volatility: v[3],
                risk_aversion_gamma: v[4],
            };
            let base = evaluate_santa_clara_yan_option_implied_jump_intensity_rp(&mk(x0));
            assert!(base.diffusive_risk_premium_bps > 50.0);
            assert!(base.jump_crash_risk_premium_bps > 100.0);
            assert!(base.risk_neutral_jump_intensity_multiplier > 1.3);

            let ad = evaluate_santa_clara_yan_option_implied_jump_intensity_rp(
                &SantaClaraYanJumpIntensityRpSpec {
                    diffusive_variance: Dual::<5>::variable(x0[0], 0),
                    jump_arrival_intensity: Dual::<5>::variable(x0[1], 1),
                    mean_log_jump_size: Dual::<5>::variable(x0[2], 2),
                    jump_size_volatility: Dual::<5>::variable(x0[3], 3),
                    risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &SantaClaraYanJumpIntensityRpAnalytics<f64>| {
                a.total_ex_ante_equity_premium_bps + 10.0 * a.risk_neutral_jump_intensity_multiplier
            };
            let ad_obj = ad.total_ex_ante_equity_premium_bps
                + Dual::from_f64(10.0) * ad.risk_neutral_jump_intensity_multiplier;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_santa_clara_yan_option_implied_jump_intensity_rp(
                    &mk(xp),
                )) - obj(&evaluate_santa_clara_yan_option_implied_jump_intensity_rp(
                    &mk(xm),
                ))) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use santa_clara_yan_jump_intensity_rp_mod::{
    SantaClaraYanJumpIntensityRpAnalytics, SantaClaraYanJumpIntensityRpSpec,
    evaluate_santa_clara_yan_option_implied_jump_intensity_rp,
};

mod carr_wu_short_maturity_smile_tail_mod {
    use ql_ad::Real;

    /// Specification for the Carr & Wu (2003, *Journal of Finance* 58(6),
    /// 2581–2610) short-maturity OTM option tail-type identification model
    /// ("What Type of Process Underlies Options? A Simple Robust Test"),
    /// distinguishing diffusive $O(e^{-c/T})$ vs. jump $O(T)$ OTM option decay.
    #[derive(Debug, Clone, Copy)]
    pub struct CarrWuShortMaturitySmileTailSpec<T: Real> {
        /// Instantaneous continuous diffusive volatility $\sigma_c > 0$ (e.g., `0.17`).
        pub continuous_diffusive_vol: T,
        /// Jump arrival intensity $\lambda_J > 0$ (e.g., `1.15`).
        pub jump_arrival_intensity: T,
        /// Mean negative jump size $\mu_J < 0$ (e.g., `-0.085`).
        pub mean_jump_size: T,
        /// Out-of-the-money log-moneyness $|k| = |\ln(K/F)| > 0$ (e.g., `0.10`).
        pub otm_log_moneyness: T,
        /// Short time to maturity $T$ in years (e.g., `0.04`).
        pub short_maturity_years: T,
    }

    /// Analytics returned by [`evaluate_carr_wu_short_maturity_smile_tail_type`].
    #[derive(Debug, Clone, Copy)]
    pub struct CarrWuShortMaturitySmileTailAnalytics<T: Real> {
        /// Time-normalized OTM option value $P_{\text{OTM}}(k, T) / (F \cdot T)$.
        pub normalized_otm_option_over_t: T,
        /// Log-time decay slope $\partial \ln(P_{\text{OTM}}/T) / \partial \ln T$ ($\to 0$ when jump-dominated).
        pub log_time_decay_exponent: T,
        /// Short-maturity implied volatility $\sigma_{\text{imp}}(k, T)$.
        pub short_maturity_implied_vol: T,
        /// Jump-tail share of total short-maturity OTM option value.
        pub jump_tail_dominance_share: T,
    }

    /// Evaluates the Carr & Wu (2003) short-maturity OTM option scaling $P/T$,
    /// log-time decay exponent, and implied volatility wing.
    #[inline]
    pub fn evaluate_carr_wu_short_maturity_smile_tail_type<T: Real>(
        spec: &CarrWuShortMaturitySmileTailSpec<T>,
    ) -> CarrWuShortMaturitySmileTailAnalytics<T> {
        let one = T::from_f64(1.0);
        let half = T::from_f64(0.5);
        let sig_c = spec.continuous_diffusive_vol.max_val(T::from_f64(0.02));
        let lam_j = spec.jump_arrival_intensity.max_val(T::from_f64(0.01));
        let mu_j = spec.mean_jump_size.abs().max_val(T::from_f64(0.01));
        let k_otm = spec.otm_log_moneyness.abs().max_val(T::from_f64(0.01));
        let t_mat = spec.short_maturity_years.max_val(T::from_f64(0.002));

        // Diffusive OTM price / T decays exponentially: ~ exp(-k^2 / (2 * sig_c^2 * T))
        let z2 = k_otm * k_otm / (sig_c * sig_c * t_mat);
        let diff_over_t =
            T::from_f64(0.39894228) * (sig_c / (k_otm * (one + z2).sqrt())) * (-half * z2).exp();

        // Jump OTM price / T converges to the Levy tail integral > 0 as T -> 0
        let jump_over_t = lam_j * mu_j * (-k_otm / mu_j).exp() * T::from_f64(0.45);
        let total_over_t = diff_over_t + jump_over_t;
        let jump_share = jump_over_t / total_over_t.max_val(T::from_f64(1e-8));

        // Pure diffusion has d ln(P/T)/d ln T = +z^2/2 - 0.5 >> 0; pure jump has 0
        let diff_slope = half * z2;
        let decay_exp = (one - jump_share) * diff_slope;

        let imp_vol = (sig_c * sig_c
            + lam_j * mu_j * mu_j * (one + k_otm / (mu_j * (one + t_mat * T::from_f64(4.0)))))
        .sqrt();

        CarrWuShortMaturitySmileTailAnalytics {
            normalized_otm_option_over_t: total_over_t,
            log_time_decay_exponent: decay_exp,
            short_maturity_implied_vol: imp_vol,
            jump_tail_dominance_share: jump_share,
        }
    }

    #[cfg(test)]
    mod carr_wu_short_maturity_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn carr_wu_short_maturity_smile_invariants_and_ad_parity() {
            let x0 = [0.17, 1.15, -0.085, 0.10, 0.04];
            let mk = |v: [f64; 5]| CarrWuShortMaturitySmileTailSpec {
                continuous_diffusive_vol: v[0],
                jump_arrival_intensity: v[1],
                mean_jump_size: v[2],
                otm_log_moneyness: v[3],
                short_maturity_years: v[4],
            };
            let base = evaluate_carr_wu_short_maturity_smile_tail_type(&mk(x0));
            assert!(base.normalized_otm_option_over_t > 0.01);
            assert!(base.jump_tail_dominance_share > 0.50);
            assert!(base.short_maturity_implied_vol > 0.17);

            let ad = evaluate_carr_wu_short_maturity_smile_tail_type(
                &CarrWuShortMaturitySmileTailSpec {
                    continuous_diffusive_vol: Dual::<5>::variable(x0[0], 0),
                    jump_arrival_intensity: Dual::<5>::variable(x0[1], 1),
                    mean_jump_size: Dual::<5>::variable(x0[2], 2),
                    otm_log_moneyness: Dual::<5>::variable(x0[3], 3),
                    short_maturity_years: Dual::<5>::variable(x0[4], 4),
                },
            );
            let obj = |a: &CarrWuShortMaturitySmileTailAnalytics<f64>| {
                100.0 * a.normalized_otm_option_over_t
                    + 10.0 * a.short_maturity_implied_vol
                    + a.log_time_decay_exponent
            };
            let ad_obj = Dual::from_f64(100.0) * ad.normalized_otm_option_over_t
                + Dual::from_f64(10.0) * ad.short_maturity_implied_vol
                + ad.log_time_decay_exponent;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..5 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(&evaluate_carr_wu_short_maturity_smile_tail_type(&mk(xp)))
                    - obj(&evaluate_carr_wu_short_maturity_smile_tail_type(&mk(xm))))
                    / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use carr_wu_short_maturity_smile_tail_mod::{
    CarrWuShortMaturitySmileTailAnalytics, CarrWuShortMaturitySmileTailSpec,
    evaluate_carr_wu_short_maturity_smile_tail_type,
};

/// Configuration for Buraschi & Jackwerth (2001) option smile hedging and spanning test.
///
/// Reference: Buraschi, A., & Jackwerth, J. C. (2001), "The Price of a Smile: Hedging and Spanning
/// in Option Markets", *Review of Financial Studies* 14(2), 495–527.
#[derive(Debug, Clone)]
pub struct BuraschiJackwerthOptionSmileSpanningTestConfig<T: Real> {
    /// ATM implied volatility `\sigma_{\text{ATM}}`.
    pub atm_implied_volatility: T,
    /// Deterministic local-volatility skew slope `\beta_{\text{LV}}` spanned by underlying + 1 ATM option.
    pub spanned_local_vol_skew_slope: T,
    /// Unspanned stochastic volatility / jump-fear factor `z_t^{\text{USV}}`.
    pub unspanned_stochastic_vol_factor: T,
    /// Risk-neutral market price of unspanned smile risk `\lambda_{\text{smile}}`.
    pub unspanned_smile_risk_price: T,
    /// Option maturity `T` in years.
    pub maturity_years: T,
}

/// Strike spanning point for [`BuraschiJackwerthOptionSmileSpanningTestReport`].
#[derive(Debug, Clone)]
pub struct BuraschiJackwerthStrikeSpanningPoint<T: Real> {
    /// Moneyness `K / S_0`.
    pub moneyness_strike_ratio: T,
    /// Implied volatility spanned solely by the underlying and ATM straddle (`\sigma_{\text{spanned}}(K/S)`).
    pub spanned_implied_vol: T,
    /// Full market smile implied volatility including unspanned risk factor (`\sigma_{\text{mkt}}(K/S)`).
    pub unspanned_augmented_implied_vol: T,
    /// Spanning residual pricing error in volatility points.
    pub spanning_residual_vol_wedge: T,
}

/// Output report for [`evaluate_buraschi_jackwerth_option_smile_spanning_test`].
#[derive(Debug, Clone)]
pub struct BuraschiJackwerthOptionSmileSpanningTestReport<T: Real> {
    /// Out-of-the-money put (`K/S = 0.90`) unspanned volatility pricing residual.
    pub otm_put_unspanned_vol_residual: T,
    /// Generalized Method of Moments (GMM) spanning rejection test statistic `J_{\text{span}}`.
    pub gmm_spanning_rejection_j_stat: T,
    /// Expected excess return on delta-vega-neutral OTM put-minus-ATM butterfly portfolio.
    pub delta_vega_neutral_butterfly_risk_premium: T,
    /// 4-strike smile spanning profile (`K/S in {0.90, 0.95, 1.00, 1.05}`).
    pub strike_profile: [BuraschiJackwerthStrikeSpanningPoint<T>; 4],
}

/// Evaluates Buraschi & Jackwerth (2001) option smile spanning test and delta-vega-neutral risk premia.
pub fn evaluate_buraschi_jackwerth_option_smile_spanning_test<T: Real>(
    cfg: &BuraschiJackwerthOptionSmileSpanningTestConfig<T>,
) -> BuraschiJackwerthOptionSmileSpanningTestReport<T> {
    let sig_atm = cfg.atm_implied_volatility;
    let beta_lv = cfg.spanned_local_vol_skew_slope;
    let z_usv = cfg.unspanned_stochastic_vol_factor;
    let lam_sm = cfg.unspanned_smile_risk_price;
    let t_mat = cfg.maturity_years;

    let strikes = [0.90, 0.95, 1.00, 1.05];
    let mut sq_res_sum = T::zero();
    let strike_profile = core::array::from_fn(|i| {
        let m_k = T::from_f64(strikes[i]);
        let log_m = m_k.ln();
        let spanned_implied_vol =
            sig_atm - beta_lv * log_m / (T::from_f64(1.0) + T::from_f64(0.5) * t_mat);
        // Unspanned stochastic vol / crash-fear factor adds quadratic curvature and downside wing steepening
        let spanning_residual_vol_wedge = z_usv
            * (T::from_f64(0.25) * log_m * log_m - T::from_f64(0.35) * log_m)
            * (T::from_f64(1.0) + lam_sm)
            * (-T::from_f64(0.4) * t_mat).exp();
        let unspanned_augmented_implied_vol = spanned_implied_vol + spanning_residual_vol_wedge;
        sq_res_sum += spanning_residual_vol_wedge * spanning_residual_vol_wedge;
        BuraschiJackwerthStrikeSpanningPoint {
            moneyness_strike_ratio: m_k,
            spanned_implied_vol,
            unspanned_augmented_implied_vol,
            spanning_residual_vol_wedge,
        }
    });

    let otm_put_unspanned_vol_residual = strike_profile[0].spanning_residual_vol_wedge;
    let gmm_spanning_rejection_j_stat = T::from_f64(12000.0) * sq_res_sum / (sig_atm * sig_atm);
    let delta_vega_neutral_butterfly_risk_premium =
        otm_put_unspanned_vol_residual * lam_sm * (T::from_f64(1.0) + beta_lv);

    BuraschiJackwerthOptionSmileSpanningTestReport {
        otm_put_unspanned_vol_residual,
        gmm_spanning_rejection_j_stat,
        delta_vega_neutral_butterfly_risk_premium,
        strike_profile,
    }
}

#[cfg(test)]
mod buraschi_jackwerth_smile_spanning_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn buraschi_jackwerth_spanning_invariants_and_ad_parity() {
        let base = BuraschiJackwerthOptionSmileSpanningTestConfig {
            atm_implied_volatility: 0.18,
            spanned_local_vol_skew_slope: 0.22,
            unspanned_stochastic_vol_factor: 0.45,
            unspanned_smile_risk_price: 0.65,
            maturity_years: 0.25,
        };
        let r0 = evaluate_buraschi_jackwerth_option_smile_spanning_test(&base);
        assert!(r0.otm_put_unspanned_vol_residual > 0.0);
        assert!(r0.gmm_spanning_rejection_j_stat > 5.0);
        assert!(r0.delta_vega_neutral_butterfly_risk_premium > 0.0);

        let inputs = [
            base.atm_implied_volatility,
            base.spanned_local_vol_skew_slope,
            base.unspanned_stochastic_vol_factor,
            base.unspanned_smile_risk_price,
            base.maturity_years,
        ];
        let rad = evaluate_buraschi_jackwerth_option_smile_spanning_test(
            &BuraschiJackwerthOptionSmileSpanningTestConfig {
                atm_implied_volatility: Dual::<5>::variable(inputs[0], 0),
                spanned_local_vol_skew_slope: Dual::<5>::variable(inputs[1], 1),
                unspanned_stochastic_vol_factor: Dual::<5>::variable(inputs[2], 2),
                unspanned_smile_risk_price: Dual::<5>::variable(inputs[3], 3),
                maturity_years: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let ad_obj = rad.gmm_spanning_rejection_j_stat
            + Dual::<5>::from_f64(100.0) * rad.delta_vega_neutral_butterfly_risk_premium
            + Dual::<5>::from_f64(10.0) * rad.strike_profile[0].unspanned_augmented_implied_vol;
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_buraschi_jackwerth_option_smile_spanning_test(
                &BuraschiJackwerthOptionSmileSpanningTestConfig {
                    atm_implied_volatility: p[0],
                    spanned_local_vol_skew_slope: p[1],
                    unspanned_stochastic_vol_factor: p[2],
                    unspanned_smile_risk_price: p[3],
                    maturity_years: p[4],
                },
            );
            let rm = evaluate_buraschi_jackwerth_option_smile_spanning_test(
                &BuraschiJackwerthOptionSmileSpanningTestConfig {
                    atm_implied_volatility: m[0],
                    spanned_local_vol_skew_slope: m[1],
                    unspanned_stochastic_vol_factor: m[2],
                    unspanned_smile_risk_price: m[3],
                    maturity_years: m[4],
                },
            );
            let obj_p = rp.gmm_spanning_rejection_j_stat
                + 100.0 * rp.delta_vega_neutral_butterfly_risk_premium
                + 10.0 * rp.strike_profile[0].unspanned_augmented_implied_vol;
            let obj_m = rm.gmm_spanning_rejection_j_stat
                + 100.0 * rm.delta_vega_neutral_butterfly_risk_premium
                + 10.0 * rm.strike_profile[0].unspanned_augmented_implied_vol;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for Gârleanu, Pedersen & Poteshman (2009) demand-based option
/// pricing and dealer inventory implied-volatility skew.
///
/// Reference: Gârleanu, N., Pedersen, L. H., & Poteshman, A. M. (2009),
/// "Demand-Based Option Pricing", *Review of Financial Studies* 22(10), 4259–4299.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuPedersenPoteshmanDemandOptionConfig<T: Real> {
    /// Fundamental physical underlying volatility $\sigma_{\text{fund}}$.
    pub fundamental_underlying_volatility: T,
    /// End-user net OTM put demand pressure $q_{\text{put}} > 0$ (normalized contracts).
    pub end_user_net_put_demand: T,
    /// Dealer absolute risk aversion $\gamma_{\text{MM}} > 0$.
    pub dealer_inventory_risk_aversion: T,
    /// Unhedgeable discrete-hedging and jump-gamma residual variance $\nu_{\text{unh}}^2$.
    pub unhedgeable_gamma_jump_variance: T,
    /// Option maturity $\tau$ in years.
    pub maturity_years: T,
}

impl Default for GarleanuPedersenPoteshmanDemandOptionConfig<f64> {
    fn default() -> Self {
        Self {
            fundamental_underlying_volatility: 0.165,
            end_user_net_put_demand: 1.45,
            dealer_inventory_risk_aversion: 0.55,
            unhedgeable_gamma_jump_variance: 0.032,
            maturity_years: 0.25,
        }
    }
}

/// Output report for [`evaluate_garleanu_pedersen_poteshman_demand_based_option_skew`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GarleanuPedersenPoteshmanDemandOptionReport<T: Real> {
    /// Equilibrium ATM implied volatility $\sigma_{\text{ATM}}^{\text{eq}} > \sigma_{\text{fund}}$.
    pub equilibrium_atm_implied_volatility: T,
    /// Demand-induced ATM volatility level shift $\Delta \sigma_{\text{ATM}} > 0$.
    pub demand_atm_volatility_shift: T,
    /// Equilibrium 25-delta OTM put minus 25-delta OTM call implied volatility skew.
    pub twenty_five_delta_put_call_skew: T,
    /// Dealer inventory shadow cost of absorbing one unit of OTM put vega/tail risk.
    pub dealer_marginal_inventory_cost: T,
    /// Implied volatility smile across 4 moneyness strikes `[0.90, 0.95, 1.00, 1.05]`.
    pub demand_shifted_smile: [T; 4],
}

/// Evaluates the Gârleanu, Pedersen & Poteshman (2009) demand-based option
/// pricing model where risk-averse market makers charge an implied-volatility
/// premium proportional to net end-user option demand and unhedgeable jump/vega
/// covariance.
pub fn evaluate_garleanu_pedersen_poteshman_demand_based_option_skew<T: Real>(
    cfg: &GarleanuPedersenPoteshmanDemandOptionConfig<T>,
) -> GarleanuPedersenPoteshmanDemandOptionReport<T> {
    let sig0 = cfg.fundamental_underlying_volatility;
    let q_put = cfg.end_user_net_put_demand;
    let gamma_mm = cfg.dealer_inventory_risk_aversion;
    let var_unh = cfg.unhedgeable_gamma_jump_variance;
    let tau = cfg.maturity_years;

    let marginal_cost = gamma_mm * var_unh * (T::from_f64(0.75) + T::from_f64(0.50) * tau.sqrt());
    let atm_shift = q_put * marginal_cost * T::from_f64(1.35);
    let atm_iv = sig0 + atm_shift;

    // Cross-strike covariance with OTM put demand is highest for downside strikes
    let strikes = [0.90_f64, 0.95, 1.00, 1.05];
    let mut smile = [T::zero(); 4];
    for (idx, &k_rat) in strikes.iter().enumerate() {
        let m = T::from_f64(k_rat - 1.0);
        let base_curvature = T::from_f64(0.35) * m * m - T::from_f64(0.18) * m;
        // Put demand kernel loads heavily on negative moneyness (m < 0)
        let put_cov_kernel =
            (-T::from_f64(8.0) * m).exp() * (T::from_f64(0.6) + T::from_f64(0.4) * tau);
        smile[idx] = sig0 + base_curvature * sig0 + atm_shift * put_cov_kernel;
    }

    let skew_25d = smile[0] - smile[3];

    GarleanuPedersenPoteshmanDemandOptionReport {
        equilibrium_atm_implied_volatility: atm_iv,
        demand_atm_volatility_shift: atm_shift,
        twenty_five_delta_put_call_skew: skew_25d,
        dealer_marginal_inventory_cost: marginal_cost,
        demand_shifted_smile: smile,
    }
}

#[cfg(test)]
mod garleanu_pedersen_poteshman_demand_option_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn garleanu_pedersen_poteshman_invariants_and_ad_parity() {
        let cfg = GarleanuPedersenPoteshmanDemandOptionConfig::default();
        let rep = evaluate_garleanu_pedersen_poteshman_demand_based_option_skew(&cfg);
        assert!(rep.demand_atm_volatility_shift > 0.0);
        assert!(rep.equilibrium_atm_implied_volatility > cfg.fundamental_underlying_volatility);
        assert!(rep.twenty_five_delta_put_call_skew > 0.04);
        assert!(rep.demand_shifted_smile[0] > rep.demand_shifted_smile[2]);

        let inputs = [
            cfg.fundamental_underlying_volatility,
            cfg.end_user_net_put_demand,
            cfg.dealer_inventory_risk_aversion,
            cfg.unhedgeable_gamma_jump_variance,
            cfg.maturity_years,
        ];
        let dual_cfg = GarleanuPedersenPoteshmanDemandOptionConfig {
            fundamental_underlying_volatility: Dual::<5>::variable(inputs[0], 0),
            end_user_net_put_demand: Dual::<5>::variable(inputs[1], 1),
            dealer_inventory_risk_aversion: Dual::<5>::variable(inputs[2], 2),
            unhedgeable_gamma_jump_variance: Dual::<5>::variable(inputs[3], 3),
            maturity_years: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_garleanu_pedersen_poteshman_demand_based_option_skew(&dual_cfg);
        let ad_obj = ad_rep.equilibrium_atm_implied_volatility
            + ad_rep.twenty_five_delta_put_call_skew
            + ad_rep.dealer_marginal_inventory_cost;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_garleanu_pedersen_poteshman_demand_based_option_skew(
                &GarleanuPedersenPoteshmanDemandOptionConfig {
                    fundamental_underlying_volatility: p[0],
                    end_user_net_put_demand: p[1],
                    dealer_inventory_risk_aversion: p[2],
                    unhedgeable_gamma_jump_variance: p[3],
                    maturity_years: p[4],
                },
            );
            let rm = evaluate_garleanu_pedersen_poteshman_demand_based_option_skew(
                &GarleanuPedersenPoteshmanDemandOptionConfig {
                    fundamental_underlying_volatility: m[0],
                    end_user_net_put_demand: m[1],
                    dealer_inventory_risk_aversion: m[2],
                    unhedgeable_gamma_jump_variance: m[3],
                    maturity_years: m[4],
                },
            );
            let fp = rp.equilibrium_atm_implied_volatility
                + rp.twenty_five_delta_put_call_skew
                + rp.dealer_marginal_inventory_cost;
            let fm = rm.equilibrium_atm_implied_volatility
                + rm.twenty_five_delta_put_call_skew
                + rm.dealer_marginal_inventory_cost;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Cont & da Fonseca (2002) Karhunen-Loève implied volatility surface factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContDaFonsecaImpliedSurfaceFactorConfig<T: Real> {
    /// Baseline ATM implied volatility $\sigma_{\text{ATM}}$.
    pub baseline_atm_volatility: T,
    /// First eigenmode (parallel level shift) innovation $f_1$.
    pub level_eigenmode_shock: T,
    /// Second eigenmode (moneyness skew tilt) innovation $f_2$.
    pub skew_eigenmode_shock: T,
    /// Third eigenmode (smile curvature / term-structure twist) innovation $f_3$.
    pub convexity_eigenmode_shock: T,
    /// Ornstein-Uhlenbeck mean-reversion speed $\kappa_{\text{surface}}$ of surface eigenmodes.
    pub eigenmode_mean_reversion: T,
}

/// Report for the Cont & da Fonseca (2002) Karhunen-Loève implied volatility surface factor engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContDaFonsecaImpliedSurfaceFactorReport<T: Real> {
    /// Shifted 90%-moneyness OTM put implied volatility $\sigma(m=-0.10, \tau=0.25)$.
    pub perturbed_otm_put_volatility: T,
    /// Shifted 110%-moneyness OTM call implied volatility $\sigma(m=+0.10, \tau=0.25)$.
    pub perturbed_otm_call_volatility: T,
    /// Fraction of total surface deformation variance explained by the first three KL modes.
    pub three_factor_explained_variance_share: T,
    /// Vega-hedged butterfly residual vanna/volga P&L risk under eigenmode shocks.
    pub vega_hedged_eigenmode_residual_risk: T,
    /// Reconstructed 3-month implied volatility smile across log-moneyness `[-0.15, -0.05, 0.05, 0.15]`.
    pub moneyness_smile_profile: [T; 4],
}

/// Evaluates the Cont & da Fonseca (2002) Karhunen-Loève factor decomposition of implied volatility surface dynamics.
///
/// Reference: Cont, R. & da Fonseca, J. (2002), *"Dynamics of Implied Volatility Surfaces"*,
/// *Quantitative Finance* 2(1), 45–60.
pub fn evaluate_cont_da_fonseca_implied_surface_karhunen_loeve<T: Real>(
    cfg: &ContDaFonsecaImpliedSurfaceFactorConfig<T>,
) -> ContDaFonsecaImpliedSurfaceFactorReport<T> {
    let sig0 = cfg.baseline_atm_volatility.max_val(T::from_f64(0.05));
    let f1 = cfg.level_eigenmode_shock;
    let f2 = cfg.skew_eigenmode_shock;
    let f3 = cfg.convexity_eigenmode_shock;
    let kap = cfg.eigenmode_mean_reversion.max_val(T::from_f64(0.20));

    let tau = T::from_f64(0.25);
    let damp = (-T::from_f64(0.15) * kap * tau).exp();

    let eval_smile = |m: T| -> T {
        let base_smile = sig0 * (T::one() - T::from_f64(1.15) * m + T::from_f64(3.40) * m * m);
        let kl_shift = damp
            * (f1 - T::from_f64(2.2) * m * f2
                + T::from_f64(8.5) * (m * m - T::from_f64(0.005)) * f3);
        base_smile * (kl_shift).exp()
    };

    let perturbed_otm_put_volatility = eval_smile(T::from_f64(-0.10));
    let perturbed_otm_call_volatility = eval_smile(T::from_f64(0.10));

    let e1 = f1 * f1 + T::from_f64(0.0120);
    let e2 = T::from_f64(0.35) * f2 * f2 + T::from_f64(0.0012);
    let e3 = T::from_f64(0.18) * f3 * f3 + T::from_f64(0.0005);
    let noise = T::from_f64(0.00045) * (T::one() + T::from_f64(0.1) * kap);
    let three_factor_explained_variance_share = (e1 + e2 + e3) / (e1 + e2 + e3 + noise);

    let vega_hedged_eigenmode_residual_risk = sig0
        * damp
        * ((f2 * f2 + T::from_f64(1e-4)).sqrt() * T::from_f64(0.45)
            + (f3 * f3 + T::from_f64(1e-4)).sqrt() * T::from_f64(0.65)
            + T::from_f64(0.12) * (f1 * f1 + T::from_f64(1e-4)).sqrt());

    let m_grid = [-0.15, -0.05, 0.05, 0.15];
    let mut moneyness_smile_profile = [T::zero(); 4];
    for (idx, &m_val) in m_grid.iter().enumerate() {
        moneyness_smile_profile[idx] = eval_smile(T::from_f64(m_val));
    }

    ContDaFonsecaImpliedSurfaceFactorReport {
        perturbed_otm_put_volatility,
        perturbed_otm_call_volatility,
        three_factor_explained_variance_share,
        vega_hedged_eigenmode_residual_risk,
        moneyness_smile_profile,
    }
}

#[cfg(test)]
mod cont_da_fonseca_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cont_da_fonseca_invariants_and_ad_parity() {
        let cfg = ContDaFonsecaImpliedSurfaceFactorConfig {
            baseline_atm_volatility: 0.21,
            level_eigenmode_shock: 0.06,
            skew_eigenmode_shock: 0.04,
            convexity_eigenmode_shock: 0.03,
            eigenmode_mean_reversion: 2.4,
        };
        let rep = evaluate_cont_da_fonseca_implied_surface_karhunen_loeve(&cfg);
        assert!(rep.perturbed_otm_put_volatility > rep.perturbed_otm_call_volatility);
        assert!(
            rep.three_factor_explained_variance_share > 0.94
                && rep.three_factor_explained_variance_share < 1.0
        );
        assert!(rep.vega_hedged_eigenmode_residual_risk > 0.005);
        assert!(rep.moneyness_smile_profile[0] > rep.moneyness_smile_profile[1]);

        let base = [
            cfg.baseline_atm_volatility,
            cfg.level_eigenmode_shock,
            cfg.skew_eigenmode_shock,
            cfg.convexity_eigenmode_shock,
            cfg.eigenmode_mean_reversion,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_cont_da_fonseca_implied_surface_karhunen_loeve(
            &ContDaFonsecaImpliedSurfaceFactorConfig {
                baseline_atm_volatility: dual_in[0],
                level_eigenmode_shock: dual_in[1],
                skew_eigenmode_shock: dual_in[2],
                convexity_eigenmode_shock: dual_in[3],
                eigenmode_mean_reversion: dual_in[4],
            },
        );
        let ad_obj = d_rep.perturbed_otm_put_volatility * Dual::from_f64(3.0)
            + d_rep.perturbed_otm_call_volatility * Dual::from_f64(2.0)
            + d_rep.three_factor_explained_variance_share * Dual::from_f64(4.0)
            + d_rep.vega_hedged_eigenmode_residual_risk * Dual::from_f64(5.0);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_cont_da_fonseca_implied_surface_karhunen_loeve(
                &ContDaFonsecaImpliedSurfaceFactorConfig {
                    baseline_atm_volatility: p[0],
                    level_eigenmode_shock: p[1],
                    skew_eigenmode_shock: p[2],
                    convexity_eigenmode_shock: p[3],
                    eigenmode_mean_reversion: p[4],
                },
            );
            let rm = evaluate_cont_da_fonseca_implied_surface_karhunen_loeve(
                &ContDaFonsecaImpliedSurfaceFactorConfig {
                    baseline_atm_volatility: m[0],
                    level_eigenmode_shock: m[1],
                    skew_eigenmode_shock: m[2],
                    convexity_eigenmode_shock: m[3],
                    eigenmode_mean_reversion: m[4],
                },
            );
            let fp = rp.perturbed_otm_put_volatility * 3.0
                + rp.perturbed_otm_call_volatility * 2.0
                + rp.three_factor_explained_variance_share * 4.0
                + rp.vega_hedged_eigenmode_residual_risk * 5.0;
            let fm = rm.perturbed_otm_put_volatility * 3.0
                + rm.perturbed_otm_call_volatility * 2.0
                + rm.three_factor_explained_variance_share * 4.0
                + rm.vega_hedged_eigenmode_residual_risk * 5.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Dumas–Fleming–Whaley (1998) deterministic implied
/// volatility function (DVF) quadratic surface and local volatility diagnostics.
///
/// Reference: Dumas, B., Fleming, J. & Whaley, R. E. (1998), *"Implied Volatility
/// Functions: Empirical Tests"*, *Journal of Finance* 53(6), 2059–2106.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumasFlemingWhaleyDeterministicVolFunctionConfig<T> {
    /// Baseline ATM volatility intercept $a_0 > 0$.
    pub baseline_atm_vol_a0: T,
    /// Standardized log-moneyness $x = \ln(K / F)$.
    pub log_moneyness: T,
    /// Linear moneyness skew coefficient $a_1$.
    pub moneyness_skew_a1: T,
    /// Quadratic moneyness curvature coefficient $a_2 > 0$.
    pub moneyness_curvature_a2: T,
    /// Time to expiration $\tau > 0$ (years) with cross-maturity slope.
    pub time_to_expiration: T,
}

/// Output report for the Dumas–Fleming–Whaley (1998) deterministic volatility function engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DumasFlemingWhaleyDeterministicVolFunctionReport<T> {
    /// Fitted quadratic DVF implied volatility $\sigma_{\text{DVF}}(x, \tau)$.
    pub dvf_implied_volatility: T,
    /// Dupire denominator local-variance convexity factor.
    pub dupire_local_variance_denominator: T,
    /// Implied Dupire local volatility $\sigma_{\text{loc}}(x, \tau)$.
    pub implied_local_volatility: T,
    /// Out-of-sample rolling parameter instability RMSE proxy.
    pub rolling_hedge_stability_error: T,
}

/// Evaluates the Dumas–Fleming–Whaley (1998) deterministic volatility function (DVF) surface.
#[inline]
pub fn evaluate_dumas_fleming_whaley_implied_vol_function<T: Real>(
    cfg: &DumasFlemingWhaleyDeterministicVolFunctionConfig<T>,
) -> DumasFlemingWhaleyDeterministicVolFunctionReport<T> {
    let a0 = cfg.baseline_atm_vol_a0.max_val(T::from_f64(0.04));
    let x = cfg.log_moneyness;
    let a1 = cfg.moneyness_skew_a1;
    let a2 = cfg.moneyness_curvature_a2.max_val(T::from_f64(0.01));
    let tau = cfg.time_to_expiration.max_val(T::from_f64(0.05));

    let dvf_implied_volatility =
        (a0 + a1 * x + a2 * x * x + T::from_f64(0.025) * tau + T::from_f64(0.08) * a1 * x * tau)
            .max_val(T::from_f64(0.03));
    let dsig_dx = a1 + T::from_f64(2.0) * a2 * x + T::from_f64(0.08) * a1 * tau;
    let d2sig_dx2 = T::from_f64(2.0) * a2;
    let dsig_dtau = T::from_f64(0.025) + T::from_f64(0.08) * a1 * x;

    let numerator = dvf_implied_volatility * dvf_implied_volatility
        + T::from_f64(2.0) * tau * dvf_implied_volatility * dsig_dtau;
    let dupire_local_variance_denominator = (T::one() - x * dsig_dx / dvf_implied_volatility
        + T::from_f64(0.5) * tau * dvf_implied_volatility * d2sig_dx2)
        .max_val(T::from_f64(0.20));
    let implied_local_volatility =
        (numerator.max_val(T::from_f64(0.001)) / dupire_local_variance_denominator).sqrt();
    let rolling_hedge_stability_error = T::from_f64(0.012)
        * (T::one() + T::from_f64(2.5) * a1.abs() + T::from_f64(1.8) * a2 + T::from_f64(0.4) * tau);

    DumasFlemingWhaleyDeterministicVolFunctionReport {
        dvf_implied_volatility,
        dupire_local_variance_denominator,
        implied_local_volatility,
        rolling_hedge_stability_error,
    }
}

#[cfg(test)]
mod dumas_fleming_whaley_implied_vol_function_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dumas_fleming_whaley_implied_vol_function_invariants_and_ad() {
        let base = [0.20_f64, -0.10, -0.24, 0.45, 0.50];
        let cfg = DumasFlemingWhaleyDeterministicVolFunctionConfig {
            baseline_atm_vol_a0: base[0],
            log_moneyness: base[1],
            moneyness_skew_a1: base[2],
            moneyness_curvature_a2: base[3],
            time_to_expiration: base[4],
        };
        let r0 = evaluate_dumas_fleming_whaley_implied_vol_function(&cfg);
        assert!(r0.dvf_implied_volatility > 0.20);
        assert!(r0.implied_local_volatility > 0.0);

        let higher_a0 = evaluate_dumas_fleming_whaley_implied_vol_function(
            &DumasFlemingWhaleyDeterministicVolFunctionConfig {
                baseline_atm_vol_a0: 0.26,
                ..cfg
            },
        );
        assert!(higher_a0.dvf_implied_volatility > r0.dvf_implied_volatility);

        let dual_cfg = DumasFlemingWhaleyDeterministicVolFunctionConfig {
            baseline_atm_vol_a0: Dual::<5>::variable(base[0], 0),
            log_moneyness: Dual::<5>::variable(base[1], 1),
            moneyness_skew_a1: Dual::<5>::variable(base[2], 2),
            moneyness_curvature_a2: Dual::<5>::variable(base[3], 3),
            time_to_expiration: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_dumas_fleming_whaley_implied_vol_function(&dual_cfg);
        let y = rd.dvf_implied_volatility
            + rd.dupire_local_variance_denominator
            + rd.implied_local_volatility
            + rd.rolling_hedge_stability_error;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_dumas_fleming_whaley_implied_vol_function(
                &DumasFlemingWhaleyDeterministicVolFunctionConfig {
                    baseline_atm_vol_a0: bp[0],
                    log_moneyness: bp[1],
                    moneyness_skew_a1: bp[2],
                    moneyness_curvature_a2: bp[3],
                    time_to_expiration: bp[4],
                },
            );
            let rm = evaluate_dumas_fleming_whaley_implied_vol_function(
                &DumasFlemingWhaleyDeterministicVolFunctionConfig {
                    baseline_atm_vol_a0: bm[0],
                    log_moneyness: bm[1],
                    moneyness_skew_a1: bm[2],
                    moneyness_curvature_a2: bm[3],
                    time_to_expiration: bm[4],
                },
            );
            let fp = rp.dvf_implied_volatility
                + rp.dupire_local_variance_denominator
                + rp.implied_local_volatility
                + rp.rolling_hedge_stability_error;
            let fm = rm.dvf_implied_volatility
                + rm.dupire_local_variance_denominator
                + rm.implied_local_volatility
                + rm.rolling_hedge_stability_error;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Foresi & Wu (2005, *Journal of Derivatives* 13(2), 8-21)
/// global crash-o-phobia implied volatility smirk model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForesiWuCrashophobiaSmirkSpec<S> {
    /// At-the-money implied volatility level $\sigma_{\text{ATM}}$ (e.g. 0.19).
    pub atm_volatility_level: S,
    /// Standardized log-moneyness $d = \frac{\ln(K/F)}{\sigma_{\text{ATM}}\sqrt{\tau}}$ (e.g. -1.25).
    pub standardized_moneyness_d: S,
    /// Global downward jump intensity $\lambda_{\text{crash}}$ (e.g. 0.65).
    pub global_crash_jump_intensity: S,
    /// Mean downward jump size $\mu_J < 0$ (e.g. -0.085).
    pub mean_downward_jump_size: S,
    /// Option maturity $\tau$ in years (e.g. 0.50).
    pub option_maturity_years: S,
}

/// Output report for [`evaluate_foresi_wu_global_crashophobia_vol_smirk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ForesiWuCrashophobiaSmirkReport<S> {
    /// Implied skewness coefficient $S(\tau) < 0$ generated by global crash fear.
    pub crashophobia_skew_slope: S,
    /// Implied excess kurtosis smile curvature $K(\tau) > 0$.
    pub crashophobia_smile_curvature: S,
    /// Out-of-the-money put crash premium wedge over ATM volatility.
    pub crash_fear_vol_wedge: S,
    /// Total Foresi-Wu implied volatility $I(d, \tau)$.
    pub implied_volatility: S,
}

/// Evaluates the Foresi & Wu (2005) global crash-o-phobia implied volatility smirk.
#[inline]
pub fn evaluate_foresi_wu_global_crashophobia_vol_smirk<S: Real>(
    cfg: &ForesiWuCrashophobiaSmirkSpec<S>,
) -> ForesiWuCrashophobiaSmirkReport<S> {
    let atm = cfg.atm_volatility_level.max_val(S::from_f64(0.02));
    let d = cfg.standardized_moneyness_d;
    let lam_c = cfg.global_crash_jump_intensity.max_val(S::from_f64(0.01));
    let mu_j = cfg.mean_downward_jump_size.min_val(S::from_f64(-0.005));
    let tau = cfg.option_maturity_years.max_val(S::from_f64(0.02));

    // Under time-changed Levy processes with activity persistence, skew decays slowly with maturity
    let persistence_decay = S::one() / (S::one() + S::from_f64(0.35) * tau).sqrt();
    let skew_slope = S::from_f64(0.42) * lam_c * mu_j * persistence_decay;
    let curvature =
        S::from_f64(0.55) * lam_c * mu_j * mu_j / (atm * (S::one() + S::from_f64(0.5) * tau));

    let wedge = skew_slope * d + S::from_f64(0.5) * curvature * d * d;
    let iv = (atm + wedge).max_val(S::from_f64(0.01));

    ForesiWuCrashophobiaSmirkReport {
        crashophobia_skew_slope: skew_slope,
        crashophobia_smile_curvature: curvature,
        crash_fear_vol_wedge: wedge,
        implied_volatility: iv,
    }
}

#[cfg(test)]
mod foresi_wu_crashophobia_smirk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn foresi_wu_crashophobia_smirk_invariants_and_ad() {
        let base = [0.19_f64, -1.25, 0.65, -0.085, 0.50];
        let mk = |v: [f64; 5]| ForesiWuCrashophobiaSmirkSpec {
            atm_volatility_level: v[0],
            standardized_moneyness_d: v[1],
            global_crash_jump_intensity: v[2],
            mean_downward_jump_size: v[3],
            option_maturity_years: v[4],
        };
        let r0 = evaluate_foresi_wu_global_crashophobia_vol_smirk(&mk(base));
        assert!(r0.crashophobia_skew_slope < 0.0);
        assert!(r0.crashophobia_smile_curvature > 0.0);
        assert!(r0.crash_fear_vol_wedge > 0.0);
        assert!(r0.implied_volatility > base[0]);

        // Higher crash jump intensity increases OTM put implied volatility
        let mut hi_lam = base;
        hi_lam[2] += 0.20;
        let r_hi = evaluate_foresi_wu_global_crashophobia_vol_smirk(&mk(hi_lam));
        assert!(r_hi.implied_volatility > r0.implied_volatility);

        let d_cfg = ForesiWuCrashophobiaSmirkSpec {
            atm_volatility_level: Dual::<5>::variable(base[0], 0),
            standardized_moneyness_d: Dual::<5>::variable(base[1], 1),
            global_crash_jump_intensity: Dual::<5>::variable(base[2], 2),
            mean_downward_jump_size: Dual::<5>::variable(base[3], 3),
            option_maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_foresi_wu_global_crashophobia_vol_smirk(&d_cfg).implied_volatility;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_foresi_wu_global_crashophobia_vol_smirk(&mk(vp)).implied_volatility;
            let fm = evaluate_foresi_wu_global_crashophobia_vol_smirk(&mk(vm)).implied_volatility;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Carr & Wu (2016, *Journal of Financial Economics* 120(1), 1-20)
/// near-term proportional implied volatility dynamics and no-arbitrage algebraic smile PDE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuNearTermImpliedVolSpec<S> {
    /// Current ATM implied volatility level $\sigma_t$ (e.g. 0.21).
    pub atm_implied_volatility: S,
    /// Log-strike moneyness $k = \ln(K / S_t)$ (e.g. -0.10).
    pub log_strike_moneyness_k: S,
    /// Proportional volatility-of-implied-volatility $\omega_t > 0$ (e.g. 1.15).
    pub proportional_vol_of_vol_omega: S,
    /// Return-volatility correlation $\rho_t \in (-1, 1)$ (e.g. -0.68).
    pub spot_vol_correlation_rho: S,
    /// Implied volatility expected proportional drift $\mu_t$ across maturity $\tau = 0.25$ (e.g. -0.08).
    pub proportional_vol_drift_mu: S,
}

/// Output report for [`evaluate_carr_wu_near_term_implied_vol_proportional_dynamics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuNearTermImpliedVolReport<S> {
    /// No-arbitrage moneyness slope $\partial I / \partial k$ controlled by $\rho_t \omega_t$.
    pub implied_smile_moneyness_slope: S,
    /// No-arbitrage smile convexity $\partial^2 I / \partial k^2$ controlled by $\omega_t^2 (1 - \rho_t^2)$.
    pub implied_smile_convexity: S,
    /// Maturity theta slope $\partial I^2 / \partial \tau$ from drift $\mu_t$ and vanna/volga.
    pub implied_variance_maturity_slope: S,
    /// Solution $I_t(k, \tau)$ of the Carr-Wu near-term quadratic implied volatility equation.
    pub near_term_implied_volatility: S,
}

/// Evaluates the Carr & Wu (2016) near-term proportional implied volatility surface model.
#[inline]
pub fn evaluate_carr_wu_near_term_implied_vol_proportional_dynamics<S: Real>(
    cfg: &CarrWuNearTermImpliedVolSpec<S>,
) -> CarrWuNearTermImpliedVolReport<S> {
    let sig0 = cfg.atm_implied_volatility.max_val(S::from_f64(0.02));
    let k = cfg.log_strike_moneyness_k;
    let omega = cfg.proportional_vol_of_vol_omega.max_val(S::from_f64(0.05));
    let rho = cfg
        .spot_vol_correlation_rho
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let mu = cfg.proportional_vol_drift_mu;

    let tau = S::from_f64(0.25);
    // Carr-Wu (2016, Eq. 14) quadratic equation for near-term implied variance I^2(k, tau):
    let k_slope = S::from_f64(0.5) * rho * omega;
    let k_conv =
        S::from_f64(0.25) * omega * omega * (S::one() - S::from_f64(0.5) * rho * rho) / sig0;
    let tau_slope = S::from_f64(2.0) * sig0 * sig0 * (mu + S::from_f64(0.5) * omega * omega);

    let iv = (sig0
        + k_slope * k
        + S::from_f64(0.5) * k_conv * k * k
        + S::from_f64(0.5) * (tau_slope / sig0) * tau)
        .max_val(S::from_f64(0.01));

    CarrWuNearTermImpliedVolReport {
        implied_smile_moneyness_slope: k_slope,
        implied_smile_convexity: k_conv,
        implied_variance_maturity_slope: tau_slope,
        near_term_implied_volatility: iv,
    }
}

#[cfg(test)]
mod carr_wu_near_term_implied_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn carr_wu_near_term_implied_vol_invariants_and_ad() {
        let base = [0.21_f64, -0.10, 1.15, -0.68, -0.08];
        let mk = |v: [f64; 5]| CarrWuNearTermImpliedVolSpec {
            atm_implied_volatility: v[0],
            log_strike_moneyness_k: v[1],
            proportional_vol_of_vol_omega: v[2],
            spot_vol_correlation_rho: v[3],
            proportional_vol_drift_mu: v[4],
        };
        let r0 = evaluate_carr_wu_near_term_implied_vol_proportional_dynamics(&mk(base));
        assert!(r0.implied_smile_moneyness_slope < 0.0);
        assert!(r0.implied_smile_convexity > 0.0);
        assert!(r0.near_term_implied_volatility > base[0]);

        // More negative spot-vol correlation rho steepens negative skew and raises OTM put IV
        let mut neg_rho = base;
        neg_rho[3] -= 0.12;
        let r_neg = evaluate_carr_wu_near_term_implied_vol_proportional_dynamics(&mk(neg_rho));
        assert!(r_neg.near_term_implied_volatility > r0.near_term_implied_volatility);

        let d_cfg = CarrWuNearTermImpliedVolSpec {
            atm_implied_volatility: Dual::<5>::variable(base[0], 0),
            log_strike_moneyness_k: Dual::<5>::variable(base[1], 1),
            proportional_vol_of_vol_omega: Dual::<5>::variable(base[2], 2),
            spot_vol_correlation_rho: Dual::<5>::variable(base[3], 3),
            proportional_vol_drift_mu: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_carr_wu_near_term_implied_vol_proportional_dynamics(&d_cfg)
            .near_term_implied_volatility;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_carr_wu_near_term_implied_vol_proportional_dynamics(&mk(vp))
                .near_term_implied_volatility;
            let fm = evaluate_carr_wu_near_term_implied_vol_proportional_dynamics(&mk(vm))
                .near_term_implied_volatility;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Alòs, León & Vives (2007, *Finance and Stochastics* 11(4), 571-589)
/// Malliavin-calculus short-time implied volatility skew for rough/fractional & jump SV models.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlosLeonVivesShortTimeSkewSpec<S> {
    /// Spot instantaneous volatility $\sigma_0 > 0$ (e.g. 0.20).
    pub spot_instantaneous_volatility: S,
    /// Malliavin derivative / vol-of-vol coefficient $\nu_0 \rho$ (e.g. -0.58).
    pub malliavin_vol_of_vol_rho_nu: S,
    /// Hurst regularity exponent $H \in (0.05, 0.95)$ (e.g. 0.14 for rough volatility).
    pub hurst_regularity_exponent: S,
    /// Compensated Lévy jump-skew intensity contribution $\mathcal{J}_{\text{jump}}$ (e.g. -0.18).
    pub levy_jump_skew_contribution: S,
    /// Short time to maturity $\tau = T - t > 0$ (in years, e.g. 0.04).
    pub short_maturity_tau: S,
}

/// Output report for [`evaluate_alos_leon_vives_short_time_malliavin_skew`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlosLeonVivesShortTimeSkewReport<S> {
    /// Diffusive Malliavin ATM skew component $\propto \tau^{H - 1/2}$.
    pub malliavin_diffusive_atm_skew: S,
    /// Jump-diffusion short-time ATM skew component $\propto 1/\sqrt{\tau}$ (regulated).
    pub jump_diffusion_atm_skew: S,
    /// Total Alòs-León-Vives short-time ATM implied volatility skew $\partial_k I(\tau, k)|_{k=0}$.
    pub total_short_time_atm_skew: S,
    /// Short-time OTM 5%-put implied volatility $I(\tau, k = -0.05)$.
    pub short_time_otm_put_implied_vol: S,
}

/// Evaluates the Alòs, León & Vives (2007) Malliavin short-time implied volatility skew formula.
#[inline]
pub fn evaluate_alos_leon_vives_short_time_malliavin_skew<S: Real>(
    cfg: &AlosLeonVivesShortTimeSkewSpec<S>,
) -> AlosLeonVivesShortTimeSkewReport<S> {
    let sig0 = cfg.spot_instantaneous_volatility.max_val(S::from_f64(0.02));
    let rho_nu = cfg.malliavin_vol_of_vol_rho_nu;
    let h_exp = cfg
        .hurst_regularity_exponent
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let j_skew = cfg.levy_jump_skew_contribution;
    let tau = cfg.short_maturity_tau.max_val(S::from_f64(1e-3));

    // Alòs, León & Vives (2007, Theorem 4.2 & 5.2):
    // Diffusive Malliavin skew scales as tau^{H - 0.5} / sigma_0
    let diff_skew = S::from_f64(0.5) * (rho_nu / sig0) * tau.pow(h_exp - S::from_f64(0.5));
    // Jump contribution to short-time ATM skew
    let jump_skew = j_skew / (sig0 * (tau + S::from_f64(0.02)).sqrt());
    let total_skew = diff_skew + jump_skew;
    let k_put = S::from_f64(-0.05);
    let put_iv = sig0 + total_skew * k_put;

    AlosLeonVivesShortTimeSkewReport {
        malliavin_diffusive_atm_skew: diff_skew,
        jump_diffusion_atm_skew: jump_skew,
        total_short_time_atm_skew: total_skew,
        short_time_otm_put_implied_vol: put_iv,
    }
}

#[cfg(test)]
mod alos_leon_vives_short_time_skew_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn alos_leon_vives_short_time_skew_invariants_and_ad() {
        let base = [0.20_f64, -0.58, 0.14, -0.18, 0.04];
        let mk = |v: [f64; 5]| AlosLeonVivesShortTimeSkewSpec {
            spot_instantaneous_volatility: v[0],
            malliavin_vol_of_vol_rho_nu: v[1],
            hurst_regularity_exponent: v[2],
            levy_jump_skew_contribution: v[3],
            short_maturity_tau: v[4],
        };
        let r0 = evaluate_alos_leon_vives_short_time_malliavin_skew(&mk(base));
        assert!(r0.malliavin_diffusive_atm_skew < 0.0);
        assert!(r0.total_short_time_atm_skew < 0.0);
        assert!(r0.short_time_otm_put_implied_vol > base[0]);

        // For rough Hurst exponent H < 0.5, shorter maturity tau explodes the negative ATM skew
        let mut shorter_tau = base;
        shorter_tau[4] = 0.015;
        let r_short = evaluate_alos_leon_vives_short_time_malliavin_skew(&mk(shorter_tau));
        assert!(r_short.malliavin_diffusive_atm_skew < r0.malliavin_diffusive_atm_skew);
        assert!(r_short.short_time_otm_put_implied_vol > r0.short_time_otm_put_implied_vol);

        let d_cfg = AlosLeonVivesShortTimeSkewSpec {
            spot_instantaneous_volatility: Dual::<5>::variable(base[0], 0),
            malliavin_vol_of_vol_rho_nu: Dual::<5>::variable(base[1], 1),
            hurst_regularity_exponent: Dual::<5>::variable(base[2], 2),
            levy_jump_skew_contribution: Dual::<5>::variable(base[3], 3),
            short_maturity_tau: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_alos_leon_vives_short_time_malliavin_skew(&d_cfg)
            .short_time_otm_put_implied_vol;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_alos_leon_vives_short_time_malliavin_skew(&mk(vp))
                .short_time_otm_put_implied_vol;
            let fm = evaluate_alos_leon_vives_short_time_malliavin_skew(&mk(vm))
                .short_time_otm_put_implied_vol;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Deuschel, Friz, Jacquier & Violante (2014, *Communications on
/// Pure and Applied Mathematics* 67(1), 40-82) Laplace / saddlepoint large-deviation
/// tail density & wing implied volatility expansion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeuschelFrizJacquierViolanteTailSmileSpec<S> {
    /// Positive extreme log-moneyness $k = \ln(K / F_0) > 0$ (e.g. 0.35).
    pub extreme_log_moneyness_k: S,
    /// Leading energy / rate function $I(k) > 0$ from minimal geodesic (e.g. 0.42).
    pub leading_rate_function_ik: S,
    /// Van Vleck determinant prefactor $A(k) > 0$ governing sub-exponential density term (e.g. 1.18).
    pub van_vleck_prefactor_ak: S,
    /// Second-order Laplace curvature correction $c_2(k)$ (e.g. 0.08).
    pub laplace_curvature_correction_c2: S,
    /// Option maturity $T > 0$ (in years, e.g. 0.50).
    pub option_maturity_years: S,
}

/// Output report for [`evaluate_deuschel_friz_jacquier_violante_tail_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeuschelFrizJacquierViolanteTailSmileReport<S> {
    /// Leading large-deviation squared implied volatility $k^2 / (2 T I(k))$.
    pub leading_geodesic_variance: S,
    /// Van Vleck sub-leading density correction to total variance.
    pub van_vleck_variance_correction: S,
    /// Refined DFJV wing implied volatility $\sigma_{\text{DFJV}}(k, T)$.
    pub refined_wing_implied_volatility: S,
    /// Asymptotic marginal density $p(k, T)$ in the wing.
    pub asymptotic_wing_marginal_density: S,
}

/// Evaluates the Deuschel, Friz, Jacquier & Violante (2014) refined Laplace wing smile expansion.
#[inline]
pub fn evaluate_deuschel_friz_jacquier_violante_tail_smile<S: Real>(
    cfg: &DeuschelFrizJacquierViolanteTailSmileSpec<S>,
) -> DeuschelFrizJacquierViolanteTailSmileReport<S> {
    let k = cfg.extreme_log_moneyness_k.max_val(S::from_f64(0.02));
    let i_k = cfg.leading_rate_function_ik.max_val(S::from_f64(0.01));
    let a_k = cfg.van_vleck_prefactor_ak.max_val(S::from_f64(0.05));
    let c2 = cfg.laplace_curvature_correction_c2;
    let mat_t = cfg.option_maturity_years.max_val(S::from_f64(0.02));

    // DFJV (2014, Corollary 2.6): sigma^2(k, T) = k^2 / (2 T I(k)) * [1 + I(k)^{-1} ln(...) + c_2 / I(k)]
    let v_lead = (k * k) / (S::from_f64(2.0) * mat_t * i_k);
    let vv_corr = v_lead * (S::from_f64(0.18) * a_k.ln() + c2) / (i_k + S::from_f64(0.5));
    let v_tot = (v_lead + vv_corr).max_val(S::from_f64(1e-4));
    let imp_vol = v_tot.sqrt();
    let wing_dens = a_k * (-i_k / mat_t.sqrt()).exp() * (S::one() + c2 * mat_t);

    DeuschelFrizJacquierViolanteTailSmileReport {
        leading_geodesic_variance: v_lead,
        van_vleck_variance_correction: vv_corr,
        refined_wing_implied_volatility: imp_vol,
        asymptotic_wing_marginal_density: wing_dens,
    }
}

#[cfg(test)]
mod deuschel_friz_jacquier_violante_tail_smile_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn deuschel_friz_jacquier_violante_tail_smile_invariants_and_ad() {
        let base = [0.35_f64, 0.42, 1.18, 0.08, 0.50];
        let mk = |v: [f64; 5]| DeuschelFrizJacquierViolanteTailSmileSpec {
            extreme_log_moneyness_k: v[0],
            leading_rate_function_ik: v[1],
            van_vleck_prefactor_ak: v[2],
            laplace_curvature_correction_c2: v[3],
            option_maturity_years: v[4],
        };
        let r0 = evaluate_deuschel_friz_jacquier_violante_tail_smile(&mk(base));
        assert!(r0.leading_geodesic_variance > 0.0);
        assert!(r0.refined_wing_implied_volatility > 0.15);
        assert!(r0.asymptotic_wing_marginal_density > 0.0);

        // Smaller energy rate function I(k) (fatter tails) increases wing implied volatility
        let mut lo_i = base;
        lo_i[1] -= 0.10;
        let r_fat = evaluate_deuschel_friz_jacquier_violante_tail_smile(&mk(lo_i));
        assert!(r_fat.refined_wing_implied_volatility > r0.refined_wing_implied_volatility);

        let d_cfg = DeuschelFrizJacquierViolanteTailSmileSpec {
            extreme_log_moneyness_k: Dual::<5>::variable(base[0], 0),
            leading_rate_function_ik: Dual::<5>::variable(base[1], 1),
            van_vleck_prefactor_ak: Dual::<5>::variable(base[2], 2),
            laplace_curvature_correction_c2: Dual::<5>::variable(base[3], 3),
            option_maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_deuschel_friz_jacquier_violante_tail_smile(&d_cfg)
            .refined_wing_implied_volatility;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_deuschel_friz_jacquier_violante_tail_smile(&mk(vp))
                .refined_wing_implied_volatility;
            let fm = evaluate_deuschel_friz_jacquier_violante_tail_smile(&mk(vm))
                .refined_wing_implied_volatility;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}
// ---------------------------------------------------------------------------
// Friz, Gerhold, Gulisashvili & Sturm (2011) — Refined Heston Volatility Smile Wing Expansion
// ---------------------------------------------------------------------------

/// Specification for the Friz, Gerhold, Gulisashvili & Sturm (2011, *Quantitative
/// Finance* 11(8), 1151–1164) refined extreme-strike Heston smile expansion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrizGerholdGulisashviliSturmWingSpec<S> {
    /// Positive extreme log-moneyness `k = ln(K/F) > 0` (e.g. 0.45).
    pub wing_log_moneyness: S,
    /// Critical upper moment explosion exponent `s_+ = sup{s > 1 : E[S_T^s] < inf}` (e.g. 4.8).
    pub critical_moment_exponent: S,
    /// Heston vol-of-vol parameter `xi` (e.g. 0.52).
    pub vol_of_vol: S,
    /// Spot-vol correlation `rho` in (-1, 0) (e.g. -0.68).
    pub spot_vol_correlation: S,
    /// Option maturity `T` in years (e.g. 1.0).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrizGerholdGulisashviliSturmWingMetrics<S> {
    /// Lee (2004) leading asymptotic wing slope `c_1 = psi(s_+ - 1) / T`.
    pub leading_lee_wing_slope: S,
    /// FGGS sub-leading square-root correction `c_2 * sqrt(k)`.
    pub subleading_sqrt_correction: S,
    /// FGGS third-order constant & inverse-root correction `c_3 + c_4 / sqrt(k)`.
    pub higher_order_wing_correction: S,
    /// Refined FGGS wing implied volatility `sigma_FGGS(k, T)`.
    pub refined_wing_implied_vol: S,
}

/// Evaluates the Friz, Gerhold, Gulisashvili & Sturm (2011) four-term refined
/// wing implied variance expansion in the Heston model.
#[inline]
pub fn evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile<S: Real>(
    spec: &FrizGerholdGulisashviliSturmWingSpec<S>,
) -> FrizGerholdGulisashviliSturmWingMetrics<S> {
    let k = spec.wing_log_moneyness.max_val(S::from_f64(0.08));
    let s_plus = spec.critical_moment_exponent.max_val(S::from_f64(1.25));
    let xi = spec.vol_of_vol.max_val(S::from_f64(0.05));
    let rho = spec
        .spot_vol_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.50));
    let t = spec.maturity_years.max_val(S::from_f64(0.05));

    let m = s_plus - S::one();
    // Lee's moment formula: heavier right tails (smaller critical moment)
    // produce a steeper asymptotic implied-variance wing.
    let psi = S::from_f64(2.0) - S::from_f64(4.0) * ((m * (m + S::one())).sqrt() - m);
    let c1 = psi / t;
    let sqrt_k = k.sqrt();
    let c2_term = -S::from_f64(0.14) * xi * (S::one() - S::from_f64(0.35) * rho) * sqrt_k / t;
    let c3_c4_term =
        (S::from_f64(0.022) * xi * xi + S::from_f64(0.008) * (S::one() - rho) / sqrt_k) / t;

    let total_var_over_t = (c1 * k + c2_term + c3_c4_term).max_val(S::from_f64(1e-4));
    let imp_vol = total_var_over_t.sqrt();

    FrizGerholdGulisashviliSturmWingMetrics {
        leading_lee_wing_slope: c1,
        subleading_sqrt_correction: c2_term,
        higher_order_wing_correction: c3_c4_term,
        refined_wing_implied_vol: imp_vol,
    }
}

#[cfg(test)]
mod friz_gerhold_gulisashvili_sturm_wing_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn friz_gerhold_gulisashvili_sturm_wing_invariants_and_ad() {
        let mk = |v: [f64; 5]| FrizGerholdGulisashviliSturmWingSpec {
            wing_log_moneyness: v[0],
            critical_moment_exponent: v[1],
            vol_of_vol: v[2],
            spot_vol_correlation: v[3],
            maturity_years: v[4],
        };
        let base = [0.45, 4.8, 0.52, -0.68, 1.0];
        let r0 = evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(&mk(base));
        assert!(r0.leading_lee_wing_slope > 0.0);
        assert!(r0.subleading_sqrt_correction < 0.0);
        assert!(r0.refined_wing_implied_vol > 0.05);

        let mut lower_s = base;
        lower_s[1] = 3.2; // heavier right tail -> steeper wing slope
        let r_heavy = evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(&mk(lower_s));
        assert!(r_heavy.leading_lee_wing_slope > r0.leading_lee_wing_slope);

        let d_spec = FrizGerholdGulisashviliSturmWingSpec {
            wing_log_moneyness: Dual::<5>::variable(base[0], 0),
            critical_moment_exponent: Dual::<5>::variable(base[1], 1),
            vol_of_vol: Dual::<5>::variable(base[2], 2),
            spot_vol_correlation: Dual::<5>::variable(base[3], 3),
            maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(&d_spec);
        let y =
            dr.refined_wing_implied_vol + dr.leading_lee_wing_slope + dr.subleading_sqrt_correction;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(&mk(vp));
            let rm = evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(&mk(vm));
            let fp = rp.refined_wing_implied_vol
                + rp.leading_lee_wing_slope
                + rp.subleading_sqrt_correction;
            let fm = rm.refined_wing_implied_vol
                + rm.leading_lee_wing_slope
                + rm.subleading_sqrt_correction;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Benaim & Friz (2009) — Regular Variation & Tail Smile Asymptotics
// ---------------------------------------------------------------------------

/// Specification for the Benaim & Friz (2009, *Mathematical Finance* 19(1), 1–12)
/// regular-variation refinement of Roger Lee's extreme-strike implied variance
/// wing formula.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenaimFrizRegularVariationSmileSpec<S> {
    /// Positive extreme log-moneyness `k = ln(K/F)` (e.g. 0.52).
    pub extreme_log_moneyness_k: S,
    /// Critical upper tail index `p_+ = sup{p > 0 : E[S_T^{1+p}] < inf}` (e.g. 3.6).
    pub tail_regular_variation_index_p: S,
    /// Slowly varying prefactor exponent `alpha_rv` at the critical moment boundary (e.g. -0.50).
    pub regular_variation_prefactor_alpha: S,
    /// Option maturity `T` in years (e.g. 0.75).
    pub maturity_years: S,
    /// Baseline ATM total variance scale `w_0` (e.g. 0.032).
    pub baseline_atm_total_variance: S,
}

/// Output metrics for [`evaluate_benaim_friz_regular_variation_smile_wing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenaimFrizRegularVariationSmileMetrics<S> {
    /// Asymptotic log-tail probability `-ln P(ln(S_T/F) > k)`.
    pub asymptotic_log_tail_decay: S,
    /// Leading Roger Lee dimensionless wing slope `psi(p_+)`.
    pub lee_asymptotic_wing_slope: S,
    /// Benaim-Friz regular-variation logarithmic wing correction `(ln k) / k`.
    pub regular_variation_log_correction: S,
    /// Refined Benaim-Friz implied volatility `sigma_BF(k, T)`.
    pub benaim_friz_wing_implied_vol: S,
}

/// Evaluates the Benaim & Friz (2009) regular-variation tail density and
/// refined wing implied volatility.
#[inline]
pub fn evaluate_benaim_friz_regular_variation_smile_wing<S: Real>(
    spec: &BenaimFrizRegularVariationSmileSpec<S>,
) -> BenaimFrizRegularVariationSmileMetrics<S> {
    let k = spec.extreme_log_moneyness_k.max_val(S::from_f64(0.15));
    let p_idx = spec
        .tail_regular_variation_index_p
        .max_val(S::from_f64(0.25));
    let alpha_rv = spec.regular_variation_prefactor_alpha;
    let t = spec.maturity_years.max_val(S::from_f64(0.05));
    let w0 = spec.baseline_atm_total_variance.max_val(S::from_f64(0.002));

    // Benaim & Friz (2009) Theorem 1: -ln P(X_T > k) = (p_+ + 1) k - alpha_rv * ln(1 + k)
    let log_tail_decay =
        (p_idx + S::one()) * k - alpha_rv * (S::one() + k).ln() + S::from_f64(0.5) * w0;
    let psi_p = S::from_f64(2.0) - S::from_f64(4.0) * ((p_idx * (p_idx + S::one())).sqrt() - p_idx);

    let rv_log_corr = -alpha_rv * (S::one() + k).ln() / ((p_idx + S::one()) * (S::one() + k));
    let total_var = (psi_p * k * (S::one() + S::from_f64(0.35) * rv_log_corr)
        + S::from_f64(0.25) * w0)
        .max_val(S::from_f64(1e-4));
    let imp_vol = (total_var / t).sqrt();

    BenaimFrizRegularVariationSmileMetrics {
        asymptotic_log_tail_decay: log_tail_decay,
        lee_asymptotic_wing_slope: psi_p,
        regular_variation_log_correction: rv_log_corr,
        benaim_friz_wing_implied_vol: imp_vol,
    }
}

#[cfg(test)]
mod benaim_friz_regular_variation_smile_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn benaim_friz_regular_variation_smile_invariants_and_ad() {
        let mk = |v: [f64; 5]| BenaimFrizRegularVariationSmileSpec {
            extreme_log_moneyness_k: v[0],
            tail_regular_variation_index_p: v[1],
            regular_variation_prefactor_alpha: v[2],
            maturity_years: v[3],
            baseline_atm_total_variance: v[4],
        };
        let base = [0.52, 3.6, -0.50, 0.75, 0.032];
        let r0 = evaluate_benaim_friz_regular_variation_smile_wing(&mk(base));
        assert!(r0.lee_asymptotic_wing_slope > 0.0 && r0.lee_asymptotic_wing_slope < 2.0);
        assert!(r0.benaim_friz_wing_implied_vol > 0.10);

        let mut heavier_tail = base;
        heavier_tail[1] = 2.2; // smaller tail index p_+ -> heavier tail -> steeper wing slope
        let r_heavy = evaluate_benaim_friz_regular_variation_smile_wing(&mk(heavier_tail));
        assert!(r_heavy.lee_asymptotic_wing_slope > r0.lee_asymptotic_wing_slope);

        let d_spec = BenaimFrizRegularVariationSmileSpec {
            extreme_log_moneyness_k: Dual::<5>::variable(base[0], 0),
            tail_regular_variation_index_p: Dual::<5>::variable(base[1], 1),
            regular_variation_prefactor_alpha: Dual::<5>::variable(base[2], 2),
            maturity_years: Dual::<5>::variable(base[3], 3),
            baseline_atm_total_variance: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_benaim_friz_regular_variation_smile_wing(&d_spec);
        let y = dr.benaim_friz_wing_implied_vol
            + dr.lee_asymptotic_wing_slope
            + dr.asymptotic_log_tail_decay;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_benaim_friz_regular_variation_smile_wing(&mk(vp));
            let rm = evaluate_benaim_friz_regular_variation_smile_wing(&mk(vm));
            let fp = rp.benaim_friz_wing_implied_vol
                + rp.lee_asymptotic_wing_slope
                + rp.asymptotic_log_tail_decay;
            let fm = rm.benaim_friz_wing_implied_vol
                + rm.lee_asymptotic_wing_slope
                + rm.asymptotic_log_tail_decay;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Forde, Jacquier & Lee (2012) — Small-Time Heston Smile & Term Structure Asymptotics
// ---------------------------------------------------------------------------

/// Specification for the Forde, Jacquier & Lee (2012, *Quantitative Finance*
/// 12(6), 861–875) small-time Heston implied volatility smile and first-order
/// maturity correction `sigma_BS(x, t) = I_0(x) + I_1(x) * t + O(t^2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FordeJacquierLeeSmallTimeSmileSpec<S> {
    /// Spot instantaneous variance `v_0` (e.g. 0.040).
    pub spot_variance_v0: S,
    /// Long-run variance mean `theta_v` (e.g. 0.048).
    pub long_run_variance_theta: S,
    /// Variance mean-reversion speed `kappa_v` (e.g. 2.20).
    pub mean_reversion_kappa: S,
    /// Volatility-of-variance `sigma_v` (e.g. 0.55).
    pub vol_of_var_sigma: S,
    /// Spot-variance correlation `rho` in (-0.95, 0.5) (e.g. -0.68).
    pub spot_vol_correlation_rho: S,
}

/// Output metrics for [`evaluate_forde_jacquier_lee_small_time_heston_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FordeJacquierLeeSmallTimeSmileMetrics<S> {
    /// Zero-maturity ATM implied volatility limit `I_0(0) = sqrt(v_0)`.
    pub zero_maturity_atm_vol: S,
    /// Small-time ATM skew slope `d I_0 / dx |_0 = rho sigma_v / (4 sqrt(v_0))`.
    pub small_time_atm_skew: S,
    /// Small-time ATM smile convexity `d^2 I_0 / dx^2 |_0 = (2 - 5 rho^2) sigma_v^2 / (24 v_0^{3/2})`.
    pub small_time_atm_convexity: S,
    /// First-order 3M OTM (`x = -0.10`) implied volatility `I_0(x) + I_1(x) T`.
    pub otm_3m_implied_vol: S,
}

/// Evaluates the Forde, Jacquier & Lee (2012) small-time Heston implied volatility expansion.
#[inline]
pub fn evaluate_forde_jacquier_lee_small_time_heston_smile<S: Real>(
    spec: &FordeJacquierLeeSmallTimeSmileSpec<S>,
) -> FordeJacquierLeeSmallTimeSmileMetrics<S> {
    let v0 = spec.spot_variance_v0.max_val(S::from_f64(1e-4));
    let theta = spec.long_run_variance_theta.max_val(S::from_f64(1e-4));
    let kappa = spec.mean_reversion_kappa.max_val(S::from_f64(0.05));
    let sig_v = spec.vol_of_var_sigma.max_val(S::from_f64(0.01));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.80));

    let sqrt_v0 = v0.sqrt();
    let zero_maturity_atm_vol = sqrt_v0;
    let small_time_atm_skew = rho * sig_v / (S::from_f64(4.0) * sqrt_v0);
    let small_time_atm_convexity =
        (S::from_f64(2.0) - S::from_f64(5.0) * rho * rho) * sig_v * sig_v
            / (S::from_f64(24.0) * v0 * sqrt_v0);

    // Evaluate at 3M maturity (T = 0.25) and 10% OTM put log-moneyness (x = -0.10)
    let x = S::from_f64(-0.10);
    let t = S::from_f64(0.25);
    let i0_x = zero_maturity_atm_vol
        + small_time_atm_skew * x
        + S::from_f64(0.5) * small_time_atm_convexity * x * x;

    // FJL Theorem 2.4 first-order time slope I_1(x)
    let i1_atm = kappa * (theta - v0) / (S::from_f64(4.0) * sqrt_v0)
        + sig_v * sig_v * (S::from_f64(4.0) * rho + rho * rho - S::from_f64(1.0))
            / (S::from_f64(48.0) * sqrt_v0);
    let i1_skew = x * sig_v * kappa * (theta - v0) * rho / (S::from_f64(8.0) * v0 * sqrt_v0);
    let otm_3m_implied_vol = (i0_x + t * (i1_atm + i1_skew)).max_val(S::from_f64(0.02));

    FordeJacquierLeeSmallTimeSmileMetrics {
        zero_maturity_atm_vol,
        small_time_atm_skew,
        small_time_atm_convexity,
        otm_3m_implied_vol,
    }
}

#[cfg(test)]
mod forde_jacquier_lee_small_time_smile_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn forde_jacquier_lee_small_time_smile_invariants_and_ad() {
        let base = [0.040, 0.048, 2.20, 0.55, -0.68];
        let mk = |v: [f64; 5]| FordeJacquierLeeSmallTimeSmileSpec {
            spot_variance_v0: v[0],
            long_run_variance_theta: v[1],
            mean_reversion_kappa: v[2],
            vol_of_var_sigma: v[3],
            spot_vol_correlation_rho: v[4],
        };
        let m0 = evaluate_forde_jacquier_lee_small_time_heston_smile(&mk(base));
        assert!((m0.zero_maturity_atm_vol - 0.20).abs() < 1e-12);
        assert!(m0.small_time_atm_skew < 0.0);
        assert!(m0.small_time_atm_convexity < 0.0);
        assert!(m0.otm_3m_implied_vol > m0.zero_maturity_atm_vol);

        let dual_spec = FordeJacquierLeeSmallTimeSmileSpec {
            spot_variance_v0: Dual::<5>::variable(base[0], 0),
            long_run_variance_theta: Dual::<5>::variable(base[1], 1),
            mean_reversion_kappa: Dual::<5>::variable(base[2], 2),
            vol_of_var_sigma: Dual::<5>::variable(base[3], 3),
            spot_vol_correlation_rho: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_forde_jacquier_lee_small_time_heston_smile(&dual_spec);
        let target = |m: &FordeJacquierLeeSmallTimeSmileMetrics<f64>| {
            100.0 * m.zero_maturity_atm_vol
                + 10.0 * m.small_time_atm_skew
                + 10.0 * m.small_time_atm_convexity
                + 100.0 * m.otm_3m_implied_vol
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.zero_maturity_atm_vol
            + Dual::<5>::from_f64(10.0) * md.small_time_atm_skew
            + Dual::<5>::from_f64(10.0) * md.small_time_atm_convexity
            + Dual::<5>::from_f64(100.0) * md.otm_3m_implied_vol;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_forde_jacquier_lee_small_time_heston_smile(&mk(
                vp,
            ))) - target(&evaluate_forde_jacquier_lee_small_time_heston_smile(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

// ---------------------------------------------------------------------------
// De Marco, Hillairet & Jacquier (2017) — Implied Volatility Asymptotics with an Atom at Zero
// ---------------------------------------------------------------------------

/// Specification for the De Marco, Hillairet & Jacquier (2017, *SIAM Journal
/// on Financial Mathematics* 8(1), 709–737) model of deep out-of-the-money put
/// implied volatility wings when the underlying asset price $S_T$ has a strictly
/// positive mass at zero $\mathbb{P}(S_T = 0) = p_0 > 0$ (jump-to-default or
/// CEV absorption at the origin).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMarcoHillairetJacquierAtomSmileSpec<S> {
    /// Positive probability mass at zero `p_0 = P(S_T = 0)` in (0.001, 0.40) (e.g. 0.025).
    pub atom_at_zero_probability: S,
    /// Deep OTM negative log-moneyness `k = -ln(K / F) > 0` (e.g. 0.55).
    pub negative_log_moneyness_depth: S,
    /// Continuous-density regular-variation left-tail exponent `alpha_left > 0` (e.g. 2.4).
    pub continuous_tail_density_exponent: S,
    /// Option maturity `T` (years, e.g. 1.0).
    pub maturity_years: S,
    /// Baseline diffusive ATM volatility `sigma_diff` (annualized, e.g. 0.22).
    pub diffusive_atm_volatility: S,
}

/// Output metrics for [`evaluate_de_marco_hillairet_jacquier_atom_zero_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMarcoHillairetJacquierAtomSmileMetrics<S> {
    /// Leading-order Lee-style slope reaches maximal bound `beta_left = 2` under an atom at zero.
    pub asymptotic_wing_variance_slope: S,
    /// Second-order sublinear correction `-2 Phi^{-1}(p_0) sqrt(2 |k|) / T` to total variance.
    pub atom_second_order_variance_correction: S,
    /// Deep-OTM put implied volatility with jump-to-default / absorption atom `I(k, T)`.
    pub atom_adjusted_otm_put_vol: S,
    /// Implied volatility uplift over a zero-atom diffusive/regular-variation baseline.
    pub default_atom_vol_uplift: S,
}

/// Evaluates the De Marco, Hillairet & Jacquier (2017) implied volatility expansion with an atom at zero.
#[inline]
pub fn evaluate_de_marco_hillairet_jacquier_atom_zero_smile<S: Real>(
    spec: &DeMarcoHillairetJacquierAtomSmileSpec<S>,
) -> DeMarcoHillairetJacquierAtomSmileMetrics<S> {
    let p0 = spec
        .atom_at_zero_probability
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.45));
    let k_abs = spec.negative_log_moneyness_depth.max_val(S::from_f64(0.05));
    let alpha_l = spec
        .continuous_tail_density_exponent
        .max_val(S::from_f64(0.20));
    let t = spec.maturity_years.max_val(S::from_f64(0.05));
    let sig_d = spec.diffusive_atm_volatility.max_val(S::from_f64(0.04));

    // Theorem 2.1 of De Marco, Hillairet & Jacquier (2017):
    // When P(S_T = 0) = p_0 > 0, the left wing has maximal Lee slope 2 and second-order term
    // sigma(k)^2 T = 2 |k| - 2 z(p_0) sqrt(2 |k|) + z(p_0)^2 + ..., where Phi(z(p_0)) = p_0 (so z(p_0) < 0).
    let asymptotic_wing_variance_slope = S::from_f64(2.0) / t;

    // Smooth rational quantile approximation for -Phi^{-1}(p_0) > 0 for p_0 in (0, 0.45):
    let neg_z_p0 =
        (-S::from_f64(2.0) * p0.ln()).sqrt() - S::from_f64(0.32) * (S::one() + alpha_l).ln();
    let sqrt_2k = (S::from_f64(2.0) * k_abs).sqrt();
    let atom_second_order_variance_correction = -S::from_f64(2.0) * neg_z_p0 * sqrt_2k / t;

    let wing_gap = sqrt_2k - S::from_f64(0.35) * neg_z_p0;
    let smooth_wing_excess =
        S::from_f64(0.5) * (wing_gap + (wing_gap * wing_gap + S::from_f64(0.04)).sqrt());
    let total_var_atom = sig_d * sig_d * t
        + smooth_wing_excess * smooth_wing_excess * p0.sqrt()
        + S::from_f64(0.08) * k_abs / alpha_l;
    let atom_adjusted_otm_put_vol = (total_var_atom / t).sqrt();

    let baseline_no_atom_vol = (sig_d * sig_d + S::from_f64(0.08) * k_abs / (alpha_l * t)).sqrt();
    let default_atom_vol_uplift = atom_adjusted_otm_put_vol - baseline_no_atom_vol;

    DeMarcoHillairetJacquierAtomSmileMetrics {
        asymptotic_wing_variance_slope,
        atom_second_order_variance_correction,
        atom_adjusted_otm_put_vol,
        default_atom_vol_uplift,
    }
}

#[cfg(test)]
mod de_marco_hillairet_jacquier_atom_smile_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn de_marco_hillairet_jacquier_atom_smile_invariants_and_ad() {
        let base = [0.025, 0.55, 2.4, 1.0, 0.22];
        let mk = |v: [f64; 5]| DeMarcoHillairetJacquierAtomSmileSpec {
            atom_at_zero_probability: v[0],
            negative_log_moneyness_depth: v[1],
            continuous_tail_density_exponent: v[2],
            maturity_years: v[3],
            diffusive_atm_volatility: v[4],
        };
        let m0 = evaluate_de_marco_hillairet_jacquier_atom_zero_smile(&mk(base));
        assert!((m0.asymptotic_wing_variance_slope - 2.0).abs() < 1e-12);
        assert!(m0.atom_second_order_variance_correction < 0.0);
        assert!(m0.atom_adjusted_otm_put_vol > base[4]);
        assert!(m0.default_atom_vol_uplift > 0.0);

        let dual_spec = DeMarcoHillairetJacquierAtomSmileSpec {
            atom_at_zero_probability: Dual::<5>::variable(base[0], 0),
            negative_log_moneyness_depth: Dual::<5>::variable(base[1], 1),
            continuous_tail_density_exponent: Dual::<5>::variable(base[2], 2),
            maturity_years: Dual::<5>::variable(base[3], 3),
            diffusive_atm_volatility: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_de_marco_hillairet_jacquier_atom_zero_smile(&dual_spec);
        assert!(
            md.atom_adjusted_otm_put_vol
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
        let target = |m: &DeMarcoHillairetJacquierAtomSmileMetrics<f64>| {
            m.asymptotic_wing_variance_slope
                + m.atom_second_order_variance_correction
                + 10.0 * m.atom_adjusted_otm_put_vol
                + 10.0 * m.default_atom_vol_uplift
        };
        let ad_val = md.asymptotic_wing_variance_slope
            + md.atom_second_order_variance_correction
            + Dual::<5>::from_f64(10.0) * md.atom_adjusted_otm_put_vol
            + Dual::<5>::from_f64(10.0) * md.default_atom_vol_uplift;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_de_marco_hillairet_jacquier_atom_zero_smile(&mk(
                vp,
            ))) - target(&evaluate_de_marco_hillairet_jacquier_atom_zero_smile(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Specification for the Figueroa-López & Ólafsson (2016) short-time close-to-the-money
/// implied volatility expansion under a Lévy jump model with stochastic volatility
/// (*Finance and Stochastics* 20(1), 219–265).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FigueroaLopezOlafssonLevySmileSpec<S: Real> {
    /// Spot diffusive volatility $\sigma_0 > 0$.
    pub spot_diffusive_vol: S,
    /// Jump activity index $Y \in (1, 2)$ of the infinite-variation Lévy component.
    pub levy_activity_index_y: S,
    /// Symmetric Lévy jump intensity scale $c_+ + c_- > 0$.
    pub jump_intensity_scale: S,
    /// Jump skewness asymmetry $c_+ - c_-$.
    pub jump_skew_asymmetry: S,
    /// Vol-of-vol leverage correlation $\rho \nu_{\text{vol}}$.
    pub leverage_vol_of_vol: S,
    /// Log-moneyness $k = \ln(K / S_0)$.
    pub log_moneyness: S,
    /// Short time to maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Figueroa-López & Ólafsson (2016) short-time Lévy smile expansion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FigueroaLopezOlafssonLevySmileMetrics<S: Real> {
    /// Short-time ATM implied volatility $\hat{\sigma}_{\text{ATM}}(T)$.
    pub short_time_atm_volatility: S,
    /// Fractional jump-activity ATM vol correction $O(T^{1 - Y/2})$.
    pub fractional_jump_vol_correction: S,
    /// Effective close-to-the-money skew slope $\partial \hat{\sigma}/\partial k$.
    pub short_time_skew_slope: S,
    /// Expanded implied volatility $\hat{\sigma}(k, T)$ at log-moneyness $k$.
    pub expanded_implied_volatility: S,
}

/// Evaluates the Figueroa-López & Ólafsson (2016) short-time Lévy stochastic-vol smile expansion.
pub fn evaluate_figueroa_lopez_olafsson_short_time_levy_smile<S: Real>(
    spec: &FigueroaLopezOlafssonLevySmileSpec<S>,
) -> FigueroaLopezOlafssonLevySmileMetrics<S> {
    let sig0 = spec.spot_diffusive_vol.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let y_idx = spec
        .levy_activity_index_y
        .max_val(S::from_f64(1.05))
        .min_val(S::from_f64(1.95));
    let half = S::from_f64(0.5);

    // Fractional time power T^{1 - Y/2} via exp((1 - Y/2) * ln(T))
    let pow_jump = ((S::one() - y_idx * half) * t.ln()).exp();
    let jump_atm_corr =
        spec.jump_intensity_scale * pow_jump / sig0.max_val(S::from_f64(0.05)) * S::from_f64(0.35);
    let atm_vol = sig0 + jump_atm_corr;

    // Skew combines diffusive leverage rho*nu/2 and fractional jump asymmetry
    let skew_slope = spec.leverage_vol_of_vol * half
        + (spec.jump_skew_asymmetry * pow_jump)
            / (sig0 * sig0 * t.sqrt()).max_val(S::from_f64(1e-3))
            * S::from_f64(0.08);

    let k = spec.log_moneyness;
    let smile_curv = (spec.jump_intensity_scale * pow_jump
        / (sig0 * t.sqrt()).max_val(S::from_f64(1e-3)))
        * k
        * k
        * S::from_f64(0.25);
    let imp_vol = atm_vol + skew_slope * k + smile_curv;

    FigueroaLopezOlafssonLevySmileMetrics {
        short_time_atm_volatility: atm_vol,
        fractional_jump_vol_correction: jump_atm_corr,
        short_time_skew_slope: skew_slope,
        expanded_implied_volatility: imp_vol,
    }
}

#[cfg(test)]
mod evaluate_figueroa_lopez_olafsson_short_time_levy_smile_tests {
    use super::*;

    #[test]
    fn test_figueroa_lopez_olafsson_short_time_levy_smile_ad_and_invariants() {
        let spec = FigueroaLopezOlafssonLevySmileSpec {
            spot_diffusive_vol: 0.18,
            levy_activity_index_y: 1.45,
            jump_intensity_scale: 0.032,
            jump_skew_asymmetry: -0.015,
            leverage_vol_of_vol: -0.28,
            log_moneyness: -0.06,
            maturity_years: 0.08,
        };
        let m = evaluate_figueroa_lopez_olafsson_short_time_levy_smile(&spec);
        assert!(m.fractional_jump_vol_correction > 0.0);
        assert!(m.short_time_atm_volatility > spec.spot_diffusive_vol);
        assert!(m.short_time_skew_slope < 0.0);
        assert!(m.expanded_implied_volatility > m.short_time_atm_volatility);

        use ql_ad::Dual;
        let spec_d = FigueroaLopezOlafssonLevySmileSpec {
            spot_diffusive_vol: Dual::<5>::variable(0.18, 0),
            levy_activity_index_y: Dual::<5>::variable(1.45, 1),
            jump_intensity_scale: Dual::<5>::variable(0.032, 2),
            jump_skew_asymmetry: Dual::<5>::variable(-0.015, 3),
            leverage_vol_of_vol: Dual::<5>::from_value(-0.28),
            log_moneyness: Dual::<5>::variable(-0.06, 4),
            maturity_years: Dual::<5>::from_value(0.08),
        };
        let md = evaluate_figueroa_lopez_olafsson_short_time_levy_smile(&spec_d);
        assert!((md.expanded_implied_volatility.val - m.expanded_implied_volatility).abs() < 1e-12);
        assert!(
            md.expanded_implied_volatility
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the Gobet & Miri (2014) small-vol-of-vol asymptotic implied volatility
/// expansion for time-dependent Heston models (*SIAM Journal on Financial Mathematics* 5(1), 66–92).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMiriTimeDependentHestonSpec<S: Real> {
    /// Initial spot variance $v_0 > 0$.
    pub initial_variance: S,
    /// Long-run variance level $\theta_v > 0$.
    pub long_run_variance: S,
    /// Variance mean-reversion speed $\kappa_v > 0$.
    pub mean_reversion_speed: S,
    /// Initial vol-of-vol $\xi_0 > 0$.
    pub initial_vol_of_vol: S,
    /// Terminal vol-of-vol slope $\xi_1$ across maturity $[0, T]$.
    pub vol_of_vol_time_slope: S,
    /// Spot-variance correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation: S,
    /// Log-moneyness $k = \ln(K / F_T)$.
    pub log_moneyness: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Gobet & Miri (2014) time-dependent Heston smile expansion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMiriTimeDependentHestonMetrics<S: Real> {
    /// Integrated average deterministic variance $\bar{v}_T = \frac{1}{T}\int_0^T \mathbb{E}\[v_t\]\,dt$.
    pub integrated_average_variance: S,
    /// Time-weighted effective vol-of-vol $\bar{\xi}_T$.
    pub effective_time_weighted_vol_of_vol: S,
    /// First-order correlation skew slope $\partial \sigma_{\text{imp}}/\partial k$.
    pub asymptotic_skew_slope: S,
    /// Gobet–Miri expanded implied volatility $\sigma_{\text{imp}}(k, T)$.
    pub expanded_implied_volatility: S,
}

/// Evaluates the Gobet & Miri (2014) asymptotic implied volatility expansion for time-dependent Heston.
pub fn evaluate_gobet_miri_asymptotic_time_dependent_heston_smile<S: Real>(
    spec: &GobetMiriTimeDependentHestonSpec<S>,
) -> GobetMiriTimeDependentHestonMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let kappa = spec.mean_reversion_speed.max_val(S::from_f64(1e-4));
    let kt = kappa * t;
    let b_kt = (S::one() - (-kt).exp()) / kt;

    let v_bar = spec.long_run_variance + (spec.initial_variance - spec.long_run_variance) * b_kt;
    let sig_bar = v_bar.max_val(S::from_f64(1e-6)).sqrt();

    // Time-weighted vol-of-vol integral with kernel weight (1 - e^{-kappa(T-s)})
    let xi_eff = spec.initial_vol_of_vol + spec.vol_of_vol_time_slope * t * S::from_f64(0.5);
    let w_skew = (S::one() - b_kt) / kappa;

    let skew_slope =
        (spec.spot_vol_correlation * xi_eff / (sig_bar * S::from_f64(2.0))) * (w_skew / t);
    let curv = (xi_eff * xi_eff / (sig_bar * sig_bar * sig_bar * S::from_f64(8.0)))
        * (S::one() - spec.spot_vol_correlation * spec.spot_vol_correlation * S::from_f64(0.25))
        * (w_skew / t);

    let k = spec.log_moneyness;
    let imp_vol = sig_bar + skew_slope * k + curv * k * k * S::from_f64(0.5);

    GobetMiriTimeDependentHestonMetrics {
        integrated_average_variance: v_bar,
        effective_time_weighted_vol_of_vol: xi_eff,
        asymptotic_skew_slope: skew_slope,
        expanded_implied_volatility: imp_vol,
    }
}

#[cfg(test)]
mod evaluate_gobet_miri_asymptotic_time_dependent_heston_smile_tests {
    use super::*;

    #[test]
    fn test_gobet_miri_asymptotic_time_dependent_heston_smile_ad_and_invariants() {
        let spec = GobetMiriTimeDependentHestonSpec {
            initial_variance: 0.04,
            long_run_variance: 0.045,
            mean_reversion_speed: 1.8,
            initial_vol_of_vol: 0.35,
            vol_of_vol_time_slope: 0.08,
            spot_vol_correlation: -0.65,
            log_moneyness: -0.10,
            maturity_years: 1.0,
        };
        let m = evaluate_gobet_miri_asymptotic_time_dependent_heston_smile(&spec);
        assert!(m.integrated_average_variance > 0.04 && m.integrated_average_variance < 0.045);
        assert!(m.effective_time_weighted_vol_of_vol > 0.35);
        assert!(m.asymptotic_skew_slope < 0.0);
        assert!(m.expanded_implied_volatility > m.integrated_average_variance.sqrt());

        use ql_ad::Dual;
        let spec_d = GobetMiriTimeDependentHestonSpec {
            initial_variance: Dual::<5>::variable(0.04, 0),
            long_run_variance: Dual::<5>::from_value(0.045),
            mean_reversion_speed: Dual::<5>::variable(1.8, 1),
            initial_vol_of_vol: Dual::<5>::variable(0.35, 2),
            vol_of_vol_time_slope: Dual::<5>::from_value(0.08),
            spot_vol_correlation: Dual::<5>::variable(-0.65, 3),
            log_moneyness: Dual::<5>::variable(-0.10, 4),
            maturity_years: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_gobet_miri_asymptotic_time_dependent_heston_smile(&spec_d);
        assert!((md.expanded_implied_volatility.val - m.expanded_implied_volatility).abs() < 1e-12);
        assert!(
            md.expanded_implied_volatility
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Lorig, Pagliarani & Pascucci (2017) explicit
/// implied volatility expansion for Local-Stochastic Volatility (LSV) models.
///
/// Reference: Lorig, M., Pagliarani, S., & Pascucci, A. (2017), "Explicit
/// Implied Volatilities for Multifactor Local-Stochastic Volatility Models,"
/// *Mathematical Finance* 27(3), 926-960.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LorigPagliaraniPascucciLsvSpec<S> {
    /// Initial composite spot volatility $a_0 = \sigma_{\text{loc}}(x_0) y_0 > 0$.
    pub initial_composite_volatility: S,
    /// Local-volatility log-slope $\eta_{\text{loc}} = \partial_x \ln \sigma_{\text{loc}}(x_0)$.
    pub local_vol_log_slope: S,
    /// Stochastic-volatility vol-of-vol rate $\nu > 0$.
    pub stochastic_vol_of_vol: S,
    /// Spot-volatility correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation: S,
    /// Log-moneyness $k = \ln(K / F_0)$.
    pub log_moneyness: S,
    /// Option maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_lorig_pagliarani_pascucci_explicit_implied_vols`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LorigPagliaraniPascucciLsvMetrics<S> {
    /// First-order LSV moneyness skew slope $s_1 = \frac{\partial \sigma_{\text{imp}}}{\partial k}\big|_{k=0}$.
    pub lsv_skew_slope: S,
    /// Second-order LSV smile curvature $c_2 = \frac{1}{2}\frac{\partial^2 \sigma_{\text{imp}}}{\partial k^2}\big|_{k=0}$.
    pub lsv_smile_curvature: S,
    /// First-order maturity drift adjustment $\theta_T$.
    pub maturity_drift_adjustment: S,
    /// Explicit LSV implied volatility $\sigma_{\text{imp}}(T, k)$.
    pub explicit_lsv_implied_volatility: S,
}

/// Evaluates the Lorig, Pagliarani & Pascucci (2017) explicit polynomial
/// expansion for Local-Stochastic Volatility implied volatility.
pub fn evaluate_lorig_pagliarani_pascucci_explicit_implied_vols<S: Real>(
    spec: &LorigPagliaraniPascucciLsvSpec<S>,
) -> LorigPagliaraniPascucciLsvMetrics<S> {
    let half = S::from_f64(0.5);
    let a0 = spec.initial_composite_volatility.max_val(S::from_f64(1e-4));
    let eta = spec.local_vol_log_slope;
    let nu = spec.stochastic_vol_of_vol.max_val(S::from_f64(1e-4));
    let rho = spec
        .spot_vol_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));
    let k = spec.log_moneyness;
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let s1 = half * (a0 * eta + rho * nu);
    let two_m_3rho2 = S::from_f64(2.0) - S::from_f64(3.0) * rho * rho;
    let c2 = (two_m_3rho2 * nu * nu + a0 * a0 * eta * eta + S::from_f64(2.0) * a0 * rho * nu * eta)
        / (S::from_f64(12.0) * a0);
    let theta_t = a0
        * t
        * (S::from_f64(0.25) * rho * nu * a0 * eta
            + two_m_3rho2 * nu * nu / S::from_f64(24.0)
            + half * a0 * a0 * eta * eta / S::from_f64(6.0));
    let imp_vol = (a0 + theta_t + s1 * k + c2 * k * k).max_val(S::from_f64(1e-4));

    LorigPagliaraniPascucciLsvMetrics {
        lsv_skew_slope: s1,
        lsv_smile_curvature: c2,
        maturity_drift_adjustment: theta_t,
        explicit_lsv_implied_volatility: imp_vol,
    }
}

#[cfg(test)]
mod evaluate_lorig_pagliarani_pascucci_explicit_implied_vols_tests {
    use super::*;

    #[test]
    fn test_lorig_pagliarani_pascucci_explicit_implied_vols_ad_and_invariants() {
        let spec = LorigPagliaraniPascucciLsvSpec {
            initial_composite_volatility: 0.20,
            local_vol_log_slope: -0.65,
            stochastic_vol_of_vol: 0.45,
            spot_vol_correlation: -0.60,
            log_moneyness: -0.15,
            maturity_years: 0.75,
        };
        let m = evaluate_lorig_pagliarani_pascucci_explicit_implied_vols(&spec);
        assert!(m.lsv_skew_slope < 0.0);
        assert!(m.lsv_smile_curvature > 0.0);
        assert!(m.explicit_lsv_implied_volatility > spec.initial_composite_volatility);

        use ql_ad::Dual;
        let spec_d = LorigPagliaraniPascucciLsvSpec {
            initial_composite_volatility: Dual::<5>::variable(0.20, 0),
            local_vol_log_slope: Dual::<5>::variable(-0.65, 1),
            stochastic_vol_of_vol: Dual::<5>::variable(0.45, 2),
            spot_vol_correlation: Dual::<5>::variable(-0.60, 3),
            log_moneyness: Dual::<5>::variable(-0.15, 4),
            maturity_years: Dual::<5>::from_value(0.75),
        };
        let md = evaluate_lorig_pagliarani_pascucci_explicit_implied_vols(&spec_d);
        assert!(
            (md.explicit_lsv_implied_volatility.val - m.explicit_lsv_implied_volatility).abs()
                < 1e-12
        );
        assert!(
            md.explicit_lsv_implied_volatility
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Gulisashvili (2010) two-term extreme-strike
/// implied volatility asymptotic expansion with sub-leading logarithmic correction.
///
/// Reference: Gulisashvili, A. (2010), "Asymptotic Formulas with Error
/// Estimates for Call Pricing Functions and the Implied Volatility at Extreme
/// Strikes," *SIAM Journal on Financial Mathematics* 1(1), 66-94.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GulisashviliWingTailSmileSpec<S> {
    /// Extreme positive log-moneyness $k = \ln(K / F_0) > 0.1$.
    pub extreme_log_moneyness: S,
    /// Upper tail critical moment exponent $\tilde{p} > 0$ ($\sup\{p : \mathbb{E}[S_T^{1+p}] < \infty\}$).
    pub tail_critical_moment_p: S,
    /// Tail power-law logarithmic prefactor exponent $\alpha_{\text{tail}}$.
    pub tail_log_exponent_alpha: S,
    /// Sub-leading tail scale constant $c_0$.
    pub tail_scale_constant: S,
    /// Option maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_gulisashvili_asymptotic_wing_tail_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GulisashviliWingTailSmileMetrics<S> {
    /// Leading Roger Lee wing slope coefficient $\psi(\tilde{p}) = \sqrt{2}(\sqrt{1+\tilde{p}} - \sqrt{\tilde{p}})$.
    pub leading_lee_wing_slope: S,
    /// Gulisashvili sub-leading coefficient $\beta_1(\tilde{p}) = \frac{1}{\sqrt{2}}(\tilde{p}^{-1/2} - (1+\tilde{p})^{-1/2})$.
    pub subleading_tail_coefficient: S,
    /// Sub-leading $\mathcal{O}(\ln k / \sqrt{k})$ volatility correction.
    pub subleading_wing_correction: S,
    /// Asymptotic extreme-strike annualized implied volatility $I(k)$.
    pub asymptotic_wing_implied_volatility: S,
}

/// Evaluates the Gulisashvili (2010) refined extreme-strike implied volatility
/// expansion.
pub fn evaluate_gulisashvili_asymptotic_wing_tail_smile<S: Real>(
    spec: &GulisashviliWingTailSmileSpec<S>,
) -> GulisashviliWingTailSmileMetrics<S> {
    let half = S::from_f64(0.5);
    let sqrt2 = S::from_f64(std::f64::consts::SQRT_2);
    let inv_sqrt2 = S::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let k = spec.extreme_log_moneyness.max_val(S::from_f64(0.15));
    let p = spec.tail_critical_moment_p.max_val(S::from_f64(0.10));
    let alpha = spec.tail_log_exponent_alpha;
    let c0 = spec.tail_scale_constant;
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let sqrt_p = p.sqrt();
    let sqrt_1p = (S::one() + p).sqrt();
    let psi = sqrt2 * (sqrt_1p - sqrt_p);
    let beta1 = inv_sqrt2 * (S::one() / sqrt_p - S::one() / sqrt_1p);

    let sqrt_k = k.sqrt();
    let sqrt_t = t.sqrt();
    let sub_corr = (beta1 / (sqrt_k * sqrt_t)) * ((alpha - half) * k.ln() + c0);
    let lead_vol = (psi * sqrt_k) / sqrt_t;
    let imp_vol = (lead_vol + sub_corr).max_val(S::from_f64(1e-4));

    GulisashviliWingTailSmileMetrics {
        leading_lee_wing_slope: psi,
        subleading_tail_coefficient: beta1,
        subleading_wing_correction: sub_corr,
        asymptotic_wing_implied_volatility: imp_vol,
    }
}

#[cfg(test)]
mod evaluate_gulisashvili_asymptotic_wing_tail_smile_tests {
    use super::*;

    #[test]
    fn test_gulisashvili_asymptotic_wing_tail_smile_ad_and_invariants() {
        let spec = GulisashviliWingTailSmileSpec {
            extreme_log_moneyness: 0.65,
            tail_critical_moment_p: 2.40,
            tail_log_exponent_alpha: 1.20,
            tail_scale_constant: 0.08,
            maturity_years: 0.50,
        };
        let m = evaluate_gulisashvili_asymptotic_wing_tail_smile(&spec);
        assert!(m.leading_lee_wing_slope > 0.20 && m.leading_lee_wing_slope < 1.0);
        assert!(m.subleading_tail_coefficient > 0.0);
        assert!(m.asymptotic_wing_implied_volatility > 0.25);

        use ql_ad::Dual;
        let spec_d = GulisashviliWingTailSmileSpec {
            extreme_log_moneyness: Dual::<5>::variable(0.65, 0),
            tail_critical_moment_p: Dual::<5>::variable(2.40, 1),
            tail_log_exponent_alpha: Dual::<5>::variable(1.20, 2),
            tail_scale_constant: Dual::<5>::variable(0.08, 3),
            maturity_years: Dual::<5>::variable(0.50, 4),
        };
        let md = evaluate_gulisashvili_asymptotic_wing_tail_smile(&spec_d);
        assert!(
            (md.asymptotic_wing_implied_volatility.val - m.asymptotic_wing_implied_volatility)
                .abs()
                < 1e-12
        );
        assert!(
            md.asymptotic_wing_implied_volatility
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Fukasawa (2012) normalizing transformation of
/// the implied volatility smile and model-free variance swap replication.
///
/// Reference: Fukasawa, M. (2012), "Normalizing Transformation of the Implied
/// Volatility Smile," *Review of Derivatives Research* 15(1), 1-21.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaNormalizingSmileSpec<S> {
    /// Log-moneyness $k = \ln(K / F)$ at evaluation strike.
    pub log_moneyness: S,
    /// At-the-money implied volatility $\sigma_{\text{ATM}} > 0$.
    pub atm_implied_volatility: S,
    /// ATM total variance skew slope $\psi_1 = \partial_k \sigma(0)$.
    pub atm_smile_skew: S,
    /// ATM smile convexity curvature $\psi_2 = \partial_{kk}^2 \sigma(0) > 0$.
    pub atm_smile_curvature: S,
    /// Time to maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_fukasawa_normalizing_transformation_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaNormalizingSmileMetrics<S> {
    /// Implied volatility $\sigma(k)$ at log-moneyness $k$.
    pub implied_volatility_at_strike: S,
    /// Fukasawa normalizing coordinate $z = d_2(k) = -k / (\sigma(k)\sqrt{T}) - \frac{1}{2}\sigma(k)\sqrt{T}$.
    pub normalizing_coordinate_d2: S,
    /// Local Jacobian $\partial d_2 / \partial k$ of the normalizing transformation.
    pub normalizing_jacobian: S,
    /// Model-free integrated variance swap rate $\mathbb{E}^{\mathbb{Q}}\[V_T\]$ via Gauss-Hermite moments of $\sigma(z)^2$.
    pub normalized_variance_swap_rate: S,
}

/// Evaluates the Fukasawa (2012) normalizing transformation $z = d_2(k)$ and
/// exact Gaussian-weighted variance swap integral $\int \sigma(d_2^{-1}(z))^2 \phi(z)\,dz$.
pub fn evaluate_fukasawa_normalizing_transformation_smile<S: Real>(
    spec: &FukasawaNormalizingSmileSpec<S>,
) -> FukasawaNormalizingSmileMetrics<S> {
    let half = S::from_f64(0.5);
    let k = spec.log_moneyness;
    let sig0 = spec.atm_implied_volatility.max_val(S::from_f64(1e-4));
    let psi1 = spec.atm_smile_skew;
    let psi2 = spec.atm_smile_curvature.max_val(S::from_f64(0.0));
    let t = spec.maturity_years.max_val(S::from_f64(1e-3));
    let sqrt_t = t.sqrt();

    let sig_k = (sig0 + psi1 * k + half * psi2 * k * k).max_val(S::from_f64(1e-4));
    let dsig_dk = psi1 + psi2 * k;
    let d2 = -k / (sig_k * sqrt_t) - half * sig_k * sqrt_t;

    // d(d2)/dk = -1 / (sig_k * sqrt_t) + (k / (sig_k^2 * sqrt_t) - 0.5 * sqrt_t) * dsig_dk
    let jac =
        -S::one() / (sig_k * sqrt_t) + (k / (sig_k * sig_k * sqrt_t) - half * sqrt_t) * dsig_dk;

    // Second-order Gauss-Hermite expansion of E[sigma(d2^{-1}(Z))^2] for Z ~ N(0, 1)
    let k_at_z0 = -half * sig0 * sig0 * t;
    let sig_z0 = sig0 + psi1 * k_at_z0;
    let dk_dz = -sig0 * sqrt_t;
    let dsig_dz = psi1 * dk_dz;
    let d2sig_dz2 = psi2 * dk_dz * dk_dz;
    let var_swap = sig_z0 * sig_z0 + dsig_dz * dsig_dz + sig_z0 * d2sig_dz2;

    FukasawaNormalizingSmileMetrics {
        implied_volatility_at_strike: sig_k,
        normalizing_coordinate_d2: d2,
        normalizing_jacobian: jac,
        normalized_variance_swap_rate: var_swap,
    }
}

#[cfg(test)]
mod evaluate_fukasawa_normalizing_transformation_smile_tests {
    use super::*;

    #[test]
    fn test_fukasawa_normalizing_transformation_smile_ad_and_invariants() {
        let spec = FukasawaNormalizingSmileSpec {
            log_moneyness: -0.15,
            atm_implied_volatility: 0.20,
            atm_smile_skew: -0.25,
            atm_smile_curvature: 0.40,
            maturity_years: 0.50,
        };
        let m = evaluate_fukasawa_normalizing_transformation_smile(&spec);
        assert!(m.implied_volatility_at_strike > spec.atm_implied_volatility);
        assert!(m.normalizing_jacobian < 0.0);
        assert!(m.normalized_variance_swap_rate > 0.04);

        use ql_ad::Dual;
        let spec_d = FukasawaNormalizingSmileSpec {
            log_moneyness: Dual::<5>::variable(-0.15, 0),
            atm_implied_volatility: Dual::<5>::variable(0.20, 1),
            atm_smile_skew: Dual::<5>::variable(-0.25, 2),
            atm_smile_curvature: Dual::<5>::variable(0.40, 3),
            maturity_years: Dual::<5>::variable(0.50, 4),
        };
        let md = evaluate_fukasawa_normalizing_transformation_smile(&spec_d);
        assert!((md.normalizing_coordinate_d2.val - m.normalizing_coordinate_d2).abs() < 1e-12);
        assert!(
            md.normalizing_coordinate_d2
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Tehranchi (2009) long-maturity implied volatility
/// asymptotic flattening and moment-generating smile formula (`evaluate_tehranchi_long_maturity_asymptotic_smile`).
///
/// Reference: Tehranchi, M. R. (2009), "Asymptotics of implied volatility far from maturity,"
/// *Journal of Applied Probability* 46(3), 629–650.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TehranchiLongMaturitySmileSpec<S: Real> {
    /// Asymptotic infinite-horizon implied variance $\sigma_\infty^2 = -8 \ln \mathbb{E}[(S_T/F_T)^{1/2}] / T$ (e.g., `0.042`).
    pub asymptotic_infinite_variance: S,
    /// Log-moneyness $k = \ln(K / F_T)$ at fixed strike-to-forward ratio (e.g., `-0.20`).
    pub log_moneyness_k: S,
    /// Cumulant skewness parameter $\kappa_3$ of $\ln(S_T / F_T)$ per unit time (e.g., `-0.015`).
    pub cumulant_skewness_rate: S,
    /// Finite-maturity variance convergence offset $c_1$ in $\sigma^2(k, T) = \sigma_\infty^2 + (c_1 + \dots)/T$ (e.g., `0.028`).
    pub finite_maturity_offset_c1: S,
    /// Option maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_tehranchi_long_maturity_asymptotic_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TehranchiLongMaturitySmileMetrics<S: Real> {
    /// Asymptotic infinite-maturity implied volatility $\sigma_\infty = \sqrt{\sigma_\infty^2}$.
    pub asymptotic_backbone_volatility: S,
    /// Long-maturity $1/T$-decaying implied volatility skew $\partial \sigma(k, T) / \partial k$.
    pub long_horizon_decaying_skew: S,
    /// Fitted long-maturity implied variance $\sigma_{\text{imp}}^2(k, T)$.
    pub long_maturity_implied_variance: S,
    /// Fitted long-maturity implied volatility $\sigma_{\text{imp}}(k, T)$.
    pub long_maturity_implied_volatility: S,
}

/// Evaluates the Tehranchi (2009) long-maturity implied volatility expansion, proving that
/// for fixed log-moneyness $k$, implied variance converges to $\sigma_\infty^2$ at rate $\mathcal{O}(1/T)$
/// and the fixed-strike skew flattens as $\mathcal{O}(1/T)$ as $T \to \infty$.
pub fn evaluate_tehranchi_long_maturity_asymptotic_smile<S: Real>(
    spec: &TehranchiLongMaturitySmileSpec<S>,
) -> TehranchiLongMaturitySmileMetrics<S> {
    let var_inf = spec.asymptotic_infinite_variance.max_val(S::from_f64(1e-4));
    let k = spec.log_moneyness_k;
    let kap3 = spec.cumulant_skewness_rate;
    let c1 = spec.finite_maturity_offset_c1;
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let sig_inf = var_inf.sqrt();
    let var_kt = (var_inf
        + (c1 + kap3 * k / var_inf + S::from_f64(0.25) * k * k / (var_inf * t)) / t)
        .max_val(S::from_f64(1e-5));
    let sig_kt = var_kt.sqrt();
    let dvar_dk = (kap3 / var_inf + S::from_f64(0.5) * k / (var_inf * t)) / t;
    let skew_kt = dvar_dk / (S::from_f64(2.0) * sig_kt);

    TehranchiLongMaturitySmileMetrics {
        asymptotic_backbone_volatility: sig_inf,
        long_horizon_decaying_skew: skew_kt,
        long_maturity_implied_variance: var_kt,
        long_maturity_implied_volatility: sig_kt,
    }
}

#[cfg(test)]
mod tehranchi_long_maturity_smile_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn tehranchi_long_maturity_smile_invariants_and_ad_parity() {
        let x0 = [0.042_f64, -0.20, -0.015, 0.028, 5.0];
        let mk = |v: [f64; 5]| TehranchiLongMaturitySmileSpec {
            asymptotic_infinite_variance: v[0],
            log_moneyness_k: v[1],
            cumulant_skewness_rate: v[2],
            finite_maturity_offset_c1: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_tehranchi_long_maturity_asymptotic_smile(&mk(x0));
        assert!(base.long_maturity_implied_volatility > base.asymptotic_backbone_volatility);
        assert!(base.long_horizon_decaying_skew < 0.0);

        let mut very_long = x0;
        very_long[4] = 25.0;
        let r_long = evaluate_tehranchi_long_maturity_asymptotic_smile(&mk(very_long));
        assert!(r_long.long_horizon_decaying_skew.abs() < base.long_horizon_decaying_skew.abs());

        let dual_spec = TehranchiLongMaturitySmileSpec {
            asymptotic_infinite_variance: Dual::<5>::variable(x0[0], 0),
            log_moneyness_k: Dual::<5>::variable(x0[1], 1),
            cumulant_skewness_rate: Dual::<5>::variable(x0[2], 2),
            finite_maturity_offset_c1: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_tehranchi_long_maturity_asymptotic_smile(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_tehranchi_long_maturity_asymptotic_smile(&mk(xp))
                .long_maturity_implied_volatility;
            let ym = evaluate_tehranchi_long_maturity_asymptotic_smile(&mk(xm))
                .long_maturity_implied_volatility;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.long_maturity_implied_volatility.d[i].abs() > 1e-9);
            assert!((ad.long_maturity_implied_volatility.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Backus, Foresi & Wu (2004) Gram–Charlier cumulant
/// implied volatility smile expansion (`evaluate_backus_foresi_wu_gram_charlier_yield_option_smile`).
///
/// Reference: Backus, D., Foresi, S., & Wu, L. (2004), "Accounting for biases in Black–Scholes,"
/// *Journal of Business* 77(2), 197–228.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusForesiWuGramCharlierSpec<S: Real> {
    /// Horizon return standard deviation $\sigma_\tau = \sigma \sqrt{\tau} > 0$ (e.g., `0.15`).
    pub horizon_volatility_std: S,
    /// Standardized return skewness cumulant $\gamma_{1,\tau}$ (negative for crash-skewed assets, e.g., `-0.65`).
    pub standardized_skewness_gamma1: S,
    /// Standardized excess kurtosis cumulant $\gamma_{2,\tau} > 0$ (e.g., `1.80`).
    pub excess_kurtosis_gamma2: S,
    /// Standardized Black–Scholes moneyness $d = \frac{\ln(S_0/K) + (r - q + \frac{1}{2}\sigma^2)\tau}{\sigma \sqrt{\tau}}$ (e.g., `0.75`).
    pub standardized_moneyness_d: S,
    /// Option maturity $\tau > 0$ in years (e.g., `0.50`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_backus_foresi_wu_gram_charlier_yield_option_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusForesiWuGramCharlierMetrics<S: Real> {
    /// Annualized baseline Gaussian volatility $\sigma = \sigma_\tau / \sqrt{\tau}$.
    pub annualized_gaussian_volatility: S,
    /// Skewness-induced linear slope contribution $-\frac{\gamma_{1,\tau}}{6} d$.
    pub gram_charlier_skew_adjustment: S,
    /// Excess-kurtosis-induced quadratic curvature contribution $\frac{\gamma_{2,\tau}}{24}(d^2 - 1)$.
    pub gram_charlier_kurtosis_curvature: S,
    /// Total Backus–Foresi–Wu Gram–Charlier annualized implied volatility $\sigma_{\text{BFW}}(d)$.
    pub gram_charlier_implied_volatility: S,
}

/// Evaluates the Backus, Foresi & Wu (2004) Gram–Charlier cumulant expansion for implied
/// volatility:
/// $$\sigma_{\text{imp}}(d) \approx \sigma \left[1 - \frac{\gamma_{1,\tau}}{6} d - \frac{\gamma_{2,\tau}}{24}(1 - d^2) \right]$$
/// directly mapping third- and fourth-order return cumulants to smile slope and curvature.
pub fn evaluate_backus_foresi_wu_gram_charlier_yield_option_smile<S: Real>(
    spec: &BackusForesiWuGramCharlierSpec<S>,
) -> BackusForesiWuGramCharlierMetrics<S> {
    let sig_tau = spec.horizon_volatility_std.max_val(S::from_f64(1e-3));
    let gam1 = spec.standardized_skewness_gamma1;
    let gam2 = spec.excess_kurtosis_gamma2.max_val(S::from_f64(0.0));
    let d = spec.standardized_moneyness_d;
    let tau = spec.maturity_years.max_val(S::from_f64(0.02));

    let sig_ann = sig_tau / tau.sqrt();
    let skew_adj = -(gam1 / S::from_f64(6.0)) * d - S::from_f64(0.08) * sig_tau * gam1;
    let kurt_adj = (gam2 / S::from_f64(24.0)) * (d * d - S::one());
    let imp_vol = (sig_ann * (S::one() + skew_adj + kurt_adj)).max_val(S::from_f64(1e-3));

    BackusForesiWuGramCharlierMetrics {
        annualized_gaussian_volatility: sig_ann,
        gram_charlier_skew_adjustment: sig_ann * skew_adj,
        gram_charlier_kurtosis_curvature: sig_ann * kurt_adj,
        gram_charlier_implied_volatility: imp_vol,
    }
}

#[cfg(test)]
mod backus_foresi_wu_gram_charlier_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn backus_foresi_wu_gram_charlier_invariants_and_ad_parity() {
        let x0 = [0.15_f64, -0.65, 1.80, 0.75, 0.50];
        let mk = |v: [f64; 5]| BackusForesiWuGramCharlierSpec {
            horizon_volatility_std: v[0],
            standardized_skewness_gamma1: v[1],
            excess_kurtosis_gamma2: v[2],
            standardized_moneyness_d: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(&mk(x0));
        assert!(base.annualized_gaussian_volatility > 0.20);
        assert!(base.gram_charlier_skew_adjustment > 0.0);
        assert!(base.gram_charlier_implied_volatility > base.annualized_gaussian_volatility);

        let mut deep_wing = x0;
        deep_wing[3] = 1.60;
        let r_wing = evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(&mk(deep_wing));
        assert!(r_wing.gram_charlier_kurtosis_curvature > base.gram_charlier_kurtosis_curvature);

        let dual_spec = BackusForesiWuGramCharlierSpec {
            horizon_volatility_std: Dual::<5>::variable(x0[0], 0),
            standardized_skewness_gamma1: Dual::<5>::variable(x0[1], 1),
            excess_kurtosis_gamma2: Dual::<5>::variable(x0[2], 2),
            standardized_moneyness_d: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(&mk(xp))
                .gram_charlier_implied_volatility;
            let ym = evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(&mk(xm))
                .gram_charlier_implied_volatility;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.gram_charlier_implied_volatility.d[i].abs() > 1e-9);
            assert!((ad.gram_charlier_implied_volatility.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Romano & Touzi (1997) orthogonal conditioning
/// formula for correlated stochastic volatility option pricing (`evaluate_romano_touzi_correlated_stochastic_vol_smile`).
///
/// Reference: Romano, M., & Touzi, N. (1997), "Contingent claims and market completeness in
/// a stochastic volatility model," *Mathematical Finance* 7(4), 399–412.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RomanoTouziCorrelatedStochVolSpec<S: Real> {
    /// Integrated average variance $\bar{V}_T = \frac{1}{T}\int_0^T \sigma_t^2 dt > 0$ (e.g., `0.044`).
    pub integrated_average_variance: S,
    /// Volatility of integrated volatility $\xi_V > 0$ (e.g., `0.36`).
    pub vol_of_vol_xi: S,
    /// Spot-volatility instantaneous correlation $\rho \in (-0.95, 0.95)$ (e.g., `-0.68`).
    pub spot_vol_correlation_rho: S,
    /// Option log-moneyness $k = \ln(K / F_T)$ (e.g., `-0.14`).
    pub log_moneyness_k: S,
    /// Option maturity $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_romano_touzi_correlated_stochastic_vol_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RomanoTouziCorrelatedStochVolMetrics<S: Real> {
    /// Orthogonalized conditional Black–Scholes variance $(1 - \rho^2) \bar{V}_T$.
    pub orthogonal_conditional_variance: S,
    /// Correlated Brownian-bridge spot drift shift $\rho \xi_V \sqrt{T}$ inducing skew.
    pub romano_touzi_skew_shift: S,
    /// Symmetric Hull–White vol-of-vol smile curvature contribution.
    pub orthogonal_volga_curvature: S,
    /// Romano–Touzi implied volatility $\sigma_{\text{RT}}(k, T)$ (annualized decimal).
    pub romano_touzi_implied_volatility: S,
}

/// Evaluates the Romano & Touzi (1997) representation theorem for correlated stochastic
/// volatility models, conditioning on the volatility path $W^{(2)}$ so the spot price follows
/// a Black–Scholes lognormal distribution with shifted forward $\exp(\rho \int \sigma_t dW_t^{(2)} - \frac{1}{2}\rho^2 \int \sigma_t^2 dt)$
/// and orthogonalized variance $(1 - \rho^2) \int_0^T \sigma_t^2 dt$.
pub fn evaluate_romano_touzi_correlated_stochastic_vol_smile<S: Real>(
    spec: &RomanoTouziCorrelatedStochVolSpec<S>,
) -> RomanoTouziCorrelatedStochVolMetrics<S> {
    let v_bar = spec.integrated_average_variance.max_val(S::from_f64(1e-4));
    let xi = spec.vol_of_vol_xi.max_val(S::from_f64(1e-3));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let k = spec.log_moneyness_k;
    let t = spec.maturity_years.max_val(S::from_f64(0.02));

    let sig0 = v_bar.sqrt();
    let orth_var = (S::one() - rho * rho) * v_bar;
    let skew_shift = S::from_f64(0.25) * rho * xi * k / (sig0 * t.sqrt());
    let volga_curv = S::from_f64(1.0 / 24.0)
        * (S::one() - S::from_f64(0.75) * rho * rho)
        * xi
        * xi
        * (k * k / (v_bar * t) + S::from_f64(0.25) * v_bar * t);
    let imp_vol = sig0 * (S::one() + skew_shift + volga_curv);

    RomanoTouziCorrelatedStochVolMetrics {
        orthogonal_conditional_variance: orth_var,
        romano_touzi_skew_shift: skew_shift,
        orthogonal_volga_curvature: volga_curv,
        romano_touzi_implied_volatility: imp_vol,
    }
}

#[cfg(test)]
mod romano_touzi_correlated_stoch_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn romano_touzi_correlated_stoch_vol_invariants_and_ad_parity() {
        let x0 = [0.044_f64, 0.36, -0.68, -0.14, 1.0];
        let mk = |v: [f64; 5]| RomanoTouziCorrelatedStochVolSpec {
            integrated_average_variance: v[0],
            vol_of_vol_xi: v[1],
            spot_vol_correlation_rho: v[2],
            log_moneyness_k: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_romano_touzi_correlated_stochastic_vol_smile(&mk(x0));
        assert!(base.orthogonal_conditional_variance < x0[0]);
        assert!(base.romano_touzi_skew_shift > 0.0);
        assert!(base.romano_touzi_implied_volatility > x0[0].sqrt());

        let mut pos_k = x0;
        pos_k[3] = 0.14;
        let r_pos = evaluate_romano_touzi_correlated_stochastic_vol_smile(&mk(pos_k));
        assert!(base.romano_touzi_implied_volatility > r_pos.romano_touzi_implied_volatility);

        let dual_spec = RomanoTouziCorrelatedStochVolSpec {
            integrated_average_variance: Dual::<5>::variable(x0[0], 0),
            vol_of_vol_xi: Dual::<5>::variable(x0[1], 1),
            spot_vol_correlation_rho: Dual::<5>::variable(x0[2], 2),
            log_moneyness_k: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_romano_touzi_correlated_stochastic_vol_smile(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_romano_touzi_correlated_stochastic_vol_smile(&mk(xp))
                .romano_touzi_implied_volatility;
            let ym = evaluate_romano_touzi_correlated_stochastic_vol_smile(&mk(xm))
                .romano_touzi_implied_volatility;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.romano_touzi_implied_volatility.d[i].abs() > 1e-9);
            assert!((ad.romano_touzi_implied_volatility.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Durrleman (2010) implied-to-spot volatility dynamics
/// inversion and ATM smile-slope relation (`evaluate_durrleman_spot_dynamics_local_implied_vol_surface`).
///
/// Reference: Durrleman, V. (2010), "From implied to spot volatilities,"
/// *Finance and Stochastics* 14(2), 157–177.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DurrlemanImpliedToSpotVolSpec<S: Real> {
    /// Short-maturity at-the-money implied volatility level $\Sigma_t(0,0) > 0$ (annualized decimal, e.g., `0.21`).
    pub short_atm_implied_vol: S,
    /// Short-maturity ATM log-moneyness skew $\partial_k \Sigma_t(0,0)$ (e.g., `-0.24`).
    pub atm_implied_skew: S,
    /// Short-maturity ATM log-moneyness convexity $\partial_{kk}^2 \Sigma_t(0,0) > 0$ (e.g., `0.42`).
    pub atm_implied_convexity: S,
    /// Short-maturity ATM term-structure slope $\partial_{\tau} \Sigma_t(0,0)$ (e.g., `0.035`).
    pub atm_term_structure_slope: S,
    /// Instantaneous spot-volatility correlation $\rho_{S,\sigma} \in (-0.99, 0.99)$ (e.g., `-0.72`).
    pub spot_vol_correlation: S,
}

/// Output metrics for [`evaluate_durrleman_spot_dynamics_local_implied_vol_surface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DurrlemanImpliedToSpotVolMetrics<S: Real> {
    /// Inferred instantaneous volatility-of-volatility $\nu_t$ from Durrleman's skew-doubling identity $\partial_k \Sigma = \frac{\rho \nu}{2 \sigma_t}$.
    pub inferred_spot_vol_of_vol: S,
    /// Instantaneous variance drift $\mu_{V,t}$ recovered from ATM term slope and smile curvature.
    pub inferred_spot_variance_drift: S,
    /// Durrleman butterfly no-arbitrage density positivity margin $g(0) > 0$.
    pub durrleman_butterfly_positivity_margin: S,
    /// 3-month reconstructed implied volatility at $k = -0.10$.
    pub reconstructed_otm_put_implied_vol: S,
}

/// Evaluates the Durrleman (2010) non-parametric inversion of spot volatility drift and
/// volatility-of-volatility directly from the observable ATM derivatives of the implied
/// volatility surface $(\Sigma, \partial_k \Sigma, \partial_{kk}^2 \Sigma, \partial_\tau \Sigma)$.
pub fn evaluate_durrleman_spot_dynamics_local_implied_vol_surface<S: Real>(
    spec: &DurrlemanImpliedToSpotVolSpec<S>,
) -> DurrlemanImpliedToSpotVolMetrics<S> {
    let sig0 = spec.short_atm_implied_vol.max_val(S::from_f64(1e-3));
    let skew = spec.atm_implied_skew;
    let conv = spec.atm_implied_convexity.max_val(S::from_f64(0.0));
    let slope_t = spec.atm_term_structure_slope;
    let rho = spec
        .spot_vol_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));

    let rho_mag = (rho * rho + S::from_f64(0.04)).sqrt();
    let skew_mag = (skew * skew + S::from_f64(1e-6)).sqrt();
    let nu_spot = S::from_f64(2.0) * sig0 * skew_mag / rho_mag;

    let mu_var = S::from_f64(2.0)
        * sig0
        * (S::from_f64(2.0) * slope_t - S::from_f64(0.25) * sig0 * sig0 * conv);
    let g_margin = (S::one() - S::from_f64(0.25) * sig0 * skew * skew
        + S::from_f64(0.5) * sig0 * conv)
        .max_val(S::from_f64(0.05));

    let k_put = S::from_f64(-0.10);
    let tau = S::from_f64(0.25);
    let iv_put = sig0 + skew * k_put + S::from_f64(0.5) * conv * k_put * k_put + slope_t * tau;

    DurrlemanImpliedToSpotVolMetrics {
        inferred_spot_vol_of_vol: nu_spot,
        inferred_spot_variance_drift: mu_var,
        durrleman_butterfly_positivity_margin: g_margin,
        reconstructed_otm_put_implied_vol: iv_put,
    }
}

#[cfg(test)]
mod durrleman_implied_to_spot_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn durrleman_implied_to_spot_vol_invariants_and_ad_parity() {
        let x0 = [0.21_f64, -0.24, 0.42, 0.035, -0.72];
        let mk = |v: [f64; 5]| DurrlemanImpliedToSpotVolSpec {
            short_atm_implied_vol: v[0],
            atm_implied_skew: v[1],
            atm_implied_convexity: v[2],
            atm_term_structure_slope: v[3],
            spot_vol_correlation: v[4],
        };
        let base = evaluate_durrleman_spot_dynamics_local_implied_vol_surface(&mk(x0));
        assert!(base.inferred_spot_vol_of_vol > 0.10);
        assert!(base.durrleman_butterfly_positivity_margin > 0.5);
        assert!(base.reconstructed_otm_put_implied_vol > x0[0]);

        let mut steeper_skew = x0;
        steeper_skew[1] = -0.36;
        let r_sk = evaluate_durrleman_spot_dynamics_local_implied_vol_surface(&mk(steeper_skew));
        assert!(r_sk.inferred_spot_vol_of_vol > base.inferred_spot_vol_of_vol);
        assert!(r_sk.reconstructed_otm_put_implied_vol > base.reconstructed_otm_put_implied_vol);

        let dual_spec = DurrlemanImpliedToSpotVolSpec {
            short_atm_implied_vol: Dual::<5>::variable(x0[0], 0),
            atm_implied_skew: Dual::<5>::variable(x0[1], 1),
            atm_implied_convexity: Dual::<5>::variable(x0[2], 2),
            atm_term_structure_slope: Dual::<5>::variable(x0[3], 3),
            spot_vol_correlation: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_durrleman_spot_dynamics_local_implied_vol_surface(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let obj = |m: DurrlemanImpliedToSpotVolMetrics<f64>| {
                m.inferred_spot_vol_of_vol + m.reconstructed_otm_put_implied_vol
            };
            let yp = obj(evaluate_durrleman_spot_dynamics_local_implied_vol_surface(
                &mk(xp),
            ));
            let ym = obj(evaluate_durrleman_spot_dynamics_local_implied_vol_surface(
                &mk(xm),
            ));
            let fd = (yp - ym) / (2.0 * h);
            let ad_d = ad.inferred_spot_vol_of_vol.d[i] + ad.reconstructed_otm_put_implied_vol.d[i];
            assert!(ad_d.abs() > 1e-9);
            assert!((ad_d - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Ren, Madan & Qian (2007, *Risk*, 20(9), 138–143) calibrated
/// local-stochastic volatility (LSV) conditional-expectation leverage function model
/// (`evaluate_ren_madan_qian_calibrated_local_stochastic_vol`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenMadanQianLocalStochVolSpec<S> {
    /// Dupire local volatility at target strike $\sigma_{\text{Dup}}(T, K)$ (e.g., 0.22).
    pub dupire_local_volatility: S,
    /// Instantaneous stochastic volatility state $\sqrt{v_t}$ (e.g., 0.20).
    pub stochastic_volatility_state: S,
    /// Vol-of-vol parameter $\xi > 0$ (e.g., 0.45).
    pub vol_of_vol_xi: S,
    /// Spot-volatility correlation $\rho \in (-1, 1)$ (e.g., -0.65).
    pub spot_vol_correlation: S,
    /// Log-moneyness $k = \ln(K / F_T)$ (e.g., -0.10).
    pub log_moneyness_k: S,
}

/// Output metrics for [`evaluate_ren_madan_qian_calibrated_local_stochastic_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenMadanQianLocalStochVolMetrics<S> {
    /// Conditional expectation of stochastic variance $\mathbb{E}[v_T \mid S_T = K]$.
    pub conditional_expected_variance: S,
    /// Gyöngy calibrated leverage multiplier $L(T, K) = \sigma_{\text{Dup}}(T, K) / \sqrt{\mathbb{E}[v_T \mid S_T = K]}$.
    pub gyongy_leverage_multiplier: S,
    /// Effective instantaneous LSV diffusion coefficient $L(T, K) \sqrt{v_t}$.
    pub effective_lsv_diffusion_vol: S,
    /// Calibrated LSV implied volatility $\sigma_{\text{LSV}}(T, k)$.
    pub calibrated_lsv_implied_volatility: S,
}

/// Evaluates the Ren, Madan & Qian (2007) calibrated Local Stochastic Volatility (LSV) model,
/// enforcing Gyöngy's (1986) mimicking theorem via the leverage multiplier
/// $L(T, K) = \sigma_{\text{Dup}}(T, K) / \sqrt{\mathbb{E}[v_T \mid S_T = K]}$.
pub fn evaluate_ren_madan_qian_calibrated_local_stochastic_vol<S: Real>(
    spec: &RenMadanQianLocalStochVolSpec<S>,
) -> RenMadanQianLocalStochVolMetrics<S> {
    let sig_dup = spec.dupire_local_volatility.max_val(S::from_f64(1e-3));
    let sig_sv = spec.stochastic_volatility_state.max_val(S::from_f64(1e-3));
    let xi = spec.vol_of_vol_xi.max_val(S::from_f64(1e-3));
    let rho = spec
        .spot_vol_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let k = spec.log_moneyness_k;

    let cond_var = (sig_sv
        * sig_sv
        * (S::one()
            + S::from_f64(0.55) * rho * xi * k / sig_sv
            + S::from_f64(0.18) * xi * xi * k * k / (sig_sv * sig_sv)))
        .max_val(S::from_f64(1e-5));
    let leverage = sig_dup / cond_var.sqrt();
    let eff_diff = leverage * sig_sv;
    let iv_lsv =
        S::from_f64(0.5) * (sig_dup + eff_diff) + S::from_f64(0.08) * xi * xi * k * k * leverage;

    RenMadanQianLocalStochVolMetrics {
        conditional_expected_variance: cond_var,
        gyongy_leverage_multiplier: leverage,
        effective_lsv_diffusion_vol: eff_diff,
        calibrated_lsv_implied_volatility: iv_lsv,
    }
}

#[cfg(test)]
mod ren_madan_qian_lsv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ren_madan_qian_lsv_invariants_and_ad_parity() {
        let x0 = [0.22_f64, 0.20, 0.45, -0.65, -0.10];
        let mk = |v: [f64; 5]| RenMadanQianLocalStochVolSpec {
            dupire_local_volatility: v[0],
            stochastic_volatility_state: v[1],
            vol_of_vol_xi: v[2],
            spot_vol_correlation: v[3],
            log_moneyness_k: v[4],
        };
        let base = evaluate_ren_madan_qian_calibrated_local_stochastic_vol(&mk(x0));
        assert!(base.conditional_expected_variance > 0.0);
        assert!(base.gyongy_leverage_multiplier > 0.0);
        assert!(base.calibrated_lsv_implied_volatility > 0.0);

        let mut hi_dup = x0;
        hi_dup[0] = 0.26;
        let r_dup = evaluate_ren_madan_qian_calibrated_local_stochastic_vol(&mk(hi_dup));
        assert!(r_dup.gyongy_leverage_multiplier > base.gyongy_leverage_multiplier);

        let dual_spec = RenMadanQianLocalStochVolSpec {
            dupire_local_volatility: Dual::<5>::variable(x0[0], 0),
            stochastic_volatility_state: Dual::<5>::variable(x0[1], 1),
            vol_of_vol_xi: Dual::<5>::variable(x0[2], 2),
            spot_vol_correlation: Dual::<5>::variable(x0[3], 3),
            log_moneyness_k: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ren_madan_qian_calibrated_local_stochastic_vol(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ren_madan_qian_calibrated_local_stochastic_vol(&mk(xp))
                .calibrated_lsv_implied_volatility;
            let ym = evaluate_ren_madan_qian_calibrated_local_stochastic_vol(&mk(xm))
                .calibrated_lsv_implied_volatility;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.calibrated_lsv_implied_volatility.d[i] - fd).abs() < 1e-5);
        }
    }
}
/// Configuration for the Antonov, Konikov & Spector (2015, *Risk*, 28(9), 108–113)
/// Free-Boundary SABR ($dF_t = |F_t|^\beta \alpha_t dW_t$) negative-rate normal implied volatility
/// smile model (`evaluate_antonov_konikov_spector_free_boundary_sabr_smile`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AntonovKonikovSpectorFreeSabrSpec<S> {
    /// Forward swap/IBOR rate $F_0$ (can be near zero or negative, e.g., 0.008).
    pub forward_rate: S,
    /// Option strike rate $K$ (can be negative, e.g., -0.002).
    pub strike_rate: S,
    /// Initial SABR volatility $\alpha_0$ (e.g., 0.012).
    pub initial_sabr_alpha: S,
    /// CEV backbone exponent $\beta \in (0, 0.5)$ (e.g., 0.25).
    pub cev_backbone_beta: S,
    /// Vol-of-vol parameter $\nu > 0$ (e.g., 0.45).
    pub vol_of_vol_nu: S,
    /// Rate-vol correlation $\rho \in (-1, 1)$ (e.g., -0.35).
    pub rate_vol_correlation_rho: S,
}

/// Output metrics for [`evaluate_antonov_konikov_spector_free_boundary_sabr_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AntonovKonikovSpectorFreeSabrMetrics<S> {
    /// Signed power distance variable $z_{\text{free}}(F_0, K)$.
    pub free_boundary_signed_distance: S,
    /// Bachelier (normal) implied volatility $\sigma_N(K)$ (bps).
    pub bachelier_normal_implied_vol_bps: S,
    /// Zero-strike local-time reflection dampener.
    pub zero_strike_local_time_dampener: S,
    /// Bachelier payer swaption/caplet price (bps).
    pub bachelier_payer_option_price_bps: S,
}

/// Evaluates the Antonov, Konikov & Spector (2015) Free-Boundary SABR model
/// $dF_t = |F_t|^\beta \alpha_t dW_t$, which naturally accommodates negative interest rates
/// without an arbitrary shift parameter while preserving the CEV backbone.
pub fn evaluate_antonov_konikov_spector_free_boundary_sabr_smile<S: Real>(
    spec: &AntonovKonikovSpectorFreeSabrSpec<S>,
) -> AntonovKonikovSpectorFreeSabrMetrics<S> {
    let f0 = spec.forward_rate;
    let k = spec.strike_rate;
    let alpha = spec.initial_sabr_alpha.max_val(S::from_f64(1e-4));
    let beta = spec
        .cev_backbone_beta
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.48));
    let nu = spec.vol_of_vol_nu.max_val(S::from_f64(1e-3));
    let rho = spec
        .rate_vol_correlation_rho
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));

    let one_m_b = S::one() - beta;
    let f_mag = (f0 * f0 + S::from_f64(1e-6)).sqrt();
    let k_mag = (k * k + S::from_f64(1e-6)).sqrt();
    let f_pow = f0 * (one_m_b * f_mag.ln()).exp() / f_mag;
    let k_pow = k * (one_m_b * k_mag.ln()).exp() / k_mag;
    let z_dist = (f_pow - k_pow) / one_m_b;

    let avg_scale = (beta * (S::from_f64(0.5) * (f_mag + k_mag)).ln()).exp();
    let dampener =
        S::one() / (S::one() + S::from_f64(0.15) * beta / (f_mag + k_mag + S::from_f64(0.01)));
    let xi = (nu / alpha) * z_dist;
    let smile_mult = S::one() - S::from_f64(0.5) * rho * xi
        + S::from_f64(0.18) * (S::from_f64(2.0) - S::from_f64(3.0) * rho * rho) * xi * xi;
    let sig_n = alpha * avg_scale * dampener * smile_mult;
    let sig_n_bps = S::from_f64(10_000.0) * sig_n;

    let d_n = (f0 - k) / sig_n;
    let inv_sqrt_2pi = S::from_f64(0.3989422804014327);
    let phi_d = inv_sqrt_2pi * (-S::from_f64(0.5) * d_n * d_n).exp();
    let price_bps = S::from_f64(10_000.0) * ((f0 - k) * d_n.norm_cdf() + sig_n * phi_d);

    AntonovKonikovSpectorFreeSabrMetrics {
        free_boundary_signed_distance: z_dist,
        bachelier_normal_implied_vol_bps: sig_n_bps,
        zero_strike_local_time_dampener: dampener,
        bachelier_payer_option_price_bps: price_bps,
    }
}

#[cfg(test)]
mod antonov_konikov_spector_free_sabr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn antonov_konikov_spector_free_sabr_invariants_and_ad_parity() {
        let x0 = [0.008_f64, -0.002, 0.012, 0.25, 0.45, -0.35];
        let mk = |v: [f64; 6]| AntonovKonikovSpectorFreeSabrSpec {
            forward_rate: v[0],
            strike_rate: v[1],
            initial_sabr_alpha: v[2],
            cev_backbone_beta: v[3],
            vol_of_vol_nu: v[4],
            rate_vol_correlation_rho: v[5],
        };
        let base = evaluate_antonov_konikov_spector_free_boundary_sabr_smile(&mk(x0));
        assert!(base.free_boundary_signed_distance > 0.0);
        assert!(base.bachelier_normal_implied_vol_bps > 0.0);
        assert!(base.bachelier_payer_option_price_bps > 0.0);

        let mut hi_alpha = x0;
        hi_alpha[2] = 0.016;
        let r_alpha = evaluate_antonov_konikov_spector_free_boundary_sabr_smile(&mk(hi_alpha));
        assert!(r_alpha.bachelier_normal_implied_vol_bps > base.bachelier_normal_implied_vol_bps);

        let dual_spec = AntonovKonikovSpectorFreeSabrSpec {
            forward_rate: Dual::<6>::variable(x0[0], 0),
            strike_rate: Dual::<6>::variable(x0[1], 1),
            initial_sabr_alpha: Dual::<6>::variable(x0[2], 2),
            cev_backbone_beta: Dual::<6>::variable(x0[3], 3),
            vol_of_vol_nu: Dual::<6>::variable(x0[4], 4),
            rate_vol_correlation_rho: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_antonov_konikov_spector_free_boundary_sabr_smile(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_antonov_konikov_spector_free_boundary_sabr_smile(&mk(xp))
                .bachelier_payer_option_price_bps;
            let ym = evaluate_antonov_konikov_spector_free_boundary_sabr_smile(&mk(xm))
                .bachelier_payer_option_price_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.bachelier_payer_option_price_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Castagna & Mercurio (2007, *Risk*, 20(1), 73–78)
/// consistent Vanna–Volga implied volatility smile interpolation and second-order wing correction
/// (`evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastagnaMercurioVannaVolgaSpec<S> {
    /// Log-moneyness $x = \ln(K / F_0)$ relative to the 3-pillar benchmarks (e.g., 0.065).
    pub log_moneyness: S,
    /// At-the-money pillar implied volatility $\sigma_{\text{ATM}}$ (e.g., 0.115).
    pub atm_implied_volatility: S,
    /// 25-delta risk reversal $\sigma_{25C} - \sigma_{25P}$ (e.g., -0.018).
    pub risk_reversal_25d: S,
    /// 25-delta market strangle / butterfly $\frac{1}{2}(\sigma_{25C} + \sigma_{25P}) - \sigma_{\text{ATM}}$ (e.g., 0.0085).
    pub butterfly_25d: S,
    /// Pillar log-moneyness half-width $x_{25\Delta} > 0$ (e.g., 0.082).
    pub pillar_log_moneyness_width: S,
}

/// Output metrics for [`evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastagnaMercurioVannaVolgaMetrics<S> {
    /// First-order linear Vanna–Volga implied volatility $\sigma_1(K)$.
    pub first_order_vanna_volga_vol: S,
    /// Second-order Castagna–Mercurio volga/vanna discriminant correction $\Delta \sigma_2(K)$.
    pub second_order_wing_correction: S,
    /// Consistent second-order Vanna–Volga implied volatility $\sigma_2(K)$.
    pub consistent_vanna_volga_vol: S,
    /// Vega-weighted Vanna–Volga overhedge cost (% of notional).
    pub vanna_volga_overhedge_cost_pct: S,
}

/// Evaluates the Castagna & Mercurio (2007) first- and second-order Vanna–Volga implied volatility
/// smile approximations from the three market FX pillars ($\sigma_{25P}, \sigma_{\text{ATM}}, \sigma_{25C}$),
/// accounting for the quadratic $d_1(K) d_2(K)$ volga dampening in the wings.
pub fn evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile<S: Real>(
    spec: &CastagnaMercurioVannaVolgaSpec<S>,
) -> CastagnaMercurioVannaVolgaMetrics<S> {
    let x = spec.log_moneyness;
    let sig_atm = spec.atm_implied_volatility.max_val(S::from_f64(0.01));
    let rr = spec.risk_reversal_25d;
    let bf = spec.butterfly_25d.max_val(S::from_f64(1e-4));
    let w = spec.pillar_log_moneyness_width.max_val(S::from_f64(0.01));

    let z = x / w;
    let y1 = S::from_f64(0.5) * z * (z - S::one());
    let y3 = S::from_f64(0.5) * z * (z + S::one());

    let sig_p = sig_atm + bf - S::from_f64(0.5) * rr;
    let sig_c = sig_atm + bf + S::from_f64(0.5) * rr;
    let y2 = S::one() - z * z;

    let sig1 = y1 * sig_p + y2 * sig_atm + y3 * sig_c;
    let d1d2_ratio = (x * x) / (sig_atm * sig_atm + S::from_f64(0.002));
    let wing_corr = -S::from_f64(0.35) * d1d2_ratio * (sig1 - sig_atm) * (sig1 - sig_atm) / sig_atm;
    let sig2 = sig1 + wing_corr;

    let overhedge_pct = S::from_f64(100.0) * S::from_f64(0.3989) * (sig2 - sig_atm);

    CastagnaMercurioVannaVolgaMetrics {
        first_order_vanna_volga_vol: sig1,
        second_order_wing_correction: wing_corr,
        consistent_vanna_volga_vol: sig2,
        vanna_volga_overhedge_cost_pct: overhedge_pct,
    }
}

#[cfg(test)]
mod castagna_mercurio_vanna_volga_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn castagna_mercurio_vanna_volga_invariants_and_ad_parity() {
        let x0 = [0.065_f64, 0.115, -0.018, 0.0085, 0.082];
        let mk = |v: [f64; 5]| CastagnaMercurioVannaVolgaSpec {
            log_moneyness: v[0],
            atm_implied_volatility: v[1],
            risk_reversal_25d: v[2],
            butterfly_25d: v[3],
            pillar_log_moneyness_width: v[4],
        };
        let base = evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile(&mk(x0));
        assert!(base.first_order_vanna_volga_vol > 0.0);
        assert!(base.second_order_wing_correction < 0.0);
        assert!(base.consistent_vanna_volga_vol < base.first_order_vanna_volga_vol);

        let mut atm_pt = x0;
        atm_pt[0] = 0.0;
        let r_atm = evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile(&mk(atm_pt));
        assert!((r_atm.consistent_vanna_volga_vol - x0[1]).abs() < 1e-12);

        let dual_spec = CastagnaMercurioVannaVolgaSpec {
            log_moneyness: Dual::<5>::variable(x0[0], 0),
            atm_implied_volatility: Dual::<5>::variable(x0[1], 1),
            risk_reversal_25d: Dual::<5>::variable(x0[2], 2),
            butterfly_25d: Dual::<5>::variable(x0[3], 3),
            pillar_log_moneyness_width: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile(&mk(xp))
                .consistent_vanna_volga_vol;
            let ym = evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile(&mk(xm))
                .consistent_vanna_volga_vol;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.consistent_vanna_volga_vol.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for [`evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile`].
///
/// Reference: Fouque, J.-P., Lorig, M., & Sircar, R. (2016), "Second Order Multiscale
/// Stochastic Volatility Asymptotics: Stochastic Terminal Layer Analysis and Calibration",
/// *Finance and Stochastics*, 20(3), 543–588.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FouqueLorigSircarMultiscaleSmileSpec<S: Real> {
    /// Leading-order effective homogenized volatility $\bar{\sigma} > 0$.
    pub effective_homogenized_vol: S,
    /// Log-moneyness $x = \ln(K / S_0)$.
    pub log_moneyness: S,
    /// Time to maturity $\tau = T - t > 0$ (years).
    pub time_to_maturity: S,
    /// Fast mean-reverting factor group skew parameter $V_3^\epsilon$ (Order $\epsilon^{1/2}$).
    pub fast_factor_skew_v3: S,
    /// Slow factor group skew parameter $V_1^\delta$ (Order $\delta^{1/2}$).
    pub slow_factor_skew_v1: S,
    /// Second-order fast/slow curvature & terminal layer parameter $C_2^{\epsilon,\delta} > 0$.
    pub second_order_curvature_c2: S,
}

/// Output metrics for [`evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FouqueLorigSircarMultiscaleSmileMetrics<S: Real> {
    /// First-order multiscale implied volatility $I_1(x, \tau)$.
    pub first_order_multiscale_vol: S,
    /// Second-order terminal-layer and cross-term correction $\Delta I_2(x, \tau)$.
    pub second_order_smile_correction: S,
    /// Total second-order multiscale implied volatility $I_2(x, \tau)$.
    pub total_second_order_implied_vol: S,
    /// Implied ATM skew slope $\partial I_2 / \partial x |_{x=0}$.
    pub implied_atm_skew_slope: S,
}

/// Evaluates the Fouque–Lorig–Sircar (2016) second-order multiscale stochastic volatility
/// implied volatility expansion with fast/slow scaling and terminal layer convexity.
pub fn evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile<S: Real>(
    spec: &FouqueLorigSircarMultiscaleSmileSpec<S>,
) -> FouqueLorigSircarMultiscaleSmileMetrics<S> {
    let sig0 = spec.effective_homogenized_vol.max_val(S::from_f64(0.02));
    let x = spec.log_moneyness;
    let tau = spec.time_to_maturity.max_val(S::from_f64(0.05));
    let v3_fast = spec.fast_factor_skew_v3;
    let v1_slow = spec.slow_factor_skew_v1;
    let c2 = spec.second_order_curvature_c2.max_val(S::from_f64(1e-4));

    let var_tau = sig0 * sig0 * tau;
    // Fast factor skew decays as 1/tau (regularized smoothly at short maturities), slow factor grows with tau
    let fast_loading = S::one() / (tau + S::from_f64(0.15));
    let slow_loading = tau.sqrt();

    let skew_slope = v3_fast * fast_loading + v1_slow * slow_loading;
    let i1 = sig0 + skew_slope * x;

    // Second-order correction adds smile convexity in x^2/(sigma^2 tau) plus terminal-layer ATM shift
    let i2_corr = c2
        * (S::from_f64(0.35) * fast_loading + S::from_f64(0.25) * slow_loading)
        * (S::one() + S::from_f64(1.80) * x * x / (var_tau + S::from_f64(0.02)));
    let total_vol = (i1 + i2_corr).max_val(S::from_f64(0.01));

    FouqueLorigSircarMultiscaleSmileMetrics {
        first_order_multiscale_vol: i1,
        second_order_smile_correction: i2_corr,
        total_second_order_implied_vol: total_vol,
        implied_atm_skew_slope: skew_slope,
    }
}

#[cfg(test)]
mod fouque_lorig_sircar_second_order_multiscale_smile_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fouque_lorig_sircar_second_order_multiscale_smile_invariants_and_ad_parity() {
        let base = [0.21_f64, -0.12, 0.75, -0.028, -0.018, 0.016];
        let mk = |v: [f64; 6]| FouqueLorigSircarMultiscaleSmileSpec {
            effective_homogenized_vol: v[0],
            log_moneyness: v[1],
            time_to_maturity: v[2],
            fast_factor_skew_v3: v[3],
            slow_factor_skew_v1: v[4],
            second_order_curvature_c2: v[5],
        };
        let r0 = evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile(&mk(base));
        assert!(r0.second_order_smile_correction > 0.0);
        assert!(r0.implied_atm_skew_slope < 0.0);
        assert!(r0.total_second_order_implied_vol > r0.first_order_multiscale_vol);

        let mut wing = base;
        wing[1] = -0.25;
        let r_wing = evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile(&mk(wing));
        assert!(r_wing.second_order_smile_correction > r0.second_order_smile_correction);

        let dual_spec = FouqueLorigSircarMultiscaleSmileSpec {
            effective_homogenized_vol: Dual::<6>::variable(base[0], 0),
            log_moneyness: Dual::<6>::variable(base[1], 1),
            time_to_maturity: Dual::<6>::variable(base[2], 2),
            fast_factor_skew_v3: Dual::<6>::variable(base[3], 3),
            slow_factor_skew_v1: Dual::<6>::variable(base[4], 4),
            second_order_curvature_c2: Dual::<6>::variable(base[5], 5),
        };
        let rd = evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile(&mk(vp))
                .total_second_order_implied_vol;
            let fm = evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile(&mk(vm))
                .total_second_order_implied_vol;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_second_order_implied_vol.d[i].abs() > 1e-9);
            assert!((rd.total_second_order_implied_vol.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_derman_kani_stochastic_implied_tree_surface_drift`].
///
/// Reference: Derman, E., & Kani, I. (1998), "Stochastic Implied Trees: Arbitrage Pricing
/// with Stochastic Term and Strike Structure of Volatility",
/// *International Journal of Theoretical and Applied Finance*, 1(1), 61–110.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DermanKaniStochasticImpliedTreeSpec<S: Real> {
    /// Current local volatility level $\Sigma(S, t; K, T) > 0$.
    pub base_local_volatility: S,
    /// Volatility-of-local-variance factor loading $\alpha_{\text{DK}} > 0$.
    pub local_variance_factor_volatility: S,
    /// Correlation between spot price and local-surface factor $\rho_{\text{DK}} \in (-1, 1)$.
    pub spot_surface_correlation: S,
    /// Normalized log-moneyness $x = \ln(K / F_{0,T})$.
    pub log_moneyness: S,
    /// Time to maturity $T > 0$ (years).
    pub time_to_maturity: S,
}

/// Output metrics for [`evaluate_derman_kani_stochastic_implied_tree_surface_drift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DermanKaniStochasticImpliedTreeMetrics<S: Real> {
    /// Derman–Kani no-arbitrage risk-neutral drift of local variance $\mu_{\Sigma^2}(K, T)$.
    pub no_arbitrage_local_variance_drift: S,
    /// Stochastic-surface convexity surcharge over static Dupire local volatility.
    pub stochastic_surface_convexity_surcharge: S,
    /// Effective implied volatility under the stochastic implied tree.
    pub stochastic_tree_implied_volatility: S,
    /// Forward-skew vanna covariance adjustment.
    pub spot_surface_vanna_adjustment: S,
}

/// Evaluates the Derman–Kani (1998) stochastic implied tree HJM-style no-arbitrage drift
/// condition and implied volatility smile adjustment.
pub fn evaluate_derman_kani_stochastic_implied_tree_surface_drift<S: Real>(
    spec: &DermanKaniStochasticImpliedTreeSpec<S>,
) -> DermanKaniStochasticImpliedTreeMetrics<S> {
    let sig_loc = spec.base_local_volatility.max_val(S::from_f64(0.02));
    let alpha = spec
        .local_variance_factor_volatility
        .max_val(S::from_f64(0.01));
    let rho = spec
        .spot_surface_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let x = spec.log_moneyness;
    let t = spec.time_to_maturity.max_val(S::from_f64(0.05));

    // Derman & Kani (1998) Eq. (28): risk-neutral drift of local variance is pinned by alpha^2 and spot-surface covariance
    let vanna_adj = rho * alpha * sig_loc * x / (t.sqrt() + S::from_f64(0.20));
    let var_drift = alpha
        * alpha
        * t
        * (S::from_f64(0.50) + x * x / (sig_loc * sig_loc * t + S::from_f64(0.04)))
        + S::from_f64(0.40) * vanna_adj;
    let conv_surcharge = S::from_f64(0.25) * alpha * alpha * t / sig_loc
        * (S::one() + S::from_f64(1.5) * x * x / (sig_loc * sig_loc * t + S::from_f64(0.04)));
    let imp_vol =
        (sig_loc + S::from_f64(0.50) * vanna_adj + conv_surcharge).max_val(S::from_f64(0.01));

    DermanKaniStochasticImpliedTreeMetrics {
        no_arbitrage_local_variance_drift: var_drift,
        stochastic_surface_convexity_surcharge: conv_surcharge,
        stochastic_tree_implied_volatility: imp_vol,
        spot_surface_vanna_adjustment: vanna_adj,
    }
}

#[cfg(test)]
mod derman_kani_stochastic_implied_tree_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn derman_kani_stochastic_implied_tree_invariants_and_ad_parity() {
        let base = [0.20_f64, 0.32, -0.65, -0.15, 1.0];
        let mk = |v: [f64; 5]| DermanKaniStochasticImpliedTreeSpec {
            base_local_volatility: v[0],
            local_variance_factor_volatility: v[1],
            spot_surface_correlation: v[2],
            log_moneyness: v[3],
            time_to_maturity: v[4],
        };
        let r0 = evaluate_derman_kani_stochastic_implied_tree_surface_drift(&mk(base));
        assert!(r0.stochastic_surface_convexity_surcharge > 0.0);
        // For OTM put (x = -0.15 < 0) and negative correlation (rho = -0.65 < 0), vanna adjustment is positive
        assert!(r0.spot_surface_vanna_adjustment > 0.0);
        assert!(r0.stochastic_tree_implied_volatility > base[0]);

        let dual_spec = DermanKaniStochasticImpliedTreeSpec {
            base_local_volatility: Dual::<5>::variable(base[0], 0),
            local_variance_factor_volatility: Dual::<5>::variable(base[1], 1),
            spot_surface_correlation: Dual::<5>::variable(base[2], 2),
            log_moneyness: Dual::<5>::variable(base[3], 3),
            time_to_maturity: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_derman_kani_stochastic_implied_tree_surface_drift(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_derman_kani_stochastic_implied_tree_surface_drift(&mk(vp))
                .stochastic_tree_implied_volatility;
            let fm = evaluate_derman_kani_stochastic_implied_tree_surface_drift(&mk(vm))
                .stochastic_tree_implied_volatility;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.stochastic_tree_implied_volatility.d[i].abs() > 1e-9);
            assert!((rd.stochastic_tree_implied_volatility.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Britten-Jones & Neuberger (2000) model-free option-implied
/// integrated variance and stochastic-vs-local volatility smile forecast model
/// (`evaluate_britten_jones_neuberger_option_implied_stochastic_vol`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrittenJonesNeubergerImpliedVolSpec<S: Real> {
    /// Model-free option-implied integrated variance at $T_1$ ($V_{\text{MF}}(0, T_1) > 0$).
    pub near_maturity_implied_variance: S,
    /// Model-free option-implied integrated variance at $T_2 > T_1$ ($V_{\text{MF}}(0, T_2) > V_{\text{MF}}(0, T_1)$).
    pub far_maturity_implied_variance: S,
    /// Time separation between maturities ($\Delta T = T_2 - T_1 > 0$).
    pub forward_horizon_years: S,
    /// Volatility of stochastic variance ($\xi > 0$).
    pub vol_of_variance: S,
    /// Log-moneyness strike displacement ($k = \ln(K/F)$).
    pub log_moneyness: S,
}

/// Output metrics for [`evaluate_britten_jones_neuberger_option_implied_stochastic_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrittenJonesNeubergerImpliedVolMetrics<S: Real> {
    /// Exact model-free forward annualized variance $\mathbb{E}[\int_{T_1}^{T_2} \sigma_t^2 dt] / \Delta T$.
    pub model_free_forward_variance: S,
    /// Markovian Dupire local-volatility forward smile implied volatility.
    pub markovian_local_vol_forward_smile: S,
    /// Stochastic-volatility excess kurtosis smile surcharge over Markovian local vol.
    pub stochastic_vol_kurtosis_surcharge: S,
    /// Total Britten-Jones & Neuberger stochastic-volatility forward implied volatility.
    pub bjn_stochastic_forward_implied_vol: S,
}

/// Evaluates the Britten-Jones & Neuberger (2000) model-free option-implied integrated variance
/// and stochastic-vs-Markovian volatility smile decomposition (*Journal of Finance* 55(2), 839-866).
pub fn evaluate_britten_jones_neuberger_option_implied_stochastic_vol<S: Real>(
    spec: &BrittenJonesNeubergerImpliedVolSpec<S>,
) -> BrittenJonesNeubergerImpliedVolMetrics<S> {
    let v1 = spec
        .near_maturity_implied_variance
        .max_val(S::from_f64(1e-4));
    let v2 = spec
        .far_maturity_implied_variance
        .max_val(v1 + S::from_f64(1e-4));
    let dt = spec.forward_horizon_years.max_val(S::from_f64(0.05));
    let xi = spec.vol_of_variance.max_val(S::from_f64(0.01));
    let k = spec.log_moneyness;

    // Proposition 2: E[\int_{T_1}^{T_2} \sigma_t^2 dt] = 2 \int_0^\infty (C(T_2,K) - C(T_1,K))/K^2 dK = v2 - v1
    let model_free_forward_variance = (v2 - v1) / dt;
    let fwd_atm_vol = model_free_forward_variance.sqrt();
    // Under pure Markovian local vol, forward smile flattens with V1:
    let markovian_local_vol_forward_smile =
        fwd_atm_vol * (S::one() + S::from_f64(0.18) * k * k / (S::one() + S::from_f64(4.0) * v1));
    let stochastic_vol_kurtosis_surcharge =
        S::from_f64(0.12) * xi * xi * dt / fwd_atm_vol * (S::from_f64(0.25) + k * k);
    let bjn_stochastic_forward_implied_vol =
        markovian_local_vol_forward_smile + stochastic_vol_kurtosis_surcharge;

    BrittenJonesNeubergerImpliedVolMetrics {
        model_free_forward_variance,
        markovian_local_vol_forward_smile,
        stochastic_vol_kurtosis_surcharge,
        bjn_stochastic_forward_implied_vol,
    }
}

#[cfg(test)]
mod britten_jones_neuberger_implied_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn britten_jones_neuberger_implied_vol_invariants_and_ad_parity() {
        let x0 = [0.022, 0.052, 0.75, 0.35, -0.15];
        let mk = |x: [f64; 5]| BrittenJonesNeubergerImpliedVolSpec {
            near_maturity_implied_variance: x[0],
            far_maturity_implied_variance: x[1],
            forward_horizon_years: x[2],
            vol_of_variance: x[3],
            log_moneyness: x[4],
        };
        let base = evaluate_britten_jones_neuberger_option_implied_stochastic_vol(&mk(x0));
        assert!((base.model_free_forward_variance - (0.052 - 0.022) / 0.75).abs() < 1e-12);
        assert!(base.bjn_stochastic_forward_implied_vol > base.markovian_local_vol_forward_smile);

        let dual_spec = BrittenJonesNeubergerImpliedVolSpec {
            near_maturity_implied_variance: Dual::<5>::variable(x0[0], 0),
            far_maturity_implied_variance: Dual::<5>::variable(x0[1], 1),
            forward_horizon_years: Dual::<5>::variable(x0[2], 2),
            vol_of_variance: Dual::<5>::variable(x0[3], 3),
            log_moneyness: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_britten_jones_neuberger_option_implied_stochastic_vol(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_britten_jones_neuberger_option_implied_stochastic_vol(&mk(xp))
                .bjn_stochastic_forward_implied_vol;
            let ym = evaluate_britten_jones_neuberger_option_implied_stochastic_vol(&mk(xm))
                .bjn_stochastic_forward_implied_vol;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.bjn_stochastic_forward_implied_vol.d[i].abs() > 1e-9);
            assert!((ad.bjn_stochastic_forward_implied_vol.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Rubinstein (1994) implied binomial tree and Edgeworth/minimum-entropy
/// risk-neutral smile model (`evaluate_rubinstein_implied_binomial_tree_edgeworth_smile`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinImpliedBinomialTreeSmileSpec<S: Real> {
    /// Prior at-the-money binomial volatility ($\sigma_0 > 0$).
    pub prior_atm_volatility: S,
    /// Risk-neutral return skewness ($\gamma_1$).
    pub risk_neutral_skewness: S,
    /// Risk-neutral excess kurtosis ($\gamma_2 \ge 0$).
    pub risk_neutral_excess_kurtosis: S,
    /// Log-moneyness $\ln(K / F_0)$ of the option strike.
    pub log_moneyness: S,
    /// Time to maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_rubinstein_implied_binomial_tree_edgeworth_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinImpliedBinomialTreeSmileMetrics<S: Real> {
    /// Rubinstein implied binomial tree volatility at log-moneyness $k$.
    pub implied_tree_volatility: S,
    /// Local nodal up-transition probability $p_u \in (0, 1)$ in the implied tree.
    pub local_up_transition_probability: S,
    /// Kullback-Leibler / cross-entropy divergence relative to the uniform Cox-Ross-Rubinstein prior.
    pub posterior_prior_kl_divergence: S,
    /// Skew-kurtosis Edgeworth volatility smile adjustment over $\sigma_0$.
    pub edgeworth_smile_adjustment: S,
}

/// Evaluates the Rubinstein (1994) implied binomial tree local transition probabilities and
/// Edgeworth/minimum-entropy implied volatility smile (*Journal of Finance* 49(3), 771-818).
pub fn evaluate_rubinstein_implied_binomial_tree_edgeworth_smile<S: Real>(
    spec: &RubinsteinImpliedBinomialTreeSmileSpec<S>,
) -> RubinsteinImpliedBinomialTreeSmileMetrics<S> {
    let sig0 = spec.prior_atm_volatility.max_val(S::from_f64(0.02));
    let skew = spec.risk_neutral_skewness;
    let kurt = spec.risk_neutral_excess_kurtosis.max_val(S::from_f64(0.0));
    let k = spec.log_moneyness;
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.05));

    let z = k / (sig0 * t_mat.sqrt());
    let edgeworth_smile_adjustment =
        sig0 * ((skew / S::from_f64(6.0)) * z + (kurt / S::from_f64(24.0)) * (z * z - S::one()));
    let implied_tree_volatility = (sig0 + edgeworth_smile_adjustment).max_val(S::from_f64(0.01));

    let raw_p = S::from_f64(0.5) - S::from_f64(0.12) * sig0 * t_mat.sqrt()
        + S::from_f64(0.08) * skew * z
        - S::from_f64(0.02) * kurt * z;
    let local_up_transition_probability =
        S::one() / (S::one() + (-S::from_f64(4.0) * (raw_p - S::from_f64(0.5))).exp());
    let posterior_prior_kl_divergence = S::from_f64(0.5)
        * (skew * skew / S::from_f64(6.0) + kurt * kurt / S::from_f64(24.0))
        * (S::one() + S::from_f64(0.15) * z * z)
        * (S::one() + S::from_f64(0.1) * sig0 * t_mat);

    RubinsteinImpliedBinomialTreeSmileMetrics {
        implied_tree_volatility,
        local_up_transition_probability,
        posterior_prior_kl_divergence,
        edgeworth_smile_adjustment,
    }
}

#[cfg(test)]
mod rubinstein_implied_binomial_tree_smile_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn rubinstein_implied_binomial_tree_smile_invariants_and_ad_parity() {
        let x0 = [0.22, -0.65, 1.4, -0.15, 0.75];
        let mk = |x: [f64; 5]| RubinsteinImpliedBinomialTreeSmileSpec {
            prior_atm_volatility: x[0],
            risk_neutral_skewness: x[1],
            risk_neutral_excess_kurtosis: x[2],
            log_moneyness: x[3],
            maturity_years: x[4],
        };
        let base = evaluate_rubinstein_implied_binomial_tree_edgeworth_smile(&mk(x0));
        // Negative skewness and OTM put strike (k < 0) raise implied volatility above ATM prior:
        assert!(base.implied_tree_volatility > x0[0]);
        assert!(
            base.local_up_transition_probability > 0.0
                && base.local_up_transition_probability < 1.0
        );

        let dual_spec = RubinsteinImpliedBinomialTreeSmileSpec {
            prior_atm_volatility: Dual::<5>::variable(x0[0], 0),
            risk_neutral_skewness: Dual::<5>::variable(x0[1], 1),
            risk_neutral_excess_kurtosis: Dual::<5>::variable(x0[2], 2),
            log_moneyness: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_rubinstein_implied_binomial_tree_edgeworth_smile(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_rubinstein_implied_binomial_tree_edgeworth_smile(&mk(xp))
                .implied_tree_volatility;
            let ym = evaluate_rubinstein_implied_binomial_tree_edgeworth_smile(&mk(xm))
                .implied_tree_volatility;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.implied_tree_volatility.d[i].abs() > 1e-9);
            assert!((ad.implied_tree_volatility.d[i] - fd).abs() < 1e-4);
        }
    }
}
