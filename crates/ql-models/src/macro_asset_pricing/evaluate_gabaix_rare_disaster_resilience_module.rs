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
        let r_ad = evaluate_gabaix_rare_disaster_resilience(&GabaixRareDisasterResilienceSpec {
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
            resilience_deviation_h_hat: Dual::<1>::from_value(spec.resilience_deviation_h_hat),
            resilience_mean_reversion_phi_h: Dual::<1>::from_value(
                spec.resilience_mean_reversion_phi_h,
            ),
        });
        let mut sp = spec;
        sp.disaster_probability_p += h;
        let mut sm = spec;
        sm.disaster_probability_p -= h;
        let fd = (evaluate_gabaix_rare_disaster_resilience(&sp).conditional_equity_risk_premium
            - evaluate_gabaix_rare_disaster_resilience(&sm).conditional_equity_risk_premium)
            / (2.0 * h);
        assert!((r_ad.conditional_equity_risk_premium.d[0] - fd).abs() < 1e-6);
    }
}
