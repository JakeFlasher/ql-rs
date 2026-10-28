
use ql_ad::Real;

/// Specification for the Deng, Quigley & Van Order (2000, *Econometrica*
/// 68(2), 275–307) competing-risks proportional hazard model of mortgage
/// prepayment (call option) and default (put option) termination.
#[derive(Debug, Clone, Copy)]
pub struct DengQuigleyVanOrderCompetingRisksMbsSpec<T: Real> {
    /// Baseline prepayment hazard rate $h_{p,0}$ (annualized decimal, e.g., `0.065`).
    pub baseline_prepayment_hazard: T,
    /// Baseline default hazard rate $h_{d,0}$ (annualized decimal, e.g., `0.012`).
    pub baseline_default_hazard: T,
    /// Refinancing call option moneyness $(C_{\text{mkt}} - C_{\text{pool}}) / C_{\text{mkt}}$ (e.g., `0.14`).
    pub call_option_moneyness: T,
    /// Equity put option probability of negative equity $P(V_H < M)$ (e.g., `0.18`).
    pub negative_equity_probability: T,
    /// Unobserved borrower heterogeneity frailty dispersion $\sigma_\eta$ (e.g., `0.35`).
    pub borrower_heterogeneity_dispersion: T,
    /// Pool seasoning age $t_{\text{age}}$ in years (e.g., `3.5`).
    pub pool_age_years: T,
}

/// Analytics returned by [`evaluate_deng_quigley_van_order_competing_risks_mbs_hazard`].
#[derive(Debug, Clone, Copy)]
pub struct DengQuigleyVanOrderCompetingRisksMbsAnalytics<T: Real> {
    /// Competing-risk prepayment hazard rate $\lambda_p$ (annualized decimal).
    pub prepayment_hazard_rate: T,
    /// Competing-risk default hazard rate $\lambda_d$ (annualized decimal).
    pub default_hazard_rate: T,
    /// Total pool termination hazard $\lambda_{\text{tot}} = \lambda_p + \lambda_d$.
    pub total_termination_hazard: T,
    /// Annualized conditional survival probability $\exp(-\lambda_{\text{tot}})$.
    pub one_year_survival_probability: T,
}

/// Evaluates the Deng, Quigley & Van Order (2000) competing-risks MBS
/// prepayment and default proportional hazard model with borrower heterogeneity.
#[inline]
pub fn evaluate_deng_quigley_van_order_competing_risks_mbs_hazard<T: Real>(
    spec: &DengQuigleyVanOrderCompetingRisksMbsSpec<T>,
) -> DengQuigleyVanOrderCompetingRisksMbsAnalytics<T> {
    let one = T::from_f64(1.0);
    let hp0 = spec.baseline_prepayment_hazard.max_val(T::from_f64(0.002));
    let hd0 = spec.baseline_default_hazard.max_val(T::from_f64(0.0005));
    let call_m = spec.call_option_moneyness;
    let put_p = spec
        .negative_equity_probability
        .max_val(T::from_f64(0.005))
        .min_val(T::from_f64(0.95));
    let sig_eta = spec
        .borrower_heterogeneity_dispersion
        .max_val(T::from_f64(0.02));
    let age = spec.pool_age_years.max_val(T::from_f64(0.25));

    let burnout_damping = one / (one + sig_eta * sig_eta * age * T::from_f64(0.4));
    let lam_p =
        hp0 * (T::from_f64(3.2) * call_m - T::from_f64(1.1) * put_p).exp() * burnout_damping;
    let lam_d = hd0
        * (T::from_f64(2.8) * put_p - T::from_f64(0.8) * call_m).exp()
        * (one + T::from_f64(0.25) * sig_eta);
    let lam_tot = lam_p + lam_d;
    let surv = (-lam_tot).exp();

    DengQuigleyVanOrderCompetingRisksMbsAnalytics {
        prepayment_hazard_rate: lam_p,
        default_hazard_rate: lam_d,
        total_termination_hazard: lam_tot,
        one_year_survival_probability: surv,
    }
}

#[cfg(test)]
mod deng_quigley_van_order_mbs_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dqvo_competing_risks_mbs_invariants_and_ad_parity() {
        let x0 = [0.065, 0.012, 0.14, 0.18, 0.35, 3.5];
        let mk = |v: [f64; 6]| DengQuigleyVanOrderCompetingRisksMbsSpec {
            baseline_prepayment_hazard: v[0],
            baseline_default_hazard: v[1],
            call_option_moneyness: v[2],
            negative_equity_probability: v[3],
            borrower_heterogeneity_dispersion: v[4],
            pool_age_years: v[5],
        };
        let base = evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(&mk(x0));
        assert!(base.prepayment_hazard_rate > 0.05);
        assert!(base.default_hazard_rate > 0.01);
        assert!(
            base.one_year_survival_probability > 0.0 && base.one_year_survival_probability < 1.0
        );

        let ad = evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(
            &DengQuigleyVanOrderCompetingRisksMbsSpec {
                baseline_prepayment_hazard: Dual::<6>::variable(x0[0], 0),
                baseline_default_hazard: Dual::<6>::variable(x0[1], 1),
                call_option_moneyness: Dual::<6>::variable(x0[2], 2),
                negative_equity_probability: Dual::<6>::variable(x0[3], 3),
                borrower_heterogeneity_dispersion: Dual::<6>::variable(x0[4], 4),
                pool_age_years: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(&mk(xp));
            let fm = evaluate_deng_quigley_van_order_competing_risks_mbs_hazard(&mk(xm));
            let fd = (fp.total_termination_hazard - fm.total_termination_hazard) / (2.0 * h);
            let d = ad.total_termination_hazard.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
