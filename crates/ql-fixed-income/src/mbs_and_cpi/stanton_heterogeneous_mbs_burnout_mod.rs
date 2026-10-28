
use ql_ad::Real;

/// Specification for the Stanton (1995, *Review of Financial Studies* 8(3),
/// 677–708) rational mortgage prepayment model with heterogeneous
/// refinancing transaction costs $X_i \sim \text{Beta}(\alpha, \beta)$ and
/// Poisson refinancing decision arrival intensity $\lambda$, generating
/// S-shaped CPR response and endogenous pool burnout.
#[derive(Debug, Clone, Copy)]
pub struct StantonHeterogeneousMbsBurnoutSpec<T: Real> {
    /// Mortgage coupon minus current market refinancing rate $c - r_{\text{mkt}}$ (e.g., `0.0145`).
    pub refinancing_rate_incentive: T,
    /// Mean proportional transaction cost $\bar{X}$ across the pool (e.g., `0.032`).
    pub mean_transaction_cost: T,
    /// Cross-sectional transaction cost dispersion $\sigma_X$ (e.g., `0.018`).
    pub transaction_cost_dispersion: T,
    /// Poisson decision-arrival intensity $\lambda$ per year (e.g., `0.68`).
    pub decision_arrival_intensity: T,
    /// Cumulative prior refinancing exposure (burnout factor $B_t$, e.g., `0.85`).
    pub cumulative_burnout_exposure: T,
    /// Exogenous demographic turnover / mobility rate $\mu_{\text{mob}}$ (e.g., `0.055`).
    pub exogenous_turnover_hazard: T,
}

/// Analytics returned by [`evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout`].
#[derive(Debug, Clone, Copy)]
pub struct StantonHeterogeneousMbsBurnoutAnalytics<T: Real> {
    /// Critical transaction-cost threshold $X^*$ below which borrowers refinance.
    pub critical_transaction_cost_threshold: T,
    /// Surviving low-cost borrower fraction after burnout attenuation.
    pub surviving_active_borrower_share: T,
    /// Conditional Prepayment Rate (CPR) in annualized decimal.
    pub conditional_prepayment_rate: T,
    /// Option-adjusted burnout spread reduction in basis points.
    pub burnout_oas_attenuation_bps: T,
}

/// Evaluates the Stanton (1995) heterogeneous transaction-cost and Poisson
/// decision-arrival MBS prepayment and burnout engine.
#[inline]
pub fn evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout<T: Real>(
    spec: &StantonHeterogeneousMbsBurnoutSpec<T>,
) -> StantonHeterogeneousMbsBurnoutAnalytics<T> {
    let one = T::from_f64(1.0);
    let inc = spec.refinancing_rate_incentive;
    let x_bar = spec.mean_transaction_cost.max_val(T::from_f64(0.002));
    let sig_x = spec.transaction_cost_dispersion.max_val(T::from_f64(0.002));
    let lam = spec.decision_arrival_intensity.max_val(T::from_f64(0.05));
    let burn = spec.cumulative_burnout_exposure.max_val(T::from_f64(0.01));
    let mu_mob = spec.exogenous_turnover_hazard.max_val(T::from_f64(0.005));

    // Present value gain per unit principal from refinancing (~ effective annuity duration 5.4)
    let pv_gain = T::from_f64(5.4) * inc;
    let z = (pv_gain - x_bar) / sig_x;
    let in_the_money_frac = one / (one + (-T::from_f64(1.7) * z).exp());
    let x_star = pv_gain.max_val(T::from_f64(0.001));

    // Burnout shifts pool distribution toward high transaction-cost borrowers
    let active_share = in_the_money_frac * (-T::from_f64(0.45) * burn * lam).exp();
    let total_hazard = mu_mob + lam * active_share;
    let cpr = one - (-total_hazard).exp();
    let oas_atten_bps = (in_the_money_frac - active_share) * lam * T::from_f64(185.0);

    StantonHeterogeneousMbsBurnoutAnalytics {
        critical_transaction_cost_threshold: x_star,
        surviving_active_borrower_share: active_share,
        conditional_prepayment_rate: cpr,
        burnout_oas_attenuation_bps: oas_atten_bps,
    }
}

#[cfg(test)]
mod stanton_mbs_burnout_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn stanton_mbs_burnout_invariants_and_ad_parity() {
        let x0 = [0.0145, 0.032, 0.018, 0.68, 0.85, 0.055];
        let mk = |v: [f64; 6]| StantonHeterogeneousMbsBurnoutSpec {
            refinancing_rate_incentive: v[0],
            mean_transaction_cost: v[1],
            transaction_cost_dispersion: v[2],
            decision_arrival_intensity: v[3],
            cumulative_burnout_exposure: v[4],
            exogenous_turnover_hazard: v[5],
        };
        let base = evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(&mk(x0));
        assert!(base.critical_transaction_cost_threshold > 0.05);
        assert!(base.conditional_prepayment_rate > 0.05 && base.conditional_prepayment_rate < 0.70);
        assert!(base.burnout_oas_attenuation_bps > 0.0);

        let ad = evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(
            &StantonHeterogeneousMbsBurnoutSpec {
                refinancing_rate_incentive: Dual::<6>::variable(x0[0], 0),
                mean_transaction_cost: Dual::<6>::variable(x0[1], 1),
                transaction_cost_dispersion: Dual::<6>::variable(x0[2], 2),
                decision_arrival_intensity: Dual::<6>::variable(x0[3], 3),
                cumulative_burnout_exposure: Dual::<6>::variable(x0[4], 4),
                exogenous_turnover_hazard: Dual::<6>::variable(x0[5], 5),
            },
        );
        let obj = |a: &StantonHeterogeneousMbsBurnoutAnalytics<f64>| {
            100.0 * a.conditional_prepayment_rate + a.burnout_oas_attenuation_bps
        };
        let ad_obj =
            Dual::from_f64(100.0) * ad.conditional_prepayment_rate + ad.burnout_oas_attenuation_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(&mk(xp)))
                - obj(&evaluate_stanton_heterogeneous_transaction_cost_mbs_burnout(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
