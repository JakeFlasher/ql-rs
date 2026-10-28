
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
        let ad_obj = ad.real_fx_level_excess_strength_bps + ad.horizon_k_forward_risk_premium_bps;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_engel_interest_rate_fx_level_risk_premium_reversal(&mk(xp)))
                - obj(&evaluate_engel_interest_rate_fx_level_risk_premium_reversal(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
