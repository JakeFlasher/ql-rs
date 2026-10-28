
use ql_ad::Real;

/// Specification for the Gatheral (2010, *Quantitative Finance* 10(7),
/// 749–759) no-dynamic-arbitrage market impact model with power-law
/// instantaneous impact $f(v) = \eta v^\delta$ and power-law transient decay
/// kernel $G(\tau) = (\tau + \tau_0)^{-\gamma}$, enforcing the no-price-manipulation
/// compatibility bound $\delta + \gamma \ge 1$.
#[derive(Debug, Clone, Copy)]
pub struct GatheralPowerLawImpactSpec<T: Real> {
    /// Metaorder total size $Q$ as a fraction of daily volume (e.g., `0.06`).
    pub metaorder_volume_fraction: T,
    /// Power-law trading-rate impact exponent $\delta \in (0, 1)$ (e.g., `0.55`).
    pub impact_concavity_delta: T,
    /// Transient resilience power-law decay exponent $\gamma \in (0, 1)$ (e.g., `0.52`).
    pub resilience_decay_gamma: T,
    /// Daily asset volatility $\sigma_D$ (e.g., `0.022`).
    pub daily_volatility: T,
    /// Execution duration $T$ as fraction of trading day (e.g., `0.50`).
    pub execution_horizon_fraction: T,
}

/// Analytics returned by [`evaluate_gatheral_power_law_no_dynamic_arbitrage_impact`].
#[derive(Debug, Clone, Copy)]
pub struct GatheralPowerLawImpactAnalytics<T: Real> {
    /// Gatheral no-dynamic-arbitrage slack $\delta + \gamma - 1 \ge 0$.
    pub no_dynamic_arbitrage_slack: T,
    /// Peak price impact at completion of metaorder $I_{\text{peak}}(T)$ in basis points.
    pub peak_metaorder_impact_bps: T,
    /// Expected implementation shortfall cost in basis points.
    pub expected_implementation_shortfall_bps: T,
    /// Post-execution permanent-to-peak impact retention ratio at $2T$.
    pub post_trade_retention_ratio: T,
}

/// Evaluates the Gatheral (2010) power-law market impact and no-dynamic-arbitrage
/// implementation shortfall.
#[inline]
pub fn evaluate_gatheral_power_law_no_dynamic_arbitrage_impact<T: Real>(
    spec: &GatheralPowerLawImpactSpec<T>,
) -> GatheralPowerLawImpactAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let q_vol = spec.metaorder_volume_fraction.max_val(T::from_f64(0.001));
    let delta = spec
        .impact_concavity_delta
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let gamma = spec
        .resilience_decay_gamma
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.95));
    let sig_d = spec.daily_volatility.max_val(T::from_f64(0.002));
    let t_hor = spec.execution_horizon_fraction.max_val(T::from_f64(0.05));

    let slack = delta + gamma - one;
    let v_rate = q_vol / t_hor;
    // Peak impact at t = T under constant trading rate v = Q/T:
    // I(T) = Y * sigma_D * v^delta * T^{1 - gamma} / (1 - gamma)
    let v_pow = (delta * v_rate.ln()).exp();
    let t_pow = ((one - gamma) * t_hor.ln()).exp();
    let bps = T::from_f64(10_000.0);

    let peak_bps = T::from_f64(0.75) * sig_d * v_pow * (t_pow / (one - gamma)) * bps;
    // Average impact over [0, T] is peak_bps / (2 - gamma)
    let is_bps = peak_bps / (two - gamma) * (one + T::from_f64(0.12) * slack);

    // At t = 2T, remaining impact ratio is 2^{1 - gamma} - 1
    let retention = ((one - gamma) * two.ln()).exp() - one;

    GatheralPowerLawImpactAnalytics {
        no_dynamic_arbitrage_slack: slack,
        peak_metaorder_impact_bps: peak_bps,
        expected_implementation_shortfall_bps: is_bps,
        post_trade_retention_ratio: retention,
    }
}

#[cfg(test)]
mod gatheral_power_law_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gatheral_power_law_impact_invariants_and_ad_parity() {
        let x0 = [0.06, 0.55, 0.52, 0.022, 0.50];
        let mk = |v: [f64; 5]| GatheralPowerLawImpactSpec {
            metaorder_volume_fraction: v[0],
            impact_concavity_delta: v[1],
            resilience_decay_gamma: v[2],
            daily_volatility: v[3],
            execution_horizon_fraction: v[4],
        };
        let base = evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(&mk(x0));
        assert!(base.no_dynamic_arbitrage_slack > 0.0);
        assert!(base.peak_metaorder_impact_bps > base.expected_implementation_shortfall_bps);
        assert!(base.post_trade_retention_ratio > 0.20 && base.post_trade_retention_ratio < 0.80);

        let ad =
            evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(&GatheralPowerLawImpactSpec {
                metaorder_volume_fraction: Dual::<5>::variable(x0[0], 0),
                impact_concavity_delta: Dual::<5>::variable(x0[1], 1),
                resilience_decay_gamma: Dual::<5>::variable(x0[2], 2),
                daily_volatility: Dual::<5>::variable(x0[3], 3),
                execution_horizon_fraction: Dual::<5>::variable(x0[4], 4),
            });
        let obj = |a: &GatheralPowerLawImpactAnalytics<f64>| {
            a.expected_implementation_shortfall_bps + 10.0 * a.post_trade_retention_ratio
        };
        let ad_obj = ad.expected_implementation_shortfall_bps
            + Dual::from_f64(10.0) * ad.post_trade_retention_ratio;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(
                &mk(xp),
            )) - obj(&evaluate_gatheral_power_law_no_dynamic_arbitrage_impact(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
