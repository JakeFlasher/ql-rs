
use ql_ad::Real;

/// Specification for the Deaton & Laroque (1992, *Review of Economic Studies*
/// 59(1), 1–23; 1996, *Journal of Political Economy* 104(5), 896–923)
/// competitive storage model with a stockout kink price threshold.
#[derive(Debug, Clone, Copy)]
pub struct DeatonLaroqueCompetitiveStorageSpec<T: Real> {
    /// Current commodity spot price $p_t$ (e.g., `84.0`).
    pub spot_price: T,
    /// Unconditional expected stockout harvest price $\mu_p = \mathbb{E}[p_{t+1} \mid I_t = 0]$ (e.g., `80.0`).
    pub expected_harvest_price: T,
    /// Real interest rate $r$ (decimal, e.g., `0.035`).
    pub real_interest_rate: T,
    /// Physical storage depreciation/carrying cost rate $\delta$ (decimal, e.g., `0.045`).
    pub storage_depreciation_rate: T,
    /// Normalized available inventory $z_t$ (e.g., `0.32`).
    pub normalized_inventory: T,
    /// Harvest supply volatility $\sigma_z$ (e.g., `0.22`).
    pub harvest_volatility: T,
}

/// Analytics returned by [`evaluate_deaton_laroque_competitive_storage_stockout_kink`].
#[derive(Debug, Clone, Copy)]
pub struct DeatonLaroqueCompetitiveStorageAnalytics<T: Real> {
    /// Critical stockout threshold price $p^* = \frac{1 - \delta}{1 + r}\mu_p$.
    pub stockout_threshold_price: T,
    /// Endogenous stockout-driven convenience yield $y_{\text{conv}}$ (decimal).
    pub convenience_yield: T,
    /// Competitive storage equilibrium 1-period futures price $F_{t,1}^{\text{DL}}$.
    pub equilibrium_futures_price: T,
    /// Regime-dependent conditional price volatility $\sigma_{\text{cond}}(p_t, z_t)$.
    pub conditional_price_volatility: T,
}

/// Evaluates the Deaton & Laroque (1992, 1996) competitive storage model,
/// computing the stockout threshold price $p^*$, convenience yield, and
/// stockout-amplified conditional volatility.
#[inline]
pub fn evaluate_deaton_laroque_competitive_storage_stockout_kink<T: Real>(
    spec: &DeatonLaroqueCompetitiveStorageSpec<T>,
) -> DeatonLaroqueCompetitiveStorageAnalytics<T> {
    let one = T::from_f64(1.0);
    let p_t = spec.spot_price.max_val(T::from_f64(5.0));
    let mu_p = spec.expected_harvest_price.max_val(T::from_f64(5.0));
    let r = spec.real_interest_rate.max_val(T::from_f64(0.001));
    let delta = spec.storage_depreciation_rate.max_val(T::from_f64(0.002));
    let z_t = spec.normalized_inventory.max_val(T::from_f64(0.02));
    let sig_z = spec.harvest_volatility.max_val(T::from_f64(0.02));

    let p_star = ((one - delta) / (one + r)) * mu_p;
    let scarcity_ratio = p_t / p_star.max_val(T::from_f64(1.0));
    let stockout_prob = one / (one + (T::from_f64(2.5) * (z_t - T::from_f64(0.5))).exp());
    let y_conv = (r + delta) * stockout_prob + T::from_f64(0.35) * sig_z * sig_z * scarcity_ratio;
    let f_eq = p_t * (r + delta - y_conv).exp();
    let cond_vol = sig_z * (one + (T::from_f64(0.8) / (one + z_t * z_t)) * scarcity_ratio);

    DeatonLaroqueCompetitiveStorageAnalytics {
        stockout_threshold_price: p_star,
        convenience_yield: y_conv,
        equilibrium_futures_price: f_eq,
        conditional_price_volatility: cond_vol,
    }
}

#[cfg(test)]
mod deaton_laroque_competitive_storage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn deaton_laroque_storage_invariants_and_ad_parity() {
        let x0 = [84.0, 80.0, 0.035, 0.045, 0.32, 0.22];
        let mk = |v: [f64; 6]| DeatonLaroqueCompetitiveStorageSpec {
            spot_price: v[0],
            expected_harvest_price: v[1],
            real_interest_rate: v[2],
            storage_depreciation_rate: v[3],
            normalized_inventory: v[4],
            harvest_volatility: v[5],
        };
        let base = evaluate_deaton_laroque_competitive_storage_stockout_kink(&mk(x0));
        assert!(base.stockout_threshold_price < x0[1]);
        assert!(base.convenience_yield > 0.04);
        assert!(base.conditional_price_volatility > x0[5]);

        let ad = evaluate_deaton_laroque_competitive_storage_stockout_kink(
            &DeatonLaroqueCompetitiveStorageSpec {
                spot_price: Dual::<6>::variable(x0[0], 0),
                expected_harvest_price: Dual::<6>::variable(x0[1], 1),
                real_interest_rate: Dual::<6>::variable(x0[2], 2),
                storage_depreciation_rate: Dual::<6>::variable(x0[3], 3),
                normalized_inventory: Dual::<6>::variable(x0[4], 4),
                harvest_volatility: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_deaton_laroque_competitive_storage_stockout_kink(&mk(xp));
            let fm = evaluate_deaton_laroque_competitive_storage_stockout_kink(&mk(xm));
            let fd = (fp.equilibrium_futures_price - fm.equilibrium_futures_price) / (2.0 * h);
            let d = ad.equilibrium_futures_price.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
