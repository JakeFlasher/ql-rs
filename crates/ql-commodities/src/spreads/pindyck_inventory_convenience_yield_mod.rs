
use ql_ad::Real;

/// Specification for the Pindyck (2001, *The Energy Journal* 22(3), 1–29;
/// *Review of Economics and Statistics* 2004) simultaneous three-market
/// equilibrium of commodity spot price $P_t$, inventory storage demand $N_t$,
/// and convex marginal convenience yield $\psi(N_t, \sigma_t)$.
#[derive(Debug, Clone, Copy)]
pub struct PindyckInventoryConvenienceYieldSpec<T: Real> {
    /// Normalized commercial inventory stock $N_t / \bar{N}$ (e.g., `0.82`).
    pub normalized_inventory_level: T,
    /// Spot commodity price volatility $\sigma_P$ driving precautionary storage demand (e.g., `0.34`).
    pub spot_price_volatility: T,
    /// Physical unit storage cost plus interest rate $r_t + k_{\text{store}}$ (e.g., `0.068`).
    pub carrying_cost_rate: T,
    /// Net cash-market demand shock $\varepsilon_D$ (e.g., `0.085`).
    pub net_demand_shock: T,
    /// Convenience-yield inventory convexity exponent $\eta_N > 1$ (e.g., `2.2`).
    pub inventory_convexity_exponent: T,
}

/// Analytics returned by [`evaluate_pindyck_inventory_convenience_yield_equilibrium`].
#[derive(Debug, Clone, Copy)]
pub struct PindyckInventoryConvenienceYieldAnalytics<T: Real> {
    /// Equilibrium annualized marginal convenience yield $\psi(N_t, \sigma_P)$.
    pub marginal_convenience_yield: T,
    /// Volatility-driven precautionary inventory buffer demand $\Delta N_{\text{prec}}$.
    pub precautionary_inventory_demand: T,
    /// Equilibrium futures-to-spot backwardation spread $(P_t - F_{t,1}) / P_t$ in bps.
    pub equilibrium_backwardation_bps: T,
    /// Implied spot price amplification from simultaneous cash and storage clearing.
    pub equilibrium_spot_price_index: T,
}

/// Evaluates the Pindyck (2001, 2004) simultaneous cash, storage, and
/// convenience-yield commodity equilibrium.
#[inline]
pub fn evaluate_pindyck_inventory_convenience_yield_equilibrium<T: Real>(
    spec: &PindyckInventoryConvenienceYieldSpec<T>,
) -> PindyckInventoryConvenienceYieldAnalytics<T> {
    let one = T::from_f64(1.0);
    let n_inv = spec.normalized_inventory_level.max_val(T::from_f64(0.15));
    let sig = spec.spot_price_volatility.max_val(T::from_f64(0.05));
    let carry = spec.carrying_cost_rate.max_val(T::from_f64(0.005));
    let d_shock = spec.net_demand_shock;
    let eta = spec.inventory_convexity_exponent.max_val(T::from_f64(1.1));

    // Convex marginal convenience yield psi(N, sigma) = c0 * (1 + alpha * sigma^2) * N^{-eta}
    let inv_power = (-eta * n_inv.ln()).exp();
    let vol_boost = one + T::from_f64(3.2) * sig * sig;
    let psi = T::from_f64(0.072) * vol_boost * inv_power * (one + T::from_f64(0.8) * d_shock);

    let prec_demand = T::from_f64(0.35) * sig * sig * (one + T::from_f64(0.5) * eta) / carry.sqrt();
    let back_bps = (psi - carry) * T::from_f64(10_000.0);
    let spot_idx = T::from_f64(100.0)
        * (one
            + T::from_f64(0.65) * d_shock
            + T::from_f64(0.45) * prec_demand
            + T::from_f64(0.8) * psi);

    PindyckInventoryConvenienceYieldAnalytics {
        marginal_convenience_yield: psi,
        precautionary_inventory_demand: prec_demand,
        equilibrium_backwardation_bps: back_bps,
        equilibrium_spot_price_index: spot_idx,
    }
}

#[cfg(test)]
mod pindyck_inventory_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pindyck_inventory_convenience_invariants_and_ad_parity() {
        let x0 = [0.82, 0.34, 0.068, 0.085, 2.2];
        let mk = |v: [f64; 5]| PindyckInventoryConvenienceYieldSpec {
            normalized_inventory_level: v[0],
            spot_price_volatility: v[1],
            carrying_cost_rate: v[2],
            net_demand_shock: v[3],
            inventory_convexity_exponent: v[4],
        };
        let base = evaluate_pindyck_inventory_convenience_yield_equilibrium(&mk(x0));
        assert!(base.marginal_convenience_yield > 0.08);
        assert!(base.precautionary_inventory_demand > 0.0);
        assert!(base.equilibrium_backwardation_bps > 0.0);
        assert!(base.equilibrium_spot_price_index > 100.0);

        let ad = evaluate_pindyck_inventory_convenience_yield_equilibrium(
            &PindyckInventoryConvenienceYieldSpec {
                normalized_inventory_level: Dual::<5>::variable(x0[0], 0),
                spot_price_volatility: Dual::<5>::variable(x0[1], 1),
                carrying_cost_rate: Dual::<5>::variable(x0[2], 2),
                net_demand_shock: Dual::<5>::variable(x0[3], 3),
                inventory_convexity_exponent: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &PindyckInventoryConvenienceYieldAnalytics<f64>| {
            a.equilibrium_backwardation_bps + a.equilibrium_spot_price_index
        };
        let ad_obj = ad.equilibrium_backwardation_bps + ad.equilibrium_spot_price_index;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_pindyck_inventory_convenience_yield_equilibrium(
                &mk(xp),
            )) - obj(&evaluate_pindyck_inventory_convenience_yield_equilibrium(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
