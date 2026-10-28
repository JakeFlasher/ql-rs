
use ql_ad::Real;

/// Specification for the Carlson, Khokher & Titman (2007, *Journal of
/// Finance* 62(4), 1663–1703) equilibrium exhaustible resource model with
/// convex production adjustment costs and Hotelling scarcity rent.
#[derive(Debug, Clone, Copy)]
pub struct CarlsonKhokherTitmanResourceSpec<T: Real> {
    /// Current demand state / marginal revenue shock $D_t$ (e.g., `78.0`).
    pub demand_state_level: T,
    /// Marginal extraction cost $c_{\text{ext}}$ (e.g., `34.0`).
    pub unit_extraction_cost: T,
    /// Production rate adjustment cost convexity $\zeta_{\text{adj}}$ (e.g., `0.45`).
    pub adjustment_cost_convexity: T,
    /// Reserve depletion hazard / scarcity rate $\eta_{\text{dep}}$ (e.g., `0.038`).
    pub reserve_depletion_rate: T,
    /// Demand shock volatility $\sigma_D$ (e.g., `0.28`).
    pub demand_volatility: T,
}

/// Analytics returned by [`evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium`].
#[derive(Debug, Clone, Copy)]
pub struct CarlsonKhokherTitmanResourceAnalytics<T: Real> {
    /// Equilibrium spot price $P_t = c_{\text{ext}} + \text{Hotelling Rent} + \text{Adjustment Wedge}$.
    pub equilibrium_spot_price: T,
    /// Shadow Hotelling exhaustibility scarcity rent per barrel.
    pub hotelling_scarcity_rent: T,
    /// Short-maturityspot price volatility $\sigma_{\text{spot}}$ (amplified by adjustment costs).
    pub short_run_spot_volatility: T,
    /// Long-to-short maturity futures volatility attenuation ratio $\sigma_{\text{long}} / \sigma_{\text{spot}} < 1$.
    pub long_to_short_vol_ratio: T,
}

/// Evaluates the Carlson, Khokher & Titman (2007) equilibrium exhaustible
/// resource price, Hotelling rent, and adjustment-cost volatility amplification.
#[inline]
pub fn evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium<T: Real>(
    spec: &CarlsonKhokherTitmanResourceSpec<T>,
) -> CarlsonKhokherTitmanResourceAnalytics<T> {
    let one = T::from_f64(1.0);
    let d_lvl = spec.demand_state_level.max_val(T::from_f64(5.0));
    let c_ext = spec.unit_extraction_cost.max_val(T::from_f64(1.0));
    let zeta = spec.adjustment_cost_convexity.max_val(T::from_f64(0.02));
    let eta_dep = spec.reserve_depletion_rate.max_val(T::from_f64(0.002));
    let sig_d = spec.demand_volatility.max_val(T::from_f64(0.02));

    let hotelling_rent = (d_lvl - c_ext).max_val(T::from_f64(1.0))
        * (eta_dep / (eta_dep + T::from_f64(0.045)))
        * (one + T::from_f64(0.25) * sig_d);
    let adj_wedge = d_lvl * zeta * sig_d * T::from_f64(0.32);
    let spot = c_ext + hotelling_rent + adj_wedge;

    // Convex adjustment costs make short-run supply inelastic, amplifying spot vol
    let short_vol = sig_d * (one + T::from_f64(0.85) * zeta);
    // Long-run supply adjusts while Hotelling scarcity persists
    let long_vol = sig_d * (T::from_f64(0.55) + T::from_f64(2.5) * eta_dep);
    let vol_ratio = long_vol / short_vol.max_val(T::from_f64(1e-6));

    CarlsonKhokherTitmanResourceAnalytics {
        equilibrium_spot_price: spot,
        hotelling_scarcity_rent: hotelling_rent,
        short_run_spot_volatility: short_vol,
        long_to_short_vol_ratio: vol_ratio,
    }
}

#[cfg(test)]
mod carlson_khokher_titman_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ckt_exhaustible_resource_invariants_and_ad_parity() {
        let x0 = [78.0, 34.0, 0.45, 0.038, 0.28];
        let mk = |v: [f64; 5]| CarlsonKhokherTitmanResourceSpec {
            demand_state_level: v[0],
            unit_extraction_cost: v[1],
            adjustment_cost_convexity: v[2],
            reserve_depletion_rate: v[3],
            demand_volatility: v[4],
        };
        let base = evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium(&mk(x0));
        assert!(base.equilibrium_spot_price > 55.0);
        assert!(base.hotelling_scarcity_rent > 15.0);
        assert!(base.short_run_spot_volatility > 0.28);
        assert!(base.long_to_short_vol_ratio < 0.80 && base.long_to_short_vol_ratio > 0.30);

        let ad = evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium(
            &CarlsonKhokherTitmanResourceSpec {
                demand_state_level: Dual::<5>::variable(x0[0], 0),
                unit_extraction_cost: Dual::<5>::variable(x0[1], 1),
                adjustment_cost_convexity: Dual::<5>::variable(x0[2], 2),
                reserve_depletion_rate: Dual::<5>::variable(x0[3], 3),
                demand_volatility: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &CarlsonKhokherTitmanResourceAnalytics<f64>| {
            a.equilibrium_spot_price + 10.0 * a.short_run_spot_volatility
        };
        let ad_obj =
            ad.equilibrium_spot_price + Dual::from_f64(10.0) * ad.short_run_spot_volatility;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd =
                (obj(&evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium(&mk(xp)))
                    - obj(
                        &evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium(&mk(xm)),
                    ))
                    / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
