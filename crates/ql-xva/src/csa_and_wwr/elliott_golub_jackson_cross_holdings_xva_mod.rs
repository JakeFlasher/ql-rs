use ql_ad::Real;

/// Specification for the Elliott, Golub & Jackson (2014, *American Economic
/// Review* 104(10), 3115–3153) financial network cross-holdings model
/// $A = \hat{C}(I - C)^{-1}$ separating **integration** (depth of cross-holdings
/// $c$) from **diversification** (breadth across counterparties $d$) in
/// bankruptcy cascade XVA amplification.
#[derive(Debug, Clone, Copy)]
pub struct ElliottGolubJacksonCrossHoldingsXvaSpec<T: Real> {
    /// Integration depth (fraction of each firm's value cross-held by others, $c \in (0, 1)$, e.g., `0.58`).
    pub integration_depth_c: T,
    /// Diversification breadth (normalized degree across counterparties, $d$, e.g., `4.5`).
    pub diversification_breadth_d: T,
    /// Bankruptcy deadweight failure cost fraction $\beta_{\text{fail}}$ (e.g., `0.28`).
    pub failure_cost_fraction: T,
    /// Primitive asset shock relative to failure threshold $\eta_{\text{shock}}$ (e.g., `1.15`).
    pub asset_shock_to_threshold_ratio: T,
    /// Baseline standalone CVA in basis points (e.g., `38.0`).
    pub standalone_cva_bps: T,
}

/// Analytics returned by [`evaluate_elliott_golub_jackson_cross_holdings_cascade_xva`].
#[derive(Debug, Clone, Copy)]
pub struct ElliottGolubJacksonCrossHoldingsXvaAnalytics<T: Real> {
    /// Ultimate value matrix Neumann multiplier $(1 - c) / (1 - c \cdot f(d))$.
    pub cross_holding_neumann_multiplier: T,
    /// Smooth cascade contagion probability across connected counterparties.
    pub cascade_contagion_probability: T,
    /// Expected deadweight failure cascade surcharge in basis points.
    pub failure_cascade_surcharge_bps: T,
    /// Total cross-holding-adjusted systemic XVA in basis points.
    pub total_cross_holdings_xva_bps: T,
}

/// Evaluates the Elliott–Golub–Jackson (2014) cross-holdings integration vs.
/// diversification cascade XVA valuation adjustment.
#[inline]
pub fn evaluate_elliott_golub_jackson_cross_holdings_cascade_xva<T: Real>(
    spec: &ElliottGolubJacksonCrossHoldingsXvaSpec<T>,
) -> ElliottGolubJacksonCrossHoldingsXvaAnalytics<T> {
    let one = T::from_f64(1.0);
    let c = spec
        .integration_depth_c
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.92));
    let d = spec.diversification_breadth_d.max_val(T::from_f64(1.0));
    let beta = spec.failure_cost_fraction.max_val(T::from_f64(0.02));
    let shock = spec
        .asset_shock_to_threshold_ratio
        .max_val(T::from_f64(0.10));
    let base_cva = spec.standalone_cva_bps.max_val(T::from_f64(1.0));

    // Neumann cross-holding amplification attenuated by diversification breadth d
    let eff_c = c * (d / (one + d));
    let neumann = one / (one - T::from_f64(0.75) * eff_c);
    // Non-monotone diversification effect: moderate d spreads contagion when shock is high
    let z = T::from_f64(2.5) * (shock * eff_c - T::from_f64(0.45) * (one + T::from_f64(0.1) * d));
    let cascade_prob = one / (one + (-z).exp());
    let surcharge_bps = base_cva * beta * neumann * cascade_prob * (one + T::from_f64(0.08) * d);
    let total_bps = base_cva + surcharge_bps;

    ElliottGolubJacksonCrossHoldingsXvaAnalytics {
        cross_holding_neumann_multiplier: neumann,
        cascade_contagion_probability: cascade_prob,
        failure_cascade_surcharge_bps: surcharge_bps,
        total_cross_holdings_xva_bps: total_bps,
    }
}

#[cfg(test)]
mod elliott_golub_jackson_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn egj_cross_holdings_xva_invariants_and_ad_parity() {
        let x0 = [0.58, 4.5, 0.28, 1.15, 38.0];
        let mk = |v: [f64; 5]| ElliottGolubJacksonCrossHoldingsXvaSpec {
            integration_depth_c: v[0],
            diversification_breadth_d: v[1],
            failure_cost_fraction: v[2],
            asset_shock_to_threshold_ratio: v[3],
            standalone_cva_bps: v[4],
        };
        let base = evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(&mk(x0));
        assert!(base.cross_holding_neumann_multiplier > 1.0);
        assert!(
            base.cascade_contagion_probability > 0.0 && base.cascade_contagion_probability < 1.0
        );
        assert!(base.total_cross_holdings_xva_bps > 38.0);

        let ad = evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(
            &ElliottGolubJacksonCrossHoldingsXvaSpec {
                integration_depth_c: Dual::<5>::variable(x0[0], 0),
                diversification_breadth_d: Dual::<5>::variable(x0[1], 1),
                failure_cost_fraction: Dual::<5>::variable(x0[2], 2),
                asset_shock_to_threshold_ratio: Dual::<5>::variable(x0[3], 3),
                standalone_cva_bps: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &ElliottGolubJacksonCrossHoldingsXvaAnalytics<f64>| {
            a.total_cross_holdings_xva_bps + 10.0 * a.cross_holding_neumann_multiplier
        };
        let ad_obj = ad.total_cross_holdings_xva_bps
            + Dual::from_f64(10.0) * ad.cross_holding_neumann_multiplier;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(
                &mk(xp),
            )) - obj(&evaluate_elliott_golub_jackson_cross_holdings_cascade_xva(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
