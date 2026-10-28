use ql_ad::Real;

/// Specification for the Glasserman & Young (2015, *Journal of Banking &
/// Finance* 50, 383–397) network contagion index and CVA spillover
/// amplification model.
#[derive(Debug, Clone, Copy)]
pub struct GlassermanYoungNetworkContagionXvaSpec<T: Real> {
    /// Financial connectivity index $\beta_i \in (0, 1)$ (fraction of liabilities inside network, e.g., `0.62`).
    pub financial_connectivity_beta: T,
    /// Outside-asset-to-equity leverage ratio $\gamma_i = c_i / w_i > 0$ (e.g., `8.5`).
    pub outside_leverage_gamma: T,
    /// Counterparty-to-originator net worth ratio $w_j / w_i$ (e.g., `1.8`).
    pub relative_net_worth_ratio: T,
    /// Bankruptcy deadweight / fire-sale loss fraction $\delta_{\text{dw}}$ (e.g., `0.22`).
    pub deadweight_bankruptcy_loss: T,
    /// Standalone counterparty CVA $CVA_0$ in basis points (e.g., `34.0`).
    pub standalone_cva_bps: T,
    /// Heavy-tail shock exponent $\alpha_{\text{tail}} > 1$ (e.g., `2.4`).
    pub shock_tail_exponent: T,
}

/// Analytics returned by [`evaluate_glasserman_young_network_contagion_cva_amplification`].
#[derive(Debug, Clone, Copy)]
pub struct GlassermanYoungNetworkContagionXvaAnalytics<T: Real> {
    /// Node contagion index $\mathcal{CI}_i = \beta_i \gamma_i (1 + \delta_{\text{dw}})$.
    pub node_contagion_index: T,
    /// Pairwise contagion vulnerability ratio $\mathcal{V}_{ij}$.
    pub pairwise_vulnerability_ratio: T,
    /// Network CVA amplification multiplier $M_{\text{GY}} > 1$.
    pub network_cva_multiplier: T,
    /// Contagion-amplified total CVA in basis points.
    pub contagion_amplified_cva_bps: T,
}

/// Evaluates the Glasserman & Young (2015) network contagion index and
/// computes the resulting CVA spillover amplification.
#[inline]
pub fn evaluate_glasserman_young_network_contagion_cva_amplification<T: Real>(
    spec: &GlassermanYoungNetworkContagionXvaSpec<T>,
) -> GlassermanYoungNetworkContagionXvaAnalytics<T> {
    let one = T::from_f64(1.0);
    let beta_i = spec
        .financial_connectivity_beta
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.98));
    let gamma_i = spec.outside_leverage_gamma.max_val(T::from_f64(0.5));
    let w_ratio = spec.relative_net_worth_ratio.max_val(T::from_f64(0.1));
    let delta_dw = spec.deadweight_bankruptcy_loss.max_val(T::from_f64(0.01));
    let cva0 = spec.standalone_cva_bps.max_val(T::from_f64(0.5));
    let alpha_tail = spec.shock_tail_exponent.max_val(T::from_f64(1.05));

    let ci = beta_i * gamma_i * (one + delta_dw);
    let vuln = (ci / (w_ratio + ci)) * (one + one / alpha_tail);
    let mult = one + vuln * beta_i * (one + T::from_f64(0.5) * delta_dw);
    let cva_total = mult * cva0;

    GlassermanYoungNetworkContagionXvaAnalytics {
        node_contagion_index: ci,
        pairwise_vulnerability_ratio: vuln,
        network_cva_multiplier: mult,
        contagion_amplified_cva_bps: cva_total,
    }
}

#[cfg(test)]
mod glasserman_young_network_contagion_xva_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn glasserman_young_contagion_xva_invariants_and_ad_parity() {
        let x0 = [0.62, 8.5, 1.8, 0.22, 34.0, 2.4];
        let mk = |v: [f64; 6]| GlassermanYoungNetworkContagionXvaSpec {
            financial_connectivity_beta: v[0],
            outside_leverage_gamma: v[1],
            relative_net_worth_ratio: v[2],
            deadweight_bankruptcy_loss: v[3],
            standalone_cva_bps: v[4],
            shock_tail_exponent: v[5],
        };
        let base = evaluate_glasserman_young_network_contagion_cva_amplification(&mk(x0));
        assert!(base.node_contagion_index > 5.0);
        assert!(base.network_cva_multiplier > 1.3);
        assert!(base.contagion_amplified_cva_bps > x0[4]);

        let ad = evaluate_glasserman_young_network_contagion_cva_amplification(
            &GlassermanYoungNetworkContagionXvaSpec {
                financial_connectivity_beta: Dual::<6>::variable(x0[0], 0),
                outside_leverage_gamma: Dual::<6>::variable(x0[1], 1),
                relative_net_worth_ratio: Dual::<6>::variable(x0[2], 2),
                deadweight_bankruptcy_loss: Dual::<6>::variable(x0[3], 3),
                standalone_cva_bps: Dual::<6>::variable(x0[4], 4),
                shock_tail_exponent: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_glasserman_young_network_contagion_cva_amplification(&mk(xp));
            let fm = evaluate_glasserman_young_network_contagion_cva_amplification(&mk(xm));
            let fd = (fp.contagion_amplified_cva_bps - fm.contagion_amplified_cva_bps) / (2.0 * h);
            let d = ad.contagion_amplified_cva_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
