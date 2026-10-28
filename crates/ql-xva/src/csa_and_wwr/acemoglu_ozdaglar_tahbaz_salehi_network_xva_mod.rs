use ql_ad::Real;

/// Specification for the Acemoglu, Ozdaglar & Tahbaz-Salehi (2015, *American
/// Economic Review* 105(2), 564–608) financial network phase-transition
/// model ("robust-yet-fragile" contagion regime switch) and systemic XVA.
#[derive(Debug, Clone, Copy)]
pub struct AcemogluOzdaglarTahbazSalehiNetworkXvaSpec<T: Real> {
    /// Aggregate negative liquidity/asset shock $\varepsilon$ (e.g., `28.0`).
    pub aggregate_shock_magnitude: T,
    /// Network aggregate liquid buffer threshold $\varepsilon^* = \sum_i c_i$ (e.g., `24.0`).
    pub phase_transition_buffer_threshold: T,
    /// Interbank network density / completeness parameter $\delta_{\text{net}} \in (0, 1)$ (e.g., `0.78`).
    pub network_completeness_density: T,
    /// Senior liquidation fire-sale cost parameter $\zeta_{\text{liq}}$ (e.g., `0.35`).
    pub liquidation_cost_severity: T,
    /// Baseline bilateral CVA $CVA_0$ in basis points (e.g., `36.0`).
    pub baseline_cva_bps: T,
}

/// Analytics returned by [`evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva`].
#[derive(Debug, Clone, Copy)]
pub struct AcemogluOzdaglarTahbazSalehiNetworkXvaAnalytics<T: Real> {
    /// Smooth phase-transition regime indicator $\mathcal{P}(\varepsilon > \varepsilon^*) \in (0, 1)$.
    pub fragile_regime_probability: T,
    /// Risk-sharing attenuation below threshold vs. contagion amplification above threshold.
    pub network_amplification_factor: T,
    /// Phase-transition systemic XVA in basis points.
    pub systemic_phase_transition_xva_bps: T,
}

/// Evaluates the Acemoglu, Ozdaglar & Tahbaz-Salehi (2015) financial
/// network phase-transition XVA model where high network density absorbs
/// small shocks ($\varepsilon < \varepsilon^*$) but amplifies large shocks
/// ($\varepsilon > \varepsilon^*$).
#[inline]
pub fn evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva<T: Real>(
    spec: &AcemogluOzdaglarTahbazSalehiNetworkXvaSpec<T>,
) -> AcemogluOzdaglarTahbazSalehiNetworkXvaAnalytics<T> {
    let one = T::from_f64(1.0);
    let eps = spec.aggregate_shock_magnitude.max_val(T::from_f64(0.5));
    let eps_star = spec
        .phase_transition_buffer_threshold
        .max_val(T::from_f64(1.0));
    let density = spec
        .network_completeness_density
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let zeta = spec.liquidation_cost_severity.max_val(T::from_f64(0.02));
    let cva0 = spec.baseline_cva_bps.max_val(T::from_f64(1.0));

    let excess_gap = (eps - eps_star) / eps_star;
    let p_fragile = one / (one + (T::from_f64(-6.0) * excess_gap).exp());
    let absorption_relief = T::from_f64(0.35) * density * (one - p_fragile);
    let cascade_surge = (one + T::from_f64(1.8) * density * zeta)
        * p_fragile
        * (one + excess_gap.max_val(T::from_f64(0.0)));
    let amp_factor = (one - absorption_relief + cascade_surge).max_val(T::from_f64(0.2));
    let xva_bps = cva0 * amp_factor;

    AcemogluOzdaglarTahbazSalehiNetworkXvaAnalytics {
        fragile_regime_probability: p_fragile,
        network_amplification_factor: amp_factor,
        systemic_phase_transition_xva_bps: xva_bps,
    }
}

#[cfg(test)]
mod acemoglu_ozdaglar_tahbaz_salehi_network_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn aots_network_phase_transition_xva_invariants_and_ad_parity() {
        let x0 = [28.0, 24.0, 0.78, 0.35, 36.0];
        let mk = |v: [f64; 5]| AcemogluOzdaglarTahbazSalehiNetworkXvaSpec {
            aggregate_shock_magnitude: v[0],
            phase_transition_buffer_threshold: v[1],
            network_completeness_density: v[2],
            liquidation_cost_severity: v[3],
            baseline_cva_bps: v[4],
        };
        let base = evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(&mk(x0));
        assert!(base.fragile_regime_probability > 0.5);
        assert!(base.network_amplification_factor > 1.5);
        assert!(base.systemic_phase_transition_xva_bps > x0[4]);

        let ad = evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(
            &AcemogluOzdaglarTahbazSalehiNetworkXvaSpec {
                aggregate_shock_magnitude: Dual::<5>::variable(x0[0], 0),
                phase_transition_buffer_threshold: Dual::<5>::variable(x0[1], 1),
                network_completeness_density: Dual::<5>::variable(x0[2], 2),
                liquidation_cost_severity: Dual::<5>::variable(x0[3], 3),
                baseline_cva_bps: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(&mk(xp));
            let fm = evaluate_acemoglu_ozdaglar_tahbaz_salehi_network_phase_transition_xva(&mk(xm));
            let fd = (fp.systemic_phase_transition_xva_bps - fm.systemic_phase_transition_xva_bps)
                / (2.0 * h);
            let d = ad.systemic_phase_transition_xva_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
