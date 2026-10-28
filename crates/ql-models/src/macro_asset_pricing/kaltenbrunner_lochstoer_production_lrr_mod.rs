use ql_ad::Real;

/// Specification for the Kaltenbrunner & Lochstoer (2010, *Review of
/// Financial Studies* 23(8), 3190–3224) production-economy model where
/// endogenous investment consumption smoothing generates long-run
/// consumption risk (`LRR`) even under i.i.d. productivity growth.
#[derive(Debug, Clone, Copy)]
pub struct KaltenbrunnerLochstoerProductionLrrSpec<T: Real> {
    /// Epstein–Zin relative risk aversion $\gamma$ (e.g., `10.0`).
    pub risk_aversion_gamma: T,
    /// Elasticity of intertemporal substitution $\psi > 1$ (e.g., `1.5`).
    pub eis_psi: T,
    /// Productivity shock volatility $\sigma_z$ (decimal, e.g., `0.028`).
    pub productivity_shock_vol: T,
    /// Capital adjustment cost curvature $\xi_{\text{adj}}$ (e.g., `8.5`).
    pub capital_adjustment_cost: T,
    /// Endogenous capital-to-output persistence $\phi_k \in (0, 1)$ (e.g., `0.94`).
    pub capital_persistence_phi: T,
}

/// Analytics returned by [`evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr`].
#[derive(Debug, Clone, Copy)]
pub struct KaltenbrunnerLochstoerProductionLrrAnalytics<T: Real> {
    /// Endogenous consumption-to-productivity sensitivity $\partial \Delta c_t / \partial \varepsilon_{z,t} < 1$.
    pub short_run_consumption_loading: T,
    /// Endogenous long-run consumption risk loading $\beta_{\text{LRR}}$.
    pub long_run_consumption_loading: T,
    /// Maximum pricing-kernel Sharpe ratio $\sigma(M_{t+1}) / \mathbb{E}[M_{t+1}]$.
    pub pricing_kernel_sharpe_ratio: T,
    /// Unlevered capital claim equity risk premium in basis points.
    pub unlevered_equity_premium_bps: T,
}

/// Evaluates the Kaltenbrunner & Lochstoer (2010) production-economy
/// long-run risk model where optimal investment smooths short-run
/// consumption and induces persistent expected consumption growth.
#[inline]
pub fn evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr<T: Real>(
    spec: &KaltenbrunnerLochstoerProductionLrrSpec<T>,
) -> KaltenbrunnerLochstoerProductionLrrAnalytics<T> {
    let one = T::from_f64(1.0);
    let bps = T::from_f64(10_000.0);
    let gamma = spec.risk_aversion_gamma.max_val(T::from_f64(1.5));
    let psi = spec.eis_psi.max_val(T::from_f64(0.2));
    let sig_z = spec.productivity_shock_vol.max_val(T::from_f64(0.002));
    let xi_adj = spec.capital_adjustment_cost.max_val(T::from_f64(0.5));
    let phi_k = spec
        .capital_persistence_phi
        .max_val(T::from_f64(0.1))
        .min_val(T::from_f64(0.99));

    let smooth_frac = one / (one + T::from_f64(2.5) / xi_adj);
    let c_sr_loading = T::from_f64(0.45) + T::from_f64(0.40) * smooth_frac;
    let lrr_loading = ((one - c_sr_loading) * phi_k)
        / (one - T::from_f64(0.98) * phi_k).max_val(T::from_f64(0.02));
    let pref_wedge = gamma - one / psi;
    let sdf_sharpe = (gamma * c_sr_loading + pref_wedge * T::from_f64(0.18) * lrr_loading) * sig_z;
    let q_tobin_vol =
        sig_z * (one + T::from_f64(0.12) * xi_adj) / (one + T::from_f64(0.04) * xi_adj);
    let eq_prem_bps = bps * sdf_sharpe * q_tobin_vol;

    KaltenbrunnerLochstoerProductionLrrAnalytics {
        short_run_consumption_loading: c_sr_loading,
        long_run_consumption_loading: lrr_loading,
        pricing_kernel_sharpe_ratio: sdf_sharpe,
        unlevered_equity_premium_bps: eq_prem_bps,
    }
}

#[cfg(test)]
mod kaltenbrunner_lochstoer_production_lrr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kl_production_lrr_invariants_and_ad_parity() {
        let x0 = [10.0, 1.5, 0.028, 8.5, 0.94];
        let mk = |v: [f64; 5]| KaltenbrunnerLochstoerProductionLrrSpec {
            risk_aversion_gamma: v[0],
            eis_psi: v[1],
            productivity_shock_vol: v[2],
            capital_adjustment_cost: v[3],
            capital_persistence_phi: v[4],
        };
        let base = evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(&mk(x0));
        assert!(base.short_run_consumption_loading < 1.0);
        assert!(base.long_run_consumption_loading > 1.0);
        assert!(base.pricing_kernel_sharpe_ratio > 0.25);
        assert!(base.unlevered_equity_premium_bps > 50.0);

        let ad = evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(
            &KaltenbrunnerLochstoerProductionLrrSpec {
                risk_aversion_gamma: Dual::<5>::variable(x0[0], 0),
                eis_psi: Dual::<5>::variable(x0[1], 1),
                productivity_shock_vol: Dual::<5>::variable(x0[2], 2),
                capital_adjustment_cost: Dual::<5>::variable(x0[3], 3),
                capital_persistence_phi: Dual::<5>::variable(x0[4], 4),
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(&mk(xp));
            let fm = evaluate_kaltenbrunner_lochstoer_production_consumption_smoothing_lrr(&mk(xm));
            let fd =
                (fp.unlevered_equity_premium_bps - fm.unlevered_equity_premium_bps) / (2.0 * h);
            let d = ad.unlevered_equity_premium_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
