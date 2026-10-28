
use ql_ad::Real;

/// Specification for the Backus, Foresi & Telmer (2001, *Journal of Finance*
/// 56(1), 279–313) two-country Cox–Ingersoll–Ross affine pricing kernel
/// model of the FX forward premium anomaly ($\beta_{\text{Fama}} < 0$).
#[derive(Debug, Clone, Copy)]
pub struct BackusForesiTelmerAffineFxSpec<T: Real> {
    /// Domestic state variable $z_{1,t} > 0$ driving asymmetric price of risk (e.g., `0.032`).
    pub domestic_state_z1: T,
    /// Foreign state variable $z_{2,t} > 0$ driving foreign price of risk (e.g., `0.048`).
    pub foreign_state_z2: T,
    /// Domestic pricing-kernel volatility sensitivity $\lambda_1^d$ (e.g., `1.85`).
    pub domestic_kernel_vol_loading: T,
    /// Cross-country pricing-kernel volatility sensitivity $\lambda_2^d$ (e.g., `0.42`).
    pub cross_kernel_vol_loading: T,
    /// State variable volatility scale $\sigma_z$ (e.g., `0.065`).
    pub state_volatility_scale: T,
}

/// Analytics returned by [`evaluate_backus_foresi_telmer_affine_fx_forward_anomaly`].
#[derive(Debug, Clone, Copy)]
pub struct BackusForesiTelmerAffineFxAnalytics<T: Real> {
    /// Implied forward premium $f_t - s_t = r_t^d - r_t^f$ in basis points.
    pub forward_interest_differential_bps: T,
    /// Expected log spot depreciation $\mathbb{E}_t[s_{t+1} - s_t]$ in basis points.
    pub expected_depreciation_bps: T,
    /// Conditional currency risk premium $p_t = (f_t - s_t) - \mathbb{E}_t[\Delta s_{t+1}]$ in bps.
    pub conditional_fx_risk_premium_bps: T,
    /// Implied Fama regression slope $\beta_{\text{UIP}} = \frac{\text{Cov}(\mathbb{E}_t[\Delta s], f_t - s_t)}{\text{Var}(f_t - s_t)}$.
    pub fama_uip_regression_slope: T,
}

/// Evaluates the Backus, Foresi & Telmer (2001) affine pricing-kernel FX
/// forward anomaly and Fama UIP regression slope.
#[inline]
pub fn evaluate_backus_foresi_telmer_affine_fx_forward_anomaly<T: Real>(
    spec: &BackusForesiTelmerAffineFxSpec<T>,
) -> BackusForesiTelmerAffineFxAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let z1 = spec.domestic_state_z1.max_val(T::from_f64(1e-4));
    let z2 = spec.foreign_state_z2.max_val(T::from_f64(1e-4));
    let l1 = spec.domestic_kernel_vol_loading.max_val(T::from_f64(0.10));
    let l2 = spec.cross_kernel_vol_loading.max_val(T::from_f64(0.05));
    let sig_z = spec.state_volatility_scale.max_val(T::from_f64(0.005));

    // Symmetric two-country BFT specification:
    // -ln M^d = (alpha + z1 + z2) + l1*sqrt(z1)*e1 + l2*sqrt(z2)*e2
    // -ln M^f = (alpha + z1 + z2) + l2*sqrt(z1)*e1 + l1*sqrt(z2)*e2
    // The affine state-price normalization gives a positive interest-rate
    // loading on the state differential, while the physical expected spot
    // change carries the opposite loading.  This is the BFT mechanism for
    // the negative forward-premium (Fama/UIP) slope.
    let l_diff2 = l1 * l1 - l2 * l2;
    let state_loading = one + half * l_diff2;
    let r_diff = state_loading * (z1 - z2);
    let exp_dep = -half * l_diff2 * (z1 - z2) * (one + sig_z);
    let rp = r_diff - exp_dep;

    let bps = T::from_f64(10_000.0);
    // Fama slope beta = Cov(E[ds], r^d - r^f) / Var(r^d - r^f)
    let num_slope = -half * l_diff2 * (T::from_f64(1.0) + sig_z);
    let den_slope = state_loading;
    let beta_uip = num_slope / den_slope;

    BackusForesiTelmerAffineFxAnalytics {
        forward_interest_differential_bps: r_diff * bps,
        expected_depreciation_bps: exp_dep * bps,
        conditional_fx_risk_premium_bps: rp * bps,
        fama_uip_regression_slope: beta_uip,
    }
}

#[cfg(test)]
mod backus_foresi_telmer_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bft_affine_fx_invariants_and_ad_parity() {
        let x0 = [0.032, 0.048, 1.85, 0.42, 0.065];
        let mk = |v: [f64; 5]| BackusForesiTelmerAffineFxSpec {
            domestic_state_z1: v[0],
            foreign_state_z2: v[1],
            domestic_kernel_vol_loading: v[2],
            cross_kernel_vol_loading: v[3],
            state_volatility_scale: v[4],
        };
        let base = evaluate_backus_foresi_telmer_affine_fx_forward_anomaly(&mk(x0));
        assert!(base.fama_uip_regression_slope < 0.0);
        assert!(base.conditional_fx_risk_premium_bps != 0.0);

        let ad = evaluate_backus_foresi_telmer_affine_fx_forward_anomaly(
            &BackusForesiTelmerAffineFxSpec {
                domestic_state_z1: Dual::<5>::variable(x0[0], 0),
                foreign_state_z2: Dual::<5>::variable(x0[1], 1),
                domestic_kernel_vol_loading: Dual::<5>::variable(x0[2], 2),
                cross_kernel_vol_loading: Dual::<5>::variable(x0[3], 3),
                state_volatility_scale: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &BackusForesiTelmerAffineFxAnalytics<f64>| {
            a.conditional_fx_risk_premium_bps + 10.0 * a.fama_uip_regression_slope
        };
        let ad_obj = ad.conditional_fx_risk_premium_bps
            + Dual::from_f64(10.0) * ad.fama_uip_regression_slope;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_backus_foresi_telmer_affine_fx_forward_anomaly(
                &mk(xp),
            )) - obj(&evaluate_backus_foresi_telmer_affine_fx_forward_anomaly(
                &mk(xm),
            ))) / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
