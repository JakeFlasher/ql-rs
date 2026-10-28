
use ql_ad::Real;

/// Specification for the Giglio & Xiu (2021, *Journal of Political Economy*
/// 129(8), 2383–2438) rotation-invariant Three-Pass PCA risk-premium
/// estimator in the presence of omitted factors and measurement error.
#[derive(Debug, Clone, Copy)]
pub struct GiglioXiuThreePassPcaFactorSpec<T: Real> {
    /// Pass 2 latent factor 1 risk premium $\hat{\lambda}_1$ in bps (e.g., `64.0`).
    pub latent_factor_1_premium_bps: T,
    /// Pass 2 latent factor 2 risk premium $\hat{\lambda}_2$ in bps (e.g., `38.0`).
    pub latent_factor_2_premium_bps: T,
    /// Pass 3 time-series projection loading $\hat{\eta}_1$ of $g_t$ on $v_{1,t}$ (e.g., `0.55`).
    pub projection_loading_1: T,
    /// Pass 3 time-series projection loading $\hat{\eta}_2$ of $g_t$ on $v_{2,t}$ (e.g., `0.42`).
    pub projection_loading_2: T,
    /// Spanning $R_g^2 \in (0, 1)$ of observable factor $g_t$ on latent PCA factors (e.g., `0.68`).
    pub factor_spanning_r2: T,
    /// Omitted-factor cross-sectional covariance bias $b_{\text{omitted}}$ in bps (e.g., `18.5`).
    pub omitted_factor_bias_bps: T,
}

/// Analytics returned by [`evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium`].
#[derive(Debug, Clone, Copy)]
pub struct GiglioXiuThreePassPcaFactorAnalytics<T: Real> {
    /// Rotation-invariant Three-Pass risk premium $\hat{\gamma}_g^{\text{3-pass}} = \hat{\eta}\hat{\lambda}$ in bps.
    pub three_pass_risk_premium_bps: T,
    /// Biased two-pass Fama–MacBeth risk premium $\hat{\gamma}_g^{\text{2-pass}}$ in bps.
    pub biased_two_pass_premium_bps: T,
    /// Omitted-factor and measurement-error bias correction $\hat{\gamma}_g^{\text{3-pass}} - \hat{\gamma}_g^{\text{2-pass}}$ in bps.
    pub bias_correction_bps: T,
    /// Noise-to-signal attenuation ratio $(1 - R_g^2) / R_g^2$.
    pub measurement_noise_ratio: T,
}

/// Evaluates the Giglio & Xiu (2021) Three-Pass PCA risk-premium estimator
/// for an observable factor subject to omitted latent factors and measurement noise.
#[inline]
pub fn evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium<T: Real>(
    spec: &GiglioXiuThreePassPcaFactorSpec<T>,
) -> GiglioXiuThreePassPcaFactorAnalytics<T> {
    let one = T::from_f64(1.0);
    let lam1 = spec.latent_factor_1_premium_bps;
    let lam2 = spec.latent_factor_2_premium_bps;
    let eta1 = spec.projection_loading_1;
    let eta2 = spec.projection_loading_2;
    let r2_g = spec
        .factor_spanning_r2
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.99));
    let bias_omitted = spec.omitted_factor_bias_bps;

    let three_pass = eta1 * lam1 + eta2 * lam2;
    let two_pass = r2_g * three_pass + bias_omitted;
    let corr_bps = three_pass - two_pass;
    let noise_ratio = (one - r2_g) / r2_g;

    GiglioXiuThreePassPcaFactorAnalytics {
        three_pass_risk_premium_bps: three_pass,
        biased_two_pass_premium_bps: two_pass,
        bias_correction_bps: corr_bps,
        measurement_noise_ratio: noise_ratio,
    }
}

#[cfg(test)]
mod giglio_xiu_three_pass_pca_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn giglio_xiu_three_pass_pca_invariants_and_ad_parity() {
        let x0 = [64.0, 38.0, 0.55, 0.42, 0.68, 18.5];
        let mk = |v: [f64; 6]| GiglioXiuThreePassPcaFactorSpec {
            latent_factor_1_premium_bps: v[0],
            latent_factor_2_premium_bps: v[1],
            projection_loading_1: v[2],
            projection_loading_2: v[3],
            factor_spanning_r2: v[4],
            omitted_factor_bias_bps: v[5],
        };
        let base = evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(&mk(x0));
        assert!((base.three_pass_risk_premium_bps - (0.55 * 64.0 + 0.42 * 38.0)).abs() < 1e-9);
        assert!(base.measurement_noise_ratio > 0.4);
        assert!(base.bias_correction_bps.abs() > 1.0);

        let ad = evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(
            &GiglioXiuThreePassPcaFactorSpec {
                latent_factor_1_premium_bps: Dual::<6>::variable(x0[0], 0),
                latent_factor_2_premium_bps: Dual::<6>::variable(x0[1], 1),
                projection_loading_1: Dual::<6>::variable(x0[2], 2),
                projection_loading_2: Dual::<6>::variable(x0[3], 3),
                factor_spanning_r2: Dual::<6>::variable(x0[4], 4),
                omitted_factor_bias_bps: Dual::<6>::variable(x0[5], 5),
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fp = evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(&mk(xp));
            let fm = evaluate_giglio_xiu_three_pass_pca_omitted_factor_premium(&mk(xm));
            let fd = (fp.biased_two_pass_premium_bps - fm.biased_two_pass_premium_bps) / (2.0 * h);
            let d = ad.biased_two_pass_premium_bps.d[i];
            assert!(d.abs() > 1e-9, "zero derivative at index {i}");
            assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
        }
    }
}
