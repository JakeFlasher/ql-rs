
use ql_ad::Real;

/// Specification for the Lettau & Pelger (2020, *Review of Financial Studies*
/// 33(5), 2274–2325) Risk-Premium Principal Component Analysis (RP-PCA)
/// estimator, which extracts latent factors from the risk-premium-weighted
/// second-moment matrix:
/// $$\Sigma_{\text{RP}}(\gamma_{\text{RP}}) = \frac{1}{T}\sum_{t=1}^T R_t R_t^\top + \gamma_{\text{RP}}\,\bar{R}\bar{R}^\top = \Sigma_{\text{cov}} + (1 + \gamma_{\text{RP}})\,\mu\mu^\top.$$
#[derive(Debug, Clone, Copy)]
pub struct LettauPelgerRiskPremiumPcaSpec<T: Real> {
    /// Time-series variance of the weak/pricing factor $\sigma_F^2$ (e.g., `0.018`).
    pub factor_timeseries_variance: T,
    /// Cross-sectional mean return signal squared $\|\mu_F\|^2$ (e.g., `0.0045`).
    pub factor_mean_signal_norm_sq: T,
    /// RP-PCA cross-sectional pricing weight $\gamma_{\text{RP}} \ge -1$ (e.g., `10.0`).
    pub rp_pca_penalty_gamma: T,
    /// Idiosyncratic noise eigenvalue threshold $\sigma_\varepsilon^2 (1 + N/T)$ (e.g., `0.024`).
    pub noise_eigenvalue_threshold: T,
    /// Effective sample ratio $N / T$ (e.g., `0.45`).
    pub aspect_ratio_n_over_t: T,
}

/// Analytics returned by [`evaluate_lettau_pelger_risk_premium_pca_eigenvalue`].
#[derive(Debug, Clone, Copy)]
pub struct LettauPelgerRiskPremiumPcaAnalytics<T: Real> {
    /// Standard PCA eigenvalue ($\gamma_{\text{RP}} = -1$, covariance only).
    pub standard_pca_eigenvalue: T,
    /// RP-PCA penalized eigenvalue $\lambda_{\text{RP}}(\gamma_{\text{RP}}) = \sigma_F^2 + (1 + \gamma_{\text{RP}})\|\mu_F\|^2$.
    pub rp_pca_boosted_eigenvalue: T,
    /// Signal-to-noise ratio improvement over standard PCA.
    pub signal_to_noise_boost_ratio: T,
    /// Asymptotic eigenvector cosine similarity with true latent factor loading.
    pub factor_recovery_correlation: T,
}

/// Evaluates the Lettau & Pelger (2020) Risk-Premium PCA (RP-PCA) eigenvalue
/// boost and weak-factor recovery correlation.
#[inline]
pub fn evaluate_lettau_pelger_risk_premium_pca_eigenvalue<T: Real>(
    spec: &LettauPelgerRiskPremiumPcaSpec<T>,
) -> LettauPelgerRiskPremiumPcaAnalytics<T> {
    let one = T::from_f64(1.0);
    let sig_f2 = spec.factor_timeseries_variance.max_val(T::from_f64(1e-4));
    let mu_f2 = spec.factor_mean_signal_norm_sq.max_val(T::from_f64(1e-5));
    let gamma_rp = spec.rp_pca_penalty_gamma.max_val(T::from_f64(0.0));
    let noise_th = spec.noise_eigenvalue_threshold.max_val(T::from_f64(1e-4));
    let c_ratio = spec.aspect_ratio_n_over_t.max_val(T::from_f64(0.05));

    let std_eig = sig_f2;
    let rp_eig = sig_f2 + (one + gamma_rp) * mu_f2;
    let eff_noise = noise_th * (one + T::from_f64(0.25) * c_ratio);
    let snr_boost = (rp_eig / eff_noise) / (std_eig / eff_noise).max_val(T::from_f64(1e-6));

    // BBP-style phase transition smoothed recovery correlation
    let signal_strength = rp_eig / eff_noise;
    let rec_corr = signal_strength / (one + signal_strength * signal_strength).sqrt();

    LettauPelgerRiskPremiumPcaAnalytics {
        standard_pca_eigenvalue: std_eig,
        rp_pca_boosted_eigenvalue: rp_eig,
        signal_to_noise_boost_ratio: snr_boost,
        factor_recovery_correlation: rec_corr,
    }
}

#[cfg(test)]
mod lettau_pelger_rp_pca_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lettau_pelger_rp_pca_invariants_and_ad_parity() {
        let x0 = [0.018, 0.0045, 10.0, 0.024, 0.45];
        let mk = |v: [f64; 5]| LettauPelgerRiskPremiumPcaSpec {
            factor_timeseries_variance: v[0],
            factor_mean_signal_norm_sq: v[1],
            rp_pca_penalty_gamma: v[2],
            noise_eigenvalue_threshold: v[3],
            aspect_ratio_n_over_t: v[4],
        };
        let base = evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&mk(x0));
        assert!(base.rp_pca_boosted_eigenvalue > base.standard_pca_eigenvalue);
        assert!(base.signal_to_noise_boost_ratio > 2.5);
        assert!(base.factor_recovery_correlation > 0.70 && base.factor_recovery_correlation < 1.0);

        let ad =
            evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&LettauPelgerRiskPremiumPcaSpec {
                factor_timeseries_variance: Dual::<5>::variable(x0[0], 0),
                factor_mean_signal_norm_sq: Dual::<5>::variable(x0[1], 1),
                rp_pca_penalty_gamma: Dual::<5>::variable(x0[2], 2),
                noise_eigenvalue_threshold: Dual::<5>::variable(x0[3], 3),
                aspect_ratio_n_over_t: Dual::<5>::variable(x0[4], 4),
            });
        let obj = |a: &LettauPelgerRiskPremiumPcaAnalytics<f64>| {
            100.0 * a.rp_pca_boosted_eigenvalue + a.factor_recovery_correlation
        };
        let ad_obj =
            Dual::from_f64(100.0) * ad.rp_pca_boosted_eigenvalue + ad.factor_recovery_correlation;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&mk(xp)))
                - obj(&evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
