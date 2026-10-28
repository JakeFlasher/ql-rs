
use ql_ad::Real;

/// Specification for the Aït-Sahalia & Xiu (2017, *Journal of Econometrics*
/// 201(2), 384–399; *JASA* 2019) high-frequency Principal Component Analysis
/// (HF-PCA) estimator separating continuous integrated factor eigenvalues
/// from discontinuous co-jump factor eigenvalues over infill blocks.
#[derive(Debug, Clone, Copy)]
pub struct AitSahaliaXiuHighFrequencyPcaSpec<T: Real> {
    /// Dominant eigenvalue of total realized quadratic covariation $\lambda_1^{\text{RV}}$ (e.g., `0.048`).
    pub total_realized_dominant_eigenvalue: T,
    /// Dominant eigenvalue of threshold-truncated continuous covariation $\lambda_1^{C}$ (e.g., `0.034`).
    pub truncated_continuous_eigenvalue: T,
    /// Cross-sectional dimension $p$ of the asset panel (e.g., `100.0`).
    pub asset_dimension_p: T,
    /// High-frequency sampling count $n$ per day (e.g., `390.0`).
    pub intraday_sample_size_n: T,
    /// Residual idiosyncratic continuous variance trace $\text{Tr}(\Sigma_\varepsilon^C)$ (e.g., `0.018`).
    pub idiosyncratic_continuous_trace: T,
}

/// Analytics returned by [`evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation`].
#[derive(Debug, Clone, Copy)]
pub struct AitSahaliaXiuHighFrequencyPcaAnalytics<T: Real> {
    /// Bias-corrected continuous systematic factor eigenvalue $\hat{\lambda}_1^{C}$.
    pub bias_corrected_continuous_eigenvalue: T,
    /// Implied co-jump systematic eigenvalue $\hat{\lambda}_1^{J} = \lambda_1^{\text{RV}} - \hat{\lambda}_1^{C}$.
    pub systematic_cojump_eigenvalue: T,
    /// Continuous systematic explained variance share.
    pub continuous_factor_explained_share: T,
    /// Share of systematic factor risk driven by discontinuous market jumps.
    pub jump_factor_variation_share: T,
}

/// Evaluates the Aït-Sahalia & Xiu (2017, 2019) high-frequency PCA continuous
/// vs. jump factor eigenvalue decomposition.
#[inline]
pub fn evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation<T: Real>(
    spec: &AitSahaliaXiuHighFrequencyPcaSpec<T>,
) -> AitSahaliaXiuHighFrequencyPcaAnalytics<T> {
    let lam_rv = spec
        .total_realized_dominant_eigenvalue
        .max_val(T::from_f64(1e-4));
    let lam_c = spec
        .truncated_continuous_eigenvalue
        .max_val(T::from_f64(1e-4));
    let p = spec.asset_dimension_p.max_val(T::from_f64(5.0));
    let n = spec.intraday_sample_size_n.max_val(T::from_f64(30.0));
    let tr_eps = spec
        .idiosyncratic_continuous_trace
        .max_val(T::from_f64(1e-4));

    // High-dimensional Marchenko-Pastur / infill finite-sample eigenvalue bias correction O(p/n * tr_eps / p)
    let mp_bias = (tr_eps / p) * (T::from_f64(1.0) + p / n);
    let lam_c_corr = (lam_c - mp_bias).max_val(T::from_f64(1e-5));
    let lam_j = (lam_rv - lam_c_corr).max_val(T::from_f64(1e-5));

    let total_cont_var = lam_c_corr + tr_eps;
    let cont_share = lam_c_corr / total_cont_var.max_val(T::from_f64(1e-6));
    let jump_share = lam_j / (lam_c_corr + lam_j).max_val(T::from_f64(1e-6));

    AitSahaliaXiuHighFrequencyPcaAnalytics {
        bias_corrected_continuous_eigenvalue: lam_c_corr,
        systematic_cojump_eigenvalue: lam_j,
        continuous_factor_explained_share: cont_share,
        jump_factor_variation_share: jump_share,
    }
}

#[cfg(test)]
mod ait_sahalia_xiu_hfpca_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn asx_high_frequency_pca_invariants_and_ad_parity() {
        let x0 = [0.048, 0.034, 100.0, 390.0, 0.018];
        let mk = |v: [f64; 5]| AitSahaliaXiuHighFrequencyPcaSpec {
            total_realized_dominant_eigenvalue: v[0],
            truncated_continuous_eigenvalue: v[1],
            asset_dimension_p: v[2],
            intraday_sample_size_n: v[3],
            idiosyncratic_continuous_trace: v[4],
        };
        let base = evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(&mk(x0));
        assert!(base.bias_corrected_continuous_eigenvalue > 0.030);
        assert!(base.systematic_cojump_eigenvalue > 0.010);
        assert!(base.continuous_factor_explained_share > 0.50);
        assert!(base.jump_factor_variation_share > 0.20 && base.jump_factor_variation_share < 0.45);

        let ad = evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(
            &AitSahaliaXiuHighFrequencyPcaSpec {
                total_realized_dominant_eigenvalue: Dual::<5>::variable(x0[0], 0),
                truncated_continuous_eigenvalue: Dual::<5>::variable(x0[1], 1),
                asset_dimension_p: Dual::<5>::variable(x0[2], 2),
                intraday_sample_size_n: Dual::<5>::variable(x0[3], 3),
                idiosyncratic_continuous_trace: Dual::<5>::variable(x0[4], 4),
            },
        );
        let obj = |a: &AitSahaliaXiuHighFrequencyPcaAnalytics<f64>| {
            a.continuous_factor_explained_share + a.jump_factor_variation_share
        };
        let ad_obj = ad.continuous_factor_explained_share + ad.jump_factor_variation_share;
        assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-12);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let fd = (obj(&evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(&mk(xp)))
                - obj(&evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(&mk(xm))))
                / (2.0 * h);
            assert!(ad_obj.d[i].abs() > 1e-9);
            assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}
