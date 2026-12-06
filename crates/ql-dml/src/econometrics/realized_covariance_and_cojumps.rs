//! High-frequency realized covariance, Hayashi-Yoshida pre-averaging, POET factor covariance, jump betas, and cojump tests.

use ql_ad::Real;

/// Specification for the Aït-Sahalia & Xiu (2017, *Journal of Econometrics*
/// 201(2), 384–399; *JASA* 2019) high-frequency Principal Component Analysis
/// (HF-PCA) estimator separating continuous integrated factor eigenvalues
/// from discontinuous co-jump factor eigenvalues over infill blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Configuration for Bollerslev, Li & Todorov (2016) continuous vs. discontinuous jump betas.
///
/// Reference: Bollerslev, T., Li, S. Z., & Todorov, V. (2016), "Roughing Up Beta: Continuous Versus
/// Discontinuous Betas and the Cross Section of Expected Stock Returns", *Journal of Financial Economics* 120(3), 464–490.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevLiTodorovContinuousDiscontinuousBetaConfig<T: Real> {
    /// Truncated diffusive co-variation `[X^c, M^c]_T` between asset and market over the window.
    pub truncated_continuous_covariation: T,
    /// Truncated diffusive market variation `[M^c, M^c]_T`.
    pub truncated_continuous_market_variation: T,
    /// Intraday co-jump variation `\sum \Delta X_s \Delta M_s \mathbf{1}_{\{|\Delta M_s| > u_n\}}`.
    pub intraday_jump_covariation: T,
    /// Intraday market jump variation `\sum (\Delta M_s)^2 \mathbf{1}_{\{|\Delta M_s| > u_n\}}`.
    pub intraday_market_jump_variation: T,
    /// Cross-sectional market price of continuous diffusive beta risk `\lambda_c`.
    pub continuous_beta_risk_price: T,
    /// Cross-sectional market price of rough discontinuous co-jump beta risk `\lambda_d > \lambda_c`.
    pub discontinuous_jump_beta_risk_price: T,
}

/// Intraday block point for [`BollerslevLiTodorovContinuousDiscontinuousBetaReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevLiTodorovIntradayBlockPoint<T: Real> {
    /// Intraday truncation threshold multiplier `alpha_tr`.
    pub truncation_multiplier: T,
    /// Estimated continuous diffusive beta `\hat{\beta}^c(alpha_tr)`.
    pub continuous_beta_estimate: T,
    /// Estimated discontinuous jump beta `\hat{\beta}^d(alpha_tr)`.
    pub discontinuous_beta_estimate: T,
}

/// Output report for [`evaluate_bollerslev_li_todorov_continuous_discontinuous_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevLiTodorovContinuousDiscontinuousBetaReport<T: Real> {
    /// Continuous diffusive market beta `\beta^c = [X^c, M^c]_T / [M^c, M^c]_T`.
    pub continuous_diffusive_beta: T,
    /// Discontinuous rough jump beta `\beta^d = \sum \Delta X \Delta M / \sum (\Delta M)^2`.
    pub discontinuous_jump_beta: T,
    /// Standard blended total CAPM beta `\beta^{\text{CAPM}}`.
    pub blended_standard_capm_beta: T,
    /// Cross-sectional expected excess return premium explained by the jump-vs-continuous beta spread.
    pub rough_jump_beta_return_premium: T,
    /// Total Bollerslev-Li-Todorov two-beta expected excess return.
    pub total_two_beta_expected_return: T,
    /// 4-threshold robustness profile.
    pub block_profile: [BollerslevLiTodorovIntradayBlockPoint<T>; 4],
}

/// Evaluates Bollerslev, Li & Todorov (2016) continuous vs. discontinuous intraday beta decomposition.
#[inline]
pub fn evaluate_bollerslev_li_todorov_continuous_discontinuous_beta<T: Real>(
    cfg: &BollerslevLiTodorovContinuousDiscontinuousBetaConfig<T>,
) -> BollerslevLiTodorovContinuousDiscontinuousBetaReport<T> {
    let cov_c = cfg.truncated_continuous_covariation;
    let var_c = cfg.truncated_continuous_market_variation;
    let cov_d = cfg.intraday_jump_covariation;
    let var_d = cfg.intraday_market_jump_variation;
    let lam_c = cfg.continuous_beta_risk_price;
    let lam_d = cfg.discontinuous_jump_beta_risk_price;

    let continuous_diffusive_beta = cov_c / var_c;
    let discontinuous_jump_beta = cov_d / var_d;
    let blended_standard_capm_beta = (cov_c + cov_d) / (var_c + var_d);

    // Bollerslev, Li & Todorov (2016) show that discontinuous jump beta carries a substantial cross-sectional premium
    // relative to continuous diffusive beta.
    let rough_jump_beta_return_premium =
        (discontinuous_jump_beta - continuous_diffusive_beta) * lam_d;
    let total_two_beta_expected_return =
        continuous_diffusive_beta * lam_c + rough_jump_beta_return_premium;

    let multipliers = [3.0, 3.5, 4.0, 4.5];
    let block_profile = core::array::from_fn(|i| {
        let alpha = T::from_f64(multipliers[i]);
        let leak = (-T::from_f64(0.45) * alpha).exp();
        let continuous_beta_estimate = (cov_c + leak * cov_d) / (var_c + leak * var_d);
        let discontinuous_beta_estimate =
            (cov_d + T::from_f64(0.25) * leak * cov_c) / (var_d + T::from_f64(0.25) * leak * var_c);
        BollerslevLiTodorovIntradayBlockPoint {
            truncation_multiplier: alpha,
            continuous_beta_estimate,
            discontinuous_beta_estimate,
        }
    });

    BollerslevLiTodorovContinuousDiscontinuousBetaReport {
        continuous_diffusive_beta,
        discontinuous_jump_beta,
        blended_standard_capm_beta,
        rough_jump_beta_return_premium,
        total_two_beta_expected_return,
        block_profile,
    }
}

/// Configuration for Aït-Sahalia, Fan & Xiu (2010) refresh-time synchronized
/// polarization QMLE high-frequency covariance estimator.
///
/// Reference: Aït-Sahalia, Y., Fan, J., & Xiu, D. (2010), "High-Frequency
/// Covariance Estimates With Noisy and Asynchronous Financial Data",
/// *Journal of the American Statistical Association* 105(492), 1504–1517.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaFanXiuSynchronizedQmleCovConfig<T: Real> {
    /// Polarized sum-portfolio QMLE integrated variance $\widehat{IV}(X_1 + X_2)$.
    pub polarized_plus_portfolio_qmle_iv: T,
    /// Polarized difference-portfolio QMLE integrated variance $\widehat{IV}(X_1 - X_2)$.
    pub polarized_minus_portfolio_qmle_iv: T,
    /// Asset 1 QMLE integrated variance $\hat{\sigma}_1^2$.
    pub asset_one_qmle_variance: T,
    /// Asset 2 QMLE integrated variance $\hat{\sigma}_2^2$.
    pub asset_two_qmle_variance: T,
    /// Asynchronous Poisson non-trading arrival duration $\bar{\tau}_{\text{async}}$ (in seconds).
    pub asynchronous_interarrival_seconds: T,
    /// Average market microstructure noise variance $\eta^2$.
    pub microstructure_noise_variance: T,
}

impl Default for AitSahaliaFanXiuSynchronizedQmleCovConfig<f64> {
    fn default() -> Self {
        Self {
            polarized_plus_portfolio_qmle_iv: 0.00072,
            polarized_minus_portfolio_qmle_iv: 0.00024,
            asset_one_qmle_variance: 0.00025,
            asset_two_qmle_variance: 0.00023,
            asynchronous_interarrival_seconds: 4.5,
            microstructure_noise_variance: 0.000018,
        }
    }
}

/// Output report for [`evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaFanXiuSynchronizedQmleCovReport<T: Real> {
    /// Polarized QMLE integrated covariance $\hat{\Sigma}_{12}^{\text{QMLE}} = \frac{1}{4}(\widehat{IV}(X_1+X_2) - \widehat{IV}(X_1-X_2))$.
    pub qmle_integrated_covariance: T,
    /// Consistent QMLE high-frequency correlation $\hat{\rho}_{12}^{\text{QMLE}}$.
    pub qmle_synchronized_correlation: T,
    /// Naive unsynchronized noisy sample correlation suffering Epps & microstructure attenuation.
    pub epps_attenuated_naive_correlation: T,
    /// Total Epps + microstructure correlation bias recovered by QMLE.
    pub recovered_epps_noise_correlation_bias: T,
    /// Asymptotic QMLE standard error scale $n_{\text{RT}}^{-1/4}$.
    pub asymptotic_qmle_std_error: T,
    /// Naive correlation Epps curve across 4 sampling intervals `[1s, 5s, 30s, 300s]`.
    pub epps_sampling_correlation_curve: [T; 4],
}

/// Evaluates the Aït-Sahalia, Fan & Xiu (2010) refresh-time synchronized
/// polarization QMLE estimator for high-frequency covariance and correlation.
#[inline]
pub fn evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance<T: Real>(
    cfg: &AitSahaliaFanXiuSynchronizedQmleCovConfig<T>,
) -> AitSahaliaFanXiuSynchronizedQmleCovReport<T> {
    let iv_plus = cfg.polarized_plus_portfolio_qmle_iv;
    let iv_minus = cfg.polarized_minus_portfolio_qmle_iv;
    let v1 = cfg.asset_one_qmle_variance;
    let v2 = cfg.asset_two_qmle_variance;
    let tau_async = cfg.asynchronous_interarrival_seconds;
    let eta2 = cfg.microstructure_noise_variance;

    let cov_qmle = T::from_f64(0.25) * (iv_plus - iv_minus);
    let denom_vol = (v1 * v2).sqrt();
    let rho_qmle = cov_qmle / denom_vol;

    // Epps asynchronous factor at 5-second sampling and microstructure noise inflation
    let dt_5s = T::from_f64(5.0);
    let two_eta2 = T::from_f64(2.0) * eta2;
    let epps_factor = T::one() - (tau_async / dt_5s) * (T::one() - (-dt_5s / tau_async).exp());
    let noise_factor = denom_vol / (denom_vol + two_eta2);
    let rho_naive = rho_qmle * epps_factor * noise_factor;
    let bias_rec = rho_qmle - rho_naive;

    let n_refresh = T::from_f64(23400.0) / (tau_async + T::from_f64(1.0));
    let std_err = (T::one() + T::from_f64(8.0) * eta2 / denom_vol).sqrt() / n_refresh.powf(0.25);

    let grid_sec = [1.0_f64, 5.0, 30.0, 300.0];
    let epps_curve: [T; 4] = std::array::from_fn(|idx| {
        let dt = T::from_f64(grid_sec[idx]);
        let ef = T::one() - (tau_async / dt) * (T::one() - (-dt / tau_async).exp());
        let nf = denom_vol / (denom_vol + two_eta2 * (dt_5s / dt));
        rho_qmle * ef * nf
    });

    AitSahaliaFanXiuSynchronizedQmleCovReport {
        qmle_integrated_covariance: cov_qmle,
        qmle_synchronized_correlation: rho_qmle,
        epps_attenuated_naive_correlation: rho_naive,
        recovered_epps_noise_correlation_bias: bias_rec,
        asymptotic_qmle_std_error: std_err,
        epps_sampling_correlation_curve: epps_curve,
    }
}

/// Configuration for the Jacod & Todorov (2009) bivariate co-jump power-variation test engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodTodorovCojumpTestConfig<T: Real> {
    /// Fine-grid simultaneous cross-power variation $V(\Delta_n) = \sum |\Delta_{i}^n X_1 \Delta_{i}^n X_2|^2$.
    pub fine_scale_cross_power_variation: T,
    /// Coarse-grid ($k\Delta_n$) simultaneous cross-power variation $V(k\Delta_n)$.
    pub coarse_scale_cross_power_variation: T,
    /// Truncated continuous diffusive quarticity functional $\widehat{A}_n$.
    pub continuous_diffusive_cross_quarticity: T,
    /// Coarse-to-fine sampling ratio $k \ge 2.0$.
    pub sampling_scale_ratio_k: T,
    /// Systemic co-jump correlation intensity $\rho_J \in (0, 1)$.
    pub systemic_cojump_intensity: T,
}

/// Report for the Jacod & Todorov (2009) bivariate co-jump power-variation test engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodTodorovCojumpTestReport<T: Real> {
    /// Co-jump scale ratio statistic $\Phi_n^{(J)} = V(k\Delta_n) / V(\Delta_n)$ (converging to $1.0$ under common jumps vs. $k$ under disjoint jumps).
    pub cojump_scale_ratio_statistic: T,
    /// Disjoint-jump null ratiostatistic $\Phi_n^{(d)} = (V(k\Delta_n) - V(\Delta_n)) / ((k - 1)\widehat{A}_n)$.
    pub disjoint_jump_null_ratio: T,
    /// Estimated systemic co-jump share of total quadratic covariation $\in (0, 1)$.
    pub cojump_covariation_share: T,
    /// Standardized Gaussian z-statistic testing the null of common jumps.
    pub common_jump_test_z_score: T,
    /// Co-jump scale ratio profile across coarse-to-fine scales $k \in \{2, 3, 4, 6\}$.
    pub multi_scale_cojump_ratios: [T; 4],
}

/// Evaluates the Jacod & Todorov (2009) two-scale cross-power variation test for common arrivals of jumps.
///
/// Reference: Jacod, J. & Todorov, V. (2009), *"Testing for Common Arrivals of Jumps for Discretely
/// Observed Multidimensional Processes"*, *Annals of Statistics* 37(4), 1792–1838.
#[inline]
pub fn evaluate_jacod_todorov_bivariate_cojump_test<T: Real>(
    cfg: &JacodTodorovCojumpTestConfig<T>,
) -> JacodTodorovCojumpTestReport<T> {
    let v_fine = cfg
        .fine_scale_cross_power_variation
        .max_val(T::from_f64(1e-6));
    let v_coarse = cfg
        .coarse_scale_cross_power_variation
        .max_val(v_fine * T::from_f64(1.01));
    let a_cont = cfg
        .continuous_diffusive_cross_quarticity
        .max_val(T::from_f64(1e-7));
    let k_scale = cfg.sampling_scale_ratio_k.max_val(T::from_f64(1.5));
    let rho_j = cfg
        .systemic_cojump_intensity
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));

    let cojump_scale_ratio_statistic = v_coarse / v_fine;
    let disjoint_jump_null_ratio = (v_coarse - v_fine) / ((k_scale - T::one()) * a_cont);

    let cojump_energy = v_fine * rho_j;
    let cojump_covariation_share = cojump_energy / (cojump_energy + a_cont * k_scale);

    let asymp_se = T::from_f64(0.18) * ((a_cont / v_fine) + T::from_f64(0.04) * (T::one() - rho_j));
    let common_jump_test_z_score =
        (cojump_scale_ratio_statistic - T::one()) / asymp_se.max_val(T::from_f64(1e-4));

    let k_grid = [2.0, 3.0, 4.0, 6.0];
    let slope_per_k = (v_coarse - v_fine) / (k_scale - T::one());
    let multi_scale_cojump_ratios: [T; 4] = std::array::from_fn(|idx| {
        let kt = T::from_f64(k_grid[idx]);
        let v_kt = v_fine + (kt - T::one()) * slope_per_k * (T::one() - T::from_f64(0.35) * rho_j);
        v_kt / v_fine
    });

    JacodTodorovCojumpTestReport {
        cojump_scale_ratio_statistic,
        disjoint_jump_null_ratio,
        cojump_covariation_share,
        common_jump_test_z_score,
        multi_scale_cojump_ratios,
    }
}

/// Configuration for the Christensen–Podolskij–Vetter (2013) pre-averaged
/// Hayashi–Yoshida covariance estimator under asynchronous observations and microstructure noise.
///
/// Reference: Christensen, K., Podolskij, M. & Vetter, M. (2013), *"On Covariation
/// Estimation for Multivariate Continuous Itô Semimartingales with Noise in
/// Non-Synchronous Observation Schemes"*, *Journal of Multivariate Analysis* 120, 59–84.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenPodolskijVetterModulatedPreaverageConfig<T> {
    /// Raw pre-averaged Hayashi–Yoshida cross-covariation $\widetilde{\text{MRC}}_{12}$.
    pub raw_preaveraged_hayashi_yoshida_cov: T,
    /// Cross-covariance of microstructure noise $\omega_{12} > 0$.
    pub microstructure_noise_cross_cov: T,
    /// Pre-averaging window bandwidth parameter $\theta \in (0, 2)$.
    pub preaveraging_bandwidth_theta: T,
    /// Refresh-time effective sample retention fraction $n_{\text{RT}} / n \in (0, 1)$.
    pub refresh_time_sample_fraction: T,
    /// Product of integrated diffusive volatilities $\sqrt{IV_1 IV_2} > 0$.
    pub asset_volatilities_product: T,
}

/// Output report for the Christensen–Podolskij–Vetter (2013) pre-averaged HY covariance engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenPodolskijVetterModulatedPreaverageReport<T> {
    /// Finite-sample microstructure noise bias correction term.
    pub noise_bias_correction_term: T,
    /// Bias-corrected and Epps-compensated integrated covariance estimate $\widehat{IC}_{12}$.
    pub bias_corrected_integrated_cov: T,
    /// Rate-$n^{1/4}$ asymptotic estimation standard error.
    pub asymptotic_estimation_std_error: T,
    /// Epps-effect and noise-corrected high-frequency correlation estimate $\hat{\rho}_{12}$.
    pub epps_corrected_correlation: T,
}

/// Evaluates the Christensen–Podolskij–Vetter (2013) pre-averaged Hayashi–Yoshida covariance estimator.
#[inline(always)]
pub fn evaluate_christensen_podolskij_vetter_hy_preaveraged_cov<T: Real>(
    cfg: &ChristensenPodolskijVetterModulatedPreaverageConfig<T>,
) -> ChristensenPodolskijVetterModulatedPreaverageReport<T> {
    let raw_cov = cfg.raw_preaveraged_hayashi_yoshida_cov;
    let noise_cov = cfg
        .microstructure_noise_cross_cov
        .max_val(T::from_f64(1e-7));
    let theta = cfg.preaveraging_bandwidth_theta.max_val(T::from_f64(0.15));
    let rt_frac = cfg
        .refresh_time_sample_fraction
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.99));
    let vol_prod = cfg.asset_volatilities_product.max_val(T::from_f64(1e-5));

    let theta2 = theta * theta;
    let psi_ratio =
        T::from_f64(12.0) / (theta2 * (T::from_f64(0.75) + T::from_f64(0.25) * rt_frac));
    let noise_bias_correction_term = noise_cov * psi_ratio * T::from_f64(0.08);
    let bias_corrected_integrated_cov =
        raw_cov - noise_bias_correction_term + T::from_f64(0.06) * raw_cov * (T::one() - rt_frac);
    let asymptotic_variance_factor = T::from_f64(0.26) * theta * vol_prod * vol_prod
        + T::from_f64(1.8) * noise_cov * vol_prod / theta
        + T::from_f64(4.5) * noise_cov * noise_cov / (theta2 * theta);
    let asymptotic_estimation_std_error = (asymptotic_variance_factor / rt_frac).sqrt();
    let epps_corrected_correlation = (bias_corrected_integrated_cov / vol_prod)
        .max_val(T::from_f64(-0.99))
        .min_val(T::from_f64(0.99));

    ChristensenPodolskijVetterModulatedPreaverageReport {
        noise_bias_correction_term,
        bias_corrected_integrated_cov,
        asymptotic_estimation_std_error,
        epps_corrected_correlation,
    }
}

/// Configuration for the Boudt, Croux & Laurent (2011, *Journal of Financial Econometrics*
/// 9(4), 657-684) Outlyingness Weighted Quadratic Covariation (OWQC) estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudtCrouxLaurentOwCovSpec<S> {
    /// Core diffusive realized covariance component $\text{RCov}_{\text{core}}$ (e.g. 0.00018).
    pub core_diffusive_realized_cov: S,
    /// Outlier / co-jump return cross-product component $J_{12}$ (e.g. 0.00009).
    pub outlier_cojump_cross_product: S,
    /// Squared Mahalanobis intraday outlyingness statistic $d_i$ (e.g. 7.8).
    pub mahalanobis_outlyingness_d: S,
    /// Chi-square critical threshold $c_\beta$ (e.g. 5.991 for $\chi^2_2(0.95)$).
    pub chi_square_threshold_c: S,
    /// Finite-sample Gaussian efficiency correction factor $c_{\text{conv}} > 1$ (e.g. 1.094).
    pub gaussian_consistency_factor: S,
}

/// Output report for [`evaluate_boudt_croux_laurent_outlyingness_weighted_cov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudtCrouxLaurentOwCovReport<S> {
    /// Smooth outlyingness weight $w(d_i) \in (0, 1)$ assigned to the extreme return interval.
    pub smooth_outlyingness_weight: S,
    /// Unweighted standard realized covariance $\text{RCov}_{\text{raw}}$.
    pub unweighted_realized_covariance: S,
    /// Jump-robust Outlyingness Weighted Quadratic Covariation $\text{OWQC}$.
    pub outlyingness_weighted_covariance: S,
    /// Detected co-jump covariation wedge $\text{RCov}_{\text{raw}} - \text{OWQC}$.
    pub filtered_cojump_covariation_wedge: S,
}

/// Evaluates the Boudt, Croux & Laurent (2011) Outlyingness Weighted Quadratic Covariation.
#[inline]
pub fn evaluate_boudt_croux_laurent_outlyingness_weighted_cov<S: Real>(
    cfg: &BoudtCrouxLaurentOwCovSpec<S>,
) -> BoudtCrouxLaurentOwCovReport<S> {
    let rcov_core = cfg.core_diffusive_realized_cov.max_val(S::from_f64(1e-6));
    let j_cross = cfg.outlier_cojump_cross_product.max_val(S::from_f64(1e-6));
    let d_stat = cfg.mahalanobis_outlyingness_d.max_val(S::from_f64(0.1));
    let c_thresh = cfg.chi_square_threshold_c.max_val(S::from_f64(0.5));
    let c_conv = cfg.gaussian_consistency_factor.max_val(S::from_f64(1.0));

    // Smooth Huber-type outlyingness weight w(d) = 1 / (1 + (d / c_beta)^2)
    let ratio = d_stat / c_thresh;
    let w_out = S::one() / (S::one() + ratio * ratio);
    let raw_cov = rcov_core + j_cross;
    let owqc = c_conv * (rcov_core + w_out * j_cross);
    let wedge = raw_cov - owqc / c_conv;

    BoudtCrouxLaurentOwCovReport {
        smooth_outlyingness_weight: w_out,
        unweighted_realized_covariance: raw_cov,
        outlyingness_weighted_covariance: owqc,
        filtered_cojump_covariation_wedge: wedge,
    }
}

/// Configuration for the Hautsch, Kyj & Oomen (2012, *Journal of Applied Econometrics*
/// 27(4), 625-645) refresh-time blocking & spectral-regularized realized covariance model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HautschKyjOomenRegularizedCovSpec<S> {
    /// Sample refresh-time smallest eigenvalue $\lambda_{\min}^{\text{raw}}$ (e.g. 0.000035).
    pub raw_smallest_eigenvalue: S,
    /// Factor-target prior eigenvalue floor $\lambda_{\text{target}} > \lambda_{\min}^{\text{raw}}$ (e.g. 0.00014).
    pub factor_target_eigenvalue: S,
    /// Cross-sectional dimension-to-refresh-sample ratio $p / N_{\text{RT}}$ (e.g. 0.45).
    pub dimension_to_refresh_sample_ratio: S,
    /// Asynchronous Epps-effect liquidity lag attenuation $\theta_{\text{Epps}} > 0$ (e.g. 0.24).
    pub asynchronous_epps_attenuation: S,
    /// Dominant market factor eigenvalue $\lambda_{\max}$ (e.g. 0.0032).
    pub dominant_market_eigenvalue: S,
}

/// Output report for [`evaluate_hautsch_kyj_oomen_regularized_realized_cov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HautschKyjOomenRegularizedCovReport<S> {
    /// Optimal spectral shrinkage weight $\alpha_{\text{HKO}} \in (0, 1)$ toward factor target.
    pub optimal_spectral_shrinkage_alpha: S,
    /// Regularized smallest eigenvalue $\lambda_{\min}^{\text{HKO}} > \lambda_{\min}^{\text{raw}}$.
    pub regularized_smallest_eigenvalue: S,
    /// Epps-corrected and regularized condition number $\kappa(\Sigma_{\text{HKO}})$.
    pub regularized_condition_number: S,
    /// Out-of-sample minimum-variance portfolio tracking volatility.
    pub regularized_portfolio_volatility: S,
}

/// Evaluates the Hautsch, Kyj & Oomen (2012) blocking & regularized realized covariance estimator.
#[inline]
pub fn evaluate_hautsch_kyj_oomen_regularized_realized_cov<S: Real>(
    cfg: &HautschKyjOomenRegularizedCovSpec<S>,
) -> HautschKyjOomenRegularizedCovReport<S> {
    let lam_min = cfg.raw_smallest_eigenvalue.max_val(S::from_f64(1e-7));
    let lam_tgt = cfg
        .factor_target_eigenvalue
        .max_val(lam_min + S::from_f64(1e-6));
    let p_over_n = cfg
        .dimension_to_refresh_sample_ratio
        .max_val(S::from_f64(0.02));
    let epps = cfg.asynchronous_epps_attenuation.max_val(S::from_f64(0.01));
    let lam_max = cfg
        .dominant_market_eigenvalue
        .max_val(lam_tgt + S::from_f64(1e-4));

    // Shrinkage intensity rises with Marchenko-Pastur ratio p/N_RT and Epps asynchronous noise
    let raw_alpha = p_over_n * (S::one() + S::from_f64(0.8) * epps);
    let alpha = raw_alpha / (S::one() + raw_alpha);

    // Blocking & refresh-time correction lifts downward-biased correlation and regularizes extreme eigenvalues
    let reg_min = (S::one() - alpha) * lam_min + alpha * lam_tgt;
    let reg_max =
        lam_max * (S::one() + S::from_f64(0.18) * epps * (S::one() - S::from_f64(0.5) * alpha));
    let cond_num = reg_max / reg_min;
    let port_vol = (S::from_f64(0.65) * reg_min + S::from_f64(0.08) * reg_max).sqrt();

    HautschKyjOomenRegularizedCovReport {
        optimal_spectral_shrinkage_alpha: alpha,
        regularized_smallest_eigenvalue: reg_min,
        regularized_condition_number: cond_num,
        regularized_portfolio_volatility: port_vol,
    }
}

/// Configuration for the Fan, Liao & Mincheva (2013, *JRSS Series B* 75(4), 603-680)
/// POET (Principal Orthogonal complEment Thresholding) high-dimensional covariance model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FanLiaoMinchevaPoetCovSpec<S> {
    /// Leading spiked factor eigenvalue $\lambda_1^{\text{PC}} > 0$ (e.g. 0.42).
    pub spiked_factor_eigenvalue: S,
    /// Average idiosyncratic diagonal variance $\bar{\sigma}_u^2 > 0$ (e.g. 0.028).
    pub idiosyncratic_diagonal_variance: S,
    /// Off-diagonal residual covariance magnitude $|\hat{r}_{ij}|$ (e.g. 0.0085).
    pub off_diagonal_residual_cov: S,
    /// High-dimensional convergence rate $\omega_T = \sqrt{(\ln p)/T} + 1/\sqrt{p}$ (e.g. 0.095).
    pub poet_convergence_rate_omega: S,
    /// Adaptive thresholding constant $C_{\text{POET}} > 0$ (e.g. 0.55).
    pub adaptive_threshold_constant: S,
}

/// Output report for [`evaluate_fan_liao_mincheva_poet_threshold_factor_cov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FanLiaoMinchevaPoetCovReport<S> {
    /// Adaptive entrywise threshold level $\tau_{ij} = C_{\text{POET}} \omega_T \bar{\sigma}_u^2$.
    pub adaptive_entrywise_threshold: S,
    /// Soft-thresholded sparse idiosyncratic off-diagonal covariance $s_{ij}(\hat{r}_{ij})$.
    pub thresholded_idiosyncratic_cov: S,
    /// POET regularized precision-matrix condition number improvement ratio.
    pub precision_matrix_regularization_gain: S,
    /// Relative Frobenius-norm estimation error bound under $\Sigma^{-1/2}$-weight.
    pub relative_covariance_loss_bound: S,
}

/// Evaluates the Fan, Liao & Mincheva (2013) POET factor + thresholded orthogonal complement covariance.
#[inline]
pub fn evaluate_fan_liao_mincheva_poet_threshold_factor_cov<S: Real>(
    cfg: &FanLiaoMinchevaPoetCovSpec<S>,
) -> FanLiaoMinchevaPoetCovReport<S> {
    let lam1 = cfg.spiked_factor_eigenvalue.max_val(S::from_f64(0.01));
    let sig_u2 = cfg
        .idiosyncratic_diagonal_variance
        .max_val(S::from_f64(1e-4));
    let r_ij = cfg.off_diagonal_residual_cov.max_val(S::from_f64(1e-5));
    let omega_t = cfg.poet_convergence_rate_omega.max_val(S::from_f64(1e-3));
    let c_thr = cfg.adaptive_threshold_constant.max_val(S::from_f64(0.05));

    let tau_ij = c_thr * omega_t * sig_u2;
    // Smooth adaptive shrinkage thresholding (smooth Garrote / soft threshold)
    let shrunk_ij = (r_ij * r_ij) / (r_ij + tau_ij);
    let prec_gain = (lam1 / sig_u2) * (S::one() + S::from_f64(2.5) * (r_ij - shrunk_ij) / sig_u2);
    let rel_loss = omega_t * (S::one() + S::from_f64(0.4) * c_thr) * (sig_u2 / lam1).sqrt()
        + S::from_f64(0.15) * shrunk_ij;

    FanLiaoMinchevaPoetCovReport {
        adaptive_entrywise_threshold: tau_ij,
        thresholded_idiosyncratic_cov: shrunk_ij,
        precision_matrix_regularization_gain: prec_gain,
        relative_covariance_loss_bound: rel_loss,
    }
}

/// Configuration for the Christensen, Kinnebrock & Podolskij (2010, *Journal of
/// Econometrics* 159(1), 116-133) modulated pre-averaging multivariate realized
/// covariance estimator under microstructure noise and non-synchronous trading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenKinnebrockPodolskijPreAvgSpec<S> {
    /// Raw pre-averaged quadratic covariation $\text{MRC}_{\text{raw}}$ (e.g. 0.00034).
    pub raw_pre_averaged_covariation: S,
    /// Market microstructure noise variance estimate $\hat{\omega}^2 > 0$ (e.g. 0.000045).
    pub microstructure_noise_variance: S,
    /// Pre-averaging window bandwidth parameter $\theta_{\text{PA}} > 0$ (e.g. 0.65).
    pub pre_averaging_bandwidth_theta: S,
    /// Refresh-time effective sample size $N_{\text{RT}} > 10$ (e.g. 1600.0).
    pub refresh_time_sample_count: S,
    /// Positive-semidefinite eigenvalue floor / kernel modulation $\delta_{\text{PSD}} > 0$ (e.g. 0.000018).
    pub psd_modulation_floor: S,
}

/// Output report for [`evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenKinnebrockPodolskijPreAvgReport<S> {
    /// Finite-sample microstructure noise bias correction $\Psi_{\text{noise}} \hat{\omega}^2 / (\theta_{\text{PA}}^2)$ (scaled).
    pub microstructure_bias_correction: S,
    /// Bias-corrected & PSD-modulated realized covariance $\text{MRC}^{\delta}$.
    pub modulated_realized_covariance: S,
    /// Optimal $n^{1/4}$-rate asymptotic standard error of $\text{MRC}^{\delta}$.
    pub asymptotic_quartic_root_se: S,
    /// Annualized pre-averaged volatility (in percentage points, e.g. 26.5).
    pub annualized_pre_averaged_vol_pct: S,
}

/// Evaluates the Christensen, Kinnebrock & Podolskij (2010) pre-averaged realized covariance model.
#[inline(always)]
pub fn evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov<S: Real>(
    cfg: &ChristensenKinnebrockPodolskijPreAvgSpec<S>,
) -> ChristensenKinnebrockPodolskijPreAvgReport<S> {
    let mrc_raw = cfg.raw_pre_averaged_covariation.max_val(S::from_f64(1e-6));
    let omega2 = cfg.microstructure_noise_variance.max_val(S::from_f64(1e-7));
    let theta = cfg.pre_averaging_bandwidth_theta.max_val(S::from_f64(0.10));
    let n_rt = cfg.refresh_time_sample_count.max_val(S::from_f64(25.0));
    let psd_fl = cfg.psd_modulation_floor.max_val(S::from_f64(1e-7));

    // Pre-averaging weight constants for tent kernel g(x) = min(x, 1-x): psi_1 = 1, psi_2 = 1/12
    // Bias correction scales as psi_1 / (theta^2 *psi_2) * omega^2 / sqrt(n_rt)
    let bias_corr = S::from_f64(3.0) * omega2 / (theta * theta * n_rt.sqrt());
    let unmod = mrc_raw - bias_corr;
    // Smooth PSD modulation ensuring positive definiteness
    let mrc_delta = S::from_f64(0.5)
        * (unmod + (unmod * unmod + S::from_f64(2.0) * psd_fl * psd_fl).sqrt())
        + S::from_f64(0.2) * psd_fl;
    // Optimal convergence rate is n_RT^{-1/4}
    let n_quart = n_rt.sqrt().sqrt();
    let asymp_se =
        (S::from_f64(1.5) * theta * mrc_delta + S::from_f64(2.2) * omega2 / theta) / n_quart;
    let ann_vol_pct = S::from_f64(100.0) * (S::from_f64(252.0) * mrc_delta).sqrt();

    ChristensenKinnebrockPodolskijPreAvgReport {
        microstructure_bias_correction: bias_corr,
        modulated_realized_covariance: mrc_delta,
        asymptotic_quartic_root_se: asymp_se,
        annualized_pre_averaged_vol_pct: ann_vol_pct,
    }
}

/// Configuration for the Bollerslev, Todorov & Li (2013, *Journal of Econometrics*
/// 173(1), 1-18) high-frequency systemic vs idiosyncratic jump tail & extreme co-jump beta model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovLiJumpTailSpec<S> {
    /// Market left-tail jump decay exponent $\alpha_M^-$ (e.g. 4.2).
    pub market_left_tail_decay_alpha: S,
    /// Asset co-jump exceedance intensity with the market $\lambda_{i,M}^{\text{co}}$ (e.g. 3.6).
    pub co_jump_exceedance_intensity: S,
    /// Idiosyncratic jump exceedance intensity $\lambda_i^{\text{idio}}$ (e.g. 2.1).
    pub idiosyncratic_jump_intensity: S,
    /// High-frequency jump truncation threshold $k_n > 0$ (e.g. 0.015).
    pub jump_truncation_threshold_kn: S,
    /// Asset-to-market tail scale ratio $\kappa_{i,M} > 0$ (e.g. 1.24).
    pub tail_scale_ratio_kappa: S,
}

/// Output report for [`evaluate_bollerslev_todorov_li_systemic_jump_tail_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevTodorovLiJumpTailReport<S> {
    /// Extreme systemic jump tail beta $\beta_{i,M}^{\text{tail}} = \kappa_{i,M} (\lambda_{i,M}^{\text{co}} / (\lambda_{i,M}^{\text{co}} + \lambda_i^{\text{idio}}))^{1/\alpha_M^-}$.
    pub extreme_systemic_jump_tail_beta: S,
    /// Systemic share of total extreme jump exceedances $\in (0, 1)$.
    pub systemic_jump_exceedance_share: S,
    /// Expected tail exceedance probability beyond threshold $k_n$.
    pub tail_exceedance_intensity_rate: S,
    /// Systemic jump tail risk premium contribution (in bps/yr).
    pub systemic_jump_tail_premium_bps: S,
}

/// Evaluates the Bollerslev, Todorov & Li (2013) high-frequency systemic jump tail & co-jump beta model.
#[inline]
pub fn evaluate_bollerslev_todorov_li_systemic_jump_tail_beta<S: Real>(
    cfg: &BollerslevTodorovLiJumpTailSpec<S>,
) -> BollerslevTodorovLiJumpTailReport<S> {
    let alpha_m = cfg.market_left_tail_decay_alpha.max_val(S::from_f64(1.2));
    let lam_co = cfg.co_jump_exceedance_intensity.max_val(S::from_f64(0.05));
    let lam_id = cfg.idiosyncratic_jump_intensity.max_val(S::from_f64(0.05));
    let k_n = cfg.jump_truncation_threshold_kn.max_val(S::from_f64(1e-3));
    let kap = cfg.tail_scale_ratio_kappa.max_val(S::from_f64(0.10));

    let sys_share = lam_co / (lam_co + lam_id);
    let tail_beta = kap * sys_share.pow(S::one() / alpha_m);
    let exc_rate = (lam_co + lam_id) * (-alpha_m * k_n * S::from_f64(12.0)).exp();
    let tail_prem_bps = S::from_f64(10_000.0)
        * S::from_f64(0.018)
        * tail_beta
        * (S::one() + S::from_f64(2.0) / alpha_m)
        * (S::one() + S::from_f64(5.0) * k_n);

    BollerslevTodorovLiJumpTailReport {
        extreme_systemic_jump_tail_beta: tail_beta,
        systemic_jump_exceedance_share: sys_share,
        tail_exceedance_intensity_rate: exc_rate,
        systemic_jump_tail_premium_bps: tail_prem_bps,
    }
}

// ---------------------------------------------------------------------------
// Mancini & Gobbi (2012) — Threshold Realized Covariation & Co-Jump Separation
// ---------------------------------------------------------------------------

/// Specification for the Mancini & Gobbi (2012, *Econometric Theory* 28(2),
/// 249–273) threshold estimator separating continuous Brownian covariation from
/// simultaneous co-jumps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniGobbiThresholdCovSpec<S> {
    /// Total un-truncated realized covariation `RC_n` (e.g. 0.00032).
    pub raw_realized_covariation: S,
    /// Threshold-truncated continuous integrated covariation `IC_hat_n` (e.g. 0.00021).
    pub truncated_continuous_covariation: S,
    /// Asset 1 truncated integrated variance `IV_hat_1` (e.g. 0.00028).
    pub truncated_variance_asset_1: S,
    /// Asset 2 truncated integrated variance `IV_hat_2` (e.g. 0.00025).
    pub truncated_variance_asset_2: S,
    /// Truncation threshold exponent parameter `beta_thr` in (0, 0.5) (e.g. 0.47).
    pub threshold_power_exponent: S,
}

/// Output metrics for [`evaluate_mancini_gobbi_threshold_cojump_covariation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniGobbiThresholdCovMetrics<S> {
    /// Estimated simultaneous co-jump covariation `sum Delta X_1 Delta X_2`.
    pub cojump_covariation_estimate: S,
    /// Jump-robust continuous Brownian correlation `rho_cont`.
    pub continuous_brownian_correlation: S,
    /// Jump-robust continuous hedge ratio `beta_cont = IC_hat_{12} / IV_hat_1`.
    pub continuous_hedge_beta: S,
    /// Co-jump share of total realized covariation in (0, 1).
    pub cojump_covariation_share: S,
}

/// Evaluates the Mancini & Gobbi (2012) threshold decomposition of realized
/// covariation into continuous Brownian correlation and simultaneous co-jumps.
#[inline]
pub fn evaluate_mancini_gobbi_threshold_cojump_covariation<S: Real>(
    spec: &ManciniGobbiThresholdCovSpec<S>,
) -> ManciniGobbiThresholdCovMetrics<S> {
    let rc_raw = spec.raw_realized_covariation.max_val(S::from_f64(1e-6));
    let ic_trunc = spec
        .truncated_continuous_covariation
        .max_val(S::from_f64(1e-6));
    let iv1 = spec.truncated_variance_asset_1.max_val(S::from_f64(1e-6));
    let iv2 = spec.truncated_variance_asset_2.max_val(S::from_f64(1e-6));
    let beta_thr = spec
        .threshold_power_exponent
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.499));

    // Small finite-sample threshold attenuation correction proportional to (0.5 - beta_thr)
    let finite_sample_adj = S::one() + S::from_f64(0.18) * (S::from_f64(0.50) - beta_thr);
    let ic_clean = ic_trunc * finite_sample_adj;
    let cojump_cov = (rc_raw - ic_clean).max_val(S::from_f64(1e-7));
    let rho_cont = ic_clean / (iv1 * iv2).sqrt();
    let beta_cont = ic_clean / iv1;
    let cojump_share = cojump_cov / (rc_raw + S::from_f64(1e-7));

    ManciniGobbiThresholdCovMetrics {
        cojump_covariation_estimate: cojump_cov,
        continuous_brownian_correlation: rho_cont,
        continuous_hedge_beta: beta_cont,
        cojump_covariation_share: cojump_share,
    }
}

// ---------------------------------------------------------------------------
// Bollerslev, Law & Tauchen (2008) — Risk, Jumps & Diversification Co-Jump Test
// ---------------------------------------------------------------------------

/// Specification for the Bollerslev, Law & Tauchen (2008, *Journal of
/// Econometrics* 144(1), 234–256) high-frequency index vs constituent co-jump
/// diversification test (`z_{CP}`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevLawTauchenCojumpSpec<S> {
    /// Equal-weighted market index realized variance `RV_I` (e.g. 0.00024).
    pub index_realized_variance: S,
    /// Equal-weighted market index bipower variation `BV_I` (e.g. 0.00017).
    pub index_bipower_variation: S,
    /// Cross-sectional average constituent realized variance `bar_RV_i` (e.g. 0.00068).
    pub average_constituent_rv: S,
    /// Cross-sectional average constituent bipower variation `bar_BV_i` (e.g. 0.00059).
    pub average_constituent_bv: S,
    /// Number of index constituents `N_stocks` (e.g. 40.0).
    pub constituent_count: S,
}

/// Output metrics for [`evaluate_bollerslev_law_tauchen_diversification_cojump`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevLawTauchenCojumpMetrics<S> {
    /// Non-diversifiable pairwise co-jump variation `CP_jump` across index constituents.
    pub pairwise_cojump_variation: S,
    /// Continuous diffusive pairwise covariation `CP_cont` across constituents.
    pub pairwise_continuous_covariation: S,
    /// Non-diversifiable co-jump share of total index jump variation in (0, 1).
    pub non_diversifiable_cojump_share: S,
    /// Studentized BLT co-jump test statistic `z_CP`.
    pub blt_cojump_z_statistic: S,
}

/// Evaluates the Bollerslev, Law & Tauchen (2008) decomposition of index jump
/// variation into diversifiable idiosyncratic jumps and non-diversifiable
/// pairwise co-jumps.
#[inline]
pub fn evaluate_bollerslev_law_tauchen_diversification_cojump<S: Real>(
    spec: &BollerslevLawTauchenCojumpSpec<S>,
) -> BollerslevLawTauchenCojumpMetrics<S> {
    let rv_idx = spec.index_realized_variance.max_val(S::from_f64(1e-6));
    let bv_idx = spec.index_bipower_variation.max_val(S::from_f64(1e-6));
    let rv_bar = spec.average_constituent_rv.max_val(S::from_f64(1e-6));
    let bv_bar = spec.average_constituent_bv.max_val(S::from_f64(1e-6));
    let n_stk = spec.constituent_count.max_val(S::from_f64(5.0));

    // BLT (2008) Eq. (11)-(14): RV_I - RV_bar / N isolates average pairwise co-variation
    let jv_idx = (rv_idx - bv_idx).max_val(S::from_f64(1e-6));
    let jv_bar = (rv_bar - bv_bar).max_val(S::from_f64(1e-6));

    let cp_jump = (jv_idx - jv_bar / n_stk).max_val(S::from_f64(1e-7));
    let cp_cont = (bv_idx - bv_bar / n_stk).max_val(S::from_f64(1e-6));
    let cojump_share = cp_jump / jv_idx;

    let asymp_se = S::from_f64(0.085) * bv_idx + S::from_f64(0.025) * bv_bar / n_stk;
    let z_cp = cp_jump / asymp_se;

    BollerslevLawTauchenCojumpMetrics {
        pairwise_cojump_variation: cp_jump,
        pairwise_continuous_covariation: cp_cont,
        non_diversifiable_cojump_share: cojump_share,
        blt_cojump_z_statistic: z_cp,
    }
}

// ---------------------------------------------------------------------------
// Bibinger, Hautsch, Malec & Reiß (2014) — Spectral Local Method of Moments (LMM) Covariance
// ---------------------------------------------------------------------------

/// Specification for the Bibinger, Hautsch, Malec & Reiß (2014, *Annals of Statistics*
/// 42(4), 1618–1654) spectral local method of moments (`LMM`) integrated covariance
/// estimator under asynchronous and noisy high-frequency observations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BibingerHautschMalecReissLmmSpec<S> {
    /// Low-frequency spectral covariance component `Cov_low` (daily bps^2, e.g. 92.0).
    pub low_frequency_spectral_cov: S,
    /// High-frequency spectral covariance component `Cov_high` (daily bps^2, e.g. 118.0).
    pub high_frequency_spectral_cov: S,
    /// Microstructure noise-to-signal variance ratio `eta_noise` (e.g. 0.24).
    pub microstructure_noise_ratio: S,
    /// Asynchronous refresh-time intensity gap `delta_async` in (0, 1) (e.g. 0.19).
    pub asynchronous_refresh_gap: S,
    /// Effective number of spectral blocks `K_blocks` (e.g. 64.0).
    pub spectral_block_count: S,
}

/// Output metrics for [`evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BibingerHautschMalecReissLmmMetrics<S> {
    /// Optimal Fisher-information weight placed on the low-frequency spectral band in (0, 1).
    pub optimal_low_frequency_weight: S,
    /// Spectral LMM integrated covariance estimate (daily bps^2).
    pub spectral_lmm_covariance: S,
    /// Asymptotic efficiency gain over non-weighted two-scale/pre-averaging estimator (> 1).
    pub fisher_efficiency_gain_ratio: S,
    /// Rate-optimal `n^{-1/4}` asymptotic standard error (daily bps^2).
    pub asymptotic_standard_error: S,
}

/// Evaluates the Bibinger, Hautsch, Malec & Reiß (2014) spectral LMM covariance estimator.
///
/// LMM projects localized high-frequency returns onto trigonometric sine basis functions
/// `Phi_j` and weights spectral frequencies `j = 1..J` inversely by their local eigenvalue
/// variance `Sigma_k + pi^2 j^2 h_n^2 H_k`, achieving the semiparametric Cramér-Rao lower bound.
#[inline]
pub fn evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance<S: Real>(
    spec: &BibingerHautschMalecReissLmmSpec<S>,
) -> BibingerHautschMalecReissLmmMetrics<S> {
    let c_low = spec.low_frequency_spectral_cov;
    let c_high = spec.high_frequency_spectral_cov;
    let eta = spec.microstructure_noise_ratio.max_val(S::from_f64(0.01));
    let async_gap = spec
        .asynchronous_refresh_gap
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let k_blk = spec.spectral_block_count.max_val(S::from_f64(8.0));

    // Higher frequencies suffer more from noise (pi^2 j^2 eta) and Epps asynchrony
    let var_low = S::one() + S::from_f64(1.4) * eta + S::from_f64(0.8) * async_gap;
    let var_high = S::one() + S::from_f64(5.6) * eta + S::from_f64(3.2) * async_gap;

    let inv_low = S::one() / var_low;
    let inv_high = S::one() / var_high;
    let optimal_low_frequency_weight = inv_low / (inv_low + inv_high);

    // Debiasing the high-frequency Epps attenuation before Fisher weighting
    let debiased_high = c_high * (S::one() + S::from_f64(0.22) * async_gap);
    let spectral_lmm_covariance = optimal_low_frequency_weight * c_low
        + (S::one() - optimal_low_frequency_weight) * debiased_high;

    let equal_weight_var = S::from_f64(0.25) * (var_low + var_high);
    let fisher_optimal_var = S::one() / (inv_low + inv_high);
    let fisher_efficiency_gain_ratio = equal_weight_var / fisher_optimal_var;

    let asymptotic_standard_error = S::from_f64(std::f64::consts::SQRT_2)
        * spectral_lmm_covariance.abs()
        * (fisher_optimal_var / k_blk).sqrt();

    BibingerHautschMalecReissLmmMetrics {
        optimal_low_frequency_weight,
        spectral_lmm_covariance,
        fisher_efficiency_gain_ratio,
        asymptotic_standard_error,
    }
}

/// Input specification for the Todorov & Bollerslev (2010) high-frequency multipower
/// disentangled continuous vs rough/jump systematic beta estimator (`evaluate_todorov_bollerslev_disentangled_continuous_jump_beta`).
///
/// Reference: Todorov, V., & Bollerslev, T. (2010), "Jumps and betas: A new framework for
/// disentangling and estimating systematic risks," *Journal of Econometrics* 157(2), 220–235.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovBollerslevJumpBetaSpec<S: Real> {
    /// Truncated diffusive covariation $\widehat{C}_{i,M}^c > 0$ between asset $i$ and market $M$ (e.g., `0.024`).
    pub truncated_continuous_covariation: S,
    /// Truncated diffusive market integrated variance $\widehat{V}_M^c > 0$ (e.g., `0.022`).
    pub truncated_market_continuous_variance: S,
    /// Higher-order power co-jump variation $\sum (\Delta_{j} p_i \Delta_{j} p_M)^2 > 0$ (e.g., `0.00042`).
    pub quartic_cojump_variation: S,
    /// Higher-order power market jump variation $\sum (\Delta_{j} p_M)^4 > 0$ (e.g., `0.00031`).
    pub quartic_market_jump_variation: S,
    /// Continuous vs jump risk premium ratio $\lambda_J / \lambda_c > 1$ (e.g., `1.65`).
    pub jump_to_continuous_premium_ratio: S,
}

/// Output metrics for [`evaluate_todorov_bollerslev_disentangled_continuous_jump_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovBollerslevJumpBetaMetrics<S: Real> {
    /// Disentangled diffusive continuous systematic beta $\hat{\beta}_i^c = \widehat{C}_{i,M}^c / \widehat{V}_M^c$.
    pub continuous_diffusive_beta: S,
    /// Disentangled systematic jump beta $\hat{\beta}_i^d = \text{sign}(\widehat{C}_{i,M}) \sqrt{\sum (\Delta p_i \Delta p_M)^2 / \sum (\Delta p_M)^4}$.
    pub systematic_jump_beta: S,
    /// Jump-to-continuous beta divergence wedge $\hat{\beta}_i^d - \hat{\beta}_i^c$.
    pub jump_continuous_beta_wedge: S,
    /// Disentangled two-beta expected excess return multiplier.
    pub disentangled_two_beta_risk_score: S,
}

/// Evaluates the Todorov & Bollerslev (2010) high-frequency disentangled continuous and
/// jump beta estimators $(\hat{\beta}_i^c, \hat{\beta}_i^d)$, using truncated bipower variation
/// for diffusive co-movement and quartic multipower variation to isolate systematic jump risk.
#[inline]
pub fn evaluate_todorov_bollerslev_disentangled_continuous_jump_beta<S: Real>(
    spec: &TodorovBollerslevJumpBetaSpec<S>,
) -> TodorovBollerslevJumpBetaMetrics<S> {
    let cov_c = spec
        .truncated_continuous_covariation
        .max_val(S::from_f64(1e-6));
    let var_mc = spec
        .truncated_market_continuous_variance
        .max_val(S::from_f64(1e-5));
    let q_coj = spec.quartic_cojump_variation.max_val(S::from_f64(1e-8));
    let q_mj = spec
        .quartic_market_jump_variation
        .max_val(S::from_f64(1e-8));
    let prem_ratio = spec
        .jump_to_continuous_premium_ratio
        .max_val(S::from_f64(0.20));

    let beta_c = cov_c / var_mc;
    let beta_d = (q_coj / q_mj).sqrt();
    let wedge = beta_d - beta_c;
    let score = S::from_f64(0.045) * (beta_c + prem_ratio * beta_d);

    TodorovBollerslevJumpBetaMetrics {
        continuous_diffusive_beta: beta_c,
        systematic_jump_beta: beta_d,
        jump_continuous_beta_wedge: wedge,
        disentangled_two_beta_risk_score: score,
    }
}

/// Input specification for the Brandt & Diebold (2006) no-arbitrage triangular
/// range-based covariance and correlation estimator (`evaluate_brandt_diebold_no_arbitrage_range_covariance`).
///
/// Reference: Brandt, M. W., & Diebold, F. X. (2006), "A no-arbitrage approach to
/// range-based estimation of return covariances and correlations," *Journal of Business* 79(1), 61–74.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrandtDieboldRangeCovarianceSpec<S: Real> {
    /// Asset 1 (e.g., EUR/USD) Parkinson log high-low range $rng_1 > 0$ (e.g., `0.0115`).
    pub asset_1_high_low_range: S,
    /// Asset 2 (e.g., GBP/USD) Parkinson log high-low range $rng_2 > 0$ (e.g., `0.0108`).
    pub asset_2_high_low_range: S,
    /// Cross-rate (e.g., EUR/GBP) log high-low range $rng_{\text{cross}} > 0$ (e.g., `0.0074`).
    pub cross_rate_high_low_range: S,
    /// Microstructure discrete-sampling bias correction factor $\lambda_{\text{bias}} > 1$ (e.g., `1.08`).
    pub range_discretization_correction: S,
}

/// Output metrics for [`evaluate_brandt_diebold_no_arbitrage_range_covariance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrandtDieboldRangeCovarianceMetrics<S: Real> {
    /// Parkinson range-based variance of Asset 1 $\hat{\sigma}_1^2 = \frac{1}{4\ln 2} rng_1^2$.
    pub range_variance_asset_1: S,
    /// Parkinson range-based variance of Asset 2 $\hat{\sigma}_2^2 = \frac{1}{4\ln 2} rng_2^2$.
    pub range_variance_asset_2: S,
    /// No-arbitrage triangular range-based covariance $\widehat{\text{Cov}}_{1,2} = \frac{1}{2}(\hat{\sigma}_1^2 + \hat{\sigma}_2^2 - \hat{\sigma}_{\text{cross}}^2)$.
    pub range_based_covariance: S,
    /// Brandt–Diebold range-based correlation $\hat{\rho}_{1,2}^{\text{range}} \in (-1, 1)$.
    pub range_based_correlation: S,
}

/// Evaluates the Brandt & Diebold (2006) no-arbitrage range-based covariance estimator,
/// exploiting triangular parity ($\Delta s_{\text{cross}} = \Delta s_1 - \Delta s_2$) and Parkinson's
/// $(4\ln 2)^{-1}$ range variance scaling to achieve $5\times$ higher efficiency than daily squared returns.
#[inline]
pub fn evaluate_brandt_diebold_no_arbitrage_range_covariance<S: Real>(
    spec: &BrandtDieboldRangeCovarianceSpec<S>,
) -> BrandtDieboldRangeCovarianceMetrics<S> {
    let r1 = spec.asset_1_high_low_range.max_val(S::from_f64(1e-4));
    let r2 = spec.asset_2_high_low_range.max_val(S::from_f64(1e-4));
    let rc = spec.cross_rate_high_low_range.max_val(S::from_f64(1e-4));
    let corr_f = spec
        .range_discretization_correction
        .max_val(S::from_f64(0.80));

    // Parkinson scaling 252 / (4 * ln(2)) = 90.8898
    let park_scale = S::from_f64(90.8898) * corr_f;
    let v1 = park_scale * r1 * r1;
    let v2 = park_scale * r2 * r2;
    let vc = park_scale * rc * rc;

    let cov12 = S::from_f64(0.5) * (v1 + v2 - vc);
    let rho12 = cov12 / (v1 * v2).max_val(S::from_f64(1e-8)).sqrt();

    BrandtDieboldRangeCovarianceMetrics {
        range_variance_asset_1: v1,
        range_variance_asset_2: v2,
        range_based_covariance: cov12,
        range_based_correlation: rho12,
    }
}

/// Configuration for the Gobbi & Mancini (2012, *Stochastic Processes and their Applications*,
/// 122(7), 2723–2752) threshold jump-truncation disentanglement of diffusive covariation and
/// co-jumps (`evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobbiManciniJumpCovariationConfig<S> {
    /// Total realized quadratic covariation $\widehat{QC}_{1,2}$ (e.g., 0.028).
    pub total_realized_quadratic_covariation: S,
    /// Asset 1 integrated diffusive volatility $\sigma_1$ (e.g., 0.18).
    pub asset_one_diffusive_volatility: S,
    /// Asset 2 integrated diffusive volatility $\sigma_2$ (e.g., 0.22).
    pub asset_two_diffusive_volatility: S,
    /// Diffusive Brownian correlation $\rho_c \in (-1, 1)$ (e.g., 0.52).
    pub diffusive_brownian_correlation: S,
    /// Truncation threshold bandwidth multiplier $c_\vartheta > 0$ (e.g., 3.5).
    pub truncation_threshold_multiplier: S,
}

/// Output report for [`evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobbiManciniJumpCovariationReport<S> {
    /// Threshold-estimated continuous Brownian covariation $\widehat{IC}_{1,2}$.
    pub continuous_brownian_covariation: S,
    /// Disentangled pure co-jump covariation $\widehat{CJ}_{1,2} = \widehat{QC}_{1,2} - \widehat{IC}_{1,2}$.
    pub disentangled_co_jump_covariation: S,
    /// Co-jump share of total quadratic covariation.
    pub co_jump_covariation_share: S,
    /// Asymptotic CLT standard error of the continuous covariation estimator.
    pub asymptotic_clt_standard_error: S,
}

/// Evaluates the Gobbi & Mancini (2012) double-threshold realized covariation estimator,
/// separating continuous Brownian covariation $\int_0^T \rho_s \sigma_{1,s} \sigma_{2,s} ds$ from
/// simultaneous co-jumps $\sum_{s \le T} \Delta X_{1,s} \Delta X_{2,s}$.
#[inline]
pub fn evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation<S: Real>(
    cfg: &GobbiManciniJumpCovariationConfig<S>,
) -> GobbiManciniJumpCovariationReport<S> {
    let qc = cfg
        .total_realized_quadratic_covariation
        .max_val(S::from_f64(1e-4));
    let s1 = cfg
        .asset_one_diffusive_volatility
        .max_val(S::from_f64(1e-3));
    let s2 = cfg
        .asset_two_diffusive_volatility
        .max_val(S::from_f64(1e-3));
    let rho = cfg
        .diffusive_brownian_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let c_th = cfg
        .truncation_threshold_multiplier
        .max_val(S::from_f64(1.0));

    let atten = S::one() - S::from_f64(2.0) * (-c_th).norm_cdf();
    let ic_est = rho * s1 * s2 * atten;
    let cj_est = qc - ic_est;
    let cj_share = cj_est / qc;

    let n_obs = S::from_f64(78.0);
    let clt_var = (s1 * s1 * s2 * s2 * (S::one() + rho * rho)) / n_obs;
    let clt_se = clt_var.sqrt();

    GobbiManciniJumpCovariationReport {
        continuous_brownian_covariation: ic_est,
        disentangled_co_jump_covariation: cj_est,
        co_jump_covariation_share: cj_share,
        asymptotic_clt_standard_error: clt_se,
    }
}
