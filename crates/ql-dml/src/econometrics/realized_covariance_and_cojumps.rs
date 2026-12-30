//! High-frequency realized covariance, Hayashi-Yoshida pre-averaging, POET factor covariance, jump betas, and cojump tests.

use ql_ad::Real;

fn is_nonnegative<T: Real>(x: T) -> bool {
    x.val() >= 0. && x.all_lanes_finite()
}

// Share of the first of two nonnegative components, including large sums.
fn share<T: Real>(first: T, second: T) -> T {
    if !is_nonnegative(first) || !is_nonnegative(second) {
        return T::from_f64(f64::NAN);
    }
    if first.val() + second.val() == f64::INFINITY {
        return positive_denominator_ratio(first * 0.5, first * 0.5 + second * 0.5);
    }
    positive_denominator_ratio(first, first + second)
}

fn positive_denominator_ratio<T: Real>(numerator: T, denominator: T) -> T {
    if denominator.val() > 0. && denominator.all_lanes_finite() && numerator.all_lanes_finite() {
        numerator / denominator
    } else {
        T::from_f64(f64::NAN)
    }
}

/// High-frequency PCA summary following Aït-Sahalia & Xiu (2019),
/// *Principal Component Analysis of High-Frequency Data*.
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
    /// Unavailable without the local spectrum and eigenvalue gaps.
    pub bias_corrected_continuous_eigenvalue: T,
    /// Gap between the observed total and continuous leading eigenvalues.
    pub systematic_cojump_eigenvalue: T,
    /// Continuous systematic explained variance share.
    pub continuous_factor_explained_share: T,
    /// Observed eigenvalue gap as a fraction of the total leading eigenvalue.
    pub jump_factor_variation_share: T,
}

/// Summarizes the supplied Aït-Sahalia & Xiu high-frequency PCA estimates.
/// The gap equals the leading jump eigenvalue when the leading continuous
/// and jump eigenvectors coincide. Otherwise it gives a lower bound.
#[inline]
pub fn evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation<T: Real>(
    spec: &AitSahaliaXiuHighFrequencyPcaSpec<T>,
) -> AitSahaliaXiuHighFrequencyPcaAnalytics<T> {
    let total = spec.total_realized_dominant_eigenvalue;
    let continuous = spec.truncated_continuous_eigenvalue;
    let nan = T::from_f64(f64::NAN);
    let gap = if is_nonnegative(continuous)
        && total.val() >= continuous.val()
        && total.all_lanes_finite()
    {
        total - continuous
    } else {
        nan
    };

    AitSahaliaXiuHighFrequencyPcaAnalytics {
        bias_corrected_continuous_eigenvalue: nan,
        systematic_cojump_eigenvalue: gap,
        continuous_factor_explained_share: share(continuous, spec.idiosyncratic_continuous_trace),
        jump_factor_variation_share: positive_denominator_ratio(gap, total),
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
    /// Zero-intercept excess return in the horizon and units of both quoted risk prices.
    pub total_two_beta_expected_return: T,
    /// Threshold grid. Re-estimation needs intraday returns, so the betas are NaN.
    pub block_profile: [BollerslevLiTodorovIntradayBlockPoint<T>; 4],
}

/// Bollerslev, Li & Todorov (2016), Eq. (8). Each risk price multiplies its
/// own beta. The jump spread premium compares this with equal betas.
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

    let nan = T::from_f64(f64::NAN);
    let continuous_diffusive_beta = positive_denominator_ratio(cov_c, var_c);
    let discontinuous_jump_beta = positive_denominator_ratio(cov_d, var_d);
    let blended_standard_capm_beta = if is_nonnegative(var_c) && is_nonnegative(var_d) {
        positive_denominator_ratio(cov_c + cov_d, var_c + var_d)
    } else {
        nan
    };
    let rough_jump_beta_return_premium =
        (discontinuous_jump_beta - continuous_diffusive_beta) * lam_d;
    let total_two_beta_expected_return =
        continuous_diffusive_beta * lam_c + discontinuous_jump_beta * lam_d;
    let block_profile = [3., 3.5, 4., 4.5].map(|alpha| BollerslevLiTodorovIntradayBlockPoint {
        truncation_multiplier: T::from_f64(alpha),
        continuous_beta_estimate: nan,
        discontinuous_beta_estimate: nan,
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
    /// Common variance of independent additive log-price noise, per observed tick.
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
    /// Model-implied five-second previous-tick correlation.
    pub epps_attenuated_naive_correlation: T,
    /// Synchronized correlation minus the five-second model correlation.
    pub recovered_epps_noise_correlation_bias: T,
    /// Unavailable without the refresh-time sample and local variance estimates.
    pub asymptotic_qmle_std_error: T,
    /// Naive correlation Epps curve across 4 sampling intervals `[1s, 5s, 30s, 300s]`.
    pub epps_sampling_correlation_curve: [T; 4],
}

/// Aït-Sahalia, Fan & Xiu (2010) polarization of daily variance estimates.
/// The illustrative previous-tick curve assumes a 23,400-second session,
/// constant diffusion, independent stationary Poisson clocks of equal rate,
/// and independent noise at each new price. Zero duration means synchronous
/// observations. Correlations use expected second moments.
#[inline]
pub fn evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance<T: Real>(
    cfg: &AitSahaliaFanXiuSynchronizedQmleCovConfig<T>,
) -> AitSahaliaFanXiuSynchronizedQmleCovReport<T> {
    let v1 = cfg.asset_one_qmle_variance;
    let v2 = cfg.asset_two_qmle_variance;
    let tau = cfg.asynchronous_interarrival_seconds;
    let noise = cfg.microstructure_noise_variance;
    let nan = T::from_f64(f64::NAN);
    let plus = cfg.polarized_plus_portfolio_qmle_iv;
    let minus = cfg.polarized_minus_portfolio_qmle_iv;
    let cov = if is_nonnegative(plus) && is_nonnegative(minus) {
        (plus - minus) * 0.25
    } else {
        nan
    };
    let correlation = |inflation: T| {
        let a = v1 + inflation;
        let b = v2 + inflation;
        if is_nonnegative(v1) && is_nonnegative(v2) && a.val() > 0. && b.val() > 0. {
            positive_denominator_ratio(cov, a.sqrt() * b.sqrt())
        } else {
            nan
        }
    };
    let rho = correlation(T::zero());
    let curve = [1., 5., 30., 300.].map(|dt| {
        if !is_nonnegative(tau) || !is_nonnegative(noise) {
            return nan;
        }
        // x = dt / tau. Each series has a fresh price with probability
        // 1 - exp(-x). Mean common time is dt - tau * P(fresh).
        let (fresh, overlap) = if tau.val() == 0. {
            (T::one(), T::one() - tau / dt)
        } else {
            let x = T::from_f64(dt) / tau;
            (
                -(-x).exp_m1(),
                ql_math::ou_moments::mean_reverting_weights(x).1,
            )
        };
        correlation(noise * (fresh * (2. * 23_400. / dt))) * overlap
    });

    AitSahaliaFanXiuSynchronizedQmleCovReport {
        qmle_integrated_covariance: cov,
        qmle_synchronized_correlation: rho,
        epps_attenuated_naive_correlation: curve[1],
        recovered_epps_noise_correlation_bias: rho - curve[1],
        asymptotic_qmle_std_error: nan,
        epps_sampling_correlation_curve: curve,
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
    /// Integer coarse-to-fine sampling ratio $k \ge 2.0$.
    pub sampling_scale_ratio_k: T,
    /// Systemic co-jump intensity in [0, 1]. Zero excludes systemic jumps.
    pub systemic_cojump_intensity: T,
}

/// Report for the Jacod & Todorov (2009) bivariate co-jump power-variation test engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodTodorovCojumpTestReport<T: Real> {
    /// Observed coarse/fine cross-power ratio. Its common-jump limit is one.
    pub cojump_scale_ratio_statistic: T,
    /// Unavailable without both marginal fourth-power variations.
    pub disjoint_jump_null_ratio: T,
    /// Zero when systemic jumps are excluded and continuous variation is positive. Otherwise unidentified.
    pub cojump_covariation_share: T,
    /// Unavailable without the observation mesh and local jump-variance estimates.
    pub common_jump_test_z_score: T,
    /// Observed ratio at the supplied scale among [2, 3, 4, 6]. Other entries are NaN.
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
    // Jacod–Todorov (3.9) needs two marginal fourth powers for the second
    // test, and (4.19) requires a separate estimator of the sampling error.
    let nan = T::from_f64(f64::NAN);
    let fine = cfg.fine_scale_cross_power_variation;
    let coarse = cfg.coarse_scale_cross_power_variation;
    let k = cfg.sampling_scale_ratio_k.val();
    let ratio = if coarse.val() >= 0.
        && k >= 2.
        && k.fract() == 0.
        && cfg.sampling_scale_ratio_k.all_lanes_finite()
    {
        positive_denominator_ratio(coarse, fine)
    } else {
        nan
    };
    let no_systemic = cfg.systemic_cojump_intensity.val() == 0.
        && cfg.systemic_cojump_intensity.all_lanes_finite()
        && cfg.continuous_diffusive_cross_quarticity.val() > 0.
        && cfg.continuous_diffusive_cross_quarticity.all_lanes_finite();
    JacodTodorovCojumpTestReport {
        cojump_scale_ratio_statistic: ratio,
        disjoint_jump_null_ratio: nan,
        cojump_covariation_share: if no_systemic { T::zero() } else { nan },
        common_jump_test_z_score: nan,
        multi_scale_cojump_ratios: [2., 3., 4., 6.]
            .map(|scale| if k == scale { ratio } else { nan }),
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
    /// Normalized pre-averaged Hayashi–Yoshida cross-covariation for the observation interval.
    pub raw_preaveraged_hayashi_yoshida_cov: T,
    /// Signed cross-covariance of price noise in the upstream observations.
    pub microstructure_noise_cross_cov: T,
    /// Pre-averaging window bandwidth parameter $\theta \in (0, 2)$.
    pub preaveraging_bandwidth_theta: T,
    /// Fraction retained under refresh-time synchronization. HY uses all overlapping intervals.
    pub refresh_time_sample_fraction: T,
    /// Product of integrated diffusive volatilities $\sqrt{IV_1 IV_2} > 0$.
    pub asset_volatilities_product: T,
}

/// Output report for the Christensen–Podolskij–Vetter (2013) pre-averaged HY covariance engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenPodolskijVetterModulatedPreaverageReport<T> {
    /// Leading noise bias of the pre-averaged HY estimator, zero under the model.
    pub noise_bias_correction_term: T,
    /// Pre-averaged HY integrated covariance.
    pub bias_corrected_integrated_cov: T,
    /// Unavailable without the observation grids and local covariances.
    pub asymptotic_estimation_std_error: T,
    /// Epps-effect and noise-corrected high-frequency correlation estimate $\hat{\rho}_{12}$.
    pub epps_corrected_correlation: T,
}

/// Christensen, Podolskij & Vetter (2013), Theorem 3.1 and Remark 3.2.
/// Pre-averaged HY is already asymptotically unbiased, including on a
/// common observation grid. It needs no separate MRC noise subtraction.
#[inline(always)]
pub fn evaluate_christensen_podolskij_vetter_hy_preaveraged_cov<T: Real>(
    cfg: &ChristensenPodolskijVetterModulatedPreaverageConfig<T>,
) -> ChristensenPodolskijVetterModulatedPreaverageReport<T> {
    let cov = cfg.raw_preaveraged_hayashi_yoshida_cov;
    ChristensenPodolskijVetterModulatedPreaverageReport {
        noise_bias_correction_term: T::zero(),
        bias_corrected_integrated_cov: cov,
        asymptotic_estimation_std_error: T::from_f64(f64::NAN),
        epps_corrected_correlation: positive_denominator_ratio(cov, cfg.asset_volatilities_product),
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
    /// Smooth interval weight 1 / (1 + (d/c)²), equal to one at zero distance.
    pub smooth_outlyingness_weight: S,
    /// Unweighted standard realized covariance $\text{RCov}_{\text{raw}}$.
    pub unweighted_realized_covariance: S,
    /// Jump-robust Outlyingness Weighted Quadratic Covariation $\text{OWQC}$.
    pub outlyingness_weighted_covariance: S,
    /// Detected co-jump covariation wedge $\text{RCov}_{\text{raw}} - \text{OWQC}$.
    pub filtered_cojump_covariation_wedge: S,
}

/// Boudt, Croux & Laurent (2011), Eq. (2.2), with one downweighted interval.
/// Both cross-products are signed and measured over the same observation
/// interval. The supplied consistency factor applies to the whole sum.
#[inline]
pub fn evaluate_boudt_croux_laurent_outlyingness_weighted_cov<S: Real>(
    cfg: &BoudtCrouxLaurentOwCovSpec<S>,
) -> BoudtCrouxLaurentOwCovReport<S> {
    let core = cfg.core_diffusive_realized_cov;
    let jump = cfg.outlier_cojump_cross_product;
    let d = cfg.mahalanobis_outlyingness_d;
    let c = cfg.chi_square_threshold_c;
    let factor = cfg.gaussian_consistency_factor;
    let nan = S::from_f64(f64::NAN);
    let weight = if !is_nonnegative(d) || !c.all_lanes_finite() || c.val() <= 0. {
        nan
    } else if d.val() > c.val() {
        let r = c / d;
        r * r / (S::one() + r * r)
    } else {
        let r = d / c;
        S::one() / (S::one() + r * r)
    };
    let raw = core + jump;
    let corrected = if factor.val() >= 1. && factor.all_lanes_finite() {
        factor * weight.mul_add(jump, core)
    } else {
        nan
    };
    BoudtCrouxLaurentOwCovReport {
        smooth_outlyingness_weight: weight,
        unweighted_realized_covariance: raw,
        outlyingness_weighted_covariance: corrected,
        filtered_cojump_covariation_wedge: raw - corrected,
    }
}

/// Configuration for the Hautsch, Kyj & Oomen (2012, *Journal of Applied Econometrics*
/// 27(4), 625-645) refresh-time blocking & spectral-regularized realized covariance model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HautschKyjOomenRegularizedCovSpec<S> {
    /// Sample refresh-time smallest eigenvalue $\lambda_{\min}^{\text{raw}}$ (e.g. 0.000035).
    pub raw_smallest_eigenvalue: S,
    /// Nonnegative lower bound on eigenvalues of the regularized covariance.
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
    /// Unavailable without the full spectrum and a shrinkage criterion.
    pub optimal_spectral_shrinkage_alpha: S,
    /// Larger of the observed minimum and the supplied floor.
    pub regularized_smallest_eigenvalue: S,
    /// Ratio of the regularized spectral endpoints, when nonsingular.
    pub regularized_condition_number: S,
    /// Unavailable without portfolio weights and out-of-sample covariance.
    pub regularized_portfolio_volatility: S,
}

/// Applies the stated scalar eigenvalue floor to the observed endpoints.
/// The full Hautsch, Kyj & Oomen (2012) cleaning procedure needs the panel
/// spectrum. Neither the dimension ratio nor a liquidity lag determines it.
#[inline]
pub fn evaluate_hautsch_kyj_oomen_regularized_realized_cov<S: Real>(
    cfg: &HautschKyjOomenRegularizedCovSpec<S>,
) -> HautschKyjOomenRegularizedCovReport<S> {
    let raw = cfg.raw_smallest_eigenvalue;
    let floor = cfg.factor_target_eigenvalue;
    let high = cfg.dominant_market_eigenvalue;
    let nan = S::from_f64(f64::NAN);
    let min = if raw.all_lanes_finite() && is_nonnegative(floor) {
        raw.max_val(floor)
    } else {
        nan
    };
    let condition = if high.all_lanes_finite() && high.val() >= raw.val() {
        positive_denominator_ratio(high.max_val(floor), min)
    } else {
        nan
    };
    HautschKyjOomenRegularizedCovReport {
        optimal_spectral_shrinkage_alpha: nan,
        regularized_smallest_eigenvalue: min,
        regularized_condition_number: condition,
        regularized_portfolio_volatility: nan,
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
    /// Signed off-diagonal residual covariance in the same units as the diagonal.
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
    /// Unavailable without the unthresholded and regularized matrix spectra.
    pub precision_matrix_regularization_gain: S,
    /// Unavailable without the dimension, sample size and residual sparsity.
    pub relative_covariance_loss_bound: S,
}

/// Fan, Liao & Mincheva (2013), Eqs. (2.6) and (2.11). This single-entry
/// calculation uses the supplied common residual variance for both diagonals.
/// A leading eigenvalue alone cannot determine either matrix diagnostic.
#[inline]
pub fn evaluate_fan_liao_mincheva_poet_threshold_factor_cov<S: Real>(
    cfg: &FanLiaoMinchevaPoetCovSpec<S>,
) -> FanLiaoMinchevaPoetCovReport<S> {
    let nan = S::from_f64(f64::NAN);
    let c = cfg.adaptive_threshold_constant;
    let omega = cfg.poet_convergence_rate_omega;
    let variance = cfg.idiosyncratic_diagonal_variance;
    let residual = cfg.off_diagonal_residual_cov;
    let threshold = if [c, omega, variance].into_iter().all(is_nonnegative) {
        c * omega * variance
    } else {
        nan
    };
    let shrunk = if threshold.all_lanes_finite() && residual.all_lanes_finite() {
        crate::regression::soft_threshold(residual, threshold)
    } else {
        nan
    };
    FanLiaoMinchevaPoetCovReport {
        adaptive_entrywise_threshold: threshold,
        thresholded_idiosyncratic_cov: shrunk,
        precision_matrix_regularization_gain: nan,
        relative_covariance_loss_bound: nan,
    }
}

/// Configuration for the Christensen, Kinnebrock & Podolskij (2010, *Journal of
/// Econometrics* 159(1), 116-133) modulated pre-averaging multivariate realized
/// covariance estimator under microstructure noise and non-synchronous trading.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenKinnebrockPodolskijPreAvgSpec<S> {
    /// Daily MRC diagonal after window normalization, before noise correction.
    pub raw_pre_averaged_covariation: S,
    /// Variance of additive log-price noise per observation (e.g. 0.0000045).
    pub microstructure_noise_variance: S,
    /// Pre-averaging window bandwidth parameter $\theta_{\text{PA}} > 0$ (e.g. 0.65).
    pub pre_averaging_bandwidth_theta: S,
    /// Upstream sample size n used in the triangular window of length approximately θ√n.
    pub refresh_time_sample_count: S,
    /// Externally supplied nonnegative daily variance floor (e.g. 0.000018).
    pub psd_modulation_floor: S,
}

/// Output report for [`evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenKinnebrockPodolskijPreAvgReport<S> {
    /// Daily bias from price noise with triangular weights, 12 times noise variance divided by θ².
    pub microstructure_bias_correction: S,
    /// Bias-corrected daily variance subject to the supplied floor.
    pub modulated_realized_covariance: S,
    /// Unavailable without integrated quarticity and sampling information.
    pub asymptotic_quartic_root_se: S,
    /// Annualized volatility in percentage points on a 252-session basis.
    pub annualized_pre_averaged_vol_pct: S,
}

/// Christensen, Kinnebrock & Podolskij (2010), Eqs. (11)–(12), on a
/// diagonal entry. For the triangular weight ψ₁ = 1 and ψ₂ = 1/12.
/// Window normalization already accounts for sample size. The final
/// scalar floor is a caller choice and does not ensure a PSD matrix.
#[inline(always)]
pub fn evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov<S: Real>(
    cfg: &ChristensenKinnebrockPodolskijPreAvgSpec<S>,
) -> ChristensenKinnebrockPodolskijPreAvgReport<S> {
    let raw = cfg.raw_pre_averaged_covariation;
    let noise = cfg.microstructure_noise_variance;
    let theta = cfg.pre_averaging_bandwidth_theta;
    let floor = cfg.psd_modulation_floor;
    let nan = S::from_f64(f64::NAN);
    let bias = if is_nonnegative(noise) && theta.val() > 0. && theta.all_lanes_finite() {
        (noise / theta) / theta * 12.
    } else {
        nan
    };
    let daily = if is_nonnegative(raw) && is_nonnegative(bias) && is_nonnegative(floor) {
        (raw - bias).max_val(floor)
    } else {
        nan
    };
    ChristensenKinnebrockPodolskijPreAvgReport {
        microstructure_bias_correction: bias,
        modulated_realized_covariance: daily,
        asymptotic_quartic_root_se: nan,
        annualized_pre_averaged_vol_pct: if daily.val() == 0. {
            S::zero()
        } else {
            daily.sqrt() * (100. * 252_f64.sqrt())
        },
    }
}

/// Configuration for the Bollerslev, Todorov & Li (2013, *Journal of Econometrics*
/// 172(2), 307–324) high-frequency systemic vs idiosyncratic jump tail & extreme co-jump beta model.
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
    /// Fraction of exceedances due to systemic jumps, undefined at zero total rate.
    pub systemic_jump_exceedance_share: S,
    /// Total exceedance intensity per input horizon at the common threshold.
    pub tail_exceedance_intensity_rate: S,
    /// Unavailable without a price of tail risk and an annualization horizon.
    pub systemic_jump_tail_premium_bps: S,
}

/// Scalar common-tail model with the stated power law for tail beta.
/// Both supplied intensities count disjoint classes of exceedances already
/// measured at the same threshold. They add without a second truncation.
#[inline]
pub fn evaluate_bollerslev_todorov_li_systemic_jump_tail_beta<S: Real>(
    cfg: &BollerslevTodorovLiJumpTailSpec<S>,
) -> BollerslevTodorovLiJumpTailReport<S> {
    let co = cfg.co_jump_exceedance_intensity;
    let idio = cfg.idiosyncratic_jump_intensity;
    let kappa = cfg.tail_scale_ratio_kappa;
    let alpha = cfg.market_left_tail_decay_alpha;
    let nan = S::from_f64(f64::NAN);
    let systemic = share(co, idio);
    let beta = if !is_nonnegative(systemic)
        || !is_nonnegative(kappa)
        || !alpha.all_lanes_finite()
        || alpha.val() <= 0.
    {
        nan
    } else if co.val() == 0. {
        S::zero()
    } else {
        kappa * systemic.pow(S::one() / alpha)
    };

    BollerslevTodorovLiJumpTailReport {
        extreme_systemic_jump_tail_beta: beta,
        systemic_jump_exceedance_share: systemic,
        tail_exceedance_intensity_rate: if is_nonnegative(co) && is_nonnegative(idio) {
            co + idio
        } else {
            nan
        },
        systemic_jump_tail_premium_bps: nan,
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
    /// Exponent used upstream to compute the supplied truncated moments.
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
    /// Signed co-jump share, undefined when total realized covariation is zero.
    pub cojump_covariation_share: S,
}

fn cojump_share<S: Real>(cojump: S, total: S) -> S {
    if total.val() == 0. {
        S::from_f64(f64::NAN)
    } else {
        cojump / total
    }
}

/// Evaluates the Mancini & Gobbi (2012) threshold decomposition of realized
/// covariation into continuous Brownian correlation and simultaneous co-jumps.
#[inline]
pub fn evaluate_mancini_gobbi_threshold_cojump_covariation<S: Real>(
    spec: &ManciniGobbiThresholdCovSpec<S>,
) -> ManciniGobbiThresholdCovMetrics<S> {
    let raw = spec.raw_realized_covariation;
    let ic = spec.truncated_continuous_covariation;
    let iv1 = spec.truncated_variance_asset_1;
    let iv2 = spec.truncated_variance_asset_2;
    let cojump = raw - ic;

    ManciniGobbiThresholdCovMetrics {
        cojump_covariation_estimate: cojump,
        continuous_brownian_correlation: ic / iv1.sqrt() / iv2.sqrt(),
        continuous_hedge_beta: ic / iv1,
        cojump_covariation_share: cojump_share(cojump, raw),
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
    /// Integer number of equally weighted constituents, at least two.
    pub constituent_count: S,
}

/// Output metrics for [`evaluate_bollerslev_law_tauchen_diversification_cojump`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BollerslevLawTauchenCojumpMetrics<S> {
    /// Non-diversifiable pairwise co-jump variation `CP_jump` across index constituents.
    pub pairwise_cojump_variation: S,
    /// Continuous diffusive pairwise covariation `CP_cont` across constituents.
    pub pairwise_continuous_covariation: S,
    /// Signed mean pairwise jump covariation divided by positive index RV.
    pub non_diversifiable_cojump_share: S,
    /// Unavailable without the series of intraday mean cross-products.
    pub blt_cojump_z_statistic: S,
}

/// Bollerslev, Law & Tauchen (2008), Eq. (12). Apply the equal-weight
/// identity to RV and the BV estimate of its continuous component. Both
/// pairwise results retain the input horizon and can be negative. The
/// within-day mean and sample deviation for Eq. (14) are unavailable.
#[inline]
pub fn evaluate_bollerslev_law_tauchen_diversification_cojump<S: Real>(
    spec: &BollerslevLawTauchenCojumpSpec<S>,
) -> BollerslevLawTauchenCojumpMetrics<S> {
    let n = spec.constituent_count;
    let nan = S::from_f64(f64::NAN);
    let index_bv = spec.index_bipower_variation;
    let mean_bv = spec.average_constituent_bv;
    let index_rv = spec.index_realized_variance;
    let mean_rv = spec.average_constituent_rv;
    let valid_panel = n.val() >= 2. && n.val().fract() == 0. && n.all_lanes_finite();
    let valid_bv = valid_panel && is_nonnegative(index_bv) && is_nonnegative(mean_bv);
    let pairwise = |index: S, mean: S| index + (index - mean) / (n - 1.);
    let jump = if valid_bv && is_nonnegative(index_rv) && is_nonnegative(mean_rv) {
        pairwise(index_rv - index_bv, mean_rv - mean_bv)
    } else {
        nan
    };
    BollerslevLawTauchenCojumpMetrics {
        pairwise_cojump_variation: jump,
        pairwise_continuous_covariation: if valid_bv {
            pairwise(index_bv, mean_bv)
        } else {
            nan
        },
        non_diversifiable_cojump_share: positive_denominator_ratio(jump, index_rv),
        blt_cojump_z_statistic: nan,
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
    /// Bias-corrected low-frequency spectral moment, daily bps².
    pub low_frequency_spectral_cov: S,
    /// Bias-corrected high-frequency spectral moment, daily bps².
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
    /// Unavailable without the local Fisher information matrices.
    pub optimal_low_frequency_weight: S,
    /// Equal-weight pilot covariance of the two supplied moments, daily bps².
    pub spectral_lmm_covariance: S,
    /// Unavailable without a reference estimator and local covariance structure.
    pub fisher_efficiency_gain_ratio: S,
    /// Unavailable without pilot variance estimates and the observation design.
    pub asymptotic_standard_error: S,
}

/// Bibinger, Hautsch, Malec & Reiß (2014), Eq. (6.1), with two frequencies.
/// The pilot averages signed, already corrected off-diagonal moments.
/// Efficient weighting needs the full local covariance and noise matrices.
#[inline]
pub fn evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance<S: Real>(
    spec: &BibingerHautschMalecReissLmmSpec<S>,
) -> BibingerHautschMalecReissLmmMetrics<S> {
    let nan = S::from_f64(f64::NAN);
    BibingerHautschMalecReissLmmMetrics {
        optimal_low_frequency_weight: nan,
        spectral_lmm_covariance: spec.low_frequency_spectral_cov * 0.5
            + spec.high_frequency_spectral_cov * 0.5,
        fisher_efficiency_gain_ratio: nan,
        asymptotic_standard_error: nan,
    }
}

/// Input specification for the Todorov & Bollerslev (2010) high-frequency multipower
/// disentangled continuous vs rough/jump systematic beta estimator (`evaluate_todorov_bollerslev_disentangled_continuous_jump_beta`).
///
/// Reference: Todorov, V., & Bollerslev, T. (2010), "Jumps and betas: A new framework for
/// disentangling and estimating systematic risks," *Journal of Econometrics* 157(2), 220–235.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovBollerslevJumpBetaSpec<S: Real> {
    /// Signed truncated diffusive covariation between asset and market.
    pub truncated_continuous_covariation: S,
    /// Truncated diffusive market integrated variance $\widehat{V}_M^c > 0$ (e.g., `0.022`).
    pub truncated_market_continuous_variance: S,
    /// Signed quartic sum of sign(ΔX ΔM) (ΔX ΔM)² over jumps.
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
    /// Signed square root of the ratio of jump cross-power to market fourth power.
    pub systematic_jump_beta: S,
    /// Jump-to-continuous beta divergence wedge $\hat{\beta}_i^d - \hat{\beta}_i^c$.
    pub jump_continuous_beta_wedge: S,
    /// Expected excess return in units of the continuous risk price.
    pub disentangled_two_beta_risk_score: S,
}

/// Todorov & Bollerslev (2010), Eqs. (13)–(14), with fourth powers.
/// The signed jump cross-power determines the jump beta independently
/// of the continuous covariance.
#[inline]
pub fn evaluate_todorov_bollerslev_disentangled_continuous_jump_beta<S: Real>(
    spec: &TodorovBollerslevJumpBetaSpec<S>,
) -> TodorovBollerslevJumpBetaMetrics<S> {
    let beta_c = positive_denominator_ratio(
        spec.truncated_continuous_covariation,
        spec.truncated_market_continuous_variance,
    );
    let cross = spec.quartic_cojump_variation;
    let market = spec.quartic_market_jump_variation;
    let beta_d = if market.val() <= 0. || !market.all_lanes_finite() || !cross.all_lanes_finite() {
        S::from_f64(f64::NAN)
    } else if cross.val() == 0. {
        S::zero()
    } else {
        let magnitude = cross.abs().sqrt() / market.sqrt();
        if cross.val() < 0. {
            -magnitude
        } else {
            magnitude
        }
    };

    TodorovBollerslevJumpBetaMetrics {
        continuous_diffusive_beta: beta_c,
        systematic_jump_beta: beta_d,
        jump_continuous_beta_wedge: beta_d - beta_c,
        disentangled_two_beta_risk_score: beta_c + spec.jump_to_continuous_premium_ratio * beta_d,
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
    /// Annualized variance of asset 1, $252\lambda_{\text{bias}} rng_1^2 / (4\ln 2)$.
    pub range_variance_asset_1: S,
    /// Annualized variance of asset 2, $252\lambda_{\text{bias}} rng_2^2 / (4\ln 2)$.
    pub range_variance_asset_2: S,
    /// Annualized triangular covariance $\frac{1}{2}(\hat{\sigma}_1^2 + \hat{\sigma}_2^2 - \hat{\sigma}_{\text{cross}}^2)$.
    pub range_based_covariance: S,
    /// Brandt–Diebold range-based correlation.
    pub range_based_correlation: S,
}

/// Estimates covariance from three daily log ranges using triangular parity.
/// The supplied correction multiplies each Parkinson variance before
/// annualization on a 252-session basis.
#[inline]
pub fn evaluate_brandt_diebold_no_arbitrage_range_covariance<S: Real>(
    spec: &BrandtDieboldRangeCovarianceSpec<S>,
) -> BrandtDieboldRangeCovarianceMetrics<S> {
    let r1 = spec.asset_1_high_low_range;
    let r2 = spec.asset_2_high_low_range;
    let rc = spec.cross_rate_high_low_range;
    let park_scale =
        S::from_f64(252. / (4. * std::f64::consts::LN_2)) * spec.range_discretization_correction;
    let v1 = park_scale * r1 * r1;
    let v2 = park_scale * r2 * r2;
    let vc = park_scale * rc * rc;

    let cov12 = S::from_f64(0.5) * (v1 + v2 - vc);
    let rho12 = cov12 / v1.sqrt() / v2.sqrt();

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
    /// Signed co-jump share, undefined when total covariation is zero.
    pub co_jump_covariation_share: S,
    /// Asymptotic standard error for 78 increments over the observation interval.
    pub asymptotic_clt_standard_error: S,
}

/// Decomposes total covariation using volatilities measured on the same interval.
/// This summary-input approximation attenuates the diffusive covariance by the
/// retained Gaussian probability `P(|Z| <= c)` before taking the signed residual.
#[inline]
pub fn evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation<S: Real>(
    cfg: &GobbiManciniJumpCovariationConfig<S>,
) -> GobbiManciniJumpCovariationReport<S> {
    let qc = cfg.total_realized_quadratic_covariation;
    let s1 = cfg.asset_one_diffusive_volatility;
    let s2 = cfg.asset_two_diffusive_volatility;
    let rho = cfg.diffusive_brownian_correlation;
    let atten = (cfg.truncation_threshold_multiplier * std::f64::consts::FRAC_1_SQRT_2).erf();
    let ic_est = rho * s1 * s2 * atten;
    let cj_est = qc - ic_est;
    let clt_se = s1 * s2 * ((S::one() + rho * rho) / 78.).sqrt();

    GobbiManciniJumpCovariationReport {
        continuous_brownian_covariation: ic_est,
        disentangled_co_jump_covariation: cj_est,
        co_jump_covariation_share: cojump_share(cj_est, qc),
        asymptotic_clt_standard_error: clt_se,
    }
}
