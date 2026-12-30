//! Bipower and multipower variation, realized quarticity, threshold jump detection, and jump activity tests.

use ql_ad::{Real, ScaledJetCoeff};
use ql_math::scaled_math::{log_ratio, mul_ratio};

fn observed<T: Real>(x: T, valid: bool) -> T {
    if valid && x.all_lanes_finite() {
        x
    } else {
        T::from_f64(f64::NAN)
    }
}

fn positive<T: Real>(x: T) -> T {
    observed(x, x.val() > 0.)
}

fn nonnegative<T: Real>(x: T) -> T {
    observed(x, x.val() >= 0.)
}

fn positive_part<T: Real>(x: T) -> T {
    if x.val() < 0. { T::zero() } else { x }
}

fn relative_jump<T: Real>(rv: T, bv: T) -> T {
    if rv.val() > 0. {
        (rv - bv) / rv
    } else {
        T::from_f64(f64::NAN)
    }
}

const BIPOWER_DIFFERENCE_VARIANCE: f64 =
    std::f64::consts::FRAC_PI_2 * std::f64::consts::FRAC_PI_2 + std::f64::consts::PI - 5.;

// Huang & Tauchen (2005), eqs. (7) and (9). Avoid forming BV² or IQ/BV².
fn jump_z<T: Real>(difference: T, continuous: T, iq: T, n: T, variance: f64) -> T {
    if !(continuous.val() > 0.
        && n.val() >= 3.
        && n.all_lanes_finite()
        && iq.all_lanes_finite()
        && iq.val() >= 0.)
    {
        return T::from_f64(f64::NAN);
    }
    let numerator = if iq.val().sqrt() > continuous.val() {
        mul_ratio(difference, continuous, iq.sqrt())
    } else {
        difference
    };
    numerator * (n.sqrt() / variance.sqrt())
}

// Barndorff-Nielsen & Shephard (2002), Theorem 1, equation (19), unit horizon.
fn bns_standard_error<T: Real>(quarticity: T, intervals: T) -> T {
    if quarticity.val() == 0. {
        T::zero()
    } else {
        quarticity.sqrt() * (T::from_f64(2.) / intervals).sqrt()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardRealizedQuarticitySpec<T: Real = f64> {
    pub realized_variance_rv: T,
    pub realized_quarticity_rq: T,
    pub intraday_sampling_frequency_m: T,
    /// Realized lag-one product sum over the observation horizon.
    pub first_order_autocovariance_gamma1: T,
    /// Nonnegative standard normal critical value for the two-sided interval.
    pub normal_critical_z_alpha: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardRealizedQuarticityReport<T: Real = f64> {
    pub asymptotic_variance_of_rv: T,
    pub log_rv_asymptotic_standard_error: T,
    pub log_transformed_iv_lower_bound: T,
    pub log_transformed_iv_upper_bound: T,
    /// Positive part of the one-lag adjustment RV + 2 γ₁.
    pub newey_west_microstructure_corrected_rv: T,
    pub relative_quarticity_dispersion_ratio: T,
}

pub fn evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci<T: Real>(
    spec: &BarndorffNielsenShephardRealizedQuarticitySpec<T>,
) -> BarndorffNielsenShephardRealizedQuarticityReport<T> {
    let rv = spec
        .realized_variance_rv
        .max_val(T::from_f64(f64::MIN_POSITIVE));
    let rq = spec.realized_quarticity_rq.max_val(T::zero());
    let m = spec.intraday_sampling_frequency_m.max_val(T::from_f64(2.0));
    let gamma1 = spec.first_order_autocovariance_gamma1;
    let z_crit = nonnegative(spec.normal_critical_z_alpha);

    let asym_var = rq * (T::from_f64(2.) / m);
    let se_log_rv = bns_standard_error(rq, m) / rv;
    let half_width = z_crit * se_log_rv;

    let iv_lower = rv * (-half_width).exp();
    let iv_upper = rv * half_width.exp();

    let rv_nw1 = (rv + T::from_f64(2.0) * gamma1).max_val(T::zero());
    let rq_over_rv2 = (rq / rv) / rv;

    BarndorffNielsenShephardRealizedQuarticityReport {
        asymptotic_variance_of_rv: asym_var,
        log_rv_asymptotic_standard_error: se_log_rv,
        log_transformed_iv_lower_bound: iv_lower,
        log_transformed_iv_upper_bound: iv_upper,
        newey_west_microstructure_corrected_rv: rv_nw1,
        relative_quarticity_dispersion_ratio: rq_over_rv2,
    }
}

// Log E|Z|^p for a standard normal Z. Anchor at libm and propagate
// derivatives by the gamma recurrence and Stirling series above 10.
fn log_normal_moment<T: Real>(p: T) -> T {
    let mut x = (p + 1.) * 0.5;
    let value = ql_math::lgamma_f64(x.val())
        + 0.5 * (p.val() * std::f64::consts::LN_2 - std::f64::consts::PI.ln());
    if !p.has_nonzero_derivative_lanes() {
        return T::from_f64(value);
    }
    let mut live = p * (0.5 * std::f64::consts::LN_2);
    while x.val() < 10. {
        live -= x.ln();
        x += T::one();
    }
    let inv = T::one() / x;
    let u = inv * inv;
    let r = u * (-691. / 360360.) + 1. / 1188.;
    let r = u * r - 1. / 1680.;
    let r = u * r + 1. / 1260.;
    live += (x - 0.5) * x.ln() - x + inv * (u * (u * r - 1. / 360.) + 1. / 12.);
    (live - live.val()) + value
}

// AJ (2009), eqs. (17), (20). After factoring out k^(p−1) m_{2p},
// the mixed absolute moment is Nabeya's 2F1(−p/2,−p/2;1/2;1/k)
// times m_p²/m_{2p}. At even p a zero term can have nonzero curvature.
fn aj_log_coefficient<T: Real>(p: T, k: T) -> T {
    let log_m2p = log_normal_moment(p * 2.);
    let ratio = (log_normal_moment(p) * 2. - log_m2p).exp();
    let inv_k = T::one() / k;
    // 1/k ≤ 1/2. Keep the ratio inside the recurrence to avoid
    // constructing either large Gaussian moment before division.
    let mut term = ratio;
    let mut mixed = ratio;
    for j in 0..64 {
        let j = j as f64;
        let d = p * 0.5 - j;
        term = term * d * d * inv_k / ((j + 0.5) * (j + 1.));
        if term.val() == 0. && !term.has_nonzero_derivative_lanes() {
            break;
        }
        mixed += term;
    }
    let normalized = T::one() + inv_k + (T::one() - inv_k) * ratio - mixed * 2.;
    log_m2p + normalized.ln()
}

/// Summary inputs for the Aït-Sahalia & Jacod (2009) jump test on a unit horizon.
/// Use raw power sums on both grids and an integrated continuous scale for A(2p).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaJacodJumpTestSpec<T: Real> {
    /// Fine-grid realized $p$-power variation $\hat{B}(p, \Delta_n)$.
    pub fine_grid_power_variation_b_fine: T,
    /// Coarse-grid ($k\Delta_n$) realized $p$-power variation $\hat{B}(p, k\Delta_n)$.
    pub coarse_grid_power_variation_b_coarse: T,
    /// Power exponent $p > 2$ (typically $p = 4.0$).
    pub power_exponent_p: T,
    /// Number of fine observations per coarse step, k ≥ 2. AD uses the continuous extension.
    pub subsampling_multiplier_k: T,
    /// Positive integrated $2p$-power scale $\hat{A}(2p, \Delta_n)$ for CLT standardization.
    pub multipower_quarticity_scale_a2p: T,
    /// High-frequency observation count $n$ (e.g., $390.0$).
    pub high_frequency_sample_size_n: T,
}

/// Analytics returned by [`evaluate_ait_sahalia_jacod_power_variation_jump_activity_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaJacodJumpTestAnalytics<T: Real> {
    /// Observed coarse-to-fine power variation ratio $\hat{S}(p, k, \Delta_n) = \hat{B}(p, k\Delta_n) / \hat{B}(p, \Delta_n)$.
    pub power_variation_ratio_s_pk: T,
    /// Null no-jump diffusive limit $k^{p/2 - 1}$ (equals $2.0$ for $p=4, k=2$).
    pub diffusive_null_ratio_limit: T,
    /// Legacy transform `2(1 − ln(S)/ln(k))`. The two raw power sums do
    /// not identify the Blumenthal–Getoor index for p > 2.
    pub implied_jump_activity_index_beta: T,
    /// Continuous-null Z with positive values when the observed ratio falls below its limit.
    pub standardized_asj_jump_z_statistic: T,
}

/// Aït-Sahalia & Jacod (2009), eqs. (19)–(22), (30) and (35).
/// Use the untruncated `q=1` estimate `A(p) = n^(p/2−1) B_fine / m_p`
/// under continuity. The variance is `M(p,k) A(2p) / (n A(p)²)`.
/// Reject for large positive scores. The jump-null test needs local
/// volatility around individual jumps, unavailable in these summaries.
pub fn evaluate_ait_sahalia_jacod_power_variation_jump_activity_test<T: Real>(
    spec: &AitSahaliaJacodJumpTestSpec<T>,
) -> AitSahaliaJacodJumpTestAnalytics<T> {
    let fine = positive(spec.fine_grid_power_variation_b_fine);
    let coarse = nonnegative(spec.coarse_grid_power_variation_b_coarse);
    let p = observed(spec.power_exponent_p, spec.power_exponent_p.val() > 2.);
    let k = observed(
        spec.subsampling_multiplier_k,
        spec.subsampling_multiplier_k.val() >= 2.,
    );
    let a2p = spec.multipower_quarticity_scale_a2p;
    let n = spec.high_frequency_sample_size_n;
    let s_ratio = coarse / fine;
    let null_diffusive = k.pow(p * 0.5 - 1.);
    let beta_bg = if coarse.val() > 0. {
        (T::one() - log_ratio(coarse, fine) / k.ln()) * 2.
    } else {
        T::from_f64(f64::NAN)
    };
    let z_stat = if a2p.val() > 0.
        && n.val() >= k.val()
        && [a2p, n, p, k, fine, coarse]
            .iter()
            .all(Real::all_lanes_finite)
    {
        let log_scale = ((p - 1.) * log_ratio(n, k) - aj_log_coefficient(p, k) - a2p.ln()) * 0.5;
        // The sample-size factor need not fit before multiplication by the fine sum.
        let weight = ScaledJetCoeff::from_log_product(1., log_scale.val());
        T::sum_products(&[(
            weight,
            [
                fine,
                null_diffusive - s_ratio,
                (log_scale - log_scale.val()).exp(),
            ],
        )])
    } else {
        T::from_f64(f64::NAN)
    };

    AitSahaliaJacodJumpTestAnalytics {
        power_variation_ratio_s_pk: s_ratio,
        diffusive_null_ratio_limit: null_diffusive,
        implied_jump_activity_index_beta: beta_bg,
        standardized_asj_jump_z_statistic: z_stat,
    }
}

/// Coarse and pre-averaged variation summaries for Christensen, Oomen & Podolskij (2014).
/// The pre-averaged sums include the kernel and sample normalizations, before noise removal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenOomenPodolskijUhfJumpSpec<T: Real> {
    /// Coarse 5-minute realized variance $RV_{5\text{m}} > 0$.
    pub coarse_5min_realized_variance_rv5m: T,
    /// Coarse 5-minute bipower variation $BV_{5\text{m}} > 0$ (which misclassifies fast drift bursts as jumps).
    pub coarse_5min_bipower_variation_bv5m: T,
    /// Pre-averaged sum of squares, before the common noise correction.
    pub uhf_preaveraged_quadratic_variation_pqv: T,
    /// Pre-averaged bipower sum, before the common noise correction.
    pub uhf_preaveraged_bipower_variation_pbv: T,
    /// Nonnegative microstructure noise variance.
    pub microstructure_noise_adjustment_omega2: T,
    /// Positive pre-averaging horizon θ, with window size asymptotic to θ √n.
    pub preaveraging_horizon_theta: T,
}

/// Analytics returned by [`evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChristensenOomenPodolskijUhfJumpAnalytics<T: Real> {
    /// Signed difference of five-minute RV and BV divided by RV.
    pub coarse_5min_apparent_jump_share: T,
    /// Signed relative difference using the noise-adjusted tick estimators.
    pub uhf_true_jump_variation_share: T,
    /// Coarse relative difference minus the tick relative difference.
    pub spurious_coarse_jump_illusion_wedge: T,
    /// Noise-adjusted pre-averaged continuous integrated variance estimate $PBV_{\text{tick}}^*$.
    pub uhf_continuous_integrated_variance: T,
}

/// Christensen, Oomen & Podolskij, eqs. (15)–(16) and (19) in the working paper.
/// For a triangular kernel, the limiting ratio of the two kernel integrals is 12.
/// The common noise correction cancels in the numerator of the tick share.
#[inline]
pub fn evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test<T: Real>(
    spec: &ChristensenOomenPodolskijUhfJumpSpec<T>,
) -> ChristensenOomenPodolskijUhfJumpAnalytics<T> {
    let rv5 = nonnegative(spec.coarse_5min_realized_variance_rv5m);
    let bv5 = nonnegative(spec.coarse_5min_bipower_variation_bv5m);
    let pqv = nonnegative(spec.uhf_preaveraged_quadratic_variation_pqv);
    let pbv = nonnegative(spec.uhf_preaveraged_bipower_variation_pbv);
    let theta = positive(spec.preaveraging_horizon_theta);
    let omega2 = nonnegative(spec.microstructure_noise_adjustment_omega2);
    let bias = (omega2 / theta) * (T::from_f64(12.) / theta);
    let coarse = relative_jump(rv5, bv5);
    let tick = (pqv - pbv) / positive(pqv - bias);
    ChristensenOomenPodolskijUhfJumpAnalytics {
        coarse_5min_apparent_jump_share: coarse,
        uhf_true_jump_variation_share: tick,
        spurious_coarse_jump_illusion_wedge: coarse - tick,
        uhf_continuous_integrated_variance: pbv - bias,
    }
}

/// Input specification for the Mancini (2009, *Scandinavian Journal of
/// Statistics* 36(2), 270–296, "Non-Parametric Threshold Estimation for Models
/// with Stochastic Diffusion Coefficient and Jumps") Volatility-Adaptive
/// Threshold Realized Variance (TRV) Jump Separation Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniThresholdRealizedVarianceSpec<T: Real> {
    /// Total un-truncated Realized Variance $RV_n = \sum_{i=1}^n (\Delta X_i)^2 > 0$.
    pub total_realized_variance_rv: T,
    /// Preliminary Bipower Variation local volatility proxy $\widehat{BV}_n > 0$.
    pub bipower_variation_proxy_bv: T,
    /// Squared increment of the only candidate for threshold exceedance, between zero and RV.
    pub jump_candidate_squared_sum_jcand: T,
    /// Threshold multiplier constant $c_\vartheta > 0$ (canonically $c_\vartheta \in [3, 5]$).
    pub threshold_multiplier_c_theta: T,
    /// Intraday sampling mesh $\Delta_n = 1/n > 0$.
    pub sampling_interval_delta_n: T,
    /// Integrated quarticity proxy $IQ_n > 0$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_mancini_threshold_realized_bipower_jump_separation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniThresholdRealizedVarianceAnalytics<T: Real> {
    /// Volatility-adaptive squared-increment truncation threshold $r_n(\Delta_n) = c_\vartheta^2 \widehat{BV}_n \Delta_n^{0.98}$.
    pub adaptive_truncation_threshold_rn: T,
    /// Mancini Threshold Realized Variance estimator $\widehat{IV}_n^{\text{TRV}}$ of continuous integrated variance.
    pub threshold_realized_variance_trv: T,
    /// Separated quadratic jump variation $\widehat{JV}_n^{\text{TRV}} = RV_n - \widehat{IV}_n^{\text{TRV}}$.
    pub separated_jump_variation_jv: T,
    /// Asymptotic standard error improvement over Bipower Variation ($\vartheta_{\text{TRV}} = 2$ vs. $\vartheta_{\text{BV}} \approx 2.609$).
    pub trv_vs_bipower_se_reduction: T,
}

/// Mancini (2009), one candidate increment. Retain equality at the squared
/// threshold. Multiple candidates require applying the threshold to each
/// increment before aggregation. The standard errors assume finite activity.
#[inline]
pub fn evaluate_mancini_threshold_realized_bipower_jump_separation<T: Real>(
    spec: &ManciniThresholdRealizedVarianceSpec<T>,
) -> ManciniThresholdRealizedVarianceAnalytics<T> {
    let rv = nonnegative(spec.total_realized_variance_rv);
    let bv = positive(spec.bipower_variation_proxy_bv);
    let candidate = spec.jump_candidate_squared_sum_jcand;
    let c = positive(spec.threshold_multiplier_c_theta);
    let dt = observed(
        spec.sampling_interval_delta_n,
        spec.sampling_interval_delta_n.val() > 0. && spec.sampling_interval_delta_n.val() <= 1.,
    );
    let iq = nonnegative(spec.integrated_quarticity_iq);
    let threshold = T::sum_products(&[(ScaledJetCoeff::from_f64(1.), [c, c, bv, dt.powf(0.98)])]);
    let candidate = observed(
        candidate,
        candidate.val() >= 0. && candidate.val() <= rv.val() && threshold.all_lanes_finite(),
    );
    let jv = if candidate.val() <= threshold.val() {
        T::zero()
    } else {
        candidate
    };
    let gain = (BIPOWER_DIFFERENCE_VARIANCE + 2.).sqrt() - std::f64::consts::SQRT_2;
    ManciniThresholdRealizedVarianceAnalytics {
        adaptive_truncation_threshold_rn: threshold,
        threshold_realized_variance_trv: rv - jv,
        separated_jump_variation_jv: jv,
        trv_vs_bipower_se_reduction: iq.sqrt() * dt.sqrt() * gain,
    }
}

/// Input specification for the Barndorff-Nielsen, Graversen, Jacod, Podolskij
/// & Shephard (2006, "A Central Limit Theorem for Realised Power and Multipower
/// Variations of Continuous Semimartingales") Realized Multipower Variation CLT
/// and Jump-Robust Quarticity Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenMultipowerVariationCltSpec<T: Real> {
    /// Raw un-normalized realized tripower sum $S_{4/3,3} = n \sum |\Delta X_{i-2}|^{4/3}|\Delta X_{i-1}|^{4/3}|\Delta X_i|^{4/3} > 0$.
    pub raw_tripower_quarticity_sum: T,
    /// Raw un-normalized realized quadpower sum $S_{1,4} = n \sum |\Delta X_{i-3}||\Delta X_{i-2}||\Delta X_{i-1}||\Delta X_i| > 0$.
    pub raw_quadpower_quarticity_sum: T,
    /// Realized Bipower Variation integrated variance estimator $BV_n > 0$.
    pub realized_bipower_variation_bv: T,
    /// Realized variance. Finite-sample bipower variation can exceed it.
    pub total_realized_variance_rv: T,
    /// Intraday return count, at least four for the quadpower sum.
    pub intraday_sample_count_n: T,
}

/// Analytics returned by [`evaluate_barndorff_nielsen_multipower_variation_clt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenMultipowerVariationCltAnalytics<T: Real> {
    /// Normalized Realized Tripower Quarticity $\text{TPQ}_n = \mu_{4/3}^{-3} S_{4/3,3}$.
    pub normalized_tripower_quarticity_tpq: T,
    /// Normalized Realized Quadpower Quarticity $\text{QPQ}_n = \mu_1^{-4} S_{1,4}$.
    pub normalized_quadpower_quarticity_qpq: T,
    /// Fixed 58% tripower and 42% quadpower blend for this diagnostic.
    pub optimal_multipower_quarticity_iq: T,
    /// Asymptotic CLT standardized jump test statistic $Z_{\text{MPV}}$.
    pub multipower_clt_jump_z_statistic: T,
}

/// Evaluates the Barndorff-Nielsen, Graversen, Jacod, Podolskij & Shephard
/// (2006) Realized Multipower Variation CLT estimators of integrated quarticity
/// $\int_0^1 \sigma_s^4\,ds$ using exact Gaussian absolute-moment constants
/// $\mu_{4/3}^{-3} \approx 1.7434721$ and $\mu_1^{-4} = \pi^2 / 4 \approx 2.4674011$.
#[inline]
pub fn evaluate_barndorff_nielsen_multipower_variation_clt<T: Real>(
    spec: &BarndorffNielsenMultipowerVariationCltSpec<T>,
) -> BarndorffNielsenMultipowerVariationCltAnalytics<T> {
    let tpq = nonnegative(spec.raw_tripower_quarticity_sum) * 1.743_472_074_531_984_4;
    let qpq = nonnegative(spec.raw_quadpower_quarticity_sum) * std::f64::consts::FRAC_PI_2.powi(2);
    let iq_opt = tpq * 0.58 + qpq * 0.42;
    let bv = nonnegative(spec.realized_bipower_variation_bv);
    let rv = nonnegative(spec.total_realized_variance_rv);
    let z_stat = jump_z(
        relative_jump(rv, bv),
        bv,
        iq_opt,
        observed(
            spec.intraday_sample_count_n,
            spec.intraday_sample_count_n.val() >= 4.,
        ),
        BIPOWER_DIFFERENCE_VARIANCE,
    );

    BarndorffNielsenMultipowerVariationCltAnalytics {
        normalized_tripower_quarticity_tpq: tpq,
        normalized_quadpower_quarticity_qpq: qpq,
        optimal_multipower_quarticity_iq: iq_opt,
        multipower_clt_jump_z_statistic: z_stat,
    }
}

/// Input specification for the Andersen, Dobrev & Schaumburg (2012, *Journal of
/// Econometrics* 169(1), 75–93, "Jump-Robust Volatility Estimation using
/// Nearest Neighbor Truncation") `MedRV` and `MinRV` Nearest-Neighbor Realized
/// Volatility Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenDobrevSchaumburgMedRvSpec<T: Real> {
    /// Unscaled sum of squared 3-return medians $\sum_{i=2}^{N-1} \text{med}(|r_{i-1}|, |r_i|, |r_{i+1}|)^2 > 0$.
    pub unscaled_median_squared_return_sum: T,
    /// Unscaled sum of squared 2-return minima $\sum_{i=1}^{N-1} \min(|r_i|, |r_{i+1}|)^2 > 0$.
    pub unscaled_minimum_squared_return_sum: T,
    /// Unscaled sum of 4th-power 3-return medians $N \sum_{i=2}^{N-1} \text{med}(|r_{i-1}|, |r_i|, |r_{i+1}|)^4 > 0$.
    pub unscaled_median_quarticity_sum: T,
    /// Total untruncated realized variance $\text{RV}_N = \sum_{i=1}^N r_i^2 > 0$.
    pub total_realized_variance_rv: T,
    /// Intraday return count, at least three for MedRV.
    pub intraday_return_count_n: T,
}

/// Analytics returned by [`evaluate_andersen_dobrev_schaumburg_medrv_minrv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenDobrevSchaumburgMedRvAnalytics<T: Real> {
    /// Bias-corrected and finite-sample-scaled `MedRV` estimator.
    pub scaled_median_realized_variance_medrv: T,
    /// Bias-corrected and finite-sample-scaled `MinRV` estimator.
    pub scaled_minimum_realized_variance_minrv: T,
    /// Bias-corrected and finite-sample-scaled `MedRQ` integrated quarticity estimator.
    pub scaled_median_realized_quarticity_medrq: T,
    /// Jump-robust nearest-neighbor `MedRV` $Z$-statistic for intraday jumps.
    pub nearest_neighbor_jump_test_z_statistic: T,
}

/// Evaluates the Andersen, Dobrev & Schaumburg (2012, *J. Econometrics* 169(1))
/// nearest-neighbor truncation estimators:
/// $$\text{MedRV}_N = \frac{\pi}{6 - 4\sqrt{3} + \pi}\left(\frac{N}{N - 2}\right)\sum_{i=2}^{N-1}\text{med}(|r_{i-1}|, |r_i|, |r_{i+1}|)^2,$$
/// $$\text{MinRV}_N = \frac{\pi}{\pi - 2}\left(\frac{N}{N - 1}\right)\sum_{i=1}^{N-1}\min(|r_i|, |r_{i+1}|)^2.$$
#[inline]
pub fn evaluate_andersen_dobrev_schaumburg_medrv_minrv<T: Real>(
    spec: &AndersenDobrevSchaumburgMedRvSpec<T>,
) -> AndersenDobrevSchaumburgMedRvAnalytics<T> {
    let pi = std::f64::consts::PI;
    let n = observed(
        spec.intraday_return_count_n,
        spec.intraday_return_count_n.val() >= 3.,
    );
    let med_scale = n / (n - 2.);
    let med_rv = nonnegative(spec.unscaled_median_squared_return_sum)
        * med_scale
        * (pi / (6. - 4. * 3_f64.sqrt() + pi));
    let min_rv =
        nonnegative(spec.unscaled_minimum_squared_return_sum) * (n / (n - 1.)) * (pi / (pi - 2.));
    // The supplied fourth-power sum already includes the factor n.
    let med_rq = nonnegative(spec.unscaled_median_quarticity_sum)
        * med_scale
        * (3. * pi / (9. * pi + 72. - 52. * 3_f64.sqrt()));
    let rv = nonnegative(spec.total_realized_variance_rv);
    // Proposition 3 gives asymptotic variance 2.96 for MedRV and covariance 2 with RV.
    let z_ads = jump_z(relative_jump(rv, med_rv), med_rv, med_rq, n, 0.96);

    AndersenDobrevSchaumburgMedRvAnalytics {
        scaled_median_realized_variance_medrv: med_rv,
        scaled_minimum_realized_variance_minrv: min_rv,
        scaled_median_realized_quarticity_medrq: med_rq,
        nearest_neighbor_jump_test_z_statistic: z_ads,
    }
}

/// Podolskij & Vetter (2009), modulated bipower variation with two K-length halves per block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PodolskijVetterModulatedBipowerSpec<T: Real> {
    /// Raw sum of adjacent absolute block-return products, MBV(Z,1,1) in eq. (2.3).
    pub raw_preaveraged_bipower: T,
    /// High-frequency microstructure noise variance $\omega^2$ (e.g., `4.5e-8`).
    pub microstructure_noise_variance: T,
    /// Total observation tick count $n$ (e.g., `6400.0`).
    pub sample_size_n: T,
    /// Positive tuning parameter θ with K = θ √n and block length 2K.
    pub block_tuning_theta: T,
    /// Integrated quarticity $\int_0^1 \sigma_s^4\,ds$ (e.g., `3.2e-8`).
    pub integrated_quarticity: T,
}

/// Analytics returned by [`evaluate_podolskij_vetter_modulated_bipower_variation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PodolskijVetterModulatedBipowerAnalytics<T: Real> {
    /// Bias-corrected Modulated Bipower Variation $\widehat{IV}_{\text{MBV}}$ of daily integrated variance.
    pub bias_corrected_mbv_variance: T,
    /// Annualized jump-and-noise-robust volatility $\sqrt{252 \cdot \widehat{IV}_{\text{MBV}}}$.
    pub annualized_mbv_volatility: T,
    /// Noise contribution 3ω²/θ² after normalizing the raw adjacent products.
    pub noise_bias_correction: T,
    /// Continuous-model asymptotic standard error at rate n^(−1/4).
    pub asymptotic_standard_error: T,
}

/// Podolskij & Vetter (2009), eqs. (3.3), (3.10) and (3.18). For c1 = θ,
/// c2 = 2 the constants are ν1 = 2θ/3, ν2 = 2/θ. A negative corrected
/// variance remains observable, with volatility and standard error unavailable.
#[inline]
pub fn evaluate_podolskij_vetter_modulated_bipower_variation<T: Real>(
    spec: &PodolskijVetterModulatedBipowerSpec<T>,
) -> PodolskijVetterModulatedBipowerAnalytics<T> {
    let raw = nonnegative(spec.raw_preaveraged_bipower);
    let omega2 = nonnegative(spec.microstructure_noise_variance);
    let n = positive(spec.sample_size_n);
    let theta = positive(spec.block_tuning_theta);
    let iq = nonnegative(spec.integrated_quarticity);
    let bias = (omega2 / theta) * (T::from_f64(3.) / theta);
    let iv = raw * (3. * std::f64::consts::FRAC_PI_2) - bias;
    // Integrate (σ² + bias)² using the two supplied moment estimates.
    let scale = iq.val().sqrt().max(iv.val()).max(bias.val());
    let se = if iv.val() < 0. {
        T::from_f64(f64::NAN)
    } else if scale == 0. && iq.val() == 0. && iv.val() == 0. && n.val() > 0. {
        T::zero()
    } else {
        let q = (iq / scale) / scale + (bias / scale) * ((iv / scale) * 2. + bias / scale);
        let kernel = theta * (2. * (2. + BIPOWER_DIFFERENCE_VARIANCE));
        q.sqrt() * (kernel.sqrt() / n.sqrt().sqrt()) * scale
    };
    PodolskijVetterModulatedBipowerAnalytics {
        bias_corrected_mbv_variance: iv,
        annualized_mbv_volatility: iv.sqrt() * 252_f64.sqrt(),
        noise_bias_correction: bias,
        asymptotic_standard_error: se,
    }
}

// Absolute maximum of standardized Gaussian returns.
fn gumbel_location_and_inverse_scale<T: Real>(n: T) -> (T, T) {
    let ln_n = n.ln();
    let root = (ln_n * 2.).sqrt();
    let c_n = root - (ln_n.ln() + std::f64::consts::PI.ln()) / (root * 2.);
    (c_n, root)
}

/// Specification for the Lee & Mykland (2008, *Review of Financial Studies*
/// 21(6), 2535–2563) nonparametric intraday jump detection test
/// $\mathcal{L}(i) = |\Delta\ln S_i| / \hat{\sigma}_i$, where local spot
/// volatility $\hat{\sigma}_i$ is estimated via local bipower variation over
/// a window of $K$ observations and compared against the Gumbel maximum law.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeeMyklandIntradayJumpTestSpec<T: Real> {
    /// Observed absolute intraday log return $|\Delta \ln S_i|$ (e.g., `0.0185`).
    pub observed_abs_log_return: T,
    /// Local bipower variation average $|\Delta \ln S_{j}| |\Delta \ln S_{j-1}|$ over window $K$ (e.g., `0.000014`).
    pub local_bipower_mean_product: T,
    /// Number of intraday observations $n$ in the testing horizon (e.g., `1560.0`).
    pub sample_size_n: T,
    /// Gumbel significance level $\alpha_{\text{sig}} \in (0, 1)$ (e.g., `0.01`).
    pub significance_alpha: T,
}

/// Analytics returned by [`evaluate_lee_mykland_nonparametric_intraday_jump_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeeMyklandIntradayJumpTestAnalytics<T: Real> {
    /// Lee–Mykland standardized jump ratio $\mathcal{L}(i) = |\Delta\ln S_i| / \hat{\sigma}_i$.
    pub lee_mykland_l_statistic: T,
    /// Gumbel extreme-value location-scale critical threshold $C_n + S_n \beta^*(\alpha_{\text{sig}})$.
    pub gumbel_critical_threshold: T,
    /// Standardized Gumbel exceedance $\xi = (\mathcal{L}(i) - C_n) / S_n$.
    pub standardized_gumbel_statistic: T,
    /// Null Gumbel percentile, equal to `1 − alpha` at the critical threshold.
    pub smooth_jump_detection_probability: T,
}

/// Evaluates the Lee & Mykland (2008) nonparametric intraday jump statistic
/// $\mathcal{L}(i)$ and Gumbel extreme-value threshold.
#[inline]
pub fn evaluate_lee_mykland_nonparametric_intraday_jump_test<T: Real>(
    spec: &LeeMyklandIntradayJumpTestSpec<T>,
) -> LeeMyklandIntradayJumpTestAnalytics<T> {
    let r_abs = nonnegative(spec.observed_abs_log_return);
    let bp = positive(spec.local_bipower_mean_product);
    let n = observed(spec.sample_size_n, spec.sample_size_n.val() > 1.);
    let alpha = spec.significance_alpha;
    // Use c = sqrt(2/π) in the volatility estimate. The location and
    // scale in Lee–Mykland (2008), eq. (13), then omit their 1/c.
    let l_stat = r_abs / (bp.sqrt() * std::f64::consts::FRAC_PI_2.sqrt());
    let (c_n, root) = gumbel_location_and_inverse_scale(n);
    // A significance level α leaves probability 1−α below the cutoff.
    let gumbel_thresh = if alpha.val() > 0. && alpha.val() < 1. && alpha.all_lanes_finite() {
        c_n - (-(-alpha).ln_1p()).ln() / root
    } else {
        T::from_f64(f64::NAN)
    };
    let xi = (l_stat - c_n) * root;
    let percentile = (-(-xi).exp()).exp();

    LeeMyklandIntradayJumpTestAnalytics {
        lee_mykland_l_statistic: l_stat,
        gumbel_critical_threshold: gumbel_thresh,
        standardized_gumbel_statistic: xi,
        smooth_jump_detection_probability: percentile,
    }
}

/// Configuration for the Todorov & Tauchen (2010) high-frequency activity signature function engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovTauchenActivitySignatureConfig<T: Real> {
    /// Nonnegative diffusion volatility. Zero selects the pure-jump regime.
    pub diffusive_volatility: T,
    /// Nonnegative jump scale. A positive scale assumes a path containing jumps.
    pub jump_activity_scale: T,
    /// Jump activity index in (0, 2) for the driftless pure-jump model.
    pub true_blumenthal_getoor_index: T,
    /// High-frequency sampling mesh ratio $k_n \ge 2.0$ (two-scale power-variation ratio).
    pub two_scale_mesh_ratio: T,
    /// Reference power exponent $p > 0$ at which the activity signature is evaluated.
    pub evaluation_power_p: T,
}

/// Report for the Todorov & Tauchen (2010) high-frequency activity signature function engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovTauchenActivitySignatureReport<T: Real> {
    /// High-frequency probability limit at the supplied power.
    pub activity_signature_at_p: T,
    /// Signature limit at power 0.5. A diffusion dominates at small powers.
    pub small_power_jump_activity_index: T,
    /// Signature limit at power 3. It is 3 with jumps and 2 for a diffusion alone.
    pub large_power_jump_indicator: T,
    /// Diffusive-vs-jump activity curvature wedge $\hat{B}_n(1.0) - \hat{B}_n(3.0)$.
    pub diffusive_jump_signature_wedge: T,
    /// Activity signature curve across power exponents $p \in \{0.5, 1.0, 2.0, 3.0\}$.
    pub power_exponent_signature_curve: [T; 4],
}

/// Todorov & Tauchen (2010), Theorem 1. This model summary gives the
/// limiting curve. The sample statistic requires observed power sums on
/// both grids. The pure-jump case assumes zero drift and excludes p = β.
#[inline]
pub fn evaluate_todorov_tauchen_activity_signature_jump_diffusion<T: Real>(
    cfg: &TodorovTauchenActivitySignatureConfig<T>,
) -> TodorovTauchenActivitySignatureReport<T> {
    let sigma = nonnegative(cfg.diffusive_volatility);
    let jumps = nonnegative(cfg.jump_activity_scale);
    let beta = cfg.true_blumenthal_getoor_index;
    let k = cfg.two_scale_mesh_ratio;
    let valid_regime =
        k.val() >= 2. && k.all_lanes_finite() && sigma.val() >= 0. && jumps.val() >= 0.;
    let limit = |p: T| {
        if !(valid_regime && p.val() > 0. && p.all_lanes_finite()) {
            T::from_f64(f64::NAN)
        } else if sigma.val() > 0. {
            if jumps.val() > 0. && p.val() > 2. {
                p
            } else {
                T::from_f64(2.)
            }
        } else if jumps.val() > 0.
            && beta.val() > 0.
            && beta.val() < 2.
            && beta.all_lanes_finite()
            && p.val() != beta.val()
        {
            p.max_val(beta)
        } else {
            T::from_f64(f64::NAN)
        }
    };
    let curve = [0.5, 1., 2., 3.].map(|p| limit(T::from_f64(p)));
    TodorovTauchenActivitySignatureReport {
        activity_signature_at_p: limit(cfg.evaluation_power_p),
        small_power_jump_activity_index: curve[0],
        large_power_jump_indicator: curve[3],
        diffusive_jump_signature_wedge: curve[1] - curve[3],
        power_exponent_signature_curve: curve,
    }
}

/// Summary for a smooth allocation of one extreme increment in a local window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniRenoThresholdJumpDriftSpec<S> {
    /// Short-rate state level $x_t$ (e.g. 0.068 for 6.8%).
    pub state_rate_level_x: S,
    /// Long-run stationary rate mean $\bar{x}$ (e.g. 0.042 for 4.2%).
    pub stationary_mean_level: S,
    /// Unfiltered raw quadratic variation $\text{QV}_{\text{raw}}$ (e.g. 0.00028).
    pub raw_quadratic_variation: S,
    /// Extreme rate increment squared $(\Delta X_i)^2$ (e.g. 0.00011).
    pub extreme_increment_squared: S,
    /// Positive threshold for the squared increment, in the same units as QV.
    pub jump_truncation_threshold: S,
}

/// Output report for [`evaluate_mancini_reno_threshold_jump_drift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManciniRenoThresholdJumpDriftReport<S> {
    /// Smooth weight 1/(1+(ΔX²/threshold)²) assigned to the diffusion.
    pub smooth_threshold_survival_weight: S,
    /// Local quadratic variation remaining after subtracting the smoothed jump.
    pub threshold_local_diffusion_variance: S,
    /// Detected jump variation component $\hat{J}_t = \text{QV}_{\text{raw}} - \hat{\sigma}^2(x_t)$.
    pub detected_jump_variation: S,
    /// NaN. The conditional drift requires observations around the target state.
    pub nonlinear_mean_reversion_drift_bps: S,
}

/// Smooth single-increment diagnostic. The kernel drift estimator in
/// Mancini & Renò (2011) needs a series of states and signed increments.
#[inline]
pub fn evaluate_mancini_reno_threshold_jump_drift<S: Real>(
    cfg: &ManciniRenoThresholdJumpDriftSpec<S>,
) -> ManciniRenoThresholdJumpDriftReport<S> {
    let qv = nonnegative(cfg.raw_quadratic_variation);
    let dx2 = cfg.extreme_increment_squared;
    let dx2 = observed(dx2, dx2.val() >= 0. && dx2.val() <= qv.val());
    let threshold = positive(cfg.jump_truncation_threshold);
    // Evaluate both complementary weights without subtracting nearly equal numbers.
    let (a, b) = if dx2.val() <= threshold.val() {
        let ratio = dx2 / threshold;
        (S::one(), ratio * ratio)
    } else {
        let ratio = threshold / dx2;
        (ratio * ratio, S::one())
    };
    let keep = a / (a + b);
    ManciniRenoThresholdJumpDriftReport {
        smooth_threshold_survival_weight: keep,
        threshold_local_diffusion_variance: (qv - dx2) + dx2 * keep,
        detected_jump_variation: dx2 * (b / (a + b)),
        nonlinear_mean_reversion_drift_bps: S::from_f64(f64::NAN),
    }
}

/// Aggregates for the conditional moments of the Podolskij & Ziggel (2010) test at power 2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PodolskijZiggelTruncatedJumpSpec<S> {
    /// Raw power variation $V(X, p)_n$ at power $p = 2$ (e.g. 0.00038).
    pub raw_power_variation_v2: S,
    /// Sum of squared returns at or below the threshold, before wild weights.
    pub truncated_continuous_variation_t2: S,
    /// Normalized truncated power variation n times the sum of retained fourth powers.
    pub truncated_quarticity_t4: S,
    /// Wild-bootstrap perturbation variance $\text{Var}^*(\eta_i) = \mu_2^* - (\mu_1^*)^2$ (e.g. 0.36).
    pub wild_bootstrap_eta_variance: S,
    /// High-frequency sampling frequency $n_{\text{obs}} > 10$ (e.g. 390.0).
    pub sampling_frequency_n: S,
}

/// Output report for [`evaluate_podolskij_ziggel_truncated_power_jump_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PodolskijZiggelTruncatedJumpReport<S> {
    /// Sum of squared returns removed by truncation, V₂ − T₂.
    pub estimated_jump_variation: S,
    /// Conditional standard deviation of the unscaled wild-weighted contrast.
    pub wild_bootstrap_asymptotic_se: S,
    /// Conditional mean of the standardized contrast given the returns.
    pub standardized_pz_jump_statistic: S,
    /// Share of realized variance removed by truncation.
    pub jump_quadratic_variation_share: S,
}

/// Podolskij & Ziggel, working paper eqs. (2.6), (2.8) and (2.12).
/// The weights are independent with mean one. The conditional mean here
/// has no standard-normal calibration. The randomized test needs one
/// weight per retained increment.
#[inline]
pub fn evaluate_podolskij_ziggel_truncated_power_jump_test<S: Real>(
    cfg: &PodolskijZiggelTruncatedJumpSpec<S>,
) -> PodolskijZiggelTruncatedJumpReport<S> {
    let v2 = nonnegative(cfg.raw_power_variation_v2);
    let t2 = cfg.truncated_continuous_variation_t2;
    let t2 = observed(t2, t2.val() >= 0. && t2.val() <= v2.val());
    let t4 = nonnegative(cfg.truncated_quarticity_t4);
    let var_eta = nonnegative(cfg.wild_bootstrap_eta_variance);
    let n = observed(
        cfg.sampling_frequency_n,
        cfg.sampling_frequency_n.val() > 10.,
    );
    let se = mul_ratio(var_eta.sqrt(), t4.sqrt(), n.sqrt());
    let jv = v2 - t2;
    PodolskijZiggelTruncatedJumpReport {
        estimated_jump_variation: jv,
        wild_bootstrap_asymptotic_se: se,
        standardized_pz_jump_statistic: jv / positive(se),
        jump_quadratic_variation_share: relative_jump(v2, t2),
    }
}

// Scale both variance terms together. The standard error and shares can
// remain representable even when the variance is below the floating-point range.
fn jump_contrast_scale<T: Real>(iq: T, vj: T, n: T, diffusion: f64, jumps: f64) -> (T, T, T) {
    let iq = nonnegative(iq);
    let vj = nonnegative(vj);
    let scale = iq.val().max(vj.val());
    if iq.val() == 0. && vj.val() == 0. {
        return (T::zero(), T::zero(), T::zero());
    }
    let diff = (iq / scale) * diffusion;
    let jump = (vj / scale) * jumps;
    let se = ((diff + jump) / positive(n)).sqrt() * scale.sqrt();
    (se, diff, jump)
}

/// Signed RV minus ordinary normalized bipower variation, for isolated finite-activity jumps.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeraartJumpQuadraticVariationSpec<S> {
    /// Realized variance `RV_n` (e.g. 0.00042).
    pub realized_variance_rv: S,
    /// Untruncated bipower sum normalized by π/2.
    pub realized_bipower_variation_bv: S,
    /// Integrated quarticity `IQ_hat_n` (e.g. 0.00000018).
    pub integrated_quarticity_iq: S,
    /// Jump-diffusion cross-variation `V_J = sum (Delta X_s)^2 (sigma_{s-}^2 + sigma_{s+}^2)` (e.g. 0.00000012).
    pub jump_spot_variance_product_vj: S,
    /// Intraday observation count `N_obs` (e.g. 390.0).
    pub intraday_observations: S,
}

/// Output metrics for [`evaluate_veraart_jump_quadratic_variation_inference`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeraartJumpQuadraticVariationMetrics<S> {
    /// Estimated jump quadratic variation `JV_n = RV_n - BV_n`.
    pub jump_quadratic_variation: S,
    /// Conditional variance of the raw RV minus BV contrast.
    pub veraart_asymptotic_variance: S,
    /// Signed contrast divided by its standard error. The jump limit is biased and non-Gaussian.
    pub veraart_jump_t_statistic: S,
    /// Fraction of total conditional variance attributable to jumps.
    pub jump_clt_variance_share: S,
}

/// The ordinary bipower case is excluded from Veraart’s Gaussian tripower
/// result. For separated jumps and no price/volatility cojumps, the jump
/// increment contributes 2 VJ to the RV variance. The independent adjacent
/// increments in Vetter (2010), Theorem 3.1, add Var(|Z|) VJ / E|Z|⁴ to BV.
#[inline]
pub fn evaluate_veraart_jump_quadratic_variation_inference<S: Real>(
    spec: &VeraartJumpQuadraticVariationSpec<S>,
) -> VeraartJumpQuadraticVariationMetrics<S> {
    let jv =
        nonnegative(spec.realized_variance_rv) - nonnegative(spec.realized_bipower_variation_bv);
    let half_pi = std::f64::consts::FRAC_PI_2;
    let (se, diff, jump) = jump_contrast_scale(
        spec.integrated_quarticity_iq,
        spec.jump_spot_variance_product_vj,
        spec.intraday_observations,
        BIPOWER_DIFFERENCE_VARIANCE,
        2. + half_pi * (half_pi - 1.),
    );
    VeraartJumpQuadraticVariationMetrics {
        jump_quadratic_variation: jv,
        veraart_asymptotic_variance: se * se,
        veraart_jump_t_statistic: jv / positive(se),
        jump_clt_variance_share: jump / positive(diff + jump),
    }
}

/// Exponential Hawkes inputs with kernel α exp(−βt). Stationarity requires 0 ≤ α < β.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoswijkLaevenLaluSelfExcitingJumpSpec<S> {
    /// Baseline autonomous jump intensity `lambda_0` (jumps per year, e.g. 6.5).
    pub baseline_jump_intensity: S,
    /// Self-excitation jump impact parameter `alpha_hawkes` (e.g. 4.8).
    pub self_excitation_alpha: S,
    /// Exponential intensity mean-reversion speed `beta_hawkes` (`> alpha_hawkes`, e.g. 11.2).
    pub intensity_decay_beta: S,
    /// Realized jump auto-covariation statistic `U_n` across fine windows (e.g. 18.4).
    pub realized_jump_autocovariation: S,
    /// Diffusive spot-volatility continuation noise `V_diff_n` (e.g. 5.2).
    pub diffusive_continuation_variance: S,
}

/// Output metrics for [`evaluate_boswijk_laeven_lalu_self_exciting_jump_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoswijkLaevenLaluSelfExcitingJumpMetrics<S> {
    /// Integral α/β of the excitation kernel.
    pub hawkes_branching_ratio: S,
    /// Unconditional stationary jump intensity `lambda_bar = lambda_0 / (1 - n_branch)`.
    pub stationary_jump_intensity: S,
    /// NaN. The path-based test cannot be reconstructed from these aggregates.
    pub self_excitation_t_statistic: S,
    /// Stationary fraction of endogenous arrivals, if subcritical.
    pub endogenous_jump_cluster_share: S,
}

/// Stationary Hawkes diagnostics. The test in Boswijk, Laeven & Yang
/// (2018), eq. (4.2) of the working paper, requires local intensity estimates,
/// an activity index, sampling mesh, window size and conditional variance.
#[inline]
pub fn evaluate_boswijk_laeven_lalu_self_exciting_jump_test<S: Real>(
    spec: &BoswijkLaevenLaluSelfExcitingJumpSpec<S>,
) -> BoswijkLaevenLaluSelfExcitingJumpMetrics<S> {
    let base = nonnegative(spec.baseline_jump_intensity);
    let alpha = nonnegative(spec.self_excitation_alpha);
    let beta = positive(spec.intensity_decay_beta);
    let ratio = alpha / beta;
    let stationary = alpha.val() < beta.val();
    BoswijkLaevenLaluSelfExcitingJumpMetrics {
        hawkes_branching_ratio: ratio,
        stationary_jump_intensity: if stationary {
            mul_ratio(base, beta, beta - alpha)
        } else {
            S::from_f64(f64::NAN)
        },
        self_excitation_t_statistic: S::from_f64(f64::NAN),
        endogenous_jump_cluster_share: observed(ratio, stationary && base.val() > 0.),
    }
}

/// Specification for the Kinnebrock & Podolskij (2008) Central Limit Theorem
/// for general-function bipower variation (*Stochastic Processes and their Applications* 118(6), 1056–1070).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KinnebrockPodolskijBipowerCltSpec<S: Real> {
    /// First power exponent $r > 0$ in $|u_i|^r |u_{i-1}|^s$.
    pub first_power_exponent_r: S,
    /// Second power exponent $s > 0$ with $r + s = 2$ for integrated variance scale.
    pub second_power_exponent_s: S,
    /// Realized bipower variation, the interval center. It does not enter the half-width.
    pub realized_bipower_estimate: S,
    /// Estimated integrated quarticity $\widehat{IQ}_n = \int_0^1 \sigma_t^4 dt > 0$.
    pub integrated_quarticity: S,
    /// Number of high-frequency observations $n > 10$.
    pub sample_size_n: S,
}

/// Output metrics for the Kinnebrock & Podolskij (2008) general bipower variation CLT.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KinnebrockPodolskijBipowerCltMetrics<S: Real> {
    /// Asymptotic variance constant $\vartheta(r, s) = \frac{\mu_{2r}\mu_{2s} + 2\mu_r \mu_s \mu_{r+s} - 3\mu_r^2 \mu_s^2}{\mu_r^2 \mu_s^2}$.
    pub clt_variance_constant_theta: S,
    /// Asymptotic standard error of the normalized bipower variation estimator.
    pub asymptotic_bipower_standard_error: S,
    /// Efficiency ratio relative to realized variance ($2.0 / \vartheta(r, s)$).
    pub relative_efficiency_vs_rv: S,
    /// Studentized confidence interval half-width at 95% level.
    pub confidence_interval_half_width: S,
}

/// Kinnebrock & Podolskij (2008), Example 4, normalized by the product of
/// Gaussian moments. The supplied quarticity applies when r + s = 2.
#[inline]
pub fn evaluate_kinnebrock_podolskij_bipower_clt_variance<S: Real>(
    spec: &KinnebrockPodolskijBipowerCltSpec<S>,
) -> KinnebrockPodolskijBipowerCltMetrics<S> {
    let r = spec.first_power_exponent_r;
    let s = spec.second_power_exponent_s;
    let theta = if r.val() > 0.
        && s.val() > 0.
        && (r.val() + s.val() - 2.).abs() <= 4. * f64::EPSILON
        && r.all_lanes_finite()
        && s.all_lanes_finite()
    {
        let log_mu = log_normal_moment(r) + log_normal_moment(s);
        (log_normal_moment(r * 2.) + log_normal_moment(s * 2.) - log_mu * 2.).exp()
            + (log_normal_moment(r + s) - log_mu).exp() * 2.
            - 3.
    } else {
        S::from_f64(f64::NAN)
    };
    let n = observed(spec.sample_size_n, spec.sample_size_n.val() > 10.);
    let iq = positive(spec.integrated_quarticity);
    let asymp_se = iq.sqrt() * (theta / n).sqrt();
    let eff_ratio = S::from_f64(2.) / theta;
    let ci_half = asymp_se * ql_math::inv_norm_cdf_f64(0.975);

    KinnebrockPodolskijBipowerCltMetrics {
        clt_variance_constant_theta: theta,
        asymptotic_bipower_standard_error: asymp_se,
        relative_efficiency_vs_rv: eff_ratio,
        confidence_interval_half_width: ci_half,
    }
}

/// Input specification for the Andersen, Bollerslev & Dobrev (2007) intraday sequential
/// jump detection and continuous-vs-jump return standardization (`evaluate_andersen_bollerslev_dobrev_sequential_jump_variation`).
///
/// Reference: Andersen, T. G., Bollerslev, T., & Dobrev, D. (2007), "No-arbitrage semi-martingale
/// restrictions for continuous-time volatility models subject to leverage effects, jumps and
/// i.i.d. noise: Theory and testable distributional implications," *Journal of Econometrics* 138(1), 125–180.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevDobrevJumpSpec<S: Real> {
    /// Daily realized quadratic variation $RV_t > 0$ (e.g., `0.036`).
    pub realized_quadratic_variation: S,
    /// Staggered jump-robust realized bipower variation $BV_t > 0$ (e.g., `0.027`).
    pub staggered_bipower_variation: S,
    /// Realized tripower quarticity $TQ_t > 0$ for asymptotic jump-test variance (e.g., `0.00095`).
    pub realized_tripower_quarticity: S,
    /// Intraday sampling count, at least three for tripower quarticity (e.g., `78.0`).
    pub intraday_sampling_m: S,
}

/// Output metrics for [`evaluate_andersen_bollerslev_dobrev_sequential_jump_variation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenBollerslevDobrevJumpMetrics<S: Real> {
    /// Isolated jump variation component $JV_t = \max(RV_t - BV_t, 0)$.
    pub isolated_jump_variation: S,
    /// Ratio-statistic $Z_{RJ,t}$ testing the null of purely continuous intraday paths.
    pub sequential_jump_test_z_stat: S,
    /// Jump-adjusted diffusive volatility $\sqrt{BV_t}$ for return standardization $R_t / \sqrt{BV_t}$.
    pub diffusive_standardization_vol: S,
    /// Share of total quadratic variation explained by intraday jumps $JV_t / RV_t$.
    pub jump_variation_share: S,
}

/// Aggregate maximum-adjusted bipower ratio diagnostic, as compared in
/// Andersen, Bollerslev & Dobrev (2007), section 3.2.1. Sequential jump
/// removal would additionally require the intraday return path.
#[inline]
pub fn evaluate_andersen_bollerslev_dobrev_sequential_jump_variation<S: Real>(
    spec: &AndersenBollerslevDobrevJumpSpec<S>,
) -> AndersenBollerslevDobrevJumpMetrics<S> {
    let rv = nonnegative(spec.realized_quadratic_variation);
    let bv = nonnegative(spec.staggered_bipower_variation);
    let rel_jump = relative_jump(rv, bv);
    let jv = positive_part(rv - bv);
    let z_stat = jump_z(
        rel_jump,
        bv,
        spec.realized_tripower_quarticity,
        spec.intraday_sampling_m,
        BIPOWER_DIFFERENCE_VARIANCE,
    );
    let diff_vol = bv.sqrt();
    let j_share = positive_part(rel_jump);

    AndersenBollerslevDobrevJumpMetrics {
        isolated_jump_variation: jv,
        sequential_jump_test_z_stat: z_stat,
        diffusive_standardization_vol: diff_vol,
        jump_variation_share: j_share,
    }
}

/// Input specification for the Huang & Tauchen (2005) relative jump contribution
/// and log-scale $z_{\text{TP}}$ jump test statistic (`evaluate_huang_tauchen_relative_jump_contribution_z_statistic`).
///
/// Reference: Huang, X., & Tauchen, G. (2005), "The relative contribution of jumps to
/// total price variance," *Journal of Financial Econometrics* 3(4), 456–499.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuangTauchenJumpContributionSpec<S: Real> {
    /// Realized Variance $RV_t > 0$ (e.g., `0.00028`).
    pub realized_variance: S,
    /// Realized Bipower Variation $BV_t > 0$ (e.g., `0.00021`).
    pub bipower_variation: S,
    /// Realized Tripower Quarticity $TP_t > 0$ (e.g., `0.000000065`).
    pub tripower_quarticity: S,
    /// Intraday sampling count, at least three for tripower quarticity (e.g., `78.0`).
    pub intraday_sampling_count: S,
}

/// Output metrics for [`evaluate_huang_tauchen_relative_jump_contribution_z_statistic`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HuangTauchenJumpContributionMetrics<S: Real> {
    /// Relative jump contribution ratio $RJ_t = (RV_t - BV_t) / RV_t$.
    pub relative_jump_contribution: S,
    /// Huang–Tauchen maximum-adjusted log-scale $z_{\text{TP},\log}$ jump test statistic.
    pub log_scale_z_tp_statistic: S,
    /// Smooth threshold weight $\Phi(z_{\text{TP},\log} - z_{0.99})$.
    pub jump_significance_probability: S,
    /// Positive relative contribution times the smooth threshold weight.
    pub significant_jump_variance_share: S,
}

/// Signed relative contribution and maximum-adjusted log statistic from
/// Huang & Tauchen (2005), eq. (7). The additional smooth weight is a
/// reporting convention, separate from the one-sided test.
#[inline]
pub fn evaluate_huang_tauchen_relative_jump_contribution_z_statistic<S: Real>(
    spec: &HuangTauchenJumpContributionSpec<S>,
) -> HuangTauchenJumpContributionMetrics<S> {
    let rv = nonnegative(spec.realized_variance);
    let bv = nonnegative(spec.bipower_variation);
    let rj = relative_jump(rv, bv);
    let z_log = if rv.val() > 0. && bv.val() > 0. {
        jump_z(
            log_ratio(rv, bv),
            bv,
            spec.tripower_quarticity,
            spec.intraday_sampling_count,
            BIPOWER_DIFFERENCE_VARIANCE,
        )
    } else {
        S::from_f64(f64::NAN)
    };
    let p_sig = (z_log - ql_math::inv_norm_cdf_f64(0.99)).norm_cdf();
    let sig_share = positive_part(rj) * p_sig;

    HuangTauchenJumpContributionMetrics {
        relative_jump_contribution: rj,
        log_scale_z_tp_statistic: z_log,
        jump_significance_probability: p_sig,
        significant_jump_variance_share: sig_share,
    }
}

/// Barndorff-Nielsen, Shephard & Winkel (2006). The normalized multipower
/// statistic has total power two and targets integrated variance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardWinkelMpvConfig<S> {
    /// Integrated diffusive variance $\int_0^T \sigma_s^2 ds$ (e.g., 0.032).
    pub integrated_diffusive_variance: S,
    /// Integrated quarticity $\int_0^T \sigma_s^4 ds$ (e.g., 0.0014).
    pub integrated_quarticity: S,
    /// Jump activity index in `[0, 2)`, including zero for finite activity.
    pub blumenthal_getoor_jump_index: S,
    /// Maximum adjacent power order $\max(r_1, \dots, r_m) \in (0, 1)$ (e.g., 0.50).
    pub max_adjacent_power_order: S,
    /// Intraday sampling frequency $M$ (e.g., 78.0).
    pub intraday_sampling_frequency: S,
}

/// Output report for [`evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardWinkelMpvReport<S> {
    /// Probability limit of normalized multipower variation. No observed returns are supplied.
    pub realized_multipower_variation: S,
    /// NaN. The activity index does not determine a finite-sample jump bias.
    pub finite_sample_jump_activity_bias: S,
    /// NaN. The variance depends on the entire vector of powers and their ordering.
    pub asymptotic_mpv_clt_variance: S,
    /// Upper bound max r − β/(2−β) on the lower-power CLT margin.
    pub clt_robustness_margin: S,
}

/// Theorem 1(ii) gives consistency for β < 2 and max r < 2. The sufficient
/// CLT condition in (iv) also requires β < 1 and β/(2−β) < min r ≤ max r < 1.
/// A nonpositive margin rules out that sufficient condition. A positive
/// margin alone cannot certify it.
#[inline]
pub fn evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation<S: Real>(
    cfg: &BarndorffNielsenShephardWinkelMpvConfig<S>,
) -> BarndorffNielsenShephardWinkelMpvReport<S> {
    let beta = cfg.blumenthal_getoor_jump_index;
    let beta = observed(beta, (0.0..2.0).contains(&beta.val()));
    let r = cfg.max_adjacent_power_order;
    let r = observed(r, r.val() > 0. && r.val() < 1.);
    let bound = r - beta / (S::from_f64(2.) - beta);
    BarndorffNielsenShephardWinkelMpvReport {
        realized_multipower_variation: observed(
            nonnegative(cfg.integrated_diffusive_variance),
            beta.val() >= 0. && r.val() > 0.,
        ),
        finite_sample_jump_activity_bias: S::from_f64(f64::NAN),
        asymptotic_mpv_clt_variance: S::from_f64(f64::NAN),
        clt_robustness_margin: bound,
    }
}

/// Veraart (2010), tripower inference for jump quadratic variation on a unit horizon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeraartJumpPartInferenceConfig<S> {
    /// Total realized variance $RV_n$ (e.g., 0.046).
    pub total_realized_variance: S,
    /// Normalized tripower estimate of IV, with three powers of 2/3.
    pub multipower_continuous_variation: S,
    /// Diffusive integrated quarticity $\widehat{IQ}_n = \int_0^T \sigma_s^4 ds$ (e.g., 0.0014).
    pub diffusive_integrated_quarticity: S,
    /// Twice the sum of squared jumps times their local spot variances.
    pub jump_modulated_quarticity: S,
    /// Intraday observation count $n$ (e.g., 78.0).
    pub intraday_observation_count: S,
}

/// Output report for [`evaluate_veraart_realized_multipower_variation_stochastic_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VeraartJumpPartInferenceReport<S> {
    /// Estimated quadratic jump variation $\widehat{JV}_n = RV_n - \widehat{IV}_n$.
    pub estimated_jump_quadratic_variation: S,
    /// Asymptotic standard error of $\widehat{JV}_n$ under non-zero jumps ($V_{\text{diff}} + V_{\text{jump}}$).
    pub veraart_jump_variation_std_error: S,
    /// Studentized Veraart jump-size test statistic $T_{\text{Veraart}}$.
    pub studentized_jump_part_statistic: S,
    /// Variance relative to the no-jump variance, equal to one without jumps.
    pub jump_presence_variance_inflation_ratio: S,
}

/// Veraart (2010), Corollaries 4.2–4.3 of the working paper, I = 3.
/// Assume no common jumps of price and volatility and jump activity below 4/5.
/// The jump variance is four times the sum of squared jumps times spot variance.
#[inline]
pub fn evaluate_veraart_realized_multipower_variation_stochastic_volatility<S: Real>(
    cfg: &VeraartJumpPartInferenceConfig<S>,
) -> VeraartJumpPartInferenceReport<S> {
    let jv =
        nonnegative(cfg.total_realized_variance) - nonnegative(cfg.multipower_continuous_variation);
    // Let a = μ(4/3)/μ(2/3)². The RV minus tripower coefficient is a³ + 2a² + 2a − 7.
    let (se, diff, jump) = jump_contrast_scale(
        cfg.diffusive_integrated_quarticity,
        cfg.jump_modulated_quarticity,
        cfg.intraday_observation_count,
        1.061_310_332_834_729_5,
        2.,
    );
    VeraartJumpPartInferenceReport {
        estimated_jump_quadratic_variation: jv,
        veraart_jump_variation_std_error: se,
        studentized_jump_part_statistic: jv / positive(se),
        jump_presence_variance_inflation_ratio: (diff + jump) / positive(diff),
    }
}

/// Lee & Hannig (2010), "Detecting jumps from Lévy jump diffusion processes",
/// Journal of Financial Economics 96(2), 271–290.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeeHannigSmallJumpTestSpec<S: Real> {
    /// Standardized intradaily return magnitude $|r_{t,i}| / (\hat{\sigma}_{t,i} \Delta_n^{1/2})$.
    pub standardized_intraday_return: S,
    /// Local volatility used to standardize the return. Eq. (4) uses truncated quadratic variation.
    pub local_bipower_volatility: S,
    /// Blumenthal–Getoor Lévy small-jump activity index $\beta_{\text{BG}} \in (0, 2)$.
    pub levy_activity_index_beta: S,
    /// Intraday sampling frequency $M$ (observations per day).
    pub intraday_observations_count: S,
    /// Extreme-value Gumbel significance threshold multiplier $c_\alpha > 0$.
    pub gumbel_threshold_multiplier: S,
}

/// Output metrics for [`evaluate_lee_hannig_infinite_activity_levy_small_jump_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeeHannigSmallJumpTestMetrics<S: Real> {
    /// Gumbel-centered Lee–Hannig jump test statistic $Z_{\text{LH}}$.
    pub gumbel_centered_jump_statistic: S,
    /// NaN. Small-jump identification needs a sample of standardized returns.
    pub infinite_activity_small_jump_share: S,
    /// Positive exceedance over the Gumbel cutoff, in standardized units.
    pub large_jump_exceedance_score: S,
    /// NaN. The activity index alone does not determine small-jump variance.
    pub jump_decomposed_spot_variance: S,
}

/// Lee & Hannig (2010), Proposition 2, eqs. (9)–(10). The large-jump
/// rule uses the absolute maximum. The separate small-jump QQ test
/// requires order statistics of a collection of returns.
#[inline]
pub fn evaluate_lee_hannig_infinite_activity_levy_small_jump_test<S: Real>(
    spec: &LeeHannigSmallJumpTestSpec<S>,
) -> LeeHannigSmallJumpTestMetrics<S> {
    let ratio = nonnegative(spec.standardized_intraday_return);
    let n = spec.intraday_observations_count;
    let (center, root) = gumbel_location_and_inverse_scale(observed(n, n.val() > 1.));
    let z = (ratio - center) * root;
    LeeHannigSmallJumpTestMetrics {
        gumbel_centered_jump_statistic: z,
        infinite_activity_small_jump_share: S::from_f64(f64::NAN),
        large_jump_exceedance_score: positive_part(z - positive(spec.gumbel_threshold_multiplier)),
        jump_decomposed_spot_variance: S::from_f64(f64::NAN),
    }
}

/// Single-period realized summaries for Todorov (2009), sections 2.1–2.2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovCharacteristicJumpStochVolSpec<S: Real> {
    /// Realized quadratic variation $RV_t > 0$.
    pub realized_quadratic_variation: S,
    /// Normalized bipower estimate of integrated variance. It can exceed RV in finite samples.
    pub realized_bipower_variation: S,
    /// Realized tripower quarticity $TPQ_t > 0$.
    pub realized_tripower_quarticity: S,
    /// Empirical characteristic function transform frequency $u_{\text{ECF}} > 0$.
    pub characteristic_transform_frequency: S,
    /// Autocorrelation of diffusive spot variance $\rho_V \in (0, 1)$.
    pub diffusive_variance_autocorrelation: S,
}

/// Output metrics for [`evaluate_todorov_multipower_characteristic_jump_stochastic_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TodorovCharacteristicJumpStochVolMetrics<S: Real> {
    /// Semiparametric jump-robust integrated variance estimate $\hat{IV}_t$.
    pub jump_robust_integrated_variance: S,
    /// Positive RV minus BV, a realized jump variation estimate over the observation period.
    pub filtered_jump_variation_intensity: S,
    /// NaN. Estimating volatility of volatility requires an identified dynamic model.
    pub estimated_vol_of_vol_parameter: S,
    /// NaN. The GMM moment covariance cannot be estimated from this summary.
    pub gmm_characteristic_efficiency_score: S,
}

/// Todorov (2009) uses RV and BV as proxies for quadratic and integrated
/// variation. Estimating model parameters by GMM also requires a time series
/// of realized moments, lags and identifying restrictions.
#[inline]
pub fn evaluate_todorov_multipower_characteristic_jump_stochastic_vol<S: Real>(
    spec: &TodorovCharacteristicJumpStochVolSpec<S>,
) -> TodorovCharacteristicJumpStochVolMetrics<S> {
    let rv = nonnegative(spec.realized_quadratic_variation);
    let bv = nonnegative(spec.realized_bipower_variation);
    TodorovCharacteristicJumpStochVolMetrics {
        jump_robust_integrated_variance: bv,
        filtered_jump_variation_intensity: positive_part(rv - bv),
        estimated_vol_of_vol_parameter: S::from_f64(f64::NAN),
        gmm_characteristic_efficiency_score: S::from_f64(f64::NAN),
    }
}

/// Input specification for the Barndorff-Nielsen & Shephard (2002) realized volatility error
/// mixed-normal CLT and state-space integrated variance filtering model
/// (`evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardRvErrorCltSpec<S: Real> {
    /// Observed realized variance $\mathrm{RV}_M = \sum_{j=1}^M r_j^2 > 0$.
    pub realized_variance: S,
    /// Observed realized fourth-power variation $\sum_{j=1}^M r_j^4 > 0$.
    pub realized_fourth_power_sum: S,
    /// Number of intraday high-frequency intervals ($M \ge 10$).
    pub intraday_intervals_m: S,
    /// Prior state-space variance of true integrated variance ($\Sigma_{\text{IV}} > 0$).
    pub prior_integrated_variance_uncertainty: S,
    /// Prior mean of integrated variance ($\mu_{\text{IV}} > 0$).
    pub prior_integrated_variance_mean: S,
}

/// Output metrics for [`evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenShephardRvErrorCltMetrics<S: Real> {
    /// Realized quarticity estimator $\widehat{\mathrm{IQ}}_M = \frac{M}{3} \sum_{j=1}^M r_j^4$.
    pub realized_quarticity_estimate: S,
    /// Asymptotic standard error of $\mathrm{RV}_M - \mathrm{IV}$: $\sqrt{2 \widehat{\mathrm{IQ}}_M / M}$.
    pub rv_measurement_std_error: S,
    /// Variance-stabilized log-RV asymptotic standard error $\sqrt{2 \widehat{\mathrm{IQ}}_M / (M \cdot \mathrm{RV}_M^2)}$.
    pub log_rv_asymptotic_std_error: S,
    /// One-step scalar Kalman estimate using the realized measurement variance.
    pub filtered_integrated_variance: S,
}

/// Evaluates the Barndorff-Nielsen & Shephard (2002) realized volatility error mixed-normal CLT
/// and state-space signal extraction (*JRSS Series B* 64(2), 253-280).
#[inline]
pub fn evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt<S: Real>(
    spec: &BarndorffNielsenShephardRvErrorCltSpec<S>,
) -> BarndorffNielsenShephardRvErrorCltMetrics<S> {
    let rv = spec
        .realized_variance
        .max_val(S::from_f64(f64::MIN_POSITIVE));
    let sum_r4 = spec.realized_fourth_power_sum.max_val(S::zero());
    let m = spec.intraday_intervals_m.max_val(S::from_f64(10.));
    let var_prior = spec
        .prior_integrated_variance_uncertainty
        .max_val(S::zero());
    let mu_prior = spec.prior_integrated_variance_mean.max_val(S::zero());

    let realized_quarticity_estimate = (m / 3.) * sum_r4;
    // The grid count cancels in 2 IQ/M when IQ = (M/3) sum r_i^4.
    let meas_var = sum_r4 * (2. / 3.);
    let rv_measurement_std_error = if meas_var.val() > 0. {
        meas_var.sqrt()
    } else {
        S::zero()
    };
    let log_rv_asymptotic_std_error = rv_measurement_std_error / rv;
    // Anchor the scalar Kalman update at the more precise observation.
    // The correction then carries at most half the innovation.
    let (center, residual, small, large) = if meas_var.val() < var_prior.val() {
        (rv, mu_prior - rv, meas_var, var_prior)
    } else {
        (mu_prior, rv - mu_prior, var_prior, meas_var)
    };
    let filtered_integrated_variance = if large.val() > 0. {
        center + mul_ratio(residual, small, large) / (S::one() + small / large)
    } else {
        center
    };

    BarndorffNielsenShephardRvErrorCltMetrics {
        realized_quarticity_estimate,
        rv_measurement_std_error,
        log_rv_asymptotic_std_error,
        filtered_integrated_variance,
    }
}

/// Realized variance and quarticity on one observation horizon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BnsQuarticitySpec<S: Real = f64> {
    pub realized_variance: S,
    pub realized_quarticity: S,
    pub intervals: S,
    pub noise_variance: S,
    pub kernel_bandwidth: S,
    pub drift: S,
}

impl<S: Real> BnsQuarticitySpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.realized_variance,
            self.realized_quarticity,
            self.intervals,
            self.noise_variance,
            self.kernel_bandwidth,
            self.drift,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        if self.intervals.val() <= 0.
            || self.realized_variance.val() < 0.
            || self.realized_quarticity.val() < 0.
            || self.noise_variance.val() < 0.
            || self.kernel_bandwidth.val() < 0.
        {
            return Err("invalid realized variation inputs");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BnsQuarticityMetrics<S: Real = f64> {
    /// Realized variance after the workspace's noise and drift adjustments.
    pub bias_corrected_variance: S,
    pub measurement_error: S,
    /// BNS standard error in variance units, independent of those adjustments.
    pub asymptotic_se: S,
    pub drift_adjustment: S,
}

#[inline]
pub fn evaluate_bns_quarticity<S: Real>(spec: &BnsQuarticitySpec<S>) -> BnsQuarticityMetrics<S> {
    let measurement_error = spec.noise_variance * spec.kernel_bandwidth;
    let drift_adjustment = spec.drift * 0.01;
    BnsQuarticityMetrics {
        bias_corrected_variance: spec.realized_variance - measurement_error + drift_adjustment,
        measurement_error,
        asymptotic_se: bns_standard_error(spec.realized_quarticity, spec.intervals),
        drift_adjustment,
    }
}
