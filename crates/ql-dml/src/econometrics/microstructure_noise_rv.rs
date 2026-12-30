//! Noise-robust high-frequency realized volatility estimators, realized kernels, pre-averaging, QMLE, and spectral methods.

use ql_ad::Real;
use ql_math::ou_moments::{decay_moment2, decay_ratio, lift_maclaurin, log_ratio};

fn valid<T: Real>(x: T, condition: bool) -> T {
    if condition && x.all_lanes_finite() {
        x
    } else {
        T::from_f64(f64::NAN)
    }
}

fn positive<T: Real>(x: T) -> T {
    valid(x, x.val() > 0.)
}

fn nonnegative<T: Real>(x: T) -> T {
    valid(x, x.val() >= 0.)
}

fn positive_part<T: Real>(x: T) -> T {
    if x.val() < 0. { T::zero() } else { x }
}

fn annualized_volatility<T: Real>(daily_variance: T) -> T {
    if daily_variance.val() == 0. {
        T::zero()
    } else {
        daily_variance.sqrt() * 252_f64.sqrt()
    }
}

// Zhang, Mykland & Aït-Sahalia (2005), equations (55) and (64).
// Two-scale estimates also supply pilots for the kernel and multiscale errors.
struct TwoScaleEstimate<T> {
    n: T,
    k: T,
    n_bar: T,
    noise: T,
    variance: T,
    annualized_volatility: T,
}

fn two_scale_estimate<T: Real>(fast: T, slow: T, n: T, k: T) -> TwoScaleEstimate<T> {
    let n = n.max_val(T::from_f64(100.));
    let k = k.max_val(T::from_f64(2.)).min_val(n * 0.5);
    two_scale_pilot(fast, slow, n, k)
}

fn two_scale_pilot<T: Real>(fast: T, slow: T, n: T, k: T) -> TwoScaleEstimate<T> {
    let n = valid(n, n.val() > 1.);
    let k = valid(k, k.val() > 1. && k.val() <= n.val());
    let n_bar = (n - k + 1.) / k;
    let ratio = n_bar / n;
    let noise = positive_part(fast - slow) / ((n - n_bar) * 2.);
    let variance = positive_part((slow - ratio * fast) / (T::one() - ratio));
    let annualized_volatility = annualized_volatility(variance);
    TwoScaleEstimate {
        n,
        k,
        n_bar,
        noise,
        variance,
        annualized_volatility,
    }
}

/// Two-scale realized variance and optimal grid count for one trading day.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaMyklandZhangTwoScalesRvSpec<T: Real> {
    /// Full-grid tick-by-tick realized variance $[Y, Y]_T^{(\text{all})} > 0$.
    pub full_grid_realized_variance_rv_all: T,
    /// Subsampled average realized variance $[Y, Y]_T^{(\text{avg})} > 0$.
    pub subsampled_average_rv_avg: T,
    /// Total intraday tick sample size $n > 100$.
    pub total_intraday_ticks_n: T,
    /// Number of subsampling grids $2 \le K \le n/2$.
    pub subsampling_grids_k: T,
    /// Integrated quarticity proxy $\widehat{IQ}_T > 0$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_ait_sahalia_mykland_zhang_two_scales_rv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaMyklandZhangTwoScalesRvAnalytics<T: Real> {
    /// Small-sample noise estimate (full RV − subsampled RV) / (2(n − n̄)).
    pub microstructure_noise_variance: T,
    /// Aït-Sahalia–Mykland–Zhang small-sample bias-adjusted Two-Scales Realized Variance $\widehat{\langle X, X \rangle}_T^{(\text{TSRV})}$.
    pub bias_adjusted_two_scales_rv: T,
    /// Theoretical MSE-optimal subsampling grid count $K^* = c^* n^{2/3}$.
    pub optimal_subsampling_grids_k_star: T,
    /// Annualized Two-Scales Realized Volatility $\sqrt{252 \cdot \widehat{\langle X, X \rangle}_T^{(\text{TSRV})}}$.
    pub annualized_tsrv_volatility: T,
}

/// Zhang, Mykland & Aït-Sahalia (2005, JASA), equations (63)–(65).
/// The adjusted variance and estimated noise variance are truncated at zero.
/// Quarticity determines the optimal grid, independently of the point estimate.
#[inline(always)]
pub fn evaluate_ait_sahalia_mykland_zhang_two_scales_rv<T: Real>(
    spec: &AitSahaliaMyklandZhangTwoScalesRvSpec<T>,
) -> AitSahaliaMyklandZhangTwoScalesRvAnalytics<T> {
    let fast = spec.full_grid_realized_variance_rv_all.max_val(T::zero());
    let slow = spec.subsampled_average_rv_avg.max_val(T::zero());
    let estimate = two_scale_estimate(
        fast,
        slow,
        spec.total_intraday_ticks_n,
        spec.subsampling_grids_k,
    );
    let noise = estimate.noise;
    let k_star = if noise.val() > 0. {
        let iq = spec
            .integrated_quarticity_iq
            .max_val(T::from_f64(f64::MIN_POSITIVE));
        (((noise * estimate.n).ln() * 2. - iq.ln() + 12_f64.ln()) / 3.).exp()
    } else {
        T::zero()
    };
    AitSahaliaMyklandZhangTwoScalesRvAnalytics {
        microstructure_noise_variance: noise,
        bias_adjusted_two_scales_rv: estimate.variance,
        optimal_subsampling_grids_k_star: k_star,
        annualized_tsrv_volatility: estimate.annualized_volatility,
    }
}

/// Lag sums and bandwidth for a two-lag approximation to the nonnegative
/// Parzen realized kernel of Barndorff-Nielsen, Hansen, Lunde & Shephard (2011).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenHansenLundeShephardRealizedKernelSpec<T: Real> {
    /// Lag-0 realized autocovariance $\gamma_0 = \sum_{i=1}^n r_i^2 > 0$.
    pub lag0_realized_variance_gamma0: T,
    /// Lag-1 realized autocovariance $\gamma_1 = \sum_{i=2}^n r_i r_{i-1}$ (typically negative due to bid-ask bounce).
    pub lag1_realized_autocovariance_gamma1: T,
    /// Lag-2 realized autocovariance $\gamma_2 = \sum_{i=3}^n r_i r_{i-2}$.
    pub lag2_realized_autocovariance_gamma2: T,
    /// Parzen kernel bandwidth parameter $H \ge 0$.
    pub parzen_kernel_bandwidth_h: T,
    /// Total intraday tick count $n > 100$.
    pub intraday_sample_size_n: T,
    /// Integrated quarticity estimate $\widehat{IQ}_T > 0$ for optimal bandwidth $H^* = c^* \xi^{4/5} n^{3/5}$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenHansenLundeShephardRealizedKernelAnalytics<T: Real> {
    /// Nonnegative variance estimate using the two supplied lags.
    pub parzen_realized_kernel_variance: T,
    /// Noise-to-signal ratio $\hat{\xi}^2 = \hat{\omega}^2 / \sqrt{T \cdot \widehat{IQ}_T}$.
    pub microstructure_noise_to_signal_xi2: T,
    /// Asymptotic MSE-optimal bandwidth $H^* = (144 \hat{\xi}^4 n^3 / \int_0^1 k^2)^{1/5}$.
    pub optimal_parzen_bandwidth_h_star: T,
    /// Annualized Parzen Realized Kernel volatility $\sqrt{252 \cdot RK_T}$.
    pub annualized_realized_kernel_volatility: T,
}

fn parzen_weight<T: Real>(x: T) -> T {
    if x.val() <= 0.5 {
        T::one() - x * x * (T::one() - x) * 6.
    } else if x.val() >= 1. {
        T::zero()
    } else {
        let y = T::one() - x;
        y * y * y * 2.
    }
}

// Integral of the squared Parzen kernel over [0,1].
const PARZEN_L2: f64 = 151. / 560.;

fn parzen_bandwidth<T: Real>(xi2: T, n: T) -> T {
    if xi2.val() == 0. {
        T::zero()
    } else {
        (xi2.ln() * 0.4 + n.ln() * 0.6).exp() * (144. / PARZEN_L2).powf(0.2)
    }
}

/// Parzen kernel on a trading day. Lags beyond two are assumed zero.
/// The lag-one sum has n−1 products, each with expectation −ω² under
/// independent level noise. Estimated variance and noise are constrained
/// to be nonnegative.
pub fn evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel<T: Real>(
    spec: &BarndorffNielsenHansenLundeShephardRealizedKernelSpec<T>,
) -> BarndorffNielsenHansenLundeShephardRealizedKernelAnalytics<T> {
    let g0 = nonnegative(spec.lag0_realized_variance_gamma0);
    let g1 = spec.lag1_realized_autocovariance_gamma1;
    let g2 = spec.lag2_realized_autocovariance_gamma2;
    let h = nonnegative(spec.parzen_kernel_bandwidth_h);
    let n = valid(
        spec.intraday_sample_size_n,
        spec.intraday_sample_size_n.val() > 1.,
    );
    let iq = positive(spec.integrated_quarticity_iq);

    let step = T::one() / (h + 1.);
    let k1 = parzen_weight(step);
    let k2 = parzen_weight(step * 2.);
    let omega2 = positive_part(-g1) / (n - 1.);
    let xi2 = omega2 / iq.sqrt();
    let h_star = parzen_bandwidth(xi2, n);
    let rk_var = positive_part(g0 + k1 * g1 * 2. + k2 * g2 * 2.);
    let ann_vol = annualized_volatility(rk_var);

    BarndorffNielsenHansenLundeShephardRealizedKernelAnalytics {
        parzen_realized_kernel_variance: rk_var,
        microstructure_noise_to_signal_xi2: xi2,
        optimal_parzen_bandwidth_h_star: h_star,
        annualized_realized_kernel_volatility: ann_vol,
    }
}

/// Input specification for the Jacod, Li, Mykland, Podolskij & Vetter (2009,
/// *Stochastic Processes and their Applications* 119(7), 2249–2276,
/// "Microstructure Noise in the Continuous Case: The Pre-Averaging Approach")
/// Pre-Averaged Realized Variance and $n^{-1/4}$ Asymptotic Variance Estimator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodLiMyklandPodolskijVetterPreaveragingSpec<T: Real> {
    /// High-frequency observation count $n > 100$.
    pub observation_count_n: T,
    /// Pre-averaging window tuning constant $\theta > 0$ where $k_n = \theta\sqrt{n}$.
    pub preaveraging_window_theta: T,
    /// Sum of squared pre-averaged returns over the n−k+2 available windows of k−1 returns.
    pub sum_squared_preaveraged_returns_sbar: T,
    /// Microstructure noise variance $\omega^2 > 0$.
    pub microstructure_noise_variance_omega2: T,
    /// Integrated quarticity proxy $IQ = \int_0^1 \sigma_s^4\,ds > 0$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodLiMyklandPodolskijVetterPreaveragingAnalytics<T: Real> {
    /// Bias-corrected JLMPV pre-averaging realized variance $\hat{C}_n^{\text{JLMPV}}$.
    pub preaveraged_realized_variance: T,
    /// Microstructure noise bias subtraction term $\frac{\psi_1}{\theta^2 \psi_2}\omega^2 = \frac{12}{\theta^2}\omega^2$.
    pub noise_bias_correction_term: T,
    /// Asymptotic variance $\Sigma_n^{\text{JLMPV}}(\theta)$ of $n^{1/4}(\hat{C}_n^{\text{JLMPV}} - IV)$.
    pub asymptotic_quarticity_variance: T,
    /// Finite-sample $n^{-1/4}$ standard error $\text{SE}_n^{\text{JLMPV}} = n^{-1/4}\sqrt{\Sigma_n^{\text{JLMPV}}(\theta)}$.
    pub preaveraging_standard_error: T,
}

// Hautsch and Podolskij (2013), triangular g(u) = min(u, 1−u).
// The three coefficients are 4/ψ₂² times Φ₂₂, 2Φ₁₂ and Φ₁₁.
const TENT_IQ: f64 = 151. / 140.;
const TENT_CROSS: f64 = 12.;
const TENT_NOISE: f64 = 96.;

fn preaveraging_variance<T: Real>(iv: T, iq: T, noise: T, theta: T) -> T {
    let v = noise / theta;
    theta * iq * TENT_IQ + iv * v * TENT_CROSS + v * v / theta * TENT_NOISE
}

fn quarter_rate_se<T: Real>(variance: T, n: T) -> T {
    if variance.val() == 0. {
        T::zero()
    } else {
        variance.sqrt() / n.sqrt().sqrt()
    }
}

/// Pre-averaging with a triangular weight over one trading day. Use
/// k = θ√n continuously in the finite-window adjustment. The estimate
/// is truncated at zero. Quarticity enters only the error calculation.
pub fn evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv<T: Real>(
    spec: &JacodLiMyklandPodolskijVetterPreaveragingSpec<T>,
) -> JacodLiMyklandPodolskijVetterPreaveragingAnalytics<T> {
    let n = positive(spec.observation_count_n);
    let theta = positive(spec.preaveraging_window_theta);
    let s_bar = nonnegative(spec.sum_squared_preaveraged_returns_sbar);
    let omega2 = nonnegative(spec.microstructure_noise_variance_omega2);
    let iq = nonnegative(spec.integrated_quarticity_iq);
    let k_n = theta * n.sqrt();
    let windows = valid(n - k_n + 2., k_n.val() >= 2. && k_n.val() <= n.val() + 1.);
    let raw_rv = (s_bar / k_n) * 12. * (n / windows);
    let bias_corr = (omega2 / theta) / theta * 12.;
    let c_hat = positive_part(raw_rv - bias_corr);
    let sigma_asympt = preaveraging_variance(c_hat, iq, omega2, theta);
    let se = quarter_rate_se(sigma_asympt, n);

    JacodLiMyklandPodolskijVetterPreaveragingAnalytics {
        preaveraged_realized_variance: c_hat,
        noise_bias_correction_term: bias_corr,
        asymptotic_quarticity_variance: sigma_asympt,
        preaveraging_standard_error: se,
    }
}

/// Specification for the Bandi & Russell (2006, *Journal of Financial
/// Economics* 79(3), 655–692; 2008, *Review of Economic Studies* 75(2),
/// 339–369) market microstructure noise variance and MSE-optimal realized
/// variance sampling frequency selector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandiRussellMicrostructureNoiseSamplingSpec<T: Real> {
    /// Ultra-high-frequency tick-by-tick realized variance $RV_{\text{tick}}$ (e.g., `0.00048`).
    pub tick_realized_variance: T,
    /// Number of ultra-high-frequency tick observations $n_{\text{tick}}$ (e.g., `4800.0`).
    pub tick_sample_count: T,
    /// Estimated integrated quarticity $\widehat{IQ}$ (e.g., `2.4e-8`).
    pub integrated_quarticity: T,
    /// Daily realized variance at the selected sparse grid (e.g., `0.00018`).
    pub sparse_realized_variance: T,
    /// Trading session duration $T_{\text{hours}}$ in hours (e.g., `6.5`).
    pub trading_session_hours: T,
}

/// Analytics returned by [`evaluate_bandi_russell_microstructure_noise_optimal_sampling`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandiRussellMicrostructureNoiseSamplingAnalytics<T: Real> {
    /// Microstructure noise variance estimate $\hat{\sigma}_\epsilon^2 = RV_{\text{tick}} / (2 n_{\text{tick}})$.
    pub microstructure_noise_variance: T,
    /// Unconstrained optimum $M^* = (\widehat{IQ}/(4\hat{\sigma}_\epsilon^4))^{1/3}$.
    pub optimal_intraday_sample_count: T,
    /// Optimal sampling interval $\Delta t^* = 3600 T_{\text{hours}} / M^*$ in seconds.
    pub optimal_sampling_interval_seconds: T,
    /// Bias-corrected annualized volatility at $M^*$: $\sqrt{252\,\widehat{RV}_{\text{BR}}}$.
    pub bias_corrected_annualized_vol: T,
}

/// Evaluates the Bandi & Russell (2006, 2008) microstructure noise variance
/// estimator and the continuous optimum for one session. Session hours
/// convert the interval to seconds. They do not rescale realized variance.
#[inline]
pub fn evaluate_bandi_russell_microstructure_noise_optimal_sampling<T: Real>(
    spec: &BandiRussellMicrostructureNoiseSamplingSpec<T>,
) -> BandiRussellMicrostructureNoiseSamplingAnalytics<T> {
    let rv_tick = nonnegative(spec.tick_realized_variance);
    let n_tick = positive(spec.tick_sample_count);
    let iq = positive(spec.integrated_quarticity);
    let rv_sparse = nonnegative(spec.sparse_realized_variance);
    let t_hrs = positive(spec.trading_session_hours);

    // Noise in returns has variance 2ω². Minimize (2Mω²)² + 2 IQ/M.
    let noise_var = (rv_tick / n_tick) * 0.5;
    let (m_star, bias) = if noise_var.val() == 0. {
        (T::from_f64(f64::INFINITY), T::zero())
    } else {
        let m = ((iq.ln() - (noise_var * 2.).ln() * 2.) / 3.).exp();
        (m, m * noise_var * 2.)
    };
    let dt_sec = t_hrs * 3600. / m_star;
    let ann_vol = annualized_volatility(positive_part(rv_sparse - bias));

    BandiRussellMicrostructureNoiseSamplingAnalytics {
        microstructure_noise_variance: noise_var,
        optimal_intraday_sample_count: m_star,
        optimal_sampling_interval_seconds: dt_sec,
        bias_corrected_annualized_vol: ann_vol,
    }
}

/// Specification for the Zhang, Mykland & Aït-Sahalia (2005, *Journal of the
/// American Statistical Association* 100(472), 1394–1411) Two-Scales
/// Realized Volatility (`TSRV`) estimator with small-sample adjustment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangMyklandAitSahaliaTwoScalesRvSpec<T: Real> {
    /// Subsampled average slow-scale realized variance $[Y, Y]^{\text{(avg)}}$ across $K$ grids (e.g., `0.00021`).
    pub subsampled_average_rv: T,
    /// All-tick fast-scale realized variance $[Y, Y]^{\text{(all)}}$ (e.g., `0.00054`).
    pub all_tick_fast_rv: T,
    /// Total high-frequency tick count $n \ge 100$ (e.g., `5400.0`).
    pub total_tick_count: T,
    /// Subsampling grid count $2 \le K \le n/2$, typically $K \sim c n^{2/3}$.
    pub subsampling_grid_count: T,
    /// Integrated quarticity estimate $\widehat{IQ}$ for asymptotic variance (e.g., `2.8e-8`).
    pub integrated_quarticity: T,
}

/// Analytics returned by [`evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangMyklandAitSahaliaTwoScalesRvAnalytics<T: Real> {
    /// Average subsample size $\bar{n} = (n - K + 1) / K$.
    pub average_grid_sample_size: T,
    /// Small-sample-adjusted Two-Scales Realized Variance $\widehat{\langle X, X \rangle}^{\text{TSRV}}$.
    pub adjusted_tsrv_variance: T,
    /// Annualized TSRV volatility $\sqrt{252\,\widehat{\langle X, X \rangle}^{\text{TSRV}}}$.
    pub annualized_tsrv_volatility: T,
    /// $n^{-1/6}$-rate asymptotic standard error of the TSRV estimator.
    pub asymptotic_standard_error: T,
}

/// Evaluates the Zhang, Mykland & Aït-Sahalia (2005) small-sample-adjusted
/// Two-Scales Realized Variance (`TSRV`) estimator and its $n^{-1/6}$
/// asymptotic standard error. The reported variance is truncated at zero.
/// Quarticity enters only the error estimate.
#[inline(always)]
pub fn evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance<T: Real>(
    spec: &ZhangMyklandAitSahaliaTwoScalesRvSpec<T>,
) -> ZhangMyklandAitSahaliaTwoScalesRvAnalytics<T> {
    let fast = spec.all_tick_fast_rv.max_val(T::zero());
    let slow = spec.subsampled_average_rv.max_val(T::zero());
    let estimate = two_scale_estimate(
        fast,
        slow,
        spec.total_tick_count,
        spec.subsampling_grid_count,
    );
    let iq = spec.integrated_quarticity.max_val(T::zero());
    // Equations (54), (58) and (59) with a² = fast/(2n) and K = c n^(2/3).
    // The noise variance term 8n a⁴/K² simplifies to 2(fast/K)²/n.
    let fast_per_grid = fast / estimate.k;
    let variance = fast_per_grid * fast_per_grid * (T::from_f64(2.) / estimate.n)
        + iq * (estimate.k / estimate.n) * (4. / 3.);
    let se = if variance.val() > 0. {
        variance.sqrt()
    } else {
        T::zero()
    };
    ZhangMyklandAitSahaliaTwoScalesRvAnalytics {
        average_grid_sample_size: estimate.n_bar,
        adjusted_tsrv_variance: estimate.variance,
        annualized_tsrv_volatility: estimate.annualized_volatility,
        asymptotic_standard_error: se,
    }
}

/// Specification for the Mykland & Zhang (2009, *Econometrica* 77(5),
/// 1403–1445) block-local constant-volatility martingale measure change and
/// asymptotic variance correction for high-frequency spot volatility powers
/// $\int_0^T \sigma_t^p\,dt$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangBlockLocalVolSpec<T: Real> {
    /// Average block-estimated spot variance $\hat{\sigma}_B^2$ (e.g., `0.038`).
    pub block_spot_variance_mean: T,
    /// Retained for compatibility. The block power has zero measure-change shift.
    pub volatility_of_volatility: T,
    /// Block size $M$ in high-frequency ticks (e.g., `25.0`).
    pub block_tick_count_m: T,
    /// Total daily observation count $n$ (e.g., `1500.0`).
    pub total_sample_size_n: T,
    /// Power functional exponent $p \ge 1$ for $\int_0^T \sigma_t^p\,dt$ (e.g., `3.0`).
    pub volatility_power_p: T,
}

/// Analytics returned by [`evaluate_mykland_zhang_block_local_spot_volatility_inference`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangBlockLocalVolAnalytics<T: Real> {
    /// Bias-corrected power for a representative block over a unit horizon.
    pub bias_corrected_volatility_power: T,
    /// Relative asymptotic variance against the large-block bound.
    pub block_efficiency_loss_factor: T,
    /// Leading measure-change shift, zero for this even functional.
    pub girsanov_edge_effect_correction: T,
    /// Asymptotic standard error of the block-local estimator.
    pub asymptotic_block_standard_error: T,
}

// 2(x−log(1+x))/x² including its regular limit.
fn normalized_log_gap<T: Real>(x: T) -> T {
    if x.val() <= 0.125 {
        const COEFFICIENTS: [f64; 24] = {
            let mut c = [0.; 24];
            let mut i = 0;
            while i < c.len() {
                c[i] = 2. / (i + 2) as f64;
                i += 1;
            }
            c
        };
        lift_maclaurin(-x, &COEFFICIENTS)
    } else {
        (T::one() - log_ratio(x)) * 2. / x
    }
}

// log E[(χ²(2z)/(2z))^d]. Shift small z by the Gamma recurrence,
// then difference Stirling series (DLMF 5.11.1) before taking the limit.
fn block_log_moment<T: Real>(mut z: T, d: T) -> T {
    let mut shift = T::zero();
    while z.val() < 12. {
        shift = shift + d * (T::one() / z).ln_1p() - (d / z).ln_1p();
        z = z + 1.;
    }
    let correction = |a: T| {
        let inv = T::one() / a;
        let u = inv * inv;
        let series = [
            1. / 156.,
            -691. / 360360.,
            1. / 1188.,
            -1. / 1680.,
            1. / 1260.,
            -1. / 360.,
            1. / 12.,
        ];
        inv * series.into_iter().fold(T::zero(), |s, c| s * u + c)
    };
    let x = d / z;
    shift + (d - 0.5) * x.ln_1p() - d * 0.5 * x * normalized_log_gap(x)
        + (correction(z + d) - correction(z))
}

/// Mykland & Zhang (2009), equations (54)–(63). Use demeaned returns
/// and a representative block over one trading day. With only a mean
/// variance, nonlinear powers and their errors are homogeneous-block
/// plug-ins. A heterogeneous path would require individual block powers.
#[inline]
pub fn evaluate_mykland_zhang_block_local_spot_volatility_inference<T: Real>(
    spec: &MyklandZhangBlockLocalVolSpec<T>,
) -> MyklandZhangBlockLocalVolAnalytics<T> {
    let v = nonnegative(spec.block_spot_variance_mean);
    let m = valid(spec.block_tick_count_m, spec.block_tick_count_m.val() >= 2.);
    let n = valid(
        spec.total_sample_size_n,
        spec.total_sample_size_n.val() >= m.val(),
    );
    let p = valid(spec.volatility_power_p, spec.volatility_power_p.val() >= 1.);
    let z = (m - 1.) * 0.5;
    let log_c = block_log_moment(z, p * 0.5);
    let power = if v.val() == 0. {
        T::zero()
    } else {
        (v.ln() * (p * 0.5) - log_c).exp()
    };
    let rel_var = m * (block_log_moment(z, p) - log_c * 2.).exp_m1();

    MyklandZhangBlockLocalVolAnalytics {
        bias_corrected_volatility_power: power,
        block_efficiency_loss_factor: rel_var / (p * p * 0.5),
        girsanov_edge_effect_correction: T::zero(),
        asymptotic_block_standard_error: power * (rel_var / n).sqrt(),
    }
}

/// Configuration for Kalnina & Linton (2008) endogenous & diurnal measurement error TSRV estimator.
///
/// Reference: Kalnina, I., & Linton, O. (2008), "Estimating Quadratic Variation Consistently in the
/// Presence of Endogenous and Diurnal Measurement Error", *Journal of Econometrics* 147(1), 47–59.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalninaLintonEndogenousDiurnalNoiseTsrvConfig<T: Real> {
    /// Subsampled average RV on the configured central grid, K = 0.85 n^δ.
    pub subsampled_slow_grid_rv: T,
    /// Full high-frequency grid realized variance `[Y, Y]^{\text{all}}`.
    pub full_fast_grid_rv: T,
    /// Endogenous noise-return negative correlation parameter `\rho_e` (tick rounding / bid-ask bounce).
    pub endogenous_noise_correlation: T,
    /// Diurnal U-shaped noise variance heteroskedasticity factor `\omega_{\text{diurnal}}^2`.
    pub diurnal_noise_variance: T,
    /// Number of full-grid return intervals n.
    pub sample_size_n: T,
    /// Configured subgrid exponent, normally between 2/3 and 1.
    pub subgrid_exponent_delta: T,
}

/// Subgrid scale point for [`KalninaLintonEndogenousDiurnalNoiseTsrvReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalninaLintonSubgridScalePoint<T: Real> {
    /// Subgrid count `K_m`.
    pub subgrid_count_k: T,
    /// Conventional TSRV on the supplied central grid. Other grids give `NaN`.
    pub tsrv_estimate: T,
    /// Unavailable without endpoint returns (`NaN`).
    pub endogenous_bias_wedge: T,
}

/// Output report for [`evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalninaLintonEndogenousDiurnalNoiseTsrvReport<T: Real> {
    /// Unavailable (`NaN`). The tuning exponent alone does not determine the optimum.
    pub optimal_subgrid_count_k: T,
    /// Signed, unadjusted two-scale estimate on the supplied grid.
    pub standard_tsrv_estimate: T,
    /// Jittered TSRV, unavailable without endpoint returns (`NaN`).
    pub kalnina_linton_robust_tsrv: T,
    /// Unavailable without endpoint returns (`NaN`).
    pub endogenous_diurnal_bias_correction: T,
    /// 4-subgrid scale profile.
    pub scale_profile: [KalninaLintonSubgridScalePoint<T>; 4],
}

/// Kalnina & Linton (2008), equations (4)–(5). Jittered RV needs the
/// sums of squares in the first and last K−1 intervals. Aggregate return
/// correlation and diurnal variance cannot reconstruct these sums.
/// Retain the configured scales as diagnostics, with one observed slow RV.
#[inline]
pub fn evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv<T: Real>(
    cfg: &KalninaLintonEndogenousDiurnalNoiseTsrvConfig<T>,
) -> KalninaLintonEndogenousDiurnalNoiseTsrvReport<T> {
    let slow = nonnegative(cfg.subsampled_slow_grid_rv);
    let fast = nonnegative(cfg.full_fast_grid_rv);
    let n = positive(cfg.sample_size_n);
    let k = n.pow(cfg.subgrid_exponent_delta) * 0.85;
    let k = valid(k, k.val() > 1. && k.val() <= n.val());
    let standard_tsrv_estimate = slow - ((n - k + 1.) / k / n) * fast;
    let unavailable = T::from_f64(f64::NAN);
    let scale_profile = [0.6, 0.8, 1., 1.25].map(|scale| KalninaLintonSubgridScalePoint {
        subgrid_count_k: k * scale,
        tsrv_estimate: if scale == 1. {
            standard_tsrv_estimate
        } else {
            unavailable
        },
        endogenous_bias_wedge: unavailable,
    });

    KalninaLintonEndogenousDiurnalNoiseTsrvReport {
        optimal_subgrid_count_k: unavailable,
        standard_tsrv_estimate,
        kalnina_linton_robust_tsrv: unavailable,
        endogenous_diurnal_bias_correction: unavailable,
        scale_profile,
    }
}

// ---------------------------------------------------------------------------
// Aït-Sahalia & Xiu (2019) — Hausman Test for Market Microstructure Noise
// ---------------------------------------------------------------------------

/// Specification for the Aït-Sahalia & Xiu (2019, *Journal of Econometrics* 211,
/// 176–205) Hausman test comparing simple Realized Volatility (`RV`, efficient
/// under no noise, inconsistent under noise) against Quasi-Maximum Likelihood
/// (`QMLE`, consistent under noise).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaXiuHausmanNoiseSpec<S> {
    /// Simple realized variance `RV_n` (daily bps^2, e.g. 168.0).
    pub simple_realized_variance: S,
    /// Noise-robust QMLE integrated variance `IV_qmle` (daily bps^2, e.g. 114.0).
    pub qmle_integrated_variance: S,
    /// Estimated integrated quarticity `IQ_hat` (bps^4, e.g. 15_400.0).
    pub integrated_quarticity: S,
    /// Noise fourth moment, retained for compatibility. It does not enter the no-noise null.
    pub noise_fourth_moment: S,
    /// Intraday high-frequency sample size `n_obs` (e.g. 2_340.0).
    pub sample_size_n: S,
}

/// Output metrics for [`evaluate_ait_sahalia_xiu_hausman_noise_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaXiuHausmanNoiseMetrics<S> {
    /// Implied microstructure noise variance `a_hat^2 = (RV_n - IV_qmle) / (2 n_obs)` (bps^2).
    pub implied_noise_variance: S,
    /// Asymptotic Hausman variance difference `V_H` under the null of zero noise.
    pub hausman_asymptotic_variance: S,
    /// Signed z-statistic, positive when RV exceeds QMLE. Its square is the Hausman statistic.
    pub hausman_noise_z_statistic: S,
    /// Unidentified MSE weight (`NaN`). The joint error law under noise is unavailable.
    pub optimal_rv_shrinkage_weight: S,
}

/// Continuous-price Hausman test for one trading day (Aït-Sahalia & Xiu,
/// Eqs. 24–27). The no-noise covariance of (QMLE, RV), scaled by n/IQ,
/// has diagonal (6,2) and off-diagonal 2. Keep the signed noise estimate.
#[inline]
pub fn evaluate_ait_sahalia_xiu_hausman_noise_test<S: Real>(
    spec: &AitSahaliaXiuHausmanNoiseSpec<S>,
) -> AitSahaliaXiuHausmanNoiseMetrics<S> {
    let rv = nonnegative(spec.simple_realized_variance);
    let qmle = nonnegative(spec.qmle_integrated_variance);
    let iq = nonnegative(spec.integrated_quarticity);
    let n = positive(spec.sample_size_n);
    let wedge = rv - qmle;
    let implied_noise_variance = wedge * 0.5 / n;
    let hausman_asymptotic_variance = (iq / n) * 4.;
    let hausman_noise_z_statistic = if iq.val() > 0. {
        ql_math::scaled_math::mul_ratio(wedge, n.sqrt(), iq.sqrt()) * 0.5
    } else {
        S::from_f64(f64::NAN)
    };
    AitSahaliaXiuHausmanNoiseMetrics {
        implied_noise_variance,
        hausman_asymptotic_variance,
        hausman_noise_z_statistic,
        optimal_rv_shrinkage_weight: S::from_f64(f64::NAN),
    }
}

/// Specification for the Meddahi (2002) eigenfunction stochastic volatility
/// comparison between integrated and realized volatility (*Journal of Applied Econometrics* 17, 479–508).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeddahiEigenfunctionRvSpec<S: Real> {
    /// Unconditional mean variance $a_0 = \mathbb{E}[\sigma_t^2] > 0$.
    pub mean_variance_a0: S,
    /// First eigenfunction loading $a_1 > 0$.
    pub first_eigenfunction_loading_a1: S,
    /// Second eigenfunction loading $a_2 > 0$.
    pub second_eigenfunction_loading_a2: S,
    /// First eigenfunction persistence rate $\kappa_1 > 0$.
    pub eigenfunction_persistence_kappa: S,
    /// Intraday sampling frequency $M > 1$ (number of return intervals per day).
    pub sampling_frequency_m: S,
    /// Horizon length $h > 0$ (e.g. $h = 1$ trading day).
    pub horizon_length: S,
}

/// Output metrics for the Meddahi (2002) eigenfunction realized volatility measurement model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeddahiEigenfunctionRvMetrics<S: Real> {
    /// True Integrated Volatility variance $\text{Var}(IV_t)$.
    pub integrated_volatility_variance: S,
    /// Discretization measurement noise variance $\text{Var}(u_{t,M})$.
    pub discretization_noise_variance: S,
    /// Signal-to-noise ratio $R^2_{\text{Meddahi}} = \text{Var}(IV) / \text{Var}(RV_M)$.
    pub realized_vol_signal_to_noise_r2: S,
    /// Population slope for next-horizon IV onto current RV with an intercept.
    pub optimal_iv_forecast_beta: S,
}

/// Meddahi (2002), Corollary 4.2, with no drift or leverage. The two
/// orthogonal variance components decay at κ and 2κ. Use M intervals
/// per day over h days and the covariance of adjacent h-day windows.
#[inline]
pub fn evaluate_meddahi_eigenfunction_realized_volatility_noise<S: Real>(
    spec: &MeddahiEigenfunctionRvSpec<S>,
) -> MeddahiEigenfunctionRvMetrics<S> {
    let k = nonnegative(spec.eigenfunction_persistence_kappa);
    let h = positive(spec.horizon_length);
    let m = positive(spec.sampling_frequency_m);
    let mean = nonnegative(spec.mean_variance_a0);
    let a = spec.first_eigenfunction_loading_a1;
    let b = spec.second_eigenfunction_loading_a2;
    // Integrate exp(−κ|t−s|) over one square or two adjacent windows.
    let window_var = |x: S| (a * a * decay_moment2(x) + b * b * decay_moment2(x * 2.)) * 2.;
    let x = k * h;
    let var_iv = h * h * window_var(x);
    let c1 = h * a * decay_ratio(x);
    let c2 = h * b * decay_ratio(x * 2.);
    let cov_iv = c1 * c1 + c2 * c2;
    // Each squared Gaussian return contributes twice E[IV_interval²].
    let var_noise = (mean * mean + window_var(k / m)) * (h / m) * 2.;
    let tot_rv_var = positive(var_iv + var_noise);
    let r2 = var_iv / tot_rv_var;
    let beta_opt = cov_iv / tot_rv_var;

    MeddahiEigenfunctionRvMetrics {
        integrated_volatility_variance: var_iv,
        discretization_noise_variance: var_noise,
        realized_vol_signal_to_noise_r2: r2,
        optimal_iv_forecast_beta: beta_opt,
    }
}

/// Specification for the Jacod, Podolskij & Vetter (2010) pre-averaging
/// quadratic variation estimator under market microstructure noise
/// (*Annals of Statistics* 38(3), 1478–1545).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodPodolskijVetterQvSpec<S: Real> {
    /// Constant volatility over the unit observation interval, σ > 0.
    pub volatility_level: S,
    /// Microstructure noise standard deviation $\omega > 0$.
    pub noise_std_omega: S,
    /// Pre-averaging window tuning parameter $\theta \in (0.1, 2.0)$ where $k_n = \theta \sqrt{n}$.
    pub preaveraging_window_theta: S,
    /// Sample size $n > 100$.
    pub sample_size_n: S,
}

/// Output metrics for the Jacod, Podolskij & Vetter (2010) pre-averaged quadratic variation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodPodolskijVetterQvMetrics<S: Real> {
    /// Asymptotic variance at rate $n^{1/4}$ for the pre-averaged QV estimator.
    pub preaveraged_asymptotic_variance: S,
    /// Asymptotic-variance-minimizing pre-averaging window ratio $\theta^* \propto \omega / \sigma$.
    pub optimal_window_theta: S,
    /// Finite-sample bias correction $\frac{1}{\theta^2 \psi_2} \hat{\omega}^2$.
    pub noise_bias_correction: S,
    /// Asymptotic standard error of the pre-averaged estimator at rate $n^{-1/4}$.
    pub finite_sample_standard_error: S,
}

/// Evaluates the Jacod, Podolskij & Vetter (2010) noisy quadratic variation pre-averaging metrics.
#[inline]
pub fn evaluate_jacod_podolskij_vetter_noisy_quadratic_variation<S: Real>(
    spec: &JacodPodolskijVetterQvSpec<S>,
) -> JacodPodolskijVetterQvMetrics<S> {
    let sig = positive(spec.volatility_level);
    let omega = nonnegative(spec.noise_std_omega);
    let theta = positive(spec.preaveraging_window_theta);
    let n = positive(spec.sample_size_n);
    let iv = sig * sig;
    let noise = omega * omega;
    let asymp_var = preaveraging_variance(iv, iv * iv, noise, theta);

    // For z=(θσ/ω)² the stationary equation is A z² − B z − 3C = 0.
    let z = (TENT_CROSS + (TENT_CROSS * TENT_CROSS + 12. * TENT_IQ * TENT_NOISE).sqrt())
        / (2. * TENT_IQ);
    let theta_opt = omega / sig * z.sqrt();
    let bias_corr = (noise / theta) / theta * 12.;
    let se = quarter_rate_se(asymp_var, n);

    JacodPodolskijVetterQvMetrics {
        preaveraged_asymptotic_variance: asymp_var,
        optimal_window_theta: theta_opt,
        noise_bias_correction: bias_corr,
        finite_sample_standard_error: se,
    }
}

/// Specification for the Gloter & Jacod (2001) Local Asymptotic Normality (`LAN`)
/// Fisher information model for diffusions observed with measurement error
/// (*ESAIM: Probability and Statistics* 5, 225–242).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GloterJacodMeasurementErrorSpec<S: Real> {
    /// True diffusion volatility parameter $\sigma > 0$.
    pub diffusion_volatility: S,
    /// Fixed standard deviation of the independent level errors.
    pub measurement_error_scale: S,
    /// High-frequency observation count $n > 100$.
    pub sample_size_n: S,
    /// Observation horizon $T > 0$.
    pub horizon_t: S,
}

/// Output metrics for the Gloter & Jacod (2001) LAN measurement-error diffusion model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GloterJacodMeasurementErrorMetrics<S: Real> {
    /// Local asymptotic Fisher information for the variance rate σ².
    pub lan_fisher_information: S,
    /// Variance bound for n^(1/4) errors with fixed positive noise,
    /// or for n^(1/2) errors in the noiseless experiment.
    pub cramer_rao_asymptotic_variance: S,
    /// Asymptotic standard error for the specified total observation count.
    pub efficient_estimator_standard_error: S,
    /// Leading variance divided by the noise-free MLE variance $2\sigma^4/n$.
    pub noise_information_loss_ratio: S,
}

/// Gloter & Jacod (2001), Theorem 2.1. The n intervals span `[0,T]`.
/// A unit-interval observation has volatility σ√T. Divide the resulting
/// integrated variance by T to estimate the variance rate σ².
#[inline]
pub fn evaluate_gloter_jacod_diffusions_with_measurement_errors<S: Real>(
    spec: &GloterJacodMeasurementErrorSpec<S>,
) -> GloterJacodMeasurementErrorMetrics<S> {
    let sig = positive(spec.diffusion_volatility);
    let tau = nonnegative(spec.measurement_error_scale);
    let n = positive(spec.sample_size_n);
    let t = positive(spec.horizon_t);
    let (cr_var, se_eff, info_loss) = if tau.val() == 0. {
        let variance = sig * sig * sig * sig * 2.;
        (variance, variance.sqrt() / n.sqrt(), S::one())
    } else {
        let variance = sig * sig * sig * tau * 8. / t.sqrt();
        (
            variance,
            quarter_rate_se(variance, n),
            tau / sig * (n / t).sqrt() * 4.,
        )
    };
    let fisher_info = S::one() / cr_var;

    GloterJacodMeasurementErrorMetrics {
        lan_fisher_information: fisher_info,
        cramer_rao_asymptotic_variance: cr_var,
        efficient_estimator_standard_error: se_eff,
        noise_information_loss_ratio: info_loss,
    }
}

/// Specification for the Fan & Wang (2007) multi-scale wavelet jump detection
/// and integrated volatility estimator (*JASA* 102(480), 1349–1362).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FanWangWaveletJumpRvSpec<S: Real> {
    /// Total noisy two-scale realized variation $RV_{\text{total}} > 0$.
    pub total_multiscale_rv: S,
    /// Sum of squares of all fine-scale wavelet coefficients.
    pub wavelet_jump_detail_energy: S,
    /// Microstructure noise variance $\sigma_\varepsilon^2 > 0$.
    pub microstructure_noise_variance: S,
    /// Sample size $n > 100$.
    pub sample_size_n: S,
}

/// Output metrics for the Fan & Wang (2007) wavelet jump-adjusted realized volatility model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FanWangWaveletJumpRvMetrics<S: Real> {
    /// Universal Donoho–Johnstone wavelet jump threshold $\vartheta_n = \sigma_{\text{eff}} \sqrt{2 \ln n / n}$.
    pub universal_wavelet_jump_threshold: S,
    /// Zero if no detail can exceed the threshold, otherwise unavailable (`NaN`).
    pub estimated_wavelet_jump_variation: S,
    /// Supplied total when no jumps are detected, otherwise unavailable (`NaN`).
    pub jump_adjusted_integrated_variance: S,
    /// Unavailable (`NaN`). The multiscale design and adjusted quarticity are missing.
    pub multiscale_standard_error: S,
}

/// Fan & Wang (2007), sections 3.2–3.3. Use the supplied noise variance
/// in place of a median estimate. Each normalized coefficient has noise
/// variance η²/n. When aggregate energy exceeds the squared threshold,
/// detection requires individual coefficients and sizing needs local prices.
#[inline]
pub fn evaluate_fan_wang_wavelet_jump_realized_volatility<S: Real>(
    spec: &FanWangWaveletJumpRvSpec<S>,
) -> FanWangWaveletJumpRvMetrics<S> {
    let rv = nonnegative(spec.total_multiscale_rv);
    let energy = nonnegative(spec.wavelet_jump_detail_energy);
    let noise = nonnegative(spec.microstructure_noise_variance);
    let n = valid(spec.sample_size_n, spec.sample_size_n.val() > 1.);
    let threshold = noise.sqrt() * ((n.ln() * 2.) / n).sqrt();
    let no_jump = energy.val() <= (threshold * threshold).val();
    let unavailable = S::from_f64(f64::NAN);

    FanWangWaveletJumpRvMetrics {
        universal_wavelet_jump_threshold: threshold,
        estimated_wavelet_jump_variation: if no_jump { S::zero() } else { unavailable },
        jump_adjusted_integrated_variance: if no_jump { rv } else { unavailable },
        multiscale_standard_error: unavailable,
    }
}

/// Full and subsampled realized variances for a two-scale pilot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BnhlsSubsampledRealizedKernelSpec<S> {
    /// Raw full-grid realized variance $RV_{\text{raw}} > 0$.
    pub raw_realized_variance: S,
    /// Subsampled average realized variance across $K$ grids $RV_{\text{sub}}^{(K)} > 0$.
    pub subsampled_realized_variance: S,
    /// Number of subsampling grids $K > 2$.
    pub subsampling_grid_count: S,
    /// High-frequency sample size $n > K$.
    pub sample_size_n: S,
}

/// Analytical outputs from [`evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BnhlsSubsampledRealizedKernelMetrics<S> {
    /// Implied microstructure noise variance $\hat{\omega}^2$.
    pub implied_microstructure_noise_variance: S,
    /// Bias-corrected two-scale subsampled realized variance $RV_{\text{BC}}$.
    pub bias_corrected_subsampled_rv: S,
    /// Optimal Parzen realized-kernel bandwidth $H^*$.
    pub optimal_parzen_bandwidth: S,
    /// Subsampled Parzen realized-kernel asymptotic standard error $\text{SE}_{\text{RK}}$.
    pub parzen_kernel_standard_error: S,
}

/// Parzen bandwidth and leading standard error for one day, using a
/// two-scale pilot and constant spot variance (IQ = IV²). See
/// Barndorff-Nielsen, Hansen, Lunde & Shephard (2011), Propositions 1–2.
/// Without noise use the ordinary realized-variance error at bandwidth zero.
/// A zero signal with positive noise gives no finite bandwidth or error.
#[inline]
pub fn evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv<S: Real>(
    spec: &BnhlsSubsampledRealizedKernelSpec<S>,
) -> BnhlsSubsampledRealizedKernelMetrics<S> {
    let pilot = two_scale_pilot(
        nonnegative(spec.raw_realized_variance),
        nonnegative(spec.subsampled_realized_variance),
        spec.sample_size_n,
        spec.subsampling_grid_count,
    );
    let omega2 = pilot.noise;
    let rv_bc = pilot.variance;
    let (h_star, se_rk) = if omega2.val() == 0. {
        (S::zero(), rv_bc * (S::from_f64(2.) / pilot.n).sqrt())
    } else {
        let h = parzen_bandwidth(omega2 / positive(rv_bc), pilot.n);
        (h, rv_bc * ((h / pilot.n) * (4. * PARZEN_L2)).sqrt())
    };

    BnhlsSubsampledRealizedKernelMetrics {
        implied_microstructure_noise_variance: omega2,
        bias_corrected_subsampled_rv: rv_bc,
        optimal_parzen_bandwidth: h_star,
        parzen_kernel_standard_error: se_rk,
    }
}

/// Input specification for the Todorov & Tauchen (2012) Realized Laplace
/// Transform (RLT) of volatility and jump-robust variance cumulant estimator.
///
/// Reference: Todorov, V., & Tauchen, G. (2012), "The Realized Laplace
/// Transform of Volatility," *Econometrica* 80(3), 1105-1127.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TauchenTodorovRealizedLaplaceSpec<S> {
    /// Mean diffusive integrated variance $\bar{V} > 0$.
    pub mean_diffusive_variance: S,
    /// Volatility-of-volatility Gamma dispersion parameter $\nu_V > 0$.
    pub vol_of_vol_dispersion: S,
    /// Laplace transform frequency argument $u > 0$.
    pub laplace_frequency_u: S,
    /// High-frequency observation count $n > 10$.
    pub sample_size_n: S,
}

/// Analytical outputs from [`evaluate_tauchen_todorov_realized_laplace_transform_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TauchenTodorovRealizedLaplaceMetrics<S> {
    /// Realized Laplace Transform $\mathcal{L}_V(u) \in (0, 1)$.
    pub realized_laplace_transform: S,
    /// Log-Laplace implied diffusive variance $-\ln \mathcal{L}_V(u) / u$.
    pub implied_laplace_variance: S,
    /// Volatility-of-volatility second cumulant curvature $\hat{C}_V(u)$.
    pub vol_of_vol_laplace_curvature: S,
    /// Asymptotic Central Limit Theorem standard error $\text{SE}_{\text{RLT}}(u)$.
    pub asymptotic_rlt_standard_error: S,
}

/// Evaluates the Todorov & Tauchen (2012) Realized Laplace Transform of
/// volatility and its asymptotic CLT standard error. The spot variance
/// follows the supplied gamma law, with squared coefficient of variation ν.
/// At ν = 0 use constant variance. At zero frequency use the right limits.
#[inline]
pub fn evaluate_tauchen_todorov_realized_laplace_transform_volatility<S: Real>(
    spec: &TauchenTodorovRealizedLaplaceSpec<S>,
) -> TauchenTodorovRealizedLaplaceMetrics<S> {
    let mean = nonnegative(spec.mean_diffusive_variance);
    let nu = nonnegative(spec.vol_of_vol_dispersion);
    let u = nonnegative(spec.laplace_frequency_u);
    let n = positive(spec.sample_size_n);
    let z = mean * u;
    let x = nu * z;
    let log_scale = log_ratio(x);
    let l_u = (-z * log_scale).exp();
    let imp_var = mean * log_scale;
    let curv = nu * mean * mean * normalized_log_gap(x);

    // Theorem 1 at equal frequencies gives (1 + L(4u))/2 − L(2u).
    // Split into (1−L(2u))² and L(4u)−L(2u)². Factor out 4z²
    // near the origin to preserve the right derivatives.
    let a = log_ratio(x * 2.);
    let l4 = (-z * 4. * log_ratio(x * 4.)).exp();
    let r = x * 4. / (S::one() + x * 4.);
    let b = log_ratio(x * r);
    let gap = z * r * b;
    let se_rlt = if z.val() < 0.25 {
        let l2_drop = a * decay_ratio(z * 2. * a);
        let spread = l4 * (nu / (S::one() + x * 4.)) * b * decay_ratio(gap);
        z * ((l2_drop * l2_drop + spread) * 2. / n).sqrt()
    } else {
        let l2_drop = -(-z * 2. * a).exp_m1();
        ((l2_drop * l2_drop - l4 * (-gap).exp_m1()) * 0.5 / n).sqrt()
    };

    TauchenTodorovRealizedLaplaceMetrics {
        realized_laplace_transform: l_u,
        implied_laplace_variance: imp_var,
        vol_of_vol_laplace_curvature: curv,
        asymptotic_rlt_standard_error: se_rlt,
    }
}

/// Input specification for the Reiß (2011) asymptotic-equivalence spectral
/// volatility estimator from noisy high-frequency observations.
///
/// Reference: Reiß, M. (2011), "Asymptotic equivalence for inference on the
/// volatility from noisy observations," *Annals of Statistics* 39(2), 772-802.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReissSpectralVolatilitySpec<S> {
    /// First-order local cosine spectral squared coefficient $s_1^2 > 0$.
    pub spectral_first_mode_sq: S,
    /// Second-order local cosine spectral squared coefficient $s_2^2 > 0$.
    pub spectral_second_mode_sq: S,
    /// Microstructure noise variance $\eta^2 > 0$.
    pub noise_variance: S,
    /// Number of local spectral blocks $K_n > 10$.
    pub local_block_count: S,
    /// Total high-frequency observation count $n > 100$.
    pub sample_size: S,
}

/// Analytical outputs from [`evaluate_reiss_asymptotic_equivalence_spectral_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReissSpectralVolatilityMetrics<S> {
    /// Bias-corrected first-mode integrated variance estimate $\widehat{IV}_1$.
    pub bias_corrected_first_mode_iv: S,
    /// Mode-wise plug-in inverse-variance weight $w_1 \in (0, 1)$ on the first cosine mode.
    pub optimal_first_mode_weight: S,
    /// Two-mode plug-in integrated variance, constrained to nonnegative mode estimates.
    pub spectral_integrated_variance: S,
    /// Minimax asymptotic standard error $n^{-1/4} \sqrt{8 \eta \widehat{IV}_{\text{spec}}^{3/2}}$.
    pub minimax_asymptotic_se: S,
}

/// Two-mode version of the Reiß (2011) spectral estimator. The inputs
/// are squared coefficients in variance units, after scaling by (jπK)².
/// The minimax bound applies to the full spectral experiment.
#[inline]
pub fn evaluate_reiss_asymptotic_equivalence_spectral_volatility<S: Real>(
    spec: &ReissSpectralVolatilitySpec<S>,
) -> ReissSpectralVolatilityMetrics<S> {
    let first = nonnegative(spec.spectral_first_mode_sq);
    let second = nonnegative(spec.spectral_second_mode_sq);
    let noise = nonnegative(spec.noise_variance);
    let blocks = positive(spec.local_block_count);
    let n = positive(spec.sample_size);
    let freq = blocks * std::f64::consts::PI;
    let penalty = freq * freq * noise / n;
    let iv_1 = positive_part(first - penalty);
    let iv_2 = positive_part(second - penalty * 4.);

    // Common factors in the plug-in mode variances cancel from the weight.
    let s1 = iv_1 + penalty;
    let s2 = iv_2 + penalty * 4.;
    let scale = s1.val().max(s2.val());
    let w_1 = if scale == 0. {
        S::from_f64(0.5)
    } else {
        let (a, b) = (s1 / scale, s2 / scale);
        b * b / (a * a + b * b)
    };
    let iv_spec = w_1 * iv_1 + (S::one() - w_1) * iv_2;
    let minimax_se = if noise.val() == 0. || iv_spec.val() == 0. {
        S::zero()
    } else {
        quarter_rate_se(noise.sqrt() * iv_spec * iv_spec.sqrt() * 8., n)
    };

    ReissSpectralVolatilityMetrics {
        bias_corrected_first_mode_iv: iv_1,
        optimal_first_mode_weight: w_1,
        spectral_integrated_variance: iv_spec,
        minimax_asymptotic_se: minimax_se,
    }
}

/// Input specification for the Xiu (2010) Quasi-Maximum Likelihood Estimator
/// (QMLE) of integrated volatility under market microstructure noise.
///
/// Reference: Xiu, D. (2010), "Quasi-Maximum Likelihood Estimation of Volatility
/// with High Frequency Data," *Journal of Econometrics* 159(1), 235-250.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XiuHighFrequencyQmleSpec<S> {
    /// Naive high-frequency realized variance $RV_{\text{naive}} > 0$.
    pub naive_realized_variance: S,
    /// First-order return autocovariance estimate $\hat{\gamma}_1 < 0$ (such that $\hat{a}^2 = -\hat{\gamma}_1$).
    pub negative_first_autocovariance: S,
    /// High-frequency observation count $n > 100$.
    pub sample_size_n: S,
    /// Noise kurtosis, retained for compatibility. It affects uncertainty in
    /// the noise estimate, which is not an output of this report.
    pub noise_kurtosis_multiplier: S,
}

/// Analytical outputs from [`evaluate_xiu_high_frequency_qmle_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XiuHighFrequencyQmleMetrics<S> {
    /// Noise variance estimated from the signed lag-one autocovariance.
    pub qmle_noise_variance: S,
    /// Invertible MA(1) coefficient, with limits 0 for no noise and −1 for pure noise.
    pub implied_ma1_root: S,
    /// Plug-in integrated variance after subtracting $2n\hat{a}^2$ from observed RV.
    pub qmle_integrated_variance: S,
    /// Rate-optimal $n^{-1/4}$ asymptotic standard error $\text{SE}(\widehat{IV}_{\text{QMLE}}) = \sqrt{8 \hat{a} \widehat{IV}_{\text{QMLE}}^{3/2} / \sqrt{n}}$.
    pub qmle_asymptotic_se: S,
}

/// Moment-based plug-in for Xiu (2010), section 2, on a unit interval.
/// The lag-one autocovariance is signed. Both variance components are
/// constrained to be nonnegative. Fitting the full likelihood in equation (2)
/// requires the return vector, which these summary inputs do not contain.
#[inline]
pub fn evaluate_xiu_high_frequency_qmle_volatility<S: Real>(
    spec: &XiuHighFrequencyQmleSpec<S>,
) -> XiuHighFrequencyQmleMetrics<S> {
    let rv = spec.naive_realized_variance.max_val(S::zero());
    let n = spec.sample_size_n.max_val(S::from_f64(100.));
    let a2 = (-spec.negative_first_autocovariance).max_val(S::zero());
    let total_noise = a2 * n * 2.;
    let iv = (rv - total_noise).max_val(S::zero());
    let (theta, se) = if a2.val() == 0. {
        (S::zero(), S::zero())
    } else if iv.val() == 0. {
        (-S::one(), S::zero())
    } else {
        // rho = theta/(1 + theta²) = −n a²/RV. Rationalize the
        // invertible root and use IV/RV for 1 + 2 rho near pure noise.
        let noise_share = total_noise / rv;
        let theta = -noise_share / (S::one() + ((iv / rv) * (S::one() + noise_share)).sqrt());
        let sigma = iv.sqrt();
        let se = sigma * (a2.sqrt() * sigma * (S::from_f64(8.) / n.sqrt())).sqrt();
        (theta, se)
    };
    XiuHighFrequencyQmleMetrics {
        qmle_noise_variance: a2,
        implied_ma1_root: theta,
        qmle_integrated_variance: iv,
        qmle_asymptotic_se: se,
    }
}

/// Input specification for the Mykland & Zhang (2009) block-constant
/// martingale measure change and high-frequency spot/integrated volatility
/// asymptotic efficiency bound.
///
/// Reference: Mykland, P. A., & Zhang, L. (2009), "Inference for Continuous
/// Semimartingales Observed at High Frequency," *Econometrica* 77(5),
/// 1403-1445.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangBlockMartingaleSpec<S> {
    /// Unweighted realized variance $\widehat{IV}_{\text{raw}} > 0$.
    pub unweighted_realized_variance: S,
    /// Realized quarticity $\widehat{IQ} > 0$.
    pub realized_quarticity: S,
    /// Observations per local constant-volatility block $M_{\text{block}} \ge 2$.
    pub block_observation_size: S,
    /// Total high-frequency sample size $n > 50$.
    pub sample_size_n: S,
}

/// Analytical outputs from [`evaluate_mykland_zhang_block_martingale_volatility_efficiency`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangBlockMartingaleMetrics<S> {
    /// Finite-block variance inflation factor $\frac{M_{\text{block}}}{M_{\text{block}} - 1} > 1$.
    pub block_variance_inflation_factor: S,
    /// Block-adjusted asymptotic variance of the volatility estimator.
    pub block_adjusted_asymptotic_variance: S,
    /// Unavailable (`NaN`). The aggregate gives no individual block weights.
    pub efficiency_weighted_iv: S,
    /// Mykland-Zhang block-martingale standard error.
    pub block_martingale_standard_error: S,
}

/// Evaluates the Mykland & Zhang (2009) block-constant martingale asymptotic
/// variance inflation factor and standard error.
#[inline]
pub fn evaluate_mykland_zhang_block_martingale_volatility_efficiency<S: Real>(
    spec: &MyklandZhangBlockMartingaleSpec<S>,
) -> MyklandZhangBlockMartingaleMetrics<S> {
    let iq = nonnegative(spec.realized_quarticity);
    let m = valid(
        spec.block_observation_size,
        spec.block_observation_size.val() >= 2.,
    );
    let n = valid(spec.sample_size_n, spec.sample_size_n.val() >= m.val());
    // Equation (58) with p=2 and M−1 degrees of freedom.
    let infl = m / (m - 1.);
    let avar = infl * iq * 2.;

    MyklandZhangBlockMartingaleMetrics {
        block_variance_inflation_factor: infl,
        block_adjusted_asymptotic_variance: avar,
        efficiency_weighted_iv: S::from_f64(f64::NAN),
        block_martingale_standard_error: (avar / n).sqrt(),
    }
}

/// Configuration for the Mykland & Zhang (2006, *Annals of Statistics*, 34(4), 1931–1963)
/// nonparametric high-frequency ANOVA for Itô diffusions and residual quadratic variation
/// (`evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangDiffusionAnovaConfig<S> {
    /// Dependent process realized quadratic variation $[Y, Y]_T$ (e.g., 0.042).
    pub dependent_realized_quadratic_variation: S,
    /// Regressor process realized quadratic variation $[X, X]_T$ (e.g., 0.028).
    pub regressor_realized_quadratic_variation: S,
    /// Realized quadratic covariation $[X, Y]_T$ (e.g., 0.026).
    pub realized_quadratic_covariation: S,
    /// Standard deviation of local slopes weighted by regressor variation.
    pub local_beta_variation_volatility: S,
    /// Number of high-frequency observations per block $K_{\text{block}}$ (e.g., 26.0).
    pub block_window_size_k: S,
}

/// Output report for [`evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangDiffusionAnovaReport<S> {
    /// Explained continuous regression quadratic variation $\int_0^T \hat{\beta}_t^2 d\[X,X\]_t$.
    pub explained_regression_variation: S,
    /// Residual orthogonal quadratic variation $[Z, Z]_T$.
    pub residual_orthogonal_quadratic_variation: S,
    /// Unavailable (`NaN`). Block size alone cannot determine discretization bias.
    pub finite_block_discretization_bias: S,
    /// Fraction of variation explained, including zero and one.
    pub continuous_anova_r_squared: S,
}

/// Mykland & Zhang (2006), equation (1.6). With regressor variation as
/// the weight, the mean slope is covariation divided by regressor variation.
/// Inconsistent summaries that imply negative residual variation give `NaN`.
#[inline]
pub fn evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova<S: Real>(
    cfg: &MyklandZhangDiffusionAnovaConfig<S>,
) -> MyklandZhangDiffusionAnovaReport<S> {
    let qv_y = nonnegative(cfg.dependent_realized_quadratic_variation);
    let qv_x = positive(cfg.regressor_realized_quadratic_variation);
    let cov = cfg.realized_quadratic_covariation;
    let sd = nonnegative(cfg.local_beta_variation_volatility);
    let explained = (cov / qv_x) * cov + (qv_x * sd) * sd;
    // Independently rounded moments can overshoot at a perfect fit.
    let explained = valid(
        explained,
        explained.val() <= qv_y.val() * (1. + 8. * f64::EPSILON),
    );
    let explained = if explained.val() > qv_y.val() {
        qv_y
    } else {
        explained
    };

    MyklandZhangDiffusionAnovaReport {
        explained_regression_variation: explained,
        residual_orthogonal_quadratic_variation: qv_y - explained,
        finite_block_discretization_bias: S::from_f64(f64::NAN),
        continuous_anova_r_squared: explained / positive(qv_y),
    }
}

/// Configuration for the Kristensen (2010, *Econometric Theory*, 26(1), 60–93)
/// kernel-based nonparametric filtered spot volatility and MSE-optimal bandwidth selector
/// (`evaluate_kristensen_nonparametric_filtered_spot_volatility`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KristensenFilteredSpotVolatilityConfig<S> {
    /// Local raw squared return intensity $\hat{\sigma}_{\text{local}}^2$ (e.g., 0.038).
    pub local_squared_return_intensity: S,
    /// Signed second time derivative of spot variance on the unit day.
    pub spot_variance_curvature: S,
    /// Reserved for rough spot paths. The smooth-path expansion excludes diffusion shocks.
    pub spot_variance_diffusion_vol: S,
    /// High-frequency intraday sample size $n$ (e.g., 390.0).
    pub high_frequency_sample_size: S,
    /// Gaussian kernel roughness constant $\|K\|_2^2$ (e.g., 0.2821).
    pub kernel_roughness_l2_norm: S,
}

/// Output report for [`evaluate_kristensen_nonparametric_filtered_spot_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KristensenFilteredSpotVolatilityReport<S> {
    /// Asymptotically MSE-optimal kernel bandwidth $h_{\text{opt}} \propto n^{-1/5}$.
    pub optimal_kernel_bandwidth: S,
    /// Kernel smoothing squared bias $B^2(h_{\text{opt}})$.
    pub kernel_smoothing_squared_bias: S,
    /// Kernel estimator asymptotic variance $V(h_{\text{opt}})$.
    pub kernel_estimator_variance: S,
    /// Bias-corrected nonparametric spot volatility $\hat{\sigma}_\tau$.
    pub filtered_spot_volatility: S,
}

/// Kristensen (2010), equations (10)–(11). Interior smooth-path
/// expansion for a symmetric kernel of unit second moment. With zero
/// curvature the leading MSE has no finite minimizer. Return infinite
/// bandwidth, zero leading bias and `NaN` for the unavailable variance.
#[inline]
pub fn evaluate_kristensen_nonparametric_filtered_spot_volatility<S: Real>(
    cfg: &KristensenFilteredSpotVolatilityConfig<S>,
) -> KristensenFilteredSpotVolatilityReport<S> {
    let v = positive(cfg.local_squared_return_intensity);
    let curvature = cfg.spot_variance_curvature;
    let n = positive(cfg.high_frequency_sample_size);
    let roughness = positive(cfg.kernel_roughness_l2_norm);
    let (h, bias, variance) = if curvature.val() == 0. {
        (S::from_f64(f64::INFINITY), S::zero(), S::from_f64(f64::NAN))
    } else {
        // Minimize (curvature h² / 2)² + 2 R(K) v²/(n h).
        let h =
            (((v.ln() - curvature.abs().ln()) * 2. + (roughness * 2.).ln() - n.ln()) * 0.2).exp();
        let bias = curvature * 0.5 * h * h;
        (h, bias, roughness * 2. * v * v / (n * h))
    };

    KristensenFilteredSpotVolatilityReport {
        optimal_kernel_bandwidth: h,
        kernel_smoothing_squared_bias: bias * bias,
        kernel_estimator_variance: variance,
        filtered_spot_volatility: positive_part(v - bias).sqrt(),
    }
}

/// Input specification for [`evaluate_zhang_multiscale_realized_volatility_efficient_estimator`].
///
/// Reference: Zhang, L. (2006), "Efficient Estimation of Stochastic Volatility Using Noisy
/// Observations: A Multi-Scale Approach", *Bernoulli*, 12(6), 1019–1043.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangMultiscaleRealizedVolSpec<S: Real> {
    /// Naive all-tick realized variance $[Y, Y]_T^{\text{all}} > 0$.
    pub all_tick_realized_variance: S,
    /// Average realized variance at the coarsest scale, K = M.
    pub coarse_subsampled_realized_variance: S,
    /// Integrated quarticity $\int_0^T \sigma_t^4 dt > 0$.
    pub integrated_quarticity: S,
    /// Total high-frequency tick observation count $n \ge 500$.
    pub total_tick_count: S,
    /// Multi-scale number of subsampling grids $M \ge 5$.
    pub multiscale_grid_count: S,
}

/// Output metrics for [`evaluate_zhang_multiscale_realized_volatility_efficient_estimator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangMultiscaleRealizedVolMetrics<S: Real> {
    /// Unavailable (`NaN`). MSRV requires realized variances at all M scales.
    pub multiscale_integrated_variance: S,
    /// Estimated microstructure noise variance $\hat{\omega}^2$.
    pub estimated_microstructure_noise_variance: S,
    /// Asymptotic standard error of the `MSRV` estimator.
    pub msrv_asymptotic_standard_error: S,
    /// Ratio of convergence rates n^(1/12), excluding model-dependent constants.
    pub msrv_over_tsrv_efficiency_ratio: S,
}

/// Zhang (2006), Theorem 4, equation (37). Estimate the MSRV error
/// over one day using a two-scale pilot, equidistant observations,
/// Gaussian level noise and the noise-optimal linear weight function.
#[inline]
pub fn evaluate_zhang_multiscale_realized_volatility_efficient_estimator<S: Real>(
    spec: &ZhangMultiscaleRealizedVolSpec<S>,
) -> ZhangMultiscaleRealizedVolMetrics<S> {
    let pilot = two_scale_pilot(
        nonnegative(spec.all_tick_realized_variance),
        nonnegative(spec.coarse_subsampled_realized_variance),
        spec.total_tick_count,
        spec.multiscale_grid_count,
    );
    let iq = nonnegative(spec.integrated_quarticity);
    let noise = pilot.noise;
    let m = pilot.k;
    // Substitute c = M/√n and Var(ε²) = 2ω⁴ in the n^(1/4) limit law.
    let error_variance = (noise / m) * (noise / m) * (pilot.n / m) * 48.
        + iq * (m / pilot.n) * (52. / 35.)
        + (noise / m) * (noise * 0.5 + pilot.variance) * (48. / 5.);

    ZhangMultiscaleRealizedVolMetrics {
        multiscale_integrated_variance: S::from_f64(f64::NAN),
        estimated_microstructure_noise_variance: noise,
        msrv_asymptotic_standard_error: error_variance.sqrt(),
        msrv_over_tsrv_efficiency_ratio: (pilot.n.ln() / 12.).exp(),
    }
}

/// Input specification for [`evaluate_curci_corsi_discrete_sine_transform_realized_volatility`].
///
/// Reference: Curci, G., & Corsi, F. (2012), "Discrete Sine Transform for Multi-Scales
/// Realized Volatility Measures", *Quantitative Finance*, 12(2), 263–279.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurciCorsiDiscreteSineRealizedVolSpec<S: Real> {
    /// N times the mean squared orthonormal coefficients in modes 1 through K.
    pub low_frequency_sine_energy: S,
    /// N times the mean squared orthonormal coefficients in modes K+1 through N.
    pub high_frequency_sine_energy: S,
    /// Number of retained discrete sine modes $K_{\text{modes}} \ge 10$.
    pub retained_sine_mode_count: S,
    /// Total high-frequency observation count $N_{\text{obs}} \ge 200$.
    pub total_observation_count: S,
    /// Fraction of estimated low-band noise to subtract, from zero to one.
    pub spectral_shrinkage_weight: S,
}

/// Output metrics for [`evaluate_curci_corsi_discrete_sine_transform_realized_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurciCorsiDiscreteSineRealizedVolMetrics<S: Real> {
    /// Two-band estimate of integrated variance, truncated at zero.
    pub dst_integrated_variance_estimate: S,
    /// Orthogonal high-frequency spectral noise variance estimate $\hat{\eta}_{\text{DST}}^2$.
    pub spectral_noise_variance_estimate: S,
    /// Unavailable (`NaN`). No comparison estimator is specified.
    pub spectral_orthogonality_efficiency_gain: S,
    /// Unavailable (`NaN`). The two energies do not determine fourth moments.
    pub dst_asymptotic_rmse: S,
}

/// Two-band method of moments based on Curci & Corsi (2012), equation
/// (5). Under constant tick variance and independent level noise the
/// j-th sine coefficient has variance IV/N + 4η² sin²(jπ/(2(N+1))).
/// Fit nonnegative noise from the band contrast. A full multiscale
/// regression would require separate transforms at each scale.
#[inline]
pub fn evaluate_curci_corsi_discrete_sine_transform_realized_volatility<S: Real>(
    spec: &CurciCorsiDiscreteSineRealizedVolSpec<S>,
) -> CurciCorsiDiscreteSineRealizedVolMetrics<S> {
    let low = nonnegative(spec.low_frequency_sine_energy);
    let high = nonnegative(spec.high_frequency_sine_energy);
    let n = positive(spec.total_observation_count);
    let k = spec.retained_sine_mode_count;
    let k = valid(k, k.val() >= 1. && k.val() < n.val());
    let weight = spec.spectral_shrinkage_weight;
    let weight = valid(weight, (0.0..=1.0).contains(&weight.val()));

    // Twice the sum of cos(jπ/(N+1)) over j=1..K. All N sum to zero.
    let x = S::from_f64(std::f64::consts::FRAC_PI_2) / (n + 1.);
    let contrast = (k * x).sin() * ((n - k) * x).sin() * 2. / x.sin();
    let loading = positive_part(S::from_f64(2.) - contrast / k);
    let level = positive_part(high - low) / (contrast / k + contrast / (n - k));

    CurciCorsiDiscreteSineRealizedVolMetrics {
        dst_integrated_variance_estimate: positive_part(low - weight * loading * level),
        spectral_noise_variance_estimate: level / n,
        spectral_orthogonality_efficiency_gain: S::from_f64(f64::NAN),
        dst_asymptotic_rmse: S::from_f64(f64::NAN),
    }
}

/// Input specification for the Mykland & Zhang (2006) pathwise ANOVA for diffusions and Itô
/// processes discretization error model (`evaluate_mykland_zhang_anova_diffusion_discretization_volatility`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangAnovaDiffusionVolSpec<S: Real> {
    /// Raw discrete regression residual sum of squares ($\text{RSS}_{\Delta t} > 0$).
    pub raw_discrete_residual_ss: S,
    /// Integrated quarticity of the state covariate ($\int_0^T \sigma_X^4 dt > 0$).
    pub covariate_integrated_quarticity: S,
    /// Squared slope curvature ($\int_0^T (\beta'(X_t))^2 \sigma_X^4 dt > 0$).
    pub slope_curvature_variation: S,
    /// Number of high-frequency observations ($n > 10$).
    pub sample_size_n: S,
    /// Horizon length in trading days ($T > 0$).
    pub horizon_days: S,
}

/// Output metrics for [`evaluate_mykland_zhang_anova_diffusion_discretization_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangAnovaDiffusionVolMetrics<S: Real> {
    /// Asymptotic discretization bias from time-varying regression slope ($\Delta_{\text{ANOVA}}$).
    pub discretization_curvature_bias: S,
    /// Bias-corrected continuous-time ANOVA residual quadratic variation.
    pub bias_corrected_residual_qv: S,
    /// Unavailable (`NaN`). Residual quarticity is required, even for known slopes.
    pub anova_estimator_std_error: S,
    /// Fraction of raw residual variation explained by continuous-time curvature bias.
    pub curvature_bias_share: S,
}

/// Leading discretization bias for a known left-endpoint slope β(X) on
/// an equispaced grid. Itô isometry gives half a time step times integrated
/// slope curvature. Truncate the adjusted variation at zero. This excludes
/// the additional error of estimating the slope from rolling windows.
#[inline]
pub fn evaluate_mykland_zhang_anova_diffusion_discretization_volatility<S: Real>(
    spec: &MyklandZhangAnovaDiffusionVolSpec<S>,
) -> MyklandZhangAnovaDiffusionVolMetrics<S> {
    let rss = nonnegative(spec.raw_discrete_residual_ss);
    let curv = nonnegative(spec.slope_curvature_variation);
    let dt = positive(spec.horizon_days) / positive(spec.sample_size_n);
    let discretization_curvature_bias = dt * 0.5 * curv;

    MyklandZhangAnovaDiffusionVolMetrics {
        discretization_curvature_bias,
        bias_corrected_residual_qv: positive_part(rss - discretization_curvature_bias),
        anova_estimator_std_error: S::from_f64(f64::NAN),
        curvature_bias_share: discretization_curvature_bias / positive(rss),
    }
}

/// Input specification for the Aït-Sahalia & Mykland (2003) effects of random and discrete
/// sampling on continuous-time diffusion estimation (`evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaMyklandRandomDiscreteSamplingSpec<S: Real> {
    /// True continuous-time diffusion variance ($\sigma^2 > 0$).
    pub diffusion_variance: S,
    /// Mean inter-observation sampling interval ($\mu_\Delta > 0$).
    pub mean_sampling_interval: S,
    /// Duration variance, zero for deterministic sampling.
    pub sampling_interval_variance: S,
    /// Drift mean reversion, absent from the leading diffusion variance.
    pub drift_mean_reversion_speed: S,
    /// Sample size ($N > 10$).
    pub sample_size_n: S,
}

/// Output metrics for [`evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaMyklandRandomDiscreteSamplingMetrics<S: Real> {
    /// Asymptotic variance component from discrete sampling (`Cost of Discreteness`).
    pub cost_of_discreteness_variance: S,
    /// Extra variance of ignoring durations, unavailable for random durations (`NaN`).
    pub cost_of_randomness_variance: S,
    /// Variance with durations integrated out, unavailable for random durations (`NaN`).
    pub total_estimator_variance: S,
    /// Ratio of costs, unavailable for random durations (`NaN`).
    pub randomness_to_discreteness_cost_ratio: S,
}

/// Aït-Sahalia & Mykland (2003), equations (5.6)–(5.8). Dividing the
/// leading full-information variance by the expected horizon gives
/// 2σ⁴/n. The loss from unobserved durations depends on their distribution
/// beyond its first two moments.
#[inline]
pub fn evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling<S: Real>(
    spec: &AitSahaliaMyklandRandomDiscreteSamplingSpec<S>,
) -> AitSahaliaMyklandRandomDiscreteSamplingMetrics<S> {
    let v = positive(spec.diffusion_variance);
    let n = positive(spec.sample_size_n);
    let mean = positive(spec.mean_sampling_interval);
    let fixed = spec.sampling_interval_variance.val() == 0. && mean.val() > 0.;
    let cost = (v / n) * v * 2.;
    let unavailable = S::from_f64(f64::NAN);
    let loss = if fixed { S::zero() } else { unavailable };
    AitSahaliaMyklandRandomDiscreteSamplingMetrics {
        cost_of_discreteness_variance: cost,
        cost_of_randomness_variance: loss,
        total_estimator_variance: if fixed { cost } else { unavailable },
        randomness_to_discreteness_cost_ratio: loss,
    }
}
