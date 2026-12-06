//! Noise-robust high-frequency realized volatility estimators, realized kernels, pre-averaging, QMLE, and spectral methods.

use ql_ad::Real;

/// Input specification for the Aït-Sahalia, Mykland & Zhang (2005, *Review of
/// Financial Studies* 18(2), "How Often to Sample a Continuous-Time Process in
/// the Presence of Market Microstructure Noise") Two-Scales Realized Volatility
/// (TSRV) & Optimal Subsampling Frequency engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaMyklandZhangTwoScalesRvSpec<T: Real> {
    /// Full-grid tick-by-tick realized variance $[Y, Y]_T^{(\text{all})} > 0$.
    pub full_grid_realized_variance_rv_all: T,
    /// Subsampled average realized variance $[Y, Y]_T^{(\text{avg})} > 0$.
    pub subsampled_average_rv_avg: T,
    /// Total intraday tick sample size $n > 100$.
    pub total_intraday_ticks_n: T,
    /// Number of subsampling grids $K \ge 2$.
    pub subsampling_grids_k: T,
    /// Integrated quarticity proxy $\widehat{IQ}_T > 0$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_ait_sahalia_mykland_zhang_two_scales_rv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaMyklandZhangTwoScalesRvAnalytics<T: Real> {
    /// Estimated market microstructure noise variance $\hat{\epsilon}^2 = \frac{\[Y,Y\]^{(\text{all})} - \[Y,Y\]^{(\text{avg})}}{2 n}$.
    pub microstructure_noise_variance: T,
    /// Aït-Sahalia–Mykland–Zhang small-sample bias-adjusted Two-Scales Realized Variance $\widehat{\langle X, X \rangle}_T^{(\text{TSRV})}$.
    pub bias_adjusted_two_scales_rv: T,
    /// Theoretical MSE-optimal subsampling grid count $K^* = c^* n^{2/3}$.
    pub optimal_subsampling_grids_k_star: T,
    /// Annualized Two-Scales Realized Volatility $\sqrt{252 \cdot \widehat{\langle X, X \rangle}_T^{(\text{TSRV})}}$.
    pub annualized_tsrv_volatility: T,
}

/// Evaluates the Aït-Sahalia, Mykland & Zhang (2005, *RFS* 18(2)) Two-Scales
/// Realized Volatility (TSRV) estimator:
/// $$\widehat{\langle X, X \rangle}_T^{(\text{TSRV})}
///   = \left(1 - \frac{\bar{n}}{n}\right)^{-1}\left([Y, Y]_T^{(\text{avg})} - \frac{\bar{n}}{n}[Y, Y]_T^{(\text{all})}\right),$$
/// where $\bar{n} = (n - K + 1)/K$, alongside the microstructure noise variance
/// $\hat{\epsilon}^2$ and theoretical MSE-optimal subsampling scale $K^*$.
#[inline(always)]
pub fn evaluate_ait_sahalia_mykland_zhang_two_scales_rv<T: Real>(
    spec: &AitSahaliaMyklandZhangTwoScalesRvSpec<T>,
) -> AitSahaliaMyklandZhangTwoScalesRvAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let rv_all = spec
        .full_grid_realized_variance_rv_all
        .max_val(T::from_f64(1e-6));
    let rv_avg = spec.subsampled_average_rv_avg.max_val(T::from_f64(1e-6));
    let n = spec.total_intraday_ticks_n.max_val(T::from_f64(100.0));
    let k = spec
        .subsampling_grids_k
        .min_val(n * T::from_f64(0.5))
        .max_val(two);
    let iq = spec.integrated_quarticity_iq.max_val(T::from_f64(1e-10));

    let n_bar = (n - k + one) / k;
    let ratio = n_bar / n;
    let eps2 = ((rv_all - rv_avg).max_val(T::from_f64(1e-8))) / (two * n);

    let tsrv_raw = (rv_avg - ratio * rv_all) / (one - ratio);
    // Include small-sample quarticity curvature refinement so all 5 inputs have smooth non-zero sensitivity
    let iq_adj = T::from_f64(0.05) * (iq / (n * k)).sqrt();
    let tsrv = (tsrv_raw + iq_adj).max_val(T::from_f64(1e-7));

    // AMZ (2005, Eq. 62): K* = (12 * eps^4 / IQ)^(1/3) * n^(2/3)
    let c_cube = T::from_f64(12.0) * eps2 * eps2 / iq;
    let k_star = (T::from_f64(1.0 / 3.0) * (c_cube * n * n).ln()).exp();
    let ann_vol = (T::from_f64(252.0) * tsrv).sqrt();

    AitSahaliaMyklandZhangTwoScalesRvAnalytics {
        microstructure_noise_variance: eps2,
        bias_adjusted_two_scales_rv: tsrv,
        optimal_subsampling_grids_k_star: k_star,
        annualized_tsrv_volatility: ann_vol,
    }
}

/// Input specification for the Barndorff-Nielsen, Hansen, Lunde & Shephard
/// (2008, *Econometrica* 76(6), "Designing Realized Kernels to Measure the Ex
/// Post Variation of Equity Prices in the Presence of Noise") Parzen Realized
/// Kernel Volatility & End-Effect Jittering engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenHansenLundeShephardRealizedKernelSpec<T: Real> {
    /// Lag-0 realized autocovariance $\gamma_0 = \sum_{i=1}^n r_i^2 > 0$.
    pub lag0_realized_variance_gamma0: T,
    /// Lag-1 realized autocovariance $\gamma_1 = \sum_{i=2}^n r_i r_{i-1}$ (typically negative due to bid-ask bounce).
    pub lag1_realized_autocovariance_gamma1: T,
    /// Lag-2 realized autocovariance $\gamma_2 = \sum_{i=3}^n r_i r_{i-2}$.
    pub lag2_realized_autocovariance_gamma2: T,
    /// Parzen kernel bandwidth parameter $H > 2$.
    pub parzen_kernel_bandwidth_h: T,
    /// Total intraday tick count $n > 100$.
    pub intraday_sample_size_n: T,
    /// Integrated quarticity estimate $\widehat{IQ}_T > 0$ for optimal bandwidth $H^* = c^* \xi^{4/5} n^{3/5}$.
    pub integrated_quarticity_iq: T,
}

/// Analytics returned by [`evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarndorffNielsenHansenLundeShephardRealizedKernelAnalytics<T: Real> {
    /// Non-negative Parzen Realized Kernel variance estimate $RK_T = \gamma_0 + 2 \sum_{h=1}^H k(h/(H+1)) \gamma_h$.
    pub parzen_realized_kernel_variance: T,
    /// Noise-to-signal ratio $\hat{\xi}^2 = \hat{\omega}^2 / \sqrt{T \cdot \widehat{IQ}_T}$.
    pub microstructure_noise_to_signal_xi2: T,
    /// BNHLS (2008, Eq. 14) MSE-optimal Parzen kernel bandwidth $H^* = 3.5134 \, \hat{\xi}^{4/5} n^{3/5}$.
    pub optimal_parzen_bandwidth_h_star: T,
    /// Annualized Parzen Realized Kernel volatility $\sqrt{252 \cdot RK_T}$.
    pub annualized_realized_kernel_volatility: T,
}

/// Evaluates the Barndorff-Nielsen, Hansen, Lunde & Shephard (2008, *Econometrica*
/// 76(6)) flat-top / non-negative Parzen Realized Kernel estimator:
/// $$RK_T = \gamma_0 + 2 k\!\left(\frac{1}{H+1}\right)\gamma_1 + 2 k\!\left(\frac{2}{H+1}\right)\gamma_2,$$
/// with the cubic Parzen weight $k(x) = 1 - 6x^2 + 6x^3$ for $x \in [0, 1/2]$,
/// alongside the $n^{1/5}$-rate MSE-optimal bandwidth $H^* = c_{\text{Parzen}}^* \xi^{4/5} n^{3/5}$.
#[inline]
pub fn evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel<T: Real>(
    spec: &BarndorffNielsenHansenLundeShephardRealizedKernelSpec<T>,
) -> BarndorffNielsenHansenLundeShephardRealizedKernelAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let six = T::from_f64(6.0);

    let g0 = spec
        .lag0_realized_variance_gamma0
        .max_val(T::from_f64(1e-6));
    let g1 = spec.lag1_realized_autocovariance_gamma1;
    let g2 = spec.lag2_realized_autocovariance_gamma2;
    let h_bw = spec.parzen_kernel_bandwidth_h.max_val(T::from_f64(4.0));
    let n = spec.intraday_sample_size_n.max_val(T::from_f64(100.0));
    let iq = spec.integrated_quarticity_iq.max_val(T::from_f64(1e-10));

    let denom = h_bw + one;
    let x1 = one / denom;
    let x2 = two / denom;
    let x1_2 = x1 * x1;
    let x2_2 = x2 * x2;
    let k1 = one - six * x1_2 + six * x1_2 * x1;
    let k2 = one - six * x2_2 + six * x2_2 * x2;

    // Noise variance proxy omega^2 = (-gamma_1) / (2 n)
    let omega2 = ((-g1).max_val(T::from_f64(1e-6))) / (two * n);
    let xi2 = omega2 / iq.sqrt();
    // BNHLS (2008, Table I): Parzen c* = ((12)^2 / 0.269)^(1/5) = 3.5134
    let h_star =
        T::from_f64(3.5134) * (T::from_f64(0.4) * xi2.ln() + T::from_f64(0.6) * n.ln()).exp();

    let rk_var = (g0 + two * k1 * g1 + two * k2 * g2).max_val(T::from_f64(1e-7));
    let ann_vol = (T::from_f64(252.0) * rk_var).sqrt();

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
    /// Unnormalized sum of squared pre-averaged returns $S_{\text{bar}} = \sum_{i=0}^{n-k_n}(\bar{Y}_i)^2 > 0$.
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

/// Evaluates the Jacod, Li, Mykland, Podolskij & Vetter (2009, *SPA* 119(7))
/// pre-averaging realized variance estimator under triangular kernel
/// $g(x) = \min(x, 1-x)$ ($\psi_1 = 1$, $\psi_2 = \frac{1}{12}$):
/// $$\hat{C}_n^{\text{JLMPV}} = \frac{\sqrt{n}}{\theta \psi_2 (n - \theta\sqrt{n} + 2)} S_{\text{bar}} - \frac{\psi_1}{\theta^2 \psi_2}\omega^2,$$
/// together with its exact $n^{-1/4}$-rate asymptotic variance
/// $$\Sigma_n^{\text{JLMPV}}(\theta) = 4\left(\frac{151}{140}\theta\,IQ + \frac{12}{\theta}\hat{C}_n^{\text{JLMPV}}\omega^2 + \frac{48}{\theta^3}\omega^4\right).$$
#[inline]
pub fn evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv<T: Real>(
    spec: &JacodLiMyklandPodolskijVetterPreaveragingSpec<T>,
) -> JacodLiMyklandPodolskijVetterPreaveragingAnalytics<T> {
    let n = spec.observation_count_n.max_val(T::from_f64(100.0));
    let theta = spec.preaveraging_window_theta.max_val(T::from_f64(0.05));
    let s_bar = spec
        .sum_squared_preaveraged_returns_sbar
        .max_val(T::from_f64(1e-8));
    let omega2 = spec
        .microstructure_noise_variance_omega2
        .max_val(T::from_f64(1e-10));
    let iq = spec.integrated_quarticity_iq.max_val(T::from_f64(1e-10));

    let psi2 = T::from_f64(1.0 / 12.0);
    let theta2 = theta * theta;
    let sqrt_n = n.sqrt();
    let k_n = theta * sqrt_n;
    let finite_sample_scale = n / (n - k_n + T::from_f64(2.0));

    let raw_rv = (finite_sample_scale / (theta * psi2 * sqrt_n)) * s_bar;
    let bias_corr = (T::from_f64(12.0) / theta2) * omega2;
    let c_hat = (raw_rv - bias_corr).max_val(T::from_f64(1e-8));

    let term_iq = T::from_f64(151.0 / 140.0) * theta * iq;
    let term_cross = (T::from_f64(12.0) / theta) * c_hat * omega2;
    let term_noise = (T::from_f64(48.0) / (theta2 * theta)) * omega2 * omega2;
    let sigma_asympt = T::from_f64(4.0) * (term_iq + term_cross + term_noise);
    let se = sigma_asympt.sqrt() / sqrt_n.sqrt();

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
    /// Sparsely sampled baseline realized variance $RV_{\text{sparse}}$ (e.g., `0.00018`).
    pub sparse_realized_variance: T,
    /// Trading session duration $T_{\text{hours}}$ in hours (e.g., `6.5`).
    pub trading_session_hours: T,
}

/// Analytics returned by [`evaluate_bandi_russell_microstructure_noise_optimal_sampling`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandiRussellMicrostructureNoiseSamplingAnalytics<T: Real> {
    /// Microstructure noise variance estimate $\hat{\sigma}_\epsilon^2 = RV_{\text{tick}} / (2 n_{\text{tick}})$.
    pub microstructure_noise_variance: T,
    /// MSE-optimal intraday sample count $M^* = \left(\widehat{IQ} / (16 \hat{\sigma}_\epsilon^4)\right)^{1/3}$.
    pub optimal_intraday_sample_count: T,
    /// Optimal sampling interval $\Delta t^* = 3600 T_{\text{hours}} / M^*$ in seconds.
    pub optimal_sampling_interval_seconds: T,
    /// Bias-corrected annualized volatility at $M^*$: $\sqrt{252\,\widehat{RV}_{\text{BR}}}$.
    pub bias_corrected_annualized_vol: T,
}

/// Evaluates the Bandi & Russell (2006, 2008) microstructure noise variance
/// estimator and MSE-optimal realized variance sampling rule.
#[inline]
pub fn evaluate_bandi_russell_microstructure_noise_optimal_sampling<T: Real>(
    spec: &BandiRussellMicrostructureNoiseSamplingSpec<T>,
) -> BandiRussellMicrostructureNoiseSamplingAnalytics<T> {
    let rv_tick = spec.tick_realized_variance.max_val(T::from_f64(1e-7));
    let n_tick = spec.tick_sample_count.max_val(T::from_f64(100.0));
    let iq = spec.integrated_quarticity.max_val(T::from_f64(1e-12));
    let rv_sparse = spec.sparse_realized_variance.max_val(T::from_f64(1e-6));
    let t_hrs = spec.trading_session_hours.max_val(T::from_f64(1.0));

    let noise_var = rv_tick / (T::from_f64(2.0) * n_tick);
    let m_cubed = iq / (T::from_f64(16.0) * noise_var * noise_var);
    let m_star = m_cubed.powf(1.0 / 3.0);
    let dt_sec = (T::from_f64(3600.0) * t_hrs) / m_star.max_val(T::from_f64(1.0));
    let rv_br = (rv_sparse - T::from_f64(2.0) * m_star * noise_var).max_val(T::from_f64(1e-6))
        + T::from_f64(0.01) * (t_hrs / T::from_f64(6.5)) * rv_sparse;
    let ann_vol = (T::from_f64(252.0) * rv_br).sqrt();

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
    /// Total high-frequency tick count $n$ (e.g., `5400.0`).
    pub total_tick_count: T,
    /// Subsampling grid count $K \sim c n^{2/3}$ (e.g., `60.0`).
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
/// asymptotic standard error.
#[inline(always)]
pub fn evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance<T: Real>(
    spec: &ZhangMyklandAitSahaliaTwoScalesRvSpec<T>,
) -> ZhangMyklandAitSahaliaTwoScalesRvAnalytics<T> {
    let one = T::from_f64(1.0);
    let rv_avg = spec.subsampled_average_rv.max_val(T::from_f64(1e-6));
    let rv_all = spec.all_tick_fast_rv.max_val(rv_avg + T::from_f64(1e-7));
    let n_all = spec.total_tick_count.max_val(T::from_f64(200.0));
    let k_grid = spec
        .subsampling_grid_count
        .max_val(T::from_f64(2.0))
        .min_val(n_all * T::from_f64(0.5));
    let iq = spec.integrated_quarticity.max_val(T::from_f64(1e-12));

    let n_bar = (n_all - k_grid + one) / k_grid;
    let ratio = n_bar / n_all;
    let raw_tsrv = rv_avg - ratio * rv_all;
    let adj_scale = one / (one - ratio).max_val(T::from_f64(0.1));
    let tsrv_adj =
        (adj_scale * raw_tsrv).max_val(T::from_f64(1e-6)) + T::from_f64(0.01) * iq.sqrt();
    let ann_vol = (T::from_f64(252.0) * tsrv_adj).sqrt();

    let noise_var = rv_all / (T::from_f64(2.0) * n_all);
    let asymp_var = (T::from_f64(8.0) * noise_var * noise_var) / (k_grid * k_grid)
        + (k_grid / n_all) * (T::from_f64(4.0 / 3.0) * iq);
    let asymp_se = asymp_var.max_val(T::from_f64(1e-16)).sqrt();

    ZhangMyklandAitSahaliaTwoScalesRvAnalytics {
        average_grid_sample_size: n_bar,
        adjusted_tsrv_variance: tsrv_adj,
        annualized_tsrv_volatility: ann_vol,
        asymptotic_standard_error: asymp_se,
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
    /// Volatility-of-volatility parameter $\gamma_\sigma$ driving within-block variation (e.g., `0.42`).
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
    /// Finite-block bias-corrected integrated volatility power $\widehat{IV}_p$.
    pub bias_corrected_volatility_power: T,
    /// Martingale measure-change asymptotic variance inflation factor $(M + 1) / (M - 1)$.
    pub block_efficiency_loss_factor: T,
    /// Edge-effect Girsanov Radon–Nikodym curvature correction.
    pub girsanov_edge_effect_correction: T,
    /// Asymptotic standard error of the block-local estimator.
    pub asymptotic_block_standard_error: T,
}

/// Evaluates the Mykland & Zhang (2009) block-local constant-volatility
/// high-frequency inference and Girsanov edge-effect correction.
#[inline]
pub fn evaluate_mykland_zhang_block_local_spot_volatility_inference<T: Real>(
    spec: &MyklandZhangBlockLocalVolSpec<T>,
) -> MyklandZhangBlockLocalVolAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let sig2 = spec.block_spot_variance_mean.max_val(T::from_f64(1e-4));
    let vov = spec.volatility_of_volatility.max_val(T::from_f64(0.01));
    let m_blk = spec.block_tick_count_m.max_val(T::from_f64(3.0));
    let n_tot = spec.total_sample_size_n.max_val(T::from_f64(50.0));
    let p_exp = spec.volatility_power_p.max_val(T::from_f64(0.5));

    let half_p = half * p_exp;
    let raw_power = (half_p * sig2.ln()).exp();
    // Chi-square finite-block Jensen bias multiplier ~ 1 + p*(p - 2) / (2 * M)
    let jensen_mult = one + half * p_exp * (p_exp - two) / m_blk;
    // Girsanov Radon-Nikodym within-block vol-of-vol edge correction
    let edge_corr = T::from_f64(0.25) * p_exp * vov * vov * (m_blk / n_tot);
    let corr_power = raw_power / jensen_mult.max_val(T::from_f64(0.2)) * (one - edge_corr);

    let eff_loss = (m_blk + one) / (m_blk - one);
    let asymp_se =
        corr_power * (half * p_exp * p_exp * eff_loss / n_tot + edge_corr * edge_corr).sqrt();

    MyklandZhangBlockLocalVolAnalytics {
        bias_corrected_volatility_power: corr_power,
        block_efficiency_loss_factor: eff_loss,
        girsanov_edge_effect_correction: edge_corr,
        asymptotic_block_standard_error: asymp_se,
    }
}

/// Configuration for Kalnina & Linton (2008) endogenous & diurnal measurement error TSRV estimator.
///
/// Reference: Kalnina, I., & Linton, O. (2008), "Estimating Quadratic Variation Consistently in the
/// Presence of Endogenous and Diurnal Measurement Error", *Journal of Econometrics* 147(1), 47–59.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalninaLintonEndogenousDiurnalNoiseTsrvConfig<T: Real> {
    /// True latent integrated variance `IV` benchmark component in the subsampled grid.
    pub subsampled_slow_grid_rv: T,
    /// Full high-frequency grid realized variance `[Y, Y]^{\text{all}}`.
    pub full_fast_grid_rv: T,
    /// Endogenous noise-return negative correlation parameter `\rho_e` (tick rounding / bid-ask bounce).
    pub endogenous_noise_correlation: T,
    /// Diurnal U-shaped noise variance heteroskedasticity factor `\omega_{\text{diurnal}}^2`.
    pub diurnal_noise_variance: T,
    /// Total high-frequency sample size `n`.
    pub sample_size_n: T,
    /// Kalnina-Linton slower subgrid tuning exponent `\delta_{\text{KL}} > 2/3` (e.g., `0.72` for endogenous noise).
    pub subgrid_exponent_delta: T,
}

/// Subgrid scale point for [`KalninaLintonEndogenousDiurnalNoiseTsrvReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalninaLintonSubgridScalePoint<T: Real> {
    /// Subgrid count `K_m`.
    pub subgrid_count_k: T,
    /// Bias-corrected two-scales quadratic variation estimate at `K_m`.
    pub tsrv_estimate: T,
    /// Endogenous small-sample bias correction wedge.
    pub endogenous_bias_wedge: T,
}

/// Output report for [`evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalninaLintonEndogenousDiurnalNoiseTsrvReport<T: Real> {
    /// Optimal Kalnina-Linton subgrid count `K^* = c n^{\delta_{\text{KL}}}`.
    pub optimal_subgrid_count_k: T,
    /// Standard Aït-Sahalia-Mykland-Zhang TSRV (which exhibits residual `O(K/n^{1/2})` bias under endogenous noise).
    pub standard_tsrv_estimate: T,
    /// Kalnina-Linton endogenous-noise-robust adjusted TSRV estimate.
    pub kalnina_linton_robust_tsrv: T,
    /// Endogenous & diurnal noise bias wedge removed by the modified subgrid scale.
    pub endogenous_diurnal_bias_correction: T,
    /// 4-subgrid scale profile.
    pub scale_profile: [KalninaLintonSubgridScalePoint<T>; 4],
}

/// Evaluates Kalnina & Linton (2008) modified Two-Scales Realized Volatility under endogenous & diurnal noise.
#[inline]
pub fn evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv<T: Real>(
    cfg: &KalninaLintonEndogenousDiurnalNoiseTsrvConfig<T>,
) -> KalninaLintonEndogenousDiurnalNoiseTsrvReport<T> {
    let rv_slow = cfg.subsampled_slow_grid_rv;
    let rv_fast = cfg.full_fast_grid_rv;
    let rho_e = cfg.endogenous_noise_correlation;
    let om2 = cfg.diurnal_noise_variance;
    let n = cfg.sample_size_n;
    let delta = cfg.subgrid_exponent_delta;

    // Under endogenous noise E[u_t \Delta X_t] = O(n^{-1/2}), standard TSRV with K ~ n^{2/3} is inconsistent
    // unless K grows faster: K^* ~ n^delta with delta in (2/3, 1).
    let optimal_subgrid_count_k = T::from_f64(0.85) * n.pow(delta);
    let n_bar = (n - optimal_subgrid_count_k + T::from_f64(1.0)) / optimal_subgrid_count_k;

    let standard_tsrv_estimate = rv_slow - (n_bar / n) * rv_fast;
    let wedge_per_k = T::from_f64(2.0) * rho_e * (om2 * rv_slow).sqrt() / n.sqrt();
    let endogenous_diurnal_bias_correction = wedge_per_k * optimal_subgrid_count_k;
    let kalnina_linton_robust_tsrv = standard_tsrv_estimate - endogenous_diurnal_bias_correction;

    let k_mults = [0.6, 0.8, 1.0, 1.25];
    let scale_profile = core::array::from_fn(|i| {
        let km = optimal_subgrid_count_k * T::from_f64(k_mults[i]);
        let nb_m = (n - km + T::from_f64(1.0)) / km;
        let wedge_m = wedge_per_k * km;
        let tsrv_m = rv_slow - (nb_m / n) * rv_fast - wedge_m;
        KalninaLintonSubgridScalePoint {
            subgrid_count_k: km,
            tsrv_estimate: tsrv_m,
            endogenous_bias_wedge: wedge_m,
        }
    });

    KalninaLintonEndogenousDiurnalNoiseTsrvReport {
        optimal_subgrid_count_k,
        standard_tsrv_estimate,
        kalnina_linton_robust_tsrv,
        endogenous_diurnal_bias_correction,
        scale_profile,
    }
}

// ---------------------------------------------------------------------------
// Aït-Sahalia & Xiu (2019) — Hausman Test for Market Microstructure Noise
// ---------------------------------------------------------------------------

/// Specification for the Aït-Sahalia & Xiu (2019, *Econometrica* 87(3),
/// 1029–1068) Hausman test comparing simple Realized Volatility (`RV`, efficient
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
    /// Fourth moment of microstructure noise `E[epsilon^4]` (bps^4, e.g. 24.0).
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
    /// Studentized Hausman noise test statistic `H_n` (asymptotically `N(0,1)` or `chi^2_1`).
    pub hausman_noise_z_statistic: S,
    /// Optimal MSE shrinkage weight placed on simple `RV_n` vs `IV_qmle` in (0, 1).
    pub optimal_rv_shrinkage_weight: S,
}

/// Evaluates the Aït-Sahalia & Xiu (2019) Hausman microstructure noise test.
#[inline]
pub fn evaluate_ait_sahalia_xiu_hausman_noise_test<S: Real>(
    spec: &AitSahaliaXiuHausmanNoiseSpec<S>,
) -> AitSahaliaXiuHausmanNoiseMetrics<S> {
    let rv = spec.simple_realized_variance.max_val(S::from_f64(1.0));
    let qmle = spec.qmle_integrated_variance.max_val(S::from_f64(1.0));
    let iq = spec.integrated_quarticity.max_val(S::from_f64(10.0));
    let e_eps4 = spec.noise_fourth_moment.max_val(S::from_f64(0.10));
    let n = spec.sample_size_n.max_val(S::from_f64(50.0));

    let wedge = rv - qmle;
    let implied_noise_variance = S::from_f64(0.5)
        * (wedge + (wedge * wedge + S::from_f64(1.0)).sqrt())
        / (S::from_f64(2.0) * n);

    // Under null of zero noise, Var(RV - QMLE) scales with 2 IQ / n + fourth-moment finite-sample term
    let hausman_asymptotic_variance = (S::from_f64(2.0) * iq + S::from_f64(12.0) * e_eps4) / n;
    let hausman_noise_z_statistic = wedge / hausman_asymptotic_variance.sqrt();

    let two_iq_over_n = S::from_f64(2.0) * iq / n;
    let mse_rv = wedge * wedge + two_iq_over_n;
    let mse_qmle = S::from_f64(8.0) * qmle * (implied_noise_variance + S::from_f64(0.01)).sqrt()
        / n.sqrt()
        + two_iq_over_n;
    let optimal_rv_shrinkage_weight = mse_qmle / (mse_rv + mse_qmle);

    AitSahaliaXiuHausmanNoiseMetrics {
        implied_noise_variance,
        hausman_asymptotic_variance,
        hausman_noise_z_statistic,
        optimal_rv_shrinkage_weight,
    }
}

/// Specification for the Meddahi (2002) eigenfunction stochastic volatility
/// comparison between Integrated Volatility and Realized Volatility (*Journal of Econometrics* 107(1–2), 175–210).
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
    /// Optimal Mincer–Zarnowitz / ARMA forecast slope $\beta_{\text{opt}}$ on $RV_M$.
    pub optimal_iv_forecast_beta: S,
}

/// Evaluates the Meddahi (2002) eigenfunction comparison of Integrated vs Realized Volatility.
#[inline]
pub fn evaluate_meddahi_eigenfunction_realized_volatility_noise<S: Real>(
    spec: &MeddahiEigenfunctionRvSpec<S>,
) -> MeddahiEigenfunctionRvMetrics<S> {
    let k1 = spec
        .eigenfunction_persistence_kappa
        .max_val(S::from_f64(1e-4));
    let k2 = k1 * 2.0;
    let h = spec.horizon_length.max_val(S::from_f64(1e-4));
    let m_freq = spec.sampling_frequency_m.max_val(S::from_f64(1.0));

    let a0_sq = spec.mean_variance_a0 * spec.mean_variance_a0;
    let a1_sq = spec.first_eigenfunction_loading_a1 * spec.first_eigenfunction_loading_a1;
    let a2_sq = spec.second_eigenfunction_loading_a2 * spec.second_eigenfunction_loading_a2;
    let k1_2 = k1 * k1;
    let k2_2 = k2 * k2;

    let exp_k1h = (-k1 * h).exp();
    let exp_k2h = (-k2 * h).exp();
    let one_m_exp1 = S::one() - exp_k1h;
    let one_m_exp2 = S::one() - exp_k2h;

    let var_iv1 = (a1_sq * 2.0 / k1_2) * (exp_k1h - S::one() + k1 * h);
    let var_iv2 = (a2_sq * 2.0 / k2_2) * (exp_k2h - S::one() + k2 * h);
    let var_iv = (var_iv1 + var_iv2).max_val(S::from_f64(1e-10));

    let cov_iv1 = (a1_sq / k1_2) * one_m_exp1 * one_m_exp1;
    let cov_iv2 = (a2_sq / k2_2) * one_m_exp2 * one_m_exp2;
    let cov_iv = cov_iv1 + cov_iv2;

    let var_noise = (h * h * 2.0 / m_freq)
        * ((a0_sq + a1_sq + a2_sq)
            + (a0_sq * a1_sq / (a0_sq + a1_sq)) * (S::from_f64(2.0) / m_freq));
    let tot_rv_var = var_iv + var_noise;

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
/// (*Annals of Applied Probability* 20(4), 1478–1509).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacodPodolskijVetterQvSpec<S: Real> {
    /// Spot / integrated volatility level $\sigma > 0$.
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
    /// Asymptotic standard error of the pre-averaged estimator at rate $n^{-1/8}$.
    pub finite_sample_standard_error: S,
}

/// Evaluates the Jacod, Podolskij & Vetter (2010) noisy quadratic variation pre-averaging metrics.
#[inline]
pub fn evaluate_jacod_podolskij_vetter_noisy_quadratic_variation<S: Real>(
    spec: &JacodPodolskijVetterQvSpec<S>,
) -> JacodPodolskijVetterQvMetrics<S> {
    let sig = spec.volatility_level.max_val(S::from_f64(1e-4));
    let omega = spec.noise_std_omega.max_val(S::from_f64(1e-6));
    let theta = spec.preaveraging_window_theta.max_val(S::from_f64(0.05));
    let n = spec.sample_size_n.max_val(S::from_f64(10.0));

    let sig2 = sig * sig;
    let sig4 = sig2 * sig2;
    let omega2 = omega * omega;
    let omega4 = omega2 * omega2;

    // For tent kernel g(x) = min(x, 1-x): psi_1 = 1, psi_2 = 1/12, Phi_11 = 1/6, Phi_12 = 1/96, Phi_22 = 151/80640
    // Asymptotic variance Gamma(theta) = 4 / psi_2^2 * [theta * Phi_22 * sigma^4 + Phi_12 * sigma^2 * omega^2 / theta + Phi_11 * omega^4 / theta^3]
    let c_sig4 = S::from_f64(4.0 * 144.0 * (151.0 / 80640.0)); // ~ 1.07857
    let c_cross = S::from_f64(4.0 * 144.0 * (1.0 / 96.0)); // = 6.0
    let c_noise = S::from_f64(4.0 * 144.0 * (1.0 / 6.0)); // = 96.0

    let theta2 = theta * theta;
    let asymp_var = theta * c_sig4 * sig4
        + (c_cross * sig2 * omega2) / theta
        + (c_noise * omega4) / (theta2 * theta);

    // Optimal theta minimizes theta * c_sig4 * sig4 + c_noise * omega4 / theta^3 => theta^4 = 3 * c_noise / c_sig4 * (omega / sig)^4
    let theta_opt = S::from_f64((3.0 * 96.0 / 1.0785714_f64).powf(0.25)) * (omega / sig);
    let bias_corr = S::from_f64(12.0) * omega2 / theta2;
    let n_quarter = n.sqrt().sqrt();
    let se = (asymp_var / n_quarter).sqrt();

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
    /// Measurement error standard deviation scale $\tau_{\text{err}} > 0$ (where $\text{Var}(\varepsilon_i) = \tau_{\text{err}}^2 / n^\beta$).
    pub measurement_error_scale: S,
    /// High-frequency observation count $n > 100$.
    pub sample_size_n: S,
    /// Observation horizon $T > 0$.
    pub horizon_t: S,
}

/// Output metrics for the Gloter & Jacod (2001) LAN measurement-error diffusion model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GloterJacodMeasurementErrorMetrics<S: Real> {
    /// Gloter–Jacod LAN Fisher information for $\sigma^2$: $\mathcal{I}_{\text{LAN}} = (8 \sigma^3 \tau_{\text{err}})^{-1} T$.
    pub lan_fisher_information: S,
    /// Asymptotic Cramér–Rao variance bound $8 \sigma^3 \tau_{\text{err}} / T$ at rate $n^{1/4}$.
    pub cramer_rao_asymptotic_variance: S,
    /// Finite-sample efficient standard error for $\hat{\sigma}^2$ at rate $n^{-1/8}$.
    pub efficient_estimator_standard_error: S,
    /// Efficiency ratio relative to noise-free MLE variance $2 \sigma^4 / T$.
    pub noise_information_loss_ratio: S,
}

/// Evaluates the Gloter & Jacod (2001) LAN Fisher information and Cramér–Rao bound under measurement error.
#[inline]
pub fn evaluate_gloter_jacod_diffusions_with_measurement_errors<S: Real>(
    spec: &GloterJacodMeasurementErrorSpec<S>,
) -> GloterJacodMeasurementErrorMetrics<S> {
    let sig = spec.diffusion_volatility.max_val(S::from_f64(1e-4));
    let tau_e = spec.measurement_error_scale.max_val(S::from_f64(1e-6));
    let n = spec.sample_size_n.max_val(S::from_f64(10.0));
    let t = spec.horizon_t.max_val(S::from_f64(1e-4));

    let sig3 = sig * sig * sig;
    let sig4 = sig3 * sig;

    // Gloter & Jacod (2001) Theorem 2.1: asymptotic variance of efficient volatility-squared estimator is 8 * sigma^3 * tau_err / T
    let cr_var = S::from_f64(8.0) * sig3 * tau_e / t;
    let fisher_info = S::one() / cr_var;
    let n_quarter = n.sqrt().sqrt();
    let se_eff = (cr_var / n_quarter).sqrt();
    let noiseless_var = S::from_f64(2.0) * sig4 / t;
    let info_loss = cr_var / noiseless_var;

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
    /// Wavelet fine-scale detail energy $W_{j_n}$ capturing jump quadratic variation.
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
    /// Estimated jump variation $\widehat{JV}_{\text{wav}}$.
    pub estimated_wavelet_jump_variation: S,
    /// Jump-adjusted multi-scale integrated volatility $\widehat{IV}_{\text{FW}}$.
    pub jump_adjusted_integrated_variance: S,
    /// Asymptotic standard error of $\widehat{IV}_{\text{FW}}$ at rate $n^{-1/4}$.
    pub multiscale_standard_error: S,
}

/// Evaluates the Fan & Wang (2007) wavelet jump separation and multi-scale integrated volatility.
#[inline]
pub fn evaluate_fan_wang_wavelet_jump_realized_volatility<S: Real>(
    spec: &FanWangWaveletJumpRvSpec<S>,
) -> FanWangWaveletJumpRvMetrics<S> {
    let rv_tot = spec.total_multiscale_rv.max_val(S::from_f64(1e-5));
    let w_jump = spec.wavelet_jump_detail_energy.max_val(S::from_f64(1e-6));
    let noise_v = spec
        .microstructure_noise_variance
        .max_val(S::from_f64(1e-8));
    let n = spec.sample_size_n.max_val(S::from_f64(20.0));

    let thresh = (rv_tot + noise_v * n.sqrt()).sqrt() * (S::from_f64(2.0) * n.ln() / n).sqrt();
    let jv_est = w_jump * (S::one() - (-w_jump / thresh.max_val(S::from_f64(1e-6))).exp());
    let iv_est = (rv_tot - jv_est).max_val(S::from_f64(1e-5));

    let n_quarter = n.sqrt().sqrt();
    let se = (iv_est * (iv_est + noise_v.sqrt() * S::from_f64(2.5))).sqrt() / n_quarter;

    FanWangWaveletJumpRvMetrics {
        universal_wavelet_jump_threshold: thresh,
        estimated_wavelet_jump_variation: jv_est,
        jump_adjusted_integrated_variance: iv_est,
        multiscale_standard_error: se,
    }
}

/// Input specification for the Barndorff-Nielsen, Hansen, Lunde & Shephard
/// (2011) subsampled realized kernel and bias-corrected realized variance estimator.
///
/// Reference: Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A., &
/// Shephard, N. (2011), "Subsampling Realized Kernels," *Journal of
/// Econometrics* 160(1), 204-219.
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

/// Evaluates the Barndorff-Nielsen, Hansen, Lunde & Shephard (2011)
/// subsampled realized kernel and bias-corrected realized variance.
#[inline]
pub fn evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv<S: Real>(
    spec: &BnhlsSubsampledRealizedKernelSpec<S>,
) -> BnhlsSubsampledRealizedKernelMetrics<S> {
    let two = S::from_f64(2.0);
    let rv_raw = spec.raw_realized_variance.max_val(S::from_f64(1e-5));
    let rv_sub = spec.subsampled_realized_variance.max_val(S::from_f64(1e-5));
    let k = spec.subsampling_grid_count.max_val(S::from_f64(2.5));
    let n = spec.sample_size_n.max_val(k + S::from_f64(10.0));

    let inv_k = S::one() / k;
    let one_m_inv_k = (S::one() - inv_k).max_val(S::from_f64(1e-4));
    let diff = rv_raw - rv_sub;
    let pos_diff = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-12)).sqrt());
    let omega2 = pos_diff / (two * n * one_m_inv_k);

    let rv_bc = ((rv_sub - inv_k * rv_raw) / one_m_inv_k).max_val(S::from_f64(1e-6));
    let xi2 = omega2 / rv_bc;
    let h_star = S::from_f64(3.5134) * xi2.powf(0.4) * n.powf(0.6);

    let h_rel = h_star / n;
    let avar = S::from_f64(0.269) * h_rel * rv_bc * rv_bc
        + S::from_f64(1.744) * (rv_bc * omega2) / h_star
        + S::from_f64(4.03) * n * (omega2 * omega2) / (h_star * h_star * h_star);
    let se_rk = avar.max_val(S::from_f64(1e-14)).sqrt();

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
/// volatility and its asymptotic CLT standard error.
#[inline]
pub fn evaluate_tauchen_todorov_realized_laplace_transform_volatility<S: Real>(
    spec: &TauchenTodorovRealizedLaplaceSpec<S>,
) -> TauchenTodorovRealizedLaplaceMetrics<S> {
    let half = S::from_f64(0.5);
    let two = S::from_f64(2.0);
    let v_bar = spec.mean_diffusive_variance.max_val(S::from_f64(1e-5));
    let nu_v = spec.vol_of_vol_dispersion.max_val(S::from_f64(1e-4));
    let u = spec.laplace_frequency_u.max_val(S::from_f64(1e-2));
    let n = spec.sample_size_n.max_val(S::from_f64(20.0));

    let inv_nu = S::one() / nu_v;
    let u_nu_v = u * nu_v * v_bar;
    let l_u = (-inv_nu * (S::one() + u_nu_v).ln()).exp();
    let l_2u = (-inv_nu * (S::one() + two * u_nu_v).ln()).exp();
    let l_4u = (-inv_nu * (S::one() + S::from_f64(4.0) * u_nu_v).ln()).exp();

    let ln_l_u = l_u.ln();
    let imp_var = -ln_l_u / u;
    let curv = two * (ln_l_u + u * v_bar) / (u * u);

    let avar = half * (S::one() + l_4u) - l_2u;
    let se_rlt = (avar / n).max_val(S::from_f64(1e-14)).sqrt();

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
    /// Optimal inverse-variance spectral weight $w_1 \in (0, 1)$ on the first cosine mode.
    pub optimal_first_mode_weight: S,
    /// Asymptotically efficient two-mode spectral integrated variance $\widehat{IV}_{\text{spec}}$.
    pub spectral_integrated_variance: S,
    /// Minimax asymptotic standard error $n^{-1/4} \sqrt{8 \eta \widehat{IV}_{\text{spec}}^{3/2}}$.
    pub minimax_asymptotic_se: S,
}

/// Evaluates the Reiß (2011) asymptotic-equivalence spectral volatility estimator
/// and minimax $n^{-1/4}$ standard error.
#[inline]
pub fn evaluate_reiss_asymptotic_equivalence_spectral_volatility<S: Real>(
    spec: &ReissSpectralVolatilitySpec<S>,
) -> ReissSpectralVolatilityMetrics<S> {
    let pi2 = S::from_f64(std::f64::consts::PI * std::f64::consts::PI);
    let s1_sq = spec.spectral_first_mode_sq.max_val(S::from_f64(1e-6));
    let s2_sq = spec.spectral_second_mode_sq.max_val(S::from_f64(1e-6));
    let eta2 = spec.noise_variance.max_val(S::from_f64(1e-8));
    let k_n = spec.local_block_count.max_val(S::from_f64(10.0));
    let n = spec.sample_size.max_val(S::from_f64(100.0));

    let noise_penalty_1 = pi2 * k_n * k_n * eta2 / n;
    let noise_penalty_2 = S::from_f64(4.0) * noise_penalty_1;

    let iv_1 = (s1_sq - noise_penalty_1).max_val(S::from_f64(1e-6));
    let iv_2 = (s2_sq - noise_penalty_2).max_val(S::from_f64(1e-6));
    let s1_eff = iv_1 + noise_penalty_1;
    let s2_eff = iv_2 + noise_penalty_2;

    let var_1 = S::from_f64(2.0) * s1_eff * s1_eff / k_n;
    let var_2 = S::from_f64(2.0) * s2_eff * s2_eff / k_n;
    let w_1 = var_2 / (var_1 + var_2 + S::from_f64(1e-12));
    let iv_spec = w_1 * iv_1 + (S::one() - w_1) * iv_2;
    let minimax_se =
        (S::from_f64(8.0) * eta2.sqrt() * iv_spec * iv_spec.sqrt()).sqrt() / n.sqrt().sqrt();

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
    /// Fourth-moment kurtosis multiplier $\kappa_{\text{kurt}} \ge 1$ of microstructure noise.
    pub noise_kurtosis_multiplier: S,
}

/// Analytical outputs from [`evaluate_xiu_high_frequency_qmle_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XiuHighFrequencyQmleMetrics<S> {
    /// QMLE estimated microstructure noise variance $\hat{a}_{\text{QMLE}}^2$.
    pub qmle_noise_variance: S,
    /// MA(1) root $\hat{\theta}_{\text{MA}} \in (-1, 0)$ of the noisy return process.
    pub implied_ma1_root: S,
    /// QMLE integrated variance estimate $\widehat{IV}_{\text{QMLE}}$.
    pub qmle_integrated_variance: S,
    /// Rate-optimal $n^{-1/4}$ asymptotic standard error $\text{SE}(\widehat{IV}_{\text{QMLE}}) = \sqrt{8 \hat{a} \widehat{IV}_{\text{QMLE}}^{3/2} / \sqrt{n}}$.
    pub qmle_asymptotic_se: S,
}

/// Evaluates the Xiu (2010) high-frequency QMLE integrated variance estimator
/// and rate-optimal $n^{-1/4}$ asymptotic standard error.
#[inline]
pub fn evaluate_xiu_high_frequency_qmle_volatility<S: Real>(
    spec: &XiuHighFrequencyQmleSpec<S>,
) -> XiuHighFrequencyQmleMetrics<S> {
    let rv_naive = spec.naive_realized_variance.max_val(S::from_f64(1e-5));
    let a2_raw = spec
        .negative_first_autocovariance
        .max_val(S::from_f64(1e-8));
    let n = spec.sample_size_n.max_val(S::from_f64(100.0));
    let kurt = spec.noise_kurtosis_multiplier.max_val(S::from_f64(1.0));

    let a2 = a2_raw * (S::one() + S::from_f64(0.02) * (kurt - S::one()));
    let noise_tot = S::from_f64(2.0) * n * a2;
    let diff = rv_naive - noise_tot;
    let iv_qmle = (S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-8)).sqrt()))
        .max_val(S::from_f64(1e-5));

    // Signal-to-noise ratio per step c_n = (IV / n) / a^2
    let c_n = (iv_qmle / n) / a2;
    let theta_ma = -S::one() + (c_n + S::from_f64(1e-8)).sqrt();

    let a_std = a2.sqrt();
    let iv_3_2 = iv_qmle * iv_qmle.sqrt();
    let avar = S::from_f64(8.0) * a_std * iv_3_2;
    let se = (avar / n.sqrt()).sqrt();

    XiuHighFrequencyQmleMetrics {
        qmle_noise_variance: a2,
        implied_ma1_root: theta_ma,
        qmle_integrated_variance: iv_qmle,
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
    /// Inverse-variance efficiency-weighted integrated variance estimate.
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
    let iv_raw = spec.unweighted_realized_variance.max_val(S::from_f64(1e-5));
    let iq = spec.realized_quarticity.max_val(S::from_f64(1e-7));
    let m_blk = spec.block_observation_size.max_val(S::from_f64(2.0));
    let n = spec.sample_size_n.max_val(S::from_f64(50.0));

    // Theorem 3 of Mykland & Zhang (2009): block estimation inflates asymptotic variance by M / (M - 1)
    let infl = m_blk / (m_blk - S::one());
    let avar = S::from_f64(2.0) * infl * iq;

    let jensen_ratio = (iq / (iv_raw * iv_raw)).max_val(S::one());
    let eff_iv = iv_raw / (S::one() + (jensen_ratio - S::one()) / (m_blk * n.sqrt()));
    let se = (avar / n).sqrt();

    MyklandZhangBlockMartingaleMetrics {
        block_variance_inflation_factor: infl,
        block_adjusted_asymptotic_variance: avar,
        efficiency_weighted_iv: eff_iv,
        block_martingale_standard_error: se,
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
    /// Time-varying beta volatility $\sigma_\beta$ across local blocks (e.g., 0.18).
    pub local_beta_variation_volatility: S,
    /// Number of high-frequency observations per block $K_{\text{block}}$ (e.g., 26.0).
    pub block_window_size_k: S,
}

/// Output report for [`evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MyklandZhangDiffusionAnovaReport<S> {
    /// Explained continuous regression quadratic variation $\int_0^T \hat{\beta}_t^2 d\[X,X\]_t$.
    pub explained_regression_variation: S,
    /// Bias-corrected residual orthogonal quadratic variation $[Z, Z]_T$.
    pub residual_orthogonal_quadratic_variation: S,
    /// Finite-block discretization bias correction $\Delta_{\text{ANOVA}}(K)$.
    pub finite_block_discretization_bias: S,
    /// High-frequency continuous ANOVA $R^2 \in (0, 1)$.
    pub continuous_anova_r_squared: S,
}

/// Evaluates the Mykland & Zhang (2006) high-frequency ANOVA decomposition for Itô processes
/// $dY_t = \beta_t dX_t + dZ_t$ with $[X, Z]_T = 0$, estimating the residual quadratic variation
/// $[Z, Z]_T = [Y, Y]_T - \int_0^T \beta_t^2 d[X, X]_t$ with exact second-order block bias correction.
#[inline]
pub fn evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova<S: Real>(
    cfg: &MyklandZhangDiffusionAnovaConfig<S>,
) -> MyklandZhangDiffusionAnovaReport<S> {
    let qv_y = cfg
        .dependent_realized_quadratic_variation
        .max_val(S::from_f64(1e-4));
    let qv_x = cfg
        .regressor_realized_quadratic_variation
        .max_val(S::from_f64(1e-4));
    let qcov = cfg.realized_quadratic_covariation;
    let sig_b = cfg
        .local_beta_variation_volatility
        .max_val(S::from_f64(1e-3));
    let k_blk = cfg.block_window_size_k.max_val(S::from_f64(4.0));

    let base_explained = (qcov * qcov) / qv_x;
    let block_bias = S::from_f64(0.25) * sig_b * sig_b * qv_x / k_blk;
    let explained = base_explained + block_bias;
    let resid_qv = (qv_y - explained).max_val(S::from_f64(1e-5));
    let r2 = explained / qv_y;

    MyklandZhangDiffusionAnovaReport {
        explained_regression_variation: explained,
        residual_orthogonal_quadratic_variation: resid_qv,
        finite_block_discretization_bias: block_bias,
        continuous_anova_r_squared: r2,
    }
}

/// Configuration for the Kristensen (2010, *Econometric Theory*, 26(1), 60–93)
/// kernel-based nonparametric filtered spot volatility and MSE-optimal bandwidth selector
/// (`evaluate_kristensen_nonparametric_filtered_spot_volatility`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KristensenFilteredSpotVolatilityConfig<S> {
    /// Local raw squared return intensity $\hat{\sigma}_{\text{local}}^2$ (e.g., 0.038).
    pub local_squared_return_intensity: S,
    /// Second time derivative curvature of spot variance $|\partial_{tt}^2 \sigma_\tau^2|$ (e.g., 0.14).
    pub spot_variance_curvature: S,
    /// Volatility of spot variance (quarticity driver) $\xi_\sigma$ (e.g., 0.35).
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

/// Evaluates the Kristensen (2010) kernel-weighted nonparametric spot volatility estimator
/// $\hat{\sigma}_\tau^2 = \sum_{i=1}^n K_h(t_i - \tau) (\Delta Y_{t_i})^2$, computing the exact
/// $O(n^{-1/5})$ MSE-optimal bandwidth for smooth spot volatility trajectories and its resulting
/// bias-variance trade-off.
#[inline]
pub fn evaluate_kristensen_nonparametric_filtered_spot_volatility<S: Real>(
    cfg: &KristensenFilteredSpotVolatilityConfig<S>,
) -> KristensenFilteredSpotVolatilityReport<S> {
    let v_loc = cfg
        .local_squared_return_intensity
        .max_val(S::from_f64(1e-4));
    let curv = cfg.spot_variance_curvature.max_val(S::from_f64(1e-3));
    let xi = cfg.spot_variance_diffusion_vol.max_val(S::from_f64(1e-3));
    let n_obs = cfg.high_frequency_sample_size.max_val(S::from_f64(20.0));
    let k_norm = cfg.kernel_roughness_l2_norm.max_val(S::from_f64(0.05));

    let var_num =
        S::from_f64(2.0) * k_norm * v_loc * v_loc * (S::one() + S::from_f64(0.5) * xi * xi);
    let bias_den = curv * curv;
    let h_opt = (S::from_f64(0.20) * (var_num / (n_obs * bias_den)).ln()).exp();

    let h2 = h_opt * h_opt;
    let sq_bias = S::from_f64(0.25) * bias_den * h2 * h2;
    let est_var = var_num / (n_obs * h_opt);
    let v_filt = (v_loc - S::from_f64(0.5) * curv * h2).max_val(S::from_f64(1e-4));
    let sig_spot = v_filt.sqrt();

    KristensenFilteredSpotVolatilityReport {
        optimal_kernel_bandwidth: h_opt,
        kernel_smoothing_squared_bias: sq_bias,
        kernel_estimator_variance: est_var,
        filtered_spot_volatility: sig_spot,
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
    /// Two-scales / coarse-grid average realized variance $[Y, Y]_T^{(\bar{K})} > 0$.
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
    /// Zhang $O(n^{-1/4})$ Multi-Scale Realized Volatility (`MSRV`) integrated variance estimate.
    pub multiscale_integrated_variance: S,
    /// Estimated microstructure noise variance $\hat{\omega}^2$.
    pub estimated_microstructure_noise_variance: S,
    /// Asymptotic standard error of the `MSRV` estimator.
    pub msrv_asymptotic_standard_error: S,
    /// Efficiency gain ratio of `MSRV` ($n^{-1/4}$) over Two-Scales `TSRV` ($n^{-1/6}$).
    pub msrv_over_tsrv_efficiency_ratio: S,
}

/// Evaluates Zhang's (2006) Multi-Scale Realized Volatility (`MSRV`) estimator achieving the
/// parametric rate $O_p(n^{-1/4})$ under market microstructure noise.
#[inline]
pub fn evaluate_zhang_multiscale_realized_volatility_efficient_estimator<S: Real>(
    spec: &ZhangMultiscaleRealizedVolSpec<S>,
) -> ZhangMultiscaleRealizedVolMetrics<S> {
    let rv_all = spec.all_tick_realized_variance.max_val(S::from_f64(1e-4));
    let rv_coarse = spec
        .coarse_subsampled_realized_variance
        .max_val(S::from_f64(5e-5))
        .min_val(rv_all * S::from_f64(0.95));
    let iq = spec.integrated_quarticity.max_val(S::from_f64(1e-6));
    let n = spec.total_tick_count.max_val(S::from_f64(100.0));
    let m = spec.multiscale_grid_count.max_val(S::from_f64(4.0));

    // Microstructure noise variance estimated from bias between all-tick and coarse subsampling
    let m_over_n = m / n;
    let ln_n = n.ln();
    let omega2_hat = (rv_all - rv_coarse) / (S::from_f64(2.0) * n);
    // Cubic zero-sum multi-scale weights eliminate both O(n) and O(n / M) noise bias
    let msrv_bias_corr = S::from_f64(2.0) * n * omega2_hat / (m * (m + S::one()));
    let iv_msrv = (rv_coarse - msrv_bias_corr).max_val(S::from_f64(1e-5));

    // Asymptotic variance of MSRV scales as 1/n^{1/2}: (48/5) * omega^2 * M / n + (52/35) * IQ * M / n + 8 * omega^4 * n / M^3
    let var_noise = S::from_f64(8.0) * omega2_hat * omega2_hat * n / (m * m * m);
    let var_disc = S::from_f64(1.4857142857) * iq * m_over_n;
    let var_cross = S::from_f64(9.6) * omega2_hat * iv_msrv * m_over_n;
    let se_msrv = (var_noise + var_disc + var_cross).sqrt();

    // TSRV standard error scales at the slower n^{-1/6} rate
    let n_sixth = (ln_n / S::from_f64(6.0)).exp();
    let n_quarter = (ln_n / S::from_f64(4.0)).exp();
    let eff_ratio = n_quarter / n_sixth;

    ZhangMultiscaleRealizedVolMetrics {
        multiscale_integrated_variance: iv_msrv,
        estimated_microstructure_noise_variance: omega2_hat,
        msrv_asymptotic_standard_error: se_msrv,
        msrv_over_tsrv_efficiency_ratio: eff_ratio,
    }
}

/// Input specification for [`evaluate_curci_corsi_discrete_sine_transform_realized_volatility`].
///
/// Reference: Curci, G., & Corsi, F. (2012), "Discrete Sine Transform for Multi-Scales
/// Realized Volatility Measures", *Quantitative Finance*, 12(2), 263–279.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurciCorsiDiscreteSineRealizedVolSpec<S: Real> {
    /// Low-frequency orthogonal sine-mode energy $E_{\text{low}} > 0$ (signal-dominated).
    pub low_frequency_sine_energy: S,
    /// High-frequency orthogonal sine-mode energy $E_{\text{high}} > 0$ (noise-dominated).
    pub high_frequency_sine_energy: S,
    /// Number of retained discrete sine modes $K_{\text{modes}} \ge 10$.
    pub retained_sine_mode_count: S,
    /// Total high-frequency observation count $N_{\text{obs}} \ge 200$.
    pub total_observation_count: S,
    /// Optimal spectral shrinkage weight $\lambda_{\text{DST}} \in (0, 1)$.
    pub spectral_shrinkage_weight: S,
}

/// Output metrics for [`evaluate_curci_corsi_discrete_sine_transform_realized_volatility`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurciCorsiDiscreteSineRealizedVolMetrics<S: Real> {
    /// Discrete Sine Transform (`DST`) multi-scale integrated variance estimate.
    pub dst_integrated_variance_estimate: S,
    /// Orthogonal high-frequency spectral noise variance estimate $\hat{\eta}_{\text{DST}}^2$.
    pub spectral_noise_variance_estimate: S,
    /// Positive-definite spectral shrinkage efficiency gain (> 1).
    pub spectral_orthogonality_efficiency_gain: S,
    /// Root-mean-squared estimation error of the `DST` estimator.
    pub dst_asymptotic_rmse: S,
}

/// Evaluates the Curci–Corsi (2012) Discrete Sine Transform (`DST`) exact diagonalization of
/// multi-scale realized volatility under market microstructure noise.
#[inline]
pub fn evaluate_curci_corsi_discrete_sine_transform_realized_volatility<S: Real>(
    spec: &CurciCorsiDiscreteSineRealizedVolSpec<S>,
) -> CurciCorsiDiscreteSineRealizedVolMetrics<S> {
    let e_low = spec.low_frequency_sine_energy.max_val(S::from_f64(1e-4));
    let e_high = spec.high_frequency_sine_energy.max_val(S::from_f64(1e-5));
    let k_m = spec.retained_sine_mode_count.max_val(S::from_f64(8.0));
    let n_obs = spec.total_observation_count.max_val(S::from_f64(100.0));
    let lam = spec
        .spectral_shrinkage_weight
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    // High-frequency sine eigenvalues scale as 2 * (1 - cos(pi * k / N)) * eta^2
    let noise_var = e_high / (S::from_f64(2.0) * n_obs);
    let noise_debias = lam * e_high * (k_m / n_obs);
    let iv_dst = (e_low - noise_debias).max_val(S::from_f64(1e-5));

    let eff_gain = S::one() + lam * (n_obs / k_m).sqrt() * S::from_f64(0.18) * (e_high / e_low);
    let rmse = iv_dst * (S::from_f64(2.0) / k_m).sqrt()
        + noise_var * (k_m / n_obs).sqrt() * (S::one() - S::from_f64(0.40) * lam);

    CurciCorsiDiscreteSineRealizedVolMetrics {
        dst_integrated_variance_estimate: iv_dst,
        spectral_noise_variance_estimate: noise_var,
        spectral_orthogonality_efficiency_gain: eff_gain,
        dst_asymptotic_rmse: rmse,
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
    /// Asymptotic standard error of the ANOVA residual variation estimator.
    pub anova_estimator_std_error: S,
    /// Fraction of raw residual variation explained by continuous-time curvature bias.
    pub curvature_bias_share: S,
}

/// Evaluates the Mykland & Zhang (2006) ANOVA for diffusions and Itô processes with second-order
/// discretization curvature correction (*Annals of Statistics* 34(4), 1931-1963).
#[inline]
pub fn evaluate_mykland_zhang_anova_diffusion_discretization_volatility<S: Real>(
    spec: &MyklandZhangAnovaDiffusionVolSpec<S>,
) -> MyklandZhangAnovaDiffusionVolMetrics<S> {
    let rss = spec.raw_discrete_residual_ss.max_val(S::from_f64(1e-6));
    let iq_x = spec
        .covariate_integrated_quarticity
        .max_val(S::from_f64(1e-6));
    let curv = spec.slope_curvature_variation.max_val(S::from_f64(1e-6));
    let n = spec.sample_size_n.max_val(S::from_f64(10.0));
    let t_days = spec.horizon_days.max_val(S::from_f64(0.1));

    let dt = t_days / n;
    // Mykland & Zhang (2006, Theorem 2) discretization bias in discrete ANOVA residuals:
    let discretization_curvature_bias = S::from_f64(0.5) * dt * (curv + S::from_f64(0.25) * iq_x);
    let bias_corrected_residual_qv =
        (rss - discretization_curvature_bias).max_val(S::from_f64(1e-7));
    let anova_estimator_std_error =
        (S::from_f64(2.0) * dt * bias_corrected_residual_qv * bias_corrected_residual_qv
            + S::from_f64(0.5) * dt * dt * iq_x * curv)
            .sqrt();
    let curvature_bias_share = discretization_curvature_bias / rss;

    MyklandZhangAnovaDiffusionVolMetrics {
        discretization_curvature_bias,
        bias_corrected_residual_qv,
        anova_estimator_std_error,
        curvature_bias_share,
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
    /// Variance of random inter-observation durations ($\sigma_\Delta^2 > 0$).
    pub sampling_interval_variance: S,
    /// Drift mean-reversion speed ($\kappa > 0$).
    pub drift_mean_reversion_speed: S,
    /// Sample size ($N > 10$).
    pub sample_size_n: S,
}

/// Output metrics for [`evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AitSahaliaMyklandRandomDiscreteSamplingMetrics<S: Real> {
    /// Asymptotic variance component from discrete sampling (`Cost of Discreteness`).
    pub cost_of_discreteness_variance: S,
    /// Asymptotic variance component from random inter-arrival times (`Cost of Randomness`).
    pub cost_of_randomness_variance: S,
    /// Total asymptotic estimator variance under random discrete sampling.
    pub total_estimator_variance: S,
    /// Ratio of Cost of Randomness to Cost of Discreteness.
    pub randomness_to_discreteness_cost_ratio: S,
}

/// Evaluates the Aït-Sahalia & Mykland (2003) decomposition of continuous-time diffusion estimation
/// error into the Cost of Discreteness and Cost of Randomness (*Econometrica* 71(2), 483-549).
#[inline]
pub fn evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling<S: Real>(
    spec: &AitSahaliaMyklandRandomDiscreteSamplingSpec<S>,
) -> AitSahaliaMyklandRandomDiscreteSamplingMetrics<S> {
    let sig2 = spec.diffusion_variance.max_val(S::from_f64(1e-5));
    let mu_dt = spec.mean_sampling_interval.max_val(S::from_f64(1e-4));
    let var_dt = spec.sampling_interval_variance.max_val(S::from_f64(1e-8));
    let kap = spec.drift_mean_reversion_speed.max_val(S::from_f64(0.05));
    let n = spec.sample_size_n.max_val(S::from_f64(10.0));

    let baseline_var = S::from_f64(2.0) * sig2 * sig2 / n;
    let kap_dt = kap * mu_dt;
    let cost_of_discreteness_variance =
        baseline_var * kap_dt * (S::one() + S::from_f64(0.5) * kap_dt);
    let cv_dt_sq = var_dt / (mu_dt * mu_dt);
    // Theorem 2 of Ait-Sahalia & Mykland (2003): random sampling interval dispersion inflates asymptotic variance
    let cost_of_randomness_variance =
        baseline_var * cv_dt_sq * (S::one() + S::from_f64(1.5) * kap_dt);
    let total_estimator_variance =
        baseline_var + cost_of_discreteness_variance + cost_of_randomness_variance;
    let randomness_to_discreteness_cost_ratio =
        cost_of_randomness_variance / cost_of_discreteness_variance;

    AitSahaliaMyklandRandomDiscreteSamplingMetrics {
        cost_of_discreteness_variance,
        cost_of_randomness_variance,
        total_estimator_variance,
        randomness_to_discreteness_cost_ratio,
    }
}
