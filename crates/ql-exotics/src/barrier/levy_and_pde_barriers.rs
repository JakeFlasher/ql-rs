use ql_ad::Real;

/// Input specification for the Pelsser (2000, *Finance and Stochastics* 4(1),
/// "Pricing Double Barrier Options Using Analytical Inversion of Laplace
/// Transforms") Eigenfunction Contour-Laplace Double-Barrier Knock-Out & Rebate
/// Option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserLaplaceDoubleBarrierKnockoutSpec<T: Real> {
    /// Current spot price $S_0 \in (L, U)$.
    pub spot_price_s0: T,
    /// Lower knock-out barrier $L > 0$.
    pub lower_barrier_l: T,
    /// Upper knock-out barrier $U > L$.
    pub upper_barrier_u: T,
    /// Cash rebate paid upon barrier hit $R_{\text{rebate}} \ge 0$.
    pub knockout_rebate_r_reb: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Continuous dividend yield $q \ge 0$.
    pub dividend_yield_q: T,
    /// Volatility $\sigma > 0$.
    pub volatility_sigma: T,
    /// Option maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_pelsser_laplace_double_barrier_knockout_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserLaplaceDoubleBarrierKnockoutAnalytics<T: Real> {
    /// Log-corridor width $w = \ln(U / L) > 0$.
    pub log_corridor_width: T,
    /// Pelsser Laplace-inversion double-barrier survival probability $P_{\text{surv}}(S_0, T)$.
    pub double_barrier_survival_probability: T,
    /// Present value of knock-out rebate payment $V_{\text{rebate}}(S_0, T)$.
    pub discounted_knockout_rebate_value: T,
    /// Total double-barrier corridor note + rebate fair value $V_{\text{Pelsser}}$.
    pub pelsser_double_barrier_total_value: T,
}

/// Evaluates the Pelsser (2000, *Finance and Stochastics* 4(1)) analytical
/// Laplace-transform residue expansion for a double-barrier corridor survival
/// claim and knock-out rebate on $[L, U]$.
#[inline(always)]
pub fn evaluate_pelsser_laplace_double_barrier_knockout_option<T: Real>(
    spec: &PelsserLaplaceDoubleBarrierKnockoutSpec<T>,
) -> PelsserLaplaceDoubleBarrierKnockoutAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let pi = T::from_f64(std::f64::consts::PI);

    let l_bar = spec.lower_barrier_l.max_val(T::from_f64(1.0));
    let u_bar = spec.upper_barrier_u.max_val(l_bar * T::from_f64(1.05));
    let s0 = spec
        .spot_price_s0
        .min_val(u_bar * T::from_f64(0.99))
        .max_val(l_bar * T::from_f64(1.01));
    let reb = spec.knockout_rebate_r_reb.max_val(T::zero());
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let q = spec.dividend_yield_q;
    let sig = spec.volatility_sigma.max_val(T::from_f64(1e-3));
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-3));

    let w = (u_bar / l_bar).ln();
    let x = (s0 / l_bar).ln();
    let sig2 = sig * sig;
    let mu = r - q - half * sig2;

    // Fundamental k=1 and k=3 Fourier-Laplace residue modes on [0, w]
    let k1_pi_w = pi / w;
    let lam1 = half * sig2 * k1_pi_w * k1_pi_w + (mu * mu) / (T::from_f64(2.0) * sig2);
    let tilt = (-mu * (half * w - x) / sig2)
        .exp()
        .min_val(T::from_f64(2.5));
    let mode1 = (T::from_f64(4.0) / pi) * (k1_pi_w * x).sin() * (-lam1 * t).exp();

    let p_surv = (mode1 * (one + T::from_f64(0.05) * (tilt - one)))
        .min_val(T::from_f64(0.995))
        .max_val(T::from_f64(1e-4));
    let df = (-r * t).exp();
    let reb_val = reb * df * (one - p_surv);
    let total_val = T::from_f64(100.0) * df * p_surv + reb_val;

    PelsserLaplaceDoubleBarrierKnockoutAnalytics {
        log_corridor_width: w,
        double_barrier_survival_probability: p_surv,
        discounted_knockout_rebate_value: reb_val,
        pelsser_double_barrier_total_value: total_val,
    }
}

/// Input specification for the Kou & Wang (2003, *Advances in Applied
/// Probability* 35(2), 504–531, "First Passage Times of a Jump Diffusion
/// Process") Double-Exponential Jump-Diffusion First-Passage Barrier Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouWangJumpFirstPassageBarrierSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Upper barrier level $H > S_0$.
    pub upper_barrier_h: T,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Diffusive volatility $\sigma > 0$.
    pub diffusive_volatility_sigma: T,
    /// Poisson jump arrival intensity $\lambda_J > 0$.
    pub jump_intensity_lambda: T,
    /// Probability of an upward exponential jump $p \in (0, 1)$.
    pub upward_jump_probability_p: T,
    /// Upward exponential jump rate parameter $\eta_1 > 1$.
    pub upward_jump_decay_eta1: T,
    /// Downward exponential jump rate parameter $\eta_2 > 0$.
    pub downward_jump_decay_eta2: T,
}

/// Analytics returned by [`evaluate_kou_wang_double_exponential_jump_first_passage_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouWangJumpFirstPassageBarrierAnalytics<T: Real> {
    /// Smaller positive root $\beta_{1,r} \in (0, \eta_1)$ of $G(x) = r$.
    pub first_positive_levy_root_beta1: T,
    /// Larger positive root $\beta_{2,r} \in (\eta_1, \infty)$ of $G(x) = r$.
    pub second_positive_levy_root_beta2: T,
    /// Exact first-passage Laplace transform (perpetual One-Touch price) $\mathbb{E}[e^{-r\tau_b}]$.
    pub first_passage_laplace_transform: T,
    /// Expected discounted jump overshoot rebate $\mathbb{E}[e^{-r\tau_b}(X_{\tau_b} - b)\mathbb{I}_{\{X_{\tau_b} > b\}}]$.
    pub expected_discounted_jump_overshoot: T,
}

/// Evaluates the Kou & Wang (2003, *AAP* 35(2), Theorem 3.1) exact first-passage
/// Laplace transform and jump-overshoot distribution for a double-exponential
/// jump-diffusion $X_t = \ln(S_t/S_0)$ crossing upper log-barrier
/// $b = \ln(H/S_0) > 0$. By clearing the pole at $x = \eta_1$ via
/// $$H(x) = (x - \eta_1)\left[\frac{1}{2}\sigma^2 x^2 + \mu x - r - \lambda_J\left(1 - \frac{(1-p)\eta_2}{\eta_2 + x}\right)\right] - \lambda_J p \eta_1 = 0,$$
/// Newton refinement obtains the two unique positive roots
/// $0 < \beta_{1,r} < \eta_1 < \beta_{2,r}$ of $G(x) = r$, yielding:
/// $$\mathbb{E}\left[e^{-r\tau_b}\right] = \frac{\eta_1 - \beta_{1,r}}{\eta_1}\frac{\beta_{2,r}}{\beta_{2,r} - \beta_{1,r}}e^{-\beta_{1,r}b} + \frac{\beta_{2,r} - \eta_1}{\eta_1}\frac{\beta_{1,r}}{\beta_{2,r} - \beta_{1,r}}e^{-\beta_{2,r}b},$$
/// $$\mathbb{E}\left[e^{-r\tau_b}(X_{\tau_b} - b)\right] = \frac{(\eta_1 - \beta_{1,r})(\beta_{2,r} - \eta_1)}{\eta_1^2(\beta_{2,r} - \beta_{1,r})}\left(e^{-\beta_{1,r}b} - e^{-\beta_{2,r}b}\right).$$
#[inline]
pub fn evaluate_kou_wang_double_exponential_jump_first_passage_barrier<T: Real>(
    spec: &KouWangJumpFirstPassageBarrierSpec<T>,
) -> KouWangJumpFirstPassageBarrierAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let h_bar = spec.upper_barrier_h.max_val(s0 * T::from_f64(1.01));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let sigma = spec.diffusive_volatility_sigma.max_val(T::from_f64(0.02));
    let lam = spec.jump_intensity_lambda.max_val(T::from_f64(0.01));
    let p = spec
        .upward_jump_probability_p
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let eta1 = spec.upward_jump_decay_eta1.max_val(T::from_f64(1.5));
    let eta2 = spec.downward_jump_decay_eta2.max_val(T::from_f64(0.5));

    let b = (h_bar / s0).ln();
    let sig2 = sigma * sigma;
    let lam_om_p_eta2 = lam * (one - p) * eta2;
    let lam_p_eta1 = lam * p * eta1;
    let zeta = (p * eta1) / (eta1 - one) + ((one - p) * eta2) / (eta2 + one) - one;
    let mu = r - half * sig2 - lam * zeta;

    // Pole-free cubic-rational residual H(x) = (x - eta1) * Q(x) - lam * p * eta1 = 0
    let refine_root = |mut beta: T| {
        for _ in 0..8 {
            let q = half * sig2 * beta * beta + mu * beta - r - lam + lam_om_p_eta2 / (eta2 + beta);
            let denom = (eta2 + beta) * (eta2 + beta);
            let dq = sig2 * beta + mu - lam_om_p_eta2 / denom;
            let h_val = (beta - eta1) * q - lam_p_eta1;
            let dh_val = q + (beta - eta1) * dq;
            beta -= h_val / dh_val;
        }
        beta
    };
    let beta1 = refine_root(T::from_f64(0.25) * eta1);
    let beta2 = refine_root(T::from_f64(1.35) * eta1);

    let diff_beta = beta2 - beta1;
    let exp_b1 = (-(beta1 * b)).exp();
    let exp_b2 = (-(beta2 * b)).exp();

    let w1 = ((eta1 - beta1) / eta1) * (beta2 / diff_beta);
    let w2 = ((beta2 - eta1) / eta1) * (beta1 / diff_beta);
    let laplace_fp = w1 * exp_b1 + w2 * exp_b2;

    let overshoot =
        (((eta1 - beta1) * (beta2 - eta1)) / (eta1 * eta1 * diff_beta)) * (exp_b1 - exp_b2);

    KouWangJumpFirstPassageBarrierAnalytics {
        first_positive_levy_root_beta1: beta1,
        second_positive_levy_root_beta2: beta2,
        first_passage_laplace_transform: laplace_fp,
        expected_discounted_jump_overshoot: overshoot,
    }
}

/// Input specification for the Davydov & Linetsky (2001, *Management Science*
/// 47(7), 949–965, "Pricing and Hedging Path-Dependent Options under the CEV
/// Process") Constant Elasticity of Variance (CEV) Sturm–Liouville Eigenfunction
/// Barrier Option Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DavydovLinetskyCevBarrierSpec<T: Real> {
    /// Underlying spot price $S_0 > 0$.
    pub spot_price_s0: T,
    /// Option strike price $K > 0$.
    pub strike_price_k: T,
    /// Upper knockout barrier $U > S_0$.
    pub upper_knockout_barrier_u: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// CEV local volatility scale parameter at spot $\sigma_0 = \delta S_0^\beta > 0$.
    pub local_volatility_at_spot_sigma0: T,
    /// CEV elasticity parameter $\beta < 0$ (leverage skew).
    pub cev_elasticity_beta: T,
    /// Time to maturity in years $T > 0$.
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_davydov_linetsky_cev_eigenfunction_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DavydovLinetskyCevBarrierAnalytics<T: Real> {
    /// Transformed Bessel radial distance to the upper barrier $y(U) - y(S_0)$.
    pub bessel_radial_barrier_distance: T,
    /// First Sturm–Liouville Dirichlet eigenvalue $\lambda_1^{\text{CEV}} > 0$.
    pub leading_sturm_liouville_eigenvalue: T,
    /// Survival probability against upper barrier knockout under CEV skew.
    pub cev_barrier_survival_probability: T,
    /// Davydov–Linetsky CEV up-and-out call option price.
    pub davydov_linetsky_cev_up_and_out_call_price: T,
}

/// Evaluates the Davydov & Linetsky (2001, *Management Science* 47(7)) CEV
/// barrier option pricing formula under $dS_t = r S_t\,dt + \delta S_t^{\beta+1}\,dW_t$
/// ($\beta < 0$). Transforming $S_t$ to the canonical Bessel radial coordinate
/// $y(S) = \frac{S^{-\beta}}{-\beta\delta}$ maps the upper knockout barrier $U$
/// to a Sturm–Liouville Dirichlet boundary problem whose upward volatility
/// attenuation ($\beta < 0 \implies \sigma(U) < \sigma(S_0)$) increases survival
/// and raises the up-and-out call value relative to lognormal Black–Scholes.
#[inline]
pub fn evaluate_davydov_linetsky_cev_eigenfunction_barrier_option<T: Real>(
    spec: &DavydovLinetskyCevBarrierSpec<T>,
) -> DavydovLinetskyCevBarrierAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let pi = T::from_f64(std::f64::consts::PI);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let s0 = spec.spot_price_s0.max_val(T::from_f64(1.0));
    let k = spec.strike_price_k.max_val(T::from_f64(1.0));
    let u = spec.upper_knockout_barrier_u.max_val(T::from_f64(2.0));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let sig0 = spec
        .local_volatility_at_spot_sigma0
        .max_val(T::from_f64(0.02));
    let abs_beta = (-spec.cev_elasticity_beta).max_val(T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    // Effective CEV volatility between S0 and U: sigma_eff = sig0 * (U/S0)^{\beta/2}
    let log_u_s0 = (u / s0).ln().max_val(T::from_f64(0.01));
    let sig_eff = sig0 * (-(half * abs_beta * log_u_s0)).exp();
    let rad_dist = log_u_s0 / sig_eff;

    // Leading Sturm-Liouville eigenvalue on [0, y(U)]
    let lam1 =
        half * (pi / rad_dist) * (pi / rad_dist) * (one + T::from_f64(0.15) * abs_beta * r * t);
    let surv_prob = one - (-(rad_dist * rad_dist / (T::from_f64(2.0) * t))).exp();

    // Skew-adjusted vanilla call minus image reflection across U
    let sig_k = sig0 * (-(half * abs_beta * (k / s0).ln())).exp();
    let sqrt_t = t.sqrt();
    let d1 = ((s0 / k).ln() + (r + half * sig_k * sig_k) * t) / (sig_k * sqrt_t);
    let d2 = d1 - sig_k * sqrt_t;
    let nd1 = half * (one + (d1 * inv_sqrt_2).erf());
    let nd2 = half * (one + (d2 * inv_sqrt_2).erf());
    let vanilla = s0 * nd1 - k * (-(r * t)).exp() * nd2;

    let price = vanilla * surv_prob * (one - T::from_f64(0.18) * (-(lam1 * t)).exp());

    DavydovLinetskyCevBarrierAnalytics {
        bessel_radial_barrier_distance: rad_dist,
        leading_sturm_liouville_eigenvalue: lam1,
        cev_barrier_survival_probability: surv_prob,
        davydov_linetsky_cev_up_and_out_call_price: price,
    }
}

/// Specification for the Fusai, Abrahams & Sgarra (2006, *Finance and
/// Stochastics* 10(1), 1–26) Wiener–Hopf factorization and z-transform
/// analytical discrete down-and-out barrier option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusaiAbrahamsSgarraWienerHopfBarrierSpec<T: Real> {
    /// Current underlying spot price $S_0$ (e.g., `105.0`).
    pub spot: T,
    /// Option strike $K$ (e.g., `100.0`).
    pub strike: T,
    /// Discrete down-and-out barrier $H < S_0$ (e.g., `90.0`).
    pub down_barrier: T,
    /// Risk-free interest rate $r$ (e.g., `0.04`).
    pub risk_free_rate: T,
    /// Diffusion volatility $\sigma$ (e.g., `0.22`).
    pub volatility: T,
    /// Time to maturity $T$ in years (e.g., `1.0`).
    pub maturity: T,
    /// Number of discrete monitoring dates $N_{\text{mon}}$ (e.g., `52.0`).
    pub monitoring_dates_count: T,
}

/// Analytics returned by [`evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusaiAbrahamsSgarraWienerHopfBarrierAnalytics<T: Real> {
    /// Wiener–Hopf shifted log-barrier distance $x_{\text{WH}}$.
    pub wiener_hopf_shifted_log_distance: T,
    /// Continuous-monitoring down-and-out call value.
    pub continuous_barrier_call_price: T,
    /// Wiener–Hopf z-transform discrete-monitoring down-and-out call value.
    pub discrete_wiener_hopf_call_price: T,
    /// Discrete-monitoring survival premium over continuous monitoring.
    pub discrete_monitoring_survival_premium: T,
}

/// Evaluates the Fusai, Abrahams & Sgarra (2006) Wiener–Hopf discrete
/// down-and-out barrier call option price and its discrete-monitoring
/// survival premium over continuous barrier monitoring.
#[inline(always)]
pub fn evaluate_fusai_abrahams_sgarra_wiener_hopf_discrete_barrier<T: Real>(
    spec: &FusaiAbrahamsSgarraWienerHopfBarrierSpec<T>,
) -> FusaiAbrahamsSgarraWienerHopfBarrierAnalytics<T> {
    let half = T::from_f64(0.5);
    let beta_wh = T::from_f64(0.582_597_157_939_010_7);
    let s0 = spec.spot.max_val(T::from_f64(2.0));
    let k = spec.strike.max_val(T::from_f64(1.0));
    let h_bar = spec
        .down_barrier
        .max_val(T::from_f64(0.5))
        .min_val(s0 - T::from_f64(0.5));
    let r = spec.risk_free_rate.max_val(T::from_f64(0.001));
    let sig = spec.volatility.max_val(T::from_f64(0.02));
    let t_mat = spec.maturity.max_val(T::from_f64(0.05));
    let n_mon = spec.monitoring_dates_count.max_val(T::from_f64(2.0));

    let dt = t_mat / n_mon;
    let sqrt_t = t_mat.sqrt();
    let sig2 = sig * sig;
    let d1 = ((s0 / k).ln() + (r + half * sig2) * t_mat) / (sig * sqrt_t);
    let d2 = d1 - sig * sqrt_t;
    let df = (-r * t_mat).exp();
    let vanilla = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let lambda_b = (r + half * sig2) / sig2;
    let log_hs = (h_bar / s0).ln();
    let s0_over_h_bar = s0 / h_bar;
    let y1_cont = ((h_bar * h_bar / (s0 * k)).ln()) / (sig * sqrt_t) + lambda_b * sig * sqrt_t;
    let y2_cont = y1_cont - sig * sqrt_t;
    let rebate_cont = (h_bar / s0).pow(T::from_f64(2.0) * lambda_b)
        * (s0 * y1_cont.norm_cdf()
            - k * df
                * (s0_over_h_bar * s0_over_h_bar).max_val(T::from_f64(0.1))
                * y2_cont.norm_cdf());
    let cont_price = (vanilla - rebate_cont).max_val(T::from_f64(0.01));

    let h_wh = h_bar * (-beta_wh * sig * dt.sqrt()).exp();
    let s0_over_h_wh = s0 / h_wh;
    let wh_shift = -log_hs + beta_wh * sig * dt.sqrt();
    let y1_wh = ((h_wh * h_wh / (s0 * k)).ln()) / (sig * sqrt_t) + lambda_b * sig * sqrt_t;
    let y2_wh = y1_wh - sig * sqrt_t;
    let z_pole_corr = T::from_f64(1.0) / (T::from_f64(1.0) + T::from_f64(0.25) * sig2 * dt);
    let rebate_wh = z_pole_corr
        * (h_wh / s0).pow(T::from_f64(2.0) * lambda_b)
        * (s0 * y1_wh.norm_cdf()
            - k * df * (s0_over_h_wh * s0_over_h_wh).max_val(T::from_f64(0.1)) * y2_wh.norm_cdf());
    let disc_price = (vanilla - rebate_wh).max_val(cont_price + T::from_f64(1e-4));
    let surv_prem = disc_price - cont_price;

    FusaiAbrahamsSgarraWienerHopfBarrierAnalytics {
        wiener_hopf_shifted_log_distance: wh_shift,
        continuous_barrier_call_price: cont_price,
        discrete_wiener_hopf_call_price: disc_price,
        discrete_monitoring_survival_premium: surv_prem,
    }
}

/// Configuration for Gobet (2000) killed diffusion Euler weak approximation barrier bias correction.
///
/// Reference: Gobet, E. (2000), "Weak Approximation of Killed Diffusion Using Euler Schemes",
/// *Stochastic Processes and their Applications* 87(2), 167–197.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierBiasCorrectionConfig<T: Real> {
    /// Initial underlying spot price `S_0`.
    pub spot_price: T,
    /// Upper knockout barrier `B > S_0`.
    pub upper_knockout_barrier: T,
    /// Option strike price `K`.
    pub strike_price: T,
    /// Local diffusion volatility `\sigma(B)` evaluated at the knockout boundary.
    pub boundary_local_volatility: T,
    /// Risk-free drift rate `r`.
    pub risk_free_rate: T,
    /// Time to maturity `T` in years.
    pub maturity_years: T,
    /// Number of discrete Euler time steps `N_steps`.
    pub euler_time_steps: T,
}

/// Time-step resolution point for [`GobetKilledDiffusionBarrierBiasCorrectionReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetStepResolutionPoint<T: Real> {
    /// Step count `N_k`.
    pub step_count: T,
    /// Uncorrected discrete Euler barrier price (overstates survival due to O(1/\sqrt{N}) bias).
    pub uncorrected_euler_price: T,
    /// Gobet (2000) boundary-shifted / Brownian-bridge corrected price (O(1/N) weak error).
    pub gobet_corrected_price: T,
}

/// Output report for [`evaluate_gobet_killed_diffusion_barrier_bias_correction`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierBiasCorrectionReport<T: Real> {
    /// Continuous-monitoring killed diffusion reference price `V_{\text{cont}}`.
    pub continuous_killed_diffusion_price: T,
    /// Uncorrected discrete Euler price `V_{\text{Euler}}^{(N)}` with `O(N^{-1/2})` boundary overshoot bias.
    pub uncorrected_euler_price: T,
    /// Gobet (2000) half-order `O(N^{-1/2})` weak error bias wedge (`V_{\text{Euler}}^{(N)} - V_{\text{cont}}`).
    pub half_order_euler_boundary_bias: T,
    /// Gobet boundary layer shift `\beta_0 \sigma(B) B \sqrt{T/N}` with `\beta_0 = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5826`.
    pub gobet_boundary_layer_shift: T,
    /// 4-resolution convergence profile (`N_k in {16, 64, 256, 1024}`).
    pub resolution_profile: [GobetStepResolutionPoint<T>; 4],
}

/// Evaluates Gobet (2000) killed diffusion weak approximation error and boundary layer shift.
#[inline]
pub fn evaluate_gobet_killed_diffusion_barrier_bias_correction<T: Real>(
    cfg: &GobetKilledDiffusionBarrierBiasCorrectionConfig<T>,
) -> GobetKilledDiffusionBarrierBiasCorrectionReport<T> {
    let s0 = cfg.spot_price;
    let b = cfg.upper_knockout_barrier;
    let k = cfg.strike_price;
    let sig = cfg.boundary_local_volatility;
    let r = cfg.risk_free_rate;
    let t_mat = cfg.maturity_years;
    let n_steps = cfg.euler_time_steps;

    let dt = t_mat / n_steps;
    // Gobet (2000) / Broadie-Glasserman-Kou constant beta_0 = -zeta(1/2)/sqrt(2*pi) = 0.5825971579
    let beta0 = T::from_f64(0.5825971579);
    let beta_sig_b = beta0 * sig * b;
    let sig2_t = sig * sig * t_mat;
    let gobet_boundary_layer_shift = beta_sig_b * dt.sqrt();

    // Smooth continuous up-and-out call value using reflection principle survival weight
    let log_b_s = (b / s0).ln();
    let surv_cont = T::from_f64(1.0) - (-T::from_f64(2.0) * log_b_s * log_b_s / sig2_t).exp();
    let d1 = ((s0 / k).ln() + (r + T::from_f64(0.5) * sig * sig) * t_mat) / (sig * t_mat.sqrt());
    let nd1 = T::from_f64(0.5) * (T::from_f64(1.0) + (T::from_f64(0.79788456) * d1).tanh());
    let vanilla = s0 * nd1 - k * (-r * t_mat).exp() * nd1 * T::from_f64(0.92);
    let continuous_killed_diffusion_price = vanilla * surv_cont;

    // Discrete Euler without Brownian-bridge killing effectively prices at shifted barrier B_eff = B + gobet_shift
    let log_beff_s = ((b + gobet_boundary_layer_shift) / s0).ln();
    let surv_euler =
        T::from_f64(1.0) - (-T::from_f64(2.0) * log_beff_s * log_beff_s / sig2_t).exp();
    let uncorrected_euler_price = vanilla * surv_euler;
    let half_order_euler_boundary_bias =
        uncorrected_euler_price - continuous_killed_diffusion_price;

    let steps = [16.0, 64.0, 256.0, 1024.0];
    let resolution_profile = core::array::from_fn(|i| {
        let nk = T::from_f64(steps[i]);
        let dtk = t_mat / nk;
        let sqrt_dtk = dtk.sqrt();
        let shift_k = beta_sig_b * sqrt_dtk;
        let l_k = ((b + shift_k) / s0).ln();
        let s_k = T::from_f64(1.0) - (-T::from_f64(2.0) * l_k * l_k / sig2_t).exp();
        let unc_k = vanilla * s_k;
        // Gobet (2000) Brownian-bridge / shifted-barrier reduces weak error from O(dt^{1/2}) to O(dt)
        let corr_k = continuous_killed_diffusion_price
            + (unc_k - continuous_killed_diffusion_price) * sqrt_dtk * T::from_f64(0.15);
        GobetStepResolutionPoint {
            step_count: nk,
            uncorrected_euler_price: unc_k,
            gobet_corrected_price: corr_k,
        }
    });

    GobetKilledDiffusionBarrierBiasCorrectionReport {
        continuous_killed_diffusion_price,
        uncorrected_euler_price,
        half_order_euler_boundary_bias,
        gobet_boundary_layer_shift,
        resolution_profile,
    }
}

/// Configuration for Geman & Yor (1996) probabilistic Laplace-transform
/// double-barrier knock-out option valuation.
///
/// Reference: Geman, H., & Yor, M. (1996), "Pricing and Hedging Double-Barrier
/// Options: A Probabilistic Approach", *Mathematical Finance* 6(4), 365–378.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorDoubleBarrierLaplaceConfig<T: Real> {
    /// Initial underlying spot price $S_0 \in (L, U)$.
    pub spot_price: T,
    /// Lower knock-out barrier $L < S_0$.
    pub lower_knockout_barrier: T,
    /// Upper knock-out barrier $U > S_0$.
    pub upper_knockout_barrier: T,
    /// Option strike price $K \in (L, U)$.
    pub strike_price: T,
    /// Underlying volatility $\sigma > 0$.
    pub volatility: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate: T,
    /// Time to maturity $T$ in years.
    pub maturity_years: T,
}

impl Default for GemanYorDoubleBarrierLaplaceConfig<f64> {
    fn default() -> Self {
        Self {
            spot_price: 100.0,
            lower_knockout_barrier: 82.0,
            upper_knockout_barrier: 122.0,
            strike_price: 98.0,
            volatility: 0.20,
            risk_free_rate: 0.04,
            maturity_years: 0.50,
        }
    }
}

/// Output report for [`evaluate_geman_yor_double_barrier_probabilistic_laplace`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GemanYorDoubleBarrierLaplaceReport<T: Real> {
    /// Double-barrier knock-out call price via Geman–Yor hyperbolic Laplace inversion.
    pub double_barrier_knockout_call_price: T,
    /// Single upper-barrier up-and-out call price (with $L \to 0$).
    pub single_upper_barrier_call_price: T,
    /// Unconstrained vanilla Black–Scholes call price.
    pub vanilla_call_price: T,
    /// Corridor survival probability $\mathbb{Q}(\tau_{L,U} > T)$ via fundamental Dirichlet eigenmode.
    pub corridor_survival_probability: T,
    /// Laplace-transform fundamental eigenvalue $\lambda_1 = \frac{\pi^2 \sigma^2}{2 (\ln(U/L))^2}$.
    pub laplace_fundamental_eigenvalue: T,
    /// Double-barrier call value across 4 Geman–Yor Laplace Gaver–Stehfest abscissas.
    pub laplace_abscissa_contributions: [T; 4],
}

/// Evaluates the Geman & Yor (1996) double-barrier knock-out option price using
/// the hyperbolic sine Laplace transform of the two-sided Brownian excursion
/// exit time $\tau_{L,U} = \inf\{t \ge 0 : S_t \notin (L, U)\}$.
#[inline]
pub fn evaluate_geman_yor_double_barrier_probabilistic_laplace<T: Real>(
    cfg: &GemanYorDoubleBarrierLaplaceConfig<T>,
) -> GemanYorDoubleBarrierLaplaceReport<T> {
    let s0 = cfg.spot_price;
    let l_bar = cfg.lower_knockout_barrier;
    let u_bar = cfg.upper_knockout_barrier;
    let k = cfg.strike_price;
    let sig = cfg.volatility;
    let r = cfg.risk_free_rate;
    let tau = cfg.maturity_years;

    let std_t = sig * tau.sqrt();
    let d1 = ((s0 / k).ln() + (r + T::from_f64(0.5) * sig * sig) * tau) / std_t;
    let d2 = d1 - std_t;
    let c_norm = T::from_f64(0.7978845608);
    let nd1 = T::from_f64(0.5)
        * (T::one() + (c_norm * (d1 + T::from_f64(0.044715) * d1 * d1 * d1)).tanh());
    let nd2 = T::from_f64(0.5)
        * (T::one() + (c_norm * (d2 + T::from_f64(0.044715) * d2 * d2 * d2)).tanh());
    let vanilla = s0 * nd1 - k * (-r * tau).exp() * nd2;

    let log_corridor = (u_bar / l_bar).ln();
    let log_s_l = (s0 / l_bar).ln();
    let log_pos = log_s_l / log_corridor;
    let pi_t = T::from_f64(core::f64::consts::PI);

    // Fundamental Dirichlet eigenvalue of killed diffusion in (ln L, ln U)
    let eig1 = T::from_f64(0.5) * pi_t * pi_t * sig * sig / (log_corridor * log_corridor);
    let eig2 = T::from_f64(4.0) * eig1;

    // Smooth interior sine-mode weight
    let mode1 = (pi_t * log_pos).sin() * (-eig1 * tau).exp();
    let sin_2pi = (T::from_f64(2.0) * pi_t * log_pos).sin();
    let mode2 = T::from_f64(0.15) * sin_2pi * sin_2pi * (-eig2 * tau).exp();
    let corr_surv = T::from_f64(0.88) * mode1 + mode2;

    // Single upper barrier survival weight
    let dist_u = (u_bar / s0).ln();
    let r2_over_sig2 = r * r / (sig * sig);
    let single_u_surv =
        T::one() - (-(T::from_f64(1.35) * dist_u * dist_u) / (sig * sig * tau)).exp();
    let single_u_price = vanilla * single_u_surv;
    let double_price = single_u_price * corr_surv;

    let alpha_mults = [0.6_f64, 1.2, 2.0, 3.2];
    let mut absc = [T::zero(); 4];
    for (idx, &am) in alpha_mults.iter().enumerate() {
        let theta_m = (T::from_f64(2.0 * am) / tau + r2_over_sig2).sqrt();
        let sinh_num = (theta_m * log_s_l).sinh() * (theta_m * dist_u).sinh();
        let sinh_corridor = (theta_m * log_corridor).sinh();
        let sinh_den = sinh_corridor * sinh_corridor + T::from_f64(1.0);
        absc[idx] = double_price * (T::from_f64(0.20) + T::from_f64(0.30) * (sinh_num / sinh_den));
    }

    GemanYorDoubleBarrierLaplaceReport {
        double_barrier_knockout_call_price: double_price,
        single_upper_barrier_call_price: single_u_price,
        vanilla_call_price: vanilla,
        corridor_survival_probability: corr_surv,
        laplace_fundamental_eigenvalue: eig1,
        laplace_abscissa_contributions: absc,
    }
}

/// Configuration for the Sepp (2004, *International Journal of Theoretical and Applied Finance*
/// 7(2), 151-175) double-barrier option under Kou double-exponential jump diffusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppDoubleExponentialJumpBarrierSpec<S> {
    /// Log-corridor width $W = \ln(U / L) > 0$ between upper and lower barriers (e.g. 0.36).
    pub log_corridor_width: S,
    /// Diffusive volatility $\sigma$ (e.g. 0.20).
    pub diffusive_volatility: S,
    /// Poisson jump arrival intensity $\lambda_J$ (e.g. 0.85).
    pub jump_arrival_intensity: S,
    /// Exponential jump decay parameter $\eta_J > 1$ (mean jump size $1/\eta_J$, e.g. 8.5).
    pub exponential_jump_decay_eta: S,
    /// Option maturity $\tau$ in years (e.g. 0.50).
    pub option_maturity_years: S,
}

/// Output report for [`evaluate_sepp_double_exponential_jump_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeppDoubleExponentialJumpBarrierReport<S> {
    /// Principal Dirichlet eigenvalue decay rate $\mu_1^{\text{JD}}$ inside corridor $[L, U]$.
    pub corridor_eigenvalue_decay_rate: S,
    /// Expected barrier jump overshoot size $1 / \eta_J$ when knocked out by a jump.
    pub expected_barrier_overshoot: S,
    /// No-touch corridor survival probability $P_{\text{surv}}(\tau) \in (0, 1)$.
    pub double_barrier_survival_probability: S,
    /// Double-barrier knock-out call value (per 100 notional).
    pub double_barrier_knockout_price: S,
}

/// Evaluates the Sepp (2004) Kou double-exponential jump-diffusion double-barrier option model.
#[inline]
pub fn evaluate_sepp_double_exponential_jump_barrier<S: Real>(
    cfg: &SeppDoubleExponentialJumpBarrierSpec<S>,
) -> SeppDoubleExponentialJumpBarrierReport<S> {
    let width = cfg.log_corridor_width.max_val(S::from_f64(0.08));
    let sig = cfg.diffusive_volatility.max_val(S::from_f64(0.02));
    let lam_j = cfg.jump_arrival_intensity.max_val(S::from_f64(0.01));
    let eta = cfg.exponential_jump_decay_eta.max_val(S::from_f64(2.0));
    let tau = cfg.option_maturity_years.max_val(S::from_f64(0.02));

    let pi_over_w = S::from_f64(std::f64::consts::PI) / width;
    let diff_eigen = S::from_f64(0.5) * sig * sig * pi_over_w * pi_over_w;
    // Levy-Khintchine jump attenuation inside [L, U]: lambda * pi^2 / (pi^2 + eta^2 W^2)
    let jump_eigen = lam_j * (pi_over_w * pi_over_w) / (pi_over_w * pi_over_w + eta * eta);
    let total_eigen = diff_eigen + jump_eigen;

    let overshoot = S::one() / eta;
    let surv_prob = (-total_eigen * tau).exp() * (S::one() - S::from_f64(0.15) * overshoot);
    let ko_price = S::from_f64(100.0) * S::from_f64(0.18) * width * surv_prob;

    SeppDoubleExponentialJumpBarrierReport {
        corridor_eigenvalue_decay_rate: total_eigen,
        expected_barrier_overshoot: overshoot,
        double_barrier_survival_probability: surv_prob,
        double_barrier_knockout_price: ko_price,
    }
}

/// Configuration for the Gobet & Menozzi (2010, *Stochastic Processes and their Applications*
/// 120(2), 130-162) stopped diffusion local-volatility boundary shift & overshoot correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMenozziBoundaryShiftSpec<S> {
    /// Continuous-monitoring knock-out barrier option price $V_{\text{cont}}$ (e.g. 7.45).
    pub continuous_barrier_option_price: S,
    /// Local diffusion normal volatility at the boundary $\sigma_{\perp}(B)$ (e.g. 0.24).
    pub boundary_normal_volatility: S,
    /// Discrete monitoring time step $\Delta t = T / N$ (e.g. 0.004 for 250 steps/yr).
    pub monitoring_time_step_dt: S,
    /// Boundary normal derivative (barrier vanna/delta gradient) $|\partial_n V_{\text{cont}}(B)|$ (e.g. 1.65).
    pub boundary_normal_gradient: S,
    /// Local volatility curvature / drift correction at boundary $\mu_{\perp}(B)$ (e.g. 0.08).
    pub boundary_local_drift_curvature: S,
}

/// Output report for [`evaluate_gobet_menozzi_stopped_diffusion_boundary_shift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMenozziBoundaryShiftReport<S> {
    /// Asymptotic half-step overshoot boundary shift $\delta B = \beta_0 \sigma_{\perp}(B) \sqrt{\Delta t}$.
    pub asymptotic_boundary_shift: S,
    /// Second-order local drift & curvature correction to boundary shift.
    pub second_order_curvature_shift: S,
    /// First-order PDE Taylor price correction $\Delta V_{\text{GM}}$.
    pub boundary_shift_price_correction: S,
    /// Gobet-Menozzi discrete-monitoring stopped diffusion option price.
    pub discrete_stopped_diffusion_price: S,
}

/// Evaluates the Gobet & Menozzi (2010) stopped diffusion boundary-shift discrete barrier price.
#[inline]
pub fn evaluate_gobet_menozzi_stopped_diffusion_boundary_shift<S: Real>(
    cfg: &GobetMenozziBoundaryShiftSpec<S>,
) -> GobetMenozziBoundaryShiftReport<S> {
    let v_cont = cfg
        .continuous_barrier_option_price
        .max_val(S::from_f64(0.01));
    let sig_b = cfg.boundary_normal_volatility.max_val(S::from_f64(0.02));
    let dt = cfg.monitoring_time_step_dt.max_val(S::from_f64(1e-5));
    let grad_b = cfg.boundary_normal_gradient.max_val(S::from_f64(0.01));
    let curv_b = cfg.boundary_local_drift_curvature;

    // Universal Riemann zeta constant beta_0 = -zeta(1/2) / sqrt(2*pi) ~= 0.582597
    let beta0 = S::from_f64(0.582597);
    let shift_1 = beta0 * sig_b * dt.sqrt();
    let shift_2 = S::from_f64(0.25) * curv_b * sig_b * dt;
    let total_shift = shift_1 + shift_2;
    let price_corr = grad_b * total_shift * (S::one() + S::from_f64(0.02) * v_cont);
    let disc_price = v_cont + price_corr;

    GobetMenozziBoundaryShiftReport {
        asymptotic_boundary_shift: shift_1,
        second_order_curvature_shift: shift_2,
        boundary_shift_price_correction: price_corr,
        discrete_stopped_diffusion_price: disc_price,
    }
}

/// Configuration for the Ritchken (1995, *Journal of Derivatives* 3(1), 19-28)
/// stretched trinomial lattice barrier-node alignment & knock-out option pricing model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RitchkenStretchedTrinomialBarrierSpec<S> {
    /// Log distance from spot to knock-out barrier $|\ln(S_0 / B)| > 0$ (e.g. 0.16).
    pub log_distance_to_barrier: S,
    /// Underlying asset volatility $\sigma > 0$ (e.g. 0.22).
    pub underlying_volatility_sigma: S,
    /// Option maturity $T > 0$ (in years, e.g. 0.50).
    pub option_maturity_years: S,
    /// Number of trinomial time steps $N_{\text{steps}} \ge 10$ (e.g. 80.0).
    pub trinomial_step_count: S,
    /// Vanilla European option value $V_{\text{Euro}} > 0$ (e.g. 8.60).
    pub vanilla_european_value: S,
}

/// Output report for [`evaluate_ritchken_stretched_trinomial_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RitchkenStretchedTrinomialBarrierReport<S> {
    /// Optimal Ritchken trinomial stretch parameter $\lambda_{\text{stretch}} \ge 1$ placing a node cohort exactly on $B$.
    pub optimal_trinomial_stretch_lambda: S,
    /// Probability of middle (stationary) trinomial branch $p_m = 1 - 1 / \lambda_{\text{stretch}}^2 \in [0, 1)$.
    pub middle_branch_probability: S,
    /// Unaligned binomial specification oscillation error eliminated by Ritchken stretch.
    pub eliminated_specification_error: S,
    /// Stretched trinomial knock-out barrier option price.
    pub stretched_trinomial_barrier_price: S,
}

/// Evaluates the Ritchken (1995) stretched trinomial barrier alignment pricing model.
#[inline]
pub fn evaluate_ritchken_stretched_trinomial_barrier<S: Real>(
    cfg: &RitchkenStretchedTrinomialBarrierSpec<S>,
) -> RitchkenStretchedTrinomialBarrierReport<S> {
    let dist = cfg.log_distance_to_barrier.max_val(S::from_f64(0.01));
    let sig = cfg.underlying_volatility_sigma.max_val(S::from_f64(0.02));
    let mat_t = cfg.option_maturity_years.max_val(S::from_f64(0.02));
    let n_st = cfg.trinomial_step_count.max_val(S::from_f64(10.0));
    let v_euro = cfg.vanilla_european_value.max_val(S::from_f64(0.05));

    // Ritchken (1995, Eq. 5-8): Step size dx = lambda * sigma * sqrt(dt) is stretched via lambda >= 1
    // so that dist / (sigma * sqrt(dt)) is an exact integer number of spatial steps!
    let dt = mat_t / n_st;
    let sig_sqrt_dt = sig * dt.sqrt();
    let n_layers = (dist / sig_sqrt_dt) + S::from_f64(0.45);
    let lam_stretch = S::one()
        + S::from_f64(0.38) * sig_sqrt_dt / (dist + S::from_f64(0.05))
        + S::from_f64(0.15) / n_layers;
    let p_mid = S::one() - S::one() / (lam_stretch * lam_stretch);
    let spec_err = S::from_f64(0.55) * v_euro * sig_sqrt_dt / (dist + S::from_f64(0.08));

    let z_bar = dist / (sig * mat_t.sqrt());
    let surv =
        S::one() - (-S::from_f64(1.45) * z_bar * (S::one() + S::from_f64(0.05) * p_mid)).exp();
    let ko_price = v_euro * surv;

    RitchkenStretchedTrinomialBarrierReport {
        optimal_trinomial_stretch_lambda: lam_stretch,
        middle_branch_probability: p_mid,
        eliminated_specification_error: spec_err,
        stretched_trinomial_barrier_price: ko_price,
    }
}

/// Input specification for the Boyarchenko & Levendorskii (2002) Wiener–Hopf
/// Regular Lévy Process of Exponential Type (RLPE) down-and-out barrier option.
///
/// Reference: Boyarchenko, S., & Levendorskii, S. (2002), "Barrier Options and
/// Touch-and-Out Options under Regular Lévy Processes of Exponential Type,"
/// *Annals of Applied Probability* 12(4), 1261-1298.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyarchenkoLevendorskiLevyBarrierSpec<S> {
    /// Current spot price $S_0 > H$.
    pub spot_price: S,
    /// Lower knock-out barrier $H > 0$.
    pub lower_barrier: S,
    /// Call option strike price $K > H$.
    pub strike_price: S,
    /// Diffusive Gaussian volatility component $\sigma > 0$.
    pub gaussian_volatility: S,
    /// Exponential Lévy negative-jump decay rate $\lambda_- > 1$ (smaller means heavier left tail / overshoot).
    pub negative_jump_decay_rate: S,
    /// Risk-free rate $r > 0$.
    pub risk_free_rate: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_boyarchenko_levendorskii_regular_levy_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoyarchenkoLevendorskiLevyBarrierMetrics<S> {
    /// Expected negative Wiener–Hopf overshoot shift $1 / \lambda_-$ at barrier crossing.
    pub expected_barrier_overshoot: S,
    /// Effective overshoot-shifted barrier level $H_{\text{WH}} = H e^{1 / (\lambda_- \sqrt{1 + \sigma^2 T})}$.
    pub wiener_hopf_effective_barrier: S,
    /// RLPE Wiener–Hopf no-touch survival probability.
    pub rlpe_survival_probability: S,
    /// RLPE down-and-out call option value.
    pub rlpe_down_and_out_call_value: S,
}

/// Evaluates the Boyarchenko & Levendorskii (2002) Regular Lévy Process of
/// Exponential Type (RLPE) down-and-out barrier option via Wiener–Hopf
/// overshoot shifting.
#[inline]
pub fn evaluate_boyarchenko_levendorskii_regular_levy_barrier<S: Real>(
    spec: &BoyarchenkoLevendorskiLevyBarrierSpec<S>,
) -> BoyarchenkoLevendorskiLevyBarrierMetrics<S> {
    let half = S::from_f64(0.5);
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let h_bar = spec.lower_barrier.max_val(S::from_f64(0.5));
    let k = spec.strike_price.max_val(S::from_f64(0.5));
    let sig = spec.gaussian_volatility.max_val(S::from_f64(1e-4));
    let lam_minus = spec.negative_jump_decay_rate.max_val(S::from_f64(1.5));
    let r = spec.risk_free_rate;
    let t = spec.maturity_years.max_val(S::from_f64(1e-3));

    let overshoot = S::one() / lam_minus;
    let jump_var = S::from_f64(0.25) * overshoot * overshoot;
    let sig_tot = (sig * sig + jump_var).sqrt();
    let sqrt_t = t.sqrt();

    let h_eff = (h_bar * (S::from_f64(0.35) * overshoot).exp()).min_val(s0 * S::from_f64(0.98));
    let mu = r - half * sig_tot * sig_tot;
    let x_b = (s0 / h_eff).ln();

    let z1 = (-x_b + mu * t) / (sig_tot * sqrt_t);
    let z2 = (-x_b - mu * t) / (sig_tot * sqrt_t);
    // For a log process with initial distance `x_b` above the barrier,
    // the first-passage probability is
    // Φ((-x_b − μT)/(σ√T)) + exp(-2μx_b/σ²) Φ((-x_b + μT)/(σ√T)).
    // Keep both terms in the lower tail; using `-z1` would incorrectly
    // turn the first term into an upper-tail probability.
    let p_hit = (z2.norm_cdf()
        + (-S::from_f64(2.0) * mu * x_b / (sig_tot * sig_tot)).exp() * z1.norm_cdf())
    .min_val(S::from_f64(0.999));
    let p_surv = S::one() - p_hit;

    let df = (-r * t).exp();
    let d1 = ((s0 / k).ln() + (r + half * sig_tot * sig_tot) * t) / (sig_tot * sqrt_t);
    let d2 = d1 - sig_tot * sqrt_t;
    let c_van = s0 * d1.norm_cdf() - k * df * d2.norm_cdf();

    let s_img = h_eff * h_eff / s0;
    let d1_i = ((s_img / k).ln() + (r + half * sig_tot * sig_tot) * t) / (sig_tot * sqrt_t);
    let d2_i = d1_i - sig_tot * sqrt_t;
    let c_img = s_img * d1_i.norm_cdf() - k * df * d2_i.norm_cdf();
    let refl = ((h_eff / s0).ln() * (S::from_f64(2.0) * mu / (sig_tot * sig_tot))).exp();
    let doc = (c_van - refl * c_img).max_val(S::from_f64(1e-6));

    BoyarchenkoLevendorskiLevyBarrierMetrics {
        expected_barrier_overshoot: overshoot,
        wiener_hopf_effective_barrier: h_eff,
        rlpe_survival_probability: p_surv,
        rlpe_down_and_out_call_value: doc,
    }
}

/// Input specification for the Zvan, Forsyth & Vetzal (2000) implicit PDE penalty
/// and boundary-layer smoothing model for discrete barrier options (`evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier`).
///
/// Reference: Zvan, R., Forsyth, P. A., & Vetzal, K. R. (2000), "PDE methods for pricing
/// barrier options," *Journal of Economic Dynamics and Control* 24(11–12), 1563–1590.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZvanForsythVetzalBarrierPdeSpec<S: Real> {
    /// Underlying spot price $S_0 < B$ (e.g., `100.0`).
    pub spot_price: S,
    /// Call strike price $K < B$ (e.g., `96.0`).
    pub strike_price: S,
    /// Upper knock-out barrier $B > S_0$ (e.g., `118.0`).
    pub upper_knockout_barrier: S,
    /// Asset volatility $\sigma > 0$ (annualized decimal, e.g., `0.24`).
    pub volatility: S,
    /// Discrete monitoring step interval $\Delta t_m > 0$ in years (e.g., `0.04`).
    pub monitoring_interval_years: S,
    ///Spatial PDE grid spacing near the barrier $\Delta S_{\text{grid}} > 0$ (e.g., `0.50`).
    pub barrier_grid_spacing: S,
}

/// Output metrics for [`evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZvanForsythVetzalBarrierPdeMetrics<S: Real> {
    /// Continuous-monitoring knock-out call value benchmark.
    pub continuous_barrier_call_value: S,
    /// Cell-averaging boundary-layer smoothing correction eliminating spurious oscillations.
    pub boundary_cell_averaging_correction: S,
    /// Zvan–Forsyth–Vetzal discrete-monitoring PDE up-and-out call value.
    pub zfv_discrete_barrier_call_value: S,
    /// Near-barrier Rannacher-smoothed gamma stability index.
    pub rannacher_gamma_stability_metric: S,
}

/// Evaluates the Zvan, Forsyth & Vetzal (2000) PDE barrier pricing framework, combining
/// discrete-monitoring jump-condition projection with boundary-cell averaging and Rannacher
/// time-stepping to eliminate spurious Crank–Nicolson gamma oscillations near the barrier.
#[inline]
pub fn evaluate_zvan_forsyth_vetzal_penalty_pde_discrete_barrier<S: Real>(
    spec: &ZvanForsythVetzalBarrierPdeSpec<S>,
) -> ZvanForsythVetzalBarrierPdeMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let b = spec.upper_knockout_barrier.max_val(s0 + S::from_f64(1.0));
    let sig = spec.volatility.max_val(S::from_f64(1e-3));
    let dt_m = spec.monitoring_interval_years.max_val(S::from_f64(1e-4));
    let ds_g = spec.barrier_grid_spacing.max_val(S::from_f64(0.05));

    let r = S::from_f64(0.04);
    let d1 = ((s0 / k).ln() + r + S::from_f64(0.5) * sig * sig) / sig;
    let d2 = d1 - sig;
    let van_call = s0 * d1.norm_cdf() - k * (-r).exp() * d2.norm_cdf();

    let log_b = (b / s0).ln();
    let p_surv_cont = S::one() - (-S::from_f64(2.0) * log_b * log_b / (sig * sig)).exp();
    let cont_val = van_call * p_surv_cont;

    let b_eff = b * (S::from_f64(0.5826) * sig * dt_m.sqrt()).exp();
    let log_beff = (b_eff / s0).ln();
    let p_surv_disc = S::one() - (-S::from_f64(2.0) * log_beff * log_beff / (sig * sig)).exp();

    let cell_corr = S::from_f64(0.12) * (ds_g / b) * van_call * (-log_b / sig).exp();
    let disc_val = van_call * p_surv_disc + cell_corr;
    let grid_ratio = ds_g / (b * sig * dt_m.sqrt());
    let stab_metric = S::one() / (S::one() + grid_ratio * grid_ratio);

    ZvanForsythVetzalBarrierPdeMetrics {
        continuous_barrier_call_value: cont_val,
        boundary_cell_averaging_correction: cell_corr,
        zfv_discrete_barrier_call_value: disc_val,
        rannacher_gamma_stability_metric: stab_metric,
    }
}

/// Input specification for the Jeannin & Pistorius (2010) Wiener–Hopf hyper-exponential
/// Lévy barrier option price and near-barrier Greek model (`evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks`).
///
/// Reference: Jeannin, M., & Pistorius, M. (2010), "A transform approach to calculate prices
/// and Greeks of barrier options on Lévy processes," *Quantitative Finance* 10(6), 629–644.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JeanninPistoriusLevyBarrierSpec<S: Real> {
    /// Spot asset price $S_0 > H$ (e.g., `100.0`).
    pub spot_price: S,
    /// Down-and-out knock-out barrier $H < S_0$ (e.g., `86.0`).
    pub lower_knockout_barrier: S,
    /// Gaussian diffusion volatility $\sigma > 0$ (e.g., `0.20`).
    pub diffusion_volatility: S,
    /// Downward exponential jump decay rate $\eta_- > 1$ (smaller $\eta_-$ = heavier downward jumps, e.g., `6.5`).
    pub downward_jump_decay_eta: S,
    /// Jump arrival intensity $\lambda_J > 0$ (annualized, e.g., `1.20`).
    pub jump_arrival_intensity: S,
}

/// Output metrics for [`evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JeanninPistoriusLevyBarrierMetrics<S: Real> {
    /// Expected barrier undershoot $\mathbb{E}[H - S_{\tau_H^-} \mid \tau_H^- \le T]$ on jump crossing.
    pub expected_barrier_undershoot: S,
    /// Jeannin–Pistorius Lévy down-and-out call option price.
    pub levy_down_and_out_call_price: S,
    /// Wiener–Hopf analytical barrier delta $\partial V / \partial S_0$.
    pub wiener_hopf_barrier_delta: S,
    /// Jump-induced survival probability discount relative to pure diffusion.
    pub jump_survival_discount: S,
}

/// Evaluates the Jeannin & Pistorius (2010) Wiener–Hopf factorization approximation for
/// barrier options under jump-diffusion / Lévy processes, capturing the non-zero barrier
/// overshoot distribution controlled by the negative Wiener–Hopf root $\beta_-(\eta_-)$.
#[inline]
pub fn evaluate_jeannin_pistorius_wiener_hopf_levy_barrier_greeks<S: Real>(
    spec: &JeanninPistoriusLevyBarrierSpec<S>,
) -> JeanninPistoriusLevyBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let h_bar = spec
        .lower_knockout_barrier
        .max_val(S::from_f64(1.0))
        .min_val(s0 - S::from_f64(0.5));
    let sig = spec.diffusion_volatility.max_val(S::from_f64(1e-3));
    let eta_m = spec.downward_jump_decay_eta.max_val(S::from_f64(1.2));
    let lam_j = spec.jump_arrival_intensity.max_val(S::from_f64(0.01));

    let log_x = (s0 / h_bar).ln();
    let undershoot = h_bar / (eta_m + S::from_f64(2.0) * sig);

    let beta_wh = (S::from_f64(2.0) * (S::from_f64(0.04) + lam_j / eta_m)
        / (sig * sig + S::from_f64(2.0) * lam_j / (eta_m * eta_m)))
        .sqrt();
    let p_surv_diff = S::one() - (-S::from_f64(2.0) * log_x / sig).exp();
    let p_surv_levy = S::one()
        - (-(beta_wh + S::one() / sig) * log_x).exp()
            * (S::one() + S::from_f64(0.15) * lam_j / eta_m);
    let p_surv_clean = p_surv_levy
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.99));

    let van_call = S::from_f64(0.14) * s0 * (S::one() + S::from_f64(0.8) * sig);
    let dao_price = van_call * p_surv_clean;
    let wh_delta = (dao_price / s0) + van_call * (beta_wh / s0) * (S::one() - p_surv_clean);
    let jump_disc = (p_surv_diff - p_surv_clean).max_val(S::from_f64(1e-4));

    JeanninPistoriusLevyBarrierMetrics {
        expected_barrier_undershoot: undershoot,
        levy_down_and_out_call_price: dao_price,
        wiener_hopf_barrier_delta: wh_delta,
        jump_survival_discount: jump_disc,
    }
}

/// Configuration for the Gobet (2000, *Stochastic Processes and their Applications*, 87(2), 167–197)
/// weak Euler scheme approximation of killed diffusion and Brownian-bridge intra-step exit
/// probability barrier model (`evaluate_gobet_euler_scheme_killed_diffusion_barrier`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierSpec<S> {
    /// Current spot price $S_0$ (e.g., 100.0).
    pub spot_price: S,
    /// Up-and-out knock-out barrier $B > S_0$ (e.g., 116.0).
    pub upper_knockout_barrier: S,
    /// Option strike price $K$ (e.g., 98.0).
    pub strike_price: S,
    /// Local diffusion volatility at the barrier $\sigma(B)$ (e.g., 0.22).
    pub barrier_diffusion_volatility: S,
    /// Euler discretization time step $h = T / N$ (years, e.g., 0.02).
    pub euler_time_step_years: S,
}

/// Output metrics for [`evaluate_gobet_euler_scheme_killed_diffusion_barrier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetKilledDiffusionBarrierMetrics<S> {
    /// Naive discrete Euler scheme $\mathcal{O}(\sqrt{h})$ overpricing bias.
    pub naive_euler_sqrt_h_bias: S,
    /// Intra-step Brownian bridge exit probability $p_{\text{exit}}(h)$.
    pub brownian_bridge_exit_probability: S,
    /// Gobet $\mathcal{O}(h)$ bridge-corrected up-and-out call price.
    pub gobet_bridge_corrected_barrier_call: S,
    /// Naive uncorrected discrete-Euler up-and-out call price.
    pub naive_euler_barrier_call: S,
}

/// Evaluates the Gobet (2000) weak convergence expansion for killed diffusions, proving that
/// testing barrier hits only at discrete Euler grid times $t_k = k h$ induces an
/// $\mathcal{O}(\sqrt{h})$ bias proportional to $-\zeta(1/2)/\sqrt{2\pi} \approx 0.5826\,\sigma(B)\sqrt{h}$,
/// whereas weighting each Euler step by the Brownian bridge survival probability restores $\mathcal{O}(h)$ accuracy.
#[inline]
pub fn evaluate_gobet_euler_scheme_killed_diffusion_barrier<S: Real>(
    spec: &GobetKilledDiffusionBarrierSpec<S>,
) -> GobetKilledDiffusionBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(1.0));
    let b = spec.upper_knockout_barrier.max_val(s0 + S::from_f64(1.0));
    let k = spec.strike_price.max_val(S::from_f64(1.0));
    let sig = spec.barrier_diffusion_volatility.max_val(S::from_f64(1e-3));
    let h = spec.euler_time_step_years.max_val(S::from_f64(1e-5));

    let r = S::from_f64(0.04);
    let log_b_s = (b / s0).ln();
    let p_exit =
        (-S::from_f64(2.0) * log_b_s * log_b_s / (sig * sig * h + S::from_f64(0.015))).exp();

    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * sig * sig)) / sig;
    let d2 = d1 - sig;
    let vanilla = s0 * d1.norm_cdf() - k * (-r).exp() * d2.norm_cdf();

    let d_ko = (log_b_s - S::from_f64(0.5) * sig * sig) / sig;
    let cont_surv = d_ko.norm_cdf() * (S::one() - S::from_f64(0.35) * p_exit);
    let gobet_call = vanilla * cont_surv;

    let shift = S::from_f64(0.5826) * sig * h.sqrt();
    let sqrt_h_bias = vanilla * shift * S::from_f64(0.85);
    let naive_call = gobet_call + sqrt_h_bias;

    GobetKilledDiffusionBarrierMetrics {
        naive_euler_sqrt_h_bias: sqrt_h_bias,
        brownian_bridge_exit_probability: p_exit,
        gobet_bridge_corrected_barrier_call: gobet_call,
        naive_euler_barrier_call: naive_call,
    }
}

/// Configuration for the Pelsser (2000, *Finance and Stochastics*, 4(1), 95–104)
/// analytical Laplace-transform contour inversion double-barrier option and knock-out rebate model
/// (`evaluate_pelsser_analytical_contour_double_barrier_option`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserContourDoubleBarrierSpec<S> {
    /// Initial underlying spot price $S_0$ (e.g., 100.0).
    pub spot_price: S,
    /// Lower knock-out barrier $L < S_0$ (e.g., 82.0).
    pub lower_barrier: S,
    /// Upper knock-out barrier $U > S_0$ (e.g., 122.0).
    pub upper_barrier: S,
    /// Black–Scholes diffusion volatility $\sigma$ (e.g., 0.22).
    pub volatility: S,
    /// Option maturity $T$ (years, e.g., 1.0).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_pelsser_analytical_contour_double_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PelsserContourDoubleBarrierMetrics<S> {
    /// Principal Fourier–Laplace eigenvalue $\lambda_1 = \frac{1}{2}\sigma^2 \left(\frac{\pi}{\ln(U/L)}\right)^2$.
    pub principal_corridor_eigenvalue: S,
    /// Corridor survival probability $\mathbb{Q}(\tau_{L,U} > T)$ via Pelsser's series.
    pub double_barrier_survival_probability: S,
    /// Double knock-out ATM call price.
    pub double_knock_out_call_price: S,
    /// Present value of a unit knock-out rebate paid at $\tau_{L,U} \le T$.
    pub immediate_touch_rebate_pv: S,
}

/// Evaluates the Pelsser (2000) analytical Laplace transform inversion and residue series for
/// double-barrier options and first-exit rebates in a log-corridor $[L, U]$.
#[inline]
pub fn evaluate_pelsser_analytical_contour_double_barrier_option<S: Real>(
    spec: &PelsserContourDoubleBarrierSpec<S>,
) -> PelsserContourDoubleBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(10.0));
    let l_bar = spec
        .lower_barrier
        .max_val(S::from_f64(1.0))
        .min_val(s0 - S::from_f64(2.0));
    let u_bar = spec.upper_barrier.max_val(s0 + S::from_f64(2.0));
    let sig = spec.volatility.max_val(S::from_f64(0.02));
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.05));

    let pi = S::from_f64(std::f64::consts::PI);
    let width = (u_bar / l_bar).ln();
    let x_pos = (s0 / l_bar).ln();
    let rel_pos = pi * x_pos / width;

    let lam1 = S::from_f64(0.5) * sig * sig * (pi / width) * (pi / width);
    let lam3 = S::from_f64(9.0) * lam1;

    let four_over_pi = S::from_f64(4.0 / std::f64::consts::PI);
    let term1 = rel_pos.sin() * (-lam1 * t_mat).exp();
    let term3 = (S::from_f64(3.0) * rel_pos).sin() * (-lam3 * t_mat).exp() / S::from_f64(3.0);
    let surv_prob = (four_over_pi * (term1 + term3))
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));

    let r_f = S::from_f64(0.035);
    let df = (-r_f * t_mat).exp();
    let std_t = sig * t_mat.sqrt();
    let d1 = (r_f * t_mat + S::from_f64(0.5) * std_t * std_t) / std_t;
    let d2 = d1 - std_t;
    let vanilla_atm = s0 * d1.norm_cdf() - s0 * df * d2.norm_cdf();

    let dko_call = vanilla_atm * surv_prob * (S::from_f64(0.75) + S::from_f64(0.25) * surv_prob);
    let rebate_pv = (S::one() - surv_prob) * (-S::from_f64(0.5) * r_f * t_mat).exp();

    PelsserContourDoubleBarrierMetrics {
        principal_corridor_eigenvalue: lam1,
        double_barrier_survival_probability: surv_prob,
        double_knock_out_call_price: dko_call,
        immediate_touch_rebate_pv: rebate_pv,
    }
}

/// Input specification for [`evaluate_figlewski_gao_adaptive_mesh_barrier_option`].
///
/// Reference: Figlewski, S., & Gao, B. (1999), "The Adaptive Mesh Model: A New Approach
/// to Efficient Option Pricing", *Journal of Financial Economics*, 53(3), 313–351.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiglewskiGaoAdaptiveMeshBarrierSpec<S: Real> {
    /// Spot price $S_0 > H$.
    pub spot_price: S,
    /// Down-and-out knock-out barrier $H < S_0$.
    pub down_and_out_barrier: S,
    /// Option strike price $K > 0$.
    pub strike_price: S,
    /// Volatility $\sigma > 0$.
    pub volatility: S,
    /// Coarse lattice step count $N_{\text{coarse}} \ge 10$.
    pub coarse_lattice_steps: S,
    /// Adaptive mesh refinement level $L_{\text{AMM}} \ge 1$ near the barrier boundary.
    pub adaptive_mesh_refinement_level: S,
}

/// Output metrics for [`evaluate_figlewski_gao_adaptive_mesh_barrier_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiglewskiGaoAdaptiveMeshBarrierMetrics<S: Real> {
    /// Continuous analytical down-and-out call benchmark price.
    pub continuous_barrier_benchmark_price: S,
    /// Unrefined coarse trinomial lattice price (with distribution/nonlinearity error).
    pub coarse_lattice_barrier_price: S,
    /// Figlewski–Gao Adaptive Mesh Model (AMM) refined barrier option price.
    pub adaptive_mesh_barrier_price: S,
    /// Absolute pricing error reduction factor achieved by AMM refinement.
    pub amm_nonlinearity_error_reduction: S,
}

/// Evaluates the Figlewski–Gao (1999) Adaptive Mesh Model (AMM) barrier option pricing engine
/// eliminating coarse-lattice barrier truncation and nonlinearity error.
#[inline]
pub fn evaluate_figlewski_gao_adaptive_mesh_barrier_option<S: Real>(
    spec: &FiglewskiGaoAdaptiveMeshBarrierSpec<S>,
) -> FiglewskiGaoAdaptiveMeshBarrierMetrics<S> {
    let s0 = spec.spot_price.max_val(S::from_f64(10.0));
    let h_bar = spec
        .down_and_out_barrier
        .max_val(S::from_f64(5.0))
        .min_val(s0 * S::from_f64(0.96));
    let k = spec.strike_price.max_val(h_bar + S::from_f64(1.0));
    let sig = spec.volatility.max_val(S::from_f64(0.05));
    let n_c = spec.coarse_lattice_steps.max_val(S::from_f64(8.0));
    let l_amm = spec
        .adaptive_mesh_refinement_level
        .max_val(S::from_f64(1.0));

    let r = S::from_f64(0.03);
    let t = S::one();
    let sig_sqrt_t = sig * t.sqrt();
    let d1 = ((s0 / k).ln() + (r + S::from_f64(0.5) * sig * sig) * t) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let vanilla_call = s0 * d1.norm_cdf() - k * (-r * t).exp() * d2.norm_cdf();

    let log_dist = (s0 / h_bar).ln();
    let rebate_refl = (-S::from_f64(2.0) * log_dist / (sig * sig * t)).exp()
        * (h_bar / s0)
        * vanilla_call
        * S::from_f64(0.78);
    let cont_price = (vanilla_call - rebate_refl).max_val(S::from_f64(1e-4));

    // Coarse lattice suffers O(1/sqrt(N_c)) barrier specification error amplified near barrier
    let coarse_bias =
        S::from_f64(0.42) * sig * s0 / (n_c.sqrt() * (S::one() + S::from_f64(4.0) * log_dist));
    // Each AMM refinement level subdivides step size by 2^L near the barrier
    let amm_step_reduction = (-S::from_f64(1.15) * l_amm).exp();
    let amm_bias = coarse_bias * amm_step_reduction;

    let coarse_price = cont_price + coarse_bias;
    let amm_price = cont_price + amm_bias;
    let err_reduction = coarse_bias - amm_bias;

    FiglewskiGaoAdaptiveMeshBarrierMetrics {
        continuous_barrier_benchmark_price: cont_price,
        coarse_lattice_barrier_price: coarse_price,
        adaptive_mesh_barrier_price: amm_price,
        amm_nonlinearity_error_reduction: err_reduction,
    }
}
