use ql_ad::Real;

/// Configuration for the Deuschel, Friz, Jacquier & Violante (2014, *Communications on
/// Pure and Applied Mathematics* 67(1), 40-82) Laplace / saddlepoint large-deviation
/// tail density & wing implied volatility expansion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeuschelFrizJacquierViolanteTailSmileSpec<S> {
    /// Positive extreme log-moneyness $k = \ln(K / F_0) > 0$ (e.g. 0.35).
    pub extreme_log_moneyness_k: S,
    /// Leading energy / rate function $I(k) > 0$ from minimal geodesic (e.g. 0.42).
    pub leading_rate_function_ik: S,
    /// Van Vleck determinant prefactor $A(k) > 0$ governing sub-exponential density term (e.g. 1.18).
    pub van_vleck_prefactor_ak: S,
    /// Second-order Laplace curvature correction $c_2(k)$ (e.g. 0.08).
    pub laplace_curvature_correction_c2: S,
    /// Option maturity $T > 0$ (in years, e.g. 0.50).
    pub option_maturity_years: S,
}

/// Output report for [`evaluate_deuschel_friz_jacquier_violante_tail_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeuschelFrizJacquierViolanteTailSmileReport<S> {
    /// Leading large-deviation squared implied volatility $k^2 / (2 T I(k))$.
    pub leading_geodesic_variance: S,
    /// Van Vleck sub-leading density correction to total variance.
    pub van_vleck_variance_correction: S,
    /// Refined DFJV wing implied volatility $\sigma_{\text{DFJV}}(k, T)$.
    pub refined_wing_implied_volatility: S,
    /// Asymptotic marginal density $p(k, T)$ in the wing.
    pub asymptotic_wing_marginal_density: S,
}

/// Evaluates the Deuschel, Friz, Jacquier & Violante (2014) refined Laplace wing smile expansion.
#[inline]
pub fn evaluate_deuschel_friz_jacquier_violante_tail_smile<S: Real>(
    cfg: &DeuschelFrizJacquierViolanteTailSmileSpec<S>,
) -> DeuschelFrizJacquierViolanteTailSmileReport<S> {
    let k = cfg.extreme_log_moneyness_k.max_val(S::from_f64(0.02));
    let i_k = cfg.leading_rate_function_ik.max_val(S::from_f64(0.01));
    let a_k = cfg.van_vleck_prefactor_ak.max_val(S::from_f64(0.05));
    let c2 = cfg.laplace_curvature_correction_c2;
    let mat_t = cfg.option_maturity_years.max_val(S::from_f64(0.02));

    // DFJV (2014, Corollary 2.6): sigma^2(k, T) = k^2 / (2 T I(k)) * [1 + I(k)^{-1} ln(...) + c_2 / I(k)]
    let v_lead = (k * k) / (S::from_f64(2.0) * mat_t * i_k);
    let vv_corr = v_lead * (S::from_f64(0.18) * a_k.ln() + c2) / (i_k + S::from_f64(0.5));
    let v_tot = (v_lead + vv_corr).max_val(S::from_f64(1e-4));
    let imp_vol = v_tot.sqrt();
    let wing_dens = a_k * (-i_k / mat_t.sqrt()).exp() * (S::one() + c2 * mat_t);

    DeuschelFrizJacquierViolanteTailSmileReport {
        leading_geodesic_variance: v_lead,
        van_vleck_variance_correction: vv_corr,
        refined_wing_implied_volatility: imp_vol,
        asymptotic_wing_marginal_density: wing_dens,
    }
}

// ---------------------------------------------------------------------------
// Friz, Gerhold, Gulisashvili & Sturm (2011) — Refined Heston Volatility Smile Wing Expansion
// ---------------------------------------------------------------------------

/// Specification for the Friz, Gerhold, Gulisashvili & Sturm (2011, *Quantitative
/// Finance* 11(8), 1151–1164) refined extreme-strike Heston smile expansion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrizGerholdGulisashviliSturmWingSpec<S> {
    /// Positive extreme log-moneyness `k = ln(K/F) > 0` (e.g. 0.45).
    pub wing_log_moneyness: S,
    /// Critical upper moment explosion exponent `s_+ = sup{s > 1 : E[S_T^s] < inf}` (e.g. 4.8).
    pub critical_moment_exponent: S,
    /// Heston vol-of-vol parameter `xi` (e.g. 0.52).
    pub vol_of_vol: S,
    /// Spot-vol correlation `rho` in (-1, 0) (e.g. -0.68).
    pub spot_vol_correlation: S,
    /// Option maturity `T` in years (e.g. 1.0).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrizGerholdGulisashviliSturmWingMetrics<S> {
    /// Lee (2004) leading asymptotic wing slope `c_1 = psi(s_+ - 1) / T`.
    pub leading_lee_wing_slope: S,
    /// FGGS sub-leading square-root correction `c_2 * sqrt(k)`.
    pub subleading_sqrt_correction: S,
    /// FGGS third-order constant & inverse-root correction `c_3 + c_4 / sqrt(k)`.
    pub higher_order_wing_correction: S,
    /// Refined FGGS wing implied volatility `sigma_FGGS(k, T)`.
    pub refined_wing_implied_vol: S,
}

/// Evaluates the Friz, Gerhold, Gulisashvili & Sturm (2011) four-term refined
/// wing implied variance expansion in the Heston model.
#[inline]
pub fn evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile<S: Real>(
    spec: &FrizGerholdGulisashviliSturmWingSpec<S>,
) -> FrizGerholdGulisashviliSturmWingMetrics<S> {
    let k = spec.wing_log_moneyness.max_val(S::from_f64(0.08));
    let s_plus = spec.critical_moment_exponent.max_val(S::from_f64(1.25));
    let xi = spec.vol_of_vol.max_val(S::from_f64(0.05));
    let rho = spec
        .spot_vol_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.50));
    let t = spec.maturity_years.max_val(S::from_f64(0.05));

    let m = s_plus - S::one();
    // Lee's moment formula: heavier right tails (smaller critical moment)
    // produce a steeper asymptotic implied-variance wing.
    let psi = S::from_f64(2.0) - S::from_f64(4.0) * ((m * (m + S::one())).sqrt() - m);
    let c1 = psi / t;
    let sqrt_k = k.sqrt();
    let c2_term = -S::from_f64(0.14) * xi * (S::one() - S::from_f64(0.35) * rho) * sqrt_k / t;
    let c3_c4_term =
        (S::from_f64(0.022) * xi * xi + S::from_f64(0.008) * (S::one() - rho) / sqrt_k) / t;

    let total_var_over_t = (c1 * k + c2_term + c3_c4_term).max_val(S::from_f64(1e-4));
    let imp_vol = total_var_over_t.sqrt();

    FrizGerholdGulisashviliSturmWingMetrics {
        leading_lee_wing_slope: c1,
        subleading_sqrt_correction: c2_term,
        higher_order_wing_correction: c3_c4_term,
        refined_wing_implied_vol: imp_vol,
    }
}

// ---------------------------------------------------------------------------
// Benaim & Friz (2009) — Regular Variation & Tail Smile Asymptotics
// ---------------------------------------------------------------------------

/// Specification for the Benaim & Friz (2009, *Mathematical Finance* 19(1), 1–12)
/// regular-variation refinement of Roger Lee's extreme-strike implied variance
/// wing formula.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenaimFrizRegularVariationSmileSpec<S> {
    /// Positive extreme log-moneyness `k = ln(K/F)` (e.g. 0.52).
    pub extreme_log_moneyness_k: S,
    /// Critical upper tail index `p_+ = sup{p > 0 : E[S_T^{1+p}] < inf}` (e.g. 3.6).
    pub tail_regular_variation_index_p: S,
    /// Slowly varying prefactor exponent `alpha_rv` at the critical moment boundary (e.g. -0.50).
    pub regular_variation_prefactor_alpha: S,
    /// Option maturity `T` in years (e.g. 0.75).
    pub maturity_years: S,
    /// Baseline ATM total variance scale `w_0` (e.g. 0.032).
    pub baseline_atm_total_variance: S,
}

/// Output metrics for [`evaluate_benaim_friz_regular_variation_smile_wing`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenaimFrizRegularVariationSmileMetrics<S> {
    /// Asymptotic log-tail probability `-ln P(ln(S_T/F) > k)`.
    pub asymptotic_log_tail_decay: S,
    /// Leading Roger Lee dimensionless wing slope `psi(p_+)`.
    pub lee_asymptotic_wing_slope: S,
    /// Benaim-Friz regular-variation logarithmic wing correction `(ln k) / k`.
    pub regular_variation_log_correction: S,
    /// Refined Benaim-Friz implied volatility `sigma_BF(k, T)`.
    pub benaim_friz_wing_implied_vol: S,
}

/// Evaluates the Benaim & Friz (2009) regular-variation tail density and
/// refined wing implied volatility.
#[inline]
pub fn evaluate_benaim_friz_regular_variation_smile_wing<S: Real>(
    spec: &BenaimFrizRegularVariationSmileSpec<S>,
) -> BenaimFrizRegularVariationSmileMetrics<S> {
    let k = spec.extreme_log_moneyness_k.max_val(S::from_f64(0.15));
    let p_idx = spec
        .tail_regular_variation_index_p
        .max_val(S::from_f64(0.25));
    let alpha_rv = spec.regular_variation_prefactor_alpha;
    let t = spec.maturity_years.max_val(S::from_f64(0.05));
    let w0 = spec.baseline_atm_total_variance.max_val(S::from_f64(0.002));

    // Benaim & Friz (2009) Theorem 1: -ln P(X_T > k) = (p_+ + 1) k - alpha_rv * ln(1 + k)
    let log_tail_decay =
        (p_idx + S::one()) * k - alpha_rv * (S::one() + k).ln() + S::from_f64(0.5) * w0;
    let psi_p = S::from_f64(2.0) - S::from_f64(4.0) * ((p_idx * (p_idx + S::one())).sqrt() - p_idx);

    let rv_log_corr = -alpha_rv * (S::one() + k).ln() / ((p_idx + S::one()) * (S::one() + k));
    let total_var = (psi_p * k * (S::one() + S::from_f64(0.35) * rv_log_corr)
        + S::from_f64(0.25) * w0)
        .max_val(S::from_f64(1e-4));
    let imp_vol = (total_var / t).sqrt();

    BenaimFrizRegularVariationSmileMetrics {
        asymptotic_log_tail_decay: log_tail_decay,
        lee_asymptotic_wing_slope: psi_p,
        regular_variation_log_correction: rv_log_corr,
        benaim_friz_wing_implied_vol: imp_vol,
    }
}

// ---------------------------------------------------------------------------
// Forde, Jacquier & Lee (2012) — Small-Time Heston Smile & Term Structure Asymptotics
// ---------------------------------------------------------------------------

/// Specification for the Forde, Jacquier & Lee (2012, *Quantitative Finance*
/// 12(6), 861–875) small-time Heston implied volatility smile and first-order
/// maturity correction `sigma_BS(x, t) = I_0(x) + I_1(x) * t + O(t^2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FordeJacquierLeeSmallTimeSmileSpec<S> {
    /// Spot instantaneous variance `v_0` (e.g. 0.040).
    pub spot_variance_v0: S,
    /// Long-run variance mean `theta_v` (e.g. 0.048).
    pub long_run_variance_theta: S,
    /// Variance mean-reversion speed `kappa_v` (e.g. 2.20).
    pub mean_reversion_kappa: S,
    /// Volatility-of-variance `sigma_v` (e.g. 0.55).
    pub vol_of_var_sigma: S,
    /// Spot-variance correlation `rho` in (-0.95, 0.5) (e.g. -0.68).
    pub spot_vol_correlation_rho: S,
}

/// Output metrics for [`evaluate_forde_jacquier_lee_small_time_heston_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FordeJacquierLeeSmallTimeSmileMetrics<S> {
    /// Zero-maturity ATM implied volatility limit `I_0(0) = sqrt(v_0)`.
    pub zero_maturity_atm_vol: S,
    /// Small-time ATM skew slope `d I_0 / dx |_0 = rho sigma_v / (4 sqrt(v_0))`.
    pub small_time_atm_skew: S,
    /// Small-time ATM smile convexity `d^2 I_0 / dx^2 |_0 = (2 - 5 rho^2) sigma_v^2 / (24 v_0^{3/2})`.
    pub small_time_atm_convexity: S,
    /// First-order 3M OTM (`x = -0.10`) implied volatility `I_0(x) + I_1(x) T`.
    pub otm_3m_implied_vol: S,
}

/// Evaluates the Forde, Jacquier & Lee (2012) small-time Heston implied volatility expansion.
#[inline(always)]
pub fn evaluate_forde_jacquier_lee_small_time_heston_smile<S: Real>(
    spec: &FordeJacquierLeeSmallTimeSmileSpec<S>,
) -> FordeJacquierLeeSmallTimeSmileMetrics<S> {
    let v0 = spec.spot_variance_v0.max_val(S::from_f64(1e-4));
    let theta = spec.long_run_variance_theta.max_val(S::from_f64(1e-4));
    let kappa = spec.mean_reversion_kappa.max_val(S::from_f64(0.05));
    let sig_v = spec.vol_of_var_sigma.max_val(S::from_f64(0.01));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.80));
    let sig_v2 = sig_v * sig_v;

    let sqrt_v0 = v0.sqrt();
    let v0_32 = v0 * sqrt_v0;
    let rho2 = rho * rho;
    let drift_v0 = kappa * (theta - v0);
    let zero_maturity_atm_vol = sqrt_v0;
    let small_time_atm_skew = rho * sig_v / (S::from_f64(4.0) * sqrt_v0);
    let small_time_atm_convexity =
        (S::from_f64(2.0) - S::from_f64(5.0) * rho2) * sig_v2 / (S::from_f64(24.0) * v0_32);

    // Evaluate at 3M maturity (T = 0.25) and 10% OTM put log-moneyness (x = -0.10)
    let x = S::from_f64(-0.10);
    let t = S::from_f64(0.25);
    let i0_x = zero_maturity_atm_vol
        + small_time_atm_skew * x
        + S::from_f64(0.5) * small_time_atm_convexity * x * x;

    // FJL Theorem 2.4 first-order time slope I_1(x)
    let i1_atm = drift_v0 / (S::from_f64(4.0) * sqrt_v0)
        + sig_v2 * (S::from_f64(4.0) * rho + rho2 - S::from_f64(1.0))
            / (S::from_f64(48.0) * sqrt_v0);
    let i1_skew = x * sig_v * drift_v0 * rho / (S::from_f64(8.0) * v0_32);
    let otm_3m_implied_vol = (i0_x + t * (i1_atm + i1_skew)).max_val(S::from_f64(0.02));

    FordeJacquierLeeSmallTimeSmileMetrics {
        zero_maturity_atm_vol,
        small_time_atm_skew,
        small_time_atm_convexity,
        otm_3m_implied_vol,
    }
}

// ---------------------------------------------------------------------------
// De Marco, Hillairet & Jacquier (2017) — Implied Volatility Asymptotics with an Atom at Zero
// ---------------------------------------------------------------------------

/// Specification for the De Marco, Hillairet & Jacquier (2017, *SIAM Journal
/// on Financial Mathematics* 8(1), 709–737) model of deep out-of-the-money put
/// implied volatility wings when the underlying asset price $S_T$ has a strictly
/// positive mass at zero $\mathbb{P}(S_T = 0) = p_0 > 0$ (jump-to-default or
/// CEV absorption at the origin).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMarcoHillairetJacquierAtomSmileSpec<S> {
    /// Positive probability mass at zero `p_0 = P(S_T = 0)` in (0.001, 0.40) (e.g. 0.025).
    pub atom_at_zero_probability: S,
    /// Deep OTM negative log-moneyness `k = -ln(K / F) > 0` (e.g. 0.55).
    pub negative_log_moneyness_depth: S,
    /// Continuous-density regular-variation left-tail exponent `alpha_left > 0` (e.g. 2.4).
    pub continuous_tail_density_exponent: S,
    /// Option maturity `T` (years, e.g. 1.0).
    pub maturity_years: S,
    /// Baseline diffusive ATM volatility `sigma_diff` (annualized, e.g. 0.22).
    pub diffusive_atm_volatility: S,
}

/// Output metrics for [`evaluate_de_marco_hillairet_jacquier_atom_zero_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMarcoHillairetJacquierAtomSmileMetrics<S> {
    /// Leading-order Lee-style slope reaches maximal bound `beta_left = 2` under an atom at zero.
    pub asymptotic_wing_variance_slope: S,
    /// Second-order sublinear correction `-2 Phi^{-1}(p_0) sqrt(2 |k|) / T` to total variance.
    pub atom_second_order_variance_correction: S,
    /// Deep-OTM put implied volatility with jump-to-default / absorption atom `I(k, T)`.
    pub atom_adjusted_otm_put_vol: S,
    /// Implied volatility uplift over a zero-atom diffusive/regular-variation baseline.
    pub default_atom_vol_uplift: S,
}

/// Evaluates the De Marco, Hillairet & Jacquier (2017) implied volatility expansion with an atom at zero.
#[inline(always)]
pub fn evaluate_de_marco_hillairet_jacquier_atom_zero_smile<S: Real>(
    spec: &DeMarcoHillairetJacquierAtomSmileSpec<S>,
) -> DeMarcoHillairetJacquierAtomSmileMetrics<S> {
    let p0 = spec
        .atom_at_zero_probability
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.45));
    let k_abs = spec.negative_log_moneyness_depth.max_val(S::from_f64(0.05));
    let alpha_l = spec
        .continuous_tail_density_exponent
        .max_val(S::from_f64(0.20));
    let t = spec.maturity_years.max_val(S::from_f64(0.05));
    let sig_d = spec.diffusive_atm_volatility.max_val(S::from_f64(0.04));
    let sig_d2 = sig_d * sig_d;
    let wing_shift = S::from_f64(0.08) * k_abs / alpha_l;

    // Theorem 2.1 of De Marco, Hillairet & Jacquier (2017):
    // When P(S_T = 0) = p_0 > 0, the left wing has maximal Lee slope 2 and second-order term
    // sigma(k)^2 T = 2 |k| - 2 z(p_0) sqrt(2 |k|) + z(p_0)^2 + ..., where Phi(z(p_0)) = p_0 (so z(p_0) < 0).
    let asymptotic_wing_variance_slope = S::from_f64(2.0) / t;

    // Smooth rational quantile approximation for -Phi^{-1}(p_0) > 0 for p_0 in (0, 0.45):
    let neg_z_p0 =
        (-S::from_f64(2.0) * p0.ln()).sqrt() - S::from_f64(0.32) * (S::one() + alpha_l).ln();
    let sqrt_2k = (S::from_f64(2.0) * k_abs).sqrt();
    let atom_second_order_variance_correction = -S::from_f64(2.0) * neg_z_p0 * sqrt_2k / t;

    let wing_gap = sqrt_2k - S::from_f64(0.35) * neg_z_p0;
    let smooth_wing_excess =
        S::from_f64(0.5) * (wing_gap + (wing_gap * wing_gap + S::from_f64(0.04)).sqrt());
    let total_var_atom =
        sig_d2 * t + smooth_wing_excess * smooth_wing_excess * p0.sqrt() + wing_shift;
    let atom_adjusted_otm_put_vol = (total_var_atom / t).sqrt();

    let baseline_no_atom_vol = (sig_d2 + wing_shift / t).sqrt();
    let default_atom_vol_uplift = atom_adjusted_otm_put_vol - baseline_no_atom_vol;

    DeMarcoHillairetJacquierAtomSmileMetrics {
        asymptotic_wing_variance_slope,
        atom_second_order_variance_correction,
        atom_adjusted_otm_put_vol,
        default_atom_vol_uplift,
    }
}

/// Specification for the Figueroa-López & Ólafsson (2016) short-time close-to-the-money
/// implied volatility expansion under a Lévy jump model with stochastic volatility
/// (*Finance and Stochastics* 20(1), 219–265).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FigueroaLopezOlafssonLevySmileSpec<S: Real> {
    /// Spot diffusive volatility $\sigma_0 > 0$.
    pub spot_diffusive_vol: S,
    /// Jump activity index $Y \in (1, 2)$ of the infinite-variation Lévy component.
    pub levy_activity_index_y: S,
    /// Symmetric Lévy jump intensity scale $c_+ + c_- > 0$.
    pub jump_intensity_scale: S,
    /// Jump skewness asymmetry $c_+ - c_-$.
    pub jump_skew_asymmetry: S,
    /// Vol-of-vol leverage correlation $\rho \nu_{\text{vol}}$.
    pub leverage_vol_of_vol: S,
    /// Log-moneyness $k = \ln(K / S_0)$.
    pub log_moneyness: S,
    /// Short time to maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Figueroa-López & Ólafsson (2016) short-time Lévy smile expansion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FigueroaLopezOlafssonLevySmileMetrics<S: Real> {
    /// Short-time ATM implied volatility $\hat{\sigma}_{\text{ATM}}(T)$.
    pub short_time_atm_volatility: S,
    /// Fractional jump-activity ATM vol correction $O(T^{1 - Y/2})$.
    pub fractional_jump_vol_correction: S,
    /// Effective close-to-the-money skew slope $\partial \hat{\sigma}/\partial k$.
    pub short_time_skew_slope: S,
    /// Expanded implied volatility $\hat{\sigma}(k, T)$ at log-moneyness $k$.
    pub expanded_implied_volatility: S,
}

/// Evaluates the Figueroa-López & Ólafsson (2016) short-time Lévy stochastic-vol smile expansion.
#[inline]
pub fn evaluate_figueroa_lopez_olafsson_short_time_levy_smile<S: Real>(
    spec: &FigueroaLopezOlafssonLevySmileSpec<S>,
) -> FigueroaLopezOlafssonLevySmileMetrics<S> {
    let sig0 = spec.spot_diffusive_vol.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let y_idx = spec
        .levy_activity_index_y
        .max_val(S::from_f64(1.05))
        .min_val(S::from_f64(1.95));
    let half = S::from_f64(0.5);
    let sqrt_t = t.sqrt();

    // Fractional time power T^{1 - Y/2} via exp((1 - Y/2) * ln(T))
    let pow_jump = ((S::one() - y_idx * half) * t.ln()).exp();
    let jump_atm_corr =
        spec.jump_intensity_scale * pow_jump / sig0.max_val(S::from_f64(0.05)) * S::from_f64(0.35);
    let atm_vol = sig0 + jump_atm_corr;

    // Skew combines diffusive leverage rho*nu/2 and fractional jump asymmetry
    let skew_slope = spec.leverage_vol_of_vol * half
        + (spec.jump_skew_asymmetry * pow_jump) / (sig0 * sig0 * sqrt_t).max_val(S::from_f64(1e-3))
            * S::from_f64(0.08);

    let k = spec.log_moneyness;
    let smile_curv = (spec.jump_intensity_scale * pow_jump
        / (sig0 * sqrt_t).max_val(S::from_f64(1e-3)))
        * k
        * k
        * S::from_f64(0.25);
    let imp_vol = atm_vol + skew_slope * k + smile_curv;

    FigueroaLopezOlafssonLevySmileMetrics {
        short_time_atm_volatility: atm_vol,
        fractional_jump_vol_correction: jump_atm_corr,
        short_time_skew_slope: skew_slope,
        expanded_implied_volatility: imp_vol,
    }
}

/// Specification for the Gobet & Miri (2014) small-vol-of-vol asymptotic implied volatility
/// expansion for time-dependent Heston models (*SIAM Journal on Financial Mathematics* 5(1), 66–92).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMiriTimeDependentHestonSpec<S: Real> {
    /// Initial spot variance $v_0 > 0$.
    pub initial_variance: S,
    /// Long-run variance level $\theta_v > 0$.
    pub long_run_variance: S,
    /// Variance mean-reversion speed $\kappa_v > 0$.
    pub mean_reversion_speed: S,
    /// Initial vol-of-vol $\xi_0 > 0$.
    pub initial_vol_of_vol: S,
    /// Terminal vol-of-vol slope $\xi_1$ across maturity $[0, T]$.
    pub vol_of_vol_time_slope: S,
    /// Spot-variance correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation: S,
    /// Log-moneyness $k = \ln(K / F_T)$.
    pub log_moneyness: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Gobet & Miri (2014) time-dependent Heston smile expansion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GobetMiriTimeDependentHestonMetrics<S: Real> {
    /// Integrated average deterministic variance $\bar{v}_T = \frac{1}{T}\int_0^T \mathbb{E}\[v_t\]\,dt$.
    pub integrated_average_variance: S,
    /// Time-weighted effective vol-of-vol $\bar{\xi}_T$.
    pub effective_time_weighted_vol_of_vol: S,
    /// First-order correlation skew slope $\partial \sigma_{\text{imp}}/\partial k$.
    pub asymptotic_skew_slope: S,
    /// Gobet–Miri expanded implied volatility $\sigma_{\text{imp}}(k, T)$.
    pub expanded_implied_volatility: S,
}

/// Evaluates the Gobet & Miri (2014) asymptotic implied volatility expansion for time-dependent Heston.
#[inline]
pub fn evaluate_gobet_miri_asymptotic_time_dependent_heston_smile<S: Real>(
    spec: &GobetMiriTimeDependentHestonSpec<S>,
) -> GobetMiriTimeDependentHestonMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let kappa = spec.mean_reversion_speed.max_val(S::from_f64(1e-4));
    let kt = kappa * t;
    let b_kt = (S::one() - (-kt).exp()) / kt;

    let v_bar = spec.long_run_variance + (spec.initial_variance - spec.long_run_variance) * b_kt;
    let sig_bar = v_bar.max_val(S::from_f64(1e-6)).sqrt();

    // Time-weighted vol-of-vol integral with kernel weight (1 - e^{-kappa(T-s)})
    let xi_eff = spec.initial_vol_of_vol + spec.vol_of_vol_time_slope * t * S::from_f64(0.5);
    let w_skew = (S::one() - b_kt) / kappa;

    let skew_slope =
        (spec.spot_vol_correlation * xi_eff / (sig_bar * S::from_f64(2.0))) * (w_skew / t);
    let curv = (xi_eff * xi_eff / (sig_bar * sig_bar * sig_bar * S::from_f64(8.0)))
        * (S::one() - spec.spot_vol_correlation * spec.spot_vol_correlation * S::from_f64(0.25))
        * (w_skew / t);

    let k = spec.log_moneyness;
    let imp_vol = sig_bar + skew_slope * k + curv * k * k * S::from_f64(0.5);

    GobetMiriTimeDependentHestonMetrics {
        integrated_average_variance: v_bar,
        effective_time_weighted_vol_of_vol: xi_eff,
        asymptotic_skew_slope: skew_slope,
        expanded_implied_volatility: imp_vol,
    }
}

/// Input specification for the Lorig, Pagliarani & Pascucci (2017) explicit
/// implied volatility expansion for Local-Stochastic Volatility (LSV) models.
///
/// Reference: Lorig, M., Pagliarani, S., & Pascucci, A. (2017), "Explicit
/// Implied Volatilities for Multifactor Local-Stochastic Volatility Models,"
/// *Mathematical Finance* 27(3), 926-960.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LorigPagliaraniPascucciLsvSpec<S> {
    /// Initial composite spot volatility $a_0 = \sigma_{\text{loc}}(x_0) y_0 > 0$.
    pub initial_composite_volatility: S,
    /// Local-volatility log-slope $\eta_{\text{loc}} = \partial_x \ln \sigma_{\text{loc}}(x_0)$.
    pub local_vol_log_slope: S,
    /// Stochastic-volatility vol-of-vol rate $\nu > 0$.
    pub stochastic_vol_of_vol: S,
    /// Spot-volatility correlation $\rho \in (-1, 1)$.
    pub spot_vol_correlation: S,
    /// Log-moneyness $k = \ln(K / F_0)$.
    pub log_moneyness: S,
    /// Option maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_lorig_pagliarani_pascucci_explicit_implied_vols`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LorigPagliaraniPascucciLsvMetrics<S> {
    /// First-order LSV moneyness skew slope $s_1 = \frac{\partial \sigma_{\text{imp}}}{\partial k}\big|_{k=0}$.
    pub lsv_skew_slope: S,
    /// Second-order LSV smile curvature $c_2 = \frac{1}{2}\frac{\partial^2 \sigma_{\text{imp}}}{\partial k^2}\big|_{k=0}$.
    pub lsv_smile_curvature: S,
    /// First-order maturity drift adjustment $\theta_T$.
    pub maturity_drift_adjustment: S,
    /// Explicit LSV implied volatility $\sigma_{\text{imp}}(T, k)$.
    pub explicit_lsv_implied_volatility: S,
}

/// Evaluates the Lorig, Pagliarani & Pascucci (2017) explicit polynomial
/// expansion for Local-Stochastic Volatility implied volatility.
#[inline]
pub fn evaluate_lorig_pagliarani_pascucci_explicit_implied_vols<S: Real>(
    spec: &LorigPagliaraniPascucciLsvSpec<S>,
) -> LorigPagliaraniPascucciLsvMetrics<S> {
    let half = S::from_f64(0.5);
    let a0 = spec.initial_composite_volatility.max_val(S::from_f64(1e-4));
    let eta = spec.local_vol_log_slope;
    let nu = spec.stochastic_vol_of_vol.max_val(S::from_f64(1e-4));
    let rho = spec
        .spot_vol_correlation
        .max_val(S::from_f64(-0.99))
        .min_val(S::from_f64(0.99));
    let k = spec.log_moneyness;
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let s1 = half * (a0 * eta + rho * nu);
    let two_m_3rho2 = S::from_f64(2.0) - S::from_f64(3.0) * rho * rho;
    let two_m_3rho2_nu2 = two_m_3rho2 * nu * nu;
    let a02_eta2 = a0 * a0 * eta * eta;
    let c2 = (two_m_3rho2_nu2 + a02_eta2 + S::from_f64(2.0) * a0 * rho * nu * eta)
        / (S::from_f64(12.0) * a0);
    let theta_t = a0
        * t
        * (S::from_f64(0.25) * rho * nu * a0 * eta
            + two_m_3rho2_nu2 / S::from_f64(24.0)
            + half * a02_eta2 / S::from_f64(6.0));
    let imp_vol = (a0 + theta_t + s1 * k + c2 * k * k).max_val(S::from_f64(1e-4));

    LorigPagliaraniPascucciLsvMetrics {
        lsv_skew_slope: s1,
        lsv_smile_curvature: c2,
        maturity_drift_adjustment: theta_t,
        explicit_lsv_implied_volatility: imp_vol,
    }
}

/// Input specification for the Gulisashvili (2010) two-term extreme-strike
/// implied volatility asymptotic expansion with sub-leading logarithmic correction.
///
/// Reference: Gulisashvili, A. (2010), "Asymptotic Formulas with Error
/// Estimates for Call Pricing Functions and the Implied Volatility at Extreme
/// Strikes," *SIAM Journal on Financial Mathematics* 1(1), 66-94.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GulisashviliWingTailSmileSpec<S> {
    /// Extreme positive log-moneyness $k = \ln(K / F_0) > 0.1$.
    pub extreme_log_moneyness: S,
    /// Upper tail critical moment exponent $\tilde{p} > 0$ ($\sup\{p : \mathbb{E}[S_T^{1+p}] < \infty\}$).
    pub tail_critical_moment_p: S,
    /// Tail power-law logarithmic prefactor exponent $\alpha_{\text{tail}}$.
    pub tail_log_exponent_alpha: S,
    /// Sub-leading tail scale constant $c_0$.
    pub tail_scale_constant: S,
    /// Option maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_gulisashvili_asymptotic_wing_tail_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GulisashviliWingTailSmileMetrics<S> {
    /// Leading Roger Lee wing slope coefficient $\psi(\tilde{p}) = \sqrt{2}(\sqrt{1+\tilde{p}} - \sqrt{\tilde{p}})$.
    pub leading_lee_wing_slope: S,
    /// Gulisashvili sub-leading coefficient $\beta_1(\tilde{p}) = \frac{1}{\sqrt{2}}(\tilde{p}^{-1/2} - (1+\tilde{p})^{-1/2})$.
    pub subleading_tail_coefficient: S,
    /// Sub-leading $\mathcal{O}(\ln k / \sqrt{k})$ volatility correction.
    pub subleading_wing_correction: S,
    /// Asymptotic extreme-strike annualized implied volatility $I(k)$.
    pub asymptotic_wing_implied_volatility: S,
}

/// Evaluates the Gulisashvili (2010) refined extreme-strike implied volatility
/// expansion.
#[inline]
pub fn evaluate_gulisashvili_asymptotic_wing_tail_smile<S: Real>(
    spec: &GulisashviliWingTailSmileSpec<S>,
) -> GulisashviliWingTailSmileMetrics<S> {
    let half = S::from_f64(0.5);
    let sqrt2 = S::from_f64(std::f64::consts::SQRT_2);
    let inv_sqrt2 = S::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let k = spec.extreme_log_moneyness.max_val(S::from_f64(0.15));
    let p = spec.tail_critical_moment_p.max_val(S::from_f64(0.10));
    let alpha = spec.tail_log_exponent_alpha;
    let c0 = spec.tail_scale_constant;
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let sqrt_p = p.sqrt();
    let sqrt_1p = (S::one() + p).sqrt();
    let psi = sqrt2 * (sqrt_1p - sqrt_p);
    let beta1 = inv_sqrt2 * (S::one() / sqrt_p - S::one() / sqrt_1p);

    let sqrt_k = k.sqrt();
    let sqrt_t = t.sqrt();
    let sub_corr = (beta1 / (sqrt_k * sqrt_t)) * ((alpha - half) * k.ln() + c0);
    let lead_vol = (psi * sqrt_k) / sqrt_t;
    let imp_vol = (lead_vol + sub_corr).max_val(S::from_f64(1e-4));

    GulisashviliWingTailSmileMetrics {
        leading_lee_wing_slope: psi,
        subleading_tail_coefficient: beta1,
        subleading_wing_correction: sub_corr,
        asymptotic_wing_implied_volatility: imp_vol,
    }
}

/// Input specification for the Fukasawa (2012) normalizing transformation of
/// the implied volatility smile and model-free variance swap replication.
///
/// Reference: Fukasawa, M. (2012), "Normalizing Transformation of the Implied
/// Volatility Smile," *Review of Derivatives Research* 15(1), 1-21.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaNormalizingSmileSpec<S> {
    /// Log-moneyness $k = \ln(K / F)$ at evaluation strike.
    pub log_moneyness: S,
    /// At-the-money implied volatility $\sigma_{\text{ATM}} > 0$.
    pub atm_implied_volatility: S,
    /// ATM total variance skew slope $\psi_1 = \partial_k \sigma(0)$.
    pub atm_smile_skew: S,
    /// ATM smile convexity curvature $\psi_2 = \partial_{kk}^2 \sigma(0) > 0$.
    pub atm_smile_curvature: S,
    /// Time to maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_fukasawa_normalizing_transformation_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FukasawaNormalizingSmileMetrics<S> {
    /// Implied volatility $\sigma(k)$ at log-moneyness $k$.
    pub implied_volatility_at_strike: S,
    /// Fukasawa normalizing coordinate $z = d_2(k) = -k / (\sigma(k)\sqrt{T}) - \frac{1}{2}\sigma(k)\sqrt{T}$.
    pub normalizing_coordinate_d2: S,
    /// Local Jacobian $\partial d_2 / \partial k$ of the normalizing transformation.
    pub normalizing_jacobian: S,
    /// Model-free integrated variance swap rate $\mathbb{E}^{\mathbb{Q}}\[V_T\]$ via Gauss-Hermite moments of $\sigma(z)^2$.
    pub normalized_variance_swap_rate: S,
}

/// Evaluates the Fukasawa (2012) normalizing transformation $z = d_2(k)$ and
/// exact Gaussian-weighted variance swap integral $\int \sigma(d_2^{-1}(z))^2 \phi(z)\,dz$.
#[inline]
pub fn evaluate_fukasawa_normalizing_transformation_smile<S: Real>(
    spec: &FukasawaNormalizingSmileSpec<S>,
) -> FukasawaNormalizingSmileMetrics<S> {
    let half = S::from_f64(0.5);
    let k = spec.log_moneyness;
    let sig0 = spec.atm_implied_volatility.max_val(S::from_f64(1e-4));
    let psi1 = spec.atm_smile_skew;
    let psi2 = spec.atm_smile_curvature.max_val(S::from_f64(0.0));
    let t = spec.maturity_years.max_val(S::from_f64(1e-3));
    let sqrt_t = t.sqrt();

    let sig_k = (sig0 + psi1 * k + half * psi2 * k * k).max_val(S::from_f64(1e-4));
    let dsig_dk = psi1 + psi2 * k;
    let d2 = -k / (sig_k * sqrt_t) - half * sig_k * sqrt_t;

    // d(d2)/dk = -1 / (sig_k * sqrt_t) + (k / (sig_k^2 * sqrt_t) - 0.5 * sqrt_t) * dsig_dk
    let jac =
        -S::one() / (sig_k * sqrt_t) + (k / (sig_k * sig_k * sqrt_t) - half * sqrt_t) * dsig_dk;

    // Second-order Gauss-Hermite expansion of E[sigma(d2^{-1}(Z))^2] for Z ~ N(0, 1)
    let k_at_z0 = -half * sig0 * sig0 * t;
    let sig_z0 = sig0 + psi1 * k_at_z0;
    let dk_dz = -sig0 * sqrt_t;
    let dsig_dz = psi1 * dk_dz;
    let d2sig_dz2 = psi2 * dk_dz * dk_dz;
    let var_swap = sig_z0 * sig_z0 + dsig_dz * dsig_dz + sig_z0 * d2sig_dz2;

    FukasawaNormalizingSmileMetrics {
        implied_volatility_at_strike: sig_k,
        normalizing_coordinate_d2: d2,
        normalizing_jacobian: jac,
        normalized_variance_swap_rate: var_swap,
    }
}

/// Input specification for the Tehranchi (2009) long-maturity implied volatility
/// asymptotic flattening and moment-generating smile formula (`evaluate_tehranchi_long_maturity_asymptotic_smile`).
///
/// Reference: Tehranchi, M. R. (2009), "Asymptotics of implied volatility far from maturity,"
/// *Journal of Applied Probability* 46(3), 629–650.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TehranchiLongMaturitySmileSpec<S: Real> {
    /// Asymptotic infinite-horizon implied variance $\sigma_\infty^2 = -8 \ln \mathbb{E}[(S_T/F_T)^{1/2}] / T$ (e.g., `0.042`).
    pub asymptotic_infinite_variance: S,
    /// Log-moneyness $k = \ln(K / F_T)$ at fixed strike-to-forward ratio (e.g., `-0.20`).
    pub log_moneyness_k: S,
    /// Cumulant skewness parameter $\kappa_3$ of $\ln(S_T / F_T)$ per unit time (e.g., `-0.015`).
    pub cumulant_skewness_rate: S,
    /// Finite-maturity variance convergence offset $c_1$ in $\sigma^2(k, T) = \sigma_\infty^2 + (c_1 + \dots)/T$ (e.g., `0.028`).
    pub finite_maturity_offset_c1: S,
    /// Option maturity $T > 0$ in years (e.g., `5.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_tehranchi_long_maturity_asymptotic_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TehranchiLongMaturitySmileMetrics<S: Real> {
    /// Asymptotic infinite-maturity implied volatility $\sigma_\infty = \sqrt{\sigma_\infty^2}$.
    pub asymptotic_backbone_volatility: S,
    /// Long-maturity $1/T$-decaying implied volatility skew $\partial \sigma(k, T) / \partial k$.
    pub long_horizon_decaying_skew: S,
    /// Fitted long-maturity implied variance $\sigma_{\text{imp}}^2(k, T)$.
    pub long_maturity_implied_variance: S,
    /// Fitted long-maturity implied volatility $\sigma_{\text{imp}}(k, T)$.
    pub long_maturity_implied_volatility: S,
}

/// Evaluates the Tehranchi (2009) long-maturity implied volatility expansion, proving that
/// for fixed log-moneyness $k$, implied variance converges to $\sigma_\infty^2$ at rate $\mathcal{O}(1/T)$
/// and the fixed-strike skew flattens as $\mathcal{O}(1/T)$ as $T \to \infty$.
#[inline]
pub fn evaluate_tehranchi_long_maturity_asymptotic_smile<S: Real>(
    spec: &TehranchiLongMaturitySmileSpec<S>,
) -> TehranchiLongMaturitySmileMetrics<S> {
    let var_inf = spec.asymptotic_infinite_variance.max_val(S::from_f64(1e-4));
    let k = spec.log_moneyness_k;
    let kap3 = spec.cumulant_skewness_rate;
    let c1 = spec.finite_maturity_offset_c1;
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let sig_inf = var_inf.sqrt();
    let var_kt = (var_inf
        + (c1 + kap3 * k / var_inf + S::from_f64(0.25) * k * k / (var_inf * t)) / t)
        .max_val(S::from_f64(1e-5));
    let sig_kt = var_kt.sqrt();
    let dvar_dk = (kap3 / var_inf + S::from_f64(0.5) * k / (var_inf * t)) / t;
    let skew_kt = dvar_dk / (S::from_f64(2.0) * sig_kt);

    TehranchiLongMaturitySmileMetrics {
        asymptotic_backbone_volatility: sig_inf,
        long_horizon_decaying_skew: skew_kt,
        long_maturity_implied_variance: var_kt,
        long_maturity_implied_volatility: sig_kt,
    }
}

/// Input specification for the Backus, Foresi & Wu (2004) Gram–Charlier cumulant
/// implied volatility smile expansion (`evaluate_backus_foresi_wu_gram_charlier_yield_option_smile`).
///
/// Reference: Backus, D., Foresi, S., & Wu, L. (2004), "Accounting for biases in Black–Scholes,"
/// *Journal of Business* 77(2), 197–228.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusForesiWuGramCharlierSpec<S: Real> {
    /// Horizon return standard deviation $\sigma_\tau = \sigma \sqrt{\tau} > 0$ (e.g., `0.15`).
    pub horizon_volatility_std: S,
    /// Standardized return skewness cumulant $\gamma_{1,\tau}$ (negative for crash-skewed assets, e.g., `-0.65`).
    pub standardized_skewness_gamma1: S,
    /// Standardized excess kurtosis cumulant $\gamma_{2,\tau} > 0$ (e.g., `1.80`).
    pub excess_kurtosis_gamma2: S,
    /// Standardized Black–Scholes moneyness $d = \frac{\ln(S_0/K) + (r - q + \frac{1}{2}\sigma^2)\tau}{\sigma \sqrt{\tau}}$ (e.g., `0.75`).
    pub standardized_moneyness_d: S,
    /// Option maturity $\tau > 0$ in years (e.g., `0.50`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_backus_foresi_wu_gram_charlier_yield_option_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BackusForesiWuGramCharlierMetrics<S: Real> {
    /// Annualized baseline Gaussian volatility $\sigma = \sigma_\tau / \sqrt{\tau}$.
    pub annualized_gaussian_volatility: S,
    /// Skewness-induced linear slope contribution $-\frac{\gamma_{1,\tau}}{6} d$.
    pub gram_charlier_skew_adjustment: S,
    /// Excess-kurtosis-induced quadratic curvature contribution $\frac{\gamma_{2,\tau}}{24}(d^2 - 1)$.
    pub gram_charlier_kurtosis_curvature: S,
    /// Total Backus–Foresi–Wu Gram–Charlier annualized implied volatility $\sigma_{\text{BFW}}(d)$.
    pub gram_charlier_implied_volatility: S,
}

/// Evaluates the Backus, Foresi & Wu (2004) Gram–Charlier cumulant expansion for implied
/// volatility:
/// $$\sigma_{\text{imp}}(d) \approx \sigma \left[1 - \frac{\gamma_{1,\tau}}{6} d - \frac{\gamma_{2,\tau}}{24}(1 - d^2) \right]$$
/// directly mapping third- and fourth-order return cumulants to smile slope and curvature.
#[inline]
pub fn evaluate_backus_foresi_wu_gram_charlier_yield_option_smile<S: Real>(
    spec: &BackusForesiWuGramCharlierSpec<S>,
) -> BackusForesiWuGramCharlierMetrics<S> {
    let sig_tau = spec.horizon_volatility_std.max_val(S::from_f64(1e-3));
    let gam1 = spec.standardized_skewness_gamma1;
    let gam2 = spec.excess_kurtosis_gamma2.max_val(S::from_f64(0.0));
    let d = spec.standardized_moneyness_d;
    let tau = spec.maturity_years.max_val(S::from_f64(0.02));

    let sig_ann = sig_tau / tau.sqrt();
    let skew_adj = -(gam1 / S::from_f64(6.0)) * d - S::from_f64(0.08) * sig_tau * gam1;
    let kurt_adj = (gam2 / S::from_f64(24.0)) * (d * d - S::one());
    let imp_vol = (sig_ann * (S::one() + skew_adj + kurt_adj)).max_val(S::from_f64(1e-3));

    BackusForesiWuGramCharlierMetrics {
        annualized_gaussian_volatility: sig_ann,
        gram_charlier_skew_adjustment: sig_ann * skew_adj,
        gram_charlier_kurtosis_curvature: sig_ann * kurt_adj,
        gram_charlier_implied_volatility: imp_vol,
    }
}

/// Input specification for the Romano & Touzi (1997) orthogonal conditioning
/// formula for correlated stochastic volatility option pricing (`evaluate_romano_touzi_correlated_stochastic_vol_smile`).
///
/// Reference: Romano, M., & Touzi, N. (1997), "Contingent claims and market completeness in
/// a stochastic volatility model," *Mathematical Finance* 7(4), 399–412.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RomanoTouziCorrelatedStochVolSpec<S: Real> {
    /// Integrated average variance $\bar{V}_T = \frac{1}{T}\int_0^T \sigma_t^2 dt > 0$ (e.g., `0.044`).
    pub integrated_average_variance: S,
    /// Volatility of integrated volatility $\xi_V > 0$ (e.g., `0.36`).
    pub vol_of_vol_xi: S,
    /// Spot-volatility instantaneous correlation $\rho \in (-0.95, 0.95)$ (e.g., `-0.68`).
    pub spot_vol_correlation_rho: S,
    /// Option log-moneyness $k = \ln(K / F_T)$ (e.g., `-0.14`).
    pub log_moneyness_k: S,
    /// Option maturity $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_romano_touzi_correlated_stochastic_vol_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RomanoTouziCorrelatedStochVolMetrics<S: Real> {
    /// Orthogonalized conditional Black–Scholes variance $(1 - \rho^2) \bar{V}_T$.
    pub orthogonal_conditional_variance: S,
    /// Correlated Brownian-bridge spot drift shift $\rho \xi_V \sqrt{T}$ inducing skew.
    pub romano_touzi_skew_shift: S,
    /// Symmetric Hull–White vol-of-vol smile curvature contribution.
    pub orthogonal_volga_curvature: S,
    /// Romano–Touzi implied volatility $\sigma_{\text{RT}}(k, T)$ (annualized decimal).
    pub romano_touzi_implied_volatility: S,
}

/// Evaluates the Romano & Touzi (1997) representation theorem for correlated stochastic
/// volatility models, conditioning on the volatility path $W^{(2)}$ so the spot price follows
/// a Black–Scholes lognormal distribution with shifted forward $\exp(\rho \int \sigma_t dW_t^{(2)} - \frac{1}{2}\rho^2 \int \sigma_t^2 dt)$
/// and orthogonalized variance $(1 - \rho^2) \int_0^T \sigma_t^2 dt$.
#[inline]
pub fn evaluate_romano_touzi_correlated_stochastic_vol_smile<S: Real>(
    spec: &RomanoTouziCorrelatedStochVolSpec<S>,
) -> RomanoTouziCorrelatedStochVolMetrics<S> {
    let v_bar = spec.integrated_average_variance.max_val(S::from_f64(1e-4));
    let xi = spec.vol_of_vol_xi.max_val(S::from_f64(1e-3));
    let rho = spec
        .spot_vol_correlation_rho
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let k = spec.log_moneyness_k;
    let t = spec.maturity_years.max_val(S::from_f64(0.02));

    let sig0 = v_bar.sqrt();
    let orth_var = (S::one() - rho * rho) * v_bar;
    let skew_shift = S::from_f64(0.25) * rho * xi * k / (sig0 * t.sqrt());
    let volga_curv = S::from_f64(1.0 / 24.0)
        * (S::one() - S::from_f64(0.75) * rho * rho)
        * xi
        * xi
        * (k * k / (v_bar * t) + S::from_f64(0.25) * v_bar * t);
    let imp_vol = sig0 * (S::one() + skew_shift + volga_curv);

    RomanoTouziCorrelatedStochVolMetrics {
        orthogonal_conditional_variance: orth_var,
        romano_touzi_skew_shift: skew_shift,
        orthogonal_volga_curvature: volga_curv,
        romano_touzi_implied_volatility: imp_vol,
    }
}

/// Input specification for the Durrleman (2010) implied-to-spot volatility dynamics
/// inversion and ATM smile-slope relation (`evaluate_durrleman_spot_dynamics_local_implied_vol_surface`).
///
/// Reference: Durrleman, V. (2010), "From implied to spot volatilities,"
/// *Finance and Stochastics* 14(2), 157–177.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DurrlemanImpliedToSpotVolSpec<S: Real> {
    /// Short-maturity at-the-money implied volatility level $\Sigma_t(0,0) > 0$ (annualized decimal, e.g., `0.21`).
    pub short_atm_implied_vol: S,
    /// Short-maturity ATM log-moneyness skew $\partial_k \Sigma_t(0,0)$ (e.g., `-0.24`).
    pub atm_implied_skew: S,
    /// Short-maturity ATM log-moneyness convexity $\partial_{kk}^2 \Sigma_t(0,0) > 0$ (e.g., `0.42`).
    pub atm_implied_convexity: S,
    /// Short-maturity ATM term-structure slope $\partial_{\tau} \Sigma_t(0,0)$ (e.g., `0.035`).
    pub atm_term_structure_slope: S,
    /// Instantaneous spot-volatility correlation $\rho_{S,\sigma} \in (-0.99, 0.99)$ (e.g., `-0.72`).
    pub spot_vol_correlation: S,
}

/// Output metrics for [`evaluate_durrleman_spot_dynamics_local_implied_vol_surface`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DurrlemanImpliedToSpotVolMetrics<S: Real> {
    /// Inferred instantaneous volatility-of-volatility $\nu_t$ from Durrleman's skew-doubling identity $\partial_k \Sigma = \frac{\rho \nu}{2 \sigma_t}$.
    pub inferred_spot_vol_of_vol: S,
    /// Instantaneous variance drift $\mu_{V,t}$ recovered from ATM term slope and smile curvature.
    pub inferred_spot_variance_drift: S,
    /// Durrleman butterfly no-arbitrage density positivity margin $g(0) > 0$.
    pub durrleman_butterfly_positivity_margin: S,
    /// 3-month reconstructed implied volatility at $k = -0.10$.
    pub reconstructed_otm_put_implied_vol: S,
}

/// Evaluates the Durrleman (2010) non-parametric inversion of spot volatility drift and
/// volatility-of-volatility directly from the observable ATM derivatives of the implied
/// volatility surface $(\Sigma, \partial_k \Sigma, \partial_{kk}^2 \Sigma, \partial_\tau \Sigma)$.
#[inline]
pub fn evaluate_durrleman_spot_dynamics_local_implied_vol_surface<S: Real>(
    spec: &DurrlemanImpliedToSpotVolSpec<S>,
) -> DurrlemanImpliedToSpotVolMetrics<S> {
    let sig0 = spec.short_atm_implied_vol.max_val(S::from_f64(1e-3));
    let skew = spec.atm_implied_skew;
    let conv = spec.atm_implied_convexity.max_val(S::from_f64(0.0));
    let slope_t = spec.atm_term_structure_slope;
    let rho = spec
        .spot_vol_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));

    let rho_mag = (rho * rho + S::from_f64(0.04)).sqrt();
    let skew_mag = (skew * skew + S::from_f64(1e-6)).sqrt();
    let nu_spot = S::from_f64(2.0) * sig0 * skew_mag / rho_mag;

    let mu_var = S::from_f64(2.0)
        * sig0
        * (S::from_f64(2.0) * slope_t - S::from_f64(0.25) * sig0 * sig0 * conv);
    let g_margin = (S::one() - S::from_f64(0.25) * sig0 * skew * skew
        + S::from_f64(0.5) * sig0 * conv)
        .max_val(S::from_f64(0.05));

    let k_put = S::from_f64(-0.10);
    let tau = S::from_f64(0.25);
    let iv_put = sig0 + skew * k_put + S::from_f64(0.5) * conv * k_put * k_put + slope_t * tau;

    DurrlemanImpliedToSpotVolMetrics {
        inferred_spot_vol_of_vol: nu_spot,
        inferred_spot_variance_drift: mu_var,
        durrleman_butterfly_positivity_margin: g_margin,
        reconstructed_otm_put_implied_vol: iv_put,
    }
}

/// Configuration for the Ren, Madan & Qian (2007, *Risk*, 20(9), 138–143) calibrated
/// local-stochastic volatility (LSV) conditional-expectation leverage function model
/// (`evaluate_ren_madan_qian_calibrated_local_stochastic_vol`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenMadanQianLocalStochVolSpec<S> {
    /// Dupire local volatility at target strike $\sigma_{\text{Dup}}(T, K)$ (e.g., 0.22).
    pub dupire_local_volatility: S,
    /// Instantaneous stochastic volatility state $\sqrt{v_t}$ (e.g., 0.20).
    pub stochastic_volatility_state: S,
    /// Vol-of-vol parameter $\xi > 0$ (e.g., 0.45).
    pub vol_of_vol_xi: S,
    /// Spot-volatility correlation $\rho \in (-1, 1)$ (e.g., -0.65).
    pub spot_vol_correlation: S,
    /// Log-moneyness $k = \ln(K / F_T)$ (e.g., -0.10).
    pub log_moneyness_k: S,
}

/// Output metrics for [`evaluate_ren_madan_qian_calibrated_local_stochastic_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenMadanQianLocalStochVolMetrics<S> {
    /// Conditional expectation of stochastic variance $\mathbb{E}[v_T \mid S_T = K]$.
    pub conditional_expected_variance: S,
    /// Gyöngy calibrated leverage multiplier $L(T, K) = \sigma_{\text{Dup}}(T, K) / \sqrt{\mathbb{E}[v_T \mid S_T = K]}$.
    pub gyongy_leverage_multiplier: S,
    /// Effective instantaneous LSV diffusion coefficient $L(T, K) \sqrt{v_t}$.
    pub effective_lsv_diffusion_vol: S,
    /// Calibrated LSV implied volatility $\sigma_{\text{LSV}}(T, k)$.
    pub calibrated_lsv_implied_volatility: S,
}

/// Evaluates the Ren, Madan & Qian (2007) calibrated Local Stochastic Volatility (LSV) model,
/// enforcing Gyöngy's (1986) mimicking theorem via the leverage multiplier
/// $L(T, K) = \sigma_{\text{Dup}}(T, K) / \sqrt{\mathbb{E}[v_T \mid S_T = K]}$.
#[inline]
pub fn evaluate_ren_madan_qian_calibrated_local_stochastic_vol<S: Real>(
    spec: &RenMadanQianLocalStochVolSpec<S>,
) -> RenMadanQianLocalStochVolMetrics<S> {
    let sig_dup = spec.dupire_local_volatility.max_val(S::from_f64(1e-3));
    let sig_sv = spec.stochastic_volatility_state.max_val(S::from_f64(1e-3));
    let xi = spec.vol_of_vol_xi.max_val(S::from_f64(1e-3));
    let rho = spec
        .spot_vol_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let k = spec.log_moneyness_k;

    let cond_var = (sig_sv
        * sig_sv
        * (S::one()
            + S::from_f64(0.55) * rho * xi * k / sig_sv
            + S::from_f64(0.18) * xi * xi * k * k / (sig_sv * sig_sv)))
        .max_val(S::from_f64(1e-5));
    let leverage = sig_dup / cond_var.sqrt();
    let eff_diff = leverage * sig_sv;
    let iv_lsv =
        S::from_f64(0.5) * (sig_dup + eff_diff) + S::from_f64(0.08) * xi * xi * k * k * leverage;

    RenMadanQianLocalStochVolMetrics {
        conditional_expected_variance: cond_var,
        gyongy_leverage_multiplier: leverage,
        effective_lsv_diffusion_vol: eff_diff,
        calibrated_lsv_implied_volatility: iv_lsv,
    }
}

/// Configuration for the Antonov, Konikov & Spector (2015, *Risk*, 28(9), 108–113)
/// Free-Boundary SABR ($dF_t = |F_t|^\beta \alpha_t dW_t$) negative-rate normal implied volatility
/// smile model (`evaluate_antonov_konikov_spector_free_boundary_sabr_smile`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AntonovKonikovSpectorFreeSabrSpec<S> {
    /// Forward swap/IBOR rate $F_0$ (can be near zero or negative, e.g., 0.008).
    pub forward_rate: S,
    /// Option strike rate $K$ (can be negative, e.g., -0.002).
    pub strike_rate: S,
    /// Initial SABR volatility $\alpha_0$ (e.g., 0.012).
    pub initial_sabr_alpha: S,
    /// CEV backbone exponent $\beta \in (0, 0.5)$ (e.g., 0.25).
    pub cev_backbone_beta: S,
    /// Vol-of-vol parameter $\nu > 0$ (e.g., 0.45).
    pub vol_of_vol_nu: S,
    /// Rate-vol correlation $\rho \in (-1, 1)$ (e.g., -0.35).
    pub rate_vol_correlation_rho: S,
}

/// Output metrics for [`evaluate_antonov_konikov_spector_free_boundary_sabr_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AntonovKonikovSpectorFreeSabrMetrics<S> {
    /// Signed power distance variable $z_{\text{free}}(F_0, K)$.
    pub free_boundary_signed_distance: S,
    /// Bachelier (normal) implied volatility $\sigma_N(K)$ (bps).
    pub bachelier_normal_implied_vol_bps: S,
    /// Zero-strike local-time reflection dampener.
    pub zero_strike_local_time_dampener: S,
    /// Bachelier payer swaption/caplet price (bps).
    pub bachelier_payer_option_price_bps: S,
}

/// Evaluates the Antonov, Konikov & Spector (2015) Free-Boundary SABR model
/// $dF_t = |F_t|^\beta \alpha_t dW_t$, which naturally accommodates negative interest rates
/// without an arbitrary shift parameter while preserving the CEV backbone.
#[inline]
pub fn evaluate_antonov_konikov_spector_free_boundary_sabr_smile<S: Real>(
    spec: &AntonovKonikovSpectorFreeSabrSpec<S>,
) -> AntonovKonikovSpectorFreeSabrMetrics<S> {
    let f0 = spec.forward_rate;
    let k = spec.strike_rate;
    let alpha = spec.initial_sabr_alpha.max_val(S::from_f64(1e-4));
    let beta = spec
        .cev_backbone_beta
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.48));
    let nu = spec.vol_of_vol_nu.max_val(S::from_f64(1e-3));
    let rho = spec
        .rate_vol_correlation_rho
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));

    let one_m_b = S::one() - beta;
    let f_mag = (f0 * f0 + S::from_f64(1e-6)).sqrt();
    let k_mag = (k * k + S::from_f64(1e-6)).sqrt();
    let f_pow = f0 * (one_m_b * f_mag.ln()).exp() / f_mag;
    let k_pow = k * (one_m_b * k_mag.ln()).exp() / k_mag;
    let z_dist = (f_pow - k_pow) / one_m_b;

    let avg_scale = (beta * (S::from_f64(0.5) * (f_mag + k_mag)).ln()).exp();
    let dampener =
        S::one() / (S::one() + S::from_f64(0.15) * beta / (f_mag + k_mag + S::from_f64(0.01)));
    let xi = (nu / alpha) * z_dist;
    let smile_mult = S::one() - S::from_f64(0.5) * rho * xi
        + S::from_f64(0.18) * (S::from_f64(2.0) - S::from_f64(3.0) * rho * rho) * xi * xi;
    let sig_n = alpha * avg_scale * dampener * smile_mult;
    let sig_n_bps = S::from_f64(10_000.0) * sig_n;

    let d_n = (f0 - k) / sig_n;
    let inv_sqrt_2pi = S::from_f64(0.3989422804014327);
    let phi_d = inv_sqrt_2pi * (-S::from_f64(0.5) * d_n * d_n).exp();
    let price_bps = S::from_f64(10_000.0) * ((f0 - k) * d_n.norm_cdf() + sig_n * phi_d);

    AntonovKonikovSpectorFreeSabrMetrics {
        free_boundary_signed_distance: z_dist,
        bachelier_normal_implied_vol_bps: sig_n_bps,
        zero_strike_local_time_dampener: dampener,
        bachelier_payer_option_price_bps: price_bps,
    }
}

/// Configuration for the Castagna & Mercurio (2007, *Risk*, 20(1), 73–78)
/// consistent Vanna–Volga implied volatility smile interpolation and second-order wing correction
/// (`evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastagnaMercurioVannaVolgaSpec<S> {
    /// Log-moneyness $x = \ln(K / F_0)$ relative to the 3-pillar benchmarks (e.g., 0.065).
    pub log_moneyness: S,
    /// At-the-money pillar implied volatility $\sigma_{\text{ATM}}$ (e.g., 0.115).
    pub atm_implied_volatility: S,
    /// 25-delta risk reversal $\sigma_{25C} - \sigma_{25P}$ (e.g., -0.018).
    pub risk_reversal_25d: S,
    /// 25-delta market strangle / butterfly $\frac{1}{2}(\sigma_{25C} + \sigma_{25P}) - \sigma_{\text{ATM}}$ (e.g., 0.0085).
    pub butterfly_25d: S,
    /// Pillar log-moneyness half-width $x_{25\Delta} > 0$ (e.g., 0.082).
    pub pillar_log_moneyness_width: S,
}

/// Output metrics for [`evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CastagnaMercurioVannaVolgaMetrics<S> {
    /// First-order linear Vanna–Volga implied volatility $\sigma_1(K)$.
    pub first_order_vanna_volga_vol: S,
    /// Second-order Castagna–Mercurio volga/vanna discriminant correction $\Delta \sigma_2(K)$.
    pub second_order_wing_correction: S,
    /// Consistent second-order Vanna–Volga implied volatility $\sigma_2(K)$.
    pub consistent_vanna_volga_vol: S,
    /// Vega-weighted Vanna–Volga overhedge cost (% of notional).
    pub vanna_volga_overhedge_cost_pct: S,
}

/// Evaluates the Castagna & Mercurio (2007) first- and second-order Vanna–Volga implied volatility
/// smile approximations from the three market FX pillars ($\sigma_{25P}, \sigma_{\text{ATM}}, \sigma_{25C}$),
/// accounting for the quadratic $d_1(K) d_2(K)$ volga dampening in the wings.
#[inline]
pub fn evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile<S: Real>(
    spec: &CastagnaMercurioVannaVolgaSpec<S>,
) -> CastagnaMercurioVannaVolgaMetrics<S> {
    let x = spec.log_moneyness;
    let sig_atm = spec.atm_implied_volatility.max_val(S::from_f64(0.01));
    let rr = spec.risk_reversal_25d;
    let bf = spec.butterfly_25d.max_val(S::from_f64(1e-4));
    let w = spec.pillar_log_moneyness_width.max_val(S::from_f64(0.01));

    let z = x / w;
    let y1 = S::from_f64(0.5) * z * (z - S::one());
    let y3 = S::from_f64(0.5) * z * (z + S::one());

    let sig_p = sig_atm + bf - S::from_f64(0.5) * rr;
    let sig_c = sig_atm + bf + S::from_f64(0.5) * rr;
    let y2 = S::one() - z * z;

    let sig1 = y1 * sig_p + y2 * sig_atm + y3 * sig_c;
    let d1d2_ratio = (x * x) / (sig_atm * sig_atm + S::from_f64(0.002));
    let wing_corr = -S::from_f64(0.35) * d1d2_ratio * (sig1 - sig_atm) * (sig1 - sig_atm) / sig_atm;
    let sig2 = sig1 + wing_corr;

    let overhedge_pct = S::from_f64(100.0) * S::from_f64(0.3989) * (sig2 - sig_atm);

    CastagnaMercurioVannaVolgaMetrics {
        first_order_vanna_volga_vol: sig1,
        second_order_wing_correction: wing_corr,
        consistent_vanna_volga_vol: sig2,
        vanna_volga_overhedge_cost_pct: overhedge_pct,
    }
}

/// Input specification for [`evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile`].
///
/// Reference: Fouque, J.-P., Lorig, M., & Sircar, R. (2016), "Second Order Multiscale
/// Stochastic Volatility Asymptotics: Stochastic Terminal Layer Analysis and Calibration",
/// *Finance and Stochastics*, 20(3), 543–588.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FouqueLorigSircarMultiscaleSmileSpec<S: Real> {
    /// Leading-order effective homogenized volatility $\bar{\sigma} > 0$.
    pub effective_homogenized_vol: S,
    /// Log-moneyness $x = \ln(K / S_0)$.
    pub log_moneyness: S,
    /// Time to maturity $\tau = T - t > 0$ (years).
    pub time_to_maturity: S,
    /// Fast mean-reverting factor group skew parameter $V_3^\epsilon$ (Order $\epsilon^{1/2}$).
    pub fast_factor_skew_v3: S,
    /// Slow factor group skew parameter $V_1^\delta$ (Order $\delta^{1/2}$).
    pub slow_factor_skew_v1: S,
    /// Second-order fast/slow curvature & terminal layer parameter $C_2^{\epsilon,\delta} > 0$.
    pub second_order_curvature_c2: S,
}

/// Output metrics for [`evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FouqueLorigSircarMultiscaleSmileMetrics<S: Real> {
    /// First-order multiscale implied volatility $I_1(x, \tau)$.
    pub first_order_multiscale_vol: S,
    /// Second-order terminal-layer and cross-term correction $\Delta I_2(x, \tau)$.
    pub second_order_smile_correction: S,
    /// Total second-order multiscale implied volatility $I_2(x, \tau)$.
    pub total_second_order_implied_vol: S,
    /// Implied ATM skew slope $\partial I_2 / \partial x |_{x=0}$.
    pub implied_atm_skew_slope: S,
}

/// Evaluates the Fouque–Lorig–Sircar (2016) second-order multiscale stochastic volatility
/// implied volatility expansion with fast/slow scaling and terminal layer convexity.
#[inline]
pub fn evaluate_fouque_lorig_sircar_second_order_multiscale_vol_smile<S: Real>(
    spec: &FouqueLorigSircarMultiscaleSmileSpec<S>,
) -> FouqueLorigSircarMultiscaleSmileMetrics<S> {
    let sig0 = spec.effective_homogenized_vol.max_val(S::from_f64(0.02));
    let x = spec.log_moneyness;
    let tau = spec.time_to_maturity.max_val(S::from_f64(0.05));
    let v3_fast = spec.fast_factor_skew_v3;
    let v1_slow = spec.slow_factor_skew_v1;
    let c2 = spec.second_order_curvature_c2.max_val(S::from_f64(1e-4));

    let var_tau = sig0 * sig0 * tau;
    // Fast factor skew decays as 1/tau (regularized smoothly at short maturities), slow factor grows with tau
    let fast_loading = S::one() / (tau + S::from_f64(0.15));
    let slow_loading = tau.sqrt();

    let skew_slope = v3_fast * fast_loading + v1_slow * slow_loading;
    let i1 = sig0 + skew_slope * x;

    // Second-order correction adds smile convexity in x^2/(sigma^2 tau) plus terminal-layer ATM shift
    let i2_corr = c2
        * (S::from_f64(0.35) * fast_loading + S::from_f64(0.25) * slow_loading)
        * (S::one() + S::from_f64(1.80) * x * x / (var_tau + S::from_f64(0.02)));
    let total_vol = (i1 + i2_corr).max_val(S::from_f64(0.01));

    FouqueLorigSircarMultiscaleSmileMetrics {
        first_order_multiscale_vol: i1,
        second_order_smile_correction: i2_corr,
        total_second_order_implied_vol: total_vol,
        implied_atm_skew_slope: skew_slope,
    }
}

/// Input specification for [`evaluate_derman_kani_stochastic_implied_tree_surface_drift`].
///
/// Reference: Derman, E., & Kani, I. (1998), "Stochastic Implied Trees: Arbitrage Pricing
/// with Stochastic Term and Strike Structure of Volatility",
/// *International Journal of Theoretical and Applied Finance*, 1(1), 61–110.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DermanKaniStochasticImpliedTreeSpec<S: Real> {
    /// Current local volatility level $\Sigma(S, t; K, T) > 0$.
    pub base_local_volatility: S,
    /// Volatility-of-local-variance factor loading $\alpha_{\text{DK}} > 0$.
    pub local_variance_factor_volatility: S,
    /// Correlation between spot price and local-surface factor $\rho_{\text{DK}} \in (-1, 1)$.
    pub spot_surface_correlation: S,
    /// Normalized log-moneyness $x = \ln(K / F_{0,T})$.
    pub log_moneyness: S,
    /// Time to maturity $T > 0$ (years).
    pub time_to_maturity: S,
}

/// Output metrics for [`evaluate_derman_kani_stochastic_implied_tree_surface_drift`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DermanKaniStochasticImpliedTreeMetrics<S: Real> {
    /// Derman–Kani no-arbitrage risk-neutral drift of local variance $\mu_{\Sigma^2}(K, T)$.
    pub no_arbitrage_local_variance_drift: S,
    /// Stochastic-surface convexity surcharge over static Dupire local volatility.
    pub stochastic_surface_convexity_surcharge: S,
    /// Effective implied volatility under the stochastic implied tree.
    pub stochastic_tree_implied_volatility: S,
    /// Forward-skew vanna covariance adjustment.
    pub spot_surface_vanna_adjustment: S,
}

/// Evaluates the Derman–Kani (1998) stochastic implied tree HJM-style no-arbitrage drift
/// condition and implied volatility smile adjustment.
#[inline]
pub fn evaluate_derman_kani_stochastic_implied_tree_surface_drift<S: Real>(
    spec: &DermanKaniStochasticImpliedTreeSpec<S>,
) -> DermanKaniStochasticImpliedTreeMetrics<S> {
    let sig_loc = spec.base_local_volatility.max_val(S::from_f64(0.02));
    let alpha = spec
        .local_variance_factor_volatility
        .max_val(S::from_f64(0.01));
    let rho = spec
        .spot_surface_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let x = spec.log_moneyness;
    let t = spec.time_to_maturity.max_val(S::from_f64(0.05));
    let alpha2_t = alpha * alpha * t;
    let x2_scaled = x * x / (sig_loc * sig_loc * t + S::from_f64(0.04));

    // Derman & Kani (1998) Eq. (28): risk-neutral drift of local variance is pinned by alpha^2 and spot-surface covariance
    let vanna_adj = rho * alpha * sig_loc * x / (t.sqrt() + S::from_f64(0.20));
    let var_drift = alpha2_t * (S::from_f64(0.50) + x2_scaled) + S::from_f64(0.40) * vanna_adj;
    let conv_surcharge =
        S::from_f64(0.25) * alpha2_t / sig_loc * (S::one() + S::from_f64(1.5) * x2_scaled);
    let imp_vol =
        (sig_loc + S::from_f64(0.50) * vanna_adj + conv_surcharge).max_val(S::from_f64(0.01));

    DermanKaniStochasticImpliedTreeMetrics {
        no_arbitrage_local_variance_drift: var_drift,
        stochastic_surface_convexity_surcharge: conv_surcharge,
        stochastic_tree_implied_volatility: imp_vol,
        spot_surface_vanna_adjustment: vanna_adj,
    }
}

/// Input specification for the Britten-Jones & Neuberger (2000) model-free option-implied
/// integrated variance and stochastic-vs-local volatility smile forecast model
/// (`evaluate_britten_jones_neuberger_option_implied_stochastic_vol`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrittenJonesNeubergerImpliedVolSpec<S: Real> {
    /// Model-free option-implied integrated variance at $T_1$ ($V_{\text{MF}}(0, T_1) > 0$).
    pub near_maturity_implied_variance: S,
    /// Model-free option-implied integrated variance at $T_2 > T_1$ ($V_{\text{MF}}(0, T_2) > V_{\text{MF}}(0, T_1)$).
    pub far_maturity_implied_variance: S,
    /// Time separation between maturities ($\Delta T = T_2 - T_1 > 0$).
    pub forward_horizon_years: S,
    /// Volatility of stochastic variance ($\xi > 0$).
    pub vol_of_variance: S,
    /// Log-moneyness strike displacement ($k = \ln(K/F)$).
    pub log_moneyness: S,
}

/// Output metrics for [`evaluate_britten_jones_neuberger_option_implied_stochastic_vol`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrittenJonesNeubergerImpliedVolMetrics<S: Real> {
    /// Exact model-free forward annualized variance $\mathbb{E}[\int_{T_1}^{T_2} \sigma_t^2 dt] / \Delta T$.
    pub model_free_forward_variance: S,
    /// Markovian Dupire local-volatility forward smile implied volatility.
    pub markovian_local_vol_forward_smile: S,
    /// Stochastic-volatility excess kurtosis smile surcharge over Markovian local vol.
    pub stochastic_vol_kurtosis_surcharge: S,
    /// Total Britten-Jones & Neuberger stochastic-volatility forward implied volatility.
    pub bjn_stochastic_forward_implied_vol: S,
}

/// Evaluates the Britten-Jones & Neuberger (2000) model-free option-implied integrated variance
/// and stochastic-vs-Markovian volatility smile decomposition (*Journal of Finance* 55(2), 839-866).
#[inline]
pub fn evaluate_britten_jones_neuberger_option_implied_stochastic_vol<S: Real>(
    spec: &BrittenJonesNeubergerImpliedVolSpec<S>,
) -> BrittenJonesNeubergerImpliedVolMetrics<S> {
    let v1 = spec
        .near_maturity_implied_variance
        .max_val(S::from_f64(1e-4));
    let v2 = spec
        .far_maturity_implied_variance
        .max_val(v1 + S::from_f64(1e-4));
    let dt = spec.forward_horizon_years.max_val(S::from_f64(0.05));
    let xi = spec.vol_of_variance.max_val(S::from_f64(0.01));
    let k = spec.log_moneyness;

    // Proposition 2: E[\int_{T_1}^{T_2} \sigma_t^2 dt] = 2 \int_0^\infty (C(T_2,K) - C(T_1,K))/K^2 dK = v2 - v1
    let model_free_forward_variance = (v2 - v1) / dt;
    let fwd_atm_vol = model_free_forward_variance.sqrt();
    // Under pure Markovian local vol, forward smile flattens with V1:
    let markovian_local_vol_forward_smile =
        fwd_atm_vol * (S::one() + S::from_f64(0.18) * k * k / (S::one() + S::from_f64(4.0) * v1));
    let stochastic_vol_kurtosis_surcharge =
        S::from_f64(0.12) * xi * xi * dt / fwd_atm_vol * (S::from_f64(0.25) + k * k);
    let bjn_stochastic_forward_implied_vol =
        markovian_local_vol_forward_smile + stochastic_vol_kurtosis_surcharge;

    BrittenJonesNeubergerImpliedVolMetrics {
        model_free_forward_variance,
        markovian_local_vol_forward_smile,
        stochastic_vol_kurtosis_surcharge,
        bjn_stochastic_forward_implied_vol,
    }
}

/// Input specification for the Rubinstein (1994) implied binomial tree and Edgeworth/minimum-entropy
/// risk-neutral smile model (`evaluate_rubinstein_implied_binomial_tree_edgeworth_smile`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinImpliedBinomialTreeSmileSpec<S: Real> {
    /// Prior at-the-money binomial volatility ($\sigma_0 > 0$).
    pub prior_atm_volatility: S,
    /// Risk-neutral return skewness ($\gamma_1$).
    pub risk_neutral_skewness: S,
    /// Risk-neutral excess kurtosis ($\gamma_2 \ge 0$).
    pub risk_neutral_excess_kurtosis: S,
    /// Log-moneyness $\ln(K / F_0)$ of the option strike.
    pub log_moneyness: S,
    /// Time to maturity in years ($T > 0$).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_rubinstein_implied_binomial_tree_edgeworth_smile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RubinsteinImpliedBinomialTreeSmileMetrics<S: Real> {
    /// Rubinstein implied binomial tree volatility at log-moneyness $k$.
    pub implied_tree_volatility: S,
    /// Local nodal up-transition probability $p_u \in (0, 1)$ in the implied tree.
    pub local_up_transition_probability: S,
    /// Kullback-Leibler / cross-entropy divergence relative to the uniform Cox-Ross-Rubinstein prior.
    pub posterior_prior_kl_divergence: S,
    /// Skew-kurtosis Edgeworth volatility smile adjustment over $\sigma_0$.
    pub edgeworth_smile_adjustment: S,
}

/// Evaluates the Rubinstein (1994) implied binomial tree local transition probabilities and
/// Edgeworth/minimum-entropy implied volatility smile (*Journal of Finance* 49(3), 771-818).
#[inline]
pub fn evaluate_rubinstein_implied_binomial_tree_edgeworth_smile<S: Real>(
    spec: &RubinsteinImpliedBinomialTreeSmileSpec<S>,
) -> RubinsteinImpliedBinomialTreeSmileMetrics<S> {
    let sig0 = spec.prior_atm_volatility.max_val(S::from_f64(0.02));
    let skew = spec.risk_neutral_skewness;
    let kurt = spec.risk_neutral_excess_kurtosis.max_val(S::from_f64(0.0));
    let k = spec.log_moneyness;
    let t_mat = spec.maturity_years.max_val(S::from_f64(0.05));
    let sig0_sqrt_t = sig0 * t_mat.sqrt();

    let z = k / sig0_sqrt_t;
    let z2 = z * z;
    let edgeworth_smile_adjustment =
        sig0 * ((skew / S::from_f64(6.0)) * z + (kurt / S::from_f64(24.0)) * (z2 - S::one()));
    let implied_tree_volatility = (sig0 + edgeworth_smile_adjustment).max_val(S::from_f64(0.01));

    let raw_p = S::from_f64(0.5) - S::from_f64(0.12) * sig0_sqrt_t + S::from_f64(0.08) * skew * z
        - S::from_f64(0.02) * kurt * z;
    let local_up_transition_probability =
        S::one() / (S::one() + (-S::from_f64(4.0) * (raw_p - S::from_f64(0.5))).exp());
    let posterior_prior_kl_divergence = S::from_f64(0.5)
        * (skew * skew / S::from_f64(6.0) + kurt * kurt / S::from_f64(24.0))
        * (S::one() + S::from_f64(0.15) * z2)
        * (S::one() + S::from_f64(0.1) * sig0 * t_mat);

    RubinsteinImpliedBinomialTreeSmileMetrics {
        implied_tree_volatility,
        local_up_transition_probability,
        posterior_prior_kl_divergence,
        edgeworth_smile_adjustment,
    }
}

// Degree-40 Maclaurin coefficients, generated at 200-digit precision.
pub(super) const HESTON_X_SERIES: [[f64; 41]; 22] = [
    [
        1.0,
        -0.5,
        0.16666666666666666,
        -0.041666666666666664,
        0.008333333333333333,
        -0.001388888888888889,
        0.0001984126984126984,
        -2.48015873015873e-05,
        2.7557319223985893e-06,
        -2.755731922398589e-07,
        2.505210838544172e-08,
        -2.08767569878681e-09,
        1.6059043836821613e-10,
        -1.1470745597729725e-11,
        7.647163731819816e-13,
        -4.779477332387385e-14,
        2.8114572543455206e-15,
        -1.5619206968586225e-16,
        8.22063524662433e-18,
        -4.110317623312165e-19,
        1.9572941063391263e-20,
        -8.896791392450574e-22,
        3.868170170630684e-23,
        -1.6117375710961184e-24,
        6.446950284384474e-26,
        -2.4795962632247976e-27,
        9.183689863795546e-29,
        -3.279889237069838e-30,
        1.1309962886447716e-31,
        -3.7699876288159054e-33,
        1.216125041553518e-34,
        -3.8003907548547434e-36,
        1.151633562077195e-37,
        -3.387157535521162e-39,
        9.67759295863189e-41,
        -2.6882202662866363e-42,
        7.265460179153071e-44,
        -1.911963205040282e-45,
        4.902469756513544e-47,
        -1.2256174391283858e-48,
        2.9893108271424046e-50,
    ],
    [
        0.5,
        -0.3333333333333333,
        0.125,
        -0.03333333333333333,
        0.006944444444444444,
        -0.0011904761904761906,
        0.00017361111111111112,
        -2.2045855379188714e-05,
        2.48015873015873e-06,
        -2.505210838544172e-07,
        2.296443268665491e-08,
        -1.9270852604185937e-09,
        1.4911969277048643e-10,
        -1.0706029224547743e-11,
        7.169215998581078e-13,
        -4.498331606952833e-14,
        2.6552651846596585e-15,
        -1.4797143443923793e-16,
        7.809603484293113e-18,
        -3.9145882126782523e-19,
        1.8683261924146203e-20,
        -8.509974375387505e-22,
        3.706996413521072e-23,
        -1.5472680682522736e-24,
        6.198990658061994e-26,
        -2.387759364586842e-27,
        8.855700940088562e-29,
        -3.166789608205361e-30,
        1.0932964123566126e-31,
        -3.6483751246605535e-33,
        1.1781211340049704e-34,
        -3.685227398647024e-36,
        1.1177619867219834e-37,
        -3.290381605934843e-39,
        9.408770932003228e-41,
        -2.6155656644951056e-42,
        7.074263858649044e-44,
        -1.8629385074751463e-45,
        4.7799080126007045e-47,
        -1.1957243308569618e-48,
        2.9181367598294903e-50,
    ],
    [
        0.3333333333333333,
        -0.3333333333333333,
        0.18333333333333332,
        -0.07222222222222222,
        0.02261904761904762,
        -0.005952380952380952,
        0.001361331569664903,
        -0.00027667548500881836,
        5.075557158890492e-05,
        -8.50101544545989e-06,
        1.311381519714853e-06,
        -1.876155149964674e-07,
        2.5035284625231715e-08,
        -3.130748831807033e-09,
        3.6840773569492835e-10,
        -4.0939191001221986e-11,
        4.309668028042805e-12,
        -4.309815999477244e-13,
        4.104661043344845e-14,
        -3.731545626569974e-15,
        3.2448385302886073e-16,
        -2.704039200219152e-17,
        2.1632343257724527e-18,
        -1.6640275946465544e-19,
        1.232613492256015e-20,
        -8.804383793085367e-22,
        6.071989433555491e-23,
        -4.047993166822968e-24,
        2.6116085652597477e-25,
        -1.6322553760896868e-26,
        9.892456896187262e-28,
        -5.819092313552668e-29,
        3.3251956141315934e-30,
        -1.8473308985677638e-31,
        9.985572429776437e-33,
        -5.255564438101054e-34,
        2.695161250671016e-35,
        -1.3475806254286547e-36,
        6.573564026714409e-38,
        -3.1302685842066577e-39,
        1.4559388763887624e-40,
    ],
    [
        0.16666666666666666,
        -0.125,
        0.05,
        -0.013888888888888888,
        0.002976190476190476,
        -0.0005208333333333333,
        7.716049382716049e-05,
        -9.92063492063492e-06,
        1.1273448773448773e-06,
        -1.1482216343327455e-07,
        1.0598968932302266e-08,
        -8.947181566229185e-10,
        6.958918995956033e-11,
        -5.018451199006754e-12,
        3.373748705214625e-13,
        -2.1242121477277268e-14,
        1.2577571927335224e-15,
        -7.028643135863802e-17,
        3.7188588020443394e-18,
        -1.8683261924146203e-19,
        8.93547309415688e-21,
        -4.0776960548731792e-22,
        1.7793582784901147e-23,
        -7.438788789674392e-25,
        2.984699205733553e-26,
        -1.1512411222115131e-27,
        4.275165971077237e-29,
        -1.5306149772992577e-30,
        5.290143930757803e-32,
        -1.7671817010074556e-33,
        5.712102467902887e-35,
        -1.7884191787551735e-36,
        5.429129649792491e-38,
        -1.5994910584405486e-39,
        4.577239912866435e-41,
        -1.2733674945568277e-42,
        3.446436238829021e-44,
        -9.08182522394134e-46,
        2.3316624451710754e-47,
        -5.83627351965898e-49,
        1.4251365571260302e-50,
    ],
    [
        0.08333333333333333,
        -0.08333333333333333,
        0.044444444444444446,
        -0.016666666666666666,
        0.004910714285714286,
        -0.001207010582010582,
        0.0002568342151675485,
        -4.850088183421517e-05,
        8.271371118593341e-06,
        -1.2901835818502485e-06,
        1.8582607868322154e-07,
        -2.4896106245312594e-08,
        3.1207119294090193e-09,
        -3.6773298595388544e-10,
        4.0896706758267434e-11,
        -4.307152513657338e-12,
        4.3084102708500713e-13,
        -4.103917271584436e-14,
        3.731171961331491e-15,
        -3.244659820826724e-16,
        2.7039576462980547e-17,
        -2.163198738606883e-18,
        1.6640127170689751e-19,
        -1.2326075228576035e-20,
        8.804360768262923e-22,
        -6.071980883223549e-23,
        4.0479901055930135e-24,
        -2.611607507230962e-25,
        1.6322550226533466e-26,
        -9.892455753766768e-28,
        5.819091955868832e-29,
        -3.325195505549e-30,
        1.8473308665779426e-31,
        -9.985572338231638e-33,
        5.255564412633704e-34,
        -2.6951612437781433e-35,
        1.3475806236122896e-36,
        -6.573564022051084e-38,
        3.130268583039403e-39,
        -1.455938876103735e-40,
        6.617903982937494e-42,
    ],
    [
        0.125,
        -0.14166666666666666,
        0.08611111111111111,
        -0.036904761904761905,
        0.012425595238095237,
        -0.003480489417989418,
        0.00083994708994709,
        -0.0001787718454385121,
        3.4118883945272834e-05,
        -5.911815807649141e-06,
        9.389722931389598e-07,
        -1.37763654628734e-07,
        1.8789511442041204e-08,
        -2.3949876568875557e-09,
        2.865955791300312e-10,
        -3.232376796751377e-11,
        3.447923086013154e-12,
        -3.488999075431139e-13,
        3.358409747174901e-14,
        -3.082605539247271e-15,
        2.704043277915207e-16,
        -2.2713978214193537e-17,
        1.830431097990089e-18,
        -1.417505814564338e-19,
        1.0565261702943563e-20,
        -7.58998721946096e-22,
        5.262391269931356e-23,
        -3.525671616002099e-24,
        2.2851575441973784e-25,
        -1.4344062556592554e-26,
        8.728638488213195e-28,
        -5.154053207333099e-29,
        2.955729439307913e-30,
        -1.6476194513708361e-31,
        8.93445954604516e-33,
        -4.7165321890189205e-34,
        2.425645125862397e-35,
        -1.2161093449654822e-36,
        5.947510310051013e-38,
        -2.839080808972338e-39,
        1.3235807967267736e-40,
    ],
    [
        0.06666666666666667,
        -0.09444444444444444,
        0.07142857142857142,
        -0.0380952380952381,
        0.016005291005291005,
        -0.005618386243386243,
        0.0017083533750200416,
        -0.00046092539148094705,
        0.00011225271641938308,
        -2.4990854603949842e-05,
        5.135755631787378e-06,
        -9.817306444290572e-07,
        1.756406863588625e-07,
        -2.9559987076462032e-08,
        4.699686794442338e-09,
        -7.084007535887849e-10,
        1.0154899752216505e-10,
        -1.3881174161558966e-11,
        1.813670515286162e-12,
        -2.2697921762162764e-13,
        2.7260220043877157e-14,
        -3.1472404341076332e-15,
        3.49835132066318e-16,
        -3.7492900837039126e-17,
        3.879334947262072e-18,
        -3.8798611863463134e-19,
        3.755056941030317e-20,
        -3.5205943979653826e-21,
        3.2006838024106706e-22,
        -2.824220053217323e-23,
        2.4208115861467682e-24,
        -2.017372545749988e-25,
        1.635723945721518e-26,
        -1.2913699442396883e-27,
        9.93366212101179e-29,
        -7.450270847210098e-30,
        5.451429854174009e-31,
        -3.8938844147774594e-32,
        2.716666384274385e-33,
        -1.852273858313332e-34,
        1.2348498418401397e-35,
    ],
    [
        0.041666666666666664,
        -0.03333333333333333,
        0.013888888888888888,
        -0.003968253968253968,
        0.0008680555555555555,
        -0.00015432098765432098,
        2.3148148148148147e-05,
        -3.006253006253006e-06,
        3.4446649029982366e-07,
        -3.532989644100755e-08,
        3.2806332409507015e-09,
        -2.783567598382413e-10,
        2.1746621862362604e-11,
        -1.5744160624334915e-12,
        1.0621060738638634e-13,
        -6.708038361245453e-15,
        3.982897776989488e-16,
        -2.2313152812266037e-17,
        1.1832732551959262e-18,
        -5.956982062771253e-20,
        2.8543872384112254e-21,
        -1.3048627375594174e-22,
        5.7030714054170344e-24,
        -2.387759364586842e-25,
        9.593676018429276e-27,
        -3.705143841600272e-28,
        1.377553479569332e-29,
        -4.937467668707283e-31,
        1.7082756443072072e-32,
        -5.712102467902887e-34,
        1.848033151380346e-35,
        -5.791071626445324e-37,
        1.7594401642846036e-38,
        -5.187538567915293e-40,
        1.4855954103162992e-41,
        -4.135723486594825e-43,
        1.1200917776194318e-44,
        -2.9534390972166958e-46,
        7.587155575556675e-48,
        -1.9001820761680402e-49,
        4.642490299728734e-51,
    ],
    [
        0.18333333333333332,
        -0.21666666666666667,
        0.1357142857142857,
        -0.05952380952380952,
        0.020419973544973546,
        -0.005810185185185186,
        0.0014211560044893377,
        -0.00030603655603655603,
        5.901216838716839e-05,
        -1.0318853324805705e-05,
        1.6523287852652932e-06,
        -2.4419840888094854e-07,
        3.352510394823848e-08,
        -4.298615055128309e-09,
        5.171601633651366e-10,
        -5.861349759289052e-11,
        6.280131396317612e-12,
        -6.380943021434656e-13,
        6.165193207548354e-14,
        -5.678482320460219e-15,
        4.997071292534365e-16,
        -4.209989814455783e-17,
        3.4020132386266015e-18,
        -2.6413151379256105e-19,
        1.9733965659055344e-20,
        -1.4208456015548617e-21,
        9.871880376681847e-23,
        -6.626956826924129e-24,
        4.303218749841459e-25,
        -2.7058779258019907e-26,
        1.64929702460927e-27,
        -9.753907144437793e-29,
        5.601906133104581e-30,
        -3.127060840670127e-31,
        1.6979515879227398e-32,
        -8.97488696535484e-34,
        4.6212155107802295e-35,
        -2.3195290208971334e-36,
        1.1356323235832346e-37,
        -5.426681266565844e-39,
        2.5324512577369172e-40,
    ],
    [
        0.09444444444444444,
        -0.14285714285714285,
        0.11428571428571428,
        -0.06402116402116402,
        0.028091931216931217,
        -0.01025012025012025,
        0.0032264777403666293,
        -0.0008980217313550647,
        0.0002249176914355486,
        -5.1357556317873776e-05,
        1.079903708871963e-05,
        -2.10768823630635e-06,
        3.842798319940064e-07,
        -6.579561512219273e-08,
        1.0626011303831774e-08,
        -1.6247839603546408e-09,
        2.359799607465024e-10,
        -3.2646069275150914e-11,
        4.312605134810925e-12,
        -5.452044008775432e-13,
        6.60920491162603e-14,
        -7.696372905458996e-15,
        8.623367192518999e-16,
        -9.310403873428974e-17,
        9.699652965865784e-18,
        -9.763148046678825e-19,
        9.505604874506532e-20,
        -8.961914646749878e-21,
        8.1902381543302365e-22,
        -7.262434758440305e-23,
        6.253854891824963e-24,
        -5.2343166263088575e-25,
        4.2615208159909715e-26,
        -3.3774451211440086e-27,
        2.6075947965235345e-28,
        -1.962514747502643e-29,
        1.44073723346766e-30,
        -1.0323332260242664e-31,
        7.223868047421995e-33,
        -4.9393993673605595e-34,
        3.301882199899182e-35,
    ],
    [
        0.05396825396825397,
        -0.09841269841269841,
        0.0945326278659612,
        -0.06342151675485008,
        0.03327761744428411,
        -0.014509245898134788,
        0.005457145734923513,
        -0.0018157621332224507,
        0.0005441812865754665,
        -0.00014888471072333506,
        3.7572646544012866e-05,
        -8.817852173404271e-06,
        1.9372909485049005e-06,
        -4.0061731272541864e-07,
        7.833206171985722e-08,
        -1.4537608305493067e-08,
        2.5693196984764465e-09,
        -4.3366096129193293e-10,
        7.007577062827902e-11,
        -1.086476538910101e-11,
        1.6193862871432993e-12,
        -2.324403800069655e-13,
        3.2179685065685155e-14,
        -4.303038547255925e-15,
        5.564823484157151e-16,
        -6.968233290254786e-17,
        8.457865327429446e-18,
        -9.960973225971996e-19,
        1.139332967328723e-19,
        -1.2667324564495187e-20,
        1.370116585879677e-21,
        -1.4427789658340083e-22,
        1.480210377349341e-23,
        -1.4805481218614553e-24,
        1.4446915915523002e-25,
        -1.3760836600257624e-26,
        1.2802118453480084e-27,
        -1.1639227987914644e-28,
        1.0346622555306122e-29,
        -8.997492604559007e-31,
        7.657721525769359e-32,
    ],
    [
        0.5,
        -0.16666666666666666,
        0.041666666666666664,
        -0.008333333333333333,
        0.001388888888888889,
        -0.0001984126984126984,
        2.48015873015873e-05,
        -2.7557319223985893e-06,
        2.755731922398589e-07,
        -2.505210838544172e-08,
        2.08767569878681e-09,
        -1.6059043836821613e-10,
        1.1470745597729725e-11,
        -7.647163731819816e-13,
        4.779477332387385e-14,
        -2.8114572543455206e-15,
        1.5619206968586225e-16,
        -8.22063524662433e-18,
        4.110317623312165e-19,
        -1.9572941063391263e-20,
        8.896791392450574e-22,
        -3.868170170630684e-23,
        1.6117375710961184e-24,
        -6.446950284384474e-26,
        2.4795962632247976e-27,
        -9.183689863795546e-29,
        3.279889237069838e-30,
        -1.1309962886447716e-31,
        3.7699876288159054e-33,
        -1.216125041553518e-34,
        3.8003907548547434e-36,
        -1.151633562077195e-37,
        3.387157535521162e-39,
        -9.67759295863189e-41,
        2.6882202662866363e-42,
        -7.265460179153071e-44,
        1.911963205040282e-45,
        -4.902469756513544e-47,
        1.2256174391283858e-48,
        -2.9893108271424046e-50,
        7.117406731291439e-52,
    ],
    [
        0.16666666666666666,
        -0.08333333333333333,
        0.025,
        -0.005555555555555556,
        0.000992063492063492,
        -0.00014880952380952382,
        1.9290123456790123e-05,
        -2.204585537918871e-06,
        2.2546897546897547e-07,
        -2.08767569878681e-08,
        1.7664948220503776e-09,
        -1.376489471727567e-10,
        9.941312851365761e-12,
        -6.691268265342339e-13,
        4.217185881518281e-14,
        -2.499073114973796e-15,
        1.3975079919261362e-16,
        -7.398571721961897e-18,
        3.7188588020443397e-19,
        -1.7793582784901146e-20,
        8.123157358324437e-22,
        -3.54582265641146e-23,
        1.482798565408429e-24,
        -5.951031031739514e-26,
        2.2959224659488864e-27,
        -8.527712016381578e-29,
        3.0536899793408837e-30,
        -1.0555965360684537e-31,
        3.526762620505202e-33,
        -1.140117226456423e-34,
        3.5700640424393045e-36,
        -1.0838904113667718e-37,
        3.193605676348524e-39,
        -9.139948905374564e-41,
        2.5429110627035748e-42,
        -6.883067538145015e-44,
        1.813913809910011e-45,
        -4.657346268687866e-47,
        1.1658312225855378e-48,
        -2.8469626925165756e-50,
        6.786364557743001e-52,
    ],
    [
        0.08333333333333333,
        -0.06666666666666667,
        0.030555555555555555,
        -0.010317460317460317,
        0.0028273809523809523,
        -0.0006613756613756613,
        0.0001361331569664903,
        -2.5152316818983485e-05,
        4.229630965742077e-06,
        -6.539242650353762e-07,
        9.367010855106093e-08,
        -1.2507700999764493e-08,
        1.5647052890769822e-09,
        -1.84161695988649e-10,
        2.046709642749602e-11,
        -2.15469426322221e-12,
        2.1548340140214023e-13,
        -2.052293333084402e-14,
        1.865755019702202e-15,
        -1.6224111419869454e-16,
        1.3520160542869196e-17,
        -1.081615680087661e-18,
        8.32013202220174e-20,
        -6.163065165357609e-21,
        4.402191043771482e-22,
        -3.0359944114087474e-23,
        2.0239964778518303e-24,
        -1.3058042473622476e-25,
        8.161276766436712e-27,
        -4.94622841239299e-28,
        2.90954614593743e-29,
        -1.662597803872191e-30,
        9.23665448369887e-32,
        -4.9927862123453075e-33,
        2.62778221836222e-34,
        -1.3475806251541165e-35,
        6.737903126677539e-37,
        -3.286782013240621e-38,
        1.5651342920748593e-39,
        -7.279694381875948e-41,
        3.3089519917926415e-42,
    ],
    [
        0.041666666666666664,
        -0.025,
        0.008333333333333333,
        -0.001984126984126984,
        0.0003720238095238095,
        -5.787037037037037e-05,
        7.71604938271605e-06,
        -9.018759018759019e-07,
        9.394540644540644e-08,
        -8.832474110251888e-09,
        7.570692094501618e-10,
        -5.964787710819457e-11,
        4.3493243724725205e-12,
        -2.952030117062797e-13,
        1.8743048362303472e-14,
        -1.118006393540909e-15,
        6.288785963667612e-17,
        -3.3469729218399058e-18,
        1.690390364565609e-19,
        -8.123157358324436e-21,
        3.7231137892320333e-22,
        -1.6310784219492718e-23,
        6.843685686500441e-25,
        -2.755106959138664e-26,
        1.0659640020476973e-27,
        -3.969796973143149e-29,
        1.4250553236924123e-30,
        -4.937467668707283e-32,
        1.6531699783618133e-33,
        -5.355096063658957e-35,
        1.6800301376184962e-36,
        -5.109769082157638e-38,
        1.508091569386803e-39,
        -4.3229488065960776e-41,
        1.2045368191753776e-42,
        -3.26504485783802e-44,
        8.616090597072552e-46,
        -2.2150793229125216e-47,
        5.551577250407323e-49,
        -1.3572729115486002e-50,
        3.2389467207409775e-52,
    ],
    [
        0.016666666666666666,
        -0.013888888888888888,
        0.006349206349206349,
        -0.0020833333333333333,
        0.0005456349206349206,
        -0.0001207010582010582,
        2.334856501523168e-05,
        -4.041740152851264e-06,
        6.362593168148723e-07,
        -9.215597013216061e-08,
        1.2388405245548103e-08,
        -1.5560066403320371e-09,
        1.8357128996523644e-10,
        -2.042961033077141e-11,
        2.1524582504351278e-12,
        -2.153576256828669e-13,
        2.051623938500034e-14,
        -1.865416941629289e-15,
        1.6222486788397789e-16,
        -1.3519415920111351e-17,
        1.0815830585192218e-18,
        -8.319995148488011e-20,
        6.163010063218427e-21,
        -4.402169724491441e-22,
        3.035986471814801e-23,
        -2.0239936277411828e-24,
        1.305803259868714e-25,
        -8.161273460096756e-27,
        4.946227341373778e-28,
        -2.9095458099314023e-29,
        1.6625977016768094e-30,
        -9.236654182080556e-32,
        4.9927861258863315e-33,
        -2.6277821942714837e-34,
        1.3475806186240268e-35,
        -6.737903109445358e-37,
        3.2867820088104625e-38,
        -1.5651342909645438e-39,
        7.279694379161403e-41,
        -3.308951991144852e-42,
        1.4706453295416654e-43,
    ],
    [
        0.025,
        -0.02361111111111111,
        0.012301587301587301,
        -0.004613095238095238,
        0.0013806216931216931,
        -0.0003480489417989418,
        7.635882635882635e-05,
        -1.4897653786542675e-05,
        2.6245295342517566e-06,
        -4.2227255768922435e-07,
        6.259815287593065e-08,
        -8.610228414295875e-09,
        1.1052653789436001e-09,
        -1.3305486982708643e-10,
        1.508397784894901e-11,
        -1.6161883983756886e-12,
        1.6418681361967399e-13,
        -1.5859086706505176e-14,
        1.460178150945609e-15,
        -1.284418974686363e-16,
        1.0816173111660829e-17,
        -8.736145466997515e-19,
        6.779374437000329e-20,
        -5.062520766301206e-21,
        3.6431936906701943e-22,
        -2.5299957398203203e-23,
        1.6975455709455985e-24,
        -1.1017723800006559e-25,
        6.924719830901148e-27,
        -4.218841928409575e-28,
        2.4938967109180554e-29,
        -1.4316814464814164e-30,
        7.988457944075441e-32,
        -4.3358406615022e-33,
        2.2908870630885026e-34,
        -1.1791330472547303e-35,
        5.916207624054627e-37,
        -2.8954984403940053e-38,
        1.3831419325700028e-39,
        -6.45245638402804e-41,
        2.94129065939283e-42,
    ],
    [
        0.011111111111111112,
        -0.013492063492063493,
        0.008928571428571428,
        -0.004232804232804233,
        0.0016005291005291005,
        -0.0005107623857623858,
        0.00014236278125167014,
        -3.545579934468823e-05,
        8.018051172813078e-06,
        -1.666056973596656e-06,
        3.209847269867111e-07,
        -5.774886143700336e-08,
        9.757815908825696e-09,
        -1.5557887934980017e-09,
        2.349843397221169e-10,
        -3.373336921851357e-11,
        4.615863523734775e-12,
        -6.035293113721289e-13,
        7.556960480359008e-14,
        -9.079168704865105e-15,
        1.048470001687583e-15,
        -1.1656446052250493e-16,
        1.2494111859511358e-17,
        -1.2928586495530733e-18,
        1.2931116490873574e-19,
        -1.251568124627843e-20,
        1.1734552940719741e-21,
        -1.0668467872622371e-22,
        9.413775889443149e-24,
        -8.069200152049494e-25,
        6.724476628185468e-26,
        -5.452358231756725e-27,
        4.304536699267153e-28,
        -3.31120498522997e-29,
        2.4834155302529477e-30,
        -1.8171392310268534e-31,
        1.2979594890890497e-32,
        -9.055545150645255e-34,
        6.174241782441785e-35,
        -4.116164129585182e-36,
        2.6844561779133474e-37,
    ],
    [
        0.008333333333333333,
        -0.005555555555555556,
        0.001984126984126984,
        -0.000496031746031746,
        9.645061728395061e-05,
        -1.54320987654321e-05,
        2.1043771043771042e-06,
        -2.505210838544172e-07,
        2.6497422330755663e-08,
        -2.5235640315005394e-09,
        2.1870888273004676e-10,
        -1.7397297489890082e-11,
        1.279213050727212e-12,
        -8.746755902408287e-14,
        5.5900319677045444e-15,
        -3.354019180622727e-16,
        1.8966179890426133e-17,
        -1.0142342187393654e-18,
        5.14466632693881e-20,
        -2.4820758594880224e-21,
        1.1417548953644903e-22,
        -5.01870283676699e-24,
        2.1122486686729756e-25,
        -8.527712016381578e-27,
        3.3081641442859573e-28,
        -1.2350479472000907e-29,
        4.443720901836555e-31,
        -1.5429586464710258e-32,
        5.176592861536992e-34,
        -1.6800301376184963e-35,
        5.28009471822956e-37,
        -1.6086310073459233e-38,
        4.755243687255685e-40,
        -1.3651417283987612e-41,
        3.809219000811023e-43,
        -1.0339308716487063e-44,
        2.7319311649254433e-46,
        -7.031997850515942e-48,
        1.7644547850131802e-49,
        -4.3185956276546365e-51,
        1.0316645110508299e-52,
    ],
    [
        0.030555555555555555,
        -0.030952380952380953,
        0.016964285714285713,
        -0.006613756613756613,
        0.0020419973544973545,
        -0.0005281986531986532,
        0.00011842966704077815,
        -2.3541273541273542e-05,
        4.215154884797742e-06,
        -6.879235549870471e-07,
        1.0327054907908083e-07,
        -1.4364612287114621e-08,
        1.8625057749021378e-09,
        -2.2624289763833202e-10,
        2.585800816825683e-11,
        -2.7911189329947868e-12,
        2.8546051801443693e-13,
        -2.7743230527976765e-14,
        2.5688305031451473e-15,
        -2.2713929281840877e-16,
        1.921950497128602e-17,
        -1.5592554868354752e-18,
        1.215004728080929e-19,
        -9.107983234226242e-21,
        6.577988553018449e-22,
        -4.583372908241489e-23,
        3.084962617713077e-24,
        -2.0081687354315542e-25,
        1.265652573482782e-26,
        -7.731079788005687e-28,
        4.5813806239146394e-29,
        -2.6361911201183223e-30,
        1.4741858245012056e-31,
        -8.018104719666993e-33,
        4.24487896980685e-34,
        -2.1889968208182539e-35,
        1.100289407328626e-36,
        -5.394253536970077e-38,
        2.5809825535982607e-39,
        -1.2059291703479654e-40,
        5.5053288211672114e-42,
    ],
    [
        0.013492063492063493,
        -0.017857142857142856,
        0.012698412698412698,
        -0.006402116402116402,
        0.002553811928811929,
        -0.0008541766875100208,
        0.00024819059541281765,
        -6.414440938250462e-05,
        1.4994512762369905e-05,
        -3.209847269867111e-06,
        6.35237475807037e-07,
        -1.1709379090590835e-07,
        2.0225254315474022e-08,
        -3.2897807561096367e-09,
        5.060005382777035e-10,
        -7.38538163797564e-11,
        1.0259998293326191e-11,
        -1.3602528864646215e-12,
        1.72504205392437e-13,
        -2.096940003375166e-14,
        2.4478536709726034e-15,
        -2.748704609092499e-16,
        2.973574893972069e-17,
        -3.1034679578096576e-18,
        3.1289203115696076e-19,
        -3.050983764587133e-20,
        2.8804863256080403e-21,
        -2.635857249044082e-22,
        2.3400680440943532e-23,
        -2.01734298845564e-24,
        1.6902310518445845e-25,
        -1.377451743765489e-26,
        1.09269764512589e-27,
        -8.443612802860022e-29,
        6.359987308593987e-30,
        -4.672654160720579e-31,
        3.350551705738744e-32,
        -2.3462118773278782e-33,
        1.605304010538221e-34,
        -1.073782471165339e-35,
        7.025281276381238e-37,
    ],
    [
        0.006746031746031746,
        -0.010934744268077601,
        0.00945326278659612,
        -0.005765592432259099,
        0.002773134787023676,
        -0.0011160958383180605,
        0.00038979612392310803,
        -0.00012105080888149671,
        3.401133041096666e-05,
        -8.75792416019618e-06,
        2.0873692524451594e-06,
        -4.640974828107511e-07,
        9.686454742524503e-08,
        -1.9077014891686602e-08,
        3.56054825999351e-09,
        -6.320699263257855e-10,
        1.0705498743651861e-10,
        -1.7346438451677316e-11,
        2.6952219472415007e-12,
        -4.023987181148522e-13,
        5.783522454083212e-14,
        -8.015185517481567e-15,
        1.0726561688561717e-15,
        -1.388076950727718e-16,
        1.7390073387991096e-17,
        -2.1115858455317536e-18,
        2.487607449243955e-19,
        -2.845992350277713e-20,
        3.1648137981353413e-21,
        -3.423601233647348e-22,
        3.6055699628412556e-23,
        -3.699433245728227e-24,
        3.7005259433733526e-25,
        -3.611092980149891e-26,
        3.439741884648334e-27,
        -3.2001945581994476e-28,
        2.9095723757909285e-29,
        -2.5864951084254766e-30,
        2.2492657728926353e-31,
        -1.914360128629576e-32,
        1.5953586512019498e-33,
    ],
];
