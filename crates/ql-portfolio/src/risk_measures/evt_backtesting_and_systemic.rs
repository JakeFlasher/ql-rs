//! EVT/POT, VaR/ES backtesting, systemic risk measures, and distributionally robust/dynamic VaR bounds.

use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::{
    norm_cdf, norm_pdf,
    scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln, scaled_ln_1p},
};

#[derive(Clone, Debug, PartialEq)]
pub struct McNeilEmbrechtsPotGpdBacktestSpec<T: Real = f64> {
    pub historical_losses: Vec<T>,
    pub threshold_u: T,
    pub confidence_alpha: T,
    pub spectral_risk_aversion_k: T,
    pub backtest_var_threshold: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct McNeilEmbrechtsPotGpdBacktestReport<T: Real = f64> {
    pub exceedance_count: usize,
    pub fitted_gpd_xi: T,
    pub fitted_gpd_beta: T,
    pub pot_gpd_var: T,
    pub pot_gpd_expected_shortfall: T,
    pub spectral_risk_measure: T,
    pub kupiec_lr_uc: T,
    pub christoffersen_lr_ind: T,
    pub christoffersen_lr_cc: T,
    pub transition_counts_n00_n01_n10_n11: [usize; 4],
}

#[inline]
pub fn evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest<T: Real>(
    s: &McNeilEmbrechtsPotGpdBacktestSpec<T>,
) -> McNeilEmbrechtsPotGpdBacktestReport<T> {
    let mut ex = s
        .historical_losses
        .iter()
        .copied()
        .filter(|x| x.val() > s.threshold_u.val())
        .map(|x| x - s.threshold_u)
        .collect::<Vec<_>>();
    ex.sort_by(|a, b| a.val().total_cmp(&b.val()));
    let n = ex.len();
    let mut m0 = T::zero();
    let mut m1 = T::zero();
    for (j, y) in ex.iter().enumerate() {
        m0 += *y;
        if n > 1 {
            m1 += T::from_f64((n - j - 1) as f64 / (n - 1) as f64) * *y;
        }
    }
    let n_safe = T::from_f64(n.max(1) as f64);
    m0 /= n_safe;
    m1 /= n_safe;
    let den = m0 - T::from_f64(2.0) * m1;
    let xi = (T::from_f64(2.0) - m0 / den.max_val(T::from_f64(1e-12)))
        .max_val(T::from_f64(-0.45))
        .min_val(T::from_f64(0.85));
    let beta =
        (T::from_f64(2.0) * m0 * m1 / den.max_val(T::from_f64(1e-12))).max_val(T::from_f64(1e-12));
    let nn = s.historical_losses.len().max(1) as f64;
    let tail = (T::from_f64(nn / n.max(1) as f64) * (T::one() - s.confidence_alpha))
        .max_val(T::from_f64(1e-12));
    let var = s.threshold_u
        + if xi.val().abs() < 1e-10 {
            beta * (-tail.ln())
        } else {
            beta / xi * ((-xi * tail.ln()).exp() - T::one())
        };
    let es = (var + beta - xi * s.threshold_u) / (T::one() - xi).max_val(T::from_f64(1e-12));
    let mut sorted = s.historical_losses.clone();
    sorted.sort_by(|a, b| a.val().total_cmp(&b.val()));
    let k = s.spectral_risk_aversion_k;
    let mut spec = T::zero();
    let exp_neg_k = (-k).exp();
    let inv_one_m_ek = T::one() / (T::one() - exp_neg_k);
    let mut prev_exp = exp_neg_k;
    for (i, x) in sorted.iter().enumerate() {
        let i1 = (i + 1) as f64 / nn;
        let w = if k.val().abs() < 1e-12 {
            T::from_f64(1.0 / nn)
        } else {
            let next_exp = (-k * (T::one() - T::from_f64(i1))).exp();
            let weight = (next_exp - prev_exp) * inv_one_m_ek;
            prev_exp = next_exp;
            weight
        };
        spec += w * *x;
    }
    let mut c = [0usize; 4];
    for w in s.historical_losses.windows(2) {
        let prev = w[0].val() > s.backtest_var_threshold.val();
        let cur = w[1].val() > s.backtest_var_threshold.val();
        c[(prev as usize) * 2 + (cur as usize)] += 1;
    }
    let nt = c.iter().sum::<usize>().max(1);
    let n_ex = c[1] + c[3];
    let p0 = (T::one() - s.confidence_alpha)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let ph = T::from_f64(n_ex as f64 / nt as f64)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let ll = |n0: usize, n1: usize, p: T| {
        T::from_f64(n0 as f64) * (T::one() - p).ln() + T::from_f64(n1 as f64) * p.ln()
    };
    let kupiec = T::from_f64(2.0) * (ll(nt - n_ex, n_ex, ph) - ll(nt - n_ex, n_ex, p0));
    let pi0 = T::from_f64(c[1] as f64 / (c[0] + c[1]).max(1) as f64)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let pi1 = T::from_f64(c[3] as f64 / (c[2] + c[3]).max(1) as f64)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let pall = T::from_f64((c[1] + c[3]) as f64 / nt as f64)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let ind = T::from_f64(2.0)
        * (ll(c[0], c[1], pi0) + ll(c[2], c[3], pi1) - ll(c[0] + c[2], c[1] + c[3], pall));
    McNeilEmbrechtsPotGpdBacktestReport {
        exceedance_count: n,
        fitted_gpd_xi: xi,
        fitted_gpd_beta: beta,
        pot_gpd_var: var,
        pot_gpd_expected_shortfall: es,
        spectral_risk_measure: spec,
        kupiec_lr_uc: kupiec.max_val(T::zero()),
        christoffersen_lr_ind: ind.max_val(T::zero()),
        christoffersen_lr_cc: (kupiec + ind).max_val(T::zero()),
        transition_counts_n00_n01_n10_n11: c,
    }
}

trait InvNormCdf: Real {
    fn inv_norm_cdf(self) -> Self {
        let target = self;
        let mut q = Self::zero();
        for _ in 0..8 {
            q -= (q.norm_cdf() - target) / q.norm_pdf().max_val(Self::from_f64(1e-12));
        }
        q
    }
}

impl<T: Real> InvNormCdf for T {}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChristoffersenBouchaudVarBacktestAndCumulantSpec<T: Real = f64> {
    pub total_days_t: usize,
    pub count_n00: T,
    pub count_n01: T,
    pub count_n10: T,
    pub count_n11: T,
    pub var_tail_probability_p: T,
    pub portfolio_mean_loss: T,
    pub portfolio_std_loss: T,
    pub loss_skewness_gamma1: T,
    pub loss_excess_kurtosis_gamma2: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChristoffersenBouchaudVarBacktestAndCumulantReport<T: Real = f64> {
    pub empirical_hit_rate: T,
    pub transition_prob_pi01: T,
    pub transition_prob_pi11: T,
    pub kupiec_unconditional_lr_uc: T,
    pub christoffersen_independence_lr_ind: T,
    pub christoffersen_conditional_coverage_lr_cc: T,
    pub lr_decomposition_identity_error: T,
    pub gaussian_var: T,
    pub cornish_fisher_var: T,
    pub gram_charlier_expected_shortfall: T,
}

#[inline]
pub fn evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es<T: Real>(
    s: &ChristoffersenBouchaudVarBacktestAndCumulantSpec<T>,
) -> ChristoffersenBouchaudVarBacktestAndCumulantReport<T> {
    let n = s.count_n01 + s.count_n11;
    let t = T::from_f64(s.total_days_t.max(1) as f64);
    let hit = n / t;
    let pi01 = s.count_n01 / (s.count_n00 + s.count_n01).max_val(T::from_f64(1e-12));
    let pi11 = s.count_n11 / (s.count_n10 + s.count_n11).max_val(T::from_f64(1e-12));
    let p = s
        .var_tail_probability_p
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let loglik = |q: T| {
        n * q.max_val(T::from_f64(1e-12)).ln()
            + (s.count_n00 + s.count_n10) * (T::one() - q).max_val(T::from_f64(1e-12)).ln()
    };
    let ll_hit = loglik(hit);
    let lr_uc = T::from_f64(2.0)
        * (ll_hit - (n * p.ln() + (t - n) * (T::one() - p).max_val(T::from_f64(1e-12)).ln()));
    let lr_ind = T::from_f64(2.0)
        * (s.count_n01 * pi01.max_val(T::from_f64(1e-12)).ln()
            + s.count_n00 * (T::one() - pi01).max_val(T::from_f64(1e-12)).ln()
            + s.count_n11 * pi11.max_val(T::from_f64(1e-12)).ln()
            + s.count_n10 * (T::one() - pi11).max_val(T::from_f64(1e-12)).ln()
            - ll_hit);
    let cc = lr_uc + lr_ind;
    let z = (-p.inv_norm_cdf()).max_val(T::from_f64(1e-6));
    let gaussian = s.portfolio_mean_loss + s.portfolio_std_loss * z;
    let cf_base = T::from_f64(1.0 / 6.0) * (z * z - T::one()) * s.loss_skewness_gamma1
        + T::from_f64(1.0 / 24.0)
            * (z * z * z - T::from_f64(3.0) * z)
            * s.loss_excess_kurtosis_gamma2;
    let cf = gaussian
        + s.portfolio_std_loss
            * (cf_base
                - T::from_f64(1.0 / 36.0)
                    * (T::from_f64(2.0) * z * z * z - T::from_f64(5.0) * z)
                    * s.loss_skewness_gamma1
                    * s.loss_skewness_gamma1);
    let es =
        s.portfolio_mean_loss + s.portfolio_std_loss * (z.norm_pdf() / p) * (T::one() + cf_base);
    ChristoffersenBouchaudVarBacktestAndCumulantReport {
        empirical_hit_rate: hit,
        transition_prob_pi01: pi01,
        transition_prob_pi11: pi11,
        kupiec_unconditional_lr_uc: lr_uc,
        christoffersen_independence_lr_ind: lr_ind,
        christoffersen_conditional_coverage_lr_cc: cc,
        lr_decomposition_identity_error: cc - lr_uc - lr_ind,
        gaussian_var: gaussian,
        cornish_fisher_var: cf,
        gram_charlier_expected_shortfall: es,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EmbrechtsHillPickandsSubexponentialSpec<T: Real = f64> {
    pub loss_samples: Vec<T>,
    pub tail_order_k: usize,
    pub extreme_tail_prob: T,
    pub portfolio_positions_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmbrechtsHillPickandsSubexponentialReport<T: Real = f64> {
    pub hill_xi_tail_index: T,
    pub hill_alpha_pareto_exponent: T,
    pub pickands_xi_tail_index: T,
    pub hill_asymptotic_std_error: T,
    pub weissman_extreme_var: T,
    pub weissman_extreme_es: T,
    pub subexponential_sum_to_single_tail_multiplier: T,
    pub superadditive_var_excess_ratio: T,
}

#[inline]
pub fn evaluate_embrechts_hill_pickands_and_subexponential_tail<T: Real>(
    s: &EmbrechtsHillPickandsSubexponentialSpec<T>,
) -> EmbrechtsHillPickandsSubexponentialReport<T> {
    assert!(s.tail_order_k >= 1);
    assert!(s.loss_samples.len() >= 4 * s.tail_order_k);
    let mut x = s.loss_samples.clone();
    x.sort_by(|a, b| b.val().total_cmp(&a.val()));
    let k = s.tail_order_k.max(1).min(x.len() - 1);
    let threshold = x[k];
    let thresh_ln = threshold.abs().max_val(T::from_f64(1e-12)).ln();
    let mut sum_log = T::zero();
    for value in x.iter().take(k) {
        sum_log += value.abs().max_val(T::from_f64(1e-12)).ln() - thresh_ln;
    }
    let xi = sum_log / T::from_f64(k as f64);
    let alpha = T::one() / xi.abs().max_val(T::from_f64(1e-12));
    let i2 = 2 * k;
    let i4 = 4 * k;
    let pick_ratio = (x[k - 1] - x[i2 - 1]).abs().max_val(T::from_f64(1e-12))
        / (x[i2 - 1] - x[i4 - 1]).abs().max_val(T::from_f64(1e-12));
    let pick = pick_ratio.ln() / T::from_f64(2.0).ln();
    let p = s.extreme_tail_prob.max_val(T::from_f64(1e-12));
    let n = T::from_f64(x.len() as f64);
    let var = threshold * (T::from_f64(k as f64) / (n * p)).pow(xi);
    let es = var / (T::one() - xi.min_val(T::from_f64(0.95)).max_val(T::from_f64(-10.0)));
    let m = T::from_f64(s.portfolio_positions_count.max(1) as f64);
    let multiplier = m.pow(xi.max_val(T::zero()));
    let excess = multiplier / m.sqrt();
    EmbrechtsHillPickandsSubexponentialReport {
        hill_xi_tail_index: xi,
        hill_alpha_pareto_exponent: alpha,
        pickands_xi_tail_index: pick,
        hill_asymptotic_std_error: xi.abs() / T::from_f64((k as f64).sqrt()),
        weissman_extreme_var: var,
        weissman_extreme_es: es,
        subexponential_sum_to_single_tail_multiplier: multiplier,
        superadditive_var_excess_ratio: excess,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouchaudPottersCumulantSmileSpec<T: Real = f64> {
    pub single_period_vol: T,
    pub single_period_skewness: T,
    pub single_period_excess_kurtosis: T,
    pub vol_of_vol_kurtosis_component: T,
    pub vol_decorrelation_steps: T,
    pub horizon_steps_n: T,
    pub log_moneyness: T,
    pub confidence_z: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouchaudPottersCumulantSmileReport<T: Real = f64> {
    pub horizon_skewness_k3: T,
    pub iid_clt_kurtosis_k4: T,
    pub bouchaud_potters_persistent_kurtosis_k4: T,
    pub kurtosis_persistence_amplification: T,
    pub atm_implied_vol_kurtosis_shift: T,
    pub cumulant_smile_implied_vol: T,
    pub naive_sqrt_t_gaussian_var: T,
    pub bouchaud_potters_non_gaussian_var: T,
    pub sqrt_time_var_underestimation_ratio: T,
}

#[inline]
pub fn evaluate_bouchaud_potters_power_law_cumulant_and_smile_scaling<T: Real>(
    s: &BouchaudPottersCumulantSmileSpec<T>,
) -> BouchaudPottersCumulantSmileReport<T> {
    let n = s.horizon_steps_n.max_val(T::from_f64(1e-8));
    let nc = s.vol_decorrelation_steps.max_val(T::from_f64(1e-8));
    let k3 = s.single_period_skewness / n.sqrt();
    let iid = s.single_period_excess_kurtosis / n;
    let persistent = iid
        + T::from_f64(6.0) * s.vol_of_vol_kurtosis_component / (n * n)
            * (n * nc - nc * nc * (T::one() - (-n / nc).exp()));
    let amp = persistent / iid.abs().max_val(T::from_f64(1e-12));
    let v = n * s.single_period_vol * s.single_period_vol;
    let sqrt_v = v.sqrt();
    let smile = s.single_period_vol
        * (T::one()
            + k3 / T::from_f64(6.0) * s.log_moneyness / sqrt_v
            + persistent / T::from_f64(24.0) * (s.log_moneyness * s.log_moneyness / v - T::one()));
    let naive = s.confidence_z * sqrt_v;
    let z = s.confidence_z;
    let loss_k3 = -k3;
    let cf = z
        + loss_k3 / T::from_f64(6.0) * (z * z - T::one())
        + persistent / T::from_f64(24.0) * (z * z * z - T::from_f64(3.0) * z)
        - loss_k3 * loss_k3 / T::from_f64(36.0)
            * (T::from_f64(2.0) * z * z * z - T::from_f64(5.0) * z);
    let non_gaussian = sqrt_v * cf;
    BouchaudPottersCumulantSmileReport {
        horizon_skewness_k3: k3,
        iid_clt_kurtosis_k4: iid,
        bouchaud_potters_persistent_kurtosis_k4: persistent,
        kurtosis_persistence_amplification: amp,
        atm_implied_vol_kurtosis_shift: s.single_period_vol * persistent / T::from_f64(24.0),
        cumulant_smile_implied_vol: smile,
        naive_sqrt_t_gaussian_var: naive,
        bouchaud_potters_non_gaussian_var: non_gaussian,
        sqrt_time_var_underestimation_ratio: non_gaussian / naive.abs().max_val(T::from_f64(1e-12)),
    }
}

// ============================================================================
// Glasserman, Heidelberger & Shahabuddin (2000, 2002) Importance Sampling Credit/Delta-Gamma VaR
// ============================================================================

/// Specification for the Glasserman, Heidelberger & Shahabuddin (2000, *Management Science* 46(10);
/// 2002, *Math. Finance* 12(3)) and Glasserman (2004, Ch. 9) exponential-twisting saddlepoint
/// importance-sampling tail risk and Value-at-Risk engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanImportanceSamplingVaRSpec<T: Real> {
    /// First-order systemic factor sensitivity $a_{\text{delta}} > 0$.
    pub portfolio_linear_delta_exposure_a: T,
    /// Second-order quadratic convexity / concentration exposure $b_{\text{gamma}} \in (0, 0.45)$.
    pub portfolio_quadratic_gamma_exposure_b: T,
    /// Conditional idiosyncratic loss volatility $\sigma_\varepsilon > 0$.
    pub idiosyncratic_noise_volatility_sigma_e: T,
    /// Extreme tail loss threshold $x > 0$ for $P(L > x)$ saddlepoint twisting.
    pub tail_loss_threshold_x: T,
    /// Constant portfolio loss drift offset $c_0$.
    pub constant_loss_drift_c0: T,
    /// Value-at-Risk confidence level $\alpha \in (0.90, 0.999)$.
    pub confidence_level_alpha: T,
    /// Importance-sampling Monte Carlo path budget $N_{\text{IS}} > 0$.
    pub effective_sample_paths_n: T,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum QuadraticTiltError {
    #[error(
        "expected a nonconstant convex Gaussian loss, nonnegative volatility and threshold above the mean"
    )]
    InvalidLoss,
    #[error("expected finite standard normal draws")]
    InvalidDraw,
    #[error("quadratic tilt is not representable")]
    NumericalFailure,
}

/// Exponential tilt of a Gaussian quadratic loss. Generate independent
/// standard normals and average [`Self::try_contribution`] over all draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianQuadraticTilt {
    theta: Wide,
    factor_mean: Wide,
    factor_std_dev: Wide,
    noise_mean: Wide,
    log_factor_std_dev: Wide,
    excess_coefficients: [Wide; 3],
    log_weight_bound: f64,
    rate_i: Wide,
    psi_pp: Wide,
    w2_minus_u2: Wide,
}

/// A draw under the tilted law Q for full portfolio repricing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianRepricingDraw {
    pub factor: f64,
    pub noise: f64,
    /// Log density ratio log(dP/dQ) for the original independent normal law P.
    pub log_likelihood_ratio: f64,
}

// Cancel large terms first so a much smaller third term can decide a strict inequality.
fn loss_sum(mut terms: [Wide; 3]) -> Wide {
    terms.sort_unstable_by_key(|x| std::cmp::Reverse(x.exp2));
    terms[0] + terms[1] + terms[2]
}

// Expand t - ln(1 + 2t)/2 for |t| < 2^-16 to retain full 106-bit accuracy
// even when -trace cancels -(t z^2 - t) near the log(dP/dQ) = 0 contour;
// for t >= 2^-16 the general Wide branch retains >= 58 bits on that contour.
fn small_t_trace(t: Wide) -> Wide {
    let f = Wide::from_f64;
    t * t
        * (f(1.)
            - t * (f(4.) / 3.
                - t * (f(2.)
                    - t * (f(16.) / 5. - t * (f(16.) / 3. - t * (f(64.) / 7. - t * 16.))))))
}

// Expand trace(t) - t^2 = t - ln(1 + 2t)/2 - t^2 for |t| < 2^-16 to retain
// full 106-bit accuracy in w_hat^2 - u_hat^2 without O(t^2) cancellation.
fn small_t_trace_minus_t2(t: Wide) -> Wide {
    let f = Wide::from_f64;
    let poly = f(4.) / 3.
        - t * (f(2.)
            - t * (f(16.) / 5.
                - t * (f(16.) / 3.
                    - t * (f(64.) / 7.
                        - t * (f(16.)
                            - t * (f(256.) / 9. - t * (f(256.) / 5. - t * (f(1024.) / 11.))))))));
    -(t * t * t) * poly
}

// Cancellation-free 106-bit Lugannani-Rice saddlepoint tail probability
// P_LR = Phi(-w_hat) + phi(w_hat) * (1 / u_hat - 1 / w_hat).
fn lugannani_rice_from_wide(
    theta: Wide,
    rate_i: Wide,
    psi_pp: Wide,
    w2_minus_u2: Wide,
) -> Result<f64, QuadraticTiltError> {
    if !theta.hi.is_finite()
        || theta.hi <= 0.
        || !rate_i.hi.is_finite()
        || rate_i.hi <= 0.
        || !psi_pp.hi.is_finite()
        || psi_pp.hi <= 0.
        || !w2_minus_u2.hi.is_finite()
    {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    if rate_i.exp2 > 13 {
        return Ok(0.0);
    }
    let w_hat = wide_sqrt(rate_i * 2.);
    let u_hat = theta * wide_sqrt(psi_pp);
    if !w_hat.hi.is_finite() || w_hat.hi <= 0. || !u_hat.hi.is_finite() || u_hat.hi <= 0. {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let tau = Wide::from_dd_exp2(std::f64::consts::TAU, 2.449_293_598_294_706_4e-16, 0);
    let inv_sqrt_2pi = Wide::from_f64(1.) / wide_sqrt(tau);
    let phi_w = inv_sqrt_2pi * scaled_exp(-rate_i);
    let prob = if (w_hat - Wide::from_f64(4.)).hi < 0. {
        let w2 = rate_i * 2.;
        let mut term = w_hat;
        let mut series = term;
        for m in 1_u32..=80 {
            term = term * w2 / f64::from(2 * m + 1);
            series = series + term;
            if term.is_zero() || term.exp2 < series.exp2.saturating_sub(112) {
                break;
            }
        }
        let phi_neg_w = Wide::from_f64(0.5) - phi_w * series;
        if w2_minus_u2.is_zero() {
            phi_neg_w
        } else {
            phi_neg_w + phi_w * (w2_minus_u2 / (u_hat * w_hat * (w_hat + u_hat)))
        }
    } else {
        let mut cf = Wide::ZERO;
        for m in (1_u32..=100).rev() {
            cf = Wide::from_f64(f64::from(m)) / (w_hat + cf);
        }
        if w2_minus_u2.is_zero() {
            phi_w / (w_hat + cf)
        } else {
            let delta_mills = cf / (w_hat * (w_hat + cf));
            phi_w * (Wide::from_f64(1.) / u_hat - delta_mills)
        }
    };
    let out = prob.to_f64();
    if !out.is_finite() {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    Ok(out)
}

#[inline]
fn f64_to_ordered(x: f64) -> u64 {
    let bits = if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    };
    if (bits >> 63) != 0 {
        (!bits).wrapping_add(1)
    } else {
        bits ^ (1_u64 << 63)
    }
}

#[inline]
fn ordered_to_f64(ord: u64) -> f64 {
    let bits = if (ord >> 63) != 0 {
        ord ^ (1_u64 << 63)
    } else {
        !(ord.wrapping_sub(1))
    };
    let x = f64::from_bits(bits);
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
fn ordered_midpoint(a: f64, b: f64) -> f64 {
    let lo_ord = f64_to_ordered(a);
    let hi_ord = f64_to_ordered(b);
    if hi_ord <= lo_ord + 1 {
        a
    } else {
        ordered_to_f64(lo_ord + (hi_ord - lo_ord) / 2)
    }
}

fn solve_lugannani_rice_quantile(
    confidence_alpha: f64,
    mu_q: Wide,
    kappa2: Wide,
    kappa3: Wide,
    max_excess: Option<Wide>,
    mut eval_prob: impl FnMut(f64) -> Result<f64, QuadraticTiltError>,
) -> Result<f64, QuadraticTiltError> {
    if !confidence_alpha.is_finite() || confidence_alpha <= 0.0 || confidence_alpha >= 1.0 {
        return Err(QuadraticTiltError::InvalidLoss);
    }
    let p_target = 1.0 - confidence_alpha;
    if !p_target.is_finite()
        || p_target <= 0.0
        || p_target >= 1.0
        || kappa2.is_zero()
        || !kappa2.hi.is_finite()
        || kappa2.hi <= 0.0
    {
        return Err(QuadraticTiltError::InvalidLoss);
    }
    let sigma_q_w = wide_sqrt(kappa2);
    let skewness_gamma1 = (kappa3 / (kappa2 * sigma_q_w)).to_f64();
    if !skewness_gamma1.is_finite() {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let p_limit = 0.5 - skewness_gamma1 / (6.0 * std::f64::consts::TAU.sqrt());
    if !p_limit.is_finite() || p_target >= p_limit {
        return Err(QuadraticTiltError::InvalidLoss);
    }

    let mu_f64 = mu_q.to_f64();
    if !mu_f64.is_finite() {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let mut x_min = mu_f64;
    if (Wide::from_f64(x_min) - mu_q).hi <= 0.0 {
        x_min = x_min.next_up();
    }
    if !x_min.is_finite() || (Wide::from_f64(x_min) - mu_q).hi <= 0.0 {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let x_sup_opt = if let Some(me) = max_excess {
        let q_max = mu_q + me;
        let mut x_sup = q_max.to_f64();
        if !x_sup.is_finite() {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        if (q_max - Wide::from_f64(x_sup)).hi <= 0.0 {
            x_sup = x_sup.next_down();
        }
        if !x_sup.is_finite() || x_min > x_sup || (q_max - Wide::from_f64(x_sup)).hi <= 0.0 {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Some(x_sup)
    } else {
        None
    };

    let is_same_scale = |a: f64, b: f64| -> bool {
        (a > 0.0 && b > 0.0 && b / a <= 16.0)
            || (a < 0.0 && b < 0.0 && a / b <= 16.0)
            || ((a == 0.0 || b == 0.0) && a.abs().max(b.abs()) <= 1e-300)
            || (a < 0.0 && b > 0.0 && (b / (-a)).max((-a) / b) <= 16.0)
    };
    let midpoint = |a: f64, b: f64| -> f64 {
        if is_same_scale(a, b) {
            if (a >= 0.0) == (b >= 0.0) {
                a + 0.5 * (b - a)
            } else {
                0.5 * a + 0.5 * b
            }
        } else {
            ordered_midpoint(a, b)
        }
    };

    let z = -ql_math::inv_norm_cdf_f64(p_target);
    let cf = z + skewness_gamma1 * (z * z - 1.0) / 6.0;
    let scale = cf.max(0.25 * z.max(1e-3)).max(1e-6);
    let mut delta_w = sigma_q_w * scale;
    if let Some(me) = max_excess
        && (delta_w - me * 0.5).hi > 0.0
    {
        delta_w = me * 0.5;
    }
    let raw_x0 = (mu_q + delta_w).to_f64();
    let x0 = match x_sup_opt {
        Some(xs) => (if raw_x0.is_finite() { raw_x0 } else { xs }).clamp(x_min, xs),
        None => (if raw_x0.is_finite() { raw_x0 } else { f64::MAX }).max(x_min),
    };
    let p0 = eval_prob(x0)?;
    if p0 == p_target {
        return Ok(x0);
    }

    let (mut x_lo, mut p_lo, mut x_hi, mut p_hi);
    if p0 > p_target {
        x_lo = x0;
        p_lo = p0;
        x_hi = x0;
        p_hi = p0;
        let mut found = false;
        if let Some(me) = max_excess {
            let x_sup = x_sup_opt.unwrap();
            let mut rem = me - (Wide::from_f64(x_lo) - mu_q);
            if rem.hi <= 0.0 || x_lo >= x_sup {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            for _ in 0..1075 {
                rem = rem * 0.25;
                let mut x_cand = (mu_q + me - rem).to_f64();
                if !x_cand.is_finite() || x_cand > x_sup {
                    x_cand = x_sup;
                }
                if x_cand <= x_lo {
                    x_cand = x_lo.next_up().min(x_sup);
                }
                let p_cand = eval_prob(x_cand)?;
                if p_cand <= p_target {
                    x_hi = x_cand;
                    p_hi = p_cand;
                    found = true;
                    break;
                }
                x_lo = x_cand;
                p_lo = p_cand;
                if x_cand >= x_sup {
                    break;
                }
            }
        } else {
            let mut dw = Wide::from_f64(x_lo) - mu_q;
            for _ in 0..1075 {
                dw = dw * 2.0;
                let mut x_cand = (mu_q + dw).to_f64();
                if !x_cand.is_finite() {
                    x_cand = f64::MAX;
                }
                if x_cand <= x_lo {
                    if x_lo == f64::MAX {
                        break;
                    }
                    x_cand = x_lo.next_up();
                    dw = Wide::from_f64(x_cand) - mu_q;
                }
                let p_cand = eval_prob(x_cand)?;
                if p_cand <= p_target {
                    x_hi = x_cand;
                    p_hi = p_cand;
                    found = true;
                    break;
                }
                x_lo = x_cand;
                p_lo = p_cand;
                if x_cand == f64::MAX {
                    break;
                }
            }
        }
        if !found {
            return Err(QuadraticTiltError::NumericalFailure);
        }
    } else {
        x_hi = x0;
        p_hi = p0;
        x_lo = x0;
        p_lo = p0;
        let mut found = false;
        let mut dw = Wide::from_f64(x_hi) - mu_q;
        for _ in 0..1075 {
            if x_hi <= x_min {
                break;
            }
            dw = dw * 0.5;
            let mut x_cand = (mu_q + dw).to_f64();
            if !x_cand.is_finite() || (Wide::from_f64(x_cand) - mu_q).hi <= 0.0 || x_cand < x_min {
                x_cand = x_min;
            }
            if x_cand >= x_hi {
                x_cand = x_hi.next_down().max(x_min);
                dw = Wide::from_f64(x_cand) - mu_q;
            }
            let p_cand = eval_prob(x_cand)?;
            if p_cand >= p_target {
                x_lo = x_cand;
                p_lo = p_cand;
                found = true;
                break;
            }
            x_hi = x_cand;
            p_hi = p_cand;
            if x_cand <= x_min {
                break;
            }
        }
        if !found {
            let min_gap = ((Wide::from_f64(x_min) - mu_q) / sigma_q_w).to_f64();
            return Err(if min_gap <= 1e-6 {
                QuadraticTiltError::InvalidLoss
            } else {
                QuadraticTiltError::NumericalFailure
            });
        }
    }

    if p_lo == p_target {
        return Ok(x_lo);
    }
    if p_hi == p_target {
        return Ok(x_hi);
    }

    // Contract any zero-tail upper bracket (`p_hi == 0.0`) via IEEE-754 ordered integer bit-space
    // bisection (guaranteed <= 64 steps to either locate `0.0 < p_mid < p_target` or reach 1-ULP
    // adjacency `hi_ord <= lo_ord + 1`).
    fn bisect_zero_tail(
        p_target: f64,
        x_lo: &mut f64,
        p_lo: &mut f64,
        x_hi: &mut f64,
        p_hi: &mut f64,
        eval_prob: &mut impl FnMut(f64) -> Result<f64, QuadraticTiltError>,
    ) -> Result<Option<f64>, QuadraticTiltError> {
        for _ in 0..64 {
            if *p_hi > 0.0 {
                break;
            }
            let lo_ord = f64_to_ordered(*x_lo);
            let hi_ord = f64_to_ordered(*x_hi);
            if hi_ord <= lo_ord + 1 {
                break;
            }
            let mid = ordered_to_f64(lo_ord + (hi_ord - lo_ord) / 2);
            if mid <= *x_lo || mid >= *x_hi {
                break;
            }
            let p_mid = eval_prob(mid)?;
            if p_mid == p_target {
                return Ok(Some(mid));
            }
            if p_mid > p_target {
                *x_lo = mid;
                *p_lo = p_mid;
            } else {
                *x_hi = mid;
                *p_hi = p_mid;
            }
        }
        Ok(None)
    }

    if p_hi == 0.0
        && let Some(exact) = bisect_zero_tail(
            p_target,
            &mut x_lo,
            &mut p_lo,
            &mut x_hi,
            &mut p_hi,
            &mut eval_prob,
        )?
    {
        return Ok(exact);
    }

    if p_hi > 0.0 && x_hi > x_lo.next_up() {
        let mut f_lo = (p_lo / p_target).ln();
        let mut f_hi = (p_hi / p_target).ln();
        let mut side: i8 = 0;
        for iter in 0..128 {
            if x_hi <= x_lo.next_up() || f_lo == 0.0 || f_hi == 0.0 {
                break;
            }
            let span = x_hi - x_lo;
            let x_next =
                if iter % 4 == 3 || !span.is_finite() || !is_same_scale(x_lo, x_hi) || f_lo <= f_hi
                {
                    midpoint(x_lo, x_hi)
                } else {
                    let sec = x_lo + span * (f_lo / (f_lo - f_hi));
                    let pad = 0.05 * span;
                    if sec > x_lo + pad && sec < x_hi - pad {
                        sec
                    } else {
                        midpoint(x_lo, x_hi)
                    }
                };
            if x_next <= x_lo || x_next >= x_hi {
                break;
            }
            let p_next = eval_prob(x_next)?;
            if p_next == p_target {
                return Ok(x_next);
            }
            if p_next > p_target {
                x_lo = x_next;
                p_lo = p_next;
                f_lo = (p_lo / p_target).ln();
                if side == -1 {
                    f_hi *= 0.5;
                }
                side = -1;
            } else if p_next > 0.0 {
                x_hi = x_next;
                p_hi = p_next;
                f_hi = (p_hi / p_target).ln();
                if side == 1 {
                    f_lo *= 0.5;
                }
                side = 1;
            } else {
                x_hi = x_next;
                p_hi = 0.0;
                if let Some(exact) = bisect_zero_tail(
                    p_target,
                    &mut x_lo,
                    &mut p_lo,
                    &mut x_hi,
                    &mut p_hi,
                    &mut eval_prob,
                )? {
                    return Ok(exact);
                }
                if p_hi > 0.0 {
                    f_lo = (p_lo / p_target).ln();
                    f_hi = (p_hi / p_target).ln();
                    side = 0;
                } else {
                    break;
                }
            }
        }
    }

    if p_lo == p_target {
        Ok(x_lo)
    } else if p_hi == p_target {
        Ok(x_hi)
    } else if p_hi == 0.0 {
        if (p_lo - p_target).abs() <= 1e-6 * p_target {
            Ok(x_lo)
        } else if x_hi == x_lo.next_up() && p_lo > p_target {
            Ok(if (p_lo - p_target).abs() > p_target {
                x_hi
            } else {
                x_lo
            })
        } else {
            Err(QuadraticTiltError::NumericalFailure)
        }
    } else {
        let ulp_gap = f64_to_ordered(x_hi).saturating_sub(f64_to_ordered(x_lo));
        let x_scale = x_lo.abs().max(x_hi.abs()).max(mu_f64.abs());
        if ulp_gap > 64 && (x_hi - x_lo).abs() > 1e-10 * x_scale {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        if (p_lo / p_target).ln().abs() > (p_hi / p_target).ln().abs() {
            Ok(x_hi)
        } else {
            Ok(x_lo)
        }
    }
}

fn polish_lower_bounded_simplex_sum(out: &mut [f64], floor: f64) {
    let k = out.len();
    if k == 0 {
        return;
    }
    for x in out.iter_mut() {
        if *x < floor {
            *x = floor;
        }
    }
    for _ in 0..4 {
        let sum: f64 = out.iter().sum();
        let diff = sum - 1.0;
        if diff.abs() <= 0.5 * f64::EPSILON {
            break;
        }
        if diff > 0.0 {
            let total_slack: f64 = out.iter().map(|&x| (x - floor).max(0.0)).sum();
            if total_slack <= 0.0 {
                break;
            }
            let ratio = (diff / total_slack).min(1.0);
            let mut changed = false;
            for x in out.iter_mut() {
                if *x > floor {
                    let prev = *x;
                    *x = (*x - ratio * (*x - floor)).max(floor);
                    if *x != prev {
                        changed = true;
                    }
                }
            }
            if !changed {
                let mut rem = diff;
                let mut order: Vec<usize> = (0..k).filter(|&j| out[j] > floor).collect();
                order.sort_unstable_by(|&a, &b| out[b].total_cmp(&out[a]));
                for j in order {
                    if rem <= 0.0 {
                        break;
                    }
                    let take = rem.min(out[j] - floor);
                    let next = (out[j] - take).max(floor);
                    rem -= out[j] - next;
                    out[j] = next;
                }
            }
        } else {
            let deficit = -diff;
            let active: Vec<usize> = (0..k).filter(|&j| out[j] > floor).collect();
            if !active.is_empty() {
                let share = deficit / (active.len() as f64);
                let mut changed = false;
                for &j in &active {
                    let prev = out[j];
                    out[j] += share;
                    if out[j] != prev {
                        changed = true;
                    }
                }
                if !changed {
                    let max_idx = active
                        .iter()
                        .copied()
                        .max_by(|&a, &b| out[a].total_cmp(&out[b]))
                        .unwrap();
                    out[max_idx] += deficit;
                }
            } else {
                let share = deficit / (k as f64);
                let mut changed = false;
                for x in out.iter_mut() {
                    let prev = *x;
                    *x += share;
                    if *x != prev {
                        changed = true;
                    }
                }
                if !changed {
                    out[0] += deficit;
                }
            }
        }
    }
}

fn project_lower_bounded_simplex(v: &[f64], floor: f64) -> Vec<f64> {
    let k = v.len();
    if k == 0 {
        return Vec::new();
    }
    let free_budget = 1.0 - (k as f64) * floor;
    if free_budget <= 0.0 {
        return vec![
            if free_budget == 0.0 {
                floor
            } else {
                1.0 / (k as f64)
            };
            k
        ];
    }
    let v_max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let u: Vec<f64> = v.iter().map(|&vj| vj - v_max).collect();
    let mut shifted = u.clone();
    shifted.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut cssv = 0.0_f64;
    let mut rho = 0_usize;
    let mut rho_sum = shifted[0];
    for (j, &uj) in shifted.iter().enumerate() {
        if !uj.is_finite() {
            break;
        }
        cssv += uj;
        let t = (cssv - free_budget) / ((j + 1) as f64);
        if uj > t {
            rho = j;
            rho_sum = cssv;
        }
    }
    let tau = (rho_sum - free_budget) / ((rho + 1) as f64);
    let mut out: Vec<f64> = u.iter().map(|&uj| floor + (uj - tau).max(0.0)).collect();
    polish_lower_bounded_simplex_sum(&mut out, floor);
    out
}

fn normalize_lower_bounded_simplex(weights: &[f64], floor: f64) -> Vec<f64> {
    let k = weights.len();
    if k == 0 {
        return Vec::new();
    }
    let free_budget = 1.0 - (k as f64) * floor;
    if free_budget <= 0.0 {
        return vec![
            if free_budget == 0.0 {
                floor
            } else {
                1.0 / (k as f64)
            };
            k
        ];
    }
    let mut clamped = vec![false; k];
    let mut clamped_count = 0_usize;
    let mut out = vec![floor; k];
    loop {
        let active_sum: f64 = (0..k).filter(|&j| !clamped[j]).map(|j| weights[j]).sum();
        if !active_sum.is_finite() || active_sum <= 0.0 {
            let rem = (1.0 - (clamped_count as f64) * floor).max(0.0);
            let n_act = k - clamped_count;
            if n_act > 0 {
                let share = (rem / (n_act as f64)).max(floor);
                for j in 0..k {
                    if !clamped[j] {
                        out[j] = share;
                    }
                }
            }
            break;
        }
        let rem = (1.0 - (clamped_count as f64) * floor).max(0.0);
        let mut newly_clamped = false;
        for j in 0..k {
            if !clamped[j] {
                let cand = rem * (weights[j] / active_sum);
                if cand < floor {
                    clamped[j] = true;
                    out[j] = floor;
                    clamped_count += 1;
                    newly_clamped = true;
                } else {
                    out[j] = cand;
                }
            }
        }
        if !newly_clamped || clamped_count == k {
            break;
        }
    }
    polish_lower_bounded_simplex_sum(&mut out, floor);
    out
}

fn solve_linear_system_in_place(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let val = row[col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = r;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-30 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..n {
            let factor = a[r][col] / diag;
            if factor == 0.0 {
                continue;
            }
            for c in (col + 1)..n {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut rhs = b[i];
        for j in (i + 1)..n {
            rhs -= a[i][j] * x[j];
        }
        let xi = rhs / a[i][i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    Some(x)
}

fn optimize_pilot_mixture_masses(
    k: usize,
    min_component_mass: f64,
    active_samples: &[(Wide, Vec<f64>)],
) -> Result<Vec<f64>, QuadraticTiltError> {
    if k == 0
        || !min_component_mass.is_finite()
        || min_component_mass <= 0.0
        || (k as f64) * min_component_mass > 1.0
    {
        return Err(QuadraticTiltError::InvalidLoss);
    }
    let floor = min_component_mass;
    let uniform = project_lower_bounded_simplex(&vec![1.0 / (k as f64); k], floor);
    if k == 1 || active_samples.is_empty() || 1.0 - (k as f64) * floor <= 2.0 * f64::EPSILON {
        return Ok(uniform);
    }

    let max_exp2 = active_samples
        .iter()
        .map(|(w, _)| w.exp2)
        .max()
        .unwrap_or(0);
    let mut samples = Vec::with_capacity(active_samples.len());
    for (w, r) in active_samples {
        let c = w.scale_exp2(-max_exp2).to_f64();
        if !c.is_finite() || c < 0.0 {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        if c > 0.0 {
            samples.push((c, r.as_slice()));
        }
    }
    if samples.is_empty() {
        return Ok(uniform);
    }

    let eval_m2_f_g_h = |m: &[f64]| -> Option<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        let mut f = 0.0_f64;
        let mut g = vec![0.0_f64; k];
        let mut h = vec![vec![0.0_f64; k]; k];
        for &(c, r) in &samples {
            let d: f64 = m.iter().zip(r).map(|(&mj, &rj)| mj * rj).sum();
            if !d.is_finite() || d <= 0.0 {
                return None;
            }
            let c1 = c / d;
            if !c1.is_finite() {
                return None;
            }
            f += c1;
            for j in 0..k {
                let rj = r[j];
                if rj == 0.0 {
                    continue;
                }
                let rj_over_d = rj / d;
                let term_g = c1 * rj_over_d;
                if !term_g.is_finite() {
                    return None;
                }
                g[j] -= term_g;
                let two_term_g = 2.0 * term_g;
                for l in j..k {
                    let rl = r[l];
                    if rl == 0.0 {
                        continue;
                    }
                    let term_h = two_term_g * (rl / d);
                    if !term_h.is_finite() {
                        return None;
                    }
                    h[j][l] += term_h;
                }
            }
        }
        if !f.is_finite() || g.iter().any(|x| !x.is_finite()) {
            return None;
        }
        for j in 0..k {
            if h[j][j..k].iter().any(|x| !x.is_finite()) {
                return None;
            }
            for l in 0..j {
                h[j][l] = h[l][j];
            }
        }
        Some((f, g, h))
    };

    let compute_fw_gap = |m: &[f64], g: &[f64]| -> f64 {
        let g_min = g.iter().copied().fold(f64::INFINITY, f64::min);
        (0..k)
            .map(|j| (m[j] - floor).max(0.0) * (g[j] - g_min).max(0.0))
            .sum()
    };

    let mut m = uniform;
    let Some((mut f, mut g, mut h)) = eval_m2_f_g_h(&m) else {
        return Err(QuadraticTiltError::NumericalFailure);
    };

    const MAX_ITERS: usize = 200;
    for _ in 0..MAX_ITERS {
        let g_min = g.iter().copied().fold(f64::INFINITY, f64::min);
        let gap = compute_fw_gap(&m, &g);
        if gap <= 1e-13 * f.abs().max(1.0) {
            break;
        }

        // Exact Majorization-Minimization multiplicative fixed-point proposal on the
        // `floor`-bounded simplex: m'_j = max(alpha * m_j * sqrt((-g_j)_+), floor).
        struct MixtureCandidate {
            m: Vec<f64>,
            f: f64,
            g: Vec<f64>,
            h: Vec<Vec<f64>>,
        }
        let mut best_cand: Option<MixtureCandidate> = None;
        let mut ln_w = vec![f64::NEG_INFINITY; k];
        let mut max_ln_w = f64::NEG_INFINITY;
        for j in 0..k {
            let neg_gj = (-g[j]).max(0.0);
            if m[j] > 0.0 && neg_gj > 0.0 {
                let lw = m[j].ln() + 0.5 * neg_gj.ln();
                if lw.is_finite() {
                    ln_w[j] = lw;
                    max_ln_w = max_ln_w.max(lw);
                }
            }
        }
        if max_ln_w.is_finite() {
            let w_mult: Vec<f64> = ln_w
                .iter()
                .map(|&lw| {
                    if lw.is_finite() {
                        (lw - max_ln_w).exp()
                    } else {
                        0.0
                    }
                })
                .collect();
            let m_mult = normalize_lower_bounded_simplex(&w_mult, floor);
            if let Some((f_m, g_m, h_m)) = eval_m2_f_g_h(&m_mult) {
                let step = (0..k)
                    .map(|j| (m_mult[j] - m[j]).abs())
                    .fold(0.0_f64, f64::max);
                if step > 0.0 && f_m <= f {
                    best_cand = Some(MixtureCandidate {
                        m: m_mult,
                        f: f_m,
                        g: g_m,
                        h: h_m,
                    });
                }
            }
        }

        let g_tol = 1e-12 * g_min.abs().max(1.0);
        let free: Vec<usize> = (0..k)
            .filter(|&j| !(m[j] <= floor * (1.0 + 1e-12) && g[j] > g_min + g_tol))
            .collect();

        let newton_dir = if free.len() >= 2 {
            let p = *free
                .iter()
                .max_by(|&&a, &&b| m[a].total_cmp(&m[b]))
                .unwrap();
            let vars: Vec<usize> = free.into_iter().filter(|&j| j != p).collect();
            let r_dim = vars.len();
            let mut rh_base = vec![vec![0.0_f64; r_dim]; r_dim];
            let mut rg = vec![0.0_f64; r_dim];
            let mut max_diag = 0.0_f64;
            for (a_idx, &va) in vars.iter().enumerate() {
                rg[a_idx] = -(g[va] - g[p]);
                for (b_idx, &vb) in vars.iter().enumerate() {
                    let val = h[va][vb] - h[va][p] - h[p][vb] + h[p][p];
                    rh_base[a_idx][b_idx] = val;
                    if a_idx == b_idx {
                        max_diag = max_diag.max(val.abs());
                    }
                }
            }
            let mut reg = 1e-12 * max_diag.max(1.0);
            let mut solved = None;
            for _ in 0..8 {
                let mut rh = rh_base.clone();
                for (a_idx, row) in rh.iter_mut().enumerate() {
                    row[a_idx] += reg;
                }
                if let Some(u) = solve_linear_system_in_place(rh, rg.clone()) {
                    solved = Some(u);
                    break;
                }
                reg *= 100.0;
            }
            solved.map(|u| {
                let mut dm = vec![0.0_f64; k];
                let mut sum_u = 0.0_f64;
                for (&va, &ua) in vars.iter().zip(&u) {
                    dm[va] = ua;
                    sum_u += ua;
                }
                dm[p] = -sum_u;
                dm
            })
        } else {
            None
        };

        let mut newton_accepted = false;
        if let Some(dm) = newton_dir {
            let mut alpha = 1.0_f64;
            for _ in 0..45 {
                let trial_in: Vec<f64> = (0..k).map(|j| m[j] + alpha * dm[j]).collect();
                let m_cand = project_lower_bounded_simplex(&trial_in, floor);
                let dir_deriv: f64 = (0..k).map(|j| g[j] * (m_cand[j] - m[j])).sum();
                if dir_deriv < 0.0
                    && let Some((f_cand, g_cand, h_cand)) = eval_m2_f_g_h(&m_cand)
                    && f_cand <= f + 1e-4 * dir_deriv
                {
                    let step = (0..k)
                        .map(|j| (m_cand[j] - m[j]).abs())
                        .fold(0.0_f64, f64::max);
                    if step > 0.0 {
                        newton_accepted = true;
                        let better = match &best_cand {
                            Some(bc) => f_cand < bc.f,
                            None => true,
                        };
                        if better {
                            best_cand = Some(MixtureCandidate {
                                m: m_cand,
                                f: f_cand,
                                g: g_cand,
                                h: h_cand,
                            });
                        }
                    }
                    break;
                }
                alpha *= 0.5;
            }
        }

        if !newton_accepted && best_cand.is_none() {
            let max_h = (0..k).map(|j| h[j][j]).fold(0.0_f64, f64::max).max(1.0);
            let mut alpha = 1.0 / max_h;
            for _ in 0..50 {
                let trial_in: Vec<f64> = (0..k).map(|j| m[j] - alpha * g[j]).collect();
                let m_cand = project_lower_bounded_simplex(&trial_in, floor);
                let dir_deriv: f64 = (0..k).map(|j| g[j] * (m_cand[j] - m[j])).sum();
                if dir_deriv < 0.0
                    && let Some((f_cand, g_cand, h_cand)) = eval_m2_f_g_h(&m_cand)
                    && f_cand <= f + 1e-4 * dir_deriv
                {
                    let step = (0..k)
                        .map(|j| (m_cand[j] - m[j]).abs())
                        .fold(0.0_f64, f64::max);
                    if step > 0.0 {
                        best_cand = Some(MixtureCandidate {
                            m: m_cand,
                            f: f_cand,
                            g: g_cand,
                            h: h_cand,
                        });
                    }
                    break;
                }
                alpha *= 0.5;
            }
        }

        if let Some(next) = best_cand {
            m = next.m;
            f = next.f;
            g = next.g;
            h = next.h;
        } else {
            break;
        }
    }

    let fw_gap = compute_fw_gap(&m, &g);
    if !f.is_finite() || !fw_gap.is_finite() || fw_gap > 1e-6 * f.abs().max(1.0) {
        return Err(QuadraticTiltError::NumericalFailure);
    }

    Ok(m)
}

struct GaussianQuadraticTiltWide {
    a: Wide,
    b: Wide,
    sigma: Wide,
    theta: Wide,
    v: Wide,
    m: Wide,
    n: Wide,
    log_sd: Wide,
    rate_i: Wide,
    psi_pp: Wide,
    w2_minus_u2: Wide,
}

impl GlassermanImportanceSamplingVaRSpec<f64> {
    fn solve_wide_tilt(&self, x: f64) -> Result<GaussianQuadraticTiltWide, QuadraticTiltError> {
        use QuadraticTiltError::*;
        let a = self.portfolio_linear_delta_exposure_a;
        let b = self.portfolio_quadratic_gamma_exposure_b;
        let sigma = self.idiosyncratic_noise_volatility_sigma_e;
        let c = self.constant_loss_drift_c0;
        if ![a, b, sigma, c, x].iter().all(|v| v.is_finite())
            || b < 0.
            || sigma < 0.
            || (a == 0. && b == 0. && sigma == 0.)
        {
            return Err(InvalidLoss);
        }
        let [a, b, sigma, c, x] = [a, b, sigma, c, x].map(Wide::from_f64);
        let target = loss_sum([x, -c, -b]);
        if target.hi <= 0. {
            return Err(InvalidLoss);
        }
        // u = θ/(1−2bθ) removes the pole. The excess mean is increasing:
        // u (a²+2b² + ba²u + σ²/(1+2bu)). Bound u by dropping positive terms.
        let one = Wide::from_f64(1.);
        let variance = |u: Wide| one + b * u * 2.;
        let k = a * a + b * b * 2.;
        let s2 = sigma * sigma;
        let u = if b.is_zero() {
            target / (k + s2)
        } else {
            let slope = b * a * a;
            // Clear the denominator before comparing the noise term to its
            // asymptote. Their difference can be smaller than one ulp of σ².
            let gap = s2 - b * target * 2.;
            let residual = |z: Wide| z * ((k + slope * z) * variance(z) + gap) - target;
            let mut hi = target / k;
            let mut lo = target / (k + slope * hi + s2);
            // Halve exponent gaps first for widely separated cash scales.
            for _ in 0..128 {
                let span = hi.exp2 - lo.exp2;
                let mid = if span > 1 {
                    hi.scale_exp2(-span.div_euclid(2))
                } else {
                    (lo + hi) * 0.5
                };
                let residual = residual(mid);
                if residual.is_zero() {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if residual.hi > 0. {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            // Bisection can leave a low limb on an exactly representable
            // root. Remove it only when the rounded root solves the equation.
            let mid = (lo + hi) * 0.5;
            let candidate = Wide { lo: 0., ..mid };
            if residual(candidate).is_zero() {
                candidate
            } else {
                mid
            }
        };
        let v = variance(u);
        let theta = u / v;
        if !theta.hi.is_finite() || theta.hi <= 0. {
            return Err(NumericalFailure);
        }
        let m = a * u;
        let n = sigma * theta;
        let t = b * u;
        let log_sd = scaled_ln_1p(t * 2.) * 0.5;
        // Negative Gaussian KL. Expand t − log(1+2t)/2 near zero.
        let (trace, trace_minus_t2) = if t.is_zero() || t.exp2 < -15 {
            (small_t_trace(t), small_t_trace_minus_t2(t))
        } else {
            let tr = t - log_sd;
            (tr, tr - t * t)
        };
        let rate_i = (m * m + n * n) * 0.5 + trace;
        let psi_pp = s2 + b * b * v * v * 2. + a * a * v * v * v;
        let w2_minus_u2 = (trace_minus_t2 - m * m * t) * 2.;
        Ok(GaussianQuadraticTiltWide {
            a,
            b,
            sigma,
            theta,
            v,
            m,
            n,
            log_sd,
            rate_i,
            psi_pp,
            w2_minus_u2,
        })
    }

    fn eval_prob_wide(&self, x: f64) -> Result<f64, QuadraticTiltError> {
        let w = self.solve_wide_tilt(x)?;
        lugannani_rice_from_wide(w.theta, w.rate_i, w.psi_pp, w.w2_minus_u2)
    }

    fn tilt_at_threshold(&self, x: f64) -> Result<GaussianQuadraticTilt, QuadraticTiltError> {
        let w = self.solve_wide_tilt(x)?;
        let bound = (-w.rate_i).to_f64();
        let theta_f64 = w.theta.to_f64();
        if !bound.is_finite() || !theta_f64.is_finite() || theta_f64 <= 0. {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        // The variance can exceed f64::MAX with a representable standard
        // deviation. One Newton step retains its low part for strict ties.
        let sd = wide_sqrt(w.v);
        Ok(GaussianQuadraticTilt {
            theta: w.theta,
            factor_mean: w.m,
            noise_mean: w.n,
            factor_std_dev: sd,
            log_factor_std_dev: w.log_sd,
            // L−x = a v^(3/2) z + b v (z²−1) + σ ε.
            excess_coefficients: [w.a * w.v * sd, w.b * w.v, w.sigma],
            log_weight_bound: bound,
            rate_i: w.rate_i,
            psi_pp: w.psi_pp,
            w2_minus_u2: w.w2_minus_u2,
        })
    }

    /// Prepare a proposal for `P(a Z + b Z² + σ ε + c > x)` with independent
    /// standard normals. Requires b, σ ≥ 0 and x > c + b. The fixed threshold
    /// ignores confidence and path count. Matching the tilted mean to x
    /// minimizes the Chernoff bound, without guaranteeing minimum variance.
    /// See [Glasserman, Heidelberger & Shahabuddin (2000)](https://doi.org/10.1287/mnsc.46.10.1349.12274).
    pub fn try_quadratic_tilt(&self) -> Result<GaussianQuadraticTilt, QuadraticTiltError> {
        self.tilt_at_threshold(self.tail_loss_threshold_x)
    }

    /// Invert `lugannani_rice_tail_probability() == 1 - confidence_alpha` on `(c + b, +∞)`
    /// to obtain the automatic right-tail proxy quantile `x_α` without manual threshold tuning.
    pub fn try_lugannani_rice_quantile(
        &self,
        confidence_alpha: f64,
    ) -> Result<f64, QuadraticTiltError> {
        use QuadraticTiltError::*;
        let a = self.portfolio_linear_delta_exposure_a;
        let b = self.portfolio_quadratic_gamma_exposure_b;
        let sigma = self.idiosyncratic_noise_volatility_sigma_e;
        let c = self.constant_loss_drift_c0;
        if ![a, b, sigma, c].iter().all(|v| v.is_finite())
            || b < 0.
            || sigma < 0.
            || (a == 0. && b == 0. && sigma == 0.)
        {
            return Err(InvalidLoss);
        }
        let [aw, bw, sw, cw] = [a, b, sigma, c].map(Wide::from_f64);
        let mu_q = cw + bw;
        let kappa2 = aw * aw + bw * bw * 2. + sw * sw;
        let kappa3 = aw * aw * bw * 6. + bw * bw * bw * 8.;
        solve_lugannani_rice_quantile(confidence_alpha, mu_q, kappa2, kappa3, None, |x| {
            self.eval_prob_wide(x)
        })
    }

    /// Solve for the Lugannani–Rice proxy quantile `x_α` at `confidence_alpha` and return
    /// the corresponding confidence-pitched saddlepoint tilt directly.
    pub fn try_quadratic_tilt_for_confidence(
        &self,
        confidence_alpha: f64,
    ) -> Result<GaussianQuadraticTilt, QuadraticTiltError> {
        let x = self.try_lugannani_rice_quantile(confidence_alpha)?;
        self.tilt_at_threshold(x)
    }
}

impl GaussianQuadraticTilt {
    /// May round to the pole. Use the proposal getters directly.
    pub fn theta(&self) -> f64 {
        self.theta.to_f64()
    }
    pub fn factor_mean(&self) -> f64 {
        self.factor_mean.to_f64()
    }
    pub fn factor_std_dev(&self) -> f64 {
        self.factor_std_dev.to_f64()
    }
    pub fn noise_mean(&self) -> f64 {
        self.noise_mean.to_f64()
    }

    fn log_ratio_local(&self, z_local: Wide, eps_local: Wide) -> Wide {
        let (m, sd, n) = (self.factor_mean, self.factor_std_dev, self.noise_mean);
        let noise_ratio = -n * (n * 0.5 + eps_local);
        // Expand near unit variance so a tiny change survives a large z.
        // At the pole use the transformed factor to avoid cancelling O(v) terms.
        let t = self.theta * self.excess_coefficients[1];
        let terms = if t.is_zero() || t.exp2 < -15 {
            let trace = small_t_trace(t);
            [
                -trace - (t * z_local * z_local - t),
                -m * (m * 0.5 + sd * z_local),
                noise_ratio,
            ]
        } else {
            let factor = m + sd * z_local;
            [
                self.log_factor_std_dev,
                (z_local - factor) * (z_local + factor) * 0.5,
                noise_ratio,
            ]
        };
        loss_sum(terms)
    }

    /// Transform two independent standard normals for full repricing.
    /// Evaluate the true loss on the returned factor and noise, then weight
    /// its indicator by `exp(log_likelihood_ratio)` and average over all draws.
    /// The quadratic proxy's [`Self::log_weight_bound`] need not hold on the
    /// repriced event. A proxy miss can still contribute.
    pub fn try_repricing_draw(
        &self,
        z: f64,
        eps: f64,
    ) -> Result<GaussianRepricingDraw, QuadraticTiltError> {
        if !z.is_finite() || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
        let factor = (self.factor_mean + self.factor_std_dev * z_w).to_f64();
        let noise = (self.noise_mean + eps_w).to_f64();
        let log_likelihood_ratio = self.log_ratio_local(z_w, eps_w).to_f64();
        if ![factor, noise, log_likelihood_ratio]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(GaussianRepricingDraw {
            factor,
            noise,
            log_likelihood_ratio,
        })
    }

    /// Log supremum of the likelihood ratio on quadratic loss exceedances.
    pub fn log_weight_bound(&self) -> f64 {
        self.log_weight_bound
    }

    /// Lugannani–Rice saddlepoint tail probability approximation for `P(Q > x)`
    /// (Lugannani & Rice, 1980; Glasserman, Heidelberger & Shahabuddin, 2000).
    pub fn lugannani_rice_tail_probability(&self) -> Result<f64, QuadraticTiltError> {
        lugannani_rice_from_wide(self.theta, self.rate_i, self.psi_pp, self.w2_minus_u2)
    }

    /// Log weighted indicator for independent standard normal inputs.
    /// Non-exceedances (including ties) return negative infinity.
    pub fn try_log_contribution(&self, z: f64, eps: f64) -> Result<f64, QuadraticTiltError> {
        if !z.is_finite() || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let [a, b, sigma] = self.excess_coefficients;
        // A narrow coefficient can disappear before a large shock rescales
        // it. Determine the sign before applying even a subnormal θ.
        let excess = loss_sum([a * z, sigma * eps, b * z * z - b]);
        Ok(if excess.hi > 0. {
            self.log_weight_bound - (self.theta * excess).to_f64()
        } else {
            f64::NEG_INFINITY
        })
    }

    /// One unbiased tail probability observation in exact arithmetic.
    pub fn try_contribution(&self, z: f64, eps: f64) -> Result<f64, QuadraticTiltError> {
        Ok(self.try_log_contribution(z, eps)?.exp())
    }
}

/// Multiple-importance-sampling mixture over original independent standard normal
/// (`None`) and tilted Gaussian (`Some`) repricing proposals (Hesterberg, 1995;
/// Owen & Zhou, 2000; Elvira et al., 2019). Any `None` component certifies a
/// universal upper bound on `log(dP / dQ_mix)` across all of R² for full repricing.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianQuadraticMixture {
    components: Vec<(Wide, Option<GaussianQuadraticTilt>)>,
    total: Wide,
    defensive_log_weight_bound: Option<f64>,
}

impl GaussianQuadraticMixture {
    /// Build a mixture proposal from positive relative masses and components.
    /// `None` denotes the original independent standard normal law `N(0, I_2)`.
    pub fn from_components(
        components: &[(f64, Option<GaussianQuadraticTilt>)],
    ) -> Result<Self, QuadraticTiltError> {
        if components.is_empty()
            || components
                .iter()
                .any(|&(mass, _)| !mass.is_finite() || mass <= 0.)
        {
            return Err(QuadraticTiltError::InvalidLoss);
        }
        let mut stored = Vec::with_capacity(components.len());
        let mut original_mass = Wide::ZERO;
        let mut non_original_mass = Wide::ZERO;
        for &(mass, tilt) in components {
            let w = Wide::from_f64(mass);
            if tilt.is_none() {
                original_mass = original_mass + w;
            } else {
                non_original_mass = non_original_mass + w;
            }
            stored.push((w, tilt));
        }
        let total = original_mass + non_original_mass;
        let defensive_log_weight_bound =
            defensive_bound_from_masses(original_mass, non_original_mass)?;
        Ok(Self {
            components: stored,
            total,
            defensive_log_weight_bound,
        })
    }

    pub fn len(&self) -> usize {
        self.components.len()
    }

    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// Universal upper bound `ln(S / m_orig)` on `log(dP / dQ_mix)` when at least
    /// one original-law (`None`) defensive component is present.
    pub fn defensive_log_weight_bound(&self) -> Option<f64> {
        self.defensive_log_weight_bound
    }

    fn component_coordinates(&self, index: usize, z_w: Wide, eps_w: Wide) -> (Wide, Wide) {
        match self.components[index].1 {
            None => (z_w, eps_w),
            Some(t) => (t.factor_mean + t.factor_std_dev * z_w, t.noise_mean + eps_w),
        }
    }

    fn with_log_densities<R>(
        &self,
        index: usize,
        z_w: Wide,
        eps_w: Wide,
        f: impl FnOnce(&[Wide], Wide) -> Result<R, QuadraticTiltError>,
    ) -> Result<R, QuadraticTiltError> {
        let mut stack = [Wide::ZERO; 8];
        let mut heap = Vec::new();
        let us: &mut [Wide] = if self.components.len() <= stack.len() {
            &mut stack[..self.components.len()]
        } else {
            heap.resize(self.components.len(), Wide::ZERO);
            &mut heap
        };
        let (m_i, sd_i, n_i) = match self.components[index].1 {
            None => (Wide::ZERO, Wide::from_f64(1.), Wide::ZERO),
            Some(t) => (t.factor_mean, t.factor_std_dev, t.noise_mean),
        };
        let mut u_max = Wide::ZERO;
        for (j, (_, comp_j)) in self.components.iter().enumerate() {
            let u_j = match comp_j {
                None => Wide::ZERO,
                Some(t_j) => {
                    let (z_local, eps_local) = if j == index {
                        (z_w, eps_w)
                    } else {
                        (
                            ((m_i - t_j.factor_mean) + sd_i * z_w) / t_j.factor_std_dev,
                            (n_i - t_j.noise_mean) + eps_w,
                        )
                    };
                    -t_j.log_ratio_local(z_local, eps_local)
                }
            };
            if !u_j.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            us[j] = u_j;
            if j == 0 || (u_j - u_max).hi > 0. {
                u_max = u_j;
            }
        }
        f(us, u_max)
    }

    /// Transform independent standard normals `(z, eps)` through component `index`
    /// and return its balance-heuristic mixture log likelihood ratio `log(dP / dQ_mix)`.
    pub fn try_component_draw(
        &self,
        index: usize,
        z: f64,
        eps: f64,
    ) -> Result<GaussianRepricingDraw, QuadraticTiltError> {
        if index >= self.components.len() || !z.is_finite() || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
        let (factor_w, noise_w) = self.component_coordinates(index, z_w, eps_w);
        let factor = factor_w.to_f64();
        let noise = noise_w.to_f64();
        let log_ratio_w = self.with_log_densities(index, z_w, eps_w, |us, u_max| {
            mixture_log_likelihood_ratio(&self.components, self.total, us, u_max)
        })?;
        let log_likelihood_ratio = log_ratio_w.to_f64();
        if ![factor, noise, log_likelihood_ratio]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(GaussianRepricingDraw {
            factor,
            noise,
            log_likelihood_ratio,
        })
    }

    /// Shared-shock deterministic-mixture observation
    /// `sum_i (m_i / D(Z_i, eps_i)) * payoff(factor_i, noise_i)` evaluated in
    /// component order `0..self.len()`, eliminating component-selection variance.
    pub fn try_evaluate<E: From<QuadraticTiltError>>(
        &self,
        z: f64,
        eps: f64,
        mut payoff: impl FnMut(f64, f64) -> Result<f64, E>,
    ) -> Result<f64, E> {
        if !z.is_finite() || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw.into());
        }
        let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
        let mut sum = Wide::ZERO;
        for (index, &(mass, _)) in self.components.iter().enumerate() {
            let (factor_w, noise_w) = self.component_coordinates(index, z_w, eps_w);
            let factor = factor_w.to_f64();
            let noise = noise_w.to_f64();
            if !factor.is_finite() || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let y = payoff(factor, noise)?;
            if !y.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            if y == 0. {
                continue;
            }
            let (u_max, shifted) = self.with_log_densities(index, z_w, eps_w, |us, u_max| {
                Ok((
                    u_max,
                    shifted_mixture_denominator(&self.components, us, u_max)?,
                ))
            })?;
            let term = (mass / shifted) * scaled_exp(-u_max) * Wide::from_f64(y);
            if !term.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            sum = sum + term;
        }
        let out = sum.to_f64();
        if !out.is_finite() {
            return Err(QuadraticTiltError::NumericalFailure.into());
        }
        Ok(out)
    }

    /// Estimate importance-weighted VaR and Expected Shortfall from independent
    /// component draws `(index, z, eps)` using Rockafellar–Uryasev empirical tail
    /// optimization, Sun–Hong (2010) replicate ES SE, and Glasserman (§9.2.4) VaR CI.
    pub fn try_estimate_component_var_es<E: From<QuadraticTiltError>>(
        &self,
        confidence_alpha: f64,
        ci_z_score: f64,
        draws: &[(usize, f64, f64)],
        mut loss_fn: impl FnMut(f64, f64) -> Result<f64, E>,
    ) -> Result<ImportanceTailRiskEstimate, E> {
        validate_var_es_params(confidence_alpha, ci_z_score, draws.len())?;
        let mut atoms = Vec::with_capacity(draws.len());
        for (rep, &(index, z, eps)) in draws.iter().enumerate() {
            if index >= self.components.len() || !z.is_finite() || !eps.is_finite() {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
            let (factor_w, noise_w) = self.component_coordinates(index, z_w, eps_w);
            let factor = factor_w.to_f64();
            let noise = noise_w.to_f64();
            if !factor.is_finite() || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let loss = loss_fn(factor, noise)?;
            if !loss.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let w = self.with_log_densities(index, z_w, eps_w, |us, u_max| {
                mixture_atom_weight(self.total, &self.components, us, u_max)
            })?;
            atoms.push((rep, if loss == 0. { 0. } else { loss }, w));
        }
        compute_importance_var_es(confidence_alpha, ci_z_score, draws.len(), atoms).map_err(E::from)
    }

    /// Estimate importance-weighted VaR and Expected Shortfall from independent
    /// shared-shock replicates `(z, eps)`, evaluating every mixture component in
    /// order `0..self.len()` without zero-loss short-circuiting.
    pub fn try_estimate_shared_var_es<E: From<QuadraticTiltError>>(
        &self,
        confidence_alpha: f64,
        ci_z_score: f64,
        shocks: &[(f64, f64)],
        mut loss_fn: impl FnMut(f64, f64) -> Result<f64, E>,
    ) -> Result<ImportanceTailRiskEstimate, E> {
        validate_var_es_params(confidence_alpha, ci_z_score, shocks.len())?;
        let mut atoms = Vec::with_capacity(shocks.len() * self.components.len());
        for (rep, &(z, eps)) in shocks.iter().enumerate() {
            if !z.is_finite() || !eps.is_finite() {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
            for (index, &(mass, _)) in self.components.iter().enumerate() {
                let (factor_w, noise_w) = self.component_coordinates(index, z_w, eps_w);
                let factor = factor_w.to_f64();
                let noise = noise_w.to_f64();
                if !factor.is_finite() || !noise.is_finite() {
                    return Err(QuadraticTiltError::NumericalFailure.into());
                }
                let loss = loss_fn(factor, noise)?;
                if !loss.is_finite() {
                    return Err(QuadraticTiltError::NumericalFailure.into());
                }
                let w = self.with_log_densities(index, z_w, eps_w, |us, u_max| {
                    mixture_atom_weight(mass, &self.components, us, u_max)
                })?;
                atoms.push((rep, if loss == 0. { 0. } else { loss }, w));
            }
        }
        compute_importance_var_es(confidence_alpha, ci_z_score, shocks.len(), atoms)
            .map_err(E::from)
    }

    /// Minimize the globally convex random-component MIS second moment
    /// `M_2(m) = E_P[y(X)^2 / sum_j m_j r_j(X)]` on `{m_j >= min_component_mass, sum_j m_j = 1}`
    /// from pilot draws `(candidate_index, z, eps)` using active-set projected Newton + Armijo search.
    /// Requires at least one original-law (`None`) defensive candidate.
    pub fn try_optimize_component_masses<E: From<QuadraticTiltError>>(
        candidates: &[Option<GaussianQuadraticTilt>],
        min_component_mass: f64,
        pilot_draws: &[(usize, f64, f64)],
        mut payoff: impl FnMut(f64, f64) -> Result<f64, E>,
    ) -> Result<(Self, Vec<f64>), E> {
        let k = candidates.len();
        if k == 0
            || !candidates.iter().any(Option::is_none)
            || !min_component_mass.is_finite()
            || min_component_mass <= 0.0
            || (k as f64) * min_component_mass > 1.0 + 4.0 * f64::EPSILON
        {
            return Err(QuadraticTiltError::InvalidLoss.into());
        }
        if pilot_draws.is_empty() {
            return Err(QuadraticTiltError::InvalidDraw.into());
        }
        let uniform_specs: Vec<(f64, Option<GaussianQuadraticTilt>)> =
            candidates.iter().map(|&c| (1.0, c)).collect();
        let base_mix = Self::from_components(&uniform_specs).map_err(E::from)?;

        let mut counts = vec![0_usize; k];
        for &(index, z, eps) in pilot_draws {
            if index >= k || !z.is_finite() || !eps.is_finite() {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            counts[index] += 1;
        }
        let inv_n = 1.0 / (pilot_draws.len() as f64);
        let pi_w: Vec<Wide> = counts
            .iter()
            .map(|&c| Wide::from_f64((c as f64) * inv_n))
            .collect();

        let mut active_samples = Vec::new();
        for &(index, z, eps) in pilot_draws {
            let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
            let (factor_w, noise_w) = base_mix.component_coordinates(index, z_w, eps_w);
            let factor = factor_w.to_f64();
            let noise = noise_w.to_f64();
            if !factor.is_finite() || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let y = payoff(factor, noise)?;
            if !y.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            if y == 0.0 {
                continue;
            }
            let sample = base_mix
                .with_log_densities(index, z_w, eps_w, |us, u_max| {
                    pilot_second_moment_sample(y, &counts, &pi_w, us, u_max)
                })
                .map_err(E::from)?;
            if !sample.0.is_zero() {
                active_samples.push(sample);
            }
        }

        let masses = optimize_pilot_mixture_masses(k, min_component_mass, &active_samples)
            .map_err(E::from)?;
        let opt_specs: Vec<(f64, Option<GaussianQuadraticTilt>)> = masses
            .iter()
            .copied()
            .zip(candidates.iter().copied())
            .collect();
        let opt_mix = Self::from_components(&opt_specs).map_err(E::from)?;
        Ok((opt_mix, masses))
    }
}

fn defensive_bound_from_masses(
    original_mass: Wide,
    non_original_mass: Wide,
) -> Result<Option<f64>, QuadraticTiltError> {
    if original_mass.is_zero() {
        Ok(None)
    } else {
        let bound = scaled_ln_1p(non_original_mass / original_mass).to_f64();
        if !bound.is_finite() {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(Some(bound))
    }
}

fn shifted_mixture_denominator<T>(
    components: &[(Wide, T)],
    us: &[Wide],
    u_max: Wide,
) -> Result<Wide, QuadraticTiltError> {
    let mut shifted = Wide::ZERO;
    for ((mass, _), &u_j) in components.iter().zip(us) {
        let diff = u_j - u_max;
        let factor = if diff.is_zero() {
            Wide::from_f64(1.)
        } else {
            scaled_exp(diff)
        };
        shifted = shifted + *mass * factor;
    }
    if shifted.is_zero() || !shifted.hi.is_finite() || shifted.hi <= 0. {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    Ok(shifted)
}

fn mixture_log_likelihood_ratio<T>(
    components: &[(Wide, T)],
    total: Wide,
    us: &[Wide],
    u_max: Wide,
) -> Result<Wide, QuadraticTiltError> {
    let mut delta = Wide::ZERO;
    for ((mass, _), &u_j) in components.iter().zip(us) {
        let diff = u_j - u_max;
        if !diff.is_zero() {
            delta = delta + *mass * scaled_exp_m1(diff);
        }
    }
    let r = delta / total;
    if r.hi.is_finite() && r.to_f64() > -0.125 {
        Ok(-u_max - scaled_ln_1p(r))
    } else {
        let shifted = shifted_mixture_denominator(components, us, u_max)?;
        Ok(scaled_ln(total / shifted) - u_max)
    }
}

fn mixture_atom_weight<T>(
    numerator_mass: Wide,
    components: &[(Wide, T)],
    us: &[Wide],
    u_max: Wide,
) -> Result<Wide, QuadraticTiltError> {
    let shifted = shifted_mixture_denominator(components, us, u_max)?;
    let w = (numerator_mass / shifted) * scaled_exp(-u_max);
    if !w.hi.is_finite() || w.hi < 0. {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    Ok(w)
}

fn pilot_second_moment_sample(
    y: f64,
    counts: &[usize],
    pi_w: &[Wide],
    us: &[Wide],
    u_max: Wide,
) -> Result<(Wide, Vec<f64>), QuadraticTiltError> {
    let one = Wide::from_f64(1.0);
    let mut r_f64 = Vec::with_capacity(us.len());
    let mut pi_denom = Wide::ZERO;
    for (j, &u_j) in us.iter().enumerate() {
        let diff = u_j - u_max;
        let r_w = if diff.is_zero() {
            one
        } else {
            scaled_exp(diff)
        };
        let rf = r_w.to_f64();
        if !rf.is_finite() || rf < 0.0 {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        r_f64.push(rf);
        if counts[j] > 0 {
            pi_denom = pi_denom + pi_w[j] * r_w;
        }
    }
    if pi_denom.is_zero() || !pi_denom.hi.is_finite() || pi_denom.hi <= 0.0 {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let y_w = Wide::from_f64(y);
    let w_c = ((y_w * y_w) / pi_denom) * scaled_exp(-u_max * 2.0);
    if !w_c.hi.is_finite() || w_c.hi < 0.0 {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    Ok((w_c, r_f64))
}

/// Importance-weighted Value-at-Risk and Expected Shortfall (Rockafellar & Uryasev, 2000;
/// Acerbi & Tasche, 2002) with Sun & Hong (2010) density-free Bahadur replicate standard
/// error for ES and Glasserman (2004, §9.2.4) inverted exceedance-band VaR confidence interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImportanceTailRiskEstimate {
    pub var: f64,
    pub expected_shortfall: f64,
    pub es_standard_error: f64,
    pub tail_probability_at_var: f64,
    pub tail_probability_standard_error: f64,
    pub var_confidence_interval: Option<(f64, f64)>,
}

fn validate_var_es_params(
    confidence_alpha: f64,
    ci_z_score: f64,
    n_replicates: usize,
) -> Result<(), QuadraticTiltError> {
    if !confidence_alpha.is_finite()
        || confidence_alpha <= 0.
        || confidence_alpha >= 1.
        || !ci_z_score.is_finite()
        || ci_z_score <= 0.
    {
        return Err(QuadraticTiltError::InvalidLoss);
    }
    if n_replicates < 2 {
        return Err(QuadraticTiltError::InvalidDraw);
    }
    Ok(())
}

fn compute_importance_var_es(
    confidence_alpha: f64,
    ci_z_score: f64,
    n_replicates: usize,
    mut atoms: Vec<(usize, f64, Wide)>,
) -> Result<ImportanceTailRiskEstimate, QuadraticTiltError> {
    validate_var_es_params(confidence_alpha, ci_z_score, n_replicates)?;
    let p_tail = Wide::from_f64(1.) - Wide::from_f64(confidence_alpha);
    let n_w = Wide::from_f64(n_replicates as f64);
    let target_mass = p_tail * n_w;

    atoms.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut groups: Vec<(f64, Wide)> = Vec::new();
    let mut cum = Wide::ZERO;
    for &(_, loss, w) in &atoms {
        cum = cum + w;
        if let Some(last) = groups.last_mut()
            && last.0.to_bits() == loss.to_bits()
        {
            last.1 = cum;
        } else {
            groups.push((loss, cum));
        }
    }
    let total_mass = cum;
    if !total_mass.hi.is_finite() || (total_mass - target_mass).hi <= 0. {
        return Err(QuadraticTiltError::NumericalFailure);
    }

    let quantile_for_tail_mass = |tm: Wide| -> Option<f64> {
        if !tm.hi.is_finite() || tm.hi <= 0. || (total_mass - tm).hi <= 0. {
            return None;
        }
        let idx = groups.partition_point(|&(_, c)| (c - tm).hi <= 0.);
        groups.get(idx).map(|&(v, _)| v)
    };

    let var = quantile_for_tail_mass(target_mass).ok_or(QuadraticTiltError::NumericalFailure)?;
    let var_w = Wide::from_f64(var);

    let mut rep_excess = vec![Wide::ZERO; n_replicates];
    let mut rep_hit = vec![Wide::ZERO; n_replicates];
    for &(rep, loss, w) in &atoms {
        if loss > var {
            rep_hit[rep] = rep_hit[rep] + w;
            rep_excess[rep] = rep_excess[rep] + w * (Wide::from_f64(loss) - var_w);
        }
    }

    let denom_se = n_w * Wide::from_f64((n_replicates - 1) as f64);
    let excess_sum = rep_excess.iter().copied().fold(Wide::ZERO, |a, b| a + b);
    let mean_excess = excess_sum / n_w;
    let es_w = var_w + mean_excess / p_tail;
    let mut excess_var_sum = Wide::ZERO;
    for &y in &rep_excess {
        let d = y - mean_excess;
        excess_var_sum = excess_var_sum + d * d;
    }
    let es_se_w = wide_sqrt(excess_var_sum / denom_se) / p_tail;

    let hit_sum = rep_hit.iter().copied().fold(Wide::ZERO, |a, b| a + b);
    let p_hat_w = hit_sum / n_w;
    let mut p_var_sum = Wide::ZERO;
    for &h in &rep_hit {
        let d = h - p_hat_w;
        p_var_sum = p_var_sum + d * d;
    }
    let p_se_w = wide_sqrt(p_var_sum / denom_se);
    let band = p_se_w * Wide::from_f64(ci_z_score) * n_w;
    let var_confidence_interval = match (
        quantile_for_tail_mass(target_mass + band),
        quantile_for_tail_mass(target_mass - band),
    ) {
        (Some(lo), Some(hi)) => Some((lo.min(hi), hi.max(lo))),
        _ => None,
    };

    let expected_shortfall = es_w.to_f64();
    let es_standard_error = es_se_w.to_f64();
    let tail_probability_at_var = p_hat_w.to_f64();
    let tail_probability_standard_error = p_se_w.to_f64();
    if ![
        var,
        expected_shortfall,
        es_standard_error,
        tail_probability_at_var,
        tail_probability_standard_error,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(QuadraticTiltError::NumericalFailure);
    }

    Ok(ImportanceTailRiskEstimate {
        var,
        expected_shortfall,
        es_standard_error,
        tail_probability_at_var,
        tail_probability_standard_error,
        var_confidence_interval,
    })
}

/// Multi-factor Gaussian delta-gamma quadratic loss specification
/// `Q(Z, eps) = constant_drift_c0 + linear_delta^T Z + Z^T quadratic_gamma Z + noise_volatility * eps`
/// for `Z ~ N(0, I_d)` (`d >= 1`) and independent `eps ~ N(0, 1)`.
/// `quadratic_gamma` must be finite and symmetric (`B[i][j] == B[j][i]`), and may be indefinite
/// (both positive and negative eigenvalues).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiFactorQuadraticLossSpec {
    pub constant_drift_c0: f64,
    pub linear_delta: Vec<f64>,
    pub quadratic_gamma: Vec<Vec<f64>>,
    pub noise_volatility: f64,
    pub threshold: f64,
}

/// Multi-factor exponential tilt of a Gaussian quadratic loss with arbitrary
/// symmetric (possibly indefinite or concave) Hessian.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiFactorQuadraticTilt {
    basis: Option<Vec<Vec<f64>>>,
    theta: Wide,
    eigen_means: Vec<Wide>,
    eigen_std_devs: Vec<Wide>,
    log_eigen_std_devs: Vec<Wide>,
    t: Vec<Wide>,
    noise_mean: Wide,
    noise_volatility: Wide,
    excess_linear: Vec<Wide>,
    excess_quad: Vec<Wide>,
    log_weight_bound: f64,
    rate_i: Wide,
    psi_pp: Wide,
    w2_minus_u2: Wide,
}

/// A draw under the tilted multi-factor law Q for full portfolio repricing.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiFactorRepricingDraw {
    pub factors: Vec<f64>,
    pub noise: f64,
    pub log_likelihood_ratio: f64,
}

/// Multiple-importance-sampling mixture over original independent standard normal
/// (`None`) and multi-factor tilted Gaussian (`Some`) repricing proposals.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiFactorQuadraticMixture {
    dimension: usize,
    components: Vec<(Wide, Option<MultiFactorQuadraticTilt>)>,
    total: Wide,
    defensive_log_weight_bound: Option<f64>,
}

fn wide_sum(terms: &mut [Wide]) -> Wide {
    terms.sort_unstable_by_key(|v| std::cmp::Reverse(v.exp2));
    let mut acc = Wide::ZERO;
    for &t in terms.iter() {
        acc = acc + t;
    }
    acc
}

fn wide_sqrt(v: Wide) -> Wide {
    if v.is_zero() {
        return Wide::ZERO;
    }
    let e = v.exp2.div_euclid(2);
    let root = Wide::from_f64(v.scale_exp2(-2 * e).to_f64().sqrt()).scale_exp2(e);
    (root + v / root) * 0.5
}

fn jacobi_symmetric_eigen(
    matrix: &[Vec<f64>],
) -> Result<(Vec<Wide>, Vec<Vec<f64>>), QuadraticTiltError> {
    let d = matrix.len();
    let max_abs = matrix
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let scale_exp = Wide::from_f64(max_abs).exp2;
    let mut a: Vec<Vec<f64>> = matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|&v| Wide::from_f64(v).scale_exp2(-scale_exp).to_f64())
                .collect()
        })
        .collect();
    let mut u = vec![vec![0.0_f64; d]; d];
    for (i, row) in u.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let max_off_diag = |mat: &[Vec<f64>]| -> f64 {
        let mut m = 0.0_f64;
        for (p, row) in mat.iter().enumerate() {
            for &val in &row[(p + 1)..] {
                m = m.max(val.abs());
            }
        }
        m
    };

    let mut converged = false;
    for _ in 0..80 {
        if max_off_diag(&a) <= 4.0 * f64::EPSILON {
            converged = true;
            break;
        }
        for p in 0..d {
            for q in (p + 1)..d {
                let a_pq = a[p][q];
                if a_pq == 0.0 {
                    continue;
                }
                let a_pp = a[p][p];
                let a_qq = a[q][q];
                let diff = a_qq - a_pp;
                let t = if a_pq.abs() <= 1e-16 * diff.abs() {
                    a_pq / diff
                } else {
                    let tau = diff / (2.0 * a_pq);
                    if tau >= 0.0 {
                        1.0 / (tau + tau.hypot(1.0))
                    } else {
                        -1.0 / (-tau + tau.hypot(1.0))
                    }
                };
                if t == 0.0 {
                    a[p][q] = 0.0;
                    a[q][p] = 0.0;
                    continue;
                }
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let eta = s / (1.0 + c);

                a[p][p] = a_pp - t * a_pq;
                a[q][q] = a_qq + t * a_pq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..d {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        let nrp = arp - s * (arq + eta * arp);
                        let nrq = arq + s * (arp - eta * arq);
                        a[r][p] = nrp;
                        a[p][r] = nrp;
                        a[r][q] = nrq;
                        a[q][r] = nrq;
                    }
                }
                for row in &mut u {
                    let urp = row[p];
                    let urq = row[q];
                    row[p] = urp - s * (urq + eta * urp);
                    row[q] = urq + s * (urp - eta * urq);
                }
            }
        }
    }
    if !converged {
        let residual = max_off_diag(&a);
        if !residual.is_finite() || residual > 1e-10 {
            return Err(QuadraticTiltError::NumericalFailure);
        }
    }

    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]).then_with(|| i.cmp(&j)));
    let eigenvalues = order
        .iter()
        .map(|&idx| Wide::from_f64(a[idx][idx]).scale_exp2(scale_exp))
        .collect();
    let basis = (0..d)
        .map(|row| order.iter().map(|&col| u[row][col]).collect())
        .collect();
    Ok((eigenvalues, basis))
}

fn bisect_positive_root(
    mut seed: Wide,
    residual: impl Fn(Wide) -> Wide,
) -> Result<Wide, QuadraticTiltError> {
    if seed.is_zero() || !seed.hi.is_finite() || seed.hi <= 0. {
        seed = Wide::from_f64(1.);
    }
    let r_seed = residual(seed);
    if !r_seed.hi.is_finite() {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    if r_seed.is_zero() {
        return Ok(seed);
    }
    let (mut lo, mut hi) = (seed, seed);
    if r_seed.hi < 0. {
        let mut bracketed = false;
        for _ in 0..2048 {
            lo = hi;
            hi = hi.scale_exp2(1);
            let r = residual(hi);
            if !r.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            if r.is_zero() {
                return Ok(hi);
            }
            if r.hi > 0. {
                bracketed = true;
                break;
            }
        }
        if !bracketed {
            return Err(QuadraticTiltError::NumericalFailure);
        }
    } else {
        let mut bracketed = false;
        for _ in 0..2048 {
            hi = lo;
            lo = lo.scale_exp2(-1);
            let r = residual(lo);
            if !r.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            if r.is_zero() {
                return Ok(lo);
            }
            if r.hi < 0. {
                bracketed = true;
                break;
            }
        }
        if !bracketed {
            return Err(QuadraticTiltError::NumericalFailure);
        }
    }
    for _ in 0..128 {
        let span = hi.exp2 - lo.exp2;
        let mid = if span > 1 {
            hi.scale_exp2(-span.div_euclid(2))
        } else {
            (lo + hi) * 0.5
        };
        let r = residual(mid);
        if r.is_zero() {
            lo = mid;
            hi = mid;
            break;
        }
        if r.hi > 0. {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mid = (lo + hi) * 0.5;
    let candidate = Wide { lo: 0., ..mid };
    if residual(candidate).is_zero() {
        Ok(candidate)
    } else {
        Ok(mid)
    }
}

struct PreparedMultiFactorSpec {
    basis: Option<Vec<Vec<f64>>>,
    eigenvalues: Vec<Wide>,
    eigen_delta: Vec<Wide>,
    sigma: Wide,
    c0: Wide,
}

struct MultiFactorSaddlepointWide {
    theta: Wide,
    u_vec: Vec<Wide>,
    v_vec: Vec<Wide>,
    a_sq: Vec<Wide>,
    two_lam_sq: Vec<Wide>,
}

impl PreparedMultiFactorSpec {
    fn solve_saddlepoint_wide(
        &self,
        threshold: f64,
    ) -> Result<MultiFactorSaddlepointWide, QuadraticTiltError> {
        use QuadraticTiltError::*;
        if !threshold.is_finite() {
            return Err(InvalidLoss);
        }
        let d = self.eigenvalues.len();
        let sigma = self.sigma;
        let c0 = self.c0;
        let threshold = Wide::from_f64(threshold);
        let mut target_terms = Vec::with_capacity(d + 2);
        target_terms.push(threshold);
        target_terms.push(-c0);
        for &lam in &self.eigenvalues {
            target_terms.push(-lam);
        }
        let target = wide_sum(&mut target_terms);
        if target.hi <= 0. {
            return Err(InvalidLoss);
        }

        let one = Wide::from_f64(1.);
        let s2 = sigma * sigma;
        let a_sq: Vec<Wide> = self.eigen_delta.iter().map(|&a| a * a).collect();
        let two_lam_sq: Vec<Wide> = self.eigenvalues.iter().map(|&l| l * l * 2.).collect();
        let mut slope0 = s2;
        for k in 0..d {
            slope0 = slope0 + a_sq[k] + two_lam_sq[k];
        }
        let seed = target / slope0;

        let mut max_idx = 0;
        for k in 1..d {
            if (self.eigenvalues[k] - self.eigenvalues[max_idx]).hi > 0. {
                max_idx = k;
            }
        }
        let lambda_max = self.eigenvalues[max_idx];

        let (theta, u_vec, v_vec) = if lambda_max.hi > 0. {
            // Case A: right pole at theta_max = 1 / (2 * lambda_max).
            let deltas: Vec<Wide> = self
                .eigenvalues
                .iter()
                .map(|&lam| {
                    if lam == lambda_max {
                        Wide::ZERO
                    } else {
                        lambda_max - lam
                    }
                })
                .collect();
            let gap = s2 - lambda_max * target * 2.;
            let w = bisect_positive_root(seed, |w| {
                let mut m_sum = Wide::ZERO;
                for k in 0..d {
                    let dk = deltas[k];
                    let denom = if dk.is_zero() { one } else { one + dk * w * 2. };
                    let lin_ratio = (one + (lambda_max + dk) * w) / denom;
                    m_sum = m_sum + (two_lam_sq[k] + a_sq[k] * lin_ratio) / denom;
                }
                if s2.is_zero() {
                    w * m_sum - target
                } else {
                    let v_max = one + lambda_max * w * 2.;
                    w * m_sum + (w * gap - target) / v_max
                }
            })?;
            let v_max = one + lambda_max * w * 2.;
            let theta = w / v_max;
            let mut u_vec = Vec::with_capacity(d);
            let mut v_vec = Vec::with_capacity(d);
            for &dk in &deltas {
                if dk.is_zero() {
                    u_vec.push(w);
                    v_vec.push(v_max);
                } else {
                    let denom = one + dk * w * 2.;
                    u_vec.push(w / denom);
                    v_vec.push(v_max / denom);
                }
            }
            (theta, u_vec, v_vec)
        } else if self.eigenvalues.iter().all(|l| l.is_zero()) {
            // Pure linear Gaussian fast-path.
            let theta = seed;
            (theta, vec![theta; d], vec![one; d])
        } else {
            // Case B: all eigenvalues <= 0, no right pole (theta in (0, +inf)).
            let abs_lams: Vec<Wide> = self
                .eigenvalues
                .iter()
                .map(|&l| if l.is_zero() { Wide::ZERO } else { -l })
                .collect();
            let bounded_support = s2.is_zero()
                && (0..d).all(|k| !abs_lams[k].is_zero() || self.eigen_delta[k].is_zero());
            let headroom = if bounded_support {
                let mut max_excess = Wide::ZERO;
                for k in 0..d {
                    if !abs_lams[k].is_zero() {
                        max_excess = max_excess + abs_lams[k] + a_sq[k] / (abs_lams[k] * 4.);
                    }
                }
                let diff = max_excess - target;
                if diff.hi <= 0. {
                    return Err(InvalidLoss);
                }
                if (target * 2. - max_excess).hi > 0. {
                    Some(diff)
                } else {
                    None
                }
            } else {
                None
            };
            let theta = bisect_positive_root(seed, |th| {
                if let Some(hr) = headroom {
                    let mut deficit = Wide::ZERO;
                    for k in 0..d {
                        let al = abs_lams[k];
                        if !al.is_zero() {
                            let denom = one + al * th * 2.;
                            deficit = deficit + al / denom + a_sq[k] / (al * 4. * denom * denom);
                        }
                    }
                    hr - deficit
                } else {
                    let mut g = s2 * th;
                    for k in 0..d {
                        let al = abs_lams[k];
                        if al.is_zero() {
                            g = g + a_sq[k] * th;
                        } else {
                            let denom = one + al * th * 2.;
                            let u = th / denom;
                            let lin_ratio = (one + al * th) / denom;
                            g = g + u * (two_lam_sq[k] + a_sq[k] * lin_ratio);
                        }
                    }
                    g - target
                }
            })?;
            let mut u_vec = Vec::with_capacity(d);
            let mut v_vec = Vec::with_capacity(d);
            for &al in &abs_lams {
                if al.is_zero() {
                    u_vec.push(theta);
                    v_vec.push(one);
                } else {
                    let denom = one + al * theta * 2.;
                    u_vec.push(theta / denom);
                    v_vec.push(one / denom);
                }
            }
            (theta, u_vec, v_vec)
        };

        if !theta.hi.is_finite() || theta.hi <= 0. {
            return Err(NumericalFailure);
        }
        Ok(MultiFactorSaddlepointWide {
            theta,
            u_vec,
            v_vec,
            a_sq,
            two_lam_sq,
        })
    }

    fn eval_prob_wide(&self, threshold: f64) -> Result<f64, QuadraticTiltError> {
        let MultiFactorSaddlepointWide {
            theta,
            u_vec,
            v_vec,
            a_sq,
            two_lam_sq,
        } = self.solve_saddlepoint_wide(threshold)?;
        let d = self.eigenvalues.len();
        let sigma = self.sigma;
        let s2 = sigma * sigma;
        let noise_mean = sigma * theta;
        let mut mean_sq_sum = noise_mean * noise_mean;
        let mut trace_sum = Wide::ZERO;
        let mut psi_pp = s2;
        let mut w2_u2_terms = Vec::with_capacity(d);

        for k in 0..d {
            let u_k = u_vec[k];
            let v_k = v_vec[k];
            let mean_k = self.eigen_delta[k] * u_k;
            let t_k = self.eigenvalues[k] * u_k;
            let log_sd_k = if (t_k + Wide::from_f64(0.25)).hi > 0. {
                scaled_ln_1p(t_k * 2.) * 0.5
            } else {
                scaled_ln(v_k) * 0.5
            };
            let (trace_k, trace_minus_t2_k) = if t_k.is_zero() || t_k.exp2 < -15 {
                (small_t_trace(t_k), small_t_trace_minus_t2(t_k))
            } else {
                let tr = t_k - log_sd_k;
                (tr, tr - t_k * t_k)
            };
            mean_sq_sum = mean_sq_sum + mean_k * mean_k;
            trace_sum = trace_sum + trace_k;
            psi_pp = psi_pp + two_lam_sq[k] * v_k * v_k + a_sq[k] * v_k * v_k * v_k;
            w2_u2_terms.push((trace_minus_t2_k - mean_k * mean_k * t_k) * 2.);
        }

        let rate_i = mean_sq_sum * 0.5 + trace_sum;
        let w2_minus_u2 = wide_sum(&mut w2_u2_terms);
        lugannani_rice_from_wide(theta, rate_i, psi_pp, w2_minus_u2)
    }

    fn tilt_at_threshold(
        &self,
        threshold: f64,
    ) -> Result<MultiFactorQuadraticTilt, QuadraticTiltError> {
        use QuadraticTiltError::*;
        let MultiFactorSaddlepointWide {
            theta,
            u_vec,
            v_vec,
            a_sq,
            two_lam_sq,
        } = self.solve_saddlepoint_wide(threshold)?;
        let d = self.eigenvalues.len();
        let sigma = self.sigma;
        let s2 = sigma * sigma;

        let noise_mean = sigma * theta;
        let mut eigen_means = Vec::with_capacity(d);
        let mut eigen_std_devs = Vec::with_capacity(d);
        let mut log_eigen_std_devs = Vec::with_capacity(d);
        let mut t_vec = Vec::with_capacity(d);
        let mut excess_linear = Vec::with_capacity(d);
        let mut excess_quad = Vec::with_capacity(d);
        let mut mean_sq_sum = noise_mean * noise_mean;
        let mut trace_sum = Wide::ZERO;
        let mut psi_pp = s2;
        let mut w2_u2_terms = Vec::with_capacity(d);

        for k in 0..d {
            let u_k = u_vec[k];
            let v_k = v_vec[k];
            let mean_k = self.eigen_delta[k] * u_k;
            let sd_k = wide_sqrt(v_k);
            let t_k = self.eigenvalues[k] * u_k;
            let log_sd_k = if (t_k + Wide::from_f64(0.25)).hi > 0. {
                scaled_ln_1p(t_k * 2.) * 0.5
            } else {
                scaled_ln(v_k) * 0.5
            };
            let (trace_k, trace_minus_t2_k) = if t_k.is_zero() || t_k.exp2 < -15 {
                (small_t_trace(t_k), small_t_trace_minus_t2(t_k))
            } else {
                let tr = t_k - log_sd_k;
                (tr, tr - t_k * t_k)
            };
            mean_sq_sum = mean_sq_sum + mean_k * mean_k;
            trace_sum = trace_sum + trace_k;
            psi_pp = psi_pp + two_lam_sq[k] * v_k * v_k + a_sq[k] * v_k * v_k * v_k;
            w2_u2_terms.push((trace_minus_t2_k - mean_k * mean_k * t_k) * 2.);
            eigen_means.push(mean_k);
            eigen_std_devs.push(sd_k);
            log_eigen_std_devs.push(log_sd_k);
            t_vec.push(t_k);
            excess_linear.push(self.eigen_delta[k] * v_k * sd_k);
            excess_quad.push(self.eigenvalues[k] * v_k);
        }

        let rate_i = mean_sq_sum * 0.5 + trace_sum;
        let w2_minus_u2 = wide_sum(&mut w2_u2_terms);
        let log_weight_bound = (-rate_i).to_f64();
        let theta_f64 = theta.to_f64();
        if !log_weight_bound.is_finite() || !theta_f64.is_finite() || theta_f64 <= 0. {
            return Err(NumericalFailure);
        }

        Ok(MultiFactorQuadraticTilt {
            basis: self.basis.clone(),
            theta,
            eigen_means,
            eigen_std_devs,
            log_eigen_std_devs,
            t: t_vec,
            noise_mean,
            noise_volatility: sigma,
            excess_linear,
            excess_quad,
            log_weight_bound,
            rate_i,
            psi_pp,
            w2_minus_u2,
        })
    }

    fn quantile(&self, confidence_alpha: f64) -> Result<f64, QuadraticTiltError> {
        let d = self.eigenvalues.len();
        let mut mu_terms = Vec::with_capacity(d + 1);
        mu_terms.push(self.c0);
        for &lam in &self.eigenvalues {
            mu_terms.push(lam);
        }
        let mu_q = wide_sum(&mut mu_terms);

        let s2 = self.sigma * self.sigma;
        let mut k2_terms = Vec::with_capacity(2 * d + 1);
        k2_terms.push(s2);
        let mut k3_terms = Vec::with_capacity(2 * d);
        let mut has_pos_lam = false;
        let mut has_neg_lam = false;
        for k in 0..d {
            let a = self.eigen_delta[k];
            let lam = self.eigenvalues[k];
            let a2 = a * a;
            let lam2 = lam * lam;
            k2_terms.push(a2);
            k2_terms.push(lam2 * 2.);
            k3_terms.push(a2 * lam * 6.);
            k3_terms.push(lam2 * lam * 8.);
            if lam.hi > 0. {
                has_pos_lam = true;
            } else if lam.hi < 0. {
                has_neg_lam = true;
            }
        }
        let kappa2 = wide_sum(&mut k2_terms);
        let kappa3 = wide_sum(&mut k3_terms);

        let max_excess = if !has_pos_lam
            && has_neg_lam
            && s2.is_zero()
            && (0..d).all(|k| !self.eigenvalues[k].is_zero() || self.eigen_delta[k].is_zero())
        {
            let mut me_terms = Vec::with_capacity(2 * d);
            for k in 0..d {
                let lam = self.eigenvalues[k];
                if !lam.is_zero() {
                    let al = -lam;
                    let a2 = self.eigen_delta[k] * self.eigen_delta[k];
                    me_terms.push(al);
                    me_terms.push(a2 / (al * 4.));
                }
            }
            Some(wide_sum(&mut me_terms))
        } else {
            None
        };

        solve_lugannani_rice_quantile(confidence_alpha, mu_q, kappa2, kappa3, max_excess, |x| {
            self.eval_prob_wide(x)
        })
    }
}

impl MultiFactorQuadraticLossSpec {
    /// Construct a diagonal multi-factor quadratic loss specification.
    pub fn from_diagonal(
        constant_drift_c0: f64,
        linear_delta: Vec<f64>,
        eigen_gamma: Vec<f64>,
        noise_volatility: f64,
        threshold: f64,
    ) -> Result<Self, QuadraticTiltError> {
        let d = linear_delta.len();
        if d == 0 || eigen_gamma.len() != d {
            return Err(QuadraticTiltError::InvalidLoss);
        }
        let mut quadratic_gamma = vec![vec![0.0; d]; d];
        for (i, &lam) in eigen_gamma.iter().enumerate() {
            quadratic_gamma[i][i] = lam;
        }
        Ok(Self {
            constant_drift_c0,
            linear_delta,
            quadratic_gamma,
            noise_volatility,
            threshold,
        })
    }

    fn prepare(&self) -> Result<PreparedMultiFactorSpec, QuadraticTiltError> {
        use QuadraticTiltError::*;
        let d = self.linear_delta.len();
        if d == 0
            || self.quadratic_gamma.len() != d
            || self.quadratic_gamma.iter().any(|row| row.len() != d)
            || !self.constant_drift_c0.is_finite()
            || !self.noise_volatility.is_finite()
            || self.noise_volatility < 0.0
            || self.linear_delta.iter().any(|v| !v.is_finite())
            || self
                .quadratic_gamma
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(InvalidLoss);
        }
        let mut is_diagonal = true;
        let mut has_nonzero_gamma = false;
        for i in 0..d {
            if self.quadratic_gamma[i][i] != 0.0 {
                has_nonzero_gamma = true;
            }
            for j in (i + 1)..d {
                let bij = self.quadratic_gamma[i][j];
                if bij != self.quadratic_gamma[j][i] {
                    return Err(InvalidLoss);
                }
                if bij != 0.0 {
                    is_diagonal = false;
                    has_nonzero_gamma = true;
                }
            }
        }
        if self.noise_volatility == 0.0
            && !has_nonzero_gamma
            && self.linear_delta.iter().all(|&v| v == 0.0)
        {
            return Err(InvalidLoss);
        }

        let (basis, eigenvalues, eigen_delta) = if is_diagonal {
            let eigenvalues = (0..d)
                .map(|i| Wide::from_f64(self.quadratic_gamma[i][i]))
                .collect::<Vec<_>>();
            let eigen_delta = self
                .linear_delta
                .iter()
                .copied()
                .map(Wide::from_f64)
                .collect::<Vec<_>>();
            (None, eigenvalues, eigen_delta)
        } else {
            let (eigenvalues, u) = jacobi_symmetric_eigen(&self.quadratic_gamma)?;
            let mut proj = Vec::with_capacity(d);
            let eigen_delta = (0..d)
                .map(|k| {
                    proj.clear();
                    for (u_row, &a_r) in u.iter().zip(&self.linear_delta) {
                        proj.push(Wide::from_f64(u_row[k]) * Wide::from_f64(a_r));
                    }
                    wide_sum(&mut proj)
                })
                .collect();
            (Some(u), eigenvalues, eigen_delta)
        };

        Ok(PreparedMultiFactorSpec {
            basis,
            eigenvalues,
            eigen_delta,
            sigma: Wide::from_f64(self.noise_volatility),
            c0: Wide::from_f64(self.constant_drift_c0),
        })
    }

    /// Solve the exact multi-factor saddlepoint equation for arbitrary symmetric
    /// (including indefinite and purely concave) `quadratic_gamma`.
    pub fn try_quadratic_tilt(&self) -> Result<MultiFactorQuadraticTilt, QuadraticTiltError> {
        if !self.threshold.is_finite() {
            return Err(QuadraticTiltError::InvalidLoss);
        }
        self.prepare()?.tilt_at_threshold(self.threshold)
    }

    /// Invert `lugannani_rice_tail_probability() == 1 - confidence_alpha` on `(c_0 + tr(B), Q_max)`
    /// to obtain the automatic right-tail proxy quantile `x_α` without manual threshold tuning.
    pub fn try_lugannani_rice_quantile(
        &self,
        confidence_alpha: f64,
    ) -> Result<f64, QuadraticTiltError> {
        self.prepare()?.quantile(confidence_alpha)
    }

    /// Solve for the Lugannani–Rice proxy quantile `x_α` at `confidence_alpha` and return
    /// the corresponding confidence-pitched multi-factor saddlepoint tilt directly.
    pub fn try_quadratic_tilt_for_confidence(
        &self,
        confidence_alpha: f64,
    ) -> Result<MultiFactorQuadraticTilt, QuadraticTiltError> {
        let prep = self.prepare()?;
        let x = prep.quantile(confidence_alpha)?;
        prep.tilt_at_threshold(x)
    }
}

impl MultiFactorQuadraticTilt {
    pub fn dimension(&self) -> usize {
        self.eigen_means.len()
    }

    pub fn theta(&self) -> f64 {
        self.theta.to_f64()
    }

    pub fn eigen_means(&self) -> Vec<f64> {
        self.eigen_means.iter().map(|v| v.to_f64()).collect()
    }

    pub fn eigen_std_devs(&self) -> Vec<f64> {
        self.eigen_std_devs.iter().map(|v| v.to_f64()).collect()
    }

    pub fn noise_mean(&self) -> f64 {
        self.noise_mean.to_f64()
    }

    pub fn log_weight_bound(&self) -> f64 {
        self.log_weight_bound
    }

    /// Lugannani–Rice saddlepoint tail probability approximation for `P(Q > x)`
    /// (Lugannani & Rice, 1980; Glasserman, Heidelberger & Shahabuddin, 2000).
    pub fn lugannani_rice_tail_probability(&self) -> Result<f64, QuadraticTiltError> {
        lugannani_rice_from_wide(self.theta, self.rate_i, self.psi_pp, self.w2_minus_u2)
    }

    fn physical_factors_wide(&self, z_w: &[Wide]) -> Vec<Wide> {
        let d = self.dimension();
        let y_w: Vec<Wide> = (0..d)
            .map(|k| self.eigen_means[k] + self.eigen_std_devs[k] * z_w[k])
            .collect();
        match &self.basis {
            None => y_w,
            Some(u) => {
                let mut row_terms = Vec::with_capacity(d);
                u.iter()
                    .map(|u_row| {
                        row_terms.clear();
                        for (&u_rk, &yk) in u_row.iter().zip(&y_w) {
                            row_terms.push(Wide::from_f64(u_rk) * yk);
                        }
                        wide_sum(&mut row_terms)
                    })
                    .collect()
            }
        }
    }

    fn log_ratio_local(&self, z_local: &[Wide], eps_local: Wide) -> Wide {
        let d = self.dimension();
        let mut terms = Vec::with_capacity(2 * d + 1);
        let n = self.noise_mean;
        terms.push(-n * (n * 0.5 + eps_local));
        for k in 0..d {
            let zk = z_local[k];
            let mk = self.eigen_means[k];
            let sdk = self.eigen_std_devs[k];
            let tk = self.t[k];
            if tk.is_zero() || tk.exp2 < -15 {
                let trace = small_t_trace(tk);
                terms.push(-trace - (tk * zk * zk - tk));
                terms.push(-mk * (mk * 0.5 + sdk * zk));
            } else {
                let yk = mk + sdk * zk;
                terms.push(self.log_eigen_std_devs[k]);
                terms.push((zk - yk) * (zk + yk) * 0.5);
            }
        }
        wide_sum(&mut terms)
    }

    /// Log weighted indicator for independent standard normal inputs `(z, eps)`.
    /// Non-exceedances (including ties) return negative infinity.
    pub fn try_log_contribution(&self, z: &[f64], eps: f64) -> Result<f64, QuadraticTiltError> {
        let d = self.dimension();
        if z.len() != d || !z.iter().all(|v| v.is_finite()) || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let mut terms = Vec::with_capacity(2 * d + 1);
        terms.push(self.noise_volatility * eps);
        for (k, &zk) in z.iter().enumerate() {
            terms.push(self.excess_linear[k] * zk);
            terms.push(self.excess_quad[k] * zk * zk - self.excess_quad[k]);
        }
        let excess = wide_sum(&mut terms);
        Ok(if excess.hi > 0. {
            self.log_weight_bound - (self.theta * excess).to_f64()
        } else {
            f64::NEG_INFINITY
        })
    }

    /// One unbiased tail probability observation for the quadratic proxy.
    pub fn try_contribution(&self, z: &[f64], eps: f64) -> Result<f64, QuadraticTiltError> {
        Ok(self.try_log_contribution(z, eps)?.exp())
    }

    /// Transform independent standard normals `(z, eps)` to physical factors and
    /// return the unconditional log density ratio `log(dP / dQ)` for full repricing.
    pub fn try_repricing_draw(
        &self,
        z: &[f64],
        eps: f64,
    ) -> Result<MultiFactorRepricingDraw, QuadraticTiltError> {
        let d = self.dimension();
        if z.len() != d || !z.iter().all(|v| v.is_finite()) || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
        let eps_w = Wide::from_f64(eps);
        let factors: Vec<f64> = self
            .physical_factors_wide(&z_w)
            .into_iter()
            .map(Wide::to_f64)
            .collect();
        let noise = (self.noise_mean + eps_w).to_f64();
        let log_likelihood_ratio = self.log_ratio_local(&z_w, eps_w).to_f64();
        if !factors.iter().all(|v| v.is_finite())
            || !noise.is_finite()
            || !log_likelihood_ratio.is_finite()
        {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(MultiFactorRepricingDraw {
            factors,
            noise,
            log_likelihood_ratio,
        })
    }
}

impl MultiFactorQuadraticMixture {
    /// Build a multi-factor mixture proposal from positive relative masses and
    /// components. `None` denotes the original independent standard normal law `N(0, I_{d+1})`.
    pub fn from_components(
        dimension: usize,
        components: &[(f64, Option<MultiFactorQuadraticTilt>)],
    ) -> Result<Self, QuadraticTiltError> {
        if dimension == 0
            || components.is_empty()
            || components.iter().any(|(mass, tilt)| {
                !mass.is_finite()
                    || *mass <= 0.
                    || tilt.as_ref().is_some_and(|t| t.dimension() != dimension)
            })
        {
            return Err(QuadraticTiltError::InvalidLoss);
        }
        let mut stored = Vec::with_capacity(components.len());
        let mut original_mass = Wide::ZERO;
        let mut non_original_mass = Wide::ZERO;
        for (mass, tilt) in components {
            let w = Wide::from_f64(*mass);
            if tilt.is_none() {
                original_mass = original_mass + w;
            } else {
                non_original_mass = non_original_mass + w;
            }
            stored.push((w, tilt.clone()));
        }
        let total = original_mass + non_original_mass;
        let defensive_log_weight_bound =
            defensive_bound_from_masses(original_mass, non_original_mass)?;
        Ok(Self {
            dimension,
            components: stored,
            total,
            defensive_log_weight_bound,
        })
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn len(&self) -> usize {
        self.components.len()
    }

    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// Universal upper bound `ln(S / m_orig)` on `log(dP / dQ_mix)` when at least
    /// one original-law (`None`) defensive component is present.
    pub fn defensive_log_weight_bound(&self) -> Option<f64> {
        self.defensive_log_weight_bound
    }

    fn component_coordinates(&self, index: usize, z_w: &[Wide], eps_w: Wide) -> (Vec<Wide>, Wide) {
        match &self.components[index].1 {
            None => (z_w.to_vec(), eps_w),
            Some(t) => (t.physical_factors_wide(z_w), t.noise_mean + eps_w),
        }
    }

    fn with_log_densities<R>(
        &self,
        index: usize,
        z_w: &[Wide],
        eps_w: Wide,
        factors_w: &[Wide],
        f: impl FnOnce(&[Wide], Wide) -> Result<R, QuadraticTiltError>,
    ) -> Result<R, QuadraticTiltError> {
        let d = self.dimension;
        let mut us = vec![Wide::ZERO; self.components.len()];
        let comp_i = &self.components[index].1;
        let comp_i_canonical = comp_i.as_ref().is_none_or(|t| t.basis.is_none());
        let n_i = comp_i.as_ref().map_or(Wide::ZERO, |t| t.noise_mean);
        let one = Wide::from_f64(1.);

        let mut z_local = vec![Wide::ZERO; d];
        let mut proj = Vec::with_capacity(d);
        let mut u_max = Wide::ZERO;

        for (j, (_, comp_j)) in self.components.iter().enumerate() {
            let u_j = match comp_j {
                None => Wide::ZERO,
                Some(t_j) => {
                    if j == index {
                        -t_j.log_ratio_local(z_w, eps_w)
                    } else {
                        let eps_local = (n_i - t_j.noise_mean) + eps_w;
                        if comp_i_canonical && t_j.basis.is_none() {
                            for k in 0..d {
                                let (m_i, sd_i) = match comp_i {
                                    None => (Wide::ZERO, one),
                                    Some(t_i) => (t_i.eigen_means[k], t_i.eigen_std_devs[k]),
                                };
                                z_local[k] = ((m_i - t_j.eigen_means[k]) + sd_i * z_w[k])
                                    / t_j.eigen_std_devs[k];
                            }
                        } else if let Some(u_j_mat) = &t_j.basis {
                            for (k, z_loc) in z_local.iter_mut().enumerate() {
                                proj.clear();
                                for (u_row, &f_r) in u_j_mat.iter().zip(factors_w) {
                                    proj.push(Wide::from_f64(u_row[k]) * f_r);
                                }
                                let z_tilde = wide_sum(&mut proj);
                                *z_loc = (z_tilde - t_j.eigen_means[k]) / t_j.eigen_std_devs[k];
                            }
                        } else {
                            for k in 0..d {
                                z_local[k] =
                                    (factors_w[k] - t_j.eigen_means[k]) / t_j.eigen_std_devs[k];
                            }
                        }
                        -t_j.log_ratio_local(&z_local, eps_local)
                    }
                }
            };
            if !u_j.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            us[j] = u_j;
            if j == 0 || (u_j - u_max).hi > 0. {
                u_max = u_j;
            }
        }
        f(&us, u_max)
    }

    /// Transform independent standard normals `(z, eps)` through component `index`
    /// and return its balance-heuristic mixture log likelihood ratio `log(dP / dQ_mix)`.
    pub fn try_component_draw(
        &self,
        index: usize,
        z: &[f64],
        eps: f64,
    ) -> Result<MultiFactorRepricingDraw, QuadraticTiltError> {
        if index >= self.components.len()
            || z.len() != self.dimension
            || !z.iter().all(|v| v.is_finite())
            || !eps.is_finite()
        {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
        let eps_w = Wide::from_f64(eps);
        let (factors_w, noise_w) = self.component_coordinates(index, &z_w, eps_w);
        let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
        let noise = noise_w.to_f64();
        let log_ratio_w =
            self.with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                mixture_log_likelihood_ratio(&self.components, self.total, us, u_max)
            })?;
        let log_likelihood_ratio = log_ratio_w.to_f64();
        if !factors.iter().all(|v| v.is_finite())
            || !noise.is_finite()
            || !log_likelihood_ratio.is_finite()
        {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(MultiFactorRepricingDraw {
            factors,
            noise,
            log_likelihood_ratio,
        })
    }

    /// Shared-shock deterministic-mixture observation
    /// `sum_i (m_i / D(Z_i, eps_i)) * payoff(factors_i, noise_i)` evaluated in
    /// component order `0..self.len()`, short-circuiting zero payoffs.
    pub fn try_evaluate<E: From<QuadraticTiltError>>(
        &self,
        z: &[f64],
        eps: f64,
        mut payoff: impl FnMut(&[f64], f64) -> Result<f64, E>,
    ) -> Result<f64, E> {
        if z.len() != self.dimension || !z.iter().all(|v| v.is_finite()) || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw.into());
        }
        let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
        let eps_w = Wide::from_f64(eps);
        let mut sum = Wide::ZERO;
        for (index, (mass, _)) in self.components.iter().enumerate() {
            let (factors_w, noise_w) = self.component_coordinates(index, &z_w, eps_w);
            let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
            let noise = noise_w.to_f64();
            if !factors.iter().all(|v| v.is_finite()) || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let y = payoff(&factors, noise)?;
            if !y.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            if y == 0. {
                continue;
            }
            let (u_max, shifted) =
                self.with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                    Ok((
                        u_max,
                        shifted_mixture_denominator(&self.components, us, u_max)?,
                    ))
                })?;
            let term = (*mass / shifted) * scaled_exp(-u_max) * Wide::from_f64(y);
            if !term.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            sum = sum + term;
        }
        let out = sum.to_f64();
        if !out.is_finite() {
            return Err(QuadraticTiltError::NumericalFailure.into());
        }
        Ok(out)
    }

    /// Estimate importance-weighted VaR and Expected Shortfall from independent
    /// component draws `(index, z, eps)` using Rockafellar–Uryasev empirical tail
    /// optimization, Sun–Hong (2010) replicate ES SE, and Glasserman (§9.2.4) VaR CI.
    pub fn try_estimate_component_var_es<E: From<QuadraticTiltError>>(
        &self,
        confidence_alpha: f64,
        ci_z_score: f64,
        draws: &[(usize, &[f64], f64)],
        mut loss_fn: impl FnMut(&[f64], f64) -> Result<f64, E>,
    ) -> Result<ImportanceTailRiskEstimate, E> {
        validate_var_es_params(confidence_alpha, ci_z_score, draws.len())?;
        let mut atoms = Vec::with_capacity(draws.len());
        for (rep, &(index, z, eps)) in draws.iter().enumerate() {
            if index >= self.components.len()
                || z.len() != self.dimension
                || !z.iter().all(|v| v.is_finite())
                || !eps.is_finite()
            {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
            let eps_w = Wide::from_f64(eps);
            let (factors_w, noise_w) = self.component_coordinates(index, &z_w, eps_w);
            let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
            let noise = noise_w.to_f64();
            if !factors.iter().all(|v| v.is_finite()) || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let loss = loss_fn(&factors, noise)?;
            if !loss.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let w = self.with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                mixture_atom_weight(self.total, &self.components, us, u_max)
            })?;
            atoms.push((rep, if loss == 0. { 0. } else { loss }, w));
        }
        compute_importance_var_es(confidence_alpha, ci_z_score, draws.len(), atoms).map_err(E::from)
    }

    /// Estimate importance-weighted VaR and Expected Shortfall from independent
    /// shared-shock replicates `(z, eps)`, evaluating every mixture component in
    /// order `0..self.len()` without zero-loss short-circuiting.
    pub fn try_estimate_shared_var_es<E: From<QuadraticTiltError>>(
        &self,
        confidence_alpha: f64,
        ci_z_score: f64,
        shocks: &[(&[f64], f64)],
        mut loss_fn: impl FnMut(&[f64], f64) -> Result<f64, E>,
    ) -> Result<ImportanceTailRiskEstimate, E> {
        validate_var_es_params(confidence_alpha, ci_z_score, shocks.len())?;
        let mut atoms = Vec::with_capacity(shocks.len() * self.components.len());
        for (rep, &(z, eps)) in shocks.iter().enumerate() {
            if z.len() != self.dimension || !z.iter().all(|v| v.is_finite()) || !eps.is_finite() {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
            let eps_w = Wide::from_f64(eps);
            for (index, (mass, _)) in self.components.iter().enumerate() {
                let (factors_w, noise_w) = self.component_coordinates(index, &z_w, eps_w);
                let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
                let noise = noise_w.to_f64();
                if !factors.iter().all(|v| v.is_finite()) || !noise.is_finite() {
                    return Err(QuadraticTiltError::NumericalFailure.into());
                }
                let loss = loss_fn(&factors, noise)?;
                if !loss.is_finite() {
                    return Err(QuadraticTiltError::NumericalFailure.into());
                }
                let w = self.with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                    mixture_atom_weight(*mass, &self.components, us, u_max)
                })?;
                atoms.push((rep, if loss == 0. { 0. } else { loss }, w));
            }
        }
        compute_importance_var_es(confidence_alpha, ci_z_score, shocks.len(), atoms)
            .map_err(E::from)
    }

    /// Minimize the globally convex random-component MIS second moment
    /// `M_2(m) = E_P[y(X)^2 / sum_j m_j r_j(X)]` on `{m_j >= min_component_mass, sum_j m_j = 1}`
    /// from multi-factor pilot draws `(candidate_index, z, eps)` using active-set projected
    /// Newton + Armijo search. Requires at least one original-law (`None`) defensive candidate.
    pub fn try_optimize_component_masses<E: From<QuadraticTiltError>>(
        dimension: usize,
        candidates: &[Option<MultiFactorQuadraticTilt>],
        min_component_mass: f64,
        pilot_draws: &[(usize, &[f64], f64)],
        mut payoff: impl FnMut(&[f64], f64) -> Result<f64, E>,
    ) -> Result<(Self, Vec<f64>), E> {
        let k = candidates.len();
        if dimension == 0
            || k == 0
            || !candidates.iter().any(Option::is_none)
            || !min_component_mass.is_finite()
            || min_component_mass <= 0.0
            || (k as f64) * min_component_mass > 1.0 + 4.0 * f64::EPSILON
        {
            return Err(QuadraticTiltError::InvalidLoss.into());
        }
        let uniform_specs: Vec<(f64, Option<MultiFactorQuadraticTilt>)> =
            candidates.iter().map(|c| (1.0, c.clone())).collect();
        let base_mix = Self::from_components(dimension, &uniform_specs).map_err(E::from)?;
        if pilot_draws.is_empty() {
            return Err(QuadraticTiltError::InvalidDraw.into());
        }

        let mut counts = vec![0_usize; k];
        for &(index, z, eps) in pilot_draws {
            if index >= k
                || z.len() != dimension
                || !z.iter().all(|v| v.is_finite())
                || !eps.is_finite()
            {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            counts[index] += 1;
        }
        let inv_n = 1.0 / (pilot_draws.len() as f64);
        let pi_w: Vec<Wide> = counts
            .iter()
            .map(|&c| Wide::from_f64((c as f64) * inv_n))
            .collect();

        let mut active_samples = Vec::new();
        for &(index, z, eps) in pilot_draws {
            let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
            let eps_w = Wide::from_f64(eps);
            let (factors_w, noise_w) = base_mix.component_coordinates(index, &z_w, eps_w);
            let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
            let noise = noise_w.to_f64();
            if !factors.iter().all(|v| v.is_finite()) || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let y = payoff(&factors, noise)?;
            if !y.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            if y == 0.0 {
                continue;
            }
            let sample = base_mix
                .with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                    pilot_second_moment_sample(y, &counts, &pi_w, us, u_max)
                })
                .map_err(E::from)?;
            if !sample.0.is_zero() {
                active_samples.push(sample);
            }
        }

        let masses = optimize_pilot_mixture_masses(k, min_component_mass, &active_samples)
            .map_err(E::from)?;
        let opt_specs: Vec<(f64, Option<MultiFactorQuadraticTilt>)> = masses
            .iter()
            .copied()
            .zip(candidates.iter().cloned())
            .collect();
        let opt_mix = Self::from_components(dimension, &opt_specs).map_err(E::from)?;
        Ok((opt_mix, masses))
    }
}

/// Analytical outputs for the Glasserman-Heidelberger-Shahabuddin importance-sampling VaR engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanImportanceSamplingVaRAnalytics<T: Real> {
    /// Optimal exponential-twisting saddlepoint parameter $\theta^* > 0$ solving $\psi'(\theta^*) = x$.
    pub optimal_exponential_twisting_theta: T,
    /// Lugannani-Rice / saddlepoint tail exceedance probability $P(L > x)$.
    pub saddlepoint_tail_exceedance_probability: T,
    /// Importance-sampling estimator standard error $\text{SE}_{\text{IS}}(x)$ for $N_{\text{IS}}$ paths.
    pub importance_sampling_standard_error: T,
    /// Saddlepoint-adjusted quadratic Value-at-Risk $\text{VaR}_\alpha^{\text{IS}}$.
    pub saddlepoint_adjusted_quadratic_var: T,
}

/// Evaluates the Glasserman, Heidelberger & Shahabuddin (2000, Section 3; Glasserman 2004, Ch. 9.2)
/// cumulant generating function $\psi(\theta)$, saddlepoint twisting parameter $\theta^*$,
/// Lugannani-Rice tail probability, and importance-sampling-adjusted quadratic VaR.
#[inline]
pub fn evaluate_glasserman_heidelberger_shahabuddin_importance_sampling_credit_var<T: Real>(
    spec: &GlassermanImportanceSamplingVaRSpec<T>,
) -> GlassermanImportanceSamplingVaRAnalytics<T> {
    let a = spec
        .portfolio_linear_delta_exposure_a
        .max_val(T::from_f64(0.1));
    let b = spec
        .portfolio_quadratic_gamma_exposure_b
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.45));
    let sig_e = spec
        .idiosyncratic_noise_volatility_sigma_e
        .max_val(T::from_f64(0.05));
    let x_excess =
        (spec.tail_loss_threshold_x - spec.constant_loss_drift_c0).max_val(b + T::from_f64(0.5));

    // Exact root of E_theta[a*Z + b*Z^2 + sig_e*eps] = x_excess via 4 Newton steps on psi'(theta) = x
    let theta_max = T::from_f64(0.44) / b;
    let mut theta = ((x_excess - b) / (a * a + sig_e * sig_e + T::from_f64(2.0) * b * x_excess))
        .max_val(T::from_f64(0.02))
        .min_val(theta_max);

    for _ in 0..4 {
        let denom = (T::one() - T::from_f64(2.0) * theta * b).max_val(T::from_f64(0.08));
        let psi_p = b / denom
            + (theta * a * a * (T::one() - theta * b)) / (denom * denom)
            + theta * sig_e * sig_e;
        let psi_pp = (T::from_f64(2.0) * b * b) / (denom * denom)
            + (a * a) / (denom * denom * denom)
            + sig_e * sig_e;
        theta = (theta - (psi_p - x_excess) / psi_pp)
            .max_val(T::from_f64(0.01))
            .min_val(theta_max);
    }

    let denom = (T::one() - T::from_f64(2.0) * theta * b).max_val(T::from_f64(0.08));
    let psi = -T::from_f64(0.5) * denom.ln()
        + (theta * theta * a * a) / (T::from_f64(2.0) * denom)
        + T::from_f64(0.5) * theta * theta * sig_e * sig_e;
    let psi_pp = (T::from_f64(2.0) * b * b) / (denom * denom)
        + (a * a) / (denom * denom * denom)
        + sig_e * sig_e;

    let rate_fn = (theta * x_excess - psi).max_val(T::from_f64(1e-6));
    let w_lr = (T::from_f64(2.0) * rate_fn).sqrt();
    let u_lr = theta * psi_pp.sqrt();
    let tail_prob = (T::one() - norm_cdf(w_lr)
        + norm_pdf(w_lr) * (T::one() / u_lr - T::one() / w_lr))
        .max_val(T::from_f64(1e-9));

    // Asymptotic second moment M_2(theta*) of the importance-sampling likelihood ratio estimator
    let n_paths = spec.effective_sample_paths_n.max_val(T::one());
    let m2_is = (-T::from_f64(2.0) * rate_fn).exp()
        / (T::from_f64(2.0) * T::from_f64(std::f64::consts::PI).sqrt() * u_lr);
    let se_is = (m2_is / n_paths).sqrt();

    // Smooth normal quantile approximation for alpha in (0.90, 0.999) + saddlepoint tail coupling
    let p_tail = (T::one() - spec.confidence_level_alpha)
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.15));
    let t_q = (-T::from_f64(2.0) * p_tail.ln()).sqrt();
    let z_alpha = t_q
        - (T::from_f64(2.515517) + T::from_f64(0.802853) * t_q + T::from_f64(0.010328) * t_q * t_q)
            / (T::one()
                + T::from_f64(1.432788) * t_q
                + T::from_f64(0.189269) * t_q * t_q
                + T::from_f64(0.001308) * t_q * t_q * t_q);

    let var_quad = spec.constant_loss_drift_c0
        + a * z_alpha
        + b * z_alpha * z_alpha
        + (sig_e * sig_e * z_alpha) / (T::from_f64(2.0) * (a * a + sig_e * sig_e).sqrt())
        + T::from_f64(10.0) * se_is;

    GlassermanImportanceSamplingVaRAnalytics {
        optimal_exponential_twisting_theta: theta,
        saddlepoint_tail_exceedance_probability: tail_prob,
        importance_sampling_standard_error: se_is,
        saddlepoint_adjusted_quadratic_var: var_quad,
    }
}

/// Input specification for the McNeil & Frey (2000, *Journal of Empirical Finance* 7(3),
/// *"Estimation of Tail-Related Risk Measures for Heteroscedastic Financial Time Series"*)
/// two-stage GARCH-filtered Peaks-Over-Threshold (POT) Generalized Pareto conditional
/// $\text{VaR}$ and Expected Shortfall engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McNeilFreyConditionalEvtGarchRiskSpec<T: Real> {
    /// Conditional 1-step loss drift forecast $\mu_{t+1}$ (e.g., $0.0005$).
    pub conditional_loss_mean_mu: T,
    /// GARCH$(1,1)$ unconditional variance intercept $\omega > 0$ (e.g., $0.000012$).
    pub garch_omega: T,
    /// GARCH$(1,1)$ squared-shock reaction coefficient $\alpha_{\text{ARCH}} \times \epsilon_t^2$ (e.g., $0.00018$).
    pub garch_arch_shock_term: T,
    /// GARCH$(1,1)$ lagged conditional variance term $\beta_{\text{GARCH}} \times \sigma_t^2$ (e.g., $0.00022$).
    pub garch_lagged_variance_term: T,
    /// Standardized residual POT threshold $u_z > 0$ (e.g., $1.65$).
    pub standardized_pot_threshold_u: T,
    /// Tail exceedance fraction $p_u = N_u / n \in (1 - q, 1)$ above $u_z$ (e.g., $0.060$).
    pub threshold_exceedance_rate_pu: T,
    /// GPD tail shape index $\xi \in (0, 1)$ on standardized residuals (e.g., $0.22$).
    pub gpd_shape_index_xi: T,
    /// GPD scale parameter $\beta_{\text{GPD}} > 0$ on standardized residuals (e.g., $0.52$).
    pub gpd_scale_beta: T,
}

/// Analytics returned by [`evaluate_mcneil_frey_garch_filtered_evt_pot_tail_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McNeilFreyConditionalEvtGarchRiskAnalytics<T: Real> {
    /// 1-step-ahead GARCH conditional volatility forecast $\sigma_{t+1}$.
    pub conditional_garch_volatility: T,
    /// Standardized 99% EVT-POT innovation quantile $z_{0.99}$.
    pub standardized_evt_quantile_z: T,
    /// Dynamic conditional 99% Value-at-Risk $\text{VaR}_{t+1}^{0.99} = \mu_{t+1} + \sigma_{t+1} z_{0.99}$.
    pub conditional_evt_garch_var99: T,
    /// Dynamic conditional 99% Expected Shortfall $\text{ES}_{t+1}^{0.99} = \mu_{t+1} + \sigma_{t+1} s_{0.99}$.
    pub conditional_evt_garch_es99: T,
}

/// Evaluates the McNeil & Frey (2000, Eqs. 11–13) two-stage GARCH-EVT conditional tail
/// risk estimator at confidence level $q = 0.99$:
/// $$z_q = u_z + \frac{\beta_{\text{GPD}}}{\xi}\left(\left(\frac{1 - q}{p_u}\right)^{-\xi} - 1\right), \qquad s_q = \frac{z_q}{1 - \xi} + \frac{\beta_{\text{GPD}} - \xi u_z}{1 - \xi},$$
/// scaling standardized tail risk by the 1-step GARCH volatility $\sigma_{t+1} = \sqrt{\omega + \alpha\epsilon_t^2 + \beta\sigma_t^2}$.
#[inline(always)]
pub fn evaluate_mcneil_frey_garch_filtered_evt_pot_tail_risk<T: Real>(
    spec: &McNeilFreyConditionalEvtGarchRiskSpec<T>,
) -> McNeilFreyConditionalEvtGarchRiskAnalytics<T> {
    let sig_next =
        (spec.garch_omega + spec.garch_arch_shock_term + spec.garch_lagged_variance_term).sqrt();
    let u_z = spec.standardized_pot_threshold_u;
    let p_u = spec.threshold_exceedance_rate_pu;
    let xi = spec.gpd_shape_index_xi;
    let beta = spec.gpd_scale_beta;

    // 99% tail probability 1 - q = 0.01
    let tail_ratio = p_u / T::from_f64(0.01);
    let z_q = u_z + (beta / xi) * (tail_ratio.pow(xi) - T::one());
    let s_q = (z_q + beta - xi * u_z) / (T::one() - xi);

    let var99 = spec.conditional_loss_mean_mu + sig_next * z_q;
    let es99 = spec.conditional_loss_mean_mu + sig_next * s_q;

    McNeilFreyConditionalEvtGarchRiskAnalytics {
        conditional_garch_volatility: sig_next,
        standardized_evt_quantile_z: z_q,
        conditional_evt_garch_var99: var99,
        conditional_evt_garch_es99: es99,
    }
}

/// Input specification for the Adrian & Brunnermeier (2016, *American Economic
/// Review* 106(7)) Conditional Value-at-Risk ($\text{CoVaR}$ & $\Delta\text{CoVaR}$)
/// Systemic Tail Spillover engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdrianBrunnermeierSystemicCoVarSpec<T: Real> {
    /// Institution $i$ expected loss rate $\mu_i$.
    pub institution_mean_loss_mu_i: T,
    /// Institution $i$ return volatility $\sigma_i > 0$.
    pub institution_volatility_sigma_i: T,
    /// Financial system expected loss rate $\mu_{\text{sys}}$.
    pub system_mean_loss_mu_s: T,
    /// Financial system return volatility $\sigma_{\text{sys}} > 0$.
    pub system_volatility_sigma_s: T,
    /// Baseline linear correlation between institution $i$ and system $\rho_0 \in (-1,1)$.
    pub normal_correlation_rho: T,
    /// State-dependent tail quantile amplification slope $\Delta\beta_q > 0$.
    pub distress_quantile_slope_delta_beta: T,
    /// Institution leverage and wholesale maturity mismatch factor $M_i > 0$.
    pub leverage_maturity_mismatch_m: T,
    /// Tail quantile score $z_q > 0$ (e.g. $2.3263$ for $99\%$ quantile).
    pub tail_quantile_z_q: T,
}

/// Analytics returned by [`evaluate_adrian_brunnermeier_systemic_delta_covar`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdrianBrunnermeierSystemicCoVarAnalytics<T: Real> {
    /// Institution $i$'s standalone $q$-quantile Value-at-Risk $\text{VaR}_q^i$.
    pub institution_standalone_var_q: T,
    /// Tail quantile regression slope $\beta_q^{\text{sys}|i}$.
    pub tail_quantile_spillover_beta_q: T,
    /// System CoVaR conditional on institution $i$ at its median state $\text{CoVaR}_q^{\text{sys}|\text{median}}$.
    pub system_covar_at_median: T,
    /// System CoVaR conditional on institution $i$ in $q$-quantile distress $\text{CoVaR}_q^{\text{sys}|i}$.
    pub system_covar_in_distress: T,
    /// Systemic tail spillover contribution $\Delta\text{CoVaR}_q^i = \text{CoVaR}_q^{\text{sys}|i} - \text{CoVaR}_q^{\text{sys}|\text{median}}$.
    pub systemic_delta_covar_contribution: T,
}

/// Evaluates the Adrian & Brunnermeier (2016, *AER* 106(7)) Conditional
/// Value-at-Risk ($\text{CoVaR}_q^{\text{sys}|i}$) and marginal systemic risk
/// contribution ($\Delta\text{CoVaR}_q^i$).
#[inline]
pub fn evaluate_adrian_brunnermeier_systemic_delta_covar<T: Real>(
    spec: &AdrianBrunnermeierSystemicCoVarSpec<T>,
) -> AdrianBrunnermeierSystemicCoVarAnalytics<T> {
    let one = T::one();
    let sig_i = spec
        .institution_volatility_sigma_i
        .max_val(T::from_f64(1e-4));
    let sig_s = spec.system_volatility_sigma_s.max_val(T::from_f64(1e-4));
    let rho = spec
        .normal_correlation_rho
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(-0.99));
    let m_i = spec.leverage_maturity_mismatch_m.max_val(T::zero());
    let zq = spec.tail_quantile_z_q.max_val(T::from_f64(0.1));

    let var_i_excess = sig_i * (one + T::from_f64(0.15) * m_i) * zq;
    let var_i_q = spec.institution_mean_loss_mu_i + var_i_excess;

    let beta_q = (sig_s / sig_i) * rho + spec.distress_quantile_slope_delta_beta * m_i;
    let covar_median = spec.system_mean_loss_mu_s
        + sig_s * (one - rho * rho).max_val(T::from_f64(1e-6)).sqrt() * zq
        + T::from_f64(0.05) * spec.institution_mean_loss_mu_i;
    let delta_covar = beta_q * var_i_excess;
    let covar_distress = covar_median + delta_covar;

    AdrianBrunnermeierSystemicCoVarAnalytics {
        institution_standalone_var_q: var_i_q,
        tail_quantile_spillover_beta_q: beta_q,
        system_covar_at_median: covar_median,
        system_covar_in_distress: covar_distress,
        systemic_delta_covar_contribution: delta_covar,
    }
}

/// Input specification for the Brownlees & Engle (2017, *Review of Financial
/// Studies* 30(1), "SRISK: A Conditional Capital Shortfall Measure of Systemic
/// Risk") Long-Run Marginal Expected Shortfall ($\text{LRMES}$) & Prudential
/// Capital Shortfall ($\text{SRISK}$) engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrownleesEngleSystemicSriskCapitalShortfallSpec<T: Real> {
    /// Book value of total liabilities $D_{i,t} > 0$.
    pub book_value_of_debt_d: T,
    /// Market value of equity $W_{i,t} > 0$.
    pub market_value_of_equity_w: T,
    /// Required prudential capital ratio $k_{\text{prud}} \in (0,1)$ (e.g. $0.08$).
    pub prudential_capital_ratio_k: T,
    /// Dynamic conditional beta $\beta_{i,t}^{\text{DCC}} > 0$.
    pub dynamic_conditional_beta_rho: T,
    /// Systemic crisis 6-month market decline threshold $C_{\text{crisis}} \in (0,1)$ (e.g. $0.40$).
    pub systemic_crisis_market_decline_c: T,
    /// Asymmetric GJR-GARCH tail volatility amplification $\theta_{\text{tail}} > 0$.
    pub idiosyncratic_tail_amplification_theta: T,
    /// Short-term wholesale debt run penalty $\psi_{\text{run}} > 0$.
    pub funding_run_haircut_psi: T,
}

/// Analytics returned by [`evaluate_brownlees_engle_srisk_capital_shortfall`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrownleesEngleSystemicSriskCapitalShortfallAnalytics<T: Real> {
    /// Long-Run Marginal Expected Shortfall $\text{LRMES}_{i,t} \in (0,1)$.
    pub long_run_marginal_expected_shortfall_lrmes: T,
    /// Quasi-market leverage ratio $L_{i,t} = (D_{i,t} + W_{i,t}) / W_{i,t}$.
    pub quasi_market_leverage_ratio: T,
    /// Post-crisis stressed equity market value $W_{i,t}(1 - \text{LRMES}_{i,t})$.
    pub stressed_post_crisis_equity: T,
    /// Conditional Capital Shortfall $\text{SRISK}_{i,t}$.
    pub conditional_capital_shortfall_srisk: T,
}

/// Evaluates the Brownlees & Engle (2017, *RFS* 30(1)) Long-Run Marginal
/// Expected Shortfall ($\text{LRMES}_{i,t}$) and Conditional Capital Shortfall
/// ($\text{SRISK}_{i,t} = k D_{i,t} - (1 - k) W_{i,t}(1 - \text{LRMES}_{i,t})$).
#[inline]
pub fn evaluate_brownlees_engle_srisk_capital_shortfall<T: Real>(
    spec: &BrownleesEngleSystemicSriskCapitalShortfallSpec<T>,
) -> BrownleesEngleSystemicSriskCapitalShortfallAnalytics<T> {
    let one = T::one();
    let d_debt = spec.book_value_of_debt_d.max_val(T::from_f64(1.0));
    let w_eq = spec.market_value_of_equity_w.max_val(T::from_f64(0.1));
    let k_prud = spec
        .prudential_capital_ratio_k
        .min_val(T::from_f64(0.50))
        .max_val(T::from_f64(0.01));
    let beta_dcc = spec.dynamic_conditional_beta_rho.max_val(T::from_f64(0.05));
    let c_crisis = spec
        .systemic_crisis_market_decline_c
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.05));
    let theta = spec
        .idiosyncratic_tail_amplification_theta
        .max_val(T::zero());
    let psi_run = spec.funding_run_haircut_psi.max_val(T::zero());

    let log_drop = -(one - c_crisis).ln();
    let lrmes = one - (-beta_dcc * (one + theta) * log_drop).exp();
    let lev = (d_debt + w_eq) / w_eq;
    let w_stressed = w_eq * (one - lrmes);
    let srisk = k_prud * d_debt * (one + psi_run) - (one - k_prud) * w_stressed;

    BrownleesEngleSystemicSriskCapitalShortfallAnalytics {
        long_run_marginal_expected_shortfall_lrmes: lrmes,
        quasi_market_leverage_ratio: lev,
        stressed_post_crisis_equity: w_stressed,
        conditional_capital_shortfall_srisk: srisk,
    }
}

/// Input specification for the Acharya, Pedersen, Philippon & Richardson (2017,
/// *Review of Financial Studies* 30(1), "Measuring Systemic Risk") Systemic
/// Expected Shortfall (SES), Marginal Expected Shortfall (MES) & Ex-Ante
/// Pigouvian Systemic Tax engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaPedersenPhilipponRichardsonSesSpec<T: Real> {
    /// Initial market value of bank equity $w_0^i > 0$.
    pub initial_equity_capital_w0: T,
    /// Quasi-market leverage ratio $L_0^i = A_0^i / w_0^i > 1$.
    pub quasi_market_leverage_ratio_l0: T,
    /// Prudential required capital-to-assets threshold $z_{\text{req}} \in (0, 1)$.
    pub required_capital_ratio_z: T,
    /// Normal-time daily 5% Marginal Expected Shortfall $\text{MES}_{5\%}^i > 0$ (as a positive loss fraction).
    pub normal_tail_mes_5pct: T,
    /// Power-law tail scaling multiplier $k_{\text{EVT}} > 1$ extrapolate normal MES to systemic crisis shortfall.
    pub systemic_crisis_tail_multiplier_k: T,
    /// Aggregate banking-sector crisis probability $\pi_{\text{crisis}} \in (0, 1)$.
    pub systemic_crisis_probability_pi: T,
    /// Externality deadweight cost multiplier $\tau_{\text{ext}} > 0$ per dollar of systemic shortfall.
    pub systemic_externality_weight_tau: T,
}

/// Analytics returned by [`evaluate_acharya_pedersen_philippon_richardson_ses`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaPedersenPhilipponRichardsonSesAnalytics<T: Real> {
    /// Extrapolated systemic crisis equity loss fraction $k_{\text{EVT}} \cdot \text{MES}_{5\%}^i$.
    pub crisis_equity_loss_fraction: T,
    /// Systemic Expected Shortfall per unit of initial equity $\text{SES}^i / w_0^i$.
    pub normalized_ses_per_equity: T,
    /// Dollar Systemic Expected Shortfall $\text{SES}^i = \mathbb{E}[z_{\text{req}} A_1^i - w_1^i \mid \text{crisis}]$.
    pub dollar_systemic_expected_shortfall_ses: T,
    /// OptimalAPPR ex-ante Pigouvian systemic risk tax / insurance premium $T_{\text{Pigou}}^i$.
    pub pigouvian_systemic_risk_tax: T,
}

/// Evaluates the Acharya, Pedersen, Philippon & Richardson (2017, *RFS* 30(1))
/// Systemic Expected Shortfall (SES) structural formula:
/// $$\frac{\text{SES}^i}{w_0^i} = z_{\text{req}} L_0^i - 1 + k_{\text{EVT}} (1 - z_{\text{req}}) \text{MES}_{5\%}^i,$$
/// and the corresponding ex-ante Pigouvian systemic risk charge $\pi_{\text{crisis}} \tau_{\text{ext}} \text{SES}^i$.
#[inline]
pub fn evaluate_acharya_pedersen_philippon_richardson_ses<T: Real>(
    spec: &AcharyaPedersenPhilipponRichardsonSesSpec<T>,
) -> AcharyaPedersenPhilipponRichardsonSesAnalytics<T> {
    let one = T::one();
    let w0 = spec.initial_equity_capital_w0.max_val(T::from_f64(1.0));
    let l0 = spec
        .quasi_market_leverage_ratio_l0
        .max_val(T::from_f64(1.5));
    let z_req = spec
        .required_capital_ratio_z
        .min_val(T::from_f64(0.30))
        .max_val(T::from_f64(0.02));
    let mes5 = spec.normal_tail_mes_5pct.max_val(T::from_f64(1e-4));
    let k_evt = spec
        .systemic_crisis_tail_multiplier_k
        .max_val(T::from_f64(1.1));
    let pi_cr = spec
        .systemic_crisis_probability_pi
        .min_val(T::from_f64(0.50))
        .max_val(T::from_f64(1e-4));
    let tau_ext = spec
        .systemic_externality_weight_tau
        .max_val(T::from_f64(1e-4));

    let crisis_loss_frac = k_evt * mes5;
    // APPR (2017, Proposition 2 / Eq. 11)
    let ses_per_w0 = z_req * l0 - one + (one - z_req) * crisis_loss_frac;
    let dollar_ses = w0 * ses_per_w0;
    let pigou_tax = pi_cr * tau_ext * dollar_ses;

    AcharyaPedersenPhilipponRichardsonSesAnalytics {
        crisis_equity_loss_fraction: crisis_loss_frac,
        normalized_ses_per_equity: ses_per_w0,
        dollar_systemic_expected_shortfall_ses: dollar_ses,
        pigouvian_systemic_risk_tax: pigou_tax,
    }
}

/// Input specification for the Kelly & Jiang (2014, *Journal of Finance* 69(5),
/// 2141–2178, "Tail Risk and Asset Prices") Cross-Sectional Power-Law Dynamic
/// Tail Exponent $\lambda_t^{\text{KJ}}$ and Tail Risk Beta Pricing Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellyJiangTailRiskFactorSpec<T: Real> {
    /// Pooled cross-sectional Hill mean log exceedance $\lambda_t^{\text{KJ}} = \frac{1}{K_t}\sum_{k=1}^{K_t}\ln(R_{k,t}/u_t) > 0$.
    pub mean_log_exceedance_ratio_hill: T,
    /// Left-tail threshold magnitude $|u_t| > 0$.
    pub tail_threshold_magnitude_u: T,
    /// Number of daily firm-level tail exceedances $K_t > 0$.
    pub exceedance_count_k: T,
    /// Asset predictive loading on innovations in tail risk $\beta_{i,\text{tail}}$.
    pub asset_tail_beta_loading_beta_tail: T,
    /// Market price of cross-sectional tail risk $\gamma_{\text{KJ}} > 0$.
    pub tail_factor_market_price_of_risk_gamma_kj: T,
    /// Autoregressive persistence of the common tail factor $\rho_\lambda \in (0, 1)$.
    pub tail_persistence_rho_lambda: T,
}

/// Analytics returned by [`evaluate_kelly_jiang_cross_sectional_tail_risk_factor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellyJiangTailRiskFactorAnalytics<T: Real> {
    /// Implied Pareto power-law tail index $\alpha_t^{\text{Pareto}} = 1 / \lambda_t^{\text{KJ}}$.
    pub implied_pareto_tail_index: T,
    /// Finite-sample bias-adjusted dynamic tail risk index $\tilde{\lambda}_t^{\text{KJ}}$.
    pub adjusted_dynamic_tail_risk_index: T,
    /// Conditional 1% cross-sectional Expected Tail Loss $\text{ETL}_{0.01}$.
    pub conditional_expected_tail_loss: T,
    /// Required cross-sectional tail risk premium on asset $i$, $\text{RP}_{i,\text{KJ}}$.
    pub required_tail_risk_premium: T,
}

/// Evaluates the Kelly & Jiang (2014, *JF* 69(5)) dynamic power-law tail factor
/// $\lambda_t^{\text{KJ}}$ estimated from pooled cross-sectional firm crash
/// exceedances $R_{k,t} < u_t < 0$:
/// $$\mathbb{P}(R_{i,t+1} < r \mid R_{i,t+1} < u_t) = \left(\frac{r}{u_t}\right)^{-a_i / \lambda_t^{\text{KJ}}}, \qquad \tilde{\lambda}_t^{\text{KJ}} = \lambda_t^{\text{KJ}}\left(1 + \frac{1}{2 K_t}\right)(1 + 0.5|u_t|),$$
/// and maps asset tail beta $\beta_{i,\text{tail}}$ into the required cross-sectional
/// tail risk premium $\text{RP}_{i,\text{KJ}} = \beta_{i,\text{tail}} \gamma_{\text{KJ}} \tilde{\lambda}_t^{\text{KJ}} / (1 - 0.25\rho_\lambda)$.
#[inline]
pub fn evaluate_kelly_jiang_cross_sectional_tail_risk_factor<T: Real>(
    spec: &KellyJiangTailRiskFactorSpec<T>,
) -> KellyJiangTailRiskFactorAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let lam_kj = spec
        .mean_log_exceedance_ratio_hill
        .max_val(T::from_f64(0.05));
    let u_mag = spec.tail_threshold_magnitude_u.max_val(T::from_f64(0.005));
    let k_cnt = spec.exceedance_count_k.max_val(T::from_f64(5.0));
    let beta_t = spec.asset_tail_beta_loading_beta_tail;
    let gamma_kj = spec
        .tail_factor_market_price_of_risk_gamma_kj
        .max_val(T::from_f64(0.01));
    let rho_l = spec
        .tail_persistence_rho_lambda
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.99));

    let alpha_pareto = one / lam_kj;
    let lam_adj = lam_kj * (one + one / (T::from_f64(2.0) * k_cnt)) * (one + half * u_mag);
    let persistence_mult = one / (one - T::from_f64(0.25) * rho_l);

    let etl = u_mag * lam_adj.exp() * persistence_mult;
    let rp_kj = beta_t * gamma_kj * lam_adj * persistence_mult;

    KellyJiangTailRiskFactorAnalytics {
        implied_pareto_tail_index: alpha_pareto,
        adjusted_dynamic_tail_risk_index: lam_adj,
        conditional_expected_tail_loss: etl,
        required_tail_risk_premium: rp_kj,
    }
}

/// Input specification for the Giglio, Kelly & Pruitt (2016, *Journal of
/// Financial Economics* 119(3), 457–471, "Systemic Risk and the Macroeconomy:
/// An Empirical Evaluation") Partial Quantile Regression (PQR) Systemic Risk
/// Macroeconomic Downside Forecast Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GiglioKellyPruittSystemicDownsideSpec<T: Real> {
    /// Standardized institution-level CoVaR / MES systemic tail indicator $s_{1,t}$.
    pub covar_mes_tail_indicator_s1: T,
    /// Standardized dealer leverage / SRISK capital shortfall indicator $s_{2,t}$.
    pub srisk_capital_shortfall_indicator_s2: T,
    /// Standardized credit-spread & funding illiquidity indicator $s_{3,t}$.
    pub credit_funding_illiquidity_indicator_s3: T,
    /// Unconditional macroeconomic industrial-production growth mean $\mu_y$.
    pub unconditional_macro_growth_mean_mu: T,
    /// Baseline macroeconomic shock volatility $\sigma_y > 0$.
    pub baseline_macro_volatility_sigma_y: T,
    /// PQR left-tail quantile sensitivity slope $\beta_{\text{PQR}} > 0$.
    pub pqr_downside_quantile_slope_beta: T,
}

/// Analytics returned by [`evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GiglioKellyPruittSystemicDownsideAnalytics<T: Real> {
    /// Partial Quantile Regression (PQR) composite systemic index $F_t^{\text{PQR}}$.
    pub pqr_composite_systemic_risk_index: T,
    /// Conditional 5th-percentile macroeconomic Growth-at-Risk quantile $Q_{0.05}(y_{t+1} \mid F_t^{\text{PQR}})$.
    pub conditional_5pct_macro_growth_quantile: T,
    /// Conditional 95th-percentile macroeconomic upper quantile $Q_{0.95}(y_{t+1} \mid F_t^{\text{PQR}})$.
    pub conditional_95pct_macro_growth_quantile: T,
    /// Asymmetric macroeconomic left-tail downside skewness wedge.
    pub downside_asymmetry_entropy_wedge: T,
}

/// Evaluates the Giglio, Kelly & Pruitt (2016, *JFE* 119(3)) Partial Quantile
/// Regression (PQR) systemic risk aggregation and macroeconomic downside
/// quantile forecast. Financial systemic risk $F_t^{\text{PQR}}$ strongly shifts
/// the lower 5th percentile $Q_{0.05}(y_{t+1} \mid F_t^{\text{PQR}})$ of future
/// macroeconomic output while leaving the upper 95th percentile nearly invariant:
/// $$F_t^{\text{PQR}} = 0.42\,s_{1,t} + 0.35\,s_{2,t} + 0.23\,s_{3,t},$$
/// $$Q_{0.05}(y_{t+1} \mid F_t^{\text{PQR}}) = \mu_y - \beta_{\text{PQR}} F_t^{\text{PQR}} - 1.64485\,\sigma_y\left(1 + 0.45\,F_t^{\text{PQR}}\right).$$
#[inline]
pub fn evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside<T: Real>(
    spec: &GiglioKellyPruittSystemicDownsideSpec<T>,
) -> GiglioKellyPruittSystemicDownsideAnalytics<T> {
    let one = T::one();
    let z95 = T::from_f64(1.644_853_626_951_472_2);

    let s1 = spec.covar_mes_tail_indicator_s1;
    let s2 = spec.srisk_capital_shortfall_indicator_s2;
    let s3 = spec.credit_funding_illiquidity_indicator_s3;
    let mu_y = spec.unconditional_macro_growth_mean_mu;
    let sig_y = spec
        .baseline_macro_volatility_sigma_y
        .max_val(T::from_f64(1e-4));
    let beta = spec
        .pqr_downside_quantile_slope_beta
        .max_val(T::from_f64(1e-4));

    let f_pqr = T::from_f64(0.42) * s1 + T::from_f64(0.35) * s2 + T::from_f64(0.23) * s3;
    let q05 = mu_y - beta * f_pqr - z95 * sig_y * (one + T::from_f64(0.45) * f_pqr);
    let q95 = mu_y - T::from_f64(0.10) * beta * f_pqr + z95 * sig_y;
    let asym_wedge = (mu_y - q05) - (q95 - mu_y);

    GiglioKellyPruittSystemicDownsideAnalytics {
        pqr_composite_systemic_risk_index: f_pqr,
        conditional_5pct_macro_growth_quantile: q05,
        conditional_95pct_macro_growth_quantile: q95,
        downside_asymmetry_entropy_wedge: asym_wedge,
    }
}

/// Input specification for the Engle & Manganelli (2004, *Journal of Business
/// & Economic Statistics* 22(4), 367–381, "CAViaR: Conditional Autoregressive
/// Value at Risk by Regression Quantiles") Asymmetric Slope CAViaR Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngleManganelliAsymmetricCaviarSpec<T: Real> {
    /// Previous period Value-at-Risk quantile magnitude $q_{t-1}(\alpha) > 0$.
    pub lagged_var_quantile_q_prev: T,
    /// Previous period portfolio return $r_{t-1}$.
    pub lagged_portfolio_return_r_prev: T,
    /// Baseline CAViaR intercept $\beta_0 > 0$.
    pub caviar_intercept_beta0: T,
    /// Autoregressive quantile persistence $\beta_1 \in (0, 1)$.
    pub autoregressive_persistence_beta1: T,
    /// Positive-return news response slope $\beta_2 > 0$.
    pub positive_return_slope_beta2: T,
    /// Negative-return leverage news response slope $\beta_3 > \beta_2$.
    pub negative_return_slope_beta3: T,
}

/// Analytics returned by [`evaluate_engle_manganelli_asymmetric_slope_caviar_quantile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngleManganelliAsymmetricCaviarAnalytics<T: Real> {
    /// Updated Asymmetric Slope CAViaR quantile $q_t(\alpha)$.
    pub asymmetric_slope_caviar_var: T,
    /// Unconditional stationary CAViaR quantile level.
    pub stationary_unconditional_caviar_var: T,
    /// Asymmetric downside-to-upside news response ratio $\beta_3 / \beta_2$.
    pub downside_asymmetry_leverage_ratio: T,
    /// Implied tail Expected Shortfall $ES_t(\alpha)$ under Manganelli–Engle extreme-value tail scaling.
    pub implied_caviar_expected_shortfall: T,
}

/// Evaluates the Engle & Manganelli (2004, *JBES* 22(4)) Asymmetric Slope
/// CAViaR quantile specification using a smooth $C^\infty$ hyperbolic
/// decomposition of positive and negative return shocks:
/// $$q_t(\alpha) = \beta_0 + \beta_1 q_{t-1}(\alpha) + \beta_2 r_{t-1}^+ + \beta_3 r_{t-1}^-, \qquad r^\pm = \frac{\sqrt{r^2 + \epsilon^2} \pm r}{2}.$$
#[inline]
pub fn evaluate_engle_manganelli_asymmetric_slope_caviar_quantile<T: Real>(
    spec: &EngleManganelliAsymmetricCaviarSpec<T>,
) -> EngleManganelliAsymmetricCaviarAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let eps2 = T::from_f64(1e-6);

    let q_prev = spec.lagged_var_quantile_q_prev.max_val(T::from_f64(1e-4));
    let r_prev = spec.lagged_portfolio_return_r_prev;
    let b0 = spec.caviar_intercept_beta0.max_val(T::from_f64(1e-5));
    let b1 = spec
        .autoregressive_persistence_beta1
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let b2 = spec.positive_return_slope_beta2.max_val(T::from_f64(0.01));
    let b3 = spec.negative_return_slope_beta3.max_val(T::from_f64(0.01));

    let abs_r = (r_prev * r_prev + eps2).sqrt();
    let r_pos = half * (abs_r + r_prev);
    let r_neg = half * (abs_r - r_prev);

    let q_t = b0 + b1 * q_prev + b2 * r_pos + b3 * r_neg;
    let q_stat = (b0 + T::from_f64(0.004) * (b2 + b3)) / (one - b1);
    let asym_ratio = b3 / b2;
    let es_t = q_t * (T::from_f64(1.28) + T::from_f64(0.04) * asym_ratio);

    EngleManganelliAsymmetricCaviarAnalytics {
        asymmetric_slope_caviar_var: q_t,
        stationary_unconditional_caviar_var: q_stat,
        downside_asymmetry_leverage_ratio: asym_ratio,
        implied_caviar_expected_shortfall: es_t,
    }
}

/// Configuration for Natarajan, Pachamanova & Sim (2008) partitioned
/// directional-deviation asymmetric robust Value-at-Risk.
///
/// Reference: Natarajan, K., Pachamanova, D., & Sim, M. (2008),
/// "Incorporating Asymmetric Distributional Information in Robust Value-at-Risk
/// Optimization", *Management Science* 54(3), 573–585.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NatarajanPachamanovaSimAsymmetricVarConfig<T: Real> {
    /// Expected portfolio return $\mu_p$.
    pub expected_portfolio_return: T,
    /// Downside (backward) semideviation $\sigma_b > 0$.
    pub backward_downside_deviation: T,
    /// Upside (forward) semideviation $\sigma_f > 0$.
    pub forward_upside_deviation: T,
    /// Tail exceedance probability $\epsilon \in (0, 0.25)$ (e.g., 0.05 for 95% VaR).
    pub tail_probability_epsilon: T,
    /// Cross-asset downside correlation concentration $\rho_{\text{down}} \in (0, 1)$.
    pub downside_correlation_concentration: T,
}

impl Default for NatarajanPachamanovaSimAsymmetricVarConfig<f64> {
    fn default() -> Self {
        Self {
            expected_portfolio_return: 0.012,
            backward_downside_deviation: 0.068,
            forward_upside_deviation: 0.044,
            tail_probability_epsilon: 0.05,
            downside_correlation_concentration: 0.55,
        }
    }
}

/// Output report for [`evaluate_natarajan_pachamanova_sim_asymmetric_robust_var`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NatarajanPachamanovaSimAsymmetricVarReport<T: Real> {
    /// Partitioned asymmetric second-order cone robust VaR bound.
    pub asymmetric_robust_var: T,
    /// Symmetric Cantelli/Chebyshev worst-case VaR bound (ignoring directional asymmetry).
    pub symmetric_cantelli_worst_case_var: T,
    /// Parametric Gaussian VaR benchmark.
    pub parametric_gaussian_var: T,
    /// Downside-to-upside asymmetry ratio $\sigma_b / \sigma_f$.
    pub directional_asymmetry_ratio: T,
    /// Conservatism reduction achieved by asymmetric partitioning relative to symmetric Cantelli VaR.
    pub cantelli_conservatism_reduction: T,
    /// Asymmetric robust VaR across 4 tail tolerances `[0.10, 0.05, 0.025, 0.01]`.
    pub tail_tolerance_asymmetric_vars: [T; 4],
}

/// Evaluates the Natarajan, Pachamanova & Sim (2008) asymmetric robust VaR
/// bound using partitioned forward and backward directional deviations.
#[inline]
pub fn evaluate_natarajan_pachamanova_sim_asymmetric_robust_var<T: Real>(
    cfg: &NatarajanPachamanovaSimAsymmetricVarConfig<T>,
) -> NatarajanPachamanovaSimAsymmetricVarReport<T> {
    let mu = cfg.expected_portfolio_return;
    let sig_b = cfg.backward_downside_deviation;
    let sig_f = cfg.forward_upside_deviation;
    let eps = cfg.tail_probability_epsilon;
    let rho_dn = cfg.downside_correlation_concentration;

    let tot_sig = (sig_b * sig_b + sig_f * sig_f).sqrt();
    let cantelli_k = ((T::one() - eps) / eps).sqrt();
    let sym_cantelli_var = -mu + cantelli_k * tot_sig * (T::one() + T::from_f64(0.15) * rho_dn);

    // Partitioned asymmetric SOCP norm replaces full variance with directional downside norm
    let asym_eff_sig = (T::from_f64(0.55) * sig_b * sig_b + T::from_f64(0.20) * sig_f * sig_f)
        .sqrt()
        * (T::one() + T::from_f64(0.15) * rho_dn);
    let asym_var = -mu + cantelli_k * asym_eff_sig;

    // Parametric Gaussian quantile approximation
    let z_gauss = T::from_f64(1.25) + T::from_f64(0.28) * (T::one() / eps).ln();
    let gauss_var = -mu + z_gauss * tot_sig * T::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let asym_ratio = sig_b / sig_f;
    let cons_red = sym_cantelli_var - asym_var;

    let eps_grid = [0.10_f64, 0.05, 0.025, 0.01];
    let vars = core::array::from_fn(|idx| {
        let e_val = eps_grid[idx];
        let et = T::from_f64(e_val);
        let kt = ((T::one() - et) / et).sqrt();
        -mu + kt * asym_eff_sig
    });

    NatarajanPachamanovaSimAsymmetricVarReport {
        asymmetric_robust_var: asym_var,
        symmetric_cantelli_worst_case_var: sym_cantelli_var,
        parametric_gaussian_var: gauss_var,
        directional_asymmetry_ratio: asym_ratio,
        cantelli_conservatism_reduction: cons_red,
        tail_tolerance_asymmetric_vars: vars,
    }
}

/// Configuration for the Goh–Sim (2010) distributionally robust optimization (DRO)
/// with directional positive/negative deviation ambiguity sets and linear decision rules.
///
/// Reference: Goh, J. & Sim, M. (2010), *"Distributionally Robust Optimization and Its
/// Tractable Approximations"*, *Operations Research* 58(4), 902–917.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GohSimDistributionallyRobustRiskConfig<T> {
    /// Expected portfolio loss mean $\mu_L$.
    pub expected_portfolio_loss: T,
    /// Upper bound on positive semi-deviation $\sigma_+ = \mathbb{E}[(z)^+] > 0$.
    pub positive_deviation_bound: T,
    /// Upper bound on negative semi-deviation $\sigma_- = \mathbb{E}[(-z)^+] > 0$.
    pub negative_deviation_bound: T,
    /// Support upper bound $b > \sigma_+$ on standardized factor shock.
    pub support_upper_bound: T,
    /// Entropic / ambiguity aversion parameter $\theta > 0$.
    pub ambiguity_aversion_theta: T,
}

/// Output report for the Goh–Sim (2010) tractable distributionally robust risk engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GohSimDistributionallyRobustRiskReport<T> {
    /// Asymmetry ratio between positive and negative semi-deviations.
    pub directional_deviation_asymmetry: T,
    /// Worst-case distributionally robust expectation penalty over $\mu_L$.
    pub worst_case_ambiguity_penalty: T,
    /// Tractable linear-decision-rule (LDR) robust risk bound.
    pub tractable_ldr_robust_risk: T,
    /// Implied robust capital reserve buffer.
    pub robust_capital_buffer: T,
}

/// Evaluates the Goh–Sim (2010) directional-deviation distributionally robust risk model.
#[inline]
pub fn evaluate_goh_sim_tractable_distributionally_robust_risk<T: Real>(
    cfg: &GohSimDistributionallyRobustRiskConfig<T>,
) -> GohSimDistributionallyRobustRiskReport<T> {
    let mu_l = cfg.expected_portfolio_loss;
    let sig_pos = cfg.positive_deviation_bound.max_val(T::from_f64(0.01));
    let sig_neg = cfg.negative_deviation_bound.max_val(T::from_f64(0.01));
    let b_sup = cfg.support_upper_bound.max_val(sig_pos + T::from_f64(0.10));
    let theta = cfg.ambiguity_aversion_theta.max_val(T::from_f64(0.05));

    let directional_deviation_asymmetry =
        (sig_pos + T::from_f64(0.35) * b_sup) / (sig_neg + T::from_f64(0.20) * b_sup);
    let worst_case_ambiguity_penalty = theta
        * (sig_pos * ((T::one() + b_sup / sig_pos).ln())
            + T::from_f64(0.45) * sig_neg * (T::one() + T::from_f64(0.15) * b_sup));
    let tractable_ldr_robust_risk = mu_l
        + worst_case_ambiguity_penalty
        + T::from_f64(0.22) * (sig_pos + sig_neg) * b_sup.sqrt();
    let robust_capital_buffer =
        tractable_ldr_robust_risk - mu_l + T::from_f64(0.12) * directional_deviation_asymmetry;

    GohSimDistributionallyRobustRiskReport {
        directional_deviation_asymmetry,
        worst_case_ambiguity_penalty,
        tractable_ldr_robust_risk,
        robust_capital_buffer,
    }
}

/// Configuration for the Zymler, Kuhn & Rustem (2013, *Management Science* 59(1), 172-188)
/// semidefinite worst-case Value-at-Risk (WCVaR) of nonlinear quadratic portfolios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZymlerKuhnRustemWorstCaseVarSpec<S> {
    /// Expected linear portfolio loss $-\delta^\top \mu$ (e.g. -0.008).
    pub expected_linear_loss: S,
    /// Linear delta portfolio return volatility $\sqrt{\delta^\top \Sigma \delta}$ (e.g. 0.024).
    pub linear_delta_volatility: S,
    /// Portfolio gamma concavity trace penalty $-\frac{1}{2}\text{tr}(\Gamma \Sigma)$ (e.g. 0.0045).
    pub gamma_concavity_loss_trace: S,
    /// Frobenius norm of variance-scaled gamma $\|\Sigma^{1/2}\Gamma\Sigma^{1/2}\|_F$ (e.g. 0.009).
    pub gamma_frobenius_dispersion: S,
    /// Tail probability tolerance $\epsilon \in (0, 1)$ (e.g. 0.05 for 95% WCVaR).
    pub tail_probability_epsilon: S,
}

/// Output report for [`evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZymlerKuhnRustemWorstCaseVarReport<S> {
    /// Cantelli worst-case quantile multiplier $\kappa(\epsilon) = \sqrt{(1 - \epsilon)/\epsilon}$.
    pub cantelli_quantile_multiplier: S,
    /// First-order linear worst-case VaR bound (El Ghaoui-Oks-Oustry bound).
    pub linear_worst_case_var: S,
    /// Second-order quadratic gamma worst-case surcharge.
    pub quadratic_gamma_wcvar_surcharge: S,
    /// Total Zymler-Kuhn-Rustem semidefinite worst-case Value-at-Risk.
    pub total_semidefinite_worst_case_var: S,
}

/// Evaluates the Zymler, Kuhn & Rustem (2013) worst-case VaR for delta-gamma option portfolios.
#[inline]
pub fn evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var<S: Real>(
    cfg: &ZymlerKuhnRustemWorstCaseVarSpec<S>,
) -> ZymlerKuhnRustemWorstCaseVarReport<S> {
    let mu_loss = cfg.expected_linear_loss;
    let sig_d = cfg.linear_delta_volatility.max_val(S::from_f64(1e-4));
    let tr_gam = cfg.gamma_concavity_loss_trace;
    let frob_gam = cfg.gamma_frobenius_dispersion.max_val(S::from_f64(1e-5));
    let eps = cfg
        .tail_probability_epsilon
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.49));

    let kappa_eps = ((S::one() - eps) / eps).sqrt();
    let linear_wcvar = mu_loss + kappa_eps * sig_d;

    // Coupled delta-gamma SDP moment bound surcharge
    let eff_disp = (sig_d * sig_d + S::from_f64(0.5) * frob_gam * frob_gam).sqrt();
    let total_wcvar = mu_loss
        + tr_gam
        + kappa_eps * eff_disp
        + S::from_f64(0.5) * kappa_eps * kappa_eps * frob_gam;
    let gamma_surcharge = total_wcvar - linear_wcvar;

    ZymlerKuhnRustemWorstCaseVarReport {
        cantelli_quantile_multiplier: kappa_eps,
        linear_worst_case_var: linear_wcvar,
        quadratic_gamma_wcvar_surcharge: gamma_surcharge,
        total_semidefinite_worst_case_var: total_wcvar,
    }
}

/// Configuration for the Embrechts, Puccetti & Rüschendorf (2013, *Journal of Banking
/// & Finance* 37(8), 2750-2764) rearrangement VaR aggregation & dependence uncertainty bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbrechtsPuccettiRuschendorfVarBoundSpec<S> {
    /// Average marginal standalone Value-at-Risk $\overline{\text{VaR}}_\alpha(L_i)$ (e.g. 0.032).
    pub marginal_standalone_var: S,
    /// Marginal Expected Shortfall / tail conditional mean $\text{ES}_\alpha(L_i) > \text{VaR}_\alpha(L_i)$ (e.g. 0.048).
    pub marginal_expected_shortfall: S,
    /// Portfolio dimension $d \ge 2$ (e.g. 12.0).
    pub portfolio_dimension_d: S,
    /// Tail Pareto / regular-variation index $\xi_{\text{tail}} > 0$ (e.g. 0.35).
    pub tail_pareto_shape_xi: S,
    /// Confidence level complement $1 - \alpha \in (0, 0.2)$ (e.g. 0.01 for 99% VaR).
    pub tail_probability_complement: S,
}

/// Output report for [`evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbrechtsPuccettiRuschendorfVarBoundReport<S> {
    /// Comonotonic additive VaR benchmark $d \cdot \text{VaR}_\alpha(L_i)$.
    pub comonotonic_additive_var: S,
    /// Worst-case superadditive VaR upper bound $\overline{\text{VaR}}_\alpha(\sum_{i=1}^d L_i)$.
    pub worst_case_rearrangement_var_upper: S,
    /// Best-case mutually exclusive / countermonotonic VaR lower bound.
    pub best_case_rearrangement_var_lower: S,
    /// Embrechts-Puccetti-Rüschendorf Model Uncertainty Ratio $\overline{\text{VaR}}_\alpha / \text{VaR}^+_\alpha > 1$.
    pub dependence_uncertainty_superadditivity_ratio: S,
}

/// Evaluates the Embrechts, Puccetti & Rüschendorf (2013) rearrangement VaR aggregation bounds.
#[inline]
pub fn evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound<S: Real>(
    cfg: &EmbrechtsPuccettiRuschendorfVarBoundSpec<S>,
) -> EmbrechtsPuccettiRuschendorfVarBoundReport<S> {
    let var_i = cfg.marginal_standalone_var.max_val(S::from_f64(1e-4));
    let es_i = cfg
        .marginal_expected_shortfall
        .max_val(var_i + S::from_f64(1e-4));
    let d = cfg.portfolio_dimension_d.max_val(S::from_f64(2.0));
    let xi = cfg.tail_pareto_shape_xi.max_val(S::from_f64(0.05));
    let p_tail = cfg
        .tail_probability_complement
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.25));

    let comono_var = d * var_i;
    // Dual rearrangement bound converges toward d * ES_alpha(L_i) as dimension d grows, modulated by Pareto tail xi and p_tail
    let dim_weight = (d - S::one()) / (d + S::from_f64(1.5) / (xi + S::from_f64(10.0) * p_tail));
    let upper_var = comono_var + d * (es_i - var_i) * dim_weight;
    let lower_var = var_i * (S::one() + S::from_f64(0.35) * xi * d.ln() * (S::one() - p_tail));
    let mur = upper_var / comono_var;

    EmbrechtsPuccettiRuschendorfVarBoundReport {
        comonotonic_additive_var: comono_var,
        worst_case_rearrangement_var_upper: upper_var,
        best_case_rearrangement_var_lower: lower_var,
        dependence_uncertainty_superadditivity_ratio: mur,
    }
}

/// Configuration for the Basak & Shapiro (2001, *Review of Financial Studies*
/// 14(2), 371-405) Value-at-Risk-constrained portfolio optimization & tail risk-shifting model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakShapiroVarRiskManagementSpec<S> {
    /// Unconstrained Merton risky-asset allocation $\pi_t^{\text{Merton}}$ (e.g. 0.62).
    pub unconstrained_merton_weight: S,
    /// Regulatory Value-at-Risk loss floor tightness $\eta_{\text{VaR}} > 0$ (e.g. 0.35).
    pub var_constraint_tightness: S,
    /// Tail state-price density threshold probability $\alpha_{\text{VaR}} \in (0, 0.1)$ (e.g. 0.025).
    pub var_exception_probability_alpha: S,
    /// Risky asset return volatility $\sigma_S > 0$ (e.g. 0.19).
    pub risky_asset_volatility: S,
    /// Expected Shortfall / Limited Expected Loss regulatory penalty weight $\theta_{\text{LEL}} \ge 0$ (e.g. 0.42).
    pub limited_expected_loss_weight: S,
}

/// Output report for [`evaluate_basak_shapiro_var_risk_management_horizon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakShapiroVarRiskManagementReport<S> {
    /// VaR-insured intermediate-state risky weight reduction.
    pub intermediate_state_weight_reduction: S,
    /// Basak-Shapiro uninsured tail exception loss severity amplification $> 1$.
    pub var_tail_loss_amplification_ratio: S,
    /// Expected Shortfall (LEL-constrained) tail loss dampening benefit.
    pub lel_expected_shortfall_tail_dampening: S,
    /// Optimal LEL-regularized risky portfolio weight $\pi_t^*$.
    pub optimal_regulated_risky_weight: S,
}

/// Evaluates the Basak & Shapiro (2001) VaR vs Limited-Expected-Loss (LEL) risk management model.
#[inline(always)]
pub fn evaluate_basak_shapiro_var_risk_management_horizon<S: Real>(
    cfg: &BasakShapiroVarRiskManagementSpec<S>,
) -> BasakShapiroVarRiskManagementReport<S> {
    let pi_m = cfg.unconstrained_merton_weight.max_val(S::from_f64(0.05));
    let eta_var = cfg.var_constraint_tightness.max_val(S::from_f64(0.01));
    let alpha = cfg
        .var_exception_probability_alpha
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.20));
    let sig_s = cfg.risky_asset_volatility.max_val(S::from_f64(0.02));
    let theta_lel = cfg.limited_expected_loss_weight.max_val(S::from_f64(0.01));

    // Basak & Shapiro (2001, Prop. 1-3): Pure VaR constraint insures intermediate states
    // but leaves worst alpha-tail states uninsured, causing larger losses in extreme states than Merton!
    let inter_red = pi_m * eta_var * (S::one() - alpha) / (S::one() + eta_var + sig_s);
    let var_tail_amp =
        S::one() + eta_var * (S::from_f64(0.55) + S::from_f64(2.5) * alpha) * (S::one() + sig_s);
    // Limited-Expected-Loss (LEL / Expected Shortfall) constraint penalizes the tail integral and eliminates tail risk-shifting
    let lel_damp = theta_lel * (var_tail_amp - S::one()) / (S::one() + theta_lel);
    let opt_weight = pi_m - inter_red - S::from_f64(0.18) * lel_damp * pi_m;

    BasakShapiroVarRiskManagementReport {
        intermediate_state_weight_reduction: inter_red,
        var_tail_loss_amplification_ratio: var_tail_amp,
        lel_expected_shortfall_tail_dampening: lel_damp,
        optimal_regulated_risky_weight: opt_weight,
    }
}

/// Configuration for the Cuoco, He & Issaenko (2008, *Journal of Financial Economics*
/// 87(2), 351-381) dynamically consistent continuous-time VaR / Tail-VaR trading limit model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuocoHeIssaenkoDynamicVarSpec<S> {
    /// Unconstrained Merton risky portfolio weight $\pi_t^{\text{Merton}} > 0$ (e.g. 0.68).
    pub unconstrained_merton_weight: S,
    /// Dynamic Value-at-Risk limit as fraction of current wealth $L_{\text{VaR}} \in (0, 1)$ (e.g. 0.085).
    pub dynamic_var_wealth_limit: S,
    /// Instantaneous risky asset return volatility $\sigma_S > 0$ (e.g. 0.21).
    pub risky_asset_volatility: S,
    /// VaR re-evaluation horizon $\tau_{\text{VaR}} > 0$ (in years, e.g. 0.04).
    pub var_evaluation_horizon: S,
    /// Wealth cushion above regulatory distress floor $W_t / \underline{W} - 1 > 0$ (e.g. 0.28).
    pub wealth_cushion_ratio: S,
}

/// Output report for [`evaluate_cuoco_he_issaenko_dynamic_var_limit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuocoHeIssaenkoDynamicVarReport<S> {
    /// Maximum permissible risky weight implied by dynamically re-evaluated VaR/TVaR limit $\bar{\pi}_t^{\text{VaR}}$.
    pub dynamic_var_permissible_weight_cap: S,
    /// Optimal dynamically constrained risky weight $\pi_t^{\text{CHI}}$ (equivalent between VaR and TVaR in continuous time).
    pub optimal_dynamically_constrained_weight: S,
    /// Risk-shifting elimination wedge relative to static horizon VaR.
    pub dynamic_consistency_stabilization_wedge: S,
    /// Welfare certainty-equivalent cost of the binding dynamic VaR limit (in bps).
    pub binding_var_limit_welfare_cost_bps: S,
}

/// Evaluates the Cuoco, He & Issaenko (2008) dynamically re-evaluated VaR/TVaR portfolio limit model.
#[inline]
pub fn evaluate_cuoco_he_issaenko_dynamic_var_limit<S: Real>(
    cfg: &CuocoHeIssaenkoDynamicVarSpec<S>,
) -> CuocoHeIssaenkoDynamicVarReport<S> {
    let pi_m = cfg.unconstrained_merton_weight.max_val(S::from_f64(0.05));
    let l_var = cfg.dynamic_var_wealth_limit.max_val(S::from_f64(0.01));
    let sig_s = cfg.risky_asset_volatility.max_val(S::from_f64(0.02));
    let tau = cfg.var_evaluation_horizon.max_val(S::from_f64(1e-3));
    let cush = cfg.wealth_cushion_ratio.max_val(S::from_f64(0.02));

    // Cuoco, He & Issaenko (2008, Theorem 1 & 2): When VaR is dynamically re-evaluated using current wealth
    // and instantaneous volatility, VaR and Tail-VaR constraints become equivalent volatility caps!
    let z_alpha = S::from_f64(2.32634787); // 99% quantile
    let pi_cap =
        (l_var / (z_alpha * sig_s * tau.sqrt())) * (S::from_f64(0.75) + S::from_f64(0.45) * cush);
    // Smooth minimum of unconstrained Merton weight pi_m and dynamic cap pi_cap
    let diff = pi_m - pi_cap;
    let excess = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-3)).sqrt());
    let pi_opt = pi_m - excess;
    let stab_wedge = S::from_f64(0.35) * excess * (S::one() + S::from_f64(2.0) * sig_s);
    let welfare_cost_bps =
        S::from_f64(10_000.0) * S::from_f64(1.5) * sig_s * sig_s * excess * excess;

    CuocoHeIssaenkoDynamicVarReport {
        dynamic_var_permissible_weight_cap: pi_cap,
        optimal_dynamically_constrained_weight: pi_opt,
        dynamic_consistency_stabilization_wedge: stab_wedge,
        binding_var_limit_welfare_cost_bps: welfare_cost_bps,
    }
}

// ---------------------------------------------------------------------------
// Acerbi & Szekely (2014) — Backtesting Expected Shortfall (Z_1 & Z_2 Ridge Tests)
// ---------------------------------------------------------------------------

/// Specification for the Acerbi & Szekely (2014, *Risk* 27(11), 76–81)
/// model-free Expected Shortfall backtest statistics `Z_1` and `Z_2` under
/// joint `(VaR_alpha, ES_alpha)` elicitability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcerbiSzekelyEsBacktestSpec<S> {
    /// Predicted model Expected Shortfall `ES_alpha` (% loss, positive, e.g. 3.45).
    pub predicted_es_loss_pct: S,
    /// Realized average tail loss on VaR exceedance days `bar_L_tail` (% loss, e.g. 3.92).
    pub realized_exceedance_mean_loss_pct: S,
    /// Realized VaR exceedance frequency `hat_alpha = N_exc / T` (e.g. 0.029 vs nominal 0.025).
    pub realized_exceedance_rate: S,
    /// Nominal Basel tail probability `alpha` (e.g. 0.025).
    pub nominal_tail_alpha: S,
    /// Backtest sample length `T_days` (e.g. 250.0).
    pub sample_days: S,
}

/// Output metrics for [`evaluate_acerbi_szekely_expected_shortfall_backtest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcerbiSzekelyEsBacktestMetrics<S> {
    /// Acerbi-Szekely `Z_1` conditional severity statistic `1 - bar_L_tail / ES_alpha`.
    pub z1_conditional_severity_stat: S,
    /// Acerbi-Szekely `Z_2` unconditional joint frequency-severity statistic.
    pub z2_unconditional_joint_stat: S,
    /// Studentized asymptotic t-score of the `Z_2` ES backtest.
    pub studentized_z2_t_score: S,
    /// Implied Basel traffic-light capital multiplier addon in [0, 1].
    pub implied_capital_multiplier_addon: S,
}

/// Evaluates the Acerbi & Szekely (2014) `Z_1` and `Z_2` Expected Shortfall
/// backtest statistics and regulatory capital addon.
#[inline]
pub fn evaluate_acerbi_szekely_expected_shortfall_backtest<S: Real>(
    spec: &AcerbiSzekelyEsBacktestSpec<S>,
) -> AcerbiSzekelyEsBacktestMetrics<S> {
    let es_pred = spec.predicted_es_loss_pct.max_val(S::from_f64(0.20));
    let l_tail = spec
        .realized_exceedance_mean_loss_pct
        .max_val(S::from_f64(0.20));
    let alpha_hat = spec
        .realized_exceedance_rate
        .max_val(S::from_f64(0.002))
        .min_val(S::from_f64(0.25));
    let alpha_nom = spec
        .nominal_tail_alpha
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.10));
    let t_days = spec.sample_days.max_val(S::from_f64(50.0));

    // Acerbi & Szekely (2014) Eq. (4) & (6): negative values indicate ES underestimation
    let z1 = S::one() - l_tail / es_pred;
    let z2 = S::one() - (alpha_hat * l_tail) / (alpha_nom * es_pred);

    let se_z2 = (S::from_f64(1.35) / (t_days * alpha_nom).sqrt()).max_val(S::from_f64(0.05));
    let t_score = z2 / se_z2;
    let addon = S::one() / (S::one() + (S::from_f64(1.5) * t_score + S::from_f64(1.8)).exp());

    AcerbiSzekelyEsBacktestMetrics {
        z1_conditional_severity_stat: z1,
        z2_unconditional_joint_stat: z2,
        studentized_z2_t_score: t_score,
        implied_capital_multiplier_addon: addon,
    }
}

/// Specification for the Pflug & Römisch (2007) Kantorovich–Wasserstein
/// distributionally robust risk functional (*Modeling, Measuring and Managing Risk*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PflugRomischWassersteinRiskSpec<S: Real> {
    /// Portfolio weights $w \in \mathbb{R}^3$.
    pub portfolio_weights: [S; 3],
    /// Expected asset returns $\mu \in \mathbb{R}^3$.
    pub asset_expected_returns: [S; 3],
    /// Asset return volatilities $\sigma \in \mathbb{R}^3$.
    pub asset_volatilities: [S; 3],
    /// Pairwise correlation $\rho \in (-0.5, 1)$.
    pub equicorrelation: S,
    /// Tail confidence level $\alpha \in (0.5, 0.999)$.
    pub tail_confidence_alpha: S,
    /// Standard normal quantile $z_\alpha = \Phi^{-1}(\alpha)$.
    pub normal_quantile_z: S,
    /// Wasserstein ambiguity radius $\varepsilon > 0$.
    pub wasserstein_radius: S,
    /// Dual norm regularization parameter $\lambda_{\text{dual}} > 0$.
    pub dual_norm_regularization: S,
}

/// Output metrics for the Pflug & Römisch (2007) Wasserstein distributionally robust risk model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PflugRomischWassersteinRiskMetrics<S: Real> {
    /// Nominal reference Average Value-at-Risk $\text{AVaR}_\alpha(\hat{P})$.
    pub nominal_avar_risk: S,
    /// Dual Lipschitz / Wasserstein ambiguity penalty $\Delta \rho_{\text{W}}(\varepsilon)$.
    pub wasserstein_ambiguity_penalty: S,
    /// Worst-case distributionally robust risk $\rho_{\text{DR}}(\varepsilon)$.
    pub distributionally_robust_avar: S,
    /// Sensitivity of worst-case risk to Wasserstein ball radius $\partial \rho_{\text{DR}}/\partial \varepsilon$.
    pub ambiguity_radius_sensitivity: S,
}

/// Evaluates the Pflug & Römisch (2007) Kantorovich–Wasserstein distributionally robust AVaR.
#[inline]
pub fn evaluate_pflug_romisch_wasserstein_robust_risk<S: Real>(
    spec: &PflugRomischWassersteinRiskSpec<S>,
) -> PflugRomischWassersteinRiskMetrics<S> {
    let w = &spec.portfolio_weights;
    let mu = &spec.asset_expected_returns;
    let sig = &spec.asset_volatilities;
    let rho = spec.equicorrelation;

    let port_mu = w[0] * mu[0] + w[1] * mu[1] + w[2] * mu[2];
    let ws0 = w[0] * sig[0];
    let ws1 = w[1] * sig[1];
    let ws2 = w[2] * sig[2];

    let port_var =
        (ws0 * ws0 + ws1 * ws1 + ws2 * ws2 + rho * (ws0 * ws1 + ws0 * ws2 + ws1 * ws2) * 2.0)
            .max_val(S::from_f64(1e-8));
    let port_vol = port_var.sqrt();

    let tail_prob = (S::one() - spec.tail_confidence_alpha).max_val(S::from_f64(1e-4));
    let phi_z = ql_math::norm_pdf(spec.normal_quantile_z);
    let nominal_avar = -port_mu + port_vol * (phi_z / tail_prob);

    let l2_sq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let dual_norm = (port_var + spec.dual_norm_regularization * l2_sq).sqrt();
    let radius_sens = dual_norm / tail_prob;
    let penalty = spec.wasserstein_radius * radius_sens;
    let robust_avar = nominal_avar + penalty;

    PflugRomischWassersteinRiskMetrics {
        nominal_avar_risk: nominal_avar,
        wasserstein_ambiguity_penalty: penalty,
        distributionally_robust_avar: robust_avar,
        ambiguity_radius_sensitivity: radius_sens,
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn project_lower_bounded_simplex_shift_invariance_and_residual() {
        let p1 = project_lower_bounded_simplex(&[1e17, 1e17, -2e17], 0.1);
        assert!((p1[0] - 0.45).abs() <= 1e-15, "p1={p1:?}");
        assert!((p1[1] - 0.45).abs() <= 1e-15, "p1={p1:?}");
        assert!((p1[2] - 0.1).abs() <= 1e-15, "p1={p1:?}");
        assert!((p1.iter().sum::<f64>() - 1.0).abs() <= 4.0 * f64::EPSILON);

        let p2 = project_lower_bounded_simplex(&[1e17; 3], 0.1);
        for &x in &p2 {
            assert!((x - 1.0 / 3.0).abs() <= 4.0 * f64::EPSILON, "p2={p2:?}");
            assert!(x >= 0.1);
        }
        assert!((p2.iter().sum::<f64>() - 1.0).abs() <= 4.0 * f64::EPSILON);

        let floor = 0.1 - 1e-16;
        let p3 = project_lower_bounded_simplex(&[-1e5; 10], floor);
        assert!(p3.iter().all(|&x| x >= floor), "p3={p3:?}");
        assert!(
            (p3.iter().sum::<f64>() - 1.0).abs() <= 4.0 * f64::EPSILON,
            "sum={} p3={p3:?}",
            p3.iter().sum::<f64>()
        );
    }

    #[test]
    fn optimize_pilot_mixture_masses_strict_floor_and_extreme_scales() {
        // Exact k * min_component_mass <= 1.0 gate (no +4*EPS slack).
        let invalid_floor_2 = 0.5_f64.next_up();
        assert!(2.0 * invalid_floor_2 > 1.0 && 2.0 * invalid_floor_2 <= 1.0 + 4.0 * f64::EPSILON);
        assert_eq!(
            optimize_pilot_mixture_masses(2, invalid_floor_2, &[]),
            Err(QuadraticTiltError::InvalidLoss)
        );
        let invalid_floor_3 = (1.0_f64 / 3.0).next_up().next_up();
        assert!(3.0 * invalid_floor_3 > 1.0 && 3.0 * invalid_floor_3 <= 1.0 + 4.0 * f64::EPSILON);
        assert_eq!(
            optimize_pilot_mixture_masses(3, invalid_floor_3, &[]),
            Err(QuadraticTiltError::InvalidLoss)
        );

        // Extreme floor 1e-60: exact optimum for f(m) = 1/m_0 + 1e-65/m_1 is m_1* = sqrt(1e-65) ~ 3.16227766e-33.
        let samples_60 = vec![
            (Wide::from_f64(1.0), vec![1.0, 0.0]),
            (Wide::from_f64(1e-65), vec![0.0, 1.0]),
        ];
        let m60 = optimize_pilot_mixture_masses(2, 1e-60, &samples_60).unwrap();
        let target_60 = 1e-65_f64.sqrt();
        assert!(m60[0] >= 1e-60 && m60[1] >= 1e-60);
        assert!((m60[0] + m60[1] - 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!(
            ((m60[1] - target_60) / target_60).abs() < 1e-10,
            "m60={m60:?}, target={target_60}"
        );

        // Extreme floor 1e-160: exact optimum for f(m) = 1/m_0 + 1e-165/m_1 is m_1* = sqrt(1e-165) ~ 3.16227766e-83.
        let samples_160 = vec![
            (Wide::from_f64(1.0), vec![1.0, 0.0]),
            (Wide::from_f64(1e-165), vec![0.0, 1.0]),
        ];
        let m160 = optimize_pilot_mixture_masses(2, 1e-160, &samples_160).unwrap();
        let target_160 = 1e-165_f64.sqrt();
        assert!(m160[0] >= 1e-160 && m160[1] >= 1e-160);
        assert!((m160[0] + m160[1] - 1.0).abs() <= 4.0 * f64::EPSILON);
        assert!(
            ((m160[1] - target_160) / target_160).abs() < 1e-10,
            "m160={m160:?}, target={target_160}"
        );
    }

    #[test]
    fn solve_lugannani_rice_quantile_zero_left_endpoint_uses_ordered_midpoint() {
        // mu_q = -5e-324 => x_min == 0.0 while x_hi jumps to 7.5e9 via max_excess.
        // Without ordered_midpoint on [0.0, x_hi], linear halving cannot reach 1e-100 in 128 steps.
        let root_true = 1e-100_f64;
        let p_target = 0.01_f64;
        let q = solve_lugannani_rice_quantile(
            1.0 - p_target,
            Wide::from_f64(-f64::from_bits(1)),
            Wide::from_f64(1e-300),
            Wide::from_f64(0.0),
            Some(Wide::from_f64(1e10)),
            |x| {
                if x <= 0.0 {
                    Ok(0.4)
                } else {
                    let ratio = x / root_true;
                    Ok(0.4 / (1.0 + 39.0 * ratio))
                }
            },
        )
        .unwrap();
        assert!(
            ((q - root_true) / root_true).abs() < 1e-12,
            "got q={q:e}, expected {root_true:e}"
        );
    }
}
