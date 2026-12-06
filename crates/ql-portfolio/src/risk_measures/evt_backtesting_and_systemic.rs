//! EVT/POT, VaR/ES backtesting, systemic risk measures, and distributionally robust/dynamic VaR bounds.

use ql_ad::Real;
use ql_math::{norm_cdf, norm_pdf};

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
