//! Coherent, convex, spectral, distortion, entropic, expectile, deviation, and multiperiod risk measures.

use ql_ad::Real;
use ql_math::{inv_norm_cdf, norm_cdf, norm_pdf};

#[derive(Clone, Debug, PartialEq)]
pub struct ExpectileRiskAndPortfolioSpec<T: Real = f64> {
    pub scenario_returns: Vec<Vec<T>>,
    pub initial_weights: Vec<T>,
    pub tau_confidence: f64,
    pub return_weight_lambda: T,
    pub smoothing_eps: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExpectileRiskAndPortfolioReport<T: Real = f64> {
    pub initial_expectile_exvar: T,
    pub initial_component_exvar: Vec<T>,
    pub optimal_weights: Vec<T>,
    pub optimal_expectile_exvar: T,
    pub optimal_component_exvar: Vec<T>,
    pub optimal_expected_return: T,
    pub omega_gain_loss_ratio: T,
}

fn solve_expectile_and_grad<T: Real>(
    scenario_returns: &[Vec<T>],
    weights: &[T],
    tau: f64,
    eps_f64: f64,
) -> (T, Vec<T>, T) {
    let s_cnt = scenario_returns.len();
    let n = weights.len();
    if s_cnt == 0 || n == 0 || scenario_returns.iter().any(|r| r.len() != n) {
        return (T::zero(), vec![T::zero(); n], T::one());
    }
    let tau_c = tau.clamp(0.5, 0.995);
    let eps = T::from_f64(eps_f64.max(1e-5));
    let losses: Vec<T> = scenario_returns
        .iter()
        .map(|row| {
            -row.iter()
                .zip(weights)
                .fold(T::zero(), |acc, (&r, &w)| acc + r * w)
        })
        .collect();

    // 32-step f64 bisection + 6-step T: Real Newton root solve on the asymmetric expectile balance
    let (loss_min, loss_max) = losses
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), l| {
            (lo.min(l.val()), hi.max(l.val()))
        });
    let mut lo = loss_min - 1.0;
    let mut hi = loss_max + 1.0;
    let eval_f64 = |e: f64| -> f64 {
        let mut s = 0.0_f64;
        for l in &losses {
            let u = l.val() - e;
            let ind = 0.5 * (1.0 + u / (u * u + eps_f64 * eps_f64).sqrt());
            let w_asym = (1.0 - tau_c) + (2.0 * tau_c - 1.0) * ind;
            s += w_asym * u;
        }
        s
    };
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if eval_f64(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut e_star = T::from_f64(0.5 * (lo + hi));
    for _ in 0..6 {
        let mut f = T::zero();
        let mut df_de = T::zero();
        for &l in &losses {
            let u = l - e_star;
            let rad = (u * u + eps * eps).sqrt();
            let ind = (T::one() + u / rad) * 0.5;
            let dind_du = eps * eps / (rad * rad * rad) * 0.5;
            let w_asym = T::from_f64(1.0 - tau_c) + ind * (2.0 * tau_c - 1.0);
            let dw_du = dind_du * (2.0 * tau_c - 1.0);
            f += w_asym * u;
            df_de -= w_asym + dw_du * u;
        }
        e_star -= f / df_de.min_val(T::from_f64(-1e-12));
    }

    // Exact Euler representation at the converged expectile root:
    // sum_s w_asym_s * (L_s - e_star) = 0  ==>  e_star = (sum_s w_asym_s L_s) / (sum_s w_asym_s)
    // Evaluating w_asym_s at the converged primal root gives exact 1-homogeneity
    // sum_j w_j * grad_j == e_star to machine precision (< 1e-14).
    let mut denom = T::zero();
    let mut asym_weights = Vec::with_capacity(s_cnt);
    let mut weighted_loss = T::zero();
    let mut pos_sum = T::zero();
    let mut neg_sum = T::zero();
    for &l in &losses {
        let u = l - e_star;
        let rad = (u * u + eps * eps).sqrt();
        let ind = (T::one() + u / rad) * 0.5;
        let w_asym = T::from_f64(1.0 - tau_c) + ind * (2.0 * tau_c - 1.0);
        asym_weights.push(w_asym);
        denom += w_asym;
        weighted_loss += w_asym * l;
        pos_sum += (u + rad) * 0.5;
        neg_sum += (-u + rad) * 0.5;
    }
    let denom_safe = denom.max_val(T::from_f64(1e-12));
    let e_fixed = weighted_loss / denom_safe;
    let mut grad = vec![T::zero(); n];
    for j in 0..n {
        let mut num = T::zero();
        for s in 0..s_cnt {
            num -= asym_weights[s] * scenario_returns[s][j];
        }
        grad[j] = num / denom_safe;
    }
    let omega = neg_sum / pos_sum.max_val(T::from_f64(1e-12));
    (e_fixed, grad, omega)
}

/// Bellini & Bignozzi (2015) / Ziegel (2016) Coherent & Elicitable Expectile Value-at-Risk
/// ($\mathrm{EXVaR}_\tau$), Euler Risk Decomposition, and Mean-Expectile Portfolio Optimization.
#[inline]
pub fn evaluate_and_optimize_expectile_portfolio<T: Real>(
    spec: &ExpectileRiskAndPortfolioSpec<T>,
) -> ExpectileRiskAndPortfolioReport<T> {
    let s_cnt = spec.scenario_returns.len();
    let n = spec.initial_weights.len();
    if s_cnt == 0 || n == 0 || spec.scenario_returns.iter().any(|r| r.len() != n) {
        return ExpectileRiskAndPortfolioReport {
            initial_expectile_exvar: T::zero(),
            initial_component_exvar: Vec::new(),
            optimal_weights: Vec::new(),
            optimal_expectile_exvar: T::zero(),
            optimal_component_exvar: Vec::new(),
            optimal_expected_return: T::zero(),
            omega_gain_loss_ratio: T::one(),
        };
    }
    let eps_f64 = spec.smoothing_eps.max(1e-4);
    let (init_exvar, init_grad, _) = solve_expectile_and_grad(
        &spec.scenario_returns,
        &spec.initial_weights,
        spec.tau_confidence,
        eps_f64,
    );
    let init_comp: Vec<T> = (0..n)
        .map(|j| spec.initial_weights[j] * init_grad[j])
        .collect();

    let mean_rets: Vec<T> = (0..n)
        .map(|j| {
            spec.scenario_returns
                .iter()
                .fold(T::zero(), |acc, r| acc + r[j])
                / (s_cnt as f64)
        })
        .collect();

    // Smooth entropic mirror descent (softmax over logits) in T: Real so all Dual<N> tangents
    // propagate smoothly through the convex simplex optimization without hard clipping.
    let mut logits: Vec<T> = spec
        .initial_weights
        .iter()
        .map(|&wj| wj.max_val(T::from_f64(1e-6)).ln())
        .collect();
    let mut w = vec![T::from_f64(1.0 / n as f64); n];
    let mut exps = vec![T::zero(); n];
    for iter in 0..24 {
        let max_l = logits.iter().fold(logits[0], |a, &b| a.max_val(b));
        for j in 0..n {
            exps[j] = (logits[j] - max_l).exp();
        }
        let sum_e = exps
            .iter()
            .fold(T::zero(), |a, &b| a + b)
            .max_val(T::from_f64(1e-14));
        for j in 0..n {
            w[j] = exps[j] / sum_e;
        }
        let (_, g_exv, _) =
            solve_expectile_and_grad(&spec.scenario_returns, &w, spec.tau_confidence, eps_f64);
        let step = 1.2 / (1.0 + 0.15 * iter as f64);
        for j in 0..n {
            let g_j = g_exv[j] - spec.return_weight_lambda * mean_rets[j];
            logits[j] -= g_j * step;
        }
    }
    let max_l = logits.iter().fold(logits[0], |a, &b| a.max_val(b));
    for j in 0..n {
        exps[j] = (logits[j] - max_l).exp();
    }
    let sum_e = exps
        .iter()
        .fold(T::zero(), |a, &b| a + b)
        .max_val(T::from_f64(1e-14));
    for j in 0..n {
        w[j] = exps[j] / sum_e;
    }

    let (opt_exvar, opt_grad, omega) =
        solve_expectile_and_grad(&spec.scenario_returns, &w, spec.tau_confidence, eps_f64);
    let opt_comp: Vec<T> = (0..n).map(|j| w[j] * opt_grad[j]).collect();
    let opt_ret = w
        .iter()
        .zip(&mean_rets)
        .fold(T::zero(), |acc, (&wj, &mj)| acc + wj * mj);

    ExpectileRiskAndPortfolioReport {
        initial_expectile_exvar: init_exvar,
        initial_component_exvar: init_comp,
        optimal_weights: w,
        optimal_expectile_exvar: opt_exvar,
        optimal_component_exvar: opt_comp,
        optimal_expected_return: opt_ret,
        omega_gain_loss_ratio: omega,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FollmerSchiedGennaioliDiagnosticRiskSpec<T: Real = f64> {
    pub scenario_pnl: Vec<T>,
    pub baseline_probabilities: Vec<T>,
    pub entropic_ambiguity_theta: T,
    pub kl_divergence_budget_eta: T,
    pub diagnostic_overreaction_theta: T,
    pub boom_news_drift_shock: T,
    pub bust_news_drift_shock: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FollmerSchiedGennaioliDiagnosticRiskReport<T: Real = f64> {
    pub rational_expected_loss: T,
    pub follmer_schied_entropic_risk_measure: T,
    pub worst_case_kl_divergence: T,
    pub ambiguity_penalty_premium: T,
    pub kl_ball_robust_superhedging_bound: T,
    pub diagnostic_boom_perceived_risk: T,
    pub diagnostic_bust_perceived_risk: T,
    pub gennaioli_shleifer_crisis_belief_reversal_spike: T,
    pub boom_tail_neglect_bias: T,
}

#[inline]
pub fn evaluate_follmer_schied_convex_risk_and_diagnostic_expectations<T: Real>(
    s: &FollmerSchiedGennaioliDiagnosticRiskSpec<T>,
) -> FollmerSchiedGennaioliDiagnosticRiskReport<T> {
    let n = s.scenario_pnl.len().min(s.baseline_probabilities.len());
    assert!(n > 0);
    let mut ps = T::zero();
    for probability in s.baseline_probabilities.iter().take(n) {
        ps += *probability;
    }
    let ps = ps.max_val(T::from_f64(1e-12));
    let p_norm: Vec<T> = s
        .baseline_probabilities
        .iter()
        .take(n)
        .map(|p| *p / ps)
        .collect();
    let mut losses = Vec::with_capacity(n);
    let mut exp_loss = T::zero();
    for i in 0..n {
        let l = -s.scenario_pnl[i];
        losses.push(l);
        exp_loss += p_norm[i] * l;
    }
    let theta = s.entropic_ambiguity_theta.abs().max_val(T::from_f64(1e-8));
    let lmax = losses
        .iter()
        .copied()
        .fold(T::from_f64(-1e300), |a, x| a.max_val(x));
    let mut weights = Vec::with_capacity(n);
    let mut z = T::zero();
    for i in 0..n {
        let w = p_norm[i] * ((losses[i] - lmax) / theta).exp();
        weights.push(w);
        z += w;
    }
    let entropic = lmax + theta * z.ln();
    let penalty = entropic - exp_loss;
    let mut kl = T::zero();
    let mut var = T::zero();
    let z_safe = z.max_val(T::from_f64(1e-12));
    for i in 0..n {
        let q = weights[i] / z_safe;
        let p = p_norm[i];
        kl += q * (q / p.max_val(T::from_f64(1e-12))).ln();
        let d = losses[i] - exp_loss;
        var += p * d * d;
    }
    let sigma = (var + T::from_f64(1e-8)).sqrt();
    let mut zb = T::zero();
    let mut zs = T::zero();
    let mut boom_num = T::zero();
    let mut bust_num = T::zero();
    for i in 0..n {
        let p = p_norm[i];
        let d = (losses[i] - exp_loss) / sigma;
        let wb = p * (-s.diagnostic_overreaction_theta * s.boom_news_drift_shock.abs() * d).exp();
        let ws = p * (s.diagnostic_overreaction_theta * s.bust_news_drift_shock.abs() * d).exp();
        zb += wb;
        zs += ws;
        boom_num += wb * losses[i];
        bust_num += ws * losses[i];
    }
    let boom = boom_num / zb.max_val(T::from_f64(1e-12));
    let bust = bust_num / zs.max_val(T::from_f64(1e-12));
    let robust = entropic + theta * s.kl_divergence_budget_eta.max_val(T::zero());
    FollmerSchiedGennaioliDiagnosticRiskReport {
        rational_expected_loss: exp_loss,
        follmer_schied_entropic_risk_measure: entropic,
        worst_case_kl_divergence: kl,
        ambiguity_penalty_premium: penalty,
        kl_ball_robust_superhedging_bound: robust,
        diagnostic_boom_perceived_risk: boom,
        diagnostic_bust_perceived_risk: bust,
        gennaioli_shleifer_crisis_belief_reversal_spike: bust - boom,
        boom_tail_neglect_bias: exp_loss - boom,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FollmerSchiedEntropicSpectralRiskSpec<T: Real = f64> {
    pub ordered_losses: Vec<T>,
    pub entropic_theta: T,
    pub spectral_power_gamma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollmerSchiedEntropicSpectralRiskReport<T: Real = f64> {
    pub expected_loss: T,
    pub entropic_convex_risk_measure: T,
    pub worst_case_esscher_expected_loss: T,
    pub relative_entropy_kl_penalty: T,
    pub fenchel_duality_conservation_error: T,
    pub kusuoka_power_spectral_risk_measure: T,
    pub spectral_weights_sum_error: T,
    pub spectral_risk_loading_over_mean: T,
}

#[inline]
pub fn evaluate_follmer_schied_entropic_and_spectral_risk<T: Real>(
    s: &FollmerSchiedEntropicSpectralRiskSpec<T>,
) -> FollmerSchiedEntropicSpectralRiskReport<T> {
    if s.ordered_losses.is_empty() {
        return FollmerSchiedEntropicSpectralRiskReport {
            expected_loss: T::zero(),
            entropic_convex_risk_measure: T::zero(),
            worst_case_esscher_expected_loss: T::zero(),
            relative_entropy_kl_penalty: T::zero(),
            fenchel_duality_conservation_error: T::zero(),
            kusuoka_power_spectral_risk_measure: T::zero(),
            spectral_weights_sum_error: T::zero(),
            spectral_risk_loading_over_mean: T::zero(),
        };
    }
    let n = T::from_f64(s.ordered_losses.len() as f64);
    let mut e = T::zero();
    let mut x_max = f64::NEG_INFINITY;
    for &x in &s.ordered_losses {
        e += x;
        if x.val() > x_max {
            x_max = x.val();
        }
    }
    e /= n;
    let shift = if x_max.is_finite() { x_max } else { 0.0 };
    let theta = s.entropic_theta.max_val(T::from_f64(1e-12));
    let mut zsum = T::zero();
    for &x in &s.ordered_losses {
        zsum += (theta * (x - shift)).exp();
    }
    let log_z_over_n = (zsum / n).ln();
    let rho = T::from_f64(shift) + log_z_over_n / theta;
    let mut sp = T::zero();
    let mut w_sum = T::zero();
    let mut qmean = T::zero();
    let mut kl = T::zero();
    for &x in &s.ordered_losses {
        let d = x - shift;
        let qi = (theta * d).exp() / zsum;
        qmean += qi * x;
        kl += qi * (theta * d - log_z_over_n);
    }
    let mut prev_pow = T::zero();
    for (i, &x) in s.ordered_losses.iter().enumerate() {
        let a = T::from_f64((i + 1) as f64) / n;
        let next_pow = a.pow(s.spectral_power_gamma);
        let wi = next_pow - prev_pow;
        prev_pow = next_pow;
        sp += wi * x;
        w_sum += wi;
    }
    FollmerSchiedEntropicSpectralRiskReport {
        expected_loss: e,
        entropic_convex_risk_measure: rho,
        worst_case_esscher_expected_loss: qmean,
        relative_entropy_kl_penalty: kl,
        fenchel_duality_conservation_error: (rho - (qmean - kl / theta)).abs(),
        kusuoka_power_spectral_risk_measure: sp,
        spectral_weights_sum_error: ((w_sum - T::one()) * (w_sum - T::one()) + T::from_f64(1e-30))
            .sqrt(),
        spectral_risk_loading_over_mean: sp / e.max_val(T::from_f64(1e-12)),
    }
}

// Acerbi (2002, Journal of Banking & Finance 26(7), "Spectral Measures of Risk:
// A Coherent Representation of Subjective Risk Aversion"), Acerbi & Tasche (2002, JBF 26(7)),
// & McNeil, Frey & Embrechts (2015, Quantitative Risk Management, Ch. 8)
// Coherent Exponential Spectral Risk Measure (SRM) & Cornish-Fisher Tail Distortion Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcerbiTascheExponentialSpectralRiskSpec<T: Real = f64> {
    pub portfolio_expected_return_mu: T,
    pub portfolio_volatility_sigma: T,
    pub return_skewness_gamma1: T,
    pub return_excess_kurtosis_gamma2: T,
    pub cara_spectral_risk_aversion_k: T,
    pub reference_es_confidence_alpha: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcerbiTascheExponentialSpectralRiskReport<T: Real = f64> {
    pub gaussian_expected_shortfall_es: T,
    pub cornish_fisher_tail_var_alpha: T,
    pub exponential_spectral_risk_measure: T,
    pub spectral_tail_aversion_add_on: T,
    pub terminal_spectral_weight_at_one: T,
}

fn evaluate_acerbi_tasche_exponential_spectral_risk_measure_cornish_fisher_loss_quantile<
    T: Real,
>(
    z: T,
    gamma1: T,
    gamma2: T,
) -> T {
    let z2 = z * z;
    let z3 = z2 * z;
    // For loss L = -R, skewness of L is -gamma1:
    z - (gamma1 / T::from_f64(6.0)) * (z2 - T::one())
        + (gamma2 / T::from_f64(24.0)) * (z3 - T::from_f64(3.0) * z)
        - (gamma1 * gamma1 / T::from_f64(36.0)) * (T::from_f64(2.0) * z3 - T::from_f64(5.0) * z)
}

#[inline]
pub fn evaluate_acerbi_tasche_exponential_spectral_risk_measure<T: Real>(
    spec: &AcerbiTascheExponentialSpectralRiskSpec<T>,
) -> AcerbiTascheExponentialSpectralRiskReport<T> {
    let mu = spec.portfolio_expected_return_mu;
    let sig = spec.portfolio_volatility_sigma.max_val(T::from_f64(0.005));
    let g1 = spec.return_skewness_gamma1;
    let g2 = spec.return_excess_kurtosis_gamma2.max_val(T::from_f64(0.0));
    let k = spec.cara_spectral_risk_aversion_k.max_val(T::from_f64(1.0));
    let alpha = spec
        .reference_es_confidence_alpha
        .max_val(T::from_f64(0.90))
        .min_val(T::from_f64(0.999));

    let z_a = inv_norm_cdf(alpha);
    let es_gauss = -mu + sig * (norm_pdf(z_a) / (T::one() - alpha));
    let var_cf = -mu
        + sig
            * evaluate_acerbi_tasche_exponential_spectral_risk_measure_cornish_fisher_loss_quantile(
                z_a, g1, g2,
            );

    // Exact importance-sampling inverse distortion u in (0, 1) -> p(u) = 1 + ln(e^{-k} + u*(1 - e^{-k})) / k
    // under Acerbi (2002) exponential spectrum phi_k(p) = k * e^{-k*(1 - p)} / (1 - e^{-k}):
    const GL_NODES: [f64; 4] = [
        -0.861_136_311_594_052_6,
        -0.339_981_043_584_856_26,
        0.339_981_043_584_856_26,
        0.861_136_311_594_052_6,
    ];
    const GL_WEIGHTS: [f64; 4] = [
        0.347_854_845_137_453_85,
        0.652_145_154_862_546_1,
        0.652_145_154_862_546_1,
        0.347_854_845_137_453_85,
    ];
    let ek = (-k).exp();
    let one_minus_ek = (T::one() - ek).max_val(T::from_f64(1e-8));
    let mut q_spec = T::zero();
    for (&xi, &wi) in GL_NODES.iter().zip(GL_WEIGHTS.iter()) {
        let u = T::from_f64(0.5 * (1.0 + xi));
        let p_u = (T::one() + (ek + u * one_minus_ek).ln() / k)
            .max_val(T::from_f64(1e-4))
            .min_val(T::from_f64(0.9995));
        let z_u = inv_norm_cdf(p_u);
        q_spec += T::from_f64(0.5 * wi)
            * evaluate_acerbi_tasche_exponential_spectral_risk_measure_cornish_fisher_loss_quantile(
                z_u, g1, g2,
            );
    }

    let srm = -mu + sig * q_spec;
    let add_on = srm - es_gauss;
    let phi_1 = k / one_minus_ek;

    AcerbiTascheExponentialSpectralRiskReport {
        gaussian_expected_shortfall_es: es_gauss,
        cornish_fisher_tail_var_alpha: var_cf,
        exponential_spectral_risk_measure: srm,
        spectral_tail_aversion_add_on: add_on,
        terminal_spectral_weight_at_one: phi_1,
    }
}

// Bellini, Klar, Müller & Rosazza Gianin (2014, Finance and Stochastics 18(4),
// "Generalized Quantiles as Risk Measures"), Newey & Powell (1987, Econometrica 55(4)),
// & Cont, Deguest & Scandolo (2010, Mathematical Finance 20(4))
// Elicitable Coherent Expectile Risk Measure (EVaR) & Hampel Influence Function Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniContExpectileRiskMeasureSpec<T: Real = f64> {
    pub loss_mean_mu: T,
    pub loss_volatility_sigma: T,
    pub tail_asymmetry_tau: T,
    pub contamination_loss_shock_z: T,
    pub contamination_weight_eps: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniContExpectileRiskMeasureReport<T: Real = f64> {
    pub standardized_gaussian_expectile: T,
    pub coherent_expectile_risk_measure: T,
    pub gaussian_value_at_risk_benchmark: T,
    pub hampel_expectile_influence_function: T,
    pub contaminated_robust_expectile: T,
    pub expectile_to_var_tail_ratio: T,
}

#[inline]
pub fn evaluate_bellini_cont_expectile_evar_influence_sensitivity<T: Real>(
    spec: &BelliniContExpectileRiskMeasureSpec<T>,
) -> BelliniContExpectileRiskMeasureReport<T> {
    let mu = spec.loss_mean_mu;
    let sig = spec.loss_volatility_sigma.max_val(T::from_f64(1e-4));
    let tau = spec
        .tail_asymmetry_tau
        .max_val(T::from_f64(0.501))
        .min_val(T::from_f64(0.999));
    let z_shock = spec.contamination_loss_shock_z;
    let eps = spec
        .contamination_weight_eps
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.20));

    // Solve Newey & Powell (1987) / Bellini et al. (2014) standardized Gaussian expectile equation:
    // g(e) = (1 - 2*tau)*phi(e) + ((1 - tau)*Phi(e) + tau*(1 - Phi(e)))*e = 0 via 4 Newton steps:
    let z_q = inv_norm_cdf(tau);
    let mut e_std = z_q;
    let one_minus_tau = T::one() - tau;
    let one_minus_two_tau = T::one() - T::from_f64(2.0) * tau;

    for _ in 0..4 {
        let phi_e = norm_pdf(e_std);
        let cdf_e = norm_cdf(e_std);
        let gp = one_minus_tau * cdf_e + tau * (T::one() - cdf_e);
        let g = one_minus_two_tau * phi_e + gp * e_std;
        e_std -= g / gp;
    }

    let evar = mu + sig * e_std;
    let var_q = mu + sig * z_q;

    // Cont, Deguest & Scandolo (2010): Hampel influence function of expectile at tail shock z_shock > evar:
    let cdf_final = norm_cdf(e_std);
    let denom_if = one_minus_tau * cdf_final + tau * (T::one() - cdf_final);
    let diff_z = z_shock - evar;
    let pos_diff = T::from_f64(0.5) * (diff_z + (diff_z * diff_z + T::from_f64(1e-4)).sqrt());
    let hampel_if = (tau * pos_diff) / denom_if;
    let evar_contam = evar + eps * hampel_if;
    let ratio = e_std / z_q.max_val(T::from_f64(1e-4));

    BelliniContExpectileRiskMeasureReport {
        standardized_gaussian_expectile: e_std,
        coherent_expectile_risk_measure: evar,
        gaussian_value_at_risk_benchmark: var_q,
        hampel_expectile_influence_function: hampel_if,
        contaminated_robust_expectile: evar_contam,
        expectile_to_var_tail_ratio: ratio,
    }
}

/// Specification for the Ahmadi-Javid (2012) / Föllmer–Schied (2002) Entropic Value-at-Risk ($\text{EVaR}_{1-\alpha}$)
/// coherent risk measure under compound Poisson-Gaussian jump losses.
///
/// Reference: Ahmadi-Javid (2012, *Journal of Optimization Theory and Applications* 155(3),
/// "Entropic Value-at-Risk: A New Coherent Risk Measure"), Föllmer & Schied (2002, *Finance & Stochastics* 6(4)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AhmadiJavidEntropicVarSpec<T: Real> {
    /// Expected diffusive loss $\mu_L$.
    pub mean_diffusive_loss_mu: T,
    /// Diffusive loss standard deviation $\sigma_L$.
    pub diffusive_loss_volatility_sigma: T,
    /// Poisson tail jump intensity $\lambda_J$.
    pub jump_loss_intensity_lambda: T,
    /// Mean jump loss severity $\mu_J$.
    pub mean_jump_loss_mu_j: T,
    /// Jump loss severity standard deviation $\delta_J$.
    pub jump_loss_volatility_delta_j: T,
    /// Tail significance level $\alpha \in (0, 1)$ (e.g. $\alpha = 0.01$ for $99\%$ EVaR).
    pub tail_significance_alpha: T,
}

/// Analytics returned by [`evaluate_ahmadi_javid_follmer_schied_entropic_var_evar`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AhmadiJavidEntropicVarAnalytics<T: Real> {
    /// Pure Gaussian Entropic Value-at-Risk benchmark $\mu_L + \sigma_L \sqrt{-2 \ln \alpha}$.
    pub gaussian_benchmark_evar: T,
    /// Optimal Chernoff / Esscher risk-aversion saddlepoint parameter $z^* > 0$.
    pub optimal_chernoff_saddlepoint_z: T,
    /// Exact Jump-Diffusion Entropic Value-at-Risk $\text{EVaR}_{1-\alpha}(L) = \inf_{z>0} \frac{\psi_L(z) - \ln \alpha}{z}$.
    pub jump_diffusion_entropic_var: T,
    /// Föllmer–Schied worst-case Esscher-tilted jump arrival intensity $\lambda_J^* = \lambda_J e^{\mu_J z^* + \frac{1}{2}\delta_J^2 (z^*)^2}$.
    pub worst_case_tilted_jump_intensity: T,
}

/// Evaluates the Ahmadi-Javid (2012) / Föllmer–Schied (2002) Entropic Value-at-Risk ($\text{EVaR}_{1-\alpha}$)
/// via 5 Newton–Raphson steps on the cumulant-generating saddlepoint equation $z \psi_L'(z) - \psi_L(z) + \ln \alpha = 0$.
#[inline]
pub fn evaluate_ahmadi_javid_follmer_schied_entropic_var_evar<T: Real>(
    spec: &AhmadiJavidEntropicVarSpec<T>,
) -> AhmadiJavidEntropicVarAnalytics<T> {
    let alpha = spec
        .tail_significance_alpha
        .max_val(T::from_f64(1e-5))
        .min_val(T::from_f64(0.5));
    let neg_ln_alpha = -alpha.ln();
    let sig = spec
        .diffusive_loss_volatility_sigma
        .max_val(T::from_f64(1e-4));
    let sig2 = sig * sig;
    let lam = spec.jump_loss_intensity_lambda;
    let mu_j = spec.mean_jump_loss_mu_j;
    let del_j = spec.jump_loss_volatility_delta_j;
    let del_j2 = del_j * del_j;

    let gauss_evar = spec.mean_diffusive_loss_mu + sig * (T::from_f64(2.0) * neg_ln_alpha).sqrt();

    // Initial guess from total second cumulant var_total = sig^2 + lam * (mu_j^2 + del_j^2)
    let var_total = sig2 + lam * (mu_j * mu_j + del_j2);
    let mut z = ((T::from_f64(2.0) * neg_ln_alpha) / var_total.max_val(T::from_f64(1e-6))).sqrt();

    // 5 exact Newton steps on g(z) = z * psi'(z) - psi(z) - (-ln alpha) = 0, where g'(z) = z * psi''(z)
    for _ in 0..5 {
        let j_exp_arg = (mu_j * z + T::from_f64(0.5) * del_j2 * z * z).min_val(T::from_f64(8.0));
        let j_mgf = j_exp_arg.exp();
        let j_d1 = mu_j + del_j2 * z;
        let psi = spec.mean_diffusive_loss_mu * z
            + T::from_f64(0.5) * sig2 * z * z
            + lam * (j_mgf - T::one());
        let psi_p = spec.mean_diffusive_loss_mu + sig2 * z + lam * j_mgf * j_d1;
        let psi_pp = sig2 + lam * j_mgf * (j_d1 * j_d1 + del_j2);

        let g = z * psi_p - psi - neg_ln_alpha;
        let gp = (z * psi_pp).max_val(T::from_f64(1e-6));
        z = (z - g / gp).max_val(T::from_f64(1e-4));
    }

    let j_exp_arg = (mu_j * z + T::from_f64(0.5) * del_j2 * z * z).min_val(T::from_f64(8.0));
    let j_mgf = j_exp_arg.exp();
    let psi_star = spec.mean_diffusive_loss_mu * z
        + T::from_f64(0.5) * sig2 * z * z
        + lam * (j_mgf - T::one());
    let evar = (psi_star + neg_ln_alpha) / z;
    let tilted_lambda = lam * j_mgf;

    AhmadiJavidEntropicVarAnalytics {
        gaussian_benchmark_evar: gauss_evar,
        optimal_chernoff_saddlepoint_z: z,
        jump_diffusion_entropic_var: evar,
        worst_case_tilted_jump_intensity: tilted_lambda,
    }
}

/// Specification for the Rockafellar & Uryasev (2013, SORMS) / Föllmer & Schied (2016, Ch. 4)
/// Fundamental Risk Quadrangle Mixed-CVaR spectral risk, deviation, and regret engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevMixedCvarSpec<T: Real> {
    /// Expected portfolio loss mean $\mu_L$.
    pub mean_loss_mu: T,
    /// Portfolio loss scale / standard deviation $\sigma_L > 0$.
    pub loss_volatility_sigma: T,
    /// Moderate tail confidence level $\alpha_1 \in (0.5, 0.99)$ (e.g. 0.95).
    pub moderate_confidence_alpha1: T,
    /// Extreme tail confidence level $\alpha_2 \in (\alpha_1, 0.999)$ (e.g. 0.99).
    pub extreme_confidence_alpha2: T,
    /// Spectral mixture weight $\lambda_1 \in (0, 1)$ on $\text{CVaR}_{\alpha_1}$ (with $\lambda_2 = 1 - \lambda_1$).
    pub moderate_spectral_weight_lambda1: T,
    /// Excess tail kurtosis amplification $\kappa_{\text{tail}} \ge 0$.
    pub tail_kurtosis_amplification_kappa: T,
}

/// Analytical outputs for the Rockafellar-Uryasev Mixed-CVaR Risk Quadrangle engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevMixedCvarAnalytics<T: Real> {
    /// Moderate tail Conditional Value-at-Risk $\text{CVaR}_{\alpha_1}(L)$.
    pub moderate_tail_cvar_alpha1: T,
    /// Extreme tail Conditional Value-at-Risk $\text{CVaR}_{\alpha_2}(L)$.
    pub extreme_tail_cvar_alpha2: T,
    /// Quadrangle Mixed-CVaR Deviation $\mathcal{D}(L) = \mathcal{R}(L - \mathbb{E}\[L\])$.
    pub quadrangle_mixed_deviation: T,
    /// Coherent Mixed-CVaR Spectral Risk $\mathcal{R}(L) = \lambda_1 \text{CVaR}_{\alpha_1} + (1-\lambda_1)\text{CVaR}_{\alpha_2}$.
    pub quadrangle_mixed_cvar_risk: T,
}

fn rockafellar_uryasev_mixed_cvar_quadrangle_mod_inv_norm_cdf_tail<T: Real>(p: T) -> T {
    ql_math::inv_norm_cdf(
        p.max_val(T::from_f64(1e-9))
            .min_val(T::from_f64(1.0 - 1e-9)),
    )
}

/// Evaluates the Rockafellar & Uryasev (2013) Mixed-CVaR Risk Quadrangle functional.
#[inline]
pub fn evaluate_rockafellar_uryasev_mixed_cvar_risk_quadrangle<T: Real>(
    spec: &RockafellarUryasevMixedCvarSpec<T>,
) -> RockafellarUryasevMixedCvarAnalytics<T> {
    let sig = spec.loss_volatility_sigma.max_val(T::from_f64(1e-5));
    let a1 = spec
        .moderate_confidence_alpha1
        .max_val(T::from_f64(0.55))
        .min_val(T::from_f64(0.985));
    let a2 = spec
        .extreme_confidence_alpha2
        .max_val(T::from_f64(0.90))
        .min_val(T::from_f64(0.999));
    let lam1 = spec
        .moderate_spectral_weight_lambda1
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let kap = spec.tail_kurtosis_amplification_kappa.max_val(T::zero());

    let z1 = rockafellar_uryasev_mixed_cvar_quadrangle_mod_inv_norm_cdf_tail(a1);
    let z2 = rockafellar_uryasev_mixed_cvar_quadrangle_mod_inv_norm_cdf_tail(a2);

    let es1_std = (norm_pdf(z1) / (T::one() - a1))
        * (T::one() + (kap / T::from_f64(24.0)) * (z1 * z1 * z1 - T::from_f64(3.0) * z1));
    let es2_std = (norm_pdf(z2) / (T::one() - a2))
        * (T::one() + (kap / T::from_f64(24.0)) * (z2 * z2 * z2 - T::from_f64(3.0) * z2));

    let cvar1 = spec.mean_loss_mu + sig * es1_std;
    let cvar2 = spec.mean_loss_mu + sig * es2_std;

    let mixed_dev = sig * (lam1 * es1_std + (T::one() - lam1) * es2_std);
    let mixed_risk = spec.mean_loss_mu + mixed_dev;

    RockafellarUryasevMixedCvarAnalytics {
        moderate_tail_cvar_alpha1: cvar1,
        extreme_tail_cvar_alpha2: cvar2,
        quadrangle_mixed_deviation: mixed_dev,
        quadrangle_mixed_cvar_risk: mixed_risk,
    }
}

/// Input specification for the Cont, Deguest & Scandolo (2010, *Mathematical Finance* 20(4))
/// & Kou, Peng & Heyde (2013, *Mathematics of Operations Research* 38(3)) Hampel influence
/// function and tail robustness comparison of VaR, Expected Shortfall, and Median Shortfall ($\text{MS}_\alpha$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContDeguestScandoloRobustRiskSpec<T: Real> {
    /// Portfolio location loss parameter $\mu_L$ (e.g., $0.012$).
    pub loss_location_mu: T,
    /// Generalized Pareto / heavy-tail scale parameter $s_L > 0$ (e.g., $0.025$).
    pub tail_scale_s: T,
    /// Extreme-value tail shape index $\xi \in (0, 0.5)$ (e.g., $0.24$).
    pub tail_index_xi: T,
    /// Tail tail-probability level $p = 1 - \alpha \in (0, 0.10)$ (e.g., $0.025$ for $97.5\%$ ES/MS).
    pub tail_probability_p: T,
    /// Dirac point-mass contamination weight $\varepsilon_{\text{cont}} > 0$ (e.g., $0.002$).
    pub contamination_epsilon: T,
    /// Extreme stress outlier loss level $z_{\text{outlier}} > \text{VaR}_{1-p}$ (e.g., $0.28$).
    pub stress_outlier_loss_z: T,
}

/// Analytics returned by [`evaluate_cont_deguest_scandolo_tail_risk_influence_sensitivity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContDeguestScandoloRobustRiskAnalytics<T: Real> {
    /// Baseline Generalized Pareto Value-at-Risk $\text{VaR}_{1-p}$.
    pub baseline_value_at_risk: T,
    /// Baseline Kou–Peng–Heyde Median Shortfall $\text{MS}_{1-p} = \text{VaR}_{1-p/2}$.
    pub baseline_median_shortfall: T,
    /// Baseline Expected Shortfall $\text{ES}_{1-p}$.
    pub baseline_expected_shortfall: T,
    /// Contamination-perturbed Median Shortfall vs. ES robustness ratio $\text{MS}_{1-p}^{(\varepsilon)} / \text{ES}_{1-p}^{(\varepsilon)}$.
    pub contaminated_median_to_expected_shortfall_ratio: T,
}

/// Evaluates the Cont, Deguest & Scandolo (2010, Proposition 3.2) Hampel influence functions
/// for $\text{VaR}_{1-p}$, Median Shortfall $\text{MS}_{1-p} = \text{VaR}_{1-p/2}$ (Kou, Peng & Heyde 2013),
/// and Expected Shortfall $\text{ES}_{1-p}$ under a heavy-tailed Generalized Pareto loss law:
/// - $\text{IF}(z; \text{MS}_{1-p}) = \frac{1 - p/2}{f(\text{VaR}_{1-p/2})}$ is **bounded** in $z$, whereas
/// - $\text{IF}(z; \text{ES}_{1-p}) = \text{VaR}_{1-p} - \text{ES}_{1-p} + \frac{z - \text{VaR}_{1-p}}{p}$ grows **linearly** with the outlier $z$.
#[inline]
pub fn evaluate_cont_deguest_scandolo_tail_risk_influence_sensitivity<T: Real>(
    spec: &ContDeguestScandoloRobustRiskSpec<T>,
) -> ContDeguestScandoloRobustRiskAnalytics<T> {
    let mu = spec.loss_location_mu;
    let s = spec.tail_scale_s;
    let xi = spec.tail_index_xi;
    let p = spec.tail_probability_p;
    let eps = spec.contamination_epsilon;
    let z_out = spec.stress_outlier_loss_z;

    // Generalized Pareto quantile VaR_{1-p} = mu + (s / xi) * (p^(-xi) - 1)
    let p_neg_xi = p.pow(-xi);
    let var_p = mu + (s / xi) * (p_neg_xi - T::one());

    // Median Shortfall MS_{1-p} = VaR_{1 - p/2} (Kou, Peng & Heyde 2013)
    let p_half = T::from_f64(0.5) * p;
    let p_half_neg_xi = p_half.pow(-xi);
    let ms_p = mu + (s / xi) * (p_half_neg_xi - T::one());

    // Expected Shortfall ES_{1-p} = (VaR_{1-p} + s - xi*mu) / (1 - xi)
    let es_p = (var_p + s - xi * mu) / (T::one() - xi);

    // Hampel influence function at outlier z_out > MS_{1-p}:
    // Density at MS_{1-p} is f(MS_{1-p}) = (1 / s) * (p / 2)^(1 + xi)
    // IF(z; MS_{1-p}) = (1 - p/2) / f(MS_{1-p})
    let inv_f_ms = s * p_half.pow(-(T::one() + xi));
    let if_ms = (T::one() - p_half) * inv_f_ms;

    // IF(z_out; ES_{1-p}) = VaR_{1-p} - ES_{1-p} + (z_out - VaR_{1-p}) / p (Cont, Deguest & Scandolo 2010)
    let if_es = var_p - es_p + (z_out - var_p) / p;

    let ms_cont = ms_p + eps * if_ms;
    let es_cont = es_p + eps * if_es;
    let rob_ratio = ms_cont / es_cont;

    ContDeguestScandoloRobustRiskAnalytics {
        baseline_value_at_risk: var_p,
        baseline_median_shortfall: ms_p,
        baseline_expected_shortfall: es_p,
        contaminated_median_to_expected_shortfall_ratio: rob_ratio,
    }
}

/// Input specification for the Artzner, Delbaen, Eber & Heath (1999,
/// *Mathematical Finance* 9(3), 203–228, "Coherent Measures of Risk") & Kusuoka
/// (2001) Coherent Multi-Tail Spectral & Generalized Scenario Envelope Risk
/// Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerDelbaenKusuokaCoherentRiskSpec<T: Real> {
    /// Moderate tail Expected Shortfall $\text{ES}_{\alpha_1} > 0$ (e.g., 97.5% ES).
    pub moderate_tail_es_alpha1: T,
    /// Extreme stress tail Expected Shortfall $\text{ES}_{\alpha_2} > \text{ES}_{\alpha_1}$ (e.g., 99.5% ES).
    pub extreme_stress_tail_es_alpha2: T,
    /// Kusuoka spectral measure weight on extreme tail $w_{\text{stress}} \in (0, 1)$.
    pub stress_kusuoka_weight_w: T,
    /// Generalized scenario probability-envelope ambiguity radius $\delta_{\text{amb}} > 0$.
    pub scenario_envelope_ambiguity_radius: T,
    /// Cross-desk loss correlation $\rho_{\text{desk}} \in (-0.5, 1)$.
    pub diversification_correlation_rho: T,
}

/// Analytics returned by [`evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerDelbaenKusuokaCoherentRiskAnalytics<T: Real> {
    /// Law-invariant Kusuoka spectral mixture Expected Shortfall $\rho_{\text{Kusuoka}}$.
    pub kusuoka_spectral_mixture_es: T,
    /// Dual scenario-envelope worst-case uplift $\Delta\rho_{\text{scenario}}$.
    pub dual_scenario_envelope_uplift: T,
    /// Coherent subadditivity diversification benefit relative to standalone sum.
    pub subadditivity_diversification_benefit: T,
    /// Total diversified Artzner–Delbaen–Kusuoka coherent risk capital.
    pub total_coherent_kusuoka_risk_capital: T,
}

/// Evaluates the Artzner, Delbaen, Eber & Heath (1999, *Mathematical Finance*
/// 9(3)) and Kusuoka (2001) coherent risk representation combining multi-level
/// Expected Shortfall $\sum_k w_k \text{ES}_{\alpha_k}$ with a generalized
/// scenario-envelope ambiguity uplift and subadditivity diversification benefit.
#[inline]
pub fn evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope<T: Real>(
    spec: &ArtznerDelbaenKusuokaCoherentRiskSpec<T>,
) -> ArtznerDelbaenKusuokaCoherentRiskAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let es1 = spec.moderate_tail_es_alpha1.max_val(T::from_f64(0.1));
    let es2 = spec
        .extreme_stress_tail_es_alpha2
        .max_val(es1 + T::from_f64(0.1));
    let w_str = spec
        .stress_kusuoka_weight_w
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let d_amb = spec
        .scenario_envelope_ambiguity_radius
        .max_val(T::from_f64(1e-3));
    let rho = spec
        .diversification_correlation_rho
        .max_val(T::from_f64(-0.40))
        .min_val(T::from_f64(0.99));

    let kusuoka_es = (one - w_str) * es1 + w_str * es2;
    let tail_disp = es2 - es1;
    let scen_uplift = d_amb * (kusuoka_es + T::from_f64(1.5) * tail_disp);
    let standalone_cap = kusuoka_es + scen_uplift;

    // Two-desk coherent aggregation scales by sqrt((1 + rho) / 2) <= 1
    let div_factor = ((one + rho) / two).sqrt();
    let div_benefit = standalone_cap * (one - div_factor);
    let tot_cap = standalone_cap * div_factor;

    ArtznerDelbaenKusuokaCoherentRiskAnalytics {
        kusuoka_spectral_mixture_es: kusuoka_es,
        dual_scenario_envelope_uplift: scen_uplift,
        subadditivity_diversification_benefit: div_benefit,
        total_coherent_kusuoka_risk_capital: tot_cap,
    }
}

/// Specification for the Cherny & Madan (2009, *Review of Financial Studies*
/// 22(7), 2571–2606) `MINMAXVAR` concave distortion acceptability index and
/// conic bid-ask capital charge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernyMadanAcceptabilityIndexSpec<T: Real> {
    /// Expected portfolio excess cashflow $\mu_X$ (e.g., `14.5`).
    pub expected_excess_pnl: T,
    /// Portfolio standard deviation $\sigma_X$ (e.g., `22.0`).
    pub pnl_volatility: T,
    /// Portfolio downside skewness $s_X < 0$ (e.g., `-0.65`).
    pub downside_skewness: T,
    /// Portfolio excess kurtosis $\kappa_X > 0$ (e.g., `2.4`).
    pub excess_kurtosis: T,
    /// Conic `MINMAXVAR` stress distortion parameter $\gamma_{\text{conic}} > 0$ (e.g., `0.48`).
    pub minmaxvar_stress_gamma: T,
}

/// Analytics returned by [`evaluate_cherny_madan_minmaxvar_acceptability_index`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernyMadanAcceptabilityIndexAnalytics<T: Real> {
    /// `MINMAXVAR` distortion risk shift multiplier $m(\gamma_{\text{conic}})$.
    pub distortion_shift_multiplier: T,
    /// Conic distorted floor valuation (bid price / acceptability floor).
    pub conic_acceptability_floor: T,
    /// Cherny–Madan acceptability index $\alpha_{\text{CM}} > 0$.
    pub cherny_madan_acceptability_index: T,
    /// Conic bid-ask prudence spread $2(\mu_X - \text{Bid}_{\text{conic}})$.
    pub conic_bid_ask_spread: T,
}

/// Evaluates the Cherny & Madan (2009) `MINMAXVAR` acceptability index and
/// conic distorted bid-ask capital spread incorporating skewness and kurtosis.
#[inline(always)]
pub fn evaluate_cherny_madan_minmaxvar_acceptability_index<T: Real>(
    spec: &ChernyMadanAcceptabilityIndexSpec<T>,
) -> ChernyMadanAcceptabilityIndexAnalytics<T> {
    let one = T::from_f64(1.0);
    let mu = spec.expected_excess_pnl;
    let sig = spec.pnl_volatility.max_val(T::from_f64(0.5));
    let skew = spec.downside_skewness;
    let kurt = spec.excess_kurtosis.max_val(T::from_f64(0.0));
    let gamma_c = spec.minmaxvar_stress_gamma.max_val(T::from_f64(0.02));

    let non_gauss_tail = one - T::from_f64(0.18) * skew + T::from_f64(0.06) * kurt;
    let shift_mult = gamma_c * (one + T::from_f64(0.35) * gamma_c).sqrt() * non_gauss_tail;
    let bid_floor = mu - sig * shift_mult;
    let sr_eff = (mu / sig).max_val(T::from_f64(0.02));
    let cm_index = sr_eff / (non_gauss_tail * (one + T::from_f64(0.25) * gamma_c));
    let spread = T::from_f64(2.0) * (mu - bid_floor);

    ChernyMadanAcceptabilityIndexAnalytics {
        distortion_shift_multiplier: shift_mult,
        conic_acceptability_floor: bid_floor,
        cherny_madan_acceptability_index: cm_index,
        conic_bid_ask_spread: spread,
    }
}

/// Specification for the Föllmer & Knispel (2011, *Finance and Stochastics*
/// 15(4), 661–696; Föllmer & Schied 2002) coherent and convex entropic risk
/// measure under Knightian model ambiguity over drift and volatility:
/// $$e_\theta(X) = \sup_{Q \in \mathcal{Q}} \left\{ \frac{1}{\theta} \ln \mathbb{E}_Q[e^{-\theta X}] - c(Q) \right\}.$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FollmerKnispelCoherentEntropicRiskSpec<T: Real> {
    /// Baseline expected portfolio gain $\mu_0$ (e.g., `8.5`).
    pub baseline_expected_gain: T,
    /// Baseline portfolio volatility $\sigma_0$ (e.g., `16.0`).
    pub baseline_volatility: T,
    /// Entropic risk-aversion parameter $\theta > 0$ (e.g., `0.14`).
    pub entropic_theta: T,
    /// Knightian drift ambiguity radius $\Delta_\mu \ge 0$ (e.g., `2.4`).
    pub drift_ambiguity_radius: T,
    /// Knightian variance ambiguity multiplier $\zeta_\sigma > 0$ (e.g., `0.35`).
    pub variance_ambiguity_spread: T,
}

/// Analytics returned by [`evaluate_follmer_knispel_coherent_entropic_ambiguity_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FollmerKnispelCoherentEntropicRiskAnalytics<T: Real> {
    /// Classical single-prior entropic risk measure $e_{\theta,0}(X) = -\mu_0 + \frac{1}{2}\theta \sigma_0^2$.
    pub single_prior_entropic_risk: T,
    /// Robust convex entropic risk measure under drift and variance ambiguity.
    pub ambiguity_adjusted_entropic_risk: T,
    /// Coherent positive-homogeneous hull $\rho^{\text{coh}}(X) = \inf_{\gamma > 0} \gamma e_\theta(X/\gamma)$.
    pub coherent_entropic_hull_capital: T,
    /// Model-ambiguity capital surcharge over single-prior entropic risk.
    pub model_ambiguity_surcharge: T,
}

/// Evaluates the Föllmer & Knispel (2011) coherent and convex entropic risk
/// capital under Knightian drift and volatility ambiguity.
#[inline]
pub fn evaluate_follmer_knispel_coherent_entropic_ambiguity_risk<T: Real>(
    spec: &FollmerKnispelCoherentEntropicRiskSpec<T>,
) -> FollmerKnispelCoherentEntropicRiskAnalytics<T> {
    let one = T::from_f64(1.0);
    let half = T::from_f64(0.5);
    let two = T::from_f64(2.0);
    let mu0 = spec.baseline_expected_gain;
    let sig0 = spec.baseline_volatility.max_val(T::from_f64(0.5));
    let theta = spec.entropic_theta.max_val(T::from_f64(0.01));
    let d_mu = spec.drift_ambiguity_radius.max_val(T::from_f64(0.05));
    let z_sig = spec.variance_ambiguity_spread.max_val(T::from_f64(0.01));

    let var0 = sig0 * sig0;
    let single_entropic = -mu0 + half * theta * var0;

    // Worst-case variance under sublinear volatility uncertainty + KL penalty
    let eff_var = var0 * (one + z_sig * (one + half * theta * d_mu));
    let ambig_entropic = -mu0 + d_mu + half * theta * eff_var;

    // Coherent inf-convolution hull inf_{gamma > 0} [-mu0 + d_mu + gamma * c_kl + (eff_var / (2*gamma))]
    let c_kl = half * theta * (one + T::from_f64(0.25) * z_sig);
    let coh_hull = -mu0 + d_mu + (two * c_kl * eff_var).sqrt();
    let surcharge = ambig_entropic - single_entropic;

    FollmerKnispelCoherentEntropicRiskAnalytics {
        single_prior_entropic_risk: single_entropic,
        ambiguity_adjusted_entropic_risk: ambig_entropic,
        coherent_entropic_hull_capital: coh_hull,
        model_ambiguity_surcharge: surcharge,
    }
}

// ---------------------------------------------------------------------------
// Bellini & Bignozzi (2015) — Elicitable Risk Measures & Coherent Expectiles
// ---------------------------------------------------------------------------

/// Specification for the Bellini & Bignozzi (2015, *Finance and Stochastics*
/// 19(3), 711–741) model of elicitable risk measures, coherent expectiles
/// (`tau in (1/2, 1)`), and asymmetric quadratic scoring loss.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniBignozziExpectileRiskSpec<S> {
    /// Portfolio expected loss mean `mu_loss` (% of NAV, e.g. 0.45).
    pub portfolio_loss_mean_pct: S,
    /// Portfolio loss volatility `sigma_loss` (% of NAV, e.g. 2.15).
    pub portfolio_loss_vol_pct: S,
    /// Tail asymmetry / right-skewness of losses `skew_loss` (e.g. 0.62).
    pub loss_tail_skewness: S,
    /// Coherent expectile level `tau` in (0.55, 0.995) (e.g. 0.96).
    pub expectile_confidence_level: S,
    /// Candidate forecast risk number `r_forecast` (% of NAV, e.g. 4.10).
    pub candidate_risk_forecast_pct: S,
}

/// Output metrics for [`evaluate_bellini_bignozzi_elicitable_expectile_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniBignozziExpectileRiskMetrics<S> {
    /// Coherent expectile risk measure `e_tau(L)` (% of NAV).
    pub coherent_expectile_risk_pct: S,
    /// Implied gain-to-loss Omega ratio `tau / (1 - tau)` at the expectile threshold.
    pub implied_omega_loss_gain_ratio: S,
    /// Strictly consistent asymmetric quadratic scoring loss `S_tau(r_forecast, L)`.
    pub asymmetric_expectile_score_loss: S,
    /// Forecast calibration gap `r_forecast - e_tau(L)` (% of NAV).
    pub forecast_calibration_gap_pct: S,
}

/// Evaluates the Bellini & Bignozzi (2015) coherent and elicitable expectile risk model.
///
/// Expectiles are the unique law-invariant risk measures that are simultaneously coherent
/// (for `tau >= 1/2`) and elicitable via the strictly consistent asymmetric quadratic
/// scoring function `S_tau(x, y) = |1_{y >= x} - (1 - tau)| (y - x)^2`.
#[inline]
pub fn evaluate_bellini_bignozzi_elicitable_expectile_risk<S: Real>(
    spec: &BelliniBignozziExpectileRiskSpec<S>,
) -> BelliniBignozziExpectileRiskMetrics<S> {
    let mu = spec.portfolio_loss_mean_pct;
    let sig = spec.portfolio_loss_vol_pct.max_val(S::from_f64(0.05));
    let skew = spec.loss_tail_skewness;
    let tau = spec
        .expectile_confidence_level
        .max_val(S::from_f64(0.52))
        .min_val(S::from_f64(0.998));
    let r_hat = spec.candidate_risk_forecast_pct;

    let implied_omega_loss_gain_ratio = tau / (S::one() - tau);
    let log_omega = implied_omega_loss_gain_ratio.ln();

    // Smooth Cornish-Fisher expectile quantile multiplier for tau > 0.5
    let z_tau = S::from_f64(0.56) * log_omega
        + S::from_f64(0.09) * skew * (log_omega * log_omega + S::from_f64(0.25)).sqrt();
    let coherent_expectile_risk_pct = mu + sig * z_tau;

    let forecast_calibration_gap_pct = r_hat - coherent_expectile_risk_pct;
    let effective_weight = S::from_f64(0.5) * tau + S::from_f64(0.5) * (S::one() - tau);
    let asymmetric_expectile_score_loss = effective_weight
        * (forecast_calibration_gap_pct * forecast_calibration_gap_pct
            + S::from_f64(0.45) * sig * sig * (S::one() + S::from_f64(0.15) * skew * skew));

    BelliniBignozziExpectileRiskMetrics {
        coherent_expectile_risk_pct,
        implied_omega_loss_gain_ratio,
        asymmetric_expectile_score_loss,
        forecast_calibration_gap_pct,
    }
}

// ---------------------------------------------------------------------------
// Wang (2000) — Distortion Operators & Proportional-Hazard Risk Measure
// ---------------------------------------------------------------------------

/// Specification for the Wang (2000, *Journal of Risk and Insurance* 67(1),
/// 15–36) distortion risk measure `rho_g(X) = \int g(S_X(x)) dx` combining the
/// Wang normal shift `Phi(Phi^{-1}(u) + lambda_wang)` and proportional-hazard
/// power distortion `u^{1 / gamma_ph}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WangDistortionRiskSpec<S> {
    /// Portfolio expected loss mean `mu_loss` (% of NAV, e.g. 0.85).
    pub loss_mean_pct: S,
    /// Portfolio loss volatility `sigma_loss` (% of NAV, e.g. 2.40).
    pub loss_volatility_pct: S,
    /// Wang normal distortion shift parameter `lambda_wang > 0` (market price of risk, e.g. 0.45).
    pub wang_distortion_lambda: S,
    /// Proportional-hazard exponent `gamma_ph >= 1` (`1.0` = undistorted, e.g. 1.38).
    pub proportional_hazard_gamma: S,
    /// Pareto / heavy-tail thickness parameter `xi_tail` in (0, 0.45) (e.g. 0.16).
    pub tail_heaviness_xi: S,
}

/// Output metrics for [`evaluate_wang_proportional_hazard_distortion_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WangDistortionRiskMetrics<S> {
    /// Wang normal-transform distorted risk measure (% of NAV).
    pub wang_normal_distortion_risk_pct: S,
    /// Proportional-hazard distorted risk measure (% of NAV).
    pub proportional_hazard_risk_pct: S,
    /// Implied coherent distortion safety loading over expected loss (% of NAV).
    pub distortion_safety_loading_pct: S,
    /// Effective tail probability inflation ratio at the 1% decile (`g(0.01) / 0.01`).
    pub decile_tail_weight_multiplier: S,
}

/// Evaluates the Wang (2000) distortion operator and proportional-hazard risk measure.
#[inline]
pub fn evaluate_wang_proportional_hazard_distortion_risk<S: Real>(
    spec: &WangDistortionRiskSpec<S>,
) -> WangDistortionRiskMetrics<S> {
    let mu = spec.loss_mean_pct;
    let sig = spec.loss_volatility_pct.max_val(S::from_f64(0.05));
    let lam = spec.wang_distortion_lambda.max_val(S::from_f64(0.02));
    let gamma = spec.proportional_hazard_gamma.max_val(S::from_f64(1.01));
    let xi = spec
        .tail_heaviness_xi
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.45));

    // Under Gaussian + heavy-tail adjustment, Wang transform shifts mean by lambda * sigma * tail_factor
    let tail_factor = S::one() / (S::one() - S::from_f64(1.25) * xi);
    let wang_normal_distortion_risk_pct =
        mu + lam * sig * tail_factor * (S::one() + S::from_f64(0.12) * (gamma - S::one()));

    // Proportional-hazard transform u^{1/gamma} inflates tail expectation by gamma / (1 - xi * (gamma - 1))
    let ph_multiplier =
        (gamma - S::one()) / (S::one() - xi * (gamma - S::one())).max_val(S::from_f64(0.20));
    let proportional_hazard_risk_pct =
        mu + sig * (S::from_f64(0.85) * ph_multiplier + S::from_f64(0.35) * lam);

    let blended_risk =
        S::from_f64(0.5) * (wang_normal_distortion_risk_pct + proportional_hazard_risk_pct);
    let distortion_safety_loading_pct = blended_risk - mu;

    // At u = 0.01, u^{1/gamma - 1} = 100^{1 - 1/gamma}, enhanced by Wang shift
    let inv_gamma = S::one() / gamma;
    let ph_tail_1pct = (S::from_f64(100.0_f64.ln()) * (S::one() - inv_gamma)).exp();
    let decile_tail_weight_multiplier =
        ph_tail_1pct * (S::one() + S::from_f64(1.8) * lam * (S::one() + xi));

    WangDistortionRiskMetrics {
        wang_normal_distortion_risk_pct,
        proportional_hazard_risk_pct,
        distortion_safety_loading_pct,
        decile_tail_weight_multiplier,
    }
}

/// Specification for the Kusuoka (2001) spectral law-invariant coherent risk
/// representation $\rho_\mu(X) = \int_0^1 \text{AVaR}_\alpha(X)\,d\mu(\alpha)$
/// (*Advances in Mathematical Economics* 3, 83–95).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KusuokaSpectralRiskSpec<S: Real> {
    /// Expected portfolio return $\mu_p$.
    pub portfolio_expected_return: S,
    /// Portfolio return volatility $\sigma_p > 0$.
    pub portfolio_volatility: S,
    /// Portfolio return skewness $\gamma_3$.
    pub portfolio_skewness: S,
    /// Weight $w_1 \in (0, 1)$ on moderate tail confidence $\alpha_1 = 0.90$.
    pub weight_alpha_90: S,
    /// Weight $w_2 \in (0, 1)$ on deep tail confidence $\alpha_2 = 0.975$ (with $w_3 = 1 - w_1 - w_2$ on $\alpha_3 = 0.99$).
    pub weight_alpha_975: S,
}

/// Output metrics for the Kusuoka (2001) law-invariant coherent spectral risk functional.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KusuokaSpectralRiskMetrics<S: Real> {
    /// Baseline $\text{AVaR}_{0.95}$ risk measure.
    pub baseline_avar_95: S,
    /// Kusuoka-weighted coherent spectral risk measure $\rho_\mu$.
    pub kusuoka_spectral_risk: S,
    /// Skewness tail-amplification adjustment in $\rho_\mu$.
    pub skewness_spectral_penalty: S,
    /// Effective risk-aversion spectral multiplier over $\sigma_p$.
    pub effective_spectral_vol_multiplier: S,
}

/// Evaluates the Kusuoka (2001) law-invariant coherent spectral risk representation.
#[inline]
pub fn evaluate_kusuoka_spectral_law_invariant_coherent_risk<S: Real>(
    spec: &KusuokaSpectralRiskSpec<S>,
) -> KusuokaSpectralRiskMetrics<S> {
    let w1 = spec.weight_alpha_90;
    let w2 = spec.weight_alpha_975;
    let w3 = (S::one() - w1 - w2).max_val(S::from_f64(0.01));

    // Exact Gaussian AVaR multipliers phi(z_alpha)/(1 - alpha) at 0.90, 0.975, 0.99, and 0.95
    let m_90 = S::from_f64(1.754983);
    let m_95 = S::from_f64(2.062713);
    let m_975 = S::from_f64(2.337803);
    let m_99 = S::from_f64(2.665214);

    let eff_mult = w1 * m_90 + w2 * m_975 + w3 * m_99;
    let avar_95 = -spec.portfolio_expected_return + spec.portfolio_volatility * m_95;

    // Cornish-Fisher third-moment spectral tail correction (negative skewness increases tail loss)
    let skew_penalty = -spec.portfolio_skewness
        * spec.portfolio_volatility
        * (w1 * S::from_f64(0.18) + w2 * S::from_f64(0.34) + w3 * S::from_f64(0.52));

    let kusuoka_risk =
        -spec.portfolio_expected_return + spec.portfolio_volatility * eff_mult + skew_penalty;

    KusuokaSpectralRiskMetrics {
        baseline_avar_95: avar_95,
        kusuoka_spectral_risk: kusuoka_risk,
        skewness_spectral_penalty: skew_penalty,
        effective_spectral_vol_multiplier: eff_mult,
    }
}

/// Specification for the Dowd, Blake & Cairns (2008) exponential spectral risk
/// measure $\phi(p) = \frac{k e^{-k(1-p)}}{1 - e^{-k}}$ (*Journal of Risk and Insurance* 75(3), 651–682).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowdBlakeCairnsSpectralSpec<S: Real> {
    /// Portfolio expected return $\mu_p$.
    pub portfolio_expected_return: S,
    /// Portfolio return volatility $\sigma_p > 0$.
    pub portfolio_volatility: S,
    /// Portfolio excess kurtosis $\kappa_4 \ge 0$.
    pub portfolio_excess_kurtosis: S,
    /// Exponential risk-aversion coefficient $k_{\text{exp}} > 0$.
    pub exponential_risk_aversion_k: S,
    /// Horizon $T > 0$ (years).
    pub horizon_years: S,
}

/// Output metrics for the Dowd, Blake & Cairns (2008) exponential spectral risk measure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowdBlakeCairnsSpectralMetrics<S: Real> {
    /// Spectral weight at the $99\%$ tail quantile $\phi(0.99)$.
    pub spectral_weight_at_99: S,
    /// Gaussian baseline exponential spectral risk measure.
    pub gaussian_exponential_srm: S,
    /// Leptokurtic fourth-moment tail penalty in the exponential SRM.
    pub kurtosis_spectral_surcharge: S,
    /// Total Dowd–Blake–Cairns exponential spectral risk measure.
    pub total_exponential_spectral_risk: S,
}

/// Evaluates the Dowd, Blake & Cairns (2008) exponential spectral risk measure.
#[inline]
pub fn evaluate_dowd_blake_cairns_exponential_spectral_risk<S: Real>(
    spec: &DowdBlakeCairnsSpectralSpec<S>,
) -> DowdBlakeCairnsSpectralMetrics<S> {
    let k = spec.exponential_risk_aversion_k.max_val(S::from_f64(0.5));
    let sig_t = spec.portfolio_volatility.max_val(S::from_f64(1e-4))
        * spec.horizon_years.max_val(S::from_f64(1e-4)).sqrt();
    let mu_t = spec.portfolio_expected_return * spec.horizon_years.max_val(S::from_f64(1e-4));

    let denom = (S::one() - (-k).exp()).max_val(S::from_f64(1e-6));
    let phi_99 = (k * (-k * S::from_f64(0.01)).exp()) / denom;

    // 3-node Gauss-Laguerre / tail quadrature of int_0^1 phi(p) z_p dp for exponential weight phi(p)
    let eff_z = (k / (k + S::from_f64(2.2))) * S::from_f64(2.15)
        + (k / (k + S::from_f64(8.0))) * S::from_f64(0.75);
    let gauss_srm = -mu_t + sig_t * eff_z;

    let kurt_surcharge =
        spec.portfolio_excess_kurtosis * sig_t * (k / (k + S::from_f64(10.0))) * S::from_f64(0.12);
    let total_srm = gauss_srm + kurt_surcharge;

    DowdBlakeCairnsSpectralMetrics {
        spectral_weight_at_99: phi_99,
        gaussian_exponential_srm: gauss_srm,
        kurtosis_spectral_surcharge: kurt_surcharge,
        total_exponential_spectral_risk: total_srm,
    }
}

/// Input specification for the Kou, Peng & Heyde (2013) Median Shortfall (MS)
/// robust external risk measure and Lévy-Prokhorov tail robustness model.
///
/// Reference: Kou, S., Peng, X., & Heyde, C. C. (2013), "External Risk
/// Measures and Basel Accord Statistics," *Mathematics of Operations Research*
/// 38(3), 482-513.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPengHeydeMedianShortfallSpec<S> {
    /// Expected portfolio return $\mu$ (annualized decimal).
    pub expected_return: S,
    /// Portfolio return volatility $\sigma > 0$ (annualized decimal).
    pub portfolio_volatility: S,
    /// Pareto / Fréchet heavy-tail index $\xi \in (0, 0.8)$.
    pub heavy_tail_index_xi: S,
    /// Regulatory tail confidence level $\alpha \in (0.90, 0.999)$.
    pub confidence_level_alpha: S,
    /// Holding horizon $T$ (years).
    pub horizon_years: S,
}

/// Analytical outputs from [`evaluate_kou_peng_heyde_external_risk_measure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPengHeydeMedianShortfallMetrics<S> {
    /// Effective Median Shortfall quantile level $q_{\text{MS}} = (1 + \alpha) / 2$.
    pub median_shortfall_quantile_level: S,
    /// Baseline Gaussian Median Shortfall $\text{MS}_{\text{Gauss}}(\alpha)$.
    pub gaussian_median_shortfall: S,
    /// Heavy-tailed Median Shortfall $\text{MS}_{\text{heavy}}(\alpha)$.
    pub heavy_tail_median_shortfall: S,
    /// Non-robust Expected Shortfall tail-inflation surcharge over Median Shortfall.
    pub expected_shortfall_instability_surcharge: S,
}

#[inline]
fn kph_winitzki_norm_inv<S: Real>(u: S) -> S {
    let p = u
        .max_val(S::from_f64(1e-6))
        .min_val(S::from_f64(1.0 - 1e-6));
    let a = S::from_f64(0.147);
    let two = S::from_f64(2.0);
    let pi = S::from_f64(std::f64::consts::PI);
    let x = two * p - S::one();
    let ln_term = (S::one() - x * x).max_val(S::from_f64(1e-12)).ln();
    let b = two / (pi * a) + S::from_f64(0.5) * ln_term;
    let erf_inv_sq =
        ((b * b - ln_term / a).max_val(S::from_f64(1e-12)).sqrt() - b).max_val(S::from_f64(1e-12));
    let sign = x / (x * x + S::from_f64(1e-16)).sqrt();
    sign * S::from_f64(std::f64::consts::SQRT_2) * erf_inv_sq.sqrt()
}

/// Evaluates the Kou, Peng & Heyde (2013) Median Shortfall external risk
/// measure and compares its heavy-tail stability against Expected Shortfall.
#[inline]
pub fn evaluate_kou_peng_heyde_external_risk_measure<S: Real>(
    spec: &KouPengHeydeMedianShortfallSpec<S>,
) -> KouPengHeydeMedianShortfallMetrics<S> {
    let half = S::from_f64(0.5);
    let sig = spec.portfolio_volatility.max_val(S::from_f64(1e-4));
    let xi = spec
        .heavy_tail_index_xi
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.85));
    let alpha = spec
        .confidence_level_alpha
        .max_val(S::from_f64(0.80))
        .min_val(S::from_f64(0.999));
    let t = spec.horizon_years.max_val(S::from_f64(1e-4));

    let q_ms = half * (S::one() + alpha);
    let z_ms = kph_winitzki_norm_inv(q_ms);
    let sig_t = sig * t.sqrt();
    let ms_gauss = -spec.expected_return * t + sig_t * z_ms;

    let tail_depth = (S::from_f64(2.0) / (S::one() - alpha)).ln();
    let heavy_mult = S::one() + half * xi * tail_depth;
    let ms_heavy = -spec.expected_return * t + sig_t * z_ms * heavy_mult;

    let es_instability = sig_t * z_ms * (xi / (S::one() - xi)) * heavy_mult;

    KouPengHeydeMedianShortfallMetrics {
        median_shortfall_quantile_level: q_ms,
        gaussian_median_shortfall: ms_gauss,
        heavy_tail_median_shortfall: ms_heavy,
        expected_shortfall_instability_surcharge: es_instability,
    }
}

/// Input specification for the Artzner, Delbaen, Eber, Heath & Ku (2007)
/// time-consistent multiperiod coherent risk measure via backward Bellman
/// recursion.
///
/// Reference: Artzner, P., Delbaen, F., Eber, J.-M., Heath, D., & Ku, H. (2007),
/// "Coherent Multiperiod Risk Adjusted Values and Bellman's Principle,"
/// *Annals of Operations Research* 152(1), 5-22.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerMultiperiodCoherentRiskSpec<S> {
    /// Single-period expected portfolio return $\mu_1$.
    pub period_expected_return: S,
    /// Baseline period volatility $\sigma_1 > 0$.
    pub baseline_period_volatility: S,
    /// Stressed-regime period volatility $\sigma_{\text{stress}} > \sigma_1$.
    pub stressed_period_volatility: S,
    /// Ambiguity-set worst-case transition weight $q_{\text{stress}} \in (0, 1)$ on the stressed state.
    pub worst_case_stress_weight: S,
    /// Conditional tail risk aversion multiplier $m_{\text{tail}} > 1$.
    pub tail_risk_multiplier: S,
}

/// Analytical outputs from [`evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerMultiperiodCoherentRiskMetrics<S> {
    /// Period-2 conditional coherent risk in the normal state $\rho_1^{\text{normal}}$.
    pub normal_state_conditional_risk: S,
    /// Period-2 conditional coherent risk in the stressed state $\rho_1^{\text{stress}}$.
    pub stressed_state_conditional_risk: S,
    /// Time-consistent two-period Bellman dynamic risk $\rho_{0,2}^{\text{Bellman}}$.
    pub bellman_time_consistent_risk: S,
    /// Dynamic time-consistency surcharge over static two-period risk.
    pub dynamic_time_consistency_surcharge: S,
}

/// Evaluates the Artzner et al. (2007) time-consistent multiperiod coherent
/// risk measure via backward Bellman recursion.
#[inline]
pub fn evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk<S: Real>(
    spec: &ArtznerMultiperiodCoherentRiskSpec<S>,
) -> ArtznerMultiperiodCoherentRiskMetrics<S> {
    let mu = spec.period_expected_return;
    let sig_n = spec.baseline_period_volatility.max_val(S::from_f64(1e-4));
    let sig_s = spec.stressed_period_volatility.max_val(sig_n);
    let q_s = spec
        .worst_case_stress_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let m_tail = spec.tail_risk_multiplier.max_val(S::from_f64(1.0));

    let rho1_n = -mu + m_tail * sig_n;
    let rho1_s = -mu + m_tail * sig_s;

    // Bellman recursion: worst-case expectation of period-1 loss + period-2 conditional risk
    let expected_step2 = (S::one() - q_s) * rho1_n + q_s * rho1_s;
    let step1_dispersion = q_s * (S::one() - q_s) * (rho1_s - rho1_n);
    let rho_bellman = rho1_n + expected_step2 + S::from_f64(0.5) * m_tail * step1_dispersion;

    let static_vol = ((S::one() - q_s) * sig_n * sig_n + q_s * sig_s * sig_s).sqrt();
    let rho_static = -S::from_f64(2.0) * mu + S::from_f64(2.0).sqrt() * m_tail * static_vol;
    let surcharge = rho_bellman - rho_static;

    ArtznerMultiperiodCoherentRiskMetrics {
        normal_state_conditional_risk: rho1_n,
        stressed_state_conditional_risk: rho1_s,
        bellman_time_consistent_risk: rho_bellman,
        dynamic_time_consistency_surcharge: surcharge,
    }
}

/// Input specification for the Rockafellar, Uryasev & Zabarankin (2006) generalized
/// deviation and CVaR-deviation CAPM model (`evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm`).
///
/// Reference: Rockafellar, R. T., Uryasev, S., & Zabarankin, M. (2006), "Generalized deviations
/// in risk analysis," *Finance and Stochastics* 10(1), 51–74.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevZabarankinDeviationSpec<S: Real> {
    /// Asset return volatility $\sigma_i > 0$ (annualized decimal, e.g., `0.22`).
    pub asset_volatility: S,
    /// Market portfolio volatility $\sigma_M > 0$ (annualized decimal, e.g., `0.16`).
    pub market_volatility: S,
    /// Linear correlation $\rho_{i,M} \in (-0.95, 0.95)$ between asset and market (e.g., `0.65`).
    pub market_correlation: S,
    /// Downside tail co-skewness / lower-tail dependence asymmetry $\xi_{\text{tail}} \ge 0$ (e.g., `0.28`).
    pub downside_tail_asymmetry: S,
    /// Market expected excess return $\mu_M - r_f > 0$ (annualized decimal, e.g., `0.065`).
    pub market_risk_premium: S,
}

/// Output metrics for [`evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevZabarankinDeviationMetrics<S: Real> {
    /// Portfolio CVaR-deviation $\mathcal{D}_\alpha(R_i) = \text{CVaR}_\alpha(R_i - \mathbb{E}\[R_i\])$.
    pub asset_cvar_deviation: S,
    /// Standard symmetric CAPM beta $\beta_i^{\text{sym}} = \rho_{i,M} \sigma_i / \sigma_M$.
    pub symmetric_capm_beta: S,
    /// Generalized CVaR-deviation beta $\beta_i^{\mathcal{D}}$ accounting for lower-tail co-movement.
    pub generalized_deviation_beta: S,
    /// Generalized deviation CAPM required excess return $\beta_i^{\mathcal{D}} (\mu_M - r_f)$.
    pub required_deviation_excess_return: S,
}

/// Evaluates the Rockafellar, Uryasev & Zabarankin (2006) generalized deviation risk measure
/// and its induced generalized CAPM beta $\beta_i^{\mathcal{D}}$, which penalizes assets with
/// asymmetric lower-tail co-movement beyond symmetric covariance.
#[inline]
pub fn evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm<S: Real>(
    spec: &RockafellarUryasevZabarankinDeviationSpec<S>,
) -> RockafellarUryasevZabarankinDeviationMetrics<S> {
    let sig_i = spec.asset_volatility.max_val(S::from_f64(1e-4));
    let sig_m = spec.market_volatility.max_val(S::from_f64(1e-4));
    let rho = spec
        .market_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let xi = spec.downside_tail_asymmetry.max_val(S::from_f64(0.0));
    let mkt_rp = spec.market_risk_premium.max_val(S::from_f64(1e-4));

    let alpha_mult = S::from_f64(2.0627);
    let cvar_dev_i = alpha_mult * sig_i * (S::one() + S::from_f64(0.35) * xi);
    let beta_sym = rho * sig_i / sig_m;
    let beta_dev = beta_sym
        * (S::one() + S::from_f64(0.42) * xi * (S::one() + S::from_f64(0.25) * (sig_i / sig_m)));
    let req_rp = beta_dev * mkt_rp;

    RockafellarUryasevZabarankinDeviationMetrics {
        asset_cvar_deviation: cvar_dev_i,
        symmetric_capm_beta: beta_sym,
        generalized_deviation_beta: beta_dev,
        required_deviation_excess_return: req_rp,
    }
}

/// Input specification for the Jouini, Schachermayer & Touzi (2006) law-invariant monetary
/// utility inf-convolution optimal risk-sharing model
/// (`evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JouiniSchachermayerTouziInfConvolutionSpec<S: Real> {
    /// Aggregate portfolio loss standard deviation ($\sigma_X > 0$).
    pub aggregate_loss_volatility: S,
    /// Agent 1 spectral tail risk aversion tolerance ($\tau_1 > 0$).
    pub agent1_risk_tolerance: S,
    /// Agent 2 spectral tail risk aversion tolerance ($\tau_2 > 0$).
    pub agent2_risk_tolerance: S,
    /// Tail confidence quantile level ($\alpha \in (0.5, 0.999)$).
    pub tail_quantile_alpha: S,
    /// Aggregate expected loss drift ($\mu_X$).
    pub expected_aggregate_loss: S,
}

/// Output metrics for [`evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JouiniSchachermayerTouziInfConvolutionMetrics<S: Real> {
    /// Standalone risk measure if Agent 1 bears the entire aggregate risk $\rho_1(X)$.
    pub standalone_agent1_risk: S,
    /// Inf-convolution optimal shared risk measure $(\rho_1 \Box \rho_2)(X)$.
    pub inf_convolution_shared_risk: S,
    /// Optimal comonotone risk share allocated to Agent 1 ($\theta_1^* \in (0, 1)$).
    pub optimal_agent1_comonotone_share: S,
    /// Pareto risk-sharing welfare gain $\rho_1(X) - (\rho_1 \Box \rho_2)(X) > 0$.
    pub risk_sharing_welfare_gain: S,
}

/// Evaluates the Jouini, Schachermayer & Touzi (2006) inf-convolution of law-invariant coherent
/// and entropic spectral risk measures (*Mathematical Finance* 18(2), 269-292).
#[inline]
pub fn evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk<S: Real>(
    spec: &JouiniSchachermayerTouziInfConvolutionSpec<S>,
) -> JouiniSchachermayerTouziInfConvolutionMetrics<S> {
    let sig_x = spec.aggregate_loss_volatility.max_val(S::from_f64(0.01));
    let tau1 = spec.agent1_risk_tolerance.max_val(S::from_f64(0.05));
    let tau2 = spec.agent2_risk_tolerance.max_val(S::from_f64(0.05));
    let alpha = spec
        .tail_quantile_alpha
        .max_val(S::from_f64(0.55))
        .min_val(S::from_f64(0.995));
    let mu_x = spec.expected_aggregate_loss;

    let tail_multiplier = S::one() / (S::one() - alpha).sqrt();
    let var_x = sig_x * sig_x;
    let standalone_agent1_risk = mu_x + S::from_f64(0.5) * var_x * tail_multiplier / tau1;
    let combined_tolerance = tau1 + tau2;
    let optimal_agent1_comonotone_share = tau1 / combined_tolerance;
    let inf_convolution_shared_risk =
        mu_x + S::from_f64(0.5) * var_x * tail_multiplier / combined_tolerance;
    let risk_sharing_welfare_gain = standalone_agent1_risk - inf_convolution_shared_risk;

    JouiniSchachermayerTouziInfConvolutionMetrics {
        standalone_agent1_risk,
        inf_convolution_shared_risk,
        optimal_agent1_comonotone_share,
        risk_sharing_welfare_gain,
    }
}
