//! Behavioral prospect/Choquet utility, SDF, LPPL crash hazards, microstructure LVaR/PIN, and GARCH/regime models.

use crate::allocation::column_norm;
use ql_ad::Real;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CochraneHansenJagannathanSdfSpec<T: Real = f64> {
    pub mean_excess_returns: [T; 2],
    pub excess_return_cov: [[T; 2]; 2],
    pub risk_free_rate: T,
    pub candidate_sdf_pricing_errors: [T; 2],
    pub steady_state_log_dp_ratio: T,
    pub var1_companion_matrix: [[T; 2]; 2],
    pub state_innovation_cov: [[T; 2]; 2],
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CochraneHansenJagannathanSdfReport<T: Real = f64> {
    pub mean_sdf_m_bar: T,
    pub max_sharpe_ratio: T,
    pub hj_sdf_volatility_lower_bound: T,
    pub linear_sdf_loadings_b: [T; 2],
    pub hj_specification_distance: T,
    pub campbell_shiller_rho: T,
    /// Fraction of gross news variance due to discount-rate news.
    /// The denominator adds the two variances before their covariance term.
    pub discount_rate_news_variance_share: T,
    /// Complementary cash-flow share. Both shares are NaN for zero news variance.
    pub cash_flow_news_variance_share: T,
}

// Scale each equation before solving. Adding a constant to the determinant
// changes both the Sharpe ratio and the HJ distance with the units of return.
fn solve_pair<T: Real>(a: [[T; 2]; 2], b: [T; 2]) -> [T; 2] {
    let equation = |i: usize| {
        let scale = a[i][0].val().abs().max(a[i][1].val().abs());
        let scale = if scale > 0. { scale } else { 1. };
        [a[i][0] / scale, a[i][1] / scale, b[i] / scale]
    };
    let [a0, a1, x] = equation(0);
    let [b0, b1, y] = equation(1);
    let det = a0 * b1 - a1 * b0;
    [(b1 * x - a1 * y) / det, (a0 * y - b0 * x) / det]
}

#[inline]
pub fn evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller<T: Real>(
    s: &CochraneHansenJagannathanSdfSpec<T>,
) -> CochraneHansenJagannathanSdfReport<T> {
    let m = T::one() / (T::one() + s.risk_free_rate);
    let [q0, q1] = solve_pair(s.excess_return_cov, s.mean_excess_returns);
    let sr = (s.mean_excess_returns[0] * q0 + s.mean_excess_returns[1] * q1).sqrt();
    let b = [m * q0, m * q1];
    let av = [
        [
            s.excess_return_cov[0][0] + s.mean_excess_returns[0] * s.mean_excess_returns[0],
            s.excess_return_cov[0][1] + s.mean_excess_returns[0] * s.mean_excess_returns[1],
        ],
        [
            s.excess_return_cov[1][0] + s.mean_excess_returns[1] * s.mean_excess_returns[0],
            s.excess_return_cov[1][1] + s.mean_excess_returns[1] * s.mean_excess_returns[1],
        ],
    ];
    let [d0, d1] = solve_pair(av, s.candidate_sdf_pricing_errors);
    let dist =
        (s.candidate_sdf_pricing_errors[0] * d0 + s.candidate_sdf_pricing_errors[1] * d1).sqrt();
    let rho = T::one() / (T::one() + s.steady_state_log_dp_ratio.exp());
    let a = s.var1_companion_matrix;
    let lam = solve_pair(
        [
            [T::one() - rho * a[0][0], -rho * a[1][0]],
            [-rho * a[0][1], T::one() - rho * a[1][1]],
        ],
        [rho * a[0][0], rho * a[0][1]],
    );
    let cf = [T::one() + lam[0], lam[1]];
    // A common covariance unit cancels from the gross shares.
    let scale = s
        .state_innovation_cov
        .iter()
        .flatten()
        .fold(0_f64, |m, x| m.max(x.val().abs()));
    let (dr, cash) = if scale > 0. {
        let cov = s.state_innovation_cov.map(|row| row.map(|x| x / scale));
        let qform = |[x, y]: [T; 2]| {
            x * (cov[0][0] * x + cov[0][1] * y) + y * (cov[1][0] * x + cov[1][1] * y)
        };
        let vdr = qform(lam).max_val(T::zero());
        let vcf = qform(cf).max_val(T::zero());
        let gross = vdr + vcf;
        (vdr / gross, vcf / gross)
    } else {
        (T::from_f64(f64::NAN), T::from_f64(f64::NAN))
    };
    CochraneHansenJagannathanSdfReport {
        mean_sdf_m_bar: m,
        max_sharpe_ratio: sr,
        hj_sdf_volatility_lower_bound: m * sr,
        linear_sdf_loadings_b: b,
        hj_specification_distance: dist,
        campbell_shiller_rho: rho,
        discount_rate_news_variance_share: dr,
        cash_flow_news_variance_share: cash,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WakkerTverskyKahnemanCptSpec<T: Real = f64> {
    pub scenario_returns: [T; 4],
    pub scenario_probabilities: [T; 4],
    pub reference_return: T,
    pub alpha_gain: T,
    pub beta_loss: T,
    pub loss_aversion_lambda: T,
    pub prelec_gamma_gain: T,
    pub prelec_gamma_loss: T,
    pub prelec_delta: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WakkerTverskyKahnemanCptReport<T: Real = f64> {
    pub decision_weights: [T; 4],
    pub prospect_values: [T; 4],
    pub cumulative_prospect_utility: T,
    pub cpt_certainty_equivalent: T,
    pub loss_tail_overweighting_ratio: T,
    pub gain_tail_overweighting_ratio: T,
}

fn prelec<T: Real>(p: T, gamma: T, delta: T) -> T {
    if p.val() <= 0. {
        T::zero()
    } else if p.val() >= 1. {
        T::one()
    } else {
        (-delta * (-p.ln()).pow(gamma)).exp()
    }
}

fn probability_mass<T: Real, const N: usize>(p: &[T; N]) -> bool {
    p.iter()
        .all(|x| x.all_lanes_finite() && (0.0..=1.0).contains(&x.val()))
        && (p.iter().map(|x| x.val()).sum::<f64>() - 1.).abs() <= N as f64 * f64::EPSILON
}

// w(before + p) − w(before). Sum both tails independently so a rare state
// remains visible even when the cumulative probability rounds to one.
fn prelec_mass<T: Real>(before: T, p: T, after: T, gamma: T, delta: T) -> T {
    if p.val() == 0. || (before.val() == 0. && p.val() <= 0.5) {
        return prelec(p, gamma, delta);
    }
    let log_upper = if after.val() < 0.5 {
        -(-after).ln_1p()
    } else {
        -(before + p).ln()
    };
    let a = if after.val() == 0. {
        T::zero()
    } else {
        delta * log_upper.pow(gamma)
    };
    if before.val() == 0. {
        return (-a).exp();
    }
    // When the two exponents nearly agree, form their relative change
    // using ln((before + p)/before) rather than subtracting powers.
    let gap = if p.val() < before.val().min(after.val()) {
        let rel = (p / before).ln_1p() / log_upper;
        a * (gamma * rel.ln_1p()).exp_m1()
    } else {
        let lower = if (after + p).val() < 0.5 {
            -(-(after + p)).ln_1p()
        } else {
            -before.ln()
        };
        delta * lower.pow(gamma) - a
    };
    (-a).exp() * -(-gap).exp_m1()
}

fn prospect_value<T: Real>(x: T, gain: T, loss: T, lambda: T) -> T {
    if x.val() >= 0. {
        x.pow(gain)
    } else {
        -lambda * (-x).pow(loss)
    }
}

fn prospect_equivalent<T: Real>(value: T, gain: T, loss: T, lambda: T) -> T {
    if value.val() >= 0. {
        value.pow(T::one() / gain)
    } else {
        -((-value) / lambda).pow(T::one() / loss)
    }
}

/// Tversky & Kahneman (1992), with Prelec distortions. Accumulate losses
/// from the worst return and gains from the best. Results use caller order.
/// A tail ratio needs positive mass on that side of the reference return.
#[inline]
pub fn evaluate_wakker_tversky_kahneman_cumulative_prospect_utility<T: Real>(
    s: &WakkerTverskyKahnemanCptSpec<T>,
) -> WakkerTverskyKahnemanCptReport<T> {
    let nan = T::from_f64(f64::NAN);
    if !probability_mass(&s.scenario_probabilities) {
        return WakkerTverskyKahnemanCptReport {
            decision_weights: [nan; 4],
            prospect_values: [nan; 4],
            cumulative_prospect_utility: nan,
            cpt_certainty_equivalent: nan,
            loss_tail_overweighting_ratio: nan,
            gain_tail_overweighting_ratio: nan,
        };
    }
    let mut idx = [0usize, 1, 2, 3];
    idx.sort_by(|&i, &j| {
        s.scenario_returns[i]
            .val()
            .total_cmp(&s.scenario_returns[j].val())
    });
    let mut w = [T::zero(); 4];
    let mut v = [T::zero(); 4];
    let sum = |indices: &[usize]| {
        indices
            .iter()
            .fold(T::zero(), |a, &i| a + s.scenario_probabilities[i])
    };
    for (k, &i) in idx.iter().enumerate() {
        let x = s.scenario_returns[i] - s.reference_return;
        let low = sum(&idx[..k]);
        let high = sum(&idx[k + 1..]);
        let (before, after, gamma) = if x.val() >= 0. {
            (high, low, s.prelec_gamma_gain)
        } else {
            (low, high, s.prelec_gamma_loss)
        };
        w[i] = prelec_mass(
            before,
            s.scenario_probabilities[i],
            after,
            gamma,
            s.prelec_delta,
        );
        v[i] = prospect_value(x, s.alpha_gain, s.beta_loss, s.loss_aversion_lambda);
    }
    // A reference-point power can have a singular derivative, even when
    // its probability is identically zero.
    let cum = (0..4)
        .filter(|&i| !s.scenario_probabilities[i].same_value_and_risk(&T::zero()))
        .fold(T::zero(), |z, i| z + w[i] * v[i]);
    let ce = prospect_equivalent(cum, s.alpha_gain, s.beta_loss, s.loss_aversion_lambda);
    let supported = |i: &usize| s.scenario_probabilities[*i].val() > 0.;
    let ratio = |i: usize| w[i] / s.scenario_probabilities[i];
    let loss = idx
        .into_iter()
        .find(|i| supported(i) && s.scenario_returns[*i].val() < s.reference_return.val());
    let gain = idx
        .into_iter()
        .rev()
        .find(|i| supported(i) && s.scenario_returns[*i].val() > s.reference_return.val());
    WakkerTverskyKahnemanCptReport {
        decision_weights: w,
        prospect_values: v,
        cumulative_prospect_utility: cum,
        cpt_certainty_equivalent: s.reference_return + ce,
        loss_tail_overweighting_ratio: loss.map_or(nan, ratio),
        gain_tail_overweighting_ratio: gain.map_or(nan, ratio),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarberisJinWangProspectAnomalySpec<T: Real = f64> {
    pub current_price: T,
    pub reference_purchase_price: T,
    pub return_volatility: T,
    pub return_skewness: T,
    pub prospect_loss_aversion_lambda: T,
    pub prospect_diminishing_sensitivity_alpha: T,
    pub prelec_probability_weighting_gamma: T,
    pub mental_accounting_integration_b0: T,
    pub capm_beta: T,
    pub equity_risk_premium: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BarberisJinWangProspectAnomalyReport<T: Real = f64> {
    pub capital_gains_overhang_cgo: T,
    pub prior_gain_cushion_utility: T,
    pub prior_loss_pain_amplification: T,
    pub lottery_skewness_overvaluation_drag: T,
    pub disposition_effect_underreaction_alpha: T,
    pub bjw_equilibrium_expected_excess_return: T,
    pub bjw_anomaly_alpha_vs_capm: T,
}

/// Local overhang and skew scenario inspired by Barberis, Jin & Wang.
/// Use positive reference cost and zero gain and loss utility at cost.
/// Scale overhang plus one quarter of prior prospect utility by b₀/(1+σ).
/// The separate lottery drag negates the Prelec-weighted expected
/// return on a two-point, centered lottery matching volatility and skew.
/// These scenario adjustments to CAPM omit the equilibrium calibration.
pub fn evaluate_barberis_jin_wang_prospect_overhang_and_skew_anomaly<T: Real>(
    s: &BarberisJinWangProspectAnomalySpec<T>,
) -> BarberisJinWangProspectAnomalyReport<T> {
    let cgo = (s.current_price - s.reference_purchase_price) / s.reference_purchase_price;
    let alpha = s.prospect_diminishing_sensitivity_alpha;
    let gain = if cgo.val() > 0. {
        cgo.pow(alpha)
    } else {
        T::zero()
    };
    let pain = if cgo.val() < 0. {
        s.prospect_loss_aversion_lambda * (-cgo).pow(alpha)
    } else {
        T::zero()
    };
    let (low, high) =
        super::coherent_spectral_and_expectiles::moment_support(s.return_skewness, T::one());
    let weight = |p| prelec(p, s.prelec_probability_weighting_gamma, T::one());
    let drag = -s.return_volatility
        * (high * weight(-low / (high - low)) + low * weight(high / (high - low)));
    let under = s.mental_accounting_integration_b0 * (cgo + (gain - pain) * 0.25)
        / (T::one() + s.return_volatility.abs());
    let anomaly = under + drag;
    BarberisJinWangProspectAnomalyReport {
        capital_gains_overhang_cgo: cgo,
        prior_gain_cushion_utility: gain,
        prior_loss_pain_amplification: pain,
        lottery_skewness_overvaluation_drag: drag,
        disposition_effect_underreaction_alpha: under,
        bjw_equilibrium_expected_excess_return: s.capm_beta * s.equity_risk_premium + anomaly,
        bjw_anomaly_alpha_vs_capm: anomaly,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HartMasColellRegretMatchingPortfolioSpec<T: Real = f64> {
    pub strategy_payoff_history: Vec<[T; 3]>,
    pub realized_action_weights_history: Vec<[T; 3]>,
    /// Nonnegative policy multiplier on positive regrets before adding exploration.
    pub regret_inertia_mu: T,
    /// Nonnegative exploration score per strategy, in payoff units.
    pub exploration_epsilon: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HartMasColellRegretMatchingPortfolioReport<T: Real = f64> {
    /// Cumulative payoff difference for each fixed action, independent of policy parameters.
    pub cumulative_counterfactual_regrets: [T; 3],
    pub positive_regret_potentials: [T; 3],
    pub next_period_regret_matching_weights: [T; 3],
    pub weight_simplex_sum_error: T,
    pub blackwell_approachability_distance: T,
    pub hannan_external_regret_per_period: T,
    /// Payoff-range comparison for exponential weights. This need not
    /// bound the realized regret of an arbitrary supplied history.
    pub theoretical_no_regret_upper_bound: T,
}

/// External regret over paired observations, in payoff units. Choose the next
/// action in proportion to μ max(regret, 0) + ε. If all scores are zero,
/// including for an empty history, assign each strategy one third.
#[inline]
pub fn evaluate_hart_mascolell_regret_matching_allocation<T: Real>(
    s: &HartMasColellRegretMatchingPortfolioSpec<T>,
) -> HartMasColellRegretMatchingPortfolioReport<T> {
    let count = s.strategy_payoff_history.len();
    let mu = s.regret_inertia_mu;
    let eps = s.exploration_epsilon;
    if count != s.realized_action_weights_history.len()
        || s.realized_action_weights_history
            .iter()
            .any(|w| !probability_mass(w))
        || s.strategy_payoff_history
            .iter()
            .flatten()
            .any(|v| !v.all_lanes_finite())
        || mu.val() < 0.
        || !mu.all_lanes_finite()
        || eps.val() < 0.
        || !eps.all_lanes_finite()
    {
        let nan = T::from_f64(f64::NAN);
        return HartMasColellRegretMatchingPortfolioReport {
            cumulative_counterfactual_regrets: [nan; 3],
            positive_regret_potentials: [nan; 3],
            next_period_regret_matching_weights: [nan; 3],
            weight_simplex_sum_error: nan,
            blackwell_approachability_distance: nan,
            hannan_external_regret_per_period: nan,
            theoretical_no_regret_upper_bound: nan,
        };
    }
    let mut reg = [T::zero(); 3];
    let mut payoff_min = T::from_f64(f64::INFINITY);
    let mut payoff_max = T::from_f64(f64::NEG_INFINITY);
    for (pay, w) in s
        .strategy_payoff_history
        .iter()
        .zip(s.realized_action_weights_history.iter())
    {
        let realized = super::empirical_and_drawdown::dot(pay, w);
        for k in 0..3 {
            reg[k] += pay[k] - realized;
            payoff_min = payoff_min.min_val(pay[k]);
            payoff_max = payoff_max.max_val(pay[k]);
        }
    }
    let pos = reg.map(|r| r.max_val(T::zero()));
    let best = pos.iter().copied().fold(T::zero(), |a, b| a.max_val(b));
    // Remove a common policy scale before forming the sum of scores.
    let (strength, exploration) =
        if mu.val() >= 1. || (mu.val() > 0. && eps.same_value_and_risk(&T::zero())) {
            (T::one(), eps / mu)
        } else {
            (mu, eps)
        };
    let scale = (best.val() * strength.val()).max(exploration.val());
    let w = if scale == 0. {
        [T::from_f64(1. / 3.); 3]
    } else {
        let scores = pos.map(|p| strength * p / scale + exploration / scale);
        let mass = scores[0] + scores[1] + scores[2];
        scores.map(|x| x / mass)
    };
    let n_periods = count.max(1) as f64;
    let bound = if count == 0 {
        T::zero()
    } else {
        (payoff_max - payoff_min) * (2. * 3f64.ln() / n_periods).sqrt()
    };
    HartMasColellRegretMatchingPortfolioReport {
        cumulative_counterfactual_regrets: reg,
        positive_regret_potentials: pos,
        next_period_regret_matching_weights: w,
        weight_simplex_sum_error: w[0] + w[1] + w[2] - T::one(),
        blackwell_approachability_distance: column_norm(&pos) / n_periods,
        hannan_external_regret_per_period: best / n_periods,
        theoretical_no_regret_upper_bound: bound,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WakkerPrelecChoquetProspectSpec<T: Real = f64> {
    pub sorted_outcomes: [T; 4],
    pub state_probabilities: [T; 4],
    pub reference_point: T,
    pub prelec_curvature_alpha: T,
    pub prelec_elevation_beta: T,
    pub tk_value_exponent: T,
    pub loss_aversion_lambda: T,
    pub ambiguity_aversion_delta: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WakkerPrelecChoquetProspectReport<T: Real = f64> {
    /// Unique interior fixed point of w(p), undefined for unit curvature.
    pub prelec_inflection_fixed_point: T,
    pub prelec_weighted_tail_prob: T,
    pub expected_value_objective: T,
    pub rank_dependent_cpt_value: T,
    pub choquet_ambiguity_adjusted_value: T,
    pub ambiguity_valuation_discount: T,
    pub prospect_certainty_equivalent: T,
}

/// Rank-dependent utility on ascending outcomes with a single upper-tail
/// distortion. Ambiguity puts δ of the mass on the worst outcome. Unlike
/// split-tail CPT, the same rank rule applies on both sides of the reference.
#[inline]
pub fn evaluate_wakker_prelec_rdu_and_choquet_ambiguity<T: Real>(
    s: &WakkerPrelecChoquetProspectSpec<T>,
) -> WakkerPrelecChoquetProspectReport<T> {
    let p = s.state_probabilities;
    let alpha = s.prelec_curvature_alpha;
    let beta = s.prelec_elevation_beta;
    let nan = T::from_f64(f64::NAN);
    if !probability_mass(&p)
        || !s
            .sorted_outcomes
            .windows(2)
            .all(|pair| pair[0].val() <= pair[1].val())
        || !(alpha.val() > 0.
            && beta.val() > 0.
            && alpha.all_lanes_finite()
            && beta.all_lanes_finite())
    {
        return WakkerPrelecChoquetProspectReport {
            prelec_inflection_fixed_point: nan,
            prelec_weighted_tail_prob: nan,
            expected_value_objective: nan,
            rank_dependent_cpt_value: nan,
            choquet_ambiguity_adjusted_value: nan,
            ambiguity_valuation_discount: nan,
            prospect_certainty_equivalent: nan,
        };
    }
    let mut e = T::zero();
    let mut cpt = T::zero();
    let mut tail = T::zero();
    for (i, outcome) in s.sorted_outcomes.into_iter().enumerate() {
        if p[i].same_value_and_risk(&T::zero()) {
            continue;
        }
        e += p[i] * outcome;
        let lower = p[..i].iter().copied().fold(T::zero(), |a, b| a + b);
        let higher = p[i + 1..]
            .iter()
            .rev()
            .copied()
            .fold(T::zero(), |a, b| a + b);
        let mass = prelec_mass(higher, p[i], lower, alpha, beta);
        if i == 3 {
            tail = mass;
        }
        cpt += mass
            * prospect_value(
                outcome - s.reference_point,
                s.tk_value_exponent,
                s.tk_value_exponent,
                s.loss_aversion_lambda,
            );
    }
    let ce = s.reference_point
        + prospect_equivalent(
            cpt,
            s.tk_value_exponent,
            s.tk_value_exponent,
            s.loss_aversion_lambda,
        );
    let discount = s.ambiguity_aversion_delta * (e - s.sorted_outcomes[0]);
    WakkerPrelecChoquetProspectReport {
        prelec_inflection_fixed_point: if alpha.val() == 1. {
            nan
        } else {
            (-(beta.ln() / (T::one() - alpha)).exp()).exp()
        },
        prelec_weighted_tail_prob: tail,
        expected_value_objective: e,
        rank_dependent_cpt_value: cpt,
        choquet_ambiguity_adjusted_value: e - discount,
        ambiguity_valuation_discount: discount,
        prospect_certainty_equivalent: ce,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BrockHommesAdaptiveBeliefSpec<T: Real = f64> {
    pub initial_price_deviation: T,
    pub risk_free_rate: T,
    pub fundamentalist_damping_v1: T,
    pub chartist_trend_extrapolation_g: T,
    pub fundamentalist_info_cost_c1: T,
    pub intensity_of_choice_beta: T,
    pub fitness_memory_eta: T,
    pub risk_aversion_sigma2: T,
    pub shock_innovations: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BrockHommesAdaptiveBeliefReport<T: Real = f64> {
    pub terminal_fundamentalist_fraction: T,
    pub terminal_chartist_fraction: T,
    pub steady_state_jacobian_eigenvalue: T,
    pub critical_bifurcation_beta: T,
    pub terminal_price_deviation: T,
    pub price_deviation_trajectory: Vec<T>,
    pub chartist_fraction_trajectory: Vec<T>,
    /// Path RMS divided by innovation RMS. With no innovations report
    /// one for a flat zero path and infinity for a nonzero path.
    pub endogenous_excess_volatility_ratio: T,
}

/// Brock–Hommes accumulated profits with memory η. The unobserved price
/// lags repeat x₀. Initially the fundamentalist has paid one information
/// cost and the chartist has zero profit. Innovations enter R xₜ.
///
/// The price eigenvalue uses the stationary profit gap C/(1−η).
/// The critical intensity is zero if unstable at equal shares and
/// positive infinity if increasing intensity can never reach one.
/// At η=1 a positive cost favors chartists at any positive intensity.
pub fn evaluate_brock_hommes_adaptive_belief_switching<T: Real>(
    s: &BrockHommesAdaptiveBeliefSpec<T>,
) -> BrockHommesAdaptiveBeliefReport<T> {
    let r = T::one() + s.risk_free_rate;
    let v = s.fundamentalist_damping_v1;
    let g = s.chartist_trend_extrapolation_g;
    let beta = s.intensity_of_choice_beta;
    let cost = s.fundamentalist_info_cost_c1;
    let memory = s.fitness_memory_eta;
    let risk = crate::execution::positive_or(s.risk_aversion_sigma2, 1e-12);
    let fractions = |log_odds: T| {
        if log_odds.val() > 0. {
            let e = (-log_odds).exp();
            [e / (T::one() + e), T::one() / (T::one() + e)]
        } else {
            let e = log_odds.exp();
            [T::one() / (T::one() + e), e / (T::one() + e)]
        }
    };
    let mut x = s.initial_price_deviation;
    let mut prev = x;
    let mut lag = x;
    let mut gap = cost;
    let mut mix = fractions(beta * gap);
    let mut path = Vec::with_capacity(s.shock_innovations.len() + 1);
    let mut frac = Vec::with_capacity(s.shock_innovations.len());
    path.push(x);
    for &shock in &s.shock_innovations {
        // The realized return xₜ₋₁−R xₜ₋₂ multiplies the difference
        // in demands formed from xₜ₋₃. The common funding term cancels.
        gap = memory * gap + cost + (x - r * prev) * (g - v) * lag / risk;
        mix = fractions(beta * gap);
        lag = prev;
        prev = x;
        x = ((mix[0] * v + mix[1] * g) * x + shock) / r;
        path.push(x);
        frac.push(mix[1]);
    }
    let long_run = if memory.val() < 1. {
        fractions(beta * cost / (T::one() - memory))
    } else if (beta * cost).val() > 0. {
        [T::zero(), T::one()]
    } else {
        fractions(T::zero())
    };
    let eig = (long_run[0] * v + long_run[1] * g) / r;
    let critical = if (v + g).val() >= 2. * r.val() {
        T::zero()
    } else if g.val() <= r.val() || cost.val() <= 0. {
        T::from_f64(f64::INFINITY)
    } else {
        ((r - v) / (g - r)).ln() * (T::one() - memory) / cost
    };
    let norm = column_norm(&path[1..]);
    let shocks = column_norm(&s.shock_innovations);
    BrockHommesAdaptiveBeliefReport {
        terminal_fundamentalist_fraction: mix[0],
        terminal_chartist_fraction: mix[1],
        steady_state_jacobian_eigenvalue: eig,
        critical_bifurcation_beta: critical,
        terminal_price_deviation: x,
        price_deviation_trajectory: path,
        chartist_fraction_trajectory: frac,
        endogenous_excess_volatility_ratio: if shocks.val() > 0. {
            norm / shocks
        } else if norm.val() == 0. {
            T::one()
        } else {
            T::from_f64(f64::INFINITY)
        },
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SornetteLpplBubbleCrashSpec<T: Real = f64> {
    pub observation_times: Vec<T>,
    pub log_prices: Vec<T>,
    pub critical_time_tc: T,
    pub power_law_exponent_m: T,
    pub log_periodic_omega: T,
    pub expected_crash_drop_kappa: T,
    pub ridge_penalty: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SornetteLpplBubbleCrashReport<T: Real = f64> {
    pub linear_params_a_b_c1_c2: [T; 4],
    pub oscillation_amplitude_c: T,
    pub fitted_rmse: T,
    pub sornette_damping_parameter: T,
    pub terminal_crash_hazard_rate: T,
    pub cumulative_crash_probability: T,
}

// Reorthogonalize the design columns and carry their coefficient
// vectors with them. Use the augmented-design inner product directly so
// the derivative with respect to the ridge is defined even at zero.
pub(super) fn fit_columns<T: Real, const N: usize>(rows: &[[T; N]], y: &[T], ridge: T) -> [T; N] {
    use super::empirical_and_drawdown::dot;
    let penalty = |a: &[T; N], b: &[T; N]| {
        let terms = std::array::from_fn::<_, N, _>(|i| {
            (ql_ad::ScaledJetCoeff::from_f64(1.), [ridge, a[i], b[i]])
        });
        T::sum_products(&terms)
    };
    let mut basis = Vec::<(Vec<T>, [T; N])>::new();
    let mut p = [T::zero(); N];
    for j in 0..N {
        let scale = rows
            .iter()
            .fold(ridge.val().sqrt(), |s, row| s.max(row[j].val().abs()));
        if scale == 0. {
            continue;
        }
        let mut v: Vec<_> = rows.iter().map(|row| row[j] / scale).collect();
        let mut a = [T::zero(); N];
        a[j] = T::from_f64(scale.recip());
        for _ in 0..2 {
            for (q, b) in &basis {
                let w = dot(q, &v) + penalty(&a, b);
                for (x, &u) in v.iter_mut().zip(q) {
                    *x -= w * u;
                }
                for i in 0..N {
                    a[i] -= w * b[i];
                }
            }
        }
        let norm2 = dot(&v, &v) + penalty(&a, &a);
        if norm2.val() <= (64. * f64::EPSILON).powi(2) && ridge.val() == 0. {
            continue;
        }
        let norm = norm2.sqrt();
        for x in &mut v {
            *x /= norm;
        }
        let score = dot(&v, y);
        for i in 0..N {
            a[i] /= norm;
            p[i] += a[i] * score;
        }
        basis.push((v, a));
    }
    p
}

struct LpplSlice<T> {
    log_offset: T,
    oscillation: T,
    drift: T,
    increment: T,
}

// Log price minus A, its time derivative, and its increment through t_c.
// Coefficients multiply cos(ω log τ) and sin(ω log τ), τ=t_c−t.
fn lppl_slice<T: Real>(tau: T, horizon: T, m: T, omega: T, [b, c1, c2]: [T; 3]) -> LpplSlice<T> {
    if tau.val() <= 0. {
        return LpplSlice {
            log_offset: T::zero(),
            oscillation: T::zero(),
            drift: T::zero(),
            increment: T::zero(),
        };
    }
    let log_tau = tau.ln();
    let power = (m * log_tau).exp();
    let angle = omega * log_tau;
    let (sin, cos) = (angle.sin(), angle.cos());
    let oscillation = c1 * cos + c2 * sin;
    let slope = c2 * cos - c1 * sin;
    let log_offset = power * (b + oscillation);
    let drift = -((m - 1.) * log_tau).exp() * (m * (b + oscillation) + omega * slope);
    let increment = if horizon.val() >= tau.val() {
        -log_offset
    } else {
        let shift = if horizon.val() > 0.5 * tau.val() {
            (tau - horizon).ln() - log_tau
        } else {
            (-horizon.max_val(T::zero()) / tau).ln_1p()
        };
        // Rotate the harmonic directly. Subtracting levels would lose
        // short-horizon changes, particularly for a large intercept A.
        let phase = omega * shift;
        let s = (phase * 0.5).sin();
        let delta = slope * phase.sin() - oscillation * 2. * s * s;
        log_offset * (m * shift).exp_m1() + power * (m * shift).exp() * delta
    };
    LpplSlice {
        log_offset,
        oscillation,
        drift,
        increment,
    }
}

fn damping_ratio<T: Real>(trend: T, oscillation: T) -> T {
    if oscillation.val() != 0. {
        (trend / oscillation).abs()
    } else if trend.val() != 0. {
        T::from_f64(f64::INFINITY)
    } else {
        T::zero()
    }
}

/// Fit A, B and the two harmonic coefficients at fixed nonlinear parameters.
/// At zero ridge, omit dependent columns in their input order.
/// The empirical damping statistic uses m|B|/(ω|C|). The hazard follows
/// the same pre-critical price curve as the direct JLS report.
pub fn calibrate_sornette_lppl_bubble_and_crash_hazard<T: Real>(
    s: &SornetteLpplBubbleCrashSpec<T>,
) -> SornetteLpplBubbleCrashReport<T> {
    let n = s.observation_times.len();
    if n == 0
        || n != s.log_prices.len()
        || s.observation_times
            .iter()
            .chain(&s.log_prices)
            .any(|x| !x.all_lanes_finite())
    {
        let nan = T::from_f64(f64::NAN);
        return SornetteLpplBubbleCrashReport {
            linear_params_a_b_c1_c2: [nan; 4],
            oscillation_amplitude_c: nan,
            fitted_rmse: nan,
            sornette_damping_parameter: nan,
            terminal_crash_hazard_rate: nan,
            cumulative_crash_probability: nan,
        };
    }
    let rows: Vec<_> = s
        .observation_times
        .iter()
        .map(|&t| {
            let dt = s.critical_time_tc - t;
            if dt.val() <= 0. {
                return [T::one(), T::zero(), T::zero(), T::zero()];
            }
            let log_tau = dt.ln();
            let x = (s.power_law_exponent_m * log_tau).exp();
            let th = s.log_periodic_omega * log_tau;
            [T::one(), x, x * th.cos(), x * th.sin()]
        })
        .collect();
    let p = fit_columns(&rows, &s.log_prices, s.ridge_penalty.max_val(T::zero()));
    let residuals: Vec<_> = rows
        .iter()
        .zip(&s.log_prices)
        .map(|(z, &y)| p[0] + p[1] * z[1] + p[2] * z[2] + p[3] * z[3] - y)
        .collect();
    let c = column_norm(&p[2..]);
    let m = s.power_law_exponent_m;
    let omega = s.log_periodic_omega;
    let kappa = crate::execution::positive_or(s.expected_crash_drop_kappa, 1e-12);
    let eval = |t: T, dt: T| lppl_slice(s.critical_time_tc - t, dt, m, omega, [p[1], p[2], p[3]]);
    let t0 = s.observation_times[0];
    let tn = s.observation_times[n - 1];
    let drift = eval(tn, T::zero()).drift;
    let change = eval(t0, tn - t0).increment;
    SornetteLpplBubbleCrashReport {
        linear_params_a_b_c1_c2: p,
        oscillation_amplitude_c: c,
        fitted_rmse: column_norm(&residuals) / (n as f64).sqrt(),
        sornette_damping_parameter: damping_ratio(m * p[1], omega * c),
        terminal_crash_hazard_rate: drift.max_val(T::zero()) / kappa,
        cumulative_crash_probability: -(-change.max_val(T::zero()) / kappa).exp_m1(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SornetteJlsLpplCrashHazardSpec<T: Real = f64> {
    pub current_time_t: T,
    pub critical_time_tc: T,
    pub horizon_dt: T,
    pub peak_log_price_a: T,
    pub power_law_slope_b: T,
    pub log_periodic_amp_c: T,
    pub critical_exponent_m: T,
    pub log_periodic_omega: T,
    pub phase_phi: T,
    pub crash_loss_kappa: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SornetteJlsLpplCrashHazardReport<T: Real = f64> {
    pub lppl_fitted_price: T,
    pub instantaneous_crash_hazard: T,
    pub horizon_cumulative_crash_prob: T,
    pub jls_damping_validity_ratio: T,
    pub log_periodic_oscillation_term: T,
    pub rational_bubble_excess_return: T,
    pub expected_crash_adjusted_return: T,
}

/// JLS with 0 < m < 1, B < 0 and positive κ. A validity ratio of at
/// least one ensures nonnegative hazard throughout the bubble. Otherwise
/// positive-part rates and integrated hazards are diagnostics only.
/// The bubble ends at t_c. After that point the fitted price stays at
/// exp(A) and no additional crash probability accrues. Since μ=κh,
/// the expected excess return including the crash is zero.
#[inline]
pub fn evaluate_sornette_jls_lppl_crash_hazard<T: Real>(
    s: &SornetteJlsLpplCrashHazardSpec<T>,
) -> SornetteJlsLpplCrashHazardReport<T> {
    let m = s.critical_exponent_m;
    let omega = s.log_periodic_omega;
    let b = s.power_law_slope_b;
    let c = s.log_periodic_amp_c;
    let point = lppl_slice(
        s.critical_time_tc - s.current_time_t,
        s.horizon_dt,
        m,
        omega,
        [b, c * s.phase_phi.cos(), c * s.phase_phi.sin()],
    );
    let drift = point.drift.max_val(T::zero());
    SornetteJlsLpplCrashHazardReport {
        lppl_fitted_price: (s.peak_log_price_a + point.log_offset).exp(),
        instantaneous_crash_hazard: drift / s.crash_loss_kappa,
        horizon_cumulative_crash_prob: -(-point.increment.max_val(T::zero()) / s.crash_loss_kappa)
            .exp_m1(),
        jls_damping_validity_ratio: damping_ratio(m * b, c * column_norm(&[m, omega])),
        log_periodic_oscillation_term: point.oscillation,
        rational_bubble_excess_return: drift,
        expected_crash_adjusted_return: T::zero(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoucaultVanDerMerweLobLiquidityLvarSpec<T: Real = f64> {
    pub mid_price: T,
    /// Annualized fractional volatility, on a 252-session basis.
    pub fundamental_volatility: T,
    pub informed_trader_share_pi: T,
    /// Exponential order-size rate in inverse shares.
    pub exponential_order_size_rate_lambda: T,
    /// Processing fee per share as a fraction of mid.
    pub order_processing_fee_c: T,
    pub position_notional: T,
    pub mean_relative_bid_ask_spread: T,
    pub std_relative_bid_ask_spread: T,
    pub spread_tail_scaling_a: T,
    pub confidence_z_alpha: T,
    pub liquidation_horizon_days: T,
    pub market_adv_notional: T,
    /// Fractional impact charge at unit participation.
    pub permanent_impact_gamma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoucaultVanDerMerweLobLiquidityLvarReport<T: Real = f64> {
    pub glosten_sandas_small_trade_half_spread: T,
    /// Illustrative marginal price change per additional share.
    pub glosten_sandas_marginal_slope: T,
    /// Scenario depth in shares, equal to expected uninformed order volume.
    pub equilibrium_quoted_ask_depth_q: T,
    pub pure_market_risk_var: T,
    pub exogenous_spread_liquidity_cost: T,
    pub endogenous_market_impact_cost: T,
    pub total_liquidity_adjusted_var_lvar: T,
    pub liquidity_share_of_total_lvar: T,
}

/// Spread and impact charges use absolute cash notional. Assume equal
/// participation across D trading days. Impact is γ |N| √(|N|/(ADV D)),
/// independent of the units used for the order book.
///
/// The illustrative book assumes depth Q=(1−π)/λ and attributes fraction
/// π of the observed half-spread to information. For exponential sizes the
/// expected size crossing q is q+1/λ. Calibrate the linear adverse component
/// at Q, so the marginal ask premium there equals half the spread plus fees.
/// This scenario does not estimate a book from orders.
#[inline]
pub fn evaluate_foucault_vandermerwe_lob_schedule_and_lvar<T: Real>(
    s: &FoucaultVanDerMerweLobLiquidityLvarSpec<T>,
) -> FoucaultVanDerMerweLobLiquidityLvarReport<T> {
    let pi = s.informed_trader_share_pi;
    let rate = s.exponential_order_size_rate_lambda;
    let half_quote = s.mean_relative_bid_ask_spread * 0.5;
    let nan = T::from_f64(f64::NAN);
    let (half, slope, depth) =
        if (0.0..=1.0).contains(&pi.val()) && rate.val() > 0. && s.mid_price.val() > 0. {
            let info = s.mid_price * half_quote * pi / (T::from_f64(2.) - pi);
            (
                s.mid_price * (s.order_processing_fee_c + (T::one() - pi) * half_quote) + info,
                info * rate,
                (T::one() - pi) / rate,
            )
        } else {
            (nan, nan, nan)
        };
    let size = s.position_notional.abs();
    let days = s.liquidation_horizon_days;
    let adv = s.market_adv_notional;
    let pure = size * s.fundamental_volatility * s.confidence_z_alpha * (days / 252.).sqrt();
    let exo = size
        * (half_quote
            + s.spread_tail_scaling_a * s.std_relative_bid_ask_spread * 0.5
            + s.order_processing_fee_c);
    let impact = if size.val() == 0. {
        T::zero()
    } else if days.val() > 0. && adv.val() > 0. && s.permanent_impact_gamma.val() >= 0. {
        s.permanent_impact_gamma * size * (size.sqrt() / adv.sqrt() / days.sqrt())
    } else {
        nan
    };
    let total = pure + exo + impact;
    FoucaultVanDerMerweLobLiquidityLvarReport {
        glosten_sandas_small_trade_half_spread: half,
        glosten_sandas_marginal_slope: slope,
        equilibrium_quoted_ask_depth_q: depth,
        pure_market_risk_var: pure,
        exogenous_spread_liquidity_cost: exo,
        endogenous_market_impact_cost: impact,
        total_liquidity_adjusted_var_lvar: total,
        liquidity_share_of_total_lvar: if total.val() == 0. {
            T::zero()
        } else {
            (exo + impact) / total
        },
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OharaGlostenMilgromSequentialSpec<T: Real = f64> {
    pub low_value_vl: T,
    pub high_value_vh: T,
    pub initial_prior_p0: T,
    pub informed_trader_fraction_mu: T,
    pub informed_signal_accuracy_theta: T,
    pub dealer_inventory_gamma: T,
    pub signed_order_flow: Vec<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OharaGlostenMilgromSequentialReport<T: Real = f64> {
    pub initial_glosten_milgrom_ask: T,
    pub initial_glosten_milgrom_bid: T,
    pub initial_adverse_selection_spread: T,
    pub terminal_posterior_belief_p: T,
    pub terminal_adverse_selection_spread: T,
    pub terminal_dealer_inventory: T,
    pub inventory_skewed_reservation_mid: T,
    pub information_learning_entropy_reduction: T,
}

#[inline]
pub fn evaluate_ohara_glosten_milgrom_sequential_spread<T: Real>(
    s: &OharaGlostenMilgromSequentialSpec<T>,
) -> OharaGlostenMilgromSequentialReport<T> {
    let d = s.high_value_vh - s.low_value_vl;
    let mu = s.informed_trader_fraction_mu;
    let half = (T::one() - mu) * 0.5;
    let high = mu * s.informed_signal_accuracy_theta + half;
    let low = mu * (T::one() - s.informed_signal_accuracy_theta) + half;
    // Keep both posterior masses. The larger one may round to one while
    // the smaller one still determines a representable spread.
    let quotes = |p: T, q: T| {
        if p.val() == 0. || q.val() == 0. {
            return (p, p, T::zero());
        }
        let buy = p * high + q * low;
        let sell = p * low + q * high;
        let signal = mu * (s.informed_signal_accuracy_theta * 2. - 1.);
        let spread = d * signal * (p / buy) * (q / sell);
        (p * high / buy, p * low / sell, spread)
    };
    let entropy = |p: T, q: T| {
        let small = p.min_val(q);
        if small.val() == 0. {
            T::zero()
        } else {
            -(small * small.ln() + (T::one() - small) * (-small).ln_1p())
        }
    };
    let mut p = s.initial_prior_p0;
    let mut q = T::one() - p;
    let initial_entropy = entropy(p, q);
    let (a0, b0, spread0) = quotes(p, q);
    let mut inventory = T::zero();
    let mut odds = if p.val() > 0. && p.val() < 1. {
        Some(p.ln() - (-p).ln_1p())
    } else {
        None
    };
    for &flow in &s.signed_order_flow {
        inventory -= flow;
        let Some(log_odds) = odds else {
            continue;
        };
        // Mix buy and sell posteriors with weights (1 ± flow)/2. Carry
        // the log odds so a long streak can subsequently be reversed.
        let buy = (T::one() + flow) * (p * low + q * high);
        let sell = (T::one() - flow) * (p * high + q * low);
        let hi = buy * high + sell * low;
        let lo = buy * low + sell * high;
        if hi.val() == 0. || lo.val() == 0. {
            p = if hi.val() == 0. { T::zero() } else { T::one() };
            q = T::one() - p;
            odds = None;
        } else {
            let next = log_odds + (hi.ln() - lo.ln());
            let e = (-next.abs()).exp();
            let norm = T::one() + e;
            (p, q) = if next.val() >= 0. {
                (T::one() / norm, e / norm)
            } else {
                (e / norm, T::one() / norm)
            };
            odds = Some(next);
        }
    }
    let (_, _, spread) = quotes(p, q);
    let mid = s.low_value_vl + p * d - s.dealer_inventory_gamma * d * d * p * q * inventory;
    OharaGlostenMilgromSequentialReport {
        initial_glosten_milgrom_ask: s.low_value_vl + a0 * d,
        initial_glosten_milgrom_bid: s.low_value_vl + b0 * d,
        initial_adverse_selection_spread: spread0,
        terminal_posterior_belief_p: p,
        terminal_adverse_selection_spread: spread,
        terminal_dealer_inventory: inventory,
        inventory_skewed_reservation_mid: mid,
        information_learning_entropy_reduction: initial_entropy - entropy(p, q),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoucaultKyleEkopPinSpec<T: Real = f64> {
    pub prior_price_p0: T,
    pub insider_valuation_v: T,
    pub fundamental_std_sigma_v: T,
    pub noise_order_std_sigma_u: T,
    pub event_prob_alpha: T,
    pub bad_news_prob_delta: T,
    pub informed_arrival_mu: T,
    pub uninformed_buy_eps_b: T,
    pub uninformed_sell_eps_s: T,
    pub observed_buys_b: T,
    pub observed_sells_s: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoucaultKyleEkopPinReport<T: Real = f64> {
    pub kyle_insider_intensity_beta: T,
    pub kyle_illiquidity_lambda: T,
    /// Market depth 1/λ in shares per price unit.
    pub kyle_market_depth_inverse: T,
    pub optimal_insider_order_size: T,
    /// Expected profit conditional on the supplied insider valuation.
    pub expected_insider_profit: T,
    pub post_trade_fundamental_variance: T,
    pub ekop_pin_probability: T,
    pub posterior_event_probability: T,
}

#[inline]
pub fn evaluate_foucault_kyle_lambda_and_ekop_pin<T: Real>(
    s: &FoucaultKyleEkopPinSpec<T>,
) -> FoucaultKyleEkopPinReport<T> {
    let b = s.noise_order_std_sigma_u / s.fundamental_std_sigma_v;
    let l = (s.fundamental_std_sigma_v / s.noise_order_std_sigma_u) * 0.5;
    let d = s.insider_valuation_v - s.prior_price_p0;
    let eb = s.uninformed_buy_eps_b;
    let es = s.uninformed_sell_eps_s;
    let mu = s.informed_arrival_mu;
    // Lin–Ke factorization drops the common Poisson terms.
    let log_no_news = |count: T, intensity: T| {
        if intensity.val() == 0. {
            if count.val() == 0. {
                T::zero()
            } else {
                T::from_f64(f64::NEG_INFINITY)
            }
        } else {
            let log_ratio = if (mu.val() / intensity.val()).is_infinite() {
                mu.ln() - intensity.ln() + (intensity / mu).ln_1p()
            } else {
                (mu / intensity).ln_1p()
            };
            -count * log_ratio
        }
    };
    let buys = log_no_news(s.observed_buys_b, eb);
    let sells = log_no_news(s.observed_sells_s, es);
    let alpha = s.event_prob_alpha;
    let delta = s.bad_news_prob_delta;
    // A fixed zero event or direction stays impossible even if the other
    // prior parameter is active on a reverse tape.
    let prior = if alpha.same_value_and_risk(&T::zero()) {
        [T::one(), T::zero(), T::zero()]
    } else if delta.same_value_and_risk(&T::zero()) {
        [T::one() - alpha, T::zero(), alpha]
    } else if delta.same_value_and_risk(&T::one()) {
        [T::one() - alpha, alpha, T::zero()]
    } else {
        [T::one() - alpha, alpha * delta, alpha * (T::one() - delta)]
    };
    let (post, _) = bayes_step(prior, [buys + sells, buys - mu, sells - mu]);
    let total = alpha * mu + eb + es;
    let pin = if total.val() == 0. {
        T::zero()
    } else {
        alpha * mu / total
    };
    FoucaultKyleEkopPinReport {
        kyle_insider_intensity_beta: b,
        kyle_illiquidity_lambda: l,
        kyle_market_depth_inverse: b * 2.,
        optimal_insider_order_size: b * d,
        expected_insider_profit: T::from_f64(0.5) * b * d * d,
        post_trade_fundamental_variance: s.fundamental_std_sigma_v
            * 0.5
            * s.fundamental_std_sigma_v,
        ekop_pin_probability: pin,
        posterior_event_probability: post[1] + post[2],
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PottersBouchaudStieltjesRieSpec<T: Real = f64> {
    pub sample_eigenvalues: Vec<T>,
    pub aspect_ratio_q: T,
    pub stieltjes_bandwidth_eta: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PottersBouchaudStieltjesRieReport<T: Real = f64> {
    pub rie_shrunk_eigenvalues: Vec<T>,
    pub sample_min_eigenvalue: T,
    pub rie_min_eigenvalue: T,
    pub sample_condition_number: T,
    pub rie_condition_number: T,
    pub trace_conservation_error: T,
    pub markowitz_oos_variance_inflation_factor: T,
    /// Fractional reduction in the largest reciprocal eigenvalue.
    /// This spectral diagnostic uses no out-of-sample portfolio returns.
    pub inverse_variance_portfolio_risk_reduction: T,
}

/// Bun, Bouchaud & Potters (2016), Eq. (6.26), with the full empirical
/// Stieltjes transform and relative bandwidth η λᵢ/√N. The report retains
/// its trace normalization and 50% blend toward the sample mean eigenvalue.
#[inline]
pub fn evaluate_potters_bouchaud_stieltjes_rie_shrinkage<T: Real>(
    s: &PottersBouchaudStieltjesRieSpec<T>,
) -> PottersBouchaudStieltjesRieReport<T> {
    let n = s.sample_eigenvalues.len();
    if n == 0 {
        return PottersBouchaudStieltjesRieReport {
            rie_shrunk_eigenvalues: Vec::new(),
            sample_min_eigenvalue: T::zero(),
            rie_min_eigenvalue: T::zero(),
            sample_condition_number: T::zero(),
            rie_condition_number: T::zero(),
            trace_conservation_error: T::zero(),
            markowitz_oos_variance_inflation_factor: T::zero(),
            inverse_variance_portfolio_risk_reduction: T::zero(),
        };
    }
    let eigenvalues = &s.sample_eigenvalues;
    let n = n as f64;
    let width = s.stieltjes_bandwidth_eta / n.sqrt();
    let q = s.aspect_ratio_q;
    let minimum = eigenvalues.iter().copied().reduce(T::min_val).unwrap();
    let maximum = eigenvalues.iter().copied().reduce(T::max_val).unwrap();
    let unit = maximum.val();

    // For z=λᵢ−iηᵢ, 1−q+q z g(z) = 1 + q/N Σ λⱼ/(z−λⱼ).
    // Remove a common modulus scale for narrow kernels. It cancels
    // under trace normalization, including in the derivatives.
    let common = if width.val() < q.val() {
        width.val() / q.val()
    } else {
        1.
    };
    let mut trace = T::zero();
    let mut raw = T::zero();
    let mut shrunk = Vec::with_capacity(eigenvalues.len());
    for &lambda in eigenvalues {
        let mut re = T::from_f64(common);
        let mut im = T::zero();
        for &other in eigenvalues {
            let pair = lambda.val().max(other.val());
            let gap = (lambda - other) / pair;
            let eta = (lambda / pair) * width;
            let local = gap.val().abs().max(eta.val());
            let x = gap / local;
            let y = eta / local;
            let weight = (q * common / local) * (other / pair) / (x * x + y * y) / n;
            re += weight * x;
            im += weight * y;
        }
        let scaled = lambda / unit;
        let clean = scaled / (re * re + im * im);
        trace += scaled;
        raw += clean;
        shrunk.push(clean);
    }
    let factor = trace / raw;
    let mean = trace / n;
    let mut residual = T::zero();
    for x in &mut shrunk {
        *x = (*x * factor + mean) * 0.5;
        residual += *x;
        *x = *x * unit;
    }
    let low = shrunk.iter().copied().reduce(T::min_val).unwrap();
    let high = shrunk.iter().copied().reduce(T::max_val).unwrap();
    PottersBouchaudStieltjesRieReport {
        rie_shrunk_eigenvalues: shrunk,
        sample_min_eigenvalue: minimum,
        rie_min_eigenvalue: low,
        sample_condition_number: maximum / minimum,
        rie_condition_number: high / low,
        trace_conservation_error: (residual - trace).abs() * unit,
        markowitz_oos_variance_inflation_factor: T::one() / (T::one() - q),
        inverse_variance_portfolio_risk_reduction: T::one() - minimum / low,
    }
}

/// Checked Potters-Bouchaud Stieltjes RIE eigenvalue shrinkage evaluator with AD tape rollback on error.
#[inline]
pub fn try_evaluate_potters_bouchaud_stieltjes_rie_shrinkage<T: Real>(
    s: &PottersBouchaudStieltjesRieSpec<T>,
) -> Result<PottersBouchaudStieltjesRieReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if s.sample_eigenvalues.is_empty()
            || !s.aspect_ratio_q.all_lanes_finite()
            || !s.stieltjes_bandwidth_eta.all_lanes_finite()
            || !(0.0..1.0).contains(&s.aspect_ratio_q.val())
            || s.stieltjes_bandwidth_eta.val() <= 0.0
            || s.sample_eigenvalues
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() <= 0.0)
        {
            return Err("invalid Potters-Bouchaud RIE shrinkage specification");
        }
        let r = evaluate_potters_bouchaud_stieltjes_rie_shrinkage(s);
        if [
            r.sample_min_eigenvalue,
            r.rie_min_eigenvalue,
            r.sample_condition_number,
            r.rie_condition_number,
            r.trace_conservation_error,
            r.markowitz_oos_variance_inflation_factor,
            r.inverse_variance_portfolio_risk_reduction,
        ]
        .iter()
        .chain(&r.rie_shrunk_eigenvalues)
        .any(|x| !x.all_lanes_finite())
        {
            return Err("non-finite RIE shrinkage output");
        }
        Ok(r)
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct TsayEgarchHamiltonRegimeSpec<T: Real = f64> {
    pub returns: Vec<T>,
    pub initial_variance: T,
    pub egarch_omega: T,
    pub egarch_alpha: T,
    pub egarch_leverage_gamma: T,
    pub egarch_beta: T,
    pub calm_mean: T,
    pub calm_vol: T,
    pub crisis_mean: T,
    pub crisis_vol: T,
    pub stay_calm_p00: T,
    pub stay_crisis_p11: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TsayEgarchHamiltonRegimeReport<T: Real = f64> {
    pub terminal_egarch_log_variance: T,
    pub terminal_egarch_volatility: T,
    /// Signed ratio of negative to positive shock-magnitude slopes in log variance. NaN for a zero denominator.
    pub egarch_negative_shock_asymmetry_ratio: T,
    pub ergodic_crisis_probability: T,
    pub terminal_filtered_crisis_probability: T,
    /// Standard deviation of the two Gaussian emissions at the terminal filtered probabilities.
    pub regime_blended_conditional_vol: T,
    pub hamilton_filter_log_likelihood: T,
}

// Normalize over states with positive prior mass. A very likely observation
// under an impossible state must not underflow every feasible likelihood.
fn bayes_step<T: Real, const N: usize>(prior: [T; N], log_likelihood: [T; N]) -> ([T; N], T) {
    let shift = (0..N)
        .filter(|&i| prior[i].val() > 0.)
        .map(|i| log_likelihood[i].val())
        .fold(f64::NEG_INFINITY, f64::max);
    let terms = std::array::from_fn::<_, N, _>(|i| {
        // Retain a possible one-sided prior derivative at a boundary.
        if prior[i].same_value_and_risk(&T::zero()) {
            T::zero()
        } else {
            prior[i] * (log_likelihood[i] - shift).exp()
        }
    });
    let total = terms.iter().copied().fold(T::zero(), |a, b| a + b);
    (terms.map(|x| x / total), total.ln() + shift)
}

#[inline]
pub fn evaluate_tsay_egarch_and_hamilton_markov_switching<T: Real>(
    s: &TsayEgarchHamiltonRegimeSpec<T>,
) -> TsayEgarchHamiltonRegimeReport<T> {
    let mut lh = s.initial_variance.ln();
    let mut ll = T::zero();
    let enter = T::one() - s.stay_calm_p00;
    let leave = T::one() - s.stay_crisis_p11;
    let absorbing = if s.stay_calm_p00.same_value_and_risk(&T::one()) && leave.val() > 0. {
        Some([T::one(), T::zero()])
    } else if s.stay_crisis_p11.same_value_and_risk(&T::one()) && enter.val() > 0. {
        Some([T::zero(), T::one()])
    } else {
        None
    };
    let mut probabilities =
        absorbing.unwrap_or_else(|| [leave / (enter + leave), enter / (enter + leave)]);
    let ergodic_pc = probabilities[1];
    let log_norm =
        [s.calm_vol, s.crisis_vol].map(|vol| vol.ln() + 0.5 * std::f64::consts::TAU.ln());
    let sqrt_2_over_pi = T::from_f64((2.0 / std::f64::consts::PI).sqrt());
    for &r in &s.returns {
        let z = r / (lh * 0.5).exp();
        lh = s.egarch_omega
            + s.egarch_beta * lh
            + s.egarch_alpha * (z.abs() - sqrt_2_over_pi)
            + s.egarch_leverage_gamma * z;
        let [p0, p1] = probabilities;
        let predicted = absorbing.unwrap_or_else(|| {
            [
                s.stay_calm_p00 * p0 + leave * p1,
                enter * p0 + s.stay_crisis_p11 * p1,
            ]
        });
        let calm = (r - s.calm_mean) / s.calm_vol;
        let crisis = (r - s.crisis_mean) / s.crisis_vol;
        let (updated, log_density) = bayes_step(
            predicted,
            [
                -log_norm[0] - calm * calm * 0.5,
                -log_norm[1] - crisis * crisis * 0.5,
            ],
        );
        probabilities = updated;
        ll += log_density;
    }
    let [p0, pc] = probabilities;
    let positive_slope = s.egarch_alpha + s.egarch_leverage_gamma;
    // Law of total variance, including the distance between regime means.
    let vol = if p0.val() >= 0. && pc.val() >= 0. {
        super::empirical_and_drawdown::weighted_norm([
            (p0, s.calm_vol),
            (pc, s.crisis_vol),
            (p0 * pc, s.calm_mean - s.crisis_mean),
        ])
    } else {
        T::from_f64(f64::NAN)
    };
    TsayEgarchHamiltonRegimeReport {
        terminal_egarch_log_variance: lh,
        terminal_egarch_volatility: (lh * 0.5).exp(),
        egarch_negative_shock_asymmetry_ratio: if positive_slope.val() == 0. {
            T::from_f64(f64::NAN)
        } else {
            (s.egarch_alpha - s.egarch_leverage_gamma) / positive_slope
        },
        ergodic_crisis_probability: ergodic_pc,
        terminal_filtered_crisis_probability: pc,
        regime_blended_conditional_vol: vol,
        hamilton_filter_log_likelihood: ll,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TsayGjrDccGarchSpec<T: Real = f64> {
    pub bivariate_returns: Vec<[T; 2]>,
    pub omega: [T; 2],
    pub alpha: [T; 2],
    pub gjr_gamma: [T; 2],
    pub beta: [T; 2],
    pub unconditional_corr: T,
    pub dcc_a: T,
    pub dcc_b: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TsayGjrDccGarchReport<T: Real = f64> {
    pub unconditional_var_asset1: T,
    pub unconditional_var_asset2: T,
    pub terminal_gjr_vol_asset1: T,
    pub terminal_gjr_vol_asset2: T,
    pub news_impact_asymmetry_ratio: T,
    pub terminal_dcc_correlation: T,
    pub terminal_equal_weight_portfolio_vol: T,
    pub dcc_persistence_sum: T,
}

#[inline]
pub fn evaluate_tsay_gjr_and_dcc_garch_dynamic_correlation<T: Real>(
    s: &TsayGjrDccGarchSpec<T>,
) -> TsayGjrDccGarchReport<T> {
    let h0 = s.omega[0] / (T::one() - s.alpha[0] - s.gjr_gamma[0] / T::from_f64(2.0) - s.beta[0]);
    let h1 = s.omega[1] / (T::one() - s.alpha[1] - s.gjr_gamma[1] / T::from_f64(2.0) - s.beta[1]);
    let mut h = [h0, h1];
    let mut q_diag = [T::one(); 2];
    let mut q12 = s.unconditional_corr;
    let base = T::one() - s.dcc_a - s.dcc_b;
    for r in &s.bivariate_returns {
        let z = [r[0] / h[0].sqrt(), r[1] / h[1].sqrt()];
        q12 = base * s.unconditional_corr + s.dcc_a * z[0] * z[1] + s.dcc_b * q12;
        for i in 0..2 {
            q_diag[i] = base + s.dcc_a * z[i] * z[i] + s.dcc_b * q_diag[i];
            let loss = (-r[i]).max_val(T::zero());
            h[i] = s.omega[i]
                + s.alpha[i] * r[i] * r[i]
                + s.gjr_gamma[i] * loss * loss
                + s.beta[i] * h[i];
        }
    }
    let [vol0, vol1] = h.map(Real::sqrt);
    // Engle (2002), Eq. 21 normalizes Q by its own diagonal.
    let corr = (q12 / q_diag[0].sqrt() / q_diag[1].sqrt())
        .max_val(-T::one())
        .min_val(T::one());
    // Normalize before squaring so both large units and hedged returns survive.
    let scale = vol0.val().max(vol1.val());
    let portfolio_vol = if scale == 0. {
        T::zero()
    } else {
        let difference = (vol0 - vol1) / scale;
        let variance =
            difference * difference + (T::one() + corr) * (vol0 / scale) * (vol1 / scale) * 2.;
        variance.sqrt() * 0.5 * scale
    };
    TsayGjrDccGarchReport {
        unconditional_var_asset1: h0,
        unconditional_var_asset2: h1,
        terminal_gjr_vol_asset1: vol0,
        terminal_gjr_vol_asset2: vol1,
        news_impact_asymmetry_ratio: (s.alpha[0] + s.gjr_gamma[0]) / s.alpha[0],
        terminal_dcc_correlation: corr,
        terminal_equal_weight_portfolio_vol: portfolio_vol,
        dcc_persistence_sum: s.dcc_a + s.dcc_b,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GarleanuPedersenDynamicAimSpec<T: Real = f64> {
    pub current_weights: [T; 2],
    pub fast_alpha_signal: [T; 2],
    pub slow_alpha_signal: [T; 2],
    pub fast_decay_phi: T,
    pub slow_decay_phi: T,
    pub covariance_2x2: [[T; 2]; 2],
    pub risk_aversion_gamma: T,
    pub transaction_cost_lambda: T,
    pub discount_rate_rho: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GarleanuPedersenDynamicAimReport<T: Real = f64> {
    pub optimal_trading_speed_a: T,
    pub fast_signal_attenuation_weight: T,
    pub slow_signal_attenuation_weight: T,
    pub markowitz_unconstrained_target: [T; 2],
    pub aim_portfolio_weights: [T; 2],
    pub optimal_next_weights: [T; 2],
    pub single_step_transaction_cost: T,
    /// Discounted one-period reward improvement versus no trade, less immediate cost.
    pub expected_net_utility_gain: T,
}

/// Gârleanu & Pedersen (2013), Eqs. (5) and (9). The policy includes future
/// alpha decay. The gain compares the current trade to holding still and
/// excludes both continuation values. Invalid panels return NaNs.
#[inline]
pub fn evaluate_garleanu_pedersen_dynamic_aim_portfolio<T: Real>(
    s: &GarleanuPedersenDynamicAimSpec<T>,
) -> GarleanuPedersenDynamicAimReport<T> {
    let [[v0, c], [other, v1]] = s.covariance_2x2;
    let valid = v0.val() > 0.
        && v1.val() > 0.
        && c.same_value_and_risk(&other)
        && (c.val() / v0.val().sqrt() / v1.val().sqrt()).abs() < 1.
        && s.risk_aversion_gamma.val() > 0.
        && s.transaction_cost_lambda.val() >= 0.
        && (0.0..1.0).contains(&s.discount_rate_rho.val())
        && (0.0..2.0).contains(&s.fast_decay_phi.val())
        && (0.0..2.0).contains(&s.slow_decay_phi.val())
        && s.current_weights
            .iter()
            .chain(&s.slow_alpha_signal)
            .chain(&s.fast_alpha_signal)
            .chain(s.covariance_2x2.iter().flatten())
            .chain([
                &s.discount_rate_rho,
                &s.risk_aversion_gamma,
                &s.transaction_cost_lambda,
                &s.fast_decay_phi,
                &s.slow_decay_phi,
            ])
            .all(|x| x.all_lanes_finite());
    if !valid {
        let nan = T::from_f64(f64::NAN);
        return GarleanuPedersenDynamicAimReport {
            optimal_trading_speed_a: nan,
            fast_signal_attenuation_weight: nan,
            slow_signal_attenuation_weight: nan,
            markowitz_unconstrained_target: [nan; 2],
            aim_portfolio_weights: [nan; 2],
            optimal_next_weights: [nan; 2],
            single_step_transaction_cost: nan,
            expected_net_utility_gain: nan,
        };
    }
    // Here ρ denotes the paper's discount rate, so the discount factor is 1−ρ.
    let g = s.risk_aversion_gamma;
    let k = s.transaction_cost_lambda;
    let discount = T::one() - s.discount_rate_rho;
    let r = s.discount_rate_rho / discount;
    let (a, duration) = crate::allocation::aim_trading_rate(g, k, r);
    let pf = T::one() / (T::one() + s.fast_decay_phi * duration);
    let ps = T::one() / (T::one() + s.slow_decay_phi * duration);
    let (s0, s1) = (v0.sqrt(), v1.sqrt());
    let corr = c / s0 / s1;
    let det = (T::one() - corr) * (T::one() + corr);
    let target = |fast: T, slow: T| {
        let rhs = core::array::from_fn(|i| {
            (fast * s.fast_alpha_signal[i] + slow * s.slow_alpha_signal[i]) / g
        });
        crate::allocation::solve_two_asset_covariance([s0, s1], corr, rhs)
    };
    let m = target(T::one(), T::one());
    let aim = target(pf, ps);
    let next = core::array::from_fn(|i| (T::one() - a) * s.current_weights[i] + a * aim[i]);
    let [x, y] = s.current_weights;
    let dx = a * (aim[0] - x);
    let dy = a * (aim[1] - y);
    let ux = dx * s0;
    let uy = dy * s1;
    let net = ux + corr * uy;
    let quadratic = |scale: T| (scale * net) * net + (scale * uy) * (det * uy);
    let tc = quadratic(k) * 0.5;
    let gain = (s.fast_alpha_signal[0] + s.slow_alpha_signal[0] - g * (x * v0 + y * c)) * dx
        + (s.fast_alpha_signal[1] + s.slow_alpha_signal[1] - g * (x * c + y * v1)) * dy
        - quadratic(g) * 0.5;
    GarleanuPedersenDynamicAimReport {
        optimal_trading_speed_a: a,
        fast_signal_attenuation_weight: pf,
        slow_signal_attenuation_weight: ps,
        markowitz_unconstrained_target: m,
        aim_portfolio_weights: aim,
        optimal_next_weights: next,
        single_step_transaction_cost: tc,
        expected_net_utility_gain: discount * gain - tc,
    }
}
