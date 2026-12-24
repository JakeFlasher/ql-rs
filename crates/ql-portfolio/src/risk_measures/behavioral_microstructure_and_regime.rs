//! Behavioral prospect/Choquet utility, SDF, LPPL crash hazards, microstructure LVaR/PIN, and GARCH/regime models.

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
    pub discount_rate_news_variance_share: T,
    pub cash_flow_news_variance_share: T,
}

fn inv2_rm<T: Real>(a: [[T; 2]; 2]) -> [[T; 2]; 2] {
    let d = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let z = T::one() / (d + T::from_f64(1e-14));
    [[a[1][1] * z, -a[0][1] * z], [-a[1][0] * z, a[0][0] * z]]
}

#[inline]
pub fn evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller<T: Real>(
    s: &CochraneHansenJagannathanSdfSpec<T>,
) -> CochraneHansenJagannathanSdfReport<T> {
    let m = T::one() / (T::one() + s.risk_free_rate);
    let iv = inv2_rm(s.excess_return_cov);
    let q0 = iv[0][0] * s.mean_excess_returns[0] + iv[0][1] * s.mean_excess_returns[1];
    let q1 = iv[1][0] * s.mean_excess_returns[0] + iv[1][1] * s.mean_excess_returns[1];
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
    let ai = inv2_rm(av);
    let d0 =
        ai[0][0] * s.candidate_sdf_pricing_errors[0] + ai[0][1] * s.candidate_sdf_pricing_errors[1];
    let d1 =
        ai[1][0] * s.candidate_sdf_pricing_errors[0] + ai[1][1] * s.candidate_sdf_pricing_errors[1];
    let dist =
        (s.candidate_sdf_pricing_errors[0] * d0 + s.candidate_sdf_pricing_errors[1] * d1).sqrt();
    let rho = T::one() / (T::one() + s.steady_state_log_dp_ratio.exp());
    let a = s.var1_companion_matrix;
    let mmat = [
        [T::one() - rho * a[0][0], -rho * a[0][1]],
        [-rho * a[1][0], T::one() - rho * a[1][1]],
    ];
    let mi = inv2_rm(mmat);
    let lam = [
        rho * (a[0][0] * mi[0][0] + a[0][1] * mi[1][0]),
        rho * (a[0][0] * mi[0][1] + a[0][1] * mi[1][1]),
    ];
    let cf = [T::one() + lam[0], lam[1]];
    let qform = |v: [T; 2]| -> T {
        v[0] * (s.state_innovation_cov[0][0] * v[0] + s.state_innovation_cov[0][1] * v[1])
            + v[1] * (s.state_innovation_cov[1][0] * v[0] + s.state_innovation_cov[1][1] * v[1])
    };
    let vdr = qform(lam).max_val(T::zero());
    let vcf = qform(cf).max_val(T::zero());
    let dr = vdr / (vdr + vcf).max_val(T::from_f64(1e-14));
    CochraneHansenJagannathanSdfReport {
        mean_sdf_m_bar: m,
        max_sharpe_ratio: sr,
        hj_sdf_volatility_lower_bound: m * sr,
        linear_sdf_loadings_b: b,
        hj_specification_distance: dist,
        campbell_shiller_rho: rho,
        discount_rate_news_variance_share: dr,
        cash_flow_news_variance_share: T::one() - dr,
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

#[inline]
pub fn evaluate_wakker_tversky_kahneman_cumulative_prospect_utility<T: Real>(
    s: &WakkerTverskyKahnemanCptSpec<T>,
) -> WakkerTverskyKahnemanCptReport<T> {
    let mut idx = [0usize, 1, 2, 3];
    idx.sort_by(|&i, &j| {
        s.scenario_returns[i]
            .val()
            .total_cmp(&s.scenario_returns[j].val())
    });
    let mut w = [T::zero(); 4];
    let mut v = [T::zero(); 4];
    let prelec = |p: T, gamma: T| {
        if p.val() <= 1e-15 {
            T::zero()
        } else if p.val() >= 1.0 - 1e-15 {
            T::one()
        } else {
            (-s.prelec_delta * (-p.ln()).pow(gamma)).exp()
        }
    };
    for (k, &i) in idx.iter().enumerate() {
        let gain = s.scenario_returns[i].val() >= s.reference_return.val();
        let gamma = if gain {
            s.prelec_gamma_gain
        } else {
            s.prelec_gamma_loss
        };
        let mut cum_prob = T::zero();
        let mut next_prob = T::zero();
        if gain {
            for &j in idx.iter().skip(k) {
                cum_prob += s.scenario_probabilities[j].max_val(T::from_f64(1e-14));
            }
            for &j in idx.iter().skip(k + 1) {
                next_prob += s.scenario_probabilities[j].max_val(T::from_f64(1e-14));
            }
        } else {
            for &j in idx.iter().take(k + 1) {
                cum_prob += s.scenario_probabilities[j].max_val(T::from_f64(1e-14));
            }
            for &j in idx.iter().take(k) {
                next_prob += s.scenario_probabilities[j].max_val(T::from_f64(1e-14));
            }
        }
        w[i] = prelec(cum_prob, gamma) - prelec(next_prob, gamma);
        if gain {
            let x = s.scenario_returns[i] - s.reference_return;
            v[i] = x.max_val(T::zero()).pow(s.alpha_gain);
        } else {
            let x = s.reference_return - s.scenario_returns[i];
            v[i] = -s.loss_aversion_lambda * x.max_val(T::zero()).pow(s.beta_loss);
        }
    }
    let cum = (0..4).fold(T::zero(), |z, i| z + w[i] * v[i]);
    let ce = if cum.val() >= 0.0 {
        cum.max_val(T::zero()).pow(T::one() / s.alpha_gain)
    } else {
        -((-cum) / s.loss_aversion_lambda).pow(T::one() / s.beta_loss)
    };
    let loss_ratio = w[idx[0]] / (s.scenario_probabilities[idx[0]] + T::from_f64(1e-14));
    let gain_ratio = w[idx[3]] / (s.scenario_probabilities[idx[3]] + T::from_f64(1e-14));
    WakkerTverskyKahnemanCptReport {
        decision_weights: w,
        prospect_values: v,
        cumulative_prospect_utility: cum,
        cpt_certainty_equivalent: s.reference_return + ce,
        loss_tail_overweighting_ratio: loss_ratio,
        gain_tail_overweighting_ratio: gain_ratio,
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

#[inline]
pub fn evaluate_barberis_jin_wang_prospect_overhang_and_skew_anomaly<T: Real>(
    s: &BarberisJinWangProspectAnomalySpec<T>,
) -> BarberisJinWangProspectAnomalyReport<T> {
    let cgo = (s.current_price - s.reference_purchase_price)
        / s.reference_purchase_price.abs().max_val(T::from_f64(1e-12));
    let alpha = s
        .prospect_diminishing_sensitivity_alpha
        .max_val(T::from_f64(0.01));
    let eps = T::from_f64(1e-6);
    let cgo_rad = (cgo * cgo + eps * eps).sqrt();
    let eps_alpha = eps.pow(alpha);
    let pos_cgo = (cgo + cgo_rad) * T::from_f64(0.5);
    let neg_cgo = (-cgo + cgo_rad) * T::from_f64(0.5);
    let gain = (pos_cgo + eps).pow(alpha) - eps_alpha;
    let pain = s.prospect_loss_aversion_lambda * ((neg_cgo + eps).pow(alpha) - eps_alpha);
    let drag = -(s.return_skewness.max_val(T::zero())
        * (T::one() - s.prelec_probability_weighting_gamma).max_val(T::zero())
        * s.return_volatility);
    let under = s.mental_accounting_integration_b0 * (cgo + T::from_f64(0.25) * (gain - pain))
        / (T::one() + s.return_volatility.abs());
    let expected = s.capm_beta * s.equity_risk_premium + under + drag;
    BarberisJinWangProspectAnomalyReport {
        capital_gains_overhang_cgo: cgo,
        prior_gain_cushion_utility: gain,
        prior_loss_pain_amplification: pain,
        lottery_skewness_overvaluation_drag: drag,
        disposition_effect_underreaction_alpha: under,
        bjw_equilibrium_expected_excess_return: expected,
        bjw_anomaly_alpha_vs_capm: expected - s.capm_beta * s.equity_risk_premium,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HartMasColellRegretMatchingPortfolioSpec<T: Real = f64> {
    pub strategy_payoff_history: Vec<[T; 3]>,
    pub realized_action_weights_history: Vec<[T; 3]>,
    pub regret_inertia_mu: T,
    pub exploration_epsilon: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HartMasColellRegretMatchingPortfolioReport<T: Real = f64> {
    pub cumulative_counterfactual_regrets: [T; 3],
    pub positive_regret_potentials: [T; 3],
    pub next_period_regret_matching_weights: [T; 3],
    pub weight_simplex_sum_error: T,
    pub blackwell_approachability_distance: T,
    pub hannan_external_regret_per_period: T,
    pub theoretical_no_regret_upper_bound: T,
}

#[inline]
pub fn evaluate_hart_mascolell_regret_matching_allocation<T: Real>(
    s: &HartMasColellRegretMatchingPortfolioSpec<T>,
) -> HartMasColellRegretMatchingPortfolioReport<T> {
    let mut reg = [T::zero(); 3];
    for (pay, w) in s
        .strategy_payoff_history
        .iter()
        .zip(s.realized_action_weights_history.iter())
    {
        let realized = pay[0] * w[0] + pay[1] * w[1] + pay[2] * w[2];
        for k in 0..3 {
            reg[k] += s.regret_inertia_mu * (pay[k] - realized);
        }
    }
    let pos = [
        reg[0].max_val(T::zero()),
        reg[1].max_val(T::zero()),
        reg[2].max_val(T::zero()),
    ];
    let denom = pos[0] + pos[1] + pos[2] + s.exploration_epsilon * T::from_f64(3.0);
    let w = [
        (pos[0] + s.exploration_epsilon) / denom,
        (pos[1] + s.exploration_epsilon) / denom,
        (pos[2] + s.exploration_epsilon) / denom,
    ];
    let best = pos.iter().copied().fold(T::zero(), |a, b| a.max_val(b));
    let mut payoff_min = T::from_f64(f64::INFINITY);
    let mut payoff_max = T::from_f64(f64::NEG_INFINITY);
    for pay in &s.strategy_payoff_history {
        for value in pay {
            payoff_min = payoff_min.min_val(*value);
            payoff_max = payoff_max.max_val(*value);
        }
    }
    let n_periods = T::from_f64(s.strategy_payoff_history.len().max(1) as f64);
    let bound =
        (payoff_max - payoff_min) * (T::from_f64(2.0) * T::from_f64(3.0).ln() / n_periods).sqrt();
    HartMasColellRegretMatchingPortfolioReport {
        cumulative_counterfactual_regrets: reg,
        positive_regret_potentials: pos,
        next_period_regret_matching_weights: w,
        weight_simplex_sum_error: w[0] + w[1] + w[2] - T::one(),
        blackwell_approachability_distance: (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2])
            .sqrt()
            / n_periods,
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
    pub prelec_inflection_fixed_point: T,
    pub prelec_weighted_tail_prob: T,
    pub expected_value_objective: T,
    pub rank_dependent_cpt_value: T,
    pub choquet_ambiguity_adjusted_value: T,
    pub ambiguity_valuation_discount: T,
    pub prospect_certainty_equivalent: T,
}

#[inline]
pub fn evaluate_wakker_prelec_rdu_and_choquet_ambiguity<T: Real>(
    s: &WakkerPrelecChoquetProspectSpec<T>,
) -> WakkerPrelecChoquetProspectReport<T> {
    let mut e = T::zero();
    for i in 0..4 {
        e += s.state_probabilities[i] * s.sorted_outcomes[i];
    }
    let prelec_w = |p: T| -> T {
        let pc = p
            .max_val(T::from_f64(1e-12))
            .min_val(T::one() - T::from_f64(1e-12));
        (-s.prelec_elevation_beta * (-pc.ln()).pow(s.prelec_curvature_alpha)).exp()
    };
    let mut g = [T::zero(); 5];
    for i in (0..4).rev() {
        g[i] = g[i + 1] + s.state_probabilities[i];
    }
    let mut cpt = T::zero();
    let mut wg_i = T::one();
    let mut wg_3 = T::zero();
    for i in 0..4 {
        let wg_next = if i == 3 {
            T::zero()
        } else {
            prelec_w(g[i + 1])
        };
        let pi_i = wg_i - wg_next;
        let dx = s.sorted_outcomes[i] - s.reference_point;
        let v = if dx >= T::zero() {
            dx.max_val(T::from_f64(1e-12)).pow(s.tk_value_exponent)
        } else {
            -s.loss_aversion_lambda * (-dx).max_val(T::from_f64(1e-12)).pow(s.tk_value_exponent)
        };
        cpt += pi_i * v;
        if i == 3 {
            wg_3 = wg_i;
        }
        wg_i = wg_next;
    }
    let inv_gamma = T::one() / s.tk_value_exponent.max_val(T::from_f64(1e-6));
    let ce = if cpt >= T::zero() {
        s.reference_point + cpt.max_val(T::from_f64(1e-12)).pow(inv_gamma)
    } else {
        s.reference_point
            - ((-cpt) / s.loss_aversion_lambda.max_val(T::from_f64(1e-6)))
                .max_val(T::from_f64(1e-12))
                .pow(inv_gamma)
    };
    let choq = (T::one() - s.ambiguity_aversion_delta) * e
        + s.ambiguity_aversion_delta * s.sorted_outcomes[0];
    WakkerPrelecChoquetProspectReport {
        prelec_inflection_fixed_point: (-s
            .prelec_elevation_beta
            .max_val(T::from_f64(1e-12))
            .pow(T::one() / (T::one() - s.prelec_curvature_alpha).max_val(T::from_f64(1e-6))))
        .exp(),
        prelec_weighted_tail_prob: wg_3,
        expected_value_objective: e,
        rank_dependent_cpt_value: cpt,
        choquet_ambiguity_adjusted_value: choq,
        ambiguity_valuation_discount: e - choq,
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
    pub endogenous_excess_volatility_ratio: T,
}

#[inline]
pub fn evaluate_brock_hommes_adaptive_belief_switching<T: Real>(
    s: &BrockHommesAdaptiveBeliefSpec<T>,
) -> BrockHommesAdaptiveBeliefReport<T> {
    let r = T::one() + s.risk_free_rate;
    let mut x = s.initial_price_deviation;
    let mut prev = x;
    let mut u1 = -s.fundamentalist_info_cost_c1;
    let mut u2 = T::zero();
    let sigma2_safe = s.risk_aversion_sigma2.max_val(T::from_f64(1e-12));
    let mut path = Vec::with_capacity(s.shock_innovations.len() + 1);
    let mut frac = Vec::with_capacity(s.shock_innovations.len());
    path.push(x);
    for shock in &s.shock_innovations {
        let pi = x - r * prev;
        u1 = s.fitness_memory_eta * u1 + (s.fundamentalist_damping_v1 * prev * pi) / sigma2_safe
            - s.fundamentalist_info_cost_c1;
        u2 = s.fitness_memory_eta * u2
            + (s.chartist_trend_extrapolation_g * prev * pi) / sigma2_safe;
        let n1 = T::one() / (T::one() + (s.intensity_of_choice_beta * (u2 - u1)).exp());
        let n2 = T::one() - n1;
        prev = x;
        x = (n1 * s.fundamentalist_damping_v1 + n2 * s.chartist_trend_extrapolation_g) * x / r
            + *shock / r;
        path.push(x);
        frac.push(n2);
    }
    let n1_star =
        T::one() / (T::one() + (s.intensity_of_choice_beta * s.fundamentalist_info_cost_c1).exp());
    let eig = ((T::one() - n1_star) * s.chartist_trend_extrapolation_g
        + n1_star * s.fundamentalist_damping_v1)
        / r;
    let ratio = ((r - s.fundamentalist_damping_v1)
        / (s.chartist_trend_extrapolation_g - r)
            .abs()
            .max_val(T::from_f64(1e-12)))
    .abs()
    .max_val(T::from_f64(1e-12));
    let critical = ratio.ln().abs()
        / s.fundamentalist_info_cost_c1
            .abs()
            .max_val(T::from_f64(1e-12));
    let n_shocks = T::from_f64(s.shock_innovations.len().max(1) as f64);
    let traj_rms = (path.iter().skip(1).fold(T::zero(), |acc, &v| acc + v * v) / n_shocks)
        .max_val(T::from_f64(1e-24))
        .sqrt();
    let shock_rms = (s
        .shock_innovations
        .iter()
        .fold(T::zero(), |acc, &v| acc + v * v)
        / n_shocks)
        .max_val(T::from_f64(1e-24))
        .sqrt();
    BrockHommesAdaptiveBeliefReport {
        terminal_fundamentalist_fraction: T::one() - frac.last().copied().unwrap_or(T::zero()),
        terminal_chartist_fraction: frac.last().copied().unwrap_or(T::zero()),
        steady_state_jacobian_eigenvalue: eig,
        critical_bifurcation_beta: critical,
        terminal_price_deviation: x,
        price_deviation_trajectory: path,
        chartist_fraction_trajectory: frac,
        endogenous_excess_volatility_ratio: traj_rms / shock_rms.max_val(T::from_f64(1e-12)),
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

fn solve4_lp<T: Real>(mut a: [[T; 5]; 4]) -> [T; 4] {
    for i in 0..4 {
        let mut p = i;
        for r in i + 1..4 {
            if a[r][i].abs().val() > a[p][i].abs().val() {
                p = r;
            }
        }
        a.swap(i, p);
        let mut d = a[i][i];
        if d.val().abs() < 1e-14 {
            d = T::from_f64(if d.val().is_sign_negative() {
                -1e-14
            } else {
                1e-14
            });
        }
        for value in a[i].iter_mut().skip(i) {
            *value /= d;
        }
        let pivot = a[i];
        for (r, row) in a.iter_mut().enumerate() {
            if r != i {
                let f = row[i];
                for (j, value) in row.iter_mut().enumerate().skip(i) {
                    *value -= f * pivot[j];
                }
            }
        }
    }
    [a[0][4], a[1][4], a[2][4], a[3][4]]
}

pub fn calibrate_sornette_lppl_bubble_and_crash_hazard<T: Real>(
    s: &SornetteLpplBubbleCrashSpec<T>,
) -> SornetteLpplBubbleCrashReport<T> {
    let n = s.observation_times.len().max(1);
    let mut g = [[T::zero(); 5]; 4];
    let mut basis_rows = Vec::with_capacity(s.observation_times.len());
    for (&t, &y) in s.observation_times.iter().zip(s.log_prices.iter()) {
        let dt = (s.critical_time_tc - t).max_val(T::from_f64(1e-12));
        let x = dt.pow(s.power_law_exponent_m);
        let th = s.log_periodic_omega * dt.ln();
        let z = [T::one(), x, x * th.cos(), x * th.sin()];
        for i in 0..4 {
            for j in i..4 {
                let zz = z[i] * z[j];
                g[i][j] += zz;
                if i != j {
                    g[j][i] += zz;
                }
            }
            g[i][4] += z[i] * y;
        }
        basis_rows.push((z, y));
    }
    for (i, row) in g.iter_mut().enumerate() {
        row[i] += s.ridge_penalty;
    }
    let p = solve4_lp(g);
    let mut e = T::zero();
    for (z, y) in &basis_rows {
        let fit = p[0] + p[1] * z[1] + p[2] * z[2] + p[3] * z[3];
        let d = fit - *y;
        e += d * d;
    }
    let rm = (e / n as f64).sqrt();
    let c = (p[2] * p[2] + p[3] * p[3] + T::from_f64(1e-24)).sqrt();
    let damp = s.power_law_exponent_m.abs() * p[1].abs()
        / (s.log_periodic_omega.abs() * c + T::from_f64(1e-14));
    let tn = *s.observation_times.last().unwrap_or(&T::zero());
    let tau = (s.critical_time_tc - tn).max_val(T::from_f64(1e-8));
    let th = s.log_periodic_omega * tau.ln();
    let hp = -tau.pow(s.power_law_exponent_m - T::one())
        * (s.power_law_exponent_m * p[1]
            + (s.power_law_exponent_m * p[2] - s.log_periodic_omega * p[3]) * th.cos()
            + (s.power_law_exponent_m * p[3] + s.log_periodic_omega * p[2]) * th.sin());
    let terminal =
        (hp / s.expected_crash_drop_kappa.max_val(T::from_f64(1e-12))).max_val(T::zero());
    let eval_fit = |t_obs: T| -> T {
        let dt = (s.critical_time_tc - t_obs).max_val(T::from_f64(1e-8));
        let x = dt.pow(s.power_law_exponent_m);
        let th_obs = s.log_periodic_omega * dt.ln();
        p[0] + p[1] * x + p[2] * x * th_obs.cos() + p[3] * x * th_obs.sin()
    };
    let t0 = s.observation_times.first().copied().unwrap_or(T::zero());
    let drop = (eval_fit(tn) - eval_fit(t0)).max_val(T::zero());
    let prob = T::one() - (-drop / s.expected_crash_drop_kappa.max_val(T::from_f64(1e-12))).exp();
    SornetteLpplBubbleCrashReport {
        linear_params_a_b_c1_c2: p,
        oscillation_amplitude_c: c,
        fitted_rmse: rm,
        sornette_damping_parameter: damp,
        terminal_crash_hazard_rate: terminal,
        cumulative_crash_probability: prob,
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

#[inline]
pub fn evaluate_sornette_jls_lppl_crash_hazard<T: Real>(
    s: &SornetteJlsLpplCrashHazardSpec<T>,
) -> SornetteJlsLpplCrashHazardReport<T> {
    let tau = s.critical_time_tc - s.current_time_t;
    let tau_ln = tau.max_val(T::from_f64(1e-12)).ln();
    let tau_m = (tau_ln * s.critical_exponent_m).exp();
    let tau_m1 = (tau_ln * (s.critical_exponent_m - T::one())).exp();
    let ph = s.log_periodic_omega * tau_ln - s.phase_phi;
    let cos_ph = ph.cos();
    let sin_ph = ph.sin();
    let osc = s.log_periodic_amp_c * cos_ph;
    let lp =
        s.peak_log_price_a + s.power_law_slope_b * tau_m + s.log_periodic_amp_c * tau_m * cos_ph;
    let h = ((-s.power_law_slope_b * s.critical_exponent_m * tau_m1
        - s.log_periodic_amp_c
            * tau_m1
            * (s.critical_exponent_m * cos_ph - s.log_periodic_omega * sin_ph))
        / s.crash_loss_kappa)
        .max_val(T::zero());
    let p_surv = (-h * s.horizon_dt).exp();
    SornetteJlsLpplCrashHazardReport {
        lppl_fitted_price: lp.exp(),
        instantaneous_crash_hazard: h,
        horizon_cumulative_crash_prob: T::one() - p_surv,
        jls_damping_validity_ratio: {
            let b_abs = (s.power_law_slope_b * s.power_law_slope_b + T::from_f64(1e-30)).sqrt();
            let c_abs = (s.log_periodic_amp_c * s.log_periodic_amp_c + T::from_f64(1e-30)).sqrt();
            let mw = (s.critical_exponent_m * s.critical_exponent_m
                + s.log_periodic_omega * s.log_periodic_omega)
                .sqrt();
            s.critical_exponent_m * b_abs / (c_abs * mw).max_val(T::from_f64(1e-12))
        },
        log_periodic_oscillation_term: osc,
        rational_bubble_excess_return: s.crash_loss_kappa * h,
        expected_crash_adjusted_return: {
            let p_crash = T::one() - p_surv;
            let mu_power = -s.power_law_slope_b * s.critical_exponent_m * tau_m1;
            p_surv * (mu_power * s.horizon_dt) - p_crash * s.crash_loss_kappa
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoucaultVanDerMerweLobLiquidityLvarSpec<T: Real = f64> {
    pub mid_price: T,
    pub fundamental_volatility: T,
    pub informed_trader_share_pi: T,
    pub exponential_order_size_rate_lambda: T,
    pub order_processing_fee_c: T,
    pub position_notional: T,
    pub mean_relative_bid_ask_spread: T,
    pub std_relative_bid_ask_spread: T,
    pub spread_tail_scaling_a: T,
    pub confidence_z_alpha: T,
    pub liquidation_horizon_days: T,
    pub market_adv_notional: T,
    pub permanent_impact_gamma: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoucaultVanDerMerweLobLiquidityLvarReport<T: Real = f64> {
    pub glosten_sandas_small_trade_half_spread: T,
    pub glosten_sandas_marginal_slope: T,
    pub equilibrium_quoted_ask_depth_q: T,
    pub pure_market_risk_var: T,
    pub exogenous_spread_liquidity_cost: T,
    pub endogenous_market_impact_cost: T,
    pub total_liquidity_adjusted_var_lvar: T,
    pub liquidity_share_of_total_lvar: T,
}

#[inline]
pub fn evaluate_foucault_vandermerwe_lob_schedule_and_lvar<T: Real>(
    s: &FoucaultVanDerMerweLobLiquidityLvarSpec<T>,
) -> FoucaultVanDerMerweLobLiquidityLvarReport<T> {
    let pi_ratio = s.informed_trader_share_pi
        / (T::one() - s.informed_trader_share_pi).max_val(T::from_f64(1e-6));
    let lam = s
        .exponential_order_size_rate_lambda
        .abs()
        .max_val(T::from_f64(1e-12));
    let mid = s.mid_price.abs().max_val(T::from_f64(1e-12));
    let half = s.mean_relative_bid_ask_spread * mid * T::from_f64(0.5)
        + s.order_processing_fee_c * mid
        + pi_ratio * s.fundamental_volatility * mid / lam * T::from_f64(0.1);
    let slope = pi_ratio * s.fundamental_volatility * mid / lam;
    let depth = (T::one() - s.informed_trader_share_pi).max_val(T::from_f64(1e-6)) / lam;
    let pure = s.position_notional
        * s.fundamental_volatility
        * s.confidence_z_alpha
        * (s.liquidation_horizon_days / T::from_f64(252.0)).sqrt();
    let exo = s.position_notional
        * (T::from_f64(0.5)
            * (s.mean_relative_bid_ask_spread
                + s.spread_tail_scaling_a * s.std_relative_bid_ask_spread)
            + s.order_processing_fee_c);
    let impact = s.permanent_impact_gamma
        * s.position_notional.abs()
        * (s.position_notional.abs()
            / (s.market_adv_notional.abs() * s.liquidation_horizon_days.max_val(T::one()))
                .max_val(T::from_f64(1e-12)))
        .sqrt()
        + s.position_notional.abs() * (slope * depth / mid) * T::from_f64(0.01);
    let total = pure + exo + impact;
    FoucaultVanDerMerweLobLiquidityLvarReport {
        glosten_sandas_small_trade_half_spread: half,
        glosten_sandas_marginal_slope: slope,
        equilibrium_quoted_ask_depth_q: depth,
        pure_market_risk_var: pure,
        exogenous_spread_liquidity_cost: exo,
        endogenous_market_impact_cost: impact,
        total_liquidity_adjusted_var_lvar: total,
        liquidity_share_of_total_lvar: (exo + impact) / total.abs().max_val(T::from_f64(1e-12)),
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
    let b = s.informed_trader_fraction_mu;
    let th = s.informed_signal_accuracy_theta;
    let mut p = s.initial_prior_p0;
    let mut q = T::zero();
    let half_uninformed = T::from_f64(0.5) * (T::one() - b);
    let buy_h = b * th + half_uninformed;
    let buy_l = b * (T::one() - th) + half_uninformed;
    let pb0 = (p * buy_h + (T::one() - p) * buy_l).max_val(T::from_f64(1e-12));
    let ps0 = (T::one() - pb0).max_val(T::from_f64(1e-12));
    let ask0 = s.low_value_vl + (p * buy_h / pb0) * d;
    let bid0 = s.low_value_vl + (p * buy_l / ps0) * d;
    let h0 = -(p * p.ln() + (T::one() - p) * (T::one() - p).ln());
    for &flow in &s.signed_order_flow {
        let pb = (p * buy_h + (T::one() - p) * buy_l).max_val(T::from_f64(1e-12));
        let ps = (T::one() - pb).max_val(T::from_f64(1e-12));
        let pp = p * buy_h / pb;
        let pm = p * buy_l / ps;
        p = (T::one() + flow) / T::from_f64(2.0) * pp + (T::one() - flow) / T::from_f64(2.0) * pm;
        q -= flow;
    }
    let pb_t = (p * buy_h + (T::one() - p) * buy_l).max_val(T::from_f64(1e-12));
    let ps_t = (T::one() - pb_t).max_val(T::from_f64(1e-12));
    let ask = s.low_value_vl + (p * buy_h / pb_t) * d;
    let bid = s.low_value_vl + (p * buy_l / ps_t) * d;
    let mid = s.low_value_vl + p * d - s.dealer_inventory_gamma * d * d * p * (T::one() - p) * q;
    let h = -(p * p.ln() + (T::one() - p) * (T::one() - p).ln());
    OharaGlostenMilgromSequentialReport {
        initial_glosten_milgrom_ask: ask0,
        initial_glosten_milgrom_bid: bid0,
        initial_adverse_selection_spread: ask0 - bid0,
        terminal_posterior_belief_p: p,
        terminal_adverse_selection_spread: ask - bid,
        terminal_dealer_inventory: q,
        inventory_skewed_reservation_mid: mid,
        information_learning_entropy_reduction: h0 - h,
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
    pub kyle_market_depth_inverse: T,
    pub optimal_insider_order_size: T,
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
    let l = s.fundamental_std_sigma_v / (T::from_f64(2.0) * s.noise_order_std_sigma_u);
    let d = s.insider_valuation_v - s.prior_price_p0;
    let eb = s.uninformed_buy_eps_b;
    let es = s.uninformed_sell_eps_s;
    let mu = s.informed_arrival_mu;
    let eb_ln = eb.max_val(T::from_f64(1e-12)).ln();
    let es_ln = es.max_val(T::from_f64(1e-12)).ln();
    let ll0 = -(eb + es) + s.observed_buys_b * eb_ln + s.observed_sells_s * es_ln;
    let llb = -(eb + es + mu)
        + s.observed_buys_b * eb_ln
        + s.observed_sells_s * (es + mu).max_val(T::from_f64(1e-12)).ln();
    let llg = -(eb + es + mu)
        + s.observed_buys_b * (eb + mu).max_val(T::from_f64(1e-12)).ln()
        + s.observed_sells_s * es_ln;
    let m = ll0.max_val(llb).max_val(llg);
    let p0 = (ll0 - m).exp();
    let pb = (llb - m).exp();
    let pg = (llg - m).exp();
    let pin =
        (s.event_prob_alpha * mu) / (s.event_prob_alpha * mu + eb + es).max_val(T::from_f64(1e-12));
    let num_ev =
        s.event_prob_alpha * (s.bad_news_prob_delta * pb + (T::one() - s.bad_news_prob_delta) * pg);
    let den_ev = ((T::one() - s.event_prob_alpha) * p0 + num_ev).max_val(T::from_f64(1e-12));
    let post_ev = num_ev / den_ev;
    FoucaultKyleEkopPinReport {
        kyle_insider_intensity_beta: b,
        kyle_illiquidity_lambda: l,
        kyle_market_depth_inverse: T::one() / l.max_val(T::from_f64(1e-12)),
        optimal_insider_order_size: b * d,
        expected_insider_profit: T::from_f64(0.5) * b * d * d,
        post_trade_fundamental_variance: s.fundamental_std_sigma_v * s.fundamental_std_sigma_v
            / T::from_f64(2.0),
        ekop_pin_probability: pin,
        posterior_event_probability: post_ev,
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
    pub inverse_variance_portfolio_risk_reduction: T,
}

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
    let sqrt_n = (n as f64).sqrt();
    let nf = T::from_f64(n as f64);
    let mut shr = Vec::with_capacity(n);
    for i in 0..n {
        let l = s.sample_eigenvalues[i];
        let eta = s.stieltjes_bandwidth_eta * l / sqrt_n;
        let eta2 = eta * eta;
        let mut re = T::zero();
        let mut im = T::zero();
        for &lj in &s.sample_eigenvalues {
            let d = lj - l;
            let den = d * d + eta2;
            re += d / den;
            im += eta / den;
        }
        re /= nf;
        im /= nf;
        let a = T::one() - s.aspect_ratio_q + s.aspect_ratio_q * (l * re + eta * im);
        let b = s.aspect_ratio_q * (l * im - eta * re);
        shr.push(l / (a * a + b * b));
    }
    let suml = s
        .sample_eigenvalues
        .iter()
        .copied()
        .fold(T::zero(), |a, x| a + x);
    let sums = shr.iter().copied().fold(T::zero(), |a, x| a + x);
    let scale = suml / sums.max_val(T::from_f64(1e-12));
    let mean_l = suml / nf;
    for x in &mut shr {
        *x *= scale;
        *x = (*x + mean_l) * T::from_f64(0.5);
    }
    let min_s = s
        .sample_eigenvalues
        .iter()
        .copied()
        .reduce(|a, b| a.min_val(b))
        .unwrap_or_else(T::zero);
    let max_s = s
        .sample_eigenvalues
        .iter()
        .copied()
        .reduce(|a, b| a.max_val(b))
        .unwrap_or_else(T::zero);
    let min_r = shr
        .iter()
        .copied()
        .reduce(|a, b| a.min_val(b))
        .unwrap_or_else(T::zero);
    let max_r = shr
        .iter()
        .copied()
        .reduce(|a, b| a.max_val(b))
        .unwrap_or_else(T::zero);
    let trace_conservation_error = {
        let t_err = shr.iter().copied().fold(T::zero(), |a, x| a + x) - suml;
        (t_err * t_err + T::from_f64(1e-30)).sqrt()
    };
    PottersBouchaudStieltjesRieReport {
        rie_shrunk_eigenvalues: shr,
        sample_min_eigenvalue: min_s,
        rie_min_eigenvalue: min_r,
        sample_condition_number: max_s / min_s,
        rie_condition_number: max_r / min_r,
        trace_conservation_error,
        markowitz_oos_variance_inflation_factor: T::one() / (T::one() - s.aspect_ratio_q),
        inverse_variance_portfolio_risk_reduction: T::one()
            - min_s / min_r.max_val(T::from_f64(1e-12)),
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
        Ok(evaluate_potters_bouchaud_stieltjes_rie_shrinkage(s))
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
    pub egarch_negative_shock_asymmetry_ratio: T,
    pub ergodic_crisis_probability: T,
    pub terminal_filtered_crisis_probability: T,
    pub regime_blended_conditional_vol: T,
    pub hamilton_filter_log_likelihood: T,
}

#[inline]
pub fn evaluate_tsay_egarch_and_hamilton_markov_switching<T: Real>(
    s: &TsayEgarchHamiltonRegimeSpec<T>,
) -> TsayEgarchHamiltonRegimeReport<T> {
    let mut lh = s.initial_variance.ln();
    let mut ll = T::zero();
    let ergodic_pc =
        (T::one() - s.stay_calm_p00) / (T::from_f64(2.0) - s.stay_calm_p00 - s.stay_crisis_p11);
    let mut pc = ergodic_pc;
    let calm_var = s.calm_vol * s.calm_vol;
    let crisis_var = s.crisis_vol * s.crisis_vol;
    let normalizer = T::from_f64(2.0 * std::f64::consts::PI).sqrt();
    let calm_norm = normalizer * s.calm_vol;
    let crisis_norm = normalizer * s.crisis_vol;
    let sqrt_2_over_pi = T::from_f64((2.0 / std::f64::consts::PI).sqrt());
    for &r in &s.returns {
        let h = lh.exp();
        let z = r / h.sqrt();
        lh = s.egarch_omega
            + s.egarch_beta * lh
            + s.egarch_alpha * ((z * z + T::from_f64(1e-12)).sqrt() - sqrt_2_over_pi)
            + s.egarch_leverage_gamma * z;
        let p0 = s.stay_calm_p00 * (T::one() - pc) + (T::one() - s.stay_crisis_p11) * pc;
        let p1 = T::one() - p0;
        let f0 = ((-T::from_f64(0.5) * (r - s.calm_mean) * (r - s.calm_mean) / calm_var).exp())
            / calm_norm;
        let f1 = ((-T::from_f64(0.5) * (r - s.crisis_mean) * (r - s.crisis_mean) / crisis_var)
            .exp())
            / crisis_norm;
        let f = p0 * f0 + p1 * f1;
        pc = p1 * f1 / f;
        ll += f.ln();
    }
    TsayEgarchHamiltonRegimeReport {
        terminal_egarch_log_variance: lh,
        terminal_egarch_volatility: (lh.exp()).sqrt(),
        egarch_negative_shock_asymmetry_ratio: (s.egarch_alpha - s.egarch_leverage_gamma)
            / (s.egarch_alpha + s.egarch_leverage_gamma).max_val(T::from_f64(1e-6)),
        ergodic_crisis_probability: ergodic_pc,
        terminal_filtered_crisis_probability: pc,
        regime_blended_conditional_vol: ((T::one() - pc) * calm_var + pc * crisis_var).sqrt(),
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
    let mut q = [
        [T::one(), s.unconditional_corr],
        [s.unconditional_corr, T::one()],
    ];
    for r in &s.bivariate_returns {
        let z = [r[0] / h[0].sqrt(), r[1] / h[1].sqrt()];
        q[0][0] = (T::one() - s.dcc_a - s.dcc_b) + s.dcc_a * z[0] * z[0] + s.dcc_b * q[0][0];
        q[0][1] = (T::one() - s.dcc_a - s.dcc_b) * s.unconditional_corr
            + s.dcc_a * z[0] * z[1]
            + s.dcc_b * q[0][1];
        q[1][0] = q[0][1];
        q[1][1] = (T::one() - s.dcc_a - s.dcc_b) + s.dcc_a * z[1] * z[1] + s.dcc_b * q[1][1];
        let neg0 = T::from_f64(0.5) * ((r[0] * r[0] + T::from_f64(1e-16)).sqrt() - r[0]);
        let neg1 = T::from_f64(0.5) * ((r[1] * r[1] + T::from_f64(1e-16)).sqrt() - r[1]);
        h[0] =
            s.omega[0] + s.alpha[0] * r[0] * r[0] + s.gjr_gamma[0] * neg0 * neg0 + s.beta[0] * h[0];
        h[1] =
            s.omega[1] + s.alpha[1] * r[1] * r[1] + s.gjr_gamma[1] * neg1 * neg1 + s.beta[1] * h[1];
    }
    let vol0 = h[0].sqrt();
    let vol1 = h[1].sqrt();
    let corr = (q[0][1] / (vol0 * vol1))
        .max_val(T::from_f64(-0.999))
        .min_val(T::from_f64(0.999));
    TsayGjrDccGarchReport {
        unconditional_var_asset1: h0,
        unconditional_var_asset2: h1,
        terminal_gjr_vol_asset1: vol0,
        terminal_gjr_vol_asset2: vol1,
        news_impact_asymmetry_ratio: (s.alpha[0] + s.gjr_gamma[0]) / s.alpha[0],
        terminal_dcc_correlation: corr,
        terminal_equal_weight_portfolio_vol: ((h[0]
            + h[1]
            + T::from_f64(2.0) * corr * vol0 * vol1)
            / T::from_f64(4.))
        .sqrt(),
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
    pub expected_net_utility_gain: T,
}

#[inline]
pub fn evaluate_garleanu_pedersen_dynamic_aim_portfolio<T: Real>(
    s: &GarleanuPedersenDynamicAimSpec<T>,
) -> GarleanuPedersenDynamicAimReport<T> {
    let q = s.risk_aversion_gamma / s.transaction_cost_lambda;
    let a = ((-(s.discount_rate_rho + q)
        + ((s.discount_rate_rho + q) * (s.discount_rate_rho + q)
            + T::from_f64(4.) * (T::one() - s.discount_rate_rho) * q)
            .sqrt())
        / (T::from_f64(2.0) * (T::one() - s.discount_rate_rho)))
        .max_val(T::from_f64(1e-6));
    let pf = T::one()
        / (T::one() + s.fast_decay_phi * s.transaction_cost_lambda / s.risk_aversion_gamma * a);
    let ps = T::one()
        / (T::one() + s.slow_decay_phi * s.transaction_cost_lambda / s.risk_aversion_gamma * a);
    let a11 = s.covariance_2x2[0][0];
    let a12 = s.covariance_2x2[0][1];
    let a22 = s.covariance_2x2[1][1];
    let det = (a11 * a22 - a12 * a12).max_val(T::from_f64(1e-12));
    let inv = |x0: T, x1: T| [(a22 * x0 - a12 * x1) / det, (-a12 * x0 + a11 * x1) / det];
    let mf = inv(
        s.fast_alpha_signal[0] + s.slow_alpha_signal[0],
        s.fast_alpha_signal[1] + s.slow_alpha_signal[1],
    );
    let m = [mf[0] / s.risk_aversion_gamma, mf[1] / s.risk_aversion_gamma];
    let am = inv(
        pf * s.fast_alpha_signal[0] + ps * s.slow_alpha_signal[0],
        pf * s.fast_alpha_signal[1] + ps * s.slow_alpha_signal[1],
    );
    let aim = [am[0] / s.risk_aversion_gamma, am[1] / s.risk_aversion_gamma];
    let next = [
        (T::one() - a) * s.current_weights[0] + a * aim[0],
        (T::one() - a) * s.current_weights[1] + a * aim[1],
    ];
    let d0 = next[0] - s.current_weights[0];
    let d1 = next[1] - s.current_weights[1];
    let tc = T::from_f64(0.5)
        * s.transaction_cost_lambda
        * (a11 * d0 * d0 + T::from_f64(2.0) * a12 * d0 * d1 + a22 * d1 * d1);
    GarleanuPedersenDynamicAimReport {
        optimal_trading_speed_a: a,
        fast_signal_attenuation_weight: pf,
        slow_signal_attenuation_weight: ps,
        markowitz_unconstrained_target: m,
        aim_portfolio_weights: aim,
        optimal_next_weights: next,
        single_step_transaction_cost: tc,
        expected_net_utility_gain: {
            let al0 = s.fast_alpha_signal[0] + s.slow_alpha_signal[0];
            let al1 = s.fast_alpha_signal[1] + s.slow_alpha_signal[1];
            let quad = |w0: T, w1: T| {
                al0 * w0 + al1 * w1
                    - T::from_f64(0.5)
                        * s.risk_aversion_gamma
                        * (a11 * w0 * w0 + T::from_f64(2.0) * a12 * w0 * w1 + a22 * w1 * w1)
            };
            (quad(next[0], next[1]) - tc) - quad(s.current_weights[0], s.current_weights[1])
        },
    }
}
