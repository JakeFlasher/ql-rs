use ql_ad::{Dual2, Real};
use ql_portfolio::{
    CochraneHansenJagannathanSdfSpec, TsayEgarchHamiltonRegimeSpec, TsayGjrDccGarchSpec,
    WakkerPrelecChoquetProspectSpec, WakkerTverskyKahnemanCptSpec,
    evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller as sdf,
    evaluate_tsay_egarch_and_hamilton_markov_switching as hamilton,
    evaluate_tsay_gjr_and_dcc_garch_dynamic_correlation as gjr,
    evaluate_wakker_prelec_rdu_and_choquet_ambiguity as rdu,
    evaluate_wakker_tversky_kahneman_cumulative_prospect_utility as cpt,
};

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-12 * (1. + expected.abs()),
        "{value} vs {expected}"
    );
}

#[test]
fn dcc_normalizes_standardized_shock_moments_and_gjr_preserves_return_units() {
    type D = Dual2<1>;
    for unit in [1., 100., 1e-8] {
        let v = D::from_value(1e-4 * unit * unit);
        let mut s = TsayGjrDccGarchSpec {
            bivariate_returns: vec![],
            omega: [v * 0.1, v * 0.4],
            alpha: [D::from_value(0.05); 2],
            gjr_gamma: [D::from_value(0.1); 2],
            beta: [D::from_value(0.8); 2],
            unconditional_corr: D::variable(0.3, 0),
            dcc_a: D::from_value(0.1),
            dcc_b: D::from_value(0.7),
        };
        let empty = gjr(&s);
        close(empty.terminal_dcc_correlation.val, 0.3);
        close(empty.terminal_dcc_correlation.d1[0], 1.);
        close(
            empty.terminal_equal_weight_portfolio_vol.val / unit,
            (0.25_f64 * 0.00062).sqrt(),
        );
        // Standardized shocks are (-2,1). Q has diagonal (1.3,1) and q12=.07.
        s.bivariate_returns
            .push([D::from_value(-0.02 * unit), D::from_value(0.02 * unit)]);
        let r = gjr(&s);
        close(r.terminal_dcc_correlation.val, 0.07 / 1.3_f64.sqrt());
        close(r.terminal_dcc_correlation.d1[0], 0.9 / 1.3_f64.sqrt());
        close(r.terminal_gjr_vol_asset1.val / unit, 0.00015_f64.sqrt());
        close(r.terminal_gjr_vol_asset2.val / unit, 0.00038_f64.sqrt());
    }
}

#[test]
fn identical_emissions_keep_stationary_odds_and_gaussian_score_even_in_the_tails() {
    type D = Dual2<1>;
    let z = D::variable(0.24, 0);
    let s = TsayEgarchHamiltonRegimeSpec {
        returns: vec![z],
        initial_variance: D::from_value(0.000025),
        egarch_omega: D::from_value(-0.2),
        egarch_alpha: D::from_value(0.08),
        egarch_beta: D::from_value(0.9),
        egarch_leverage_gamma: D::from_value(-0.04),
        calm_mean: D::zero(),
        crisis_mean: D::zero(),
        calm_vol: D::from_value(0.005),
        crisis_vol: D::from_value(0.005),
        stay_calm_p00: D::from_value(0.95),
        stay_crisis_p11: D::from_value(0.9),
    };
    let r = hamilton(&s);
    close(r.terminal_filtered_crisis_probability.val, 1. / 3.);
    close(r.terminal_filtered_crisis_probability.d1[0], 0.);
    let likelihood = r.hamilton_filter_log_likelihood;
    close(
        likelihood.val,
        -0.5 * 48. * 48. - (0.005 * std::f64::consts::TAU.sqrt()).ln(),
    );
    close(likelihood.d1[0], -9600.);
    close(likelihood.d2[0][0], -40000.);
}

#[test]
fn hj_sharpe_and_pricing_error_distance_are_independent_of_asset_units() {
    for u in [1., 0.001, 1e-80, 1e80] {
        let s = CochraneHansenJagannathanSdfSpec {
            mean_excess_returns: [0.02 * u, 0.],
            excess_return_cov: [[0.0004 * u * u, 0.], [0., 0.0009 * u * u]],
            risk_free_rate: 0.02,
            candidate_sdf_pricing_errors: [0.01 * u, 0.],
            steady_state_log_dp_ratio: 0.,
            var1_companion_matrix: [[0.5, 0.], [0., 0.5]],
            state_innovation_cov: [[u * u, 0.], [0., u * u]],
        };
        let r = sdf(&s);
        close(r.max_sharpe_ratio, 1.);
        close(r.linear_sdf_loadings_b[0] * u, 50. / 1.02);
        close(r.hj_specification_distance, 0.01 / 0.0008_f64.sqrt());
        close(r.discount_rate_news_variance_share, 1. / 17.);
    }
}

fn prospect() -> WakkerTverskyKahnemanCptSpec {
    WakkerTverskyKahnemanCptSpec {
        scenario_returns: [-0.8, -0.5, 0., 0.1],
        scenario_probabilities: [0., 0., 1., 0.],
        reference_return: 0.,
        alpha_gain: 0.88,
        beta_loss: 0.88,
        loss_aversion_lambda: 2.25,
        prelec_gamma_gain: 0.3,
        prelec_gamma_loss: 0.3,
        prelec_delta: 1.,
    }
}

#[test]
fn impossible_outcomes_cannot_move_a_certain_return_or_its_utility() {
    let mut s = prospect();
    for i in 0..4 {
        s.scenario_probabilities = [0.; 4];
        s.scenario_probabilities[i] = 1.;
        let c = cpt(&s);
        assert_eq!(c.decision_weights, s.scenario_probabilities);
        close(c.cpt_certainty_equivalent, s.scenario_returns[i]);
        let r = rdu(&WakkerPrelecChoquetProspectSpec {
            sorted_outcomes: s.scenario_returns,
            state_probabilities: s.scenario_probabilities,
            reference_point: 0.,
            prelec_curvature_alpha: 0.3,
            prelec_elevation_beta: 1.,
            tk_value_exponent: 0.88,
            loss_aversion_lambda: 2.25,
            ambiguity_aversion_delta: 0.,
        });
        close(r.rank_dependent_cpt_value, c.cumulative_prospect_utility);
        close(r.prelec_weighted_tail_prob, s.scenario_probabilities[3]);
        close(r.prospect_certainty_equivalent, s.scenario_returns[i]);
    }
}

#[test]
fn rare_but_possible_loss_uses_its_true_cumulative_probability() {
    let mut s = prospect();
    s.scenario_returns = [0., -0.8, 0.1, -0.5];
    s.scenario_probabilities = [0.6 - 1e-20, 1e-20, 0.3, 0.1];
    let w = |p: f64| (-(-p.ln()).powf(0.3)).exp();
    let r = cpt(&s);
    close(r.decision_weights[1], w(1e-20));
    close(r.decision_weights[3], w(0.1) - w(1e-20));
    close(r.loss_tail_overweighting_ratio * 1e-20, w(1e-20));
}

#[test]
fn lppl_terminal_hazard_is_the_log_price_time_derivative_divided_by_the_jump() {
    use ql_portfolio::{
        SornetteLpplBubbleCrashSpec, calibrate_sornette_lppl_bubble_and_crash_hazard,
    };
    let price = |t: f64| {
        let tau = 3. - t;
        let theta = 6. * tau.ln();
        5. + tau.sqrt() * (-0.8 + 0.02 * theta.cos() + 0.03 * theta.sin())
    };
    let times: Vec<_> = (0..=20).map(|i| i as f64 / 10.).collect();
    let s = SornetteLpplBubbleCrashSpec {
        log_prices: times.iter().copied().map(price).collect(),
        observation_times: times,
        critical_time_tc: 3.,
        power_law_exponent_m: 0.5,
        log_periodic_omega: 6.,
        expected_crash_drop_kappa: 0.2,
        ridge_penalty: 0.,
    };
    let r = calibrate_sornette_lppl_bubble_and_crash_hazard(&s);
    for (x, y) in r
        .linear_params_a_b_c1_c2
        .into_iter()
        .zip([5., -0.8, 0.02, 0.03])
    {
        close(x, y);
    }
    // τ=1, so the positive sine coefficient contributes −ωC₂.
    close(r.terminal_crash_hazard_rate, (0.4 - 0.01 - 0.18) / 0.2);
    close(
        r.cumulative_crash_probability,
        -((price(0.) - price(2.)) / 0.2).exp_m1(),
    );
    close(r.sornette_damping_parameter, 0.4 / (6. * 0.0013_f64.sqrt()));
    for unit in [1e-120, 1e-18, 1e18, 1e120] {
        let scaled =
            calibrate_sornette_lppl_bubble_and_crash_hazard(&SornetteLpplBubbleCrashSpec {
                observation_times: s.observation_times.iter().map(|t| t * unit).collect(),
                critical_time_tc: s.critical_time_tc * unit,
                ..s.clone()
            });
        close(scaled.fitted_rmse, 0.);
        close(
            scaled.terminal_crash_hazard_rate * unit,
            r.terminal_crash_hazard_rate,
        );
        close(
            scaled.cumulative_crash_probability,
            r.cumulative_crash_probability,
        );
    }
    let c = Dual2::<1>::from_value;
    let fit = calibrate_sornette_lppl_bubble_and_crash_hazard(&SornetteLpplBubbleCrashSpec {
        log_prices: s.log_prices.into_iter().map(c).collect(),
        observation_times: s.observation_times.into_iter().map(c).collect(),
        critical_time_tc: c(3.),
        power_law_exponent_m: c(0.5),
        log_periodic_omega: c(6.),
        expected_crash_drop_kappa: c(0.2),
        ridge_penalty: Dual2::variable(0., 0),
    });
    // At zero ridge, θ′=−(XᵀX)⁻¹θ and θ″=−2(XᵀX)⁻¹θ′.
    close(fit.linear_params_a_b_c1_c2[0].d1[0], -19.676_518_919_879_7);
    close(fit.linear_params_a_b_c1_c2[0].d2[0][0], 215.32250019788904);
}

#[test]
fn jls_integrates_the_hazard_up_to_the_critical_time_and_preserves_the_martingale() {
    use ql_portfolio::{SornetteJlsLpplCrashHazardSpec, evaluate_sornette_jls_lppl_crash_hazard};
    let c = Dual2::<1>::from_value;
    let run = |h| {
        evaluate_sornette_jls_lppl_crash_hazard(&SornetteJlsLpplCrashHazardSpec {
            current_time_t: c(2.),
            critical_time_tc: c(3.),
            horizon_dt: Dual2::variable(h, 0),
            peak_log_price_a: c(5.),
            power_law_slope_b: c(-0.8),
            log_periodic_amp_c: c(0.0013_f64.sqrt()),
            critical_exponent_m: c(0.5),
            log_periodic_omega: c(6.),
            phase_phi: c(0.03_f64.atan2(0.02)),
            crash_loss_kappa: c(0.2),
        })
    };
    let r = run(0.);
    close(r.instantaneous_crash_hazard.val, 1.05);
    close(r.horizon_cumulative_crash_prob.val, 0.);
    close(
        r.horizon_cumulative_crash_prob.d1[0],
        r.instantaneous_crash_hazard.val,
    );
    close(run(1e-20).horizon_cumulative_crash_prob.val / 1e-20, 1.05);
    let tau = 0.6_f64;
    let theta = 6. * tau.ln();
    let increment = tau.sqrt() * (-0.8 + 0.02 * theta.cos() + 0.03 * theta.sin()) + 0.78;
    let drift = (0.4 - 0.19 * theta.cos() + 0.105 * theta.sin()) / tau.sqrt();
    let r = run(0.4);
    let survival = (-increment / 0.2).exp();
    close(r.horizon_cumulative_crash_prob.val, 1. - survival);
    close(
        r.horizon_cumulative_crash_prob.d1[0],
        survival * drift / 0.2,
    );
    close(r.expected_crash_adjusted_return.val, 0.);
    for h in [1., 2.] {
        close(
            run(h).horizon_cumulative_crash_prob.val,
            1. - (-0.78_f64 / 0.2).exp(),
        );
    }
}

#[test]
fn zero_regret_falls_back_to_uniform_and_distances_are_in_payoff_units() {
    use ql_portfolio::{
        HartMasColellRegretMatchingPortfolioSpec,
        evaluate_hart_mascolell_regret_matching_allocation as regret,
    };
    let mut s = HartMasColellRegretMatchingPortfolioSpec {
        strategy_payoff_history: vec![],
        realized_action_weights_history: vec![],
        regret_inertia_mu: 1.,
        exploration_epsilon: 0.,
    };
    for _ in 0..2 {
        let r = regret(&s);
        assert_eq!(r.next_period_regret_matching_weights, [1. / 3.; 3]);
        assert_eq!(r.blackwell_approachability_distance, 0.);
        assert_eq!(r.theoretical_no_regret_upper_bound, 0.);
        s.strategy_payoff_history = vec![[1.; 3]];
        s.realized_action_weights_history = vec![[1., 0., 0.]];
    }
    for u in [1., 1e180, 1e-180] {
        s.strategy_payoff_history = vec![[0., 3. * u, 4. * u]];
        let r = regret(&s);
        close(r.blackwell_approachability_distance / u, 5.);
        close(r.next_period_regret_matching_weights[1], 3. / 7.);
        close(r.next_period_regret_matching_weights[2], 4. / 7.);
    }
}

#[test]
fn symmetric_liquidity_risk_uses_the_magnitude_of_a_short_position() {
    use ql_portfolio::{
        FoucaultVanDerMerweLobLiquidityLvarSpec,
        evaluate_foucault_vandermerwe_lob_schedule_and_lvar as risk,
    };
    let run = |position| {
        risk(&FoucaultVanDerMerweLobLiquidityLvarSpec {
            mid_price: 100.,
            fundamental_volatility: 0.21,
            informed_trader_share_pi: 0.25,
            exponential_order_size_rate_lambda: 0.8,
            order_processing_fee_c: 0.0002,
            position_notional: position,
            mean_relative_bid_ask_spread: 0.001,
            std_relative_bid_ask_spread: 0.0004,
            spread_tail_scaling_a: 1.5,
            confidence_z_alpha: 2.33,
            liquidation_horizon_days: 5.,
            market_adv_notional: 1e7,
            permanent_impact_gamma: 0.02,
        })
    };
    let long = run(1e6);
    close(long.exogenous_spread_liquidity_cost, 1000.);
    assert_eq!(long, run(-1e6));
    let zero = run(0.);
    assert_eq!(zero.total_liquidity_adjusted_var_lvar, 0.);
    assert_eq!(zero.liquidity_share_of_total_lvar, 0.);
    close(
        run(1e-20).liquidity_share_of_total_lvar,
        run(-1e-20).liquidity_share_of_total_lvar,
    );
}

#[test]
fn brock_hommes_profit_lags_and_stationary_costs_match_the_full_recurrence() {
    use ql_portfolio::{
        BrockHommesAdaptiveBeliefSpec, evaluate_brock_hommes_adaptive_belief_switching as run,
    };
    let mut s = BrockHommesAdaptiveBeliefSpec {
        initial_price_deviation: 0.4,
        risk_free_rate: 0.04,
        fundamentalist_damping_v1: 0.75,
        chartist_trend_extrapolation_g: 1.23,
        fundamentalist_info_cost_c1: 0.15,
        intensity_of_choice_beta: 2.3,
        fitness_memory_eta: 0.6,
        risk_aversion_sigma2: 0.18,
        shock_innovations: vec![0.03, -0.05, -0.05, 0.2],
    };
    // Update the two accumulated profits separately, using the order
    // decided two periods before each realized excess return.
    let r = run(&s);
    for (x, y) in r.price_deviation_trajectory.iter().zip([
        0.4,
        0.4327754097600083,
        0.39721152937332666,
        0.35805848150777925,
        0.5563820600159393,
    ]) {
        close(*x, y);
    }
    close(r.terminal_chartist_fraction, 0.6405697146998414);
    s.initial_price_deviation = 0.;
    s.shock_innovations = vec![0.; 300];
    let stationary = run(&s);
    close(stationary.terminal_chartist_fraction, 0.7031827112198086);
    close(r.steady_state_jacobian_eigenvalue, 1.0456997128706809);
    close(r.critical_bifurcation_beta, 1.1276182688534218);
    s.intensity_of_choice_beta = r.critical_bifurcation_beta;
    close(run(&s).steady_state_jacobian_eigenvalue, 1.);
    s.chartist_trend_extrapolation_g = 1.01;
    assert_eq!(run(&s).critical_bifurcation_beta, f64::INFINITY);
    s.chartist_trend_extrapolation_g = 1.5;
    assert_eq!(run(&s).critical_bifurcation_beta, 0.);
}

#[test]
fn treynor_mazuy_and_lppl_retain_units_and_drop_unidentified_columns_in_order() {
    use ql_portfolio::{
        DgtwTreynorMazuyTimingSpec, SornetteLpplBubbleCrashSpec,
        calibrate_sornette_lppl_bubble_and_crash_hazard as lppl,
        evaluate_dgtw_characteristic_and_treynor_mazuy_timing as timing,
    };
    let mut s = DgtwTreynorMazuyTimingSpec {
        current_weights: vec![],
        lagged_weights: vec![],
        stock_returns: vec![],
        current_char_bench_returns: vec![],
        lagged_char_bench_returns: vec![],
        portfolio_excess_series: vec![1., 2., 3.],
        market_excess_series: vec![2.; 3],
    };
    let flat = timing(&s);
    close(flat.treynor_mazuy_selectivity_alpha, 2.);
    close(flat.treynor_mazuy_market_beta, 0.);
    close(flat.treynor_mazuy_timing_gamma, 0.);
    close(flat.treynor_mazuy_r_squared, 0.);
    for unit in [1., 1e-10, 1e-180, 1e180] {
        let grid = [-2., -1., 0., 1., 2.];
        s.market_excess_series = grid.map(|x| unit * x).to_vec();
        s.portfolio_excess_series = grid.map(|x| unit * (1.5 + 0.5 * x - 2. * x * x)).to_vec();
        let r = timing(&s);
        close(r.treynor_mazuy_selectivity_alpha / unit, 1.5);
        close(r.treynor_mazuy_market_beta, 0.5);
        close(r.treynor_mazuy_timing_gamma * unit, -2.);
        close(r.treynor_mazuy_r_squared, 1.);
    }
    // ω=0 makes the cosine column a copy of the power term.
    let f = lppl(&SornetteLpplBubbleCrashSpec {
        observation_times: vec![0., 3.],
        log_prices: vec![3., 4.],
        critical_time_tc: 4.,
        power_law_exponent_m: 0.5,
        log_periodic_omega: 0.,
        expected_crash_drop_kappa: 0.2,
        ridge_penalty: 0.,
    });
    for (x, y) in f.linear_params_a_b_c1_c2.into_iter().zip([5., -1., 0., 0.]) {
        close(x, y);
    }
    close(f.terminal_crash_hazard_rate, 2.5);
    assert_eq!(f.sornette_damping_parameter, f64::INFINITY);
}

#[test]
fn overhang_is_neutral_at_cost_and_lottery_drag_tracks_signed_skew() {
    use ql_portfolio::{
        BarberisJinWangProspectAnomalySpec,
        evaluate_barberis_jin_wang_prospect_overhang_and_skew_anomaly,
    };
    let report = |price, unit, skew, gamma| {
        evaluate_barberis_jin_wang_prospect_overhang_and_skew_anomaly(
            &BarberisJinWangProspectAnomalySpec {
                current_price: price * unit,
                reference_purchase_price: 100. * unit,
                return_volatility: 0.2,
                return_skewness: skew,
                prospect_loss_aversion_lambda: 2.,
                prospect_diminishing_sensitivity_alpha: 0.5,
                prelec_probability_weighting_gamma: gamma,
                mental_accounting_integration_b0: 0.3,
                capm_beta: 1.2,
                equity_risk_premium: 0.08,
            },
        )
    };
    let flat = report(100., 1., 0., 0.6);
    close(flat.prior_gain_cushion_utility, 0.);
    close(flat.prior_loss_pain_amplification, 0.);
    close(flat.bjw_equilibrium_expected_excess_return, 0.096);
    let lottery = report(100., 1., 1.5, 0.6);
    let weight = |p: f64| (-(-p.ln()).powf(0.6)).exp();
    let drag = -0.2 * (2. * weight(0.2) - 0.5 * weight(0.8));
    close(lottery.lottery_skewness_overvaluation_drag, drag);
    close(
        report(100., 1., -1.5, 0.6).lottery_skewness_overvaluation_drag,
        -drag,
    );
    for unit in [1., 1e-120, 1e120] {
        let r = report(75., unit, -1.5, 1.);
        close(r.capital_gains_overhang_cgo, -0.25);
        close(r.prior_loss_pain_amplification, 1.);
        close(r.lottery_skewness_overvaluation_drag, 0.);
    }
}
