use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_portfolio::*;

type D = Dual2<2>;
fn near(x: f64, y: f64) {
    assert!((x - y).abs() <= 3e-12 * (1. + y.abs()), "{x:e} vs {y:e}");
}

fn regimes() -> TsayEgarchHamiltonRegimeSpec {
    TsayEgarchHamiltonRegimeSpec {
        returns: vec![0.],
        initial_variance: 1.,
        egarch_omega: 0.,
        egarch_alpha: 0.1,
        egarch_leverage_gamma: -0.2,
        egarch_beta: 0.9,
        calm_mean: -0.1,
        crisis_mean: 0.1,
        calm_vol: 0.01,
        crisis_vol: 0.01,
        stay_calm_p00: 0.95,
        stay_crisis_p11: 0.95,
    }
}

#[test]
fn egarch_uses_the_absolute_innovation_and_signed_response_slopes() {
    let mut s = regimes();
    let r = evaluate_tsay_egarch_and_hamilton_markov_switching(&s);
    near(
        r.terminal_egarch_log_variance,
        -0.1 * (2. / std::f64::consts::PI).sqrt(),
    );
    near(r.egarch_negative_shock_asymmetry_ratio, -3.);
    s.egarch_leverage_gamma = -s.egarch_alpha;
    assert!(
        evaluate_tsay_egarch_and_hamilton_markov_switching(&s)
            .egarch_negative_shock_asymmetry_ratio
            .is_nan()
    );
}

#[test]
fn symmetric_switching_retains_stationarity_and_between_regime_risk() {
    for stay in [0.95, 1_f64 - 0.5 * f64::EPSILON] {
        let r = evaluate_tsay_egarch_and_hamilton_markov_switching(&TsayEgarchHamiltonRegimeSpec {
            stay_calm_p00: stay,
            stay_crisis_p11: stay,
            ..regimes()
        });
        near(r.ergodic_crisis_probability, 0.5);
        near(r.terminal_filtered_crisis_probability, 0.5);
        near(r.regime_blended_conditional_vol, 0.0101_f64.sqrt());
    }
}

#[test]
fn dcc_large_equal_asset_volatilities_remain_in_return_units() {
    let c = D::from_value;
    let u = 1e154;
    let r = evaluate_tsay_gjr_and_dcc_garch_dynamic_correlation(&TsayGjrDccGarchSpec {
        bivariate_returns: vec![],
        omega: [c(0.5 * u * u); 2],
        alpha: [c(0.1); 2],
        gjr_gamma: [c(0.); 2],
        beta: [c(0.4); 2],
        unconditional_corr: D::variable(0.5, 0),
        dcc_a: c(0.1),
        dcc_b: c(0.8),
    });
    let vol = r.terminal_equal_weight_portfolio_vol;
    near(vol.val / u, 0.75_f64.sqrt());
    near(vol.d1[0] / u, 0.25 / 0.75_f64.sqrt());
}

fn lvar<T: Real>(
    split: f64,
    size: T,
    gamma: T,
    days: T,
) -> FoucaultVanDerMerweLobLiquidityLvarReport<T> {
    let c = T::from_f64;
    evaluate_foucault_vandermerwe_lob_schedule_and_lvar(&FoucaultVanDerMerweLobLiquidityLvarSpec {
        mid_price: c(100. / split),
        fundamental_volatility: c(0.21),
        informed_trader_share_pi: c(0.25),
        exponential_order_size_rate_lambda: c(0.8 / split),
        order_processing_fee_c: c(0.0002),
        position_notional: size,
        mean_relative_bid_ask_spread: c(0.001),
        std_relative_bid_ask_spread: c(0.0004),
        spread_tail_scaling_a: c(1.5),
        confidence_z_alpha: c(2.33),
        liquidation_horizon_days: days,
        market_adv_notional: c(1e7),
        permanent_impact_gamma: gamma,
    })
}

#[test]
fn share_splits_leave_cash_liquidity_risk_unchanged_and_scale_the_book() {
    let base = lvar(1., 1e6, 0., 5.);
    for split in [0.01, 1., 2., 100.] {
        let r = lvar(split, 1e6, 0., 5.);
        near(
            r.glosten_sandas_small_trade_half_spread * split,
            base.glosten_sandas_small_trade_half_spread,
        );
        near(
            r.glosten_sandas_marginal_slope * split * split,
            base.glosten_sandas_marginal_slope,
        );
        near(
            r.equilibrium_quoted_ask_depth_q / split,
            base.equilibrium_quoted_ask_depth_q,
        );
        near(
            r.total_liquidity_adjusted_var_lvar,
            base.total_liquidity_adjusted_var_lvar,
        );
        near(
            r.glosten_sandas_small_trade_half_spread
                + r.glosten_sandas_marginal_slope * r.equilibrium_quoted_ask_depth_q,
            0.07 / split,
        );
        assert_eq!(r.endogenous_market_impact_cost, 0.);
    }
}

#[test]
fn square_root_execution_uses_actual_participation_even_within_one_day() {
    for sign in [1., -1.] {
        let r = lvar(
            1.,
            D::variable(1e6 * sign, 0),
            D::from_value(0.02),
            D::variable(0.25, 1),
        );
        let impact = r.endogenous_market_impact_cost;
        let expected = 2e4 * 0.4_f64.sqrt();
        near(impact.val, expected);
        near(impact.d1[0], sign * 1.5 * expected / 1e6);
        near(impact.d1[1], -2. * expected);
        near(impact.d2[0][1], -2. * impact.d1[0]);
    }
}

#[test]
fn discounted_pair_gain_charges_current_cost_against_discounted_next_period_reward() {
    for cost in [0., 0.5] {
        let mut s = GarleanuPedersenDynamicAimSpec {
            current_weights: [0., 0.],
            fast_alpha_signal: [0.1, 0.],
            slow_alpha_signal: [0., 0.],
            fast_decay_phi: 0.2,
            slow_decay_phi: 0.1,
            covariance_2x2: [[0.1, 0.], [0., 0.1]],
            risk_aversion_gamma: 2.,
            transaction_cost_lambda: cost,
            discount_rate_rho: 0.25,
        };
        let r = evaluate_garleanu_pedersen_dynamic_aim_portfolio(&s);
        let w = r.optimal_next_weights[0];
        near(
            r.expected_net_utility_gain,
            0.75 * (0.1 * w - 0.1 * w * w) - cost * 0.05 * w * w,
        );
        s.covariance_2x2[1][0] = 0.1;
        assert!(
            evaluate_garleanu_pedersen_dynamic_aim_portfolio(&s)
                .expected_net_utility_gain
                .is_nan()
        );
    }
}

#[test]
fn external_regret_is_measured_before_policy_parameters_and_requires_paired_histories() {
    for mu in [0., 1., 3.] {
        let mut s = HartMasColellRegretMatchingPortfolioSpec {
            strategy_payoff_history: vec![[0., 3., 4.]],
            realized_action_weights_history: vec![[1., 0., 0.]],
            regret_inertia_mu: mu,
            exploration_epsilon: 1.,
        };
        let r = evaluate_hart_mascolell_regret_matching_allocation(&s);
        assert_eq!(r.cumulative_counterfactual_regrets, [0., 3., 4.]);
        near(r.hannan_external_regret_per_period, 4.);
        near(r.blackwell_approachability_distance, 5.);
        near(
            r.next_period_regret_matching_weights[2],
            (4. * mu + 1.) / (7. * mu + 3.),
        );
        s.strategy_payoff_history.push([0., 0., 0.]);
        assert!(
            evaluate_hart_mascolell_regret_matching_allocation(&s)
                .hannan_external_regret_per_period
                .is_nan()
        );
    }
}

#[test]
fn unpaired_lppl_observations_do_not_manufacture_a_perfect_fit() {
    let v = calibrate_sornette_lppl_bubble_and_crash_hazard(&SornetteLpplBubbleCrashSpec {
        observation_times: vec![0., 3.],
        log_prices: vec![3., 4., 1000.],
        critical_time_tc: 4.,
        power_law_exponent_m: 0.5,
        log_periodic_omega: 0.,
        expected_crash_drop_kappa: 0.2,
        ridge_penalty: 0.,
    });
    assert!(v.fitted_rmse.is_nan());
    assert!(v.terminal_crash_hazard_rate.is_nan());
}

#[test]
fn kyle_depth_reciprocates_impact_and_ekop_zero_counts_have_finite_evidence() {
    let s = FoucaultKyleEkopPinSpec {
        prior_price_p0: 100.,
        insider_valuation_v: 101.,
        fundamental_std_sigma_v: 2e-15,
        noise_order_std_sigma_u: 10.,
        event_prob_alpha: 0.5,
        bad_news_prob_delta: 0.5,
        informed_arrival_mu: 1e100,
        uninformed_buy_eps_b: 1e-250,
        uninformed_sell_eps_s: 1.,
        observed_buys_b: 0.,
        observed_sells_s: 0.,
    };
    let r = evaluate_foucault_kyle_lambda_and_ekop_pin(&s);
    near(r.kyle_market_depth_inverse * r.kyle_illiquidity_lambda, 1.);
    near(r.posterior_event_probability, 0.);
}

#[test]
fn long_one_sided_order_flow_preserves_the_small_adverse_selection_spread() {
    for sign in [1., -1.] {
        let r =
            evaluate_ohara_glosten_milgrom_sequential_spread(&OharaGlostenMilgromSequentialSpec {
                low_value_vl: 90.,
                high_value_vh: 110.,
                initial_prior_p0: 0.5,
                informed_trader_fraction_mu: 0.3,
                informed_signal_accuracy_theta: 0.8,
                dealer_inventory_gamma: 0.01,
                signed_order_flow: vec![sign; 200],
            });
        let odds = (0.59f64 / 0.41f64).powi(200);
        let exact = 20. * odds * (0.59f64.powi(2) - 0.41f64.powi(2))
            / ((odds * 0.59 + 0.41) * (odds * 0.41 + 0.59));
        near(r.terminal_adverse_selection_spread / exact, 1.);
    }
}

#[test]
fn mirrored_pair_covariances_require_matching_risk_and_fail_without_growing_the_tape() {
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.01));
    let c = TapeVar::from_f64;
    let s = GarleanuPedersenDynamicAimSpec {
        current_weights: [c(0.), c(0.)],
        fast_alpha_signal: [c(0.1), c(0.)],
        slow_alpha_signal: [c(0.), c(0.)],
        fast_decay_phi: c(0.2),
        slow_decay_phi: c(0.1),
        covariance_2x2: [[c(0.1), x], [c(0.01), c(0.1)]],
        risk_aversion_gamma: c(2.),
        transaction_cost_lambda: c(0.5),
        discount_rate_rho: c(0.25),
    };
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    assert!(
        evaluate_garleanu_pedersen_dynamic_aim_portfolio(&s)
            .optimal_trading_speed_a
            .val()
            .is_nan()
    );
    assert_eq!(before, state());
}

fn rdu(alpha: f64, beta: f64, probabilities: [f64; 4]) -> WakkerPrelecChoquetProspectReport {
    evaluate_wakker_prelec_rdu_and_choquet_ambiguity(&WakkerPrelecChoquetProspectSpec {
        sorted_outcomes: [-1., 0., 0., 0.],
        state_probabilities: probabilities,
        reference_point: 0.,
        prelec_curvature_alpha: alpha,
        prelec_elevation_beta: beta,
        tk_value_exponent: 1.,
        loss_aversion_lambda: 1.,
        ambiguity_aversion_delta: 0.,
    })
}

#[test]
fn prelec_interior_fixed_point_exists_uniquely_only_for_nonunit_curvature() {
    for (alpha, beta) in [(0.8, 1.2), (1.2, 0.8), (1., 1.), (1., 2.)] {
        let v = rdu(alpha, beta, [0.25; 4]);
        let p = v.prelec_inflection_fixed_point;
        if alpha == 1. {
            assert!(p.is_nan());
        } else {
            assert!(p > 0. && p < 1.);
            near(p, (-beta * (-p.ln()).powf(alpha)).exp());
        }
    }
}

#[test]
fn rank_weights_distinguish_rare_nonzero_probabilities_from_impossible_states() {
    let r = rdu(0.3, 1., [1e-20, 0., 0., 1.]);
    let weight = -(-(-(-1e-20_f64).ln_1p()).powf(0.3)).exp_m1();
    near(r.prospect_certainty_equivalent / weight, -1.);
    let p = 1e-20;
    let s = WakkerTverskyKahnemanCptSpec {
        scenario_returns: [-0.8, -0.5, 0.1, 0.2],
        scenario_probabilities: [0.2, p, 0.5, 0.3],
        reference_return: 0.,
        alpha_gain: 1.,
        beta_loss: 1.,
        loss_aversion_lambda: 1.,
        prelec_gamma_gain: 0.7,
        prelec_gamma_loss: 0.7,
        prelec_delta: 1.,
    };
    let v = evaluate_wakker_tversky_kahneman_cumulative_prospect_utility(&s);
    let z = -0.2_f64.ln();
    near(
        v.decision_weights[1] / p,
        0.7 * z.powf(-0.3) * (-z.powf(0.7)).exp() / 0.2,
    );
}

#[test]
fn incomplete_or_negative_probability_mass_is_not_a_valid_four_state_distribution() {
    for probabilities in [[0.125; 4], [-0.1, 0.2, 0.4, 0.5]] {
        assert!(
            rdu(0.7, 1., probabilities)
                .prospect_certainty_equivalent
                .is_nan()
        );
        let v = evaluate_wakker_tversky_kahneman_cumulative_prospect_utility(
            &WakkerTverskyKahnemanCptSpec {
                scenario_returns: [-0.8, -0.5, 0.1, 0.2],
                scenario_probabilities: probabilities,
                reference_return: 0.,
                alpha_gain: 1.,
                beta_loss: 1.,
                loss_aversion_lambda: 1.,
                prelec_gamma_gain: 0.7,
                prelec_gamma_loss: 0.7,
                prelec_delta: 1.,
            },
        );
        assert!(v.cumulative_prospect_utility.is_nan());
    }
}

#[test]
fn the_two_weights_still_sum_to_one_when_the_large_probability_rounds_to_one() {
    let p = 1e-20;
    let v = evaluate_wakker_tversky_kahneman_cumulative_prospect_utility(
        &WakkerTverskyKahnemanCptSpec {
            scenario_returns: [0.1, 0.2, 0.3, 1.],
            scenario_probabilities: [p, 0., 0., 1.],
            reference_return: 0.,
            alpha_gain: 1.,
            beta_loss: 1.,
            loss_aversion_lambda: 1.,
            prelec_gamma_gain: 0.3,
            prelec_gamma_loss: 0.3,
            prelec_delta: 1.,
        },
    );
    let large = (-(-(-p).ln_1p()).powf(0.3)).exp();
    near(v.decision_weights[3], large);
    near(v.decision_weights.iter().sum(), 1.);
    let r = evaluate_wakker_prelec_rdu_and_choquet_ambiguity(&WakkerPrelecChoquetProspectSpec {
        sorted_outcomes: [0.1, 0.2, 0.3, 1.],
        state_probabilities: [p, 0., 0., 1.],
        reference_point: 0.,
        prelec_curvature_alpha: 0.3,
        prelec_elevation_beta: 1.,
        tk_value_exponent: 1.,
        loss_aversion_lambda: 1.,
        ambiguity_aversion_delta: 0.,
    });
    near(r.prelec_weighted_tail_prob, large);
    near(r.prospect_certainty_equivalent, 0.1 + 0.9 * large);
}

#[test]
fn zero_prior_still_has_the_one_sided_event_likelihood_derivative() {
    let c = D::from_value;
    let v = evaluate_foucault_kyle_lambda_and_ekop_pin(&FoucaultKyleEkopPinSpec {
        prior_price_p0: c(100.),
        insider_valuation_v: c(101.),
        fundamental_std_sigma_v: c(1.),
        noise_order_std_sigma_u: c(10.),
        event_prob_alpha: D::variable(0., 0),
        bad_news_prob_delta: c(0.5),
        informed_arrival_mu: D::variable(0.2, 1),
        uninformed_buy_eps_b: c(10.),
        uninformed_sell_eps_s: c(10.),
        observed_buys_b: c(0.),
        observed_sells_s: c(0.),
    });
    let e = (-0.2_f64).exp();
    let post = v.posterior_event_probability;
    near(post.val, 0.);
    near(post.d1[0], e);
    near(post.d2[0][1], -e);
    near(post.d2[0][0], 2. * e * (1. - e));
}

#[test]
fn a_zero_mass_reference_state_does_not_contribute_a_fractional_power_derivative() {
    let c = D::from_value;
    let v = evaluate_wakker_tversky_kahneman_cumulative_prospect_utility(
        &WakkerTverskyKahnemanCptSpec {
            scenario_returns: [D::variable(0., 0), c(0.2), c(0.3), D::variable(0.7, 1)],
            scenario_probabilities: [c(0.), c(0.), c(0.), c(1.)],
            reference_return: c(0.),
            alpha_gain: c(0.88),
            beta_loss: c(0.88),
            loss_aversion_lambda: c(2.25),
            prelec_gamma_gain: c(0.3),
            prelec_gamma_loss: c(0.3),
            prelec_delta: c(1.),
        },
    );
    let ce = v.cpt_certainty_equivalent;
    assert!(ce.all_lanes_finite(), "{ce:?}");
    near(ce.val, 0.7);
    near(ce.d1[0], 0.);
    near(ce.d1[1], 1.);
}

#[test]
fn news_variance_shares_are_unit_free_and_unavailable_without_innovations() {
    for scale in [1., 1e308, 0.] {
        let r = evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller(
            &CochraneHansenJagannathanSdfSpec {
                mean_excess_returns: [0.02, 0.],
                excess_return_cov: [[0.0004, 0.], [0., 0.0009]],
                risk_free_rate: 0.02,
                candidate_sdf_pricing_errors: [0.01, 0.],
                steady_state_log_dp_ratio: 0.,
                var1_companion_matrix: [[0.5, 0.], [0., 0.5]],
                state_innovation_cov: [[scale, 0.], [0., scale]],
            },
        );
        near(r.max_sharpe_ratio, 1.);
        if scale == 0. {
            assert!(r.discount_rate_news_variance_share.is_nan());
            assert!(r.cash_flow_news_variance_share.is_nan());
        } else {
            near(r.discount_rate_news_variance_share, 1. / 17.);
            near(r.cash_flow_news_variance_share, 16. / 17.);
        }
    }
}

#[test]
fn common_regret_score_scaling_preserves_the_probability_simplex() {
    for mu in [1., 1e308, 1e-310] {
        let v = evaluate_hart_mascolell_regret_matching_allocation(
            &HartMasColellRegretMatchingPortfolioSpec {
                strategy_payoff_history: vec![[0., 1., 1.]],
                realized_action_weights_history: vec![[1., 0., 0.]],
                regret_inertia_mu: mu,
                exploration_epsilon: 0.,
            },
        );
        near(v.next_period_regret_matching_weights[1], 0.5);
        near(v.next_period_regret_matching_weights[2], 0.5);
        near(v.weight_simplex_sum_error, 0.);
    }
}

#[test]
fn reverse_event_risk_excludes_a_structurally_impossible_news_direction() {
    let (probability, grad) = TapeScope::value_and_gradient(&[0.5], |x| {
        let c = TapeVar::from_f64;
        evaluate_foucault_kyle_lambda_and_ekop_pin(&FoucaultKyleEkopPinSpec {
            prior_price_p0: c(100.),
            insider_valuation_v: c(101.),
            fundamental_std_sigma_v: c(1.),
            noise_order_std_sigma_u: c(10.),
            event_prob_alpha: x[0],
            bad_news_prob_delta: c(1.),
            informed_arrival_mu: c(50.),
            uninformed_buy_eps_b: c(50.),
            uninformed_sell_eps_s: c(50.),
            observed_buys_b: c(1500.),
            observed_sells_s: c(72.),
        })
        .posterior_event_probability
    });
    let p = 1. / (1. + (50. - 72. * 2_f64.ln()).exp());
    near(probability, p);
    near(grad[0], 4. * p * (1. - p));
}

#[test]
fn reverse_filter_risk_excludes_the_unreachable_regime_even_under_a_tail_emission() {
    let (p, g) = TapeScope::value_and_gradient(&[0.5], |x| {
        let c = TapeVar::from_f64;
        evaluate_tsay_egarch_and_hamilton_markov_switching(&TsayEgarchHamiltonRegimeSpec {
            returns: vec![c(1.), c(1.)],
            initial_variance: c(1.),
            egarch_omega: c(0.),
            egarch_alpha: c(0.1),
            egarch_leverage_gamma: c(-0.2),
            egarch_beta: c(0.9),
            calm_mean: c(0.),
            crisis_mean: c(1.),
            calm_vol: c(0.01),
            crisis_vol: c(0.01),
            stay_calm_p00: c(1.),
            stay_crisis_p11: x[0],
        })
        .terminal_filtered_crisis_probability
    });
    near(p, 0.);
    near(g[0], 0.);
}
