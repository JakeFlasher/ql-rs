use ql_ad::{Dual2, Real, TapeScope};
use ql_portfolio::*;

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 2e-12 * (1. + expected.abs()),
        "{x} vs {expected}"
    );
}

#[test]
fn posted_limit_orders_cannot_cross_the_minimum_tick() {
    for ticks in [1., 1.1, 2., 5.] {
        let v = evaluate_foucault_kadan_kandel_dynamic_lob_resiliency(
            &FoucaultKadanKandelDynamicLobResiliencyConfig {
                order_arrival_rate_lambda: 0.02,
                patient_trader_proportion: 0.15,
                waiting_cost_rate_bps: 0.4,
                minimum_tick_size_bps: 0.08,
                current_spread_in_ticks: ticks,
            },
        );
        assert!(v.equilibrium_spread_improvement_ticks >= 0.);
        assert!(ticks - v.equilibrium_spread_improvement_ticks >= 1.);
    }
}

#[test]
fn execution_surplus_and_private_threshold_use_the_given_fill_probability() {
    for psi in [0.001, 0.5, 0.99999] {
        let v = evaluate_hollifield_miller_sandas_limit_order_tradeoff(
            &HollifieldMillerSandasLobSpec {
                quote_distance_ticks: 0.1,
                execution_probability: psi,
                conditional_pick_off_loss_ticks: 0.001,
                market_order_half_spread_ticks: 0.05,
                trader_private_valuation_ticks: 2.,
            },
        );
        close(v.expected_limit_order_payoff_ticks, psi * 2.099);
        close(v.expected_market_order_payoff_ticks, 1.95);
        let threshold = v.indifference_valuation_threshold_ticks;
        close(psi * (threshold + 0.099), threshold - 0.05);
    }
}

#[test]
fn equal_unit_changes_preserve_cycle_intensities_and_discrete_spreads() {
    let indicators = |s: f64| {
        let v = evaluate_foucault_kadan_kandel_make_take_liquidity_cycles(
            &FoucaultKadanKandelMakeTakeSpec {
                tick_half_spread: s * 0.01,
                maker_rebate: s * 0.002,
                taker_fee: s * 0.003,
                taker_valuation_gain: s * 0.025,
                maker_monitoring_cost: s * 0.003,
            },
        );
        close(v.maker_posting_intensity, 4.);
        close(v.taker_taking_intensity, 10. / 3.);
        close(v.expected_liquidity_cycle_duration, 0.55);
        close(v.equilibrium_trading_rate, 1. / 0.55);
        evaluate_harris_minimum_tick_size_discrete_spread_depth(&HarrisMinimumTickSpreadSpec {
            minimum_tick_size: s * 0.01,
            latent_continuous_spread: s * 0.014,
            stock_price_level: s * 24.,
            queue_depth_elasticity: 1.35,
        })
    };
    let base = indicators(1.);
    for s in [1e-200, 1e-8, 1e200] {
        let v = indicators(s);
        close(
            v.binding_one_tick_probability,
            base.binding_one_tick_probability,
        );
        close(
            v.expected_discrete_spread_bps,
            base.expected_discrete_spread_bps,
        );
        close(
            v.displayed_depth_multiplier,
            base.displayed_depth_multiplier,
        );
    }
}

#[test]
fn dark_venue_absence_has_no_lit_effect_and_fill_probability_is_bounded() {
    for accessible in [0., 1.] {
        let v =
            evaluate_buti_rindi_werner_dark_pool_lob_competition(&ButiRindiWernerDarkPoolSpec {
                lit_book_inside_depth: 0.1,
                baseline_lit_half_spread_bps: 300.,
                fundamental_volatility_bps: 1.,
                institutional_patient_share: 0.8,
                dark_pool_accessibility: accessible,
            });
        assert!((0. ..=1.).contains(&v.dark_pool_fill_probability));
        if accessible == 0. {
            close(v.dark_pool_volume_share, 0.);
            close(v.dark_pool_fill_probability, 0.);
            close(v.equilibrium_lit_half_spread_bps, 300.);
            close(v.institutional_cost_savings_bps, 0.);
        }
    }
}

#[test]
fn no_trigger_means_no_extra_hazard_or_impact() {
    let r = evaluate_large_hawkes_order_book_resiliency(&LargeHawkesLobResiliencySpec {
        baseline_replenishment_rate: 1.,
        depletion_replenishment_excitation: 0.,
        replenishment_decay_rate: 3.,
        aggressive_order_self_excitation: 0.,
        depletion_spread_widening_bps: 0.,
    });
    close(r.cumulative_replenishment_response, 0.);
    close(r.resiliency_half_life_ms, 1000. * std::f64::consts::LN_2);
    close(r.residual_spread_at_250ms_bps, 0.);
    let r = evaluate_biais_hillion_spatt_diagonal_order_flow(&BiaisHillionSpattOrderFlowSpec {
        relative_bid_ask_spread: 2.,
        relative_inside_depth: 0.4,
        diagonal_self_excitation: 0.5,
        prior_aggressive_trade_intensity: 0.,
        baseline_arrival_rate: 0.025,
    });
    close(r.short_horizon_midpoint_impact_bps, 0.);
    close(
        r.liquidity_replenishment_hazard,
        0.025 * (1.3 + 0.45 / 0.4 + 0.15),
    );
}

#[test]
fn glosten_average_markup_integrates_to_the_marginal_quote_at_zero_and_small_sizes() {
    fn book<T: Real>(q: T) -> GlostenOpenLimitOrderBookMetrics<T> {
        evaluate_glosten_open_limit_order_book_upper_tail_spread(&GlostenOpenLimitOrderBookSpec {
            fundamental_value_volatility: T::from_f64(0.08),
            adverse_selection_intensity: T::from_f64(0.35),
            order_size_decay_lambda: T::from_f64(0.02),
            executed_order_quantity: q,
        })
    }
    for q in [0., 1e-6, 1.] {
        let x = Dual2::<1>::variable(q, 0);
        let v = book(x);
        close(v.zero_quantity_small_trade_spread.val, 2.8);
        close(v.marginal_ask_revision_at_q.val, 1.4 + 0.028 * q);
        close(
            (x * v.average_discriminatory_execution_markup).d1[0],
            v.marginal_ask_revision_at_q.val,
        );
        close(v.total_glosten_book_spread_at_q.d1[0], 0.056);
        let _guard = TapeScope::guard();
        let a = TapeScope::with_active(|t| t.input(q));
        let out = a * book(a).average_discriminatory_execution_markup;
        close(TapeScope::gradient_from(out).gradient(a), 1.4 + 0.028 * q);
    }
}

#[test]
fn crowding_permits_fill_odds_above_ninety_nine_to_one() {
    let v = evaluate_parlour_limit_order_queue_crowding_execution(&ParlourLimitOrderCrowdingSpec {
        tick_half_spread: 0.1,
        own_side_queue_depth: 0.01,
        opposite_side_queue_depth: 5.,
        market_order_arrival_rate: 10.,
        trader_urgency_beta: 1.,
    });
    close(v.limit_order_fill_probability, 10.75 / (10.75 + 0.01));
    close(
        v.marginal_submission_threshold,
        0.1 * (1. + 2. * 10.75 / 0.01),
    );
}
#[test]
fn unexcited_replenishment_has_an_exponential_wait_on_its_actual_clock() {
    for beta in [0.1, 10.] {
        let scenario = |mu| {
            evaluate_large_hawkes_order_book_resiliency(&LargeHawkesLobResiliencySpec {
                baseline_replenishment_rate: mu,
                depletion_replenishment_excitation: 0.,
                replenishment_decay_rate: beta,
                aggressive_order_self_excitation: 0.,
                depletion_spread_widening_bps: 10.,
            })
        };
        let r = scenario(0.01);
        close(r.resiliency_half_life_ms, 100_000. * std::f64::consts::LN_2);
        close(r.spread_resiliency_probability, 1.);
        close(r.residual_spread_at_250ms_bps, 10. * (-0.0025_f64).exp());
        let none = scenario(0.);
        assert_eq!(none.resiliency_half_life_ms, f64::INFINITY);
        assert_eq!(none.residual_spread_at_250ms_bps, 10.);
        assert_eq!(none.spread_resiliency_probability, 0.);
    }
}

#[test]
fn a_single_depletion_has_a_competing_event_race_and_an_isolated_median() {
    fn shock<T: Real>(rate: T) -> LargeHawkesLobResiliencyMetrics<T> {
        evaluate_large_hawkes_order_book_resiliency(&LargeHawkesLobResiliencySpec {
            baseline_replenishment_rate: rate,
            depletion_replenishment_excitation: rate,
            replenishment_decay_rate: rate,
            aggressive_order_self_excitation: rate,
            depletion_spread_widening_bps: T::from_f64(10.),
        })
    }
    let r = shock(Dual2::<1>::variable(1., 0));
    // With four equal rates, P(aggressive first) = integral_0^1 (1-x) exp(-2x) dx.
    close(
        r.spread_resiliency_probability.val,
        (3. - (-2_f64).exp()) / 4.,
    );
    close(r.spread_resiliency_probability.d1[0], 0.);
    let h = r.resiliency_half_life_ms;
    let t = h.val / 1000.;
    close(t - (-t).exp_m1(), std::f64::consts::LN_2);
    close(h.d1[0], -h.val);
    close(h.d2[0][0], 2. * h.val);
    close(
        r.residual_spread_at_250ms_bps.val,
        10. * (-0.25 + (-0.25f64).exp_m1()).exp(),
    );
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(1.));
    let out = shock(rate);
    close(
        TapeScope::gradient_from(out.resiliency_half_life_ms).gradient(rate),
        -h.val,
    );
    let r = evaluate_large_hawkes_order_book_resiliency(&LargeHawkesLobResiliencySpec {
        baseline_replenishment_rate: 0.,
        depletion_replenishment_excitation: 0.2,
        replenishment_decay_rate: 1.,
        aggressive_order_self_excitation: 0.5,
        depletion_spread_widening_bps: 1.,
    });
    // With no baseline the direct response may never arrive.
    close(
        r.spread_resiliency_probability,
        0.2 / 0.7 * (-(-0.7_f64).exp_m1()),
    );
    assert_eq!(r.resiliency_half_life_ms, f64::INFINITY);
}

#[test]
fn small_order_sizes_bound_the_distortion_and_transfer_cost() {
    let supply = |n, q| {
        evaluate_biais_martimort_rochet_competing_liquidity_supply(
            &BiaisMartimortRochetLiquiditySupplySpec {
                competing_liquidity_providers: n,
                adverse_selection_volatility: 0.5,
                dealer_inventory_curvature: 0.2,
                institutional_order_quantity: q,
                hedging_motive_dispersion: 0.5,
            },
        )
    };
    let r = supply(5., 0.001);
    assert!((0. ..=0.001).contains(&r.nonlinear_quantity_distortion));
    close(supply(5., 0.).equilibrium_execution_transfer_cost, 0.);
    // The information wedge remains when the oligopoly markup tends to one.
    close(
        supply(1e14, 0.001).nonlinear_quantity_distortion / 0.001,
        1. / 3.,
    );
}

#[test]
fn specialist_costs_and_pick_off_premia_scale_with_price_units() {
    let specialist = |u| {
        evaluate_seppi_strategic_specialist_limit_order_book(&SeppiStrategicSpecialistLobSpec {
            minimum_tick_size: 0.05 * u,
            market_order_size_lots: 8.5,
            public_book_cost_slope: 0.018 * u,
            specialist_inventory_cost: 0.012 * u,
            limit_order_submission_cost: 0.008 * u,
        })
    };
    let jump = |u| {
        evaluate_foucault_order_placement_pick_off_risk_spread(&FoucaultOrderPlacementPickOffSpec {
            fundamental_innovation_volatility: 0.18 * u,
            private_valuation_dispersion: 0.65 * u,
            order_expiration_probability: 0.28,
            pick_off_jump_probability: 0.32,
        })
    };
    for u in [1e-8, 1e-4, 1e6] {
        let (r, f) = (specialist(u), jump(u));
        close(
            r.specialist_undercut_threshold_lots,
            specialist(1.).specialist_undercut_threshold_lots,
        );
        close(
            r.expected_execution_cost_per_share / u,
            specialist(1.).expected_execution_cost_per_share,
        );
        close(
            f.equilibrium_quoted_half_spread / u,
            jump(1.).equilibrium_quoted_half_spread,
        );
        close(
            f.limit_order_submission_share,
            jump(1.).limit_order_submission_share,
        );
    }
}

#[test]
fn rare_liquidity_fills_earn_the_expected_compensation_per_attempt() {
    let scenario = |u| {
        evaluate_handa_schwartz_limit_order_compensating_spread(&HandaSchwartzLimitOrderSpec {
            limit_order_distance_bps: 6. * u,
            transitory_liquidity_vol_bps: u,
            permanent_information_vol_bps: u,
            non_execution_chase_cost_bps: u,
            monitoring_horizon: 1.,
        })
    };
    let p = (-6_f64).exp();
    for u in [1., 1e-6, 1e3] {
        let h = scenario(u);
        close(
            p * h.equilibrium_compensating_spread_bps / 2.,
            h.adverse_selection_and_chase_loss_bps,
        );
        close(
            h.net_limit_order_expected_return_bps / u,
            scenario(1.).net_limit_order_expected_return_bps,
        );
    }
}

#[test]
fn queue_impatience_threshold_is_the_break_even_cost() {
    let queue = |cost| {
        evaluate_parlour_queue_depth_limit_order_game(&ParlourQueueLimitOrderSpec {
            own_side_queue_depth_lots: 14.,
            opposite_side_queue_depth_lots: 9.5,
            half_tick_spread_bps: 4.2,
            order_arrival_intensity: 6.8,
            impatience_waiting_cost_bps: cost,
        })
    };
    let threshold = queue(0.45).critical_impatience_cutoff;
    close(queue(100.).critical_impatience_cutoff, threshold);
    for cost in [0.001, threshold, threshold * 2.] {
        let v = queue(cost);
        let gain = 8.4 * v.marginal_limit_order_fill_prob - cost * 14. / 6.8;
        close(v.optimal_order_choice_surplus_bps, gain.max(0.));
        if cost == threshold {
            close(gain, 0.);
        }
    }
}

#[test]
fn queue_competition_and_execution_probability_use_actual_rates_and_discount() {
    let r = evaluate_rosu_dynamic_waiting_cost_limit_order_book(&RosuDynamicLimitOrderBookSpec {
        limit_trader_arrival_rate: 0.003,
        market_order_arrival_rate: 0.001,
        waiting_cost_rate_bps: 0.004,
        book_liquidity_depth_n: 3.,
        fundamental_volatility_intensity: 0.5,
    });
    close(r.liquidity_competition_ratio, 3.);
    let g = evaluate_goettler_parlour_rajan_dynamic_limit_order_market(
        &GoettlerParlourRajanDynamicLobSpec {
            trader_private_valuation_gain_bps: 0.04,
            fundamental_innovation_volatility_bps: 0.1,
            quoted_spread_width_bps: 0.1,
            best_quote_queue_depth: 0.02,
            arrival_discount_factor: 0.03,
        },
    );
    let p = 0.03 / (1. + 0.22 * 0.02 + 0.03 * 0.1);
    close(g.limit_order_execution_probability, p);
    close(
        g.limit_vs_market_order_surplus_bps,
        p * (0.09 - g.endogenous_pick_off_cost_bps) + 0.01,
    );
}

#[test]
fn the_common_rate_cancels_from_competing_queue_probabilities() {
    let book = |baseline_arrival_rate| {
        evaluate_biais_hillion_spatt_diagonal_order_flow(&BiaisHillionSpattOrderFlowSpec {
            relative_bid_ask_spread: 1.,
            relative_inside_depth: 1.,
            diagonal_self_excitation: 0.5,
            prior_aggressive_trade_intensity: 0.4,
            baseline_arrival_rate,
        })
    };
    let (ordinary, fast) = (book(1.), book(1e308));
    assert!(
        fast.liquidity_replenishment_hazard.is_finite()
            && fast.aggressive_continuation_hazard.is_finite()
    );
    close(
        fast.inside_book_healing_probability,
        ordinary.inside_book_healing_probability,
    );
    close(
        fast.short_horizon_midpoint_impact_bps,
        ordinary.short_horizon_midpoint_impact_bps,
    );
}
