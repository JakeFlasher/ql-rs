use ql_ad::{Dual2, Real};
use ql_portfolio::{
    EngleRussellAcdTradeDurationSpec, FoucaultKyleEkopPinSpec,
    HarrisRollCorwinSchultzMicrostructureSpec, HasbrouckDsswPriceDiscoverySpec,
    OharaGlostenMilgromSequentialSpec, analyze_harris_roll_corwin_schultz_microstructure as spread,
    evaluate_foucault_kyle_lambda_and_ekop_pin as pin,
    evaluate_hasbrouck_information_share_and_dssw_limits_to_arb as share,
    evaluate_ohara_glosten_milgrom_sequential_spread as learn,
    try_evaluate_engle_russell_acd_v16 as acd,
};

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 3e-12 * (1. + expected.abs()),
        "{value} vs {expected}"
    );
}

fn tape() -> HarrisRollCorwinSchultzMicrostructureSpec {
    HarrisRollCorwinSchultzMicrostructureSpec {
        trade_prices: vec![10.; 3],
        daily_highs: vec![10.; 2],
        daily_lows: vec![10.; 2],
        daily_dollar_volumes: vec![1e6; 2],
        decision_price: 10.,
        arrival_price: 10.1,
        child_fill_quantities: vec![10.],
        child_fill_prices: vec![10.15],
        total_order_quantity: 20.,
        post_trade_benchmark_price: 10.5,
        explicit_commissions: 0.1,
    }
}

#[test]
fn flat_and_missing_ticks_have_no_bid_ask_bounce() {
    let mut s = tape();
    for ticks in [vec![10.; 3], vec![8., 9., 10.], vec![10.], vec![]] {
        s.trade_prices = ticks;
        let r = spread(&s);
        assert_eq!(r.roll_serial_cov_effective_spread, 0.);
        assert_eq!(r.corwin_schultz_high_low_spread, 0.);
        assert_eq!(r.parkinson_high_low_volatility, 0.);
    }
}

#[test]
fn absolute_roll_and_relative_daily_ranges_have_different_units() {
    for unit in [1., 1e-14] {
        let mut s = tape();
        s.trade_prices = vec![99. * unit, 101. * unit, 99. * unit, 101. * unit];
        s.daily_highs = vec![101. * unit; 2];
        s.daily_lows = vec![99. * unit; 2];
        let r = spread(&s);
        close(r.roll_serial_cov_effective_spread / unit, 4.);
        close(r.corwin_schultz_high_low_spread, 0.02);
        close(
            r.parkinson_high_low_volatility,
            (101_f64 / 99.).ln() / (4. * 2_f64.ln()).sqrt(),
        );
        close(r.amihud_illiquidity_ratio * 1e6, (101_f64 / 99.).ln());
    }
}

#[test]
fn implementation_shortfall_uses_the_same_executions_in_every_leg() {
    let mut s = tape();
    for direction in [-1., 1.] {
        s.total_order_quantity = 20. * direction;
        s.child_fill_quantities = vec![10. * direction, 10. * direction];
        let r = spread(&s);
        close(r.perold_delay_cost, direction);
        close(r.perold_market_impact_cost, 0.5 * direction);
        close(r.perold_opportunity_cost, 5. * direction);
        close(
            r.perold_total_implementation_shortfall,
            6.5 * direction + 0.1,
        );
        close(r.perold_identity_conservation_error, 0.);
    }
}

#[test]
fn hasbrouck_shares_partition_efficient_variance_in_any_price_units() {
    type D = Dual2<1>;
    for unit in [1., 1e-10, 1e100] {
        let s = HasbrouckDsswPriceDiscoverySpec {
            alpha_venue1: D::from_value(0.3),
            alpha_venue2: D::from_value(0.2),
            sigma_venue1: D::variable(0.3, 0) * unit,
            sigma_venue2: D::from_value(0.2 * unit),
            venue_innovation_corr: D::from_value(-0.75),
            fundamental_dividend: D::from_value(2.),
            risk_free_rate: D::from_value(0.05),
            noise_trader_share_mu: D::from_value(0.2),
            noise_trader_sentiment_mean: D::zero(),
            noise_trader_sentiment_var: D::zero(),
            arbitrageur_risk_aversion_gamma: D::one(),
        };
        let r = share(&s);
        close(r.efficient_price_innovation_var.val / unit / unit, 0.0072);
        close(r.hasbrouck_is_lower_venue1.val, 0.125);
        close(r.hasbrouck_is_upper_venue1.val, 0.875);
        let sum = r.hasbrouck_is_midpoint_venue1 + r.hasbrouck_is_midpoint_venue2;
        close(sum.val, 1.);
        close(sum.d1[0], 0.);
        close(sum.d2[0][0], 0.);
        close(r.dssw_fundamental_price.val, 40.);
    }
}

#[test]
fn signed_order_learning_can_recover_from_a_long_streak() {
    let mut s = OharaGlostenMilgromSequentialSpec {
        low_value_vl: 90.,
        high_value_vh: 110.,
        initial_prior_p0: 0.5,
        informed_trader_fraction_mu: 0.3,
        informed_signal_accuracy_theta: 0.8,
        dealer_inventory_gamma: 0.01,
        signed_order_flow: vec![1.; 200],
    };
    let streak = learn(&s);
    close(streak.information_learning_entropy_reduction, 2_f64.ln());
    s.signed_order_flow.extend(vec![-1.; 200]);
    let r = learn(&s);
    close(r.terminal_posterior_belief_p, 0.5);
    close(r.terminal_dealer_inventory, 0.);
    close(r.information_learning_entropy_reduction, 0.);
    close(
        r.terminal_adverse_selection_spread,
        r.initial_adverse_selection_spread,
    );
    s.signed_order_flow = vec![0.4];
    close(
        learn(&s).terminal_posterior_belief_p,
        0.7 * 0.59 + 0.3 * 0.41,
    );
}

#[test]
fn pin_posterior_excludes_news_types_with_zero_prior_probability() {
    let r = pin(&FoucaultKyleEkopPinSpec {
        prior_price_p0: 100.,
        insider_valuation_v: 110.,
        fundamental_std_sigma_v: 1.,
        noise_order_std_sigma_u: 10.,
        event_prob_alpha: 0.5,
        bad_news_prob_delta: 1.,
        informed_arrival_mu: 50.,
        uninformed_buy_eps_b: 50.,
        uninformed_sell_eps_s: 50.,
        observed_buys_b: 1500.,
        observed_sells_s: 72.,
    });
    // The impossible good-news state is the numerical likelihood maximum.
    // Remaining hypotheses have identical buy distributions.
    close(
        r.posterior_event_probability,
        1. / (1. + (50. - 72. * 2_f64.ln()).exp()),
    );
}

#[test]
fn checked_duration_impact_avoids_premature_ratio_overflow_and_underflow() {
    for scale in [1e-200, 1e200] {
        let s = EngleRussellAcdTradeDurationSpec {
            inter_trade_durations: vec![scale],
            omega: scale,
            alpha: 0.,
            beta: 0.,
            weibull_shape_gamma: 1.,
            initial_expected_duration: scale,
            elapsed_time_since_last_trade: 1. / scale,
            base_price_impact_bps: 1.,
            duration_impact_elasticity: 0.5,
        };
        let r = acd(&s).unwrap();
        close(r.duration_adjusted_price_impact_bps / scale, 1.);
        close(r.wacd_instantaneous_hazard_rate * scale, 1.);
    }
}

#[test]
fn conditional_buy_and_sell_quotes_have_zero_expected_dealer_profit() {
    use ql_portfolio::{
        OharaEkopKyleMicrostructureSpec,
        evaluate_ohara_ekop_kyle_microstructure_and_etf_band as quote,
    };
    let mut s = OharaEkopKyleMicrostructureSpec {
        fundamental_value_std: 2.,
        noise_trader_volume_std: 3.,
        alpha_info_event_prob: 0.6,
        delta_bad_news_prob: 0.25,
        mu_informed_arrival_rate: 5.,
        epsilon_uninformed_buy_rate: 2.,
        epsilon_uninformed_sell_rate: 1.,
        fundamental_low: 80.,
        fundamental_high: 120.,
        position_value: 1e6,
        return_vol_daily: 1e-18,
        z_score_alpha: 2.,
        mean_relative_spread: 0.01,
        std_relative_spread: 0.002,
        etf_price: 100.,
        etf_inav: 100.,
        ap_creation_fee_bps: 2.,
        basket_spread_bps: 1.,
        etf_spread_bps: 1.,
    };
    for unit in [1., 1e-18, 1e307] {
        s.mu_informed_arrival_rate = 5. * unit;
        s.epsilon_uninformed_buy_rate = 2. * unit;
        s.epsilon_uninformed_sell_rate = unit;
        let r = quote(&s);
        let ask = r.glosten_milgrom_ask;
        let bid = r.glosten_milgrom_bid;
        // The three prior weights are 0.15, 0.4, 0.45, giving a prior mean of 106.
        close(2. * (ask - 106.) + 2.25 * (ask - 120.), 0.);
        close((bid - 106.) + 0.75 * (bid - 80.), 0.);
        close(r.glosten_milgrom_spread, ask - bid);
        close(r.ekop_pin, 0.5);
        close(r.bangia_market_var * 1e12, 2.);
    }
    s.mu_informed_arrival_rate = 0.;
    let r = quote(&s);
    close(r.glosten_milgrom_ask, 106.);
    close(r.glosten_milgrom_bid, 106.);
    assert_eq!(r.glosten_milgrom_spread, 0.);
}

#[test]
fn mrr_variance_matches_the_two_signed_order_innovations() {
    use ql_portfolio::{
        MadhavanRichardsonRoomansSpec,
        evaluate_madhavan_richardson_roomans_structural_order_flow_spread as mrr,
    };
    type D = Dual2<2>;
    let c = D::from_value;
    for (rho, mid) in [(0., 0.), (0.35, 0.2), (0.99, 0.005), (0., 1.)] {
        let r = mrr(&MadhavanRichardsonRoomansSpec {
            information_asymmetry_theta: D::variable(0.4, 0),
            order_processing_cost_phi: D::variable(0.2, 1),
            trade_sign_autocorrelation: c(rho),
            midquote_execution_prob: c(mid),
            public_news_variance: c(0.01),
        });
        let (a, b) = (0.6, 0.4 * rho + 0.2);
        let var = 0.01 + (1. - mid) * (a * a + b * b - 2. * a * b * rho);
        close(r.price_change_variance.val, var);
        close(
            r.price_change_variance.d2[0][1],
            2. * (1. - mid) * (1. - rho * rho),
        );
        close(
            r.private_information_volatility_share.val,
            0.16 * (1. - rho * rho) * (1. - mid) / var,
        );
        close(r.implied_quoted_spread.val, 1.2);
        close(r.effective_realized_spread.val, 0.8 * (1. - mid));
    }
}

#[test]
fn dealer_inventory_shades_both_quotes_against_the_position() {
    use ql_portfolio::{
        HendershottMenkveldPricePressureSpec, StollDealerInventorySpreadSpec,
        evaluate_hendershott_menkveld_intermediary_price_pressure as pressure,
        evaluate_stoll_dealer_inventory_holding_cost_spread as stoll,
    };
    for inv in [-1., 0., 1.] {
        let r = stoll(&StollDealerInventorySpreadSpec {
            dealer_risk_aversion: 2.,
            dealer_initial_wealth: 100.,
            holding_period_return_variance: 0.01,
            transaction_dollar_size: 3.,
            current_dollar_inventory: inv,
            adverse_order_cost_ratio: 0.0002,
        });
        close(r.inventory_midquote_shading_bps, -2. * inv);
        close(r.dealer_ask_markup_bps, 4. - 2. * inv);
        let p = pressure(&HendershottMenkveldPricePressureSpec {
            intermediary_inventory_imbalance: inv,
            risk_aversion_fundamental_var: 0.01,
            inventory_ar1_persistence: 0.6,
            daily_discount_rate: 0.1,
        });
        close(p.transitory_price_pressure_bps, -2. * inv);
        close(p.expected_overnight_reversal_bps, 0.8 * inv);
        assert!(p.intermediary_price_pressure_sharpe >= 0.);
    }
}

#[test]
fn sales_reverse_price_impacts_and_preserve_cost_shares() {
    use ql_portfolio::{
        BreenHodrickKorajczykTurnoverImpactSpec, DufourEngleDurationPriceImpactSpec,
        evaluate_breen_hodrick_korajczyk_equity_turnover_net_order_flow_impact as turnover,
        evaluate_dufour_engle_waiting_time_duration_price_impact as duration,
    };
    for side in [-1., 0., 1.] {
        let r = duration(&DufourEngleDurationPriceImpactSpec {
            inter_trade_waiting_duration_sec: 4.,
            baseline_volume_impact_bps: 0.1,
            duration_information_sensitivity: std::f64::consts::LN_2,
            signed_trade_volume: side,
            quote_revision_var_persistence: 0.,
        });
        close(
            r.instantaneous_quote_revision_bps,
            0.2 * side * std::f64::consts::LN_2,
        );
        close(
            r.cumulative_permanent_price_impact_bps,
            r.instantaneous_quote_revision_bps,
        );
        assert!(r.accelerated_trading_spread_surcharge_bps >= 0.);
        let mut s = BreenHodrickKorajczykTurnoverImpactSpec {
            net_share_turnover_pct: side * 0.1,
            log_market_capitalization: 8.,
            institutional_ownership_fraction: 0.5,
            recent_return_volatility: 0.01,
            quoted_spread_bps: 4.,
        };
        let b = turnover(&s);
        let slope = 145. * 0.01 / 8. * 0.81 + 1.8;
        close(b.expected_price_impact_bps, side * (2. + slope));
        close(
            b.adverse_selection_cost_share,
            side.abs() * slope / (2. + slope),
        );
        s.quoted_spread_bps = 60.;
        assert_eq!(turnover(&s).twenty_five_bps_capacity_turnover_pct, 0.);
    }
}

#[test]
fn small_price_units_keep_spreads_and_kyle_innovation_shares() {
    use ql_portfolio::{
        GlostenHarrisSpreadSpec, HasbrouckVarTradeInformationSpec, KyleMultiPeriodEquilibriumSpec,
        evaluate_glosten_harris_asymmetric_spread_decomposition as gh,
        evaluate_hasbrouck_var_trade_innovation_information_share as var,
        evaluate_kyle_multi_period_insider_market_depth_equilibrium as kyle,
    };
    for unit in [1., 1e-10] {
        let s = gh(&GlostenHarrisSpreadSpec {
            fixed_transitory_cost_c0: unit,
            size_transitory_slope_c1: unit,
            fixed_adverse_selection_z0: unit,
            size_adverse_selection_slope_z1: unit,
            trade_volume_lots: 1.,
        });
        close(s.total_effective_spread / unit, 8.);
        close(s.adverse_selection_spread_share, 0.5);
        let k = kyle(&KyleMultiPeriodEquilibriumSpec {
            prior_fundamental_variance_sigma0: unit * unit,
            noise_trader_volatility_sigma_u: 1.,
            insider_valuation_wedge_v_minus_p0: unit,
            auction_step_dt: 1e-6,
        });
        close(
            k.post_period1_residual_variance_sigma1 / unit / unit,
            4e-6 * (k.period2_kyle_lambda_impact / unit).powi(2),
        );
        close(
            k.post_period1_residual_variance_sigma1 / unit / unit,
            2. / (4. - k.period1_kyle_lambda_impact / k.period2_kyle_lambda_impact),
        );
        let v = var(&HasbrouckVarTradeInformationSpec {
            contemporaneous_trade_impact_bps: unit,
            lagged_var_impulse_multiplier: 0.5,
            trade_innovation_variance: 1.,
            public_quote_innovation_variance_bps2: unit * unit,
            inventory_reversal_damping: 0.,
        });
        close(v.hasbrouck_trade_information_share_r2, 2.25 / 3.25);
    }
}

#[test]
fn imbalance_changes_sign_on_side_swap_and_is_zero_on_balanced_flow() {
    use ql_portfolio::{
        ContKukanovStoikovOrderFlowImbalanceConfig,
        evaluate_cont_kukanov_stoikov_limit_order_book_impact as ofi,
    };
    for (bid, ask) in [(7., 7.), (3., 7.), (7., 3.)] {
        let r = ofi(&ContKukanovStoikovOrderFlowImbalanceConfig {
            bid_net_order_flow: bid,
            ask_net_order_flow: ask,
            average_queue_depth: 2.,
            impact_proportionality_coeff: 0.02,
            depth_scaling_exponent: 1.,
        });
        close(r.net_order_flow_imbalance, bid - ask);
        close(r.predicted_mid_price_change_ticks, 0.01 * (bid - ask));
        for (price, multiple) in r
            .depth_ladder_price_changes_ticks
            .into_iter()
            .zip([0.5, 1., 2., 4.])
        {
            close(price, 0.01 * (bid - ask) / multiple);
        }
    }
}

#[test]
fn market_making_revenue_and_busy_time_respect_zero_and_small_exposures() {
    use ql_portfolio::{
        HasbrouckSaarFleetingOrdersSpec, KyleObizhaevaMicrostructureInvarianceSpec,
        MenkveldMultiVenueHftMarketMakingSpec,
        evaluate_hasbrouck_saar_fleeting_orders_low_latency_liquidity as search,
        evaluate_kyle_obizhaeva_microstructure_invariance_execution as activity,
        evaluate_menkveld_multi_venue_hft_market_making as revenue,
    };
    for size in [0., 0.01] {
        let r = revenue(&MenkveldMultiVenueHftMarketMakingSpec {
            quoted_half_spread_bps: 2.,
            passive_venue_volume_v: size,
            adverse_selection_fill_fraction_alpha: 0.,
            entrant_venue_maker_rebate_bps: 1.,
            rms_inventory_position_i: size,
            inventory_mean_reversion_speed_kappa: 0.02,
            intraday_volatility_sigma: 0.2,
        });
        close(r.net_hft_market_making_profit, 0.0003 * size - size * size);
        let a = activity(&KyleObizhaevaMicrostructureInvarianceSpec {
            order_size_shares_q: size,
            daily_trading_volume_v: 10.,
            stock_price_p: 0.1,
            daily_return_volatility_sigma: 0.01,
            invariance_dollar_bet_var_i_star: 0.08,
            linear_impact_calibration_c_lambda: 1.,
            bid_ask_spread_calibration_c_s: 1.,
        });
        close(a.invariance_cube_root_activity_scale, 0.5);
        close(
            a.invariance_total_dollar_execution_cost,
            0.1 * size * 0.01 * (2. + 0.5 * size / 10.),
        );
    }
    let h = search(&HasbrouckSaarFleetingOrdersSpec {
        fleeting_cancellation_rate: 1e-18,
        hidden_liquidity_discovery_rate: 3e-18,
        displayed_half_spread_bps: 1.,
        search_urgency_cost: 1.,
    });
    close(h.fleeting_order_share * 1e18, 2.);
    close(h.hidden_liquidity_fill_probability, 0.75);
    close(h.cancel_to_fill_ratio, 1. / 3.);
}

#[test]
fn dssw_stationary_clearing_prices_sentiment_and_resale_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let mut s = HasbrouckDsswPriceDiscoverySpec {
        alpha_venue1: c(0.3),
        alpha_venue2: c(0.2),
        sigma_venue1: c(0.1),
        sigma_venue2: c(0.2),
        venue_innovation_corr: c(0.),
        fundamental_dividend: c(2.),
        risk_free_rate: c(0.05),
        noise_trader_share_mu: D::variable(0.2, 0),
        noise_trader_sentiment_mean: c(0.01),
        noise_trader_sentiment_var: c(0.04),
        arbitrageur_risk_aversion_gamma: c(2.),
    };
    let r = share(&s);
    // De Long et al. (9) at mean sentiment. The random resale price
    // loads on next period's sentiment with coefficient mu / (1 + r).
    let risk = 4. * 0.04 * (0.2_f64 / 1.05).powi(2);
    close(r.dssw_noise_trader_risk_discount.val * 0.05, risk);
    close(r.dssw_equilibrium_price.val * 0.05, 2. + 0.2 * 0.01 - risk);
    close(r.dssw_equilibrium_price.d1[0] * 0.05, 0.01 - 10. * risk);
    close(r.dssw_equilibrium_price.d2[0][0] * 0.05, -50. * risk);
    s.risk_free_rate = c(0.);
    let invalid = share(&s);
    assert!(invalid.dssw_equilibrium_price.val.is_nan());
    assert_eq!(
        invalid.hasbrouck_is_midpoint_venue1,
        r.hasbrouck_is_midpoint_venue1
    );
}

#[test]
fn huang_stoll_covariance_matches_all_sixteen_sign_paths() {
    use ql_portfolio::{
        HuangStollThreeWaySpreadSpec, evaluate_huang_stoll_three_way_spread_decomposition as hs,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    for (a, b, pi) in [
        (0.2, 0.1, 0.25),
        (0., 0., 0.25),
        (0.28, 0.18, 0.62),
        (0.9, 0.1, 0.01),
    ] {
        let p = D::variable(pi, 0);
        let mut neg_cov = D::zero();
        for path in 0..16 {
            let q: [f64; 4] = std::array::from_fn(|i| if path & (1 << i) == 0 { -1. } else { 1. });
            let prob = q.windows(2).fold(c(0.5), |v, pair| {
                v * if pair[0] == pair[1] { D::one() - p } else { p }
            });
            // Equation (25), with unit half-spread.
            let dp =
                |i: usize| c(q[i] + (a + b - 1.) * q[i - 1]) - (D::one() - p * 2.) * a * q[i - 2];
            neg_cov -= prob * dp(3) * dp(2);
        }
        for unit in [1., 1e-7] {
            let r = hs(&HuangStollThreeWaySpreadSpec {
                traded_half_spread: c(unit),
                adverse_selection_share: c(a),
                inventory_holding_share: c(b),
                trade_reversal_probability: p,
                reference_price: c(unit * 100.),
            });
            let x = r.negative_price_change_serial_covariance / unit / unit;
            close(x.val, neg_cov.val);
            close(x.d1[0], neg_cov.d1[0]);
            close(x.d2[0][0], neg_cov.d2[0][0]);
            close(r.order_processing_half_spread_bps.val, 100. * (1. - a - b));
            close(r.surprise_quote_revision_bps.val, 100. * (2. * pi * a + b));
        }
    }
}

#[test]
fn easley_ohara_separation_and_pooling_satisfy_optimal_trade_size() {
    use ql_portfolio::{
        EasleyOHaraTradeSizeAdverseSelectionSpec,
        evaluate_easley_ohara_trade_size_adverse_selection_separating_equilibrium as eo,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    let quote = |r| {
        eo(&EasleyOHaraTradeSizeAdverseSelectionSpec {
            information_event_probability: c(0.5),
            informed_trader_fraction: c(0.5),
            uninformed_large_trade_fraction: c(1. / 3.),
            fundamental_value_range_bps: c(120.),
            block_to_small_size_ratio: D::variable(r, 0),
        })
    };
    // Both informed and large uninformed arrival probabilities are 1/4.
    for size in [2., 5.] {
        let r = quote(size);
        close(r.large_block_informed_posterior.val, 0.5);
        close(r.large_block_informed_posterior.d1[0], 0.);
        close(r.large_block_bid_ask_spread_bps.val, 60.);
        close(r.small_trade_bid_ask_spread_bps.val, 0.);
    }
    for size in [1.01, 1.5, 2_f64.next_down()] {
        let r = quote(size);
        let big = r.large_block_bid_ask_spread_bps / 120.;
        let small = r.small_trade_bid_ask_spread_bps / 120.;
        // Both sizes must earn the same expected informed profit.
        let gap = (D::one() - big) * D::variable(size, 0) - (D::one() - small);
        close(gap.val, 0.);
        close(gap.d1[0], 0.);
        close(gap.d2[0][0], 0.);
        close(0.25 / (1. - big.val) + 0.5 / (1. - small.val), 1.);
        close(
            r.trade_size_spread_slope_bps.val,
            120. * (big.val - small.val) / size,
        );
    }
    assert!(quote(0.8).large_block_informed_posterior.val.is_nan());
}

#[test]
fn back_baruch_fixed_noise_variance_and_conditional_value() {
    use ql_portfolio::{
        BackBaruchGlostenMilgromKyleSpec,
        evaluate_back_baruch_glosten_milgrom_kyle_equivalence as bb,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    let model = |p, dq, beta, tau| {
        bb(&BackBaruchGlostenMilgromKyleSpec {
            posterior_high_value_belief_p: D::variable(p, 0),
            noise_trader_arrival_intensity_beta: c(beta),
            discrete_order_lot_size_dq: c(dq),
            remaining_horizon_tau: c(tau),
            fundamental_value_spread_dv: c(1.),
        })
    };
    // Per-side rates give 2 beta dq^2 = 1. Theorem 1 and the type-weighted
    // integrals (1.13) and (1.14) at mean announcement time one.
    let center = 1. / std::f64::consts::PI.sqrt();
    for (p, lambda, slope) in [
        (0.5, center, 0.),
        (0.125, 0.291_120_854_231_117_5, 1.626_839_695_195_237),
        (0.001, 0.004_761_784_452_715_765, 4.370_248_438_266_008_5),
    ] {
        for lot in [0.1, 0.01, 1e-4] {
            for clock in [1., 100.] {
                let r = model(p, lot, 0.5 / (lot * lot * clock), clock);
                let l = r.limiting_kyle_lambda_price_impact;
                close(l.val, lambda);
                close(l.d1[0], slope);
                close(l.d2[0][0], -2. / lambda);
                close(
                    r.glosten_milgrom_instantaneous_bid_ask_spread.val / lot,
                    2. * lambda,
                );
                close(r.informed_mixing_trading_intensity.val * clock, 2. * lambda);
                close(r.informed_trader_expected_value_function.val, lambda * 0.5);
            }
        }
    }
    let tail = model(1e-200, 0.01, 5000., 1.).limiting_kyle_lambda_price_impact;
    close(tail.val * tail.d2[0][0], -2.);
    let coarse = model(0.5, 10., 0.5, 1.);
    assert!(
        coarse
            .glosten_milgrom_instantaneous_bid_ask_spread
            .val
            .is_nan()
    );
    assert!(coarse.informed_trader_expected_value_function.val > 0.);
}

#[test]
fn admati_pfleiderer_given_entry_reveals_the_same_fraction_in_any_price_units() {
    use ql_portfolio::{
        AdmatiPfleidererIntradaySpec,
        evaluate_admati_pfleiderer_intraday_concentrated_trading as period,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    for (unit, lots) in [(1., 1.), (0.01, 100.), (1e-7, 1.), (1., 7e153)] {
        let r = period(&AdmatiPfleidererIntradaySpec {
            fundamental_innovation_variance: c(unit * unit),
            baseline_noise_variance: c(lots * lots),
            discretionary_clustered_variance: c(3. * lots * lots),
            informed_trader_count: D::variable(3., 0),
            information_acquisition_cost: c(0.1 * unit * lots),
        });
        let lambda = 3_f64.sqrt() / 8.;
        close(r.concentrated_kyle_lambda.val / unit * lots, lambda);
        let variance = r.revealed_price_variance / unit / unit;
        close(variance.val, 0.75);
        close(variance.d1[0], 1. / 16.);
        close(variance.d2[0][0], -1. / 32.);
        // Expected gross volume includes crossed liquidity orders and the market maker.
        close(
            r.concentrated_period_volume.val / lots,
            (1. + 3. * 3_f64.sqrt() + 4.) / std::f64::consts::TAU.sqrt(),
        );
        let mean_abs_order = (6. / std::f64::consts::PI).sqrt();
        close(
            r.discretionary_liquidity_cost.val / unit * mean_abs_order,
            lambda * 3.,
        );
    }
}

#[test]
fn checked_acd_rescales_price_impact_and_resolves_both_weibull_limits() {
    type D = Dual2<1>;
    let c = D::from_value;
    let model = |g, scale, fee| {
        acd(&EngleRussellAcdTradeDurationSpec {
            inter_trade_durations: vec![c(scale)],
            omega: c(scale),
            alpha: c(0.),
            beta: c(0.),
            weibull_shape_gamma: D::variable(g, 0),
            initial_expected_duration: c(scale),
            elapsed_time_since_last_trade: c(1. / scale),
            base_price_impact_bps: c(fee),
            duration_impact_elasticity: c(1.),
        })
        .unwrap()
    };
    // Independent high-precision derivatives of g Gamma(1+1/g)^g.
    for (g, h, d1, d2) in [
        (
            0.0625_f64,
            0.425_029_174_891_727_65,
            0.771_702_883_757_902_7,
            -1.928_310_479_857_460_8,
        ),
        (
            16.,
            9.443_013_137_692_466,
            0.561_587_727_407_491_4,
            -1.551_434_979_653_496e-5,
        ),
    ] {
        for x in [g.next_down(), g, g.next_up()] {
            let y = model(x, 1., 1.).wacd_instantaneous_hazard_rate;
            close(y.val, h);
            close(y.d1[0], d1);
            close(y.d2[0][0], d2);
        }
    }
    let tiny = model(1e-200, 1., 1.).wacd_instantaneous_hazard_rate;
    close(tiny.val, (-1_f64).exp());
    close(tiny.d2[0][0] * 1e-200, -0.5 * tiny.val);
    close(
        model(1e20, 1., 1.).wacd_instantaneous_hazard_rate.val / 1e20,
        0.561_459_483_566_885_1,
    );
    for scale in [1e-200, 1e200] {
        let r = model(1., scale, 1. / scale);
        close(r.duration_adjusted_price_impact_bps.val / scale, 1.);
    }
}

#[test]
fn specialist_quotes_reprice_signal_and_inventory_in_split_units() {
    use ql_portfolio::{
        MadhavanSmidtInventoryQuoteSpec,
        evaluate_madhavan_smidt_specialist_inventory_quote_revision as quote,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    for split in [1., 10., 1e5] {
        let model = |q: f64, i: f64| {
            quote(&MadhavanSmidtInventoryQuoteSpec {
                signed_order_flow: c(q),
                order_flow_surprise: c(q),
                inventory_deviation: c(i * split),
                fundamental_prior_variance: D::variable(4., 0) / (split * split),
                signal_noise_variance: c(5. / (split * split)),
                inventory_risk_aversion: c(0.1),
                order_processing_cost: c(0.02 / split),
            })
        };
        let idle = model(0., 0.);
        close(idle.effective_half_spread.val * split, 0.02);
        let buy = model(1., 2.);
        let sell = model(-1., 2.);
        // Standardized unit surprise corresponds to a raw signal of 3.
        let lambda = buy.bayesian_adverse_selection_lambda * split;
        close(lambda.val, 4. / 3.);
        close(lambda.d1[0], 1. / 3. - 2. / 27.);
        close(lambda.d2[0][0], -1. / 27. + 3. / 243.);
        close(buy.inventory_quote_shading.val * split, -0.8);
        close(buy.effective_half_spread.val * split, 0.02 + 4. / 3.);
        close(
            (buy.total_quote_revision.val + sell.total_quote_revision.val) * split,
            -1.6,
        );
        close(
            sell.effective_half_spread.val,
            buy.effective_half_spread.val,
        );
    }
}

#[test]
fn frequency_and_size_controls_are_separable_under_a_share_split() {
    use ql_portfolio::{
        JonesKaulLipsonTradeFrequencyVolSpec,
        evaluate_jones_kaul_lipson_trade_frequency_versus_size_volatility as vol,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    let idle = vol(&JonesKaulLipsonTradeFrequencyVolSpec {
        daily_transaction_count_k: 0.,
        average_trade_size_hundreds: 0.,
        baseline_return_volatility_bps: 2.,
        transaction_frequency_sensitivity: 0.5,
        conditional_trade_size_sensitivity: 0.,
    });
    close(idle.total_daily_volatility_bps, 2.);
    close(idle.transaction_frequency_volatility_bps, 0.);
    assert!(idle.frequency_explanatory_share.is_nan());
    assert!(idle.per_trade_information_impact_bps.is_nan());
    for split in [1_f64, 10., 100.] {
        for size_loading in [0., 0.03] {
            let r = vol(&JonesKaulLipsonTradeFrequencyVolSpec {
                daily_transaction_count_k: c(0.1),
                average_trade_size_hundreds: D::variable(0.25, 0) * split,
                baseline_return_volatility_bps: c(2.),
                transaction_frequency_sensitivity: c(0.5),
                conditional_trade_size_sensitivity: c(size_loading / split.sqrt()),
            });
            let expected_freq = 0.5 * 0.1_f64.sqrt();
            let trading = expected_freq + 0.5 * size_loading;
            close(r.transaction_frequency_volatility_bps.val, expected_freq);
            close(r.transaction_frequency_volatility_bps.d1[0], 0.);
            close(r.total_daily_volatility_bps.val, 2. + trading);
            close(r.total_daily_volatility_bps.d1[0], size_loading);
            close(r.total_daily_volatility_bps.d2[0][0], -2. * size_loading);
            close(r.frequency_explanatory_share.val, expected_freq / trading);
            close(r.per_trade_information_impact_bps.val * 10., 2. + trading);
        }
    }
}

#[test]
fn inventory_pressure_changes_by_current_flow_plus_the_forecast_revision() {
    use ql_portfolio::{
        ChordiaSubrahmanyamOrderImbalanceConfig,
        evaluate_chordia_subrahmanyam_order_imbalance_autocorrelation_return as pressure,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    for rho in [0., 0.01, 0.36, 0.95] {
        for cost in [0., 0.2, 28.] {
            let model = |current, lag| {
                pressure(&ChordiaSubrahmanyamOrderImbalanceConfig {
                    current_order_imbalance: c(current),
                    lagged_order_imbalance: c(lag),
                    order_imbalance_autocorrelation: D::variable(rho, 0),
                    market_maker_inventory_cost_bps: c(cost),
                })
            };
            let r = model(1.40, 1.15);
            let prev = cost * (1.15 + rho * 1.15);
            let now = cost * (1.15 + 1.40 + rho * 1.40);
            close(r.net_conditional_return_bps.val, now - prev);
            close(r.net_conditional_return_bps.d1[0], cost * (1.40 - 1.15));
            close(
                r.unconditional_order_splitting_drift_bps.val,
                model(rho * 1.15, 1.15).net_conditional_return_bps.val,
            );
            close(
                r.unconditional_order_splitting_drift_bps.d2[0][0],
                2. * cost * 1.15,
            );
            assert!(r.unconditional_order_splitting_drift_bps.val >= 0.);
            assert!(r.conditional_lagged_imbalance_reversal_bps.val <= 0.);
        }
    }
}

#[test]
fn acd_extreme_impact_keeps_reverse_risk_and_failure_restores_the_mark() {
    use ql_ad::{TapeScope, TapeVar};
    let c = TapeVar::from_f64;
    let tape = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1.));
    let model = |elasticity| {
        acd(&EngleRussellAcdTradeDurationSpec {
            inter_trade_durations: vec![c(1e200)],
            omega: c(1e200),
            alpha: c(0.),
            beta: c(0.),
            weibull_shape_gamma: c(1.),
            initial_expected_duration: c(1e200),
            elapsed_time_since_last_trade: c(1e-200),
            base_price_impact_bps: c(1e-200),
            duration_impact_elasticity: elasticity,
        })
    };
    let y = model(x).unwrap().duration_adjusted_price_impact_bps;
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let high = x * 2.;
    let before = state();
    assert!(model(high).is_err());
    assert_eq!(state(), before);
    let (price, grad, hess) = tape.stop().unwrap().value_grad_and_hessian(&y, &[x]);
    let log = 2. * 1e200_f64.ln();
    close(price / 1e200, 1.);
    close(grad[0] / price, log);
    close(hess[0][0] / price, log * log);
}

fn roll<T: Real>(trade_prices: Vec<T>) -> T {
    spread(&HarrisRollCorwinSchultzMicrostructureSpec {
        trade_prices,
        daily_highs: vec![],
        daily_lows: vec![],
        daily_dollar_volumes: vec![],
        decision_price: T::one(),
        arrival_price: T::one(),
        child_fill_quantities: vec![],
        child_fill_prices: vec![],
        total_order_quantity: T::zero(),
        post_trade_benchmark_price: T::one(),
        explicit_commissions: T::zero(),
    })
    .roll_serial_cov_effective_spread
}

#[test]
fn roll_tick_risk_survives_extreme_quote_units() {
    type D = Dual2<1>;
    let c = D::from_value;
    for unit in [1., 1e-200, 1e200, 1e-280, 1e280] {
        let r = roll(vec![
            c(99. * unit),
            D::variable(101. * unit, 0),
            c(100. * unit),
            c(101. * unit),
        ]);
        // Bumping the second price by x units gives sqrt(2(1+x)(3+x)).
        close(r.val / unit, 6_f64.sqrt());
        close(r.d1[0], 4. / 6_f64.sqrt());
        close(r.d2[0][0] * unit, -2. / (3. * 6_f64.sqrt()));
    }
}

#[test]
fn roll_rescaling_discards_an_overflowing_trial() {
    use ql_ad::{TapeScope, TapeVar};
    let trace = |first| {
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(1.));
        let high = x * 1e200;
        TapeScope::set_mark();
        let y = roll(vec![TapeVar::from_f64(first), high, TapeVar::one(), high]);
        let tape = guard.stop().unwrap();
        let (p, g, h) = tape.value_grad_and_hessian(&y, &[x]);
        close(p / 1e200, 2.);
        close(g[0] / 1e200, 2.);
        close(h[0][0] / 1e200, 0.);
        (tape.len(), tape.mark())
    };
    assert_eq!(trace(1.), trace(1e-200));
}

#[test]
fn kyle_auction_profit_and_risk_use_root_time_noise() {
    use ql_portfolio::{
        KyleMultiPeriodEquilibriumSpec,
        evaluate_kyle_multi_period_insider_market_depth_equilibrium as kyle,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    for (vol, dt) in [
        (1_f64, 1_f64),
        (1e200, 1e-300),
        (1e308, 1e-308),
        (1e-200, 1e300),
    ] {
        let r = kyle(&KyleMultiPeriodEquilibriumSpec {
            prior_fundamental_variance_sigma0: c(1.),
            noise_trader_volatility_sigma_u: D::variable(1., 0) * vol,
            insider_valuation_wedge_v_minus_p0: c(1.),
            auction_step_dt: c(dt),
        });
        let noise = vol * dt.sqrt();
        let l = r.period1_kyle_lambda_impact * noise;
        let p = r.expected_insider_information_profit / noise;
        // Kyle's market efficiency and first-order condition in units of
        // one auction's noise. Average the second auction over the first.
        let l2 = r.period2_kyle_lambda_impact.val * noise;
        let beta = l.val / r.post_period1_residual_variance_sigma1.val;
        let remaining = 1. - l.val * beta;
        close(l.val, beta / (1. + beta * beta));
        close(1. - 2. * l.val * beta, l.val * remaining / (2. * l2));
        close(l.d1[0], -l.val);
        close(l.d2[0][0], 2. * l.val);
        close(
            p.val,
            beta * remaining + (remaining * remaining + l.val * l.val) / (4. * l2),
        );
        close(p.d1[0], p.val);
        close(p.d2[0][0], 0.);
    }
}

#[test]
fn hasbrouck_trade_variance_keeps_offsetting_innovation_units() {
    use ql_portfolio::{
        HasbrouckVarTradeInformationSpec,
        evaluate_hasbrouck_var_trade_innovation_information_share as var,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    for (impact, flow, public) in [
        (1., 1., 1.),
        (1e200, 1e-300, 1e100),
        (1e-200, 1e300, 1e-100),
    ] {
        let r = var(&HasbrouckVarTradeInformationSpec {
            contemporaneous_trade_impact_bps: D::variable(1., 0) * impact,
            lagged_var_impulse_multiplier: c(0.5),
            trade_innovation_variance: c(flow),
            public_quote_innovation_variance_bps2: c(public),
            inventory_reversal_damping: c(0.),
        });
        close(
            r.trade_correlated_random_walk_variance_bps2.val / public,
            2.25,
        );
        let s = r.hasbrouck_trade_information_share_r2;
        close(s.val, 2.25 / 3.25);
        close(s.d1[0], 4.5 / 3.25_f64.powi(2));
        close(s.d2[0][0], 4.5 * (1. - 6.75) / 3.25_f64.powi(3));
    }
}
