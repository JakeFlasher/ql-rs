use ccb::*;

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 2e-12 * (1. + expected.abs()),
        "{x} vs {expected}"
    );
}

fn snapshot(venue: ChineseCbExchangeVenue) -> CbMicrostructureSpec {
    CbMicrostructureSpec {
        venue,
        is_ipo_first_day: true,
        previous_close_clean_price: 100.,
        current_clean_price: 120.,
        accrued_interest: 0.2,
        current_spot_price: 13.,
        conversion_price: 10.,
        cb_commission_rate: 0.0002,
        equity_commission_rate: 0.0003,
        equity_stamp_duty_rate: 0.001,
        overnight_equity_volatility_daily: 0.03,
    }
}

#[test]
fn continuous_order_limits_use_valid_ticks_and_only_apply_on_listing_day() {
    use CbTradingRegimeStatus::*;
    for venue in [
        ChineseCbExchangeVenue::ShanghaiSse,
        ChineseCbExchangeVenue::ShenzhenSzse,
    ] {
        let mut s = snapshot(venue);
        s.previous_close_clean_price = 100.001;
        s.current_clean_price = 120.001;
        let r = evaluate_chinese_cb_trading_microstructure(&s).unwrap();
        // 120.001 is less than 120% of the issue. The first valid print
        // above that continuous threshold is the next 0.001-yuan tick.
        assert_eq!(r.trading_regime_status, NormalContinuousTrading);
        assert_eq!(r.first_upward_suspension_price, 120.002);
        assert_eq!(r.first_downward_suspension_price, 80.);
        assert_eq!(r.second_upward_suspension_price, 130.002);
        assert_eq!(r.second_downward_suspension_price, 70.);
        assert_eq!(
            (r.order_cage_lower_price, r.order_cage_upper_price),
            (108.001, 132.001)
        );
        s.current_clean_price = 120.002;
        assert_eq!(
            evaluate_chinese_cb_trading_microstructure(&s)
                .unwrap()
                .trading_regime_status,
            FirstSuspension30MinAt20Pct
        );
        s.current_clean_price = 150.;
        let r = evaluate_chinese_cb_trading_microstructure(&s).unwrap();
        assert_eq!(r.daily_upper_limit_price, 157.302);
        assert_eq!(
            r.order_cage_upper_price,
            match venue {
                ChineseCbExchangeVenue::ShanghaiSse => 157.302,
                ChineseCbExchangeVenue::ShenzhenSzse => 157.301,
            }
        );
        s.is_ipo_first_day = false;
        s.previous_close_clean_price = 100.;
        for current in [100., 180.] {
            s.current_clean_price = current;
            let r = evaluate_chinese_cb_trading_microstructure(&s).unwrap();
            assert_eq!(
                (r.order_cage_lower_price, r.order_cage_upper_price),
                (80., 120.)
            );
        }
        s.previous_close_clean_price = 0.001;
        s.current_clean_price = 0.001;
        let r = evaluate_chinese_cb_trading_microstructure(&s).unwrap();
        assert_eq!(
            (r.daily_lower_limit_price, r.daily_upper_limit_price),
            (0.001, 0.002)
        );
    }
}

#[test]
fn conversion_pays_accrual_and_charges_equity_costs_on_the_stock_sale() {
    let mut s = snapshot(ChineseCbExchangeVenue::ShanghaiSse);
    for unit in [1., 1e-310] {
        s.current_spot_price = 13. * unit;
        s.conversion_price = 10. * unit;
        let r = evaluate_chinese_cb_trading_microstructure(&s).unwrap();
        let purchase = 120.2;
        let stock_sale = 130.;
        close(
            r.raw_conversion_discount_bps,
            (stock_sale - purchase) / purchase * 10000.,
        );
        close(
            r.net_locked_conversion_arb_edge_bps,
            (stock_sale * (1. - 0.0013) - purchase * (1. + 0.0002)) / purchase * 10000.,
        );
        close(
            r.unhedged_t1_delivery_var95_bps,
            1.6448536269514722 * 0.03 * stock_sale / purchase * 10000.,
        );
        close(r.t0_round_trip_breakeven_rmb, 0.049);
    }
}

#[test]
fn configured_price_cage_respects_the_listing_floor_and_uses_its_clipped_reference() {
    let s = CbPriceCageAndSuitabilitySpec {
        reference_price: 54.,
        previous_close_price: 100.,
        tick_size: 0.001,
        cage_pct: 0.10,
        cage_min_ticks: 10,
        is_listing_day: true,
        target_order_price: 56.7,
        board_asset_threshold_wan: 10.,
        baseline_unrestricted_turnover_rate: 1.,
        threshold_decay_sensitivity: 0.5,
    };
    let r = evaluate_cb_price_cage_and_suitability_microstructure(&s).unwrap();
    close(r.daily_lower_limit_price, 56.7);
    close(r.cage_lower_price, 56.7);
    assert!(r.is_order_within_price_cage);
    let s = CbPriceCageAndSuitabilitySpec {
        target_order_price: 56.7_f64.next_down(),
        ..s
    };
    assert!(
        !evaluate_cb_price_cage_and_suitability_microstructure(&s)
            .unwrap()
            .is_order_within_price_cage
    );
}

#[test]
fn fractional_conversion_never_promotes_a_sub_share_balance() {
    let s = CbFractionalShareConversionRoundingArbSpec {
        stock_price_yuan: 12.,
        conversion_price_yuan: 10.0_f64.next_up(),
        single_lot_par_yuan: 100.,
        max_lot_search_multiple: 100,
    };
    let r = evaluate_cb_fractional_share_conversion_rounding_arbitrage(&s).unwrap();
    assert_eq!(r.single_lot_integer_shares_credited, 9.);
    close(
        r.single_lot_cash_refund_yuan,
        100. - 9. * s.conversion_price_yuan,
    );
    close(
        r.single_lot_effective_conversion_value_yuan,
        9. * 12. + r.single_lot_cash_refund_yuan,
    );
    assert_eq!(r.optimal_lot_multiple_minimizing_per_lot_leakage, 100);
    close(r.min_per_lot_fractional_leakage_yuan, 0.02);
}

#[test]
fn exact_board_lots_and_cash_in_lieu_share_one_decimal_entitlement() {
    let s = CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec {
        cb_lots_to_convert: 7,
        stock_spot_price_yuan: 3.,
        effective_conversion_price_yuan: 1.12,
        cb_dirty_price_per_100: 115.,
        odd_lot_liquidation_slippage_bps: 20.,
        standard_equity_sell_fee_bps: 3.,
        min_commission_floor_yuan: 0.,
        max_batch_search_lots: 50,
    };
    let r =
        evaluate_cb_fractional_share_cash_in_lieu_and_odd_lot_conversion_optimization(&s).unwrap();
    // 700,000 fen / 112 fen = 6,250 shares exactly.
    assert_eq!(
        (r.whole_converted_shares, r.odd_lot_remainder_shares),
        (6250, 50)
    );
    assert_eq!(r.csdc_cash_in_lieu_refund_yuan, 0.);
    let s = CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec {
        cb_lots_to_convert: 100000,
        effective_conversion_price_yuan: 7.,
        ..s
    };
    let r =
        evaluate_cb_fractional_share_cash_in_lieu_and_odd_lot_conversion_optimization(&s).unwrap();
    assert_eq!(r.csdc_cash_in_lieu_refund_yuan, (100_000_000 % 7) as f64);
}

#[test]
fn positive_return_dispersion_and_book_imbalance_are_scale_independent() {
    for (u, v) in [(0.01, 100.), (1e-190, 100.), (0.01, 8e307)] {
        let mut s = CbIntradayMicrostructureSpec {
            observations: [-2., -1., 1., 2.]
                .map(|x| CbIntradayLeadLagObservation {
                    lagged_stock_return: x * u,
                    current_stock_return: -x * u,
                    current_cb_return: x * u * 0.5,
                    cb_bid_volume: 2. * v,
                    cb_ask_volume: v,
                })
                .to_vec(),
            theoretical_equity_delta: 0.6,
            latest_stock_intraday_return: 0.,
            stock_daily_limit_up_pct: 0.10,
            limit_up_bid_queue_to_float_ratio: 0.,
            round_trip_t0_cost_bps: 1.,
        };
        let r = evaluate_cb_intraday_lead_lag_and_t0_stat_arb(&s).unwrap();
        close(r.lagged_stock_lead_beta, 0.5);
        close(r.contemporaneous_pass_through_beta, -0.5);
        close(r.aggregate_order_book_imbalance, 1. / 3.);
        for o in &mut s.observations {
            o.current_stock_return = 0.;
        }
        assert!(matches!(
            evaluate_cb_intraday_lead_lag_and_t0_stat_arb(&s),
            Err(CcbError::InvalidRequest(_))
        ));
    }
    let s = CbIntradayT0MicrostructureAlphaSpec {
        current_cb_price_yuan: 100.,
        intraday_cb_vwap_yuan: 100.,
        top5_bid_depth_lots: 1.6e308,
        top5_ask_depth_lots: 8e307,
        underlying_stock_intraday_return: 0.,
        cb_intraday_return: 0.,
        theoretical_cb_delta: 0.7,
        round_trip_execution_cost_bps: 3.,
    };
    let r = evaluate_cb_intraday_t0_order_book_and_lead_lag_alpha(&s).unwrap();
    close(r.order_book_imbalance_ratio, 1. / 3.);
    close(r.net_executable_edge_bps, 2.);
    assert_eq!(r.recommended_t0_signal_direction, 1);
}

#[test]
fn dma_retains_execution_probability_when_the_rejection_rounds_to_one() {
    let s = CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateSpec {
        cb_reference_price_100: 100.,
        target_breakout_move_100: 5.,
        breakout_price_velocity_100_per_sec: 1.,
        dma_tick_to_trade_latency_ms: 1000.,
        order_submission_price_offset_100: 43.,
        queue_decay_half_life_ms: 1000.,
        price_dispersion_noise_std_100: 1.,
        round_trip_commission_and_slippage_100: 0.,
    };
    let r =
        evaluate_cb_brokerage_quantitative_dma_co_location_latency_and_price_cage_reject_rate(&s)
            .unwrap();
    let fill = 0.5 / (1. + 40_f64.exp());
    close(r.effective_execution_probability / fill, 1.);
    close(r.expected_net_t0_alpha_per_100 / fill, 4.);
}

#[test]
fn odd_lot_equal_per_note_cost_keeps_the_first_exact_multiple() {
    // At 69.96, seven lots give 100 shares and four yuan in cash.
    // Twenty-one lots triple both legs and the proportional commission.
    let s = CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec {
        cb_lots_to_convert: 21,
        stock_spot_price_yuan: 70.21,
        effective_conversion_price_yuan: 69.96,
        cb_dirty_price_per_100: 115.,
        odd_lot_liquidation_slippage_bps: 176.,
        standard_equity_sell_fee_bps: 9.,
        min_commission_floor_yuan: 5.92,
        max_batch_search_lots: 50,
    };
    let r =
        evaluate_cb_fractional_share_cash_in_lieu_and_odd_lot_conversion_optimization(&s).unwrap();
    assert_eq!(r.optimal_batch_conversion_lots, 7);
    assert_eq!(r.friction_saved_by_optimal_batch_bps, 0.);
}

#[test]
fn halt_windows_exclude_lunch_and_stop_at_the_auction() {
    for (minute, lost, remaining) in [
        (89, 30, 118),
        (90, 30, 117),
        (91, 29, 117),
        (111, 9, 117),
        (119, 1, 117),
        (120, 30, 87),
        (206, 30, 1),
        (207, 30, 0),
        (230, 7, 0),
    ] {
        let r = evaluate_cb_intraday_volatility_interruption_and_order_book_refill(
            &CbIntradayVolatilityInterruptionAndOrderBookRefillSpec {
                previous_close_dirty_price_per_100: 100.,
                minutes_from_open_at_first_halt: minute,
                initial_halt_sealed_buy_par_million_yuan: 100.,
                halt_window_buy_order_cancellation_rate: 0.1,
                queued_resumption_sell_par_million_yuan: 20.,
                stock_return_during_30min_halt: 0.05,
                cb_to_stock_halt_pass_through_beta: 1.,
                resumption_imbalance_price_impact_slope: 0.1,
                round_trip_t0_friction_bps: 10.,
            },
        )
        .unwrap();
        assert_eq!(r.first_halt_lost_trading_minutes, lost);
        assert_eq!(r.post_resumption_continuous_minutes_before_1457, remaining);
        assert_eq!(
            r.triggers_immediate_30pct_second_halt_to_1457,
            remaining > 0
        );
    }
}

#[test]
fn margin_squeeze_threshold_is_scale_free_and_attained() {
    for u in [1., 1e-12, 1e-110] {
        let mut s = CbMarginShortMaintenanceStressSpec {
            cash_collateral_million_yuan: 80. * u,
            long_cb_market_value_million_yuan: 100. * u,
            short_stock_proceeds_locked_million_yuan: 20. * u,
            short_stock_market_liability_million_yuan: 100. * u,
            margin_loan_debt_million_yuan: 50. * u,
            cb_effective_delta: 0.8,
            stress_stock_squeeze_rally_return: 0.1,
            stress_cb_valuation_compression_drag_ratio: 0.,
            maintenance_margin_call_line_ratio: 1.3,
            target_restoration_maintenance_ratio: 1.5,
        };
        // At x=0.1, assets 200+80x exactly meet required collateral 1.3(150+100x).
        let price = |s: &CbMarginShortMaintenanceStressSpec| {
            evaluate_cb_margin_short_collateral_maintenance_and_squeeze_stress(s).unwrap()
        };
        let r = price(&s);
        close(r.max_tolerable_stock_squeeze_return_before_margin_call, 0.1);
        close(r.post_stress_maintenance_collateral_ratio, 1.3);
        s.stress_stock_squeeze_rally_return = 0.1001;
        assert!(price(&s).is_margin_call_triggered);
        s.stress_stock_squeeze_rally_return = 0.0999;
        assert!(!price(&s).is_margin_call_triggered);
        s.short_stock_market_liability_million_yuan = 20. * u;
        assert_eq!(
            price(&s).max_tolerable_stock_squeeze_return_before_margin_call,
            1.
        );
        s.margin_loan_debt_million_yuan = 300. * u;
        assert_eq!(
            price(&s).max_tolerable_stock_squeeze_return_before_margin_call,
            0.
        );
    }
}

#[test]
fn gamma_hedge_preserves_scale_and_the_finite_volatility_breakeven() {
    let mut s = CbGammaScalpingHedgeBasisSpec {
        cb_dirty_price_per_100: 120.,
        parity_per_100: 100.,
        parity_delta: 0.5,
        parity_dollar_gamma_per_100: 20.,
        cb_implied_volatility: 0.25,
        expected_realized_stock_volatility: 0.5,
        single_stock_borrow_fee_rate: 0.08,
        short_margin_opportunity_cost_rate: 0.02,
        index_futures_annualized_discount_rate: 0.025,
        stock_to_index_beta: 1.,
        stock_index_r_squared: 0.64,
    };
    for unit in [1., 1e-100, 1e-200] {
        s.parity_per_100 = 100. * unit;
        s.parity_dollar_gamma_per_100 = 20. * unit;
        let r = evaluate_cb_gamma_scalping_hedge_basis(&s).unwrap();
        close(r.annual_direct_short_hedge_cost_per_100 / unit, 5.);
        close(
            r.expected_annual_net_gamma_pnl_futures_per_100 / unit,
            0.625,
        );
        close(
            r.information_ratio_futures_vs_idiosyncratic_risk,
            0.625 / 15.,
        );
        close(r.breakeven_realized_vol_direct_short, 0.75);
    }
    s.parity_per_100 = 100.;
    s.parity_dollar_gamma_per_100 = 1e-310;
    s.stock_index_r_squared = 1.;
    let r = evaluate_cb_gamma_scalping_hedge_basis(&s).unwrap();
    close(
        r.breakeven_realized_vol_direct_short * 1e-155,
        10_f64.sqrt(),
    );
    close(r.information_ratio_futures_vs_idiosyncratic_risk, 0.);
}

#[test]
fn bilateral_quote_keeps_spread_cash_and_skew_in_their_own_units() {
    let mut s = CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationSpec {
        cb_mid_price_100: 100.,
        cb_effective_delta: 0.5,
        underlying_stock_daily_volatility: 0.02,
        current_inventory_lots: -50.,
        max_inventory_limit_lots: 100.,
        inventory_risk_aversion_gamma: 2.,
        unconstrained_optimal_spread_100: 1.,
        exchange_max_allowed_spread_cap_100: 0.01,
        required_min_presence_time_ratio: 0.8,
        actual_presence_time_ratio: 0.9,
        daily_matched_turnover_million_cny: 1e307,
        toxic_informed_flow_share: 0.25,
        adverse_selection_loss_per_toxic_100: 0.015,
        exchange_fee_rebate_bps: 0.1,
    };
    let price = |s: &CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationSpec| {
        evaluate_cb_securities_firm_market_maker_bilateral_quote_inventory_and_spread_obligation(s)
            .unwrap()
    };
    let r = price(&s);
    close(r.gross_spread_capture_thousand_cny / 1e307, 0.0375);
    close(
        r.toxic_flow_adverse_selection_cost_thousand_cny / 1e307,
        0.025,
    );
    close(r.earned_exchange_fee_rebate_thousand_cny / 1e307, 0.01);
    close(r.net_daily_market_making_pnl_thousand_cny / 1e307, 0.0225);
    s.daily_matched_turnover_million_cny = 0.;
    s.cb_effective_delta = 1e-180;
    s.inventory_risk_aversion_gamma = 1e300;
    let r = price(&s);
    close(r.inventory_reservation_price_skew_100 / 1e-60, 2.);
    assert_eq!(r.net_daily_market_making_pnl_thousand_cny, 0.);
}

#[test]
fn a_monitoring_shock_only_removes_the_positive_bubble() {
    let mut s = CbSpeculativeFloatTurnoverRiskSpec {
        remaining_outstanding_par_million_yuan: 100.,
        locked_or_long_term_held_fraction: 0.75,
        daily_trading_volume_par_million_yuan: 100.,
        cb_market_price_100: 100.,
        conversion_parity_100: 120.,
        pure_bond_floor_100: 95.,
        theoretical_embedded_call_value_100: 20.,
        cumulative_3d_price_deviation_ratio: 0.4,
        regulatory_halt_base_probability_at_threshold: 0.6,
        post_halt_bubble_collapse_retention_ratio: 0.8,
    };
    for mark in [100., 120., 120_f64.next_up(), 150.] {
        s.cb_market_price_100 = mark;
        let r = evaluate_cb_speculative_float_turnover_and_regulatory_halt_risk(&s).unwrap();
        let loss = (mark - 120.).max(0.) * 0.2;
        close(r.post_halt_collapsed_cb_price_100, mark - loss);
        if loss == 0. {
            assert_eq!(r.expected_regulatory_drawdown_loss_100, 0.);
            assert_eq!(r.expected_post_risk_cb_price_100, mark);
        } else {
            close(
                r.expected_regulatory_drawdown_loss_100 / loss,
                r.implied_regulatory_halt_or_monitoring_probability,
            );
        }
    }
}

#[test]
fn headline_and_monitoring_keep_small_return_signals_below_one_price_tick() {
    let s = CbEveningAnnouncementHeadlineSentimentShockSpec {
        pre_announcement_close_dirty_price_per_100: 100.,
        fundamental_clause_repricing_return: 0.,
        overnight_retail_sentiment_impulse_return: 1e-20,
        opening_call_auction_return_cap: 0.1,
        daily_price_limit_return_cap: 0.2,
        intraday_sentiment_mean_reversion_fraction: 0.5,
        auction_order_imbalance_to_depth_ratio: 0.,
        execution_slippage_per_imbalance_unit_bps: 1.,
        round_trip_t0_commission_and_spread_bps: 0.,
    };
    let r = evaluate_cb_evening_announcement_headline_sentiment_shock(&s).unwrap();
    close(r.expected_open_to_close_intraday_return / 1e-20, -0.5);
    assert_eq!(r.recommended_post_open_t0_direction, -1);
    let s = CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec {
        total_outstanding_par_million_yuan: 100.,
        locked_insider_and_pledged_par_fraction: 0.2,
        current_speculative_cb_price_per_100: 100_f64.next_up(),
        fundamental_fair_cb_value_per_100: 100.,
        top5_dragon_tiger_seat_net_buy_share_of_float: 0.02,
        daily_t0_turnover_multiple_of_free_float: 0.1,
        intraday_round_trip_volatility_annual: 0.2,
        is_placed_on_exchange_key_monitoring_list: true,
        seat_coordinated_exit_dump_fraction: 0.05,
        retail_bid_depth_absorption_fraction_of_float: 0.5,
    };
    let r = evaluate_cb_high_price_speculative_float_control_and_turnaround_velocity(&s).unwrap();
    let loss_fraction = 1. - (-0.65_f64 * 0.002).exp();
    close(
        r.expected_speculative_bubble_drawdown_pct * s.current_speculative_cb_price_per_100
            / r.speculative_bubble_overvaluation_per_100,
        loss_fraction,
    );
}

#[test]
fn meeting_votes_respect_decimal_ties_and_the_direction_of_the_threshold() {
    for (affiliated, equal) in [(0.07, 0.465_f64), (0.18, 0.41)] {
        for (institutional, wins) in [
            (equal.next_down(), false),
            (equal, false),
            (equal.next_up(), true),
        ] {
            let spec = CbBondholderMeetingVotingGameSpec {
                total_outstanding_par_million_yuan: 1_000.,
                affiliated_insider_holding_ratio: affiliated,
                institutional_non_affiliated_holding_ratio: institutional,
                institutional_attendance_rate: 0.5,
                retail_attendance_rate: 0.5,
                institutional_base_affirmative_vote_share: 1.,
                retail_affirmative_vote_share: 0.,
                current_cb_dirty_price_per_100: 100.,
                additional_put_price_per_100: 102.,
                issuer_sweetener_post_reset_cb_value_per_100: 117.,
            };
            let report = evaluate_cb_bondholder_meeting_voting_game(&spec).unwrap();
            assert_eq!(report.passes_over_50pct_without_sweetener, wins);
            if institutional == equal {
                assert_eq!(report.base_affirmative_vote_share_of_attending, 0.5);
            }
            let pivot =
                evaluate_cb_bondholder_meeting_voting_game(&CbBondholderMeetingVotingGameSpec {
                    institutional_base_affirmative_vote_share: 0.,
                    ..spec
                })
                .unwrap();
            assert_eq!(pivot.passes_with_issuer_reset_sweetener, wins);
            assert!(
                evaluate_cb_bondholder_meeting_voting_game(&CbBondholderMeetingVotingGameSpec {
                    affiliated_insider_holding_ratio: 0.29,
                    institutional_non_affiliated_holding_ratio: 0.70_f64.next_up(),
                    ..spec
                },)
                .is_err()
            );
        }
    }

    // 10% attend, 3.5% dissent, so exactly 65% of attending voters support.
    let cutoff = 0.035_f64;
    for (dissent, veto) in [
        (cutoff.next_down(), false),
        (cutoff, false),
        (cutoff.next_up(), true),
    ] {
        let r = evaluate_cb_bondholder_meeting_resolution_and_capital_reduction_claim(
            &CbBondholderMeetingResolutionGameSpec {
                market_cb_price_yuan: 99.,
                accrued_interest_yuan: 0.,
                attending_par_fraction_of_outstanding: 0.10,
                dissenting_par_fraction_of_outstanding: dissent,
                required_affirmative_share_of_attending: 0.65,
                negotiated_reset_cb_valuation_yuan: 115.,
                probability_issuer_concedes_via_reset: 0.3,
            },
        )
        .unwrap();
        assert_eq!(r.is_exemption_resolution_vetoed, veto);
        assert_eq!(r.expected_event_driven_payoff_yuan > 0., veto);
    }
}

#[test]
fn collateral_vote_keeps_one_yuan_veto_and_zero_net_value_inclusive() {
    // At 100 million present the threshold is 43 million plus one yuan.
    // 60% of a one-fen haircut costs 0.006 yuan per 100 par.
    let principal = 43.000001_f64;
    let fee = 0.006_f64;
    for (holding, blocks) in [
        (principal.next_down(), false),
        (principal, true),
        (principal.next_up(), true),
    ] {
        for (offered, accepts) in [(fee.next_down(), false), (fee, true), (fee.next_up(), true)] {
            let r = evaluate_cb_bondholder_meeting_collateral_release_and_consent_fee(
                &CbBondholderMeetingCollateralReleaseAndConsentFeeSpec {
                    total_outstanding_cb_principal_million_yuan: 1_000.,
                    affiliated_non_voting_principal_fraction: 0.,
                    expected_non_affiliated_turnout_fraction: 0.1,
                    required_affirmative_vote_of_present_fraction: 0.57,
                    secured_bond_floor_per_100_yuan: 90.01,
                    post_release_unsecured_bond_floor_per_100_yuan: 90.,
                    cb_bond_floor_sensitivity_weight: 0.6,
                    offered_cash_consent_fee_per_100_yuan: offered,
                    offered_concessional_reset_option_gain_per_100_yuan: 0.,
                    institutional_coalition_holding_million_yuan: holding,
                },
            )
            .unwrap();
            assert_eq!(r.minimum_blocking_veto_principal_million_yuan, principal);
            assert_eq!(r.coalition_holds_blocking_veto_power, blocks);
            assert_eq!(r.rational_to_vote_in_favor, accepts);
            assert_eq!(r.break_even_consent_fee_per_100_yuan, fee);
            if offered == fee {
                assert_eq!(r.net_holder_value_change_per_100_yuan, 0.);
            }
        }
    }
}

#[test]
fn conversion_at_par_creates_no_short_swing_gain() {
    for strike in [1.61_f64, 1.64, 10.01, 128.37] {
        for (sale, gain) in [
            (strike.next_down(), false),
            (strike, false),
            (strike.next_up(), true),
        ] {
            let r = evaluate_cb_article44_cross_instrument_disgorgement(
                &CbArticle44CrossInstrumentDisgorgementSpec {
                    cb_purchase_dirty_price_per_100: 100.,
                    conversion_price_yuan: strike,
                    recent_stock_purchase_price_yuan: strike,
                    planned_stock_or_converted_sale_price_yuan: sale,
                    matched_transaction_shares: 1e6,
                    cb_days_since_last_purchase: 179,
                    stock_days_since_last_purchase: 180,
                    interim_dividend_and_coupon_per_share_yuan: 0.,
                    insider_holding_carry_rate_annual: 0.,
                },
            )
            .unwrap();
            assert_eq!(r.cb_implied_acquisition_cost_per_share_yuan, strike);
            assert_eq!(r.statutory_disgorgement_penalty_yuan > 0., gain);
            assert_eq!(r.should_defer_sale_until_lockup_expiry, gain);
            let s = CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementSpec {
                insider_or_major_shareholder_equity_stake_fraction: 0.05,
                cb_lots_purchased_within_6m: 100.,
                lowest_cb_purchase_price_per_100_yuan: 100.,
                effective_conversion_price_yuan: strike,
                stock_shares_purchased_within_6m: 0.,
                lowest_stock_purchase_price_yuan: sale,
                proposed_cb_lots_sold_now: 0.,
                proposed_cb_sale_price_per_100_yuan: 100.,
                proposed_stock_shares_sold_now: 10.,
                proposed_stock_sale_price_yuan: sale,
                days_elapsed_since_last_qualifying_purchase: 179,
                holding_cost_annualized_rate: 0.,
                expected_stock_volatility_annualized: 0.05,
            };
            let evaluate =
                evaluate_cb_securities_law_art44_short_swing_two_way_lockup_and_disgorgement;
            let fwd = evaluate(&s).unwrap();
            assert_eq!(fwd.cb_purchase_implied_cost_per_share_yuan, strike);
            assert_eq!(fwd.gross_disgorgement_clawback_yuan > 0., gain);
            let reverse = evaluate(
                &CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementSpec {
                    cb_lots_purchased_within_6m: 0.,
                    stock_shares_purchased_within_6m: 10.,
                    proposed_cb_lots_sold_now: 100.,
                    proposed_stock_shares_sold_now: 0.,
                    ..s
                },
            )
            .unwrap();
            assert_eq!(reverse.cb_sale_implied_price_per_share_yuan, strike);
            assert_eq!(reverse.gross_disgorgement_clawback_yuan > 0., sale < strike);
        }
    }
}

#[test]
fn tiny_listing_reference_cannot_invert_the_shenzhen_order_interval() {
    let mut s = snapshot(ChineseCbExchangeVenue::ShenzhenSzse);
    s.current_clean_price = 0.002;
    for previous in [0.001, f64::from_bits(1)] {
        s.previous_close_clean_price = previous;
        let r = evaluate_chinese_cb_trading_microstructure(&s).unwrap();
        assert_eq!(
            (r.daily_lower_limit_price, r.daily_upper_limit_price),
            (0.001, 0.002)
        );
        // Only one tick satisfies SZSE's additional full-day order inequalities.
        assert_eq!(
            (r.order_cage_lower_price, r.order_cage_upper_price),
            (0.001, 0.001)
        );
    }
}

#[test]
fn fractional_cent_cage_boundaries_and_slice_counts_use_the_quoted_width() {
    let edge = 98.901_f64;
    let seventh = 92.907_f64;
    for (target, slices) in [
        (edge.next_down(), 2),
        (edge, 1),
        (edge.next_up(), 1),
        (seventh.next_down(), 8),
        (seventh, 7),
        (seventh.next_up(), 7),
        (100.899, 1),
        (100.899_f64.next_up(), 2),
    ] {
        let r =
            evaluate_cb_price_cage_and_suitability_microstructure(&CbPriceCageAndSuitabilitySpec {
                reference_price: 99.9,
                previous_close_price: 99.9,
                tick_size: 0.001,
                cage_pct: 0.01,
                cage_min_ticks: 1,
                target_order_price: target,
                board_asset_threshold_wan: 10.,
                baseline_unrestricted_turnover_rate: 0.5,
                threshold_decay_sensitivity: 0.02,
                is_listing_day: false,
            })
            .unwrap();
        assert_eq!((r.cage_lower_price, r.cage_upper_price), (edge, 100.899));
        assert_eq!(r.required_cage_slices_to_reach_target, slices);
        assert_eq!(r.is_order_within_price_cage, slices == 1);
    }
}

#[test]
fn margin_threshold_compares_collateral_before_rounding_the_ratio() {
    // At 101 million debt after the surge the line requires 111.1 million.
    let cutoff = 10.1_f64;
    for (cash, call) in [
        (cutoff.next_down(), true),
        (cutoff, false),
        (cutoff.next_up(), false),
    ] {
        let r = evaluate_cb_margin_short_collateral_maintenance_and_squeeze_stress(
            &CbMarginShortMaintenanceStressSpec {
                cash_collateral_million_yuan: cash,
                long_cb_market_value_million_yuan: 100.,
                short_stock_proceeds_locked_million_yuan: 1.,
                short_stock_market_liability_million_yuan: 100.,
                margin_loan_debt_million_yuan: 0.,
                cb_effective_delta: 0.,
                stress_stock_squeeze_rally_return: 0.01,
                stress_cb_valuation_compression_drag_ratio: 0.,
                maintenance_margin_call_line_ratio: 1.10,
                target_restoration_maintenance_ratio: 1.75,
            },
        )
        .unwrap();
        assert_eq!(r.is_margin_call_triggered, call);
        close(
            r.required_cash_margin_top_up_million_yuan,
            if call { 65.65 } else { 0. },
        );
        close(
            r.max_tolerable_stock_squeeze_return_before_margin_call,
            0.01,
        );
    }
}

#[test]
fn small_return_times_a_large_slope_is_finite_before_basis_point_conversion() {
    let r = evaluate_cb_intraday_lead_lag_and_t0_stat_arb(&CbIntradayMicrostructureSpec {
        observations: [-2., -1., 1., 2.]
            .map(|x| CbIntradayLeadLagObservation {
                lagged_stock_return: x * 1e-310,
                current_stock_return: x * 1e-310,
                current_cb_return: x * 0.01,
                cb_bid_volume: 1.,
                cb_ask_volume: 1.,
            })
            .to_vec(),
        theoretical_equity_delta: 0.5,
        latest_stock_intraday_return: 0.,
        stock_daily_limit_up_pct: 0.1,
        limit_up_bid_queue_to_float_ratio: 0.,
        round_trip_t0_cost_bps: 1.,
    })
    .unwrap();
    close(r.lagged_stock_lead_beta / 1e308, 1.);
    close(r.expected_next_bar_cb_return_bps, 200. - 0.35 * 200.);
}

#[test]
fn swap_warns_strictly_and_liquidates_inclusively_only_when_unfunded() {
    let baseline = CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec {
        entry_cb_dirty_price: 100.,
        current_cb_dirty_price: 95.2,
        swap_notional_cny: 1e6,
        initial_margin_ratio: 0.16,
        warning_margin_ratio: 0.08,
        liquidation_margin_ratio: 0.07,
        broker_funding_rate_annual: 0.05,
        holding_days_elapsed: 365,
        available_cash_buffer_cny: 0.,
        cb_daily_order_book_depth_cny: 1e5,
    };
    let eval = evaluate_cb_broker_otc_income_swap_and_trs_leverage_margin_call;
    for (rate, price) in [(0.05, 95.2_f64), (0.20, 107.8)] {
        // At the quoted price equity is 7% of notional and the deficit is 9%.
        for traded in [price.next_down(), price, price.next_up()] {
            let spec = CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec {
                current_cb_dirty_price: traded,
                broker_funding_rate_annual: rate,
                ..baseline
            };
            let report = eval(&spec).unwrap();
            assert_eq!(report.trs_forced_liquidation_triggered, traded <= price);
            close(report.cb_price_at_liquidation_line, price);
            let warning = eval(&CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec {
                warning_margin_ratio: 0.07,
                liquidation_margin_ratio: 0.03,
                ..spec
            })
            .unwrap();
            assert_eq!(
                warning.variation_margin_call_required_cny > 0.,
                traded < price
            );
            if traded == price {
                let funded = eval(&CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec {
                    available_cash_buffer_cny: 90_000.,
                    ..spec
                })
                .unwrap();
                assert_eq!(funded.unfunded_margin_shortfall_cny, 0.);
                assert!(!funded.trs_forced_liquidation_triggered);
            }
        }
    }
}

#[test]
fn credit_account_keeps_full_market_value_for_the_130_and_140_percent_lines() {
    let cutoff = 93.52_f64;
    let base = CbMarginFinancingAndSecLendingRecallSpec {
        held_cb_par_million_yuan: 10.,
        current_cb_dirty_price_per_100: 100.,
        broker_cb_collateral_discount_factor: 0.5,
        cash_margin_posted_million_yuan: cutoff,
        margin_loan_balance_million_yuan: 0.,
        shorted_stock_shares_million: 1.,
        initial_short_sale_stock_price_yuan: 1.,
        current_stock_price_yuan: 80.4,
        recall_buy_in_slippage_bps: 1.,
    };
    let eval = evaluate_cb_margin_financing_collateral_and_sec_lending_recall;
    for cash in [cutoff.next_down(), cutoff, cutoff.next_up()] {
        let r = eval(&CbMarginFinancingAndSecLendingRecallSpec {
            cash_margin_posted_million_yuan: cash,
            ..base
        })
        .unwrap();
        assert_eq!(r.breaches_130pct_liquidation_line, cash < cutoff);
        close(r.required_top_up_cash_to_140pct_million_yuan, 8.04);
        assert_eq!(r.effective_cb_margin_collateral_million_yuan, 5.);
    }
    let covered = eval(&CbMarginFinancingAndSecLendingRecallSpec {
        current_stock_price_yuan: 93.9,
        cash_margin_posted_million_yuan: 120.46,
        ..base
    })
    .unwrap();
    assert_eq!(covered.required_top_up_cash_to_140pct_million_yuan, 0.);
}

#[test]
fn dma_uses_exact_center_and_scales_tail_payoffs_before_rounding_execution() {
    let base = CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateSpec {
        cb_reference_price_100: 70.,
        target_breakout_move_100: 3.,
        breakout_price_velocity_100_per_sec: 1.,
        dma_tick_to_trade_latency_ms: 1000.,
        order_submission_price_offset_100: 2.4,
        queue_decay_half_life_ms: 1000.,
        price_dispersion_noise_std_100: 1e-18,
        round_trip_commission_and_slippage_100: 0.,
    };
    let eval =
        evaluate_cb_brokerage_quantitative_dma_co_location_latency_and_price_cage_reject_rate;
    let center = eval(&base).unwrap();
    assert_eq!(center.price_cage_headroom_at_arrival_100, 0.);
    assert_eq!(center.effective_execution_probability, 0.25);
    let far = eval(
        &CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateSpec {
            cb_reference_price_100: 100.,
            target_breakout_move_100: 1e300,
            order_submission_price_offset_100: 803.,
            price_dispersion_noise_std_100: 1.,
            ..base
        },
    )
    .unwrap();
    let expected = (1e300_f64.ln() - 800.).exp() * 0.5;
    assert_eq!(far.effective_execution_probability, 0.);
    close(far.expected_net_t0_alpha_per_100 / expected, 1.);
}

#[test]
fn signed_inventory_reaches_the_exemption_threshold_at_ninety_percent() {
    let edge = 4.68_f64;
    for balance in [edge.next_down(), edge, edge.next_up()] {
        for signed in [balance, -balance] {
            let r = evaluate_cb_securities_firm_market_maker_inventory_spread_and_quote_obligation(
                &CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationSpec {
                    cb_mid_price_per_100: 100.,
                    net_inventory_par_million_yuan: signed,
                    max_inventory_limit_par_million_yuan: 5.2,
                    unhedged_daily_return_volatility: 0.01,
                    inventory_risk_aversion_gamma: 1.,
                    order_arrival_intensity_kappa: 500.,
                    exchange_max_allowed_bid_ask_spread_bps: 200.,
                    daily_effective_quote_time_participation_ratio: 0.7,
                    exchange_min_required_quote_participation_ratio: 0.7,
                    expected_daily_market_making_turnover_million_yuan: 100.,
                    adverse_selection_informed_flow_cost_bps: 0.,
                    exchange_handling_fee_rebate_bps: 0.1,
                },
            )
            .unwrap();
            assert!(r.unconstrained_optimal_spread_bps < 200.);
            assert_eq!(
                r.triggers_spread_cap_binding_or_exemption_request,
                balance >= edge
            );
            close(
                (r.quoted_ask_price_per_100 + r.quoted_bid_price_per_100) * 0.5,
                100. - 0.01 * signed / 5.2,
            );
        }
    }
}

#[test]
fn hedge_selection_respects_equal_rates_and_their_neighbors() {
    // Decimal 1% + 5% exactly offsets the 6% synthetic rate.
    for charge in [0.01_f64.next_down(), 0.01, 0.01_f64.next_up()] {
        let gamma = evaluate_cb_gamma_scalping_hedge_basis(&CbGammaScalpingHedgeBasisSpec {
            cb_dirty_price_per_100: 120.,
            parity_per_100: 150.,
            parity_delta: 0.6,
            parity_dollar_gamma_per_100: 117.,
            cb_implied_volatility: 0.28,
            expected_realized_stock_volatility: 0.5,
            single_stock_borrow_fee_rate: charge,
            short_margin_opportunity_cost_rate: 0.05,
            index_futures_annualized_discount_rate: 0.06,
            stock_to_index_beta: 1.,
            stock_index_r_squared: 0.85,
        })
        .unwrap();
        assert_eq!(gamma.optimal_hedge_channel_is_direct_short, charge <= 0.01);
        let roll = evaluate_cb_refinancing_sec_lending_and_synthetic_short(
            &CbRefinancingSecLendingAndSyntheticShortSpec {
                hedge_notional_million_yuan: 125.,
                holding_horizon_trading_days: 77,
                csf_wholesale_lending_rate_annual: charge,
                broker_retail_lending_spread_annual: 0.05,
                uptick_short_execution_drag_bps: 0.,
                expected_gross_gamma_scalping_yield_annual: 0.3,
                t_plus_one_hedge_efficiency_haircut_ratio: 0.,
                synthetic_option_combo_implied_borrow_rate_annual: 0.06,
                option_combo_roll_and_bid_ask_cost_annual: 0.,
            },
        )
        .unwrap();
        assert_eq!(
            roll.recommends_synthetic_option_short_substitution,
            charge > 0.01
        );
    }
    let comparison = evaluate_cb_delta_hedge_channel_selection_and_net_arb_carry(
        &CbHedgingChannelComparisonSpec {
            cb_notional_million_yuan: 110.,
            cb_delta_hedge_ratio: 0.5,
            expected_gross_gamma_scalping_and_coupon_alpha_rate: 0.035,
            direct_stock_borrow_annual_fee_rate: 0.07,
            annual_expected_recall_events: 0.,
            per_recall_execution_slippage_ratio: 0.,
            trs_total_return_swap_annual_spread_rate: 0.01,
            trs_margin_deposit_ratio: 1.,
            funding_opportunity_cost_rate: 0.06,
            index_futures_annualized_backwardation_drag_rate: 0.07,
            idiosyncratic_basis_tracking_error_annual_vol: 0.1,
            risk_aversion_penalty_lambda: 0.,
        },
    )
    .unwrap();
    assert_eq!(comparison.optimal_channel_code, 1);
    assert_eq!(comparison.optimal_channel_net_alpha_rate, 0.);
    assert!(!comparison.is_convertible_arbitrage_viable);
    let broker = 350.0_f64;
    for fee in [broker.next_down(), broker, broker.next_up()] {
        let r = evaluate_cb_short_sale_lending_regime_switch_and_synthetic_short_cost(
            &CbShortSaleLendingRegimeSwitchSpec {
                gross_cb_delta_arb_expected_return_bps: 1500.,
                broker_securities_lending_fee_bps: fee,
                short_margin_requirement_ratio: 1.,
                funding_opportunity_cost_bps: 200.,
                synthetic_option_put_call_parity_implied_borrow_bps: 450.,
                option_bid_ask_roll_cost_bps: 100.,
                index_futures_backwardation_drag_bps: 3000.,
                idiosyncratic_basis_risk_penalty_bps: 1500.,
            },
        )
        .unwrap();
        assert_eq!(
            r.optimal_hedge_channel_code,
            if fee > broker { 2 } else { 1 }
        );
    }
}
