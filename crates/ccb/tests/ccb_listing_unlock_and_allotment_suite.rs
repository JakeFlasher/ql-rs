use ccb::*;

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.0),
        "{actual} vs {expected}"
    );
}

fn placement() -> PreemptivePlacementSpec {
    PreemptivePlacementSpec {
        venue: Venue::Sse,
        issue_par_amount: 1_000_000.0,
        total_common_shares: 500_000.0,
        investor_shares: 800.0,
        sse_exact_carry_cutoff: 0.6,
    }
}

#[test]
fn listing_exact_cutoff_and_immediate_neighbors_are_distinct() {
    for cutoff in [0.6f64.next_down(), 0.6, 0.6f64.next_up(), 1.0] {
        let r = evaluate_preemptive_placement_allocation(&PreemptivePlacementSpec {
            sse_exact_carry_cutoff: cutoff,
            ..placement()
        })
        .unwrap();
        assert_eq!(
            r.min_shares_for_one_unit,
            if cutoff == 1.0 {
                500
            } else if cutoff > 0.6 {
                301
            } else {
                300
            }
        );
        assert_eq!(r.base_integer_units, 1);
        assert_eq!(r.fractional_carry_awarded, cutoff <= 0.6);
        assert_eq!(
            r.allocated_par_amount,
            if cutoff <= 0.6 { 2000.0 } else { 1000.0 }
        );
        assert_eq!(r.fractional_remainder, 0.6);
    }
    for venue in [Venue::Szse, Venue::Cibm] {
        let r = evaluate_preemptive_placement_allocation(&PreemptivePlacementSpec {
            venue,
            investor_shares: 50f64.next_down(),
            ..placement()
        })
        .unwrap();
        assert_eq!(r.allocated_units, 0);
        assert_eq!(r.min_shares_for_one_unit, 50);
    }
}

#[test]
fn listing_share_and_lot_bounds_fail_without_saturating() {
    for spec in [
        PreemptivePlacementSpec {
            issue_par_amount: 1e24,
            total_common_shares: 1.0,
            investor_shares: 1.0,
            ..placement()
        },
        PreemptivePlacementSpec {
            total_common_shares: 1e26,
            ..placement()
        },
        PreemptivePlacementSpec {
            investor_shares: 500_001.0,
            ..placement()
        },
    ] {
        assert!(matches!(
            evaluate_preemptive_placement_allocation(&spec),
            Err(CbPricingError::InvalidRequest(_))
        ));
    }
}

#[test]
fn listing_board_lot_is_minimal_and_matches_the_account_allocation() {
    for (shanghai, price, par) in [(true, 5.0f64, 1000.0), (false, 1.0, 100.0)] {
        for board in [100, 200] {
            let at_cutoff = price * 100.0 / board as f64;
            for rate in [at_cutoff.next_down(), at_cutoff, at_cutoff.next_up()] {
                let spec = CbExchangeAllotmentRoundingArbitrageSpec {
                    is_shanghai_exchange_lot_settlement: shanghai,
                    stock_spot_price_yuan: 9.0,
                    allotment_yuan_per_share: rate,
                    shanghai_fractional_lot_cutoff: 0.5,
                    expected_cb_listing_net_gain_rate: 0.18,
                    expected_stock_ex_rights_drop_pct: 0.01,
                    stock_round_trip_fee_rate: 0.001,
                    stock_board_lot_shares: board,
                };
                let r = evaluate_cb_exchange_allotment_rounding_arbitrage(&spec).unwrap();
                let shares = if rate < at_cutoff { 2 * board } else { board };
                assert_eq!(r.minimum_qualifying_shares, shares);
                assert_eq!(r.actual_allotted_par_yuan, par);
                near(
                    r.net_single_account_arbitrage_pnl_yuan,
                    par * 0.18 - shares as f64 * 9.0 * 0.011,
                );
                let allocate = |count| {
                    evaluate_preemptive_placement_allocation(&PreemptivePlacementSpec {
                        venue: if shanghai { Venue::Sse } else { Venue::Szse },
                        issue_par_amount: rate * 1_000.0,
                        total_common_shares: 1_000.0,
                        investor_shares: count as f64,
                        sse_exact_carry_cutoff: 0.5,
                    })
                    .unwrap()
                    .allocated_par_amount
                };
                assert_eq!(allocate(shares), par);
                assert_eq!(allocate(shares - board), 0.0);
            }
        }
    }
}

fn ex_rights() -> CbExRightsPlacementArbitrageSpec {
    CbExRightsPlacementArbitrageSpec {
        is_shanghai_venue_lot_rounding: true,
        spot_price_t_minus_1: 10.0,
        total_shares_outstanding: 390_000.0,
        total_cb_issue_par_cny: 50_000.0,
        shares_purchased_by_investor: 3900,
        expected_cb_listing_clean_price_100: 120.0,
        stock_round_trip_cost_rate: 0.001,
        cb_exit_commission_rate: 0.0005,
        daily_stock_volatility: 0.02,
        ex_rights_sell_pressure_multiplier: 1.0,
    }
}

#[test]
fn listing_exact_half_hand_and_whole_bond_survive_recurring_par_per_share() {
    let r = evaluate_cb_ex_rights_placement_arbitrage(&ex_rights()).unwrap();
    assert_eq!(r.allocated_cb_par_cny, 1000.0);
    assert_eq!(r.minimum_shares_for_shanghai_half_lot, 3900);
    near(r.expected_cb_listing_net_profit_cny, 200.0 - 0.60);
    let szse = CbExRightsPlacementArbitrageSpec {
        is_shanghai_venue_lot_rounding: false,
        total_shares_outstanding: 490_000.0,
        total_cb_issue_par_cny: 10_000.0,
        shares_purchased_by_investor: 4900,
        ..ex_rights()
    };
    assert_eq!(
        evaluate_cb_ex_rights_placement_arbitrage(&szse)
            .unwrap()
            .allocated_cb_par_cny,
        100.0
    );
    for spec in [szse, ex_rights()] {
        assert!(
            evaluate_cb_ex_rights_placement_arbitrage(&CbExRightsPlacementArbitrageSpec {
                total_cb_issue_par_cny: spec.total_cb_issue_par_cny.next_down(),
                ..spec
            })
            .is_err()
        );
    }
}

#[test]
fn listing_ex_rights_transfer_is_a_ratio_of_per_share_values() {
    for (issue, shares, rate) in [
        (1e300, 1e300, 1.0),
        (2e300, 1e300, 2.0),
        (1e300, 4e300, 0.25),
    ] {
        let r = evaluate_cb_ex_rights_placement_arbitrage(&CbExRightsPlacementArbitrageSpec {
            spot_price_t_minus_1: 1e10,
            total_shares_outstanding: shares,
            total_cb_issue_par_cny: issue,
            ..ex_rights()
        })
        .unwrap();
        near(r.expected_ex_rights_stock_gap_drop_pct * 1e10, rate * 0.2);
    }
}

#[test]
fn listing_first_day_down_limit_is_a_drop_from_par() {
    let r = evaluate_cb_ipo_subscription_and_placement_safety_buffer(&CbIpoSubscriptionSpec {
        venue: Venue::Sse,
        issue_par_amount: 1_000_000.0,
        shareholder_placement_ratio: 0.20,
        online_total_subscription_par: 80_000_000.0,
        per_account_subscription_par: 100_000.0,
        record_date_spot: 1.0,
        initial_conversion_price: 10.0,
        expected_listing_premium_rate: 0.25,
        total_common_shares: 500_000.0,
        investor_shares: 800.0,
        sse_exact_carry_cutoff: 0.6,
        round_trip_cost_rate: 0.001,
    })
    .unwrap();
    assert_eq!(r.first_day_capped_listing_price_100, 56.7);
    near(r.expected_online_profit_per_account, -433.0);
    near(r.placement_expected_cb_profit, -866.0);
}

#[test]
fn listing_zero_or_rounded_placements_reconcile_shares_and_cash() {
    let mut spec = ControllingShareholderPlacementSpec {
        venue: Venue::Sse,
        issue_par_amount: 1_000.0,
        total_common_shares: 10_000.0,
        shareholder_held_shares: 4_999.0,
        spot_price: 10.0,
        initial_conversion_price: 10.0,
        expected_listing_clean_price_100: 112.0,
        lockup_years: 0.5,
        pledge_repo_financing_rate_annual: 0.04,
        pledge_advance_rate: 0.7,
        risk_free_rate: 0.02,
        dividend_yield: 0.01,
        equity_volatility: 0.25,
        first_year_coupon_rate: 0.01,
        put_hedge_strike_moneyness: 0.9,
        call_overwrite_strike_moneyness: 1.2,
    };
    let zero = evaluate_controlling_shareholder_cb_placement(&spec).unwrap();
    assert_eq!(zero.allocated_par_amount, 0.0);
    assert_eq!(zero.self_funded_equity_cash, 0.0);
    assert_eq!(zero.anti_dilution_ownership_preserved_pct, 0.0);
    assert_eq!(zero.levered_return_on_self_funded_cash, 0.0);
    assert_eq!(zero.breakeven_post_lockup_clean_price_100, 100.0);
    spec.shareholder_held_shares = 5_000.0;
    let full = evaluate_controlling_shareholder_cb_placement(&spec).unwrap();
    assert_eq!(full.allocated_par_amount, 1_000.0);
    assert_eq!(
        full.self_funded_equity_cash + full.repo_financed_amount,
        1_000.0
    );
    near(full.anti_dilution_ownership_preserved_pct, 100.0 / 10_100.0);
    spec.expected_listing_clean_price_100 = full.breakeven_post_lockup_clean_price_100;
    near(
        evaluate_controlling_shareholder_cb_placement(&spec)
            .unwrap()
            .unhedged_expected_net_profit_rmb,
        0.0,
    );
}

#[test]
fn listing_full_exit_counts_and_coupon_surplus_use_the_same_par() {
    let mut spec = CbMajorShareholderPlacementFinancingSpec {
        total_cb_issue_amount_yuan: 1_000_000.0,
        major_shareholder_ownership_ratio: 0.3,
        shareholder_placement_participation_ratio: 1.0,
        debt_financed_subscription_fraction: 0.0,
        annualized_pledge_financing_rate: 0.08,
        upfront_channel_and_advisory_fee_ratio: 0.0,
        lockup_holding_period_years: 1.0,
        expected_coupon_accrual_during_lockup_100: 2.0,
        post_unlock_expected_cb_market_price_100: 98.0,
        block_trade_and_10pct_disclosure_slippage_ratio: 0.0,
        target_annualized_roe_on_own_capital: 0.2,
    };
    for (holding, participation, decreases) in [
        (0.3, 1.0, 3),
        (0.3f64.next_down(), 1.0, 2),
        (0.375, 0.8, 3),
        (0.2, 1.0, 2),
        (0.2f64.next_down(), 1.0, 0),
    ] {
        spec.major_shareholder_ownership_ratio = holding;
        spec.shareholder_placement_participation_ratio = participation;
        let r =
            evaluate_cb_major_shareholder_placement_financing_and_unlock_breakeven(&spec).unwrap();
        assert_eq!(
            r.mandatory_10pct_disclosure_filings_for_full_exit,
            decreases
        );
        assert_eq!(r.net_holding_cost_per_100_par, -2.0);
        assert_eq!(r.breakeven_unlock_market_price_100, 98.0);
        assert_eq!(r.total_shareholder_net_profit_yuan, 0.0);
    }
}

#[test]
fn listing_box_includes_the_signed_short_dividend_reimbursement() {
    let mut spec = CbPreConversionLockupArbitrageSpec {
        cb_dirty_price_per_100: 95.0,
        current_stock_price: 9.8,
        initial_conversion_price: 10.0,
        remaining_days_to_conversion_window: 90.0,
        stock_borrow_annual_fee_rate: 0.04,
        short_margin_deposit_ratio: 0.5,
        funding_opportunity_cost_rate: 0.03,
        expected_cash_dividend_per_share_before_entry: 1.0,
        probability_of_forced_recall: 0.1,
        expected_loss_per_100_if_recalled: 1.0,
    };
    for spot in [9.8, 10.0, 10.2] {
        spec.current_stock_price = spot;
        spec.stock_borrow_annual_fee_rate = 0.04;
        let r = evaluate_cb_pre_conversion_lockup_negative_premium_box_arbitrage(&spec).unwrap();
        let dividend_parity = 100.0 * (spot - 1.0) / 9.0;
        near(
            r.dividend_clause_net_extra_share_bonus_per_100,
            dividend_parity - 10.0 * spot,
        );
        near(
            r.expected_net_arbitrage_profit_per_100,
            dividend_parity - 95.0 - 10.0 * spot * 0.055 * 90.0 / 365.0 - 0.1,
        );
        spec.stock_borrow_annual_fee_rate = r.breakeven_stock_borrow_annual_fee_rate;
        near(
            evaluate_cb_pre_conversion_lockup_negative_premium_box_arbitrage(&spec)
                .unwrap()
                .expected_net_arbitrage_profit_per_100,
            0.0,
        );
    }
}

#[test]
fn listing_unhedged_drawdown_funds_the_bond_but_does_not_borrow_stock() {
    let spec = CbPreConversionUnlockArbitrageSpec {
        cb_dirty_price_100: 90.0,
        stock_spot_price: 10.0,
        conversion_price: 10.0,
        days_until_conversion_window_opens: 126,
        annual_stock_borrow_fee_rate: 0.08,
        annual_funding_cost_rate: 0.04,
        stock_annualized_volatility: 0.4,
        expected_first_day_conversion_share_of_float: 0.02,
        unlock_day_stock_price_impact_coefficient: 0.5,
        round_trip_execution_cost_100: 0.5,
    };
    let r = evaluate_cb_pre_conversion_unlock_negative_premium_arbitrage(&spec).unwrap();
    near(
        r.locked_short_hedge_net_arbitrage_profit_100,
        100.0 - 90.0 - 4.0 - 1.8 - 0.5,
    );
    near(
        100.0 * (1.0 - r.unhedged_breakeven_stock_drawdown_ratio) - 1.0 - 0.5,
        90.0 * 1.02,
    );
}

#[test]
fn listing_bridge_break_even_is_invariant_to_notional() {
    for capital in [1e6, 1e308, f64::MAX] {
        let mut spec = CbAllotmentBridgeFinancingSpec {
            underlying_stock_holding_market_value_yuan: capital,
            allotment_ratio_cb_par_per_stock_value: 0.25,
            own_capital_margin_ratio: 0.4,
            bridge_loan_annual_rate: 0.08,
            lockup_carry_days: 30,
            expected_debut_cb_price_per_100: 120.0,
            expected_stock_ex_rights_drop_pct: 0.01,
            transaction_fee_rate: 0.002,
        };
        let result = evaluate_cb_allotment_bridge_financing_and_breakeven(&spec);
        if capital == f64::MAX {
            assert!(matches!(result, Err(CbPricingError::InvalidMarketData(_))));
            continue;
        }
        let r = result.unwrap();
        near(
            r.allotted_cb_par_yuan,
            r.own_capital_deployed_yuan + r.bridge_loan_principal_yuan,
        );
        spec.expected_debut_cb_price_per_100 = r.breakeven_debut_cb_price_per_100;
        near(
            evaluate_cb_allotment_bridge_financing_and_breakeven(&spec)
                .unwrap()
                .return_on_own_capital_pct,
            0.0,
        );
    }
}

#[test]
fn listing_opening_print_observes_both_sides_of_the_first_halt() {
    let mut spec = CbListingDayPricingSpec {
        issue_size_rmb: 100_000_000.0,
        shareholder_placement_share: 0.3,
        locked_controlling_shareholder_share: 0.3,
        unrestricted_shareholder_day1_flip_rate: 1.0,
        online_lottery_day1_flip_rate: 1.0,
        listing_morning_spot: 100.0,
        initial_conversion_price: 100.0,
        pure_bond_floor_100: 55.0,
        peer_benchmark_conversion_premium_rate: 0.0,
        peer_benchmark_bond_floor_premium_rate: 0.0,
        parity_valuation_weight: 1.0,
        day1_institutional_absorption_demand_rmb: 2e8,
        flipper_supply_discount_elasticity: 0.1,
    };
    for (price, halt) in [
        (56.7, true),
        (70.0, true),
        (80.0, true),
        (80.001, false),
        (119.999, false),
        (120.0, true),
        (130.0, true),
        (157.3, true),
    ] {
        spec.listing_morning_spot = price;
        let r = evaluate_cb_listing_day_pricing_and_flipper_pressure(&spec).unwrap();
        assert_eq!(
            r.expected_opening_auction_price_100,
            price.clamp(70.0, 130.0)
        );
        assert_eq!(r.triggers_immediate_opening_suspension, halt);
        assert_eq!(
            r.expected_day1_flipper_sell_par_rmb,
            r.day1_tradable_float_par_rmb
        );
    }
    spec.locked_controlling_shareholder_share = spec.shareholder_placement_share.next_up();
    assert!(matches!(
        evaluate_cb_listing_day_pricing_and_flipper_pressure(&spec),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn listing_single_account_lottery_probability_survives_a_small_public_pool() {
    let r = evaluate_cb_online_lottery_and_underwriter_standby(
        &CbOnlineLotteryAndUnderwriterStandbySpec {
            total_issue_size_cny: 1_000_000.0,
            shareholder_placement_ratio: 1f64.next_down(),
            online_participating_accounts: 50_000_000.0,
            average_subscribed_lots_per_account: 1000.0,
            household_matrix_account_count: 1,
            expected_listing_clean_price: 120.0,
            retail_forfeiture_rate_of_online_pool: 0.02,
            underwriting_fee_rate_of_total_issue: 0.01,
        },
    )
    .unwrap();
    assert!(r.single_full_account_winning_probability > 0.0);
    near(
        r.household_matrix_at_least_one_lot_probability / r.single_full_account_winning_probability,
        1.0,
    );
}

#[test]
#[cfg(target_pointer_width = "64")]
fn listing_ex_rights_validates_integer_inventory_before_reporting_cash() {
    let mut spec = CbExRightsPlacementArbitrageSpec {
        total_shares_outstanding: 9e18,
        total_cb_issue_par_cny: 9e18,
        shares_purchased_by_investor: 9_000_000_000_000_000_000,
        ..ex_rights()
    };
    assert_eq!(
        evaluate_cb_ex_rights_placement_arbitrage(&spec)
            .unwrap()
            .allocated_cb_par_cny,
        9e18
    );
    spec.shares_purchased_by_investor += 100;
    assert!(matches!(
        evaluate_cb_ex_rights_placement_arbitrage(&spec),
        Err(CbPricingError::InvalidRequest(_))
    ));
}

#[test]
fn listing_quoted_repeating_rate_admits_only_the_representable_cutoff_and_above() {
    let boundary = 1.0f64 / 3.0;
    for (rate, shares) in [
        (boundary.next_down(), 1600),
        (boundary, 1500),
        (boundary.next_up(), 1500),
    ] {
        let r = evaluate_cb_exchange_allotment_rounding_arbitrage(
            &CbExchangeAllotmentRoundingArbitrageSpec {
                is_shanghai_exchange_lot_settlement: true,
                stock_spot_price_yuan: 10.0,
                allotment_yuan_per_share: rate,
                shanghai_fractional_lot_cutoff: 0.5,
                expected_cb_listing_net_gain_rate: 0.1,
                expected_stock_ex_rights_drop_pct: 0.02,
                stock_round_trip_fee_rate: 0.001,
                stock_board_lot_shares: 100,
            },
        )
        .unwrap();
        assert_eq!(r.minimum_qualifying_shares, shares);
        assert_eq!(r.actual_allotted_par_yuan, 1000.0);
    }
}
