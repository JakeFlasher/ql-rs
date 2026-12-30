mod common;

use ccb::*;

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 2e-13 * expected.abs().max(1e-300),
        "{x:e} versus {expected:e}"
    );
}

fn basket() -> CbEtfBasketCreationArbitrageSpec {
    CbEtfBasketCreationArbitrageSpec {
        etf_secondary_market_price: 1.01,
        basket_realtime_iopv_per_share: 1.,
        creation_redemption_unit_shares: 100_000.,
        basket_constituent_bid_ask_half_spread_bps: 0.,
        cash_substitution_slippage_bps: 0.,
        creation_redemption_fee_bps: 0.,
        market_maker_inventory_units: 0.,
        inventory_risk_aversion_gamma: 0.1,
        intraday_remaining_horizon_days: 1.,
        iopv_daily_price_volatility: 0.2,
        order_book_liquidity_kappa: 10.,
    }
}

#[test]
fn quote_liquidity_survives_small_gamma_and_wide_spreads() {
    for gamma in [1e-17, 1e-200, f64::from_bits(1)] {
        let q = evaluate_cb_etf_iopv_creation_redemption_and_market_maker_quote(
            &CbEtfBasketCreationArbitrageSpec {
                inventory_risk_aversion_gamma: gamma,
                ..basket()
            },
        )
        .unwrap();
        close(q.avellaneda_stoikov_optimal_full_spread, 0.2);
        close(q.market_maker_optimal_ask_price, 1.1);
        close(q.market_maker_optimal_bid_price, 0.9);
    }
    let q = evaluate_cb_etf_iopv_creation_redemption_and_market_maker_quote(
        &CbEtfBasketCreationArbitrageSpec {
            order_book_liquidity_kappa: f64::from_bits(1),
            ..basket()
        },
    )
    .unwrap();
    let expected = 0.004 + 20. * (0.1_f64.ln() - f64::from_bits(1).ln());
    close(q.avellaneda_stoikov_optimal_full_spread, expected);
    assert_eq!(q.market_maker_optimal_bid_price, 1e-6);
    assert!(q.market_maker_optimal_ask_price > q.market_maker_optimal_bid_price);
}

#[test]
fn quote_rejects_an_ask_below_the_existing_bid_floor() {
    let result = evaluate_cb_etf_iopv_creation_redemption_and_market_maker_quote(
        &CbEtfBasketCreationArbitrageSpec {
            market_maker_inventory_units: 1000.,
            ..basket()
        },
    );
    assert!(
        matches!(result, Err(CcbError::InvalidMarketData(_))),
        "{result:?}"
    );
}

#[test]
fn quoted_creation_and_pcf_agree_for_adjacent_prices() {
    for secondary in [1.5_f64.next_up(), 1.5_f64.next_down()] {
        let shares = 100_000.;
        let expected = (secondary - 1.5).abs() * shares;
        let quote = evaluate_cb_etf_iopv_creation_redemption_and_market_maker_quote(
            &CbEtfBasketCreationArbitrageSpec {
                etf_secondary_market_price: secondary,
                basket_realtime_iopv_per_share: 1.5,
                creation_redemption_unit_shares: shares,
                ..basket()
            },
        )
        .unwrap();
        let pcf = evaluate_cb_etf_pcf_cash_substitution_arbitrage(&CbEtfPcfArbitrageSpec {
            etf_secondary_price: secondary,
            etf_iopv_per_share: 1.5,
            creation_unit_shares: shares,
            physical_basket_weight: 1.,
            allowable_cash_sub_weight: 0.,
            mandatory_cash_sub_weight: 0.,
            allowable_cash_sub_premium_rate: 0.,
            allowable_sub_settlement_slippage: 0.,
            physical_basket_one_way_cost_bps: 0.,
            etf_secondary_one_way_cost_bps: 0.,
            creation_redemption_fixed_fee_cny: expected * 0.75,
        })
        .unwrap();
        close(quote.unit_creation_or_redemption_net_profit_cny, expected);
        close(pcf.unit_gross_spread_cny, expected);
        close(pcf.unit_net_arbitrage_pnl_cny, expected * 0.25);
        assert_eq!(pcf.is_creation_arbitrage_profitable, secondary > 1.5);
        assert_eq!(pcf.is_redemption_arbitrage_profitable, secondary < 1.5);
    }
}

#[test]
fn distressed_payoff_and_implied_default_probability_are_inverses() {
    let spec = CbDelistingCreditDistressWarningSpec {
        current_stock_price_yuan: 1_f64.next_down(),
        consecutive_days_below_one_yuan: 1,
        current_conversion_price_yuan: 3.,
        audited_bps_floor_yuan: 1.,
        cb_market_price_per_100: 99.875,
        maturity_redemption_price_per_100: 100.,
        remaining_maturity_years: 2.,
        unencumbered_liquidation_assets_million_yuan: 99.5,
        total_pari_passu_debt_million_yuan: 100.,
        bankruptcy_legal_and_time_discount_ratio: 0.,
        estimated_delisting_or_default_probability: 0.25,
    };
    let report = evaluate_cb_delisting_and_credit_distress_early_warning(&spec).unwrap();
    assert_eq!(
        report.probability_weighted_expected_payoff_per_100,
        spec.cb_market_price_per_100
    );
    close(report.market_implied_default_probability, 0.25);
    close(
        report.required_daily_rebound_rate_to_reclaim_one_yuan,
        (1. - spec.current_stock_price_yuan) / 19.,
    );
    let flat = evaluate_cb_delisting_and_credit_distress_early_warning(
        &CbDelistingCreditDistressWarningSpec {
            unencumbered_liquidation_assets_million_yuan: 100.,
            cb_market_price_per_100: 100.,
            ..spec
        },
    )
    .unwrap();
    assert_eq!(flat.market_implied_default_probability, 0.);
}

#[test]
fn cb_lottery_listing_profit_requires_a_completed_offering() {
    let spec = CbOnlineLotteryAndUnderwriterStandbySpec {
        total_issue_size_cny: 100_000_000.,
        shareholder_placement_ratio: 0.5,
        online_participating_accounts: 1_000_000.,
        average_subscribed_lots_per_account: 100.,
        household_matrix_account_count: 2,
        expected_listing_clean_price: 110.,
        retail_forfeiture_rate_of_online_pool: 0.6,
        underwriting_fee_rate_of_total_issue: 0.02,
    };
    let aborted = evaluate_cb_online_lottery_and_underwriter_standby(&spec).unwrap();
    let offered = evaluate_cb_online_lottery_and_underwriter_standby(
        &CbOnlineLotteryAndUnderwriterStandbySpec {
            retail_forfeiture_rate_of_online_pool: 0.6_f64.next_down(),
            ..spec
        },
    )
    .unwrap();
    assert!(aborted.is_issuance_aborted_by_30pct_forfeiture);
    assert!(!offered.is_issuance_aborted_by_30pct_forfeiture);
    assert_eq!(
        aborted.household_expected_won_lots,
        offered.household_expected_won_lots
    );
    assert_eq!(aborted.household_expected_listing_profit_cny, 0.);
    assert_eq!(offered.household_expected_listing_profit_cny, 100.);
}

#[test]
fn small_standby_inventory_reconciles_to_total_deal_fees() {
    let spec = CbUnderwriterStandbyCommitmentSpec {
        total_cb_issue_amount_million_yuan: 1000.,
        existing_shareholder_placement_ratio: 0.5,
        public_lottery_forfeiture_rate_of_online_pool: 1e-12,
        direct_institutional_underwriting_shortfall_ratio: 0.,
        underwriting_and_sponsorship_fee_rate: 0.02,
        regulatory_abort_underwriting_cap_ratio: 0.3,
        expected_listing_day_vwap_price_100: 110.,
        underwriter_inventory_liquidation_slippage_100: 3.,
    };
    let report =
        evaluate_cb_underwriter_standby_commitment_and_forfeiture_absorption(&spec).unwrap();
    close(
        report.fee_cushion_per_100_standby_par
            * report.underwriter_standby_par_inventory_million_yuan
            / 100.,
        report.gross_underwriting_fee_revenue_million_yuan,
    );
    assert_eq!(report.underwriter_fee_adjusted_breakeven_price_100, 0.);
}

fn hkex(scale: f64, current: f64) -> CbHkexChapter28CrossBorderConvertibleSpec {
    CbHkexChapter28CrossBorderConvertibleSpec {
        note_par_usd: 1000.,
        contractual_fixed_fx_hkd_per_usd: scale,
        current_spot_fx_hkd_per_usd: current,
        conversion_price_hkd: scale,
        h_share_spot_price_hkd: scale,
        existing_issued_shares_million: 1000.,
        general_mandate_available_ratio: 0.2,
        total_cb_issue_size_million_usd: 220.,
    }
}

fn sblc(
    scale: f64,
    current: f64,
) -> CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec {
    CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec {
        offshore_cb_price_100_usd: 100.,
        underlying_share_spot_local_ccy: scale,
        conversion_price_local_ccy: scale,
        contractual_fixed_fx_local_per_usd: scale,
        current_spot_fx_local_per_usd: current,
        remaining_years: 10.,
        standalone_unenhanced_bond_floor_100_usd: 80.,
        sblc_bank_enhanced_bond_floor_100_usd: 80_f64.next_up(),
        sblc_bank_default_probability_annual: 0.2,
        fx_forward_hedge_cost_annual_rate: 0.,
    }
}

#[test]
fn identical_foreign_currency_scaling_preserves_conversion_and_cash_election() {
    for scale in [1., 1e307, 1e-307] {
        let q = evaluate_cb_hkex_chapter28_cross_border_convertible(&hkex(scale, scale)).unwrap();
        close(q.fixed_fx_conversion_ratio_shares_per_note, 1000.);
        close(q.full_conversion_required_shares_million, 220.);
        close(q.issuer_cash_settlement_liability_million_usd, 20.);
        close(q.mandatory_cash_settlement_share_fraction, 20. / 220.);
        let h = evaluate_cb_cross_currency_offshore_usd_cnh_convertible_fixed_fx_parity_and_sblc(
            &sblc(scale, scale),
        )
        .unwrap();
        close(h.spot_fx_mark_to_market_parity_100_usd, 100.);
        close(h.fixed_fx_conversion_ratio_per_100_usd, 100.);
        close(h.fixed_vs_spot_fx_quanto_basis_100_usd, 0.);
    }
}

#[test]
fn spot_translation_survives_an_underflowing_local_parity() {
    let stock = 1e-300;
    let fixed = 1e200;
    let local = CbHkexChapter28CrossBorderConvertibleSpec {
        h_share_spot_price_hkd: stock,
        ..hkex(fixed, stock)
    };
    let q = evaluate_cb_hkex_chapter28_cross_border_convertible(&local).unwrap();
    assert_eq!(q.unadjusted_fixed_fx_parity_per_100_usd, 0.);
    assert_eq!(q.spot_fx_translated_parity_per_100_usd, 100.);
    assert_eq!(q.fx_translation_basis_per_100_usd, 100.);
    let bank = CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec {
        underlying_share_spot_local_ccy: stock,
        ..sblc(fixed, stock)
    };
    let h = evaluate_cb_cross_currency_offshore_usd_cnh_convertible_fixed_fx_parity_and_sblc(&bank)
        .unwrap();
    assert_eq!(h.spot_fx_mark_to_market_parity_100_usd, 100.);
    assert_eq!(h.cross_currency_conversion_premium_rate, 0.);
}

#[test]
fn fixed_fx_quote_basis_is_the_difference_in_exchange_rates() {
    for fx in [1.5_f64.next_up(), 1.5_f64.next_down()] {
        let q = evaluate_cb_hkex_chapter28_cross_border_convertible(&hkex(1.5, fx)).unwrap();
        let h = evaluate_cb_cross_currency_offshore_usd_cnh_convertible_fixed_fx_parity_and_sblc(
            &sblc(1.5, fx),
        )
        .unwrap();
        let expected = 100. * (1.5 - fx) / fx;
        close(q.fx_translation_basis_per_100_usd, expected);
        close(h.fixed_vs_spot_fx_quanto_basis_100_usd, expected);
    }
}

#[test]
fn sblc_uplift_uses_the_surviving_credit_spread() {
    let h = evaluate_cb_cross_currency_offshore_usd_cnh_convertible_fixed_fx_parity_and_sblc(
        &sblc(1., 1.),
    )
    .unwrap();
    close(
        h.sblc_credit_enhancement_uplift_100_usd,
        (80_f64.next_up() - 80.) * (-2_f64).exp(),
    );
}

#[test]
fn dual_listed_parities_are_price_unit_invariant() {
    for p in [1., 1e307, 1e-310] {
        let s = CbAhCrossMarketRelativeValueSpec {
            a_share_spot_cny: p,
            h_share_spot_hkd: p,
            hkd_to_cny_spot_fx: 1.,
            hkd_to_cny_annual_fx_hedging_cost_rate: 0.,
            holding_horizon_years: 1.,
            onshore_cb_clean_price_100_cny: 100.,
            onshore_conversion_price_cny: p,
            onshore_bond_floor_100_cny: 90.,
            offshore_cb_clean_price_100_hkd: 100.,
            offshore_conversion_price_hkd: p,
            offshore_bond_floor_100_hkd: 90.,
            cross_border_borrow_and_friction_cost_100: 0.,
        };
        let r = evaluate_cb_ah_cross_market_relative_value(&s).unwrap();
        let other = evaluate_cb_cross_market_ah_relative_value_and_carry_edge(
            &CbCrossMarketAhRelativeValueSpec {
                a_share_price_rmb: p,
                h_share_price_hkd: p,
                hkd_to_rmb_spot_rate: 1.,
                onshore_cb_price_per_100: 100.,
                onshore_cb_conversion_price_rmb: p,
                onshore_cb_ytm_rate: 0.01,
                offshore_cb_price_per_100: 100.,
                offshore_cb_conversion_price_hkd: p,
                offshore_cb_ytm_rate: 0.01,
                fx_hedging_annual_cost_rate: 0.,
                offshore_short_stock_borrow_fee_rate: 0.01,
                onshore_short_stock_borrow_fee_rate: 0.01,
            },
        )
        .unwrap();
        for v in [
            r.onshore_conversion_parity_100,
            r.offshore_conversion_parity_100,
            other.ah_premium_index_100,
            other.onshore_cb_parity_100,
            other.offshore_cb_parity_100,
        ] {
            close(v, 100.);
        }
        assert_eq!(other.composite_offshore_relative_value_edge_score, 0.);
    }
}

#[test]
fn listing_and_unlock_valuations_are_invariant_to_share_denomination() {
    for p in [1., 1e307, 1e-310] {
        let ipo =
            evaluate_cb_ipo_subscription_and_placement_safety_buffer(&CbIpoSubscriptionSpec {
                venue: Venue::Sse,
                issue_par_amount: 1000000.,
                shareholder_placement_ratio: 0.5,
                online_total_subscription_par: 1000000.,
                per_account_subscription_par: 10000.,
                record_date_spot: p,
                initial_conversion_price: p,
                expected_listing_premium_rate: 0.,
                total_common_shares: 1000.,
                investor_shares: 0.,
                sse_exact_carry_cutoff: 0.5,
                round_trip_cost_rate: 0.,
            })
            .unwrap();
        close(ipo.initial_parity_100, 100.);
        let quote =
            evaluate_cb_listing_day_pricing_and_flipper_pressure(&CbListingDayPricingSpec {
                issue_size_rmb: 1000000.,
                shareholder_placement_share: 0.5,
                locked_controlling_shareholder_share: 0.,
                unrestricted_shareholder_day1_flip_rate: 0.,
                online_lottery_day1_flip_rate: 0.,
                listing_morning_spot: p,
                initial_conversion_price: p,
                pure_bond_floor_100: 90.,
                peer_benchmark_conversion_premium_rate: 0.,
                peer_benchmark_bond_floor_premium_rate: 0.,
                parity_valuation_weight: 1.,
                day1_institutional_absorption_demand_rmb: 1000000.,
                flipper_supply_discount_elasticity: 0.2,
            })
            .unwrap();
        close(quote.listing_parity_100, 100.);
        let unlock =
            evaluate_cb_sub_new_listing_and_unlock_convergence(&CbSubNewListingConsolidationSpec {
                spot_price: p,
                conversion_price: p,
                cb_clean_price_100: 100.,
                trading_days_to_conversion_open: 126,
                cumulative_post_ipo_turnover_rate: 0.,
                retail_initial_allotment_fraction: 0.1,
                stock_borrow_annual_rate: 0.,
                funding_annual_rate: 0.,
                expected_dividend_yield_annual: 0.,
                equity_volatility_annual: 0.3,
            })
            .unwrap();
        close(unlock.conversion_parity_100, 100.);
        close(
            unlock.unhedged_lockup_atm_put_protection_cost_100,
            100. * ql_math::erf(0.075),
        );
    }
}

#[test]
fn record_date_entitlement_is_separate_from_bonus_and_tax() {
    for (cash, bonus) in [(1e-20, 0.), (1e-20, 0.3), (0., 1e-20)] {
        let q = evaluate_cb_conversion_shares_t1_listing_calendar_and_holiday_ex_dividend_trap(
            &CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapSpec {
                cum_dividend_stock_price_yuan: 10.,
                cum_dividend_conversion_price_yuan: 10.,
                cash_dividend_per_share_yuan: cash,
                bonus_and_transfer_shares_per_share: bonus,
                dividend_withholding_tax_rate: 0.2,
                calendar_days_between_t_and_t1_listing: 3,
                daily_stock_volatility: 0.02,
                t1_execution_slippage_ratio: 0.,
                risk_aversion_gap_penalty_coeff: 0.,
            },
        )
        .unwrap();
        // Equal cum prices give exactly par on conversion at the adjusted terms.
        close(q.convert_on_ex_date_t_plus_1_proceeds_100, 100.);
        close(
            q.t_minus_1_vs_ex_date_tax_and_rounding_spread_100,
            10. * cash * 0.2,
        );
        close(
            q.record_date_t_conversion_dividend_trap_loss_100,
            (10. * cash + 100. * bonus) / (1. + bonus),
        );
    }
}

#[test]
fn maturity_sale_decision_keeps_the_accrued_cash_and_funding_residual() {
    let p = 107.995_561_826_226_32;
    let q = evaluate_cb_maturity_principal_and_final_coupon_t_minus_3_delisting_settlement(
        &CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementSpec {
            gross_maturity_redemption_price_per_100: 110.,
            final_year_stated_coupon_per_100: 2.,
            last_trading_day_clean_quote_per_100: p - 1.,
            last_trading_day_accrued_interest_per_100: 1.,
            stock_price_on_last_trading_day_yuan: 1.,
            conversion_price_yuan: 500.,
            stock_annual_volatility: 0.1,
            conversion_only_window_trading_days: 1,
            csdc_cash_settlement_lag_calendar_days: 3,
            annual_money_market_funding_rate: 0.005,
            is_taxed_on_full_redemption_premium_above_par: true,
        },
    )
    .unwrap();
    // The call is immaterial. Retail receives 108 after tax and funds the dirty price.
    let cash_difference = (p - 108.) + q.institutional_funding_lag_cost_per_100;
    assert!(cash_difference > 0.);
    assert!(q.should_retail_exit_before_t_minus_3_trading_stop);
    close(
        q.retail_sell_on_last_trading_day_advantage_per_100,
        cash_difference,
    );
}

#[test]
fn fx_points_survive_a_carry_hedge_even_when_the_rounded_funding_cost_is_unchanged() {
    for points in [-1e-20, 1e-20] {
        let r = evaluate_cb_cross_border_qfii_connect_arbitrage(
            &CbCrossBorderQfiiConnectArbitrageSpec {
                cb_dirty_price_per_100: 100.,
                cb_coupon_rate_annual: 0.125,
                equity_delta_ratio: 0.,
                underlying_stock_dividend_yield: 0.,
                offshore_usd_funding_rate: 0.125,
                usd_cnh_fx_swap_points_annual_rate: points,
                offshore_trs_short_borrow_spread_rate: 0.,
                is_qfii_bond_tax_exempt_window_active: true,
                expected_annual_gamma_scalping_yield: 0.,
            },
        )
        .unwrap();
        close(r.fx_swap_funding_advantage_bps, -10_000. * points);
        close(r.net_hedged_carry_before_gamma_rate, -points);
        assert_eq!(r.is_cross_border_arb_positive_carry, points < 0.);
    }
}

#[test]
fn funded_trs_and_cash_portfolio_strip_the_common_holding_return() {
    let r = evaluate_cb_qfii_rqfii_total_return_swap_cross_border_margin_and_withholding_basis(
        &CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisSpec {
            target_cb_notional_million_yuan: 1000.,
            expected_annual_cb_total_return_rate: 0.1,
            annual_cb_coupon_yield_rate: 0.,
            qfii_effective_coupon_tax_rate: 0.,
            qfii_custody_and_fx_hedge_drag_rate: 0.,
            trs_initial_margin_ratio: 1.,
            trs_broker_financing_rate_annual: 0.1,
            trs_balance_sheet_quota_fee_rate: 1e-20,
            trs_synthetic_coupon_tax_passthrough_rate: 0.,
        },
    )
    .unwrap();
    close(r.trs_vs_qfii_notional_basis_advantage_bps, -1e-16);
    close(r.trs_capital_efficiency_roe_uplift, -1e-20);
}

#[test]
fn listing_context_checks_maturity_before_deriving_any_scenario() {
    let contract = common::dynamics_resolve(common::dynamics_spec(365));
    let market = common::dynamics_market(101., 0.2, 0.02, 0.01);
    let ctx = CbAnalyticsContext {
        contract: &contract,
        market: &market,
        valuation_report: None,
        market_dirty_price_per_100: Some(110.),
    };
    let checked = |c: &CbAnalyticsContext<'_>| {
        [
            CbCrossMarketCustodyTransferAndDualCodeSubscriptionSpec::try_from_context(
                c, 100., 20., 2, 0.5, 0.03, 20., 2., 50.,
            )
            .is_ok(),
            CbPreConversionLockupArbitrageSpec::try_from_context(
                c, 90., 0.05, 0.5, 0.02, 0.1, 0., 0.,
            )
            .is_ok(),
            CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapSpec::try_from_context(
                c, 0.3, 0., 0.2, 3, 0., 0.1,
            )
            .is_ok(),
            CbHkexChapter28CrossBorderConvertibleSpec::try_from_context(
                c, 7.8, 7.8, 1000., 0.1, 100.,
            )
            .is_ok(),
            CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingSpec::try_from_context(
                c, 0.5, 0.04, 0.1, 0.01, 0.01, 0.05, 0.01, 0.01, 0.2, 0.01,
            )
            .is_ok(),
            CbDelistingCreditDistressWarningSpec::try_from_context(
                c, 0, 1., 110., 600., 1000., 0.1, 0.2,
            )
            .is_ok(),
            CbNineMeasuresDelistingAndNeeqTransferSpec::try_from_context(
                c, false, 0.01, 0.3, 0.5, 0.1, 3., 0.1,
            )
            .is_ok(),
            CbCrossListingBseAndNneeqTransferBoardConvertibleValuationSpec::try_from_context(
                c, 0.1, 0.2, 1.1, 0.05, 300., 500.,
            )
            .is_ok(),
            CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementSpec::try_from_context(
                c, 110., 3., 3, 3, 0.03, true,
            )
            .is_ok(),
        ]
    };
    assert_eq!(checked(&ctx), [true; 9]);
    let mut stale = contract.clone();
    stale.valuation_date = stale.spec.spec.maturity_date.add_days(1);
    let after = CbAnalyticsContext {
        contract: &stale,
        ..ctx
    };
    assert!(after.validate().is_err());
    assert_eq!(checked(&after), [false; 9]);
}

#[test]
fn ipo_account_cap_cannot_allocate_more_than_demand_or_online_supply() {
    for (demand, expected) in [(2_000., 2_000.), (20_000., 5_000.), (200_000., 2_500.)] {
        let q = evaluate_cb_ipo_subscription_and_placement_safety_buffer(&CbIpoSubscriptionSpec {
            venue: Venue::Sse,
            issue_par_amount: 10_000.,
            shareholder_placement_ratio: 0.5,
            online_total_subscription_par: demand,
            per_account_subscription_par: 100_000.,
            record_date_spot: 10.,
            initial_conversion_price: 10.,
            expected_listing_premium_rate: 0.1,
            total_common_shares: 1_000.,
            investor_shares: 0.,
            sse_exact_carry_cutoff: 0.5,
            round_trip_cost_rate: 0.,
        })
        .unwrap();
        assert_eq!(q.expected_winning_par_per_account, expected);
    }
}

#[test]
fn standby_inventory_and_shareholder_allotment_cannot_exceed_the_issue() {
    let spec = CbUnderwriterStandbyCommitmentSpec {
        total_cb_issue_amount_million_yuan: 1000.,
        existing_shareholder_placement_ratio: 0.75,
        public_lottery_forfeiture_rate_of_online_pool: 0.5,
        direct_institutional_underwriting_shortfall_ratio: 0.125,
        underwriting_and_sponsorship_fee_rate: 0.02,
        regulatory_abort_underwriting_cap_ratio: 0.3,
        expected_listing_day_vwap_price_100: 110.,
        underwriter_inventory_liquidation_slippage_100: 3.,
    };
    let q = evaluate_cb_underwriter_standby_commitment_and_forfeiture_absorption(&spec).unwrap();
    let tie = CbUnderwriterStandbyCommitmentSpec {
        existing_shareholder_placement_ratio: 0.8,
        direct_institutional_underwriting_shortfall_ratio: 0.1,
        ..spec
    };
    assert!(evaluate_cb_underwriter_standby_commitment_and_forfeiture_absorption(&tie).is_ok());
    assert_eq!(q.underwriter_standby_par_inventory_million_yuan, 250.);
    let invalid = evaluate_cb_underwriter_standby_commitment_and_forfeiture_absorption(
        &CbUnderwriterStandbyCommitmentSpec {
            direct_institutional_underwriting_shortfall_ratio: 0.125_f64.next_up(),
            ..spec
        },
    );
    assert!(matches!(invalid, Err(CcbError::InvalidMarketData(_))));
}

#[test]
fn lottery_notional_stays_within_the_total_valid_online_book() {
    for demand in [1., 10.] {
        let q = evaluate_cb_online_lottery_and_underwriter_standby(
            &CbOnlineLotteryAndUnderwriterStandbySpec {
                total_issue_size_cny: 10_000.,
                shareholder_placement_ratio: 0.5,
                online_participating_accounts: 1.,
                average_subscribed_lots_per_account: demand,
                household_matrix_account_count: 1,
                expected_listing_clean_price: 110.,
                retail_forfeiture_rate_of_online_pool: 0.,
                underwriting_fee_rate_of_total_issue: 0.02,
            },
        )
        .unwrap();
        assert_eq!(q.household_expected_won_lots, demand.min(5.));
        assert_eq!(
            q.household_expected_listing_profit_cny,
            demand.min(5.) * 100.
        );
    }
}
