use ccb::*;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-13 * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn treasury_delivery_preserves_issued_and_outstanding_share_reconciliations() {
    let base = CbListedCompanyTreasuryShareDedicatedAccountConversionSourceSpec {
        pre_conversion_total_issued_shares_million: 1000.,
        dedicated_repurchase_treasury_shares_million: 60.,
        average_treasury_repurchase_cost_per_share_yuan: 8.,
        converted_cb_par_million_yuan: 400.,
        conversion_price_yuan: 10.,
        derecognized_cb_carrying_value_per_100: 105.,
        controlling_shareholder_shares_million: 300.,
        annual_net_profit_attributable_million_yuan: 1000.,
        months_elapsed_since_repurchase_completion: 30,
    };
    for required in [40., 60., 80.] {
        let spec = CbListedCompanyTreasuryShareDedicatedAccountConversionSourceSpec {
            converted_cb_par_million_yuan: required * 10.,
            ..base
        };
        let r =
            evaluate_cb_listed_company_treasury_share_dedicated_account_conversion_source(&spec)
                .unwrap();
        let issued = r.post_conversion_total_issued_shares_million;
        let held = r.remaining_unconverted_treasury_shares_million;
        let delivered = r.treasury_shares_delivered_million;
        let minted = r.newly_minted_shares_issued_million;
        let pure = 1000. + required;
        let outstanding = 940. + required;
        assert_eq!(minted + delivered, required);
        assert_eq!(delivered + held, 60.);
        assert_eq!(issued, 1000. + minted);
        assert_eq!(issued - held, outstanding);
        assert_eq!(r.pure_new_issuance_counterfactual_shares_million, pure);
        close(r.eps_with_treasury_share_source_yuan, 1000. / outstanding);
        close(r.eps_under_pure_new_issuance_yuan, 1000. / pure);
        close(
            r.treasury_source_eps_accretion_bps,
            10000. * 60. / outstanding,
        );
        close(
            r.controller_voting_stake_preservation_bps,
            10000. * (300. / outstanding - 300. / pure),
        );
        close(
            r.capital_reserve_share_premium_adjustment_million_yuan + 8. * delivered + minted,
            required * 10.5,
        );
        assert_eq!(
            r.faces_36month_mandatory_treasury_cancellation_cliff,
            held > 0.
        );
        let cancellation = evaluate_cb_share_buyback_cancellation_vs_treasury_conversion(
            &CbShareBuybackTreasuryConversionSpec {
                pre_buyback_total_shares_million: 1000.,
                buyback_shares_million: 60.,
                buyback_execution_price_per_share: 8.,
                stock_spot_price: 10.,
                current_conversion_price: 10.,
                cb_outstanding_principal_million_cny: required * 10.,
                maturity_redemption_dirty_price_100: 105.,
            },
        )
        .unwrap();
        assert_eq!(
            cancellation.post_conversion_total_shares_under_treasury_plan_million,
            issued
        );
        close(
            cancellation.post_conversion_total_shares_under_cancellation_million
                - cancellation.full_conversion_new_shares_under_cancellation_million,
            940.,
        );
    }
}

#[test]
fn ex_rights_quotes_keep_half_fen_and_neighbors() {
    let base = CbAntiDilutionClauseEventSpec {
        cum_rights_spot_price: 2.01,
        initial_conversion_price: 2.01,
        cash_dividend_per_share: 0.,
        bonus_or_split_share_rate: 1.,
        new_share_issuance_rate: 0.,
        new_share_issue_price: 0.,
        stock_par_floor_price: 1.,
    };
    for (p, quote) in [
        (2.01_f64.next_down(), 1.),
        (2.01, 1.01),
        (2.01_f64.next_up(), 1.01),
    ] {
        let r = evaluate_cb_corporate_action_conversion_price_adjustment(
            &CbAntiDilutionClauseEventSpec {
                initial_conversion_price: p,
                ..base
            },
        )
        .unwrap();
        assert_eq!(r.rounded_adjusted_conversion_price, quote);
        assert_eq!(r.structural_dividend_parity_jump_100, 0.);
        let split = evaluate_cb_stock_dividend_bonus_share_and_capital_reserve_transfer_rounding(
            &CbStockDividendBonusShareAndCapitalReserveTransferRoundingSpec {
                pre_ex_conversion_price_yuan: p,
                cum_rights_stock_close_price_yuan: p,
                cash_dividend_per_share_yuan: 0.,
                bonus_shares_per_ten_shares: 3.,
                capital_reserve_transfer_shares_per_ten_shares: 7.,
                short_term_holder_dividend_tax_rate: 0.20,
            },
        )
        .unwrap();
        assert_eq!(
            split.prospectus_rounded_post_ex_conversion_price_yuan,
            quote
        );
        assert_eq!(split.quoted_ex_rights_stock_reference_price_yuan, quote);
    }
    let below =
        evaluate_cb_corporate_action_conversion_price_adjustment(&CbAntiDilutionClauseEventSpec {
            cash_dividend_per_share: 1e-300,
            ..base
        })
        .unwrap();
    assert_eq!(below.rounded_adjusted_conversion_price, 1.0);
    for (bonus, issue) in [(1., 0.), (0., 2.)] {
        let r = evaluate_cb_corporate_action_conversion_price_adjustment(
            &CbAntiDilutionClauseEventSpec {
                cum_rights_spot_price: f64::MAX,
                initial_conversion_price: f64::MAX,
                bonus_or_split_share_rate: bonus,
                new_share_issuance_rate: issue,
                new_share_issue_price: f64::MAX,
                ..base
            },
        )
        .unwrap();
        assert_eq!(r.cum_rights_parity_100, 100.);
        assert_eq!(r.ex_rights_parity_rounded_100, 100.);
        assert_eq!(r.total_ex_rights_parity_jump_bps, 0.);
    }
}

#[test]
fn passive_dividend_shift_preserves_tiny_distributions_and_lock_boundary() {
    let r = evaluate_cb_bps_floor_lock_and_dividend_passive_reset_bypass(
        &CbBpsFloorLockAndDividendBypassSpec {
            stock_spot_price: 1e-8,
            avg_20d_stock_price: 20.,
            avg_1d_stock_price: 18.,
            audited_book_value_per_share_bps: 22.,
            par_value_per_share: 1.,
            current_conversion_price: 22_f64.next_up(),
            upcoming_cash_dividend_per_share: 0.,
            requires_strict_bps_floor_on_active_reset: true,
        },
    )
    .unwrap();
    assert!(!r.is_active_reset_locked_by_bps_floor);
    assert_eq!(r.passive_vs_pre_event_parity_change_100, 0.);
    for s in [8., 10., 12.] {
        let r = evaluate_cb_cash_dividend_vs_bonus_split_parity_and_trigger_asymmetry(
            &CbDividendVsBonusSplitAsymmetrySpec {
                pre_ex_stock_price_yuan: s,
                pre_ex_conversion_price_yuan: 10.,
                pre_ex_audited_bps_yuan: 8.,
                cash_dividend_per_share_yuan: 1e-16,
                bonus_and_transfer_shares_per_share: 0.2,
                soft_call_trigger_ratio: 1.25,
                conditional_put_trigger_ratio: 0.65,
            },
        )
        .unwrap();
        assert_eq!(r.does_cash_dividend_boost_itm_parity, s > 10.);
        close(r.parity_passive_shift_100 * 1e16, s - 10.);
    }
}

#[test]
fn dividend_resets_round_at_each_ex_date_and_carry_only_below_threshold() {
    for (dividend, expected) in [
        (0.005_f64.next_down(), 10.),
        (0.005, 10.),
        (0.005_f64.next_up(), 9.99),
    ] {
        let r = evaluate_cb_interim_dividend_frequency_increase_and_cumulative_reset_velocity(
            &CbInterimDividendFrequencyIncreaseAndCumulativeResetVelocitySpec {
                face_value: 100.,
                stock_price: 8.,
                initial_conversion_price: 10.,
                audited_bps_per_share: 9.9,
                scheduled_sub_dividends_per_share: vec![dividend],
                ex_dividend_timing_fractions_of_year: vec![0.5],
                conversion_price_floor: 1.,
            },
        )
        .unwrap();
        assert_eq!(r.single_annual_lump_sum_conversion_price, expected);
        assert_eq!(r.multi_frequency_final_conversion_price, expected);
        close(
            r.time_weighted_average_conversion_price,
            (10. + expected) / 2.,
        );
    }
    for (bonus, threshold, boundary) in [(0.0, 0.01, 0.1_f64), (0.001, 0.005, 0.04005)] {
        for cash in [boundary.next_down(), boundary, boundary.next_up()] {
            let r = evaluate_cb_anti_dilution_rounding_cumulative_drift_and_carryover(
                &CbAntiDilutionRoundingCumulativeDriftAndCarryoverSpec {
                    initial_conversion_price_yuan: 10.,
                    pre_ex_date_stock_price_yuan: 12.,
                    pre_ex_date_cb_dirty_price_yuan: 115.,
                    cash_dividend_per_share_yuan: cash,
                    bonus_and_transfer_shares_per_share: bonus,
                    prior_carried_over_unadjusted_deduction_yuan: 0.,
                    minimum_adjustment_threshold_fraction: threshold,
                    remaining_dividend_cycles_to_maturity: 5,
                    round_trip_arbitrage_cost_bps: 8.,
                },
            )
            .unwrap();
            assert_eq!(r.adjustment_deferred_by_threshold, cash < boundary);
            close(
                r.newly_carried_over_deduction_yuan,
                if cash < boundary {
                    (cash + 10. * bonus) / (1. + bonus)
                } else {
                    0.
                },
            );
        }
    }
}

#[test]
fn vesting_threshold_counts_only_an_executable_reduction() {
    for price in [1.005, 1.01_f64.next_down(), 1.01] {
        let r = evaluate_cb_equity_incentive_vesting_anti_dilution_and_reset_timing_conflict(
            &CbEquityIncentiveVestingAntiDilutionAndResetTimingConflictSpec {
                current_conversion_price_yuan: price,
                current_stock_spot_price_yuan: 25.,
                pre_vesting_total_shares_million: 1000.,
                current_tranche_vested_shares_million: 100.,
                prior_carried_forward_unadjusted_shares_million: 0.,
                incentive_grant_or_exercise_price_yuan: 0.60,
                outstanding_cb_par_million_yuan: 1000.,
                forecast_annual_net_profit_million_yuan: 1500.,
                management_kpi_min_diluted_eps_yuan: 1.,
            },
        )
        .unwrap();
        assert_eq!(r.triggers_immediate_one_cent_adjustment, price >= 1.01);
        assert_eq!(
            r.next_carried_forward_shares_million,
            if price >= 1.01 { 0. } else { 100. }
        );
    }
}

#[test]
fn signed_cancellations_honor_decimal_minimum_steps_and_waivers() {
    use ccb::evaluate_cb_treasury_stock_repurchase_cancellation_passive_reset_vs_board_exemption_game as cancellation;
    for (paid, minimum, expected) in [
        (9.955, 0.01, 10.01),
        (9.955_f64.next_up(), 0.01, 10.),
        (9.955, 0.01_f64.next_up(), 10.),
        (10.045_f64.next_up(), 0.01, 9.99),
    ] {
        let r = evaluate_cb_share_buyback_cancellation_conversion_price_reset_and_put_avoidance(
            &CbShareBuybackCancellationConversionPriceResetAndPutAvoidanceSpec {
                pre_buyback_total_shares_million: 1000.,
                repurchased_shares_million: 100.,
                repurchase_execution_vwap_yuan: paid,
                current_stock_price_yuan: 6.8,
                pre_buyback_conversion_price_yuan: 10.,
                retain_as_treasury_without_cancellation: false,
                prospectus_min_adjustment_threshold_yuan: minimum,
                put_trigger_ratio_of_conversion_price: 0.70,
                buyback_daily_adv_participation_ratio: 0.25,
                buyback_price_support_elasticity: 0.2,
            },
        )
        .unwrap();
        assert_eq!(r.effective_post_buyback_conversion_price_yuan, expected);
        for waive in [true, false] {
            let r = cancellation(
                &CbTreasuryStockRepurchaseCancellationPassiveResetVsBoardExemptionGameSpec {
                    pre_cancellation_total_shares_million: 1000.,
                    cancelled_repurchased_shares_million: 100.,
                    average_repurchase_execution_price_yuan: paid,
                    pre_cancellation_conversion_price_yuan: 10.,
                    current_stock_spot_price_yuan: 12.,
                    current_cb_dirty_price_per_100: 120.,
                    prospectus_minimum_adjustment_step_yuan: minimum,
                    board_waives_adverse_upward_adjustment: waive,
                    cb_option_delta_to_parity: 0.5,
                },
            )
            .unwrap();
            assert_eq!(r.is_deferred_by_minimum_step_threshold, expected == 10.);
            assert_eq!(
                r.effective_post_cancellation_conversion_price_yuan,
                if waive { expected.min(10.) } else { expected }
            );
        }
    }
}

#[test]
fn additional_put_uses_a_strict_net_spread_but_gross_issuer_funding() {
    let spec = CbAdditionalPutFundraisingChangeSpec {
        secondary_market_dirty_price_per_100: 100.,
        current_year_accrued_interest_per_100: 1e-15,
        untouched_fallback_price_if_cancelled_per_100: 90.,
        interest_withholding_tax_rate: 0.2,
        outstanding_cb_par_million_yuan: 2000.,
        estimated_put_election_participation_rate: 0.8,
        issuer_max_acceptable_put_outflow_million_yuan: 2000.,
        holding_period_calendar_days: 20,
    };
    let r = evaluate_cb_additional_put_fundraising_change_arbitrage(&spec).unwrap();
    assert!(r.is_additional_put_in_the_money);
    close(r.unconditional_put_spread_per_100 * 1e15, 0.8);
    close(r.projected_total_put_cash_demand_million_yuan, 1600.);
    for dirty in [100.08_f64.next_down(), 100.08, 100.08_f64.next_up()] {
        let r = evaluate_cb_additional_put_fundraising_change_arbitrage(
            &CbAdditionalPutFundraisingChangeSpec {
                secondary_market_dirty_price_per_100: dirty,
                current_year_accrued_interest_per_100: 0.1,
                ..spec
            },
        )
        .unwrap();
        assert_eq!(r.is_additional_put_in_the_money, dirty < 100.08);
        close(
            r.projected_total_put_cash_demand_million_yuan,
            if dirty < 100.08 { 1601.6 } else { 0. },
        );
        assert_eq!(r.unconditional_put_spread_per_100 == 0., dirty == 100.08);
    }
    let r = evaluate_cb_fund_change_of_use_additional_put_and_sweetener_arbitrage(
        &CbFundChangeOfUseAdditionalPutAndSweetenerArbitrageSpec {
            pre_event_cb_dirty_price_yuan: 100.,
            proposal_withdrawn_fallback_price_yuan: 90.,
            additional_put_base_principal_yuan: 100.,
            additional_put_accrued_interest_yuan: 1e-15,
            investor_coupon_tax_rate: 0.2,
            companion_reset_sweetener_cb_price_yuan: 90.,
            proposal_withdrawal_or_veto_probability: 0.,
            companion_reset_adoption_probability: 1.,
            declaration_to_payout_funding_rate: 0.,
            total_settlement_cycle_days: 20,
        },
    )
    .unwrap();
    assert!(r.profitable_risk_arbitrage_entry);
    close(r.direct_put_execution_net_profit_yuan * 1e15, 0.8);
    close(
        r.expected_annualized_arbitrage_return * 1e15,
        0.8 / 100. * 365. / 20.,
    );
}

#[test]
fn additional_put_records_coupon_tax_even_when_the_quoted_amounts_round_to_par() {
    let s = CbAdditionalPutEventSpec {
        outstanding_par_rmb: 50_000_000.,
        changed_proceeds_rmb: 1.,
        total_raised_proceeds_rmb: 1.,
        current_clean_price_100: 100.,
        accrued_interest_100: 1e-15,
        additional_put_clean_price_100: 100.,
        put_interest_tax_rate: 0.20,
        current_spot_price: 8.,
        current_conversion_price: 10.,
        statutory_reset_floor_price: 8.,
        post_reset_valuation_premium_rate: 0.,
        cb_daily_volatility: 2e-18,
        settlement_horizon_days: 1,
        transaction_and_financing_cost_bps: 0.,
    };
    let r = evaluate_cb_additional_put_capex_change_event(&s).unwrap();
    close(r.net_put_arbitrage_spread_100 * 1e15, -0.2);
    close(r.rational_put_exercise_probability, 0.15865525393145707);
    close(
        r.expected_unhedged_put_outflow_rmb,
        50_000_000. * 0.15865525393145707,
    );
    assert!(
        evaluate_cb_additional_put_capex_change_event(&CbAdditionalPutEventSpec {
            changed_proceeds_rmb: 1_f64.next_up(),
            ..s
        })
        .is_err()
    );
}

#[test]
fn spent_and_diverted_escrow_cash_cannot_also_cover_a_deposit() {
    for (spent, loan, deposit, valid) in [
        (100., 500., 100., true),
        (700., 0., 0., true),
        (700_f64.next_up(), 0., 0., false),
        (1e-300, 700., 0., false),
        (700., 1e-300, 0., false),
        (0., 700., 1e-300, false),
        (100., 500., 100_f64.next_up(), false),
    ] {
        let r = evaluate_cb_raised_fund_escrow_burn_rate_and_solvency(
            &CbRaisedFundEscrowBurnRateSpec {
                net_cb_proceeds_raised_million_yuan: 1000.,
                working_capital_replenishment_share: 0.3,
                cumulative_capex_disbursed_million_yuan: spent,
                temporary_working_capital_loan_from_escrow_million_yuan: loan,
                structured_deposit_cash_management_million_yuan: deposit,
                structured_deposit_annual_yield: 0.05,
                outstanding_cb_par_million_yuan: 500.,
                scheduled_project_completion_ratio: 0.8,
            },
        );
        if valid {
            let r = r.unwrap();
            close(
                r.immediately_recoverable_escrow_cash_million_yuan + loan + spent,
                700.,
            );
            assert!(r.realized_capex_completion_ratio <= 1.);
        } else {
            assert!(matches!(r, Err(CcbError::InvalidSpec(_))));
        }
    }
}

#[test]
fn refinancing_counts_even_small_remaining_balances_at_the_cap() {
    for old in [0., 1., 1e-10, 1e-100, f64::from_bits(1)] {
        let r =
            evaluate_cb_refinancing_rollover_and_quota_bridge(&CbRefinancingRolloverBridgeSpec {
                issuer_net_assets_billion_yuan: 100.,
                existing_non_cb_bond_balance_billion_yuan: 30.,
                old_cb_remaining_balance_billion_yuan: old,
                planned_new_cb_issuance_billion_yuan: 20.,
                regulatory_bond_to_net_asset_cap: 0.5,
                prior_proceeds_utilization_ratio: 0.8,
                old_cb_conversion_premium_rate: 0.30,
                new_cb_expected_listing_premium_rate: 0.10,
                new_cb_pure_bond_floor_yuan: 90.,
            })
            .unwrap();
        // 50 + old (1 - x) <= 0.5 (100 + old x).
        close(
            r.minimum_old_cb_conversion_fraction_for_quota,
            if old == 0. { 0. } else { 2. / 3. },
        );
    }
}

#[test]
fn earnout_cancellation_caps_each_shortfall_and_preserves_survival() {
    let base = TargetedMergerCbSpec {
        spot_price: 12.,
        benchmark_20d_avg_stock_price: 10.,
        contracted_conversion_price: 8.,
        pure_bond_floor_100: 90.,
        maturity_years: 3.,
        lockup_years: 1.,
        stock_volatility: 0.30,
        risk_free_rate: 0.02,
        dividend_yield: 0.01,
        committed_cumulative_net_profit_cny: 1.,
        expected_realized_net_profit_cny: 1.,
        net_profit_standard_deviation_cny: 1.,
        earnout_compensation_multiplier: 5.,
    };
    // At the commitment, the fraction equals the integral of Phi(-u/s)
    // over [0,1] with s = multiplier times relative standard deviation.
    for (s, m, expected) in [
        (1., 5., 0.46023822269078096),
        (1e12, 5., 0.4999999999999601),
        (1_f64.next_down(), 1., 0.31562680981374636),
        (1., 1., 0.31562680981374636),
        (1_f64.next_up(), 1., 0.31562680981374636),
        (1e-14, 1., 3.989422804014327e-15),
    ] {
        let r = evaluate_targeted_merger_cb_and_earnout_clawback(&TargetedMergerCbSpec {
            net_profit_standard_deviation_cny: s,
            earnout_compensation_multiplier: m,
            ..base
        })
        .unwrap();
        assert!(r.satisfies_statutory_pricing_floor);
        assert_eq!(r.earnout_shortfall_probability, 0.5);
        assert!(r.expected_cb_cancellation_clawback_fraction <= 0.5);
        close(
            r.expected_profit_shortfall_cny / s,
            1. / std::f64::consts::TAU.sqrt(),
        );
        assert!((r.expected_cb_cancellation_clawback_fraction / expected - 1.).abs() < 3e-15);
        close(
            r.net_targeted_cb_fair_value_100 + r.earnout_clawback_haircut_100,
            r.pre_clawback_fair_value_100,
        );
    }
    for (profit, m, survivor) in [
        (0.8, 1., 0.8),
        (0.1, 5., 0.),
        (1e-20, 1., 1e-20),
        (0.3, 0., 1.),
    ] {
        let r = evaluate_targeted_merger_cb_and_earnout_clawback(&TargetedMergerCbSpec {
            contracted_conversion_price: 8_f64.next_down(),
            net_profit_standard_deviation_cny: 1e-200,
            expected_realized_net_profit_cny: profit,
            earnout_compensation_multiplier: m,
            ..base
        })
        .unwrap();
        assert!(!r.satisfies_statutory_pricing_floor);
        assert!(
            (r.net_targeted_cb_fair_value_100 / r.pre_clawback_fair_value_100 - survivor).abs()
                <= 1e-14 * survivor
        );
    }
}

#[test]
fn merger_prices_keep_approval_and_termination_entitlements_separate() {
    let r = evaluate_cb_merger_acq_major_asset_restructuring_put_and_conversion(
        &CbMergerAcqMajorAssetRestructuringPutAndConversionSpec {
            pre_restructuring_spot_price: 1e307,
            initial_conversion_price: 1e308,
            pre_restructuring_cb_dirty_price: 110.,
            statutory_restructuring_put_price_yuan: 102.,
            restructuring_share_issuance_price: 8e307,
            new_shares_to_existing_equity_ratio: 2.,
            approved_fundamental_rerating_multiple: 1.8,
            terminated_fallback_price_multiple: 0.7,
            csrc_approval_probability: 0.,
            deal_failure_cb_floor_price_yuan: 90.,
            restructuring_review_duration_days: 90,
            annualized_funding_cost_rate: 0.06,
        },
    )
    .unwrap();
    close(r.post_restructuring_conversion_price / 1e307, 26. / 3.);
    close(r.approved_post_deal_conversion_parity, 540. / 26.);
    assert_eq!(r.approved_optimal_cb_exit_value_yuan, 102.);
    assert!(r.restructuring_put_dominates_in_failure_state);
    assert_eq!(r.probability_weighted_expected_cb_value_yuan, 90.);
}

#[test]
fn make_whole_preserves_the_last_increment_below_the_cap() {
    let offer = 20_f64.next_down();
    for maximum in [2., 100.] {
        let r = evaluate_cb_make_whole_fundamental_change_acquisition_conversion_uplift(
            &CbMakeWholeFundamentalChangeAcquisitionConversionUpliftSpec {
                cb_market_price_100: 110.,
                pre_announcement_stock_price: 10.,
                acquisition_offer_stock_price: offer,
                base_conversion_price: 10.,
                remaining_years_to_maturity: 3.,
                original_maturity_years: 6.,
                max_make_whole_additional_shares_per_100: maximum,
                make_whole_cap_stock_price: 20.,
                fundamental_change_put_price_100: 102.,
                deal_completion_probability: 0.75,
                standalone_cb_fair_value_100: 105.,
            },
        )
        .unwrap();
        close(
            r.make_whole_dollar_uplift_100 / (20. - offer),
            (maximum * offer / 20.).min(10.),
        );
        assert!(r.make_whole_uplifted_parity_100 <= 200.);
    }
}

#[test]
fn equal_incremental_eps_never_dilutes_at_any_period_weight() {
    for weight in [0.05, 0.1, 0.3, 1.] {
        for income in [0.5_f64.next_down(), 0.5, 0.5_f64.next_up()] {
            let r = evaluate_cb_if_converted_diluted_eps_and_antidilution_test(
                &CbIfConvertedDilutedEpsAccountingSpec {
                    net_profit_attributable_to_common_billion_yuan: income,
                    weighted_average_common_shares_billion: 5.,
                    outstanding_cb_par_billion_yuan: 2.,
                    conversion_price_yuan: 20.,
                    cb_effective_interest_expense_billion_yuan: 0.01,
                    corporate_income_tax_rate: 0.,
                    period_outstanding_time_weight: weight,
                },
            )
            .unwrap();
            assert_eq!(r.is_cb_dilutive, income > 0.5);
            assert_eq!(r.incremental_cb_eps_yuan, 0.1);
            close(r.after_tax_interest_saved_billion_yuan, 0.01 * weight);
            close(r.incremental_if_converted_shares_billion, 0.1 * weight);
            if income <= 0.5 {
                assert_eq!(r.reported_diluted_eps_yuan, r.basic_eps_yuan);
            }
        }
    }
    let r =
        evaluate_cb_if_converted_diluted_eps_and_roe_threshold(&CbDilutedEpsAndRoeThresholdSpec {
            net_profit_attributable_to_common_million_yuan: 22.1,
            weighted_average_common_shares_million: 100.,
            beginning_net_assets_equity_million_yuan: 2000.,
            outstanding_cb_par_million_yuan: 1000.,
            cb_liability_carrying_amount_million_yuan: 100.,
            cb_effective_interest_rate_annual: 0.13,
            corporate_income_tax_rate: 0.15,
            current_conversion_price_yuan: 20.,
        })
        .unwrap();
    assert_eq!(r.incremental_cb_eps_yuan, r.basic_eps_yuan);
    assert!(r.is_cb_anti_dilutive_under_cas34);
}

#[test]
fn project_earnings_and_share_dilution_retain_small_residuals() {
    for profit in [10_f64.next_down(), 10., 10_f64.next_up()] {
        let r = evaluate_cb_fundraising_project_roic_and_eps_dilution_breakeven(
            &CbFundraisingProjectEpsDilutionSpec {
                cb_issuance_proceeds_million_yuan: 100.,
                conversion_price_rmb: 10.,
                baseline_total_shares_million: 100.,
                baseline_annual_net_profit_million_yuan: 100.,
                projected_project_annual_net_profit_million_yuan: profit,
                annual_after_tax_coupon_interest_million_yuan: 20.,
            },
        )
        .unwrap();
        assert_eq!(r.is_full_conversion_eps_accretive, profit >= 10.);
        assert_eq!(r.eps_accretion_or_dilution_ratio == 0., profit == 10.);
    }
    let active = 0.17_f64.next_down();
    let r = evaluate_cb_capex_project_eps_and_roe_dilution(&CbCapexProjectRoeDilutionSpec {
        pre_issue_shares_million: 100.,
        pre_issue_book_equity_million_cny: 1000.,
        pre_issue_baseline_net_income_million_cny: 100.,
        cb_issue_par_million_cny: 100.,
        initial_conversion_price: 0.17,
        active_conversion_price: active,
        converted_par_fraction: 1.,
        project_ramp_up_utilization_rate: 0.,
        project_steady_state_after_tax_roic: 0.1,
        cb_effective_accounting_interest_rate: 0.05,
        corporate_income_tax_rate: 0.25,
    })
    .unwrap();
    close(
        r.full_conversion_reset_extra_shares_million / (0.17 - active),
        100. / (0.17 * active),
    );
}

#[test]
fn at_market_issuance_preserves_quotes_and_a_binding_stake_requires_full_takeup() {
    let r = evaluate_cb_follow_on_offering_conversion_price_and_parity_shift(
        &CbFollowOnOfferingConversionPriceShiftSpec {
            stock_price_yuan: 2.,
            pre_offering_conversion_price_yuan: 1.01,
            offering_issue_price_yuan: 1.01,
            newly_issued_share_ratio_k: 0.4,
            pre_offering_bps_yuan: 1.01,
            has_anti_upward_adjustment_protection_clause: true,
        },
    )
    .unwrap();
    assert!(!r.was_upward_conversion_price_adjustment_blocked);
    assert_eq!(r.raw_formula_conversion_price_yuan, 1.01);
    assert_eq!(r.post_offering_bps_yuan, 1.01);
    assert_eq!(r.parity_shift_yuan, 0.);
    for planned in [0., 1_f64.next_down(), 1.] {
        let r = evaluate_cb_soe_state_shareholder_subscription_and_lock(
            &CbSoeStateShareholderSubscriptionAndLockSpec {
                total_common_shares_million: 1000.,
                state_shareholder_initial_ownership_ratio: 0.36,
                sasac_minimum_control_redline_ratio: 0.36,
                state_shareholder_planned_subscription_fraction: planned,
                outstanding_cb_par_million_yuan: 1e-20,
                current_stock_price_yuan: 6.8,
                current_conversion_price_yuan: 9.,
                latest_audited_bps_yuan: 8.5,
                soe_pure_bond_floor_per_100: 95.,
                unblocked_embedded_option_value_per_100: 30.,
                reset_lock_option_decay_factor: 0.2,
            },
        )
        .unwrap();
        assert_eq!(r.required_min_preemptive_subscription_fraction, 1.);
        close(r.required_state_subscription_cash_million_yuan * 1e20, 0.36);
        assert_eq!(r.breaches_sasac_control_redline_without_topup, planned < 1.);
    }
}

#[test]
fn exact_quota_does_not_create_new_issuance_capacity() {
    for debt in [182.6_f64.next_down(), 182.6, 182.6_f64.next_up()] {
        let r =
            evaluate_cb_convertible_issuance_net_asset_cap_and_cumulative_corporate_bond_ceiling(
                &CbConvertibleIssuanceNetAssetCapAndCumulativeCorporateBondCeilingSpec {
                    latest_audited_net_assets_million_yuan: 332.,
                    statutory_cumulative_bond_to_net_asset_cap_ratio: 0.55,
                    existing_counted_corporate_bond_balance_million_yuan: debt,
                    three_year_average_distributable_profit_million_yuan: 20.,
                    expected_weighted_average_annual_cb_coupon_rate: 0.02,
                    planned_cb_issuance_size_million_yuan: 500.,
                    working_capital_and_debt_repayment_tranche_ratio: 0.30,
                    regulatory_working_capital_tranche_cap_ratio: 0.30,
                },
            )
            .unwrap();
        assert_eq!(r.max_cumulative_bond_balance_million_yuan, 182.6);
        assert_eq!(
            r.approved_truncated_cb_issuance_size_million_yuan > 0.,
            debt < 182.6
        );
    }
}
