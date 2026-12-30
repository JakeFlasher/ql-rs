use ccb::*;

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 3e-12 * expected.abs().max(1e-300),
        "{x:e} versus {expected:e}"
    );
}

fn soft_call() -> CbSoftCallCounterInterruptionGameSpec {
    CbSoftCallCounterInterruptionGameSpec {
        current_stock_price: 130.,
        conversion_price: 100.,
        soft_call_trigger_ratio: 1.3,
        required_qualifying_days: 15,
        rolling_window_days: 30,
        accumulated_qualifying_days: 10,
        elapsed_window_days: 25,
        current_cb_market_price_100: 130.,
        forced_call_notice_compressed_premium_ratio: 0.,
        counter_interruption_preserved_premium_ratio: 0.1,
        daily_stock_log_volatility: 0.1,
    }
}

#[test]
fn rare_interruption_of_a_soft_call_keeps_the_option_on_the_premium() {
    // Five successes are needed on the five remaining days.
    let spec = CbSoftCallCounterInterruptionGameSpec {
        current_stock_price: 130. * (0.9_f64 + 0.005).exp(),
        ..soft_call()
    };
    let r = evaluate_cb_soft_call_counter_interruption_and_window_game(&spec).unwrap();
    let miss = ql_math::erfc(9. / std::f64::consts::SQRT_2) * 0.5;
    close(r.single_day_interruption_probability, miss);
    let interruption = -(5. * (-miss).ln_1p()).exp_m1();
    close(r.window_counter_interruption_probability, interruption);
    let at_call = evaluate_cb_soft_call_counter_interruption_and_window_game(
        &CbSoftCallCounterInterruptionGameSpec {
            current_cb_market_price_100: r.forced_call_post_notice_cb_price_100,
            ..spec
        },
    )
    .unwrap();
    close(
        at_call.expected_mark_to_market_return_ratio,
        0.1 * interruption,
    );
}

#[test]
fn bounded_soft_call_probabilities_match_independent_bernoulli_recursion() {
    for z in [-6., -2., 0., 1., 3., 5.] {
        let p = 0.5 * ql_math::erfc(-z / std::f64::consts::SQRT_2);
        let q = 0.5 * ql_math::erfc(z / std::f64::consts::SQRT_2);
        for needed in [1, 5, 15] {
            let mut probabilities = [0.; 31];
            probabilities[0] = 1.;
            for days in 1..=30 {
                for j in (1..=days).rev() {
                    probabilities[j] = probabilities[j] * q + probabilities[j - 1] * p;
                }
                probabilities[0] *= q;
                let spec = CbSoftCallCounterInterruptionGameSpec {
                    current_stock_price: 130. * (z * 0.1 + 0.005).exp(),
                    rolling_window_days: 45,
                    accumulated_qualifying_days: 15 - needed,
                    elapsed_window_days: 45 - days,
                    ..soft_call()
                };
                let r = evaluate_cb_soft_call_counter_interruption_and_window_game(&spec).unwrap();
                close(
                    r.window_call_trigger_completion_probability,
                    probabilities[needed..].iter().sum(),
                );
                close(
                    r.window_counter_interruption_probability,
                    probabilities[..needed].iter().sum(),
                );
            }
        }
    }
}

#[test]
fn recused_reset_voters_leave_only_the_eligible_minority_denominator() {
    let quorum = 2_f64 / 3.;
    // LONGi 2025 extraordinary meeting, 1,075,130,180 recused shares.
    let longi = 827_111_077. / (827_111_077_f64 + 120_895_863. + 7_640_572.);
    close((longi * 1_000_000.).round() / 10_000., 86.5498);
    for turnout in [0.07818, 0.6] {
        for support in [quorum.next_down(), quorum, quorum.next_up(), longi] {
            let event =
                evaluate_cb_downward_reset_three_stage_game(&CbDownwardResetEventStageSpec {
                    spot_price: 8.,
                    current_conversion_price: 12.,
                    sma20_price: 8.,
                    prev_1d_avg_price: 7.,
                    audited_bps_floor: 5.,
                    pure_bond_floor_100: 90.,
                    pre_proposal_cb_price_100: 95.,
                    post_floor_reset_theoretical_cb_price_100: 110.,
                    symbolic_partial_reset_cb_price_100: 100.,
                    rejected_reset_post_vote_cb_price_100: 90.,
                    controlling_shareholder_equity_stake: 0.4,
                    controlling_shareholder_holds_cb_on_record_date: true,
                    minority_shareholder_turnout_rate: turnout,
                    minority_approval_rate_given_turnout: support,
                    conditional_floor_reset_prob_given_approval: 0.6,
                })
                .unwrap();
            let egm = evaluate_cb_downward_reset_egm_voting_and_veto_arbitrage(
                &CbDownwardResetEgmVotingGameSpec {
                    pre_proposal_cb_price_yuan: 95.,
                    post_board_proposal_cb_price_yuan: 100.,
                    stock_price_yuan: 8.,
                    current_conversion_price_yuan: 12.,
                    statutory_floor_conversion_price_yuan: 8.,
                    expected_post_reset_conversion_premium_rate: 0.1,
                    controlling_shareholder_equity_fraction: 0.4,
                    does_controlling_shareholder_still_hold_cb: true,
                    controlling_shareholder_support_probability_if_eligible: 1.,
                    minority_attending_equity_turnout_fraction: turnout,
                    minority_pro_reset_vote_fraction: support,
                },
            )
            .unwrap();
            assert_eq!(event.eligible_yes_vote_share_at_meeting, support);
            assert_eq!(event.passes_two_thirds_supermajority, support >= quorum);
            assert_eq!(egm.expected_pro_reset_vote_share_of_attending, support);
            assert_eq!(
                egm.passes_two_thirds_supermajority_in_expectation,
                support >= quorum
            );
        }
    }
}

#[test]
fn strict_underwriting_indicator_keeps_the_same_decision_at_every_issue_size() {
    for amount in [50., 123., 1000., 50_000.] {
        let s = CbPrimaryUnderwritingAndForfeitureSpec {
            total_issue_par_million_yuan: amount,
            shareholder_priority_placement_fraction: 0.2,
            valid_public_subscription_multiple: 1.,
            unpaid_lottery_forfeiture_rate: 0.375,
            expected_first_day_listing_price_yuan: 110.,
            underwriting_fee_rate: 0.01,
        };
        for unpaid in [0.375_f64.next_down(), 0.375, 0.375_f64.next_up()] {
            let r = evaluate_cb_primary_underwriting_forfeiture_and_abort_threshold(
                &CbPrimaryUnderwritingAndForfeitureSpec {
                    unpaid_lottery_forfeiture_rate: unpaid,
                    ..s
                },
            )
            .unwrap();
            assert_eq!(
                r.is_issuance_aborted_above_30pct_underwriting_cap,
                unpaid > 0.375
            );
            close(r.underwriter_net_pnl_million_yuan / amount, 0.04);
        }
        let no_forfeit = evaluate_cb_primary_underwriting_forfeiture_and_abort_threshold(
            &CbPrimaryUnderwritingAndForfeitureSpec {
                shareholder_priority_placement_fraction: 0.,
                valid_public_subscription_multiple: 0.7,
                unpaid_lottery_forfeiture_rate: 0.,
                ..s
            },
        )
        .unwrap();
        assert!(!no_forfeit.is_issuance_aborted_above_30pct_underwriting_cap);
    }
}

#[test]
fn annual_put_requires_an_available_right_and_enough_time_for_thirty_closes() {
    let count: f64 = 30. / 242.;
    for (years, used, days, vests) in [
        (0.5, true, 30, false),
        (1., true, 20, false),
        (0.10, false, 0, false),
        (0.10, false, 6, true),
        (0.10, false, 5, false),
        (count, false, 0, true),
        (count.next_down(), false, 0, false),
        (1.5, true, 30, true),
        (0.5, false, 30, true),
        (2.5, true, 30, true),
    ] {
        let r = evaluate_cb_conditional_put_window_accrual_and_issuer_defense(
            &CbConditionalPutWindowAndAccrualGameSpec {
                market_cb_price_yuan: 93.,
                stock_price_yuan: 6.,
                conversion_price_yuan: 10.,
                remaining_years_to_maturity: years,
                current_accrual_year_coupon_rate: 0.03,
                elapsed_fraction_of_current_accrual_year: 0.5,
                has_already_exercised_or_triggered_in_current_year: used,
                consecutive_days_below_70pct_trigger: days,
                credit_discount_rate_annual: 0.08,
            },
        )
        .unwrap();
        let wait = if years > 2. {
            years - 2. + count
        } else if used {
            0.5 + count
        } else {
            (30 - days) as f64 / 242.
        };
        let pv = if vests {
            101.5 * (-0.08 * wait).exp()
        } else {
            0.
        };
        close(r.effective_years_until_put_exercisable, wait.min(years));
        close(r.contractual_put_exercise_price_with_accrued_yuan, 101.5);
        close(r.discounted_put_protection_floor_yuan, pv);
        close(r.downside_cushion_to_put_floor_yuan, pv - 93.);
        assert_eq!(
            r.issuer_annual_put_quota_exhausted_flag,
            used && years <= 2.
        );
    }
}

#[test]
fn defense_urgency_excludes_a_put_that_no_holder_tenders() {
    for (par, price, coverage, urgency) in [
        (100., 130., 0., 0.),
        (1e-14, 110., 1., 0.12),
        (1.7e308, 110., 1., 0.12),
    ] {
        let spec = CbPutRedemptionDefenseLiquiditySpec {
            cb_market_dirty_price_100: price,
            put_clean_price_100: 115.,
            current_year_accrued_coupon_100: 10.,
            conversion_parity_100: 60.,
            put_trigger_parity_threshold_100: 70.,
            outstanding_cb_principal_million_cny: par,
            issuer_unrestricted_cash_million_cny: par * 0.25 * coverage,
            issuer_unused_credit_facility_million_cny: 0.,
            put_exercise_price_sensitivity: 0.60,
        };
        let r = evaluate_cb_put_redemption_defense_and_liquidity_stress(&spec).unwrap();
        close(
            r.expected_put_cash_outflow_million_cny,
            if price > 125. { 0. } else { par * 0.25 },
        );
        close(r.forced_reset_defense_urgency_score, urgency);
    }
}

#[test]
fn coverage_uses_the_expected_outflow_in_billion_yuan() {
    let r = evaluate_cb_put_liquidity_backstop_and_credit_coverage(
        &CbPutLiquidityBackstopCoverageSpec {
            outstanding_cb_par_billion_yuan: 0.05,
            put_trigger_price_per_note_yuan: 100.,
            current_cb_secondary_price_yuan: 150.,
            unrestricted_cash_billion_yuan: 1e-10,
            minimum_operating_cash_floor_billion_yuan: 0.,
            committed_undrawn_bank_credit_billion_yuan: 0.,
            credit_line_drawdown_haircut: 0.,
            quarterly_operating_cash_flow_billion_yuan: 0.,
        },
    )
    .unwrap();
    close(
        r.put_liquidity_coverage_ratio * r.expected_put_repayment_outflow_billion_yuan,
        1e-10,
    );
    assert!(r.is_put_fully_covered_without_distress);
}

#[test]
fn residual_float_at_quoted_thirty_million_survives_the_strict_floor() {
    for par in [300., 1500.] {
        for fraction in [0.9_f64.next_down(), 0.9, 0.9_f64.next_up()] {
            let r = evaluate_cb_put_declaration_revocation_and_residual_squeeze(
                &CbPutDeclarationAndResidualSqueezeSpec {
                    pre_put_outstanding_par_million_yuan: par,
                    net_after_tax_put_payout_per_100: 102.,
                    declaration_window_cb_volatility: 0.3,
                    declaration_window_trading_days: 5,
                    realized_put_execution_fraction: fraction,
                    post_put_fundamental_cb_value_per_100: 110.,
                    small_float_scarcity_elasticity: 2.,
                },
            )
            .unwrap();
            assert_eq!(
                r.breaches_thirty_million_delisting_floor,
                par == 300. && fraction > 0.9
            );
            assert_eq!(
                r.enters_post_put_mini_float_squeeze_regime,
                if par == 300. {
                    fraction <= 0.9
                } else {
                    fraction >= 0.9
                }
            );
            if fraction == 0.9 {
                assert_eq!(r.surviving_residual_par_million_yuan, par / 10.);
            }
        }
    }
}

mod common;
#[test]
fn clause_bridges_reject_post_maturity_valuation_before_projecting_scenarios() {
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
            CbRedemptionNoticeCliffSpec::try_from_context(c, 101., 0.02, 0.02, 0.02).is_ok(),
            CbNonRedemptionCommitmentWindowSpec::try_from_context(c, 95., 60, 15, 0.03).is_ok(),
            CbFinalYearMaturityVsConversionSprintSpec::try_from_context(c, 110., 2., 0.2, 75.)
                .is_ok(),
            CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionSpec::try_from_context(
                c, 10, 120, 0.7, 100., 0.6, 0.3,
            )
            .is_ok(),
            CbConditionalPutWindowAndAccrualGameSpec::try_from_context(
                c, 0.03, 0.5, false, 10, 0.08,
            )
            .is_ok(),
        ]
    };
    assert_eq!(checked(&ctx), [true; 5]);
    let mut stale = contract.clone();
    stale.valuation_date = stale.spec.spec.maturity_date.add_days(1);
    let after = CbAnalyticsContext {
        contract: &stale,
        ..ctx
    };
    assert!(after.validate().is_err());
    assert_eq!(checked(&after), [false; 5]);
}

fn wall_spec() -> CbMaturityWallSpec {
    CbMaturityWallSpec {
        remaining_years: 1.,
        remaining_par_rmb: 1e20,
        maturity_redemption_price_100: 100.,
        current_spot_price: 100.,
        current_conversion_price: 100. * 0.95_f64.exp(),
        statutory_reset_floor_price: 100. * 0.9_f64.exp(),
        soft_call_trigger_multiplier: 1.,
        equity_volatility: 0.1,
        risk_free_rate: 0.005,
        dividend_yield: 0.,
        issuer_available_liquidity_rmb: 0.,
        issuer_refinancing_spread: 0.04,
    }
}
#[test]
fn reset_savings_retain_rare_conversions_when_both_survivals_round_to_one() {
    let r = evaluate_cb_maturity_wall_and_conversion_facilitation(&wall_spec()).unwrap();
    let hit = |z: f64| ql_math::erfc(z / std::f64::consts::SQRT_2);
    let delta = hit(9.) - hit(9.5);
    close(r.reset_conversion_probability_uplift, delta);
    close(
        r.expected_reset_liquidity_savings_rmb,
        1e20 * delta * ((-0.005_f64).exp() - (-0.045_f64).exp()),
    );
}
#[test]
fn tiny_repayment_still_needs_coverage_and_no_effect_has_zero_savings() {
    for rate in [0.005, -1000.] {
        let r = evaluate_cb_maturity_wall_and_conversion_facilitation(&CbMaturityWallSpec {
            remaining_par_rmb: 1e-12,
            issuer_available_liquidity_rmb: 5e-13,
            risk_free_rate: rate,
            issuer_refinancing_spread: 0.,
            ..wall_spec()
        })
        .unwrap();
        assert_eq!(r.expected_reset_liquidity_savings_rmb, 0.);
        close(r.post_reset_liquidity_coverage_ratio, 0.5);
        assert_eq!(
            r.regime,
            CbMaturityResolutionRegime::SevereMaturityDefaultPressure
        );
    }
}

fn untaxed_step_up() -> CbStepUpCompensatoryTaxSpec {
    CbStepUpCompensatoryTaxSpec {
        current_dirty_price_100: 110.,
        remaining_step_up_coupon_times_years: vec![1e-20],
        remaining_step_up_coupons_per_100: vec![2.],
        stated_maturity_redemption_with_final_coupon_100: 110.,
        coupon_interest_tax_rate: 0.,
        redemption_compensation_tax_rate: 0.,
        secondary_capital_gains_tax_rate: 0.,
    }
}

#[test]
fn short_terminal_and_multiple_step_up_payments_reprice_at_zero_yield() {
    for (times, coupons, price) in [
        (vec![1e-20], vec![2.], 110.),
        (vec![1e-20, 2e-20], vec![1., 2.], 111.),
    ] {
        let spec = CbStepUpCompensatoryTaxSpec {
            current_dirty_price_100: price,
            remaining_step_up_coupon_times_years: times,
            remaining_step_up_coupons_per_100: coupons,
            ..untaxed_step_up()
        };
        let r = evaluate_cb_step_up_compensatory_redemption_and_tax_ytm(&spec).unwrap();
        assert_eq!(r.pre_tax_yield_to_maturity, 0.);
        assert_eq!(r.after_tax_hold_to_maturity_ytm, 0.);
        assert!(matches!(
            evaluate_cb_step_up_compensatory_redemption_and_tax_ytm(&CbStepUpCompensatoryTaxSpec {
                current_dirty_price_100: price.next_up(),
                ..spec
            }),
            Err(CcbError::InvalidRequest(_))
        ));
    }
}
#[test]
fn final_coupon_at_par_has_no_compensation_and_is_counted_once() {
    for coupon in [0.1, 0.2, 0.3, 1.1] {
        let r =
            evaluate_cb_step_up_compensatory_redemption_and_tax_ytm(&CbStepUpCompensatoryTaxSpec {
                remaining_step_up_coupon_times_years: vec![1.],
                remaining_step_up_coupons_per_100: vec![coupon],
                stated_maturity_redemption_with_final_coupon_100: 100. + coupon,
                redemption_compensation_tax_rate: 0.20,
                ..untaxed_step_up()
            })
            .unwrap();
        assert_eq!(r.pure_compensatory_bonus_ex_final_coupon_100, 0.);
        assert_eq!(r.maturity_redemption_tax_drag_100, 0.);
        close(110. * r.pre_tax_yield_to_maturity.exp(), 100. + coupon);
    }
}

#[test]
fn after_tax_step_up_cashflows_match_the_continuous_yield_and_exit_tax() {
    let r = evaluate_cb_step_up_compensatory_redemption_and_tax_ytm(&CbStepUpCompensatoryTaxSpec {
        current_dirty_price_100: 98.,
        remaining_step_up_coupon_times_years: vec![0.4, 1.4, 2.4],
        remaining_step_up_coupons_per_100: vec![1., 2., 3.],
        coupon_interest_tax_rate: 0.2,
        redemption_compensation_tax_rate: 0.1,
        secondary_capital_gains_tax_rate: 0.25,
        ..untaxed_step_up()
    })
    .unwrap();
    let terminal = 100. + 3. * 0.8 + 7. * 0.9 - 2. * 0.25;
    close(r.after_tax_total_maturity_payout_100, terminal);
    let price = |y: f64, after: f64, t: f64| {
        after * ((-0.4 * y).exp() + 2. * (-1.4 * y).exp()) + t * (-2.4 * y).exp()
    };
    close(price(r.pre_tax_yield_to_maturity, 1., 110.), 98.);
    close(price(r.after_tax_hold_to_maturity_ytm, 0.8, terminal), 98.);
    let exit = r.breakeven_pre_redemption_secondary_exit_price_100;
    close(exit - (exit - 98.) * 0.25, terminal);
}

#[test]
fn maturity_and_put_returns_keep_one_price_tick() {
    for price in [110_f64.next_down(), 110_f64.next_up()] {
        let r = evaluate_cb_maturity_redemption_quote_and_ytp_crossover(
            &CbMaturityRedemptionQuoteAndYtpCrossoverSpec {
                current_cb_dirty_price_per_100: price,
                stated_maturity_redemption_price_per_100: 110.,
                final_year_coupon_per_100: 1.,
                is_redemption_price_inclusive_of_final_coupon: true,
                investor_redemption_tax_rate: 0.,
                remaining_years_to_maturity: 1.,
                put_clean_price_per_100: 110.,
                current_year_accrued_coupon_at_put_per_100: 0.,
                remaining_years_to_put_window: 0.5,
                secondary_exit_slippage_and_fee_per_100: 0.,
            },
        )
        .unwrap();
        let delta = 110. - price;
        close(r.pre_tax_continuous_ytm.exp_m1() * price, delta);
        close(r.after_tax_continuous_ytm.exp_m1() * price, delta);
        close((r.after_tax_continuous_ytp * 0.5).exp_m1() * price, delta);
        assert_eq!(r.is_put_floor_dominant_over_maturity, delta > 0.);
        let sprint = evaluate_cb_final_year_maturity_redemption_vs_conversion_sprint(
            &CbFinalYearMaturityVsConversionSprintSpec {
                cb_market_dirty_price_per_100: price,
                current_stock_price_yuan: 11.,
                current_conversion_price_yuan: 10.,
                maturity_redemption_price_per_100: 110.,
                taxable_redemption_interest_portion_per_100: 2.,
                retail_withholding_tax_rate: 0.,
                remaining_years_to_maturity: 1.,
                statutory_floor_conversion_price_yuan: 10.,
            },
        )
        .unwrap();
        close(
            sprint.institutional_annualized_maturity_yield_rate * price,
            delta,
        );
        close(
            sprint.retail_annualized_after_tax_maturity_yield_rate * price,
            delta,
        );
    }
}

#[test]
fn tiny_redemption_still_avoids_its_conversion_shares() {
    let r = evaluate_cb_forced_call_dormant_forfeiture_and_anti_dilution_gain(
        &CbForcedCallDormantForfeitureSpec {
            pre_call_cb_outstanding_principal_million_cny: 1e20,
            stock_spot_price: 15.,
            conversion_price: 10.,
            call_redemption_dirty_price_100: 103.,
            dormant_unconverted_principal_ratio: 1e-20,
            existing_common_shares_before_call_million: 1e19,
        },
    )
    .unwrap();
    close(r.dormant_redeemed_principal_million_cny, 1.);
    close(r.avoided_new_share_issuance_million, 0.1);
    close(r.issuer_cash_redemption_outlay_million_cny, 1.03);
    close(
        r.aggregate_dormant_holder_forfeited_wealth_million_cny,
        0.47,
    );
}

#[test]
fn reset_room_and_controller_cost_retain_one_tick_of_dilution() {
    let price = 10_f64;
    let recut = price.next_down();
    let floor = recut.next_down();
    let d = evaluate_cb_reset_shareholder_dilution_and_wealth_transfer(
        &CbResetShareholderWealthTransferSpec {
            pre_conversion_total_shares_million: 200.,
            stock_spot_price: 6.5,
            cb_outstanding_principal_million_cny: 1000.,
            current_conversion_price: price,
            proposed_reset_conversion_price: recut,
            legal_floor_conversion_price: floor,
            pre_reset_cb_theoretical_price_100: 90.,
            post_reset_cb_theoretical_price_100: 90.,
            controlling_shareholder_equity_stake_ratio: 0.3,
            controlling_shareholder_cb_holding_ratio: 0.2,
        },
    )
    .unwrap();
    let defense = evaluate_cb_put_triggered_downward_reset_defense_and_cash_preservation(
        &CbPutTriggeredDownwardResetDefenseAndCashPreservationSpec {
            in_put_eligible_final_two_years: true,
            current_stock_spot_yuan: 6.5,
            current_conversion_price_yuan: price,
            put_trigger_ratio_of_conversion_price: 0.7,
            days_below_put_trigger_so_far: 16,
            agm_notice_and_execution_trading_days: 11,
            proposed_defensive_conversion_price_yuan: recut,
            statutory_reset_floor_price_yuan: floor,
            outstanding_cb_par_million_yuan: 1000.,
            put_payout_per_100_par: 102.,
            expected_put_exercise_rate_if_triggered: 0.8,
            issuer_unrestricted_cash_million_yuan: 300.,
            emergency_liquidity_cost_rate: 0.1,
            pre_conversion_shares_million: 200.,
        },
    )
    .unwrap();
    let added = 1000. * (price - recut) / (price * recut);
    let dilution = 200. * added / (300. * (300. + added));
    close(d.reset_room_utilization_ratio, 0.5);
    close(d.incremental_new_conversion_shares_million, added);
    close(d.additional_ownership_dilution_ratio, dilution);
    close(defense.incremental_defensive_reset_dilution_ratio, dilution);
    close(
        defense.incremental_dilution_equity_cost_million_yuan,
        6.5 * added * 200. / (300. + added),
    );
}

#[test]
fn wealth_transfer_reprices_the_per_share_gain_without_overflowing_market_cap() {
    let r = evaluate_cb_reset_shareholder_dilution_and_wealth_transfer(
        &CbResetShareholderWealthTransferSpec {
            pre_conversion_total_shares_million: 1e307,
            stock_spot_price: 50.,
            cb_outstanding_principal_million_cny: 1e307,
            current_conversion_price: 60.,
            proposed_reset_conversion_price: 55.,
            legal_floor_conversion_price: 50.,
            pre_reset_cb_theoretical_price_100: 90.,
            post_reset_cb_theoretical_price_100: 120.,
            controlling_shareholder_equity_stake_ratio: 0.3,
            controlling_shareholder_cb_holding_ratio: 0.2,
        },
    )
    .unwrap();
    close(r.cb_holder_aggregate_wealth_gain_million_cny, 3e306);
    close(r.implied_post_reset_ex_dilution_stock_price, 49.7);
}

#[test]
fn precision_reset_does_not_consume_unused_room() {
    let floor = 10_f64.next_down();
    let r = evaluate_cb_put_avoidance_precision_reset_vs_floor_reset(
        &CbPutAvoidancePrecisionResetSpec {
            stock_spot_price: 8.,
            current_conversion_price: 10.,
            legal_floor_conversion_price: floor,
            put_trigger_parity_threshold_100: 70.,
            board_target_safety_buffer_above_put_parity_100: 5.,
            pure_bond_floor_100: 95.,
            option_delta_to_parity: 0.65,
            stock_annualized_volatility: 0.4,
        },
    )
    .unwrap();
    assert_eq!(r.reset_depth_utilization_ratio, 0.);
    close(
        r.parity_shortfall_vs_full_floor_reset_100,
        80. * (10. - floor) / floor,
    );
}

#[test]
fn institutional_veto_binds_at_the_floor_and_keeps_a_one_tick_rally() {
    let spot = 13_f64.next_down();
    for floor in [10_f64.next_down(), 10., 10_f64.next_up()] {
        let r = evaluate_cb_state_owned_financial_reset_veto_and_passive_conversion(
            &CbStateOwnedFinancialResetVetoSpec {
                stock_spot_price: spot,
                current_conversion_price: 10.,
                audited_bps: floor,
                state_owned_historical_cost_floor_price: 5.,
                expected_annual_dividend_per_share: 0.,
                remaining_maturity_years: 1.,
                forced_call_trigger_ratio: 1.3,
                is_state_owned_or_financial_issuer: true,
            },
        )
        .unwrap();
        assert_eq!(
            r.is_active_reset_vetoed_by_institutional_floor,
            floor >= 10.
        );
        close(
            r.required_stock_cagr_without_passive_dividend_reset * spot,
            13. - spot,
        );
        assert_eq!(r.passive_dividend_cagr_relief, 0.);
    }
}

#[test]
fn redemption_cliffs_and_calls_share_price_scale_invariance() {
    let cliff = |scale| {
        evaluate_cb_redemption_announcement_cliff(&CbRedemptionAnnouncementCliffSpec {
            spot_price: 1.25 * scale,
            conversion_price: scale,
            bond_clean_price: 130.,
            pure_bond_floor_100: 90.,
            remaining_maturity_years: 2.,
            non_call_commitment_months: 6,
            stock_volatility: 0.3,
            risk_free_rate: 0.03,
            dividend_yield: 0.01,
            outstanding_cb_par_cny: 1000.,
            stock_free_float_market_cap_cny: 1e-308,
            post_call_conversion_sell_fraction: 0.,
            stock_price_impact_elasticity: 1.,
            post_call_arbitrage_discount_rate: 0.01,
            controlling_shareholder_cb_holding_ratio: 0.2,
            fundraising_project_completion_ratio: 0.5,
        })
        .unwrap()
    };
    for scale in [1., 1e-307, 1e307] {
        let r = cliff(scale);
        close(r.pre_announcement_parity, 125.);
        assert_eq!(r.post_call_stock_dilution_impact_pct, 0.);
        close(
            r.non_call_protection_option_value_100,
            cliff(100.).non_call_protection_option_value_100,
        );
        let notice = evaluate_cb_redemption_notice_premium_collapse_and_forfeiture_cliff(
            &CbRedemptionNoticeCliffSpec {
                outstanding_cb_par_at_notice_million_yuan: 1000.,
                pre_notice_cb_market_price: 130.,
                pre_notice_stock_price: 1.25 * scale,
                conversion_price: scale,
                redemption_call_price_per_100_par: 103.,
                expected_conversion_arbitrage_discount_ratio: 0.01,
                stock_impact_drop_from_forced_conversion_selling_ratio: 0.1,
                unconverted_retail_forfeiture_fraction: 0.02,
            },
        )
        .unwrap();
        close(notice.pre_notice_conversion_parity_100, 125.);
        close(notice.post_notice_equilibrium_cb_price, 125. * 0.9 * 0.99);
        close(
            notice.aggregate_retail_forfeiture_windfall_to_issuer_million_yuan,
            (125. * 0.9 * 0.99 - 103.) * 0.2,
        );
    }
}

#[test]
fn ten_percent_daily_cap_includes_a_quote_at_the_limit() {
    for s in [6.5_f64.next_down(), 6.5, 6.5_f64.next_up()] {
        let r = evaluate_cb_conditional_put_counter_reset_defense_and_buffer_extension(
            &CbConditionalPutCounterResetDefenseSpec {
                current_consecutive_days_below_put_trigger: 29,
                required_consecutive_days_for_put: 30,
                current_stock_price_yuan: s,
                current_conversion_price_yuan: 11.,
                conditional_put_trigger_ratio: 0.65,
                outstanding_cb_par_million_yuan: 200.,
                put_exercise_price_per_100: 102.,
                stock_daily_turnover_value_million_yuan: 100.,
                order_book_illiquidity_impact_elasticity: 1.,
                issuer_short_term_borrowing_annual_rate: 0.04,
            },
        )
        .unwrap();
        assert_eq!(
            r.is_achievable_within_ten_percent_daily_price_limit,
            s >= 6.5
        );
    }
}

#[test]
fn put_vs_secondary_sale_switches_at_the_reported_net_bid_after_fees() {
    for (rate, fee) in [(0., 0.), (0.05, 25.), (0.10, 100.)] {
        let spec = CbPutDeclarationVsSecondarySaleSpec {
            put_par_price_yuan: 100.,
            current_year_accrued_coupon_yuan: 2.,
            secondary_market_bid_price_yuan: 101.,
            is_subject_to_20pct_coupon_withholding_tax: true,
            put_cash_settlement_lag_days: 10,
            annualized_opportunity_funding_rate: rate,
            secondary_sale_commission_and_slippage_bps: fee,
        };
        let eval = evaluate_cb_put_declaration_vs_secondary_sale_net_proceeds;
        let floor = eval(&spec).unwrap().no_arbitrage_put_floor_bid_price_yuan;
        close(floor * (1. - fee * 1e-4), 101.6 * (1. - rate * 10. / 365.));
        for bid in [floor.next_down(), floor, floor.next_up()] {
            let r = eval(&CbPutDeclarationVsSecondarySaleSpec {
                secondary_market_bid_price_yuan: bid,
                ..spec
            })
            .unwrap();
            assert_eq!(r.is_formal_put_declaration_preferable, bid < floor);
            assert_eq!(
                r.put_exercise_minus_secondary_sale_edge_bps > 0.,
                bid < floor
            );
            assert_eq!(
                r.put_exercise_minus_secondary_sale_edge_bps == 0.,
                bid == floor
            );
        }
    }
}

fn supply_flood() -> CbCallConversionSupplyFloodSpec {
    CbCallConversionSupplyFloodSpec {
        remaining_unconverted_cb_par_million_yuan: 1000.,
        conversion_price_yuan: 10.,
        current_stock_price_yuan: 10.02,
        current_cb_dirty_price_per_100: 100.,
        remaining_conversion_window_days: 5,
        converted_share_immediate_sell_fraction: 0.80,
        stock_average_daily_turnover_million_yuan: 500.,
        stock_free_float_market_cap_million_yuan: 5_000.,
        stock_price_impact_elasticity: 0.40,
        round_trip_arb_friction_bps: 20.,
    }
}

#[test]
fn conversion_at_the_fee_adjusted_quote_is_not_an_arbitrage() {
    for stock in [10.02_f64.next_down(), 10.02, 10.02_f64.next_up()] {
        let r = evaluate_cb_call_conversion_supply_flood(&CbCallConversionSupplyFloodSpec {
            current_stock_price_yuan: stock,
            ..supply_flood()
        })
        .unwrap();
        assert_eq!(r.is_discount_conversion_arbitrage_open, stock > 10.02);
        assert_eq!(
            r.net_t1_inventory_conversion_arb_yield_bps == 0.,
            stock == 10.02
        );
    }
}

#[test]
fn supply_ratio_and_daily_turnover_stay_finite_without_forming_total_market_value() {
    let r = evaluate_cb_call_conversion_supply_flood(&CbCallConversionSupplyFloodSpec {
        remaining_unconverted_cb_par_million_yuan: 1e307,
        conversion_price_yuan: 1.,
        current_stock_price_yuan: 20.,
        stock_free_float_market_cap_million_yuan: 1e308,
        stock_average_daily_turnover_million_yuan: 1e308,
        ..supply_flood()
    })
    .unwrap();
    close(r.float_dilution_expansion_pct, 2.);
    close(r.daily_converted_equity_selling_flow_million_yuan, 3.2e307);
    close(r.daily_selling_to_stock_adv_ratio, 0.32);
}

#[test]
fn non_reset_expiry_preserves_rebound_when_price_equals_the_ex_reset_value() {
    let r = evaluate_cb_non_reset_commitment_freeze_and_expiry_rebound(
        &CbNonResetCommitmentWindowSpec {
            cb_market_dirty_price_100: 100.,
            pure_bond_floor_100: 90.,
            vanilla_conversion_option_value_100: 10.,
            unrestricted_reset_option_value_100: 1e-20,
            original_commitment_duration_trading_days: 90,
            remaining_commitment_trading_days: 0,
            post_unlock_reset_trigger_days_already_accumulated: 15,
            required_reset_trigger_days: 15,
            board_post_expiry_reset_propensity_probability: 0.5,
            discount_rate: 0.04,
        },
    )
    .unwrap();
    close(r.frozen_reset_option_present_value_100, 5e-21);
    close(r.expiry_unlock_expected_rebound_100, 5e-21);
}

#[test]
fn step_up_keeps_quoted_bracket_endpoints_and_rejects_outside() {
    for endpoint in [-0.15_f64, 0.35] {
        for t in [1e-9, 1., 2., 6., 10.] {
            let at_endpoint = (-endpoint * t * 0.5).exp() + 110. * (-endpoint * t).exp();
            let price_outside = if endpoint < 0. {
                at_endpoint + 1e-6
            } else {
                at_endpoint - 1e-6
            };
            let spec = CbStepUpCompensatoryTaxSpec {
                current_dirty_price_100: at_endpoint,
                remaining_step_up_coupon_times_years: vec![0.5 * t, t],
                remaining_step_up_coupons_per_100: vec![1., 2.],
                stated_maturity_redemption_with_final_coupon_100: 110.,
                coupon_interest_tax_rate: 0.,
                redemption_compensation_tax_rate: 0.,
                secondary_capital_gains_tax_rate: 0.,
            };
            let eval = evaluate_cb_step_up_compensatory_redemption_and_tax_ytm;
            let y = eval(&spec).unwrap().pre_tax_yield_to_maturity;
            assert!((-0.15..=0.35).contains(&y));
            assert!(((-y * t * 0.5).exp() + 110. * (-y * t).exp() - at_endpoint).abs() < 3e-13);
            assert!(matches!(
                eval(&CbStepUpCompensatoryTaxSpec {
                    current_dirty_price_100: price_outside,
                    ..spec
                }),
                Err(CcbError::InvalidRequest(_))
            ));
        }
    }
}

#[test]
fn protection_is_capped_at_maturity_in_each_renewal_scenario() {
    let eval = evaluate_cb_multi_cycle_non_call_recount_and_chaining;
    let base = CbMultiCycleNonCallRecountSpec {
        current_commitment_remaining_trading_days: 0,
        statutory_post_expiry_recount_min_days: 10,
        expected_daily_trigger_qualification_prob: 1.,
        fundraising_project_completion_ratio: 1.,
        controlling_shareholder_remaining_holding_ratio: 1.,
        next_commitment_duration_trading_days: 60,
        remaining_maturity_trading_days: 20,
        annualized_time_value_theta_per_100: 5.,
    };
    for daily in [1., 0.8] {
        let spec = CbMultiCycleNonCallRecountSpec {
            expected_daily_trigger_qualification_prob: daily,
            ..base
        };
        let r = eval(&spec).unwrap();
        close(r.single_cycle_guaranteed_protection_days, 10.);
        close(
            r.expected_multi_cycle_protection_trading_days,
            0.55 * (10. / daily) + 0.45 * 20.,
        );
        let no_renewal = eval(&CbMultiCycleNonCallRecountSpec {
            controlling_shareholder_remaining_holding_ratio: 0.,
            ..spec
        })
        .unwrap();
        close(
            no_renewal.expected_multi_cycle_protection_trading_days,
            10. / daily,
        );
        for days in [10, 11, 20, 25] {
            let capped = eval(&CbMultiCycleNonCallRecountSpec {
                current_commitment_remaining_trading_days: days,
                ..spec
            })
            .unwrap();
            assert_eq!(capped.single_cycle_guaranteed_protection_days, 20.);
            assert_eq!(capped.expected_multi_cycle_protection_trading_days, 20.);
        }
    }
    assert!(matches!(
        eval(&CbMultiCycleNonCallRecountSpec {
            expected_daily_trigger_qualification_prob: 0.,
            ..base
        }),
        Err(CcbError::InvalidMarketData(_))
    ));
}
#[test]
fn tiny_coupon_taxes_keep_their_yield_cost_in_basis_points() {
    for price in [110., 100.] {
        for n in [1, 2] {
            let spec = CbStepUpCompensatoryTaxSpec {
                current_dirty_price_100: price,
                remaining_step_up_coupon_times_years: if n == 2 { vec![0.5, 1.] } else { vec![1.] },
                remaining_step_up_coupons_per_100: if n == 2 { vec![1., 2.] } else { vec![2.] },
                stated_maturity_redemption_with_final_coupon_100: 110.,
                coupon_interest_tax_rate: 1e-20,
                redemption_compensation_tax_rate: 0.,
                secondary_capital_gains_tax_rate: 0.,
            };
            let r = evaluate_cb_step_up_compensatory_redemption_and_tax_ytm(&spec).unwrap();
            let z = (-r.pre_tax_yield_to_maturity * 0.5).exp();
            let early = if n == 2 { z } else { 0. };
            let tax_pv = 1e-20 * (early + 2. * z * z);
            let pv01 = 1e-4 * (0.5 * early + 110. * z * z);
            let expected = tax_pv / pv01;
            assert!(
                (r.tax_drag_ytm_bps / expected - 1.).abs() < 1e-12,
                "{r:?} {expected}"
            );
        }
    }
}
#[test]
fn weighted_threshold_has_no_rounding_bias() {
    for minority in [0.5_f64.next_down(), 0.5, 0.5_f64.next_up()] {
        let r = evaluate_cb_downward_reset_egm_voting_and_veto_arbitrage(
            &CbDownwardResetEgmVotingGameSpec {
                pre_proposal_cb_price_yuan: 95.,
                post_board_proposal_cb_price_yuan: 100.,
                stock_price_yuan: 8.,
                current_conversion_price_yuan: 12.,
                statutory_floor_conversion_price_yuan: 8.,
                expected_post_reset_conversion_premium_rate: 0.1,
                controlling_shareholder_equity_fraction: 0.2,
                does_controlling_shareholder_still_hold_cb: false,
                controlling_shareholder_support_probability_if_eligible: 1.,
                minority_attending_equity_turnout_fraction: 0.5,
                minority_pro_reset_vote_fraction: minority,
            },
        )
        .unwrap();
        assert_eq!(
            r.passes_two_thirds_supermajority_in_expectation,
            minority >= 0.5,
            "{minority} {}",
            r.expected_pro_reset_vote_share_of_attending
        );
    }
}

#[test]
fn reset_event_preserves_a_small_gain_and_a_large_price_scale() {
    for (price, prob) in [(100., 1e-20), (1e307, 1.)] {
        let r = evaluate_cb_downward_reset_three_stage_game(&CbDownwardResetEventStageSpec {
            spot_price: 8.,
            current_conversion_price: 12.,
            sma20_price: 8.,
            prev_1d_avg_price: 7.,
            audited_bps_floor: 5.,
            pure_bond_floor_100: 90.,
            pre_proposal_cb_price_100: price,
            post_floor_reset_theoretical_cb_price_100: price * 1.25,
            symbolic_partial_reset_cb_price_100: price,
            rejected_reset_post_vote_cb_price_100: price,
            controlling_shareholder_equity_stake: 0.2,
            controlling_shareholder_holds_cb_on_record_date: false,
            minority_shareholder_turnout_rate: 0.5,
            minority_approval_rate_given_turnout: 0.5,
            conditional_floor_reset_prob_given_approval: prob,
        })
        .unwrap();
        // With a 20% controller and half of the 80% minority present,
        // a 50% minority approval gives exactly 40% of 60% eligible shares.
        assert!(r.passes_two_thirds_supermajority);
        assert!((r.expected_event_return_bps / (1250. * prob) - 1.).abs() < 1e-12);
    }
}
