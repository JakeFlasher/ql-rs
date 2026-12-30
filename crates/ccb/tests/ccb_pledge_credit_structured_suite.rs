use ccb::*;

fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 3e-13 * y.abs(), "{x:e} vs {y:e}");
}

fn guarantee() -> CbCreditEnhancementGuaranteeSpec {
    CbCreditEnhancementGuaranteeSpec {
        issue_par_million_cny: 100.,
        maturity_years: 1.,
        risk_free_rate: 0.,
        annual_coupon_rate: 0.,
        maturity_redemption_price_100: 100.,
        issuer_standalone_annual_default_prob: 0.02,
        guarantor_annual_default_prob: 0.01,
        issuer_guarantor_asset_correlation: 0.,
        standalone_unsecured_recovery_rate: 0.4,
        pledged_collateral_market_value_million_cny: 0.,
        collateral_liquidation_haircut_fraction: 0.,
    }
}

#[test]
fn pledge_review_small_independent_double_default_and_marginal_limits() {
    let price = evaluate_cb_credit_enhancement_and_double_default_recovery;
    let s = CbCreditEnhancementGuaranteeSpec {
        issuer_standalone_annual_default_prob: 1e-20,
        ..guarantee()
    };
    let r = price(&s).unwrap();
    close(r.joint_double_default_annual_prob, 1e-22);
    close(r.standalone_credit_spread_bps, 6e-17);
    close(r.credit_spread_compression_bps, 5.94e-17);
    close(r.bond_floor_uplift_100, 5.94e-19);
    for issuer in [0.02, 0.3] {
        let r = price(&CbCreditEnhancementGuaranteeSpec {
            issuer_standalone_annual_default_prob: issuer,
            guarantor_annual_default_prob: 1e-13,
            ..s
        })
        .unwrap();
        close(r.joint_double_default_annual_prob, issuer * 1e-13);
    }
}
#[test]
fn pledge_review_secured_cash_and_unsecured_deficiency() {
    for (pledged, paid) in [(0., 0.4), (100., 0.88), (125., 1.), (200., 1.)] {
        let r = evaluate_cb_credit_enhancement_and_double_default_recovery(
            &CbCreditEnhancementGuaranteeSpec {
                pledged_collateral_market_value_million_cny: pledged,
                collateral_liquidation_haircut_fraction: 0.20,
                ..guarantee()
            },
        )
        .unwrap();
        close(r.effective_combined_recovery_rate, paid);
        if paid == 1. {
            assert_eq!(r.enhanced_credit_spread_bps, 0.);
        }
    }
    for (rho, joint) in [(-0.2, 0.), (0., 0.0004), (0.95, 0.01)] {
        let v = evaluate_cb_credit_enhancement_guarantee_and_pledge_uplift(
            &CbCreditEnhancementGuaranteeValuationSpec {
                outstanding_cb_par_million_yuan: 100.,
                issuer_standalone_default_prob_annual: 0.04,
                guarantor_default_prob_annual: 0.01,
                issuer_guarantor_default_correlation: rho,
                issuer_unsecured_recovery_rate: 0.4,
                pledged_collateral_market_value_million_yuan: 100.,
                collateral_distressed_liquidation_haircut: 0.2,
                unenhanced_pure_bond_floor_per_100: 80.,
                remaining_maturity_years: 1.,
            },
        )
        .unwrap();
        close(v.joint_issuer_guarantor_default_prob_annual, joint);
        close(v.enhanced_loss_given_default_rate, 0.12);
    }
}
#[test]
fn pledge_review_crmw_fees_use_insured_par_and_repo_uses_dirty_price() {
    let s = CbCrmwSyntheticAssetSwapSpec {
        cb_dirty_price_per_100: 80.,
        cb_promised_ytm_annual: 0.08,
        remaining_maturity_years: 2.,
        crmw_protection_notional_ratio: 0.75,
        crmw_upfront_fee_bps: 200.,
        crmw_running_spread_bps: 100.,
        repo_funding_rate_annual: 0.03,
        csdc_repo_pledge_haircut_ratio: 0.25,
        embedded_equity_call_value_per_100: 3.,
        unhedged_default_recovery_rate: 0.4,
    };
    let price = evaluate_cb_crmw_synthetic_asset_swap;
    let r = price(&s).unwrap();
    // Upfront 1.50, annual running premium 0.75, repo borrowing 60.
    close(r.annualized_crmw_protection_cost_rate, 1.5 / 80.);
    close(r.unlevered_credit_hedged_net_carry_rate, 4.9 / 80.);
    close(r.self_funded_equity_margin_per_100, 21.5);
    close(r.levered_credit_hedged_carry_roe, 3.1 / 21.5);
    close(r.default_event_net_payout_per_100, 85.);
    close(r.default_jump_to_par_windfall_per_100, 3.5);
    close(r.synthetic_package_economic_surplus_per_100, 9.2);
    assert!(r.is_negative_basis_arbitrage_locked);
    for bad in [
        CbCrmwSyntheticAssetSwapSpec {
            repo_funding_rate_annual: 0.10,
            ..s
        },
        CbCrmwSyntheticAssetSwapSpec {
            cb_dirty_price_per_100: 84.,
            ..s
        },
    ] {
        assert!(!price(&bad).unwrap().is_negative_basis_arbitrage_locked);
    }
    let small = price(&CbCrmwSyntheticAssetSwapSpec {
        remaining_maturity_years: 1e-310,
        crmw_protection_notional_ratio: 1e-310,
        ..s
    })
    .unwrap();
    close(small.annualized_crmw_protection_cost_rate, 2. / 80.);
}
fn restructuring() -> ChineseCbDefaultRestructuringSpec {
    ChineseCbDefaultRestructuringSpec {
        holding_par_amount: 100.,
        unpaid_accrued_per_100: 0.,
        distressed_discount_rate: 0.1,
        small_holder_cap_par: 50.,
        extension_years: vec![0.5, 2.],
        extension_principal_weights: vec![0.5, 0.5],
        extension_coupon_rate: 0.01,
        reorg_immediate_cash_cap_par: 60.,
        reorg_stock_allocation_fraction: 0.25,
        reorg_administrative_transfer_price: 10.,
        current_stock_price: 5.,
        reorg_trust_recovery_rate: 0.5,
        enterprise_liquidation_value: 70.,
        priority_and_secured_claims: 10.,
        total_unsecured_pari_passu_claims: 100.,
        path_probabilities: [0.5, 0.25, 0.125, 0.125],
    }
}
#[test]
fn pledge_review_restructuring_installments_and_priority_limit() {
    let price = evaluate_chinese_cb_default_and_restructuring;
    let mut s = restructuring();
    let r = price(&s).unwrap();
    // Coupons on outstanding principal of 100 then 50.
    let extension = 50.5 * (-0.05_f64).exp() + 50.75 * (-0.2_f64).exp();
    close(r.maturity_extension_pv, extension);
    close(r.small_investor_priority_pv, 50. + 0.5 * extension);
    close(r.small_account_split_arbitrage_gain, 50. - 0.5 * extension);
    close(r.court_reorganization_pv, 65. + 15. * (-0.1_f64).exp());
    close(r.delisted_liquidation_pv, 60. * (-0.1_f64).exp());
    s.small_holder_cap_par = 0.;
    let r = price(&s).unwrap();
    close(r.small_investor_priority_pv, extension);
    assert_eq!(r.small_account_split_arbitrage_gain, 0.);
    s.small_holder_cap_par = 50.;
    s.extension_coupon_rate = 0.;
    s.distressed_discount_rate = 1e-20;
    close(
        price(&s).unwrap().small_account_split_arbitrage_gain,
        50. * 1.25e-20,
    );
}
#[test]
fn pledge_review_restructuring_discounted_cash_and_inactive_stock() {
    let mut s = restructuring();
    s.extension_years = vec![2.];
    s.extension_principal_weights = vec![1.];
    s.extension_coupon_rate = 1e308;
    s.distressed_discount_rate = 500.;
    s.reorg_stock_allocation_fraction = 0.;
    s.reorg_administrative_transfer_price = f64::from_bits(1);
    let r = evaluate_chinese_cb_default_and_restructuring(&s).unwrap();
    close(r.maturity_extension_pv, 1.0151917795098914e-124);
    close(r.court_reorganization_pv, 60.);
}
#[test]
fn pledge_review_judicial_cash_priority_and_no_extra_principal() {
    let price = evaluate_cb_judicial_restructuring_debt_to_equity_and_small_holder_cash_protection;
    let mut s = CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionSpec {
        creditor_total_confirmed_claim_yuan: 2e12,
        distressed_cb_entry_price_per_100_yuan: 80.,
        confirmed_claim_per_100_face_yuan: 100.,
        small_claim_full_cash_threshold_yuan: 0.,
        excess_claim_immediate_cash_ratio: 0.5,
        excess_claim_retained_debt_ratio: 0.5 + 5e-13,
        retained_debt_pv_recovery_factor: 1.,
        court_plan_debt_to_equity_price_yuan: 5.,
        expected_post_reorg_stock_price_yuan: 4.,
    };
    let r = price(&s).unwrap();
    assert_eq!(r.total_creditor_economic_recovery_yuan, 2e12);
    assert_eq!(r.excess_tier_immediate_cash_yuan, 1e12);
    assert_eq!(r.excess_tier_retained_debt_pv_yuan, 1e12);
    assert_eq!(r.excess_tier_debt_to_equity_shares.to_bits(), 0);
    s.court_plan_debt_to_equity_price_yuan = f64::from_bits(1);
    assert_eq!(price(&s).unwrap().excess_tier_economic_recovery_rate, 1.);
    s.excess_claim_immediate_cash_ratio = 0.7;
    s.excess_claim_retained_debt_ratio = 0.3;
    assert_eq!(
        price(&s)
            .unwrap()
            .excess_tier_debt_to_equity_shares
            .to_bits(),
        0
    );
    s.excess_claim_retained_debt_ratio += 2e-12;
    assert!(matches!(
        price(&s),
        Err(ccb::errors::CcbError::InvalidSpec(_))
    ));
}
#[test]
fn pledge_review_spc_payment_isolated_from_issuer_and_discounted_once() {
    let price = evaluate_cb_spc_bond_dispute_collective_claim;
    let mut s = CbSpcBondDisputeCollectiveClaimSpec {
        holder_cb_par_principal_yuan: 1e307,
        acquisition_dirty_price_per_100: 100.,
        post_disclosure_benchmark_price_per_100: 60.,
        insolvent_issuer_direct_recovery_rate_of_par: 0.8,
        spc_systemic_market_risk_deduction_ratio: 0.1,
        lead_underwriter_joint_liability_cap_ratio: 1e-18,
        auditor_and_rating_joint_liability_cap_ratio: 0.,
        trustee_collective_litigation_fee_rate: 0.05,
        expected_litigation_collection_years: 2.,
        annual_litigation_discount_rate: 0.05,
    };
    let r = price(&s).unwrap();
    close(
        r.litigation_incremental_uplift_per_100_par_yuan,
        18e-18 * 0.95 * (-0.1_f64).exp(),
    );
    assert!(r.is_collective_litigation_net_accretive);
    s.lead_underwriter_joint_liability_cap_ratio = 0.;
    let r = price(&s).unwrap();
    assert_eq!(r.litigation_incremental_uplift_per_100_par_yuan, 0.);
    assert!(!r.is_collective_litigation_net_accretive);
}
#[test]
fn pledge_review_par_needs_full_recovery_for_any_positive_hazard() {
    let price = evaluate_cb_sub_par_credit_vs_liquidity_decomposition;
    let mut s = CbSubParCreditVsLiquidityDecompositionSpec {
        market_clean_price: 100.,
        risk_free_bond_floor: 100.0_f64.next_up(),
        maturity_redemption_price: 100.,
        remaining_years: 1.,
        modified_duration_years: 1.,
        base_credit_spread_bps: 0.,
        short_term_debt_to_cash_ratio: 0.,
        major_shareholder_pledge_ratio: 0.,
        audit_opinion_penalty_bps: 0.,
        annual_default_hazard_rate: 0.,
        distressed_recovery_rate_of_par: 0.,
        target_hurdle_yield: 0.,
    };
    assert_eq!(price(&s).unwrap().breakeven_recovery_rate_at_hurdle, 0.);
    for h in [1e-18, 1e-13, 1e-9, 1.] {
        s.annual_default_hazard_rate = h;
        let r = price(&s).unwrap();
        close(r.breakeven_recovery_rate_at_hurdle, 1.);
        close(r.default_adjusted_expected_ytm, -h);
        assert_eq!(r.liquidity_share_of_total_discount, 1.);
    }
    s.remaining_years = 1e-310;
    s.modified_duration_years = s.remaining_years;
    s.annual_default_hazard_rate = 1e-20;
    let r = price(&s).unwrap();
    close(r.default_adjusted_expected_ytm, -1e-20);
    close(r.breakeven_recovery_rate_at_hurdle, 1.);
}
#[test]
fn pledge_review_coco_retains_the_rare_surviving_cash() {
    let s = CocoBondSpec {
        par_amount: 100.,
        maturity_years: 16.,
        spot: 100.,
        trigger_spot: 99.999999,
        volatility: 2.,
        risk_free_rate: 0.,
        dividend_yield: 0.,
        coupon_schedule: vec![(16., 7.)],
        mechanism: CocoLossAbsorptionMechanism::PrincipalWriteDown {
            write_down_fraction: 1.,
        },
    };
    let r = price_coco_de_spiegeleer_schoutens(&s).unwrap();
    // At x=ln(spot/trigger), survival is Phi((x−32)/8)−exp(x) Phi((−x−32)/8).
    // Reference value and derivative evaluated at 90 decimal digits.
    close(r.total_price, 1.9113566449563706e-12);
    close(r.implied_coco_yield, 1.978_502_292_196_73);
    close(r.delta, 1.9113566497820822e-6);
}
#[test]
fn pledge_review_coco_unit_rescaling_preserves_conversion_and_yield() {
    let price = |par, spot| {
        price_coco_de_spiegeleer_schoutens(&CocoBondSpec {
            par_amount: par,
            maturity_years: 1.,
            spot,
            trigger_spot: spot * 0.75,
            volatility: 0.4,
            risk_free_rate: 0.03,
            dividend_yield: 0.02,
            coupon_schedule: vec![(0.5, par * 0.05)],
            mechanism: CocoLossAbsorptionMechanism::EquityConversion {
                conversion_price: spot,
            },
        })
        .unwrap()
    };
    let r = price(1., 1.);
    let tiny = price(1e-180, 1e160);
    close(tiny.total_price / 1e-180, r.total_price);
    close(tiny.implied_coco_yield, r.implied_coco_yield);
    close(
        tiny.down_and_in_conversion_or_writedown_pv / 1e-180,
        r.down_and_in_conversion_or_writedown_pv,
    );
}
#[test]
fn pledge_review_cet1_injection_and_eps_use_direct_ratios() {
    let mut s = BankCbCapitalConversionSpec {
        current_spot_price: 1.,
        current_conversion_price: 1.,
        audited_bps_floor: 1.,
        annual_cash_dividend_per_share: 0.,
        remaining_dividend_events: 0,
        soft_call_trigger_ratio: 1.3,
        outstanding_cb_par_billion_cny: 1e-16,
        current_cet1_capital_billion_cny: 90.,
        risk_weighted_assets_billion_cny: 1000.,
        regulatory_cet1_target_ratio: 0.10,
        strategic_shareholder_commitment_fraction: 0.5,
        total_shares_outstanding_billion: 1.,
    };
    let price = evaluate_bank_cb_cet1_capital_conversion;
    close(price(&s).unwrap().full_conversion_cet1_uplift_bps, 1e-15);
    s.outstanding_cb_par_billion_cny = 1e308;
    s.total_shares_outstanding_billion = 1e308;
    s.current_cet1_capital_billion_cny = 1e308;
    s.risk_weighted_assets_billion_cny = 1e308;
    let r = price(&s).unwrap();
    close(r.full_conversion_eps_dilution_rate, 0.5);
    close(r.full_conversion_cet1_ratio, 2.);
    close(r.strategic_conversion_cet1_ratio, 1.5);
}
#[test]
fn pledge_review_zero_collateral_preserves_unsecured_recovery_and_small_compression() {
    let r = evaluate_cb_credit_enhancement_and_double_default_recovery(
        &CbCreditEnhancementGuaranteeSpec {
            standalone_unsecured_recovery_rate: 1e-20,
            ..guarantee()
        },
    )
    .unwrap();
    close(r.effective_combined_recovery_rate, 1e-20);
    let r = evaluate_cb_guarantee_and_pledge_credit_enhancement(
        &CbGuaranteeAndPledgeCreditEnhancementSpec {
            outstanding_cb_principal_and_interest_billion_yuan: 2.,
            pledged_asset_market_value_billion_yuan: 2.,
            contractual_maintenance_coverage_ratio: 1.2,
            standalone_issuer_credit_spread_bps: 200.,
            guarantor_credit_spread_bps: 100.,
            guarantor_credit_substitution_weight: 1e-20,
            guarantor_default_correlation: 0.25,
            unenhanced_pure_bond_floor_yuan: 80.,
            effective_bond_floor_duration_years: 2.,
        },
    )
    .unwrap();
    close(r.credit_enhancement_spread_compression_bps, 1.5e-18);
    close(r.pure_bond_floor_uplift_yuan, 2.4e-20);
}
fn repo() -> CbRepoDeleveragingSpec {
    CbRepoDeleveragingSpec {
        outstanding_par_rmb: 1000.,
        repo_pledged_par_share: 0.5,
        initial_clean_price_100: 125.,
        initial_csdc_conversion_factor: 0.8,
        post_downgrade_csdc_conversion_factor: 0.5,
        pledged_account_utilization_ratio: 0.875,
        external_cash_buffer_coverage_ratio: 0.25,
        credit_spread_duration: 2.,
        downgrade_credit_spread_widening_bps: 0.,
        average_daily_turnover_rmb: 1000.,
        post_downgrade_liquidity_retention: 0.5,
        daily_volatility: 0.01,
        impact_coeff: 1.,
    }
}
#[test]
fn pledge_review_repo_face_quota_and_net_recourse() {
    let price = evaluate_cb_repo_haircut_and_deleveraging_spiral;
    let mut s = repo();
    let r = price(&s).unwrap();
    close(r.initial_pledged_market_value_rmb, 625.);
    close(r.initial_repo_borrowing_capacity_rmb, 400.);
    close(r.active_repo_debt_rmb, 350.);
    close(r.post_downgrade_repo_capacity_rmb, 250.);
    close(r.aggregate_repo_margin_shortfall_rmb, 100.);
    // Selling 100 face raises 125 and destroys 50 of remaining quota.
    let sale = r.forced_deleveraging_sell_notional_rmb;
    close(sale, 125.);
    close(350. - 25. - sale, (500. - sale / 1.25) * 0.5);
    close(r.forced_deleveraging_impact_bps, 50.);
    close(
        r.equilibrium_stressed_clean_price_100,
        125. * (-0.005_f64).exp(),
    );
    s.external_cash_buffer_coverage_ratio = 1.;
    let cash = price(&s).unwrap();
    assert_eq!(cash.forced_deleveraging_sell_notional_rmb, 0.);
    assert_eq!(cash.equilibrium_stressed_clean_price_100, 125.);
    s.external_cash_buffer_coverage_ratio = 0.;
    s.post_downgrade_csdc_conversion_factor = 0.;
    close(
        price(&s).unwrap().forced_deleveraging_sell_notional_rmb,
        350.,
    );
    s.post_downgrade_csdc_conversion_factor = 0.5;
    s.downgrade_credit_spread_widening_bps = 5000.;
    let r = price(&s).unwrap();
    close(r.post_downgrade_repo_capacity_rmb, 250.);
    close(
        r.forced_deleveraging_sell_notional_rmb,
        625. / std::f64::consts::E,
    );
    assert!(r.forced_deleveraging_sell_notional_rmb < r.post_downgrade_repo_capacity_rmb);
}
#[test]
fn pledge_review_market_value_repo_caps_sales_and_distinguishes_par_ratios() {
    let mut s = CbCsdcStandardBondRepoHaircutSpec {
        held_cb_par_million_yuan: 500.,
        pre_shock_cb_price_yuan: 125.,
        post_shock_cb_price_yuan: 125.,
        pre_shock_csdc_conversion_factor: 0.64,
        post_shock_csdc_conversion_factor: 0.4,
        outstanding_repo_borrowing_million_yuan: 350.,
        available_cash_margin_buffer_million_yuan: 25.,
        daily_market_turnover_million_yuan: 500.,
    };
    let price = evaluate_cb_csdc_standard_bond_repo_haircut_and_deleveraging;
    let r = price(&s).unwrap();
    close(r.pre_shock_standard_bond_quota_million_yuan, 400.);
    close(r.post_shock_standard_bond_quota_million_yuan, 250.);
    close(r.forced_cb_liquidation_market_value_million_yuan, 125.);
    s.post_shock_cb_price_yuan = 60.;
    let shortage = price(&s).unwrap();
    close(
        shortage.forced_cb_liquidation_market_value_million_yuan,
        300.,
    );
    close(shortage.liquidation_share_of_daily_turnover, 0.6);
}
#[test]
fn pledge_review_repo_handles_vanishing_discount_and_turnover() {
    let mut s = repo();
    s.external_cash_buffer_coverage_ratio = 1.;
    s.downgrade_credit_spread_widening_bps = 1e-16;
    s.average_daily_turnover_rmb = f64::from_bits(1);
    let r = evaluate_cb_repo_haircut_and_deleveraging_spiral(&s).unwrap();
    close(r.fundamental_price_drop_bps, 2e-16);
    close(r.total_downgrade_drawdown_pct, 2e-20);
    s.external_cash_buffer_coverage_ratio = 0.25;
    s.daily_volatility = 1e-160;
    let r = evaluate_cb_repo_haircut_and_deleveraging_spiral(&s).unwrap();
    close(
        r.forced_deleveraging_impact_bps,
        1e-156 * 250_f64.sqrt() / s.average_daily_turnover_rmb.sqrt(),
    );
}
#[test]
fn pledge_review_delivery_reserve_survives_share_and_price_units() {
    let price = evaluate_exchangeable_bond_pledge_coverage;
    let mut s = ExchangeablePledgeSpec {
        pledged_shares: 1e20,
        escrow_cash: 1000.,
        spot_price: 10.,
        conversion_price: 100.,
        outstanding_principal: 100.,
        unpaid_interest_reserve: 0.,
        initial_coverage_ratio: 2.,
        warning_coverage_ratio: 1.9,
        maintenance_coverage_ratio: 1.2,
        top_up_target_ratio: 1.4,
        equity_volatility: 0.2,
        risk_free_rate: 0.,
        dividend_yield: 0.,
        horizon_years: 1.,
    };
    let release = price(&s).unwrap().releasable_excess_shares;
    assert!(s.pledged_shares - release >= 1.);
    assert!(s.pledged_shares - release.next_up() < 1.);
    s.escrow_cash = 0.;
    s.pledged_shares = 1e-300;
    s.spot_price = 1e100;
    s.outstanding_principal = 1e-200;
    s.conversion_price = 1e130;
    let r = price(&s).unwrap();
    close(r.share_exchange_coverage_ratio, 1e30);
    close(r.required_top_up_shares, 4e-301);
    s.pledged_shares = 1e308;
    s.spot_price = 1.5;
    s.outstanding_principal = 1e308;
    s.conversion_price = 1.;
    let r = price(&s).unwrap();
    close(r.warning_trigger_spot, 1.9);
    close(r.maintenance_trigger_spot, 1.2);
    assert_eq!(r.releasable_excess_shares, 0.);
}
#[test]
fn pledge_review_controller_threshold_solves_the_diluted_share_equation() {
    let mut s = CbControllingShareholderPledgeResetGameSpec {
        total_common_shares_million: 10_000.,
        controller_ownership_fraction: 0.5,
        controller_pledged_share_fraction_of_holdings: 0.8,
        controller_pledge_loan_balance_million_yuan: 60_000.,
        broker_margin_call_coverage_ratio: 1.4,
        current_stock_price_yuan: 10.,
        current_conversion_price_yuan: 80.,
        proposed_reset_conversion_price_yuan: 50.,
        outstanding_cb_par_million_yuan: 10.,
        minimum_control_retention_ownership_floor: 0.49999,
    };
    let price = evaluate_cb_controlling_shareholder_pledge_and_reset_game;
    let r = price(&s).unwrap();
    let k = r.minimum_conversion_price_preserving_control_yuan;
    close(5000. / (10000. + 10. / k), 0.49999);
    for (factor, safe) in [(0.99, false), (1.01, true)] {
        s.proposed_reset_conversion_price_yuan = k * factor;
        assert_eq!(
            price(&s)
                .unwrap()
                .is_forced_reset_incentive_aligned_and_control_safe,
            safe
        );
    }
    s.proposed_reset_conversion_price_yuan = s.current_conversion_price_yuan.next_down();
    assert!(price(&s).unwrap().additional_controller_dilution_from_reset > 0.);
}
#[test]
fn pledge_review_continuous_top_up_with_no_spare_shares() {
    let mut s = CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerSpec {
        outstanding_eb_principal_and_interest_million_yuan: 1000.,
        pledged_shares_in_trust_account_million: 100.,
        cash_collateral_in_trust_account_million_yuan: 300. - 0.5e-6,
        current_underlying_stock_price_yuan: 10.,
        current_exchange_price_yuan: 15.,
        shareholder_unencumbered_free_shares_million: 0.,
        shareholder_available_cash_million_yuan: 0.,
        warning_coverage_ratio_threshold: 1.5,
        mandatory_top_up_coverage_ratio_threshold: 1.3,
        post_top_up_target_coverage_ratio: 1.3,
    };
    let price = evaluate_cb_exchangeable_bond_pledged_share_maintenance_coverage_and_top_up_trigger;
    let r = price(&s).unwrap();
    assert!(r.collateral_top_up_shortfall_million_yuan > 0.);
    assert_eq!(r.unencumbered_share_top_up_sufficiency_ratio, 0.);
    assert!(r.forced_collateral_liquidation_hazard_score >= 0.65);
    s.cash_collateral_in_trust_account_million_yuan = 300.;
    let r = price(&s).unwrap();
    assert_eq!(r.unencumbered_share_top_up_sufficiency_ratio, 10.);
    assert_eq!(r.forced_collateral_liquidation_hazard_score, 0.);
}
#[test]
fn pledge_review_margin_cure_is_debt_repayment() {
    let s = CbShareholderPledgeResetRescueSpec {
        spot_stock_price: 1.,
        major_shareholder_total_shares_million: 1e308,
        pledged_shares_million: 1e308,
        pledge_loan_principal_million_cny: 1e308,
        warning_line_maintenance_ratio: 2.,
        liquidation_line_maintenance_ratio: 1.5,
        cb_outstanding_principal_million_cny: 100.,
        issuer_unrestricted_cash_million_cny: 100.,
        reset_trigger_is_active: false,
    };
    let r = evaluate_cb_shareholder_pledge_margin_and_reset_rescue(&s).unwrap();
    close(r.warning_line_stock_price, 2.);
    close(r.liquidation_line_stock_price, 1.5);
    close(r.required_cash_margin_cure_to_warning_million_cny, 5e307);
}
#[test]
fn pledge_review_guarantor_survival_when_joint_default_rounds_to_issuer_pd() {
    let s = CbCreditEnhancementGuaranteeSpec {
        issuer_standalone_annual_default_prob: 1e-8,
        guarantor_annual_default_prob: 0.25,
        issuer_guarantor_asset_correlation: 0.9,
        ..guarantee()
    };
    let r = evaluate_cb_credit_enhancement_and_double_default_recovery(&s).unwrap();
    // Integrate Pr(guarantor survives | issuer latent variable=x) phi(x)
    // up to the issuer cut. The protection probability is 1.09962656e-32.
    assert_eq!(r.joint_double_default_annual_prob, 1e-8);
    close(r.credit_spread_compression_bps, 6.597759435372949e-29);
    close(r.bond_floor_uplift_100, 6.597759395786392e-31);
}
