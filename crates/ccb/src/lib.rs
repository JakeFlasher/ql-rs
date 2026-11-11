#![forbid(unsafe_code)]

//! Pure immutable Chinese convertible-bond numerical engine.
//!
//! The implementation is deliberately layered: validated terms are resolved
//! into one event book, and every model consumes that resolved representation.
//! Callers use `spec -> validate -> resolve -> price` and receive typed numerical
//! capabilities/errors for unsupported clauses.

/// Wire schema identifier for the first public CB contract representation.
pub const CB_SCHEMA_VERSION: &str = "cb-schema/v1";

/// Stable pure-engine entry points:
/// `ConvertibleBondSpec::validate`, `resolve_contract`,
/// `price_tf_lattice`, `price_afv_pde`, `try_price_cb`, `price_cb_batch`,
/// `CbCalibrator`, and `ForwardRateCurve`.
pub use ql_time::Date;

pub mod afv;
pub mod analytics;
pub mod calendar;
pub mod calibration;
pub mod cashflows;
pub mod conformance;
pub mod contract;
pub mod diagnostics;
pub mod errors;
pub mod events;
pub mod governance;
pub use governance::*;
pub mod lattice;
pub mod lsmc;
pub mod market;
pub mod pide;
pub use pide::*;
pub mod resolve;
pub mod risk;
pub mod state;
pub mod structural;
pub use structural::*;
pub mod hybrid_amc;
pub use hybrid_amc::{
    HwGaussianStep, HwHazardCbModel, HybridCb3DEval, HybridCb3DJetOrder3, HybridCb3DValueGradient,
    HybridCb3DValueGradientHessian, HybridCbChebyshevSlice, HybridCbChebyshevSlice3D,
    HybridCbChebyshevSurface, HybridCbCoefficientResponsePatch, HybridCbConditionalState,
    HybridCbCreditPoint, HybridCbEvaluatorValue, HybridCbEventSide, HybridCbGradientBranch,
    HybridCbHorizonRequest, HybridCbHorizonSlice, HybridCbJointCounterparty, HybridCbJointEquity,
    HybridCbJointIssuer, HybridCbJointPathWithCreditStates, HybridCbJointPathWithTangents,
    HybridCbJointPoint, HybridCbJointSampler, HybridCbPathPoint, HybridCbPathTangents,
    HybridCbRiskDirection, HybridCbSurfaceDiagnostics, HybridCbSurfaceEval, HybridCbSurfaceRequest,
    HybridCbSurfaceValueGradientEval, ParameterResponseSource, PreparedHybridCbModel,
    calibration_forward, default_jump_compensator, factor_psd_covariance,
    fit_hybrid_cb_chebyshev_slice, fit_hybrid_cb_chebyshev_slice_3d,
    fit_hybrid_cb_chebyshev_surface, hw_b_kernel, hw_c_kernel, hw_d_kernel, hw_discount_shift,
    hw_e_kernel, hw_gaussian_step, interpolate_slv_leverage, prepare_hybrid_cb_model,
    price_hybrid_amc_cb, price_hybrid_amc_cb_conditioned, price_lsmc_cb_with_slv,
};

pub use afv::*;
pub use analytics::*;
pub use analytics::{
    CbAhDualListedPremiumParityAndSouthboundHedgeReport,
    CbAhDualListedPremiumParityAndSouthboundHedgeSpec,
    CbShareBuybackCancellationConversionPriceResetAndPutAvoidanceReport,
    CbShareBuybackCancellationConversionPriceResetAndPutAvoidanceSpec,
    evaluate_cb_ah_dual_listed_premium_parity_and_southbound_hedge,
    evaluate_cb_share_buyback_cancellation_conversion_price_reset_and_put_avoidance,
};
pub use analytics::{
    CbAntiDilutionRoundingCumulativeDriftAndCarryoverReport,
    CbAntiDilutionRoundingCumulativeDriftAndCarryoverSpec,
    CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementReport,
    CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementSpec,
    evaluate_cb_anti_dilution_rounding_cumulative_drift_and_carryover,
    evaluate_cb_securities_law_art44_short_swing_two_way_lockup_and_disgorgement,
};
pub use analytics::{
    CbArticle44CrossInstrumentDisgorgementReport, CbArticle44CrossInstrumentDisgorgementSpec,
    CbBondholderMeetingVotingGameReport, CbBondholderMeetingVotingGameSpec,
    CbBondholderTrusteeEnforcementWaterfallReport, CbBondholderTrusteeEnforcementWaterfallSpec,
    CbCallConversionSupplyFloodReport, CbCallConversionSupplyFloodSpec,
    CbControllingShareholderPledgeResetGameReport, CbControllingShareholderPledgeResetGameSpec,
    CbCorporateTaxShieldAndCapitalReserveReport, CbCorporateTaxShieldAndCapitalReserveSpec,
    CbCouponForfeitureConversionTimingReport, CbCouponForfeitureConversionTimingSpec,
    CbCreditEnhancementGuaranteeValuationReport, CbCreditEnhancementGuaranteeValuationSpec,
    CbCrmwSyntheticAssetSwapReport, CbCrmwSyntheticAssetSwapSpec,
    CbCrossBorderQfiiConnectArbitrageReport, CbCrossBorderQfiiConnectArbitrageSpec,
    CbDay15BoardCallBinaryGameReport, CbDay15BoardCallBinaryGameSpec,
    CbDilutedEpsAndRoeThresholdReport, CbDilutedEpsAndRoeThresholdSpec,
    CbDoubleLowThreeLowRotationalRebalanceReport, CbDoubleLowThreeLowRotationalRebalanceSpec,
    CbDualInstrumentCbVsEbArbitrageReport, CbDualInstrumentCbVsEbArbitrageSpec,
    CbEquityIncentiveUnlockAndAntiDilutionReport, CbEquityIncentiveUnlockAndAntiDilutionSpec,
    CbExCouponTaxShieldAndCleanPriceGapReport, CbExCouponTaxShieldAndCleanPriceGapSpec,
    CbIndexFuturesBetaHedgedPortfolioReport, CbIndexFuturesBetaHedgedPortfolioSpec,
    CbInstitutionalCrowdingAndRedemptionStampedeReport,
    CbInstitutionalCrowdingAndRedemptionStampedeSpec, CbInterbankVsExchangeRepoSpreadReport,
    CbInterbankVsExchangeRepoSpreadSpec, CbIssuanceAuditValidityPipelineReport,
    CbIssuanceAuditValidityPipelineSpec, CbMarginFinancingAndSecLendingRecallReport,
    CbMarginFinancingAndSecLendingRecallSpec, CbPairCointegrationStatArbReport,
    CbPairCointegrationStatArbSpec, CbPutDeclarationAndResidualSqueezeReport,
    CbPutDeclarationAndResidualSqueezeSpec, CbRaisedFundEscrowBurnRateReport,
    CbRaisedFundEscrowBurnRateSpec, CbRefinancingSecLendingAndSyntheticShortReport,
    CbRefinancingSecLendingAndSyntheticShortSpec, CbRetailSuitabilitySegmentationReport,
    CbRetailSuitabilitySegmentationSpec, CbSoeStateShareholderSubscriptionAndLockReport,
    CbSoeStateShareholderSubscriptionAndLockSpec,
    CbStockParDelistingCountdownAndConversionExitReport,
    CbStockParDelistingCountdownAndConversionExitSpec, CbSubscriptionToListingGapAndBreakParReport,
    CbSubscriptionToListingGapAndBreakParSpec, CbSzseSseBlockTradeAndOvernightVwapArbReport,
    CbSzseSseBlockTradeAndOvernightVwapArbSpec, CbTripleKillNonlinearStressReport,
    CbTripleKillNonlinearStressSpec, CbWarrantBondVsIntegratedCbComparisonReport,
    CbWarrantBondVsIntegratedCbComparisonSpec, evaluate_cb_article44_cross_instrument_disgorgement,
    evaluate_cb_bondholder_meeting_voting_game,
    evaluate_cb_bondholder_trustee_enforcement_waterfall, evaluate_cb_call_conversion_supply_flood,
    evaluate_cb_controlling_shareholder_pledge_and_reset_game,
    evaluate_cb_corporate_tax_shield_and_capital_reserve,
    evaluate_cb_coupon_forfeiture_and_ex_interest_conversion_timing,
    evaluate_cb_credit_enhancement_guarantee_and_pledge_uplift,
    evaluate_cb_crmw_synthetic_asset_swap, evaluate_cb_cross_border_qfii_connect_arbitrage,
    evaluate_cb_day15_board_call_binary_game,
    evaluate_cb_double_low_three_low_rotational_rebalance,
    evaluate_cb_dual_instrument_cb_vs_eb_capital_structure_arbitrage,
    evaluate_cb_equity_incentive_unlock_and_anti_dilution,
    evaluate_cb_ex_coupon_tax_shield_and_clean_price_gap,
    evaluate_cb_if_converted_diluted_eps_and_roe_threshold,
    evaluate_cb_index_futures_beta_hedged_cb_portfolio_basis,
    evaluate_cb_institutional_crowding_and_redemption_stampede,
    evaluate_cb_interbank_vs_exchange_repo_spread,
    evaluate_cb_issuance_audit_validity_cliff_and_pipeline_decay,
    evaluate_cb_margin_financing_collateral_and_sec_lending_recall,
    evaluate_cb_pair_cointegration_stat_arb,
    evaluate_cb_put_declaration_revocation_and_residual_squeeze,
    evaluate_cb_raised_fund_escrow_burn_rate_and_solvency,
    evaluate_cb_refinancing_sec_lending_and_synthetic_short,
    evaluate_cb_retail_suitability_segmentation,
    evaluate_cb_soe_state_shareholder_subscription_and_lock,
    evaluate_cb_stock_par_delisting_countdown_and_conversion_exit,
    evaluate_cb_subscription_to_listing_gap_and_break_par,
    evaluate_cb_szse_sse_block_trade_and_overnight_vwap_arb,
    evaluate_cb_triple_kill_nonlinear_stress, evaluate_cb_warrant_bond_vs_integrated_cb_comparison,
};
pub use analytics::{
    CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackReport,
    CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackSpec,
    CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeReport,
    CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeSpec,
    evaluate_cb_bank_wealth_management_amc_nav_smoothing_and_redemption_feedback,
    evaluate_cb_convertible_lockup_start_holiday_shift_and_pre_conversion_squeeze,
};
pub use analytics::{
    CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeReport,
    CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeSpec,
    CbCrossMarketCustodyTransferAndDualCodeSubscriptionReport,
    CbCrossMarketCustodyTransferAndDualCodeSubscriptionSpec,
    evaluate_cb_bond_fund_leverage_tier_cap_and_shadow_nav_deviation_squeeze,
    evaluate_cb_cross_market_custody_transfer_and_dual_code_subscription,
};
pub use analytics::{
    CbBondholderMeetingCollateralReleaseAndConsentFeeReport,
    CbBondholderMeetingCollateralReleaseAndConsentFeeSpec,
    CbPreListingShareholderEquityBridgeLoanAndBlockExitReport,
    CbPreListingShareholderEquityBridgeLoanAndBlockExitSpec,
    evaluate_cb_bondholder_meeting_collateral_release_and_consent_fee,
    evaluate_cb_pre_listing_shareholder_equity_bridge_loan_and_block_exit,
};
pub use analytics::{
    CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallReport,
    CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec,
    CbRegistrationRegimeSectorNegativeListAndIssuanceCapReport,
    CbRegistrationRegimeSectorNegativeListAndIssuanceCapSpec,
    evaluate_cb_broker_otc_income_swap_and_trs_leverage_margin_call,
    evaluate_cb_registration_regime_sector_negative_list_and_issuance_cap,
};
pub use analytics::{
    CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingReport,
    CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingSpec,
    CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetReport,
    CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetSpec,
    evaluate_cb_broker_proprietary_ficc_year_end_profit_lock_and_stop_loss_derisking,
    evaluate_cb_mandatory_put_cancellation_no_resale_and_surviving_float_ratchet,
};
pub use analytics::{
    CbCashDividendVsBonusShareAntiDilutionDivergenceReport,
    CbCashDividendVsBonusShareAntiDilutionDivergenceSpec,
    CbEveningAnnouncementHeadlineSentimentShockReport,
    CbEveningAnnouncementHeadlineSentimentShockSpec,
    evaluate_cb_cash_dividend_vs_bonus_share_anti_dilution_divergence,
    evaluate_cb_evening_announcement_headline_sentiment_shock,
};
pub use analytics::{
    CbClosingCallAuctionTailSnipingAndVwapAnchorGameReport,
    CbClosingCallAuctionTailSnipingAndVwapAnchorGameSpec,
    CbCrossDefaultAccelerationCovenantAndCureWaiverGameReport,
    CbCrossDefaultAccelerationCovenantAndCureWaiverGameSpec,
    evaluate_cb_closing_call_auction_tail_sniping_and_vwap_anchor_game,
    evaluate_cb_cross_default_acceleration_covenant_and_cure_waiver_game,
};
pub use analytics::{
    CbControllingShareholderSwingTradeTaxAndLockupCostReport,
    CbControllingShareholderSwingTradeTaxAndLockupCostSpec,
    CbCsiConvertibleIndexConstituentWeightCapAndRebalanceFlowReport,
    CbCsiConvertibleIndexConstituentWeightCapAndRebalanceFlowSpec,
    evaluate_cb_controlling_shareholder_swing_trade_tax_and_lockup_cost,
    evaluate_cb_csi_convertible_index_constituent_weight_cap_and_rebalance_flow,
};
pub use analytics::{
    CbConversionEquityIndexFreeFloatJumpReport, CbConversionEquityIndexFreeFloatJumpSpec,
    CbRegulatoryCapitalAndRarocReport, CbRegulatoryCapitalAndRarocSpec,
    evaluate_cb_conversion_equity_index_free_float_jump, evaluate_cb_regulatory_capital_and_raroc,
};
pub use analytics::{
    CbCrossMarketDualListedAhConversionParityReport, CbCrossMarketDualListedAhConversionParitySpec,
    CbPreResetBoardProposalLeakageAndCarEventReport, CbPreResetBoardProposalLeakageAndCarEventSpec,
    evaluate_cb_cross_market_dual_listed_ah_conversion_parity,
    evaluate_cb_pre_reset_board_proposal_leakage_and_car_event,
};
pub use analytics::{
    CbFinalConversionOnlyDaysOrphanForfeitureAndIssuerWindfallReport,
    CbFinalConversionOnlyDaysOrphanForfeitureAndIssuerWindfallSpec,
    CbHighPriceSpeculativeFloatControlAndTurnaroundVelocityReport,
    CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec,
    evaluate_cb_final_conversion_only_days_orphan_forfeiture_and_issuer_windfall,
    evaluate_cb_high_price_speculative_float_control_and_turnaround_velocity,
};
pub use analytics::{
    CbFollowOnPrivatePlacementAntiDilutionAndFloorGameReport,
    CbFollowOnPrivatePlacementAntiDilutionAndFloorGameSpec,
    CbStepUpCouponBackEndLoadingAndOptionThetaDecayReport,
    CbStepUpCouponBackEndLoadingAndOptionThetaDecaySpec,
    evaluate_cb_follow_on_private_placement_anti_dilution_and_floor_game,
    evaluate_cb_step_up_coupon_back_end_loading_and_option_theta_decay,
};
pub use analytics::{
    CbFundChangeOfUseAdditionalPutAndSweetenerArbitrageReport,
    CbFundChangeOfUseAdditionalPutAndSweetenerArbitrageSpec,
    CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionReport,
    CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionSpec,
    evaluate_cb_fund_change_of_use_additional_put_and_sweetener_arbitrage,
    evaluate_cb_judicial_restructuring_debt_to_equity_and_small_holder_cash_protection,
};
pub use analytics::{
    CbFundQuarterEndStyleDriftAndConversionSwitchReport,
    CbFundQuarterEndStyleDriftAndConversionSwitchSpec,
    CbSpecialBoardLevelResetWithoutAgmAndFloorClauseReport,
    CbSpecialBoardLevelResetWithoutAgmAndFloorClauseSpec,
    evaluate_cb_fund_quarter_end_style_drift_and_conversion_switch,
    evaluate_cb_special_board_level_reset_without_agm_and_floor_clause,
};
pub use analytics::{
    CbGreenAndSciTechInnovationLabeledIssuanceGreeniumReport,
    CbGreenAndSciTechInnovationLabeledIssuanceGreeniumSpec,
    CbRepoPledgeConcentrationCapAndWindowGuidanceDeleveragingReport,
    CbRepoPledgeConcentrationCapAndWindowGuidanceDeleveragingSpec,
    evaluate_cb_green_and_sci_tech_innovation_labeled_issuance_greenium,
    evaluate_cb_repo_pledge_concentration_cap_and_window_guidance_deleveraging,
};
pub use analytics::{
    CbInquiryBookbuildingOfflineInstitutionalAllocationReport,
    CbInquiryBookbuildingOfflineInstitutionalAllocationSpec,
    CbMutualFundMandateConcentrationAndLeverageCapReport,
    CbMutualFundMandateConcentrationAndLeverageCapSpec,
    evaluate_cb_inquiry_bookbuilding_offline_institutional_allocation,
    evaluate_cb_mutual_fund_mandate_concentration_and_leverage_cap,
};
pub use analytics::{
    CbInterimDividendFrequencyIncreaseAndCumulativeResetVelocityReport,
    CbInterimDividendFrequencyIncreaseAndCumulativeResetVelocitySpec,
    CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceReport,
    CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceSpec,
    evaluate_cb_interim_dividend_frequency_increase_and_cumulative_reset_velocity,
    evaluate_cb_nssf_and_annuity_mandate_asymmetric_drawdown_floor_and_rebalance,
};
pub use analytics::{
    CbIntradayVolatilityInterruptionAndOrderBookRefillReport,
    CbIntradayVolatilityInterruptionAndOrderBookRefillSpec,
    CbSponsorOngoingSupervisionAndCreditWatchDowngradeReport,
    CbSponsorOngoingSupervisionAndCreditWatchDowngradeSpec,
    evaluate_cb_intraday_volatility_interruption_and_order_book_refill,
    evaluate_cb_sponsor_ongoing_supervision_and_credit_watch_downgrade,
};
pub use analytics::{
    CbMaturityRedemptionQuoteAndYtpCrossoverReport, CbMaturityRedemptionQuoteAndYtpCrossoverSpec,
    CbSyndicateStandbyAndBrokerCapitalReport, CbSyndicateStandbyAndBrokerCapitalSpec,
    evaluate_cb_maturity_redemption_quote_and_ytp_crossover,
    evaluate_cb_syndicate_standby_and_broker_capital,
};
pub use analytics::{
    CbMergerAcqMajorAssetRestructuringPutAndConversionReport,
    CbMergerAcqMajorAssetRestructuringPutAndConversionSpec,
    CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingReport,
    CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingSpec,
    evaluate_cb_merger_acq_major_asset_restructuring_put_and_conversion,
    evaluate_cb_post_call_notice_unconverted_residual_squeeze_and_delisting,
};
pub use analytics::{
    CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeReport,
    CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeSpec,
    CbT4CapitalVerificationAbortAndRefundInterestCompensationReport,
    CbT4CapitalVerificationAbortAndRefundInterestCompensationSpec,
    evaluate_cb_pre_agm_record_date_sec_lending_recall_and_arb_unwind_squeeze,
    evaluate_cb_t4_capital_verification_abort_and_refund_interest_compensation,
};
pub use analytics::{
    CbPreConditionCallCountResetAndBoardWaiverExpiryCycleReport,
    CbPreConditionCallCountResetAndBoardWaiverExpiryCycleSpec,
    CbSnowballKnockInDeltaHedgeAndCbGammaResonanceReport,
    CbSnowballKnockInDeltaHedgeAndCbGammaResonanceSpec,
    evaluate_cb_pre_condition_call_count_reset_and_board_waiver_expiry_cycle,
    evaluate_cb_snowball_knock_in_delta_hedge_and_cb_gamma_resonance,
};
pub use analytics::{
    CbProgrammaticOrderReportingAndHighFrequencyFeeTierReport,
    CbProgrammaticOrderReportingAndHighFrequencyFeeTierSpec,
    CbPutTriggeredDownwardResetDefenseAndCashPreservationReport,
    CbPutTriggeredDownwardResetDefenseAndCashPreservationSpec,
    evaluate_cb_programmatic_order_reporting_and_high_frequency_fee_tier,
    evaluate_cb_put_triggered_downward_reset_defense_and_cash_preservation,
};
pub use calendar::*;
pub use calibration::*;
pub use calibration::{
    CbDeliveryCalibrationConfig, CbDeliveryCalibrationReport, CbDeliveryOasBorrowConfig,
    CbDeliveryOasBorrowReport, CbDeliveryPanelRow, DeliveryDerivativeStatus, DeliveryFitParameter,
    DeliveryFitQuote, DeliveryOasReference, DeliveryPanelClaim, DeliveryParameterLoading,
    calibrate_cb_delivery_clause_panel_joint, solve_cb_delivery_oas_and_implied_borrow,
};
pub use cashflows::*;
pub use conformance::*;
pub use contract::*;
pub use diagnostics::*;
pub use errors::*;
pub use events::*;
pub use lattice::*;
pub use lsmc::*;
pub use market::*;
pub use resolve::*;
pub use risk::*;
pub use state::*;

pub use analytics::{
    CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapReport,
    CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapSpec,
    evaluate_cb_conversion_shares_t1_listing_calendar_and_holiday_ex_dividend_trap,
};
pub use analytics::{
    CbConvertibleIssuanceFinancialRedlineAndCategoryEligibilityReport,
    CbConvertibleIssuanceFinancialRedlineAndCategoryEligibilitySpec,
    evaluate_cb_convertible_issuance_financial_redline_and_category_eligibility,
};

pub use analytics::{
    CbCommercialBankCapitalWeightAndTier1HoldingAllocationReport,
    CbCommercialBankCapitalWeightAndTier1HoldingAllocationSpec,
    CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookReport,
    CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookSpec,
    evaluate_cb_commercial_bank_capital_weight_and_tier1_holding_allocation,
    evaluate_cb_insurance_solvency_look_through_capital_charge_and_voice_book,
};

pub use analytics::{
    CbPledgedBondTriPartyBasketRepoAndCrossRatingSubstitutionReport,
    CbPledgedBondTriPartyBasketRepoAndCrossRatingSubstitutionSpec,
    CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingReport,
    CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingSpec,
    evaluate_cb_pledged_bond_tri_party_basket_repo_and_cross_rating_substitution,
    evaluate_cb_qfii_and_swap_connect_cross_border_total_return_swap_hedging,
};

pub use analytics::{
    CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingReport,
    CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingSpec,
    CbSpecialCashDividendAndCumulativeDistributableProfitClauseReport,
    CbSpecialCashDividendAndCumulativeDistributableProfitClauseSpec,
    evaluate_cb_private_fund_nav_drawdown_stop_loss_and_mandatory_deleveraging,
    evaluate_cb_special_cash_dividend_and_cumulative_distributable_profit_clause,
};

pub use analytics::{
    CbConvertibleIssuanceEscrowAccountSupervisionAndWorkingCapitalCapReport,
    CbConvertibleIssuanceEscrowAccountSupervisionAndWorkingCapitalCapSpec,
    CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationReport,
    CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationSpec,
    evaluate_cb_convertible_issuance_escrow_account_supervision_and_working_capital_cap,
    evaluate_cb_securities_firm_market_maker_inventory_spread_and_quote_obligation,
};

pub use analytics::{
    CbCrossListingBseAndNneeqTransferBoardConvertibleValuationReport,
    CbCrossListingBseAndNneeqTransferBoardConvertibleValuationSpec,
    CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimReport,
    CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimSpec,
    evaluate_cb_cross_listing_bse_and_nneeq_transfer_board_convertible_valuation,
    evaluate_cb_trustee_default_cross_acceleration_and_solvency_preservation_claim,
};

pub use analytics::{
    CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalReport,
    CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalSpec,
    CbStockDividendBonusShareAndCapitalReserveTransferRoundingReport,
    CbStockDividendBonusShareAndCapitalReserveTransferRoundingSpec,
    evaluate_cb_securities_firm_proprietary_oci_vs_fvtpl_accounting_and_risk_capital,
    evaluate_cb_stock_dividend_bonus_share_and_capital_reserve_transfer_rounding,
};

pub use analytics::{
    CbListedCompanyTreasuryShareDedicatedAccountConversionSourceReport,
    CbListedCompanyTreasuryShareDedicatedAccountConversionSourceSpec,
    CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementReport,
    CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementSpec,
    evaluate_cb_listed_company_treasury_share_dedicated_account_conversion_source,
    evaluate_cb_maturity_principal_and_final_coupon_t_minus_3_delisting_settlement,
};

pub use analytics::{
    CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementReport,
    CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementSpec,
    CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionReport,
    CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionSpec,
    evaluate_cb_bondholder_trustee_early_intervention_and_credit_risk_management,
    evaluate_cb_put_trigger_final_two_years_calendar_boundary_and_reset_evasion,
};

pub use analytics::{
    CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilityReport,
    CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilitySpec,
    CbShareCancellationRepurchaseAndPassiveConversionPriceUpwardAdjustmentReport,
    CbShareCancellationRepurchaseAndPassiveConversionPriceUpwardAdjustmentSpec,
    evaluate_cb_bank_wealth_management_subsidiary_amortized_cost_valuation_transition_and_net_worth_volatility,
    evaluate_cb_share_cancellation_repurchase_and_passive_conversion_price_upward_adjustment,
};

pub use analytics::{
    CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowReport,
    CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowSpec,
    CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainReport,
    CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainSpec,
    evaluate_cb_put_execution_five_trading_day_declaration_and_freeze_window,
    evaluate_cb_related_party_transaction_abstention_and_controlling_shareholder_reset_pledge_chain,
};

pub use analytics::{
    CbConvertibleIssuanceNetAssetCapAndCumulativeCorporateBondCeilingReport,
    CbConvertibleIssuanceNetAssetCapAndCumulativeCorporateBondCeilingSpec,
    CbCrossDayTPlus0CarryOvernightGapRiskAndPositionSizingReport,
    CbCrossDayTPlus0CarryOvernightGapRiskAndPositionSizingSpec,
    evaluate_cb_convertible_issuance_net_asset_cap_and_cumulative_corporate_bond_ceiling,
    evaluate_cb_cross_day_t_plus_0_carry_overnight_gap_risk_and_position_sizing,
};

pub use analytics::{
    CbMaterialAssetRestructuringConsiderationAndMandatoryConversionResetReport,
    CbMaterialAssetRestructuringConsiderationAndMandatoryConversionResetSpec,
    CbPrivatePlacementPreAllotmentLockupAndControllerBlockTradeExitReport,
    CbPrivatePlacementPreAllotmentLockupAndControllerBlockTradeExitSpec,
    evaluate_cb_material_asset_restructuring_consideration_and_mandatory_conversion_reset,
    evaluate_cb_private_placement_pre_allotment_lockup_and_controller_block_trade_exit,
};

pub use analytics::{
    CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerReport,
    CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerSpec,
    CbGreenAndLowCarbonTransitionSubsidizedCouponAndEsgIndexInclusionReport,
    CbGreenAndLowCarbonTransitionSubsidizedCouponAndEsgIndexInclusionSpec,
    evaluate_cb_exchangeable_bond_pledged_share_maintenance_coverage_and_top_up_trigger,
    evaluate_cb_green_and_low_carbon_transition_subsidized_coupon_and_esg_index_inclusion,
};

pub use analytics::{
    CbConvertibleIssuanceSponsorDueDiligencePenaltyAndRegistrationWithdrawalHazardReport,
    CbConvertibleIssuanceSponsorDueDiligencePenaltyAndRegistrationWithdrawalHazardSpec,
    CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationReport,
    CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationSpec,
    evaluate_cb_convertible_issuance_sponsor_due_diligence_penalty_and_registration_withdrawal_hazard,
    evaluate_cb_social_security_and_annuity_long_horizon_absolute_return_mandate_allocation,
};

pub use analytics::{
    CbStarMarketInstitutionalInquiryBookbuildingAndStrategicLockupAllocationReport,
    CbStarMarketInstitutionalInquiryBookbuildingAndStrategicLockupAllocationSpec,
    CbTreasuryStockRepurchaseCancellationPassiveResetVsBoardExemptionGameReport,
    CbTreasuryStockRepurchaseCancellationPassiveResetVsBoardExemptionGameSpec,
    evaluate_cb_article44_cross_instrument_short_swing_disgorgement,
    evaluate_cb_star_market_institutional_inquiry_bookbuilding_and_strategic_lockup_allocation,
    evaluate_cb_subscription_to_listing_gap_and_break_par_risk,
    evaluate_cb_treasury_stock_repurchase_cancellation_passive_reset_vs_board_exemption_game,
};

pub use analytics::{
    CbCommercialBankTier1CapitalReplenishmentForcedConversionEndgameReport,
    CbCommercialBankTier1CapitalReplenishmentForcedConversionEndgameSpec,
    CbIntradayLevel2OrderBookImbalanceAndHiddenIcebergSweepExecutionReport,
    CbIntradayLevel2OrderBookImbalanceAndHiddenIcebergSweepExecutionSpec,
    evaluate_cb_commercial_bank_tier1_capital_replenishment_forced_conversion_endgame,
    evaluate_cb_intraday_level2_order_book_imbalance_and_hidden_iceberg_sweep_execution,
};

pub use analytics::{
    CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParityReport,
    CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParitySpec,
    CbSponsorUnderwriterMarketMakingInventoryLimitAndProprietaryVarCapReport,
    CbSponsorUnderwriterMarketMakingInventoryLimitAndProprietaryVarCapSpec,
    evaluate_cb_convertible_bond_cross_currency_swap_and_offshore_euro_cb_synthetic_parity,
    evaluate_cb_sponsor_underwriter_market_making_inventory_limit_and_proprietary_var_cap,
};

pub use analytics::{
    CbLeadUnderwriterStandbyCommitmentAndSyndicateForfeitureWaterfallReport,
    CbLeadUnderwriterStandbyCommitmentAndSyndicateForfeitureWaterfallSpec,
    CbListedSseSzseEtfOptionSkewAndConvertibleVegaDispersionReport,
    CbListedSseSzseEtfOptionSkewAndConvertibleVegaDispersionSpec,
    evaluate_cb_lead_underwriter_standby_commitment_and_syndicate_forfeiture_waterfall,
    evaluate_cb_listed_sse_szse_etf_option_skew_and_convertible_vega_dispersion,
};

pub use analytics::{
    CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverReport,
    CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverSpec,
    CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisReport,
    CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisSpec,
    evaluate_cb_bondholder_meeting_quorum_proxy_solicitation_and_covenant_waiver,
    evaluate_cb_qfii_rqfii_total_return_swap_cross_border_margin_and_withholding_basis,
};

pub use analytics::{
    CbCas22And37BifurcationFvtplDesignationAndDeferredTaxMismatchReport,
    CbCas22And37BifurcationFvtplDesignationAndDeferredTaxMismatchSpec,
    CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalReport,
    CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec,
    evaluate_cb_cas22_and_37_bifurcation_fvtpl_designation_and_deferred_tax_mismatch,
    evaluate_cb_insurance_cross_phase_two_solvency_capital_charge_and_return_on_capital,
};

pub use analytics::{
    CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationReport,
    CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationSpec,
    CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageReport,
    CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageSpec,
    evaluate_cb_exchangeable_bond_trust_pledge_maintenance_and_forced_liquidation,
    evaluate_cb_nafmii_crmw_credit_protection_and_synthetic_convertible_floor_arbitrage,
};

pub use analytics::{
    CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoveryReport,
    CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoverySpec,
    CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationReport,
    CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationSpec,
    evaluate_cb_face_value_and_financial_delisting_trigger_and_cross_asset_recovery,
    evaluate_cb_social_security_and_pension_long_horizon_convexity_drawdown_allocation,
};

pub use analytics::{
    CbEquityIncentiveVestingAntiDilutionAndResetTimingConflictReport,
    CbEquityIncentiveVestingAntiDilutionAndResetTimingConflictSpec,
    CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindReport,
    CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindSpec,
    evaluate_cb_equity_incentive_vesting_anti_dilution_and_reset_timing_conflict,
    evaluate_cb_margin_trading_collateral_directory_exclusion_and_leveraged_unwind,
};

pub use analytics::{
    CbMakeWholeFundamentalChangeAcquisitionConversionUpliftReport,
    CbMakeWholeFundamentalChangeAcquisitionConversionUpliftSpec,
    CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationReport,
    CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationSpec,
    evaluate_cb_make_whole_fundamental_change_acquisition_conversion_uplift,
    evaluate_cb_securities_firm_market_maker_bilateral_quote_inventory_and_spread_obligation,
};

pub use analytics::{
    CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementReport,
    CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementSpec,
    CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerReport,
    CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerSpec,
    evaluate_cb_floating_lpr_linked_coupon_reset_and_ex_coupon_dirty_settlement,
    evaluate_cb_special_purpose_trust_cbo_senior_junior_tranche_waterfall_and_default_trigger,
};

pub use analytics::{
    CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateReport,
    CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateSpec,
    CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcReport,
    CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec,
    evaluate_cb_brokerage_quantitative_dma_co_location_latency_and_price_cage_reject_rate,
    evaluate_cb_cross_currency_offshore_usd_cnh_convertible_fixed_fx_parity_and_sblc,
};

pub use analytics::{
    CbPbocSfisfSwapAndBuybackRelendingSupportReport, CbPbocSfisfSwapAndBuybackRelendingSupportSpec,
    CbSplitIssuerVsBondRatingWedgeAndInternalCreditCutoffReport,
    CbSplitIssuerVsBondRatingWedgeAndInternalCreditCutoffSpec,
    evaluate_cb_pboc_sfisf_swap_and_buyback_relending_support,
    evaluate_cb_split_issuer_vs_bond_rating_wedge_and_internal_credit_cutoff,
};

pub use analytics::{
    CbControllingShareholderJudicialFreezeAuctionAndResetParalysisReport,
    CbControllingShareholderJudicialFreezeAuctionAndResetParalysisSpec,
    CbFractionalShareCashInLieuAndOddLotConversionOptimizationReport,
    CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec,
    evaluate_cb_controlling_shareholder_judicial_freeze_auction_and_reset_paralysis,
    evaluate_cb_fractional_share_cash_in_lieu_and_odd_lot_conversion_optimization,
};

pub use analytics::{
    CbHybridCampisiOptionGreeksAndClauseAttributionReport,
    CbHybridCampisiOptionGreeksAndClauseAttributionSpec,
    CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierReport,
    CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierSpec,
    evaluate_cb_hybrid_campisi_option_greeks_and_clause_attribution,
    evaluate_cb_post_delisting_neeq_custodial_confirmation_and_call_auction_tier,
};

pub use analytics::{
    CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalReport,
    CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalSpec,
    CbMandatoryConversionSuspensionWindowAndArbitrageLockReport,
    CbMandatoryConversionSuspensionWindowAndArbitrageLockSpec,
    evaluate_cb_exchange_regulatory_inquiry_letter_and_clause_proposal_withdrawal,
    evaluate_cb_mandatory_conversion_suspension_window_and_arbitrage_lock,
};

// Shared checked risk primitives for portfolio adapters without another dependency edge.
pub use ql_xva::{
    ChebyshevJet3D, ChebyshevJet3DOrder3, CheckedSensitivityImModel, SensitivityImFactor,
    SensitivityImScalar, SensitivityImStatus,
};
