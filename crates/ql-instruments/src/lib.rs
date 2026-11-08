#![feature(portable_simd)]
pub mod american;
pub mod bond;
pub mod equity;
pub mod legs;
pub mod options;
pub mod pde1d;
pub mod swap;
pub use american::*;
pub use bond::*;
pub use bond::{
    AfvEquityLinkedHazardConvertibleReport, AfvEquityLinkedHazardConvertibleSpec,
    AndersenBuffumCreditEquitySkewCalibrationReport, AndersenBuffumCreditEquitySkewCalibrationSpec,
    AsquithNyborgOptimalCallDelayConvertibleReport, AsquithNyborgOptimalCallDelayConvertibleSpec,
    AyacheForsythVetzalConvertibleLatticeReport, AyacheForsythVetzalConvertibleLatticeSpec,
    BrennanSchwartzTwoFactorConvertibleReport, BrennanSchwartzTwoFactorConvertibleSpec,
    DeSpiegeleerAscotConvertibleAssetSwapReport, DeSpiegeleerAscotConvertibleAssetSwapSpec,
    DeSpiegeleerBarrierReverseConvertibleReport, DeSpiegeleerBarrierReverseConvertibleSpec,
    DeSpiegeleerCrossCurrencyConvertibleReport, DeSpiegeleerCrossCurrencyConvertibleSpec,
    DeSpiegeleerIndentureProtectionConvertibleReport,
    DeSpiegeleerIndentureProtectionConvertibleSpec, DeSpiegeleerMandatoryDecsConvertibleReport,
    DeSpiegeleerMandatoryDecsConvertibleSpec, DeSpiegeleerResetConvertibleDecompositionReport,
    DeSpiegeleerResetConvertibleDecompositionSpec, DeSpiegeleerSoftCallExcursionConvertibleReport,
    DeSpiegeleerSoftCallExcursionConvertibleSpec, IngersollStructuralConvertibleReport,
    IngersollStructuralConvertibleSpec, LelandEndogenousDefaultConvertibleReport,
    LelandEndogenousDefaultConvertibleSpec, SteinMayersSequentialConvertibleFinancingReport,
    SteinMayersSequentialConvertibleFinancingSpec, TsiveriotisFernandesCoupledCocbStepReport,
    TsiveriotisFernandesCoupledCocbStepSpec, evaluate_afv_equity_linked_default_convertible_step,
    evaluate_andersen_buffum_credit_equity_skew_calibration,
    evaluate_ascot_convertible_asset_swap_decomposition,
    evaluate_asquith_nyborg_optimal_call_delay_convertible,
    evaluate_ayache_forsyth_vetzal_convertible_lattice,
    evaluate_barrier_reverse_convertible_decomposition,
    evaluate_brennan_schwartz_two_factor_convertible,
    evaluate_cross_currency_convertible_quanto_and_composite,
    evaluate_de_spiegeleer_indenture_protection_convertible,
    evaluate_de_spiegeleer_soft_call_excursion_convertible,
    evaluate_ingersoll_structural_convertible, evaluate_leland_endogenous_default_convertible,
    evaluate_mandatory_decs_convertible_collar_decomposition,
    evaluate_reset_convertible_cliquet_decomposition,
    evaluate_stein_mayers_sequential_convertible_financing,
    evaluate_tsiveriotis_fernandes_coupled_cocb_step,
};
pub use bond::{
    AmmannKindWildeConvertibleUnderpricingReport, AmmannKindWildeConvertibleUnderpricingSpec,
    evaluate_convertible_implied_volatility_and_underpricing_spread,
};
pub use bond::{
    CalamosConvertibleCreditBasisTermStructureReport,
    CalamosConvertibleCreditBasisTermStructureSpec,
    evaluate_calamos_convertible_credit_basis_term_structure,
};
pub use bond::{
    CornelliYoshaConvertibleMilestoneAntiDilutionReport,
    CornelliYoshaConvertibleMilestoneAntiDilutionSpec,
    evaluate_convertible_milestone_anti_dilution_ratchet,
};
pub use bond::{
    DavisLischkaJumpToDefaultEtaConvertibleReport, DavisLischkaJumpToDefaultEtaConvertibleSpec,
    evaluate_jump_to_default_eta_collapse_convertible,
};
pub use bond::{
    DeSpiegeleerCallableAssetSwapAscotRepoReport, DeSpiegeleerCallableAssetSwapAscotRepoSpec,
    evaluate_callable_asset_swap_ascot_repo_carry,
};
pub use bond::{
    DeSpiegeleerContingentCouponTaxConvertibleReport,
    DeSpiegeleerContingentCouponTaxConvertibleSpec,
    evaluate_contingent_coupon_tax_shield_convertible,
};
pub use bond::{
    DeSpiegeleerCreditEquityCrossGammaHedgeReport, DeSpiegeleerCreditEquityCrossGammaHedgeSpec,
    evaluate_convertible_credit_equity_cross_gamma_and_shadow_delta,
};
pub use bond::{
    DeSpiegeleerDividendPassThroughConvertibleReport,
    DeSpiegeleerDividendPassThroughConvertibleSpec,
    evaluate_dividend_pass_through_vs_ratchet_convertible,
};
pub use bond::{
    DeSpiegeleerExchangeableBondCorrelationReport, DeSpiegeleerExchangeableBondCorrelationSpec,
    evaluate_exchangeable_bond_bivariate_credit_correlation,
};
pub use bond::{
    DeSpiegeleerGammaScalpingBandwidthConvertibleReport,
    DeSpiegeleerGammaScalpingBandwidthConvertibleSpec,
    evaluate_convertible_gamma_scalping_and_rehedging_bandwidth,
};
pub use bond::{
    DeSpiegeleerMakeWholeTakeoverGridConvertibleReport,
    DeSpiegeleerMakeWholeTakeoverGridConvertibleSpec,
    evaluate_make_whole_takeover_grid_convertible,
};
pub use bond::{
    DeSpiegeleerNetShareSettledConvertibleReport, DeSpiegeleerNetShareSettledConvertibleSpec,
    evaluate_net_share_settled_convertible_and_eps_dilution,
};
pub use bond::{
    DeSpiegeleerPuttableConvertibleFloorReport, DeSpiegeleerPuttableConvertibleFloorSpec,
    evaluate_puttable_convertible_hard_vs_soft_put_floor,
};
pub use bond::{
    DeSpiegeleerScrewClauseAccruedConversionReport, DeSpiegeleerScrewClauseAccruedConversionSpec,
    evaluate_de_spiegeleer_screw_clause_accrued_conversion,
};
pub use bond::{
    DeSpiegeleerStockBorrowRecallConvertibleReport, DeSpiegeleerStockBorrowRecallConvertibleSpec,
    evaluate_stock_borrow_recall_convertible_arbitrage,
};
pub use bond::{
    DeSpiegeleerSustainabilityKpiConvertibleReport, DeSpiegeleerSustainabilityKpiConvertibleSpec,
    evaluate_sustainability_kpi_step_up_convertible,
};
pub use bond::{
    DeSpiegeleerWarrantBondVsConvertibleDecompositionReport,
    DeSpiegeleerWarrantBondVsConvertibleDecompositionSpec,
    evaluate_warrant_bond_vs_embedded_convertible_decomposition,
};
pub use bond::{
    GertnerScharfsteinDistressedConvertibleExchangeReport,
    GertnerScharfsteinDistressedConvertibleExchangeSpec,
    evaluate_distressed_convertible_exchange_and_uptiering,
};
pub use bond::{
    GreenAssetSubstitutionConvertibleWarrantReport, GreenAssetSubstitutionConvertibleWarrantSpec,
    evaluate_green_asset_substitution_convertible_agency,
};
pub use bond::{
    HenrikssonMertonConvertibleAsymmetryReport, HenrikssonMertonConvertibleAsymmetrySpec,
    evaluate_henriksson_merton_convertible_asymmetry_and_capture,
};
pub use bond::{
    HillionVermaelenDeathSpiralConvertibleReport, HillionVermaelenDeathSpiralConvertibleSpec,
    evaluate_hillion_vermaelen_death_spiral_convertible,
};
pub use bond::{
    LauKwokSoftCallNoticeWindowConvertibleReport, LauKwokSoftCallNoticeWindowConvertibleSpec,
    evaluate_soft_call_window_and_notice_period_convertible,
};
pub use bond::{
    McConnellSchwartzLyonContingentConvertibleReport,
    McConnellSchwartzLyonContingentConvertibleSpec,
    evaluate_mcconnell_schwartz_lyon_contingent_convertible,
};
pub use bond::{
    MyersKorkeamakiConvertibleOverhangTaxReport, MyersKorkeamakiConvertibleOverhangTaxSpec,
    evaluate_convertible_debt_overhang_and_contingent_interest_tax_shield,
};
pub use bond::{
    NelkenDualCurrencyFxResetConvertibleReport, NelkenDualCurrencyFxResetConvertibleSpec,
    evaluate_dual_currency_fx_reset_convertible,
};
pub use equity::*;
pub use legs::*;
pub use options::*;
pub use pde1d::*;
pub use swap::*;

pub use bond::{
    NelkenMultiDatePutScheduleConvertibleReport, NelkenMultiDatePutScheduleConvertibleSpec,
    evaluate_multi_date_put_schedule_convertible,
};

pub use bond::{
    NelkenContingentConversionThresholdReport, NelkenContingentConversionThresholdSpec,
    evaluate_contingent_conversion_upside_threshold_convertible,
};

pub use bond::{
    ConnollyMertonJumpDiffusionConvertibleReport, ConnollyMertonJumpDiffusionConvertibleSpec,
    evaluate_merton_jump_diffusion_convertible_smile,
};

pub use bond::{
    NelkenFloatingVwapFloorConvertibleReport, NelkenFloatingVwapFloorConvertibleSpec,
    evaluate_floating_vwap_floor_convertible,
};

pub use bond::{
    CalamosDividendBreakEvenConvertibleReport, CalamosDividendBreakEvenConvertibleSpec,
    evaluate_convertible_yield_advantage_and_dividend_pass_through,
};

pub use bond::{
    DeSpiegeleerRatingStepUpRatchetConvertibleReport,
    DeSpiegeleerRatingStepUpRatchetConvertibleSpec,
    evaluate_rating_downgrade_step_up_ratchet_convertible,
};

pub use bond::{
    DeSpiegeleerCrossCurrencyAscotReport, DeSpiegeleerCrossCurrencyAscotSpec,
    evaluate_cross_currency_convertible_asset_swap,
};

pub use bond::{
    BrennanSchwartzSinkingFundConvertibleReport, BrennanSchwartzSinkingFundConvertibleSpec,
    evaluate_sinking_fund_amortizing_convertible,
};

pub use bond::{
    TsiveriotisAfvRecoveryConventionConvertibleReport,
    TsiveriotisAfvRecoveryConventionConvertibleSpec,
    evaluate_convertible_recovery_convention_wedge,
};

pub use bond::{
    NyborgCallForcingUnderwritingConvertibleReport, NyborgCallForcingUnderwritingConvertibleSpec,
    evaluate_convertible_call_forcing_underwriting_standby,
};

pub use bond::{
    KimuraShinoharaDiscreteLookbackResetConvertibleReport,
    KimuraShinoharaDiscreteLookbackResetConvertibleSpec,
    evaluate_discrete_window_lookback_reset_convertible,
};

pub use bond::{
    BhattacharyaConvertibleCdsAssetSwapBasisReport, BhattacharyaConvertibleCdsAssetSwapBasisSpec,
    evaluate_convertible_cds_ascot_credit_arbitrage_basis,
};

pub use bond::{
    MayersSequentialFinancingConvertibleReport, MayersSequentialFinancingConvertibleSpec,
    evaluate_mayers_sequential_financing_convertible_option,
};

pub use bond::{
    DeSpiegeleerCrossCurrencyQuantoConvertibleReport,
    DeSpiegeleerCrossCurrencyQuantoConvertibleSpec,
    evaluate_cross_currency_quanto_convertible_bond,
};

pub use bond::{
    ChemmanurSimonyanSignalingConvertibleReport, ChemmanurSimonyanSignalingConvertibleSpec,
    ChemmanurSimonyanSignibleConvertibleReport,
    evaluate_asymmetric_information_signaling_convertible,
};

pub use bond::{
    LewisVerwijmerenNetShareConvertibleReport, LewisVerwijmerenNetShareConvertibleSpec,
    evaluate_net_share_settled_instrument_x_convertible,
};

pub use bond::{
    LoncarskiConvertibleArbitrageAssetSwapReport, LoncarskiConvertibleArbitrageAssetSwapSpec,
    evaluate_convertible_arbitrage_asset_swap_and_gamma_carry,
};

pub use bond::{
    DeSpiegeleerStepUpDividendPassThroughConvertibleReport,
    DeSpiegeleerStepUpDividendPassThroughConvertibleSpec,
    evaluate_step_up_coupon_and_dividend_pass_through_convertible,
};

pub use bond::{
    KorkeamakiContingentConversionGateConvertibleReport,
    KorkeamakiContingentConversionGateConvertibleSpec,
    evaluate_korkeamaki_contingent_conversion_gate_convertible,
};

pub use bond::{
    LewisRogalskiSewardConvertibleMenuReport, LewisRogalskiSewardConvertibleMenuSpec,
    evaluate_lewis_rogalski_seward_convertible_design_menu,
};

pub use bond::{
    MitchellPulvinoConvertibleFireSaleReport, MitchellPulvinoConvertibleFireSaleSpec,
    evaluate_convertible_arbitrage_fire_sale_dislocation,
};

pub use bond::{
    BosVandermarkPreDividendAmericanConvertibleReport,
    BosVandermarkPreDividendAmericanConvertibleSpec,
    evaluate_bos_vandermark_pre_dividend_american_convertible,
};

pub use bond::{
    DeSpiegeleerPutCallCreditParityBridgeReport, DeSpiegeleerPutCallCreditParityBridgeSpec,
    evaluate_convertible_put_call_credit_parity_and_implied_spread_bridge,
};

pub use bond::{
    DeSpiegeleerContingentPaymentCopaConvertibleReport,
    DeSpiegeleerContingentPaymentCopaConvertibleSpec, evaluate_contingent_payment_copa_convertible,
};

pub use bond::{
    DeSpiegeleerMultiFactorReturnAttributionReport, DeSpiegeleerMultiFactorReturnAttributionSpec,
    evaluate_convertible_multi_factor_return_attribution,
};

pub use bond::{
    SteinBackdoorEquitySignalingIssuanceReport, SteinBackdoorEquitySignalingIssuanceSpec,
    evaluate_stein_backdoor_equity_signaling_and_issuance,
};

pub use bond::{
    MayersSequentialFinancingRealOptionConvertibleReport,
    MayersSequentialFinancingRealOptionConvertibleSpec,
    evaluate_mayers_sequential_financing_convertible,
};

pub use bond::{
    ChoiGetmanskyConvertibleArbitrageIssuanceImpactReport,
    ChoiGetmanskyConvertibleArbitrageIssuanceImpactSpec,
    evaluate_choi_getmansky_convertible_issuance_arbitrage_impact,
};

pub use bond::{
    DeSpiegeleerRatingAgencyEquityCreditConvertibleReport,
    DeSpiegeleerRatingAgencyEquityCreditConvertibleSpec,
    evaluate_rating_agency_equity_credit_and_hybrid_wacc,
};

pub use bond::{
    MitchellPulvinoConvertibleDeleveragingSpiralReport,
    MitchellPulvinoConvertibleDeleveragingSpiralSpec,
    evaluate_convertible_deleveraging_funding_liquidity_spiral,
};

pub use bond::{
    GrundyVerwijmerenDividendProtectedCallDelayReport,
    GrundyVerwijmerenDividendProtectedCallDelaySpec,
    evaluate_grundy_verwijmeren_dividend_protected_call_delay,
};
