//! A dependency-free terminal dashboard and umbrella SDK for ql-rs.

pub mod prelude;

mod tabs;
pub use tabs::*;
mod canvas;
pub use canvas::*;
mod scenario;
pub use scenario::*;
mod live_metrics;
mod workstation;
pub use workstation::*;

pub(crate) use ql_ad::Real;
pub(crate) use ql_commodities::{
    BessAnalyticalSdpDegradationStorageSpec, evaluate_bess_analytical_sdp_degradation_storage,
};
pub(crate) use ql_commodities::{
    BessSpec, CleanSparkDarkSpreadSpec, ClewlowStricklandSwaptionSpec, CommodityFuturesCurve,
    DegreeDayKind, GasStorageSpec, SchwartzSmith2F, SwingOptionSpec, TakeOrPayContractSpec,
    WeatherDerivativeSpec, kirk_spread_option, price_bess_arbitrage_dp,
    price_clean_spark_dark_spread, price_clewlow_strickland_strip_swaption, price_gas_storage,
    price_swing_option, price_take_or_pay_contract, price_weather_hdd_cdd_option,
};
#[allow(unused_imports)]
pub(crate) use ql_commodities::{
    EydelandWolyniecRampOutageVtaReport, EydelandWolyniecRampOutageVtaSpec,
    evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling,
};
#[allow(unused_imports)]
pub(crate) use ql_commodities::{
    WarinBaeuerleStorageRollingHedgeReport, WarinBaeuerleStorageRollingHedgeSpec,
    evaluate_warin_baeuerle_storage_rolling_hedge,
};
pub(crate) use ql_credit::{
    BaseCorrelationTrancheQuote, BlackCoxStructuralSpec, CalibratedCreditCurve, CdsQuote,
    CmCdsMarketModelSpec, CreditDefaultSwap, IsdaCdsEngine, JltRatingMigrationSpec,
    OKaneBespokeBaseCorrelationSpec, ProtectionSide, SurvivalProbabilityCurve,
    analyze_structural_credit_black_cox, bootstrap_base_correlation_curve,
    evaluate_jlt_rating_migration_credit, price_cmcds_market_model,
    price_okane_bespoke_tranche_and_student_t_basket,
};
pub(crate) use ql_credit::{
    FedsDeSpiegeleerAt1CocoDualTriggerSpec, evaluate_feds_despiegeleer_at1_coco_dual_trigger,
};
#[allow(unused_imports)]
pub(crate) use ql_credit::{
    LandoIsraelGeneratorLogarithmReport, LandoIsraelGeneratorLogarithmSpec,
    compute_lando_israel_generator_logarithm_and_migration,
};
#[allow(unused_imports)]
pub(crate) use ql_credit::{
    SchonbucherDefaultableRangeAccrualCapReport, SchonbucherDefaultableRangeAccrualCapSpec,
    evaluate_schonbucher_defaultable_range_accrual_and_spread_cap,
};
pub(crate) use ql_curves::{BcbsD368SixScenarioIrrbbSpec, evaluate_bcbs_d368_six_scenario_irrbb};
pub(crate) use ql_curves::{
    DiscountCurve, FlatForwardCurve, MonotoneConvexZeroCurve, YieldTermStructure,
};
#[allow(unused_imports)]
pub(crate) use ql_dml::{
    AgrawalBoydDifferentiableQpReport, AgrawalBoydDifferentiableQpSpec,
    solve_agrawal_boyd_differentiable_qp_layer,
};
#[allow(unused_imports)]
pub(crate) use ql_dml::{
    GilesCapriottiMultilevelMcAadReport, GilesCapriottiMultilevelMcAadSpec,
    evaluate_giles_capriotti_multilevel_mc_aad,
};
#[allow(unused_imports)]
pub(crate) use ql_dml::{
    GlassermanSaddlepointIsStratifiedLhsReport, GlassermanSaddlepointIsStratifiedLhsSpec,
    evaluate_glasserman_saddlepoint_is_and_stratified_lhs_aad,
};
pub(crate) use ql_dml::{
    HugeSavineDifferentialPcaSpec, evaluate_huge_savine_differential_pca_and_twin_dml,
};
pub(crate) use ql_exotics::{
    AtlasOptionSpec, BarrierOptionSpec, BarrierType as ExoticBarrierType, EverestOptionSpec,
    ExcursionClockKind, FiniteCapTimerOptionSpec, GammaSwapAndVarOptionSpec, MonitoringFrequency,
    ParisianBarrierOptionSpec, VarianceSwapStrikeQuote, WorstOfAutocallableSpec,
    price_atlas_option_mc_ad, price_barrier_option, price_capped_timer_option_quadrature,
    price_everest_option_mc_ad, price_gamma_swap_and_variance_option, price_parisian_option_mc_ad,
    price_worst_of_autocallable,
};
pub(crate) use ql_exotics::{
    ChoiLiDengMultiAssetSpreadBasketSpec, evaluate_choi_li_deng_multi_asset_spread_basket,
};
#[allow(unused_imports)]
pub(crate) use ql_exotics::{
    CurranRogersShiArithmeticAsianReport, CurranRogersShiArithmeticAsianSpec,
    price_curran_rogers_shi_arithmetic_asian,
};
#[allow(unused_imports)]
pub(crate) use ql_exotics::{
    HeynenKatPartialFractionalLookbackReport, HeynenKatPartialFractionalLookbackSpec,
    evaluate_heynen_kat_partial_fractional_lookback_and_extreme_spread,
};
#[allow(unused_imports)]
pub(crate) use ql_exotics::{
    SheppShiryaevShrevePerpetualRussianReport, SheppShiryaevShrevePerpetualRussianSpec,
    price_shepp_shiryaev_shreve_perpetual_russian_and_mckean,
};
#[allow(unused_imports)]
pub(crate) use ql_fixed_income::{
    AcharyaFedsBankRunAndCocoReport, AcharyaFedsBankRunAndCocoSpec,
    analyze_acharya_feds_bank_run_and_optimal_coco,
};
pub(crate) use ql_fixed_income::{
    AfvConvertibleBondSpec, BondAssetSwapSpec, CallableBondOasSpec, CmoTrancheSpec,
    CmoWaterfallSpec, CocoBondSpec, CocoTriggerPayoff, ConvertibleBondSpec,
    DeSpiegeleerCoCoMandatoryConvSpec, MbsBurnoutOasSpec, NelsonSiegelSvensson,
    SpecifiedPoolMbsSpec, TbaDollarRollSpec, TreasuryFutureDeliverable, TreasuryFuturesBasketSpec,
    TuckmanKeyRateDurationSpec, analyze_bond_asset_swap_and_z_spread, analyze_callable_bond_oas_ad,
    analyze_mbs_burnout_oas_ad, analyze_tba_dollar_roll, analyze_treasury_futures_ctd,
    analyze_tuckman_key_rate_durations_and_pca_hedge, price_cmo_waterfall, price_coco_bond_ds,
    price_convertible_bond_afv_pde, price_convertible_bond_tf,
    price_despiegeleer_coco_and_mandatory_convertible, price_specified_pool_mbs,
};
#[allow(unused_imports)]
pub(crate) use ql_fixed_income::{
    KoziolAsquithFasbStrategicConvertibleReport, KoziolAsquithFasbStrategicConvertibleSpec,
    VeronesiFabozziConvexityPrepaymentReport, VeronesiFabozziConvexityPrepaymentSpec,
    evaluate_koziol_asquith_fasb_strategic_convertible,
    evaluate_veronesi_fabozzi_futures_convexity_and_prepayment,
};
#[allow(unused_imports)]
pub(crate) use ql_fixed_income::{
    TuckmanBurghardtTreasuryWildcardBasisReport, TuckmanBurghardtTreasuryWildcardBasisSpec,
    evaluate_tuckman_burghardt_treasury_wildcard_and_ctd_switch,
};
pub(crate) use ql_fx::{
    BaranBianchettiMtmXccyBasisSpec, evaluate_baran_bianchetti_mtm_xccy_basis_swap,
};
pub(crate) use ql_fx::{
    ConstNotionalXccs, FxAccumulatorSpec, FxKikoOptionSpec, FxSmileQuote, FxTarfCapConvention,
    FxTarfSpec, FxVannaVolgaSmile, FxWindowBarrierSpec, MtmResettingXccs, PrdcNoteSpec,
    WystupFxStructuredProductSpec, evaluate_wystup_fx_accumulator_and_dcd,
    garman_kohlhagen_spot_delta, price_fx_accumulator_strip_no_ko, price_fx_kiko_option,
    price_fx_tarf_mc_ad, price_fx_window_barrier_option, price_mtm_resetting_xccs,
    price_prdc_note_hybrid,
};
#[allow(unused_imports)]
pub(crate) use ql_fx::{
    CrossCurrencyConvertibleWarrantReport, CrossCurrencyConvertibleWarrantSpec,
    price_cross_currency_convertible_and_warrant_bond,
};
#[allow(unused_imports)]
pub(crate) use ql_fx::{
    WystupPivotTarfCorridorReport, WystupPivotTarfCorridorSpec,
    evaluate_wystup_pivot_tarf_and_corridor_strip,
};
pub(crate) use ql_inflation::{
    BrigoMercurioInflationMarketModelSpec, CalibratedInflationCurve, JarrowYildirimParams,
    MultiplicativeSeasonality, YoYInflationCapFloor, YoYInflationCapFloorType, ZciisCapFloorSpec,
    ZeroCouponInflationSwap, ZeroInflationCurve, price_brigo_mercurio_yoy_and_lpi_market_model,
    price_yoy_capfloor_jarrow_yildirim, price_zciis_capfloor_jarrow_yildirim,
};
#[allow(unused_imports)]
pub(crate) use ql_inflation::{
    CochraneFiscalTheoryPriceLevelReport, CochraneFiscalTheoryPriceLevelSpec,
    evaluate_cochrane_ftpl_and_maturity_inflation_smoothing,
};
pub(crate) use ql_instruments::{BaroneAdesiWhaleyEngine, OptionType, SwapType, VanillaSwapSpec};
pub(crate) use ql_levy::{
    CgmyProcess, VarianceGamma, cos_levy_price, evaluate_cgmy_fractional_fft_and_pide,
};
#[allow(unused_imports)]
pub(crate) use ql_levy::{
    ContTankovBatesSvjPideReport, ContTankovBatesSvjPideSpec,
    evaluate_cont_tankov_bates_svj_characteristic_and_pide,
};
pub(crate) use ql_models::rough::{
    QuadraticRoughHestonParams, RoughBergomiParams, qrh_implied_vol_expansion,
    rbergomi_hybrid_mc_price,
};
pub(crate) use ql_models::{
    AndreasenHugeGridSpec, BatesParams, Bergomi2FParams, DoubleHestonParams, HestonParams,
    HullWhite1F, LiftedHestonParams, MixedRoughBergomiVixSpec, QuinticOuParams,
    bergomi_2f_implied_vol_bg, double_heston_cos_price, evaluate_mixed_rough_bergomi_vix,
    evaluate_quintic_ou_spx_vix, heston_bates_vix_future_and_option_price,
    interpolate_andreasen_huge_call, lifted_heston_cos_price,
    local_vol::{ZabrParams, evaluate_zabr_smile},
    rough::{GuyonPdvParams, pdv_implied_vol_expansion},
    solve_andreasen_huge_step,
};
#[allow(unused_imports)]
pub(crate) use ql_models::{
    CarmonaDelarueMeanFieldSystemicReport, CarmonaDelarueMeanFieldSystemicSpec,
    solve_carmona_delarue_mean_field_systemic_interbank_game,
};
#[allow(unused_imports)]
pub(crate) use ql_models::{
    DoubleHestonKernelSlvReport, DoubleHestonKernelSlvSpec,
    evaluate_double_heston_cumulants_and_kernel_slv,
};
pub(crate) use ql_models::{
    JacquierDeepRoughVolSurrogateSpec, evaluate_jacquier_chebyshev_rough_vol_surrogate,
};
pub(crate) use ql_portfolio::{
    AlfonsiFruthSchiedLobSpec, BoxConstrainedMarkowitzSpec, DarkLitRoutingSpec, EntropyPoolingSpec,
    ExpectileRiskAndPortfolioSpec, IdzorekBlackLittermanSpec, KellyAllocationSpec, MarketSnapshot,
    ObizhaevaWangSpec, PortfolioDag, PortfolioRiskSummary, PortfolioTrade, RobustMarkowitzSpec,
    box_constrained_markowitz_weights, effective_number_of_bets_minimum_torsion,
    entropy_pooling_posterior, equal_risk_contribution_weights,
    evaluate_and_optimize_expectile_portfolio, gerber_covariance_matrix,
    hierarchical_risk_parity_weights, idzorek_black_litterman_posterior,
    kelly_fractional_allocation, nested_clustered_optimization_weights, obizhaeva_wang_execution,
    optimal_dark_lit_execution, robust_markowitz_weights, solve_alfonsi_fruth_schied_lob_execution,
};
pub(crate) use ql_portfolio::{
    AvellanedaStoikovMmSpec, MeanCdarPortfolioSpec, SchurHrpSpec, conditional_drawdown_at_risk,
    entropic_value_at_risk, factor_risk_attribution, gaussian_expected_shortfall,
    oas_and_nonlinear_shrinkage_covariance, optimize_mean_cdar_portfolio, schur_complementary_hrp,
    solve_avellaneda_stoikov_market_making,
};
#[allow(unused_imports)]
pub(crate) use ql_portfolio::{
    BussetiBoydRiskConstrainedKellyReport, BussetiBoydRiskConstrainedKellySpec,
    HarrisRollCorwinSchultzMicrostructureReport, HarrisRollCorwinSchultzMicrostructureSpec,
    analyze_harris_roll_corwin_schultz_microstructure, solve_busseti_boyd_risk_constrained_kelly,
};
#[allow(unused_imports)]
pub(crate) use ql_portfolio::{
    CarteaJaimungalPenalvaLobFillHjbReport, CarteaJaimungalPenalvaLobFillHjbSpec,
    GrinoldQianChristophersonAlphaDecayReport, GrinoldQianChristophersonAlphaDecaySpec,
    MadhavanAbnerHillEtfApArbitrageReport, MadhavanAbnerHillEtfApArbitrageSpec,
    evaluate_grinold_qian_christopherson_ic_decay_and_timing,
    evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha,
    solve_cartea_jaimungal_penalva_lob_fill_hjb,
};
#[allow(unused_imports)]
pub(crate) use ql_portfolio::{
    EngleRussellAcdTradeDurationReport, EngleRussellAcdTradeDurationSpec,
    GrinoldKahnClarkeFundamentalLawReport, GrinoldKahnClarkeFundamentalLawSpec,
    HarveyLiuZhuMultipleTestingSharpeReport, HarveyLiuZhuMultipleTestingSharpeSpec,
    evaluate_engle_russell_acd_trade_duration_and_hazard,
    evaluate_grinold_kahn_clarke_fundamental_law,
    evaluate_harvey_liu_zhu_multiple_testing_and_mintrl,
};
pub(crate) use ql_portfolio::{
    FollmerSchiedGennaioliDiagnosticRiskSpec, MitchellPedersenKratzDarkPoolSpiralSpec,
    evaluate_follmer_schied_convex_risk_and_diagnostic_expectations,
    evaluate_mitchell_pedersen_slow_capital_and_kratz_dark_pool,
};
pub(crate) use ql_rates::{
    BermudanSwaption, CheyetteSwaptionSpec, EuropeanSwaption, G2PlusPlus,
    HullWhiteBermudanTreeEngine, MarkovFunctionalSwaptionSpec, RfrCapletSpec, RfrRateType,
    SinhOuRfrCapletSpec, SwaptionSettlement, TenorBasisSwapSpec,
    price_cheyette_swaption_markov_projection, price_markov_functional_1f,
    price_sinh_ou_rfr_caplet, price_tenor_basis_swap, willems_backward_sabr_caplet_price,
};
#[allow(unused_imports)]
pub(crate) use ql_rates::{
    BrigoMercurioG2TwistSwaptionReport, BrigoMercurioG2TwistSwaptionSpec,
    price_brigo_mercurio_g2_twist_and_swaption,
};
#[allow(unused_imports)]
pub(crate) use ql_rates::{
    HuntKennedyMarkovFunctionalReport, HuntKennedyMarkovFunctionalSpec,
    evaluate_hunt_kennedy_markov_functional_range_accrual,
};
pub(crate) use ql_rates::{
    TurfusWillemsRfrInArrearsSmileSpec, evaluate_turfus_willems_rfr_in_arrears_caplet_smile,
};
pub(crate) use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period};
#[allow(unused_imports)]
pub(crate) use ql_vol::{
    BergomiForwardStartNapoleonVolReport, BergomiForwardStartNapoleonVolSpec,
    evaluate_bergomi_forward_start_smile_and_napoleon_convexity,
};
pub(crate) use ql_vol::{
    BourgeyGatheralBergomiGuyonSmileSpec, evaluate_bourgey_gatheral_bergomi_guyon_expansion,
};
pub(crate) use ql_vol::{
    CalibratedSabrSmile, FreeBoundarySabrParams, SmileStrikeQuote, ThirdOrderSpeedVolExpansionSpec,
    evaluate_free_boundary_sabr, evaluate_third_order_speed_vol_expansion, implied_black_vol,
};
#[allow(unused_imports)]
pub(crate) use ql_vol::{
    GatheralDemeterfiCorridorVarianceSkewReport, GatheralDemeterfiCorridorVarianceSkewSpec,
    evaluate_gatheral_demeterfi_corridor_variance_and_skew,
};
#[allow(unused_imports)]
pub(crate) use ql_vol::{
    MingoneGlobalArbitrageFreeEssviReport, MingoneGlobalArbitrageFreeEssviSpec,
    evaluate_mingone_global_arbitrage_free_essvi,
};
#[allow(unused_imports)]
pub(crate) use ql_xva::{
    AlbaneseCrepeyMporBalanceSheetReport, AlbaneseCrepeyMporBalanceSheetSpec,
    compute_albanese_crepey_mpor_and_balance_sheet_xva,
};
pub(crate) use ql_xva::{
    AlbaneseCrepeyZeronBalanceSheetXvaSpec, evaluate_albanese_crepey_zeron_balance_sheet_xva,
};
pub(crate) use ql_xva::{
    BaCvaCounterpartySpec, BaCvaPortfolioSpec, BaCvaSingleNameHedge, DynamicSimmMvaSpec,
    MultiCurrencyCsaSpec, NettingSetSwap, SaCcrAssetClass, SaCcrNettingSet, SaCcrTrade, SimmBucket,
    TurlakovWwrSpec, compute_ba_cva_capital, compute_dynamic_simm_mva_and_spike, compute_frtb_sa,
    compute_isda_simm, compute_isda_simm_6_risk_classes, compute_multicurrency_ctd_colva,
    compute_sa_ccr_ead, compute_turlakov_wwr_cva_fva, compute_xva, expected_positive_exposure,
    potential_future_exposure, simulate_hw1f_exposure_cube,
};
#[allow(unused_imports)]
pub(crate) use ql_xva::{
    BcbsD424OutputFloorAndSmaOpRiskReport, BcbsD424OutputFloorAndSmaOpRiskSpec,
    evaluate_bcbs_d424_output_floor_and_sma_op_risk,
};
#[allow(unused_imports)]
pub(crate) use ql_xva::{
    GreenFrtbCvaHedgeCapitalReport, GreenFrtbCvaHedgeCapitalSpec,
    evaluate_green_frtb_cva_hedge_relief_and_kva,
};
pub(crate) use std::fmt::Write as FmtWrite;
pub(crate) use std::sync::Arc;
pub(crate) use std::time::Instant;

const BRAILLE_DOTS: [[u32; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];

#[cfg(test)]
mod tests;
