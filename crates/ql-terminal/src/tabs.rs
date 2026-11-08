/// Logical workstation tabs.  The dashboard remains headless and printable,
/// while callers can use this stable enumeration to select a domain view.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TabId {
    Market,
    Rates,
    Credit,
    Inflation,
    Fx,
    Equities,
    Volatility,
    Xva,
    Portfolio,
    Exotics,
    Commodities,
    Levy,
    FixedIncome,
    MonteCarlo,
    Analytics,
    Blotter,
    AmericanHybrid,
    BlRiskParity,
    BermudanVolIft,
    SaCcrSwingQp,
    SlvRoughWorstOf,
    FrtbCvarExecution,
    MonotoneConvexVixParisianRobust,
    DoubleHestonTarfCocoHrp,
    JyInflationTbaBergomiNco,
    CheyetteCmoQrhBaseCorrCdar,
    AswMf1fAndreasenHugeBessEp,
    MtmXccsColvaZabrPdvWeatherEnb,
    BurnoutCmcdsQuinticAfvCsSchur,
    SinHouMbRBergomiChoiAfsExpectile,
    MonotoneConvexClarkSaccrRvolCartea,
    KrdLpiCocoBergomi2fCgmyGueantMeucci,
    RkhsFmmVvLsvJltCtdQrhParisianAidNco,
    MbsIoPoRmvMoXvaDilutionSigGarchPot,
    KalmanRtsVecmHjSdfIfrs9CptHasbrouck,
    MfRatesWildcardCtdPivotTarfBergomi,
    CochraneFtplG2TwistEssviOffshoreCb,
    BcbsIrrbbTurfusRfrBaranMtmBourgeyBg,
    VeronesiConvLandoGenGatheralCorridor,
    RomerTaylorDamodaranCrpChristoffersenVar,
    FabozziKrdCmoPacAsquithCbAsc470Colva,
    CheyetteCapletAdbNdirsZabrQrhCmcdsAdi,
    RebonatoCmsLelandToftAscotPoolRollRie,
    TuckmanRepoBkFvaDecsIoPoKylePinGjrLppl,
    HaganWestCtdSwitchAfvCbKthDefaultSaCva,
    BrigoCsaCtdCallableOasJltCorridorLsm,
    BrigoNssKrdTipsFloorRmvTriangleStickyLv,
    HaganWestTensionPacCmoFamaMacBethAsviBgk,
    BrigoXccyMtmSpecPoolMarshallOlkinVixVvix,
    BrigoOisFallbackCollaredFrnCdsFepSparkPrdc,
    AndersenCmsSpecialRepoCdsUpfrontSsrKvaCrack,
    DarbyshireStepOisCbSoftCallCdxSkewMalzFly,
    HenrardTenorBasisMsrRecaptureCdoBaseCorrKiko,
    BrigoDiffSwapCallableMuniBkmSkewBreakCva,
    AndersenSofrFutHayreMbsPedersenCdxDupireLv,
    LittermanScheinkmanPcaFlyTfSplitCbDoubleTCdoLeeWings,
    PiterbargCollateralOptTuckmanRolldownMertonKmvBartlettSabr,
    GswSvenssonCurveFabozziMbsEsfVasicekGordyIrbCarrWuVol,
    KimWrightShadowBrennanSchwartzCbDuffieSingletonRmvFukasawaGamma,
    JpsUnspannedMacroKalotayRefundingHullWhiteNtdDermanSticky,
    LyashenkoFmmCapletTuckmanCpiSeasonalityBrigoAlfonsiCirFouqueSv,
    JszCanonicalGdtsmTsiveriotisFernandesCbLaurentGregoryCdoBroadieJainVarswap,
    BianchettiTwoCurveQuantoBdtCallableBondSchonbucherCdsSwaptionBatesSvj,
    AndersenPiterbargCmsSpreadFabozziZBondCmoDuffieGarleanuAffineCdoCarrLee,
    PiterbargCtdCollateralTuckmanMakeWholeBondBrigoMoriniCmcdsHaganShiftedSabr,
    MercurioFvaMultiCurveSwapIngersollContingentCallCbHullWhiteImpliedCopulaCdoGatheralJacquierSviJw,
    AmetranoBianchettiTenorBasisFabozziHayreIoPoStripHullBrigoWwrCdsBossensVannaVolgaBarrier,
    SmithWilsonUfrKalotayWilliamsFabozziCallableSchonbucherClaytonCdoBuehlerVarianceCurve,
    McCullochTaxCurveAndersenBuffumCbOkaneRecoveryLockCdsDermanKaniImpliedTree,
    HaganWestMonotoneConvexFabozziEffectiveDurationOasFryeAltmanDownturnLgdGatheralJacquierSviArbitrage,
    MercurioRussoIborOisBasisJarrowYildirimYoyInflationDuffieLandoHybridCdsBayerFrizGatheralRoughSkew,
    FilipovicLarssonTrolleLinearRationalDuffieKrishnamurthySpecialRepoDuffieSaitaWangStochasticDefaultCarrMadanNeubergerLogContract,
    LyashenkoMercurioRfrInArrearsPennacchiSundaresanCocoAt1PedersenBrigoCdsIndexFepBroadieJainSeppSvjVolswap,
    CieslakPovalaTrendInflationCycleGabaixKrishnamurthyVigneronMbsOasErraisGieseckeGoldbergHawkesCreditMartinBondarenkoSvixLowerBound,
    BianchettiMercurioMultiCurveFraQuantoAcharyaAmihudBharathLiquidityStressBrigoAlfonsiCorrelatedCirCdsFukasawaAsymptoticSkewVarswap,
    HansonSteinGreenwoodVayanosDurationSupplyFleckensteinLongstaffLustigTipsPuzzleCollinDufresneGoldsteinYangSuperSeniorCdoTodorovOptionSpotVolatility,
    KlinglerSyrstadSofrRepoSpikeLongstaffMithalNeisCdsBondBasisPanSingletonSovereignCdsMedvedevScailletShortMaturitySmile,
    BauerRudebuschQeSignalingBoyarchenkoFusterLuccaMbsOasAzizpourGieseckeSchwenklerDefaultClusteringBollerslevTodorovJumpFear,
    GurkaynakSackSwansonFomcPathBaoPanWangBondIlliquidityCollinDufresneGoldsteinMartinCreditDeterminantsAndersenFusariTodorovLeftTail,
    NakamuraSteinssonFomcInfoDickNielsenFeldhutterLandoIlliquidityBerndtDuffieCreditPremiaChristoffersenHestonJacobsVarianceKernel,
    WrightInflationUncertaintyDamicoFanKitsulTipsLiquidityCulpNozawaVeronesiPseudoFirmBollerslevTodorovXuTailPredictability,
    DuffieSingletonSwapSpreadChenLesmondWeiLotIlliquidityGieseckeLongstaffSchaeferStrebulaevDefaultRegimeDrechslerYaronUncertaintyJumpVrp,
    BikbovChernovMacroYieldKrishnamurthyVissingJorgensenTreasuryConvenienceBhamraKuehnStrebulaevCreditEquityPanImplicitJumpFearVrp,
    AngPiazzesiMacroVarHeKellyManelaIntermediaryBondHackbarthMiaoMorellecRegimeCreditBatesTwoFactorCrashSkew,
    LudvigsonNgMacroPcaBondGurkaynakSackWrightTipsBreakevenEomHelwegeHuangStructuralSpreadBakshiCaoChenSvjRateSmile,
    DaiSingletonYangRegimeTermStructureBongaertsDeJongDriessenBondLiquidityChenCollinDufresneGoldsteinHabitCreditNeubergerRealizedSkewnessSwap,
    FrootSurveyExpectationsHypothesisDengQuigleyVanOrderMbsHazardEricssonJacobsOviedoCdsDeterminantsBondarenkoPriceWeightedVariance,
    BalduzziDasForesiSundaramCentralTendencyCampbellCoccoMortgageChoiceCremersDriessenMaenhoutOptionCreditAitSahaliaKaramanManciniVarswapTerm,
    BekaertChoMorenoNewKeynesianYieldStantonHeterogeneousMbsBurnoutFriewaldJankowitschSubrahmanyamBondIlliquiditySantaClaraYanJumpIntensityRp,
    DuffeeHiddenFactorTermPremiumLongstaffCallableTreasuryPuzzleCovalJurekStaffordCatastropheTrancheDewBeckerGiglioForwardVarianceClaim,
    AhnDittmarGallantQuadraticTermStructureDunnMcconnellGnmaMbsPrepaymentFeldhutterSchaeferCreditSpreadMythCarrWuShortMaturitySmileTail,
    BauerHamiltonRobustBondPremiaLouYanZhangTreasuryAuctionConcessionGieseckeIncompleteInfoCdoTodorovJumpVarianceRiskPremium,
    CrumpEusepiMoenchSurveyTermStructureChernovDunnLongstaffMacroPrepaymentMbsBenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsBuraschiJackwerthOptionSmileSpanning,
    AbrahamsAdrianCrumpMoenchYuRealNominalYieldSteinBackdoorEquityConvertibleMortensenCorrelatedAffineCdoFeunouJahanParvarOkouDownsideVrp,
    BansalShaliastovichBondUncertaintyKangPfluegerCorporateInflationOehmkeZawadowskiCdsAnatomyGarleanuPedersenPoteshmanDemandOption,
    BoenkostSchmidtXccyBasisAmmannKindWildeConvertibleAndersenSideniusBasuRecursiveCdoBekaertHoerovaVixVariancePremium,
    FontaineGarciaBondLiquidityKitsulWrightInflationDensityHullPredescuWhiteCdsRatingBasisContDaFonsecaImpliedSurface,
    HuPanWangTreasuryNoiseHeMilbradtEndogenousBondLiquidityCousinLaurentLocalIntensityCdoGatheralJaissonRosenbaumRoughVol,
    HordahlTristaniVestinMacroYieldSchwartzTorousProportionalHazardsMbsDuffiePedersenSingletonSovereignSpreadDumasFlemingWhaleyImpliedVolFunction,
    FilipovicTrolleInterbankRiskKorkeamakiMooreConvertibleCallKalemanovaSchmidWernerNigCdoEgloffLeippoldWuVarswapTerm,
    DieboldRudebuschAruobaMacroYieldKauKeenanMullerEppersonMortgageAugustinSovereignCdsSlopeForesiWuCrashophobiaSmirk,
    SchrimpfSushkoRfrCreditSpreadAcharyaCarpenterHostileCallBondBurtschellGregoryLaurentRandomRecoveryCdoFilipovicGourierManciniQuadraticVarswap,
    JoslinLeSingletonMacroCanonicalYieldDowningStantonWallaceTwoFactorMbsJungeTrolleCdsLiquidityBetaCarrWuNearTermImpliedVol,
    CorradinMaddaloniSpecialRepoScarcityBrennanKrausVolatilitySignalingConvertibleCousinJeanblancLaurentMarkovianContagionCdoKallsenMuhleKarbeVossAffineVarianceOption,
    RudebuschWuMacroTaylorYieldCurveDuarteMortgageConvexityHedgingVolBerndtDouglasDuffieFergusonCdsRiskPremiumAlosLeonVivesShortTimeMallavinSkew,
    EisenschmidtTapkingInterbankLiquidityBasisKingMauerCallableBondRefundingEfficiencyDuffieEcknerHorelSaitaFrailtyCorrelatedDefaultContKokholmSpotVarianceLevyVarswap,
    ChernovMuellerHiddenSurveyInflationYieldBoudoukhWhitelawRichardsonStantonMbsPricingBlancoBrennanMarshCdsPriceDiscoveryDeuschelFrizJacquierViolanteTailSmile,
    TaylorWilliamsBlackSwanLiborOisBasisConstantinidesWarrantConvertibleDilutionBrigoPallaviciniTorresettiGplCdoJavaheriWilmottHaugGarchVolswapConvexity,
    McAndrewsSarkarWangTafInterbankBasisDunnSpattDueOnSalePrepaymentPenaltyEricssonRenebyBarrierCorporateSecurityFrizGerholdGulisashviliSturmRefinedWingSmile,
    CampbellSunderamViceiraNominalBondHedgeLelandAgencyCostRiskManagementDebtBuhlerTrappBondCdsLiquidityBasisSeppSvjjRealizedVarianceOption,
    GyntelbergWooldridgeTrimmedInterbankFixingLewisConvertibleForcingCallDilutionOKaneLiveseyBaseCorrelationTrancheBenaimFrizRegularVariationSmileWing,
    KozickiTinsleyShiftingEndpointTermStructureBadoerJamesLongTermCorporateGapFillingPackerZhuCdsRestructuringClausePremiumKaeckAlexanderNonAffineVarianceSwap,
    GefangKoopPotterLiborOisDecompositionFusterLoWillenIntermediaryMortgageSpreadSchonbucherSchubertCopulaIntensityJumpFordeJacquierLeeSmallTimeHestonSmile,
    OrphanidesWeiEvolvingMacroTermStructureMauerLewellenTaxTimingCallableBondHilscherPolletWilsonEquityToCdsLeadLagKozhanNeubergerSchneiderSkewRiskPremium,
    SchwarzMindTheGapLiquidityCreditSpreadChakrabortyYilmazAdverseSelectionConvertibleFreyBackhausInteractingIntensityCdoDeMarcoHillairetJacquierAtomZeroSmile,
    ChunSurveyMonetaryPolicyTermStructureSarkarCallableBondRefundingProbabilitySiriwardaneDealerCapitalCdsSpreadDemeterfiDermanKamalZouVarswapStrikeGrid,
    DubecqMonfortRenneRousselletQuadraticInterbankBasisMcConnellSchwartzLyonConvertibleNoteGrazianoRogersMarkovCdoTrancheFigueroaLopezOlafssonShortTimeLevySmile,
    SmithTaylorPolicyRuleTermStructureNarayananLimZeroCouponCallProvisionCaoYuZhongOptionImpliedCdsSpreadLittlePantDiscreteDividendVarswapPde,
    JarrowProtterLiquiditySupplyTermStructureBoudoukhRichardsonSmithWhitelawMbsConvexityDensityGlassermanSuchintabandidCorrelationCopulaCdoTrancheGobetMiriAsymptoticTimeDependentHestonSmile,
    GallmeyerHollifieldZinTaylorRuleTermStructureHoSingerSinkingFundDeliveryOptionTangYanLiquidityCharacteristicsCdsSpreadNeubergerLogContractRealizedVarianceAggregation,
    KijimaTanakaLinearBasisMultiCurveSwapLauKwokCreditSpreadResetConvertibleSchloeglOkaneDistributionalTrancheLossLorigPagliaraniPascucciExplicitImpliedVols,
    IrelandMacroNoArbitrageTermStructureDunnSpattCallableRefinancingCostCapSubrahmanyamTangWangCdsInceptionCreditRiskZhuLianHestonDiscreteVarianceSwap,
    FilipovicTrolleInterbankRiskTermStructureStantonRationalPrepaymentHeterogeneousMbsSheltonSemiAnalyticCdoSaddlepointGulisashviliAsymptoticWingTailSmile,
    BekaertEngstromGrenadierMoodyInvestorTermStructureJordanJorgensenKuipersCallablePuttableBondZhangZhouZhuEquityVolatilityJumpCdsSpreadZhengKwokGeneralizedCorridorVarianceSwap,
    AngeliniNobiliPicilloInterbankBorrowerLenderSpreadMayersSequentialFinancingConvertibleCallHullPredescuWhiteStructuralPassageCdoTrancheFukasawaNormalizingTransformationSmile,
    JardetMonfortPegoraroNearCointegratedTermStructureKingCallableCouponBondAgencyTaxValueAcharyaJohnsonInformedBankCdsLeadLagBroadieKayaExactAffineIntegratedVariance,
    BechKleeFedFundsBargainingBasisArcherLingMcgillCollateralIncomeConstrainedMbsHerbertssonMatrixAnalyticContagionCdoTrancheTehranchiLongMaturityAsymptoticSmile,
    BansalZhouRegimeSwitchingTermStructureAsquithMullinsConvertibleCallCashFlowAdvantageCarrWuJointStockOptionCdsValuationCrosbyDavisRatioGeneralizedVarianceSwap,
    HamiltonDailyReserveMaintenanceFedFundsMatteyWallaceHousingPriceDispersionMbsBurnoutLongstaffRajanThreeFactorPortfolioCreditCdoBackusForesiWuGramCharlierYieldOptionSmile,
    BuraschiJiltsovMonetaryHabitInflationRiskPremiumKishLivingstonCallableDebtDeterminantsValueFortePenaStockImpliedCdsPriceDiscoveryCarrPeltsConvexityFreeImpliedVolatilitySurface,
    AfonsoLagosOtcFedFundsSearchBargainingAmbroseButtimerEmbeddedMortgageDefaultPrepaymentKrekelDistressedStochasticRecoveryCdoTrancheRomanoTouziCorrelatedStochasticVolSmile,
    MonfortPegoraroSwitchingVarmaTermStructureLoncarskiTerHorstVeldConvertibleArbitrageDeltaNordenWeberStockCdsBondCoMovementLeadKellerResselMuhleKarbeVarianceOptionAsymptotics,
    FurfineInterbankOvernightCreditTieringLacourLittleBorrowerCreditMigrationPrepaymentTarashevZhuCorrelationMisspecificationCdoTrancheDurrlemanSpotDynamicsLocalImpliedVolSurface,
    AngPiazzesiWeiYieldCurveGdpGrowthForecastSarkarHongCallableCorporateBondEffectiveDurationJorionZhangIntraIndustryCdsCreditContagionJacquierRoomeForwardStartImpliedVolAsymptotics,
    PooleWhitesellCorridorReserveDemandGreenShovenInterestRateLockInMortgageDurationChapovskyRennieTavaresStochasticIntensityCdoRenMadanQianCalibratedLocalStochasticVol,
    BernankeReinhartSackMonetaryPolicyAlternativesYieldChoiGetmanskyTookesConvertibleArbitrageLiquidityDasHanounaSarinAccountingTransparencyCdsSpreadHowisonRafailidisRasmussenVolatilityDerivativesPde,
    CarpenterDemiralpLiquidityEffectReserveBalancesTitmanTorousCommercialMortgageContingentClaimsFingerOneFactorCreditmetricsCdoGranularityAntonovKonikovSpectorFreeBoundarySabrSmile,
    KuttnerMonetaryPolicySurprisesBillBondYieldBlissRonnCallableTreasuryImpliedVolatilitySpreadNashikkarSubrahmanyamMahantiLatentLiquidityCdsBasisSwishchukMarkovModulatedStochasticVolVarianceSwap,
    BartoliniBertolaPratiDayToDayMonetaryPolicyFedFundsCaplinFreemanTracyCollateralDamageRegionalMbsRefinancingMortensenIntensityGammaStructuralCdoTrancheCastagnaMercurioConsistentVannaVolgaFxSmile,
    FlemingRemolonaMacroAnnouncementYieldCurveResponseGreenRiskShiftingConvertibleWarrantDebtBaiWuFirmFundamentalsAnchoredCdsSpreadElliottSiuChanRegimeSwitchingHestonVolatilitySwap,
    AshcraftMcAndrewsSkeiePrecautionaryReservesInterbankHendershottVanOrderContingentClaimsMortgageRefinancingPykhtinMultiFactorGaussianCopulaGranularityCdoFouqueLorigSircarSecondOrderMultiscaleVolSmile,
    BalduzziBertolaForesiTargetChangeTermStructureVuNonconvertibleBondCallDelayWealthTransferQiuYuEndogenousDealerDepthCdsLiquidityBernardCuiDiscreteSamplingVarianceSwapAsymptotics,
    DemiralpPreslopskyWhitesellFedFundsIntradayRegimeConstantinidesCompetitiveBlockWarrantConversionGordyAsymptoticSingleRiskFactorPortfolioInvariantCdoDermanKaniStochasticImpliedTreeSurfaceDrift,
    PooleRascheThorntonMarketAnticipationMonetaryPolicyEderingtonStockRefundingCallOptimalDelayYieldCampbellTakslerIdiosyncraticEquityVolatilityCreditSpreadItkinCarrGeneralizedPowerLevyVarianceSwap,
    ClouseDowDiscountWindowStigmaFixedCostFedFundsMcConnellSinghRationalPrepaymentCmoTrancheValuationGibsonSyntheticCdoTrancheCorrelationLeverageBrittenJonesNeubergerOptionImpliedStochasticVol,
    BackusZinReverseEngineeringArmaYieldCurveCrabbeCallableCorporateBondInterestRateUncertaintyRutkowskiArmstrongCreditDefaultSwaptionFepCuiKirkbyNguyenGeneralStochasticVolDiscreteVarswap,
    HoSaundersDealerInterestRateMarginInterbankSpreadMikkelsonConvertibleDebtForcedConversionSignalingFreyMcNeilDependentDefaultsLatentVariableCdoRubinsteinImpliedBinomialTreeEdgeworthSmile,
    AngPiazzesiBergomiGordyPykhtinKunitomoGibsonBauerBekaertKalkbrenerObizhaevaBnsMerton,
}
impl TabId {
    pub const TAB_COUNT: usize = 148;
    pub const ALL: [Self; Self::TAB_COUNT] = [
        Self::Market,
        Self::Rates,
        Self::Credit,
        Self::Inflation,
        Self::Fx,
        Self::Equities,
        Self::Volatility,
        Self::Xva,
        Self::Portfolio,
        Self::Exotics,
        Self::Commodities,
        Self::Levy,
        Self::FixedIncome,
        Self::MonteCarlo,
        Self::Analytics,
        Self::Blotter,
        Self::AmericanHybrid,
        Self::BlRiskParity,
        Self::BermudanVolIft,
        Self::SaCcrSwingQp,
        Self::SlvRoughWorstOf,
        Self::FrtbCvarExecution,
        Self::MonotoneConvexVixParisianRobust,
        Self::DoubleHestonTarfCocoHrp,
        Self::JyInflationTbaBergomiNco,
        Self::CheyetteCmoQrhBaseCorrCdar,
        Self::AswMf1fAndreasenHugeBessEp,
        Self::MtmXccsColvaZabrPdvWeatherEnb,
        Self::BurnoutCmcdsQuinticAfvCsSchur,
        Self::SinHouMbRBergomiChoiAfsExpectile,
        Self::MonotoneConvexClarkSaccrRvolCartea,
        Self::KrdLpiCocoBergomi2fCgmyGueantMeucci,
        Self::RkhsFmmVvLsvJltCtdQrhParisianAidNco,
        Self::MbsIoPoRmvMoXvaDilutionSigGarchPot,
        Self::KalmanRtsVecmHjSdfIfrs9CptHasbrouck,
        Self::MfRatesWildcardCtdPivotTarfBergomi,
        Self::CochraneFtplG2TwistEssviOffshoreCb,
        Self::BcbsIrrbbTurfusRfrBaranMtmBourgeyBg,
        Self::VeronesiConvLandoGenGatheralCorridor,
        Self::RomerTaylorDamodaranCrpChristoffersenVar,
        Self::FabozziKrdCmoPacAsquithCbAsc470Colva,
        Self::CheyetteCapletAdbNdirsZabrQrhCmcdsAdi,
        Self::RebonatoCmsLelandToftAscotPoolRollRie,
        Self::TuckmanRepoBkFvaDecsIoPoKylePinGjrLppl,
        Self::HaganWestCtdSwitchAfvCbKthDefaultSaCva,
        Self::BrigoCsaCtdCallableOasJltCorridorLsm,
        Self::BrigoNssKrdTipsFloorRmvTriangleStickyLv,
        Self::HaganWestTensionPacCmoFamaMacBethAsviBgk,
        Self::BrigoXccyMtmSpecPoolMarshallOlkinVixVvix,
        Self::BrigoOisFallbackCollaredFrnCdsFepSparkPrdc,
        Self::AndersenCmsSpecialRepoCdsUpfrontSsrKvaCrack,
        Self::DarbyshireStepOisCbSoftCallCdxSkewMalzFly,
        Self::HenrardTenorBasisMsrRecaptureCdoBaseCorrKiko,
        Self::BrigoDiffSwapCallableMuniBkmSkewBreakCva,
        Self::AndersenSofrFutHayreMbsPedersenCdxDupireLv,
        Self::LittermanScheinkmanPcaFlyTfSplitCbDoubleTCdoLeeWings,
        Self::PiterbargCollateralOptTuckmanRolldownMertonKmvBartlettSabr,
        Self::GswSvenssonCurveFabozziMbsEsfVasicekGordyIrbCarrWuVol,
        Self::KimWrightShadowBrennanSchwartzCbDuffieSingletonRmvFukasawaGamma,
        Self::JpsUnspannedMacroKalotayRefundingHullWhiteNtdDermanSticky,
        Self::LyashenkoFmmCapletTuckmanCpiSeasonalityBrigoAlfonsiCirFouqueSv,
        Self::JszCanonicalGdtsmTsiveriotisFernandesCbLaurentGregoryCdoBroadieJainVarswap,
        Self::BianchettiTwoCurveQuantoBdtCallableBondSchonbucherCdsSwaptionBatesSvj,
        Self::AndersenPiterbargCmsSpreadFabozziZBondCmoDuffieGarleanuAffineCdoCarrLee,
        Self::PiterbargCtdCollateralTuckmanMakeWholeBondBrigoMoriniCmcdsHaganShiftedSabr,
        Self::MercurioFvaMultiCurveSwapIngersollContingentCallCbHullWhiteImpliedCopulaCdoGatheralJacquierSviJw,
        Self::AmetranoBianchettiTenorBasisFabozziHayreIoPoStripHullBrigoWwrCdsBossensVannaVolgaBarrier,
        Self::SmithWilsonUfrKalotayWilliamsFabozziCallableSchonbucherClaytonCdoBuehlerVarianceCurve,
        Self::McCullochTaxCurveAndersenBuffumCbOkaneRecoveryLockCdsDermanKaniImpliedTree,
        Self::HaganWestMonotoneConvexFabozziEffectiveDurationOasFryeAltmanDownturnLgdGatheralJacquierSviArbitrage,
        Self::MercurioRussoIborOisBasisJarrowYildirimYoyInflationDuffieLandoHybridCdsBayerFrizGatheralRoughSkew,
        Self::FilipovicLarssonTrolleLinearRationalDuffieKrishnamurthySpecialRepoDuffieSaitaWangStochasticDefaultCarrMadanNeubergerLogContract,
        Self::LyashenkoMercurioRfrInArrearsPennacchiSundaresanCocoAt1PedersenBrigoCdsIndexFepBroadieJainSeppSvjVolswap,
        Self::CieslakPovalaTrendInflationCycleGabaixKrishnamurthyVigneronMbsOasErraisGieseckeGoldbergHawkesCreditMartinBondarenkoSvixLowerBound,
        Self::BianchettiMercurioMultiCurveFraQuantoAcharyaAmihudBharathLiquidityStressBrigoAlfonsiCorrelatedCirCdsFukasawaAsymptoticSkewVarswap,
        Self::HansonSteinGreenwoodVayanosDurationSupplyFleckensteinLongstaffLustigTipsPuzzleCollinDufresneGoldsteinYangSuperSeniorCdoTodorovOptionSpotVolatility,
        Self::KlinglerSyrstadSofrRepoSpikeLongstaffMithalNeisCdsBondBasisPanSingletonSovereignCdsMedvedevScailletShortMaturitySmile,
        Self::BauerRudebuschQeSignalingBoyarchenkoFusterLuccaMbsOasAzizpourGieseckeSchwenklerDefaultClusteringBollerslevTodorovJumpFear,
        Self::GurkaynakSackSwansonFomcPathBaoPanWangBondIlliquidityCollinDufresneGoldsteinMartinCreditDeterminantsAndersenFusariTodorovLeftTail,
        Self::NakamuraSteinssonFomcInfoDickNielsenFeldhutterLandoIlliquidityBerndtDuffieCreditPremiaChristoffersenHestonJacobsVarianceKernel,
        Self::WrightInflationUncertaintyDamicoFanKitsulTipsLiquidityCulpNozawaVeronesiPseudoFirmBollerslevTodorovXuTailPredictability,
        Self::DuffieSingletonSwapSpreadChenLesmondWeiLotIlliquidityGieseckeLongstaffSchaeferStrebulaevDefaultRegimeDrechslerYaronUncertaintyJumpVrp,
        Self::BikbovChernovMacroYieldKrishnamurthyVissingJorgensenTreasuryConvenienceBhamraKuehnStrebulaevCreditEquityPanImplicitJumpFearVrp,
        Self::AngPiazzesiMacroVarHeKellyManelaIntermediaryBondHackbarthMiaoMorellecRegimeCreditBatesTwoFactorCrashSkew,
        Self::LudvigsonNgMacroPcaBondGurkaynakSackWrightTipsBreakevenEomHelwegeHuangStructuralSpreadBakshiCaoChenSvjRateSmile,
        Self::DaiSingletonYangRegimeTermStructureBongaertsDeJongDriessenBondLiquidityChenCollinDufresneGoldsteinHabitCreditNeubergerRealizedSkewnessSwap,
        Self::FrootSurveyExpectationsHypothesisDengQuigleyVanOrderMbsHazardEricssonJacobsOviedoCdsDeterminantsBondarenkoPriceWeightedVariance,
        Self::BalduzziDasForesiSundaramCentralTendencyCampbellCoccoMortgageChoiceCremersDriessenMaenhoutOptionCreditAitSahaliaKaramanManciniVarswapTerm,
        Self::BekaertChoMorenoNewKeynesianYieldStantonHeterogeneousMbsBurnoutFriewaldJankowitschSubrahmanyamBondIlliquiditySantaClaraYanJumpIntensityRp,
        Self::DuffeeHiddenFactorTermPremiumLongstaffCallableTreasuryPuzzleCovalJurekStaffordCatastropheTrancheDewBeckerGiglioForwardVarianceClaim,
        Self::AhnDittmarGallantQuadraticTermStructureDunnMcconnellGnmaMbsPrepaymentFeldhutterSchaeferCreditSpreadMythCarrWuShortMaturitySmileTail,
        Self::BauerHamiltonRobustBondPremiaLouYanZhangTreasuryAuctionConcessionGieseckeIncompleteInfoCdoTodorovJumpVarianceRiskPremium,
        Self::CrumpEusepiMoenchSurveyTermStructureChernovDunnLongstaffMacroPrepaymentMbsBenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsBuraschiJackwerthOptionSmileSpanning,
        Self::AbrahamsAdrianCrumpMoenchYuRealNominalYieldSteinBackdoorEquityConvertibleMortensenCorrelatedAffineCdoFeunouJahanParvarOkouDownsideVrp,
        Self::BansalShaliastovichBondUncertaintyKangPfluegerCorporateInflationOehmkeZawadowskiCdsAnatomyGarleanuPedersenPoteshmanDemandOption,
        Self::BoenkostSchmidtXccyBasisAmmannKindWildeConvertibleAndersenSideniusBasuRecursiveCdoBekaertHoerovaVixVariancePremium,
        Self::FontaineGarciaBondLiquidityKitsulWrightInflationDensityHullPredescuWhiteCdsRatingBasisContDaFonsecaImpliedSurface,
        Self::HuPanWangTreasuryNoiseHeMilbradtEndogenousBondLiquidityCousinLaurentLocalIntensityCdoGatheralJaissonRosenbaumRoughVol,
        Self::HordahlTristaniVestinMacroYieldSchwartzTorousProportionalHazardsMbsDuffiePedersenSingletonSovereignSpreadDumasFlemingWhaleyImpliedVolFunction,
        Self::FilipovicTrolleInterbankRiskKorkeamakiMooreConvertibleCallKalemanovaSchmidWernerNigCdoEgloffLeippoldWuVarswapTerm,
        Self::DieboldRudebuschAruobaMacroYieldKauKeenanMullerEppersonMortgageAugustinSovereignCdsSlopeForesiWuCrashophobiaSmirk,
        Self::SchrimpfSushkoRfrCreditSpreadAcharyaCarpenterHostileCallBondBurtschellGregoryLaurentRandomRecoveryCdoFilipovicGourierManciniQuadraticVarswap,
        Self::JoslinLeSingletonMacroCanonicalYieldDowningStantonWallaceTwoFactorMbsJungeTrolleCdsLiquidityBetaCarrWuNearTermImpliedVol,
        Self::CorradinMaddaloniSpecialRepoScarcityBrennanKrausVolatilitySignalingConvertibleCousinJeanblancLaurentMarkovianContagionCdoKallsenMuhleKarbeVossAffineVarianceOption,
        Self::RudebuschWuMacroTaylorYieldCurveDuarteMortgageConvexityHedgingVolBerndtDouglasDuffieFergusonCdsRiskPremiumAlosLeonVivesShortTimeMallavinSkew,
        Self::EisenschmidtTapkingInterbankLiquidityBasisKingMauerCallableBondRefundingEfficiencyDuffieEcknerHorelSaitaFrailtyCorrelatedDefaultContKokholmSpotVarianceLevyVarswap,
        Self::ChernovMuellerHiddenSurveyInflationYieldBoudoukhWhitelawRichardsonStantonMbsPricingBlancoBrennanMarshCdsPriceDiscoveryDeuschelFrizJacquierViolanteTailSmile,
        Self::TaylorWilliamsBlackSwanLiborOisBasisConstantinidesWarrantConvertibleDilutionBrigoPallaviciniTorresettiGplCdoJavaheriWilmottHaugGarchVolswapConvexity,
        Self::McAndrewsSarkarWangTafInterbankBasisDunnSpattDueOnSalePrepaymentPenaltyEricssonRenebyBarrierCorporateSecurityFrizGerholdGulisashviliSturmRefinedWingSmile,
        Self::CampbellSunderamViceiraNominalBondHedgeLelandAgencyCostRiskManagementDebtBuhlerTrappBondCdsLiquidityBasisSeppSvjjRealizedVarianceOption,
        Self::GyntelbergWooldridgeTrimmedInterbankFixingLewisConvertibleForcingCallDilutionOKaneLiveseyBaseCorrelationTrancheBenaimFrizRegularVariationSmileWing,
        Self::KozickiTinsleyShiftingEndpointTermStructureBadoerJamesLongTermCorporateGapFillingPackerZhuCdsRestructuringClausePremiumKaeckAlexanderNonAffineVarianceSwap,
        Self::GefangKoopPotterLiborOisDecompositionFusterLoWillenIntermediaryMortgageSpreadSchonbucherSchubertCopulaIntensityJumpFordeJacquierLeeSmallTimeHestonSmile,
        Self::OrphanidesWeiEvolvingMacroTermStructureMauerLewellenTaxTimingCallableBondHilscherPolletWilsonEquityToCdsLeadLagKozhanNeubergerSchneiderSkewRiskPremium,
        Self::SchwarzMindTheGapLiquidityCreditSpreadChakrabortyYilmazAdverseSelectionConvertibleFreyBackhausInteractingIntensityCdoDeMarcoHillairetJacquierAtomZeroSmile,
        Self::ChunSurveyMonetaryPolicyTermStructureSarkarCallableBondRefundingProbabilitySiriwardaneDealerCapitalCdsSpreadDemeterfiDermanKamalZouVarswapStrikeGrid,
        Self::DubecqMonfortRenneRousselletQuadraticInterbankBasisMcConnellSchwartzLyonConvertibleNoteGrazianoRogersMarkovCdoTrancheFigueroaLopezOlafssonShortTimeLevySmile,
        Self::SmithTaylorPolicyRuleTermStructureNarayananLimZeroCouponCallProvisionCaoYuZhongOptionImpliedCdsSpreadLittlePantDiscreteDividendVarswapPde,
        Self::JarrowProtterLiquiditySupplyTermStructureBoudoukhRichardsonSmithWhitelawMbsConvexityDensityGlassermanSuchintabandidCorrelationCopulaCdoTrancheGobetMiriAsymptoticTimeDependentHestonSmile,
        Self::GallmeyerHollifieldZinTaylorRuleTermStructureHoSingerSinkingFundDeliveryOptionTangYanLiquidityCharacteristicsCdsSpreadNeubergerLogContractRealizedVarianceAggregation,
        Self::KijimaTanakaLinearBasisMultiCurveSwapLauKwokCreditSpreadResetConvertibleSchloeglOkaneDistributionalTrancheLossLorigPagliaraniPascucciExplicitImpliedVols,
        Self::IrelandMacroNoArbitrageTermStructureDunnSpattCallableRefinancingCostCapSubrahmanyamTangWangCdsInceptionCreditRiskZhuLianHestonDiscreteVarianceSwap,
        Self::FilipovicTrolleInterbankRiskTermStructureStantonRationalPrepaymentHeterogeneousMbsSheltonSemiAnalyticCdoSaddlepointGulisashviliAsymptoticWingTailSmile,
        Self::BekaertEngstromGrenadierMoodyInvestorTermStructureJordanJorgensenKuipersCallablePuttableBondZhangZhouZhuEquityVolatilityJumpCdsSpreadZhengKwokGeneralizedCorridorVarianceSwap,
        Self::AngeliniNobiliPicilloInterbankBorrowerLenderSpreadMayersSequentialFinancingConvertibleCallHullPredescuWhiteStructuralPassageCdoTrancheFukasawaNormalizingTransformationSmile,
        Self::JardetMonfortPegoraroNearCointegratedTermStructureKingCallableCouponBondAgencyTaxValueAcharyaJohnsonInformedBankCdsLeadLagBroadieKayaExactAffineIntegratedVariance,
        Self::BechKleeFedFundsBargainingBasisArcherLingMcgillCollateralIncomeConstrainedMbsHerbertssonMatrixAnalyticContagionCdoTrancheTehranchiLongMaturityAsymptoticSmile,
        Self::BansalZhouRegimeSwitchingTermStructureAsquithMullinsConvertibleCallCashFlowAdvantageCarrWuJointStockOptionCdsValuationCrosbyDavisRatioGeneralizedVarianceSwap,
        Self::HamiltonDailyReserveMaintenanceFedFundsMatteyWallaceHousingPriceDispersionMbsBurnoutLongstaffRajanThreeFactorPortfolioCreditCdoBackusForesiWuGramCharlierYieldOptionSmile,
        Self::BuraschiJiltsovMonetaryHabitInflationRiskPremiumKishLivingstonCallableDebtDeterminantsValueFortePenaStockImpliedCdsPriceDiscoveryCarrPeltsConvexityFreeImpliedVolatilitySurface,
        Self::AfonsoLagosOtcFedFundsSearchBargainingAmbroseButtimerEmbeddedMortgageDefaultPrepaymentKrekelDistressedStochasticRecoveryCdoTrancheRomanoTouziCorrelatedStochasticVolSmile,
        Self::MonfortPegoraroSwitchingVarmaTermStructureLoncarskiTerHorstVeldConvertibleArbitrageDeltaNordenWeberStockCdsBondCoMovementLeadKellerResselMuhleKarbeVarianceOptionAsymptotics,
        Self::FurfineInterbankOvernightCreditTieringLacourLittleBorrowerCreditMigrationPrepaymentTarashevZhuCorrelationMisspecificationCdoTrancheDurrlemanSpotDynamicsLocalImpliedVolSurface,
        Self::AngPiazzesiWeiYieldCurveGdpGrowthForecastSarkarHongCallableCorporateBondEffectiveDurationJorionZhangIntraIndustryCdsCreditContagionJacquierRoomeForwardStartImpliedVolAsymptotics,
        Self::PooleWhitesellCorridorReserveDemandGreenShovenInterestRateLockInMortgageDurationChapovskyRennieTavaresStochasticIntensityCdoRenMadanQianCalibratedLocalStochasticVol,
        Self::BernankeReinhartSackMonetaryPolicyAlternativesYieldChoiGetmanskyTookesConvertibleArbitrageLiquidityDasHanounaSarinAccountingTransparencyCdsSpreadHowisonRafailidisRasmussenVolatilityDerivativesPde,
        Self::CarpenterDemiralpLiquidityEffectReserveBalancesTitmanTorousCommercialMortgageContingentClaimsFingerOneFactorCreditmetricsCdoGranularityAntonovKonikovSpectorFreeBoundarySabrSmile,
        Self::KuttnerMonetaryPolicySurprisesBillBondYieldBlissRonnCallableTreasuryImpliedVolatilitySpreadNashikkarSubrahmanyamMahantiLatentLiquidityCdsBasisSwishchukMarkovModulatedStochasticVolVarianceSwap,
        Self::BartoliniBertolaPratiDayToDayMonetaryPolicyFedFundsCaplinFreemanTracyCollateralDamageRegionalMbsRefinancingMortensenIntensityGammaStructuralCdoTrancheCastagnaMercurioConsistentVannaVolgaFxSmile,
        Self::FlemingRemolonaMacroAnnouncementYieldCurveResponseGreenRiskShiftingConvertibleWarrantDebtBaiWuFirmFundamentalsAnchoredCdsSpreadElliottSiuChanRegimeSwitchingHestonVolatilitySwap,
        Self::AshcraftMcAndrewsSkeiePrecautionaryReservesInterbankHendershottVanOrderContingentClaimsMortgageRefinancingPykhtinMultiFactorGaussianCopulaGranularityCdoFouqueLorigSircarSecondOrderMultiscaleVolSmile,
        Self::BalduzziBertolaForesiTargetChangeTermStructureVuNonconvertibleBondCallDelayWealthTransferQiuYuEndogenousDealerDepthCdsLiquidityBernardCuiDiscreteSamplingVarianceSwapAsymptotics,
        Self::DemiralpPreslopskyWhitesellFedFundsIntradayRegimeConstantinidesCompetitiveBlockWarrantConversionGordyAsymptoticSingleRiskFactorPortfolioInvariantCdoDermanKaniStochasticImpliedTreeSurfaceDrift,
        Self::PooleRascheThorntonMarketAnticipationMonetaryPolicyEderingtonStockRefundingCallOptimalDelayYieldCampbellTakslerIdiosyncraticEquityVolatilityCreditSpreadItkinCarrGeneralizedPowerLevyVarianceSwap,
        Self::ClouseDowDiscountWindowStigmaFixedCostFedFundsMcConnellSinghRationalPrepaymentCmoTrancheValuationGibsonSyntheticCdoTrancheCorrelationLeverageBrittenJonesNeubergerOptionImpliedStochasticVol,
        Self::BackusZinReverseEngineeringArmaYieldCurveCrabbeCallableCorporateBondInterestRateUncertaintyRutkowskiArmstrongCreditDefaultSwaptionFepCuiKirkbyNguyenGeneralStochasticVolDiscreteVarswap,
        Self::HoSaundersDealerInterestRateMarginInterbankSpreadMikkelsonConvertibleDebtForcedConversionSignalingFreyMcNeilDependentDefaultsLatentVariableCdoRubinsteinImpliedBinomialTreeEdgeworthSmile,
        Self::AngPiazzesiBergomiGordyPykhtinKunitomoGibsonBauerBekaertKalkbrenerObizhaevaBnsMerton,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Market => "01 Market",
            Self::Rates => "02 Rates",
            Self::Credit => "03 Credit",
            Self::Inflation => "04 Inflation",
            Self::Fx => "05 FX",
            Self::Equities => "06 Equities",
            Self::Volatility => "07 Volatility",
            Self::Xva => "08 XVA",
            Self::Portfolio => "09 Portfolio",
            Self::Exotics => "10 Exotics",
            Self::Commodities => "11 Commodities",
            Self::Levy => "12 Levy",
            Self::FixedIncome => "13 Fixed Income",
            Self::MonteCarlo => "14 Monte Carlo",
            Self::Analytics => "15 Analytics",
            Self::Blotter => "16 Blotter",
            Self::AmericanHybrid => "17 American / Hybrid",
            Self::BlRiskParity => "18 BL / Risk Parity",
            Self::BermudanVolIft => "19 Bermudan / Vol IFT",
            Self::SaCcrSwingQp => "20 SA-CCR / Swing / QP",
            Self::SlvRoughWorstOf => "21 SLV / rBergomi / WoF",
            Self::FrtbCvarExecution => "22 FRTB / CVaR / Exec",
            Self::MonotoneConvexVixParisianRobust => "23 Monotone Convex / VIX / Parisian / Robust",
            Self::DoubleHestonTarfCocoHrp => "24 Double Heston / TARF / CoCo / HRP",
            Self::JyInflationTbaBergomiNco => "25 JY-Inflation / TBA-Roll / Bergomi2F / NCO",
            Self::CheyetteCmoQrhBaseCorrCdar => "26 Cheyette / CMO / QRH / BaseCorr / EVaR",
            Self::AswMf1fAndreasenHugeBessEp => "27 ASW / MF1F / AH-LV / BESS / Idzorek-DP",
            Self::MtmXccsColvaZabrPdvWeatherEnb => {
                "28 MtM-XCCS / CTD-COLVA / ZABR-PDV / Weather / ENB"
            }
            Self::BurnoutCmcdsQuinticAfvCsSchur => {
                "29 Burnout-MBS / CMCDS / Quintic-OU / AFV-CB / CS-Swaption / Schur-HRP"
            }
            Self::SinHouMbRBergomiChoiAfsExpectile => {
                "30 Sinh-OU / BK-FRN / Morini-Brigo / WWM-XVA / mrBergomi / Choi / AFS-LOB / EXVaR"
            }
            Self::MonotoneConvexClarkSaccrRvolCartea => {
                "31 HW-MC / Clark-FX / SA-CCR-KVA / BFG-rVol / Cartea-Alpha / Paleologo"
            }
            Self::KrdLpiCocoBergomi2fCgmyGueantMeucci => {
                "32 KRD / LPI / CoCo / Bergomi / CGMY / AAD"
            }
            Self::RkhsFmmVvLsvJltCtdQrhParisianAidNco => "33 RKHS/FMM/VV/LSV/JLT/CTD/QRH/NCO/DML",
            Self::MbsIoPoRmvMoXvaDilutionSigGarchPot => {
                "34 MBS-IO-PO / RMV / MO-XVA / Dilution / Sig / GARCH / POT / RIE / PIN / GP / Brinson / IERP"
            }
            Self::KalmanRtsVecmHjSdfIfrs9CptHasbrouck => {
                "35 Kalman-RTS / VECM / HJ-SDF / IFRS9 / CPT / Hasbrouck / FV / Lando / LPPL / CB-Arb / Causal / Malliavin"
            }
            Self::MfRatesWildcardCtdPivotTarfBergomi => {
                "36 MF-Rates / Wildcard / TARF / Bergomi / Schönbucher / FRTB-CVA / Lookback / VTA / FLAM / ACD / HLZ / MLMC"
            }
            Self::CochraneFtplG2TwistEssviOffshoreCb => {
                "37 FTPL / G2++ / eSSVI / Offshore-CB / CoCo / MPOR / Double-Heston / Curran / Warin / Roll-Corwin / Busseti-Kelly / Diff-QP"
            }
            Self::BcbsIrrbbTurfusRfrBaranMtmBourgeyBg => {
                "38 IRRBB / Turfus-RFR / Baran-MtM / Bourgey-BG / FEDS-PONV / Zeron-SIMM / Jacquier-rBergomi / Choi-Spread / BESS-SDP / Kratz-Dark / Föllmer / Diff-PCA"
            }
            Self::VeronesiConvLandoGenGatheralCorridor => {
                "39 Veronesi / Lando-Log / Corridor-Var / Russian / Bates-SVJ / Koziol-CB / MFG / BCBS-Floor / CJP-LOB / ETF-AP / IC-Decay / Glasserman-IS"
            }
            Self::RomerTaylorDamodaranCrpChristoffersenVar => {
                "40 Taylor-Curve / Damodaran-CRP / Cumulant-VaR / LOB-LVaR / Prospect-CGO / Regret-Match / Beneish-HKAS32 / Campisi-FI / Heckman-GMM / Elastic-Net / Reset-CB / FSB-BailIn"
            }
            Self::FabozziKrdCmoPacAsquithCbAsc470Colva => {
                "41 KRD-LSC / CMO-PAC / Asquith-CB / ASU2024-CPDI / ASC470-Mod / ColVA-CTD / Hill-EVT / Bouchaud-TLF / Karnosky-FX / DGTW-Timing / Brock-Hommes / Penman-ReOI"
            }
            Self::CheyetteCapletAdbNdirsZabrQrhCmcdsAdi => {
                "42 Cheyette-LV / ADB-NDIRS / Andreasen-ZABR / QRH-Zumbach / CMCDS-Morini / Turlakov-WWR / HHW-ADI / CappedCall-MW / Ahmadi-EVaR / Schur-HRP / BEKK-GARCH / Schilit-Sloan"
            }
            Self::RebonatoCmsLelandToftAscotPoolRollRie => {
                "43 Rebonato-CMS / Leland-Toft / Calamos-Ascot / SpecPool-Roll / Glosten-Milgrom / Potters-RIE / EGARCH-Hamilton / Wooldridge-2SLS / McNeil-Euler / Bacon-Omega / Damodaran-RD / Arrow-Debreu"
            }
            Self::TuckmanRepoBkFvaDecsIoPoKylePinGjrLppl => {
                "44 Tuckman-Repo / BK-FVA / DECS / MBS-IO-PO / Kyle-PIN / GP-Aim / GJR-DCC / LPPL / Spectral-Risk / Brinson-Carino / Prelec-CPT / Path-Sig"
            }
            Self::HaganWestCtdSwitchAfvCbKthDefaultSaCva => {
                "45 Hagan-West-MC / CTD-Switch / AFV-CB / Kth-Default / SA-CVA-Euler / GS-Kirk-Spread / FX-Vanna-Volga / Napoleon-Cliquet / Transfer-Coef / Meucci-Entropy / KRR-LOOCV / McKinsey-EVA"
            }
            Self::BrigoCsaCtdCallableOasJltCorridorLsm => {
                "46 Multi-CSA-CTD / Callable-OAS / JLT-Migration / Corridor-VarSwap / LSM-Rogers-Dual / Cartea-LOB-MM / Lo-MacKinlay-VR / Lopez-DSR / Roncalli-ERC / Ilmanen-VMC / Penman-ReOI / McCall-Bellman"
            }
            Self::BrigoNssKrdTipsFloorRmvTriangleStickyLv => {
                "47 NSS-KRD / TIPS-Floor-BEI / RMV-RT-RFV / Sticky-LocalVol / SIMM-CCP-MVA / Schwartz-Smith-KF / FX-DNT-VV / Timer-VarClock / BL-Woodbury / AC-Sinh-Liq / ElasticNet-Group / NK-DSGE-REE"
            }
            Self::HaganWestTensionPacCmoFamaMacBethAsviBgk => {
                "48 Tension-Curve / Duffie-Lando / PAC-CMO / Fama-MacBeth / Gatheral-aSVI / BGK-Barrier / Cross-Impact / Karnosky-Singer / Merton-JD / Campbell-Viceira / Ohlson-LID / Revolve-BSB"
            }
            Self::BrigoXccyMtmSpecPoolMarshallOlkinVixVvix => {
                "49 XCCY-MtM / Spec-Pool-IO-PO / Marshall-Olkin / VIX-VVIX / WWR-CVA / Gibson-Schwartz / FX-FVA / Chooser / FLAM-TC / ES-Euler / James-Stein-SURE / Campbell-Cochrane"
            }
            Self::BrigoOisFallbackCollaredFrnCdsFepSparkPrdc => {
                "50 OIS-Fallback / Collared-FRN / CDS-Swaption-FEP / Bergomi-2F / SA-CCR-EAD / Clean-Spark / FX-PRDC / Geske-Compound / Alpha-Decay-IR / Meucci-ENB / Johansen-VECM / Bansal-Yaron"
            }
            Self::AndersenCmsSpecialRepoCdsUpfrontSsrKvaCrack => {
                "51 CMS-Replication / Special-Repo-CTD / ISDA-CDS-Upfront / SSR-Tanaka / SA-CCR-KVA / 3-Asset-Crack / PRDC-Cap / ESO-Dilution / Spinu-ERC / Rockafellar-CVaR / PLS-Krylov / FOMC-Hike"
            }
            Self::DarbyshireStepOisCbSoftCallCdxSkewMalzFly => {
                "52 Step-OIS-Turn / CB-SoftCall-MW / CDX-Skew-Basis / VarSwap-Trunc / FVA-DVA-Overlap / Working-Storage / FX-Malz-Fly / GSG-Lookback / Ledoit-Wolf-CC / Almgren-CARA / ESTAR-Band / ACM-CP-TP"
            }
            Self::HenrardTenorBasisMsrRecaptureCdoBaseCorrKiko => {
                "53 Tenor-Basis-Mult / MSR-Recapture / CDO-Base-Corr / Fwd-Start-Smile / CSA-MTA-CVA / Gas-Swing / FX-Window-KIKO / Stulz-Rainbow / Jagannathan-Ma / Obizhaeva-Wang / Newey-West-HAC / Gabaix-Disaster"
            }
            Self::BrigoDiffSwapCallableMuniBkmSkewBreakCva => {
                "54 Diff-Swap-Quanto / Callable-Muni-YTW / Step-Up-Bond / BKM-SKEW / Break-Clause-CVA / Power-Skew / FX-Fader / Longstaff-Extendible / Kan-Zhou-3Fund / Sharpe-RBSA / Diebold-Mariano-HLN / Laubach-Williams-r*"
            }
            Self::AndersenSofrFutHayreMbsPedersenCdxDupireLv => {
                "55 SOFR-Fut-FRA / Hayre-MBS-SCurve / CDX-Option-FEP / Dupire-TotalVar-LV / SIMM-MVA-Funding / RSS-Stockout / CIP-Basis-Wedge / Carr-Chou-Symmetry / Pastor-Stambaugh / Treynor-Black / Engle-Granger-ECM / Epstein-Zin-SDF"
            }
            Self::LittermanScheinkmanPcaFlyTfSplitCbDoubleTCdoLeeWings => {
                "56 PCA-Fly-Carry / TF-Split-CB / Double-t-CDO / Roger-Lee-Wings / CDS-Contagion-CVA / Schwartz-OU-Fut / FX-DCD-Yield / Passport-Opt / GRS-Factor-FTest / Sqrt-Metaorder / BNS-HAR-CJ / Lettau-Ludvigson-cay"
            }
            Self::PiterbargCollateralOptTuckmanRolldownMertonKmvBartlettSabr => {
                "57 Piterbarg-Coll-Opt / Tuckman-Rolldown / Merton-KMV-DD / Bartlett-SABR / Pykhtin-MPoR-Spike / Deng-FTR-Opt / Wystup-FX-Digital / Conze-Fixed-Lookback / Tasche-Hot-Spots-ES / Frazzini-BAB / Pesaran-Timmermann / Lucas-Mehra-Prescott"
            }
            Self::GswSvenssonCurveFabozziMbsEsfVasicekGordyIrbCarrWuVol => {
                "58 GSW-Svensson-Curve / Fabozzi-MBS-ESF / Vasicek-Gordy-IRB-GA / Carr-Wu-Vol-Drift / Gregory-Marginal-CVA / Working-Brennan-Storage / Wystup-Forward-Extra / Rubinstein-Exchange-Opt / HLZ-Factor-FDR / Holden-Subrahmanyam-Kyle / Bollerslev-GARCH-Kurtosis / Campbell-Shiller-CAPE"
            }
            Self::KimWrightShadowBrennanSchwartzCbDuffieSingletonRmvFukasawaGamma => {
                "59 Kim-Wright-Shadow / Brennan-Schwartz-CB / Duffie-Singleton-RMV / Fukasawa-Gamma-Swap / Burgard-Kjaer-FVA / Carmona-Durrleman-Spark / Wystup-FX-TARF / BGK-Discrete-Lookback / Novy-Marx-FF5 / Acerbi-Spectral-ES / Corsi-HAR-RV / BLL-News-Noise"
            }
            Self::JpsUnspannedMacroKalotayRefundingHullWhiteNtdDermanSticky => {
                "60 JPS-Unspanned-Macro / Kalotay-Refunding / Hull-White-NtD / Derman-Sticky-Regimes / Hull-White-WWR-CVA / Gibson-Schwartz-Samuelson / Reiner-Quanto-FX / Turnbull-Wakeman-Asian / AMP-Value-Momentum / Garleanu-Pedersen-Aim / Bai-Ng-ICp2 / BGG-Accelerator"
            }
            Self::LyashenkoFmmCapletTuckmanCpiSeasonalityBrigoAlfonsiCirFouqueSv => {
                "61 Lyashenko-FMM-Caplet / Tuckman-CPI-Seasonality / Brigo-Alfonsi-CIR-CDS / Fouque-Multiscale-SV / Gregory-Bilateral-FtD / Eydeland-VPP-Heat-Rate / Wystup-FX-Corridor / Rubinstein-Reiner-Barrier / LNS-GLS-R2 / Bellini-Expectile / BNS-Quarticity / Kiyotaki-Moore-Cycle"
            }
            Self::JszCanonicalGdtsmTsiveriotisFernandesCbLaurentGregoryCdoBroadieJainVarswap => {
                "62 JSZ-Canonical-GDTSM / Tsiveriotis-Fernandes-CB / Laurent-Gregory-CDO / Broadie-Jain-VarSwap / Albanese-SA-CCR-KVA / RSS-Equilibrium-Storage / Du-Tepper-Verdelhan-CIP / Wilmott-Cliquet / BSV-Parametric-Portfolio / Ahmadi-Javid-EVaR / Engle-Kroner-BEKK / Gabaix-Rare-Disaster"
            }
            Self::BianchettiTwoCurveQuantoBdtCallableBondSchonbucherCdsSwaptionBatesSvj => {
                "63 Bianchetti-Two-Curve-Quanto / BDT-Callable-Bond / Schonbucher-CDS-Swaption / Bates-SVJ-Smile / Brigo-Pallavicini-CCP-XVA / DMT-Cointegrated-Crack / Piterbarg-PRDC-TARN / BGK-Discrete-Barrier / Connor-Korajczyk-APT / AFS-Transient-Impact / Hamilton-Markov-Switching / Bansal-Yaron-LRR"
            }
            Self::AndersenPiterbargCmsSpreadFabozziZBondCmoDuffieGarleanuAffineCdoCarrLee => {
                "64 Andersen-Piterbarg-CMS-Spread / Fabozzi-Z-Bond-CMO / Duffie-Garleanu-Affine-CDO / Carr-Lee-Vol-Swap / Green-Leverage-Ratio-KVA / Cortazar-Schwartz-3F-Oil / Fujii-Collateralized-XCCS / Pechtl-Haug-Time-Switch / Boudt-Cornish-Fisher-MVaR / Rockafellar-Quadrangle / Hasbrouck-Info-Share / He-Krishnamurthy-SDF"
            }
            Self::PiterbargCtdCollateralTuckmanMakeWholeBondBrigoMoriniCmcdsHaganShiftedSabr => {
                "65 Piterbarg-CTD-Collateral / Tuckman-Make-Whole-Bond / Brigo-Morini-CMCDS / Hagan-Shifted-SABR / Green-Kenyon-TVA / Eydeland-Interconnector-Spread / Wystup-Clark-FX-Strangle / Kunitomo-Ikeda-Curved-Barrier / CLMX-Variance-Decomp / Kyle-Multi-Period-Lambda / Hansen-Lunde-Overnight-RV / Goldstein-Pauzner-Bank-Run"
            }
            Self::MercurioFvaMultiCurveSwapIngersollContingentCallCbHullWhiteImpliedCopulaCdoGatheralJacquierSviJw => {
                "66 Mercurio-FVA-Swap / Ingersoll-Contingent-Call-CB / Hull-White-Implied-Copula-CDO / Gatheral-Jacquier-SVI-JW / Burgard-Kjaer-Semi-Rep-XVA / Benth-Seasonal-HDD-CDD-Swap / Baba-Packer-FX-Swap-Basis / Conze-Viswanathan-Lookback / He-Litterman-BL-Posterior / GHS-Importance-Sampling-CVaR / Engle-Granger-Johansen-VECM / Gabaix-Rare-Disasters"
            }
            Self::AmetranoBianchettiTenorBasisFabozziHayreIoPoStripHullBrigoWwrCdsBossensVannaVolgaBarrier => {
                "67 Ametrano-Bianchetti-Tenor-Basis / Fabozzi-Hayre-IO-PO-Strip / Hull-Brigo-WWR-CDS / Bossens-Vanna-Volga-Barrier / Gregory-SIMM-MVA / Carmona-Clean-Dark-Spread / Reiner-Haug-Quanto-Call / Hart-Ross-Soft-Barrier / Pastor-Stambaugh-Alpha-Shrinkage / Obizhaeva-Wang-Impulse-LOB / Diebold-Mariano-West-HLN / Piazzesi-Schneider-Nominal-TP"
            }
            Self::SmithWilsonUfrKalotayWilliamsFabozziCallableSchonbucherClaytonCdoBuehlerVarianceCurve => {
                "68 Smith-Wilson-UFR / Kalotay-Williams-Fabozzi-Callable / Schonbucher-Clayton-CDO / Buehler-Variance-Curve / Pykhtin-Rosen-Marginal-CVA / Hilliard-Reis-Jump-Futures / Gabaix-Maggiori-FX-Carry / Cheuk-Vorst-Shout-Option / Grossman-Zhou-Drawdown-Kelly / GLS-Tasche-Cornish-Fisher-RAROC / Andrews-Ploberger-Wald-Break / Jermann-Quadrini-Financial-Shock"
            }
            Self::McCullochTaxCurveAndersenBuffumCbOkaneRecoveryLockCdsDermanKaniImpliedTree => {
                "69 McCulloch-Tax-Curve / Andersen-Buffum-CB / OKane-Recovery-Lock-CDS / Derman-Kani-Implied-Tree / Kenyon-Green-CSA-LVA / Boogert-de-Jong-Gas-Ratchet / Garman-Kohlhagen-BAW-FX / Hui-Haug-Binary-Barrier / Kan-Robotti-HJ-Distance / Cartea-Jaimungal-Order-Flow / Ait-Sahalia-Jacod-Jump-Test / Wachter-Disaster-Volatility"
            }
            Self::HaganWestMonotoneConvexFabozziEffectiveDurationOasFryeAltmanDownturnLgdGatheralJacquierSviArbitrage => {
                "70 Hagan-West-Monotone-Convex / Fabozzi-Effective-Duration-OAS / Frye-Altman-Downturn-LGD / Gatheral-Jacquier-SVI-Arbitrage / Gregory-Brigo-FtD-Bilateral-CVA / Brennan-Schwartz-Mine-Hysteresis / Wystup-FX-Fader / Broadie-Detemple-Capped-Call / Meucci-Entropy-Pooling / Cont-Deguest-Scandolo-Robust-Risk / Pesaran-Shin-Smith-ARDL / Christiano-Eichenbaum-Evans-NK"
            }
            Self::MercurioRussoIborOisBasisJarrowYildirimYoyInflationDuffieLandoHybridCdsBayerFrizGatheralRoughSkew => {
                "71 Mercurio-Russo-IBOR-OIS-Basis / Jarrow-Yildirim-YoY-Inflation / Duffie-Lando-Hybrid-CDS / Bayer-Friz-Gatheral-Rough-Skew / Andersen-Pykhtin-Sokol-MPoR / Bjerksund-Stensland-321-Crack / Carr-Chou-Symmetry-Barrier / Chesney-Jeanblanc-Yor-Parisian / DeMiguel-Brodie-Norm-Shrinkage / Gueant-Lehalle-Tapia-MM / Hansen-White-SPA-Test / Brunnermeier-Sannikov-Paradox"
            }
            Self::FilipovicLarssonTrolleLinearRationalDuffieKrishnamurthySpecialRepoDuffieSaitaWangStochasticDefaultCarrMadanNeubergerLogContract => {
                "72 Filipovic-Larsson-Trolle-LRTSM / Duffie-Krishnamurthy-Repo / Duffie-Saita-Wang-Default / Carr-Madan-Neuberger-LogContract / Hull-White-Burgard-Kjaer-FVA / Casassus-Collin-Dufresne-CY / Lustig-Roussanov-Verdelhan-FX / Carr-Lee-Corridor-VarSwap / Garlappi-Uppal-Wang-MultiPrior / McNeil-Frey-EVT-GARCH / Patton-SJC-Copula / Pastor-Veronesi-Political-Risk"
            }
            Self::LyashenkoMercurioRfrInArrearsPennacchiSundaresanCocoAt1PedersenBrigoCdsIndexFepBroadieJainSeppSvjVolswap => {
                "73 Lyashenko-Mercurio-RFR / Pennacchi-Sundaresan-CoCo / Pedersen-Brigo-CDX-FEP / Broadie-Jain-Sepp-SVJ-VolSwap / Brigo-Capponi-Pallavicini-WWR / Routledge-Seppi-Spatt-Storage / Piterbarg-PRDC-Hybrid / Broadie-Glasserman-Kou-Barrier / Brandt-Santa-Clara-Valkanov-PPP / Gatheral-Schied-Slynko-Impact / Corsi-BPQ-HARQ / Lettau-Ludvigson-CAY"
            }
            Self::CieslakPovalaTrendInflationCycleGabaixKrishnamurthyVigneronMbsOasErraisGieseckeGoldbergHawkesCreditMartinBondarenkoSvixLowerBound => {
                "74 Cieslak-Povala-Cycle / Gabaix-Krishnamurthy-Vigneron-MBS / Errais-Giesecke-Goldberg-Hawkes / Martin-Bondarenko-SVIX / Crepey-Bichuch-Capponi-BSDE / Trolle-Schwartz-USV / Ivashina-Scharfstein-Stein-CIP / Wilmott-Windcliff-Cliquet / Ledoit-Wolf-Nonlinear-Shrinkage / Adrian-Brunnermeier-CoVaR / Bollerslev-Tauchen-Zhou-VRP / Campbell-Vuolteenaho-Beta"
            }
            Self::BianchettiMercurioMultiCurveFraQuantoAcharyaAmihudBharathLiquidityStressBrigoAlfonsiCorrelatedCirCdsFukasawaAsymptoticSkewVarswap => {
                "75 Bianchetti-Mercurio-FRA-Quanto / Acharya-Amihud-Bharath-Liq / Brigo-Alfonsi-SSRD-CDS / Fukasawa-Skew-VarSwap / Andersen-Duffie-Song-FVA / Pirrong-Inventory-Spread / Lipton-Castagna-FX-DNT / Linetsky-Step-Barrier / Koijen-Yogo-Demand-System / Kyle-Obizhaeva-Invariance / Gu-Kelly-Xiu-OOS-R2 / Drechsler-Savov-Schnabl-Deposit"
            }
            Self::HansonSteinGreenwoodVayanosDurationSupplyFleckensteinLongstaffLustigTipsPuzzleCollinDufresneGoldsteinYangSuperSeniorCdoTodorovOptionSpotVolatility => {
                "76 Hanson-Stein-Duration / Fleckenstein-Longstaff-Lustig-TIPS / Collin-Dufresne-Goldstein-Yang-CDO / Todorov-Spot-Vol / Albanese-Caenazzo-Crepey-KVA / Acharya-Lochstoer-Ramadorai-Hedging / Brunnermeier-Nagel-Pedersen-FX / Broadie-Yamamoto-FGT-Asian / Kelly-Pruitt-Su-IPCA / Brownlees-Engle-SRISK / ABDL-ARFIMA-RV / Farhi-Gabaix-Disaster-FX"
            }
            Self::KlinglerSyrstadSofrRepoSpikeLongstaffMithalNeisCdsBondBasisPanSingletonSovereignCdsMedvedevScailletShortMaturitySmile => {
                "77 Klingler-Syrstad-SOFR-Spike / Longstaff-Mithal-Neis-CDS-Bond / Pan-Singleton-Sovereign-CDS / Medvedev-Scaillet-Short-Smile / Duffie-Zhu-CCP-Netting / Gorton-Hayashi-Rouwenhorst-Inventory / Della-Corte-Ramadorai-Sarno-FX-VRP / Pelsser-Laplace-Double-Barrier / Moreira-Muir-Vol-Managed / Budish-Cramton-Shim-FBA / AMZ-Two-Scales-RV / Gertler-Karadi-QE"
            }
            Self::BauerRudebuschQeSignalingBoyarchenkoFusterLuccaMbsOasAzizpourGieseckeSchwenklerDefaultClusteringBollerslevTodorovJumpFear => {
                "78 Bauer-Rudebusch-QE / Boyarchenko-Fuster-Lucca-MBS-OAS / Azizpour-Giesecke-Schwenkler-Clustering / Bollerslev-Todorov-Jump-Fear / Ghamami-Glasserman-Clearing-MVA / Szymanowska-de-Roon-Nijman-Commodity / Menkhoff-Sarno-Schmeling-Schrimpf-FX-Vol / Milevsky-Posner-Reciprocal-Gamma-Asian / Kozak-Nagel-Santosh-SDF-Shrinkage / APPR-Systemic-SES / BNHLS-Realized-Kernel / Brunnermeier-Pedersen-Margin-Spiral"
            }
            Self::GurkaynakSackSwansonFomcPathBaoPanWangBondIlliquidityCollinDufresneGoldsteinMartinCreditDeterminantsAndersenFusariTodorovLeftTail => {
                "79 Gurkaynak-Sack-Swanson-FOMC / Bao-Pan-Wang-Bond-Illiquidity / CDGM-Credit-Determinants / Andersen-Fusari-Todorov-Left-Tail / Capponi-Cheng-CCP-Margin / Kang-Rouwenhorst-Tang-Two-Premiums / LRV-Dollar-Carry / Geman-Yor-Bessel-Asian / Tu-Zhou-Markowitz-Talmud / Biais-Foucault-Moinas-Fast-Trading / COP-UHF-Preaveraged-Jumps / Gabaix-Granular-Residual"
            }
            Self::NakamuraSteinssonFomcInfoDickNielsenFeldhutterLandoIlliquidityBerndtDuffieCreditPremiaChristoffersenHestonJacobsVarianceKernel => {
                "80 Nakamura-Steinsson-FOMC-Info / Dick-Nielsen-Feldhutter-Lando-Illiquidity / Berndt-Duffie-Credit-Premia / Christoffersen-Heston-Jacobs-Variance-Kernel / Brigo-Francischello-Pallavicini-Closeout-XVA / Boons-Prado-Basis-Momentum / Colacito-Croce-Gavazzoni-Ready-Recursive-FX / Fusai-Meucci-Erlang-Asian / Freyberger-Neuhierl-Weber-Characteristics / Kelly-Jiang-Tail-Risk / JLMPV-Preaveraging / Adrian-Etula-Muir-Broker-Dealer-SDF"
            }
            Self::WrightInflationUncertaintyDamicoFanKitsulTipsLiquidityCulpNozawaVeronesiPseudoFirmBollerslevTodorovXuTailPredictability => {
                "81 Wright-Inflation-Uncertainty / DAmico-Fan-Kitsul-TIPS-Liquidity / Culp-Nozawa-Veronesi-Pseudo-Firm / Bollerslev-Todorov-Xu-Tail-Predictability / Piterbarg-Lou-Multicurrency-CSA-CTD / Basak-Pavlova-Commodity-Financialization / Mueller-Tahbaz-Salehi-Vedolin-FOMC-FX / Kou-Wang-Jump-First-Passage-Barrier / Ao-Li-Zheng-MAXSER-Portfolio / Menkveld-Multi-Venue-HFT / Patton-Sheppard-Realized-Semivariance / BKSY-Macro-Volatility-LRR"
            }
            Self::DuffieSingletonSwapSpreadChenLesmondWeiLotIlliquidityGieseckeLongstaffSchaeferStrebulaevDefaultRegimeDrechslerYaronUncertaintyJumpVrp => {
                "82 Duffie-Singleton-Swap-Spread / Chen-Lesmond-Wei-LOT-Illiquidity / GLSS-Default-Regime / Drechsler-Yaron-Uncertainty-Jump-VRP / Glasserman-Yang-Entropy-WWR-CVA / Hamilton-Wu-Affine-Commodity-Premia / Hassan-Country-Size-Currency-Safety / Linetsky-Whittaker-Spectral-Asian / Barillas-Shanken-Factor-Squared-Sharpe / Giglio-Kelly-Pruitt-Systemic-PQR / Mancini-Threshold-Realized-Variance / Constantinides-Duffie-Heterogeneous-SDF"
            }
            Self::BikbovChernovMacroYieldKrishnamurthyVissingJorgensenTreasuryConvenienceBhamraKuehnStrebulaevCreditEquityPanImplicitJumpFearVrp => {
                "83 Bikbov-Chernov-Macro-Yield / KVJ-Treasury-Convenience / BKS-Credit-Equity / Pan-Implicit-Jump-Fear-VRP / Bo-Capponi-Contagion-BCVA / Singleton-Commodity-Investor-Flows / Verdelhan-Habit-FX-Premium / Davydov-Linetsky-CEV-Barrier / DeMiguel-Garlappi-Uppal-Naive-1N / Engle-Manganelli-Asymmetric-CAViaR / BNGJPS-Multipower-Variation-CLT / Kogan-Papanikolaou-IST-Shock-SDF"
            }
            Self::AngPiazzesiMacroVarHeKellyManelaIntermediaryBondHackbarthMiaoMorellecRegimeCreditBatesTwoFactorCrashSkew => {
                "84 Ang-Piazzesi-Macro-VAR / He-Kelly-Manela-Intermediary-Bond / Hackbarth-Miao-Morellec-Regime-Credit / Bates-Two-Factor-Crash-Skew / Cont-Minca-CDS-Network-XVA / Henderson-Pearson-Wang-CLN-Hedging / Maggiori-Financial-Fragility-FX / Kou-Petrella-Laplace-Lookback / Britten-Jones-Tangency-OLS / Back-Baruch-Glosten-Kyle / Andersen-Dobrev-Schaumburg-MedRV / Barro-Rietz-Rare-Disaster-SDF"
            }
            Self::LudvigsonNgMacroPcaBondGurkaynakSackWrightTipsBreakevenEomHelwegeHuangStructuralSpreadBakshiCaoChenSvjRateSmile => {
                "85 Ludvigson-Ng-Macro-PCA-Bond / GSW-TIPS-Breakeven / Eom-Helwege-Huang-Structural-Spread / Bakshi-Cao-Chen-SVSI-J-Smile / Crepey-Sabbagh-Song-Capital-XVA / Gorton-Rouwenhorst-Commodity-Rebalancing / BEKR-Peso-Carry / BCI-Large-Deviations-Barrier / Jorion-Bayes-Stein-Shrinkage / Artzner-Delbaen-Kusuoka-Coherent-Risk / Corsi-Pirino-Reno-Threshold-Bipower-HAR / Gomes-Kogan-Zhang-Production-SDF"
            }
            Self::DaiSingletonYangRegimeTermStructureBongaertsDeJongDriessenBondLiquidityChenCollinDufresneGoldsteinHabitCreditNeubergerRealizedSkewnessSwap => {
                "86 Dai-Singleton-Yang-Regime-Yield / BDD-Bond-Liquidity / CCDG-Habit-Credit-Puzzle / Neuberger-Realized-Skewness / Glasserman-Young-Network-Contagion-XVA / Deaton-Laroque-Competitive-Storage / Colacito-Croce-Long-Run-FX / Linetsky-Spectral-Lookback / Giglio-Xiu-Three-Pass-PCA / PSS-General-LOB-Execution / Bandi-Russell-Microstructure-Sampling / Ai-Kiku-Growth-To-Value-SDF"
            }
            Self::FrootSurveyExpectationsHypothesisDengQuigleyVanOrderMbsHazardEricssonJacobsOviedoCdsDeterminantsBondarenkoPriceWeightedVariance => {
                "87 Froot-Survey-EH-Slope / DQVO-Competing-Risks-MBS / EJO-CDS-Determinants / Bondarenko-Price-Weighted-Variance / AOTS-Network-Phase-Transition-XVA / Hong-Yogo-Commodity-Open-Interest / RRW-Commodity-Importer-Exporter-FX / FAS-Wiener-Hopf-Discrete-Barrier / MMR-Alpha-Ambiguity-Portfolio / Cherny-Madan-MINMAXVAR-Acceptability / ZMA-Two-Scales-Realized-Variance / Kaltenbrunner-Lochstoer-Production-LRR"
            }
            Self::BalduzziDasForesiSundaramCentralTendencyCampbellCoccoMortgageChoiceCremersDriessenMaenhoutOptionCreditAitSahaliaKaramanManciniVarswapTerm => {
                "88 BDFS-Central-Tendency-Yield / Campbell-Cocco-Mortgage-Choice / CDMW-Option-Skew-Credit / AKM-VarSwap-Term-Structure / EGJ-Cross-Holdings-Cascade-XVA / BCSS-Futures-Mean-Reversion / Jurek-Crash-Neutral-FX-Carry / Gerber-Shiu-Discounted-Penalty-Lookback / Chamberlain-Rothschild-Factor-Bound / Schied-Schoneborn-CARA-Liquidation / Podolskij-Vetter-Modulated-Bipower / Croce-Long-Run-Productivity-SDF"
            }
            Self::BekaertChoMorenoNewKeynesianYieldStantonHeterogeneousMbsBurnoutFriewaldJankowitschSubrahmanyamBondIlliquiditySantaClaraYanJumpIntensityRp => {
                "89 BCM-New-Keynesian-Yield / Stanton-MBS-Burnout / FJS-Crisis-Bond-Illiquidity / Santa-Clara-Yan-Jump-RP / DSV-CCP-Collateral-Demand / Pindyck-Inventory-Convenience / Engel-FX-Level-Reversal / Peskir-Maximum-Process-Lookback / Pastor-Stambaugh-Mispricing / Follmer-Knispel-Entropic-Risk / ASX-High-Frequency-PCA / GPY-Embodied-Technology-SDF"
            }
            Self::DuffeeHiddenFactorTermPremiumLongstaffCallableTreasuryPuzzleCovalJurekStaffordCatastropheTrancheDewBeckerGiglioForwardVarianceClaim => {
                "90 Duffee-Hidden-Factor-Yield / Longstaff-Callable-Treasury / CJS-Catastrophe-Tranche / DBG-Forward-Variance-Claim / GP-Margin-CAPM-Basis / LR-Extraction-Backwardation / BFT-Affine-FX-Anomaly / CJM-Early-Exercise-Premium / Lettau-Pelger-RP-PCA / Gatheral-Power-Law-Impact / Mykland-Zhang-Block-Vol / Papanikolaou-Two-Sector-IST-SDF"
            }
            Self::AhnDittmarGallantQuadraticTermStructureDunnMcconnellGnmaMbsPrepaymentFeldhutterSchaeferCreditSpreadMythCarrWuShortMaturitySmileTail => {
                "91 ADG-Quadratic-Term-Structure / Dunn-McConnell-GNMA-MBS / Feldhutter-Schaefer-Credit-Myth / Carr-Wu-Short-Maturity-Tail / Brunnermeier-Oehmke-Rat-Race-XVA / CKT-Exhaustible-Resource / Bansal-Dahlquist-State-UIP / BDZ-Extreme-Bridge-Barrier / Liu-Loewenstein-No-Trade-Zone / Aumann-Serrano-Riskiness-Index / Lee-Mykland-Jump-Test / Berk-Green-Naik-Growth-SDF"
            }
            Self::BauerHamiltonRobustBondPremiaLouYanZhangTreasuryAuctionConcessionGieseckeIncompleteInfoCdoTodorovJumpVarianceRiskPremium => {
                "92 Bauer-Hamilton-Robust-Bond-Premia / Lou-Yan-Zhang-Treasury-Auction / Giesecke-Incomplete-Info-CDO / Todorov-Jump-VRP / Johannes-Sundaresan-Collateral-Swap / Hirshleifer-Residual-Risk-Futures / Engel-Short-Long-Real-FX / Broadie-Detemple-Multi-Asset-American / DMRS-Characteristic-Hedged-Factors / Brunnermeier-Pedersen-Predatory-Trading / BLT-Continuous-Jump-Beta / GKP-Displacement-Risk-SDF"
            }
            Self::CrumpEusepiMoenchSurveyTermStructureChernovDunnLongstaffMacroPrepaymentMbsBenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsBuraschiJackwerthOptionSmileSpanning => {
                "93 CEM-Survey-Term-Structure / CDL-Macro-Prepayment-MBS / BCDGH-Fragile-Beliefs-Credit / Buraschi-Jackwerth-Smile-Spanning / BHH-Margin-Incentive-XVA / KLY-Investment-Constraint-Oil / Jorda-Taylor-FEER-FX-Carry / Gobet-Killed-Diffusion-Barrier / Balduzzi-Lynch-Predictability-TC / Foster-Hart-Operational-Riskiness / Kalnina-Linton-Endogenous-TSRV / BLB-Labor-Hiring-Q-SDF"
            }
            Self::AbrahamsAdrianCrumpMoenchYuRealNominalYieldSteinBackdoorEquityConvertibleMortensenCorrelatedAffineCdoFeunouJahanParvarOkouDownsideVrp => {
                "94 AACMY-Real-Nominal-Yield / Stein-Backdoor-Convertible / Mortensen-Affine-CDO / FJPO-Downside-VRP / AGL-Dealer-CDS-XVA / Ready-Oil-Demand-Supply / Hassan-Mano-Multi-Currency-Carry / WFV-Jump-Cliquet / DMNU-Characteristic-Netting / FHR-News-Speed-Execution / ABM-RV-Forecast-Correction / ACL-Intangible-Capital-SDF"
            }
            Self::BansalShaliastovichBondUncertaintyKangPfluegerCorporateInflationOehmkeZawadowskiCdsAnatomyGarleanuPedersenPoteshmanDemandOption => {
                "95 Bansal-Shaliastovich-Bond-Uncertainty / Kang-Pflueger-Corporate-Inflation / Oehmke-Zawadowski-CDS-Anatomy / GPP-Demand-Option-Skew / Brigo-Chourdakis-CDS-Vol-WWR / Gospodinov-Ng-CY-Inflation / LSV-Term-FX-Carry / Geman-Yor-Double-Barrier / Stambaugh-Predictive-Allocation / NPS-Asymmetric-Robust-VaR / AFX-QMLE-Covariance / Eisfeldt-Papanikolaou-Org-Capital-SDF"
            }
            Self::BoenkostSchmidtXccyBasisAmmannKindWildeConvertibleAndersenSideniusBasuRecursiveCdoBekaertHoerovaVixVariancePremium => {
                "96 Boenkost-Schmidt-XCCY-Basis / Ammann-Kind-Wilde-Convertible / ASB-Recursive-CDO / Bekaert-Hoerova-VIX-VRP / PPB-Nonlinear-Funding-XVA / Geman-Ohana-Scarcity-Vol / Evans-Lyons-FX-Order-Flow / CEG-Static-Barrier-Hedge / AFP-Quality-Minus-Junk / CKS-LOB-OFI-Impact / Todorov-Tauchen-Activity-Signature / Lin-Palazzo-Yang-Capital-Age-SDF"
            }
            Self::FontaineGarciaBondLiquidityKitsulWrightInflationDensityHullPredescuWhiteCdsRatingBasisContDaFonsecaImpliedSurface => {
                "97 Fontaine-Garcia-Bond-Liquidity / Kitsul-Wright-Inflation-Density / HPW-CDS-Rating-Basis / Cont-da-Fonseca-Implied-Surface / Fujii-Takahashi-Asymmetric-CVA / BGR-Commodity-3Factor / CDP-FX-Carry-Regime / Avellaneda-Paras-BSB-UVM / Stambaugh-Yuan-Mispricing / HJM-Algo-Liquidity-Spread / Jacod-Todorov-Cojump-Test / CKNS-Fiscal-Uncertainty-SDF"
            }
            Self::HuPanWangTreasuryNoiseHeMilbradtEndogenousBondLiquidityCousinLaurentLocalIntensityCdoGatheralJaissonRosenbaumRoughVol => {
                "98 Hu-Pan-Wang-Treasury-Noise / He-Milbradt-Bond-Liquidity / Cousin-Laurent-Local-CDO / GJR-Rough-Vol-Scaling / EKPQ-Nonlinear-BSDE-XVA / Geman-Nguyen-Soybean-Scarcity / Bakshi-Panayotov-FX-Carry / Vecer-Tradable-Asian-PDE / CDT-Analytic-Min-Variance / BHR-HFT-Price-Discovery / CPV-Preaveraged-HY-Cov / KSW-Labor-Search-CAPM"
            }
            Self::HordahlTristaniVestinMacroYieldSchwartzTorousProportionalHazardsMbsDuffiePedersenSingletonSovereignSpreadDumasFlemingWhaleyImpliedVolFunction => {
                "99 HTV-Macro-Term-Structure / Schwartz-Torous-PH-MBS / DPS-Sovereign-Restructuring / DFW-Implied-Vol-Function / CAF-American-MC-CVA / Sorensen-Seasonal-Ag-Futures / DCRS-Global-Imbalance-FX / Boyle-Lau-Barrier-Lattice / Pastor-Asset-Pricing-Prior / Goh-Sim-Tractable-DRO / ASM-TSRV-QV-Forecast / GKY-Durable-Output-SDF"
            }
            Self::FilipovicTrolleInterbankRiskKorkeamakiMooreConvertibleCallKalemanovaSchmidWernerNigCdoEgloffLeippoldWuVarswapTerm => {
                "100 Filipovic-Trolle-Interbank-Risk / Korkeamaki-Moore-Convertible-Call / KSW-NIG-Copula-CDO / ELW-2Factor-VarSwap-Term / Cherubini-CCDS-Copula-CVA / Fama-French-Storage-Basis / CRS-Business-Cycle-FX / Howison-Steinberg-MAE-Barrier / HXZ-Investment-Q-Factor / FKK-Dynamic-LOB-Resiliency / Corsi-Reno-LHAR-CJ / BLV-Brand-Capital-SDF"
            }
            Self::DieboldRudebuschAruobaMacroYieldKauKeenanMullerEppersonMortgageAugustinSovereignCdsSlopeForesiWuCrashophobiaSmirk => {
                "101 DRA-Macro-Yield-Curve / KKME-Two-State-Mortgage / Augustin-Sovereign-CDS-Slope / Foresi-Wu-Crashophobia-Smirk / Rosen-Saunders-Copula-WWR-CVA / CLT-Commodity-Network-Spread / MRW-FX-Illiquidity-Carry / Kruse-Noegel-Heston-Cliquet / BDDM-Sparse-L1-Markowitz / ZKR-SDP-Worst-Case-VaR / BCL-Outlyingness-Weighted-Cov / Garlappi-Song-Utilization-SDF"
            }
            Self::SchrimpfSushkoRfrCreditSpreadAcharyaCarpenterHostileCallBondBurtschellGregoryLaurentRandomRecoveryCdoFilipovicGourierManciniQuadraticVarswap => {
                "102 Schrimpf-Sushko-RFR-Credit / Acharya-Carpenter-Callable-Bond / BGL-Random-Recovery-CDO / FGM-Quadratic-VarSwap / Kenyon-Stamm-Double-CSA-XVA / CKN-Hump-Oil-Futures-Vol / Ranaldo-Soderlind-Safe-Haven-FX / Sepp-Kou-Jump-Double-Barrier / Novy-Marx-Gross-Profitability / Rosu-Dynamic-Waiting-LOB / Mancini-Reno-Threshold-Drift / KPSS-Patent-Innovation-SDF"
            }
            Self::JoslinLeSingletonMacroCanonicalYieldDowningStantonWallaceTwoFactorMbsJungeTrolleCdsLiquidityBetaCarrWuNearTermImpliedVol => {
                "103 JLS-Macro-Canonical-Yield / DSW-Two-Factor-MBS-OAS / Junge-Trolle-CDS-Liquidity-Beta / Carr-Wu-Near-Term-IV-Surface / BLPS-Nonlinear-Funding-BSDE-XVA / Carmona-Coulon-Merit-Order-Power / MSSS-FX-Momentum-Limits / Bergomi-Forward-Skew-Cliquet / Frahm-Memmel-Stein-MinVar / EPR-Rearrangement-VaR-Bound / HKO-Blocking-Regularized-Cov / Kung-Schmid-Endogenous-RD-SDF"
            }
            Self::CorradinMaddaloniSpecialRepoScarcityBrennanKrausVolatilitySignalingConvertibleCousinJeanblancLaurentMarkovianContagionCdoKallsenMuhleKarbeVossAffineVarianceOption => {
                "104 Corradin-Maddaloni-Special-Repo / Brennan-Kraus-Signaling-CB / CJL-Markovian-Contagion-CDO / KMKV-Affine-Variance-Option / Morini-Prampolini-Risky-Funding / Bessembinder-Chan-Futures-Prem / Itskhoki-Mukhin-FX-Disconnect / Gobet-Menozzi-Boundary-Shift / DHS-Behavioral-PEAD-FIN / GPR-Dynamic-Limit-Order-Book / FLM-POET-Factor-Covariance / LVN-Housing-Collateral-SDF"
            }
            Self::RudebuschWuMacroTaylorYieldCurveDuarteMortgageConvexityHedgingVolBerndtDouglasDuffieFergusonCdsRiskPremiumAlosLeonVivesShortTimeMallavinSkew => {
                "105 Rudebusch-Wu-Macro-Taylor-Yield / Duarte-Mortgage-Convexity-Vol / BDDF-Corporate-CDS-Premia / ALV-Malliavin-Short-Time-Skew / Duffie-Huang-Asymmetric-Swap / BKMB-Non-Gaussian-OU-Power / MNS-Currency-Capital-Alloc / DGR-Markov-Modulated-Cliquet / Chopra-Ziemba-MV-Sensitivity / Basak-Shapiro-VaR-Risk-Shifting / CKP-Pre-Averaging-Realized-Cov / Gourio-Disaster-Cycle-SDF"
            }
            Self::EisenschmidtTapkingInterbankLiquidityBasisKingMauerCallableBondRefundingEfficiencyDuffieEcknerHorelSaitaFrailtyCorrelatedDefaultContKokholmSpotVarianceLevyVarswap => {
                "106 Eisenschmidt-Tapking-Interbank-Basis / King-Mauer-Callable-Refunding / DEHS-Frailty-Correlated-Default / Cont-Kokholm-Levy-VarSwap / DQS-Defaultable-Game-BSDE / Lucia-Schwartz-Nordic-Power / DIS-US-Treasury-CIP-Convenience / Roberts-Shortland-Hazard-Barrier / CRS-Liquidity-Commonality / Handa-Schwartz-Limit-Order / Podolskij-Ziggel-Truncated-Jump / GJS-Sticky-Nominal-Debt-SDF"
            }
            Self::ChernovMuellerHiddenSurveyInflationYieldBoudoukhWhitelawRichardsonStantonMbsPricingBlancoBrennanMarshCdsPriceDiscoveryDeuschelFrizJacquierViolanteTailSmile => {
                "107 Chernov-Mueller-Survey-Inflation / BWRS-Multifactor-MBS-Pricing / BBM-CDS-Bond-Price-Discovery / DFJV-Laplace-Tail-Smile / Armenti-Crepey-CCP-Default-Fund / ACNT-Structural-Electricity / BvW-Infrequent-FX-Portfolio / Cariboni-Schoutens-Levy-Napoleon / MacKinlay-Pastor-Missing-Factor / CHI-Dynamic-VaR-Trading-Limit / BTL-Systemic-Jump-Tail-Beta / Favilukis-Lin-Sticky-Wage-SDF"
            }
            Self::TaylorWilliamsBlackSwanLiborOisBasisConstantinidesWarrantConvertibleDilutionBrigoPallaviciniTorresettiGplCdoJavaheriWilmottHaugGarchVolswapConvexity => {
                "108 Taylor-Williams-LIBOR-OIS-Basis / Constantinides-Convertible-Dilution / BPT-GPL-Multi-Cluster-CDO / JWH-GARCH-VolSwap-Convexity / Albanese-Andersen-FVA-Transfer / dRNV-Cross-Hedging-Futures / ABDV-Macro-Announcement-FX / Ritchken-Stretched-Barrier / NMV-Anomaly-Turnover-Banding / BGPW-Propagator-Price-Impact / ABH-Continuous-Jump-HAR-CJ / Jermann-Habit-Adjustment-SDF"
            }
            Self::McAndrewsSarkarWangTafInterbankBasisDunnSpattDueOnSalePrepaymentPenaltyEricssonRenebyBarrierCorporateSecurityFrizGerholdGulisashviliSturmRefinedWingSmile => {
                "109 MSW-TAF-Interbank-Basis / Dunn-Spatt-Due-on-Sale-MBS / Ericsson-Reneby-Barrier-Debt / FGGS-Refined-Heston-Wing / BCI-Collateralized-CDS-WWR / Pilipovic-2Factor-Energy / Lustig-Verdelhan-Consumption-FX / Boyle-Tian-EIA-Cliquet-Cap / Frost-Savarino-Empirical-Bayes / HMS-Limit-Order-PickOff / Mancini-Gobbi-Threshold-CoJump / Tallarini-Risk-Sensitive-RBC"
            }
            Self::CampbellSunderamViceiraNominalBondHedgeLelandAgencyCostRiskManagementDebtBuhlerTrappBondCdsLiquidityBasisSeppSvjjRealizedVarianceOption => {
                "110 CSV-Nominal-Bond-Hedge / Leland-Agency-Risk-Management / Buhler-Trapp-Bond-CDS-Basis / Sepp-SVJJ-Variance-Option / Gregory-German-CloseOut-XVA / Cartea-Figueroa-Jump-Power / Gourinchas-Rey-External-FX / Shepp-Maximum-Location-Claim / Acerbi-Szekely-ES-Backtest / BHS-Diagonal-Order-Flow / Veraart-Jump-QV-Inference / Routledge-Zin-GDA-SDF"
            }
            Self::GyntelbergWooldridgeTrimmedInterbankFixingLewisConvertibleForcingCallDilutionOKaneLiveseyBaseCorrelationTrancheBenaimFrizRegularVariationSmileWing => {
                "111 GW-Trimmed-LIBOR-Fixing / Lewis-Forcing-Call-Convertible / OKane-Livesey-Base-Correlation / Benaim-Friz-Regular-Variation / Fujii-Takahashi-CSA-Choice / Cortazar-Naranjo-Oil-Futures / SSW-Affine-FX-Risk-Premium / BKT-Segregated-Fund-Reset / Kandel-Stambaugh-Predictive / Seppi-Specialist-Hybrid-LOB / BLT-CoJump-Diversification / PST-Housing-Composition-SDF"
            }
            Self::KozickiTinsleyShiftingEndpointTermStructureBadoerJamesLongTermCorporateGapFillingPackerZhuCdsRestructuringClausePremiumKaeckAlexanderNonAffineVarianceSwap => {
                "112 KT-Shifting-Endpoint-Yield / Badoer-James-Gap-Filling-Bond / Packer-Zhu-CDS-Restructuring / Kaeck-Alexander-CEV-VarSwap / Elouerkhaoui-Trigger-CSA-XVA / Paschke-Prokopczuk-CARMA-Spread / MSV-FX-Correlation-Risk / BCI-Sharp-Bridge-Barrier / Bellini-Bignozzi-Expectile / BRW-Dark-Pool-Competition / BHMR-Spectral-LMM-Cov / Lochstoer-Muir-Sticky-Vol-SDF"
            }
            Self::GefangKoopPotterLiborOisDecompositionFusterLoWillenIntermediaryMortgageSpreadSchonbucherSchubertCopulaIntensityJumpFordeJacquierLeeSmallTimeHestonSmile => {
                "113 GKP-LIBOR-OIS-Decomp / Fuster-Lo-Willen-MBS-Spread / Schonbucher-Schubert-Copula-Jump / FJL-Small-Time-Heston-Smile / Bielecki-Rutkowski-Hedger-BSDE / Sockin-Xiong-Commodity-Info / CHS-Capital-Constraint-CIP / Hardy-Regime-Switching-GMMB / PRS-CCA-Factor-Protocol / OHara-HFT-Quote-Toxicity / BLL-Self-Exciting-Jump / Constantinides-Ghosh-Skewness-SDF"
            }
            Self::OrphanidesWeiEvolvingMacroTermStructureMauerLewellenTaxTimingCallableBondHilscherPolletWilsonEquityToCdsLeadLagKozhanNeubergerSchneiderSkewRiskPremium => {
                "114 Orphanides-Wei-Macro-Learning / Mauer-Lewellen-Tax-Timing-Bond / HPW-Equity-CDS-Lead-Lag / KNS-Skew-Risk-Premium / Kenyon-Green-SIMM-MVA / BSB-Temperature-Energy-Spread / FFGRV-FX-Crash-Risk / Buchen-Image-Barrier / Wang-Distortion-Risk / Large-Hawkes-LOB-Resiliency / ASX-Hausman-Noise-Test / Lettau-Wachter-Duration-SDF"
            }
            Self::SchwarzMindTheGapLiquidityCreditSpreadChakrabortyYilmazAdverseSelectionConvertibleFreyBackhausInteractingIntensityCdoDeMarcoHillairetJacquierAtomZeroSmile => {
                "115 Schwarz-Mind-The-Gap-Spread / Chakraborty-Yilmaz-Convertible / Frey-Backhaus-Interacting-CDO / DMHJ-Atom-Zero-Smile / Castagna-Funding-Liquidity-XVA / Baker-Commodity-Financialization / CDCW-Dealer-Leverage-CIP / Milevsky-Salisbury-GMWB / KRS-Momentum-Mean-Reversion / Parlour-Queue-Limit-Order / Patton-Robust-Vol-Loss / KLVN-Bond-Stock-Cyclical-SDF"
            }
            Self::ChunSurveyMonetaryPolicyTermStructureSarkarCallableBondRefundingProbabilitySiriwardaneDealerCapitalCdsSpreadDemeterfiDermanKamalZouVarswapStrikeGrid => {
                "116 Chun-Survey-Monetary-Yield / Sarkar-Callable-Refunding / Siriwardane-Dealer-Capital-CDS / DDKZ-Varswap-Strike-Grid / BBM-Closeout-Convention-CVA / Shimko-Convenience-Spread-Option / LMW-Downside-Risk-FX-Carry / KWY-External-Barrier-Option / Pflug-Romisch-Wasserstein-Risk / Huberman-Stanzl-No-Manipulation / Meddahi-Eigenfunction-RV-Noise / VBBK-Short-Dividend-Strip-SDF"
            }
            Self::DubecqMonfortRenneRousselletQuadraticInterbankBasisMcConnellSchwartzLyonConvertibleNoteGrazianoRogersMarkovCdoTrancheFigueroaLopezOlafssonShortTimeLevySmile => {
                "117 DMRR-Quadratic-Interbank-Basis / McConnell-Schwartz-LYON / Graziano-Rogers-Markov-CDO / FLO-Short-Time-Levy-Smile / BCS-Arbitrage-Free-XVA-Band / Miltersen-Schwartz-Futures-Option / Bahaj-Reis-Swap-Line-CIP / Ballotta-Participating-Cliquet / Shanken-EIV-Beta-Pricing / Madhavan-Smidt-Inventory-Quote / KP-Bipower-CLT-Variance / Santos-Veronesi-Labor-Share-SDF"
            }
            Self::SmithTaylorPolicyRuleTermStructureNarayananLimZeroCouponCallProvisionCaoYuZhongOptionImpliedCdsSpreadLittlePantDiscreteDividendVarswapPde => {
                "118 Smith-Taylor-Policy-Rule-Yield / Narayanan-Lim-Zero-Callable / Cao-Yu-Zhong-Implied-Vol-CDS / Little-Pant-Discrete-Div-Varswap / Pykhtin-Zhu-MPOR-Threshold-CVA / Alexander-Venkatramanan-Spread / Campa-Chang-Target-Zone-Option / He-Keirstead-Rebholz-Lookback / Kusuoka-Spectral-Coherent-Risk / Glosten-Harris-Spread-Decomp / JPV-Noisy-Quadratic-Variation / Veronesi-Bayesian-Learning-SDF"
            }
            Self::JarrowProtterLiquiditySupplyTermStructureBoudoukhRichardsonSmithWhitelawMbsConvexityDensityGlassermanSuchintabandidCorrelationCopulaCdoTrancheGobetMiriAsymptoticTimeDependentHestonSmile => {
                "119 Jarrow-Protter-Liquidity-Curve / BRSW-MBS-Convexity-Density / Glasserman-Suchintabandid-CDO / Gobet-Miri-TD-Heston-Smile / Capponi-Frei-Collateral-XVA / Kaldor-Working-Storage-Curve / Kouri-BoP-Portfolio-FX / Detemple-Kitapbayev-Step-Barrier / Detemple-Zapatero-Habit-Portfolio / Stoll-Dealer-Inventory-Spread / Gloter-Jacod-LAN-Measurement / Kogan-Irreversible-Investment-SDF"
            }
            Self::GallmeyerHollifieldZinTaylorRuleTermStructureHoSingerSinkingFundDeliveryOptionTangYanLiquidityCharacteristicsCdsSpreadNeubergerLogContractRealizedVarianceAggregation => {
                "120 GHZ-Taylor-McCallum-Yield / Ho-Singer-Sinking-Fund-Option / Tang-Yan-Liquidity-CDS-Spread / Neuberger-Log-Contract-Variance / Hull-White-Wrong-Way-Hazard-CVA / Girma-Paulson-Soybean-Crush / Brennan-Xia-International-SDF / Buchen-Konstandatos-Images-Barrier / DBC-Exponential-Spectral-Risk / MRR-Structural-Order-Flow-Spread / Fan-Wang-Wavelet-Jump-RV / MSV-Cash-Flow-Share-SDF"
            }
            Self::KijimaTanakaLinearBasisMultiCurveSwapLauKwokCreditSpreadResetConvertibleSchloeglOkaneDistributionalTrancheLossLorigPagliaraniPascucciExplicitImpliedVols => {
                "121 Kijima-Tanaka-Basis / Lau-Kwok-Reset-Convertible / Schloegl-OKane-StudentT-CDO / LPP-Explicit-LSV-Smile / Piterbarg-CTD-CSA-Convexity / Brennan-Supply-Of-Storage / Frenkel-Levich-CIP-Band / Shepp-Shiryaev-Russian-Option / Ferson-Harvey-Conditional-Beta / Huang-Stoll-3Way-Spread / BNHLS-Subsampled-RK / BCF-Habit-Multisector-SDF"
            }
            Self::IrelandMacroNoArbitrageTermStructureDunnSpattCallableRefinancingCostCapSubrahmanyamTangWangCdsInceptionCreditRiskZhuLianHestonDiscreteVarianceSwap => {
                "122 Ireland-Macro-Yield-Curve / Dunn-Spatt-Refinancing-Cap / STW-Empty-Creditor-CDS / Zhu-Lian-Discrete-Varswap / Ghamami-Goldberg-Bilateral-CVA / Ng-Pirrong-Metal-Spread / Engel-FX-Risk-Premium / Roberts-Shortland-Hazard-Barrier / KPH-Median-Shortfall-Risk / Sadka-Permanent-Variable-Impact / Tauchen-Todorov-Realized-Laplace / Guvenen-Limited-Participation-SDF"
            }
            Self::FilipovicTrolleInterbankRiskTermStructureStantonRationalPrepaymentHeterogeneousMbsSheltonSemiAnalyticCdoSaddlepointGulisashviliAsymptoticWingTailSmile => {
                "123 Filipovic-Trolle-Interbank / Stanton-Prepayment-MBS / Shelton-Saddlepoint-CDO / Gulisashvili-Wing-Smile / BCPP-Rehypothecation-CVA / Telser-Storage-Equilibrium / McBrady-Mortal-Schill-CIP / Wilmott-Cliquet-Gamma / Balduzzi-Lynch-Transaction-Alloc / FKK-Make-Take-Cycles / Reiss-Spectral-Volatility / Jermann-Quadrini-Financial-SDF"
            }
            Self::BekaertEngstromGrenadierMoodyInvestorTermStructureJordanJorgensenKuipersCallablePuttableBondZhangZhouZhuEquityVolatilityJumpCdsSpreadZhengKwokGeneralizedCorridorVarianceSwap => {
                "124 BEG-Moody-Investor-Term / JJK-Callable-Puttable-Bond / ZZZ-Volatility-Jump-CDS / Zheng-Kwok-Corridor-Varswap / Crepey-Song-Beyond-Immersion-XVA / BCK-Power-Forward-Premia / CGZ-FX-Crash-Jump / Boyarchenko-Levendorski-RLPE-Barrier / Artzner-Multiperiod-Bellman-Risk / Parlour-LOB-Queue-Crowding / Xiu-High-Frequency-QMLE / BEX-Uncertainty-Risk-Aversion-SDF"
            }
            Self::AngeliniNobiliPicilloInterbankBorrowerLenderSpreadMayersSequentialFinancingConvertibleCallHullPredescuWhiteStructuralPassageCdoTrancheFukasawaNormalizingTransformationSmile => {
                "125 ANP-Interbank-Spread / Mayers-Sequential-Convertible / HPW-Structural-Passage-CDO / Fukasawa-Normalizing-Smile / Lou-Economic-Collateral-XVA / Chambers-Bailey-Storage / RSS-Segmented-Funding-CIP / Dai-Kwok-Extendible-Option / Jagannathan-Wang-Cond-CAPM / Admati-Pfleiderer-Intraday / Mykland-Zhang-Block-Martingale / Krusell-Smith-Heterogeneity-SDF"
            }
            Self::JardetMonfortPegoraroNearCointegratedTermStructureKingCallableCouponBondAgencyTaxValueAcharyaJohnsonInformedBankCdsLeadLagBroadieKayaExactAffineIntegratedVariance => {
                "126 JMP-Near-Cointegrated-Yield / King-Callable-Agency-Tax / Acharya-Johnson-Informed-CDS / Broadie-Kaya-Affine-Variance / Gregory-Two-Faced-BCVA / Cartea-Villaplana-Demand-Capacity / Pasquariello-Central-Bank-FX / Rich-Barrier-Rebate-Option / RUZ-Generalized-Deviation-CAPM / BMR-Competing-Liquidity-Supply / Linton-Whang-Quantilogram / CFG-Operating-Leverage-SDF"
            }
            Self::BechKleeFedFundsBargainingBasisArcherLingMcgillCollateralIncomeConstrainedMbsHerbertssonMatrixAnalyticContagionCdoTrancheTehranchiLongMaturityAsymptoticSmile => {
                "127 Bech-Klee-Fed-Funds / ALM-Constrained-MBS / Herbertsson-Contagion-CDO / Tehranchi-Long-Maturity-Smile / Lomibao-Zhu-Bridge-CVA / Considine-Larson-Oil-CY / ARS-High-Frequency-CIP / BBV-Cost-Efficient-Payoff / CCV-Strategic-Allocation / Glosten-Open-LOB-Spread / CAR-HAR-Cascade-Vol / Yogo-Durable-Consumption-SDF"
            }
            Self::BansalZhouRegimeSwitchingTermStructureAsquithMullinsConvertibleCallCashFlowAdvantageCarrWuJointStockOptionCdsValuationCrosbyDavisRatioGeneralizedVarianceSwap => {
                "128 Bansal-Zhou-Regime-Yield / Asquith-Mullins-Convertible-Call / Carr-Wu-Joint-Option-CDS / Crosby-Davis-Ratio-Varswap / Kenyon-Post-Crisis-Basis-XVA / Knittel-Roberts-Electricity-Jump / CRS-Regime-FX-Carry / ABR-Exact-Barrier-Bridge / Huberman-Kandel-Spanning / Hendershott-Menkveld-Price-Pressure / Todorov-Bollerslev-Jump-Beta / Pastor-Veronesi-Tech-Adoption-SDF"
            }
            Self::HamiltonDailyReserveMaintenanceFedFundsMatteyWallaceHousingPriceDispersionMbsBurnoutLongstaffRajanThreeFactorPortfolioCreditCdoBackusForesiWuGramCharlierYieldOptionSmile => {
                "129 Hamilton-Daily-Reserve-FedFunds / Mattey-Wallace-Housing-MBS / Longstaff-Rajan-3Factor-CDO / Backus-Foresi-Wu-Gram-Charlier / Bielecki-Crepey-Markovian-BSDE / Pindyck-Cash-Storage-Equil / CCHV-Algorithmic-FX-Arbitrage / Schoutens-Symens-Napoleon-Cliquet / Ang-Bekaert-International-Regime / Foucault-Pick-Off-Risk-Spread / ABD-Sequential-Jump-Variation / KPS-Technological-Innovation-SDF"
            }
            Self::BuraschiJiltsovMonetaryHabitInflationRiskPremiumKishLivingstonCallableDebtDeterminantsValueFortePenaStockImpliedCdsPriceDiscoveryCarrPeltsConvexityFreeImpliedVolatilitySurface => {
                "130 Buraschi-Jiltsov-Monetary-Habit / Kish-Livingston-Callable-Debt / Forte-Pena-Stock-CDS-Discovery / Carr-Pelts-Convexity-Free-Vol / Ruiz-XVA-Dynamic-WWR / Pirrong-Jermakyan-Power-Load / Muller-Dacorogna-HARCH-FX / Rogers-Zane-TimeChanged-Barrier / Tasche-Euler-ES-Allocation / Parlour-Seppi-Venue-Competition / BNV-Stochastic-Vol-Of-Vol / BKY-CashFlow-Volatility-LRR"
            }
            Self::AfonsoLagosOtcFedFundsSearchBargainingAmbroseButtimerEmbeddedMortgageDefaultPrepaymentKrekelDistressedStochasticRecoveryCdoTrancheRomanoTouziCorrelatedStochasticVolSmile => {
                "131 Afonso-Lagos-FedFunds-Search / Ambrose-Buttimer-Mortgage-Options / Krekel-Stochastic-Recovery-CDO / Romano-Touzi-StochVol-Smile / Canabarro-Duffie-LEQ-Alpha-CVA / Frechette-Fackler-Backwardation / Borio-Iqbal-McCauley-FX-CIP / Kijima-Wong-Ratchet-EIA / Bodie-Merton-Samuelson-Labor / Hasbrouck-Saar-Fleeting-Orders / CMP-Volatility-Of-RV / Ai-Information-Quality-LRR"
            }
            Self::MonfortPegoraroSwitchingVarmaTermStructureLoncarskiTerHorstVeldConvertibleArbitrageDeltaNordenWeberStockCdsBondCoMovementLeadKellerResselMuhleKarbeVarianceOptionAsymptotics => {
                "132 Monfort-Pegoraro-Switching-VARMA / Loncarski-TerHorst-Veld-Convertible / Norden-Weber-Stock-CDS-Bond / KR-MK-Variance-Option-Asymptotics / DePrisco-Rosen-Exposure-Bridge / Swindle-Generation-Stack-Spread / Melvin-Taylor-FX-Crisis-Carry / ZFV-Penalty-PDE-Barrier / Ferguson-Shockley-Debt-Proxy / Harris-Minimum-Tick-Spread / Brandt-Diebold-Range-Covariance / Hall-Intangible-Tobin-Q"
            }
            Self::FurfineInterbankOvernightCreditTieringLacourLittleBorrowerCreditMigrationPrepaymentTarashevZhuCorrelationMisspecificationCdoTrancheDurrlemanSpotDynamicsLocalImpliedVolSurface => {
                "133 Furfine-Interbank-Tiering / LaCour-Little-Credit-Prepayment / Tarashev-Zhu-CDO-Misspecification / Durrleman-Implied-To-Spot-Vol / Skoglund-Chen-Collateral-WWR / Carter-Rausser-Schmitz-Hedging / Frankel-Froot-Chartist-FX / Bernard-Li-Locally-Capped-Cliquet / Cvitanic-Karatzas-Convex-Duality / Chakravarty-Stealth-Trading / Huang-Tauchen-Jump-Contribution / STY-Countercyclical-OLG-SDF"
            }
            Self::AngPiazzesiWeiYieldCurveGdpGrowthForecastSarkarHongCallableCorporateBondEffectiveDurationJorionZhangIntraIndustryCdsCreditContagionJacquierRoomeForwardStartImpliedVolAsymptotics => {
                "134 Ang-Piazzesi-Wei-GDP-Yield / Sarkar-Hong-Callable-Duration / Jorion-Zhang-CDS-Contagion / Jacquier-Roome-Forward-Smile / Redon-Hazard-Exposure-WWR / Emery-Liu-Cointegrated-Spark / Sarno-Valente-Evolving-FX / Jeannin-Pistorius-Levy-Barrier / Gordy-Juneja-Nested-Risk / Madhavan-Cheng-Upstairs-Block / McAleer-Medeiros-HARST-RV / Mankiw-Zeldes-Stockholder-SDF"
            }
            Self::PooleWhitesellCorridorReserveDemandGreenShovenInterestRateLockInMortgageDurationChapovskyRennieTavaresStochasticIntensityCdoRenMadanQianCalibratedLocalStochasticVol => {
                "135 Poole-Whitesell-Corridor-Reserves / Green-Shoven-Mortgage-LockIn / CRT-Stochastic-Intensity-CDO / Ren-Madan-Qian-Calibrated-LSV / Sorensen-Bollier-Swap-Default / HHH-RealOption-Convenience-Yield / Jeanne-Rose-Noise-Trader-FX / Ballotta-Haberman-GAO-Cliquet / Heaton-Lucas-Background-Risk / Seppi-Upstairs-Block-Impact / Gobbi-Mancini-Jump-Covariation / Campbell-Mankiw-RuleOfThumb-SDF"
            }
            Self::BernankeReinhartSackMonetaryPolicyAlternativesYieldChoiGetmanskyTookesConvertibleArbitrageLiquidityDasHanounaSarinAccountingTransparencyCdsSpreadHowisonRafailidisRasmussenVolatilityDerivativesPde => {
                "136 BRS-Unconventional-Policy-Yield / CGT-Convertible-Arb-Liquidity / DHS-Accounting-Market-CDS / HRR-Volatility-Swap-PDE / Li-Mercurio-Jump-Default-CVA / Caldana-Fusai-Spread-Bound / Froot-Ramadorai-FX-Flows / Gobet-Euler-Killed-Barrier / CPV-Growth-Glamour-Beta / Barclay-Warner-Stealth-Lots / BNSW-Levy-Multipower-Variation / Abel-Catching-Up-Joneses-SDF"
            }
            Self::CarpenterDemiralpLiquidityEffectReserveBalancesTitmanTorousCommercialMortgageContingentClaimsFingerOneFactorCreditmetricsCdoGranularityAntonovKonikovSpectorFreeBoundarySabrSmile => {
                "137 Carpenter-Demiralp-Liquidity-Reserves / Titman-Torous-CMBS-Default / Finger-CreditMetrics-Granularity / AKS-Free-Boundary-SABR / Jarrow-Yu-Contagion-CVA / Kolb-Backwardation-Regime / MGR-FX-Swap-CIP-Liquidity / HLPS-SZHW-Ratchet-Cliquet / Viceira-Labor-Retirement-Portfolio / Saar-Block-Impact-Asymmetry / Mykland-Zhang-HFD-ANOVA / Gali-Keeping-Up-Joneses-SDF"
            }
            Self::KuttnerMonetaryPolicySurprisesBillBondYieldBlissRonnCallableTreasuryImpliedVolatilitySpreadNashikkarSubrahmanyamMahantiLatentLiquidityCdsBasisSwishchukMarkovModulatedStochasticVolVarianceSwap => {
                "138 Kuttner-FOMC-Surprise-Yield / Bliss-Ronn-Callable-Treasury / NSM-Latent-Liquidity-CDS-Basis / Swishchuk-Markov-Modulated-Varswap / BBPS-Collateralized-Longevity-CVA / Alexander-Cointegration-Spread / Mark-Monetary-FX-Predictability / Pelsser-Contour-Double-Barrier / Kalkbrener-Axiomatic-Allocation / Chan-Lakonishok-Trade-Package / Kristensen-Kernel-Spot-Vol / CLM-Markov-Switching-Dividend-SDF"
            }
            Self::BartoliniBertolaPratiDayToDayMonetaryPolicyFedFundsCaplinFreemanTracyCollateralDamageRegionalMbsRefinancingMortensenIntensityGammaStructuralCdoTrancheCastagnaMercurioConsistentVannaVolgaFxSmile => {
                "139 BBP-FedFunds-Settlement-Vol / CFT-Collateral-Damage-MBS / Mortensen-Intensity-Gamma-CDO / Castagna-Mercurio-Vanna-Volga / Picoult-Loan-Equivalent-CVA / Wright-Williams-Storage-Welfare / TPS-ESTAR-Nonlinear-FX / BMOP-Variable-Annuity-Surrender / BCDG-Cointegrated-Labor-Portfolio / CS-Order-Imbalance-Autocorr / Veraart-Jump-Part-Inference / BRZ-Exotic-Ambiguity-SDF"
            }
            Self::FlemingRemolonaMacroAnnouncementYieldCurveResponseGreenRiskShiftingConvertibleWarrantDebtBaiWuFirmFundamentalsAnchoredCdsSpreadElliottSiuChanRegimeSwitchingHestonVolatilitySwap => {
                "140 Fleming-Remolona-Macro-Yield / Green-Convertible-Risk-Shifting / Bai-Wu-Fundamentals-CDS / Elliott-Siu-Chan-Regime-VolSwap / Cooper-Mello-Swap-Default / RSS-Equilibrium-Spark-Storage / Bekaert-Hodrick-FX-Predictability / Figlewski-Gao-AMM-Barrier / Lehmann-Modest-APT-Mimicking / Dufour-Engle-Duration-Impact / Lee-Hannig-Small-Jump-Test / Weil-NonExpected-Utility-SDF"
            }
            Self::AshcraftMcAndrewsSkeiePrecautionaryReservesInterbankHendershottVanOrderContingentClaimsMortgageRefinancingPykhtinMultiFactorGaussianCopulaGranularityCdoFouqueLorigSircarSecondOrderMultiscaleVolSmile => {
                "141 AMS-Precautionary-Reserves / HVO-Contingent-Claims-Mortgage / Pykhtin-MultiFactor-CDO / FLS-SecondOrder-Multiscale-Smile / Lipton-Sepp-Structural-Jump-CVA / Working-Supply-Of-Storage / Dumas-Shipping-Cost-Real-FX / BKR-Universal-VA-GMB-Ratchet / Wachter-Mean-Reverting-Portfolio / Keim-Madhavan-Upstairs-Leakage / Todorov-Characteristic-Jump-SV / Constantinides-Internal-Habit-SDF"
            }
            Self::BalduzziBertolaForesiTargetChangeTermStructureVuNonconvertibleBondCallDelayWealthTransferQiuYuEndogenousDealerDepthCdsLiquidityBernardCuiDiscreteSamplingVarianceSwapAsymptotics => {
                "142 BBF-Target-Change-Yield / Vu-Bond-Call-Delay / Qiu-Yu-Endogenous-CDS-Depth / Bernard-Cui-Discrete-Varswap / Hull-White-FVA-DVA-Wedge / Borovkova-Geman-Seasonal-Spread / Flood-Rose-Virtual-FX / Carr-Protected-Barrier / Cherny-Weighted-VaR-Allocation / JKL-Trade-Frequency-Volatility / Zhang-Multiscale-RV / Labadie-Stochastic-Inflation-SDF"
            }
            Self::DemiralpPreslopskyWhitesellFedFundsIntradayRegimeConstantinidesCompetitiveBlockWarrantConversionGordyAsymptoticSingleRiskFactorPortfolioInvariantCdoDermanKaniStochasticImpliedTreeSurfaceDrift => {
                "143 DPW-Intraday-FedFunds / Constantinides-Competitive-Warrant / Gordy-ASRF-Granularity-CDO / Derman-Kani-Stochastic-Tree / Huge-Lando-Rating-Swap / Hirshleifer-Producer-Futures / Obstfeld-Rogoff-Redux-FX / TL-Participating-Bonus-Cliquet / Barberis-Parameter-Uncertainty / HLM-Block-Speed-Impact / Curci-Corsi-DST-RV / Jermann-Production-Habit-SDF"
            }
            Self::PooleRascheThorntonMarketAnticipationMonetaryPolicyEderingtonStockRefundingCallOptimalDelayYieldCampbellTakslerIdiosyncraticEquityVolatilityCreditSpreadItkinCarrGeneralizedPowerLevyVarianceSwap => {
                "144 PRT-Policy-Anticipation / Ederington-Stock-Call-Delay / Campbell-Taksler-Idio-Vol-Credit / Itkin-Carr-Power-Levy-Varswap / Litzenberger-Swap-Default-Reset / Fama-French-Metals-Inventory / Krugman-Target-Zone-FX / LLH-Moving-Barrier-Mirror / JST-Inf-Convolution-Risk / Subramanian-Jarrow-Liquidity-Discount / Mykland-Zhang-ANOVA-Vol / HST-Robust-Permanent-Income-SDF"
            }
            Self::ClouseDowDiscountWindowStigmaFixedCostFedFundsMcConnellSinghRationalPrepaymentCmoTrancheValuationGibsonSyntheticCdoTrancheCorrelationLeverageBrittenJonesNeubergerOptionImpliedStochasticVol => {
                "145 Clouse-Dow-Discount-Stigma / McConnell-Singh-Rational-CMO / Gibson-Synthetic-CDO-Leverage / BJN-Option-Implied-SV / Duffie-Liu-Floating-Fixed-Spread / Roll-Orange-Juice-Weather / Meese-Rogoff-OOS-FX-Disconnect / Persson-Aase-Guaranteed-Cliquet / Kim-Omberg-Nonmyopic-Allocation / Hasbrouck-VAR-Information-Share / Patton-Robust-QLIKE-MSE / Alvarez-Jermann-Solvency-SDF"
            }
            Self::BackusZinReverseEngineeringArmaYieldCurveCrabbeCallableCorporateBondInterestRateUncertaintyRutkowskiArmstrongCreditDefaultSwaptionFepCuiKirkbyNguyenGeneralStochasticVolDiscreteVarswap => {
                "146 Backus-Zin-ARMA-Yield / Crabbe-Callable-Uncertainty / Rutkowski-Armstrong-CDS-FEP / CKN-Discrete-SV-Varswap / Jarrow-Turnbull-XCCS-Credit / Dempster-Hong-Spread-FFT / Svensson-Target-Zone-Drift / Hui-Time-Dependent-Barrier / Fischer-One-Sided-Moment-Risk / BHK-Net-Turnover-Impact / ASM-Random-Discrete-Sampling / Sundaresan-Habit-Smoothness-SDF"
            }
            Self::HoSaundersDealerInterestRateMarginInterbankSpreadMikkelsonConvertibleDebtForcedConversionSignalingFreyMcNeilDependentDefaultsLatentVariableCdoRubinsteinImpliedBinomialTreeEdgeworthSmile => {
                "147 Ho-Saunders-Dealer-Margin / Mikkelson-Forced-Conversion / Frey-McNeil-Latent-Tail-CDO / Rubinstein-Implied-Tree-Smile / Titman-Asymmetric-Swap-Choice / Dusak-Commodity-CAPM-Beta / Dornbusch-FX-Overshooting / Boyle-Schwartz-Equity-Guarantee / BSL-Strategic-Allocation / Easley-OHara-Trade-Size-Spread / BNS-Realized-Vol-Error-CLT / Mankiw-Shock-Concentration-SDF"
            }
            Self::AngPiazzesiBergomiGordyPykhtinKunitomoGibsonBauerBekaertKalkbrenerObizhaevaBnsMerton => {
                "148 Ang-Piazzesi-Yield / Bergomi-Forward-Variance / Gordy-ASRF / Pykhtin-MPOR / Kunitomo-Ikeda-Barrier / Gibson-Schwartz-Storage / Bauer-Rudebusch-QE / Bekaert-Hodrick-FX / Kalkbrener-Allocation / Obizhaeva-Wang-Impact / BNS-Quarticity / Merton-CCAPM"
            }
        }
    }
}
