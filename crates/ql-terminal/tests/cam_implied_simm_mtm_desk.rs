use ql_portfolio::MultiCurveMarketSnapshot;
use ql_terminal::prelude::{
    AnalyticAutoDeltaHedgedOptionEngine, AnalyticCrossAssetLgmEqEngine, CamImpliedEqVol,
    CamImpliedFxVol, CamImpliedLgmEqDejdSummary, CamImpliedSimmMtmDesk, CamImpliedSimmMtmError,
    CamImpliedSimmMtmSnapshot, CamImpliedSwaptionVol, CommodityApoSurface,
    CommodityAverageBasisPriceCurve, CommodityBasisPriceCurve, CrossAssetImpliedTermStructures,
    DatedBondBasket, DatedForwardVolatilityAgreement, DatedFxKikoBarrierOption, DatedKnockOutSwap,
    DatedMtmResetXccyBasisSwap, DatedStrikeResettableOption, DatedWorstOfBasketSwap,
    DefaultableEquityJumpDiffusion, DynamicSimmSmrcMultiStateSummary, FxVolTimeWeighting,
    LgmCallableBasketKoDigitalSummary, MtmResetXccyBasisHelper, MtmXccyFxKikoVolWeightSummary,
    MultiStateNpvAggregator, NumericLgmCallableBondEngine, OptionStripperCommodityApoBasisSummary,
    OptionSurfaceStripper, PathwiseDynamicSimmCalculator, RateDigitalCallSpreadEngine,
    SaCcrSaCvaCrifGenerator, SimmVersion, SmrcCapitalCalculator, StrippedVolSurface,
    WorstOfResettableFvaAutoHedgeSummary, solve_implied_bond_spread,
};
use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};

#[test]
fn prelude_and_tab_153_exports_and_tab_count() {
    assert_eq!(TabId::TAB_COUNT, 154);
    assert_eq!(TabId::ALL.len(), 154);
    assert_eq!(
        TabId::ALL[152],
        TabId::CamImpliedDynamicSimmMtmXccyLgmCallableDesk
    );
    assert_eq!(
        TabId::CamImpliedDynamicSimmMtmXccyLgmCallableDesk.label(),
        "153 CAM-Implied-TS / Dyn-SIMM-SMRC / Opt-APO-Strip / MtM-XCCY-KIKO / LGM-Call-KO / WorstOf-FVA"
    );

    let _ = std::any::type_name::<CamImpliedSimmMtmDesk>();
    let _ = std::any::type_name::<CamImpliedSimmMtmSnapshot>();
    let _ = std::any::type_name::<CamImpliedSimmMtmError>();
    let _ = std::any::type_name::<CamImpliedLgmEqDejdSummary>();
    let _ = std::any::type_name::<DynamicSimmSmrcMultiStateSummary>();
    let _ = std::any::type_name::<OptionStripperCommodityApoBasisSummary>();
    let _ = std::any::type_name::<MtmXccyFxKikoVolWeightSummary>();
    let _ = std::any::type_name::<LgmCallableBasketKoDigitalSummary>();
    let _ = std::any::type_name::<WorstOfResettableFvaAutoHedgeSummary>();

    // Verify all Stage-2 domain types are cleanly re-exported through ql_terminal::prelude.
    let _ = std::any::type_name::<CrossAssetImpliedTermStructures<f64>>();
    let _ =
        std::any::type_name::<CamImpliedSwaptionVol<'_, f64, ql_curves::FlatForwardCurve<f64>>>();
    let _ = std::any::type_name::<CamImpliedFxVol<'_, f64>>();
    let _ = std::any::type_name::<CamImpliedEqVol<'_, f64>>();
    let _ = std::any::type_name::<AnalyticCrossAssetLgmEqEngine<f64>>();
    let _ = std::any::type_name::<DefaultableEquityJumpDiffusion<f64>>();
    let _ = std::any::type_name::<PathwiseDynamicSimmCalculator<f64>>();
    let _ = std::any::type_name::<SaCcrSaCvaCrifGenerator>();
    let _ = std::any::type_name::<SmrcCapitalCalculator>();
    let _ = std::any::type_name::<MultiStateNpvAggregator<f64>>();
    let _ = std::any::type_name::<OptionSurfaceStripper<f64>>();
    let _ = std::any::type_name::<StrippedVolSurface<f64>>();
    let _ = std::any::type_name::<CommodityApoSurface<f64>>();
    let _ = std::any::type_name::<CommodityBasisPriceCurve<f64>>();
    let _ = std::any::type_name::<CommodityAverageBasisPriceCurve<f64>>();
    let _ = std::any::type_name::<DatedMtmResetXccyBasisSwap<f64>>();
    let _ = std::any::type_name::<MtmResetXccyBasisHelper<f64>>();
    let _ = std::any::type_name::<DatedFxKikoBarrierOption<f64>>();
    let _ = std::any::type_name::<FxVolTimeWeighting>();
    let _ = std::any::type_name::<NumericLgmCallableBondEngine<f64>>();
    let _ = solve_implied_bond_spread::<f64, ql_curves::FlatForwardCurve<f64>>;
    let _ = std::any::type_name::<DatedBondBasket<f64>>();
    let _ = std::any::type_name::<DatedKnockOutSwap<f64>>();
    let _ = std::any::type_name::<RateDigitalCallSpreadEngine<f64>>();
    let _ = std::any::type_name::<DatedWorstOfBasketSwap<f64>>();
    let _ = std::any::type_name::<DatedStrikeResettableOption<f64>>();
    let _ = std::any::type_name::<DatedForwardVolatilityAgreement<f64>>();
    let _ = std::any::type_name::<AnalyticAutoDeltaHedgedOptionEngine<f64>>();
}

#[test]
fn all_five_scenarios_evaluate_and_satisfy_financial_invariants() {
    let mut desk = CamImpliedSimmMtmDesk::new();
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ];

    let mut snaps = Vec::with_capacity(scenarios.len());
    for scenario in scenarios {
        desk.set_scenario(scenario);
        assert!(desk.snapshot().is_none());
        let snap = desk
            .evaluate()
            .expect("CamImpliedSimmMtmDesk evaluation should succeed");
        snap.validate()
            .expect("CamImpliedSimmMtmSnapshot invariants must hold");
        assert_eq!(snap.ref_date().ymd(), (2026, 2, 2));
        assert_eq!(snap.scenario(), scenario);

        // 1. CAM Implied Term Structures, LGM-EQ & DEJD
        let p1 = snap.cam_implied_lgm_eq_dejd();
        assert!(p1.t0_df_recovery_error < 1e-13);
        assert!(p1.swaption_normal_vol_1y2y > 0.0);
        assert!(p1.swaption_shifted_ln_vol_1y2y > 0.0);
        assert!(p1.cam_implied_fx_vol_1y > 0.0);
        assert!(p1.cam_implied_eq_vol_1y > 0.0);
        assert!(p1.lgm_eq_pcp_max_error < 1e-10);
        assert!(p1.lgm_eq_quanto.quanto_adjustment > 1.0);
        assert!(p1.dejd_mass_conservation_error < 1e-12);
        assert!(p1.dejd_credit_equity_skew > 0.02);

        // 2. Pathwise Dynamic SIMM v2.8, SA-CVA, SMRC & Multi-State NPV
        let p2 = snap.dyn_simm_smrc_multistate();
        assert_eq!(p2.simm_call.version, SimmVersion::V2_8);
        assert_eq!(p2.simm_post.version, SimmVersion::V2_8);
        assert!(p2.simm_call.mva > p2.simm_post.mva);
        assert!(p2.t0_crif_simm_agreement_error < 1e-9 * (1.0 + p2.simm_call.expected_im[0]));
        assert!(p2.sa_cva_total > 0.0 && p2.sa_cva_delta > 0.0 && p2.sa_cva_vega > 0.0);
        assert_eq!(p2.smrc_report.asset_class_capital.len(), 5);
        assert!(p2.smrc_conservation_error < 1e-9 * (1.0 + p2.smrc_report.total_rwa));
        assert!(
            p2.multistate_csa.sum_netting_set_expected_shortfall
                < p2.multistate_uncoll.sum_netting_set_expected_shortfall
        );
        assert!(p2.multistate_euler_max_error < 1e-9);

        // 3. Option Surface Stripper, Commodity APO Surface & Basis Curves
        let p3 = snap.stripper_apo_basis();
        assert!(p3.stripped_max_vol_error < 1e-11);
        assert!(p3.stripped_max_fwd_error < 1e-10);
        assert!(p3.stripped_max_df_error < 1e-11);
        assert!(p3.apo_n1_recovery_error < 1e-11);
        assert!(p3.apo_atm_vol_1y < p3.stripped_atm_vol_1y);
        assert!(p3.avg_basis_max_reprice_error < 1e-11);
        assert!(p3.avg_basis_roundtrip_error < 1e-11);

        // 4. MtM-Reset XCCY, FX KIKO-KOKI Duality & FX Vol Time-Weighting
        let p4 = snap.mtm_xccy_kiko_vol();
        assert_eq!(p4.bootstrapped_pillars, 4);
        assert!(p4.helper_max_npv_residual < 1e-11);
        assert!(p4.mtm_leg_decomp_error < 1e-8);
        assert!(p4.mtm_fair_spread_roundtrip_error < 1e-7);
        assert!(p4.kiko_static_rep_error < 1e-11);
        assert!(p4.kiko_koki_duality_error < 1e-11);
        assert!(p4.kiko_independent.price <= p4.kiko_seq_ki_ko.price + 1e-12);
        assert!(p4.fx_vol_sunday < p4.fx_vol_friday);
        assert!(p4.fx_weekend_var_flat_error < 1e-13);
        assert!((p4.fx_event_variance_ratio - 4.0).abs() < 1e-10);

        // 5. Numeric 1F LGM Risky Callable Bond, Bond Basket, KO Swap & Rate Digitals
        let p5 = snap.lgm_callable_ko_digital();
        assert!(p5.putable_bond.dirty_npv > p5.plain_bond.dirty_npv);
        assert!(p5.plain_bond.dirty_npv > p5.callable_bond.dirty_npv);
        assert!(p5.callable_bond.embedded_option_value < 0.0);
        assert!(p5.implied_spread_roundtrip_error < 1e-10);
        assert_eq!(p5.bond_basket.constituents.len(), 4);
        assert_eq!(p5.bond_basket.issuer_jtd.len(), 3);
        assert!(p5.basket_jtd_conservation_error < 1e-9);
        assert!(
            p5.knockout_partition_npv_error < 1e-9 * 1_000_000.0,
            "KO partition NPV error too large: {}",
            p5.knockout_partition_npv_error
        );
        assert!(p5.knockout_partition_surv_error < 1e-8);
        assert!(p5.rate_digital_con_parity_error < 1e-5);
        assert!(p5.rate_digital_call_spread_diff < 5e-2);

        // 6. Worst-Of Autocallable Swap, Strike-Resettable, FVA & Auto-Delta-Hedge
        let p6 = snap.worstof_reset_fva_hedge();
        assert!(p6.worstof_decomp_error < 1e-8);
        assert!(
            p6.worstof_total_autocall_prob >= 0.0 && p6.worstof_total_autocall_prob <= 1.0 + 1e-12
        );
        assert!(p6.strike_reset_single_quad_diff < 1e-7);
        assert!(p6.strike_reset_multi.price > p6.strike_reset_single_analytic.price);
        assert!(
            p6.strike_reset_single_analytic.price > p6.strike_reset_single_analytic.vanilla_price
        );
        assert!(p6.fva_roundtrip_error < 1e-11);
        assert!(p6.fva_vol_diff.fair_forward_vol < p6.fva_vol_diff.unadjusted_forward_vol);
        assert!(p6.auto_hedge_step_pnl_conservation_error < 1e-8);

        snaps.push(snap);
    }

    let normal = &snaps[0];
    let rates_up = &snaps[1];
    let eq_crash = &snaps[2];
    let credit_wide = &snaps[3];
    let stagflation = &snaps[4];

    // Economic comparative statics across scenarios:
    // 1. Rates +50bp raises 2Y par swap rate & IBOR digital call, lowers callable bond & KO survival.
    assert!(
        rates_up.cam_implied_lgm_eq_dejd().t0_swap_par_rate_2y
            > normal.cam_implied_lgm_eq_dejd().t0_swap_par_rate_2y + 0.004
    );
    assert!(
        rates_up.lgm_callable_ko_digital().callable_bond.dirty_npv
            < normal.lgm_callable_ko_digital().callable_bond.dirty_npv
    );
    assert!(
        rates_up
            .lgm_callable_ko_digital()
            .rate_digital_ibor_call
            .npv
            > normal.lgm_callable_ko_digital().rate_digital_ibor_call.npv
    );
    assert!(
        rates_up
            .lgm_callable_ko_digital()
            .knockout_swap_bermudan
            .survival_probability
            < normal
                .lgm_callable_ko_digital()
                .knockout_swap_bermudan
                .survival_probability
    );

    // 2. Equity crash / vol spike raises CAM EQ/FX vols, DEJD OTM put IV, FVA fair vol, WorstOf put,
    //    and auto-delta-hedge expected gamma P&L (realized vol > base hedge vol).
    assert!(
        eq_crash.cam_implied_lgm_eq_dejd().cam_implied_eq_vol_1y
            > normal.cam_implied_lgm_eq_dejd().cam_implied_eq_vol_1y
    );
    assert!(
        eq_crash.cam_implied_lgm_eq_dejd().dejd_otm_put_iv_1y
            > normal.cam_implied_lgm_eq_dejd().dejd_otm_put_iv_1y
    );
    assert!(
        eq_crash.cam_implied_lgm_eq_dejd().dejd_survival_1y
            < normal.cam_implied_lgm_eq_dejd().dejd_survival_1y
    );
    assert!(
        eq_crash
            .worstof_reset_fva_hedge()
            .fva_straddle
            .fair_forward_vol
            > normal
                .worstof_reset_fva_hedge()
                .fva_straddle
                .fair_forward_vol
    );
    assert!(
        eq_crash
            .worstof_reset_fva_hedge()
            .worstof_swap
            .downside_put_npv
            > normal
                .worstof_reset_fva_hedge()
                .worstof_swap
                .downside_put_npv
    );
    assert!(
        eq_crash.worstof_reset_fva_hedge().auto_hedge_expected_pnl
            > normal.worstof_reset_fva_hedge().auto_hedge_expected_pnl
    );

    // 3. Credit widening lowers DEJD survival & bond basket NPV, steepens DEJD credit-equity skew,
    //    raises callable OAS, SIMM MVA, SA-CVA, multi-state migration ES, and widens MtM-XCCY basis.
    assert!(
        credit_wide.cam_implied_lgm_eq_dejd().dejd_survival_1y
            < normal.cam_implied_lgm_eq_dejd().dejd_survival_1y
    );
    assert!(
        credit_wide
            .cam_implied_lgm_eq_dejd()
            .dejd_credit_equity_skew
            > normal.cam_implied_lgm_eq_dejd().dejd_credit_equity_skew
    );
    assert!(
        credit_wide
            .lgm_callable_ko_digital()
            .callable_implied_spread
            > normal.lgm_callable_ko_digital().callable_implied_spread
    );
    assert!(
        credit_wide.lgm_callable_ko_digital().bond_basket.dirty_npv
            < normal.lgm_callable_ko_digital().bond_basket.dirty_npv
    );
    assert!(
        credit_wide.dyn_simm_smrc_multistate().simm_call.mva
            > normal.dyn_simm_smrc_multistate().simm_call.mva
    );
    assert!(
        credit_wide.dyn_simm_smrc_multistate().sa_cva_total
            > normal.dyn_simm_smrc_multistate().sa_cva_total
    );
    assert!(
        credit_wide
            .dyn_simm_smrc_multistate()
            .multistate_uncoll
            .sum_netting_set_expected_shortfall
            > normal
                .dyn_simm_smrc_multistate()
                .multistate_uncoll
                .sum_netting_set_expected_shortfall
    );
    assert!(
        credit_wide
            .mtm_xccy_kiko_vol()
            .mtm_swap
            .fair_foreign_spread
            .unwrap()
            < normal
                .mtm_xccy_kiko_vol()
                .mtm_swap
                .fair_foreign_spread
                .unwrap()
    );

    // 4. Stagflation (commodity/FX/rates shock) raises stripped & APO commodity vol/price and SMRC capital.
    assert!(
        stagflation.stripper_apo_basis().base_forward_1y
            > normal.stripper_apo_basis().base_forward_1y + 10.0
    );
    assert!(
        stagflation.stripper_apo_basis().stripped_atm_vol_1y
            > normal.stripper_apo_basis().stripped_atm_vol_1y
    );
    assert!(
        stagflation.stripper_apo_basis().apo_call_price_1y
            > normal.stripper_apo_basis().apo_call_price_1y
    );
    assert!(
        stagflation
            .dyn_simm_smrc_multistate()
            .smrc_report
            .total_capital
            > normal.dyn_simm_smrc_multistate().smrc_report.total_capital
    );
    assert!(
        (stagflation.mtm_xccy_kiko_vol().kiko_independent.price
            - normal.mtm_xccy_kiko_vol().kiko_independent.price)
            .abs()
            > 1e-4
    );
}

#[test]
fn render_frame_is_deterministic_plain_ascii_and_box_aligned() {
    let mut desk = CamImpliedSimmMtmDesk::new();

    let uncached = desk
        .render_frame()
        .expect("uncached render_frame should succeed");
    let snap = desk.evaluate().expect("evaluate should succeed");
    let cached = desk
        .render_frame()
        .expect("cached render_frame should succeed");
    let snap_frame = snap
        .render_frame()
        .expect("snapshot render_frame should succeed");

    assert_eq!(uncached, cached);
    assert_eq!(cached, snap_frame);
    assert!(cached.is_ascii(), "frame must be strictly plain ASCII");
    assert!(!cached.contains('\x1b'));
    assert!(!cached.contains("NaN") && !cached.contains("inf"));

    for token in [
        "CAM-IMPLIED-TS / DYN-SIMM-SMRC / OPT-APO / MTM-XCCY-KIKO / LGM-CALL / WORSTOF",
        "2026-02-02",
        "SCENARIO: NORMAL",
        "TAB #153 LIVE METRIC:",
        "[1] CAM IMPLIED TERM STRUCTURES / ANALYTIC LGM-EQ (NAT/COMP/QNT) / DEJD SKEW",
        "[2] PATHWISE DYNAMIC SIMM v2.8 / CRIF SA-CVA / SMRC CAPITAL / MULTI-STATE NPV",
        "[3] OPTION SURFACE STRIPPER / COMMODITY APO VOL SURFACE / BASIS CURVES",
        "[4] MTM-RESET XCCY BASIS / FX KIKO-KOKI DUALITY / TIME-WEIGHTED FX VOL",
        "[5] LGM RISKY CALLABLE BOND / BOND BASKET / KNOCK-OUT SWAP / RATE DIGITALS",
        "[6] WORST-OF AUTOCALL SWAP / STRIKE-RESETTABLE / FVA / AUTO-DELTA-HEDGE",
        "Implied TS",
        "LGM-EQ & DEJD",
        "Dyn SIMM v2.8",
        "SMRC & MState",
        "Strip -> APO",
        "Basis Curves 1Y",
        "MtM-XCCY (4p)",
        "KIKO & VolWgt",
        "LGM Call/Basket",
        "KO Swap / Dig",
        "WorstOf & Reset",
        "FVA & AutoHedge",
    ] {
        assert!(
            cached.contains(token),
            "missing `{token}` in rendered frame:\n{cached}"
        );
    }

    let widths: Vec<usize> = cached.lines().map(str::len).collect();
    assert!(widths.len() >= 26);
    assert!(
        widths.iter().all(|&w| w == widths[0]),
        "misaligned ASCII border widths: {widths:?}\n{cached}"
    );

    desk.set_scenario(ScenarioKind::StagflationPlus150Bp);
    let stressed = desk.render_frame().expect("stressed render_frame");
    assert!(stressed.contains("SCENARIO: STAGFLATION +150BP"));
    assert_ne!(cached, stressed);

    // Ensure key rows are not truncated at the right border in both normal and stressed frames.
    for frame in [&cached, &stressed] {
        for (prefix, end_token) in [
            ("Implied TS", "DfErr:"),
            ("Dyn SIMM v2.8", "rec)"),
            ("SMRC & MState", "Err:"),
            ("KIKO & VolWgt", "Ev:4.0x"),
            ("KO Swap / Dig", "CS:"),
            ("FVA & AutoHedge", "ExpPnL:"),
        ] {
            let row = frame
                .lines()
                .find(|l| l.contains(prefix))
                .unwrap_or_else(|| panic!("missing row `{prefix}`"));
            assert!(
                row.contains(end_token),
                "row `{prefix}` appears truncated (missing `{end_token}`): {row}"
            );
        }
    }
}

#[test]
fn desk_workstation_tab_153_live_metric_reacts_smoothly_and_invalid_inputs_return_err() {
    let mut ws = DeskWorkstation::new();
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ];
    let mut values = Vec::with_capacity(scenarios.len());
    for scenario in scenarios {
        ws.set_scenario(scenario);
        let frame = ws.step_tick();
        let val = frame
            .tab_live_metric(TabId::CamImpliedDynamicSimmMtmXccyLgmCallableDesk)
            .expect("Tab 153 metric must be populated");
        assert!(
            val.is_finite(),
            "Tab 153 live metric must be finite in {scenario:?}"
        );
        values.push(val);
    }
    for i in 0..values.len() {
        for j in (i + 1)..values.len() {
            assert!(
                (values[i] - values[j]).abs() > 1e-9,
                "Tab 153 live metric did not react between {:?} ({}) and {:?} ({})",
                scenarios[i],
                values[i],
                scenarios[j],
                values[j]
            );
        }
    }

    // Malformed market inputs must return Err cleanly without panicking.
    let mut desk = CamImpliedSimmMtmDesk::new();
    let base: MultiCurveMarketSnapshot = desk.scenario_market();

    let mut bad_fx = base.clone();
    bad_fx.fx_spots.clear();
    assert!(desk.evaluate_market(&bad_fx).is_err());

    let mut nan_quote = base.clone();
    nan_quote.curve_groups[0].quotes[0] = f64::NAN;
    assert!(desk.evaluate_market(&nan_quote).is_err());

    let mut neg_vol = base.clone();
    neg_vol.eq_vols[0] = -0.10;
    assert!(desk.evaluate_market(&neg_vol).is_err());

    let mut bad_corr = base;
    bad_corr.correlations[0] = 1.25;
    assert!(desk.evaluate_market(&bad_corr).is_err());
}

#[test]
fn uncached_render_rejects_the_same_layout_mismatch_as_evaluation() {
    let mut desk = CamImpliedSimmMtmDesk::new();
    desk.evaluate().unwrap();
    let market = desk.base_market_mut();
    market.eq_spots.push(50.0);
    market.eq_vols.push(0.1);
    assert!(desk.snapshot().is_none());
    let err = desk.evaluate().unwrap_err();
    assert_eq!(err.message(), "market layout mismatch");
    assert_eq!(desk.render_frame().unwrap_err(), err);
}

#[test]
fn high_index_levels_produce_live_metrics() {
    let mut market = DeskWorkstation::new().base_market;
    for spot in [4000.0, 5000.0, 6000.0, 7000.0, 8000.0] {
        market.eq_spot = spot;
        let metric = ql_terminal::cam_implied_simm_mtm_desk_live_metric(&market, 0.0);
        assert!(
            metric.is_finite() && metric > 0.0,
            "spot {spot} returned {metric}"
        );
    }
}
