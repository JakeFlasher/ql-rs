use ql_terminal::prelude::{
    CamHestonSvSummary, HybridFxPrdcSlvSummary, SotaCrossAssetDesk, SotaCrossAssetDeskError,
    SotaCrossAssetSnapshot, SsrdFmmInflationSummary, StorageSwing2fSummary, SvjPideSummary,
    XvaCsaWwrPredealSummary,
};
use ql_terminal::{DeskKind, DeskWorkstation, ScenarioKind, TabId, render_desk_frame};

#[test]
fn prelude_and_tab_154_exports_and_tab_count() {
    assert_eq!(TabId::TAB_COUNT, 154);
    assert_eq!(TabId::ALL.len(), 154);
    assert_eq!(TabId::ALL[153], TabId::SotaCrossAssetV3V4Desk);
    assert_eq!(
        TabId::SotaCrossAssetV3V4Desk.label(),
        "154 CAM-Heston-SV / SVJ-PIDE / 3F-PRDC-SLV / SSRD-FMM-JY3F / 2F-Storage-Swing / XVA-CSA-WWR"
    );

    let _ = std::any::type_name::<SotaCrossAssetDesk>();
    let _ = std::any::type_name::<SotaCrossAssetSnapshot>();
    let _ = std::any::type_name::<SotaCrossAssetDeskError>();
    let _ = std::any::type_name::<CamHestonSvSummary>();
    let _ = std::any::type_name::<SvjPideSummary>();
    let _ = std::any::type_name::<HybridFxPrdcSlvSummary>();
    let _ = std::any::type_name::<SsrdFmmInflationSummary>();
    let _ = std::any::type_name::<StorageSwing2fSummary>();
    let _ = std::any::type_name::<XvaCsaWwrPredealSummary>();
}

#[test]
fn sota_cross_asset_desk_evaluates_invariants_and_reacts_to_scenarios() {
    let normal = SotaCrossAssetDesk::with_scenario(ScenarioKind::Normal)
        .evaluate()
        .expect("normal evaluation");
    normal.validate().expect("normal invariants");
    assert!(normal.cam_heston_sv.fx_heston_call_1y > 0.0);
    assert!(normal.cam_heston_sv.eq_native_call_1y > 0.0);
    assert!(normal.svj_pide.bates_amer_put >= normal.svj_pide.bates_euro_put - 1e-6);
    assert!(normal.svj_pide.kou_down_out_call > 0.0);
    assert!(normal.hybrid_fx_prdc_slv.fx_slv_mass_err < 1e-8);
    assert!(normal.ssrd_fmm_inflation.ssrd_callable_dirty > 0.0);
    assert!(normal.ssrd_fmm_inflation.fmm_rfr_caplet > 0.0);
    assert!(normal.storage_swing_2f.storage_2f_total > 0.0);
    assert!(normal.storage_swing_2f.swing_2f_total > 0.0);
    assert!(normal.xva_csa_wwr_predeal.euler_conservation_err < 1e-9);
    assert!(normal.xva_csa_wwr_predeal.kkt_compression_savings >= -1e-9);
    assert!(normal.xva_csa_wwr_predeal.cva_wwr > 0.0);
    assert!(normal.xva_csa_wwr_predeal.kva_saccr > 0.0);

    let crash = SotaCrossAssetDesk::with_scenario(ScenarioKind::EquityCrashMinus15Pct)
        .evaluate()
        .expect("equity crash evaluation");
    let credit = SotaCrossAssetDesk::with_scenario(ScenarioKind::CreditWideningPlus100Bp)
        .evaluate()
        .expect("credit blowout evaluation");
    let stag = SotaCrossAssetDesk::with_scenario(ScenarioKind::StagflationPlus150Bp)
        .evaluate()
        .expect("stagflation evaluation");

    assert!(crash.svj_pide.bates_amer_put > normal.svj_pide.bates_amer_put);
    assert!(
        credit.ssrd_fmm_inflation.ssrd_callable_dirty
            < normal.ssrd_fmm_inflation.ssrd_callable_dirty
    );
    assert!(credit.xva_csa_wwr_predeal.cva_wwr > normal.xva_csa_wwr_predeal.cva_wwr);
    assert!((stag.composite_live_metric - normal.composite_live_metric).abs() > 1e-3);

    let frame = render_desk_frame(DeskKind::SotaCrossAsset, ScenarioKind::Normal, true)
        .expect("render plain frame");
    assert!(frame.is_ascii());
    assert!(frame.contains("TAB #154 LIVE METRIC:"));
    assert!(frame.contains("SOTA CROSS-ASSET DESK"));
    assert!(!frame.contains("NaN") && !frame.contains("inf"));
}

#[test]
fn workstation_tab_154_live_metric_reacts_across_scenarios() {
    let mut ws = DeskWorkstation::new();
    let mut vals = Vec::new();
    for sc in [
        ScenarioKind::Normal,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(sc);
        let f = ws.step_tick();
        let m = f
            .tab_live_metric(TabId::SotaCrossAssetV3V4Desk)
            .expect("Tab 154 metric populated");
        assert!(m.is_finite(), "non-finite Tab 154 metric for {sc:?}");
        vals.push(m);
    }
    assert!((vals[0] - vals[1]).abs() > 1e-4);
    assert!((vals[0] - vals[3]).abs() > 1e-4);
}
