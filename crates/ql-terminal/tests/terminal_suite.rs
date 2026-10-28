use ql_terminal::{
    BrailleCanvas, ChartMode, DeskWorkstation, ScenarioKind, TabId, render_diverging_bar,
    render_sparkline,
};

#[test]
fn braille_canvas_and_sparkline_rasterize_accurately() {
    let mut canvas = BrailleCanvas::new(8, 4);
    canvas.draw_line(
        0,
        0,
        canvas.width as isize - 1,
        canvas.height as isize - 1,
        [0, 220, 255],
    );
    let lines = canvas.render_lines(false);
    assert!(
        lines
            .iter()
            .any(|line| line.chars().any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)))
    );
    let spark = render_sparkline(&[-1.0, 0.0, 1.0], 12);
    assert_eq!(spark.chars().count(), 12);
    assert!(spark.contains('▁') && spark.contains('█'));
    let bar = render_diverging_bar(-2.0, 4.0, 8, false);
    assert_eq!(bar.chars().count(), 17);
    assert_eq!(bar.chars().nth(8), Some('│'));
    let positive = render_diverging_bar(2.0, 4.0, 8, false);
    assert_eq!(positive.chars().count(), 17);
    assert_eq!(positive.chars().nth(8), Some('│'));
    let colored = render_diverging_bar(2.0, 4.0, 8, true);
    assert!(colored.contains("\x1b[38;2;0;230;140m"));
}

#[test]
fn workstation_multi_asset_ticks_and_stress_scenarios_are_consistent() {
    let mut ws = DeskWorkstation::new();
    let first = ws.step_tick();
    let micro = ws.step_tick();
    assert!(!micro.dag_curves_rebuilt);
    assert!(micro.dag_recomputed_trades < micro.dag_total_trades);
    let normal_plot = ws.render_dashboard(&first, false);
    ws.set_scenario(ScenarioKind::RatesPlus50Bp);
    let rates = ws.step_tick();
    assert!(rates.dag_curves_rebuilt);
    assert!(
        rates.total_npv != first.total_npv
            || rates.ir_dv01_buckets.iter().any(|(_, x)| x.abs() > 0.0)
    );
    let rates_plot = ws.render_dashboard(&rates, false);
    assert_ne!(normal_plot, rates_plot);
    ws.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    let equity = ws.step_tick();
    assert_ne!(equity.total_npv, first.total_npv);
    ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let credit = ws.step_tick();
    assert!(
        credit
            .credit_cs01_buckets
            .iter()
            .any(|(_, x)| x.abs() > 0.0)
    );
    ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
    let stag = ws.step_tick();
    assert!(stag.inflation_par_delta_sum.abs() > 0.0);
}

#[test]
fn dashboard_renders_all_quadrants_and_chart_modes() {
    let mut ws = DeskWorkstation::new();
    let frame = ws.step_tick();
    for mode in [
        ChartMode::YieldAndInflationCurves,
        ChartMode::RoughHestonAndFxSmiles,
        ChartMode::XvaExposureProfile,
    ] {
        ws.set_chart_mode(mode);
        let plain = ws.render_dashboard(&frame, false);
        assert!(plain.contains(mode.label()));
        assert!(plain.contains("1. BOOK SUMMARY"));
        assert!(plain.contains("2. BRAILLE CANVAS"));
        assert!(plain.contains("3. IFT BUCKETED"));
        assert!(plain.contains("4. CROSS-ASSET"));
        assert!(plain.contains("IRS 5Y PayFix"));
        assert!(plain.contains("Heston Call 1Y"));
        assert!(plain.contains("RoughHest H=.1"));
        assert!(plain.contains("Autocall Note"));
        assert!(plain.contains("CDS 5Y BuyProt"));
        assert!(plain.contains("ZCIIS 5Y CPI"));
        assert!(plain.contains("FX 25D VV Call"));
        assert!(plain.contains("LEVY-VG-COS-1Y"));
        assert!(plain.contains("CONV-TF-BOND-3Y"));
        assert!(
            plain
                .chars()
                .any(|c| ('\u{2801}'..='\u{28ff}').contains(&c))
        );
        let ansi = ws.render_dashboard(&frame, true);
        assert!(ansi.contains("\x1b[38;2;"));
    }
}

#[test]
fn suite23_tabs_and_live_telemetry_are_present() {
    assert_eq!(TabId::ALL.len(), 147);
    assert_eq!(TabId::ALL[18], TabId::BermudanVolIft);
    assert_eq!(TabId::ALL[19], TabId::SaCcrSwingQp);
    assert_eq!(TabId::ALL[22], TabId::MonotoneConvexVixParisianRobust);
    assert_eq!(TabId::ALL[24], TabId::JyInflationTbaBergomiNco);
    let mut ws = DeskWorkstation::new();
    let frame = ws.step_tick();
    assert!(frame.vix_parisian_robust_metric.is_finite());
    let dashboard = ws.render_dashboard(&frame, false);
    assert!(dashboard.contains("Bermudan HW") && dashboard.contains("SA-CCR EAD"));
    assert!(dashboard.contains("Commodity Swing") && dashboard.contains("Box Markowitz"));
    assert!(dashboard.contains("23 Monotone/VIX/Parisian/Robust"));
    assert!(dashboard.contains("25 JY-Inflation/TBA/Bergomi2F/NCO"));
    ws.set_scenario(ScenarioKind::RatesPlus50Bp);
    let stressed = ws.step_tick();
    assert_ne!(
        stressed.vix_parisian_robust_metric,
        frame.vix_parisian_robust_metric
    );
}

#[test]
fn suite29_tab_metric_and_rates_scenario_are_live() {
    assert_eq!(TabId::ALL.len(), 147);
    assert!(TabId::ALL.contains(&TabId::AswMf1fAndreasenHugeBessEp));
    let mut ws = DeskWorkstation::new();
    let frame = ws.step_tick();
    assert!(frame.asw_mf1f_ah_bess_ep_metric.is_finite());
    assert!(
        ws.render_dashboard(&frame, false)
            .contains("27 ASW/MF1F/AH-LV/BESS/Idzorek-DP")
    );
    let normal_next = ws.step_tick();
    assert_ne!(
        normal_next.asw_mf1f_ah_bess_ep_metric,
        frame.asw_mf1f_ah_bess_ep_metric
    );
    for scenario in [
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(scenario);
        let stressed = ws.step_tick();
        assert_ne!(
            stressed.asw_mf1f_ah_bess_ep_metric,
            normal_next.asw_mf1f_ah_bess_ep_metric
        );
    }
}

#[test]
fn suite30_tab28_terminal_renders_and_ticks_cleanly() {
    let mut ws = DeskWorkstation::new();
    let normal = ws.step_tick();
    assert!(
        ws.render_dashboard(&normal, false)
            .contains("BL / Risk Parity ERC")
    );
    assert!(normal.mtmxccs_colva_zabr_weather_enb_metric.is_finite());
    for scenario in [
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(scenario);
        let stressed = ws.step_tick();
        assert_ne!(
            stressed.mtmxccs_colva_zabr_weather_enb_metric,
            normal.mtmxccs_colva_zabr_weather_enb_metric
        );
    }
}

#[test]
fn suite31_tab29_terminal_renders_and_ticks_cleanly() {
    assert_eq!(TabId::ALL.len(), 147);
    assert_eq!(
        TabId::BurnoutCmcdsQuinticAfvCsSchur.label(),
        "29 Burnout-MBS / CMCDS / Quintic-OU / AFV-CB / CS-Swaption / Schur-HRP"
    );
    let mut ws = DeskWorkstation::new();
    let normal = ws.step_tick();
    assert!(normal.burnout_cmcds_quintic_afv_cs_schur_metric.is_finite());
    let dashboard = ws.render_dashboard(&normal, false);
    assert!(dashboard.contains("29 Burnout/CMCDS/Quintic/AFV/Schur"));
    assert!(dashboard.contains("BL / Risk Parity ERC"));
    let next = ws.step_tick();
    assert_ne!(
        next.burnout_cmcds_quintic_afv_cs_schur_metric,
        normal.burnout_cmcds_quintic_afv_cs_schur_metric
    );
    for scenario in [
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(scenario);
        let stressed = ws.step_tick();
        assert_ne!(
            stressed.burnout_cmcds_quintic_afv_cs_schur_metric,
            normal.burnout_cmcds_quintic_afv_cs_schur_metric
        );
    }
}

#[test]
fn suite32_tab30_terminal_renders_and_ticks_cleanly() {
    assert_eq!(TabId::ALL.len(), 147);
    assert_eq!(
        TabId::SinHouMbRBergomiChoiAfsExpectile.label(),
        "30 Sinh-OU / BK-FRN / Morini-Brigo / WWM-XVA / mrBergomi / Choi / AFS-LOB / EXVaR"
    );
    let mut ws = DeskWorkstation::new();
    let normal = ws.step_tick();
    assert!(
        ws.render_dashboard(&normal, false)
            .contains("30 SinhOU/MB/mrBergomi/Choi/EXVaR")
    );
    let next = ws.step_tick();
    assert_ne!(
        next.sinhou_mb_rbergomi_choi_afs_expectile_metric,
        normal.sinhou_mb_rbergomi_choi_afs_expectile_metric
    );
    for scenario in [
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(scenario);
        let stressed = ws.step_tick();
        assert_ne!(
            stressed.sinhou_mb_rbergomi_choi_afs_expectile_metric,
            normal.sinhou_mb_rbergomi_choi_afs_expectile_metric
        );
    }
}

#[test]
fn suite33_tab31_terminal_renders_and_ticks_cleanly() {
    assert_eq!(TabId::ALL.len(), 147);
    assert_eq!(
        TabId::MonotoneConvexClarkSaccrRvolCartea.label(),
        "31 HW-MC / Clark-FX / SA-CCR-KVA / BFG-rVol / Cartea-Alpha / Paleologo"
    );
    let mut ws = DeskWorkstation::new();
    let normal = ws.step_tick();
    assert!(
        normal
            .monotone_convex_clark_saccr_rvol_cartea_paleologo_metric
            .is_finite()
    );
    assert!(
        ws.render_dashboard(&normal, false)
            .contains("31 HW-MC/Clark/SACCR/rVol/Cartea/Paleo")
    );
    let next = ws.step_tick();
    assert_ne!(
        next.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric,
        normal.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric
    );
    for scenario in [
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(scenario);
        let stressed = ws.step_tick();
        assert!(
            stressed
                .monotone_convex_clark_saccr_rvol_cartea_paleologo_metric
                .is_finite()
        );
        assert_ne!(
            stressed.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric,
            normal.monotone_convex_clark_saccr_rvol_cartea_paleologo_metric
        );
    }
}

#[test]
fn suite34_tab32_terminal_renders_and_ticks_cleanly() {
    assert_eq!(TabId::ALL.len(), 147);
    assert_eq!(
        TabId::KrdLpiCocoBergomi2fCgmyGueantMeucci.label(),
        "32 KRD / LPI / CoCo / Bergomi / CGMY / AAD"
    );
    let mut ws = DeskWorkstation::new();
    let normal = ws.step_tick();
    assert!(
        normal
            .krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric
            .is_finite()
    );
    assert!(
        ws.render_dashboard(&normal, false)
            .contains("32 KRD/LPI/CoCo/Bergomi2F/CGMY/Guéant/Meucci")
    );
    let next = ws.step_tick();
    assert!(
        next.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric
            .is_finite()
    );
    assert_ne!(
        next.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric,
        normal.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric
    );
    for scenario in [
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(scenario);
        let stressed = ws.step_tick();
        assert_ne!(
            stressed.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric,
            normal.krd_lpi_coco_bergomi2f_cgmy_gueant_meucci_metric
        );
    }
}

#[test]
fn suite35_tab33_terminal_renders_and_reacts() {
    assert_eq!(TabId::ALL.len(), 147);
    assert!(TabId::ALL.contains(&TabId::RkhsFmmVvLsvJltCtdQrhParisianAidNco));
    assert_eq!(
        TabId::RkhsFmmVvLsvJltCtdQrhParisianAidNco.label(),
        "33 RKHS/FMM/VV/LSV/JLT/CTD/QRH/NCO/DML"
    );
    let mut ws = DeskWorkstation::new();
    let base = ws.step_tick();
    assert!(
        base.rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric
            .is_finite()
    );
    assert!(
        ws.render_dashboard(&base, false)
            .contains("33 RKHS/FMM/VV/LSV/JLT/CTD/QRH/NCO/DML")
    );
    let tick = ws.step_tick();
    assert_ne!(
        base.rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric,
        tick.rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric
    );
    for scenario in [
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(scenario);
        let stressed = ws.step_tick();
        assert!(
            stressed
                .rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric
                .is_finite()
        );
        assert_ne!(
            base.rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric,
            stressed.rkhs_fmm_vv_lsv_jlt_ctd_qrh_parisian_aid_propagator_nco_dml_metric
        );
    }
}

#[test]
fn suite36_tab34_terminal_renders_and_reacts() {
    assert_eq!(
        TabId::MbsIoPoRmvMoXvaDilutionSigGarchPot.label(),
        "34 MBS-IO-PO / RMV / MO-XVA / Dilution / Sig / GARCH / POT / RIE / PIN / GP / Brinson / IERP"
    );
    let mut ws = DeskWorkstation::new();
    let mut values = Vec::new();
    for scenario in [
        ScenarioKind::RatesParallelPlus50Bp,
        ScenarioKind::VolShockPlus5Pts,
        ScenarioKind::CreditSpreadWidening100Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(scenario);
        let f = ws.step_tick();
        values.push(f.mbs_rmv_mo_sig_garch_rie_gp_ierp_metric);
        let frame = ws.render_dashboard(&f, true);
        assert!(frame.contains("34 MBS/RMV/MO/CB/Sig/HN/POT/RIE/PIN/GP/BC/IERP"));
    }
    assert!(values.iter().all(|v| v.is_finite()));
    assert!(values.windows(2).any(|w| (w[1] - w[0]).abs() > 1e-12));
}

#[test]
fn suite37_tab35_terminal_renders_and_reacts() {
    let mut ws = DeskWorkstation::new();
    assert_eq!(TabId::ALL.len(), 147);
    assert!(TabId::KalmanRtsVecmHjSdfIfrs9CptHasbrouck.label().starts_with("35 Kalman-RTS / VECM / HJ-SDF / IFRS9 / CPT / Hasbrouck / FV / Lando / LPPL / CB-Arb / Causal / Malliavin"));
    let mut values = Vec::new();
    for scenario in [
        ScenarioKind::RatesParallelPlus50Bp,
        ScenarioKind::VolShockPlus5Pts,
        ScenarioKind::CreditSpreadWidening100Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        ws.set_scenario(scenario);
        let f = ws.step_tick();
        values
            .push(f.kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric);
        assert!(
            f.kalman_vecm_hj_ifrs9_cpt_hasbrouck_fv_lando_lppl_cbarb_causal_malliavin_metric
                .is_finite()
        );
        assert!(ws.render_dashboard(&f, false).contains("35 Kalman/VECM"));
    }
    assert!(values.windows(2).any(|w| (w[1] - w[0]).abs() > 1e-12));
}

#[test]
fn suite38_tab36_terminal_renders_and_reacts() {
    let mut ws = DeskWorkstation::new();
    let normal = ws.step_tick();
    ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
    let stress = ws.step_tick();
    assert!(
        stress
            .mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric
            .is_finite()
    );
    assert!(
        (stress.mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric
            - normal.mf_rates_wildcard_ctd_pivot_tarf_bergomi_metric)
            .abs()
            > 1e-12
    );
    assert!(ws.render_dashboard(&stress, false).contains(
        "36 MF-Rates/Wildcard/TARF/Bergomi/Schönbucher/FRTB-CVA/Lookback/VTA/FLAM/ACD/HLZ/MLMC"
    ));
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(TabId::ALL.contains(&TabId::MfRatesWildcardCtdPivotTarfBergomi));
}

#[test]
fn suite39_tab37_terminal_renders_and_reacts() {
    let mut ws = DeskWorkstation::new();
    let normal = ws.step_tick();
    ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
    let stressed = ws.step_tick();
    assert!(
        stressed
            .cochrane_ftpl_g2_twist_essvi_offshore_cb_metric
            .is_finite()
    );
    assert!(
        (stressed.cochrane_ftpl_g2_twist_essvi_offshore_cb_metric
            - normal.cochrane_ftpl_g2_twist_essvi_offshore_cb_metric)
            .abs()
            > 1e-12
    );
    assert!(
        ws.render_dashboard(&stressed, false)
            .contains("37 FTPL/G2/eSSVI/CB/CoCo/MPOR/Double-Heston/Curran/Warin/Roll/Busseti/KKT")
    );
    assert_eq!(TabId::TAB_COUNT, 147);
}

#[test]
fn suite40_tab38_terminal_renders_and_reacts() {
    let mut ws = DeskWorkstation::default();
    let fa = ws.step_tick();
    let a = ws.render_dashboard(&fa, false);
    ws.scenario = ScenarioKind::StagflationPlus150Bp;
    let fb = ws.step_tick();
    let b = ws.render_dashboard(&fb, false);
    assert_eq!(TabId::ALL.len(), 147);
    assert!(
        a.contains("38 IRRBB/RFR/XCCY/BG/CoCo/SIMM/rBergomi/Spread/BESS/Dark/Risk/Diff-PCA")
            && b.contains("38 IRRBB/RFR/XCCY/BG/CoCo/SIMM/rBergomi/Spread/BESS/Dark/Risk/Diff-PCA")
    );
    assert_ne!(a, b);
}

#[test]
fn suite41_tab39_terminal_renders_and_reacts() {
    let mut ws = DeskWorkstation::default();
    let frame = ws.step_tick();
    let dashboard = ws.render_dashboard(&frame, false);
    assert_eq!(TabId::ALL.len(), 147);
    assert!(
        dashboard
            .contains("39 Veronesi/Lando/Corridor/Russian/Bates/Koziol/MFG/BCBS/CJP/ETF/IC/IS")
    );
    assert!(
        frame
            .veronesi_conv_lando_gen_gatheral_corridor_metric
            .is_finite()
    );
    let base = ws.veronesi_conv_lando_gen_gatheral_corridor_live_metric();
    ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let credit = ws.veronesi_conv_lando_gen_gatheral_corridor_live_metric();
    assert!((credit - base).abs() > 1e-12);
    ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
    let stag = ws.veronesi_conv_lando_gen_gatheral_corridor_live_metric();
    assert!((stag - base).abs() > 1e-12);
}

#[test]
fn suite42_tab40_terminal_renders_and_reacts() {
    let mut ws = DeskWorkstation::new();
    ws.set_scenario(ScenarioKind::Normal);
    let normal = ws.step_tick();
    ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let stressed = ws.step_tick();
    assert_eq!(TabId::TAB_COUNT, 147);
    assert_eq!(TabId::ALL.len(), 147);
    assert!(
        TabId::RomerTaylorDamodaranCrpChristoffersenVar
            .label()
            .starts_with("40 Taylor-Curve / Damodaran-CRP / Cumulant-VaR / LOB-LVaR / Prospect-CGO / Regret-Match / Beneish-HKAS32 / Campisi-FI / Heckman-GMM / Elastic-Net / Reset-CB / FSB-BailIn")
    );
    assert_ne!(
        normal.romer_taylor_damodaran_crp_christoffersen_var_metric,
        stressed.romer_taylor_damodaran_crp_christoffersen_var_metric
    );
    ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
    let stag = ws.step_tick();
    assert!(
        (stag.romer_taylor_damodaran_crp_christoffersen_var_metric
            - normal.romer_taylor_damodaran_crp_christoffersen_var_metric)
            .abs()
            > 1e-12
    );
    assert!(ws.render_dashboard(&stressed, false).contains(
        "40 Taylor/Damodaran/VaR/LVaR/CGO/Regret/Beneish/Campisi/Heckman/Elastic/ResetCB/FSB"
    ));
}

#[test]
fn suite43_tab41_terminal_renders_and_reacts() {
    let mut ws = DeskWorkstation::new();
    let normal = ws.step_tick();
    ws.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let stressed = ws.step_tick();
    assert_eq!(TabId::TAB_COUNT, 147);
    assert_eq!(TabId::ALL.len(), 147);
    assert!(TabId::ALL.contains(&TabId::FabozziKrdCmoPacAsquithCbAsc470Colva));
    assert!(
        TabId::FabozziKrdCmoPacAsquithCbAsc470Colva
            .label()
            .starts_with("41 KRD-LSC / CMO-PAC / Asquith-CB / ASU2024-CPDI / ASC470-Mod / ColVA-CTD / Hill-EVT / Bouchaud-TLF / Karnosky-FX / DGTW-Timing / Brock-Hommes / Penman-ReOI")
    );
    assert!(
        normal
            .fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric
            .is_finite()
    );
    assert!(
        (normal.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric
            - stressed.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric)
            .abs()
            > 1e-12
    );
    ws.set_scenario(ScenarioKind::StagflationPlus150Bp);
    let stag = ws.step_tick();
    assert!(
        (stag.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric
            - normal.fabozzi_krd_cmo_pac_asquith_cb_asc470_colva_metric)
            .abs()
            > 1e-12
    );
    assert!(
        ws.render_dashboard(&stressed, false)
            .contains("41 KRD-LSC/CMO-PAC/Asquith-CB/ASU2024/ASC470/ColVA/Hill/Bouchaud/Karnosky/DGTW/Brock/Penman")
    );
}

#[test]
fn suite44_tab42_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert_eq!(TabId::ALL.len(), 147);
    assert!(
        TabId::CheyetteCapletAdbNdirsZabrQrhCmcdsAdi
            .label()
            .starts_with("42 Cheyette-LV / ADB-NDIRS / Andreasen-ZABR / QRH-Zumbach / CMCDS-Morini / Turlakov-WWR / HHW-ADI / CappedCall-MW / Ahmadi-EVaR / Schur-HRP / BEKK-GARCH / Schilit-Sloan")
    );
    let mut desk = DeskWorkstation::default();
    let base = desk.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let credit = desk.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let stag = desk.cheyette_caplet_adb_ndirs_zabr_qrh_cmcds_adi_live_metric();
    assert_ne!(base, credit);
    assert_ne!(base, stag);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("42 Cheyette/NDIRS/ZABR/QRH/CMCDS/WWR/HHW/CB/EVaR/Schur/BEKK/Quality")
    );
}

#[test]
fn suite45_tab43_terminal_renders_and_reacts() {
    assert_eq!(ql_terminal::TabId::TAB_COUNT, 147);
    assert_eq!(ql_terminal::TabId::ALL.len(), 147);
    assert!(
        ql_terminal::TabId::RebonatoCmsLelandToftAscotPoolRollRie
            .label()
            .starts_with("43 Rebonato-CMS / Leland-Toft / Calamos-Ascot / SpecPool-Roll / Glosten-Milgrom / Potters-RIE / EGARCH-Hamilton / Wooldridge-2SLS / McNeil-Euler / Bacon-Omega / Damodaran-RD / Arrow-Debreu")
    );
    let mut ws = ql_terminal::DeskWorkstation::new();
    let n = ws.rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric();
    let _ = ws.step_tick();
    ws.set_scenario(ql_terminal::ScenarioKind::CreditWideningPlus100Bp);
    let c = ws.rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric();
    ws.set_scenario(ql_terminal::ScenarioKind::StagflationPlus150Bp);
    let st = ws.rebonato_cms_leland_toft_ascot_pool_roll_rie_live_metric();
    assert!(n.is_finite() && (n - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
    let frame = ws.step_tick();
    assert!(
        ws.render_dashboard(&frame, false)
            .contains("43 Rebonato-CMS/Leland-Toft/Calamos/RIE/Arrow-Debreu")
    );
}

#[test]
fn suite46_tab44_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::TuckmanRepoBkFvaDecsIoPoKylePinGjrLppl
            .label()
            .starts_with("44 Tuckman-Repo")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.tuckman_repo_bk_fva_decs_io_po_kyle_pin_gjr_lppl_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("44 Tuckman-Repo")
    );
}

#[test]
fn suite47_tab45_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::HaganWestCtdSwitchAfvCbKthDefaultSaCva
            .label()
            .starts_with("45 Hagan-West-MC")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.hagan_west_ctd_switch_afv_cb_kth_default_sa_cva_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("45 Hagan-West-MC")
    );
}

#[test]
fn suite48_tab46_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::BrigoCsaCtdCallableOasJltCorridorLsm
            .label()
            .starts_with("46 Multi-CSA-CTD")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.brigo_csa_ctd_callable_oas_jlt_corridor_lsm_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("46 Multi-CSA-CTD")
    );
}

#[test]
fn suite49_tab47_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::BrigoNssKrdTipsFloorRmvTriangleStickyLv
            .label()
            .starts_with("47 NSS-KRD")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.brigo_nss_krd_tips_floor_rmv_triangle_sticky_lv_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(desk.render_dashboard(&frame, false).contains("47 NSS-KRD"));
}

#[test]
fn suite50_tab48_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::HaganWestTensionPacCmoFamaMacBethAsviBgk
            .label()
            .starts_with("48 Tension-Curve")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.hagan_west_tension_pac_cmo_fama_mac_beth_asvi_bgk_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("48 Tension-Curve")
    );
}

#[test]
fn suite51_tab49_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::BrigoXccyMtmSpecPoolMarshallOlkinVixVvix
            .label()
            .starts_with("49 XCCY-MtM")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.brigo_xccy_mtm_spec_pool_marshall_olkin_vix_vvix_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(desk.render_dashboard(&frame, false).contains("49 XCCY-MtM"));
}

#[test]
fn suite52_tab50_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::BrigoOisFallbackCollaredFrnCdsFepSparkPrdc
            .label()
            .starts_with("50 OIS-Fallback")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.brigo_ois_fallback_collared_frn_cds_fep_spark_prdc_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("50 OIS-Fallback")
    );
}

#[test]
fn suite53_tab51_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::AndersenCmsSpecialRepoCdsUpfrontSsrKvaCrack
            .label()
            .starts_with("51 CMS-Replication")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.andersen_cms_special_repo_cds_upfront_ssr_kva_crack_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(desk.render_dashboard(&frame, false).contains("51 CMS-Rep"));
}

#[test]
fn suite54_tab52_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::DarbyshireStepOisCbSoftCallCdxSkewMalzFly
            .label()
            .starts_with("52 Step-OIS-Turn")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.darbyshire_step_ois_cb_soft_call_cdx_skew_malz_fly_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("52 Step-OIS-Turn")
    );
}

#[test]
fn suite55_tab53_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::HenrardTenorBasisMsrRecaptureCdoBaseCorrKiko
            .label()
            .starts_with("53 Tenor-Basis-Mult")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.henrard_tenor_basis_msr_recapture_cdo_base_corr_kiko_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("53 Tenor-Basis/MSR-Recap")
    );
}

#[test]
fn suite56_tab54_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::BrigoDiffSwapCallableMuniBkmSkewBreakCva
            .label()
            .starts_with("54 Diff-Swap-Quanto")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.brigo_diff_swap_callable_muni_bkm_skew_break_cva_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("54 Diff-Swap/Muni-YTW")
    );
}

#[test]
fn suite57_tab55_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::AndersenSofrFutHayreMbsPedersenCdxDupireLv
            .label()
            .starts_with("55 SOFR-Fut-FRA")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.andersen_sofr_fut_hayre_mbs_pedersen_cdx_dupire_lv_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("55 SOFR-Fut/Hayre-MBS")
    );
}

#[test]
fn suite58_tab56_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::LittermanScheinkmanPcaFlyTfSplitCbDoubleTCdoLeeWings
            .label()
            .starts_with("56 PCA-Fly-Carry")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.litterman_scheinkman_pca_fly_tf_split_cb_double_t_cdo_lee_wings_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("56 PCA-Fly/TF-CB")
    );
}

#[test]
fn suite59_tab57_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::PiterbargCollateralOptTuckmanRolldownMertonKmvBartlettSabr
            .label()
            .starts_with("57 Piterbarg-Coll-Opt")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.piterbarg_collateral_opt_tuckman_rolldown_merton_kmv_bartlett_sabr_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("57 Piterbarg-Opt/Tuckman-Roll")
    );
}

#[test]
fn suite60_tab58_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::GswSvenssonCurveFabozziMbsEsfVasicekGordyIrbCarrWuVol
            .label()
            .starts_with("58 GSW-Svensson-Curve")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.gsw_svensson_curve_fabozzi_mbs_esf_vasicek_gordy_irb_carr_wu_vol_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("58 GSW-Svensson/MBS-ESF")
    );
}

#[test]
fn suite61_tab59_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::KimWrightShadowBrennanSchwartzCbDuffieSingletonRmvFukasawaGamma
            .label()
            .starts_with("59 Kim-Wright-Shadow")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk
        .kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk
        .kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk
        .kim_wright_shadow_brennan_schwartz_cb_duffie_singleton_rmv_fukasawa_gamma_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("59 Kim-Wright-Shadow/Brennan-Schwartz-CB")
    );
}

#[test]
fn suite62_tab60_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::JpsUnspannedMacroKalotayRefundingHullWhiteNtdDermanSticky
            .label()
            .starts_with("60 JPS-Unspanned-Macro")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.jps_unspanned_macro_kalotay_refunding_hull_white_ntd_derman_sticky_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("60 JPS-Unspanned-Macro/Kalotay-Refunding")
    );
}

#[test]
fn suite63_tab61_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::LyashenkoFmmCapletTuckmanCpiSeasonalityBrigoAlfonsiCirFouqueSv
            .label()
            .starts_with("61 Lyashenko-FMM-Caplet")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n =
        desk.lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c =
        desk.lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s =
        desk.lyashenko_fmm_caplet_tuckman_cpi_seasonality_brigo_alfonsi_cir_fouque_sv_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("61 Lyashenko-FMM-Caplet/Tuckman-CPI-Seasonality")
    );
}

#[test]
fn suite64_tab62_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::JszCanonicalGdtsmTsiveriotisFernandesCbLaurentGregoryCdoBroadieJainVarswap
            .label()
            .starts_with("62 JSZ-Canonical-GDTSM")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.jsz_canonical_gdtsm_tsiveriotis_fernandes_cb_laurent_gregory_cdo_broadie_jain_varswap_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("62 JSZ-Canonical-GDTSM/Tsiveriotis-Fernandes-CB")
    );
}

#[test]
fn suite65_tab63_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::BianchettiTwoCurveQuantoBdtCallableBondSchonbucherCdsSwaptionBatesSvj
            .label()
            .starts_with("63 Bianchetti-Two-Curve-Quanto")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.bianchetti_two_curve_quanto_bdt_callable_bond_schonbucher_cds_swaption_bates_svj_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("63 Bianchetti-Two-Curve-Quanto/BDT-Callable")
    );
}

#[test]
fn suite66_tab64_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::AndersenPiterbargCmsSpreadFabozziZBondCmoDuffieGarleanuAffineCdoCarrLee
            .label()
            .starts_with("64 Andersen-Piterbarg-CMS-Spread")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.andersen_piterbarg_cms_spread_fabozzi_z_bond_cmo_duffie_garleanu_affine_cdo_carr_lee_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("64 Andersen-Piterbarg-CMS-Spread/Fabozzi-Z-Bond")
    );
}

#[test]
fn suite67_tab65_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::PiterbargCtdCollateralTuckmanMakeWholeBondBrigoMoriniCmcdsHaganShiftedSabr
            .label()
            .starts_with("65 Piterbarg-CTD-Collateral")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.piterbarg_ctd_collateral_tuckman_make_whole_bond_brigo_morini_cmcds_hagan_shifted_sabr_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("65 Piterbarg-CTD-Collateral/Tuckman-Make-Whole")
    );
}

#[test]
fn suite68_tab66_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::MercurioFvaMultiCurveSwapIngersollContingentCallCbHullWhiteImpliedCopulaCdoGatheralJacquierSviJw
            .label()
            .starts_with("66 Mercurio-FVA-Swap")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.mercurio_fva_multi_curve_swap_ingersoll_contingent_call_cb_hull_white_implied_copula_cdo_gatheral_jacquier_svi_jw_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("66 Mercurio-FVA-Swap/Ingersoll-CB")
    );
}

#[test]
fn suite69_tab67_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::AmetranoBianchettiTenorBasisFabozziHayreIoPoStripHullBrigoWwrCdsBossensVannaVolgaBarrier
            .label()
            .starts_with("67 Ametrano-Bianchetti-Tenor-Basis")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.ametrano_bianchetti_tenor_basis_fabozzi_hayre_io_po_strip_hull_brigo_wwr_cds_bossens_vanna_volga_barrier_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("67 Ametrano-Bianchetti-Tenor-Basis/Fabozzi-Hayre-IO-PO")
    );
}

#[test]
fn suite70_tab68_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::SmithWilsonUfrKalotayWilliamsFabozziCallableSchonbucherClaytonCdoBuehlerVarianceCurve
            .label()
            .starts_with("68 Smith-Wilson-UFR")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.smith_wilson_ufr_kalotay_williams_fabozzi_callable_schonbucher_clayton_cdo_buehler_variance_curve_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("68 Smith-Wilson-UFR/Kalotay-Williams-Fabozzi")
    );
}

#[test]
fn suite71_tab69_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::McCullochTaxCurveAndersenBuffumCbOkaneRecoveryLockCdsDermanKaniImpliedTree
            .label()
            .starts_with("69 McCulloch-Tax-Curve")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.mcculloch_tax_curve_andersen_buffum_cb_okane_recovery_lock_cds_derman_kani_implied_tree_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("69 McCulloch-Tax-Curve/Andersen-Buffum-CB")
    );
}

#[test]
fn suite72_tab70_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::HaganWestMonotoneConvexFabozziEffectiveDurationOasFryeAltmanDownturnLgdGatheralJacquierSviArbitrage
            .label()
            .starts_with("70 Hagan-West-Monotone-Convex")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.hagan_west_monotone_convex_fabozzi_effective_duration_oas_frye_altman_downturn_lgd_gatheral_jacquier_svi_arbitrage_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("70 Hagan-West-Monotone-Convex/Fabozzi-Effective-Duration-OAS")
    );
}

#[test]
fn suite73_tab71_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::MercurioRussoIborOisBasisJarrowYildirimYoyInflationDuffieLandoHybridCdsBayerFrizGatheralRoughSkew
            .label()
            .starts_with("71 Mercurio-Russo-IBOR-OIS-Basis")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.mercurio_russo_ibor_ois_basis_jarrow_yildirim_yoy_inflation_duffie_lando_hybrid_cds_bayer_friz_gatheral_rough_skew_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("71 Mercurio-Russo-IBOR-OIS-Basis/Jarrow-Yildirim-YoY-Inflation")
    );
}

#[test]
fn suite74_tab72_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::FilipovicLarssonTrolleLinearRationalDuffieKrishnamurthySpecialRepoDuffieSaitaWangStochasticDefaultCarrMadanNeubergerLogContract
            .label()
            .starts_with("72 Filipovic-Larsson-Trolle-LRTSM")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.filipovic_larsson_trolle_linear_rational_duffie_krishnamurthy_special_repo_duffie_saita_wang_stochastic_default_carr_madan_neuberger_log_contract_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("72 Filipovic-Larsson-Trolle-LRTSM/Duffie-Krishnamurthy-Repo")
    );
}

#[test]
fn suite75_tab73_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::LyashenkoMercurioRfrInArrearsPennacchiSundaresanCocoAt1PedersenBrigoCdsIndexFepBroadieJainSeppSvjVolswap
            .label()
            .starts_with("73 Lyashenko-Mercurio-RFR")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.lyashenko_mercurio_rfr_in_arrears_pennacchi_sundaresan_coco_at1_pedersen_brigo_cds_index_fep_broadie_jain_sepp_svj_volswap_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("73 Lyashenko-Mercurio-RFR/Pennacchi-Sundaresan-CoCo")
    );
}

#[test]
fn suite76_tab74_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::CieslakPovalaTrendInflationCycleGabaixKrishnamurthyVigneronMbsOasErraisGieseckeGoldbergHawkesCreditMartinBondarenkoSvixLowerBound
            .label()
            .starts_with("74 Cieslak-Povala-Cycle")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.cieslak_povala_trend_inflation_cycle_gabaix_krishnamurthy_vigneron_mbs_oas_errais_giesecke_goldberg_hawkes_credit_martin_bondarenko_svix_lower_bound_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("74 Cieslak-Povala-Cycle/Gabaix-Krishnamurthy-Vigneron-MBS")
    );
}

#[test]
fn suite77_tab75_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::BianchettiMercurioMultiCurveFraQuantoAcharyaAmihudBharathLiquidityStressBrigoAlfonsiCorrelatedCirCdsFukasawaAsymptoticSkewVarswap
            .label()
            .starts_with("75 Bianchetti-Mercurio-FRA-Quanto")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.bianchetti_mercurio_multi_curve_fra_quanto_acharya_amihud_bharath_liquidity_stress_brigo_alfonsi_correlated_cir_cds_fukasawa_asymptotic_skew_varswap_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("75 Bianchetti-Mercurio-FRA-Quanto/Acharya-Amihud-Bharath-Liq")
    );
}

#[test]
fn suite78_tab76_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::HansonSteinGreenwoodVayanosDurationSupplyFleckensteinLongstaffLustigTipsPuzzleCollinDufresneGoldsteinYangSuperSeniorCdoTodorovOptionSpotVolatility
            .label()
            .starts_with("76 Hanson-Stein-Duration")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.hanson_stein_greenwood_vayanos_duration_supply_fleckenstein_longstaff_lustig_tips_puzzle_collin_dufresne_goldstein_yang_super_senior_cdo_todorov_option_spot_volatility_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("76 Hanson-Stein-Duration/Fleckenstein-Longstaff-Lustig-TIPS")
    );
}

#[test]
fn suite79_tab77_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::KlinglerSyrstadSofrRepoSpikeLongstaffMithalNeisCdsBondBasisPanSingletonSovereignCdsMedvedevScailletShortMaturitySmile
            .label()
            .starts_with("77 Klingler-Syrstad-SOFR-Spike")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.klingler_syrstad_sofr_repo_spike_longstaff_mithal_neis_cds_bond_basis_pan_singleton_sovereign_cds_medvedev_scaillet_short_maturity_smile_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("77 Klingler-Syrstad-SOFR-Spike/Longstaff-Mithal-Neis-CDS-Bond")
    );
}

#[test]
fn suite80_tab78_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(TabId::BauerRudebuschQeSignalingBoyarchenkoFusterLuccaMbsOasAzizpourGieseckeSchwenklerDefaultClusteringBollerslevTodorovJumpFear.label().starts_with("78 Bauer-Rudebusch-QE"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let st = desk.bauer_rudebusch_qe_signaling_boyarchenko_fuster_lucca_mbs_oas_azizpour_giesecke_schwenkler_default_clustering_bollerslev_todorov_jump_fear_live_metric();
    assert!(n.is_finite() && (n - c).abs() > 1e-12 && (c - st).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("78 Bauer-Rudebusch-QE/Boyarchenko-Fuster-Lucca-MBS-OAS")
    );
}

#[test]
fn suite81_tab79_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::GurkaynakSackSwansonFomcPathBaoPanWangBondIlliquidityCollinDufresneGoldsteinMartinCreditDeterminantsAndersenFusariTodorovLeftTail
            .label()
            .starts_with("79 Gurkaynak-Sack-Swanson-FOMC")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.gurkaynak_sack_swanson_fomc_path_bao_pan_wang_bond_illiquidity_collin_dufresne_goldstein_martin_credit_determinants_andersen_fusari_todorov_left_tail_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("79 Gurkaynak-Sack-Swanson-FOMC/Bao-Pan-Wang-Bond-Illiquidity")
    );
}

#[test]
fn suite82_tab80_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::NakamuraSteinssonFomcInfoDickNielsenFeldhutterLandoIlliquidityBerndtDuffieCreditPremiaChristoffersenHestonJacobsVarianceKernel
            .label()
            .starts_with("80 Nakamura-Steinsson-FOMC-Info")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.nakamura_steinsson_fomc_info_dick_nielsen_feldhutter_lando_illiquidity_berndt_duffie_credit_premia_christoffersen_heston_jacobs_variance_kernel_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("80 Nakamura-Steinsson-FOMC-Info/Dick-Nielsen-Feldhutter-Lando-Illiquidity")
    );
}

#[test]
fn suite83_tab81_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::WrightInflationUncertaintyDamicoFanKitsulTipsLiquidityCulpNozawaVeronesiPseudoFirmBollerslevTodorovXuTailPredictability
            .label()
            .starts_with("81 Wright-Inflation-Uncertainty")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.wright_inflation_uncertainty_damico_fan_kitsul_tips_liquidity_culp_nozawa_veronesi_pseudo_firm_bollerslev_todorov_xu_tail_predictability_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("81 Wright-Inflation-Uncertainty/DAmico-Fan-Kitsul-TIPS-Liquidity")
    );
}

#[test]
fn suite84_tab82_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::DuffieSingletonSwapSpreadChenLesmondWeiLotIlliquidityGieseckeLongstaffSchaeferStrebulaevDefaultRegimeDrechslerYaronUncertaintyJumpVrp
            .label()
            .starts_with("82 Duffie-Singleton-Swap-Spread")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.duffie_singleton_swap_spread_chen_lesmond_wei_lot_illiquidity_giesecke_longstaff_schaefer_strebulaev_default_regime_drechsler_yaron_uncertainty_jump_vrp_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("82 Duffie-Singleton-Swap-Spread/Chen-Lesmond-Wei-LOT-Illiquidity")
    );
}

#[test]
fn suite85_tab83_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::BikbovChernovMacroYieldKrishnamurthyVissingJorgensenTreasuryConvenienceBhamraKuehnStrebulaevCreditEquityPanImplicitJumpFearVrp
            .label()
            .starts_with("83 Bikbov-Chernov-Macro-Yield")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.bikbov_chernov_macro_yield_krishnamurthy_vissing_jorgensen_treasury_convenience_bhamra_kuehn_strebulaev_credit_equity_pan_implicit_jump_fear_vrp_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("83 Bikbov-Chernov-Macro-Yield/KVJ-Treasury-Convenience")
    );
}

#[test]
fn suite86_tab84_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::AngPiazzesiMacroVarHeKellyManelaIntermediaryBondHackbarthMiaoMorellecRegimeCreditBatesTwoFactorCrashSkew
            .label()
            .starts_with("84 Ang-Piazzesi-Macro-VAR")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.ang_piazzesi_macro_var_he_kelly_manela_intermediary_bond_hackbarth_miao_morellec_regime_credit_bates_two_factor_crash_skew_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("84 Ang-Piazzesi-Macro-VAR/He-Kelly-Manela-Intermediary-Bond")
    );
}

#[test]
fn suite87_tab85_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    assert!(
        TabId::LudvigsonNgMacroPcaBondGurkaynakSackWrightTipsBreakevenEomHelwegeHuangStructuralSpreadBakshiCaoChenSvjRateSmile
            .label()
            .starts_with("85 Ludvigson-Ng-Macro-PCA-Bond")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric();
    desk.scenario = ScenarioKind::StagflationPlus150Bp;
    let s = desk.ludvigson_ng_macro_pca_bond_gurkaynak_sack_wright_tips_breakeven_eom_helwege_huang_structural_spread_bakshi_cao_chen_svj_rate_smile_live_metric();
    assert!((n - c).abs() > 1e-12 && (c - s).abs() > 1e-12);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("85 Ludvigson-Ng-Macro-PCA-Bond/GSW-TIPS-Breakeven")
    );
}

#[test]
fn suite88_tab86_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::DaiSingletonYangRegimeTermStructureBongaertsDeJongDriessenBondLiquidityChenCollinDufresneGoldsteinHabitCreditNeubergerRealizedSkewnessSwap;
    assert_eq!(TabId::ALL[85], tab);
    assert!(
        tab.label()
            .starts_with("86 Dai-Singleton-Yang-Regime-Yield")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.dai_singleton_yang_regime_term_structure_bongaerts_de_jong_driessen_bond_liquidity_chen_collin_dufresne_goldstein_habit_credit_neuberger_realized_skewness_swap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("86 Dai-Singleton-Yang-Regime-Yield")
    );
}

#[test]
fn suite89_tab87_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::FrootSurveyExpectationsHypothesisDengQuigleyVanOrderMbsHazardEricssonJacobsOviedoCdsDeterminantsBondarenkoPriceWeightedVariance;
    assert_eq!(TabId::ALL[86], tab);
    assert!(tab.label().starts_with("87 Froot-Survey-EH-Slope"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.froot_survey_expectations_hypothesis_deng_quigley_van_order_mbs_hazard_ericsson_jacobs_oviedo_cds_determinants_bondarenko_price_weighted_variance_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("87 Froot-Survey-EH-Slope")
    );
}

#[test]
fn suite90_tab88_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BalduzziDasForesiSundaramCentralTendencyCampbellCoccoMortgageChoiceCremersDriessenMaenhoutOptionCreditAitSahaliaKaramanManciniVarswapTerm;
    assert_eq!(TabId::ALL[87], tab);
    assert!(tab.label().starts_with("88 BDFS-Central-Tendency-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.balduzzi_das_foresi_sundaram_central_tendency_campbell_cocco_mortgage_choice_cremers_driessen_maenhout_option_credit_ait_sahalia_karaman_mancini_varswap_term_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("88 BDFS-Central-Tendency-Yield")
    );
}

#[test]
fn suite91_tab89_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BekaertChoMorenoNewKeynesianYieldStantonHeterogeneousMbsBurnoutFriewaldJankowitschSubrahmanyamBondIlliquiditySantaClaraYanJumpIntensityRp;
    assert_eq!(TabId::ALL[88], tab);
    assert!(tab.label().starts_with("89 BCM-New-Keynesian-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bekaert_cho_moreno_new_keynesian_yield_stanton_heterogeneous_mbs_burnout_friewald_jankowitsch_subrahmanyam_bond_illiquidity_santa_clara_yan_jump_intensity_rp_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("89 BCM-New-Keynesian-Yield")
    );
}

#[test]
fn suite92_tab90_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::DuffeeHiddenFactorTermPremiumLongstaffCallableTreasuryPuzzleCovalJurekStaffordCatastropheTrancheDewBeckerGiglioForwardVarianceClaim;
    assert_eq!(TabId::ALL[89], tab);
    assert!(tab.label().starts_with("90 Duffee-Hidden-Factor-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.duffee_hidden_factor_term_premium_longstaff_callable_treasury_puzzle_coval_jurek_stafford_catastrophe_tranche_dew_becker_giglio_forward_variance_claim_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("90 Duffee-Hidden-Factor-Yield")
    );
}

#[test]
fn suite93_tab91_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::AhnDittmarGallantQuadraticTermStructureDunnMcconnellGnmaMbsPrepaymentFeldhutterSchaeferCreditSpreadMythCarrWuShortMaturitySmileTail;
    assert_eq!(TabId::ALL[90], tab);
    assert!(tab.label().starts_with("91 ADG-Quadratic-Term-Structure"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.ahn_dittmar_gallant_quadratic_term_structure_dunn_mcconnell_gnma_mbs_prepayment_feldhutter_schaefer_credit_spread_myth_carr_wu_short_maturity_smile_tail_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("91 ADG-Quadratic-Term-Structure")
    );
}

#[test]
fn suite94_tab92_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BauerHamiltonRobustBondPremiaLouYanZhangTreasuryAuctionConcessionGieseckeIncompleteInfoCdoTodorovJumpVarianceRiskPremium;
    assert_eq!(TabId::ALL[91], tab);
    assert!(
        tab.label()
            .starts_with("92 Bauer-Hamilton-Robust-Bond-Premia")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bauer_hamilton_robust_bond_premia_lou_yan_zhang_treasury_auction_concession_giesecke_incomplete_info_cdo_todorov_jump_variance_risk_premium_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("92 Bauer-Hamilton-Robust-Bond-Premia")
    );
}

#[test]
fn suite95_tab93_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::CrumpEusepiMoenchSurveyTermStructureChernovDunnLongstaffMacroPrepaymentMbsBenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsBuraschiJackwerthOptionSmileSpanning;
    assert_eq!(TabId::ALL[92], tab);
    assert!(tab.label().starts_with("93 CEM-Survey-Term-Structure"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.crump_eusepi_moench_survey_term_structure_chernov_dunn_longstaff_macro_prepayment_mbs_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_buraschi_jackwerth_option_smile_spanning_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("93 CEM-Survey-Term-Structure")
    );
}

#[test]
fn suite96_tab94_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::AbrahamsAdrianCrumpMoenchYuRealNominalYieldSteinBackdoorEquityConvertibleMortensenCorrelatedAffineCdoFeunouJahanParvarOkouDownsideVrp;
    assert_eq!(TabId::ALL[93], tab);
    assert!(tab.label().starts_with("94 AACMY-Real-Nominal-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.abrahams_adrian_crump_moench_yu_real_nominal_yield_stein_backdoor_equity_convertible_mortensen_correlated_affine_cdo_feunou_jahan_parvar_okou_downside_vrp_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("94 AACMY-Real-Nominal-Yield")
    );
}

#[test]
fn suite97_tab95_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BansalShaliastovichBondUncertaintyKangPfluegerCorporateInflationOehmkeZawadowskiCdsAnatomyGarleanuPedersenPoteshmanDemandOption;
    assert_eq!(TabId::ALL[94], tab);
    assert!(
        tab.label()
            .starts_with("95 Bansal-Shaliastovich-Bond-Uncertainty")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bansal_shaliastovich_bond_uncertainty_kang_pflueger_corporate_inflation_oehmke_zawadowski_cds_anatomy_garleanu_pedersen_poteshman_demand_option_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("95 Bansal-Shaliastovich-Bond-Uncertainty")
    );
}

#[test]
fn suite98_tab96_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BoenkostSchmidtXccyBasisAmmannKindWildeConvertibleAndersenSideniusBasuRecursiveCdoBekaertHoerovaVixVariancePremium;
    assert_eq!(TabId::ALL[95], tab);
    assert!(tab.label().starts_with("96 Boenkost-Schmidt-XCCY-Basis"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.boenkost_schmidt_xccy_basis_ammann_kind_wilde_convertible_andersen_sidenius_basu_recursive_cdo_bekaert_hoerova_vix_variance_premium_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("96 Boenkost-Schmidt-XCCY-Basis")
    );
}

#[test]
fn suite99_tab97_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::FontaineGarciaBondLiquidityKitsulWrightInflationDensityHullPredescuWhiteCdsRatingBasisContDaFonsecaImpliedSurface;
    assert_eq!(TabId::ALL[96], tab);
    assert!(tab.label().starts_with("97 Fontaine-Garcia-Bond-Liquidity"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.fontaine_garcia_bond_liquidity_kitsul_wright_inflation_density_hull_predescu_white_cds_rating_basis_cont_da_fonseca_implied_surface_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("97 Fontaine-Garcia-Bond-Liquidity")
    );
}

#[test]
fn suite100_tab98_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::HuPanWangTreasuryNoiseHeMilbradtEndogenousBondLiquidityCousinLaurentLocalIntensityCdoGatheralJaissonRosenbaumRoughVol;
    assert_eq!(TabId::ALL[97], tab);
    assert!(tab.label().starts_with("98 Hu-Pan-Wang-Treasury-Noise"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.hu_pan_wang_treasury_noise_he_milbradt_endogenous_bond_liquidity_cousin_laurent_local_intensity_cdo_gatheral_jaisson_rosenbaum_rough_vol_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("98 Hu-Pan-Wang-Treasury-Noise")
    );
}

#[test]
fn suite101_tab99_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::HordahlTristaniVestinMacroYieldSchwartzTorousProportionalHazardsMbsDuffiePedersenSingletonSovereignSpreadDumasFlemingWhaleyImpliedVolFunction;
    assert_eq!(TabId::ALL[98], tab);
    assert!(tab.label().starts_with("99 HTV-Macro-Term-Structure"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.hordahl_tristani_vestin_macro_yield_schwartz_torous_proportional_hazards_mbs_duffie_pedersen_singleton_sovereign_spread_dumas_fleming_whaley_implied_vol_function_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("99 HTV-Macro-Term-Structure")
    );
}

#[test]
fn suite102_tab100_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::FilipovicTrolleInterbankRiskKorkeamakiMooreConvertibleCallKalemanovaSchmidWernerNigCdoEgloffLeippoldWuVarswapTerm;
    assert_eq!(TabId::ALL[99], tab);
    assert!(
        tab.label()
            .starts_with("100 Filipovic-Trolle-Interbank-Risk")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.filipovic_trolle_interbank_risk_korkeamaki_moore_convertible_call_kalemanova_schmid_werner_nig_cdo_egloff_leippold_wu_varswap_term_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("100 Filipovic-Trolle-Interbank-Risk")
    );
}

#[test]
fn suite103_tab101_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::DieboldRudebuschAruobaMacroYieldKauKeenanMullerEppersonMortgageAugustinSovereignCdsSlopeForesiWuCrashophobiaSmirk;
    assert_eq!(TabId::ALL[100], tab);
    assert!(tab.label().starts_with("101 DRA-Macro-Yield-Curve"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.diebold_rudebusch_aruoba_macro_yield_kau_keenan_muller_epperson_mortgage_augustin_sovereign_cds_slope_foresi_wu_crashophobia_smirk_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("101 DRA-Macro-Yield-Curve")
    );
}

#[test]
fn suite104_tab102_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::SchrimpfSushkoRfrCreditSpreadAcharyaCarpenterHostileCallBondBurtschellGregoryLaurentRandomRecoveryCdoFilipovicGourierManciniQuadraticVarswap;
    assert_eq!(TabId::ALL[101], tab);
    assert!(tab.label().starts_with("102 Schrimpf-Sushko-RFR-Credit"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.schrimpf_sushko_rfr_credit_spread_acharya_carpenter_hostile_call_bond_burtschell_gregory_laurent_random_recovery_cdo_filipovic_gourier_mancini_quadratic_varswap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("102 Schrimpf-Sushko-RFR-Credit")
    );
}

#[test]
fn suite105_tab103_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::JoslinLeSingletonMacroCanonicalYieldDowningStantonWallaceTwoFactorMbsJungeTrolleCdsLiquidityBetaCarrWuNearTermImpliedVol;
    assert_eq!(TabId::ALL[102], tab);
    assert!(tab.label().starts_with("103 JLS-Macro-Canonical-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.joslin_le_singleton_macro_canonical_yield_downing_stanton_wallace_two_factor_mbs_junge_trolle_cds_liquidity_beta_carr_wu_near_term_implied_vol_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("103 JLS-Macro-Canonical-Yield")
    );
}

#[test]
fn suite106_tab104_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::CorradinMaddaloniSpecialRepoScarcityBrennanKrausVolatilitySignalingConvertibleCousinJeanblancLaurentMarkovianContagionCdoKallsenMuhleKarbeVossAffineVarianceOption;
    assert_eq!(TabId::ALL[103], tab);
    assert!(
        tab.label()
            .starts_with("104 Corradin-Maddaloni-Special-Repo")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.corradin_maddaloni_special_repo_scarcity_brennan_kraus_volatility_signaling_convertible_cousin_jeanblanc_laurent_markovian_contagion_cdo_kallsen_muhle_karbe_voss_affine_variance_option_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("104 Corradin-Maddaloni-Special-Repo")
    );
}

#[test]
fn suite107_tab105_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::RudebuschWuMacroTaylorYieldCurveDuarteMortgageConvexityHedgingVolBerndtDouglasDuffieFergusonCdsRiskPremiumAlosLeonVivesShortTimeMallavinSkew;
    assert_eq!(TabId::ALL[104], tab);
    assert!(
        tab.label()
            .starts_with("105 Rudebusch-Wu-Macro-Taylor-Yield")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.rudebusch_wu_macro_taylor_yield_curve_duarte_mortgage_convexity_hedging_vol_berndt_douglas_duffie_ferguson_cds_risk_premium_alos_leon_vives_short_time_mallavin_skew_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("105 Rudebusch-Wu-Macro-Taylor-Yield")
    );
}

#[test]
fn suite108_tab106_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::EisenschmidtTapkingInterbankLiquidityBasisKingMauerCallableBondRefundingEfficiencyDuffieEcknerHorelSaitaFrailtyCorrelatedDefaultContKokholmSpotVarianceLevyVarswap;
    assert_eq!(TabId::ALL[105], tab);
    assert!(
        tab.label()
            .starts_with("106 Eisenschmidt-Tapking-Interbank-Basis")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.eisenschmidt_tapking_interbank_liquidity_basis_king_mauer_callable_bond_refunding_efficiency_duffie_eckner_horel_saita_frailty_correlated_default_cont_kokholm_spot_variance_levy_varswap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("106 Eisenschmidt-Tapking-Interbank-Basis")
    );
}

#[test]
fn suite109_tab107_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::ChernovMuellerHiddenSurveyInflationYieldBoudoukhWhitelawRichardsonStantonMbsPricingBlancoBrennanMarshCdsPriceDiscoveryDeuschelFrizJacquierViolanteTailSmile;
    assert_eq!(TabId::ALL[106], tab);
    assert!(
        tab.label()
            .starts_with("107 Chernov-Mueller-Survey-Inflation")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.chernov_mueller_hidden_survey_inflation_yield_boudoukh_whitelaw_richardson_stanton_mbs_pricing_blanco_brennan_marsh_cds_price_discovery_deuschel_friz_jacquier_violante_tail_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("107 Chernov-Mueller-Survey-Inflation")
    );
}

#[test]
fn suite110_tab108_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::TaylorWilliamsBlackSwanLiborOisBasisConstantinidesWarrantConvertibleDilutionBrigoPallaviciniTorresettiGplCdoJavaheriWilmottHaugGarchVolswapConvexity;
    assert_eq!(TabId::ALL[107], tab);
    assert!(
        tab.label()
            .starts_with("108 Taylor-Williams-LIBOR-OIS-Basis")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.taylor_williams_black_swan_libor_ois_basis_constantinides_warrant_convertible_dilution_brigo_pallavicini_torresetti_gpl_cdo_javaheri_wilmott_haug_garch_volswap_convexity_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("108 Taylor-Williams-LIBOR-OIS-Basis")
    );
}

#[test]
fn suite111_tab109_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::McAndrewsSarkarWangTafInterbankBasisDunnSpattDueOnSalePrepaymentPenaltyEricssonRenebyBarrierCorporateSecurityFrizGerholdGulisashviliSturmRefinedWingSmile;
    assert_eq!(TabId::ALL[108], tab);
    assert!(tab.label().starts_with("109 MSW-TAF-Interbank-Basis"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.mcandrews_sarkar_wang_taf_interbank_basis_dunn_spatt_due_on_sale_prepayment_penalty_ericsson_reneby_barrier_corporate_security_friz_gerhold_gulisashvili_sturm_refined_wing_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("109 MSW-TAF-Interbank-Basis")
    );
}

#[test]
fn suite112_tab110_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::CampbellSunderamViceiraNominalBondHedgeLelandAgencyCostRiskManagementDebtBuhlerTrappBondCdsLiquidityBasisSeppSvjjRealizedVarianceOption;
    assert_eq!(TabId::ALL[109], tab);
    assert!(tab.label().starts_with("110 CSV-Nominal-Bond-Hedge"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.campbell_sunderam_viceira_nominal_bond_hedge_leland_agency_cost_risk_management_debt_buhler_trapp_bond_cds_liquidity_basis_sepp_svjj_realized_variance_option_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("110 CSV-Nominal-Bond-Hedge")
    );
}

#[test]
fn suite113_tab111_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::GyntelbergWooldridgeTrimmedInterbankFixingLewisConvertibleForcingCallDilutionOKaneLiveseyBaseCorrelationTrancheBenaimFrizRegularVariationSmileWing;
    assert_eq!(TabId::ALL[110], tab);
    assert!(tab.label().starts_with("111 GW-Trimmed-LIBOR-Fixing"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.gyntelberg_wooldridge_trimmed_interbank_fixing_lewis_convertible_forcing_call_dilution_okane_livesey_base_correlation_tranche_benaim_friz_regular_variation_smile_wing_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("111 GW-Trimmed-LIBOR-Fixing")
    );
}

#[test]
fn suite114_tab112_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::KozickiTinsleyShiftingEndpointTermStructureBadoerJamesLongTermCorporateGapFillingPackerZhuCdsRestructuringClausePremiumKaeckAlexanderNonAffineVarianceSwap;
    assert_eq!(TabId::ALL[111], tab);
    assert!(tab.label().starts_with("112 KT-Shifting-Endpoint-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.kozicki_tinsley_shifting_endpoint_term_structure_badoer_james_long_term_corporate_gap_filling_packer_zhu_cds_restructuring_clause_premium_kaeck_alexander_non_affine_variance_swap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("112 KT-Shifting-Endpoint-Yield")
    );
}

#[test]
fn suite115_tab113_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::GefangKoopPotterLiborOisDecompositionFusterLoWillenIntermediaryMortgageSpreadSchonbucherSchubertCopulaIntensityJumpFordeJacquierLeeSmallTimeHestonSmile;
    assert_eq!(TabId::ALL[112], tab);
    assert!(tab.label().starts_with("113 GKP-LIBOR-OIS-Decomp"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.gefang_koop_potter_libor_ois_decomposition_fuster_lo_willen_intermediary_mortgage_spread_schonbucher_schubert_copula_intensity_jump_forde_jacquier_lee_small_time_heston_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("113 GKP-LIBOR-OIS-Decomp")
    );
}

#[test]
fn suite116_tab114_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::OrphanidesWeiEvolvingMacroTermStructureMauerLewellenTaxTimingCallableBondHilscherPolletWilsonEquityToCdsLeadLagKozhanNeubergerSchneiderSkewRiskPremium;
    assert_eq!(TabId::ALL[113], tab);
    assert!(tab.label().starts_with("114 Orphanides-Wei-Macro-Learning"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.orphanides_wei_evolving_macro_term_structure_mauer_lewellen_tax_timing_callable_bond_hilscher_pollet_wilson_equity_to_cds_lead_lag_kozhan_neuberger_schneider_skew_risk_premium_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("114 Orphanides-Wei-Macro-Learning")
    );
}

#[test]
fn suite117_tab115_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::SchwarzMindTheGapLiquidityCreditSpreadChakrabortyYilmazAdverseSelectionConvertibleFreyBackhausInteractingIntensityCdoDeMarcoHillairetJacquierAtomZeroSmile;
    assert_eq!(TabId::ALL[114], tab);
    assert!(tab.label().starts_with("115 Schwarz-Mind-The-Gap-Spread"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.schwarz_mind_the_gap_liquidity_credit_spread_chakraborty_yilmaz_adverse_selection_convertible_frey_backhaus_interacting_intensity_cdo_de_marco_hillairet_jacquier_atom_zero_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("115 Schwarz-Mind-The-Gap-Spread")
    );
}

#[test]
fn suite118_tab116_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::ChunSurveyMonetaryPolicyTermStructureSarkarCallableBondRefundingProbabilitySiriwardaneDealerCapitalCdsSpreadDemeterfiDermanKamalZouVarswapStrikeGrid;
    assert_eq!(TabId::ALL[115], tab);
    assert!(tab.label().starts_with("116 Chun-Survey-Monetary-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.chun_survey_monetary_policy_term_structure_sarkar_callable_bond_refunding_probability_siriwardane_dealer_capital_cds_spread_demeterfi_derman_kamal_zou_varswap_strike_grid_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("116 Chun-Survey-Monetary-Yield")
    );
}

#[test]
fn suite119_tab117_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::DubecqMonfortRenneRousselletQuadraticInterbankBasisMcConnellSchwartzLyonConvertibleNoteGrazianoRogersMarkovCdoTrancheFigueroaLopezOlafssonShortTimeLevySmile;
    assert_eq!(TabId::ALL[116], tab);
    assert!(
        tab.label()
            .starts_with("117 DMRR-Quadratic-Interbank-Basis")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.dubecq_monfort_renne_roussellet_quadratic_interbank_basis_mcconnell_schwartz_lyon_convertible_note_graziano_rogers_markov_cdo_tranche_figueroa_lopez_olafsson_short_time_levy_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("117 DMRR-Quadratic-Interbank-Basis")
    );
}

#[test]
fn suite120_tab118_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::SmithTaylorPolicyRuleTermStructureNarayananLimZeroCouponCallProvisionCaoYuZhongOptionImpliedCdsSpreadLittlePantDiscreteDividendVarswapPde;
    assert_eq!(TabId::ALL[117], tab);
    assert!(
        tab.label()
            .starts_with("118 Smith-Taylor-Policy-Rule-Yield")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.smith_taylor_policy_rule_term_structure_narayanan_lim_zero_coupon_call_provision_cao_yu_zhong_option_implied_cds_spread_little_pant_discrete_dividend_varswap_pde_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("118 Smith-Taylor-Policy-Rule-Yield")
    );
}

#[test]
fn suite121_tab119_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::JarrowProtterLiquiditySupplyTermStructureBoudoukhRichardsonSmithWhitelawMbsConvexityDensityGlassermanSuchintabandidCorrelationCopulaCdoTrancheGobetMiriAsymptoticTimeDependentHestonSmile;
    assert_eq!(TabId::ALL[118], tab);
    assert!(
        tab.label()
            .starts_with("119 Jarrow-Protter-Liquidity-Curve")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.jarrow_protter_liquidity_supply_term_structure_boudoukh_richardson_smith_whitelaw_mbs_convexity_density_glasserman_suchintabandid_correlation_copula_cdo_tranche_gobet_miri_asymptotic_time_dependent_heston_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("119 Jarrow-Protter-Liquidity-Curve")
    );
}

#[test]
fn suite122_tab120_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::GallmeyerHollifieldZinTaylorRuleTermStructureHoSingerSinkingFundDeliveryOptionTangYanLiquidityCharacteristicsCdsSpreadNeubergerLogContractRealizedVarianceAggregation;
    assert_eq!(TabId::ALL[119], tab);
    assert!(tab.label().starts_with("120 GHZ-Taylor-McCallum-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.gallmeyer_hollifield_zin_taylor_rule_term_structure_ho_singer_sinking_fund_delivery_option_tang_yan_liquidity_characteristics_cds_spread_neuberger_log_contract_realized_variance_aggregation_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("120 GHZ-Taylor-McCallum-Yield")
    );
}

#[test]
fn suite123_tab121_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::KijimaTanakaLinearBasisMultiCurveSwapLauKwokCreditSpreadResetConvertibleSchloeglOkaneDistributionalTrancheLossLorigPagliaraniPascucciExplicitImpliedVols;
    assert_eq!(TabId::ALL[120], tab);
    assert!(tab.label().starts_with("121 Kijima-Tanaka-Basis"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.kijima_tanaka_linear_basis_multi_curve_swap_lau_kwok_credit_spread_reset_convertible_schloegl_okane_distributional_tranche_loss_lorig_pagliarani_pascucci_explicit_implied_vols_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("121 Kijima-Tanaka-Basis")
    );
}

#[test]
fn suite124_tab122_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::IrelandMacroNoArbitrageTermStructureDunnSpattCallableRefinancingCostCapSubrahmanyamTangWangCdsInceptionCreditRiskZhuLianHestonDiscreteVarianceSwap;
    assert_eq!(TabId::ALL[121], tab);
    assert!(tab.label().starts_with("122 Ireland-Macro-Yield-Curve"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.ireland_macro_no_arbitrage_term_structure_dunn_spatt_callable_refinancing_cost_cap_subrahmanyam_tang_wang_cds_inception_credit_risk_zhu_lian_heston_discrete_variance_swap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("122 Ireland-Macro-Yield-Curve")
    );
}

#[test]
fn suite125_tab123_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::FilipovicTrolleInterbankRiskTermStructureStantonRationalPrepaymentHeterogeneousMbsSheltonSemiAnalyticCdoSaddlepointGulisashviliAsymptoticWingTailSmile;
    assert_eq!(TabId::ALL[122], tab);
    assert!(tab.label().starts_with("123 Filipovic-Trolle-Interbank"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.filipovic_trolle_interbank_risk_term_structure_stanton_rational_prepayment_heterogeneous_mbs_shelton_semi_analytic_cdo_saddlepoint_gulisashvili_asymptotic_wing_tail_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("123 Filipovic-Trolle-Interbank")
    );
}

#[test]
fn suite126_tab124_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BekaertEngstromGrenadierMoodyInvestorTermStructureJordanJorgensenKuipersCallablePuttableBondZhangZhouZhuEquityVolatilityJumpCdsSpreadZhengKwokGeneralizedCorridorVarianceSwap;
    assert_eq!(TabId::ALL[123], tab);
    assert!(tab.label().starts_with("124 BEG-Moody-Investor-Term"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bekaert_engstrom_grenadier_moody_investor_term_structure_jordan_jorgensen_kuipers_callable_puttable_bond_zhang_zhou_zhu_equity_volatility_jump_cds_spread_zheng_kwok_generalized_corridor_variance_swap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("124 BEG-Moody-Investor-Term")
    );
}

#[test]
fn suite127_tab125_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::AngeliniNobiliPicilloInterbankBorrowerLenderSpreadMayersSequentialFinancingConvertibleCallHullPredescuWhiteStructuralPassageCdoTrancheFukasawaNormalizingTransformationSmile;
    assert_eq!(TabId::ALL[124], tab);
    assert!(tab.label().starts_with("125 ANP-Interbank-Spread"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.angelini_nobili_picillo_interbank_borrower_lender_spread_mayers_sequential_financing_convertible_call_hull_predescu_white_structural_passage_cdo_tranche_fukasawa_normalizing_transformation_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("125 ANP-Interbank-Spread")
    );
}

#[test]
fn suite128_tab126_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::JardetMonfortPegoraroNearCointegratedTermStructureKingCallableCouponBondAgencyTaxValueAcharyaJohnsonInformedBankCdsLeadLagBroadieKayaExactAffineIntegratedVariance;
    assert_eq!(TabId::ALL[125], tab);
    assert!(tab.label().starts_with("126 JMP-Near-Cointegrated-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.jardet_monfort_pegoraro_near_cointegrated_term_structure_king_callable_coupon_bond_agency_tax_value_acharya_johnson_informed_bank_cds_lead_lag_broadie_kaya_exact_affine_integrated_variance_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("126 JMP-Near-Cointegrated-Yield")
    );
}

#[test]
fn suite129_tab127_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BechKleeFedFundsBargainingBasisArcherLingMcgillCollateralIncomeConstrainedMbsHerbertssonMatrixAnalyticContagionCdoTrancheTehranchiLongMaturityAsymptoticSmile;
    assert_eq!(TabId::ALL[126], tab);
    assert!(tab.label().starts_with("127 Bech-Klee-Fed-Funds"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bech_klee_fed_funds_bargaining_basis_archer_ling_mcgill_collateral_income_constrained_mbs_herbertsson_matrix_analytic_contagion_cdo_tranche_tehranchi_long_maturity_asymptotic_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("127 Bech-Klee-Fed-Funds")
    );
}

#[test]
fn suite130_tab128_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BansalZhouRegimeSwitchingTermStructureAsquithMullinsConvertibleCallCashFlowAdvantageCarrWuJointStockOptionCdsValuationCrosbyDavisRatioGeneralizedVarianceSwap;
    assert_eq!(TabId::ALL[127], tab);
    assert!(tab.label().starts_with("128 Bansal-Zhou-Regime-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bansal_zhou_regime_switching_term_structure_asquith_mullins_convertible_call_cash_flow_advantage_carr_wu_joint_stock_option_cds_valuation_crosby_davis_ratio_generalized_variance_swap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("128 Bansal-Zhou-Regime-Yield")
    );
}

#[test]
fn suite131_tab129_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::HamiltonDailyReserveMaintenanceFedFundsMatteyWallaceHousingPriceDispersionMbsBurnoutLongstaffRajanThreeFactorPortfolioCreditCdoBackusForesiWuGramCharlierYieldOptionSmile;
    assert_eq!(TabId::ALL[128], tab);
    assert!(
        tab.label()
            .starts_with("129 Hamilton-Daily-Reserve-FedFunds")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.hamilton_daily_reserve_maintenance_fed_funds_mattey_wallace_housing_price_dispersion_mbs_burnout_longstaff_rajan_three_factor_portfolio_credit_cdo_backus_foresi_wu_gram_charlier_yield_option_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("129 Hamilton-Daily-Reserve-FedFunds")
    );
}

#[test]
fn suite132_tab130_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BuraschiJiltsovMonetaryHabitInflationRiskPremiumKishLivingstonCallableDebtDeterminantsValueFortePenaStockImpliedCdsPriceDiscoveryCarrPeltsConvexityFreeImpliedVolatilitySurface;
    assert_eq!(TabId::ALL[129], tab);
    assert!(
        tab.label()
            .starts_with("130 Buraschi-Jiltsov-Monetary-Habit")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.buraschi_jiltsov_monetary_habit_inflation_risk_premium_kish_livingston_callable_debt_determinants_value_forte_pena_stock_implied_cds_price_discovery_carr_pelts_convexity_free_implied_volatility_surface_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("130 Buraschi-Jiltsov-Monetary-Habit")
    );
}

#[test]
fn suite133_tab131_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::AfonsoLagosOtcFedFundsSearchBargainingAmbroseButtimerEmbeddedMortgageDefaultPrepaymentKrekelDistressedStochasticRecoveryCdoTrancheRomanoTouziCorrelatedStochasticVolSmile;
    assert_eq!(TabId::ALL[130], tab);
    assert!(tab.label().starts_with("131 Afonso-Lagos-FedFunds-Search"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.afonso_lagos_otc_fed_funds_search_bargaining_ambrose_buttimer_embedded_mortgage_default_prepayment_krekel_distressed_stochastic_recovery_cdo_tranche_romano_touzi_correlated_stochastic_vol_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("131 Afonso-Lagos-FedFunds-Search")
    );
}

#[test]
fn suite134_tab132_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::MonfortPegoraroSwitchingVarmaTermStructureLoncarskiTerHorstVeldConvertibleArbitrageDeltaNordenWeberStockCdsBondCoMovementLeadKellerResselMuhleKarbeVarianceOptionAsymptotics;
    assert_eq!(TabId::ALL[131], tab);
    assert!(
        tab.label()
            .starts_with("132 Monfort-Pegoraro-Switching-VARMA")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.monfort_pegoraro_switching_varma_term_structure_loncarski_ter_horst_veld_convertible_arbitrage_delta_norden_weber_stock_cds_bond_co_movement_lead_keller_ressel_muhle_karbe_variance_option_asymptotics_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("132 Monfort-Pegoraro-Switching-VARMA")
    );
}

#[test]
fn suite135_tab133_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::FurfineInterbankOvernightCreditTieringLacourLittleBorrowerCreditMigrationPrepaymentTarashevZhuCorrelationMisspecificationCdoTrancheDurrlemanSpotDynamicsLocalImpliedVolSurface;
    assert_eq!(TabId::ALL[132], tab);
    assert!(tab.label().starts_with("133 Furfine-Interbank-Tiering"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.furfine_interbank_overnight_credit_tiering_lacour_little_borrower_credit_migration_prepayment_tarashev_zhu_correlation_misspecification_cdo_tranche_durrleman_spot_dynamics_local_implied_vol_surface_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("133 Furfine-Interbank-Tiering")
    );
}

#[test]
fn suite136_tab134_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::AngPiazzesiWeiYieldCurveGdpGrowthForecastSarkarHongCallableCorporateBondEffectiveDurationJorionZhangIntraIndustryCdsCreditContagionJacquierRoomeForwardStartImpliedVolAsymptotics;
    assert_eq!(TabId::ALL[133], tab);
    assert!(tab.label().starts_with("134 Ang-Piazzesi-Wei-GDP-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.ang_piazzesi_wei_yield_curve_gdp_growth_forecast_sarkar_hong_callable_corporate_bond_effective_duration_jorion_zhang_intra_industry_cds_credit_contagion_jacquier_roome_forward_start_implied_vol_asymptotics_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("134 Ang-Piazzesi-Wei-GDP-Yield")
    );
}

#[test]
fn suite137_tab135_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::PooleWhitesellCorridorReserveDemandGreenShovenInterestRateLockInMortgageDurationChapovskyRennieTavaresStochasticIntensityCdoRenMadanQianCalibratedLocalStochasticVol;
    assert_eq!(TabId::ALL[134], tab);
    assert!(
        tab.label()
            .starts_with("135 Poole-Whitesell-Corridor-Reserves")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.poole_whitesell_corridor_reserve_demand_green_shoven_interest_rate_lock_in_mortgage_duration_chapovsky_rennie_tavares_stochastic_intensity_cdo_ren_madan_qian_calibrated_local_stochastic_vol_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("135 Poole-Whitesell-Corridor-Reserves")
    );
}

#[test]
fn suite138_tab136_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BernankeReinhartSackMonetaryPolicyAlternativesYieldChoiGetmanskyTookesConvertibleArbitrageLiquidityDasHanounaSarinAccountingTransparencyCdsSpreadHowisonRafailidisRasmussenVolatilityDerivativesPde;
    assert_eq!(TabId::ALL[135], tab);
    assert!(
        tab.label()
            .starts_with("136 BRS-Unconventional-Policy-Yield")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bernanke_reinhart_sack_monetary_policy_alternatives_yield_choi_getmansky_tookes_convertible_arbitrage_liquidity_das_hanouna_sarin_accounting_transparency_cds_spread_howison_rafailidis_rasmussen_volatility_derivatives_pde_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("136 BRS-Unconventional-Policy-Yield")
    );
}

#[test]
fn suite139_tab137_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::CarpenterDemiralpLiquidityEffectReserveBalancesTitmanTorousCommercialMortgageContingentClaimsFingerOneFactorCreditmetricsCdoGranularityAntonovKonikovSpectorFreeBoundarySabrSmile;
    assert_eq!(TabId::ALL[136], tab);
    assert!(
        tab.label()
            .starts_with("137 Carpenter-Demiralp-Liquidity-Reserves")
    );
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.carpenter_demiralp_liquidity_effect_reserve_balances_titman_torous_commercial_mortgage_contingent_claims_finger_one_factor_creditmetrics_cdo_granularity_antonov_konikov_spector_free_boundary_sabr_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("137 Carpenter-Demiralp-Liquidity-Reserves")
    );
}

#[test]
fn suite140_tab138_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::KuttnerMonetaryPolicySurprisesBillBondYieldBlissRonnCallableTreasuryImpliedVolatilitySpreadNashikkarSubrahmanyamMahantiLatentLiquidityCdsBasisSwishchukMarkovModulatedStochasticVolVarianceSwap;
    assert_eq!(TabId::ALL[137], tab);
    assert!(tab.label().starts_with("138 Kuttner-FOMC-Surprise-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.kuttner_monetary_policy_surprises_bill_bond_yield_bliss_ronn_callable_treasury_implied_volatility_spread_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis_swishchuk_markov_modulated_stochastic_vol_variance_swap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("138 Kuttner-FOMC-Surprise-Yield")
    );
}

#[test]
fn suite141_tab139_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BartoliniBertolaPratiDayToDayMonetaryPolicyFedFundsCaplinFreemanTracyCollateralDamageRegionalMbsRefinancingMortensenIntensityGammaStructuralCdoTrancheCastagnaMercurioConsistentVannaVolgaFxSmile;
    assert_eq!(TabId::ALL[138], tab);
    assert!(tab.label().starts_with("139 BBP-FedFunds-Settlement-Vol"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.bartolini_bertola_prati_day_to_day_monetary_policy_fed_funds_caplin_freeman_tracy_collateral_damage_regional_mbs_refinancing_mortensen_intensity_gamma_structural_cdo_tranche_castagna_mercurio_consistent_vanna_volga_fx_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("139 BBP-FedFunds-Settlement-Vol")
    );
}

#[test]
fn suite142_tab140_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::FlemingRemolonaMacroAnnouncementYieldCurveResponseGreenRiskShiftingConvertibleWarrantDebtBaiWuFirmFundamentalsAnchoredCdsSpreadElliottSiuChanRegimeSwitchingHestonVolatilitySwap;
    assert_eq!(TabId::ALL[139], tab);
    assert!(tab.label().starts_with("140 Fleming-Remolona-Macro-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.fleming_remolona_macro_announcement_yield_curve_response_green_risk_shifting_convertible_warrant_debt_bai_wu_firm_fundamentals_anchored_cds_spread_elliott_siu_chan_regime_switching_heston_volatility_swap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("140 Fleming-Remolona-Macro-Yield")
    );
}

#[test]
fn suite143_tab141_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::AshcraftMcAndrewsSkeiePrecautionaryReservesInterbankHendershottVanOrderContingentClaimsMortgageRefinancingPykhtinMultiFactorGaussianCopulaGranularityCdoFouqueLorigSircarSecondOrderMultiscaleVolSmile;
    assert_eq!(TabId::ALL[140], tab);
    assert!(tab.label().starts_with("141 AMS-Precautionary-Reserves"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.ashcraft_mcandrews_skeie_precautionary_reserves_interbank_hendershott_van_order_contingent_claims_mortgage_refinancing_pykhtin_multi_factor_gaussian_copula_granularity_cdo_fouque_lorig_sircar_second_order_multiscale_vol_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("141 AMS-Precautionary-Reserves")
    );
}

#[test]
fn suite144_tab142_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BalduzziBertolaForesiTargetChangeTermStructureVuNonconvertibleBondCallDelayWealthTransferQiuYuEndogenousDealerDepthCdsLiquidityBernardCuiDiscreteSamplingVarianceSwapAsymptotics;
    assert_eq!(TabId::ALL[141], tab);
    assert!(tab.label().starts_with("142 BBF-Target-Change-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.balduzzi_bertola_foresi_target_change_term_structure_vu_nonconvertible_bond_call_delay_wealth_transfer_qiu_yu_endogenous_dealer_depth_cds_liquidity_bernard_cui_discrete_sampling_variance_swap_asymptotics_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("142 BBF-Target-Change-Yield")
    );
}

#[test]
fn suite145_tab143_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::DemiralpPreslopskyWhitesellFedFundsIntradayRegimeConstantinidesCompetitiveBlockWarrantConversionGordyAsymptoticSingleRiskFactorPortfolioInvariantCdoDermanKaniStochasticImpliedTreeSurfaceDrift;
    assert_eq!(TabId::ALL[142], tab);
    assert!(tab.label().starts_with("143 DPW-Intraday-FedFunds"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.demiralp_preslopsky_whitesell_fed_funds_intraday_regime_constantinides_competitive_block_warrant_conversion_gordy_asymptotic_single_risk_factor_portfolio_invariant_cdo_derman_kani_stochastic_implied_tree_surface_drift_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("143 DPW-Intraday-FedFunds")
    );
}

#[test]
fn suite146_tab144_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::PooleRascheThorntonMarketAnticipationMonetaryPolicyEderingtonStockRefundingCallOptimalDelayYieldCampbellTakslerIdiosyncraticEquityVolatilityCreditSpreadItkinCarrGeneralizedPowerLevyVarianceSwap;
    assert_eq!(TabId::ALL[143], tab);
    assert!(tab.label().starts_with("144 PRT-Policy-Anticipation"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.poole_rasche_thornton_market_anticipation_monetary_policy_ederington_stock_refunding_call_optimal_delay_yield_campbell_taksler_idiosyncratic_equity_volatility_credit_spread_itkin_carr_generalized_power_levy_variance_swap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("144 PRT-Policy-Anticipation")
    );
}

#[test]
fn suite147_tab145_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::ClouseDowDiscountWindowStigmaFixedCostFedFundsMcConnellSinghRationalPrepaymentCmoTrancheValuationGibsonSyntheticCdoTrancheCorrelationLeverageBrittenJonesNeubergerOptionImpliedStochasticVol;
    assert_eq!(TabId::ALL[144], tab);
    assert!(tab.label().starts_with("145 Clouse-Dow-Discount-Stigma"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.clouse_dow_discount_window_stigma_fixed_cost_fed_funds_mcconnell_singh_rational_prepayment_cmo_tranche_valuation_gibson_synthetic_cdo_tranche_correlation_leverage_britten_jones_neuberger_option_implied_stochastic_vol_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("145 Clouse-Dow-Discount-Stigma")
    );
}

#[test]
fn suite148_tab146_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::BackusZinReverseEngineeringArmaYieldCurveCrabbeCallableCorporateBondInterestRateUncertaintyRutkowskiArmstrongCreditDefaultSwaptionFepCuiKirkbyNguyenGeneralStochasticVolDiscreteVarswap;
    assert_eq!(TabId::ALL[145], tab);
    assert!(tab.label().starts_with("146 Backus-Zin-ARMA-Yield"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.backus_zin_reverse_engineering_arma_yield_curve_crabbe_callable_corporate_bond_interest_rate_uncertainty_rutkowski_armstrong_credit_default_swaption_fep_cui_kirkby_nguyen_general_stochastic_vol_discrete_varswap_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("146 Backus-Zin-ARMA-Yield")
    );
}

#[test]
fn suite149_tab147_terminal_renders_and_reacts() {
    use ql_terminal::{DeskWorkstation, ScenarioKind, TabId};
    assert_eq!(TabId::TAB_COUNT, 147);
    let tab = TabId::HoSaundersDealerInterestRateMarginInterbankSpreadMikkelsonConvertibleDebtForcedConversionSignalingFreyMcNeilDependentDefaultsLatentVariableCdoRubinsteinImpliedBinomialTreeEdgeworthSmile;
    assert_eq!(TabId::ALL[146], tab);
    assert!(tab.label().starts_with("147 Ho-Saunders-Dealer-Margin"));
    let mut desk = DeskWorkstation::default();
    desk.scenario = ScenarioKind::Normal;
    let n = desk.ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric();
    desk.scenario = ScenarioKind::CreditWideningPlus100Bp;
    let c = desk.ho_saunders_dealer_interest_rate_margin_interbank_spread_mikkelson_convertible_debt_forced_conversion_signaling_frey_mcneil_dependent_defaults_latent_variable_cdo_rubinstein_implied_binomial_tree_edgeworth_smile_live_metric();
    assert!(n.is_finite() && c.is_finite() && (n - c).abs() > 1e-8);
    let frame = desk.step_tick();
    assert!(
        desk.render_dashboard(&frame, false)
            .contains("147 Ho-Saunders-Dealer-Margin")
    );
}
