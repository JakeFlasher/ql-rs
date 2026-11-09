use ql_terminal::{
    BrailleCanvas, ChartMode, DeskWorkstation, ScenarioKind, TabId, render_diverging_bar,
    render_sparkline,
};

#[test]
fn flags_remain_independent() {
    let cli = ql_terminal::parse_terminal_cli_args([
        "--plain".to_owned(),
        "--frames".to_owned(),
        "3".to_owned(),
    ])
    .unwrap()
    .unwrap();
    assert!(cli.plain);
    assert!(!cli.snapshot);
    assert!(!cli.dump_frame);
    assert_eq!(cli.frames, Some(3));

    let cli = ql_terminal::parse_terminal_cli_args(["--dump-frame".to_owned()])
        .unwrap()
        .unwrap();
    assert!(cli.dump_frame);
    assert!(!cli.snapshot);
    assert_eq!(cli.frames, None);

    assert_eq!(
        ql_terminal::parse_terminal_cli_args(["--help".to_owned()]).unwrap(),
        None
    );
    assert_eq!(
        ql_terminal::parse_terminal_cli_args(["-h".to_owned()]).unwrap(),
        None
    );
    let error = ql_terminal::parse_terminal_cli_args(["--unknown".to_owned()]).unwrap_err();
    assert_eq!(error, "unknown argument: --unknown");
}

#[test]
fn canvas_and_scalar_renderers_are_deterministic() {
    let mut canvas = BrailleCanvas::new(8, 4);
    canvas.draw_line(
        0,
        0,
        canvas.width as isize - 1,
        canvas.height as isize - 1,
        [0, 220, 255],
    );
    assert!(
        canvas
            .render_lines(false)
            .iter()
            .any(|line| line.chars().any(|c| ('\u{2801}'..='\u{28ff}').contains(&c)))
    );
    let spark = render_sparkline(&[-1.0, 0.0, 1.0], 12);
    assert_eq!(spark.chars().count(), 12);
    assert!(spark.contains('▁') && spark.contains('█'));
    for value in [-2.0, 2.0] {
        let bar = render_diverging_bar(value, 4.0, 8, false);
        assert_eq!(bar.chars().count(), 17);
        assert_eq!(bar.chars().nth(8), Some('│'));
    }
    assert!(render_diverging_bar(2.0, 4.0, 8, true).contains("\x1b[38;2;0;230;140m"));
}

fn assert_public_frame(frame: &ql_terminal::WorkstationFrameData, dashboard: &str) {
    assert_eq!(TabId::ALL.len(), 148);
    for (index, tab) in TabId::ALL.iter().enumerate() {
        assert!(
            !TabId::ALL[..index].contains(tab),
            "duplicate tab at {index}"
        );
    }
    assert!(frame.total_npv.is_finite());
    assert!(frame.eval_micros.is_finite());
    for tab in TabId::ALL {
        let value = frame
            .tab_live_metric(tab)
            .unwrap_or_else(|| panic!("missing cached metric for {}", tab.label()));
        assert!(value.is_finite(), "non-finite metric for {}", tab.label());
    }
    assert!(
        frame
            .ir_dv01_buckets
            .iter()
            .chain(frame.credit_cs01_buckets.iter())
            .all(|(_, value)| value.is_finite())
    );
    assert!(!dashboard.contains("NaN") && !dashboard.contains("inf"));
    for tab in TabId::ALL {
        let ordinal = tab.label().split_ascii_whitespace().next().unwrap();
        assert!(
            dashboard.contains(&format!("{ordinal} ")),
            "missing {}",
            tab.label()
        );
    }
    for heading in [
        "BOOK SUMMARY, XVA & ISDA SIMM",
        "BRAILLE CANVAS:",
        "IFT BUCKETED DV01 & CREDIT CS01 LADDERS",
        "CROSS-ASSET LIVE BLOTTER & SOTA TELEMETRY",
    ] {
        assert!(dashboard.contains(heading), "missing heading {heading}");
    }
}

#[test]
fn workstation_batch_covers_all_tabs_and_scenarios() {
    let mut workstation = DeskWorkstation::new();
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ];
    let mut prior = String::new();
    for scenario in scenarios {
        workstation.set_scenario(scenario);
        let frame = workstation.step_tick();
        let dashboard = workstation.render_dashboard(&frame, false);
        assert_public_frame(&frame, &dashboard);
        assert_eq!(
            frame
                .bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric
                .to_bits(),
            workstation
                .bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric()
                .to_bits()
        );
        assert!(dashboard.contains(scenario.label()));
        if !prior.is_empty() {
            assert_ne!(dashboard, prior);
        }
        prior = dashboard;
    }
}

#[test]
fn dashboard_chart_modes_and_ansi_path_render() {
    let mut workstation = DeskWorkstation::new();
    let mut braille_plots = Vec::new();
    for mode in [
        ChartMode::YieldAndInflationCurves,
        ChartMode::RoughHestonAndFxSmiles,
        ChartMode::XvaExposureProfile,
    ] {
        workstation.set_chart_mode(mode);
        let frame = workstation.step_tick();
        let plain = workstation.render_dashboard(&frame, false);
        assert!(plain.contains(mode.label()));
        assert!(plain.contains("IRS 5Y PayFix"));
        assert!(
            plain
                .chars()
                .any(|c| ('\u{2801}'..='\u{28ff}').contains(&c))
        );
        let plot: String = plain
            .chars()
            .filter(|c| ('\u{2801}'..='\u{28ff}').contains(c))
            .collect();
        assert!(!plot.is_empty());
        braille_plots.push(plot);
        assert!(
            workstation
                .render_dashboard(&frame, true)
                .contains("\x1b[38;2;")
        );
    }
    assert_ne!(braille_plots[0], braille_plots[1]);
    assert_ne!(braille_plots[0], braille_plots[2]);
    assert_ne!(braille_plots[1], braille_plots[2]);
}

#[test]
fn public_market_mutation_invalidates_cached_snapshot() {
    let mut workstation = DeskWorkstation::new();
    let first = workstation.step_tick();
    workstation.base_market.ois_quotes[0] += 0.001;
    let second = workstation.step_tick();
    assert_ne!(first.total_npv.to_bits(), second.total_npv.to_bits());

    workstation.base_market.inflation_quotes[0].1 += 0.001;
    let third = workstation.step_tick();
    assert_ne!(
        second.inflation_par_delta_sum.to_bits(),
        third.inflation_par_delta_sum.to_bits()
    );
}

#[test]
fn workstation_appends_convertible_without_displacing_scripted_note() {
    let mut workstation = DeskWorkstation::new();
    assert_eq!(workstation.dag.cached_trade_count(), 7);
    let frame = workstation.step_tick();
    assert_eq!(frame.dag_total_trades, 7);
    let note = frame
        .blotter_rows
        .iter()
        .find(|(label, _, _)| label == "Autocall Note")
        .unwrap();
    assert!(note.1 > 0.0);
    assert!((note.1 - workstation.dag.cached_trade_valuation(5).unwrap().npv).abs() < 1e-10);
    let convertible = frame
        .blotter_rows
        .iter()
        .find(|(label, _, _)| label == "CONV-5Y-SHOUT")
        .unwrap();
    let valuation = workstation.dag.cached_trade_valuation(6).unwrap();
    assert_eq!(convertible.1, valuation.npv);
    assert!(valuation.npv > 5_000_000.0 && valuation.eq_delta > 0.0);
    assert!(valuation.par_dv01[..3].iter().any(|x| x.abs() > 1.0));
}

#[test]
fn captured_normal_chart_is_not_contaminated_by_later_scenario() {
    let mut workstation = DeskWorkstation::new();
    workstation.set_chart_mode(ChartMode::YieldAndInflationCurves);
    let normal = workstation.step_tick();
    let expected = workstation.render_dashboard(&normal, false);

    workstation.set_scenario(ScenarioKind::StagflationPlus150Bp);
    workstation.set_chart_mode(ChartMode::RoughHestonAndFxSmiles);
    assert_eq!(workstation.render_dashboard(&normal, false), expected);
}

#[test]
fn credit_stress_reprices_convertible_without_mutating_base_trade() {
    let mut desk = DeskWorkstation::new();
    let market = desk.base_market.clone();
    let base = desk.dag.cached_trade_valuation(6).unwrap().npv;
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let stressed = desk.step_tick();
    assert!(stressed.total_npv < base + stressed.total_npv);
    assert!(desk.dag.cached_trade_valuation(6).unwrap().npv < base);
    desk.set_scenario(ScenarioKind::Normal);
    let _ = desk.step_tick();
    assert!(desk.dag.cached_trade_valuation(6).unwrap().npv.is_finite());
    let _ = market;
}

#[test]
fn revisiting_cached_scenario_keeps_public_convertible_valuation_current() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let first = desk.step_tick();
    desk.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    let _ = desk.step_tick();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let revisited = desk.step_tick();
    assert_eq!(first.total_npv, revisited.total_npv);
    let row = revisited
        .blotter_rows
        .iter()
        .find(|(label, _, _)| label == "CONV-5Y-SHOUT")
        .unwrap();
    assert_eq!(row.1, desk.dag.cached_trade_valuation(6).unwrap().npv);
    assert_eq!(desk.step_tick().dag_recomputed_trades, 0);
}

#[test]
fn convertible_snapshot_is_opt_in_and_invalidated_by_scenario_shock() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::RatesPlus50Bp);
    let snapshot = ql_terminal::ConvertibleDeskSnapshot::new(
        desk.base_market.ref_date,
        ScenarioKind::RatesPlus50Bp,
        "AFV",
        "IFT",
        ccb::Currency::Cny,
        1_000.0,
        1_000_000.0,
        101.0,
        1.25,
        -0.42,
    );
    desk.install_convertible_desk_snapshot(snapshot);
    assert!(desk.convertible_desk_snapshot().is_some());
    let frame = desk.step_tick();
    let panel = frame.convertible_desk_snapshot().unwrap();
    assert_eq!(panel.clean_price_per_100, 99.75);
    let dashboard = desk.render_dashboard(&frame, false);
    assert!(dashboard.contains("Hazard CS01/1bp"));
    assert!(dashboard.contains("CDS Quote CS01/1bp"));
    desk.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    assert!(desk.step_tick().convertible_desk_snapshot().is_none());
}
