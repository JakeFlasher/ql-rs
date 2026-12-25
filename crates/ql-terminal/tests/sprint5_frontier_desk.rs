use ql_terminal::{
    DeskKind, DeskWorkstation, ScenarioKind, Sprint5FrontierDesk, TERMINAL_CLI_USAGE, TabId,
    parse_terminal_cli_args, render_desk_frame,
};

#[test]
fn tab_155_and_desk_cli_registration() {
    assert_eq!(TabId::TAB_COUNT, 155);
    assert_eq!(TabId::ALL.len(), 155);
    assert_eq!(TabId::ALL[154], TabId::Sprint5FrontierDesk);
    assert!(TabId::Sprint5FrontierDesk.label().starts_with("155 "));
    assert_eq!(DeskKind::ALL.len(), 10);
    assert_eq!(DeskKind::Sprint5Frontier.as_str(), "sprint5-frontier");
    assert_eq!(
        DeskKind::parse("sprint5-frontier").unwrap(),
        DeskKind::Sprint5Frontier
    );
    assert!(TERMINAL_CLI_USAGE.contains("sprint5-frontier"));
    let cli = parse_terminal_cli_args([
        "--desk".to_owned(),
        "sprint5-frontier".to_owned(),
        "--scenario".to_owned(),
        "stagflation".to_owned(),
        "--plain".to_owned(),
    ])
    .unwrap()
    .unwrap();
    assert_eq!(cli.desk, Some(DeskKind::Sprint5Frontier));
    assert_eq!(cli.scenario, Some(ScenarioKind::StagflationPlus150Bp));
    assert!(cli.plain);
}

#[test]
fn sprint5_frontier_desk_evaluates_all_six_scenarios_and_renders_plain_ascii() {
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::CurveInversion,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ];
    let mut metrics = Vec::with_capacity(scenarios.len());
    for sc in scenarios {
        let desk = Sprint5FrontierDesk::with_scenario(sc);
        let snap = desk.evaluate().expect("frontier desk evaluate");
        snap.validate().expect("frontier desk validate");
        // Deterministic repeat evaluation:
        assert_eq!(snap, desk.evaluate().unwrap());

        let frame = render_desk_frame(DeskKind::Sprint5Frontier, sc, true).unwrap();
        assert!(frame.is_ascii(), "frame must be plain ASCII for {sc:?}");
        assert!(frame.contains("FRONTIER DESK:"));
        assert!(frame.contains("TAB #155 LIVE METRIC:"));
        for line in frame.lines() {
            assert_eq!(line.len(), 96, "line width mismatch for {sc:?}: {line}");
        }
        metrics.push((sc, snap.composite_live_metric()));
    }
    for i in 0..metrics.len() {
        for j in (i + 1)..metrics.len() {
            assert!(
                (metrics[i].1 - metrics[j].1).abs() > 1e-6,
                "composite metric did not distinguish {:?} ({}) and {:?} ({})",
                metrics[i].0,
                metrics[i].1,
                metrics[j].0,
                metrics[j].1
            );
        }
    }
}

#[test]
fn workstation_tab_155_live_metric_reacts_across_scenarios() {
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::CurveInversion,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ];
    let mut ws = DeskWorkstation::new();
    let mut vals = Vec::with_capacity(scenarios.len());
    for sc in scenarios {
        ws.set_scenario(sc);
        let frame = ws.step_tick();
        let v = frame
            .tab_live_metric(TabId::Sprint5FrontierDesk)
            .expect("Tab #155 live metric present");
        assert!(
            v.is_finite() && v != 0.0,
            "Tab #155 metric invalid for {sc:?}: {v}"
        );
        vals.push((sc, v));
    }
    for i in 0..vals.len() {
        for j in (i + 1)..vals.len() {
            assert!(
                (vals[i].1 - vals[j].1).abs() > 1e-6,
                "Tab #155 did not distinguish {:?} ({}) and {:?} ({})",
                vals[i].0,
                vals[i].1,
                vals[j].0,
                vals[j].1
            );
        }
    }
}
