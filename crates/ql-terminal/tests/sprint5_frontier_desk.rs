use ql_terminal::prelude::Date;
use ql_terminal::{
    DeskKind, DeskWorkstation, ScenarioKind, Sprint5FrontierDesk, TERMINAL_CLI_USAGE, TabId,
    parse_terminal_cli_args, render_desk_frame, sprint5_frontier_desk_live_metric,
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
    let mut normal_snap = None;
    let mut normal_frame = None;
    for sc in scenarios {
        let desk = Sprint5FrontierDesk::with_scenario(sc);
        let snap = desk.evaluate().expect("frontier desk evaluate");
        snap.validate().expect("frontier desk validate");
        assert!(
            snap.credit_systemic.index_cs01 > 0.0 && snap.credit_systemic.dloss_dbuffer < 0.0,
            "unexpected Pipeline 3 AD sensitivity signs for {sc:?}: cs01={}, dloss_dbuffer={}",
            snap.credit_systemic.index_cs01,
            snap.credit_systemic.dloss_dbuffer
        );
        assert!(
            snap.lsc_fx_triangle.fx_cross_ko_pv >= 0.0
                && snap.lsc_fx_triangle.fx_cross_ko_pv
                    <= snap.lsc_fx_triangle.fx_cross_vanilla_pv + 1e-4,
            "FX KO/vanilla notional-100 ordering failed for {sc:?}: ko={}, van={}",
            snap.lsc_fx_triangle.fx_cross_ko_pv,
            snap.lsc_fx_triangle.fx_cross_vanilla_pv
        );

        let frame = snap.render_frame().expect("snapshot render_frame");
        assert!(frame.is_ascii(), "frame must be plain ASCII for {sc:?}");
        assert!(frame.contains("FRONTIER DESK:"));
        assert!(frame.contains("TAB #155 LIVE METRIC:"));
        // Verify no normal-scenario row truncates its trailing formatted metric:
        let tail_checks = [
            format!("ZciisSwp:{:>6.1}", snap.rates_inflation_sv.zciis_swpn_pv),
            format!("Err:{:>7.1e}", snap.lsc_fx_triangle.fx_cosine_law_err),
            format!("Def:{:>2.0}", snap.credit_systemic.default_count),
            format!(
                "Euler:{:>7.1e}",
                snap.dynamic_capital_kva.euler_kva_residual
            ),
            format!("Par:{:>7.1e}", snap.mlqmc_levy.cos_parity_err),
            format!(
                "Res:{:>7.1e}",
                snap.nonlinear_fbsde.max_stationarity_residual
            ),
        ];
        for needle in &tail_checks {
            assert!(
                frame.contains(needle.as_str()),
                "trailing metric `{needle}` truncated for {sc:?}:\n{frame}"
            );
        }
        for line in frame.lines() {
            assert_eq!(line.len(), 96, "line width mismatch for {sc:?}: {line}");
        }
        if sc == ScenarioKind::Normal {
            normal_snap = Some(snap.clone());
            normal_frame = Some(frame);
        }
        metrics.push((sc, snap.composite_live_metric()));
    }
    // Check deterministic repeat evaluation and CLI dispatch once:
    let normal_desk = Sprint5FrontierDesk::with_scenario(ScenarioKind::Normal);
    assert_eq!(normal_snap.unwrap(), normal_desk.evaluate().unwrap());
    assert_eq!(
        normal_frame.unwrap(),
        render_desk_frame(DeskKind::Sprint5Frontier, ScenarioKind::Normal, true).unwrap()
    );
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
fn sprint5_frontier_desk_with_ref_date_and_active_t0_dynkin_obstacle_delta() {
    let custom_date = Date::from_ymd(2027, 6, 15).expect("valid date");
    let dated = Sprint5FrontierDesk::with_scenario(ScenarioKind::Normal)
        .with_ref_date(custom_date)
        .evaluate()
        .expect("dated evaluate");
    assert_eq!(dated.ref_date, custom_date);
    assert!(dated.render_frame().unwrap().contains("2027-06-15"));

    // Deep-ITM low-vol put forces t = 0 lower obstacle lo0 = 50.0 >= continuation_y0,
    // so exact basket delta is -1.0 rather than the unconstrained continuation delta.
    let ws = DeskWorkstation::new();
    let mut mkt = ws.base_market.clone();
    mkt.eq_spot = 50.0;
    mkt.eq_vol = 0.06;
    mkt.heston_params.v0 = 0.06 * 0.06;
    mkt.ois_quotes = [0.05; 3];
    mkt.fwd_quotes = [0.052; 3];

    let desk = Sprint5FrontierDesk::new();
    let snap = desk
        .evaluate_market(&mkt, 0.0)
        .expect("deep-ITM market evaluate");
    snap.validate().expect("deep-ITM snapshot validate");
    assert!(
        (snap.nonlinear_fbsde.dynkin_y0 - 50.0).abs() < 1e-12,
        "expected active t=0 lower obstacle y0=50.0, got {}",
        snap.nonlinear_fbsde.dynkin_y0
    );
    assert!(
        (snap.nonlinear_fbsde.dynkin_basket_delta - (-1.0)).abs() < 1e-12,
        "expected active t=0 obstacle delta=-1.0, got {}",
        snap.nonlinear_fbsde.dynkin_basket_delta
    );
    let fast_metric = sprint5_frontier_desk_live_metric(&mkt, 0.0);
    assert!(
        (fast_metric - snap.composite_live_metric()).abs() < 1e-12,
        "fast_mode composite metric {fast_metric} drifted from full evaluation {}",
        snap.composite_live_metric()
    );
}

#[test]
fn sprint5_frontier_snapshot_validate_rejects_bad_bounds_and_render_handles_large_values() {
    let base = Sprint5FrontierDesk::new()
        .evaluate()
        .expect("normal evaluate");

    let mut bad_cases: Vec<(&str, _)> = vec![
        ("negative dispersion_parity_err", {
            let mut s = base.clone();
            s.lsc_fx_triangle.dispersion_parity_err = -1e-12;
            s
        }),
        ("negative fx_cosine_law_err", {
            let mut s = base.clone();
            s.lsc_fx_triangle.fx_cosine_law_err = -1e-12;
            s
        }),
        ("autocall_prob below 0", {
            let mut s = base.clone();
            s.lsc_fx_triangle.autocall_prob = -0.01;
            s
        }),
        ("autocall_prob above 1", {
            let mut s = base.clone();
            s.lsc_fx_triangle.autocall_prob = 1.01;
            s
        }),
        ("negative fx_cross_ko_pv", {
            let mut s = base.clone();
            s.lsc_fx_triangle.fx_cross_ko_pv = -0.01;
            s
        }),
        ("fx_cross_ko_pv exceeds vanilla", {
            let mut s = base.clone();
            s.lsc_fx_triangle.fx_cross_ko_pv = s.lsc_fx_triangle.fx_cross_vanilla_pv + 1.0;
            s
        }),
        ("fx_margrabe_err out of tolerance", {
            let mut s = base.clone();
            s.lsc_fx_triangle.fx_margrabe_err = 0.75;
            s
        }),
        ("negative fp_mass_error", {
            let mut s = base.clone();
            s.credit_systemic.fp_mass_error = -1e-12;
            s
        }),
        ("negative flow_residual", {
            let mut s = base.clone();
            s.credit_systemic.flow_residual = -1e-12;
            s
        }),
        ("negative default_count", {
            let mut s = base.clone();
            s.credit_systemic.default_count = -1.0;
            s
        }),
        ("negative multiplicity_gap", {
            let mut s = base.clone();
            s.credit_systemic.multiplicity_gap = -1e-6;
            s
        }),
        ("negative euler_kva_residual", {
            let mut s = base.clone();
            s.dynamic_capital_kva.euler_kva_residual = -1e-12;
            s
        }),
        ("negative mlqmc_std_err", {
            let mut s = base.clone();
            s.mlqmc_levy.mlqmc_std_err = -1e-6;
            s
        }),
        ("negative mlqmc_bs_abs_err", {
            let mut s = base.clone();
            s.mlqmc_levy.mlqmc_bs_abs_err = -1e-6;
            s
        }),
        ("negative cos_parity_err", {
            let mut s = base.clone();
            s.mlqmc_levy.cos_parity_err = -1e-12;
            s
        }),
        ("negative max_stationarity_residual", {
            let mut s = base.clone();
            s.nonlinear_fbsde.max_stationarity_residual = -1e-12;
            s
        }),
    ];
    for (label, snap) in bad_cases.drain(..) {
        assert!(
            snap.validate().is_err(),
            "validate() unexpectedly accepted {label}"
        );
    }

    // Large finite values must truncate cleanly to 96 columns without panicking in debug mode:
    let mut huge = base;
    huge.rates_inflation_sv.swpn_payer_pv = 1e30;
    huge.dynamic_capital_kva.kva = 1e30;
    huge.composite_live_metric = 1e30;
    let frame = huge
        .render_frame()
        .expect("large finite values must render without panicking");
    assert!(frame.is_ascii());
    assert!(frame.lines().all(|l| l.len() == 96));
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
    let base_full = Sprint5FrontierDesk::new()
        .evaluate_market(&ws.base_market, 0.0)
        .expect("base market full evaluate")
        .composite_live_metric();
    let base_fast = sprint5_frontier_desk_live_metric(&ws.base_market, 0.0);
    assert!(
        (base_fast - base_full).abs() < 1e-12,
        "fast_mode live metric {base_fast} != full metric {base_full}"
    );

    // Round-number eq_vol = 0.15 hits a CCP initial-margin boundary where Dual<1> flags
    // DegenerateRegimeBoundary; evaluate_market must fall back cleanly to central FD and match fast_mode.
    let mut kink_mkt = ws.base_market.clone();
    kink_mkt.eq_vol = 0.15;
    kink_mkt.heston_params.v0 = 0.0225;
    kink_mkt.eq_spot = 35.0;
    let kink_full = Sprint5FrontierDesk::new()
        .evaluate_market(&kink_mkt, 0.10)
        .expect("evaluate_market must handle CCP regime boundary via FD fallback");
    kink_full.validate().expect("kink snapshot valid");
    let kink_fast = sprint5_frontier_desk_live_metric(&kink_mkt, 0.10);
    assert!(
        (kink_fast - kink_full.composite_live_metric()).abs() < 1e-12,
        "fast_mode {kink_fast} != full {0}",
        kink_full.composite_live_metric()
    );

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
