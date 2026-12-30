mod common;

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
fn plots_preserve_the_same_geometry_across_finite_units_and_clip_extreme_lines() {
    let empty = BrailleCanvas::new(0, usize::MAX / 4);
    assert!(empty.render_lines(false).is_empty());
    let plot = |scale: f64| {
        let mut canvas = BrailleCanvas::new(4, 2);
        canvas.plot_series(
            &[-scale, 0., scale],
            &[-scale, scale, 0.],
            -scale,
            scale,
            [1, 2, 3],
        );
        canvas
    };
    assert_eq!(plot(f64::MAX), plot(1.));
    assert_eq!(plot(1e-30), plot(1.));
    let mut canvas = BrailleCanvas::new(4, 2);
    let mut expected = canvas.clone();
    for i in 0..8 {
        expected.set_pixel(i, i, [1, 2, 3]);
    }
    canvas.draw_line(isize::MIN, isize::MIN, isize::MAX, isize::MAX, [1, 2, 3]);
    assert_eq!(canvas, expected);
    canvas.clear();
    canvas.draw_line(isize::MAX, isize::MAX, isize::MIN, isize::MIN, [1, 2, 3]);
    assert_eq!(canvas, expected);
}

#[test]
fn clipped_lines_keep_the_original_start_point_for_rounding() {
    let mut canvas = BrailleCanvas::new(4, 2);
    let mut expected = canvas.clone();
    for (x, y) in [
        (0, 1),
        (1, 1),
        (2, 2),
        (3, 2),
        (4, 3),
        (5, 3),
        (6, 4),
        (7, 4),
    ] {
        expected.set_pixel(x, y, [1, 2, 3]);
    }
    canvas.draw_line(-1, 0, 9, 5, [1, 2, 3]);
    assert_eq!(canvas, expected);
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
    assert_eq!(render_sparkline(&[0.0, 0.0, 1.0], 2), "▁█");
    assert_eq!(render_sparkline(&[0.0, 1.0], 1), "█");
    assert_eq!(render_sparkline(&[-f64::MAX, 0.0, f64::MAX], 3), "▁▅█");
    assert_eq!(render_sparkline(&[0.0, 1e-30], 2), "▁█");
    for value in [-2.0, 2.0] {
        let bar = render_diverging_bar(value, 4.0, 8, false);
        assert_eq!(bar.chars().count(), 17);
        assert_eq!(bar.chars().nth(8), Some('│'));
    }
    assert!(render_diverging_bar(2.0, 4.0, 8, true).contains("\x1b[38;2;0;230;140m"));
}

fn assert_public_frame(frame: &ql_terminal::WorkstationFrameData, dashboard: &str) {
    assert_eq!(TabId::ALL.len(), 155);
    for (index, tab) in TabId::ALL.iter().enumerate() {
        assert!(
            !TabId::ALL[..index].contains(tab),
            "duplicate tab at {index}"
        );
    }
    assert!(frame.total_npv.is_finite());
    for (tab, label) in [
        (TabId::Exotics, "EXOT-BAR-DN-OUT-1Y"),
        (TabId::Commodities, "CMDTY-WTI-SS2F-1Y"),
        (TabId::Levy, "LEVY-VG-COS-1Y"),
        (TabId::FixedIncome, "CONV-TF-BOND-3Y"),
    ] {
        let mark = frame
            .blotter_rows
            .iter()
            .find(|row| row.0 == label)
            .unwrap();
        assert_eq!(frame.tab_live_metric(tab), Some(mark.1), "{label}");
    }
    // The mean of a standard normal above its 97.5th percentile.
    let tail_mean = 2.337_802_792_201_414;
    let market = frame.market();
    let std = market.eq_spot * market.eq_vol / 252_f64.sqrt();
    let expected = frame.eq_delta.abs() * std * tail_mean;
    let es = frame
        .blotter_rows
        .iter()
        .find(|row| row.0 == "Equity Δ ES 97.5% 1d")
        .unwrap();
    assert!((es.1 - expected).abs() <= 1e-12 * expected);
    assert_eq!(frame.tab_live_metric(TabId::Analytics), Some(es.1));
    assert!(dashboard.contains("Equity Δ ES 97.5% 1d"));
    assert!(dashboard.contains("ISDA SIMM IM proxy"));
    assert!(dashboard.contains("mixed units"));
    for (name, method) in [
        ("Autocall Note", "Dual<1>"),
        ("FX 25D VV Call", "Vanna Volga"),
        ("Bermudan HW 3Y", "HW tree"),
        ("CONV-5Y-SHOUT", "Dual<1> + curve IFT"),
    ] {
        assert!(
            frame
                .blotter_rows
                .iter()
                .any(|row| row.0 == name && row.2 == method)
        );
    }
    let cds = frame
        .blotter_rows
        .iter()
        .find(|row| row.0 == "CDS 5Y BuyProt")
        .unwrap();
    assert!((frame.jump_to_default + cds.1 - 600_000.).abs() < 1e-8);
    assert_eq!(
        frame.tab_live_metric(TabId::Xva),
        Some(frame.cva - frame.dva + frame.fva + frame.mva)
    );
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
        ScenarioKind::CurveInversion,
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
fn cross_currency_telemetry_uses_the_cpi_quote_independently_of_swap_pv01() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let tab = TabId::MtmXccsColvaZabrPdvWeatherEnb;
    // Same annual quotes and year fractions, different July CPI seasonality.
    let january = desk.step_tick();
    desk.base_market.ref_date = ql_time::Date::from_ymd(2024, 2, 1).unwrap();
    let february = desk.step_tick();
    assert_ne!(
        january.inflation_par_delta_sum,
        february.inflation_par_delta_sum
    );
    let base = january.tab_live_metric(tab).unwrap();
    assert_eq!(february.tab_live_metric(tab), Some(base));
    desk.base_market.inflation_quotes[0].1 += 0.001;
    assert_ne!(desk.step_tick().tab_live_metric(tab).unwrap(), base);
}

#[test]
fn lifted_heston_prices_resolve_the_wing_and_failed_inversions_leave_no_trace() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    desk.set_chart_mode(ChartMode::RoughHestonAndFxSmiles);
    // Independent integration of the eight Riccati ODEs and damped Fourier inversion.
    for (spot, reference) in [(40., 1.754e-9), (50., 2.449326e-6)] {
        desk.base_market.eq_spot = spot;
        let frame = desk.step_tick();
        let price = frame
            .blotter_rows
            .iter()
            .find(|row| row.0 == "RoughHest H=.1")
            .unwrap()
            .1;
        assert!((price - reference).abs() < 5e-11, "{spot}: {price}");
    }
    desk.base_market.eq_spot = 1.;
    let frame = desk.step_tick();
    let rendered = desk.render_dashboard(&frame, true);
    let chart: String = rendered.lines().skip(1).take(10).collect();
    assert!(!chart.contains("\x1b[38;2;0;220;255m"));
    assert!(chart.contains("\x1b[38;2;255;200;60m"));
}

#[test]
fn dashboard_three_month_cpi_uses_the_curve_base_month() {
    let cpi_row = |month| {
        let mut desk = DeskWorkstation::new();
        desk.base_market.ref_date = ql_time::Date::from_ymd(2024, month, 2).unwrap();
        desk.set_chart_mode(ChartMode::YieldAndInflationCurves);
        let frame = desk.step_tick();
        desk.render_dashboard(&frame, true)
            .lines()
            .skip(1)
            .take(10)
            .position(|row| {
                row.rsplit('│')
                    .nth(1)
                    .unwrap()
                    .starts_with("\x1b[38;2;255;200;60m")
            })
            .expect("first CPI point in the chart")
    };
    // At 3M, September to December has positive carry, October to January negative.
    // The amber trace should start above the rates, then below them.
    assert!(cpi_row(9) < 5);
    assert!(cpi_row(10) >= 5);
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
        let width = plain.lines().next().unwrap().chars().count();
        assert_eq!(width, 118);
        assert!(plain.lines().all(|line| line.chars().count() == width));
        let telemetry = plain
            .lines()
            .filter(|line| line.starts_with('│') && line.matches('│').count() == 2)
            .map(|line| line.trim_matches('│').trim())
            .collect::<Vec<_>>()
            .join(" ");
        for tab in TabId::ALL {
            let label = tab.label().split_whitespace().collect::<Vec<_>>().join(" ");
            assert!(telemetry.contains(&format!("{label}: ")), "missing {label}");
        }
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
fn forward_curve_fallback_reprices_credit_and_inflation_on_the_same_discount_curve() {
    let build = || {
        let mut desk = DeskWorkstation::new();
        desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
        desk.base_market.ois_quotes = [-0.04, -0.04, 0.25];
        desk
    };
    let mut warm = build();
    let mut cold = build();
    assert!(ql_portfolio::try_build_curve_system_typed(&warm.base_market).is_ok());
    warm.step_tick();
    warm.base_market.fwd_quotes = [-0.04, 0.50, -0.04];
    cold.base_market.fwd_quotes = warm.base_market.fwd_quotes;
    assert!(ql_portfolio::try_build_curve_system_typed(&warm.base_market).is_err());
    let cached = warm.step_tick();
    let fresh = cold.step_tick();
    assert_eq!(cached.portfolio_warning, fresh.portfolio_warning);
    assert_eq!(cached.credit_cs01_buckets, fresh.credit_cs01_buckets);
    assert_eq!(
        cached.inflation_par_delta_sum,
        fresh.inflation_par_delta_sum
    );
    assert_eq!(cached.total_npv, fresh.total_npv);
}

#[test]
fn cached_tabs_and_live_metrics_use_the_same_scenario_inputs() {
    let mut warm = DeskWorkstation::new();
    let mut fresh = DeskWorkstation::new();
    for desk in [&mut warm, &mut fresh] {
        desk.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
        desk.base_market.ois_quotes = [-0.01; 3];
    }
    // Both stressed initial variances reach the same model cap.
    warm.base_market.heston_params.v0 = 3.;
    warm.step_tick();
    warm.base_market.heston_params.v0 = 4.;
    fresh.base_market.heston_params.v0 = 4.;
    let cached = warm.step_tick();
    let rebuilt = fresh.step_tick();
    assert!(ql_portfolio::same_market_snapshot(
        cached.market(),
        rebuilt.market()
    ));
    assert_eq!(
        cached.american_hybrid_metric,
        rebuilt.american_hybrid_metric
    );
    assert_eq!(cached.bl_risk_parity_metric, rebuilt.bl_risk_parity_metric);
    assert_eq!(
        cached.bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_metric,
        warm.bcbs_irrbb_turfus_rfr_baran_mtm_bourgey_bg_live_metric(),
    );
}

#[test]
fn displayed_vega_tracks_the_marked_heston_call() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let mut value = |vol: f64| {
        desk.base_market.heston_params.v0 = vol * vol;
        let frame = desk.step_tick();
        let mark = frame
            .blotter_rows
            .iter()
            .find(|row| row.0 == "Heston Call 1Y")
            .unwrap()
            .1;
        (frame.eq_vega, mark)
    };
    let h = 1e-5;
    let vega = value(0.35).0;
    let fd = (value(0.35 + h).1 - value(0.35 - h).1) / (2. * h);
    assert!((vega - fd).abs() < 1e-6, "vega={vega} fd={fd}");
}

#[test]
fn adjusted_first_stress_frame_does_not_taint_the_clean_snapshot() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let vol = desk.base_market.eq_vol;
    desk.base_market.eq_vol = f64::NAN;
    let adjusted = desk.step_tick();
    desk.base_market.eq_vol = vol;
    let clean = desk.step_tick();
    assert_eq!(clean.total_npv, adjusted.total_npv);
    assert_eq!(adjusted.portfolio_warning, Some("Market inputs adjusted"));
    assert_eq!(clean.portfolio_warning, None);
}

#[test]
fn cached_scenario_reports_replaced_inputs_only_on_the_affected_frame() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let original = desk.step_tick();
    let vol = desk.base_market.eq_vol;
    desk.base_market.eq_vol = f64::NAN;
    let adjusted = desk.step_tick();
    desk.base_market.eq_vol = vol;
    let restored = desk.step_tick();
    assert_eq!(original.total_npv, adjusted.total_npv);
    for (frame, warning) in [(&original, false), (&adjusted, true), (&restored, false)] {
        let rendered = desk.render_dashboard(frame, false);
        assert_eq!(rendered.contains("Market inputs adjusted"), warning);
    }

    let ref_date = desk.base_market.ref_date;
    desk.base_market.ref_date.0 = i32::MAX;
    let adjusted = desk.step_tick();
    assert_eq!(adjusted.total_npv, original.total_npv);
    assert_eq!(adjusted.portfolio_warning, Some("Market inputs adjusted"));
    desk.base_market.ref_date = ref_date;

    // At vanishing volatility the convertible's lattice fails even on default curves.
    desk.base_market.eq_vol = 1e-4;
    let stale = desk.step_tick();
    assert_eq!(stale.tab_live_metric(TabId::FixedIncome), None);
    assert!(
        !stale
            .blotter_rows
            .iter()
            .any(|(name, _, _)| name == "CONV-TF-BOND-3Y")
    );
    assert!(
        desk.render_dashboard(&stale, false)
            .contains("Prior portfolio marks")
    );
    for (name, id) in [
        ("IRS 5Y PayFix", 0),
        ("Heston Call 1Y", 3),
        ("Autocall Note", 5),
    ] {
        let row = stale.blotter_rows.iter().find(|row| row.0 == name).unwrap();
        assert_eq!(row.1, desk.dag.cached_trade_valuation(id).unwrap().npv);
    }
}

#[test]
fn dashboard_omits_unavailable_model_marks_on_stressed_market_inputs() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    desk.base_market.heston_params.sigma_v = 5.;
    desk.base_market.heston_params.kappa = 1e-4;
    desk.base_market.heston_params.rho = 0.999;
    desk.base_market.inflation_quotes[0].1 = -0.9;
    let frame = desk.step_tick();
    // The synthetic coupon is outside the callable OAS model's domain.
    assert_eq!(
        frame.tab_live_metric(TabId::MtmXccsColvaZabrPdvWeatherEnb),
        None
    );
    assert!(frame.blotter_rows.iter().all(|(_, v, _)| v.is_finite()));
    assert!(
        TabId::ALL
            .iter()
            .all(|&tab| frame.tab_live_metric(tab).is_none_or(f64::is_finite))
    );
    let dashboard = desk.render_dashboard(&frame, false);
    assert!(!dashboard.contains("NaN") && !dashboard.contains("inf"));
}

#[test]
fn first_tick_pnl_tracks_the_change_in_book_value() {
    let mut desk = DeskWorkstation::new();
    let dag_npv = |desk: &DeskWorkstation| {
        (0..desk.dag.cached_trade_count())
            .map(|id| desk.dag.cached_trade_valuation(id).unwrap().npv)
            .sum::<f64>()
    };
    let opening = dag_npv(&desk);
    let frame = desk.step_tick();
    // The normal tick moves spot only. The CDS and inflation positions are unchanged.
    let expected = dag_npv(&desk) - opening;
    assert!(
        (frame.intraday_pnl - expected).abs() < 1e-7,
        "{} vs {expected}",
        frame.intraday_pnl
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
    workstation.step_tick();
    assert_eq!(workstation.render_dashboard(&normal, false), expected);
    workstation.npv_history.clear();
    assert_eq!(workstation.render_dashboard(&normal, false), expected);
}

#[test]
fn credit_stress_reprices_convertible_without_mutating_base_trade() {
    let mut desk = DeskWorkstation::new();
    let market = desk.base_market.clone();
    let base = desk.dag.cached_trade_valuation(6).unwrap().npv;
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let stressed = desk.step_tick();
    assert_eq!(
        stressed.intraday_pnl,
        stressed.total_npv - desk.npv_history[0]
    );
    assert!(desk.dag.cached_trade_valuation(6).unwrap().npv < base);
    desk.set_scenario(ScenarioKind::Normal);
    let _ = desk.step_tick();
    assert!(desk.dag.cached_trade_valuation(6).unwrap().npv.is_finite());
    assert_eq!(desk.base_market, market);
}

#[test]
fn normal_ticks_refresh_simulations_when_the_market_repeats() {
    let mut desk = DeskWorkstation::new();
    let first = desk.step_tick();
    // Offset the next spot drift so only the Monte Carlo seed changes.
    desk.base_market.eq_spot -= 0.0001;
    let second = desk.step_tick();
    assert_eq!(second.total_npv, first.total_npv);
    assert_eq!(second.intraday_pnl, 0.0);

    let mut reference = DeskWorkstation::new();
    reference.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    reference.step_tick();
    reference.set_scenario(ScenarioKind::Normal);
    reference.base_market.eq_spot = desk.base_market.eq_spot;
    let expected = reference.step_tick().slv_rough_worst_of_metric;
    assert_ne!(expected, first.slv_rough_worst_of_metric);
    assert_eq!(second.slv_rough_worst_of_metric, expected);
}

#[test]
fn revisiting_cached_scenario_keeps_public_convertible_valuation_current() {
    let mut desk = DeskWorkstation::new();
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let first = desk.step_tick();
    desk.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    let crash = desk.step_tick();
    let mut direct = DeskWorkstation::new();
    direct.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    assert_eq!(
        crash.slv_rough_worst_of_metric,
        direct.step_tick().slv_rough_worst_of_metric,
    );
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    let revisited = desk.step_tick();
    assert_eq!(first.total_npv, revisited.total_npv);
    assert_eq!(
        revisited.intraday_pnl,
        revisited.total_npv - crash.total_npv
    );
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

mod frontier_fixture {
    use ccb::*;
    pub(super) fn d(month: u8, day: u8) -> Date {
        Date::from_ymd(2024, month, day).unwrap()
    }

    pub(super) fn spec(face: f64) -> ConvertibleBondSpec {
        ConvertibleBondSpec {
            schema_version: CbSchemaVersion::default(),
            id: InstrumentId::new(format!("frontier-{face}")).unwrap(),
            venue: Venue::Sse,
            currency: Currency::Cny,
            instrument_class: InstrumentClass::PublicOffering,
            credit_support: CreditSupport::default(),
            transfer_restrictions: Default::default(),
            conversion_settlement: ConversionSettlementTerms::default(),
            face_per_unit: face,
            issue_date: d(1, 2),
            accrual_start_date: None,
            listing_date: d(1, 3),
            maturity_date: d(4, 3),
            coupons: vec![],
            conversion: ConversionTerms {
                exchangeable_dividend_rule: Default::default(),
                window_start: d(1, 3),
                window_end: d(4, 3),
                initial_ratio: face / 10.0,
                initial_price: 10.0,
                minimum_units: 1.0,
                fractional_cash_in_lieu: true,
                settlement_lag_days: 0,
                accrued_interest: false,
                mandatory_conversion_date: None,
                suspension_windows: vec![],
            },
            issuer_calls: vec![],
            holder_puts: vec![],
            resets: vec![],
            make_whole: None,
            corporate_actions: vec![],
            default_terms: DefaultTerms::default(),
            maturity_redemption_pct: 106.0,
            final_coupon_included_in_redemption: false,
        }
    }

    pub(super) fn resolve(s: ConvertibleBondSpec) -> ResolvedConvertibleBond {
        resolve_contract(
            s.validate().unwrap(),
            &ChinaExchangeCalendar::sse_2024().unwrap(),
            d(1, 3),
            None,
        )
        .unwrap()
    }

    pub(super) fn market(
        spot: f64,
        vol: f64,
        r: f64,
        q: f64,
        hazard: f64,
    ) -> ConvertibleMarketSnapshot {
        ConvertibleMarketSnapshot::try_new(
            d(1, 3),
            Venue::Sse,
            Currency::Cny,
            DiscountCurveSnapshot {
                reference_date: d(1, 3),
                times: vec![0.25, 1.0, 2.0],
                discounts: vec![(-r * 0.25).exp(), (-r).exp(), (-2.0 * r).exp()],
                extrapolation: CurveExtrapolation::FlatForward,
            },
            Some(CreditCurveSnapshot {
                reference_date: d(1, 3),
                pillar_times: vec![1.0, 2.0],
                hazard_rates: vec![hazard, hazard],
                recovery_rate: 0.4,
                extrapolation: CurveExtrapolation::FlatForward,
            }),
            Some(EquityVolSnapshot {
                valuation_date: d(1, 3),
                spot,
                flat_volatility: vol,
                min_time: 0.0,
                max_time: 2.0,
            }),
            spot,
            vec![],
            Some(CurveSnapshot {
                times: vec![1.0],
                values: vec![q],
                extrapolation: CurveExtrapolation::FlatForward,
            }),
            None,
        )
        .unwrap()
    }
}

#[test]
fn convertible_per_hundred_conversions_preserve_finite_cash_and_reject_overflow() {
    use ql_terminal::ConvertibleDeskSnapshot as Snapshot;
    let d = frontier_fixture::d(1, 3);
    let legacy = |face, cash, accrued| {
        Snapshot::from_cash(
            d,
            ScenarioKind::Normal,
            "TF",
            "bump",
            ccb::Currency::Cny,
            face,
            face,
            cash,
            accrued,
            0.,
        )
    };
    let large = legacy(1e308, 1e308, 1e307);
    assert!((large.accrued_interest_per_100 - 10.).abs() < 1e-14);
    large.validate().unwrap();
    let tiny = f64::from_bits(1);
    assert_eq!(legacy(100., tiny, 0.).dirty_price_per_100, tiny);
    let snap = Snapshot::new(
        d,
        ScenarioKind::Normal,
        "TF",
        "bump",
        ccb::Currency::Cny,
        100.,
        100.,
        tiny,
        0.,
        0.,
    );
    assert_eq!(snap.total_cash_pv, tiny);

    let mut bad = legacy(1e-310, 1e-310, 0.);
    bad.total_cash_pv = 10.;
    assert!(bad.validate().is_err());
    let mut bad = legacy(100., f64::MAX, 0.);
    bad.clean_price_per_100 = -f64::MAX;
    assert!(bad.validate().is_err());
    let mut offset = legacy(100., 1e17, 1.);
    offset.validate().unwrap();
    offset.clean_price_per_100 -= 64.;
    assert!(offset.validate().is_err());
    assert!(
        Snapshot::try_from_book_cash(
            d,
            ScenarioKind::Normal,
            "",
            "bump",
            ccb::Currency::Cny,
            100.,
            1e6,
            1e6,
            1e6,
            0.,
            0.
        )
        .is_err()
    );
}

#[test]
fn convertible_cash_constructor_preserves_market_neutral_book_value() {
    use ql_terminal::ConvertibleDeskSnapshot;
    let date = frontier_fixture::d(1, 3);
    let panel = ConvertibleDeskSnapshot::try_from_book_cash(
        date,
        ScenarioKind::Normal,
        "TF",
        "bump",
        ccb::Currency::Cny,
        100.0,
        0.0,
        200.0,
        10.0,
        2.0,
        -0.1,
    )
    .unwrap();
    assert_eq!(panel.total_cash_pv, 10.0);
    assert_eq!(panel.net_face_notional, 0.0);
    assert_eq!(panel.gross_face_notional, 200.0);
    assert_eq!(panel.dirty_price_per_100, 5.0);
    assert_eq!(panel.accrued_interest_per_100, 1.0);
    assert_eq!(panel.clean_price_per_100, 4.0);
    let tiny = f64::from_bits(1);
    for net in [100., 0., -100.] {
        let r = ConvertibleDeskSnapshot::try_from_book_cash(
            date,
            ScenarioKind::Normal,
            "TF",
            "bump",
            ccb::Currency::Cny,
            100.,
            net,
            100.,
            tiny * 2.,
            tiny,
            0.,
        )
        .unwrap();
        let x = if net < 0. { -tiny } else { tiny };
        assert_eq!(r.dirty_price_per_100, x * 2.);
        assert_eq!(r.accrued_interest_per_100, x);
        assert_eq!(r.clean_price_per_100, x);
    }
    let legacy = ConvertibleDeskSnapshot::from_cash(
        date,
        ScenarioKind::Normal,
        "TF",
        "bump",
        ccb::Currency::Cny,
        100.0,
        0.0,
        10.0,
        2.0,
        -0.1,
    );
    assert_eq!(legacy.total_cash_pv, 10.0);
    assert_ne!(legacy.dirty_price_per_100, 0.0);
    assert!(
        ConvertibleDeskSnapshot::try_from_book_cash(
            date,
            ScenarioKind::Normal,
            "TF",
            "bump",
            ccb::Currency::Cny,
            100.0,
            0.0,
            0.0,
            10.0,
            2.0,
            -0.1
        )
        .is_err()
    );
    assert!(
        ConvertibleDeskSnapshot::try_from_book_cash(
            date,
            ScenarioKind::Normal,
            "TF",
            "bump",
            ccb::Currency::Cny,
            100.0,
            100.0,
            50.0,
            10.0,
            2.0,
            -0.1
        )
        .is_err()
    );
}

#[test]
fn frontier_book_preserves_accrual_when_large_signed_lots_offset() {
    use ql_portfolio::ResolvedConvertiblePosition;
    let mut terms = frontier_fixture::spec(250.);
    terms.coupons.push(ccb::CouponPeriod {
        start_date: terms.issue_date,
        end_date: terms.maturity_date,
        payment_date: terms.maturity_date,
        kind: ccb::CouponKind::Fixed { rate: 0.0365 },
        day_count: ccb::DayCountConvention::Act365Fixed,
        ex_coupon_days: 0,
        fixing_date: None,
    });
    let contract = frontier_fixture::resolve(terms);
    let market = frontier_fixture::market(10., 0.3, 0.02, 0., 0.02);
    let mut desk = DeskWorkstation::new();
    desk.base_market.ref_date = contract.valuation_date;
    let mut mark = |lots: &[f64]| {
        let positions = lots
            .iter()
            .map(|&face| {
                ResolvedConvertiblePosition::new(&contract, &market, Default::default(), face)
            })
            .collect::<Vec<_>>();
        let analysis = desk
            .install_convertible_book_with_frontier(&positions, &[], None)
            .unwrap();
        let s = desk.convertible_desk_snapshot().unwrap();
        assert_eq!(s.net_face_notional, 100.);
        assert_eq!(s.total_cash_pv, analysis.book.total_cash_pv);
        (
            s.accrued_interest_per_100,
            s.clean_price_per_100,
            s.dirty_price_per_100,
        )
    };
    let single = mark(&[100.]);
    // One Act/365 day on a 3.65% coupon is 0.01 per 100 par.
    assert!((single.0 - 0.01).abs() < 1e-14);
    for lots in [
        &[100., 1e50, -1e50][..],
        &[1e50, 100., -1e50],
        &[100., 37., 63., -100.],
    ] {
        assert_eq!(mark(lots), single);
    }
}

#[test]
fn frontier_book_installer_populates_calibration_structural_and_governance_details() {
    use ql_portfolio::*;
    let contract = frontier_fixture::resolve(frontier_fixture::spec(100.0));
    let high = frontier_fixture::market(15.0, 0.3, 0.02, 0.0, 0.02);
    let low = frontier_fixture::market(8.0, 0.3, 0.02, 0.0, 0.02);
    let request = ccb::CbPricingRequest {
        model: ccb::CbModel::TfLattice(ccb::TfLatticeConfig {
            include_convergence: false,
            ..Default::default()
        }),
        ..Default::default()
    };
    let positions = [
        ResolvedConvertiblePosition::new(&contract, &high, request, 100.0),
        ResolvedConvertiblePosition::new(&contract, &low, request, -100.0),
        ResolvedConvertiblePosition::new(&contract, &high, request, 100.0),
        ResolvedConvertiblePosition::new(&contract, &low, request, -100.0),
    ];
    let dilution = ccb::DilutionSmallBalanceConfig {
        balance_buckets: 3,
        tree_steps: 8,
        ..Default::default()
    };
    let limits = ccb::PriceLimitCbConfig {
        spot_nodes: 41,
        quadrature_nodes: 7,
        ..Default::default()
    };
    let bps = ccb::BpsResetTrapConfig {
        spot_nodes: 41,
        steps_per_year: 20,
        ..Default::default()
    };
    let governance = ccb::CbGovernanceGameConfig::default();
    let specs = [
        Some(ConvertiblePositionFrontierSpec::DilutionSmallBalance(
            &dilution,
        )),
        Some(ConvertiblePositionFrontierSpec::DailyPriceLimits(&limits)),
        Some(ConvertiblePositionFrontierSpec::BpsResetTrap(&bps)),
        Some(ConvertiblePositionFrontierSpec::GovernanceGame(&governance)),
    ];
    let rows = [ccb::CbPanelObservationRow {
        contract: &contract,
        market: &high,
        quote_scale: 1.0,
        quote: ccb::CalibrationQuote {
            target: 0.01,
            convention: ccb::QuoteConvention::Oas,
            bid: None,
            ask: None,
            weight: 1.0,
            stale: false,
            limit_hit: false,
        },
    }];
    let config = ccb::CbPanelCalibrationConfig {
        model: request.model,
        prior_weight: 1.0,
        ..Default::default()
    };
    let mut desk = DeskWorkstation::new();
    desk.base_market.ref_date = contract.valuation_date;
    let analysis = desk
        .install_convertible_book_with_frontier(
            &positions,
            &specs,
            Some(ConvertiblePanelCalibrationSpec {
                rows: &rows,
                config: &config,
            }),
        )
        .unwrap();
    let snapshot = desk.convertible_desk_snapshot().unwrap();
    assert_eq!(snapshot.net_face_notional, 0.0);
    assert_eq!(snapshot.gross_face_notional, 400.0);
    assert_eq!(snapshot.total_cash_pv, analysis.book.total_cash_pv);
    assert!(snapshot.total_cash_pv > 0.0);
    assert_eq!(snapshot.dirty_price_per_100, snapshot.total_cash_pv / 4.0);
    assert_eq!(snapshot.calibration_rank, Some(1));
    assert_eq!(snapshot.calibration_converged, Some(true));
    assert!(
        snapshot
            .governance_action
            .as_ref()
            .unwrap()
            .contains("holder")
    );
    let basis = snapshot.structural_comparison_basis.as_ref().unwrap();
    for label in [
        "DilutionSmallBalance",
        "DailyPriceLimits",
        "BpsResetTrap",
        "Cny",
        "matched TF",
    ] {
        assert!(basis.contains(label), "{basis}");
    }
    assert_eq!(snapshot.frontier_analysis.as_deref(), Some(&analysis));
    assert_eq!(snapshot.cds_quote_cs01_per_bp, None);
    desk.base_market.eq_spot += 1.0;
    assert!(desk.convertible_desk_snapshot().is_none());
    desk.install_resolved_convertible_book_snapshot(&analysis.book, "TF", "bump", 0.0, None);
    let snapshot = desk.convertible_desk_snapshot().unwrap();
    assert_eq!(snapshot.total_cash_pv, analysis.book.total_cash_pv);
    assert_eq!(
        snapshot.dirty_price_per_100,
        analysis.book.total_cash_pv / 4.0
    );
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    assert!(desk.convertible_desk_snapshot().is_none());
}

#[test]
fn workstation_wave5_frontiers_preserve_typed_reports_and_scenario_invalidation() {
    use ql_portfolio::*;
    let mut terms = frontier_fixture::spec(100.0);
    terms.maturity_date = frontier_fixture::d(1, 10);
    terms.conversion.window_end = terms.maturity_date;
    let cb = frontier_fixture::resolve(terms.clone());
    terms.instrument_class = ccb::InstrumentClass::Exchangeable;
    let eb = frontier_fixture::resolve(terms);
    let market = frontier_fixture::market(8.0, 0.15, 0.02, 0.01, 0.1);
    let pledge = ccb::EbPledgeLockupConfig {
        lattice_steps: 4,
        ..Default::default()
    };
    let notice = ccb::RedemptionNoticeWindowConfig {
        notice_trade_sessions: 0,
        notice_conversion_sessions: 2,
        payment_settlement_sessions: 1,
        redemption_cash_override: Some(100.0),
        ..Default::default()
    };
    let reset = ccb::EndogenousBpsResetConfig {
        initial_close_history: vec![8.0; 20],
        ..Default::default()
    };
    let request = ccb::CbPricingRequest {
        model: ccb::CbModel::TfLattice(ccb::TfLatticeConfig {
            include_convergence: false,
            steps_per_year: 80,
            enable_extended_clauses: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let positions = [
        ResolvedConvertiblePosition::new(&eb, &market, request, 200.0),
        ResolvedConvertiblePosition::new(&cb, &market, request, -100.0),
        ResolvedConvertiblePosition::new(&cb, &market, request, 100.0),
    ];
    let mut desk = ql_terminal::DeskWorkstation::new();
    desk.base_market.ref_date = cb.valuation_date;
    let analysis = desk
        .install_convertible_book_with_frontier(
            &positions,
            &[
                Some(ConvertiblePositionFrontierSpec::ExchangeablePledge(&pledge)),
                Some(ConvertiblePositionFrontierSpec::RedemptionNoticeWindow(
                    &notice,
                )),
                Some(ConvertiblePositionFrontierSpec::EndogenousBpsReset(&reset)),
            ],
            None,
        )
        .unwrap();
    for f in &analysis.frontier {
        assert!(f.as_ref().unwrap().report.is_ok());
    }
    let snapshot = desk.convertible_desk_snapshot().unwrap();
    assert_eq!(snapshot.frontier_analysis.as_deref(), Some(&analysis));
    assert_eq!(snapshot.total_cash_pv, analysis.book.total_cash_pv);
    let labels = snapshot.structural_comparison_basis.as_ref().unwrap();
    for label in [
        "ExchangeablePledge",
        "RedemptionNoticeWindow",
        "EndogenousBpsReset",
        "matched",
    ] {
        assert!(labels.contains(label), "{labels}");
    }
    assert!(
        snapshot
            .governance_action
            .as_ref()
            .unwrap()
            .contains("BPS floor")
    );
    desk.set_scenario(ScenarioKind::CreditWideningPlus100Bp);
    assert!(desk.convertible_desk_snapshot().is_none());
}

#[test]
fn checked_netting_snapshot_installation_is_atomic_and_preserves_zero_net_books() {
    use ql_terminal::ConvertibleDeskSnapshot;
    let mut desk = DeskWorkstation::new();
    let date = desk.base_market.ref_date;
    let snapshot = ConvertibleDeskSnapshot::try_from_book_cash(
        date,
        ScenarioKind::Normal,
        "hybrid",
        "XVA",
        ccb::Currency::Cny,
        250.0,
        0.0,
        1000.0,
        25.0,
        0.0,
        0.0,
    )
    .unwrap();
    assert!(snapshot.netting_set_xva.is_none());
    let report = ql_portfolio::ConvertibleNettingSetXvaReport {
        as_of: date,
        currency: ccb::Currency::Cny,
        netting_set_id: "csa".into(),
        counterparty_id: "cp".into(),
        own_entity_id: "own".into(),
        net_face_notional: 0.0,
        gross_face_notional: 1000.0,
        horizon_times: vec![0.0],
        expected_exposure: vec![0.0],
        expected_negative_exposure: vec![0.0],
        pfe_95: vec![0.0],
        cva: 0.0,
        dva: 0.0,
        fca: 0.0,
        fba: 0.0,
        im_funding_cost: 0.0,
        fva: 0.0,
        standalone_cva: 1.0,
        uncollateralized_netting_cva: 0.0,
        cva_netting_benefit_ratio: Some(1.0),
        uncollateralized_netting_ratio: Some(0.0),
        trade_cva_contributions: vec![],
        surface_queries: 0,
        conditional_amc_calls: 0,
        out_of_domain_count: 0,
        cva_standard_error: None,
    };
    let attached = snapshot
        .clone()
        .with_netting_set_xva(std::sync::Arc::new(report.clone()))
        .unwrap();
    desk.try_install_convertible_desk_snapshot(attached.clone())
        .unwrap();
    for field in 0..10 {
        let mut bad = report.clone();
        match field {
            0 => bad.as_of = bad.as_of.add_days(1),
            1 => bad.currency = ccb::Currency::Usd,
            2 => bad.net_face_notional = 1.0,
            3 => bad.gross_face_notional = 999.0,
            4 => bad.fva = f64::INFINITY,
            5 => bad.expected_exposure[0] = f64::NAN,
            6 => bad.expected_negative_exposure.clear(),
            7 => bad.cva_standard_error = Some(-1.0),
            8 => bad.net_face_notional = 1e-14,
            _ => {
                bad.cva = 1e308;
                bad.fca = 1e308;
                bad.fva = 1e308;
            }
        }
        assert!(
            snapshot
                .clone()
                .with_netting_set_xva(std::sync::Arc::new(bad))
                .is_err()
        );
    }
    let mut stale = attached.clone();
    stale.as_of = stale.as_of.add_days(-1);
    assert!(desk.try_install_convertible_desk_snapshot(stale).is_err());
    assert_eq!(desk.convertible_desk_snapshot(), Some(&attached));
    let mut wrong_scenario = attached.clone();
    wrong_scenario.scenario = ScenarioKind::RatesPlus50Bp;
    assert!(
        desk.try_install_convertible_desk_snapshot(wrong_scenario)
            .is_err()
    );
    assert_eq!(desk.convertible_desk_snapshot(), Some(&attached));
    assert_eq!(attached.total_cash_pv, 25.0);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "full legacy risk/margin/predeal/credit workload; run with --release"
)]
fn w7_risk_snapshot_binds_typed_book_validates_atomically_and_labels_units() {
    use ql_portfolio::*;
    use ql_terminal::ConvertibleDeskSnapshot;
    use std::sync::Arc;
    let mut desk = DeskWorkstation::new();
    desk.base_market.ref_date = frontier_fixture::d(1, 3);
    let mut spec = frontier_fixture::spec(250.0);
    spec.conversion.window_start = spec.maturity_date;
    let contract = frontier_fixture::resolve(spec);
    let market = frontier_fixture::market(8.0, 0.0, 0.0, 0.0, 0.0);
    let amc = ccb::LsmcConfig {
        num_paths: 256,
        steps_per_year: 12,
        ..Default::default()
    };
    let prepared = ccb::prepare_hybrid_cb_model(
        &contract,
        &market,
        &ccb::HwHazardCbModel {
            rate_volatility: 0.0,
            hazard_log_volatility: 0.0,
            ..Default::default()
        },
        &amc,
    )
    .unwrap();
    let times = [0.0, *prepared.times().last().unwrap()];
    let surface = ccb::fit_hybrid_cb_chebyshev_surface(
        &prepared,
        &ccb::HybridCbSurfaceRequest {
            config: amc,
            horizons: times
                .iter()
                .map(|&t| ccb::HybridCbHorizonRequest {
                    horizon_time: t,
                    bounds: [(8.0_f64.ln(), 8.0_f64.ln()), (0.0, 0.0), (0.0, 0.0)],
                    degrees: [0; 3],
                })
                .collect(),
        },
    )
    .unwrap();
    let trades = vec![
        ConvertibleNettingSetTradeSpec {
            trade_id: "long",
            issuer_id: "i",
            equity_id: "e",
            signed_face_notional: 100.0,
            prepared: &prepared,
            surface: &surface,
            payoff: ConvertibleExposurePayoff::CbLinkedClaim,
        },
        ConvertibleNettingSetTradeSpec {
            trade_id: "short",
            issuer_id: "i",
            equity_id: "e",
            signed_face_notional: -50.0,
            prepared: &prepared,
            surface: &surface,
            payoff: ConvertibleExposurePayoff::CbLinkedClaim,
        },
    ];
    let split = ["first", "remaining", "last"]
        .into_iter()
        .zip([1e20, 100., -1e20])
        .map(
            |(trade_id, signed_face_notional)| ConvertibleNettingSetTradeSpec {
                trade_id,
                signed_face_notional,
                ..trades[0].clone()
            },
        )
        .collect::<Vec<_>>();
    let split_panel = ConvertibleDeskSnapshot::try_from_book_cash(
        market.valuation_date,
        ScenarioKind::Normal,
        "hybrid",
        "conditional XVA",
        ccb::Currency::Cny,
        250.,
        100.,
        2e20,
        106.,
        0.,
        0.,
    )
    .unwrap();
    assert!(split_panel.with_netting_set_trades(&split).is_ok());
    let f = ConvertibleNettingFactorConfig {
        rate_loadings: vec![],
        equity_loadings: [("e".into(), vec![])].into(),
        issuer_loadings: [("i".into(), vec![])].into(),
        counterparty_loadings: vec![],
        counterparty_base_hazard: 0.2,
        counterparty_mean_reversion: 0.0,
        counterparty_log_volatility: 0.0,
        counterparty_recovery: 0.4,
        own_hazard_rate: 0.1,
        own_recovery: 0.4,
    };
    let cfg = ConvertibleNettingSetXvaConfig {
        csa: ConvertibleNettingSetCsaConfig {
            netting_set_id: "n",
            counterparty_id: "cp",
            own_entity_id: "own",
            currency: &ccb::Currency::Cny,
            vm_enabled: false,
            threshold_receive: 0.0,
            threshold_post: 0.0,
            mta_receive: 0.0,
            mta_post: 0.0,
            coverage_receive: 1.0,
            coverage_post: 1.0,
            margin_period_of_risk_steps: 1,
            opening_vm_received: 0.0,
            initial_margin_received: 0.0,
            initial_margin_posted: 0.0,
            received_vm_reusable: true,
        },
        factors: &f,
        horizon_times: &times,
        exposure_horizon_count: 1,
        training_paths: 32,
        evaluation_paths: 4,
        seed: 7,
        mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
        conditional_lsmc: amc,
        domain_policy: HybridAscotDomainPolicy::Clamp,
        funding_borrow_spread: 0.01,
        funding_lend_spread: 0.0,
        im_funding_spread: 0.0,
    };
    let risk = NettingXvaRiskConfig {
        factors: vec![
            NettingXvaRiskFactor::CounterpartyBaseHazard,
            NettingXvaRiskFactor::LogSpot {
                equity_id: "e".into(),
            },
        ],
        scope: NettingXvaRiskScope::ConditionalUnitClaims,
        include_trade_marginals: true,
        include_removals: true,
    };
    let report = prepare_convertible_netting_set_xva(&trades, &cfg)
        .unwrap()
        .evaluate_risk(cfg.mark_mode, &risk)
        .unwrap();
    let snapshot = ConvertibleDeskSnapshot::try_from_book_cash(
        market.valuation_date,
        ScenarioKind::Normal,
        "hybrid",
        "conditional XVA",
        ccb::Currency::Cny,
        250.0,
        50.0,
        150.0,
        53.0,
        0.0,
        0.0,
    )
    .unwrap();
    assert!(
        snapshot
            .clone()
            .with_netting_set_xva_risk(Arc::new(report.clone()))
            .is_err()
    ); // gross/net alone are insufficient
    let attached = snapshot
        .with_netting_set_trades(&trades)
        .unwrap()
        .with_netting_set_xva_risk(Arc::new(report.clone()))
        .unwrap();
    let mut reference = DeskWorkstation::new();
    reference.base_market.ref_date = desk.base_market.ref_date;
    let before = reference.step_tick();
    desk.try_install_convertible_netting_risk_snapshot(attached.clone())
        .unwrap();
    let after = desk.step_tick();
    assert_eq!(before.total_npv, after.total_npv);
    assert_eq!(before.cva, after.cva);
    assert_eq!(before.fva, after.fva);
    let rows = attached.netting_risk_rows();
    assert!(
        rows.iter()
            .any(|(label, value)| label.contains("per hazard bp")
                && value.contains(&format!(
                    "{}",
                    report.sensitivities[0].derivative.unwrap().cva * 1e-4
                )))
    );
    assert!(
        rows.iter()
            .any(|(label, value)| label.contains("Unavailable") && value.contains("None"))
    );
    for field in 0..5 {
        let mut bad = report.clone();
        match field {
            0 => bad.all_in_value = f64::NAN,
            1 => bad.allocations[0].trade_id = "other".into(),
            2 => bad.trade_bindings[0].market.spot += 1.0,
            3 => bad.sensitivities[0].standard_error.as_mut().unwrap().fva = -1.0,
            _ => bad.base.netting_set_id = "different".into(),
        }
        let mut rejected = attached.clone();
        rejected.netting_set_xva_risk = Some(Arc::new(bad));
        assert!(
            desk.try_install_convertible_netting_risk_snapshot(rejected)
                .is_err()
        );
        assert_eq!(desk.convertible_desk_snapshot(), Some(&attached));
    }
    // The additive margin wrapper retains legacy snapshot literals and synthetic DAG totals.
    let root = &surface.slices()[0].value;
    let state = ccb::HybridCbConditionalState {
        horizon_time: 0.0,
        log_spot: 8.0_f64.ln(),
        rate_z: 0.0,
        hazard_y: 0.0,
    };
    let anchor = root.eval_value(state, root.event_state_key()).unwrap();
    let bounds = [
        (state.log_spot - 0.1, state.log_spot + 0.1),
        (-0.02, 0.02),
        (-0.2, 0.2),
    ];
    let value = ccb::fit_hybrid_cb_chebyshev_slice_3d(
        0.0,
        root.event_state_key().clone(),
        bounds,
        [2; 3],
        |x, z, y| anchor + 0.2 * (x - state.log_spot).powi(2) - 10.0 * z + 2.0 * y,
    )
    .unwrap();
    let floor = ccb::fit_hybrid_cb_chebyshev_slice_3d(
        0.0,
        root.event_state_key().clone(),
        bounds,
        [0, 2, 2],
        |_, z, y| anchor - 10.0 * z + 2.0 * y,
    )
    .unwrap();
    let margin_surface = surface
        .with_local_risk_patch(&prepared, value, floor)
        .unwrap();
    let margin_trades: Vec<_> = trades
        .iter()
        .map(|t| ConvertibleNettingSetTradeSpec {
            surface: &margin_surface,
            ..t.clone()
        })
        .collect();
    let mut margin_xva = cfg.clone();
    margin_xva.csa.margin_period_of_risk_steps = 0;
    margin_xva.exposure_horizon_count = times.len();
    margin_xva.domain_policy = HybridAscotDomainPolicy::Reject;
    let im = ccb::CheckedSensitivityImModel::new(
        vec![ccb::SensitivityImFactor {
            id: "rate".into(),
            risk_weight: 0.01,
            concentration_threshold: None,
        }],
        &[vec![1.0]],
    )
    .unwrap();
    let mapping = [ConvertibleImFactor::DomesticRateState];
    let terms = ConvertibleImAccountTerms {
        opening_balance: 0.0,
        multiplier: 1.0,
        threshold: 0.0,
        addon: 0.0,
        minimum_transfer: 0.0,
        call_times: &times[..1],
        release_time: times[1],
    };
    let margin = ConvertibleMarginCapitalConfig {
        im_model: &im,
        factor_mapping: &mapping,
        posted: terms.clone(),
        received: terms,
        funding_convention: ConvertibleImFundingConvention::AccruingOisAccount,
        im_funding_spread: 0.02,
        capital: ConvertibleCapitalRule::ExposureProxy {
            exposure_multiplier: 0.1,
            posted_im_multiplier: 0.1,
            floor: 0.0,
        },
        capital_cost_rate: 0.12,
        ascot_risk_patches: &[],
    };
    let dynamic = evaluate_convertible_netting_set_xva_with_mva_kva(
        &margin_trades,
        &margin_xva,
        &margin,
        &NettingXvaRiskConfig {
            factors: vec![],
            scope: NettingXvaRiskScope::ConditionalUnitClaims,
            include_trade_marginals: true,
            include_removals: true,
        },
    )
    .unwrap();
    let wrapped = attached
        .clone()
        .with_netting_set_margin_risk(Arc::new(dynamic.clone()))
        .unwrap();
    desk.try_install_convertible_netting_margin_snapshot(wrapped.clone())
        .unwrap();
    assert_eq!(
        desk.convertible_netting_margin_snapshot(),
        Some(wrapped.clone())
    );
    let expected = reference.step_tick();
    let frame = desk.step_tick();
    assert_eq!(frame.total_npv, expected.total_npv);
    assert_eq!(frame.fva, expected.fva);
    assert!(
        wrapped
            .margin_risk_rows()
            .iter()
            .any(|(k, _)| k.contains("exogenous KVA"))
    );
    for field in 0..4 {
        let mut bad = dynamic.clone();
        match field {
            0 => bad.total_cost += 1.0,
            1 => bad.expected_posted_im.pop().map(|_| ()).unwrap(),
            2 => bad.allocations[0].marginal_per_face.xva.fva += 1.0,
            _ => bad.xva_risk.trade_bindings[0].market.spot += 1.0,
        }
        let invalid = ql_terminal::ConvertibleMarginDeskSnapshot {
            snapshot: wrapped.snapshot.clone(),
            margin_risk: Arc::new(bad),
        };
        assert!(
            desk.try_install_convertible_netting_margin_snapshot(invalid)
                .is_err()
        );
        assert_eq!(
            desk.convertible_netting_margin_snapshot(),
            Some(wrapped.clone())
        );
    }
    let universe = PreparedConvertibleXvaRoutingUniverse::new(vec![
        prepare_convertible_netting_set_xva(&margin_trades, &margin_xva).unwrap(),
    ])
    .unwrap();
    let risk = NettingXvaRiskConfig {
        factors: vec![
            NettingXvaRiskFactor::LogSpot {
                equity_id: "e".into(),
            },
            NettingXvaRiskFactor::EquityFlatVolatility {
                equity_id: "e".into(),
            },
        ],
        scope: NettingXvaRiskScope::FrozenSurfacePathLaw,
        include_trade_marginals: false,
        include_removals: false,
    };
    let margins = [universe.sets()[0]
        .prepare_margin_cache(&margin, &risk)
        .unwrap()];
    let nodes = [prepare_convertible_xva_greek_cache(
        &margins[0],
        &ConvertibleGreekPreparation {
            equity_id: "e",
            issuer_id: "i",
            scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
            responses: &[],
        },
    )
    .unwrap()];
    let routing = PreparedConvertibleXvaRoutingCache::new(&universe, &nodes).unwrap();
    let routes = [ConvertiblePreDealRoute {
        route_id: "offset".into(),
        source: None,
        destination: 0,
        signed_face: -50.0,
        execution_fee: 0.01,
    }];
    let candidates = [ConvertibleAuctionCandidate {
        candidate_id: "offset",
        rfq_group: "rfq",
        spec: IncrementalConvertibleCandidateSpec {
            trade: ConvertibleNettingSetTradeSpec {
                trade_id: "offset",
                ..margin_trades[0].clone()
            },
            ascot_risk_patches: &[],
            parameter_responses: &[],
        },
        routes: &routes,
    }];
    let predeal = evaluate_batch_predeal_convertible_xva_and_novation(
        &routing,
        &candidates,
        &ConvertibleAuctionRequest {
            mode: ConvertibleAuctionMode::BestSingle,
            required_groups: &["rfq".into()],
            max_selected: 1,
            max_evaluations: 4,
            limits: &[vec![]],
        },
    )
    .unwrap();
    assert!(
        predeal
            .selected
            .as_ref()
            .unwrap()
            .incremental
            .xva
            .im_funding_cost
            < 0.0
    );
    let wrapped = attached
        .clone()
        .with_netting_set_margin_risk(margins[0].report().clone())
        .unwrap();
    let snapshot = ql_terminal::ConvertiblePreDealDeskSnapshot {
        desks: vec![wrapped],
        predeal: Arc::new(predeal),
    };
    desk.try_install_convertible_predeal_snapshot(snapshot.clone())
        .unwrap();
    assert_eq!(desk.convertible_predeal_snapshot(), Some(&snapshot));
    assert!(
        snapshot
            .predeal_rows()
            .iter()
            .any(|(label, _)| label.contains("MVA"))
    );
    for field in 0..7 {
        let mut bad = snapshot.clone();
        let r = Arc::make_mut(&mut bad.predeal);
        match field {
            0 => r.selected.as_mut().unwrap().objective += 1.0,
            1 => r.rows[0].route.signed_face += 1.0,
            2 => r.rows[0].route.destination = 1,
            3 => {
                r.selected.as_mut().unwrap().sets[0].sensitivities[0].standard_error =
                    Some([-1.0; 10])
            }
            4 => r.selected.as_mut().unwrap().sets[0]
                .expected_posted_im_change
                .pop()
                .map(|_| ())
                .unwrap(),
            5 => r.total_bundles = Some(100),
            _ => bad.desks[0].snapshot.scenario = ScenarioKind::RatesPlus50Bp,
        }
        assert!(
            desk.try_install_convertible_predeal_snapshot(bad).is_err(),
            "corruption {field}"
        );
        assert_eq!(desk.convertible_predeal_snapshot(), Some(&snapshot));
    }
    desk.step_tick();
    assert!(desk.convertible_predeal_snapshot().is_none());
    assert!(desk.convertible_desk_snapshot().is_some()); // legacy frozen panel is unchanged
    desk.try_install_convertible_predeal_snapshot(snapshot.clone())
        .unwrap();
    desk.base_market.eq_spot += 1.0;
    assert!(desk.convertible_predeal_snapshot().is_none());
    desk.set_scenario(ScenarioKind::RatesPlus50Bp);
    assert!(desk.convertible_desk_snapshot().is_none());
    desk.set_scenario(ScenarioKind::Normal);
    let configs = [margin_xva.clone()];
    let terms = [margin.clone()];
    let ids: Vec<_> = (0..8).map(|i| format!("credit-{i}")).collect();
    let scenes: Vec<_> = (0..8)
        .map(|i| ConvertibleCreditStressScenario {
            scenario_id: &ids[i],
            toggle_mask: i as u8,
            observation_times: &[],
            netting_configs: &configs,
            margin_terms: &terms,
            credit_drivers: &[],
            step_downs: &[],
        })
        .collect();
    let credit_universe =
        prepare_convertible_credit_stress_universe(std::slice::from_ref(&margin_trades), &scenes)
            .unwrap();
    let requests: Vec<_> = (0..8)
        .map(|_| {
            vec![ConvertibleGreekPreparationOrder3 {
                first_order: ConvertibleGreekPreparation {
                    equity_id: "e",
                    issuer_id: "i",
                    scope: ConvertibleGreekScope::FrozenSurrogatePathLaw,
                    responses: &[],
                },
                settlement_cash: &[],
            }]
        })
        .collect();
    let credit_cache =
        prepare_convertible_credit_stress_cache(&credit_universe, &requests).unwrap();
    let stress = evaluate_convertible_credit_stress_attribution(&credit_cache, &[]).unwrap();
    let wrapped = attached
        .clone()
        .with_netting_set_margin_risk(stress.bases[0].clone())
        .unwrap();
    let mut fresh = DeskWorkstation::new();
    fresh.base_market = desk.base_market.clone();
    let credit = ql_terminal::ConvertibleCreditStressDeskSnapshot {
        market_binding: fresh.base_market.clone(),
        desks: vec![wrapped],
        stress: Arc::new(stress),
        compression: None,
    };
    fresh
        .try_install_convertible_credit_stress_snapshot(credit.clone())
        .unwrap();
    assert_eq!(fresh.convertible_credit_stress_snapshot(), Some(&credit));
    assert!(
        credit
            .credit_stress_rows()
            .iter()
            .any(|(k, _)| k.contains("spot gamma"))
    );
    for corruption in 0..5 {
        let mut bad = credit.clone();
        match corruption {
            0 => bad.market_binding.eq_spot += 1.0,
            1 => Arc::make_mut(&mut bad.stress).scenarios[0].toggle_mask = 1,
            2 => {
                Arc::make_mut(&mut bad.stress).scenarios[0]
                    .proposed
                    .clean_value += 1.0
            }
            3 => {
                Arc::make_mut(&mut bad.stress).scenarios[0].proposed_profiles[0]
                    .expected_capital
                    .pop();
            }
            _ => {
                Arc::make_mut(&mut bad.stress).attributions[0]
                    .incremental
                    .kva += 1.0
            }
        }
        assert!(
            fresh
                .try_install_convertible_credit_stress_snapshot(bad)
                .is_err()
        );
        assert_eq!(fresh.convertible_credit_stress_snapshot(), Some(&credit));
    }
    fresh.step_tick();
    assert!(fresh.convertible_credit_stress_snapshot().is_none());
    fresh.clear_convertible_credit_stress_snapshot();
}

#[test]
fn w12_checked_fields_and_cross_factor_installation_are_atomic() {
    use ql_terminal::{ConvertibleCrossFactorStressDeskSnapshot, ConvertibleDeskSnapshot};
    let mut desk = DeskWorkstation::new();
    let base = ConvertibleDeskSnapshot::try_from_book_cash(
        desk.base_market.ref_date,
        ScenarioKind::Normal,
        "hybrid",
        "cross-factor",
        ccb::Currency::Cny,
        100.0,
        0.0,
        200.0,
        10.0,
        2.0,
        0.0,
    )
    .unwrap();
    desk.try_install_convertible_desk_snapshot(base.clone())
        .unwrap();
    for field in 0..8 {
        let mut bad = base.clone();
        match field {
            0 => bad.total_cash_pv = f64::NAN,
            1 => bad.gross_face_notional = -1.0,
            2 => bad.model = " ".into(),
            3 => bad.risk_method = "".into(),
            4 => bad.dirty_price_per_100 = 100.0,
            5 => bad.accrued_interest_per_100 = 5.0,
            6 => bad.face_per_unit = 0.0,
            _ => bad.signed_face_notional = 1.0,
        };
        assert!(desk.try_install_convertible_desk_snapshot(bad).is_err());
        assert_eq!(desk.convertible_desk_snapshot(), Some(&base));
    }
    let snapshot = ConvertibleCrossFactorStressDeskSnapshot {
        market_binding: desk.base_market.clone(),
        snapshot: base.clone(),
        spot_block: None,
        compression: None,
        curvature: None,
        compression_hedge: None,
    };
    snapshot.validate().unwrap();
    let mut invalid_market = snapshot.clone();
    invalid_market.market_binding.heston_params.rho = f64::NAN;
    assert!(invalid_market.validate().is_err());
    assert!(
        snapshot.cross_factor_rows()[0]
            .1
            .contains("Proposal only; no trades/collateral executed")
    );
    desk.try_install_convertible_cross_factor_stress_snapshot(snapshot.clone())
        .unwrap();
    let mut bad = snapshot.clone();
    bad.market_binding.eq_spot += 1.0;
    assert!(
        desk.try_install_convertible_cross_factor_stress_snapshot(bad)
            .is_err()
    );
    assert_eq!(
        desk.convertible_cross_factor_stress_snapshot(),
        Some(&snapshot)
    );
    desk.base_market.eq_spot += 0.1;
    assert!(desk.convertible_cross_factor_stress_snapshot().is_none());
    desk.set_scenario(ScenarioKind::RatesPlus50Bp);
    assert!(desk.convertible_cross_factor_stress_snapshot().is_none());
}

#[test]
fn quote_novation_snapshot_atomic_install_and_eight_invalidation_axes() {
    use ql_terminal::*;
    let pullback = ql_portfolio::implicit_convertible_quote_pullback::<2>(
        &[100.0],
        &["spot".into()],
        &[100.0],
        &[1.0],
        |k, q| Ok(vec![k[0] - q[0]]),
        |k, _| Ok(k.to_vec()),
    )
    .unwrap();
    for axis in 0..8 {
        let mut desk = DeskWorkstation::new();
        let mut pullback = pullback.clone();
        pullback.as_of = Some(desk.base_market.ref_date);
        pullback.currency = Some(ccb::Currency::Cny);

        let snapshot = ConvertibleDeskSnapshot::try_from_book_cash(
            desk.base_market.ref_date,
            ScenarioKind::Normal,
            "quote-test",
            "FrozenSurrogateInitialStateQuotePullback",
            ccb::Currency::Cny,
            100.0,
            100.0,
            100.0,
            100.0,
            0.0,
            1.0,
        )
        .unwrap();
        let base = ConvertibleCrossFactorStressDeskSnapshot {
            market_binding: desk.base_market.clone(),
            snapshot,
            spot_block: None,
            compression: None,
            curvature: None,
            compression_hedge: None,
        };
        let wrapped = ConvertibleQuoteNovationDeskSnapshot {
            base,
            pullback: std::sync::Arc::new(pullback.clone()),
            channels: None,
            proposal: None,
            legal_sets: Vec::new(),
        };
        let before = (
            desk.dag.total_curve_recomputes,
            desk.dag.total_trade_recomputes,
            desk.dag.cached_trade_count(),
        );
        desk.try_install_convertible_quote_novation_snapshot(wrapped.clone())
            .unwrap();
        let mut channels_without_winner = wrapped.clone();
        channels_without_winner.channels =
            Some(std::array::from_fn(|_| ql_portfolio::ConvertibleQuoteJet {
                value: 0.0,
                gradient: vec![0.0; pullback.quote_ids.len()],
                hessian: vec![vec![0.0; pullback.quote_ids.len()]; pullback.quote_ids.len()],
            }));
        assert!(
            desk.try_install_convertible_quote_novation_snapshot(channels_without_winner)
                .is_err()
        );
        let mut bad = wrapped.clone();
        std::sync::Arc::make_mut(&mut bad.pullback).states[0].hessian[0][0] = f64::NAN;
        assert!(
            desk.try_install_convertible_quote_novation_snapshot(bad)
                .is_err()
        );
        assert_eq!(desk.convertible_quote_novation_snapshot(), Some(&wrapped));
        assert_eq!(
            before,
            (
                desk.dag.total_curve_recomputes,
                desk.dag.total_trade_recomputes,
                desk.dag.cached_trade_count()
            )
        );
        if axis == 7 {
            desk.clear_convertible_quote_novation_snapshot();
            assert!(desk.convertible_quote_novation_snapshot().is_none());
            desk.try_install_convertible_quote_novation_snapshot(wrapped.clone())
                .unwrap();
        }
        match axis {
            0 => desk.base_market.eq_spot += 1.0,
            1 => desk.base_market.eq_vol += 0.01,
            2 => desk.base_market.ois_quotes[0] += 1e-4,
            3 => desk.base_market.fwd_quotes[0] += 1e-4,
            4 => desk.base_market.heston_params.rho += 0.01,
            5 => desk
                .base_market
                .inflation_quotes
                .push(("quote-test".into(), 0.02)),
            6 => desk.set_scenario(ScenarioKind::RatesPlus50Bp),
            _ => desk.clear_convertible_desk_snapshot(),
        }
        assert!(desk.convertible_quote_novation_snapshot().is_none());
    }
}

#[test]
fn w14_r3_f11_multi_pillar_snapshot_installation_and_channel_guard() {
    use ql_ad::Dual2;
    use ql_portfolio::*;
    use ql_terminal::{
        ConvertibleCrossFactorStressDeskSnapshot, ConvertibleDeskSnapshot,
        ConvertibleMultiPillarQuoteDeskSnapshot,
    };
    use ql_xva::*;

    let desk = DeskWorkstation::new();
    let as_of = desk.base_market.ref_date;
    let end = as_of.add_days(365);
    let spec = ConvertibleCurveQuoteSpecV14 {
        as_of,
        currency: ccb::Currency::Cny,
        curves: vec![ConvertibleCurveBlockV14 {
            id: "usd".into(),
            role: ConvertibleCurveRoleV14::Discount,
            pillar_dates: vec![end],
        }],
        quote_ids: vec!["dep".into()],
        quote_units: vec![1.0],
        slots: vec![ConvertibleCurveQuoteSlotV14::Pillar {
            curve: 0,
            pillar: 0,
            helper: ConvertibleCurveHelperV14::Deposit {
                curve: 0,
                start: as_of,
                end,
                accrual: 1.0,
            },
        }],
    };
    let market = bootstrap_convertible_curve_quotes_v14(
        &spec,
        [0.02],
        &ConvertibleCurveBootstrapConfigV14 {
            coordinate_brackets: vec![[0.5, 1.2]],
            root_coordinate_tolerance: 1e-10,
            residual_tolerance: 1e-11,
            max_iterations: 64,
            max_scaled_condition: 1e8,
        },
    )
    .unwrap();
    let delta_model = ccb::CheckedSensitivityImModel::new(
        vec![ccb::SensitivityImFactor {
            id: "rate".into(),
            risk_weight: 0.01,
            concentration_threshold: None,
        }],
        &[vec![1.0]],
    )
    .unwrap();
    let factors = ConvertibleNettingFactorConfig {
        rate_loadings: vec![0.0],
        equity_loadings: Default::default(),
        issuer_loadings: Default::default(),
        counterparty_loadings: vec![0.0],
        counterparty_base_hazard: 0.0,
        counterparty_mean_reversion: 0.0,
        counterparty_log_volatility: 0.0,
        counterparty_recovery: 0.4,
        own_hazard_rate: 0.0,
        own_recovery: 0.4,
    };
    let horizon = vec![0.0, 1.0];
    let im_mapping = vec![ConvertibleImFactor::DomesticRateState];
    let netting = ConvertibleNettingSetXvaConfig {
        csa: ConvertibleNettingSetCsaConfig {
            netting_set_id: "desk",
            counterparty_id: "cp",
            own_entity_id: "desk",
            currency: &ccb::Currency::Cny,
            vm_enabled: true,
            threshold_receive: 0.0,
            threshold_post: 0.0,
            mta_receive: 0.0,
            mta_post: 0.0,
            coverage_receive: 1.0,
            coverage_post: 1.0,
            margin_period_of_risk_steps: 0,
            opening_vm_received: 0.0,
            initial_margin_received: 0.0,
            initial_margin_posted: 0.0,
            received_vm_reusable: true,
        },
        factors: &factors,
        horizon_times: &horizon,
        exposure_horizon_count: 1,
        training_paths: 1,
        evaluation_paths: 1,
        seed: 1,
        mark_mode: ConvertibleNettingMarkMode::SurfaceOnly,
        conditional_lsmc: ccb::LsmcConfig::default(),
        domain_policy: HybridAscotDomainPolicy::Reject,
        funding_borrow_spread: 0.0,
        funding_lend_spread: 0.0,
        im_funding_spread: 0.0,
    };
    let margin = ConvertibleMarginCapitalConfig {
        im_model: &delta_model,
        factor_mapping: &im_mapping,
        posted: ConvertibleImAccountTerms {
            opening_balance: 0.0,
            multiplier: 1.0,
            threshold: 0.0,
            addon: 0.0,
            minimum_transfer: 0.0,
            call_times: &horizon,
            release_time: 1.0,
        },
        received: ConvertibleImAccountTerms {
            opening_balance: 0.0,
            multiplier: 1.0,
            threshold: 0.0,
            addon: 0.0,
            minimum_transfer: 0.0,
            call_times: &horizon,
            release_time: 1.0,
        },
        funding_convention: ConvertibleImFundingConvention::LeftFrozenNominal,
        im_funding_spread: 0.0,
        capital: ConvertibleCapitalRule::ExposureProxy {
            exposure_multiplier: 0.0,
            posted_im_multiplier: 0.0,
            floor: 0.0,
        },
        capital_cost_rate: 0.0,
        ascot_risk_patches: &[],
    };
    let legal_set = ConvertibleCurveQuoteLegalSetV14 {
        config: netting,
        margin_capital: margin,
        original_bindings: Vec::new(),
        face_per_lot: Vec::new(),
        original_signed_lots: Vec::new(),
    };
    let legal_sets = vec![legal_set];
    let nodes = vec![ConvertibleDecisionNodeV14 {
        id: "root".into(),
        parent: None,
        decision_date: as_of,
        scenario_ids: vec!["base".into()],
    }];
    let weights = vec![("base".into(), 1.0)];
    let bucketed = CheckedBucketedVegaCurvatureImModel::new(BucketedVegaCurvatureImSpecV14 {
        parameter_version: "w14".into(),
        factors: vec![BucketedVegaFactorV14 {
            id: "eq-vol".into(),
            risk_class: SimmRiskClass::Equity,
            bucket_id: "eq".into(),
            underlying_id: "eq".into(),
            expiry_days: 365.0,
            underlying_tenor_years: 1.0,
            unit: BucketedVolQuoteUnitV14::DecimalNormal,
            risk_weight: 1.0,
            concentration_group: 0,
        }],
        concentration_thresholds: vec![100.0],
        within_bucket_correlations: vec![vec![vec![1.0]]],
        between_bucket_correlations: vec![vec![1.0]],
        curvature_within_bucket_correlations: vec![vec![vec![1.0]]],
        curvature_between_bucket_correlations: vec![vec![1.0]],
        curvature_convention: BucketedCurvatureConventionV14::VegaMappedProxy,
    })
    .unwrap();
    let request = ConvertibleCurveQuoteUpfrontRequestV14 {
        market: &market,
        legal_sets: &legal_sets,
        decision_nodes: &nodes,
        compression: &[],
        novations: &[],
        hedges: &[],
        limits: &[],
        scenario_weights: &weights,
        bucketed_margin: &bucketed,
        max_evaluations: 1,
    };
    let grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&request, |_| Ok(Vec::new())).unwrap();
    let base = ConvertibleDeskSnapshot::try_from_book_cash(
        as_of,
        ScenarioKind::Normal,
        "quote",
        "quote",
        ccb::Currency::Cny,
        100.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    .unwrap();
    let cross = ConvertibleCrossFactorStressDeskSnapshot {
        market_binding: desk.base_market.clone(),
        snapshot: base,
        spot_block: None,
        compression: None,
        curvature: None,
        compression_hedge: None,
    };
    let risk = ConvertibleCurveQuoteRiskV14 {
        channels: std::array::from_fn(|_| Dual2::from_value(0.0)),
        horizon_times: vec![1.0],
        exposure: vec![Dual2::from_value(0.0)],
        initial_margin: vec![Dual2::from_value(0.0)],
        non_differentiable: false,
    };
    let _scope = ql_ad::TapeScope::guard();
    let x = ql_ad::TapeScope::with_active(|t| t.input(3.0));
    let square = x * x;
    let before = ql_ad::TapeScope::with_active(|t| t.len());

    // A risk report on the same coordinates may use its own exposure horizon.
    let mut independent = risk.clone();
    independent.channels[0] = Dual2::variable(7.5, 0);
    independent.exposure[0] = Dual2::from_value(-2.0);
    let proposal = solve_convertible_curve_quote_upfront_hedge_and_novation_bnb(&grid).unwrap();
    let snapshot = ConvertibleMultiPillarQuoteDeskSnapshot::try_new(
        cross.clone(),
        &market.clone(),
        independent,
        Some(proposal.clone()),
        &grid,
    )
    .unwrap();
    snapshot.validate().unwrap();
    assert_eq!(snapshot.normalized_quote_jacobian(), &[vec![-1.02]]);
    assert_eq!(snapshot.quote_ids(), &["dep"]);
    assert_eq!(snapshot.quote_values(), &[0.02]);

    let reject = |m: &ConvertibleCurveQuotePullbackV14<1>| {
        for selected in [None, Some(proposal.clone())] {
            assert!(
                ConvertibleMultiPillarQuoteDeskSnapshot::try_new(
                    cross.clone(),
                    m,
                    risk.clone(),
                    selected,
                    &grid,
                )
                .is_err()
            );
        }
    };
    let mut changed = market.clone();
    changed.quote_values[0] += 0.01;
    reject(&changed);
    let mut changed = market.clone();
    changed.spec.quote_ids[0] = "other".into();
    reject(&changed);
    let mut changed = market.clone();
    changed.curves.external_quotes[0].d1[0] = 0.5;
    reject(&changed);
    let mut changed = market.clone();
    changed.curves.discount_and_projection[0].discounts[0].d2[0][0] += 0.1;
    reject(&changed);
    let mut changed = market.clone();
    changed.pillar_jets[0].d1[0] += 1.;
    reject(&changed);
    // Corrupt both copies before preparing the grid. Identity alone cannot
    // verify the slope d(1 / (1 + q))/dq = -1 / (1 + q)^2.
    changed.curves.discount_and_projection[0].discounts[0] = changed.pillar_jets[0];
    let stale = ConvertibleCurveQuoteUpfrontRequestV14 {
        market: &changed,
        ..request
    };
    let stale_grid =
        prepare_convertible_curve_quote_upfront_grid_v14(&stale, |_| Ok(Vec::new())).unwrap();
    assert!(stale_grid.bound_quote_jacobian(&changed).is_err());
    let mut bad_risk = risk.clone();
    bad_risk.exposure[0].d2[0][0] = f64::NAN;
    assert!(
        ConvertibleMultiPillarQuoteDeskSnapshot::try_new(
            cross.clone(),
            &market,
            bad_risk,
            None,
            &grid,
        )
        .is_err()
    );
    assert_eq!(before, ql_ad::TapeScope::with_active(|t| t.len()));
    assert_eq!(ql_ad::TapeScope::gradient_from(square).gradient(x), 6.0);

    let mut nondifferentiable_risk = risk.clone();
    nondifferentiable_risk.non_differentiable = true;
    assert_eq!(
        ConvertibleMultiPillarQuoteDeskSnapshot::try_new(
            cross.clone(),
            &market,
            nondifferentiable_risk,
            None,
            &grid,
        ),
        Err("invalid curve quote risk binding")
    );
    let snapshot =
        ConvertibleMultiPillarQuoteDeskSnapshot::try_new(cross, &market, risk, None, &grid)
            .unwrap();
    let mut installed = DeskWorkstation::new();
    installed
        .try_install_convertible_multi_pillar_quote_snapshot(snapshot)
        .unwrap();
    assert!(
        installed
            .convertible_multi_pillar_quote_snapshot()
            .is_some()
    );
    installed.set_scenario(ScenarioKind::RatesPlus50Bp);
    assert!(
        installed
            .convertible_multi_pillar_quote_snapshot()
            .is_none()
    );
}

mod sa_cva_v16_regressions {
    use ql_portfolio::cb_ascot_xva::curve_quote_v14::*;
    use ql_portfolio::*;
    use ql_terminal::{DeskWorkstation, SaCvaQuoteSnapshotV16, ScenarioKind};
    use ql_xva::sa_ccr_capital_v15::RegulatoryProfileV15;
    use ql_xva::*;

    fn spec(desk: &DeskWorkstation) -> SaCvaCollateralBnbSpecV16<2> {
        let as_of = desk.base_market.ref_date;
        let factor = SaCvaFactorV16 {
            factor_id: "equity".into(),
            risk_class: SaCvaRiskClassV16::Equity,
            risk_type: SaCvaRiskTypeV16::Delta,
            unit: SaCvaUnitV16::CashPerRelativeMove,
            component: SaCvaComponentV16::Spot,
            currency: None,
            bucket: 1,
            sector: Some(1),
            quality: None,
            tenor: SaCvaTenorV16::None,
            name_id: None,
            legal_group_id: None,
            index_series: None,
            qualified_index: false,
        };
        let ids = vec!["spot".into(), "vol".into()];
        SaCvaCollateralBnbSpecV16 {
            context: SaCvaCollateralContextV16 {
                as_of,
                scenario_tag: format!("{:?}", desk.scenario),
                reporting_currency: "CNY".into(),
                parameter_version: SA_CVA_PARAMETER_VERSION_V16.into(),
                quotes: ids
                    .iter()
                    .cloned()
                    .zip([100.0, 0.2])
                    .map(|(id, raw_value)| SaCvaQuoteCoordinateV16 {
                        id,
                        raw_value,
                        unit: 1.0,
                        display_bump: 0.01,
                    })
                    .collect(),
                graph: SaCvaScheduledGraphV16 {
                    calibration: ConvertibleCurveQuoteSpecV14 {
                        as_of,
                        currency: ccb::Currency::Cny,
                        curves: vec![],
                        quote_ids: ids,
                        quote_units: vec![1.0; 2],
                        slots: vec![
                            ConvertibleCurveQuoteSlotV14::Spot {
                                equity_id: "spot".into(),
                            },
                            ConvertibleCurveQuoteSlotV14::Volatility {
                                factor_id: "vol".into(),
                                unit: BucketedVolQuoteUnitV14::DecimalLognormal,
                            },
                        ],
                    },
                    bootstrap: ConvertibleCurveBootstrapConfigV14 {
                        coordinate_brackets: vec![],
                        root_coordinate_tolerance: 1e-10,
                        residual_tolerance: 1e-10,
                        max_iterations: 100,
                        max_scaled_condition: 1e10,
                    },
                    curve_currencies: vec![],
                    states: vec![
                        SaCvaStateNodeV16::Quote { coordinate: 0 },
                        SaCvaStateNodeV16::Quote { coordinate: 1 },
                    ],
                },
                sa_cva: SaCvaSpecV16::new("CNY", vec![factor], vec![]),
                legal_sets: vec![SaCvaLegalSetV16 {
                    id: "CSA".into(),
                    counterparty: "bank".into(),
                    own_party: "desk".into(),
                    currency: "CNY".into(),
                    governing_agreement: "ISDA".into(),
                    ccr_risk_weight: 0.0,
                    ba_sector: BaCvaSectorV16::Financial,
                    quality: SaCvaQualityV16::InvestmentGrade,
                    maturity: 2.0,
                    margined: true,
                    mpor_years: 0.04,
                    threshold: 0.0,
                    mta: 0.0,
                    nica: 0.0,
                    collateral_cap: 10000.0,
                }],
                units: vec![SaCvaUnitV16Model {
                    id: "trade".into(),
                    legal_set: "CSA".into(),
                    lots: 1,
                    face: 1000.0,
                    maturity: 2.0,
                    asset_class: SaCcrAssetClass::Fx {
                        pair: "CNY/USD".into(),
                    },
                    is_long: true,
                    option: None,
                    mtm: SaCvaAnalyticValueV16::constant(20.0),
                    accounting_cva: SaCvaAnalyticValueV16::constant(1.0),
                    accounting_dva: SaCvaAnalyticValueV16::constant(0.1),
                    sensitivities: vec![(
                        "equity".into(),
                        SaCvaAnalyticValueV16(vec![SaCvaAnalyticTermV16 {
                            coefficient: 1.0,
                            powers: vec![(0, 1), (1, 2)],
                        }]),
                    )],
                    market_rwa: SaCvaAnalyticValueV16::constant(5.0),
                }],
                hedges: vec![],
                assets: vec![],
                transformation: None,
                novation: None,
                domain: SaCvaDecisionDomainV16::default(),
                economics: SaCvaEconomicsV16 {
                    profile: RegulatoryProfileV15::BaselIII2023,
                    collateral_profile: CollateralProfileV16::BaselIII2023,
                    capital_ratio: 0.08,
                    discounted_hurdle_annuity: 0.3,
                    funding_annuity: 0.01,
                    im_funding_annuity: 0.02,
                    capital_cap: 10000.0,
                    im_cap: 10000.0,
                    im_model: CheckedSensitivityImModel::new(
                        vec![SensitivityImFactor {
                            id: "equity".into(),
                            risk_weight: 0.1,
                            concentration_threshold: None,
                        }],
                        &[vec![1.0]],
                    )
                    .unwrap(),
                    im_version: "sensitivity IM proxy".into(),
                    unallocated_market_rwa: SaCvaAnalyticValueV16::constant(10.0),
                    repriced_curvature: false,
                },
            },
        }
    }
    fn snapshot(s: &SaCvaCollateralBnbSpecV16<2>, desk: &DeskWorkstation) -> SaCvaQuoteSnapshotV16 {
        let p = prepare_sa_cva_collateral_grid_v16(s).unwrap();
        let r = solve_sa_cva_collateral_bnb_v16(&p, 1).unwrap();
        SaCvaQuoteSnapshotV16::from_report(&p, &r, desk.base_market.clone(), desk.scenario).unwrap()
    }

    #[test]
    fn sa_cva_proposals_validate_the_equity_and_heston_market() {
        let desk = DeskWorkstation::new();
        let p = prepare_sa_cva_collateral_grid_v16(&spec(&desk)).unwrap();
        let r = solve_sa_cva_collateral_bnb_v16(&p, 1).unwrap();
        let accepts =
            |market| SaCvaQuoteSnapshotV16::from_report(&p, &r, market, desk.scenario).is_ok();
        let mut market = desk.base_market.clone();
        market.heston_params.v0 = f64::NAN;
        assert!(!accepts(market.clone()));
        market.heston_params.v0 = 0.0;
        market.eq_vol = 0.0;
        market.heston_params.rho = -1.0;
        assert!(accepts(market.clone()));
        market.heston_params.rho = 1.0_f64.next_up();
        assert!(!accepts(market.clone()));
        market.heston_params.rho = 0.0;
        market.eq_spot = 0.0;
        assert!(!accepts(market.clone()));
        market.eq_spot = 100.0;
        market.eq_vol = -0.01;
        assert!(!accepts(market));
    }

    #[test]
    fn owned_output_jets_survive_preparation_and_zero_ccr_kva_conserves() {
        fn requires_static<T: 'static>() {}
        requires_static::<SaCvaQuoteSnapshotV16>();
        let desk = DeskWorkstation::new();
        let s = spec(&desk);
        let snap = snapshot(&s, &desk);
        assert_eq!(snap.outputs().len(), 15);
        assert_eq!(snap.output("ccr_rwa").unwrap().value(), 0.0);
        let kva = snap.output("kva").unwrap().value();
        assert!(kva > 0.0);
        assert_eq!(
            snap.attribution()[0].kva + snap.unallocated_market().kva,
            kva
        );
        let sa = snap.output("sa_cva_capital").unwrap();
        assert_eq!(sa.gradient().len(), 2);
        assert!(sa.hessian()[1][1] > 0.0);
        assert!(snap.output("missing").is_none());
    }
    #[test]
    fn market_only_capital_is_not_assigned_to_a_synthetic_csa() {
        let desk = DeskWorkstation::new();
        let mut s = spec(&desk);
        s.context.legal_sets.clear();
        s.context.units.clear();
        let snap = snapshot(&s, &desk);
        assert!(snap.attribution().is_empty());
        assert_eq!(
            snap.unallocated_market().kva,
            snap.output("kva").unwrap().value()
        );
        assert!(snap.unallocated_market().kva > 0.0);
    }
    #[test]
    fn independent_live_context_replacements_and_escape_invalidate() {
        let desk = DeskWorkstation::new();
        let s = spec(&desk);
        let snap = snapshot(&s, &desk);
        let mut wrapper = desk.with_sa_cva_context_v16(s.context.clone());
        wrapper.install(snap.clone()).unwrap();
        assert!(wrapper.snapshot().is_some());
        let mut contexts = vec![];
        let mut c = s.context.clone();
        c.units[0].face += 1.0;
        contexts.push(c);
        let mut c = s.context.clone();
        c.legal_sets[0].mpor_years += 0.01;
        contexts.push(c);
        let mut c = s.context.clone();
        c.legal_sets[0].governing_agreement.push('x');
        contexts.push(c);
        let mut c = s.context.clone();
        c.quotes[0].raw_value += 1.0;
        contexts.push(c);
        let mut c = s.context.clone();
        c.quotes[0].id.push('x');
        contexts.push(c);
        let mut c = s.context.clone();
        c.economics.collateral_profile = CollateralProfileV16::NfraOrder4_2023;
        contexts.push(c);
        let mut c = s.context.clone();
        c.graph.curve_currencies.push("USD".into());
        contexts.push(c);
        for c in contexts {
            wrapper.replace_context(c);
            assert!(wrapper.snapshot().is_none());
            assert!(wrapper.install(snap.clone()).is_err());
            wrapper.replace_context(s.context.clone());
            wrapper.install(snap.clone()).unwrap();
        }
        wrapper.update_workstation(|inner| inner.npv_history.clear());
        assert!(wrapper.snapshot().is_none());
        let other = DeskWorkstation::new().with_sa_cva_context_v16(s.context);
        assert!(other.snapshot().is_none());
    }
    #[test]
    fn normal_tick_invalidates_v16_without_changing_legacy_behavior() {
        let desk = DeskWorkstation::new();
        let s = spec(&desk);
        let snap = snapshot(&s, &desk);
        let mut wrapper = desk.with_sa_cva_context_v16(s.context);
        wrapper.install(snap).unwrap();
        assert!(wrapper.step_tick().snapshot.is_none());
    }
    #[test]
    fn unchanged_stressed_tick_keeps_owned_proposal() {
        let mut desk = DeskWorkstation::new();
        desk.set_scenario(ScenarioKind::RatesPlus50Bp);
        let mut s = spec(&desk);
        let frame = desk.step_tick();
        let p = prepare_sa_cva_collateral_grid_v16(&s).unwrap();
        let r = solve_sa_cva_collateral_bnb_v16(&p, 1).unwrap();
        let mut market = desk.base_market.clone();
        market.ois_quotes.iter_mut().for_each(|x| *x += 0.005);
        market.fwd_quotes.iter_mut().for_each(|x| *x += 0.005);
        let snap = SaCvaQuoteSnapshotV16::from_report(&p, &r, market, desk.scenario).unwrap();
        let mut wrapper = desk.with_sa_cva_context_v16(s.context.clone());
        wrapper.install(snap).unwrap();
        assert!(wrapper.step_tick().snapshot.is_some());
        assert_eq!(frame.scenario, ScenarioKind::RatesPlus50Bp);
        s.context.scenario_tag = "Normal".into();
        wrapper.replace_context(s.context);
        assert!(wrapper.snapshot().is_none());
    }
}

mod frtb_qccp_v17_regressions {
    use ql_ad::Dual2;
    use ql_portfolio::*;
    use ql_terminal::{
        DeskWorkstation, FRTB_QCCP_OUTPUT_NAMES_V17, FRTB_QCCP_PROOF_SCOPE_V17,
        FrtbQccpAvailabilityV17, FrtbQccpOutputJetV17, FrtbQccpQuoteSnapshotV17,
        FrtbQccpWorkstationFrameV17, FrtbQccpWorkstationV17, ScenarioKind,
    };
    use ql_xva::*;

    fn sample_sbm() -> FrtbSbmSpecV17<f64> {
        FrtbSbmSpecV17 {
            profile: FrtbSbmRegulatoryProfileV17::BaselMar21,
            buckets: vec![
                FrtbSbmBucketV17 {
                    risk_class: FrtbSbmRiskClassV17::Girr,
                    bucket_id: 1,
                    delta_sensitivities: vec![3.0, -1.2],
                    delta_risk_weights: vec![0.017, 0.017],
                    vega_sensitivities: vec![0.9, 0.6],
                    vega_risk_weights: vec![0.25, 0.25],
                    curvature_up_pnl: vec![-0.08, 0.03],
                    curvature_down_pnl: vec![0.05, -0.04],
                    curvature_shock_weights: vec![0.017, 0.017],
                    intra_bucket_corr: vec![1.0, 0.40, 0.40, 1.0],
                },
                FrtbSbmBucketV17 {
                    risk_class: FrtbSbmRiskClassV17::Girr,
                    bucket_id: 2,
                    delta_sensitivities: vec![2.1, -0.7],
                    delta_risk_weights: vec![0.017, 0.017],
                    vega_sensitivities: vec![0.7, 0.5],
                    vega_risk_weights: vec![0.25, 0.25],
                    curvature_up_pnl: vec![-0.06, 0.02],
                    curvature_down_pnl: vec![0.04, -0.03],
                    curvature_shock_weights: vec![0.017, 0.017],
                    intra_bucket_corr: vec![1.0, 0.35, 0.35, 1.0],
                },
                FrtbSbmBucketV17 {
                    risk_class: FrtbSbmRiskClassV17::Equity,
                    bucket_id: 1,
                    delta_sensitivities: vec![1.8, -0.5],
                    delta_risk_weights: vec![0.30, 0.35],
                    vega_sensitivities: vec![0.8, 0.4],
                    vega_risk_weights: vec![0.40, 0.40],
                    curvature_up_pnl: vec![-0.65, 0.15],
                    curvature_down_pnl: vec![0.45, -0.25],
                    curvature_shock_weights: vec![0.30, 0.35],
                    intra_bucket_corr: vec![1.0, 0.25, 0.25, 1.0],
                },
            ],
            inter_bucket_corr: vec![FrtbSbmInterBucketCorrelationV17 {
                risk_class: FrtbSbmRiskClassV17::Girr,
                left_bucket: 1,
                right_bucket: 2,
                rho: 0.35,
            }],
            exotic_residual_notionals: vec![6.0],
            other_residual_notionals: vec![15.0],
        }
    }

    fn build_spec(
        desk: &DeskWorkstation,
        routes: Vec<QccpClearingFrtbRouteV17>,
    ) -> QccpClearingFrtbBnbSpecV17<2> {
        QccpClearingFrtbBnbSpecV17 {
            context: crate::common::sample_cny_frtb_context(desk, FRTB_SBM_QCCP_VERSION_V17),
            sbm: sample_sbm(),
            qccp: crate::common::sample_qccp(),
            axes: QccpClearingFrtbAxesV17 {
                routes,
                books: vec![
                    QccpClearingFrtbBookV17::Trading,
                    QccpClearingFrtbBookV17::Banking,
                ],
                compression_lots: vec![0, 1],
                quote_hedges: vec![vec![0.0, 0.0], vec![0.10, 0.15]],
                client_account_routes: vec![None, Some(1)],
                default_fund_routes: vec![0, 1],
            },
            capital_cap: None,
        }
    }

    #[test]
    fn compile_time_frtb_qccp_v17_api_and_compat_reexports() {
        // Verify clean module names, hidden compatibility aliases, and prelude re-exports.
        let _: [&str; 16] = ql_terminal::frtb_qccp_quote::FRTB_QCCP_OUTPUT_NAMES_V17;
        let _: [&str; 16] = ql_terminal::frtb_qccp_quote_v17::FRTB_QCCP_OUTPUT_NAMES_V17;
        let _: [&str; 16] = ql_terminal::prelude::FRTB_QCCP_OUTPUT_NAMES_V17;
        let _: usize = std::mem::size_of::<
            ql_terminal::curve_quote::ConvertibleMultiPillarQuoteDeskSnapshot,
        >();
        let _: usize = std::mem::size_of::<
            ql_terminal::curve_quote_v14::ConvertibleMultiPillarQuoteDeskSnapshot,
        >();
        let _: usize = std::mem::size_of::<ql_terminal::capital_quote::CapitalQuoteSnapshotV15>();
        let _: usize =
            std::mem::size_of::<ql_terminal::capital_quote_v15::CapitalQuoteSnapshotV15>();
        let _: usize = std::mem::size_of::<ql_terminal::sa_cva_quote::SaCvaQuoteSnapshotV16>();
        let _: usize = std::mem::size_of::<ql_terminal::sa_cva_quote_v16::SaCvaQuoteSnapshotV16>();

        assert_eq!(
            FRTB_QCCP_OUTPUT_NAMES_V17,
            [
                "sbm_delta",
                "sbm_vega",
                "sbm_curvature",
                "sbm_low",
                "sbm_medium",
                "sbm_high",
                "sbm_charge",
                "rrao_exotic",
                "rrao_other",
                "k_ccp",
                "qccp_trade_capital",
                "qccp_df_capital",
                "k_cm",
                "bilateral_capital",
                "qccp_capital",
                "objective",
            ]
        );
        assert!(!FRTB_QCCP_PROOF_SCOPE_V17.is_empty());

        crate::common::assert_frtb_quote_api_signatures! {
            jet = FrtbQccpOutputJetV17;
            snap = FrtbQccpQuoteSnapshotV17;
            err = &'static str;
            frame = FrtbQccpWorkstationFrameV17;
            avail = FrtbQccpAvailabilityV17;
            ws = FrtbQccpWorkstationV17;
            with_ctx = with_frtb_qccp_context_v17;
            prepared = PreparedQccpClearingFrtbBnbV17<2>;
            report = QccpClearingFrtbBnbReportV17<2>;
            context = QccpClearingFrtbContextV17;
            decision = QccpClearingFrtbDecisionV17;
            bound = QccpClearingFrtbBoundV17;
        }
        let _: fn(&FrtbQccpQuoteSnapshotV17) -> &FrtbSbmReportV17<f64> =
            FrtbQccpQuoteSnapshotV17::sbm;
    }

    #[test]
    fn qccp_and_bilateral_snapshots_populate_all_sixteen_jets_and_render_panel() {
        let desk = DeskWorkstation::new();

        // QCCP route winner
        let qccp_spec = build_spec(&desk, vec![QccpClearingFrtbRouteV17::Qccp]);
        let prepared_q = prepare_qccp_clearing_frtb_bnb_v17(&qccp_spec).unwrap();
        let report_q = solve_qccp_clearing_frtb_bnb_v17(&prepared_q, usize::MAX).unwrap();
        let snap_q = FrtbQccpQuoteSnapshotV17::from_report(
            &prepared_q,
            &report_q,
            desk.base_market.clone(),
            desk.scenario,
            FRTB_SBM_QCCP_VERSION_V17,
        )
        .unwrap();
        assert_eq!(snap_q.outputs().len(), 16);
        assert!(snap_q.branch_local_smooth());
        assert!(snap_q.qccp().is_some());
        assert_eq!(snap_q.decision().route, QccpClearingFrtbRouteV17::Qccp);
        assert_eq!(snap_q.parameter_version(), FRTB_SBM_QCCP_VERSION_V17);
        assert_eq!(snap_q.proof_scope(), FRTB_QCCP_PROOF_SCOPE_V17);
        assert!(snap_q.output("missing_id").is_none());

        for (idx, &name) in FRTB_QCCP_OUTPUT_NAMES_V17.iter().enumerate() {
            let jet = snap_q.output(name).expect("named output must exist");
            assert_eq!(jet.id(), name);
            assert_eq!(snap_q.outputs()[idx].id(), name);
            assert!(!jet.unit().is_empty());
            assert!(jet.value().is_finite());
            assert_eq!(jet.gradient().len(), 2);
            assert_eq!(jet.hessian().len(), 2);
            assert!(jet.hessian().iter().all(|r| r.len() == 2));
            assert!((jet.hessian()[0][1] - jet.hessian()[1][0]).abs() <= 1e-12);
            assert_eq!(jet.quote_ids(), &["cny-ois-2y", "csi300-vol"]);
            assert_eq!(jet.parameter_version(), FRTB_SBM_QCCP_VERSION_V17);
            assert_eq!(jet.proof_scope(), FRTB_QCCP_PROOF_SCOPE_V17);
            assert!(jet.branch_local_smooth());
        }
        let sbm_sum = snap_q.output("sbm_delta").unwrap().value()
            + snap_q.output("sbm_vega").unwrap().value()
            + snap_q.output("sbm_curvature").unwrap().value();
        assert!((sbm_sum - snap_q.output("sbm_charge").unwrap().value()).abs() <= 1e-10);
        assert!(snap_q.output("k_ccp").unwrap().value() > 0.0);
        assert!(snap_q.output("qccp_trade_capital").unwrap().value() > 0.0);
        assert!(snap_q.output("qccp_df_capital").unwrap().value() > 0.0);
        assert!(snap_q.output("k_cm").unwrap().value() > 0.0);
        assert!(
            snap_q.output("qccp_capital").unwrap().value()
                > snap_q.output("bilateral_capital").unwrap().value()
        );
        assert!(
            snap_q
                .interval_proof()
                .contains(snap_q.output("objective").unwrap().value())
        );

        let panel_q = snap_q.render_panel();
        for &name in &FRTB_QCCP_OUTPUT_NAMES_V17 {
            assert!(panel_q.contains(name), "panel missing {name}");
        }
        assert!(panel_q.contains("branch-local smooth"));

        // Bilateral route winner: QCCP-specific outputs are finite zero jets
        let bilat_spec = build_spec(&desk, vec![QccpClearingFrtbRouteV17::Bilateral]);
        let prepared_b = prepare_qccp_clearing_frtb_bnb_v17(&bilat_spec).unwrap();
        let report_b = solve_qccp_clearing_frtb_bnb_v17(&prepared_b, usize::MAX).unwrap();
        let snap_b = FrtbQccpQuoteSnapshotV17::from_report(
            &prepared_b,
            &report_b,
            desk.base_market.clone(),
            desk.scenario,
            FRTB_SBM_QCCP_VERSION_V17,
        )
        .unwrap();
        assert_eq!(snap_b.outputs().len(), 16);
        assert!(snap_b.qccp().is_none());
        for zero_name in [
            "k_ccp",
            "qccp_trade_capital",
            "qccp_df_capital",
            "k_cm",
            "qccp_capital",
        ] {
            let jet = snap_b.output(zero_name).unwrap();
            assert_eq!(jet.value(), 0.0);
            assert_eq!(jet.gradient(), &[0.0, 0.0]);
            assert_eq!(jet.hessian(), &[vec![0.0, 0.0], vec![0.0, 0.0]]);
        }
        assert!(snap_b.output("bilateral_capital").unwrap().value() > 0.0);
        assert!(
            snap_b.output("objective").unwrap().value()
                >= snap_b.output("bilateral_capital").unwrap().value()
        );

        // Kinked / non-differentiable SbM sets branch_local_smooth == false
        let mut kink_spec = bilat_spec;
        kink_spec.sbm.exotic_residual_notionals = vec![0.0];
        let prepared_k = prepare_qccp_clearing_frtb_bnb_v17(&kink_spec).unwrap();
        let report_k = solve_qccp_clearing_frtb_bnb_v17(&prepared_k, usize::MAX).unwrap();
        let snap_k = FrtbQccpQuoteSnapshotV17::from_report(
            &prepared_k,
            &report_k,
            desk.base_market.clone(),
            desk.scenario,
            FRTB_SBM_QCCP_VERSION_V17,
        )
        .unwrap();
        assert!(!snap_k.branch_local_smooth());
        assert!(snap_k.outputs().iter().all(|j| !j.branch_local_smooth()));
        assert!(snap_k.render_panel().contains("non-smooth/kinked"));
    }

    #[test]
    fn from_report_rejects_topology_status_context_enclosure_and_jet_corruptions() {
        let desk = DeskWorkstation::new();
        let spec = build_spec(
            &desk,
            vec![
                QccpClearingFrtbRouteV17::Bilateral,
                QccpClearingFrtbRouteV17::Qccp,
            ],
        );
        let prepared = prepare_qccp_clearing_frtb_bnb_v17(&spec).unwrap();
        let valid_report = solve_qccp_clearing_frtb_bnb_v17(&prepared, usize::MAX).unwrap();
        let market = desk.base_market.clone();
        let expect_err = |p: &PreparedQccpClearingFrtbBnbV17<2>,
                          r: &QccpClearingFrtbBnbReportV17<2>| {
            assert!(
                FrtbQccpQuoteSnapshotV17::from_report(
                    p,
                    r,
                    market.clone(),
                    desk.scenario,
                    FRTB_SBM_QCCP_VERSION_V17,
                )
                .is_err()
            );
        };

        let mut stale = valid_report.clone();
        stale.winner.as_mut().unwrap().objective.d2[0][0] += 1.;
        expect_err(&prepared, &stale);
        let mut stale = valid_report.clone();
        stale
            .winner
            .as_mut()
            .unwrap()
            .decision
            .quote_hedge_coordinates[0] += 0.01;
        expect_err(&prepared, &stale);

        // Budget-limited report rejected
        let budget_limited = solve_qccp_clearing_frtb_bnb_v17(&prepared, 1).unwrap();
        assert_eq!(
            budget_limited.status,
            QccpClearingFrtbSearchStatusV17::BudgetLimited
        );
        expect_err(&prepared, &budget_limited);

        // Infeasible grid and mismatched prepared topology digest rejected
        let mut infeasible_spec = spec.clone();
        infeasible_spec.capital_cap = Some(0.0);
        let prepared_inf = prepare_qccp_clearing_frtb_bnb_v17(&infeasible_spec).unwrap();
        let infeasible_report =
            solve_qccp_clearing_frtb_bnb_v17(&prepared_inf, usize::MAX).unwrap();
        expect_err(&prepared_inf, &infeasible_report);
        expect_err(&prepared_inf, &valid_report);

        // Date, scenario, parameter_version, and non-finite market mismatches
        crate::common::assert_context_binding_rejections(
            |m, s, v| FrtbQccpQuoteSnapshotV17::from_report(&prepared, &valid_report, m, s, v),
            &market,
            desk.scenario,
            FRTB_SBM_QCCP_VERSION_V17,
        );

        // Uncertified nodes, missing incumbent enclosure, non-symmetric Hessian, tampered capital
        let mut r = valid_report.clone();
        r.uncertified_nodes = 1;
        expect_err(&prepared, &r);

        let mut r = valid_report.clone();
        r.incumbent_enclosure = None;
        expect_err(&prepared, &r);

        let mut r = valid_report.clone();
        r.winner.as_mut().unwrap().objective.d2[0][1] = 1.25;
        r.winner.as_mut().unwrap().objective.d2[1][0] = -0.75;
        expect_err(&prepared, &r);

        let mut r = valid_report.clone();
        r.winner.as_mut().unwrap().bilateral_capital = Dual2::from_value(999.0);
        expect_err(&prepared, &r);

        // Cleared winner missing qccp_enclosure rejected
        let q_spec = build_spec(&desk, vec![QccpClearingFrtbRouteV17::Qccp]);
        let q_prep = prepare_qccp_clearing_frtb_bnb_v17(&q_spec).unwrap();
        let mut q_rep = solve_qccp_clearing_frtb_bnb_v17(&q_prep, usize::MAX).unwrap();
        q_rep.winner.as_mut().unwrap().qccp_enclosure = None;
        expect_err(&q_prep, &q_rep);
    }

    #[test]
    fn workstation_v17_invalidates_on_both_normal_and_stress_ticks_and_all_mutations() {
        let desk = DeskWorkstation::new();
        let spec = build_spec(
            &desk,
            vec![
                QccpClearingFrtbRouteV17::Bilateral,
                QccpClearingFrtbRouteV17::Qccp,
            ],
        );
        let prepared = prepare_qccp_clearing_frtb_bnb_v17(&spec).unwrap();
        let report = solve_qccp_clearing_frtb_bnb_v17(&prepared, usize::MAX).unwrap();
        let snap = FrtbQccpQuoteSnapshotV17::from_report(
            &prepared,
            &report,
            desk.base_market.clone(),
            desk.scenario,
            FRTB_SBM_QCCP_VERSION_V17,
        )
        .unwrap();

        let mut stress_desk = DeskWorkstation::new();
        stress_desk.set_scenario(ScenarioKind::RatesPlus50Bp);
        let stress_spec = build_spec(&stress_desk, vec![QccpClearingFrtbRouteV17::Qccp]);
        let stress_prep = prepare_qccp_clearing_frtb_bnb_v17(&stress_spec).unwrap();
        let stress_rep = solve_qccp_clearing_frtb_bnb_v17(&stress_prep, usize::MAX).unwrap();
        let stress_snap = FrtbQccpQuoteSnapshotV17::from_report(
            &stress_prep,
            &stress_rep,
            crate::common::rates_plus_50bp_market(&stress_desk),
            stress_desk.scenario,
            FRTB_SBM_QCCP_VERSION_V17,
        )
        .unwrap();

        crate::common::assert_frtb_workstation_invalidation_lifecycle! {
            desk = desk,
            normal_ctx = spec.context,
            normal_snap = snap,
            stress_desk = stress_desk,
            stress_ctx = stress_spec.context,
            stress_snap = stress_snap,
            with_ctx = with_frtb_qccp_context_v17,
            frame = FrtbQccpWorkstationFrameV17,
            avail = FrtbQccpAvailabilityV17,
            unavail_banner = "FRTB/QCCP V17 proposal unavailable",
            proposal_banner = "FRTB/QCCP V17 — proposal only",
        };
    }

    #[test]
    fn version_free_terminal_and_prelude_aliases_work_end_to_end() {
        use ql_terminal::prelude::{
            CapitalQuoteSnapshot as PreludeCapitalQuoteSnapshot,
            CapitalQuoteSnapshotError as PreludeCapitalQuoteSnapshotError,
            FRTB_QCCP_OUTPUT_NAMES as PRELUDE_FRTB_QCCP_OUTPUT_NAMES,
            FrtbQccpQuoteSnapshot as PreludeFrtbQccpQuoteSnapshot,
            FrtbQccpQuoteSnapshotError as PreludeFrtbQccpQuoteSnapshotError,
            FrtbQccpWorkstation as PreludeFrtbQccpWorkstation,
            SaCvaQuoteSnapshot as PreludeSaCvaQuoteSnapshot,
            SaCvaQuoteSnapshotError as PreludeSaCvaQuoteSnapshotError,
            SaCvaWorkstation as PreludeSaCvaWorkstation,
        };
        use ql_terminal::{
            CapitalQuoteSnapshot, CapitalQuoteSnapshotError, FRTB_QCCP_OUTPUT_NAMES,
            FrtbQccpQuoteSnapshot, FrtbQccpQuoteSnapshotError, FrtbQccpWorkstation,
            SaCvaQuoteSnapshot, SaCvaQuoteSnapshotError, SaCvaWorkstation,
        };

        assert_eq!(FRTB_QCCP_OUTPUT_NAMES, FRTB_QCCP_OUTPUT_NAMES_V17);
        assert_eq!(PRELUDE_FRTB_QCCP_OUTPUT_NAMES, FRTB_QCCP_OUTPUT_NAMES);
        let _: CapitalQuoteSnapshotError = "sample error";
        let _: PreludeCapitalQuoteSnapshotError = "sample error";
        let _: SaCvaQuoteSnapshotError = "sample error";
        let _: PreludeSaCvaQuoteSnapshotError = "sample error";
        let _: FrtbQccpQuoteSnapshotError = "sample error";
        let _: PreludeFrtbQccpQuoteSnapshotError = "sample error";
        assert_eq!(
            core::mem::size_of::<CapitalQuoteSnapshot>(),
            core::mem::size_of::<PreludeCapitalQuoteSnapshot>()
        );
        assert_eq!(
            core::mem::size_of::<SaCvaQuoteSnapshot>(),
            core::mem::size_of::<PreludeSaCvaQuoteSnapshot>()
        );
        assert_eq!(
            core::mem::size_of::<SaCvaWorkstation>(),
            core::mem::size_of::<PreludeSaCvaWorkstation>()
        );

        let desk = DeskWorkstation::new();
        let spec = build_spec(&desk, vec![QccpClearingFrtbRoute::Qccp]);
        let prepared = prepare_qccp_clearing_frtb_bnb(&spec).unwrap();
        let report = solve_qccp_clearing_frtb_bnb(&prepared, usize::MAX).unwrap();
        let snap: PreludeFrtbQccpQuoteSnapshot = FrtbQccpQuoteSnapshot::from_report(
            &prepared,
            &report,
            desk.base_market.clone(),
            desk.scenario,
            FRTB_SBM_QCCP_VERSION_V17,
        )
        .unwrap();
        let mut ws: PreludeFrtbQccpWorkstation = desk.with_frtb_qccp_context(spec.context.clone());
        ws.install(snap).unwrap();
        assert_eq!(
            ws.snapshot().unwrap().outputs().len(),
            FRTB_QCCP_OUTPUT_NAMES.len()
        );
        let _: FrtbQccpWorkstation = ws;
    }
}

mod frtb_drc_workstation_regressions {
    use ql_ad::Dual2;
    use ql_portfolio::{
        FRTB_DRC_CLEARING_PROOF_SCOPE, FrtbDrcClearingAxes, FrtbDrcClearingBnbReport,
        FrtbDrcClearingBnbSpec, FrtbDrcClearingBound, FrtbDrcClearingDecision, FrtbDrcHedgeLegSpec,
        FrtbDrcHedgeOverlay, PreparedFrtbDrcClearingBnb, QccpClearingFrtbBook,
        QccpClearingFrtbContext, QccpClearingFrtbRoute, QccpClearingFrtbSearchStatus,
        prepare_frtb_drc_clearing_bnb, solve_frtb_drc_clearing_bnb,
    };
    use ql_terminal::{
        DeskWorkstation, FRTB_DRC_QCCP_OUTPUT_NAMES, FRTB_DRC_QCCP_PROOF_SCOPE,
        FrtbDrcAvailability, FrtbDrcOutputJet, FrtbDrcQuoteSnapshot, FrtbDrcQuoteSnapshotError,
        FrtbDrcWorkstation, FrtbDrcWorkstationFrame, ScenarioKind,
    };
    use ql_xva::{
        FrtbDrcBucket, FrtbDrcCreditQuality, FrtbDrcInstrumentKind, FrtbDrcPosition,
        FrtbDrcRegulatoryProfile, FrtbDrcReport, FrtbDrcSeniority, FrtbDrcSpec, FrtbSbmBucket,
        FrtbSbmInterBucketCorrelation, FrtbSbmRegulatoryProfile, FrtbSbmReport, FrtbSbmRiskClass,
        FrtbSbmSpec,
    };

    const PARAM_VERSION: &str = "mar21-mar22-mar23-cre54";

    fn sample_sbm() -> FrtbSbmSpec<f64> {
        FrtbSbmSpec {
            profile: FrtbSbmRegulatoryProfile::BaselMar21,
            buckets: vec![
                FrtbSbmBucket {
                    risk_class: FrtbSbmRiskClass::Girr,
                    bucket_id: 1,
                    delta_sensitivities: vec![120.0, -45.0],
                    delta_risk_weights: vec![0.015, 0.018],
                    vega_sensitivities: vec![18.0, 9.0],
                    vega_risk_weights: vec![0.25, 0.25],
                    curvature_up_pnl: vec![-1.8, 0.4],
                    curvature_down_pnl: vec![1.1, -0.9],
                    curvature_shock_weights: vec![0.015, 0.018],
                    intra_bucket_corr: vec![1.0, 0.85, 0.85, 1.0],
                },
                FrtbSbmBucket {
                    risk_class: FrtbSbmRiskClass::Girr,
                    bucket_id: 2,
                    delta_sensitivities: vec![65.0],
                    delta_risk_weights: vec![0.020],
                    vega_sensitivities: vec![7.5],
                    vega_risk_weights: vec![0.25],
                    curvature_up_pnl: vec![-0.7],
                    curvature_down_pnl: vec![0.5],
                    curvature_shock_weights: vec![0.020],
                    intra_bucket_corr: vec![1.0],
                },
                FrtbSbmBucket {
                    risk_class: FrtbSbmRiskClass::CsrNonSec,
                    bucket_id: 3,
                    delta_sensitivities: vec![90.0, -30.0],
                    delta_risk_weights: vec![0.030, 0.035],
                    vega_sensitivities: vec![12.0, 6.0],
                    vega_risk_weights: vec![0.30, 0.35],
                    curvature_up_pnl: vec![-0.65, 0.15],
                    curvature_down_pnl: vec![0.45, -0.25],
                    curvature_shock_weights: vec![0.30, 0.35],
                    intra_bucket_corr: vec![1.0, 0.25, 0.25, 1.0],
                },
            ],
            inter_bucket_corr: vec![FrtbSbmInterBucketCorrelation {
                risk_class: FrtbSbmRiskClass::Girr,
                left_bucket: 1,
                right_bucket: 2,
                rho: 0.35,
            }],
            exotic_residual_notionals: vec![6.0],
            other_residual_notionals: vec![15.0],
        }
    }

    fn sample_drc() -> FrtbDrcSpec<f64> {
        FrtbDrcSpec {
            profile: FrtbDrcRegulatoryProfile::BaselMar22,
            positions: vec![
                FrtbDrcPosition {
                    position_id: "cb-corp-senior".into(),
                    obligor_id: "issuer-alpha".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.8,
                    instrument: FrtbDrcInstrumentKind::ConvertibleBond {
                        is_long: true,
                        debt_seniority: FrtbDrcSeniority::SeniorDebt,
                        face_notional: 100.0,
                        dirty_market_value: 145.0,
                        embedded_conversion_option_value: 55.0,
                    },
                },
                FrtbDrcPosition {
                    position_id: "eq-corp-beta".into(),
                    obligor_id: "issuer-beta".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bbb,
                    sovereign_zero_rw_exempt: false,
                    maturity_years: 0.8,
                    instrument: FrtbDrcInstrumentKind::CashEquity {
                        is_long: true,
                        market_value: 40.0,
                        quarter_year_horizon: false,
                    },
                },
            ],
        }
    }

    fn sample_overlays() -> Vec<FrtbDrcHedgeOverlay> {
        vec![
            FrtbDrcHedgeOverlay {
                overlay_id: "unhedged".into(),
                legs: vec![],
                execution_carry_cost: 0.0,
            },
            FrtbDrcHedgeOverlay {
                overlay_id: "junior-eq-put".into(),
                legs: vec![FrtbDrcHedgeLegSpec {
                    leg_id: "eq-prot-alpha".into(),
                    obligor_id: "issuer-alpha".into(),
                    bucket: FrtbDrcBucket::Corporates,
                    credit_quality: FrtbDrcCreditQuality::Bb,
                    sovereign_zero_rw_exempt: false,
                    seniority: FrtbDrcSeniority::Equity,
                    maturity_years: 0.8,
                    protection_notional: 40.0,
                }],
                execution_carry_cost: 0.50,
            },
        ]
    }

    fn build_drc_spec(
        desk: &DeskWorkstation,
        routes: Vec<QccpClearingFrtbRoute>,
    ) -> FrtbDrcClearingBnbSpec<2> {
        FrtbDrcClearingBnbSpec {
            context: crate::common::sample_cny_frtb_context(desk, PARAM_VERSION),
            sbm: sample_sbm(),
            drc: sample_drc(),
            drc_overlays: sample_overlays(),
            qccp: crate::common::sample_qccp(),
            axes: FrtbDrcClearingAxes {
                routes,
                books: vec![QccpClearingFrtbBook::Trading, QccpClearingFrtbBook::Banking],
                compression_lots: vec![0, 1],
                drc_hedge_overlays: vec![0, 1],
                quote_hedges: vec![vec![0.0, 0.0], vec![0.10, 0.15]],
                client_account_routes: vec![None, Some(1)],
                default_fund_routes: vec![0, 1],
            },
            capital_cap: None,
        }
    }

    #[test]
    fn compile_time_frtb_drc_api_and_prelude_reexports() {
        let _: [&str; 20] = ql_terminal::frtb_drc_quote::FRTB_DRC_QCCP_OUTPUT_NAMES;
        let _: [&str; 20] = ql_terminal::FRTB_DRC_QCCP_OUTPUT_NAMES;
        let _: [&str; 20] = ql_terminal::prelude::FRTB_DRC_QCCP_OUTPUT_NAMES;
        let _: &str = ql_terminal::prelude::FRTB_DRC_QCCP_PROOF_SCOPE;
        let _: FrtbDrcQuoteSnapshotError = "sample error";
        let _: ql_terminal::prelude::FrtbDrcQuoteSnapshotError = "sample error";
        assert_eq!(
            std::mem::size_of::<FrtbDrcQuoteSnapshot>(),
            std::mem::size_of::<ql_terminal::prelude::FrtbDrcQuoteSnapshot>(),
        );
        assert_eq!(
            std::mem::size_of::<FrtbDrcWorkstation>(),
            std::mem::size_of::<ql_terminal::prelude::FrtbDrcWorkstation>(),
        );
        assert_eq!(
            std::mem::size_of::<FrtbDrcWorkstationFrame>(),
            std::mem::size_of::<ql_terminal::prelude::FrtbDrcWorkstationFrame>(),
        );
        assert_eq!(
            std::mem::size_of::<FrtbDrcAvailability>(),
            std::mem::size_of::<ql_terminal::prelude::FrtbDrcAvailability>(),
        );
        assert_eq!(
            std::mem::size_of::<FrtbDrcOutputJet>(),
            std::mem::size_of::<ql_terminal::prelude::FrtbDrcOutputJet>(),
        );

        assert_eq!(
            FRTB_DRC_QCCP_OUTPUT_NAMES,
            [
                "sbm_delta",
                "sbm_vega",
                "sbm_curvature",
                "sbm_low",
                "sbm_medium",
                "sbm_high",
                "sbm_charge",
                "rrao_exotic",
                "rrao_other",
                "drc_gross_long_jtd",
                "drc_gross_abs_short_jtd",
                "drc_charge",
                "drc_rwa",
                "market_risk_capital",
                "k_ccp",
                "qccp_trade_capital",
                "qccp_df_capital",
                "k_cm",
                "qccp_capital",
                "objective",
            ]
        );
        assert_eq!(FRTB_DRC_QCCP_PROOF_SCOPE, FRTB_DRC_CLEARING_PROOF_SCOPE);

        crate::common::assert_frtb_quote_api_signatures! {
            jet = FrtbDrcOutputJet;
            snap = FrtbDrcQuoteSnapshot;
            err = FrtbDrcQuoteSnapshotError;
            frame = FrtbDrcWorkstationFrame;
            avail = FrtbDrcAvailability;
            ws = FrtbDrcWorkstation;
            with_ctx = with_frtb_drc_context;
            prepared = PreparedFrtbDrcClearingBnb<2>;
            report = FrtbDrcClearingBnbReport<2>;
            context = QccpClearingFrtbContext;
            decision = FrtbDrcClearingDecision;
            bound = FrtbDrcClearingBound;
        }
        let _: fn(&FrtbDrcQuoteSnapshot) -> &FrtbSbmReport<f64> = FrtbDrcQuoteSnapshot::sbm;
        let _: fn(&FrtbDrcQuoteSnapshot) -> &FrtbDrcReport<f64> = FrtbDrcQuoteSnapshot::drc;
        let _: fn(&FrtbDrcQuoteSnapshot) -> FrtbDrcClearingBound =
            FrtbDrcQuoteSnapshot::market_risk_enclosure;
        let _: fn(&FrtbDrcQuoteSnapshot) -> FrtbDrcClearingBound =
            FrtbDrcQuoteSnapshot::drc_enclosure;
        let _: fn(&FrtbDrcQuoteSnapshot) -> Option<FrtbDrcClearingBound> =
            FrtbDrcQuoteSnapshot::qccp_enclosure;
    }

    #[test]
    fn qccp_and_bilateral_drc_snapshots_populate_all_twenty_jets_identities_kinks_and_panel() {
        let desk = DeskWorkstation::new();

        // 1. QCCP route winner with ConvertibleBond + CashEquity + seniority-ordered overlay
        let qccp_spec = build_drc_spec(&desk, vec![QccpClearingFrtbRoute::Qccp]);
        let prepared_q = prepare_frtb_drc_clearing_bnb(&qccp_spec).unwrap();
        let report_q = solve_frtb_drc_clearing_bnb(&prepared_q, usize::MAX).unwrap();
        let snap_q = FrtbDrcQuoteSnapshot::from_report(
            &prepared_q,
            &report_q,
            desk.base_market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .unwrap();

        assert_eq!(snap_q.outputs().len(), 20);
        assert!(snap_q.branch_local_smooth());
        assert!(snap_q.qccp().is_some());
        let mut stale = report_q.clone();
        stale
            .winner
            .as_mut()
            .unwrap()
            .qccp
            .as_mut()
            .unwrap()
            .k_ccp
            .d1[0] += 1.;
        assert!(
            FrtbDrcQuoteSnapshot::from_report(
                &prepared_q,
                &stale,
                desk.base_market.clone(),
                desk.scenario,
                PARAM_VERSION,
            )
            .is_err()
        );

        assert!(snap_q.qccp_enclosure().is_some());
        assert_eq!(snap_q.decision().route, QccpClearingFrtbRoute::Qccp);
        assert_eq!(snap_q.decision().overlay_id, "junior-eq-put");
        assert_eq!(snap_q.parameter_version(), PARAM_VERSION);
        assert_eq!(snap_q.proof_scope(), FRTB_DRC_QCCP_PROOF_SCOPE);
        assert_eq!(snap_q.drc().positions.len(), 3);
        assert!(snap_q.output("unknown_jet").is_none());

        for (idx, &name) in FRTB_DRC_QCCP_OUTPUT_NAMES.iter().enumerate() {
            let jet = snap_q.output(name).expect("named output must exist");
            assert_eq!(jet.id(), name);
            assert_eq!(snap_q.outputs()[idx].id(), name);
            let expected_unit = match name {
                "drc_gross_long_jtd" | "drc_gross_abs_short_jtd" => "CNY JTD",
                "drc_rwa" => "CNY RWA",
                "objective" => "CNY objective",
                _ => "CNY capital",
            };
            assert_eq!(jet.unit(), expected_unit);
            assert!(jet.value().is_finite());
            assert_eq!(jet.gradient().len(), 2);
            assert_eq!(jet.hessian().len(), 2);
            assert!(jet.hessian().iter().all(|r| r.len() == 2));
            assert!((jet.hessian()[0][1] - jet.hessian()[1][0]).abs() <= 1e-12);
            assert_eq!(jet.quote_ids(), &["cny-ois-2y", "csi300-vol"]);
            assert_eq!(jet.parameter_version(), PARAM_VERSION);
            assert_eq!(jet.proof_scope(), FRTB_DRC_QCCP_PROOF_SCOPE);
            assert!(jet.branch_local_smooth());
        }

        let sbm_charge = snap_q.output("sbm_charge").unwrap().value();
        let rrao_exotic = snap_q.output("rrao_exotic").unwrap().value();
        let rrao_other = snap_q.output("rrao_other").unwrap().value();
        let drc_charge = snap_q.output("drc_charge").unwrap().value();
        let drc_rwa = snap_q.output("drc_rwa").unwrap().value();
        let market_risk_cap = snap_q.output("market_risk_capital").unwrap().value();
        let k_cm = snap_q.output("k_cm").unwrap().value();
        let qccp_cap = snap_q.output("qccp_capital").unwrap().value();
        let obj = snap_q.output("objective").unwrap().value();

        assert!(drc_charge > 0.0);
        assert!((12.5 * drc_charge - drc_rwa).abs() <= 1e-10);
        assert!(
            (sbm_charge + rrao_exotic + rrao_other + drc_charge - market_risk_cap).abs() <= 1e-10
        );
        assert!((market_risk_cap + k_cm - qccp_cap).abs() <= 1e-10);
        assert!(snap_q.interval_proof().contains(obj));
        assert!(snap_q.market_risk_enclosure().contains(market_risk_cap));
        assert!(snap_q.drc_enclosure().contains(drc_charge));
        assert!(snap_q.qccp_enclosure().unwrap().contains(qccp_cap));

        let panel_q = snap_q.render_panel();
        assert!(panel_q.contains("FRTB-SA/DRC/QCCP — proposal only"));
        assert!(panel_q.contains("overlay=junior-eq-put"));
        assert!(panel_q.contains("market_risk_enclosure="));
        assert!(panel_q.contains("drc_enclosure="));
        assert!(panel_q.contains("branch-local smooth"));
        for &name in &FRTB_DRC_QCCP_OUTPUT_NAMES {
            assert!(panel_q.contains(name), "panel missing {name}");
        }

        // 2. Bilateral route winner: all 5 QCCP jets are finite zero jets
        let bilat_spec = build_drc_spec(&desk, vec![QccpClearingFrtbRoute::Bilateral]);
        let prepared_b = prepare_frtb_drc_clearing_bnb(&bilat_spec).unwrap();
        let report_b = solve_frtb_drc_clearing_bnb(&prepared_b, usize::MAX).unwrap();
        let snap_b = FrtbDrcQuoteSnapshot::from_report(
            &prepared_b,
            &report_b,
            desk.base_market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .unwrap();
        assert_eq!(snap_b.outputs().len(), 20);
        assert!(snap_b.qccp().is_none());
        assert!(snap_b.qccp_enclosure().is_none());
        for zero_name in [
            "k_ccp",
            "qccp_trade_capital",
            "qccp_df_capital",
            "k_cm",
            "qccp_capital",
        ] {
            let jet = snap_b.output(zero_name).unwrap();
            assert_eq!(jet.value(), 0.0);
            assert_eq!(jet.gradient(), &[0.0, 0.0]);
            assert_eq!(jet.hessian(), &[vec![0.0, 0.0], vec![0.0, 0.0]]);
        }
        assert!(snap_b.output("market_risk_capital").unwrap().value() > 0.0);
        assert!(
            snap_b.output("objective").unwrap().value()
                >= snap_b.output("market_risk_capital").unwrap().value()
        );

        // 3. DRC kink (MaturityClampBoundary at 1.0Y) sets branch_local_smooth == false
        let mut kink_spec = bilat_spec;
        kink_spec.drc.positions[0].maturity_years = 1.0;
        let prepared_k = prepare_frtb_drc_clearing_bnb(&kink_spec).unwrap();
        let report_k = solve_frtb_drc_clearing_bnb(&prepared_k, usize::MAX).unwrap();
        let snap_k = FrtbDrcQuoteSnapshot::from_report(
            &prepared_k,
            &report_k,
            desk.base_market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .unwrap();
        assert!(!snap_k.sbm().non_differentiable);
        assert!(snap_k.drc().non_differentiable);
        assert!(!snap_k.branch_local_smooth());
        assert!(snap_k.outputs().iter().all(|j| !j.branch_local_smooth()));
        assert!(snap_k.render_panel().contains("non-smooth/kinked"));
    }

    #[test]
    fn from_report_rejects_drc_rwa_market_risk_enclosure_hessian_status_and_context_tampering() {
        let desk = DeskWorkstation::new();
        let spec = build_drc_spec(
            &desk,
            vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
        );
        let prepared = prepare_frtb_drc_clearing_bnb(&spec).unwrap();
        let valid_report = solve_frtb_drc_clearing_bnb(&prepared, usize::MAX).unwrap();
        let market = desk.base_market.clone();
        let expect_err = |p: &PreparedFrtbDrcClearingBnb<2>, r: &FrtbDrcClearingBnbReport<2>| {
            assert!(
                FrtbDrcQuoteSnapshot::from_report(
                    p,
                    r,
                    market.clone(),
                    desk.scenario,
                    PARAM_VERSION,
                )
                .is_err()
            );
        };

        // A finite gradient or symmetric Hessian can be stale even with
        // every scalar aggregation and enclosure unchanged.
        let mut r = valid_report.clone();
        r.winner.as_mut().unwrap().objective.d1[0] += 1.;
        expect_err(&prepared, &r);
        let mut r = valid_report.clone();
        r.winner.as_mut().unwrap().drc.total_rwa.d2[1][1] += 1.;
        expect_err(&prepared, &r);
        let mut r = valid_report.clone();
        r.winner.as_mut().unwrap().sbm.low.total.d2[0][0] += 1.;
        expect_err(&prepared, &r);
        let mut r = valid_report.clone();
        r.winner.as_mut().unwrap().drc.positions[0].maturity_weight = 2.;
        expect_err(&prepared, &r);
        let mut r = valid_report.clone();
        let drc = &mut r.winner.as_mut().unwrap().drc;
        drc.non_differentiable = !drc.non_differentiable;
        expect_err(&prepared, &r);
        let mut r = valid_report.clone();
        let rank = &mut r.winner.as_mut().unwrap().decision.rank;
        *rank = (*rank + 1) % r.full_cardinality;
        expect_err(&prepared, &r);
        let mut r = valid_report.clone();
        r.priced_leaves = 0;
        r.pruned_leaves = r.full_cardinality;
        expect_err(&prepared, &r);

        // Tampered total_rwa (violates 12.5 * total_drc == total_rwa)
        let mut r = valid_report.clone();
        r.winner.as_mut().unwrap().drc.total_rwa = Dual2::from_value(1.0);
        expect_err(&prepared, &r);

        // Tampered market_risk_capital (violates SbM + RRAO + DRC == market_risk_capital)
        let mut r = valid_report.clone();
        r.winner.as_mut().unwrap().market_risk_capital = Dual2::from_value(999_999.0);
        expect_err(&prepared, &r);

        // Tampered drc_enclosure (disjoint enclosure copied from full objective interval_proof)
        let mut r = valid_report.clone();
        let disjoint_bound = r.winner.as_ref().unwrap().interval_proof;
        assert!(
            !disjoint_bound.contains(r.winner.as_ref().unwrap().drc.total_drc.val),
            "objective bound must exclude standalone DRC scalar"
        );
        r.winner.as_mut().unwrap().drc_enclosure = disjoint_bound;
        expect_err(&prepared, &r);

        // Non-symmetric Hessian on DRC jet
        let mut r = valid_report.clone();
        r.winner.as_mut().unwrap().drc.total_drc.d2[0][1] = 1.5;
        r.winner.as_mut().unwrap().drc.total_drc.d2[1][0] = -0.5;
        expect_err(&prepared, &r);

        // Budget-limited report rejected
        let budget_limited = solve_frtb_drc_clearing_bnb(&prepared, 1).unwrap();
        assert_eq!(
            budget_limited.status,
            QccpClearingFrtbSearchStatus::BudgetLimited
        );
        expect_err(&prepared, &budget_limited);

        // Infeasible report & mismatched prepared topology digest rejected
        let mut infeasible_spec = spec.clone();
        infeasible_spec.capital_cap = Some(0.0);
        let prepared_inf = prepare_frtb_drc_clearing_bnb(&infeasible_spec).unwrap();
        let infeasible_report = solve_frtb_drc_clearing_bnb(&prepared_inf, usize::MAX).unwrap();
        assert_eq!(
            infeasible_report.status,
            QccpClearingFrtbSearchStatus::InfeasibleGrid
        );
        expect_err(&prepared_inf, &infeasible_report);
        expect_err(&prepared_inf, &valid_report);

        // Mismatched date, scenario, parameter_version, and non-finite market
        crate::common::assert_context_binding_rejections(
            |m, s, v| FrtbDrcQuoteSnapshot::from_report(&prepared, &valid_report, m, s, v),
            &market,
            desk.scenario,
            PARAM_VERSION,
        );
    }

    #[test]
    fn frtb_drc_workstation_invalidates_on_normal_and_stress_ticks_and_all_mutations() {
        let desk = DeskWorkstation::new();
        let spec = build_drc_spec(
            &desk,
            vec![
                QccpClearingFrtbRoute::Bilateral,
                QccpClearingFrtbRoute::Qccp,
            ],
        );
        let prepared = prepare_frtb_drc_clearing_bnb(&spec).unwrap();
        let report = solve_frtb_drc_clearing_bnb(&prepared, usize::MAX).unwrap();
        let snap = FrtbDrcQuoteSnapshot::from_report(
            &prepared,
            &report,
            desk.base_market.clone(),
            desk.scenario,
            PARAM_VERSION,
        )
        .unwrap();

        let mut stress_desk = DeskWorkstation::new();
        stress_desk.set_scenario(ScenarioKind::RatesPlus50Bp);
        let stress_spec = build_drc_spec(&stress_desk, vec![QccpClearingFrtbRoute::Qccp]);
        let stress_prep = prepare_frtb_drc_clearing_bnb(&stress_spec).unwrap();
        let stress_rep = solve_frtb_drc_clearing_bnb(&stress_prep, usize::MAX).unwrap();
        let stress_snap = FrtbDrcQuoteSnapshot::from_report(
            &stress_prep,
            &stress_rep,
            crate::common::rates_plus_50bp_market(&stress_desk),
            stress_desk.scenario,
            PARAM_VERSION,
        )
        .unwrap();

        crate::common::assert_frtb_workstation_invalidation_lifecycle! {
            desk = desk,
            normal_ctx = spec.context,
            normal_snap = snap,
            stress_desk = stress_desk,
            stress_ctx = stress_spec.context,
            stress_snap = stress_snap,
            with_ctx = with_frtb_drc_context,
            frame = FrtbDrcWorkstationFrame,
            avail = FrtbDrcAvailability,
            unavail_banner = "FRTB-SA/DRC/QCCP proposal unavailable (not installed or invalidated)",
            proposal_banner = "FRTB-SA/DRC/QCCP — proposal only",
        };
    }

    #[test]
    fn step_tick_handles_edge_case_base_market_quotes_without_panicking() {
        let mut ws_spot = DeskWorkstation::new();
        ws_spot.base_market.eq_spot = 0.0;
        let f_spot = ws_spot.step_tick();
        assert!(f_spot.total_npv.is_finite());

        let mut ws_inf = DeskWorkstation::new();
        ws_inf.base_market.inflation_quotes = vec![("1Y".into(), -1.5)];
        let f_inf = ws_inf.step_tick();
        assert!(f_inf.total_npv.is_finite());

        let mut ws_nan = DeskWorkstation::new();
        ws_nan.base_market.ois_quotes[0] = f64::NAN;
        ws_nan.base_market.fwd_quotes[1] = f64::INFINITY;
        ws_nan.base_market.eq_vol = f64::NAN;
        let f_nan = ws_nan.step_tick();
        assert!(f_nan.total_npv.is_finite());

        for ois in [[-0.04; 3], [-0.005; 3], [0.0; 3], [0.50; 3]] {
            let mut ws_ois = DeskWorkstation::new();
            ws_ois.base_market.ois_quotes = ois;
            let f_ois = ws_ois.step_tick();
            assert!(
                f_ois.total_npv.is_finite(),
                "non-finite NPV for ois_quotes={ois:?}"
            );
        }

        for vol in [3.50_f64, 5.0] {
            let mut ws_vol = DeskWorkstation::new();
            ws_vol.base_market.eq_vol = vol;
            let f_vol = ws_vol.step_tick();
            assert!(
                f_vol.total_npv.is_finite(),
                "non-finite NPV for eq_vol={vol}"
            );
        }

        let mut ws_high_spot = DeskWorkstation::new();
        ws_high_spot.base_market.eq_spot = 1e12;
        let f_high_spot = ws_high_spot.step_tick();
        assert!(f_high_spot.total_npv.is_finite());
    }
}
