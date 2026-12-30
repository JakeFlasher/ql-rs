use ql_terminal::prelude::{CgXvaConfig, InstitutionalOreaDesk};
use ql_terminal::{
    DeskKind, DeskWorkstation, ScenarioKind, TabId, parse_scenario_cli_arg,
    parse_terminal_cli_args, render_desk_frame,
};
use std::process::Command;

#[test]
fn tabs_17_and_18_respond_dynamically_across_all_scenarios() {
    let mut ws = DeskWorkstation::new();
    let scenarios = [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ];

    let mut tab17 = Vec::with_capacity(scenarios.len());
    let mut tab18 = Vec::with_capacity(scenarios.len());

    for scenario in scenarios {
        ws.set_scenario(scenario);
        let frame = ws.step_tick();
        let m17 = frame
            .tab_live_metric(TabId::AmericanHybrid)
            .expect("Tab 17 metric populated");
        let m18 = frame
            .tab_live_metric(TabId::BlRiskParity)
            .expect("Tab 18 metric populated");

        assert!(
            m17.is_finite() && m17 > 0.0,
            "Tab 17 must be finite positive in {scenario:?}, got {m17}"
        );
        assert!(
            m18.is_finite() && m18 > 0.0,
            "Tab 18 must be finite positive in {scenario:?}, got {m18}"
        );
        assert!(
            (m18 - 0.5).abs() > 0.05,
            "Tab 18 must not be tautological 0.5000 in {scenario:?}, got {m18}"
        );
        tab17.push(m17);
        tab18.push(m18);
    }

    // Normal vs VolSpike (EquityCrashMinus15Pct): spot drops 15% and vol rises sqrt(1.5)x.
    assert!(
        (tab17[0] - tab17[2]).abs() > 1.0,
        "Tab 17 must vary materially between Normal ({}) and VolSpike ({})",
        tab17[0],
        tab17[2]
    );
    assert!(
        tab18[2] > tab18[0] + 0.01,
        "Tab 18 ERC volatility must rise under VolSpike ({}) vs Normal ({})",
        tab18[2],
        tab18[0]
    );

    // Every pair of scenarios must produce distinct values on both Tab 17 and Tab 18.
    for i in 0..scenarios.len() {
        for j in (i + 1)..scenarios.len() {
            assert!(
                (tab17[i] - tab17[j]).abs() > 1e-4,
                "Tab 17 did not distinguish {:?} ({}) and {:?} ({})",
                scenarios[i],
                tab17[i],
                scenarios[j],
                tab17[j]
            );
            assert!(
                (tab18[i] - tab18[j]).abs() > 1e-4,
                "Tab 18 did not distinguish {:?} ({}) and {:?} ({})",
                scenarios[i],
                tab18[i],
                scenarios[j],
                tab18[j]
            );
        }
    }
}

#[test]
fn cli_parser_supports_desk_and_scenario_selectors_with_backward_compat() {
    let all_desks = [
        ("orea", DeskKind::Orea),
        ("dim-tarf", DeskKind::DimTarf),
        ("cam-simm", DeskKind::CamSimm),
        ("sota-cross-asset", DeskKind::SotaCrossAsset),
        ("xva-quote", DeskKind::XvaQuote),
        ("frtb-qccp", DeskKind::FrtbQccp),
        ("frtb-drc", DeskKind::FrtbDrc),
        ("frtb-ctp-ima", DeskKind::FrtbCtpIma),
        ("sa-cva", DeskKind::SaCva),
        ("sprint5-frontier", DeskKind::Sprint5Frontier),
    ];
    assert_eq!(DeskKind::ALL.len(), 10);
    assert_eq!(all_desks.len(), DeskKind::ALL.len());
    for (token, expected) in all_desks {
        let cli =
            parse_terminal_cli_args(["--desk".to_owned(), token.to_owned(), "--plain".to_owned()])
                .unwrap()
                .unwrap();
        assert_eq!(cli.desk, Some(expected));
        assert!(cli.plain);
        assert_eq!(cli.scenario, None);
    }

    let all_scenarios = [
        ("normal", ScenarioKind::Normal),
        ("vol-spike", ScenarioKind::EquityCrashMinus15Pct),
        ("curve-inversion", ScenarioKind::CurveInversion),
        ("rates-plus-50bp", ScenarioKind::RatesPlus50Bp),
        ("credit-blowout", ScenarioKind::CreditWideningPlus100Bp),
        ("stagflation", ScenarioKind::StagflationPlus150Bp),
    ];
    for (token, expected) in all_scenarios {
        assert_eq!(parse_scenario_cli_arg(token).unwrap(), expected);
        let cli = parse_terminal_cli_args([
            "--dump-frame".to_owned(),
            "--scenario".to_owned(),
            token.to_owned(),
        ])
        .unwrap()
        .unwrap();
        assert!(cli.dump_frame);
        assert_eq!(cli.scenario, Some(expected));
        assert_eq!(cli.desk, None);
    }

    for bad in [
        vec!["--desk"],
        vec!["--desk", "nonexistent"],
        vec!["--scenario"],
        vec!["--scenario", "nonexistent"],
    ] {
        let owned: Vec<String> = bad.into_iter().map(str::to_owned).collect();
        assert!(parse_terminal_cli_args(owned).is_err());
    }
}

fn contains_nonfinite_token(text: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-' && c != '+')
        .any(|tok| {
            let t = tok.trim_start_matches(['+', '-']);
            t.eq_ignore_ascii_case("nan")
                || t.eq_ignore_ascii_case("inf")
                || t.eq_ignore_ascii_case("infinity")
        })
}

#[test]
fn every_specialized_desk_renders_nonempty_finite_plain_ascii_frame() {
    for desk in DeskKind::ALL {
        let frame = render_desk_frame(desk, ScenarioKind::Normal, true)
            .unwrap_or_else(|e| panic!("desk {} failed to render: {e}", desk.as_str()));
        assert!(
            !frame.trim().is_empty(),
            "desk {} rendered empty frame",
            desk.as_str()
        );
        if desk != DeskKind::XvaQuote {
            assert!(
                frame.is_ascii(),
                "desk {} plain frame must be strictly ASCII:\n{frame}",
                desk.as_str()
            );
        }
        assert!(
            !frame.contains('\x1b'),
            "desk {} plain frame must not contain ANSI escapes",
            desk.as_str()
        );
        assert!(
            !frame.contains("NaN") && !contains_nonfinite_token(&frame),
            "desk {} frame contains NaN or inf:\n{frame}",
            desk.as_str()
        );
    }

    // Verify scenario selection visibly changes rendered desk output.
    let normal_orea = render_desk_frame(DeskKind::Orea, ScenarioKind::Normal, true).unwrap();
    let stress_orea =
        render_desk_frame(DeskKind::Orea, ScenarioKind::CreditWideningPlus100Bp, true).unwrap();
    assert!(normal_orea.contains("SCENARIO: NORMAL"));
    assert!(stress_orea.contains("SCENARIO: CREDIT +100BP"));
    assert_ne!(normal_orea, stress_orea);
}

#[test]
fn orea_desk_simd_cg_xva_has_bounded_constant_chunk_tape_ops() {
    let mut desk_small =
        InstitutionalOreaDesk::new().with_cg_config(CgXvaConfig::default().with_paths(16));
    let mut desk_large =
        InstitutionalOreaDesk::new().with_cg_config(CgXvaConfig::default().with_paths(64));
    let snap_small = desk_small.evaluate().unwrap();
    let snap_large = desk_large.evaluate().unwrap();
    // 8-lane SIMD prefix-checkpointed CG-XVA keeps peak tape ops independent of path count.
    assert!(snap_small.cg_xva_report().tape_ops > 0);
    assert_eq!(
        snap_small.cg_xva_report().tape_ops,
        snap_large.cg_xva_report().tape_ops,
        "SIMD prefix-checkpointed peak tape ops should be O(1-chunk), independent of path count"
    );
}

#[test]
fn standalone_desks_respect_frame_count_and_plain_output() {
    let bin = env!("CARGO_BIN_EXE_ql-terminal");
    for (count, expected) in [("0", 0), ("2", 2)] {
        let output = Command::new(bin)
            .args(["--plain", "--desk", "FRTB-QCCP", "--frames", count])
            .output()
            .unwrap();
        assert!(output.status.success());
        let frames = String::from_utf8(output.stdout).unwrap();
        assert_eq!(frames.matches("SCENARIO: NORMAL").count(), expected);
        assert!(!frames.contains('\x1b'));
        assert_eq!(frames.is_empty(), expected == 0);
    }

    let snapshot = Command::new(bin)
        .args(["--plain", "--desk", "FRTB-QCCP", "--snapshot"])
        .output()
        .unwrap();
    assert!(snapshot.status.success());
    let snap_frames = String::from_utf8(snapshot.stdout).unwrap();
    assert_eq!(snap_frames.matches("SCENARIO:").count(), 6);
    for scenario in [
        ScenarioKind::Normal,
        ScenarioKind::RatesPlus50Bp,
        ScenarioKind::CurveInversion,
        ScenarioKind::EquityCrashMinus15Pct,
        ScenarioKind::CreditWideningPlus100Bp,
        ScenarioKind::StagflationPlus150Bp,
    ] {
        assert_eq!(
            snap_frames
                .matches(&format!("SCENARIO: {}", scenario.label()))
                .count(),
            1
        );
    }

    let bad = Command::new(bin).args(["--unknown-flag"]).output().unwrap();
    assert_eq!(bad.status.code(), Some(2));
}

#[cfg(unix)]
#[test]
fn cli_reports_non_unicode_arguments() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

    let bin = env!("CARGO_BIN_EXE_ql-terminal");
    let bad = Command::new(bin)
        .arg("--desk")
        .arg(OsStr::from_bytes(b"\xff"))
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("Usage:"));
}

#[test]
fn cli_handles_closed_help_output() {
    let bin = env!("CARGO_BIN_EXE_ql-terminal");
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let closed = Command::new(bin)
        .arg("--help")
        .stdout(writer)
        .output()
        .unwrap();
    assert!(closed.status.success(), "{closed:?}");
    assert!(closed.stderr.is_empty());
}

#[test]
fn binary_supports_desk_and_scenario_flags_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_ql-terminal");

    let out_ws = Command::new(bin)
        .args(["--dump-frame", "--plain", "--scenario", "vol-spike"])
        .output()
        .expect("run ql-terminal with --scenario vol-spike");
    assert!(
        out_ws.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_ws.stderr)
    );
    let stdout_ws = String::from_utf8(out_ws.stdout).expect("utf8 stdout");
    assert!(stdout_ws.contains("EQUITY -15%"));
    assert!(!stdout_ws.contains("NaN"));

    let out_desk = Command::new(bin)
        .args(["--desk", "orea", "--plain", "--scenario", "credit-blowout"])
        .output()
        .expect("run ql-terminal with --desk orea --scenario credit-blowout");
    assert!(
        out_desk.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out_desk.stderr)
    );
    let stdout_desk = String::from_utf8(out_desk.stdout).expect("utf8 stdout");
    assert!(stdout_desk.contains("INSTITUTIONAL OREA DESK"));
    assert!(stdout_desk.contains("SCENARIO: CREDIT +100BP"));
    assert!(stdout_desk.is_ascii());
    assert!(!stdout_desk.contains("NaN") && !stdout_desk.contains("inf"));
}

#[test]
fn overnight_futures_track_the_rate_twist_at_each_maturity_boundary() {
    use ql_curves::{FixingPolicy, IndexFixings, RateIndex};
    use ql_instruments::{
        DatedOvernightFuture, DatedOvernightFutureRateHelper, OvernightFutureConvexity,
        SofrFutureTenor,
    };
    use ql_portfolio::MultiCurveInstrument;
    use ql_time::{DayCounter, Frequency};
    use std::sync::Arc;

    let future = DatedOvernightFuture::sofr(2030, 6, SofrFutureTenor::Quarterly).unwrap();
    let end = future.maturity_date();
    let index = Arc::new(RateIndex::sofr());
    // The scenario uses ACT/365F to maturity, independent of ACT/360 coupon accrual.
    for (days, shift) in [(456, 0.01), (457, 0.004), (912, 0.004), (913, -0.0025)] {
        let start = end.add_days(-days);
        let helper = DatedOvernightFutureRateHelper::try_with_policy(
            future.clone(),
            start,
            Arc::new(IndexFixings::empty(&index)),
            FixingPolicy::default(),
            DayCounter::Act365Fixed,
            95.25,
            OvernightFutureConvexity::Constant(0.),
        )
        .unwrap();
        let mut desk = InstitutionalOreaDesk::with_scenario(ScenarioKind::CurveInversion);
        let market = desk.base_market_mut();
        market.ref_date = start;
        let usd = &mut market.curve_groups[0];
        usd.instruments[0] = MultiCurveInstrument::OisSwap {
            curve_idx: 0,
            start,
            end,
            frequency: Frequency::Annual,
            day_counter: DayCounter::Act360,
        };
        usd.instruments[1] = MultiCurveInstrument::OvernightFuture {
            curve_idx: 0,
            helper,
        };
        usd.quotes[..2].copy_from_slice(&[0.0475, 95.25]);
        let check = |market: ql_portfolio::MultiCurveMarketSnapshot, bump| {
            let quotes = &market.curve_groups[0].quotes;
            assert_eq!(quotes[0], 0.0475 + bump);
            assert_eq!(quotes[1], 95.25 - 100. * bump);
        };
        check(desk.scenario_market(), shift);
        desk.set_scenario(ScenarioKind::RatesPlus50Bp);
        check(desk.scenario_market(), 0.005);
    }
}

#[test]
fn curve_inversion_vol_spike_active_ois_curves_and_ois_1y_label_regressions() {
    // 1. CurveInversion applies an authentic inversion twist (+100bp 1Y / +40bp 2Y / -25bp 5Y),
    // distinct from RatesPlus50Bp.
    let mut ws = DeskWorkstation::new();
    let base_ois = ws.base_market.ois_quotes;
    let base_fwd = ws.base_market.fwd_quotes;
    ws.set_scenario(ScenarioKind::CurveInversion);
    let inv_frame = ws.step_tick();
    assert_eq!(inv_frame.scenario, ScenarioKind::CurveInversion);
    assert!((inv_frame.market().ois_quotes[0] - (base_ois[0] + 0.0100)).abs() < 1e-12);
    assert!((inv_frame.market().ois_quotes[1] - (base_ois[1] + 0.0040)).abs() < 1e-12);
    assert!((inv_frame.market().ois_quotes[2] - (base_ois[2] - 0.0025)).abs() < 1e-12);
    assert!((inv_frame.market().fwd_quotes[0] - (base_fwd[0] + 0.0100)).abs() < 1e-12);
    assert!((inv_frame.market().fwd_quotes[1] - (base_fwd[1] + 0.0040)).abs() < 1e-12);
    assert!((inv_frame.market().fwd_quotes[2] - (base_fwd[2] - 0.0025)).abs() < 1e-12);
    assert!(inv_frame.market().ois_quotes[0] > inv_frame.market().ois_quotes[1]);
    assert!(inv_frame.market().ois_quotes[1] > inv_frame.market().ois_quotes[2]);

    ws.set_scenario(ScenarioKind::RatesPlus50Bp);
    let parallel_frame = ws.step_tick();
    assert_ne!(
        inv_frame.market().ois_quotes,
        parallel_frame.market().ois_quotes
    );
    assert!((inv_frame.total_npv - parallel_frame.total_npv).abs() > 1.0);

    // Every standalone desk renders a finite, non-empty frame under CurveInversion.
    for desk in DeskKind::ALL {
        let rendered = render_desk_frame(desk, ScenarioKind::CurveInversion, true)
            .unwrap_or_else(|e| panic!("desk {} failed under CurveInversion: {e}", desk.as_str()));
        assert!(!rendered.trim().is_empty());
        assert!(!contains_nonfinite_token(&rendered));
    }

    // 2. --scenario vol-spike (EquityCrashMinus15Pct) scales eq_vol by sqrt(1.5) consistently with v0 *= 1.5.
    let mut vol_ws = DeskWorkstation::new();
    let base_eq_vol = vol_ws.base_market.eq_vol;
    let base_v0 = vol_ws.base_market.heston_params.v0;
    vol_ws.set_scenario(ScenarioKind::EquityCrashMinus15Pct);
    let vol_frame = vol_ws.step_tick();
    assert!((vol_frame.market().heston_params.v0 - base_v0 * 1.5).abs() < 1e-12);
    assert!((vol_frame.market().eq_vol - base_eq_vol * 1.5_f64.sqrt()).abs() < 1e-12);

    // 3. credit_metrics and inflation_metrics respond to the active bootstrapped OIS discount curve
    // (no longer hardcoded to flat 2%).
    let mut ois_ws = DeskWorkstation::new();
    let f_low = ois_ws.step_tick();
    ois_ws.base_market.ois_quotes = [0.06, 0.065, 0.07];
    let f_high = ois_ws.step_tick();
    assert!(
        (f_low.credit_cs01_buckets[3].1 - f_high.credit_cs01_buckets[3].1).abs() > 1.0,
        "5Y credit CS01 should depend on active OIS discount curve (low={}, high={})",
        f_low.credit_cs01_buckets[3].1,
        f_high.credit_cs01_buckets[3].1
    );
    assert!(
        (f_low.inflation_par_delta_sum - f_high.inflation_par_delta_sum).abs() > 1e-2,
        "inflation delta should depend on active OIS discount curve"
    );

    // Extreme inflation quote triggers fallback/clamped quotes and records a warning in portfolio_warning.
    let mut fb_ws = DeskWorkstation::new();
    fb_ws.base_market.inflation_quotes = vec![("CPI".into(), 5.0)];
    let fb_frame = fb_ws.step_tick();
    assert_eq!(
        fb_frame.portfolio_warning,
        Some("Fallback market quotes used"),
        "expected fallback quote warning in portfolio_warning"
    );

    // 4. cli_frtb_context labels market.ois_quotes[0] (1Y tenor) as "ois-1y", not "ois-2y".
    let ctx = ql_terminal::cli_frtb_context(
        inv_frame.market(),
        ScenarioKind::CurveInversion,
        "CNY",
        "v17.0",
    );
    assert_eq!(ctx.quotes[0].id, "ois-1y");
    assert_eq!(
        ctx.quotes[0].raw_value.to_bits(),
        inv_frame.market().ois_quotes[0].to_bits()
    );
    assert_eq!(ctx.quotes[1].id, "eq-vol");
}
