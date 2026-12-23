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
        ("xva-quote", DeskKind::XvaQuote),
        ("frtb-qccp", DeskKind::FrtbQccp),
        ("frtb-drc", DeskKind::FrtbDrc),
        ("frtb-ctp-ima", DeskKind::FrtbCtpIma),
        ("sa-cva", DeskKind::SaCva),
    ];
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
        ("curve-inversion", ScenarioKind::RatesPlus50Bp),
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
