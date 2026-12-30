use ql_ad::Dual;
use ql_benches::ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_workloads;

#[test]
fn benchmark_cli_keeps_report_writes_explicit_and_checks_scale() {
    let parse = |args: &[&str]| {
        ql_benches::parse_benchmark_cli_args(args.iter().map(|arg| arg.to_string()))
    };
    let default = parse(&[]).unwrap().unwrap();
    assert_eq!(
        (default.scale, default.write_report, default.extended),
        (5, false, false)
    );
    let custom = parse(&["--scale", "2", "--write-report"]).unwrap().unwrap();
    assert_eq!(
        (custom.scale, custom.write_report, custom.extended),
        (2, true, false)
    );
    let extended = parse(&["--extended", "--scale", "1"]).unwrap().unwrap();
    assert_eq!(
        (extended.scale, extended.write_report, extended.extended),
        (1, false, true)
    );
    assert_eq!(ql_benches::extended_parity_suite_registry().len(), 36);
    assert_eq!(parse(&["--help"]).unwrap(), None);
    for args in [
        &["--scale"][..],
        &["--scale", "0"],
        &["--scale", "-1"],
        &["--write"],
        &["--extended", "--write-report"],
        &["--write-report", "--extended"],
    ] {
        assert!(parse(args).is_err());
    }
    assert!(parse(&["--scale", &usize::MAX.to_string()]).is_err());
}

#[test]
fn cli_closed_output_preserves_exit_status() {
    let program = env!("CARGO_BIN_EXE_ql-benches");
    for (flag, code) in [("--help", 0), ("--unknown", 2)] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let status = std::process::Command::new(program)
            .arg(flag)
            .stdout(writer.try_clone().unwrap())
            .stderr(writer)
            .status()
            .unwrap();
        assert_eq!(status.code(), Some(code));
    }
}

#[cfg(unix)]
#[test]
fn cli_rejects_non_unicode_scale_as_a_parse_error() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt};
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_ql-benches"))
        .arg("--scale")
        .arg(OsStr::from_bytes(b"\xff"))
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Usage:"));
}

#[test]
fn cross_domain_workload_has_live_forward_partials() {
    let x = [
        Dual::<4>::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    let output = ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_workloads(x);
    assert!(output.val.is_finite());
    assert!(output.d.iter().all(|derivative| derivative.is_finite()));
    assert!(output.d.iter().any(|derivative| derivative.abs() > 1e-9));
}

fn example_comparison() -> ql_benches::ComparisonRow {
    ql_benches::run_comparison(
        "example",
        "Numerical comparison",
        ql_benches::BenchConfig {
            warmup_iters: 0,
            samples: 1,
            iters_per_sample: 1,
        },
        0.25,
        || 2.0,
        || 2.25,
    )
}

#[test]
fn report_writer_uses_the_supplied_path_and_returns_io_errors() {
    use ql_benches::{format_benchmark_report, write_benchmark_report};
    let mut rows = [example_comparison()];
    let directory =
        std::env::temp_dir().join(format!("ql-benchmark-report-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("report.md");
    write_benchmark_report(&path, &rows).unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        format_benchmark_report(&rows).unwrap()
    );
    assert!(write_benchmark_report(&directory, &rows).is_err());
    rows[0].parity_ok = false;
    assert!(format_benchmark_report(&rows).is_err());
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn report_uses_the_central_pair_and_checks_both_parity_fields() {
    use ql_benches::{ComparisonRow, format_benchmark_report};
    let mut row = ComparisonRow {
        baseline_median_ns: 30.0,
        sota_median_ns: 10.0,
        speedup: 3.0,
        ..example_comparison()
    };
    let slower = ComparisonRow {
        baseline_median_ns: 10.0,
        speedup: 1.0,
        ..row.clone()
    };
    let report = format_benchmark_report(&[row.clone(), slower]).unwrap();
    assert!(report.contains("median **2.00x**, mean **2.00x**"));
    assert!(!report.contains("--scale 5"));
    let large = ComparisonRow {
        speedup: f64::MAX,
        ..row.clone()
    };
    let report = format_benchmark_report(&[large.clone(), large]).unwrap();
    assert!(!report.contains("inf"));
    for bad in [f64::NAN, f64::INFINITY, -0.5, 0.251] {
        row.max_abs_diff = bad;
        assert!(format_benchmark_report(std::slice::from_ref(&row)).is_err());
        row.max_abs_diff = row.parity_tol;
        row.parity_diff = bad;
        assert!(format_benchmark_report(std::slice::from_ref(&row)).is_err());
        row.parity_diff = row.parity_tol;
    }
    row.speedup = f64::INFINITY;
    assert!(format_benchmark_report(&[row]).is_err());
}

#[test]
fn repeatability_checks_keep_timings_and_parity_but_do_not_affect_speedups() {
    use ql_benches::{ComparisonRow, format_benchmark_report};
    let mut repeat = ComparisonRow {
        id: "synthetic_repeatability_check",
        description: "Repeatability only · Synthetic determinism fixture",
        baseline_median_ns: 420.0,
        baseline_iqr_ns: 4.0,
        sota_median_ns: 10.0,
        sota_iqr_ns: 1.0,
        speedup: 42.0,
        max_abs_diff: 0.0,
        parity_diff: 0.0,
        parity_ok: true,
        parity_tol: 1e-12,
        category: "synthetic".to_string(),
    };
    let report = format_benchmark_report(std::slice::from_ref(&repeat)).unwrap();
    assert!(report.contains("Repeatability only"));
    assert!(report.contains("420.00 (IQR") && report.contains("10.00 (IQR"));
    assert!(report.contains("| — |") && report.contains("No distinct implementations"));

    let mut comparison = example_comparison();
    comparison.speedup = 1.5;
    let mixed = format_benchmark_report(&[repeat.clone(), comparison]).unwrap();
    assert!(mixed.contains("median **1.50x**, mean **1.50x**"));
    assert!(!mixed.contains("42.00x"));
    repeat.parity_ok = false;
    assert!(format_benchmark_report(&[repeat]).is_err());
}

#[test]
fn ascot_bridge_uses_resolved_cashflows_without_unsupported_flattening() {
    let (contract, market) = ql_benches::ccb_afv_benchmark_inputs();
    let spec = &contract.spec.spec;
    assert!(!spec.final_coupon_included_in_redemption);
    assert!(spec.issuer_calls.is_empty() && spec.holder_puts.is_empty());
    assert!(spec.resets.is_empty() && spec.make_whole.is_none());
    assert!(spec.corporate_actions.is_empty());
    assert!(spec.conversion.mandatory_conversion_date.is_none());
    assert!(!spec.transfer_restrictions.restricted);
    assert!(spec.default_terms.default_date.is_none());
    let time = |date: ql_time::Date| f64::from(date - contract.valuation_date) / 365.0;
    let bond = ql_portfolio::ConvertibleAscotXvaSpec {
        face_value: spec.face_per_unit,
        redemption_amount: spec.face_per_unit * spec.maturity_redemption_pct / 100.0,
        conversion_ratio: contract.state.conversion_ratio,
        maturity: time(spec.maturity_date),
        conversion_start: time(spec.conversion.window_start),
        conversion_end: time(spec.conversion.window_end),
        coupon_times: &contract.payment_times,
        coupon_amounts: &contract.coupon_amounts,
        calls: &[],
        puts: &[],
    };
    let credit = market.credit_curve.as_ref().unwrap();
    let view = ql_portfolio::AscotMarketSnapshot {
        spot: market.spot,
        volatility: market.equity_surface.as_ref().unwrap().flat_volatility,
        dividend_yield: 0.0,
        discount_curve: &market.discount_curve,
        issuer_hazard_times: &credit.pillar_times,
        issuer_hazard_rates: &credit.hazard_rates,
        issuer_recovery: market.credit_recovery.unwrap(),
        issuer_wwr_elasticity: 1.0,
    };
    let report = ql_portfolio::evaluate_convertible_ascot_xva(
        &bond,
        &view,
        &ql_portfolio::AscotXvaConfig::default(),
    )
    .unwrap();
    assert!(report.ascot_option_value > 0.0);
    assert!(
        (report.cb_dirty_value - report.asset_swap_floor_value - report.ascot_option_value).abs()
            < 1e-6
    );
}

#[test]
fn resolved_convertible_adapter_preserves_order_and_signed_units() {
    let (contract, market) = ql_benches::ccb_afv_benchmark_inputs();
    let request = ccb::CbPricingRequest {
        risk: ccb::RiskRequest {
            include_greeks: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let positions = [
        ql_portfolio::ResolvedConvertiblePosition::new(&contract, &market, request, 1_000.0),
        ql_portfolio::ResolvedConvertiblePosition::new(&contract, &market, request, -2_000.0),
    ];
    let book = ql_portfolio::evaluate_resolved_convertible_book(&positions).unwrap();
    assert_eq!(book.positions.len(), 2);
    assert_eq!(book.positions[1].cash_pv, -2.0 * book.positions[0].cash_pv);
    assert_eq!(book.cash_pv, -book.positions[0].cash_pv);
    assert_eq!(
        book.parallel_hazard_01,
        book.positions[0].parallel_hazard_01 + book.positions[1].parallel_hazard_01
    );
    let mut mixed = market.clone();
    mixed.currency = ccb::Currency::Usd;
    let mixed_position =
        ql_portfolio::ResolvedConvertiblePosition::new(&contract, &mixed, request, 1_000.0);
    assert!(matches!(
        ql_portfolio::evaluate_resolved_convertible_book(&[mixed_position]),
        Err(ql_portfolio::ConvertibleBookError::MixedCurrencies)
    ));
}

#[test]
fn empty_measurements_skip_warmup() {
    use ql_benches::{BenchConfig, harness::measure_ns, run_comparison};
    let never = || -> f64 { panic!("empty measurement") };
    for (samples, iters_per_sample) in [(0, 1), (1, 0)] {
        let cfg = BenchConfig {
            warmup_iters: 3,
            samples,
            iters_per_sample,
        };
        assert_eq!(measure_ns(cfg, never), (0.0, 0.0, 0.0));
        let row = run_comparison("empty", "empty", cfg, 0.0, never, never);
        assert!(!row.parity_ok && row.parity_diff.is_nan());
        assert_eq!(row.speedup, 0.0);
    }
}

#[test]
fn nonfinite_measurements_survive_later_finite_results() {
    use ql_benches::{BenchConfig, harness::measure_ns};
    let cfg = BenchConfig {
        warmup_iters: 1,
        samples: 2,
        iters_per_sample: 2,
    };
    for (index, expected) in [
        (0, f64::NAN),
        (1, f64::INFINITY),
        (3, f64::NEG_INFINITY),
        (4, 5.0),
    ] {
        let mut values = [1.0, 2.0, 3.0, 4.0, 5.0];
        values[index] = expected;
        let mut values = values.into_iter();
        let (_, _, result) = measure_ns(cfg, || values.next().unwrap());
        assert_eq!(values.len(), 0);
        assert_eq!(result.to_bits(), expected.to_bits());
    }
}

#[test]
fn a_nonfinite_tolerance_cannot_certify_a_comparison() {
    let cfg = ql_benches::BenchConfig {
        warmup_iters: 0,
        samples: 1,
        iters_per_sample: 1,
    };
    for (a, b) in [(1., 2.), (f64::MAX, -f64::MAX)] {
        let report = std::panic::catch_unwind(|| {
            ql_benches::run_comparison(
                "bad",
                "non-finite tolerance",
                cfg,
                f64::INFINITY,
                || a,
                || b,
            )
        });
        assert!(report.is_err());
    }
}

#[test]
fn empty_sampling_override_skips_the_full_catalog() {
    let registry = ql_benches::benchmark_suite_registry();
    ql_benches::harness::with_config_override(2, 0, || {
        for (i, run) in registry.iter().enumerate() {
            let number = i + 1;
            // A disabled capital grid must not even size its fixture.
            let row = run(if number == 164 { usize::MAX } else { 1 });
            assert!(!row.parity_ok, "{}", row.id);
            assert!(
                row.parity_diff.is_nan() && row.max_abs_diff.is_nan(),
                "{}",
                row.id
            );
            assert_eq!(row.speedup, 0.0, "{}", row.id);
            if matches!(number, 158..=162 | 164..=167 | 183) {
                assert_eq!(row.category, "8", "{}", row.id);
            }
        }
    });
}

fn assert_category8_suite(bench: fn(usize) -> ql_benches::ComparisonRow, expected_id: &str) {
    let row = ql_benches::harness::with_config_override(0, 1, || bench(1));
    assert_eq!(row.id, expected_id);
    assert_eq!(row.category, "8");
    assert!(row.parity_ok);
    assert_eq!(row.parity_diff, 0.0);
    assert_eq!(row.max_abs_diff, 0.0);
}

macro_rules! category8_suite_tests {
    ($($name:ident => ($bench:path, $id:literal)),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                assert_category8_suite($bench, $id);
            }
        )*
    };
}

category8_suite_tests! {
    sa_cva_collateral_suite_has_only_the_canonical_id_and_category => (ql_benches::benchmark_sa_cva_collateral_bnb_v16, "165_sa_cva_collateral_hedge_bnb_v16"),
    qccp_clearing_frtb_suite_has_only_the_canonical_id_and_category => (ql_benches::benchmark_qccp_clearing_frtb_bnb_v17, "166_frtb_sbm_qccp_clearing_bnb_v17"),
    frtb_drc_clearing_suite_has_only_the_canonical_id_and_category => (ql_benches::benchmark_frtb_drc_clearing_bnb, "167_frtb_sa_drc_qccp_clearing_bnb"),
    frtb_sec_ctp_ima_dag_bnb_suite_has_only_the_canonical_id_and_category => (ql_benches::benchmark_frtb_sec_ctp_ima_dag_bnb, "183_frtb_sec_ctp_ima_dag_bnb"),
}

#[test]
fn comparison_order_and_empty_input_preserve_semantics() {
    use ql_benches::BenchConfig;
    use ql_benches::harness::run_comparison_ordered;

    for reversed in [false, true] {
        for (samples, iters_per_sample) in [(2, 3), (0, 3), (2, 0)] {
            let calls = std::cell::RefCell::new(Vec::new());
            let row = run_comparison_ordered(
                "ordered",
                "ordered",
                BenchConfig {
                    warmup_iters: 1,
                    samples,
                    iters_per_sample,
                },
                0.0,
                reversed,
                || {
                    calls.borrow_mut().push('B');
                    7.0
                },
                || {
                    calls.borrow_mut().push('O');
                    7.0
                },
            );
            if samples == 0 || iters_per_sample == 0 {
                assert!(calls.borrow().is_empty());
                assert!(!row.parity_ok && row.parity_diff.is_nan());
                assert_eq!(row.speedup, 0.0);
            } else {
                let order = if reversed { ['O', 'B'] } else { ['B', 'O'] };
                let expected: Vec<_> = order
                    .into_iter()
                    .flat_map(|side| std::iter::repeat_n(side, 7))
                    .collect();
                assert_eq!(*calls.borrow(), expected);
                assert!(row.parity_ok);
                assert_eq!((row.max_abs_diff, row.parity_diff), (0.0, 0.0));
                assert!(row.baseline_median_ns > 0.0 && row.sota_median_ns > 0.0);
                assert_eq!(row.speedup, row.baseline_median_ns / row.sota_median_ns);
            }
        }
    }
}

#[test]
fn small_joint_fixture_has_real_axes_and_full_financial_parity() {
    let p = ql_portfolio::prepare_sa_cva_collateral_grid_v16(
        &ql_benches::sa_cva_collateral_fixture::<4>(false),
    )
    .unwrap();
    assert_eq!(p.cardinality(), 96);
    let a = ql_portfolio::solve_sa_cva_collateral_exhaustive_v16(&p, p.cardinality()).unwrap();
    let b = ql_portfolio::solve_sa_cva_collateral_bnb_v16(&p, p.cardinality()).unwrap();
    let parity = ql_portfolio::compare_sa_cva_collateral_reports_v16(&a, &b).unwrap();
    assert_eq!(parity.parity_diff, 0.0);
    assert!(parity.financial_bits_equal);
    assert!(a.winner.is_some());
    assert!(b.pruned_leaves > 0);
}

#[test]
fn stratified_candidates_cover_every_axis_without_duplicates() {
    use ql_xva::sa_ccr_capital_v15::SaCcrOptionKindV15;
    use std::collections::BTreeSet;

    for scale in [1, 5] {
        let (problem, _prepared) = ql_benches::capital_margin_fixture(scale);
        let count = 96 * scale;
        assert_eq!(problem.capital_specs.len(), count);
        let coordinates: Vec<_> = (0..count)
            .map(ql_benches::capital_margin_stratified_coordinates)
            .collect();
        assert_eq!(coordinates.iter().collect::<BTreeSet<_>>().len(), count);
        for (rank, decision) in problem.decisions.iter().enumerate() {
            let (compression, novation, hedges) = coordinates[rank];
            assert_eq!(decision.compression_lots, compression);
            assert_eq!(decision.novation_lots, novation);
            assert_eq!(
                [
                    decision.fx_hedge_index,
                    decision.forward_hedge_index,
                    decision.basis_hedge_index,
                    decision.cds_hedge_index,
                    decision.irs_hedge_index,
                    decision.option_hedge_index,
                ],
                hedges
            );
            assert_eq!(decision.mixed_radix_rank, rank);
            assert_eq!(
                rank,
                16 * (5 * hedges[1] + hedges[5])
                    + compression[0] as usize
                    + 4 * compression[1] as usize
            );
            assert!(!problem.capital_specs[..rank].contains(&problem.capital_specs[rank]));
        }
        for lane in 0..4 {
            assert!(
                coordinates
                    .iter()
                    .map(|c| c.0[lane])
                    .collect::<BTreeSet<_>>()
                    .len()
                    >= 2
            );
            assert!(
                coordinates
                    .iter()
                    .map(|c| c.1[lane])
                    .collect::<BTreeSet<_>>()
                    .len()
                    >= 2
            );
        }
        for lane in 0..6 {
            assert!(
                coordinates
                    .iter()
                    .map(|c| c.2[lane])
                    .collect::<BTreeSet<_>>()
                    .len()
                    >= if lane == 5 { 5 } else { 2 }
            );
        }
        let kinds: BTreeSet<_> = problem
            .capital_specs
            .iter()
            .flat_map(|spec| &spec.netting_sets)
            .flat_map(|set| &set.trades)
            .map(|trade| trade.option_kind as u8)
            .collect();
        assert_eq!(
            kinds,
            [
                SaCcrOptionKindV15::Linear,
                SaCcrOptionKindV15::BoughtCall,
                SaCcrOptionKindV15::BoughtPut,
                SaCcrOptionKindV15::SoldCall,
                SaCcrOptionKindV15::SoldPut,
            ]
            .map(|kind| kind as u8)
            .into_iter()
            .collect()
        );
        for block in problem.capital_specs.as_chunks::<16>().0 {
            let kind = block[0].netting_sets[0].trades[0].option_kind;
            assert!(
                block
                    .iter()
                    .flat_map(|spec| &spec.netting_sets)
                    .flat_map(|set| &set.trades)
                    .all(|trade| trade.option_kind == kind)
            );
        }
        for block in coordinates.as_chunks::<16>().0 {
            assert!(block.iter().all(|c| c.1 == block[0].1 && c.2 == block[0].2));
        }
    }
}

#[test]
fn opposite_exposures_do_not_net_across_csas() {
    use ql_portfolio::{
        CapitalMarginBnbSpecV15, CapitalMarginDecisionV15, prepare_capital_margin_grid_v15,
        solve_capital_margin_bnb_prepared_v15, solve_capital_margin_exhaustive_prepared_v15,
    };
    use ql_xva::sa_ccr_capital_v15::{SaCcrAssetClassV15, try_evaluate_sa_ccr_capital_v15};

    let mut capital = ql_benches::capital_margin_spec_for(0);
    capital.netting_sets.truncate(2);
    capital.frtb_positions.clear();
    for (set, sign) in capital.netting_sets.iter_mut().zip([1.0, -1.0]) {
        set.counterparty_id = "same-counterparty".into();
        set.margin = None;
        let trade = &mut set.trades[0];
        trade.asset_class = SaCcrAssetClassV15::ForeignExchange;
        trade.hedging_set = "CNY/USD".into();
        trade.risk_factor_id = "same-risk-factor".into();
        trade.adjusted_notional_reporting = 1_000_000.0;
        trade.end_years = 1.0;
        trade.supervisory_delta_sign = sign;
        trade.mtm_reporting = sign * 100_000.0;
    }
    let decisions = (0..3)
        .map(|rank| CapitalMarginDecisionV15 {
            mixed_radix_rank: rank,
            ..CapitalMarginDecisionV15::default()
        })
        .collect();
    let problem = CapitalMarginBnbSpecV15::new(vec![capital.clone()], decisions, 3);
    let prepared = prepare_capital_margin_grid_v15(&problem).unwrap();
    let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
    let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
    exhaustive.validate_against(&bnb).unwrap();
    assert!(exhaustive.financial_bits_equal(&bnb));
    assert_eq!((exhaustive.parity_diff, bnb.parity_diff), (0.0, 0.0));
    assert_eq!(bnb.total_rc, 100_000.0);
    assert!(bnb.netting_sets.iter().all(|set| set.pfe > 0.0));

    let mut offsetting = capital.netting_sets.pop().unwrap().trades.remove(0);
    offsetting.netting_set_id = capital.netting_sets[0].netting_set_id.clone();
    capital.netting_sets[0].trades.push(offsetting);
    let incorrectly_netted = try_evaluate_sa_ccr_capital_v15(&capital).unwrap();
    assert_eq!(incorrectly_netted.total_ead, 0.0);
    assert!(bnb.total_ead > incorrectly_netted.total_ead);
}

#[test]
fn shared_preparation_matches_checked_capital_and_prunes() {
    use ql_portfolio::{
        solve_capital_margin_bnb_prepared_v15, solve_capital_margin_exhaustive_prepared_v15,
    };
    use ql_xva::sa_ccr_capital_v15::try_evaluate_sa_ccr_capital_v15;

    for scale in [1, 5] {
        let (problem, prepared) = ql_benches::capital_margin_fixture(scale);
        let exhaustive = solve_capital_margin_exhaustive_prepared_v15(&problem, &prepared).unwrap();
        let bnb = solve_capital_margin_bnb_prepared_v15(&problem, &prepared).unwrap();
        exhaustive.validate_against(&bnb).unwrap();
        assert!(exhaustive.financial_bits_equal(&bnb));
        assert_eq!((exhaustive.parity_diff, bnb.parity_diff), (0.0, 0.0));
        assert!(bnb.pruned_points > 0);
        assert!(bnb.priced_leaves < exhaustive.priced_leaves);
        let checked =
            try_evaluate_sa_ccr_capital_v15(&problem.capital_specs[bnb.winning_rank.unwrap()])
                .unwrap();
        let actual = [
            bnb.total_rc,
            bnb.total_pfe,
            bnb.total_ead,
            bnb.ccr_rwa,
            bnb.ba_cva_capital,
            bnb.cva_rwa,
            bnb.frtb_drc_capital,
            bnb.frtb_rrao_capital,
            bnb.market_rwa,
            bnb.required_capital,
            bnb.kva_charge,
            bnb.leverage_exposure,
        ];
        let expected = [
            checked.total_rc,
            checked.total_pfe,
            checked.total_ead,
            checked.ccr_rwa,
            checked.ba_cva_capital,
            checked.cva_rwa,
            checked.frtb_drc_capital,
            checked.frtb_rrao_capital,
            checked.market_rwa,
            checked.required_capital,
            checked.kva_charge,
            checked.leverage_exposure,
        ];
        assert_eq!(actual.map(f64::to_bits), expected.map(f64::to_bits));
        assert!(bnb.per_csa_cva_capital.iter().all(|v| *v > 0.0));
        assert!(bnb.per_csa_frtb_capital.iter().all(|v| *v > 0.0));
    }
}

macro_rules! check_bnb_fixture_parity {
    ($prepare:path, $fixture:ident, $small_card:expr, $wide_card:expr, |$s:ident| $exhaustive:expr, $bnb:expr, $compare:path) => {{
        let small = $prepare(&ql_benches::$fixture::<4>(false)).unwrap();
        assert_eq!(small.cardinality(), $small_card);
        let (a, b) = {
            let $s = &small;
            ($exhaustive, $bnb)
        };
        for parity in [$compare(&a, &b).unwrap(), $compare(&b, &a).unwrap()] {
            assert_eq!(parity.parity_diff, 0.0);
            assert!(parity.financial_bits_equal);
        }
        assert!(a.winner.is_some());
        assert!(b.pruned_leaves > 0);
        let wide = $prepare(&ql_benches::$fixture::<24>(true)).unwrap();
        assert_eq!(wide.cardinality(), $wide_card);
        (b, wide)
    }};
}

#[test]
fn qccp_compact_and_wide_fixtures_have_expected_cardinalities_and_symmetric_parity() {
    use ql_portfolio::*;
    check_bnb_fixture_parity! {
        prepare_qccp_clearing_frtb_bnb_v17, qccp_clearing_frtb_fixture, 48, 1_536,
        |s| solve_qccp_clearing_frtb_exhaustive_v17(s, s.cardinality()).unwrap(),
        solve_qccp_clearing_frtb_bnb_v17(s, s.cardinality()).unwrap(),
        compare_qccp_clearing_frtb_reports_v17
    };
}

#[test]
fn frtb_drc_compact_and_wide_fixtures_have_expected_cardinalities_and_symmetric_parity() {
    use ql_portfolio::*;
    check_bnb_fixture_parity! {
        prepare_frtb_drc_clearing_bnb, frtb_drc_clearing_fixture, 96, 1_536,
        |s| solve_frtb_drc_clearing_exhaustive(s, s.cardinality()).unwrap(),
        solve_frtb_drc_clearing_bnb(s, s.cardinality()).unwrap(),
        compare_frtb_drc_clearing_reports
    };
}

#[test]
fn frtb_ctp_ima_compact_and_wide_fixtures_have_expected_cardinalities_pruning_and_symmetric_parity()
{
    use ql_portfolio::*;
    let (b, wide) = check_bnb_fixture_parity! {
        prepare_frtb_ctp_ima_bnb, frtb_sec_ctp_ima_fixture, 96, 1_152,
        |s| Box::new(solve_frtb_ctp_ima_exhaustive(s).unwrap()),
        Box::new(solve_frtb_ctp_ima_bnb(s).unwrap()),
        compare_frtb_ctp_ima_reports
    };
    fn check_masks<const Q: usize>(w: &FrtbCtpImaWinner<Q>) {
        assert_eq!(
            (w.decision.desk_ima_mask, w.decision.nmrf_subscription_mask),
            (0b001, 0b11)
        );
    }
    assert!(b.pruned_by_cap > 0 && b.pruned_by_bound > 0);
    check_masks(b.winner.as_ref().unwrap());

    let wide_bnb = Box::new(solve_frtb_ctp_ima_bnb(&wide).unwrap());
    assert!(
        wide_bnb.winner.is_some() && wide_bnb.pruned_by_cap > 0 && wide_bnb.pruned_by_bound > 0
    );
    assert!(
        wide_bnb.pruned_leaves * 100 > wide.cardinality() * 85,
        "expected > 85% pruning on wide topology, got pruned={} / {}",
        wide_bnb.pruned_leaves,
        wide.cardinality()
    );
    check_masks(wide_bnb.winner.as_ref().unwrap());
    assert_category8_suite(
        ql_benches::benchmark_frtb_sec_ctp_ima_dag_bnb,
        "183_frtb_sec_ctp_ima_dag_bnb",
    );
}

#[test]
fn compact_suites_173_to_177_pass_symmetric_parity() {
    use ql_benches::{harness::with_config_override, *};
    type OrderedBench = fn(usize, bool) -> ComparisonRow;
    let suites: [(OrderedBench, &str, f64); 5] = [
        (
            benchmark_ctmc_parisian_schur_ordered,
            "173_ctmc_parisian_schur",
            1.0e-4,
        ),
        (
            benchmark_levy_bproj_aproj_exotics_ordered,
            "174_levy_bproj_aproj_exotics",
            1.0e-4,
        ),
        (
            benchmark_bespoke_copula_concave_etl_ordered,
            "175_bespoke_copula_concave_etl",
            5.0e-3,
        ),
        (
            benchmark_il_cococat_dsr_fft_ordered,
            "176_il_cococat_dsr_fft",
            1.0e-4,
        ),
        (
            benchmark_ccb_regime_delisting_lending_pide_ordered,
            "177_ccb_regime_delisting_lending_pide",
            5.0e-3,
        ),
    ];
    for reversed in [false, true] {
        for (bench, expected_id, max_diff) in suites {
            let row = with_config_override(0, 1, || bench(1, reversed));
            assert_eq!(row.id, expected_id);
            assert!(row.parity_ok && row.parity_diff <= max_diff);
        }
    }
}

#[test]
fn single_sample_pair_uses_warmup_and_multi_sample_iqr_at_higher_scale() {
    use ql_benches::{benchmark_global_essvi_sinkhorn_mot_ift, harness::with_config_override};

    let row_scale_1 = benchmark_global_essvi_sinkhorn_mot_ift(1);
    assert!(row_scale_1.parity_ok);
    assert!(row_scale_1.baseline_median_ns > 0.0 && row_scale_1.sota_median_ns > 0.0);
    assert_eq!(row_scale_1.baseline_iqr_ns, 0.0);

    let row_scale_3 = benchmark_global_essvi_sinkhorn_mot_ift(3);
    assert!(row_scale_3.parity_ok);
    assert!(row_scale_3.baseline_median_ns > 0.0 && row_scale_3.sota_median_ns > 0.0);
    assert!(row_scale_3.baseline_iqr_ns.is_finite() && row_scale_3.baseline_iqr_ns >= 0.0);
    assert!(row_scale_3.sota_iqr_ns.is_finite() && row_scale_3.sota_iqr_ns >= 0.0);

    let row_override = with_config_override(0, 0, || benchmark_global_essvi_sinkhorn_mot_ift(5));
    assert!(!row_override.parity_ok && row_override.parity_diff.is_nan());
}

#[test]
fn upgraded_suites_184_to_199_achieve_real_parity_and_positive_speedup() {
    use ql_benches::*;
    // The grid solvers run just one or two iterations per sample. Pair
    // adjacent timings to limit load drift and check every price.
    fn paired(suite: fn(usize) -> ComparisonRow, scale: usize) -> ComparisonRow {
        let mut pairs: [ComparisonRow; 15] = std::array::from_fn(|_| {
            let row = harness::with_config_override(1, 1, || suite(scale));
            assert!(
                row.parity_ok && row.max_abs_diff <= row.parity_tol,
                "{row:?}"
            );
            row
        });
        pairs.sort_unstable_by(|a, b| a.speedup.total_cmp(&b.speedup));
        pairs[7].clone()
    }
    let suites: [fn(usize) -> ComparisonRow; 13] = [
        benchmark_mvncdf_plackett_expm_frechet_aaa,
        |scale| paired(benchmark_hhw3d_adi_and_american_sv_lcp_ift, scale),
        benchmark_compiled_soa_amc_script_aad,
        |scale| paired(benchmark_fx_lsv_tarf_adi_and_cross_smile, scale),
        benchmark_inflation_spline_seasonality_ift_lpi,
        benchmark_commodities_carma_bess_primal_dual_sdp,
        benchmark_lifted_qrh_riccati_spx_vix,
        |scale| paired(benchmark_g2_bermudan_fft_conv_cheyette_cir, scale),
        benchmark_mbs_cmo_burnout_rqmc_oas_krd,
        benchmark_ccb_csdc_repo_mandate_pide_cross2_coopt,
        benchmark_chebyshev_tt_cross_differential_greeks,
        benchmark_basel_endgame_output_floor_lev_lcr_nsfr,
        benchmark_basel_endgame_pillar1_bnb,
    ];
    for suite in suites {
        let row = suite(2);
        eprintln!(
            "{:<48} base={:>11.1}ns sota={:>11.1}ns speedup={:>6.2}x diff={:.3e}",
            row.id, row.baseline_median_ns, row.sota_median_ns, row.speedup, row.max_abs_diff
        );
        assert!(
            !row.description.starts_with("Repeatability only"),
            "{} must be a distinct-implementation comparison",
            row.id
        );
        assert!(row.parity_ok, "{} parity failed", row.id);
        assert!(
            row.max_abs_diff <= row.parity_tol,
            "{} diff {} > tol {}",
            row.id,
            row.max_abs_diff,
            row.parity_tol
        );
        #[cfg(not(debug_assertions))]
        assert!(
            row.speedup > 1.25,
            "{} expected real speedup > 1.25x in release, got {:.2}x (base={:.1}ns, sota={:.1}ns)",
            row.id,
            row.speedup,
            row.baseline_median_ns,
            row.sota_median_ns
        );
    }
}

#[test]
fn regulatory_and_wdro_dual_ad_suites_achieve_componentwise_parity_and_positive_speedup() {
    use ql_benches::*;
    let suites: [fn(usize) -> ComparisonRow; 12] = [
        benchmark_wdro_evar_conic_kkt_ift,
        benchmark_operational_risk_sma,
        benchmark_basel_liquidity_ratios,
        benchmark_ifrs9_scenario_ecl,
        benchmark_basel_capital_buffers,
        benchmark_dcc_garch_forecast,
        benchmark_rma60_climate_stress,
        benchmark_sco60_cryptoasset_exposures,
        benchmark_sco40_gsib_score,
        benchmark_lex_large_exposures,
        benchmark_srp31_checked_irrbb,
        benchmark_bis_climate_disclosure,
    ];
    for suite in suites {
        let row = suite(2);
        eprintln!(
            "{:<35} base={:>9.1}ns sota={:>9.1}ns speedup={:>6.2}x diff={:.3e}",
            row.id, row.baseline_median_ns, row.sota_median_ns, row.speedup, row.max_abs_diff
        );
        assert!(row.parity_ok, "{} parity failed", row.id);
        assert!(
            row.max_abs_diff <= row.parity_tol,
            "{} diff {} > tol {}",
            row.id,
            row.max_abs_diff,
            row.parity_tol
        );
        #[cfg(not(debug_assertions))]
        assert!(
            row.speedup > 1.25,
            "{} expected real Dual<6> AD speedup > 1.25x in release, got {:.2}x (base={:.1}ns, sota={:.1}ns)",
            row.id,
            row.speedup,
            row.baseline_median_ns,
            row.sota_median_ns
        );
    }
}
