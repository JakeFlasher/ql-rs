use ql_ad::Dual;
use ql_benches::{
    ALL_SUITES, SUITE_COUNT,
    ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_workloads,
    run_all_benchmark_suites_with_config, validate_suite_registry,
};

/// One deterministic integration check covers the complete registered parity
/// harness.
#[test]
fn all_benchmark_suites_have_parity_and_registry_alignment() {
    let rows = run_all_benchmark_suites_with_config(0, 1);
    validate_suite_registry(&rows).expect("benchmark registry alignment");
    assert_eq!(rows.len(), SUITE_COUNT);
    assert_eq!(ALL_SUITES.len(), SUITE_COUNT);
    for row in rows {
        assert!(row.parity_ok, "{} parity flag is false", row.id);
        assert!(row.max_abs_diff.is_finite());
        assert!(
            row.max_abs_diff <= row.parity_tol,
            "{} parity error",
            row.id
        );
    }
}

#[test]
fn timing_gates_remain_opt_in() {
    if std::env::var_os("QL_RUN_TIMING_GATES").is_none() {
        return;
    }
    let rows = run_all_benchmark_suites_with_config(0, 1);
    let log_mean = rows
        .iter()
        .map(|row| row.speedup.max(1e-12).ln())
        .sum::<f64>()
        / rows.len() as f64;
    assert!(log_mean.exp() >= 1.50, "geomean speedup={}", log_mean.exp());
    assert!(rows.iter().all(|row| row.speedup >= 1.05));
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

#[test]
fn canonical_report_registry_and_atomic_writer_contracts() {
    use ql_benches::{format_benchmark_report, validate_benchmark_report, write_benchmark_report};
    let rows = run_all_benchmark_suites_with_config(0, 1);
    let report = format_benchmark_report(&rows).unwrap();
    validate_benchmark_report(&report).unwrap();
    let published = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("BENCHMARK_RESULTS.md"),
    )
    .unwrap();
    validate_benchmark_report(&published).unwrap();
    for invalid in [
        String::new(),
        report.replace(ALL_SUITES[0], "01_wrong_name"),
        report.replace(ALL_SUITES[0], ALL_SUITES[1]),
        report.replace("Summary:", "Missing:"),
    ] {
        assert!(validate_benchmark_report(&invalid).is_err());
    }
    let mut bad = rows.clone();
    bad.swap(0, 1);
    assert!(format_benchmark_report(&bad).is_err());
    bad = rows.clone();
    bad[0].baseline_median_ns = f64::NAN;
    assert!(format_benchmark_report(&bad).is_err());
    bad = rows.clone();
    bad[0].parity_ok = false;
    assert!(format_benchmark_report(&bad).is_err());
    let mut overflow = rows.clone();
    for row in &mut overflow {
        row.speedup = f64::MAX;
    }
    assert!(format_benchmark_report(&overflow).is_err());
    let mut rounded_zero = rows.clone();
    rounded_zero[0].baseline_median_ns = 1e-10;
    assert!(format_benchmark_report(&rounded_zero).is_err());
    let directory = std::env::temp_dir().join(format!("ql-report-test-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("report.md");
    write_benchmark_report(&path, &rows).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), report);
    std::fs::write(&path, format!("{report}\n## Notes\nKeep this footer.\n")).unwrap();
    write_benchmark_report(&path, &rows).unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        format!("{report}\n## Notes\nKeep this footer.\n")
    );
    // Preamble text must not be mistaken for the generated summary/footer boundary.
    std::fs::write(
        &path,
        format!("Summary: preamble note\n{report}\nFooter.\n"),
    )
    .unwrap();
    write_benchmark_report(&path, &rows).unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        format!("{report}\nFooter.\n")
    );
    let before = std::fs::read(&path).unwrap();
    assert!(write_benchmark_report(&path, &bad).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
    std::fs::write(&path, "malformed").unwrap();
    assert!(write_benchmark_report(&path, &rows).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "malformed");
    assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
    std::fs::write(&path, &report).unwrap();
    // A collision must not delete another writer's temporary file.
    let collisions: Vec<_> = (0..64)
        .map(|n| path.with_extension(format!("tmp.{}.{}", std::process::id(), n)))
        .collect();
    for temporary in &collisions {
        std::fs::write(temporary, "other writer").unwrap();
    }
    assert!(write_benchmark_report(&path, &rows).is_err());
    for temporary in &collisions {
        assert_eq!(std::fs::read_to_string(temporary).unwrap(), "other writer");
    }
    std::fs::remove_dir_all(directory).unwrap();
}
