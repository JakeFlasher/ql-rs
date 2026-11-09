use ql_ad::Dual;
use ql_benches::{
    ang_piazzesi_bergomi_gordy_pykhtin_kunitomo_gibson_bauer_bekaert_kalkbrener_obizhaeva_bns_merton_workloads,
    run_all_benchmark_suites_with_config,
};

/// Exercise every numerical workload with a short deterministic configuration.
#[test]
fn all_benchmark_suites_have_numerical_parity() {
    let rows = run_all_benchmark_suites_with_config(0, 1);
    assert!(!rows.is_empty());
    assert_eq!(rows.last().unwrap().id, "151_ccb_afv_ift_risk");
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
fn report_writer_uses_the_supplied_path_and_returns_io_errors() {
    use ql_benches::{
        BenchConfig, format_benchmark_report, run_comparison, write_benchmark_report,
    };
    let mut rows = [run_comparison(
        "example",
        "Equal numerical workloads",
        BenchConfig {
            warmup_iters: 0,
            samples: 1,
            iters_per_sample: 1,
        },
        1e-12,
        || 2.0,
        || 2.0,
    )];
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
