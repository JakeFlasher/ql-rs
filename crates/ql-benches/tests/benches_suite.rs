use ql_ad::Dual;
use ql_benches::{
    ALL_SUITES, SUITE_COUNT, run_all_benchmark_suites_with_config, suite150_workloads,
    validate_suite_registry,
};

/// One deterministic integration check covers the complete registered parity
/// harness. Individual generated test functions previously repeated the same
/// runner and added substantial compile/runtime cost without increasing the
/// production verification surface.
#[test]
fn all_benchmark_suites_have_parity_and_registry_alignment() {
    let rows = run_all_benchmark_suites_with_config(1, 3);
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
    let rows = run_all_benchmark_suites_with_config(1, 3);
    let log_mean = rows
        .iter()
        .map(|row| row.speedup.max(1e-12).ln())
        .sum::<f64>()
        / rows.len() as f64;
    assert!(log_mean.exp() >= 1.50, "geomean speedup={}", log_mean.exp());
    assert!(rows.iter().all(|row| row.speedup >= 1.05));
}

#[test]
fn latest_suite_workload_has_live_forward_partials() {
    let x = [
        Dual::<4>::variable(0.2, 0),
        Dual::variable(-0.1, 1),
        Dual::variable(0.3, 2),
        Dual::variable(-0.2, 3),
    ];
    let output = suite150_workloads(x);
    assert!(output.val.is_finite());
    assert!(output.d.iter().all(|derivative| derivative.is_finite()));
    assert!(output.d.iter().any(|derivative| derivative.abs() > 1e-9));
}
