use std::collections::BTreeSet;

use ql_benches::{
    ComparisonRow, benchmark_cross_asset_cam_amc_exposure_cube,
    benchmark_markov_functional_andreasen_huge_dk_inflation,
    benchmark_multicurve_portfolio_dag_incremental_risk,
    benchmark_multicurve_sofr_future_quote_hessian_ift,
    benchmark_savine_dsl_fuzzy_domain_ssa_lowering, benchmark_suite_registry,
    extended_parity_suite_registry, harness, run_extended_parity_suites,
};

fn assert_valid_row(row: &ComparisonRow) {
    assert!(!row.id.is_empty(), "benchmark id must be non-empty");
    assert!(
        !row.description.is_empty(),
        "benchmark {} description must be non-empty",
        row.id
    );
    assert!(
        row.baseline_median_ns.is_finite() && row.baseline_median_ns > 0.0,
        "{} baseline_median_ns must be finite and positive, got {}",
        row.id,
        row.baseline_median_ns
    );
    assert!(
        row.sota_median_ns.is_finite() && row.sota_median_ns > 0.0,
        "{} sota_median_ns must be finite and positive, got {}",
        row.id,
        row.sota_median_ns
    );
    assert!(
        row.speedup.is_finite() && row.speedup > 0.0,
        "{} speedup must be finite and positive, got {}",
        row.id,
        row.speedup
    );
    assert!(
        row.parity_ok,
        "{} parity failed: max_abs_diff={:.3e}, tol={:.3e}",
        row.id, row.max_abs_diff, row.parity_tol
    );
    assert!(
        row.max_abs_diff.is_finite() && row.max_abs_diff <= row.parity_tol,
        "{} parity exceeded tolerance: max_abs_diff={:.3e} > tol={:.3e}",
        row.id,
        row.max_abs_diff,
        row.parity_tol
    );
    assert!(
        row.parity_diff.is_finite() && row.parity_diff <= row.parity_tol,
        "{} parity_diff exceeded tolerance: parity_diff={:.3e} > tol={:.3e}",
        row.id,
        row.parity_diff,
        row.parity_tol
    );
}

#[test]
fn extended_parity_registry_and_frozen_catalog_invariants() {
    assert_eq!(benchmark_suite_registry().len(), 210);
    let ext = extended_parity_suite_registry();
    assert_eq!(ext.len(), 15);
    let unique: BTreeSet<usize> = ext.iter().map(|f| *f as usize).collect();
    assert_eq!(unique.len(), 15);
}

#[test]
fn suite_01_multicurve_sofr_future_quote_hessian_ift_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_multicurve_sofr_future_quote_hessian_ift(1)
    });
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-7,
        "SOFR quote Hessian diff {:.3e} >= 1e-7",
        row.max_abs_diff
    );
}

#[test]
fn suite_02_markov_functional_andreasen_huge_dk_inflation_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_markov_functional_andreasen_huge_dk_inflation(1)
    });
    assert_valid_row(&row);
}

#[test]
fn suite_03_cross_asset_cam_amc_exposure_cube_parity() {
    let row =
        harness::with_config_override(0, 1, || benchmark_cross_asset_cam_amc_exposure_cube(1));
    assert_valid_row(&row);
}

#[test]
fn suite_04_savine_dsl_fuzzy_domain_ssa_lowering_parity() {
    let row =
        harness::with_config_override(0, 1, || benchmark_savine_dsl_fuzzy_domain_ssa_lowering(1));
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-10,
        "Savine DSL SIMD/AAD diff {:.3e} >= 1e-10",
        row.max_abs_diff
    );
}

#[test]
fn suite_05_multicurve_portfolio_dag_incremental_risk_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_multicurve_portfolio_dag_incremental_risk(1)
    });
    assert_valid_row(&row);
    assert_eq!(
        row.max_abs_diff, 0.0,
        "MultiCurvePortfolioDag incremental risk must match scratch bit-for-bit"
    );
}

#[test]
fn run_extended_parity_suites_runs_all_fifteen_with_unique_ids() {
    let rows = harness::with_config_override(0, 1, || run_extended_parity_suites(1));
    assert_eq!(rows.len(), 15);
    let ids: BTreeSet<&'static str> = rows.iter().map(|r| r.id).collect();
    assert_eq!(ids.len(), 15);
    for row in &rows {
        assert_valid_row(row);
    }
    assert_eq!(benchmark_suite_registry().len(), 210);
}

#[test]
fn zero_sample_override_skips_execution_without_claiming_parity() {
    let rows = harness::with_config_override(0, 0, || run_extended_parity_suites(1));
    assert_eq!(rows.len(), 15);
    for row in &rows {
        assert!(
            !row.parity_ok,
            "{} must not claim parity at 0 samples",
            row.id
        );
        assert_eq!(row.baseline_median_ns, 0.0);
        assert_eq!(row.sota_median_ns, 0.0);
    }
}
