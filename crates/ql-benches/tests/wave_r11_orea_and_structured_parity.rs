use std::collections::BTreeSet;

use ql_benches::{
    ComparisonRow, benchmark_cg_xva_reverse_aad_netting_set_greeks,
    benchmark_crif_simm_v28_portfolio_aggregation,
    benchmark_dag_dual2_pnl_explain_and_par_conversion,
    benchmark_multileg_bermudan_lgm_convolution_vs_fd,
    benchmark_rpa_analytic_jamshidian_vs_hybrid_mc, benchmark_suite_registry,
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
    println!(
        "{}: base={:.2}ms sota={:.2}ms speedup={:.2}x max_abs_diff={:.3e} tol={:.3e}",
        row.id,
        row.baseline_median_ns * 1e-6,
        row.sota_median_ns * 1e-6,
        row.speedup,
        row.max_abs_diff,
        row.parity_tol
    );
}

#[test]
fn r11_extended_registry_has_fifteen_suites_and_preserves_frozen_210_catalog() {
    assert_eq!(benchmark_suite_registry().len(), 210);
    let ext = extended_parity_suite_registry();
    assert_eq!(ext.len(), 15);
    let unique: BTreeSet<usize> = ext.iter().map(|f| *f as usize).collect();
    assert_eq!(unique.len(), 15);
}

#[test]
fn suite_r11_01_crif_simm_v28_portfolio_aggregation_parity() {
    let row =
        harness::with_config_override(0, 1, || benchmark_crif_simm_v28_portfolio_aggregation(1));
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-12,
        "SIMM v2.8 pre-bucketed diff {:.3e} >= 1e-12",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 1.5,
        "SIMM v2.8 pre-bucketed speedup {:.2}x <= 1.5x",
        row.speedup
    );
}

#[test]
fn suite_r11_02_cg_xva_reverse_aad_netting_set_greeks_parity() {
    let row =
        harness::with_config_override(0, 1, || benchmark_cg_xva_reverse_aad_netting_set_greeks(1));
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-4,
        "CG XVA reverse AAD gradient diff {:.3e} >= 1e-4",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 2.0,
        "CG XVA reverse AAD speedup {:.2}x <= 2.0x",
        row.speedup
    );
}

#[test]
fn suite_r11_03_dag_dual2_pnl_explain_and_par_conversion_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_dag_dual2_pnl_explain_and_par_conversion(1)
    });
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 5e-4,
        "DAG Dual2 Taylor + Zero-to-Par diff {:.3e} >= 5e-4",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 5.0,
        "DAG Dual2 Taylor + Zero-to-Par speedup {:.2}x <= 5.0x",
        row.speedup
    );
}

#[test]
fn suite_r11_04_multileg_bermudan_lgm_convolution_vs_fd_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_multileg_bermudan_lgm_convolution_vs_fd(1)
    });
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 5e-4,
        "Multi-leg Bermudan Conv vs FD diff {:.3e} >= 5e-4",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 1.5,
        "Multi-leg Bermudan Conv vs FD speedup {:.2}x <= 1.5x",
        row.speedup
    );
}

#[test]
fn suite_r11_05_rpa_analytic_jamshidian_vs_hybrid_mc_parity() {
    let row =
        harness::with_config_override(0, 1, || benchmark_rpa_analytic_jamshidian_vs_hybrid_mc(1));
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 5e-4,
        "RPA Jamshidian vs pathwise HW MC diff {:.3e} >= 5e-4",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 20.0,
        "RPA Jamshidian vs pathwise HW MC speedup {:.2}x <= 20.0x",
        row.speedup
    );
}

#[test]
fn r11_zero_sample_override_returns_fifteen_unverified_rows() {
    let rows = harness::with_config_override(0, 0, || run_extended_parity_suites(1));
    assert_eq!(rows.len(), 15);
    let ids: BTreeSet<&'static str> = rows.iter().map(|r| r.id).collect();
    assert_eq!(ids.len(), 15);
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
