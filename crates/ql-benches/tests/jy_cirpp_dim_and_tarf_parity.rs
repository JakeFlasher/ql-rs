use std::collections::BTreeSet;

use ql_benches::{
    ComparisonRow, benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc,
    benchmark_commodity_apo_and_jamshidian_swaption_parity,
    benchmark_kls_sabr_pde_density_vs_fine_fd, benchmark_regression_dim_and_mva_vs_nested_var,
    benchmark_suite_registry, benchmark_tarf_2d_markov_grid_aad_vs_fd_mc,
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
fn r12_extended_registry_has_fifteen_suites_and_preserves_frozen_210_catalog() {
    assert_eq!(benchmark_suite_registry().len(), 210);
    let ext = extended_parity_suite_registry();
    assert_eq!(ext.len(), 15);
    let unique: BTreeSet<usize> = ext.iter().map(|f| *f as usize).collect();
    assert_eq!(unique.len(), 15);
}

#[test]
fn suite_r12_01_kls_sabr_pde_density_vs_fine_fd_parity() {
    let row = harness::with_config_override(0, 1, || benchmark_kls_sabr_pde_density_vs_fine_fd(1));
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-4,
        "KLS SABR PDE vs fine FD diff {:.3e} >= 1e-4",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 5.0,
        "KLS SABR PDE speedup {:.2}x <= 5.0x",
        row.speedup
    );
}

#[test]
fn suite_r12_02_cirpp_jamshidian_cds_option_vs_pathwise_mc_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc(1)
    });
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 6e-4,
        "CIR++ Jamshidian & JY analytic vs MC diff {:.3e} >= 6e-4",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 25.0,
        "CIR++ Jamshidian & JY speedup {:.2}x <= 25.0x",
        row.speedup
    );
}

#[test]
fn suite_r12_03_regression_dim_and_mva_vs_nested_var_parity() {
    let row =
        harness::with_config_override(0, 1, || benchmark_regression_dim_and_mva_vs_nested_var(1));
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1.5e-2,
        "Regression DIM & MVA vs nested VaR diff {:.3e} >= 1.5e-2",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 20.0,
        "Regression DIM & MVA speedup {:.2}x <= 20.0x",
        row.speedup
    );
}

#[test]
fn suite_r12_04_commodity_apo_and_jamshidian_swaption_parity_check() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_commodity_apo_and_jamshidian_swaption_parity(1)
    });
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 3.0e-3,
        "Commodity APO & Swaption diff {:.3e} >= 3.0e-3",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 25.0,
        "Commodity APO & Swaption speedup {:.2}x <= 25.0x",
        row.speedup
    );
}

#[test]
fn suite_r12_05_tarf_2d_markov_grid_aad_vs_fd_mc_parity() {
    let row = harness::with_config_override(0, 1, || benchmark_tarf_2d_markov_grid_aad_vs_fd_mc(1));
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 3.5e-2,
        "TARF 2D Markov grid AD vs FD MC diff {:.3e} >= 3.5e-2",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 2.0,
        "TARF 2D Markov grid AD speedup {:.2}x <= 2.0x",
        row.speedup
    );
}

#[test]
fn r12_zero_sample_override_returns_fifteen_unverified_rows() {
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

#[test]
fn r12_wide_scale_and_reversed_order_parity() {
    use ql_benches::{
        benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc_ordered,
        benchmark_commodity_apo_and_jamshidian_swaption_parity_ordered,
        benchmark_kls_sabr_pde_density_vs_fine_fd_ordered,
        benchmark_regression_dim_and_mva_vs_nested_var_ordered,
        benchmark_tarf_2d_markov_grid_aad_vs_fd_mc_ordered,
    };
    let rows = harness::with_config_override(0, 1, || {
        vec![
            benchmark_kls_sabr_pde_density_vs_fine_fd_ordered(5, true),
            benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc_ordered(5, true),
            benchmark_regression_dim_and_mva_vs_nested_var_ordered(5, true),
            benchmark_commodity_apo_and_jamshidian_swaption_parity_ordered(5, true),
            benchmark_tarf_2d_markov_grid_aad_vs_fd_mc_ordered(5, true),
        ]
    });
    for row in &rows {
        assert_valid_row(row);
    }
}
