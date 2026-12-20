mod common;
use common::assert_valid_row;
use ql_benches::{
    benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc,
    benchmark_commodity_apo_and_jamshidian_swaption_parity,
    benchmark_kls_sabr_pde_density_vs_fine_fd, benchmark_regression_dim_and_mva_vs_nested_var,
    benchmark_tarf_2d_markov_grid_aad_vs_fd_mc, harness,
};

#[test]
fn suite_r12_01_kls_sabr_pde_density_vs_fine_fd_parity() {
    let row = harness::with_config_override(0, 1, || benchmark_kls_sabr_pde_density_vs_fine_fd(1));
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-4,
        "KLS SABR PDE vs fine FD diff {:.3e} >= 1e-4",
        row.max_abs_diff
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

#[test]
#[ignore = "hardware-dependent timings, run separately in release mode"]
fn extended_timing_thresholds() {
    let rows = harness::with_config_override(1, 5, || {
        [
            (benchmark_kls_sabr_pde_density_vs_fine_fd(1), 5.0),
            (
                benchmark_cirpp_jamshidian_cds_option_vs_pathwise_mc(1),
                25.0,
            ),
            (benchmark_regression_dim_and_mva_vs_nested_var(1), 20.0),
            (
                benchmark_commodity_apo_and_jamshidian_swaption_parity(1),
                25.0,
            ),
            (benchmark_tarf_2d_markov_grid_aad_vs_fd_mc(1), 2.0),
        ]
    });
    for (row, threshold) in rows {
        assert_valid_row(&row);
        eprintln!("{} {:.2}x (target > {threshold}x)", row.id, row.speedup);
        assert!(row.speedup > threshold, "{row:?}");
    }
}
