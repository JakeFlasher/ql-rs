mod common;
use common::assert_valid_row;
use ql_benches::{
    benchmark_cg_xva_reverse_aad_netting_set_greeks, benchmark_crif_simm_v28_portfolio_aggregation,
    benchmark_dag_dual2_pnl_explain_and_par_conversion,
    benchmark_multileg_bermudan_lgm_convolution_vs_fd,
    benchmark_rpa_analytic_jamshidian_vs_hybrid_mc, harness,
};

#[test]
fn suite_r11_01_crif_simm_v28_portfolio_aggregation_parity() {
    let row = benchmark_crif_simm_v28_portfolio_aggregation(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-12,
        "SIMM v2.8 pre-bucketed diff {:.3e} >= 1e-12",
        row.max_abs_diff
    );
}

#[test]
fn suite_r11_02_cg_xva_reverse_aad_netting_set_greeks_parity() {
    let row = benchmark_cg_xva_reverse_aad_netting_set_greeks(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-4,
        "CG XVA reverse AAD gradient diff {:.3e} >= 1e-4",
        row.max_abs_diff
    );
}

#[test]
fn suite_r11_03_dag_dual2_pnl_explain_and_par_conversion_parity() {
    let row = benchmark_dag_dual2_pnl_explain_and_par_conversion(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 5e-4,
        "DAG Dual2 Taylor + Zero-to-Par diff {:.3e} >= 5e-4",
        row.max_abs_diff
    );
}

#[test]
fn suite_r11_04_multileg_bermudan_lgm_convolution_vs_fd_parity() {
    let row = benchmark_multileg_bermudan_lgm_convolution_vs_fd(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 5e-4,
        "Multi-leg Bermudan Conv vs FD diff {:.3e} >= 5e-4",
        row.max_abs_diff
    );
}

#[test]
fn suite_r11_05_rpa_analytic_jamshidian_vs_hybrid_mc_parity() {
    let row = benchmark_rpa_analytic_jamshidian_vs_hybrid_mc(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 5e-4,
        "RPA Jamshidian vs pathwise HW MC diff {:.3e} >= 5e-4",
        row.max_abs_diff
    );
}

#[test]
#[ignore = "hardware-dependent timings, run separately in release mode"]
fn extended_timing_thresholds() {
    let rows = harness::with_config_override(1, 5, || {
        [
            (benchmark_crif_simm_v28_portfolio_aggregation(1), 1.5),
            (benchmark_cg_xva_reverse_aad_netting_set_greeks(1), 2.0),
            (benchmark_dag_dual2_pnl_explain_and_par_conversion(1), 5.0),
            (benchmark_multileg_bermudan_lgm_convolution_vs_fd(1), 1.5),
            (benchmark_rpa_analytic_jamshidian_vs_hybrid_mc(1), 20.0),
        ]
    });
    for (row, threshold) in rows {
        assert_valid_row(&row);
        eprintln!("{} {:.2}x (target > {threshold}x)", row.id, row.speedup);
        assert!(row.speedup > threshold, "{row:?}");
    }
}
