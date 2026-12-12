use std::collections::BTreeSet;

use ql_benches::{
    ComparisonRow, benchmark_cam_implied_ts_lgm_eq_and_dejd_parity,
    benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity,
    benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity,
    benchmark_option_stripper_apo_surface_and_basis_curve_parity,
    benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity, benchmark_suite_registry,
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
fn r13_extended_registry_has_twenty_suites_and_preserves_frozen_210_catalog() {
    assert_eq!(benchmark_suite_registry().len(), 210);
    let ext = extended_parity_suite_registry();
    assert_eq!(ext.len(), 20);
    let unique: BTreeSet<usize> = ext.iter().map(|f| *f as usize).collect();
    assert_eq!(unique.len(), 20);
}

#[test]
fn suite_r13_01_cam_implied_ts_lgm_eq_and_dejd_parity() {
    let row = benchmark_cam_implied_ts_lgm_eq_and_dejd_parity(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 3.5e-3,
        "CAM/LGM-EQ/DEJD diff {:.3e} >= 3.5e-3",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 3.0,
        "CAM/LGM-EQ/DEJD speedup {:.2}x <= 3.0x",
        row.speedup
    );
}

#[test]
fn suite_r13_02_pathwise_dynamic_simm_smrc_and_multistate_parity() {
    let row = benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 5e-5,
        "Dynamic SIMM/SMRC/MultiState AD/Euler diff {:.3e} >= 5e-5",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 2.0,
        "Dynamic SIMM/SMRC/MultiState speedup {:.2}x <= 2.0x",
        row.speedup
    );
}

#[test]
fn suite_r13_03_option_stripper_apo_surface_and_basis_curve_parity() {
    let row = benchmark_option_stripper_apo_surface_and_basis_curve_parity(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 3.0e-3,
        "OptionStripper/APO/Basis diff {:.3e} >= 3.0e-3",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 3.0,
        "OptionStripper/APO/Basis speedup {:.2}x <= 3.0x",
        row.speedup
    );
}

#[test]
fn suite_r13_04_mtm_reset_xccy_kiko_and_vol_weight_parity() {
    let row = benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 5.0e-4,
        "MTM-XCCY/KIKO/VolWeight diff {:.3e} >= 5.0e-4",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 3.0,
        "MTM-XCCY/KIKO/VolWeight speedup {:.2}x <= 3.0x",
        row.speedup
    );
}

#[test]
fn suite_r13_05_lgm_callable_ko_swap_digital_and_worstof_fva_parity() {
    let row = benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 3.0e-3,
        "CallableBond/KOSwap/Digital/Reset/FVA diff {:.3e} >= 3.0e-3",
        row.max_abs_diff
    );
    assert!(
        row.speedup > 1.5,
        "CallableBond/KOSwap/Digital/Reset/FVA speedup {:.2}x <= 1.5x",
        row.speedup
    );
}

#[test]
fn r13_zero_sample_override_returns_twenty_unverified_rows() {
    let rows = harness::with_config_override(0, 0, || run_extended_parity_suites(1));
    assert_eq!(rows.len(), 20);
    let ids: BTreeSet<&'static str> = rows.iter().map(|r| r.id).collect();
    assert_eq!(ids.len(), 20);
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
fn r13_wide_scale_and_reversed_order_parity() {
    use ql_benches::{
        benchmark_cam_implied_ts_lgm_eq_and_dejd_parity_ordered,
        benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity_ordered,
        benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity_ordered,
        benchmark_option_stripper_apo_surface_and_basis_curve_parity_ordered,
        benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity_ordered,
    };
    let rows = harness::with_config_override(0, 1, || {
        vec![
            benchmark_cam_implied_ts_lgm_eq_and_dejd_parity_ordered(5, true),
            benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity_ordered(5, true),
            benchmark_option_stripper_apo_surface_and_basis_curve_parity_ordered(5, true),
            benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity_ordered(5, true),
            benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity_ordered(5, true),
        ]
    });
    for row in &rows {
        assert_valid_row(row);
    }
}
