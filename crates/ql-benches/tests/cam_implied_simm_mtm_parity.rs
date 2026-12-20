mod common;
use common::assert_valid_row;
use ql_benches::{
    benchmark_cam_implied_ts_lgm_eq_and_dejd_parity,
    benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity,
    benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity,
    benchmark_option_stripper_apo_surface_and_basis_curve_parity,
    benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity, harness,
};

#[test]
fn suite_r13_01_cam_implied_ts_lgm_eq_and_dejd_parity() {
    let row = benchmark_cam_implied_ts_lgm_eq_and_dejd_parity(1);
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 3.5e-3,
        "CAM/LGM-EQ/DEJD diff {:.3e} >= 3.5e-3",
        row.max_abs_diff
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

#[test]
#[ignore = "hardware-dependent timings, run separately in release mode"]
fn extended_timing_thresholds() {
    let rows = harness::with_config_override(1, 5, || {
        [
            (benchmark_cam_implied_ts_lgm_eq_and_dejd_parity(1), 3.0),
            (
                benchmark_pathwise_dynamic_simm_smrc_and_multistate_parity(1),
                2.0,
            ),
            (
                benchmark_option_stripper_apo_surface_and_basis_curve_parity(1),
                3.0,
            ),
            (benchmark_mtm_reset_xccy_kiko_and_vol_weight_parity(1), 3.0),
            (
                benchmark_lgm_callable_ko_swap_digital_and_worstof_fva_parity(1),
                1.5,
            ),
        ]
    });
    for (row, threshold) in rows {
        assert_valid_row(&row);
        eprintln!("{} {:.2}x (target > {threshold}x)", row.id, row.speedup);
        assert!(row.speedup > threshold, "{row:?}");
    }
}
