mod common;
use common::assert_valid_row;
use ql_benches::{
    benchmark_cam_heston_sv_cos_and_ift_calib_parity,
    benchmark_cg_xva_csa_wwr_predeal_and_kkt_parity,
    benchmark_sprint3_fx_slv_fmm_rfr_sv_and_jy3f_parity,
    benchmark_ssrd_callable_bond_and_storage_swing_2f_parity, benchmark_suite_registry,
    benchmark_svj_pide_lcp_and_xccy_prdc_3f_adi_parity, extended_parity_suite_registry, harness,
};

#[test]
fn sprint3_sprint4_registry_has_thirty_extended_and_frozen_210_catalog() {
    assert_eq!(benchmark_suite_registry().len(), 210);
    assert_eq!(extended_parity_suite_registry().len(), 30);
}

#[test]
fn ext_26_sprint3_fx_slv_fmm_rfr_sv_and_jy3f_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_sprint3_fx_slv_fmm_rfr_sv_and_jy3f_parity(1)
    });
    assert_valid_row(&row);
    eprintln!(
        "{}: diff={:.3e}, speedup={:.2}x",
        row.id, row.max_abs_diff, row.speedup
    );
    assert!(row.max_abs_diff < 5.0e-4);
}

#[test]
fn ext_27_cam_heston_sv_cos_and_ift_calib_parity() {
    let row =
        harness::with_config_override(0, 1, || benchmark_cam_heston_sv_cos_and_ift_calib_parity(1));
    assert_valid_row(&row);
    eprintln!(
        "{}: diff={:.3e}, speedup={:.2}x",
        row.id, row.max_abs_diff, row.speedup
    );
    assert!(row.max_abs_diff < 5.0e-4);
}

#[test]
fn ext_28_svj_pide_lcp_and_xccy_prdc_3f_adi_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_svj_pide_lcp_and_xccy_prdc_3f_adi_parity(1)
    });
    assert_valid_row(&row);
    eprintln!(
        "{}: diff={:.3e}, speedup={:.2}x",
        row.id, row.max_abs_diff, row.speedup
    );
    assert!(row.max_abs_diff < 5.0e-4);
}

#[test]
fn ext_29_ssrd_callable_bond_and_storage_swing_2f_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_ssrd_callable_bond_and_storage_swing_2f_parity(1)
    });
    assert_valid_row(&row);
    eprintln!(
        "{}: diff={:.3e}, speedup={:.2}x",
        row.id, row.max_abs_diff, row.speedup
    );
    assert!(row.max_abs_diff < 5.0e-4);
}

#[test]
fn ext_30_cg_xva_csa_wwr_predeal_and_kkt_parity() {
    let row =
        harness::with_config_override(0, 1, || benchmark_cg_xva_csa_wwr_predeal_and_kkt_parity(1));
    assert_valid_row(&row);
    eprintln!(
        "{}: diff={:.3e}, speedup={:.2}x",
        row.id, row.max_abs_diff, row.speedup
    );
    assert!(row.max_abs_diff < 5.0e-4);
}
