mod common;
use common::assert_valid_row;
use std::collections::BTreeSet;
use std::time::Instant;

use ql_benches::{
    ComparisonRow, benchmark_dual_simd_and_qrh_turbo_parity_ordered,
    benchmark_dynamic_capital_kva_and_mlqmc_simd_aad_parity_ordered,
    benchmark_lsc_dispersion_and_fx_triangle_local_corr_parity_ordered,
    benchmark_markov_loss_smile_and_systemic_firesale_parity_ordered,
    benchmark_qg2f_sv_cms_and_sv_jy_inflation_parity_ordered, benchmark_suite_registry,
    benchmark_tclp_sato_and_nonlinear_fbsde_simd_aad_parity_ordered,
    extended_parity_suite_registry, harness,
};

type OrderedSuite = fn(usize, bool) -> ComparisonRow;

const SPRINT5_SUITES: [(&str, OrderedSuite); 6] = [
    (
        "ext_31_sprint5_qg2f_sv_cms_and_sv_jy_inflation_parity",
        benchmark_qg2f_sv_cms_and_sv_jy_inflation_parity_ordered,
    ),
    (
        "ext_32_sprint5_lsc_dispersion_and_fx_triangle_local_corr_parity",
        benchmark_lsc_dispersion_and_fx_triangle_local_corr_parity_ordered,
    ),
    (
        "ext_33_sprint5_markov_loss_smile_and_systemic_firesale_parity",
        benchmark_markov_loss_smile_and_systemic_firesale_parity_ordered,
    ),
    (
        "ext_34_sprint5_dynamic_capital_kva_and_mlqmc_simd_aad_parity",
        benchmark_dynamic_capital_kva_and_mlqmc_simd_aad_parity_ordered,
    ),
    (
        "ext_35_sprint5_tclp_sato_and_nonlinear_fbsde_simd_aad_parity",
        benchmark_tclp_sato_and_nonlinear_fbsde_simd_aad_parity_ordered,
    ),
    (
        "ext_36_sprint5_dual_simd_and_qrh_turbo_parity",
        benchmark_dual_simd_and_qrh_turbo_parity_ordered,
    ),
];

fn check_all(scale: usize, reversed: bool) {
    for (id, suite) in SPRINT5_SUITES {
        let start = Instant::now();
        let row = if cfg!(debug_assertions) {
            harness::with_config_override(0, 1, || suite(scale, reversed))
        } else {
            suite(scale, reversed)
        };
        let wall = start.elapsed().as_secs_f64();
        eprintln!(
            "{id} scale={scale} reversed={reversed}: wall={wall:.3}s diff={:.3e} speedup={:.2}x",
            row.max_abs_diff, row.speedup
        );
        assert_eq!(row.id, id);
        assert_valid_row(&row);
    }
}

#[test]
fn sprint5_registry_has_thirty_six_unique_extended_and_frozen_210_catalog() {
    assert_eq!(benchmark_suite_registry().len(), 210);
    let ext = extended_parity_suite_registry();
    assert_eq!(ext.len(), 36);
    let unique: BTreeSet<usize> = ext.iter().map(|f| *f as usize).collect();
    assert_eq!(unique.len(), 36);
    let tail: Vec<_> =
        harness::with_config_override(0, 0, || ext[30..].iter().map(|f| f(1).id).collect());
    let expected: Vec<_> = SPRINT5_SUITES.iter().map(|(id, _)| *id).collect();
    assert_eq!(tail, expected);
}

#[test]
fn ext_31_to_36_narrow_scale_forward_order_parity() {
    check_all(1, false);
}

#[test]
fn ext_31_to_36_wide_scale_reversed_order_parity() {
    check_all(5, true);
}

#[test]
fn ext_31_to_36_zero_samples_skip_without_claiming_parity() {
    for (id, suite) in SPRINT5_SUITES {
        let row = harness::with_config_override(0, 0, || suite(5, true));
        assert_eq!(row.id, id);
        assert!(!row.parity_ok, "{id} must not claim parity at 0 samples");
        assert!(
            row.max_abs_diff.is_nan() && row.parity_diff.is_nan(),
            "{row:?}"
        );
        assert_eq!(
            (row.baseline_median_ns, row.sota_median_ns, row.speedup),
            (0.0, 0.0, 0.0)
        );
    }
}
