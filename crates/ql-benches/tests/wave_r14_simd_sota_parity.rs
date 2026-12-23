mod common;
use common::assert_valid_row;
use ql_benches::{
    benchmark_cg_xva_simd_checkpoint_ift_parity,
    benchmark_fhs_ccp_margin_and_absde_simm_mva_parity,
    benchmark_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity,
    benchmark_rbergomi_sigvol_bass_and_spx_vix_mot_parity,
    benchmark_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity, benchmark_suite_registry,
    extended_parity_suite_registry, harness,
};

#[test]
fn suite_r14_registry_has_twenty_five_extended_and_frozen_catalog() {
    assert_eq!(benchmark_suite_registry().len(), 210);
    assert_eq!(extended_parity_suite_registry().len(), 25);
}

#[test]
fn suite_r14_01_cg_xva_simd_checkpoint_ift_parity() {
    let row =
        harness::with_config_override(0, 1, || benchmark_cg_xva_simd_checkpoint_ift_parity(1));
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-8,
        "CG-XVA Monolithic vs Checkpointed vs SIMD+IFT diff {:.3e} >= 1e-8",
        row.max_abs_diff
    );
}

#[test]
fn suite_r14_02_fhs_ccp_margin_and_absde_simm_mva_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_fhs_ccp_margin_and_absde_simm_mva_parity(1)
    });
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-4,
        "FHS CCP Margin + ABSDE + SIMM MVA diff {:.3e} >= 1e-4",
        row.max_abs_diff
    );
}

#[test]
fn suite_r14_03_rbergomi_sigvol_bass_and_spx_vix_mot_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_rbergomi_sigvol_bass_and_spx_vix_mot_parity(1)
    });
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-4,
        "rBergomi + SigVol + Bass LV + SPX-VIX MOT diff {:.3e} >= 1e-4",
        row.max_abs_diff
    );
}

#[test]
fn suite_r14_04_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity(1)
    });
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-4,
        "Hawkes + SV-Cheyette + SpikeHike + Factor Levy diff {:.3e} >= 1e-4",
        row.max_abs_diff
    );
}

#[test]
fn suite_r14_05_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity() {
    let row = harness::with_config_override(0, 1, || {
        benchmark_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity(1)
    });
    assert_valid_row(&row);
    assert!(
        row.max_abs_diff < 1e-4,
        "SIMD LSMC/Autocall + MLMC + Sig-Hedging + Queue LOB diff {:.3e} >= 1e-4",
        row.max_abs_diff
    );
}

#[test]
#[ignore = "hardware-dependent timings, run separately in release mode"]
fn extended_timing_thresholds() {
    let rows = harness::with_config_override(1, 5, || {
        [
            (benchmark_cg_xva_simd_checkpoint_ift_parity(2), 1.2),
            (benchmark_fhs_ccp_margin_and_absde_simm_mva_parity(1), 1.5),
            (
                benchmark_rbergomi_sigvol_bass_and_spx_vix_mot_parity(2),
                1.5,
            ),
            (
                benchmark_hawkes_sv_cheyette_spike_hike_and_factor_levy_parity(2),
                1.5,
            ),
            (
                benchmark_simd_lsmc_mlmc_sig_hedging_and_queue_lob_parity(2),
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
