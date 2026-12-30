#![feature(portable_simd)]

use ql_ad::{F64x8, IftSystemSensitivity, Real, SimdTapeScope, TapeScope, TapeVar, TapeVar8};
use ql_curves::{DiscountedIrsMultiHelper, IrsSwapInstrument, MultiCurveSystem};
use ql_time::{Date, DayCounter, Frequency};
use ql_xva::{
    BermudanSettlement, CG_XVA_SIMD_LANES, CamAmcBasisKind, CamAmcBermudanSwaption,
    CamAmcCubeError, CamBermudanSwaption, CamConstNotionalXccyFixedFloat, CamFxForward,
    CamPathGenerator, CamVanillaSwap, CgXvaConfig, CgXvaEngine, CgXvaGradientBundle,
    CgXvaHazardCurveSpec, CgXvaMarketInputs, CgXvaParPullback, CgXvaTradeSpec, CgXvaValuation,
    CgXvaZeroCurveSpec, CubeError, MvaDimMode, XccyLegKind, try_compute_cg_xva_aad_greeks,
    try_compute_cg_xva_checkpointed_aad_greeks,
    try_compute_cg_xva_checkpointed_aad_greeks_with_ift, try_compute_cg_xva_simd_aad_greeks,
    try_compute_cg_xva_simd_aad_greeks_with_ift,
    try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim, try_evaluate_cg_xva,
    try_evaluate_cg_xva_with_frozen_policy, try_fit_frozen_bermudan_policy,
};

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff <= bound,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e}, bound={bound:.3e}"
    );
}

fn assert_valuations_close(
    a: &CgXvaValuation<f64>,
    b: &CgXvaValuation<f64>,
    rel_tol: f64,
    abs_tol: f64,
    label: &str,
) {
    assert_close(
        a.t0_mtm,
        b.t0_mtm,
        rel_tol,
        abs_tol,
        &format!("{label} t0_mtm"),
    );
    assert_close(a.cva, b.cva, rel_tol, abs_tol, &format!("{label} cva"));
    assert_close(a.dva, b.dva, rel_tol, abs_tol, &format!("{label} dva"));
    assert_close(a.fca, b.fca, rel_tol, abs_tol, &format!("{label} fca"));
    assert_close(a.fba, b.fba, rel_tol, abs_tol, &format!("{label} fba"));
    assert_close(a.mva, b.mva, rel_tol, abs_tol, &format!("{label} mva"));
    assert_close(
        a.total_xva,
        b.total_xva,
        rel_tol,
        abs_tol,
        &format!("{label} total_xva"),
    );
    assert_eq!(a.exposure_times, b.exposure_times);
    for m in 0..a.exposure_times.len() {
        assert_close(
            a.discounted_epe[m],
            b.discounted_epe[m],
            rel_tol,
            abs_tol,
            &format!("{label} epe[{m}]"),
        );
        assert_close(
            a.discounted_ene[m],
            b.discounted_ene[m],
            rel_tol,
            abs_tol,
            &format!("{label} ene[{m}]"),
        );
        assert_close(
            a.dynamic_im_profile[m],
            b.dynamic_im_profile[m],
            rel_tol,
            abs_tol,
            &format!("{label} dim[{m}]"),
        );
    }
}

fn assert_gradient_bundles_close(
    a: &CgXvaGradientBundle,
    b: &CgXvaGradientBundle,
    rel_tol: f64,
    abs_tol: f64,
    label: &str,
) {
    assert_eq!(
        a.d_zero_rates.len(),
        b.d_zero_rates.len(),
        "{label} ccy count"
    );
    let zero_scale = a
        .d_zero_rates
        .iter()
        .chain(&b.d_zero_rates)
        .flatten()
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let zero_abs = abs_tol.max(rel_tol * zero_scale);
    for (c, (ra, rb)) in a.d_zero_rates.iter().zip(&b.d_zero_rates).enumerate() {
        assert_eq!(ra.len(), rb.len(), "{label} ccy {c} pillar count");
        for (j, (&ga, &gb)) in ra.iter().zip(rb).enumerate() {
            assert_close(ga, gb, rel_tol, zero_abs, &format!("{label} dz[{c}][{j}]"));
        }
    }
    assert_eq!(a.d_fx_spots.len(), b.d_fx_spots.len(), "{label} fx count");
    let fx_scale = a
        .d_fx_spots
        .iter()
        .chain(&b.d_fx_spots)
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let fx_abs = abs_tol.max(rel_tol * fx_scale);
    for (f, (&ga, &gb)) in a.d_fx_spots.iter().zip(&b.d_fx_spots).enumerate() {
        assert_close(ga, gb, rel_tol, fx_abs, &format!("{label} dfx[{f}]"));
    }
    assert_eq!(a.d_ir_vols.len(), b.d_ir_vols.len(), "{label} ir_vol count");
    let irv_scale = a
        .d_ir_vols
        .iter()
        .chain(&b.d_ir_vols)
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let irv_abs = abs_tol
        .max(rel_tol * irv_scale)
        .max(16.0 * f64::EPSILON * zero_scale);
    for (c, (&ga, &gb)) in a.d_ir_vols.iter().zip(&b.d_ir_vols).enumerate() {
        assert_close(ga, gb, rel_tol, irv_abs, &format!("{label} dir_vol[{c}]"));
    }
    assert_eq!(a.d_fx_vols.len(), b.d_fx_vols.len(), "{label} fx_vol count");
    let fxv_scale = a
        .d_fx_vols
        .iter()
        .chain(&b.d_fx_vols)
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let fxv_abs = abs_tol
        .max(rel_tol * fxv_scale)
        .max(16.0 * f64::EPSILON * zero_scale.max(fx_scale));
    for (f, (&ga, &gb)) in a.d_fx_vols.iter().zip(&b.d_fx_vols).enumerate() {
        assert_close(ga, gb, rel_tol, fxv_abs, &format!("{label} dfx_vol[{f}]"));
    }
    let haz_scale = a
        .d_cpty_hazard_rates
        .iter()
        .chain(&b.d_cpty_hazard_rates)
        .chain(&a.d_own_hazard_rates)
        .chain(&b.d_own_hazard_rates)
        .fold(0.0_f64, |acc, &x| acc.max(x.abs()));
    let haz_abs = abs_tol.max(rel_tol * haz_scale);
    for (j, (&ga, &gb)) in a
        .d_cpty_hazard_rates
        .iter()
        .zip(&b.d_cpty_hazard_rates)
        .enumerate()
    {
        assert_close(ga, gb, rel_tol, haz_abs, &format!("{label} dh_cpty[{j}]"));
    }
    for (j, (&ga, &gb)) in a
        .d_own_hazard_rates
        .iter()
        .zip(&b.d_own_hazard_rates)
        .enumerate()
    {
        assert_close(ga, gb, rel_tol, haz_abs, &format!("{label} dh_own[{j}]"));
    }
    assert_close(
        a.d_funding_borrow_spread,
        b.d_funding_borrow_spread,
        rel_tol,
        abs_tol,
        &format!("{label} d_borrow"),
    );
    assert_close(
        a.d_funding_lend_spread,
        b.d_funding_lend_spread,
        rel_tol,
        abs_tol,
        &format!("{label} d_lend"),
    );
    assert_close(
        a.d_im_funding_spread,
        b.d_im_funding_spread,
        rel_tol,
        abs_tol,
        &format!("{label} d_im"),
    );
}

fn usd_eur_market(csa_threshold: Option<f64>) -> CgXvaMarketInputs<f64> {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    CgXvaMarketInputs {
        reference_date: ref_date,
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.042, 0.040, 0.038, 0.037],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.028, 0.027, 0.026, 0.025],
            },
        ],
        ir_reversions: vec![0.05, 0.04],
        ir_vols: vec![0.011, 0.009],
        fx_spots: vec![1.10],
        fx_vols: vec![0.10],
        correlation: vec![
            vec![1.0, 0.45, -0.20],
            vec![0.45, 1.0, 0.25],
            vec![-0.20, 0.25, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.015, 0.020, 0.025],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.008, 0.010, 0.012],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.006,
        funding_lend_spread: 0.003,
        im_funding_spread: 0.005,
        csa_threshold,
    }
}

fn usd_eur_gbp_market(ir_vols: Vec<f64>, fx_vols: Vec<f64>) -> CgXvaMarketInputs<f64> {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    CgXvaMarketInputs {
        reference_date: ref_date,
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.042, 0.040, 0.038, 0.037],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.028, 0.027, 0.026, 0.025],
            },
            CgXvaZeroCurveSpec {
                ccy: "GBP".into(),
                pillar_times: vec![0.5, 1.0, 2.0, 5.0],
                zero_rates: vec![0.045, 0.044, 0.043, 0.041],
            },
        ],
        ir_reversions: vec![0.05, 0.04, 0.045],
        ir_vols,
        fx_spots: vec![1.10, 1.27],
        fx_vols,
        correlation: vec![
            vec![1.0, 0.35, 0.40, -0.15, -0.10],
            vec![0.35, 1.0, 0.50, 0.20, 0.15],
            vec![0.40, 0.50, 1.0, 0.10, 0.25],
            vec![-0.15, 0.20, 0.10, 1.0, 0.55],
            vec![-0.10, 0.15, 0.25, 0.55, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.015, 0.020, 0.025],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0, 5.0],
            hazard_rates: vec![0.008, 0.010, 0.012],
        },
        lgd_counterparty: 0.60,
        lgd_own: 0.60,
        funding_borrow_spread: 0.006,
        funding_lend_spread: 0.003,
        im_funding_spread: 0.005,
        csa_threshold: None,
    }
}

fn analytical_multiccy_trades() -> Vec<CgXvaTradeSpec> {
    vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 5_000_000.0,
            fixed_rate: 0.034,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0],
            accruals: vec![1.0, 1.0, 1.0, 1.0],
            is_payer: true,
        }),
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 1,
            notional: 2_500_000.0,
            fixed_rate: 0.026,
            start_time: 0.5,
            payment_times: vec![1.5, 2.5, 3.5],
            accruals: vec![1.0, 1.0, 1.0],
            is_payer: false,
        }),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 3_300_000.0,
            foreign_notional: 3_000_000.0,
            start_time: 0.25,
            payment_times: vec![1.25, 2.25, 3.25],
            accruals: vec![1.0, 1.0, 1.0],
            domestic_leg: XccyLegKind::Floating { spread: 0.001 },
            foreign_leg: XccyLegKind::Fixed { rate: 0.028 },
            receive_foreign_leg: true,
            exchange_initial_notional: true,
            exchange_final_notional: true,
        }),
    ]
}

fn full_portfolio_with_bermudans() -> Vec<CgXvaTradeSpec> {
    let mut trades = analytical_multiccy_trades();
    trades.push(CgXvaTradeSpec::BermudanSwaption(
        CamBermudanSwaption::new(
            0,
            6_000_000.0,
            0.036,
            vec![1.0, 2.0, 3.0],
            vec![2.0, 3.0, 4.0],
            vec![1.0, 1.0, 1.0],
            true,
            BermudanSettlement::Physical,
        )
        .with_regression(CamAmcBasisKind::Chebyshev, 3, 1e-8),
    ));
    trades.push(CgXvaTradeSpec::BermudanSwaption(
        CamBermudanSwaption::new(
            0,
            3_500_000.0,
            0.041,
            vec![1.0, 2.0],
            vec![2.0, 3.0, 4.0],
            vec![1.0, 1.0, 1.0],
            false,
            BermudanSettlement::CashSettled,
        )
        .with_regression(CamAmcBasisKind::Hermite, 3, 1e-8),
    ));
    trades.push(CgXvaTradeSpec::BermudanSwaption(
        CamBermudanSwaption::new(
            1,
            4_500_000.0,
            0.024,
            vec![1.0, 2.0, 3.0],
            vec![2.0, 3.0, 4.0],
            vec![1.0, 1.0, 1.0],
            true,
            BermudanSettlement::Physical,
        )
        .with_regression(CamAmcBasisKind::Monomial, 2, 1e-8),
    ));
    trades
}

// ---------------------------------------------------------------------------
// Test 1: Bit-Tight (< 1e-12) Parity vs Scalar Checkpointed Across Multiples
//         and Non-Multiples of 8, CSA Regimes, Grids, and Generators
// ---------------------------------------------------------------------------

#[test]
fn test1_simd_aad_bit_tight_parity_analytical_and_tail_lanes() {
    let trades = analytical_multiccy_trades();
    let grids: &[(&str, Vec<f64>)] = &[
        ("pos_start", vec![0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
        ("t0_start", vec![0.0, 0.5, 1.0, 2.0, 3.0]),
    ];

    // Exact multiples of 8 (16, 64) AND non-multiples (1, 7, 9, 13, 19) exercising tail masking.
    for n_paths in [1_usize, 7, 9, 13, 16, 19, 64] {
        for (grid_label, exposure_times) in grids {
            for csa in [None, Some(120_000.0), Some(0.0)] {
                let market = usd_eur_market(csa);
                let generator = if n_paths % 2 == 0 {
                    CamPathGenerator::PhiloxAntithetic
                } else {
                    CamPathGenerator::SobolQmc
                };
                let config = CgXvaConfig::default()
                    .with_paths(n_paths)
                    .with_seed(2026_1217)
                    .with_path_generator(generator)
                    .with_mpor_years(10.0 / 252.0);
                let tag = format!("n={n_paths} {grid_label} csa={csa:?} {generator:?}");

                let scalar = try_compute_cg_xva_checkpointed_aad_greeks(
                    &config,
                    &market,
                    &trades,
                    exposure_times,
                )
                .expect("scalar checkpointed AAD");
                let simd =
                    try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, exposure_times)
                        .expect("8-lane SIMD checkpointed AAD");

                assert_eq!(simd.diagnostics.simd_lanes, CG_XVA_SIMD_LANES);
                assert_eq!(simd.diagnostics.simd_lanes, 8);
                assert_eq!(simd.diagnostics.n_simd_chunks, n_paths.div_ceil(8));
                assert!(simd.diagnostics.prefix_tape_ops > 0);
                assert!(simd.diagnostics.peak_tape_ops >= simd.diagnostics.prefix_tape_ops);

                assert_valuations_close(&simd.valuation, &scalar.valuation, 1e-12, 1e-12, &tag);
                assert_gradient_bundles_close(
                    &simd.cva_gradients,
                    &scalar.cva_gradients,
                    1e-12,
                    1e-12,
                    &format!("{tag} CVA"),
                );
                assert_gradient_bundles_close(
                    &simd.total_xva_gradients,
                    &scalar.total_xva_gradients,
                    1e-12,
                    1e-12,
                    &format!("{tag} TotalXVA"),
                );
                assert_gradient_bundles_close(
                    &simd.t0_mtm_gradients,
                    &scalar.t0_mtm_gradients,
                    1e-12,
                    1e-12,
                    &format!("{tag} t0_mtm"),
                );
            }
        }
    }

    // Edge cases: single-currency domestic-only, zero MPOR, single-point t=0 grid, empty portfolio.
    let mut dom_market = usd_eur_market(None);
    dom_market.zero_curves.truncate(1);
    dom_market.ir_reversions.truncate(1);
    dom_market.ir_vols.truncate(1);
    dom_market.fx_spots.clear();
    dom_market.fx_vols.clear();
    dom_market.correlation = vec![vec![1.0]];
    let unit_swap = vec![CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 1.0,
        fixed_rate: 0.035,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0],
        accruals: vec![1.0, 1.0, 1.0],
        is_payer: true,
    })];
    for (cfg, trs, times, label) in [
        (
            CgXvaConfig::default().with_paths(13),
            unit_swap.as_slice(),
            vec![0.5, 1.5, 2.5],
            "dom_13",
        ),
        (
            CgXvaConfig::default().with_paths(19).with_mpor_years(0.0),
            unit_swap.as_slice(),
            vec![0.5, 1.5, 2.5],
            "zero_mpor_19",
        ),
        (
            CgXvaConfig::default().with_paths(9),
            unit_swap.as_slice(),
            vec![0.0],
            "t0_only_9",
        ),
        (
            CgXvaConfig::default().with_paths(7),
            &[][..],
            vec![0.5, 1.5, 2.5],
            "empty_portfolio_7",
        ),
    ] {
        let scalar =
            try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &dom_market, trs, &times).unwrap();
        let simd = try_compute_cg_xva_simd_aad_greeks(&cfg, &dom_market, trs, &times).unwrap();
        assert_valuations_close(&simd.valuation, &scalar.valuation, 1e-12, 1e-12, label);
        assert_gradient_bundles_close(
            &simd.cva_gradients,
            &scalar.cva_gradients,
            1e-12,
            1e-12,
            &format!("{label} CVA"),
        );
        assert_gradient_bundles_close(
            &simd.total_xva_gradients,
            &scalar.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("{label} TotalXVA"),
        );
        assert_gradient_bundles_close(
            &simd.t0_mtm_gradients,
            &scalar.t0_mtm_gradients,
            1e-12,
            1e-12,
            &format!("{label} t0_mtm"),
        );
    }
}

// ---------------------------------------------------------------------------
// Test 2: Full Multi-Currency Portfolio Including BermudanSwaption (Physical &
//         CashSettled, Domestic & Foreign, Per-Lane Stopping Times & Tail Mask)
// ---------------------------------------------------------------------------

#[test]
fn test2_simd_aad_bermudan_swaption_parity_and_tail_lanes() {
    let trades = full_portfolio_with_bermudans();
    let market = usd_eur_market(None);
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];

    // Both multiples of 8 (16, 64) and non-multiples (1, 7, 9, 13, 19) testing mixed per-lane tau*.
    for n_paths in [1_usize, 7, 9, 13, 16, 19, 64] {
        let config = CgXvaConfig::default()
            .with_paths(n_paths)
            .with_seed(2026_0911)
            .with_mpor_years(10.0 / 252.0);
        let tag = format!("berm_full n={n_paths}");

        let scalar =
            try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &trades, &exposure_times)
                .expect("scalar Bermudan checkpointed AAD");
        let simd = try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, &exposure_times)
            .expect("SIMD Bermudan AAD");

        assert_eq!(simd.diagnostics.simd_lanes, 8);
        assert_eq!(simd.diagnostics.n_simd_chunks, n_paths.div_ceil(8));
        assert_valuations_close(&simd.valuation, &scalar.valuation, 1e-12, 1e-12, &tag);
        assert_gradient_bundles_close(
            &simd.cva_gradients,
            &scalar.cva_gradients,
            1e-12,
            1e-12,
            &format!("{tag} CVA"),
        );
        assert_gradient_bundles_close(
            &simd.total_xva_gradients,
            &scalar.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("{tag} TotalXVA"),
        );
        assert_gradient_bundles_close(
            &simd.t0_mtm_gradients,
            &scalar.t0_mtm_gradients,
            1e-12,
            1e-12,
            &format!("{tag} t0_mtm"),
        );
    }

    // Forward swap_start_times + CSA threshold + t0=0 grid + SobolQmc + non-multiple of 8 (n_paths = 19)
    // plus frozen-policy central FD verification against 8-lane SIMD AAD.
    let amc_spec = CamAmcBermudanSwaption {
        ccy_idx: 0,
        notional: 5_000_000.0,
        fixed_rate: 0.036,
        exercise_times: vec![0.75, 1.75],
        swap_start_times: Some(vec![1.0, 2.0]),
        payment_times: vec![2.0, 3.0, 4.0],
        accruals: vec![1.0, 1.0, 1.0],
        is_payer: true,
        settlement: BermudanSettlement::Physical,
        exercise_half_width: 0.0,
    };
    let fwd_berm = vec![CgXvaTradeSpec::BermudanSwaption(
        CamBermudanSwaption::from_amc_bermudan(&amc_spec),
    )];
    let csa_market = usd_eur_market(Some(75_000.0));
    let t0_grid = vec![0.0, 0.5, 1.0, 2.0, 3.0];
    for generator in [
        CamPathGenerator::PhiloxAntithetic,
        CamPathGenerator::SobolQmc,
    ] {
        let cfg_19 = CgXvaConfig::default()
            .with_paths(19)
            .with_seed(2026_0519)
            .with_path_generator(generator);

        let scalar_fwd =
            try_compute_cg_xva_checkpointed_aad_greeks(&cfg_19, &csa_market, &fwd_berm, &t0_grid)
                .unwrap();
        let simd_fwd =
            try_compute_cg_xva_simd_aad_greeks(&cfg_19, &csa_market, &fwd_berm, &t0_grid).unwrap();
        assert_gradient_bundles_close(
            &simd_fwd.cva_gradients,
            &scalar_fwd.cva_gradients,
            1e-12,
            1e-12,
            &format!("fwd berm 19 {generator:?} CVA"),
        );
        assert_gradient_bundles_close(
            &simd_fwd.total_xva_gradients,
            &scalar_fwd.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("fwd berm 19 {generator:?} TotalXVA"),
        );
        assert_gradient_bundles_close(
            &simd_fwd.t0_mtm_gradients,
            &scalar_fwd.t0_mtm_gradients,
            1e-12,
            1e-12,
            &format!("fwd berm 19 {generator:?} t0_mtm"),
        );
    }

    // Frozen-policy central FD spot check on n_paths = 64 full Bermudan portfolio.
    let cfg_64 = CgXvaConfig::default().with_paths(64).with_seed(2026_0911);
    let simd_64 =
        try_compute_cg_xva_simd_aad_greeks(&cfg_64, &market, &trades, &exposure_times).unwrap();
    let policy_64 =
        try_fit_frozen_bermudan_policy(&cfg_64, &market, &trades, &exposure_times).unwrap();
    let h = 1e-6;
    for c in 0..market.zero_curves.len() {
        for j in 0..market.zero_curves[c].zero_rates.len() {
            let (mut m_up, mut m_dn) = (market.clone(), market.clone());
            m_up.zero_curves[c].zero_rates[j] += h;
            m_dn.zero_curves[c].zero_rates[j] -= h;
            let up = try_evaluate_cg_xva_with_frozen_policy(
                &cfg_64,
                &m_up,
                &trades,
                &exposure_times,
                &policy_64,
            )
            .unwrap();
            let dn = try_evaluate_cg_xva_with_frozen_policy(
                &cfg_64,
                &m_dn,
                &trades,
                &exposure_times,
                &policy_64,
            )
            .unwrap();
            assert_close(
                simd_64.total_xva_gradients.d_zero_rates[c][j],
                (up.total_xva - dn.total_xva) / (2.0 * h),
                1e-5,
                1e-4,
                &format!("berm64 FD dz[{c}][{j}] tot"),
            );
            assert_close(
                simd_64.t0_mtm_gradients.d_zero_rates[c][j],
                (up.t0_mtm - dn.t0_mtm) / (2.0 * h),
                1e-5,
                1e-4,
                &format!("berm64 FD dz[{c}][{j}] t0"),
            );
        }
    }
    let (mut m_up, mut m_dn) = (market.clone(), market.clone());
    m_up.fx_spots[0] += h;
    m_dn.fx_spots[0] -= h;
    let up = try_evaluate_cg_xva_with_frozen_policy(
        &cfg_64,
        &m_up,
        &trades,
        &exposure_times,
        &policy_64,
    )
    .unwrap();
    let dn = try_evaluate_cg_xva_with_frozen_policy(
        &cfg_64,
        &m_dn,
        &trades,
        &exposure_times,
        &policy_64,
    )
    .unwrap();
    assert_close(
        simd_64.total_xva_gradients.d_fx_spots[0],
        (up.total_xva - dn.total_xva) / (2.0 * h),
        1e-5,
        1e-4,
        "berm64 FD dfx[0] tot",
    );
}

// ---------------------------------------------------------------------------
// Test 3: IFT Par-Quote Pullback Parity (< 1e-12), Zero-to-Par Invariance,
//         and Re-Bootstrapped Central FD
// ---------------------------------------------------------------------------

fn bootstrap_usd_eur_system(
    ref_date: Date,
    usd_par_quotes: &[f64; 4],
    eur_par_quotes: &[f64; 4],
) -> MultiCurveSystem {
    let tenors_years = [1, 2, 3, 5];
    let dc = DayCounter::Act365Fixed;
    let mut helpers = Vec::with_capacity(8);
    for (i, &yrs) in tenors_years.iter().enumerate() {
        let end = Date::from_ymd(2025 + yrs, 1, 2).unwrap();
        helpers.push(DiscountedIrsMultiHelper::new(
            0,
            0,
            IrsSwapInstrument {
                start: ref_date,
                end,
                fixed_rate: usd_par_quotes[i],
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        ));
    }
    for (i, &yrs) in tenors_years.iter().enumerate() {
        let end = Date::from_ymd(2025 + yrs, 1, 2).unwrap();
        helpers.push(DiscountedIrsMultiHelper::new(
            1,
            1,
            IrsSwapInstrument {
                start: ref_date,
                end,
                fixed_rate: eur_par_quotes[i],
                frequency: Frequency::Annual,
                day_counter: dc.clone(),
            },
        ));
    }
    MultiCurveSystem::from_helpers(ref_date, 2, &helpers)
        .expect("bootstrap USD/EUR MultiCurveSystem")
}

fn market_from_multicurve(ref_date: Date, sys: &MultiCurveSystem) -> CgXvaMarketInputs<f64> {
    let to_zero_spec = |ccy: &str, idx: usize| {
        let c = &sys.curves[idx];
        let zero_rates: Vec<f64> = c
            .times
            .iter()
            .zip(&c.discounts)
            .map(|(&t, &df)| -df.ln() / t)
            .collect();
        CgXvaZeroCurveSpec {
            ccy: ccy.into(),
            pillar_times: c.times.clone(),
            zero_rates,
        }
    };
    let mut m = usd_eur_market(None);
    m.reference_date = ref_date;
    m.zero_curves = vec![to_zero_spec("USD", 0), to_zero_spec("EUR", 1)];
    m
}

#[test]
fn test3_simd_aad_ift_par_quote_pullback_parity_and_invariance() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let usd_quotes = [0.0420, 0.0405, 0.0390, 0.0380];
    let eur_quotes = [0.0285, 0.0275, 0.0265, 0.0260];
    let sys = bootstrap_usd_eur_system(ref_date, &usd_quotes, &eur_quotes);
    let market = market_from_multicurve(ref_date, &sys);
    let trades = full_portfolio_with_bermudans();
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];

    // Verify < 1e-12 parity vs scalar checkpointed IFT for both multiples and non-multiples of 8.
    for n_paths in [13_usize, 16, 19, 64] {
        let cfg = CgXvaConfig::default()
            .with_paths(n_paths)
            .with_seed(2026_0404);
        let pb = Some(CgXvaParPullback::discount_factors(&sys.sensitivity));

        let scalar = try_compute_cg_xva_checkpointed_aad_greeks_with_ift(
            &cfg,
            &market,
            &trades,
            &exposure_times,
            pb,
        )
        .expect("scalar IFT");
        let simd = try_compute_cg_xva_simd_aad_greeks_with_ift(
            &cfg,
            &market,
            &trades,
            &exposure_times,
            pb,
        )
        .expect("SIMD IFT");

        let sp = scalar.par_quote_sensitivities.as_ref().unwrap();
        let vp = simd.par_quote_sensitivities.as_ref().unwrap();
        assert_eq!(vp.d_cva_d_par_quotes.len(), 8);
        assert_eq!(vp.cva_par_dv01_1bp().len(), 8);
        for q in 0..8 {
            assert_close(
                vp.d_cva_d_par_quotes[q],
                sp.d_cva_d_par_quotes[q],
                1e-12,
                1e-12,
                &format!("n={n_paths} IFT dCVA/dq[{q}]"),
            );
            assert_close(
                vp.d_total_xva_d_par_quotes[q],
                sp.d_total_xva_d_par_quotes[q],
                1e-12,
                1e-12,
                &format!("n={n_paths} IFT dTotalXVA/dq[{q}]"),
            );
            assert_close(
                vp.d_t0_mtm_d_par_quotes[q],
                sp.d_t0_mtm_d_par_quotes[q],
                1e-12,
                1e-12,
                &format!("n={n_paths} IFT dV0/dq[{q}]"),
            );
        }
    }

    // Re-bootstrapped central FD verification on analytical multi-ccy portfolio (n_paths = 19)
    // via CgXvaEngine::try_compute_cg_xva_simd_aad_greeks_with_ift + FullMarketZeroFxHazard check.
    let analyt_trades = analytical_multiccy_trades();
    let engine = CgXvaEngine::new(CgXvaConfig::default().with_paths(19).with_seed(2026_0719));
    let report = engine
        .try_compute_cg_xva_simd_aad_greeks_with_ift(
            &market,
            &analyt_trades,
            &exposure_times,
            Some(CgXvaParPullback::discount_factors(&sys.sensitivity)),
        )
        .expect("engine SIMD IFT");
    let par = report.par_quote_sensitivities.as_ref().unwrap();

    let h_q = 1e-6;
    for q_idx in 0..8 {
        let (mut u_up, mut e_up) = (usd_quotes, eur_quotes);
        let (mut u_dn, mut e_dn) = (usd_quotes, eur_quotes);
        if q_idx < 4 {
            u_up[q_idx] += h_q;
            u_dn[q_idx] -= h_q;
        } else {
            e_up[q_idx - 4] += h_q;
            e_dn[q_idx - 4] -= h_q;
        }
        let m_up =
            market_from_multicurve(ref_date, &bootstrap_usd_eur_system(ref_date, &u_up, &e_up));
        let m_dn =
            market_from_multicurve(ref_date, &bootstrap_usd_eur_system(ref_date, &u_dn, &e_dn));
        let up = engine
            .try_evaluate_cg_xva(&m_up, &analyt_trades, &exposure_times)
            .unwrap();
        let dn = engine
            .try_evaluate_cg_xva(&m_dn, &analyt_trades, &exposure_times)
            .unwrap();
        assert_close(
            par.d_cva_d_par_quotes[q_idx],
            (up.cva - dn.cva) / (2.0 * h_q),
            1e-5,
            1e-4,
            &format!("rebootstrapped FD dCVA/dq[{q_idx}]"),
        );
        assert_close(
            par.d_total_xva_d_par_quotes[q_idx],
            (up.total_xva - dn.total_xva) / (2.0 * h_q),
            1e-5,
            1e-4,
            &format!("rebootstrapped FD dTotalXVA/dq[{q_idx}]"),
        );
        assert_close(
            par.d_t0_mtm_d_par_quotes[q_idx],
            (up.t0_mtm - dn.t0_mtm) / (2.0 * h_q),
            1e-5,
            1e-4,
            &format!("rebootstrapped FD dV0/dq[{q_idx}]"),
        );
    }

    // FullMarketZeroFxHazard directional invariance via report.try_pullback_to_par_quotes.
    let n_full = 8 + 1 + 3 + 3;
    let mut j_theta = vec![0.0_f64; n_full * n_full];
    let mut j_q = vec![0.0_f64; n_full * n_full];
    for i in 0..n_full {
        j_theta[i * n_full + i] = 1.0 + 0.04 * (i as f64);
        if i > 0 {
            j_theta[i * n_full + (i - 1)] = 0.12;
        }
        j_q[i * n_full + i] = -1.0;
    }
    let full_ift = IftSystemSensitivity::from_matrices(&j_theta, n_full, n_full, &j_q, n_full);
    let par_full = report
        .try_pullback_to_par_quotes(
            &market,
            CgXvaParPullback::full_market_zero_fx_hazard(&full_ift),
        )
        .expect("FullMarketZeroFxHazard pullback");
    let dc_full: Vec<f64> = (0..n_full)
        .map(|i| 1e-4 * (((i * 5 + 2) % 9) as f64 - 4.0))
        .collect();
    let d_theta = full_ift.jvp(&dc_full);
    let mut g_full_tot: Vec<f64> = report
        .total_xva_gradients
        .d_zero_rates
        .iter()
        .flatten()
        .copied()
        .collect();
    g_full_tot.extend_from_slice(&report.total_xva_gradients.d_fx_spots);
    g_full_tot.extend_from_slice(&report.total_xva_gradients.d_cpty_hazard_rates);
    g_full_tot.extend_from_slice(&report.total_xva_gradients.d_own_hazard_rates);
    let lhs: f64 = g_full_tot.iter().zip(&d_theta).map(|(a, b)| a * b).sum();
    let rhs: f64 = par_full
        .d_total_xva_d_par_quotes
        .iter()
        .zip(&dc_full)
        .map(|(a, b)| a * b)
        .sum();
    assert_close(lhs, rhs, 1e-12, 1e-12, "FullMarketZeroFxHazard invariance");

    // Also verify ZeroRates and FullMarketDfFxHazard parity vs scalar checkpointed report.
    let scalar_19 = engine
        .try_compute_cg_xva_checkpointed_aad_greeks(&market, &analyt_trades, &exposure_times)
        .unwrap();
    let mut j_z = vec![0.0_f64; 8 * 8];
    let mut jq_z = vec![0.0_f64; 8 * 8];
    for i in 0..8 {
        j_z[i * 8 + i] = 1.2 + 0.03 * (i as f64);
        if i > 0 {
            j_z[i * 8 + (i - 1)] = 0.2;
        }
        jq_z[i * 8 + i] = -1.0;
    }
    let zero_ift = IftSystemSensitivity::from_matrices(&j_z, 8, 8, &jq_z, 8);
    let par_zero_simd = report
        .try_pullback_to_par_quotes(&market, CgXvaParPullback::zero_rates(&zero_ift))
        .unwrap();
    let par_zero_scalar = scalar_19
        .try_pullback_to_par_quotes(&market, CgXvaParPullback::zero_rates(&zero_ift))
        .unwrap();
    for q in 0..8 {
        assert_close(
            par_zero_simd.d_total_xva_d_par_quotes[q],
            par_zero_scalar.d_total_xva_d_par_quotes[q],
            1e-12,
            1e-12,
            &format!("ZeroRates parity q={q}"),
        );
    }
    let par_dff_simd = report
        .try_pullback_to_par_quotes(
            &market,
            CgXvaParPullback::full_market_df_fx_hazard(&full_ift),
        )
        .unwrap();
    let par_dff_scalar = scalar_19
        .try_pullback_to_par_quotes(
            &market,
            CgXvaParPullback::full_market_df_fx_hazard(&full_ift),
        )
        .unwrap();
    for q in 0..n_full {
        assert_close(
            par_dff_simd.d_total_xva_d_par_quotes[q],
            par_dff_scalar.d_total_xva_d_par_quotes[q],
            1e-12,
            1e-12,
            &format!("FullMarketDfFxHazard parity q={q}"),
        );
    }
}

// ---------------------------------------------------------------------------
// Test 4: Flat-Vol and Near-Zero MVA Sensitivity Accuracy vs Scalar & Central FD
// ---------------------------------------------------------------------------

#[test]
fn test4_simd_aad_flat_vol_and_near_zero_mva_vs_scalar_and_central_fd() {
    let exposure_times = vec![0.5, 1.0, 2.0, 3.0];
    let usd_swap_10m = vec![CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 10_000_000.0,
        fixed_rate: 0.034,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0, 4.0],
        accruals: vec![1.0, 1.0, 1.0, 1.0],
        is_payer: true,
    })];

    // 1. Near-zero USD IR vol (0.0, 1e-16, 1e-14) with active EUR/FX vols across multiples & non-multiples of 8.
    for vol_usd in [0.0_f64, 1e-16, 1e-14] {
        let mut market = usd_eur_market(None);
        market.ir_vols = vec![vol_usd, 0.009];
        market.fx_vols = vec![0.10];

        for n_paths in [7_usize, 9, 16, 19, 64] {
            let config = CgXvaConfig::default()
                .with_paths(n_paths)
                .with_seed(2026_0601);
            let tag = format!("2ccy vol_usd={vol_usd:.1e} n={n_paths}");
            let scalar = try_compute_cg_xva_checkpointed_aad_greeks(
                &config,
                &market,
                &usd_swap_10m,
                &exposure_times,
            )
            .expect("scalar near-zero MVA");
            let simd = try_compute_cg_xva_simd_aad_greeks(
                &config,
                &market,
                &usd_swap_10m,
                &exposure_times,
            )
            .expect("SIMD near-zero MVA");

            assert_valuations_close(&simd.valuation, &scalar.valuation, 1e-12, 1e-12, &tag);
            assert_gradient_bundles_close(
                &simd.cva_gradients,
                &scalar.cva_gradients,
                1e-12,
                1e-12,
                &format!("{tag} CVA"),
            );
            assert_gradient_bundles_close(
                &simd.total_xva_gradients,
                &scalar.total_xva_gradients,
                1e-12,
                1e-12,
                &format!("{tag} TotalXVA"),
            );
        }

        // Verify against central FD (h = 1e-6) on n_paths = 19 to confirm zero IEEE-754 cancellation error.
        let cfg_fd = CgXvaConfig::default().with_paths(19).with_seed(2026_0601);
        let simd =
            try_compute_cg_xva_simd_aad_greeks(&cfg_fd, &market, &usd_swap_10m, &exposure_times)
                .unwrap();
        let h = 1e-6;
        for j in 0..market.zero_curves[0].zero_rates.len() {
            let (mut m_up, mut m_dn) = (market.clone(), market.clone());
            m_up.zero_curves[0].zero_rates[j] += h;
            m_dn.zero_curves[0].zero_rates[j] -= h;
            let up = try_evaluate_cg_xva(&cfg_fd, &m_up, &usd_swap_10m, &exposure_times).unwrap();
            let dn = try_evaluate_cg_xva(&cfg_fd, &m_dn, &usd_swap_10m, &exposure_times).unwrap();
            assert_close(
                simd.total_xva_gradients.d_zero_rates[0][j],
                (up.total_xva - dn.total_xva) / (2.0 * h),
                1e-5,
                1e-3,
                &format!("near-zero vol_usd={vol_usd:.1e} FD dz[0][{j}] tot"),
            );
        }
    }

    // 2. 3-ccy USD/EUR/GBP completely flat-vol market (all IR & FX vols = 0.0): exact parity & central FD.
    let flat_3ccy = usd_eur_gbp_market(vec![0.0, 0.0, 0.0], vec![0.0, 0.0]);
    let trades_3ccy = vec![
        usd_swap_10m[0].clone(),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(2, 3_000_000.0, 1.28, 2.0, true)),
    ];
    for n_paths in [1_usize, 7, 13, 16, 64] {
        let cfg = CgXvaConfig::default().with_paths(n_paths).with_seed(42);
        let tag = format!("3ccy flat_vol n={n_paths}");
        let scalar = try_compute_cg_xva_checkpointed_aad_greeks(
            &cfg,
            &flat_3ccy,
            &trades_3ccy,
            &exposure_times,
        )
        .unwrap();
        let simd =
            try_compute_cg_xva_simd_aad_greeks(&cfg, &flat_3ccy, &trades_3ccy, &exposure_times)
                .unwrap();

        // Exact flat-vol MVA is zero up to floating-point rounding of mean_dv on non-power-of-2 n_paths.
        assert!(
            simd.valuation.mva.abs() < 1e-10,
            "{tag}: flat-vol MVA should be near zero, got {:.3e}",
            simd.valuation.mva
        );
        assert!(
            simd.total_xva_gradients.d_im_funding_spread.abs() < 1e-8,
            "{tag}: flat-vol dMVA/ds_im should be near zero, got {:.3e}",
            simd.total_xva_gradients.d_im_funding_spread
        );
        assert_valuations_close(&simd.valuation, &scalar.valuation, 1e-12, 1e-12, &tag);
        assert_gradient_bundles_close(
            &simd.cva_gradients,
            &scalar.cva_gradients,
            1e-12,
            1e-12,
            &format!("{tag} CVA"),
        );
        assert_gradient_bundles_close(
            &simd.total_xva_gradients,
            &scalar.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("{tag} TotalXVA"),
        );
    }

    // Central FD check across USD zero curve, GBP FX spot, and IM funding spread on 3-ccy flat-vol.
    let cfg_flat = CgXvaConfig::default().with_paths(13).with_seed(42);
    let simd_flat =
        try_compute_cg_xva_simd_aad_greeks(&cfg_flat, &flat_3ccy, &trades_3ccy, &exposure_times)
            .unwrap();
    let h = 1e-6;
    for (c, j) in [(0, 1), (0, 3), (2, 1)] {
        let (mut m_up, mut m_dn) = (flat_3ccy.clone(), flat_3ccy.clone());
        m_up.zero_curves[c].zero_rates[j] += h;
        m_dn.zero_curves[c].zero_rates[j] -= h;
        let up = try_evaluate_cg_xva(&cfg_flat, &m_up, &trades_3ccy, &exposure_times).unwrap();
        let dn = try_evaluate_cg_xva(&cfg_flat, &m_dn, &trades_3ccy, &exposure_times).unwrap();
        assert_close(
            simd_flat.total_xva_gradients.d_zero_rates[c][j],
            (up.total_xva - dn.total_xva) / (2.0 * h),
            1e-5,
            1e-3,
            &format!("flat_3ccy FD dz[{c}][{j}]"),
        );
    }
    let (mut m_up, mut m_dn) = (flat_3ccy.clone(), flat_3ccy.clone());
    m_up.fx_spots[1] += h;
    m_dn.fx_spots[1] -= h;
    let up = try_evaluate_cg_xva(&cfg_flat, &m_up, &trades_3ccy, &exposure_times).unwrap();
    let dn = try_evaluate_cg_xva(&cfg_flat, &m_dn, &trades_3ccy, &exposure_times).unwrap();
    assert_close(
        simd_flat.total_xva_gradients.d_fx_spots[1],
        (up.total_xva - dn.total_xva) / (2.0 * h),
        1e-5,
        1e-3,
        "flat_3ccy FD dfx[1]",
    );
}

// ---------------------------------------------------------------------------
// Test 5: Peak Tape Memory O(N_prefix + N_steps) Independent of n_paths
// ---------------------------------------------------------------------------

#[test]
fn test5_simd_aad_constant_peak_tape_memory_independent_of_n_paths() {
    let market = usd_eur_market(Some(150_000.0));
    let trades = analytical_multiccy_trades();
    let exposure_times = vec![0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];

    let rep_16 = try_compute_cg_xva_simd_aad_greeks(
        &CgXvaConfig::default().with_paths(16).with_seed(42),
        &market,
        &trades,
        &exposure_times,
    )
    .expect("SIMD 16 paths");
    let rep_128 = try_compute_cg_xva_simd_aad_greeks(
        &CgXvaConfig::default().with_paths(128).with_seed(42),
        &market,
        &trades,
        &exposure_times,
    )
    .expect("SIMD 128 paths");
    let rep_512 = CgXvaEngine::new(CgXvaConfig::default().with_paths(512).with_seed(42))
        .try_compute_cg_xva_simd_aad_greeks(&market, &trades, &exposure_times)
        .expect("SIMD 512 paths");
    let rep_13 = try_compute_cg_xva_simd_aad_greeks(
        &CgXvaConfig::default().with_paths(13).with_seed(42),
        &market,
        &trades,
        &exposure_times,
    )
    .expect("SIMD 13 paths");

    assert_eq!(rep_16.diagnostics.simd_lanes, 8);
    assert_eq!(rep_16.diagnostics.n_simd_chunks, 2);
    assert_eq!(rep_128.diagnostics.n_simd_chunks, 16);
    assert_eq!(rep_512.diagnostics.n_simd_chunks, 64);
    assert_eq!(rep_13.diagnostics.n_simd_chunks, 2);
    assert!(rep_16.diagnostics.prefix_tape_ops > 0);
    assert!(rep_16.diagnostics.peak_tape_ops > rep_16.diagnostics.prefix_tape_ops);

    // Strictly identical prefix_tape_ops and peak_tape_ops independent of n_paths!
    assert_eq!(
        rep_16.diagnostics.prefix_tape_ops,
        rep_128.diagnostics.prefix_tape_ops
    );
    assert_eq!(
        rep_16.diagnostics.prefix_tape_ops,
        rep_512.diagnostics.prefix_tape_ops
    );
    assert_eq!(
        rep_16.diagnostics.prefix_tape_ops,
        rep_13.diagnostics.prefix_tape_ops
    );
    assert_eq!(
        rep_16.diagnostics.peak_tape_ops,
        rep_128.diagnostics.peak_tape_ops
    );
    assert_eq!(
        rep_16.diagnostics.peak_tape_ops,
        rep_512.diagnostics.peak_tape_ops
    );
    assert_eq!(
        rep_16.diagnostics.peak_tape_ops,
        rep_13.diagnostics.peak_tape_ops
    );

    // Also verify O(N_prefix + N_steps) boundedness with BermudanSwaption trades across 16 vs 128 vs 512.
    let berm_trades = full_portfolio_with_bermudans();
    let berm_16 = try_compute_cg_xva_simd_aad_greeks(
        &CgXvaConfig::default().with_paths(16).with_seed(42),
        &market,
        &berm_trades,
        &exposure_times,
    )
    .expect("Bermudan SIMD 16");
    let berm_128 = try_compute_cg_xva_simd_aad_greeks(
        &CgXvaConfig::default().with_paths(128).with_seed(42),
        &market,
        &berm_trades,
        &exposure_times,
    )
    .expect("Bermudan SIMD 128");
    let berm_512 = try_compute_cg_xva_simd_aad_greeks(
        &CgXvaConfig::default().with_paths(512).with_seed(42),
        &market,
        &berm_trades,
        &exposure_times,
    )
    .expect("Bermudan SIMD 512");

    assert_eq!(
        berm_16.diagnostics.prefix_tape_ops,
        berm_128.diagnostics.prefix_tape_ops
    );
    assert_eq!(
        berm_16.diagnostics.prefix_tape_ops,
        berm_512.diagnostics.prefix_tape_ops
    );
    let chunk_budget =
        (berm_16.diagnostics.peak_tape_ops - berm_16.diagnostics.prefix_tape_ops).max(1);
    assert!(
        berm_512.diagnostics.peak_tape_ops
            <= berm_512.diagnostics.prefix_tape_ops + 3 * chunk_budget,
        "Bermudan SIMD peak_tape_ops ({}) must remain O(N_prefix + N_steps) independent of n_paths (prefix={}, 16-path peak={})",
        berm_512.diagnostics.peak_tape_ops,
        berm_512.diagnostics.prefix_tape_ops,
        berm_16.diagnostics.peak_tape_ops
    );
}

// ---------------------------------------------------------------------------
// Test 6: SimdTapeScope::rollback_on_err Zero-Leak Check on Error Paths
// ---------------------------------------------------------------------------

#[test]
fn test6_simd_tape_scope_rollback_on_err_zero_leak() {
    let market = usd_eur_market(None);
    let trades = analytical_multiccy_trades();
    let exposure_times = vec![0.5, 1.0, 2.0];
    let config = CgXvaConfig::default().with_paths(19);

    // 1. No active SIMD tape leaks after standalone success or error.
    assert!(SimdTapeScope::try_with_active(|t| t.len()).is_none());
    assert!(try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, &exposure_times).is_ok());
    assert!(SimdTapeScope::try_with_active(|t| t.len()).is_none());
    assert!(
        try_compute_cg_xva_simd_aad_greeks(
            &CgXvaConfig::default().with_paths(0),
            &market,
            &trades,
            &exposure_times,
        )
        .is_err()
    );
    assert!(SimdTapeScope::try_with_active(|t| t.len()).is_none());

    // 2. Nested inside an active outer SimdTapeScope with ops, mark, and accumulated prefix adjoints.
    let guard = SimdTapeScope::guard();
    let anchor = SimdTapeScope::input_splat(0.04);
    let base_expr = anchor * 3.0 + TapeVar8::from_f64(1.0);
    SimdTapeScope::set_mark();
    let len_before = SimdTapeScope::with_active(|t| t.len());
    let mark_before = SimdTapeScope::with_active(|t| t.mark());

    // Accumulate a known batch into the outer tape's prefix accumulator.
    let batch_out = base_expr * TapeVar8::from_simd(F64x8::splat(2.0));
    SimdTapeScope::propagate_to_mark(batch_out);
    SimdTapeScope::rewind_to_mark();
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);

    // 2a. Valid nested SIMD AAD call leaves outer tape length and mark untouched.
    assert!(try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, &exposure_times).is_ok());
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);
    assert_eq!(SimdTapeScope::with_active(|t| t.mark()), mark_before);

    // 2b. Validation / Pass-1 error paths: negative hazard, zero paths, bad Bermudan, non-PSD corr, NaN rate.
    let mut bad_hazard = market.clone();
    bad_hazard.cpty_hazard.hazard_rates[0] = -0.01;
    assert!(
        try_compute_cg_xva_simd_aad_greeks(&config, &bad_hazard, &trades, &exposure_times).is_err()
    );
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);
    assert_eq!(SimdTapeScope::with_active(|t| t.mark()), mark_before);

    let bad_berm = vec![CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
        0,
        1_000_000.0,
        0.03,
        vec![2.0, 1.0],
        vec![2.5, 3.0],
        vec![0.5, 0.5],
        true,
        BermudanSettlement::Physical,
    ))];
    assert!(
        try_compute_cg_xva_simd_aad_greeks(&config, &market, &bad_berm, &exposure_times).is_err()
    );
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);

    let mut bad_corr = market.clone();
    bad_corr.correlation = vec![
        vec![1.0, 0.99, 0.99],
        vec![0.99, 1.0, -0.99],
        vec![0.99, -0.99, 1.0],
    ];
    assert!(
        try_compute_cg_xva_simd_aad_greeks(&config, &bad_corr, &trades, &exposure_times).is_err()
    );
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);

    let mut nan_rate = market.clone();
    nan_rate.zero_curves[0].zero_rates[1] = f64::NAN;
    assert!(
        try_compute_cg_xva_simd_aad_greeks(&config, &nan_rate, &trades, &exposure_times).is_err()
    );
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);

    // 2c. Bad IFT shape (pre-Pass-2 error) AND overflowing IFT Jacobian (post-Pass-2 error after SIMD tape run).
    let bad_ift = IftSystemSensitivity::from_matrices(
        &[1.0, 0.0, 0.0, 1.0],
        2,
        2,
        &[-1.0, 0.0, 0.0, -1.0],
        2,
    );
    assert!(
        try_compute_cg_xva_simd_aad_greeks_with_ift(
            &config,
            &market,
            &trades,
            &exposure_times,
            Some(CgXvaParPullback::zero_rates(&bad_ift)),
        )
        .is_err()
    );
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);
    assert_eq!(SimdTapeScope::with_active(|t| t.mark()), mark_before);

    // Finite, correctly shaped IFT system whose VJP overflows to Inf AFTER Pass 1 and Pass 2 complete.
    let mut overflow_j_theta = vec![0.0_f64; 8 * 8];
    let mut overflow_j_q = vec![0.0_f64; 8 * 8];
    for i in 0..8 {
        overflow_j_theta[i * 8 + i] = 1e-200;
        overflow_j_q[i * 8 + i] = -1e200;
    }
    let overflow_ift =
        IftSystemSensitivity::from_matrices(&overflow_j_theta, 8, 8, &overflow_j_q, 8);
    assert!(
        try_compute_cg_xva_simd_aad_greeks_with_ift(
            &config,
            &market,
            &trades,
            &exposure_times,
            Some(CgXvaParPullback::zero_rates(&overflow_ift)),
        )
        .is_err()
    );
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);
    assert_eq!(SimdTapeScope::with_active(|t| t.mark()), mark_before);

    // 2d. Caller rollback_on_err pushing extra ops + propagating before a failing SIMD AAD call
    //     must roll back ALL leaked ops, mark changes, and accumulator mutations.
    let failed: Result<(), ql_xva::CamAmcCubeError> = SimdTapeScope::rollback_on_err(|| {
        let scratch = (base_expr * base_expr).exp();
        SimdTapeScope::propagate_to_mark(scratch);
        assert!(SimdTapeScope::with_active(|t| t.len()) > len_before);
        try_compute_cg_xva_simd_aad_greeks_with_ift(
            &config,
            &market,
            &trades,
            &exposure_times,
            Some(CgXvaParPullback::zero_rates(&overflow_ift)),
        )?;
        Ok(())
    });
    assert!(failed.is_err());
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), len_before);
    assert_eq!(SimdTapeScope::with_active(|t| t.mark()), mark_before);

    // Verify outer tape's earlier accumulated adjoint is completely uncorrupted:
    // batch_out = 2 * (3 * anchor + 1) across 8 lanes => sum_lanes d/d(anchor) = 8 * 6 = 48.0.
    SimdTapeScope::propagate_mark_to_start();
    assert_close(
        SimdTapeScope::reduce_lanes_to_f64(anchor.idx),
        48.0,
        1e-14,
        1e-14,
        "outer tape preserved adjoint after rollback_on_err",
    );

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
    assert!(SimdTapeScope::try_with_active(|t| t.len()).is_none());
}

// ---------------------------------------------------------------------------
// Test 7: Near-Coincident Exposure Grid Rejection & Tape Hygiene
// ---------------------------------------------------------------------------

#[test]
fn test7_near_coincident_exposure_times_rejected_with_zero_tape_leak() {
    let market = usd_eur_market(None);
    let trades = vec![CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
        1,
        1_000_000.0,
        0.028,
        vec![1.0, 1.5],
        vec![1.5, 2.0, 2.5],
        vec![0.5, 0.5, 0.5],
        true,
        BermudanSettlement::Physical,
    ))];
    let config = CgXvaConfig::default().with_paths(64).with_seed(0xC01C_1D3E);

    let near_coincident_grids = [
        vec![0.5, 0.5 + 5e-13, 1.0, 1.5],
        vec![0.5, 0.5 + 1.49e-12, 1.0, 1.5],
        vec![0.0, 1e-12, 1.0],
    ];

    assert!(SimdTapeScope::try_with_active(|t| t.len()).is_none());
    assert!(TapeScope::try_with_active(|t| t.ops.len()).is_none());

    for bad_grid in &near_coincident_grids {
        assert_eq!(
            try_evaluate_cg_xva(&config, &market, &trades, bad_grid),
            Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid)),
        );
        assert_eq!(
            try_compute_cg_xva_aad_greeks(&config, &market, &trades, bad_grid),
            Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid)),
        );
        assert_eq!(
            try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &trades, bad_grid),
            Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid)),
        );
        assert_eq!(
            try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, bad_grid),
            Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid)),
        );
        assert!(matches!(
            try_fit_frozen_bermudan_policy(&config, &market, &trades, bad_grid),
            Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid)),
        ));
        assert!(SimdTapeScope::try_with_active(|t| t.len()).is_none());
        assert!(TapeScope::try_with_active(|t| t.ops.len()).is_none());
    }

    // Verify zero leaks on nested active SimdTapeScope and scalar TapeScope.
    let bad_grid = vec![0.5, 0.5 + 5e-13, 1.0, 1.5];
    let simd_guard = SimdTapeScope::guard();
    let s_in = SimdTapeScope::input_splat(2.0);
    let s_expr = s_in * 4.0 + TapeVar8::from_f64(1.0);
    SimdTapeScope::set_mark();
    let simd_len_before = SimdTapeScope::with_active(|t| t.len());
    let simd_mark_before = SimdTapeScope::with_active(|t| t.mark());
    assert_eq!(
        try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, &bad_grid),
        Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid)),
    );
    assert_eq!(SimdTapeScope::with_active(|t| t.len()), simd_len_before);
    assert_eq!(SimdTapeScope::with_active(|t| t.mark()), simd_mark_before);
    SimdTapeScope::propagate_to_mark(s_expr);
    SimdTapeScope::propagate_mark_to_start();
    assert_close(
        SimdTapeScope::reduce_lanes_to_f64(s_in.idx),
        32.0,
        1e-14,
        1e-14,
        "outer SIMD tape preserved after invalid exposure grid",
    );
    if let Some(mut tape) = simd_guard.stop() {
        tape.clear();
    }
    assert!(SimdTapeScope::try_with_active(|t| t.len()).is_none());

    let scalar_guard = TapeScope::guard();
    let t_in = TapeScope::with_active(|t| t.input(2.0));
    let t_expr = t_in * TapeVar::from_f64(4.0) + TapeVar::from_f64(1.0);
    let scalar_len_before = TapeScope::with_active(|t| {
        t.set_mark();
        t.ops.len()
    });
    assert_eq!(
        try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &trades, &bad_grid),
        Err(CamAmcCubeError::Cube(CubeError::InvalidTimeGrid)),
    );
    assert_eq!(
        TapeScope::with_active(|t| t.ops.len()),
        scalar_len_before,
        "outer scalar tape length unchanged after invalid exposure grid"
    );
    let adj = TapeScope::gradient_from(t_expr);
    assert_close(
        adj.adjoints[t_in.idx as usize],
        4.0,
        1e-14,
        1e-14,
        "outer scalar tape preserved after invalid exposure grid",
    );
    if let Some(mut tape) = scalar_guard.stop() {
        tape.clear();
    }
    assert!(TapeScope::try_with_active(|t| t.ops.len()).is_none());

    // A grid separated strictly beyond simulation clock resolution must succeed with full parity
    // and without collapsing first-bucket continuation EPE.
    let tight_valid_grid = vec![0.5, 0.5 + 2e-12, 1.0, 1.5];
    let tight_mono =
        try_compute_cg_xva_aad_greeks(&config, &market, &trades, &tight_valid_grid).unwrap();
    let tight_ckpt =
        try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &trades, &tight_valid_grid)
            .unwrap();
    let tight_simd =
        try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, &tight_valid_grid).unwrap();

    assert!(tight_simd.valuation.discounted_epe[0] > 100.0);
    assert_close(
        tight_simd.valuation.discounted_epe[0],
        tight_simd.valuation.discounted_epe[1],
        1e-4,
        1e-4,
        "tight valid grid preserves first-bucket EPE across 2e-12 step",
    );
    assert_valuations_close(
        &tight_simd.valuation,
        &tight_mono.valuation,
        1e-12,
        1e-12,
        "tight valid simd vs mono",
    );
    assert_gradient_bundles_close(
        &tight_simd.cva_gradients,
        &tight_mono.cva_gradients,
        1e-12,
        1e-12,
        "tight valid simd vs mono cva",
    );
    assert_gradient_bundles_close(
        &tight_simd.total_xva_gradients,
        &tight_mono.total_xva_gradients,
        1e-12,
        1e-12,
        "tight valid simd vs mono total_xva",
    );
    assert_gradient_bundles_close(
        &tight_ckpt.total_xva_gradients,
        &tight_mono.total_xva_gradients,
        1e-12,
        1e-12,
        "tight valid ckpt vs mono total_xva",
    );

    // Bracketed trade dates can still cause two valid exposure times (> time_tol apart) to
    // snap to the same simulation grid node; BermDate::exp_indices must populate both buckets.
    let bracket_trades = vec![
        trades[0].clone(),
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 0.0,
            fixed_rate: 0.04,
            start_time: 0.5 - 1.35e-12,
            payment_times: vec![1.0, 1.5],
            accruals: vec![0.5, 0.5],
            is_payer: true,
        }),
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 0.0,
            fixed_rate: 0.04,
            start_time: 0.5 + 0.9e-12,
            payment_times: vec![1.0, 1.5],
            accruals: vec![0.5, 0.5],
            is_payer: false,
        }),
    ];
    let bracket_grid = vec![0.5, 0.5 + 1.65e-12, 1.0, 1.5];
    let b_mono =
        try_compute_cg_xva_aad_greeks(&config, &market, &bracket_trades, &bracket_grid).unwrap();
    let b_ckpt = try_compute_cg_xva_checkpointed_aad_greeks(
        &config,
        &market,
        &bracket_trades,
        &bracket_grid,
    )
    .unwrap();
    let b_simd =
        try_compute_cg_xva_simd_aad_greeks(&config, &market, &bracket_trades, &bracket_grid)
            .unwrap();
    assert!(b_simd.valuation.discounted_epe[0] > 100.0);
    assert_close(
        b_simd.valuation.discounted_epe[0],
        b_simd.valuation.discounted_epe[1],
        1e-6,
        1e-4,
        "bracketed shared sim_k preserves both exposure buckets",
    );
    assert_valuations_close(
        &b_simd.valuation,
        &b_mono.valuation,
        1e-12,
        1e-12,
        "bracketed simd vs mono val",
    );
    assert_gradient_bundles_close(
        &b_simd.cva_gradients,
        &b_mono.cva_gradients,
        1e-12,
        1e-12,
        "bracketed simd vs mono cva",
    );
    assert_gradient_bundles_close(
        &b_simd.total_xva_gradients,
        &b_mono.total_xva_gradients,
        1e-12,
        1e-12,
        "bracketed simd vs mono total_xva",
    );
    assert_gradient_bundles_close(
        &b_ckpt.total_xva_gradients,
        &b_mono.total_xva_gradients,
        1e-12,
        1e-12,
        "bracketed ckpt vs mono total_xva",
    );
}

// ---------------------------------------------------------------------------
// Test 8: Sub-Tolerance First Exposure (0 < t_0 <= time_tol(0)) Bermudan AAD Parity
// ---------------------------------------------------------------------------

#[test]
fn test8_sub_tol_first_exposure_bermudan_t0_adjoint_parity() {
    let mut market = usd_eur_market(None);
    market.cpty_hazard.hazard_rates = vec![0.50, 0.50, 0.50];
    market.own_hazard.hazard_rates = vec![0.35, 0.35, 0.35];
    let config = CgXvaConfig::default().with_paths(19).with_seed(0x50B7_0100);
    let exposure_times = vec![1e-12, 2.0];

    // 1. Standalone EUR CashSettled & Physical Bermudans (positive EPE at t_0 = 1e-12 -> CVA, FCA, MVA).
    for (label, settlement) in [
        ("eur_cash_settled", BermudanSettlement::CashSettled),
        ("eur_physical", BermudanSettlement::Physical),
    ] {
        let trades = vec![CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
            1,
            5_000_000.0,
            0.025,
            vec![0.5, 1.0, 1.5],
            vec![1.0, 1.5, 2.0, 2.5],
            vec![0.5, 0.5, 0.5, 0.5],
            true,
            settlement,
        ))];

        let mono =
            try_compute_cg_xva_aad_greeks(&config, &market, &trades, &exposure_times).unwrap();
        let ckpt =
            try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &trades, &exposure_times)
                .unwrap();
        let simd =
            try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, &exposure_times).unwrap();
        let policy =
            try_fit_frozen_bermudan_policy(&config, &market, &trades, &exposure_times).unwrap();

        assert!(mono.valuation.cva > 0.0, "{label} positive CVA");
        assert!(mono.valuation.fca > 0.0, "{label} positive FCA");
        assert!(
            mono.cva_gradients.d_fx_spots[0].abs() > 0.0,
            "{label} non-zero d(CVA)/d(fx_spot)"
        );
        assert!(
            mono.cva_gradients.d_zero_rates[1]
                .iter()
                .any(|&g| g.abs() > 0.0),
            "{label} non-zero d(CVA)/d(EUR_zero)"
        );

        assert_valuations_close(
            &simd.valuation,
            &mono.valuation,
            1e-12,
            1e-14,
            &format!("{label} simd vs mono val"),
        );
        assert_valuations_close(
            &ckpt.valuation,
            &mono.valuation,
            1e-12,
            1e-14,
            &format!("{label} ckpt vs mono val"),
        );
        assert_gradient_bundles_close(
            &simd.cva_gradients,
            &mono.cva_gradients,
            1e-12,
            1e-20,
            &format!("{label} simd vs mono cva"),
        );
        assert_gradient_bundles_close(
            &ckpt.cva_gradients,
            &mono.cva_gradients,
            1e-12,
            1e-20,
            &format!("{label} ckpt vs mono cva"),
        );
        assert_gradient_bundles_close(
            &simd.total_xva_gradients,
            &mono.total_xva_gradients,
            1e-12,
            1e-14,
            &format!("{label} simd vs mono total_xva"),
        );
        assert_gradient_bundles_close(
            &ckpt.total_xva_gradients,
            &mono.total_xva_gradients,
            1e-12,
            1e-14,
            &format!("{label} ckpt vs mono total_xva"),
        );
        assert_gradient_bundles_close(
            &simd.t0_mtm_gradients,
            &ckpt.t0_mtm_gradients,
            1e-12,
            1e-12,
            &format!("{label} simd vs ckpt t0_mtm"),
        );

        // Frozen-policy central FD on fx_spot and EUR zero curve for both CVA and total_xva.
        // With clean P&L cashflows added back, both Physical and CashSettled Bermudans have
        // smooth, genuinely stochastic post-exercise clean P&L and smooth MVA derivatives.
        let cfg_fd_tot = config.clone();
        let h_fx = 1e-5;
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        m_up.fx_spots[0] += h_fx;
        m_dn.fx_spots[0] -= h_fx;
        let v_up = try_evaluate_cg_xva_with_frozen_policy(
            &config,
            &m_up,
            &trades,
            &exposure_times,
            &policy,
        )
        .unwrap();
        let v_dn = try_evaluate_cg_xva_with_frozen_policy(
            &config,
            &m_dn,
            &trades,
            &exposure_times,
            &policy,
        )
        .unwrap();
        let v_up_tot = try_evaluate_cg_xva_with_frozen_policy(
            &cfg_fd_tot,
            &m_up,
            &trades,
            &exposure_times,
            &policy,
        )
        .unwrap();
        let v_dn_tot = try_evaluate_cg_xva_with_frozen_policy(
            &cfg_fd_tot,
            &m_dn,
            &trades,
            &exposure_times,
            &policy,
        )
        .unwrap();
        let fd_cva_fx = (v_up.cva - v_dn.cva) / (2.0 * h_fx);
        let fd_tot_fx = (v_up_tot.total_xva - v_dn_tot.total_xva) / (2.0 * h_fx);
        assert_close(
            simd.cva_gradients.d_fx_spots[0],
            fd_cva_fx,
            1e-6,
            1e-15,
            &format!("{label} simd vs fd cva fx_spot"),
        );
        assert_close(
            ckpt.cva_gradients.d_fx_spots[0],
            fd_cva_fx,
            1e-6,
            1e-15,
            &format!("{label} ckpt vs fd cva fx_spot"),
        );
        assert_close(
            simd.total_xva_gradients.d_fx_spots[0],
            fd_tot_fx,
            1e-6,
            1e-12,
            &format!("{label} simd vs fd total_xva fx_spot"),
        );
        assert_close(
            ckpt.total_xva_gradients.d_fx_spots[0],
            fd_tot_fx,
            1e-6,
            1e-12,
            &format!("{label} ckpt vs fd total_xva fx_spot"),
        );

        let h_z = 1e-5;
        let fd_cva_floor =
            1e-13_f64.max(8.0 * f64::EPSILON * mono.valuation.cva.abs() / (2.0 * h_z));
        let fd_tot_floor =
            1e-12_f64.max(8.0 * f64::EPSILON * mono.valuation.total_xva.abs() / (2.0 * h_z));
        for j in 0..market.zero_curves[1].zero_rates.len() {
            let (mut z_up, mut z_dn) = (market.clone(), market.clone());
            z_up.zero_curves[1].zero_rates[j] += h_z;
            z_dn.zero_curves[1].zero_rates[j] -= h_z;
            let vu = try_evaluate_cg_xva_with_frozen_policy(
                &config,
                &z_up,
                &trades,
                &exposure_times,
                &policy,
            )
            .unwrap();
            let vd = try_evaluate_cg_xva_with_frozen_policy(
                &config,
                &z_dn,
                &trades,
                &exposure_times,
                &policy,
            )
            .unwrap();
            let fd_cva_z = (vu.cva - vd.cva) / (2.0 * h_z);
            assert_close(
                simd.cva_gradients.d_zero_rates[1][j],
                fd_cva_z,
                1e-5,
                fd_cva_floor,
                &format!("{label} simd vs fd cva EUR_zero[{j}]"),
            );
            assert_close(
                ckpt.cva_gradients.d_zero_rates[1][j],
                fd_cva_z,
                1e-5,
                fd_cva_floor,
                &format!("{label} ckpt vs fd cva EUR_zero[{j}]"),
            );
            let vu_tot = try_evaluate_cg_xva_with_frozen_policy(
                &cfg_fd_tot,
                &z_up,
                &trades,
                &exposure_times,
                &policy,
            )
            .unwrap();
            let vd_tot = try_evaluate_cg_xva_with_frozen_policy(
                &cfg_fd_tot,
                &z_dn,
                &trades,
                &exposure_times,
                &policy,
            )
            .unwrap();
            let fd_tot_z = (vu_tot.total_xva - vd_tot.total_xva) / (2.0 * h_z);
            assert_close(
                simd.total_xva_gradients.d_zero_rates[1][j],
                fd_tot_z,
                1e-5,
                fd_tot_floor,
                &format!("{label} simd vs fd total_xva EUR_zero[{j}]"),
            );
            assert_close(
                ckpt.total_xva_gradients.d_zero_rates[1][j],
                fd_tot_z,
                1e-5,
                fd_tot_floor,
                &format!("{label} ckpt vs fd total_xva EUR_zero[{j}]"),
            );
        }
    }

    // 1b. EUR Physical Bermudan on [1e-12, 3.0] (post-maturity t_1 = 3.0 > 2.5) isolates the
    //     t_0 = 1e-12 Physical Bermudan CVA/FCA adjoints cleanly for full-precision FD on every EUR pillar.
    {
        let phys_trades = vec![CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
            1,
            5_000_000.0,
            0.025,
            vec![0.5, 1.0, 1.5],
            vec![1.0, 1.5, 2.0, 2.5],
            vec![0.5, 0.5, 0.5, 0.5],
            true,
            BermudanSettlement::Physical,
        ))];
        let post_mat_grid = vec![1e-12, 3.0];
        let mono =
            try_compute_cg_xva_aad_greeks(&config, &market, &phys_trades, &post_mat_grid).unwrap();
        let ckpt = try_compute_cg_xva_checkpointed_aad_greeks(
            &config,
            &market,
            &phys_trades,
            &post_mat_grid,
        )
        .unwrap();
        let simd =
            try_compute_cg_xva_simd_aad_greeks(&config, &market, &phys_trades, &post_mat_grid)
                .unwrap();
        let policy =
            try_fit_frozen_bermudan_policy(&config, &market, &phys_trades, &post_mat_grid).unwrap();
        assert!(mono.valuation.cva > 0.0);
        assert_gradient_bundles_close(
            &simd.cva_gradients,
            &mono.cva_gradients,
            1e-12,
            1e-20,
            "phys_post_mat simd vs mono cva",
        );
        assert_gradient_bundles_close(
            &ckpt.cva_gradients,
            &mono.cva_gradients,
            1e-12,
            1e-20,
            "phys_post_mat ckpt vs mono cva",
        );
        let h_z = 1e-6;
        for j in 0..market.zero_curves[1].zero_rates.len() {
            let (mut z_up, mut z_dn) = (market.clone(), market.clone());
            z_up.zero_curves[1].zero_rates[j] += h_z;
            z_dn.zero_curves[1].zero_rates[j] -= h_z;
            let vu = try_evaluate_cg_xva_with_frozen_policy(
                &config,
                &z_up,
                &phys_trades,
                &post_mat_grid,
                &policy,
            )
            .unwrap();
            let vd = try_evaluate_cg_xva_with_frozen_policy(
                &config,
                &z_dn,
                &phys_trades,
                &post_mat_grid,
                &policy,
            )
            .unwrap();
            assert_close(
                simd.cva_gradients.d_zero_rates[1][j],
                (vu.cva - vd.cva) / (2.0 * h_z),
                1e-5,
                1e-14,
                &format!("phys_post_mat simd vs fd cva EUR_zero[{j}]"),
            );
            assert_close(
                simd.total_xva_gradients.d_zero_rates[1][j],
                (vu.total_xva - vd.total_xva) / (2.0 * h_z),
                1e-5,
                1e-14,
                &format!("phys_post_mat simd vs fd total_xva EUR_zero[{j}]"),
            );
        }
    }

    // 2. Netting set with negative t_0 exposure (DVA + FBA + MVA active at t_0 = 1e-12) and CSA threshold.
    for (label, settlement, csa) in [
        ("neg_netting_cash", BermudanSettlement::CashSettled, None),
        ("neg_netting_phys", BermudanSettlement::Physical, None),
        (
            "neg_netting_phys_csa_unclamped",
            BermudanSettlement::Physical,
            Some(5_000_000.0),
        ),
        (
            "neg_netting_phys_csa_clamped",
            BermudanSettlement::Physical,
            Some(50_000.0),
        ),
    ] {
        let mut mkt = market.clone();
        mkt.csa_threshold = csa;
        let trades = vec![
            CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
                1,
                5_000_000.0,
                0.025,
                vec![0.5, 1.0, 1.5],
                vec![1.0, 1.5, 2.0, 2.5],
                vec![0.5, 0.5, 0.5, 0.5],
                true,
                settlement,
            )),
            // Off-market payer swap drives netting-set t_0 MtM negative so DVA & FBA are active at t_0.
            CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
                ccy_idx: 1,
                notional: 8_000_000.0,
                fixed_rate: 0.080,
                start_time: 0.0,
                payment_times: vec![0.5, 1.0, 1.5, 2.0, 2.5],
                accruals: vec![0.5, 0.5, 0.5, 0.5, 0.5],
                is_payer: true,
            }),
        ];

        let mono = try_compute_cg_xva_aad_greeks(&config, &mkt, &trades, &exposure_times).unwrap();
        let ckpt =
            try_compute_cg_xva_checkpointed_aad_greeks(&config, &mkt, &trades, &exposure_times)
                .unwrap();
        let simd =
            try_compute_cg_xva_simd_aad_greeks(&config, &mkt, &trades, &exposure_times).unwrap();

        assert!(mono.valuation.dva > 0.0, "{label} positive DVA");
        assert!(mono.valuation.fba > 0.0, "{label} positive FBA");
        assert!(mono.valuation.mva > 0.0, "{label} positive MVA");
        assert_valuations_close(
            &simd.valuation,
            &mono.valuation,
            1e-12,
            1e-12,
            &format!("{label} simd vs mono val"),
        );
        assert_gradient_bundles_close(
            &simd.cva_gradients,
            &mono.cva_gradients,
            1e-12,
            1e-14,
            &format!("{label} simd vs mono cva"),
        );
        assert_gradient_bundles_close(
            &ckpt.cva_gradients,
            &mono.cva_gradients,
            1e-12,
            1e-14,
            &format!("{label} ckpt vs mono cva"),
        );
        assert_gradient_bundles_close(
            &simd.total_xva_gradients,
            &mono.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("{label} simd vs mono total_xva"),
        );
        assert_gradient_bundles_close(
            &ckpt.total_xva_gradients,
            &mono.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("{label} ckpt vs mono total_xva"),
        );
    }

    // 3. Single-bucket t_0 = 1e-12 grid isolating pure DVA/FBA t_0 Bermudan adjoints (zero t_1 noise)
    //    verified directly against frozen-policy central FD on fx_spot and EUR zero curve.
    let single_t0 = vec![1e-12];
    let neg_trades = vec![
        CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
            1,
            5_000_000.0,
            0.025,
            vec![0.5, 1.0, 1.5],
            vec![1.0, 1.5, 2.0, 2.5],
            vec![0.5, 0.5, 0.5, 0.5],
            true,
            BermudanSettlement::CashSettled,
        )),
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 1,
            notional: 8_000_000.0,
            fixed_rate: 0.080,
            start_time: 0.0,
            payment_times: vec![0.5, 1.0, 1.5, 2.0, 2.5],
            accruals: vec![0.5, 0.5, 0.5, 0.5, 0.5],
            is_payer: true,
        }),
    ];
    let mono_1 = try_compute_cg_xva_aad_greeks(&config, &market, &neg_trades, &single_t0).unwrap();
    let ckpt_1 =
        try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &neg_trades, &single_t0)
            .unwrap();
    let simd_1 =
        try_compute_cg_xva_simd_aad_greeks(&config, &market, &neg_trades, &single_t0).unwrap();
    let pol_1 = try_fit_frozen_bermudan_policy(&config, &market, &neg_trades, &single_t0).unwrap();
    assert!(mono_1.valuation.dva > 0.0 && mono_1.valuation.fba > 0.0);
    assert_gradient_bundles_close(
        &simd_1.total_xva_gradients,
        &mono_1.total_xva_gradients,
        1e-12,
        1e-20,
        "single_t0 neg simd vs mono total_xva",
    );
    assert_gradient_bundles_close(
        &ckpt_1.total_xva_gradients,
        &mono_1.total_xva_gradients,
        1e-12,
        1e-20,
        "single_t0 neg ckpt vs mono total_xva",
    );
    let h_fx = 1e-5;
    let (mut m_up, mut m_dn) = (market.clone(), market.clone());
    m_up.fx_spots[0] += h_fx;
    m_dn.fx_spots[0] -= h_fx;
    let vu =
        try_evaluate_cg_xva_with_frozen_policy(&config, &m_up, &neg_trades, &single_t0, &pol_1)
            .unwrap();
    let vd =
        try_evaluate_cg_xva_with_frozen_policy(&config, &m_dn, &neg_trades, &single_t0, &pol_1)
            .unwrap();
    let fd_tot_fx = (vu.total_xva - vd.total_xva) / (2.0 * h_fx);
    assert_close(
        simd_1.total_xva_gradients.d_fx_spots[0],
        fd_tot_fx,
        1e-6,
        1e-15,
        "single_t0 neg simd vs fd total_xva fx_spot",
    );
    assert_close(
        ckpt_1.total_xva_gradients.d_fx_spots[0],
        fd_tot_fx,
        1e-6,
        1e-15,
        "single_t0 neg ckpt vs fd total_xva fx_spot",
    );
}

// ---------------------------------------------------------------------------
// Test 9: Clean P&L Cashflow Add-Back Eliminates Ex-Cashflow MtM Jump Spike in MVA
// ---------------------------------------------------------------------------

#[test]
fn test9_clean_pnl_cashflow_addback_eliminates_mva_jump_spike() {
    let market = usd_eur_market(None);
    let fx_fwd = vec![CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1,
        5_000_000.0,
        1.10,
        2.0,
        true,
    ))];
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0];
    let config = CgXvaConfig::default().with_paths(256).with_seed(2026_1223);

    let val = try_evaluate_cg_xva(&config, &market, &fx_fwd, &exposure_times).unwrap();
    // Without adding back the t = 2.0 settlement cashflow, dV(2.0) = 0 - V(1.5) would have
    // std proportional to sqrt(1.5) instead of sqrt(0.5), causing an artificial ~1.73x spike
    // relative to the preceding 0.5Y intervals. Clean P&L keeps the maturity bucket smooth.
    let dim_pre = val.dynamic_im_profile[2];
    let dim_mat = val.dynamic_im_profile[3];
    assert!(dim_pre > 0.0 && dim_mat > 0.0);
    let ratio = dim_mat / dim_pre;
    assert!(
        (0.85..=1.20).contains(&ratio),
        "maturity-bucket DIM should stay smooth without ex-cashflow jump spike: dim_pre={dim_pre:.2}, dim_mat={dim_mat:.2}, ratio={ratio:.4}"
    );

    // Off-grid maturity (T = 1.75 inside (1.5, 2.0]) must still be simulated and yield exact
    // parity across monolithic, checkpointed, and 8-lane SIMD AAD.
    let offgrid_fx = vec![CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
        1,
        5_000_000.0,
        1.10,
        1.75,
        true,
    ))];
    let mono =
        try_compute_cg_xva_aad_greeks(&config, &market, &offgrid_fx, &exposure_times).unwrap();
    let ckpt =
        try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &offgrid_fx, &exposure_times)
            .unwrap();
    let simd =
        try_compute_cg_xva_simd_aad_greeks(&config, &market, &offgrid_fx, &exposure_times).unwrap();
    assert_valuations_close(&simd.valuation, &mono.valuation, 1e-12, 1e-12, "offgrid_fx");
    assert_gradient_bundles_close(
        &simd.total_xva_gradients,
        &ckpt.total_xva_gradients,
        1e-12,
        1e-12,
        "offgrid_fx simd vs ckpt",
    );
    assert_gradient_bundles_close(
        &simd.total_xva_gradients,
        &mono.total_xva_gradients,
        1e-12,
        1e-12,
        "offgrid_fx simd vs mono",
    );
}

#[test]
fn late_forward_swap_vega_survives_equal_rounded_lgm_loadings() {
    let mut market = usd_eur_market(None);
    market.zero_curves[0].zero_rates.fill(0.);
    market.ir_reversions[0] = 20.;
    let config = CgXvaConfig::default()
        .with_paths(9)
        .with_seed(0x5506)
        .with_mpor_years(0.);
    // The tiny fixed coupon keeps CVA on its active branch. The floating
    // coupon loads on H(3) - H(2), even though both endpoints round to 0.05.
    let trades = [CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 1e6,
        fixed_rate: -1e-18,
        start_time: 2.,
        payment_times: vec![3.],
        accruals: vec![1.],
        is_payer: true,
    })];
    for vol in [0., 1e-25] {
        market.ir_vols[0] = vol;
        let scalar =
            try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &trades, &[2.]).unwrap();
        let tiled = try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, &[2.]).unwrap();
        let expected = scalar.cva_gradients.d_ir_vols[0];
        assert!(expected.abs() > 0.1);
        assert_close(
            tiled.cva_gradients.d_ir_vols[0],
            expected,
            1e-11,
            0.,
            "late reset vega",
        );
    }
}

// ---------------------------------------------------------------------------
// Test 10: 8-Lane SIMD AAD IR/FX Vegas (< 1e-12 vs Scalar & Monolithic, < 1e-8 vs Central FD)
// ---------------------------------------------------------------------------

#[test]
fn test10_simd_aad_ir_and_fx_vegas_match_scalar_and_central_fd() {
    let market = usd_eur_gbp_market(vec![0.011, 0.009, 0.012], vec![0.10, 0.11]);
    let trades = vec![
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: 5_000_000.0,
            fixed_rate: 0.036,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            is_payer: true,
        }),
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 1,
            notional: 3_000_000.0,
            fixed_rate: 0.026,
            start_time: 0.5,
            payment_times: vec![1.5, 2.5],
            accruals: vec![1.0, 1.0],
            is_payer: false,
        }),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(2, 1_500_000.0, 1.28, 1.5, false)),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 2,
            domestic_notional: 2_500_000.0,
            foreign_notional: 2_000_000.0,
            start_time: 0.25,
            payment_times: vec![1.25, 2.25],
            accruals: vec![1.0, 1.0],
            domestic_leg: XccyLegKind::Floating { spread: 0.001 },
            foreign_leg: XccyLegKind::Fixed { rate: 0.042 },
            receive_foreign_leg: true,
            exchange_initial_notional: true,
            exchange_final_notional: true,
        }),
    ];
    let exposure_times = vec![0.25, 0.5, 1.0, 1.5, 2.0, 2.5];
    let config = CgXvaConfig::default().with_paths(29).with_seed(2026_2026);

    let mono = try_compute_cg_xva_aad_greeks(&config, &market, &trades, &exposure_times).unwrap();
    let ckpt =
        try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &trades, &exposure_times)
            .unwrap();
    let simd =
        try_compute_cg_xva_simd_aad_greeks(&config, &market, &trades, &exposure_times).unwrap();

    assert_eq!(simd.total_xva_gradients.d_ir_vols.len(), 3);
    assert_eq!(simd.total_xva_gradients.d_fx_vols.len(), 2);
    assert!(
        simd.total_xva_gradients
            .d_ir_vols
            .iter()
            .all(|&v| v.abs() > 1e-2),
        "all 3 IR vegas must be non-trivial: {:?}",
        simd.total_xva_gradients.d_ir_vols
    );
    assert!(
        simd.total_xva_gradients
            .d_fx_vols
            .iter()
            .all(|&v| v.abs() > 1e-2),
        "all 2 FX vegas must be non-trivial: {:?}",
        simd.total_xva_gradients.d_fx_vols
    );

    assert_gradient_bundles_close(
        &simd.cva_gradients,
        &ckpt.cva_gradients,
        1e-12,
        1e-12,
        "vega3ccy simd vs ckpt cva",
    );
    assert_gradient_bundles_close(
        &simd.total_xva_gradients,
        &ckpt.total_xva_gradients,
        1e-12,
        1e-12,
        "vega3ccy simd vs ckpt tot",
    );
    assert_gradient_bundles_close(
        &simd.total_xva_gradients,
        &mono.total_xva_gradients,
        1e-12,
        1e-12,
        "vega3ccy simd vs mono tot",
    );

    // Central FD (< 1e-8 relative tolerance) across every IR vol and FX vol!
    let h = 1e-6;
    for c in 0..market.ir_vols.len() {
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        m_up.ir_vols[c] += h;
        m_dn.ir_vols[c] -= h;
        let vu = try_evaluate_cg_xva(&config, &m_up, &trades, &exposure_times).unwrap();
        let vd = try_evaluate_cg_xva(&config, &m_dn, &trades, &exposure_times).unwrap();
        assert_close(
            simd.cva_gradients.d_ir_vols[c],
            (vu.cva - vd.cva) / (2.0 * h),
            1e-8,
            1e-4,
            &format!("FD ir_vol[{c}] cva"),
        );
        assert_close(
            simd.total_xva_gradients.d_ir_vols[c],
            (vu.total_xva - vd.total_xva) / (2.0 * h),
            1e-8,
            1e-4,
            &format!("FD ir_vol[{c}] total_xva"),
        );
    }
    for f in 0..market.fx_vols.len() {
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        m_up.fx_vols[f] += h;
        m_dn.fx_vols[f] -= h;
        let vu = try_evaluate_cg_xva(&config, &m_up, &trades, &exposure_times).unwrap();
        let vd = try_evaluate_cg_xva(&config, &m_dn, &trades, &exposure_times).unwrap();
        assert_close(
            simd.cva_gradients.d_fx_vols[f],
            (vu.cva - vd.cva) / (2.0 * h),
            1e-8,
            1e-4,
            &format!("FD fx_vol[{f}] cva"),
        );
        assert_close(
            simd.total_xva_gradients.d_fx_vols[f],
            (vu.total_xva - vd.total_xva) / (2.0 * h),
            1e-8,
            1e-4,
            &format!("FD fx_vol[{f}] total_xva"),
        );
    }
}

// ---------------------------------------------------------------------------
// Test 11: Pathwise Conditional Regression-DIM (8-Lane SIMD vs Scalar < 1e-12,
//          vs Central FD < 1e-8, and Strict O(1-Path) Peak Tape Ops)
// ---------------------------------------------------------------------------

#[test]
fn test11_conditional_regression_dim_simd_vs_scalar_fd_and_o1_tape() {
    let market = usd_eur_market(Some(120_000.0));
    let trades = analytical_multiccy_trades();
    let exposure_times = vec![0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];

    // 1. Parity across Chebyshev/Hermite/Monomial and non-multiples of 8 (n_paths = 29, 64).
    for (label, dim_mode, n_paths) in [
        (
            "cheb_deg2_n29",
            MvaDimMode::conditional_regression(),
            29_usize,
        ),
        (
            "hermite_deg2_n64",
            MvaDimMode::ConditionalRegression {
                regression_degree: 2,
                basis_kind: CamAmcBasisKind::Hermite,
                ridge_lambda: 1e-7,
            },
            64_usize,
        ),
        (
            "mono_deg1_n19",
            MvaDimMode::ConditionalRegression {
                regression_degree: 1,
                basis_kind: CamAmcBasisKind::Monomial,
                ridge_lambda: 1e-8,
            },
            19_usize,
        ),
    ] {
        let base_cfg = CgXvaConfig::default().with_paths(n_paths).with_seed(9911);
        let cfg_dim = base_cfg.clone().with_dim_mode(dim_mode);

        let mono =
            try_compute_cg_xva_aad_greeks(&cfg_dim, &market, &trades, &exposure_times).unwrap();
        let ckpt =
            try_compute_cg_xva_checkpointed_aad_greeks(&cfg_dim, &market, &trades, &exposure_times)
                .unwrap();
        let simd = try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim(
            &base_cfg,
            &market,
            &trades,
            &exposure_times,
            dim_mode,
            None,
        )
        .unwrap();

        assert!(simd.valuation.mva > 0.0, "{label} conditional-DIM MVA > 0");
        assert_valuations_close(&simd.valuation, &ckpt.valuation, 1e-12, 1e-12, label);
        assert_valuations_close(&simd.valuation, &mono.valuation, 1e-12, 1e-12, label);
        assert_gradient_bundles_close(
            &simd.cva_gradients,
            &ckpt.cva_gradients,
            1e-12,
            1e-12,
            &format!("{label} simd vs ckpt cva"),
        );
        assert_gradient_bundles_close(
            &simd.total_xva_gradients,
            &ckpt.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("{label} simd vs ckpt tot"),
        );
        assert_gradient_bundles_close(
            &simd.total_xva_gradients,
            &mono.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("{label} simd vs mono tot"),
        );
    }

    // 2. Central FD (< 1e-8 relative tolerance) across zero rates, FX spot, IR vols, FX vol,
    //    and IM funding spread for ConditionalRegression DIM (verifying BOTH target and
    //    basis-state derivatives!).
    let dim_mode = MvaDimMode::conditional_regression();
    let cfg_fd = CgXvaConfig::default()
        .with_paths(32)
        .with_seed(7733)
        .with_dim_mode(dim_mode);
    let simd = CgXvaEngine::new(CgXvaConfig::default().with_paths(32).with_seed(7733))
        .try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim(
            &market,
            &trades,
            &exposure_times,
            dim_mode,
            None,
        )
        .unwrap();
    let h = 1e-6;
    for c in 0..market.zero_curves.len() {
        for j in 0..market.zero_curves[c].zero_rates.len() {
            let (mut m_up, mut m_dn) = (market.clone(), market.clone());
            m_up.zero_curves[c].zero_rates[j] += h;
            m_dn.zero_curves[c].zero_rates[j] -= h;
            let vu = try_evaluate_cg_xva(&cfg_fd, &m_up, &trades, &exposure_times).unwrap();
            let vd = try_evaluate_cg_xva(&cfg_fd, &m_dn, &trades, &exposure_times).unwrap();
            assert_close(
                simd.total_xva_gradients.d_zero_rates[c][j],
                (vu.total_xva - vd.total_xva) / (2.0 * h),
                1e-8,
                1e-4,
                &format!("cond_dim FD dz[{c}][{j}]"),
            );
        }
    }
    {
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        m_up.fx_spots[0] += h;
        m_dn.fx_spots[0] -= h;
        let vu = try_evaluate_cg_xva(&cfg_fd, &m_up, &trades, &exposure_times).unwrap();
        let vd = try_evaluate_cg_xva(&cfg_fd, &m_dn, &trades, &exposure_times).unwrap();
        assert_close(
            simd.total_xva_gradients.d_fx_spots[0],
            (vu.total_xva - vd.total_xva) / (2.0 * h),
            1e-8,
            1e-4,
            "cond_dim FD dfx[0]",
        );
    }
    let h_vol = 5e-8;
    for c in 0..market.ir_vols.len() {
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        m_up.ir_vols[c] += h_vol;
        m_dn.ir_vols[c] -= h_vol;
        let vu = try_evaluate_cg_xva(&cfg_fd, &m_up, &trades, &exposure_times).unwrap();
        let vd = try_evaluate_cg_xva(&cfg_fd, &m_dn, &trades, &exposure_times).unwrap();
        assert_close(
            simd.total_xva_gradients.d_ir_vols[c],
            (vu.total_xva - vd.total_xva) / (2.0 * h_vol),
            1e-8,
            1e-4,
            &format!("cond_dim FD ir_vol[{c}]"),
        );
    }
    {
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        m_up.fx_vols[0] += h_vol;
        m_dn.fx_vols[0] -= h_vol;
        let vu = try_evaluate_cg_xva(&cfg_fd, &m_up, &trades, &exposure_times).unwrap();
        let vd = try_evaluate_cg_xva(&cfg_fd, &m_dn, &trades, &exposure_times).unwrap();
        assert_close(
            simd.total_xva_gradients.d_fx_vols[0],
            (vu.total_xva - vd.total_xva) / (2.0 * h_vol),
            1e-8,
            1e-4,
            "cond_dim FD fx_vol[0]",
        );
    }
    {
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        m_up.im_funding_spread += h;
        m_dn.im_funding_spread -= h;
        let vu = try_evaluate_cg_xva(&cfg_fd, &m_up, &trades, &exposure_times).unwrap();
        let vd = try_evaluate_cg_xva(&cfg_fd, &m_dn, &trades, &exposure_times).unwrap();
        assert_close(
            simd.total_xva_gradients.d_im_funding_spread,
            (vu.total_xva - vd.total_xva) / (2.0 * h),
            1e-8,
            1e-4,
            "cond_dim FD im_spread",
        );
    }

    // 3. Degree-0 ConditionalRegression on zero domestic IR vol matches UnconditionalGaussian MVA!
    let mut det_dom_market = market.clone();
    det_dom_market.ir_vols[0] = 0.0;
    let deg0 = MvaDimMode::ConditionalRegression {
        regression_degree: 0,
        basis_kind: CamAmcBasisKind::Chebyshev,
        ridge_lambda: 1e-8,
    };
    let uncond = try_evaluate_cg_xva(
        &CgXvaConfig::default().with_paths(32).with_seed(101),
        &det_dom_market,
        &trades,
        &exposure_times,
    )
    .unwrap();
    let cond0 = try_evaluate_cg_xva(
        &CgXvaConfig::default()
            .with_paths(32)
            .with_seed(101)
            .with_dim_mode(deg0),
        &det_dom_market,
        &trades,
        &exposure_times,
    )
    .unwrap();
    assert_close(cond0.mva, uncond.mva, 1e-12, 1e-12, "deg0 vs uncond MVA");

    // 4. Strict O(1-path) peak tape ops under ConditionalRegression (n_paths = 16 vs 128 vs 512)!
    let r16 = try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim(
        &CgXvaConfig::default().with_paths(16).with_seed(42),
        &market,
        &trades,
        &exposure_times,
        dim_mode,
        None,
    )
    .unwrap();
    let r128 = try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim(
        &CgXvaConfig::default().with_paths(128).with_seed(42),
        &market,
        &trades,
        &exposure_times,
        dim_mode,
        None,
    )
    .unwrap();
    let r512 = try_compute_cg_xva_simd_aad_greeks_with_vega_and_dim(
        &CgXvaConfig::default().with_paths(512).with_seed(42),
        &market,
        &trades,
        &exposure_times,
        dim_mode,
        None,
    )
    .unwrap();
    assert_eq!(
        r16.diagnostics.prefix_tape_ops,
        r128.diagnostics.prefix_tape_ops
    );
    assert_eq!(
        r16.diagnostics.prefix_tape_ops,
        r512.diagnostics.prefix_tape_ops
    );
    assert_eq!(
        r16.diagnostics.peak_tape_ops,
        r128.diagnostics.peak_tape_ops
    );
    assert_eq!(
        r16.diagnostics.peak_tape_ops,
        r512.diagnostics.peak_tape_ops
    );

    // 5. Bermudan + ConditionalRegression parity vs scalar checkpointed AAD (< 1e-12).
    let berm_trades = full_portfolio_with_bermudans();
    let berm_cfg = CgXvaConfig::default()
        .with_paths(29)
        .with_seed(4242)
        .with_dim_mode(dim_mode);
    let b_ckpt = try_compute_cg_xva_checkpointed_aad_greeks(
        &berm_cfg,
        &market,
        &berm_trades,
        &exposure_times,
    )
    .unwrap();
    let b_simd =
        try_compute_cg_xva_simd_aad_greeks(&berm_cfg, &market, &berm_trades, &exposure_times)
            .unwrap();
    assert_valuations_close(
        &b_simd.valuation,
        &b_ckpt.valuation,
        1e-12,
        1e-12,
        "berm cond_dim",
    );
    assert_gradient_bundles_close(
        &b_simd.total_xva_gradients,
        &b_ckpt.total_xva_gradients,
        1e-12,
        1e-12,
        "berm cond_dim tot",
    );
    assert_gradient_bundles_close(
        &b_simd.t0_mtm_gradients,
        &b_ckpt.t0_mtm_gradients,
        1e-12,
        1e-12,
        "berm cond_dim t0",
    );
}
