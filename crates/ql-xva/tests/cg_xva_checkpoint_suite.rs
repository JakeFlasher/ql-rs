use ql_ad::{IftSystemSensitivity, Real, TapeScope, TapeVar};
use ql_curves::{DiscountedIrsMultiHelper, IrsSwapInstrument, MultiCurveSystem};
use ql_time::{Date, DayCounter, Frequency};
use ql_xva::{
    BermudanSettlement, CamAmcBasisKind, CamAmcBermudanSwaption, CamAmcCubeError,
    CamBermudanSwaption, CamConstNotionalXccyFixedFloat, CamFxForward, CamPathGenerator,
    CamVanillaSwap, CgXvaConfig, CgXvaEngine, CgXvaGradientBundle, CgXvaHazardCurveSpec,
    CgXvaMarketInputs, CgXvaParPullback, CgXvaTradeSpec, CgXvaZeroCurveSpec, MvaDimMode,
    XccyLegKind, try_compute_cg_xva_aad_greeks, try_compute_cg_xva_checkpointed_aad_greeks,
    try_compute_cg_xva_checkpointed_aad_greeks_with_ift,
    try_compute_cg_xva_enhanced_simd_aad_greeks, try_compute_cg_xva_simd_aad_greeks,
    try_evaluate_cg_xva, try_evaluate_cg_xva_with_frozen_policy, try_fit_frozen_bermudan_policy,
    try_pullback_cg_xva_gradients_to_par_quotes,
};

fn assert_close(actual: f64, expected: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs().max(actual.abs()));
    assert!(
        diff.is_finite() && diff <= bound,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e}, bound={bound:.3e}"
    );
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
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(1, 2_000_000.0, 1.11, 2.0, true)),
        CgXvaTradeSpec::ConstNotionalXccy(CamConstNotionalXccyFixedFloat {
            foreign_ccy_idx: 1,
            domestic_notional: 3_300_000.0,
            foreign_notional: 3_000_000.0,
            start_time: 0.0,
            payment_times: vec![1.0, 2.0, 3.0],
            accruals: vec![1.0, 1.0, 1.0],
            domestic_leg: XccyLegKind::Floating { spread: 0.001 },
            foreign_leg: XccyLegKind::Fixed { rate: 0.028 },
            receive_foreign_leg: true,
            exchange_initial_notional: false,
            exchange_final_notional: true,
        }),
    ]
}

// ---------------------------------------------------------------------------
// Acceptance Test 1: Exact Agreement (< 1e-12) Monolithic vs Checkpointed
// ---------------------------------------------------------------------------

#[test]
fn test1_checkpointed_matches_monolithic_below_1e_12_across_csa_and_generators() {
    let trades = analytical_multiccy_trades();
    let grids: &[(&str, Vec<f64>)] = &[
        (
            "positive_start",
            vec![0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        ),
        ("t0_start", vec![0.0, 0.5, 1.0, 2.0, 3.0]),
    ];

    for (grid_label, exposure_times) in grids {
        for csa in [None, Some(120_000.0), Some(0.0)] {
            let market = usd_eur_market(csa);
            for generator in [
                CamPathGenerator::PhiloxAntithetic,
                CamPathGenerator::SobolQmc,
            ] {
                let config = CgXvaConfig::default()
                    .with_paths(128)
                    .with_seed(2026_1216)
                    .with_path_generator(generator)
                    .with_mpor_years(10.0 / 252.0);
                let tag = format!("{grid_label} csa={csa:?} {generator:?}");

                let mono = try_compute_cg_xva_aad_greeks(&config, &market, &trades, exposure_times)
                    .expect("monolithic AAD");
                let ckpt = try_compute_cg_xva_checkpointed_aad_greeks(
                    &config,
                    &market,
                    &trades,
                    exposure_times,
                )
                .expect("checkpointed AAD");

                // Primal agreement across CVA, DVA, FCA, FBA, MVA, TotalXVA, t0_mtm, and profiles.
                assert_close(
                    ckpt.valuation.t0_mtm,
                    mono.valuation.t0_mtm,
                    1e-12,
                    1e-12,
                    &format!("{tag} t0_mtm"),
                );
                assert_close(
                    ckpt.valuation.cva,
                    mono.valuation.cva,
                    1e-12,
                    1e-12,
                    &format!("{tag} cva"),
                );
                assert_close(
                    ckpt.valuation.dva,
                    mono.valuation.dva,
                    1e-12,
                    1e-12,
                    &format!("{tag} dva"),
                );
                assert_close(
                    ckpt.valuation.fca,
                    mono.valuation.fca,
                    1e-12,
                    1e-12,
                    &format!("{tag} fca"),
                );
                assert_close(
                    ckpt.valuation.fba,
                    mono.valuation.fba,
                    1e-12,
                    1e-12,
                    &format!("{tag} fba"),
                );
                assert_close(
                    ckpt.valuation.mva,
                    mono.valuation.mva,
                    1e-12,
                    1e-12,
                    &format!("{tag} mva"),
                );
                assert_close(
                    ckpt.valuation.total_xva,
                    mono.valuation.total_xva,
                    1e-12,
                    1e-12,
                    &format!("{tag} total_xva"),
                );
                for m in 0..exposure_times.len() {
                    assert_close(
                        ckpt.valuation.discounted_epe[m],
                        mono.valuation.discounted_epe[m],
                        1e-12,
                        1e-12,
                        &format!("{tag} epe[{m}]"),
                    );
                    assert_close(
                        ckpt.valuation.discounted_ene[m],
                        mono.valuation.discounted_ene[m],
                        1e-12,
                        1e-12,
                        &format!("{tag} ene[{m}]"),
                    );
                    assert_close(
                        ckpt.valuation.dynamic_im_profile[m],
                        mono.valuation.dynamic_im_profile[m],
                        1e-12,
                        1e-12,
                        &format!("{tag} dim[{m}]"),
                    );
                }

                // Exact (< 1e-12) gradient agreement across ALL zero, FX, hazard, and funding inputs.
                assert_gradient_bundles_close(
                    &ckpt.cva_gradients,
                    &mono.cva_gradients,
                    1e-12,
                    1e-12,
                    &format!("{tag} CVA"),
                );
                assert_gradient_bundles_close(
                    &ckpt.total_xva_gradients,
                    &mono.total_xva_gradients,
                    1e-12,
                    1e-12,
                    &format!("{tag} TotalXVA"),
                );
            }
        }
    }

    // Also verify edge regimes: single-currency domestic-only market, unit notional (literal
    // 1e-12 abs+rel check), n_paths=1 (zero variance), mpor_years=0, and empty netting set.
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
    let times = vec![0.5, 1.5, 2.5];
    for (cfg, trs, label) in [
        (
            CgXvaConfig::default().with_paths(64),
            unit_swap.as_slice(),
            "unit_dom_64",
        ),
        (
            CgXvaConfig::default().with_paths(1),
            unit_swap.as_slice(),
            "single_path_zero_var",
        ),
        (
            CgXvaConfig::default().with_paths(32).with_mpor_years(0.0),
            unit_swap.as_slice(),
            "zero_mpor",
        ),
        (
            CgXvaConfig::default().with_paths(16),
            &[][..],
            "empty_portfolio",
        ),
    ] {
        let mono = try_compute_cg_xva_aad_greeks(&cfg, &dom_market, trs, &times).unwrap();
        let ckpt =
            try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &dom_market, trs, &times).unwrap();
        assert_close(
            ckpt.valuation.cva,
            mono.valuation.cva,
            1e-12,
            1e-12,
            &format!("{label} cva"),
        );
        assert_close(
            ckpt.valuation.total_xva,
            mono.valuation.total_xva,
            1e-12,
            1e-12,
            &format!("{label} tot"),
        );
        assert_gradient_bundles_close(
            &ckpt.cva_gradients,
            &mono.cva_gradients,
            1e-12,
            1e-12,
            label,
        );
        assert_gradient_bundles_close(
            &ckpt.total_xva_gradients,
            &mono.total_xva_gradients,
            1e-12,
            1e-12,
            label,
        );
    }
}

// ---------------------------------------------------------------------------
// Acceptance Test 2: Peak-Tape-Node Independence (n_paths = 64 vs 4096)
// ---------------------------------------------------------------------------

#[test]
fn test2_peak_tape_nodes_independent_of_n_paths_64_vs_4096() {
    let market = usd_eur_market(Some(150_000.0));
    let trades = analytical_multiccy_trades();
    let exposure_times = vec![0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];

    let cfg_64 = CgXvaConfig::default().with_paths(64).with_seed(42);
    let cfg_512 = CgXvaConfig::default().with_paths(512).with_seed(42);
    let cfg_4096 = CgXvaConfig::default().with_paths(4096).with_seed(42);

    let rep_64 =
        try_compute_cg_xva_checkpointed_aad_greeks(&cfg_64, &market, &trades, &exposure_times)
            .expect("checkpointed 64 paths");
    let rep_512 =
        try_compute_cg_xva_checkpointed_aad_greeks(&cfg_512, &market, &trades, &exposure_times)
            .expect("checkpointed 512 paths");
    let rep_4096 =
        try_compute_cg_xva_checkpointed_aad_greeks(&cfg_4096, &market, &trades, &exposure_times)
            .expect("checkpointed 4096 paths");

    // Prefix and peak tape nodes are strictly identical across a 64x increase in n_paths.
    assert!(rep_64.prefix_tape_nodes > 0);
    assert!(rep_64.peak_tape_nodes > rep_64.prefix_tape_nodes);
    assert_eq!(rep_64.prefix_tape_nodes, rep_512.prefix_tape_nodes);
    assert_eq!(rep_64.prefix_tape_nodes, rep_4096.prefix_tape_nodes);
    assert_eq!(rep_64.peak_tape_nodes, rep_512.peak_tape_nodes);
    assert_eq!(rep_64.peak_tape_nodes, rep_4096.peak_tape_nodes);

    // Compare against monolithic tape growth to confirm massive O(1-path) memory compression.
    let mono_512 = try_compute_cg_xva_aad_greeks(&cfg_512, &market, &trades, &exposure_times)
        .expect("monolithic 512 paths");
    assert!(
        rep_4096.peak_tape_nodes * 50 < mono_512.tape_ops,
        "checkpointed 4096-path peak ({}) must be >50x smaller than monolithic 512-path tape ({})",
        rep_4096.peak_tape_nodes,
        mono_512.tape_ops
    );

    // Also verify O(N_prefix + N_steps) boundedness when a CamBermudanSwaption is included.
    let berm_trades = vec![CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
        0,
        5_000_000.0,
        0.036,
        vec![1.0, 2.0, 3.0],
        vec![2.0, 3.0, 4.0],
        vec![1.0, 1.0, 1.0],
        true,
        BermudanSettlement::Physical,
    ))];
    let berm_64 =
        try_compute_cg_xva_checkpointed_aad_greeks(&cfg_64, &market, &berm_trades, &exposure_times)
            .expect("bermudan 64 paths");
    let berm_4096 = try_compute_cg_xva_checkpointed_aad_greeks(
        &cfg_4096,
        &market,
        &berm_trades,
        &exposure_times,
    )
    .expect("bermudan 4096 paths");
    assert_eq!(berm_64.prefix_tape_nodes, berm_4096.prefix_tape_nodes);
    let single_path_budget = (berm_64.peak_tape_nodes - berm_64.prefix_tape_nodes).max(1);
    assert!(
        berm_4096.peak_tape_nodes <= berm_4096.prefix_tape_nodes + 3 * single_path_budget,
        "Bermudan peak_tape_nodes ({}) must stay O(N_prefix + N_steps) independent of n_paths (prefix={}, 64-path peak={})",
        berm_4096.peak_tape_nodes,
        berm_4096.prefix_tape_nodes,
        berm_64.peak_tape_nodes
    );
}

// ---------------------------------------------------------------------------
// Acceptance Test 3: CamBermudanSwaption Frozen-Policy Danskin AAD vs FD
// ---------------------------------------------------------------------------

#[test]
fn test3_cam_bermudan_swaption_danskin_aad_vs_central_fd_and_monolithic() {
    let market = usd_eur_market(None);
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
    let config = CgXvaConfig::default()
        .with_paths(256)
        .with_seed(2026_0911)
        .with_mpor_years(10.0 / 252.0);

    // Cover domestic Physical payer, domestic CashSettled receiver, and foreign EUR Physical payer.
    let cases: Vec<(&str, Vec<CgXvaTradeSpec>)> = vec![
        (
            "usd_physical_payer_and_cash_receiver",
            vec![
                CgXvaTradeSpec::BermudanSwaption(
                    CamBermudanSwaption::new(
                        0,
                        8_000_000.0,
                        0.036,
                        vec![1.0, 2.0, 3.0],
                        vec![2.0, 3.0, 4.0],
                        vec![1.0, 1.0, 1.0],
                        true,
                        BermudanSettlement::Physical,
                    )
                    .with_regression(CamAmcBasisKind::Chebyshev, 3, 1e-8),
                ),
                CgXvaTradeSpec::BermudanSwaption(
                    CamBermudanSwaption::new(
                        0,
                        4_000_000.0,
                        0.041,
                        vec![1.0, 2.0],
                        vec![2.0, 3.0, 4.0],
                        vec![1.0, 1.0, 1.0],
                        false,
                        BermudanSettlement::CashSettled,
                    )
                    .with_regression(CamAmcBasisKind::Hermite, 3, 1e-8),
                ),
            ],
        ),
        (
            "eur_foreign_physical_payer_with_usd_swap",
            vec![
                CgXvaTradeSpec::BermudanSwaption(
                    CamBermudanSwaption::new(
                        1,
                        6_000_000.0,
                        0.024,
                        vec![1.0, 2.0, 3.0],
                        vec![2.0, 3.0, 4.0],
                        vec![1.0, 1.0, 1.0],
                        true,
                        BermudanSettlement::Physical,
                    )
                    .with_regression(CamAmcBasisKind::Monomial, 2, 1e-8),
                ),
                CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
                    ccy_idx: 0,
                    notional: 2_000_000.0,
                    fixed_rate: 0.038,
                    start_time: 0.0,
                    payment_times: vec![1.0, 2.0, 3.0, 4.0],
                    accruals: vec![1.0, 1.0, 1.0, 1.0],
                    is_payer: false,
                }),
            ],
        ),
    ];

    for (label, trades) in &cases {
        let ckpt =
            try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, trades, &exposure_times)
                .expect("checkpointed Bermudan AAD");
        let mono = try_compute_cg_xva_aad_greeks(&config, &market, trades, &exposure_times)
            .expect("monolithic Bermudan AAD");
        let policy = try_fit_frozen_bermudan_policy(&config, &market, trades, &exposure_times)
            .expect("fit frozen Bermudan policy");

        assert!(
            ckpt.valuation.t0_mtm > 0.0,
            "{label} positive Bermudan value"
        );
        assert!(ckpt.valuation.cva > 0.0, "{label} positive CVA");
        assert!(ckpt.valuation.mva > 0.0, "{label} positive MVA");

        // 1. Checkpointed vs monolithic exact agreement (< 1e-12) even with Bermudan AMC trades.
        assert_close(
            ckpt.valuation.t0_mtm,
            mono.valuation.t0_mtm,
            1e-12,
            1e-12,
            &format!("{label} t0"),
        );
        assert_close(
            ckpt.valuation.cva,
            mono.valuation.cva,
            1e-12,
            1e-12,
            &format!("{label} cva"),
        );
        assert_close(
            ckpt.valuation.total_xva,
            mono.valuation.total_xva,
            1e-12,
            1e-12,
            &format!("{label} tot"),
        );
        assert_gradient_bundles_close(
            &ckpt.cva_gradients,
            &mono.cva_gradients,
            1e-12,
            1e-12,
            &format!("{label} CVA"),
        );
        assert_gradient_bundles_close(
            &ckpt.total_xva_gradients,
            &mono.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("{label} TotalXVA"),
        );

        // 2. Frozen-policy central FD vs Danskin AAD across EVERY market/credit/funding input.
        let h = 1e-6;
        let check_fd = |name: &str,
                        aad_t0: f64,
                        aad_cva: f64,
                        aad_tot: f64,
                        m_up: &CgXvaMarketInputs<f64>,
                        m_dn: &CgXvaMarketInputs<f64>| {
            let up = try_evaluate_cg_xva_with_frozen_policy(
                &config,
                m_up,
                trades,
                &exposure_times,
                &policy,
            )
            .unwrap();
            let dn = try_evaluate_cg_xva_with_frozen_policy(
                &config,
                m_dn,
                trades,
                &exposure_times,
                &policy,
            )
            .unwrap();
            assert_close(
                aad_t0,
                (up.t0_mtm - dn.t0_mtm) / (2.0 * h),
                1e-5,
                1e-4,
                &format!("{label} {name} t0"),
            );
            assert_close(
                aad_cva,
                (up.cva - dn.cva) / (2.0 * h),
                1e-5,
                1e-4,
                &format!("{label} {name} cva"),
            );
            assert_close(
                aad_tot,
                (up.total_xva - dn.total_xva) / (2.0 * h),
                1e-5,
                1e-4,
                &format!("{label} {name} tot"),
            );
        };

        for c in 0..market.zero_curves.len() {
            for j in 0..market.zero_curves[c].zero_rates.len() {
                let (mut m_up, mut m_dn) = (market.clone(), market.clone());
                m_up.zero_curves[c].zero_rates[j] += h;
                m_dn.zero_curves[c].zero_rates[j] -= h;
                check_fd(
                    &format!("dz[{c}][{j}]"),
                    ckpt.t0_mtm_gradients.d_zero_rates[c][j],
                    ckpt.cva_gradients.d_zero_rates[c][j],
                    ckpt.total_xva_gradients.d_zero_rates[c][j],
                    &m_up,
                    &m_dn,
                );
            }
        }
        {
            let (mut m_up, mut m_dn) = (market.clone(), market.clone());
            m_up.fx_spots[0] += h;
            m_dn.fx_spots[0] -= h;
            check_fd(
                "dfx[0]",
                ckpt.t0_mtm_gradients.d_fx_spots[0],
                ckpt.cva_gradients.d_fx_spots[0],
                ckpt.total_xva_gradients.d_fx_spots[0],
                &m_up,
                &m_dn,
            );
        }
        for j in 0..market.cpty_hazard.hazard_rates.len() {
            let (mut m_up, mut m_dn) = (market.clone(), market.clone());
            m_up.cpty_hazard.hazard_rates[j] += h;
            m_dn.cpty_hazard.hazard_rates[j] -= h;
            check_fd(
                &format!("dh_cpty[{j}]"),
                ckpt.t0_mtm_gradients.d_cpty_hazard_rates[j],
                ckpt.cva_gradients.d_cpty_hazard_rates[j],
                ckpt.total_xva_gradients.d_cpty_hazard_rates[j],
                &m_up,
                &m_dn,
            );
        }
        for j in 0..market.own_hazard.hazard_rates.len() {
            let (mut m_up, mut m_dn) = (market.clone(), market.clone());
            m_up.own_hazard.hazard_rates[j] += h;
            m_dn.own_hazard.hazard_rates[j] -= h;
            check_fd(
                &format!("dh_own[{j}]"),
                ckpt.t0_mtm_gradients.d_own_hazard_rates[j],
                ckpt.cva_gradients.d_own_hazard_rates[j],
                ckpt.total_xva_gradients.d_own_hazard_rates[j],
                &m_up,
                &m_dn,
            );
        }

        // 3. Full re-fitted LSMC central FD on parallel curve bump verifies Danskin envelope
        //    theorem on Bermudan t0_mtm (no policy freezing!).
        let h_env = 1e-6;
        let (mut m_up, mut m_dn) = (market.clone(), market.clone());
        for c in 0..market.zero_curves.len() {
            for r in &mut m_up.zero_curves[c].zero_rates {
                *r += h_env;
            }
            for r in &mut m_dn.zero_curves[c].zero_rates {
                *r -= h_env;
            }
        }
        let up_full = try_evaluate_cg_xva(&config, &m_up, trades, &exposure_times).unwrap();
        let dn_full = try_evaluate_cg_xva(&config, &m_dn, trades, &exposure_times).unwrap();
        let parallel_aad_t0: f64 = ckpt.t0_mtm_gradients.d_zero_rates.iter().flatten().sum();
        let parallel_fd_t0 = (up_full.t0_mtm - dn_full.t0_mtm) / (2.0 * h_env);
        assert_close(
            parallel_aad_t0,
            parallel_fd_t0,
            5e-4,
            1e-2,
            &format!("{label} Danskin envelope parallel t0_mtm"),
        );
    }

    // 4. Verify from_amc_bermudan, explicit forward swap_start_times, CSA threshold, and t0=0 grid.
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
    let mono_fwd =
        try_compute_cg_xva_aad_greeks(&config, &csa_market, &fwd_berm, &t0_grid).unwrap();
    let ckpt_fwd =
        try_compute_cg_xva_checkpointed_aad_greeks(&config, &csa_market, &fwd_berm, &t0_grid)
            .unwrap();
    assert_close(
        ckpt_fwd.valuation.total_xva,
        mono_fwd.valuation.total_xva,
        1e-12,
        1e-12,
        "fwd berm tot",
    );
    assert_gradient_bundles_close(
        &ckpt_fwd.total_xva_gradients,
        &mono_fwd.total_xva_gradients,
        1e-12,
        1e-12,
        "fwd berm csa t0=0",
    );
}

// ---------------------------------------------------------------------------
// Acceptance Test 4: Zero-to-Par DV01 Invariance via IftSystemSensitivity::vjp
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
fn test4_zero_to_par_dv01_invariance_via_ift_system_sensitivity_vjp() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let usd_quotes = [0.0420, 0.0405, 0.0390, 0.0380];
    let eur_quotes = [0.0285, 0.0275, 0.0265, 0.0260];
    let sys = bootstrap_usd_eur_system(ref_date, &usd_quotes, &eur_quotes);
    let market = market_from_multicurve(ref_date, &sys);
    let trades = analytical_multiccy_trades();
    let exposure_times = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];
    let engine = CgXvaEngine::new(CgXvaConfig::default().with_paths(128).with_seed(2026_0404));

    let report = engine
        .try_compute_cg_xva_checkpointed_aad_greeks_with_ift(
            &market,
            &trades,
            &exposure_times,
            Some(CgXvaParPullback::discount_factors(&sys.sensitivity)),
        )
        .expect("checkpointed AAD with MultiCurveSystem IFT par pullback");
    let par = report
        .par_quote_sensitivities
        .as_ref()
        .expect("par quote sensitivities present");
    assert_eq!(par.d_cva_d_par_quotes.len(), 8);
    assert_eq!(par.cva_par_dv01_1bp().len(), 8);
    assert_eq!(par.total_xva_par_dv01_1bp().len(), 8);
    assert_eq!(par.t0_mtm_par_dv01_1bp().len(), 8);

    // 1. Exact first-order invariance: delta_zero^T * delta_z == delta_par^T * delta_c_par
    //    across basis vectors and a dense non-parallel multi-currency curve twist.
    let delta_zero_cva: Vec<f64> = report
        .cva_gradients
        .d_zero_rates
        .iter()
        .flatten()
        .copied()
        .collect();
    let delta_zero_tot: Vec<f64> = report
        .total_xva_gradients
        .d_zero_rates
        .iter()
        .flatten()
        .copied()
        .collect();
    let delta_zero_t0: Vec<f64> = report
        .t0_mtm_gradients
        .d_zero_rates
        .iter()
        .flatten()
        .copied()
        .collect();

    let all_times: Vec<f64> = market
        .zero_curves
        .iter()
        .flat_map(|c| c.pillar_times.iter().copied())
        .collect();
    let all_dfs: Vec<f64> = sys.parameters.clone();

    let directions: Vec<Vec<f64>> = vec![
        vec![1e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0],
        vec![
            1e-4, 1.5e-4, -0.8e-4, 2.2e-4, -1.1e-4, 0.6e-4, 1.8e-4, -0.5e-4,
        ],
    ];
    for (idx, dc_par) in directions.iter().enumerate() {
        let d_df = sys.jvp(dc_par);
        // dz_k = -(1 / (t_k * D_k)) * dD_k
        let dz: Vec<f64> = d_df
            .iter()
            .zip(&all_times)
            .zip(&all_dfs)
            .map(|((&ddf, &t), &df)| -ddf / (t * df))
            .collect();

        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        assert_close(
            dot(&delta_zero_cva, &dz),
            dot(&par.d_cva_d_par_quotes, dc_par),
            1e-12,
            1e-12,
            &format!("CVA zero-to-par invariance dir {idx}"),
        );
        assert_close(
            dot(&delta_zero_tot, &dz),
            dot(&par.d_total_xva_d_par_quotes, dc_par),
            1e-12,
            1e-12,
            &format!("TotalXVA zero-to-par invariance dir {idx}"),
        );
        assert_close(
            dot(&delta_zero_t0, &dz),
            dot(&par.d_t0_mtm_d_par_quotes, dc_par),
            1e-12,
            1e-12,
            &format!("t0_mtm zero-to-par invariance dir {idx}"),
        );
    }

    // 2. End-to-end re-bootstrapped central FD verification against IFT par-quote pullback.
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
            .try_evaluate_cg_xva(&m_up, &trades, &exposure_times)
            .unwrap();
        let dn = engine
            .try_evaluate_cg_xva(&m_dn, &trades, &exposure_times)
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

    // 3. Direct ZeroRates + FullMarketZeroFxHazard IFT pullback invariance check (IR + FX + CDS).
    let n_full = 8 + 1 + 3 + 3; // 8 zero pillars + 1 FX spot + 3 cpty hazards + 3 own hazards
    let mut j_theta = vec![0.0_f64; n_full * n_full];
    let mut j_q = vec![0.0_f64; n_full * n_full];
    for i in 0..n_full {
        j_theta[i * n_full + i] = 1.0 + 0.05 * (i as f64);
        if i > 0 {
            j_theta[i * n_full + (i - 1)] = 0.15; // lower-triangular coupling across tenors/risks
        }
        j_q[i * n_full + i] = -1.0;
    }
    let full_ift = IftSystemSensitivity::from_matrices(&j_theta, n_full, n_full, &j_q, n_full);
    let par_full = report
        .try_pullback_to_par_quotes(
            &market,
            CgXvaParPullback::full_market_zero_fx_hazard(&full_ift),
        )
        .expect("full multi-asset IFT pullback");

    let dc_full: Vec<f64> = (0..n_full)
        .map(|i| 1e-4 * (((i * 7 + 3) % 11) as f64 - 5.0))
        .collect();
    let d_theta = full_ift.jvp(&dc_full);
    let mut g_full_tot = delta_zero_tot.clone();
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

    // 4. Direct ZeroRates and FullMarketDfFxHazard pullback invariance checks.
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
    let par_zero = report
        .try_pullback_to_par_quotes(&market, CgXvaParPullback::zero_rates(&zero_ift))
        .expect("ZeroRates pullback");
    let dc_z = vec![
        1e-4, -0.5e-4, 2e-4, 0.3e-4, -1.2e-4, 0.8e-4, 1.5e-4, -0.4e-4,
    ];
    let dz_direct = zero_ift.jvp(&dc_z);
    let lhs_z: f64 = delta_zero_tot
        .iter()
        .zip(&dz_direct)
        .map(|(a, b)| a * b)
        .sum();
    let rhs_z: f64 = par_zero
        .d_total_xva_d_par_quotes
        .iter()
        .zip(&dc_z)
        .map(|(a, b)| a * b)
        .sum();
    assert_close(lhs_z, rhs_z, 1e-12, 1e-12, "ZeroRates invariance");

    let par_df_full = report
        .try_pullback_to_par_quotes(
            &market,
            CgXvaParPullback::full_market_df_fx_hazard(&full_ift),
        )
        .expect("FullMarketDfFxHazard pullback");
    let mut dz_df_full = Vec::with_capacity(n_full);
    for i in 0..8 {
        dz_df_full.push(-d_theta[i] / (all_times[i] * all_dfs[i]));
    }
    dz_df_full.extend_from_slice(&d_theta[8..]);
    let lhs_dff: f64 = g_full_tot.iter().zip(&dz_df_full).map(|(a, b)| a * b).sum();
    let rhs_dff: f64 = par_df_full
        .d_total_xva_d_par_quotes
        .iter()
        .zip(&dc_full)
        .map(|(a, b)| a * b)
        .sum();
    assert_close(
        lhs_dff,
        rhs_dff,
        1e-12,
        1e-12,
        "FullMarketDfFxHazard invariance",
    );
}

#[test]
fn frozen_bermudan_replay_requires_the_original_contract_grid_and_stream() {
    let m = usd_eur_market(None);
    let cfg = CgXvaConfig::default().with_paths(16).with_seed(42);
    let dates = [0.5];
    let berm = CamBermudanSwaption::new(
        0,
        1e6,
        0.035,
        vec![1., 2.],
        vec![2., 3., 4.],
        vec![1.; 3],
        true,
        BermudanSettlement::Physical,
    );
    // A zero-value leg still inserts resets before exercise in the simulation grid.
    let extra = CamVanillaSwap {
        ccy_idx: 0,
        notional: 0.,
        fixed_rate: 0.035,
        start_time: 0.,
        payment_times: vec![0.125, 0.25, 0.375, 0.5],
        accruals: vec![0.125; 4],
        is_payer: true,
    };
    let trades = [
        CgXvaTradeSpec::BermudanSwaption(berm.clone()),
        CgXvaTradeSpec::VanillaSwap(extra.clone()),
    ];
    let policy = try_fit_frozen_bermudan_policy(&cfg, &m, &trades, &dates).unwrap();
    let replay = |c: &CgXvaConfig, book: &[CgXvaTradeSpec]| {
        try_evaluate_cg_xva_with_frozen_policy(c, &m, book, &dates, &policy)
    };
    let initial = replay(&cfg, &trades).unwrap();
    assert!(initial.t0_mtm > 0.);
    assert_eq!(
        initial,
        try_evaluate_cg_xva(&cfg, &m, &trades, &dates).unwrap()
    );

    let reject = |c: &CgXvaConfig, book: &[CgXvaTradeSpec]| {
        assert!(matches!(
            replay(c, book),
            Err(CamAmcCubeError::InvalidConfiguration(_))
        ));
    };
    reject(&cfg, &trades[..1]);
    let mut changed = trades.clone();
    let mut shifted = extra.clone();
    shifted.payment_times[0] = 0.12;
    changed[1] = CgXvaTradeSpec::VanillaSwap(shifted);
    reject(&cfg, &changed);
    for amended in [
        CamBermudanSwaption {
            notional: 0.,
            ..berm.clone()
        },
        CamBermudanSwaption {
            is_payer: false,
            ..berm.clone()
        },
        CamBermudanSwaption {
            fixed_rate: 0.03,
            ..berm.clone()
        },
        CamBermudanSwaption {
            accruals: vec![0.99, 1., 1.],
            ..berm.clone()
        },
    ] {
        changed = trades.clone();
        changed[0] = CgXvaTradeSpec::BermudanSwaption(amended);
        reject(&cfg, &changed);
    }
    reject(&cfg.clone().with_seed(43), &trades);
    reject(
        &cfg.clone().with_path_generator(CamPathGenerator::SobolQmc),
        &trades,
    );
    let mut bumped = m.clone();
    bumped.zero_curves[0].zero_rates[1] += 1e-4;
    let repriced =
        try_evaluate_cg_xva_with_frozen_policy(&cfg, &bumped, &trades, &dates, &policy).unwrap();
    assert_ne!(initial.t0_mtm, repriced.t0_mtm);
}

#[test]
fn conditional_dim_discards_failed_ridge_trials_on_the_aad_tape() {
    // Collinear factors make the first pivot test fail at the minimum ridge.
    let mut m = usd_eur_market(None);
    for curve in &mut m.zero_curves {
        curve.zero_rates.fill(0.04);
    }
    m.ir_vols.fill(0.011);
    m.ir_reversions.fill(0.05);
    m.fx_spots[0] = 1.;
    m.fx_vols[0] = 0.;
    m.correlation = vec![vec![1., 1., 0.], vec![1., 1., 0.], vec![0., 0., 1.]];
    let trades = [CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 1e6,
        fixed_rate: 0.035,
        start_time: 0.,
        payment_times: vec![1., 2., 3.],
        accruals: vec![1.; 3],
        is_payer: true,
    })];
    let price = |ridge_lambda| {
        let cfg = CgXvaConfig::default()
            .with_paths(32)
            .with_seed(0)
            .with_dim_mode(ql_xva::MvaDimMode::ConditionalRegression {
                regression_degree: 7,
                basis_kind: CamAmcBasisKind::Monomial,
                ridge_lambda,
            });
        try_compute_cg_xva_aad_greeks(&cfg, &m, &trades, &[0.5]).unwrap()
    };
    let retry = price(1e-12);
    let direct = price(1e-10);
    assert_eq!(retry.valuation, direct.valuation);
    assert_eq!(retry.total_xva_gradients, direct.total_xva_gradients);
    assert_eq!(retry.tape_ops, direct.tape_ops);
}

#[test]
fn finite_discount_pillar_pullbacks_survive_extreme_rates() {
    let mut m = usd_eur_market(None);
    let cfg = CgXvaConfig::default().with_paths(4);
    let mut g =
        try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &m, &analytical_multiccy_trades(), &[0.])
            .unwrap()
            .t0_mtm_gradients;
    let mut eye = [0.; 64];
    for i in 0..8 {
        eye[i * 9] = 1.;
    }
    let ift = IftSystemSensitivity::from_matrices(&eye, 8, 8, &eye, 8);
    let pb = CgXvaParPullback::discount_factors(&ift);
    // dD/dz = -t D. The two identity Jacobians in the IFT add a minus sign.
    m.zero_curves[0].zero_rates[..3].copy_from_slice(&[1440., -720., 500.]);
    g.d_zero_rates[0][..3].copy_from_slice(&[0.5 * (-720_f64).exp(), 700_f64.exp(), 0.]);
    let q = try_pullback_cg_xva_gradients_to_par_quotes(&g, &m, pb).unwrap();
    assert_close(q[0], 1., 1e-10, 0., "subnormal discount");
    assert_close(q[1], (-20_f64).exp(), 1e-14, 0., "subnormal reciprocal");
    assert_eq!(q[2], 0.);
    g.d_zero_rates[0][2] = 1.;
    assert!(matches!(
        try_pullback_cg_xva_gradients_to_par_quotes(&g, &m, pb),
        Err(CamAmcCubeError::NonFiniteValue(_))
    ));
}

#[test]
fn small_default_masses_preserve_cva_dva_and_vegas() {
    let mut market = usd_eur_market(None);
    market.cpty_hazard.hazard_rates = vec![1e-20, 3e-20, 4e-20];
    market.own_hazard.hazard_rates.fill(2e-20);
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(42);
    let ts = [0.5, 1.5, 2.];
    let trades = analytical_multiccy_trades();
    let value = |m: &CgXvaMarketInputs| try_evaluate_cg_xva(&cfg, m, &trades, &ts).unwrap();
    let cva =
        |epe: &[f64]| market.lgd_counterparty * (0.5 * epe[0] + 2. * epe[1] + 1.5 * epe[2]) * 1e-20;
    let v = value(&market);
    let expected_cva = cva(&v.discounted_epe);
    let expected_dva = market.lgd_own
        * (v.discounted_ene[0] + 2. * v.discounted_ene[1] + v.discounted_ene[2])
        * 1e-20;
    let bump = |h| {
        let mut m = market.clone();
        m.ir_vols[0] += h;
        cva(&value(&m).discounted_epe)
    };
    let vega = (bump(1e-6) - bump(-1e-6)) / 2e-6;
    assert!(expected_cva > 0. && expected_dva > 0. && vega != 0.);
    let mono = try_compute_cg_xva_aad_greeks(&cfg, &market, &trades, &ts).unwrap();
    let ck = try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &market, &trades, &ts).unwrap();
    let simd = try_compute_cg_xva_simd_aad_greeks(&cfg, &market, &trades, &ts).unwrap();
    let enhanced = try_compute_cg_xva_enhanced_simd_aad_greeks(
        &cfg,
        &market,
        &Default::default(),
        &Default::default(),
        &trades,
        &ts,
        None,
    )
    .unwrap();
    for (c, d, g) in [
        (mono.valuation.cva, mono.valuation.dva, mono.cva_gradients),
        (ck.valuation.cva, ck.valuation.dva, ck.cva_gradients),
        (simd.valuation.cva, simd.valuation.dva, simd.cva_gradients),
        (
            enhanced.valuation.cva,
            enhanced.valuation.dva,
            enhanced.cva_gradients.ext.base,
        ),
    ] {
        assert_close(c, expected_cva, 1e-13, 0., "CVA");
        assert_close(d, expected_dva, 1e-13, 0., "DVA");
        assert_close(g.d_ir_vols[0], vega, 1e-7, 0., "CVA IR vega");
    }
}

#[test]
fn dim_and_multicurrency_risks_scale_with_notional() {
    let m = usd_eur_market(None);
    let ts = [0.25, 0.5, 1., 1.5, 2.];
    for mode in [
        MvaDimMode::UnconditionalGaussian,
        MvaDimMode::conditional_regression(),
    ] {
        let cfg = CgXvaConfig::default()
            .with_paths(33)
            .with_seed(42)
            .with_dim_mode(mode);
        let trades = |n| {
            [CgXvaTradeSpec::FxForward(CamFxForward::from_strike(
                1, n, 1.11, 2., true,
            ))]
        };
        let base = try_compute_cg_xva_aad_greeks(&cfg, &m, &trades(1.), &ts).unwrap();
        assert!(base.valuation.mva > 0.);
        for n in [1e-180, 1e160] {
            let tr = trades(n);
            let mono = try_compute_cg_xva_aad_greeks(&cfg, &m, &tr, &ts).unwrap();
            let ck = try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &m, &tr, &ts).unwrap();
            let simd = try_compute_cg_xva_simd_aad_greeks(&cfg, &m, &tr, &ts).unwrap();
            let enhanced = try_compute_cg_xva_enhanced_simd_aad_greeks(
                &cfg,
                &m,
                &Default::default(),
                &Default::default(),
                &tr,
                &ts,
                None,
            )
            .unwrap();
            for (mva, g) in [
                (mono.valuation.mva, mono.total_xva_gradients),
                (ck.valuation.mva, ck.total_xva_gradients),
                (simd.valuation.mva, simd.total_xva_gradients),
                (
                    enhanced.valuation.mva,
                    enhanced.total_xva_gradients.ext.base,
                ),
            ] {
                let expected = &base.total_xva_gradients;
                assert_close(mva / n, base.valuation.mva, 1e-11, 0., "MVA");
                assert_close(
                    g.d_ir_vols[0] / n,
                    expected.d_ir_vols[0],
                    1e-10,
                    0.,
                    "USD vega",
                );
                assert_close(
                    g.d_ir_vols[1] / n,
                    expected.d_ir_vols[1],
                    1e-10,
                    0.,
                    "EUR vega",
                );
                assert_close(
                    g.d_fx_vols[0] / n,
                    expected.d_fx_vols[0],
                    1e-10,
                    0.,
                    "FX vega",
                );
                assert_close(
                    g.d_fx_spots[0] / n,
                    expected.d_fx_spots[0],
                    1e-10,
                    0.,
                    "FX delta",
                );
            }
        }
    }
}

#[test]
fn discounted_exposure_averages_do_not_overflow_and_invalid_marks_are_rejected() {
    let mut m = usd_eur_market(None);
    let cfg = CgXvaConfig::default().with_paths(16);
    let run = |m: &CgXvaMarketInputs, is_payer, notional, fixed_rate, t, offset| {
        let make = |is_payer| {
            CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
                ccy_idx: 0,
                notional,
                fixed_rate,
                start_time: 0.,
                payment_times: vec![1.],
                accruals: vec![1.],
                is_payer,
            })
        };
        let mut trades = vec![make(is_payer)];
        if offset {
            trades.push(make(!is_payer));
        }
        [
            try_evaluate_cg_xva(&cfg, m, &trades, &[t]),
            try_compute_cg_xva_aad_greeks(&cfg, m, &trades, &[t]).map(|r| r.valuation),
            try_compute_cg_xva_checkpointed_aad_greeks(&cfg, m, &trades, &[t]).map(|r| r.valuation),
            try_compute_cg_xva_simd_aad_greeks(&cfg, m, &trades, &[t]).map(|r| r.valuation),
        ]
    };
    m.zero_curves[0].zero_rates.fill(1.);
    let amount = 1e308 * (1. - (-1_f64).exp());
    for payer in [true, false] {
        for v in run(&m, payer, 1e308, 0., 0., false) {
            let v = v.unwrap();
            let sign = if payer { 1. } else { -1. };
            assert_close(v.t0_mtm, sign * amount, 1e-14, 0., "t=0 swap");
            assert_close(
                v.discounted_epe[0],
                if payer { amount } else { 0. },
                1e-14,
                0.,
                "EPE",
            );
            assert_close(
                v.discounted_ene[0],
                if payer { 0. } else { amount },
                1e-14,
                0.,
                "ENE",
            );
        }
    }
    // The discounted t=0 mark fits but the undiscounted settlement does
    // not, even for an offset pair. A NaN variance must not turn into zero IM.
    for offset in [false, true] {
        for v in run(&m, true, 1e308, 4., 1., offset) {
            assert!(matches!(v, Err(CamAmcCubeError::NonFiniteValue(_))));
        }
    }
    m.zero_curves[0].zero_rates.fill(-1000.);
    let _guard = TapeScope::guard();
    let _anchor = TapeScope::with_active(|t| t.input(1.));
    let before = TapeScope::with_active(|t| (t.ops.len(), t.mark()));
    for v in run(&m, true, 1e6, 0., 0., false) {
        assert!(matches!(v, Err(CamAmcCubeError::NonFiniteValue(_))));
    }
    assert_eq!(before, TapeScope::with_active(|t| (t.ops.len(), t.mark())));
}

// ---------------------------------------------------------------------------
// Acceptance Test 5: TapeScope::rollback_on_err Zero-Leak Check
// ---------------------------------------------------------------------------

#[test]
fn test5_tape_scope_rollback_on_err_zero_leak_on_invalid_inputs() {
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let market = usd_eur_market(None);
    let trades = analytical_multiccy_trades();
    let exposure_times = vec![0.5, 1.0, 2.0];
    let config = CgXvaConfig::default().with_paths(32);

    let guard = TapeScope::guard();
    let tv_anchor = TapeScope::with_active(|t| t.input(0.04));
    let _anchor_expr = tv_anchor * TapeVar::from_f64(3.0) + TapeVar::from_f64(1.0);
    TapeScope::with_active(|t| t.set_mark());
    let len_before = TapeScope::with_active(|t| t.ops.len());
    let mark_before = TapeScope::with_active(|t| t.mark());

    // 1. Valid nested checkpointed AAD call must leave outer tape length and mark intact.
    assert!(
        try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &trades, &exposure_times)
            .is_ok()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before);

    // 2. Invalid checkpointed inputs: negative hazard, zero paths, bad Bermudan, bad IFT shape.
    let mut bad_hazard = market.clone();
    bad_hazard.cpty_hazard.hazard_rates[0] = -0.01;
    assert!(
        try_compute_cg_xva_checkpointed_aad_greeks(&config, &bad_hazard, &trades, &exposure_times)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before);

    for paths in [0, usize::MAX] {
        let invalid = CgXvaConfig::default().with_paths(paths);
        assert!(try_evaluate_cg_xva(&invalid, &market, &trades, &exposure_times).is_err());
        assert!(
            try_fit_frozen_bermudan_policy(&invalid, &market, &trades, &exposure_times).is_err()
        );
        assert!(
            try_compute_cg_xva_checkpointed_aad_greeks(&invalid, &market, &trades, &exposure_times)
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before);
    }

    let bad_berm = vec![CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
        0,
        1_000_000.0,
        0.03,
        vec![2.0, 1.0], // non-increasing exercise dates -> InvalidTrade
        vec![2.5, 3.0],
        vec![0.5, 0.5],
        true,
        BermudanSettlement::Physical,
    ))];
    assert!(
        try_compute_cg_xva_checkpointed_aad_greeks(&config, &market, &bad_berm, &exposure_times)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before);

    let bad_ift = IftSystemSensitivity::from_matrices(
        &[1.0, 0.0, 0.0, 1.0],
        2,
        2,
        &[-1.0, 0.0, 0.0, -1.0],
        2,
    );
    assert!(
        try_compute_cg_xva_checkpointed_aad_greeks_with_ift(
            &config,
            &market,
            &trades,
            &exposure_times,
            Some(CgXvaParPullback::zero_rates(&bad_ift)),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before);

    // 3. Direct TapeVar calls failing AFTER curve/propagator TapeVar operations are pushed
    //    must roll back the active tape to the exact pre-call length and mark.
    let valid_berm = vec![CgXvaTradeSpec::BermudanSwaption(CamBermudanSwaption::new(
        0,
        1_000_000.0,
        0.035,
        vec![1.0, 2.0],
        vec![2.0, 3.0],
        vec![1.0, 1.0],
        true,
        BermudanSettlement::Physical,
    ))];
    let policy_64 = try_fit_frozen_bermudan_policy(
        &CgXvaConfig::default().with_paths(64),
        &market,
        &valid_berm,
        &exposure_times,
    )
    .unwrap();

    // Non-SPD correlation matrix passes validate_cg_inputs, builds ZeroCurves on active tape,
    // then fails CrossAssetModel::try_ir_fx -> TapeScope::rollback_on_err must restore tape!
    let tv_bad_corr_market = CgXvaMarketInputs {
        reference_date: ref_date,
        zero_curves: vec![
            CgXvaZeroCurveSpec {
                ccy: "USD".into(),
                pillar_times: vec![0.5, 1.0, 2.0],
                zero_rates: vec![
                    tv_anchor,
                    tv_anchor + TapeVar::from_f64(0.002),
                    tv_anchor + TapeVar::from_f64(0.004),
                ],
            },
            CgXvaZeroCurveSpec {
                ccy: "EUR".into(),
                pillar_times: vec![0.5, 1.0, 2.0],
                zero_rates: vec![
                    tv_anchor * TapeVar::from_f64(0.7),
                    tv_anchor * TapeVar::from_f64(0.75),
                    tv_anchor * TapeVar::from_f64(0.8),
                ],
            },
        ],
        ir_reversions: vec![0.05, 0.04],
        ir_vols: vec![0.01, 0.01],
        fx_spots: vec![TapeVar::from_f64(1.10)],
        fx_vols: vec![0.10],
        correlation: vec![
            vec![1.0, 0.99, 0.99],
            vec![0.99, 1.0, -0.99], // not positive semidefinite!
            vec![0.99, -0.99, 1.0],
        ],
        cpty_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0],
            hazard_rates: vec![TapeVar::from_f64(0.02), TapeVar::from_f64(0.025)],
        },
        own_hazard: CgXvaHazardCurveSpec {
            pillar_times: vec![1.0, 3.0],
            hazard_rates: vec![TapeVar::from_f64(0.01), TapeVar::from_f64(0.012)],
        },
        lgd_counterparty: TapeVar::from_f64(0.6),
        lgd_own: TapeVar::from_f64(0.6),
        funding_borrow_spread: TapeVar::from_f64(0.005),
        funding_lend_spread: TapeVar::from_f64(0.002),
        im_funding_spread: TapeVar::from_f64(0.004),
        csa_threshold: None,
    };

    let len_before_tv = TapeScope::with_active(|t| t.ops.len());
    let mark_before_tv = TapeScope::with_active(|t| t.mark());

    assert!(
        try_evaluate_cg_xva(&config, &tv_bad_corr_market, &valid_berm, &exposure_times).is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before_tv);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before_tv);

    // Mismatched frozen policy (64 paths vs 32 paths) must also roll back cleanly.
    assert!(
        try_evaluate_cg_xva_with_frozen_policy(
            &config,
            &tv_bad_corr_market,
            &valid_berm,
            &exposure_times,
            &policy_64,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before_tv);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before_tv);

    // Matching policy with non-SPD correlation fails after curve construction -> zero leak!
    assert!(
        try_evaluate_cg_xva_with_frozen_policy(
            &CgXvaConfig::default().with_paths(64),
            &tv_bad_corr_market,
            &valid_berm,
            &exposure_times,
            &policy_64,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), len_before_tv);
    assert_eq!(TapeScope::with_active(|t| t.mark()), mark_before_tv);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

// ---------------------------------------------------------------------------
// Regression Test 6: Exact MVA mean_dv Adjoint Pullback in Near-Zero / Flat-Vol Regimes
// ---------------------------------------------------------------------------

#[test]
fn test6_checkpointed_mva_mean_pullback_near_zero_and_flat_vol_parity() {
    let exposure_times = vec![0.5, 1.0, 2.0, 3.0];
    let path_counts = [8_usize, 16, 32, 49, 512];

    let usd_swap_10m = vec![CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
        ccy_idx: 0,
        notional: 10_000_000.0,
        fixed_rate: 0.034,
        start_time: 0.0,
        payment_times: vec![1.0, 2.0, 3.0, 4.0],
        accruals: vec![1.0, 1.0, 1.0, 1.0],
        is_payer: true,
    })];

    // 1. 2-ccy USD/EUR market with zero/tiny USD IR volatility while EUR IR and FX have normal vols.
    for vol_usd in [0.0_f64, 1e-16, 1e-14] {
        let mut market = usd_eur_market(None);
        market.ir_vols = vec![vol_usd, 0.009];
        market.fx_vols = vec![0.10];

        for n_paths in path_counts {
            let config = CgXvaConfig::default().with_paths(n_paths);
            let tag = format!("2ccy vol_usd={vol_usd:.1e} n_paths={n_paths}");
            let mono =
                try_compute_cg_xva_aad_greeks(&config, &market, &usd_swap_10m, &exposure_times)
                    .expect("monolithic AAD");
            let ckpt = try_compute_cg_xva_checkpointed_aad_greeks(
                &config,
                &market,
                &usd_swap_10m,
                &exposure_times,
            )
            .expect("checkpointed AAD");

            assert_close(
                ckpt.valuation.mva,
                mono.valuation.mva,
                1e-12,
                1e-12,
                &format!("{tag} mva"),
            );
            assert_close(
                ckpt.valuation.total_xva,
                mono.valuation.total_xva,
                1e-12,
                1e-12,
                &format!("{tag} total_xva"),
            );
            assert_gradient_bundles_close(
                &ckpt.cva_gradients,
                &mono.cva_gradients,
                1e-12,
                1e-12,
                &format!("{tag} CVA"),
            );
            assert_gradient_bundles_close(
                &ckpt.total_xva_gradients,
                &mono.total_xva_gradients,
                1e-12,
                1e-12,
                &format!("{tag} TotalXVA"),
            );
        }
    }

    // 2. 3-ccy USD/EUR/GBP flat-exposure market (all IR & FX vols zero).
    let ref_date = Date::from_ymd(2025, 1, 2).unwrap();
    let flat_3ccy_market = CgXvaMarketInputs {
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
        ir_vols: vec![0.0, 0.0, 0.0],
        fx_spots: vec![1.10, 1.27],
        fx_vols: vec![0.0, 0.0],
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
    };
    let trades_3ccy = vec![
        usd_swap_10m[0].clone(),
        CgXvaTradeSpec::FxForward(CamFxForward::from_strike(2, 3_000_000.0, 1.28, 2.0, true)),
    ];

    for n_paths in path_counts {
        let config = CgXvaConfig::default().with_paths(n_paths);
        let tag = format!("3ccy flat_vol n_paths={n_paths}");
        let mono = try_compute_cg_xva_aad_greeks(
            &config,
            &flat_3ccy_market,
            &trades_3ccy,
            &exposure_times,
        )
        .expect("monolithic 3ccy AAD");
        let ckpt = try_compute_cg_xva_checkpointed_aad_greeks(
            &config,
            &flat_3ccy_market,
            &trades_3ccy,
            &exposure_times,
        )
        .expect("checkpointed 3ccy AAD");

        assert_close(
            ckpt.valuation.mva,
            mono.valuation.mva,
            1e-12,
            1e-12,
            &format!("{tag} mva"),
        );
        assert_close(
            ckpt.valuation.total_xva,
            mono.valuation.total_xva,
            1e-12,
            1e-12,
            &format!("{tag} total_xva"),
        );
        assert_gradient_bundles_close(
            &ckpt.cva_gradients,
            &mono.cva_gradients,
            1e-12,
            1e-12,
            &format!("{tag} CVA"),
        );
        assert_gradient_bundles_close(
            &ckpt.total_xva_gradients,
            &mono.total_xva_gradients,
            1e-12,
            1e-12,
            &format!("{tag} TotalXVA"),
        );
    }
}

#[test]
fn opposing_swaps_leave_the_single_trade_price_and_aad_in_every_order() {
    let market = usd_eur_market(None);
    let times = [0., 0.5, 1., 1.5, 2., 2.5, 3., 4.];
    let cfg = CgXvaConfig::default().with_paths(17).with_seed(42);
    let swap = |n, payer| {
        CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: n,
            fixed_rate: 0.035,
            start_time: 0.,
            payment_times: vec![1., 2., 3., 4.],
            accruals: vec![1.; 4],
            is_payer: payer,
        })
    };
    let direct =
        try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &market, &[swap(1., true)], &times)
            .unwrap();
    assert!(direct.valuation.cva > 0. && direct.valuation.mva > 0.);
    for legs in [
        [swap(1e17, true), swap(1., true), swap(1e17, false)],
        [swap(1e17, true), swap(1e17, false), swap(1., true)],
        [swap(1., true), swap(1e17, true), swap(-1e17, true)],
    ] {
        let mono = try_compute_cg_xva_aad_greeks(&cfg, &market, &legs, &times).unwrap();
        let chk = try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &market, &legs, &times).unwrap();
        let simd = try_compute_cg_xva_simd_aad_greeks(&cfg, &market, &legs, &times).unwrap();
        for (price, cvag, totalg) in [
            (
                &mono.valuation,
                &mono.cva_gradients,
                &mono.total_xva_gradients,
            ),
            (&chk.valuation, &chk.cva_gradients, &chk.total_xva_gradients),
            (
                &simd.valuation,
                &simd.cva_gradients,
                &simd.total_xva_gradients,
            ),
        ] {
            assert_eq!(price, &direct.valuation);
            assert_gradient_bundles_close(
                cvag,
                &direct.cva_gradients,
                1e-11,
                1e-14,
                "residual CVA risk",
            );
            assert_gradient_bundles_close(
                totalg,
                &direct.total_xva_gradients,
                1e-11,
                1e-14,
                "residual total risk",
            );
        }
    }

    let mut mismatch = [swap(1., true), swap(1., false)];
    if let CgXvaTradeSpec::VanillaSwap(v) = &mut mismatch[1] {
        v.ccy_idx = 1;
    }
    // A common direction-free lookup key is insufficient for cancellation.
    assert!(
        try_evaluate_cg_xva(&cfg, &market, &mismatch, &times)
            .unwrap()
            .t0_mtm
            .abs()
            > 1e-3
    );
}

#[test]
fn single_coupon_retains_signed_reset_and_cash_below_discount_precision() {
    use ql_xva::{CgXvaBaseNettingCache, CgXvaEnhancedOptions, CgXvaMarketExtensions};
    let mut m = usd_eur_market(None);
    m.ir_vols.fill(0.);
    m.fx_vols.fill(0.);
    let cfg = CgXvaConfig::default().with_paths(9);
    let times = [0., 0.25, 1.];
    for r in [1e-20_f64, -1e-20, 1e-8, -1e-7] {
        m.zero_curves[0].zero_rates.fill(r);
        let x = 1e20;
        let tr = [CgXvaTradeSpec::VanillaSwap(CamVanillaSwap {
            ccy_idx: 0,
            notional: x,
            fixed_rate: 0.,
            start_time: 0.,
            payment_times: vec![1.],
            accruals: vec![1.],
            is_payer: true,
        })];
        let expected = -x * (-r).exp_m1();
        let mono = try_compute_cg_xva_aad_greeks(&cfg, &m, &tr, &times).unwrap();
        let chk = try_compute_cg_xva_checkpointed_aad_greeks(&cfg, &m, &tr, &times).unwrap();
        let simd = try_compute_cg_xva_simd_aad_greeks(&cfg, &m, &tr, &times).unwrap();
        for v in [&mono.valuation, &chk.valuation, &simd.valuation] {
            assert_close(v.t0_mtm, expected, 1e-13, 0., "initial mark");
            for i in [0, 1] {
                assert_close(
                    v.discounted_epe[i] - v.discounted_ene[i],
                    expected,
                    1e-13,
                    0.,
                    "live mark",
                );
            }
            assert_eq!(v.discounted_epe[2] + v.discounted_ene[2], 0.);
        }
        for g in [&chk.t0_mtm_gradients, &simd.t0_mtm_gradients] {
            assert_close(
                g.d_zero_rates[0][1],
                x * (-r).exp(),
                1e-13,
                0.,
                "discounted coupon delta",
            );
        }
        let cache = CgXvaBaseNettingCache::try_build(
            &cfg,
            &m,
            &CgXvaMarketExtensions::default(),
            &CgXvaEnhancedOptions::default(),
            &tr,
            &times,
        )
        .unwrap();
        for &amount in &cache.cf_base()[2 * cfg.n_paths..] {
            assert_close(amount, x * r.exp_m1(), 1e-13, 0., "realized coupon");
        }
    }
}
