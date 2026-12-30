//! Integration test suite for the 3-currency FX triangle local-correlation &
//! dual-currency exotic engine (`ql_fx::fx_triangle_local_corr`).
//!
//! Covers:
//! 1. Flat-smile cosine-law recovery & Stulz (1982) / Margrabe / quanto / corridor analytical limits.
//! 2. 3-leg self-consistency & exact FP conservation (`< 1e-12`) with `< 10 bps` implied-vol repricing
//!    across `EURJPY`, `USDJPY`, and `EURUSD` (via $\mathbb{Q}_0$ Margrabe) on VV and SABR smiles.
//! 3. 2D backward HV-ADI PDE vs 8-lane `F64x8` / `PhiloxRng` antithetic MC parity (`< 2.5 SE`)
//!    on cross-pair knock-outs (continuous & discrete), rainbows, composite/quanto baskets, and corridors.
//! 4. `Dual`, `Dual2`, and `TapeVar` 9-pillar 3-pair cross-vega & IFT implied-vol sensitivities vs
//!    central FD, arbitrage-diagnostic detection, smooth $C^2$ clamp checks, error contracts & zero tape leaks.

use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{DiscountCurve, FlatForwardCurve};
use ql_fx::{
    CalibratedFxTriangleLocalCorr, ConstantFxLocalVol, FxMarketSmileQuotes, FxSmileQuote,
    FxTriangleAdiConfig, FxTriangleCalibrationConfig, FxTriangleDiscountCurve, FxTriangleError,
    FxTriangleKnockOutDirection, FxTriangleMarket, FxTriangleMcConfig, FxTriangleNinePillarQuotes,
    FxTrianglePayoff, FxTriangleSmileBackend, FxVannaVolgaDupireSurface, MAX_TRIANGLE_GRID_CELLS,
    MAX_TRIANGLE_MC_PATHS, MAX_TRIANGLE_TIME_STEPS, RainbowKind, SabrFxDeltaConvention,
    SabrFxDeltaSmileSection, SabrFxDupireSurface, TriangleBarrierMonitoring,
    smooth_clamp_correlation, try_calibrate_and_price_triangle_from_quotes,
    try_calibrate_fx_triangle_local_corr, try_compute_fx_triangle_nine_pillar_risk,
    try_implied_black_vol_ift, try_price_corridor_digital_closed_form,
    try_price_fx_triangle_exotic_adi, try_price_fx_triangle_exotic_mc,
    try_price_margrabe_closed_form, try_price_quanto_cross_vanilla_closed_form,
    try_price_stulz_rainbow_closed_form, try_reprice_triangle_smiles_from_fp,
};
use ql_time::Date;

fn realistic_eur_usd_jpy_market() -> FxTriangleMarket<f64> {
    // C0 = JPY (0.5%), C1 = EUR (3.0%), C2 = USD (4.8%)
    // X = EURJPY = 162.0, Y = USDJPY = 150.0 => Z = EURUSD = 1.08
    FxTriangleMarket::try_from_flat_rates(162.0, 150.0, 0.005, 0.030, 0.048).unwrap()
}

fn realistic_eur_usd_jpy_quotes() -> FxTriangleNinePillarQuotes<f64> {
    // Implied ATM corr = (0.11^2 + 0.10^2 - 0.078^2) / (2 * 0.11 * 0.10) = 0.7280
    FxTriangleNinePillarQuotes {
        leg_x: FxSmileQuote {
            atm_vol: 0.110,
            rr_25d: -0.015,
            bf_25d: 0.0038,
        },
        leg_y: FxSmileQuote {
            atm_vol: 0.100,
            rr_25d: -0.010,
            bf_25d: 0.0032,
        },
        cross_z: FxSmileQuote {
            atm_vol: 0.078,
            rr_25d: -0.006,
            bf_25d: 0.0024,
        },
    }
}

// =============================================================================
// Test 1: Flat-Smile Cosine-Law & Stulz (1982) / Margrabe / Quanto / Corridor
// =============================================================================

#[test]
fn test_flat_smile_cosine_law_and_stulz_analytical_limit() {
    let market = realistic_eur_usd_jpy_market();
    let expiry = 1.0;

    // Test both positive-correlation and negative-correlation flat-smile triangles.
    for (sig_x, sig_y, sig_z) in [(0.12, 0.10, 0.09), (0.11, 0.09, 0.17)] {
        let expected_rho = (sig_x * sig_x + sig_y * sig_y - sig_z * sig_z) / (2.0 * sig_x * sig_y);
        let lv_x = ConstantFxLocalVol::try_new(sig_x).unwrap();
        let lv_y = ConstantFxLocalVol::try_new(sig_y).unwrap();
        let lv_z = ConstantFxLocalVol::try_new(sig_z).unwrap();

        let cal_cfg = FxTriangleCalibrationConfig {
            nx: 71,
            ny: 71,
            nz: 71,
            nt: 48,
            ..Default::default()
        };
        let cal =
            try_calibrate_fx_triangle_local_corr(&market, expiry, &lv_x, &lv_y, &lv_z, &cal_cfg)
                .unwrap();

        // Cosine law must be recovered to machine precision across EVERY (t_n, z_k) node.
        for slice in &cal.rho_raw_slices {
            for &r in slice {
                assert!(
                    (r - expected_rho).abs() < 1e-12,
                    "rho_raw={r} vs expected cosine-law {expected_rho}"
                );
            }
        }
        for slice in &cal.rho_loc_slices {
            for &r in slice {
                assert!(
                    (r - expected_rho).abs() < 1e-12,
                    "rho_loc={r} vs expected cosine-law {expected_rho}"
                );
            }
        }
        assert!(!cal.arbitrage_diagnostic.clamp_activated);
        assert!(!cal.arbitrage_diagnostic.triangle_inequality_violated);
        assert!((cal.arbitrage_diagnostic.atm_implied_corr - expected_rho).abs() < 1e-13);
        assert!(
            (cal.arbitrage_diagnostic.atm_triangle_lower_bound - (sig_x - sig_y).abs()).abs()
                < 1e-15
        );
        assert!(
            (cal.arbitrage_diagnostic.atm_triangle_upper_bound - (sig_x + sig_y)).abs() < 1e-15
        );

        // Conservation to < 1e-12.
        assert!((cal.terminal_total_mass - 1.0).abs() < 1e-12);
        assert!((cal.terminal_martingale_x - 1.0).abs() < 1e-12);
        assert!((cal.terminal_martingale_y - 1.0).abs() < 1e-12);
        assert!(cal.max_slice_conservation_error < 1e-12);

        let adi_cfg = FxTriangleAdiConfig {
            nx: 71,
            ny: 71,
            nt: 56,
            rannacher_steps: 2,
            ..Default::default()
        };

        // 1a. Margrabe exchange option (w_X X_T - w_Y Y_T)_+ vs closed-form Margrabe (1978).
        let (wx, wy) = (1.0, 1.06);
        let m_cf =
            try_price_margrabe_closed_form(&market, expiry, sig_x, sig_y, expected_rho, wx, wy)
                .unwrap();
        let m_adi = try_price_fx_triangle_exotic_adi(
            &cal,
            &FxTrianglePayoff::MargrabeExchange {
                weight_x: wx,
                weight_y: wy,
            },
            &adi_cfg,
        )
        .unwrap();
        assert!(
            (m_adi.price - m_cf).abs() < 2.5e-2,
            "Margrabe ADI {} vs closed-form {} (rho={})",
            m_adi.price,
            m_cf,
            expected_rho
        );
        // Cross-pair vanilla settled in C2 equals Margrabe / Y0.
        let z_adi = try_price_fx_triangle_exotic_adi(
            &cal,
            &FxTrianglePayoff::CrossPairVanilla {
                strike_z: wy,
                is_call: true,
                settle_in_pivot_c2: true,
            },
            &adi_cfg,
        )
        .unwrap();
        assert!((z_adi.price - m_adi.price / market.spot_y).abs() < 1e-12);

        // 1b. Stulz (1982) Best-of and Worst-of Rainbows (Calls & Puts) vs 2D HV-ADI.
        let (sx_sc, sy_sc, k_rb, notl) = (1.0 / market.spot_x, 1.0 / market.spot_y, 0.98, 100.0);
        for (kind, is_call) in [
            (RainbowKind::BestOf, true),
            (RainbowKind::WorstOf, true),
            (RainbowKind::BestOf, false),
            (RainbowKind::WorstOf, false),
        ] {
            let cf = try_price_stulz_rainbow_closed_form(
                &market,
                expiry,
                sig_x,
                sig_y,
                expected_rho,
                kind,
                is_call,
                sx_sc,
                sy_sc,
                k_rb,
                notl,
            )
            .unwrap();
            let adi = try_price_fx_triangle_exotic_adi(
                &cal,
                &FxTrianglePayoff::DualCurrencyRainbow {
                    kind,
                    is_call,
                    scale_x: sx_sc,
                    scale_y: sy_sc,
                    strike: k_rb,
                    notional: notl,
                },
                &adi_cfg,
            )
            .unwrap();
            assert!(
                (adi.price - cf).abs() < 2.5e-2,
                "Stulz ({kind:?}, call={is_call}, rho={expected_rho:.3}): ADI={} vs CF={}",
                adi.price,
                cf
            );
        }

        // Exact Stulz identity: BestOf Call + WorstOf Call == BS(A) + BS(B).
        let c_best = try_price_stulz_rainbow_closed_form(
            &market,
            expiry,
            sig_x,
            sig_y,
            expected_rho,
            RainbowKind::BestOf,
            true,
            sx_sc,
            sy_sc,
            k_rb,
            notl,
        )
        .unwrap();
        let c_worst = try_price_stulz_rainbow_closed_form(
            &market,
            expiry,
            sig_x,
            sig_y,
            expected_rho,
            RainbowKind::WorstOf,
            true,
            sx_sc,
            sy_sc,
            k_rb,
            notl,
        )
        .unwrap();
        let df0 = market.df_c0(expiry);
        let bs_sum = notl
            * (ql_vol::black76_price(
                sx_sc * market.forward_x(expiry),
                k_rb,
                sig_x,
                expiry,
                df0,
                true,
            ) + ql_vol::black76_price(
                sy_sc * market.forward_y(expiry),
                k_rb,
                sig_y,
                expiry,
                df0,
                true,
            ));
        assert!((c_best + c_worst - bs_sum).abs() < 1e-11);

        // 1c. Pure quanto cross-pair option settled in C0 vs closed-form quanto Black.
        let k_q = 1.07;
        let q_rate = 150.0;
        let q_cf = try_price_quanto_cross_vanilla_closed_form(
            &market,
            expiry,
            sig_x,
            sig_y,
            expected_rho,
            k_q,
            true,
            q_rate,
            1.0,
        )
        .unwrap();
        let q_adi = try_price_fx_triangle_exotic_adi(
            &cal,
            &FxTrianglePayoff::QuantoCrossBasket {
                weight_z: 1.0,
                weight_y: 0.0,
                strike: k_q,
                is_call: true,
                quanto_fx_rate: q_rate,
                notional: 1.0,
            },
            &adi_cfg,
        )
        .unwrap();
        assert!(
            (q_adi.price - q_cf).abs() < 2.5e-2,
            "Quanto cross ADI {} vs CF {}",
            q_adi.price,
            q_cf
        );

        // 1d. Dual-currency corridor digital vs closed-form bivariate normal.
        let (lx, ux, ly, uy) = (148.0, 172.0, 136.0, 158.0);
        let dig_cf = try_price_corridor_digital_closed_form(
            &market,
            expiry,
            sig_x,
            sig_y,
            expected_rho,
            lx,
            ux,
            ly,
            uy,
            100.0,
        )
        .unwrap();
        let dig_adi = try_price_fx_triangle_exotic_adi(
            &cal,
            &FxTrianglePayoff::DualCurrencyCorridorDigital {
                lower_x: lx,
                upper_x: ux,
                lower_y: ly,
                upper_y: uy,
                notional: 100.0,
            },
            &adi_cfg,
        )
        .unwrap();
        assert!(
            (dig_adi.price - dig_cf).abs() < 0.25,
            "Corridor digital ADI {} vs CF {}",
            dig_adi.price,
            dig_cf
        );
    }

    // 1e. Verify YieldTermStructure curve adapter produces identical results to flat rates.
    let ref_date = Date::from_ymd(2026, 1, 2).unwrap();
    let p0 = FlatForwardCurve::new(ref_date, 0.005);
    let p1 = FlatForwardCurve::new(ref_date, 0.030);
    let p2 = DiscountCurve::try_new(
        ref_date,
        vec![0.5, 1.0, 2.0],
        vec![
            (-0.048 * 0.5_f64).exp(),
            (-0.048_f64).exp(),
            (-0.096_f64).exp(),
        ],
    )
    .unwrap();
    let curve_mkt = FxTriangleMarket::try_from_yield_curves(
        162.0,
        150.0,
        &p0,
        &p1,
        &p2,
        &[0.0, 0.25, 0.5, 1.0, 1.5],
    )
    .unwrap();
    assert!((curve_mkt.forward_x(1.0) - market.forward_x(1.0)).abs() < 1e-12);
    assert!((curve_mkt.forward_y(1.0) - market.forward_y(1.0)).abs() < 1e-12);
    assert!((curve_mkt.forward_z(1.0) - market.forward_z(1.0)).abs() < 1e-12);
}

// =============================================================================
// Test 2: 3-Leg Self-Consistency & Exact FP Conservation (< 1e-12, < 10 bps IV)
// =============================================================================

#[test]
fn test_three_leg_smile_self_consistency_and_conservation_vv_and_sabr() {
    let market = realistic_eur_usd_jpy_market();
    let quotes = realistic_eur_usd_jpy_quotes();
    let expiry = 1.0;
    let cal_cfg = FxTriangleCalibrationConfig {
        nx: 75,
        ny: 75,
        nz: 75,
        nt: 50,
        rannacher_substeps: 4,
        predictor_corrector_steps: 2,
        ..Default::default()
    };

    // --- Part A: FxVannaVolgaDupireSurface across all 3 legs ---
    let vv_x = FxVannaVolgaDupireSurface::try_from_quotes(
        market.spot_x,
        0.005,
        0.030,
        vec![(expiry, quotes.leg_x)],
    )
    .unwrap();
    let vv_y = FxVannaVolgaDupireSurface::try_from_quotes(
        market.spot_y,
        0.005,
        0.048,
        vec![(expiry, quotes.leg_y)],
    )
    .unwrap();
    let vv_z = FxVannaVolgaDupireSurface::try_from_quotes(
        market.spot_z(),
        0.048,
        0.030,
        vec![(expiry, quotes.cross_z)],
    )
    .unwrap();

    let cal_vv =
        try_calibrate_fx_triangle_local_corr(&market, expiry, &vv_x, &vv_y, &vv_z, &cal_cfg)
            .unwrap();

    // Strict < 1e-12 discrete conservation across terminal density and all slices.
    assert!(
        (cal_vv.terminal_total_mass - 1.0).abs() < 1e-12,
        "VV total mass err = {:e}",
        (cal_vv.terminal_total_mass - 1.0).abs()
    );
    assert!(
        (cal_vv.terminal_martingale_x - 1.0).abs() < 1e-12,
        "VV E[e^x] err = {:e}",
        (cal_vv.terminal_martingale_x - 1.0).abs()
    );
    assert!(
        (cal_vv.terminal_martingale_y - 1.0).abs() < 1e-12,
        "VV E[e^y] err = {:e}",
        (cal_vv.terminal_martingale_y - 1.0).abs()
    );
    assert!(
        cal_vv.max_slice_conservation_error < 1e-12,
        "VV max slice conservation err = {:e}",
        cal_vv.max_slice_conservation_error
    );

    // Local correlation must exhibit genuine non-flat smile/skew structure across z.
    let rho_lo = cal_vv.local_corr(0.5 * expiry, -0.06);
    let rho_hi = cal_vv.local_corr(0.5 * expiry, 0.06);
    assert!(
        (rho_hi - rho_lo).abs() > 1e-3,
        "Expected genuine local-correlation skew across z, got rho(-0.06)={rho_lo}, rho(+0.06)={rho_hi}"
    );

    // Reprice 5 strikes per leg spanning ~[-1.0 sigma, +1.0 sigma] (covering 25D put .. ATM .. 25D call).
    let (fx, fy, fz) = (
        market.forward_x(expiry),
        market.forward_y(expiry),
        market.forward_z(expiry),
    );
    let moneyness_multipliers = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let kx: Vec<f64> = moneyness_multipliers
        .iter()
        .map(|&m| fx * (m * quotes.leg_x.atm_vol * expiry.sqrt()).exp())
        .collect();
    let ky: Vec<f64> = moneyness_multipliers
        .iter()
        .map(|&m| fy * (m * quotes.leg_y.atm_vol * expiry.sqrt()).exp())
        .collect();
    let kz: Vec<f64> = moneyness_multipliers
        .iter()
        .map(|&m| fz * (m * quotes.cross_z.atm_vol * expiry.sqrt()).exp())
        .collect();

    let rep_vv = try_reprice_triangle_smiles_from_fp(&cal_vv, &kx, &ky, &kz).unwrap();
    let mut max_err_x_bps = 0.0_f64;
    let mut max_err_y_bps = 0.0_f64;
    let mut max_err_z_bps = 0.0_f64;
    for idx in 0..moneyness_multipliers.len() {
        let mkt_x = vv_x.implied_vol(expiry, kx[idx]).unwrap();
        let mkt_y = vv_y.implied_vol(expiry, ky[idx]).unwrap();
        let mkt_z = vv_z.implied_vol(expiry, kz[idx]).unwrap();
        let err_x = (rep_vv.leg_x_implied_vols[idx] - mkt_x).abs() * 1e4;
        let err_y = (rep_vv.leg_y_implied_vols[idx] - mkt_y).abs() * 1e4;
        let err_z = (rep_vv.cross_z_implied_vols[idx] - mkt_z).abs() * 1e4;
        max_err_x_bps = max_err_x_bps.max(err_x);
        max_err_y_bps = max_err_y_bps.max(err_y);
        max_err_z_bps = max_err_z_bps.max(err_z);
    }
    assert!(
        max_err_x_bps < 10.0,
        "VV EURJPY max IV repricing error {max_err_x_bps:.2} bps >= 10 bps"
    );
    assert!(
        max_err_y_bps < 10.0,
        "VV USDJPY max IV repricing error {max_err_y_bps:.2} bps >= 10 bps"
    );
    assert!(
        max_err_z_bps < 10.0,
        "VV EURUSD (Q0 Margrabe) max IV repricing error {max_err_z_bps:.2} bps >= 10 bps"
    );

    // Cross-check backward HV-ADI CrossPairVanilla vs forward FP Margrabe price.
    let adi_cfg = FxTriangleAdiConfig {
        nx: 75,
        ny: 75,
        nt: 50,
        ..Default::default()
    };
    let atm_z_adi = try_price_fx_triangle_exotic_adi(
        &cal_vv,
        &FxTrianglePayoff::CrossPairVanilla {
            strike_z: kz[2],
            is_call: true,
            settle_in_pivot_c2: true,
        },
        &adi_cfg,
    )
    .unwrap();
    assert!(
        (atm_z_adi.price - rep_vv.cross_z_prices_c2[2]).abs() < 2e-4,
        "Backward ADI cross vanilla {} vs forward FP Margrabe {}",
        atm_z_adi.price,
        rep_vv.cross_z_prices_c2[2]
    );

    // --- Part B: SabrFxDeltaSmileSection + SabrFxDupireSurface across all 3 legs ---
    let conv = SabrFxDeltaConvention::SpotUnadjusted;
    let to_sq =
        |q: FxSmileQuote<f64>| FxMarketSmileQuotes::three_point(q.atm_vol, q.rr_25d, q.bf_25d);
    let sabr_x = SabrFxDeltaSmileSection::try_calibrate(
        market.spot_x,
        0.005,
        0.030,
        expiry,
        1.0,
        conv,
        &to_sq(quotes.leg_x),
    )
    .unwrap()
    .smile;
    let sabr_y = SabrFxDeltaSmileSection::try_calibrate(
        market.spot_y,
        0.005,
        0.048,
        expiry,
        1.0,
        conv,
        &to_sq(quotes.leg_y),
    )
    .unwrap()
    .smile;
    let sabr_z = SabrFxDeltaSmileSection::try_calibrate(
        market.spot_z(),
        0.048,
        0.030,
        expiry,
        1.0,
        conv,
        &to_sq(quotes.cross_z),
    )
    .unwrap()
    .smile;
    let sabr_surf_z = SabrFxDupireSurface::try_from_section(sabr_z).unwrap();

    let cal_sabr = try_calibrate_fx_triangle_local_corr(
        &market,
        expiry,
        &sabr_x,
        &sabr_y,
        &sabr_surf_z,
        &cal_cfg,
    )
    .unwrap();

    assert!((cal_sabr.terminal_total_mass - 1.0).abs() < 1e-12);
    assert!((cal_sabr.terminal_martingale_x - 1.0).abs() < 1e-12);
    assert!((cal_sabr.terminal_martingale_y - 1.0).abs() < 1e-12);

    let rep_sabr = try_reprice_triangle_smiles_from_fp(&cal_sabr, &kx, &ky, &kz).unwrap();
    for idx in 0..moneyness_multipliers.len() {
        let mkt_x = sabr_x.try_implied_vol(kx[idx]).unwrap();
        let mkt_y = sabr_y.try_implied_vol(ky[idx]).unwrap();
        let mkt_z = sabr_z.try_implied_vol(kz[idx]).unwrap();
        assert!(
            (rep_sabr.leg_x_implied_vols[idx] - mkt_x).abs() * 1e4 < 10.0,
            "SABR EURJPY strike idx {idx}: model={} vs mkt={}",
            rep_sabr.leg_x_implied_vols[idx],
            mkt_x
        );
        assert!(
            (rep_sabr.leg_y_implied_vols[idx] - mkt_y).abs() * 1e4 < 10.0,
            "SABR USDJPY strike idx {idx}: model={} vs mkt={}",
            rep_sabr.leg_y_implied_vols[idx],
            mkt_y
        );
        assert!(
            (rep_sabr.cross_z_implied_vols[idx] - mkt_z).abs() * 1e4 < 10.0,
            "SABR EURUSD (Q0 Margrabe) strike idx {idx}: model={} vs mkt={}",
            rep_sabr.cross_z_implied_vols[idx],
            mkt_z
        );
    }
}

// =============================================================================
// Test 3: 2D HV-ADI PDE vs 8-Lane F64x8 / PhiloxRng Antithetic MC Parity (< 2.5 SE)
// =============================================================================

#[test]
fn test_adi_vs_simd_mc_parity_cross_ko_rainbows_and_baskets() {
    let market = realistic_eur_usd_jpy_market();
    let quotes = realistic_eur_usd_jpy_quotes();
    let expiry = 1.0;

    let vv_x = FxVannaVolgaDupireSurface::try_from_quotes(
        market.spot_x,
        0.005,
        0.030,
        vec![(expiry, quotes.leg_x)],
    )
    .unwrap();
    let vv_y = FxVannaVolgaDupireSurface::try_from_quotes(
        market.spot_y,
        0.005,
        0.048,
        vec![(expiry, quotes.leg_y)],
    )
    .unwrap();
    let vv_z = FxVannaVolgaDupireSurface::try_from_quotes(
        market.spot_z(),
        0.048,
        0.030,
        vec![(expiry, quotes.cross_z)],
    )
    .unwrap();

    let cal_cfg = FxTriangleCalibrationConfig {
        nx: 65,
        ny: 65,
        nz: 65,
        nt: 44,
        ..Default::default()
    };
    let cal: CalibratedFxTriangleLocalCorr<f64> =
        try_calibrate_fx_triangle_local_corr(&market, expiry, &vv_x, &vv_y, &vv_z, &cal_cfg)
            .unwrap();

    let adi_cfg = FxTriangleAdiConfig {
        nx: 75,
        ny: 75,
        nt: 60,
        rannacher_steps: 2,
        ..Default::default()
    };
    let mc_cfg = FxTriangleMcConfig {
        n_paths: 131_072,
        steps_per_year: 140,
        seed: 77_001,
    };

    let cases: [(&str, FxTrianglePayoff<f64>); 8] = [
        (
            "EURUSD Call Continuous Up-and-Out on USDJPY (C2)",
            FxTrianglePayoff::CrossPairKnockOut {
                strike_z: 1.08,
                is_call: true,
                barrier_y: 164.0,
                barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
                monitoring: TriangleBarrierMonitoring::Continuous,
                settle_in_pivot_c2: true,
                notional: 100.0,
            },
        ),
        (
            "EURUSD Put Continuous Down-and-Out on USDJPY (C0)",
            FxTrianglePayoff::CrossPairKnockOut {
                strike_z: 1.11,
                is_call: false,
                barrier_y: 134.0,
                barrier_dir: FxTriangleKnockOutDirection::DownAndOut,
                monitoring: TriangleBarrierMonitoring::Continuous,
                settle_in_pivot_c2: false,
                notional: 1.0,
            },
        ),
        (
            "EURUSD Call Discrete Quarterly Up-and-Out on USDJPY (C2)",
            FxTrianglePayoff::CrossPairKnockOut {
                strike_z: 1.07,
                is_call: true,
                barrier_y: 162.0,
                barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
                monitoring: TriangleBarrierMonitoring::Discrete {
                    times: vec![0.25, 0.50, 0.75, 1.0],
                },
                settle_in_pivot_c2: true,
                notional: 100.0,
            },
        ),
        (
            "Dual-Currency Best-Of Call Rainbow",
            FxTrianglePayoff::DualCurrencyRainbow {
                kind: RainbowKind::BestOf,
                is_call: true,
                scale_x: 1.0 / market.spot_x,
                scale_y: 1.0 / market.spot_y,
                strike: 0.99,
                notional: 100.0,
            },
        ),
        (
            "Dual-Currency Worst-Of Put Rainbow",
            FxTrianglePayoff::DualCurrencyRainbow {
                kind: RainbowKind::WorstOf,
                is_call: false,
                scale_x: 1.0 / market.spot_x,
                scale_y: 1.0 / market.spot_y,
                strike: 1.01,
                notional: 100.0,
            },
        ),
        (
            "Composite FX Basket Call (C0)",
            FxTrianglePayoff::CompositeFxBasket {
                weight_x: 0.5,
                weight_y: 0.5,
                strike: 150.0,
                is_call: true,
                notional: 1.0,
            },
        ),
        (
            "Quanto Cross-Basket Call (C0)",
            FxTrianglePayoff::QuantoCrossBasket {
                weight_z: 0.65,
                weight_y: 0.35,
                strike: 1.02,
                is_call: true,
                quanto_fx_rate: 150.0,
                notional: 1.0,
            },
        ),
        (
            "Dual-Currency Corridor Digital",
            FxTrianglePayoff::DualCurrencyCorridorDigital {
                lower_x: 146.0,
                upper_x: 170.0,
                lower_y: 132.0,
                upper_y: 156.0,
                notional: 100.0,
            },
        ),
    ];

    for (label, payoff) in &cases {
        let adi = try_price_fx_triangle_exotic_adi(&cal, payoff, &adi_cfg).unwrap();
        let mc = try_price_fx_triangle_exotic_mc(&cal, payoff, &mc_cfg).unwrap();
        let diff = (adi.price - mc.price).abs();
        let z_score = diff / mc.std_error.max(1e-12);
        assert!(
            z_score < 2.5,
            "{label}: ADI={:.6}, MC={:.6}, SE={:.6}, |diff|/SE={:.2} >= 2.5",
            adi.price,
            mc.price,
            mc.std_error,
            z_score
        );
    }

    // Odd-path-count reproducibility and valid finite estimate.
    let odd_cfg = FxTriangleMcConfig {
        n_paths: 4_097,
        steps_per_year: 60,
        seed: 12345,
    };
    let r1 = try_price_fx_triangle_exotic_mc(&cal, &cases[3].1, &odd_cfg).unwrap();
    let r2 = try_price_fx_triangle_exotic_mc(&cal, &cases[3].1, &odd_cfg).unwrap();
    assert_eq!(r1.paths_simulated, 4_097);
    assert_eq!(r1.price.to_bits(), r2.price.to_bits());
    assert_eq!(r1.std_error.to_bits(), r2.std_error.to_bits());
    assert!(r1.std_error > 0.0);
}

// =============================================================================
// Test 4: Dual, Dual2, TapeVar 9-Pillar Cross-Vega vs FD + Arb Diagnostics + Contracts
// =============================================================================

#[test]
fn test_nine_pillar_cross_vega_dual_dual2_tapevar_vs_central_fd() {
    let market = realistic_eur_usd_jpy_market();
    let quotes = realistic_eur_usd_jpy_quotes();
    let expiry = 0.75;

    let cal_cfg = FxTriangleCalibrationConfig {
        nx: 35,
        ny: 35,
        nz: 35,
        nt: 20,
        rannacher_substeps: 3,
        predictor_corrector_steps: 2,
        fixed_half_widths: Some((0.60, 0.55, 0.45)),
        ..Default::default()
    };
    let adi_cfg = FxTriangleAdiConfig {
        nx: 35,
        ny: 35,
        nt: 20,
        rannacher_steps: 2,
        ..Default::default()
    };

    // Payoff sensitive to ALL 9 smile & correlation-skew pillars: Best-of rainbow call.
    let payoff_f64 = FxTrianglePayoff::DualCurrencyRainbow {
        kind: RainbowKind::BestOf,
        is_call: true,
        scale_x: 1.0 / market.spot_x,
        scale_y: 1.0 / market.spot_y,
        strike: 1.02,
        notional: 100.0,
    };

    // --- 4a. TapeVar reverse-mode 9-pillar risk report on Vanna-Volga AND SABR backends ---
    for backend in [
        FxTriangleSmileBackend::VannaVolga,
        FxTriangleSmileBackend::Sabr {
            beta_x: 1.0,
            beta_y: 1.0,
            beta_z: 1.0,
            delta_convention: SabrFxDeltaConvention::SpotUnadjusted,
        },
    ] {
        let risk = try_compute_fx_triangle_nine_pillar_risk(
            market.spot_x,
            market.spot_y,
            0.005,
            0.030,
            0.048,
            expiry,
            &quotes,
            backend,
            &payoff_f64,
            &cal_cfg,
            &adi_cfg,
        )
        .unwrap();

        let all_vegas = [
            risk.leg_x_quote_vegas[0],
            risk.leg_x_quote_vegas[1],
            risk.leg_x_quote_vegas[2],
            risk.leg_y_quote_vegas[0],
            risk.leg_y_quote_vegas[1],
            risk.leg_y_quote_vegas[2],
            risk.cross_z_quote_vegas[0],
            risk.cross_z_quote_vegas[1],
            risk.cross_z_quote_vegas[2],
        ];
        // Verify non-trivial cross-vega & correlation-level sensitivity.
        assert!(risk.cross_z_quote_vegas[0].abs() > 1.0);
        assert!(risk.corr_level_sensitivity < 0.0); // Higher corr lowers best-of call value!

        // Central finite-difference check across all 9 pillars (price, rho_atm, rho_skew).
        let h = 1e-5;
        let t_mid = 0.5 * expiry;
        let dz_probe = (0.25 * quotes.cross_z.atm_vol * t_mid.sqrt()).max(1e-2);
        let eval_at = |idx: usize, bump: f64| -> (f64, f64, f64) {
            let mut q = quotes;
            match idx {
                0 => q.leg_x.atm_vol += bump,
                1 => q.leg_x.rr_25d += bump,
                2 => q.leg_x.bf_25d += bump,
                3 => q.leg_y.atm_vol += bump,
                4 => q.leg_y.rr_25d += bump,
                5 => q.leg_y.bf_25d += bump,
                6 => q.cross_z.atm_vol += bump,
                7 => q.cross_z.rr_25d += bump,
                8 => q.cross_z.bf_25d += bump,
                _ => unreachable!(),
            }
            let (cal, rep) = try_calibrate_and_price_triangle_from_quotes(
                market.spot_x,
                market.spot_y,
                0.005,
                0.030,
                0.048,
                expiry,
                &q,
                backend,
                &payoff_f64,
                &cal_cfg,
                &adi_cfg,
            )
            .unwrap();
            let rho_a = cal.local_corr(t_mid, 0.0);
            let rho_s = (cal.local_corr(t_mid, dz_probe) - cal.local_corr(t_mid, -dz_probe))
                / (2.0 * dz_probe);
            (rep.price, rho_a, rho_s)
        };

        for idx in 0..9 {
            let (pp, rap, rsp) = eval_at(idx, h);
            let (pm, ram, rsm) = eval_at(idx, -h);
            let fd_price = (pp - pm) / (2.0 * h);
            let fd_ra = (rap - ram) / (2.0 * h);
            let fd_rs = (rsp - rsm) / (2.0 * h);

            let tol_p = 5e-4 * (1.0 + fd_price.abs());
            assert!(
                (all_vegas[idx] - fd_price).abs() < tol_p,
                "{backend:?} pillar {idx} price vega: TapeVar={} vs FD={}",
                all_vegas[idx],
                fd_price
            );
            let tol_r = 5e-4 * (1.0 + fd_ra.abs());
            assert!(
                (risk.local_corr_atm_sensitivities[idx] - fd_ra).abs() < tol_r,
                "{backend:?} pillar {idx} d(rho_atm): TapeVar={} vs FD={}",
                risk.local_corr_atm_sensitivities[idx],
                fd_ra
            );
            let tol_s = 1e-3 * (1.0 + fd_rs.abs());
            assert!(
                (risk.local_corr_skew_sensitivities[idx] - fd_rs).abs() < tol_s,
                "{backend:?} pillar {idx} d(rho_skew): TapeVar={} vs FD={}",
                risk.local_corr_skew_sensitivities[idx],
                fd_rs
            );
        }

        // --- 4b. Forward-mode Dual<9> must match TapeVar to machine precision ---
        let d_vars: [Dual<9>; 9] = [
            Dual::variable(quotes.leg_x.atm_vol, 0),
            Dual::variable(quotes.leg_x.rr_25d, 1),
            Dual::variable(quotes.leg_x.bf_25d, 2),
            Dual::variable(quotes.leg_y.atm_vol, 3),
            Dual::variable(quotes.leg_y.rr_25d, 4),
            Dual::variable(quotes.leg_y.bf_25d, 5),
            Dual::variable(quotes.cross_z.atm_vol, 6),
            Dual::variable(quotes.cross_z.rr_25d, 7),
            Dual::variable(quotes.cross_z.bf_25d, 8),
        ];
        let q_dual = FxTriangleNinePillarQuotes {
            leg_x: FxSmileQuote {
                atm_vol: d_vars[0],
                rr_25d: d_vars[1],
                bf_25d: d_vars[2],
            },
            leg_y: FxSmileQuote {
                atm_vol: d_vars[3],
                rr_25d: d_vars[4],
                bf_25d: d_vars[5],
            },
            cross_z: FxSmileQuote {
                atm_vol: d_vars[6],
                rr_25d: d_vars[7],
                bf_25d: d_vars[8],
            },
        };
        let pay_dual = FxTrianglePayoff::DualCurrencyRainbow {
            kind: RainbowKind::BestOf,
            is_call: true,
            scale_x: Dual::from_f64(1.0 / market.spot_x),
            scale_y: Dual::from_f64(1.0 / market.spot_y),
            strike: Dual::from_f64(1.02),
            notional: Dual::from_f64(100.0),
        };
        let (_, rep_dual) = try_calibrate_and_price_triangle_from_quotes(
            Dual::from_f64(market.spot_x),
            Dual::from_f64(market.spot_y),
            Dual::from_f64(0.005),
            Dual::from_f64(0.030),
            Dual::from_f64(0.048),
            expiry,
            &q_dual,
            backend,
            &pay_dual,
            &cal_cfg,
            &adi_cfg,
        )
        .unwrap();
        assert!((rep_dual.price.val - risk.price).abs() < 1e-12);
        for idx in 0..9 {
            assert!(
                (rep_dual.price.d[idx] - all_vegas[idx]).abs()
                    < 1e-9 * (1.0 + all_vegas[idx].abs()),
                "{backend:?} Dual<9> vs TapeVar mismatch at pillar {idx}: {} vs {}",
                rep_dual.price.d[idx],
                all_vegas[idx]
            );
        }
    }

    // --- 4c. Second-order Dual2<3> Hessian (ATM_X, ATM_Y, ATM_Z) + IFT implied vol 2nd derivs ---
    let d2_x = Dual2::<3>::variable(quotes.leg_x.atm_vol, 0);
    let d2_y = Dual2::<3>::variable(quotes.leg_y.atm_vol, 1);
    let d2_z = Dual2::<3>::variable(quotes.cross_z.atm_vol, 2);
    let q_d2 = FxTriangleNinePillarQuotes {
        leg_x: FxSmileQuote {
            atm_vol: d2_x,
            rr_25d: Dual2::from_f64(quotes.leg_x.rr_25d),
            bf_25d: Dual2::from_f64(quotes.leg_x.bf_25d),
        },
        leg_y: FxSmileQuote {
            atm_vol: d2_y,
            rr_25d: Dual2::from_f64(quotes.leg_y.rr_25d),
            bf_25d: Dual2::from_f64(quotes.leg_y.bf_25d),
        },
        cross_z: FxSmileQuote {
            atm_vol: d2_z,
            rr_25d: Dual2::from_f64(quotes.cross_z.rr_25d),
            bf_25d: Dual2::from_f64(quotes.cross_z.bf_25d),
        },
    };
    let pay_d2 = FxTrianglePayoff::DualCurrencyRainbow {
        kind: RainbowKind::BestOf,
        is_call: true,
        scale_x: Dual2::from_f64(1.0 / market.spot_x),
        scale_y: Dual2::from_f64(1.0 / market.spot_y),
        strike: Dual2::from_f64(1.02),
        notional: Dual2::from_f64(100.0),
    };
    let (cal_d2, rep_d2) = try_calibrate_and_price_triangle_from_quotes(
        Dual2::from_f64(market.spot_x),
        Dual2::from_f64(market.spot_y),
        Dual2::from_f64(0.005),
        Dual2::from_f64(0.030),
        Dual2::from_f64(0.048),
        expiry,
        &q_d2,
        FxTriangleSmileBackend::VannaVolga,
        &pay_d2,
        &cal_cfg,
        &adi_cfg,
    )
    .unwrap();

    // Also run Dual2 through FP Margrabe repricing + try_ift_lift_1d implied vol inversion!
    let rep_iv_d2 = try_reprice_triangle_smiles_from_fp(
        &cal_d2,
        &[Dual2::from_f64(market.forward_x(expiry))],
        &[Dual2::from_f64(market.forward_y(expiry))],
        &[Dual2::from_f64(market.forward_z(expiry))],
    )
    .unwrap();
    let iv_z_d2 = rep_iv_d2.cross_z_implied_vols[0];

    let h2 = 2e-4;
    let eval_f64_atm = |dx: f64, dy: f64, dz: f64| -> (f64, f64) {
        let mut q = quotes;
        q.leg_x.atm_vol += dx;
        q.leg_y.atm_vol += dy;
        q.cross_z.atm_vol += dz;
        let (c, r) = try_calibrate_and_price_triangle_from_quotes(
            market.spot_x,
            market.spot_y,
            0.005,
            0.030,
            0.048,
            expiry,
            &q,
            FxTriangleSmileBackend::VannaVolga,
            &payoff_f64,
            &cal_cfg,
            &adi_cfg,
        )
        .unwrap();
        let iv = try_reprice_triangle_smiles_from_fp(
            &c,
            &[market.forward_x(expiry)],
            &[market.forward_y(expiry)],
            &[market.forward_z(expiry)],
        )
        .unwrap()
        .cross_z_implied_vols[0];
        (r.price, iv)
    };
    let (p0, iv0) = eval_f64_atm(0.0, 0.0, 0.0);
    let (p_zp, iv_zp) = eval_f64_atm(0.0, 0.0, h2);
    let (p_zm, iv_zm) = eval_f64_atm(0.0, 0.0, -h2);
    let fd_d2p_dz2 = (p_zp - 2.0 * p0 + p_zm) / (h2 * h2);
    let fd_d2iv_dz2 = (iv_zp - 2.0 * iv0 + iv_zm) / (h2 * h2);
    let (p_pp, _) = eval_f64_atm(h2, 0.0, h2);
    let (p_pm, _) = eval_f64_atm(h2, 0.0, -h2);
    let (p_mp, _) = eval_f64_atm(-h2, 0.0, h2);
    let (p_mm, _) = eval_f64_atm(-h2, 0.0, -h2);
    let fd_d2p_dxdz = (p_pp - p_pm - p_mp + p_mm) / (4.0 * h2 * h2);

    assert!(
        (rep_d2.price.d2[2][2] - fd_d2p_dz2).abs() < 2e-2 * (1.0 + fd_d2p_dz2.abs()),
        "Dual2 d2V/d(ATM_Z)^2={} vs FD={}",
        rep_d2.price.d2[2][2],
        fd_d2p_dz2
    );
    assert!(
        (rep_d2.price.d2[0][2] - fd_d2p_dxdz).abs() < 2e-2 * (1.0 + fd_d2p_dxdz.abs()),
        "Dual2 cross-volga d2V/(dATM_X dATM_Z)={} vs FD={}",
        rep_d2.price.d2[0][2],
        fd_d2p_dxdz
    );
    assert!(
        (iv_z_d2.d1[2] - (iv_zp - iv_zm) / (2.0 * h2)).abs() < 1e-4,
        "Dual2 IFT d(IV_Z)/d(ATM_Z)={} vs FD={}",
        iv_z_d2.d1[2],
        (iv_zp - iv_zm) / (2.0 * h2)
    );
    assert!(
        (iv_z_d2.d2[2][2] - fd_d2iv_dz2).abs() < 5e-2 * (1.0 + fd_d2iv_dz2.abs()),
        "Dual2 IFT d2(IV_Z)/d(ATM_Z)^2={} vs FD={}",
        iv_z_d2.d2[2][2],
        fd_d2iv_dz2
    );
}

#[test]
fn test_smooth_c2_clamp_arbitrage_diagnostics_and_error_contracts_zero_tape_leaks() {
    // 1. Verify exact C^2 smoothness of smooth_clamp_correlation across the splice threshold.
    let rho_max = 0.995;
    let splice = rho_max - 0.04;
    let eps = 1e-7;
    let (v_lo, _) = smooth_clamp_correlation(Dual2::<1>::variable(splice - eps, 0), rho_max);
    let (v_hi, _) = smooth_clamp_correlation(Dual2::<1>::variable(splice + eps, 0), rho_max);
    assert!((v_lo.val - v_hi.val).abs() < 1e-6);
    assert!((v_lo.d1[0] - v_hi.d1[0]).abs() < 1e-5);
    assert!(
        (v_lo.d2[0][0] - v_hi.d2[0][0]).abs() < 1e-3,
        "C^2 splice discontinuity: left hess={} vs right hess={}",
        v_lo.d2[0][0],
        v_hi.d2[0][0]
    );
    // Interior must be exact identity, moderate overdrive strictly inside (-rho_max, +rho_max),
    // and extreme overdrive bounded within [-rho_max, +rho_max].
    let (mid, hit_mid) = smooth_clamp_correlation(0.65_f64, rho_max);
    assert!(!hit_mid && (mid - 0.65).abs() == 0.0);
    let (pos_mod, hit_pos_mod) = smooth_clamp_correlation(1.02_f64, rho_max);
    let (neg_mod, hit_neg_mod) = smooth_clamp_correlation(-1.02_f64, rho_max);
    assert!(hit_pos_mod && pos_mod > splice && pos_mod < rho_max);
    assert!(hit_neg_mod && neg_mod < -splice && neg_mod > -rho_max);
    let (pos_ext, hit_pos) = smooth_clamp_correlation(5.0_f64, rho_max);
    let (neg_ext, hit_neg) = smooth_clamp_correlation(-5.0_f64, rho_max);
    assert!(hit_pos && pos_ext > splice && pos_ext <= rho_max);
    assert!(hit_neg && neg_ext < -splice && neg_ext >= -rho_max);

    // 2. Arbitrage-diagnostic detection on BOTH lower-bound and upper-bound triangle violations.
    let market = realistic_eur_usd_jpy_market();
    let cfg = FxTriangleCalibrationConfig {
        nx: 35,
        ny: 35,
        nz: 35,
        nt: 20,
        ..Default::default()
    };

    // Lower-bound breach: |0.15 - 0.10| = 0.05 > sigma_Z = 0.03 => rho_raw = +1.0533 > 1.
    let cal_lo = try_calibrate_fx_triangle_local_corr(
        &market,
        1.0,
        &ConstantFxLocalVol::try_new(0.15).unwrap(),
        &ConstantFxLocalVol::try_new(0.10).unwrap(),
        &ConstantFxLocalVol::try_new(0.03).unwrap(),
        &cfg,
    )
    .unwrap();
    let d_lo = cal_lo.arbitrage_diagnostic;
    assert!(d_lo.triangle_inequality_violated);
    assert!(d_lo.clamp_activated);
    assert!(d_lo.max_lower_bound_violation > 0.019);
    assert_eq!(d_lo.max_upper_bound_violation, 0.0);
    assert!(d_lo.max_raw_corr > 1.05);
    assert!(d_lo.max_clamped_corr <= cfg.rho_max);
    assert!(d_lo.worst_violation_time.is_some());
    assert!((cal_lo.terminal_total_mass - 1.0).abs() < 1e-12);
    assert!((cal_lo.terminal_martingale_x - 1.0).abs() < 1e-12);
    assert!((cal_lo.terminal_martingale_y - 1.0).abs() < 1e-12);

    // Upper-bound breach: 0.10 + 0.09 = 0.19 < sigma_Z = 0.22 => rho_raw = -1.6833 < -1.
    let cal_hi = try_calibrate_fx_triangle_local_corr(
        &market,
        1.0,
        &ConstantFxLocalVol::try_new(0.10).unwrap(),
        &ConstantFxLocalVol::try_new(0.09).unwrap(),
        &ConstantFxLocalVol::try_new(0.22).unwrap(),
        &cfg,
    )
    .unwrap();
    let d_hi = cal_hi.arbitrage_diagnostic;
    assert!(d_hi.triangle_inequality_violated);
    assert!(d_hi.clamp_activated);
    assert!(d_hi.max_upper_bound_violation > 0.029);
    assert_eq!(d_hi.max_lower_bound_violation, 0.0);
    assert!(d_hi.min_raw_corr < -1.6);
    assert!(d_hi.min_clamped_corr >= -cfg.rho_max);
    assert!(d_hi.clamped_mass_fraction > 0.5);
    assert!((cal_hi.terminal_total_mass - 1.0).abs() < 1e-12);

    // 3. Error contracts & ZERO tape leaks under TapeScope::rollback_on_err.
    let _guard = TapeScope::guard();
    let x_live = TapeScope::with_active(|t| t.input(162.0));
    let y_live = TapeScope::with_active(|t| t.input(150.0));
    let r0 = TapeScope::with_active(|t| t.input(0.005));
    let r1 = TapeScope::with_active(|t| t.input(0.030));
    let r2 = TapeScope::with_active(|t| t.input(0.048));
    let valid_mkt = FxTriangleMarket::try_from_flat_rates(x_live, y_live, r0, r1, r2).unwrap();
    let lv_ok = ConstantFxLocalVol::try_new(TapeVar::from_f64(0.10)).unwrap();
    let cal_ok =
        try_calibrate_fx_triangle_local_corr(&valid_mkt, 1.0, &lv_ok, &lv_ok, &lv_ok, &cfg)
            .unwrap();

    let tape_len = || TapeScope::with_active(|t| t.len());
    let before = tape_len();

    // 3a. Invalid market spot / NaN rate / malformed discount table.
    assert!(matches!(
        FxTriangleMarket::try_from_flat_rates(TapeVar::from_f64(-1.0), y_live, r0, r1, r2),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(tape_len(), before);

    assert!(matches!(
        FxTriangleDiscountCurve::try_table(
            vec![0.0, 0.5, 0.5],
            vec![
                TapeVar::one(),
                TapeVar::from_f64(0.99),
                TapeVar::from_f64(0.98)
            ]
        ),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(tape_len(), before);

    // 3b. Oversized grid / step caps rejected prior to allocation.
    let bad_cal_cfg = FxTriangleCalibrationConfig {
        nx: 1000,
        ny: 1000,
        ..cfg
    };
    assert!(matches!(
        try_calibrate_fx_triangle_local_corr(&valid_mkt, 1.0, &lv_ok, &lv_ok, &lv_ok, &bad_cal_cfg),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(tape_len(), before);

    let bad_adi_cap = FxTriangleAdiConfig {
        nx: 41,
        ny: 41,
        max_cells: 1000,
        ..Default::default()
    };
    assert!(matches!(
        try_price_fx_triangle_exotic_adi(
            &cal_ok,
            &FxTrianglePayoff::LegXVanilla {
                strike: TapeVar::from_f64(160.0),
                is_call: true
            },
            &bad_adi_cap
        ),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(tape_len(), before);

    let bad_adi_steps = FxTriangleAdiConfig {
        nt: MAX_TRIANGLE_TIME_STEPS + 1,
        ..Default::default()
    };
    assert!(matches!(
        try_price_fx_triangle_exotic_adi(
            &cal_ok,
            &FxTrianglePayoff::LegXVanilla {
                strike: TapeVar::from_f64(160.0),
                is_call: true
            },
            &bad_adi_steps
        ),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(tape_len(), before);

    // 3c. Invalid payoff specifications (inverted corridor, out-of-range discrete barrier).
    assert!(matches!(
        try_price_fx_triangle_exotic_adi(
            &cal_ok,
            &FxTrianglePayoff::DualCurrencyCorridorDigital {
                lower_x: TapeVar::from_f64(170.0),
                upper_x: TapeVar::from_f64(150.0),
                lower_y: TapeVar::from_f64(140.0),
                upper_y: TapeVar::from_f64(160.0),
                notional: TapeVar::from_f64(100.0),
            },
            &FxTriangleAdiConfig::default()
        ),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(tape_len(), before);

    assert!(matches!(
        try_price_fx_triangle_exotic_adi(
            &cal_ok,
            &FxTrianglePayoff::CrossPairKnockOut {
                strike_z: TapeVar::from_f64(1.08),
                is_call: true,
                barrier_y: TapeVar::from_f64(165.0),
                barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
                monitoring: TriangleBarrierMonitoring::Discrete {
                    times: vec![0.5, 1.5],
                },
                settle_in_pivot_c2: true,
                notional: TapeVar::from_f64(1.0),
            },
            &FxTriangleAdiConfig::default()
        ),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(tape_len(), before);

    // 3d. Implied vol IFT inversion rejects arbitrage-violating price with zero tape leak.
    assert!(matches!(
        try_implied_black_vol_ift(
            x_live,
            TapeVar::from_f64(160.0),
            1.0,
            TapeVar::from_f64(0.5),
            true
        ),
        Err(FxTriangleError::ImpliedVolFailed(_))
    ));
    assert_eq!(tape_len(), before);

    // 3e. Closed-form analytical pricers reject |rho| >= 1 with zero tape leak.
    assert!(matches!(
        try_price_stulz_rainbow_closed_form(
            &valid_mkt,
            1.0,
            TapeVar::from_f64(0.1),
            TapeVar::from_f64(0.1),
            TapeVar::from_f64(1.0),
            RainbowKind::BestOf,
            true,
            TapeVar::one(),
            TapeVar::one(),
            TapeVar::from_f64(150.0),
            TapeVar::one(),
        ),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(tape_len(), before);

    // 3f. MC path / step caps & zero-path rejection.
    let cal_primal = cal_ok.to_primal();
    let bad_mc = FxTriangleMcConfig {
        n_paths: MAX_TRIANGLE_MC_PATHS + 1,
        steps_per_year: 50,
        seed: 1,
    };
    assert!(matches!(
        try_price_fx_triangle_exotic_mc(
            &cal_primal,
            &FxTrianglePayoff::LegXVanilla {
                strike: 160.0,
                is_call: true
            },
            &bad_mc
        ),
        Err(FxTriangleError::InvalidInput(_))
    ));
    const { assert!(MAX_TRIANGLE_GRID_CELLS >= 250_000) };

    // 3g. Multi-tenor SabrFxDupireSurface error contracts (empty / non-increasing expiries).
    assert!(matches!(
        SabrFxDupireSurface::<TapeVar>::try_from_sections(vec![]),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(tape_len(), before);
}

#[test]
fn test_continuous_ko_ad_pde_greeks_multi_tenor_sabr_and_edge_cases() {
    let market = realistic_eur_usd_jpy_market();
    let quotes = realistic_eur_usd_jpy_quotes();
    let expiry = 0.75;

    let cal_cfg = FxTriangleCalibrationConfig {
        nx: 35,
        ny: 35,
        nz: 35,
        nt: 20,
        rannacher_substeps: 3,
        predictor_corrector_steps: 2,
        fixed_half_widths: Some((0.60, 0.55, 0.45)),
        ..Default::default()
    };
    let adi_cfg = FxTriangleAdiConfig {
        nx: 35,
        ny: 35,
        nt: 24,
        rannacher_steps: 2,
        ..Default::default()
    };

    // 1. Continuous CrossPairKnockOut 9-pillar TapeVar cross-vega vs central FD.
    let ko_payoff = FxTrianglePayoff::CrossPairKnockOut {
        strike_z: 1.07,
        is_call: true,
        barrier_y: 163.0,
        barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
        monitoring: TriangleBarrierMonitoring::Continuous,
        settle_in_pivot_c2: true,
        notional: 100.0,
    };
    let ko_risk = try_compute_fx_triangle_nine_pillar_risk(
        market.spot_x,
        market.spot_y,
        0.005,
        0.030,
        0.048,
        expiry,
        &quotes,
        FxTriangleSmileBackend::VannaVolga,
        &ko_payoff,
        &cal_cfg,
        &adi_cfg,
    )
    .unwrap();
    let ko_vegas = [
        ko_risk.leg_x_quote_vegas[0],
        ko_risk.leg_x_quote_vegas[1],
        ko_risk.leg_x_quote_vegas[2],
        ko_risk.leg_y_quote_vegas[0],
        ko_risk.leg_y_quote_vegas[1],
        ko_risk.leg_y_quote_vegas[2],
        ko_risk.cross_z_quote_vegas[0],
        ko_risk.cross_z_quote_vegas[1],
        ko_risk.cross_z_quote_vegas[2],
    ];
    let h = 1e-5;
    for (idx, &ko_vega) in ko_vegas.iter().enumerate() {
        let mut qp = quotes;
        let mut qm = quotes;
        let bump = |q: &mut FxTriangleNinePillarQuotes<f64>, d: f64| match idx {
            0 => q.leg_x.atm_vol += d,
            1 => q.leg_x.rr_25d += d,
            2 => q.leg_x.bf_25d += d,
            3 => q.leg_y.atm_vol += d,
            4 => q.leg_y.rr_25d += d,
            5 => q.leg_y.bf_25d += d,
            6 => q.cross_z.atm_vol += d,
            7 => q.cross_z.rr_25d += d,
            8 => q.cross_z.bf_25d += d,
            _ => unreachable!(),
        };
        bump(&mut qp, h);
        bump(&mut qm, -h);
        let (_, rp) = try_calibrate_and_price_triangle_from_quotes(
            market.spot_x,
            market.spot_y,
            0.005,
            0.030,
            0.048,
            expiry,
            &qp,
            FxTriangleSmileBackend::VannaVolga,
            &ko_payoff,
            &cal_cfg,
            &adi_cfg,
        )
        .unwrap();
        let (_, rm) = try_calibrate_and_price_triangle_from_quotes(
            market.spot_x,
            market.spot_y,
            0.005,
            0.030,
            0.048,
            expiry,
            &qm,
            FxTriangleSmileBackend::VannaVolga,
            &ko_payoff,
            &cal_cfg,
            &adi_cfg,
        )
        .unwrap();
        let fd = (rp.price - rm.price) / (2.0 * h);
        assert!(
            (ko_vega - fd).abs() < 5e-4 * (1.0 + fd.abs()),
            "Continuous KO pillar {idx} TapeVar={ko_vega} vs FD={fd}"
        );
    }

    // 2. PDE spatial Greeks Euler-homogeneity check on CrossPairVanilla settled in C2:
    // V_C2(X0, Y0) is degree-0 homogeneous in (X0, Y0) => X0 * delta_x + Y0 * delta_y == 0.
    let lv_x = ConstantFxLocalVol::try_new(0.11).unwrap();
    let lv_y = ConstantFxLocalVol::try_new(0.10).unwrap();
    let lv_z = ConstantFxLocalVol::try_new(0.08).unwrap();
    let cal_flat =
        try_calibrate_fx_triangle_local_corr(&market, 1.0, &lv_x, &lv_y, &lv_z, &cal_cfg).unwrap();
    let cv_rep = try_price_fx_triangle_exotic_adi(
        &cal_flat,
        &FxTrianglePayoff::CrossPairVanilla {
            strike_z: 1.08,
            is_call: true,
            settle_in_pivot_c2: true,
        },
        &FxTriangleAdiConfig {
            nx: 51,
            ny: 51,
            nt: 40,
            ..Default::default()
        },
    )
    .unwrap();
    let euler_res = market.spot_x * cv_rep.delta_x + market.spot_y * cv_rep.delta_y;
    assert!(
        euler_res.abs() < 1e-3,
        "CrossPairVanilla C2 Euler homogeneity X0*dX + Y0*dY = {euler_res}"
    );
    // Also verify PDE spatial deltas match exact Black-76 cross-pair spot deltas.
    let fz = market.forward_z(1.0);
    let df_c1 = market.df_c1(1.0);
    let d1_z = ((fz / 1.08).ln() + 0.5 * 0.08 * 0.08) / 0.08;
    let bs_delta_z = df_c1 * d1_z.norm_cdf();
    let exact_dx = bs_delta_z / market.spot_y;
    let exact_dy = -bs_delta_z * market.spot_x / (market.spot_y * market.spot_y);
    assert!(
        (cv_rep.delta_x - exact_dx).abs() < 2e-5,
        "PDE delta_x={} vs exact={}",
        cv_rep.delta_x,
        exact_dx
    );
    assert!(
        (cv_rep.delta_y - exact_dy).abs() < 2e-5,
        "PDE delta_y={} vs exact={}",
        cv_rep.delta_y,
        exact_dy
    );
    assert!(cv_rep.gamma_xx > 0.0 && cv_rep.cross_gamma_xy < 0.0);

    // 3. Multi-tenor SabrFxDupireSurface (6M + 1Y) + non-flat YieldTermStructure curves.
    let ref_date = Date::from_ymd(2026, 1, 2).unwrap();
    let p0 = DiscountCurve::try_new(
        ref_date,
        vec![0.5, 1.0, 2.0],
        vec![
            (-0.004 * 0.5_f64).exp(),
            (-0.0055_f64).exp(),
            (-0.013_f64).exp(),
        ],
    )
    .unwrap();
    let p1 = DiscountCurve::try_new(
        ref_date,
        vec![0.5, 1.0, 2.0],
        vec![
            (-0.028 * 0.5_f64).exp(),
            (-0.030_f64).exp(),
            (-0.062_f64).exp(),
        ],
    )
    .unwrap();
    let p2 = DiscountCurve::try_new(
        ref_date,
        vec![0.5, 1.0, 2.0],
        vec![
            (-0.049 * 0.5_f64).exp(),
            (-0.047_f64).exp(),
            (-0.090_f64).exp(),
        ],
    )
    .unwrap();
    let curve_mkt = FxTriangleMarket::try_from_yield_curves(
        162.0,
        150.0,
        &p0,
        &p1,
        &p2,
        &[0.0, 0.25, 0.5, 0.75, 1.0, 1.5],
    )
    .unwrap();

    let conv = SabrFxDeltaConvention::SpotUnadjusted;
    let build_2tenor_sabr =
        |spot: f64, rd: f64, rf: f64, q6m: FxSmileQuote<f64>, q1y: FxSmileQuote<f64>| {
            let s6m = SabrFxDeltaSmileSection::try_calibrate(
                spot,
                rd,
                rf,
                0.5,
                1.0,
                conv,
                &FxMarketSmileQuotes::three_point(q6m.atm_vol, q6m.rr_25d, q6m.bf_25d),
            )
            .unwrap()
            .smile;
            let s1y = SabrFxDeltaSmileSection::try_calibrate(
                spot,
                rd,
                rf,
                1.0,
                1.0,
                conv,
                &FxMarketSmileQuotes::three_point(q1y.atm_vol, q1y.rr_25d, q1y.bf_25d),
            )
            .unwrap()
            .smile;
            SabrFxDupireSurface::try_from_sections(vec![s6m, s1y]).unwrap()
        };
    let surf_x = build_2tenor_sabr(
        162.0,
        0.0055,
        0.030,
        FxSmileQuote {
            atm_vol: 0.105,
            rr_25d: -0.012,
            bf_25d: 0.0030,
        },
        quotes.leg_x,
    );
    let surf_y = build_2tenor_sabr(
        150.0,
        0.0055,
        0.047,
        FxSmileQuote {
            atm_vol: 0.096,
            rr_25d: -0.009,
            bf_25d: 0.0028,
        },
        quotes.leg_y,
    );
    let surf_z = build_2tenor_sabr(
        162.0 / 150.0,
        0.047,
        0.030,
        FxSmileQuote {
            atm_vol: 0.075,
            rr_25d: -0.005,
            bf_25d: 0.0020,
        },
        quotes.cross_z,
    );
    let cal_mt = try_calibrate_fx_triangle_local_corr(
        &curve_mkt,
        1.0,
        &surf_x,
        &surf_y,
        &surf_z,
        &FxTriangleCalibrationConfig {
            nx: 51,
            ny: 51,
            nz: 51,
            nt: 32,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((cal_mt.terminal_total_mass - 1.0).abs() < 1e-12);
    assert!((cal_mt.terminal_martingale_x - 1.0).abs() < 1e-12);
    assert!((cal_mt.terminal_martingale_y - 1.0).abs() < 1e-12);
    assert!(!cal_mt.arbitrage_diagnostic.triangle_inequality_violated);

    // 4. Edge-case immediate KO breach & small MC path counts (1, 2, 3, 17).
    let breached_ko = FxTrianglePayoff::CrossPairKnockOut {
        strike_z: 1.08,
        is_call: true,
        barrier_y: 145.0, // Below spot_y = 150 => immediate up-and-out breach!
        barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
        monitoring: TriangleBarrierMonitoring::Continuous,
        settle_in_pivot_c2: true,
        notional: 100.0,
    };
    let adi_zero = try_price_fx_triangle_exotic_adi(&cal_mt, &breached_ko, &adi_cfg).unwrap();
    let mc_zero =
        try_price_fx_triangle_exotic_mc(&cal_mt, &breached_ko, &FxTriangleMcConfig::default())
            .unwrap();
    assert_eq!(adi_zero.price, 0.0);
    assert_eq!(mc_zero.price, 0.0);
    assert_eq!(mc_zero.std_error, 0.0);

    for n_paths in [1usize, 2, 3, 17] {
        let est = try_price_fx_triangle_exotic_mc(
            &cal_mt,
            &FxTrianglePayoff::MargrabeExchange {
                weight_x: 1.0,
                weight_y: 1.08,
            },
            &FxTriangleMcConfig {
                n_paths,
                steps_per_year: 24,
                seed: 99,
            },
        )
        .unwrap();
        assert_eq!(est.paths_simulated, n_paths);
        assert!(est.price.is_finite() && est.price >= 0.0);
        assert!(est.std_error.is_finite() && est.std_error >= 0.0);
        if n_paths <= 2 {
            assert_eq!(est.std_error, 0.0);
        }
    }
}

// =============================================================================
// Barrier Edge-Case, Custom-Surface Validation & AD Regression Tests
// =============================================================================

#[test]
fn test_regression_discrete_barrier_near_zero_near_expiry_and_short_expiry() {
    let market = realistic_eur_usd_jpy_market();
    let expiry = 1.0;
    let lv_x = ConstantFxLocalVol::try_new(0.11).unwrap();
    let lv_y = ConstantFxLocalVol::try_new(0.10).unwrap();
    let lv_z = ConstantFxLocalVol::try_new(0.078).unwrap();

    let cal_cfg = FxTriangleCalibrationConfig {
        nx: 41,
        ny: 41,
        nz: 41,
        nt: 24,
        ..Default::default()
    };
    let cal = try_calibrate_fx_triangle_local_corr(&market, expiry, &lv_x, &lv_y, &lv_z, &cal_cfg)
        .unwrap();
    let adi_cfg = FxTriangleAdiConfig {
        nx: 41,
        ny: 41,
        nt: 24,
        rannacher_steps: 2,
        ..Default::default()
    };
    let mc_cfg = FxTriangleMcConfig {
        n_paths: 16_384,
        steps_per_year: 40,
        seed: 202_601,
    };

    // 1. Near-0 discrete observation (td = 1e-13 * expiry) merged into t = 0:
    //    breached UpAndOut, DownAndOut, and exact boundary equality must all knock out to 0.0.
    for (barrier_y, dir) in [
        (145.0, FxTriangleKnockOutDirection::UpAndOut),
        (150.0, FxTriangleKnockOutDirection::UpAndOut),
        (155.0, FxTriangleKnockOutDirection::DownAndOut),
        (150.0, FxTriangleKnockOutDirection::DownAndOut),
    ] {
        let breached_disc = FxTrianglePayoff::CrossPairKnockOut {
            strike_z: 1.08,
            is_call: true,
            barrier_y,
            barrier_dir: dir,
            monitoring: TriangleBarrierMonitoring::Discrete {
                times: vec![1e-13 * expiry],
            },
            settle_in_pivot_c2: true,
            notional: 100.0,
        };
        let adi = try_price_fx_triangle_exotic_adi(&cal, &breached_disc, &adi_cfg).unwrap();
        let mc = try_price_fx_triangle_exotic_mc(&cal, &breached_disc, &mc_cfg).unwrap();
        assert_eq!(
            adi.price, 0.0,
            "ADI near-0 breached ({dir:?}, H={barrier_y})"
        );
        assert_eq!(adi.delta_x, 0.0);
        assert_eq!(adi.delta_y, 0.0);
        assert_eq!(adi.time_steps_executed, 0);
        assert_eq!(mc.price, 0.0, "MC near-0 breached ({dir:?}, H={barrier_y})");
        assert_eq!(mc.std_error, 0.0);
        assert_eq!(mc.time_steps, 0);
    }

    // Near-0 UN-breached discrete observation must survive at t = 0 and equal the cross vanilla.
    let unbreached_disc = FxTrianglePayoff::CrossPairKnockOut {
        strike_z: 1.08,
        is_call: true,
        barrier_y: 155.0,
        barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
        monitoring: TriangleBarrierMonitoring::Discrete {
            times: vec![1e-13 * expiry],
        },
        settle_in_pivot_c2: true,
        notional: 100.0,
    };
    let vanilla_cross = FxTrianglePayoff::CrossPairVanilla {
        strike_z: 1.08,
        is_call: true,
        settle_in_pivot_c2: true,
    };
    let adi_alive = try_price_fx_triangle_exotic_adi(&cal, &unbreached_disc, &adi_cfg).unwrap();
    let adi_van = try_price_fx_triangle_exotic_adi(&cal, &vanilla_cross, &adi_cfg).unwrap();
    assert!(
        (adi_alive.price - 100.0 * adi_van.price).abs() < 1e-12,
        "Near-0 unbreached ADI {} vs 100*vanilla {}",
        adi_alive.price,
        100.0 * adi_van.price
    );
    let mc_alive = try_price_fx_triangle_exotic_mc(&cal, &unbreached_disc, &mc_cfg).unwrap();
    let mc_van = try_price_fx_triangle_exotic_mc(&cal, &vanilla_cross, &mc_cfg).unwrap();
    assert!(
        (mc_alive.price - 100.0 * mc_van.price).abs() < 1e-12,
        "Near-0 unbreached MC {} vs 100*vanilla {}",
        mc_alive.price,
        100.0 * mc_van.price
    );

    // 2. Near-expiry discrete observation in (1e-12*T, 1e-10*T] must be applied ONCE, not twice.
    //    Place the barrier right on a coarse y_grid node so cell_overlap_fraction = 0.5 (0.5^2 = 0.25 if doubled).
    //    Use rannacher_steps = 1 so both td = T and td = T - 5e-11 apply identical post-barrier Rannacher damping.
    let coarse_adi = FxTriangleAdiConfig {
        nx: 21,
        ny: 21,
        nt: 20,
        rannacher_steps: 1,
        ..Default::default()
    };
    let mid_bar_y = market.forward_y(expiry); // y_bar == 0.0 sits right on the center node (overlap = 0.5).
    let make_near_expiry = |td: f64| FxTrianglePayoff::CrossPairKnockOut {
        strike_z: 1.07,
        is_call: true,
        barrier_y: mid_bar_y,
        barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
        monitoring: TriangleBarrierMonitoring::Discrete { times: vec![td] },
        settle_in_pivot_c2: true,
        notional: 100.0,
    };
    let px_exact_t = try_price_fx_triangle_exotic_adi(&cal, &make_near_expiry(expiry), &coarse_adi)
        .unwrap()
        .price;
    let px_merged_lo =
        try_price_fx_triangle_exotic_adi(&cal, &make_near_expiry(expiry - 5e-13), &coarse_adi)
            .unwrap()
            .price;
    let px_merged_hi =
        try_price_fx_triangle_exotic_adi(&cal, &make_near_expiry(expiry + 5e-13), &coarse_adi)
            .unwrap()
            .price;
    let px_window =
        try_price_fx_triangle_exotic_adi(&cal, &make_near_expiry(expiry - 5e-11), &coarse_adi)
            .unwrap()
            .price;
    assert!((px_merged_lo - px_exact_t).abs() < 1e-12);
    assert!((px_merged_hi - px_exact_t).abs() < 1e-12);
    // Before fix, squaring surv_y[j] at y_bar = 0 dropped px_window by > 0.05 on a 21-node grid.
    assert!(
        (px_window - px_exact_t).abs() < 1e-5,
        "Near-expiry double-application check: td=T-5e-11 gave {px_window} vs td=T {px_exact_t}"
    );
    let mc_exact_t = try_price_fx_triangle_exotic_mc(&cal, &make_near_expiry(expiry), &mc_cfg)
        .unwrap()
        .price;
    let mc_window =
        try_price_fx_triangle_exotic_mc(&cal, &make_near_expiry(expiry - 5e-11), &mc_cfg)
            .unwrap()
            .price;
    assert!(
        (mc_window - mc_exact_t).abs() < 1e-2,
        "MC near-expiry mismatch: {mc_window} vs {mc_exact_t}"
    );

    // 3. Very short expiry (expiry = 1e-9, dt = 5e-11 < 1e-10): exact scale invariance with T = 1.0
    //    under zero rates proves interior steps are NOT falsely flagged as barrier observations.
    let zero_mkt = FxTriangleMarket::try_from_flat_rates(162.0, 150.0, 0.0, 0.0, 0.0).unwrap();
    let short_t = 1e-9;
    let scale = short_t.sqrt();
    let cal_ref = try_calibrate_fx_triangle_local_corr(
        &zero_mkt,
        1.0,
        &ConstantFxLocalVol::try_new(0.11).unwrap(),
        &ConstantFxLocalVol::try_new(0.10).unwrap(),
        &ConstantFxLocalVol::try_new(0.078).unwrap(),
        &FxTriangleCalibrationConfig {
            nx: 35,
            ny: 35,
            nz: 35,
            nt: 20,
            ..Default::default()
        },
    )
    .unwrap();
    let cal_short = try_calibrate_fx_triangle_local_corr(
        &zero_mkt,
        short_t,
        &ConstantFxLocalVol::try_new(0.11 / scale).unwrap(),
        &ConstantFxLocalVol::try_new(0.10 / scale).unwrap(),
        &ConstantFxLocalVol::try_new(0.078 / scale).unwrap(),
        &FxTriangleCalibrationConfig {
            nx: 35,
            ny: 35,
            nz: 35,
            nt: 20,
            ..Default::default()
        },
    )
    .unwrap();
    let pay_ref = FxTrianglePayoff::CrossPairKnockOut {
        strike_z: 1.07,
        is_call: true,
        barrier_y: 155.0,
        barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
        monitoring: TriangleBarrierMonitoring::Discrete { times: vec![1.0] },
        settle_in_pivot_c2: true,
        notional: 100.0,
    };
    let pay_short = FxTrianglePayoff::CrossPairKnockOut {
        strike_z: 1.07,
        is_call: true,
        barrier_y: 155.0,
        barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
        monitoring: TriangleBarrierMonitoring::Discrete {
            times: vec![short_t],
        },
        settle_in_pivot_c2: true,
        notional: 100.0,
    };
    let short_adi_cfg = FxTriangleAdiConfig {
        nx: 35,
        ny: 35,
        nt: 20,
        rannacher_steps: 2,
        ..Default::default()
    };
    let adi_ref = try_price_fx_triangle_exotic_adi(&cal_ref, &pay_ref, &short_adi_cfg).unwrap();
    let adi_short =
        try_price_fx_triangle_exotic_adi(&cal_short, &pay_short, &short_adi_cfg).unwrap();
    assert!(
        (adi_short.price - adi_ref.price).abs() < 1e-8,
        "Short-expiry scale invariance ADI: short={} vs ref={}",
        adi_short.price,
        adi_ref.price
    );
    let mc_ref = try_price_fx_triangle_exotic_mc(
        &cal_ref,
        &pay_ref,
        &FxTriangleMcConfig {
            n_paths: 16_384,
            steps_per_year: 8,
            seed: 555,
        },
    )
    .unwrap();
    let mc_short = try_price_fx_triangle_exotic_mc(
        &cal_short,
        &pay_short,
        &FxTriangleMcConfig {
            n_paths: 16_384,
            steps_per_year: 8,
            seed: 555,
        },
    )
    .unwrap();
    assert!(
        (mc_short.price - mc_ref.price).abs() < 1e-8,
        "Short-expiry scale invariance MC: short={} vs ref={}",
        mc_short.price,
        mc_ref.price
    );
}

#[test]
fn test_regression_continuous_ko_narrow_grid_and_custom_surface_validation() {
    let market = realistic_eur_usd_jpy_market();
    let expiry = 1.0;
    let lv_x = ConstantFxLocalVol::try_new(0.12).unwrap();
    let lv_y = ConstantFxLocalVol::try_new(0.10).unwrap();
    let lv_z = ConstantFxLocalVol::try_new(0.09).unwrap();

    // 1. Narrow half_x continuous KO ADI (where old wall overwrite at i=0, nx-1 injected an O(X_max)
    //    step jump right next to j_bar) vs wide-grid reference and MC.
    let cal_wide = try_calibrate_fx_triangle_local_corr(
        &market,
        expiry,
        &lv_x,
        &lv_y,
        &lv_z,
        &FxTriangleCalibrationConfig {
            nx: 61,
            ny: 61,
            nz: 61,
            nt: 40,
            std_dev_width: 6.0,
            ..Default::default()
        },
    )
    .unwrap();
    let cal_narrow = try_calibrate_fx_triangle_local_corr(
        &market,
        expiry,
        &lv_x,
        &lv_y,
        &lv_z,
        &FxTriangleCalibrationConfig {
            nx: 45,
            ny: 61,
            nz: 45,
            nt: 40,
            fixed_half_widths: Some((0.30, 0.60, 0.50)),
            ..Default::default()
        },
    )
    .unwrap();

    let adi_wide_cfg = FxTriangleAdiConfig {
        nx: 61,
        ny: 61,
        nt: 50,
        rannacher_steps: 2,
        ..Default::default()
    };
    let adi_narrow_cfg = FxTriangleAdiConfig {
        nx: 45,
        ny: 61,
        nt: 50,
        rannacher_steps: 2,
        ..Default::default()
    };

    for (label, payoff) in [
        (
            "Narrow UpAndOut",
            FxTrianglePayoff::CrossPairKnockOut {
                strike_z: 1.06,
                is_call: true,
                barrier_y: 155.0,
                barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
                monitoring: TriangleBarrierMonitoring::Continuous,
                settle_in_pivot_c2: true,
                notional: 100.0,
            },
        ),
        (
            "Narrow DownAndOut",
            FxTrianglePayoff::CrossPairKnockOut {
                strike_z: 1.10,
                is_call: false,
                barrier_y: 145.0,
                barrier_dir: FxTriangleKnockOutDirection::DownAndOut,
                monitoring: TriangleBarrierMonitoring::Continuous,
                settle_in_pivot_c2: true,
                notional: 100.0,
            },
        ),
    ] {
        let wide = try_price_fx_triangle_exotic_adi(&cal_wide, &payoff, &adi_wide_cfg).unwrap();
        let narrow =
            try_price_fx_triangle_exotic_adi(&cal_narrow, &payoff, &adi_narrow_cfg).unwrap();
        assert!(
            (narrow.price - wide.price).abs() < 0.06,
            "{label}: narrow ADI {} vs wide ADI {}",
            narrow.price,
            wide.price
        );
    }

    // 2. validate_calibrated_surface rejects grids not bracketing 0.0 and invalid [0, expiry] times,
    //    with zero tape leaks.
    let _guard = TapeScope::guard();
    let mkt_t = FxTriangleMarket::try_from_flat_rates(
        TapeScope::with_active(|t| t.input(162.0)),
        TapeScope::with_active(|t| t.input(150.0)),
        TapeVar::from_f64(0.005),
        TapeVar::from_f64(0.030),
        TapeVar::from_f64(0.048),
    )
    .unwrap();
    let lv_t = ConstantFxLocalVol::try_new(TapeVar::from_f64(0.10)).unwrap();
    let base_cal = try_calibrate_fx_triangle_local_corr(
        &mkt_t,
        expiry,
        &lv_t,
        &lv_t,
        &lv_t,
        &FxTriangleCalibrationConfig {
            nx: 15,
            ny: 15,
            nz: 15,
            nt: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let simple_pay = FxTrianglePayoff::LegXVanilla {
        strike: TapeVar::from_f64(160.0),
        is_call: true,
    };
    let small_adi = FxTriangleAdiConfig {
        nx: 15,
        ny: 15,
        nt: 4,
        ..Default::default()
    };
    let tape_before = TapeScope::with_active(|t| t.len());

    // 2a. x_grid shifted strictly positive (does not bracket 0.0).
    let mut bad_x = base_cal.clone();
    bad_x.x_grid = (0..bad_x.x_grid.len())
        .map(|i| 0.01 + 0.02 * i as f64)
        .collect();
    assert!(matches!(
        try_price_fx_triangle_exotic_adi(&bad_x, &simple_pay, &small_adi),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), tape_before);

    // 2b. y_grid non-positive (*y_grid.last() == 0.0).
    let mut bad_y = base_cal.clone();
    let ny = bad_y.y_grid.len();
    bad_y.y_grid = (0..ny).map(|j| -0.02 * (ny - 1 - j) as f64).collect();
    assert!(matches!(
        try_price_fx_triangle_exotic_adi(&bad_y, &simple_pay, &small_adi),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), tape_before);

    // 2c. z_grid non-negative (z_grid[0] == 0.0).
    let mut bad_z = base_cal.clone();
    bad_z.z_grid = (0..bad_z.z_grid.len()).map(|k| 0.02 * k as f64).collect();
    assert!(matches!(
        try_price_fx_triangle_exotic_adi(&bad_z, &simple_pay, &small_adi),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), tape_before);

    // 2d. times[0] != 0.0 (both positive and negative) and times.last() != expiry.
    let mut bad_t0_pos = base_cal.clone();
    bad_t0_pos.times[0] = 0.05;
    assert!(matches!(
        try_price_fx_triangle_exotic_adi(&bad_t0_pos, &simple_pay, &small_adi),
        Err(FxTriangleError::InvalidInput(_))
    ));
    let mut bad_t0_neg = base_cal.clone();
    bad_t0_neg.times[0] = -0.01;
    assert!(matches!(
        try_price_fx_triangle_exotic_adi(&bad_t0_neg, &simple_pay, &small_adi),
        Err(FxTriangleError::InvalidInput(_))
    ));
    let mut bad_t_end = base_cal.clone();
    *bad_t_end.times.last_mut().unwrap() = 0.9 * expiry;
    assert!(matches!(
        try_price_fx_triangle_exotic_adi(&bad_t_end, &simple_pay, &small_adi),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), tape_before);

    // 3. Valid custom surface with ultra-narrow y_grid (*y_grid.last() == 1e-5 <= 2e-4) and u_y0
    //    near 0 must NOT panic in .clamp(...) for either UpAndOut or DownAndOut continuous KO.
    let mut tiny_y = base_cal.to_primal();
    let ny = tiny_y.y_grid.len();
    tiny_y.y_grid = (0..ny)
        .map(|j| -1e-5 + 2e-5 * (j as f64 / (ny - 1) as f64))
        .collect();
    for (barrier_y, dir) in [
        (
            market.spot_y * 1.00005,
            FxTriangleKnockOutDirection::UpAndOut,
        ),
        (
            market.spot_y * 0.99995,
            FxTriangleKnockOutDirection::DownAndOut,
        ),
    ] {
        let rep = try_price_fx_triangle_exotic_adi(
            &tiny_y,
            &FxTrianglePayoff::CrossPairKnockOut {
                strike_z: 1.08,
                is_call: true,
                barrier_y,
                barrier_dir: dir,
                monitoring: TriangleBarrierMonitoring::Continuous,
                settle_in_pivot_c2: true,
                notional: 100.0,
            },
            &small_adi,
        )
        .unwrap();
        assert!(rep.price.is_finite() && rep.price >= 0.0);
        assert!(rep.delta_x.is_finite() && rep.delta_y.is_finite());
    }
}

#[test]
fn test_regression_stulz_rainbow_zero_strike_ad_and_overflow_guard() {
    let expiry = 1.0;
    let notional_val = 100.0;
    let r0_val = 0.005;
    let df0_val = (-r0_val * expiry).exp();

    // 1. Dual<2>: strike = Dual::variable(0.0, 0), r0 = Dual::variable(0.005, 1).
    let mkt_d1 = FxTriangleMarket::try_from_flat_rates(
        Dual::<2>::from_f64(162.0),
        Dual::<2>::from_f64(150.0),
        Dual::<2>::variable(r0_val, 1),
        Dual::<2>::from_f64(0.030),
        Dual::<2>::from_f64(0.048),
    )
    .unwrap();
    let strike_d1 = Dual::<2>::variable(0.0, 0);
    let sx_sc = 1.0 / 162.0;
    let sy_sc = 1.0 / 150.0;

    for kind in [RainbowKind::WorstOf, RainbowKind::BestOf] {
        let call_d1 = try_price_stulz_rainbow_closed_form(
            &mkt_d1,
            expiry,
            Dual::from_f64(0.12),
            Dual::from_f64(0.10),
            Dual::from_f64(0.65),
            kind,
            true,
            Dual::from_f64(sx_sc),
            Dual::from_f64(sy_sc),
            strike_d1,
            Dual::from_f64(notional_val),
        )
        .unwrap();
        let expected_dk = -notional_val * df0_val;
        assert!(
            (call_d1.d[0] - expected_dk).abs() < 1e-12,
            "{kind:?} call dV/dK at K=0: got {}, expected {expected_dk}",
            call_d1.d[0]
        );
        // Right-sided finite difference check at K = eps = 1e-6.
        let mkt_f64 = realistic_eur_usd_jpy_market();
        let eps = 1e-6;
        let v_eps = try_price_stulz_rainbow_closed_form(
            &mkt_f64,
            expiry,
            0.12,
            0.10,
            0.65,
            kind,
            true,
            sx_sc,
            sy_sc,
            eps,
            notional_val,
        )
        .unwrap();
        let fd_dk = (v_eps - call_d1.val) / eps;
        assert!(
            (call_d1.d[0] - fd_dk).abs() < 1e-6,
            "{kind:?} call dV/dK={} vs right-FD={fd_dk}",
            call_d1.d[0]
        );

        let put_d1 = try_price_stulz_rainbow_closed_form(
            &mkt_d1,
            expiry,
            Dual::from_f64(0.12),
            Dual::from_f64(0.10),
            Dual::from_f64(0.65),
            kind,
            false,
            Dual::from_f64(sx_sc),
            Dual::from_f64(sy_sc),
            strike_d1,
            Dual::from_f64(notional_val),
        )
        .unwrap();
        assert_eq!(put_d1.val, 0.0);
        assert_eq!(put_d1.d[0], 0.0);
    }

    // 2. Dual2<2>: verify exact mixed rate-strike Hessian d2V/(dK dr0) = notional * T * df0.
    let mkt_d2 = FxTriangleMarket::try_from_flat_rates(
        Dual2::<2>::from_f64(162.0),
        Dual2::<2>::from_f64(150.0),
        Dual2::<2>::variable(r0_val, 1),
        Dual2::<2>::from_f64(0.030),
        Dual2::<2>::from_f64(0.048),
    )
    .unwrap();
    let call_d2 = try_price_stulz_rainbow_closed_form(
        &mkt_d2,
        expiry,
        Dual2::from_f64(0.12),
        Dual2::from_f64(0.10),
        Dual2::from_f64(0.65),
        RainbowKind::WorstOf,
        true,
        Dual2::from_f64(sx_sc),
        Dual2::from_f64(sy_sc),
        Dual2::variable(0.0, 0),
        Dual2::from_f64(notional_val),
    )
    .unwrap();
    assert!((call_d2.d1[0] - (-notional_val * df0_val)).abs() < 1e-12);
    assert!(call_d2.d2[0][0].abs() < 1e-15);
    assert!(
        (call_d2.d2[0][1] - notional_val * expiry * df0_val).abs() < 1e-12,
        "Mixed Hessian d2V/(dK dr0)={}, expected {}",
        call_d2.d2[0][1],
        notional_val * expiry * df0_val
    );

    // 3. Overflow at strike == 0.0 must be caught by all_lanes_finite() with zero tape leak.
    let _guard = TapeScope::guard();
    let mkt_t = FxTriangleMarket::try_from_flat_rates(
        TapeVar::from_f64(162.0),
        TapeVar::from_f64(150.0),
        TapeVar::from_f64(r0_val),
        TapeVar::from_f64(0.030),
        TapeVar::from_f64(0.048),
    )
    .unwrap();
    let k_zero_t = TapeScope::with_active(|t| t.input(0.0));
    let before = TapeScope::with_active(|t| t.len());
    let overflow_res = try_price_stulz_rainbow_closed_form(
        &mkt_t,
        expiry,
        TapeVar::from_f64(0.12),
        TapeVar::from_f64(0.10),
        TapeVar::from_f64(0.65),
        RainbowKind::BestOf,
        true,
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(1.0),
        k_zero_t,
        TapeVar::from_f64(1e308),
    );
    assert!(matches!(
        overflow_res,
        Err(FxTriangleError::NonFiniteOutput)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn test_regression_smooth_clamp_and_implied_vol_ift_edge_guards() {
    // 1. smooth_clamp_correlation guards non-positive, non-finite, and subnormal rho_max cleanly.
    for bad_rho_max in [
        0.0,
        -0.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(1),
    ] {
        let (v_nz, hit_nz) = smooth_clamp_correlation(Dual::<1>::variable(0.45, 0), bad_rho_max);
        assert!(
            v_nz.all_lanes_finite(),
            "non-finite output for rho_max={bad_rho_max}"
        );
        assert_eq!(v_nz.val, 0.0);
        assert_eq!(v_nz.d[0], 0.0);
        assert!(hit_nz);

        let (v_z, hit_z) = smooth_clamp_correlation(0.0_f64, bad_rho_max);
        assert_eq!(v_z, 0.0);
        assert!(!hit_z);
    }

    // 2. try_implied_black_vol_ift near-zero-vega guard (near upper bound and deep OTM) + zero tape leaks.
    let _guard = TapeScope::guard();
    let f_live = TapeScope::with_active(|t| t.input(100.0));
    let k_live = TapeScope::with_active(|t| t.input(100.0));
    let before = TapeScope::with_active(|t| t.len());

    // Price at upper * (1 - 1.5e-15) passes the 1e-15 bound check but has near-zero vega (phi(d1) < 1e-14).
    let near_upper_call = try_implied_black_vol_ift(
        f_live,
        k_live,
        1.0,
        TapeVar::from_f64(100.0 * (1.0 - 1.5e-15)),
        true,
    );
    assert!(matches!(
        near_upper_call,
        Err(FxTriangleError::ImpliedVolFailed(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let near_upper_put = try_implied_black_vol_ift(
        f_live,
        k_live,
        1.0,
        TapeVar::from_f64(100.0 * (1.0 - 1.5e-15)),
        false,
    );
    assert!(matches!(
        near_upper_put,
        Err(FxTriangleError::ImpliedVolFailed(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Deep OTM put with K << F: phi(d1) = (K/F) * phi(d2) << 1e-14 -> near-zero vega guard fires cleanly.
    let deep_otm = try_implied_black_vol_ift(
        TapeVar::from_f64(1000.0),
        TapeVar::from_f64(1.0),
        0.25,
        TapeVar::from_f64(2e-15),
        false,
    );
    assert!(matches!(
        deep_otm,
        Err(FxTriangleError::ImpliedVolFailed(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. Small-spread ATM ln_1p path: accurate primal IV and exact Dual<2> sensitivities vs central FD.
    let f0 = 100.0;
    let k0 = 100.0 + 1e-8; // |(f0 - k0) / k0| == 1e-10 <= 1e-4
    let t_exp = 0.75;
    let true_sigma = 0.22;
    let price0 = ql_vol::black76_undiscounted(f0, k0, true_sigma, t_exp, true);
    let iv_d = try_implied_black_vol_ift(
        Dual::<2>::variable(f0, 0),
        Dual::<2>::variable(k0, 1),
        t_exp,
        Dual::<2>::from_f64(price0),
        true,
    )
    .unwrap();
    assert!((iv_d.val - true_sigma).abs() < 1e-12);
    let h = 1e-5;
    let iv_fp = try_implied_black_vol_ift(f0 + h, k0, t_exp, price0, true).unwrap();
    let iv_fm = try_implied_black_vol_ift(f0 - h, k0, t_exp, price0, true).unwrap();
    let iv_kp = try_implied_black_vol_ift(f0, k0 + h, t_exp, price0, true).unwrap();
    let iv_km = try_implied_black_vol_ift(f0, k0 - h, t_exp, price0, true).unwrap();
    let fd_df = (iv_fp - iv_fm) / (2.0 * h);
    let fd_dk = (iv_kp - iv_km) / (2.0 * h);
    assert!(
        (iv_d.d[0] - fd_df).abs() < 1e-8,
        "ln_1p d(sigma)/dF={} vs FD={fd_df}",
        iv_d.d[0]
    );
    assert!(
        (iv_d.d[1] - fd_dk).abs() < 1e-8,
        "ln_1p d(sigma)/dK={} vs FD={fd_dk}",
        iv_d.d[1]
    );
}

#[test]
fn test_regression_t0_diagnostic_bounds_in_arbitrage_report() {
    let market = realistic_eur_usd_jpy_market();
    let cfg = FxTriangleCalibrationConfig {
        nx: 25,
        ny: 25,
        nz: 25,
        nt: 12,
        ..Default::default()
    };

    // Case A: Triangle inequality breach & clamp activation ONLY at t = 0 (t > 0 is interior & valid).
    // sig_x = 0.15, sig_y = 0.10, sig_z(0) = 0.02 => atm_rho = 1.07 > 1; sig_z(t > 0) = 0.12 => rho = 0.6033.
    let lv_z_t0_breach = |t: f64, _z: f64, _fwd: f64| -> Result<f64, FxTriangleError> {
        Ok(if t == 0.0 { 0.02 } else { 0.12 })
    };
    let cal_a = try_calibrate_fx_triangle_local_corr(
        &market,
        1.0,
        &ConstantFxLocalVol::try_new(0.15).unwrap(),
        &ConstantFxLocalVol::try_new(0.10).unwrap(),
        &lv_z_t0_breach,
        &cfg,
    )
    .unwrap();
    let da = cal_a.arbitrage_diagnostic;
    let expected_atm_rho_a = (0.15_f64.powi(2) + 0.10_f64.powi(2) - 0.02_f64.powi(2)) / 0.03;
    let (expected_clamped_a, _) = smooth_clamp_correlation(expected_atm_rho_a, cfg.rho_max);
    assert!(da.triangle_inequality_violated);
    assert!(da.clamp_activated);
    assert!(da.clamped_node_count >= 1);
    assert!(da.clamped_mass_fraction > 0.0);
    assert!((da.max_raw_corr - expected_atm_rho_a).abs() < 1e-12);
    assert!(da.max_clamped_corr >= expected_clamped_a - 1e-12);
    assert_eq!(da.worst_violation_time, Some(0.0));
    assert_eq!(da.worst_violation_z, Some(0.0));

    // Case B: Negative soft-clamp activation ONLY at t = 0 (without triangle violation: atm_rho = -0.98).
    let sig_z_neg = (2.0 * 0.01 * (1.0 + 0.98_f64)).sqrt();
    let lv_z_t0_soft = |t: f64, _z: f64, _fwd: f64| -> Result<f64, FxTriangleError> {
        Ok(if t == 0.0 { sig_z_neg } else { 0.10 })
    };
    let cal_b = try_calibrate_fx_triangle_local_corr(
        &market,
        1.0,
        &ConstantFxLocalVol::try_new(0.10).unwrap(),
        &ConstantFxLocalVol::try_new(0.10).unwrap(),
        &lv_z_t0_soft,
        &cfg,
    )
    .unwrap();
    let db = cal_b.arbitrage_diagnostic;
    let (expected_clamped_b, _) = smooth_clamp_correlation(-0.98, cfg.rho_max);
    assert!(!db.triangle_inequality_violated);
    assert!(db.clamp_activated);
    assert!(db.clamped_node_count >= 1);
    assert!(db.clamped_mass_fraction > 0.0);
    assert!((db.min_raw_corr - (-0.98)).abs() < 1e-12);
    assert!(db.min_clamped_corr <= expected_clamped_b + 1e-12);

    // Case C: rho_loc_slices[0] wing extremum folded into min_clamped_corr while ATM at t = 0 and t > 0 stay at +0.5.
    let lv_z_t0_wing = |t: f64, z: f64, _fwd: f64| -> Result<f64, FxTriangleError> {
        Ok(if t == 0.0 && z.abs() > 0.10 {
            0.195 // raw rho = (0.01 + 0.01 - 0.038025)/0.02 = -0.90125
        } else {
            0.10 // raw rho = +0.5
        })
    };
    let cal_c = try_calibrate_fx_triangle_local_corr(
        &market,
        1.0,
        &ConstantFxLocalVol::try_new(0.10).unwrap(),
        &ConstantFxLocalVol::try_new(0.10).unwrap(),
        &lv_z_t0_wing,
        &cfg,
    )
    .unwrap();
    let dc = cal_c.arbitrage_diagnostic;
    assert!(!dc.triangle_inequality_violated);
    assert!(!dc.clamp_activated);
    assert!(
        dc.min_clamped_corr < -0.90,
        "Expected rho_loc_slices[0] wing extremum in min_clamped_corr, got {}",
        dc.min_clamped_corr
    );
}

#[test]
fn test_regression_sabr_dupire_surface_calendar_arbitrage_rejection() {
    let conv = SabrFxDeltaConvention::SpotUnadjusted;

    // 1. Direct ATM calendar arbitrage: 6M ATM vol 0.25 (w0 = 0.03125) > 1Y ATM vol 0.10 (w1 = 0.010).
    let s6m_high = SabrFxDeltaSmileSection::try_calibrate(
        150.0,
        0.005,
        0.048,
        0.5,
        1.0,
        conv,
        &FxMarketSmileQuotes::three_point(0.25, -0.01, 0.004),
    )
    .unwrap()
    .smile;
    let s1y_low = SabrFxDeltaSmileSection::try_calibrate(
        150.0,
        0.005,
        0.048,
        1.0,
        1.0,
        conv,
        &FxMarketSmileQuotes::three_point(0.10, -0.005, 0.002),
    )
    .unwrap()
    .smile;
    assert!(matches!(
        SabrFxDupireSurface::try_from_sections(vec![s6m_high, s1y_low]),
        Err(FxTriangleError::InvalidInput(_))
    ));

    // 2. Wing-only calendar arbitrage: ATM total variance increases (0.5*0.15^2 = 0.01125 < 1.0*0.115^2 = 0.013225),
    //    but steep 6M wings (large vol-of-vol) exceed flat 1Y wings in total variance.
    let s6m_steep = SabrFxDeltaSmileSection::try_new(
        150.0,
        0.005,
        0.048,
        0.5,
        ql_fx::SabrFxSmileParams::try_new(0.15, 1.0, 0.0, 1.60).unwrap(),
        conv,
    )
    .unwrap();
    let s1y_flat = SabrFxDeltaSmileSection::try_new(
        150.0,
        0.005,
        0.048,
        1.0,
        ql_fx::SabrFxSmileParams::try_new(0.115, 1.0, 0.0, 0.05).unwrap(),
        conv,
    )
    .unwrap();
    assert!(matches!(
        SabrFxDupireSurface::try_from_sections(vec![s6m_steep, s1y_flat]),
        Err(FxTriangleError::InvalidInput(_))
    ));

    // 3. TapeVar calendar-arbitrage rejection rolls back with zero tape leaks, and valid
    //    multi-tenor construction records zero orphan tape nodes.
    let _guard = TapeScope::guard();
    let a6 = TapeScope::with_active(|t| t.input(0.25));
    let a12_bad = TapeScope::with_active(|t| t.input(0.10));
    let a12_ok = TapeScope::with_active(|t| t.input(0.26));
    let before = TapeScope::with_active(|t| t.len());

    let mk_sec = |t_exp: f64, alpha: TapeVar| {
        SabrFxDeltaSmileSection::try_new(
            TapeVar::from_f64(150.0),
            TapeVar::from_f64(0.005),
            TapeVar::from_f64(0.048),
            TapeVar::from_f64(t_exp),
            ql_fx::SabrFxSmileParams::try_new(
                alpha,
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(-0.15),
                TapeVar::from_f64(0.35),
            )
            .unwrap(),
            conv,
        )
        .unwrap()
    };
    let s6_tv = mk_sec(0.5, a6);
    let s12_bad_tv = mk_sec(1.0, a12_bad);
    let s12_ok_tv = mk_sec(1.0, a12_ok);
    let len_after_build = TapeScope::with_active(|t| t.len());
    assert_eq!(len_after_build, before);

    assert!(matches!(
        SabrFxDupireSurface::try_from_sections(vec![s6_tv, s12_bad_tv]),
        Err(FxTriangleError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert!(SabrFxDupireSurface::try_from_sections(vec![s6_tv, s12_ok_tv]).is_ok());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn test_regression_mc_extreme_vol_non_finite_output_and_quanto_log_diff() {
    let market = realistic_eur_usd_jpy_market();
    let expiry = 1.0;

    // Build a small valid base surface and construct custom extreme-vol local-vol surfaces
    // that pass validate_calibrated_surface (strictly positive finite local vols).
    let base_cal = try_calibrate_fx_triangle_local_corr(
        &market,
        expiry,
        &ConstantFxLocalVol::try_new(0.12).unwrap(),
        &ConstantFxLocalVol::try_new(0.10).unwrap(),
        &ConstantFxLocalVol::try_new(0.08).unwrap(),
        &FxTriangleCalibrationConfig {
            nx: 15,
            ny: 15,
            nz: 15,
            nt: 4,
            ..Default::default()
        },
    )
    .unwrap();

    // 1. Extreme local volatility (sig = 1e308 -> Inf/NaN log-state) and extreme spots
    //    (spot = 1e300 -> x_spot = y_spot = +Inf -> Inf - K*Inf = NaN and Inf/Inf = NaN):
    //    must return Err(FxTriangleError::NonFiniteOutput) across calls, puts, cross, quanto,
    //    and digitals (never silently masked to 0.0 by `.simd_max(zero)`).
    let mut extreme_vol_cal = base_cal.clone();
    for row in &mut extreme_vol_cal.sig_x_slices {
        row.fill(1e308);
    }
    for row in &mut extreme_vol_cal.sig_y_slices {
        row.fill(1e308);
    }
    for row in &mut extreme_vol_cal.rho_loc_slices {
        row.fill(0.5);
    }

    let mut overflow_spot_cal = base_cal.clone();
    overflow_spot_cal.market.spot_x = 1e308;
    overflow_spot_cal.market.spot_y = 1e308;
    for row in &mut overflow_spot_cal.sig_x_slices {
        row.fill(2.0);
    }
    for row in &mut overflow_spot_cal.sig_y_slices {
        row.fill(2.0);
    }

    let payoffs = [
        FxTrianglePayoff::CrossPairVanilla {
            strike_z: 1.08,
            is_call: true,
            settle_in_pivot_c2: true,
        },
        FxTrianglePayoff::LegXVanilla {
            strike: 162.0,
            is_call: false,
        },
        FxTrianglePayoff::QuantoCrossBasket {
            weight_z: 1.0,
            weight_y: 0.0,
            strike: 1.08,
            is_call: true,
            quanto_fx_rate: 150.0,
            notional: 1.0,
        },
        FxTrianglePayoff::QuantoCrossBasket {
            weight_z: 1.0,
            weight_y: 0.0,
            strike: 1.08,
            is_call: false,
            quanto_fx_rate: 150.0,
            notional: 1.0,
        },
        FxTrianglePayoff::DualCurrencyCorridorDigital {
            lower_x: 100.0,
            upper_x: 200.0,
            lower_y: 100.0,
            upper_y: 200.0,
            notional: 100.0,
        },
    ];
    for (label, bad_cal) in [
        ("extreme_vol", &extreme_vol_cal),
        ("overflow_spot", &overflow_spot_cal),
    ] {
        for n_paths in [16usize, 19usize] {
            let mc_cfg = FxTriangleMcConfig {
                n_paths,
                steps_per_year: 8,
                seed: 4242,
            };
            for pay in &payoffs {
                let res = try_price_fx_triangle_exotic_mc(bad_cal, pay, &mc_cfg);
                assert!(
                    matches!(res, Err(FxTriangleError::NonFiniteOutput)),
                    "expected NonFiniteOutput on {label} (n_paths={n_paths}, payoff={pay:?}), got {res:?}"
                );
            }
        }
    }
    // ADI terminal grid overflow check also returns NonFiniteOutput cleanly.
    let adi_overflow = try_price_fx_triangle_exotic_adi(
        &overflow_spot_cal,
        &payoffs[2],
        &FxTriangleAdiConfig {
            nx: 15,
            ny: 15,
            nt: 4,
            ..Default::default()
        },
    );
    assert!(matches!(
        adi_overflow,
        Err(FxTriangleError::NonFiniteOutput)
    ));

    // 2. High-vol co-moving regime (sig_x = sig_y = 40, rho = 0.9999) where exp(xp) and exp(yp)
    //    both underflow to 0.0 (so x_spot / y_spot would produce 0.0 / 0.0 = NaN), while
    //    direct z_spot = fwd_z_t * exp(xp - yp) stays finite and matches closed-form quanto pricing.
    let mut comoving_cal = base_cal;
    let sig_leg = 40.0;
    let rho_hi = 0.9999;
    for row in &mut comoving_cal.sig_x_slices {
        row.fill(sig_leg);
    }
    for row in &mut comoving_cal.sig_y_slices {
        row.fill(sig_leg);
    }
    for row in &mut comoving_cal.rho_loc_slices {
        row.fill(rho_hi);
    }
    let quanto_call = FxTrianglePayoff::QuantoCrossBasket {
        weight_z: 1.0,
        weight_y: 0.0,
        strike: 0.95,
        is_call: true,
        quanto_fx_rate: 150.0,
        notional: 1.0,
    };
    let mc_quanto = try_price_fx_triangle_exotic_mc(
        &comoving_cal,
        &quanto_call,
        &FxTriangleMcConfig {
            n_paths: 8_192,
            steps_per_year: 24,
            seed: 909,
        },
    )
    .expect("direct exp(xp - yp) avoids 0/0 underflow NaN");
    let exact_quanto = try_price_quanto_cross_vanilla_closed_form(
        &market, expiry, sig_leg, sig_leg, rho_hi, 0.95, true, 150.0, 1.0,
    )
    .unwrap();
    assert!(
        mc_quanto.price > 10.0
            && (mc_quanto.price - exact_quanto).abs() < 4.0 * mc_quanto.std_error + 2.0,
        "Quanto direct exp(xp - yp) MC={} (se={}) vs exact={exact_quanto}",
        mc_quanto.price,
        mc_quanto.std_error
    );
}

fn flat_triangle() -> CalibratedFxTriangleLocalCorr<f64> {
    flat_vol_triangle(1., [0.1; 3], 4)
}

fn flat_vol_triangle<T: Real>(
    expiry: f64,
    vols: [T; 3],
    nt: usize,
) -> CalibratedFxTriangleLocalCorr<T> {
    let market = FxTriangleMarket::try_from_flat_rates(
        T::from_f64(2.),
        T::one(),
        T::zero(),
        T::zero(),
        T::zero(),
    )
    .unwrap();
    let [x, y, z] = vols.map(|v| ConstantFxLocalVol::try_new(v).unwrap());
    try_calibrate_fx_triangle_local_corr(
        &market,
        expiry,
        &x,
        &y,
        &z,
        &FxTriangleCalibrationConfig {
            nx: 15,
            ny: 15,
            nz: 15,
            nt,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn triangle_flat_corr_preserves_the_small_leg_and_its_slope() {
    type D = Dual<1>;
    let big = D::from_f64(0.1);
    let tiny = D::variable(1e-19, 0);
    for vols in [[tiny, big, big], [big, tiny, big]] {
        let cal = flat_vol_triangle(1., vols, 4);
        // When the two large legs match, rho = tiny / (2 * big) exactly.
        for r in cal.rho_raw_slices.iter().flatten() {
            assert!(
                (r.val / 5e-19 - 1.).abs() < 1e-12 && (r.d[0] - 5.).abs() < 1e-11,
                "{r:?}"
            );
        }
        assert!((cal.arbitrage_diagnostic.atm_implied_corr / 5e-19 - 1.).abs() < 1e-12);
    }
    for (vols, expected) in [([1e-210; 3], 0.5), ([0.1, 1e-210, 0.1], 5e-210)] {
        let cal = flat_vol_triangle(1., vols, 4);
        assert!((cal.local_corr(0.5, 0.) / expected - 1.).abs() < 1e-12);
    }
}

#[test]
fn triangle_same_total_width_on_extreme_clocks() {
    let price = |cal: &CalibratedFxTriangleLocalCorr<f64>| {
        try_price_fx_triangle_exotic_adi(
            cal,
            &FxTrianglePayoff::LegXVanilla {
                strike: 2.,
                is_call: true,
            },
            &FxTriangleAdiConfig {
                nx: 15,
                ny: 15,
                nt: 8,
                ..Default::default()
            },
        )
        .unwrap()
        .price
    };
    let reference = flat_triangle();
    for expiry in [1e-312_f64, 1e308] {
        let cal = flat_vol_triangle(expiry, [0.1 / expiry.sqrt(); 3], 4);
        assert_eq!(cal.times[4], expiry);
        assert!(cal.max_slice_conservation_error < 1e-12);
        for (&q, &q0) in cal
            .terminal_masses_xy
            .iter()
            .zip(&reference.terminal_masses_xy)
        {
            assert!((q - q0).abs() < 2e-12, "{expiry:e} {q} {q0}");
        }
        assert!((price(&cal) - price(&reference)).abs() < 1e-12);
    }
}

#[test]
fn triangle_adi_single_leg_has_no_pivot_exposure_and_respects_units() {
    let price = |scale: f64| {
        let mut cal = flat_triangle();
        cal.market.spot_x *= scale;
        cal.market.spot_y *= scale;
        try_price_fx_triangle_exotic_adi(
            &cal,
            &FxTrianglePayoff::LegXVanilla {
                strike: 2. * scale,
                is_call: true,
            },
            &FxTriangleAdiConfig {
                nx: 31,
                ny: 31,
                nt: 8,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let p = price(1.);
    for s in [1., 1e165, 1e-165] {
        let q = price(s);
        assert!((q.price / s - p.price).abs() < 1e-13);
        assert!((q.delta_x - p.delta_x).abs() < 1e-13);
        assert!((q.gamma_xx * s - p.gamma_xx).abs() < 1e-11);
        assert!(
            q.delta_y.abs() < 1e-13
                && (q.gamma_yy * s).abs() < 1e-11
                && (q.cross_gamma_xy * s).abs() < 1e-11,
            "{q:?}"
        );
    }
}

#[test]
fn triangle_adi_negative_digital_fails_without_recording_the_trial() {
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let cal = flat_vol_triangle(1., [c(0.1); 3], 4);
    let y = cal.y_grid[6].exp();
    let payoff = FxTrianglePayoff::DualCurrencyCorridorDigital {
        lower_x: c(1.98),
        upper_x: c(2.02),
        lower_y: c(0.99 * y),
        upper_y: c(1.01 * y),
        notional: TapeScope::with_active(|t| t.input(1.)),
    };
    let before = TapeScope::with_active(|t| t.len());
    let result = try_price_fx_triangle_exotic_adi(
        &cal,
        &payoff,
        &FxTriangleAdiConfig {
            nx: 15,
            ny: 15,
            nt: 4,
            ..Default::default()
        },
    );
    assert!(
        matches!(result, Err(FxTriangleError::CalibrationFailed(_))),
        "{result:?}"
    );
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
}

#[test]
fn triangle_rejects_malformed_slices_and_unscaled_time_tolerances() {
    let mut cal = flat_triangle();
    let payoff = FxTrianglePayoff::LegXVanilla {
        strike: 2.,
        is_call: true,
    };
    let check = |cal: &CalibratedFxTriangleLocalCorr<f64>| {
        assert!(matches!(
            try_price_fx_triangle_exotic_mc(
                cal,
                &payoff,
                &FxTriangleMcConfig {
                    n_paths: 2,
                    steps_per_year: 8,
                    seed: 1
                }
            ),
            Err(FxTriangleError::InvalidInput(_))
        ));
    };
    cal.sig_z_slices[4].clear();
    check(&cal);
    let mut cal = flat_triangle();
    cal.expiry = 1e-15;
    for t in &mut cal.times {
        *t *= cal.expiry
    }
    cal.times[4] *= 10.;
    check(&cal);
    let after_expiry = FxTrianglePayoff::CrossPairKnockOut {
        strike_z: 1.,
        is_call: true,
        barrier_y: 1.2,
        barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
        monitoring: TriangleBarrierMonitoring::Discrete {
            times: vec![2. * cal.expiry],
        },
        settle_in_pivot_c2: false,
        notional: 1.,
    };
    assert!(after_expiry.validate(cal.expiry).is_err());
}

#[test]
fn triangle_cross_forward_preserves_nested_curvature() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let table = |v| FxTriangleDiscountCurve::try_table(vec![0., 1.], vec![c(1.), c(v)]).unwrap();
    let y = J::variable(Dual2::variable(1., 0));
    for unit in [1., 1e200, 1e-200] {
        let market = FxTriangleMarket::try_from_curves(
            c(unit),
            y / unit,
            table(1.),
            table(1. / unit),
            table(unit),
        )
        .unwrap();
        let f = market.forward_z(1.);
        // All three quote conventions give f(y) = 1/y.
        assert!((f.dv.d2[0][0] + 6.).abs() < 1e-13, "{f:?}");
    }
}

#[test]
fn triangle_exchange_prices_prepaid_legs_and_preserves_a_sub_tick_gap() {
    let market = |r| FxTriangleMarket::try_from_flat_rates(1., 1., r, 0., 0.).unwrap();
    let price = |r| try_price_margrabe_closed_form(&market(r), 1., 0.1, 0.1, 0., 1., 1.).unwrap();
    for r in [-800., 800.] {
        assert_eq!(price(r), price(0.));
    }
    type D = Dual<1>;
    let c = D::from_f64;
    let spot = 1_f64.next_down();
    let weight = 1_f64.next_up();
    assert_eq!(spot * weight, 1.);
    let m = FxTriangleMarket::try_from_flat_rates(c(spot), c(1.), c(0.), c(0.), c(0.)).unwrap();
    let exchange = try_price_margrabe_closed_form(
        &m,
        1.,
        c(1e-22),
        c(1e-22),
        c(0.),
        D::variable(weight, 0),
        c(1.),
    )
    .unwrap();
    let gap = spot.mul_add(weight, -1.);
    assert!(
        (exchange.val / gap - 1.).abs() < 1e-13 && (exchange.d[0] - spot).abs() < 1e-13,
        "{exchange:?}"
    );
    let quanto = try_price_quanto_cross_vanilla_closed_form(
        &market(0.),
        1.,
        1e-22,
        1e-22,
        0.,
        1.,
        true,
        1e160,
        1e160,
    )
    .unwrap();
    assert!((quanto / 1e298 - 1. / std::f64::consts::PI.sqrt()).abs() < 1e-13);
}

fn continuous_ko<T: Real>(
    barrier_y: T,
    barrier_dir: FxTriangleKnockOutDirection,
) -> FxTrianglePayoff<T> {
    FxTrianglePayoff::CrossPairKnockOut {
        strike_z: T::one(),
        is_call: true,
        barrier_y,
        barrier_dir,
        monitoring: TriangleBarrierMonitoring::Continuous,
        settle_in_pivot_c2: false,
        notional: T::one(),
    }
}

fn excursion<T: Real>(peak: T) -> FxTriangleDiscountCurve<T> {
    FxTriangleDiscountCurve::try_table(
        vec![0., 0.0625, 0.125, 1.],
        vec![T::one(), peak, T::one(), T::one()],
    )
    .unwrap()
}

#[test]
fn triangle_adi_barrier_tracks_carry_extrema_in_both_directions() {
    let cfg = FxTriangleAdiConfig {
        nx: 15,
        ny: 31,
        nt: 8,
        ..Default::default()
    };
    let mut cal = flat_vol_triangle(1., [1e-14; 3], 4);
    let up = FxTriangleKnockOutDirection::UpAndOut;
    let down = FxTriangleKnockOutDirection::DownAndOut;
    for (peak, limit) in [(1.19, 1.), (1.2, 0.5), (1.21, 0.)] {
        // At a unique exact touch the centered Brownian shock at the peak
        // selects the surviving half in the positive-volatility limit.
        for (h, dir, pivot, domestic) in [(1.2, up, peak, 1.), (1. / 1.2, down, 1., peak)] {
            cal.market.curve_c2_pivot = excursion(pivot);
            cal.market.curve_c0_dom = excursion(domestic);
            let payoff = continuous_ko(h, dir);
            let report = try_price_fx_triangle_exotic_adi(&cal, &payoff, &cfg).unwrap();
            assert!(
                (report.price - limit).abs() < 1e-10,
                "{peak} {dir:?} {report:?}"
            );
            if peak < 1.2 {
                assert!(
                    (report.delta_x - 1.).abs() < 1e-4
                        && (report.delta_y + 1.).abs() < 1e-4
                        && report.gamma_xx.abs() < 1e-4
                        && report.gamma_yy.abs() < 1e-4
                );
            }
            assert!(report.time_steps_executed > cfg.nt + cfg.rannacher_steps);
            let capped = FxTriangleAdiConfig {
                max_time_steps: report.time_steps_executed - 1,
                ..cfg
            };
            assert!(matches!(
                try_price_fx_triangle_exotic_adi(&cal, &payoff, &capped),
                Err(FxTriangleError::InvalidInput(_))
            ));
        }
    }
}

#[test]
fn triangle_adi_resolves_a_one_sigma_static_barrier_at_small_vol() {
    let sigma = 1e-14_f64;
    let cal = flat_vol_triangle(1., [sigma; 3], 4);
    let h = sigma.exp();
    let payoff = continuous_ko(h, FxTriangleKnockOutDirection::UpAndOut);
    let report = try_price_fx_triangle_exotic_adi(
        &cal,
        &payoff,
        &FxTriangleAdiConfig {
            nx: 15,
            ny: 61,
            nt: 40,
            ..Default::default()
        },
    )
    .unwrap();
    // X - Y tends to one. The reflection principle gives P(max W < log(H)/σ).
    let expected = 2. * ql_math::norm_cdf(h.ln() / sigma) - 1.;
    assert!(
        (report.price - expected).abs() < 0.001,
        "{report:?} {expected}"
    );
}

#[test]
fn triangle_moving_barrier_prices_and_peak_sensitivity_agree_with_bridge_and_bumps() {
    type D = Dual<1>;
    let cfg = FxTriangleAdiConfig {
        nx: 15,
        ny: 61,
        nt: 20,
        ..Default::default()
    };
    let mut cal = flat_vol_triangle(1., [D::from_f64(0.1); 3], 4);
    let payoff = continuous_ko(D::from_f64(1.2), FxTriangleKnockOutDirection::UpAndOut);
    let peak = 1.1871;
    cal.market.curve_c2_pivot = excursion(D::variable(peak, 0));
    let adi = try_price_fx_triangle_exotic_adi(&cal, &payoff, &cfg).unwrap();
    let mut cal = cal.to_primal();
    let payoff = payoff.to_primal();
    let mc = try_price_fx_triangle_exotic_mc(
        &cal,
        &payoff,
        &FxTriangleMcConfig {
            n_paths: 32_768,
            steps_per_year: 8,
            seed: 1234,
        },
    )
    .unwrap();
    assert!(
        (adi.price.val - mc.price).abs() < 4. * mc.std_error,
        "{:?} {mc:?}",
        adi.price
    );
    let mut bump = |x| {
        cal.market.curve_c2_pivot = excursion(x);
        try_price_fx_triangle_exotic_adi(&cal, &payoff, &cfg)
            .unwrap()
            .price
    };
    let eps = 1e-7;
    let fd = (bump(peak + eps) - bump(peak - eps)) / (2. * eps);
    assert!(
        (adi.price.d[0] / fd - 1.).abs() < 1e-6 && fd < 0.,
        "{:?} FD {fd}",
        adi.price
    );
}

#[test]
fn triangle_mc_quanto_uses_the_y_ratio_even_for_subnormal_units() {
    let mut cal = flat_triangle();
    let payoff = FxTrianglePayoff::QuantoCrossBasket {
        weight_y: 1.,
        weight_z: 0.,
        strike: 1.,
        is_call: true,
        quanto_fx_rate: 1.,
        notional: 1.,
    };
    let price = |cal: &CalibratedFxTriangleLocalCorr<f64>| {
        try_price_fx_triangle_exotic_mc(
            cal,
            &payoff,
            &FxTriangleMcConfig {
                n_paths: 32,
                steps_per_year: 8,
                seed: 1234,
            },
        )
        .unwrap()
    };
    let regular = price(&cal);
    cal.market.spot_x *= 1e-310;
    cal.market.spot_y *= 1e-310;
    let scaled = price(&cal);
    assert!((regular.price - scaled.price).abs() < 1e-13);
    assert!((regular.std_error - scaled.std_error).abs() < 1e-13);
}

#[test]
fn triangle_small_return_limit_preserves_variance_price_and_risk() {
    type D = Dual<1>;
    // With equal volatilities and rho=1/2, both quoted calls have the
    // same positive normal-shock limit, 2 φ(0) per unit of width.
    let phi = ql_math::norm_pdf(0.);
    for s in [1e-19, 1e-210] {
        let v = D::variable(1., 0) * s;
        let cal = flat_vol_triangle(1., [v; 3], 4);
        let strike = D::from_f64(2.);
        let fp = try_reprice_triangle_smiles_from_fp(&cal, &[strike], &[], &[strike]).unwrap();
        for iv in [fp.leg_x_implied_vols[0], fp.cross_z_implied_vols[0]] {
            assert!(
                (iv.val / s - 1.).abs() < 0.05 && (iv.d[0] / s - 1.).abs() < 0.05,
                "{iv:?}"
            );
        }
        let atm = try_implied_black_vol_ift(strike, strike, 1., v * (2. * phi), true).unwrap();
        assert!((atm.val / s - 1.).abs() < 1e-12 && (atm.d[0] / s - 1.).abs() < 1e-12);
        for payoff in [
            FxTrianglePayoff::LegXVanilla {
                strike,
                is_call: true,
            },
            FxTrianglePayoff::CrossPairVanilla {
                strike_z: strike,
                is_call: true,
                settle_in_pivot_c2: false,
            },
        ] {
            let report = try_price_fx_triangle_exotic_adi(
                &cal,
                &payoff,
                &FxTriangleAdiConfig {
                    nx: 31,
                    ny: 31,
                    nt: 20,
                    ..Default::default()
                },
            )
            .unwrap();
            assert!(
                (report.price.val / s - 2. * phi).abs() < 0.008,
                "{report:?}"
            );
            assert!(
                (report.price.d[0] / s - 2. * phi).abs() < 0.008,
                "{report:?}"
            );
            assert!(
                (report.gamma_xx.val * s - 0.5 * phi).abs() < 0.003,
                "{report:?}"
            );
            let mc = try_price_fx_triangle_exotic_mc(
                &cal.to_primal(),
                &payoff.to_primal(),
                &FxTriangleMcConfig {
                    n_paths: 4096,
                    steps_per_year: 8,
                    seed: 1234,
                },
            )
            .unwrap();
            assert!(
                mc.std_error > 0. && (mc.price - 2. * s * phi).abs() < 4. * mc.std_error,
                "{mc:?}"
            );
        }
    }
}

#[test]
fn triangle_prepaid_weights_balance_extreme_quote_and_carry_factors() {
    let price = |market: &FxTriangleMarket<f64>, wx, wy| {
        try_price_margrabe_closed_form(market, 1., 0.1, 0.1, 0.5, wx, wy).unwrap()
    };
    let unit = FxTriangleMarket::try_from_flat_rates(1., 1., 0., 0., 0.).unwrap();
    let base = price(&unit, 1., 1.);
    let table = |d| FxTriangleDiscountCurve::try_table(vec![0., 1.], vec![1., d]).unwrap();
    for (x, w, d) in [(1e220, 1e-220, 1e-150), (1e-220, 1e220, 1e150)] {
        let market =
            FxTriangleMarket::try_from_curves(x, 1., table(1.), table(d), table(1.)).unwrap();
        assert!((price(&market, w, d) / d - base).abs() < 1e-13);
    }
    let carry = 2. * (1e220_f64).ln();
    let market = FxTriangleMarket::try_from_flat_rates(1e-220, 1e220, 0., 0., carry).unwrap();
    assert!((market.forward_z(1.) - 1.).abs() < 1e-12);
    assert!((price(&market, 1., 1.) / 1e-220 - base).abs() < 1e-12);
}

#[test]
fn triangle_adi_enforces_both_time_value_bounds_for_calls_and_puts() {
    // The short grid gives a negative call. The longer grid gives a
    // positive premium larger than allowed by the ratio's variance.
    for (expiry, n, nt) in [(0.25, 35, 20), (1., 61, 50)] {
        let cal = flat_vol_triangle(expiry, [0.1, 0.1, 0.01], 4);
        let cfg = FxTriangleAdiConfig {
            nx: n,
            ny: n,
            nt,
            ..Default::default()
        };
        let exact = try_price_margrabe_closed_form(
            &cal.market,
            expiry,
            0.1,
            0.1,
            cal.local_corr(0., 0.),
            1.,
            2.05,
        )
        .unwrap();
        assert!(exact > 0.);
        for is_call in [true, false] {
            let payoff = FxTrianglePayoff::CrossPairVanilla {
                strike_z: 2.05,
                is_call,
                settle_in_pivot_c2: false,
            };
            let result = try_price_fx_triangle_exotic_adi(&cal, &payoff, &cfg);
            assert!(
                matches!(result, Err(FxTriangleError::CalibrationFailed(_))),
                "{expiry} {is_call} {result:?}"
            );
        }
    }
}

#[test]
fn triangle_probability_access_checks_cells_and_recomputes_moments() {
    let signed = flat_triangle();
    assert!(signed.max_slice_conservation_error < 1e-12);
    assert!(signed.terminal_masses_xy.iter().any(|&q| q < -0.001));
    assert!(matches!(
        signed.try_terminal_probabilities(),
        Err(FxTriangleError::CalibrationFailed(_))
    ));
    let mut positive = flat_vol_triangle(1., [0.1, 0.1, 0.1 * 2_f64.sqrt()], 10);
    assert_eq!(
        positive.try_terminal_probabilities().unwrap(),
        positive.terminal_masses_xy
    );
    positive.terminal_masses_xy[0] += 0.01;
    assert!(positive.try_terminal_probabilities().is_err());
}

#[test]
fn triangle_mc_checks_step_count_before_building_the_grid() {
    let mut cal = flat_triangle();
    let cfg = FxTriangleMcConfig {
        n_paths: 1,
        steps_per_year: 8,
        seed: 3,
    };
    let payoff = FxTrianglePayoff::LegXVanilla {
        strike: 1.,
        is_call: true,
    };
    for expiry in [1250.1, 1e300, f64::MAX] {
        cal.expiry = expiry;
        *cal.times.last_mut().unwrap() = expiry;
        assert!(matches!(
            try_price_fx_triangle_exotic_mc(&cal, &payoff, &cfg),
            Err(FxTriangleError::InvalidInput(_))
        ));
    }
}

#[test]
fn triangle_mc_prices_singletons_and_large_constant_cash() {
    let cal = flat_triangle();
    let cfg = FxTriangleMcConfig {
        n_paths: 5,
        steps_per_year: 8,
        seed: 1234,
    };
    let payoff = FxTrianglePayoff::LegXVanilla {
        strike: 1.,
        is_call: true,
    };
    let mc = try_price_fx_triangle_exotic_mc(&cal, &payoff, &cfg).unwrap();
    // Independent scalar Box-Muller reconstruction of the first three lanes.
    let rng = ql_mc::PhiloxRng::new(cfg.seed);
    let paths: [f64; 5] = std::array::from_fn(|i| {
        let w = (0..8).map(|m| rng.normal4(0, m)[i / 2]).sum::<f64>() / 8_f64.sqrt();
        let shock = if i % 2 == 0 { w } else { -w };
        2. * (0.1 * shock - 0.005).exp() - 1.
    });
    let [a, b, c, d, _] = paths;
    let pair_var = ((a + b) - (c + d)).powi(2) / 8.;
    let diff_sq = ((a - b).powi(2) + (c - d).powi(2)) / 8.;
    assert!((mc.price - paths.iter().sum::<f64>() / 5.).abs() < 1e-9);
    assert!((mc.std_error - (9. * pair_var + diff_sq).sqrt() / 5.).abs() < 1e-9);
    let digital = FxTrianglePayoff::DualCurrencyCorridorDigital {
        lower_x: 0.1,
        upper_x: 10.,
        lower_y: 0.1,
        upper_y: 10.,
        notional: 1e308,
    };
    let mc = try_price_fx_triangle_exotic_mc(&cal, &digital, &cfg).unwrap();
    assert_eq!((mc.price, mc.std_error), (1e308, 0.));
}

#[test]
fn triangle_mc_continuous_barrier_follows_discount_knots_and_tiny_variance() {
    let mut cal = flat_triangle();
    for row in cal.sig_x_slices.iter_mut().chain(&mut cal.sig_y_slices) {
        row.fill(1e-14);
    }
    let cfg = FxTriangleMcConfig {
        n_paths: 32,
        steps_per_year: 8,
        seed: 1234,
    };
    let ko = |barrier_y, monitoring| FxTrianglePayoff::CrossPairKnockOut {
        strike_z: 1.,
        is_call: true,
        barrier_y,
        barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
        monitoring,
        settle_in_pivot_c2: false,
        notional: 1.,
    };
    let continuous = TriangleBarrierMonitoring::Continuous;
    let mc =
        try_price_fx_triangle_exotic_mc(&cal, &ko(1. + 1e-13, continuous.clone()), &cfg).unwrap();
    assert!((mc.price - 1.).abs() < 1e-12);
    cal.market.curve_c2_pivot =
        FxTriangleDiscountCurve::try_table(vec![0., 0.0625, 0.125, 1.], vec![1., 1.4, 1., 1.])
            .unwrap();
    let mc = try_price_fx_triangle_exotic_mc(&cal, &ko(1.2, continuous), &cfg).unwrap();
    assert_eq!((mc.price, mc.time_steps), (0., 9));
    let discrete = TriangleBarrierMonitoring::Discrete { times: vec![0.125] };
    let mc = try_price_fx_triangle_exotic_mc(&cal, &ko(1.2, discrete), &cfg).unwrap();
    assert!((mc.price - 1.).abs() < 1e-12);
    assert_eq!(mc.time_steps, 8);
}

#[test]
fn triangle_curve_preserves_discount_nodes_origin_and_cross_forward_scale() {
    let flat = FxTriangleDiscountCurve::try_table(vec![0., 1e-320], vec![1., 1.]).unwrap();
    assert_eq!(flat.discount_factor(1.), 1.);
    for rate in [-800., 800.] {
        let m = FxTriangleMarket::try_from_flat_rates(2., 1., rate, rate, rate).unwrap();
        assert_eq!(
            [m.forward_x(1.), m.forward_y(1.), m.forward_z(1.)],
            [2., 1., 2.]
        );
    }
    assert!(FxTriangleDiscountCurve::try_table(vec![0., 1.], vec![1_f64.next_down(), 1.]).is_err());
    for first in [-1e-16, 1e-16] {
        assert!(FxTriangleDiscountCurve::try_table(vec![first, 1.], vec![1., 0.95]).is_err());
    }
    let curve =
        FxTriangleDiscountCurve::try_table(vec![0., 1., 2.], vec![1., 1e200, 1e-180]).unwrap();
    assert_eq!(curve.discount_factor(1.), 1e200);
    assert_eq!(curve.discount_factor(2.), 1e-180);
    assert!((curve.discount_factor(2.25) / 1e-275 - 1.).abs() < 3e-13);
    let curve = |df| FxTriangleDiscountCurve::try_table(vec![0., 1.], vec![1., df]).unwrap();
    let m = FxTriangleMarket::try_from_curves(1e-200, 1., curve(1e-200), curve(1e200), curve(1.))
        .unwrap();
    assert!((m.forward_x(1.) / 1e200 - 1.).abs() < 1e-14);
    assert_eq!(m.forward_y(1.), 1e200);
    assert_eq!(m.forward_z(1.), 1.);
    let m =
        FxTriangleMarket::try_from_curves(1e200, 1e-200, curve(1.), curve(1e-200), curve(1e200))
            .unwrap();
    assert_eq!(m.forward_z(1.), 1.);
    type J = Dual2<1>;
    let d = J::from_f64;
    let c = |v| FxTriangleDiscountCurve::try_table(vec![0., 1.], vec![d(1.), d(v)]).unwrap();
    let m = FxTriangleMarket::try_from_curves(
        d(1e200),
        J::variable(1., 0) * 1e-200,
        c(1.),
        c(1e-200),
        c(1e200),
    )
    .unwrap();
    let f = m.forward_z(1.);
    assert_eq!((f.val(), f.d1[0], f.d2[0][0]), (1., -1., 2.));
}

#[test]
fn triangle_sabr_preserves_short_tenors_and_live_expiry_risk() {
    type D = Dual2<1>;
    let section = |t, alpha| {
        SabrFxDeltaSmileSection::try_new(
            D::one(),
            D::zero(),
            D::zero(),
            t,
            ql_fx::SabrFxSmileParams::try_new(D::from_f64(alpha), D::one(), D::zero(), D::zero())
                .unwrap(),
            SabrFxDeltaConvention::SpotUnadjusted,
        )
        .unwrap()
    };
    let surface = |t0, t1| {
        SabrFxDupireSurface::try_from_sections(vec![section(t0, 0.1), section(t1, 0.2)]).unwrap()
    };
    let short = surface(D::from_f64(1e-4), D::from_f64(0.002));
    assert_eq!(
        short
            .implied_vol_at_log_forward(1e-4, D::zero())
            .unwrap()
            .val(),
        0.1
    );
    let tiny = SabrFxDupireSurface::try_from_section(section(D::one(), 1e-5)).unwrap();
    assert_eq!(
        tiny.implied_vol_at_log_forward(1., D::zero())
            .unwrap()
            .val(),
        1e-5
    );
    for t in [0., 5e-5] {
        let local =
            ql_fx::FxTriangleLocalVol::local_vol_at_log_forward(&short, t, D::zero(), D::one())
                .unwrap();
        assert!((local.val() - 0.1).abs() < 1e-12);
    }
    let t0 = D::variable(0.5, 0);
    let iv = surface(t0, D::one())
        .implied_vol_at_log_forward(0.75, D::zero())
        .unwrap();
    // With beta = 1 and nu = 0, each section is exactly Black.
    let expected =
        ((t0 * 0.01 * 0.25 + (D::from_f64(0.75) - t0) * 0.04) / ((D::one() - t0) * 0.75)).sqrt();
    assert!((iv.val() - expected.val()).abs() < 1e-14);
    assert!((iv.d1[0] - expected.d1[0]).abs() < 1e-14);
    assert!((iv.d2[0][0] - expected.d2[0][0]).abs() < 1e-14);
}

#[test]
fn triangle_steps_are_capped_after_merging_discrete_observations() {
    let cal = flat_triangle();
    let config = FxTriangleMcConfig {
        n_paths: 2,
        steps_per_year: 8,
        seed: 129,
    };
    let price = |times| {
        try_price_fx_triangle_exotic_mc(
            &cal,
            &FxTrianglePayoff::CrossPairKnockOut {
                strike_z: 1.,
                is_call: true,
                barrier_y: 1.2,
                barrier_dir: FxTriangleKnockOutDirection::UpAndOut,
                monitoring: TriangleBarrierMonitoring::Discrete { times },
                settle_in_pivot_c2: false,
                notional: 1.,
            },
            &config,
        )
    };
    let count = ql_fx::MAX_TRIANGLE_MC_STEPS + 1;
    let dense = (1..=count).map(|i| i as f64 / count as f64).collect();
    assert!(matches!(
        price(dense),
        Err(FxTriangleError::InvalidInput(_))
    ));
    let near_origin = (1..=count).map(|i| i as f64 * 1e-17).collect();
    assert_eq!(price(near_origin).unwrap().time_steps, 8);
}

#[test]
fn triangle_black_inverse_preserves_total_width_when_annual_vega_overflows_or_underflows() {
    // At the money, the premium in units of forward is 2 Phi(w/2) - 1.
    type D = Dual2<1>;
    let w = D::variable(0.1, 0);
    let price = (w * 0.5).norm_cdf() * 2.0 - 1.0;
    for (forward, t) in [(1e200, 1e300_f64), (1e-200, 1e-300), (1.0, 1e-320)] {
        for call in [true, false] {
            let f = D::from_f64(forward);
            let sigma = try_implied_black_vol_ift(f, f, t, price * forward, call).unwrap();
            let recovered = sigma * t.sqrt();
            assert!((recovered.val - 0.1).abs() < 5e-15);
            assert!((recovered.d1[0] - 1.0).abs() < 5e-15);
            assert!(recovered.d2[0][0].abs() < 5e-15);
        }
    }
}

#[test]
fn flat_triangle_low_volatility_has_no_cross_variance_floor() {
    type D = Dual<1>;
    let c = D::from_value;
    let market = FxTriangleMarket::try_from_flat_rates(c(1.), c(1.), c(0.), c(0.), c(0.)).unwrap();
    let v = D::variable(1e-12, 0);
    let exchange = try_price_margrabe_closed_form(&market, 1., v, v, c(0.), c(1.), c(1.)).unwrap();
    let quanto = try_price_quanto_cross_vanilla_closed_form(
        &market,
        1.,
        v,
        v,
        c(0.),
        c(1.),
        true,
        c(1.),
        c(1.),
    )
    .unwrap();
    // At the money the lognormal premiums approach the positive parts
    // of two independent normal shocks. The quanto drift is O(v²).
    let phi = ql_math::norm_pdf(0.);
    let check = |price: D, slope: f64| {
        assert!(
            (price.val / v.val - slope).abs() < 3e-12,
            "{price:?} expected slope {slope}"
        );
        assert!(
            (price.d[0] - slope).abs() < 3e-12,
            "{price:?} expected slope {slope}"
        );
    };
    check(exchange, phi * 2_f64.sqrt());
    check(quanto, phi * 2_f64.sqrt());
    for (kind, sign) in [(RainbowKind::WorstOf, -1.), (RainbowKind::BestOf, 1.)] {
        for call in [true, false] {
            let price = try_price_stulz_rainbow_closed_form(
                &market,
                1.,
                v,
                v,
                c(0.),
                kind,
                call,
                c(1.),
                c(1.),
                c(1.),
                c(1.),
            )
            .unwrap();
            let tilt = if call { sign } else { -sign };
            check(price, phi * (1. + tilt / 2_f64.sqrt()));
        }
    }
}

#[test]
fn flat_triangle_out_of_the_money_put_retains_the_joint_tail() {
    let market = FxTriangleMarket::try_from_flat_rates(100., 100., 0., 0., 0.).unwrap();
    // At independence the put on the maximum is the integral from
    // zero to K of P(X < x)². Evaluate that integral directly.
    let rule = ql_math::quadrature::gauss_legendre(64);
    let mut expected = 0.;
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
        let x = 15. * (node + 1.);
        let prob = ql_math::norm_cdf(((x / 100.).ln() + 0.02) / 0.2);
        expected += 15. * weight * prob * prob;
    }
    let put = try_price_stulz_rainbow_closed_form(
        &market,
        1.,
        0.2,
        0.2,
        0.,
        RainbowKind::BestOf,
        false,
        1.,
        1.,
        30.,
        1.,
    )
    .unwrap();
    assert!(
        (put / expected - 1.).abs() < 1e-10,
        "{put:e} expected {expected:e}"
    );
}

#[test]
fn flat_triangle_corridor_keeps_remote_and_narrow_joint_probabilities() {
    type D = Dual<1>;
    let c = D::from_value;
    let market = FxTriangleMarket::try_from_flat_rates(c(1.), c(1.), c(0.), c(0.), c(0.)).unwrap();
    let price = |low, high| {
        try_price_corridor_digital_closed_form(
            &market,
            1.,
            c(0.2),
            c(0.2),
            D::variable(0., 0),
            c(low),
            c(high),
            c(low),
            c(high),
            c(1.),
        )
        .unwrap()
    };
    for (lo, hi) in [(8., 9.), (0., 1e-8)] {
        let bound = |z: f64| (0.2 * z - 0.02).exp();
        let price = price(bound(lo), bound(hi));
        let p = ql_math::normal_cdf_increment(lo, hi - lo);
        assert!(
            (price.val / (p * p) - 1.).abs() < 2e-7,
            "{price:?} expected {}",
            p * p
        );
        if lo > 0. {
            let slope = (ql_math::norm_pdf(lo) - ql_math::norm_pdf(hi)).powi(2);
            assert!((price.d[0] / slope - 1.).abs() < 2e-12);
        }
    }
    // Adjacent strikes can map to the same standardized threshold.
    // The local joint density gives the probability and its rho slope.
    for low in [1.5_f64, 3.] {
        let high = low.next_up();
        let z = low.ln() / 0.2 + 0.1;
        let width = ((high - low) / low).ln_1p() / 0.2;
        let p = (ql_math::norm_pdf(z) * width).powi(2);
        let price = price(low, high);
        assert!(
            (price.val / p - 1.).abs() < 5e-14,
            "{price:?} expected {p:e}"
        );
        assert!((price.d[0] / (z * z * p) - 1.).abs() < 5e-14);
    }
}
