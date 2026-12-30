#![feature(portable_simd)]

use ql_ad::{F64x8, Real, SimdTapeScope};
use ql_mc::{
    AutocallPayoffKind, AutocallUnderlyingKind, BridgeOrdering, KnockInPutSpec, LsmcAdMode,
    SimdAadMcError, SimdAutocallableSpec, SimdBasketBermudanSpec, SimdBasketPayoff,
    SimdLsmcBasisKind, SimdLsmcPolicy, SimdMultiAssetGreeks, SimdMultiAssetMarket,
    SimdPathGenerator, SobolFamily, corr_pair_index, try_price_scalar_aad_autocallable,
    try_price_scalar_aad_basket_bermudan, try_price_simd_aad_autocallable,
    try_price_simd_aad_basket_bermudan, try_price_simd_aad_basket_bermudan_with_policy,
};
use ql_vol::black_scholes_price;

/// High-resolution CRR binomial Bermudan reference (`substeps_per_exercise` steps per interval).
#[allow(clippy::too_many_arguments)]
fn crr_bermudan_reference(
    spot: f64,
    strike: f64,
    rate: f64,
    div: f64,
    vol: f64,
    maturity: f64,
    n_exercise: usize,
    substeps_per_exercise: usize,
    is_call: bool,
) -> f64 {
    let total_steps = n_exercise * substeps_per_exercise;
    let dt = maturity / (total_steps as f64);
    let u = (vol * dt.sqrt()).exp();
    let d = 1.0 / u;
    let disc = (-rate * dt).exp();
    let growth = ((rate - div) * dt).exp();
    let p = (growth - d) / (u - d);
    let q = 1.0 - p;

    let intrinsic = |s: f64| {
        if is_call {
            (s - strike).max(0.0)
        } else {
            (strike - s).max(0.0)
        }
    };

    let mut values: Vec<f64> = (0..=total_steps)
        .map(|j| {
            let s = spot * u.powi(j as i32) * d.powi((total_steps - j) as i32);
            intrinsic(s)
        })
        .collect();

    for step in (0..total_steps).rev() {
        let can_exercise = step > 0 && step % substeps_per_exercise == 0;
        for j in 0..=step {
            let cont = disc * (p * values[j + 1] + q * values[j]);
            if can_exercise {
                let s = spot * u.powi(j as i32) * d.powi((step - j) as i32);
                values[j] = cont.max(intrinsic(s));
            } else {
                values[j] = cont;
            }
        }
    }
    values[0]
}

fn assert_greek_close(label: &str, aad: f64, fd: f64, rel_tol: f64, abs_tol: f64) {
    let diff = (aad - fd).abs();
    let scale = fd.abs().max(aad.abs()).max(1.0);
    assert!(
        diff <= abs_tol.max(rel_tol * scale),
        "{label}: AAD={aad:.10} vs FD={fd:.10} (abs_diff={diff:.3e}, rel={:.3e})",
        diff / scale
    );
}

fn assert_greeks_match_fd(
    context: &str,
    market: &SimdMultiAssetMarket,
    aad: &SimdMultiAssetGreeks,
    mut eval_price: impl FnMut(&SimdMultiAssetMarket) -> f64,
    rel_tol: f64,
) {
    let d = market.num_assets();
    let m = market.num_steps();

    // Spot Deltas
    for i in 0..d {
        let h = 1e-6 * market.spots[i].max(1.0);
        let mut up = market.clone();
        let mut dn = market.clone();
        up.spots[i] += h;
        dn.spots[i] -= h;
        let fd = (eval_price(&up) - eval_price(&dn)) / (2.0 * h);
        assert_greek_close(
            &format!("{context} delta[{i}]"),
            aad.deltas[i],
            fd,
            rel_tol,
            1e-5,
        );
    }

    // Bucketed term Vegas
    for k in 0..m {
        for i in 0..d {
            let h = 1e-6;
            let mut up = market.clone();
            let mut dn = market.clone();
            up.vols[k][i] += h;
            dn.vols[k][i] -= h;
            let fd = (eval_price(&up) - eval_price(&dn)) / (2.0 * h);
            assert_greek_close(
                &format!("{context} vega[{k}][{i}]"),
                aad.bucketed_vegas[k][i],
                fd,
                rel_tol,
                1e-4,
            );
        }
    }

    // Bucketed rate Rhos
    for k in 0..m {
        let h = 1e-6;
        let mut up = market.clone();
        let mut dn = market.clone();
        up.rates[k] += h;
        dn.rates[k] -= h;
        let fd = (eval_price(&up) - eval_price(&dn)) / (2.0 * h);
        assert_greek_close(
            &format!("{context} rho[{k}]"),
            aad.bucketed_rhos[k],
            fd,
            rel_tol,
            1e-4,
        );
    }

    // Dividend sensitivities
    for i in 0..d {
        let h = 1e-6;
        let mut up = market.clone();
        let mut dn = market.clone();
        up.divs[i] += h;
        dn.divs[i] -= h;
        let fd = (eval_price(&up) - eval_price(&dn)) / (2.0 * h);
        assert_greek_close(
            &format!("{context} div[{i}]"),
            aad.dividend_sensitivities[i],
            fd,
            rel_tol,
            1e-4,
        );
    }

    // Symmetric Cholesky correlation Cegas
    for i in 1..d {
        for j in 0..i {
            let h = 1e-6;
            let mut up = market.clone();
            let mut dn = market.clone();
            up.correlation[i][j] += h;
            up.correlation[j][i] += h;
            dn.correlation[i][j] -= h;
            dn.correlation[j][i] -= h;
            let fd = (eval_price(&up) - eval_price(&dn)) / (2.0 * h);
            let p = corr_pair_index(i, j).unwrap();
            assert_greek_close(
                &format!("{context} cega({i},{j})"),
                aad.cegas[p],
                fd,
                rel_tol,
                1e-4,
            );
            assert!((aad.cega_matrix[i][j] - aad.cegas[p]).abs() < 1e-15);
            assert!((aad.cega_matrix[j][i] - aad.cegas[p]).abs() < 1e-15);
        }
    }
}

fn assert_greeks_exact_parity(context: &str, a: &SimdMultiAssetGreeks, b: &SimdMultiAssetGreeks) {
    let check = |name: &str, x: f64, y: f64| {
        let tol = 1e-12_f64.max(1e-12 * x.abs().max(y.abs()));
        assert!(
            (x - y).abs() <= tol,
            "{context} {name} mismatch: simd={x:.16} vs scalar={y:.16} (diff={:.3e})",
            (x - y).abs()
        );
    };
    assert_eq!(a.deltas.len(), b.deltas.len());
    for (i, (&x, &y)) in a.deltas.iter().zip(&b.deltas).enumerate() {
        check(&format!("delta[{i}]"), x, y);
    }
    for (k, (ra, rb)) in a.bucketed_vegas.iter().zip(&b.bucketed_vegas).enumerate() {
        for (i, (&x, &y)) in ra.iter().zip(rb).enumerate() {
            check(&format!("vega[{k}][{i}]"), x, y);
        }
    }
    for (k, (&x, &y)) in a.bucketed_rhos.iter().zip(&b.bucketed_rhos).enumerate() {
        check(&format!("rho[{k}]"), x, y);
    }
    for (i, (&x, &y)) in a
        .dividend_sensitivities
        .iter()
        .zip(&b.dividend_sensitivities)
        .enumerate()
    {
        check(&format!("div[{i}]"), x, y);
    }
    for (p, (&x, &y)) in a.cegas.iter().zip(&b.cegas).enumerate() {
        check(&format!("cega[{p}]"), x, y);
    }
}

fn sample_3d_term_market() -> SimdMultiAssetMarket {
    SimdMultiAssetMarket {
        spots: vec![100.0, 96.0, 105.0],
        times: vec![0.25, 0.50, 0.75, 1.00],
        vols: vec![
            vec![0.22, 0.26, 0.20],
            vec![0.24, 0.28, 0.23],
            vec![0.25, 0.27, 0.24],
            vec![0.23, 0.29, 0.22],
        ],
        divs: vec![0.015, 0.025, 0.010],
        rates: vec![0.040, 0.045, 0.048, 0.050],
        correlation: vec![
            vec![1.0, 0.55, 0.30],
            vec![0.55, 1.0, 0.40],
            vec![0.30, 0.40, 1.0],
        ],
    }
}

// ---------------------------------------------------------------------------
// Test 1: 1D American/Bermudan Put Parity vs High-Res CRR Binomial (< 0.5%)
// ---------------------------------------------------------------------------

#[test]
fn bermudan_1d_put_matches_high_res_crr_binomial() {
    let m = 12usize;
    let maturity = 1.0;
    let times: Vec<f64> = (1..=m)
        .map(|k| maturity * (k as f64) / (m as f64))
        .collect();
    let spot = 90.0;
    let strike = 100.0;
    let vol = 0.28;
    let rate = 0.06;
    let div = 0.01;
    let market = SimdMultiAssetMarket::flat(
        vec![spot],
        vec![vol],
        vec![div],
        rate,
        vec![vec![1.0]],
        times,
    );

    let crr_ref = crr_bermudan_reference(spot, strike, rate, div, vol, maturity, m, 100, false);
    let crr_delta =
        (crr_bermudan_reference(spot + 0.05, strike, rate, div, vol, maturity, m, 80, false)
            - crr_bermudan_reference(spot - 0.05, strike, rate, div, vol, maturity, m, 80, false))
            / 0.10;

    for (basis_kind, generator) in [
        (
            SimdLsmcBasisKind::Laguerre,
            SimdPathGenerator::PhiloxAntithetic { seed: 2025 },
        ),
        (
            SimdLsmcBasisKind::Chebyshev,
            SimdPathGenerator::BurleyOwenBridge {
                family: SobolFamily::JoeKuoD6,
                direction_seed: 0,
                scramble_seed: 77,
                ordering: BridgeOrdering::Steps,
            },
        ),
    ] {
        let spec = SimdBasketBermudanSpec {
            payoff: SimdBasketPayoff::WeightedPut {
                weights: vec![1.0],
                strike,
            },
            n_training_paths: 8_192,
            n_eval_paths: 24_576,
            basis_kind,
            basis_degree: 3,
            include_payoff_basis: true,
            ridge_lambda: 1e-6,
            use_itm_weighting: true,
            exercise_smoothing_eps: 0.0,
            ad_mode: LsmcAdMode::FrozenPolicyDanskin,
            generator,
            basis_scale: None,
        };
        let res = try_price_simd_aad_basket_bermudan(&market, &spec).unwrap();
        let rel_err = (res.price - crr_ref).abs() / crr_ref;
        assert!(
            rel_err < 0.005,
            "1D Bermudan put ({basis_kind:?}): price={:.6} vs CRR={crr_ref:.6} (rel_err={rel_err:.4})",
            res.price
        );
        assert!(res.early_exercise_probability > 0.15);
        assert!(
            (res.greeks.deltas[0] - crr_delta).abs() < 0.025,
            "1D Bermudan Delta mismatch: AAD={:.5} vs CRR={crr_delta:.5}",
            res.greeks.deltas[0]
        );
        assert!(res.greeks.total_vegas[0] > 0.0);
        assert!(res.greeks.total_rho < 0.0);
        assert!(res.greeks.cegas.is_empty());
    }
}

// ---------------------------------------------------------------------------
// Test 2: European Multi-Asset Basket Exact Parity vs Geometric Basket & Margrabe
// ---------------------------------------------------------------------------

#[test]
fn european_multi_asset_basket_matches_analytical_geometric_and_margrabe() {
    // Part A: 3D Correlated Geometric Basket Call (exact Black-Scholes closed form + Greeks)
    let spots = vec![100.0, 95.0, 108.0];
    let vols = vec![0.22, 0.28, 0.25];
    let divs = vec![0.01, 0.03, 0.02];
    let rate = 0.045;
    let maturity = 1.5;
    let strike = 100.0;
    let weights = vec![0.40, 0.35, 0.25];
    let corr = vec![
        vec![1.0, 0.50, 0.30],
        vec![0.50, 1.0, 0.45],
        vec![0.30, 0.45, 1.0],
    ];
    let market_g = SimdMultiAssetMarket::flat(
        spots.clone(),
        vols.clone(),
        divs.clone(),
        rate,
        corr.clone(),
        vec![maturity],
    );

    let analytical_geom = |s: &[f64], v: &[f64], q: &[f64], r: f64, c: &[Vec<f64>]| -> f64 {
        let mut g0 = 1.0;
        let mut q_eff = 0.0;
        let mut sig_g2 = 0.0;
        for i in 0..3 {
            g0 *= s[i].powf(weights[i]);
            q_eff += weights[i] * (q[i] + 0.5 * v[i] * v[i]);
            for j in 0..3 {
                sig_g2 += weights[i] * weights[j] * v[i] * v[j] * c[i][j];
            }
        }
        q_eff -= 0.5 * sig_g2;
        black_scholes_price(g0, strike, sig_g2.sqrt(), maturity, r, q_eff, true)
    };
    let ref_geom_price = analytical_geom(&spots, &vols, &divs, rate, &corr);

    let spec_g = SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::GeometricCall {
            weights: weights.clone(),
            strike,
        },
        n_training_paths: 16,
        n_eval_paths: 32_768,
        basis_kind: SimdLsmcBasisKind::Laguerre,
        basis_degree: 2,
        include_payoff_basis: false,
        ridge_lambda: 1e-6,
        use_itm_weighting: false,
        exercise_smoothing_eps: 0.0,
        ad_mode: LsmcAdMode::FrozenPolicyDanskin,
        generator: SimdPathGenerator::BurleyOwenBridge {
            family: SobolFamily::JoeKuoD6,
            direction_seed: 0,
            scramble_seed: 123,
            ordering: BridgeOrdering::Steps,
        },
        basis_scale: None,
    };
    let res_g = try_price_simd_aad_basket_bermudan(&market_g, &spec_g).unwrap();
    assert!(
        (res_g.price - ref_geom_price).abs() / ref_geom_price < 2e-3,
        "3D geometric basket price={} vs analytical={ref_geom_price}",
        res_g.price
    );

    // Check analytical spot Deltas and Cholesky Cegas against SIMD AAD
    for i in 0..3 {
        let h = 1e-4;
        let (mut sp, mut sm) = (spots.clone(), spots.clone());
        sp[i] += h;
        sm[i] -= h;
        let ref_delta = (analytical_geom(&sp, &vols, &divs, rate, &corr)
            - analytical_geom(&sm, &vols, &divs, rate, &corr))
            / (2.0 * h);
        assert!(
            (res_g.greeks.deltas[i] - ref_delta).abs() < 2e-3,
            "3D geom delta[{i}]: AAD={} vs analytical={ref_delta}",
            res_g.greeks.deltas[i]
        );
    }
    for i in 1..3 {
        for j in 0..i {
            let h = 1e-4;
            let (mut cp, mut cm) = (corr.clone(), corr.clone());
            cp[i][j] += h;
            cp[j][i] += h;
            cm[i][j] -= h;
            cm[j][i] -= h;
            let ref_cega = (analytical_geom(&spots, &vols, &divs, rate, &cp)
                - analytical_geom(&spots, &vols, &divs, rate, &cm))
                / (2.0 * h);
            let p = corr_pair_index(i, j).unwrap();
            assert!(
                (res_g.greeks.cegas[p] - ref_cega).abs() < 0.05,
                "3D geom cega({i},{j}): AAD={} vs analytical={ref_cega}",
                res_g.greeks.cegas[p]
            );
        }
    }

    // Part B: 2D Margrabe Exchange Option `(S0 - S1)^+` exact closed form + Cega
    let (s0, s1) = (105.0_f64, 100.0_f64);
    let (v0, v1) = (0.25_f64, 0.30_f64);
    let (q0, q1) = (0.02_f64, 0.04_f64);
    let rho = 0.45_f64;
    let t = 1.0_f64;
    let sig_m = (v0 * v0 + v1 * v1 - 2.0 * rho * v0 * v1).sqrt();
    let f0 = s0 * (-q0 * t).exp();
    let f1 = s1 * (-q1 * t).exp();
    let d1 = ((f0 / f1).ln() + 0.5 * sig_m * sig_m * t) / (sig_m * t.sqrt());
    let d2 = d1 - sig_m * t.sqrt();
    let norm_cdf = |x: f64| <f64 as Real>::norm_cdf(x);
    let norm_pdf = |x: f64| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let margrabe_price = f0 * norm_cdf(d1) - f1 * norm_cdf(d2);
    let margrabe_delta0 = (-q0 * t).exp() * norm_cdf(d1);
    let margrabe_delta1 = -(-q1 * t).exp() * norm_cdf(d2);
    let margrabe_cega = -f0 * norm_pdf(d1) * t.sqrt() * (v0 * v1 / sig_m);

    let market_m = SimdMultiAssetMarket::flat(
        vec![s0, s1],
        vec![v0, v1],
        vec![q0, q1],
        0.05,
        vec![vec![1.0, rho], vec![rho, 1.0]],
        vec![t],
    );
    let spec_m = SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::spread_call(0.0),
        n_training_paths: 16,
        n_eval_paths: 32_768,
        basis_kind: SimdLsmcBasisKind::Chebyshev,
        basis_degree: 2,
        include_payoff_basis: false,
        ridge_lambda: 1e-6,
        use_itm_weighting: false,
        exercise_smoothing_eps: 0.0,
        ad_mode: LsmcAdMode::FrozenPolicyDanskin,
        generator: SimdPathGenerator::SobolBridge {
            family: SobolFamily::JoeKuoD6,
            direction_seed: 0,
            ordering: BridgeOrdering::Steps,
        },
        basis_scale: None,
    };
    let res_m = try_price_simd_aad_basket_bermudan(&market_m, &spec_m).unwrap();
    assert!(
        (res_m.price - margrabe_price).abs() / margrabe_price < 2e-3,
        "Margrabe price={} vs analytical={margrabe_price}",
        res_m.price
    );
    assert!((res_m.greeks.deltas[0] - margrabe_delta0).abs() < 3e-3);
    assert!((res_m.greeks.deltas[1] - margrabe_delta1).abs() < 3e-3);
    assert!(
        (res_m.greeks.cegas[0] - margrabe_cega).abs() / margrabe_cega.abs() < 1e-2,
        "Margrabe cega={} vs analytical={margrabe_cega}",
        res_m.greeks.cegas[0]
    );
}

// ---------------------------------------------------------------------------
// Test 3: Exact `< 1e-12` Parity Between 8-Lane `TapeVar8` and Scalar `TapeVar<f64>`
//         Across Exact Multiples (`16, 64`) AND Non-Multiples (`1, 7, 13, 19`)
// ---------------------------------------------------------------------------

#[test]
fn simd_8lane_matches_scalar_tape_to_1e12_across_exact_and_non_multiples() {
    let market = sample_3d_term_market();
    let generators = [
        SimdPathGenerator::PhiloxAntithetic { seed: 91 },
        SimdPathGenerator::SobolBridge {
            family: SobolFamily::JoeKuoD6,
            direction_seed: 0,
            ordering: BridgeOrdering::Diagonal,
        },
        SimdPathGenerator::BurleyOwenBridge {
            family: SobolFamily::JoeKuoD6,
            direction_seed: 0,
            scramble_seed: 314,
            ordering: BridgeOrdering::Steps,
        },
    ];

    for &n_paths in &[1usize, 7, 13, 16, 19, 64] {
        let generator = generators[n_paths % generators.len()];

        // 1. Engine 1 FrozenPolicyDanskin (crisp select_ge_zero)
        let spec_danskin = SimdBasketBermudanSpec {
            payoff: SimdBasketPayoff::WorstOfPut { strike: 102.0 },
            n_training_paths: 48,
            n_eval_paths: n_paths,
            basis_kind: SimdLsmcBasisKind::Laguerre,
            basis_degree: 2,
            include_payoff_basis: true,
            ridge_lambda: 1e-4,
            use_itm_weighting: true,
            exercise_smoothing_eps: 0.0,
            ad_mode: LsmcAdMode::FrozenPolicyDanskin,
            generator,
            basis_scale: None,
        };
        let simd_d = try_price_simd_aad_basket_bermudan(&market, &spec_danskin).unwrap();
        let scal_d = try_price_scalar_aad_basket_bermudan(&market, &spec_danskin).unwrap();
        assert!((simd_d.price - scal_d.price).abs() <= 1e-12);
        assert!((simd_d.std_error - scal_d.std_error).abs() <= 1e-12);
        assert!(
            (simd_d.early_exercise_probability - scal_d.early_exercise_probability).abs() <= 1e-12
        );
        assert_greeks_exact_parity(
            &format!("Danskin n={n_paths}"),
            &simd_d.greeks,
            &scal_d.greeks,
        );
        assert_eq!(simd_d.diagnostics.simd_lanes, 8);
        assert_eq!(simd_d.diagnostics.n_simd_chunks, n_paths.div_ceil(8));

        // 2. Engine 1 FullRegressionVjp (with odd training count too!)
        let spec_vjp = SimdBasketBermudanSpec {
            payoff: SimdBasketPayoff::WeightedPut {
                weights: vec![0.4, 0.35, 0.25],
                strike: 103.0,
            },
            n_training_paths: n_paths.max(13),
            n_eval_paths: n_paths,
            basis_kind: SimdLsmcBasisKind::Chebyshev,
            basis_degree: 2,
            include_payoff_basis: true,
            ridge_lambda: 1e-3,
            use_itm_weighting: true,
            exercise_smoothing_eps: 1.25,
            ad_mode: LsmcAdMode::FullRegressionVjp,
            generator,
            basis_scale: None,
        };
        let simd_v = try_price_simd_aad_basket_bermudan(&market, &spec_vjp).unwrap();
        let scal_v = try_price_scalar_aad_basket_bermudan(&market, &spec_vjp).unwrap();
        assert!((simd_v.price - scal_v.price).abs() <= 1e-12);
        assert_greeks_exact_parity(
            &format!("FullVjp n={n_paths}"),
            &simd_v.greeks,
            &scal_v.greeks,
        );

        // 3. Engine 2 PhoenixMemory (American KI)
        let spec_phx = SimdAutocallableSpec {
            notional: 100.0,
            initial_fixings: vec![100.0, 96.0, 105.0],
            underlying: AutocallUnderlyingKind::WorstOf,
            payoff: AutocallPayoffKind::PhoenixMemory {
                autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
                coupon_barriers: vec![0.80, 0.80, 0.80, 0.80],
                coupon_rate: 0.025,
            },
            knock_in: Some(KnockInPutSpec {
                barrier: 0.70,
                put_strike: 1.0,
                monitor_all_dates: true,
                floor: 0.0,
            }),
            barrier_smoothing_eps: 0.03,
            n_paths,
            generator,
        };
        let simd_p = try_price_simd_aad_autocallable(&market, &spec_phx).unwrap();
        let scal_p = try_price_scalar_aad_autocallable(&market, &spec_phx).unwrap();
        assert!((simd_p.price - scal_p.price).abs() <= 1e-12);
        assert!((simd_p.autocall_probability - scal_p.autocall_probability).abs() <= 1e-12);
        assert!((simd_p.knock_in_probability - scal_p.knock_in_probability).abs() <= 1e-12);
        assert_greeks_exact_parity(
            &format!("Phoenix n={n_paths}"),
            &simd_p.greeks,
            &scal_p.greeks,
        );

        // 4. Engine 2 BermudanCallable (FullRegressionVjp)
        let spec_call = SimdAutocallableSpec {
            notional: 100.0,
            initial_fixings: vec![100.0, 96.0, 105.0],
            underlying: AutocallUnderlyingKind::WorstOf,
            payoff: AutocallPayoffKind::BermudanCallable {
                first_call_index: 1,
                call_prices: vec![1.0, 1.0, 1.0, 1.0],
                coupon_barriers: vec![0.75, 0.75, 0.75, 0.75],
                coupon_rate: 0.035,
                n_training_paths: n_paths.max(19),
                basis_kind: SimdLsmcBasisKind::Laguerre,
                basis_degree: 2,
                ridge_lambda: 1e-3,
                ad_mode: LsmcAdMode::FullRegressionVjp,
            },
            knock_in: Some(KnockInPutSpec {
                barrier: 0.72,
                put_strike: 1.0,
                monitor_all_dates: true,
                floor: 0.0,
            }),
            barrier_smoothing_eps: 0.04,
            n_paths,
            generator,
        };
        let simd_c = try_price_simd_aad_autocallable(&market, &spec_call).unwrap();
        let scal_c = try_price_scalar_aad_autocallable(&market, &spec_call).unwrap();
        assert!((simd_c.price - scal_c.price).abs() <= 1e-12);
        assert_greeks_exact_parity(
            &format!("BermCallable n={n_paths}"),
            &simd_c.greeks,
            &scal_c.greeks,
        );
    }
}

// ---------------------------------------------------------------------------
// Test 4: Engine 1 FrozenPolicyDanskin Central-FD Parity Across All Payoff Families
// ---------------------------------------------------------------------------

#[test]
fn basket_lsmc_frozen_policy_danskin_central_fd_greek_parity() {
    let market = sample_3d_term_market();
    let payoffs = [
        (
            "WeightedPut",
            SimdBasketPayoff::WeightedPut {
                weights: vec![0.4, 0.35, 0.25],
                strike: 104.0,
            },
        ),
        (
            "WeightedCall",
            SimdBasketPayoff::WeightedCall {
                weights: vec![0.5, 0.3, 0.2],
                strike: 98.0,
            },
        ),
        ("WorstOfPut", SimdBasketPayoff::WorstOfPut { strike: 98.0 }),
        (
            "WorstOfCall",
            SimdBasketPayoff::WorstOfCall { strike: 92.0 },
        ),
        ("BestOfCall", SimdBasketPayoff::BestOfCall { strike: 106.0 }),
        ("BestOfPut", SimdBasketPayoff::BestOfPut { strike: 112.0 }),
        (
            "SpreadCall",
            SimdBasketPayoff::SpreadCall {
                weights: vec![1.0, -0.5, -0.5],
                strike: 2.0,
            },
        ),
        ("SpreadPut", SimdBasketPayoff::spread_put(4.0)),
    ];

    for (name, payoff) in payoffs {
        let spec = SimdBasketBermudanSpec {
            payoff,
            n_training_paths: 96,
            n_eval_paths: 96,
            basis_kind: SimdLsmcBasisKind::Laguerre,
            basis_degree: 2,
            include_payoff_basis: true,
            ridge_lambda: 1e-4,
            use_itm_weighting: true,
            exercise_smoothing_eps: 0.0,
            ad_mode: LsmcAdMode::FrozenPolicyDanskin,
            generator: SimdPathGenerator::PhiloxAntithetic { seed: 404 },
            basis_scale: Some(100.0),
        };
        let base = try_price_simd_aad_basket_bermudan(&market, &spec).unwrap();
        let frozen_policy = base.policy.clone();
        assert_greeks_match_fd(
            &format!("Danskin-{name}"),
            &market,
            &base.greeks,
            |m| {
                try_price_simd_aad_basket_bermudan_with_policy(m, &spec, &frozen_policy)
                    .unwrap()
                    .price
            },
            1e-5,
        );
    }
}

// ---------------------------------------------------------------------------
// Test 5: Engine 1 FullRegressionVjp Exact Match to Full Two-Stage Central FD
// ---------------------------------------------------------------------------

#[test]
fn basket_lsmc_full_regression_vjp_matches_full_two_stage_central_fd() {
    let market = sample_3d_term_market();

    for (label, basis_kind, use_itm_weighting, payoff) in [
        (
            "Laguerre-ITM-WeightedPut",
            SimdLsmcBasisKind::Laguerre,
            true,
            SimdBasketPayoff::WeightedPut {
                weights: vec![0.4, 0.35, 0.25],
                strike: 104.0,
            },
        ),
        (
            "Chebyshev-AllPaths-WorstOfPut",
            SimdLsmcBasisKind::Chebyshev,
            false,
            SimdBasketPayoff::WorstOfPut { strike: 98.0 },
        ),
        (
            "Laguerre-ITM-SpreadCall",
            SimdLsmcBasisKind::Laguerre,
            true,
            SimdBasketPayoff::spread_call(2.5),
        ),
    ] {
        let spec = SimdBasketBermudanSpec {
            payoff,
            n_training_paths: 72,
            n_eval_paths: 84, // non-multiple of 8!
            basis_kind,
            basis_degree: 2,
            include_payoff_basis: true,
            ridge_lambda: 1e-3,
            use_itm_weighting,
            exercise_smoothing_eps: 1.5,
            ad_mode: LsmcAdMode::FullRegressionVjp,
            generator: SimdPathGenerator::PhiloxAntithetic { seed: 777 },
            basis_scale: Some(100.0),
        };
        let res = try_price_simd_aad_basket_bermudan(&market, &spec).unwrap();

        // Full two-stage central FD: re-runs Stage 1 training + regression + Stage 2 eval!
        assert_greeks_match_fd(
            &format!("FullVjp-{label}"),
            &market,
            &res.greeks,
            |m| try_price_simd_aad_basket_bermudan(m, &spec).unwrap().price,
            1e-5,
        );

        // Verify Stage-2b regression-VJP pullback genuinely contributes (differs from frozen policy)
        let frozen =
            try_price_simd_aad_basket_bermudan_with_policy(&market, &spec, &res.policy).unwrap();
        let max_vjp_corr = res
            .greeks
            .deltas
            .iter()
            .zip(&frozen.greeks.deltas)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_vjp_corr > 1e-6,
            "FullRegressionVjp ({label}) should include non-zero regression pullback (diff={max_vjp_corr:.3e})"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 6: All 5 Structured Autocallables Central-FD Parity Across All Greeks
// ---------------------------------------------------------------------------

#[test]
fn autocallables_all_five_payoffs_match_central_fd_across_all_greeks() {
    let market = sample_3d_term_market();
    let fixings = vec![100.0, 96.0, 105.0];

    let specs = [
        (
            "StepDownAutocall",
            SimdAutocallableSpec {
                notional: 100.0,
                initial_fixings: fixings.clone(),
                underlying: AutocallUnderlyingKind::WorstOf,
                payoff: AutocallPayoffKind::StepDownAutocall {
                    autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
                    call_coupons: vec![0.04, 0.08, 0.12, 0.16],
                    maturity_coupon: 0.05,
                },
                knock_in: Some(KnockInPutSpec {
                    barrier: 0.72,
                    put_strike: 1.0,
                    monitor_all_dates: false,
                    floor: 0.0,
                }),
                barrier_smoothing_eps: 0.03,
                n_paths: 92, // non-multiple of 8
                generator: SimdPathGenerator::PhiloxAntithetic { seed: 101 },
            },
        ),
        (
            "PhoenixMemory",
            SimdAutocallableSpec {
                notional: 100.0,
                initial_fixings: fixings.clone(),
                underlying: AutocallUnderlyingKind::WorstOf,
                payoff: AutocallPayoffKind::PhoenixMemory {
                    autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
                    coupon_barriers: vec![0.80, 0.80, 0.80, 0.80],
                    coupon_rate: 0.025,
                },
                knock_in: Some(KnockInPutSpec {
                    barrier: 0.70,
                    put_strike: 1.0,
                    monitor_all_dates: true,
                    floor: 0.0,
                }),
                barrier_smoothing_eps: 0.03,
                n_paths: 92,
                generator: SimdPathGenerator::PhiloxAntithetic { seed: 202 },
            },
        ),
        (
            "Snowball",
            SimdAutocallableSpec {
                notional: 100.0,
                initial_fixings: fixings.clone(),
                underlying: AutocallUnderlyingKind::WorstOf,
                payoff: AutocallPayoffKind::Snowball {
                    knock_out_barriers: vec![f64::INFINITY, 1.03, 1.00, 0.98],
                    coupon_annual_rate: 0.16,
                    maturity_bonus_rate: Some(0.18),
                },
                knock_in: Some(KnockInPutSpec {
                    barrier: 0.72,
                    put_strike: 1.0,
                    monitor_all_dates: true,
                    floor: 0.0,
                }),
                barrier_smoothing_eps: 0.03,
                n_paths: 92,
                generator: SimdPathGenerator::PhiloxAntithetic { seed: 303 },
            },
        ),
        (
            "Lizard",
            SimdAutocallableSpec {
                notional: 100.0,
                initial_fixings: fixings.clone(),
                underlying: AutocallUnderlyingKind::Weighted(vec![0.4, 0.35, 0.25]),
                payoff: AutocallPayoffKind::Lizard {
                    autocall_barriers: vec![1.06, 1.02, 0.98, 0.94],
                    call_coupons: vec![0.05, 0.10, 0.15, 0.20],
                    lizard_barrier: 0.92,
                    lizard_coupon: 0.035,
                    lizard_end_index: 1,
                    lizard_terminates: true,
                },
                knock_in: Some(KnockInPutSpec {
                    barrier: 0.72,
                    put_strike: 1.0,
                    monitor_all_dates: false,
                    floor: 0.10,
                }),
                barrier_smoothing_eps: 0.03,
                n_paths: 92,
                generator: SimdPathGenerator::PhiloxAntithetic { seed: 404 },
            },
        ),
        (
            "BermudanCallable",
            SimdAutocallableSpec {
                notional: 100.0,
                initial_fixings: fixings.clone(),
                underlying: AutocallUnderlyingKind::WorstOf,
                payoff: AutocallPayoffKind::BermudanCallable {
                    first_call_index: 1,
                    call_prices: vec![1.0, 1.0, 1.0, 1.0],
                    coupon_barriers: vec![0.78, 0.78, 0.78, 0.78],
                    coupon_rate: 0.04,
                    n_training_paths: 76,
                    basis_kind: SimdLsmcBasisKind::Laguerre,
                    basis_degree: 2,
                    ridge_lambda: 1e-3,
                    ad_mode: LsmcAdMode::FullRegressionVjp,
                },
                knock_in: Some(KnockInPutSpec {
                    barrier: 0.72,
                    put_strike: 1.0,
                    monitor_all_dates: true,
                    floor: 0.0,
                }),
                barrier_smoothing_eps: 0.035,
                n_paths: 84,
                generator: SimdPathGenerator::PhiloxAntithetic { seed: 505 },
            },
        ),
    ];

    for (name, spec) in &specs {
        let res = try_price_simd_aad_autocallable(&market, spec).unwrap();
        assert!(res.price > 0.0 && res.price.is_finite(), "{name} price");
        assert!((0.0..=1.0 + 1e-12).contains(&res.autocall_probability));
        assert!((0.0..=1.0 + 1e-12).contains(&res.knock_in_probability));
        assert_greeks_match_fd(
            name,
            &market,
            &res.greeks,
            |m| try_price_simd_aad_autocallable(m, spec).unwrap().price,
            1e-5,
        );
    }

    // Financial dominance check: issuer Bermudan callability strictly reduces note PV vs non-callable
    let callable_spec = &specs[4].1;
    let mut non_callable_spec = callable_spec.clone();
    if let AutocallPayoffKind::BermudanCallable {
        ref mut first_call_index,
        ..
    } = non_callable_spec.payoff
    {
        *first_call_index = market.num_steps();
    }
    let res_callable = try_price_simd_aad_autocallable(&market, callable_spec).unwrap();
    let res_noncall = try_price_simd_aad_autocallable(&market, &non_callable_spec).unwrap();
    assert!(
        res_callable.price < res_noncall.price,
        "Issuer-callable note ({:.4}) must be cheaper than non-callable ({:.4})",
        res_callable.price,
        res_noncall.price
    );
    assert!(res_callable.autocall_probability > 0.05);
    assert!(res_noncall.autocall_probability.abs() < 1e-12);
}

#[test]
fn autocallables_zero_coupon_limit_non_terminating_lizard_and_danskin_callable() {
    let market = sample_3d_term_market();
    let fixings = vec![100.0, 96.0, 105.0];

    // 1. Degenerate non-callable, no-KI note equals exact zero-coupon bond + exact bucketed Rhos
    let zcb_spec = SimdAutocallableSpec {
        notional: 100.0,
        initial_fixings: fixings.clone(),
        underlying: AutocallUnderlyingKind::WorstOf,
        payoff: AutocallPayoffKind::StepDownAutocall {
            autocall_barriers: vec![f64::INFINITY; 4],
            call_coupons: vec![0.0; 4],
            maturity_coupon: 0.0,
        },
        knock_in: None,
        barrier_smoothing_eps: 0.02,
        n_paths: 19,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 11 },
    };
    let zcb_simd = try_price_simd_aad_autocallable(&market, &zcb_spec).unwrap();
    let zcb_scal = try_price_scalar_aad_autocallable(&market, &zcb_spec).unwrap();
    let exact_pv = 100.0 * (-market.rates.iter().map(|r| r * 0.25).sum::<f64>()).exp();
    assert!((zcb_simd.price - exact_pv).abs() < 1e-12);
    assert!((zcb_simd.price - zcb_scal.price).abs() < 1e-13);
    assert!(zcb_simd.autocall_probability.abs() < 1e-15);
    assert!(zcb_simd.knock_in_probability.abs() < 1e-15);
    for &rho_k in &zcb_simd.greeks.bucketed_rhos {
        assert!((rho_k - (-0.25 * exact_pv)).abs() < 1e-11);
    }
    assert!(zcb_simd.greeks.deltas.iter().all(|d| d.abs() < 1e-13));
    assert!(zcb_simd.greeks.cegas.iter().all(|c| c.abs() < 1e-13));

    // 2. Non-terminating Lizard (pays early step-down coupon and continues) matches central FD
    let liz_nonterm = SimdAutocallableSpec {
        notional: 100.0,
        initial_fixings: fixings.clone(),
        underlying: AutocallUnderlyingKind::BestOf,
        payoff: AutocallPayoffKind::Lizard {
            autocall_barriers: vec![f64::INFINITY, 1.08, 1.04, 1.00],
            call_coupons: vec![0.04, 0.08, 0.12, 0.16],
            lizard_barrier: 0.94,
            lizard_coupon: 0.03,
            lizard_end_index: 1,
            lizard_terminates: false,
        },
        knock_in: Some(KnockInPutSpec {
            barrier: 0.72,
            put_strike: 1.0,
            monitor_all_dates: false,
            floor: 0.0,
        }),
        barrier_smoothing_eps: 0.03,
        n_paths: 77,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 606 },
    };
    let res_liz = try_price_simd_aad_autocallable(&market, &liz_nonterm).unwrap();
    assert_greeks_match_fd(
        "Lizard-NonTerm",
        &market,
        &res_liz.greeks,
        |m| {
            try_price_simd_aad_autocallable(m, &liz_nonterm)
                .unwrap()
                .price
        },
        1e-5,
    );

    // 3. BermudanCallable under FrozenPolicyDanskin: exact < 1e-12 SIMD vs scalar parity
    let call_danskin = SimdAutocallableSpec {
        notional: 100.0,
        initial_fixings: fixings,
        underlying: AutocallUnderlyingKind::WorstOf,
        payoff: AutocallPayoffKind::BermudanCallable {
            first_call_index: 1,
            call_prices: vec![1.0, 1.0, 1.0, 1.0],
            coupon_barriers: vec![f64::NEG_INFINITY, 0.78, 0.78, 0.78],
            coupon_rate: 0.035,
            n_training_paths: 48,
            basis_kind: SimdLsmcBasisKind::Chebyshev,
            basis_degree: 2,
            ridge_lambda: 1e-3,
            ad_mode: LsmcAdMode::FrozenPolicyDanskin,
        },
        knock_in: Some(KnockInPutSpec {
            barrier: 0.72,
            put_strike: 1.0,
            monitor_all_dates: true,
            floor: 0.0,
        }),
        barrier_smoothing_eps: 0.03,
        n_paths: 19,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 707 },
    };
    let cd_simd = try_price_simd_aad_autocallable(&market, &call_danskin).unwrap();
    let cd_scal = try_price_scalar_aad_autocallable(&market, &call_danskin).unwrap();
    assert!((cd_simd.price - cd_scal.price).abs() <= 1e-12);
    assert_greeks_exact_parity("BermCallable-Danskin", &cd_simd.greeks, &cd_scal.greeks);
}

// ---------------------------------------------------------------------------
// Test 7: Constant Peak Tape Memory (`peak_tape_ops` identical for 16 vs 256)
// ---------------------------------------------------------------------------

#[test]
fn constant_peak_tape_memory_independent_of_n_paths() {
    let market = sample_3d_term_market();

    // Engine 1: FrozenPolicyDanskin
    let mk_basket = |n_paths: usize, ad_mode: LsmcAdMode| SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::WorstOfPut { strike: 100.0 },
        n_training_paths: 32,
        n_eval_paths: n_paths,
        basis_kind: SimdLsmcBasisKind::Laguerre,
        basis_degree: 2,
        include_payoff_basis: true,
        ridge_lambda: 1e-4,
        use_itm_weighting: true,
        exercise_smoothing_eps: if ad_mode == LsmcAdMode::FullRegressionVjp {
            1.0
        } else {
            0.0
        },
        ad_mode,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 42 },
        basis_scale: None,
    };

    for mode in [
        LsmcAdMode::FrozenPolicyDanskin,
        LsmcAdMode::FullRegressionVjp,
    ] {
        let r16 = try_price_simd_aad_basket_bermudan(&market, &mk_basket(16, mode)).unwrap();
        let r19 = try_price_simd_aad_basket_bermudan(&market, &mk_basket(19, mode)).unwrap();
        let r256 = try_price_simd_aad_basket_bermudan(&market, &mk_basket(256, mode)).unwrap();

        assert_eq!(r16.diagnostics.simd_lanes, 8);
        assert_eq!(r16.diagnostics.n_simd_chunks, 2);
        assert_eq!(r19.diagnostics.n_simd_chunks, 3);
        assert_eq!(r256.diagnostics.n_simd_chunks, 32);
        assert_eq!(
            r16.diagnostics.prefix_tape_ops,
            r256.diagnostics.prefix_tape_ops
        );
        assert_eq!(
            r16.diagnostics.peak_tape_ops, r256.diagnostics.peak_tape_ops,
            "Basket ({mode:?}) peak_tape_ops must stay constant for n_paths=16 vs 256"
        );
        assert_eq!(r16.diagnostics.peak_tape_ops, r19.diagnostics.peak_tape_ops);
    }

    // Engine 2: PhoenixMemory and BermudanCallable
    let mk_phoenix = |n_paths: usize| SimdAutocallableSpec {
        notional: 100.0,
        initial_fixings: vec![100.0, 96.0, 105.0],
        underlying: AutocallUnderlyingKind::WorstOf,
        payoff: AutocallPayoffKind::PhoenixMemory {
            autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
            coupon_barriers: vec![0.80, 0.80, 0.80, 0.80],
            coupon_rate: 0.025,
        },
        knock_in: Some(KnockInPutSpec {
            barrier: 0.70,
            put_strike: 1.0,
            monitor_all_dates: true,
            floor: 0.0,
        }),
        barrier_smoothing_eps: 0.03,
        n_paths,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 42 },
    };
    let p16 = try_price_simd_aad_autocallable(&market, &mk_phoenix(16)).unwrap();
    let p256 = try_price_simd_aad_autocallable(&market, &mk_phoenix(256)).unwrap();
    assert_eq!(p16.diagnostics.simd_lanes, 8);
    assert_eq!(p16.diagnostics.n_simd_chunks, 2);
    assert_eq!(p256.diagnostics.n_simd_chunks, 32);
    assert_eq!(
        p16.diagnostics.prefix_tape_ops,
        p256.diagnostics.prefix_tape_ops
    );
    assert_eq!(
        p16.diagnostics.peak_tape_ops,
        p256.diagnostics.peak_tape_ops
    );

    let mk_callable = |n_paths: usize| SimdAutocallableSpec {
        notional: 100.0,
        initial_fixings: vec![100.0, 96.0, 105.0],
        underlying: AutocallUnderlyingKind::WorstOf,
        payoff: AutocallPayoffKind::BermudanCallable {
            first_call_index: 1,
            call_prices: vec![1.0, 1.0, 1.0, 1.0],
            coupon_barriers: vec![0.78, 0.78, 0.78, 0.78],
            coupon_rate: 0.04,
            n_training_paths: 32,
            basis_kind: SimdLsmcBasisKind::Laguerre,
            basis_degree: 2,
            ridge_lambda: 1e-3,
            ad_mode: LsmcAdMode::FullRegressionVjp,
        },
        knock_in: Some(KnockInPutSpec {
            barrier: 0.72,
            put_strike: 1.0,
            monitor_all_dates: true,
            floor: 0.0,
        }),
        barrier_smoothing_eps: 0.035,
        n_paths,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 42 },
    };
    let c16 = try_price_simd_aad_autocallable(&market, &mk_callable(16)).unwrap();
    let c256 = try_price_simd_aad_autocallable(&market, &mk_callable(256)).unwrap();
    assert_eq!(
        c16.diagnostics.prefix_tape_ops,
        c256.diagnostics.prefix_tape_ops
    );
    assert_eq!(
        c16.diagnostics.peak_tape_ops,
        c256.diagnostics.peak_tape_ops
    );
}

// ---------------------------------------------------------------------------
// Test 8: Nested SimdTapeScope Guard & rollback_on_err Zero-Leak + Validation
// ---------------------------------------------------------------------------

#[test]
fn nested_simd_tape_guard_and_rollback_on_err_have_zero_leaks() {
    let market = sample_3d_term_market();
    let valid_basket = SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::WeightedPut {
            weights: vec![0.4, 0.35, 0.25],
            strike: 100.0,
        },
        n_training_paths: 24,
        n_eval_paths: 24,
        basis_kind: SimdLsmcBasisKind::Laguerre,
        basis_degree: 2,
        include_payoff_basis: true,
        ridge_lambda: 1e-4,
        use_itm_weighting: true,
        exercise_smoothing_eps: 1.0,
        ad_mode: LsmcAdMode::FullRegressionVjp,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 7 },
        basis_scale: None,
    };
    let valid_auto = SimdAutocallableSpec {
        notional: 100.0,
        initial_fixings: vec![100.0, 96.0, 105.0],
        underlying: AutocallUnderlyingKind::WorstOf,
        payoff: AutocallPayoffKind::StepDownAutocall {
            autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
            call_coupons: vec![0.04, 0.08, 0.12, 0.16],
            maturity_coupon: 0.0,
        },
        knock_in: None,
        barrier_smoothing_eps: 0.03,
        n_paths: 24,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 7 },
    };

    {
        // Enclosing outer SIMD tape with active prefix mark and recorded variables.
        let outer_guard = SimdTapeScope::guard();
        let x0 =
            SimdTapeScope::input_lanes(F64x8::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
        let x1 = SimdTapeScope::input_splat(2.5);
        SimdTapeScope::set_mark();
        let y = x0 * x1 + x0 * x0;
        let (outer_id, outer_len, outer_mark) =
            SimdTapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));

        // 1. Valid calls must leave outer SIMD tape untouched.
        assert!(try_price_simd_aad_basket_bermudan(&market, &valid_basket).is_ok());
        assert!(try_price_simd_aad_autocallable(&market, &valid_auto).is_ok());
        let after_ok = SimdTapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
        assert_eq!(after_ok, (outer_id, outer_len, outer_mark));

        // 2. Error calls (non-SPD correlation, invalid spots/vols/times/paths/eps) must roll back cleanly.
        let mut ragged = market.clone();
        ragged.correlation[1].clear();
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&ragged, &valid_basket),
            Err(SimdAadMcError::DimensionMismatch { .. })
        ));
        assert_eq!(corr_pair_index(usize::MAX, 1), None);
        let mut too_many = valid_basket.clone();
        too_many.n_training_paths = usize::MAX;
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&market, &too_many),
            Err(SimdAadMcError::InvalidInput(_))
        ));
        too_many.generator = SimdPathGenerator::BurleyOwenBridge {
            family: SobolFamily::JoeKuoD6,
            direction_seed: 0,
            scramble_seed: 77,
            ordering: BridgeOrdering::Steps,
        };
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&market, &too_many),
            Err(SimdAadMcError::SequenceError(_))
        ));
        let mut non_spd = market.clone();
        non_spd.correlation = vec![
            vec![1.0, 0.95, 0.95],
            vec![0.95, 1.0, -0.95],
            vec![0.95, -0.95, 1.0],
        ];
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&non_spd, &valid_basket),
            Err(SimdAadMcError::InvalidCorrelation(_))
        ));

        let mut bad_spot = market.clone();
        bad_spot.spots[1] = -5.0;
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&bad_spot, &valid_basket),
            Err(SimdAadMcError::InvalidInput(_))
        ));

        let mut bad_vol = market.clone();
        bad_vol.vols[2][0] = 0.0;
        assert!(matches!(
            try_price_simd_aad_autocallable(&bad_vol, &valid_auto),
            Err(SimdAadMcError::InvalidInput(_))
        ));

        let mut bad_times = market.clone();
        bad_times.times = vec![0.25, 0.50, 0.50, 1.0];
        assert!(matches!(
            try_price_simd_aad_autocallable(&bad_times, &valid_auto),
            Err(SimdAadMcError::InvalidInput(_))
        ));

        let mut bad_vjp_eps = valid_basket.clone();
        bad_vjp_eps.exercise_smoothing_eps = 0.0;
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&market, &bad_vjp_eps),
            Err(SimdAadMcError::InvalidInput(_))
        ));

        let mut zero_paths = valid_auto.clone();
        zero_paths.n_paths = 0;
        assert!(matches!(
            try_price_simd_aad_autocallable(&market, &zero_paths),
            Err(SimdAadMcError::InvalidInput(_))
        ));

        let mut bad_ki = valid_auto.clone();
        bad_ki.knock_in = Some(KnockInPutSpec {
            barrier: 0.7,
            put_strike: 0.8,
            monitor_all_dates: false,
            floor: 0.9, // floor > put_strike
        });
        assert!(matches!(
            try_price_simd_aad_autocallable(&market, &bad_ki),
            Err(SimdAadMcError::InvalidInput(_))
        ));

        let mut huge_deg = valid_basket.clone();
        huge_deg.basis_degree = 50;
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&market, &huge_deg),
            Err(SimdAadMcError::InvalidInput(_))
        ));

        let mut singular_ridge = valid_basket.clone();
        singular_ridge.n_training_paths = 1;
        singular_ridge.ridge_lambda = 0.0;
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&market, &singular_ridge),
            Err(SimdAadMcError::SingularRegression(_))
        ));

        let good_res = try_price_simd_aad_basket_bermudan(&market, &valid_basket).unwrap();
        let mut bad_policy = good_res.policy.clone();
        bad_policy.coeffs[0].pop();
        assert!(matches!(
            try_price_simd_aad_basket_bermudan_with_policy(&market, &valid_basket, &bad_policy),
            Err(SimdAadMcError::DimensionMismatch { .. })
        ));

        // Verify outer SIMD tape state and gradients are 100% preserved!
        let after_err = SimdTapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
        assert_eq!(after_err, (outer_id, outer_len, outer_mark));

        let grad = SimdTapeScope::gradient_from(y);
        let dx0 = grad.gradient(x0).to_array();
        let dx1 = grad.gradient(x1).to_array();
        for lane in 0..8 {
            let xv = (lane + 1) as f64;
            assert!((dx0[lane] - (2.5 + 2.0 * xv)).abs() < 1e-13);
            assert!((dx1[lane] - xv).abs() < 1e-13);
        }

        let _ = outer_guard.stop();
    }

    // No dangling active SIMD tape after outer guard finishes.
    assert!(SimdTapeScope::try_with_active(|_| ()).is_none());
}

// ---------------------------------------------------------------------------
// Test 9: Rank-Deficient Unregularized LSMC Normal Matrices Reject Singularly
// ---------------------------------------------------------------------------

#[test]
fn rank_deficient_lsmc_normal_matrices_reject_singular_regression() {
    let market_3d = sample_3d_term_market();

    // Case A: Underdetermined 3D BasketBermudan (n_training_paths = 10 < n_basis = 11) with ridge_lambda = 0.0.
    // Check both M = 4 and M = 2 (single regression step) across 200 seeds and both Philox generators.
    let market_3d_m2 = SimdMultiAssetMarket {
        spots: market_3d.spots.clone(),
        times: vec![0.50, 1.00],
        vols: market_3d.vols[..2].to_vec(),
        divs: market_3d.divs.clone(),
        rates: market_3d.rates[..2].to_vec(),
        correlation: market_3d.correlation.clone(),
    };
    for seed in 0..200_u64 {
        for (mkt, generator) in [
            (&market_3d, SimdPathGenerator::PhiloxAntithetic { seed }),
            (&market_3d_m2, SimdPathGenerator::Philox { seed }),
        ] {
            let underdetermined = SimdBasketBermudanSpec {
                payoff: SimdBasketPayoff::WeightedPut {
                    weights: vec![0.4, 0.35, 0.25],
                    strike: 100.0,
                },
                n_training_paths: 10,
                n_eval_paths: 16,
                basis_kind: SimdLsmcBasisKind::Laguerre,
                basis_degree: 2,
                include_payoff_basis: true,
                ridge_lambda: 0.0,
                use_itm_weighting: false,
                exercise_smoothing_eps: 2.0,
                ad_mode: LsmcAdMode::FullRegressionVjp,
                generator,
                basis_scale: None,
            };
            let res = try_price_simd_aad_basket_bermudan(mkt, &underdetermined);
            assert!(
                matches!(res, Err(SimdAadMcError::SingularRegression(_))),
                "expected SingularRegression for underdetermined BasketBermudan at seed {seed}, got {res:?}"
            );
        }
    }

    // Case B: Collinear 1D BermudanCallable (monitor_all_dates = true, 0 KI breaches at t_0) with ridge_lambda = 0.0.
    let market_1d = SimdMultiAssetMarket::flat(
        vec![100.0],
        vec![0.12],
        vec![0.01],
        0.04,
        vec![vec![1.0]],
        vec![0.25, 1.0],
    );
    for seed in 0..16_u64 {
        let collinear_callable = SimdAutocallableSpec {
            notional: 100.0,
            initial_fixings: vec![100.0],
            underlying: AutocallUnderlyingKind::WorstOf,
            payoff: AutocallPayoffKind::BermudanCallable {
                first_call_index: 0,
                call_prices: vec![0.90, 0.90],
                coupon_barriers: vec![0.80, 0.80],
                coupon_rate: 0.03,
                n_training_paths: 76,
                basis_kind: SimdLsmcBasisKind::Laguerre,
                basis_degree: 1,
                ridge_lambda: 0.0,
                ad_mode: LsmcAdMode::FullRegressionVjp,
            },
            knock_in: Some(KnockInPutSpec {
                barrier: 0.72,
                put_strike: 1.0,
                monitor_all_dates: true,
                floor: 0.0,
            }),
            barrier_smoothing_eps: 0.03,
            n_paths: 32,
            generator: SimdPathGenerator::PhiloxAntithetic { seed },
        };
        let res = try_price_simd_aad_autocallable(&market_1d, &collinear_callable);
        assert!(
            matches!(res, Err(SimdAadMcError::SingularRegression(_))),
            "expected SingularRegression for collinear BermudanCallable at seed {seed}, got {res:?}"
        );
    }

    // Regularizing the collinear BermudanCallable with ridge_lambda = 1e-6 succeeds cleanly.
    let regularized_callable = SimdAutocallableSpec {
        notional: 100.0,
        initial_fixings: vec![100.0],
        underlying: AutocallUnderlyingKind::WorstOf,
        payoff: AutocallPayoffKind::BermudanCallable {
            first_call_index: 0,
            call_prices: vec![0.90, 0.90],
            coupon_barriers: vec![0.80, 0.80],
            coupon_rate: 0.03,
            n_training_paths: 76,
            basis_kind: SimdLsmcBasisKind::Laguerre,
            basis_degree: 1,
            ridge_lambda: 1e-6,
            ad_mode: LsmcAdMode::FullRegressionVjp,
        },
        knock_in: Some(KnockInPutSpec {
            barrier: 0.72,
            put_strike: 1.0,
            monitor_all_dates: true,
            floor: 0.0,
        }),
        barrier_smoothing_eps: 0.03,
        n_paths: 32,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 7 },
    };
    let ok_callable = try_price_simd_aad_autocallable(&market_1d, &regularized_callable).unwrap();
    assert!(ok_callable.price.is_finite());
    assert!(ok_callable.greeks.deltas[0].is_finite());

    // Case C: Structural collinearity in Chebyshev + include_payoff_basis + use_itm_weighting + ridge_lambda = 0.0
    // on WeightedCall and SpreadCall (degree 2 and degree 3) across spot bumps, plus near-zero-vol collinearity.
    for (idx, bump) in [0.0, 1e-6, -1e-6].into_iter().enumerate() {
        let mut bumped = market_3d.clone();
        bumped.spots[0] += bump;
        for (payoff, degree) in [
            (
                SimdBasketPayoff::WeightedCall {
                    weights: vec![0.4, 0.35, 0.25],
                    strike: 100.0,
                },
                2usize,
            ),
            (
                SimdBasketPayoff::WeightedCall {
                    weights: vec![0.4, 0.35, 0.25],
                    strike: 100.0,
                },
                3usize,
            ),
            (SimdBasketPayoff::spread_call(0.0), 2usize),
        ] {
            let collinear_basket = SimdBasketBermudanSpec {
                payoff,
                n_training_paths: 128,
                n_eval_paths: 32,
                basis_kind: SimdLsmcBasisKind::Chebyshev,
                basis_degree: degree,
                include_payoff_basis: true,
                ridge_lambda: 0.0,
                use_itm_weighting: true,
                exercise_smoothing_eps: 0.0,
                ad_mode: LsmcAdMode::FrozenPolicyDanskin,
                generator: SimdPathGenerator::PhiloxAntithetic {
                    seed: 11 + idx as u64,
                },
                basis_scale: None,
            };
            let res = try_price_simd_aad_basket_bermudan(&bumped, &collinear_basket);
            assert!(
                matches!(res, Err(SimdAadMcError::SingularRegression(_))),
                "expected SingularRegression for structurally collinear Chebyshev degree={degree} (bump {bump}), got {res:?}"
            );
        }
    }

    // Sparse-ITM deep-OTM BasketBermudan with ridge_lambda = 0.0 and tiny-vol collinearity reject cleanly.
    let sparse_itm_otm = SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::WeightedPut {
            weights: vec![0.4, 0.35, 0.25],
            strike: 60.0,
        },
        n_training_paths: 1_000,
        n_eval_paths: 32,
        basis_kind: SimdLsmcBasisKind::Laguerre,
        basis_degree: 2,
        include_payoff_basis: true,
        ridge_lambda: 0.0,
        use_itm_weighting: true,
        exercise_smoothing_eps: 1.0,
        ad_mode: LsmcAdMode::FullRegressionVjp,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 5 },
        basis_scale: None,
    };
    assert!(matches!(
        try_price_simd_aad_basket_bermudan(&market_3d, &sparse_itm_otm),
        Err(SimdAadMcError::SingularRegression(_))
    ));

    let tiny_vol_market = SimdMultiAssetMarket::flat(
        vec![100.0, 96.0],
        vec![1e-7, 1e-7],
        vec![0.01, 0.01],
        0.04,
        vec![vec![1.0, 0.3], vec![0.3, 1.0]],
        vec![0.5, 1.0],
    );
    let tiny_vol_spec = SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::WeightedCall {
            weights: vec![0.5, 0.5],
            strike: 90.0,
        },
        n_training_paths: 64,
        n_eval_paths: 16,
        basis_kind: SimdLsmcBasisKind::Chebyshev,
        basis_degree: 2,
        include_payoff_basis: false,
        ridge_lambda: 0.0,
        use_itm_weighting: false,
        exercise_smoothing_eps: 0.0,
        ad_mode: LsmcAdMode::FrozenPolicyDanskin,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 7 },
        basis_scale: None,
    };
    assert!(matches!(
        try_price_simd_aad_basket_bermudan(&tiny_vol_market, &tiny_vol_spec),
        Err(SimdAadMcError::SingularRegression(_))
    ));

    // Full-rank ridge_lambda = 0.0 (degree 2 and degree 3) and regularized ridge_lambda = 1e-6 succeed cleanly.
    for degree in [2usize, 3] {
        let full_rank_unreg = SimdBasketBermudanSpec {
            payoff: SimdBasketPayoff::WeightedCall {
                weights: vec![0.4, 0.35, 0.25],
                strike: 100.0,
            },
            n_training_paths: 256,
            n_eval_paths: 32,
            basis_kind: SimdLsmcBasisKind::Chebyshev,
            basis_degree: degree,
            include_payoff_basis: false,
            ridge_lambda: 0.0,
            use_itm_weighting: true,
            exercise_smoothing_eps: 1.5,
            ad_mode: LsmcAdMode::FullRegressionVjp,
            generator: SimdPathGenerator::PhiloxAntithetic { seed: 42 },
            basis_scale: None,
        };
        let ok_unreg = try_price_simd_aad_basket_bermudan(&market_3d, &full_rank_unreg).unwrap();
        assert!(ok_unreg.price.is_finite());
        assert!(ok_unreg.greeks.deltas.iter().all(|x| x.is_finite()));

        let mut reg_collinear = full_rank_unreg;
        reg_collinear.include_payoff_basis = true;
        reg_collinear.ridge_lambda = 1e-6;
        let ok_reg = try_price_simd_aad_basket_bermudan(&market_3d, &reg_collinear).unwrap();
        assert!(ok_reg.price.is_finite());
        assert!(ok_reg.greeks.deltas.iter().all(|x| x.is_finite()));
    }
}

// ---------------------------------------------------------------------------
// Test 10: Unbounded Policy Degree, Tiny Smoothing Eps, and Zero-Weight Geometric Underflow
// ---------------------------------------------------------------------------

#[test]
fn unbounded_policy_degree_tiny_eps_and_zero_weight_geometric_underflow() {
    let market_3d = sample_3d_term_market();
    let valid_basket = SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::WeightedPut {
            weights: vec![0.4, 0.35, 0.25],
            strike: 100.0,
        },
        n_training_paths: 24,
        n_eval_paths: 24,
        basis_kind: SimdLsmcBasisKind::Laguerre,
        basis_degree: 2,
        include_payoff_basis: false,
        ridge_lambda: 1e-4,
        use_itm_weighting: true,
        exercise_smoothing_eps: 1.0,
        ad_mode: LsmcAdMode::FullRegressionVjp,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 13 },
        basis_scale: None,
    };

    // 1. External SimdLsmcPolicy with unbounded basis_degree (usize::MAX and 10^9) returns InvalidInput.
    for bad_deg in [usize::MAX, 1_000_000_000] {
        let bad_policy = SimdLsmcPolicy {
            n_assets: 3,
            n_steps: 4,
            basis_kind: SimdLsmcBasisKind::Laguerre,
            basis_degree: bad_deg,
            include_payoff_basis: false,
            state_scale: 0.01,
            multi_indices: vec![vec![0, 0, 0]],
            coeffs: vec![vec![1.0]; 3],
        };
        let res =
            try_price_simd_aad_basket_bermudan_with_policy(&market_3d, &valid_basket, &bad_policy);
        assert!(
            matches!(res, Err(SimdAadMcError::InvalidInput(_))),
            "expected InvalidInput for policy basis_degree={bad_deg}, got {res:?}"
        );
    }

    // 2. Tiny positive eps (f64::MIN_POSITIVE, 1e-250) cleanly returns InvalidInput across both engines.
    for tiny_eps in [f64::MIN_POSITIVE, 1e-250] {
        let mut tiny_basket_vjp = valid_basket.clone();
        tiny_basket_vjp.exercise_smoothing_eps = tiny_eps;
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&market_3d, &tiny_basket_vjp),
            Err(SimdAadMcError::InvalidInput(_))
        ));

        let mut tiny_basket_danskin = valid_basket.clone();
        tiny_basket_danskin.ad_mode = LsmcAdMode::FrozenPolicyDanskin;
        tiny_basket_danskin.exercise_smoothing_eps = tiny_eps;
        assert!(matches!(
            try_price_simd_aad_basket_bermudan(&market_3d, &tiny_basket_danskin),
            Err(SimdAadMcError::InvalidInput(_))
        ));

        let tiny_auto = SimdAutocallableSpec {
            notional: 100.0,
            initial_fixings: vec![100.0, 96.0, 105.0],
            underlying: AutocallUnderlyingKind::WorstOf,
            payoff: AutocallPayoffKind::StepDownAutocall {
                autocall_barriers: vec![1.05, 1.00, 0.95, 0.90],
                call_coupons: vec![0.04, 0.08, 0.12, 0.16],
                maturity_coupon: 0.0,
            },
            knock_in: None,
            barrier_smoothing_eps: tiny_eps,
            n_paths: 16,
            generator: SimdPathGenerator::PhiloxAntithetic { seed: 7 },
        };
        assert!(matches!(
            try_price_simd_aad_autocallable(&market_3d, &tiny_auto),
            Err(SimdAadMcError::InvalidInput(_))
        ));
    }

    // BermudanCallable with notional * barrier_smoothing_eps underflowing below MIN_SMOOTHING_EPS is also rejected.
    let tiny_scaled_callable = SimdAutocallableSpec {
        notional: 1e-100,
        initial_fixings: vec![100.0, 96.0, 105.0],
        underlying: AutocallUnderlyingKind::WorstOf,
        payoff: AutocallPayoffKind::BermudanCallable {
            first_call_index: 1,
            call_prices: vec![1.0; 4],
            coupon_barriers: vec![0.8; 4],
            coupon_rate: 0.03,
            n_training_paths: 24,
            basis_kind: SimdLsmcBasisKind::Laguerre,
            basis_degree: 1,
            ridge_lambda: 1e-4,
            ad_mode: LsmcAdMode::FullRegressionVjp,
        },
        knock_in: None,
        barrier_smoothing_eps: 1e-100,
        n_paths: 16,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 7 },
    };
    assert!(matches!(
        try_price_simd_aad_autocallable(&market_3d, &tiny_scaled_callable),
        Err(SimdAadMcError::InvalidInput(_))
    ));

    // 3. GeometricCall & GeometricPut with zero-weighted extreme-vol asset (S_1 underflows to 0.0)
    // remain finite, match exact 1D asset-0 payoff, and preserve enclosing SimdTapeScope.
    let market_2d_underflow = SimdMultiAssetMarket::flat(
        vec![100.0, 100.0],
        vec![0.25, 60.0],
        vec![0.01, 0.0],
        0.04,
        vec![vec![1.0, 0.25], vec![0.25, 1.0]],
        vec![1.0],
    );
    let market_2d_normal = SimdMultiAssetMarket::flat(
        vec![100.0, 100.0],
        vec![0.25, 0.20],
        vec![0.01, 0.0],
        0.04,
        vec![vec![1.0, 0.25], vec![0.25, 1.0]],
        vec![1.0],
    );

    {
        let outer_guard = SimdTapeScope::guard();
        let x0 =
            SimdTapeScope::input_lanes(F64x8::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
        let x1 = SimdTapeScope::input_splat(3.0);
        SimdTapeScope::set_mark();
        let y = x0 * x1 + x0;
        let before = SimdTapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));

        for payoff in [
            SimdBasketPayoff::GeometricCall {
                weights: vec![1.0, 0.0],
                strike: 95.0,
            },
            SimdBasketPayoff::GeometricPut {
                weights: vec![1.0, 0.0],
                strike: 105.0,
            },
        ] {
            let spec = SimdBasketBermudanSpec {
                payoff,
                n_training_paths: 16,
                n_eval_paths: 64,
                basis_kind: SimdLsmcBasisKind::Laguerre,
                basis_degree: 1,
                include_payoff_basis: false,
                ridge_lambda: 1e-4,
                use_itm_weighting: false,
                exercise_smoothing_eps: 0.0,
                ad_mode: LsmcAdMode::FrozenPolicyDanskin,
                generator: SimdPathGenerator::PhiloxAntithetic { seed: 99 },
                basis_scale: None,
            };
            let res_uf = try_price_simd_aad_basket_bermudan(&market_2d_underflow, &spec).unwrap();
            let res_ok = try_price_simd_aad_basket_bermudan(&market_2d_normal, &spec).unwrap();
            assert!(res_uf.price.is_finite() && res_uf.price > 0.0);
            assert!((res_uf.price - res_ok.price).abs() < 1e-12);
            assert!((res_uf.greeks.deltas[0] - res_ok.greeks.deltas[0]).abs() < 1e-12);
            assert_eq!(res_uf.greeks.deltas[1], 0.0);
            assert!(
                (res_uf.greeks.bucketed_vegas[0][0] - res_ok.greeks.bucketed_vegas[0][0]).abs()
                    < 1e-12
            );
            assert_eq!(res_uf.greeks.bucketed_vegas[0][1], 0.0);
            assert_eq!(res_uf.greeks.cegas[0], 0.0);
        }

        // Multi-step Bermudan GeometricCall with zero-weighted extreme-vol asset also remains finite.
        let market_2d_berm_uf = SimdMultiAssetMarket::flat(
            vec![100.0, 100.0],
            vec![0.25, 60.0],
            vec![0.02, 0.0],
            0.04,
            vec![vec![1.0, 0.2], vec![0.2, 1.0]],
            vec![0.5, 1.0],
        );
        let berm_geom_spec = SimdBasketBermudanSpec {
            payoff: SimdBasketPayoff::GeometricPut {
                weights: vec![1.0, 0.0],
                strike: 105.0,
            },
            n_training_paths: 64,
            n_eval_paths: 64,
            basis_kind: SimdLsmcBasisKind::Laguerre,
            basis_degree: 2,
            include_payoff_basis: false,
            ridge_lambda: 1e-4,
            use_itm_weighting: true,
            exercise_smoothing_eps: 1.0,
            ad_mode: LsmcAdMode::FullRegressionVjp,
            generator: SimdPathGenerator::PhiloxAntithetic { seed: 101 },
            basis_scale: None,
        };
        let berm_res =
            try_price_simd_aad_basket_bermudan(&market_2d_berm_uf, &berm_geom_spec).unwrap();
        assert!(berm_res.price.is_finite() && berm_res.price > 0.0);
        assert!(berm_res.greeks.deltas.iter().all(|x| x.is_finite()));
        assert!(
            berm_res
                .greeks
                .bucketed_vegas
                .iter()
                .flatten()
                .all(|x| x.is_finite())
        );

        // All-zero weights on GeometricCall treat empty product as 1.0 cleanly.
        let zero_w_spec = SimdBasketBermudanSpec {
            payoff: SimdBasketPayoff::GeometricCall {
                weights: vec![0.0, 0.0],
                strike: 0.5,
            },
            n_training_paths: 8,
            n_eval_paths: 16,
            basis_kind: SimdLsmcBasisKind::Laguerre,
            basis_degree: 1,
            include_payoff_basis: false,
            ridge_lambda: 1e-4,
            use_itm_weighting: false,
            exercise_smoothing_eps: 0.0,
            ad_mode: LsmcAdMode::FrozenPolicyDanskin,
            generator: SimdPathGenerator::PhiloxAntithetic { seed: 5 },
            basis_scale: None,
        };
        let zw_res =
            try_price_simd_aad_basket_bermudan(&market_2d_underflow, &zero_w_spec).unwrap();
        let expected_pv = 0.5 * (-0.04_f64).exp();
        assert!((zw_res.price - expected_pv).abs() < 1e-13);
        assert_eq!(zw_res.greeks.deltas, vec![0.0, 0.0]);

        let after = SimdTapeScope::with_active(|t| (t.tape_id, t.len(), t.mark()));
        assert_eq!(after, before);
        let grad = SimdTapeScope::gradient_from(y);
        for lane in 0..8 {
            assert!((grad.gradient(x0).to_array()[lane] - 4.0).abs() < 1e-13);
        }
        let _ = outer_guard.stop();
    }

    assert!(SimdTapeScope::try_with_active(|_| ()).is_none());
}

#[test]
fn tiny_nonzero_strike_keeps_the_contract_scale_in_simd_regression() {
    let mut market = sample_3d_term_market();
    let mut spec = SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::WorstOfPut { strike: 98. },
        n_training_paths: 256,
        n_eval_paths: 513,
        basis_kind: SimdLsmcBasisKind::Laguerre,
        basis_degree: 2,
        include_payoff_basis: true,
        ridge_lambda: 1e-4,
        use_itm_weighting: true,
        exercise_smoothing_eps: 0.,
        ad_mode: LsmcAdMode::FrozenPolicyDanskin,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 404 },
        basis_scale: None,
    };
    let expected = try_price_simd_aad_basket_bermudan(&market, &spec).unwrap();
    let unit = 2_f64.powi(-70);
    market.spots.iter_mut().for_each(|s| *s *= unit);
    spec.payoff = SimdBasketPayoff::WorstOfPut { strike: 98. * unit };
    for result in [
        try_price_simd_aad_basket_bermudan(&market, &spec).unwrap(),
        try_price_scalar_aad_basket_bermudan(&market, &spec).unwrap(),
    ] {
        assert!((result.price / unit - expected.price).abs() < 1e-11);
        assert_eq!(
            result.policy.state_scale * unit,
            expected.policy.state_scale
        );
        for (&d, &reference) in result.greeks.deltas.iter().zip(&expected.greeks.deltas) {
            assert!((d - reference).abs() < 1e-12);
        }
    }
}

#[test]
fn odd_n_antithetic_se_and_tiny_scale_spd_cholesky_regression() {
    use ql_mc::{
        BasketPayoffKind, CorrelationRootKind, LsmPolynomialKind, McAmericanBasketSpec,
        MultiAssetPathDriver, price_mc_american_basket,
    };
    // 1. Exact odd-n antithetic variance (n = 1, 2, 3, 5, 21) on a deep-ITM low-vol 1-step call
    //    where pair variance << raw variance so naive folding of pending_first severely overstates SE.
    let market_1d = SimdMultiAssetMarket::flat(
        vec![100.0],
        vec![0.05],
        vec![0.0],
        0.02,
        vec![vec![1.0]],
        vec![1.0],
    );
    let make_spec = |n_eval: usize| SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::WeightedCall {
            weights: vec![1.0],
            strike: 10.0,
        },
        n_training_paths: 4,
        n_eval_paths: n_eval,
        basis_kind: SimdLsmcBasisKind::Chebyshev,
        basis_degree: 1,
        include_payoff_basis: false,
        ridge_lambda: 1e-4,
        use_itm_weighting: false,
        exercise_smoothing_eps: 0.0,
        ad_mode: LsmcAdMode::FrozenPolicyDanskin,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 777 },
        basis_scale: None,
    };

    let n_max = 21usize;
    let mut raw_x = Vec::with_capacity(n_max);
    let rng = ql_mc::PhiloxRng::new(777 + 1_000_003);
    let mut reported = Vec::with_capacity(n_max);
    for n in 1..=n_max {
        let res = try_price_simd_aad_basket_bermudan(&market_1d, &make_spec(n)).unwrap();
        let scalar = price_mc_american_basket(&McAmericanBasketSpec {
            spots: market_1d.spots.clone(),
            vols: market_1d.vols[0].clone(),
            divs: market_1d.divs.clone(),
            rate: market_1d.rates[0],
            correlation: market_1d.correlation.clone(),
            strike: 10.0,
            expiry: 1.0,
            is_call: true,
            payoff_kind: BasketPayoffKind::EqualWeight,
            n_steps: 1,
            n_calibration_paths: 4,
            n_valuation_paths: n,
            basis_degree: 1,
            polynomial_kind: LsmPolynomialKind::Chebyshev,
            include_payoff_basis: false,
            correlation_root: CorrelationRootKind::Cholesky,
            driver: MultiAssetPathDriver::Philox { antithetic: true },
            seed: 777,
            compute_greeks: false,
        })
        .unwrap();
        assert!((scalar.price - res.price).abs() < 1e-12, "price at n={n}");
        assert!(
            (scalar.std_error - res.std_error).abs() < 1e-12,
            "SE at n={n}"
        );
        let z = rng.normal4(((n - 1) / 2) as u64, 0)[0] * if n % 2 == 1 { 1.0 } else { -1.0 };
        let spot = 100.0 * (0.02 - 0.5 * 0.05 * 0.05 + 0.05 * z).exp();
        raw_x.push((spot - 10.0).max(0.0) * (-0.02_f64).exp());
        assert!((res.price - raw_x.iter().sum::<f64>() / n as f64).abs() < 1e-12);
        reported.push((n, res.std_error));
    }

    let sample_var = |xs: &[f64]| -> f64 {
        let m = xs.iter().sum::<f64>() / (xs.len() as f64);
        xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / ((xs.len() - 1) as f64)
    };

    for &(n, se) in &reported {
        let k = n / 2;
        let expected_se = if n % 2 == 0 {
            if k >= 2 {
                let pairs: Vec<f64> = (0..k)
                    .map(|j| 0.5 * (raw_x[2 * j] + raw_x[2 * j + 1]))
                    .collect();
                (sample_var(&pairs) / (k as f64)).sqrt()
            } else {
                0.0
            }
        } else if k >= 2 {
            let pairs: Vec<f64> = (0..k)
                .map(|j| 0.5 * (raw_x[2 * j] + raw_x[2 * j + 1]))
                .collect();
            let var_pair = sample_var(&pairs);
            let s_d: f64 = (0..k)
                .map(|j| (0.5 * (raw_x[2 * j] - raw_x[2 * j + 1])).powi(2))
                .sum();
            let var_raw_unbiased = var_pair + s_d / (k as f64);
            ((4.0 * (k as f64) * var_pair + var_raw_unbiased) / ((n * n) as f64)).sqrt()
        } else if k == 1 {
            let y1 = 0.5 * (raw_x[0] + raw_x[1]);
            let d1_sq = (0.5 * (raw_x[0] - raw_x[1])).powi(2);
            let diff_sq = (y1 - raw_x[2]).powi(2);
            ((2.5 * diff_sq - 1.5 * d1_sq).max(0.5 * (diff_sq + d1_sq)) / 9.0).sqrt()
        } else {
            0.0
        };
        assert!(
            (se - expected_se).abs() <= 1e-11 * expected_se.max(1.0),
            "odd/even antithetic SE mismatch at n={n}: got {se:.12e}, expected {expected_se:.12e}"
        );
    }

    // Confirm at n=21 that exact SE is well below the old folded-pending_first SE.
    let pairs_10: Vec<f64> = (0..10)
        .map(|j| 0.5 * (raw_x[2 * j] + raw_x[2 * j + 1]))
        .collect();
    let mut folded = pairs_10.clone();
    folded.push(raw_x[20]);
    let old_folded_se = (sample_var(&folded) / (folded.len() as f64)).sqrt();
    let exact_se_21 = reported[20].1;
    assert!(
        exact_se_21 < 0.75 * old_folded_se,
        "expected exact odd-n SE ({exact_se_21:.6e}) to avoid folded-remainder inflation ({old_folded_se:.6e})"
    );

    // 1b. 2,000-seed empirical SD vs RMS reported SE at n = 3 and n = 5 on BOTH odd-in-Z (1D
    //     deep-ITM low-vol call) and even-in-Z (2D corr = -0.999999 basket call) payoffs.
    let n_seeds = 2_000usize;
    let odd_market = SimdMultiAssetMarket::flat(
        vec![100.0],
        vec![0.02],
        vec![0.0],
        0.02,
        vec![vec![1.0]],
        vec![1.0],
    );
    let even_market = SimdMultiAssetMarket::flat(
        vec![100.0, 100.0],
        vec![0.25, 0.25],
        vec![0.0, 0.0],
        0.02,
        vec![vec![1.0, -0.999_999], vec![-0.999_999, 1.0]],
        vec![1.0],
    );
    for &(label, is_even, n_eval, lo_ratio, hi_ratio) in &[
        // For n=3 odd-in-Z (sigma_pair ~ 0), E[max(2.5*Z3^2 - 1.5*Z1^2, 0.5*(Z3^2 + Z1^2))]
        // = 1 + 4/pi => exact theoretical RMS SE / empirical SD = sqrt(1 + 4/pi) ~ 1.5077.
        ("odd-in-Z n=3", false, 3usize, 1.40, 1.62),
        ("odd-in-Z n=5", false, 5usize, 0.92, 1.08),
        ("even-in-Z n=3", true, 3usize, 0.92, 1.08),
        ("even-in-Z n=5", true, 5usize, 0.92, 1.08),
    ] {
        let mut prices = Vec::with_capacity(n_seeds);
        let mut se_sq_sum = 0.0_f64;
        for s in 0..n_seeds {
            let (mkt, payoff) = if is_even {
                (
                    &even_market,
                    SimdBasketPayoff::WeightedCall {
                        weights: vec![0.5, 0.5],
                        strike: 90.0,
                    },
                )
            } else {
                (
                    &odd_market,
                    SimdBasketPayoff::WeightedCall {
                        weights: vec![1.0],
                        strike: 20.0,
                    },
                )
            };
            let spec = SimdBasketBermudanSpec {
                payoff,
                n_training_paths: 4,
                n_eval_paths: n_eval,
                basis_kind: SimdLsmcBasisKind::Chebyshev,
                basis_degree: 1,
                include_payoff_basis: false,
                ridge_lambda: 1e-4,
                use_itm_weighting: false,
                exercise_smoothing_eps: 0.0,
                ad_mode: LsmcAdMode::FrozenPolicyDanskin,
                generator: SimdPathGenerator::PhiloxAntithetic {
                    seed: 10_000 + s as u64,
                },
                basis_scale: None,
            };
            let res = try_price_simd_aad_basket_bermudan(mkt, &spec).unwrap();
            prices.push(res.price);
            se_sq_sum += res.std_error * res.std_error;
        }
        let emp_sd = sample_var(&prices).sqrt();
        let rms_se = (se_sq_sum / (n_seeds as f64)).sqrt();
        let ratio = rms_se / emp_sd;
        assert!(
            ratio >= lo_ratio && ratio <= hi_ratio,
            "{label}: RMS SE / empirical SD = {ratio:.4} outside [{lo_ratio}, {hi_ratio}] (rms_se={rms_se:.6}, emp_sd={emp_sd:.6})"
        );
    }

    // 2. Tiny-scale SPD normal matrix (diag = ridge_lambda = 1e-24 and f64::MIN_POSITIVE) succeeds.
    let market_2step = SimdMultiAssetMarket::flat(
        vec![100.0],
        vec![0.20],
        vec![0.0],
        0.03,
        vec![vec![1.0]],
        vec![0.5, 1.0],
    );
    for ridge_lambda in [1e-24, f64::MIN_POSITIVE] {
        let tiny_ridge_spec = SimdBasketBermudanSpec {
            // Deep-OTM strike ensures 0 ITM rows at step 0, leaving normal matrix = ridge_lambda * I.
            payoff: SimdBasketPayoff::WeightedCall {
                weights: vec![1.0],
                strike: 1.0e6,
            },
            n_training_paths: 32,
            n_eval_paths: 32,
            basis_kind: SimdLsmcBasisKind::Chebyshev,
            basis_degree: 2,
            include_payoff_basis: false,
            ridge_lambda,
            use_itm_weighting: true,
            exercise_smoothing_eps: 0.0,
            ad_mode: LsmcAdMode::FrozenPolicyDanskin,
            generator: SimdPathGenerator::PhiloxAntithetic { seed: 42 },
            basis_scale: None,
        };
        let simd_tiny =
            try_price_simd_aad_basket_bermudan(&market_2step, &tiny_ridge_spec).unwrap();
        let scalar_tiny =
            try_price_scalar_aad_basket_bermudan(&market_2step, &tiny_ridge_spec).unwrap();
        assert_eq!(simd_tiny.price, 0.0);
        assert_eq!(scalar_tiny.price, 0.0);
        assert!(simd_tiny.std_error.is_finite());
    }
}

#[test]
fn weighted_legs_retain_cancelled_cash_and_its_risks() {
    let m = SimdMultiAssetMarket::flat(
        vec![1.; 3],
        vec![1e-40; 3],
        vec![0.; 3],
        0.,
        vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]],
        vec![1.],
    );
    let weights = vec![1e20, 1., -1e20];
    let b = SimdBasketBermudanSpec {
        payoff: SimdBasketPayoff::WeightedCall {
            weights: weights.clone(),
            strike: 0.5,
        },
        n_training_paths: 9,
        n_eval_paths: 11,
        basis_kind: SimdLsmcBasisKind::Chebyshev,
        basis_degree: 1,
        include_payoff_basis: false,
        ridge_lambda: 1e-4,
        use_itm_weighting: false,
        exercise_smoothing_eps: 0.,
        ad_mode: LsmcAdMode::FrozenPolicyDanskin,
        generator: SimdPathGenerator::PhiloxAntithetic { seed: 777 },
        basis_scale: None,
    };
    for price in [
        try_price_simd_aad_basket_bermudan,
        try_price_scalar_aad_basket_bermudan,
    ] {
        for (payoff, sign, rho) in [
            (b.payoff.clone(), 1., 0.5),
            (
                SimdBasketPayoff::SpreadPut {
                    weights: weights.clone(),
                    strike: 1.5,
                },
                -1.,
                -1.5,
            ),
        ] {
            let result = price(
                &m,
                &SimdBasketBermudanSpec {
                    payoff,
                    ..b.clone()
                },
            )
            .unwrap();
            assert_eq!(result.price, 0.5);
            assert_eq!(result.std_error, 0.);
            for (&d, &w) in result.greeks.deltas.iter().zip(&weights) {
                assert!((d / w - sign).abs() < 1e-14);
            }
            assert!(
                (result.greeks.total_rho - rho).abs() < 1e-14,
                "{:?}",
                result.greeks
            );
        }
        let market = SimdMultiAssetMarket::flat(
            vec![1e300],
            vec![1e-40],
            vec![750.],
            0.,
            vec![vec![1.]],
            vec![1.],
        );
        let spec = SimdBasketBermudanSpec {
            payoff: SimdBasketPayoff::WeightedCall {
                weights: vec![1.],
                strike: 0.,
            },
            ..b.clone()
        };
        let forward = price(&market, &spec).unwrap();
        let half = (-375_f64).exp();
        let expected = 1e300 * half * half;
        assert!((forward.price / expected - 1.).abs() < 1e-14);
        assert!((forward.greeks.dividend_sensitivities[0] / expected + 1.).abs() < 1e-14);
        assert!((forward.greeks.total_rho / expected).abs() < 1e-14);
    }

    let spec = SimdAutocallableSpec {
        notional: 1.,
        initial_fixings: vec![1.; 3],
        underlying: AutocallUnderlyingKind::Weighted(weights.clone()),
        payoff: AutocallPayoffKind::StepDownAutocall {
            autocall_barriers: vec![1.],
            call_coupons: vec![0.2],
            maturity_coupon: 0.,
        },
        knock_in: None,
        barrier_smoothing_eps: 0.5,
        n_paths: b.n_eval_paths,
        generator: b.generator,
    };
    for price in [
        try_price_simd_aad_autocallable,
        try_price_scalar_aad_autocallable,
    ] {
        let v = price(&m, &spec).unwrap();
        assert!((v.price - 1.1).abs() < 1e-14);
        assert_eq!(v.autocall_probability, 0.5);
        for (&d, &w) in v.greeks.deltas.iter().zip(&weights) {
            assert!((d / w - 0.375).abs() < 1e-14);
        }
        assert!((v.greeks.total_rho + 0.725).abs() < 1e-14);
    }
}

#[test]
fn tiny_hermite_tails_preserve_redemption_and_its_spot_sensitivity() {
    for price in [
        try_price_simd_aad_autocallable,
        try_price_scalar_aad_autocallable,
    ] {
        for k in [16, 20, 26, 34] {
            let h = 2_f64.powi(-k);
            let tail = h.powi(3) * (10. - 15. * h + 6. * h * h);
            let slope = 30. * h * h * (1. - h).powi(2);
            for sign in [-1., 1.] {
                // Near each endpoint of [0.5, 1.5], isolate the smaller leg.
                let s = 1. + sign * (0.5 - h);
                let market = SimdMultiAssetMarket::flat(
                    vec![s],
                    vec![1e-40],
                    vec![0.],
                    0.,
                    vec![vec![1.]],
                    vec![1.],
                );
                let spec = SimdAutocallableSpec {
                    notional: 1.,
                    initial_fixings: vec![1.],
                    underlying: AutocallUnderlyingKind::WorstOf,
                    payoff: AutocallPayoffKind::StepDownAutocall {
                        autocall_barriers: vec![1.],
                        call_coupons: vec![if sign > 0. { -1. } else { 0. }],
                        maturity_coupon: if sign > 0. { 0. } else { -1. },
                    },
                    knock_in: None,
                    barrier_smoothing_eps: 0.5,
                    n_paths: 11,
                    generator: SimdPathGenerator::PhiloxAntithetic { seed: 777 },
                };
                let v = price(&market, &spec).unwrap();
                assert!((v.price / tail - 1.).abs() < 1e-13, "{k} {sign} {v:?}");
                assert!((v.greeks.deltas[0] / slope + sign).abs() < 1e-13);
                assert!((0. ..=1.).contains(&v.autocall_probability));
                if sign < 0. {
                    assert!((v.autocall_probability / tail - 1.).abs() < 1e-13);
                }
            }
        }
    }
}

#[test]
fn same_observation_autocall_triggers_partition_one_performance() {
    let market = SimdMultiAssetMarket::flat(
        vec![100.5],
        vec![0.01],
        vec![0.],
        0.,
        vec![vec![1.]],
        vec![0.25, 0.5],
    );
    let inf = f64::INFINITY;
    for price in [
        try_price_simd_aad_autocallable,
        try_price_scalar_aad_autocallable,
    ] {
        let eval = |payoff, knock_in| {
            price(
                &market,
                &SimdAutocallableSpec {
                    notional: 100.,
                    initial_fixings: vec![100.],
                    underlying: AutocallUnderlyingKind::WorstOf,
                    payoff,
                    knock_in,
                    barrier_smoothing_eps: 0.03,
                    n_paths: 43,
                    generator: SimdPathGenerator::PhiloxAntithetic { seed: 42 },
                },
            )
            .unwrap()
        };
        let plain = |level, early, maturity| {
            eval(
                AutocallPayoffKind::StepDownAutocall {
                    autocall_barriers: vec![level, inf],
                    call_coupons: vec![early, 0.],
                    maturity_coupon: maturity,
                },
                None,
            )
        };
        // A locked-out date cannot generate a cash amount.
        assert_eq!(plain(inf, f64::MAX, 0.).price, 100.);
        // Equal levels leave no lizard-only interval. With the same coupon,
        // two terminating levels reduce to a single call at the lower level.
        for (level, terminates) in [(1., false), (1., true), (0.99, true)] {
            let liz = eval(
                AutocallPayoffKind::Lizard {
                    autocall_barriers: vec![1., inf],
                    call_coupons: vec![0.1, 0.],
                    lizard_barrier: level,
                    lizard_coupon: 0.1,
                    lizard_end_index: 0,
                    lizard_terminates: terminates,
                },
                None,
            );
            let one = plain(level, 0.1, 0.);
            assert!(
                (liz.price - one.price).abs() < 1e-12,
                "{} vs {}",
                liz.price,
                one.price
            );
            assert!((liz.autocall_probability - one.autocall_probability).abs() < 1e-12);
            assert!((liz.greeks.deltas[0] - one.greeks.deltas[0]).abs() < 1e-12);
        }
        // Every survivor missed the first coupon and collects both at maturity.
        let phoenix = eval(
            AutocallPayoffKind::PhoenixMemory {
                autocall_barriers: vec![1., inf],
                coupon_barriers: vec![1., -inf],
                coupon_rate: 0.04,
            },
            None,
        );
        let one = plain(1., 0.04, 0.08);
        assert!((phoenix.price - one.price).abs() < 1e-12);
        assert!((phoenix.greeks.deltas[0] - one.greeks.deltas[0]).abs() < 1e-12);

        // A terminal call or knock-in is certain. No maturity bonus is possible.
        for monitor_all_dates in [true, false] {
            let v = eval(
                AutocallPayoffKind::StepDownAutocall {
                    autocall_barriers: vec![inf, 1.],
                    call_coupons: vec![0.; 2],
                    maturity_coupon: 0.10,
                },
                Some(KnockInPutSpec {
                    barrier: 1.,
                    put_strike: 0.,
                    floor: 0.,
                    monitor_all_dates,
                }),
            );
            assert!((v.autocall_probability + v.knock_in_probability - 1.).abs() < 1e-12);
            assert!((v.price - 100.).abs() < 1e-12);
            assert!(v.greeks.deltas[0].abs() < 1e-12);
        }
    }
}
