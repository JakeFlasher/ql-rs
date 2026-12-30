use ql_ad::{Dual, Real, TapeScope, TapeVar};
use ql_mc::{
    BasketPayoffKind, BridgeOrdering, CorrelationRootKind, LsmPolynomialKind,
    McAmericanBasketAdSpec, McAmericanBasketSpec, MultiAssetMcError, MultiAssetPathDriver,
    PagodaOptionSpec, SobolFamily, calibrate_mc_american_basket_policy, enumerate_multi_indices,
    price_mc_american_basket, price_mc_american_basket_ad, price_mc_american_basket_with_policy,
    price_mc_pagoda_option,
};
use ql_vol::black_scholes_price;

#[test]
fn pagoda_option_matches_cpp_quantlib_cached_value_and_normalized_bounds() {
    // Exact QuantLib `test-suite/pagodaoption.cpp` cached benchmark:
    // storedValue = 0.01221094 (tolerance = 1.0e-8), C++ exact = 0.012210937103365054
    let corr = vec![
        vec![1.0, 0.5, 0.3, 0.1],
        vec![0.5, 1.0, 0.2, 0.4],
        vec![0.3, 0.2, 1.0, 0.6],
        vec![0.1, 0.4, 0.6, 1.0],
    ];
    let spec_ql = PagodaOptionSpec::quantlib(
        vec![0.15, 0.20, 0.35, 0.30],
        vec![0.30, 0.35, 0.25, 0.20],
        vec![0.01, 0.05, 0.04, 0.03],
        0.05,
        corr.clone(),
        vec![0.25, 0.50, 0.75, 1.00],
        0.20,
        0.62,
        1023,
        86421,
    );
    let res_ql = price_mc_pagoda_option(&spec_ql).unwrap();
    assert!(
        (res_ql.price - 0.012_210_94).abs() < 1e-8,
        "Pagoda NPV {} differed from QuantLib cached 0.01221094",
        res_ql.price
    );
    assert!((res_ql.price - 0.012_210_937_103_365_054).abs() < 1e-12);
    assert!((res_ql.std_error - 0.000_551_463_783_321_781_7).abs() < 1e-12);

    // Normalized roofed/floored performance option: roof * max(min(sum w_i r_{i,t}, 1), floor)
    let mut spec_norm = PagodaOptionSpec::normalized(
        vec![100.0, 100.0, 100.0, 100.0],
        vec![0.25, 0.25, 0.20, 0.20],
        vec![0.02, 0.02, 0.02, 0.02],
        0.04,
        corr,
        vec![0.25, 0.50, 0.75, 1.00],
        vec![0.25, 0.25, 0.25, 0.25],
        10.0,
        -0.10,
        4_096,
        1234,
    );
    let res_philox = price_mc_pagoda_option(&spec_norm).unwrap();
    let df = (-0.04_f64).exp();
    assert!(res_philox.price >= df * 10.0 * (-0.10) - 1e-12);
    assert!(res_philox.price <= df * 10.0 * 1.0 + 1e-12);

    // Both statistics scale linearly even when squaring a path value would overflow or underflow.
    for n_paths in [3, 5, 6] {
        let mut scaled = PagodaOptionSpec {
            n_paths,
            ..spec_norm.clone()
        };
        let base = price_mc_pagoda_option(&scaled).unwrap();
        assert!(base.std_error > 0.0);
        for scale in [2.0_f64.powi(600), 2.0_f64.powi(-600)] {
            scaled.payoff_style = ql_mc::PagodaPayoffStyle::NormalizedRoofFloor {
                roof: scale * 10.0,
                floor: -0.10,
            };
            let result = price_mc_pagoda_option(&scaled).unwrap();
            assert_eq!(result.price / scale, base.price);
            assert_eq!(result.std_error / scale, base.std_error);
        }
    }

    spec_norm.driver = MultiAssetPathDriver::SobolBridge {
        family: SobolFamily::JoeKuoD6,
        direction_seed: 0,
        ordering: BridgeOrdering::Steps,
    };
    let res_sobol = price_mc_pagoda_option(&spec_norm).unwrap();
    assert!(
        (res_philox.price - res_sobol.price).abs() < 4.0 * res_philox.std_error + 0.03,
        "Philox {} vs Sobol {}",
        res_philox.price,
        res_sobol.price
    );
}

#[test]
fn checked_pagoda_preserves_perfect_and_near_perfect_return_contrasts() {
    let mut spec = PagodaOptionSpec::quantlib(
        vec![100.; 3],
        vec![0.2; 3],
        vec![0.; 3],
        0.,
        vec![],
        vec![1.],
        1e9,
        1.,
        4096,
        23,
    );
    let price = |s: &mut PagodaOptionSpec, i: usize, j: usize, k: usize, rho: f64, loading: f64| {
        let mut matrix = vec![vec![0.5; 3]; 3];
        for (u, row) in matrix.iter_mut().enumerate() {
            row[u] = 1.;
        }
        matrix[i][j] = rho;
        matrix[j][i] = rho;
        matrix[i][k] = loading;
        matrix[k][i] = loading;
        let mut weights = vec![0.; 3];
        weights[i] = 1e8;
        weights[j] = -1e8;
        s.weights = Some(weights);
        s.correlation = matrix;
        price_mc_pagoda_option(s)
    };
    for root in [CorrelationRootKind::Spectral, CorrelationRootKind::Cholesky] {
        spec.correlation_root = root;
        for (i, j, k) in [
            (0, 1, 2),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
        ] {
            for sign in [1., -1.] {
                assert!(matches!(
                    price(&mut spec, i, j, k, sign, sign * 0.500_000_1),
                    Err(MultiAssetMcError::InvalidCorrelation(_))
                ));
                assert!(matches!(
                    price(&mut spec, i, j, k, sign * 1_f64.next_up(), sign * 0.5),
                    Err(MultiAssetMcError::InvalidCorrelation(_))
                ));
            }
            let exact = price(&mut spec, i, j, k, 1., 0.5).unwrap();
            assert_eq!((exact.price, exact.std_error), (0., 0.));
        }
        // Zero rates, identical single-period marginals and a floor at
        // zero give an exchange option. At this tiny spread volatility
        // Margrabe's price agrees with its linear term to rounding.
        let rho = 1_f64.next_down();
        let tiny = price(&mut spec, 1, 2, 0, rho, 0.5).unwrap();
        let expected = 1e8 * 0.2 * ((1. - rho) / std::f64::consts::PI).sqrt();
        assert!((tiny.price - expected).abs() < 5. * tiny.std_error);
    }
}

#[test]
fn pagoda_preserves_tiny_returns_and_does_not_cap_invalid_performance() {
    let mut spec = PagodaOptionSpec::normalized(
        vec![100.],
        vec![0.],
        vec![-1e-16],
        0.,
        vec![vec![1.]],
        vec![1.],
        vec![1e16],
        10.,
        0.,
        2,
        1,
    );
    assert_eq!(price_mc_pagoda_option(&spec).unwrap().price, 10.);
    spec.divs[0] = -1000.;
    assert!(price_mc_pagoda_option(&spec).is_err());
    spec.weights = Some(vec![0.]);
    assert_eq!(price_mc_pagoda_option(&spec).unwrap().price, 0.);
}

#[test]
fn mc_american_basket_benchmarks_and_payoff_families() {
    // 1. 1D American put benchmark from QuantLib `basketoption.cpp` (`21.6059`)
    let put_1d = McAmericanBasketSpec {
        spots: vec![80.0],
        vols: vec![0.40],
        divs: vec![0.0],
        rate: 0.06,
        correlation: vec![vec![1.0]],
        strike: 100.0,
        expiry: 0.5,
        is_call: false,
        payoff_kind: BasketPayoffKind::EqualWeight,
        n_steps: 52,
        n_calibration_paths: 6_000,
        n_valuation_paths: 24_000,
        basis_degree: 3,
        polynomial_kind: LsmPolynomialKind::Monomial,
        include_payoff_basis: true,
        correlation_root: CorrelationRootKind::Cholesky,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 42,
        compute_greeks: false,
    };
    let res_1d = price_mc_american_basket(&put_1d).unwrap();
    assert!(
        (res_1d.price - 21.6059).abs() < 0.25,
        "1D American put got {}, expected ~21.6059",
        res_1d.price
    );

    // Non-dividend-paying 1D American call equals Black-Scholes European call
    let call_1d = McAmericanBasketSpec {
        spots: vec![100.0],
        strike: 100.0,
        is_call: true,
        ..put_1d.clone()
    };
    let res_call = price_mc_american_basket(&call_1d).unwrap();
    let bs_call = black_scholes_price(100.0, 100.0, 0.40, 0.5, 0.06, 0.0, true);
    assert!((res_call.price - bs_call).abs() < 0.25);

    // 2. Broadie-Detemple (1996) 2D symmetric 9-date Bermudan max-call benchmarks:
    // S0 = 90 -> 8.075, S0 = 100 -> 13.902, S0 = 110 -> 21.345
    for (s0, bd_ref) in [(90.0, 8.075), (100.0, 13.902), (110.0, 21.345)] {
        let spec_bd = McAmericanBasketSpec {
            spots: vec![s0, s0],
            vols: vec![0.20, 0.20],
            divs: vec![0.10, 0.10],
            rate: 0.05,
            correlation: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            strike: 100.0,
            expiry: 3.0,
            is_call: true,
            payoff_kind: BasketPayoffKind::MaxOf,
            n_steps: 9,
            n_calibration_paths: 8_192,
            n_valuation_paths: 16_384,
            basis_degree: 3,
            polynomial_kind: LsmPolynomialKind::Monomial,
            include_payoff_basis: true,
            correlation_root: CorrelationRootKind::Cholesky,
            driver: MultiAssetPathDriver::SobolBridge {
                family: SobolFamily::JoeKuoD6,
                direction_seed: 0,
                ordering: BridgeOrdering::Steps,
            },
            seed: 101,
            compute_greeks: false,
        };
        let res_bd = price_mc_american_basket(&spec_bd).unwrap();
        assert!(
            (res_bd.price - bd_ref).abs() < 0.20,
            "Broadie-Detemple S0={s0}: got {}, expected {bd_ref}",
            res_bd.price
        );
    }

    // 3. Tavella 3D correlated American max-call (`basketoption.cpp`: 18.082)
    let spec_tavella = McAmericanBasketSpec {
        spots: vec![100.0, 100.0, 100.0],
        vols: vec![0.20, 0.20, 0.20],
        divs: vec![0.10, 0.10, 0.10],
        rate: 0.05,
        correlation: vec![
            vec![1.0, -0.25, 0.25],
            vec![-0.25, 1.0, 0.30],
            vec![0.25, 0.30, 1.0],
        ],
        strike: 100.0,
        expiry: 3.0,
        is_call: true,
        payoff_kind: BasketPayoffKind::MaxOf,
        n_steps: 20,
        n_calibration_paths: 8_000,
        n_valuation_paths: 24_000,
        basis_degree: 3,
        polynomial_kind: LsmPolynomialKind::Monomial,
        include_payoff_basis: true,
        correlation_root: CorrelationRootKind::Spectral,
        driver: MultiAssetPathDriver::Mt19937 { antithetic: true },
        seed: 77,
        compute_greeks: false,
    };
    let res_tavella = price_mc_american_basket(&spec_tavella).unwrap();
    assert!(
        (res_tavella.price - 18.082).abs() < 0.35,
        "Tavella 3D max-call got {}, expected ~18.082",
        res_tavella.price
    );

    // 4. Correlated 2D Weighted Basket Put, Spread Call, and Min-of Put dominate European exercise
    let base_2d = McAmericanBasketSpec {
        spots: vec![100.0, 95.0],
        vols: vec![0.25, 0.30],
        divs: vec![0.04, 0.01],
        rate: 0.05,
        correlation: vec![vec![1.0, 0.5], vec![0.5, 1.0]],
        strike: 100.0,
        expiry: 1.0,
        is_call: false,
        payoff_kind: BasketPayoffKind::Weighted(vec![0.6, 0.4]),
        n_steps: 24,
        n_calibration_paths: 6_000,
        n_valuation_paths: 16_000,
        basis_degree: 3,
        polynomial_kind: LsmPolynomialKind::Laguerre,
        include_payoff_basis: true,
        correlation_root: CorrelationRootKind::Cholesky,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 2026,
        compute_greeks: false,
    };
    let am_weighted_put = price_mc_american_basket(&base_2d).unwrap();
    let eu_weighted_put = price_mc_american_basket(&McAmericanBasketSpec {
        n_steps: 1,
        ..base_2d.clone()
    })
    .unwrap();
    assert!(am_weighted_put.price > eu_weighted_put.price);

    let spread_call = price_mc_american_basket(&McAmericanBasketSpec {
        spots: vec![110.0, 95.0],
        divs: vec![0.08, 0.01],
        strike: 5.0,
        is_call: true,
        payoff_kind: BasketPayoffKind::Spread,
        polynomial_kind: LsmPolynomialKind::Monomial,
        ..base_2d.clone()
    })
    .unwrap();
    assert!(spread_call.price >= 10.0); // >= immediate intrinsic (110 - 95 - 5 = 10)

    // Degenerate correlation rho = 1.0: 2D equal-weight basket put equals 1D American put
    let rho1_2d = price_mc_american_basket(&McAmericanBasketSpec {
        spots: vec![80.0, 80.0],
        vols: vec![0.40, 0.40],
        divs: vec![0.0, 0.0],
        rate: 0.06,
        correlation: vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        strike: 100.0,
        expiry: 0.5,
        is_call: false,
        payoff_kind: BasketPayoffKind::EqualWeight,
        n_steps: 52,
        n_calibration_paths: 6_000,
        n_valuation_paths: 24_000,
        basis_degree: 3,
        polynomial_kind: LsmPolynomialKind::Monomial,
        include_payoff_basis: true,
        correlation_root: CorrelationRootKind::Cholesky,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 42,
        compute_greeks: false,
    })
    .unwrap();
    assert!((rho1_2d.price - res_1d.price).abs() < 0.25);

    let min_put = price_mc_american_basket(&McAmericanBasketSpec {
        spots: vec![100.0, 100.0],
        divs: vec![0.0, 0.0],
        strike: 105.0,
        is_call: false,
        payoff_kind: BasketPayoffKind::MinOf,
        polynomial_kind: LsmPolynomialKind::Chebyshev,
        ..base_2d
    })
    .unwrap();
    assert!(min_put.price > 10.0);
}

#[test]
fn out_of_sample_valuation_prevents_foresight_bias_and_remains_lower_bound() {
    // High-dimensional basis (degree 5 in 3D => 56 basis functions) on a small calibration set
    // (180 paths) induces severe upward in-sample overfitting (foresight bias).
    // Stage-2 out-of-sample valuation must remain a valid lower bound below the true ~18.082 value!
    let overfit_spec = McAmericanBasketSpec {
        spots: vec![100.0, 100.0, 100.0],
        vols: vec![0.20, 0.20, 0.20],
        divs: vec![0.10, 0.10, 0.10],
        rate: 0.05,
        correlation: vec![
            vec![1.0, -0.25, 0.25],
            vec![-0.25, 1.0, 0.30],
            vec![0.25, 0.30, 1.0],
        ],
        strike: 100.0,
        expiry: 3.0,
        is_call: true,
        payoff_kind: BasketPayoffKind::MaxOf,
        n_steps: 15,
        n_calibration_paths: 180,
        n_valuation_paths: 30_000,
        basis_degree: 5,
        polynomial_kind: LsmPolynomialKind::Monomial,
        include_payoff_basis: true,
        correlation_root: CorrelationRootKind::Cholesky,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 31415,
        compute_greeks: false,
    };
    let res = price_mc_american_basket(&overfit_spec).unwrap();
    assert!(
        res.in_sample_price > 18.3,
        "expected overfitted in-sample upward bias, got {}",
        res.in_sample_price
    );
    assert!(
        res.price < res.in_sample_price - 0.5,
        "out-of-sample {} must eliminate in-sample foresight bias {}",
        res.price,
        res.in_sample_price
    );
    assert!(
        res.price <= 18.082 + 3.0 * res.std_error,
        "out-of-sample {} exceeded true Snell envelope upper bound",
        res.price
    );
}

#[test]
fn pathwise_frozen_policy_dual_ad_deltas_and_vegas_match_finite_differences() {
    // Part A: 1D American Put Dual AD vs high-resolution 1D finite-difference PDE reference
    let pde = ql_instruments::Fd1dBlackScholesEngine::new(240, 240);
    let pde_mid = pde.price_american_ad(
        100.0,
        100.0,
        1.0,
        0.25,
        0.05,
        ql_instruments::OptionType::Put,
    );
    let pde_delta = (pde.price_american_ad(
        100.05,
        100.0,
        1.0,
        0.25,
        0.05,
        ql_instruments::OptionType::Put,
    ) - pde.price_american_ad(
        99.95,
        100.0,
        1.0,
        0.25,
        0.05,
        ql_instruments::OptionType::Put,
    )) / 0.10;
    let pde_vega = (pde.price_american_ad(
        100.0,
        100.0,
        1.0,
        0.2505,
        0.05,
        ql_instruments::OptionType::Put,
    ) - pde.price_american_ad(
        100.0,
        100.0,
        1.0,
        0.2495,
        0.05,
        ql_instruments::OptionType::Put,
    )) / 0.001;

    let spec_1d = McAmericanBasketSpec {
        spots: vec![100.0],
        vols: vec![0.25],
        divs: vec![0.0],
        rate: 0.05,
        correlation: vec![vec![1.0]],
        strike: 100.0,
        expiry: 1.0,
        is_call: false,
        payoff_kind: BasketPayoffKind::EqualWeight,
        n_steps: 40,
        n_calibration_paths: 8_192,
        n_valuation_paths: 16_384,
        basis_degree: 3,
        polynomial_kind: LsmPolynomialKind::Monomial,
        include_payoff_basis: true,
        correlation_root: CorrelationRootKind::Cholesky,
        driver: MultiAssetPathDriver::SobolBridge {
            family: SobolFamily::JoeKuoD6,
            direction_seed: 0,
            ordering: BridgeOrdering::Steps,
        },
        seed: 77,
        compute_greeks: true,
    };
    let res_1d = price_mc_american_basket(&spec_1d).unwrap();
    assert!((res_1d.price - pde_mid).abs() < 0.08);
    assert!((res_1d.deltas[0] - pde_delta).abs() < 0.015);
    assert!((res_1d.vegas[0] - pde_vega).abs() < 0.8);

    // Part B: 2D Basket, MaxOf, MinOf, and Spread options — Dual<5> consistency & CRN FD
    let cases = [
        (
            "WeightedBasketPut",
            BasketPayoffKind::Weighted(vec![0.55, 0.45]),
            false,
            vec![98.0, 102.0],
            vec![0.22, 0.26],
            100.0,
            vec![0.02, 0.03],
        ),
        (
            "MaxOfCall",
            BasketPayoffKind::MaxOf,
            true,
            vec![100.0, 100.0],
            vec![0.22, 0.22],
            100.0,
            vec![0.10, 0.10],
        ),
        (
            "MinOfPut",
            BasketPayoffKind::MinOf,
            false,
            vec![100.0, 103.0],
            vec![0.22, 0.26],
            100.0,
            vec![0.01, 0.01],
        ),
        (
            "SpreadCall",
            BasketPayoffKind::Spread,
            true,
            vec![108.0, 96.0],
            vec![0.22, 0.26],
            10.0,
            vec![0.05, 0.02],
        ),
    ];

    for (label, payoff_kind, is_call, spots, vols, strike, divs) in cases {
        let spec = McAmericanBasketSpec {
            spots: spots.clone(),
            vols: vols.clone(),
            divs: divs.clone(),
            rate: 0.05,
            correlation: vec![vec![1.0, 0.35], vec![0.35, 1.0]],
            strike,
            expiry: 1.0,
            is_call,
            payoff_kind: payoff_kind.clone(),
            n_steps: 16,
            n_calibration_paths: 6_000,
            n_valuation_paths: 20_000,
            basis_degree: 3,
            polynomial_kind: LsmPolynomialKind::Monomial,
            include_payoff_basis: true,
            correlation_root: CorrelationRootKind::Cholesky,
            driver: MultiAssetPathDriver::Philox { antithetic: true },
            seed: 9001,
            compute_greeks: true,
        };

        let res = price_mc_american_basket(&spec).unwrap();
        let policy = calibrate_mc_american_basket_policy(&spec).unwrap();

        // Direct generic `Dual<5>` evaluation on (S0, S1, sigma0, sigma1, r)
        let ad_spec = McAmericanBasketAdSpec::<Dual<5>> {
            spots: vec![Dual::variable(spots[0], 0), Dual::variable(spots[1], 1)],
            vols: vec![Dual::variable(vols[0], 2), Dual::variable(vols[1], 3)],
            divs: divs.iter().map(|&q| Dual::from_value(q)).collect(),
            rate: Dual::variable(0.05, 4),
            strike: Dual::from_value(strike),
            expiry: Dual::from_value(1.0),
            correlation: spec.correlation.clone(),
            correlation_root: spec.correlation_root,
            is_call,
            payoff_kind: payoff_kind.clone(),
            n_steps: spec.n_steps,
            n_valuation_paths: spec.n_valuation_paths,
            driver: spec.driver,
            valuation_seed: spec.seed.wrapping_add(1_000_003),
            qmc_skip_paths: spec.n_calibration_paths as u32,
        };
        let dual_val = price_mc_american_basket_ad(&ad_spec, &policy).unwrap();
        assert!((dual_val.val - res.price).abs() < 1e-12, "{label} primal");
        assert!((dual_val.d[0] - res.deltas[0]).abs() < 1e-12);
        assert!((dual_val.d[1] - res.deltas[1]).abs() < 1e-12);
        assert!((dual_val.d[2] - res.vegas[0]).abs() < 1e-12);
        assert!((dual_val.d[3] - res.vegas[1]).abs() < 1e-12);
        assert!((dual_val.d[4] - res.rho).abs() < 1e-12);

        // Common-random-number central finite differences of the value function
        let eps_s = 1.0;
        for idx in 0..2 {
            let mut s_up = spec.clone();
            s_up.compute_greeks = false;
            s_up.spots[idx] += eps_s;
            let mut s_dn = spec.clone();
            s_dn.compute_greeks = false;
            s_dn.spots[idx] -= eps_s;
            let v_up = price_mc_american_basket(&s_up).unwrap().price;
            let v_dn = price_mc_american_basket(&s_dn).unwrap().price;
            let fd_delta = (v_up - v_dn) / (2.0 * eps_s);
            assert!(
                (res.deltas[idx] - fd_delta).abs() < 0.035,
                "{label} delta[{idx}]: AD={} vs FD={fd_delta}",
                res.deltas[idx]
            );
        }

        let eps_v = 0.015;
        for idx in 0..2 {
            let mut v_up_spec = spec.clone();
            v_up_spec.compute_greeks = false;
            v_up_spec.vols[idx] += eps_v;
            let mut v_dn_spec = spec.clone();
            v_dn_spec.compute_greeks = false;
            v_dn_spec.vols[idx] -= eps_v;
            let v_up = price_mc_american_basket(&v_up_spec).unwrap().price;
            let v_dn = price_mc_american_basket(&v_dn_spec).unwrap().price;
            let fd_vega = (v_up - v_dn) / (2.0 * eps_v);
            assert!(
                (res.vegas[idx] - fd_vega).abs() < 1.8,
                "{label} vega[{idx}]: AD={} vs FD={fd_vega}",
                res.vegas[idx]
            );
        }

        match label {
            "WeightedBasketPut" => {
                assert!(res.deltas[0] < 0.0 && res.deltas[1] < 0.0);
                assert!(res.vegas[0] > 0.0 && res.vegas[1] > 0.0);
            }
            "MaxOfCall" => {
                assert!(res.deltas[0] > 0.0 && res.deltas[1] > 0.0);
                assert!((res.deltas[0] - res.deltas[1]).abs() < 0.015);
                assert!(res.vegas[0] > 0.0 && res.vegas[1] > 0.0);
            }
            "MinOfPut" => {
                assert!(res.deltas[0] < 0.0 && res.deltas[1] < 0.0);
                assert!(res.vegas[0] > 0.0 && res.vegas[1] > 0.0);
            }
            "SpreadCall" => {
                assert!(res.deltas[0] > 0.0 && res.deltas[1] < 0.0);
            }
            _ => unreachable!(),
        }
    }
}

fn deep_itm_put() -> McAmericanBasketSpec {
    McAmericanBasketSpec {
        spots: vec![10.0],
        vols: vec![0.01],
        divs: vec![0.0],
        rate: 0.20,
        correlation: vec![vec![1.0]],
        strike: 100.0,
        expiry: 5.0,
        is_call: false,
        payoff_kind: BasketPayoffKind::EqualWeight,
        n_steps: 1,
        n_calibration_paths: 1_024,
        n_valuation_paths: 4_096,
        basis_degree: 2,
        polynomial_kind: LsmPolynomialKind::Monomial,
        include_payoff_basis: true,
        correlation_root: CorrelationRootKind::Cholesky,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 42,
        compute_greeks: true,
    }
}

fn single_asset_ad<T: Real>(spec: &McAmericanBasketSpec) -> McAmericanBasketAdSpec<T> {
    McAmericanBasketAdSpec {
        spots: vec![T::from_f64(spec.spots[0])],
        vols: vec![T::from_f64(spec.vols[0])],
        divs: vec![T::from_f64(spec.divs[0])],
        rate: T::from_f64(spec.rate),
        strike: T::from_f64(spec.strike),
        expiry: T::from_f64(spec.expiry),
        correlation: spec.correlation.clone(),
        correlation_root: spec.correlation_root,
        is_call: spec.is_call,
        payoff_kind: spec.payoff_kind.clone(),
        n_steps: spec.n_steps,
        n_valuation_paths: spec.n_valuation_paths,
        driver: spec.driver,
        valuation_seed: spec.seed.wrapping_add(1_000_003),
        qmc_skip_paths: 0,
    }
}

#[test]
fn deterministic_basket_dates_and_greeks_survive_a_singular_basis() {
    let d = 6;
    let exact = (0..=6)
        .map(|k| {
            let t = f64::from(k);
            100. * (-0.2 * t).exp() - 90. * (-0.5 * t).exp()
        })
        .fold(0., f64::max);
    for n_calibration_paths in [8, 32] {
        let r = price_mc_american_basket(&McAmericanBasketSpec {
            spots: vec![90.; d],
            vols: vec![0.; d],
            divs: vec![0.5; d],
            rate: 0.2,
            correlation: (0..d)
                .map(|i| (0..d).map(|j| f64::from(i == j)).collect())
                .collect(),
            expiry: 6.,
            n_steps: 6,
            n_calibration_paths,
            n_valuation_paths: 16,
            ..deep_itm_put()
        })
        .unwrap();
        assert!((r.price - exact).abs() < 1e-12, "{r:?}");
        assert!((r.in_sample_price - exact).abs() < 1e-12);
        assert_eq!(r.std_error, 0.);
        // The maximum is in year three.
        assert!((r.deltas.iter().sum::<f64>() + (-1.5_f64).exp()).abs() < 1e-13);
        assert!((r.rho + 300. * (-0.6_f64).exp()).abs() < 1e-12);
    }
}

#[test]
fn duplicate_assets_cannot_remove_a_regression_date() {
    // All four assets have exactly the same Philox draws and dynamics.
    let price = |d| {
        price_mc_american_basket(&McAmericanBasketSpec {
            spots: vec![90.; d],
            vols: vec![0.25; d],
            divs: vec![0.005; d],
            rate: 0.1,
            correlation: vec![vec![1.; d]; d],
            expiry: 2.,
            n_steps: 4,
            n_calibration_paths: 32,
            n_valuation_paths: 1024,
            basis_degree: 3,
            seed: 9,
            ..deep_itm_put()
        })
        .unwrap()
    };
    let single = price(1);
    let basket = price(4);
    assert_eq!(basket.policy.basis_len(), 36);
    assert!((basket.price - single.price).abs() < 1e-12);
    assert_eq!(
        basket.early_exercise_probability,
        single.early_exercise_probability
    );
    assert!((basket.deltas.iter().sum::<f64>() - single.deltas[0]).abs() < 1e-12);
    assert!((basket.vegas.iter().sum::<f64>() - single.vegas[0]).abs() < 1e-12);
}

#[test]
fn basket_regression_preserves_stopping_decisions_across_cash_units() {
    let put = McAmericanBasketSpec {
        spots: vec![95.],
        vols: vec![0.4],
        rate: 0.1,
        expiry: 1.,
        n_steps: 6,
        n_calibration_paths: 512,
        n_valuation_paths: 1024,
        seed: 7,
        ..deep_itm_put()
    };
    let spread = McAmericanBasketSpec {
        spots: vec![95., 100.],
        vols: vec![0.4, 0.35],
        divs: vec![0., 0.12],
        correlation: vec![vec![1., 0.4], vec![0.4, 1.]],
        strike: 0.,
        payoff_kind: BasketPayoffKind::Spread,
        polynomial_kind: LsmPolynomialKind::Laguerre,
        ..put.clone()
    };
    for spec in [put, spread] {
        let expected = price_mc_american_basket(&spec).unwrap();
        for unit in [1e-14, 1e-170, 1e170] {
            let scaled = McAmericanBasketSpec {
                spots: spec.spots.iter().map(|s| s * unit).collect(),
                strike: spec.strike * unit,
                ..spec.clone()
            };
            let result = price_mc_american_basket(&scaled).unwrap();
            assert!((result.price / unit - expected.price).abs() < 1e-11);
            assert!((result.std_error / unit - expected.std_error).abs() < 1e-12);
            assert!((result.in_sample_price / unit - expected.in_sample_price).abs() < 1e-11);
            assert_eq!(
                result.early_exercise_probability,
                expected.early_exercise_probability
            );
            assert_eq!(result.deltas, expected.deltas);
        }
    }
}

#[test]
fn nonfinite_continuation_does_not_silently_exercise_or_continue() {
    let spec = McAmericanBasketSpec {
        n_steps: 2,
        n_calibration_paths: 8,
        n_valuation_paths: 3,
        ..deep_itm_put()
    };
    let mut policy = calibrate_mc_american_basket_policy(&spec).unwrap();
    policy.in_sample_continuation = 100.;
    policy.state_scale = f64::MAX;
    assert!(price_mc_american_basket_with_policy(&spec, &policy).is_err());
    let _guard = TapeScope::guard();
    let mut ad = single_asset_ad::<TapeVar>(&spec);
    ad.spots[0] = TapeScope::with_active(|t| t.input(spec.spots[0]));
    let before = TapeScope::with_active(|t| t.len());
    assert!(price_mc_american_basket_ad(&ad, &policy).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn weighted_basket_and_pagoda_retain_the_residual_between_offsetting_legs() {
    let weights = vec![1e20, 1., -1e20];
    let spec = McAmericanBasketSpec {
        spots: vec![1.; 3],
        vols: vec![0.; 3],
        divs: vec![0.; 3],
        rate: 0.,
        strike: 0.5,
        expiry: 1.,
        is_call: true,
        correlation: vec![vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]],
        payoff_kind: BasketPayoffKind::Weighted(weights.clone()),
        n_calibration_paths: 4,
        n_valuation_paths: 5,
        ..deep_itm_put()
    };
    let call = price_mc_american_basket(&spec).unwrap();
    assert_eq!(call.price, 0.5);
    assert_eq!(call.deltas, weights);
    let pagoda = PagodaOptionSpec::normalized(
        spec.spots,
        spec.vols,
        vec![-std::f64::consts::LN_2; 3],
        0.,
        spec.correlation,
        vec![1.],
        weights,
        1.,
        0.,
        5,
        7,
    );
    let pv = price_mc_pagoda_option(&pagoda).unwrap();
    assert_eq!((pv.price, pv.std_error), (1., 0.));
}

#[test]
fn sub_ulp_atm_movements_survive_an_antithetic_basket_path() {
    use ql_mc::PhiloxRng;
    let vol = 1e-20;
    let price = |payoff_kind, strike| {
        price_mc_american_basket(&McAmericanBasketSpec {
            spots: vec![1.; 2],
            vols: vec![vol; 2],
            divs: vec![0.; 2],
            rate: 0.,
            strike,
            expiry: 1.,
            is_call: true,
            payoff_kind,
            correlation: vec![vec![1., 0.], vec![0., 1.]],
            n_calibration_paths: 64,
            n_valuation_paths: 256,
            ..deep_itm_put()
        })
        .unwrap()
    };
    for (kind, strike, loading) in [
        (BasketPayoffKind::EqualWeight, 1., [0.5, 0.5]),
        (BasketPayoffKind::Spread, 0., [1., -1.]),
        (BasketPayoffKind::Weighted(vec![2., -1.]), 1., [2., -1.]),
    ] {
        let r = price(kind, strike);
        for (price, seed, n) in [(r.in_sample_price, 42, 64), (r.price, 42 + 1_000_003, 256)] {
            let rng = PhiloxRng::new(seed);
            let expected = (0..n / 2)
                .map(|p| {
                    let z = rng.normal4(p, 0);
                    (loading[0] * z[0] + loading[1] * z[1]).abs()
                })
                .sum::<f64>()
                / n as f64;
            assert!((price / vol - expected).abs() < 1e-14);
        }
        assert_eq!(r.deltas, loading.map(|w| w * 0.5));
        assert_eq!(r.early_exercise_probability, 0.5);
    }

    // On each path the best-of and worst-of calls partition two plain calls.
    let min = price(BasketPayoffKind::MinOf, 1.);
    let max = price(BasketPayoffKind::MaxOf, 1.);
    let rng = PhiloxRng::new(42 + 1_000_003);
    let total = (0..128)
        .map(|p| {
            let z = rng.normal4(p, 0);
            z[0].abs() + z[1].abs()
        })
        .sum::<f64>()
        / 256.;
    assert!(((min.price + max.price) / vol - total).abs() < 1e-14);
    for i in 0..2 {
        assert_eq!(min.deltas[i] + max.deltas[i], 0.5);
    }
}

#[test]
fn basket_continuation_respects_the_intercept_normal_equation() {
    let s = McAmericanBasketSpec {
        spots: vec![1.],
        vols: vec![1e-17],
        rate: 0.,
        strike: 1.,
        expiry: 1.,
        is_call: true,
        n_steps: 4,
        n_calibration_paths: 64,
        basis_degree: 1,
        seed: 7,
        ..deep_itm_put()
    };
    let policy = calibrate_mc_american_basket_policy(&s).unwrap();
    let beta = &policy.coeffs[3];
    let rng = ql_mc::PhiloxRng::new(s.seed);
    // At the last regression date, the target is the terminal payoff.
    let (mut residual, mut target) = (0., 0.);
    for pair in 0..32 {
        let prior = (0..3).map(|j| rng.normal4(pair, j)[0]).sum::<f64>();
        let sign = prior.signum();
        let level = |shock: f64| (sign * shock * 0.5 * s.vols[0]).exp_m1();
        let ex = level(prior);
        let y = level(prior + rng.normal4(pair, 3)[0]).max(0.);
        target += y;
        residual += y - (beta[0] + beta[1] * (1. + ex) + beta[2] * ex);
    }
    assert!((residual / target).abs() < 1e-12, "{residual} vs {target}");
}

#[test]
fn basket_discount_and_variance_are_invariant_to_short_time_units() {
    let price = |rate, vol, expiry| {
        let m = McAmericanBasketSpec {
            spots: vec![100.],
            vols: vec![vol],
            rate,
            expiry,
            is_call: true,
            n_steps: 2,
            n_calibration_paths: 64,
            n_valuation_paths: 256,
            basis_degree: 1,
            seed: 7,
            compute_greeks: false,
            ..deep_itm_put()
        };
        let r = price_mc_american_basket(&m).unwrap();
        let mut ad = single_asset_ad::<Dual<1>>(&m);
        ad.spots[0] = Dual::variable(m.spots[0], 0);
        let pv = price_mc_american_basket_ad(&ad, &r.policy).unwrap();
        assert!((r.price - pv.val).abs() < 1e-12);
        (r, pv.d[0])
    };
    for (r, v) in [(1., 0.), (0., 1.5), (0., 2.5)] {
        let (ordinary, delta) = price(r, v, 1.);
        let (scaled, converted_delta) = price(r * 1e308, v * 1e154, 1e-308);
        assert!((scaled.price - ordinary.price).abs() < 1e-11);
        assert!((converted_delta - delta).abs() < 1e-12);
    }
}

#[test]
fn basket_paths_preserve_representable_levels_and_uniform_times() {
    let mut spec = McAmericanBasketSpec {
        spots: vec![1e-300],
        vols: vec![0.],
        divs: vec![-710.],
        rate: 0.,
        strike: 0.5,
        expiry: 1.,
        is_call: true,
        n_calibration_paths: 4,
        n_valuation_paths: 5,
        compute_greeks: false,
        ..deep_itm_put()
    };
    let level = (spec.spots[0].ln() + 710.).exp();
    let call = price_mc_american_basket(&spec).unwrap();
    assert!(((call.price + spec.strike) / level - 1.).abs() < 1e-13);
    let mut ad = single_asset_ad::<Dual<1>>(&spec);
    ad.spots[0].d[0] = spec.spots[0];
    let pv = price_mc_american_basket_ad(&ad, &call.policy).unwrap();
    assert!((pv.d[0] / level - 1.).abs() < 1e-13);
    spec.spots[0] = 1.;
    spec.divs[0] = 0.;
    spec.expiry = f64::MAX;
    spec.n_steps = 2;
    assert_eq!(price_mc_american_basket(&spec).unwrap().price, 0.5);
}

#[test]
fn basket_payoffs_and_greeks_survive_overflow_before_the_intrinsic_floor() {
    let mut spec = McAmericanBasketSpec {
        spots: vec![1e308; 2],
        vols: vec![0.; 2],
        divs: vec![0.; 2],
        rate: 0.,
        expiry: 1.,
        correlation: vec![vec![1., 0.], vec![0., 1.]],
        payoff_kind: BasketPayoffKind::Weighted(vec![2., -2.]),
        n_calibration_paths: 2,
        n_valuation_paths: 2,
        ..deep_itm_put()
    };
    let put = price_mc_american_basket(&spec).unwrap();
    assert_eq!(put.price, spec.strike);
    assert_eq!(put.deltas, [-2., 2.]);
    spec.payoff_kind = BasketPayoffKind::Weighted(vec![2., 2.]);
    assert!(price_mc_american_basket(&spec).is_err());

    spec.payoff_kind = BasketPayoffKind::EqualWeight;
    spec.is_call = true;
    spec.strike = 1e307;
    let call = price_mc_american_basket(&spec).unwrap();
    assert_eq!(call.price, 1e308 - spec.strike);
    assert_eq!(call.deltas, [0.5; 2]);
}

#[test]
fn frozen_basket_uses_graded_lexicographic_order_and_total_degree() {
    let mut expected = Vec::new();
    for degree in 0..=5 {
        for i in 0..=degree {
            for j in 0..=degree - i {
                expected.push(vec![i, j, degree - i - j]);
            }
        }
    }
    assert_eq!(enumerate_multi_indices(3, 5), expected);
    let spec = McAmericanBasketSpec {
        spots: vec![10.; 2],
        vols: vec![0.; 2],
        divs: vec![0.; 2],
        correlation: vec![vec![1., 0.], vec![0., 1.]],
        basis_degree: 1,
        n_calibration_paths: 2,
        n_valuation_paths: 2,
        ..deep_itm_put()
    };
    let mut policy = calibrate_mc_american_basket_policy(&spec).unwrap();
    policy.multi_indices[0] = vec![1, 1];
    assert!(price_mc_american_basket_with_policy(&spec, &policy).is_err());
}

#[test]
fn basket_means_and_ad_survive_overflowing_totals_but_reject_invalid_paths() {
    let mut spec = McAmericanBasketSpec {
        spots: vec![6e307],
        vols: vec![0.0],
        rate: 0.05,
        strike: 1e307,
        expiry: 1.0,
        is_call: true,
        n_valuation_paths: 4,
        seed: 777,
        ..deep_itm_put()
    };
    let rho = spec.strike * (-spec.rate).exp();
    let expected = spec.spots[0] - rho;
    for n in [2, 4, 8] {
        spec.n_calibration_paths = n;
        let result = price_mc_american_basket(&spec).unwrap();
        assert!((result.in_sample_price / expected - 1.0).abs() < 1e-14);
        assert!((result.price / expected - 1.0).abs() < 1e-14);
        assert_eq!(result.std_error, 0.0);
        assert!((result.deltas[0] - 1.0).abs() < 1e-14);
        assert!((result.rho / rho - 1.0).abs() < 1e-14);
        assert_eq!(result.vegas[0], 0.0);
    }
    let policy = calibrate_mc_american_basket_policy(&spec).unwrap();
    // The primal can fit while a forward derivative overflows its unscaled sum.
    let mut dual = single_asset_ad::<Dual<1>>(&spec);
    dual.spots[0].val = 100.0;
    dual.spots[0].d[0] = 6e307;
    dual.strike.val = 90.0;
    let price = price_mc_american_basket_ad(&dual, &policy).unwrap();
    assert!((price.d[0] / 6e307 - 1.0).abs() < 1e-14);
    let mut limit = policy.clone();
    limit.in_sample_continuation = f64::MAX;
    for count in [3, 11] {
        dual.rate = Dual::zero();
        dual.n_valuation_paths = count;
        dual.spots[0].d[0] = f64::MAX;
        assert_eq!(
            price_mc_american_basket_ad(&dual, &limit).unwrap().d[0],
            f64::MAX
        );
        let mut scalar = single_asset_ad::<f64>(&spec);
        scalar.n_valuation_paths = count;
        scalar.rate = 0.0;
        scalar.divs[0] = -std::f64::consts::LN_2;
        scalar.spots[0] = f64::MAX * 0.5;
        scalar.strike = 1.0;
        assert_eq!(price_mc_american_basket_ad(&scalar, &limit), Ok(f64::MAX));
    }

    let guard = TapeScope::guard();
    let mut ad = single_asset_ad::<TapeVar>(&spec);
    ad.rate = TapeScope::with_active(|t| t.input(spec.rate));
    let value = price_mc_american_basket_ad(&ad, &policy).unwrap();
    let mut invalid = ad.clone();
    invalid.rate = ad.rate + 2.0;
    let before = TapeScope::with_active(|t| t.len());
    for is_call in [true, false] {
        invalid.is_call = is_call;
        assert!(price_mc_american_basket_ad(&invalid, &policy).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    let tape = guard.stop().unwrap();
    assert!((value.val() / expected - 1.0).abs() < 1e-14);
    assert!((tape.gradient_from(value).gradient(ad.rate) / rho - 1.0).abs() < 1e-14);
    spec.rate = 2.0;
    for is_call in [true, false] {
        spec.is_call = is_call;
        assert!(calibrate_mc_american_basket_policy(&spec).is_err());
        assert!(price_mc_american_basket_with_policy(&spec, &policy).is_err());
    }
}

#[test]
fn frozen_basket_validates_policy_and_sample_ranges_before_pricing() {
    let mut spec = McAmericanBasketSpec {
        n_steps: 2,
        n_calibration_paths: 8,
        n_valuation_paths: 3,
        ..deep_itm_put()
    };
    let mut policy = calibrate_mc_american_basket_policy(&spec).unwrap();
    policy.in_sample_continuation = 100.0;
    let ad = single_asset_ad::<f64>(&spec);
    let mut bad = policy.clone();
    bad.multi_indices[0][0] = usize::MAX;
    assert!(matches!(
        price_mc_american_basket_with_policy(&spec, &bad),
        Err(MultiAssetMcError::InvalidInput(_))
    ));
    assert!(matches!(
        price_mc_american_basket_ad(&ad, &bad),
        Err(MultiAssetMcError::InvalidInput(_))
    ));
    bad.multi_indices[0].clear();
    assert!(matches!(
        price_mc_american_basket_ad(&ad, &bad),
        Err(MultiAssetMcError::DimensionMismatch { .. })
    ));
    bad = policy.clone();
    bad.coeffs[1].pop();
    assert!(matches!(
        price_mc_american_basket_with_policy(&spec, &bad),
        Err(MultiAssetMcError::DimensionMismatch { .. })
    ));
    spec.n_calibration_paths = usize::MAX;
    assert!(matches!(
        calibrate_mc_american_basket_policy(&spec),
        Err(MultiAssetMcError::InvalidInput(_))
    ));
    spec.driver = MultiAssetPathDriver::SobolBridge {
        family: SobolFamily::JoeKuoD6,
        direction_seed: 0,
        ordering: BridgeOrdering::Steps,
    };
    assert!(matches!(
        price_mc_american_basket_with_policy(&spec, &policy),
        Err(MultiAssetMcError::SequenceError(_))
    ));
    spec.n_calibration_paths = u32::MAX as usize - spec.n_valuation_paths;
    assert!(price_mc_american_basket_with_policy(&spec, &policy).is_ok());
    spec.n_calibration_paths += 1;
    assert!(matches!(
        price_mc_american_basket_with_policy(&spec, &policy),
        Err(MultiAssetMcError::SequenceError(_))
    ));
}

#[test]
fn t0_stopping_is_deterministic_respects_intrinsic_bound_and_never_uses_hindsight() {
    // 1. Deep-ITM put: t = 0 immediate exercise dominates continuation.
    let deep_itm_spec = deep_itm_put();
    let deep_res = price_mc_american_basket(&deep_itm_spec).unwrap();
    assert!(
        (deep_res.price - 90.0).abs() < 1e-12,
        "got {}",
        deep_res.price
    );
    assert_eq!(deep_res.std_error, 0.0);
    assert_eq!(deep_res.early_exercise_probability, 1.0);
    assert!((deep_res.in_sample_price - 90.0).abs() < 1e-12);
    assert!(deep_res.policy.in_sample_continuation < 35.0);
    assert!((deep_res.deltas[0] - (-1.0)).abs() < 1e-12);
    assert!(deep_res.vegas[0].abs() < 1e-12);
    assert!(deep_res.rho.abs() < 1e-12);

    // 2. Shifted-spot valuation with frozen policy must stay a valid lower bound (no per-path hindsight).
    let base_spec = McAmericanBasketSpec {
        spots: vec![100.0],
        vols: vec![0.40],
        divs: vec![0.0],
        rate: 0.02,
        correlation: vec![vec![1.0]],
        strike: 100.0,
        expiry: 1.0,
        is_call: false,
        payoff_kind: BasketPayoffKind::EqualWeight,
        n_steps: 1,
        n_calibration_paths: 4_096,
        n_valuation_paths: 16_384,
        basis_degree: 2,
        polynomial_kind: LsmPolynomialKind::Monomial,
        include_payoff_basis: true,
        correlation_root: CorrelationRootKind::Cholesky,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 7,
        compute_greeks: true,
    };
    let policy = calibrate_mc_american_basket_policy(&base_spec).unwrap();
    let shifted_spec = McAmericanBasketSpec {
        spots: vec![84.0],
        ..base_spec.clone()
    };
    let shifted_res = price_mc_american_basket_with_policy(&shifted_spec, &policy).unwrap();
    let true_1step_snell = black_scholes_price(84.0, 100.0, 0.40, 1.0, 0.02, 0.0, false).max(16.0);
    assert!(
        (shifted_res.price - 16.0).abs() < 1e-12,
        "deterministic t=0 stopping should pay exact intrinsic 16.0, got {}",
        shifted_res.price
    );
    assert!(shifted_res.price <= true_1step_snell + 1e-12);
    assert_eq!(shifted_res.std_error, 0.0);
    assert_eq!(shifted_res.early_exercise_probability, 1.0);
    assert!((shifted_res.deltas[0] - (-1.0)).abs() < 1e-12);
    assert!(shifted_res.vegas[0].abs() < 1e-12);
    assert!(shifted_res.rho.abs() < 1e-12);

    // Shifted spot where immediate < policy.in_sample_continuation continues without pathwise clamping.
    let mild_shift = McAmericanBasketSpec {
        spots: vec![90.0],
        compute_greeks: false,
        ..base_spec
    };
    let mild_res = price_mc_american_basket_with_policy(&mild_shift, &policy).unwrap();
    let bs_90 = black_scholes_price(90.0, 100.0, 0.40, 1.0, 0.02, 0.0, false);
    assert!(
        (mild_res.price - bs_90).abs() < 3.5 * mild_res.std_error + 1e-2,
        "got {} vs BS {bs_90}",
        mild_res.price
    );
}
