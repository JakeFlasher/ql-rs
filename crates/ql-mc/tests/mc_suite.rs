use ql_instruments::{Fd1dBlackScholesEngine, OptionType};
use ql_mc::*;
use ql_models::*;
use ql_vol::black76_greeks;

#[test]
fn qmc_sobol_bridge_and_simd_gbm_match_black_scholes() {
    let sim = GbmSoaSimulator::new(100.0, 0.2, 0.03, 0.01, 1.0, 8_192, 16, 42);
    let exact = sim.analytical(100.0, true);
    let qmc = sim.price_european_qmc(100.0, true);
    let (mc, se) = sim.price_european(100.0, true);

    assert!((qmc - exact).abs() < 1e-2, "qmc={qmc} exact={exact}");
    assert!(
        (mc - exact).abs() < 3.5 * se + 2e-2,
        "mc={mc} exact={exact} se={se}"
    );
}

#[test]
fn gbm_partial_batches_weight_each_requested_path_once() {
    let rng = PhiloxRng::new(42);
    for n in 1..=33 {
        let sim = GbmSoaSimulator::new(100.0, 0.2, 0.03, 0.01, 1.0, n, 1, rng.seed);
        let (price, se) = sim.price_european(100.0, true);
        let mut payoffs = Vec::new();
        for i in 0..n {
            let lane = i % 8;
            let z = rng.normal4((2 * (i / 16) + lane / 4) as u64, 0)[lane % 4];
            let signed = if i % 16 < 8 { z } else { -z };
            payoffs.push(100.0 * (0.2 * signed).exp_m1().max(0.0) * (-0.03_f64).exp());
        }
        let mean = payoffs.iter().sum::<f64>() / n as f64;
        // Independent clusters are complete pairs and any single lanes at the tail.
        let mut ss = 0.0;
        for batch in payoffs.chunks(16) {
            for lane in 0..batch.len().min(8) {
                let mut delta = batch[lane] - mean;
                if let Some(negative) = batch.get(lane + 8) {
                    delta += negative - mean;
                }
                ss += delta * delta;
            }
        }
        assert!((price - mean).abs() < 1e-9, "n={n}: {price} vs {mean}");
        assert!((se - ss.sqrt() / n as f64).abs() < 1e-9, "SE at n={n}");
    }
}

#[test]
fn gbm_dispersion_is_invariant_to_cash_units() {
    for n in [1, 7, 9, 16, 17, 25, 257] {
        let price = |s, vol| {
            GbmSoaSimulator::new(s, vol, 0.03, 0.01, 1.0, n, 1, 42).price_european(s * 0.5, true)
        };
        let (pv, se) = price(1.0, 0.2);
        for s in [100.0, 1e200, 1e-200] {
            assert_eq!(price(s, 0.0).1, 0.0, "deterministic SE n={n}, s={s}");
            let (scaled_pv, scaled_se) = price(s, 0.2);
            assert!((scaled_pv / s - pv).abs() < 1e-12);
            assert!((scaled_se / s - se).abs() < 1e-12, "SE n={n}, s={s}");
        }
    }
}

fn one_step_call() -> (AmcEngine, ExerciseBoundaryPolicy) {
    let amc = AmcEngine {
        n_calibration_paths: 4,
        n_valuation_paths: 3,
        n_steps: 1,
        basis_degree: 0,
        seed: 42,
    };
    let policy = ExerciseBoundaryPolicy {
        coeffs: Vec::new(),
        spot_scale: 1.0,
        in_sample_continuation: f64::INFINITY,
        is_call: true,
    };
    (amc, policy)
}

#[test]
fn policy_and_qe_population_errors_are_stable_across_cash_units() {
    let (amc, policy) = one_step_call();
    let p = HestonParams {
        v0: 0.04,
        kappa: 1.0,
        theta: 0.04,
        sigma_v: 0.0,
        rho: 0.0,
    };
    let call = |z: f64| ((-0.02 + 0.2 * z).exp() - 0.9).max(0.0);
    let paths =
        std::array::from_fn(|i| call(PhiloxRng::new(amc.seed + 1_000_000).normal4(i as u64, 1)[0]));
    let pairs = std::array::from_fn(|i| {
        let z = PhiloxRng::new(amc.seed).normal4(i as u64, 0)[0];
        0.5 * (call(z) + call(-z))
    });
    let check = |samples: [f64; 3], (pv, se): (f64, f64), unit: f64| {
        let mean = samples.iter().sum::<f64>() / 3.0;
        let expected = samples
            .iter()
            .map(|x| (x - mean).powi(2))
            .sum::<f64>()
            .sqrt()
            / 3.0;
        assert!((pv / unit - mean).abs() < 1e-12);
        assert!((se / unit - expected).abs() < 1e-12);
    };
    for s in [1.0, 1e200, 1e-200] {
        let qe = HestonQeSimulator::new(p, s, 0.0, 0.0, 1.0, 3, 1, amc.seed);
        check(pairs, qe.price_european(s * 0.9, true), s);
        check(
            paths,
            amc.price_with_policy(&policy, s * 0.9, s, 0.2, 0.0, 1.0, true),
            s,
        );
    }
}

#[test]
fn averaging_preserves_an_active_cash_lane_even_when_its_sum_overflows() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let policy = AmericanBasketPolicy {
        n_assets: 2,
        n_steps: 1,
        basis_degree: 0,
        polynomial_kind: LsmPolynomialKind::Monomial,
        include_payoff_basis: false,
        state_scale: 1.,
        multi_indices: vec![vec![0, 0]],
        coeffs: vec![vec![]],
        in_sample_price: 0.,
        in_sample_continuation: 2.,
    };
    let spec = McAmericanBasketAdSpec {
        spots: vec![
            Dual {
                val: 2.,
                d: [1e308]
            };
            2
        ],
        vols: vec![c(0.); 2],
        divs: vec![c(0.); 2],
        rate: c(0.),
        strike: c(1.),
        expiry: c(1.),
        correlation: vec![vec![1., 0.], vec![0., 1.]],
        correlation_root: CorrelationRootKind::Cholesky,
        is_call: true,
        payoff_kind: BasketPayoffKind::EqualWeight,
        n_steps: 1,
        n_valuation_paths: 4,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        valuation_seed: 123,
        qmc_skip_paths: 0,
    };
    let price = price_mc_american_basket_ad(&spec, &policy).unwrap();
    assert_eq!(price.val, 1.);
    assert_eq!(price.d, [1e308]);
}

#[test]
fn qmc_grid_preserves_large_finite_maturity() {
    let model = GbmSoaSimulator::new(100., 0., 0., 0., f64::MAX, 4, 2, 0);
    assert_eq!(model.price_european_qmc(99., true), 1.);
}

#[test]
fn sub_ulp_atm_movements_retain_the_payoff_and_pathwise_delta() {
    let vol = 1e-20;
    let n = 2048;
    let rng = PhiloxRng::new(7);
    let model = GbmSoaSimulator::new(1., vol, 0., 0., 1., n, 1, rng.seed);
    // At leading order each pair contributes |Z| / 2 times volatility.
    let pair = |i| 0.5 * rng.normal4(i as u64, 0)[0].abs();
    let pathwise = (0..n).map(pair).sum::<f64>() / n as f64;
    let simd = (0..n / 8)
        .flat_map(|i| rng.normal4(i as u64, 0))
        .map(f64::abs)
        .sum::<f64>()
        / n as f64;
    let h = HestonQeSimulator::new(
        HestonParams {
            v0: vol * vol,
            theta: 0.,
            sigma_v: 0.,
            kappa: 0.,
            rho: 0.,
        },
        1.,
        0.,
        0.,
        1.,
        n,
        1,
        rng.seed,
    );
    for call in [true, false] {
        // SIMD uses polynomial approximations to the scalar Box–Muller map.
        assert!((model.price_european(1., call).0 / vol - simd).abs() < 1e-10);
        assert!((h.price_european(1., call).0 / vol - pathwise).abs() < 1e-14);
        let phi = 1. / std::f64::consts::TAU.sqrt();
        assert!((model.price_european_qmc(1., call) / vol - phi).abs() < 0.001);
        for (dates, sd) in [(&[1.][..], 1.), (&[0.5, 1.][..], 0.625_f64.sqrt())] {
            let (pv, _) =
                price_asian_arithmetic_rqmc(1., 1., 0., 0., vol, dates, 1., call, 1024, 4, 7);
            assert!((pv / vol - phi * sd).abs() < 0.001);
        }
    }
    let (price, delta, vega, rho, _) = mc_gbm_pathwise_tape(1., vol, 0., 0., 1., 1., n, rng.seed);
    assert!((price / vol - pathwise).abs() < 1e-14);
    assert_eq!(delta, 0.5);
    assert!((vega - pathwise).abs() < 1e-14);
    assert_eq!(rho, 0.5);
}

#[test]
fn sub_ulp_atm_movements_survive_frozen_stopping_and_nested_draws() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let e = AmcEngine {
        n_calibration_paths: 64,
        n_valuation_paths: 256,
        n_steps: 1,
        basis_degree: 1,
        seed: 7,
    };
    let vol = 1e-20;
    for call in [true, false] {
        let sign = if call { 1. } else { -1. };
        let policy = e.calibrate_policy(1., 1., vol, 0., 1., call);
        let value = e.price_with_policy_ad(
            &policy,
            Dual::variable(1., 0),
            c(1.),
            c(0.),
            c(0.),
            c(vol),
            c(1.),
        );
        let rng = PhiloxRng::new(e.seed + 1_000_000);
        let draws = (0..256).map(|p| sign * rng.normal4(p, 1)[0]);
        let expected = draws.clone().map(|z| z.max(0.)).sum::<f64>() / 256.;
        let fraction = draws.filter(|&z| z > 0.).count() as f64 / 256.;
        assert!((value.val / vol - expected).abs() < 1e-14);
        assert_eq!(value.d[0], sign * fraction);
        let ab = e.andersen_broadie_primal_dual_bounds(
            &policy,
            Dual::variable(1., 0),
            c(1.),
            c(0.),
            c(0.),
            c(vol),
            c(1.),
            call,
            2,
        );
        let outer = PhiloxRng::new(e.seed + 2_000_000);
        let inner = PhiloxRng::new(e.seed ^ 0x9e37_79b9_7f4a_7c15);
        let lo = (0..128).map(|p| outer.normal4(p, 0)[0].abs()).sum::<f64>() / 256.;
        let hi = (0..256)
            .map(|p| inner.normal4(1024 * p + 1, 0)[0].abs())
            .sum::<f64>()
            / 512.;
        for (price, target) in [(ab.lower_bound, lo), (ab.upper_bound, hi.max(lo))] {
            assert!((price.val / vol - target).abs() < 1e-14);
            assert_eq!(price.d[0], sign * 0.5);
        }
    }
}

#[test]
fn flat_paths_preserve_atm_and_single_ulp_intrinsic_values() {
    let flat = HestonParams {
        v0: 0.,
        theta: 0.,
        kappa: 1.,
        sigma_v: 0.,
        rho: 0.,
    };
    let daily = (1..=252).map(|i| f64::from(i) / 252.).collect::<Vec<_>>();
    for spot in [100.0_f64, 100.1, 123., 1e200] {
        let gbm = GbmSoaSimulator::new(spot, 0., 0., 0., 1., 16, 3, 42);
        let qe = HestonQeSimulator::new(flat, spot, 0., 0., 1., 2, 3, 42);
        for (strike, call) in [
            (spot, true),
            (spot.next_down(), true),
            (spot.next_up(), false),
        ] {
            let expected = (spot - strike).abs();
            assert_eq!(gbm.price_european(strike, call), (expected, 0.));
            assert_eq!(gbm.price_european_qmc(strike, call), expected);
            assert_eq!(qe.price_european(strike, call), (expected, 0.));
            let asian =
                price_asian_arithmetic_rqmc(spot, strike, 0., 0., 0., &daily, 1., call, 2, 2, 42);
            assert_eq!(asian, (expected, 0.));
        }
    }
}

#[test]
fn representable_prices_and_derivatives_survive_overflowing_cash_totals() {
    let (amc, policy) = one_step_call();
    let flat = HestonParams {
        v0: 0.0,
        theta: 0.0,
        kappa: 1.0,
        sigma_v: 0.0,
        rho: 0.0,
    };
    let s = 1e308;
    let qe = HestonQeSimulator::new(flat, s, 0.0, 0.0, 1.0, 2, 1, amc.seed);
    let gbm = GbmSoaSimulator::new(s, 0.0, 0.0, 0.0, 1.0, 2, 1, amc.seed);
    assert_eq!(qe.price_european(0., true), (s, 0.));
    assert_eq!(gbm.price_european_qmc(0., true), s);
    let asian = price_asian_arithmetic_rqmc(s, 0., 0., 0., 0., &[0.5, 1.], 1., true, 2, 2, 42);
    assert_eq!(asian, (s, 0.));
    let (price, delta, vega, rho, _) = mc_gbm_pathwise_tape(s, 0., 0., 0., 0., 1., 4, 42);
    assert_eq!((price, delta, vega, rho), (s, 1., 0., 0.));
    assert_eq!(
        amc.price_with_policy(&policy, 0., s, 0., 0., 1., true),
        (s, 0.)
    );
    let calibrated = amc.calibrate_policy(1., s, 0., 0., 1., true);
    assert_eq!(calibrated.in_sample_continuation, s);
    let c = ql_ad::Dual::<1>::from_value;
    let spot = ql_ad::Dual::variable(s, 0);
    let ad = amc.price_with_policy_ad(&policy, spot, c(0.), c(0.), c(0.), c(0.), c(1.));
    let bounds = amc.andersen_broadie_primal_dual_bounds(
        &policy,
        spot,
        c(0.),
        c(0.),
        c(0.),
        c(0.),
        c(1.),
        true,
        2,
    );
    for pv in [
        ad,
        bounds.lower_bound,
        bounds.upper_bound,
        bounds.point_estimate,
    ] {
        assert_eq!((pv.val, pv.d), (s, [1.]));
    }
    let single = AmcEngine {
        n_valuation_paths: 1,
        ..amc
    };
    let tiny = f64::from_bits(1);
    let bounds =
        single.andersen_broadie_primal_dual_bounds(&policy, tiny, 0., 0., 0., 0., 1., true, 2);
    assert_eq!(bounds.lower_bound, tiny);
}

#[test]
fn zero_strike_uses_the_constant_continuation_term() {
    let (mut amc, mut policy) = one_step_call();
    amc.n_steps = 2;
    amc.basis_degree = 1;
    policy.coeffs = vec![vec![], vec![50., 0.]];
    let expected = 100. * (-0.05_f64).exp();
    let pv = amc.price_with_policy_and_div(&policy, 0., 100., 0., 0., 0.1, 1., true);
    assert!((pv.0 - expected).abs() < 1e-12);
    assert_eq!(pv.1, 0.);
    assert_eq!(
        amc.price_with_policy_ad(&policy, 100., 0., 0., 0.1, 0., 1.),
        pv.0
    );
}

#[test]
fn qmc_error_uses_scramble_means_without_squaring_cash() {
    for scale in [1.0, 1e-200, 1e200, 1e308] {
        let mut calls = 0;
        let (mean, se) = rqmc_estimate_with_stderr(1, 2, 2, 7, |_| {
            calls += 1;
            if calls <= 2 { scale } else { 0.0 }
        });
        assert_eq!(calls, 4);
        assert_eq!((mean, se), (0.5 * scale, 0.5 * scale));
        assert_eq!(
            rqmc_estimate_with_stderr(1, 2, 2, 7, |_| scale),
            (scale, 0.)
        );
    }
    let mut calls = 0;
    let (price, se) = rqmc_estimate_with_stderr(1, 2, 3, 7, |_| {
        calls += 1;
        if calls == 1 { f64::NAN } else { 1.0 }
    });
    assert_eq!(calls, 6);
    assert!(price.is_nan() && se.is_nan());
}

#[test]
fn heston_qe_simulation_rejects_an_undefined_step_moment() {
    let p = HestonParams {
        v0: 0.01,
        kappa: 0.5,
        theta: 0.,
        sigma_v: 0.5,
        rho: 0.85,
    };
    let sim = HestonQeSimulator::new(p, 100., 0., 0., 10., 4, 1, 42);
    let (price, se) = sim.price_european(0., true);
    assert!(price.is_nan() && se.is_nan());
}

#[test]
fn heston_qe_matches_cos_in_feller_violating_regime() {
    let p = HestonParams {
        v0: 0.04,
        kappa: 1.0,
        theta: 0.04,
        sigma_v: 0.5,
        rho: -0.7,
    };
    assert!(!p.satisfies_feller());
    let sim = HestonQeSimulator::new(p, 100.0, 0.02, 0.0, 1.0, 16_384, 32, 7);
    let (mc_price, se) = sim.price_european(100.0, true);
    let cos_price = CosHestonEngine::default().price(&p, 100.0, 100.0, 0.02, 0.0, 1.0, true);
    assert!(
        (mc_price - cos_price).abs() < 3.5 * se + 2e-2,
        "mc={mc_price} cos={cos_price} se={se}"
    );
}

#[test]
fn pathwise_tape_preserves_a_finite_payoff_under_extreme_carry() {
    let strike = 1e-27;
    let (price, delta, vega, rho, _) = mc_gbm_pathwise_tape(1e300, 0., 0., 750., strike, 1., 4, 42);
    let half = (-375_f64).exp();
    let expected = 1e300 * half * half - strike;
    assert!((price / expected - 1.).abs() < 2e-15);
    assert_eq!((delta, vega), (0., 0.));
    assert!((rho / strike - 1.).abs() < 5e-15);
}

#[test]
fn tape_checkpoint_pathwise_greeks_and_constant_memory() {
    let spot: f64 = 100.0;
    let vol: f64 = 0.2;
    let rate: f64 = 0.03;
    let div: f64 = 0.0;
    let strike: f64 = 100.0;
    let expiry: f64 = 1.0;

    let (p, delta, vega, _rho, len) =
        mc_gbm_pathwise_tape(spot, vol, rate, div, strike, expiry, 16_384, 42);
    let fwd = spot * ((rate - div) * expiry).exp();
    let df = (-rate * expiry).exp();
    let (bs_p, bs_d_fwd, _, bs_vega, _, _, _, _) =
        black76_greeks(fwd, strike, vol, expiry, df, true);
    let bs_delta = bs_d_fwd * ((rate - div) * expiry).exp();

    assert!((p - bs_p).abs() < 1e-1, "p={p} bs_p={bs_p}");
    assert!(
        (delta - bs_delta).abs() < 2e-2,
        "delta={delta} bs_delta={bs_delta}"
    );
    assert!(
        (vega - bs_vega).abs() < 6e-1,
        "vega={vega} bs_vega={bs_vega}"
    );
    let prefix = mc_gbm_pathwise_tape(spot, vol, rate, div, strike, expiry, 0, 42).4;
    let single = mc_gbm_pathwise_tape(spot, vol, rate, div, strike, expiry, 1, 42).4;
    assert!(
        len > prefix && len <= 20,
        "peak tape len={len}, prefix={prefix}"
    );
    assert_eq!(len, single);
}

#[test]
fn two_pass_amc_matches_1d_pde_american_put() {
    let amc = AmcEngine {
        n_calibration_paths: 8_192,
        n_valuation_paths: 16_384,
        n_steps: 32,
        basis_degree: 3,
        seed: 123,
    };
    let (amc_put, se) = amc.price_american(105.0, 100.0, 0.20, 0.05, 1.0, false);
    let pde_put = Fd1dBlackScholesEngine::new(200, 200).price_american_ad(
        100.0,
        105.0,
        1.0,
        0.20,
        0.05,
        OptionType::Put,
    );
    let eur_put = ql_vol::black_scholes_price(100.0, 105.0, 0.20, 1.0, 0.05, 0.0, false);

    assert!(amc_put > eur_put + 0.3, "amc={amc_put} eur={eur_put}");
    assert!(
        (amc_put - pde_put).abs() < 3.5 * se + 8e-2,
        "amc={amc_put} pde={pde_put} se={se}"
    );
}

#[test]
fn amc_policy_pays_at_maturity_when_not_exercised_early() {
    let amc = AmcEngine {
        n_calibration_paths: 1,
        n_valuation_paths: 1,
        n_steps: 1,
        basis_degree: 0,
        seed: 7,
    };
    let policy = ExerciseBoundaryPolicy {
        coeffs: vec![Vec::new()],
        spot_scale: 100.0,
        in_sample_continuation: f64::INFINITY,
        is_call: true,
    };
    let (value, _) = amc.price_with_policy(&policy, 90.0, 100.0, 0.0, 0.01, 1.0, true);
    assert!((value - (100.0 - 90.0 * (-0.01_f64).exp())).abs() < 1e-12);

    let wrapped = AmcEngine {
        seed: u64::MAX,
        ..amc
    };
    let z = PhiloxRng::new(999_999).normal4(0, 1)[0];
    let expected = (100.0 * (-0.01 + 0.2 * z).exp() - 90.0).max(0.0) * (-0.01_f64).exp();
    let (price, _) = wrapped.price_with_policy(&policy, 90.0, 100.0, 0.2, 0.01, 1.0, true);
    let ad = wrapped.price_with_policy_ad(&policy, 100.0, 90.0, 0.01, 0.0, 0.2, 1.0);
    assert!((price - expected).abs() < 1e-12);
    assert_eq!(price, ad);
}

#[test]
fn burley_owen_points_are_stratified() {
    let g = BurleyOwenSobol::new(3, 17);
    let mut bins = vec![vec![0u32; 1024]; 3];
    let mut point = vec![0.0; 3];
    for i in 0..1024u32 {
        g.point_at(i, &mut point);
        for d in 0..3 {
            let b = (point[d] * 1024.0).floor() as usize;
            bins[d][b.min(1023)] += 1;
        }
    }
    assert!(bins.iter().all(|v| v.iter().all(|&x| x == 1)));
    let mut oversized = [42.0; 8];
    g.normal_point_at(0, &mut oversized);
    assert_eq!(oversized[3..], [42.0; 5]);
}

#[test]
fn rqmc_asian_returns_finite_stderr() {
    let fixing_times = (1..=16).map(|i| i as f64 / 16.0).collect::<Vec<_>>();
    let spec = AsianArithmeticRqmcSpec {
        spot: 100.0,
        strike: 100.0,
        rate: 0.03,
        div: 0.0,
        vol: 0.2,
        fixing_times: &fixing_times,
        expiry: 1.0,
        is_call: true,
        points_per_scramble: 128,
        scrambles: 4,
        seed: 19,
    };
    let (price, se) = try_price_asian_arithmetic_rqmc(&spec).expect("valid RQMC Asian inputs");
    assert!(price > 0.0 && se > 0.0 && se < price);
    let mut samples = Vec::with_capacity(2048);
    let rng = PhiloxRng::new(19);
    for p in 0..2048u64 {
        let mut log_s = 100.0f64.ln();
        let mut prev = 0.0;
        let mut sum = 0.0;
        for (j, tm) in (1..=16).map(|i| i as f64 / 16.0).enumerate() {
            let dt = tm - prev;
            log_s += (0.03 - 0.5 * 0.2 * 0.2) * dt + 0.2 * dt.sqrt() * rng.normal4(p, j as u32)[0];
            sum += log_s.exp();
            prev = tm;
        }
        samples.push(((sum / 16.0) - 100.0).max(0.0) * (-0.03f64).exp());
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let mc_se = (samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
        / (samples.len() as f64 * (samples.len() - 1) as f64))
        .sqrt();
    assert!(mc_se > se * 5.0, "rqmc_se={se} mc_se={mc_se}");
    assert!(price > 0.0, "price={price}");
}

#[test]
fn amc_rank_deficient_design_preserves_deterministic_continuations() {
    let engine = ql_mc::AmcEngine {
        n_calibration_paths: 16,
        n_valuation_paths: 16,
        n_steps: 4,
        basis_degree: 5,
        seed: 11,
    };
    let policy = engine.calibrate_policy(100.0, 80.0, 0.0, 0.0, 1.0, false);
    assert!(policy.coeffs.iter().flatten().all(|x| x.is_finite()));
    let (value, se) = engine.price_with_policy(&policy, 100.0, 80.0, 0.0, 0.0, 1.0, false);
    assert!((value - 20.0).abs() < 2e-13);
    assert!(se.abs() < 1e-13);
    assert_eq!(
        policy,
        engine.calibrate_policy(100.0, 80.0, 0.0, 0.0, 1.0, false)
    );

    // Every row of the calibration design is identical. A non-dividend
    // paying call at positive rates must wait for the final date.
    let e = AmcEngine {
        n_steps: 6,
        basis_degree: 2,
        ..engine
    };
    let p = e.calibrate_policy(100., 121., 0., 0.1, 1., true);
    let (price, error) = e.price_with_policy(&p, 100., 121., 0., 0.1, 1., true);
    let ab = e.andersen_broadie_primal_dual_bounds(&p, 121., 100., 0.1, 0., 0., 1., true, 2);
    assert_eq!(error, 0.);
    for pv in [
        p.in_sample_continuation,
        price,
        ab.lower_bound,
        ab.upper_bound,
    ] {
        assert!(
            (pv - (121. - 100. * (-0.1_f64).exp())).abs() < 2e-13,
            "{pv}"
        );
    }
}

#[test]
fn amc_t0_exercise_empty_coeffs_ad_parity_and_call_policy_flag() {
    use ql_ad::{Dual, Real};

    // 1. Deep-ITM put exercises deterministically at t = 0 with exact AD Greeks.
    let deep = AmcEngine {
        n_calibration_paths: 1_024,
        n_valuation_paths: 4_096,
        n_steps: 4,
        basis_degree: 2,
        seed: 42,
    };
    let (price, se) = deep.price_american(100.0, 10.0, 0.01, 0.20, 5.0, false);
    assert!((price - 90.0).abs() < 1e-12, "got {price}");
    assert_eq!(se, 0.0);

    let deep_policy = deep.calibrate_policy(100.0, 10.0, 0.01, 0.20, 5.0, false);
    let deep_ad = deep.price_with_policy_ad(
        &deep_policy,
        Dual::<3>::variable(10.0, 0),
        Dual::<3>::from_f64(100.0),
        Dual::<3>::variable(0.20, 1),
        Dual::<3>::from_f64(0.0),
        Dual::<3>::variable(0.01, 2),
        Dual::<3>::from_f64(5.0),
    );
    assert!((deep_ad.val - 90.0).abs() < 1e-12);
    assert!((deep_ad.d[0] - (-1.0)).abs() < 1e-12);
    assert!(deep_ad.d[1].abs() < 1e-12);
    assert!(deep_ad.d[2].abs() < 1e-12);

    // 2. OTM call with empty early regression steps: f64 and AD paths match identically and preserve is_call.
    let otm_call = AmcEngine {
        n_calibration_paths: 256,
        n_valuation_paths: 4_096,
        n_steps: 10,
        basis_degree: 3,
        seed: 7,
    };
    let call_policy = otm_call.calibrate_policy_with_div(125.0, 100.0, 0.25, 0.02, 0.06, 1.0, true);
    assert!(call_policy.is_call);
    assert!(
        call_policy.coeffs.iter().skip(1).any(|c| c.is_empty()),
        "expected empty early steps for OTM call calibration"
    );
    let (p_f64, _) =
        otm_call.price_with_policy_and_div(&call_policy, 125.0, 100.0, 0.25, 0.02, 0.06, 1.0, true);
    let p_ad_div = otm_call.price_with_policy_ad_and_div(
        &call_policy,
        100.0,
        125.0,
        0.02,
        0.06,
        0.25,
        1.0,
        true,
    );
    let p_ad = otm_call.price_with_policy_ad(&call_policy, 100.0, 125.0, 0.02, 0.06, 0.25, 1.0);
    assert!(
        (p_f64 - p_ad_div).abs() < 1e-12,
        "f64={p_f64} vs ad_div={p_ad_div}"
    );
    assert!((p_f64 - p_ad).abs() < 1e-12, "f64={p_f64} vs ad={p_ad}");
}

#[test]
fn amc_and_dual_replay_the_policy_at_the_current_spot_before_pricing() {
    let e = AmcEngine {
        n_calibration_paths: 256,
        n_valuation_paths: 2,
        n_steps: 1,
        basis_degree: 2,
        seed: 4,
    };
    let p = e.calibrate_policy(100., 110., 0.22, 0.05, 1., false);
    let payoff = |z: f64| {
        let growth = (0.05 - 0.5 * 0.22 * 0.22 + 0.22 * z).exp();
        (100. - 96. * growth).max(0.) * (-0.05_f64).exp()
    };
    let training = PhiloxRng::new(e.seed);
    let replay = (0..256)
        .map(|i| payoff(training.normal4(i, 0)[0]))
        .sum::<f64>()
        / 256.;
    let valuation = PhiloxRng::new(e.seed + 1_000_000);
    let a = payoff(valuation.normal4(0, 1)[0]);
    let b = payoff(valuation.normal4(1, 1)[0]);
    // Both the stale training spot and the two held-out paths suggest
    // exercising. Only the replayed policy can decide at the current spot.
    assert!(p.in_sample_continuation < 4. && replay > 4. && a.midpoint(b) < 4.);
    let (price, se) = e.price_with_policy(&p, 100., 96., 0.22, 0.05, 1., false);
    assert!((price - a.midpoint(b)).abs() < 1e-12);
    assert!((se - (a - b).abs() / (2. * std::f64::consts::SQRT_2)).abs() < 1e-12);
    let c = ql_ad::Dual::<1>::from_value;
    let pv = e.price_with_policy_ad(
        &p,
        ql_ad::Dual::variable(96., 0),
        c(100.),
        c(0.05),
        c(0.),
        c(0.22),
        c(1.),
    );
    assert!((pv.val - price).abs() < 1e-12);
    assert!(a > 0. && b > 0.);
    assert!((pv.d[0] - (price - 100. * (-0.05_f64).exp()) / 96.).abs() < 1e-12);

    let z = PhiloxRng::new(e.seed + 2_000_000).normal4(0, 0)[0];
    let bounds = e.andersen_broadie_primal_dual_bounds(&p, 96., 100., 0.05, 0., 0.22, 1., false, 2);
    assert!((bounds.lower_bound - payoff(z).midpoint(payoff(-z))).abs() < 1e-12);
}

#[test]
fn amc_exercise_is_invariant_to_positive_cash_units_and_engine_basis_settings() {
    let e = AmcEngine {
        n_calibration_paths: 32,
        n_valuation_paths: 8,
        n_steps: 6,
        basis_degree: 2,
        seed: 1,
    };
    let exact = (0..=6)
        .map(|k| 100. * (-0.2 * k as f64).exp() - 90. * (-0.5 * k as f64).exp())
        .fold(0., f64::max);
    for u in [1., 1e-15, 1e-17] {
        let p = e.calibrate_policy_with_div(100. * u, 90. * u, 0., 0.2, 0.5, 6., false);
        let v = e.price_with_policy_and_div(&p, 100. * u, 90. * u, 0., 0.2, 0.5, 6., false);
        let b = e.andersen_broadie_primal_dual_bounds(
            &p,
            90. * u,
            100. * u,
            0.2,
            0.5,
            0.,
            6.,
            false,
            2,
        );
        for value in [p.in_sample_continuation, v.0, b.lower_bound, b.upper_bound] {
            assert!((value / u - exact).abs() < 1e-11, "{u} {value}");
        }
    }

    // Pricing with a different engine must still evaluate the full supplied policy.
    let p = ExerciseBoundaryPolicy {
        coeffs: vec![vec![], vec![0., -200.]],
        spot_scale: 100.,
        is_call: false,
        in_sample_continuation: f64::INFINITY,
    };
    let engine = AmcEngine {
        n_steps: 2,
        basis_degree: 0,
        ..e
    };
    let (pv, _) = engine.price_with_policy(&p, 100., 70., 0., 0.05, 1., false);
    assert!((pv - (100. * (-0.05_f64).exp() - 70.)).abs() < 1e-12);
}

#[test]
fn amc_and_nested_paths_scale_growth_before_pricing_and_differentiating() {
    let (engine, _) = one_step_call();
    let (spot, strike, q) = (1e-300, 1., -720.);
    let policy = engine.calibrate_policy_with_div(strike, spot, 0., 0., q, 1., true);
    let terminal = spot * 360_f64.exp() * 360_f64.exp();
    let expected = terminal - strike;
    let (value, se) = engine.price_with_policy_and_div(&policy, strike, spot, 0., 0., q, 1., true);
    assert_eq!(se, 0.);
    for pv in [policy.in_sample_continuation, value] {
        assert!((pv / expected - 1.).abs() < 2e-15);
    }

    let c = ql_ad::Dual2::<1>::from_value;
    let q = ql_ad::Dual2::variable(q, 0);
    let ad = engine.price_with_policy_ad(&policy, c(spot), c(strike), c(0.), q, c(0.), c(1.));
    let ab = engine.andersen_broadie_primal_dual_bounds(
        &policy,
        c(spot),
        c(strike),
        c(0.),
        q,
        c(0.),
        c(1.),
        true,
        2,
    );
    for pv in [ad, ab.lower_bound, ab.upper_bound] {
        assert!((pv.val / expected - 1.).abs() < 2e-15);
        assert!((pv.d1[0] / terminal + 1.).abs() < 2e-15);
        assert!((pv.d2[0][0] / terminal - 1.).abs() < 2e-15);
    }
}

#[test]
fn amc_and_dual_rescale_rates_before_subtracting_opposite_carry() {
    let e = AmcEngine {
        n_steps: 2,
        n_valuation_paths: 4,
        n_calibration_paths: 8,
        basis_degree: 1,
        seed: 7,
    };
    let (r, q, t) = (1.6e308, -1.6e308, 1e-308);
    let p = e.calibrate_policy_with_div(100., 100., 0., r, q, t, true);
    let (v, _) = e.price_with_policy_and_div(&p, 100., 100., 0., r, q, t, true);
    let b = e.andersen_broadie_primal_dual_bounds(&p, 100., 100., r, q, 0., t, true, 2);
    let expected = 100. * ((-q * t).exp() - (-r * t).exp());
    for got in [p.in_sample_continuation, v, b.lower_bound, b.upper_bound] {
        assert!((got - expected).abs() < 1e-11, "{got} vs {expected}");
    }
}

#[test]
fn stopped_gbm_retains_nested_dividend_derivatives() {
    use ql_ad::{Dual2, Jet1, Real};
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let (engine, _) = one_step_call();
    for (s, k, q) in [(110., 100., -0.1_f64), (1e-300, 1., -720.)] {
        let policy = engine.calibrate_policy_with_div(k, s, 0., 0., q, 1., true);
        let at_expiry = s * (-q / 2.).exp() * (-q / 2.).exp();
        let y = J::variable(Jet1::variable(Dual2::variable(q, 0)));
        let ad = engine.price_with_policy_ad(&policy, c(s), c(k), c(0.), y, c(0.), c(1.));
        let bounds = engine.andersen_broadie_primal_dual_bounds(
            &policy,
            c(s),
            c(k),
            c(0.),
            y,
            c(0.),
            c(1.),
            true,
            2,
        );
        for pv in [ad, bounds.lower_bound, bounds.upper_bound] {
            assert!((pv.v.dv.d2[0][0] / at_expiry + 1.).abs() < 2e-14);
            assert!((pv.dv.dv.d2[0][0] / at_expiry - 1.).abs() < 2e-14);
        }
    }
}

#[test]
fn stopping_averages_retain_finite_active_lanes() {
    let (mut engine, policy) = one_step_call();
    let d = ql_ad::Dual::<1>::from_value;
    let spot = ql_ad::Dual {
        val: 100.,
        d: [1e308],
    };
    for n in [2, 4, 5] {
        engine.n_valuation_paths = n;
        let pv = engine.price_with_policy_ad(&policy, spot, d(1.), d(0.), d(0.), d(0.), d(1.));
        let ab = engine.andersen_broadie_primal_dual_bounds(
            &policy,
            spot,
            d(1.),
            d(0.),
            d(0.),
            d(0.),
            d(1.),
            true,
            n,
        );
        for value in [pv, ab.lower_bound, ab.upper_bound, ab.point_estimate] {
            assert_eq!(value.val, 99.);
            assert_eq!(value.d[0], 1e308);
        }
        assert_eq!(ab.duality_gap.into_parts(), d(0.).into_parts());
    }
}

#[test]
fn one_step_dual_uncertainty_depends_only_on_the_inner_draws() {
    let (mut engine, policy) = one_step_call();
    engine.n_valuation_paths = 4;
    engine.seed = 4548;
    // The drift is zero. At expiry the outer payoff cancels exactly
    // against its martingale term, leaving each conditional mean.
    let inner = PhiloxRng::new(engine.seed ^ 0x9e37_79b9_7f4a_7c15);
    let means: [f64; 4] = std::array::from_fn(|p| {
        let z = inner.normal4(1024 * p as u64 + 1, 0)[0].abs();
        0.5 * (10. * z).exp_m1()
    });
    let expected = ((means[0] + means[1]) - (means[2] + means[3])).abs() / 4.;
    let ab =
        engine.andersen_broadie_primal_dual_bounds(&policy, 1., 1., 0., -50., 10., 1., true, 2);
    assert!((ab.upper_se / expected - 1.).abs() < 1e-14);
}

#[test]
fn andersen_broadie_preserves_the_outer_gbm_strike_contact() {
    let (mut engine, policy) = one_step_call();
    engine.n_valuation_paths = 2;
    engine.seed = 0;
    let z = PhiloxRng::new(2_000_000).normal4(0, 0)[0].abs();
    let strike = 100. * (0.05 - 0.01 - 0.5 * 0.2 * 0.2 + 0.2 * z).exp();
    let c = ql_ad::Dual::<1>::from_value;
    let result = engine.andersen_broadie_primal_dual_bounds(
        &policy,
        c(100.),
        ql_ad::Dual::variable(strike, 0),
        c(0.05),
        c(0.01),
        c(0.2),
        c(1.),
        true,
        2,
    );
    assert_eq!(result.lower_bound.val, 0.);
    assert_eq!(result.lower_bound.d[0], -0.5 * (-0.05_f64).exp());
}

#[test]
fn andersen_broadie_outer_path_weights_and_nested_streams() {
    use ql_ad::Dual;

    // At zero strike and zero rates the dual process telescopes to the
    // running sum of conditional-mean deviations from the preceding spot.
    let policy = ExerciseBoundaryPolicy {
        coeffs: Vec::new(),
        spot_scale: 100.0,
        in_sample_continuation: f64::INFINITY,
        is_call: true,
    };
    for (n_steps, n_paths, n_inner) in [
        (1usize, 5usize, 2),
        (1, 1, 2),
        (2, 2, 3),
        (4, 6, 3),
        (1024, 4, 2),
        (1025, 4, 2),
    ] {
        let amc = AmcEngine {
            n_calibration_paths: 2,
            n_valuation_paths: n_paths,
            n_steps,
            basis_degree: 0,
            seed: 42,
        };
        let c = Dual::<1>::from_value;
        let result = amc.andersen_broadie_primal_dual_bounds(
            &policy,
            Dual::variable(100.0, 0),
            c(0.0),
            c(0.0),
            c(0.0),
            c(0.2),
            c(1.0),
            true,
            n_inner,
        );
        let outer = PhiloxRng::new(amc.seed + 2_000_000);
        let inner = PhiloxRng::new(amc.seed ^ 0x9e37_79b9_7f4a_7c15);
        let sigma = 0.2 / (n_steps as f64).sqrt();
        let drift = -0.5 * sigma * sigma;
        let mut lo = sample_moments::AntitheticStats::new(true);
        let mut hi = sample_moments::AntitheticStats::new(true);
        for p in 0..n_paths {
            let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
            let (mut spot, mut dual, mut best) = (100.0, 100.0, 100.0_f64);
            for k in 1..=n_steps {
                let stream = (p * n_steps.max(1024) + k) as u64;
                let z_inner = inner.normal4(stream, 0)[0];
                let mut expected = (sigma * z_inner).cosh();
                if n_inner == 3 {
                    let tail = inner.normal4(stream, 1)[0];
                    expected = (2.0 * expected + (sigma * tail).exp()) / 3.0;
                }
                dual += spot * (drift.exp() * expected - 1.0);
                best = best.max(dual);
                let z = outer.normal4((p / 2) as u64, (k - 1) as u32)[0];
                spot *= (drift + sigma * z * sign).exp();
            }
            lo.push(spot).unwrap();
            hi.push(best).unwrap();
        }
        let (lower, lower_se) = lo.finish().unwrap();
        let (upper, upper_se) = hi.finish().unwrap();
        assert!((result.lower_bound.val - lower).abs() < 1e-10);
        assert!((result.lower_bound.d[0] - lower / 100.0).abs() < 1e-12);
        assert!((result.upper_bound.val - upper.max(lower)).abs() < 1e-10);
        assert!((result.lower_se - lower_se).abs() < 1e-10);
        assert!((result.upper_se - upper_se).abs() < 1e-10);
    }
}

#[test]
fn andersen_broadie_upper_bound_ad_matches_crn_fd() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};

    let amc = AmcEngine {
        n_calibration_paths: 2_048,
        n_valuation_paths: 1_024,
        n_steps: 8,
        basis_degree: 3,
        seed: 42,
    };
    let (s0, k0, r0, q0, v0, t0) = (98.0, 100.0, 0.05, 0.0, 0.25, 1.0);
    let policy = amc.calibrate_policy_with_div(k0, s0, v0, r0, q0, t0, false);

    let ad = amc.andersen_broadie_primal_dual_bounds(
        &policy,
        Dual::<4>::variable(s0, 0),
        Dual::<4>::variable(k0, 3),
        Dual::<4>::variable(r0, 1),
        Dual::<4>::from_f64(q0),
        Dual::<4>::variable(v0, 2),
        Dual::<4>::from_f64(t0),
        false,
        16,
    );

    let hs = 1e-5;
    let hk = 1e-5;
    let hr = 1e-6;
    let hv = 1e-6;
    let up_s =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0 + hs, k0, r0, q0, v0, t0, false, 16);
    let dn_s =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0 - hs, k0, r0, q0, v0, t0, false, 16);
    let up_k =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0 + hk, r0, q0, v0, t0, false, 16);
    let dn_k =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0 - hk, r0, q0, v0, t0, false, 16);
    let up_r =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0, r0 + hr, q0, v0, t0, false, 16);
    let dn_r =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0, r0 - hr, q0, v0, t0, false, 16);
    let up_v =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0, r0, q0, v0 + hv, t0, false, 16);
    let dn_v =
        amc.andersen_broadie_primal_dual_bounds(&policy, s0, k0, r0, q0, v0 - hv, t0, false, 16);

    let fd_hi_s = (up_s.upper_bound - dn_s.upper_bound) / (2.0 * hs);
    let fd_hi_k = (up_k.upper_bound - dn_k.upper_bound) / (2.0 * hk);
    let fd_hi_r = (up_r.upper_bound - dn_r.upper_bound) / (2.0 * hr);
    let fd_hi_v = (up_v.upper_bound - dn_v.upper_bound) / (2.0 * hv);
    assert!(
        (ad.upper_bound.d[0] - fd_hi_s).abs() < 1e-5,
        "AB upper d/dS AD={} vs FD={fd_hi_s}",
        ad.upper_bound.d[0]
    );
    assert!(
        (ad.upper_bound.d[3] - fd_hi_k).abs() < 1e-5,
        "AB upper d/dK AD={} vs FD={fd_hi_k}",
        ad.upper_bound.d[3]
    );
    assert!(
        (ad.upper_bound.d[1] - fd_hi_r).abs() < 1e-4,
        "AB upper d/dr AD={} vs FD={fd_hi_r}",
        ad.upper_bound.d[1]
    );
    assert!(
        (ad.upper_bound.d[2] - fd_hi_v).abs() < 1e-4,
        "AB upper d/dvol AD={} vs FD={fd_hi_v}",
        ad.upper_bound.d[2]
    );

    // Reverse-mode TapeVar agrees with Dual<4> to machine precision.
    let guard = TapeScope::guard();
    let s_tv = TapeScope::with_active(|t| t.input(s0));
    let k_tv = TapeScope::with_active(|t| t.input(k0));
    let r_tv = TapeScope::with_active(|t| t.input(r0));
    let v_tv = TapeScope::with_active(|t| t.input(v0));
    let tv_bounds = amc.andersen_broadie_primal_dual_bounds(
        &policy,
        s_tv,
        k_tv,
        r_tv,
        TapeVar::from_f64(q0),
        v_tv,
        TapeVar::from_f64(t0),
        false,
        16,
    );
    let tape = guard.stop().expect("active ArenaTape");
    let adj = tape.gradient_from(tv_bounds.upper_bound);
    assert!((tv_bounds.upper_bound.val() - ad.upper_bound.val).abs() < 1e-12);
    assert!((adj.gradient(s_tv) - ad.upper_bound.d[0]).abs() < 1e-10);
    assert!((adj.gradient(r_tv) - ad.upper_bound.d[1]).abs() < 1e-10);
    assert!((adj.gradient(v_tv) - ad.upper_bound.d[2]).abs() < 1e-10);
    assert!((adj.gradient(k_tv) - ad.upper_bound.d[3]).abs() < 1e-10);

    // Deep-ITM put respects t = 0 exercise in both lower and upper bounds.
    let deep_policy = amc.calibrate_policy(100.0, 10.0, 0.01, 0.20, 5.0, false);
    let deep_ab = amc.andersen_broadie_primal_dual_bounds(
        &deep_policy,
        10.0,
        100.0,
        0.20,
        0.0,
        0.01,
        5.0,
        false,
        8,
    );
    assert!((deep_ab.lower_bound - 90.0).abs() < 1e-12);
    assert!(deep_ab.lower_se.abs() < 1e-12);
    assert!(deep_ab.upper_bound >= 90.0 - 1e-12);
}

#[test]
fn heston_qe_simulator_is_accurate_in_low_variance_regime() {
    let p = HestonParams {
        v0: 1e-12,
        kappa: 1.0,
        theta: 1e-12,
        sigma_v: 1e-6,
        rho: -0.5,
    };
    let sim = HestonQeSimulator::new(p, 100.0, 0.0, 0.0, 1.0, 4_096, 16, 42);
    let (price, se) = sim.price_european(100.0, true);
    let exact = ql_vol::black_scholes_price(100.0, 100.0, 1e-6, 1.0, 0.0, 0.0, true);
    assert!(
        (price - exact).abs() < 3.5 * se + 1e-7,
        "low-variance Heston QE price={price:.6e} +/- {se:.3e} vs exact={exact:.6e}"
    );
}

#[test]
fn amc_otm_calibrated_policy_reprices_across_spots_with_exact_ad_greeks() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};

    let amc = AmcEngine {
        n_calibration_paths: 16_384,
        n_valuation_paths: 32_768,
        n_steps: 24,
        basis_degree: 2,
        seed: 42,
    };
    let (strike, vol, rate, div, expiry) = (100.0, 0.22, 0.05, 0.0, 1.0);
    // Calibrate at OTM spot_train = 110.0 so policy.in_sample_continuation (~3.4) < intrinsic(96.0) = 4.0.
    let policy = amc.calibrate_policy(strike, 110.0, vol, rate, expiry, false);
    assert!(
        policy.in_sample_continuation < 4.0,
        "expected OTM training continuation < 4.0, got {}",
        policy.in_sample_continuation
    );

    let pde = Fd1dBlackScholesEngine::new(200, 200);
    for spot in [85.0, 96.0, 100.0, 110.0] {
        let (price, se) = amc.price_with_policy(&policy, strike, spot, vol, rate, expiry, false);
        let pde_ref = pde.price_american_ad(spot, strike, expiry, vol, rate, OptionType::Put);
        let intrinsic = (strike - spot).max(0.0);

        assert!(
            (price - pde_ref).abs() < 4.0 * se + 0.15,
            "spot={spot}: amc={price} +/- {se} vs pde={pde_ref}"
        );
        if spot == 96.0 {
            assert!(
                price > intrinsic + 3.0,
                "spot=96.0 must continue above intrinsic 4.0, got {price}"
            );
        }

        // Dual<2> and ArenaTape AD match CRN central FD for Delta and Vega.
        let ad = amc.price_with_policy_ad(
            &policy,
            Dual::<2>::variable(spot, 0),
            Dual::from_f64(strike),
            Dual::from_f64(rate),
            Dual::from_f64(div),
            Dual::variable(vol, 1),
            Dual::from_f64(expiry),
        );
        let guard = TapeScope::guard();
        let (s_tv, v_tv) = TapeScope::with_active(|t| (t.input(spot), t.input(vol)));
        let tv = amc.price_with_policy_ad(
            &policy,
            s_tv,
            TapeVar::from_f64(strike),
            TapeVar::from_f64(rate),
            TapeVar::from_f64(div),
            v_tv,
            TapeVar::from_f64(expiry),
        );
        let tape = guard.stop().expect("active tape");
        let grad = tape.gradient_from(tv);

        assert!((ad.val - price).abs() < 1e-12);
        assert!((tv.val() - price).abs() < 1e-12);
        assert!((grad.gradient(s_tv) - ad.d[0]).abs() < 1e-10);
        assert!((grad.gradient(v_tv) - ad.d[1]).abs() < 1e-10);

        // Use a macro CRN bump so discrete stopping-boundary flips average out
        // cleanly, and cross-check against the PDE reference Delta/Vega.
        let hs = 0.25;
        let hv = 5e-3;
        let fd_delta = (amc
            .price_with_policy(&policy, strike, spot + hs, vol, rate, expiry, false)
            .0
            - amc
                .price_with_policy(&policy, strike, spot - hs, vol, rate, expiry, false)
                .0)
            / (2.0 * hs);
        let fd_vega = (amc
            .price_with_policy(&policy, strike, spot, vol + hv, rate, expiry, false)
            .0
            - amc
                .price_with_policy(&policy, strike, spot, vol - hv, rate, expiry, false)
                .0)
            / (2.0 * hv);
        let pde_delta =
            (pde.price_american_ad(spot + 0.1, strike, expiry, vol, rate, OptionType::Put)
                - pde.price_american_ad(spot - 0.1, strike, expiry, vol, rate, OptionType::Put))
                / 0.2;
        let pde_vega =
            (pde.price_american_ad(spot, strike, expiry, vol + 1e-3, rate, OptionType::Put)
                - pde.price_american_ad(spot, strike, expiry, vol - 1e-3, rate, OptionType::Put))
                / 2e-3;
        assert!(
            (ad.d[0] - fd_delta).abs() < 3e-2,
            "spot={spot}: delta ad={} vs crn_fd={fd_delta} (pde={pde_delta})",
            ad.d[0]
        );
        assert!(
            (ad.d[0] - pde_delta).abs() < 5e-2,
            "spot={spot}: delta ad={} vs pde={pde_delta}",
            ad.d[0]
        );
        assert!(
            (ad.d[1] - fd_vega).abs() < 1.5,
            "spot={spot}: vega ad={} vs crn_fd={fd_vega} (pde={pde_vega})",
            ad.d[1]
        );
        assert!(
            (ad.d[1] - pde_vega).abs() < 2.0,
            "spot={spot}: vega ad={} vs pde={pde_vega}",
            ad.d[1]
        );
        if spot == 96.0 {
            assert!(
                ad.d[0] > -0.75 && ad.d[0] < -0.35,
                "spot=96.0 delta={}",
                ad.d[0]
            );
            assert!(ad.d[1] > 15.0, "spot=96.0 vega={}", ad.d[1]);
        }
    }
}
