use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_models::{
    BatesDoubleExpDetJumpModel, BatesDoubleExpModel, BatesParams, CosHestonEngine, HestonParams,
};
use ql_pde::{
    AdiScheme, CliquetPeriodBounds, Fd2dAmericanHestonLcpEngine, HestonPdeParams,
    KouToivanenOperator, MertonCellOperator, MertonGaussHermiteOperator, MertonQuadratureMode,
    ProportionalDividend, SinhGrid1D, SvjAdiConfig, SvjBarrierKind, SvjBarrierSpec,
    SvjCliquetConfig, SvjCliquetEngine, SvjCliquetSpec, SvjExerciseStyle, SvjJumpIntensity,
    SvjJumpLaw, SvjMcConfig, SvjPideEngine, SvjPideError, SvjPideParams, SvjQeJumpMcOracle,
    SvjRebateTiming, WingAsymptotic,
};

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-6)
}

#[test]
fn qe_oracle_keeps_black_variance_at_fast_mean_reversion() {
    let oracle = SvjQeJumpMcOracle::new(SvjMcConfig {
        n_paths: 16_000,
        steps_per_year: 4,
        seed: 42,
        antithetic: true,
    })
    .unwrap();
    let expected = ql_vol::black_scholes_price(100., 100., 0.2, 2., 0., 0., true);
    for (rho, sigma_v) in [(-0.7, 0.), (-0.9, 1e-8), (0.9, 1e-8)] {
        let params =
            SvjPideParams::bates(100., 0.04, 20., 0.04, sigma_v, rho, 0., 0., 0., -0.05, 0.12);
        let mc = oracle.price_european(&params, 100., 2., true).unwrap();
        assert!(
            (mc.price - expected).abs() < 4. * mc.std_error,
            "{mc:?} vs {expected}"
        );
    }
}

fn jump_oracle(n_paths: usize) -> SvjQeJumpMcOracle {
    SvjQeJumpMcOracle::new(SvjMcConfig {
        n_paths,
        steps_per_year: 4,
        seed: 42,
        antithetic: true,
    })
    .unwrap()
}

#[test]
fn qe_oracle_monitors_barriers_on_the_simulated_variance_clock() {
    // A knock-in with an unreachable call pays its unit rebate on survival.
    // At zero carry, log spot is W(v) - v/2 in integrated variance time.
    let mc = jump_oracle(8192);
    let tiny = SvjPideParams::bates(1., 1e-18, 0., 1e-18, 0., 0., 0., 0., 0., 0., 0.);
    let down = SvjBarrierSpec::single(
        SvjBarrierKind::DownIn,
        100.,
        1.,
        true,
        (-5e-10_f64).exp(),
        1.,
        SvjRebateTiming::RebateAtExpiry,
    )
    .unwrap();
    let result = mc.price_barrier(&tiny, &down).unwrap();
    // Reflection principle at half a standard deviation.
    assert!(
        (result.price - 0.3829249224).abs() < 5. * result.std_error,
        "{result:?}"
    );

    // Nearly all variance falls in the first step, forcing both walls to
    // matter in one bridge. Integrate the killed heat kernel over (-h, h).
    let front_loaded = SvjPideParams::bates(1., 20., 500., 0., 0., 0., 0., 0., 0., 0., 0.);
    let h = 0.16_f64;
    let double = SvjBarrierSpec::double(
        SvjBarrierKind::DoubleKnockIn,
        100.,
        1.,
        true,
        (-h).exp(),
        h.exp(),
        1.,
        SvjRebateTiming::RebateAtExpiry,
    )
    .unwrap();
    let v = front_loaded.v0 / front_loaded.kappa;
    let expected = 2. * (h / 2.).cosh() / h
        * (0..4)
            .map(|m| {
                let k = (m as f64 + 0.5) * std::f64::consts::PI / h;
                (-1_f64).powi(m) * k / (k * k + 0.25) * (-0.5 * (k * k + 0.25) * v).exp()
            })
            .sum::<f64>();
    for intensity in [0., 100.] {
        // Zero-size jumps can subdivide a bridge without changing its law.
        let p = SvjPideParams {
            intensity: SvjJumpIntensity::Constant(intensity),
            ..front_loaded.clone()
        };
        let result = mc.price_barrier(&p, &double).unwrap();
        assert!(
            (result.price - expected).abs() < 5. * result.std_error,
            "{result:?} {expected}"
        );
    }
}

#[test]
fn svj_cash_units_preserve_hits_prices_and_iteration_accuracy() {
    let adi = SvjAdiConfig {
        nx: 51,
        nv: 11,
        nt: 16,
        ..Default::default()
    };
    let engine = SvjPideEngine::new(adi).unwrap();
    let resets = SvjCliquetEngine::new(SvjCliquetConfig { adi, nz: 11 }).unwrap();
    let prices = |unit: f64| {
        let p = SvjPideParams::bates(
            100. * unit,
            0.04,
            1.5,
            0.04,
            0.3,
            -0.65,
            0.04,
            0.01,
            2.,
            -0.1,
            0.2,
        );
        let ko = SvjBarrierSpec::single(
            SvjBarrierKind::DownOut,
            100. * unit,
            1.,
            true,
            75. * unit,
            3. * unit,
            SvjRebateTiming::RebateAtHit,
        )
        .unwrap();
        let cliquet = SvjCliquetSpec::reverse_cliquet(vec![0.4, 1.], 100. * unit, 0.1, 0.).unwrap();
        let out = engine.price_barrier(&p, &ko).unwrap();
        let dec = engine.price_knockout_decomposition(&p, &ko).unwrap();
        assert!(out.jump_iterations > 2 * adi.nt && dec.jump_overshoot_rebate_pv > 0.);
        assert!(((dec.total_price - out.price) / unit).abs() < 1e-7);
        [
            out.price,
            dec.diffusion_hit_rebate_pv,
            dec.jump_overshoot_rebate_pv,
            engine
                .price_european(&p, ko.strike, 1., true)
                .unwrap()
                .price,
            engine
                .price_american(&p, ko.strike, 1., false)
                .unwrap()
                .price,
            resets.price(&p, &cliquet).unwrap().price,
        ]
        .map(|pv| pv / unit)
    };
    let reference = prices(1.);
    for scale in [1e-16, 1e-120, 1e120] {
        for (i, (a, b)) in prices(scale).into_iter().zip(reference).enumerate() {
            assert!(
                (a - b).abs() < 1e-8,
                "case {i} scale {scale:e}: {a} versus {b}"
            );
        }
    }
}

#[test]
fn deterministic_svj_prices_exercise_first_passage_and_resets_without_mesh_bias() {
    let adi = SvjAdiConfig {
        nx: 41,
        nv: 11,
        nt: 16,
        ..Default::default()
    };
    let e = SvjPideEngine::new(adi).unwrap();
    let p = SvjPideParams::bates(100., 0., 1.5, 0., 0., 0., 0.2, 0.1, 0., 0., 0.);
    let pv = e.price_european(&p, 100., 10., true).unwrap().price;
    assert!((pv - 100. * ((-1_f64).exp() - (-2_f64).exp())).abs() < 1e-12);
    // At r = 2q, the exercise maximum is at t = ln(2)/q.
    let am = e.price_american(&p, 100., 10., true).unwrap().price;
    assert!((am - 25.).abs() < 1e-12);
    // A downward proportional jump makes the pre-dividend edge optimal.
    let event = [ProportionalDividend {
        time: 4.,
        ratio: 0.65,
    }];
    let am_div = e
        .price_vanilla(&p, 100., 10., true, SvjExerciseStyle::American, &event)
        .unwrap();
    assert!((am_div.price - 100. * ((-0.4_f64).exp() - (-0.8_f64).exp())).abs() < 1e-12);

    for hit_time in [7.31, 10.] {
        let upper = p.spot * ((p.r - p.q) * hit_time).exp();
        let ko = SvjBarrierSpec::double(
            SvjBarrierKind::DoubleKnockOut,
            100.,
            10.,
            true,
            75.,
            upper,
            12.,
            SvjRebateTiming::RebateAtHit,
        )
        .unwrap();
        let rebate = ko.rebate * (-p.r * hit_time).exp();
        let dec = e.price_knockout_decomposition(&p, &ko).unwrap();
        assert_eq!((dec.jump_overshoot_rebate_pv, dec.payoff_only_pv), (0., 0.));
        assert!((dec.diffusion_hit_rebate_pv - rebate).abs() < 1e-12);
        assert!((e.price_barrier(&p, &ko).unwrap().price - rebate).abs() < 1e-12);
        assert!((jump_oracle(8).price_barrier(&p, &ko).unwrap().price - rebate).abs() < 1e-12);
        let ki = SvjBarrierSpec {
            kind: SvjBarrierKind::DoubleKnockIn,
            ..ko
        };
        assert!((e.price_barrier(&p, &ki).unwrap().price - pv).abs() < 1e-12);
    }

    let engine = SvjCliquetEngine::new(SvjCliquetConfig { adi, nz: 25 }).unwrap();
    let nap = SvjCliquetSpec::napoleon(vec![0.3, 1., 2.], 100., 0.1, 0.).unwrap();
    let known = 100. * (0.1 + 0.03_f64.exp_m1()) * (-0.4_f64).exp();
    assert!((engine.price(&p, &nap).unwrap().price - known).abs() < 1e-12);
    let zero = SvjPideParams { r: 0., q: 0., ..p };
    assert_eq!(engine.price(&zero, &nap).unwrap().price, 10.);
}

#[test]
fn european_proportional_dividends_reduce_to_a_live_spot_adjustment() {
    let e = SvjPideEngine::new(SvjAdiConfig {
        nx: 41,
        nv: 11,
        nt: 16,
        ..Default::default()
    })
    .unwrap();
    let d = Dual2::<1>::from_value;
    let p = SvjPideParams::bates(
        d(200.),
        d(0.04),
        d(1.5),
        d(0.04),
        d(0.3),
        d(-0.65),
        d(0.04),
        d(0.01),
        d(2.),
        d(-0.1),
        d(0.2),
    );
    let ratio = Dual2::variable(0.04, 0);
    let divs = [
        ProportionalDividend { time: 0.447, ratio },
        ProportionalDividend {
            time: 0.113,
            ratio: d(0.02),
        },
        ProportionalDividend {
            time: 0.857,
            ratio: d(0.03),
        },
    ];
    let adjusted = SvjPideParams {
        spot: p.spot * 0.98 * (d(1.) - ratio) * 0.97,
        ..p.clone()
    };
    let expected = e
        .price_european(&adjusted, d(100.), d(1.), true)
        .unwrap()
        .price;
    let priced = e
        .price_vanilla(&p, d(100.), d(1.), true, SvjExerciseStyle::European, &divs)
        .unwrap();
    assert_eq!(priced.price.into_parts(), expected.into_parts());
}

#[test]
fn svj_live_strike_preserves_homogeneity_and_mixed_gamma() {
    let engine = SvjPideEngine::new(SvjAdiConfig {
        nx: 51,
        nv: 11,
        nt: 16,
        ..Default::default()
    })
    .unwrap();
    let (s, k) = (95., 100.);
    let d = Dual2::<2>::from_value;
    let p = SvjPideParams::bates(
        Dual2::variable(s, 0),
        d(0.04),
        d(1.5),
        d(0.04),
        d(0.3),
        d(-0.65),
        d(0.04),
        d(0.01),
        d(1.),
        d(-0.1),
        d(0.2),
    );
    for style in [SvjExerciseStyle::European, SvjExerciseStyle::American] {
        let ad = engine
            .price_vanilla(
                &p,
                Dual2::variable(k, 1),
                d(1.),
                false,
                style,
                &[ProportionalDividend {
                    time: 0.5,
                    ratio: d(0.06),
                }],
            )
            .unwrap()
            .price;
        assert!(
            (s * ad.d1[0] + k * ad.d1[1] - ad.val).abs() < 1e-10,
            "{ad:?}"
        );
        assert!(ad.d2[1][1] > 0.);
        let reprice = |s, k| {
            let p = SvjPideParams::bates(s, 0.04, 1.5, 0.04, 0.3, -0.65, 0.04, 0.01, 1., -0.1, 0.2);
            engine
                .price_vanilla(
                    &p,
                    k,
                    1.,
                    false,
                    style,
                    &[ProportionalDividend {
                        time: 0.5,
                        ratio: 0.06,
                    }],
                )
                .unwrap()
                .price
        };
        let h = 0.02;
        let (up, down) = (reprice(s, k + h), reprice(s, k - h));
        let cross = (reprice(s + h, k + h) + reprice(s - h, k - h)
            - reprice(s + h, k - h)
            - reprice(s - h, k + h))
            / (4. * h * h);
        assert!((ad.d1[1] - (up - down) / (2. * h)).abs() < 1e-6);
        assert!((ad.d2[1][1] - (up + down - 2. * ad.val) / (h * h)).abs() < 1e-6);
        assert!((ad.d2[0][1] - cross).abs() < 1e-6);
    }
}

#[test]
fn svj_jump_hessian_and_rebate_delta_at_zero_use_the_full_equations() {
    let engine = SvjPideEngine::new(SvjAdiConfig {
        nx: 41,
        nv: 11,
        nt: 8,
        x_half_width: Some(4.),
        max_fixed_point_iters: 40,
        ..Default::default()
    })
    .unwrap();
    let params =
        |l| SvjPideParams::bates(100., 0.04, 1.5, 0.04, 0.25, -0.3, 0.04, 0.01, l, -0.2, 0.35);
    let d = Dual2::<1>::from_value;
    let x = Dual2::<1>::variable(0., 0);
    let p = |l| {
        SvjPideParams::bates(
            d(100.),
            d(0.04),
            d(1.5),
            d(0.04),
            d(0.25),
            d(-0.3),
            d(0.04),
            d(0.01),
            l,
            d(-0.2),
            d(0.35),
        )
    };
    let ad = engine
        .price_european(&p(x), d(100.), d(1.), true)
        .unwrap()
        .price;
    let value = |l| {
        engine
            .price_european(&params(l), 100., 1., true)
            .unwrap()
            .price
    };
    let h = 0.001;
    let curvature = (2. * ad.val - 5. * value(h) + 4. * value(2. * h) - value(3. * h)) / (h * h);
    assert!(
        (ad.d2[0][0] - curvature).abs() < 5e-4,
        "{ad:?} versus {curvature}"
    );

    let ki = SvjBarrierSpec::single(
        SvjBarrierKind::DownIn,
        d(100.),
        d(1.),
        true,
        75.,
        x,
        SvjRebateTiming::RebateAtExpiry,
    )
    .unwrap();
    let delta = engine.price_barrier(&p(d(2.)), &ki).unwrap().price.d1[0];
    let no_touch = |r| {
        let b = SvjBarrierSpec::single(ki.kind, 100., 1., true, 75., r, ki.rebate_timing).unwrap();
        engine.price_barrier(&params(2.), &b).unwrap().price
    };
    assert!((delta - (no_touch(1.) - no_touch(0.))).abs() < 1e-8);
}

#[test]
fn svj_knockout_strike_derivatives_match_the_absorbing_density() {
    let engine = SvjPideEngine::new(SvjAdiConfig {
        nx: 141,
        nv: 13,
        nt: 48,
        ..Default::default()
    })
    .unwrap();
    let d = Dual2::<1>::from_value;
    let p = SvjPideParams::bates(
        d(100.),
        d(0.04),
        d(0.),
        d(0.04),
        d(0.),
        d(0.),
        d(0.03),
        d(0.01),
        d(0.),
        d(0.),
        d(0.),
    );
    let b = SvjBarrierSpec::single(
        SvjBarrierKind::DownOut,
        Dual2::<1>::variable(100., 0),
        d(1.),
        true,
        85.,
        d(0.),
        SvjRebateTiming::RebateAtHit,
    )
    .unwrap();
    let ad = engine.price_barrier(&p, &b).unwrap().price;
    // At zero log drift the killed density subtracts the image at H²/S.
    let reflected = 2. * 0.85_f64.ln() / 0.2;
    let df = (-0.03_f64).exp();
    let delta = -df * (0.5 - reflected.norm_cdf());
    let gamma = df * (1. - (-0.5 * reflected * reflected).exp())
        / (20. * (2. * std::f64::consts::PI).sqrt());
    assert!((ad.d1[0] - delta).abs() < 0.003, "{ad:?} versus {delta}");
    assert!(
        (ad.d2[0][0] - gamma).abs() < 0.0007,
        "{ad:?} versus {gamma}"
    );
}

#[test]
fn qe_oracle_resolves_integrated_variance_at_tiny_mean_reversion() {
    // With kappa * theta fixed, v(t) tends to 0.04 t. Integrate each
    // interval exactly and replay the oracle's orthogonal spot draws.
    let p = SvjPideParams::bates(100., 0., 1e-16, 4e14, 0., 0., 0., 0., 0., 0., 0.);
    let rng = ql_math::PhiloxRng::new(42);
    let mut total = 0.;
    for pair in 0..8 {
        let shock: f64 = (0..8)
            .map(|s| {
                let iv = 0.04 * (s as f64 + 0.5) / 64.;
                iv.sqrt() * rng.normal4(pair, s)[1]
            })
            .sum();
        for z in [shock, -shock] {
            total += (100. * (z - 0.01).exp() - 100.).max(0.);
        }
    }
    let mc = jump_oracle(16).price_european(&p, 100., 1., true).unwrap();
    assert!(
        (mc.price - total / 16.).abs() < 1e-11,
        "{mc:?} {}",
        total / 16.
    );
}

#[test]
fn jump_oracle_keeps_the_forward_at_large_poisson_means() {
    // At 100 and 800 jumps per step a fixed jump cap or exp(-mean)
    // underflow both break the compensated stock martingale.
    for (lambda, jump) in [(400., -0.005), (3_200., 0.001)] {
        let p = SvjPideParams::bates(100., 0., 1., 0., 0., 0., 0., 0., lambda, jump, 0.);
        let mc = jump_oracle(128).price_european(&p, 1., 2., true).unwrap();
        assert!(
            mc.std_error > 0. && (mc.price - 99.).abs() < 4. * mc.std_error,
            "{mc:?}"
        );
    }
}

#[test]
fn jump_oracle_uses_the_requested_odd_path_count() {
    let p = SvjPideParams::bates(100., 0.04, 1., 0.04, 0., 0., 0., 0., 0., 0., 0.);
    let rng = ql_math::PhiloxRng::new(42);
    for n in [3, 5, 11] {
        let mut stats = ql_math::sample_moments::AntitheticStats::new(true);
        for i in 0..n {
            let z: f64 = (0..8).map(|s| rng.normal4((i / 2) as u64, s)[1]).sum();
            let shock = if i % 2 == 0 { z } else { -z };
            let spot = 100. * ((0.04_f64 / 8.).sqrt() * shock - 0.02).exp();
            stats.push((spot - 95.).max(0.)).unwrap();
        }
        let (price, error) = stats.finish().unwrap();
        let mc = jump_oracle(n).price_european(&p, 95., 1., true).unwrap();
        assert_eq!(mc.n_paths, n);
        assert!((mc.price - price).abs() < 1e-12);
        assert!((mc.std_error - error).abs() < 1e-12);
    }
}

#[test]
fn jump_oracle_differentiates_the_zero_intensity_limit() {
    let d = Dual2::<1>::from_value;
    for (jump, strike) in [(-0.2_f64, 1.), (-0.2, 95.), (0.2, 105.)] {
        let p = SvjPideParams::bates(
            d(100.),
            d(0.),
            d(1.),
            d(0.),
            d(0.),
            d(0.),
            d(0.),
            d(0.),
            Dual2::variable(0., 0),
            d(jump),
            d(0.),
        );
        let value = jump_oracle(5)
            .price_european(&p, d(strike), d(1.), true)
            .unwrap()
            .price;
        // Differentiate exp(-lambda) * sum lambda^j / j! * payoff(j).
        let spot = |j: f64| 100. * (jump * j).exp();
        let payoff = |j| (spot(j) - strike).max(0.);
        let drift = |j| {
            if spot(j) > strike {
                -jump.exp_m1() * spot(j)
            } else {
                0.
            }
        };
        let d1 = payoff(1.) - payoff(0.) + drift(0.);
        let d2 = payoff(2.) - 2. * payoff(1.) + payoff(0.) + 2. * (drift(1.) - drift(0.))
            - jump.exp_m1() * drift(0.);
        assert!((value.val() - payoff(0.)).abs() < 1e-12);
        assert!((value.d1[0] - d1).abs() < 1e-12, "{value:?} vs {d1}");
        assert!((value.d2[0][0] - d2).abs() < 1e-12, "{value:?} vs {d2}");

        // Only the second half year carries an active intensity. A one-period
        // floored return equals the call plus a constant cashflow.
        let mut p = p;
        p.intensity = SvjJumpIntensity::PiecewiseConstant {
            knot_times: vec![0.5],
            intensities: vec![d(0.), Dual2::variable(0., 0)],
        };
        let cliquet = SvjCliquetSpec::global_floored_capped_uniform(
            vec![1.],
            d(100.),
            None,
            None,
            Some(d(strike / 100. - 1.)),
            None,
        )
        .unwrap();
        let mc = jump_oracle(5);
        let ret = mc.price_cliquet(&p, &cliquet).unwrap().price;
        assert!((ret.d1[0] - 0.5 * d1).abs() < 1e-12);
        assert!((ret.d2[0][0] - 0.25 * d2).abs() < 1e-12);

        // A single jump breaches a barrier and pays 7 (1 - exp(-lambda/2)).
        let barrier = SvjBarrierSpec::double(
            SvjBarrierKind::DoubleKnockOut,
            d(200.),
            d(1.),
            true,
            90.,
            110.,
            d(7.),
            SvjRebateTiming::RebateAtHit,
        )
        .unwrap();
        let ko = mc.price_barrier(&p, &barrier).unwrap().price;
        assert!((ko.d1[0] - 3.5).abs() < 1e-12);
        assert!((ko.d2[0][0] + 1.75).abs() < 1e-12);
    }
}

#[test]
fn svj_mc_work_checks_precede_path_generation() {
    let mc = jump_oracle(3);
    let p = SvjPideParams::bates(100., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0.);
    let far = 1e30;
    let barrier = SvjBarrierSpec::single(
        SvjBarrierKind::DownOut,
        100.,
        far,
        true,
        80.,
        0.,
        SvjRebateTiming::RebateAtExpiry,
    )
    .unwrap();
    let cliquet = SvjCliquetSpec::napoleon(vec![1., far], 100., 0.1, 0.).unwrap();
    let mut huge = p.clone();
    huge.intensity = SvjJumpIntensity::Constant(far);
    for result in [
        mc.price_european(&p, 100., far, true),
        mc.price_barrier(&p, &barrier),
        mc.price_cliquet(&p, &cliquet),
        mc.price_european(&huge, 100., 1., true),
    ] {
        assert!(matches!(result, Err(SvjPideError::WorkCapExceeded { .. })));
    }
}

fn check_fd_parity(label: &str, ad: f64, fd: f64, rel_tol: f64, abs_tol: f64) {
    let diff = (ad - fd).abs();
    let bound = abs_tol.max(rel_tol * fd.abs());
    assert!(
        diff <= bound,
        "{label}: AD={ad:.10e} vs FD={fd:.10e} (diff={diff:.3e} > bound={bound:.3e})"
    );
}

// ============================================================================
// 1. Jump Operator Unit Invariants + European Bates & Kou SVJ PIDE vs Fourier
// ============================================================================

#[test]
fn intensity_integrals_retain_small_later_rates_and_slow_mean_reversion() {
    let calendar = SvjJumpIntensity::PiecewiseConstant {
        knot_times: vec![1., 2., 3.],
        intensities: vec![1e18, 0.75, 1.25, 4e19],
    };
    assert_eq!(calendar.step_average(1., 2.), 0.75);
    assert_eq!(calendar.step_average(1.5, 2.5), 1.);
    assert_eq!(calendar.max_primal(2.), 1e18);

    // Holding kappa * theta = 1 gives lambda(t) -> 0.25 + t.
    let slow = SvjJumpIntensity::MeanReverting {
        lambda0: 0.25,
        kappa_lambda: 1e-16,
        theta_lambda: 1e16,
    };
    assert_eq!(slow.at(0.), 0.25);
    assert!((slow.at(0.75) - 1.).abs() < 1e-14);
    assert!((slow.integrated_from_zero(1.5) - 1.5).abs() < 1e-14);
    assert!((slow.step_average(0.5, 1.5) - 1.25).abs() < 1e-14);
    assert!((slow.max_primal(1.) - 1.25).abs() < 1e-14);

    let d = Dual2::<1>::from_value;
    let active = SvjJumpIntensity::MeanReverting {
        lambda0: d(0.),
        kappa_lambda: Dual2::variable(0., 0),
        theta_lambda: d(4.),
    };
    let moment = active.step_average(d(1.), d(2.));
    assert_eq!(moment.val, 0.);
    assert!((moment.d1[0] - 6.).abs() < 1e-14);
    assert!((moment.d2[0][0] + 28. / 3.).abs() < 1e-14);
}

#[test]
fn merton_cells_preserve_probability_and_linear_ramps_at_tiny_sigma() {
    let nodes = [-1., 0., 1.];
    let d = Dual2::<2>::from_value;
    let phi = 1. / std::f64::consts::TAU.sqrt();
    for sigma in [1e-10, 1e-18, 1e-170, 1e-308, 1e-310] {
        let op = MertonCellOperator::new(&nodes, 0., sigma).unwrap();
        let mut out = [0.; 3];
        op.eval_slice_1d(&[1.; 3], WingAsymptotic::constant(1., 1.), &mut out);
        assert!(
            out.iter().all(|v| (v - 1.).abs() < 1e-14),
            "{sigma:e} {out:?}"
        );

        if sigma >= 1e-308 {
            // E[min(X+,1)] agrees with E[X+] to roundoff on this grid.
            let op =
                MertonCellOperator::new(&nodes, Dual2::variable(0., 0), Dual2::variable(sigma, 1))
                    .unwrap();
            let mut out = [d(0.); 3];
            op.eval_slice_1d(
                &[d(0.), d(0.), d(1.)],
                WingAsymptotic::constant(d(0.), d(1.)),
                &mut out,
            );
            let x = out[1];
            assert!((x.val / sigma - phi).abs() < 1e-14, "{sigma:e} {x:?}");
            assert_eq!(x.d1, [0.5, phi]);
            assert!((x.d2[0][0] * sigma - phi).abs() < 1e-14);
            assert_eq!(x.d2[0][1], 0.);
            assert_eq!(x.d2[1][1], 0.);
        }
    }
}

#[test]
fn merton_exponential_wing_survives_overflow_of_the_untruncated_moment() {
    // Integral of exp(x) times the N(0,40²) density on (-inf,-1),
    // and its sigma derivative, from 85-decimal direct quadrature.
    let d = Dual::<1>::from_value;
    for mode in [
        MertonQuadratureMode::AdaptiveCell,
        MertonQuadratureMode::GaussHermite(32),
    ] {
        let law = SvjJumpLaw::Merton {
            mu_j: d(0.),
            sigma_j: Dual::variable(40., 0),
        };
        let op = ql_pde::JumpOperator1D::build(&[-1., 0., 1.], &law, mode).unwrap();
        let wing = WingAsymptotic {
            b_left: d(1.),
            ..Default::default()
        };
        let mut out = [d(0.); 3];
        op.eval_slice_1d(&[d(0.); 3], wing, &mut out);
        assert!(
            (out[1].val - 0.003_663_345_271_437_66).abs() < 1e-16,
            "{mode:?} {out:?}"
        );
        assert!((out[1].d[0] + 0.00009129814501165385).abs() < 1e-17);
    }
}

#[test]
fn jump_operators_preserve_constants_exponentials_and_wings() {
    let g = SinhGrid1D::new(81, -4.0, 4.0, 0.0, 0.35);
    let nx = g.nodes.len();
    let ones = vec![1.0_f64; nx];
    let exps: Vec<f64> = g.nodes.iter().map(|&x| x.exp()).collect();

    // 1a. Kou O(N_x) Toivanen sweep.
    let (p_up, eta_up, eta_down) = (0.35_f64, 10.0_f64, 5.0_f64);
    let kou_law = SvjJumpLaw::KouDoubleExp {
        p_up,
        eta_up,
        eta_down,
    };
    let kou_op = KouToivanenOperator::new(&g.nodes, p_up, eta_up, eta_down).unwrap();
    let mut out = vec![0.0_f64; nx];
    kou_op.eval_slice_1d(&ones, WingAsymptotic::constant(1.0, 1.0), &mut out);
    for (i, &val) in out.iter().enumerate() {
        assert!(
            (val - 1.0).abs() < 1e-13,
            "Kou constant preservation failed at i={i}: {val}"
        );
    }

    // Exponential u(x) = e^x -> e^x * (1 + kappa_J).
    let expected_factor = 1.0 + kou_law.jump_compensator();
    let exp_wing = WingAsymptotic {
        a_left: 0.0,
        b_left: 1.0,
        a_right: 0.0,
        b_right: 1.0,
    };
    kou_op.eval_slice_1d(&exps, exp_wing, &mut out);
    for i in 10..nx - 10 {
        let exact = exps[i] * expected_factor;
        assert!(
            rel_err(out[i], exact) < 2e-3,
            "Kou exp test at i={i}: got={} exact={}",
            out[i],
            exact
        );
    }

    // Verify grid convergence of Kou O(N_x) sweep on u(x) = e^x (second-order in h_x).
    let g_fine = SinhGrid1D::new(161, -4.0, 4.0, 0.0, 0.35);
    let exps_fine: Vec<f64> = g_fine.nodes.iter().map(|&x| x.exp()).collect();
    let kou_fine = KouToivanenOperator::new(&g_fine.nodes, p_up, eta_up, eta_down).unwrap();
    let mut out_fine = vec![0.0_f64; g_fine.nodes.len()];
    kou_fine.eval_slice_1d(&exps_fine, exp_wing, &mut out_fine);
    let err_coarse = (out[nx / 2] - exps[nx / 2] * expected_factor).abs();
    let err_fine = (out_fine[g_fine.nodes.len() / 2]
        - exps_fine[g_fine.nodes.len() / 2] * expected_factor)
        .abs();
    assert!(
        err_fine < err_coarse * 0.35,
        "Kou O(h^2) convergence failed: coarse={err_coarse:.3e} fine={err_fine:.3e}"
    );

    // 1b. Merton adaptive-cell & Gauss-Hermite operators.
    let (mu_j, sigma_j) = (-0.08_f64, 0.16_f64);
    let merton_law = SvjJumpLaw::Merton { mu_j, sigma_j };
    let merton_factor = 1.0 + merton_law.jump_compensator();
    let cell_op = MertonCellOperator::new(&g.nodes, mu_j, sigma_j).unwrap();
    let gh_op = MertonGaussHermiteOperator::new(&g.nodes, mu_j, sigma_j, 32).unwrap();

    cell_op.eval_slice_1d(&ones, WingAsymptotic::constant(1.0, 1.0), &mut out);
    for (i, &val) in out.iter().enumerate() {
        assert!(
            (val - 1.0).abs() < 1e-13,
            "MertonCell constant preservation failed at i={i}: {val}"
        );
    }
    gh_op.eval_slice_1d(&ones, WingAsymptotic::constant(1.0, 1.0), &mut out);
    for (i, &val) in out.iter().enumerate() {
        assert!(
            (val - 1.0).abs() < 1e-12,
            "MertonGH constant preservation failed at i={i}: {val}"
        );
    }

    cell_op.eval_slice_1d(&exps, exp_wing, &mut out);
    assert!(rel_err(out[nx / 2], exps[nx / 2] * merton_factor) < 2e-3);
    gh_op.eval_slice_1d(&exps, exp_wing, &mut out);
    assert!(rel_err(out[nx / 2], exps[nx / 2] * merton_factor) < 2e-3);
}

#[test]
fn european_bates_and_kou_svj_pide_match_fourier_and_converge() {
    let spot = 100.0_f64;
    let r = 0.04;
    let q = 0.01;
    let expiry = 1.0;
    let heston = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.30,
        rho: -0.65,
    };

    // 1. Bates (Merton Gaussian) SVJ PIDE vs CosHestonEngine::price_bates across strikes & schemes.
    let bates = BatesParams {
        heston,
        lambda: 0.6,
        mu_j: -0.08,
        sigma_j: 0.15,
    };
    let bates_params = SvjPideParams::from_bates_params(&bates, spot, r, q);
    let cos = CosHestonEngine::default();
    let eng_hv = SvjPideEngine::new(SvjAdiConfig {
        nx: 91,
        nv: 31,
        nt: 60,
        scheme: AdiScheme::HundsdorferVerwer,
        ..SvjAdiConfig::default()
    })
    .unwrap();
    let eng_mcs_gh = SvjPideEngine::new(SvjAdiConfig {
        nx: 91,
        nv: 31,
        nt: 60,
        scheme: AdiScheme::ModifiedCraigSneyd,
        theta: 0.5,
        merton_quad: MertonQuadratureMode::GaussHermite(32),
        ..SvjAdiConfig::default()
    })
    .unwrap();

    for &(strike, is_call) in &[(90.0, true), (100.0, true), (110.0, true), (100.0, false)] {
        let exact = cos.price_bates(&bates, spot, strike, r, q, expiry, is_call);
        let hv_rep = eng_hv
            .price_european(&bates_params, strike, expiry, is_call)
            .unwrap();
        let mcs_rep = eng_mcs_gh
            .price_european(&bates_params, strike, expiry, is_call)
            .unwrap();
        assert!(
            rel_err(hv_rep.price, exact) < 5e-3,
            "Bates HV K={strike} call={is_call}: pide={} exact={} rel={:.4e}",
            hv_rep.price,
            exact,
            rel_err(hv_rep.price, exact)
        );
        assert!(
            rel_err(mcs_rep.price, exact) < 5e-3,
            "Bates MCS+GH K={strike} call={is_call}: pide={} exact={} rel={:.4e}",
            mcs_rep.price,
            exact,
            rel_err(mcs_rep.price, exact)
        );
        assert!(hv_rep.jump_iterations >= 60);
    }

    // 2. Kou Double-Exponential SVJ PIDE vs exact BatesDoubleExpModel::try_price_fourier.
    let kou_model = BatesDoubleExpModel::try_new(heston, 0.8, 0.35, 10.0, 5.0).unwrap();
    let kou_params = SvjPideParams::from_bates_double_exp_model(&kou_model, spot, r, q);
    for &(strike, is_call) in &[
        (90.0, true),
        (100.0, true),
        (110.0, true),
        (95.0, false),
        (105.0, false),
    ] {
        let exact = kou_model
            .try_price_fourier(spot, strike, r, q, expiry, 128, is_call)
            .unwrap();
        let rep = eng_hv
            .price_european(&kou_params, strike, expiry, is_call)
            .unwrap();
        assert!(
            rel_err(rep.price, exact) < 5e-3,
            "Kou HV K={strike} call={is_call}: pide={} exact={} rel={:.4e}",
            rep.price,
            exact,
            rel_err(rep.price, exact)
        );
    }

    // 3. Grid-refinement convergence to < 1e-3 relative error on ATM Bates & Kou calls.
    let fine_eng = SvjPideEngine::new(SvjAdiConfig {
        nx: 161,
        nv: 45,
        nt: 100,
        ..SvjAdiConfig::default()
    })
    .unwrap();
    let bates_exact = cos.price_bates(&bates, spot, 100.0, r, q, expiry, true);
    let bates_fine = fine_eng
        .price_european(&bates_params, 100.0, expiry, true)
        .unwrap()
        .price;
    assert!(
        rel_err(bates_fine, bates_exact) < 1e-3,
        "Fine Bates ATM call: pide={bates_fine} exact={bates_exact} rel={:.4e}",
        rel_err(bates_fine, bates_exact)
    );
    let kou_exact = kou_model
        .try_price_fourier(spot, 100.0, r, q, expiry, 128, true)
        .unwrap();
    let kou_fine = fine_eng
        .price_european(&kou_params, 100.0, expiry, true)
        .unwrap()
        .price;
    assert!(
        rel_err(kou_fine, kou_exact) < 1e-3,
        "Fine Kou ATM call: pide={kou_fine} exact={kou_exact} rel={:.4e}",
        rel_err(kou_fine, kou_exact)
    );

    // 4. Deterministic time-dependent MeanReverting jump intensity vs BatesDoubleExpDetJumpModel Fourier!
    let det_model = BatesDoubleExpDetJumpModel::try_new(kou_model, 1.8, 0.25).unwrap();
    let det_exact = det_model
        .try_price_fourier(spot, 100.0, r, q, expiry, 128, true)
        .unwrap();
    let mut det_params = kou_params.clone();
    det_params.intensity = SvjJumpIntensity::MeanReverting {
        lambda0: 0.8,
        kappa_lambda: 1.8,
        theta_lambda: 0.25,
    };
    let det_pide = eng_hv
        .price_european(&det_params, 100.0, expiry, true)
        .unwrap()
        .price;
    assert!(
        rel_err(det_pide, det_exact) < 5e-3,
        "Time-dependent MeanReverting Kou PIDE={det_pide} vs Fourier={det_exact}"
    );

    // PiecewiseConstant intensity vs QE+Jump MC.
    let mut pw_params = kou_params.clone();
    pw_params.intensity = SvjJumpIntensity::PiecewiseConstant {
        knot_times: vec![0.4, 0.75],
        intensities: vec![1.2, 0.3, 0.9],
    };
    let pw_pide = eng_hv
        .price_european(&pw_params, 100.0, expiry, false)
        .unwrap()
        .price;
    let mc = SvjQeJumpMcOracle::new(SvjMcConfig {
        n_paths: 40_000,
        steps_per_year: 100,
        seed: 42,
        antithetic: true,
    })
    .unwrap();
    let pw_mc = mc.price_european(&pw_params, 100.0, expiry, false).unwrap();
    assert!(
        (pw_pide - pw_mc.price).abs() <= 2.5 * pw_mc.std_error.max(0.02),
        "PiecewiseConstant Kou Put PIDE={pw_pide} vs MC={} +/- {:.4}",
        pw_mc.price,
        pw_mc.std_error
    );

    // 5. Discrete proportional dividends: exact European scale-invariance & American Call early-exercise premium.
    let divs = [ProportionalDividend {
        time: 0.5,
        ratio: 0.08,
    }];
    let eur_with_div = eng_hv
        .price_vanilla(
            &kou_params,
            100.0,
            expiry,
            true,
            SvjExerciseStyle::European,
            &divs,
        )
        .unwrap()
        .price;
    let mut scaled_params = kou_params.clone();
    scaled_params.spot = spot * (1.0 - 0.08);
    let eur_scaled = eng_hv
        .price_european(&scaled_params, 100.0, expiry, true)
        .unwrap()
        .price;
    assert!(
        (eur_with_div - eur_scaled).abs() < 0.05,
        "Proportional dividend scale invariance: div={eur_with_div} scaled={eur_scaled}"
    );
    let mut no_q_params = kou_params.clone();
    no_q_params.q = 0.0;
    let am_div_call = eng_hv
        .price_vanilla(
            &no_q_params,
            95.0,
            expiry,
            true,
            SvjExerciseStyle::American,
            &divs,
        )
        .unwrap();
    let eur_div_call = eng_hv
        .price_vanilla(
            &no_q_params,
            95.0,
            expiry,
            true,
            SvjExerciseStyle::European,
            &divs,
        )
        .unwrap();
    assert!(
        am_div_call.price > eur_div_call.price + 0.15,
        "American call with proportional dividend should exercise early: am={} eur={}",
        am_div_call.price,
        eur_div_call.price
    );
    assert_eq!(am_div_call.max_complementarity_residual, 0.0);
    assert!(am_div_call.min_lambda_lcp >= 0.0);
    assert!(am_div_call.min_constraint_slack >= 0.0);
}

// ============================================================================
// 2. Zero-Jump American LCP Parity vs Fd2dAmericanHestonLcpEngine + Certificate
// ============================================================================

#[test]
fn zero_jump_american_lcp_parity_and_svj_lcp_complementarity_certificate() {
    let hp = HestonPdeParams {
        spot: 100.0,
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.30,
        rho: -0.70,
        r: 0.05,
        q: 0.0,
    };
    let ref_lcp = Fd2dAmericanHestonLcpEngine::new(81, 31, 60, 1e-6).unwrap();
    let svj_eng = SvjPideEngine::new(SvjAdiConfig {
        nx: 81,
        nv: 31,
        nt: 60,
        scheme: AdiScheme::ModifiedCraigSneyd,
        theta: 0.5,
        fixed_point_tol: 1e-8,
        ..SvjAdiConfig::default()
    })
    .unwrap();

    // Zero-jump (lambda = 0) parity on American Put across strikes.
    let zero_jump_kou = SvjPideParams::kou_double_exp(
        hp.spot, hp.v0, hp.kappa, hp.theta, hp.sigma_v, hp.rho, hp.r, hp.q, 0.0, 0.4, 10.0, 5.0,
    );
    for &strike in &[95.0, 100.0, 110.0] {
        let ref_rep = ref_lcp
            .price_with_diagnostics(&hp, strike, 1.0, false)
            .unwrap();
        let svj_rep = svj_eng
            .price_american(&zero_jump_kou, strike, 1.0, false)
            .unwrap();
        let eur_rep = svj_eng
            .price_european(&zero_jump_kou, strike, 1.0, false)
            .unwrap();

        assert!(
            rel_err(svj_rep.price, ref_rep.price) < 5e-3,
            "Zero-jump American Put K={strike}: svj={} ref={} rel={:.4e}",
            svj_rep.price,
            ref_rep.price,
            rel_err(svj_rep.price, ref_rep.price)
        );
        assert_eq!(svj_rep.max_complementarity_residual, 0.0);
        assert!(svj_rep.min_lambda_lcp >= 0.0);
        assert!(svj_rep.max_lambda_lcp > 0.0);
        assert!(svj_rep.min_constraint_slack >= 0.0);
        assert!(svj_rep.price > eur_rep.price + 0.05);
    }

    // Zero-jump American Call with continuous dividend yield q = 0.08 > r = 0.02.
    let hp_div = HestonPdeParams {
        r: 0.02,
        q: 0.08,
        ..hp
    };
    let zero_jump_bates = SvjPideParams::bates(
        hp_div.spot,
        hp_div.v0,
        hp_div.kappa,
        hp_div.theta,
        hp_div.sigma_v,
        hp_div.rho,
        hp_div.r,
        hp_div.q,
        0.0,
        -0.05,
        0.12,
    );
    let ref_call = ref_lcp
        .price_with_diagnostics(&hp_div, 90.0, 1.0, true)
        .unwrap();
    let svj_call = svj_eng
        .price_american(&zero_jump_bates, 90.0, 1.0, true)
        .unwrap();
    assert!(
        rel_err(svj_call.price, ref_call.price) < 5e-3,
        "Zero-jump American Call: svj={} ref={}",
        svj_call.price,
        ref_call.price
    );
    assert_eq!(svj_call.max_complementarity_residual, 0.0);
    assert!(svj_call.min_lambda_lcp >= 0.0);
    assert!(svj_call.min_constraint_slack >= 0.0);

    // Non-zero jumps (Bates & Kou) Salmi-Toivanen American LCP complementarity certificate & monotonicity.
    let bates_am_p = SvjPideParams::bates(
        100.0, 0.04, 1.5, 0.04, 0.30, -0.65, 0.05, 0.0, 0.7, -0.10, 0.16,
    );
    let kou_am_p = SvjPideParams::kou_double_exp(
        100.0, 0.04, 1.5, 0.04, 0.30, -0.65, 0.05, 0.0, 0.9, 0.30, 10.0, 5.0,
    );
    for (name, p) in [("Bates", &bates_am_p), ("Kou", &kou_am_p)] {
        let am = svj_eng.price_american(p, 105.0, 1.0, false).unwrap();
        let eur = svj_eng.price_european(p, 105.0, 1.0, false).unwrap();
        assert_eq!(
            am.max_complementarity_residual, 0.0,
            "{name} American LCP complementarity must be exact 0"
        );
        assert!(am.min_lambda_lcp >= 0.0, "{name} min_lambda_lcp >= 0");
        assert!(am.max_lambda_lcp > 0.0, "{name} max_lambda_lcp > 0");
        assert!(
            am.min_constraint_slack >= 0.0,
            "{name} min_constraint_slack >= 0"
        );
        assert!(
            am.price > eur.price + 0.1,
            "{name} American Put must exceed European: am={} eur={}",
            am.price,
            eur.price
        );
        assert!(am.jump_iterations > 60);
    }
}

// ============================================================================
// 3. Single & Double SVJ Barriers with Jump-Overshoot Rebates vs QE+Jump MC
// ============================================================================

#[test]
fn svj_single_and_double_barriers_overshoot_rebates_parity_and_mc() {
    let eng = SvjPideEngine::new(SvjAdiConfig {
        nx: 91,
        nv: 29,
        nt: 60,
        scheme: AdiScheme::HundsdorferVerwer,
        ..SvjAdiConfig::default()
    })
    .unwrap();
    let mc = SvjQeJumpMcOracle::new(SvjMcConfig {
        n_paths: 48_000,
        steps_per_year: 240,
        seed: 0xBA22_1E25,
        antithetic: true,
    })
    .unwrap();

    let kou_p = SvjPideParams::kou_double_exp(
        100.0, 0.04, 1.5, 0.04, 0.28, -0.60, 0.06, 0.01, 1.0, 0.35, 9.0, 4.5,
    );
    let bates_p = SvjPideParams::bates(
        100.0, 0.04, 1.5, 0.04, 0.28, -0.60, 0.06, 0.01, 0.8, -0.07, 0.14,
    );
    let expiry = 0.75;

    // 3a. Single & Double Knock-Out with RebateAtHit and RebateAtExpiry vs QE+Jump MC (< 2.5 SE).
    let cases = [
        (
            "Kou DownOut Call RebateAtHit",
            &kou_p,
            SvjBarrierSpec::single(
                SvjBarrierKind::DownOut,
                95.0,
                expiry,
                true,
                82.0,
                12.0,
                SvjRebateTiming::RebateAtHit,
            )
            .unwrap(),
        ),
        (
            "Kou DownOut Call RebateAtExpiry",
            &kou_p,
            SvjBarrierSpec::single(
                SvjBarrierKind::DownOut,
                95.0,
                expiry,
                true,
                82.0,
                12.0,
                SvjRebateTiming::RebateAtExpiry,
            )
            .unwrap(),
        ),
        (
            "Kou UpOut Put RebateAtHit",
            &kou_p,
            SvjBarrierSpec::single(
                SvjBarrierKind::UpOut,
                105.0,
                expiry,
                false,
                120.0,
                8.0,
                SvjRebateTiming::RebateAtHit,
            )
            .unwrap(),
        ),
        (
            "Kou DoubleKO Call RebateAtHit",
            &kou_p,
            SvjBarrierSpec::double(
                SvjBarrierKind::DoubleKnockOut,
                98.0,
                expiry,
                true,
                80.0,
                125.0,
                10.0,
                SvjRebateTiming::RebateAtHit,
            )
            .unwrap(),
        ),
        (
            "Kou DoubleKO Call RebateAtExpiry",
            &kou_p,
            SvjBarrierSpec::double(
                SvjBarrierKind::DoubleKnockOut,
                98.0,
                expiry,
                true,
                80.0,
                125.0,
                10.0,
                SvjRebateTiming::RebateAtExpiry,
            )
            .unwrap(),
        ),
        (
            "Bates DoubleKO Put RebateAtHit",
            &bates_p,
            SvjBarrierSpec::double(
                SvjBarrierKind::DoubleKnockOut,
                102.0,
                expiry,
                false,
                82.0,
                124.0,
                9.0,
                SvjRebateTiming::RebateAtHit,
            )
            .unwrap(),
        ),
    ];

    let mut prices = Vec::new();
    for (name, p, spec) in &cases {
        let pide = eng.price_barrier(p, spec).unwrap().price;
        let mc_est = mc.price_barrier(p, spec).unwrap();
        let z = (pide - mc_est.price).abs() / mc_est.std_error.max(1e-6);
        assert!(
            z <= 2.5,
            "{name}: PIDE={pide:.5} vs MC={:.5} +/- {:.5} (z={z:.2})",
            mc_est.price,
            mc_est.std_error
        );
        prices.push(pide);
    }

    // RebateAtHit strictly exceeds RebateAtExpiry when r > 0 and rebate > 0.
    assert!(
        prices[0] > prices[1] + 0.05,
        "DownOut RebateAtHit ({}) must exceed RebateAtExpiry ({})",
        prices[0],
        prices[1]
    );
    assert!(
        prices[3] > prices[4] + 0.05,
        "DoubleKO RebateAtHit ({}) must exceed RebateAtExpiry ({})",
        prices[3],
        prices[4]
    );

    // 3b. Exact diffusion-hit vs jump-overshoot rebate decomposition!
    let dko_spec = cases[3].2;
    let decomp = eng.price_knockout_decomposition(&kou_p, &dko_spec).unwrap();
    assert!(
        (decomp.total_price - prices[3]).abs() < 1e-8,
        "Decomposition linearity mismatch: {} vs {}",
        decomp.total_price,
        prices[3]
    );
    assert!(
        decomp.diffusion_hit_rebate_pv > 0.1,
        "Expected positive diffusion-hit rebate PV, got {}",
        decomp.diffusion_hit_rebate_pv
    );
    assert!(
        decomp.jump_overshoot_rebate_pv > 0.1,
        "Expected strictly positive non-local jump-overshoot rebate PV, got {}",
        decomp.jump_overshoot_rebate_pv
    );

    // Exact conservation law: OneTouch(RebateAtExpiry, R) + NoTouch(R) == R * exp(-r * T)!
    let dko_exp_spec = cases[4].2;
    let dko_exp_decomp = eng
        .price_knockout_decomposition(&kou_p, &dko_exp_spec)
        .unwrap();
    let dki_exp_reb = SvjBarrierSpec {
        kind: SvjBarrierKind::DoubleKnockIn,
        ..dko_exp_spec
    };
    let dki_exp_zero = SvjBarrierSpec {
        rebate: 0.0,
        ..dki_exp_reb
    };
    let no_touch_pv = eng.price_barrier(&kou_p, &dki_exp_reb).unwrap().price
        - eng.price_barrier(&kou_p, &dki_exp_zero).unwrap().price;
    let exact_disc_reb = dko_exp_spec.rebate * (-kou_p.r * expiry).exp();
    assert!(
        (dko_exp_decomp.total_rebate_pv + no_touch_pv - exact_disc_reb).abs() < 1e-4,
        "OneTouch(RebateAtExpiry) + NoTouch == R*exp(-rT): ot={} nt={} exact={}",
        dko_exp_decomp.total_rebate_pv,
        no_touch_pv,
        exact_disc_reb
    );

    // Zero-jump decomposition has zero jump-overshoot rebate.
    let mut no_jump_p = kou_p.clone();
    no_jump_p.intensity = SvjJumpIntensity::Constant(0.0);
    let decomp_no_jump = eng
        .price_knockout_decomposition(&no_jump_p, &dko_spec)
        .unwrap();
    assert_eq!(decomp_no_jump.jump_overshoot_rebate_pv, 0.0);

    // Zero-drift pure-jump limit (v0 = theta = sigma_v = 0, r = q = 0, kappa_J = 0 via
    // p_up = 4/9, eta_up = 5, eta_down = 4): continuous diffusion hit vanishes as O(h_x) while
    // non-local jump overshoot carries virtually all rebate value!
    let pure_jump_p = SvjPideParams::kou_double_exp(
        100.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.5,
        4.0 / 9.0,
        5.0,
        4.0,
    );
    assert!(pure_jump_p.jump_law.jump_compensator().abs() < 1e-15);
    let pure_decomp = eng
        .price_knockout_decomposition(&pure_jump_p, &dko_spec)
        .unwrap();
    assert!(
        pure_decomp.jump_overshoot_rebate_pv > 2.0,
        "Pure-jump overshoot rebate must be large, got {}",
        pure_decomp.jump_overshoot_rebate_pv
    );
    assert!(
        pure_decomp.diffusion_hit_rebate_pv < 0.05 * pure_decomp.jump_overshoot_rebate_pv,
        "Pure-jump zero-drift diffusion-hit component should be negligible O(h_x) leakage: diff={} ov={}",
        pure_decomp.diffusion_hit_rebate_pv,
        pure_decomp.jump_overshoot_rebate_pv
    );

    // 3c. Exact KI + KO == Vanilla parity for Down, Up, and Double barriers (and KI vs MC).
    for (ko_kind, ki_kind, lo, hi) in [
        (
            SvjBarrierKind::DownOut,
            SvjBarrierKind::DownIn,
            Some(85.0),
            None,
        ),
        (
            SvjBarrierKind::UpOut,
            SvjBarrierKind::UpIn,
            None,
            Some(120.0),
        ),
        (
            SvjBarrierKind::DoubleKnockOut,
            SvjBarrierKind::DoubleKnockIn,
            Some(82.0),
            Some(122.0),
        ),
    ] {
        let ko_spec = SvjBarrierSpec {
            kind: ko_kind,
            strike: 100.0,
            expiry,
            is_call: true,
            lower_barrier: lo,
            upper_barrier: hi,
            rebate: 0.0,
            rebate_timing: SvjRebateTiming::RebateAtExpiry,
        };
        let ki_spec = SvjBarrierSpec {
            kind: ki_kind,
            ..ko_spec
        };
        let van = eng
            .price_european(&kou_p, 100.0, expiry, true)
            .unwrap()
            .price;
        let ko = eng.price_barrier(&kou_p, &ko_spec).unwrap().price;
        let ki_rep = eng.price_barrier(&kou_p, &ki_spec).unwrap();
        assert!(
            (ki_rep.price + ko - van).abs() < 1e-12,
            "KI + KO == Vanilla parity failed for {:?}: ki={} ko={} van={}",
            ki_kind,
            ki_rep.price,
            ko,
            van
        );
        let ki_mc = mc.price_barrier(&kou_p, &ki_spec).unwrap();
        let z = (ki_rep.price - ki_mc.price).abs() / ki_mc.std_error.max(1e-6);
        assert!(
            z <= 2.5,
            "KI {:?} PIDE={:.5} vs MC={:.5} +/- {:.5} (z={z:.2})",
            ki_kind,
            ki_rep.price,
            ki_mc.price,
            ki_mc.std_error
        );
    }

    // 3d. Constant-vol (sigma_v = 0) Kou barrier sanity check vs QE+Jump MC (< 2.5 SE).
    let const_vol_kou = SvjPideParams::kou_double_exp(
        100.0, 0.04, 0.0, 0.04, 0.0, 0.0, 0.03, 0.0, 1.0, 0.4, 10.0, 5.0,
    );
    let cv_spec = SvjBarrierSpec::single(
        SvjBarrierKind::DownOut,
        95.0,
        1.0,
        true,
        85.0,
        5.0,
        SvjRebateTiming::RebateAtHit,
    )
    .unwrap();
    let cv_pide = eng.price_barrier(&const_vol_kou, &cv_spec).unwrap().price;
    let cv_mc = mc.price_barrier(&const_vol_kou, &cv_spec).unwrap();
    let z_cv = (cv_pide - cv_mc.price).abs() / cv_mc.std_error.max(1e-6);
    assert!(
        z_cv <= 2.5,
        "Constant-vol Kou DownOut: PIDE={cv_pide:.5} vs MC={:.5} +/- {:.5} (z={z_cv:.2})",
        cv_mc.price,
        cv_mc.std_error
    );
}

// ============================================================================
// 4. Coupled (y, v; Z) Cliquet, Reverse Cliquet & Napoleon vs QE+Jump MC
// ============================================================================

#[test]
fn cliquet_reverse_cliquet_and_napoleon_match_mc_and_analytical_limits() {
    let eng = SvjCliquetEngine::new(SvjCliquetConfig {
        adi: SvjAdiConfig {
            nx: 75,
            nv: 25,
            nt: 24,
            scheme: AdiScheme::HundsdorferVerwer,
            ..SvjAdiConfig::default()
        },
        nz: 45,
    })
    .unwrap();
    let mc = SvjQeJumpMcOracle::new(SvjMcConfig {
        n_paths: 60_000,
        steps_per_year: 120,
        seed: 0xC110_3E77,
        antithetic: true,
    })
    .unwrap();

    let kou_p = SvjPideParams::kou_double_exp(
        100.0, 0.04, 1.5, 0.04, 0.30, -0.65, 0.03, 0.01, 0.8, 0.35, 10.0, 5.0,
    );
    let bates_p = SvjPideParams::bates(
        100.0, 0.04, 1.5, 0.04, 0.30, -0.65, 0.03, 0.01, 0.6, -0.07, 0.14,
    );
    let resets = vec![0.25, 0.50, 0.75, 1.00];

    // 4a. Globally Floored/Capped Cliquet (Kou & Bates).
    let cliquet_spec = SvjCliquetSpec::global_floored_capped_uniform(
        resets.clone(),
        100.0,
        Some(-0.04),
        Some(0.06),
        Some(0.0),
        Some(0.14),
    )
    .unwrap();
    for (name, p) in [("Kou Cliquet", &kou_p), ("Bates Cliquet", &bates_p)] {
        let pide = eng.price(p, &cliquet_spec).unwrap().price;
        let mc_est = mc.price_cliquet(p, &cliquet_spec).unwrap();
        let z = (pide - mc_est.price).abs() / mc_est.std_error.max(1e-6);
        assert!(
            z <= 2.5,
            "{name}: PIDE={pide:.5} vs MC={:.5} +/- {:.5} (z={z:.2})",
            mc_est.price,
            mc_est.std_error
        );
    }

    // 4b. Reverse Cliquet (Kou & Bates).
    let rev_spec = SvjCliquetSpec::reverse_cliquet(resets.clone(), 100.0, 0.22, 0.0).unwrap();
    for (name, p) in [
        ("Kou ReverseCliquet", &kou_p),
        ("Bates ReverseCliquet", &bates_p),
    ] {
        let pide = eng.price(p, &rev_spec).unwrap().price;
        let mc_est = mc.price_cliquet(p, &rev_spec).unwrap();
        let z = (pide - mc_est.price).abs() / mc_est.std_error.max(1e-6);
        assert!(
            z <= 2.5,
            "{name}: PIDE={pide:.5} vs MC={:.5} +/- {:.5} (z={z:.2})",
            mc_est.price,
            mc_est.std_error
        );
    }

    // 4c. Napoleon (Kou & Bates).
    let nap_spec = SvjCliquetSpec::napoleon(resets.clone(), 100.0, 0.14, 0.0).unwrap();
    for (name, p) in [("Kou Napoleon", &kou_p), ("Bates Napoleon", &bates_p)] {
        let pide = eng.price(p, &nap_spec).unwrap().price;
        let mc_est = mc.price_cliquet(p, &nap_spec).unwrap();
        let z = (pide - mc_est.price).abs() / mc_est.std_error.max(1e-6);
        assert!(
            z <= 2.5,
            "{name}: PIDE={pide:.5} vs MC={:.5} +/- {:.5} (z={z:.2})",
            mc_est.price,
            mc_est.std_error
        );
    }

    // 4d. Unclipped global-bound Cliquet sanity checks!
    // (i) Constant-vol Kou locally-clipped, globally-unclipped Cliquet vs exact sum of
    //     M independent 1-period Fourier call spreads.
    let cv_heston = HestonParams {
        v0: 0.04,
        kappa: 0.0,
        theta: 0.04,
        sigma_v: 0.0,
        rho: 0.0,
    };
    let cv_kou_model = BatesDoubleExpModel::try_new(cv_heston, 0.8, 0.35, 10.0, 5.0).unwrap();
    let cv_kou_p = SvjPideParams::from_bates_double_exp_model(&cv_kou_model, 100.0, 0.03, 0.01);
    let (lo, hi) = (-0.04_f64, 0.05_f64);
    let unclipped_global_spec = SvjCliquetSpec::global_floored_capped_uniform(
        resets.clone(),
        100.0,
        Some(lo),
        Some(hi),
        None,
        None,
    )
    .unwrap();
    let pide_unclipped = eng.price(&cv_kou_p, &unclipped_global_spec).unwrap().price;
    let dt = 0.25;
    let c_lo = cv_kou_model
        .try_price_fourier(1.0, 1.0 + lo, 0.03, 0.01, dt, 128, true)
        .unwrap();
    let c_hi = cv_kou_model
        .try_price_fourier(1.0, 1.0 + hi, 0.03, 0.01, dt, 128, true)
        .unwrap();
    let exact_per_period = lo + (0.03 * dt).exp() * (c_lo - c_hi);
    let exact_unclipped = 100.0 * (-0.03 * 1.0_f64).exp() * 4.0 * exact_per_period;
    assert!(
        (pide_unclipped - exact_unclipped).abs() < 0.05,
        "Unclipped global-bound Cliquet: PIDE={pide_unclipped:.6} vs exact Fourier sum={exact_unclipped:.6}"
    );

    // (ii) Fully unclipped Cliquet (no local or global bounds) matches exact model-independent
    //      analytical forward return sum: N * exp(-r*T) * sum_m (exp((r - q)*dt_m) - 1).
    let fully_unclipped = SvjCliquetSpec::global_floored_capped_uniform(
        resets.clone(),
        100.0,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let pide_linear = eng.price(&kou_p, &fully_unclipped).unwrap().price;
    let exact_linear = 100.0 * (-0.03_f64).exp() * 4.0 * ((0.03_f64 - 0.01) * 0.25).exp_m1();
    assert!(
        (pide_linear - exact_linear).abs() < 0.05,
        "Fully unclipped Cliquet: PIDE={pide_linear:.6} vs exact={exact_linear:.6}"
    );

    // (iii) Single-period Napoleon matches exact Fourier call + discounted floor.
    let nap1 = SvjCliquetSpec::napoleon(vec![0.5], 100.0, 0.10, 0.02).unwrap();
    let nap1_pide = eng.price(&kou_p, &nap1).unwrap().price;
    let kou_heston = HestonParams {
        v0: kou_p.v0,
        kappa: kou_p.kappa,
        theta: kou_p.theta,
        sigma_v: kou_p.sigma_v,
        rho: kou_p.rho,
    };
    let kou_model_ref = BatesDoubleExpModel::try_new(kou_heston, 0.8, 0.35, 10.0, 5.0).unwrap();
    let k_eq = 1.0 + 0.02 - 0.10;
    let call_ref = kou_model_ref
        .try_price_fourier(1.0, k_eq, 0.03, 0.01, 0.5, 128, true)
        .unwrap();
    let exact_nap1 = 100.0 * (0.02 * (-0.03 * 0.5_f64).exp() + call_ref);
    assert!(
        (nap1_pide - exact_nap1).abs() < 0.05,
        "1-period Napoleon: PIDE={nap1_pide:.6} vs exact={exact_nap1:.6}"
    );
}

// ============================================================================
// 5. Full <T: Real> Dual, Dual2, TapeVar Sensitivities + TapeScope Rollback
// ============================================================================

#[test]
fn ad_dual_dual2_tapevar_parity_vs_central_fd_across_all_engines() {
    let eng = SvjPideEngine::new(SvjAdiConfig {
        nx: 41,
        nv: 17,
        nt: 20,
        scheme: AdiScheme::HundsdorferVerwer,
        fixed_point_tol: 1e-11,
        ..SvjAdiConfig::default()
    })
    .unwrap();

    // --- 5a. Kou SVJ European: Dual<7> & TapeVar vs central FD across
    //         [spot, v0, sigma_v, rho, lambda, eta_up, eta_down] ---
    let base = [100.0_f64, 0.04, 0.30, -0.65, 0.75, 10.0, 5.0];
    let bumps = [1e-3, 1e-5, 1e-4, 1e-4, 1e-4, 1e-3, 1e-3];
    let names = [
        "spot", "v0", "sigma_v", "rho", "lambda", "eta_up", "eta_down",
    ];

    let eval_kou_eur = |x: [f64; 7]| -> f64 {
        let p = SvjPideParams::kou_double_exp(
            x[0], x[1], 1.5, 0.04, x[2], x[3], 0.04, 0.01, x[4], 0.35, x[5], x[6],
        );
        eng.price_european(&p, 100.0, 0.75, true).unwrap().price
    };
    let p_dual = SvjPideParams::kou_double_exp(
        Dual::<7>::variable(base[0], 0),
        Dual::<7>::variable(base[1], 1),
        Dual::from_value(1.5),
        Dual::from_value(0.04),
        Dual::<7>::variable(base[2], 2),
        Dual::<7>::variable(base[3], 3),
        Dual::from_value(0.04),
        Dual::from_value(0.01),
        Dual::<7>::variable(base[4], 4),
        Dual::from_value(0.35),
        Dual::<7>::variable(base[5], 5),
        Dual::<7>::variable(base[6], 6),
    );
    let dual_rep = eng
        .price_european(
            &p_dual,
            Dual::from_value(100.0),
            Dual::from_value(0.75),
            true,
        )
        .unwrap();

    // Reverse-mode TapeVar adjoints for all 7 parameters simultaneously!
    let tape_grads = {
        let guard = TapeScope::guard_with_capacity(1 << 20);
        let vars: [TapeVar<f64>; 7] =
            std::array::from_fn(|k| TapeScope::with_active(|t| t.input(base[k])));
        let p_tv = SvjPideParams::kou_double_exp(
            vars[0],
            vars[1],
            TapeVar::from_f64(1.5),
            TapeVar::from_f64(0.04),
            vars[2],
            vars[3],
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(0.01),
            vars[4],
            TapeVar::from_f64(0.35),
            vars[5],
            vars[6],
        );
        let tv_rep = eng
            .price_european(
                &p_tv,
                TapeVar::from_f64(100.0),
                TapeVar::from_f64(0.75),
                true,
            )
            .unwrap();
        let adj = TapeScope::gradient_from(tv_rep.price);
        let grads = vars.map(|v| adj.gradient(v));
        if let Some(mut t) = guard.stop() {
            t.clear();
        }
        grads
    };

    for k in 0..7 {
        let mut xp = base;
        let mut xm = base;
        xp[k] += bumps[k];
        xm[k] -= bumps[k];
        let fd = (eval_kou_eur(xp) - eval_kou_eur(xm)) / (2.0 * bumps[k]);
        check_fd_parity(
            &format!("Kou European Dual d/d({})", names[k]),
            dual_rep.price.d[k],
            fd,
            5e-4,
            1e-6,
        );
        assert!(
            (tape_grads[k] - dual_rep.price.d[k]).abs()
                <= 1e-10 * (1.0 + dual_rep.price.d[k].abs()),
            "Kou European TapeVar vs Dual mismatch for {}: tv={} dual={}",
            names[k],
            tape_grads[k],
            dual_rep.price.d[k]
        );
    }

    // --- 5b. Dual2<4> second-order sensitivities (Gamma, Volga, Vanna, d2V/dlambda^2, d2V/deta_down^2) ---
    let p_d2 = SvjPideParams::kou_double_exp(
        Dual2::<4>::variable(base[0], 0),
        Dual2::<4>::variable(base[1], 1),
        Dual2::from_value(1.5),
        Dual2::from_value(0.04),
        Dual2::from_value(base[2]),
        Dual2::from_value(base[3]),
        Dual2::from_value(0.04),
        Dual2::from_value(0.01),
        Dual2::<4>::variable(base[4], 2),
        Dual2::from_value(0.35),
        Dual2::from_value(base[5]),
        Dual2::<4>::variable(base[6], 3),
    );
    let d2_price = eng
        .price_european(
            &p_d2,
            Dual2::from_value(100.0),
            Dual2::from_value(0.75),
            true,
        )
        .unwrap()
        .price;
    let f0 = eval_kou_eur(base);
    for &(lane, base_idx, h) in &[
        (0usize, 0usize, 1e-2),
        (1, 1, 1e-4),
        (2, 4, 1e-3),
        (3, 6, 2e-3),
    ] {
        let mut xp = base;
        let mut xm = base;
        xp[base_idx] += h;
        xm[base_idx] -= h;
        let fd2 = (eval_kou_eur(xp) - 2.0 * f0 + eval_kou_eur(xm)) / (h * h);
        check_fd_parity(
            &format!("Kou European Dual2 d2/d({})^2", names[base_idx]),
            d2_price.d2[lane][lane],
            fd2,
            2e-3,
            1e-5,
        );
    }
    // Cross-derivative Vanna: d^2 V / (dS dv0).
    let (hs, hv) = (1e-2, 1e-4);
    let eval_sv = |ds: f64, dv: f64| {
        let mut x = base;
        x[0] += ds;
        x[1] += dv;
        eval_kou_eur(x)
    };
    let fd_vanna = (eval_sv(hs, hv) - eval_sv(hs, -hv) - eval_sv(-hs, hv) + eval_sv(-hs, -hv))
        / (4.0 * hs * hv);
    check_fd_parity(
        "Kou European Dual2 Vanna",
        d2_price.d2[0][1],
        fd_vanna,
        2e-3,
        1e-5,
    );

    // --- 5c. Bates (Merton) European + American Put LCP + Double Barrier Dual vs central FD ---
    let eval_bates = |spot: f64, lam: f64, mu_j: f64, sig_j: f64| -> f64 {
        let p = SvjPideParams::bates(
            spot, 0.04, 1.5, 0.04, 0.30, -0.60, 0.04, 0.01, lam, mu_j, sig_j,
        );
        eng.price_european(&p, 100.0, 0.75, false).unwrap().price
    };
    let bates_d = SvjPideParams::bates(
        Dual::<4>::variable(100.0, 0),
        Dual::from_value(0.04),
        Dual::from_value(1.5),
        Dual::from_value(0.04),
        Dual::from_value(0.30),
        Dual::from_value(-0.60),
        Dual::from_value(0.04),
        Dual::from_value(0.01),
        Dual::<4>::variable(0.6, 1),
        Dual::<4>::variable(-0.08, 2),
        Dual::<4>::variable(0.15, 3),
    );
    let bates_d_rep = eng
        .price_european(
            &bates_d,
            Dual::from_value(100.0),
            Dual::from_value(0.75),
            false,
        )
        .unwrap();
    let fd_b_s =
        (eval_bates(100.001, 0.6, -0.08, 0.15) - eval_bates(99.999, 0.6, -0.08, 0.15)) / 2e-3;
    let fd_b_l =
        (eval_bates(100.0, 0.6001, -0.08, 0.15) - eval_bates(100.0, 0.5999, -0.08, 0.15)) / 2e-4;
    let fd_b_m =
        (eval_bates(100.0, 0.6, -0.0799, 0.15) - eval_bates(100.0, 0.6, -0.0801, 0.15)) / 2e-4;
    let fd_b_sj =
        (eval_bates(100.0, 0.6, -0.08, 0.1501) - eval_bates(100.0, 0.6, -0.08, 0.1499)) / 2e-4;
    check_fd_parity("Bates spot", bates_d_rep.price.d[0], fd_b_s, 1e-3, 1e-6);
    check_fd_parity("Bates lambda", bates_d_rep.price.d[1], fd_b_l, 1e-3, 1e-6);
    check_fd_parity("Bates mu_j", bates_d_rep.price.d[2], fd_b_m, 1e-3, 1e-6);
    check_fd_parity("Bates sigma_j", bates_d_rep.price.d[3], fd_b_sj, 1e-3, 1e-6);

    // American Put LCP Dual vs FD.
    let eval_am = |spot: f64, lam: f64| -> f64 {
        let p = SvjPideParams::kou_double_exp(
            spot, 0.04, 1.5, 0.04, 0.30, -0.65, 0.05, 0.0, lam, 0.35, 10.0, 5.0,
        );
        eng.price_american(&p, 102.0, 0.75, false).unwrap().price
    };
    let am_d_p = SvjPideParams::kou_double_exp(
        Dual::<2>::variable(100.0, 0),
        Dual::from_value(0.04),
        Dual::from_value(1.5),
        Dual::from_value(0.04),
        Dual::from_value(0.30),
        Dual::from_value(-0.65),
        Dual::from_value(0.05),
        Dual::from_value(0.0),
        Dual::<2>::variable(0.75, 1),
        Dual::from_value(0.35),
        Dual::from_value(10.0),
        Dual::from_value(5.0),
    );
    let am_d_rep = eng
        .price_american(
            &am_d_p,
            Dual::from_value(102.0),
            Dual::from_value(0.75),
            false,
        )
        .unwrap();
    let fd_am_s = (eval_am(100.002, 0.75) - eval_am(99.998, 0.75)) / 4e-3;
    let fd_am_l = (eval_am(100.0, 0.7505) - eval_am(100.0, 0.7495)) / 1e-3;
    check_fd_parity(
        "American Put spot",
        am_d_rep.price.d[0],
        fd_am_s,
        2e-3,
        1e-5,
    );
    check_fd_parity(
        "American Put lambda",
        am_d_rep.price.d[1],
        fd_am_l,
        2e-3,
        1e-5,
    );

    // Double Barrier with RebateAtHit Dual vs FD.
    let eval_bar = |spot: f64, reb: f64, lam: f64| -> f64 {
        let p = SvjPideParams::kou_double_exp(
            spot, 0.04, 1.5, 0.04, 0.28, -0.60, 0.05, 0.01, lam, 0.35, 9.0, 4.5,
        );
        let sp = SvjBarrierSpec::double(
            SvjBarrierKind::DoubleKnockOut,
            98.0,
            0.5,
            true,
            82.0,
            122.0,
            reb,
            SvjRebateTiming::RebateAtHit,
        )
        .unwrap();
        eng.price_barrier(&p, &sp).unwrap().price
    };
    let bar_p_d = SvjPideParams::kou_double_exp(
        Dual::<3>::variable(100.0, 0),
        Dual::from_value(0.04),
        Dual::from_value(1.5),
        Dual::from_value(0.04),
        Dual::from_value(0.28),
        Dual::from_value(-0.60),
        Dual::from_value(0.05),
        Dual::from_value(0.01),
        Dual::<3>::variable(0.9, 2),
        Dual::from_value(0.35),
        Dual::from_value(9.0),
        Dual::from_value(4.5),
    );
    let bar_sp_d = SvjBarrierSpec::double(
        SvjBarrierKind::DoubleKnockOut,
        Dual::from_value(98.0),
        Dual::from_value(0.5),
        true,
        82.0,
        122.0,
        Dual::<3>::variable(10.0, 1),
        SvjRebateTiming::RebateAtHit,
    )
    .unwrap();
    let bar_d_rep = eng.price_barrier(&bar_p_d, &bar_sp_d).unwrap();
    check_fd_parity(
        "Barrier spot",
        bar_d_rep.price.d[0],
        (eval_bar(100.002, 10.0, 0.9) - eval_bar(99.998, 10.0, 0.9)) / 4e-3,
        1e-3,
        1e-5,
    );
    check_fd_parity(
        "Barrier rebate",
        bar_d_rep.price.d[1],
        (eval_bar(100.0, 10.002, 0.9) - eval_bar(100.0, 9.998, 0.9)) / 4e-3,
        1e-3,
        1e-5,
    );
    check_fd_parity(
        "Barrier lambda",
        bar_d_rep.price.d[2],
        (eval_bar(100.0, 10.0, 0.9005) - eval_bar(100.0, 10.0, 0.8995)) / 1e-3,
        1e-3,
        1e-5,
    );

    // --- 5d. Cliquet caps & floors AD (Dual<4> + TapeVar + Dual2 vs central FD) ---
    let clq_eng = SvjCliquetEngine::new(SvjCliquetConfig {
        adi: SvjAdiConfig {
            nx: 35,
            nv: 13,
            nt: 10,
            fixed_point_tol: 1e-11,
            ..SvjAdiConfig::default()
        },
        nz: 25,
    })
    .unwrap();
    let clq_base = [-0.041_f64, 0.061, 0.012, 0.118]; // local_floor, local_cap, global_floor, global_cap
    let clq_names = ["local_floor", "local_cap", "global_floor", "global_cap"];
    let clq_resets = vec![0.5, 1.0];

    let eval_clq = |c: [f64; 4]| -> f64 {
        let p = SvjPideParams::kou_double_exp(
            100.0, 0.04, 1.5, 0.04, 0.28, -0.60, 0.03, 0.01, 0.7, 0.35, 10.0, 5.0,
        );
        let sp = SvjCliquetSpec::global_floored_capped_uniform(
            clq_resets.clone(),
            100.0,
            Some(c[0]),
            Some(c[1]),
            Some(c[2]),
            Some(c[3]),
        )
        .unwrap();
        clq_eng.price(&p, &sp).unwrap().price
    };
    let clq_p_d = SvjPideParams::kou_double_exp(
        Dual::<4>::from_value(100.0),
        Dual::from_value(0.04),
        Dual::from_value(1.5),
        Dual::from_value(0.04),
        Dual::from_value(0.28),
        Dual::from_value(-0.60),
        Dual::from_value(0.03),
        Dual::from_value(0.01),
        Dual::from_value(0.7),
        Dual::from_value(0.35),
        Dual::from_value(10.0),
        Dual::from_value(5.0),
    );
    let clq_sp_d = SvjCliquetSpec::global_floored_capped_uniform(
        clq_resets.clone(),
        Dual::from_value(100.0),
        Some(Dual::<4>::variable(clq_base[0], 0)),
        Some(Dual::<4>::variable(clq_base[1], 1)),
        Some(Dual::<4>::variable(clq_base[2], 2)),
        Some(Dual::<4>::variable(clq_base[3], 3)),
    )
    .unwrap();
    let clq_d_rep = clq_eng.price(&clq_p_d, &clq_sp_d).unwrap();

    let clq_tv_grads = {
        let guard = TapeScope::guard_with_capacity(1 << 20);
        let vars: [TapeVar<f64>; 4] =
            std::array::from_fn(|k| TapeScope::with_active(|t| t.input(clq_base[k])));
        let p_tv = SvjPideParams::kou_double_exp(
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(1.5),
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(0.28),
            TapeVar::from_f64(-0.60),
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(0.7),
            TapeVar::from_f64(0.35),
            TapeVar::from_f64(10.0),
            TapeVar::from_f64(5.0),
        );
        let sp_tv = SvjCliquetSpec::global_floored_capped_uniform(
            clq_resets.clone(),
            TapeVar::from_f64(100.0),
            Some(vars[0]),
            Some(vars[1]),
            Some(vars[2]),
            Some(vars[3]),
        )
        .unwrap();
        let rep = clq_eng.price(&p_tv, &sp_tv).unwrap();
        let adj = TapeScope::gradient_from(rep.price);
        let grads = vars.map(|v| adj.gradient(v));
        if let Some(mut t) = guard.stop() {
            t.clear();
        }
        grads
    };

    for k in 0..4 {
        let h = 1e-4;
        let mut cp = clq_base;
        let mut cm = clq_base;
        cp[k] += h;
        cm[k] -= h;
        let fd = (eval_clq(cp) - eval_clq(cm)) / (2.0 * h);
        check_fd_parity(
            &format!("Cliquet Dual d/d({})", clq_names[k]),
            clq_d_rep.price.d[k],
            fd,
            5e-3,
            1e-4,
        );
        assert!(
            (clq_tv_grads[k] - clq_d_rep.price.d[k]).abs()
                <= 1e-9 * (1.0 + clq_d_rep.price.d[k].abs()),
            "Cliquet TapeVar vs Dual mismatch for {}: tv={} dual={}",
            clq_names[k],
            clq_tv_grads[k],
            clq_d_rep.price.d[k]
        );
    }

    // Dual2<2> second-order sensitivities wrt (v0, lambda) on Cliquet (Volga, jump convexity, cross).
    let eval_clq_vl = |v0: f64, lam: f64| -> f64 {
        let p = SvjPideParams::kou_double_exp(
            100.0, v0, 1.5, 0.04, 0.28, -0.60, 0.03, 0.01, lam, 0.35, 10.0, 5.0,
        );
        let sp = SvjCliquetSpec::global_floored_capped_uniform(
            clq_resets.clone(),
            100.0,
            Some(clq_base[0]),
            Some(clq_base[1]),
            Some(clq_base[2]),
            Some(clq_base[3]),
        )
        .unwrap();
        clq_eng.price(&p, &sp).unwrap().price
    };
    let clq_p_d2 = SvjPideParams::kou_double_exp(
        Dual2::<2>::from_value(100.0),
        Dual2::<2>::variable(0.04, 0),
        Dual2::from_value(1.5),
        Dual2::from_value(0.04),
        Dual2::from_value(0.28),
        Dual2::from_value(-0.60),
        Dual2::from_value(0.03),
        Dual2::from_value(0.01),
        Dual2::<2>::variable(0.7, 1),
        Dual2::from_value(0.35),
        Dual2::from_value(10.0),
        Dual2::from_value(5.0),
    );
    let clq_sp_d2 = SvjCliquetSpec::global_floored_capped_uniform(
        clq_resets.clone(),
        Dual2::from_value(100.0),
        Some(Dual2::from_value(clq_base[0])),
        Some(Dual2::from_value(clq_base[1])),
        Some(Dual2::from_value(clq_base[2])),
        Some(Dual2::from_value(clq_base[3])),
    )
    .unwrap();
    let clq_d2 = clq_eng.price(&clq_p_d2, &clq_sp_d2).unwrap().price;
    let c0 = eval_clq_vl(0.04, 0.7);
    let hv = 1e-4;
    let hl = 1e-3;
    let fd2_v0 = (eval_clq_vl(0.04 + hv, 0.7) - 2.0 * c0 + eval_clq_vl(0.04 - hv, 0.7)) / (hv * hv);
    let fd2_lam =
        (eval_clq_vl(0.04, 0.7 + hl) - 2.0 * c0 + eval_clq_vl(0.04, 0.7 - hl)) / (hl * hl);
    let fd2_cross = (eval_clq_vl(0.04 + hv, 0.7 + hl)
        - eval_clq_vl(0.04 + hv, 0.7 - hl)
        - eval_clq_vl(0.04 - hv, 0.7 + hl)
        + eval_clq_vl(0.04 - hv, 0.7 - hl))
        / (4.0 * hv * hl);
    check_fd_parity(
        "Cliquet Dual2 d2/dv0^2",
        clq_d2.d2[0][0],
        fd2_v0,
        5e-3,
        1e-4,
    );
    check_fd_parity(
        "Cliquet Dual2 d2/dlam^2",
        clq_d2.d2[1][1],
        fd2_lam,
        5e-3,
        1e-4,
    );
    check_fd_parity(
        "Cliquet Dual2 d2/(dv0 dlam)",
        clq_d2.d2[0][1],
        fd2_cross,
        5e-3,
        1e-4,
    );

    // Reverse Cliquet and Napoleon Dual<2> (coupon, global_floor) vs central FD.
    let rc_p_d = SvjPideParams::kou_double_exp(
        Dual::<2>::from_value(100.0),
        Dual::from_value(0.04),
        Dual::from_value(1.5),
        Dual::from_value(0.04),
        Dual::from_value(0.28),
        Dual::from_value(-0.60),
        Dual::from_value(0.03),
        Dual::from_value(0.01),
        Dual::from_value(0.7),
        Dual::from_value(0.35),
        Dual::from_value(10.0),
        Dual::from_value(5.0),
    );
    let rc_sp_d = SvjCliquetSpec::reverse_cliquet(
        clq_resets.clone(),
        Dual::from_value(100.0),
        Dual::<2>::variable(0.183, 0),
        Dual::<2>::variable(0.011, 1),
    )
    .unwrap();
    let rc_d = clq_eng.price(&rc_p_d, &rc_sp_d).unwrap().price;
    let eval_rc = |coup: f64, gf: f64| -> f64 {
        let p = SvjPideParams::kou_double_exp(
            100.0, 0.04, 1.5, 0.04, 0.28, -0.60, 0.03, 0.01, 0.7, 0.35, 10.0, 5.0,
        );
        let sp = SvjCliquetSpec::reverse_cliquet(clq_resets.clone(), 100.0, coup, gf).unwrap();
        clq_eng.price(&p, &sp).unwrap().price
    };
    let h_rc = 1e-4;
    check_fd_parity(
        "ReverseCliquet coupon",
        rc_d.d[0],
        (eval_rc(0.183 + h_rc, 0.011) - eval_rc(0.183 - h_rc, 0.011)) / (2.0 * h_rc),
        5e-3,
        1e-4,
    );
    check_fd_parity(
        "ReverseCliquet global_floor",
        rc_d.d[1],
        (eval_rc(0.183, 0.011 + h_rc) - eval_rc(0.183, 0.011 - h_rc)) / (2.0 * h_rc),
        5e-3,
        1e-4,
    );

    let nap_sp_d = SvjCliquetSpec::napoleon(
        clq_resets.clone(),
        Dual::from_value(100.0),
        Dual::<2>::variable(0.133, 0),
        Dual::<2>::variable(0.011, 1),
    )
    .unwrap();
    let nap_d = clq_eng.price(&rc_p_d, &nap_sp_d).unwrap().price;
    let eval_nap = |coup: f64, gf: f64| -> f64 {
        let p = SvjPideParams::kou_double_exp(
            100.0, 0.04, 1.5, 0.04, 0.28, -0.60, 0.03, 0.01, 0.7, 0.35, 10.0, 5.0,
        );
        let sp = SvjCliquetSpec::napoleon(clq_resets.clone(), 100.0, coup, gf).unwrap();
        clq_eng.price(&p, &sp).unwrap().price
    };
    check_fd_parity(
        "Napoleon coupon",
        nap_d.d[0],
        (eval_nap(0.133 + h_rc, 0.011) - eval_nap(0.133 - h_rc, 0.011)) / (2.0 * h_rc),
        5e-3,
        1e-4,
    );
    check_fd_parity(
        "Napoleon global_floor",
        nap_d.d[1],
        (eval_nap(0.133, 0.011 + h_rc) - eval_nap(0.133, 0.011 - h_rc)) / (2.0 * h_rc),
        5e-3,
        1e-4,
    );
}

#[test]
fn failure_contracts_work_caps_and_tape_rollback_invariance() {
    let eng = SvjPideEngine::default();
    let clq_eng = SvjCliquetEngine::default();
    let mc = SvjQeJumpMcOracle::default();

    // 1. Work-cap and config validation.
    let huge_cfg = SvjAdiConfig {
        nx: 2_000,
        nv: 1_000,
        nt: 100,
        ..SvjAdiConfig::default()
    };
    assert!(matches!(
        SvjPideEngine::new(huge_cfg),
        Err(SvjPideError::WorkCapExceeded { .. })
    ));
    let overflow_cfg = SvjAdiConfig {
        nx: usize::MAX,
        nv: 10,
        nt: 10,
        ..SvjAdiConfig::default()
    };
    assert!(matches!(
        SvjPideEngine::new(overflow_cfg),
        Err(SvjPideError::WorkCapExceeded { .. })
    ));
    let bad_theta_cfg = SvjAdiConfig {
        theta: 0.49,
        ..SvjAdiConfig::default()
    };
    assert!(matches!(
        SvjPideEngine::new(bad_theta_cfg),
        Err(SvjPideError::InvalidParameters(_))
    ));
    let bad_grid_cfg = SvjAdiConfig {
        nx: 3,
        ..SvjAdiConfig::default()
    };
    assert!(matches!(
        SvjPideEngine::new(bad_grid_cfg),
        Err(SvjPideError::InvalidGrid(_))
    ));

    // 2. Non-finite Dual tangent lane rejection.
    let mut bad_dual_p = SvjPideParams::kou_double_exp(
        Dual::<1>::variable(100.0, 0),
        Dual::from_value(0.04),
        Dual::from_value(1.5),
        Dual::from_value(0.04),
        Dual::from_value(0.30),
        Dual::from_value(-0.6),
        Dual::from_value(0.03),
        Dual::from_value(0.0),
        Dual::from_value(0.5),
        Dual::from_value(0.4),
        Dual::from_value(10.0),
        Dual::from_value(5.0),
    );
    bad_dual_p.spot.d[0] = f64::NAN;
    assert!(matches!(
        eng.price_european(
            &bad_dual_p,
            Dual::from_value(100.0),
            Dual::from_value(1.0),
            true
        ),
        Err(SvjPideError::InvalidParameters(_))
    ));

    // 3. TapeScope::rollback_on_err exact tape-length invariance across EVERY fallible <T: Real> entry point!
    let guard = TapeScope::guard_with_capacity(4096);
    let s_tv = TapeScope::with_active(|t| t.input(100.0));
    let k_tv = TapeScope::with_active(|t| t.input(100.0));
    let lam_tv = TapeScope::with_active(|t| t.input(0.5));
    let snap = TapeScope::with_active(|t| t.len());

    // (a) Invalid Kou eta_up <= 1 in price_european & price_american.
    let bad_eta_p = SvjPideParams::kou_double_exp(
        s_tv,
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.5),
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(0.3),
        TapeVar::from_f64(-0.6),
        TapeVar::from_f64(0.03),
        TapeVar::from_f64(0.0),
        lam_tv,
        TapeVar::from_f64(0.4),
        TapeVar::from_f64(1.0), // invalid: must be > 1
        TapeVar::from_f64(5.0),
    );
    assert!(
        eng.price_european(&bad_eta_p, k_tv, TapeVar::from_f64(1.0), true)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(
        eng.price_american(&bad_eta_p, k_tv, TapeVar::from_f64(1.0), false)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // (b) Invalid discrete dividend in price_vanilla.
    let valid_p_tv = SvjPideParams::kou_double_exp(
        s_tv,
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.5),
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(0.3),
        TapeVar::from_f64(-0.6),
        TapeVar::from_f64(0.03),
        TapeVar::from_f64(0.0),
        lam_tv,
        TapeVar::from_f64(0.4),
        TapeVar::from_f64(10.0),
        TapeVar::from_f64(5.0),
    );
    let bad_div = [ProportionalDividend {
        time: 1.5, // >= expiry
        ratio: TapeVar::from_f64(0.05),
    }];
    assert!(
        eng.price_vanilla(
            &valid_p_tv,
            k_tv,
            TapeVar::from_f64(1.0),
            true,
            SvjExerciseStyle::European,
            &bad_div,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // (c) Invalid barrier spec (L >= U) in price_barrier & price_knockout_decomposition.
    let bad_bar_spec = SvjBarrierSpec {
        kind: SvjBarrierKind::DoubleKnockOut,
        strike: k_tv,
        expiry: TapeVar::from_f64(1.0),
        is_call: true,
        lower_barrier: Some(120.0),
        upper_barrier: Some(80.0),
        rebate: TapeVar::from_f64(5.0),
        rebate_timing: SvjRebateTiming::RebateAtHit,
    };
    assert!(eng.price_barrier(&valid_p_tv, &bad_bar_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    let ki_for_decomp = SvjBarrierSpec {
        kind: SvjBarrierKind::DownIn,
        strike: k_tv,
        expiry: TapeVar::from_f64(1.0),
        is_call: true,
        lower_barrier: Some(85.0),
        upper_barrier: None,
        rebate: TapeVar::from_f64(0.0),
        rebate_timing: SvjRebateTiming::RebateAtHit,
    };
    assert!(
        eng.price_knockout_decomposition(&valid_p_tv, &ki_for_decomp)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // (d) Invalid Cliquet bounds (local_floor > local_cap) in SvjCliquetEngine::price.
    let bad_clq_spec = SvjCliquetSpec {
        reset_times: vec![0.5, 1.0],
        notional: TapeVar::from_f64(100.0),
        contract: ql_pde::SvjCliquetContract::GlobalFlooredCapped {
            period_bounds: vec![
                CliquetPeriodBounds::bounded(TapeVar::from_f64(0.08), TapeVar::from_f64(0.02)),
                CliquetPeriodBounds::bounded(TapeVar::from_f64(-0.04), TapeVar::from_f64(0.05)),
            ],
            global_floor: Some(TapeVar::from_f64(0.0)),
            global_cap: Some(TapeVar::from_f64(0.15)),
        },
    };
    assert!(clq_eng.price(&valid_p_tv, &bad_clq_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // (e) Mid-computation error path: Merton sigma_j = 0 with active TapeVar lane triggers
    //     rollback AFTER validation & grid setup have executed.
    let sig_zero_tv = TapeScope::with_active(|t| t.input(0.0));
    let snap2 = TapeScope::with_active(|t| t.len());
    let mid_err_p = SvjPideParams::bates(
        s_tv,
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.5),
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(0.3),
        TapeVar::from_f64(-0.6),
        TapeVar::from_f64(0.03),
        TapeVar::from_f64(0.0),
        lam_tv,
        TapeVar::from_f64(-0.05),
        sig_zero_tv,
    );
    assert!(
        eng.price_european(&mid_err_p, k_tv, TapeVar::from_f64(1.0), true)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);

    // (f) Companion MC oracle error paths also preserve tape length.
    assert!(
        mc.price_european(&bad_eta_p, k_tv, TapeVar::from_f64(1.0), true)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);
    assert!(mc.price_barrier(&valid_p_tv, &bad_bar_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);
    assert!(mc.price_cliquet(&valid_p_tv, &bad_clq_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);

    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn adversarial_regressions_calendar_theta_ki_positivity_cliquet_gh_lcp_and_mc_ad() {
    use ql_ad::Dual;
    use ql_pde::{
        KouToivanenOperator, MertonCellOperator, MertonGaussHermiteOperator, MertonQuadratureMode,
        ProportionalDividend, SvjAdiConfig, SvjBarrierKind, SvjBarrierSpec, SvjCliquetConfig,
        SvjCliquetContract, SvjCliquetEngine, SvjCliquetSpec, SvjJumpIntensity, SvjMcConfig,
        SvjPideEngine, SvjPideError, SvjPideParams, SvjQeJumpMcOracle, SvjRebateTiming,
    };

    // 1. HIGH-1: Exact AD calendar theta dV/dT with PiecewiseConstant intensity and dividends.
    let eng_theta = SvjPideEngine::new(SvjAdiConfig {
        nx: 51,
        nv: 17,
        nt: 24,
        ..SvjAdiConfig::default()
    })
    .unwrap();
    let pw_intensity = SvjJumpIntensity::PiecewiseConstant {
        knot_times: vec![0.4],
        intensities: vec![3.0, 0.0],
    };
    let make_pw = |t_exp: f64| {
        let mut p = SvjPideParams::kou_double_exp(
            100.0, 0.04, 1.5, 0.04, 0.25, -0.5, 0.03, 0.01, 0.0, 0.4, 8.0, 6.0,
        );
        p.intensity = pw_intensity.clone();
        eng_theta
            .price_european(&p, 100.0, t_exp, true)
            .unwrap()
            .price
    };
    let h = 1e-4;
    let fd_theta = (make_pw(1.0 + h) - make_pw(1.0 - h)) / (2.0 * h);
    let mut p_d = SvjPideParams::kou_double_exp(
        Dual::<1>::from_value(100.0),
        Dual::<1>::from_value(0.04),
        Dual::<1>::from_value(1.5),
        Dual::<1>::from_value(0.04),
        Dual::<1>::from_value(0.25),
        Dual::<1>::from_value(-0.5),
        Dual::<1>::from_value(0.03),
        Dual::<1>::from_value(0.01),
        Dual::<1>::from_value(0.0),
        Dual::<1>::from_value(0.4),
        Dual::<1>::from_value(8.0),
        Dual::<1>::from_value(6.0),
    );
    p_d.intensity = SvjJumpIntensity::PiecewiseConstant {
        knot_times: vec![0.4],
        intensities: vec![Dual::<1>::from_value(3.0), Dual::<1>::from_value(0.0)],
    };
    let ad_theta = eng_theta
        .price_european(
            &p_d,
            Dual::<1>::from_value(100.0),
            Dual::<1>::variable(1.0, 0),
            true,
        )
        .unwrap()
        .price
        .d[0];
    assert!(
        (ad_theta - fd_theta).abs() < 5e-3,
        "HIGH-1 PiecewiseConstant calendar theta AD={ad_theta} vs FD={fd_theta}"
    );
    let divs_f = [ProportionalDividend {
        time: 0.5,
        ratio: 0.06,
    }];
    let divs_d = [ProportionalDividend {
        time: 0.5,
        ratio: Dual::<1>::from_value(0.06),
    }];
    let p_div_f = SvjPideParams::kou_double_exp(
        100.0, 0.04, 1.5, 0.04, 0.25, -0.5, 0.03, 0.0, 0.5, 0.4, 8.0, 6.0,
    );
    let fd_div_theta = (eng_theta
        .price_vanilla(
            &p_div_f,
            100.0,
            1.0 + h,
            true,
            ql_pde::SvjExerciseStyle::European,
            &divs_f,
        )
        .unwrap()
        .price
        - eng_theta
            .price_vanilla(
                &p_div_f,
                100.0,
                1.0 - h,
                true,
                ql_pde::SvjExerciseStyle::European,
                &divs_f,
            )
            .unwrap()
            .price)
        / (2.0 * h);
    let mut p_div_d = p_d.clone();
    p_div_d.q = Dual::<1>::from_value(0.0);
    p_div_d.intensity = SvjJumpIntensity::Constant(Dual::<1>::from_value(0.5));
    let ad_div_theta = eng_theta
        .price_vanilla(
            &p_div_d,
            Dual::<1>::from_value(100.0),
            Dual::<1>::variable(1.0, 0),
            true,
            ql_pde::SvjExerciseStyle::European,
            &divs_d,
        )
        .unwrap()
        .price
        .d[0];
    assert!(
        (ad_div_theta - fd_div_theta).abs() < 5e-3,
        "HIGH-1 Dividend calendar theta AD={ad_div_theta} vs FD={fd_div_theta}"
    );

    // 2. HIGH-2: Wide-corridor DoubleKnockIn stays non-negative and accurately anchored at strike.
    let p_wide = SvjPideParams::kou_double_exp(
        100.0, 0.01, 0.0, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 10.0, 5.0,
    );
    let dki_wide = SvjBarrierSpec::double(
        SvjBarrierKind::DoubleKnockIn,
        100.0,
        0.1,
        true,
        20.0,
        530.0,
        0.0,
        SvjRebateTiming::RebateAtExpiry,
    )
    .unwrap();
    let dki_rep = SvjPideEngine::default()
        .price_barrier(&p_wide, &dki_wide)
        .unwrap();
    assert!(
        dki_rep.price >= 0.0 && dki_rep.price < 1e-4,
        "HIGH-2 wide-corridor DoubleKnockIn must be non-negative and near zero, got {}",
        dki_rep.price
    );
    let dko_wide = SvjBarrierSpec {
        kind: SvjBarrierKind::DoubleKnockOut,
        ..dki_wide
    };
    let dko_rep = SvjPideEngine::default()
        .price_barrier(&p_wide, &dko_wide)
        .unwrap();
    assert!((dki_rep.price + dko_rep.price - dki_rep.vanilla_price.unwrap()).abs() < 1e-12);

    // 3. HIGH-3: Non-uniform reset periods & Napoleon high-floor kink resolved cleanly.
    let clq_eng = SvjCliquetEngine::new(SvjCliquetConfig {
        adi: SvjAdiConfig {
            nx: 41,
            nv: 11,
            nt: 16,
            ..SvjAdiConfig::default()
        },
        nz: 25,
    })
    .unwrap();
    let nap_hi_kink = SvjCliquetSpec {
        reset_times: vec![1.95, 2.00],
        notional: 100.0,
        contract: SvjCliquetContract::Napoleon {
            coupon: -2.5,
            global_floor: 0.5,
        },
    };
    let p_nap = SvjPideParams::kou_double_exp(
        100.0, 0.16, 1.0, 0.16, 0.3, -0.4, 0.02, 0.0, 0.4, 0.7, 2.0, 5.0,
    );
    let nap_rep = clq_eng.price(&p_nap, &nap_hi_kink).unwrap();
    assert!(
        nap_rep.price > 0.5 * 100.0 * (-0.02 * 2.0_f64).exp() + 1e-3,
        "HIGH-3 Napoleon with kink = 3.0 must retain above-floor option value, got {}",
        nap_rep.price
    );

    // 4. HIGH-4: MertonGaussHermiteOperator smooth barrier overshoot rebate & live mu_j/sigma_j AD.
    let eng_gh = SvjPideEngine::new(SvjAdiConfig {
        nx: 41,
        nv: 11,
        nt: 16,
        merton_quad: MertonQuadratureMode::GaussHermite(24),
        ..SvjAdiConfig::default()
    })
    .unwrap();
    let bar_merton = SvjBarrierSpec::single(
        SvjBarrierKind::DownOut,
        100.0,
        0.5,
        true,
        85.0,
        10.0,
        SvjRebateTiming::RebateAtHit,
    )
    .unwrap();
    let p_m_ad = SvjPideParams::bates(
        Dual::<2>::from_value(100.0),
        Dual::<2>::from_value(0.04),
        Dual::<2>::from_value(1.5),
        Dual::<2>::from_value(0.04),
        Dual::<2>::from_value(0.25),
        Dual::<2>::from_value(-0.5),
        Dual::<2>::from_value(0.03),
        Dual::<2>::from_value(0.0),
        Dual::<2>::from_value(1.2),
        Dual::<2>::variable(-0.08, 0),
        Dual::<2>::variable(0.18, 1),
    );
    let bar_ad_spec = SvjBarrierSpec::single(
        SvjBarrierKind::DownOut,
        Dual::<2>::from_value(100.0),
        Dual::<2>::from_value(0.5),
        true,
        85.0,
        Dual::<2>::from_value(10.0),
        SvjRebateTiming::RebateAtHit,
    )
    .unwrap();
    let gh_ad = eng_gh
        .price_knockout_decomposition(&p_m_ad, &bar_ad_spec)
        .unwrap();
    let eval_ov = |mu_j: f64, sig_j: f64| {
        let pm = SvjPideParams::bates(
            100.0, 0.04, 1.5, 0.04, 0.25, -0.5, 0.03, 0.0, 1.2, mu_j, sig_j,
        );
        eng_gh
            .price_knockout_decomposition(&pm, &bar_merton)
            .unwrap()
            .jump_overshoot_rebate_pv
    };
    let fd_mu = (eval_ov(-0.08 + 1e-4, 0.18) - eval_ov(-0.08 - 1e-4, 0.18)) / 2e-4;
    let fd_sig = (eval_ov(-0.08, 0.18 + 1e-4) - eval_ov(-0.08, 0.18 - 1e-4)) / 2e-4;
    assert!(
        gh_ad.jump_overshoot_rebate_pv.d[0].abs() > 1e-2
            && (gh_ad.jump_overshoot_rebate_pv.d[0] - fd_mu).abs() < 2e-3,
        "HIGH-4 MertonGH overshoot AD d/d(mu_j)={} vs FD={fd_mu}",
        gh_ad.jump_overshoot_rebate_pv.d[0]
    );
    assert!(
        gh_ad.jump_overshoot_rebate_pv.d[1].abs() > 1e-2
            && (gh_ad.jump_overshoot_rebate_pv.d[1] - fd_sig).abs() < 2e-3,
        "HIGH-4 MertonGH overshoot AD d/d(sigma_j)={} vs FD={fd_sig}",
        gh_ad.jump_overshoot_rebate_pv.d[1]
    );

    // 5. HIGH-5: Non-convergent fixed-point returns ConvergenceFailure; zero-jump American LCP takes 1 pass/step.
    let eng_bad_fp = SvjPideEngine::new(SvjAdiConfig {
        nx: 25,
        nv: 9,
        nt: 8,
        max_fixed_point_iters: 1,
        ..SvjAdiConfig::default()
    })
    .unwrap();
    let err_fp = eng_bad_fp
        .price_european(&p_div_f, 100.0, 1.0, true)
        .unwrap_err();
    assert!(
        matches!(err_fp, SvjPideError::ConvergenceFailure { .. }),
        "HIGH-5 expected ConvergenceFailure with max_fixed_point_iters=1 and active jumps, got {err_fp:?}"
    );
    let mut p_zero_lam = p_div_f.clone();
    p_zero_lam.intensity = SvjJumpIntensity::Constant(0.0);
    let am_zero_lam = eng_theta
        .price_american(&p_zero_lam, 100.0, 1.0, false)
        .unwrap();
    assert_eq!(
        am_zero_lam.max_step_iterations, 1,
        "HIGH-5 zero-jump American LCP must not stagnate across inner passes"
    );

    // 6. MEDIUM-1: SvjQeJumpMcOracle unbiased AD wrt lambda and Kou p_up on deep-ITM call (true deriv == 0).
    let mc = SvjQeJumpMcOracle::new(SvjMcConfig {
        n_paths: 4096,
        steps_per_year: 12,
        seed: 0xABCD,
        antithetic: true,
    })
    .unwrap();
    let p_mc_ad = SvjPideParams::kou_double_exp(
        Dual::<2>::from_value(100.0),
        Dual::<2>::from_value(0.02),
        Dual::<2>::from_value(1.5),
        Dual::<2>::from_value(0.02),
        Dual::<2>::from_value(0.15),
        Dual::<2>::from_value(-0.3),
        Dual::<2>::from_value(0.0),
        Dual::<2>::from_value(0.0),
        Dual::<2>::variable(1.0, 0),
        Dual::<2>::variable(0.4, 1),
        Dual::<2>::from_value(8.0),
        Dual::<2>::from_value(6.0),
    );
    let deep_itm = mc
        .price_european(
            &p_mc_ad,
            Dual::<2>::from_value(0.01),
            Dual::<2>::from_value(0.5),
            true,
        )
        .unwrap()
        .price;
    assert!(
        deep_itm.d[0].abs() < 1.5 && deep_itm.d[1].abs() < 1.5,
        "MEDIUM-1 MC deep-ITM call derivatives wrt (lambda, p_up) should vanish in expectation (not -S0*kappa*T), got d_lam={}, d_p={}",
        deep_itm.d[0],
        deep_itm.d[1]
    );

    // 7. MEDIUM-3, MEDIUM-4 & LOW-1: Direct jump operator rollback/validation, high v0 > 5,
    //    concentration bounds, and subnormal expiry guard.
    let guard = TapeScope::guard_with_capacity(64);
    let eta_bad = TapeScope::with_active(|t| t.input(0.8));
    let sig_bad = TapeScope::with_active(|t| t.input(-0.1));
    let snap = TapeScope::with_active(|t| t.len());
    assert!(
        KouToivanenOperator::new(
            &[-1.0, 0.0, 1.0],
            TapeVar::from_f64(0.5),
            eta_bad,
            TapeVar::from_f64(5.0)
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(MertonCellOperator::new(&[-1.0, 0.0, 1.0], TapeVar::from_f64(0.0), sig_bad).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(
        MertonGaussHermiteOperator::new(
            &[-1.0, 0.0, 0.0],
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(0.1),
            12
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    if let Some(mut t) = guard.stop() {
        t.clear();
    }

    let mut p_high_v = p_div_f.clone();
    p_high_v.v0 = 6.0;
    let hi_v_res = eng_theta
        .price_european(&p_high_v, 100.0, 0.5, true)
        .unwrap();
    assert!(hi_v_res.price.is_finite() && hi_v_res.price > 20.0);

    let sub_exp = eng_theta
        .price_american(&p_div_f, 95.0, 1e-320, true)
        .unwrap();
    assert!((sub_exp.price - 5.0).abs() < 1e-12);

    assert!(
        SvjPideEngine::new(SvjAdiConfig {
            x_concentration: 1e-300,
            ..SvjAdiConfig::default()
        })
        .is_err()
    );
}

#[test]
fn qe_mc_small_and_zero_vol_of_vol_martingale_and_dual_parity_and_boundary_guards() {
    use ql_ad::Dual;
    use ql_pde::{
        ProportionalDividend, SvjAdiConfig, SvjBarrierKind, SvjBarrierSpec, SvjExerciseStyle,
        SvjMcConfig, SvjPideEngine, SvjPideError, SvjPideParams, SvjQeJumpMcOracle,
        SvjRebateTiming,
    };

    let mc = SvjQeJumpMcOracle::new(SvjMcConfig {
        n_paths: 4096,
        steps_per_year: 24,
        seed: 0x2026_519A,
        antithetic: true,
    })
    .unwrap();
    let expiry = 1.0_f64;
    let strike_fwd = 1e-6_f64;
    let strike_otm = 110.0_f64;
    let exact_disc_fwd = 100.0 * (-0.01 * expiry).exp() - strike_fwd * (-0.03 * expiry).exp();

    let eval_f64 = |sigma_v: f64, rho: f64, strike: f64| {
        let p = SvjPideParams::bates(
            100.0, 0.09, 2.0, 0.04, sigma_v, rho, 0.03, 0.01, 0.0, 0.0, 0.0,
        );
        mc.price_european(&p, strike, expiry, true).unwrap()
    };

    let base_otm = eval_f64(0.0, -0.7, strike_otm);
    for &sv in &[0.0, 1e-11, 1e-8, 1e-6] {
        let fwd_est = eval_f64(sv, -0.7, strike_fwd);
        assert!(
            fwd_est.price.is_finite()
                && (fwd_est.price - exact_disc_fwd).abs() < 4.0 * fwd_est.std_error + 0.05,
            "QE MC forward bias at sigma_v={sv:e}: got {}, exact={exact_disc_fwd}, se={}",
            fwd_est.price,
            fwd_est.std_error
        );
        let otm_est = eval_f64(sv, -0.7, strike_otm);
        assert!(
            otm_est.price.is_finite() && (otm_est.price - base_otm.price).abs() < 1e-4,
            "QE MC OTM call jump at sigma_v={sv:e}: got {}, base={}",
            otm_est.price,
            base_otm.price
        );
    }

    // Smooth Dual tangents across sigma_v = 0 when v0 != theta and rho = -0.7.
    let p_dual = SvjPideParams::bates(
        Dual::<2>::from_value(100.0),
        Dual::<2>::from_value(0.09),
        Dual::<2>::from_value(2.0),
        Dual::<2>::from_value(0.04),
        Dual::<2>::variable(0.0, 0),
        Dual::<2>::variable(-0.7, 1),
        Dual::<2>::from_value(0.03),
        Dual::<2>::from_value(0.01),
        Dual::<2>::from_value(0.0),
        Dual::<2>::from_value(0.0),
        Dual::<2>::from_value(0.0),
    );
    let dual_est = mc
        .price_european(
            &p_dual,
            Dual::<2>::from_value(strike_otm),
            Dual::<2>::from_value(expiry),
            true,
        )
        .unwrap();
    assert!(
        (dual_est.price.val() - base_otm.price).abs() < 1e-12,
        "Dual primal mismatch at sigma_v=0: dual={}, f64={}",
        dual_est.price.val(),
        base_otm.price
    );
    let eps_sv = 1e-5;
    let fd_sv = (eval_f64(eps_sv, -0.7, strike_otm).price - base_otm.price) / eps_sv;
    assert!(
        dual_est.price.d[0].is_finite()
            && dual_est.price.d[0].abs() > 0.1
            && (dual_est.price.d[0] - fd_sv).abs() < 5e-3,
        "QE MC dP/d(sigma_v) at sigma_v=0 mismatch: ad={}, fd={fd_sv}",
        dual_est.price.d[0]
    );
    let eps_rho = 1e-5;
    let fd_rho = (eval_f64(0.0, -0.7 + eps_rho, strike_otm).price
        - eval_f64(0.0, -0.7 - eps_rho, strike_otm).price)
        / (2.0 * eps_rho);
    assert!(
        dual_est.price.d[1].is_finite() && (dual_est.price.d[1] - fd_rho).abs() < 5e-3,
        "QE MC dP/d(rho) at sigma_v=0 mismatch: ad={}, fd={fd_rho}",
        dual_est.price.d[1]
    );

    // LOW-5: Dividend schedule boundary & spacing validation.
    let eng = SvjPideEngine::new(SvjAdiConfig {
        nx: 31,
        nv: 9,
        nt: 8,
        ..SvjAdiConfig::default()
    })
    .unwrap();
    let p_div = SvjPideParams::bates(100.0, 0.04, 1.5, 0.04, 0.25, -0.5, 0.03, 0.0, 0.0, 0.0, 0.0);
    for bad_divs in [
        vec![ProportionalDividend {
            time: 1e-12,
            ratio: 0.05,
        }],
        vec![ProportionalDividend {
            time: 1.0 - 1e-12,
            ratio: 0.05,
        }],
        vec![
            ProportionalDividend {
                time: 0.5,
                ratio: 0.03,
            },
            ProportionalDividend {
                time: 0.5 + 5e-12,
                ratio: 0.03,
            },
        ],
    ] {
        let err = eng
            .price_vanilla(
                &p_div,
                100.0,
                1.0,
                true,
                SvjExerciseStyle::European,
                &bad_divs,
            )
            .unwrap_err();
        assert!(
            matches!(err, SvjPideError::InvalidParameters(_)),
            "expected InvalidParameters for near-endpoint/near-duplicate dividend {bad_divs:?}, got {err:?}"
        );
    }

    // LOW-5: Early-exit MC payoff finiteness guard on breached barrier with overflow discount.
    let p_ovf = SvjPideParams::bates(
        80.0, 0.04, 1.5, 0.04, 0.25, -0.5, -1000.0, 0.0, 0.0, 0.0, 0.0,
    );
    let bar_ovf = SvjBarrierSpec::single(
        SvjBarrierKind::DownOut,
        100.0,
        1.0,
        true,
        85.0,
        10.0,
        SvjRebateTiming::RebateAtExpiry,
    )
    .unwrap();
    let err_ovf = mc.price_barrier(&p_ovf, &bar_ovf).unwrap_err();
    assert!(
        matches!(err_ovf, SvjPideError::NonFiniteResult(_)),
        "expected NonFiniteResult on breached barrier rebate overflow, got {err_ovf:?}"
    );
}

#[test]
fn invisible_merton_jumps_reduce_to_the_same_diffusion_grid() {
    let adi = SvjAdiConfig {
        nx: 41,
        nv: 9,
        nt: 12,
        ..Default::default()
    };
    let engine = SvjPideEngine::new(adi).unwrap();
    let reset = SvjCliquetEngine::new(SvjCliquetConfig { adi, nz: 7 }).unwrap();
    let nap = SvjCliquetSpec::napoleon(vec![0.4, 1.], 100., 0.1, 0.).unwrap();
    let ko = SvjBarrierSpec::single(
        SvjBarrierKind::UpOut,
        100.,
        1.,
        true,
        102.,
        3.,
        SvjRebateTiming::RebateAtHit,
    )
    .unwrap();
    for v in [0., 0.04] {
        let p = SvjPideParams::bates(100., v, 1.5, v, 0., 0., 0.04, 0.01, 0., 0., 0.);
        let rest = SvjPideParams {
            intensity: SvjJumpIntensity::PiecewiseConstant {
                knot_times: vec![0.123, 0.71],
                intensities: vec![2., 50., 7.],
            },
            ..p
        };
        let report = |params| {
            (
                engine.price_european(params, 100., 1., true).unwrap(),
                engine.price_american(params, 100., 1., false).unwrap(),
                engine.price_knockout_decomposition(params, &ko).unwrap(),
                reset.price(params, &nap).unwrap(),
            )
        };
        assert_eq!(report(&rest), report(&p));
    }
    // A live amplitude still requires the actual jump operator and its
    // nonsmooth zero-volatility validation.
    let c = Dual::<1>::from_value;
    let active = SvjPideParams::bates(
        c(100.),
        c(0.),
        c(1.5),
        c(0.),
        c(0.),
        c(0.),
        c(0.04),
        c(0.01),
        c(1.),
        c(0.),
        Dual::variable(0., 0),
    );
    assert!(matches!(
        engine.price_european(&active, c(100.), c(1.), true),
        Err(SvjPideError::InvalidParameters(_))
    ));
}

#[test]
fn positive_short_deterministic_time_retains_carry_and_first_passage() {
    let engine = SvjPideEngine::new(SvjAdiConfig::default()).unwrap();
    for expiry in [1., 1e-15] {
        let p = SvjPideParams::bates(
            100.,
            0.,
            1.5,
            0.,
            0.,
            0.,
            0.4 / expiry,
            0.1 / expiry,
            0.,
            0.,
            0.,
        );
        let pv = engine.price_european(&p, 100., expiry, true).unwrap().price;
        assert!((pv - 100. * ((-0.1_f64).exp() - (-0.4_f64).exp())).abs() < 1e-12);
        let ko = SvjBarrierSpec::single(
            SvjBarrierKind::UpOut,
            100.,
            expiry,
            true,
            102.,
            3.,
            SvjRebateTiming::RebateAtHit,
        )
        .unwrap();
        let wanted = 3. * 1.02_f64.powf(-4. / 3.);
        let report = engine.price_knockout_decomposition(&p, &ko).unwrap();
        assert!((report.diffusion_hit_rebate_pv - wanted).abs() < 1e-12);
        assert!((engine.price_barrier(&p, &ko).unwrap().price - wanted).abs() < 1e-12);
    }
}

#[test]
fn jump_oracle_skips_only_passive_compensators_and_scales_path_totals() {
    let model = |spot, lambda, mu| {
        SvjPideParams::bates(
            spot, 0.0001, 1.5, 0.0001, 0., 0., 0.04, 0.01, lambda, mu, 0.,
        )
    };
    let barrier = SvjBarrierSpec::single(
        SvjBarrierKind::DownOut,
        0.1,
        1.,
        true,
        0.8,
        0.,
        SvjRebateTiming::RebateAtHit,
    )
    .unwrap();
    let reset = SvjCliquetSpec::napoleon(vec![0.4, 1.], 1., 0.1, 0.).unwrap();
    let mc = jump_oracle(7);
    let estimates = |p: &SvjPideParams| {
        [
            mc.price_european(p, 0.1, 1., true),
            mc.price_barrier(p, &barrier),
            mc.price_cliquet(p, &reset),
        ]
    };
    let inactive = estimates(&model(1., 0., 800.));
    assert_eq!(inactive, estimates(&model(1., 0., 0.)));
    assert!(inactive.iter().all(Result::is_ok));
    for e in estimates(&model(1., 0.1, 800.)) {
        assert!(matches!(e, Err(SvjPideError::NonFiniteResult(_))));
    }
    for n_paths in [7, 128] {
        for antithetic in [true, false] {
            let mc = SvjQeJumpMcOracle::new(SvjMcConfig {
                n_paths,
                antithetic,
                seed: 42,
                steps_per_year: 8,
            })
            .unwrap();
            let price = |s| {
                mc.price_european(&model(s, 0., 0.), 0.1 * s, 1., true)
                    .unwrap()
            };
            let a = price(1.);
            let b = price(1e308);
            assert!((b.price / 1e308 - a.price).abs() < 5e-13);
            assert!((b.std_error / 1e308 - a.std_error).abs() < 5e-13);
        }
    }

    let guard = TapeScope::guard_with_hessian();
    let active = TapeScope::with_active(|t| t.input(0.));
    let before = TapeScope::with_active(|t| t.len());
    let c = TapeVar::from_f64;
    let p = SvjPideParams::bates(
        c(1.),
        c(0.04),
        c(1.),
        c(0.04),
        c(0.),
        c(0.),
        c(0.),
        c(0.),
        active,
        c(800.),
        c(0.),
    );
    assert!(mc.price_european(&p, c(1.), c(1.), true).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard);
}

#[test]
fn svj_jump_third_derivative_at_zero_intensity_uses_enough_rollback_passes() {
    use ql_ad::Jet1;
    type J = Jet1<Dual2<1>>;

    let engine = SvjPideEngine::new(SvjAdiConfig {
        nx: 31,
        nv: 9,
        nt: 6,
        x_half_width: Some(4.),
        max_fixed_point_iters: 40,
        ..Default::default()
    })
    .unwrap();
    fn params<T: Real>(lambda: T) -> SvjPideParams<T> {
        let c = T::from_f64;
        SvjPideParams::bates(
            c(100.),
            c(0.04),
            c(1.5),
            c(0.04),
            c(0.25),
            c(-0.3),
            c(0.04),
            c(0.01),
            lambda,
            c(-0.2),
            c(0.35),
        )
    }
    let p = params(J::variable(Dual2::variable(0., 0)));
    let report = engine
        .price_european(&p, J::from_f64(100.), J::one(), true)
        .unwrap();
    let d3_ad = report.price.dv.d2[0][0];
    assert_eq!(report.max_step_iterations, 4);
    let mut limited = engine;
    limited.config.max_fixed_point_iters = 3;
    assert!(matches!(
        limited.price_european(&p, J::from_f64(100.), J::one(), true),
        Err(SvjPideError::ConvergenceFailure { iterations: 3, .. })
    ));

    let d2_at = |lam: f64| {
        let d = Dual2::<1>::from_value;
        engine
            .price_european(&params(Dual2::variable(lam, 0)), d(100.), d(1.), true)
            .unwrap()
            .price
            .d2[0][0]
    };
    // At small positive intensities the primal residual converges before
    // the curvature. Exercise both sides of that iteration-count change.
    let d2_zero = d2_at(0.);
    for (h, tol) in [(0.01, 3e-4), (0.0001, 1e-7)] {
        let d3_fd = (-3. * d2_zero + 4. * d2_at(h) - d2_at(2. * h)) / (2. * h);
        check_fd_parity(
            "SVJ third intensity derivative at lambda=0",
            d3_ad,
            d3_fd,
            0.,
            tol,
        );
    }
}
