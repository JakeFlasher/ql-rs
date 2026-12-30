use ql_ad::{Dual2, Real};
use ql_math::{
    AdaptiveRungeKuttaConfig, FilonTrigKind, MathError, adaptive_runge_kutta,
    adaptive_runge_kutta_1d, exp_sinh_integrate, exp_sinh_integrate_range, filon_integrate,
    fractional_adams, fractional_adams_system, gauss_chebyshev, gauss_chebyshev_second_kind,
    gauss_hermite, gauss_jacobi, gauss_kronrod_integrate, gauss_laguerre, gauss_lobatto_integrate,
    norm_pdf, riemann_liouville_integral, tanh_sinh_integrate, two_dimensional_integrate,
    two_dimensional_integrate_with,
};

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{ctx}: actual={actual:.17}, expected={expected:.17}, diff={:.3e}, tol={tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn adaptive_kronrod_and_lobatto_integrators_and_ad() {
    let pi = std::f64::consts::PI;

    for (name, v_sin, v_gauss) in [
        (
            "kronrod",
            gauss_kronrod_integrate(f64::sin, 0.0, pi, 1e-12, 10_000).unwrap(),
            gauss_kronrod_integrate(norm_pdf::<f64>, -10.0, 10.0, 1e-12, 10_000).unwrap(),
        ),
        (
            "lobatto",
            gauss_lobatto_integrate(f64::sin, 0.0, pi, 1e-12, 10_000).unwrap(),
            gauss_lobatto_integrate(norm_pdf::<f64>, -10.0, 10.0, 1e-12, 10_000).unwrap(),
        ),
    ] {
        assert_close(v_sin, 2.0, 1e-11, name);
        assert_close(v_gauss, 1.0, 1e-11, name);
    }

    // Reversed limits change sign cleanly.
    let rev = gauss_kronrod_integrate(|x| 100.0 * x.cos(), 10.0, 0.0, 1e-9, 10_000).unwrap();
    assert_close(rev, -100.0 * 10.0_f64.sin(), 1e-9, "kronrod reversed");

    // Budget safeguard matches QuantLib testGaussKronrodAdaptiveEvaluationBudget.
    assert_eq!(
        gauss_kronrod_integrate(|x| (1e5 * x).sin(), 0.0, 1.0, 1e-8, 45),
        Err(MathError::MaxIterations)
    );

    // Dual2 differentiation under the integral sign: I(p) = int_0^1 exp(-p * x) dx = (1 - e^-p)/p.
    let p = Dual2::<1>::variable(1.5, 0);
    let int_ad = gauss_kronrod_integrate(|x| (-p * x).exp(), 0.0, 1.0, 1e-12, 10_000).unwrap();
    let exact = (Dual2::<1>::one() - (-p).exp()) / p;
    assert_close(int_ad.val, exact.val, 1e-12, "kronrod AD val");
    assert_close(int_ad.d1[0], exact.d1[0], 1e-12, "kronrod AD d1");
    assert_close(int_ad.d2[0][0], exact.d2[0][0], 1e-12, "kronrod AD d2");
}

#[test]
fn finite_intervals_retain_their_limits_when_endpoint_sums_overflow() {
    let (a, b) = (1e308, 1.5e308);
    let integrand = |x: f64| {
        assert!((a..=b).contains(&x), "out-of-interval probe: {x}");
        1e-308
    };
    for (lo, hi, expected) in [(a, b, 0.5), (b, a, -0.5)] {
        for result in [
            gauss_kronrod_integrate(integrand, lo, hi, 1e-10, 100),
            gauss_lobatto_integrate(integrand, lo, hi, 1e-10, 100),
            exp_sinh_integrate_range(integrand, lo, hi, 1e-10, 12),
        ] {
            assert_close(result.unwrap(), expected, 1e-10, "finite endpoints");
        }
    }
    let wide = filon_integrate(
        |x| {
            assert!(x.is_finite());
            1.0 / f64::MAX
        },
        -f64::MAX,
        f64::MAX,
        0.0,
        6,
        FilonTrigKind::Cosine,
    )
    .unwrap();
    assert_close(wide, 2.0, 1e-12, "wide Filon interval");
}

#[test]
fn quadratures_reject_overflow_in_stored_sensitivities() {
    let mut constant = Dual2::<1>::from_value(1.0);
    constant.d1[0] = f64::MAX;
    for result in [
        gauss_kronrod_integrate(|_| constant, 0.0, 2.0, 1e-10, 100),
        gauss_lobatto_integrate(|_| constant, 0.0, 2.0, 1e-10, 100),
        tanh_sinh_integrate(|_| constant, 0.0, 2.0, 1e-10, 12),
        filon_integrate(|_| constant, 0.0, 2.0, 0.0, 4, FilonTrigKind::Cosine),
        two_dimensional_integrate_with(
            |_, _| constant,
            (0., 0.),
            (2., 1.),
            |f, a, b| Ok(f(a.midpoint(b))? * (b - a)),
            |f, a, b| Ok(f(a.midpoint(b)) * (b - a)),
        ),
    ] {
        assert_eq!(result, Err(MathError::NonFiniteEvaluation));
    }
    let mut sensitivity = Dual2::<1>::from_value(0.0);
    sensitivity.d1[0] = f64::MAX;
    assert_eq!(
        exp_sinh_integrate(
            |x| sensitivity * (-100.0 * (x - 1.0).powi(2)).exp(),
            0.0,
            1e-10,
            12
        ),
        Err(MathError::NonFiniteEvaluation)
    );
}

#[test]
fn relative_kronrod_preserves_accuracy_when_cash_units_change() {
    let integrate = ql_math::gauss_kronrod_integrate_report_with_relative_tol;
    for scale in [1.0e-100, 1.0e100] {
        let report = integrate(
            move |t: f64| scale * (-40.0 * t).exp(),
            0.,
            1.,
            0.,
            1e-11,
            1000,
        )
        .unwrap();
        let exact = -(-40.0_f64).exp_m1() / 40.0;
        assert_close(
            report.value / scale,
            exact,
            2e-15,
            "relative-only cash integral",
        );
        assert!(report.evaluations > 15);
        assert!(report.estimated_error <= 1e-11 * report.value);
    }
}

#[test]
fn double_exponential_tanh_sinh_and_exp_sinh_handle_singularities_and_infinite_tails() {
    // Endpoint-singular integrals on [0, 1]:
    // 1. int_0^1 x^{-1/2} dx = 2
    let s1 = tanh_sinh_integrate(|x| 1.0 / x.sqrt(), 0.0, 1.0, 1e-12, 12).unwrap();
    assert_close(s1, 2.0, 1e-11, "tanh-sinh 1/sqrt(x)");

    // 2. int_0^1 ln(x) / sqrt(x) dx = -4
    let s2 = tanh_sinh_integrate(|x| x.ln() / x.sqrt(), 0.0, 1.0, 1e-11, 12).unwrap();
    assert_close(s2, -4.0, 1e-10, "tanh-sinh ln(x)/sqrt(x)");

    // Half-infinite [0, inf) via exp-sinh (QuantLib testExpSinh):
    let g_half = exp_sinh_integrate(norm_pdf::<f64>, 0.0, 1e-12, 10).unwrap();
    assert_close(g_half, 0.5, 1e-11, "exp-sinh half normal");

    let gamma2 = exp_sinh_integrate(|x| x * (-x).exp(), 0.0, 1e-12, 10).unwrap();
    assert_close(gamma2, 1.0, 1e-11, "exp-sinh x*e^-x");

    // Shifted [2, inf) with Dual2 parameter: int_2^inf exp(-a * x) dx = exp(-2a) / a.
    let a = Dual2::<1>::variable(1.3, 0);
    let tail_ad = exp_sinh_integrate(|x| (-a * x).exp(), 2.0, 1e-12, 10).unwrap();
    let expected = (-a * 2.0).exp() / a;
    assert_close(tail_ad.val, expected.val, 1e-11, "exp-sinh AD val");
    assert_close(tail_ad.d1[0], expected.d1[0], 1e-11, "exp-sinh AD d1");
    assert_close(tail_ad.d2[0][0], expected.d2[0][0], 1e-10, "exp-sinh AD d2");

    // Full (-inf, inf) via exp_sinh_integrate_range: int_-inf^inf exp(-x^2) dx = sqrt(pi).
    let full = exp_sinh_integrate_range(
        |x| (-x * x).exp(),
        f64::NEG_INFINITY,
        f64::INFINITY,
        1e-12,
        10,
    )
    .unwrap();
    assert_close(
        full,
        std::f64::consts::PI.sqrt(),
        1e-11,
        "exp-sinh (-inf, inf)",
    );
}

#[test]
fn jacobi_normalization_avoids_an_overflowing_power_of_two() {
    // Integration by parts gives I_n / I_{n-1} = 2n / (2n+1)
    // for the integral of (1-x^2)^n over [-1, 1].
    let expected = (1..=600).fold(2.0, |v, n| v * (2 * n) as f64 / (2 * n + 1) as f64);
    let rule = gauss_jacobi(4, 600.0, 600.0).unwrap();
    assert_close(rule.weights().iter().sum(), expected, 1e-12, "Jacobi mass");
    assert_eq!(
        gauss_laguerre(2, 200.0),
        Err(MathError::NonFiniteEvaluation)
    );
}

#[test]
fn jacobi_nodes_remain_symmetric_just_above_the_parameter_limit() {
    let a = (-1.0_f64).next_up();
    let rule = gauss_jacobi(2, a, a).unwrap();
    let expected = 1.0 / (3.0 + 2.0 * a).sqrt();
    assert_close(rule.nodes()[0], -expected, 1e-14, "left Jacobi node");
    assert_close(rule.nodes()[1], expected, 1e-14, "right Jacobi node");
}

#[test]
fn impossible_integration_grids_fail_before_sampling() {
    for rule in [
        gauss_hermite(usize::MAX, 0.),
        ql_math::probabilist_gauss_hermite(usize::MAX),
        gauss_laguerre(usize::MAX, 0.),
        gauss_jacobi(usize::MAX, 0., 0.),
    ] {
        assert_eq!(rule, Err(MathError::MaxIterations));
    }
    for (steps, end) in [(usize::MAX, 1.0), (3, f64::from_bits(2))] {
        assert_eq!(
            fractional_adams(0.5, |_, _| unreachable!(), 0.0, end, steps),
            Err(MathError::MaxIterations)
        );
    }
    for (intervals, end) in [(usize::MAX - 1, 1.0), (2, f64::from_bits(1))] {
        assert_eq!(
            filon_integrate::<f64, _>(
                |_| unreachable!(),
                0.0,
                end,
                1.0,
                intervals,
                FilonTrigKind::Cosine
            ),
            Err(MathError::MaxIterations)
        );
    }
}

#[test]
fn jacobi_matrix_first_row_recovers_the_first_three_moments() {
    use ql_math::golub_welsch_tridiagonal as solve;
    // The top-left entry of J^k equals the weighted sum of its eigenvalues^k.
    let (nodes, row) = solve(vec![2., 4., 1.], vec![1., 0.25]).unwrap();
    assert!(nodes.windows(2).all(|p| p[0] < p[1]));
    for (power, moment) in [1., 2., 5., 16.].into_iter().enumerate() {
        let value = nodes
            .iter()
            .zip(&row)
            .map(|(x, z)| z * z * x.powi(power as i32))
            .sum();
        assert_close(value, moment, 3e-14, "spectral moment");
    }
    assert_eq!(solve(vec![1.], vec![0.]), Err(MathError::NotBracketed));
    assert_eq!(solve(vec![1., 2.], vec![]), Err(MathError::NotBracketed));
    assert_eq!(
        solve(vec![f64::NAN], vec![]),
        Err(MathError::NonFiniteEvaluation)
    );
}

#[test]
fn orthogonal_quadratures_laguerre_hermite_jacobi_chebyshev_match_quantlib() {
    // 1. Gauss-Laguerre including large orders up to n = 400 (QuantLib issue #2776).
    let lag16 = gauss_laguerre(16, 0.0).unwrap();
    assert_close(
        lag16.integrate_weighted(|x| x * x * x),
        6.0,
        1e-12,
        "laguerre 3!",
    );
    assert_close(
        lag16.integrate_unweighted(|x| x * (-x).exp()),
        1.0,
        1e-12,
        "laguerre unweighted",
    );
    for n in [192, 240, 320, 400] {
        let lag_big = gauss_laguerre(n, 0.0).unwrap();
        let val = lag_big.integrate_unweighted(|x| (-x).exp());
        assert!(val.is_finite(), "Laguerre({n}) must stay finite");
        assert_close(val, 1.0, 1e-11, "Laguerre large n");
    }

    // 2. Gauss-Hermite: int_-inf^inf x^4 exp(-x^2) dx = 3/4 * sqrt(pi), and QuantLib 32-pt unweighted normal.
    let herm16 = gauss_hermite(16, 0.0).unwrap();
    assert_close(
        herm16.integrate_weighted(|x| x.powi(4)),
        0.75 * std::f64::consts::PI.sqrt(),
        1e-13,
        "hermite x^4",
    );
    let herm32 = gauss_hermite(32, 0.0).unwrap();
    assert_close(
        herm32.integrate_unweighted(norm_pdf::<f64>),
        1.0,
        1e-13,
        "hermite32 normal",
    );

    // 3. Gauss-Jacobi including QuantLib testJacobiRemovableSingularities (alpha+beta = -1 and 0).
    let jac_s1 = gauss_jacobi(10, -0.999_999_999_899_999_9, -1.0e-10).unwrap();
    assert_eq!(jac_s1.nodes().len(), 10);
    assert!(jac_s1.weights().iter().all(|w| w.is_finite() && *w > 0.0));

    let jac_s2 = gauss_jacobi(10, 0.3, -0.300_000_000_000_000_04).unwrap();
    // int_{-1}^1 (1 - x)^0.3 (1 + x)^(-0.3) dx = mu_0, first moment = mu_0 * a_0
    let mu0: f64 = jac_s2.weights().iter().sum();
    let m1 = jac_s2.integrate_weighted(|x| x);
    assert_close(
        m1 / mu0,
        -0.300_000_000_000_000_04,
        1e-12,
        "jacobi a0 moment",
    );

    // 4. Gauss-Chebyshev 1st & 2nd kind: exact polynomial moments and interval integration.
    let cheb1 = gauss_chebyshev(64);
    let cheb2 = gauss_chebyshev_second_kind(64);
    assert_close(
        cheb1.integrate_weighted(|x| x * x),
        0.5 * std::f64::consts::PI,
        1e-14,
        "cheb1 x^2",
    );
    assert_close(
        cheb2.integrate_weighted(|_x| 1.0),
        0.5 * std::f64::consts::PI,
        1e-14,
        "cheb2 1",
    );
    assert_close(
        cheb1.integrate_interval(norm_pdf::<f64>, -10.0, 10.0),
        1.0,
        1e-4,
        "cheb1 interval normal",
    );
    assert_close(
        cheb2.integrate_interval(norm_pdf::<f64>, -10.0, 10.0),
        1.0,
        1e-4,
        "cheb2 interval normal",
    );
}

#[test]
fn filon_oscillatory_and_2d_iterated_integrals_match_quantlib() {
    // Exact 7 benchmarks from QuantLib test-suite/integrals.cpp::testFolinIntegration!
    let nr = [4_usize, 8, 16, 128, 256, 1024, 2048];
    let expected = [
        4.552_294_40e-5,
        4.723_385_40e-5,
        4.723_385_40e-5,
        4.783_086_78e-5,
        4.784_047_87e-5,
        4.783_811_20e-5,
        4.783_810_84e-5,
    ];
    let omega = 100.0;
    let offset = std::f64::consts::FRAC_PI_2 / omega;
    let two_pi = std::f64::consts::TAU;

    for (&n, &exp_val) in nr.iter().zip(&expected) {
        let c = filon_integrate(
            |x| (-0.5 * x).exp(),
            0.0,
            two_pi,
            omega,
            n,
            FilonTrigKind::Cosine,
        )
        .unwrap();
        let s = filon_integrate(
            |x| (-0.5 * (x - offset)).exp(),
            offset,
            two_pi + offset,
            omega,
            n,
            FilonTrigKind::Sine,
        )
        .unwrap();
        assert_close(c, exp_val, 1e-12, "Filon cosine QuantLib benchmark");
        assert_close(s, exp_val, 1e-12, "Filon sine QuantLib benchmark");
    }

    // Small-omega Taylor limit omega -> 0 smoothly reproduces Simpson's integral of x^3 on [0, 2] (= 4).
    let zero_freq =
        filon_integrate(|x| x * x * x, 0.0, 2.0, 0.0, 8, FilonTrigKind::Cosine).unwrap();
    assert_close(zero_freq, 4.0, 1e-14, "Filon omega=0 exact cubic");

    // 2D iterated integral: int_0^1 int_0^2 (x * y + p * exp(x + y)) dy dx.
    let p = Dual2::<1>::variable(0.5, 0);
    let val_2d = two_dimensional_integrate(
        |x, y| p * (x + y).exp() + Dual2::from_value(x * y),
        (0.0, 0.0),
        (1.0, 2.0),
        1e-11,
        10_000,
    )
    .unwrap();
    let e1_m1 = 1.0_f64.exp_m1();
    let e2_m1 = 2.0_f64.exp_m1();
    assert_close(val_2d.val, 1.0 + 0.5 * e1_m1 * e2_m1, 1e-10, "2D val");
    assert_close(val_2d.d1[0], e1_m1 * e2_m1, 1e-10, "2D d1");
    assert_close(val_2d.d2[0][0], 0.0, 1e-12, "2D d2");
}

#[test]
fn rk45_respects_very_short_intervals_and_direction() {
    for (start, end) in [(0.0, 1e-200), (1e-200, 0.0)] {
        for h1 in [1e-201, 2e-200] {
            let config = AdaptiveRungeKuttaConfig {
                h1,
                ..Default::default()
            };
            let y = adaptive_runge_kutta_1d(
                |t, _| {
                    assert!((0.0..=1e-200).contains(&t));
                    1.0
                },
                0.0,
                start,
                end,
                &config,
            )
            .unwrap();
            assert_close(y / (end - start), 1.0, 1e-14, "tiny interval");
        }
    }
}

#[test]
fn ode_callbacks_receive_only_finite_stage_states() {
    let ode = |_: f64, y: f64| {
        assert!(y.is_finite());
        f64::MAX
    };
    assert_eq!(
        adaptive_runge_kutta_1d(ode, f64::MAX, 0.0, 1.0, &Default::default()),
        Err(MathError::NonFiniteEvaluation)
    );
    assert_eq!(
        fractional_adams(1.0, ode, f64::MAX, 1.0, 1),
        Err(MathError::NonFiniteEvaluation)
    );
}

#[test]
fn rk45_requires_time_progress_and_scales_error_by_the_actual_step() {
    let mut config = AdaptiveRungeKuttaConfig {
        h1: 1.0,
        ..Default::default()
    };
    // At 2^53 a step of one rounds back to the start.
    let start = 2.0_f64.powi(53);
    assert_eq!(
        adaptive_runge_kutta_1d(|_, _| 1.0, 0.0, start, start + 8.0, &config),
        Err(MathError::MaxIterations)
    );
    config.h1 = 5.0;
    let snapped = adaptive_runge_kutta_1d(|_, _| 1.0, 0.0, start, start + 8.0, &config).unwrap();
    assert_close(snapped, 8.0, 1e-14, "rounded step");
    config.h1 = 1e200;
    config.eps = 1e-12;
    config.max_steps = 1;
    assert_eq!(
        adaptive_runge_kutta_1d(|_, y| y, 1.0, 0.0, 1.0, &config),
        Err(MathError::MaxIterations)
    );
    config.max_steps = 100;
    config.hmin = 0.5;
    assert_eq!(
        adaptive_runge_kutta_1d(|_, y| y, 1.0, 0.0, 1.0, &config),
        Err(MathError::MaxIterations)
    );
    config.hmin = 0.0;
    let value = adaptive_runge_kutta_1d(|_, y| y, 1.0, 0.0, 1.0, &config).unwrap();
    assert_close(value, std::f64::consts::E, 1e-11, "clipped RK45 step");
}

#[test]
fn fractional_weights_preserve_earlier_linear_segments_at_small_orders() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::variable(1., 0);
    for order in [1e-20, 1e-90, 1e-250] {
        let peak = x * x / order;
        // The ramp on [0,1] contributes integral (1-t)/(2-t) dt in
        // the scaled limit. The middle hat adds another unit segment.
        let a = 1. - 2_f64.ln();
        let b = 2. * 2_f64.ln();
        for (samples, expected) in [([peak, c(0.), c(0.)], a), ([c(0.), peak, c(0.)], b)] {
            let trajectory =
                fractional_adams(order, |t, _| samples[t as usize], c(0.), 2., 2).unwrap();
            let integral = riemann_liouville_integral(&samples, order, 1.).unwrap();
            for value in [integral, trajectory[2]] {
                assert_close(value.val, expected, 2e-14, "ramp");
                assert_close(value.d1[0], 2. * expected, 4e-14, "ramp delta");
                assert_close(value.d2[0][0], 2. * expected, 4e-14, "ramp gamma");
            }
        }
    }
}

#[test]
fn fractional_integrals_keep_finite_results_when_powers_and_gamma_overflow() {
    // I^m 1(t) = t^m / m!, including when each factor overflows separately.
    let x = Dual2::<1>::variable(1., 0);
    for (m, steps) in [(170, 1), (250, 4), (500, 32)] {
        let expected = (1..=m).fold(1., |p, j| p * (100. / j as f64));
        let value =
            riemann_liouville_integral(&vec![x * x; steps + 1], m as f64, 100. / steps as f64)
                .unwrap();
        assert_close(value.val / expected, 1., 1e-12, "large order");
        assert_close(value.d1[0] / expected, 2., 2e-12, "large order delta");
        assert_close(value.d2[0][0] / expected, 2., 2e-12, "large order gamma");
    }
}

#[test]
fn adaptive_runge_kutta_and_fractional_adams_match_analytical_and_quantlib() {
    let cfg = AdaptiveRungeKuttaConfig {
        eps: 1e-12,
        h1: 1e-4,
        hmin: 0.0,
        max_steps: 20_000,
    };

    // 1. Scalar ODE y' = k * y, y(0) = y0 => y(T) = y0 * exp(k * T), with Dual2 sensitivities!
    let y0 = Dual2::<2>::variable(1.5, 0);
    let k = Dual2::<2>::variable(-0.7, 1);
    let y_end = adaptive_runge_kutta_1d(|_t, y| k * y, y0, 0.0, 2.0, &cfg).unwrap();
    let exact = y0 * (k * 2.0).exp();
    assert_close(y_end.val, exact.val, 1e-11, "rk45 1d val");
    assert_close(y_end.d1[0], exact.d1[0], 1e-11, "rk45 dy/dy0");
    assert_close(y_end.d1[1], exact.d1[1], 1e-10, "rk45 dy/dk");
    assert_close(y_end.d2[0][1], exact.d2[0][1], 1e-10, "rk45 d2y/dy0 dk");
    assert_close(y_end.d2[1][1], exact.d2[1][1], 1e-9, "rk45 d2y/dk2");

    // 2. Harmonic oscillator system y'' = -y from QuantLib test-suite/ode.cpp + backward integration.
    let osc = adaptive_runge_kutta(|_t, y| vec![y[1], -y[0]], &[0.0, 1.0], 0.0, 3.7, &cfg).unwrap();
    assert_close(osc[0], 3.7_f64.sin(), 1e-11, "rk45 sin(3.7)");
    assert_close(osc[1], 3.7_f64.cos(), 1e-11, "rk45 cos(3.7)");
    let back = adaptive_runge_kutta(|_t, y| vec![y[1], -y[0]], &osc, 3.7, 0.0, &cfg).unwrap();
    assert_close(back[0], 0.0, 1e-10, "rk45 backward y0");
    assert_close(back[1], 1.0, 1e-10, "rk45 backward y1");

    // 3. FractionalAdams & riemann_liouville_integral match C++ QuantLib 2bcbddf oracle to 1e-14!
    let fa_ql = fractional_adams(0.5, |t, y| -y + t * t, 1.0_f64, 1.0, 200).unwrap();
    assert_close(
        *fa_ql.last().unwrap(),
        0.811_238_529_733_012_6,
        1e-14,
        "FractionalAdams(0.5) QuantLib oracle",
    );
    let rl_ql = riemann_liouville_integral(&fa_ql, 0.5, 1.0 / 200.0).unwrap();
    assert_close(
        rl_ql,
        0.790_758_790_279_994_9,
        1e-14,
        "RiemannLiouville QuantLib oracle",
    );

    // 4. Analytical Caputo ODE: D^alpha y(t) = Gamma(3)/Gamma(3 - alpha) * t^(2 - alpha), y(0) = c
    // has exact solution y(t) = c + t^2 for any alpha in (0, 1].
    let alpha = 0.65_f64;
    let coeff = 2.0 / libm::tgamma(3.0 - alpha);
    let c_ad = Dual2::<1>::variable(2.5, 0);
    let caputo = fractional_adams(
        alpha,
        |t, _y| Dual2::from_value(coeff * t.powf(2.0 - alpha)),
        c_ad,
        1.5,
        400,
    )
    .unwrap();
    let final_y = *caputo.last().unwrap();
    assert_close(
        final_y.val,
        2.5 + 2.25,
        2e-4,
        "Caputo exact polynomial solution",
    );
    assert_close(final_y.d1[0], 1.0, 1e-14, "Caputo dy/dy0");

    // System variant consistency check.
    let sys =
        fractional_adams_system(0.5, |t, y| vec![-y[0] + t * t], &[1.0_f64], 1.0, 200).unwrap();
    assert_close(
        sys.last().unwrap()[0],
        *fa_ql.last().unwrap(),
        1e-15,
        "FractionalAdams system",
    );
}

#[test]
fn tanh_sinh_keeps_the_only_sample_on_adjacent_endpoints() {
    let tick = f64::from_bits(1);
    for (a, b, scale) in [
        (0., tick, 1e100),
        (tick, 0., f64::MAX),
        (1., 1_f64.next_up(), 1. / f64::EPSILON),
        (1e308, 1e308_f64.next_down(), 1e-292),
    ] {
        let value = Dual2::<1>::variable(1., 0) * scale;
        let mut calls = 0;
        let actual = tanh_sinh_integrate(
            |x| {
                calls += 1;
                assert_eq!(x, a.midpoint(b));
                value
            },
            a,
            b,
            1e-12,
            9,
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(actual.into_parts(), (value * (b - a)).into_parts());
    }
    let never = |_| -> f64 { panic!("no callback on empty or invalid input") };
    assert_eq!(tanh_sinh_integrate(never, 0., 0., 1e-12, 1), Ok(0.));
    assert_eq!(
        tanh_sinh_integrate(never, 0., tick, 0., 1),
        Err(MathError::NotBracketed)
    );
    assert_eq!(
        tanh_sinh_integrate(never, 0., tick, 1e-12, 0),
        Err(MathError::MaxIterations)
    );
    assert_eq!(
        tanh_sinh_integrate(|_| f64::NAN, 0., tick, 1e-12, 1),
        Err(MathError::NonFiniteEvaluation)
    );

    // With an interior point, h times the half-width can round to
    // zero long before the normalized estimates have converged.
    let narrow = tanh_sinh_integrate(|_| 1e100, 0., 2. * tick, 1e-12, 9);
    assert!(narrow == Err(MathError::MaxIterations) || narrow == Ok(2. * tick * 1e100));
}

#[test]
fn double_exponential_normalizes_large_samples_without_repeating_the_callback() {
    let c = Dual2::<1>::from_value;
    for kind in 0..3 {
        let run = |factor: f64| {
            let mut visits = Vec::new();
            let x = Dual2::variable(1., 0);
            let mut f = |u: f64| {
                visits.push(u);
                let shape = match kind {
                    0 => u.sqrt(),
                    1 => (2. * u - 1.).powi(2),
                    _ => (-u).exp(),
                };
                x * c(shape * factor)
            };
            let value = if kind == 2 {
                exp_sinh_integrate(&mut f, 0., 1e-12, 9)
            } else {
                tanh_sinh_integrate(&mut f, 0., 1., 1e-12, 9)
            };
            (value.unwrap() / factor, visits)
        };
        let (_, baseline) = run(1.);
        let (large, visits) = run(2_f64.powi(1023));
        assert_eq!(baseline, visits);
        let expected = [2. / 3., 1. / 3., 1.][kind];
        assert_close(large.val, expected, 1e-12, "large sample");
        assert_close(large.d1[0], expected, 1e-12, "large sample tangent");
    }
}

#[test]
fn double_exponential_controls_the_error_when_absolute_mass_overflows() {
    let expected = (1. - 240_f64.cos()) / 30.;
    let scale = 1e308;
    let y = tanh_sinh_integrate(|x| scale * (30. * x).sin(), 0., 8., 1e-12, 9).unwrap();
    assert_close(y / scale, expected, 2e-12, "oscillatory large samples");
}

#[test]
fn weighted_integrals_apply_the_interval_before_rounding_cash_and_risk() {
    let rule = gauss_jacobi(16, 0., 0.).unwrap();
    for (cash, width) in [
        (1e308, 0.5),
        (1e-320, 1e308),
        (f64::from_bits(1), 1e308),
        (1e100, f64::from_bits(1)),
    ] {
        let expected = cash * width;
        let fixed = rule.integrate_interval(|_| cash, 0., width);
        assert_close(fixed / expected, 1., 1e-13, "fixed mesh");
        let adaptive = tanh_sinh_integrate(|_| cash, 0., width, 1e-12, 9).unwrap();
        assert_close(adaptive / expected, 1., 1e-12, "adaptive mesh");
        if width * 0.5 > 0. {
            let history = riemann_liouville_integral(&[cash; 3], 1., width * 0.5).unwrap();
            assert_close(history / expected, 1., 1e-13, "fractional integral");
        }
    }
    let x = Dual2::<1>::variable(0., 0);
    let y = (x + x * x * 0.5) * 1e308 + 1.;
    for width in [1., 0.25, 1e-290] {
        for value in [
            rule.integrate_interval(|_| y, 0., width),
            tanh_sinh_integrate(|_| y, 0., width, 1e-12, 9).unwrap(),
            riemann_liouville_integral(&[y; 3], 1., width / 2.).unwrap(),
        ] {
            assert_close(value.val / width, 1., 1e-12, "value");
            for d in [value.d1[0], value.d2[0][0]] {
                assert_close(d / (width * 1e308), 1., 1e-12, "scaled sensitivity");
            }
        }
    }
    let integral = exp_sinh_integrate(|u| y * (-u).exp(), 0., 1e-12, 9).unwrap();
    for d in [integral.d1[0], integral.d2[0][0]] {
        assert_close(d / 1e308, 1., 1e-12, "half-line sensitivity");
    }
}

#[test]
fn adaptive_cash_and_sensitivity_units_are_independent() {
    let seed = Dual2::<1>::variable(0., 0);
    for level in [0., 1e-300, 1., 1e250] {
        let p = (seed + 0.5 * seed * seed) * 1e308 + level;
        for value in [
            tanh_sinh_integrate(|_| p, 0., 1., 1e-12, 9).unwrap(),
            exp_sinh_integrate(|x| p * (-x).exp(), 0., 1e-12, 9).unwrap(),
        ] {
            assert!((value.val - level).abs() <= 1e-11 * level, "{value:?}");
            for d in [value.d1[0], value.d2[0][0]] {
                assert_close(d / 1e308, 1., 1e-11, "normalized integral");
            }
        }
    }
}

#[test]
fn fixed_legendre_mesh_resolves_oscillatory_risk_at_zero_primal() {
    let rule = gauss_jacobi(64, 0., 0.).unwrap();
    let p = Dual2::<1>::variable(0., 0);
    let value = rule.integrate_interval(|x| (p + p * p) * (100. * x).sin(), 0., 1.);
    let first = (1. - 100_f64.cos()) / 100.;
    assert_eq!(value.val, 0.);
    assert_close(value.d1[0], first, 1e-14, "oscillatory delta");
    assert_close(value.d2[0][0], 2. * first, 2e-14, "oscillatory gamma");
}

#[test]
fn double_exponential_scale_invariance_and_gauss_lobatto_min_budget() {
    // tanh_sinh_integrate preserves linearity at 1e-25 scale with endpoint singularity.
    let scale = 1e-25_f64;
    let ts_small =
        tanh_sinh_integrate(|x| scale * x.powf(-0.9), 0.0, 1.0, 1e-12, 8).unwrap() / scale;
    assert_close(ts_small, 10.0, 1e-11, "tanh-sinh 1e-25 scale linearity");

    // exp_sinh_integrate preserves full relative accuracy on small-magnitude tails.
    let es_tail = exp_sinh_integrate(|x| (-x).exp(), 60.0, 1e-12, 8).unwrap();
    let es_exact = (-60.0_f64).exp();
    assert!(
        ((es_tail - es_exact) / es_exact).abs() < 1e-11,
        "exp-sinh tail at a=60: got {es_tail:e}, expected {es_exact:e}"
    );

    // Extreme-scale error estimates (1e-250 Dual2 and 1e+250 f64) must not underflow/overflow diff^2 / prev_diff.
    let a_ad = Dual2::<1>::variable(2.0, 0);
    let tiny_scale = 1e-250_f64;
    let ts_tiny_ad =
        tanh_sinh_integrate(|x| (a_ad * x).sqrt() * tiny_scale, 0.0, 1.0, 1e-12, 10).unwrap();
    let expected_ts_val = (2.0 / 3.0) * 2.0_f64.sqrt() * tiny_scale;
    let expected_ts_d1 = (1.0 / 3.0) * 2.0_f64.powf(-0.5) * tiny_scale;
    let expected_ts_d2 = -(1.0 / 6.0) * 2.0_f64.powf(-1.5) * tiny_scale;
    assert!(((ts_tiny_ad.val - expected_ts_val) / expected_ts_val).abs() < 1e-11);
    assert!(((ts_tiny_ad.d1[0] - expected_ts_d1) / expected_ts_d1).abs() < 1e-11);
    assert!(((ts_tiny_ad.d2[0][0] - expected_ts_d2) / expected_ts_d2).abs() < 1e-11);

    let es_tiny_ad =
        exp_sinh_integrate(|x| (-a_ad * x).exp() * tiny_scale, 0.0, 1e-12, 10).unwrap();
    let expected_es_val = tiny_scale / 2.0;
    let expected_es_d1 = -tiny_scale / 4.0;
    let expected_es_d2 = tiny_scale / 4.0;
    assert!(((es_tiny_ad.val - expected_es_val) / expected_es_val).abs() < 1e-11);
    assert!(((es_tiny_ad.d1[0] - expected_es_d1) / expected_es_d1).abs() < 1e-11);
    assert!(((es_tiny_ad.d2[0][0] - expected_es_d2) / expected_es_d2).abs() < 1e-11);

    let huge_scale = 1e250_f64;
    let ts_huge = tanh_sinh_integrate(|x| huge_scale * x.sqrt(), 0.0, 1.0, 1e-12, 10).unwrap();
    let expected_ts_huge = (2.0 / 3.0) * huge_scale;
    assert!(((ts_huge - expected_ts_huge) / expected_ts_huge).abs() < 1e-11);

    let es_huge = exp_sinh_integrate(|x| huge_scale * (-x).exp(), 0.0, 1e-12, 10).unwrap();
    assert!(((es_huge - huge_scale) / huge_scale).abs() < 1e-11);

    // gauss_lobatto_integrate_with_options succeeds at max_evals = 15 when root panel converges.
    let mut eval_count = 0usize;
    let gl = ql_math::gauss_lobatto_integrate_with_options(
        |x| {
            eval_count += 1;
            x * x
        },
        0.0,
        1.0,
        1e-12,
        Some(1e-12),
        true,
        15,
    )
    .expect("root panel should converge within max_evals = 15");
    assert_close(gl, 1.0 / 3.0, 1e-14, "gauss-lobatto max_evals=15");
    assert!(eval_count <= 15, "used {eval_count} > 15 evaluations");
}
#[test]
fn rejected_kronrod_panels_and_lobatto_error_samples_leave_no_trial_recording() {
    use ql_ad::TapeScope;
    let guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|tx| {
        let p = tx.input(2.);
        tx.set_mark();
        p
    });
    let mut calls = 0;
    let report = ql_math::gauss_kronrod_integrate_report(
        |x| {
            calls += 1;
            if calls == 16 {
                // Both children replace the original 15-point panel.
                assert_eq!(TapeScope::with_active(|tx| (tx.len(), tx.mark())), (1, 1));
            }
            let y = p * p;
            if calls == 1 {
                TapeScope::set_mark();
            }
            y * if x < 0.5 { 2. } else { 3. }
        },
        0.,
        1.,
        1e-12,
        45,
    )
    .unwrap();
    assert_eq!((calls, report.evaluations), (45, 45));
    let mut samples = 0;
    let lobatto = gauss_lobatto_integrate(
        |_| {
            samples += 1;
            let y = p * p;
            if samples == 8 {
                TapeScope::set_mark();
            }
            y
        },
        0.,
        1.,
        1e-12,
        15,
    )
    .unwrap();
    assert_eq!(samples, 13);
    let mut tape = guard.stop().unwrap();
    assert_eq!(tape.mark(), 1);
    for (out, expected) in [(report.value, 10.), (lobatto, 4.)] {
        let (price, g, h) = tape.value_grad_and_hessian(&out, &[p]);
        assert_close(price, expected, 1e-13, "price");
        assert_close(g[0], expected, 1e-13, "gradient");
        assert_close(h[0][0], expected * 0.5, 1e-13, "Hessian");
    }
    tape.clear();
}

#[test]
fn cash_karp_retries_keep_only_the_accepted_path_on_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|tx| {
        let p = tx.input(1.);
        tx.set_mark();
        p
    });
    let mut calls = 0;
    let mut trial_start = 0;
    let mut retried = false;
    let out = adaptive_runge_kutta_1d(
        |x, y| {
            calls += 1;
            if calls == 2 {
                trial_start = TapeScope::with_active(|tx| tx.len());
                TapeScope::set_mark();
            } else if calls == 7 {
                assert!(x < 0.2);
                assert_eq!(
                    TapeScope::with_active(|tx| (tx.len(), tx.mark())),
                    (trial_start, 1)
                );
                retried = true;
            }
            p * y
        },
        TapeVar::one(),
        0.,
        1.,
        &AdaptiveRungeKuttaConfig {
            h1: 1.,
            eps: 1e-10,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(retried);
    let mut tape = guard.stop().unwrap();
    let (price, g, h) = tape.value_grad_and_hessian(&out, &[p]);
    for value in [price, g[0], h[0][0]] {
        assert_close(value, std::f64::consts::E, 2e-8, "exp(p)");
    }
    tape.clear();
}

#[test]
fn finite_panel_integrals_survive_large_and_subnormal_cash_units() {
    let tiny = f64::from_bits(1);
    for (height, seed, width) in [
        (1e308, 1e308, 0.5),
        (tiny, tiny, 1e308),
        (1e300, 1e300, 1e-300),
        (0., 1e300, 0.5),
        (tiny, 1e300, 0.5),
        (1., 1e308, 0.5),
        (1., tiny, 1e308),
    ] {
        let c = Dual2::<1> {
            val: height,
            d1: [seed],
            d2: [[seed]],
        };
        let tol = (height * width * 1e-12).max(1e-30);
        for result in [
            gauss_kronrod_integrate(|_| c, 0., width, tol, 100),
            gauss_lobatto_integrate(|_| c, 0., width, tol, 100),
        ] {
            let x = result.unwrap();
            for (lane, scale) in [(x.val, height), (x.d1[0], seed), (x.d2[0][0], seed)] {
                let expected = scale * width;
                if expected == 0. {
                    assert_eq!(lane, 0.);
                } else {
                    assert_close(lane / expected, 1., 2e-14, "constant panel");
                }
            }
        }
    }
}

#[test]
fn jacobi_blocks_keep_separate_scales_and_resolve_small_roots() {
    use ql_math::golub_welsch_tridiagonal as solve;
    // Each connected pair has eigenvalues a ± b and equal weights.
    let tiny = f64::from_bits(1);
    let (nodes, row) = solve(vec![1e308, 1e308, 0., 0.], vec![2e307, 0., tiny]).unwrap();
    assert_eq!(&nodes[..2], &[-tiny, tiny]);
    assert_eq!(&row[..2], &[0., 0.]);
    for (i, ratio) in [(2, 0.8), (3, 1.2)] {
        assert_close(nodes[i] / 1e308, ratio, 5e-16, "eigenvalue");
        assert_close(row[i].powi(2), 0.5, 5e-16, "first row");
    }
    let (_, row) = solve(vec![0., 0.], vec![tiny]).unwrap();
    assert_close(row[0].powi(2) + row[1].powi(2), 1., 5e-16, "mass");
    let (nodes, _) = solve(vec![1., 1.], vec![1.]).unwrap();
    assert_eq!(nodes, [0., 2.]);
    let (nodes, _) = solve(vec![1., 1.], vec![1f64.next_down()]).unwrap();
    assert_eq!(nodes[0], f64::EPSILON / 2.);
    // The small root is det(J) / lambda_max, even when b is tiny.
    let (nodes, row) = solve(vec![0., 1.], vec![1e-17]).unwrap();
    assert_close(nodes[0] / -1e-34, 1., 4e-16, "determinant");
    assert_eq!(row[1].abs(), 1e-17);
    let (nodes, _) = solve(vec![0., 2., 3.], vec![1e-17, 1e-17]).unwrap();
    assert_close(nodes[0] / -5e-35, 1., 5e-16, "retained coupling");
    assert_eq!(
        solve(vec![f64::MAX; 2], vec![f64::MAX]),
        Err(MathError::NonFiniteEvaluation)
    );
}

#[test]
fn jacobi_ql_preserves_a_three_node_rule_at_extreme_scales() {
    use ql_math::golub_welsch_tridiagonal as solve;
    for b in [1e-310, 2e-200, 1., 1e308] {
        let (nodes, row) = solve(vec![0.; 3], vec![b, b]).unwrap();
        for (i, x) in [-std::f64::consts::SQRT_2, 0., std::f64::consts::SQRT_2]
            .into_iter()
            .enumerate()
        {
            assert_close(nodes[i] / b, x, 4e-14, "scaled eigenvalue");
            assert_close(
                row[i].powi(2),
                if i == 1 { 0.5 } else { 0.25 },
                2e-15,
                "weight",
            );
        }
    }
}
