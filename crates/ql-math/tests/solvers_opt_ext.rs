use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_math::{
    BfgsConfig, ConjugateGradientConfig, ConjugateGradientUpdate, DifferentialEvolutionConfig,
    DifferentialEvolutionStrategy, MathError, NelderMeadConfig, ParticleSwarmConfig,
    SimulatedAnnealingConfig, SimulatedAnnealingScheme, bisection_solve, false_position_solve,
    minimize_bfgs, minimize_conjugate_gradient, minimize_differential_evolution,
    minimize_nelder_mead, minimize_particle_swarm, minimize_simulated_annealing, newton_safe_solve,
    newton_safe_solve_with_guess, ridder_solve, secant_solve, try_bisection_solve_ad,
    try_false_position_solve_ad, try_newton_safe_solve_ad, try_ridder_solve_ad,
    try_secant_solve_ad,
};

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{ctx}: actual={actual:.17}, expected={expected:.17}, diff={:.3e}, tol={tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn all_five_1d_solvers_converge_and_handle_zero_derivative_guesses() {
    let expected_sqrt2 = 2.0_f64.sqrt();

    assert_close(
        bisection_solve(|x| x * x - 2.0, 0.0, 2.0, 1e-13, 100).unwrap(),
        expected_sqrt2,
        1e-12,
        "bisection",
    );
    assert_close(
        false_position_solve(|x| x * x - 2.0, 0.0, 2.0, 1e-13, 100).unwrap(),
        expected_sqrt2,
        1e-12,
        "false_position",
    );
    assert_close(
        secant_solve(|x| x * x - 2.0, 0.5, 2.0, 1e-13, 100).unwrap(),
        expected_sqrt2,
        1e-12,
        "secant",
    );
    assert_close(
        ridder_solve(|x| x * x - 2.0, 0.0, 2.0, 1e-13, 100).unwrap(),
        expected_sqrt2,
        1e-12,
        "ridder",
    );
    assert_close(
        newton_safe_solve(|x| (x * x - 2.0, 2.0 * x), 0.0, 2.0, 1e-13, 100).unwrap(),
        expected_sqrt2,
        1e-13,
        "newton_safe",
    );

    // QuantLib testNewtonAndHalleyFallback cases:
    // 1. f(x) = x^3 - 8 on [-1, 5] starting at guess = 0 where f'(0) == 0.
    let r_cubic = newton_safe_solve_with_guess(
        |x| (x * x * x - 8.0, 3.0 * x * x),
        -1.0,
        5.0,
        0.0,
        1e-13,
        100,
    )
    .unwrap();
    assert_close(
        r_cubic,
        2.0,
        1e-12,
        "newton_safe zero derivative at guess=0",
    );

    // 2. f(x) = tanh(x - 2) on [-20, 30] starting at guess = 25 where 1 - tanh^2(23) == 0 in f64.
    let r_tanh = newton_safe_solve_with_guess(
        |x| {
            let t = (x - 2.0).tanh();
            (t, 1.0 - t * t)
        },
        -20.0,
        30.0,
        25.0,
        1e-12,
        100,
    )
    .unwrap();
    assert_close(r_tanh, 2.0, 1e-11, "newton_safe flat tail guess=25");
}

#[test]
fn root_solvers_require_progress_on_unbalanced_residuals() {
    for width in [f64::from_bits(1), f64::MAX] {
        assert_eq!(bisection_solve(|x| x, -width, width, 0.0, 1), Ok(0.0));
        assert_eq!(false_position_solve(|x| x, -width, width, 0.0, 1), Ok(0.0));
        assert_eq!(secant_solve(|x| x, width, -width, 0.0, 1), Ok(0.0));
    }
    for (a, b) in [(0.0, 100.0), (100.0, 0.0)] {
        // The first secant step is only 1e-18, yet the residual is still -1.
        let f = |x: f64| x.powi(10) - 1.0;
        assert_eq!(secant_solve(f, a, b, 1e-12, 100), Err(MathError::Singular));
        let root = false_position_solve(f, a, b, 1e-12, 100).unwrap();
        assert_close(root, 1.0, 1e-12, "Illinois");

        // Ridders' scaled radicand underflows on the first panel.
        let skewed = |x: f64| (x - 25.0) * 1e-200 + (x - 50.0).max(0.0) * 1e200;
        assert_eq!(ridder_solve(skewed, a, b, 1e-12, 100), Ok(25.0));
    }
}

#[test]
fn ridder_confirms_a_rounded_endpoint_without_restarting_bisection() {
    // The exponential interpolation rounds to the same endpoint while
    // the opposite endpoint is still far from the solution.
    for (a, b) in [(0., 4.), (4., 0.)] {
        let x = ridder_solve(|x| x.exp() - 35., a, b, 1e-12, 8).unwrap();
        assert_close(x, 35_f64.ln(), 1e-12, "near-endpoint Ridder");
        // A rounded step alone does not establish convergence.
        let skewed = |x: f64| (x - 3.) * if x < 3. { 1e-100 } else { 1e100 };
        assert_eq!(
            ridder_solve(skewed, a, b, 1e-12, 1),
            Err(MathError::MaxIterations)
        );
        assert_close(
            ridder_solve(skewed, a, b, 1e-12, 50).unwrap(),
            3.,
            1e-12,
            "skewed Ridder",
        );
    }
}

#[test]
fn secant_uses_the_last_nonzero_slope_before_rounding_stalls() {
    for scale in [1.0, 1e-200, 1e200] {
        let root = secant_solve(|x| scale * (x * x - 7.0), 2.0, 4.0, 1e-12, 100).unwrap();
        assert_close(root, 7.0_f64.sqrt(), 1e-12, "rounded secant root");
    }
    let tiny = secant_solve(|x| x + 1e-20, -1e308, 1e308, 1e-24, 100).unwrap();
    assert_close(tiny, -1e-20, 1e-24, "underflowing residual ratio");
    // Both the sampled and projected displacements are tiny on this positive plateau.
    for amplitude in [1e-14, 0.9] {
        let positive = |x: f64| 1.0 + amplitude * (1e60 * x).tanh();
        assert!(secant_solve(positive, 0.0, 1e-60, 1e-12, 100).is_err());
    }
}

#[test]
fn newton_safe_rechecks_tiny_steps_across_a_steep_transition() {
    for (a, b, scale) in [(-2.0, 2.0, 1e18), (2.0, -2.0, 1e30)] {
        let f = |x: f64| {
            assert!((-2.0..=2.0).contains(&x));
            let t = (scale * x).tanh();
            (x - 1.0 + 0.1 * t, 1.0 + 0.1 * scale * (1.0 - t * t))
        };
        assert_eq!(
            newton_safe_solve(f, a, b, 1e-12, 1),
            Err(MathError::MaxIterations)
        );
        let root = newton_safe_solve(f, a, b, 1e-12, 100).unwrap();
        assert_close(root, 0.9, 1e-12, "steep transition");
        assert!(f(root).0.abs() <= 1e-12);
    }
}

#[test]
fn root_solvers_keep_newton_probes_in_bounds_at_any_residual_scale() {
    for scale in [1e-200, 1.0, 1e200] {
        let root = newton_safe_solve_with_guess(
            |x| {
                assert!((0.0..=1.0).contains(&x), "out-of-bracket probe: {x}");
                (
                    (x.powi(6) - 0.95_f64.powi(6)) * scale,
                    6.0 * x.powi(5) * scale,
                )
            },
            1.0,
            0.0,
            0.8,
            1e-12,
            100,
        )
        .unwrap();
        assert_close(root, 0.95, 1e-12, "safeguarded Newton");
    }
}

#[test]
fn newton_safe_lifts_endpoint_curvature_on_either_side() {
    for root in [1., 2.] {
        let p = Dual2::<1>::variable(root * root * root, 0);
        let x = try_newton_safe_solve_ad(
            |x: Dual2<1>| {
                assert!((1.0..=2.0).contains(&x.val));
                (x * x * x - p, x * x * 3.)
            },
            2.,
            1.,
            1e-14,
            100,
        )
        .unwrap();
        assert_close(
            x.d2[0][0],
            -2. / (9. * root.powi(5)),
            1e-9,
            "cubic curvature",
        );
    }
}

#[test]
fn fallible_brent_preserves_the_first_pricing_error_and_the_callers_tape() {
    use ql_math::try_brent_solve;
    let guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|tx| tx.input(1.));
    let mark = || TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let before = mark();
    for (reject, expected) in [(0., 1), (1., 2), (0.5, 3)] {
        let mut calls = 0;
        let root = try_brent_solve(
            |x| {
                calls += 1;
                let value = (p * x - 0.5).val();
                if x == reject { Err("price") } else { Ok(value) }
            },
            0.,
            1.,
            0.,
            8,
            |_| "solver",
        );
        assert_eq!(root, Err("price"));
        assert_eq!(calls, expected);
        assert_eq!(mark(), before);
    }
    assert_eq!(
        try_brent_solve(Ok, 1., 2., 0., 8, |e| e),
        Err(MathError::NotBracketed)
    );
    guard.stop();
}

#[test]
fn scalar_root_trials_are_disposable_even_when_the_callback_records() {
    use ql_math::{brent_solve, halley_solve, newton_solve};
    let guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|tx| tx.input(1.));
    let mark = || TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let before = mark();
    let f = |x: f64| (p * x - 0.5).val();
    let df = |x| (f(x), 1.);
    for result in [
        brent_solve(f, 0., 1., 0., 8),
        bisection_solve(f, 0., 1., 0., 8),
        false_position_solve(f, 0., 1., 0., 8),
        secant_solve(f, 0., 1., 0., 8),
        ridder_solve(f, 0., 1., 0., 8),
        newton_solve(df, 0., 0., 8),
        newton_safe_solve(df, 0., 1., 0., 8),
        halley_solve(|x| (f(x), 1., 0.), 0., 0., 8),
    ] {
        assert_eq!(result, Ok(0.5));
    }
    assert!(brent_solve(f, 1., 2., 0., 8).is_err());
    assert_eq!(mark(), before);
    guard.stop();
}

#[test]
fn rejected_root_probes_do_not_rewind_a_replacement_tape() {
    let replace_recording = || {
        TapeScope::start_recording();
        TapeScope::with_active(|t| (t.input(2.0), t.input(3.0)));
        f64::NAN
    };
    for newton in [false, true] {
        let guard = TapeScope::guard();
        TapeScope::with_active(|t| t.input(1.0));
        TapeScope::set_mark();
        let solve = if newton {
            try_newton_safe_solve_ad(|_| (replace_recording(), 1.0), 0.0, 1.0, 1e-8, 10)
        } else {
            try_bisection_solve_ad(|_| replace_recording(), 0.0, 1.0, 1e-8, 10)
        };
        assert_eq!(solve, Err(MathError::NonFiniteEvaluation));
        let tape = guard.stop().unwrap();
        assert_eq!((tape.len(), tape.mark()), (2, 0));
    }
}

#[test]
fn nested_root_solvers_recover_the_third_derivative_on_both_brackets() {
    use ql_ad::Jet1;
    use ql_math::{brent_solve_ad, brent_solve_ad_analytic};
    type J = Jet1<Dual2<1>>;
    let p = J::variable(Dual2::variable(4., 0));
    let f = |x: J| x * x - p;
    for (a, b) in [(1., 3.), (1.999999, 2.000001)] {
        for root in [
            brent_solve_ad(f, a, b, 1e-14, 100),
            brent_solve_ad_analytic(f, |x| (J::from_f64(2. * x), 2.), a, b, 1e-14, 100),
            try_newton_safe_solve_ad(|x| (f(x), x * 2.), a, b, 1e-14, 100),
        ] {
            let x = root.unwrap();
            assert_close(x.val(), 2., 1e-13, "square root");
            assert_close(x.dv.val, 0.25, 1e-12, "first");
            assert_close(x.dv.d1[0], -1. / 32., 1e-12, "second");
            assert_close(x.dv.d2[0][0], 3. / 256., 1e-12, "third");
        }
    }
}

#[test]
fn all_five_try_solve_ad_wrappers_lift_exact_dual2_and_reverse_tape_hessians() {
    // Solve q * x^2 - p = 0 => x*(p, q) = sqrt(p / q) at (p, q) = (2.0, 3.0).
    let expected = (Dual2::<2>::variable(2.0, 0) / Dual2::variable(3.0, 1)).sqrt();

    type AdSolverFn<T> = fn(Box<dyn FnMut(T) -> T>, f64, f64) -> Result<T, MathError>;
    let solvers_dual2: [(&str, AdSolverFn<Dual2<2>>); 4] = [
        ("bisection_ad", |f, a, b| {
            try_bisection_solve_ad(f, a, b, 1e-13, 120)
        }),
        ("false_position_ad", |f, a, b| {
            try_false_position_solve_ad(f, a, b, 1e-13, 120)
        }),
        ("secant_ad", |f, a, b| {
            try_secant_solve_ad(f, a, b, 1e-13, 120)
        }),
        ("ridder_ad", |f, a, b| {
            try_ridder_solve_ad(f, a, b, 1e-13, 120)
        }),
    ];

    for (name, solver) in solvers_dual2 {
        let p = Dual2::<2>::variable(2.0, 0);
        let q = Dual2::<2>::variable(3.0, 1);
        let out = solver(Box::new(move |x| q * x * x - p), 0.2, 2.0).unwrap();
        assert_close(out.val, expected.val, 1e-11, name);
        for i in 0..2 {
            assert_close(out.d1[i], expected.d1[i], 1e-9, name);
            for j in 0..2 {
                assert_close(out.d2[i][j], expected.d2[i][j], 1e-7, name);
            }
        }
    }

    // Check Dual<2>, Dual2<2>, and reverse TapeVar Hessian on try_newton_safe_solve_ad.
    let p_d = Dual::<2>::variable(2.0, 0);
    let q_d = Dual::<2>::variable(3.0, 1);
    let ns_d = try_newton_safe_solve_ad(
        |x: Dual<2>| (q_d * x * x - p_d, q_d * x * 2.0),
        0.2,
        2.0,
        1e-13,
        100,
    )
    .unwrap();
    assert_close(ns_d.d[0], expected.d1[0], 1e-12, "newton_safe_ad Dual d0");
    assert_close(ns_d.d[1], expected.d1[1], 1e-12, "newton_safe_ad Dual d1");

    let p2 = Dual2::<2>::variable(2.0, 0);
    let q2 = Dual2::<2>::variable(3.0, 1);
    let ns_d2 = try_newton_safe_solve_ad(
        |x: Dual2<2>| (q2 * x * x - p2, q2 * x * 2.0),
        0.2,
        2.0,
        1e-13,
        100,
    )
    .unwrap();
    for i in 0..2 {
        assert_close(
            ns_d2.d1[i],
            expected.d1[i],
            1e-12,
            "newton_safe_ad Dual2 d1",
        );
        for j in 0..2 {
            assert_close(
                ns_d2.d2[i][j],
                expected.d2[i][j],
                1e-8,
                "newton_safe_ad Dual2 d2",
            );
        }
    }

    // Reverse-mode tape Hessian + singular-root checkpoint rollback.
    let guard = TapeScope::guard_with_hessian();
    let vars = TapeScope::with_active(|t| {
        let p = t.input(2.0);
        let q = t.input(3.0);
        t.set_mark();
        [p, q]
    });
    assert_eq!(
        try_ridder_solve_ad(|x: TapeVar| (x - vars[0]).powf(3.0), 0.0, 4.0, 1e-12, 100),
        Err(MathError::Singular)
    );
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (2, 2));

    let out_tape = try_newton_safe_solve_ad(
        |x: TapeVar| (vars[1] * x * x - vars[0], vars[1] * x * 2.0),
        0.2,
        2.0,
        1e-13,
        100,
    )
    .unwrap();
    let (v, g, h) = guard
        .stop()
        .unwrap()
        .value_grad_and_hessian(&out_tape, &vars);
    assert_close(v, expected.val, 1e-12, "tape val");
    for i in 0..2 {
        assert_close(g[i], expected.d1[i], 1e-11, "tape grad");
        for j in 0..2 {
            assert_close(h[i][j], expected.d2[i][j], 1e-8, "tape hess");
        }
    }
}

fn rosenbrock_val(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..x.len() - 1 {
        let t1 = 1.0 - x[i];
        let t2 = x[i + 1] - x[i] * x[i];
        s += t1 * t1 + 100.0 * t2 * t2;
    }
    s
}

fn rosenbrock_fg(x: &[f64]) -> (f64, Vec<f64>) {
    let n = x.len();
    let mut g = vec![0.0; n];
    let mut s = 0.0;
    for i in 0..n - 1 {
        let t1 = 1.0 - x[i];
        let t2 = x[i + 1] - x[i] * x[i];
        s += t1 * t1 + 100.0 * t2 * t2;
        g[i] += -2.0 * t1 - 400.0 * x[i] * t2;
        g[i + 1] += 200.0 * t2;
    }
    (s, g)
}

#[test]
fn simplex_bfgs_and_conjugate_gradient_solve_rosenbrock_and_constrained_bowls() {
    let start = [-1.2, 1.0];

    // 1. Nelder-Mead Simplex on 2D Rosenbrock.
    let nm = minimize_nelder_mead(&start, &NelderMeadConfig::default(), rosenbrock_val).unwrap();
    assert!(nm.converged);
    assert_close(nm.solution[0], 1.0, 1e-6, "Nelder-Mead x0");
    assert_close(nm.solution[1], 1.0, 1e-6, "Nelder-Mead x1");
    assert!(nm.objective < 1e-12);

    // 2. BFGS on 4D Rosenbrock.
    let bfgs = minimize_bfgs(
        &[-1.2, 1.0, -1.2, 1.0],
        &BfgsConfig::default(),
        rosenbrock_fg,
    )
    .unwrap();
    assert!(bfgs.converged);
    for &xi in &bfgs.solution {
        assert_close(xi, 1.0, 1e-7, "BFGS 4D Rosenbrock");
    }

    // 3. Conjugate Gradient (both Polak-Ribiere and Fletcher-Reeves) on 2D Rosenbrock.
    for update in [
        ConjugateGradientUpdate::PolakRibiere,
        ConjugateGradientUpdate::FletcherReeves,
    ] {
        let cfg = ConjugateGradientConfig {
            update,
            max_iterations: 4_000,
            ..ConjugateGradientConfig::default()
        };
        let cg = minimize_conjugate_gradient(&start, &cfg, rosenbrock_fg).unwrap();
        assert!(cg.converged, "CG {update:?} did not converge");
        assert_close(cg.solution[0], 1.0, 1e-6, "CG x0");
        assert_close(cg.solution[1], 1.0, 1e-6, "CG x1");
    }

    // 4. Constrained bowl where unconstrained min (3.0, -2.0) lies outside box [0, 2] x [-1, 2],
    // so active KKT solution is (2.0, -1.0).
    let bowl_fg = |x: &[f64]| {
        let dx = x[0] - 3.0;
        let dy = x[1] + 2.0;
        (dx * dx + 2.0 * dy * dy, vec![2.0 * dx, 4.0 * dy])
    };
    let bfgs_box = minimize_bfgs(
        &[0.5, 0.5],
        &BfgsConfig {
            lower: vec![0.0, -1.0],
            upper: vec![2.0, 2.0],
            ..BfgsConfig::default()
        },
        bowl_fg,
    )
    .unwrap();
    assert!(bfgs_box.converged);
    assert_close(bfgs_box.solution[0], 2.0, 1e-10, "BFGS active upper bound");
    assert_close(bfgs_box.solution[1], -1.0, 1e-10, "BFGS active lower bound");
}

#[test]
fn simplex_needs_both_tolerances_and_contracts_at_a_bound() {
    let cfg = NelderMeadConfig {
        x_tol: 0.1,
        f_tol: 1e-14,
        ..Default::default()
    };
    let result = minimize_nelder_mead(&[0.], &cfg, |x| (x[0] - 0.03).powi(2)).unwrap();
    assert!(result.converged && result.objective < 1e-12, "{result:?}");

    let at_bound = NelderMeadConfig {
        lower: vec![0.],
        upper: vec![1.],
        ..Default::default()
    };
    let result = minimize_nelder_mead(&[0.], &at_bound, |x| {
        assert!((0. ..=1.).contains(&x[0]));
        x[0]
    })
    .unwrap();
    assert!(result.converged && result.solution == [0.], "{result:?}");

    for (width, start, target, step_size) in [
        (0.1, [0., 0.], [0.05, 0.05], 0.1),
        (0.1, [0.03, 0.07], [0.01, 0.06], 0.1),
        (0.2, [0.2, 0.2], [0., 0.2], 0.01),
        (1., [0.3, 0.7], [0.9, 0.7], 0.1),
    ] {
        let cfg = NelderMeadConfig {
            step_size,
            lower: vec![0.; 2],
            upper: vec![width; 2],
            ..Default::default()
        };
        let result = minimize_nelder_mead(&start, &cfg, |x| {
            assert!(x.iter().all(|v| (0. ..=width).contains(v)));
            (x[0] - target[0]).powi(2) + (x[1] - target[1]).powi(2)
        })
        .unwrap();
        assert!(result.converged && result.objective < 1e-12, "{result:?}");
    }
}

#[test]
fn simplex_geometry_respects_parameter_units_at_both_ends_of_the_range() {
    for scale in [1., 1e-250, 1e280, 1e308] {
        let lower = vec![0.9 * scale];
        let upper = vec![1.1 * scale];
        let x_tol = 1e-8 * scale;
        let nm = NelderMeadConfig {
            step_size: 0.25,
            f_tol: 0.01,
            x_tol,
            lower: lower.clone(),
            upper: upper.clone(),
            max_iterations: 100,
        };
        let sa = SimulatedAnnealingConfig {
            x_tol,
            initial_temperature: 0.,
            max_iterations: 100,
            ..SimulatedAnnealingConfig::with_bounds(lower, upper)
        };
        let objective = |x: &[f64]| (x[0] / scale - 1.025).powi(2);
        for result in [
            minimize_nelder_mead(&[scale], &nm, objective),
            minimize_simulated_annealing(&[scale], &sa, objective),
        ] {
            let report = result.unwrap();
            assert!(report.converged, "{report:?}");
            assert_close(report.solution[0] / scale, 1.025, 1e-7, "simplex position");
        }
    }
}

#[test]
fn optimizer_probes_do_not_append_to_the_callers_hessian_tape() {
    use ql_math::{LbfgsbConfig, minimize_lbfgsb, minimize_projected_lbfgs};
    let guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|t| t.input(1.));
    let mark = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = mark();
    let objective = |x: &[f64]| {
        let error = p - x[0];
        (error * error).val()
    };
    let gradient = |x: &[f64]| (objective(x), vec![2. * (x[0] - 1.)]);
    let bounds = LbfgsbConfig {
        lower: vec![-2.],
        upper: vec![2.],
        ..Default::default()
    };
    minimize_nelder_mead(&[0.], &Default::default(), objective).unwrap();
    assert_eq!(mark(), before);
    minimize_bfgs(&[0.], &Default::default(), gradient).unwrap();
    assert_eq!(mark(), before);
    minimize_lbfgsb(&[0.], &bounds, |x| Ok(gradient(x))).unwrap();
    assert_eq!(mark(), before);
    assert!(
        minimize_projected_lbfgs(&[0.], &bounds, |x| {
            let (v, g) = gradient(x);
            Ok((if x[0] == 0. { v } else { f64::NAN }, g))
        })
        .is_err()
    );
    assert_eq!(mark(), before);
    guard.stop();
}

#[test]
fn annealing_respects_short_budgets_even_during_expansion_or_shrinkage() {
    for (temperature, budget) in [(0., 1), (10., 2), (10., 3)] {
        let cfg = SimulatedAnnealingConfig {
            initial_temperature: temperature,
            max_iterations: budget,
            scheme: SimulatedAnnealingScheme::ConstantFactor {
                epsilon: 0.2,
                moves_per_step: usize::MAX,
            },
            ..SimulatedAnnealingConfig::with_bounds(vec![-1.], vec![1.])
        };
        let mut calls = 0;
        let result = minimize_simulated_annealing(&[0.], &cfg, |x| {
            calls += 1;
            x[0] * x[0]
        })
        .unwrap();
        assert_eq!(result.iterations, budget);
        assert_eq!(result.evaluations, calls);
        assert_eq!(calls, 2 + budget);
        assert_eq!(result.objective, 0.);
    }
}

#[test]
fn population_methods_keep_finite_candidates_when_box_width_overflows() {
    let lo = vec![-1e308];
    let hi = vec![1e308];
    let check = |x: &[f64]| {
        assert!((-1e308..=1e308).contains(&x[0]));
        0.
    };
    let mut de = DifferentialEvolutionConfig::with_bounds(lo.clone(), hi.clone());
    let mut pso = ParticleSwarmConfig::with_bounds(lo, hi);
    for result in [
        minimize_differential_evolution(&de, check),
        minimize_particle_swarm(&pso, check),
    ] {
        assert!(result.unwrap().solution[0].is_finite());
    }
    de.population_size = usize::MAX;
    pso.swarm_size = usize::MAX;
    for result in [
        minimize_differential_evolution(&de, |_| unreachable!()),
        minimize_particle_swarm(&pso, |_| unreachable!()),
    ] {
        assert!(matches!(
            result,
            Err(ql_math::OptimizationError::InvalidConfig(_))
        ));
    }
}

#[test]
fn disabled_mutation_and_attraction_do_not_multiply_an_infinite_displacement() {
    let run = |scale: f64| {
        let lo = vec![-scale];
        let hi = vec![scale];
        let de = DifferentialEvolutionConfig {
            stepsize_weight: 0.,
            max_generations: 4,
            ..DifferentialEvolutionConfig::with_bounds(lo.clone(), hi.clone())
        };
        let ps = ParticleSwarmConfig {
            cognitive_c1: 0.,
            social_c2: 0.,
            max_iterations: 4,
            ..ParticleSwarmConfig::with_bounds(lo, hi)
        };
        let objective = |x: &[f64]| (x[0] / scale - 0.7).powi(2);
        [
            minimize_differential_evolution(&de, objective).unwrap(),
            minimize_particle_swarm(&ps, objective).unwrap(),
        ]
    };
    let scale = 1.79e308;
    for (ordinary, large) in run(1.).into_iter().zip(run(scale)) {
        assert_eq!(ordinary.evaluations, large.evaluations);
        assert_eq!(ordinary.iterations, large.iterations);
        assert_close(
            large.solution[0] / scale,
            ordinary.solution[0],
            1e-14,
            "proposal",
        );
    }
}

#[test]
fn global_metaheuristics_solve_rastrigin_rosenbrock_and_are_seed_deterministic() {
    // Multimodal 3D Rastrigin: global min at (0, 0, 0) with value 0, surrounded by local minima at integers.
    let rastrigin = |x: &[f64]| -> f64 {
        let a = 10.0;
        a * x.len() as f64
            + x.iter()
                .map(|&xi| xi * xi - a * (std::f64::consts::TAU * xi).cos())
                .sum::<f64>()
    };

    // 1. Differential Evolution (Rand1Bin on multimodal Rastrigin + BestMemberWithJitter on Rosenbrock) + determinism.
    let mut de_cfg = DifferentialEvolutionConfig::with_bounds(vec![-5.12; 3], vec![5.12; 3]);
    de_cfg.population_size = 60;
    de_cfg.max_generations = 600;
    let de1 = minimize_differential_evolution(&de_cfg, rastrigin).unwrap();
    let de2 = minimize_differential_evolution(&de_cfg, rastrigin).unwrap();
    assert_eq!(de1, de2, "DE must be bit-deterministic for fixed seed");
    for &xi in &de1.solution {
        assert_close(xi, 0.0, 1e-5, "DE Rastrigin coordinate");
    }

    let mut de_best_cfg =
        DifferentialEvolutionConfig::with_bounds(vec![-5.0, -5.0], vec![5.0, 5.0]);
    de_best_cfg.strategy = DifferentialEvolutionStrategy::BestMemberWithJitter;
    de_best_cfg.population_size = 50;
    de_best_cfg.max_generations = 600;
    let de_ros = minimize_differential_evolution(&de_best_cfg, rosenbrock_val).unwrap();
    assert_close(
        de_ros.solution[0],
        1.0,
        1e-5,
        "DE BestMemberWithJitter Rosenbrock x0",
    );
    assert_close(
        de_ros.solution[1],
        1.0,
        1e-5,
        "DE BestMemberWithJitter Rosenbrock x1",
    );

    // 2. Simulated Annealing (ConstantBudget & ConstantFactor) on 2D Rastrigin and constrained bowl.
    let sa_cfg = SimulatedAnnealingConfig {
        lower: vec![-5.12, -5.12],
        upper: vec![5.12, 5.12],
        step_size: 0.4,
        initial_temperature: 15.0,
        scheme: SimulatedAnnealingScheme::ConstantBudget {
            budget_moves: 4_000,
            alpha: 2.0,
        },
        x_tol: 1e-7,
        max_iterations: 8_000,
        seed: 12345,
    };
    let sa = minimize_simulated_annealing(&[2.7, -3.3], &sa_cfg, rastrigin).unwrap();
    assert_close(sa.solution[0], 0.0, 1e-4, "SA Rastrigin x0");
    assert_close(sa.solution[1], 0.0, 1e-4, "SA Rastrigin x1");

    let sa_factor = SimulatedAnnealingConfig {
        scheme: SimulatedAnnealingScheme::ConstantFactor {
            epsilon: 0.15,
            moves_per_step: 40,
        },
        ..SimulatedAnnealingConfig::with_bounds(vec![0.0, -1.0], vec![2.0, 2.0])
    };
    let sa_box = minimize_simulated_annealing(&[0.5, 0.5], &sa_factor, |x| {
        (x[0] - 3.0).powi(2) + (x[1] + 2.0).powi(2)
    })
    .unwrap();
    assert_close(sa_box.solution[0], 2.0, 1e-4, "SA box bound x0");
    assert_close(sa_box.solution[1], -1.0, 1e-4, "SA box bound x1");

    // 3. Particle Swarm Optimization on 2D Rosenbrock and Rastrigin.
    let mut pso_cfg = ParticleSwarmConfig::with_bounds(vec![-5.12, -5.12], vec![5.12, 5.12]);
    pso_cfg.swarm_size = 60;
    pso_cfg.max_iterations = 600;
    let pso_ras = minimize_particle_swarm(&pso_cfg, rastrigin).unwrap();
    let pso_ras2 = minimize_particle_swarm(&pso_cfg, rastrigin).unwrap();
    assert_eq!(pso_ras, pso_ras2, "PSO must be bit-deterministic");
    assert_close(pso_ras.solution[0], 0.0, 1e-4, "PSO Rastrigin x0");
    assert_close(pso_ras.solution[1], 0.0, 1e-4, "PSO Rastrigin x1");

    let pso_ros = minimize_particle_swarm(&pso_cfg, rosenbrock_val).unwrap();
    assert_close(pso_ros.solution[0], 1.0, 1e-4, "PSO Rosenbrock x0");
    assert_close(pso_ros.solution[1], 1.0, 1e-4, "PSO Rosenbrock x1");
}

#[test]
fn monotone_spread_bracketing_and_brent_guards_and_error_propagation() {
    use ql_math::{bracket_monotone_spread, solve_monotone_spread_brent};

    for (at_zero, dir) in [
        (0.0, 1.0),
        (-0.0, 1.0),
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (1.0, 0.0),
        (1.0, f64::NAN),
        (1.0, f64::NEG_INFINITY),
    ] {
        let mut calls = 0usize;
        let out = bracket_monotone_spread::<&str>(at_zero, dir, |_| {
            calls += 1;
            Ok(Some(-1.0))
        });
        assert_eq!(out, Ok(None));
        assert_eq!(calls, 0);
    }

    // Odd-LSB domain boundary in (0.01, 0.02): midpoint between `boundary` (odd LSB)
    // and `boundary.next_up()` (even LSB) rounds ties-to-even to `bad == Some(trial)`.
    let boundary = f64::from_bits(0.015_f64.to_bits() | 1);
    let mut calls = 0usize;
    let unbracketed = bracket_monotone_spread::<&str>(1.0, 1.0, |s| {
        calls += 1;
        Ok((s <= boundary).then_some(1.0))
    });
    assert_eq!(unbracketed, Ok(None));
    assert!(
        calls < 80,
        "expected ULP termination without spinning, got {calls} calls"
    );

    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            solve_monotone_spread_brent(non_finite, 1.0, 100, "no_root", |_| Ok(Some(0.0))),
            Err("no_root")
        );
    }
    assert_eq!(
        solve_monotone_spread_brent(0.0, 1.0, 100, "no_root", |_| Err("unexpected")),
        Ok(0.0)
    );

    let root =
        solve_monotone_spread_brent(-0.037, 1.0, 100, "no_root", |s| Ok(Some(s - 0.037))).unwrap();
    assert_close(root, 0.037, 1e-15, "monotone spread brent root");

    for sign in [-1.0, 1.0] {
        let (root, (lo, hi)) =
            ql_math::solve_monotone_spread_with_bracket(-1.5, sign * 1e308, 100, "no_root", |x| {
                Ok(Some(sign * x / 1e308 - 1.5))
            })
            .unwrap();
        assert!((lo..=hi).contains(&root));
        assert_close(root / 1e308, sign * 1.5, 1e-14, "finite endpoint");
    }

    // Fatal Err inside Brent refinement after initial [0.02, 0.04] bracketing must propagate.
    let err = solve_monotone_spread_brent(-0.03, 1.0, 100, "no_root", |s| {
        if (s - 0.03).abs() < 0.005 {
            Err("fatal_eval")
        } else {
            Ok(Some(s - 0.03))
        }
    });
    assert_eq!(err, Err("fatal_eval"));
}
