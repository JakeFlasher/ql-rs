use ql_math::{ProjectedLbfgsConfig, minimize_projected_lbfgs};

#[test]
fn unconstrained_quadratic_matches_origin() {
    let cfg = ProjectedLbfgsConfig {
        lower: vec![f64::NEG_INFINITY; 2],
        upper: vec![f64::INFINITY; 2],
        ..Default::default()
    };
    let result = minimize_projected_lbfgs(&[3.0, -2.0], &cfg, |x| {
        Ok((0.5 * x.iter().map(|v| v * v).sum::<f64>(), x.to_vec()))
    })
    .unwrap();
    assert!(result.converged);
    assert!(result.solution.iter().all(|v| v.abs() < 1e-9));
}

#[test]
fn deterministic_two_runs() {
    let cfg = ProjectedLbfgsConfig {
        lower: vec![-1.0],
        upper: vec![4.0],
        ..Default::default()
    };
    let f = |x: &[f64]| Ok(((x[0] - 2.0).powi(2), vec![2.0 * (x[0] - 2.0)]));
    assert_eq!(
        minimize_projected_lbfgs(&[0.0], &cfg, f).unwrap(),
        minimize_projected_lbfgs(&[0.0], &cfg, f).unwrap()
    );
}

#[test]
fn bounded_rosenbrock_reaches_interior_minimum() {
    let cfg = ProjectedLbfgsConfig {
        lower: vec![-2.0, -1.0],
        upper: vec![2.0, 3.0],
        max_iterations: 500,
        ..Default::default()
    };
    let rosenbrock = |x: &[f64]| {
        let a = 1.0 - x[0];
        let b = x[1] - x[0] * x[0];
        Ok((
            a * a + 100.0 * b * b,
            vec![-2.0 * a - 400.0 * x[0] * b, 200.0 * b],
        ))
    };
    let result = minimize_projected_lbfgs(&[-1.2, 1.0], &cfg, rosenbrock).unwrap();
    assert!(result.converged, "{result:?}");
    assert!((result.solution[0] - 1.0).abs() < 1e-5);
    assert!((result.solution[1] - 1.0).abs() < 1e-5);
}

#[test]
fn upper_bound_is_respected() {
    let cfg = ProjectedLbfgsConfig {
        lower: vec![-2.0],
        upper: vec![1.0],
        ..Default::default()
    };
    let result = minimize_projected_lbfgs(&[0.0], &cfg, |x| {
        let d = x[0] - 4.0;
        Ok((0.5 * d * d, vec![d]))
    })
    .unwrap();
    assert!(result.converged);
    assert!((result.solution[0] - 1.0).abs() < 1e-10);
}

#[test]
fn shallow_and_large_coordinate_losses_reach_the_correct_bound() {
    for (x0, slope, width) in [(0.0, 1e-3, 2.0), (1e16, -1.0, 10.0)] {
        let (lo, hi) = (x0 - width, x0 + width);
        let cfg = ProjectedLbfgsConfig {
            lower: vec![lo],
            upper: vec![hi],
            ..Default::default()
        };
        let r = minimize_projected_lbfgs(&[x0], &cfg, |x| {
            assert!((lo..=hi).contains(&x[0]));
            Ok((slope * (x[0] - x0), vec![slope]))
        })
        .unwrap();
        assert!(r.converged);
        assert_eq!(r.solution[0], if slope > 0.0 { lo } else { hi });
        assert_eq!(r.objective, -width * slope.abs());
        assert_eq!(r.projected_gradient_norm, 0.0);
    }
}

#[test]
fn budget_or_stagnation_is_not_a_stationarity_certificate() {
    let mut cfg = ProjectedLbfgsConfig {
        lower: vec![-2.],
        upper: vec![2.],
        max_iterations: 1,
        max_line_search: 3,
        ..Default::default()
    };
    let loss = |x: &[f64]| Ok((x[0] * 0.001, vec![0.001]));
    let r = minimize_projected_lbfgs(&[0.], &cfg, loss).unwrap();
    assert_eq!(r.solution[0], -0.004); // best of the three feasible Armijo steps
    assert!(!r.converged);
    assert_eq!(r.projected_gradient_norm, 0.001);

    cfg.max_iterations = 100;
    cfg.relative_f_tol = 0.01;
    let r = minimize_projected_lbfgs(&[0.], &cfg, loss).unwrap();
    assert!(!r.converged && r.iterations < cfg.max_iterations);
    assert_eq!(r.projected_gradient_norm, 0.001);
}

#[test]
fn invalid_bounds_and_malformed_trial_gradients_are_rejected() {
    use ql_math::ProjectedLbfgsError::*;
    for (lower, upper) in [
        (2., 1.),
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
        (f64::NAN, 2.),
    ] {
        let cfg = ProjectedLbfgsConfig {
            lower: vec![lower],
            upper: vec![upper],
            ..Default::default()
        };
        assert!(matches!(
            minimize_projected_lbfgs(&[0.], &cfg, |_| unreachable!()),
            Err(InvalidBounds { index: 0 })
        ));
    }
    let cfg = ProjectedLbfgsConfig {
        lower: vec![-1.],
        upper: vec![1.],
        memory: usize::MAX,
        ..Default::default()
    };
    assert_eq!(
        minimize_projected_lbfgs(&[0.], &cfg, |_| Ok((0., vec![f64::NAN]))),
        Err(NonFiniteEvaluation)
    );
    assert_eq!(
        minimize_projected_lbfgs(&[0.], &cfg, |x| if x[0] == 0. {
            Ok((0., vec![1.]))
        } else {
            Ok((-1., vec![]))
        }),
        Err(DimensionMismatch {
            expected: 1,
            actual: 0
        })
    );
}

#[test]
fn active_bound_does_not_freeze_a_coupled_free_coordinate() {
    let cfg = ProjectedLbfgsConfig {
        lower: vec![-1., -3.],
        upper: vec![1., 3.],
        ..Default::default()
    };
    let r = minimize_projected_lbfgs(&[0., 0.], &cfg, |x| {
        let (a, b) = (x[0] - 3., x[1] + 1.);
        Ok((
            2. * a * a + 2. * a * b + 1.5 * b * b,
            vec![4. * a + 2. * b, 2. * a + 3. * b],
        ))
    })
    .unwrap();
    assert!(r.converged && r.projected_gradient_norm <= cfg.projected_gradient_tol);
    assert_eq!(r.solution[0], 1.);
    assert!(r.gradient[0] < 0.);
    assert!((r.solution[1] - 1. / 3.).abs() < 1e-8);
}
