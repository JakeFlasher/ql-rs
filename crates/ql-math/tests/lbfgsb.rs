use ql_math::{ProjectedLbfgsConfig as Config, ProjectedLbfgsError as Error, minimize_lbfgsb};

fn config(lower: &[f64], upper: &[f64]) -> Config {
    Config {
        lower: lower.to_vec(),
        upper: upper.to_vec(),
        memory: 3,
        projected_gradient_tol: 1e-8,
        // Only accept KKT convergence in these analytic-gradient problems.
        relative_f_tol: 1e-16,
        ..Config::default()
    }
}

// Recompute first-order conditions from the objective, not the optimizer's norm.
fn kkt(x: &[f64], g: &[f64], cfg: &Config, tol: f64) {
    for (i, (&value, &grad)) in x.iter().zip(g).enumerate() {
        let (lo, hi) = (cfg.lower[i], cfg.upper[i]);
        assert!(value.is_finite() && (lo..=hi).contains(&value));
        if value != hi {
            assert!(grad >= -tol, "coordinate {i}: {value}, gradient {grad}");
        }
        if value != lo {
            assert!(grad <= tol, "coordinate {i}: {value}, gradient {grad}");
        }
    }
}

#[test]
fn coupled_active_and_free_coordinates() {
    // QuantLib deb55dc: x=(1, 1/3), f=16/3, g=(-16/3, 0).
    // Pin a third coordinate and start outside the box.
    let cfg = config(&[-1., -3., 0.25], &[1., 3., 0.25]);
    let eval = |x: &[f64]| {
        let (a, b, c) = (x[0] - 3., x[1] + 1., x[2] - 0.25);
        (
            2. * a * a + 2. * a * b + 1.5 * b * b + c,
            vec![4. * a + 2. * b, 2. * a + 3. * b, 1.],
        )
    };
    let r = minimize_lbfgsb(&[-10., 3., 99.], &cfg, |x| {
        assert!((-1.0..=1.0).contains(&x[0]) && (-3.0..=3.0).contains(&x[1]));
        assert_eq!(x[2], 0.25);
        Ok(eval(x))
    })
    .unwrap();
    let (f, grad) = eval(&r.solution);
    assert!(r.converged, "{r:?}");
    assert!((f - 16. / 3.).abs() < 1e-12);
    assert!((r.solution[1] - 1. / 3.).abs() < 1e-8);
    kkt(&r.solution, &grad, &cfg, 1e-8);
}

fn rosenbrock(x: &[f64]) -> (f64, Vec<f64>) {
    let mut grad = vec![0.; x.len()];
    let mut value = 0.;
    for i in 0..x.len() - 1 {
        let a = 1. - x[i];
        let b = x[i + 1] - x[i] * x[i];
        value += a * a + 100. * b * b;
        grad[i] -= 2. * a + 400. * x[i] * b;
        grad[i + 1] += 200. * b;
    }
    (value, grad)
}

#[test]
fn rosenbrock_small_memory_and_active_box() {
    // Current upstream tests both n>m and the clipped minimizer (.5,.25).
    for n in [2, 20] {
        let bounded = n == 2;
        let lo = if bounded { -2. } else { f64::NEG_INFINITY };
        let hi = if bounded { 0.5 } else { f64::INFINITY };
        let cfg = config(&vec![lo; n], &vec![hi; n]);
        let r = minimize_lbfgsb(&vec![-1.; n], &cfg, |x| Ok(rosenbrock(x))).unwrap();
        let (f, grad) = rosenbrock(&r.solution);
        assert!(r.converged, "{r:?}");
        kkt(&r.solution, &grad, &cfg, 1e-8);
        if bounded {
            assert_eq!(r.solution[0], 0.5);
            assert!((r.solution[1] - 0.25).abs() < 1e-8);
            assert!((f - 0.25).abs() < 1e-12);
        } else {
            assert!(f < 1e-12 && r.solution.iter().all(|&y| (1. - y).abs() < 1e-6));
        }
    }
}

#[test]
fn linear_descent_is_not_stationary_even_after_translation() {
    for (center, radius, slope) in [(0., 2., 0.001), (1e16, 10., -1.)] {
        let (lo, hi) = (center - radius, center + radius);
        let cfg = config(&[lo], &[hi]);
        let r = minimize_lbfgsb(&[center], &cfg, |x| {
            Ok((slope * (x[0] - center), vec![slope]))
        })
        .unwrap();
        assert!(r.converged);
        assert_eq!(r.solution[0], if slope > 0. { lo } else { hi });
        assert_eq!(r.objective, -radius * slope.abs());
        kkt(&r.solution, &[slope], &cfg, 0.);
    }
}

#[test]
fn discount_strip_recovers_both_piecewise_forward_rates() {
    let times = [0.25_f64, 1., 2., 4., 7.];
    for forwards in [[0.015, 0.043], [0.015, 0.0431]] {
        // Unit-redemption bonds with deterministic forward-rate change at 1y.
        let loadings = |t: f64| [t.min(1.), (t - 1.).max(0.)];
        let discount = |x: &[f64], l: [f64; 2]| (-x[0] * l[0] - x[1] * l[1]).exp();
        let market = times.map(|t| discount(&forwards, loadings(t)));
        let cfg = config(&[0., 0.], &[0.15, 0.15]);
        let r = minimize_lbfgsb(&[0.15, 0.], &cfg, |x| {
            let mut value = 0.;
            let mut g = vec![0.; 2];
            for (&t, q) in times.iter().zip(market) {
                let l = loadings(t);
                let bond = discount(x, l);
                let residual = bond - q;
                value += 0.5 * residual * residual;
                g[0] -= residual * bond * l[0];
                g[1] -= residual * bond * l[1];
            }
            Ok((value, g))
        })
        .unwrap();
        assert!(r.converged, "{r:?}");
        for (got, expected) in r.solution.iter().zip(forwards) {
            assert!((got - expected).abs() < 1e-8, "{got} != {expected}");
        }
        for (&t, q) in times.iter().zip(market) {
            assert!((discount(&r.solution, loadings(t)) - q).abs() < 1e-8);
        }
    }
}

#[test]
fn invalid_objective_and_invalid_boxes_are_not_optima() {
    let cfg = config(&[-1.], &[2.]);
    assert_eq!(
        minimize_lbfgsb(&[0.], &cfg, |_| Ok((1., vec![f64::NAN]))),
        Err(Error::NonFiniteEvaluation)
    );
    assert!(matches!(
        minimize_lbfgsb(&[0.], &cfg, |x| if x[0] == 0. {
            Ok((1., vec![1.]))
        } else {
            Ok((0., vec![]))
        }),
        Err(Error::DimensionMismatch {
            expected: 1,
            actual: 0
        })
    ));
    let err = Error::Callback("missing market".into());
    assert_eq!(minimize_lbfgsb(&[0.], &cfg, |_| Err(err.clone())), Err(err));
    assert!(matches!(
        minimize_lbfgsb(&[0.], &config(&[3.], &[2.]), |_| unreachable!()),
        Err(Error::InvalidBounds { index: 0 })
    ));
}
