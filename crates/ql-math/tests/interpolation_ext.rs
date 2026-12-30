use ql_ad::{Dual2, TapeScope};
use ql_math::{
    BackwardFlatInterpolator, BicubicSplineInterpolator, BilinearInterpolator,
    ChebyshevInterpolator, ChebyshevPointsKind, ForwardFlatInterpolator, InterpolationError,
    Interpolator1D, Interpolator2D, Kernel1DKind, KernelInterpolator1D, LagrangeInterpolator,
};

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{ctx}: actual={actual:.17}, expected={expected:.17}, diff={:.3e}, tol={tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn rejected_chebyshev_samples_restore_the_callers_tape() {
    let _guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|t| t.input(2.));
    TapeScope::set_mark();
    let kind = ChebyshevPointsKind::SecondKind;
    assert_eq!(
        ChebyshevInterpolator::<f64>::from_function(usize::MAX, |_| unreachable!(), kind),
        Err(InterpolationError::InvalidParameter)
    );
    let failed =
        ChebyshevInterpolator::from_function(5, |x| p * if x > 0.5 { f64::NAN } else { x }, kind);
    assert_eq!(failed, Err(InterpolationError::NonFiniteNode));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
    let fit = ChebyshevInterpolator::from_function(5, |x| p * p * x, kind).unwrap();
    let (_, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&fit.y[4], &[p]));
    assert_eq!((g[0], h[0][0]), (4., 2.));
}

#[test]
fn monotone_cubic_preserves_straight_lines_at_any_scale() {
    use ql_math::MonotoneCubicInterpolator;
    for scale in [1e-200, -1e-200, 1e308, -1e308, 1.5e308, -1.5e308] {
        let spline =
            MonotoneCubicInterpolator::try_new(vec![0., 1., 2.], vec![-scale, 0., scale]).unwrap();
        assert_eq!(spline.derivative(1.), scale);
        assert_eq!(spline.derivative(0.5), scale);
        assert_close(spline.eval(0.5) / scale, -0.5, 1e-15, "linear value");
    }
    let spline =
        MonotoneCubicInterpolator::try_new(vec![0., 1., 2.], vec![0., 1e-250, 1e100]).unwrap();
    assert!((0. ..=1e-250).contains(&spline.eval(0.5)));
    assert_close(spline.derivative(1.) / 1e-250, 3., 1e-15, "limited slope");
}

#[test]
fn two_node_monotone_cubic_keeps_the_secant_when_values_coincide() {
    use ql_ad::{Real, TapeVar};
    use ql_math::MonotoneCubicInterpolator;

    let rates = [Dual2::<3>::variable(0.03, 0), Dual2::variable(0.03, 1)];
    let spline = MonotoneCubicInterpolator::new(vec![1., 2.], rates.to_vec());
    let _guard = TapeScope::guard_with_hessian();
    let inputs = TapeScope::with_active(|t| [t.input(0.03), t.input(0.03)]);
    let reverse = MonotoneCubicInterpolator::new(vec![1., 2.], inputs.to_vec());
    for t in [0.5, 1., 1.25, 2., 2.5] {
        let query = Dual2::variable(t, 2);
        let zero = spline.eval(query);
        let slope = spline.derivative(query);
        assert_eq!(zero.d1, [2. - t, t - 1., 0.]);
        assert_eq!(slope.d1, [-1., 1., 0.]);
        assert_eq!(zero.d2[2], slope.d1);

        let discount = (-reverse.eval(TapeVar::from_f64(t)) * t).exp();
        let (_, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&discount, &inputs));
        let expected = (-0.03 * t).exp();
        let weights = [2. - t, t - 1.];
        for i in 0..2 {
            assert_close(g[i], -t * weights[i] * expected, 1e-14, "discount delta");
            for j in 0..2 {
                assert_close(
                    h[i][j],
                    t * t * weights[i] * weights[j] * expected,
                    1e-13,
                    "discount gamma",
                );
            }
        }
    }
}

#[test]
fn two_node_cubic_extrapolation_distinguishes_lines_from_custom_slopes() {
    use ql_ad::{Real, TapeVar};
    use ql_math::MonotoneCubicInterpolator;

    let day = 1. / 365.;
    for r in [0.03, 0.0300001] {
        let curve = MonotoneCubicInterpolator::new(vec![day, 2. * day], vec![0.03, r]);
        let slope = (r - 0.03) / day;
        for t in [-30., 30., 60.] {
            assert_close(curve.eval(t), 0.03 + (t - day) * slope, 1e-15, "far zero");
            assert_eq!(curve.derivative(t), slope);
        }
    }
    let flat = MonotoneCubicInterpolator::new(vec![0., 1.], vec![0.03; 2]);
    assert_eq!(flat.eval(1e200), 0.03);
    assert_eq!(flat.derivative(1e200), 0.);

    let _guard = TapeScope::guard_with_hessian();
    let inputs = TapeScope::with_active(|t| [t.input(0.03), t.input(0.03)]);
    let curve = MonotoneCubicInterpolator::new(vec![day, 2. * day], inputs.to_vec());
    let value = curve.eval(TapeVar::from_f64(30.));
    let weight = TapeScope::gradient_from(value).gradient(inputs[1]);
    assert_close(weight, (30. - day) / day, 1e-10, "far node sensitivity");

    // The public fields also admit the Hermite polynomial 3 + x + x^3.
    let custom = MonotoneCubicInterpolator {
        x: vec![0., 1.],
        y: vec![3., 5.],
        slopes: vec![1., 4.],
    };
    for t in [-2., 1.5] {
        assert_eq!(custom.eval(t), 3. + t + t * t * t);
        assert_eq!(custom.derivative(t), 1. + 3. * t * t);
    }
}

#[test]
fn knot_readout_reuses_the_level_and_preserves_a_live_query() {
    use ql_ad::{Real, TapeVar};
    use ql_math::{LinearInterpolator, NaturalCubicSpline};
    let _guard = TapeScope::guard();
    let [l, m, r, q] = TapeScope::with_active(|t| [1., 3., 9., 0.5].map(|v| t.input(v)));
    let knots = vec![0., 0.5, 1.];
    let line = LinearInterpolator::new(knots.clone(), vec![l, m, r]);
    let cubic = NaturalCubicSpline::new(knots, vec![l, m, r]);
    for curve in [&line as &dyn Interpolator1D<_>, &cubic] {
        let before = TapeScope::with_active(|t| t.len());
        let at_knot = curve.eval(TapeVar::from_f64(0.5));
        assert!(at_knot.shares_recorded_node(&m));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        let live = curve.eval(q);
        assert_eq!(live.val(), m.val());
        let g = TapeScope::gradient_from(live);
        assert_eq!([l, m, r].map(|x| g.gradient(x)), [0., 1., 0.]);
        assert_close(
            g.gradient(q),
            curve.derivative(q).val(),
            1e-14,
            "live knot slope",
        );
    }
}

#[test]
fn wide_axis_two_point_splines_reproduce_the_line_and_its_live_slope() {
    use ql_math::{MonotoneCubicInterpolator, NaturalCubicSpline};
    let m = f64::MAX;
    let x = vec![-m, m];
    let value = Dual2::<2>::variable;
    let levels = vec![value(0.1, 0), Dual2::from_value(0.3)];
    let natural = NaturalCubicSpline::new(x.clone(), levels.clone());
    let monotone = MonotoneCubicInterpolator::new(x.clone(), levels);
    for curve in [&natural as &dyn Interpolator1D<_>, &monotone] {
        for u in [-1., 0., 1.] {
            let query = value(u, 1) * m;
            let v = curve.eval(query);
            assert_close(v.val, 0.2 + 0.1 * u, 1e-15, "linear premium");
            assert_close(v.d1[0], 0.5 * (1. - u), 1e-15, "left quote");
            assert_close(v.d1[1], 0.1, 1e-15, "normalized delta");
            assert_close(v.d2[0][1], -0.5, 1e-15, "mixed risk");
            assert_close(curve.derivative(query).val * m, 0.1, 1e-15, "slope");
        }
    }
    let flat = NaturalCubicSpline::new(vec![0., 1.], vec![0.1; 2]);
    assert_eq!(flat.eval(m), 0.1);
    assert_eq!(flat.derivative(m), 0.);
    let identity = NaturalCubicSpline::new(x.clone(), x);
    assert_eq!(identity.eval(1e-100), 1e-100);
    assert_eq!(identity.derivative(0.), 1.);
}

#[test]
fn wide_axis_tensor_splines_reproduce_a_bilinear_surface() {
    let (a, b) = (1e308, 1e-100);
    let (xs, ys) = (vec![-a, a], vec![-b, b]);
    let z = vec![vec![1., -1.], vec![-1., 1.]];
    let linear = BilinearInterpolator::new(xs.clone(), ys.clone(), z.clone());
    let cubic = BicubicSplineInterpolator::new(xs, ys, z);
    for (u, v) in [(0., 0.), (0.25, -0.5), (1., 1.), (-1., 0.5)] {
        let (x, y) = (a * u, b * v);
        for surface in [&linear as &dyn Interpolator2D<_>, &cubic] {
            assert_close(surface.eval(x, y), u * v, 2e-15, "value");
            assert_close(surface.derivative_x(x, y) * a, v, 2e-15, "slope x");
            assert_close(surface.derivative_y(x, y) * b, u, 2e-15, "slope y");
        }
        for xy in [linear.derivative_xy(x, y), cubic.derivative_xy(x, y)] {
            assert_close(xy * a * b, 1., 2e-15, "cross slope");
        }
    }
}

#[test]
fn wide_axis_flat_forwards_agree_with_loglinear_discounting() {
    use ql_math::{FlatForwardInterpolator, LogLinearInterpolator};
    let m = 1e308;
    let xs = vec![-m, m];
    let ys = vec![1., 0.25];
    let f = FlatForwardInterpolator::new(xs.clone(), ys.clone());
    let l = LogLinearInterpolator::new(xs, ys);
    for u in [-1., 0., 1.] {
        let expected = 0.5_f64.powf(u + 1.);
        for curve in [&f as &dyn Interpolator1D<_>, &l] {
            assert_close(curve.eval(u * m), expected, 1e-15, "discount");
            assert_close(
                curve.derivative(u * m) * m,
                -expected * std::f64::consts::LN_2,
                1e-15,
                "slope",
            );
        }
    }
}

#[test]
fn natural_spline_curvature_survives_extreme_but_finite_knot_spacings() {
    use ql_math::NaturalCubicSpline;
    for (h, peak) in [(1e308, 1e308), (1e-300, 1e-300), (4., 1.5e308)] {
        // On the left half, u=(x+h)/h and f/peak = (3u−u³)/2.
        let curve = NaturalCubicSpline::try_new(vec![-h, 0., h], vec![0., peak, 0.]).unwrap();
        assert_close(
            curve.second[1] * h * (h / peak),
            -3.,
            1e-14,
            "central curvature",
        );
        for u in [0., 0.1, 0.5, 0.9, 1.] {
            let x = (u - 1.) * h;
            assert_close(
                curve.eval(x) / peak,
                0.5 * u * (3. - u * u),
                1e-14,
                "rescaled value",
            );
            assert_close(
                curve.derivative(x) * (h / peak),
                1.5 * (1. - u * u),
                1e-14,
                "rescaled slope",
            );
        }
    }
}

#[test]
fn wide_spline_intervals_preserve_constant_values_and_slopes() {
    let xs = vec![-1e200, 0., 1e200];
    let flat = ql_math::NaturalCubicSpline::new(xs.clone(), vec![1.; 3]);
    let surface = BicubicSplineInterpolator::new(xs.clone(), xs, vec![vec![1.; 3]; 3]);
    for x in [-1e200, -5e199, 0., 5e199, 1e200] {
        assert_eq!(flat.eval(x), 1.);
        assert_eq!(flat.derivative(x), 0.);
        assert_eq!(surface.eval(x, -x), 1.);
        assert_eq!(surface.derivative_x(x, -x), 0.);
        assert_eq!(surface.derivative_y(x, -x), 0.);
    }
}

#[test]
fn chebyshev_maps_large_and_adjacent_interval_endpoints() {
    for (a, b) in [(-1e308, 1e308), (1e308, 1.5e308), (1., 1.0_f64.next_up())] {
        let fit = ChebyshevInterpolator::try_new_on_interval(
            a,
            b,
            vec![-1., 1.],
            ChebyshevPointsKind::SecondKind,
        )
        .unwrap();
        assert_eq!(fit.grid_nodes(), [a, b]);
        assert_eq!(fit.eval(a), -1.);
        assert_eq!(fit.eval(b), 1.);
        assert_close(
            fit.derivative(a) * b.midpoint(-a),
            1.,
            1e-15,
            "scaled slope",
        );
    }
}

#[test]
fn chebyshev_checks_rounded_grid_before_sampling() {
    let _guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|t| t.input(3.));
    TapeScope::set_mark();
    for kind in [
        ChebyshevPointsKind::FirstKind,
        ChebyshevPointsKind::SecondKind,
    ] {
        let b = 1_f64.next_up();
        let mut calls = 0;
        let sampled = ChebyshevInterpolator::from_function_on_interval(
            1.,
            b,
            3,
            |x| {
                calls += 1;
                p * x
            },
            kind,
        );
        assert_eq!(calls, 0);
        assert_eq!(sampled.err(), Some(InterpolationError::NonIncreasingNodes));
        let fit = ChebyshevInterpolator::try_new_on_interval(1., b, vec![1., 2., 3.], kind);
        assert_eq!(fit.err(), Some(InterpolationError::NonIncreasingNodes));
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
    }
}

#[test]
fn chebyshev_reproduces_rounded_physical_marks_and_quadratics() {
    for kind in [
        ChebyshevPointsKind::FirstKind,
        ChebyshevPointsKind::SecondKind,
    ] {
        for (a, b, n) in [
            (0., f64::from_bits(1), 2),
            (0., f64::from_bits(3), 2),
            (1., 1_f64.next_up(), 2),
            (1., f64::from_bits(1_f64.to_bits() + 3), 3),
            (0.02, 0.02 + 1e-14, 16),
            (1e8, 1e8 + 1e-6, 9),
        ] {
            let marks = (0..n).map(|i| i as f64).collect();
            let fit = ChebyshevInterpolator::try_new_on_interval(a, b, marks, kind).unwrap();
            let xs = fit.grid_nodes();
            assert!(xs.windows(2).all(|x| a <= x[0] && x[0] < x[1] && x[1] <= b));
            for (&x, &y) in xs.iter().zip(&fit.y) {
                assert_eq!(fit.eval(x), y);
            }
        }

        let (a, b) = (1e8, 1e8 + 1e-6);
        let fit = ChebyshevInterpolator::from_function_on_interval(
            a,
            b,
            9,
            |x| Dual2::<1>::from_value(((x - a) / (b - a)).powi(2)),
            kind,
        )
        .unwrap();
        for x in [a, a.midpoint(b), b] {
            let z = Dual2::variable(x, 0);
            let p = fit.eval(z);
            let t = (x - a) / (b - a);
            assert_close(p.val, t * t, 1e-13, "value");
            assert_close(p.d1[0] * (b - a), 2. * t, 1e-12, "first derivative");
            assert_close(p.d2[0][0] * (b - a).powi(2), 2., 1e-10, "curvature");
            assert_close(fit.derivative(z).val * (b - a), 2. * t, 1e-12, "slope");
        }
    }
}

#[test]
fn exact_kernel_fit_requires_identifiable_node_sensitivities() {
    let xs = vec![0., 1.];
    let ys = vec![Dual2::<1>::variable(0., 0), Dual2::from_value(0.)];
    // Both rows round to (1/2, 1/2). Zero marks conceal the singularity.
    let kernel = Kernel1DKind::Gaussian { bandwidth: 1e20 };
    assert!(KernelInterpolator1D::try_new(xs.clone(), ys.clone(), kernel).is_err());
    let fit = KernelInterpolator1D::try_new_regression(xs, ys, kernel).unwrap();
    assert_eq!(fit.eval(Dual2::from_value(0.)).d1, [0.5]);
}

#[test]
fn derived_interpolation_data_must_be_finite_and_errors_restore_the_tape() {
    use ql_ad::{Real, TapeVar};
    use ql_math::{
        FlatForwardInterpolator, LogLinearInterpolator, MonotoneCubicInterpolator,
        NaturalCubicSpline,
    };

    let xs = vec![0., 2.];
    let ys = vec![Dual2::<1>::variable(1e-200, 0), Dual2::one()];
    let bad = Some(InterpolationError::NonFiniteNode);
    assert_eq!(
        FlatForwardInterpolator::try_new(xs.clone(), ys.clone()).err(),
        bad
    );
    assert_eq!(LogLinearInterpolator::try_new(xs.clone(), ys).err(), bad);

    let _guard = TapeScope::guard_with_hessian();
    let huge = TapeScope::with_active(|t| t.input(f64::MAX));
    TapeScope::set_mark();
    assert_eq!(
        BackwardFlatInterpolator::try_new(xs.clone(), vec![huge; 2]).err(),
        bad
    );
    assert_eq!(
        ForwardFlatInterpolator::try_new(xs.clone(), vec![huge; 2]).err(),
        bad
    );
    let grid = vec![0., 1., 2.];
    let row = vec![TapeVar::zero(), huge, TapeVar::zero()];
    assert_eq!(
        NaturalCubicSpline::try_new(grid.clone(), row.clone()).err(),
        bad
    );
    assert_eq!(
        BicubicSplineInterpolator::try_new(xs, grid, vec![row; 2]).err(),
        bad
    );
    assert_eq!(
        MonotoneCubicInterpolator::try_new(vec![0., 0.5], vec![TapeVar::zero(), huge],).err(),
        bad
    );
    let fit = LagrangeInterpolator::new(vec![0., 1.], vec![huge; 2]);
    assert_eq!(
        fit.eval_with_y(&fit.y, TapeVar::from_f64(f64::NAN)).err(),
        bad
    );
    assert_eq!(
        fit.eval_with_y(&[TapeVar::zero(), huge], TapeVar::from_f64(2.))
            .err(),
        bad
    );
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
}

#[test]
fn backward_and_forward_flat_match_quantlib_oracle_and_ad() {
    let x = vec![0.0, 0.7, 1.5, 2.3, 3.5];
    let y = vec![1.2, 0.8, 1.9, 1.4, 2.5];

    let bf = BackwardFlatInterpolator::try_new(x.clone(), y.clone()).unwrap();
    let ff = ForwardFlatInterpolator::try_new(x.clone(), y.clone()).unwrap();

    // Exact QuantLib 2bcbddf C++ oracle values at x = 1.1.
    assert_close(bf.eval(1.1), 1.9, 1e-15, "bf(1.1)");
    assert_close(bf.primitive(1.1), 1.32, 1e-15, "bf.primitive(1.1)");
    assert_close(ff.eval(1.1), 0.8, 1e-15, "ff(1.1)");
    assert_close(ff.primitive(1.1), 1.16, 1e-15, "ff.primitive(1.1)");

    // Exact node values and boundary extrapolation.
    for (&xi, &yi) in x.iter().zip(&y) {
        assert_close(bf.eval(xi), yi, 1e-15, "bf node");
        assert_close(ff.eval(xi), yi, 1e-15, "ff node");
        assert_eq!(bf.derivative(xi), 0.0);
        assert_eq!(ff.derivative(xi), 0.0);
    }
    assert_close(bf.eval(-1.0), 1.2, 1e-15, "bf left extrap");
    assert_close(bf.eval(5.0), 2.5, 1e-15, "bf right extrap");
    assert_close(ff.eval(-1.0), 1.2, 1e-15, "ff left extrap");
    assert_close(ff.eval(5.0), 2.5, 1e-15, "ff right extrap");

    // Single-node BackwardFlat allowed per QuantLib BackwardFlat::requiredPoints = 1.
    let bf1 = BackwardFlatInterpolator::try_new(vec![2.0], vec![3.5]).unwrap();
    assert_close(bf1.eval(5.0), 3.5, 1e-15, "bf1 eval");
    assert_close(bf1.primitive(4.0), 7.0, 1e-15, "bf1 primitive");

    // Dual2 sensitivity wrt node y[2] and query z in primitive.
    let y_ad = vec![
        Dual2::<2>::from_value(1.2),
        Dual2::from_value(0.8),
        Dual2::variable(1.9, 0),
        Dual2::from_value(1.4),
        Dual2::from_value(2.5),
    ];
    let bf_ad = BackwardFlatInterpolator::try_new(x, y_ad).unwrap();
    let z_ad = Dual2::<2>::variable(1.1, 1);
    let p_ad = bf_ad.primitive(z_ad);
    assert_close(p_ad.val, 1.32, 1e-15, "bf_ad prim val");
    assert_close(p_ad.d1[0], 1.1 - 0.7, 1e-15, "d(prim)/dy2");
    assert_close(p_ad.d1[1], 1.9, 1e-15, "d(prim)/dz");
    assert_close(p_ad.d2[0][1], 1.0, 1e-15, "d2(prim)/dy2 dz");
}

#[test]
fn lagrange_reproduces_polynomials_and_dual2_jets_at_and_away_from_nodes() {
    let x = vec![0.0, 0.7, 1.5, 2.3, 3.5];
    let y = vec![1.2, 0.8, 1.9, 1.4, 2.5];
    let lag = LagrangeInterpolator::try_new(x.clone(), y.clone()).unwrap();

    // QuantLib 2bcbddf C++ oracle values away from and exactly on node x = 1.5.
    assert_close(lag.eval(1.1), 1.447_719_609_582_963_4, 1e-14, "lag(1.1)");
    assert_close(
        lag.derivative(1.1),
        1.560_588_583_259_390_6,
        1e-13,
        "lag'(1.1)",
    );
    assert_close(lag.eval(1.5), 1.9, 1e-15, "lag(1.5)");
    assert_close(
        lag.derivative(1.5),
        0.582_128_068_618_751_5,
        1e-13,
        "lag'(1.5)",
    );

    // Exact degree-4 polynomial reproduction: P(x) = 2 - 1.5 x + 0.8 x^2 - 0.3 x^3 + 0.1 x^4.
    let poly = |t: f64| 2.0 - 1.5 * t + 0.8 * t * t - 0.3 * t.powi(3) + 0.1 * t.powi(4);
    let dpoly = |t: f64| -1.5 + 1.6 * t - 0.9 * t * t + 0.4 * t.powi(3);
    let d2poly = |t: f64| 1.6 - 1.8 * t + 1.2 * t * t;

    let yp: Vec<Dual2<1>> = x.iter().map(|&t| Dual2::from_value(poly(t))).collect();
    let lag_poly = LagrangeInterpolator::try_new(x.clone(), yp).unwrap();

    // Test both interior non-node points and exact grid nodes (including Dual2 d1 and d2!).
    for &t in &[0.0, 0.35, 0.7, 1.5, 1.5 + 1e-9, 2.3, 2.9, 3.5] {
        let z = Dual2::<1>::variable(t, 0);
        let v = lag_poly.eval(z);
        let dv = lag_poly.derivative(z);
        assert_close(v.val, poly(t), 1e-13, "poly val");
        assert_close(v.d1[0], dpoly(t), 1e-12, "poly Dual2 d1 at t");
        assert_close(v.d2[0][0], d2poly(t), 1e-11, "poly Dual2 d2 at t");
        assert_close(dv.val, dpoly(t), 1e-12, "poly deriv val");
        assert_close(dv.d1[0], d2poly(t), 1e-11, "poly deriv d1");
    }
}

#[test]
fn chebyshev_first_and_second_kind_match_quantlib_and_converge_spectrally() {
    let f = |t: f64| (0.5 * t).exp() * t.cos();
    let df = |t: f64| (0.5 * t).exp() * (0.5 * t.cos() - t.sin());

    let c1 = ChebyshevInterpolator::from_function(8, f, ChebyshevPointsKind::FirstKind).unwrap();
    let c2 = ChebyshevInterpolator::from_function(8, f, ChebyshevPointsKind::SecondKind).unwrap();

    // QuantLib 2bcbddf C++ oracle values at t = 0.37.
    assert_close(c1.eval(0.37), 1.121_793_041_120_499_5, 1e-14, "cheb1(0.37)");
    assert_close(
        c1.derivative(0.37),
        0.125_793_931_672_590_3,
        1e-13,
        "cheb1'(0.37)",
    );
    assert_close(c2.eval(0.37), 1.121_792_772_546_770_7, 1e-14, "cheb2(0.37)");
    assert_close(
        c2.derivative(0.37),
        0.125_791_853_405_002_93,
        1e-13,
        "cheb2'(0.37)",
    );

    // Order-18 Chebyshev on [0.5, 3.5] achieves machine accuracy + exact Dual2 jets.
    let c_ab = ChebyshevInterpolator::from_function_on_interval(
        0.5,
        3.5,
        18,
        |t| Dual2::<1>::from_value(f(t)),
        ChebyshevPointsKind::SecondKind,
    )
    .unwrap();
    for &t in &[0.5, 1.1, 1.95, 2.8, 3.5] {
        let z = Dual2::<1>::variable(t, 0);
        let out = c_ab.eval(z);
        let d2_exact = (0.5 * t).exp() * (-0.75 * t.cos() - t.sin());
        assert_close(out.val, f(t), 1e-13, "cheb [a,b] val");
        assert_close(out.d1[0], df(t), 1e-11, "cheb [a,b] d1");
        assert_close(out.d2[0][0], d2_exact, 1e-9, "cheb [a,b] d2");
    }
}

#[test]
fn kernel_interpolator_1d_gaussian_and_quartic_match_quantlib_and_dual2() {
    let x = vec![0.0, 0.7, 1.5, 2.3, 3.5];
    let y = vec![1.2, 0.8, 1.9, 1.4, 2.5];

    let kg = KernelInterpolator1D::try_new(
        x.clone(),
        y.clone(),
        Kernel1DKind::Gaussian { bandwidth: 0.8 },
    )
    .unwrap();
    let kq = KernelInterpolator1D::try_new(
        x.clone(),
        y.clone(),
        Kernel1DKind::Quartic { bandwidth: 2.0 },
    )
    .unwrap();

    // QuantLib 2bcbddf C++ oracle match for GaussianKernel(0.0, 0.8).
    assert_close(
        kg.eval(1.1),
        1.360_040_688_559_491_6,
        1e-12,
        "kern_gauss(1.1)",
    );

    // Exact node reproduction for both Gaussian and Quartic Hakala-Wystup kernel interpolators.
    for (&xi, &yi) in x.iter().zip(&y) {
        assert_close(kg.eval(xi), yi, 1e-12, "kg node");
        assert_close(kq.eval(xi), yi, 1e-12, "kq node");
    }

    // Pure Nadaraya-Watson regression reproduces constants exactly.
    let nw_const = KernelInterpolator1D::try_new_regression(
        x.clone(),
        vec![3.25; x.len()],
        Kernel1DKind::Quartic { bandwidth: 1.5 },
    )
    .unwrap();
    assert_close(nw_const.eval(1.8), 3.25, 1e-15, "nw constant reproduction");

    // Dual2 jets wrt query z and node y[2] match central finite differences.
    let mut y_dual2: Vec<Dual2<2>> = y.iter().map(|&v| Dual2::from_value(v)).collect();
    y_dual2[2] = Dual2::variable(y[2], 1);
    let kg_ad = KernelInterpolator1D::try_new(
        x.clone(),
        y_dual2,
        Kernel1DKind::Gaussian { bandwidth: 0.8 },
    )
    .unwrap();
    let z0 = 1.5; // test right on a grid node!
    let v = kg_ad.eval(Dual2::variable(z0, 0));
    let dv = kg_ad.derivative(Dual2::from_value(z0));
    assert_close(v.d1[0], dv.val, 1e-12, "kernel deriv == Dual2 d1");

    let h = 1e-6;
    let fd_z2_from_deriv = (kg.derivative(z0 + h) - kg.derivative(z0 - h)) / (2.0 * h);
    assert_close(
        v.d2[0][0],
        fd_z2_from_deriv,
        1e-9,
        "kernel Dual2 d2z2 at node",
    );
    let h2 = 1e-4;
    let fd_z2_direct = (kg.eval(z0 + h2) - 2.0 * kg.eval(z0) + kg.eval(z0 - h2)) / (h2 * h2);
    assert_close(v.d2[0][0], fd_z2_direct, 1e-7, "kernel Dual2 d2z2 2nd diff");

    let mut y_up = y.clone();
    y_up[2] += h;
    let mut y_dn = y;
    y_dn[2] -= h;
    let kg_up =
        KernelInterpolator1D::try_new(x.clone(), y_up, Kernel1DKind::Gaussian { bandwidth: 0.8 })
            .unwrap();
    let kg_dn =
        KernelInterpolator1D::try_new(x, y_dn, Kernel1DKind::Gaussian { bandwidth: 0.8 }).unwrap();
    let fd_zy = (kg_up.derivative(z0) - kg_dn.derivative(z0)) / (2.0 * h);
    assert_close(v.d2[0][1], fd_zy, 1e-7, "kernel mixed d2 / dz dy2");
}

#[test]
fn narrow_kernels_preserve_midpoint_weights_and_empty_support_rules() {
    let mid = Dual2::<2>::variable(0.5, 0);
    for bandwidth in [0.015, 0.01, 1e-5, 1e-154] {
        let kernel = Kernel1DKind::Gaussian { bandwidth };
        for exact in [false, true] {
            let fit = KernelInterpolator1D::try_new_with_mode(
                vec![0., 1.],
                vec![Dual2::from_value(1.), Dual2::variable(3., 1)],
                kernel,
                exact,
                1e-7,
            )
            .unwrap();
            // The right weight is logistic((z - 1/2) / h²).
            let value = fit.eval(mid);
            let slope = fit.derivative(mid);
            assert_eq!(value.val, 2.);
            assert_eq!(value.d1[1], 0.5);
            assert_eq!(value.d2[0][0], 0.);
            assert_eq!(slope.d1[0], 0.);
            let h2 = bandwidth * bandwidth;
            assert_close(value.d1[0] * h2, 0.5, 1e-15, "Gaussian slope");
            assert_close(value.d2[0][1] * h2, 0.25, 1e-15, "mixed slope");
            assert_close(slope.val * h2, 0.5, 1e-15, "explicit slope");
            assert_close(slope.d1[1] * h2, 0.25, 1e-15, "explicit mixed slope");
        }
    }
    let grid = KernelInterpolator1D::try_new_regression(
        vec![-1., 0., 1., 2.],
        [5., 1., 3., 4.].map(Dual2::from_value).to_vec(),
        Kernel1DKind::Gaussian { bandwidth: 1e-5 },
    )
    .unwrap();
    assert_eq!(grid.eval(mid).d2[0][0], 0.);
    let wide = KernelInterpolator1D::try_new_regression(
        vec![-1e308, 1e308],
        vec![1., 3.],
        Kernel1DKind::Gaussian { bandwidth: 1e308 },
    )
    .unwrap();
    assert_eq!(wide.eval(0.), 2.);
    assert_close(wide.derivative(0.) * 1e308, 1., 1e-15, "wide Gaussian");
    let narrow = KernelInterpolator1D::try_new_regression(
        vec![0., 1.],
        vec![1., 3.],
        Kernel1DKind::Gaussian { bandwidth: 1e-154 },
    )
    .unwrap();
    assert_close(
        narrow.derivative(0.5) * 1e-308,
        0.5,
        1e-15,
        "narrow Gaussian",
    );
    let sharp = KernelInterpolator1D::try_new_regression(
        vec![-1., 1.],
        vec![Dual2::<1>::from_value(1.), Dual2::from_value(3.)],
        Kernel1DKind::Gaussian { bandwidth: 1e-10 },
    )
    .unwrap();
    for (z, expected) in [(-1e-17, 1.), (1e-17, 3.)] {
        let query = Dual2::variable(z, 0);
        assert_eq!(sharp.eval(query).val, expected);
        assert_eq!(sharp.derivative(query).val, 0.);
    }
    let constant = KernelInterpolator1D::try_new_regression(
        vec![0., 1.],
        vec![1e308; 2],
        Kernel1DKind::Gaussian { bandwidth: 0.5 },
    )
    .unwrap();
    assert_eq!((constant.eval(0.5), constant.derivative(0.5)), (1e308, 0.));
    let compact = Kernel1DKind::Quartic { bandwidth: 0.1 };
    for kernel in [compact, Kernel1DKind::Gaussian { bandwidth: 0.01 }] {
        for exact in [false, true] {
            let mixed = KernelInterpolator1D::try_new_with_mode(
                vec![0., 1.],
                vec![1e-20, 1e308],
                kernel,
                exact,
                1e-7,
            )
            .unwrap();
            assert_eq!(mixed.eval(0.), 1e-20);
        }
    }
    let fit =
        KernelInterpolator1D::try_new_regression(vec![0., 1.], vec![1., 3.], compact).unwrap();
    assert_eq!(
        (fit.eval(0.5), fit.derivative(0.5), fit.eval(0.6)),
        (1., 0., 3.)
    );
    assert!(matches!(
        KernelInterpolator1D::try_new_with_mode(
            vec![0., 1.],
            vec![1., 3.],
            compact,
            true,
            f64::NAN
        ),
        Err(InterpolationError::InvalidParameter)
    ));
}

#[test]
fn bilinear_and_bicubic_spline_2d_match_quantlib_oracle_and_dual2_hessians() {
    let gx: Vec<f64> = vec![0.0, 1.0, 2.5, 4.0];
    let gy: Vec<f64> = vec![0.5, 1.5, 3.0, 5.0];
    let mut z = vec![vec![0.0_f64; gy.len()]; gx.len()];
    for (i, &xi) in gx.iter().enumerate() {
        for (j, &yj) in gy.iter().enumerate() {
            z[i][j] = (0.5 * xi).sin() + 0.3 * xi * yj + (0.4 * yj).cos();
        }
    }

    let bilin = BilinearInterpolator::try_new(gx.clone(), gy.clone(), z.clone()).unwrap();
    let bicub = BicubicSplineInterpolator::try_new(gx.clone(), gy.clone(), z.clone()).unwrap();

    // Exact QuantLib 2bcbddf C++ oracle values at (1.7, 2.2).
    assert_close(
        bilin.eval(1.7, 2.2),
        2.429_832_389_662_458,
        1e-14,
        "bilin(1.7, 2.2)",
    );
    assert_close(
        bicub.eval(1.7, 2.2),
        2.517_216_390_410_4,
        1e-14,
        "bicub(1.7, 2.2)",
    );
    assert_close(
        bicub.derivative_x(1.7, 2.2),
        0.996_294_046_715_669_1,
        1e-13,
        "bicub dx",
    );
    assert_close(
        bicub.derivative_y(1.7, 2.2),
        0.197_655_346_428_956_7,
        1e-13,
        "bicub dy",
    );
    assert_close(bicub.derivative_xy(1.7, 2.2), 0.3, 1e-13, "bicub dxy");
    assert_close(
        bicub.second_derivative_x(1.7, 2.2),
        -0.202_492_591_507_788_14,
        1e-13,
        "bicub d2x",
    );
    assert_close(
        bicub.second_derivative_y(1.7, 2.2),
        -0.108_179_687_204_675_3,
        1e-13,
        "bicub d2y",
    );

    // Exact grid-node reproduction.
    for (i, &xi) in gx.iter().enumerate() {
        for (j, &yj) in gy.iter().enumerate() {
            assert_close(bilin.eval(xi, yj), z[i][j], 1e-14, "bilin grid node");
            assert_close(bicub.eval(xi, yj), z[i][j], 1e-14, "bicub grid node");
        }
    }

    // Exact Dual2<3> 2nd-order jet wrt (x, y, z_scale) on BicubicSplineInterpolator.
    let scale = Dual2::<3>::variable(1.0, 2);
    let z_ad: Vec<Vec<Dual2<3>>> = z
        .iter()
        .map(|row| row.iter().map(|&v| scale * v).collect())
        .collect();
    let bicub_ad = BicubicSplineInterpolator::try_new(gx, gy, z_ad).unwrap();
    let xq = Dual2::<3>::variable(1.7, 0);
    let yq = Dual2::<3>::variable(2.2, 1);
    let out = bicub_ad.eval(xq, yq);

    assert_close(out.d1[0], bicub.derivative_x(1.7, 2.2), 1e-13, "Dual2 dx");
    assert_close(out.d1[1], bicub.derivative_y(1.7, 2.2), 1e-13, "Dual2 dy");
    assert_close(out.d1[2], bicub.eval(1.7, 2.2), 1e-13, "Dual2 dscale");
    assert_close(
        out.d2[0][0],
        bicub.second_derivative_x(1.7, 2.2),
        1e-13,
        "Dual2 d2x",
    );
    assert_close(
        out.d2[1][1],
        bicub.second_derivative_y(1.7, 2.2),
        1e-13,
        "Dual2 d2y",
    );
    assert_close(
        out.d2[0][1],
        bicub.derivative_xy(1.7, 2.2),
        1e-13,
        "Dual2 dxy",
    );
    assert_close(
        out.d2[0][2],
        bicub.derivative_x(1.7, 2.2),
        1e-13,
        "Dual2 dx dscale",
    );

    // Input validation guards.
    assert_eq!(
        BilinearInterpolator::<f64>::try_new(vec![0.0], vec![0.0, 1.0], vec![vec![1.0, 2.0]]),
        Err(InterpolationError::TooFewNodes)
    );
}

#[test]
fn interpolator_1d_nan_queries_return_nan_for_eval_and_derivative() {
    use ql_ad::Dual;
    use ql_math::{
        FlatForwardInterpolator, Interpolator1D, LinearInterpolator, LogLinearInterpolator,
        MonotoneCubicInterpolator, NaturalCubicSpline,
    };

    let xs = vec![0.0, 1.0, 2.0, 3.0];
    let ys_const = vec![1.5, 1.5, 1.5, 1.5];
    let ys_var = vec![1.0, 2.0, 2.5, 4.0];

    for ys in [&ys_const, &ys_var] {
        let lin = LinearInterpolator::try_new(xs.clone(), ys.clone()).unwrap();
        let loglin = LogLinearInterpolator::try_new(xs.clone(), ys.clone()).unwrap();
        let ff = FlatForwardInterpolator::try_new(xs.clone(), ys.clone()).unwrap();
        let mono = MonotoneCubicInterpolator::try_new(xs.clone(), ys.clone()).unwrap();
        let nat = NaturalCubicSpline::try_new(xs.clone(), ys.clone()).unwrap();

        assert!(lin.eval(f64::NAN).is_nan());
        assert!(lin.derivative(f64::NAN).is_nan());
        assert!(loglin.eval(f64::NAN).is_nan());
        assert!(loglin.derivative(f64::NAN).is_nan());
        assert!(ff.eval(f64::NAN).is_nan());
        assert!(ff.derivative(f64::NAN).is_nan());
        assert!(mono.eval(f64::NAN).is_nan());
        assert!(mono.derivative(f64::NAN).is_nan());
        assert!(nat.eval(f64::NAN).is_nan());
        assert!(nat.derivative(f64::NAN).is_nan());
    }

    // Degenerate single-node struct literals must also return NaN on NaN query.
    let ff_short = FlatForwardInterpolator {
        x: vec![0.0],
        log_y: vec![0.0],
    };
    let mono_short = MonotoneCubicInterpolator {
        x: vec![0.0],
        y: vec![1.0],
        slopes: vec![0.0],
    };
    let nat_short = NaturalCubicSpline {
        x: vec![0.0],
        y: vec![1.0],
        second: vec![0.0],
    };
    assert!(ff_short.eval(f64::NAN).is_nan());
    assert!(ff_short.derivative(f64::NAN).is_nan());
    assert!(mono_short.eval(f64::NAN).is_nan());
    assert!(mono_short.derivative(f64::NAN).is_nan());
    assert!(nat_short.eval(f64::NAN).is_nan());
    assert!(nat_short.derivative(f64::NAN).is_nan());

    // Generic Dual<1> NaN query guard parity.
    let ys_d: Vec<Dual<1>> = ys_var.iter().map(|&v| Dual::from_value(v)).collect();
    let q_nan = Dual::<1>::variable(f64::NAN, 0);
    let ff_d = FlatForwardInterpolator::try_new(xs.clone(), ys_d.clone()).unwrap();
    let mono_d = MonotoneCubicInterpolator::try_new(xs.clone(), ys_d.clone()).unwrap();
    let nat_d = NaturalCubicSpline::try_new(xs, ys_d).unwrap();
    assert!(ff_d.eval(q_nan).val.is_nan());
    assert!(ff_d.derivative(q_nan).val.is_nan());
    assert!(mono_d.eval(q_nan).val.is_nan());
    assert!(mono_d.derivative(q_nan).val.is_nan());
    assert!(nat_d.eval(q_nan).val.is_nan());
    assert!(nat_d.derivative(q_nan).val.is_nan());
}

#[test]
fn extreme_lagrange_levels_keep_query_and_ordinate_derivatives() {
    let x = vec![-1., 0., 1.];
    let level = LagrangeInterpolator::new(x.clone(), vec![1e308; 3]);
    let variable = LagrangeInterpolator::new(
        x,
        vec![
            Dual2::<2>::from_value(1e308),
            Dual2::variable(1e308, 0),
            Dual2::from_value(1e308),
        ],
    );
    for z in [0., 0.1, 0.5, 1.] {
        assert_eq!((level.eval(z), level.derivative(z)), (1e308, 0.));
        let z_ad = Dual2::variable(z, 1);
        let y = variable.eval(z_ad);
        assert_eq!((y.val, y.d1[1]), (1e308, 0.));
        // Perturbing only the central ordinate adds the basis 1-z².
        assert_close(y.d1[0], 1. - z * z, 1e-14, "central Lagrange weight");
        assert_close(y.d2[0][1], -2. * z, 1e-14, "central Lagrange derivative");
        assert_close(
            variable.derivative(z_ad).d1[0],
            -2. * z,
            1e-14,
            "active slope",
        );
    }
}

#[test]
fn lagrange_slopes_and_query_jets_are_invariant_to_abscissa_units() {
    // At knots and between them, the exact interpolant is (x / h)^2.
    for h in [1e-200, 1e-110, 1., 1e110, 1e200, 1e308] {
        let grid = vec![-h, 0., h];
        let fit = LagrangeInterpolator::new(grid.clone(), vec![1., 0., 1.]);
        let ad = LagrangeInterpolator::new(
            grid,
            fit.y.iter().copied().map(Dual2::<1>::from_value).collect(),
        );
        for u in [-1., -0.75, 0., 0.25, 1.] {
            let z = Dual2::variable(u, 0) * h;
            let y = fit.eval_ad(z);
            assert_close(y.val, u * u, 1e-14, "quadratic");
            assert_close(y.d1[0], 2. * u, 1e-14, "gradient");
            assert_close(y.d2[0][0], 2., 5e-14, "curvature");
            assert_close(fit.derivative(z.val) * h, 2. * u, 1e-14, "slope");
            let slope = ad.derivative(z);
            assert_close(slope.val * h, 2. * u, 1e-14, "active slope");
            assert_close(slope.d1[0] * h, 2., 5e-14, "active curvature");
        }
    }
}

#[test]
fn lagrange_line_and_constant_survive_coincident_rounded_query_distances() {
    let line = LagrangeInterpolator::new(vec![0., 1.], vec![0., 1.]);
    let flat = LagrangeInterpolator::new(vec![0., 1., 2.], vec![1e300; 3]);
    for z in [1e16, -1e16, 1e308, -1e308] {
        assert_eq!((line.eval(z), line.derivative(z)), (z, 1.));
        assert_eq!((flat.eval(z), flat.derivative(z)), (1e300, 0.));
    }
}

#[test]
fn signed_flat_primitives_preserve_an_intervening_cash_amount_or_risk() {
    type D = Dual2<1>;
    let grid = vec![0., 1., 2., 4.];
    for scale in [0., 1.] {
        let cash = |amount: f64| D {
            val: amount * scale,
            d1: [amount],
            d2: [[amount]],
        };
        let [a, b, c, d] = [1e18, 1., -1e18, 0.].map(cash);
        let back = BackwardFlatInterpolator::new(grid.clone(), vec![d, a, b, c]);
        let forward = ForwardFlatInterpolator::new(grid.clone(), vec![a, b, c, d]);
        let cm = ql_math::ConvexMonotoneInterpolator::try_with_options(
            grid.clone(),
            vec![d, a, b, c],
            0.3,
            0.7,
            false,
            true,
        )
        .unwrap();
        let q = D::from_value(3.);
        for v in [back.primitive(q), forward.primitive(q), cm.primitive(q)] {
            assert_eq!((v.val, v.d1, v.d2), (scale, [1.], [[1.]]));
        }
    }
}

#[test]
fn finite_flat_areas_survive_full_range_abscissas() {
    let x = vec![-1e308, 1e308];
    let y = vec![0.125, 0.125];
    let a = BackwardFlatInterpolator::try_new(x.clone(), y.clone()).unwrap();
    let b = ForwardFlatInterpolator::try_new(x.clone(), y.clone()).unwrap();
    let c = ql_math::ConvexMonotoneInterpolator::try_default(x, y).unwrap();
    for t in [-1e308, 0., 0.9e308, 1e308] {
        let expected = 0.125e308 + 0.125 * t;
        for value in [a.primitive(t), b.primitive(t), c.primitive(t)] {
            assert_close(value / 1e308, expected / 1e308, 2e-16, "full width");
        }
    }
}

#[test]
fn lagrange_extrapolation_retains_polynomials_and_their_ordinate_risk() {
    type D = Dual2<2>;
    let nodes = vec![-1., 0., 1.];
    let line = LagrangeInterpolator::new(nodes.clone(), nodes.clone());
    let quad = LagrangeInterpolator::new(
        nodes,
        vec![D::from_value(1.), D::variable(0., 0), D::from_value(1.)],
    );
    for t in [-1e16, -1e5, 1e5, 1e16] {
        let z = D::variable(t, 1);
        let p = quad.eval(z);
        let dp = quad.derivative(z);
        assert_eq!((p.val, p.d1[1], p.d2[1][1]), (t * t, 2. * t, 2.));
        assert_eq!((p.d1[0], p.d2[0][1]), (1. - t * t, -2. * t));
        assert_eq!((dp.val, dp.d1[0], dp.d1[1]), (2. * t, -2. * t, 2.));
        assert_eq!((line.eval(t), line.derivative(t)), (t, 1.));
    }
}

#[test]
fn chebyshev_quotes_are_exact_at_the_rounded_physical_marks() {
    type D = Dual2<2>;
    for kind in [
        ChebyshevPointsKind::FirstKind,
        ChebyshevPointsKind::SecondKind,
    ] {
        let marks = (0..9)
            .map(|i| D::variable(f64::from(i % 2), 0))
            .collect::<Vec<_>>();
        let mut c =
            ChebyshevInterpolator::try_new_on_interval(1., 7., marks.clone(), kind).unwrap();
        for (x, y) in c.grid_nodes().into_iter().zip(&marks) {
            let z = D::variable(x, 1);
            let f = c.eval(z);
            assert_eq!(f.val, y.val);
            assert_eq!(f.d1[0], 1.);
            assert_close(f.d1[1], c.derivative(z).val, 1e-12, "live node slope");
        }
        let mut other = marks;
        other.reverse();
        other[5] = D::from_value(-9.);
        c.update_y(other.clone()).unwrap();
        for (x, y) in c.grid_nodes().into_iter().zip(other) {
            assert_eq!(c.eval(D::from_value(x)).val, y.val);
        }
    }
}

#[test]
fn a_subnormal_gaussian_bandwidth_preserves_the_normalized_distance() {
    let h = f64::from_bits(1);
    let kind = Kernel1DKind::Gaussian { bandwidth: h };
    let c = KernelInterpolator1D::try_new_regression(vec![0., h], vec![1., 3.], kind).unwrap();
    let w = (-0.5_f64).exp();
    assert_close(c.eval(0.), (1. + 3. * w) / (1. + w), 1e-15, "first node");
    assert_close(c.eval(h), (w + 3.) / (1. + w), 1e-15, "second node");
    let exact = KernelInterpolator1D::try_new(vec![0., h], vec![1., 3.], kind).unwrap();
    assert_close(exact.eval(0.), 1., 1e-14, "fitted first node");
    assert_close(exact.eval(h), 3., 1e-14, "fitted second node");
}

#[test]
fn a_single_quartic_weight_is_locally_constant_at_every_scale() {
    for h in [1., 1e-150, 1e-280] {
        let live = Dual2::<2>::variable(1.1, 0);
        let c = KernelInterpolator1D::try_new_regression(
            vec![0., 3. * h],
            vec![live, Dual2::from_value(10.)],
            Kernel1DKind::Quartic { bandwidth: h },
        )
        .unwrap();
        let t = Dual2::variable(0.9, 1) * h;
        let f = c.eval(t);
        assert_eq!((f.val, f.d1, f.d2), (live.val, live.d1, live.d2));
        let d = c.derivative(t);
        assert_eq!((d.val, d.d1, d.d2), (0., [0.; 2], [[0.; 2]; 2]));
    }
}

#[test]
fn mixed_partials_can_be_finite_when_the_first_secants_overflow() {
    let x = vec![0., 1e-310];
    let y = vec![0., 1e308];
    let z = vec![vec![0., 0.], vec![-1., 1.]];
    let a = BilinearInterpolator::try_new(x.clone(), y.clone(), z.clone()).unwrap();
    let b = BicubicSplineInterpolator::try_new(x, y, z).unwrap();
    // f(x,y) = x/X (2y/Y−1), so f_xy = 2/(X Y).
    let expected = 2. / (1e-310 * 1e308);
    assert_eq!(a.derivative_x(0., 5e307), 0.);
    assert_eq!(b.derivative_x(0., 5e307), 0.);
    for value in [a.derivative_xy(0., 5e307), b.derivative_xy(0., 5e307)] {
        assert_close(value, expected, 1e-12, "cross derivative");
    }
}

#[test]
fn clustered_lagrange_nodes_preserve_a_straight_line() {
    for h in [1e-8, 1e-15, 1e-80, 1e-305] {
        let x = vec![0., h, 1.];
        let f = LagrangeInterpolator::new(x.clone(), x);
        for t in [0., h, 0.125, 0.5, 1.] {
            let v = f.eval_ad(Dual2::<1>::variable(t, 0));
            assert_close(v.val, t, 1e-15, "clustered line");
            assert_close(v.d1[0], 1., 1e-15, "clustered slope");
            assert_close(v.d2[0][0], 0., 1e-15, "clustered curvature");
            assert_close(f.derivative(t), 1., 1e-15, "explicit slope");
        }
    }
}

#[test]
fn passive_constant_gaussian_marks_have_no_query_risk() {
    for bandwidth in [1., 1e-100, 1e-200] {
        let f = KernelInterpolator1D::try_new_regression(
            vec![-1., 0., 1.],
            vec![Dual2::<1>::from_value(1.1); 3],
            Kernel1DKind::Gaussian { bandwidth },
        )
        .unwrap();
        for t in [-0.5, 0.3] {
            let z = Dual2::variable(t, 0);
            let fz = f.eval(z);
            let dz = f.derivative(z);
            assert_eq!((fz.val, fz.d1, fz.d2), (1.1, [0.], [[0.]]));
            assert_eq!((dz.val, dz.d1, dz.d2), (0., [0.], [[0.]]));
        }
    }
}

#[test]
fn clustered_cardinal_polynomials_retain_the_slope_hessian_and_reverse_risk() {
    type D = Dual2<1>;
    let e = 2f64.powi(-47);
    let x = vec![-1., 0., e, 1.];
    // The left cardinal polynomial is −t(t−e)(t−1) / (2(1+e)).
    let curve = LagrangeInterpolator::new(x.clone(), [1., 0., 0., 0.].map(D::from_value).to_vec());
    for t in [4., 0.5, 0., e, 1.] {
        let q = D::variable(t, 0);
        let y = curve.eval(q);
        let slope = curve.derivative(q);
        let c = -0.5 / (1. + e);
        let v = c * t * (t - e) * (t - 1.);
        let d = c * (3. * t * t - 2. * (1. + e) * t + e);
        let d2 = c * (6. * t - 2. * (1. + e));
        for (u, r) in [
            (y.val, v),
            (y.d1[0], d),
            (y.d2[0][0], d2),
            (slope.val, d),
            (slope.d1[0], d2),
            (slope.d2[0][0], 6. * c),
        ] {
            assert_close(u, r, 2e-14, "cardinal jet");
        }
    }

    let guard = TapeScope::guard_with_hessian();
    let x0 = TapeScope::with_active(|t| t.input(1.));
    let z = TapeScope::with_active(|t| t.input(4.));
    let mut y = vec![ql_ad::TapeVar::default(); 4];
    y[0] = x0;
    let v = LagrangeInterpolator::new(x, y).eval(z);
    let tape = guard.stop().unwrap();
    let (price, grad, hess) = tape.value_grad_and_hessian(&v, &[x0, z]);
    assert_close(grad[0], price, 1e-14, "quote");
    assert_close(hess[0][1], grad[1], 1e-14, "mixed risk");
    assert_close(
        hess[1][1],
        curve.derivative(D::variable(4., 0)).d1[0],
        1e-14,
        "query risk",
    );
}

#[test]
fn symmetric_flat_intervals_cancel_the_partial_product_as_well_as_its_tail() {
    let x = vec![0., 3., 7.];
    for v in [0.1, 1.234567890123e17] {
        let back = BackwardFlatInterpolator::new(x.clone(), vec![0., v, -v]);
        let forward = ForwardFlatInterpolator::new(x.clone(), vec![v, -v, 0.]);
        let cm = ql_math::ConvexMonotoneInterpolator::try_with_options(
            x.clone(),
            vec![0., v, -v],
            0.3,
            0.7,
            false,
            true,
        )
        .unwrap();
        for p in [back.primitive(6.), forward.primitive(6.), cm.primitive(6.)] {
            assert_eq!(p, 0.);
        }
    }
}

#[test]
fn live_tensor_midpoint_uses_the_mixed_partial_even_if_both_secants_overflow() {
    type D = Dual2<2>;
    let x = vec![0., 1e-310];
    let y = vec![0., 1e308];
    let z = vec![
        vec![D::from_value(0.); 2],
        vec![D::from_value(-1.), D::from_value(1.)],
    ];
    let a = BilinearInterpolator::try_new(x.clone(), y.clone(), z.clone()).unwrap();
    let b = BicubicSplineInterpolator::try_new(x, y, z).unwrap();
    let s = D::variable(0., 0);
    let t = D::variable(5e307, 1);
    let expected = 2. / (1e-310 * 1e308);
    for f in [&a as &dyn Interpolator2D<D>, &b] {
        let h = f.eval(s, t);
        assert_eq!((h.val, h.d1), (0., [0., 0.]));
        assert_eq!(h.d2[0][1], h.d2[1][0]);
        assert_close(h.d2[0][1], expected, 1e-12, "live cross term");
        assert_close(
            f.derivative_x(s, t).d1[1],
            expected,
            1e-12,
            "live x partial",
        );
        assert_close(
            f.derivative_y(s, t).d1[0],
            expected,
            1e-12,
            "live y partial",
        );
    }
}

#[test]
fn a_large_opposing_flat_delta_can_leave_a_finite_balance() {
    type D = Dual2<1>;
    let x = vec![0., 1., 3.];
    let active = |d| D {
        val: 0.,
        d1: [d],
        d2: [[d]],
    };
    let [a, b, z] = [1.5e308, -1e308, 0.].map(active);
    let forward = ForwardFlatInterpolator::try_new(x.clone(), vec![a, b, z]).unwrap();
    let back = BackwardFlatInterpolator::try_new(x, vec![z, a, b]).unwrap();
    for t in [2.9, 3.] {
        let q = D::from_value(t);
        let expected = 1.5 - (t - 1.);
        for p in [forward.primitive(q), back.primitive(q)] {
            assert_close(p.d1[0] / 1e308, expected, 1e-15, "signed delta");
            assert_close(p.d2[0][0] / 1e308, expected, 1e-15, "signed gamma");
        }
    }
}

#[test]
fn signed_areas_retain_the_unrounded_difference_between_unequal_widths() {
    type D = Dual2<1>;
    for (d, h) in [(1e-20, 1.), (1e-190, 1e190)] {
        let q = D::from_value;
        let y = D::variable(1., 0);
        // d*0 + (h−d)*r − h*r = −d*r.
        let x = vec![0., d, h, 2. * h];
        let f = ForwardFlatInterpolator::new(x.clone(), vec![q(0.), y, -y, q(0.)]);
        let b = BackwardFlatInterpolator::new(x.clone(), vec![q(0.), q(0.), y, -y]);
        let c = ql_math::ConvexMonotoneInterpolator::new_default(x, vec![q(0.), q(0.), y, -y]);
        for v in [
            f.primitive(q(2. * h)),
            b.primitive(q(2. * h)),
            c.primitive(q(2. * h)),
        ] {
            assert_eq!((v.val, v.d1), (-d, [-d]));
        }
        // The same cancellation can occur in a partial interval.
        let a = ForwardFlatInterpolator::new(vec![-h, 0., d, 2. * h], vec![-y, q(0.), y, q(0.)]);
        let v = a.primitive(q(h));
        assert_eq!((v.val, v.d1), (-d, [-d]));
    }
}

#[test]
fn overdetermined_polynomial_extrapolation_preserves_the_full_quote_basis() {
    type D = Dual2<3>;
    let x = (0..10).map(f64::from).collect::<Vec<_>>();
    let marks = x
        .iter()
        .map(|&u| D::variable(1., 0) * u * u + D::variable(0., 1) * f64::from(u == 2.))
        .collect();
    let f = LagrangeInterpolator::new(x.clone(), marks);
    for t in [-100., 1000., 1e6] {
        let q = D::variable(t, 2);
        // Independent perturbations of the third quote still act via
        // the ninth-degree cardinal polynomial, even on quadratic data.
        let mut basis = 1.;
        let mut slope = 0.;
        for &u in &x {
            if u != 2. {
                slope = (slope * (t - u) + basis) / (2. - u);
                basis = basis * (t - u) / (2. - u);
            }
        }
        let v = f.eval(q);
        assert_eq!((v.val, v.d1[0], v.d1[2]), (t * t, t * t, 2. * t));
        assert_eq!((v.d2[0][2], v.d2[2][2]), (2. * t, 2.));
        assert_close(v.d1[1] / basis, 1., 2e-15, "quote");
        assert_close(v.d2[1][2] / slope, 1., 2e-15, "quote and query");
        assert_close(f.derivative(q).d1[1] / slope, 1., 2e-15, "slope and quote");
    }
}

#[test]
fn a_representable_remote_slope_does_not_require_a_finite_price() {
    let h = 2f64.powi(360);
    let a = 2f64.powi(1010);
    // p(z) = a*(z/h)^2 overflows at this query. The physical slope
    // 2*a*(z/h)/h remains representable.
    let f = LagrangeInterpolator::new(vec![-h, 0., h], vec![a, 0., a]);
    let z = 2f64.powi(560);
    assert_eq!(f.derivative(z), 2f64.powi(851));
    assert_eq!(
        f.eval_with_y(&f.y, z),
        Err(InterpolationError::NonFiniteNode)
    );
    let x = (0..30).map(|i| f64::from(i) * 1e-300).collect::<Vec<_>>();
    let line = LagrangeInterpolator::new(x.clone(), x);
    assert_eq!((line.eval(1e-294), line.derivative(1e-294)), (1e-294, 1.));
}

#[test]
fn a_long_low_degree_grid_retains_the_price_when_one_quote_becomes_active() {
    type D = Dual2<1>;
    let x = (0..64).map(f64::from).collect::<Vec<_>>();
    for target in [0., 2., 32., 63.] {
        let y = x
            .iter()
            .map(|&u| {
                if u == target {
                    D::variable(u * u, 0)
                } else {
                    D::from_value(u * u)
                }
            })
            .collect();
        let t = 100.;
        let expected = x
            .iter()
            .filter(|&&u| u != target)
            .fold(1., |v, &u| v * (t - u) / (target - u));
        let f = LagrangeInterpolator::new(x.clone(), y);
        let v = f.eval(D::from_value(t));
        assert_eq!(v.val, t * t);
        assert_close(v.d1[0] / expected, 1., 1e-12, "long cardinal risk");
    }
}

#[test]
fn a_common_clustered_mark_has_no_query_exposure_and_unit_quote_exposure() {
    type D = Dual2<3>;
    let h = 1e-210;
    let base = D::variable(1., 0);
    let bump = D::variable(0., 2);
    let c = LagrangeInterpolator::new(vec![0., h, 1.], vec![base, base, base + bump]);
    for t in [0., h, 0.125, 0.5, 1., 10.] {
        let q = D::variable(t, 1);
        let v = c.eval(q);
        assert_eq!((v.val, v.d1[0], v.d1[1], v.d2[1][1]), (1., 1., 0., 0.));
        assert_eq!(v.d1[2], t * (t - h) / (1. - h));
        assert_eq!(v.d2[1][2], (2. * t - h) / (1. - h));
        assert_eq!(c.derivative(q).val, 0.);
    }
}

#[test]
fn centering_clustered_marks_keeps_a_finite_net_when_their_difference_overflows() {
    type D = Dual2<1>;
    for scale in [0., 1.] {
        let v = |d| D {
            val: d * scale,
            d1: [d],
            d2: [[d]],
        };
        let f = LagrangeInterpolator::new(vec![0., 1e-80, 1.], vec![v(1e308), v(1e308), v(-1e308)]);
        let p = f.eval(D::from_value(0.5));
        assert_eq!((p.val, p.d1[0], p.d2[0][0]), (scale * 5e307, 5e307, 5e307));
    }
}

#[test]
fn failed_remote_interpolation_restores_the_prior_trend_and_mark() {
    use ql_ad::{Real, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let a = TapeScope::with_active(|g| g.input(0.));
    TapeScope::set_mark();
    let x = (0..64).map(f64::from).collect::<Vec<_>>();
    let mut y = x
        .iter()
        .map(|u| TapeVar::from_f64(u * u))
        .collect::<Vec<_>>();
    y[0] = a;
    let expected = x[1..].iter().fold(1., |v, u| v * (100. - u) / (-u));
    let f = LagrangeInterpolator::new(x, y);
    let price = f.eval_with_y(&f.y, TapeVar::from_f64(100.)).unwrap();
    let prefix = TapeScope::with_active(|g| (g.len(), g.mark()));
    assert_eq!(prefix.1, 1);
    assert_eq!(
        f.eval_with_y(&f.y, TapeVar::from_f64(1e308)).err(),
        Some(InterpolationError::NonFiniteNode)
    );
    assert_eq!(TapeScope::with_active(|g| (g.len(), g.mark())), prefix);
    let tape = guard.stop().unwrap();
    let (v, grad, _) = tape.value_grad_and_hessian(&price, &[a]);
    assert_eq!(v, 1e4);
    assert_close(grad[0] / expected, 1., 1e-12, "live endpoint coefficient");
}

#[test]
fn an_irregular_grid_keeps_the_first_quotes_risk_on_both_sides_of_the_last_node() {
    type D = Dual2<2>;
    let x = (0..40)
        .map(|i| f64::from(i) + f64::from(i % 2) * 0.125)
        .collect::<Vec<_>>();
    let mut y = vec![D::from_value(0.); x.len()];
    y[0] = D::variable(0., 0);
    let mut unit = vec![0.; x.len()];
    unit[0] = 1.;
    let cash = LagrangeInterpolator::new(x.clone(), unit);
    let f = LagrangeInterpolator::new(x.clone(), y);
    for t in [x[39] + 0.125, x[39] - 0.125] {
        let (mut value, mut slope) = (1., 0.);
        for &u in &x[1..] {
            slope = (slope * (t - u) + value) / (-u);
            value = value * (t - u) / (-u);
        }
        let q = D::variable(t, 1);
        let v = f.eval(q);
        assert_eq!(v.val, 0.);
        assert_close(cash.eval(t) / value, 1., 1e-13, "cardinal value");
        assert_close(v.d1[0] / value, 1., 1e-13, "first quote");
        assert_close(v.d2[0][1] / slope, 1., 1e-13, "mixed slope");
        assert_close(f.derivative(q).d1[0] / slope, 1., 1e-13, "explicit slope");
    }
}

#[test]
fn the_third_query_derivative_of_a_line_or_quadratic_is_zero() {
    type D = Dual2<1>;
    for h in [1., 1e-120] {
        for n in [2, 3] {
            let x = (0..n).map(|i| f64::from(i) * h).collect();
            let y = (0..n)
                .map(|i| D::from_value(f64::from(i == n - 1)))
                .collect();
            let f = LagrangeInterpolator::new(x, y);
            for t in [-0.0002, 0.0002, 0.9997, 1.0003, 1.9997, 2.0003] {
                let q = D::variable(t, 0) * h;
                assert_eq!(f.derivative(q).d2[0][0], 0.);
            }
        }
    }
}

#[test]
fn the_third_query_derivative_of_a_cubic_survives_near_endpoint_cancellation() {
    type D = Dual2<1>;
    for n in [5, 30] {
        let x = (0..n).map(f64::from).collect::<Vec<_>>();
        let y = x.iter().map(|t| D::from_value(t.powi(3))).collect();
        let c = LagrangeInterpolator::new(x, y);
        for t in [0.0002, f64::from(n) - 1.0002] {
            let slope = c.derivative(D::variable(t, 0));
            assert_close(slope.d2[0][0], 6., 1e-9, "third derivative");
        }
    }
}
