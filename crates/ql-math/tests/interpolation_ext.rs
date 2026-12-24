use ql_ad::Dual2;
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
