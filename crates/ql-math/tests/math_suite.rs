#![feature(portable_simd)]

mod copula_and_bvn_suite {
    use ql_ad::{Dual, Real};
    use ql_math::*;

    #[test]
    fn bvn_identities_and_bounds() {
        for &rho in &[-0.99, -0.5, 0.0, 0.5, 0.99] {
            let a = -0.4;
            let b = 0.7;
            let c = bivariate_normal_cdf(a, b, rho);
            let pa = a.norm_cdf();
            let pb = b.norm_cdf();
            assert!(c + 1e-12 >= (pa + pb - 1.0).max(0.0));
            assert!(c <= pa.min(pb) + 1e-12);
            assert!((c - bivariate_normal_cdf(b, a, rho)).abs() < 1e-12);
            let reflect = c + bivariate_normal_cdf(a, -b, -rho);
            assert!((reflect - pa).abs() < 1e-10, "{rho}: {reflect} {pa}");
            let origin = bivariate_normal_cdf(0.0, 0.0, rho);
            let expected = 0.25 + rho.asin() / (2.0 * std::f64::consts::PI);
            assert!(
                (origin - expected).abs() < 1e-10,
                "{rho}: {origin} {expected}"
            );
        }
    }

    #[test]
    fn bvn_dual_derivatives_match_identities() {
        let a = Dual::<3>::variable(-0.3, 0);
        let b = Dual::<3>::variable(0.6, 1);
        let rho = Dual::<3>::variable(0.4, 2);
        let x = bivariate_normal_cdf(a, b, rho);
        let h = 1e-5;
        let fa = (bivariate_normal_cdf(-0.3 + h, 0.6, 0.4)
            - bivariate_normal_cdf(-0.3 - h, 0.6, 0.4))
            / (2.0 * h);
        let fb = (bivariate_normal_cdf(-0.3, 0.6 + h, 0.4)
            - bivariate_normal_cdf(-0.3, 0.6 - h, 0.4))
            / (2.0 * h);
        let fr = (bivariate_normal_cdf(-0.3, 0.6, 0.4 + h)
            - bivariate_normal_cdf(-0.3, 0.6, 0.4 - h))
            / (2.0 * h);
        let analytic_a =
            (-0.3_f64).norm_pdf() * ((0.6 - 0.4 * -0.3) / (1.0 - 0.4 * 0.4).sqrt()).norm_cdf();
        let analytic_b =
            0.6_f64.norm_pdf() * ((-0.3 - 0.4 * 0.6) / (1.0 - 0.4 * 0.4).sqrt()).norm_cdf();
        assert!((x.d[0] - fa).abs() < 1e-8);
        assert!((x.d[1] - fb).abs() < 1e-8);
        assert!((x.d[2] - fr).abs() < 1e-8);
        assert!((x.d[0] - analytic_a).abs() < 1e-10);
        assert!((x.d[1] - analytic_b).abs() < 1e-10);
        assert!((x.d[2] - bivariate_normal_pdf(-0.3, 0.6, 0.4)).abs() < 1e-10);
    }

    #[test]
    fn copula_boundaries_rectangles_and_conditionals() {
        let copulas: Vec<Box<dyn Fn(f64, f64) -> f64>> = vec![
            Box::new(|u, v| GaussianCopula { rho: 0.4 }.cdf(u, v)),
            Box::new(|u, v| ClaytonCopula { theta: 1.5 }.cdf(u, v)),
            Box::new(|u, v| FrankCopula { theta: 2.0 }.cdf(u, v)),
            Box::new(|u, v| GumbelCopula { theta: 1.5 }.cdf(u, v)),
            Box::new(|u, v| FarlieGumbelMorgensternCopula { theta: 0.5 }.cdf(u, v)),
        ];
        for cdf in copulas {
            assert!(cdf(0.4, 0.0).abs() < 1e-12);
            assert!((cdf(0.4, 1.0) - 0.4).abs() < 1e-10);
            assert!((cdf(1.0, 0.4) - 0.4).abs() < 1e-10);
            let rect = cdf(0.7, 0.8) - cdf(0.3, 0.8) - cdf(0.7, 0.2) + cdf(0.3, 0.2);
            assert!(rect >= -1e-10);
        }
        let g = GaussianCopula {
            rho: Dual::<2>::variable(0.4, 0),
        };
        let u = Dual::<2>::variable(0.4, 1);
        let v = Dual::<2>::from_f64(0.6);
        let cond = g.conditional_cdf_v_given_u(u, v);
        assert!(cond.d[1].is_finite());
    }

    #[test]
    fn bvn_high_correlation_diagonal_dual_is_finite_and_exact() {
        for &(av, bv, rv) in &[(0.5, 0.5, 0.995), (-0.3, 0.6, -0.96)] {
            let a = Dual::<3>::variable(av, 0);
            let b = Dual::<3>::variable(bv, 1);
            let rho = Dual::<3>::variable(rv, 2);
            let value = bivariate_normal_cdf(a, b, rho);
            assert!(value.val.is_finite());
            assert!(value.d.iter().all(|x| x.is_finite()));
            let den = (1.0 - rv * rv).sqrt();
            let analytic_a = av.norm_pdf() * ((bv - rv * av) / den).norm_cdf();
            let analytic_b = bv.norm_pdf() * ((av - rv * bv) / den).norm_cdf();
            let analytic_rho = bivariate_normal_pdf(av, bv, rv);
            assert!(
                (value.d[0] - analytic_a).abs() < 1e-10,
                "a={av} b={bv} rho={rv}: {} {}",
                value.d[0],
                analytic_a
            );
            assert!(
                (value.d[1] - analytic_b).abs() < 1e-10,
                "a={av} b={bv} rho={rv}: {} {}",
                value.d[1],
                analytic_b
            );
            assert!(
                (value.d[2] - analytic_rho).abs() < 1e-10,
                "a={av} b={bv} rho={rv}: {} {}",
                value.d[2],
                analytic_rho
            );
        }
    }
}

mod math_suite {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_math::*;

    #[test]
    fn brent_multi_op_reverse_cubic_hessian_matches_dual2() {
        fn solve<T: Real>(t1: T, t2: T) -> T {
            brent_solve_ad(|z| z * z * z + t1 * z - t2, 0.0, 3.0, 1e-13, 200).unwrap()
        }
        let expected = solve(Dual2::<2>::variable(1.5, 0), Dual2::variable(2.5, 1));
        let guard = TapeScope::guard_with_hessian();
        let vars: [TapeVar; 2] = TapeScope::with_active(|t| [t.input(1.5), t.input(2.5)]);
        let root = solve(vars[0], vars[1]);
        let tape = guard.stop().unwrap();
        assert!((root.idx as usize) < tape.len());
        for (i, op) in tape.ops.iter().enumerate() {
            for parent in [op.lhs, op.rhs] {
                assert!(parent == ql_ad::CONST_IDX || (parent as usize) < i);
            }
        }
        let reverse = tape.gradient_from(root);
        let (value, gradient, hessian) = tape.value_grad_and_hessian(&root, &vars);
        assert!((value - expected.val).abs() < 1e-8);
        assert_eq!(gradient.len(), 2);
        assert_eq!(hessian.len(), 2);
        for (i, row) in hessian.iter().enumerate() {
            assert!((reverse.gradient(vars[i]) - expected.d1[i]).abs() < 1e-8);
            assert!((gradient[i] - expected.d1[i]).abs() < 1e-8);
            assert_eq!(row.len(), 2);
            for (j, &entry) in row.iter().enumerate() {
                assert!((entry - expected.d2[i][j]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn brent_solve_ad_second_order_cross_derivative() {
        let solve_for = |t1: Dual2<2>, t2: Dual2<2>| {
            brent_solve_ad::<Dual2<2>, _>(|z| z * z * z + t1 * z - t2, 0.0, 3.0, 1e-13, 200)
                .unwrap()
        };
        let x = solve_for(Dual2::variable(2.0, 0), Dual2::variable(5.0, 1));
        let x0 = x.val;
        assert!((x0 * x0 * x0 + 2.0 * x0 - 5.0).abs() < 1e-12);

        let h = 1e-5;
        let f_scalar =
            |a: f64, b: f64| brent_solve(|z| z * z * z + a * z - b, 0.0, 3.0, 1e-14, 200).unwrap();
        let d1_fd = (f_scalar(2.0 + h, 5.0) - f_scalar(2.0 - h, 5.0)) / (2.0 * h);
        let d2_fd = (f_scalar(2.0, 5.0 + h) - f_scalar(2.0, 5.0 - h)) / (2.0 * h);
        let cross_fd =
            (f_scalar(2.0 + h, 5.0 + h) - f_scalar(2.0 + h, 5.0 - h) - f_scalar(2.0 - h, 5.0 + h)
                + f_scalar(2.0 - h, 5.0 - h))
                / (4.0 * h * h);

        assert!((x.d1[0] - d1_fd).abs() < 1e-6);
        assert!((x.d1[1] - d2_fd).abs() < 1e-6);
        assert!((x.d2[0][1] - cross_fd).abs() < 1e-5);
    }

    #[test]
    fn interpolators_and_distributions() {
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 4.0, 9.0];
        let m = MonotoneCubicInterpolator::new(x.clone(), y.clone());
        let n = NaturalCubicSpline::new(x, y);
        assert!((m.eval(1.5) - 2.25).abs() < 0.2);
        assert!((n.eval(2.0) - 4.0).abs() < 1e-12);

        let sx = vec![0.0, 1.0, 2.0, 3.0];
        let sy = vec![0.0, 1.0, 1.0, 0.0];
        let symmetric = NaturalCubicSpline::new(sx.clone(), sy.clone());
        assert!((symmetric.eval(0.75) - symmetric.eval(2.25)).abs() < 1e-12);
        for &knot in &[1.0, 2.0] {
            let eps = 1e-8;
            assert!((symmetric.eval(knot - eps) - symmetric.eval(knot + eps)).abs() < 1e-7);
            assert!(
                (symmetric.derivative(knot - eps) - symmetric.derivative(knot + eps)).abs() < 1e-7
            );
        }
        let dual_spline =
            NaturalCubicSpline::new(sx, sy.into_iter().map(Dual2::<1>::from_f64).collect());
        for &knot in &[1.0, 2.0] {
            let eps = 1e-6;
            let left = dual_spline.derivative(Dual2::variable(knot - eps, 0));
            let right = dual_spline.derivative(Dual2::variable(knot + eps, 0));
            assert!((left.val - right.val).abs() < 1e-5);
            assert!((left.d1[0] - right.d1[0]).abs() < 1e-5);
        }
        assert!((inv_norm_cdf(0.975) - 1.959963984540054).abs() < 1e-12);
    }

    #[test]
    fn simd_thomas_matches_8_scalar_systems() {
        let n = 16;
        let mut lo_simd = vec![std::simd::Simd::<f64, 8>::splat(0.0); n - 1];
        let mut di_simd = vec![std::simd::Simd::<f64, 8>::splat(0.0); n];
        let mut up_simd = vec![std::simd::Simd::<f64, 8>::splat(0.0); n - 1];
        let mut rhs_simd = vec![std::simd::Simd::<f64, 8>::splat(0.0); n];

        for i in 0..n {
            let mut d_arr = [0.0; 8];
            let mut r_arr = [0.0; 8];
            for lane in 0..8 {
                d_arr[lane] = 2.5 + 0.1 * lane as f64 + 0.02 * i as f64;
                r_arr[lane] = (i as f64 + 1.0) * (lane as f64 + 0.5);
            }
            di_simd[i] = std::simd::Simd::from_array(d_arr);
            rhs_simd[i] = std::simd::Simd::from_array(r_arr);
            if i + 1 < n {
                let mut l_arr = [0.0; 8];
                let mut u_arr = [0.0; 8];
                for lane in 0..8 {
                    l_arr[lane] = -0.8 - 0.01 * lane as f64;
                    u_arr[lane] = -0.7 - 0.02 * lane as f64;
                }
                lo_simd[i] = std::simd::Simd::from_array(l_arr);
                up_simd[i] = std::simd::Simd::from_array(u_arr);
            }
        }

        let mut out_simd = vec![std::simd::Simd::<f64, 8>::splat(0.0); n];
        let mut scratch_simd = vec![std::simd::Simd::<f64, 8>::splat(0.0); n];
        SimdThomasSolver::<8>::new(n).solve_in_place(
            &lo_simd,
            &di_simd,
            &up_simd,
            &rhs_simd,
            &mut out_simd,
            &mut scratch_simd,
        );

        for lane in 0..8 {
            let lo: Vec<f64> = lo_simd.iter().map(|v| v.to_array()[lane]).collect();
            let di: Vec<f64> = di_simd.iter().map(|v| v.to_array()[lane]).collect();
            let up: Vec<f64> = up_simd.iter().map(|v| v.to_array()[lane]).collect();
            let rhs: Vec<f64> = rhs_simd.iter().map(|v| v.to_array()[lane]).collect();
            let mut out = vec![0.0; n];
            let mut scratch = vec![0.0; n];
            solve_tridiagonal(&lo, &di, &up, &rhs, &mut out, &mut scratch);
            for i in 0..n {
                assert!((out_simd[i].to_array()[lane] - out[i]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn root_solvers_reject_non_finite_values_and_false_steps() {
        assert!(matches!(
            brent_solve(
                |x| if x == 0.5 { f64::NAN } else { x - 0.5 },
                0.0,
                1.0,
                1e-12,
                100,
            ),
            Err(MathError::NotBracketed)
        ));
        assert!(matches!(
            brent_solve(|x| 1.0 / (x - 0.5), 0.0, 1.0, 1e-12, 100),
            Err(MathError::NotBracketed)
        ));
        assert!(matches!(
            brent_solve(|_| 0.0, f64::NAN, 1.0, 1e-12, 10),
            Err(MathError::NotBracketed)
        ));
        assert!(matches!(
            brent_solve(|_| 0.0, 0.0, f64::INFINITY, 1e-12, 10),
            Err(MathError::NotBracketed)
        ));
        assert!(matches!(
            brent_solve(|_| 0.0, 0.0, 1.0, f64::NAN, 10),
            Err(MathError::NotBracketed)
        ));

        assert!(matches!(
            newton_solve(|_| (f64::NAN, 1.0), 0.0, 1e-8, 4),
            Err(MathError::Singular)
        ));
        assert!(matches!(
            halley_solve(|_| (1.0, f64::NAN, 0.0), 0.0, 1e-8, 4),
            Err(MathError::Singular)
        ));
        assert!(newton_solve(|x| (x - 1.0, 1e-20), 0.0, 1e-8, 4).is_err());
        assert!(halley_solve(|x| (x - 1.0, 1e-20, 0.0), 0.0, 1e-8, 4).is_err());
    }

    #[test]
    fn brent_ad_clamps_domain_bounded_difference_stencil() {
        let level = Dual::<1>::variable(0.001, 0);
        let root = brent_solve_ad::<Dual<1>, _>(
            |x| {
                assert!(x.val >= 0.0, "sqrt probe left the bracket: {}", x.val);
                x.sqrt() - level
            },
            0.0,
            1.0,
            1e-13,
            200,
        )
        .unwrap();
        assert!((root.val - 1e-6).abs() < 1e-10);
        assert!(
            (root.d[0] - 0.002).abs() < 1e-6,
            "root={} derivative={}",
            root.val,
            root.d[0]
        );
    }

    #[test]
    fn interpolation_domains_and_nan_queries_are_typed() {
        let x = vec![0.0, 1.0];
        assert!(matches!(
            FlatForwardInterpolator::<f64>::try_new(x.clone(), vec![1.0, 0.0]),
            Err(InterpolationError::NonPositiveNode)
        ));
        assert!(matches!(
            LogLinearInterpolator::<f64>::try_new(x.clone(), vec![1.0, -1.0]),
            Err(InterpolationError::NonPositiveNode)
        ));
        let linear = LinearInterpolator::new(x, vec![1.0, 2.0]);
        assert!(linear.derivative(f64::NAN).is_nan());
    }

    #[test]
    fn bvn_zero_correlation_dual_has_correlation_sensitivity() {
        let a = -0.4;
        let b = 0.7;
        let rho = Dual::<1>::variable(0.0, 0);
        let value = bivariate_normal_cdf(Dual::<1>::from_f64(a), Dual::<1>::from_f64(b), rho);
        assert_eq!(value.val, a.norm_cdf() * b.norm_cdf());
        let expected = a.norm_pdf() * b.norm_pdf();
        assert!(
            (value.d[0] - expected).abs() < 1e-10,
            "{} vs {}",
            value.d[0],
            expected
        );
    }

    #[test]
    fn philox_max_path_is_wrapping_and_finite() {
        let values = PhiloxRng::new(7).normal_simd8(u64::MAX, 0).to_array();
        assert!(values.iter().all(|value| value.is_finite()));
    }
}

mod w12_boundary_repairs {
    use ql_ad::{Dual, Dual2, Real};
    use ql_math::{SolverError, bivariate_normal_cdf, bivariate_normal_pdf, brent_solve_ad};

    #[test]
    fn w12_brent_residual_units_do_not_change_simple_root_jets() {
        type D = Dual2<2>;
        let mut residual = 0.0_f64;
        for scale in [1.0, 1e-20, 1e-200, 1e-250, 1e-300, 1e20, 1e200, 1e300] {
            for sign in [-1.0, 1.0] {
                let scale = scale * sign;
                for p in [0.0, 0.3, 1.0] {
                    let parameter = D::variable(p, 0);
                    let got = brent_solve_ad(
                        |x: D| {
                            assert!((0.0..=1.0).contains(&x.val));
                            (x - parameter) * scale
                        },
                        0.0,
                        1.0,
                        1e-12,
                        100,
                    )
                    .unwrap();
                    residual = residual
                        .max((got.val - p).abs())
                        .max((got.d1[0] - 1.0).abs());
                    assert_eq!(got.d1[1], 0.0);
                    for row in got.d2 {
                        for h in row {
                            residual = residual.max(h.abs());
                            assert!(h.is_finite());
                        }
                    }
                    assert!(got.d1.iter().all(|x| x.is_finite()));
                    let first = brent_solve_ad(
                        |x: Dual<2>| (x - Dual::variable(p, 0)) * scale,
                        0.0,
                        1.0,
                        1e-12,
                        100,
                    )
                    .unwrap();
                    residual = residual.max((first.d[0] - 1.0).abs());
                    assert_eq!(first.d[1], 0.0);
                    let primal =
                        brent_solve_ad(|x: f64| (x - p) * scale, 0.0, 1.0, 1e-12, 100).unwrap();
                    residual = residual.max((primal - p).abs());
                }
            }
        }
        assert!(residual < 2e-12, "{residual:e}");
        println!("F09 scaled/edge simple-root maximum jet residual={residual:.17e}");
    }

    #[test]
    fn w12_brent_rejects_multiple_roots_and_retains_nonlinear_jets() {
        type D = Dual2<2>;
        for p in [0.0, 0.3, 1.0] {
            for scale in [1.0, 1e-200, 1e200] {
                let got = brent_solve_ad(
                    |x: D| {
                        let d = x - D::variable(p, 0);
                        d * d * d * scale
                    },
                    0.0,
                    1.0,
                    1e-12,
                    300,
                );
                assert_eq!(got, Err(SolverError::Singular), "{p}, {scale}: {got:?}");
                let got = brent_solve_ad(|x: f64| (x - p).powi(3) * scale, 0.0, 1.0, 1e-12, 300);
                assert_eq!(got, Err(SolverError::Singular));
            }
        }
        assert_eq!(
            brent_solve_ad(|_: D| D::from_value(0.0), 0.0, 1.0, 1e-12, 100),
            Err(SolverError::Singular)
        );
        let mut residual = 0.0_f64;
        for scale in [1.0, 1e-200, 1e200] {
            let p = D::variable(0.36, 0);
            let got = brent_solve_ad(|x: D| (x * x - p) * scale, 0.0, 1.0, 1e-13, 100).unwrap();
            residual = residual
                .max((got.val - 0.6).abs())
                .max((got.d1[0] - 1.0 / 1.2).abs())
                .max((got.d2[0][0] + 1.0 / (4.0 * 0.6_f64.powi(3))).abs());
            assert!(
                got.d1
                    .iter()
                    .chain(got.d2.iter().flatten())
                    .all(|x| x.is_finite())
            );
        }
        assert!(residual < 2e-8, "{residual:e}");
        println!("F09 nonlinear root jet residual={residual:.17e}; singular roots rejected");
    }

    #[test]
    fn w12_bvn_origin_interior_near_unit_jets() {
        let mut value_error = 0.0_f64;
        let mut relative_jet_error = 0.0_f64;
        for r in [0.0_f64, 0.5, 0.924999, 0.925, 0.99, 1.0 - 5e-13] {
            for sign in [-1.0, 1.0] {
                let r = sign * r;
                let xs = (1.0 - r) * (1.0 + r);
                let angle = xs.sqrt().atan2(r.abs());
                let value = if r >= 0.0 {
                    0.5 - angle / std::f64::consts::TAU
                } else {
                    angle / std::f64::consts::TAU
                };
                let d1 = 1.0 / (std::f64::consts::TAU * xs.sqrt());
                let d2 = r / (std::f64::consts::TAU * xs * xs.sqrt());
                let zero = Dual2::<1>::from_value(0.0);
                let got = bivariate_normal_cdf(zero, zero, Dual2::variable(r, 0));
                assert!(got.val.is_finite() && got.d1[0].is_finite() && got.d2[0][0].is_finite());
                value_error = value_error.max((got.val - value).abs());
                relative_jet_error = relative_jet_error
                    .max((got.d1[0] - d1).abs() / d1)
                    .max((got.d2[0][0] - d2).abs() / d2.abs().max(1.0));
                assert!((bivariate_normal_cdf(0.0, 0.0, r) - value).abs() < 1e-15);
                let density = bivariate_normal_pdf(zero, zero, Dual2::variable(r, 0));
                let density_second =
                    (1.0 + 2.0 * r * r) / (std::f64::consts::TAU * xs * xs * xs.sqrt());
                assert!((density.val - d1).abs() / d1 < 2e-14);
                assert!((density.d1[0] - d2).abs() / d2.abs().max(1.0) < 2e-14);
                assert!((density.d2[0][0] - density_second).abs() / density_second < 2e-14);
                let zero = Dual::<1>::from_value(0.0);
                let first_density = bivariate_normal_pdf(zero, zero, Dual::variable(r, 0));
                assert!((first_density.d[0] - d2).abs() / d2.abs().max(1.0) < 2e-14);
                let first = bivariate_normal_cdf(zero, zero, Dual::variable(r, 0));
                assert!((first.d[0] - d1).abs() / d1 < 2e-14);
                if r.abs() > 0.999 {
                    println!(
                        "F10 rho={r:.17e}: value={:.17e}, d1={:.17e}, d2={:.17e}",
                        got.val, got.d1[0], got.d2[0][0]
                    );
                    assert!((got.d1[0] / 1.59147869079993e5 - 1.0).abs() < 5e-13);
                    assert!((got.d2[0][0] / (sign * 1.591337219993576e17) - 1.0).abs() < 5e-13);
                }
            }
        }
        assert!(value_error < 1e-15, "{value_error:e}");
        assert!(relative_jet_error < 2e-14, "{relative_jet_error:e}");
        println!(
            "F10 origin value residual={value_error:.17e}; relative jet residual={relative_jet_error:.17e}"
        );
    }

    #[test]
    fn w12_bvn_asymmetric_and_diagonal_hessians_and_crossover() {
        let mut residual = 0.0_f64;
        for (a, b) in [(-0.3_f64, 0.6_f64), (0.5, 0.5), (-0.3, 0.3)] {
            for r in [-0.999, -0.925, -0.924999, 0.0, 0.924999, 0.925, 0.999] {
                let xs: f64 = (1.0 - r) * (1.0 + r);
                let s = xs.sqrt();
                let za = (b - r * a) / s;
                let zb = (a - r * b) / s;
                let density = bivariate_normal_pdf(a, b, r);
                let da = a.norm_pdf() * za.norm_cdf();
                let db = b.norm_pdf() * zb.norm_cdf();
                let difference = a - r * b;
                let dr_density =
                    density * ((r + difference * b) / xs - r * difference * difference / (xs * xs));
                let expected = [
                    [-a * da - r * density, density, density * (r * b - a) / xs],
                    [density, -b * db - r * density, density * (r * a - b) / xs],
                    [
                        density * (r * b - a) / xs,
                        density * (r * a - b) / xs,
                        dr_density,
                    ],
                ];
                let got = bivariate_normal_cdf(
                    Dual2::<3>::variable(a, 0),
                    Dual2::variable(b, 1),
                    Dual2::variable(r, 2),
                );
                for (i, first) in [da, db, density].into_iter().enumerate() {
                    residual = residual.max((got.d1[i] - first).abs() / (1.0 + first.abs()));
                    for j in 0..3 {
                        let error =
                            (got.d2[i][j] - expected[i][j]).abs() / (1.0 + expected[i][j].abs());
                        assert!(
                            error < 2e-11,
                            "{a}, {b}, {r}, ({i},{j}): {:?} vs {expected:?}",
                            got.d2
                        );
                        residual = residual.max(error);
                    }
                }
                let reflected = got.val + bivariate_normal_cdf(a, -b, -r);
                assert!((reflected - a.norm_cdf()).abs() < 1e-14);
            }
        }
        for r in [-0.925_f64, 0.925] {
            let eval = |rho| {
                bivariate_normal_cdf(
                    Dual2::<1>::from_value(-0.3),
                    Dual2::from_value(0.6),
                    Dual2::variable(rho, 0),
                )
            };
            let lo = eval(r.next_down());
            let hi = eval(r.next_up());
            assert!((lo.val - hi.val).abs() < 1e-14);
            assert!((lo.d1[0] - hi.d1[0]).abs() < 1e-13);
            assert!((lo.d2[0][0] - hi.d2[0][0]).abs() < 2e-11);
        }
        println!("F10 asymmetric/diagonal maximum scaled jet residual={residual:.17e}");
    }

    #[test]
    fn w12_bvn_invalid_domains_and_exact_endpoint_lanes() {
        type D = Dual2<2>;
        let c = D::from_value;
        for rho in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0_f64.next_up(),
            (-1.0_f64).next_down(),
            2.0,
            -2.0,
        ] {
            assert!(bivariate_normal_cdf(0.0, 0.0, rho).is_nan());
            assert!(bivariate_normal_pdf(0.0, 0.0, rho).is_nan());
            assert!(
                bivariate_normal_cdf(c(0.0), c(0.0), D::variable(rho, 0))
                    .val
                    .is_nan()
            );
            assert!(
                bivariate_normal_pdf(c(0.0), c(0.0), D::variable(rho, 0))
                    .val
                    .is_nan()
            );
            let d = Dual::<1>::from_value;
            assert!(
                bivariate_normal_cdf(d(0.0), d(0.0), Dual::variable(rho, 0))
                    .val
                    .is_nan()
            );
            assert!(
                bivariate_normal_pdf(d(0.0), d(0.0), Dual::variable(rho, 0))
                    .val
                    .is_nan()
            );
        }
        for rho in [-1.0, 1.0] {
            let a = D::variable(0.2, 0);
            let b = c(0.7);
            let expected = if rho > 0.0 {
                a.norm_cdf()
            } else {
                a.norm_cdf() + b.norm_cdf() - 1.0
            };
            let fixed = bivariate_normal_cdf(a, b, c(rho));
            assert_eq!(fixed.val, expected.val);
            assert_eq!(fixed.d1, expected.d1);
            assert_eq!(fixed.d2, expected.d2);
            let moving = bivariate_normal_cdf(a, b, D::variable(rho, 1));
            assert_eq!(moving.val, expected.val);
            assert_eq!(moving.d1[0], expected.d1[0]);
            assert!(moving.d1[1].is_nan() && moving.d2[1][1].is_nan());
            assert_eq!(bivariate_normal_pdf(0.2, 0.7, rho), 0.0);
            assert!(bivariate_normal_pdf(0.2, rho * 0.2, rho).is_nan());
            let density = bivariate_normal_pdf(a, b, D::variable(rho, 1));
            assert_eq!(density.val, 0.0);
            assert_eq!(density.d1[0], 0.0);
            assert!(density.d1[1].is_nan() && density.d2[1][1].is_nan());
            let second_only = D {
                val: rho,
                d1: [0.0; 2],
                d2: [[1.0, 0.0], [0.0, 0.0]],
            };
            assert!(bivariate_normal_cdf(c(0.0), c(0.0), second_only).d2[0][0].is_nan());
            let d = Dual::<1>::from_value;
            assert!(bivariate_normal_cdf(d(0.2), d(0.7), Dual::variable(rho, 0)).d[0].is_nan());
            assert!(bivariate_normal_pdf(d(0.2), d(0.7), Dual::variable(rho, 0)).d[0].is_nan());
        }
        assert_eq!(bivariate_normal_cdf(f64::NEG_INFINITY, 0.3, 0.5), 0.0);
        assert_eq!(
            bivariate_normal_cdf(f64::INFINITY, 0.3, 0.5),
            0.3_f64.norm_cdf()
        );
        assert_eq!(
            bivariate_normal_cdf(0.3, f64::INFINITY, 0.5),
            0.3_f64.norm_cdf()
        );
        assert!(bivariate_normal_cdf(f64::NAN, 0.3, 0.5).is_nan());
        assert!(bivariate_normal_pdf(f64::NAN, 0.3, 0.5).is_nan());
    }
}

mod stable_frank_and_checked_roots {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_math::{FrankCopula, brent_solve_ad};

    #[test]
    fn frank_independence_series_and_conditional_jets() {
        // 85-digit decimal evaluations of the defining formula and its derivatives.
        let fixtures = [
            (0.0, [0.21, 0.02205, -0.001176], [0.7, 0.042, 0.00364]),
            (
                -0.01,
                [
                    0.20977944148561287,
                    0.02206167430965585,
                    -0.001158859348151298,
                ],
                [
                    0.699580182352417,
                    0.04196349431321844,
                    0.0036611220211940658,
                ],
            ),
            (
                0.0001,
                [
                    0.2100022049941197,
                    0.0220498823914336,
                    -0.001176171327709152,
                ],
                [
                    0.7000042000181996,
                    0.04200036398941585,
                    0.0036397883154074932,
                ],
            ),
            (
                0.01,
                [
                    0.2102204409145189,
                    0.022038154362371925,
                    -0.0011931248370425317,
                ],
                [0.7004201816468175, 0.04203629400704851, 0.00361878612797482],
            ),
            (
                0.0101,
                [
                    0.21022264472398924,
                    0.02203803504132989,
                    -0.0011932960034057643,
                ],
                [
                    0.7004243852943118,
                    0.04203665587503131,
                    0.0036185735264955307,
                ],
            ),
            (
                -0.0101,
                [
                    0.2097772353123879,
                    0.022061790187016463,
                    -0.0011586878639113193,
                ],
                [
                    0.6995759860212917,
                    0.04196312819047848,
                    0.0036613327764792136,
                ],
            ),
            (
                2.0,
                [
                    0.24972133337304847,
                    0.016849624617052927,
                    -0.0035954852747661762,
                ],
                [
                    0.787967188218383,
                    0.04414232562924771,
                    -0.0017454821270897303,
                ],
            ),
        ];
        let mut residual = 0.0_f64;
        for (theta, cdf, conditional) in fixtures {
            let copula = FrankCopula {
                theta: Dual2::<3>::variable(theta, 2),
            };
            let u = Dual2::variable(0.3, 0);
            let v = Dual2::variable(0.7, 1);
            let c = copula.cdf(u, v);
            let d = copula.conditional_cdf_v_given_u(u, v);
            for (got, expected) in [(c, cdf), (d, conditional)] {
                for (a, b) in [got.val, got.d1[2], got.d2[2][2]].into_iter().zip(expected) {
                    residual = residual.max((a - b).abs());
                    assert!(
                        (a - b).abs() < if theta.abs() <= 0.01 { 2e-15 } else { 2e-9 },
                        "theta={theta}, {a} != {b}"
                    );
                }
            }
            assert!((c.d1[0] - d.val).abs() < 1e-12);
            assert!((c.d2[0][2] - d.d1[2]).abs() < 1e-10);
            let first = FrankCopula {
                theta: Dual::<1>::variable(theta, 0),
            }
            .cdf(Dual::from_value(0.3), Dual::from_value(0.7));
            assert!((first.d[0] - cdf[1]).abs() < 1e-11);
            assert!((FrankCopula { theta }.cdf(0.3, 0.7) - cdf[0]).abs() < 1e-13);
            TapeScope::start_recording();
            let t = TapeScope::with_active(|t| t.input(theta));
            let c = FrankCopula { theta: t }.cdf(TapeVar::from_f64(0.3), TapeVar::from_f64(0.7));
            let d = FrankCopula { theta: t }
                .conditional_cdf_v_given_u(TapeVar::from_f64(0.3), TapeVar::from_f64(0.7));
            assert!((TapeScope::gradient_from(c).gradient(t) - cdf[1]).abs() < 1e-11);
            assert!((TapeScope::gradient_from(d).gradient(t) - conditional[1]).abs() < 1e-11);
            TapeScope::stop_recording();
        }
        let mixed = FrankCopula {
            theta: Dual2::<3>::variable(0.0, 2),
        }
        .cdf(Dual2::variable(0.3, 0), Dual2::variable(0.7, 1));
        assert!((mixed.d2[0][1] - 1.0).abs() < 1e-15);
        assert!((mixed.d2[0][2] - 0.042).abs() < 1e-15);
        for theta in [-0.01, 0.0, 0.01] {
            for u in [0.0, 1.0] {
                let c = FrankCopula { theta };
                assert!((c.cdf(u, 0.7) - c.cdf(u.clamp(1e-14, 1.0 - 1e-14), 0.7)).abs() < 1e-15);
                assert!(c.conditional_cdf_v_given_u(u, 0.7).is_finite());
            }
        }
        println!("Frank maximum value/gradient/Hessian residual={residual:e}");
    }

    #[test]
    fn brent_rejects_poisoned_stored_lanes_and_restores_all_error_checkpoints() {
        for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for lane in 0..4 {
                let mut p = Dual2::<2>::from_value(0.3);
                match lane {
                    0 => p.val = poison,
                    1 => p.d1[0] = poison,
                    2 => p.d2[0][0] = poison,
                    _ => p.d2[0][1] = poison,
                }
                assert!(brent_solve_ad(|x: Dual2<2>| x - p, 0.0, 1.0, 1e-12, 100).is_err());
            }
            assert!(
                brent_solve_ad(
                    |x: Dual<1>| x - Dual::<1> {
                        val: 0.3,
                        d: [poison]
                    },
                    0.0,
                    1.0,
                    1e-12,
                    100
                )
                .is_err()
            );
        }
        // The primal solve is valid, but finite derivative seeds overflow the lift.
        let p = Dual::<1> {
            val: 0.0,
            d: [1e308],
        };
        assert!(brent_solve_ad(|x: Dual<1>| x * 1e-10 - p, -1.0, 1.0, 1e-12, 100).is_err());
        TapeScope::start_recording();
        let p = TapeScope::with_active(|t| {
            let p = t.input(0.3);
            t.set_mark();
            p
        });
        let saved = TapeScope::with_active(|t| (t.len(), t.mark()));
        assert!(brent_solve_ad(|x: TapeVar| x - p, 2.0, 3.0, 1e-12, 100).is_err());
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), saved);
        let mut calls = 0;
        assert!(
            brent_solve_ad(
                |x: TapeVar| {
                    calls += 1;
                    if calls > 4 { x + f64::NAN } else { x - p }
                },
                0.0,
                1.0,
                1e-12,
                100
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), saved);
        assert!(brent_solve_ad(|x: TapeVar| (x - p).powf(3.0), 0.0, 1.0, 1e-12, 200).is_err());
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), saved);
        let root = brent_solve_ad(|x: TapeVar| x - p, 0.0, 1.0, 1e-12, 100).unwrap();
        let residual = (TapeScope::gradient_from(root).gradient(p) - 1.0).abs();
        assert!(residual < 2e-12);
        TapeScope::stop_recording();
        println!("Brent TapeVar gradient residual={residual:e}");
    }
}

#[test]
fn w14_large_frank_parameters_and_scale_safe_roots() {
    use ql_ad::{Dual2, Real};
    use ql_math::{FrankCopula, brent_solve, brent_solve_ad, halley_solve, newton_solve};

    for theta in [100.0, -100.0, 500.0, -500.0, 1000.0, -1000.0] {
        let copula = FrankCopula { theta };
        let c = copula.cdf(0.5, 0.5);
        let conditional = copula.conditional_cdf_v_given_u(0.5, 0.5);
        assert!(c.is_finite() && (0.0..=0.5).contains(&c));
        assert!(conditional.is_finite() && (0.0..=1.0).contains(&conditional));
        assert!((conditional - 0.5).abs() < 1e-13);
        if theta == 100.0 {
            let expected = 0.5 - (2.0 / (1.0 + (-50.0_f64).exp())).ln() / 100.0;
            assert!((c - expected).abs() < 1e-13);
        }
        let jet = FrankCopula {
            theta: Dual2::<2>::variable(theta, 0),
        }
        .cdf(Dual2::from_value(0.5), Dual2::from_value(0.5));
        assert!(jet.all_lanes_finite());
    }

    let root = brent_solve(|x| x, -1e308, 1e308, 1e-12, 100).unwrap();
    assert!(root.abs() < 1e-12);
    let reversed = brent_solve(|x| x, 1e308, -1e308, 1e-12, 100).unwrap();
    assert!(reversed.abs() < 1e-12);
    let p = ql_ad::Dual::<1>::variable(1.0, 0);
    let jet = brent_solve_ad(
        |x: ql_ad::Dual<1>| x - p,
        1.0_f64.next_down(),
        1.0_f64.next_up(),
        1e-20,
        100,
    )
    .unwrap();
    assert_eq!(jet.val, 1.0);
    assert!((jet.d[0] - 1.0).abs() < 1e-12);

    for scale in [1e-200, 1e200] {
        let newton = newton_solve(|x| ((x - 1.0) * scale, scale), 0.0, 1e-30, 20).unwrap();
        let halley = halley_solve(|x| ((x - 1.0) * scale, scale, 0.0), 0.0, 1e-30, 20).unwrap();
        assert!((newton - 1.0).abs() < 1e-14);
        assert!((halley - 1.0).abs() < 1e-14);
    }
}

#[test]
fn w14_newton_halley_accept_scale_invariant_ulp_straddle() {
    for scale in [1e-200, 1.0, 1e200] {
        let newton =
            ql_math::newton_solve(|x| ((x * x - 2.0) * scale, 2.0 * x * scale), 1.5, 1e-30, 50)
                .unwrap();
        let halley = ql_math::halley_solve(
            |x| ((x * x - 2.0) * scale, 2.0 * x * scale, 2.0 * scale),
            1.5,
            1e-30,
            50,
        )
        .unwrap();
        assert!((newton * newton - 2.0).abs() <= 4.0 * f64::EPSILON);
        assert!((halley * halley - 2.0).abs() <= 4.0 * f64::EPSILON);
    }
}
