#![feature(portable_simd)]

//! Single integration-test target for ql-math.

// Tests consolidated from copula_and_bvn_suite.rs.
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

// Tests consolidated from math_suite.rs.
mod math_suite {
    use ql_ad::{Dual, Dual2, Real};
    use ql_math::*;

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
        assert!(newton_solve(|x| (x - 1.0, 1e20), 0.0, 1e-8, 4).is_err());
        assert!(halley_solve(|x| (x - 1.0, 1e20, 0.0), 0.0, 1e-8, 4).is_err());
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
