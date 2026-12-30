#![feature(portable_simd)]

mod copula_and_bvn_suite {
    use ql_ad::{Dual, Real};
    use ql_math::*;

    #[test]
    fn a_common_factor_retains_small_holdings_and_live_covariance_risk() {
        use ql_ad::{Dual2, TapeScope};
        let lanes = |x: Dual2<2>| (x.val, x.d1, x.d2);
        let run = |order: [usize; 3], v, w| {
            let cov = vec![vec![v; 3]; 3];
            let weights =
                order.map(|i| [Dual2::<2>::from_value(1e16), w, Dual2::from_value(-1e16)][i]);
            let (_, l) = covariance_factors(&cov, true).unwrap();
            let fixed = covariance_factor_variance(&l, &weights).unwrap();
            assert_eq!(lanes(fixed), lanes(w * w));
            let (q, m) = covariance_variance_and_marginals(&cov, &l, &weights).unwrap();
            assert_eq!(lanes(q), lanes(v * w * w));
            for x in m {
                assert_eq!(lanes(x), lanes(v * w));
            }
        };
        for order in [[0, 1, 2], [1, 0, 2], [2, 0, 1], [2, 1, 0]] {
            run(order, Dual2::variable(1., 0), Dual2::variable(1., 1));
        }

        // The holding can be diversified in cash and hedged in sensitivity.
        let p = Dual2::<1>::variable(0., 0);
        let weights = [1e16, 1., -1e16].map(|s| p * s + 1.);
        let cov = vec![vec![Dual2::one(); 3]; 3];
        let (_, l) = covariance_factors(&cov, true).unwrap();
        let (q, m) = covariance_variance_and_marginals(&cov, &l, &weights).unwrap();
        assert_eq!((q.val, q.d1, q.d2), (9., [6.], [[2.]]));
        assert!(m.iter().all(|x| x.d1 == [1.]));
        let l = [vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]];
        let q = covariance_factor_variance(&l, &weights).unwrap();
        assert_eq!((q.val, q.d1), (3., [2.]));
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN] {
            assert_eq!(
                covariance_factor_variance(&[vec![1., bad], vec![0., 1.]], &[1., 0.]),
                Err(CovarianceError::InvalidMatrix)
            );
        }

        let guard = TapeScope::guard_with_hessian();
        let [v, w] = TapeScope::with_active(|tx| [tx.input(1.), tx.input(1.)]);
        let cov = vec![vec![v; 3]; 3];
        let (_, l) = covariance_factors(&cov, true).unwrap();
        let weights = [
            ql_ad::TapeVar::from_f64(1e16),
            w,
            ql_ad::TapeVar::from_f64(-1e16),
        ];
        let (q, _) = covariance_variance_and_marginals(&cov, &l, &weights).unwrap();
        let tape = guard.stop().unwrap();
        let (q, g, h) = tape.value_grad_and_hessian(&q, &[v, w]);
        assert_eq!(q, 1.);
        assert_eq!(g, [1., 2.]);
        assert_eq!(h, [[0., 2.], [2., 2.]]);
    }

    #[test]
    fn covariance_factor_hedges_keep_mixed_risk_and_round_only_outward_noise() {
        use ql_ad::Dual2;
        let c = Dual2::<2>::from_value;
        for r in [1., 1_f64.next_up(), 1_f64.next_down()] {
            let rho = Dual2::variable(r, 0);
            let cov = [vec![c(1.), rho], vec![rho, c(1.)]];
            let w = [Dual2::variable(1., 1), c(-1.)];
            let (_, l) = covariance_factors(&cov, true).unwrap();
            let (q, m) = covariance_variance_and_marginals(&cov, &l, &w).unwrap();
            let residual = (1. - r).max(0.);
            assert!((q.val - 2. * residual).abs() <= 2e-15 * residual);
            assert_eq!(q.d1, [-2., 2. * residual]);
            assert_eq!(q.d2, [[0., -2.], [-2., 2.]]);
            assert_eq!(m[0].d1, [-1., 1.]);
            assert_eq!(m[0].val, residual);
        }
    }

    #[test]
    fn covariance_spread_retains_the_quoted_diagonal_gap_and_live_weight_risk() {
        use ql_ad::{Dual2, TapeScope};
        fn spread<T: Real>(s: T) -> [Vec<T>; 2] {
            let r = s * 0.03_f64.next_down();
            [vec![s * 0.09, r], vec![r, s * 0.01_f64.next_down()]]
        }
        let s = Dual2::<2>::variable(1., 0);
        let g = Dual2::variable(1e8, 1);
        // These binary quotes have a − 3b = 3·2⁻⁵⁸ and b − 3c = 0.
        let gap = 3. * 2f64.powi(-58);
        let cov = spread(s);
        let (_, l) = covariance_factors(&cov, true).unwrap();
        let (v, m) = covariance_variance_and_marginals(&cov, &l, &[g, g * (-3.)]).unwrap();
        let expected = s * g * g * gap;
        assert_eq!(
            (v.val, v.d1, v.d2),
            (expected.val, expected.d1, expected.d2)
        );
        assert_eq!([m[0].val, m[1].val], [g.val * gap, 0.]);
        assert_eq!(m[0].d2[0][1], gap);
        // Outward noise is projected as one coherent loading product.
        // The incoming derivative still uses the quoted covariance.
        let x = Dual2::<1>::variable(1., 0);
        let y = x * 1_f64.next_up();
        let cov = [vec![x, y], vec![y, x]];
        let (_, l) = covariance_factors(&cov, true).unwrap();
        let w = Dual2::<1>::from_value(1e8);
        let (q, _) = covariance_variance_and_marginals(&cov, &l, &[w, -w]).unwrap();
        assert_eq!(q.val, 0.);
        assert_eq!(q.d1, [-2e16 * f64::EPSILON]);

        let guard = TapeScope::guard_with_hessian();
        let [s, g] = TapeScope::with_active(|tx| [tx.input(1.), tx.input(1e8)]);
        let cov = spread(s);
        let (_, mut l) = covariance_factors(&cov, true).unwrap();
        let weights = [g, g * (-3.)];
        let (q, _) = covariance_variance_and_marginals(&cov, &l, &weights).unwrap();
        let len = TapeScope::with_active(|tx| tx.len());
        l[0][0] = f64::NAN;
        assert!(matches!(
            covariance_variance_and_marginals(&cov, &l, &weights),
            Err(CovarianceError::InvalidMatrix)
        ));
        assert_eq!(TapeScope::with_active(|tx| tx.len()), len);
        let tape = guard.stop().unwrap();
        let (value, grad, hess) = tape.value_grad_and_hessian(&q, &[s, g]);
        assert_eq!(value, expected.val);
        assert_eq!(grad, expected.d1);
        assert_eq!(
            [hess[0][0], hess[0][1], hess[1][1]],
            [0., 2e8 * gap, 2. * gap]
        );
    }

    #[test]
    fn a_single_marginal_can_cancel_with_large_positive_definite_variance() {
        let c = [vec![1., 0.7, 0.7], vec![0.7, 1., 0.7], vec![0.7, 0.7, 1.]];
        let (_, l) = covariance_factors(&c, false).unwrap();
        let (v, m) = covariance_variance_and_marginals(&c, &l, &[1e16, -1e16, 0.]).unwrap();
        assert!(v > 0.);
        assert_eq!(m[2], 0.);
    }

    #[test]
    fn covariance_square_root_keeps_asset_order_and_rejects_bad_small_blocks() {
        let factors = [[1e130, 0.], [-1e-120, 0.], [0., 0.], [0.6, 0.8]];
        let product = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mut matrix: Vec<Vec<_>> = factors
            .iter()
            .map(|x| factors.iter().map(|y| product(x, y)).collect())
            .collect();
        let (sigma, l) = covariance_factors(&matrix, true).unwrap();
        for (i, row) in matrix.iter().enumerate() {
            for (j, &expected) in row.iter().enumerate() {
                assert!((product(&l[i], &l[j]) - expected).abs() <= 2e-15 * sigma[i] * sigma[j]);
            }
        }
        assert_eq!(
            covariance_factors(&matrix, false),
            Err(CovarianceError::NotPositive)
        );
        matrix[2][2] = 1e-240;
        matrix[2][1] = 2e-240;
        matrix[1][2] = 2e-240;
        assert_eq!(
            covariance_factors(&matrix, true),
            Err(CovarianceError::NotPositive)
        );
        let mut x = Dual::<1>::from_value(1.);
        x.d[0] = f64::NAN;
        assert_eq!(
            covariance_factors(&[vec![x]], true),
            Err(CovarianceError::InvalidMatrix)
        );
    }

    #[test]
    fn perfect_correlations_impose_signed_loadings_in_any_order() {
        let check = |m: &[[f64; 4]; 4]| consistent_correlation_loadings(4, |i, j| m[i][j]);
        for shifts in 0..4 {
            let mut rows = [1., -1., 1., 0.25];
            rows.rotate_left(shifts);
            let mut m = rows.map(|a| rows.map(|b| a * b));
            for (i, row) in m.iter_mut().enumerate() {
                row[i] = 1.;
            }
            assert!(check(&m));
            let i = 3 - shifts;
            let j = (i + 1) % 4;
            for bad in [m[i][j].next_up(), 1_f64.next_up(), f64::NAN] {
                let mut inconsistent = m;
                inconsistent[i][j] = bad;
                inconsistent[j][i] = bad;
                assert!(!check(&inconsistent));
            }
        }
    }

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
    fn normal_spline_moments_between_adjacent_knots_and_in_the_wings() {
        // The four raw Gaussian antiderivatives, translated at 133 digits.
        for (lo, hi, scale, expected) in [
            (
                1.,
                1_f64.next_up(),
                1.,
                [
                    5.372829392927677e-17,
                    5.965038899411108e-33,
                    8.83003137188122e-49,
                    1.4704956205837484e-64,
                ],
            ),
            (
                20.,
                100.,
                1.,
                [
                    2.7536241186062337e-89,
                    1.37001249472958e-90,
                    1.359912914707381e-91,
                    2.019916004439813e-92,
                ],
            ),
            (
                32.,
                36.,
                1e225,
                [
                    5.452080603512396,
                    0.17004636348100282,
                    0.010596972120305535,
                    0.0009896191122285244,
                ],
            ),
            (
                40.,
                100.,
                1e300,
                [
                    3.65589354091503e-50,
                    9.128344722912973e-52,
                    4.555651749840754e-53,
                    3.40824464629298e-54,
                ],
            ),
        ] {
            for (j, target) in expected.into_iter().enumerate() {
                let mut coefficients = [0.; 4];
                coefficients[j] = scale;
                let [e, d, c, b] = coefficients;
                let right = gaussian_shifted_cubic_integral(b, c, d, e, lo, lo, hi);
                let left = gaussian_shifted_cubic_integral(-b, c, -d, e, -lo, -hi, -lo);
                assert!(
                    (right / target - 1.).abs() < 5e-14,
                    "{j} on {lo}..{hi}: {right:e}"
                );
                assert_eq!(right, left);
            }
        }
        assert_eq!(
            gaussian_shifted_cubic_integral(2., 0., 1., 0., 0., -3., 3.),
            0.
        );
    }

    #[test]
    fn scaled_spline_tail_transmits_mixed_derivatives() {
        fn integral<T: Real>(x: T, y: T) -> T {
            gaussian_shifted_cubic_integral(
                x * y * 1e300,
                T::zero(),
                T::zero(),
                T::zero(),
                40.,
                40.,
                100.,
            )
        }
        let expected = 3.40824464629298e-54;
        let a = integral(Dual2::<2>::variable(1., 0), Dual2::variable(0., 1));
        let guard = TapeScope::guard_with_hessian();
        let vars = TapeScope::with_active(|t| [t.input(1.), t.input(0.)]);
        let v = integral(vars[0], vars[1]);
        let (price, g, h) = guard.stop().unwrap().value_grad_and_hessian(&v, &vars);
        assert_eq!((a.val, price, a.d1[0], g[0]), (0., 0., 0., 0.));
        for x in [a.d1[1], g[1], a.d2[0][1], h[0][1], h[1][0]] {
            assert!((x / expected - 1.).abs() < 5e-14, "{x:e}");
        }
    }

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
                let mut row = di[i] * out[i];
                if i > 0 {
                    row += lo[i - 1] * out[i - 1];
                }
                if i + 1 < n {
                    row += up[i] * out[i + 1];
                }
                assert!((row - rhs[i]).abs() < 1e-13, "lane {lane}, row {i}");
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
    fn root_solvers_distinguish_stationary_points_and_exact_roots() {
        for width in [f64::from_bits(1), 1.0, f64::MAX] {
            assert_eq!(brent_solve(|x| x, width, -width, 0.0, 1), Ok(0.0));
        }
        assert_eq!(newton_solve(|x| (x * x, 2.0 * x), 0.0, 0.0, 1), Ok(0.0));
        assert_eq!(
            halley_solve(|x| (x * x - 1.0, 2.0 * x, 2.0), 0.0, 1e-12, 10),
            Err(MathError::Singular)
        );
        assert!(halley_solve(|x| (x * x - 1.0, 2.0 * x, 2.0), 1e-20, 1e-12, 1).is_err());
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

mod boundary_repairs {
    use ql_ad::{Dual, Dual2, Real};
    use ql_math::{SolverError, bivariate_normal_cdf, bivariate_normal_pdf, brent_solve_ad};

    #[test]
    fn brent_residual_units_do_not_change_simple_root_jets() {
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
        println!("scaled/edge simple-root maximum jet residual={residual:.17e}");
    }

    #[test]
    fn brent_rejects_multiple_roots_and_retains_nonlinear_jets() {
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
        println!("nonlinear root jet residual={residual:.17e}; singular roots rejected");
    }

    #[test]
    fn bvn_origin_interior_near_unit_jets() {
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
                        "rho={r:.17e}: value={:.17e}, d1={:.17e}, d2={:.17e}",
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
            "origin value residual={value_error:.17e}; relative jet residual={relative_jet_error:.17e}"
        );
    }

    #[test]
    fn bvn_asymmetric_and_diagonal_hessians_and_crossover() {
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
        println!("asymmetric/diagonal maximum scaled jet residual={residual:.17e}");
    }

    #[test]
    fn bvn_invalid_domains_and_exact_endpoint_lanes() {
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
    fn checked_frank_preserves_interior_tails_and_rewinds_failed_jets() {
        use ql_ad::Jet1;
        use ql_math::MathError;
        let c = Dual2::<1>::from_value;
        for theta in [-4., -0.5, 0.5, 4.] {
            let model = FrankCopula { theta: c(theta) };
            for p in [1e-14, 1e-20, 1e-310] {
                let u = Dual2::variable(p, 0);
                let joint = model.try_cdf(u, c(0.7)).unwrap();
                let h = model.try_conditional_cdf_v_given_u(u, c(0.7)).unwrap();
                assert!((joint.d1[0] - h.val).abs() < 2e-13);
                // H is logistic in the first margin.
                let second = -theta * h.val * (1. - h.val);
                assert!((joint.d2[0][0] / second - 1.).abs() < 2e-12);
                let tail = model.try_conditional_cdf_v_given_u(c(0.7), u).unwrap();
                let e = (-theta * 0.7).exp();
                let q = (-theta * p).exp();
                let den = e + (1. - e) * q - (-theta).exp();
                let slope = theta * e * q * (1. - (-theta).exp()) / (den * den);
                let curvature = theta * slope * (2. * q * (1. - e) / den - 1.);
                assert!((tail.d1[0] / slope - 1.).abs() < 2e-12);
                assert!((tail.d2[0][0] / curvature - 1.).abs() < 2e-12);
            }
        }
        let independent = FrankCopula { theta: 0. };
        assert_eq!(independent.try_cdf(1e-20, 0.7), Ok(1e-20 * 0.7));
        assert_eq!(independent.cdf(1e-20, 0.7), 1e-14 * 0.7);
        assert_eq!(independent.try_cdf(0., 0.4), Err(MathError::NotBracketed));
        assert_eq!(
            independent.try_conditional_cdf_v_given_u(0.4, 1.),
            Err(MathError::NotBracketed)
        );
        assert_eq!(
            FrankCopula {
                theta: f64::INFINITY
            }
            .try_cdf(0.3, 0.4),
            Err(MathError::NonFiniteEvaluation)
        );
        let _scope = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|tx| tx.input(0.5));
        let u = Jet1::<TapeVar> {
            v: p,
            dv: TapeVar::from_f64(1e308),
        };
        let m = FrankCopula {
            theta: Jet1::from_f64(100.),
        };
        TapeScope::set_mark();
        let mark = || TapeScope::with_active(|tx| (tx.len(), tx.mark()));
        let before = mark();
        assert_eq!(
            m.try_conditional_cdf_v_given_u(u, Jet1::from_f64(0.5)),
            Err(MathError::NonFiniteEvaluation)
        );
        assert_eq!(mark(), before);
    }

    #[test]
    fn nested_frank_at_half_matches_the_logistic_conditional() {
        use ql_ad::Jet1;
        type D = Jet1<Jet1<Dual2<1>>>;
        let u = D::variable(Jet1::variable(Dual2::variable(0.5, 0)));
        let v = D::from_f64(0.5);
        // H(u,1/2) = 1/(1+exp(θ(u−1/2))).
        for theta in [-4., 4., 100.] {
            let f = FrankCopula {
                theta: D::from_f64(theta),
            };
            let h = f.conditional_cdf_v_given_u(u, v);
            let joint = f.cdf(u, v);
            let target = theta.powi(3) / 8.;
            assert!((h.dv.v.d2[0][0] / target - 1.).abs() < 1e-12);
            assert!((joint.dv.dv.d2[0][0] / target - 1.).abs() < 1e-12);
        }
    }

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
            let p = Dual2::<2>::variable(1., 1);
            let narrow = brent_solve_ad(
                |x: Dual2<2>| {
                    let mut y = x - p;
                    if x.d2[0][0] != 0. {
                        y.d2[1][1] = poison;
                    }
                    y
                },
                1.,
                1. + 1e-8,
                0.,
                128,
            );
            assert_eq!(narrow, Err(ql_math::MathError::NonFiniteEvaluation));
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
fn large_frank_parameters_and_scale_safe_roots() {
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
fn newton_halley_verify_progress_past_a_steep_transition_and_allow_long_steps() {
    use ql_math::{halley_solve, newton_solve};
    for scale in [1e-120, 1., 1e120] {
        let f = |x: f64| {
            let t = (1e20 * x).tanh();
            let d = (1. - t * t) * 1e20;
            (
                (t + x - 1.5) * scale,
                (1. + d) * scale,
                -2. * t * d * 1e20 * scale,
            )
        };
        // The local Newton displacement is tiny near zero, but the
        // residual stays negative until x reaches one half.
        let first = |x| {
            let (v, d, _) = f(x);
            (v, d)
        };
        assert_eq!(newton_solve(first, 0., 1e-12, 80), Ok(0.5));
        assert_eq!(halley_solve(f, 0., 1e-12, 80), Ok(0.5));
    }
    for target in [1e308, -1.7e308] {
        assert_eq!(newton_solve(|x| (x - target, 1.), 0., 0., 1), Ok(target));
        assert_eq!(
            halley_solve(|x| (x - target, 1., 0.), 0., 0., 1),
            Ok(target)
        );
    }
}

#[test]
fn newton_halley_accept_scale_invariant_ulp_straddle() {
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

mod math_repairs {
    use ql_ad::{Dual2, Real};
    use ql_math::*;
    #[test]
    fn equal_clayton_margins_preserve_the_common_direction() {
        // On the diagonal H(x,x) = (2−x^θ)^(−1−1/θ), dC(x,x)/dx = 2H(x,x).
        for (u, t) in [(0.5_f64, 1_f64), (0.5, 100.), (0.5, 1e80), (1e-10, 1e80)] {
            let x = (Dual2::<1>::variable(0., 0) + 1.) * u;
            let model = ClaytonCopula {
                theta: Dual2::from_value(t),
            };
            let h = model.try_conditional_cdf_v_given_u(x, x).unwrap();
            let c = model.try_cdf(x, x).unwrap();
            let p = u.powf(t) / (2. - u.powf(t));
            let dh = h.val * (1. + t) * p;
            for (got, target) in [
                (h.d1[0], dh),
                (h.d2[0][0], dh * ((2. * t + 1.) * p + t - 1.)),
                (c.d2[0][0], 2. * u * dh),
            ] {
                assert!(
                    (got - target).abs() <= target.abs() * 3e-12,
                    "{got:e} != {target:e}"
                );
            }
        }
    }

    #[test]
    fn nested_legacy_clayton_tracks_the_selected_support() {
        use ql_ad::Jet1;
        type D = Jet1<Jet1<Dual2<1>>>;
        let c = D::from_f64;
        let active = |x| D::variable(Jet1::variable(Dual2::variable(x, 0)));
        let lower = ClaytonCopula { theta: c(-1.) };
        let tie = lower.cdf(active(0.25), c(0.75));
        assert_eq!(tie.val(), 0.);
        assert!(!tie.has_nonzero_derivative_lanes());
        // These binary margins add to slightly more than one, giving
        // the linear branch with zero third and fourth derivatives.
        let p = lower.cdf(active(0.1), c(0.9));
        assert_eq!(p.dv.val(), 1.);
        assert_eq!(p.dv.v.d2[0][0], 0.);
        assert_eq!(p.dv.dv.d2[0][0], 0.);
        // At θ=−1/2 and positive support H = 1 + (√v−1)/√u.
        let (u, v) = (0.49_f64, 0.09000000000000002_f64);
        let h = ClaytonCopula { theta: c(-0.5) }.conditional_cdf_v_given_u(active(u), c(v));
        let target = 105. / 16. * (v.sqrt() - 1.) / u.powf(4.5);
        assert!((h.dv.dv.d2[0][0] / target - 1.).abs() < 1e-12);
    }

    #[test]
    fn nested_clayton_retains_independence_and_the_unit_parameter() {
        use ql_ad::Jet1;
        type D = Jet1<Dual2<1>>;
        let c = D::from_f64;
        let active = |x| D::variable(Dual2::variable(x, 0));
        let g = ClaytonCopula { theta: c(1.) };
        // C(u,1/2) = u/(1+u), H(u,1/2) = 1/(1+u)^2.
        let u = active(0.4);
        let p = g.try_cdf(u, c(0.5)).unwrap();
        let h = g.try_conditional_cdf_v_given_u(u, c(0.5)).unwrap();
        assert!((p.dv.d2[0][0] - 6. / 1.4_f64.powi(4)).abs() < 1e-12);
        assert!((h.dv.d2[0][0] + 24. / 1.4_f64.powi(5)).abs() < 1e-12);

        // Taylor expansion of log C at θ=0.
        let (a, b) = (0.2_f64.ln(), 0.7_f64.ln());
        let ab = a * b;
        let target = 0.14 * ab * (a * a + b * b + 4.5 * ab + 3. * ab * (a + b) + ab * ab);
        let joint = ClaytonCopula { theta: active(0.) }
            .try_cdf(c(0.2), c(0.7))
            .unwrap();
        assert!((joint.dv.d2[0][0] - target).abs() < 1e-12);
    }

    #[test]
    fn clayton_independence_retains_all_mixed_jets() {
        let u = Dual2::<3>::variable(0.2, 0);
        let v = Dual2::variable(0.7, 1);
        let t = Dual2::variable(0.0, 2);
        let got = ClaytonCopula { theta: t }.try_cdf(u, v).unwrap();
        let a = u.ln();
        let b = v.ln();
        let ab = a * b;
        let expected = u * v * (Dual2::one() + t * ab + t * t * (ab * ab + ab * (a + b)) * 0.5);
        for i in 0..3 {
            assert!((got.d1[i] - expected.d1[i]).abs() < 2e-14);
            for j in 0..3 {
                assert!((got.d2[i][j] - expected.d2[i][j]).abs() < 2e-13);
            }
        }
        let conditional = ClaytonCopula { theta: t }
            .try_conditional_cdf_v_given_u(u, v)
            .unwrap();
        assert!((conditional.val - 0.7).abs() < 1e-15);
        assert!((conditional.d1[2] - 0.7 * 0.7_f64.ln() * (1.0 + 0.2_f64.ln())).abs() < 2e-14);
        assert_eq!(
            ClaytonCopula { theta: t }.lower_tail_dependence().d2,
            [[0.0; 3]; 3]
        );
        assert!(ClaytonCopula { theta: -0.1 }.try_cdf(0.2, 0.7).is_err());
        let tiny = ClaytonCopula { theta: 0.0 }.try_cdf(1e-20, 0.7).unwrap();
        assert!((tiny / 7e-21 - 1.0).abs() < 1e-14);
    }
    #[test]
    fn checked_quantile_tail_compositions_and_endpoints() {
        for p in [1e-300, 1e-100, 0.2, 0.5, 0.999, 1.0_f64.next_down()] {
            let probability = Dual2::<1> {
                val: p,
                d1: [p.min(1.0 - p)],
                d2: [[0.0]],
            };
            let q = try_inv_norm_cdf(probability).unwrap();
            let back = q.norm_cdf();
            assert!((back.val - p).abs() <= 3e-13 * p.min(1.0 - p).max(1e-300));
            assert!((back.d1[0] - probability.d1[0]).abs() <= 3e-13 * probability.d1[0]);
            assert!(back.d2[0][0].abs() <= 3e-12 * probability.d1[0]);
        }
        assert!(try_inv_norm_cdf_f64(1e-320).unwrap().is_finite());
        for p in [0.0, 1.0, f64::NAN, f64::INFINITY] {
            assert!(try_inv_norm_cdf_f64(p).is_err());
        }
        assert!(
            try_inv_norm_cdf(Dual2::<1> {
                val: 0.3,
                d1: [0.0],
                d2: [[f64::NAN]]
            })
            .is_err()
        );
    }
}

mod clayton_scaled {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_math::ClaytonCopula;

    fn close(got: f64, expected: f64, scale: f64) {
        assert!(
            (got - expected).abs() <= (5e-13 * scale).max(8.0 * f64::from_bits(1)),
            "{got:e} vs {expected:e} (scale {scale:e})"
        );
    }

    #[test]
    fn asymmetric_tails_and_near_one_keep_full_jets() {
        // 190-digit defining-formula differences at binary64 inputs, with relative
        // steps of 1e-55. Hessians are packed as tt, tu, tv, uu, uv, vv.
        for (inputs, expected) in [
            (
                [1.0, 1e-20, 0.5],
                [
                    (
                        1e-20,
                        [4.5665407498761016e-39, 1.0, 4e-40],
                        [
                            -2.0853685360000627e-37,
                            9.033081499752204e-19,
                            -1.8143421871728384e-38,
                            -2.0,
                            8e-20,
                            -1.6e-39,
                        ],
                    ),
                    (
                        1.0,
                        [9.033081499752204e-19, -2.0, 8e-20],
                        [
                            -4.079406257002604e-17,
                            88.33081499752204,
                            -3.588684374345677e-18,
                            6.0,
                            8.0,
                            -3.2e-19,
                        ],
                    ),
                ],
            ),
            (
                [1.0, 0.5, 1e-20],
                [
                    (
                        1e-20,
                        [4.5665407498761016e-39, 4e-40, 1.0],
                        [
                            -2.0853685360000627e-37,
                            -1.8143421871728384e-38,
                            9.033081499752204e-19,
                            -1.6e-39,
                            8e-20,
                            -2.0,
                        ],
                    ),
                    (
                        4e-40,
                        [-1.8143421871728384e-38, -1.6e-39, 8e-20],
                        [
                            8.2295939303878e-37,
                            7.177368748691354e-38,
                            -3.588684374345677e-18,
                            9.599999999999999e-39,
                            -3.2e-19,
                            8.0,
                        ],
                    ),
                ],
            ),
            (
                [1.0, 1.0 - 1e-12, 1.0 - 2e-12],
                [
                    (
                        0.9999999999970001,
                        [1.9999115140892555e-24, 0.9999999999960001, 0.999999999998],
                        [
                            -5.99960181781042e-36,
                            -1.9999557565477576e-12,
                            -9.999778782723787e-13,
                            -3.999911513103515e-12,
                            1.9999999999940001,
                            -1.9999557565557572e-12,
                        ],
                    ),
                    (
                        0.9999999999960001,
                        [
                            -1.9999557565477576e-12,
                            -3.999911513103515e-12,
                            1.9999999999940001,
                        ],
                        [
                            7.999646056327025e-24,
                            -5.999867269639273e-12,
                            0.9999999999910002,
                            2.3998938169083066e-23,
                            1.9999999999840004,
                            1.9999999999920002,
                        ],
                    ),
                ],
            ),
            (
                [0.005, 1e-10, 1.0 - 1e-12],
                [
                    (
                        9.999999999991087e-11,
                        [
                            2.0521357264864397e-21,
                            0.9999999999991043,
                            8.91250938133843e-11,
                        ],
                        [
                            -4.725217132604121e-20,
                            1.9732732829059042e-11,
                            -2.0521811242620976e-9,
                            -4.478436891201138e-5,
                            0.8957071928245082,
                            -9.740731692661897e-12,
                        ],
                    ),
                    (
                        0.9999999999991043,
                        [
                            1.9732732829059042e-11,
                            -4.478436891201138e-5,
                            0.8957071928245082,
                        ],
                        [
                            -4.338416072970173e-10,
                            -0.007970237140950192,
                            -19.733169360700852,
                            445604.47067451524,
                            44785359.6411851,
                            -0.0939028541317577,
                        ],
                    ),
                ],
            ),
        ] {
            check_full_jet(
                inputs,
                [1.0; 3],
                [0.0; 3],
                expected.map(|(value, g, h)| {
                    [value, g[0], g[1], g[2], h[0], h[1], h[2], h[3], h[4], h[5]]
                }),
            );
        }
    }

    #[test]
    fn independence_subnormal_unit_seeds_and_clamping() {
        for tiny in [1e-160, 1e-310, f64::from_bits(1)] {
            let u = Dual2::<1>::variable(tiny, 0);
            let v = Dual2::from_value(0.5);
            let copula = ClaytonCopula {
                theta: Dual2::from_value(0.0),
            };
            let c = copula.try_cdf(u, v).unwrap();
            close(c.val, tiny * 0.5, tiny);
            assert_eq!(c.d1, [0.5]);
            assert_eq!(c.d2, [[0.0]]);
            let q = copula.try_conditional_cdf_v_given_u(u, v).unwrap();
            assert_eq!(q.into_parts(), Dual2::from_value(0.5).into_parts());
            let reversed = copula.try_conditional_cdf_v_given_u(v, u).unwrap();
            close(reversed.val, tiny, tiny);
            assert_eq!(reversed.d1, [1.0]);
            assert_eq!(reversed.d2, [[0.0]]);

            let clamped = copula.cdf(u, v);
            assert_eq!(
                clamped.into_parts(),
                copula.cdf(Dual2::from_value(1e-14), v).into_parts()
            );
            assert_eq!(
                copula.conditional_cdf_v_given_u(u, v).into_parts(),
                q.into_parts()
            );
            let scalar = ClaytonCopula { theta: 0.0 };
            assert_eq!(
                c.val.to_bits(),
                scalar.try_cdf(tiny, 0.5).unwrap().to_bits()
            );
            let first = ClaytonCopula {
                theta: Dual::<1>::from_value(0.0),
            }
            .try_cdf(Dual::variable(tiny, 0), Dual::from_value(0.5))
            .unwrap();
            assert_eq!(first.val.to_bits(), c.val.to_bits());
            assert_eq!(first.d, [0.5]);
        }
    }

    #[test]
    fn independence_subnormal_full_jet_matches_decimal_reference() {
        let u0 = 1e-310_f64;
        let copula = ClaytonCopula {
            theta: Dual2::<3>::variable(0.0, 0),
        };
        let u = Dual2::variable(u0, 1);
        let v = Dual2::variable(0.5, 2);
        let c = copula.try_cdf(u, v).unwrap();
        // 150-digit complete-function references at the binary64 input.
        let g = [2.473847066072675e-308, 0.5, u0];
        let theta_v = u0 * u0.ln() * (1.0 + 0.5_f64.ln());
        let h = [
            [-5.435663256283639e-306, 247.03813301698828, theta_v],
            [247.03813301698828, 0.0, 1.0],
            [theta_v, 1.0, 0.0],
        ];
        close(c.val, 5e-311, u0);
        for i in 0..3 {
            close(c.d1[i], g[i], g[i].abs());
            for j in 0..3 {
                close(c.d2[i][j], h[i][j], h[i][j].abs());
            }
        }
        assert_eq!(c.d2[1][1], 0.0);
        assert_eq!(c.d2[2][2], 0.0);
        // Unlike the CDF jet, the conditional theta/u partial really overflows.
        assert!(copula.try_conditional_cdf_v_given_u(u, v).is_err());
        let q = copula
            .try_conditional_cdf_v_given_u(Dual2::variable(1e-160, 1), v)
            .unwrap();
        assert_eq!(q.d1[1], 0.0);
        assert_eq!(q.d2[1][1], 0.0);
        close(q.d2[0][1], 0.5 * 0.5_f64.ln() / 1e-160, 1e160);

        let guard = TapeScope::guard_with_hessian();
        let roots = TapeScope::with_active(|t| [t.input(0.0), t.input(u0), t.input(0.5)]);
        let rc = ClaytonCopula { theta: roots[0] }
            .try_cdf(roots[1], roots[2])
            .unwrap();
        let rq = ClaytonCopula {
            theta: TapeVar::from_f64(0.0),
        }
        .try_conditional_cdf_v_given_u(roots[1], roots[2])
        .unwrap();
        let tape = guard.stop().unwrap();
        assert_eq!(rc.val.to_bits(), c.val.to_bits());
        let (_, gradient, hessian) = tape.value_grad_and_hessian(&rc, &roots);
        for i in 0..3 {
            close(gradient[i], g[i], g[i].abs());
            for j in 0..3 {
                close(hessian[i][j], h[i][j], h[i][j].abs());
            }
        }
        let (value, gradient, hessian) = tape.value_grad_and_hessian(&rq, &roots);
        assert_eq!(value, 0.5);
        assert_eq!(gradient, [0.0, 0.0, 1.0]);
        assert_eq!(hessian, [[0.0; 3]; 3]);
    }

    #[test]
    fn small_positive_theta_tiny_probabilities_keep_complete_jets() {
        // 150-digit decimal references, including the conditional log-u jet.
        for (tiny, cv, cu, cuu, qu, quu) in [
            (
                1e-160,
                5.0127609643657085e-161,
                0.5012726346446299,
                -3.461802651657879e154,
                -3.461802651657879e-6,
                -1.0710482776236489e-11,
            ),
            (
                1e-310,
                5.024711167493e-311,
                0.5024676586689717,
                -3.4580911295351423e304,
                -3.4580911295351316e-6,
                -1.0781342036318335e-11,
            ),
        ] {
            let copula = ClaytonCopula {
                theta: Dual2::<1>::from_value(1e-5),
            };
            let v = Dual2::from_value(0.5);
            let c = copula.try_cdf(Dual2::variable(tiny, 0), v).unwrap();
            close(c.val, cv, cv);
            close(c.d1[0], cu, cu);
            close(c.d2[0][0], cuu, cuu.abs());
            let log_u = Dual2 {
                val: tiny,
                d1: [tiny],
                d2: [[tiny]],
            };
            let q = copula.try_conditional_cdf_v_given_u(log_u, v).unwrap();
            close(q.val, cu, cu);
            close(q.d1[0], qu, qu.abs());
            // The log-u curvature cancels two order-1e-6 contributions.
            close(q.d2[0][0], quu, qu.abs());
        }
    }

    #[test]
    fn positive_theta_scaled_dual_and_tape_jets_agree() {
        for tiny in [1e-160, 1e-310] {
            let t = Dual2::<3>::variable(1.0, 0);
            let u = Dual2::variable(0.0, 1).exp() * tiny;
            let v = Dual2::variable(0.0, 2).exp() * tiny;
            let copula = ClaytonCopula { theta: t };
            let c = copula.try_cdf(u, v).unwrap();
            let q = copula.try_conditional_cdf_v_given_u(u, v).unwrap();
            let l = std::f64::consts::LN_2;
            // At theta=1 and u=v=tiny, omitted corrections are O(tiny).
            let expected = [
                Dual2 {
                    val: tiny * 0.5,
                    d1: [tiny * (0.5 * l), tiny * 0.25, tiny * 0.25],
                    d2: [
                        [
                            tiny * (0.5 * (l * l - 2.0 * l)),
                            tiny * (0.25 * l),
                            tiny * (0.25 * l),
                        ],
                        [tiny * (0.25 * l), 0.0, tiny * 0.25],
                        [tiny * (0.25 * l), tiny * 0.25, 0.0],
                    ],
                },
                Dual2 {
                    val: 0.25,
                    d1: [0.25 * l, -0.25, 0.25],
                    d2: [
                        [
                            0.25 * (l * l - 2.0 * l),
                            -0.25 * (0.5 + l),
                            0.25 * (0.5 + l),
                        ],
                        [-0.25 * (0.5 + l), 0.125, -0.125],
                        [0.25 * (0.5 + l), -0.125, 0.125],
                    ],
                },
            ];
            let guard = TapeScope::guard_with_hessian();
            let roots = TapeScope::with_active(|t| [t.input(1.0), t.input(0.0), t.input(0.0)]);
            let reverse_copula = ClaytonCopula { theta: roots[0] };
            let ru = roots[1].exp() * tiny;
            let rv = roots[2].exp() * tiny;
            let rc = reverse_copula.try_cdf(ru, rv).unwrap();
            let rq = reverse_copula
                .try_conditional_cdf_v_given_u(ru, rv)
                .unwrap();
            let tape = guard.stop().unwrap();
            let scalar = ClaytonCopula { theta: 1.0 };
            for (got, reverse, want, primal, scale) in [
                (
                    c,
                    rc,
                    expected[0],
                    scalar.try_cdf(tiny, tiny).unwrap(),
                    tiny,
                ),
                (
                    q,
                    rq,
                    expected[1],
                    scalar.try_conditional_cdf_v_given_u(tiny, tiny).unwrap(),
                    1.0,
                ),
            ] {
                assert!(got.all_lanes_finite());
                assert_eq!(got.val.to_bits(), primal.to_bits());
                assert_eq!(reverse.val.to_bits(), primal.to_bits());
                close(got.val, want.val, scale);
                let (_, gradient, hessian) = tape.value_grad_and_hessian(&reverse, &roots);
                for i in 0..3 {
                    close(got.d1[i], want.d1[i], scale);
                    close(gradient[i], want.d1[i], scale);
                    for j in 0..3 {
                        close(got.d2[i][j], want.d2[i][j], scale);
                        close(hessian[i][j], want.d2[i][j], scale);
                    }
                }
            }
        }
    }
    // Packed references: value, theta/u/v gradient, tt/tu/tv/uu/uv/vv Hessian.
    fn check_full_jet(
        inputs: [f64; 3],
        slopes: [f64; 3],
        curves: [f64; 3],
        expected: [[f64; 10]; 2],
    ) {
        let forward_inputs = core::array::from_fn(|i| {
            let mut x = Dual2::<3>::from_value(inputs[i]);
            x.d1[i] = slopes[i];
            x.d2[i][i] = curves[i];
            x
        });
        let [theta, u, v] = forward_inputs;
        let copula = ClaytonCopula { theta };
        let forward = [
            copula.try_cdf(u, v),
            copula.try_conditional_cdf_v_given_u(u, v),
        ];
        let guard = TapeScope::guard_with_hessian();
        let roots = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0), t.input(0.0)]);
        let [theta, u, v] = core::array::from_fn(|i| {
            inputs[i] + roots[i] * slopes[i] + roots[i] * (roots[i] * 0.5) * curves[i]
        });
        let copula = ClaytonCopula { theta };
        let reverse = [
            copula.try_cdf(u, v).unwrap(),
            copula.try_conditional_cdf_v_given_u(u, v).unwrap(),
        ];
        let tape = guard.stop().unwrap();
        let scalar = ClaytonCopula { theta: inputs[0] };
        let primals = [
            scalar.try_cdf(inputs[1], inputs[2]).unwrap(),
            scalar
                .try_conditional_cdf_v_given_u(inputs[1], inputs[2])
                .unwrap(),
        ];
        for (k, ((got, reverse), want)) in
            forward.into_iter().zip(reverse).zip(expected).enumerate()
        {
            let (value, gradient, hessian) = tape.value_grad_and_hessian(&reverse, &roots);
            assert_eq!(value.to_bits(), primals[k].to_bits());
            let mut actual = [0.0; 10];
            actual[0] = value;
            actual[1..4].copy_from_slice(&gradient);
            for (n, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
                .into_iter()
                .enumerate()
            {
                actual[n + 4] = hessian[i][j];
                assert_eq!(hessian[i][j], hessian[j][i]);
            }
            for (n, (&actual, &want)) in actual.iter().zip(&want).enumerate() {
                if want.is_infinite() {
                    assert_eq!(actual, want, "{inputs:?}, output {k}, entry {n}");
                } else {
                    assert!(
                        actual.is_finite(),
                        "{inputs:?}, output {k}, entry {n}: {actual}"
                    );
                    close(actual, want, want.abs());
                }
            }
            if want.iter().any(|x| x.is_infinite()) {
                assert_eq!(
                    got.unwrap_err(),
                    ql_math::solvers::MathError::NonFiniteEvaluation
                );
                continue;
            }
            let got = got.unwrap();
            assert_eq!(got.val.to_bits(), value.to_bits());
            for i in 0..3 {
                close(got.d1[i], want[i + 1], want[i + 1].abs());
            }
            for (n, (i, j)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
                .into_iter()
                .enumerate()
            {
                close(got.d2[i][j], want[n + 4], want[n + 4].abs());
                assert_eq!(got.d2[i][j], got.d2[j][i]);
            }
        }
    }

    #[test]
    fn full_range_tails_match_independent_oracle() {
        // 150-digit defining-CDF Taylor coefficients, differentiated once more
        // in u for Q; exact rational accumulation retains cancelling tiny terms.
        for (inputs, expected) in [
            (
                [0.5, 1e-310, 0.5],
                [
                    [
                        1e-310,
                        0.0,
                        1.0,
                        0.0,
                        -0.0,
                        8.85714715672796e-153,
                        -0.0,
                        -6.213203435596435e+154,
                        4.242640687119279e-155,
                        -0.0,
                    ],
                    [
                        1.0,
                        8.85714715672796e-153,
                        -6.213203435596435e+154,
                        4.242640687119279e-155,
                        -6.313087450415425e-150,
                        4.4161471714928006e+157,
                        -3.0226335707830166e-152,
                        f64::INFINITY,
                        2.121320343559646e+155,
                        -1.2727922061357837e-154,
                    ],
                ],
            ),
            (
                [0.5, 0.5, 1e-310],
                [
                    [
                        1e-310,
                        0.0,
                        0.0,
                        1.0,
                        -0.0,
                        -0.0,
                        8.85714715672796e-153,
                        -0.0,
                        4.242640687119279e-155,
                        -6.213203435596435e+154,
                    ],
                    [
                        0.0,
                        -0.0,
                        -0.0,
                        4.242640687119279e-155,
                        0.0,
                        0.0,
                        -3.0226335707830166e-152,
                        0.0,
                        -1.2727922061357837e-154,
                        2.121320343559646e+155,
                    ],
                ],
            ),
            (
                [0.5, 1e-200, 0.999999999999],
                [
                    [
                        1e-200,
                        4.60506831170557e-310,
                        1.0,
                        1.0000000000015e-300,
                        -2.1207123293505e-307,
                        6.897602688775554e-110,
                        -4.605170185994989e-298,
                        -7.499834087104714e+87,
                        1.50000000000225e-100,
                        -1.5000000000037498e-300,
                    ],
                    [
                        1.0,
                        6.897602688775554e-110,
                        -7.499834087104714e+87,
                        1.50000000000225e-100,
                        -3.171858357402339e-107,
                        3.433801676213568e+90,
                        -6.897755278992469e-98,
                        3.7499170435523566e+287,
                        7.50000000001125e+99,
                        -2.250000000005625e-100,
                    ],
                ],
            ),
            (
                [1.0, 1e-310, 0.5],
                [
                    [
                        1e-310,
                        0.0,
                        1.0,
                        0.0,
                        -0.0,
                        1.4258301689340642e-307,
                        -0.0,
                        -2.0,
                        8e-310,
                        -0.0,
                    ],
                    [
                        1.0,
                        1.4258301689340642e-307,
                        -2.0,
                        8e-310,
                        -1.0164954135092185e-304,
                        1423.8301689340685,
                        -5.700865853180736e-307,
                        6.0,
                        8.0,
                        -3.19999999999999e-309,
                    ],
                ],
            ),
            (
                [1.0, 0.5, 1e-310],
                [
                    [
                        1e-310,
                        0.0,
                        0.0,
                        1.0,
                        -0.0,
                        -0.0,
                        1.4258301689340642e-307,
                        -0.0,
                        8e-310,
                        -2.0,
                    ],
                    [
                        0.0,
                        -0.0,
                        -0.0,
                        8e-310,
                        0.0,
                        0.0,
                        -5.700865853180736e-307,
                        0.0,
                        -3.19999999999999e-309,
                        8.0,
                    ],
                ],
            ),
            (
                [1.0, 1e-200, 0.999999999999],
                [
                    [
                        1e-200,
                        0.0,
                        1.0,
                        0.0,
                        -0.0,
                        9.200136844630641e-210,
                        -0.0,
                        -1.999955756561757e-12,
                        2.000000000004e-200,
                        -0.0,
                    ],
                    [
                        1.0,
                        9.200136844630641e-210,
                        -1.999955756561757e-12,
                        2.000000000004e-200,
                        -4.232214522078647e-207,
                        9.180137287065024e-10,
                        -9.200340371994562e-198,
                        5.999734542306764e-24,
                        2.000000000004,
                        -4.0000000000119995e-200,
                    ],
                ],
            ),
            (
                [2.0, 1e-310, 0.5],
                [
                    [
                        1e-310,
                        0.0,
                        1.0,
                        0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        -8.99999999999997e-310,
                        0.0,
                        -0.0,
                    ],
                    [
                        1.0,
                        0.0,
                        -8.99999999999997e-310,
                        0.0,
                        -0.0,
                        6.412894643286649e-307,
                        -0.0,
                        -9.0,
                        4.799999999999985e-309,
                        -0.0,
                    ],
                ],
            ),
            (
                [2.0, 0.5, 1e-310],
                [
                    [
                        1e-310,
                        0.0,
                        0.0,
                        1.0,
                        -0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        0.0,
                        -8.99999999999997e-310,
                    ],
                    [
                        0.0,
                        -0.0,
                        -0.0,
                        0.0,
                        0.0,
                        0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        4.799999999999985e-309,
                    ],
                ],
            ),
            (
                [2.0, 1e-200, 0.999999999999],
                [
                    [
                        1e-200,
                        0.0,
                        1.0,
                        0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        -5.999867269688271e-212,
                        0.0,
                        -0.0,
                    ],
                    [
                        1.0,
                        0.0,
                        -5.999867269688271e-212,
                        0.0,
                        -0.0,
                        2.7580410976340095e-209,
                        -0.0,
                        -5.999867269688271e-12,
                        6.000000000017999e-200,
                        -0.0,
                    ],
                ],
            ),
            (
                [3.5, 1e-310, 0.5],
                [
                    [1e-310, 0.0, 1.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0],
                    [1.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0],
                ],
            ),
            (
                [3.5, 0.5, 1e-310],
                [
                    [1e-310, 0.0, 0.0, 1.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0],
                    [0.0, -0.0, -0.0, 0.0, 0.0, 0.0, -0.0, 0.0, -0.0, 0.0],
                ],
            ),
            (
                [3.5, 1e-200, 0.999999999999],
                [
                    [1e-200, 0.0, 1.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0],
                    [
                        1.0,
                        0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        0.0,
                        -0.0,
                        -3.937412895736e-311,
                        0.0,
                        -0.0,
                    ],
                ],
            ),
            (
                [10.0, 1e-310, 0.5],
                [
                    [1e-310, 0.0, 1.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0],
                    [1.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0],
                ],
            ),
            (
                [10.0, 0.5, 1e-310],
                [
                    [1e-310, 0.0, 0.0, 1.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0],
                    [0.0, -0.0, -0.0, 0.0, 0.0, 0.0, -0.0, 0.0, -0.0, 0.0],
                ],
            ),
            (
                [10.0, 1e-200, 0.999999999999],
                [
                    [1e-200, 0.0, 1.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0],
                    [1.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0, 0.0, -0.0],
                ],
            ),
        ] {
            check_full_jet(inputs, [1.0; 3], [0.0; 3], expected);
        }
        // The theta=1/2 unit Q_uu genuinely exceeds f64::MAX. Scaled seeds
        // make the complete three-input forward jet finite as well.
        let (inputs, slopes, expected) = (
            [0.5, 1e-310, 0.5],
            [1.0, 9.999999999999986e-156, 1.0],
            [
                [
                    1e-310,
                    0.0,
                    9.999999999999986e-156,
                    0.0,
                    -0.0,
                    8.857147156727947e-308,
                    -0.0,
                    -6.213203435596418e-156,
                    4.2426406871193e-310,
                    -0.0,
                ],
                [
                    1.0,
                    8.85714715672796e-153,
                    -0.6213203435596426,
                    4.242640687119279e-155,
                    -6.313087450415425e-150,
                    441.61471714927944,
                    -3.0226335707830166e-152,
                    3.106601717798218e+154,
                    2.121320343559643,
                    -1.2727922061357837e-154,
                ],
            ],
        );
        check_full_jet(inputs, slopes, [0.0; 3], expected);
    }

    #[test]
    fn cutoff_is_c2_for_cdf_and_conditional() {
        let (inputs, expected) = (
            [0.15533373363990297, 0.2, 0.7],
            [
                [
                    0.15123789454425818,
                    0.06494520673623899,
                    0.7240655238764901,
                    0.17029335595280523,
                    -0.0879433227169681,
                    0.15687959600997375,
                    -0.17644061443189993,
                    -0.17768616998578918,
                    0.9419381888406296,
                    -0.05953028279048185,
                ],
                [
                    0.7240655238764901,
                    0.15687959600997375,
                    -0.17768616998578918,
                    0.9419381888406296,
                    0.015152924928216748,
                    -1.0443956526571534,
                    -0.361051063001415,
                    0.7998944409272186,
                    0.4693433639107078,
                    -0.16452800680899507,
                ],
            ],
        );
        let cutoff: f64 = inputs[0];
        let log_scale = inputs[1].ln().abs().max(inputs[2].ln().abs());
        assert!(cutoff.next_down() * log_scale <= 0.25);
        assert!(cutoff.next_up() * log_scale > 0.25);
        for t in [cutoff.next_down(), cutoff, cutoff.next_up()] {
            check_full_jet([t, inputs[1], inputs[2]], [1.0; 3], [0.0; 3], expected);
        }
    }

    #[test]
    fn subnormal_theta_keeps_probability_curvature() {
        // Binary64 theta is 9.99988867182683e-321, not exactly decimal 1e-320.
        let (inputs, expected) = (
            [1e-320, 1e-160, 0.5],
            [
                [
                    5e-161,
                    1.2768242921665458e-158,
                    0.5,
                    1e-160,
                    -1.4522842558732353e-156,
                    127.33585562637461,
                    -1.1304875644573815e-158,
                    -3.4656973193950517e-161,
                    1.0,
                    -0.0,
                ],
                [
                    0.5,
                    127.33585562637461,
                    -3.4656973193950517e-161,
                    1.0,
                    -14444.242905429222,
                    -3.4657359027997265e+159,
                    -112.7419036262981,
                    0.3465697319395052,
                    3.0684940330367268e-161,
                    -7.34819e-318,
                ],
            ],
        );
        check_full_jet(inputs, [1.0; 3], [0.0; 3], expected);
    }
    #[test]
    fn huge_theta_unit_and_curved_full_jets() {
        // At u=v=1/2, terms containing 2^-theta are below binary64 even after
        // rescaling. These closed forms were checked with the 150-digit oracle.
        for t in [1e8, 1e16, 1e155, 1e300] {
            let log2 = std::f64::consts::LN_2;
            let et = log2 / t;
            let c = 0.5 * (-et).exp();
            let ct = c * et / t;
            let ctt = ct * ((et - 2.0) / t);
            let curvature = c * (t + 1.0);
            let qtu = -c * (1.0 + (1.0 + 1.0 / t) * et);
            check_full_jet(
                [t, 0.5, 0.5],
                [1.0; 3],
                [0.0; 3],
                [
                    [c, ct, c, c, ctt, ct, ct, -curvature, curvature, -curvature],
                    [
                        c,
                        ct,
                        -curvature,
                        curvature,
                        ctt,
                        qtu,
                        -qtu,
                        3.0 * curvature,
                        -curvature,
                        -curvature,
                    ],
                ],
            );
            // Same local seeds as theta=t*exp(x), u=v=exp(y)/2, including d2.
            // In particular, t=1e300 recovers theta derivatives that underflow
            // with unit seeds, without ever forming t².
            let ct = c * et;
            let ctt = c * (et * et - et);
            let diag = c * (1.0 - t) * 0.25;
            let mixed = curvature * 0.25;
            let qtu = -c * 0.5 * (t + (1.0 + 1.0 / t) * log2);
            check_full_jet(
                [t, 0.5, 0.5],
                [t, 0.5, 0.5],
                [t, 0.5, 0.5],
                [
                    [
                        c,
                        ct,
                        c * 0.5,
                        c * 0.5,
                        ctt,
                        ct * 0.5,
                        ct * 0.5,
                        diag,
                        mixed,
                        diag,
                    ],
                    [
                        c,
                        ct,
                        -curvature * 0.5,
                        curvature * 0.5,
                        ctt,
                        qtu,
                        -qtu,
                        mixed,
                        -mixed,
                        mixed,
                    ],
                ],
            );
            for [u, v] in [[0.2, 0.7], [0.7, 0.2]] {
                for curved in [false, true] {
                    let mut expected = [[0.0; 10]; 2];
                    let (index, value) = if u < v { (1, u) } else { (2, v) };
                    expected[0][0] = value;
                    expected[0][index + 1] = if curved { value } else { 1.0 };
                    expected[0][if index == 1 { 7 } else { 9 }] = if curved { value } else { 0.0 };
                    expected[1][0] = if u < v { 1.0 } else { 0.0 };
                    check_full_jet(
                        [t, u, v],
                        if curved { [t, u, v] } else { [1.0; 3] },
                        if curved { [t, u, v] } else { [0.0; 3] },
                        expected,
                    );
                }
            }
        }
    }

    #[test]
    fn unchecked_negative_theta_truncates_outside_support() {
        fn pack(x: Dual2<3>) -> [f64; 10] {
            [
                x.val, x.d1[0], x.d1[1], x.d1[2], x.d2[0][0], x.d2[0][1], x.d2[0][2], x.d2[1][1],
                x.d2[1][2], x.d2[2][2],
            ]
        }
        fn seed<T: Real>(inputs: [f64; 3], roots: [T; 3], curved: bool) -> [T; 3] {
            if !curved {
                return core::array::from_fn(|i| roots[i] + inputs[i]);
            }
            let slopes = [[1.0, 0.25, -0.5], [0.125, 1.0, 0.25], [-0.25, 0.5, 1.0]];
            let curves = [
                [
                    [0.5, -0.125, 0.0625],
                    [-0.125, 0.25, 0.1875],
                    [0.0625, 0.1875, -0.25],
                ],
                [
                    [-0.25, 0.0625, -0.125],
                    [0.0625, 0.5, 0.25],
                    [-0.125, 0.25, 0.125],
                ],
                [
                    [0.125, -0.25, 0.1875],
                    [-0.25, -0.125, 0.0625],
                    [0.1875, 0.0625, 0.375],
                ],
            ];
            core::array::from_fn(|a| {
                let mut x = T::from_f64(inputs[a]);
                for i in 0..3 {
                    x += roots[i] * slopes[a][i];
                    for j in 0..3 {
                        x += roots[i] * roots[j] * (0.5 * curves[a][i][j]);
                    }
                }
                x
            })
        }
        let check_seeded = |inputs: [f64; 3], expected: [[f64; 10]; 2], relative: f64, curved| {
            let roots = core::array::from_fn(|i| Dual2::<3>::variable(0.0, i));
            let [theta, u, v] = seed(inputs, roots, curved);
            let copula = ClaytonCopula { theta };
            let forward = [copula.cdf(u, v), copula.conditional_cdf_v_given_u(u, v)];
            assert!(copula.try_cdf(u, v).is_err());
            assert!(copula.try_conditional_cdf_v_given_u(u, v).is_err());
            let scalar = ClaytonCopula { theta: inputs[0] };
            let primals = [
                scalar.cdf(inputs[1], inputs[2]),
                scalar.conditional_cdf_v_given_u(inputs[1], inputs[2]),
            ];
            assert!(scalar.try_cdf(inputs[1], inputs[2]).is_err());
            assert!(
                scalar
                    .try_conditional_cdf_v_given_u(inputs[1], inputs[2])
                    .is_err()
            );
            let constants = ClaytonCopula {
                theta: Dual2::<3>::from_value(inputs[0]),
            };
            let (u, v) = (Dual2::from_value(inputs[1]), Dual2::from_value(inputs[2]));
            let unseeded = [
                constants.cdf(u, v),
                constants.conditional_cdf_v_given_u(u, v),
            ];
            let guard = TapeScope::guard_with_hessian();
            let roots = TapeScope::with_active(|t| [t.input(0.0), t.input(0.0), t.input(0.0)]);
            let [theta, u, v] = seed(inputs, roots, curved);
            let copula = ClaytonCopula { theta };
            let reverse = [copula.cdf(u, v), copula.conditional_cdf_v_given_u(u, v)];
            assert!(copula.try_cdf(u, v).is_err());
            assert!(copula.try_conditional_cdf_v_given_u(u, v).is_err());
            let tape = guard.stop().unwrap();
            for k in 0..2 {
                let (value, gradient, hessian) = tape.value_grad_and_hessian(&reverse[k], &roots);
                assert_eq!(forward[k].val.to_bits(), primals[k].to_bits());
                assert_eq!(unseeded[k].val.to_bits(), primals[k].to_bits());
                assert_eq!(value.to_bits(), primals[k].to_bits());
                let reverse = [
                    value,
                    gradient[0],
                    gradient[1],
                    gradient[2],
                    hessian[0][0],
                    hessian[0][1],
                    hessian[0][2],
                    hessian[1][1],
                    hessian[1][2],
                    hessian[2][2],
                ];
                for actual in [pack(forward[k]), reverse] {
                    for (n, (got, want)) in actual.into_iter().zip(expected[k]).enumerate() {
                        // The unchanged small jet can retain roundoff at analytic zeros.
                        let absolute = if want == 0.0 && expected[k][0] != 0.0 {
                            8.0 * f64::EPSILON
                        } else {
                            8.0 * f64::from_bits(1)
                        };
                        assert!(
                            (got - want).abs() <= (relative * want.abs()).max(absolute),
                            "{inputs:?}, output {k}, entry {n}: {got:e} vs {want:e}"
                        );
                        if expected[k][0] == 0.0 {
                            assert_eq!(got, 0.0);
                        }
                    }
                }
                for i in 0..3 {
                    for j in 0..3 {
                        assert_eq!(forward[k].d2[i][j], forward[k].d2[j][i]);
                        assert_eq!(hessian[i][j], hessian[j][i]);
                    }
                }
            }
        };

        let check = |inputs, expected, relative| check_seeded(inputs, expected, relative, false);

        // Independence coefficients retain the nonzero O(theta) probability lanes.
        // All decimal references below were checked against the defining CDF and
        // its u derivative with 150-digit mpmath, at the exact binary64 inputs.
        for t in [-1e-320, -1e-300, -1e-20] {
            let expected = [
                [
                    0.13999999999999999,
                    0.08036646480664246,
                    0.7,
                    0.2,
                    -0.1118754777810224,
                    0.1521598632760996,
                    -0.2070783470487594,
                    -1.2483623037855633 * t,
                    1.0,
                    -0.45983940355260017 * t,
                ],
                [
                    0.7,
                    0.1521598632760996,
                    -1.2483623037855633 * t,
                    1.0,
                    0.04669212681026805,
                    -1.2483623037855633,
                    -0.39206667918252947,
                    6.2418115189278165 * t,
                    3.2166252803063378 * t,
                    -0.870625589191572 * t,
                ],
            ];
            check([t, 0.2, 0.7], expected, 5e-13);
        }
        for (inputs, expected) in [
            (
                [-0.15533373363990297, 0.2, 0.7],
                [
                    [
                        0.12604347685431572,
                        0.10019899357188136,
                        0.677074233751632,
                        0.23500676446897692,
                        -0.14551489698201542,
                        0.1420379102435956,
                        -0.24510760941730422,
                        0.21260532946350594,
                        1.0663049509410232,
                        0.08653077371635026,
                    ],
                    [
                        0.677074233751632,
                        0.1420379102435956,
                        0.21260532946350594,
                        1.0663049509410232,
                        0.08461897382941987,
                        -1.5014169784855338,
                        -0.4737118014163208,
                        -1.1736682204362683,
                        -0.5549139219328241,
                        0.083798040931282,
                    ],
                ],
            ),
            (
                [-0.5601775147155688, 0.64, 0.81],
                [
                    [
                        0.48592951497804987,
                        0.06904644940851482,
                        0.8859195508104764,
                        0.7987267450658491,
                        -0.04775727809426467,
                        -0.18862074271234516,
                        -0.3582094820998047,
                        0.10155929797853766,
                        0.6404668596786762,
                        0.14373046257376812,
                    ],
                    [
                        0.8859195508104764,
                        -0.18862074271234516,
                        0.10155929797853766,
                        0.6404668596786762,
                        0.24576080212168255,
                        -0.04290000687008647,
                        0.9415938008023202,
                        -0.25076485630448575,
                        -0.580677485441815,
                        -0.4744702584151634,
                    ],
                ],
            ),
        ] {
            let [cutoff, u, v]: [f64; 3] = inputs;
            let scale = u.ln().abs().max(v.ln().abs());
            assert!(cutoff.next_down().abs() * scale > 0.25);
            assert!(cutoff.next_up().abs() * scale <= 0.25);
            for t in [cutoff.next_down(), cutoff, cutoff.next_up()] {
                check([t, u, v], expected, 5e-13);
            }
        }

        // Closed forms supply the probability jets; independent references supply
        // theta, theta/theta, theta/u and theta/v, without freezing theta seeds.
        for (inputs, theta_jets) in [
            (
                [-0.5, 0.64, 0.81],
                [
                    [
                        0.06626716428163665,
                        -0.04466337223446445,
                        -0.1745128261271675,
                        -0.3383405675785232,
                    ],
                    [
                        -0.1745128261271675,
                        0.22359412715973043,
                        -0.0856349565397835,
                        0.8543808042980158,
                    ],
                ],
            ),
            (
                [-0.5, 0.9, 0.9],
                [
                    [
                        0.009968690160565718,
                        -0.0021265527284576747,
                        -0.09935000328909958,
                        -0.09935000328909958,
                    ],
                    [
                        -0.09935000328909958,
                        0.03253287726457999,
                        -0.008281719474386127,
                        0.9875321082656032,
                    ],
                ],
            ),
            (
                [-0.5, 0.999999999999, 0.8],
                [
                    [
                        1.995812446135991e-13,
                        -4.453526769899851e-14,
                        -0.1995856597916964,
                        -9.932709780313072e-13,
                    ],
                    [
                        -0.1995856597916964,
                        0.04453625291772885,
                        -0.01777791241836043,
                        0.9932929513798792,
                    ],
                ],
            ),
            (
                [-1.0, 0.64, 0.81],
                [
                    [
                        0.09697931774986983,
                        -0.08440846124450219,
                        -0.352220593589352,
                        -0.587786664902119,
                    ],
                    [
                        -0.352220593589352,
                        0.5550785365478569,
                        0.6597222222222219,
                        2.222222222222222,
                    ],
                ],
            ),
            (
                [-1.0, 0.9, 0.9],
                [
                    [
                        0.011134087132719532,
                        -0.002553751948499072,
                        -0.11778303565638343,
                        -0.11778303565638343,
                    ],
                    [
                        -0.11778303565638343,
                        0.04170806132023172,
                        0.13888888888888884,
                        1.25,
                    ],
                ],
            ),
            (
                [-1.0, 0.999999999999, 0.8],
                [
                    [
                        2.2313861499514561e-13,
                        -4.979194298565776e-14,
                        -0.2231435513144597,
                        -1.2499723478506293e-12,
                    ],
                    [
                        -0.2231435513144597,
                        0.049793044493786756,
                        0.25000000000056244,
                        1.2500000000015623,
                    ],
                ],
            ),
            (
                [-2.0, 0.64, 0.81],
                [
                    [
                        0.4518061468889531,
                        -1.5962289113275034,
                        -6.685901519101825,
                        -9.206259037240404,
                    ],
                    [
                        -6.685901519101825,
                        50.01220084685708,
                        183.10541465258765,
                        257.1536257316328,
                    ],
                ],
            ),
            (
                [-2.0, 0.9, 0.9],
                [
                    [
                        0.014283029324612862,
                        -0.00387634180002867,
                        -0.1735039732774095,
                        -0.1735039732774095,
                    ],
                    [
                        -0.1735039732774095,
                        0.0738072570733036,
                        0.7302298718211312,
                        2.193013334353491,
                    ],
                ],
            ),
            (
                [-2.0, 0.999999999999, 0.8],
                [
                    [
                        2.7892326874442366e-13,
                        -6.22399287324099e-14,
                        -0.27892943914405793,
                        -1.9111195207480305e-12,
                    ],
                    [
                        -0.27892943914405793,
                        0.06224130561790885,
                        1.2958500581866728,
                        1.9111617989404543,
                    ],
                ],
            ),
            (
                [-2.0, 0.99999999999999, 0.8],
                [
                    [
                        2.7870649702387474e-15,
                        -6.219155752025673e-16,
                        -0.27892943914277507,
                        -1.9096342496590216e-14,
                    ],
                    [
                        -0.27892943914277507,
                        0.06224130561641178,
                        1.295850058178452,
                        1.9111617989285723,
                    ],
                ],
            ),
            (
                [-2.0, 0.8, 0.99999999999999],
                [
                    [
                        2.7870649702387474e-15,
                        -6.219155752025673e-16,
                        -1.9096342496590216e-14,
                        -0.27892943914277507,
                    ],
                    [
                        -1.9096342496590216e-14,
                        7.745056894600697e-15,
                        6.725649534621736e-14,
                        1.9111617989285723,
                    ],
                ],
            ),
        ] {
            let [t, u, v] = inputs;
            let mut expected = if t == -0.5 {
                let (su, sv) = (u.sqrt(), v.sqrt());
                let base = su + sv - 1.0;
                let q = base / su;
                let uu = (1.0 - v) / ((1.0 + sv) * 2.0 * u * su);
                let vv = (1.0 - u) / ((1.0 + su) * 2.0 * v * sv);
                let uv = 0.5 / (su * sv);
                [
                    [base * base, 0.0, q, base / sv, 0.0, 0.0, 0.0, uu, uv, vv],
                    [
                        q,
                        0.0,
                        uu,
                        uv,
                        0.0,
                        0.0,
                        0.0,
                        -1.5 * uu / u,
                        -0.5 * uv / u,
                        -0.5 * uv / v,
                    ],
                ]
            } else if t == -1.0 {
                [
                    [u + v - 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            } else {
                let base = u * u + v * v - 1.0;
                let c = base.sqrt();
                let um1 = (u - 1.0) * (u + 1.0);
                let vm1 = (v - 1.0) * (v + 1.0);
                let uu = vm1 / (base * c);
                let vv = um1 / (base * c);
                let uv = -u * v / (base * c);
                [
                    [c, 0.0, u / c, v / c, 0.0, 0.0, 0.0, uu, uv, vv],
                    [
                        u / c,
                        0.0,
                        uu,
                        uv,
                        0.0,
                        0.0,
                        0.0,
                        -3.0 * u * uu / base,
                        v * (2.0 * u * u - vm1) / (base * base * c),
                        u * (2.0 * v * v - um1) / (base * base * c),
                    ],
                ]
            };
            for (jet, theta_jet) in expected.iter_mut().zip(theta_jets) {
                for (n, value) in [1, 4, 5, 6].into_iter().zip(theta_jet) {
                    jet[n] = value;
                }
            }
            check(inputs, expected, 5e-13);
        }

        // B is about 1e-12; support and cancelling theta curvature retain precision.
        check(
            [-0.5, 0.25, 0.250000000001],
            [
                [
                    9.999557570471277e-25,
                    2.7725273876935366e-12,
                    1.999955756557757e-12,
                    1.999955756553757e-12,
                    3.8436241107442792,
                    2.772588722020283,
                    2.772588722014738,
                    1.999999999996,
                    1.999999999996,
                    1.9999999999880003,
                ],
                [
                    1.999955756557757e-12,
                    2.772588722020283,
                    1.999999999996,
                    1.999999999996,
                    -579.1645687857019,
                    -217.04834590272387,
                    -211.50316845826032,
                    -11.999999999976001,
                    -3.999999999992,
                    -3.9999999999760005,
                ],
            ],
            5e-14,
        );

        // Exact support-side reproducers and 180-digit unit/full-curved references.
        check([-1.0, 0.88, 0.12_f64.next_down()], [[0.0; 10]; 2], 0.0);
        for (inputs, unit, curved) in [
            (
                [-1.0, 0.69, 0.3100000000000001],
                [
                    [
                        5.551115123125783e-17,
                        0.619100664425585,
                        1.0,
                        1.0,
                        -44.58738724931538,
                        -37.05888406884621,
                        -36.2587647687341,
                        0.0,
                        0.0,
                        0.0,
                    ],
                    [
                        1.0,
                        -37.05888406884621,
                        0.0,
                        0.0,
                        2.2305452172896504e+16,
                        1.8014398509481982e+16,
                        1.8014398509481984e+16,
                        0.0,
                        0.0,
                        0.0,
                    ],
                ],
                [
                    [
                        5.551115123125783e-17,
                        0.49410066442558503,
                        1.6547751661063963,
                        0.9404496677872075,
                        -35.538175549947084,
                        -65.49191817770087,
                        -25.344763711550243,
                        -29.851069763582448,
                        22.21526656086444,
                        34.72186380751042,
                    ],
                    [
                        1.0,
                        -37.05888406884621,
                        -9.264721017211553,
                        18.529442034423106,
                        1.7801852545525988e+16,
                        3.203501085402579e+16,
                        1.249117195724685e+16,
                        1.490488964291751e+16,
                        -1.0669480869510438e+16,
                        -1.6941635093628344e+16,
                    ],
                ],
            ),
            (
                [-0.5, 0.2500000001, 0.2500000001],
                [
                    [
                        4.0000006611229954e-20,
                        5.545177866511788e-10,
                        4.000000329761484e-10,
                        4.000000329761484e-10,
                        3.8436240145807345,
                        2.77258868626197,
                        2.77258868626197,
                        1.9999999983999999,
                        1.9999999992,
                        1.9999999983999999,
                    ],
                    [
                        4.000000329761484e-10,
                        2.77258868626197,
                        1.9999999983999999,
                        1.9999999992,
                        -461.64363339561726,
                        -174.66162919530086,
                        -169.116451823395,
                        -11.999999985599999,
                        -3.9999999967999997,
                        -3.9999999967999997,
                    ],
                ],
                [
                    [
                        4.0000006611229954e-20,
                        5.045177825291602e-10,
                        7.386294961270172e-10,
                        2.227411478945961e-10,
                        3.181726843167501,
                        4.658145636598138,
                        1.404710643788126,
                        6.819668013096403,
                        2.0565394460667683,
                        0.6201701437790913,
                    ],
                    [
                        4.000000329761484e-10,
                        2.52258868626197,
                        3.6931471695654925,
                        1.1137056556690148,
                        -419.802020439089,
                        -370.4907347141764,
                        8.49003971516172,
                        -174.01950745145976,
                        125.76477733442042,
                        90.9278036069504,
                    ],
                ],
            ),
        ] {
            check_seeded(inputs, unit, 5e-14, false);
            check_seeded(inputs, curved, 5e-14, true);
        }
        let inside_v = (1.0_f64 - 0.69).next_up();
        let copula = ClaytonCopula { theta: -1.0 };
        assert_eq!(copula.cdf(0.69, inside_v), 2.0_f64.powi(-54));
        assert_eq!(copula.conditional_cdf_v_given_u(0.69, inside_v), 1.0);

        // Integer arithmetic independently classifies every adjacent binary64 pair.
        // All these inputs are exact multiples of 2^-60 and avoid the clamps.
        for k in 1..100 {
            let u = k as f64 / 100.0;
            let center = 1.0 - u;
            for v in [center.next_down(), center, center.next_up()] {
                let base = ((u * 2.0_f64.powi(60)) as i128 + (v * 2.0_f64.powi(60)) as i128
                    - (1_i128 << 60)) as f64
                    * 2.0_f64.powi(-60);
                let expected = [base.max(0.0), if base > 0.0 { 1.0 } else { 0.0 }];
                let copula = ClaytonCopula { theta: -1.0 };
                let scalar = [copula.cdf(u, v), copula.conditional_cdf_v_given_u(u, v)];
                let [theta, du, dv] =
                    core::array::from_fn(|i| Dual2::<3>::variable([-1.0, u, v][i], i));
                let copula = ClaytonCopula { theta };
                let forward = [copula.cdf(du, dv), copula.conditional_cdf_v_given_u(du, dv)];
                let guard = TapeScope::guard_with_hessian();
                let roots = TapeScope::with_active(|t| [t.input(-1.0), t.input(u), t.input(v)]);
                let copula = ClaytonCopula { theta: roots[0] };
                let reverse = [
                    copula.cdf(roots[1], roots[2]),
                    copula.conditional_cdf_v_given_u(roots[1], roots[2]),
                ];
                let tape = guard.stop().unwrap();
                for output in 0..2 {
                    assert_eq!(scalar[output], expected[output], "{u}, {v}");
                    assert_eq!(forward[output].val, expected[output]);
                    assert_eq!(reverse[output].val, expected[output]);
                    assert!(forward[output].all_lanes_finite());
                    if base > 0.0 {
                        continue;
                    }
                    let (value, gradient, hessian) =
                        tape.value_grad_and_hessian(&reverse[output], &roots);
                    assert_eq!(value, expected[output]);
                    let actual = Dual2 {
                        val: value,
                        d1: core::array::from_fn(|i| gradient[i]),
                        d2: core::array::from_fn(|i| core::array::from_fn(|j| hessian[i][j])),
                    };
                    for (f, r) in pack(forward[output]).into_iter().zip(pack(actual)) {
                        assert_eq!(f, 0.0);
                        assert_eq!(r, 0.0);
                    }
                }
            }
        }

        for t in [-0.5, -1.0, -2.0, -1e16, -1e300, f64::NEG_INFINITY] {
            check([t, 0.04, 0.09], [[0.0; 10]; 2], 0.0);
        }
        let mut theta = Dual2::<3>::variable(-0.5, 0);
        theta.d1[0] = f64::NAN;
        theta.d2[0][0] = f64::NAN;
        let copula = ClaytonCopula { theta };
        let u = Dual2::variable(0.04, 1);
        let v = Dual2::variable(0.09, 2);
        assert_eq!(copula.cdf(u, v).into_parts(), Dual2::zero().into_parts());
        assert_eq!(
            copula.conditional_cdf_v_given_u(u, v).into_parts(),
            Dual2::zero().into_parts()
        );
        assert!(
            !copula
                .cdf(Dual2::variable(0.64, 1), Dual2::variable(0.81, 2))
                .all_lanes_finite()
        );
        for (u, v) in [(f64::NAN, 0.81), (0.64, f64::NAN)] {
            let copula = ClaytonCopula { theta: -0.5 };
            assert!(copula.cdf(u, v).is_nan());
            assert!(copula.conditional_cdf_v_given_u(u, v).is_nan());
        }
    }
}

mod solvers_and_shared_exports_suite {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_math::*;

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn detached_probes_preserve_unrecorded_lanes_and_discard_recorded_nodes() {
        let guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| {
            let p = t.input(2.0);
            t.set_mark();
            p
        });
        // While a reverse tape is active, solving on Dual2 must preserve all forward
        // derivative lanes (probes do not record on the tape) and leave the tape untouched.
        let forward = Dual2::<1>::variable(2.0, 0);
        let root_fwd = brent_solve_ad(
            |x: Dual2<1>| x * forward * forward - 1.0,
            0.05,
            1.0,
            1e-13,
            100,
        )
        .unwrap();
        close(root_fwd.val, 0.25);
        close(root_fwd.d1[0], -0.25);
        close(root_fwd.d2[0][0], 0.375);
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));

        // On TapeVar, diagnostic Brent and finite-difference probes are truncated away;
        // only the retained slope stencil (3 probes) + IFT lift remain on the tape.
        let mut reverse_calls = 0_usize;
        let root_rev = brent_solve_ad(
            |x: TapeVar| {
                reverse_calls += 1;
                x * p - 1.0
            },
            0.1,
            2.0,
            1e-13,
            100,
        )
        .unwrap();
        let tape_len = TapeScope::with_active(|t| t.len());
        assert!(reverse_calls > 12);
        // Each un-truncated evaluation adds >= 2 nodes (mul + sub); truncated probes keep
        // tape_len strictly below what un-truncated probes would have recorded.
        assert!(
            tape_len < reverse_calls * 2,
            "tape_len={tape_len} not truncated for {reverse_calls} calls"
        );
        let (value, gradient, hessian) = guard
            .stop()
            .unwrap()
            .value_grad_and_hessian(&root_rev, &[p]);
        assert!((value - 0.5).abs() < 1e-12);
        assert!((gradient[0] - (-0.25)).abs() < 1e-9);
        assert!((hessian[0][0] - 0.25).abs() < 1e-9);
    }

    #[test]
    fn brent_multi_op_reverse_mixed_hessian_matches_dual2() {
        let p = Dual2::<1>::variable(2.0, 0);
        let mut forward_calls = 0;
        let expected = brent_solve_ad(
            |x: Dual2<1>| {
                forward_calls += 1;
                x * p - 1.0
            },
            0.1,
            2.0,
            1e-13,
            100,
        )
        .unwrap();
        let guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| t.input(2.0));
        let mut reverse_calls = 0;
        let root = brent_solve_ad(
            |x: TapeVar| {
                reverse_calls += 1;
                x * p - 1.0
            },
            0.1,
            2.0,
            1e-13,
            100,
        )
        .unwrap();
        assert_eq!(reverse_calls, forward_calls + 3);
        let tape = guard.stop().unwrap();
        let reverse_gradient = tape.gradient_from(root).gradient(p);
        let (value, gradient, hessian) = tape.value_grad_and_hessian(&root, &[p]);
        for (actual, forward, exact) in [
            (value, expected.val, 0.5),
            (reverse_gradient, expected.d1[0], -0.25),
            (gradient[0], expected.d1[0], -0.25),
            (hessian[0][0], expected.d2[0][0], 0.25),
        ] {
            assert!((actual - forward).abs() < 1e-9, "{actual} != {forward}");
            assert!((actual - exact).abs() < 1e-9, "{actual} != {exact}");
        }
    }

    #[test]
    fn brent_multi_op_singular_root_restores_hessian_checkpoint() {
        let _guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| {
            let p = t.input(2.0);
            t.set_mark();
            p
        });
        assert_eq!(
            brent_solve_ad(|x: TapeVar| (x * p - 1.0).powf(3.0), 0.0, 1.0, 1e-13, 100),
            Err(MathError::Singular)
        );
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
    }

    #[test]
    fn near_bound_roots_retain_curvature_and_stay_inside_the_bracket() {
        for root in [1. + 1e-9, 2. - 1e-9] {
            let p = Dual2::<1>::variable(root * root, 0);
            let exact = p.sqrt();
            let result = brent_solve_ad(
                |x: Dual2<1>| {
                    assert!((1.0..=2.0).contains(&x.val));
                    x * x - p
                },
                2.,
                1.,
                1e-14,
                100,
            )
            .unwrap();
            close(result.val, exact.val);
            assert!((result.d1[0] - exact.d1[0]).abs() < 2e-9);
            assert!(
                (result.d2[0][0] - exact.d2[0][0]).abs() < 1e-7,
                "{result:?}"
            );

            let _guard = TapeScope::guard_with_hessian();
            let q = TapeScope::with_active(|t| t.input(root * root * root));
            let result = brent_solve_ad(
                |x: TapeVar| {
                    assert!((1.0..=2.0).contains(&x.val));
                    x * x * x - q
                },
                1.,
                2.,
                1e-14,
                100,
            )
            .unwrap();
            let (_, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&result, &[q]));
            assert!((g[0] - 1. / (3. * root.powi(2))).abs() < 2e-9);
            assert!((h[0][0] + 2. / (9. * root.powi(5))).abs() < 1e-7, "{h:?}");
        }
    }

    #[test]
    fn near_bound_stencils_resolve_a_shifted_square_root_boundary() {
        for level in [1e-3, 1e-4] {
            let p = Dual2::<1>::variable(level, 0);
            let result = brent_solve_ad(
                |x: Dual2<1>| {
                    assert!((1.0..=2.0).contains(&x.val));
                    (x - 1.).sqrt() - p
                },
                1.,
                2.,
                0.,
                120,
            )
            .unwrap();
            close(result.val, 1. + level * level);
            assert!(
                (result.d1[0] / (2. * level) - 1.).abs() < 5e-5,
                "{result:?}"
            );
            assert!((result.d2[0][0] - 2.).abs() < 1e-4, "{result:?}");
            let newton = try_newton_safe_solve_ad(
                |x: Dual2<1>| {
                    let y = (x - 1.).sqrt();
                    (y - p, 0.5 / y)
                },
                1.0_f64.next_up(),
                2.,
                0.,
                120,
            )
            .unwrap();
            close(newton.val, result.val);
            assert!((newton.d2[0][0] - 2.).abs() < 2e-4, "{newton:?}");
        }
    }

    #[test]
    fn large_linear_root_avoids_overflow_in_stencil_coordinates() {
        for sign in [1., -1.] {
            let p = Dual::<1>::variable(sign * 1.2e308, 0);
            let r =
                brent_solve_ad(|x: Dual<1>| x - p, sign * 1e308, sign * 1.4e308, 0., 100).unwrap();
            assert_eq!(r.val, p.val);
            close(r.d[0], 1.);
        }
    }

    #[test]
    fn narrow_brackets_retain_discount_rate_hessians() {
        let rate = 0.03_f64;
        let quote = Dual2::<2>::variable((-rate).exp(), 0);
        let tenor = Dual2::<2>::variable(1., 1);
        let expected = -quote.ln() / tenor;
        for width in [1e-4, 1e-7, 1e-10] {
            for (lo, hi) in [
                (rate, rate + width),
                (rate - width, rate + width),
                (rate - width, rate),
            ] {
                let f = |x: Dual2<2>| {
                    assert!((lo..=hi).contains(&x.val));
                    (-x * tenor).exp() - quote
                };
                for out in [
                    brent_solve_ad(f, lo, hi, 0., 120),
                    try_bisection_solve_ad(f, hi, lo, 0., 120),
                    try_newton_safe_solve_ad(
                        |x| (f(x), -tenor * (-x * tenor).exp()),
                        lo,
                        hi,
                        0.,
                        120,
                    ),
                ] {
                    let out = out.unwrap();
                    close(out.val, expected.val);
                    for i in 0..2 {
                        close(out.d1[i], expected.d1[i]);
                        for j in 0..2 {
                            close(out.d2[i][j], expected.d2[i][j]);
                        }
                    }
                }
            }
        }
        let guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| t.input(quote.val));
        let out = brent_solve_ad(|x: TapeVar| (-x).exp() - p, rate, rate + 1e-9, 0., 120).unwrap();
        let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&out, &[p]);
        close(g[0], expected.d1[0]);
        close(h[0][0], expected.d2[0][0]);
    }

    #[test]
    fn narrow_bracket_must_not_hide_a_multiple_root() {
        let _guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| t.input(1.));
        TapeScope::set_mark();
        for (lo, hi) in [(1. - 1e-8, 1. + 1e-8), (1., 1. + 1e-8), (1. - 1e-8, 1.)] {
            let root = try_bisection_solve_ad(|x: TapeVar| (x - p).powf(3.), lo, hi, 0., 120);
            assert_eq!(root, Err(MathError::Singular));
            assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
        }
        for bits in 2..=5 {
            let hi = f64::from_bits(1_f64.to_bits() + bits);
            assert_eq!(
                brent_solve_ad(|x: f64| (x - 1.).powi(3), 1., hi, 0., 120),
                Err(MathError::Singular)
            );
            let first = Dual::<1>::variable(1., 0);
            assert_eq!(
                brent_solve_ad(|x: Dual<1>| (x - first).powf(3.), 1., hi, 0., 120),
                Err(MathError::Singular)
            );
            let q = Dual2::<1>::variable(1., 0);
            let simple = brent_solve_ad(|x: Dual2<1>| x * x - q, 1., hi, 0., 120).unwrap();
            close(simple.d1[0], 0.5);
            close(simple.d2[0][0], -0.25);
            let multiple = brent_solve_ad(|x: Dual2<1>| (x - q).powf(3.), 1., hi, 0., 120);
            assert_eq!(multiple, Err(MathError::Singular));
            let reverse = brent_solve_ad(|x: TapeVar| (x - p).powf(3.), 1., hi, 0., 120);
            assert_eq!(reverse, Err(MathError::Singular));
            assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
        }
    }

    #[test]
    fn narrow_linear_root_retains_tiny_slopes_under_active_parameter_seeds() {
        for scale in [1e-200, 1e-20, 1., 1e150] {
            let p = Dual2::<1>::variable(scale, 0);
            let result =
                brent_solve_ad(|x: Dual2<1>| x * scale - p, 1., 1. + 1e-8, 0., 128).unwrap();
            close(result.d1[0] * scale, 1.);
            close(result.d2[0][0], 0.);
            let p = Dual::<1>::variable(scale, 0);
            let first = brent_solve_ad(|x: Dual<1>| x * scale - p, 1., 1. + 1e-8, 0., 128).unwrap();
            close(first.d[0] * scale, 1.);
        }
    }

    #[test]
    fn brent_degenerate_and_adjacent_bracket_stencils() {
        // Degenerate bracket a == b == root uses right-sided stencil.
        let p = Dual2::<1>::variable(1.0, 0);
        let eq = brent_solve_ad(|x: Dual2<1>| x * x - p, 1.0, 1.0, 0.0, 0).unwrap();
        close(eq.val, 1.0);
        assert!((eq.d1[0] - 0.5).abs() < 1e-9);
        assert!((eq.d2[0][0] - (-0.25)).abs() < 1e-7);

        // A 1-ulp bracket only admits a secant between the endpoints.
        let lo = 1.0_f64;
        let hi = lo.next_up();
        for endpoint in [lo, hi] {
            let p = Dual::<1>::variable(endpoint, 0);
            let r = brent_solve_ad(
                |x: Dual<1>| {
                    assert!((lo..=hi).contains(&x.val));
                    x - p
                },
                lo,
                hi,
                0.0,
                10,
            )
            .unwrap();
            assert_eq!(r.val, endpoint);
            close(r.d[0], 1.0);
            let q = Dual2::<1>::variable(endpoint, 0);
            assert_eq!(
                brent_solve_ad(|x: Dual2<1>| x - q, lo, hi, 0., 10),
                Err(MathError::Singular)
            );
        }
    }

    #[test]
    fn analytical_brent_uses_no_derivative_probes_and_rejects_multiple_roots() {
        let mut brent_calls = 0;
        brent_solve(
            |x| {
                brent_calls += 1;
                x * x - 2.0
            },
            0.0,
            2.0,
            1e-13,
            100,
        )
        .unwrap();
        let mut residual_calls = 0;
        let mut derivative_calls = 0;
        let root = brent_solve_ad_analytic(
            |x: f64| {
                residual_calls += 1;
                x * x - 2.0
            },
            |x| {
                derivative_calls += 1;
                (2.0 * x, 2.0)
            },
            0.0,
            2.0,
            1e-13,
            100,
        )
        .unwrap();
        close(root, 2.0_f64.sqrt());
        assert_eq!((residual_calls, derivative_calls), (brent_calls + 1, 1));
        assert_eq!(
            brent_solve_ad_analytic(
                |x: f64| x.powi(3),
                |x| (3.0 * x * x, 6.0 * x),
                -1.0,
                1.0,
                1e-13,
                100
            ),
            Err(MathError::Singular)
        );
        assert_eq!(
            brent_solve_ad_analytic(|x: f64| x - 1.0, |_| (1.0, 0.0), 1.0, 1.0, 0.0, 0),
            Ok(1.0)
        );
    }

    #[test]
    fn analytical_brent_exact_mixed_hessians_are_scale_invariant() {
        fn root<T: Real>(p: T, q: T, scale: f64) -> T {
            brent_solve_ad_analytic(
                |x| (q * x * x - p) * scale,
                |x| ((q * (2.0 * x)) * scale, (2.0 * q.val()) * scale),
                0.0,
                2.0,
                1e-13,
                100,
            )
            .unwrap()
        }
        let expected = (Dual2::<2>::variable(2.0, 0) / Dual2::variable(3.0, 1)).sqrt();
        for scale in [1e-200, 1.0, 1e200] {
            let dual = root(Dual::<2>::variable(2.0, 0), Dual::variable(3.0, 1), scale);
            let dual2 = root(Dual2::<2>::variable(2.0, 0), Dual2::variable(3.0, 1), scale);
            let guard = TapeScope::guard_with_hessian();
            let vars = TapeScope::with_active(|t| [t.input(2.0), t.input(3.0)]);
            let out = root(vars[0], vars[1], scale);
            let (value, gradient, hessian) =
                guard.stop().unwrap().value_grad_and_hessian(&out, &vars);
            close(value, expected.val);
            close(dual.val, expected.val);
            close(dual2.val, expected.val);
            for (i, row) in hessian.iter().enumerate() {
                close(gradient[i], expected.d1[i]);
                close(dual.d[i], expected.d1[i]);
                close(dual2.d1[i], expected.d1[i]);
                for (j, &entry) in row.iter().enumerate() {
                    close(entry, expected.d2[i][j]);
                    close(dual2.d2[i][j], expected.d2[i][j]);
                }
            }
        }
    }

    #[test]
    fn analytical_brent_balances_curvature_only_after_applying_root_sensitivities() {
        // a x + b x²/2 = a k u implies x'=k and x''=−(b/a)k² at u=0.
        for sign in [-1, 1] {
            let a = 2.0_f64.powi(sign * 600);
            let b = 1. / a;
            let k = 2.0_f64.powi(sign * 300);
            let u = Dual2::<1>::variable(0., 0);
            let out = brent_solve_ad_analytic(
                |x| (x - u * k) * a + x * x * (0.5 * b),
                |_| (Dual2::from_value(a), b),
                0.,
                1.,
                1e-12,
                100,
            )
            .unwrap();
            assert_eq!((out.val, out.d1[0], out.d2[0][0]), (0., k, -b));
        }
    }

    #[test]
    fn analytical_brent_rejects_poisoned_lanes_and_rolls_back_hessian_tapes() {
        let p = Dual2::<1>::variable(0.5, 0);
        for poison in [f64::NAN, f64::INFINITY] {
            for lane in 0..3 {
                let mut slope = Dual2::<1>::from_value(1.0);
                match lane {
                    0 => slope.val = poison,
                    1 => slope.d1[0] = poison,
                    _ => slope.d2[0][0] = poison,
                }
                assert_eq!(
                    brent_solve_ad_analytic(|x| x - p, |_| (slope, 0.0), 0.0, 1.0, 1e-12, 100),
                    Err(MathError::NonFiniteEvaluation)
                );
            }
        }
        let guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| {
            let p = t.input(0.5);
            t.set_mark();
            p
        });
        for (slope, curvature, error) in [
            (0.0, 0.0, MathError::Singular),
            (f64::NAN, 0.0, MathError::NonFiniteEvaluation),
            (1.0, f64::INFINITY, MathError::NonFiniteEvaluation),
        ] {
            assert_eq!(
                brent_solve_ad_analytic(
                    |x| x - p,
                    |_| (p * slope, curvature),
                    0.0,
                    1.0,
                    1e-12,
                    100
                ),
                Err(error)
            );
            assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
        }
        assert!(
            brent_solve_ad_analytic(|x| x - p, |_| (TapeVar::one(), 0.0), 2.0, 3.0, 1e-12, 100)
                .is_err()
        );
        assert!(
            brent_solve_ad_analytic(
                |x| (x - p) * f64::INFINITY,
                |_| (TapeVar::one(), 0.0),
                0.0,
                1.0,
                1e-12,
                100
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
        let lifting = std::cell::Cell::new(false);
        assert!(
            brent_solve_ad_analytic(
                |x| if lifting.get() {
                    p * f64::INFINITY
                } else {
                    x - p
                },
                |_| {
                    lifting.set(true);
                    (p * 2.0, 0.0)
                },
                0.0,
                1.0,
                1e-12,
                100,
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
        // The compatibility solver must remain usable after rollback.
        let out = brent_solve_ad(|x| x - p, 0.0, 1.0, 1e-12, 100).unwrap();
        let (value, gradient, hessian) = guard.stop().unwrap().value_grad_and_hessian(&out, &[p]);
        close(value, 0.5);
        close(gradient[0], 1.0);
        close(hessian[0][0], 0.0);
    }

    #[test]
    fn checked_small_solve_handles_equilibrated_dual_systems_and_rejects_singular() {
        // Row-equilibrated 2x2 Dual system with 240 orders of magnitude row scaling:
        //   1e-120 * (a * x + y) = 1e-120 * b
        //   1e120  * (x + 2 * y) = 1e120  * 5
        // Exact solution: x = (2b - 5) / (2a - 1), y = (5a - b) / (2a - 1).
        let a = Dual::<2>::variable(3.0, 0);
        let b = Dual::<2>::variable(8.0, 1);
        let one = Dual::<2>::one();
        let two = Dual::<2>::from_value(2.0);
        let five = Dual::<2>::from_value(5.0);
        let sol = checked_small_solve(
            [[a * 1e-120, one * 1e-120], [one * 1e120, two * 1e120]],
            [b * 1e-120, five * 1e120],
        )
        .expect("equilibrated 2x2 system must solve");
        let denom = two * a - one;
        let expected_x = (two * b - five) / denom;
        let expected_y = (five * a - b) / denom;
        close(sol[0].val, expected_x.val);
        close(sol[1].val, expected_y.val);
        for i in 0..2 {
            close(sol[0].d[i], expected_x.d[i]);
            close(sol[1].d[i], expected_y.d[i]);
        }

        // Singular matrix, zero row, and non-finite inputs must be rejected.
        assert_eq!(
            checked_small_solve([[1.0, 2.0], [2.0, 4.0]], [3.0, 6.0]),
            None
        );
        assert_eq!(
            checked_small_solve([[0.0, 0.0], [1.0, 1.0]], [0.0, 1.0]),
            None
        );
        assert_eq!(
            checked_small_solve([[f64::NAN, 1.0], [0.0, 1.0]], [1.0, 1.0]),
            None
        );
    }

    #[test]
    fn probabilist_gauss_hermite_moments_and_lgamma_f64() {
        let empty = probabilist_gauss_hermite(0).unwrap();
        assert!(empty.nodes().is_empty() && empty.weights().is_empty());

        let one = probabilist_gauss_hermite(1).unwrap();
        assert_eq!(one.nodes().len(), 1);
        close(one.nodes()[0], 0.0);
        close(one.weights()[0], 1.0);

        let gh = probabilist_gauss_hermite(8).unwrap();
        let m0: f64 = gh.weights().iter().sum();
        let m1: f64 = gh
            .nodes()
            .iter()
            .zip(gh.weights())
            .map(|(&z, &w)| w * z)
            .sum();
        let m2: f64 = gh
            .nodes()
            .iter()
            .zip(gh.weights())
            .map(|(&z, &w)| w * z * z)
            .sum();
        let m3: f64 = gh
            .nodes()
            .iter()
            .zip(gh.weights())
            .map(|(&z, &w)| w * z.powi(3))
            .sum();
        let m4: f64 = gh
            .nodes()
            .iter()
            .zip(gh.weights())
            .map(|(&z, &w)| w * z.powi(4))
            .sum();
        close(m0, 1.0);
        close(m1, 0.0);
        close(m2, 1.0);
        close(m3, 0.0);
        close(m4, 3.0);

        // Unweighted weights integrate standard normal density to 1.
        let norm_int = gh.integrate_unweighted(norm_pdf);
        close(norm_int, 1.0);

        close(lgamma_f64(1.0), 0.0);
        close(lgamma_f64(5.0), 24.0_f64.ln());
        close(lgamma_f64(0.5), 0.5 * std::f64::consts::PI.ln());
    }

    #[test]
    fn levenberg_marquardt_rejects_non_roots_and_converges_overdetermined_ls() {
        use nalgebra::{DMatrix, DVector};
        use ql_math::{MathError, levenberg_marquardt};

        // Near-saddle starting point: r(x) = [x^2 - 1] from x0 = 1e-10 must converge to root x = 1,
        // never prematurely returning Ok([1e-10]) with residual -1.
        let sol1 = levenberg_marquardt(
            DVector::from_vec(vec![1e-10]),
            |x| {
                let r = DVector::from_vec(vec![x[0] * x[0] - 1.0]);
                let j = DMatrix::from_vec(1, 1, vec![2.0 * x[0]]);
                (r, j)
            },
            1e-6,
            200,
        )
        .expect("should converge to x = 1.0");
        assert!(
            (sol1[0].abs() - 1.0).abs() < 1e-6,
            "expected |x| = 1.0, got {}",
            sol1[0]
        );

        // Exact zero-Jacobian saddle at non-root x0 = 0 must return Singular.
        let flat = levenberg_marquardt(
            DVector::from_vec(vec![0.0]),
            |x| {
                let r = DVector::from_vec(vec![x[0] * x[0] - 1.0]);
                let j = DMatrix::from_vec(1, 1, vec![2.0 * x[0]]);
                (r, j)
            },
            1e-6,
            100,
        );
        assert_eq!(flat, Err(MathError::Singular));

        // Non-root square system: r(x) = [1 - x + 1e8 * x^2] has no real root (r(x) >= 1 - 2.5e-9);
        // rejected damping steps must never falsely report Ok([0.0]).
        let no_root = levenberg_marquardt(
            DVector::from_vec(vec![0.0]),
            |x| {
                let r = DVector::from_vec(vec![1.0 - x[0] + 1e8 * x[0] * x[0]]);
                let j = DMatrix::from_vec(1, 1, vec![-1.0 + 2e8 * x[0]]);
                (r, j)
            },
            1e-6,
            50,
        );
        assert!(
            no_root.is_err(),
            "non-root square system must error, got {no_root:?}"
        );

        // Stiff multi-row non-root: row 0 has large Jacobian norm (1e7) while row 1 has no root
        // (x[1]^2 + 1 >= 1). Row-wise roundoff tolerance must prevent false convergence.
        for x0 in [vec![0.0, 1.0], vec![1.0, 1e-4], vec![0.0, 0.0]] {
            let stiff_non_root = levenberg_marquardt(
                DVector::from_vec(x0.clone()),
                |x| {
                    let r = DVector::from_vec(vec![1e7 * (x[0] - 1.0), x[1] * x[1] + 1.0]);
                    let j = DMatrix::from_row_slice(2, 2, &[1e7, 0.0, 0.0, 2.0 * x[1]]);
                    (r, j)
                },
                1e-6,
                200,
            );
            assert_eq!(
                stiff_non_root,
                Err(MathError::Singular),
                "stiff non-root from {x0:?} must return Singular, got {stiff_non_root:?}"
            );
        }

        // Overdetermined positive-residual nonlinear least squares (m = 5 > n = 2)
        // must converge cleanly to the true stationary minimum where J^T r == 0.
        let ts = [0.0_f64, 0.25, 0.5, 0.75, 1.0];
        let ys = [1.02, 1.26, 1.68, 2.09, 2.75];
        let ls_fn = |p: &DVector<f64>| {
            let mut r = DVector::zeros(ts.len());
            let mut j = DMatrix::zeros(ts.len(), 2);
            for (i, (&t, &y)) in ts.iter().zip(&ys).enumerate() {
                let e = (p[1] * t).exp();
                r[i] = p[0] * e - y;
                j[(i, 0)] = e;
                j[(i, 1)] = p[0] * t * e;
            }
            (r, j)
        };
        let ls_sol = levenberg_marquardt(DVector::from_vec(vec![0.8, 0.5]), ls_fn, 1e-11, 200)
            .expect("overdetermined positive-residual LS should converge");
        let (r_opt, j_opt) = ls_fn(&ls_sol);
        assert!(r_opt.norm_squared() > 1e-4, "positive residual expected");
        assert!(
            (j_opt.transpose() * r_opt).norm() < 1e-10,
            "normal equations must vanish at LS optimum"
        );
    }

    #[test]
    fn copula_tail_dependence_kendall_boundary_and_frank_small_u_accuracy() {
        use ql_ad::{Dual, Dual2, Real};
        use ql_math::{ClaytonCopula, FrankCopula, GaussianCopula};

        // Clayton lower tail dependence is 0 for all theta <= 0.
        assert_eq!(ClaytonCopula { theta: -0.5 }.lower_tail_dependence(), 0.0);
        assert_eq!(ClaytonCopula { theta: -1.0 }.lower_tail_dependence(), 0.0);
        assert_eq!(ClaytonCopula { theta: 0.0 }.lower_tail_dependence(), 0.0);
        assert!((ClaytonCopula { theta: 1.0 }.lower_tail_dependence() - 0.5).abs() < 1e-15);

        // GaussianCopula::kendall_tau at |rho| = 1 with constant Dual/Dual2 has zero derivatives (no NaN).
        for rho in [-1.0_f64, 1.0_f64] {
            let tau1 = GaussianCopula {
                rho: Dual::<1>::from_f64(rho),
            }
            .kendall_tau();
            assert_eq!(tau1.val, rho);
            assert_eq!(tau1.d, [0.0]);

            let tau2 = GaussianCopula {
                rho: Dual2::<1>::from_f64(rho),
            }
            .kendall_tau();
            assert_eq!(tau2.val, rho);
            assert_eq!(tau2.d1, [0.0]);
            assert_eq!(tau2.d2, [[0.0]]);
        }

        // FrankCopula::cdf small-u accuracy in f64 and Dual2 partials for both theta > 0 and theta < 0.
        for theta in [5.0_f64, -5.0_f64] {
            let u0 = 1e-13_f64;
            let v0 = 0.5_f64;
            let got = FrankCopula {
                theta: Dual2::<1>::from_f64(theta),
            }
            .cdf(Dual2::from_f64(u0), Dual2::variable(v0, 0));

            // Exact expansion via r = (e^{-theta u} - 1)(e^{-theta v} - 1) / (e^{-theta} - 1):
            // C = -(1/theta) ln(1 + r), where at u = 1e-13 we compute exact reference in high precision:
            let a = (-theta * u0).exp_m1();
            let b = (-theta * v0).exp_m1();
            let d = (-theta).exp_m1();
            let b_v = -theta * (-theta * v0).exp();
            let b_vv = theta * theta * (-theta * v0).exp();
            let r = a * b / d;
            let r_v = a * b_v / d;
            let r_vv = a * b_vv / d;
            let expected_val = -r.ln_1p() / theta;
            let expected_d1 = -(r_v / (1.0 + r)) / theta;
            let expected_d2 = -((r_vv * (1.0 + r) - r_v * r_v) / ((1.0 + r) * (1.0 + r))) / theta;

            assert!(
                ((got.val - expected_val) / expected_val).abs() < 1e-13,
                "theta={theta}: val got={} expected={expected_val}",
                got.val
            );
            assert!(
                ((got.d1[0] - expected_d1) / expected_d1).abs() < 1e-13,
                "theta={theta}: d1 got={} expected={expected_d1}",
                got.d1[0]
            );
            assert!(
                ((got.d2[0][0] - expected_d2) / expected_d2).abs() < 1e-13,
                "theta={theta}: d2 got={} expected={expected_d2}",
                got.d2[0][0]
            );
        }
        let f_small = FrankCopula { theta: 5.0 }.cdf(1e-14, 0.5);
        let expected_small =
            -((-5.0 * 1e-14_f64).exp_m1() * (-2.5_f64).exp_m1() / (-5.0_f64).exp_m1()).ln_1p()
                / 5.0;
        assert!(((f_small - expected_small) / expected_small).abs() < 1e-13);
    }
}

#[test]
fn levenberg_marquardt_rechecks_the_complete_trial_and_restores_the_tape() {
    use nalgebra::{DMatrix, DVector};
    use ql_ad::{Real, TapeScope};
    use ql_math::{MathError, levenberg_marquardt};
    let guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|t| t.input(1.));
    let before = TapeScope::with_active(|t| (t.len(), t.mark()));
    for (columns, slope, error) in [
        (1, f64::NAN, Some(MathError::NonFiniteEvaluation)),
        (2, 1., Some(MathError::Singular)),
        (1, 1., None),
    ] {
        let result = levenberg_marquardt(
            DVector::from_element(1, 0.),
            |v| {
                let r = DVector::from_element(1, (p * v[0] - 1.).val());
                let j = if v[0] == 0. {
                    DMatrix::identity(1, 1)
                } else {
                    DMatrix::from_element(1, columns, slope)
                };
                (r, j)
            },
            0.002,
            2,
        );
        assert_eq!(result.err(), error);
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), before);
    }
    guard.stop();
}

#[test]
fn levenberg_marquardt_scales_the_residual_without_crossing_parameter_units() {
    use nalgebra::{DMatrix, DVector};
    use ql_math::levenberg_marquardt;
    // The second row is independent of the large coordinate, and has
    // minimum 3/4. Its residual cannot be explained by that coordinate's ULP.
    let impossible = levenberg_marquardt(
        DVector::from_vec(vec![1e15, 0.]),
        |v| {
            (
                DVector::from_vec(vec![v[0] - 1e15, 1. + v[1] + v[1] * v[1]]),
                DMatrix::from_row_slice(2, 2, &[1., 0., 0., 1. + 2. * v[1]]),
            )
        },
        1e-12,
        100,
    );
    assert!(impossible.is_err(), "{impossible:?}");
    for s in [1e-250_f64, 1e-13, 1e-11, 1., 1e120, 1e200] {
        let solution = levenberg_marquardt(
            DVector::from_element(1, 0.),
            |v| {
                (
                    DVector::from_element(1, (v[0] - 1.) * s),
                    DMatrix::from_element(1, 1, s),
                )
            },
            1e-12 * s.min(1.),
            100,
        )
        .unwrap();
        assert!((solution[0] - 1.).abs() <= 1e-12, "scale={s:e}");
    }
    let exact = levenberg_marquardt(
        DVector::from_element(1, 1.),
        |v| (DVector::from_element(1, v[0] - 1.), DMatrix::identity(1, 1)),
        0.,
        1,
    );
    assert_eq!(exact.unwrap()[0], 1.);
}

#[test]
fn ql_math_fallible_kernels_rollback_active_tape_on_error() {
    use nalgebra::DMatrix;
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_math::{
        AdaptiveRungeKuttaConfig, AliMikhailHaqCopula, ClaytonCopula, FilonTrigKind, MvnQmcConfig,
        adaptive_runge_kutta, bivariate_student_t_cdf, checked_small_solve, exp_sinh_integrate,
        exp_sinh_integrate_range, expm_real, filon_integrate, fractional_adams_system,
        gauss_lobatto_integrate_with_options, mvn_rectangle_cdf, mvt_rectangle_cdf,
        riemann_liouville_integral, student_t_cdf, tanh_sinh_integrate,
        two_dimensional_integrate_with,
    };

    let guard = TapeScope::guard_with_capacity(4096);
    let a = TapeScope::with_active(|t| t.input(2.0));
    let b = TapeScope::with_active(|t| t.input(4.0));

    // 1. checked_small_solve: rank-deficient 2x2 matrix fails at second pivot after row-0 scaling
    // and elimination recorded TapeVar ops; tape length must roll back cleanly.
    let singular = [[a, b], [a, b]];
    let snap = TapeScope::with_active(|t| t.len());
    assert!(checked_small_solve(singular, [a, b]).is_none());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // 2. ClaytonCopula & AliMikhailHaqCopula rollback on out-of-domain / non-finite outputs.
    let theta = TapeScope::with_active(|t| t.input(1.5));
    let u = TapeScope::with_active(|t| t.input(0.4));
    let snap2 = TapeScope::with_active(|t| t.len());
    let cop = ClaytonCopula { theta };
    assert!(cop.try_cdf(u, TapeVar::from_f64(1.2)).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);
    assert!(
        cop.try_conditional_cdf_v_given_u(TapeVar::from_f64(0.0), u)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap2);
    let amh = AliMikhailHaqCopula {
        theta: TapeScope::with_active(|t| t.input(0.5)),
    };
    let snap_amh = TapeScope::with_active(|t| t.len());
    assert!(amh.try_cdf(u, TapeVar::from_f64(1.5)).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_amh);

    // 3. expm_real, student_t_cdf, bivariate_student_t_cdf, mvn/mvt_rectangle_cdf rollback on error.
    let rect = DMatrix::from_row_slice(1, 2, &[a, b]);
    let snap3 = TapeScope::with_active(|t| t.len());
    assert!(expm_real(&rect).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap3);
    assert!(student_t_cdf(a, -1.0).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap3);
    assert!(bivariate_student_t_cdf(a, b, TapeVar::from_f64(1.0), 3.0).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap3);
    let bad_corr = DMatrix::from_row_slice(
        2,
        2,
        &[
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(1.2),
            TapeVar::from_f64(1.2),
            TapeVar::from_f64(1.0),
        ],
    );
    let cfg = MvnQmcConfig::default();
    assert!(mvn_rectangle_cdf(&[a, a], &[b, b], &bad_corr, &cfg).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap3);
    assert!(mvt_rectangle_cdf(&[a, a], &[b, b], &bad_corr, 3.0, &cfg).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap3);

    // 4. Quadrature & ODE routines roll back late failures after recording TapeVar ops.
    let snap_q = TapeScope::with_active(|t| t.len());
    let mut call_gl = 0usize;
    assert!(
        gauss_lobatto_integrate_with_options(
            |x| {
                call_gl += 1;
                if call_gl > 5 {
                    TapeVar::from_f64(f64::NAN)
                } else {
                    a * x + b
                }
            },
            0.0,
            1.0,
            1e-8,
            None,
            true,
            200,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_q);

    let mut call_ts = 0usize;
    assert!(
        tanh_sinh_integrate(
            |x| {
                call_ts += 1;
                if call_ts > 4 {
                    TapeVar::from_f64(f64::NAN)
                } else {
                    a * x + b
                }
            },
            0.0,
            1.0,
            1e-8,
            5,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_q);

    let mut call_es = 0usize;
    assert!(
        exp_sinh_integrate(
            |x| {
                call_es += 1;
                if call_es > 3 {
                    TapeVar::from_f64(f64::NAN)
                } else {
                    a * (-x).exp()
                }
            },
            0.0,
            1e-8,
            5,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_q);

    // exp_sinh_integrate_range over (-inf, +inf): right half succeeds, left half fails.
    assert!(
        exp_sinh_integrate_range(
            |x| {
                if x < -0.5 {
                    TapeVar::from_f64(f64::NAN)
                } else {
                    a * (-x * x).exp()
                }
            },
            f64::NEG_INFINITY,
            f64::INFINITY,
            1e-6,
            6,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_q);

    let mut call_filon = 0usize;
    assert!(
        filon_integrate(
            |x| {
                call_filon += 1;
                if call_filon > 3 {
                    TapeVar::from_f64(f64::NAN)
                } else {
                    a * x + b
                }
            },
            0.0,
            1.0,
            3.0,
            8,
            FilonTrigKind::Cosine,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_q);

    assert!(
        two_dimensional_integrate_with(
            |x, y| a * x + b * y,
            (0.0, 0.0),
            (1.0, 1.0),
            |fx, x0, x1| {
                let _ = fx(0.5 * (x0 + x1))?;
                Err(ql_math::MathError::MaxIterations)
            },
            |fy, y0, y1| Ok(fy(0.5 * (y0 + y1))),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_q);

    let mut call_rk = 0usize;
    assert!(
        adaptive_runge_kutta(
            |_t, y| {
                call_rk += 1;
                if call_rk > 2 {
                    vec![TapeVar::from_f64(f64::NAN)]
                } else {
                    vec![y[0] * a]
                }
            },
            &[b],
            0.0,
            1.0,
            &AdaptiveRungeKuttaConfig::default(),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_q);

    let mut call_fa = 0usize;
    assert!(
        fractional_adams_system(
            0.7,
            |_t, y| {
                call_fa += 1;
                if call_fa > 2 {
                    vec![TapeVar::from_f64(f64::NAN)]
                } else {
                    vec![y[0] * a]
                }
            },
            &[b],
            1.0,
            4,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_q);

    // riemann_liouville_integral overflow -> NonFiniteEvaluation + rollback.
    let huge = TapeScope::with_active(|t| t.input(1e308));
    let snap_rl = TapeScope::with_active(|t| t.len());
    assert!(riemann_liouville_integral(&[huge, huge, huge], 1.0, 1e10).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_rl);

    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn linear_interpolation_keeps_endpoints_and_the_live_outgoing_slope() {
    use ql_ad::Dual2;
    use ql_math::{Interpolator1D, LinearInterpolator};
    let d = Dual2::<3>::variable;
    let curve = LinearInterpolator::new(vec![0., 3.], vec![d(1., 0), d(1e-240, 1)]);
    let t = d(3., 2);
    let v = curve.eval(t);
    assert_eq!(v.val, 1e-240);
    assert_eq!(v.d1, [0., 1., -1. / 3.]);
    assert_eq!(v.d2[2], [-1. / 3., 1. / 3., 0.]);
    for size in [1e-300, 1e300] {
        let curve = LinearInterpolator::new(vec![0., size], vec![0., size]);
        assert_eq!(curve.eval(0.5 * size), 0.5 * size);
        let curve = LinearInterpolator::new(vec![-size, size], vec![-size, size]);
        assert_eq!(curve.eval(0.), 0.);
        assert_eq!(curve.derivative(0.), 1.);
        assert_eq!(curve.eval(1e-100 * size), 1e-100 * size);
    }
}

#[test]
fn linear_interpolation_scales_active_offsets_before_rounding() {
    use ql_ad::{Dual2, TapeScope};
    use ql_math::{Interpolator1D, LinearInterpolator};
    let d = Dual2::<2>::variable;
    for h in [1e-300, 1e-200, 1., 1e200, 1e300, 1e308] {
        let x = [-h, h];
        let identity = LinearInterpolator::new(x.to_vec(), x.to_vec());
        assert_eq!(identity.eval(1e-210), 1e-210);
        for u in [-1., 1.] {
            // f(u h, v) = -u v h for endpoints [v h, -v h].
            let a = d(-1., 1) * h;
            let y = LinearInterpolator::new(x.to_vec(), vec![a, -a]).eval(d(u, 0) * h);
            assert_eq!(y.val, u * h);
            assert_eq!(y.d1, [h, -u * h]);
            assert_eq!(y.d2, [[0., -h], [-h, 0.]]);
            let guard = TapeScope::guard_with_hessian();
            let (z, v) = TapeScope::with_active(|t| (t.input(u), t.input(-1.)));
            let out = LinearInterpolator::new(x.to_vec(), vec![v * h, -v * h]).eval(z * h);
            let (price, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&out, &[z, v]);
            assert_eq!(price, u * h);
            assert_eq!(grad, y.d1);
            assert_eq!(hess[0][1], -h);
        }
    }
    let seed = d(0., 0) * 1e308;
    let curve = LinearInterpolator::new(vec![0., 100.], vec![-seed, seed]);
    let midpoint = Dual2::from_value(50.);
    assert_eq!(curve.eval(midpoint).d1[0], 0.);
    assert_eq!(curve.derivative(midpoint).d1[0], 2e306);
}
