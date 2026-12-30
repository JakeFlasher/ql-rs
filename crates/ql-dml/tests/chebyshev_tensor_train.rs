use ql_ad::{Dual, Dual2};
use ql_dml::{ChebyshevTensorTrain, ChebyshevTtConfig};

#[test]
fn shifted_narrow_domains_keep_endpoint_values_and_one_sided_derivatives() {
    let cfg = ChebyshevTtConfig {
        degree: 1,
        ..Default::default()
    };
    for (a, b) in [
        (1., 1_f64.next_up()),
        (100., 100_f64.next_up()),
        (-100_f64.next_up(), -100.),
        (1., 1. + 3. * f64::EPSILON),
    ] {
        let tt =
            ChebyshevTensorTrain::<f64>::from_function(&[a], &[b], &cfg, |x| (x[0] - a) / (b - a))
                .unwrap();
        for (x, expected, slope) in [
            (a.next_down(), 0., 0.),
            (a, 0., 1.),
            (b, 1., 1.),
            (b.next_up(), 1., 0.),
        ] {
            let point = [Dual::<1>::variable(x, 0)];
            let y = tt.evaluate_generic(&point).unwrap();
            let report = tt.eval_value_delta_gamma_generic(&point).unwrap();
            assert!((y.val - expected).abs() < 1e-15, "{x:?} -> {y:?}");
            assert!((y.d[0] * (b - a) - slope).abs() < 1e-15);
            assert_eq!(report.value.into_parts(), y.into_parts());
            assert_eq!(report.delta[0].val, y.d[0]);
            assert_eq!(tt.evaluate(&[x]).unwrap(), y.val);
        }
    }
}

#[test]
fn narrow_lobatto_grids_fit_the_representable_nodes_only() {
    use ql_dml::ChebyshevTtError;
    let a = 1.;
    for (steps, degree) in [(3, 2), (100, 5)] {
        let b = a + steps as f64 * f64::EPSILON;
        let tt = ChebyshevTensorTrain::<f64>::from_function(
            &[a],
            &[b],
            &ChebyshevTtConfig {
                degree,
                ..Default::default()
            },
            |x| (x[0] - a) / (b - a),
        )
        .unwrap();
        for i in 0..=steps {
            let x = a + i as f64 * f64::EPSILON;
            let report = tt.eval_value_delta_gamma(&[x]).unwrap();
            assert!((report.value - (x - a) / (b - a)).abs() < 1e-14);
            assert!((report.delta[0] * (b - a) - 1.).abs() < 1e-13);
            assert!((report.cross_gamma[0][0] * (b - a) * (b - a)).abs() < 1e-12);
        }
    }

    // Three distinct nodes cannot fit between adjacent floating-point values.
    let result = ChebyshevTensorTrain::<f64>::from_function(
        &[a],
        &[a.next_up()],
        &ChebyshevTtConfig {
            degree: 2,
            ..Default::default()
        },
        |_| panic!("duplicate grid must fail before sampling"),
    );
    assert_eq!(result, Err(ChebyshevTtError::InvalidDomain));
}

#[test]
fn chebyshev_gamma_respects_extreme_but_finite_units() {
    use ql_ad::TapeScope;
    let _guard = TapeScope::guard();
    for w in [1e-160, 1e160, 1e-240, 1e240, 1e-307, 1e308] {
        // w T₂(x/w) = 2 x²/w − w.
        let mut tt = ChebyshevTensorTrain::<f64> {
            lower: vec![-w],
            upper: vec![w],
            degree: 2,
            ranks: vec![1, 1],
            cores: vec![vec![0., 0., w]],
        };
        for z in [0., 0.5, 1., 1.001] {
            let point = [w * z];
            let report = tt.eval_value_delta_gamma(&point).unwrap();
            let generic = tt.eval_value_delta_gamma_generic(&point).unwrap();
            assert_eq!(generic, report);
            assert!((report.value / w - (2. * z.min(1.).powi(2) - 1.)).abs() < 1e-13);
            let curvature = if z <= 1. { 4. } else { 0. };
            assert!((report.delta[0] - z * curvature).abs() < 1e-13);
            assert!((report.cross_gamma[0][0] * w - curvature).abs() < 1e-13);
        }
        let x = [Dual2::<1>::variable(0., 0)];
        let value = tt.evaluate_generic(&x).unwrap();
        let active = tt.eval_value_delta_gamma_generic(&x).unwrap();
        assert!((value.d2[0][0] * w - 4.).abs() < 1e-13);
        assert!((active.delta[0].d1[0] * w - 4.).abs() < 1e-13);
        let scalar = tt.to_scalar().eval_value_delta_gamma(&x).unwrap();
        assert_eq!(active, scalar);
        let [a, b] = [active, scalar]
            .map(|v| [v.value, v.delta[0], v.cross_gamma[0][0]].map(Dual2::into_parts));
        assert_eq!(a, b);

        let input = TapeScope::with_active(|t| t.input(0.5 * w));
        let report = tt.eval_value_delta_gamma_generic(&[input]).unwrap();
        let gamma = TapeScope::gradient_from(report.delta[0]).gradient(input);
        assert!((gamma * w - 4.).abs() < 1e-13);
        if w < 1. {
            // T₂(x/w) alone has a genuinely unrepresentable gamma.
            tt.cores[0][2] = 1.;
            let before = TapeScope::with_active(|t| t.len());
            assert!(tt.eval_value_delta_gamma_generic(&[input]).is_err());
            assert_eq!(before, TapeScope::with_active(|t| t.len()));
        }
    }
}

#[test]
fn tensor_train_compression_preserves_extreme_output_units() {
    let cfg = ChebyshevTtConfig {
        degree: 4,
        ..Default::default()
    };
    for d in [2, 3] {
        for unit in [1e-240, 1e160, 1e240] {
            let tt = ChebyshevTensorTrain::<f64>::from_function(
                &vec![-1.; d],
                &vec![1.; d],
                &cfg,
                |x| unit * (1. + x[0] * x[1]),
            )
            .unwrap();
            let report = tt.eval_value_delta_gamma(&vec![0.5; d]).unwrap();
            assert!((report.value / unit - 1.25).abs() < 1e-13);
            assert!((report.delta[0] / unit - 0.5).abs() < 1e-12);
            assert!((report.cross_gamma[0][1] / unit - 1.0).abs() < 1e-11);
        }
    }
}

#[test]
fn tt_interpolant_returns_finite_greeks() {
    let tt = ChebyshevTensorTrain::<f64>::from_function(
        &[-1.0, -1.0],
        &[1.0, 1.0],
        &ChebyshevTtConfig::default(),
        |x| x[0] + x[1],
    )
    .unwrap();
    let r = tt.eval_value_delta_gamma(&[0.2, -0.1]).unwrap();
    assert!(r.value.is_finite() && r.delta.iter().all(|x| x.is_finite()));
    assert!((r.value - 0.1).abs() < 1e-14);
    assert!((r.delta[0] - 1.0).abs() < 1e-14 && (r.delta[1] - 1.0).abs() < 1e-14);
}

#[test]
fn chebyshev_tt_reproduces_constants_affines_additive_functions_and_ad_derivatives() {
    // 1. Constant f(x) == 1 across both even and odd degrees and positive shifted domains.
    for degree in [1, 7, 8, 16] {
        let cfg = ChebyshevTtConfig {
            degree,
            ..Default::default()
        };
        let tt = ChebyshevTensorTrain::<f64>::from_function(
            &[80.0, 10.0, -3.0],
            &[120.0, 30.0, 5.0],
            &cfg,
            |x| {
                // Verify no out-of-domain evaluation occurs during construction!
                assert!((80.0..=120.0).contains(&x[0]));
                assert!((10.0..=30.0).contains(&x[1]));
                assert!((-3.0..=5.0).contains(&x[2]));
                1.0
            },
        )
        .unwrap();
        for pt in [[80.0, 10.0, -3.0], [100.0, 20.0, 1.0], [120.0, 27.5, 4.2]] {
            assert!((tt.evaluate(&pt).unwrap() - 1.0).abs() < 1e-13);
        }
    }

    // 2. Smooth additive exp + sin reproduction to ~1e-12 at degree 16 + Dual/Dual2 AD parity.
    let cfg16 = ChebyshevTtConfig {
        degree: 16,
        ..Default::default()
    };
    let f = |x: &[f64]| 0.7 * x[0].exp() - 1.3 * (1.5 * x[1]).sin() + 0.4 * x[2] * x[2];
    let tt_f64 =
        ChebyshevTensorTrain::<f64>::from_function(&[0.1, -0.8, 1.0], &[1.3, 0.9, 3.0], &cfg16, f)
            .unwrap();
    let pt = [0.65_f64, -0.25_f64, 2.15_f64];
    let val = tt_f64.evaluate(&pt).unwrap();
    assert!((val - f(&pt)).abs() < 1e-12, "got {val} vs {}", f(&pt));

    let rep = tt_f64.eval_value_delta_gamma(&pt).unwrap();
    let exact_grad = [
        0.7 * pt[0].exp(),
        -1.3 * 1.5 * (1.5 * pt[1]).cos(),
        0.8 * pt[2],
    ];
    let exact_diag_hess = [0.7 * pt[0].exp(), 1.3 * 2.25 * (1.5 * pt[1]).sin(), 0.8];
    for i in 0..3 {
        assert!((rep.delta[i] - exact_grad[i]).abs() < 1e-10);
        assert!((rep.cross_gamma[i][i] - exact_diag_hess[i]).abs() < 1e-8);
    }

    // Dual2<3> generic Clenshaw evaluation preserves exact first and second AD derivatives.
    let tt_d2 = ChebyshevTensorTrain::<Dual2<3>>::from_function(
        &[0.1, -0.8, 1.0],
        &[1.3, 0.9, 3.0],
        &cfg16,
        f,
    )
    .unwrap();
    let x_d2 = [
        Dual2::<3>::variable(pt[0], 0),
        Dual2::<3>::variable(pt[1], 1),
        Dual2::<3>::variable(pt[2], 2),
    ];
    let y_d2 = tt_d2.evaluate(&x_d2).unwrap();
    assert!((y_d2.val - f(&pt)).abs() < 1e-12);
    for i in 0..3 {
        assert!((y_d2.d1[i] - exact_grad[i]).abs() < 1e-10);
        assert!((y_d2.d2[i][i] - exact_diag_hess[i]).abs() < 1e-8);
    }

    // Non-finite Dual derivative lane is rejected cleanly.
    let mut bad_dual = Dual::<1>::variable(0.5, 0);
    bad_dual.d[0] = f64::NAN;
    let tt_d1 =
        ChebyshevTensorTrain::<Dual<1>>::from_function(&[0.0], &[1.0], &cfg16, |x| x[0]).unwrap();
    assert!(tt_d1.evaluate(&[bad_dual]).is_err());
}

#[test]
fn chebyshev_tt_bounds_endpoint_ad_and_cholesky_scaled_symmetry_regressions() {
    use ql_dml::{ChebyshevTtError, cholesky_lower_generic};

    // 1. Corrupted domain bounds on struct fields are rejected in evaluate & eval_value_delta_gamma.
    let mut bad_tt = ChebyshevTensorTrain::<f64>::from_function(
        &[0.0],
        &[1.0],
        &ChebyshevTtConfig::default(),
        |x| x[0],
    )
    .unwrap();
    bad_tt.lower[0] = 2.0;
    assert_eq!(
        bad_tt.evaluate(&[0.5]),
        Err(ChebyshevTtError::InvalidDomain)
    );
    assert_eq!(
        bad_tt.eval_value_delta_gamma(&[0.5]),
        Err(ChebyshevTtError::InvalidDomain)
    );
    bad_tt.lower[0] = f64::NAN;
    assert_eq!(
        bad_tt.evaluate(&[0.5]),
        Err(ChebyshevTtError::InvalidDomain)
    );

    // 2. Wide domain [-1e308, 1e308] avoids overflow in mid/half/dz_dx.
    let wide = ChebyshevTensorTrain::<f64>::from_function(
        &[-1e308],
        &[1e308],
        &ChebyshevTtConfig {
            degree: 2,
            ..Default::default()
        },
        |_x| 3.5,
    )
    .unwrap();
    let rep_wide = wide.eval_value_delta_gamma(&[0.0]).unwrap();
    assert!((rep_wide.value - 3.5).abs() < 1e-12);
    assert!(rep_wide.delta[0].is_finite() && rep_wide.cross_gamma[0][0].is_finite());

    // 3. Exact boundary AD derivative preservation when (x - mid)/half rounds slightly past +-1.
    let tt_end = ChebyshevTensorTrain::<Dual2<1>>::from_function(
        &[0.1],
        &[1.3],
        &ChebyshevTtConfig {
            degree: 4,
            ..Default::default()
        },
        |x| x[0] * x[0] + 2.0 * x[0],
    )
    .unwrap();
    for edge in [0.1_f64, 1.3_f64] {
        let y = tt_end.evaluate(&[Dual2::<1>::variable(edge, 0)]).unwrap();
        assert!(
            (y.d1[0] - (2.0 * edge + 2.0)).abs() < 1e-12,
            "edge={edge}: got d1={}, expected {}",
            y.d1[0],
            2.0 * edge + 2.0
        );
        assert!(
            (y.d2[0][0] - 2.0).abs() < 1e-11,
            "edge={edge}: got d2={}, expected 2.0",
            y.d2[0][0]
        );
    }

    // 4. Poisoned non-finite core rejected on output finiteness check.
    let mut poisoned = ChebyshevTensorTrain::<f64>::from_function(
        &[0.0],
        &[1.0],
        &ChebyshevTtConfig::default(),
        |x| x[0],
    )
    .unwrap();
    poisoned.cores[0][0] = f64::INFINITY;
    assert_eq!(
        poisoned.evaluate(&[0.5]),
        Err(ChebyshevTtError::InvalidDomain)
    );
    assert_eq!(
        poisoned.eval_value_delta_gamma(&[0.5]),
        Err(ChebyshevTtError::InvalidDomain)
    );

    // 5. cholesky_lower_generic scaled symmetry tolerance & symmetrized off-diagonal AD lanes.
    let scale = 1e8_f64;
    let c_scaled = vec![
        vec![scale, 0.5 * scale + 1e-5],
        vec![0.5 * scale - 1e-5, scale],
    ];
    let l_scaled = cholesky_lower_generic(&c_scaled).unwrap();
    assert!((l_scaled[0][0] - 1e4).abs() < 1e-9);
    assert!((l_scaled[1][0] - 0.5e4).abs() < 1e-6);

    // Perturbing only upper triangle c[0][1] vs only lower triangle c[1][0] gives identical 0.5*deriv.
    let c_upper = vec![
        vec![Dual::<1>::from_value(4.0), Dual::<1>::variable(1.0, 0)],
        vec![Dual::<1>::from_value(1.0), Dual::<1>::from_value(4.0)],
    ];
    let c_lower = vec![
        vec![Dual::<1>::from_value(4.0), Dual::<1>::from_value(1.0)],
        vec![Dual::<1>::variable(1.0, 0), Dual::<1>::from_value(4.0)],
    ];
    let lu = cholesky_lower_generic(&c_upper).unwrap();
    let ll = cholesky_lower_generic(&c_lower).unwrap();
    assert!((lu[1][0].d[0] - ll[1][0].d[0]).abs() < 1e-14);
    assert!((lu[1][0].d[0] - 0.25).abs() < 1e-14);
}

/// Central finite-difference gradient and full Hessian helper for independent verification.
fn fd_grad_and_hess(f: impl Fn(&[f64]) -> f64, x: &[f64], h: f64) -> (Vec<f64>, Vec<Vec<f64>>) {
    let d = x.len();
    let f0 = f(x);
    let mut grad = vec![0.0_f64; d];
    let mut hess = vec![vec![0.0_f64; d]; d];
    let mut p = x.to_vec();

    for i in 0..d {
        p[i] = x[i] + h;
        let fp = f(&p);
        p[i] = x[i] - h;
        let fm = f(&p);
        p[i] = x[i];
        grad[i] = (fp - fm) / (2.0 * h);
        hess[i][i] = (fp - 2.0 * f0 + fm) / (h * h);
    }

    for i in 0..d {
        for j in (i + 1)..d {
            p[i] = x[i] + h;
            p[j] = x[j] + h;
            let fpp = f(&p);
            p[j] = x[j] - h;
            let fpm = f(&p);
            p[i] = x[i] - h;
            p[j] = x[j] + h;
            let fmp = f(&p);
            p[j] = x[j] - h;
            let fmm = f(&p);
            p[i] = x[i];
            p[j] = x[j];
            let hij = (fpp - fpm - fmp + fmm) / (4.0 * h * h);
            hess[i][j] = hij;
            hess[j][i] = hij;
        }
    }
    (grad, hess)
}

#[test]
fn chebyshev_tt_4d_and_6d_coupled_polynomials_exact_recovery_and_cross_gammas() {
    // 1. 4D coupled product/correlation polynomial on asymmetric domain.
    let f4 = |x: &[f64]| {
        1.5 + 0.7 * x[0] * x[1] - 1.2 * x[1] * x[2] + 0.9 * x[0] * x[2] * x[3]
            - 0.5 * x[0] * x[0] * x[3]
            + 0.4 * x[1] * x[1] * x[2] * x[2]
            + 0.3 * x[0] * x[1] * x[2] * x[3]
    };
    let lower4 = [0.5, -1.2, 2.0, -0.4];
    let upper4 = [2.1, 0.8, 4.5, 1.6];
    let cfg4 = ChebyshevTtConfig {
        degree: 6,
        max_rank: 12,
        tolerance: 1e-13,
    };
    let tt4 = ChebyshevTensorTrain::<f64>::from_function(&lower4, &upper4, &cfg4, f4).unwrap();
    assert!(tt4.ranks.iter().all(|&r| r >= 1 && r <= cfg4.max_rank));
    assert!(
        tt4.ranks[1..4].iter().any(|&r| r > 1),
        "non-separable 4D polynomial must use multi-rank TT cores, got {:?}",
        tt4.ranks
    );

    let x4 = [1.35, -0.25, 3.15, 0.72];
    let rep4 = tt4.eval_value_delta_gamma(&x4).unwrap();
    assert!((rep4.value - f4(&x4)).abs() < 1e-12);
    assert!((tt4.evaluate(&x4).unwrap() - rep4.value).abs() < 1e-14);

    let exact_grad4 = [
        0.7 * x4[1] + 0.9 * x4[2] * x4[3] - x4[0] * x4[3] + 0.3 * x4[1] * x4[2] * x4[3],
        0.7 * x4[0] - 1.2 * x4[2] + 0.8 * x4[1] * x4[2] * x4[2] + 0.3 * x4[0] * x4[2] * x4[3],
        -1.2 * x4[1]
            + 0.9 * x4[0] * x4[3]
            + 0.8 * x4[1] * x4[1] * x4[2]
            + 0.3 * x4[0] * x4[1] * x4[3],
        0.9 * x4[0] * x4[2] - 0.5 * x4[0] * x4[0] + 0.3 * x4[0] * x4[1] * x4[2],
    ];
    let exact_hess4 = [
        [
            -x4[3],
            0.7 + 0.3 * x4[2] * x4[3],
            0.9 * x4[3] + 0.3 * x4[1] * x4[3],
            0.9 * x4[2] - x4[0] + 0.3 * x4[1] * x4[2],
        ],
        [
            0.7 + 0.3 * x4[2] * x4[3],
            0.8 * x4[2] * x4[2],
            -1.2 + 1.6 * x4[1] * x4[2] + 0.3 * x4[0] * x4[3],
            0.3 * x4[0] * x4[2],
        ],
        [
            0.9 * x4[3] + 0.3 * x4[1] * x4[3],
            -1.2 + 1.6 * x4[1] * x4[2] + 0.3 * x4[0] * x4[3],
            0.8 * x4[1] * x4[1],
            0.9 * x4[0] + 0.3 * x4[0] * x4[1],
        ],
        [
            0.9 * x4[2] - x4[0] + 0.3 * x4[1] * x4[2],
            0.3 * x4[0] * x4[2],
            0.9 * x4[0] + 0.3 * x4[0] * x4[1],
            0.0,
        ],
    ];

    let (fd_g4, fd_h4) = fd_grad_and_hess(f4, &x4, 1e-4);
    for i in 0..4 {
        assert!(
            (rep4.delta[i] - exact_grad4[i]).abs() < 1e-11,
            "4D delta[{i}]: got {} vs exact {}",
            rep4.delta[i],
            exact_grad4[i]
        );
        assert!((rep4.delta[i] - fd_g4[i]).abs() < 1e-6);
        for j in 0..4 {
            assert!(
                (rep4.cross_gamma[i][j] - exact_hess4[i][j]).abs() < 1e-10,
                "4D gamma[{i}][{j}]: got {} vs exact {}",
                rep4.cross_gamma[i][j],
                exact_hess4[i][j]
            );
            assert!((rep4.cross_gamma[i][j] - rep4.cross_gamma[j][i]).abs() < 1e-14);
            assert!((rep4.cross_gamma[i][j] - fd_h4[i][j]).abs() < 1e-6);
            if i != j {
                assert!(
                    rep4.cross_gamma[i][j].abs() > 0.05,
                    "off-diagonal cross_gamma[{i}][{j}] should be non-zero"
                );
            }
        }
    }

    // 2. 6D coupled correlation quadratic + cubic basket polynomial.
    let lin6 = [0.6, -0.4, 0.85, -0.3, 0.5, 0.25];
    let diag6 = [0.35, 0.22, -0.18, 0.41, 0.15, -0.27];
    let pair6 = [
        [0.0, 0.45, -0.20, 0.12, -0.33, 0.19],
        [0.45, 0.0, 0.31, -0.25, 0.14, -0.22],
        [-0.20, 0.31, 0.0, 0.38, -0.16, 0.27],
        [0.12, -0.25, 0.38, 0.0, 0.29, -0.11],
        [-0.33, 0.14, -0.16, 0.29, 0.0, 0.42],
        [0.19, -0.22, 0.27, -0.11, 0.42, 0.0],
    ];
    let f6 = |x: &[f64]| {
        let mut s = 2.0_f64;
        for i in 0..6 {
            s += lin6[i] * x[i] + diag6[i] * x[i] * x[i];
            for j in (i + 1)..6 {
                s += pair6[i][j] * x[i] * x[j];
            }
        }
        s + 0.25 * x[0] * x[2] * x[4] - 0.18 * x[1] * x[3] * x[5]
    };
    let lower6 = [-1.0, 0.2, -0.5, 1.0, -0.8, 0.0];
    let upper6 = [1.2, 2.0, 1.5, 2.8, 0.9, 1.8];
    let cfg6 = ChebyshevTtConfig {
        degree: 4,
        max_rank: 12,
        tolerance: 1e-13,
    };
    let tt6 = ChebyshevTensorTrain::<f64>::from_function(&lower6, &upper6, &cfg6, f6).unwrap();
    assert!(tt6.ranks.iter().all(|&r| r >= 1 && r <= cfg6.max_rank));

    let x6 = [0.35, 1.15, 0.42, 1.85, -0.12, 0.93];
    let rep6 = tt6.eval_value_delta_gamma(&x6).unwrap();
    assert!(
        (rep6.value - f6(&x6)).abs() < 1e-12,
        "6D value mismatch: got {} vs {}",
        rep6.value,
        f6(&x6)
    );

    let mut exact_g6 = [0.0_f64; 6];
    let mut exact_h6 = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        exact_g6[i] = lin6[i] + 2.0 * diag6[i] * x6[i];
        exact_h6[i][i] = 2.0 * diag6[i];
        for j in 0..6 {
            if i != j {
                exact_g6[i] += pair6[i][j] * x6[j];
                exact_h6[i][j] = pair6[i][j];
            }
        }
    }
    exact_g6[0] += 0.25 * x6[2] * x6[4];
    exact_g6[2] += 0.25 * x6[0] * x6[4];
    exact_g6[4] += 0.25 * x6[0] * x6[2];
    exact_g6[1] -= 0.18 * x6[3] * x6[5];
    exact_g6[3] -= 0.18 * x6[1] * x6[5];
    exact_g6[5] -= 0.18 * x6[1] * x6[3];
    exact_h6[0][2] += 0.25 * x6[4];
    exact_h6[2][0] += 0.25 * x6[4];
    exact_h6[0][4] += 0.25 * x6[2];
    exact_h6[4][0] += 0.25 * x6[2];
    exact_h6[2][4] += 0.25 * x6[0];
    exact_h6[4][2] += 0.25 * x6[0];
    exact_h6[1][3] -= 0.18 * x6[5];
    exact_h6[3][1] -= 0.18 * x6[5];
    exact_h6[1][5] -= 0.18 * x6[3];
    exact_h6[5][1] -= 0.18 * x6[3];
    exact_h6[3][5] -= 0.18 * x6[1];
    exact_h6[5][3] -= 0.18 * x6[1];

    for i in 0..6 {
        assert!(
            (rep6.delta[i] - exact_g6[i]).abs() < 1e-11,
            "6D delta[{i}]: got {} vs {}",
            rep6.delta[i],
            exact_g6[i]
        );
        for j in 0..6 {
            assert!(
                (rep6.cross_gamma[i][j] - exact_h6[i][j]).abs() < 1e-10,
                "6D gamma[{i}][{j}]: got {} vs {}",
                rep6.cross_gamma[i][j],
                exact_h6[i][j]
            );
        }
    }
}

#[test]
fn chebyshev_tt_4d_correlated_gaussian_bump_and_5d_log_sum_exp() {
    // 1. 4D non-separable anisotropic Gaussian bump: exp(-0.5 * (x - mu)^T H (x - mu)).
    let mu = [0.25, -0.15, 0.30, -0.20];
    let h_mat = [
        [1.10, 0.35, -0.22, 0.18],
        [0.35, 0.95, 0.28, -0.15],
        [-0.22, 0.28, 1.05, 0.32],
        [0.18, -0.15, 0.32, 0.90],
    ];
    let gauss = |x: &[f64]| {
        let dx = [x[0] - mu[0], x[1] - mu[1], x[2] - mu[2], x[3] - mu[3]];
        let mut quad = 0.0_f64;
        for i in 0..4 {
            for j in 0..4 {
                quad += dx[i] * h_mat[i][j] * dx[j];
            }
        }
        (-0.5 * quad).exp()
    };
    let lower = [-0.6, -0.6, -0.6, -0.6];
    let upper = [0.8, 0.8, 0.8, 0.8];
    let cfg = ChebyshevTtConfig {
        degree: 10,
        max_rank: 16,
        tolerance: 1e-10,
    };
    let tt_g = ChebyshevTensorTrain::<f64>::from_function(&lower, &upper, &cfg, gauss).unwrap();

    let pt = [0.05, 0.22, -0.10, 0.18];
    let rep = tt_g.eval_value_delta_gamma(&pt).unwrap();
    let f_val = gauss(&pt);
    assert!(
        (rep.value - f_val).abs() < 1e-8,
        "4D Gaussian value: got {} vs {}",
        rep.value,
        f_val
    );

    let dx = [pt[0] - mu[0], pt[1] - mu[1], pt[2] - mu[2], pt[3] - mu[3]];
    let mut h_dx = [0.0_f64; 4];
    for i in 0..4 {
        for j in 0..4 {
            h_dx[i] += h_mat[i][j] * dx[j];
        }
    }
    let (_, fd_h) = fd_grad_and_hess(gauss, &pt, 1e-4);
    for i in 0..4 {
        let exact_d = -f_val * h_dx[i];
        assert!(
            (rep.delta[i] - exact_d).abs() < 1e-7,
            "4D Gaussian delta[{i}]: got {} vs {}",
            rep.delta[i],
            exact_d
        );
        for j in 0..4 {
            let exact_hij = f_val * (h_dx[i] * h_dx[j] - h_mat[i][j]);
            assert!(
                (rep.cross_gamma[i][j] - exact_hij).abs() < 1e-6,
                "4D Gaussian gamma[{i}][{j}]: got {} vs {}",
                rep.cross_gamma[i][j],
                exact_hij
            );
            assert!((rep.cross_gamma[i][j] - fd_h[i][j]).abs() < 1e-6);
            if i != j {
                assert!(rep.cross_gamma[i][j].abs() > 1e-2);
            }
        }
    }

    // 2. 5D coupled LogSumExp (smooth softmax basket): log(sum_k w_k exp(beta * x_k)).
    let w5 = [0.25, 0.15, 0.30, 0.10, 0.20];
    let beta = 0.85_f64;
    let lse5 = |x: &[f64]| {
        let mut s = 0.0_f64;
        for k in 0..5 {
            s += w5[k] * (beta * x[k]).exp();
        }
        s.ln()
    };
    let lower5 = [-0.5, -0.5, -0.5, -0.5, -0.5];
    let upper5 = [0.7, 0.7, 0.7, 0.7, 0.7];
    let cfg5 = ChebyshevTtConfig {
        degree: 8,
        max_rank: 12,
        tolerance: 1e-10,
    };
    let tt_lse = ChebyshevTensorTrain::<f64>::from_function(&lower5, &upper5, &cfg5, lse5).unwrap();
    let x5 = [0.12, -0.18, 0.35, 0.04, -0.25];
    let rep5 = tt_lse.eval_value_delta_gamma(&x5).unwrap();
    assert!((rep5.value - lse5(&x5)).abs() < 1e-8);

    let terms: Vec<f64> = (0..5).map(|k| w5[k] * (beta * x5[k]).exp()).collect();
    let sum_t: f64 = terms.iter().sum();
    let probs: Vec<f64> = terms.iter().map(|&t| t / sum_t).collect();
    for i in 0..5 {
        let exact_di = beta * probs[i];
        assert!(
            (rep5.delta[i] - exact_di).abs() < 1e-7,
            "5D LSE delta[{i}]: got {} vs {}",
            rep5.delta[i],
            exact_di
        );
        for j in 0..5 {
            let exact_hij = if i == j {
                beta * beta * probs[i] * (1.0 - probs[i])
            } else {
                -beta * beta * probs[i] * probs[j]
            };
            assert!(
                (rep5.cross_gamma[i][j] - exact_hij).abs() < 1e-6,
                "5D LSE gamma[{i}][{j}]: got {} vs {}",
                rep5.cross_gamma[i][j],
                exact_hij
            );
            if i != j {
                assert!(rep5.cross_gamma[i][j] < -1e-3);
            }
        }
    }
}

/// Generic Black-Scholes geometric basket call price (exact closed form for arbitrary dimension).
fn bs_geometric_basket_call<T: ql_ad::Real>(
    spots: &[T],
    weights: &[f64],
    vols: &[f64],
    corr: &[Vec<f64>],
    strike: f64,
    rate: f64,
    maturity: f64,
) -> T {
    let d = spots.len();
    let mut var_g = 0.0_f64;
    let mut avg_var = 0.0_f64;
    for i in 0..d {
        avg_var += weights[i] * vols[i] * vols[i];
        for j in 0..d {
            var_g += weights[i] * weights[j] * vols[i] * vols[j] * corr[i][j];
        }
    }
    let sigma_g = var_g.sqrt();
    let mu_g = rate - 0.5 * avg_var + 0.5 * var_g;
    let mut log_g0 = T::zero();
    for i in 0..d {
        log_g0 += spots[i].ln() * weights[i];
    }
    let g0 = log_g0.exp();
    let sqrt_t = maturity.sqrt();
    let d1 = (log_g0 - strike.ln() + (mu_g + 0.5 * var_g) * maturity) / (sigma_g * sqrt_t);
    let d2 = d1 - sigma_g * sqrt_t;
    let disc = (-rate * maturity).exp();
    let fwd_factor = (mu_g * maturity).exp();
    (g0 * fwd_factor * ql_math::norm_cdf(d1) - ql_math::norm_cdf(d2) * strike) * disc
}

/// Exact Margrabe exchange option max(S_a - S_b, 0) in generic `<T: Real>`.
fn bs_margrabe_exchange<T: ql_ad::Real>(
    s_a: T,
    s_b: T,
    vol_a: f64,
    vol_b: f64,
    rho_ab: f64,
    maturity: f64,
) -> T {
    let sig = (vol_a * vol_a + vol_b * vol_b - 2.0 * rho_ab * vol_a * vol_b).sqrt();
    let vol_sqrt_t = sig * maturity.sqrt();
    let d1 = (s_a / s_b).ln() / vol_sqrt_t + 0.5 * vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    s_a * ql_math::norm_cdf(d1) - s_b * ql_math::norm_cdf(d2)
}

#[test]
fn chebyshev_tt_4d_and_5d_black_scholes_basket_and_rainbow_cross_gammas() {
    // 1. 4D Black-Scholes Basket + Margrabe Rainbow structure (contains both positive and negative
    //    off-diagonal cross-Gammas!).
    let w4 = [0.30, 0.25, 0.25, 0.20];
    let vols4 = [0.22, 0.28, 0.25, 0.30];
    let corr4 = vec![
        vec![1.0, 0.55, 0.35, 0.25],
        vec![0.55, 1.0, 0.45, 0.30],
        vec![0.35, 0.45, 1.0, 0.50],
        vec![0.25, 0.30, 0.50, 1.0],
    ];
    let strike4 = 98.0;
    let rate = 0.03;
    let maturity = 1.25;

    let price4_generic = |s: &[Dual2<4>]| {
        bs_geometric_basket_call(s, &w4, &vols4, &corr4, strike4, rate, maturity)
            + bs_margrabe_exchange(s[0], s[1], vols4[0], vols4[1], corr4[0][1], maturity) * 0.4
    };
    let price4_f64 = |s: &[f64]| {
        bs_geometric_basket_call(s, &w4, &vols4, &corr4, strike4, rate, maturity)
            + bs_margrabe_exchange(s[0], s[1], vols4[0], vols4[1], corr4[0][1], maturity) * 0.4
    };

    let lower4 = [82.0, 82.0, 82.0, 82.0];
    let upper4 = [118.0, 118.0, 118.0, 118.0];
    let cfg4 = ChebyshevTtConfig {
        degree: 10,
        max_rank: 16,
        tolerance: 1e-10,
    };
    let tt4 =
        ChebyshevTensorTrain::<f64>::from_function(&lower4, &upper4, &cfg4, price4_f64).unwrap();
    assert!(tt4.ranks.iter().all(|&r| r >= 1 && r <= cfg4.max_rank));

    let spot4 = [101.5, 97.2, 104.0, 95.8];
    let rep4 = tt4.eval_value_delta_gamma(&spot4).unwrap();
    let exact4_ad = price4_generic(&[
        Dual2::<4>::variable(spot4[0], 0),
        Dual2::<4>::variable(spot4[1], 1),
        Dual2::<4>::variable(spot4[2], 2),
        Dual2::<4>::variable(spot4[3], 3),
    ]);
    let (fd_g4, fd_h4) = fd_grad_and_hess(price4_f64, &spot4, 1e-3);

    assert!(
        (rep4.value - exact4_ad.val).abs() < 1e-7,
        "4D BS basket+rainbow price: got {} vs {}",
        rep4.value,
        exact4_ad.val
    );
    // Verify opposite signs appear across off-diagonal cross-Gammas (Margrabe negative vs basket positive).
    assert!(rep4.cross_gamma[0][1] < -1e-3);
    assert!(rep4.cross_gamma[2][3] > 1e-4);
    for i in 0..4 {
        assert!(
            (rep4.delta[i] - exact4_ad.d1[i]).abs() < 1e-6,
            "4D BS delta[{i}]: got {} vs {}",
            rep4.delta[i],
            exact4_ad.d1[i]
        );
        assert!((rep4.delta[i] - fd_g4[i]).abs() < 1e-6);
        for j in 0..4 {
            assert!(
                (rep4.cross_gamma[i][j] - exact4_ad.d2[i][j]).abs() < 1e-6,
                "4D BS cross_gamma[{i}][{j}]: got {} vs exact {}",
                rep4.cross_gamma[i][j],
                exact4_ad.d2[i][j]
            );
            assert!((rep4.cross_gamma[i][j] - fd_h4[i][j]).abs() < 1e-6);
        }
    }

    // 2. 5D Black-Scholes Correlated Geometric Basket Call.
    let w5 = [0.22, 0.18, 0.24, 0.16, 0.20];
    let vols5 = [0.20, 0.25, 0.23, 0.28, 0.22];
    let corr5 = vec![
        vec![1.0, 0.50, 0.30, 0.20, 0.35],
        vec![0.50, 1.0, 0.40, 0.25, 0.30],
        vec![0.30, 0.40, 1.0, 0.45, 0.25],
        vec![0.20, 0.25, 0.45, 1.0, 0.55],
        vec![0.35, 0.30, 0.25, 0.55, 1.0],
    ];
    let strike5 = 100.0;
    let maturity5 = 1.5;
    let price5_f64 =
        |s: &[f64]| bs_geometric_basket_call(s, &w5, &vols5, &corr5, strike5, rate, maturity5);
    let price5_ad =
        |s: &[Dual2<5>]| bs_geometric_basket_call(s, &w5, &vols5, &corr5, strike5, rate, maturity5);

    let lower5 = [85.0; 5];
    let upper5 = [115.0; 5];
    let cfg5 = ChebyshevTtConfig {
        degree: 8,
        max_rank: 12,
        tolerance: 1e-10,
    };
    let tt5 =
        ChebyshevTensorTrain::<f64>::from_function(&lower5, &upper5, &cfg5, price5_f64).unwrap();
    assert!(tt5.ranks.iter().all(|&r| r >= 1 && r <= cfg5.max_rank));

    let spot5 = [102.0, 96.5, 105.0, 98.0, 101.2];
    let rep5 = tt5.eval_value_delta_gamma(&spot5).unwrap();
    let exact5_ad = price5_ad(&[
        Dual2::<5>::variable(spot5[0], 0),
        Dual2::<5>::variable(spot5[1], 1),
        Dual2::<5>::variable(spot5[2], 2),
        Dual2::<5>::variable(spot5[3], 3),
        Dual2::<5>::variable(spot5[4], 4),
    ]);
    assert!(
        (rep5.value - exact5_ad.val).abs() < 1e-7,
        "5D BS basket price: got {} vs {}",
        rep5.value,
        exact5_ad.val
    );
    for i in 0..5 {
        assert!(
            (rep5.delta[i] - exact5_ad.d1[i]).abs() < 1e-6,
            "5D BS delta[{i}]: got {} vs {}",
            rep5.delta[i],
            exact5_ad.d1[i]
        );
        for j in 0..5 {
            assert!(
                (rep5.cross_gamma[i][j] - exact5_ad.d2[i][j]).abs() < 1e-6,
                "5D BS cross_gamma[{i}][{j}]: got {} vs {}",
                rep5.cross_gamma[i][j],
                exact5_ad.d2[i][j]
            );
            if i != j {
                assert!(rep5.cross_gamma[i][j] > 1e-5);
            }
        }
    }
}

#[test]
fn chebyshev_tt_rank_compression_tolerance_convergence_and_variable_degrees() {
    let lower = [-0.5, -0.5, -0.5, -0.5];
    let upper = [0.7, 0.7, 0.7, 0.7];
    let cfg = ChebyshevTtConfig {
        degree: 8,
        max_rank: 10,
        tolerance: 1e-11,
    };

    // 1. Exact minimal TT-ranks after TT-rounding:
    //    constant -> rank 1, separable product -> rank 1, separable additive -> rank 2.
    let tt_const =
        ChebyshevTensorTrain::<f64>::from_function(&lower, &upper, &cfg, |_| 3.5).unwrap();
    assert_eq!(tt_const.ranks, vec![1, 1, 1, 1, 1]);

    let tt_prod = ChebyshevTensorTrain::<f64>::from_function(&lower, &upper, &cfg, |x| {
        x[0].sin() * x[1].exp() * (1.0 + x[2] * x[2]) * x[3].cos()
    })
    .unwrap();
    assert_eq!(tt_prod.ranks, vec![1, 1, 1, 1, 1]);

    let tt_add = ChebyshevTensorTrain::<f64>::from_function(&lower, &upper, &cfg, |x| {
        x[0].exp() + (1.2 * x[1]).sin() + x[2] * x[2] - 0.5 * x[3].cos()
    })
    .unwrap();
    assert_eq!(tt_add.ranks, vec![1, 2, 2, 2, 1]);

    // 2. Rank-cap compression & monotone accuracy vs max_rank on 4D coupled Gaussian.
    let coupled = |x: &[f64]| {
        let q = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] + 0.7 * x[0] * x[1]
            - 0.6 * x[1] * x[2]
            + 0.65 * x[2] * x[3]
            + 0.45 * x[0] * x[3];
        (-0.8 * q).exp()
    };
    let test_pts = [
        [0.1, -0.2, 0.3, -0.1],
        [-0.35, 0.45, -0.25, 0.55],
        [0.5, 0.4, -0.4, 0.2],
        [-0.1, -0.3, 0.6, 0.45],
    ];
    let mut prev_err = f64::INFINITY;
    for max_rank in [1_usize, 2, 4, 8, 16] {
        let tt = ChebyshevTensorTrain::<f64>::from_function(
            &lower,
            &upper,
            &ChebyshevTtConfig {
                degree: 10,
                max_rank,
                tolerance: 1e-12,
            },
            coupled,
        )
        .unwrap();
        assert!(tt.ranks.iter().all(|&r| r >= 1 && r <= max_rank));
        let err = test_pts
            .iter()
            .map(|p| (tt.evaluate(p).unwrap() - coupled(p)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            err <= prev_err + 1e-12,
            "max_rank={max_rank}: error {err} did not improve over {prev_err}"
        );
        prev_err = err;
    }
    assert!(
        prev_err < 1e-7,
        "rank-16 coupled 4D Gaussian err={prev_err}"
    );

    // 3. Tolerance convergence & adaptive rank reduction at looser tolerances.
    let mut tol_errs = Vec::new();
    let mut tol_max_ranks = Vec::new();
    for tol in [1e-2, 1e-4, 1e-6, 1e-9] {
        let tt = ChebyshevTensorTrain::<f64>::from_function(
            &lower,
            &upper,
            &ChebyshevTtConfig {
                degree: 12,
                max_rank: 20,
                tolerance: tol,
            },
            coupled,
        )
        .unwrap();
        let err = test_pts
            .iter()
            .map(|p| (tt.evaluate(p).unwrap() - coupled(p)).abs())
            .fold(0.0_f64, f64::max);
        tol_errs.push(err);
        tol_max_ranks.push(*tt.ranks.iter().max().unwrap());
    }
    assert!(tol_errs[0] > tol_errs[2] && tol_errs[2] > tol_errs[3]);
    assert!(tol_errs[3] < 1e-8, "tol=1e-9 err={}", tol_errs[3]);
    assert!(
        tol_max_ranks[0] < tol_max_ranks[3],
        "looser tolerance should compress ranks more: {:?}",
        tol_max_ranks
    );

    // 4. Non-uniform per-axis degrees via from_function_with_degrees.
    let var_fn = |x: &[f64]| {
        (1.0 + 2.0 * x[0] + x[0] * x[0]) * (1.8 * x[1]).sin()
            + x[2] * x[2] * x[2] * (0.8 * x[3]).exp()
            + 0.5 * x[0] * x[1] * x[2] * x[3]
    };
    let tt_var = ChebyshevTensorTrain::<f64>::from_function_with_degrees(
        &lower,
        &upper,
        &[2, 12, 3, 12],
        10,
        1e-12,
        var_fn,
    )
    .unwrap();
    let pt = [0.22, -0.31, 0.44, 0.19];
    let rep_var = tt_var.eval_value_delta_gamma(&pt).unwrap();
    let (fd_g, fd_h) = fd_grad_and_hess(var_fn, &pt, 1e-4);
    assert!((rep_var.value - var_fn(&pt)).abs() < 1e-10);
    for i in 0..4 {
        assert!((rep_var.delta[i] - fd_g[i]).abs() < 1e-6);
        for j in 0..4 {
            assert!((rep_var.cross_gamma[i][j] - fd_h[i][j]).abs() < 1e-6);
        }
    }
}

#[test]
fn chebyshev_tt_edge_cases_1d_2d_large_cross_zero_validation_and_clamping() {
    use ql_dml::ChebyshevTtError;

    // 1. 1D smooth function value, delta, and gamma.
    let f1 = |x: &[f64]| (2.0 * x[0]).sin() * (-0.3 * x[0]).exp();
    let tt1 = ChebyshevTensorTrain::<f64>::from_function(
        &[-1.0],
        &[1.5],
        &ChebyshevTtConfig {
            degree: 18,
            max_rank: 4,
            tolerance: 1e-12,
        },
        f1,
    )
    .unwrap();
    assert_eq!(tt1.ranks, vec![1, 1]);
    let rep1 = tt1.eval_value_delta_gamma(&[0.37]).unwrap();
    let (g1, h1) = fd_grad_and_hess(f1, &[0.37], 1e-4);
    assert!((rep1.value - f1(&[0.37])).abs() < 1e-12);
    assert!((rep1.delta[0] - g1[0]).abs() < 1e-6);
    assert!((rep1.cross_gamma[0][0] - h1[0][0]).abs() < 1e-6);

    // 2. 2D non-separable function on BOTH small exact-SVD grid (degree 14) and large 2D
    //    alternating maxvol-cross grid (degree 64 -> 65*65 = 4225 > 4096).
    let f2 = |x: &[f64]| (x[0] * x[1]).sin() + (0.4 * x[0] - 0.3 * x[1] * x[1]).exp();
    let pt2 = [0.42, -0.63];
    let (g2, h2) = fd_grad_and_hess(f2, &pt2, 1e-4);
    for deg in [14_usize, 64_usize] {
        let tt2 = ChebyshevTensorTrain::<f64>::from_function(
            &[-1.0, -1.0],
            &[1.2, 1.1],
            &ChebyshevTtConfig {
                degree: deg,
                max_rank: 14,
                tolerance: 1e-11,
            },
            f2,
        )
        .unwrap();
        let rep2 = tt2.eval_value_delta_gamma(&pt2).unwrap();
        assert!(
            (rep2.value - f2(&pt2)).abs() < 1e-9,
            "2D deg={deg} value mismatch"
        );
        for i in 0..2 {
            assert!((rep2.delta[i] - g2[i]).abs() < 1e-6);
            for j in 0..2 {
                assert!((rep2.cross_gamma[i][j] - h2[i][j]).abs() < 1e-6);
            }
        }
        assert!(rep2.cross_gamma[0][1].abs() > 0.5);
    }

    // 3. Identically zero function in 1D, 2D, and 4D.
    for dim in [1_usize, 2, 4] {
        let lo = vec![-1.0; dim];
        let hi = vec![1.0; dim];
        let tt0 = ChebyshevTensorTrain::<f64>::from_function(
            &lo,
            &hi,
            &ChebyshevTtConfig {
                degree: 4,
                max_rank: 4,
                tolerance: 1e-10,
            },
            |_| 0.0,
        )
        .unwrap();
        assert_eq!(tt0.ranks, vec![1; dim + 1]);
        let rep0 = tt0.eval_value_delta_gamma(&vec![0.2; dim]).unwrap();
        assert_eq!(rep0.value, 0.0);
        assert!(rep0.delta.iter().all(|&v| v == 0.0));
        assert!(rep0.cross_gamma.iter().flatten().all(|&v| v == 0.0));
    }

    // 4. Out-of-bounds query clamps coordinate to boundary and zeroes out-of-bounds Greeks.
    let tt3 = ChebyshevTensorTrain::<f64>::from_function(
        &[0.0, 0.0, 0.0],
        &[2.0, 2.0, 2.0],
        &ChebyshevTtConfig {
            degree: 4,
            max_rank: 6,
            tolerance: 1e-12,
        },
        |x| x[0] * x[1] + 2.0 * x[0] * x[2] + x[1] * x[2],
    )
    .unwrap();
    let rep_oob = tt3.eval_value_delta_gamma(&[1.0, 3.5, 0.5]).unwrap();
    // Clamped x[1] -> 2.0: value = 1*2 + 2*1*0.5 + 2*0.5 = 4.0; d/dx0 = 2 + 1 = 3; d2/dx0dx2 = 2.
    assert!((rep_oob.value - 4.0).abs() < 1e-12);
    assert!((rep_oob.delta[0] - 3.0).abs() < 1e-11);
    assert_eq!(rep_oob.delta[1], 0.0);
    assert!((rep_oob.delta[2] - 4.0).abs() < 1e-11);
    assert!((rep_oob.cross_gamma[0][2] - 2.0).abs() < 1e-10);
    assert_eq!(rep_oob.cross_gamma[0][1], 0.0);
    assert_eq!(rep_oob.cross_gamma[1][1], 0.0);
    assert_eq!(rep_oob.cross_gamma[1][2], 0.0);

    // 5. Input & struct validation error paths.
    let valid_cfg = ChebyshevTtConfig::default();
    assert_eq!(
        ChebyshevTensorTrain::<f64>::from_function(&[], &[], &valid_cfg, |_| 1.0),
        Err(ChebyshevTtError::InvalidDomain)
    );
    assert_eq!(
        ChebyshevTensorTrain::<f64>::from_function(&[0.0], &[1.0, 2.0], &valid_cfg, |_| 1.0),
        Err(ChebyshevTtError::DimensionMismatch)
    );
    assert_eq!(
        ChebyshevTensorTrain::<f64>::from_function(&[1.0], &[1.0], &valid_cfg, |_| 1.0),
        Err(ChebyshevTtError::InvalidDomain)
    );
    assert_eq!(
        ChebyshevTensorTrain::<f64>::from_function(
            &[0.0],
            &[1.0],
            &ChebyshevTtConfig {
                max_rank: 0,
                ..valid_cfg
            },
            |_| 1.0
        ),
        Err(ChebyshevTtError::RankDeficient)
    );
    for bad_tol in [0.0, -1e-6, f64::NAN, f64::INFINITY] {
        assert_eq!(
            ChebyshevTensorTrain::<f64>::from_function(
                &[0.0],
                &[1.0],
                &ChebyshevTtConfig {
                    tolerance: bad_tol,
                    ..valid_cfg
                },
                |_| 1.0
            ),
            Err(ChebyshevTtError::InvalidDomain)
        );
    }
    assert_eq!(
        ChebyshevTensorTrain::<f64>::from_function(&[0.0, 0.0], &[1.0, 1.0], &valid_cfg, |_| {
            f64::NAN
        }),
        Err(ChebyshevTtError::InvalidDomain)
    );
    assert_eq!(
        ChebyshevTensorTrain::<f64>::from_function_with_degrees(
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[4],
            4,
            1e-8,
            |_| 1.0
        ),
        Err(ChebyshevTtError::DimensionMismatch)
    );

    let mut bad_ranks = tt3.clone();
    bad_ranks.ranks[1] = 0;
    assert_eq!(
        bad_ranks.evaluate(&[1.0, 1.0, 1.0]),
        Err(ChebyshevTtError::RankDeficient)
    );
    bad_ranks.ranks[0] = 2;
    assert_eq!(
        bad_ranks.evaluate(&[1.0, 1.0, 1.0]),
        Err(ChebyshevTtError::DimensionMismatch)
    );
}

#[test]
fn tt_construction_rejects_an_unrepresentable_degree_or_coefficient() {
    use ql_ad::TapeScope;
    use ql_dml::ChebyshevTtError;

    let guard = TapeScope::guard();
    let mut cfg = ChebyshevTtConfig {
        degree: 3,
        ..ChebyshevTtConfig::default()
    };
    // The linear coefficient exceeds MAX even though all samples fit.
    let fitted = ChebyshevTensorTrain::<f64>::from_function(&[-1.], &[1.], &cfg, |x| {
        TapeScope::with_active(|t| t.input(x[0]));
        f64::MAX.copysign(x[0])
    });
    assert_eq!(fitted, Err(ChebyshevTtError::InvalidDomain));
    assert!(guard.stop().unwrap().is_empty());

    let mut tt = ChebyshevTensorTrain::<f64>::from_function(&[-1.], &[1.], &cfg, |x| x[0]).unwrap();
    tt.degree = usize::MAX;
    assert_eq!(tt.evaluate(&[0.]), Err(ChebyshevTtError::DimensionMismatch));
    for degree in [usize::MAX, usize::MAX / 2] {
        cfg.degree = degree;
        assert_eq!(
            ChebyshevTensorTrain::<f64>::from_function(&[-1.], &[1.], &cfg, |_| unreachable!()),
            Err(ChebyshevTtError::DimensionMismatch)
        );
    }
}

#[test]
fn chebyshev_tt_multirank_ad_parity_dual_dual2_and_tapevar_rollback() {
    use ql_ad::{Real, TapeScope, TapeVar};

    let f4 = |x: &[f64]| {
        (-0.35 * (x[0] * x[1] + x[1] * x[2] + x[2] * x[3] + x[0] * x[3])).exp()
            + 0.5 * x[0] * x[2] * x[2] * x[3]
    };
    let lower = [-0.6, -0.5, -0.4, -0.7];
    let upper = [0.8, 0.9, 0.7, 0.6];
    let cfg = ChebyshevTtConfig {
        degree: 8,
        max_rank: 12,
        tolerance: 1e-11,
    };

    let tt_f64 = ChebyshevTensorTrain::<f64>::from_function(&lower, &upper, &cfg, f4).unwrap();
    assert!(tt_f64.ranks[1..4].iter().any(|&r| r > 2));

    let pt = [0.23, -0.17, 0.31, -0.29];
    let rep_f64 = tt_f64.eval_value_delta_gamma(&pt).unwrap();

    // 1. Dual<4> parity via evaluate_generic and direct <Dual<4>> construction.
    let x_d1 = [
        Dual::<4>::variable(pt[0], 0),
        Dual::<4>::variable(pt[1], 1),
        Dual::<4>::variable(pt[2], 2),
        Dual::<4>::variable(pt[3], 3),
    ];
    let y_d1 = tt_f64.evaluate_generic(&x_d1).unwrap();
    assert!((y_d1.val - rep_f64.value).abs() < 1e-13);
    for i in 0..4 {
        assert!((y_d1.d[i] - rep_f64.delta[i]).abs() < 1e-13);
    }

    // 2. Dual2<4> parity for value, gradient, AND all 16 diagonal + off-diagonal cross-Gammas!
    let x_d2 = [
        Dual2::<4>::variable(pt[0], 0),
        Dual2::<4>::variable(pt[1], 1),
        Dual2::<4>::variable(pt[2], 2),
        Dual2::<4>::variable(pt[3], 3),
    ];
    let y_d2 = tt_f64.evaluate_generic(&x_d2).unwrap();
    assert!((y_d2.val - rep_f64.value).abs() < 1e-13);
    for i in 0..4 {
        assert!((y_d2.d1[i] - rep_f64.delta[i]).abs() < 1e-13);
        for j in 0..4 {
            assert!(
                (y_d2.d2[i][j] - rep_f64.cross_gamma[i][j]).abs() < 1e-12,
                "Dual2 vs analytical cross_gamma[{i}][{j}]: {} vs {}",
                y_d2.d2[i][j],
                rep_f64.cross_gamma[i][j]
            );
        }
    }

    // 3. TapeVar<f64> reverse-mode AAD parity for both first derivatives (evaluate) and full
    //    second-order Hessian (backpropagating analytical delta[i] from eval_value_delta_gamma).
    let _guard = TapeScope::guard_with_capacity(65536);
    let x_tape: Vec<TapeVar<f64>> =
        TapeScope::with_active(|t| pt.iter().map(|&v| t.variable(v)).collect());
    let tt_tape = tt_f64.to_scalar::<TapeVar<f64>>();

    let v_tape = tt_tape.evaluate(&x_tape).unwrap();
    let adj_v = TapeScope::gradient_from(v_tape);
    for i in 0..4 {
        assert!((adj_v.gradient(x_tape[i]) - rep_f64.delta[i]).abs() < 1e-13);
    }

    let rep_tape = tt_tape.eval_value_delta_gamma(&x_tape).unwrap();
    for i in 0..4 {
        let adj_di = TapeScope::gradient_from(rep_tape.delta[i]);
        for j in 0..4 {
            assert!(
                (adj_di.gradient(x_tape[j]) - rep_f64.cross_gamma[i][j]).abs() < 1e-12,
                "TapeVar backprop of delta[{i}] wrt x[{j}]: {} vs {}",
                adj_di.gradient(x_tape[j]),
                rep_f64.cross_gamma[i][j]
            );
        }
    }

    // 4. TapeScope::rollback_on_err rolls back cleanly on multi-rank 4D TT errors.
    let mut poisoned = tt_tape.clone();
    poisoned.cores[2][0] = TapeVar::from_f64(f64::INFINITY);
    let snap = TapeScope::with_active(|t| t.len());
    assert!(poisoned.evaluate(&x_tape).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(poisoned.eval_value_delta_gamma(&x_tape).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(tt_tape.evaluate(&x_tape[..3]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    // 5. Large 2D cross (> 4096 grid points, degree = 64) handles identically zero functions
    //    and localized peaks without RankDeficient failures, and clamps AD consistently in the
    //    sub-EPSILON out-of-bounds collar.
    let zero_2d = ChebyshevTensorTrain::from_function(
        &[0.0, 0.0],
        &[2.0, 2.0],
        &ChebyshevTtConfig {
            degree: 64,
            max_rank: 4,
            tolerance: 1e-10,
        },
        |_| 0.0,
    )
    .unwrap();
    let z_eval = zero_2d.eval_value_delta_gamma(&[1.0, 1.0]).unwrap();
    assert_eq!(z_eval.value, 0.0);
    assert_eq!(z_eval.delta, vec![0.0, 0.0]);

    let linear_1d = ChebyshevTensorTrain::from_function(
        &[0.0],
        &[2.0],
        &ChebyshevTtConfig {
            degree: 4,
            max_rank: 2,
            tolerance: 1e-12,
        },
        |x| 3.0 * x[0] + 1.0,
    )
    .unwrap();
    let collar_x = [Dual::<1>::variable(-2.0 * f64::EPSILON, 0)];
    let collar_val = linear_1d.evaluate_generic(&collar_x).unwrap();
    let collar_rep = linear_1d.eval_value_delta_gamma_generic(&collar_x).unwrap();
    assert_eq!(collar_val.d[0], 0.0);
    assert_eq!(collar_rep.value.d[0], 0.0);
    assert_eq!(collar_rep.delta[0].val, 0.0);
}

#[test]
fn chebyshev_tt_direct_generic_contraction_matches_to_scalar_across_all_ad_types() {
    use ql_ad::{Real, TapeScope, TapeVar};

    let f = |x: &[f64]| {
        (0.4 * x[0] - 0.3 * x[1] + 0.25 * x[2]).exp() + x[0] * x[1] * x[2] - 0.5 * x[1] * x[1]
    };
    let tt = ChebyshevTensorTrain::<f64>::from_function(
        &[-0.8, -0.7, -0.9],
        &[0.9, 0.8, 0.7],
        &ChebyshevTtConfig {
            degree: 7,
            max_rank: 10,
            tolerance: 1e-12,
        },
        f,
    )
    .unwrap();
    let pt = [0.19, -0.27, 0.41];

    // 1. f64 bit-exact parity
    let direct_v = tt.evaluate_generic(&pt).unwrap();
    let ref_v = tt.to_scalar::<f64>().evaluate(&pt).unwrap();
    assert_eq!(direct_v.to_bits(), ref_v.to_bits());
    let direct_r = tt.eval_value_delta_gamma_generic(&pt).unwrap();
    let ref_r = tt.to_scalar::<f64>().eval_value_delta_gamma(&pt).unwrap();
    assert_eq!(direct_r.value.to_bits(), ref_r.value.to_bits());
    for i in 0..3 {
        assert_eq!(direct_r.delta[i].to_bits(), ref_r.delta[i].to_bits());
        for j in 0..3 {
            assert_eq!(
                direct_r.cross_gamma[i][j].to_bits(),
                ref_r.cross_gamma[i][j].to_bits()
            );
        }
    }

    // 2. Dual<3> parity
    let x_d1 = [
        Dual::<3>::variable(pt[0], 0),
        Dual::<3>::variable(pt[1], 1),
        Dual::<3>::variable(pt[2], 2),
    ];
    let v_d1_dir = tt.evaluate_generic(&x_d1).unwrap();
    let v_d1_ref = tt.to_scalar::<Dual<3>>().evaluate(&x_d1).unwrap();
    assert!((v_d1_dir.val - v_d1_ref.val).abs() < 1e-14);
    for i in 0..3 {
        assert!((v_d1_dir.d[i] - v_d1_ref.d[i]).abs() < 1e-14);
    }
    let r_d1_dir = tt.eval_value_delta_gamma_generic(&x_d1).unwrap();
    let r_d1_ref = tt
        .to_scalar::<Dual<3>>()
        .eval_value_delta_gamma(&x_d1)
        .unwrap();
    assert!((r_d1_dir.value.val - r_d1_ref.value.val).abs() < 1e-14);
    for i in 0..3 {
        assert!((r_d1_dir.delta[i].val - r_d1_ref.delta[i].val).abs() < 1e-14);
        for j in 0..3 {
            assert!((r_d1_dir.delta[i].d[j] - r_d1_ref.delta[i].d[j]).abs() < 1e-14);
            assert!(
                (r_d1_dir.cross_gamma[i][j].val - r_d1_ref.cross_gamma[i][j].val).abs() < 1e-14
            );
        }
    }

    // 3. Dual2<3> parity
    let x_d2 = [
        Dual2::<3>::variable(pt[0], 0),
        Dual2::<3>::variable(pt[1], 1),
        Dual2::<3>::variable(pt[2], 2),
    ];
    let v_d2_dir = tt.evaluate_generic(&x_d2).unwrap();
    let v_d2_ref = tt.to_scalar::<Dual2<3>>().evaluate(&x_d2).unwrap();
    assert!((v_d2_dir.val - v_d2_ref.val).abs() < 1e-14);
    for i in 0..3 {
        assert!((v_d2_dir.d1[i] - v_d2_ref.d1[i]).abs() < 1e-14);
        for j in 0..3 {
            assert!((v_d2_dir.d2[i][j] - v_d2_ref.d2[i][j]).abs() < 1e-14);
        }
    }
    let r_d2_dir = tt.eval_value_delta_gamma_generic(&x_d2).unwrap();
    let r_d2_ref = tt
        .to_scalar::<Dual2<3>>()
        .eval_value_delta_gamma(&x_d2)
        .unwrap();
    for i in 0..3 {
        assert!((r_d2_dir.delta[i].val - r_d2_ref.delta[i].val).abs() < 1e-14);
        for j in 0..3 {
            assert!((r_d2_dir.delta[i].d1[j] - r_d2_ref.delta[i].d1[j]).abs() < 1e-14);
        }
    }

    // 4. TapeVar reverse-mode AAD parity & rollback on error
    let guard = TapeScope::guard_with_capacity(65_536);
    let x_tv: Vec<TapeVar<f64>> =
        TapeScope::with_active(|t| pt.iter().map(|&v| t.variable(v)).collect());
    let v_tv_dir = tt.evaluate_generic(&x_tv).unwrap();
    let adj_v = TapeScope::gradient_from(v_tv_dir);
    assert!((v_tv_dir.val - ref_r.value).abs() < 1e-14);
    for i in 0..3 {
        assert!((adj_v.gradient(x_tv[i]) - ref_r.delta[i]).abs() < 1e-14);
    }

    let r_tv_dir = tt.eval_value_delta_gamma_generic(&x_tv).unwrap();
    for i in 0..3 {
        assert!((r_tv_dir.delta[i].val - ref_r.delta[i]).abs() < 1e-14);
        let adj_di = TapeScope::gradient_from(r_tv_dir.delta[i]);
        for j in 0..3 {
            assert!((adj_di.gradient(x_tv[j]) - ref_r.cross_gamma[i][j]).abs() < 1e-13);
        }
    }

    // Rollback check when direct generic evaluation fails on poisoned core or non-finite input.
    let snap = TapeScope::with_active(|t| t.len());
    let mut bad_tt = tt.clone();
    bad_tt.cores[1][0] = f64::NAN;
    assert!(bad_tt.evaluate_generic(&x_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert!(bad_tt.eval_value_delta_gamma_generic(&x_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    let bad_x = [x_tv[0], TapeVar::from_f64(f64::INFINITY), x_tv[2]];
    assert!(tt.evaluate_generic(&bad_x).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}
