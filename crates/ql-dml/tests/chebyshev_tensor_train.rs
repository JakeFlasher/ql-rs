use ql_ad::{Dual, Dual2};
use ql_dml::{ChebyshevTensorTrain, ChebyshevTtConfig};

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
