use ql_dml::{DccGarchError, DccGarchSpec, try_evaluate_dcc_garch};

fn spec(returns: Vec<Vec<f64>>) -> DccGarchSpec<f64> {
    DccGarchSpec {
        returns,
        omega: vec![0.0001, 0.0002],
        alpha: vec![0.08, 0.12],
        beta: vec![0.88, 0.82],
        dcc_alpha: 0.04,
        dcc_beta: 0.92,
        portfolio_weights: vec![0.6, 0.4],
    }
}

#[test]
fn dcc_garch_changes_units_without_clipping_variance_or_correlation() {
    for scale in [1e-100_f64, 1.0, 1e100] {
        let mut s = spec(vec![vec![scale, 2. * scale], vec![-scale, -2. * scale]]);
        s.omega = vec![scale * scale, 4. * scale * scale];
        s.alpha.fill(0.);
        s.beta.fill(0.);
        let result = try_evaluate_dcc_garch(&s).unwrap();
        assert_eq!(result.forecast_variances, s.omega);
        assert!((result.correlations[1] - 1.).abs() < 1e-14);
        assert!((result.portfolio_volatility / scale - 1.4).abs() < 1e-14);
    }
    let mut s = spec(vec![vec![1e-10, 0.1], vec![-1e-10, -0.1]]);
    s.omega.fill(1.);
    s.alpha.fill(0.);
    s.beta.fill(0.);
    assert!((try_evaluate_dcc_garch(&s).unwrap().correlations[1] - 1.).abs() < 1e-14);
}

#[test]
fn repeated_decimal_returns_have_exactly_zero_innovations() {
    let returns = vec![vec![0.1, 0.2]; 3];
    let report = try_evaluate_dcc_garch(&spec(returns)).unwrap();
    assert_eq!(report.means, [0.1, 0.2]);
    assert_eq!(report.correlations, [1., 0., 0., 1.]);
}

#[test]
fn matching_or_opposite_garch_innovations_cancel_in_return_units() {
    for sign in [-1., 1.] {
        let mut s = spec(vec![vec![1., sign], vec![-1., -sign]]);
        s.omega.fill(1.);
        s.alpha.fill(0.08);
        s.beta.fill(0.84);
        s.dcc_alpha = 0.02;
        s.dcc_beta = 0.95;
        s.portfolio_weights = vec![1., -sign];
        let r = try_evaluate_dcc_garch(&s).unwrap();
        assert_eq!(r.correlations[1], sign);
        assert_eq!(r.forecast_covariance[1], sign * r.forecast_variances[0]);
        assert_eq!((r.portfolio_variance, r.portfolio_volatility), (0., 0.));
        s.portfolio_weights[0] = 1_f64.next_up();
        let r = try_evaluate_dcc_garch(&s).unwrap();
        let expected = f64::EPSILON * r.forecast_variances[0].sqrt();
        assert!((r.portfolio_volatility / expected - 1.).abs() < 1e-14);
    }
}

#[test]
fn offsetting_assets_retain_sub_ulp_variance_and_sensitivities() {
    use ql_ad::{Dual2, Real, TapeScope};
    // Orthogonal equal-length returns x,y give rho(x,x+t y)=1/sqrt(1+t²).
    fn risk<T: Real>(t: T) -> T {
        let (a, b) = (T::one(), T::zero());
        let s = DccGarchSpec {
            returns: vec![vec![-a, -a], vec![a, a], vec![b, -t], vec![b, t]],
            omega: vec![a; 2],
            alpha: vec![b; 2],
            beta: vec![b; 2],
            dcc_alpha: b,
            dcc_beta: b,
            portfolio_weights: vec![a, -a],
        };
        try_evaluate_dcc_garch(&s).unwrap().portfolio_variance
    }
    for t in [0., 2_f64.powi(-22), 2_f64.powi(-38)] {
        let a = t.hypot(1.);
        let target = [
            2. * t * t / (a * (a + 1.)),
            2. * t / a.powi(3),
            2. * (1. - 2. * t * t) / a.powi(5),
        ];
        let jet = risk(Dual2::<1>::variable(t, 0));
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|tape| tape.input(t));
        let v = risk(x);
        let (p, g, h) = guard.stop().unwrap().value_grad_and_hessian(&v, &[x]);
        for values in [[jet.val, jet.d1[0], jet.d2[0][0]], [p, g[0], h[0][0]]] {
            for (v, w) in values.into_iter().zip(target) {
                assert!((v - w).abs() <= 5e-14 * w.abs(), "{t:e}: {v:e} vs {w:e}");
            }
        }
    }
}

#[test]
fn correlation_risk_of_a_nearly_collinear_pair_uses_the_dcc_observation_weights() {
    use ql_ad::Dual2;
    let c = Dual2::<2>::from_value;
    let (a, b) = (Dual2::variable(0.056, 0), Dual2::variable(0.867, 1));
    for k in [9, 15, 23, 36] {
        let t = 2_f64.powi(-k);
        let s = DccGarchSpec {
            returns: [[1., 1.], [-1., -1.], [0., t], [0., -t]]
                .map(|r| r.map(c).to_vec())
                .to_vec(),
            omega: vec![c(1.); 2],
            alpha: vec![c(0.); 2],
            beta: vec![c(0.); 2],
            dcc_alpha: a,
            dcc_beta: b,
            portfolio_weights: vec![c(1.), c(-1.)],
        };
        // Q's chronological weights sum to (1-d)/2 on the first two
        // observations and (1+d)/2 on the last two.
        use ql_ad::Real;
        let d = a * (b + 1.) * (c(1.) - b * b);
        let expected = c(1.) / (((c(1.) + d) / (c(1.) - d)) * (t * t) + 1.).sqrt();
        let actual = try_evaluate_dcc_garch(&s).unwrap().correlations[1];
        assert!((actual.val - expected.val).abs() <= 2e-15);
        for i in 0..2 {
            assert!((actual.d1[i] - expected.d1[i]).abs() < 2e-13 * t * t);
            for j in 0..2 {
                assert!((actual.d2[i][j] - expected.d2[i][j]).abs() < 2e-13 * t * t);
            }
        }
    }
}

#[test]
fn small_positions_have_volatility_even_when_variance_underflows() {
    let mut s = spec(vec![vec![1., 0.], vec![-1., 0.]]);
    s.omega.fill(1.);
    s.alpha.fill(0.);
    s.beta.fill(0.);
    s.portfolio_weights = vec![3e-210, 4e-210];
    let r = try_evaluate_dcc_garch(&s).unwrap();
    assert_eq!(r.portfolio_variance, 0.);
    assert!((r.portfolio_volatility / 5e-210 - 1.).abs() < 1e-14);
}

#[test]
fn two_distinct_returns_remain_perfectly_correlated_after_translation() {
    for level in [0.1_f64, -1., 1e16] {
        let mut s = spec(vec![vec![-1., level], vec![1., level.next_up()]]);
        s.omega.fill(1.);
        s.alpha.fill(0.);
        s.beta.fill(0.);
        s.dcc_alpha = 0.;
        s.dcc_beta = 0.;
        let forecast = try_evaluate_dcc_garch(&s).unwrap();
        assert_eq!(forecast.correlations[1], 1.);
        assert!((forecast.portfolio_volatility - 1.).abs() < 1e-14);
    }
}

#[test]
fn dcc_garch_keeps_small_omega_sensitivity_and_rejects_overflow() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let s = DccGarchSpec {
        returns: vec![vec![c(1e-10)], vec![c(-1e-10)]],
        omega: vec![Dual::variable(1e-20, 0)],
        alpha: vec![c(0.)],
        beta: vec![c(0.)],
        dcc_alpha: c(0.),
        dcc_beta: c(0.),
        portfolio_weights: vec![c(1.)],
    };
    let result = try_evaluate_dcc_garch(&s).unwrap();
    assert_eq!(result.portfolio_variance.d, [1.]);
    let mut small = s.clone();
    small.returns = vec![
        vec![Dual::variable(1e-310, 0)],
        vec![c(0.)],
        vec![c(-1e-310)],
    ];
    small.alpha[0] = c(0.1);
    small.omega[0] = c(1.);
    let r = try_evaluate_dcc_garch(&small).unwrap();
    assert_eq!(r.means[0].d, [1. / 3.]);
    assert!((r.forecast_variances[0].d[0] / 1e-310 - 0.2 / 3.).abs() < 1e-13);
    let mut overflow = s;
    overflow.returns = vec![vec![c(1e200)], vec![c(-1e200)]];
    // Q can be rescaled. Only genuine variance overflow should fail.
    let result = try_evaluate_dcc_garch(&overflow).unwrap();
    assert_eq!(result.portfolio_variance, overflow.omega[0]);
    overflow.alpha[0] = c(0.1);
    assert_eq!(
        try_evaluate_dcc_garch(&overflow),
        Err(DccGarchError::NonFiniteResult)
    );
}

#[test]
fn dcc_report_has_symmetric_unit_diagonal_and_forecast() {
    let r = try_evaluate_dcc_garch(&spec(vec![
        vec![0.01, 0.008],
        vec![-0.02, -0.012],
        vec![0.015, 0.02],
        vec![-0.005, 0.001],
        vec![0.011, 0.009],
    ]))
    .unwrap();
    assert_eq!(r.observations, 5);
    assert_eq!(r.assets, 2);
    assert!((r.correlations[0] - 1.0).abs() < 1e-12);
    assert!((r.correlations[3] - 1.0).abs() < 1e-12);
    assert!((r.correlations[1] - r.correlations[2]).abs() < 1e-12);
    assert!(r.portfolio_variance > 0.0);
    assert!((r.portfolio_volatility * r.portfolio_volatility - r.portfolio_variance).abs() < 1e-12);
}

#[test]
fn dcc_correlation_responds_to_common_shock() {
    let calm = spec(vec![
        vec![0.01, 0.01],
        vec![-0.01, -0.01],
        vec![0.01, 0.01],
        vec![-0.01, -0.01],
    ]);
    let opposite = spec(vec![
        vec![0.01, -0.01],
        vec![-0.01, 0.01],
        vec![0.01, -0.01],
        vec![-0.01, 0.01],
    ]);
    let same = try_evaluate_dcc_garch(&calm).unwrap();
    let anti = try_evaluate_dcc_garch(&opposite).unwrap();
    assert!(same.correlations[1] > anti.correlations[1]);
}

#[test]
fn dcc_rejects_bad_contracts() {
    let mut s = spec(vec![vec![0.01, 0.02], vec![0.0, -0.01]]);
    s.dcc_beta = 1.0;
    assert_eq!(
        try_evaluate_dcc_garch(&s),
        Err(DccGarchError::InvalidDccParameters)
    );
    let mut ragged = spec(vec![vec![0.01, 0.02], vec![0.0]]);
    ragged.portfolio_weights = vec![1.0, 0.0];
    assert_eq!(
        try_evaluate_dcc_garch(&ragged),
        Err(DccGarchError::RaggedReturns)
    );
}

#[test]
fn dcc_garch_preserves_unconditional_variance_at_t0() {
    let s = DccGarchSpec {
        returns: vec![vec![0.01, 0.02], vec![0.01, 0.02]],
        omega: vec![1e-4, 1e-4],
        alpha: vec![0.25, 0.25],
        beta: vec![0.70, 0.70],
        dcc_alpha: 0.04,
        dcc_beta: 0.92,
        portfolio_weights: vec![0.5, 0.5],
    };
    let r = try_evaluate_dcc_garch(&s).unwrap();
    // h_bar = 1e-4 / 0.05 = 0.0020; e_0 = e_1 = 0 => h_1 = omega + beta * h_bar = 0.0015,
    // h_2 = omega + beta * h_1 = 0.00115.
    for i in 0..2 {
        assert!((r.last_variances[i] - 0.0015).abs() < 1e-15);
        assert!((r.forecast_variances[i] - 0.00115).abs() < 1e-15);
    }
}

#[test]
fn tiny_nonconstant_innovations_contribute_to_portfolio_risk() {
    // At unit variances, R_12 is still +/-1 for proportional innovations
    // even if the unnormalised Q_11 does not fit in a double.
    for scale in [1e-160, 1e-240, 1e-310] {
        for sign in [-1., 1.] {
            let mut s = spec(vec![vec![scale, sign], vec![-scale, -sign]]);
            s.omega.fill(1.);
            s.alpha.fill(0.);
            s.beta.fill(0.);
            let forecast = try_evaluate_dcc_garch(&s).unwrap();
            assert!(
                (forecast.correlations[1] - sign).abs() < 2e-15,
                "{scale:e} {forecast:?}"
            );
            assert!((forecast.portfolio_volatility - (0.6 + sign * 0.4)).abs() < 2e-15);
        }
    }
}

#[test]
fn dcc_forecast_includes_last_innovation_and_rescales_to_return_units() {
    // Centered standardized returns are (1,1), (-1,1), (0,-2).
    // For alpha=1/4, beta=1/2, Q0=diag(2/3,2) and the successive
    // off-diagonals are 1/4, -1/8, -1/16.
    let mut s = spec(vec![vec![2., 3.], vec![-2., 3.], vec![0., -6.]]);
    s.alpha.fill(0.);
    s.beta.fill(0.);
    s.omega = vec![4., 9.];
    s.dcc_alpha = 0.25;
    s.dcc_beta = 0.5;
    let r = try_evaluate_dcc_garch(&s).unwrap();
    let rho = -0.0625_f64 / ((9.0_f64 / 16.) * (37. / 16.)).sqrt();
    assert!((r.correlations[1] - rho).abs() < 2e-15, "{r:?}");
    assert!((r.forecast_covariance[1] - 6. * rho).abs() < 2e-15);
    assert_eq!(r.forecast_covariance[1], r.forecast_covariance[2]);
    assert!((r.portfolio_variance - 2.88 * (1. + rho)).abs() < 4e-15);
}

#[test]
fn dcc_rescales_before_standardization_and_preserves_return_units() {
    for (x, h) in [(1e-310, 1e80), (1e150, 1e-30), (f64::MAX, 1e-50)] {
        let mut s = spec(vec![vec![x, 1.], vec![-x, -1.]]);
        s.omega = vec![h, 1.];
        s.alpha.fill(0.);
        s.beta.fill(0.);
        s.portfolio_weights = vec![1. / h.sqrt(), -1.];
        let r = try_evaluate_dcc_garch(&s).unwrap();
        assert_eq!(r.means, [0., 0.]);
        assert_eq!(r.correlations[1], 1.);
        assert_eq!(r.forecast_covariance[1], h.sqrt());
        assert!(r.portfolio_volatility < 1e-15);
    }
    // A very small ARCH slope keeps even very large shocks representable.
    let mut s = spec(vec![vec![1e200, 1.], vec![-1e200, -1.]]);
    s.alpha = vec![1e-260, 0.];
    s.beta.fill(0.);
    s.omega.fill(1.);
    let r = try_evaluate_dcc_garch(&s).unwrap();
    assert!((r.forecast_variances[0] / 1e140 - 1.).abs() < 1e-15);
    assert!((0. ..1.).contains(&r.correlations[1]));
}

#[test]
fn dcc_rolls_back_late_failure_and_preserves_active_zero_arch_slope() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|tape| tape.input(0.));
    let c = TapeVar::from_f64;
    let mut s = DccGarchSpec {
        returns: vec![vec![c(2.)], vec![c(-2.)]],
        omega: vec![c(1.)],
        alpha: vec![x],
        beta: vec![c(0.)],
        dcc_alpha: c(0.),
        dcc_beta: c(0.),
        portfolio_weights: vec![c(1.)],
    };
    let v = try_evaluate_dcc_garch(&s).unwrap().portfolio_variance;
    s.alpha[0] = x + 0.25;
    s.returns = vec![vec![c(1e200)], vec![c(-1e200)]];
    let len = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        try_evaluate_dcc_garch(&s),
        Err(DccGarchError::NonFiniteResult)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len);
    let (value, g, h) = guard.stop().unwrap().value_grad_and_hessian(&v, &[x]);
    assert_eq!((value, g[0], h[0][0]), (1., 4., 0.));
}

#[test]
fn two_date_correlation_keeps_the_arch_response_without_scale_risk() {
    use ql_ad::{Dual2, Real, TapeScope};
    fn risk<T: Real>(x: T) -> T {
        let c = T::from_f64;
        let s = DccGarchSpec {
            returns: vec![vec![x, c(1.)], vec![c(-x.val()), c(-1.)]],
            omega: vec![c(1.); 2],
            alpha: vec![c(0.1), c(0.)],
            beta: vec![c(0.); 2],
            dcc_alpha: c(0.),
            dcc_beta: c(0.),
            portfolio_weights: vec![c(1.); 2],
        };
        try_evaluate_dcc_garch(&s).unwrap().portfolio_variance
    }

    // h=1+0.1((x+t)/2)² and ρ=(u+1/√h)/√(2(u²+1/h)).
    // At x=t the change in h from one is below rounding precision.
    let u = 0.9_f64.sqrt();
    let denom = (2. * (u * u + 1.)).sqrt();
    let rho = (u + 1.) / denom;
    let dv_dh = 1. + rho + 2. * (u - u * u) / denom.powi(3);
    for t in [1e-119, 1e-240, 1e-310] {
        let jet = risk(Dual2::<1>::variable(t, 0));
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|tape| tape.input(t));
        let v = risk(x);
        let (p, g, h) = guard.stop().unwrap().value_grad_and_hessian(&v, &[x]);
        for (price, slope, curvature) in [(p, g[0], h[0][0]), (jet.val, jet.d1[0], jet.d2[0][0])] {
            assert!((price - 2. * (1. + rho)).abs() < 1e-14);
            assert!((slope / t - 0.1 * dv_dh).abs() < 1e-13);
            assert!((curvature - 0.05 * dv_dh).abs() < 1e-14);
        }
    }
}
