use ql_ad::{Dual2, Real, TapeScope};
use ql_portfolio::{
    GlassermanImportanceSamplingVaRSpec as Spec,
    evaluate_glasserman_heidelberger_shahabuddin_importance_sampling_credit_var as evaluate,
};

fn spec<T: Real>([a, b, s, x, c, alpha, n]: [T; 7]) -> Spec<T> {
    Spec {
        portfolio_linear_delta_exposure_a: a,
        portfolio_quadratic_gamma_exposure_b: b,
        idiosyncratic_noise_volatility_sigma_e: s,
        tail_loss_threshold_x: x,
        constant_loss_drift_c0: c,
        confidence_level_alpha: alpha,
        effective_sample_paths_n: n,
    }
}

fn metrics<T: Real>(params: [T; 7]) -> [T; 4] {
    let report = evaluate(&spec(params));
    [
        report.optimal_exponential_twisting_theta,
        report.saddlepoint_tail_exceedance_probability,
        report.importance_sampling_standard_error,
        report.saddlepoint_adjusted_quadratic_var,
    ]
}

fn close(got: f64, expected: f64, relative: f64) {
    assert!(
        (got - expected).abs() <= relative * expected.abs(),
        "{got:e} vs {expected:e}"
    );
}

const CASE: [f64; 7] = [1.8, 0.22, 0.65, 5.2, 0.15, 0.99, 1000.];

#[test]
fn tilted_moments_track_independent_conditional_gaussian_quadrature() {
    // Integrate over z under P. Given z the loss has mean m and std dev s.
    // The second moment integrand for E_P[1_{L>x} dP/dQ] is
    // exp(psi(theta)-theta*m+(theta*s)^2/2) * Phi((m-x)/s-theta*s).
    // The oracle integrates both moments, then bisects the untwisted tail.
    for (input, exact_p, exact_se, exact_q) in [
        (
            CASE,
            0.0159609410733202,
            0.000908553915521047,
            5.71204277963272,
        ),
        (
            [0.25, 0.007, 0.04, 3., 0., 0.99, 1000.],
            2.03839262267061e-21,
            2.39866647704531e-22,
            0.626165537804245,
        ),
    ] {
        let [theta, p, se, q] = metrics(input);
        let s = spec(input);
        let tilt = s.try_quadratic_tilt().unwrap();
        assert_eq!(theta, tilt.theta());
        assert_eq!(p, tilt.lugannani_rice_tail_probability().unwrap());
        assert_eq!(q, s.try_lugannani_rice_quantile(input[5]).unwrap());
        close(p, exact_p, 0.002);
        close(se, exact_se, 0.002);
        close(q, exact_q, 0.0004);
    }
}

#[test]
fn cash_scaling_sign_count_and_threshold_respect_their_units() {
    let [theta, p, se, q] = metrics(CASE);
    for unit in [1e-180, 1e-3, 1., 1e180] {
        let [t, prob, error, var] = metrics([
            -1.8 * unit,
            0.22 * unit,
            0.65 * unit,
            5.2 * unit,
            0.15 * unit,
            0.99,
            4000.,
        ]);
        close(t * unit, theta, 2e-14);
        close(prob, p, 2e-14);
        close(error * 2., se, 2e-14);
        close(var / unit, q, 2e-14);
    }
    let mut repriced = CASE;
    repriced[3] = 9.;
    repriced[6] = 1.;
    assert_eq!(metrics(repriced)[3], q);
}

#[test]
fn linear_limit_and_no_idiosyncratic_noise_have_no_artificial_floors() {
    // L is exactly N(0,1). At z=2 the tilted second moment is exp(4)*Phi(-4).
    for (a, s) in [(-1., 0.), (0., 1.), (0.6, 0.8)] {
        let [t, p, se, q] = metrics([a, 0., s, 2., 0., 0.99, 1000.]);
        close(t, 2., 2e-14);
        close(p, 0.0227501319481792, 2e-14);
        close(se, 0.00110073734818126, 2e-14);
        close(q, 2.32634787404084, 2e-14);
    }
    let [t, p, se, q] = metrics([0., 1., 0., 6., 0., 0.99, 1000.]);
    close(t, 5. / 12., 2e-14);
    close(p, 0.0143058784354296, 0.02);
    close(se, 0.00120150651621849, 0.02);
    close(q, 6.63489660102123, 0.006);
    let [_, p, se, _] = metrics([0., 1., 0., 1.0_f64.next_up(), 0., 0.99, 1000.]);
    let limit = 0.5 - 2.0_f64.sqrt() / 3. / std::f64::consts::TAU.sqrt();
    close(p, limit, 2e-14);
    close(se, (p * (1. - p) / 1000.).sqrt(), 2e-14);
}

#[test]
fn shifted_gaussian_derivatives_match_the_exact_quantile_and_tail() {
    let mut input = [-1., 0., 0., 2., 0., 0.99, 1000.].map(Dual2::<4>::from_value);
    for (i, k) in [0, 3, 5, 6].into_iter().enumerate() {
        input[k] = Dual2::variable(input[k].val, i);
    }
    let [theta, p, se, q] = metrics(input);
    let z = 2.3263478740408408;
    let density = |z: f64| (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt();
    close(theta.d1[0], 4., 2e-13);
    close(p.d1[1], -density(2.), 2e-13);
    close(p.d2[1][1], 2. * density(2.), 2e-13);
    close(se.d1[3], -se.val / 2000., 2e-13);
    close(q.d1[0], -z, 2e-13);
    close(q.d1[2], 1. / density(z), 2e-13);
    close(q.d2[0][2], -1. / density(z), 2e-13);
    close(q.d2[2][2], z / density(z).powi(2), 2e-13);
    assert_eq!(q.d1[1], 0.);
    assert_eq!(q.d1[3], 0.);
}

#[test]
fn nonlinear_implicit_derivatives_match_repricing_and_reverse() {
    let mut live = CASE.map(Dual2::<1>::from_value);
    live[1] = Dual2::variable(CASE[1], 0);
    let jet = metrics(live);
    let bump = |h| {
        let mut input = CASE;
        input[1] += h;
        metrics(input)
    };
    let h = 2e-4;
    let (lo, hi) = (bump(-h), bump(h));
    let _guard = TapeScope::guard();
    let taped = CASE.map(|x| TapeScope::with_active(|t| t.input(x)));
    let reverse = metrics(taped);
    for i in 0..4 {
        close(jet[i].d1[0], (hi[i] - lo[i]) / (2. * h), 2e-6);
        close(
            jet[i].d2[0][0],
            (hi[i] - 2. * jet[i].val + lo[i]) / (h * h),
            3e-5,
        );
        let gradient = TapeScope::gradient_from(reverse[i]);
        close(gradient.gradient(taped[1]), jet[i].d1[0], 5e-13);
    }
}

#[test]
fn invalid_losses_leave_the_tape_unchanged() {
    let _guard = TapeScope::guard();
    let mut input = CASE.map(|x| TapeScope::with_active(|t| t.input(x)));
    input[1] = TapeScope::with_active(|t| t.input(-0.1));
    let before = TapeScope::with_active(|t| t.len());
    assert!(metrics(input).iter().all(|v| v.val().is_nan()));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    let mut input = CASE;
    for i in [3, 5, 6] {
        input[i] = 0.;
        let [theta, p, se, q] = metrics(input);
        assert_eq!(theta.is_finite(), i != 3);
        assert_eq!(p.is_finite(), i != 3);
        assert_eq!(se.is_finite(), i == 5);
        assert_eq!(q.is_finite(), i != 5);
        input = CASE;
    }
}

#[test]
fn pilot_density_dimensions_and_component_counts_are_checked() {
    use ql_ad::ScaledJetCoeff as Wide;
    use ql_portfolio::{QuadraticTiltError::*, optimize_pilot_mixture_masses as solve};
    for ratios in [
        vec![1.],
        vec![1., 1., 1.],
        vec![1., -0.1],
        vec![1., f64::NAN],
    ] {
        assert_eq!(
            solve(2, 0.1, &[(Wide::from_f64(1.), ratios)]),
            Err(InvalidDraw)
        );
    }
    assert_eq!(solve(usize::MAX, 1e-25, &[]), Err(InvalidLoss));
    // Scale on differences, including zero-weight rows at an unrelated exponent.
    for e in [i64::MIN, -5000, i64::MAX] {
        let w = Wide {
            hi: 0.5,
            lo: 0.,
            exp2: e,
        };
        let m = solve(2, 0.1, &[(w, vec![1., 0.]), (Wide::ZERO, vec![0., 1.])]).unwrap();
        close(m[0], 0.9, 2e-13);
    }
}

#[test]
fn invalid_mixture_parameters_precede_all_pilot_draws_and_callbacks() {
    use ql_portfolio::{
        GaussianQuadraticMixture as Scalar, MultiFactorQuadraticMixture as Multi,
        QuadraticTiltError::{self, InvalidLoss},
    };
    let floor = 0.5_f64.next_up();
    assert_eq!(
        Scalar::try_optimize_component_masses::<QuadraticTiltError>(
            &[None, None],
            floor,
            &[(0, 1., 1.)],
            |_, _| panic!("invalid floor")
        ),
        Err(InvalidLoss)
    );
    assert_eq!(
        Multi::try_optimize_component_masses::<QuadraticTiltError>(
            1,
            &[None, None],
            floor,
            &[(0, &[1.], 1.)],
            |_, _| panic!("invalid floor")
        ),
        Err(InvalidLoss)
    );
    assert_eq!(
        Multi::try_optimize_component_masses::<QuadraticTiltError>(
            1,
            &[None, None],
            floor,
            &[],
            |_, _| panic!("invalid floor")
        ),
        Err(InvalidLoss)
    );
}

#[test]
fn a_vanishing_tail_can_still_have_a_finite_tilt_and_risk() {
    // At a=σ=0, θ=(1/b−1/x)/2. The variance multiplier x/b can
    // be huge even though θ and its first two derivatives are finite.
    for x in [1e4, 1e180, 1e300] {
        let mut p = [0., 1., 0., x, 0., 0.99, 1000.];
        let [theta, prob, se, _] = metrics(p);
        close(theta, 0.5 * (1. - 1. / x), 2e-15);
        assert_eq!((prob, se), (0., 0.));
        let mut vars = p.map(Dual2::<2>::from_value);
        vars[0] = Dual2::variable(0., 0);
        vars[1] = Dual2::variable(1., 1);
        let t = metrics(vars)[0];
        close(t.d1[1], -0.5, 2e-13);
        close(t.d2[1][1], 1., 2e-13);
        close(t.d2[0][0], -0.25 * (1. - 1. / x / x), 2e-13);
        p[0] = 1.;
        p[1] = 0.;
        p[3] = x.min(1e150);
        let mut vars = p.map(Dual2::<1>::from_value);
        vars[0] = Dual2::variable(1., 0);
        let t = metrics(vars)[0];
        close(t.val, p[3], 2e-15);
        close(t.d1[0], -2. * p[3], 2e-13);
        close(t.d2[0][0], 6. * p[3], 2e-13);
    }
}

#[test]
fn direct_parameter_inversion_matches_the_full_probability_bracket() {
    use ql_ad::ScaledJetCoeff as Wide;
    for (a, b, s, c, alpha) in [
        (1.8, 0.22, 0.65, 0.15, 0.99),
        (0., 1., 0., 0., 0.75),
        (-1., 1e-14, 0., -2., 0.95),
        (0., 0., 1., 0., 1.0_f64.next_down()),
        (0., 0., 1., 0., 0.5_f64.next_up()),
        (1., 0.1, 0., -2., 0.8),
    ] {
        let mut input = spec([a, b, s, 0., c, alpha, 1.]);
        let [a, b, s, c] = [a, b, s, c].map(Wide::from_f64);
        let reference = ql_portfolio::solve_lugannani_rice_quantile(
            alpha,
            c + b,
            a * a + b * b * 2. + s * s,
            a * a * b * 6. + b * b * b * 8.,
            None,
            |x| {
                input.tail_loss_threshold_x = x;
                input
                    .try_quadratic_tilt()?
                    .lugannani_rice_tail_probability()
            },
        );
        assert_eq!(input.try_lugannani_rice_quantile(alpha), reference);
    }
}
