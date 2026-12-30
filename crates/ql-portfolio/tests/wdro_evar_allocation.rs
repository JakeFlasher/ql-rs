use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_portfolio::{WdroEvarError, WdroEvarSpec, solve_evar_allocation, solve_wdro_evar};

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}")
}

fn bernoulli<T: Real>(alpha: T) -> WdroEvarSpec<T> {
    WdroEvarSpec {
        scenarios: vec![vec![-T::one()], vec![T::zero()], vec![T::from_f64(-99.)]],
        probabilities: vec![T::from_f64(0.2), T::from_f64(0.8), T::zero()],
        alpha,
        radius: T::from_f64(0.1),
        risk_aversion: T::from_f64(2.),
        budget: T::one(),
        lower_bounds: vec![],
        upper_bounds: vec![],
        max_iterations: 8,
    }
}

#[test]
fn binary_entropy_oracle_and_concentrated_tail() {
    // At KL(Ber(0.6) || Ber(0.2)) the worst admissible loss probability is 0.6.
    let alpha = 1. - (-(0.6 * 3_f64.ln() + 0.4 * 0.5_f64.ln())).exp();
    let r = solve_wdro_evar(&bernoulli(alpha)).unwrap();
    close(r.evar, 0.7, 1e-12);
    close(r.robust_mean, -0.3, 1e-12);
    close(r.robust_variance, 0.16, 1e-12);
    close(r.gradient[0], 1.7, 1e-12);
    close(r.duality_gap, 0., 1e-12);
    let r = solve_evar_allocation(&bernoulli(0.95)).unwrap();
    close(r.evar, 1.1, 1e-12);
    let r = solve_wdro_evar(&bernoulli(1e-18)).unwrap();
    close(r.evar, 0.3 + 0.4 * 2e-18_f64.sqrt(), 1e-14);
}

#[test]
fn tilt_derivatives_and_failed_tape_rollback() {
    let a = 0.36;
    let f = |x| solve_wdro_evar(&bernoulli(x)).unwrap().evar;
    let fd = (f(a + 1e-5) - f(a - 1e-5)) / 2e-5;
    let r = solve_wdro_evar(&bernoulli(Dual::<1>::variable(a, 0))).unwrap();
    close(r.evar.d[0], fd, 1e-8);
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(a));
    let mut s = bernoulli(x);
    let r = solve_wdro_evar(&s).unwrap();
    close(TapeScope::gradient_from(r.evar).gradient(x), fd, 1e-8);
    s.probabilities[0] = x;
    let before = TapeScope::with_active(|t| t.len());
    assert!(solve_wdro_evar(&s).is_err());
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
}

fn pair<T: Real>(radius: T) -> WdroEvarSpec<T> {
    WdroEvarSpec {
        scenarios: vec![vec![T::from_f64(0.4), T::zero()]],
        probabilities: vec![T::one()],
        alpha: T::from_f64(0.95),
        radius,
        risk_aversion: T::one(),
        budget: T::one(),
        lower_bounds: vec![T::zero(); 2],
        upper_bounds: vec![T::one(); 2],
        max_iterations: 128,
    }
}

#[test]
fn radius_sensitivity_through_projected_steps() {
    fn weight<T: Real>(radius: T) -> T {
        let mut s = pair(radius);
        s.max_iterations = 6;
        solve_wdro_evar(&s).unwrap().weights[0]
    }
    let h = 1e-6;
    let fd = (weight(1. + h) - weight(1. - h)) / (2. * h);
    assert!(fd.abs() > 1e-3);
    close(weight(Dual::<1>::variable(1., 0)).d[0], fd, 1e-7);
}

#[test]
fn zero_radius_preserves_the_right_sensitivity_of_a_smooth_optimum() {
    fn weight<T: Real>(radius: T) -> T {
        let c = T::from_f64;
        let mut s = pair(radius);
        s.scenarios = [[0.2, 0.], [0., 0.1], [-0.2, 0.], [0., -0.1]]
            .map(|r| r.map(c).to_vec())
            .to_vec();
        s.probabilities = vec![c(0.25); 4];
        s.alpha = c(0.25);
        let r = solve_wdro_evar(&s).unwrap();
        assert!(r.duality_gap.val() < 1e-10);
        close(r.gradient[0].val(), r.gradient[1].val(), 1e-11);
        r.weights[0]
    }

    let h = 1e-6;
    let derivative = (-3. * weight(0.) + 4. * weight(h) - weight(2. * h)) / (2. * h);
    assert!(derivative > 4.);
    let jet = weight(Dual2::<1>::variable(0., 0));
    close(jet.d1[0], derivative, 1e-6);
    let curvature = (weight(Dual::<1>::variable(h, 0)).d[0] - derivative) / h;
    close(jet.d2[0][0], curvature, 1.);
    let _guard = TapeScope::guard();
    let radius = TapeScope::with_active(|t| t.input(0.));
    close(
        TapeScope::gradient_from(weight(radius)).gradient(radius),
        derivative,
        1e-6,
    );
}

#[test]
fn near_bound_and_unrelated_loose_limits_cannot_move_a_feasible_vertex() {
    let mut s = pair(0.);
    s.budget = 1.0000001;
    let near = solve_wdro_evar(&s).unwrap();
    close(near.weights[0], 1., 1e-14);
    close(near.weights[1], s.budget - 1., 1e-14);
    close(near.duality_gap, 0., 1e-14);

    s.scenarios = vec![vec![0.06, 0.04, -0.01]];
    s.budget = 1.;
    s.lower_bounds = vec![0.; 3];
    for loose in [1., 1e8, 1e100] {
        s.upper_bounds = vec![0.6, 1., loose];
        let r = solve_wdro_evar(&s).unwrap();
        assert_eq!(r.weights, [0.6, 0.4, 0.]);
        close(r.robust_mean, 0.052, 1e-14);
        close(r.duality_gap, 0., 1e-14);
    }
}

#[test]
fn loose_short_limits_do_not_hide_the_budget_or_certify_a_suboptimal_portfolio() {
    for (budget, riskier) in [(0.75, 0), (-0.5, 1)] {
        let mut s = pair(Dual2::<1>::from_value(0.));
        s.budget = Dual2::variable(budget, 0);
        s.lower_bounds = vec![Dual2::from_value(-1.); 2];
        s.lower_bounds[riskier] = Dual2::from_value(-1e24);
        s.upper_bounds[0] = Dual2::from_value(0.6);
        let r = solve_wdro_evar(&s).unwrap();
        // The deterministic objective is −0.8 w0. The best feasible
        // portfolio fills the 0.6 cap and holds the residual in asset 1.
        close(r.weights[0].val, 0.6, 1e-14);
        close(r.weights[1].val, budget - 0.6, 1e-14);
        close(r.weights[1].d1[0], 1., 1e-14);
        close(r.duality_gap.val, 0., 1e-14);
    }
}

#[test]
fn loose_short_limits_keep_the_euclidean_hedge_and_its_sensitivity() {
    let mut s = pair(Dual2::<1>::variable(1., 0));
    s.lower_bounds[0] = Dual2::from_value(-1e24);
    let r = solve_wdro_evar(&s).unwrap();
    let x = 0.5 * (1. + 0.4 / 1.84_f64.sqrt());
    close(r.weights[0].val, x, 1e-12);
    close(r.weights[0].d1[0], -0.4 / 1.84_f64.powf(1.5), 1e-12);
    close(r.duality_gap.val, 0., 1e-12);
}

#[test]
fn deterministic_euclidean_shift_and_iteration_certificate() {
    let mut s = pair(1.);
    let x = 0.5 * (1. + 0.4 / (2_f64 - 0.16).sqrt());
    let optimum = 2. * (x.hypot(1. - x) - 0.4 * x);
    for cap in [1, 128] {
        s.max_iterations = cap;
        let r = solve_wdro_evar(&s).unwrap();
        let obj = r.evar - r.robust_mean;
        assert!(obj >= optimum - 1e-12 && obj - r.duality_gap <= optimum + 1e-12);
        if cap == 1 {
            close(r.duality_gap, 0.4, 1e-12);
        } else {
            close(r.weights[0], x, 1e-5);
            assert!(r.duality_gap < 1e-6);
        }
    }
}

#[test]
fn conflicting_scenario_losses_and_box_constraints() {
    let mut s = pair(1.);
    s.scenarios = vec![vec![-1., 0.], vec![0., -2.]];
    s.probabilities = vec![0.5, 0.5];
    s.risk_aversion = 2.;
    s.radius = 0.;
    let r = solve_wdro_evar(&s).unwrap();
    close(r.weights[0], 2. / 3., 1e-10);
    close(r.evar, 2. / 3., 1e-10);
    close(r.duality_gap, 0., 1e-10);
    s.lower_bounds[1] = 0.45;
    let r = solve_wdro_evar(&s).unwrap();
    close(r.weights[0], 0.55, 1e-10);
    close(r.weights[1], 0.45, 1e-10);
    s.risk_aversion = 0.;
    s.lower_bounds[1] = 0.;
    let r = solve_wdro_evar(&s).unwrap();
    close(r.weights[0], 1., 1e-10);
}

#[test]
fn rejects_bad_inputs() {
    for mutate in [
        (|s: &mut WdroEvarSpec| s.scenarios[0].clear()) as fn(&mut WdroEvarSpec),
        |s| s.scenarios[0][0] = f64::NAN,
        |s| s.probabilities.clear(),
        |s| s.probabilities[0] = 0.4,
        |s| s.probabilities[0] = -1.,
        |s| s.alpha = f64::NAN,
        |s| s.radius = -1.,
        |s| s.risk_aversion = f64::INFINITY,
        |s| s.risk_aversion = -1.,
        |s| s.max_iterations = 0,
        |s| s.budget = 3.,
        |s| s.lower_bounds[0] = 1.1,
        |s| s.upper_bounds[1] = f64::NAN,
        |s| s.lower_bounds.push(0.),
    ] {
        let mut s = pair(1.);
        mutate(&mut s);
        assert!(matches!(
            solve_wdro_evar(&s),
            Err(WdroEvarError::InvalidInput(_))
        ));
    }
}

#[test]
fn fixed_and_tied_holdings_with_nonuniform_interior_tilt() {
    let s = WdroEvarSpec {
        scenarios: vec![vec![-1., 0., 0.], vec![0., -1., 0.], vec![1., 1., 0.]],
        probabilities: vec![0.1, 0.2, 0.7],
        // The tied losses tilt from joint mass .3 to .6 at this KL budget.
        alpha: 1. - (-(0.6 * 2_f64.ln() + 0.4 * (4_f64 / 7.).ln())).exp(),
        radius: 0.,
        risk_aversion: 1.,
        budget: 1.,
        lower_bounds: vec![0.45, 0., 0.1],
        upper_bounds: vec![1., 1., 0.1],
        max_iterations: 32,
    };
    let r = solve_wdro_evar(&s).unwrap();
    close(r.weights[2], 0.1, 1e-12);
    assert!(r.weights[0] >= 0.45 && r.weights[1] >= 0.);
    close(r.weights.iter().sum(), 1., 1e-12);
    let value = r.evar - r.robust_mean;
    let mut locked = s;
    locked.lower_bounds = vec![0.45, 0.45, 0.1];
    let fixed = solve_wdro_evar(&locked).unwrap();
    assert!(value <= fixed.evar - fixed.robust_mean + 1e-12);
    close(fixed.robust_mean, 0.495, 1e-12);
    close(fixed.duality_gap, 0., 1e-12);
    close(fixed.evar, -0.09, 1e-12);
    close(fixed.gradient[0], -0.8, 1e-12);
    close(fixed.gradient[1], -0.5, 1e-12);
}

#[test]
fn rare_loss_and_tiny_entropy_budget_preserve_the_tilt() {
    // For p=alpha -> 0, KL(Ber(c*p)||Ber(p))/p -> c ln(c) - c + 1.
    // The target tends to 1, so c=e and the scaled loss tilt tends to one.
    type D = Dual<1>;
    let p = 1e-16;
    for scale in [1., 1e16] {
        let mut s = bernoulli(D::variable(p, 0));
        s.scenarios = vec![vec![D::from_f64(-scale)], vec![D::zero()]];
        s.probabilities = vec![D::from_f64(p), D::from_f64(1. - p)];
        s.lower_bounds = vec![D::one()];
        s.radius = D::zero();
        s.risk_aversion = D::one();
        let r = solve_wdro_evar(&s).unwrap();
        close(r.evar.val() / (p * scale), std::f64::consts::E, 1e-12);
        close(r.evar.d[0] / scale, 1., 1e-12);
        assert!(r.evar.val() > -r.robust_mean.val());
        close(r.duality_gap.val(), 0., 1e-12);
    }
}

#[test]
fn blocked_returns_cannot_dilute_feasible_descent() {
    for (v, limit, first) in [
        (0., 0., 0.),
        (0.1, 0., 0.),
        (1., 0., 0.),
        (-0.1, 1., 0.),
        (0.1, 0.1, 0.1),
    ] {
        let mut s = pair(0.);
        s.scenarios = vec![vec![v, 0.01, 0.]];
        s.lower_bounds = vec![0.; 3];
        s.upper_bounds = vec![limit, 1., 1.];
        for count in [1, 2] {
            if count == 2 {
                // Now the objective is piecewise linear, so the solver must
                // find the optimum by descending along the active face.
                s.scenarios.push(vec![v, 0.02, 0.]);
                s.probabilities = vec![0.5; 2];
            }
            let r = solve_wdro_evar(&s).unwrap();
            close(r.weights[0], first, 1e-12);
            close(r.weights[1], 1. - first, 1e-12);
            close(r.weights[2], 0., 1e-12);
            close(r.duality_gap, 0., 1e-12);
        }
    }
}

#[test]
fn kkt_implicit_ad_case_a_tied_loss_and_case_b_interior_smooth() {
    // Case A: symmetric initializer is immediately optimal on tied max-loss manifold.
    fn case_a<T: Real>(theta: T) -> (T, T, T) {
        let s = WdroEvarSpec {
            scenarios: vec![
                vec![T::from_f64(0.02) + theta, T::from_f64(0.01)],
                vec![T::from_f64(0.01), T::from_f64(0.02) - theta],
            ],
            probabilities: vec![T::from_f64(0.5), T::from_f64(0.5)],
            alpha: T::from_f64(0.8),
            radius: T::from_f64(0.05),
            risk_aversion: T::from_f64(2.0),
            budget: T::one(),
            lower_bounds: vec![T::zero(); 2],
            upper_bounds: vec![T::one(); 2],
            max_iterations: 256,
        };
        let r = solve_wdro_evar(&s).unwrap();
        let obj = s.risk_aversion * r.evar - r.robust_mean;
        (r.weights[0], r.weights[1], obj)
    }

    let (w0_a_d1, w1_a_d1, obj_a_d1) = case_a(Dual::<1>::variable(0.0, 0));
    let (w0_a_d2, w1_a_d2, obj_a_d2) = case_a(Dual2::<1>::variable(0.0, 0));
    let exact_d2_obj_a = 300.0 + 750.0 * 2.0_f64.sqrt();
    close(w0_a_d1.val, 0.5, 1e-12);
    close(w0_a_d1.d[0], -50.0, 1e-8);
    close(w0_a_d1.d[0] + w1_a_d1.d[0], 0.0, 1e-10);
    close(obj_a_d1.d[0], 0.0, 1e-8);
    close(w0_a_d2.d1[0], -50.0, 1e-8);
    close(w0_a_d2.d2[0][0], 0.0, 1e-6);
    close(w0_a_d2.d1[0] + w1_a_d2.d1[0], 0.0, 1e-10);
    close(obj_a_d2.d2[0][0], exact_d2_obj_a, 1e-6);

    let h_a = 1e-5;
    let (w0_ap, _, obj_ap) = case_a(h_a);
    let (w0_am, _, obj_am) = case_a(-h_a);
    let (_, _, obj_a0) = case_a(0.0);
    let fd_w0_a = (w0_ap - w0_am) / (2.0 * h_a);
    let fd_d2_obj_a = (obj_ap - 2.0 * obj_a0 + obj_am) / (h_a * h_a);
    close(w0_a_d1.d[0], fd_w0_a, 1e-5);
    close(obj_a_d2.d2[0][0], fd_d2_obj_a, 1e-2);

    {
        let _guard = TapeScope::guard();
        let th = TapeScope::with_active(|t| t.input(0.0));
        let (w0_tv, _, _) = case_a(th);
        close(TapeScope::gradient_from(w0_tv).gradient(th), -50.0, 1e-8);
    }

    // Case B: smooth interior beta* > 0 optimum; Dual, Dual2, and TapeVar match central FD.
    fn case_b<T: Real>(theta: T) -> (T, T, T) {
        let s = WdroEvarSpec {
            scenarios: vec![
                vec![T::from_f64(0.08) + theta, T::from_f64(0.01)],
                vec![T::from_f64(-0.08), T::from_f64(0.02)],
                vec![T::from_f64(0.02), T::from_f64(-0.01)],
            ],
            probabilities: vec![T::from_f64(0.5), T::from_f64(0.25), T::from_f64(0.25)],
            alpha: T::from_f64(0.50),
            radius: T::from_f64(0.02),
            risk_aversion: T::from_f64(2.0),
            budget: T::one(),
            lower_bounds: vec![T::zero(); 2],
            upper_bounds: vec![T::one(); 2],
            max_iterations: 256,
        };
        let r = solve_wdro_evar(&s).unwrap();
        let obj = s.risk_aversion * r.evar - r.robust_mean;
        (r.weights[0], r.weights[1], obj)
    }

    let (w0_b_d1, w1_b_d1, obj_b_d1) = case_b(Dual::<1>::variable(0.0, 0));
    let (w0_b_d2, w1_b_d2, obj_b_d2) = case_b(Dual2::<1>::variable(0.0, 0));
    let h_b1 = 1e-6;
    let (w0_bp1, _, obj_bp1) = case_b(h_b1);
    let (w0_bm1, _, obj_bm1) = case_b(-h_b1);
    let fd_w0_b = (w0_bp1 - w0_bm1) / (2.0 * h_b1);
    let fd_obj_b = (obj_bp1 - obj_bm1) / (2.0 * h_b1);

    let h_b2 = 1e-4;
    let (w0_bp2, _, obj_bp2) = case_b(h_b2);
    let (w0_bm2, _, obj_bm2) = case_b(-h_b2);
    let (w0_b0, _, obj_b0) = case_b(0.0);
    let fd_d2_w0_b = (w0_bp2 - 2.0 * w0_b0 + w0_bm2) / (h_b2 * h_b2);
    let fd_d2_obj_b = (obj_bp2 - 2.0 * obj_b0 + obj_bm2) / (h_b2 * h_b2);

    close(w0_b_d1.val, 0.22563482108, 1e-9);
    close(w0_b_d1.d[0], 0.22463167984, 1e-8);
    close(w0_b_d1.d[0], fd_w0_b, 1e-7);
    close(w0_b_d1.d[0] + w1_b_d1.d[0], 0.0, 1e-12);
    close(obj_b_d1.d[0], fd_obj_b, 1e-7);
    close(w0_b_d2.d1[0], fd_w0_b, 1e-7);
    close(w0_b_d2.d1[0] + w1_b_d2.d1[0], 0.0, 1e-12);
    close(w0_b_d2.d2[0][0], 0.48610996, 1e-6);
    close(w0_b_d2.d2[0][0], fd_d2_w0_b, 1e-4);
    close(obj_b_d2.d2[0][0], fd_d2_obj_b, 1e-4);

    {
        let _guard = TapeScope::guard();
        let th = TapeScope::with_active(|t| t.input(0.0));
        let (w0_tv, _, _) = case_b(th);
        close(TapeScope::gradient_from(w0_tv).gradient(th), fd_w0_b, 1e-7);
    }
}

#[test]
fn wdro_preserves_a_known_optimum_across_return_units_and_cash_shifts() {
    // At radius 1 a two-asset deterministic problem maximizes
    // x w - hypot(w,1-w). Its unique interior root has 2w-1=x/sqrt(2-x²).
    let c = Dual2::<2>::from_value;
    let x = Dual2::variable(0.5, 0);
    let exact = c(0.5) + x * 0.5 / (c(2.) - x * x).sqrt();
    for (unit, offset) in [(1., 0.), (1e-14, 0.), (1e15, 0.), (1., 1e12)] {
        let cash = Dual2::<2>::variable(offset, 1);
        let mut s = pair(c(unit));
        s.scenarios = vec![vec![cash + x * unit, cash]];
        let r = solve_wdro_evar(&s).unwrap();
        let w = r.weights[0];
        close(w.val, exact.val, 1e-12);
        close(w.d1[0], exact.d1[0], 1e-10);
        close(w.d2[0][0], exact.d2[0][0], 1e-10);
        close(w.d1[1], 0., 1e-10);
        close(r.evar.d1[1], -1., 1e-12);
        close(r.robust_mean.d1[1], 1., 1e-12);
        assert!(r.duality_gap.val / unit < 1e-10);
        s.radius = c(0.);
        let corner = solve_wdro_evar(&s).unwrap();
        close(corner.weights[0].val, 1., 1e-14);
        close(corner.duality_gap.val / unit, 0., 1e-14);
    }
}

#[test]
fn fixed_budget_and_loss_keep_the_signed_residual() {
    let mut s = WdroEvarSpec {
        scenarios: vec![vec![1e20, 1., -1e20]],
        probabilities: vec![1.],
        alpha: 0.95,
        radius: 0.,
        risk_aversion: 1.,
        budget: 3.,
        lower_bounds: vec![1.; 3],
        upper_bounds: vec![1.; 3],
        max_iterations: 8,
    };
    let r = solve_wdro_evar(&s).unwrap();
    assert_eq!((r.evar, r.robust_mean, r.duality_gap), (-1., 1., 0.));
    s.budget = 1.;
    s.scenarios = vec![vec![1., 0.25, 1.]];
    for gross in [1e20, 1e160] {
        s.lower_bounds = vec![gross, 1., -gross];
        s.upper_bounds = s.lower_bounds.clone();
        s.radius = 1. / gross;
        let r = solve_wdro_evar(&s).unwrap();
        let wanted = 2_f64.sqrt() - 0.25;
        close(r.evar, wanted, 1e-14);
        close(r.robust_mean, -wanted, 1e-14);
        close(r.duality_gap, 0., 0.);
        s.budget = 0.;
        assert!(matches!(
            solve_wdro_evar(&s),
            Err(WdroEvarError::InvalidInput(_))
        ));
        s.budget = 1.;
    }
}

#[test]
fn forced_large_hedge_keeps_active_radius_return_and_curvature() {
    type D = Dual2<2>;
    let c = D::from_f64;
    let h = 1e160;
    let x = D::variable(1., 0);
    let y = D::variable(1., 1);
    let s = WdroEvarSpec {
        scenarios: vec![vec![c(1.), c(0.25), c(1.)]],
        probabilities: vec![c(1.)],
        alpha: c(0.95),
        radius: y / h,
        risk_aversion: c(1.),
        budget: c(1.),
        lower_bounds: vec![x * h, c(1.), -x * h],
        upper_bounds: vec![x * h, c(2.), -x * h],
        max_iterations: 8,
    };
    let r = solve_wdro_evar(&s).unwrap();
    close(r.evar.val, 2_f64.sqrt() - 0.25, 1e-14);
    close(r.evar.d1[0], 2_f64.sqrt(), 1e-14);
    close(r.evar.d1[1], 2_f64.sqrt(), 1e-14);
    close(r.evar.d2[0][1], 2_f64.sqrt(), 1e-14);
    close(r.gradient[0].d1[1] * h, 2_f64.sqrt(), 1e-14);
}

#[test]
fn fixed_hedges_leave_the_full_residual_budget_and_a_valid_dual_bound() {
    // On w = (h,x,-h,1-x), 0<=x<=1, the worst return is
    // .375 x − .125 − r sqrt(2h² + x² + (1−x)²). It increases up to x=1.
    for h in [1e10, 1e20, 1e160] {
        for radius in [0., 1. / h] {
            for k in 0..4 {
                let permute = |mut v: Vec<f64>| {
                    v.rotate_left(k);
                    v
                };
                let mut s = WdroEvarSpec {
                    scenarios: vec![permute(vec![1., 0.25, 1., -0.125])],
                    probabilities: vec![1.],
                    alpha: 0.95,
                    radius,
                    risk_aversion: 1.,
                    budget: 1.,
                    lower_bounds: permute(vec![h, 0., -h, 0.]),
                    upper_bounds: permute(vec![h, 1., -h, 1.]),
                    max_iterations: 40,
                };
                for cap in [1, 40] {
                    s.max_iterations = cap;
                    let mut r = solve_wdro_evar(&s).unwrap();
                    r.weights.rotate_right(k);
                    let x = r.weights[1];
                    close(x + r.weights[3], 1., 1e-13);
                    let loss = 0.125 - 0.375 * x + radius * h * 2_f64.sqrt();
                    close(r.evar, loss, 1e-13);
                    close(r.robust_mean, -loss, 1e-13);
                    assert!(r.duality_gap + 1e-13 >= 0.75 * (1. - x));
                    if cap > 1 {
                        close(x, 1., 1e-10);
                    }
                }
            }
        }
    }
}

#[test]
fn wdro_prices_the_net_mean_and_small_risk_coefficient_separately() {
    type D = Dual2<2>;
    let c = D::from_f64;
    let x = D::variable(0.5, 0);
    for h in [1e12, 1e20, 1e100] {
        let mut s = pair(c(0.));
        s.scenarios = vec![
            vec![c(h), c(0.)],
            vec![x * 2., c(0.)],
            vec![-c(h), c(0.)],
            vec![c(-2. * h), c(0.)],
        ];
        s.probabilities = vec![c(0.25), c(0.5), c(0.25), D::variable(-0., 1)];
        for _ in 0..4 {
            s.radius = c(0.);
            s.risk_aversion = c(0.);
            for cap in [1, 128] {
                s.max_iterations = cap;
                let r = solve_wdro_evar(&s).unwrap();
                let w = if cap == 1 { 0.5 } else { 1. };
                close(r.weights[0].val, w, 1e-13);
                close(r.robust_mean.val, 0.5 * w, 1e-13);
                close(r.gradient[0].val, -0.5, 1e-13);
                close(r.duality_gap.val, 0.5 * (1. - w), 1e-13);
            }
            s.radius = c(1.);
            for y in [D::variable(0., 1), D::variable(0.25, 1)] {
                s.risk_aversion = y / h;
                // The worst loss has mass 1/4. The interior solution maximizes
                // d*w − hypot(w,1-w) with d=(x−γh)/(1+γ).
                let d = (x - y) / (c(1.) + s.risk_aversion);
                let exact = c(0.5) + d * 0.5 / (c(2.) - d * d).sqrt();
                let r = solve_wdro_evar(&s).unwrap();
                let w = r.weights[0];
                close(w.val, exact.val, 1e-12);
                close(w.d1[0], exact.d1[0], 1e-11);
                close(w.d1[1], exact.d1[1], 1e-11);
                close(w.d2[0][1], exact.d2[0][1], 1e-10);
                close(r.gradient[0].val, r.gradient[1].val, 1e-11);
                assert!(r.duality_gap.val < 1e-10);
            }
            s.scenarios.rotate_left(1);
            s.probabilities.rotate_left(1);
        }
        let mut invalid = s;
        invalid.probabilities[3] = c(-1e-60);
        assert!(matches!(
            solve_wdro_evar(&invalid),
            Err(WdroEvarError::InvalidInput(_))
        ));
    }
}

#[test]
fn risk_neutral_weights_remain_smooth_when_worst_losses_tie() {
    let c = Dual2::<1>::from_f64;
    let x = Dual2::<1>::variable(0.5, 0);
    let mut s = pair(c(1.));
    s.risk_aversion = c(0.);
    s.scenarios = vec![
        vec![c(-1.), c(0.)],
        vec![c(-1.), c(0.)],
        vec![x * 2. + 1., c(0.)],
    ];
    s.probabilities = vec![c(0.25), c(0.25), c(0.5)];
    let exact = c(0.5) + x * 0.5 / (c(2.) - x * x).sqrt();
    let w = solve_wdro_evar(&s).unwrap().weights[0];
    close(w.val, exact.val, 1e-11);
    close(w.d1[0], exact.d1[0], 1e-11);
    close(w.d2[0][0], exact.d2[0][0], 1e-10);
}

#[test]
fn nested_tilt_and_allocation_recover_the_active_equations() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    // At KL(Ber(q) || Ber(p)), the tilted mass must be q itself.
    // The second case is close to the zero-budget singularity.
    for (p, value, tol) in [(0.2, 0.6, 1e-12), (0.75, 0.755, 3e-9)] {
        let q = J::variable(Dual2::variable(value, 0));
        let d = q - p;
        let kl = q * (d / p).ln_1p() + (c(1.) - q) * (-d / (1. - p)).ln_1p();
        let mut s = bernoulli(-(-kl).exp_m1());
        s.probabilities = vec![c(p), c(1. - p), c(0.)];
        let r = solve_wdro_evar(&s).unwrap();
        close(r.evar.dv.d2[0][0], 0., tol);
    }

    let x = J::variable(Dual2::variable(1., 0));
    let mut s = pair(x);
    let r = solve_wdro_evar(&s).unwrap();
    // Differentiate the stationarity condition x(2w−1)/||w|| = 0.4.
    let w = c(0.5) + c(0.2) / (x * x * 2. - 0.16).sqrt();
    close(r.weights[0].dv.d2[0][0], w.dv.d2[0][0], 1e-12);

    for unit in [1., 1e200] {
        let x = J::variable(Dual2::variable(0.7625, 0));
        s.scenarios = vec![vec![x * unit, c(0.)], vec![c(0.), c(unit)]];
        s.probabilities = vec![c(0.5); 2];
        s.risk_aversion = c(2.);
        s.radius = c(0.05 * unit);
        let r = solve_wdro_evar(&s).unwrap();
        // Both losses bind, so xw = 1−w, and all variance lanes vanish.
        close(r.weights[0].dv.d2[0][0], -6. / 1.7625_f64.powi(4), 1e-12);
        assert_eq!(r.robust_variance.val(), 0.);
        assert!(!r.robust_variance.has_nonzero_derivative_lanes());
    }
}

#[test]
fn zero_holdings_do_not_set_the_scale_of_the_live_objective() {
    let c = Dual2::<1>::from_f64;
    for (unit, t, blocked, cap) in [
        (1., 0.4, 1e200, 0.),
        (1e-200, 0.4, 1e200, 0.),
        (1., 0., 1., 1.),
        (1., 0.4, 1e100, 1.),
    ] {
        let x = Dual2::variable(t, 0);
        let w = c(0.5) + x * 0.5 / (c(2.) - x * x).sqrt();
        let mut s = pair(c(unit));
        s.scenarios = vec![vec![x * unit, c(0.), c(-blocked)]];
        s.lower_bounds.push(c(0.));
        s.upper_bounds.push(c(cap));
        let r = solve_wdro_evar(&s).unwrap();
        close(r.weights[0].val, w.val, 1e-12);
        close(r.weights[0].d1[0], w.d1[0], 1e-12);
        close(r.weights[0].d2[0][0], w.d2[0][0], 1e-12);
        close(r.gradient[2].val, 2. * blocked, 0.);
        close(r.duality_gap.val / unit, 0., 1e-12);
    }

    // On the smooth entropy face the disabled asset must also be absent
    // from the covariance projection used for the KKT Hessian.
    let mut s = pair(Dual2::variable(0.1, 0));
    s.scenarios = [[0.2, 0.], [0., 0.1], [-0.2, 0.], [0., -0.1]]
        .map(|r| r.map(c).to_vec())
        .to_vec();
    s.alpha = c(0.25);
    s.probabilities = vec![c(0.25); 4];
    let expected = solve_wdro_evar(&s).unwrap().weights[0];
    s.lower_bounds.push(c(0.));
    s.upper_bounds.push(c(0.));
    for (r, t) in s.scenarios.iter_mut().zip([1e200, -1e200, -1e200, 1e200]) {
        r.push(c(t));
    }
    let actual = solve_wdro_evar(&s).unwrap().weights[0];
    close(actual.val, expected.val, 1e-12);
    close(actual.d1[0], expected.d1[0], 1e-12);
    close(actual.d2[0][0], expected.d2[0][0], 1e-11);
}

#[test]
fn reciprocal_return_and_budget_units_preserve_cash_and_risk() {
    type D = Dual2<2>;
    let c = D::from_value;
    let x = D::variable(0.4, 0);
    let b = D::variable(1., 1);
    let w = c(0.5) + x * 0.5 / (c(2.) - x * x).sqrt();
    for unit in [1e-200, 1., 1e200] {
        let mut s = pair(c(1. / unit));
        s.scenarios = vec![vec![x / unit, c(0.)]];
        s.budget = b * unit;
        s.upper_bounds = vec![c(1e250); 2];
        let r = solve_wdro_evar(&s).unwrap();
        let holding = r.weights[0] / unit;
        close(holding.val, w.val, 1e-12);
        close(holding.d1[1], w.val, 1e-12);
        close(holding.d2[0][1], w.d1[0], 1e-12);
        // Envelope theorem, dEVaR/dx = −w at the common adverse shift.
        close(r.evar.d1[0], -w.val, 1e-12);
        close(r.evar.d2[0][1], -w.val, 1e-12);
        close(r.duality_gap.val, 0., 1e-12);
    }
}

#[test]
fn active_cash_return_and_radius_cancel_before_rescaling() {
    type D = Dual2<1>;
    let mut s = bernoulli(D::from_value(0.95));
    s.budget = D::from_value(1e300);
    s.lower_bounds = vec![s.budget];
    s.upper_bounds = vec![s.budget];
    s.radius = D::variable(1., 0) * 1e100;
    s.scenarios = vec![vec![s.radius]];
    s.probabilities = vec![D::one()];
    let r = solve_wdro_evar(&s).unwrap();
    // The entire gross cash return is consumed by the adverse shift.
    for y in [r.evar, r.robust_mean, r.gradient[0]] {
        assert_eq!(y.val, 0.);
        assert!(!y.has_nonzero_derivative_lanes());
    }
}
