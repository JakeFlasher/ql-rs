use ql_ad::{Dual2, TapeScope};
use ql_rates::{
    ForwardDynamics::{DisplacedLognormal as Shift, Normal},
    ForwardScheme::{Euler, PredictorCorrector},
    ForwardStep, MarketModelError, TenorCurve, TenorRestriction,
    TerminalForwardScheme::IterativePredictorCorrector as Ipc,
};

fn near(x: f64, y: f64) {
    assert!((x - y).abs() <= 2e-14 * y.abs(), "{x:e} expected {y:e}");
}

#[test]
fn par_cash_and_jacobian_survive_a_near_loss_and_opposing_tiny_coupons() {
    type J = Dual2<2>;
    for (x, y) in [
        (-1. + 2f64.powi(-50), 2f64.powi(50)),
        (-1. + 2f64.powi(-52), 1e16),
        (2f64.powi(-60), -2f64.powi(-60)),
    ] {
        let c =
            TenorCurve::from_forwards(&[1., 1.], &[J::variable(x, 0), J::variable(y, 1)]).unwrap();
        // Reprice ((1+x)(1+y) - 1)/(2+y) and differentiate before rounding.
        let a = 2. + y;
        let s = if x.abs() < 0.5 {
            x.mul_add(y, x + y)
        } else {
            (1. + x).mul_add(y, x)
        } / a;
        let g = [(1. + y) / a, (2. + x) / a / a];
        for rate in [
            c.swap_rate(0, 2).unwrap(),
            c.coterminal_swap_rates(0).unwrap()[0],
        ] {
            near(rate.val, s);
            near(rate.d1[0], g[0]);
            near(rate.d1[1], g[1]);
            near(rate.d2[0][1], 1. / a / a);
        }
        let jac = c.swap_forward_gradient(0, 2).unwrap();
        near(jac[0].val, g[0]);
        near(jac[1].val, g[1]);
        near(jac[1].d1[0], 1. / a / a);
        near(jac[0].d1[1], 1. / a / a);
        near(jac[0].d2[1][1], -2. / a / a / a);
        near(jac[1].d2[0][1], -2. / a / a / a);
        near(jac[1].d2[1][1], 6. * (2. + x) / a / a / a / a);
    }
}

#[test]
fn par_does_not_discard_cash_when_the_normalized_weight_rounds_to_zero() {
    let c = TenorCurve::from_forwards(&[1e-300, 1e100], &[1e300, 1e-100]).unwrap();
    // Two gross factors of two give three units of net cash.
    near(c.swap_rate(0, 2).unwrap(), 3e-100);
    near(c.coterminal_swap_rates(0).unwrap()[0], 3e-100);
    near(c.swap_forward_gradient(0, 2).unwrap()[1], 2.);
    let root = [1e300, 0., 0., 1.];
    for r in [
        c.swap_factor_root(0, 2, 2, &root, &Normal, None).unwrap(),
        c.coterminal_factor_root(0, 2, &root, &Normal, &Normal)
            .unwrap(),
    ] {
        near(r[0], 2e-100);
        near(r[1], 2.);
    }
    let raw = c
        .forward_factor_root(0, 2, &[2e-100, 2., 0., 1.], &Normal, &Normal)
        .unwrap();
    near(raw[0], 1e300);
}

#[test]
fn bootstrap_retains_the_tail_annuity_ratio_at_tiny_accruals() {
    type J = Dual2<2>;
    let [a, b] = [J::variable(2e-200, 0), J::variable(1e-200, 1)];
    for c in [
        TenorCurve::from_coterminal(&[1e-200; 2], &[a, b]).unwrap(),
        TenorCurve::from_constant_maturity(&[1e-200; 3], &[a, b, b], 2).unwrap(),
    ] {
        let f = c.forwards()[0];
        near(f.val, 3e-200);
        near(f.d1[0], 2.);
        near(f.d1[1], -1.);
        near(c.swap_rate(0, 2).unwrap().val, a.val);
    }
}

#[test]
fn bond_ratio_uses_only_the_requested_interval_even_after_temporary_overflow() {
    type J = Dual2<1>;
    let v = J::from_value;
    let loss = -1. + 2f64.powi(-50);
    let g = 2f64.powi(-50) * 1e165;
    let c = TenorCurve::from_forwards(
        &[1.; 5],
        &[v(1e165), v(1e165), v(loss), v(loss), J::variable(0.1, 0)],
    )
    .unwrap();
    for (i, j, want) in [(0, 4, g * g), (4, 0, 1. / g / g)] {
        let p = c.discount_ratio(i, j).unwrap();
        near(p.val, want);
        assert_eq!((p.d1, p.d2), ([0.], [[0.]]));
    }
}

#[test]
fn one_coupon_and_flat_direction_are_identities_in_both_bases() {
    type J = Dual2<1>;
    for x in [1e-200, 1e-160, 1e200] {
        let s = J::variable(x, 0);
        let c = TenorCurve::from_forwards(&[x, x], &[J::from_value(0.); 2]).unwrap();
        for first in [0, 1] {
            for r in [
                c.coterminal_factor_root(first, 1, &[s, s], &Normal, &Normal)
                    .unwrap(),
                c.forward_factor_root(first, 1, &[s, s], &Normal, &Normal)
                    .unwrap(),
            ] {
                for (i, t) in r.iter().enumerate() {
                    let active = f64::from(i >= first);
                    near(t.val, x * active);
                    near(t.d1[0], active);
                }
            }
        }
    }
}

#[test]
fn simultaneous_shift_and_accrual_unit_changes_do_not_lose_loadings() {
    type J = Dual2<2>;
    for (tau, delta, level, x) in [
        (1e100, 1e-100, 1e-200, 1e-200),
        (1e-100, 1e100, 1e200, 1e200),
    ] {
        let c = TenorCurve::from_forwards(&[tau], &[J::from_value(0.)]).unwrap();
        let grid = TenorRestriction::new(&[0, 1], &[delta]).unwrap();
        let y = grid
            .factor_root(
                &c,
                0,
                1,
                &[J::variable(x, 0)],
                &Shift(vec![J::variable(level, 1)]),
                &Normal,
            )
            .unwrap()[0];
        near(y.val, x);
        near(y.d1[0], 1.);
        near(y.d1[1], 1.);
        near(y.d2[0][1], tau / delta);
    }
}

#[test]
fn signed_directions_leave_the_unhedged_cash_in_swap_and_forward_units() {
    let c = TenorCurve::from_forwards(&[1.; 3], &[0.; 3]).unwrap();
    let grid = TenorRestriction::new(&[0, 3], &[3.]).unwrap();
    for x in [1e16, 1e100] {
        let r = [x, 3., -x];
        for mapped in [
            c.swap_factor_root(0, 3, 1, &r, &Normal, None).unwrap(),
            c.coterminal_factor_root(0, 1, &r, &Normal, &Normal)
                .unwrap(),
            grid.factor_root(&c, 0, 1, &r, &Normal, &Normal).unwrap(),
        ] {
            near(mapped[0], 1.);
        }
    }
}

#[test]
fn terminal_and_general_steps_retain_signed_factor_and_tenor_sums() {
    type J = Dual2<1>;
    let v = J::from_value;
    for x in [1e16, 1e100] {
        let row = [v(1.), v(1.), v(1.), v(x), J::variable(0.5, 0), v(-x)];
        let p = ForwardStep::new(&[1.; 2], Normal, 3, &row, 0, 2).unwrap();
        let f = [v(0.); 2];
        for d in [
            p.drifts(&f).unwrap(),
            p.advance(&f, &[0.; 3], Euler).unwrap(),
            p.advance(&f, &[0.; 3], PredictorCorrector).unwrap(),
            p.advance_terminal(&f, &[0.; 3], Ipc).unwrap(),
        ] {
            near(d[0].val, -0.5);
            near(d[0].d1[0], -1.);
        }
        let shock = ForwardStep::new(&[1.], Normal, 3, &[1.; 3], 0, 1).unwrap();
        near(shock.advance(&[0.], &[x, 1., -x], Euler).unwrap()[0], 1.);
        let tail = ForwardStep::new(&[1.; 4], Normal, 1, &[1., x, 1., -x], 0, 4).unwrap();
        near(tail.drifts(&[0.; 4]).unwrap()[0], -1.);
    }
}

#[test]
fn drift_keeps_small_displaced_weight_until_factor_scaling() {
    type J = Dual2<1>;
    let v = J::from_value;
    let p = ForwardStep::new(
        &[1., 1e-200],
        Shift(vec![v(1.), J::variable(1e-200, 0)]),
        1,
        &[v(1e150); 2],
        0,
        2,
    )
    .unwrap();
    let d = p.drifts(&[v(0.); 2]).unwrap()[0];
    near(d.val, -1e-100);
    near(d.d1[0], -1e100);
}

#[test]
fn a_signed_drift_that_hits_the_principal_boundary_restores_the_tape() {
    let _guard = TapeScope::guard_with_hessian();
    let [z, one, x] = TapeScope::with_active(|t| [t.input(0.), t.input(1.), t.input(1e16)]);
    let s = ForwardStep::new(&[1.; 2], Normal, 3, &[one, one, one, x, one, -x], 0, 2).unwrap();
    let check = || TapeScope::with_active(|t| (t.ops.len(), t.mark()));
    let before = check();
    for scheme in [Euler, PredictorCorrector] {
        assert_eq!(
            s.advance(&[z; 2], &[0.; 3], scheme).unwrap_err(),
            MarketModelError::Domain
        );
        assert_eq!(check(), before);
    }
    assert_eq!(
        s.advance_terminal(&[z; 2], &[0.; 3], Ipc).unwrap_err(),
        MarketModelError::Domain
    );
    assert_eq!(check(), before);
}

#[test]
fn absolute_loading_and_coupon_weight_may_both_be_out_of_range() {
    type J = Dual2<1>;
    let q = TenorCurve::from_forwards(&[1e-200, 1e200], &[J::from_value(0.); 2]).unwrap();
    let r = [J::variable(1., 0) * 1e200, J::from_value(0.)];
    let unit = Shift(vec![J::from_value(1e200), J::from_value(1.)]);
    for mapped in [
        q.swap_factor_root(0, 2, 1, &r, &unit, None).unwrap(),
        q.coterminal_factor_root(0, 1, &r, &unit, &Normal).unwrap(),
    ] {
        near(mapped[0].val, 1.);
        near(mapped[0].d1[0], 1.);
    }
}

#[test]
fn alpha_fit_preserves_small_signed_factor_and_early_slab_directions() {
    use ql_rates::{AlphaBounds, AlphaForm, AlphaFormCalibration, AlphaPolicy};
    let (h, f) = (2f64.powi(400), 2f64.powi(-700));
    for form in [AlphaForm::InverseLinear, AlphaForm::LinearHyperbolic] {
        let cfg = AlphaFormCalibration {
            displacement: 0.04,
            max_iterations: 2,
            vol_tolerance: 1e-13 * h,
            form,
            policy: AlphaPolicy::NearestFeasible,
            search_steps: 5,
            alpha_tolerance: 1e-12,
        };
        let b = AlphaBounds {
            initial: 0.25,
            min: 0.25,
            max: 0.25,
        };
        let curve = TenorCurve::from_forwards(&[0.5; 2], &[0.; 2]).unwrap();
        let prior = [vec![0., 0., 2. * h, f], vec![0., 0., 1.5 * h, -f]];
        let out = cfg
            .fit(&curve, &[1., 4.], &prior, &[2. * h, 1.25 * h], &[b; 2])
            .unwrap();
        near(out.fit.swap_roots[0][3], f);
        near(out.fit.swap_roots[1][3], -f);

        // At fixed total variance, the early-slab ratio changes by the
        // prescribed shape at the two slab end times (1 and 4 years).
        let curve = TenorCurve::from_forwards(&[0.5; 3], &[0.; 3]).unwrap();
        let prior = [vec![0., 0., -f], vec![0., 0., h], vec![0., 0., 0.]];
        let out = cfg
            .fit(
                &curve,
                &[1., 4., 9.],
                &prior,
                &[0., h / 2., h / 3.],
                &[b; 3],
            )
            .unwrap();
        let shape = |z: f64| match form {
            AlphaForm::InverseLinear => 1. / (1. + z),
            AlphaForm::LinearHyperbolic => {
                (1. + z * (z.atan() - std::f64::consts::FRAC_PI_2)).sqrt()
            }
        };
        near(out.fit.swap_roots[0][2], -f * shape(0.25) / shape(1.));
        near(out.fit.swap_roots[1][2], h);
        assert_eq!(out.fit.swap_roots[2][2], 0.);
    }
}

#[test]
fn opposing_tiny_coupons_keep_two_rounds_of_compounded_excess() {
    let h = 2f64.powi(-173);
    let loss = -2. * h * h;
    let grid = TenorRestriction::new(&[0, 4], &[4.]).unwrap();
    // The total gross is (1-h²)² in any coupon order.
    for f in [[h, -h, -h, h], [h, h, -h, -h], [h, -h, h, -h]] {
        let c = TenorCurve::from_forwards(&[1.; 4], &f).unwrap();
        near(c.swap_rate(0, 4).unwrap(), loss / 4.);
        near(c.coterminal_swap_rates(0).unwrap()[0], loss / 4.);
        near(grid.curve(&c).unwrap().forwards()[0], loss / 4.);
    }
}

#[test]
fn negative_par_jacobian_uses_the_surviving_principal_and_earlier_coupons() {
    let gross = [-46, -10, -37, -22].map(|i| 2f64.powi(i));
    let f = gross.map(|x| x - 1.);
    let c = TenorCurve::from_forwards(&[1.; 4], &f).unwrap();
    let [a, b, d, e] = gross;
    let annuity = 1. + e + d * e + b * d * e;
    let s = (a * b * d * e - 1.) / annuity;
    let g1 = (a - s) * d * e / annuity;
    near(c.swap_forward_gradient(0, 4).unwrap()[1], g1);
    let r = [0., 1., 0., 0.];
    near(
        c.swap_factor_root(0, 4, 1, &r, &Normal, None).unwrap()[0],
        g1,
    );
    near(
        c.coterminal_factor_root(0, 1, &r, &Normal, &Normal)
            .unwrap()[0],
        g1,
    );
}

#[test]
fn the_weighted_row_keeps_its_low_part_until_after_the_factor_dot() {
    let x = 1e16;
    let step = ForwardStep::new(&[1.; 3], Normal, 2, &[1., 1., 1., 0., x, -x], 0, 3).unwrap();
    // Row 1 contributes (1,0) to a tail whose next pair sums to zero.
    near(step.drifts(&[0.; 3]).unwrap()[0], -1.);
    for (a, b, tau, d) in [(1e200, 1e-100, 1e-200, 1e-100), (1e-200, 1e200, 1e200, 1.)] {
        let step = ForwardStep::new(&[1., tau], Shift(vec![1., d]), 1, &[a, b], 0, 2).unwrap();
        near(step.drifts(&[0.; 2]).unwrap()[0], -(a * b) * (tau * d));
    }
}

#[test]
fn signed_factor_and_tenor_risks_can_offset_with_positive_loadings() {
    type J = Dual2<1>;
    let v = J::from_value;
    let x = |d| J {
        val: 1.,
        d1: [d],
        d2: [[0.]],
    };
    let a = 1e16;
    for step in [
        ForwardStep::new(&[1.; 4], Normal, 1, &[v(1.), x(a), x(1.), x(-a)], 0, 4).unwrap(),
        ForwardStep::new(
            &[1.; 2],
            Normal,
            3,
            &[v(1.), v(1.), v(1.), x(a), x(1.), x(-a)],
            0,
            2,
        )
        .unwrap(),
    ] {
        let d = step.drifts(&vec![v(0.); step.accruals().len()]).unwrap()[0];
        near(d.val, -3.);
        near(d.d1[0], -1.);
    }
}

#[test]
fn a_large_loading_recovers_the_risk_of_a_vanishing_weight() {
    type J = Dual2<1>;
    let v = J::from_value;
    let curve =
        TenorCurve::from_forwards(&[1e-300, 1e100], &[v(1e300), J::variable(1., 0) * 1e-100])
            .unwrap();
    let r = [v(1e300), v(0.)];
    for mapped in [
        curve.swap_factor_root(0, 2, 1, &r, &Normal, None).unwrap(),
        curve
            .coterminal_factor_root(0, 1, &r, &Normal, &Normal)
            .unwrap(),
    ] {
        near(mapped[0].val, 2e-100);
        near(mapped[0].d1[0], 1e-100);
    }
}

#[test]
fn reverse_curve_risk_keeps_the_mixed_partial_at_a_near_loss() {
    let tape = TapeScope::guard_with_hessian();
    let x = -1. + 2f64.powi(-52);
    let y = 1e16;
    let f = TapeScope::with_active(|t| [t.input(x), t.input(y)]);
    let c = TenorCurve::from_forwards(&[1.; 2], &f).unwrap();
    let s = c.swap_rate(0, 2).unwrap();
    let g = c.swap_forward_gradient(0, 2).unwrap();
    let stopped = tape.stop().unwrap();
    let (price, delta, hessian) = stopped.value_grad_and_hessian(&s, &f);
    let a = 2. + y;
    near(price, (x + 1.).mul_add(y, x) / a);
    near(delta[1], (x + 2.) / a / a);
    near(hessian[0][1], 1. / a / a);
    let (_, delta, hessian) = stopped.value_grad_and_hessian(&g[1], &f);
    near(delta[0], 1. / a / a);
    near(hessian[0][1], -2. / a / a / a);
}

#[test]
fn signed_risk_lanes_survive_forward_and_swap_restrictions() {
    type J = Dual2<1>;
    let v = J::from_value;
    let j = |d| J {
        val: 1.,
        d1: [d],
        d2: [[0.]],
    };
    let c = TenorCurve::from_forwards(&[1.; 3], &[v(0.); 3]).unwrap();
    let r = [j(1e16), j(1.), j(-1e16)];
    let grid = TenorRestriction::new(&[0, 3], &[3.]).unwrap();
    for row in [
        c.swap_factor_root(0, 3, 1, &r, &Normal, None).unwrap(),
        c.coterminal_factor_root(0, 1, &r, &Normal, &Normal)
            .unwrap(),
        grid.factor_root(&c, 0, 1, &r, &Normal, &Normal).unwrap(),
    ] {
        near(row[0].val, 1.);
        near(row[0].d1[0], 1. / 3.);
    }
}

#[test]
fn an_extreme_displacement_ratio_can_cancel_a_subnormal_coupon_fraction() {
    type J = Dual2<1>;
    let v = J::from_value;
    let (a, b) = (2f64.powi(550), 2f64.powi(-550));
    let curve = TenorCurve::from_forwards(&[a, b], &[v(0.); 2]).unwrap();
    let from = Shift(vec![v(1.), v(a)]);
    let to = Shift(vec![v(b), v(a)]);
    let r = [v(0.), J::variable(1., 0)];
    // The coupon fraction rounds to zero. The opposite unit change
    // overflows, while the combined factor is 1/(1+2^-1100).
    for y in [
        curve
            .swap_factor_root(0, 2, 1, &r, &from, Some(v(b)))
            .unwrap(),
        curve.coterminal_factor_root(0, 1, &r, &from, &to).unwrap(),
    ] {
        near(y[0].val, 1.);
        near(y[0].d1[0], 1.);
    }
}

#[test]
fn the_flat_inverse_nets_neighbor_shocks_before_converting_back_to_forwards() {
    type J = Dual2<1>;
    let v = J::from_value;
    let (a, b) = (2f64.powi(500), 2f64.powi(-500));
    let shock = 2f64.powi(100);
    let aligned = J::variable(shock, 0);
    let curve = TenorCurve::from_forwards(&[b, a], &[v(0.); 2]).unwrap();
    let target = Shift(vec![v(1.), v(3.)]);
    // dF0=dS0+(a/b)(dS0-dS1). Reusing a rounded dF1/3 would
    // manufacture a large residual before the subsequent conversion.
    let f = curve
        .forward_factor_root(0, 1, &[aligned; 2], &Normal, &target)
        .unwrap();
    near(f[0].val, shock);
    near(f[0].d1[0], 1.);
    near(f[1].val, shock / 3.);
    near(f[1].d1[0], 1. / 3.);
    assert_eq!(
        curve
            .forward_factor_root(0, 1, &[v(shock.next_up()), aligned], &Normal, &target)
            .unwrap_err(),
        MarketModelError::Numerical
    );
}

#[test]
fn equal_rounded_half_annuities_do_not_erase_the_gradient_curvature() {
    type J = Dual2<2>;
    for h in [-40, -60, -100, -173].map(|i| 2f64.powi(i)) {
        let c = TenorCurve::from_forwards(
            &[1.; 4],
            &[
                J::from_value(-h),
                J::from_value(h),
                J::variable(-h, 0),
                J::variable(h, 1),
            ],
        )
        .unwrap();
        // The last two weights total 2+h. The first pair total
        // (2+h)(1-h²). Their difference enters ∂³S/(∂F₀ ∂F₂ ∂F₃).
        let a = (2. + h) * (2. - h * h);
        let expected = (1. + h) * (2. + h) * h * h / a.powi(3);
        near(c.swap_forward_gradient(0, 4).unwrap()[0].d2[0][1], expected);
    }
}

#[test]
fn the_output_displacement_curvature_is_scaled_by_the_actual_shock() {
    type J = Dual2<1>;
    let v = J::from_value;
    let c = TenorCurve::from_forwards(&[1.; 2], &[v(0.); 2]).unwrap();
    // At a flat zero curve a common absolute shock r maps to r/d.
    for (d, x, y, g, h) in [
        (1e-200, 1e-300, 1e-100, -1e100, 2e300),
        (1e200, 1e300, 1e100, -1e-100, 2e-300),
    ] {
        let shift = J::variable(d, 0);
        let unit = Shift(vec![shift; 2]);
        let r = [v(x); 2];
        for out in [
            c.swap_factor_root(0, 2, 1, &r, &Normal, Some(shift))
                .unwrap()[0],
            c.swap_factor_root(1, 2, 1, &r, &Normal, Some(shift))
                .unwrap()[0],
            c.coterminal_factor_root(0, 1, &r, &Normal, &unit).unwrap()[0],
            c.forward_factor_root(0, 1, &r, &Normal, &unit).unwrap()[0],
            c.forward_factor_root(1, 1, &r, &Normal, &unit).unwrap()[1],
        ] {
            near(out.val, y);
            near(out.d1[0], g);
            near(out.d2[0][0], h);
        }
    }
    assert_eq!(
        c.swap_factor_root(0, 2, 1, &[v(1.); 2], &Normal, Some(J::variable(1e-200, 0)))
            .unwrap_err(),
        MarketModelError::Numerical,
    );
}
