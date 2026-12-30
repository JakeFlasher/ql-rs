use ql_ad::{
    Dual, Dual2, Jet1, Jet2Term, Real, ScaledJetCoeff as Coeff, TapeScope, TapeVar, sum_products,
};

#[test]
fn scalar_comparisons_ignore_sensitivities_and_parts_preserve_them() {
    let a = Dual::<2>::variable(1., 0);
    let b = Dual::<2>::variable(1., 1);
    assert_eq!(a, b);
    assert!(a.same_value_and_risk(&a));
    assert!(!a.same_value_and_risk(&b));
    assert_eq!(a.into_parts(), (1., [1., 0.]));
    assert_ne!(a.into_parts(), b.into_parts());
    let x = Dual2::<2>::variable(0., 0);
    let y = Dual2::<2>::variable(0., 1);
    assert_eq!(x * y, x * x);
    assert!(!(x * y).same_value_and_risk(&(x * x)));
    assert_eq!((x * y).into_parts(), (0., [0., 0.], [[0., 1.], [1., 0.]]));
    assert_ne!((x * y).into_parts(), (x * x).into_parts());
}

#[test]
fn mirrored_jet_inputs_match_both_recorded_nodes_without_tape_arithmetic() {
    let guard = TapeScope::guard_with_hessian();
    let (a, b) = TapeScope::with_active(|t| (t.input(2.), t.input(2.)));
    let before = TapeScope::with_active(|t| t.len());
    let x = Jet1::<TapeVar> { v: a, dv: b };
    assert!(x.same_value_and_risk(&x));
    assert!(!x.same_value_and_risk(&Jet1 { v: b, ..x }));
    assert!(!x.same_value_and_risk(&Jet1 { dv: a, ..x }));
    let literal = TapeVar::from_f64(2.);
    assert!(!a.same_value_and_risk(&literal));
    assert!(literal.same_value_and_risk(&TapeVar::from_f64(2.)));
    assert_eq!(guard.stop().unwrap().len(), before);
}

#[test]
fn comparisons_follow_the_primal_and_activity_includes_both_directions() {
    type J = Jet1<Dual<1>>;
    let x = J::variable(Dual::from_value(1.));
    let y = J::constant(Dual::variable(1., 0));
    assert_eq!(x, y);
    assert_eq!(x.partial_cmp(&y), Some(std::cmp::Ordering::Equal));
    assert_eq!(x.max_val(y).dv.val, 1.);
    assert_eq!(y.min_val(x).v.d, [1.]);
    assert!(x.has_nonzero_derivative_lanes() && y.has_nonzero_derivative_lanes());
    let mut z = J::zero().sqrt();
    assert!(z.all_lanes_finite());
    assert!(!z.has_nonzero_derivative_lanes());
    z.dv.d[0] = f64::NAN;
    assert!(!z.all_lanes_finite());
    assert!(J::has_nested_derivatives());
    assert!(J::needs_second_order());
    assert_eq!(J::derivative_order(), 2);
    assert_eq!(f64::derivative_order(), 0);
    assert_eq!(Jet1::<f64>::derivative_order(), 1);
    assert!(!Jet1::<f64>::needs_second_order());
    assert!(Jet1::<f64, true>::needs_second_order());
    assert!(Jet1::<Dual<1>, true>::needs_second_order());
    assert!(Jet1::<Dual2<1>>::needs_second_order());
    assert_eq!(Jet1::<Dual2<1>>::derivative_order(), 3);
    assert_eq!(Jet1::<J>::derivative_order(), 3);
    assert_eq!(Jet1::<Jet1<Dual2<1>>>::derivative_order(), 4);
    assert_eq!(f64::newton_lift_steps(), 0);
    assert_eq!(Jet1::<f64>::newton_lift_steps(), 1);
    assert_eq!(J::newton_lift_steps(), 2);
    assert_eq!(Jet1::<J>::newton_lift_steps(), 2);
    assert_eq!(Jet1::<Jet1<Dual2<1>>>::newton_lift_steps(), 3);
    for (hessian, order) in [(false, 1), (true, 2)] {
        let _guard = if hessian {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        assert_eq!(TapeVar::derivative_order(), order);
        assert_eq!(Jet1::<TapeVar>::derivative_order(), order + 1);
        assert!(Jet1::<TapeVar>::needs_second_order());
    }
}

#[test]
fn mixed_direction_requires_local_hessian_even_for_first_order_base() {
    type J = Jet1<Dual<1>>;
    let x = J::variable(Dual::variable(2., 0));
    let f = J::lift_jet2_fn(
        &[x],
        4.,
        |_| Coeff::from_f64(4.),
        |_, _| Coeff::from_f64(2.),
    );
    assert_eq!((f.v.val, f.v.d, f.dv.val, f.dv.d), (4., [4.], 4., [2.]));
}

#[test]
fn local_quadratics_propagate_mixed_partials_and_active_seeds() {
    type J = Jet1<Dual2<2>>;
    let x = J {
        v: Dual2::variable(2., 0),
        dv: Dual2::from_value(2.),
    };
    let y = J {
        v: Dual2::variable(3., 1),
        dv: x.v,
    };
    let expected = x * x - x * y * 3. + y * y * 2.;
    let c = Coeff::from_f64;
    let term = Jet2Term {
        grad: [c(-5.), c(6.)],
        hess: [[c(2.), c(-3.)], [c(-3.), c(4.)]],
    };
    let half = Jet2Term {
        grad: term.grad.map(|a| a * 0.5),
        hess: term.hess.map(|row| row.map(|a| a * 0.5)),
    };
    for v in [
        J::lift_jet2(&[x, y], 4., &term),
        J::lift_jet2_terms(&[x, y], 4., &[half, half]),
        J::lift_jet2_fn(&[x, y], 4., |i| term.grad[i], |i, j| term.hess[i][j]),
    ] {
        for (lhs, rhs) in [(v.v, expected.v), (v.dv, expected.dv)] {
            assert_eq!(lhs.into_parts(), rhs.into_parts());
        }
    }
}

#[test]
fn tiny_seed_retains_a_large_local_coefficient() {
    let c = Coeff::from_f64(1.).scale_exp2(1100);
    let seed = 2_f64.powi(-1000);
    let x = Jet1::<f64> { v: 0., dv: seed };
    let y = Jet1::lift_jet2(
        &[x],
        0.,
        &Jet2Term {
            grad: [c],
            hess: [[Coeff::ZERO]],
        },
    );
    assert_eq!(y.v, 0.);
    assert_eq!(y.dv, 2_f64.powi(100));
}

fn cubic<T: Real>(x: T) -> Jet1<T> {
    let x = Jet1::variable(x);
    sum_products(&[(Coeff::from_f64(1.), [x, x, x])])
}

#[test]
fn nested_product_and_quadratic_preserve_hessians_on_forward_and_reverse_scalars() {
    let out = cubic(Dual2::<1>::variable(2., 0));
    assert_eq!((out.dv.val, out.dv.d1, out.dv.d2), (12., [12.], [[6.]]));
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(2.));
    let cube = cubic(x);
    let c = Coeff::from_f64;
    let v = Jet1::<TapeVar> { v: x, dv: x * x };
    let square = Jet1::lift_jet2(
        &[v],
        4.,
        &Jet2Term {
            grad: [c(4.)],
            hess: [[c(2.)]],
        },
    );
    let tape = guard.stop().unwrap();
    // d(x²)[x²] = 2x³.
    for (result, expected) in [
        (cube.v, (8., 12., 12.)),
        (cube.dv, (12., 12., 6.)),
        (square.v, (4., 4., 2.)),
        (square.dv, (16., 24., 24.)),
    ] {
        let (p, g, h) = tape.value_grad_and_hessian(&result, &[x]);
        assert_eq!((p, g[0], h[0][0]), expected);
    }
}

#[test]
fn integer_constant_powers_work_on_nonpositive_bases() {
    type J = Jet1<Dual2<1>>;
    for base in [0., -2.] {
        let x = J::variable(Dual2::variable(base, 0));
        for (exponent, expected) in [(0., J::one()), (1., x), (2., x * x), (3., x * x * x)] {
            let y = x.pow(J::from_f64(exponent));
            for (v, e) in [(y.v, expected.v), (y.dv, expected.dv)] {
                assert_eq!((v.val, v.d1, v.d2), (e.val, e.d1, e.d2));
            }
        }
    }
}

#[test]
fn active_sqrt_zero_matches_the_base_scalars_zero_derivative() {
    let x = Jet1::<Dual2<1>>::variable(Dual2::variable(0., 0)).sqrt();
    assert!(x.all_lanes_finite());
    assert!(!x.has_nonzero_derivative_lanes());
}

#[test]
fn active_exponent_zero_preserves_the_log_derivative() {
    type J = Jet1<Dual2<1>>;
    let x = J::constant(Dual2::variable(2., 0));
    let y = x.pow(J::variable(Dual2::from_value(0.)));
    assert_eq!((y.v.val, y.v.d1, y.v.d2), (1., [0.], [[0.]]));
    assert_eq!((y.dv.val, y.dv.d1, y.dv.d2), (2_f64.ln(), [0.5], [[-0.25]]));
}

#[test]
fn nested_tangents_use_fused_primals_and_follow_nan_and_tie_rules() {
    type J = Jet1<f64>;
    let d = 2_f64.powi(-27);
    let x = J::variable(1. + d);
    let a = J::constant(1. - d);
    let y = x.mul_add(a, J::constant(-1.));
    assert_eq!((y.v, y.dv), (-d * d, a.v));
    let huge = J {
        v: 1e308,
        dv: 1e308,
    };
    let finite = huge.mul_add(J::constant(2.), -huge);
    assert_eq!((finite.v, finite.dv), (huge.v, huge.dv));
    let nan = J::constant(f64::NAN);
    for v in [
        nan.max_val(x),
        x.max_val(nan),
        nan.min_val(x),
        x.min_val(nan),
    ] {
        assert_eq!((v.v, v.dv), (x.v, x.dv));
    }
}

fn relative(value: f64, expected: f64) {
    assert!(
        (value / expected - 1.).abs() < 5e-14,
        "{value:e} vs {expected:e}"
    );
}

#[test]
fn scaled_seeds_recover_small_tangents_and_curvature() {
    type D = Dual2<1>;
    type J = Jet1<D>;
    let seed = |x, d| J {
        v: D::variable(x, 0),
        dv: D::from_value(d),
    };
    let one = (-400_f64).exp();
    let w = one * 1e300 * one;
    for dv in [seed(-800., 1e300).exp().dv, seed(-800., 1e300).exp_m1().dv] {
        for v in [dv.val, dv.d1[0], dv.d2[0][0]] {
            relative(v, w);
        }
    }
    for (x, expected) in [(21., 4. * (-42_f64).exp() * 1e300), (400., 4. * w)] {
        let t = seed(x, 1e300).tanh().dv;
        relative(t.val, expected);
        relative(t.d1[0], -2. * expected);
        relative(t.d2[0][0], 4. * expected);
    }
    let phi = w / std::f64::consts::TAU.sqrt();
    let z = seed(40., 1e300);
    let cdf = z.norm_cdf().dv;
    let pdf = z.norm_pdf().dv;
    relative(cdf.val, phi);
    relative(cdf.d1[0], -40. * phi);
    relative(cdf.d2[0][0], 1599. * phi);
    relative(pdf.val, -40. * phi);
    relative(pdf.d1[0], 1599. * phi);
    relative(pdf.d2[0][0], -40. * 1597. * phi);
    let u = seed(30., 1e300);
    let du = (-450_f64).exp() * 1e300 * (-450_f64).exp() * std::f64::consts::FRAC_2_SQRT_PI;
    relative(u.erf().dv.val, du);
    relative(u.erfc().dv.d1[0], 60. * du);
    relative(u.erf().dv.d2[0][0], 3598. * du);
    relative(seed(1e200, 1e200).atan().dv.val, 1e-200);
}

#[test]
fn nested_quotients_and_powers_have_the_same_fourth_derivative_at_every_scale() {
    let c = Jet1::<Jet1<Dual2<1>>>::from_f64;
    let x = Jet1::variable(Jet1::variable(Dual2::variable(2., 0)));
    for scale in [1., 1e-200, 1e200] {
        let b = x * scale;
        // Both expressions are 1/x, whose fourth derivative is 24/x^5.
        relative((c(scale) / b).dv.dv.d2[0][0], 0.75);
        relative((b.powf(-1.) * scale).dv.dv.d2[0][0], 0.75);
        // Differentiating a fixed base to a variable power gives a factor ln(base).
        let variable_exponent = c(scale).pow(x - 1.);
        if scale == 1. {
            assert_eq!(variable_exponent.dv.dv.d2[0][0], 0.);
        } else {
            relative(variable_exponent.dv.dv.d2[0][0] / scale, scale.ln().powi(4));
        }
    }
    let y = x - 2.;
    assert_eq!(y.powf(4.).dv.dv.d2[0][0], 24.);
}

#[test]
fn nested_powers_and_ratios_keep_representable_jet_entries() {
    type D = Dual2<1>;
    type J = Jet1<D>;
    let scaled = |x, d| J {
        v: D::variable(0., 0) * x + x,
        dv: D::from_value(d),
    };
    let x = J {
        v: D::variable(0., 0) * 1e-300 + 1e-300,
        dv: D::from_value(1e280),
    };
    let v = x.powf(2.).dv;
    relative(v.val, 2e-20);
    relative(v.d1[0], 2e-20);
    assert_eq!(v.d2[0][0], 0.);
    let y = scaled(1e-200, 1e280);
    let c = y.powf(3.).dv;
    relative(c.val, 3e-120);
    relative(c.d1[0], 6e-120);
    relative(c.d2[0][0], 6e-120);
    let b = J {
        v: D::variable(0., 0) * 1e300 + 1e300,
        dv: D::from_value(1e300),
    };
    let r = (J::one() / b).dv;
    relative(r.val, -1e-300);
    relative(r.d1[0], 2e-300);
    relative(r.d2[0][0], -6e-300);
}

#[test]
fn active_exponents_at_zero_keep_mixed_directions() {
    type J = Jet1<Dual<1>>;
    let x = J::variable(Dual::variable(0., 0));
    let p = J::variable(Dual::from_value(2.));
    let y = x.pow(p);
    assert_eq!((y.v.val, y.v.d[0], y.dv.val, y.dv.d[0]), (0., 0., 0., 2.));
    let value = J::constant(Dual::variable(0., 0)).pow(J::variable(Dual::from_value(1.)));
    assert_eq!((value.dv.val, value.dv.d[0]), (0., f64::NEG_INFINITY));
    let value = J::variable(Dual::from_value(0.)).pow(J::constant(Dual::variable(1., 0)));
    assert_eq!((value.dv.val, value.dv.d[0]), (1., f64::NEG_INFINITY));
    let value = J::variable(Dual::from_value(-2.)).pow(J::constant(Dual::variable(2., 0)));
    assert_eq!(value.dv.val, -4.);
    assert!(value.dv.d[0].is_nan());
}

#[test]
fn tail_tangent_agrees_over_tape_and_second_order_forward() {
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(40.));
    let c = Jet1::<TapeVar> {
        v: x,
        dv: TapeVar::from_f64(1e300),
    }
    .norm_cdf()
    .dv;
    let (price, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&c, &[x]);
    let phi = (-400_f64).exp() * 1e300 * (-400_f64).exp() / std::f64::consts::TAU.sqrt();
    relative(price, phi);
    relative(grad[0], -40. * phi);
    relative(hess[0][0], 1599. * phi);
}

#[test]
fn tiny_inputs_keep_unscaled_third_derivatives() {
    type J = Jet1<Dual2<1>>;
    let x = J::variable(Dual2::variable(1e-300, 0));
    let y = x.powf(3.).dv;
    assert_eq!(y.val, 0.);
    relative(y.d1[0], 6e-300);
    relative(y.d2[0][0], 6.);
    // The seed is active too. The differentiated value is 3x^3.
    let z = J { v: x.v, dv: x.v }.powf(3.).dv;
    relative(z.d2[0][0], 18e-300);
    let r = J::from_f64(1e-300)
        / J {
            v: Dual2::variable(1e-200, 0),
            dv: Dual2::from_value(1e-200),
        };
    relative(r.dv.val, -1e-100);
    relative(r.dv.d1[0], 2e100);
    relative(r.dv.d2[0][0], -6e300);
    let scope = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1e-300));
    let c = Jet1::<TapeVar>::variable(x).powf(3.).dv;
    let (price, grad, hess) = scope.stop().unwrap().value_grad_and_hessian(&c, &[x]);
    assert_eq!(price, 0.);
    relative(grad[0], 6e-300);
    relative(hess[0][0], 6.);
}

#[test]
fn negative_powers_keep_the_direction_and_third_derivative() {
    type J = Jet1<Dual2<1>>;
    let x = -2_f64.powi(-800);
    let s = 2_f64.powi(700);
    let z = J {
        v: Dual2::variable(x, 0),
        dv: Dual2::from_value(s),
    }
    .powf(3.);
    assert_eq!(z.v.val.to_bits(), (-0.0_f64).to_bits());
    relative(z.dv.val, 3. * 2_f64.powi(-900));
    relative(z.dv.d1[0], 6. * x * s);
    relative(z.dv.d2[0][0], 6. * s);

    // p−1 rounds back to p. Its parity cannot determine the sign of f'.
    let p = 2_f64.powi(54);
    for p in [p, -p] {
        let z = J::variable(Dual2::variable(-1., 0)).powf(p);
        assert_eq!((z.v.val, z.v.d1[0], z.dv.val), (1., -p, -p));
        relative(z.dv.d1[0], p * (p - 1.));
        relative(z.dv.d2[0][0], -p * (p - 1.) * (p - 2.));
    }
}

#[test]
fn proportional_quotients_and_small_spreads_are_distinct() {
    type J = Jet1<Dual2<1>>;
    for scale in [1., 2_f64.powi(900), 2_f64.powi(-900)] {
        let t = Dual2::<1>::variable(scale, 0);
        let x = J { v: t, dv: t };
        assert!(!(x / (x * 49.)).has_nonzero_derivative_lanes());
        let t = Dual2::<1>::variable(1., 0) * scale;
        let x = J { v: t, dv: t };
        let q = x / (x * 49.);
        assert_eq!(q.v.val, 1. / 49.);
        assert!(!q.has_nonzero_derivative_lanes(), "{q:?}");

        // A tangent of zero can itself have a nonzero derivative.
        let z = J {
            v: t,
            dv: Dual2::from_value(scale),
        } / (x * 49.);
        assert_eq!(z.dv.val, 0.);
        relative(z.dv.d1[0], -1. / 49.);
        relative(z.dv.d2[0][0], 2. / 49.);
    }
    // Rounded q·b' is exactly a'. The determinant has a nonzero low part.
    let x = Jet1::<f64> { v: 1.5, dv: 0.15 };
    let y = Jet1::<f64> { v: 10., dv: 1. };
    let q = x / y;
    assert_eq!(q.v, 0.15);
    assert_eq!(q.dv, 0.15_f64.mul_add(10., -1.5) / 100.);
    let dv = f64::from_bits(1 << 40);
    for v in [1., 2., 3., 4.] {
        let x = Jet1::<f64> { v, dv };
        let y = Jet1::<f64> {
            v,
            dv: dv - f64::from_bits(4),
        };
        assert_eq!((x / y).dv, (x.dv - y.dv) / v);
    }
    let (price, grad) = TapeScope::value_and_gradient(&[1.], |s| {
        let a = Jet1::<TapeVar> {
            v: s[0],
            dv: TapeVar::one(),
        };
        let b = Jet1::<TapeVar> { v: s[0], dv: s[0] };
        (a / (b * 49.)).dv
    });
    assert_eq!(price, 0.);
    relative(grad[0], -1. / 49.);
}

#[test]
fn tangents_recover_finite_results_after_intermediate_overflow() {
    type J = Jet1<f64>;
    let m = 1e308;
    let x = J { v: 2., dv: m };
    let y = J { v: 2., dv: -m };
    assert_eq!((x * y).dv, 0.);
    relative(x.pow(y).dv / m, 4. * (1. - 2_f64.ln()));
    let seed = 1e-300;
    let x = Jet1::<Dual2<1>> {
        v: Dual2::variable(800., 0),
        dv: Dual2::from_value(seed),
    };
    let expected = 400_f64.exp() * seed * 400_f64.exp();
    for y in [x.exp(), x.exp_m1()] {
        assert_eq!(y.v.val, f64::INFINITY);
        for d in [y.dv.val, y.dv.d1[0], y.dv.d2[0][0]] {
            relative(d, expected);
        }
    }
}

#[test]
fn derivative_scale_hint_covers_mixed_lanes_and_ignores_the_primal() {
    type J = Jet1<Dual2<2>>;
    let mut x = J::variable(Dual2::variable(1e-300, 1));
    assert!(!x.has_extreme_derivative_lanes());
    x.v.d2[1][0] = 1e-300;
    assert!(x.has_extreme_derivative_lanes());
    x.v.d2[1][0] = -0.;
    x.dv.val = 1e300;
    assert!(x.has_extreme_derivative_lanes());
    x.dv.val = 1.;
    x.dv.d1[0] = 1e-300;
    assert!(x.has_extreme_derivative_lanes());
    assert!(x.all_lanes_finite());
}

#[test]
fn opposing_tangent_scales_keep_both_halves_of_implicit_curvature() {
    type J = Jet1<Dual<1>>;
    // F(x,u,v) = x + c x²/2 + a u + b v has x_uv = -c a b at zero.
    for (a, b) in [(1e300, 1e-300), (1e-300, 1e300)] {
        for c in [1e-36, 1., 1e36] {
            let r = J {
                v: Dual { val: 0., d: [a] },
                dv: Dual::from_value(b),
            };
            let root = ql_ad::try_ift_lift_1d(0., |_| r, J::one(), c).unwrap();
            assert_eq!(root.v.d, [-a]);
            assert_eq!(root.dv.val, -b);
            assert!((root.dv.d[0] / c + 1.).abs() <= 4. * f64::EPSILON);
        }
    }
}
