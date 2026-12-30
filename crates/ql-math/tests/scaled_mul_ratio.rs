use ql_ad::{Dual2, Jet1, Real, ScaledJetCoeff as Wide};
use ql_math::scaled_math::{mul_ratio, scaled_mul_ratio};

#[test]
fn scaled_units_cancel_before_rounding_all_partials() {
    type J = Dual2<3>;
    for e in [-600, 0, 600] {
        let unit = 2f64.powi(e);
        let x = J::variable(2., 0) * unit;
        let y = J::variable(3., 1) * unit;
        let z = J::variable(4., 2);
        let scale = Wide::from_f64(1.).scale_exp2(-2 * i64::from(e));
        let v = scaled_mul_ratio(x, y, z, scale);
        assert_eq!(v.val, 1.5);
        assert_eq!(v.d1, [0.75, 0.5, -0.375]);
        assert_eq!(
            v.d2,
            [
                [0., 0.25, -0.1875],
                [0.25, 0., -0.125],
                [-0.1875, -0.125, 0.1875]
            ]
        );
    }
}

#[test]
fn zero_denominators_and_unrepresentable_products_stay_nonfinite() {
    let one = Wide::from_f64(1.);
    assert_eq!(scaled_mul_ratio(1., 1., 0., one), f64::INFINITY);
    assert!(scaled_mul_ratio(0., 1., 0., one).is_nan());
    assert_eq!(
        scaled_mul_ratio(1., 1., 1., one.scale_exp2(1100)),
        f64::INFINITY
    );
    for (x, n, d) in [
        (0., 1., 1.),
        (1e-300, 1e300, 1e-200),
        (1e300, 1e-300, 1e200),
    ] {
        assert_eq!(scaled_mul_ratio(x, n, d, one), mul_ratio(x, n, d));
    }
}

#[test]
fn nested_ratio_keeps_mixed_derivatives_across_independent_units() {
    type J = Jet1<Jet1<Dual2<1>>>;
    let variable = |v| J::variable(Jet1::variable(Dual2::variable(v, 0)));
    let t = variable(1.);
    for e in [-900, -501, 0, 501, 900] {
        let unit = 2f64.powi(e);
        let y = mul_ratio(J::one(), J::from_f64(unit), t * unit);
        assert_eq!((y.val(), y.v.dv.d2[0][0], y.dv.dv.d2[0][0]), (1., -6., 24.));
        // (t + 1)(t + 2)/t = t + 3 + 2/t.
        let scale = Wide::from_f64(1.).scale_exp2(-2 * i64::from(e));
        let y = scaled_mul_ratio((t + 1.) * unit, (t + 2.) * unit, t, scale);
        assert_eq!(
            (y.val(), y.v.dv.d2[0][0], y.dv.dv.d2[0][0]),
            (6., -12., 48.)
        );
    }

    // At d = 2⁻⁴⁰⁰ the price 2⁻¹⁶⁰⁰/d underflows, but
    // its first four derivatives are representable.
    let d = variable(2f64.powi(-400));
    let y = mul_ratio(
        J::from_f64(2f64.powi(-800)),
        J::from_f64(2f64.powi(-800)),
        d,
    );
    assert_eq!((y.val(), y.v.v.d1[0]), (0., -2f64.powi(-800)));
    assert_eq!(y.v.v.d2[0][0], 2. * 2f64.powi(-400));
    assert_eq!(y.v.dv.d2[0][0], -6.);
    assert_eq!(y.dv.dv.d2[0][0], 24. * 2f64.powi(400));

    // The full expression a²/a has zero curvature at every nonzero a.
    for a in [1e-280, 1e-100, 1e100, 1e280] {
        let x = variable(a);
        let y = mul_ratio(x, x, x);
        assert_eq!(y.val(), a);
        assert_eq!(y.dv.v.val, 1.);
        assert_eq!(y.dv.dv.d2[0][0], 0.);
    }

    // At d = 2⁻⁹⁰⁰ the first nonzero stored derivatives of
    // 2⁻⁵⁴⁰⁰/d are the fourth through sixth.
    let d = Jet1::<_>::variable(Jet1::<_>::variable(variable(2f64.powi(-900))));
    let y = scaled_mul_ratio(
        Real::one(),
        Real::one(),
        d,
        Wide::from_f64(1.).scale_exp2(-5400),
    );
    assert_eq!(y.v.v.dv.dv.d2[0][0], 24. * 2f64.powi(-900));
    assert_eq!(y.v.dv.dv.dv.d2[0][0], -120.);
    assert_eq!(y.dv.dv.dv.dv.d2[0][0], 720. * 2f64.powi(900));
}
