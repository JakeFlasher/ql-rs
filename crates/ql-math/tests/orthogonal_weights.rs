use ql_ad::{Dual2, Real, TapeScope};
use ql_math::{
    MathError, gauss_chebyshev, gauss_chebyshev_second_kind, gauss_hermite, gauss_jacobi,
    gauss_laguerre, probabilist_gauss_hermite,
};

fn relative(value: f64, expected: f64, tol: f64) {
    assert!(
        (value / expected - 1.).abs() <= tol,
        "{value:e} vs {expected:e}"
    );
}

#[test]
fn jacobi_preserves_concentrated_probability_and_cash_weights() {
    // Beta integral, with the actual binary inputs at 430 decimal digits.
    for (a, mass) in [
        (1e12, 1.772_453_850_904_851_4e-6),
        (1e20, 1.772_453_850_905_516e-10),
        (1e100, 1.772_453_850_905_516e-50),
        (1e308, 1.772_453_850_905_516e-154),
        (f64::MAX, 1.321_956_475_038_127e-154),
    ] {
        // For two nodes x²=1/(2a+3). Scale before testing higher moments.
        let two = gauss_jacobi(2, a, a).unwrap();
        for (&x, &q) in two.nodes().iter().zip(two.quantlib_weights()) {
            let square = 0.5 / (a + 1.5_f64);
            relative(x.abs(), square.sqrt(), 2e-14);
            relative(q, mass * 0.5 * (-a * (-square).ln_1p()).exp(), 2e-13);
        }
        let rule = gauss_jacobi(24, a, a).unwrap();
        relative(rule.integrate_weighted(|_| 1.), mass, 2e-13);
        relative(
            rule.integrate_weighted(|x| (x * a.sqrt()).powi(2)),
            mass * 0.5 * (a / (a + 1.5)),
            2e-13,
        );
        assert!(rule.nodes().windows(2).all(|p| p[0] < p[1]));
        assert!(rule.quantlib_weights().iter().all(|w| *w > 0.));
    }
    let rule = gauss_jacobi(32, 1e12, 1e12 + 1e6).unwrap();
    let mass = 2.275_874_941_014_654_5e-6;
    relative(rule.integrate_weighted(|_| 1.), mass, 2e-13);
    relative(
        rule.integrate_weighted(|x| x) / mass,
        4.999_997_499_996_25e-7,
        2e-13,
    );
}

#[test]
fn jacobi_endpoint_distances_survive_rounding_to_the_boundary() {
    let edge = (-1_f64).next_up();
    for (a, b, expected) in [(edge, 0., 2. / 1024.), (edge, edge, 2. / 992.)] {
        let rule = gauss_jacobi(32, a, b).unwrap();
        let other = gauss_jacobi(32, b, a).unwrap();
        assert!(rule.nodes().iter().all(|x| (-1. ..=1.).contains(x)));
        relative(rule.quantlib_weights()[31], expected, 5e-13);
        relative(other.quantlib_weights()[0], expected, 5e-13);
        relative(rule.integrate_unweighted(|_| 1.), 2., 5e-12);
    }
    let rule = gauss_jacobi(2, edge, edge).unwrap();
    for &w in rule.quantlib_weights() {
        relative(w, 1., 1e-13);
    }
}

#[test]
fn singular_odd_hermite_keeps_the_central_weighted_atom() {
    for mu in [-0.25, 0.5, 1., 10.] {
        let rule = gauss_hermite(7, mu).unwrap();
        assert_eq!(rule.nodes()[3], 0.);
        assert_eq!(rule.quantlib_weights()[3], 0.);
        assert!(rule.weights()[3] > 0.);
        assert!(rule.integrate_unweighted(|x| (-x * x).exp()) < 2.);
    }
    relative(gauss_hermite(7, 0.5).unwrap().weights()[3], 0.25, 2e-14);
}

#[test]
fn generalized_hermite_and_laguerre_share_the_squared_node_measure() {
    // y=x² on each Hermite half-line, so q_H=q_L/(2√y).
    let h = gauss_hermite(64, 171.).unwrap();
    let l = gauss_laguerre(32, 170.5).unwrap();
    for i in 0..32 {
        let x = h.nodes()[32 + i];
        relative(x * x, l.nodes()[i], 1e-13);
        relative(h.weights()[32 + i] * 2., l.weights()[i], 3e-11);
        relative(
            h.quantlib_weights()[32 + i] * 2. * x,
            l.quantlib_weights()[i],
            3e-11,
        );
    }
    relative(h.quantlib_weights()[63], 0.646_180_851_701_627_8, 5e-12);
}

#[test]
fn individual_weights_can_fit_even_when_the_normalizer_overflows() {
    let laguerre = gauss_laguerre(128, 170.8).unwrap();
    relative(
        laguerre.integrate_weighted(|_| 1e-308),
        4.435_839_495_522_766,
        5e-13,
    );
    assert_eq!(
        gauss_laguerre(1, 170.8),
        Err(MathError::NonFiniteEvaluation)
    );
    assert_eq!(gauss_laguerre(2, 200.), Err(MathError::NonFiniteEvaluation));
}

#[test]
fn scaled_christoffel_weights_retain_remote_cash_and_density() {
    // Independent high-precision Laguerre root and derivative formula.
    let l = gauss_laguerre(512, 170.).unwrap();
    relative(l.weights()[0], 2.749_570_088_356_965e187, 5e-11);
    relative(l.quantlib_weights()[0], 1.409_545_582_337_312_4, 5e-11);
    relative(l.quantlib_weights()[511], 42.804_983_859_538_57, 5e-11);
    let l = gauss_laguerre(512, 0.).unwrap();
    let area = l.integrate_unweighted(|x| (-(x - 1580.).powi(2) / 8000.).exp());
    relative(area, (8000. * std::f64::consts::PI).sqrt(), 2e-10);
    relative(l.quantlib_weights()[511], 40.633_246_747_383_15, 5e-11);
    let h = gauss_hermite(800, 0.).unwrap();
    relative(h.quantlib_weights()[799], 0.473_236_246_297_045, 5e-11);
    assert!(h.quantlib_weights().iter().all(|x| *x > 0.));
}

#[test]
fn underflowed_measure_weights_survive_final_cash_and_ad_scaling() {
    let rule = gauss_laguerre(200, 0.).unwrap();
    // L_200's last weight is about 1.0275e-332. Only this node lies above 760.
    let expected = 1.027_511_966_502_936_5e-32;
    assert_eq!(rule.weights()[199], 0.);
    let p = Dual2::<1>::variable(1., 0);
    let x = rule.integrate_weighted(|z| {
        if z > 760. {
            p * p * 1e300
        } else {
            Dual2::zero()
        }
    });
    for value in [x.val, x.d1[0] * 0.5, x.d2[0][0] * 0.5] {
        relative(value, expected, 5e-12);
    }
    let guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|t| t.input(1.));
    let mut calls = Vec::new();
    let y = rule.integrate_weighted(|z| {
        calls.push(z);
        if z > 760. { p * p * 1e300 } else { p * 0. }
    });
    assert_eq!(calls, rule.nodes());
    let (price, g, h) = guard.stop().unwrap().value_grad_and_hessian(&y, &[p]);
    for value in [price, g[0] * 0.5, h[0][0] * 0.5] {
        relative(value, expected, 5e-12);
    }
    let h = probabilist_gauss_hermite(512).unwrap();
    let far = h.integrate_weighted(|z| if z == h.nodes()[511] { 1e300 } else { 0. });
    relative(
        far,
        4.886_240_777_868_145e-130 / std::f64::consts::PI.sqrt(),
        5e-11,
    );
}

#[test]
fn symmetric_chebyshev_rules_hit_zero_and_mirror_their_weights() {
    for rule in [gauss_chebyshev(127), gauss_chebyshev_second_kind(127)] {
        assert_eq!(rule.nodes()[63], 0.);
        for i in 0..63 {
            assert_eq!(rule.nodes()[i], -rule.nodes()[126 - i]);
            assert_eq!(rule.weights()[i], rule.weights()[126 - i]);
            assert_eq!(rule.quantlib_weights()[i], rule.quantlib_weights()[126 - i]);
        }
    }
}

#[test]
fn one_node_uses_both_unrounded_distances() {
    let edge = (-1_f64).next_up();
    for (a, b) in [(-0.51, edge), (edge, -0.51)] {
        let q = gauss_jacobi(1, a, b).unwrap();
        relative(q.quantlib_weights()[0], 2. / 0.49, 2e-14);
    }
}

#[test]
fn checked_chebyshev_rules_preserve_empty_orders_and_reject_bad_capacities() {
    use ql_math::{try_gauss_chebyshev, try_gauss_chebyshev_second_kind};
    for checked in [try_gauss_chebyshev, try_gauss_chebyshev_second_kind] {
        assert_eq!(checked(usize::MAX), Err(MathError::MaxIterations));
        let rule = checked(0).unwrap();
        assert_eq!(rule.integrate_weighted::<f64, _>(|_| unreachable!()), 0.);
    }
    assert_eq!(try_gauss_chebyshev(4).unwrap(), gauss_chebyshev(4));
    assert_eq!(
        try_gauss_chebyshev_second_kind(4).unwrap(),
        gauss_chebyshev_second_kind(4)
    );
}

#[test]
fn offsetting_cashflows_survive_overflowing_partial_sums() {
    use ql_math::riemann_liouville_integral;
    let rule = gauss_chebyshev(4);
    for (level, seed) in [(0., 1.), (0., 0.), (1., 0.)] {
        let p = Dual2::<1>::variable(seed, 0);
        let y = p + (p - seed) * (p - seed) * 0.5;
        let amount = y * 1.65e308 + level;
        let x = rule.integrate_weighted(|z| amount * z.signum());
        assert_eq!(x.into_parts(), Dual2::zero().into_parts());
        let history = [amount, amount, Dual2::zero(), -amount, -amount];
        assert_eq!(
            riemann_liouville_integral(&history, 1., 0.125)
                .unwrap()
                .into_parts(),
            Dual2::zero().into_parts()
        );
        let guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|tx| tx.input(seed));
        let y = p + (p - seed) * (p - seed) * 0.5;
        let amount = y * 1.65e308 + level;
        let mut calls = Vec::new();
        let value = rule.integrate_weighted(|z| {
            calls.push(z);
            amount * z.signum()
        });
        assert_eq!(calls, rule.nodes());
        let history = [amount, amount, p * 0., -amount, -amount];
        let integral = riemann_liouville_integral(&history, 1., 0.125).unwrap();
        let tape = guard.stop().unwrap();
        for z in [value, integral] {
            let (v, g, h) = tape.value_grad_and_hessian(&z, &[p]);
            assert_eq!((v, g[0], h[0][0]), (0., 0., 0.));
        }
    }
}

#[test]
fn jacobi_preserves_the_small_central_moment_at_a_singular_edge() {
    // Beta distribution shifted to [-1,1].
    let a = 351.;
    let beta = -0.999_999_999;
    let b = 1. + beta;
    let mean = (b - a) / (b + a);
    let variance = 4. * a * b / ((a + b) * (a + b) * (a + b + 1.));
    let rule = gauss_jacobi(32, a - 1., beta).unwrap();
    let mass = rule.integrate_weighted(|_| 1.);
    let central = rule.integrate_weighted(|x| (x - mean).powi(2));
    relative(central / mass, variance, 1e-11);
}

#[test]
fn interval_width_is_applied_before_a_hidden_tangent_underflows() {
    let rule = gauss_jacobi(16, 0., 0.).unwrap();
    let mut y = Dual2::<1>::from_value(1.);
    y.d1[0] = f64::from_bits(1);
    y.d2[0][0] = 1e-320;
    let value = rule.integrate_interval(|_| y, 0., 1e308);
    relative(value.val, 1e308, 2e-14);
    relative(value.d1[0], y.d1[0] * 1e308, 2e-14);
    relative(value.d2[0][0], y.d2[0][0] * 1e308, 2e-14);
    let z = ql_ad::Dual::<1> {
        val: y.val,
        d: y.d1,
    };
    let first = rule.integrate_interval(|_| z, 0., 1e308);
    relative(first.d[0], y.d1[0] * 1e308, 2e-14);
    let nested = ql_ad::Jet1::<Dual2<1>> {
        v: Dual2::from_value(1.),
        dv: y,
    };
    assert_eq!(
        rule.integrate_interval(|_| nested, 0., 1e308)
            .dv
            .into_parts(),
        value.into_parts()
    );
}
