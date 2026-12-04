use ql_ad::{Dual2 as J, Real, TapeScope, TapeVar};
use ql_math::{MathError, PlackettCopula};

fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= (b.abs() * 4e-12).max(4. * f64::from_bits(1)),
        "{a:e} != {b:e}"
    );
}

#[test]
fn admissible_table_solves_the_quadrant_odds_even_at_a_rounded_limit() {
    for (p, q, t) in [
        (0.23, 0.64, 0.4),
        (0.5, 0.5, 2.5),
        (0.5, 0.5, 1e300),
        (0.25, 0.75, 1e-300),
        (0.25, 0.75, 1.),
    ] {
        let c = PlackettCopula { theta: t };
        let other = PlackettCopula { theta: 1. / t };
        let a = c.cdf(p, q);
        let b = other.cdf(p, 1. - q);
        let cc = other.cdf(1. - p, q);
        let d = c.cdf(1. - p, 1. - q);
        assert!(((a.ln() + d.ln()) - (b.ln() + cc.ln()) - t.ln()).abs() < 2e-12);
        near(a + b, p);
        near(a + cc, q);
        near(a + b + cc + d, 1.);
        assert_eq!(c.conditional_cdf_v_given_u(p, 0.), 0.);
        assert_eq!(c.conditional_cdf_v_given_u(p, 1.), 1.);
        let h = c.conditional_cdf_v_given_u(p, q);
        near(h, (a + t * cc) / ((a + d) + t * (b + cc)));
    }
    let c = PlackettCopula { theta: 1e200 };
    near(c.cdf(1e-200, 1e-200), 3.8196601125010515e-201);
    near(
        c.conditional_cdf_v_given_u(1e-200, 1e-200),
        0.276393202250021,
    );
    near(PlackettCopula { theta: 1e152 }.cdf(1e-200, 1e-200), 1e-248);
    assert_eq!(PlackettCopula { theta: 1e300 }.try_cdf(0.2, 0.7), Ok(0.2));
}

#[test]
fn independence_and_regular_edges_keep_their_one_sided_jets() {
    let (u, v, t) = (
        J::<3>::variable(0.3, 0),
        J::variable(0.6, 1),
        J::variable(1., 2),
    );
    let g = PlackettCopula { theta: t };
    let c = g.try_cdf(u, v).unwrap();
    let h = g.try_conditional_cdf_v_given_u(u, v).unwrap();
    assert_eq!(c.val, u.val * v.val);
    assert_eq!(h.val, v.val);
    assert_eq!(c.d2[0][1], 1.);
    near(c.d1[2], 0.3 * 0.7 * 0.6 * 0.4);
    near(c.d2[0][2], h.d1[2]);
    near(h.d1[2], 0.4 * 0.6 * 0.4);
    near(h.d2[0][2], -0.48);
    near(h.d2[1][2], -0.08);
    near(h.d2[2][2], -0.48 * (0.4 * 0.54 + 0.21 * (-0.2)));
    let g = PlackettCopula {
        theta: J::from_value(2.5),
    };
    let u = J::<1>::variable(0., 0);
    let q = J::from_value(0.5);
    let c = g.try_cdf(u, q).unwrap();
    assert_eq!(c.val, 0.);
    near(c.d1[0], 5. / 7.);
    near(g.conditional_cdf_v_given_u(u, q).val, 5. / 7.);
    near(
        g.conditional_cdf_v_given_u(J::from_value(1.), q).val,
        2. / 7.,
    );
    let c = PlackettCopula { theta: 2.5 };
    assert_eq!(c.cdf(-0.2, 0.4), 0.);
    assert_eq!(c.try_cdf(-0.2, 0.4), Err(MathError::NotBracketed));
    assert!(c.cdf(f64::NAN, 0.4).is_nan());
    assert!(
        PlackettCopula {
            theta: f64::INFINITY
        }
        .try_cdf(0., 0.)
        .is_err()
    );
}

#[test]
fn zero_odds_atom_and_regular_right_theta_expansion() {
    let p = 2.0_f64.powi(-20);
    let q = 1. - p;
    let g = PlackettCopula { theta: 0. };
    for (x, a, h) in [
        (p.next_down(), 0., 0.),
        (p, 0., 1.),
        (p.next_up(), p.next_up() - p, 1.),
    ] {
        assert_eq!(g.cdf(x, q), a);
        assert_eq!(g.conditional_cdf_v_given_u(x, q), h);
    }
    let g = PlackettCopula {
        theta: J::<1>::variable(0., 0),
    };
    let v = J::from_value(q);
    let c = g.try_cdf(J::from_value(p.next_up()), v).unwrap();
    near(c.d1[0], 4503595332403200.);
    near(c.d2[0][0], -1.9156157723300104e53);
    assert_eq!(g.try_cdf(J::from_value(p), v), Err(MathError::Singular));
    assert!(g.cdf(J::from_value(p), v).d1[0].is_nan());
    let g = PlackettCopula {
        theta: J::<1>::zero(),
    };
    let u = J::variable(0.25, 0);
    let v = 1. - u;
    assert_eq!(g.try_cdf(u, v).unwrap().d1, [0.]);
    assert_eq!(g.try_conditional_cdf_v_given_u(u, v).unwrap().d1, [0.]);
    let g = PlackettCopula {
        theta: J::<3>::variable(1e-310, 2),
    };
    let c = g.cdf(J::variable(0.25, 0), J::variable(0.75, 1));
    near(c.val, 4.3301270189221866e-156);
    near(c.d1[0], 0.5);
    near(c.d1[2], 2.1650635094610998e154);
    assert!(c.d2[2][2].is_infinite());
    assert_eq!(
        g.try_cdf(J::variable(0.25, 0), J::variable(0.75, 1)),
        Err(MathError::NonFiniteEvaluation)
    );
}

#[test]
fn extreme_coincident_margins_preserve_tangent_and_cross_risk() {
    // One shock moves both .4 marks; a second moves only v. Curvatures
    // along these directions differ by 300 orders at θ=1e300.
    let u = J::<3>::variable(0.4, 0);
    let v = u + J::variable(0., 1);
    let odds = J::variable(0., 2) * 1e300 + 1e300;
    let g = PlackettCopula { theta: odds };
    let c = g.try_cdf(u, v).unwrap();
    let h = g.try_conditional_cdf_v_given_u(u, v).unwrap();
    near(c.d1[0], 1.);
    near(c.d2[0][0], 2.1262931794992864e-150);
    near(c.d2[0][1], 1.0631465897496432e-150);
    near(c.d2[1][1], -5.103103630798288e149);
    near(c.d1[2], 2.449489742783178e-151);
    near(h.d1[0], 1.0631465897496432e-150);
    near(h.d2[0][0], -1.3289332371870536e-150);
    near(h.d2[1][2], 2.551551815399144e149);
    let g = PlackettCopula {
        theta: J::<1>::from_value(1e-310),
    };
    let u = J::variable(0.25, 0);
    let v = 1. - u;
    near(g.try_cdf(u, v).unwrap().d2[0][0], -3.0792014356779994e-155);
    near(
        g.try_conditional_cdf_v_given_u(u, v).unwrap().d2[0][0],
        6.158402871355999e-155,
    );
}

#[test]
fn exponent_scaled_cash_cells_and_conditional_hessian_on_tape() {
    let guard = TapeScope::guard_with_hessian();
    let z: [TapeVar; 3] = TapeScope::with_active(|g| std::array::from_fn(|_| g.input(0.)));
    let u = 1e-310 + z[0] * 1e-310;
    let v = 1e-310 + z[1] * 1e-310;
    let g = PlackettCopula {
        theta: 1e308 + z[2] * 1e308,
    };
    let c = g.try_cdf(u, v).unwrap();
    let h = g.try_conditional_cdf_v_given_u(u, v).unwrap();
    let tape = guard.stop().unwrap();
    let (a, ds, dd) = tape.value_grad_and_hessian(&c, &z);
    near(a, 9.80486407217e-313);
    near(ds[2], 9.61446023694e-313);
    near(dd[0][2], 9.4286603432e-313);
    let (q, ds, dd) = tape.value_grad_and_hessian(&h, &z);
    near(q, 0.009709662154539892);
    near(ds[0], -0.00018857320686363737);
    near(ds[2], 0.009428660343181898);
    near(dd[0][0], 5.439611736451063e-6);
    near(dd[1][2], 0.009250966359791161);
    near(dd[2][2], -0.0005439611736451079);
    let g = PlackettCopula {
        theta: J::<2>::from_value(1e-310),
    };
    let u = J {
        val: 0.5,
        d1: [0.; 2],
        d2: [[0., 1e-165], [1e-165, 0.]],
    };
    let h = g
        .try_conditional_cdf_v_given_u(u, J::from_value(0.5))
        .unwrap();
    assert_eq!(h.d1, [0., 0.]);
    near(h.d2[0][1], 5e-11);
}
