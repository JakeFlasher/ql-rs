use ql_ad::{Dual2 as J, TapeScope, TapeVar};
use ql_math::{GalambosCopula, MathError};

fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= (b.abs() * 4e-12).max(4. * f64::from_bits(1)),
        "{a:e} != {b:e}"
    );
}

#[test]
fn negative_logistic_exponent_has_exact_limits_and_retains_joint_mass() {
    let (u, v) = (0.31, 0.69);
    near(
        GalambosCopula { theta: 2.4 }.cdf(u, v),
        0.307_105_467_508_653_3,
    ); // compiled QuantLib body control
    for t in [0., 0.005, 1., 2.4, 64., 1e150] {
        let c = GalambosCopula { theta: t };
        let f = c.try_cdf(u, v).unwrap();
        near(f, c.cdf(v, u));
        near(c.cdf(u * u, v * v), f * f);
        near(c.cdf(u, u), u.powf(2. - c.upper_tail_dependence()));
        assert!(f <= u);
        assert_eq!(c.cdf(0., v), 0.);
        assert_eq!(c.cdf(1., u), u);
        assert_eq!(c.joint_exceedance(1., u), u);
    }
    near(
        GalambosCopula { theta: 1000. }.cdf(1e-200, 1e-200),
        7.268061576625447e-201,
    );
    let s = f64::from_bits(1);
    near(GalambosCopula { theta: 1e300 }.cdf(s, s), s);
    let g = GalambosCopula {
        theta: J::<3>::variable(0., 2),
    };
    let c = g.try_cdf(J::variable(u, 0), J::variable(v, 1)).unwrap();
    assert_eq!(c.val, u * v);
    assert_eq!(c.d1, [v, u, 0.]);
    assert_eq!(c.d2[0][1], 1.);
    assert_eq!(
        g.try_conditional_cdf_v_given_u(J::variable(u, 0), J::variable(v, 1))
            .unwrap()
            .d1,
        [0., 1., 0.]
    );
    assert_eq!(GalambosCopula { theta: 1. }.upper_tail_dependence(), 0.5);
}

#[test]
fn the_supplied_survival_and_its_gradient_survive_rounding_both_levels_to_one() {
    let c = GalambosCopula { theta: 0.005 };
    near(c.upper_tail_dependence(), 6.22301527786116e-61);
    near(
        c.try_joint_exceedance(1e-180, 1e-180).unwrap(),
        6.22301527786116e-241,
    );
    let (p, q) = (1e-310, 2e-310);
    assert_eq!(1. - p, 1.);
    let c = GalambosCopula {
        theta: J::<3>::variable(1.8, 2),
    };
    let p = J::variable(p, 0);
    let q = J::variable(q, 1);
    let f = c.joint_exceedance(p, q);
    near(f.val, 8.691411282154e-311);
    near(f.d1[0], 0.6752317329849887);
    near(f.d1[1], 0.09695469761520673);
    near(f.d1[2], 1.4239143811666e-311);
    near(f.d2[0][2], 0.21504401277347887);
    assert!(f.d2[0][0].is_infinite());
    assert_eq!(
        c.try_joint_exceedance(p, q),
        Err(MathError::NonFiniteEvaluation)
    );
    let f = c
        .try_joint_exceedance(J::from_value(p.val), J::from_value(q.val))
        .unwrap();
    near(f.d2[2][2], -1.750952433005e-311);
}

#[test]
fn conditional_risk_respects_close_probability_and_displaced_score_contacts() {
    let p = 1e-310_f64;
    let c = GalambosCopula { theta: 1e16 };
    near(
        c.conditional_cdf_v_given_u(p, p.next_up()),
        0.6664475322619448,
    );
    let c = GalambosCopula {
        theta: J::<2>::from_value(1.),
    };
    let u = 1.0_f64.next_down();
    let h = c
        .try_conditional_cdf_v_given_u(J::variable(u, 0), J::variable(u.next_down(), 1))
        .unwrap();
    near(h.val, 5. / 9.);
    near(h.d2[0][1], -2668799779182517.);
    let c = GalambosCopula {
        theta: J::<1>::variable(0.125, 0),
    };
    let h = c
        .try_conditional_cdf_v_given_u(
            J::from_value(0.6430650570722922),
            J::from_value(0.914718229548887),
        )
        .unwrap();
    near(h.d1[0], 2.3006295585388423e-18);
    let c = GalambosCopula {
        theta: J::<1>::from_value(1.8),
    };
    let f = c.try_cdf(J::variable(0.3, 0), J::from_value(0.7)).unwrap();
    let h = c
        .try_conditional_cdf_v_given_u(J::variable(0.3, 0), J::from_value(0.7))
        .unwrap();
    near(h.val, f.d1[0]);
    near(h.d1[0], f.d2[0][0]);
    near(h.d2[0][0], -1.4144880598829832);
    let c = GalambosCopula { theta: 1.8 };
    let b = 1e-5;
    let fd = (c.cdf(0.3 + b, 0.7) - c.cdf(0.3 - b, 0.7)) / (2. * b);
    assert!((fd - h.val).abs() < 2e-9);
    assert_eq!(c.conditional_cdf_v_given_u(0., 0.4), 1.);
    assert_eq!(
        c.try_conditional_cdf_v_given_u(0., 0.4),
        Err(MathError::NotBracketed)
    );
    assert_eq!(c.cdf(-0.2, 0.4), 0.);
    assert!(c.try_cdf(-0.2, 0.4).is_err());
    assert!(c.try_cdf(f64::NAN, 0.4).is_err());
    assert!(
        GalambosCopula { theta: -1. }
            .try_joint_exceedance(0.2, 0.4)
            .is_err()
    );
}

#[test]
fn common_margin_and_orthogonal_risks_remain_distinct_on_tape() {
    let guard = TapeScope::guard_with_hessian();
    let z: [TapeVar; 3] = TapeScope::with_active(|g| std::array::from_fn(|_| g.input(0.)));
    let (u, v) = (0.4 + z[0], 0.4 + z[0] + z[1]);
    let c = GalambosCopula {
        theta: 1e150 + z[2] * 1e150,
    };
    let f = c.try_cdf(u, v).unwrap();
    let h = c.try_conditional_cdf_v_given_u(u, v).unwrap();
    let tape = guard.stop().unwrap();
    let (_, d, dd) = tape.value_grad_and_hessian(&f, &z);
    near(d[0], 1.);
    near(d[2], 2.5404973494871177e-151);
    near(dd[0][0], 1.732867951399863e-150);
    near(dd[0][1], 8.664339756999316e-151);
    near(dd[1][1], -6.820979174608071e149);
    let (_, d, dd) = tape.value_grad_and_hessian(&h, &z);
    near(d[0], 8.664339756999316e-151);
    near(d[1], 6.820979174608071e149);
    near(dd[0][0], -2.166084939249829e-150);
    near(dd[1][2], 6.820979174608071e149);
}

#[test]
fn tail_dependence_does_not_lose_scaled_risk_when_its_price_rounds_to_zero() {
    let c = GalambosCopula {
        theta: J::<1> {
            val: 0.0008,
            d1: [1e250],
            d2: [[0.]],
        },
    };
    let d = c.upper_tail_dependence();
    assert_eq!(d.val, 0.);
    near(d.d1[0], 5.58664283670454e-121);
    near(d.d2[0][0], 6.036604847685061e135);
    let c = GalambosCopula {
        theta: J::<2> {
            val: 1e300,
            d1: [0.; 2],
            d2: [[0., 1e300], [1e300, 0.]],
        },
    };
    near(
        c.upper_tail_dependence().d2[0][1],
        std::f64::consts::LN_2 / 1e300,
    );
    let c = GalambosCopula {
        theta: J::<1>::variable(std::f64::consts::LN_2 / 2., 0),
    };
    near(c.upper_tail_dependence().d2[0][0], 1.5078708702983887e-16);
}
