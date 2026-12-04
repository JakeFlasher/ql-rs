use ql_ad::{Dual2 as J, TapeScope, TapeVar};
use ql_math::{HuslerReissCopula, MathError};
fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= (b.abs() * 4e-12).max(4. * f64::from_bits(1)),
        "{a:e} != {b:e}"
    );
}

#[test]
fn quantlib_inverse_scale_max_stability_and_closed_edges() {
    let (u, v) = (0.3, 0.7);
    // The pinned C++ price at θ=3.25 is in its well-conditioned body.
    near(
        HuslerReissCopula { theta: 3.25 }.cdf(u, v),
        0.298_949_073_827_720_57,
    );
    let base = HuslerReissCopula {
        theta: J::<3>::variable(0., 2),
    };
    let du = J::variable(u, 0);
    let dv = J::variable(v, 1);
    let f = base.try_cdf(du, dv).unwrap();
    assert_eq!(f.val, u * v);
    assert_eq!(f.d1, [v, u, 0.]);
    assert_eq!(f.d2[0][1], 1.);
    assert_eq!(
        base.try_conditional_cdf_v_given_u(du, dv).unwrap().d1,
        [0., 1., 0.]
    );
    for t in [0., 0.05, 1., 1.4, 64., 1e150] {
        let c = HuslerReissCopula { theta: t };
        let f = c.cdf(u, v);
        near(c.cdf(v, u), f);
        near(c.cdf(u * u, v * v), f * f);
        near(c.cdf(u, u), u.powf(2. - c.upper_tail_dependence()));
        assert!(f <= u);
        assert_eq!(c.cdf(0., v), 0.);
        assert_eq!(c.cdf(1., v), v);
        assert_eq!(c.joint_exceedance(1., v), v);
        assert_eq!(c.conditional_cdf_v_given_u(u, 0.), 0.);
    }
    let c = HuslerReissCopula { theta: 1.8 };
    assert_eq!(
        c.try_conditional_cdf_v_given_u(0., 0.4),
        Err(MathError::NotBracketed)
    );
    assert_eq!(c.conditional_cdf_v_given_u(0., 0.4), 1.);
    assert_eq!(c.cdf(-0.2, 0.4), 0.);
    assert!(c.try_cdf(-0.2, 0.4).is_err());
    assert!(c.try_cdf(f64::NAN, 0.4).is_err());
    assert!(
        HuslerReissCopula { theta: -1. }
            .try_joint_exceedance(0.2, 0.3)
            .is_err()
    );
}

#[test]
fn joint_upper_tail_keeps_both_the_independent_and_dependent_mass() {
    let c = HuslerReissCopula { theta: 0.05 };
    near(c.upper_tail_dependence(), 5.50724823721259e-89);
    near(
        c.try_joint_exceedance(1e-150, 1e-150).unwrap(),
        5.50724823721259e-239,
    );
    let (p, q) = (1e-310, 2e-310);
    assert_eq!(1. - p, 1.);
    let c = HuslerReissCopula { theta: 1.8 };
    near(c.try_joint_exceedance(p, q).unwrap(), 7.6546110067256e-311);
    let c = HuslerReissCopula {
        theta: J::<3>::variable(1.8, 2),
    };
    let p = J::variable(p, 0);
    let q = J::variable(q, 1);
    let f = c.joint_exceedance(p, q);
    near(f.d1[0], 0.5272173965960565);
    near(f.d1[1], 0.11912185203824417);
    near(f.d1[2], 2.456873342445e-311);
    near(f.d2[0][2], 0.26078462837724553);
    assert!(f.d2[0][0].is_infinite());
    assert_eq!(
        c.try_joint_exceedance(p, q),
        Err(MathError::NonFiniteEvaluation)
    );
    let c = HuslerReissCopula {
        theta: J::<3>::variable(64., 2),
    };
    let f = c
        .try_joint_exceedance(
            J::variable(3.8013697271849623e-218, 0),
            J::variable(3.799514042707698e-218, 1),
        )
        .unwrap();
    near(f.d2[0][2], 1.7478275084539723e-17); // nearly zero at a displaced Gaussian cut
}

#[test]
fn conditional_is_a_probability_even_for_adjacent_unresolved_log_marks() {
    let c = HuslerReissCopula { theta: 1e16 };
    let p = 0.3_f64;
    let q = 1e-310_f64;
    near(
        c.conditional_cdf_v_given_u(p, p.next_up()),
        0.7788883192874412,
    );
    near(
        c.conditional_cdf_v_given_u(q, q.next_up()),
        0.6353589357931593,
    );
    let c = HuslerReissCopula {
        theta: J::<1>::from_value(1.8),
    };
    let (u, v) = (J::variable(0.3, 0), J::from_value(0.7));
    let f = c.try_cdf(u, v).unwrap();
    let h = c.try_conditional_cdf_v_given_u(u, v).unwrap();
    near(h.val, 0.9081567668493237);
    near(h.val, f.d1[0]);
    near(h.d1[0], f.d2[0][0]);
    near(h.d2[0][0], -1.030325245292961);
    let c = HuslerReissCopula { theta: 1.8 };
    let b = 1e-5;
    let fd = (c.cdf(u.val + b, v.val) - c.cdf(u.val - b, v.val)) / (2. * b);
    assert!((fd - h.val).abs() < 2e-9);
}

#[test]
fn co_moving_and_angle_risk_on_a_real_tape() {
    let guard = TapeScope::guard_with_hessian();
    let z: [TapeVar; 3] = TapeScope::with_active(|g| std::array::from_fn(|_| g.input(0.)));
    let (u, v) = (0.4 + z[0], 0.4 + z[0] + z[1]);
    let c = HuslerReissCopula {
        theta: 1e150 + z[2] * 1e150,
    };
    let f = c.try_cdf(u, v).unwrap();
    let h = c.try_conditional_cdf_v_given_u(u, v).unwrap();
    let tape = guard.stop().unwrap();
    let (_, d, dd) = tape.value_grad_and_hessian(&f, &z);
    near(d[0], 1.);
    near(d[2], 2.9243769126765852e-151);
    near(dd[0][0], 1.9947114020071635e-150);
    near(dd[0][1], 9.973557010035817e-151);
    near(dd[1][1], -5.442353972977652e149);
    let (_, d, dd) = tape.value_grad_and_hessian(&h, &z);
    near(d[0], 9.973557010035817e-151);
    near(d[1], 5.442353972977652e149);
    near(dd[0][0], -2.493389252508954e-150);
    near(dd[1][2], 5.442353972977652e149);
}

#[test]
fn extremal_coefficient_is_not_obtained_by_subtracting_a_rounded_unit_cdf() {
    assert_eq!(
        HuslerReissCopula { theta: 1. / 38.49 }.upper_tail_dependence(),
        f64::from_bits(1)
    );
    let c = HuslerReissCopula {
        theta: J::<1> {
            val: 1. / 43.,
            d1: [1e300],
            d2: [[0.]],
        },
    };
    let d = c.upper_tail_dependence();
    assert_eq!(d.val, 0.);
    near(d.d1[0], 4.609230776693909e-99);
    near(d.d2[0][0], 3.660697175158069e206);
    let c = HuslerReissCopula {
        theta: J::<2> {
            val: 1e300,
            d1: [0.; 2],
            d2: [[0., 1e300], [1e300, 0.]],
        },
    };
    near(c.upper_tail_dependence().d2[0][1], 0.7978845608028654e-300);
}
