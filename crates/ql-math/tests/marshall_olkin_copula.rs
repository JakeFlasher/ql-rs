use ql_ad::{Dual2 as J, TapeScope, TapeVar};
use ql_math::{MarshallOlkinBranch as Branch, MarshallOlkinCopula, MathError};

fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= (b.abs() * 4e-12).max(4. * f64::from_bits(1)),
        "{a:e} != {b:e}"
    );
}

#[test]
fn conditional_is_a_mixture_not_a_density() {
    let c = MarshallOlkinCopula { a1: 0.5, a2: 0.25 };
    let u = 0.25;
    let a = c.conditional_atom(u).unwrap().unwrap();
    assert_eq!(
        (a.location, a.left, a.right, a.mass),
        (0.0625, 0.0625, 0.125, 0.0625)
    );
    assert_eq!(c.singular_mass(), 0.2);
    assert_eq!(c.conditional_cdf_v_given_u(u, a.location), a.right);
    assert!(c.conditional_cdf_v_given_u(u, a.location.next_down()) < a.right);
    near(c.conditional_cdf_v_given_u(u, a.location.next_up()), 0.125);
    for (p, branch, q) in [
        (0.03125, Branch::Below, 0.03125),
        (a.left, Branch::Atom, a.location),
        (0.08, Branch::Atom, a.location),
        (a.right, Branch::Atom, a.location),
        (0.25, Branch::Above, 0.15749013123685915),
    ] {
        let v = c.conditional_quantile(u, p).unwrap();
        assert_eq!(v.branch, branch);
        assert_eq!(v.value, q);
        assert!(c.conditional_cdf_v_given_u(u, v.value) >= p);
    }
    let c = MarshallOlkinCopula {
        a1: 0.625,
        a2: 0.375,
    };
    assert_eq!(
        c.conditional_atom(0.75_f64.powi(3))
            .unwrap()
            .unwrap()
            .location,
        0.75_f64.powi(5)
    );
    let c = MarshallOlkinCopula { a1: 0.25, a2: 0.6 };
    assert_eq!(
        c.conditional_quantile(0.75_f64.powi(4), 0.03)
            .unwrap()
            .value,
        0.03
    );
    let c = MarshallOlkinCopula { a1: 0.3, a2: 0.9 };
    let a = c.conditional_atom(0.125).unwrap().unwrap();
    assert_eq!(a.location, 0.5_f64.next_up());
    assert!(c.conditional_cdf_v_given_u(0.125, 0.5) < 0.8);
    let v = c.conditional_quantile(0.125, 0.8).unwrap();
    assert_eq!((v.value, v.branch), (a.location, Branch::Atom));
}

#[test]
fn endpoints_and_rare_jump_mass_are_not_silently_removed() {
    use Branch::*;
    for (a, b) in [(0., 0.4), (0.7, 0.)] {
        let c = MarshallOlkinCopula { a1: a, a2: b };
        assert_eq!(c.singular_mass(), 0.);
        assert_eq!(c.conditional_atom(0.6).unwrap(), None);
        let q = c.conditional_quantile(0.6, 0.37).unwrap();
        assert_eq!((q.value, q.branch), (0.37, Independent));
    }
    let c = MarshallOlkinCopula { a1: 1., a2: 1. };
    assert_eq!(c.singular_mass(), 1.);
    assert_eq!(c.conditional_quantile(0.75, 0.).unwrap().value, 0.);
    assert_eq!(c.conditional_quantile(0.75, 1.).unwrap().value, 0.75);
    assert_eq!(c.conditional_cdf_v_given_u(0.75, 0.75_f64.next_down()), 0.);
    assert_eq!(c.conditional_cdf_v_given_u(0.75, 0.75), 1.);
    let c = MarshallOlkinCopula { a1: 0.5, a2: 1. };
    assert_eq!(c.conditional_quantile(0.5625, 1.).unwrap().value, 0.75);
    assert_eq!(c.conditional_quantile(0.5625, 0.5).unwrap().branch, Atom);
    let c = MarshallOlkinCopula { a1: 1., a2: 0.5 };
    assert_eq!(c.conditional_quantile(0.5, 0.0001).unwrap().branch, Atom);
    let u = f64::from_bits(1);
    let c = MarshallOlkinCopula { a1: u, a2: u };
    assert_eq!(c.singular_mass(), u);
    let c = MarshallOlkinCopula {
        a1: 1e-310,
        a2: 0.5,
    };
    let a = c.conditional_atom(0.8).unwrap().unwrap();
    assert_eq!(a.left, a.right);
    near(a.mass, 1e-310);
    assert_eq!(
        c.conditional_quantile(0.8, 0.25).unwrap().value,
        0.25_f64.next_up()
    );
}

#[test]
fn structural_sampler_preserves_genuine_common_origin_and_finite_logs() {
    let c = MarshallOlkinCopula { a1: 0.5, a2: 0.25 };
    let z = c.sample_from_uniforms(0.001, 0.001, 0.5).unwrap();
    near(z.u, 0.25);
    near(z.v, 0.0625);
    assert_eq!(z.common_drives, [true, true]);
    near(z.log_u / 0.04, z.log_v / 0.08);
    let c = MarshallOlkinCopula { a1: 0.5, a2: 0.5 };
    let z = c.sample_from_uniforms(0.75, 0.75, 0.1).unwrap();
    assert_eq!(z.u, z.v);
    assert_eq!(z.common_drives, [false, false]);
    let z = c.sample_from_uniforms(0.9, 0.1, 0.5).unwrap();
    assert_eq!(z.common_drives, [false, true]);
    let t = f64::from_bits(1);
    let z = c.sample_from_uniforms(t, t, t).unwrap();
    assert_eq!(z.u, 0.);
    near(z.log_u, 2. * t.ln());
    assert_eq!(z.common_drives, [true, true]);
    assert!(c.sample_from_uniforms(0., 0.4, 0.7).is_err());
}

#[test]
fn singular_risk_preserves_tangents_and_true_smooth_branch_sensitivities() {
    let p = J::<3>::variable(0.25, 0);
    let q = J::variable(0.0625, 1);
    let c = MarshallOlkinCopula {
        a1: J::from_value(0.5),
        a2: J::from_value(0.25),
    };
    assert_eq!(c.try_cdf(p, q), Err(MathError::Singular));
    let h = c.conditional_cdf_v_given_u(p, q);
    assert_eq!(h.val, 0.125);
    assert!(h.d1[0].is_nan());
    assert_eq!(h.d1[2], 0.);
    assert_eq!(c.try_cdf(p, p * p).unwrap().d1[2], 0.);
    // Both computed powers would round to one, but only b is the active branch.
    let c = MarshallOlkinCopula {
        a1: J::<2>::variable(1e-200, 0),
        a2: J::variable(1e-200, 1),
    };
    let v = c.try_cdf(J::from_value(0.3), J::from_value(0.4)).unwrap();
    assert_eq!(v.d1[0], 0.);
    near(v.d1[1], 0.1099548878248986);
    let g = TapeScope::guard_with_hessian();
    let z: [TapeVar; 2] = TapeScope::with_active(|g| [g.input(0.), g.input(0.)]);
    let c = MarshallOlkinCopula {
        a1: 1e-310 + z[0] * 1e-310,
        a2: 1e-310 + z[1] * 1e-310,
    };
    let o = c.try_singular_mass().unwrap();
    let tape = g.stop().unwrap();
    let (v, d, h) = tape.value_grad_and_hessian(&o, &z);
    near(v, 5e-311);
    near(d[0], 2.5e-311);
    near(h[0][0], -2.5e-311);
    near(h[0][1], 2.5e-311);
}

#[test]
fn survival_marks_price_the_right_two_default_and_tie_events() {
    let c = MarshallOlkinCopula { a1: 0.5, a2: 0.25 };
    let (p, q) = (-(-0.2_f64).exp_m1(), -(-0.4_f64).exp_m1());
    let both = c.try_joint_exceedance(p, q).unwrap();
    near(both, 0.11747986059901228);
    near(c.cdf(1. - p, 1. - q), (-0.5_f64).exp());
    assert!((c.cdf(p, q) - both).abs() > 0.03);
    near(
        c.singular_mass() * (-(-0.5_f64).exp_m1()),
        0.078_693_868_057_473_3,
    );
    near(0.09 * (p - both) + 0.2 * both, 0.02923701688887299);
    near(c.joint_exceedance(1e-310, 2e-310), 5e-311);
    let invalid = MarshallOlkinCopula { a1: 2., a2: 2. };
    assert_eq!(invalid.try_cdf(0.8, 0.8), Err(MathError::NotBracketed));
    near(invalid.cdf(0.8, 0.8), 1.);
    assert!(invalid.conditional_quantile(0.6, 0.5).is_err());
    assert!(c.conditional_atom(1.).is_err());
    assert!(c.try_conditional_cdf_v_given_u(0., 0.5).is_err());
}
