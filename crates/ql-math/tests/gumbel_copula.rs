use ql_ad::{Dual2 as J, TapeScope, TapeVar};
use ql_math::{GumbelCopula, MathError};

fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= (b.abs() * 4e-12).max(4. * f64::from_bits(1)),
        "{a:e} != {b:e}"
    );
}

#[test]
fn nested_dependence_coefficients_agree_with_the_diagonal() {
    use ql_ad::{Jet1, Real};
    use ql_math::{GalambosCopula, HuslerReissCopula};
    type D = Jet1<J<1>>;
    let t = D::variable(J::variable(2., 0));
    let g = GumbelCopula { theta: t };
    let n = GalambosCopula { theta: t };
    let h = HuslerReissCopula { theta: t };
    near(g.kendall_tau().dv.d2[0][0], 6. / 16.);
    let p = D::from_f64(0.4);
    for (joint, lambda) in [
        (g.cdf(p, p), g.upper_tail_dependence()),
        (n.cdf(p, p), n.upper_tail_dependence()),
        (h.cdf(p, p), h.upper_tail_dependence()),
    ] {
        let implied = D::from_f64(2.) - joint.ln() / p.ln();
        near(lambda.dv.d2[0][0], implied.dv.d2[0][0]);
    }
}

#[test]
fn logistic_cdf_is_max_stable_and_has_exact_margins() {
    let c = GumbelCopula { theta: 10_000. };
    let p = c.try_cdf(0.5, 0.5).unwrap();
    near(p, 0.49997597709384173);
    near(c.cdf(0.25, 0.25), p * p);
    for t in [1., 1.4, 4., 1000.] {
        let c = GumbelCopula { theta: t };
        for (u, v) in [(0.01, 0.02), (0.37, 0.71), (0.81, 0.59)] {
            let f = c.cdf(u, v);
            near(c.cdf(v, u), f);
            assert!(f <= u.min(v));
            near(c.cdf(u * u, v * v), f * f);
            near(c.joint_exceedance(1. - u, 1. - v), (1. - u) - v + f);
        }
        assert_eq!(c.cdf(0., 0.6), 0.);
        assert_eq!(c.cdf(1., 1e-310), 1e-310);
        assert_eq!(c.joint_exceedance(1e-310, 1.), 1e-310);
    }
    let c = GumbelCopula { theta: 0.5 };
    assert_eq!(c.try_cdf(0.8, 0.8), Err(MathError::NotBracketed));
    near(c.cdf(0.8, 0.8), 0.4096);
    assert!(c.try_joint_exceedance(0.5, 0.5).is_err());
}

#[test]
fn independence_is_not_a_zero_parameter_jet() {
    let c = GumbelCopula {
        theta: J::<3>::variable(1., 2),
    };
    let (u, v) = (J::variable(0.3, 0), J::variable(0.7, 1));
    let f = c.try_cdf(u, v).unwrap();
    let h = c.try_conditional_cdf_v_given_u(u, v).unwrap();
    assert_eq!((f.val, h.val), (u.val * v.val, v.val));
    assert_eq!(f.d1[0], v.val);
    assert_eq!(f.d2[0][1], 1.);
    assert_eq!(h.d1[1], 1.);
    near(f.d1[2], 0.1761612916117303);
    near(f.d2[2][2], -0.38475595109724925);
    near(f.d2[0][2], h.d1[2]);
    near(h.d2[0][2], -1.048362377522765);
    near(h.d2[2][2], -0.7876061975759782);
    let coeff = c.upper_tail_dependence();
    assert_eq!(coeff.val, 0.);
    near(coeff.d1[2], 2. * std::f64::consts::LN_2);
    near(coeff.d2[2][2], -3.733494750076184);
    let c = GumbelCopula {
        theta: 1.0_f64.next_up(),
    };
    near(c.upper_tail_dependence(), 3.078191837246647e-16);
    near(c.joint_exceedance(1e-180, 1e-180), 3.078191837246647e-196);
    // The local derivative dχ/dθ is below minsub. A pure input-curvature
    // seed still carries a representable mixed output at complete-dependence scales.
    let c = GumbelCopula {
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
    near(c.kendall_tau().d2[0][1], 1e-300);
}

#[test]
fn supplied_rare_tail_probabilities_need_no_rounded_threshold() {
    let c = GumbelCopula { theta: 1.8 };
    let p = 1e-310;
    let q = 2e-310;
    assert_eq!(1. - p, 1.);
    near(c.try_joint_exceedance(p, q).unwrap(), 6.988777367991e-311);
    let c = GumbelCopula {
        theta: J::<3>::variable(1.8, 2),
    };
    let f = c.joint_exceedance(J::variable(p, 0), J::variable(q, 1));
    near(f.d1[0], 0.48660900753284914);
    near(f.d1[1], 0.10613436463313117);
    near(f.d2[0][2], 0.36057138514689197);
    assert!(f.d2[0][0].is_infinite());
    assert_eq!(
        c.try_joint_exceedance(J::variable(p, 0), J::variable(q, 1)),
        Err(MathError::NonFiniteEvaluation)
    );
    let f = c
        .try_joint_exceedance(J::from_value(p), J::from_value(q))
        .unwrap();
    near(f.d1[2], 3.7699298503133e-311);
    near(f.d2[2][2], -5.871045478932e-311);
    assert_eq!(
        GumbelCopula { theta: 2. }.joint_exceedance(f64::from_bits(1), 1.0_f64.next_down()),
        f64::from_bits(1)
    );
}

#[test]
fn conditional_matches_a_marginal_derivative_and_preserves_a_close_log_gap() {
    let (u, v, t) = (0.3, 0.7, 1.8);
    let c = GumbelCopula {
        theta: J::<1>::from_value(t),
    };
    let a = c.cdf(J::variable(u, 0), J::from_value(v));
    near(a.d1[0], 0.8866878287991391);
    let h = c
        .try_conditional_cdf_v_given_u(J::variable(u, 0), J::from_value(v))
        .unwrap();
    near(h.val, a.d1[0]);
    near(h.d1[0], a.d2[0][0]);
    near(h.d2[0][0], -0.8235848888473082);
    let step = 1e-5;
    let c = GumbelCopula { theta: t };
    let bump = (c.cdf(u + step, v) - c.cdf(u - step, v)) / (2. * step);
    assert!((bump - h.val).abs() < 2e-9);
    let q = 1e-310_f64;
    let c = GumbelCopula { theta: 1e16 };
    near(
        c.conditional_cdf_v_given_u(q, q.next_up()),
        0.6664475322619448,
    );
    near(
        c.conditional_cdf_v_given_u(0.3, 0.3_f64.next_up()),
        0.8230119191571281,
    );
    assert_eq!(c.conditional_cdf_v_given_u(0., 0.4), 1.);
    assert_eq!(
        c.try_conditional_cdf_v_given_u(0., 0.4),
        Err(MathError::NotBracketed)
    );
    let c = GumbelCopula {
        theta: J::<1>::from_value(t),
    };
    assert_eq!(
        c.try_cdf(J::variable(0., 0), J::from_value(0.5)),
        Err(MathError::Singular)
    );
    assert_eq!(
        c.try_cdf(J::from_value(1.), J::variable(0.5, 0))
            .unwrap()
            .d1,
        [1.]
    );
}

#[test]
fn tangent_normal_and_log_parameter_risks_survive_on_a_recorded_tape() {
    let guard = TapeScope::guard_with_hessian();
    let z: [TapeVar; 3] = TapeScope::with_active(|g| std::array::from_fn(|_| g.input(0.)));
    let (u, v) = (0.4 + z[0], 0.4 + z[0] + z[1]);
    let c = GumbelCopula {
        theta: 1e150 + z[2] * 1e150,
    };
    let f = c.try_cdf(u, v).unwrap();
    let h = c.try_conditional_cdf_v_given_u(u, v).unwrap();
    let tape = guard.stop().unwrap();
    let (_, g, hh) = tape.value_grad_and_hessian(&f, &z);
    near(g[0], 1.);
    near(g[2], 2.5404973494871177e-151);
    near(hh[0][0], 1.732867951399863e-150);
    near(hh[0][1], 8.664339756999316e-151);
    near(hh[1][1], -6.820979174608071e149);
    let (_, g, hh) = tape.value_grad_and_hessian(&h, &z);
    near(g[0], 8.664339756999316e-151);
    near(g[1], 6.820979174608071e149);
    near(hh[0][0], -2.166084939249829e-150);
    near(hh[1][2], 6.820979174608071e149);
    let p = 0.36787944117144233;
    let u = J::<2>::variable(p, 0);
    let v = J {
        val: p,
        d1: [-1., 1.],
        d2: [[0.; 2]; 2],
    };
    let h = GumbelCopula {
        theta: J::from_value(4.),
    }
    .conditional_cdf_v_given_u(u, v);
    assert_eq!(h.d2[0][1], 0.); // C_uuv=C_uvv on the diagonal.
}

#[test]
fn corner_boundary_kink_and_hessian_tape_rollback_across_copulas_and_gk15() {
    use ql_ad::Real;
    use ql_math::{
        GalambosCopula, GaussianCopula, HuslerReissCopula, MarshallOlkinCopula, PlackettCopula,
        gauss_kronrod_integrate_report_with_relative_tol,
    };

    let c1 = J::<1>::from_value(1.0);
    let c0 = J::<1>::from_value(0.0);
    let a0 = J::<1>::variable(0.0, 0);
    let a_half = J::<1>::variable(0.5, 0);

    let gauss = GaussianCopula {
        rho: J::from_value(0.5),
    };
    assert_eq!(gauss.try_cdf(c1, a0), Err(MathError::Singular));
    assert!(gauss.cdf(c1, a0).d1[0].is_nan());

    let gumbel = GumbelCopula {
        theta: J::from_value(2.0),
    };
    let galambos = GalambosCopula {
        theta: J::from_value(2.0),
    };
    let hr = HuslerReissCopula {
        theta: J::from_value(2.0),
    };
    let mo = MarshallOlkinCopula {
        a1: J::from_value(0.4),
        a2: J::from_value(0.6),
    };
    let plackett0 = PlackettCopula {
        theta: J::from_value(0.0),
    };

    for (try_kink, cdf_kink, const_corner, active_mid) in [
        (
            gumbel.try_cdf(c1, a0),
            gumbel.cdf(c1, a0),
            gumbel.try_cdf(c1, c0).unwrap(),
            gumbel.try_cdf(c1, a_half).unwrap(),
        ),
        (
            galambos.try_cdf(c1, a0),
            galambos.cdf(c1, a0),
            galambos.try_cdf(c1, c0).unwrap(),
            galambos.try_cdf(c1, a_half).unwrap(),
        ),
        (
            hr.try_cdf(c1, a0),
            hr.cdf(c1, a0),
            hr.try_cdf(c1, c0).unwrap(),
            hr.try_cdf(c1, a_half).unwrap(),
        ),
        (
            mo.try_cdf(c1, a0),
            mo.cdf(c1, a0),
            mo.try_cdf(c1, c0).unwrap(),
            mo.try_cdf(c1, a_half).unwrap(),
        ),
        (
            plackett0.try_cdf(c1, a0),
            plackett0.cdf(c1, a0),
            plackett0.try_cdf(c1, c0).unwrap(),
            plackett0.try_cdf(c1, a_half).unwrap(),
        ),
    ] {
        assert_eq!(try_kink, Err(MathError::Singular));
        assert_eq!(cdf_kink.val, 0.0);
        assert!(cdf_kink.d1[0].is_nan());
        assert_eq!((const_corner.val, const_corner.d1), (0.0, [0.0]));
        assert_eq!((active_mid.val, active_mid.d1), (0.5, [1.0]));
    }
    assert_eq!(
        plackett0.try_conditional_cdf_v_given_u(a0, c1),
        Err(MathError::Singular)
    );
    assert!(plackett0.conditional_cdf_v_given_u(a0, c1).d1[0].is_nan());
    assert_eq!(
        plackett0.try_conditional_cdf_v_given_u(c0, c1).unwrap().val,
        1.0
    );

    // Active Hessian ArenaTape rollback on Err across fallible entry points.
    let guard = TapeScope::guard_with_hessian();
    let z = TapeScope::with_active(|t| t.input(0.0));
    let (u_40, v_40) = (0.4 + z, 0.4 - z);
    let (u_25, v_25, v_75) = (0.25 + z, 0.25 - z, 0.75 + z);
    let ops_before = TapeScope::with_active(|t| t.ops.len());

    assert_eq!(
        GaussianCopula {
            rho: TapeVar::from_f64(1.0)
        }
        .try_cdf(u_40, v_40),
        Err(MathError::Singular)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    assert_eq!(
        MarshallOlkinCopula {
            a1: TapeVar::from_f64(0.5),
            a2: TapeVar::from_f64(0.5),
        }
        .try_cdf(u_25, v_25),
        Err(MathError::Singular)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    assert_eq!(
        PlackettCopula {
            theta: TapeVar::from_f64(0.0)
        }
        .try_cdf(u_25, v_75),
        Err(MathError::Singular)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    assert_eq!(
        GumbelCopula {
            theta: TapeVar::from_f64(2.0)
        }
        .try_cdf(TapeVar::from_f64(1.0), z),
        Err(MathError::Singular)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    assert_eq!(
        GalambosCopula {
            theta: TapeVar::from_f64(2.0)
        }
        .try_cdf(TapeVar::from_f64(1.0), z),
        Err(MathError::Singular)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    assert_eq!(
        HuslerReissCopula {
            theta: TapeVar::from_f64(2.0)
        }
        .try_cdf(TapeVar::from_f64(1.0), z),
        Err(MathError::Singular)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    assert_eq!(
        gauss_kronrod_integrate_report_with_relative_tol(
            |x| (z + x * 20.0).sin(),
            0.0,
            10.0,
            1e-15,
            0.0,
            15,
        ),
        Err(MathError::MaxIterations)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);

    let ok = GumbelCopula {
        theta: TapeVar::from_f64(2.0),
    }
    .try_cdf(0.4 + z, 0.6 + z)
    .unwrap();
    let tape = guard.stop().unwrap();
    let (val, grad, _) = tape.value_grad_and_hessian(&ok, &[z]);
    near(val, GumbelCopula { theta: 2.0 }.cdf(0.4, 0.6));
    assert!(grad[0].is_finite());
}
