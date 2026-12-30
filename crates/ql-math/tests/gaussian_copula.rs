use ql_ad::{Dual2 as J, Real, TapeScope, TapeVar};
use ql_math::{GaussianCopula, MathError, inv_norm_cdf_f64};

fn near(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= (b.abs() * 4e-12).max(4. * f64::from_bits(1)),
        "{a:e} != {b:e}"
    );
}

#[test]
fn nested_plackett_identity_contracts_the_seed_before_rounding_the_density() {
    use ql_ad::Jet1;
    type D = Jet1<J<1>>;
    let r = 0.75_f64;
    let s = (1. - r * r).sqrt();
    let z = -40_f64;
    let v = (s * z).norm_cdf();
    let seed = 1e80_f64;
    let rho = D::variable(J::variable(0., 0)) * seed + r;
    let p = GaussianCopula { rho }
        .try_cdf(D::from_f64(0.5), D::from_f64(v))
        .unwrap();
    let expected = (seed.ln() - z * z * 0.5).exp() / (std::f64::consts::TAU * s);
    assert!((p.dv.val / expected - 1.).abs() < 1e-12);
}

#[test]
fn nested_gaussian_copula_matches_the_quadrant_and_diagonal() {
    use ql_ad::Jet1;
    type D = Jet1<Jet1<J<1>>>;
    let c = D::from_f64;
    let active = |x| D::variable(Jet1::variable(J::variable(x, 0)));
    let tau = std::f64::consts::TAU;
    let p = c(0.5);
    for r in [0.2_f64, 0.975, 1_f64.next_down()] {
        for rho in [r, -r] {
            let s = ((1. - rho) * (1. + rho)).sqrt();
            let joint = GaussianCopula { rho: active(rho) }.try_cdf(p, p).unwrap();
            near(
                joint.dv.v.d2[0][0],
                (1. + 2. * rho * rho) / (tau * s.powi(5)),
            );
            near(
                joint.dv.dv.d2[0][0],
                (9. * rho + 6. * rho.powi(3)) / (tau * s.powi(7)),
            );

            // H(u, u) or H(u, 1−u) = Φ(k Φ⁻¹(u)) and C' = 2H or 2H−1.
            let (u, k) = (active(0.5), (rho.signum() - rho) / s);
            let v = if rho > 0. { u } else { D::one() - u };
            let g = GaussianCopula { rho: c(rho) };
            let h = g.try_conditional_cdf_v_given_u(u, v).unwrap();
            near(h.dv.v.d2[0][0], tau * (k - k.powi(3)));
            near(
                g.try_cdf(u, v).unwrap().dv.dv.d2[0][0],
                2. * h.dv.v.d2[0][0],
            );
        }
    }
}

#[test]
fn nested_opposite_margins_retain_the_binary_probability_gap() {
    use ql_ad::Jet1;
    let z = Jet1::<J<1>>::variable(J::variable(0., 0));
    // 119-digit probit composition. The binary inputs have u+v−1≈2.78e−17.
    let u = z * (-0.0894145771349957) + 0.1;
    let v = z * 0.0894145771349957 + 0.9;
    let rho = z * (-4.380352875261034e-17) - 1_f64.next_down();
    let h = GaussianCopula { rho }
        .try_conditional_cdf_v_given_u(u, v)
        .unwrap();
    near(h.dv.val, 4.36285139755994e-9);
    near(h.dv.d1[0], 6.537554341304847e-9);
    near(h.dv.d2[0][0], 1.7173000407674335e-8);
}

#[test]
fn exact_margins_and_conditional_atoms() {
    let (a, tiny) = (2.0_f64.powi(-20), f64::from_bits(1));
    for r in [-1., -0.8, 0., 0.7, 1.] {
        let c = GaussianCopula { rho: r };
        for p in [tiny, a, 0.3, 1. - a] {
            assert_eq!(c.try_cdf(p, 0.), Ok(0.));
            assert_eq!(c.try_cdf(1., p), Ok(p));
            assert_eq!(
                c.try_conditional_cdf_v_given_u(0., p),
                Err(MathError::NotBracketed)
            );
        }
        if r.abs() < 1. {
            assert_eq!(c.conditional_cdf_v_given_u(0., 0.), 0.);
            let h = c.conditional_cdf_v_given_u(0., a);
            assert_eq!(h, if r == 0. { a } else { f64::from(r > 0.) });
        }
    }
    let c = GaussianCopula { rho: -1. };
    assert_eq!(c.cdf(a.next_up(), 1. - a), a.next_up() - a);
    for (p, h) in [(a.next_down(), 0.), (a, 1.), (a.next_up(), 1.)] {
        assert_eq!(c.conditional_cdf_v_given_u(p, 1. - a), h);
    }
    let c = GaussianCopula { rho: 1. };
    assert_eq!(c.conditional_cdf_v_given_u(a, a), 1.);
    assert_eq!(c.conditional_cdf_v_given_u(a, a.next_down()), 0.);
    assert!(GaussianCopula { rho: 1.1 }.cdf(0., 1.).is_nan());
    assert!(c.cdf(f64::INFINITY, a).is_nan());
    assert!(c.try_cdf(-1., 0.3).is_err());
    assert!(c.try_cdf(f64::NAN, a).is_err());
    near(GaussianCopula { rho: 0. }.cdf(-2., 1e-200), 1e-28);
}

#[test]
fn transverse_boundary_risk_does_not_poison_constant_lanes() {
    let u = J::<3>::variable(0.3, 0);
    let r = J::variable(1., 1);
    let c = GaussianCopula { rho: r }.cdf(u, J::from_value(0.6));
    assert_eq!(c.val, 0.3);
    assert_eq!(c.d1[0], 1.);
    assert!(c.d1[1].is_nan());
    assert_eq!(c.d2[0][0], 0.);
    let c = GaussianCopula {
        rho: J::from_value(1.),
    };
    assert_eq!(c.try_cdf(u, u).unwrap().d1, [1., 0., 0.]);
    let v = J::variable(0.3, 2);
    assert_eq!(c.try_cdf(u, v), Err(MathError::Singular));
    assert_eq!(c.conditional_cdf_v_given_u(u, v).val, 1.);
    let c = GaussianCopula {
        rho: J::variable(0.4, 1),
    }
    .try_cdf(J::from_value(1.), v)
    .unwrap();
    assert_eq!(c.d1, [0., 0., 1.]);
}

#[test]
fn independence_keeps_rho_risk_and_unrepresentable_price_keeps_its_jet() {
    let (u, v, r) = (
        J::<3>::variable(1e-310, 0),
        J::variable(0.45, 1),
        J::variable(0., 2),
    );
    let c = GaussianCopula { rho: r };
    let f = c.try_cdf(u, v).unwrap();
    let h = c.try_conditional_cdf_v_given_u(u, v).unwrap();
    assert_eq!((f.val, h.val), (u.val * v.val, v.val));
    assert_eq!(f.d1[0], v.val);
    assert_eq!(f.d1[1], u.val);
    assert_eq!(f.d2[0][1], 1.);
    near(f.d1[2], 1.491771735327465e-309);
    near(h.d1[2], 14.90722301815906);
    near(h.d2[0][2], -1.0501707340648047e308);
    near(h.d2[2][2], 70.50303189155511);
    let c = GaussianCopula {
        rho: J::<1>::from_value(0.5),
    };
    let h = c
        .try_conditional_cdf_v_given_u(J::from_value(0.5), J::variable(1e-300, 0))
        .unwrap();
    assert_eq!(h.val, 0.);
    near(h.d1[0], 5.230252903792688e-100);
    near(h.d2[0][0], 1.7421501397311913e200);
    let c = GaussianCopula {
        rho: J::<1>::from_value(f64::from_bits(1)),
    };
    let h = c
        .try_conditional_cdf_v_given_u(J::from_value(0.47), J::variable(1e-300, 0))
        .unwrap();
    near(h.d2[0][0], -1.0030804094693333e-26);
    let huge = J::<1> {
        val: 0.4,
        d1: [1e200],
        d2: [[0.]],
    };
    assert_eq!(
        GaussianCopula { rho: J::zero() }.try_cdf(huge, huge),
        Err(MathError::NonFiniteEvaluation)
    );
}

#[test]
fn singular_limit_retains_moving_diagonal_and_antipodal_gap() {
    let r = 1.0_f64.next_down();
    for (a, b, du, dv, r, c, dc, ddc, h, dh, ddh) in [
        (
            0.3,
            0.3,
            1.,
            1.,
            r,
            0.2999999979330706,
            0.9999999968825946,
            1.7097582705286174e-8,
            0.4999999984412973,
            8.548791352643087e-9,
            -1.2893545578107795e-8,
        ),
        (
            1e-310,
            1e-310_f64.next_up(),
            1e-310,
            1e-310,
            r,
            9.999997759467e-311,
            9.999997761043e-311,
            1.577e-320,
            0.49999992314779895,
            -3.499210395844367e-8,
            7.003849036599816e-8,
        ),
        (
            2.0_f64.powi(-20).next_up(),
            1. - 2.0_f64.powi(-20),
            1.,
            -1.,
            -r,
            2.810600378906036e-14,
            2.831462762005901e-8,
            -0.001257364684750718,
            0.5000000153564302,
            -0.001_836_699_494_065_222,
            3120.961117204502,
        ),
    ] {
        let u = J::<1> {
            val: a,
            d1: [du],
            d2: [[0.]],
        };
        let v = J {
            val: b,
            d1: [dv],
            d2: [[0.]],
        };
        let g = GaussianCopula {
            rho: J::from_value(r),
        };
        let f = g.try_cdf(u, v).unwrap();
        let q = g.try_conditional_cdf_v_given_u(u, v).unwrap();
        for (z, w) in [
            (f.val, c),
            (f.d1[0], dc),
            (f.d2[0][0], ddc),
            (q.val, h),
            (q.d1[0], dh),
            (q.d2[0][0], ddh),
        ] {
            near(z, w);
        }
    }
    let p = 0.5_f64.next_down();
    let g = GaussianCopula { rho: -r };
    near(g.cdf(p, p), 2.3715934062988322e-9);
    near(g.conditional_cdf_v_given_u(p, p), 0.4999999925494194);
}

#[test]
fn pulled_back_subnormal_margins_match_a_recorded_hessian() {
    let guard = TapeScope::guard_with_hessian();
    let z: [TapeVar; 3] = TapeScope::with_active(|t| std::array::from_fn(|_| t.input(0.)));
    let p = 1e-310_f64;
    let rho = 1.0_f64.next_down();
    let g = GaussianCopula {
        rho: rho + z[2] * (1. - rho),
    };
    let h = g
        .try_conditional_cdf_v_given_u(p + z[0] * 5.616184e-317, p.next_up() + z[1] * 5.616184e-317)
        .unwrap();
    let tape = guard.stop().unwrap();
    let (val, ds, d2) = tape.value_grad_and_hessian(&h, &z);
    near(val, 0.49999992314779895);
    near(ds[0], -0.3989422666005765);
    near(ds[1], 0.39894226660055687);
    near(ds[2], 7.352175763840825e-8);
    near(d2[0][1], -7.68521957114323e-8);
    near(d2[1][2], 0.1994711333002926);
    near(d2[2][2], 5.4308707381254786e-8);
    let u = J::<2> {
        val: p,
        d1: [0.; 2],
        d2: [[0., 5.3e-318], [5.3e-318, 0.]],
    };
    let f = GaussianCopula {
        rho: J::from_value(rho),
    }
    .try_conditional_cdf_v_given_u(u, J::from_value(p))
    .unwrap();
    assert_eq!(f.d1, [0.; 2]);
    near(f.d2[0][1], -0.03764823445804602);
}

#[test]
fn conditioning_inverts_the_copula_and_recovers_its_marginal_slope() {
    for (p, q, r) in [
        (0.23, 0.76, 0.6),
        (0.81, 0.62, -0.37),
        (0.36, 0.29, 0.995),
        (1e-6, 0.7, -0.59),
    ] {
        let g = GaussianCopula { rho: r };
        let s = ((1. - r) * (1. + r)).sqrt();
        let v = (r * inv_norm_cdf_f64(p) + s * inv_norm_cdf_f64(q)).norm_cdf();
        near(g.conditional_cdf_v_given_u(p, v), q);
        let c = GaussianCopula {
            rho: J::<1>::from_value(r),
        }
        .cdf(J::variable(p, 0), J::from_value(v));
        near(c.d1[0], q);
        near(g.cdf(p, v) + GaussianCopula { rho: -r }.cdf(p, 1. - v), p);
    }
    let (p, v, r) = (0.31, 0.72, 0.42);
    let h = 1e-5;
    let g = GaussianCopula {
        rho: J::<1>::variable(r, 0),
    }
    .conditional_cdf_v_given_u(J::from_value(p), J::from_value(v));
    let fd = (GaussianCopula { rho: r + h }.conditional_cdf_v_given_u(p, v)
        - GaussianCopula { rho: r - h }.conditional_cdf_v_given_u(p, v))
        / (2. * h);
    assert!((g.d1[0] - fd).abs() < 2e-9);
}

#[test]
fn a_shared_reverse_node_stays_on_comonotone_support() {
    let scope = TapeScope::guard_with_hessian();
    let (a, b) = TapeScope::with_active(|t| (t.input(0.35), t.input(0.35)));
    let g = GaussianCopula {
        rho: TapeVar::from_f64(1.),
    };
    let c = g.try_cdf(a, a).expect("one common moving margin");
    let h = g
        .try_conditional_cdf_v_given_u(a, a)
        .expect("included atom");
    // Equal numerical values are not proof that two input coordinates co-move.
    assert!(matches!(g.try_cdf(a, b), Err(MathError::Singular)));
    let tape = scope.stop().unwrap();
    let (v, grad, hess) = tape.value_grad_and_hessian(&c, &[a, b]);
    assert_eq!(v, 0.35);
    assert_eq!(grad, [1., 0.]);
    assert!(hess.iter().flatten().all(|&x| x == 0.));
    let (v, grad, _) = tape.value_grad_and_hessian(&h, &[a, b]);
    assert_eq!(v, 1.);
    assert_eq!(grad, [0., 0.]);
}
