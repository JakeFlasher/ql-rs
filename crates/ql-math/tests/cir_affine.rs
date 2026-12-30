use ql_ad::{Dual, Dual2 as Jet, TapeScope};
use ql_math::{CirRiccatiError, cir_riccati};

fn near(got: f64, want: f64, rel: f64) {
    assert!(
        (got - want).abs() <= rel * want.abs() + 2. * f64::from_bits(1),
        "{got:e} != {want:e}"
    );
}

#[test]
fn laplace_transform_matches_linked_cir_and_composes_on_the_survival_clock() {
    // QuantLib c1894f8, CoxIngersollRoss::discountBond, raw state (not its square).
    for (x, k, theta, s, t, p) in [
        (0.035, 0.65, 0.060, 0.24, 2., 0.9133063502196144),
        (0.035, 0.65, 0.060, 0.24, 5., 0.7756231294637211),
        (0.035, 0.20, 0.010, 0.45, 3., 0.9307212176863797), // weak Feller
        (0., 0.20, 0.010, 0.45, 3., 0.9933068287676742),
    ] {
        let q = cir_riccati(k, s, t).unwrap();
        near((-(x * q.b + k * theta * q.integral)).exp(), p, 1e-15);
    }
    let (a, b, all) = (
        cir_riccati(0.65, 0.24, 1.5).unwrap(),
        cir_riccati(0.65, 0.24, 2.0).unwrap(),
        cir_riccati(0.65, 0.24, 3.5).unwrap(),
    );
    let v = 0.24 * 0.24 * 0.5;
    let u = v * a.b * b.b;
    near(all.b, a.b + a.b_prime * b.b / (1. + u), 8e-16);
    near(all.integral, a.integral + b.integral + u.ln_1p() / v, 2e-15);
    near(all.b_prime, a.b_prime * b.b_prime / (1. + u).powi(2), 8e-16);
}

#[test]
fn independent_time_and_parameter_jets_including_zero_volatility() {
    let v = |k, s, t| {
        cir_riccati(
            Jet::<3>::variable(k, 0),
            Jet::variable(s, 1),
            Jet::variable(t, 2),
        )
        .unwrap()
    };
    // Independently differentiated affine transform, checked by integration of B' and I'=B.
    let z = v(0.65, 0.24, 2.);
    near(z.b.d1[0], -0.8451203856269106, 2e-14);
    near(z.integral.d2[0][1], 0.15811086745149586, 5e-14);
    near(z.b.d2[1][1], -0.6687740889050963, 5e-14);
    near(z.b_prime.d2[1][2], -0.0156615740951342, 5e-14);
    near(z.integral.d1[2], z.b.val, 1e-15);
    near(z.b.d1[2], z.b_prime.val, 1e-15);
    let z = v(0.65, 0., 2.);
    assert_eq!(z.b.d1[1], 0.);
    near(z.b.d2[1][1], -0.7906918885652557, 2e-14);
    near(z.integral.d2[1][1], -0.5085706358383806, 2e-14);
    near(z.b_prime.d2[1][1], -0.7386183011812434, 2e-14);
    // At the origin, no square roots or volatility floors flatten the one-sided jets.
    let z = v(0., 0., 3.);
    assert_eq!([z.b.val, z.integral.val, z.b_prime.val], [3., 4.5, 1.]);
    near(z.b.d2[0][0], 9., 2e-16);
    near(z.b.d2[1][1], -9., 2e-16);
    near(z.integral.d2[1][1], -6.75, 2e-16);
    near(z.b_prime.d2[0][2], -1., 1e-16);
    let z = v(0., 0., 0.);
    assert_eq!(z.b.d1, [0., 0., 1.]);
    assert_eq!(z.integral.d2[2][2], 1.);
    assert_eq!(z.b_prime.d2[0][2], -1.);
}

#[test]
fn nested_time_tangent_obeys_the_riccati_ode_in_every_curvature_lane() {
    use ql_ad::Jet1;
    for (k, s, t) in [
        (0., 0., 0.),
        (0., 0., 3.),
        (0.65, 0.24, 0.05),
        (0.65, 0.24, 1.),
        (0.65, 0., 3.),
        (0.65, 0.24, 3.),
        (0.65, 0.24, 80.),
    ] {
        let k = Jet::<3>::variable(k, 0);
        let s = Jet::variable(s, 1);
        let t = Jet::variable(t, 2);
        let at = cir_riccati(k, s, t).unwrap();
        let q = cir_riccati(
            Jet1::<Jet<3>>::constant(k),
            Jet1::constant(s),
            Jet1::variable(t),
        )
        .unwrap();
        for (lhs, rhs) in [
            (q.integral.dv, at.b),
            (q.b.dv, at.b_prime),
            (q.b_prime.dv, -(k + s * s * at.b) * at.b_prime),
        ] {
            near(lhs.val, rhs.val, 3e-14);
            for i in 0..3 {
                near(lhs.d1[i], rhs.d1[i], 4e-13);
                for j in 0..3 {
                    near(lhs.d2[i][j], rhs.d2[i][j], 4e-12);
                }
            }
        }
    }
}

#[test]
fn nested_riccati_retains_small_curvature_and_underflowed_density_risk() {
    use ql_ad::{Jet1, Real};
    type J = Jet1<Jet<2>>;
    for (k, s, t) in [(1., 1e-50, 1.), (0.5, 0.5, 1e-30)] {
        let k = Jet::variable(k, 0);
        let t = Jet::variable(t, 1);
        let q = cir_riccati(k, Jet::from_value(s), t).unwrap();
        let nested = cir_riccati(J::constant(k), J::from_f64(s), J::variable(t)).unwrap();
        for i in 0..2 {
            near(nested.b_prime.dv.d1[i], q.b_prime.d2[i][1], 5e-14);
            near(nested.b.dv.d2[i][1], q.b_prime.d2[i][1], 5e-14);
        }
    }

    let mut time = J::from_f64(2.);
    time.dv.val = 1e105;
    time.v.d1[0] = 1e105;
    let q = cir_riccati(J::from_f64(400.), J::zero(), time).unwrap();
    assert_eq!(q.b_prime.val(), 0.);
    // d³B/dt³ = k² exp(−kt). Distribute the exponential across all seeds.
    let step = (-800.0_f64 / 3.).exp() * 1e105;
    near(q.b.dv.d2[0][0], 400. * 400. * step.powi(3), 9e-14);

    // At the other extreme the power of the speed can underflow before
    // meeting a duration seed, even with no appreciable discounting.
    let mut time = J::from_f64(1.);
    time.dv.val = 1e130;
    time.v.d1[0] = 1e130;
    let q = cir_riccati(J::from_f64(1e-190), J::zero(), time).unwrap();
    near(q.b.dv.d2[0][0], 1e10, 2e-15);
    near(q.b_prime.dv.d2[0][0], -1e-180, 2e-15);
}

#[test]
fn nested_riccati_parameter_risk_matches_the_deterministic_transform() {
    use ql_ad::{Jet1, Real};
    type J = Jet1<Jet<1>>;
    for t in [0.2, 1., 3., 80.] {
        let k = J::variable(Jet::variable(0.65, 0));
        let q = cir_riccati(k, J::zero(), J::from_f64(t)).unwrap();
        let d = (-k * t).exp();
        let b = (J::one() - d) / k;
        let i = (J::from_f64(t) - b) / k;
        for (got, expected) in [(q.b, b), (q.integral, i), (q.b_prime, d)] {
            assert!(
                (got.dv.d2[0][0] - expected.dv.d2[0][0]).abs()
                    < 5e-12 * (1. + expected.dv.d2[0][0].abs())
            );
        }
    }
}

#[test]
fn log_transform_and_scaled_risk_survive_the_near_and_remote_limits() {
    let tiny = cir_riccati(0.65, 0.24, 1e-9).unwrap();
    near(0.65 * 0.06 * tiny.integral, 1.9499999995775e-20, 5e-16);
    let far = cir_riccati(1e308, 0., 1e308).unwrap();
    near(far.b, 1e-308, 3e-16);
    near(far.integral, 1., 3e-16);
    assert_eq!(far.b_prime, 0.);
    let k = Dual::<1> {
        val: 400.,
        d: [1e300],
    };
    let tail = cir_riccati(k, Dual::from_value(0.), Dual::from_value(2.)).unwrap();
    assert_eq!(tail.b_prime.val, 0.);
    near(tail.b_prime.d[0], -7.335749168355374e-48, 3e-14);
    // At κτ=1 the deterministic κ/time cross vanishes; small σ still moves it.
    let q = cir_riccati(
        Jet::<2>::variable(1., 0),
        Jet::from_value(1e-50),
        Jet::variable(1., 1),
    )
    .unwrap();
    let z = (-1.0_f64).exp();
    // σ² correction e^-1 (Bτ + κ I_κ − B_κ), all zero-vol coefficients.
    near(q.b_prime.d2[0][1], z * (3. - 6. * z) * 1e-100, 4e-15);
    let near_origin = cir_riccati(
        Jet::from_value(0.5),
        Jet::from_value(0.5),
        Jet::<1>::variable(1e-30, 0),
    )
    .unwrap();
    near(near_origin.b_prime.d2[0][0], 0.375e-30, 2e-15);
}

#[test]
fn maturity_carries_its_input_curvature_on_reverse_tape_and_checks_invalid_inputs() {
    let guard = TapeScope::guard_with_hessian();
    let z = TapeScope::with_active(|g| g.input(0.));
    let tau = 2. + z * 0.5 + z * z;
    let m = cir_riccati(z * 0.25 + 0.65, z * -0.03 + 0.24, tau).unwrap();
    let tape = guard.stop().unwrap();
    let (value, g, h) = tape.value_grad_and_hessian(&m.b, &[z]);
    let v = Jet::<1>::variable(0., 0);
    let q = cir_riccati(v * 0.25 + 0.65, v * -0.03 + 0.24, v * 0.5 + v * v + 2.).unwrap();
    near(value, q.b.val, 1e-15);
    near(g[0], q.b.d1[0], 2e-14);
    near(h[0][0], q.b.d2[0][0], 2e-14);
    for args in [
        [0., -0.1, 1.],
        [f64::NAN, 0., 0.],
        [0.2, 0.3, f64::INFINITY],
    ] {
        assert_eq!(
            cir_riccati(args[0], args[1], args[2]),
            Err(CirRiccatiError::InvalidInput)
        );
    }
    assert_eq!(
        cir_riccati(0., 0., 1e200),
        Err(CirRiccatiError::Unrepresentable)
    );

    let guard = TapeScope::guard_with_hessian();
    let z = TapeScope::with_active(|g| g.input(0.));
    let tau_big = z + 1e200;
    let ops_before = TapeScope::with_active(|t| t.ops.len());
    assert_eq!(
        cir_riccati(z, z, tau_big),
        Err(CirRiccatiError::Unrepresentable)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_before);
    let ok = cir_riccati(z + 0.65, z + 0.24, z + 2.0).unwrap();
    let tape = guard.stop().unwrap();
    let (val, _, _) = tape.value_grad_and_hessian(&ok.b, &[z]);
    near(val, cir_riccati(0.65, 0.24, 2.0).unwrap().b, 1e-15);
}
