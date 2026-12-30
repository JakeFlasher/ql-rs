use nalgebra::DMatrix;
use ql_math::{
    MvnExpmAaaError, MvnQmcConfig, aaa_rational_approximation, expm_frechet1, expm_pade13,
    mvn_rectangle_cdf, mvt_rectangle_cdf, norm_cdf, student_t_cdf,
};

#[test]
fn cauchy_common_threshold_risk_survives_nearly_perfect_dependence() {
    use ql_ad::{Dual2, Jet1, Real};
    use ql_math::bivariate_student_t_cdf;
    let c = Jet1::<Jet1<Dual2<1>>>::from_f64;
    let pi = std::f64::consts::PI;
    for r in [1_f64.next_down(), 0.999999, 0.99] {
        let w = ((1. - r) / (1. + r)).sqrt();
        let zero = Jet1::variable(Jet1::variable(Dual2::variable(0., 0)));
        for sign in [1., -1.] {
            let p = bivariate_student_t_cdf(zero, zero * sign, c(sign * r), 1.).unwrap();
            let ordinary =
                bivariate_student_t_cdf(zero.v.v, zero.v.v * sign, c(sign * r).v.v, 1.).unwrap();
            let inverse = sign * pi / w;
            assert!((ordinary.d2[0][0] * inverse - 1.).abs() < 5e-12);
            assert!((p.dv.dv.d2[0][0] * inverse + 9. + 3. * w * w).abs() < 2e-10);
        }
        // Differentiate along (h,−h). The conditional CDF has two
        // degrees of freedom, with 2 T₂(z) − 1 = z / sqrt(2+z²).
        let h = zero + 2.1;
        let value = bivariate_student_t_cdf(h, -h, c(-r), 1.).unwrap();
        let x = h.val();
        let exact = -w * x / (pi * (1. + x * x) * (1. + (1. + w * w) * x * x).sqrt());
        assert!((value.dv.val() / exact - 1.).abs() < 5e-12);
    }
}

#[test]
fn student_orthants_keep_the_mixed_density_and_correlation_derivatives() {
    use ql_ad::{Dual2, Jet1, Real};
    use ql_math::bivariate_student_t_cdf;
    type J = Jet1<Dual2<2>>;
    let c = J::from_f64;
    let tau = std::f64::consts::TAU;
    for nu in [0.2, 1., 5., 100.] {
        for r in [-0.85_f64, 0., 0.6, 0.9999] {
            let s2 = (1. - r) * (1. + r);
            let rho = J::variable(Dual2::variable(r, 0));
            let corner = bivariate_student_t_cdf(c(0.), c(0.), rho, nu).unwrap();
            let third = (1. + 2. * r * r) / (tau * s2.powf(2.5));
            assert!((corner.dv.d2[0][0] / third - 1.).abs() < 5e-12);
            let (x, y) = (0.3, -0.2);
            let a = J::constant(Dual2::variable(x, 0));
            let b = J::constant(Dual2::variable(y, 1));
            let p = bivariate_student_t_cdf(a, b, J::variable(Dual2::from_value(r)), nu).unwrap();
            // Differentiate the bivariate t density in correlation.
            let q = x * x + (y - r * x).powi(2) / s2;
            let pdf = (1. + q / nu).powf(-0.5 * (nu + 2.)) / (tau * s2.sqrt());
            let mixed = (x - r * y) * (y - r * x) / s2;
            let exact = pdf * (r + (nu + 2.) / (nu + q) * mixed) / s2;
            assert!(
                (p.dv.d2[0][1] / exact - 1.).abs() < 5e-10,
                "{p:?} vs {exact}"
            );
        }
    }
}

#[test]
fn normal_rectangle_and_student_t_domain_guards() {
    let corr = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
    let p = mvn_rectangle_cdf(&[-1.0, -1.0], &[1.0, 1.0], &corr, &MvnQmcConfig::default()).unwrap();
    assert!((p - 0.4660649).abs() < 1e-6);
    assert!((student_t_cdf(0.0, 5.0).unwrap() - 0.5).abs() < 1e-8);
    assert!(matches!(
        student_t_cdf(0.0, 0.0),
        Err(MvnExpmAaaError::NonFiniteInput)
    ));
    let t = mvt_rectangle_cdf(
        &[-1.0, -1.0],
        &[1.0, 1.0],
        &corr,
        7.0,
        &MvnQmcConfig::with_samples(2048),
    )
    .unwrap();
    assert!(t.is_finite() && (0.0..=1.0).contains(&t));
}

#[test]
fn expm_frechet_and_aaa_reproduce_scalar_values() {
    let a = DMatrix::from_row_slice(1, 1, &[1.0]);
    let e = expm_pade13(&a).unwrap();
    assert!((e[(0, 0)] - std::f64::consts::E).abs() < 1e-12);
    let (_, l) = expm_frechet1(&a, &DMatrix::from_element(1, 1, 1.0)).unwrap();
    assert!((l[(0, 0)] - std::f64::consts::E).abs() < 1e-8);
    let z = [-1.0, 0.0, 1.0];
    let f = [1.0, 0.0, 1.0];
    let r = aaa_rational_approximation(&z, &f, 1e-12, 2).unwrap();
    assert!((r.eval_f64(0.0)).abs() < 1e-12);
}

#[test]
fn expm_dense_rank_one_uses_the_matrix_norm() {
    // J = 11ᵀ satisfies J² = nJ. Entries of 4J are small, but its eigenvalue is 20.
    let j = DMatrix::from_element(5, 5, 1.);
    let a = &j * 4.;
    let exp = 20_f64.exp();
    let value = expm_pade13(&a).unwrap();
    let (_, first) = expm_frechet1(&a, &j).unwrap();
    let (_, second) = ql_math::expm_frechet2(&a, &j, &j).unwrap();
    for i in 0..5 {
        for k in 0..5 {
            let exact = f64::from(i == k) + (exp - 1.) / 5.;
            assert!((value[(i, k)] / exact - 1.).abs() < 5e-14, "{value}");
            assert!((first[(i, k)] / exp - 1.).abs() < 5e-14);
            assert!((second[(i, k)] / (5. * exp) - 1.).abs() < 5e-14);
        }
    }
}

#[test]
fn expm_lifts_the_pade_denominator_through_outer_tangents() {
    use ql_ad::{Dual2, Jet1, TapeScope};
    type J = Jet1<Jet1<Dual2<1>>>;
    // Off-diagonal value of exp(t J₂) is expm1(2t) / 2.
    for t in [0., 0.4, 6.] {
        let x: J = Jet1::variable(Jet1::variable(Dual2::variable(t, 0)));
        let v = ql_math::expm_real(&DMatrix::from_element(2, 2, x)).unwrap()[(0, 1)];
        let exp = (2. * t).exp();
        assert!((v.v.v.d1[0] / exp - 1.).abs() < 1e-13);
        assert!((v.v.v.d2[0][0] / exp - 2.).abs() < 1e-13);
        assert!((v.dv.v.d2[0][0] / exp - 4.).abs() < 1e-13, "{v:?}");
        assert!((v.dv.dv.d2[0][0] / exp - 8.).abs() < 1e-12, "{v:?}");
        let guard = TapeScope::guard_with_hessian();
        let seed = TapeScope::with_active(|tape| tape.input(t));
        let out = ql_math::expm_real(&DMatrix::from_element(2, 2, seed)).unwrap()[(0, 1)];
        let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&out, &[seed]);
        assert!((g[0] / exp - 1.).abs() < 1e-13);
        assert!((h[0][0] / exp - 2.).abs() < 1e-13);
    }
}

#[test]
fn expm_preserves_slow_modes_and_balances_nonnormal_entries() {
    for h in [1e10, 1e120, 1e308] {
        let a = DMatrix::from_row_slice(2, 2, &[-h, h, 0., 1.]);
        let x = expm_pade13(&a).unwrap();
        let target = std::f64::consts::E;
        assert_eq!(x[(0, 0)], 0.);
        assert!((x[(1, 1)] - target).abs() < 1e-14, "{x}");
        assert!((x[(0, 1)] - target * (h / (1. + h))).abs() < 2e-13, "{x}");
        // This matrix squares to I despite its unbalanced entries.
        let a = DMatrix::from_row_slice(2, 2, &[0., h, 1. / h, 0.]);
        let x = expm_pade13(&a).unwrap();
        assert!((x[(0, 0)] - 1.0_f64.cosh()).abs() < 2e-14, "{x}");
        assert!((x[(1, 1)] - 1.0_f64.cosh()).abs() < 2e-14, "{x}");
        assert!((x[(0, 1)] / h - 1.0_f64.sinh()).abs() < 2e-14, "{x}");
        assert!((x[(1, 0)] * h - 1.0_f64.sinh()).abs() < 2e-14, "{x}");
    }
}

#[test]
fn expm_jordan_entry_can_survive_a_vanishing_diagonal() {
    use ql_ad::Dual2;
    let mut a = DMatrix::from_element(3, 3, Dual2::from_value(0.));
    a[(0, 0)] = Dual2::<1>::variable(-800., 0);
    a[(1, 1)] = a[(0, 0)];
    a[(0, 1)] = Dual2::from_value(1e300);
    // The off-diagonal entry and both derivatives are h exp(t).
    let exact = 1e300 * (-400_f64).exp() * (-400_f64).exp();
    let x = ql_math::expm_real(&a).unwrap()[(0, 1)];
    for v in [x.val, x.d1[0], x.d2[0][0]] {
        assert!((v / exact - 1.).abs() < 1e-12, "{x:?}");
    }
}

#[test]
fn expm_stiff_generator_keeps_unit_mass_and_unconstrained_risk() {
    // The nonzero mode decays like exp(−2h), even if 2h overflows.
    // Adding tI multiplies the transition matrix by exp(t).
    for h in [1e16, 1e308] {
        let a = DMatrix::from_row_slice(2, 2, &[-h, h, h, -h]);
        let e = DMatrix::identity(2, 2);
        let x = expm_pade13(&a).unwrap();
        let (_, dx) = expm_frechet1(&a, &e).unwrap();
        let (_, ddx) = ql_math::expm_frechet2(&a, &e, &e).unwrap();
        for m in [x, dx, ddx] {
            assert!(m.iter().all(|v| (v - 0.5).abs() < 2e-13), "{m}");
        }
    }
}

#[test]
fn stiff_generator_rate_risk_keeps_stationary_mass() {
    use ql_ad::{Dual2, Jet1, Real, TapeScope};
    use ql_math::{expm_frechet2, expm_real};
    // The first jump rate is h*x, the other h. At x=1 the transient
    // exp(−h(1+x)) is negligible. The second column tends to x/(1+x).
    fn chain<T: Real + 'static>(x: T, h: f64) -> DMatrix<T> {
        let a = x * h;
        let b = T::from_f64(h);
        DMatrix::from_row_slice(2, 2, &[-a, a, b, -b])
    }
    for h in [1e16, 1e50, 1e300] {
        let a = chain(1., h);
        let direction = DMatrix::from_row_slice(2, 2, &[-h, h, 0., 0.]);
        let (_, slope) = expm_frechet1(&a, &direction).unwrap();
        let (_, curvature) = expm_frechet2(&a, &direction, &direction).unwrap();
        // A simultaneous unconstrained shift tI multiplies the response by exp(t).
        let (_, cross) = expm_frechet2(&a, &direction, &DMatrix::identity(2, 2)).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                let d = if j == 0 { -0.25 } else { 0.25 };
                assert!((slope[(i, j)] - d).abs() < 2e-13, "{slope}");
                assert!((curvature[(i, j)] + d).abs() < 2e-13, "{curvature}");
                assert!((cross[(i, j)] - d).abs() < 2e-13, "{cross}");
            }
        }
        let x = Jet1::<Dual2<1>>::variable(Dual2::variable(1., 0));
        let p = expm_real(&chain(x, h)).unwrap()[(0, 1)];
        assert!((p.dv.d2[0][0] - 0.375).abs() < 2e-12, "{p:?}");
    }
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|g| g.input(1.));
    let p = expm_real(&chain(x, 1e16)).unwrap()[(0, 1)];
    let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&p, &[x]);
    assert!((g[0] - 0.25).abs() < 2e-13);
    assert!((h[0][0] + 0.25).abs() < 2e-13);
}

#[test]
fn closed_transition_block_keeps_mass_and_live_zero_edges() {
    use ql_math::expm_frechet2;
    for h in [1e16, 1e100, 1e308] {
        // The third row is killed at unit rate. The first two states
        // form a closed conservative block only at the primal.
        let mut a = DMatrix::from_row_slice(3, 3, &[-h, h, 0., h, -h, 0., 0., 0., -1.]);
        let out = DMatrix::from_row_slice(3, 3, &[0., 0., 1., 0., 0., 1., 0., 0., 0.]);
        let mut back = DMatrix::zeros(3, 3);
        back[(2, 0)] = 1.;
        let p = expm_pade13(&a).unwrap();
        let (_, first) = expm_frechet1(&a, &out).unwrap();
        let (_, mixed) = expm_frechet2(&a, &out, &back).unwrap();
        let e = (-1_f64).exp();
        for i in 0..2 {
            assert!((p[(i, 0)] - 0.5).abs() < 2e-13, "{p}");
            assert!((p[(i, 1)] - 0.5).abs() < 2e-13);
            // Integrate exp(−s) for one exit and (1−s)exp(−s)
            // for total mass that exits then returns.
            assert!((first[(i, 2)] - (1. - e)).abs() < 2e-13, "{first}");
            assert!((mixed[(i, 0)] + mixed[(i, 1)] - e).abs() < 2e-13, "{mixed}");
        }
        a[(2, 0)] = 0.5;
        let (_, returned) = expm_frechet1(&a, &out).unwrap();
        assert!((returned[(0, 0)] + returned[(0, 1)] - 0.5 * e).abs() < 2e-13);
    }
}

#[test]
fn expm_noncommuting_frechet_directions_keep_their_units() {
    use ql_ad::Dual;
    let d = std::f64::consts::LN_2;
    let a = DMatrix::from_row_slice(2, 2, &[0., 0., 0., d]);
    // The two orderings contribute exp[0,d,0] and exp[d,0,d] on different diagonals.
    for h in [1e-300, 1., 1e300] {
        let e = DMatrix::from_row_slice(2, 2, &[0., h, 0., 0.]);
        let f = DMatrix::from_row_slice(2, 2, &[0., 0., 1. / h, 0.]);
        let (_, dx) = expm_frechet1(&a, &e).unwrap();
        let (_, ddx) = ql_math::expm_frechet2(&a, &e, &f).unwrap();
        assert!((dx[(0, 1)] / h - 1. / d).abs() < 1e-14);
        assert!((ddx[(0, 0)] - (1. - d) / (d * d)).abs() < 1e-14);
        assert!((ddx[(1, 1)] - (2. * d - 1.) / (d * d)).abs() < 1e-14);
    }
    let seed = Dual {
        val: f64::from_bits(1),
        d: [1.],
    };
    let mut tiny = DMatrix::from_element(2, 2, Dual::from_value(0.));
    tiny[(0, 1)] = seed;
    let value = ql_math::expm_real(&tiny).unwrap()[(0, 1)];
    assert_eq!(value.into_parts(), seed.into_parts());
    let e = DMatrix::from_row_slice(2, 2, &[0., 1e308, 0., 0.]);
    let (_, dx) = expm_frechet1(&(-DMatrix::identity(2, 2)), &e).unwrap();
    assert!((dx[(0, 1)] / 1e308 - (-1_f64).exp()).abs() < 1e-14);
}

#[test]
fn frechet_directions_keep_independent_units_through_balance_and_squaring() {
    use ql_math::expm_frechet2;
    let h = 1e300;
    let a = DMatrix::from_row_slice(2, 2, &[-h, h, h, -h]);
    let small = DMatrix::identity(2, 2) * 1e-300;
    let large = DMatrix::identity(2, 2) * 1e300;
    let (_, d) = expm_frechet1(&a, &small).unwrap();
    assert!(d.iter().all(|&x| (x * 1e300 - 0.5).abs() < 2e-13), "{d}");
    // exp(A+t αI+u I/α) has the same mixed derivative for every α.
    for (x, y) in [(&small, &large), (&large, &small)] {
        let (_, v) = expm_frechet2(&a, x, y).unwrap();
        assert!(v.iter().all(|&x| (x - 0.5).abs() < 2e-13), "{v}");
    }
    // A=h e₀₁. Only the degree-two and degree-three terms survive
    // mixed differentiation in directions e₀₁ and e₁₀.
    let a = DMatrix::from_row_slice(2, 2, &[0., h, 0., 0.]);
    let e = DMatrix::from_row_slice(2, 2, &[0., 1., 0., 0.]);
    let f = e.transpose();
    let (_, v) = expm_frechet2(&a, &e, &f).unwrap();
    assert!((v[(0, 0)] - 0.5).abs() < 2e-13);
    assert!((v[(1, 1)] - 0.5).abs() < 2e-13);
    assert!((v[(0, 1)] / h - 1. / 3.).abs() < 2e-13);
    assert_eq!(v[(1, 0)], 0.);

    // Scaling both large directions down would erase a representable
    // derivative of an exponential whose primal underflows.
    let a = DMatrix::from_element(1, 1, -800.);
    let e = DMatrix::from_element(1, 1, 1e300);
    let x = (-400_f64).exp() * 1e300;
    let (_, v) = expm_frechet2(&a, &e, &e).unwrap();
    assert!((v[(0, 0)] / (x * x) - 1.).abs() < 2e-13);
    let a = DMatrix::from_element(1, 1, 700.);
    let zero = DMatrix::zeros(1, 1);
    let (_, v) = expm_frechet2(&a, &e, &zero).unwrap();
    assert_eq!(v, zero);
}

#[test]
fn frechet_mixed_terms_survive_opposite_changes_of_units_and_decay() {
    use ql_math::expm_frechet2;
    // For N = h e₀₁ + (t/h + u) e₁₀, N² = (t + hu)I.
    // The t*u terms in exp(N) come from N³/6, N⁴/24 and N⁵/120.
    let h = 1e-300;
    let a = DMatrix::from_row_slice(2, 2, &[0., h, 0., 0.]);
    let e = DMatrix::from_row_slice(2, 2, &[0., 0., 1., 0.]);
    let (_, v) = expm_frechet2(&a, &e, &(&e / h)).unwrap();
    assert!((v[(1, 0)] - 1. / 3.).abs() < 2e-13);
    for i in 0..2 {
        assert!((v[(i, i)] / h - 1. / 12.).abs() < 2e-13, "{v}");
    }
    // A diagonal scalar block commutes with both directions. The
    // mixed response is exp(−800)(EF+FE)/2 on that block.
    let mut a = DMatrix::zeros(3, 3);
    a[(0, 0)] = -800.;
    a[(1, 1)] = -800.;
    let mut e = DMatrix::zeros(3, 3);
    e[(0, 1)] = 1e300;
    let (p, v) = expm_frechet2(&a, &e, &e.transpose()).unwrap();
    let x = (-400_f64).exp() * 1e300;
    for i in 0..2 {
        assert!((v[(i, i)] / (x * x) - 0.5).abs() < 2e-13);
    }
    assert_eq!(p[(2, 2)], 1.);
    assert_eq!(v[(2, 2)], 0.);
}

#[test]
fn scaled_generators_preserve_direct_and_nested_forward_seeds() {
    use ql_ad::{Dual2, Jet1, Real};
    use ql_math::expm_real;
    let h = 1e300;
    let a = DMatrix::from_row_slice(2, 2, &[-h, h, h, -h]);
    // The second column tends to exp(z) x / (1+x) when the first
    // jump rate is h*x and z is a common shift of the diagonal.
    let mut m = a.map(Dual2::<2>::from_value);
    for i in 0..2 {
        m[(i, i)].d1[0] = 1e-300;
        m[(i, i)].d2[0][0] = 1e300;
    }
    m[(0, 0)].d1[1] = -h;
    m[(0, 1)].d1[1] = h;
    let x = expm_real(&m).unwrap()[(0, 1)];
    assert!((x.d1[0] * h - 0.5).abs() < 2e-13);
    assert!((x.d1[1] - 0.25).abs() < 2e-13);
    assert!((x.d2[0][0] / h - 0.5).abs() < 2e-13);
    assert!((x.d2[1][1] + 0.25).abs() < 2e-13);
    for v in [x.d2[0][1], x.d2[1][0]] {
        assert!((v * h - 0.25).abs() < 2e-13);
    }

    // z = (s + s²/2)/h + h*t + u, so the st, sst and sstu
    // derivatives of exp(z) all have unit scale.
    type J = Jet1<Jet1<Dual2<1>>>;
    let mut m = a.map(J::from_f64);
    for i in 0..2 {
        let z = &mut m[(i, i)];
        z.v.v.d1[0] = 1e-300;
        z.v.v.d2[0][0] = 1e-300;
        z.v.dv.val = h;
        z.dv.v.val = 1.;
    }
    let y = expm_real(&m).unwrap()[(0, 1)];
    assert!((y.v.dv.d1[0] - 0.5).abs() < 2e-13);
    assert!((y.v.dv.d2[0][0] - 0.5).abs() < 2e-13);
    assert!((y.dv.dv.d2[0][0] - 0.5).abs() < 2e-13);
}

#[test]
fn balanced_nilpotent_matrix_keeps_tiny_forward_sensitivities() {
    use ql_ad::{Dual, Dual2};
    use ql_math::expm_real;
    // At N=h e₀₁, exp(N)=I+N. A perturbation t e₁₀/h adds
    // h(t/6 + t²/120 + ...) to the upper-right entry.
    let h = 1e300;
    let mut a = DMatrix::from_element(2, 2, Dual2::<2>::from_value(0.));
    a[(0, 1)].val = h;
    a[(0, 1)].d1[0] = 1e-300;
    a[(1, 0)].d1[1] = 1e-300;
    let first = expm_real(&a.map(|x| Dual {
        val: x.val,
        d: x.d1,
    }))
    .unwrap()[(0, 1)];
    let x = expm_real(&a).unwrap()[(0, 1)];
    for v in [first.d[0], x.d1[0]] {
        assert!((v * h - 1.).abs() < 2e-13);
    }
    assert!((x.d2[0][1] * h - 1. / 3.).abs() < 2e-13);
    assert!((x.d2[1][1] / h - 1. / 60.).abs() < 2e-13);
}

#[test]
fn balancing_preserves_small_edges_at_a_shared_state() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_math::{expm_frechet1, expm_pade13, expm_real};
    // A³=0, so exp(A)=I+A+A²/2. Rescaling the shared state
    // must keep both the direct edge h and the two-step term h/2.
    for h in [1e-230, 1e-300, 1e-310] {
        let mut a = DMatrix::zeros(4, 4);
        a[(1, 0)] = h;
        a[(2, 1)] = 1.;
        a[(3, 1)] = h;
        let e = a.map(|x| if x == h { h } else { 0. });
        let p = expm_pade13(&a).unwrap();
        let (q, d) = expm_frechet1(&a, &e).unwrap();
        let ad = expm_real(&a.zip_map(&e, |val, seed| Dual2 {
            val,
            d1: [seed],
            d2: [[0.]],
        }))
        .unwrap();
        for (i, j, c) in [(3, 1, 1.), (2, 0, 0.5)] {
            for v in [
                p[(i, j)],
                q[(i, j)],
                d[(i, j)],
                ad[(i, j)].val,
                ad[(i, j)].d1[0],
            ] {
                assert!((v / h - c).abs() < 2e-13, "{v:e} / {h:e}");
            }
        }
        let guard = TapeScope::guard_with_hessian();
        let t = TapeScope::with_active(|g| g.input(h));
        let z = expm_real(&a.map(|x| if x == h { t } else { TapeVar::from_f64(x) })).unwrap();
        let y = z[(3, 1)] + z[(2, 0)];
        let (_, g, m) = guard.stop().unwrap().value_grad_and_hessian(&y, &[t]);
        assert!((y.val / h - 1.5).abs() < 2e-13);
        assert!((g[0] - 1.5).abs() < 2e-13);
        assert_eq!(m[0][0], 0.);
    }
}

#[test]
fn closed_conservative_block_keeps_unit_mass_while_preserving_small_transient_edges() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_math::expm_real;
    // States {0, 1} form a closed conservative block with rate r.
    // Transient state 2 has an O(1) transition into the closed block and
    // a 1e-300 transition to killing state 3, while state 4 feeds state 2
    // at 1e-300 so balancing shifts state 2 and requires a translation offset
    // on the closed block in preserve_small_entries.
    let h = 1e-300;
    let e = (-1_f64).exp();
    for r in [1., 1e12] {
        let mut a = DMatrix::zeros(5, 5);
        a[(0, 0)] = -r;
        a[(0, 1)] = r;
        a[(1, 0)] = r;
        a[(1, 1)] = -r;
        a[(2, 0)] = 1.;
        a[(2, 2)] = -1.;
        a[(2, 3)] = h;
        a[(3, 3)] = -1.;
        a[(4, 2)] = h;
        a[(4, 4)] = -1.;

        let dir = a.map(|x| if x == h { h } else { 0. });
        let p = expm_pade13(&a).unwrap();
        let (q, d) = expm_frechet1(&a, &dir).unwrap();
        let ad = expm_real(&a.zip_map(&dir, |val, seed| Dual2 {
            val,
            d1: [seed],
            d2: [[0.]],
        }))
        .unwrap();

        let diag = 0.5 * (1. + (-2. * r).exp());
        for i in 0..2 {
            assert!(
                (p[(i, 0)] + p[(i, 1)] - 1.).abs() < 2e-15,
                "r={r:e} row {i}: {p}"
            );
            assert!(
                (q[(i, 0)] + q[(i, 1)] - 1.).abs() < 2e-15,
                "r={r:e} row {i}: {q}"
            );
            assert!((ad[(i, 0)].val + ad[(i, 1)].val - 1.).abs() < 2e-15);
            assert!((p[(i, i)] - diag).abs() < 2e-13, "{p}");
            assert!((p[(i, 1 - i)] - (1. - diag)).abs() < 2e-13, "{p}");
            for j in 2..5 {
                assert_eq!(p[(i, j)], 0.);
                assert_eq!(d[(i, j)], 0.);
            }
        }
        assert!((p[(2, 0)] + p[(2, 1)] - (1. - e)).abs() < 2e-13, "{p}");
        assert!((p[(3, 3)] - e).abs() < 2e-13, "{p}");
        for v in [
            p[(2, 3)],
            q[(2, 3)],
            d[(2, 3)],
            ad[(2, 3)].val,
            ad[(2, 3)].d1[0],
            p[(4, 2)],
            q[(4, 2)],
            d[(4, 2)],
            ad[(4, 2)].val,
            ad[(4, 2)].d1[0],
        ] {
            assert!((v / h - e).abs() < 2e-13, "r={r:e}: {v:e} / {h:e}");
        }
        for v in [
            p[(4, 0)] + p[(4, 1)],
            q[(4, 0)] + q[(4, 1)],
            d[(4, 0)] + d[(4, 1)],
            ad[(4, 0)].val + ad[(4, 1)].val,
            ad[(4, 0)].d1[0] + ad[(4, 1)].d1[0],
        ] {
            assert!(
                (v / h - (1. - 2. * e)).abs() < 2e-13,
                "r={r:e}: {v:e} / {h:e}"
            );
        }

        let guard = TapeScope::guard_with_hessian();
        let t = TapeScope::with_active(|g| g.input(h));
        let mut m = a.map(TapeVar::from_f64);
        m[(2, 3)] = t;
        let z = expm_real(&m).unwrap();
        for i in 0..2 {
            assert!((z[(i, 0)].val + z[(i, 1)].val - 1.).abs() < 2e-15);
        }
        let y = z[(2, 3)];
        let (_, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&y, &[t]);
        assert!((y.val / h - e).abs() < 2e-13, "r={r:e}: {:e}", y.val);
        assert!((grad[0] - e).abs() < 2e-13, "r={r:e}: {:e}", grad[0]);
        assert_eq!(hess[0][0], 0.);
    }
}

#[test]
fn shared_sources_and_sinks_retain_edges_across_changes_of_units() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_math::{expm_frechet2, expm_real};
    // The two sources only reach sinks, so A² = 0. All common shift
    // derivatives are exp(A) = I + A, including its smallest entry.
    for [i, j, k, l] in [[0, 1, 2, 3], [3, 0, 1, 2]] {
        let mut a = DMatrix::zeros(4, 4);
        a[(i, k)] = 1e-300;
        for at in [(i, l), (j, k), (j, l)] {
            a[at] = 1e60;
        }
        let d = DMatrix::identity(4, 4);
        let expected = &d + &a;
        let (p, v) = expm_frechet1(&a, &d).unwrap();
        let (_, w) = expm_frechet2(&a, &d, &d).unwrap();
        for m in [expm_pade13(&a).unwrap(), p, v, w] {
            assert_eq!(m, expected);
        }
        let ad = expm_real(&a.map_with_location(|r, c, x| {
            if r == c {
                Dual2::<1>::variable(x, 0)
            } else {
                Dual2::from_value(x)
            }
        }))
        .unwrap()[(i, k)];
        assert_eq!(ad.into_parts(), (1e-300, [1e-300], [[1e-300]]));
        let guard = TapeScope::guard_with_hessian();
        let t = TapeScope::with_active(|g| g.input(0.));
        let x = expm_real(
            &a.map_with_location(|r, c, x| if r == c { t } else { TapeVar::from_f64(x) }),
        )
        .unwrap()[(i, k)];
        let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&x, &[t]);
        assert_eq!((x.val, g[0], h[0][0]), (1e-300, 1e-300, 1e-300));
    }
}

#[test]
fn noncommuting_edges_keep_tiny_mixed_paths_next_to_a_large_direct_payment() {
    use ql_math::expm_frechet2;
    let mut a = DMatrix::zeros(4, 4);
    let tiny = 2f64.powi(-920);
    a[(0, 1)] = tiny;
    a[(0, 2)] = 2f64.powi(100);
    a[(1, 2)] = 2f64.powi(-50);
    a[(1, 3)] = 2f64.powi(100);
    // exp((1+t)A) has curvature A². With only one direction per
    // row, exactly one ordering contributes and the result halves.
    let e = a.map_with_location(|i, _, x| if i == 0 { x } else { 0. });
    let f = &a - &e;
    for (x, y, factor) in [(&a, &a, 1.), (&e, &f, 0.5), (&f, &e, 0.5)] {
        let (_, h) = expm_frechet2(&a, x, y).unwrap();
        assert_eq!(h[(0, 2)], factor * tiny * a[(1, 2)]);
        assert_eq!(h[(0, 3)], factor * tiny * a[(1, 3)]);
    }
}

#[test]
fn diagonal_decay_preserves_second_and_fourth_order_path_values() {
    use ql_ad::{Dual2, Jet1, Real};
    let t: Jet1<Jet1<Dual2<1>>> = Jet1::variable(Jet1::variable(Dual2::variable(0., 0)));
    let mut a = DMatrix::from_fn(4, 4, |r, c| {
        if r == c {
            t - 655. + t * t * 0.5
        } else {
            Jet1::zero()
        }
    });
    for (i, p) in [943, -943, -943].into_iter().enumerate() {
        a[(i, i + 1)] = (t * 0.5).exp() * 2f64.powi(p);
    }
    // The two-step term is exp(−655+2t+t²/2)/2.
    let x = ql_math::expm_real(&a).unwrap()[(0, 2)];
    let base = (-655f64).exp() / 2.;
    for (v, k) in [
        (x.v.v.val, 1.),
        (x.v.v.d1[0], 2.),
        (x.v.v.d2[0][0], 5.),
        (x.dv.v.d2[0][0], 14.),
        (x.dv.dv.d2[0][0], 43.),
    ] {
        assert!((v / base - k).abs() < 2e-12, "{x:?}");
    }
}

#[test]
fn forward_jordan_products_recover_after_decay_and_change_of_basis() {
    use ql_ad::Dual2;
    use ql_math::expm_real;
    // A=zI+h e₀₁+t d e₁₀. (A−zI)²=t h d I. The off-diagonals of
    // exp(A) are exp(z) times h or td times (1+thd/6+(thd)²/120+...).
    let entry = |z: f64, h: f64, d: f64| {
        let mut a = DMatrix::from_row_slice(2, 2, &[z, h, 0., z]).map(Dual2::<1>::from_value);
        a[(1, 0)].d1[0] = d;
        expm_real(&a).unwrap()
    };
    let x = entry(-700., 1e100, 1e-150)[(0, 1)];
    let decay = (-700_f64).exp();
    assert!((x.d1[0] / decay * 1e-50 - 1. / 6.).abs() < 2e-13);
    assert!((x.d2[0][0] / decay - 1. / 60.).abs() < 2e-13);
    let scaled = (-400_f64).exp() * 1e300;
    for h in [1e-300, 1.] {
        let x = entry(-800., h, 1e300)[(1, 0)];
        assert!((x.d2[0][0] / (scaled * scaled * h) - 1. / 3.).abs() < 2e-13);
    }
}

#[test]
fn forward_over_reverse_and_higher_tangents_stay_live() {
    use ql_ad::{Dual2, Jet1, Real, TapeScope};
    use ql_math::expm_real;
    // For the 2×2 matrix with every entry t, the off-diagonal
    // is expm1(2t)/2. Keep the outer derivative in tiny units.
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|g| g.input(1.));
    let entry = Jet1::<ql_ad::TapeVar> {
        v: x,
        dv: ql_ad::TapeVar::from_f64(1e-300),
    };
    let y = expm_real(&DMatrix::from_element(2, 2, entry)).unwrap()[(0, 1)];
    let (_, g, h) = guard.stop().unwrap().value_grad_and_hessian(&y.dv, &[x]);
    let e = 2_f64.exp();
    for (v, k) in [(y.dv.val, 1.), (g[0], 2.), (h[0][0], 4.)] {
        assert!((v * 1e300 / e - k).abs() < 2e-12, "{v:e}");
    }
    type J = Jet1<Jet1<Jet1<Dual2<1>>>>;
    let mut entry: J = Jet1::variable(Jet1::variable(Jet1::variable(Dual2::variable(1., 0))));
    entry.dv = Jet1::from_f64(1e-300);
    let z = expm_real(&DMatrix::from_element(2, 2, entry)).unwrap()[(0, 1)];
    assert!((z.dv.dv.dv.d2[0][0] * 1e300 / e - 16.).abs() < 3e-11);
}

#[test]
fn mvn_3d_identity_rectangle_matches_independent_normal_product() {
    let eye3 = DMatrix::identity(3, 3);
    let p = mvn_rectangle_cdf(
        &[f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
        &[1.0, 1.0, 1.0],
        &eye3,
        &MvnQmcConfig::with_samples(65_536),
    )
    .unwrap();
    let expected = norm_cdf(1.0_f64).powi(3);
    assert!(
        (p - expected).abs() < 5e-3,
        "3D MVN (-inf, 1]^3 = {p}, expected {expected}"
    );
}

#[test]
fn student_t_fat_tails_ad_derivatives_and_mvn_mvt_fast_path_validation() {
    use ql_ad::{Dual, Dual2};

    // 1. Cauchy (nu = 1): exact F(x) = 0.5 + atan(x) / pi even far past |x| = 16.
    for x in [-250.0_f64, -100.0, -16.5, 0.0, 20.0, 100.0, 1_000.0] {
        let p = student_t_cdf(x, 1.0).unwrap();
        let exact = 0.5 + x.atan() / std::f64::consts::PI;
        assert!(
            (p - exact).abs() < 1e-13,
            "nu=1 x={x}: got {p:.16e}, expected {exact:.16e}"
        );
    }

    // 2. nu = 2 closed form F(x) = 0.5 + x / (2 * sqrt(2 + x^2)), symmetry, and large-nu -> Phi.
    for x in [-50.0_f64, -3.5, 1.2, 40.0] {
        let p_pos = student_t_cdf(x, 2.0).unwrap();
        let p_neg = student_t_cdf(-x, 2.0).unwrap();
        let exact = 0.5 + x / (2.0 * (2.0 + x * x).sqrt());
        assert!((p_pos - exact).abs() < 1e-13);
        assert!((p_pos + p_neg - 1.0).abs() < 1e-13);
    }
    assert!((student_t_cdf(2.5, 1e6).unwrap() - norm_cdf(2.5_f64)).abs() < 1e-5);

    // 3. Analytic Student-t PDF & PDF' lift on Dual2<1> (nonzero derivative even at x = 40!).
    let xd = Dual2::<1>::variable(40.0, 0);
    let pd = student_t_cdf(xd, 1.0).unwrap();
    let exact_pdf = 1.0 / (std::f64::consts::PI * (1.0 + 1600.0));
    let exact_dpdf = -2.0 * 40.0 / (std::f64::consts::PI * (1.0 + 1600.0_f64).powi(2));
    assert!((pd.d1[0] - exact_pdf).abs() / exact_pdf < 1e-13);
    assert!((pd.d2[0][0] - exact_dpdf).abs() / exact_dpdf.abs() < 1e-13);

    // Non-finite AD derivative lane rejected.
    let mut bad = Dual::<1>::variable(1.0, 0);
    bad.d[0] = f64::INFINITY;
    assert_eq!(
        student_t_cdf(bad, 3.0),
        Err(MvnExpmAaaError::NonFiniteInput)
    );

    // 4. d = 1 and d = 2 rectangle fast paths validate bounds, unit diagonal, |rho| < 1, and NaN.
    let cfg = MvnQmcConfig::default();
    let empty = DMatrix::<f64>::zeros(0, 0);
    assert_eq!(
        mvn_rectangle_cdf(&[], &[], &empty, &cfg),
        Err(MvnExpmAaaError::InvalidDimension)
    );
    let eye1 = DMatrix::from_element(1, 1, 1.0);
    assert_eq!(
        mvn_rectangle_cdf(&[2.0], &[1.0], &eye1, &cfg),
        Err(MvnExpmAaaError::InvalidBounds)
    );
    assert_eq!(
        mvt_rectangle_cdf(&[2.0], &[1.0], &eye1, 4.0, &cfg),
        Err(MvnExpmAaaError::InvalidBounds)
    );
    let bad_diag = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 1.0]);
    assert_eq!(
        mvn_rectangle_cdf(&[-1.0, -1.0], &[1.0, 1.0], &bad_diag, &cfg),
        Err(MvnExpmAaaError::NonSpdCorrelation)
    );
    let bad_rho = DMatrix::from_row_slice(2, 2, &[1.0, 1.2, 1.2, 1.0]);
    assert_eq!(
        mvn_rectangle_cdf(&[-1.0, -1.0], &[1.0, 1.0], &bad_rho, &cfg),
        Err(MvnExpmAaaError::NonSpdCorrelation)
    );
    assert_eq!(
        mvn_rectangle_cdf(
            &[f64::NAN, -1.0],
            &[1.0, 1.0],
            &DMatrix::identity(2, 2),
            &cfg
        ),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
}

#[test]
fn large_nu_student_t_bivariate_tanh_sinh_origin_jet_aaa_and_amh_regressions() {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    use ql_math::{AliMikhailHaqCopula, bivariate_student_t_cdf, norm_pdf, tanh_sinh_integrate};

    // 1. Large-nu cancellation-free Student-t CDF and Dual2 PDF/PDF' (nu = 1e4..1e200).
    let p_below = student_t_cdf(1.5, 9_999.999_99).unwrap();
    let p_above = student_t_cdf(1.5, 10_000.000_01).unwrap();
    assert!(
        (p_below - p_above).abs() < 5e-12,
        "nu=1e4 crossover jump: {p_below} vs {p_above}"
    );
    // Verify Hill (1970) accuracy at nu = 1e4 against independent quadrature of the PDF.
    let pdf_integral = tanh_sinh_integrate(
        |u| student_t_cdf(Dual::<1>::variable(u, 0), 1e4).unwrap().d[0],
        0.0,
        1.5,
        1e-14,
        10,
    )
    .unwrap();
    assert!(
        (student_t_cdf(1.5, 1e4).unwrap() - (0.5 + pdf_integral)).abs() < 1e-14,
        "Hill 1970 at nu=1e4 vs PDF integral"
    );
    for nu in [1e6_f64, 1e9, 1e12, 1e200] {
        let xd = Dual2::<1>::variable(1.75, 0);
        let out = student_t_cdf(xd, nu).unwrap();
        assert!(out.all_lanes_finite());
        let expected_cdf = norm_cdf(1.75_f64);
        let expected_pdf = norm_pdf(1.75_f64);
        let expected_dpdf = -1.75 * expected_pdf;
        let tol = (10.0 / nu).max(1e-13);
        assert!(
            (out.val - expected_cdf).abs() < tol,
            "nu={nu}: cdf {} vs {expected_cdf}",
            out.val
        );
        assert!(
            (out.d1[0] - expected_pdf).abs() < tol,
            "nu={nu}: pdf {} vs {expected_pdf}",
            out.d1[0]
        );
        assert!(
            (out.d2[0][0] - expected_dpdf).abs() < tol,
            "nu={nu}: dpdf {} vs {expected_dpdf}",
            out.d2[0][0]
        );
    }

    // 2. Bivariate Student-t CDF for 1 < nu < 2 (nu = 1.1, 1.2, 1.5) achieves < 1e-10 accuracy.
    for nu in [1.1_f64, 1.2, 1.5] {
        for &(h, k, rho) in &[(0.8, 0.3, 0.6), (-0.5, 0.7, -0.4), (1.2, -0.9, 0.25)] {
            let f_hk = bivariate_student_t_cdf(h, k, rho, nu).unwrap();
            let f_kh = bivariate_student_t_cdf(k, h, rho, nu).unwrap();
            assert!(
                (f_hk - f_kh).abs() < 1e-11,
                "symmetry nu={nu}: {f_hk} vs {f_kh}"
            );
            // Exact marginal complement identity: F(h, k; rho) + F(h, -k; -rho) == F_{t_nu}(h).
            let f_comp = bivariate_student_t_cdf(h, -k, -rho, nu).unwrap();
            let marginal = student_t_cdf(h, nu).unwrap();
            assert!(
                (f_hk + f_comp - marginal).abs() < 1e-10,
                "marginal identity nu={nu} ({h},{k},{rho}): {} vs {marginal}",
                f_hk + f_comp
            );
            // Independent high-precision tanh-sinh reference over x = sqrt(nu)*tan(theta).
            let sqrt_nu = nu.sqrt();
            let c_sqrt_nu = (libm::lgamma((nu + 1.0) * 0.5) - libm::lgamma(nu * 0.5)).exp()
                / std::f64::consts::PI.sqrt();
            let denom = ((nu / (nu + 1.0)) * (1.0 - rho * rho)).sqrt();
            let hi = (h / sqrt_nu).atan();
            let ref_val = tanh_sinh_integrate(
                |theta| {
                    let arg = (k * theta.cos() - rho * sqrt_nu * theta.sin()) / denom;
                    c_sqrt_nu * theta.cos().powf(nu - 1.0) * student_t_cdf(arg, nu + 1.0).unwrap()
                },
                -std::f64::consts::FRAC_PI_2,
                hi,
                1e-13,
                10,
            )
            .unwrap();
            assert!(
                (f_hk - ref_val).abs() < 1e-10,
                "bivariate t nu={nu} ({h},{k},{rho}): got {f_hk:.15e}, ref {ref_val:.15e}"
            );
        }
    }

    // 3. Bivariate Student-t exact analytical 2nd-order jet at (0, 0, rho).
    for &(nu, rho) in &[(1.5_f64, 0.4), (5.0, -0.65), (1e6, 0.3)] {
        let hd = Dual2::<3>::variable(0.0, 0);
        let kd = Dual2::<3>::variable(0.0, 1);
        let rd = Dual2::<3>::variable(rho, 2);
        let jet = bivariate_student_t_cdf(hd, kd, rd, nu).unwrap();
        let f0 = student_t_cdf(Dual::<1>::variable(0.0, 0), nu).unwrap().d[0];
        let s = (1.0 - rho * rho).sqrt();
        let inv_2pi_s = 1.0 / (std::f64::consts::TAU * s);
        assert!((jet.val - (0.25 + rho.asin() / std::f64::consts::TAU)).abs() < 1e-15);
        assert!((jet.d1[0] - 0.5 * f0).abs() < 1e-14);
        assert!((jet.d1[1] - 0.5 * f0).abs() < 1e-14);
        assert!((jet.d1[2] - inv_2pi_s).abs() < 1e-14);
        assert!((jet.d2[0][0] - (-rho * inv_2pi_s)).abs() < 1e-14);
        assert!((jet.d2[1][1] - (-rho * inv_2pi_s)).abs() < 1e-14);
        assert!((jet.d2[0][1] - inv_2pi_s).abs() < 1e-14);
        assert!((jet.d2[0][2]).abs() < 1e-14);
        assert!((jet.d2[1][2]).abs() < 1e-14);
        assert!((jet.d2[2][2] - (rho * inv_2pi_s / (1.0 - rho * rho))).abs() < 1e-14);

        // Cross-check against central finite differences off the origin.
        let eps = 1e-4;
        let dh_fd = (bivariate_student_t_cdf(eps, 0.0, rho, nu).unwrap()
            - bivariate_student_t_cdf(-eps, 0.0, rho, nu).unwrap())
            / (2.0 * eps);
        let d2hh_fd = (bivariate_student_t_cdf(eps, 0.0, rho, nu).unwrap() - 2.0 * jet.val
            + bivariate_student_t_cdf(-eps, 0.0, rho, nu).unwrap())
            / (eps * eps);
        let d2hk_fd = (bivariate_student_t_cdf(eps, eps, rho, nu).unwrap()
            - bivariate_student_t_cdf(eps, -eps, rho, nu).unwrap()
            - bivariate_student_t_cdf(-eps, eps, rho, nu).unwrap()
            + bivariate_student_t_cdf(-eps, -eps, rho, nu).unwrap())
            / (4.0 * eps * eps);
        assert!((jet.d1[0] - dh_fd).abs() < 1e-7);
        assert!((jet.d2[0][0] - d2hh_fd).abs() < 1e-5);
        assert!((jet.d2[0][1] - d2hk_fd).abs() < 1e-5);
    }

    // 4. finite_lift / lift_corr_rectangle_cdf with +-inf bounds, tight bounds, and near |rho| -> 1.
    let cfg = MvnQmcConfig::with_samples(4096);
    let corr_d = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::<2>::from_value(1.0),
            Dual::<2>::variable(0.999_999, 1),
            Dual::<2>::variable(0.999_999, 1),
            Dual::<2>::from_value(1.0),
        ],
    );
    let mvt_inf = mvt_rectangle_cdf(
        &[
            Dual::<2>::from_value(f64::NEG_INFINITY),
            Dual::<2>::variable(-0.5, 0),
        ],
        &[
            Dual::<2>::from_value(0.5),
            Dual::<2>::from_value(f64::INFINITY),
        ],
        &corr_d,
        4.0,
        &cfg,
    )
    .unwrap();
    assert!(mvt_inf.all_lanes_finite(), "mvt_inf = {mvt_inf:?}");
    let tight_corr = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::<2>::from_value(1.0),
            Dual::<2>::from_value(0.3),
            Dual::<2>::from_value(0.3),
            Dual::<2>::from_value(1.0),
        ],
    );
    let mvt_tight = mvt_rectangle_cdf(
        &[Dual::<2>::variable(0.0, 0), Dual::<2>::from_value(0.0)],
        &[Dual::<2>::variable(1e-6, 1), Dual::<2>::from_value(1e-6)],
        &tight_corr,
        5.0,
        &cfg,
    )
    .unwrap();
    assert!(mvt_tight.all_lanes_finite(), "mvt_tight = {mvt_tight:?}");

    let bvt_near_1 = bivariate_student_t_cdf(
        Dual::<2>::variable(0.2, 0),
        Dual::<2>::from_value(0.3),
        Dual::<2>::variable(0.999_999, 1),
        5.0,
    )
    .unwrap();
    assert!(bvt_near_1.all_lanes_finite());

    // 5. AAA smooth desingularized barycentric evaluation preserves exact derivatives at support nodes.
    let z = [-1.0, 0.0, 1.0, 2.0];
    let f_vals: Vec<f64> = z.iter().map(|&x| x * x - 3.0 * x + 2.0).collect();
    let approx = aaa_rational_approximation(&z, &f_vals, 1e-12, 3).unwrap();
    for &zk in &z {
        let y_d2 = approx.evaluate(Dual2::<1>::variable(zk, 0));
        let exact_val = zk * zk - 3.0 * zk + 2.0;
        let exact_d1 = 2.0 * zk - 3.0;
        let exact_d2 = 2.0;
        assert!((y_d2.val - exact_val).abs() < 1e-12);
        assert!(
            (y_d2.d1[0] - exact_d1).abs() < 1e-11,
            "AAA d1 at node {zk}: got {} vs {exact_d1}",
            y_d2.d1[0]
        );
        assert!(
            (y_d2.d2[0][0] - exact_d2).abs() < 1e-10,
            "AAA d2 at node {zk}: got {} vs {exact_d2}",
            y_d2.d2[0][0]
        );
    }
    let guard = TapeScope::guard_with_capacity(256);
    let x_tv = TapeScope::with_active(|t| t.input(0.0));
    let y_tv = approx.evaluate(x_tv);
    let grad_tv = TapeScope::gradient_from(y_tv).gradient(x_tv);
    assert!((grad_tv - (-3.0)).abs() < 1e-11);
    if let Some(mut t) = guard.stop() {
        t.clear();
    }

    // 6. Ali-Mikhail-Haq copula cancellation-free denominator for theta -> 1, small u, v.
    let amh = AliMikhailHaqCopula { theta: 1.0_f64 };
    let u = 1e-12_f64;
    let v = 2e-12_f64;
    let c_amh = amh.try_cdf(u, v).unwrap();
    let expected_amh = (u * v) / (u + v - u * v);
    assert!((c_amh - expected_amh).abs() / expected_amh < 1e-14);
    let c_tiny = amh.try_cdf(1e-18, 1e-18).unwrap();
    assert!((c_tiny - 0.5e-18).abs() / 0.5e-18 < 1e-14);
    let amh_d = AliMikhailHaqCopula {
        theta: Dual::<2>::from_value(1.0),
    };
    let c_dual = amh_d
        .try_cdf(Dual::<2>::variable(1e-12, 0), Dual::<2>::variable(2e-12, 1))
        .unwrap();
    assert!(c_dual.all_lanes_finite());
    assert!((c_dual.d[0] - (4.0 / 9.0)).abs() < 1e-10);
}

#[test]
fn aaa_power_of_two_normalization_preserves_active_support_and_its_jet() {
    use ql_ad::{Dual2, TapeScope};
    use ql_math::AaaRationalApproximant;

    // Normalizing by 2^-1024 must not erase the second support point.
    for w in [2_f64.powi(-51).next_up(), 1e-200, f64::from_bits(1)] {
        let r =
            AaaRationalApproximant::try_new(vec![0., 1.], vec![1., 2.], vec![f64::MAX, w]).unwrap();
        assert_eq!(r.eval_f64(1.), 2., "weight {w:e}");
    }

    // For z=(0,L), f=(a,0), w=(L,a), the quotient reduces to
    // a L (x-L) / (L (x-L) + a x), so r'(L)=1 and r''(L)=-2/a-2/L.
    let a = 1e-200;
    let l = f64::MAX;
    let raw = AaaRationalApproximant {
        support_z: vec![0., l],
        support_f: vec![a, 0.],
        weights: vec![l, a],
    };
    let normalized = AaaRationalApproximant::try_new(
        raw.support_z.clone(),
        raw.support_f.clone(),
        raw.weights.clone(),
    )
    .unwrap();
    for r in [raw, normalized] {
        let y = r.evaluate(Dual2::<1>::variable(l, 0));
        assert_eq!(y.val, 0.);
        assert_eq!(y.d1, [1.]);
        assert!((y.d2[0][0] * a + 2.).abs() < 1e-14);
        let (price, grad) = TapeScope::value_and_gradient(&[l], |x| r.evaluate(x[0]));
        assert_eq!(price, 0.);
        assert_eq!(grad[0], 1.);
    }
}

#[test]
fn aaa_fits_the_minimal_sample_count_for_a_unique_rational_function() {
    use ql_ad::Dual2;
    use ql_math::AaaRationalApproximant;

    let z = [0., 1., 2.];
    let line = AaaRationalApproximant::fit(&z, &z, 1e-13, 1).unwrap();
    let reciprocal = AaaRationalApproximant::new(&z, &[1., 0.5, 1. / 3.]).unwrap();
    let t = Dual2::<1>::variable(1.5, 0);
    for (fit, target) in [(&line, t), (&reciprocal, 1. / (t + 1.))] {
        assert_eq!(fit.support_z.len(), 2);
        let y = fit.evaluate(t);
        assert!((y.val - target.val).abs() < 1e-14);
        assert!((y.d1[0] - target.d1[0]).abs() < 1e-14);
        assert!((y.d2[0][0] - target.d2[0][0]).abs() < 1e-13);
    }
    let z = [-2., -1., 0., 1., 2.];
    let runge = z.map(|x| 1. / (1. + x * x));
    let fit = AaaRationalApproximant::fit(&z, &runge, 1e-13, 2).unwrap();
    for x in [-1.25, 0.25, 1.75] {
        assert!((fit.eval_f64(x) - 1. / (1. + x * x)).abs() < 1e-13);
    }
}

#[test]
fn aaa_cancels_the_polynomial_leading_terms_before_extrapolation() {
    use ql_ad::{Dual2, Jet1, TapeScope};
    use ql_math::AaaRationalApproximant;

    // The Lagrange barycentric weights annihilate powers below the degree.
    let square =
        AaaRationalApproximant::try_new(vec![0., 1., 2.], vec![0., 1., 4.], vec![1., -2., 1.])
            .unwrap();
    for x in [1e8, -1e20, 1e100] {
        let y = square.evaluate(Dual2::<1>::variable(x, 0));
        assert_eq!((y.val, y.d1[0], y.d2[0][0]), (x * x, 2. * x, 2.));
        let (p, g) = TapeScope::value_and_gradient(&[x], |v| square.evaluate(v[0]));
        assert_eq!((p, g[0]), (x * x, 2. * x));
    }
    let cube = AaaRationalApproximant::try_new(
        vec![0., 1., 2., 3.],
        vec![0., 1., 8., 27.],
        vec![1., -3., 3., -1.],
    )
    .unwrap();
    let x = 2_f64.powi(300);
    let z = cube.evaluate(Jet1::<Dual2<1>>::variable(Dual2::variable(x, 0)));
    assert_eq!(
        (z.v.val, z.dv.val, z.dv.d1[0], z.dv.d2[0][0]),
        (x * x * x, 3. * x * x, 6. * x, 6.)
    );
}

#[test]
fn aaa_distant_linear_extrapolation_and_large_constant_are_finite() {
    use ql_ad::Dual2;
    use ql_math::AaaRationalApproximant;
    let r = AaaRationalApproximant::try_new(vec![0., 1.], vec![0., 1.], vec![1., -1.]).unwrap();
    let z = [0., 1., 2., 3.];
    for line in [r, AaaRationalApproximant::new(&z, &z).unwrap()] {
        for x in [1e20, 1e200] {
            let y = line.evaluate(Dual2::<1>::variable(x, 0));
            assert_eq!((y.val, y.d1[0], y.d2[0][0]), (x, 1., 0.));
        }
    }
    let c = AaaRationalApproximant::try_new(vec![0., 1.], vec![f64::MAX; 2], vec![1., 1.]).unwrap();
    for x in [0.25, 0.5] {
        let y = c.evaluate(Dual2::<1>::variable(x, 0));
        assert_eq!((y.val, y.d1[0], y.d2[0][0]), (f64::MAX, 0., 0.));
    }
}

#[test]
fn aaa_logspace_weights_zero_weight_nodes_student_t_tail_and_bivariate_t_neg_rho() {
    use ql_math::{AaaRationalApproximant, bivariate_student_t_cdf};

    // 1. AAA rejects duplicate z, handles 200 wide-spaced nodes, and skips zero-weight nodes.
    assert!(AaaRationalApproximant::new(&[0.0, 1.0, 1.0, 2.0], &[1.0, 2.0, 2.0, 3.0]).is_err());
    assert!(
        AaaRationalApproximant::try_new(vec![0.0, 1.0, 1.0], vec![1.0, 2.0, 3.0], vec![1.0; 3])
            .is_err()
    );

    let wide_z: Vec<f64> = (0..200).map(|i| (i as f64) * 1e3).collect();
    let wide_f: Vec<f64> = wide_z.iter().map(|&x| 2.0 * x + 1.0).collect();
    let wide_aaa = AaaRationalApproximant::new(&wide_z, &wide_f).unwrap();
    assert!(wide_aaa.weights.iter().all(|w| w.is_finite()));
    assert!(wide_aaa.weights.iter().all(|w| *w != 0.0));
    let eval_center = wide_aaa.eval_f64(99_500.0);
    assert!(
        eval_center.is_finite()
            && ((eval_center - (2.0 * 99_500.0 + 1.0)) / 199_001.0).abs() < 1e-12,
        "wide equispaced AAA center = {eval_center}"
    );
    assert!(wide_aaa.eval_f64(50_500.0).is_finite());

    let cheb_z: Vec<f64> = (0..200)
        .map(|i| {
            let theta = std::f64::consts::PI * (i as f64) / 199.0;
            100_000.0 * (1.0 - theta.cos())
        })
        .collect();
    let cheb_f: Vec<f64> = cheb_z.iter().map(|&x| 2.0 * x + 1.0).collect();
    let cheb_aaa = AaaRationalApproximant::new(&cheb_z, &cheb_f).unwrap();
    let eval_cheb = cheb_aaa.eval_f64(50_500.0);
    assert!(
        eval_cheb.is_finite() && ((eval_cheb - (2.0 * 50_500.0 + 1.0)) / 101_001.0).abs() < 1e-12,
        "wide Chebyshev AAA eval = {eval_cheb}"
    );

    let zero_w = AaaRationalApproximant::try_new(
        vec![0.0, 1.0, 2.0],
        vec![1.0, 2.0, 3.0],
        vec![1.0, 0.0, -1.0],
    )
    .unwrap();
    assert!((zero_w.eval_f64(1.0) - 2.0).abs() < 1e-13);
    assert!((zero_w.eval_f64(1.0 + 1e-9) - (2.0 + 1e-9)).abs() < 1e-12);

    let all_zero_w = AaaRationalApproximant {
        support_z: vec![0.0, 1.0, 2.0],
        support_f: vec![1.0, 2.0, 3.0],
        weights: vec![0.0, 0.0, 0.0],
    };
    assert_eq!(all_zero_w.eval_f64(1.0), 2.0);

    // 2. student_t_cdf avoids 0.5 - 0.5 * ib cancellation for nu < 1e4 and -sqrt(nu) < x < -6.
    let tail_1000 = student_t_cdf(-10.0_f64, 1000.0).unwrap();
    let expected_tail = 8.335_35e-23_f64;
    assert!(
        tail_1000 > 0.0 && ((tail_1000 - expected_tail) / expected_tail).abs() < 1e-4,
        "student_t_cdf(-10, 1000) = {tail_1000:e}"
    );
    let t_below = student_t_cdf(-20.0_f64, 9999.999).unwrap();
    let t_above = student_t_cdf(-20.0_f64, 10_000.0).unwrap();
    assert!(
        t_below > 0.0 && ((t_below - t_above) / t_above).abs() < 1e-4,
        "student_t_cdf continuity at nu=1e4: {t_below:e} vs {t_above:e}"
    );

    // 3. bivariate_student_t_cdf preserves F(h, k; r) + F(h, -k; -r) = T_nu(h) as rho -> -1.
    for (h, k, r, nu) in [
        (1.5_f64, 2.5_f64, -1.0 + 1e-8, 0.2_f64),
        (0.3_f64, 0.2_f64, -1.0 + 1e-8, 500.0_f64),
        (1.0_f64, 1.5_f64, -0.999_99, 5.0_f64),
    ] {
        let f_neg = bivariate_student_t_cdf(h, k, r, nu).unwrap();
        let f_pos = bivariate_student_t_cdf(h, -k, -r, nu).unwrap();
        let t_h = student_t_cdf(h, nu).unwrap();
        assert!(
            (f_neg + f_pos - t_h).abs() < 1e-11,
            "bivariate_t reflection err at (h={h}, k={k}, r={r}, nu={nu}): {} + {} vs {}",
            f_neg,
            f_pos,
            t_h
        );
    }
}

#[test]
fn aaa_genuine_loewner_svd_runge_tan_constant_tol_and_ad_derivatives() {
    use ql_ad::{Dual, Dual2, TapeScope};
    use ql_math::AaaRationalApproximant;

    // 1. tol validation & constant function handling.
    let z_small = [-1.0, 0.0, 1.0, 2.0];
    assert_eq!(
        AaaRationalApproximant::fit(&z_small, &[1.0; 4], -1e-6, 4),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        AaaRationalApproximant::fit(&z_small, &[1.0; 4], f64::NAN, 4),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        AaaRationalApproximant::fit(&z_small, &[1.0; 4], f64::INFINITY, 4),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    for c in [0.0_f64, 3.25] {
        let approx = AaaRationalApproximant::fit(&z_small, &[c; 4], 1e-12, 4).unwrap();
        assert_eq!(approx.support_z.len(), 1);
        let y_d2 = approx.evaluate(Dual2::<1>::variable(0.37, 0));
        assert_eq!(y_d2.val, c);
        assert_eq!(y_d2.d1[0], 0.0);
        assert_eq!(y_d2.d2[0][0], 0.0);
    }

    // 2. Runge function f(x) = 1 / (1 + 25 x^2) on [-1, 1]: max_err < 1e-12 at max_degree <= 16.
    let n_grid = 201_usize;
    let z: Vec<f64> = (0..n_grid)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n_grid - 1) as f64))
        .collect();
    let f_runge: Vec<f64> = z.iter().map(|&x| 1.0 / (1.0 + 25.0 * x * x)).collect();
    let runge_aaa = AaaRationalApproximant::fit(&z, &f_runge, 1e-13, 16).unwrap();
    assert!(
        runge_aaa.support_z.len() <= 17,
        "Runge support count {} exceeded max_degree + 1",
        runge_aaa.support_z.len()
    );
    let mut max_runge_err = 0.0_f64;
    for i in 0..=1000 {
        let x = -1.0 + 2.0 * (i as f64) / 1000.0;
        let exact = 1.0 / (1.0 + 25.0 * x * x);
        max_runge_err = max_runge_err.max((runge_aaa.eval_f64(x) - exact).abs());
    }
    assert!(
        max_runge_err < 1e-12,
        "Runge dense max_err = {max_runge_err:.3e}"
    );

    // 3. tan(pi * x / 4) on [-1.5, 1.5] (nearby poles at x = +-2): max_err < 1e-12 and tol stops early.
    let z_tan: Vec<f64> = (0..n_grid)
        .map(|i| -1.5 + 3.0 * (i as f64) / ((n_grid - 1) as f64))
        .collect();
    let f_tan: Vec<f64> = z_tan
        .iter()
        .map(|&x| (std::f64::consts::FRAC_PI_4 * x).tan())
        .collect();
    let tan_tight = AaaRationalApproximant::fit(&z_tan, &f_tan, 1e-13, 16).unwrap();
    let tan_coarse = AaaRationalApproximant::fit(&z_tan, &f_tan, 1e-3, 16).unwrap();
    assert!(
        tan_coarse.support_z.len() < tan_tight.support_z.len(),
        "coarser tol should stop earlier: {} vs {}",
        tan_coarse.support_z.len(),
        tan_tight.support_z.len()
    );
    let mut max_tan_err = 0.0_f64;
    for i in 0..=1000 {
        let x = -1.5 + 3.0 * (i as f64) / 1000.0;
        let exact = (std::f64::consts::FRAC_PI_4 * x).tan();
        max_tan_err = max_tan_err.max((tan_tight.eval_f64(x) - exact).abs());
    }
    assert!(
        max_tan_err < 1e-12,
        "tan(pi*x/4) dense max_err = {max_tan_err:.3e}"
    );
    // Genuine rational AAA recovers the nearby poles at x = +-2 beyond the [-1.5, 1.5] sample grid.
    for &x_extrap in &[-1.85_f64, 1.85] {
        let exact = (std::f64::consts::FRAC_PI_4 * x_extrap).tan();
        let got = tan_tight.eval_f64(x_extrap);
        assert!(
            (got - exact).abs() / exact.abs() < 1e-8,
            "tan pole extrapolation at x={x_extrap}: got {got:.12}, exact {exact:.12}"
        );
    }

    // 4. Dual, Dual2, and ArenaTape derivative parity on Runge and tan(pi*x/4).
    for &x0 in &[-0.73, -0.2, 0.0, 0.41, 0.88] {
        let denom = 1.0 + 25.0 * x0 * x0;
        let exact_val = 1.0 / denom;
        let exact_d1 = -50.0 * x0 / (denom * denom);
        let exact_d2 = (3750.0 * x0 * x0 - 50.0) / (denom * denom * denom);

        let d1 = runge_aaa.evaluate(Dual::<1>::variable(x0, 0));
        let d2 = runge_aaa.evaluate(Dual2::<1>::variable(x0, 0));
        let (tv_val, tv_grad) = TapeScope::value_and_gradient(&[x0], |v| runge_aaa.evaluate(v[0]));

        assert!((d1.val - exact_val).abs() < 1e-12);
        assert!((d1.d[0] - exact_d1).abs() < 1e-10);
        assert!((d2.val - exact_val).abs() < 1e-12);
        assert!((d2.d1[0] - exact_d1).abs() < 1e-10);
        assert!((d2.d2[0][0] - exact_d2).abs() < 1e-8);
        assert!((tv_val - exact_val).abs() < 1e-12);
        assert!((tv_grad[0] - exact_d1).abs() < 1e-10);
    }

    for &x0 in &[-1.2, -0.35, 0.6, 1.35] {
        let a = std::f64::consts::FRAC_PI_4;
        let t = (a * x0).tan();
        let sec2 = 1.0 + t * t;
        let exact_d1 = a * sec2;
        let exact_d2 = 2.0 * a * a * t * sec2;

        let d1 = tan_tight.evaluate(Dual::<1>::variable(x0, 0));
        let d2 = tan_tight.evaluate(Dual2::<1>::variable(x0, 0));
        let (tv_val, tv_grad) = TapeScope::value_and_gradient(&[x0], |v| tan_tight.evaluate(v[0]));

        assert!((d1.val - t).abs() < 1e-11);
        assert!((d1.d[0] - exact_d1).abs() < 1e-9);
        assert!((d2.d1[0] - exact_d1).abs() < 1e-9);
        assert!((d2.d2[0][0] - exact_d2).abs() < 1e-7);
        assert!((tv_val - t).abs() < 1e-11);
        assert!((tv_grad[0] - exact_d1).abs() < 1e-9);
    }
}

#[test]
fn genz_sov_mvn_and_mvt_3d_4d_5d_probabilities_exact_ad_gradients_and_error_rollback() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_math::{bivariate_normal_cdf, bivariate_normal_pdf, norm_pdf, tanh_sinh_integrate};

    let cfg = MvnQmcConfig::with_samples(4_096);

    // 1. Diagonal MVN (d = 3, 4, 5): exact probability, exact bound/correlation gradients & Hessian.
    for d in [3_usize, 4, 5] {
        let uppers_f64: Vec<f64> = (0..d).map(|i| -0.3 + 0.35 * (i as f64)).collect();
        let lowers_f64 = vec![f64::NEG_INFINITY; d];
        let eye = DMatrix::<f64>::identity(d, d);
        let p = mvn_rectangle_cdf(&lowers_f64, &uppers_f64, &eye, &cfg).unwrap();
        let exact_p: f64 = uppers_f64.iter().map(|&b| norm_cdf(b)).product();
        assert!(
            (p - exact_p).abs() < 1e-12,
            "d={d} diagonal MVN: got {p:.15}, exact {exact_p:.15}"
        );

        // Dual2 wrt upper[0], upper[1], and rho_{0,1} at rho = 0 (Plackett identity!).
        let mut lo_d2 = vec![Dual2::<3>::from_value(f64::NEG_INFINITY); d];
        let mut hi_d2: Vec<Dual2<3>> = uppers_f64
            .iter()
            .map(|&b| Dual2::<3>::from_value(b))
            .collect();
        hi_d2[0] = Dual2::<3>::variable(uppers_f64[0], 0);
        hi_d2[1] = Dual2::<3>::variable(uppers_f64[1], 1);
        let mut corr_d2 = DMatrix::from_fn(d, d, |i, j| {
            if i == j {
                Dual2::<3>::one()
            } else {
                Dual2::<3>::zero()
            }
        });
        let rho01 = Dual2::<3>::variable(0.0, 2);
        corr_d2[(0, 1)] = rho01;
        corr_d2[(1, 0)] = rho01;
        lo_d2[0] = Dual2::<3>::from_value(f64::NEG_INFINITY);
        let jet = mvn_rectangle_cdf(&lo_d2, &hi_d2, &corr_d2, &cfg).unwrap();

        let rest_0: f64 = (1..d).map(|k| norm_cdf(uppers_f64[k])).product();
        let rest_1: f64 = (0..d)
            .filter(|&k| k != 1)
            .map(|k| norm_cdf(uppers_f64[k]))
            .product();
        let rest_01: f64 = (2..d).map(|k| norm_cdf(uppers_f64[k])).product();

        let exact_db0 = norm_pdf(uppers_f64[0]) * rest_0;
        let exact_db1 = norm_pdf(uppers_f64[1]) * rest_1;
        let exact_drho01 = norm_pdf(uppers_f64[0]) * norm_pdf(uppers_f64[1]) * rest_01;
        let exact_d2_b0b0 = -uppers_f64[0] * exact_db0;
        let exact_d2_b0b1 = exact_drho01;

        assert!((jet.val - exact_p).abs() < 1e-12);
        assert!(
            (jet.d1[0] - exact_db0).abs() < 1e-12,
            "d={d} db0: got {} vs {exact_db0}",
            jet.d1[0]
        );
        assert!(
            (jet.d1[1] - exact_db1).abs() < 1e-12,
            "d={d} db1: got {} vs {exact_db1}",
            jet.d1[1]
        );
        assert!(
            (jet.d1[2] - exact_drho01).abs() < 1e-3,
            "d={d} Plackett drho01 at rho=0: got {} vs {exact_drho01}",
            jet.d1[2]
        );
        assert!(
            (jet.d2[0][0] - exact_d2_b0b0).abs() < 1e-11,
            "d={d} d2/db0^2: got {} vs {exact_d2_b0b0}",
            jet.d2[0][0]
        );
        assert!(
            (jet.d2[0][1] - exact_d2_b0b1).abs() < 1e-11,
            "d={d} d2/db0db1: got {} vs {exact_d2_b0b1}",
            jet.d2[0][1]
        );
    }

    // 2. Equicorrelated MVN (d = 3, 4, 5): probability vs exact 1D Gaussian factor quadrature.
    let rho = 0.45_f64;
    for d in [3_usize, 4, 5] {
        let uppers: Vec<f64> = (0..d).map(|i| 0.2 + 0.25 * (i as f64)).collect();
        let lowers = vec![f64::NEG_INFINITY; d];
        let corr = DMatrix::from_fn(d, d, |i, j| if i == j { 1.0 } else { rho });
        let p = mvn_rectangle_cdf(&lowers, &uppers, &corr, &cfg).unwrap();

        let s_rho = rho.sqrt();
        let s_comp = (1.0 - rho).sqrt();
        let exact_1d = tanh_sinh_integrate(
            |z| {
                let prod: f64 = uppers
                    .iter()
                    .map(|&b| norm_cdf((b - s_rho * z) / s_comp))
                    .product();
                norm_pdf(z) * prod
            },
            -10.0,
            10.0,
            1e-12,
            9,
        )
        .unwrap();
        assert!(
            (p - exact_1d).abs() < 5e-4,
            "d={d} equicorrelated MVN: got {p:.6}, exact {exact_1d:.6}"
        );
    }

    // 3. Correlated 3D MVN exact analytical gradients wrt all upper bounds b_i and correlations rho_ij
    //    verified across Dual, Dual2, and ArenaTape!
    let b = [0.6_f64, -0.2, 0.9];
    let r01 = 0.5_f64;
    let r02 = 0.3_f64;
    let r12 = -0.25_f64;
    let r_mat = [[1.0, r01, r02], [r01, 1.0, r12], [r02, r12, 1.0]];

    // Exact dPhi_3 / db_i = phi(b_i) * Phi_2(b_{-i | i}; R_{-i | i}).
    let mut exact_db = [0.0_f64; 3];
    for i in 0..3 {
        let others: Vec<usize> = (0..3).filter(|&k| k != i).collect();
        let (j, k) = (others[0], others[1]);
        let sj = (1.0 - r_mat[j][i] * r_mat[j][i]).sqrt();
        let sk = (1.0 - r_mat[k][i] * r_mat[k][i]).sqrt();
        let bj_cond = (b[j] - r_mat[j][i] * b[i]) / sj;
        let bk_cond = (b[k] - r_mat[k][i] * b[i]) / sk;
        let rho_jk_cond = (r_mat[j][k] - r_mat[j][i] * r_mat[k][i]) / (sj * sk);
        exact_db[i] = norm_pdf(b[i]) * bivariate_normal_cdf(bj_cond, bk_cond, rho_jk_cond);
    }

    // Exact Plackett dPhi_3 / drho_{ij} = phi_2(b_i, b_j; rho_{ij}) * Phi(b_{k | i, j}).
    let plackett_3d = |i: usize, j: usize, k: usize| -> f64 {
        let rij = r_mat[i][j];
        let rik = r_mat[i][k];
        let rjk = r_mat[j][k];
        let denom = 1.0 - rij * rij;
        let mu_k = ((rik - rij * rjk) * b[i] + (rjk - rij * rik) * b[j]) / denom;
        let var_k = 1.0 - (rik * rik + rjk * rjk - 2.0 * rij * rik * rjk) / denom;
        bivariate_normal_pdf(b[i], b[j], rij) * norm_cdf((b[k] - mu_k) / var_k.sqrt())
    };
    let exact_drho = [
        plackett_3d(0, 1, 2),
        plackett_3d(0, 2, 1),
        plackett_3d(1, 2, 0),
    ];

    // Dual<6> evaluation.
    let lo_d = [Dual::<6>::from_value(f64::NEG_INFINITY); 3];
    let hi_d = [
        Dual::<6>::variable(b[0], 0),
        Dual::<6>::variable(b[1], 1),
        Dual::<6>::variable(b[2], 2),
    ];
    let d_r01 = Dual::<6>::variable(r01, 3);
    let d_r02 = Dual::<6>::variable(r02, 4);
    let d_r12 = Dual::<6>::variable(r12, 5);
    let corr_d = DMatrix::from_row_slice(
        3,
        3,
        &[
            Dual::<6>::one(),
            d_r01,
            d_r02,
            d_r01,
            Dual::<6>::one(),
            d_r12,
            d_r02,
            d_r12,
            Dual::<6>::one(),
        ],
    );
    let res_d = mvn_rectangle_cdf(&lo_d, &hi_d, &corr_d, &cfg).unwrap();

    // Dual2<6> evaluation.
    let lo_d2 = [Dual2::<6>::from_value(f64::NEG_INFINITY); 3];
    let hi_d2 = [
        Dual2::<6>::variable(b[0], 0),
        Dual2::<6>::variable(b[1], 1),
        Dual2::<6>::variable(b[2], 2),
    ];
    let d2_r01 = Dual2::<6>::variable(r01, 3);
    let d2_r02 = Dual2::<6>::variable(r02, 4);
    let d2_r12 = Dual2::<6>::variable(r12, 5);
    let corr_d2 = DMatrix::from_row_slice(
        3,
        3,
        &[
            Dual2::<6>::one(),
            d2_r01,
            d2_r02,
            d2_r01,
            Dual2::<6>::one(),
            d2_r12,
            d2_r02,
            d2_r12,
            Dual2::<6>::one(),
        ],
    );
    let res_d2 = mvn_rectangle_cdf(&lo_d2, &hi_d2, &corr_d2, &cfg).unwrap();

    // ArenaTape (TapeVar) evaluation.
    let (tv_val, tv_grad) =
        TapeScope::value_and_gradient(&[b[0], b[1], b[2], r01, r02, r12], |v| {
            let lo_tv = [TapeVar::from_f64(f64::NEG_INFINITY); 3];
            let hi_tv = [v[0], v[1], v[2]];
            let corr_tv = DMatrix::from_row_slice(
                3,
                3,
                &[
                    TapeVar::one(),
                    v[3],
                    v[4],
                    v[3],
                    TapeVar::one(),
                    v[5],
                    v[4],
                    v[5],
                    TapeVar::one(),
                ],
            );
            mvn_rectangle_cdf(&lo_tv, &hi_tv, &corr_tv, &cfg).unwrap()
        });

    assert!((res_d.val - tv_val).abs() < 1e-14);
    assert!((res_d2.val - tv_val).abs() < 1e-14);
    for i in 0..3 {
        assert!(
            (res_d.d[i] - exact_db[i]).abs() < 1e-3,
            "3D MVN Dual db[{i}]: got {} vs exact {}",
            res_d.d[i],
            exact_db[i]
        );
        assert!((res_d.d[i] - res_d2.d1[i]).abs() < 1e-13);
        assert!((res_d.d[i] - tv_grad[i]).abs() < 1e-13);
    }
    for k in 0..3 {
        assert!(
            (res_d.d[3 + k] - exact_drho[k]).abs() < 1e-3,
            "3D MVN Dual drho[{k}]: got {} vs exact {}",
            res_d.d[3 + k],
            exact_drho[k]
        );
        assert!((res_d.d[3 + k] - res_d2.d1[3 + k]).abs() < 1e-13);
        assert!((res_d.d[3 + k] - tv_grad[3 + k]).abs() < 1e-13);
    }

    // 4. Student-t (d = 3, 4, 5): exact 3D Schläfli orthant formula & correlation derivatives
    //    (exact for all elliptical laws, independent of nu) + Dual/Dual2/ArenaTape parity.
    let nu = 5.0_f64;
    let exact_orthant =
        0.125 + (r01.asin() + r02.asin() + r12.asin()) / (4.0 * std::f64::consts::PI);
    let exact_orthant_drho = [
        1.0 / (4.0 * std::f64::consts::PI * (1.0 - r01 * r01).sqrt()),
        1.0 / (4.0 * std::f64::consts::PI * (1.0 - r02 * r02).sqrt()),
        1.0 / (4.0 * std::f64::consts::PI * (1.0 - r12 * r12).sqrt()),
    ];
    let zero_hi_d2 = [
        Dual2::<6>::variable(0.0, 0),
        Dual2::<6>::variable(0.0, 1),
        Dual2::<6>::variable(0.0, 2),
    ];
    let mvt_orth = mvt_rectangle_cdf(&lo_d2, &zero_hi_d2, &corr_d2, nu, &cfg).unwrap();
    assert!(
        (mvt_orth.val - exact_orthant).abs() < 1.5e-3,
        "3D MVT orthant: got {} vs exact {exact_orthant}",
        mvt_orth.val
    );
    for k in 0..3 {
        assert!(
            (mvt_orth.d1[3 + k] - exact_orthant_drho[k]).abs() < 2e-3,
            "3D MVT orthant drho[{k}]: got {} vs exact {}",
            mvt_orth.d1[3 + k],
            exact_orthant_drho[k]
        );
    }

    // Non-zero 3D MVT Dual/Dual2/ArenaTape parity + central FD parity on the same SOV kernel.
    let mvt_d = mvt_rectangle_cdf(&lo_d, &hi_d, &corr_d, nu, &cfg).unwrap();
    let mvt_d2 = mvt_rectangle_cdf(&lo_d2, &hi_d2, &corr_d2, nu, &cfg).unwrap();
    let (mvt_tv_val, mvt_tv_grad) =
        TapeScope::value_and_gradient(&[b[0], b[1], b[2], r01, r02, r12], |v| {
            let lo_tv = [TapeVar::from_f64(f64::NEG_INFINITY); 3];
            let hi_tv = [v[0], v[1], v[2]];
            let corr_tv = DMatrix::from_row_slice(
                3,
                3,
                &[
                    TapeVar::one(),
                    v[3],
                    v[4],
                    v[3],
                    TapeVar::one(),
                    v[5],
                    v[4],
                    v[5],
                    TapeVar::one(),
                ],
            );
            mvt_rectangle_cdf(&lo_tv, &hi_tv, &corr_tv, nu, &cfg).unwrap()
        });
    assert!((mvt_d.val - mvt_tv_val).abs() < 1e-14);
    assert!((mvt_d2.val - mvt_tv_val).abs() < 1e-14);
    let eps = 1e-6;
    let params = [b[0], b[1], b[2], r01, r02, r12];
    let eval_mvt_f64 = |p: &[f64; 6]| -> f64 {
        let lo = [f64::NEG_INFINITY; 3];
        let hi = [p[0], p[1], p[2]];
        let c = DMatrix::from_row_slice(3, 3, &[1.0, p[3], p[4], p[3], 1.0, p[5], p[4], p[5], 1.0]);
        mvt_rectangle_cdf(&lo, &hi, &c, nu, &cfg).unwrap()
    };
    for i in 0..6 {
        let mut p_plus = params;
        let mut p_minus = params;
        p_plus[i] += eps;
        p_minus[i] -= eps;
        let fd = (eval_mvt_f64(&p_plus) - eval_mvt_f64(&p_minus)) / (2.0 * eps);
        assert!(
            (mvt_d.d[i] - fd).abs() < 1e-7,
            "3D MVT Dual vs FD [{i}]: {} vs {fd}",
            mvt_d.d[i]
        );
        assert!((mvt_d.d[i] - mvt_d2.d1[i]).abs() < 1e-13);
        assert!((mvt_d.d[i] - mvt_tv_grad[i]).abs() < 1e-13);
        let fd2 = (eval_mvt_f64(&p_plus) - 2.0 * mvt_d.val + eval_mvt_f64(&p_minus)) / (eps * eps);
        assert!(
            (mvt_d2.d2[i][i] - fd2).abs() < 5e-4,
            "3D MVT Dual2 d2[{i},{i}] vs FD: {} vs {fd2}",
            mvt_d2.d2[i][i]
        );
    }

    // 4D and 5D Student-t large-nu limit matches MVN.
    for d in [4_usize, 5] {
        let lo = vec![f64::NEG_INFINITY; d];
        let hi: Vec<f64> = (0..d).map(|i| 0.3 + 0.2 * (i as f64)).collect();
        let corr = DMatrix::from_fn(d, d, |i, j| if i == j { 1.0 } else { 0.35 });
        let p_mvn = mvn_rectangle_cdf(&lo, &hi, &corr, &cfg).unwrap();
        let p_mvt_inf = mvt_rectangle_cdf(&lo, &hi, &corr, 1e6, &cfg).unwrap();
        assert!(
            (p_mvn - p_mvt_inf).abs() < 1e-3,
            "d={d} MVT(nu=1e6) vs MVN: {p_mvt_inf} vs {p_mvn}"
        );
    }

    // Two-sided strictly positive rectangle (exercises upper-tail complement branch a_k > 0)
    // verified against central FD for Dual, Dual2, and ArenaTape.
    {
        let lo_pos = [0.5_f64, 0.4, 0.3];
        let hi_pos = [1.8_f64, 1.6, 1.5];
        let lo_d = [
            Dual::<4>::variable(lo_pos[0], 0),
            Dual::<4>::from_value(lo_pos[1]),
            Dual::<4>::from_value(lo_pos[2]),
        ];
        let hi_d = [
            Dual::<4>::variable(hi_pos[0], 1),
            Dual::<4>::variable(hi_pos[1], 2),
            Dual::<4>::from_value(hi_pos[2]),
        ];
        let dr = Dual::<4>::variable(0.35, 3);
        let c_d = DMatrix::from_row_slice(
            3,
            3,
            &[
                Dual::<4>::one(),
                dr,
                Dual::<4>::from_value(0.2),
                dr,
                Dual::<4>::one(),
                Dual::<4>::from_value(0.1),
                Dual::<4>::from_value(0.2),
                Dual::<4>::from_value(0.1),
                Dual::<4>::one(),
            ],
        );
        let pos_mvn = mvn_rectangle_cdf(&lo_d, &hi_d, &c_d, &cfg).unwrap();
        let (tv_val, tv_grad) =
            TapeScope::value_and_gradient(&[lo_pos[0], hi_pos[0], hi_pos[1], 0.35], |v| {
                let lo_t = [
                    v[0],
                    TapeVar::from_f64(lo_pos[1]),
                    TapeVar::from_f64(lo_pos[2]),
                ];
                let hi_t = [v[1], v[2], TapeVar::from_f64(hi_pos[2])];
                let c_t = DMatrix::from_row_slice(
                    3,
                    3,
                    &[
                        TapeVar::one(),
                        v[3],
                        TapeVar::from_f64(0.2),
                        v[3],
                        TapeVar::one(),
                        TapeVar::from_f64(0.1),
                        TapeVar::from_f64(0.2),
                        TapeVar::from_f64(0.1),
                        TapeVar::one(),
                    ],
                );
                mvn_rectangle_cdf(&lo_t, &hi_t, &c_t, &cfg).unwrap()
            });
        assert!((pos_mvn.val - tv_val).abs() < 1e-14);
        let p0 = [lo_pos[0], hi_pos[0], hi_pos[1], 0.35];
        let eval_pos = |p: &[f64; 4]| -> f64 {
            let lo = [p[0], lo_pos[1], lo_pos[2]];
            let hi = [p[1], p[2], hi_pos[2]];
            let c = DMatrix::from_row_slice(3, 3, &[1.0, p[3], 0.2, p[3], 1.0, 0.1, 0.2, 0.1, 1.0]);
            mvn_rectangle_cdf(&lo, &hi, &c, &cfg).unwrap()
        };
        for i in 0..4 {
            let mut pp = p0;
            let mut pm = p0;
            pp[i] += 1e-6;
            pm[i] -= 1e-6;
            let fd = (eval_pos(&pp) - eval_pos(&pm)) / 2e-6;
            assert!((pos_mvn.d[i] - fd).abs() < 1e-7);
            assert!((pos_mvn.d[i] - tv_grad[i]).abs() < 1e-13);
        }
    }

    // 5. Zero tape growth on Err for d >= 3 (non-SPD Cholesky failure, bad bounds, bad nu).
    let _guard = TapeScope::guard();
    let tv_a = TapeScope::with_active(|t| t.input(-0.5));
    let tv_b = TapeScope::with_active(|t| t.input(0.5));
    let tv_r = TapeScope::with_active(|t| t.input(0.9));
    let tv_r_neg = TapeScope::with_active(|t| t.input(-0.9));
    // Pairwise |rho| < 1 passes entry checks, but 3x3 matrix is indefinite (fails Cholesky!).
    let non_spd_3 = DMatrix::from_row_slice(
        3,
        3,
        &[
            TapeVar::one(),
            tv_r,
            tv_r,
            tv_r,
            TapeVar::one(),
            tv_r_neg,
            tv_r,
            tv_r_neg,
            TapeVar::one(),
        ],
    );
    let snap = TapeScope::with_active(|t| t.len());
    assert_eq!(
        mvn_rectangle_cdf(&[tv_a, tv_a, tv_a], &[tv_b, tv_b, tv_b], &non_spd_3, &cfg),
        Err(MvnExpmAaaError::NonSpdCorrelation)
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "mvn_rectangle_cdf must roll back tape on Cholesky Err"
    );
    assert_eq!(
        mvt_rectangle_cdf(
            &[tv_a, tv_a, tv_a],
            &[tv_b, tv_b, tv_b],
            &non_spd_3,
            4.0,
            &cfg
        ),
        Err(MvnExpmAaaError::NonSpdCorrelation)
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "mvt_rectangle_cdf must roll back tape on Cholesky Err"
    );
    let eye3_tv = DMatrix::from_fn(3, 3, |i, j| {
        if i == j {
            TapeVar::one()
        } else {
            TapeVar::zero()
        }
    });
    assert_eq!(
        mvn_rectangle_cdf(&[tv_b, tv_a, tv_a], &[tv_a, tv_b, tv_b], &eye3_tv, &cfg),
        Err(MvnExpmAaaError::InvalidBounds)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    assert_eq!(
        mvt_rectangle_cdf(
            &[tv_a, tv_a, tv_a],
            &[tv_b, tv_b, tv_b],
            &eye3_tv,
            -2.0,
            &cfg
        ),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
}

#[test]
fn aaa_no_runge_fallback_subnormal_weight_nan_prop_and_mvt_small_nu_frechet() {
    use ql_ad::Dual;
    use ql_math::{AaaRationalApproximant, MvnQmcConfig, mvt_rectangle_cdf, student_t_cdf};

    // 1. Large-grid non-smooth |x|: AaaRationalApproximant::new must keep the best
    // AAA rational fit instead of falling back to a degree-(n-1) Lagrange polynomial.
    let n = 25;
    let z: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let f: Vec<f64> = z.iter().map(|x| x.abs()).collect();
    let approx = AaaRationalApproximant::new(&z, &f).expect("AAA new on |x|");
    let dense_err = (0..=400)
        .map(|i| {
            let x = -1.0 + 2.0 * (i as f64) / 400.0;
            (approx.evaluate(x) - x.abs()).abs()
        })
        .fold(0.0_f64, f64::max);
    assert!(
        dense_err < 0.02,
        "AAA new on |x| must not trigger Runge blow-up: dense_err={dense_err}"
    );

    // 2. Subnormal support weight must not overflow w_j / w_k to 0 * inf = NaN at z_k.
    let subnormal = AaaRationalApproximant::try_new(
        vec![0.0, 1.0, 2.0],
        vec![1.5, 2.5, 3.5],
        vec![1e-310, 1.0, -1.0],
    )
    .expect("subnormal weight AAA");
    let at_support = subnormal.evaluate(0.0_f64);
    assert!(at_support.is_finite());
    assert!((at_support - 1.5).abs() < 1e-14);

    // 3. Single-support constant approximant must propagate NaN in primal and AD lanes.
    let constant = AaaRationalApproximant::new(&[0.0, 1.0, 2.0], &[3.0, 3.0, 3.0]).unwrap();
    assert!(constant.evaluate(f64::NAN).is_nan());
    let nan_lane = constant.evaluate(Dual {
        val: 0.5,
        d: [f64::NAN],
    });
    assert!(nan_lane.d[0].is_nan());

    // 4. Small-nu MVT radial scale underflow (chi2 == 0.0) must respect 1D Frechet upper bound.
    let nu = 0.002;
    let bound = 1e12;
    let p1 = student_t_cdf(bound, nu).unwrap() - student_t_cdf(-bound, nu).unwrap();
    let eye3 = DMatrix::identity(3, 3);
    let cfg = MvnQmcConfig {
        samples: 4096,
        max_samples: 4096,
        seed: 7,
        ..MvnQmcConfig::default()
    };
    let p3 = mvt_rectangle_cdf(&[-bound; 3], &[bound; 3], &eye3, nu, &cfg).unwrap();
    assert!(
        p3 <= p1 + 5e-3,
        "small-nu MVT must satisfy Frechet bound P3 <= P1: P3={p3}, P1={p1}"
    );
}

#[test]
fn aaa_overflow_svd_guard_wide_clustered_weight_scaling_and_mvt_1d_upper_tail() {
    use ql_ad::{Dual, Dual2, Real};
    use ql_math::{AaaRationalApproximant, MvnExpmAaaError, MvnQmcConfig};

    // (a) Overflowing divided differences must break cleanly without hanging in SVD,
    // and huge f values (~1e308) must not overflow f_mean.
    let z_div_ovf = [0.0, 1e-200, 1.0, 2.0, 3.0, 4.0];
    let f_div_ovf = [0.0, 1e150, 0.0, 0.0, 0.0, 0.0];
    let fit_deg3 = AaaRationalApproximant::fit(&z_div_ovf, &f_div_ovf, 1e-12, 3)
        .expect("overflowing Loewner entries must fall back cleanly without hanging");
    assert!(fit_deg3.eval_f64(1.0).is_finite());
    let fit_full = AaaRationalApproximant::fit(&z_div_ovf, &f_div_ovf, 1e-12, 5)
        .expect("small-grid overflowing Loewner must return cleanly");
    assert!(fit_full.eval_f64(1e-200).is_finite());
    // Force index 0 into `rem` while index 1 is in `support_idx`, directly producing
    // (f[0] - f[1]) / (z[0] - z[1]) = +inf in the Loewner matrix.
    let f_loewner_inf = [0.0, 1e150, -1e150, 0.0, 0.0, 0.0];
    let fit_inf = AaaRationalApproximant::fit(&z_div_ovf, &f_loewner_inf, 1e-12, 3)
        .expect("infinite Loewner entry must break cleanly to best without SVD hang");
    assert!(fit_inf.eval_f64(1.0).is_finite());

    let mut z_big_ovf = vec![0.0, 1e-200];
    z_big_ovf.extend((1..=14).map(|k| k as f64));
    let mut f_big_ovf = vec![0.0; z_big_ovf.len()];
    f_big_ovf[1] = 1e150;
    f_big_ovf[2] = -1e150;
    let fit_big = AaaRationalApproximant::fit(&z_big_ovf, &f_big_ovf, 1e-12, 10)
        .expect("n > 12 overflowing Loewner must fall back to best cleanly");
    assert!(fit_big.eval_f64(2.0).is_finite());

    let f_huge = [1e308, 1e308, 1e308, 1.5e308];
    let z_huge = [-1.0, 0.0, 1.0, 2.0];
    let fit_huge = AaaRationalApproximant::fit(&z_huge, &f_huge, 1e-12, 3)
        .expect("huge f values must not overflow f_mean");
    assert!(fit_huge.weights.iter().all(|w| w.is_finite()));
    assert!(((fit_huge.eval_f64(2.0) - 1.5e308) / 1.5e308).abs() < 1e-12);

    // (b) Wide [-1e308, 0.0, 1e308] grid (half-difference Lagrange weights) and
    // clustered n = 10 grid (never discard superior AAA best when Lagrange drops nodes).
    let z_wide = [-1e308, 0.0, 1e308];
    let f_wide_even = [1.0, 0.0, 1.0];
    let aaa_wide_even = AaaRationalApproximant::new(&z_wide, &f_wide_even)
        .expect("wide [-1e308, 0, 1e308] even grid");
    assert!(
        aaa_wide_even
            .weights
            .iter()
            .all(|w| w.is_finite() && *w != 0.0)
    );
    for (&zi, &fi) in z_wide.iter().zip(&f_wide_even) {
        assert!((aaa_wide_even.eval_f64(zi) - fi).abs() < 1e-12);
    }
    let wide_dual = aaa_wide_even.evaluate(Dual::<1>::variable(0.0, 0));
    assert!(wide_dual.all_lanes_finite() && wide_dual.val.abs() < 1e-12);

    let f_wide_lin = [-1e308, 0.0, 1e308];
    let aaa_wide_lin = AaaRationalApproximant::new(&z_wide, &f_wide_lin)
        .expect("wide [-1e308, 0, 1e308] linear grid");
    for (&zi, &fi) in z_wide.iter().zip(&f_wide_lin) {
        assert_eq!(aaa_wide_lin.eval_f64(zi), fi);
    }
    let wide_lin_d = aaa_wide_lin.evaluate(Dual::<1>::variable(1e308, 0));
    assert!(wide_lin_d.all_lanes_finite());
    assert_eq!(wide_lin_d.val, 1e308);
    assert!((wide_lin_d.d[0] - 1.0).abs() < 1e-12);

    // Clustered n = 10 grid: 5 nodes spaced by 1e-100 near 0 and 5 nodes on [0.2, 1.0].
    // Full Lagrange underflows weights at the 5 far nodes to 0.0 (exp(-921) = 0),
    // extrapolating the cluster tangent 11*x to err > 10.5 at x = 1.0; fit() must retain
    // AAA's superior `best`.
    let z_clust = [0.0, 1e-100, 2e-100, 3e-100, 4e-100, 0.2, 0.4, 0.6, 0.8, 1.0];
    let f_clust: Vec<f64> = z_clust.iter().map(|&x| (10.0 * x).sin() + x).collect();
    let aaa_clust = AaaRationalApproximant::new(&z_clust, &f_clust)
        .expect("clustered n=10 grid must retain superior AAA fit");
    let max_clust_err = z_clust
        .iter()
        .zip(&f_clust)
        .map(|(&zi, &fi)| (aaa_clust.eval_f64(zi) - fi).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_clust_err < 1.0,
        "clustered n=10 fit discarded superior AAA best: max_err={max_clust_err}"
    );
    assert!((aaa_clust.eval_f64(1.0) - f_clust[9]).abs() < 1.0);

    // (c) Exact power-of-two weight normalization in try_new and struct-literal evaluate:
    // r(x) = (1/x + 3/(x-1)) / (1/x + 1/(x-1)) = (4x - 1) / (2x - 1), r'(x) = -2 / (2x - 1)^2.
    for scale in [1e305_f64, 1e-310_f64, f64::from_bits(1)] {
        let from_try_new =
            AaaRationalApproximant::try_new(vec![0.0, 1.0], vec![1.0, 3.0], vec![scale, scale])
                .expect("try_new must rescale extreme weights");
        let max_w = from_try_new
            .weights
            .iter()
            .map(|w| w.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            (0.5..1.0).contains(&max_w),
            "normalized max |w| = {max_w} not in [0.5, 1.0) for scale={scale:e}"
        );
        let from_literal = AaaRationalApproximant {
            support_z: vec![0.0, 1.0],
            support_f: vec![1.0, 3.0],
            weights: vec![scale, scale],
        };
        for &approx in &[&from_try_new, &from_literal] {
            for &x in &[0.0_f64, 0.25, 2.0] {
                let exact_v = (4.0 * x - 1.0) / (2.0 * x - 1.0);
                let exact_d = -2.0 / ((2.0 * x - 1.0) * (2.0 * x - 1.0));
                let v = approx.eval_f64(x);
                assert!(
                    (v - exact_v).abs() < 1e-13,
                    "scale={scale:e} x={x}: got {v}, expected {exact_v}"
                );
                let d = approx.evaluate(Dual::<1>::variable(x, 0));
                assert!(
                    d.all_lanes_finite(),
                    "non-finite Dual for scale={scale:e} x={x}"
                );
                assert!(
                    (d.val - exact_v).abs() < 1e-13 && (d.d[0] - exact_d).abs() < 1e-12,
                    "scale={scale:e} x={x}: Dual=({}, {}), expected=({exact_v}, {exact_d})",
                    d.val,
                    d.d[0]
                );
            }
        }
    }

    // (d) mvt_rectangle_cdf d == 1 upper-tail symmetry flip eliminates 1 - 1 = 0 cancellation.
    let eye1 = DMatrix::from_element(1, 1, 1.0);
    let eye1_d = DMatrix::from_element(1, 1, Dual::<1>::from_value(1.0));
    let cfg = MvnQmcConfig::default();
    for nu in [1.0_f64, 5.0, 10.0] {
        let p = mvt_rectangle_cdf(&[1e5], &[f64::INFINITY], &eye1, nu, &cfg).unwrap();
        let expected = student_t_cdf(-1e5_f64, nu).unwrap();
        assert!(
            p > 0.0 && ((p - expected) / expected).abs() < 1e-14,
            "1D MVT upper tail nu={nu}: got {p:e}, expected {expected:e}"
        );
        let p_dual = mvt_rectangle_cdf(
            &[Dual::<1>::variable(1e5, 0)],
            &[Dual::<1>::from_value(f64::INFINITY)],
            &eye1_d,
            nu,
            &cfg,
        )
        .unwrap();
        let expected_d = student_t_cdf(-Dual::<1>::variable(1e5, 0), nu).unwrap();
        assert!(p_dual.all_lanes_finite());
        assert!(((p_dual.val - expected) / expected).abs() < 1e-14);
        assert!(
            p_dual.d[0] < 0.0 && ((p_dual.d[0] - expected_d.d[0]) / expected_d.d[0]).abs() < 1e-14,
            "1D MVT upper tail derivative nu={nu}: got {:e}, expected {:e}",
            p_dual.d[0],
            expected_d.d[0]
        );
    }
    let p_interval = mvt_rectangle_cdf(&[1e5], &[2e5], &eye1, 5.0, &cfg).unwrap();
    let expected_interval =
        student_t_cdf(-1e5_f64, 5.0).unwrap() - student_t_cdf(-2e5_f64, 5.0).unwrap();
    assert!(
        p_interval > 0.0 && ((p_interval - expected_interval) / expected_interval).abs() < 1e-14
    );

    // Infinite bounds with finite zero derivative lanes stay valid, while non-finite
    // derivative lanes on infinite bounds are rejected.
    let valid_inf = mvn_rectangle_cdf(
        &[Dual::<1>::from_value(f64::NEG_INFINITY)],
        &[Dual::<1>::variable(0.5, 0)],
        &eye1_d,
        &cfg,
    )
    .unwrap();
    assert!((valid_inf.val - norm_cdf(0.5_f64)).abs() < 1e-14);
    let bad_neg_inf = Dual {
        val: f64::NEG_INFINITY,
        d: [f64::NAN],
    };
    let bad_pos_inf = Dual {
        val: f64::INFINITY,
        d: [f64::INFINITY],
    };
    assert_eq!(
        mvn_rectangle_cdf(&[bad_neg_inf], &[Dual::<1>::from_value(0.5)], &eye1_d, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        mvt_rectangle_cdf(
            &[Dual::<1>::from_value(-0.5)],
            &[bad_pos_inf],
            &eye1_d,
            5.0,
            &cfg
        ),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    let eye1_d2 = DMatrix::from_element(1, 1, Dual2::<1>::from_value(1.0));
    let bad_d2_inf = Dual2 {
        val: f64::NEG_INFINITY,
        d1: [0.0],
        d2: [[f64::NAN]],
    };
    assert_eq!(
        mvn_rectangle_cdf(
            &[bad_d2_inf],
            &[Dual2::<1>::from_value(0.5)],
            &eye1_d2,
            &cfg
        ),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
}

#[test]
fn expm_overflow_returns_convergence_failed_and_rolls_back_tape() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_math::{expm_frechet1, expm_frechet2, expm_pade13, expm_real};

    // 1. f64 overflow: diag(800.0, 0.0) must not return Ok(NaN).
    let a = DMatrix::from_row_slice(2, 2, &[800.0_f64, 0.0, 0.0, 0.0]);
    assert_eq!(expm_pade13(&a), Err(MvnExpmAaaError::ConvergenceFailed));
    assert_eq!(expm_real(&a), Err(MvnExpmAaaError::ConvergenceFailed));

    // Frechet1 and Frechet2 also fail cleanly on overflow.
    let e = DMatrix::from_row_slice(2, 2, &[1.0_f64, 0.0, 0.0, 1.0]);
    let f = DMatrix::from_row_slice(2, 2, &[0.0_f64, 1.0, 0.0, 0.0]);
    assert_eq!(
        expm_frechet1(&a, &e),
        Err(MvnExpmAaaError::ConvergenceFailed)
    );
    assert_eq!(
        expm_frechet2(&a, &e, &f),
        Err(MvnExpmAaaError::ConvergenceFailed)
    );

    // 2. Dual<1> overflow in primal and in derivative lane.
    let a_dual = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::<1>::variable(800.0, 0),
            Dual::from_value(0.0),
            Dual::from_value(0.0),
            Dual::from_value(0.0),
        ],
    );
    assert_eq!(expm_real(&a_dual), Err(MvnExpmAaaError::ConvergenceFailed));

    let a_dual_deriv_ovf = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::<1> {
                val: 100.0,
                d: [1e300],
            },
            Dual::from_value(0.0),
            Dual::from_value(0.0),
            Dual::from_value(0.0),
        ],
    );
    assert_eq!(
        expm_real(&a_dual_deriv_ovf),
        Err(MvnExpmAaaError::ConvergenceFailed)
    );

    // 3. TapeVar overflow rolls back the active ArenaTape to its exact pre-call length.
    let guard = TapeScope::guard_with_capacity(512);
    let x = TapeScope::with_active(|t| t.input(800.0));
    let y = TapeScope::with_active(|t| t.input(0.0));
    let len_before = TapeScope::with_active(|t| t.len());
    for off_diagonal in [TapeVar::zero(), x] {
        let a_tv = DMatrix::from_row_slice(2, 2, &[x, off_diagonal, TapeVar::zero(), y]);
        assert_eq!(expm_real(&a_tv), Err(MvnExpmAaaError::ConvergenceFailed));
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    }
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn bivariate_student_t_exact_analytic_jet_dual_dual2_tapevar_and_edge_parity() {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    use ql_math::{bivariate_normal_cdf, bivariate_student_t_cdf};

    // 1. Exact analytical 1st and 2nd partials across interior, asymmetric, negative-rho,
    //    small-nu, near-|rho|->1, and large-nu regimes vs 4th-order central FD.
    let cases = [
        (0.6_f64, 0.8_f64, 0.35_f64, 5.0_f64, 1e-4_f64),
        (-0.4, 0.5, -0.25, 7.0, 1e-4),
        (1.2, -0.9, 0.65, 2.5, 1e-4),
        (-1.5, -0.7, -0.75, 1.5, 1e-4),
        (0.2, 0.3, 0.995, 5.0, 2e-5),
        (0.4, -0.4, -0.99, 4.0, 2e-5),
        (0.5, 0.7, 0.4, 1e6, 1e-4),
    ];

    for &(h0, k0, r0, nu, step) in &cases {
        let f = |h: f64, k: f64, r: f64| bivariate_student_t_cdf(h, k, r, nu).unwrap();
        let v0 = f(h0, k0, r0);

        // Dual<3> and Dual2<3> evaluations.
        let d1 = bivariate_student_t_cdf(
            Dual::<3>::variable(h0, 0),
            Dual::<3>::variable(k0, 1),
            Dual::<3>::variable(r0, 2),
            nu,
        )
        .unwrap();
        let d2 = bivariate_student_t_cdf(
            Dual2::<3>::variable(h0, 0),
            Dual2::<3>::variable(k0, 1),
            Dual2::<3>::variable(r0, 2),
            nu,
        )
        .unwrap();
        assert_eq!(d1.val, v0);
        assert_eq!(d2.val, v0);
        for i in 0..3 {
            assert!(
                (d1.d[i] - d2.d1[i]).abs() < 1e-14,
                "Dual vs Dual2 d1[{i}] mismatch at ({h0},{k0},{r0},nu={nu}): {} vs {}",
                d1.d[i],
                d2.d1[i]
            );
        }

        // 4th-order central FD for 1st partials, 2nd-order central FD for Hessian.
        let fd_grad = [
            (-f(h0 + 2.0 * step, k0, r0) + 8.0 * f(h0 + step, k0, r0) - 8.0 * f(h0 - step, k0, r0)
                + f(h0 - 2.0 * step, k0, r0))
                / (12.0 * step),
            (-f(h0, k0 + 2.0 * step, r0) + 8.0 * f(h0, k0 + step, r0) - 8.0 * f(h0, k0 - step, r0)
                + f(h0, k0 - 2.0 * step, r0))
                / (12.0 * step),
            (-f(h0, k0, r0 + 2.0 * step) + 8.0 * f(h0, k0, r0 + step) - 8.0 * f(h0, k0, r0 - step)
                + f(h0, k0, r0 - 2.0 * step))
                / (12.0 * step),
        ];
        for i in 0..3 {
            let tol = 1e-8 * (1.0 + fd_grad[i].abs());
            assert!(
                (d1.d[i] - fd_grad[i]).abs() < tol,
                "grad[{i}] at ({h0},{k0},{r0},nu={nu}): ad={} fd={}",
                d1.d[i],
                fd_grad[i]
            );
        }

        let hs = step * 2.0;
        let fd_hh = (f(h0 + hs, k0, r0) - 2.0 * v0 + f(h0 - hs, k0, r0)) / (hs * hs);
        let fd_kk = (f(h0, k0 + hs, r0) - 2.0 * v0 + f(h0, k0 - hs, r0)) / (hs * hs);
        let fd_rr = (f(h0, k0, r0 + hs) - 2.0 * v0 + f(h0, k0, r0 - hs)) / (hs * hs);
        let fd_hk = (f(h0 + hs, k0 + hs, r0) - f(h0 + hs, k0 - hs, r0) - f(h0 - hs, k0 + hs, r0)
            + f(h0 - hs, k0 - hs, r0))
            / (4.0 * hs * hs);
        let fd_hr = (f(h0 + hs, k0, r0 + hs) - f(h0 + hs, k0, r0 - hs) - f(h0 - hs, k0, r0 + hs)
            + f(h0 - hs, k0, r0 - hs))
            / (4.0 * hs * hs);
        let fd_kr = (f(h0, k0 + hs, r0 + hs) - f(h0, k0 + hs, r0 - hs) - f(h0, k0 - hs, r0 + hs)
            + f(h0, k0 - hs, r0 - hs))
            / (4.0 * hs * hs);
        let fd_hess = [
            [fd_hh, fd_hk, fd_hr],
            [fd_hk, fd_kk, fd_kr],
            [fd_hr, fd_kr, fd_rr],
        ];
        for i in 0..3 {
            for j in 0..3 {
                let tol = 5e-4 * (1.0 + fd_hess[i][j].abs());
                assert!(
                    (d2.d2[i][j] - fd_hess[i][j]).abs() < tol,
                    "hess[{i}][{j}] at ({h0},{k0},{r0},nu={nu}): ad={} fd={}",
                    d2.d2[i][j],
                    fd_hess[i][j]
                );
            }
        }

        // Exact symmetry under (h, k) swap across Dual2.
        let d2_swap = bivariate_student_t_cdf(
            Dual2::<3>::variable(k0, 1),
            Dual2::<3>::variable(h0, 0),
            Dual2::<3>::variable(r0, 2),
            nu,
        )
        .unwrap();
        assert!((d2.val - d2_swap.val).abs() < 1e-13);
        for i in 0..3 {
            assert!((d2.d1[i] - d2_swap.d1[i]).abs() < 1e-13);
            for j in 0..3 {
                assert!((d2.d2[i][j] - d2_swap.d2[i][j]).abs() < 1e-12);
            }
        }

        // TapeVar reverse-AD parity.
        let guard = TapeScope::guard_with_capacity(256);
        let h_tv = TapeScope::with_active(|t| t.input(h0));
        let k_tv = TapeScope::with_active(|t| t.input(k0));
        let r_tv = TapeScope::with_active(|t| t.input(r0));
        let out_tv = bivariate_student_t_cdf(h_tv, k_tv, r_tv, nu).unwrap();
        let g = TapeScope::gradient_from(out_tv);
        assert!((g.gradient(h_tv) - d1.d[0]).abs() < 1e-14);
        assert!((g.gradient(k_tv) - d1.d[1]).abs() < 1e-14);
        assert!((g.gradient(r_tv) - d1.d[2]).abs() < 1e-14);
        drop(guard.stop());
    }

    // 2. Asymptotic Gaussian limit (nu = 1e9 and nu = 1e200): val, d1, d2 match bivariate_normal_cdf.
    for nu in [1e9_f64, 1e200_f64] {
        let hd = Dual2::<3>::variable(0.55, 0);
        let kd = Dual2::<3>::variable(-0.35, 1);
        let rd = Dual2::<3>::variable(0.45, 2);
        let t_out = bivariate_student_t_cdf(hd, kd, rd, nu).unwrap();
        let n_out = bivariate_normal_cdf(hd, kd, rd);
        assert!(t_out.all_lanes_finite());
        let tol = (100.0 / nu).max(1e-11);
        assert!((t_out.val - n_out.val).abs() < tol);
        for i in 0..3 {
            assert!((t_out.d1[i] - n_out.d1[i]).abs() < tol);
            for j in 0..3 {
                assert!((t_out.d2[i][j] - n_out.d2[i][j]).abs() < tol);
            }
        }
    }

    // 3. Tape rollback on out-of-domain |rho| >= 1.0 and nu <= 0.0.
    let guard = TapeScope::guard_with_capacity(128);
    let h_tv = TapeScope::with_active(|t| t.input(0.3));
    let k_tv = TapeScope::with_active(|t| t.input(0.4));
    let r_bad = TapeScope::with_active(|t| t.input(1.0));
    let len_before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        bivariate_student_t_cdf(h_tv, k_tv, r_bad, 5.0),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    let r_ok = TapeScope::with_active(|t| t.input(0.2));
    let len_before2 = TapeScope::with_active(|t| t.len());
    assert_eq!(
        bivariate_student_t_cdf(h_tv, k_tv, r_ok, 0.0),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before2);
    drop(guard.stop());

    // 4. Extreme-nu / extreme-x Student-t tail AD safety (nu > 1e300, 1e150 < |x| <= sqrt(nu)):
    //    both univariate and bivariate Dual2 / TapeVar must return exact 0 derivatives without
    //    spurious +inf overflow or false O(1) density.
    let extreme_cases = [
        (2.0_f64.powi(500), 2.0_f64.powi(1000)),
        (-2.0_f64.powi(500), 2.0_f64.powi(1000)),
        (1.5e150_f64, 4.0e300_f64),
        (-1.5e150_f64, 4.0e300_f64),
    ];
    for (x0, nu_big) in extreme_cases {
        let expected_val = if x0 > 0.0 { 1.0 } else { 0.0 };
        let u_d2 = student_t_cdf(Dual2::<1>::variable(x0, 0), nu_big).unwrap();
        assert!(u_d2.all_lanes_finite());
        assert_eq!(u_d2.val, expected_val);
        assert_eq!(u_d2.d1[0], 0.0);
        assert_eq!(u_d2.d2[0][0], 0.0);

        let guard = TapeScope::guard_with_capacity(64);
        let x_tv = TapeScope::with_active(|t| t.input(x0));
        let u_tv = student_t_cdf(x_tv, nu_big).unwrap();
        let g = TapeScope::gradient_from(u_tv);
        assert_eq!(u_tv.val(), expected_val);
        assert_eq!(g.gradient(x_tv), 0.0);
        drop(guard.stop());

        let b_d2 = bivariate_student_t_cdf(
            Dual2::<3>::variable(x0, 0),
            Dual2::<3>::variable(0.35, 1),
            Dual2::<3>::variable(0.45, 2),
            nu_big,
        )
        .unwrap();
        assert!(b_d2.all_lanes_finite());
        assert_eq!(b_d2.d1[0], 0.0);
        assert_eq!(b_d2.d2[0][0], 0.0);
        assert_eq!(b_d2.d2[0][1], 0.0);
        assert_eq!(b_d2.d2[0][2], 0.0);
    }

    // 5. Subnormal and tiny nu > 0 regression: no NaN/pole/underflow in univariate or bivariate Dual2.
    for nu_tiny in [f64::from_bits(1), 1e-323_f64, 1e-310_f64, f64::MIN_POSITIVE] {
        for x0 in [0.0_f64, 1e-165, 1e-100, 1.0, -1.0, 1e300] {
            let u = student_t_cdf(Dual2::<1>::variable(x0, 0), nu_tiny).unwrap();
            assert!(
                u.all_lanes_finite(),
                "non-finite student_t_cdf at nu={nu_tiny:e}, x={x0:e}: {u:?}"
            );
            assert!((0.0..=1.0).contains(&u.val));
        }
        let b1 = bivariate_student_t_cdf(
            Dual2::<3>::variable(0.0, 0),
            Dual2::<3>::variable(1.0, 1),
            Dual2::<3>::variable(0.3, 2),
            nu_tiny,
        )
        .unwrap();
        assert!(b1.all_lanes_finite(), "b1 non-finite at nu={nu_tiny:e}");
        let lim_03 = 0.25 + 0.3_f64.asin() / std::f64::consts::TAU;
        assert!(
            (b1.val - lim_03).abs() < 1e-12,
            "b1 small-nu limit mismatch at nu={nu_tiny:e}: {} vs {lim_03}",
            b1.val
        );
        let b2 = bivariate_student_t_cdf(
            Dual2::<3>::variable(1.0, 0),
            Dual2::<3>::variable(0.0, 1),
            Dual2::<3>::variable(0.3, 2),
            nu_tiny,
        )
        .unwrap();
        assert!(b2.all_lanes_finite(), "b2 non-finite at nu={nu_tiny:e}");
        assert!((b2.val - lim_03).abs() < 1e-12);
        let b_big_h = bivariate_student_t_cdf(
            Dual2::<3>::variable(1e200, 0),
            Dual2::<3>::variable(0.0, 1),
            Dual2::<3>::variable(0.3, 2),
            nu_tiny,
        )
        .unwrap();
        assert!(b_big_h.all_lanes_finite());
        let expected_grho = 1.0 / (std::f64::consts::TAU * (1.0 - 0.09_f64).sqrt());
        assert!((b_big_h.d1[2] - expected_grho).abs() < 1e-12);
    }
    let r_near1 = 1.0 - 1e-16_f64;
    let b_near1 = bivariate_student_t_cdf(0.2_f64, 0.4_f64, r_near1, f64::MIN_POSITIVE).unwrap();
    let lim_near1 = 0.25 + r_near1.asin() / std::f64::consts::TAU;
    assert!(
        (b_near1 - lim_near1).abs() < 1e-12,
        "b_near1 mismatch: {b_near1} vs {lim_near1}"
    );
    let b_neg = bivariate_student_t_cdf(-1.0_f64, -0.5_f64, -0.4_f64, 1e-35_f64).unwrap();
    assert!((b_neg - (0.25 + (-0.4_f64).asin() / std::f64::consts::TAU)).abs() < 1e-12);
    for &(h0, k0, r0) in &[(0.4, 0.7, 0.35), (0.4, 0.7, -0.35), (-0.8, 0.3, 0.5)] {
        let p_lo = bivariate_student_t_cdf(h0, k0, r0, 0.5 - 1e-7).unwrap();
        let p_hi = bivariate_student_t_cdf(h0, k0, r0, 0.5 + 1e-7).unwrap();
        assert!(
            (p_lo - p_hi).abs() < 1e-6,
            "nu=0.5 splice discontinuity at ({h0},{k0},{r0}): {p_lo} vs {p_hi}"
        );
    }
    // 6. Extreme |h|, |k| > 0.5 * f64::MAX must not overflow b ± a or dh/dk.
    let p_huge_neg = bivariate_student_t_cdf(-1e308_f64, -1e308_f64, -0.3_f64, 1e-300_f64).unwrap();
    let lim_m03 = 0.25 + (-0.3_f64).asin() / std::f64::consts::TAU;
    assert!((p_huge_neg - lim_m03).abs() < 1e-12);
    let p_huge_cross = bivariate_student_t_cdf(-1e308_f64, -1e308_f64, 0.3_f64, 1e-4_f64).unwrap();
    assert!(p_huge_cross.is_finite() && p_huge_cross > 0.0 && p_huge_cross < 0.5);
    let jet_huge = bivariate_student_t_cdf(
        Dual2::<3>::variable(1e308, 0),
        Dual2::<3>::variable(-1e308, 1),
        Dual2::<3>::variable(0.9, 2),
        1e-200,
    )
    .unwrap();
    assert!(jet_huge.all_lanes_finite());
    let s09 = (1.0 - 0.81_f64).sqrt();
    let exp_grho = 1.0 / (std::f64::consts::TAU * s09);
    assert!((jet_huge.d1[2] - exp_grho).abs() < 1e-12);
    assert!((jet_huge.d2[2][2] - (0.9 * exp_grho / (1.0 - 0.81))).abs() < 1e-10);
}

#[test]
fn student_t_and_rectangle_preclamp_finiteness_and_tape_rollback() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_math::bivariate_student_t_cdf;

    // 1. Pre-clamp finiteness checks reject non-finite derivative lanes even when the primal
    //    hits the [0, 1] clamp boundary in 1D/2D/3D MVN and MVT rectangles.
    let cfg = MvnQmcConfig::with_samples(128);

    // 1D MVT: huge d1 overflows d2 on a wide [-20, 20] interval whose primal is ~1.0.
    let lo_1d = [Dual2::<1> {
        val: -20.0,
        d1: [1e200],
        d2: [[0.0]],
    }];
    let hi_1d = [Dual2::<1> {
        val: 20.0,
        d1: [1e200],
        d2: [[0.0]],
    }];
    let eye1 = DMatrix::from_element(1, 1, Dual2::<1>::from_value(1.0));
    assert_eq!(
        mvt_rectangle_cdf(&lo_1d, &hi_1d, &eye1, 5.0, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );

    // 2D MVN & MVT: huge derivative seed on near-singular correlation overflows d/drho
    // on a tight rectangle near 0 where clamping to [0, 1] would otherwise erase Inf/NaN.
    let lo_2d = [Dual::<1>::from_value(0.0), Dual::from_value(0.0)];
    let hi_2d = [Dual::<1>::from_value(1e-15), Dual::from_value(1e-15)];
    let rho_overflow = Dual::<1> {
        val: 1.0 - 1e-14,
        d: [1e308],
    };
    let corr2 = DMatrix::from_row_slice(
        2,
        2,
        &[
            Dual::from_value(1.0),
            rho_overflow,
            rho_overflow,
            Dual::from_value(1.0),
        ],
    );
    assert_eq!(
        mvn_rectangle_cdf(&lo_2d, &hi_2d, &corr2, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        mvt_rectangle_cdf(&lo_2d, &hi_2d, &corr2, 5.0, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );

    // 3D Genz SOV QMC: overflowing second-order derivative on a wide box must fail pre-clamp.
    let lo_3d = [
        Dual2::<1> {
            val: -1.0,
            d1: [1e200],
            d2: [[0.0]],
        },
        Dual2::from_value(-8.0),
        Dual2::from_value(-8.0),
    ];
    let hi_3d = [
        Dual2::<1> {
            val: 1.0,
            d1: [1e200],
            d2: [[0.0]],
        },
        Dual2::from_value(8.0),
        Dual2::from_value(8.0),
    ];
    let eye3 = DMatrix::from_fn(3, 3, |i, j| {
        if i == j {
            Dual2::<1>::from_value(1.0)
        } else {
            Dual2::from_value(0.0)
        }
    });
    assert_eq!(
        mvn_rectangle_cdf(&lo_3d, &hi_3d, &eye3, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );
    assert_eq!(
        mvt_rectangle_cdf(&lo_3d, &hi_3d, &eye3, 5.0, &cfg),
        Err(MvnExpmAaaError::NonFiniteInput)
    );

    // 2. TapeVar rollback & zero tape poisoning across 1st- and 2nd-order scopes.
    for hess_mode in [false, true] {
        let guard = if hess_mode {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard_with_capacity(256)
        };
        let x_ok = TapeScope::with_active(|t| t.input(0.35));
        let y_ok = TapeScope::with_active(|t| t.input(-0.25));
        let r_ok = TapeScope::with_active(|t| t.input(0.4));
        let r_bad = TapeScope::with_active(|t| t.input(1.0));
        let len_before = TapeScope::with_active(|t| t.len());

        assert_eq!(
            student_t_cdf(x_ok, f64::NAN),
            Err(MvnExpmAaaError::NonFiniteInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        assert_eq!(
            bivariate_student_t_cdf(x_ok, y_ok, r_bad, 5.0),
            Err(MvnExpmAaaError::NonFiniteInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        let corr_bad = DMatrix::from_row_slice(
            2,
            2,
            &[TapeVar::from_f64(1.0), r_bad, r_bad, TapeVar::from_f64(1.0)],
        );
        assert_eq!(
            mvt_rectangle_cdf(
                &[TapeVar::from_f64(-1.0), TapeVar::from_f64(-1.0)],
                &[x_ok, y_ok],
                &corr_bad,
                5.0,
                &cfg,
            ),
            Err(MvnExpmAaaError::NonSpdCorrelation)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        let corr_ok = DMatrix::from_row_slice(
            2,
            2,
            &[TapeVar::from_f64(1.0), r_ok, r_ok, TapeVar::from_f64(1.0)],
        );
        assert_eq!(
            mvt_rectangle_cdf(
                &[TapeVar::from_f64(-1.0), TapeVar::from_f64(-1.0)],
                &[x_ok, y_ok],
                &corr_ok,
                f64::NAN,
                &cfg,
            ),
            Err(MvnExpmAaaError::NonFiniteInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        // Subsequent valid evaluation on the same tape remains clean and matches Dual2.
        let out_tv = bivariate_student_t_cdf(x_ok, y_ok, r_ok, 5.0).unwrap();
        let ref_d2 = bivariate_student_t_cdf(
            Dual2::<3>::variable(0.35, 0),
            Dual2::<3>::variable(-0.25, 1),
            Dual2::<3>::variable(0.4, 2),
            5.0,
        )
        .unwrap();
        let tape = guard.stop().unwrap();
        if hess_mode {
            let (v, g, h) = tape.value_grad_and_hessian(&out_tv, &[x_ok, y_ok, r_ok]);
            assert!((v - ref_d2.val).abs() < 1e-13);
            for i in 0..3 {
                assert!((g[i] - ref_d2.d1[i]).abs() < 1e-12);
                for j in 0..3 {
                    assert!((h[i][j] - ref_d2.d2[i][j]).abs() < 1e-11);
                }
            }
        } else {
            let g = tape.gradient_from(out_tv);
            assert!((out_tv.val() - ref_d2.val).abs() < 1e-13);
            assert!((g.gradient(x_ok) - ref_d2.d1[0]).abs() < 1e-12);
            assert!((g.gradient(y_ok) - ref_d2.d1[1]).abs() < 1e-12);
            assert!((g.gradient(r_ok) - ref_d2.d1[2]).abs() < 1e-12);
        }
    }
}

// Exercise the same conditional increment in 1D, exact bivariate and QMC paths.
#[test]
fn rectangle_thin_intervals_keep_mass_bounds_and_curvature() {
    use ql_ad::Dual2;
    use ql_math::norm_pdf;
    let cfg = MvnQmcConfig::with_samples(128);
    let z = Dual2::<2>::from_value;
    let w = 1e-20;
    for d in 1..=3 {
        let c = DMatrix::from_fn(d, d, |i, j| z(if i == j { 1. } else { 0. }));
        let mut lo = vec![z(f64::NEG_INFINITY); d];
        let mut hi = vec![z(f64::INFINITY); d];
        lo[d - 1] = z(0.);
        hi[d - 1] = Dual2::variable(w, 0);
        let x = mvn_rectangle_cdf(&lo, &hi, &c, &cfg).unwrap();
        assert!((x.val / w - norm_pdf(0.)).abs() < 2e-14, "{d} {x:?}");
        assert!((x.d1[0] - norm_pdf(0.)).abs() < 2e-14);
        assert!((x.d2[0][0] / w + norm_pdf(0.)).abs() < 2e-14);
        if d < 3 {
            let t = mvt_rectangle_cdf(&lo, &hi, &c, 1., &cfg).unwrap();
            assert!(
                (t.val / w - std::f64::consts::FRAC_1_PI).abs() < 2e-14,
                "{d} {t:?}"
            );
        }
        if d > 1 {
            lo[0] = z(0.);
            hi[0] = Dual2::variable(w, 1);
            let xy = mvn_rectangle_cdf(&lo, &hi, &c, &cfg).unwrap();
            let pdf = std::f64::consts::TAU.recip();
            assert!((xy.val / (w * w) - pdf).abs() < 2e-14, "{d} {xy:?}");
            assert!((xy.d2[0][1] - pdf).abs() < 2e-14);
            if d == 2 {
                let t = mvt_rectangle_cdf(&lo, &hi, &c, 5., &cfg).unwrap();
                assert!((t.val / (w * w) - pdf).abs() < 2e-14, "{t:?}");
                assert!((t.d2[0][1] - pdf).abs() < 2e-14);
            }
        }
    }
}

#[test]
fn rectangle_upper_tails_and_student_power_law() {
    use ql_ad::Dual2;
    use ql_math::{bivariate_student_t_cdf, norm_pdf};
    let cfg = MvnQmcConfig::default();
    let z = Dual2::<2>::from_value;
    let c = DMatrix::from_fn(2, 2, |i, j| z(if i == j { 1. } else { 0. }));
    let x = Dual2::variable(7., 0);
    let y = Dual2::variable(8., 1);
    let mass = mvn_rectangle_cdf(&[x, y], &[z(f64::INFINITY); 2], &c, &cfg).unwrap();
    assert!((mass.val / (norm_cdf(-7.) * norm_cdf(-8.)) - 1.).abs() < 1e-13);
    assert!((mass.d1[0] / (norm_pdf(7.) * norm_cdf(-8.)) + 1.).abs() < 1e-13);
    assert!((mass.d2[0][1] / (norm_pdf(7.) * norm_pdf(8.)) - 1.).abs() < 1e-13);

    // Independent 70-digit integration of the conditional t(ν+1) law.
    let t = bivariate_student_t_cdf(
        3.9189647212489866,
        0.2890243423987595,
        0.09286958955079605,
        0.5,
    )
    .unwrap();
    assert!((t - 0.498_937_731_122_161_4).abs() < 2e-14);
    for rho in [1_f64.next_down(), -1_f64.next_down()] {
        let x = bivariate_student_t_cdf(-5., -5_f64.next_up(), rho, 5.).unwrap();
        let y = bivariate_student_t_cdf(-5., 5_f64.next_up(), -rho, 5.).unwrap();
        assert!((x + y - student_t_cdf(-5., 5.).unwrap()).abs() < 1e-15);
    }
    // In polar coordinates for the bivariate t(2), P(R>r)=2/(2+r²).
    // For z > 0, integrate over angle 0..π/4 with cutoff z/sin(angle).
    let expected = (std::f64::consts::FRAC_PI_2 - 1.) / std::f64::consts::TAU;
    for a in [1e10, 1e20, 1e100] {
        let t = bivariate_student_t_cdf(-a, -a, 0., 2.).unwrap();
        assert!(((t * a) * a - expected).abs() < 1e-13, "{a} {t}");
        let u = mvt_rectangle_cdf(
            &[a; 2],
            &[f64::INFINITY; 2],
            &DMatrix::identity(2, 2),
            2.,
            &cfg,
        )
        .unwrap();
        assert_eq!(u, t);
    }
}

#[test]
fn student_joint_upper_tail_preserves_the_threshold_at_zero() {
    use ql_ad::Dual2;
    let c = Dual2::<2>::from_value;
    let inf = c(f64::INFINITY);
    let corr = DMatrix::from_fn(2, 2, |i, j| c(if i == j { 1. } else { -0.99 }));
    let cfg = MvnQmcConfig::default();
    // Integrate t_ν(x) P(Y>0 | X=x) using the conditional t_(ν+1)
    // law. The mixed derivative is the joint density at the corner.
    for (nu, a, price, dx, dy, dxy) in [
        (
            200.,
            10.,
            2.303513514749119e-146,
            -4.432421912595885e-145,
            -4.388553524200903e-145,
            8.485017649593995e-144,
        ),
        (
            10000.,
            3.9,
            3.708_906_593_928_11e-165,
            -6.770190979447812e-163,
            -6.702679419734762e-163,
            1.2220330027706539e-160,
        ),
    ] {
        let lo = [Dual2::variable(a, 0), Dual2::variable(0., 1)];
        let m = mvt_rectangle_cdf(&lo, &[inf; 2], &corr, nu, &cfg).unwrap();
        for (x, y) in [
            (m.val, price),
            (m.d1[0], dx),
            (m.d1[1], dy),
            (m.d2[0][1], dxy),
        ] {
            assert!((x / y - 1.).abs() < 1e-10, "ν={nu}, {x:e} vs {y:e}");
        }
    }
}

#[test]
fn rectangle_sov_uses_the_conditional_quantile_through_deep_tails() {
    use ql_math::bivariate_normal_cdf;
    let cfg = MvnQmcConfig::with_samples(4096);
    let inf = f64::INFINITY;
    let c = DMatrix::from_row_slice(3, 3, &[1., 0.5, 0., 0.5, 1., 0., 0., 0., 1.]);
    let p = mvn_rectangle_cdf(&[30., -inf, -inf], &[inf, 14., inf], &c, &cfg).unwrap();
    let expected = bivariate_normal_cdf(-30., 14., -0.5);
    assert!((p / expected - 1.).abs() < 5e-4, "{p:e} vs {expected:e}");
    let narrow = mvn_rectangle_cdf(&[-inf, 0., -inf], &[inf, 1e-20, inf], &c, &cfg).unwrap();
    assert!(
        (narrow / 1e-20 - ql_math::norm_pdf(0.)).abs() < 5e-4,
        "{narrow:e}"
    );
}

#[test]
fn rectangle_accepts_small_positive_pivots_and_rejects_both_bad_triangles() {
    let cfg = MvnQmcConfig::with_samples(128);
    for r in [1_f64.next_down(), -1_f64.next_down()] {
        let c = DMatrix::from_row_slice(3, 3, &[1., r, 0., r, 1., 0., 0., 0., 1.]);
        let p = mvn_rectangle_cdf(&[f64::NEG_INFINITY; 3], &[0.; 3], &c, &cfg).unwrap();
        let expected = 0.125 + r.asin() / (2. * std::f64::consts::TAU);
        assert!((p - expected).abs() < 1e-7);
    }
    for r in [-0.5, -0.5_f64.next_up()] {
        let c = DMatrix::from_fn(3, 3, |i, j| if i == j { 1. } else { r });
        assert_eq!(
            mvn_rectangle_cdf(&[f64::NEG_INFINITY; 3], &[0.; 3], &c, &cfg),
            Err(MvnExpmAaaError::NonSpdCorrelation)
        );
    }
    let bad = DMatrix::from_row_slice(2, 2, &[1., 1. - 1e-12, 1. + 1e-12, 1.]);
    let r = 1_f64.next_down();
    let singular = DMatrix::from_row_slice(2, 2, &[r, r, r, r]);
    for c in [bad.clone(), bad.transpose(), singular] {
        assert_eq!(
            mvn_rectangle_cdf(&[-1.; 2], &[1.; 2], &c, &cfg),
            Err(MvnExpmAaaError::NonSpdCorrelation)
        );
        assert_eq!(
            mvt_rectangle_cdf(&[-1.; 2], &[1.; 2], &c, 3., &cfg),
            Err(MvnExpmAaaError::NonSpdCorrelation)
        );
    }
}

// The Cauchy kernel is regular on an adjacent pair of power-law thresholds.
#[test]
fn student_rectangles_keep_local_tail_and_diffuse_law_mass() {
    use ql_ad::Dual2;
    let cfg = MvnQmcConfig::default();
    let x = 1e10_f64;
    let w = x.next_up() - x;
    let one = DMatrix::identity(1, 1);
    let at_x = mvt_rectangle_cdf(&[x], &[x.next_up()], &one, 1., &cfg).unwrap();
    let expected = w / (std::f64::consts::PI * (1. + x * x));
    assert!((at_x / expected - 1.).abs() < 1e-13);
    let pair = mvt_rectangle_cdf(
        &[x; 2],
        &[x.next_up(); 2],
        &DMatrix::identity(2, 2),
        1.,
        &cfg,
    )
    .unwrap();
    let expected = w * w / (std::f64::consts::TAU * (1. + 2. * x * x).powf(1.5));
    assert!((pair / expected - 1.).abs() < 1e-13);

    // Divide the densities by ν before taking ν ↓ 0. On [1,2] they
    // converge to 1/(2x) and 1/(2π(x²+y²)) for ρ=0.
    let df = 1e-20;
    let marginal = mvt_rectangle_cdf(&[1.], &[2.], &one, df, &cfg).unwrap();
    assert!((marginal / df - 0.5 * std::f64::consts::LN_2).abs() < 2e-13);
    let z = Dual2::<2>::from_value;
    let v = Dual2::<2>::variable;
    let rho = v(0., 0);
    let c = DMatrix::from_row_slice(2, 2, &[z(1.), rho, rho, z(1.)]);
    let p = mvt_rectangle_cdf(&[z(1.); 2], &[v(2., 1), z(2.)], &c, df, &cfg).unwrap();
    assert!((p.val / df - 0.036_813_584_524_095_04).abs() < 5e-13);
    assert!((p.d1[0] / df - 0.035_514_399_210_736_48).abs() < 5e-13);
    assert!((p.d1[1] / df - 0.025_604_095_587_391_68).abs() < 5e-13);
    assert!((p.d2[0][1] / df - 0.15 / std::f64::consts::TAU).abs() < 5e-13);
}

#[test]
fn unrestricted_coordinates_project_to_the_exact_marginal_after_validation() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    let c = Dual2::<1>::from_value;
    let inf = c(f64::INFINITY);
    let eye = DMatrix::from_fn(4, 4, |i, j| c(if i == j { 1. } else { 0.35 }));
    let cfg = MvnQmcConfig::with_samples(64);
    let a = Dual2::variable(1., 0);
    for (lo, hi) in [(1., 2.), (1e10, 2e10)] {
        let l = [-inf, a * lo, -inf, -inf];
        let h = [inf, a * hi, inf, inf];
        for nu in [1e-20, 2., 5.] {
            let x = mvt_rectangle_cdf(&l, &h, &eye, nu, &cfg).unwrap();
            let y = mvt_rectangle_cdf(
                &l[1..2],
                &h[1..2],
                &DMatrix::from_element(1, 1, c(1.)),
                nu,
                &cfg,
            )
            .unwrap();
            assert_eq!((x.val, x.d1, x.d2), (y.val, y.d1, y.d2));
        }
        let x = mvn_rectangle_cdf(&l, &h, &eye, &cfg).unwrap();
        let y = mvn_rectangle_cdf(
            &l[1..2],
            &h[1..2],
            &DMatrix::from_element(1, 1, c(1.)),
            &cfg,
        )
        .unwrap();
        assert_eq!((x.val, x.d1, x.d2), (y.val, y.d1, y.d2));
    }
    let mut invalid = eye;
    invalid[(0, 2)] = c(-0.99);
    invalid[(2, 0)] = c(-0.99);
    assert_eq!(
        mvn_rectangle_cdf(&[-inf; 4], &[inf; 4], &invalid, &cfg),
        Err(MvnExpmAaaError::NonSpdCorrelation)
    );
    let (price, grad) = TapeScope::value_and_gradient(&[0.35, 0.2], |r| {
        let num = TapeVar::from_f64;
        let matrix = DMatrix::from_fn(3, 3, |i, j| {
            if i == j {
                num(1.)
            } else if i == 1 || j == 1 {
                r[1]
            } else {
                r[0]
            }
        });
        mvt_rectangle_cdf(
            &[num(f64::NEG_INFINITY); 3],
            &[num(0.), num(f64::INFINITY), num(0.)],
            &matrix,
            2.,
            &cfg,
        )
        .unwrap()
    });
    assert!((price - (-0.35_f64).acos() / std::f64::consts::TAU).abs() < 2e-15);
    assert!(
        (grad[0] - 1. / (std::f64::consts::TAU * (1. - 0.35_f64.powi(2)).sqrt())).abs() < 2e-15
    );
    assert_eq!(grad[1], 0.);
}

#[test]
fn student_t_radial_tails_retain_cube_probabilities_and_active_bounds() {
    use ql_ad::Dual2;
    let cfg = MvnQmcConfig::with_samples(16_384);
    let v = Dual2::<1>::variable(1., 0);
    let eye = DMatrix::from_fn(3, 3, |i, j| Dual2::from_value(if i == j { 1. } else { 0. }));
    // Independent tensor Gauss–Legendre integration of the trivariate
    // density on [a,2a]³ and its first two derivatives under dilation.
    for (nu, a, p, delta, gamma) in [
        (1e-20, 1., 4.723_982_025_066_875e-23, 0., 0.),
        (2., 1e120, 4.621_745_241_625_556e-243, -2., 6.),
        (5., 1e10, 3.223_980_123_063_581e-52, -5., 30.),
        (20., 1e10, 5.132_022_117_952_61e-195, -20., 420.),
    ] {
        let m = mvt_rectangle_cdf(&[v * a; 3], &[v * (2. * a); 3], &eye, nu, &cfg).unwrap();
        for (x, y) in [
            (m.val / p, 1.),
            (m.d1[0] / p, delta),
            (m.d2[0][0] / p, gamma),
        ] {
            assert!(
                (x - y).abs() < 5e-6 * (1. + y.abs()),
                "ν={nu}, a={a} {x} vs {y}"
            );
        }
    }
}

#[test]
fn distant_student_boxes_do_not_skip_the_radius_with_large_shape_or_negative_correlation() {
    let cfg = MvnQmcConfig::with_samples(16_384);
    // Tensor quadrature of the trivariate density on [a, 2a]^3.
    for (nu, a, r, exact, tol) in [
        (2049., 20., 0., 1.209_977_780_228e-210, 1e-7),
        (10000., 20., 0., 7.583_891_319e-252, 1e-7),
        (50., 3.9, -0.4, 3.869_023_664_339e-23, 0.002),
        (1000., 50., 0.9, 6.129_041_018_849e-287, 0.002),
        (200., 100., 0.6, 6.030_486_390_983e-188, 0.002),
        (2049., 10., -0.4, 7.173_727_222_619e-251, 0.002),
    ] {
        let c = DMatrix::from_fn(3, 3, |i, j| if i == j { 1. } else { r });
        let p = mvt_rectangle_cdf(&[a; 3], &[2. * a; 3], &c, nu, &cfg).unwrap();
        assert!(
            (p / exact - 1.).abs() < tol,
            "ν={nu}, ρ={r}, {p:e} vs {exact:e}"
        );
    }
}

#[test]
fn distant_correlated_student_boxes_recover_the_power_law_under_dilation() {
    use ql_ad::Dual2;
    let cfg = MvnQmcConfig::with_samples(4096);
    let a = Dual2::<1>::variable(1e40, 0);
    // At these radii the density times volume is proportional to a^(-ν),
    // up to a relative O(ν/a²) correction, for every fixed correlation.
    for (nu, r) in [(0.02, 0.9), (0.5, -0.4), (2., 0.6)] {
        let corr = DMatrix::from_fn(3, 3, |i, j| Dual2::from_value(if i == j { 1. } else { r }));
        let p = mvt_rectangle_cdf(&[a; 3], &[a * 2.; 3], &corr, nu, &cfg).unwrap();
        let first = p.d1[0] * 1e40 / p.val;
        let second = p.d2[0][0] * 1e80 / p.val;
        assert!((first + nu).abs() < 2e-10, "ν={nu}, ρ={r}, {first}");
        assert!(
            (second - nu * (nu + 1.)).abs() < 2e-10,
            "ν={nu}, ρ={r}, {second}"
        );
    }
}

#[test]
fn independent_signs_factor_out_of_the_shared_student_radius() {
    let inf = f64::INFINITY;
    let cfg = MvnQmcConfig::with_samples(64);
    for (r, a, nu) in [(-0.99, 10., 200.), (0.99999, 30., 1e4), (-0.4, 2., 1e-20)] {
        let pair = DMatrix::from_row_slice(2, 2, &[1., r, r, 1.]);
        let corr = DMatrix::from_fn(3, 3, |i, j| {
            if i < 2 && j < 2 {
                pair[(i, j)]
            } else if i == j {
                1.
            } else {
                0.
            }
        });
        for lo in [[a, 0., 0.], [0., a, 0.]] {
            let x = mvt_rectangle_cdf(&lo, &[inf; 3], &corr, nu, &cfg).unwrap();
            let y = mvt_rectangle_cdf(&lo[..2], &[inf; 2], &pair, nu, &cfg).unwrap();
            assert_eq!(x, 0.5 * y);
        }
    }
}

#[test]
fn halton_distinct_bases_beyond_the_first_32_coordinates() {
    let bases = ql_math::try_halton_bases(40).unwrap();
    assert_eq!(&bases[31..], &[131, 137, 139, 149, 151, 157, 163, 167, 173]);
    assert_eq!(ql_math::try_halton_bases(8).unwrap(), bases[..8]);
    assert_eq!(
        ql_math::try_halton_bases(usize::MAX),
        Err(MvnExpmAaaError::InvalidDimension)
    );

    // Two correlated signs keep the conditional simulation active.
    // The last marginal depends on high-numbered Halton coordinates.
    let cfg = MvnQmcConfig {
        seed: 158,
        ..MvnQmcConfig::with_samples(4096)
    };
    for (d, offset) in [(40, 0), (39, 1)] {
        let lower = vec![f64::NEG_INFINITY; d];
        let mut upper = vec![f64::INFINITY; d];
        upper[..2].fill(0.);
        upper[d - 1] = 1.;
        let mut corr = DMatrix::identity(d, d);
        corr[(0, 1)] = 0.5;
        corr[(1, 0)] = 0.5;
        for k in [34 - offset, 38 - offset] {
            corr[(k, d - 1)] = 0.7;
            corr[(d - 1, k)] = 0.7;
        }
        let (p, exact) = if offset == 0 {
            (
                mvn_rectangle_cdf(&lower, &upper, &corr, &cfg).unwrap(),
                norm_cdf(1.),
            )
        } else {
            (
                mvt_rectangle_cdf(&lower, &upper, &corr, 2., &cfg).unwrap(),
                0.5 + 0.5 / 3_f64.sqrt(),
            )
        };
        // P(X <= 0, Y <= 0) = 1/4 + asin(1/2)/(2π) = 1/3.
        assert!((3. * p - exact).abs() < 2e-3, "d={d} {p} vs {exact}");
    }
}
