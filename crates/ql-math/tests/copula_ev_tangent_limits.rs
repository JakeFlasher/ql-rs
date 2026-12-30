use ql_ad::{Dual2 as J, Real, TapeScope, TapeVar};
use ql_math::{GalambosCopula, GumbelCopula, HuslerReissCopula, MathError, PlackettCopula};

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= (b.abs() * 4e-12).max(4. * f64::from_bits(1)),
        "{a:e} expected {b:e}"
    );
}

#[test]
fn nested_symmetric_margin_shift_scales_before_the_fourth_derivative() {
    use ql_ad::Jet1;
    use ql_math::{ClaytonCopula, FrankCopula};
    type D = Jet1<Jet1<J<1>>>;
    let z = D::variable(Jet1::variable(J::variable(0., 0)));
    let (u, v) = (z + 0.5, -z + 0.5);
    // For opposite shifts C⁽⁴⁾=2H⁽³⁾ at equality. These leading terms
    // have relative corrections below 1e−78 at the tested parameters.
    let t = D::from_f64(1e80);
    let logistic = 16e240 / std::f64::consts::LN_2.powi(3);
    macro_rules! symmetric {
        ($name:ident,$theta:expr,$expected:expr) => {{
            let c = $name { theta: $theta };
            let joint = c.try_cdf(u, v).unwrap();
            let h = c.try_conditional_cdf_v_given_u(u, v).unwrap();
            close(joint.dv.dv.d2[0][0], $expected);
            close(2. * h.dv.v.d2[0][0], $expected);
        }};
    }
    symmetric!(ClaytonCopula, t, 16e240);
    symmetric!(FrankCopula, t, 2e240);
    symmetric!(GumbelCopula, t, logistic);
    symmetric!(GalambosCopula, t, logistic);
    symmetric!(
        HuslerReissCopula,
        t,
        logistic / std::f64::consts::TAU.sqrt()
    );
    symmetric!(PlackettCopula, D::from_f64(1e160), 24e240);
    let frank = FrankCopula {
        theta: D::from_f64(1e308),
    };
    let p = frank
        .try_cdf((z + 1.) * 1e-200, (-z + 1.) * 1e-200)
        .unwrap();
    close(p.dv.dv.d2[0][0], 2e124);
    let c = PlackettCopula {
        theta: D::from_f64(1e-200),
    };
    close(c.try_cdf(u, u).unwrap().dv.dv.d2[0][0], -24e300);
}

#[test]
fn nested_joint_margin_derivative_matches_the_conditional_hessian() {
    use ql_ad::Jet1;
    use ql_math::{ClaytonCopula, FrankCopula, GaussianCopula};
    // Differentiate C first in u, then in both margins and the parameter.
    // The independently scaled second-order H path should agree throughout.
    macro_rules! mixed {
        ($name:ident,$param:ident,$a:expr,$b:expr,$t:expr) => {{
            let u = Jet1::<J<3>>::variable(J::variable($a, 0));
            let v = Jet1::<J<3>>::constant(J::variable($b, 1));
            let t = Jet1::<J<3>>::constant(J::variable($t, 2));
            let got = $name { $param: t }.try_cdf(u, v).unwrap().dv;
            let h = $name { $param: t.v }
                .try_conditional_cdf_v_given_u(u.v, v.v)
                .unwrap();
            for (p, q) in got.d2.iter().flatten().zip(h.d2.iter().flatten()) {
                assert!(
                    (*p - *q).abs() < 2e-10 * q.abs().max(1.),
                    "{} {p:e} != {q:e}",
                    stringify!($name)
                );
            }
        }};
    }
    mixed!(GaussianCopula, rho, 1e-10, 1.1e-10, 1_f64.next_down());
    mixed!(GaussianCopula, rho, 1e-9, 0.3, 0.88);
    mixed!(GumbelCopula, theta, 1e-9, 0.3, 1.);
    mixed!(HuslerReissCopula, theta, 1e-10, 1.1e-10, 0.1);
    mixed!(PlackettCopula, theta, 0.5, 0.5, 1e-10);
    mixed!(ClaytonCopula, theta, 1e-9, 0.3, 1.);
    mixed!(ClaytonCopula, theta, 0.25, 0.25, 1e12);
    mixed!(FrankCopula, theta, 0.5, 0.5, 1e12);
    mixed!(GalambosCopula, theta, 0.5, 0.5, 1e12);
    mixed!(GumbelCopula, theta, 0.5, 0.5, 1e12);
}

#[test]
fn nested_extreme_value_diagonals_and_exceedances_match_the_extremal_coefficient() {
    use ql_ad::Jet1;
    type D = Jet1<Jet1<J<1>>>;
    let t = D::from_f64(2.);
    let u = D::variable(Jet1::variable(J::variable(0.4, 0)));
    let p = D::one() - u;
    let check = |cdf: D, h: D, tail: D, exponent: f64| {
        // C(u,u) = u^b, H(u,u) = b u^(b−1)/2.
        let derivative = |n: i32| {
            (0..n).fold(1., |v, i| v * (exponent - f64::from(i)))
                * u.val().powf(exponent - f64::from(n))
        };
        for z in [cdf, tail] {
            close(z.dv.v.d2[0][0], derivative(3));
            close(z.dv.dv.d2[0][0], derivative(4));
        }
        close(h.dv.v.d2[0][0], derivative(4) * 0.5);
        close(h.dv.dv.d2[0][0], derivative(5) * 0.5);
    };
    macro_rules! diagonal {
        ($name:ident, $b:expr) => {{
            let c = $name { theta: t };
            check(
                c.try_cdf(u, u).unwrap(),
                c.try_conditional_cdf_v_given_u(u, u).unwrap(),
                c.try_joint_exceedance(p, p).unwrap(),
                $b,
            );
        }};
    }
    diagonal!(GumbelCopula, 2_f64.sqrt());
    diagonal!(GalambosCopula, 2. - 2_f64.sqrt().recip());
    diagonal!(HuslerReissCopula, 2. * 0.5_f64.norm_cdf());
}

#[test]
fn opposing_curvatures_preserve_an_independent_mixed_derivative() {
    let tiny = f64::from_bits(1);
    let theta = J::<2>::from_value(1e300);
    // On the symmetric diagonal, opposite input curvatures cancel.
    // The (0,1) Hessian equals the density times the second seed.
    let eval = |jump| {
        let u = J {
            val: 0.5,
            d1: [1., 0.],
            d2: [[jump, 0.], [0., 0.]],
        };
        let v = J {
            val: 0.5,
            d1: [0., tiny],
            d2: [[-jump, 0.], [0., 0.]],
        };
        [
            GumbelCopula { theta }.try_cdf(u, v).unwrap(),
            GalambosCopula { theta }.try_cdf(u, v).unwrap(),
            HuslerReissCopula { theta }.try_cdf(u, v).unwrap(),
            PlackettCopula { theta }.try_cdf(u, v).unwrap(),
        ]
    };
    let k = 1e300 * tiny / std::f64::consts::LN_2;
    let refs = [
        0.5 * k,
        0.5 * k,
        k / (2. * std::f64::consts::PI).sqrt(),
        0.5 * 1e150 * tiny,
    ];
    for ((a, b), expected) in eval(f64::MAX).into_iter().zip(eval(0.)).zip(refs) {
        close(a.d2[0][1], expected);
        assert_eq!(a.into_parts(), b.into_parts());
    }
}

#[test]
fn comoving_interior_margin_stays_smooth_at_the_largest_finite_parameter() {
    // On the diagonal, the conditional is A u^(A−1)/2 where A=2^(1/theta).
    let u = J::<1>::variable(1_f64.next_down(), 0);
    let g = GumbelCopula {
        theta: J::from_value(f64::MAX),
    };
    let r = g.try_conditional_cdf_v_given_u(u, u).unwrap();
    let slope = std::f64::consts::LN_2 / f64::MAX * 0.5;
    close(r.d1[0], slope);
    close(r.d2[0][0], -slope);
}

#[test]
fn conditional_curvature_at_a_small_negative_log_margin_uses_the_unrounded_gap() {
    // H=C_u=e^(x-L) L_x with x=-ln u. At theta=2 (logistic) and
    // theta=1 (negative logistic), L_x and both slopes are elementary.
    for u in [1_f64.next_down(), 1. - 1e-12] {
        let a = J::<1>::variable(u, 0);
        let x = -u.ln();
        for v in [0.3_f64, 0.8, 0.98] {
            let b = J::<1>::from_value(v);
            let y = -v.ln();
            let norm = x.hypot(y);
            let s = x + y;
            let curvature = |l: f64, f: f64, df: f64, ddf: f64| {
                (x - l).exp() * (ddf + 3. * (1. - f) * df + (1. - f) * (2. - f) * f) / (u * u)
            };
            let g = GumbelCopula {
                theta: J::from_value(2.),
            }
            .try_conditional_cdf_v_given_u(a, b)
            .unwrap();
            let expected = curvature(
                norm,
                x / norm,
                y * y / norm.powi(3),
                -3. * x * y * y / norm.powi(5),
            );
            assert!(
                (g.d2[0][0] / expected - 1.).abs() < 4e-12,
                "{u} {v} G {:?} {expected}",
                g.d2[0][0]
            );
            let h = GalambosCopula {
                theta: J::from_value(1.),
            }
            .try_conditional_cdf_v_given_u(a, b)
            .unwrap();
            let expected = curvature(
                s - x * y / s,
                x * (x + 2. * y) / s.powi(2),
                2. * y * y / s.powi(3),
                -6. * y * y / s.powi(4),
            );
            assert!(
                (h.d2[0][0] / expected - 1.).abs() < 4e-12,
                "{u} {v} A {:?} {expected}",
                h.d2[0][0]
            );
        }
    }
}

#[test]
fn logistic_comoving_slope_and_curvature_at_weak_dependence() {
    let u = J::<1>::variable(1_f64.next_down(), 0);
    let v = J::<1>::variable(0.5, 0);
    let w = J::<1>::variable(0.9999999894632879, 0);
    let g = GumbelCopula {
        theta: J::from_value(1_f64.next_up()),
    };
    // Differentiate exp(-L) and exp(x-L)*(x/L)^(theta-1)
    // at 150 digits for the exact binary margins.
    close(
        g.try_conditional_cdf_v_given_u(u, v).unwrap().d1[0],
        -3.612910251685548e-15,
    );
    close(g.try_cdf(u, w).unwrap().d2[0][0], 8.429369166609464e-8);
    let g = GumbelCopula {
        theta: J::from_value(2.),
    };
    close(
        g.try_conditional_cdf_v_given_u(u, J::from_value(w.val))
            .unwrap()
            .d2[0][0],
        -3.745509269677995,
    );
}

#[test]
fn negative_rank_limit_retains_orthogonal_risk_and_zero_tangent_slope() {
    // At u=v=1/2, Plackett's odds equation gives Cuv=(1+t)/(2 sqrt(t))
    // and curvature -2 sqrt(t) on the line v=1-u.
    let x = J::<1>::variable(0.5, 0);
    for t in [1e-310_f64, 1e-300, 1e-100, 1e-10, 0.5, 1.] {
        let c = PlackettCopula {
            theta: J::from_value(t),
        }
        .try_cdf(x, 1. - x)
        .unwrap();
        assert_eq!(c.d1[0], 0.);
        close(c.d2[0][0], -2. * t.sqrt());
        let u = J {
            val: 0.5,
            d1: [1., 0.],
            d2: [[f64::MAX, 0.], [0., 0.]],
        };
        let v = J {
            val: 0.5,
            d1: [0., f64::from_bits(1)],
            d2: u.d2,
        };
        let p = PlackettCopula {
            theta: J::from_value(t),
        };
        let d = p.try_cdf(u, v).unwrap();
        close(d.d2[0][1], (1. + t) / (2. * t.sqrt()) * f64::from_bits(1));
    }
}

#[test]
fn singular_boundary_marks_only_moving_lanes() {
    let a = J::<3>::variable(1., 0);
    let b = J::<3>::variable(0.5, 1);
    let theta = J::<3>::from_value(2.);
    let c = GumbelCopula { theta };
    let d = GalambosCopula { theta };
    let h = HuslerReissCopula { theta };
    for (checked, raw) in [
        (c.try_cdf(a, b), c.cdf(a, b)),
        (d.try_cdf(a, b), d.cdf(a, b)),
        (h.try_cdf(a, b), h.cdf(a, b)),
    ] {
        assert_eq!(checked, Err(MathError::Singular));
        assert_eq!(raw.val, 0.5);
        assert!(raw.d1[0].is_nan());
        assert_eq!(raw.d1[1..], [1., 0.]);
        assert_eq!(raw.d2[2], [0.; 3]);
    }
    let moving = J {
        val: 0.,
        d1: [0.; 3],
        d2: [[0.; 3], [0.; 3], [0., 0., 1.]],
    };
    assert_eq!(c.try_joint_exceedance(b, moving), Err(MathError::Singular));
    assert_eq!(
        c.try_joint_exceedance(b, J::zero()).unwrap().into_parts(),
        J::zero().into_parts()
    );
}

#[test]
fn common_angle_risk_and_rejected_boundary_share_one_hessian_tape() {
    let guard = TapeScope::guard_with_hessian();
    let z: [TapeVar; 2] = TapeScope::with_active(|g| std::array::from_fn(|_| g.input(0.)));
    let u = 0.5 + z[0];
    let theta = TapeVar::from_f64(1e300);
    let g = GumbelCopula { theta };
    let v = u + z[1] * f64::from_bits(1);
    let f = g.try_cdf(u, v).unwrap();
    let h = g.try_conditional_cdf_v_given_u(u, u).unwrap();
    let before = TapeScope::with_active(|g| g.ops.len());
    assert_eq!(g.try_cdf(z[1], u), Err(MathError::Singular));
    assert_eq!(
        g.try_conditional_cdf_v_given_u(z[1], u),
        Err(MathError::NotBracketed)
    );
    assert_eq!(TapeScope::with_active(|g| g.ops.len()), before);
    let tape = guard.stop().unwrap();
    let (_, grad, dd) = tape.value_grad_and_hessian(&f, &z);
    let eps = std::f64::consts::LN_2 / 1e300;
    close(grad[0], 1.);
    close(dd[0][0], 2. * eps);
    close(dd[0][1], 0.);
    let (_, grad, dd) = tape.value_grad_and_hessian(&h, &z);
    close(grad[0], eps);
    close(dd[0][0], -2. * eps);
    assert_eq!(grad[1], 0.);
}

#[test]
fn proportional_dependence_and_margin_shocks_keep_their_residual_risk() {
    // 370-digit derivatives of the logistic, negative logistic and Gaussian
    // extreme-value exponents along p(z)=p(1+z) and theta(z)=theta(1+z).
    let move_by = |val, d| J {
        val,
        d1: [d],
        d2: [[0.]],
    };
    let theta = move_by(1e14, 1e14);
    let g = GumbelCopula { theta };
    let a = GalambosCopula { theta };
    let h = HuslerReissCopula { theta };
    let u = move_by(1_f64.next_down(), 1_f64.next_down());
    close(
        g.try_conditional_cdf_v_given_u(u, u).unwrap().d1[0],
        1.2396099327610983e-29,
    );
    close(
        a.try_conditional_cdf_v_given_u(u, u).unwrap().d1[0],
        3.6418750023520716e-29,
    );
    close(
        h.try_conditional_cdf_v_given_u(u, u).unwrap().d1[0],
        3.227390352357734e-29,
    );
    let p = move_by(1e-15, 1e-15);
    let q = move_by(p.val.next_down(), p.val);
    for (m, refs) in [
        (
            p,
            [
                -4.804530139182048e-44,
                4.804530139181981e-44,
                8.005441760055415e-58,
            ],
        ),
        (
            q,
            [
                -4.66754219427205e-44,
                4.940921375211843e-44,
                1.5734733423469326e-45,
            ],
        ),
    ] {
        let jets = [
            g.try_joint_exceedance(p, m),
            a.try_joint_exceedance(p, m),
            h.try_joint_exceedance(p, m),
        ];
        for (jet, expected) in jets.into_iter().zip(refs) {
            close(jet.unwrap().d2[0][0], expected);
        }
    }
}

fn tails<T: Real>(p: T, q: T, theta: T) -> [T; 3] {
    [
        GumbelCopula { theta }.try_joint_exceedance(p, q).unwrap(),
        GalambosCopula { theta }.try_joint_exceedance(p, q).unwrap(),
        HuslerReissCopula { theta }
            .try_joint_exceedance(p, q)
            .unwrap(),
    ]
}

#[test]
fn scaled_margins_and_parameter_keep_independent_hessian_lanes() {
    // At equal probabilities the margin-parameter cross partials
    // are equal. Differentiate the three exponents at 212 digits.
    let z = |val: f64, idx| J::<3>::from_value(val) + J::variable(0., idx) * val;
    let refs = [
        [
            0.02499999999999994,
            3.465735902799747e-30,
            -1.3862943611199045e-29,
        ],
        [
            0.02500000000000009,
            3.4657359027996995e-30,
            -1.3862943611198756e-29,
        ],
        [
            0.019947114020071644,
            3.989422804014323e-30,
            -1.59576912160573e-29,
        ],
    ];
    for (out, [uv, ut, tt]) in tails(z(1e-15, 0), z(1e-15, 1), z(1e14, 2))
        .into_iter()
        .zip(refs)
    {
        close(out.d2[0][1], uv);
        close(out.d2[0][2], ut);
        close(out.d2[1][2], ut);
        close(out.d2[2][2], tt);
    }
}

#[test]
fn neighboring_tail_shocks_are_invariant_to_margin_order() {
    let a = J::<1>::variable(0., 0);
    let p = 1e-8_f64 + a * 1e-8;
    let q = 1e-8_f64.next_down() + a * 1e-8;
    let theta = 1e16 + a * 1e16;
    let refs = [
        4.633562261056652e-41,
        1.1035247779161487e-40,
        1.0295091069869858e-40,
    ];
    for ((a, b), expected) in tails(p, q, theta)
        .into_iter()
        .zip(tails(q, p, theta))
        .zip(refs)
    {
        close(a.d2[0][0], expected);
        close(b.d2[0][0], expected);
    }
}

#[test]
fn one_hessian_tape_keeps_the_shared_scaled_tail_shock() {
    let guard = TapeScope::guard_with_hessian();
    let z = TapeScope::with_active(|g| g.input(0.));
    let p = 1e-15 + z * 1e-15;
    let theta = 1e14 + z * 1e14;
    let outs = tails(p, p, theta);
    let tape = guard.stop().unwrap();
    for (out, expected) in outs.into_iter().zip([
        -4.804530139182048e-44,
        4.804530139181981e-44,
        8.005441760055415e-58,
    ]) {
        let (_, grad, dd) = tape.value_grad_and_hessian(&out, &[z]);
        close(grad[0], 1e-15);
        close(dd[0][0], expected);
    }
}

#[test]
fn dense_tail_hessian_keeps_inactive_directions_zero() {
    // Packing all product rows by value can exhaust a worker stack.
    let p = J::<32>::variable(1e-15, 0);
    let q = J::<32>::variable(1e-15, 1);
    let theta = J::<32>::variable(1e14, 2);
    let f = GumbelCopula { theta }.try_joint_exceedance(p, q).unwrap();
    close(f.d2[0][1], 2.499999999999994e28);
    assert_eq!(f.d2[31], [0.; 32]);
}

#[test]
fn logistic_theta_score_on_a_displaced_zero_keeps_its_sign() {
    // At 160 digits, differentiate exp(x-L) L_x with respect to theta.
    // The upper-tail test uses the opposite sign for d/dp.
    let g = GumbelCopula {
        theta: J::<2>::variable(2., 1),
    };
    let p = J::variable(3.8013697271849623e-218, 0);
    let q = J::from_value(2.1448813493262269e-218);
    for f in [g.try_joint_exceedance(p, q), g.try_joint_exceedance(q, p)] {
        close(f.unwrap().d2[0][1], -8.42668076189893e-19);
    }
    let u = J::variable(0.4, 0);
    let v = J::from_value(0.35726072837861395);
    let expected = -3.3173229575469955e-18;
    for f in [g.try_cdf(u, v), g.try_cdf(v, u)] {
        close(f.unwrap().d2[0][1], expected);
    }
    close(
        g.try_conditional_cdf_v_given_u(u, v).unwrap().d1[1],
        expected,
    );
}
