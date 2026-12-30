use ql_rates::{
    ProfileGeometry as P, ProfileGeometryError as E, closest_profile, profile_cylinder_range,
};
mod common;
use common::near;

fn problem<'a>(c: &'a [f64], h: &'a [f64], v: f64, r: f64, s: f64) -> P<'a> {
    P {
        center: c,
        prior: h,
        final_prior: v,
        sphere_radius: r,
        cylinder_radius: s,
        final_weight: 1.,
        final_allowed: true,
    }
}

#[test]
fn signed_points_do_not_replace_a_closer_positive_root_or_face() {
    let p = problem(&[0.], &[0.3], 0.4, 0.5, 0.3);
    let g = closest_profile(p, 1e-13, 1000).unwrap();
    near(g.early[0], 0.3, 1e-15);
    near(g.final_loading, 0.4, 1e-15);
    let r = 0.3134_f64.sqrt();
    let p = problem(&[0.5, 0.], &[0.03, 0.25], 0.5, r, 0.65);
    let g = closest_profile(p, 1e-13, 10000).unwrap();
    // Along x in [0,.1409] the target dot product is strictly concave
    // and its right derivative at zero is negative.
    near(g.early[0], 0., 2e-12);
    near(g.early[1], 0.1725_f64.sqrt(), 2e-12);
    near(g.final_loading, 0.1409_f64.sqrt(), 2e-12);
    near(g.squared_deformation, 0.043767915844579, 1e-13);
    assert_eq!(
        closest_profile(
            P {
                cylinder_radius: 0.8,
                ..p
            },
            1e-13,
            1000
        )
        .unwrap_err(),
        E::Infeasible
    );
    assert_eq!(closest_profile(p, 1e-13, 1).unwrap_err(), E::Budget);
}

#[test]
fn signed_centre_multiple_active_components_have_a_global_lagrange_certificate() {
    let c = [-0.3, 0.12, -0.04, 0.23];
    let x = [0., 0.18, 0.07, 0.12];
    let z = 0.31;
    let r = x.iter().fold(z, |a, &v| f64::hypot(a, v));
    let s = c.iter().zip(x).fold(0., |a, (&v, y)| f64::hypot(a, v - y));
    // Positive Lagrangian Hessian 2*(1+.2+.5); strict complementary
    // slope at x0=0. This feasible state is the unique global optimizer.
    let mut h: [_; 4] = std::array::from_fn(|i| 1.7 * x[i] - 0.5 * c[i]);
    h[0] = 0.03;
    let p = P {
        final_weight: 2.,
        ..problem(&c, &h, 1.1 * z, r, s)
    };
    let g = closest_profile(p, 1e-13, 120000).unwrap();
    for (&a, b) in g.early.iter().zip(x) {
        near(a, b, 3e-7);
    }
    near(g.final_loading, z, 3e-7);
    let expected =
        (1.1 * z - z).powi(2) * 2. + x.iter().zip(h).map(|(&a, b)| (a - b).powi(2)).sum::<f64>();
    near(g.squared_deformation, expected, 3e-14);
}

#[test]
fn zero_centre_tangencies_locked_final_and_absent_directions() {
    let (a, b) = profile_cylinder_range(&[0.375, 0.], 0.5, true).unwrap();
    assert_eq!((a, b), (0., 0.625));
    let g = closest_profile(
        problem(&[0.375, 0.], &[0., 0.3], 0.4, 0.5, 0.625),
        1e-13,
        10000,
    )
    .unwrap();
    near(g.early[0], 0., 2e-14);
    near(g.early[1], 0.5, 2e-14);
    near(g.final_loading, 0., 2e-14);
    let h = [0.1, 0.4];
    let r = 0.42_f64.sqrt();
    let g = closest_profile(problem(&[0., 0.], &h, 0.5, r, 0.5), 1e-13, 1000).unwrap();
    near(g.early[0], 0.5 * h[0] / h[0].hypot(h[1]), 4e-15);
    let q = P {
        final_allowed: false,
        ..problem(&[0.3, 0.], &h, 0.8, 0.5, 0.4)
    };
    let g = closest_profile(q, 1e-13, 1000).unwrap();
    near(g.early[0], 0.3, 3e-15);
    near(g.early[1], 0.4, 3e-15);
    assert_eq!(g.final_loading, 0.);
    assert_eq!(profile_cylinder_range(&[], 0.1, false), Err(E::Infeasible));
    let empty = closest_profile(problem(&[], &[], 0.2, 0.1, 0.), 1e-13, 1).unwrap();
    assert_eq!(empty.final_loading, 0.1);
    let q = problem(&[-0.3], &[0.1], 0.2, 0.5, 0.2);
    assert_eq!(closest_profile(q, 1e-6, 100).unwrap_err(), E::Infeasible);
}

#[test]
fn locked_sign_branch_and_disparate_target_scale() {
    let c = [0.4, 0.15];
    let h = [0.3, 0.0];
    let x = [0.1_f64, 0.4];
    // The other plane/sphere intersection (reflection in c) has a negative
    // second component and is closer to this prior, hence inadmissible.
    let p = P {
        final_allowed: false,
        ..problem(
            &c,
            &h,
            0.2,
            x[0].hypot(x[1]),
            (x[0] - c[0]).hypot(x[1] - c[1]),
        )
    };
    let v = closest_profile(p, 1e-12, 4000).unwrap();
    near(v.early[0], x[0], 2e-15);
    near(v.early[1], x[1], 2e-15);
    let micro =
        closest_profile(problem(&[1., 0.], &[0., 0.], 0., 1e-200, 1.), 1e-12, 1000).unwrap();
    near(
        micro.early[0]
            .hypot(micro.early[1])
            .hypot(micro.final_loading)
            / 1e-200,
        1.,
        2e-15,
    );
    let p = problem(&[0., 0.], &[1e140, 0.], 0., 5e-290, 3e-290);
    let v = closest_profile(p, 1e-12, 1000).unwrap();
    near(v.early[0] / 1e-290, 3., 1e-14);
    near(v.final_loading / 1e-290, 4., 1e-14);
    near(v.squared_deformation / 1e280, 1., 1e-15);
    assert_eq!(
        closest_profile(
            P {
                final_weight: 0.,
                ..p
            },
            1e-12,
            100
        )
        .unwrap_err(),
        E::InvalidInput
    );
}

#[test]
fn endpoints_are_tested_on_the_original_sphere_and_cylinder() {
    let c = [0.31, 0.22, 0.46];
    let p = problem(&c, &[0.1; 3], 0.2, 1., 0.);
    assert_eq!(profile_cylinder_range(&c, 1., true).unwrap().0, 0.);
    let s = closest_profile(p, 1e-12, 1000).unwrap();
    assert_eq!(s.early, c);
    near(
        s.final_loading,
        (1. - c.iter().map(|x| x * x).sum::<f64>()).sqrt(),
        2e-15,
    );

    // With no final direction there is only one possible positive root.
    for r in [1e-3, 1e-8, 1e-16] {
        let p = P {
            final_allowed: false,
            ..problem(&[1.], &[0.2], 0.2, r, 1. - r)
        };
        let s = closest_profile(p, 1e-12, 1000).unwrap();
        assert_eq!(s.early, [r]);
        assert_eq!(s.final_loading, 0.);
    }

    // A negative center at distance S from the origin admits x=0.
    let x = -0.059911616590233946;
    let r = 0.9800925587932194;
    let s = closest_profile(problem(&[x], &[0.1], 0.2, r, -x), 1e-12, 1000).unwrap();
    assert_eq!(s.early, [0.]);
    assert_eq!(s.final_loading, r);

    // A normalized sphere can underflow even if its true radius is positive.
    let p = problem(&[1e140, 0.], &[1., 0.], 0.2, 1e-220, 1e140);
    assert_eq!(closest_profile(p, 1e-12, 1000).unwrap_err(), E::Numerical);
}

#[test]
fn returned_endpoints_retain_tangencies_signed_axes_and_ties() {
    let c = [0.19401148844354354_f64, 0.12674623441624822];
    let r = c[0].hypot(c[1]);
    for final_allowed in [false, true] {
        let p = P {
            final_allowed,
            ..problem(&c, &[0.1; 2], 0.5, r, 0.)
        };
        assert_eq!(profile_cylinder_range(&c, r, final_allowed).unwrap().0, 0.);
        let s = closest_profile(p, 1e-12, 1000).unwrap();
        assert_eq!(s.early, c);
        assert_eq!(s.final_loading, 0.);
    }

    // The closest point projects onto the positive orthant. The farthest
    // point puts the entire radius on the single negative coordinate.
    let c = [
        0.23391264267534218,
        -0.3999111492723051,
        0.19847059655279253,
    ];
    let r = 0.3110967545987522;
    let (a, b) = profile_cylinder_range(&c, r, true).unwrap();
    assert_eq!(a, -c[1]);
    near(b, c[0].hypot(c[2]).hypot(r - c[1]), 2e-15);
    for (s, x) in [(a, [c[0], 0., c[2]]), (b, [0., r, 0.])] {
        let p = problem(&c, &[0.1; 3], 0.5, r, s);
        let sol = closest_profile(p, 1e-12, 1000).unwrap();
        for (&q, x) in sol.early.iter().zip(x) {
            near(q, x, 2e-15);
        }
        near(
            sol.final_loading.powi(2) + x.iter().map(|z| z * z).sum::<f64>(),
            r * r,
            2e-15,
        );
    }

    // The two axes and the origin attain the same maximum. Equal prior
    // scores retain the first attaining axis.
    let p = problem(&[0.5; 2], &[0.8; 2], 0.8, 1., 0.5_f64.sqrt());
    let s = closest_profile(p, 1e-12, 1000).unwrap();
    assert_eq!(s.early, [1., 0.]);
    let s = closest_profile(
        P {
            final_prior: 0.9,
            ..p
        },
        1e-12,
        1000,
    )
    .unwrap();
    assert_eq!(s.early, [0., 0.]);
    assert_eq!(s.final_loading, 1.);
}

#[test]
fn narrow_off_axis_cylinder_keeps_both_radii_within_the_work_budget() {
    let c = [0.1150791695346918, 0.19132833020094314];
    let x = [0.11507916872119787_f64, 0.19132833497805535];
    let z = 0.2728680016888312;
    let r = x.iter().fold(z, |r, &a| f64::hypot(r, a));
    let s = (x[0] - c[0]).hypot(x[1] - c[1]);
    // The Lagrangian with multipliers .05 and .10 has positive
    // definite Hessian and stationary point (x,z).
    let h = [1.15 * x[0] - 0.1 * c[0], 1.15 * x[1] - 0.1 * c[1]];
    let p = problem(&c, &h, 1.05 * z, r, s);
    assert_eq!(closest_profile(p, 1e-12, 10).unwrap_err(), E::Budget);
    let g = closest_profile(p, 1e-12, 1000).unwrap();
    let fitted = (g.early[0] - c[0]).hypot(g.early[1] - c[1]);
    near(fitted / s, 1., 2e-13);
    near(
        g.early[0].hypot(g.early[1]).hypot(g.final_loading),
        r,
        2e-15,
    );
    let expected = (x[0] - h[0]).powi(2) + (x[1] - h[1]).powi(2) + (z - p.final_prior).powi(2);
    assert!((g.squared_deformation - expected).abs() <= g.optimality_gap);
}

#[test]
fn locked_narrow_cylinders_recover_the_certified_side_at_binary_scales() {
    fn check<const N: usize>(c: [f64; N], x: [f64; N], work: usize) {
        for unit in [2f64.powi(-470), 1., 2f64.powi(470)] {
            let c = c.map(|q| unit * q);
            let x = x.map(|q| unit * q);
            let r = x.iter().copied().fold(0., f64::hypot);
            let s = x.iter().zip(c).fold(0., |r, (&x, c)| f64::hypot(r, x - c));
            // Positive multipliers .05 and .10 certify the chosen side of
            // the intersection. Just finding either feasible side is insufficient.
            let h: [f64; N] = std::array::from_fn(|i| 1.15 * x[i] - 0.1 * c[i]);
            let p = P {
                final_allowed: false,
                ..problem(&c, &h, 0., r, s)
            };
            let g = closest_profile(p, 1e-12, work).unwrap();
            assert_eq!(g.final_loading, 0.);
            let radius = g.early.iter().copied().fold(0., f64::hypot);
            let fitted = g
                .early
                .iter()
                .zip(c)
                .fold(0., |r, (&x, c)| f64::hypot(r, x - c));
            near(radius / r, 1., 1e-14);
            near(fitted / s, 1., 6e-13);
            let expected = x.iter().zip(h).map(|(&x, h)| (x - h).powi(2)).sum::<f64>();
            assert!((g.squared_deformation - expected).abs() <= g.optimality_gap);
        }
    }

    check(
        [0.19056972997586735, 0.14234915160955622],
        [0.19057237441200028, 0.1423500694060386],
        4000,
    );
    let c = [
        0.143580278628726,
        0.20758367477426654,
        0.21742963285229594,
        0.17267668590086718,
    ];
    check(c, c.map(f64::next_up), 4000);
    check(
        [
            0.12715554232064716,
            0.17588508295364974,
            0.12348570880771331,
            0.2036220605209308,
            0.16796487854197084,
            0.15304530213673223,
        ],
        [
            0.12715574741812005,
            0.1758849906086429,
            0.12348594745905751,
            0.20362160230018195,
            0.16796508719580533,
            0.15304536062675883,
        ],
        4000,
    );
    let c = [0.12, 0.13, 0.14, 0.15, 0.16, 0.17];
    let d = [-1., 1., -2., 4., -5., 3.];
    check(
        c,
        std::array::from_fn(|i| c[i] + d[i] * 2f64.powi(-39)),
        250,
    );
}

#[test]
fn parallel_prior_prefers_the_outer_rim_of_a_small_cylinder() {
    let c = [0.12, 0.16];
    let q = 2f64.powi(-34);
    let x = [c[0] + 3. * q, c[1] + 4. * q];
    let r = x[0].hypot(x[1]).hypot(0.25);
    // On the cylinder ||x-c||² is fixed. Minimizing z² thus maximizes ||x||.
    let g = closest_profile(problem(&c, &c, 0., r, 5. * q), 1e-12, 1000).unwrap();
    assert_eq!(g.early, x);
    near(g.final_loading, 0.25, 2e-15);

    // At an interior maximum the offset may instead be perpendicular.
    // The deformation on this cylinder is exactly S² + (z - z₀)².
    for q in [2f64.powi(-36), 2f64.powi(-19)] {
        let x = [c[0] - 4. * q, c[1] + 3. * q];
        let r = x[0].hypot(x[1]).hypot(1e-7);
        let s = 5. * q;
        let g = closest_profile(problem(&c, &c, 1e-7, r, s), 1e-12, 4000).unwrap();
        let distance = (g.early[0] - c[0]).hypot(g.early[1] - c[1]);
        near(distance / s, 1., 4e-13);
        assert!((g.squared_deformation - s * s).abs() <= g.optimality_gap);
    }
}
