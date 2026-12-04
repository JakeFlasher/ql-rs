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
