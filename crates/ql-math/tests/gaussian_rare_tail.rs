use ql_ad::{Dual2, Real};
use ql_math::{bivariate_normal_cdf as cdf, bivariate_normal_cdf_from_factors as factors};

fn relative(x: f64, y: f64, tol: f64) {
    assert!((x / y - 1.).abs() < tol, "{x:e} vs {y:e}");
}

#[test]
fn adverse_lower_orthants_match_positive_high_precision_integrals_and_density() {
    // Independent 95-decimal integration of Plackett's positive angular form.
    for (a, b, r, p, dx, dr, dar) in [
        (
            -12.479772329829114,
            -0.6793650594980304,
            -0.8284469314059185,
            2.662220238867169e-122,
            1.1109654412209537e-120,
            3.9124166178513294e-119,
            1.626777264035748e-117,
        ),
        (
            -21.209544242678106,
            -1.079984691321118,
            -0.407748516349411,
            2.654904020846954e-126,
            6.917160480634807e-125,
            8.140890605248582e-124,
            2.1139597121776725e-122,
        ),
    ] {
        let v = cdf(
            Dual2::<3>::variable(a, 0),
            Dual2::variable(b, 1),
            Dual2::variable(r, 2),
        );
        for (x, y) in [
            (v.val, p),
            (v.d1[0], dx),
            (v.d1[2], dr),
            (v.d2[0][1], dr),
            (v.d2[0][2], dar),
        ] {
            relative(x, y, 8e-13);
        }
        relative(cdf(b, a, r), p, 8e-13);
    }
    relative(cdf(-26., -20., 0.76), 9.233697886582059e-150, 7e-13);
}

#[test]
fn risk_need_not_underflow_when_probability_does() {
    let a = Dual2::<1> {
        val: -36.,
        d1: [1e300],
        d2: [[0.]],
    };
    let v = cdf(a, Dual2::from_value(-36.), Dual2::from_value(-0.05));
    assert_eq!(v.val, 0.);
    relative(v.d1[0], 1.4268502278345805e-295, 8e-13);
    relative(v.d2[0][0], 5_407_199.863_885_283, 8e-13);
    assert_eq!(cdf(f64::MAX, f64::MAX, 0.5), 1.);
    assert_eq!(cdf(-f64::MAX, 0., 0.5), 0.);
}

#[test]
fn singular_normal_interval_and_nonzero_idiosyncratic_scale_are_distinct() {
    let a = -9_f64;
    let b = (-a).next_up();
    relative(cdf(a, b, -1.), (b + a) * a.norm_pdf(), 3e-14);
    assert_eq!(cdf(a, (-a).next_down(), -1.), 0.);
    for s in [2e-8_f64, 1e-16, 3e-70, 1e-301] {
        let want = s.atan2(1.) / std::f64::consts::TAU;
        relative(factors(0., 0., -1., s), want, 2e-14);
        relative(factors(a, -a, -1., s), want * (-0.5 * a * a).exp(), 5e-12);
    }
    for (m, s) in [(0., 0.), (0., -1.), (f64::INFINITY, 1.)] {
        assert!(factors(0., 1., m, s).is_nan());
    }
    assert_eq!(factors(0., 1., 0., f64::MAX), 0.5 * 1_f64.norm_cdf());
    assert_eq!(factors(a, b, -f64::MAX, 0.), cdf(a, b, -1.));
}

#[test]
fn quantile_refinement_preserves_subnormal_tails_and_small_median_displacements() {
    use ql_math::{inv_norm_cdf_f64, normal_log_cdf, normal_mills_ratio};
    for (p, want) in [
        (f64::from_bits(1), -38.467_405_617_144_344),
        (f64::from_bits(7), -38.416_820_571_437_3),
        (1e-320, -38.269_125_343_032_65),
        (1e-315, -37.967_300_351_067_36),
    ] {
        let z = inv_norm_cdf_f64(p);
        assert!((z - want).abs() <= 8e-15, "{z} {want}");
        assert!((normal_log_cdf(z) - p.ln()).abs() < 2.5e-13);
    }
    for (p, want) in [
        (0.5_f64.next_down(), -1.3914582123358836e-16),
        (0.5 - 2_f64.powi(-26), -3.735167197333278e-8),
        (0.4999, -0.00025066283008800747),
        (0.5 + 2_f64.powi(-28), 9.337917993333193e-9),
    ] {
        relative(inv_norm_cdf_f64(p), want, 3e-16);
    }
    relative(normal_log_cdf(20.), -2.7536241186062337e-89, 8e-14);
    relative(normal_mills_ratio(40.), 0.02498440420572057, 2e-15);
}
