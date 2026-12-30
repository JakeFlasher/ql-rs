use ql_credit::{GaussianSpotRecovery, TrancheError};

fn near(got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol,
        "{got:.17e} vs {want:.17e}, tolerance {tol:.2e}"
    );
}

#[test]
fn positive_horizon_loss_in_rare_default_recovery_corners() {
    // 130-digit independent positive integrals over default idiosyncratics,
    // including signed loadings. Not subtraction of rounded bivariate tails.
    for (p, r, a, d, l, m, truth) in [
        (0.007, 0.65, 0.24, 0.7, 0.99, -0.5, 3.1036592691306553e-15),
        (1e-20, 0.8, 0.1, 0.7, 0.95, -0.5, 2.662220238867554e-122),
        (1e-30, 0.9, 0.12, 0.55, 0.92, 0.0, 2.380989330312991e-108),
        (1e-30, 0.9, 0.4, 0.4, -0.7, 1.2, 4.022112467425829e-39),
        (1e-90, 0.75, 0.2, 0.31, 0.85, 0.0, 2.654904020846908e-126),
        (1e-80, 0.4, 0.8, 0.2, 0.45, 0.3, 1.6417131715370558e-85),
        (1e-80, 0.4, 0.8, 0.2, -0.45, 0.3, 1.565858585720775e-84),
    ] {
        let law = GaussianSpotRecovery::new(&[d], &[l], r, a).unwrap();
        let loss = law.conditional_expected_loss(p, &[m]).unwrap();
        near(loss, truth, 4e-11 * truth);
        assert!(loss > 0. && loss <= law.conditional_default_probability(p, &[m]).unwrap());
    }
}

fn std_nodes() -> Vec<(f64, f64)> {
    let rule = ql_math::quadrature::gauss_legendre(64);
    rule.nodes()
        .iter()
        .zip(rule.weights())
        .map(|(&z, &w)| {
            let z = 10. * z;
            (
                z,
                w * 10. * (-z * z / 2.).exp() / std::f64::consts::TAU.sqrt(),
            )
        })
        .collect()
}

#[test]
fn signed_multifactor_recovery_and_accumulated_loss_are_rotation_invariant() {
    let rot = |v: [f64; 2]| [0.6 * v[0] - 0.8 * v[1], 0.8 * v[0] + 0.6 * v[1]];
    let (b, l, m) = ([0.2, -0.55], [-0.4, 0.1], [1.25, -0.75]);
    let original = GaussianSpotRecovery::new(&b, &l, 0.36, 0.8).unwrap();
    let rotated = GaussianSpotRecovery::new(&rot(b), &rot(l), 0.36, 0.8).unwrap();
    for p in [2e-13, 0.07, 0.63] {
        let pd = original.conditional_default_probability(p, &m).unwrap();
        let rec = original.conditional_spot_recovery(p, &m).unwrap();
        let el = original.conditional_expected_loss(p, &m).unwrap();
        near(
            rotated.conditional_default_probability(p, &rot(m)).unwrap(),
            pd,
            3e-14 * pd,
        );
        near(
            rotated.conditional_spot_recovery(p, &rot(m)).unwrap(),
            rec,
            3e-15,
        );
        near(
            rotated.conditional_expected_loss(p, &rot(m)).unwrap(),
            el,
            2e-13 * el,
        );
        if p == 0.07 {
            // Exact idiosyncratic normal average; QL's unsigned cross-factor
            // shortcut returns .613461462 instead of .154392550.
            near(rec, 0.1543925495461025, 3e-15);
        } else if p == 0.63 {
            near(el, 0.2765336513672364, 2e-9); // independent direct latent integral
            assert!((el - pd * (1. - rec)).abs() > 0.005);
        } else {
            near(pd, 7.957849969117901e-23, 1e-35);
        }
    }
    let draw = original.sample(&m, -0.85, 0.57).unwrap();
    let equivalent = rotated.sample(&rot(m), -0.85, 0.57).unwrap();
    near(draw.default_latent(), equivalent.default_latent(), 3e-16);
    near(draw.recovery(), equivalent.recovery(), 3e-16);
}

#[test]
fn spot_draw_uses_realized_latent_in_a_default_bucket_and_preserves_survival_cash() {
    let (d, l, a, r): (f64, f64, f64, f64) = (0.5, 0.4, 0.8, 0.36);
    let law = GaussianSpotRecovery::new(&[d], &[l], r, a).unwrap();
    let (m, ed, el) = (0.3, -2., 0.7);
    let event = law.sample(&[m], ed, el).unwrap();
    let c = d * l;
    let v = (1. - c * c).sqrt();
    let y = d * m + (1. - d * d).sqrt() * ed;
    let w = l * m + (1. - l * l).sqrt() * el;
    let k = v * a.hypot(1.) * ql_math::inv_norm_cdf_f64(r);
    let spot = |y| ql_math::norm_cdf((w - c * y + k) / (a * v));
    near(event.default_latent(), y, 3e-16);
    near(event.recovery(), spot(y), 3e-16);
    assert!((event.recovery() - spot(ql_math::inv_norm_cdf_f64(0.2))).abs() > 0.03);
    for p in [0., 0.01] {
        assert_eq!(event.loss_at(p).unwrap(), 0.);
    }
    for p in [0.2, 0.9, 1.] {
        assert_eq!(event.loss_at(p).unwrap(), event.loss_given_default());
    }
    assert!(event.loss_at(f64::NAN).is_err());
    // A very high recovery can round to one while its live LGD tail remains repricable.
    let near_one = GaussianSpotRecovery::new(&[], &[], 0.5, 1.)
        .unwrap()
        .sample(&[], 0., 12.)
        .unwrap();
    assert_eq!(near_one.recovery(), 1.);
    assert!(near_one.loss_at(1.).unwrap() > 1e-34);
}

#[test]
fn conditional_default_time_moments_and_unconditional_expected_loss() {
    let d: f64 = 0.61;
    let sd = (1. - d * d).sqrt();
    let law = GaussianSpotRecovery::new(&[d], &[-0.45], 0.36, 0.8).unwrap();
    let q = std_nodes();
    for y in [-1.7, 0.4, 2.1] {
        // M|Y=y ~ N(d*y, 1-d²). Draw the independent recovery normal
        // separately; two moments detect a shortcut to conditional mean severity.
        let (mut first, mut second) = (0., 0.);
        for &(z, w) in &q {
            let m = d * y + sd * z;
            let id = (y - d * m) / sd;
            for &(er, v) in &q {
                let s = law.sample(&[m], id, er).unwrap().recovery();
                first += w * v * s;
                second += w * v * s * s;
            }
        }
        near(first, 0.36, 1e-13);
        near(second, 0.22409371198246214, 2e-12);
    }
    for p in [0.007, 0.3, 1.] {
        let v = q
            .iter()
            .map(|&(m, w)| w * law.conditional_expected_loss(p, &[m]).unwrap())
            .sum();
        near(v, p * (1. - 0.36), 4e-14);
    }
    let conditional = law.conditional_expected_loss(1., &[1.1]).unwrap();
    assert!((conditional - (1. - 0.36)).abs() > 0.05);
}

#[test]
fn directional_loading_guards_shape_limits_and_probability_endpoints() {
    let c = GaussianSpotRecovery::new(&[], &[], 0.36, 0.9).unwrap();
    for p in [0., 2e-190, 0.19, 1.] {
        near(
            c.conditional_default_probability(p, &[]).unwrap(),
            p,
            p * 2e-13,
        );
        near(
            c.conditional_expected_loss(p, &[]).unwrap(),
            p * 0.64,
            p * 2e-13,
        );
    }
    for r in [0., 1.] {
        let s = GaussianSpotRecovery::new(&[0.3], &[0.4], r, 1.).unwrap();
        for p in [0., 0.42, 1.] {
            assert_eq!(
                s.conditional_expected_loss(p, &[-0.3]).unwrap(),
                (1. - r) * s.conditional_default_probability(p, &[-0.3]).unwrap()
            );
        }
        assert_eq!(s.conditional_spot_recovery(0.3, &[-0.3]).unwrap(), r);
        assert!(s.conditional_spot_recovery(0., &[-0.3]).is_err());
        assert!(s.conditional_spot_recovery(1., &[-0.3]).is_err());
    }
    // Squaring a rounded norm would collapse the first admissible case
    // and fail to distinguish it from the second (slightly over unit norm).
    let big = 1f64.next_down();
    let small = 2f64.powi(-26);
    let d = [big, small.next_down()];
    let s = GaussianSpotRecovery::new(&d, &d, 0.995, f64::MAX).unwrap();
    assert!(s.sample(&[0., 0.], 1., 0.7).unwrap().default_latent() > 0.);
    near(
        s.conditional_spot_recovery(0.01, &[0., 0.]).unwrap(),
        0.995,
        3e-16,
    );
    assert!(GaussianSpotRecovery::new(&[big, small], &d, 0.5, 1.).is_err());
    assert_eq!(
        GaussianSpotRecovery::new(&[0.], &[], 0.3, 1.).unwrap_err(),
        TrancheError::Shape
    );
    for args in [(0.3, 0.), (1.1, 1.), (f64::NAN, 0.3), (0.5, f64::INFINITY)] {
        assert!(GaussianSpotRecovery::new(&[], &[], args.0, args.1).is_err());
    }
    assert!(GaussianSpotRecovery::new(&[0.8, 0.7], &[0., 0.], 0.5, 1.).is_err());
    assert!(c.sample(&[], f64::INFINITY, 0.).is_err());
    assert!(c.sample(&[0.], 0., 0.).is_err());
    assert!(c.conditional_expected_loss(-0.2, &[]).is_err());
}

#[test]
fn nearly_opposite_auxiliary_normals_have_a_live_loss_wedge() {
    let big = 1f64.next_down();
    let s = 2f64.powi(-26);
    let loss = GaussianSpotRecovery::new(&[0.5, 0.], &[big, s.next_down()], 0.5, 1e-50)
        .unwrap()
        .conditional_expected_loss(0.5, &[0., 0.])
        .unwrap();
    // At zero cuts the joint mass is the wedge angle / 2π. Both
    // idiosyncratics are strictly present although the auxiliary rho rounds −1.
    let e = 2f64.powi(-53);
    let sl = e * (3. - 2. * e).sqrt();
    let theta = sl.atan2(0.5 * big * (0.75f64).sqrt());
    near(loss, theta / std::f64::consts::TAU, 2e-15 * theta);
}

#[test]
fn full_default_severity_tail_integrates_to_loss_and_two_payment_cash() {
    // At fixed M, the cumulative loss tail is an integral over the joint
    // default and recovery idiosyncratics. Its area recovers protection cash.
    let model = GaussianSpotRecovery::new(&[0.2, -0.55], &[-0.4, 0.1], 0.36, 0.8).unwrap();
    let m = [1.25, -0.75];
    for (k, v) in [
        (0.1, 0.3377755048416855),
        (0.5, 0.2996089513861765),
        (0.9, 0.17714697588837984),
    ] {
        near(
            model.conditional_loss_exceedance(0.63, &m, k).unwrap(),
            v,
            3e-15,
        );
    }
    let area: f64 = std_nodes()
        .into_iter()
        .map(|(z, w)| {
            w * model
                .conditional_loss_exceedance(0.63, &m, ql_math::norm_cdf(z))
                .unwrap()
        })
        .sum();
    let (a, b) = (
        model.conditional_expected_loss(0.07, &m).unwrap(),
        model.conditional_expected_loss(0.63, &m).unwrap(),
    );
    near(area, b, 2e-13);
    let prot = 0.97 * a + 0.93 * (b - a);
    let ann = 0.45 * 0.97 * (1. - model.conditional_default_probability(0.07, &m).unwrap())
        + 0.55 * 0.93 * (1. - model.conditional_default_probability(0.63, &m).unwrap());
    near(prot, 0.25731882221157915, 2e-15);
    near(prot - 0.04 * ann, 0.22646344115971923, 2e-15);

    for p in [0., 0.4, 1.] {
        let cp = model.conditional_default_probability(p, &m).unwrap();
        assert_eq!(model.conditional_loss_exceedance(p, &m, 0.).unwrap(), cp);
        assert_eq!(model.conditional_loss_exceedance(p, &m, -0.01).unwrap(), 1.);
        assert_eq!(model.conditional_loss_exceedance(p, &m, 1.).unwrap(), 0.);
        for market in [0., 1.] {
            let deterministic = GaussianSpotRecovery::new(&[], &[], market, 0.8).unwrap();
            near(
                deterministic
                    .conditional_loss_exceedance(p, &[], 0.5)
                    .unwrap(),
                p * (1. - market),
                1e-16,
            );
        }
    }
    // Even very concentrated *continuous* severity can straddle the market
    // mean. The probability isn't recovered from a rounded deterministic draw.
    let s = GaussianSpotRecovery::new(&[], &[], 0.5, 1e308).unwrap();
    near(
        s.conditional_loss_exceedance(0.4, &[], 0.5).unwrap(),
        0.2,
        2e-15,
    );
    assert!(s.conditional_loss_exceedance(1., &[], f64::NAN).is_err());
}

#[test]
fn scaled_factor_dot_can_cancel_intermediate_overflow() {
    let d = [0.57, 0.57, -0.57];
    let law = GaussianSpotRecovery::new(&d, &[0., 0., 0.], 0.4, 1.).unwrap();
    let m = [f64::MAX; 3];
    assert_eq!(law.conditional_default_probability(0.5, &m), Ok(0.));
    near(
        law.sample(&m, 0., 0.).unwrap().default_latent(),
        0.57 * f64::MAX,
        0.,
    );
}

#[test]
fn thin_recovery_tail_keeps_the_shape_at_unit_loading() {
    // At zero market factors the only severity shock is the recovery
    // idiosyncratic normal. Its variance is exactly e²(3−2e).
    let e = 0.5 * f64::EPSILON;
    let sd = e * (3. - 2. * e).sqrt();
    let loadings = [1f64.next_down(), 2f64.powi(-26).next_down()];
    for shape in [1e-20, e, sd, 2. * sd] {
        let law = GaussianSpotRecovery::new(&[0., 0.], &loadings, 0.5, shape).unwrap();
        let mut previous = 1.;
        for z in [-2., -1., 0., 1., 2.] {
            let k = ql_math::norm_cdf(z);
            let tail = law.conditional_loss_exceedance(1., &[0., 0.], k).unwrap();
            near(tail, ql_math::norm_cdf(-shape * z / sd), 2e-15);
            assert!(tail <= previous);
            previous = tail;
        }
    }
}

#[test]
fn shape_scales_large_market_factors_before_their_sum_overflows() {
    let law = GaussianSpotRecovery::new(&[0., 0.], &[0.7, 0.7], 0.5, f64::MAX).unwrap();
    for sign in [-1., 1.] {
        let f = [sign * f64::MAX; 2];
        let expected = ql_math::norm_cdf(sign * 1.4);
        near(
            law.conditional_spot_recovery(0.25, &f).unwrap(),
            expected,
            3e-16,
        );
        near(
            law.conditional_expected_loss(1., &f).unwrap(),
            1. - expected,
            3e-16,
        );
        near(law.sample(&f, 0., 0.).unwrap().recovery(), expected, 3e-16);
        for z in [1.2, 1.6] {
            let k = ql_math::norm_cdf(-sign * z);
            assert_eq!(
                law.conditional_loss_exceedance(1., &f, k).unwrap(),
                f64::from(sign * (z - 1.4) > 0.)
            );
        }
    }
}
