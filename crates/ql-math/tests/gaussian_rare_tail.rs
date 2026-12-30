use ql_ad::{Dual2, Real, TapeScope};
use ql_math::{bivariate_normal_cdf as cdf, bivariate_normal_cdf_from_factors as factors};

fn relative(x: f64, y: f64, tol: f64) {
    assert!((x / y - 1.).abs() < tol, "{x:e} vs {y:e}");
}

#[test]
fn rejected_quantile_direction_rewinds_the_underlying_tape() {
    use ql_ad::{Jet1, TapeVar};
    use ql_math::{MathError, try_inv_norm_cdf};
    let _guard = TapeScope::guard_with_hessian();
    let p = TapeScope::with_active(|tx| tx.input(1e-320));
    TapeScope::set_mark();
    let mark = || TapeScope::with_active(|tx| (tx.len(), tx.mark()));
    let before = mark();
    assert!(matches!(
        try_inv_norm_cdf(Jet1::<TapeVar>::variable(p)),
        Err(MathError::NonFiniteEvaluation)
    ));
    assert_eq!(mark(), before);
}

#[test]
fn nested_orthants_follow_plackett_and_the_common_threshold_limit() {
    use ql_ad::Jet1;
    use ql_math::{bivariate_normal_pdf, scaled_bivariate_normal_cdf as scaled};
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let active = |x| J::variable(Jet1::variable(Dual2::variable(x, 0)));
    let tau = std::f64::consts::TAU;
    for r in [-0.95_f64, 0.2, 0.999] {
        let p = cdf(c(0.), c(0.), active(r));
        let s = ((1. - r) * (1. + r)).sqrt();
        // P(0,0) = 1/4 + asin(r)/(2π).
        relative(
            p.dv.v.d2[0][0],
            (1. + 2. * r * r) / (tau * s.powi(5)),
            1e-12,
        );
        relative(
            p.dv.dv.d2[0][0],
            (9. * r + 6. * r.powi(3)) / (tau * s.powi(7)),
            1e-12,
        );
        let a = Jet1::<Dual2<2>>::constant(Dual2::variable(0.3, 0));
        let b = Jet1::<Dual2<2>>::constant(Dual2::variable(-0.2, 1));
        let prob = cdf(a, b, Jet1::variable(Dual2::from_value(r)));
        let pdf = bivariate_normal_pdf(0.3, -0.2, r);
        let mixed = (0.3 + r * 0.2) * (-0.2 - r * 0.3) / (s * s);
        relative(prob.dv.d2[0][1], pdf * (r + mixed) / (s * s), 1e-11);
    }
    for s in [1e-10_f64, 1e-120, 1e-310] {
        let x = 0.5;
        // On the anti-diagonal the rescaled narrow wedge tends to
        // exp((x²−a²)/2)/(2π). On the diagonal it tends to Φ(a).
        let a = active(x);
        let p = scaled(c(-s.ln() + 0.5 * x * x), a, -a, c(-1.), s);
        relative(p.dv.v.d2[0][0], (3. * x - x.powi(3)) / tau, 5e-12);
        relative(p.dv.dv.d2[0][0], (x.powi(4) - 6. * x * x + 3.) / tau, 5e-12);
        let positive = scaled(c(0.), a, a, c(1.), s);
        relative(positive.dv.v.d2[0][0], (x * x - 1.) * x.norm_pdf(), 2e-10);
    }
}

#[test]
fn anti_diagonal_curvature_keeps_the_first_nonzero_term_at_a_unit_threshold() {
    use ql_ad::Jet1;
    for s in [1e-8_f64, 1e-30, 1e-140] {
        let a = Jet1::<Dual2<1>>::variable(Dual2::variable(1., 0));
        let lp = -s.ln() + 0.5;
        let p =
            ql_math::scaled_bivariate_normal_cdf(Jet1::from_f64(lp), a, -a, Jet1::from_f64(-1.), s);
        let direct = ql_math::scaled_bivariate_normal_cdf(
            Dual2::from_value(lp),
            a.v,
            -a.v,
            Dual2::from_value(-1.),
            s,
        );
        // Differentiating φ(x)[1−2Φ(sx/(1−ρ))] at x=1 cancels the
        // leading term. After rescaling, the next is s²/(24π).
        let expected = s * s / (24. * std::f64::consts::PI);
        relative(p.dv.d1[0], expected, 3e-13);
        relative(direct.d2[0][0], expected, 3e-13);
    }
}

#[test]
fn nested_quantile_composition_is_linear_through_four_orders() {
    use ql_ad::Jet1;
    use ql_math::try_inv_norm_cdf;
    type J = Jet1<Jet1<Dual2<1>>>;
    for p in [1e-300, 1e-80, 1e-8, 0.25, 0.5, 0.83, 1_f64.next_down()] {
        let scale = p.min(1. - p);
        let dp = J::variable(Jet1::variable(Dual2::variable(0., 0))) * scale;
        let probability = dp + p;
        let z = try_inv_norm_cdf(probability).unwrap();
        let error = z.norm_cdf() - probability;
        for lane in [
            error.dv.v.val,
            error.dv.v.d1[0],
            error.dv.v.d2[0][0],
            error.dv.dv.d2[0][0],
        ] {
            assert!(lane.abs() < scale * 5e-12, "p={p} error={lane:e}");
        }
    }
}

#[test]
fn signed_gaussian_spread_keeps_third_order_correlation_risk() {
    use ql_ad::Jet1;
    use ql_math::correlated_difference_std_dev as sd;
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    for (a, b, rho) in [
        (0.8, -0.5, 0.6),
        (-0.3, -0.7, -0.2),
        (1., 1., 1_f64.next_down()),
    ] {
        let r = J::variable(Dual2::variable(rho, 0));
        let d = sd(a, b, rho);
        let third = -3. * (a * b).powi(3) / d.powi(5);
        for scale in [1e-200, 1., 1e200] {
            let actual = sd(c(a * scale), c(b * scale), r);
            relative(actual.dv.d2[0][0] / scale, third, 2e-13);
        }
    }
}

#[test]
fn signed_gaussian_spread_risk_is_independent_of_loading_units() {
    use ql_math::correlated_difference_std_dev as sd;
    for (x, y, rho) in [(0.8, -0.5, 0.6), (-0.3, -0.7, -0.2), (0.25, 0.6, 0.7)] {
        let a = Dual2::<3>::variable(x, 0);
        let b = Dual2::variable(y, 1);
        let r = Dual2::variable(rho, 2);
        // Compute the norm in an orthogonal basis in ordinary units.
        let shared = a - r * b;
        let expected = (shared * shared + (Dual2::one() - r * r) * b * b).sqrt();
        for scale in [1e-200, 1., 1e200] {
            let actual = sd(a * scale, b * scale, r) / scale;
            relative(actual.val, expected.val, 1e-14);
            let guard = TapeScope::guard_with_capacity(16);
            let [u, v, t] =
                TapeScope::with_active(|tape| [x * scale, y * scale, rho].map(|z| tape.input(z)));
            let adj = TapeScope::gradient_from(sd(u, v, t));
            let reverse = [adj.gradient(u), adj.gradient(v), adj.gradient(t) / scale];
            for (i, grad) in reverse.into_iter().enumerate() {
                relative(grad, expected.d1[i], 1e-13);
                relative(actual.d1[i], expected.d1[i], 1e-13);
                for j in 0..3 {
                    relative(actual.d2[i][j], expected.d2[i][j], 1e-13);
                }
            }
            guard.stop().unwrap();
        }
    }
    let a = Dual2::<1>::variable(0.2, 0);
    assert_eq!(
        sd(a, -a, Dual2::from_value(-1.)).into_parts(),
        Dual2::zero().into_parts()
    );
    assert!(sd(1., 1., 1_f64.next_up()).is_nan());
}

#[test]
fn common_threshold_curvature_survives_nearly_identical_normals() {
    // d Phi_2(x,x;r) / dx = 2 phi(x) Phi(x sqrt((1-r)/(1+r))).
    for r in [0.8, 0.99999, 1_f64.next_down()] {
        let k = ((1. - r) / (1. + r)).sqrt();
        for x in [0., 0.5, -2.] {
            let a = Dual2::<2>::variable(x, 0);
            let v = cdf(a, a, Dual2::variable(r, 1));
            let density = 2. * x.norm_pdf();
            let slope = density * (k * x).norm_cdf();
            let bend = density * k * (k * x).norm_pdf();
            relative(v.d1[0], slope, 1e-14);
            relative(v.d2[0][0], bend - x * slope, 2e-13);
            if x != 0. {
                relative(v.d2[0][1], -x * bend / ((1. - r) * (1. + r)), 2e-13);
            }
        }
    }
}

#[test]
fn log_scaled_orthants_preserve_representable_risk_in_extreme_tails() {
    use ql_math::scaled_bivariate_normal_cdf as scaled;
    let c = Dual2::<1>::from_value;
    let seed = 1e300_f64;
    for lp in [-800., -745., -740., -700.] {
        let w = Dual2 {
            val: lp,
            d1: [seed],
            d2: [[0.]],
        };
        let v = scaled(w, c(0.), c(0.), c(0.), 1.);
        let expected = 0.25 * (lp + seed.ln()).exp();
        relative(v.d1[0], expected, 2e-13);
        relative(v.d2[0][0], expected * seed, 2e-13);
    }

    // At the origin, the derivative w.r.t. rho is 1/(2π s), s²=1-rho².
    // Both the seed squared and s² underflow before the quotient is taken.
    for (s, dr) in [(1e-120, 1e-180), (1e-200, 1e-300)] {
        let rho = Dual2 {
            val: 1.,
            d1: [dr],
            d2: [[0.]],
        };
        let v = scaled(c(0.), c(0.), c(0.), rho, s);
        relative(v.d1[0], dr / s / std::f64::consts::TAU, 2e-13);
        relative(v.d2[0][0], std::f64::consts::TAU.recip(), 2e-13);
    }
    // Independent normals let a large positive logarithm cancel one tiny tail.
    let lp = -ql_math::normal_log_cdf(-45.);
    assert!(lp.exp().is_infinite());
    relative(scaled(lp, -45., 0., 0., 1.), 0.5, 1e-14);
    assert!(scaled(0., 0., 0., 0.6, 0.6).is_nan());

    let x = Dual2 {
        val: 0.,
        d1: [1e308],
        d2: [[0.]],
    };
    let opposite = scaled(c(-800.), x, -x, c(0.8), 0.6);
    let expected = -6. * (2. * 1e308_f64.ln() - 800.).exp() / std::f64::consts::TAU;
    relative(opposite.d2[0][0], expected, 3e-13);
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

#[test]
fn scaled_orthant_can_fit_when_the_marginal_does_not() {
    use ql_math::scaled_bivariate_normal_cdf as scaled;
    let lp = 710.8;
    for r in [-0.85_f64, -0.1, 0.01, 0.1, 0.3, 0.5] {
        let s = ((1. - r) * (1. + r)).sqrt();
        let p = cdf(0., 1e-14, r);
        let expected = (lp + p.ln()).exp();
        assert!(expected.is_finite());
        relative(scaled(lp, 0., 1e-14, r, s), expected, 2e-13);
    }
    let s = f64::from_bits(1);
    let expected = (740. + s.ln() - std::f64::consts::TAU.ln()).exp();
    relative(scaled(740., 0., 0., -1., s), expected, 1e-13);
    // At opposite thresholds the conditional wedge has width O(s).
    for a in [-0.01, -1., -5., -20.] {
        let lp = -s.ln() + 0.5 * a * a;
        relative(
            scaled(lp, a, -a, -1., s),
            std::f64::consts::TAU.recip(),
            3e-13,
        );
    }
}

#[test]
fn opposite_active_thresholds_preserve_the_thin_wedge_derivatives() {
    use ql_math::scaled_bivariate_normal_cdf;
    let c = Dual2::<1>::from_value;
    for s in [1e-10_f64, 1e-20, 1e-200, 1e-310] {
        for x in [0., 0.5, -1., 2.] {
            let a = Dual2::variable(x, 0);
            let v = scaled_bivariate_normal_cdf(c(-s.ln() + 0.5 * x * x), a, -a, c(-1.), s);
            let unit = std::f64::consts::TAU.recip();
            assert!((v.val - unit).abs() < 1e-13);
            assert!((v.d1[0] + x * unit).abs() < 1e-13);
            assert!((v.d2[0][0] - (x * x - 1.) * unit).abs() < 1e-13);
        }
    }
}

#[test]
fn adjacent_anti_diagonal_thresholds_keep_the_small_difference_of_marginal_slopes() {
    // 96-digit evaluation of the two conditional marginals before subtraction.
    let a = Dual2::<1>::variable(0.5, 0);
    let b = Dual2 {
        val: (-0.5_f64).next_up(),
        d1: [-1.],
        d2: [[0.]],
    };
    let c = Dual2::from_value;
    let s = 1e-15_f64;
    let p = ql_math::scaled_bivariate_normal_cdf(c(-s.ln() + 0.125), a, b, c(-1.), s);
    relative(p.d1[0], -0.08523648489418308, 2e-13);
    relative(p.d2[0][0], -0.12785472734127462, 2e-13);
}

#[test]
fn scaled_curvature_tracks_the_joint_density_across_the_anti_diagonal() {
    use ql_math::scaled_bivariate_normal_cdf as scaled;
    let c = Dual2::<3>::from_value;
    let x = Dual2::variable(5., 0);
    let y = Dual2::variable(5., 1);
    let r = Dual2::variable(-0.8, 2);
    for lp in [0., 700.] {
        let v = scaled(c(lp), x, y, r, 0.6);
        let density = (lp - 125.).exp() / (0.6 * std::f64::consts::TAU);
        relative(v.d2[0][1], density, 2e-13);
    }
    let x = Dual2::variable(0.5, 0);
    let y = Dual2::variable((-0.5_f64).next_up(), 1);
    let v = scaled(c(37.), x, y, Dual2::variable(-1., 2), 1e-200);
    assert!(v.all_lanes_finite());
    assert_eq!(v.d2[2][2], 0.);
}

#[test]
fn three_factor_psd_is_symmetric_even_at_a_perfect_pair() {
    use ql_math::is_psd_correlation3;
    let check = |x, y, z, valid| {
        for [a, b, c] in [
            [x, y, z],
            [x, z, y],
            [y, x, z],
            [y, z, x],
            [z, x, y],
            [z, y, x],
        ] {
            assert_eq!(is_psd_correlation3(a, b, c), valid, "{a}, {b}, {c}");
        }
    };
    for s in [-1., 1.] {
        check(s, 0.5, s * 0.5, true);
        check(s, 0.5, s * 0.5_f64.next_up(), false);
        check(s * 1_f64.next_down(), 0.5, s * 0.500_000_001, true);
        check(s * 1_f64.next_down(), 0.5, s * 0.500_000_1, false);
        check(0.6, s * 0.8, 0., true);
        check(0.6, s * 0.81, 0., false);
    }
    for bad in [f64::NAN, f64::INFINITY, 1_f64.next_up(), -1_f64.next_up()] {
        check(0., 0., bad, false);
    }
}

#[test]
fn wedge_matches_three_ordered_bridges_at_shadow_and_opposite_corners() {
    use ql_ad::ScaledJetCoeff as W;
    use ql_math::brownian_bridge::wedge_2d_cell_log_survival;
    // Successive gaps of three independent bridges, divided by √2, have
    // correlation −1/2. Expand the Karlin–McGregor determinant and divide
    // by the unrestricted density to obtain the conditional survival law.
    for [a, b, c, d] in [
        [1_f64, 1., 1., 1.],
        [0.1, 10., 0.1, 10.],
        [1e-20, 1e20, 1e20, 1e-20],
        [1e20, 1e-20, 1e-20, 1e20],
        [1e-150, 1e150, 1., 2.],
        [3e-80, 1e82, 1e82, 3e-80],
    ] {
        let w = W::from_f64;
        let l = wedge_2d_cell_log_survival(w(a), w(b), w(1.), w(c), w(d), w(1.), -0.5).to_f64();
        let [x, y, z, t] = [a * b, c * d, b * c, a * d].map(|v| (-2. * v).exp());
        let hit = x + y - x * y * (z + t - z * t);
        relative(-l.exp_m1(), hit, 2e-13);
        relative(l.exp(), 1. - hit, 2e-13);
    }
}

#[test]
fn collinear_crossing_keeps_both_remote_boundary_layers() {
    use ql_ad::ScaledJetCoeff as W;
    use ql_math::brownian_bridge::wedge_2d_cell_log_survival;
    let w = W::from_f64;
    for (a, b) in [(0.1_f64, 0.1), (1., 1.), (50., 50.)] {
        let scale = 1e20;
        // The two close approaches occur at opposite endpoints. The
        // joint-normal correction is O(1/scale²) at these clearances.
        let l = wedge_2d_cell_log_survival(
            w(a / scale),
            w(scale),
            w(1.),
            w(scale),
            w(b / scale),
            w(1.),
            1.,
        )
        .to_f64();
        relative(l.exp(), (-2. * a).exp_m1() * (-2. * b).exp_m1(), 2e-13);
        let x = (-2. * a).exp();
        let y = (-2. * b).exp();
        relative(-l.exp_m1(), x + y - x * y, 2e-13);
    }
}
