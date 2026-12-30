use ql_vol::{
    GlobalEssviSpec, SinkhornMotSpec, calibrate_global_essvi, evaluate_essvi_slice,
    positive_smooth_min, solve_sinkhorn_mot,
};

#[test]
fn positive_min_and_global_suffix_are_interior() {
    let m = positive_smooth_min(2.0, 3.0, 16.0).unwrap();
    assert!(m > 0.0 && m < 2.0);
    let s = GlobalEssviSpec {
        expiries: vec![0.5, 1.0],
        theta: vec![0.04, 0.08],
        rho: vec![-0.4, -0.3],
        psi: vec![0.2, 0.25],
        smooth_order: 16.0,
    };
    let r = calibrate_global_essvi(&s).unwrap();
    for (i, slice) in r.slices.iter().enumerate() {
        assert_eq!(
            (slice.theta, slice.rho, slice.psi),
            (s.theta[i], s.rho[i], s.psi[i])
        );
        assert!(
            (r.suffix_bounds[i] - 2.0 * (slice.theta / (1.0 + slice.rho.abs())).sqrt()).abs()
                < 1e-15
        );
    }
    assert_eq!(positive_smooth_min(1e-300, 1e300, 1e308).unwrap(), 1e-300);
    assert!(r.suffix_bounds.iter().all(|x| *x > 0.0 && x.is_finite()));
}

#[test]
fn global_caps_keep_their_units_at_very_different_variances() {
    // At rho=0.8 the curvature cap is 2 sqrt(theta)/sqrt(1.8).
    // Dividing the smallest positive theta by 1.8 first loses the skew.
    let theta = f64::from_bits(1);
    let spec = GlobalEssviSpec {
        expiries: vec![1.],
        theta: vec![theta],
        rho: vec![0.8],
        psi: vec![1.7 * theta.sqrt()],
        smooth_order: 16.,
    };
    let fit = calibrate_global_essvi(&spec).unwrap();
    let limit = 2. * theta.sqrt() / 1.8_f64.sqrt();
    assert!((fit.suffix_bounds[0] / limit - 1.).abs() < 1e-14);
    assert!(fit.slices[0].psi < limit);

    // The ratio of ATM variances overflows, while theta2 phi1 is about 0.1.
    let spec = GlobalEssviSpec {
        expiries: vec![1., 2.],
        theta: vec![1e-200, 1e109],
        rho: vec![-0.4, -0.4],
        psi: vec![1e-310, 0.4],
        smooth_order: 16.,
    };
    let fit = calibrate_global_essvi(&spec).unwrap();
    let limit = spec.psi[0] / spec.theta[0] * spec.theta[1];
    assert!((fit.slices[1].psi / limit - (1. - 1e-10)).abs() < 1e-14);
    assert!(fit.min_calendar > 0.);
}

#[test]
fn tiny_atm_variance_and_extreme_wings_stay_finite() {
    let s = ql_vol::EssviSlice {
        expiry: 1.0,
        theta: 1e-300,
        rho: 1.0 - f64::EPSILON,
        psi: 1e-150,
    };
    assert_eq!(evaluate_essvi_slice(&s, 0.0), s.theta);
    let k = 1e15;
    for x in [-k, k] {
        let expected = 0.5 * s.psi * k * (1.0 + x.signum() * s.rho);
        assert!((evaluate_essvi_slice(&s, x) / expected - 1.0).abs() < 1e-14);
    }
}

#[test]
fn projection_checks_both_wings_curvature_and_calendar() {
    let s = GlobalEssviSpec {
        expiries: vec![0.1, 0.3, 0.6, 1.0, 3.0],
        theta: vec![0.02, 0.01, 0.08, 0.09, 6.0],
        rho: vec![-0.7, 0.55, -0.5, 0.4, -0.2],
        psi: vec![1.0, 0.01, 0.8, 0.04, 6.0],
        smooth_order: 16.0,
    };
    let r = calibrate_global_essvi(&s).unwrap();
    assert!(r.min_butterfly > 0.0 && r.min_calendar > 0.0);
    for (i, b) in r.slices.iter().enumerate() {
        assert!(b.psi < r.suffix_bounds[i]);
        let d = 1.0 + b.rho.abs();
        assert!(b.psi * d < 4.0 && b.psi * b.psi * d < 4.0 * b.theta);
        if i > 0 {
            let a = &r.slices[i - 1];
            assert!(a.theta < b.theta && a.psi * b.theta > b.psi * a.theta);
            for sign in [-1.0, 1.0] {
                assert!(a.psi * (1.0 + sign * a.rho) < b.psi * (1.0 + sign * b.rho));
            }
            for k in -100..=100 {
                let x = k as f64 * 0.2;
                assert!(evaluate_essvi_slice(a, x) < evaluate_essvi_slice(b, x));
            }
        }
    }
}

#[test]
fn active_suffix_and_slice_sensitivities_match_finite_differences() {
    use ql_ad::{Dual, Real};
    fn outputs<T: Real>(rho: T) -> [T; 4] {
        let c = T::from_f64;
        let r = calibrate_global_essvi(&GlobalEssviSpec {
            expiries: vec![c(0.5), c(1.0)],
            theta: vec![c(0.04), c(0.18)],
            rho: vec![c(-0.2), rho],
            psi: vec![c(0.7), c(1.0)],
            smooth_order: 4.0,
        })
        .unwrap();
        [
            r.suffix_bounds[0],
            r.slices[0].psi,
            evaluate_essvi_slice(&r.slices[1], c(0.4)),
            r.min_butterfly,
        ]
    }
    let h = 1e-6;
    let ad = outputs(Dual::<1>::variable(0.5, 0));
    let up = outputs(0.5 + h);
    let dn = outputs(0.5 - h);
    for i in 0..ad.len() {
        let fd = (up[i] - dn[i]) / (2.0 * h);
        assert!(
            fd.abs() > 1e-6 && (fd - ad[i].d[0]).abs() < 1e-8,
            "{i} {fd} {:?}",
            ad[i]
        );
    }
}

#[test]
fn rejects_invalid_levels_and_unrepresentable_projection() {
    let s = GlobalEssviSpec {
        expiries: vec![0.5, 1.0],
        theta: vec![0.04, 0.1],
        rho: vec![0.4, -0.3],
        psi: vec![0.2, 0.3],
        smooth_order: 16.0,
    };
    for bad in [
        GlobalEssviSpec {
            expiries: vec![0.5, 0.5],
            ..s.clone()
        },
        GlobalEssviSpec {
            theta: vec![f64::MAX, 0.04],
            ..s.clone()
        },
        GlobalEssviSpec {
            theta: vec![0.0, 0.04],
            ..s.clone()
        },
        GlobalEssviSpec {
            psi: vec![f64::NAN, 0.04],
            ..s.clone()
        },
        GlobalEssviSpec {
            rho: vec![-1.0, 0.0],
            ..s.clone()
        },
        GlobalEssviSpec {
            smooth_order: f64::INFINITY,
            ..s
        },
    ] {
        assert!(calibrate_global_essvi(&bad).is_err());
    }
}

#[test]
fn sinkhorn_matches_marginals_on_symmetric_fixture() {
    let s = SinkhornMotSpec {
        x: vec![-1.0, 1.0],
        y: vec![-1.0, 1.0],
        source: vec![0.5, 0.5],
        target: vec![0.5, 0.5],
        epsilon: 0.1,
        iterations: 100,
        gauge_penalty: 1e-8,
    };
    let r = solve_sinkhorn_mot(&s).unwrap();
    assert!(r.marginal_error < 1e-8);
    assert!(
        r.coupling
            .iter()
            .flatten()
            .all(|x| *x >= 0.0 && x.is_finite())
    );
}

#[test]
fn invalid_positive_min_is_rejected() {
    assert!(positive_smooth_min(0.0, 1.0, 16.0).is_err());
}

#[test]
fn global_essvi_rejects_nonfinite_ad_derivative_lanes() {
    use ql_ad::Dual;

    let bad_rho = Dual::<1> {
        val: -0.999_999_999_999_999,
        d: [1e308],
    };
    let s = GlobalEssviSpec {
        expiries: vec![Dual::from_value(0.5), Dual::from_value(1.0)],
        theta: vec![Dual::from_value(0.08), Dual::from_value(0.04)],
        rho: vec![Dual::from_value(0.5), bad_rho],
        psi: vec![Dual::from_value(0.2), Dual::from_value(0.2)],
        smooth_order: 16.0,
    };
    assert!(calibrate_global_essvi(&s).is_err());
}

#[test]
fn smooth_min_keeps_the_input_scale_for_small_orders() {
    let x = 1e300;
    // Equal inputs give x * 2^(-1/q). The dimensionless multiplier
    // underflows here even though their product is representable.
    let m = positive_smooth_min(x, x, 1. / 1100.).unwrap();
    assert!((m / ((x * 2_f64.powi(-1000)) * 2_f64.powi(-100)) - 1.).abs() < 3e-13);
    // (x/y)^q = 0.1 even though x/y underflows.
    let m = positive_smooth_min(1e-250, 1e250, 1. / 500.).unwrap();
    assert!((m / (1e-250 * 1.1_f64.powi(-500)) - 1.).abs() < 3e-13);
}

#[test]
fn essvi_variance_survives_an_overflowing_wing_coordinate() {
    let s = ql_vol::EssviSlice {
        expiry: 1.,
        theta: 4.,
        rho: -0.25,
        psi: 2.,
    };
    let k = 1e308;
    // Both Gatheral–Jacquier bounds hold, with right slope psi*(1+rho)/2.
    let w = evaluate_essvi_slice(&s, k);
    assert!((w / k - 0.75).abs() < 1e-15, "{w}");
}

#[test]
fn atm_hessian_preserves_linear_theta_and_curved_strike_at_extreme_variances() {
    use ql_ad::{Dual2, Real};
    let c = Dual2::<2>::from_f64;
    for theta in [1e-300_f64, 1e-170, 0.04, 1e300] {
        let psi = theta.sqrt().min(1.);
        let slice = ql_vol::EssviSlice {
            expiry: c(1.),
            theta: Dual2::variable(theta, 0),
            rho: c(0.5),
            psi: c(psi),
        };
        let out = evaluate_essvi_slice(&slice, Dual2::variable(0., 1));
        assert_eq!(out.val(), theta);
        assert_eq!(out.d1, [1., psi * 0.5]);
        assert_eq!(out.d2[0], [0., 0.]);
        assert!((out.d2[1][1] / (0.375 * (psi / theta) * psi) - 1.).abs() < 1e-14);
    }
}
