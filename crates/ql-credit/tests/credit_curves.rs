use ql_ad::{Dual2, Real};
use ql_credit::*;
use ql_curves::FlatForwardCurve;
use ql_time::{Date, DayCounter};

fn origin() -> Date {
    Date::from_ymd(2024, 5, 15).unwrap()
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "got {a} vs expected {b} (tol={tol})");
}

#[test]
fn flat_density_hazard_and_conditional_pd_preserve_denominator_risk() {
    use ql_ad::Jet1;
    let p = Jet1::<Dual2<1>>::variable(Dual2::variable(0.02, 0));
    for interpolation in [
        DefaultDensityInterpolation::BackwardFlat,
        DefaultDensityInterpolation::Linear,
    ] {
        let curve =
            InterpolatedDefaultDensityCurve::try_new(origin(), vec![4.], vec![p], interpolation)
                .unwrap();
        let t = 3.;
        let third = 6. * t * t / (1. - t * p.val()).powi(4);
        near(curve.hazard_rate(t).dv.d2[0][0], third, 5e-14);
        near(
            curve.conditional_default_probability(t, t + 0.5).dv.d2[0][0],
            0.5 * third,
            3e-14,
        );
    }
}

#[test]
fn spreaded_and_factor_spreaded_hazard_curves_identities_and_guards() {
    let d = origin();
    let base = SurvivalProbabilityCurve::new(d, vec![1.0, 3.0, 5.0], vec![0.02, 0.035, 0.05]);

    // Constant additive spread: S(t) = S_0(t) * exp(-s * t).
    let s = 0.012;
    let spreaded = SpreadedHazardRateCurve::try_new_constant(base.clone(), s).unwrap();
    for t in [0.0, 0.4, 1.0, 2.2, 3.0, 4.7, 7.5] {
        near(
            spreaded.survival_probability(t),
            base.survival_probability(t) * (-s * t).exp(),
            1e-15,
        );
        near(spreaded.hazard_rate(t), base.hazard_rate(t) + s, 1e-15);
        near(
            spreaded.default_density(t),
            spreaded.survival_probability(t) * spreaded.hazard_rate(t),
            1e-15,
        );
    }

    // Negative tightening spread is valid while h_0(t) + s >= 0 everywhere, rejected when < 0.
    assert!(SpreadedHazardRateCurve::try_new_constant(base.clone(), -0.015).is_ok());
    assert!(SpreadedHazardRateCurve::try_new_constant(base.clone(), -0.025).is_err());

    // Piecewise spread with distinct interior knots [0.5, 2.0, 4.0].
    let pw = SpreadedHazardRateCurve::try_new_piecewise(
        base.clone(),
        vec![0.5, 2.0, 4.0],
        vec![0.005, -0.01, 0.02],
    )
    .unwrap();
    assert_eq!(pw.pillar_times(), &[0.5, 1.0, 2.0, 3.0, 4.0, 5.0]);
    // Integral of base + pw up to t = 2.5:
    // (0,0.5]: 0.02+0.005=0.025 -> 0.0125
    // (0.5,1.0]: 0.02-0.01=0.01 -> 0.005
    // (1.0,2.0]: 0.035-0.01=0.025 -> 0.025
    // (2.0,2.5]: 0.035+0.02=0.055 -> 0.0275 => sum = 0.070.
    near(pw.survival_probability(2.5), (-0.070f64).exp(), 1e-15);
    near(
        pw.default_probability(0.5, 2.5),
        pw.survival_probability(0.5) - pw.survival_probability(2.5),
        1e-15,
    );

    // Constant multiplicative factor: S(t) = S_0(t)^alpha.
    let alpha = 1.75;
    let factored = FactorSpreadedHazardRateCurve::try_new_constant(base.clone(), alpha).unwrap();
    for t in [0.0, 0.8, 2.4, 6.0] {
        near(
            factored.survival_probability(t),
            base.survival_probability(t).powf(alpha),
            1e-15,
        );
    }
    let rel = FactorSpreadedHazardRateCurve::try_new_relative_spread(base.clone(), 0.75).unwrap();
    near(
        rel.survival_probability(4.2),
        factored.survival_probability(4.2),
        1e-15,
    );
    assert!(FactorSpreadedHazardRateCurve::try_new_constant(base, -0.1).is_err());

    // Dual2 AD propagation through SpreadedHazardRateCurve into IsdaCdsEngine.
    type D = Dual2<2>;
    let h0 = D::variable(0.02, 0);
    let sp = D::variable(0.01, 1);
    let base_ad = SurvivalProbabilityCurve::new(d, vec![5.0], vec![h0]);
    let spr_ad = SpreadedHazardRateCurve::try_new_constant(base_ad, sp).unwrap();
    let s3 = spr_ad.survival_probability(3.0);
    near(s3.val, (-0.09f64).exp(), 1e-15);
    near(s3.d1[0], -3.0 * (-0.09f64).exp(), 1e-15);
    near(s3.d1[1], -3.0 * (-0.09f64).exp(), 1e-15);
    near(s3.d2[0][1], 9.0 * (-0.09f64).exp(), 1e-14);

    let disc = FlatForwardCurve::new(d, D::from_value(0.04));
    let cds = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 1_000_000.0,
        running_spread: 0.01,
        recovery_rate: 0.4,
        payment_times: vec![1.0, 2.0, 3.0],
        accrual_fractions: vec![1.0, 1.0, 1.0],
    };
    let pv = IsdaCdsEngine::try_price(&cds, &disc, spr_ad.as_survival_curve()).unwrap();
    near(pv.npv.d1[0], pv.npv.d1[1], 1e-9);
}

#[test]
fn spreaded_hazards_preserve_adjacent_pillars_and_validate_each_interval() {
    let end = 1.0_f64.next_up();
    let base = SurvivalProbabilityCurve::new(origin(), vec![1.0, end], vec![0.01, 0.30]);
    let spread = SpreadedHazardRateCurve::try_new_constant(base.clone(), 0.0).unwrap();
    let factor = FactorSpreadedHazardRateCurve::try_new_constant(base.clone(), 1.0).unwrap();
    assert_eq!(spread.as_survival_curve(), &base);
    assert_eq!(factor.as_survival_curve(), &base);

    // Only the interval (1, end] has a negative transformed hazard.
    assert_eq!(
        SpreadedHazardRateCurve::try_new_piecewise(
            base,
            vec![1.0, end, 2.0],
            vec![0.0, -0.31, 0.0],
        ),
        Err(CreditError::InvalidInput)
    );
}

#[test]
fn failed_hazard_transforms_rewind_the_tape() {
    use ql_ad::TapeScope;
    let _guard = TapeScope::guard();
    let (hazard, spread) = TapeScope::with_active(|t| (t.input(0.01), t.input(-1.1)));
    let base = SurvivalProbabilityCurve::new(origin(), vec![1.0], vec![hazard]);
    let before = TapeScope::with_active(|t| t.len());
    assert!(SpreadedHazardRateCurve::try_new_constant(base.clone(), spread).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(FactorSpreadedHazardRateCurve::try_new_relative_spread(base, spread).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn failed_density_construction_and_extrapolation_rewind_the_tape() {
    use ql_ad::TapeScope;
    let _guard = TapeScope::guard();
    let density = TapeScope::with_active(|t| t.input(0.4));
    let curve = |end| {
        InterpolatedDefaultDensityCurve::try_new(
            origin(),
            vec![end],
            vec![density],
            DefaultDensityInterpolation::Linear,
        )
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(curve(3.0).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let valid = curve(2.0).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert!(valid.try_survival_probability(3.0).is_err());
    assert!(
        valid
            .conditional_default_probability(1.0, 3.0)
            .val()
            .is_nan()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn small_default_masses_survive_large_earlier_losses() {
    use DefaultDensityInterpolation::{BackwardFlat, Linear};
    type D = Dual2<1>;
    let tiny = D::variable(1e-20, 0);
    for (scheme, survival, area) in [(BackwardFlat, 0.5, 5.25), (Linear, 0.25, 4.6875)] {
        let curve = InterpolatedDefaultDensityCurve::try_new(
            origin(),
            vec![1.0, 2.0, 3.0],
            vec![D::from_value(0.5), tiny, tiny * 3.0],
            scheme,
        )
        .unwrap();
        let p = curve.default_probability(2.25, 4.0);
        near(p.val, area * tiny.val, 1e-35);
        near(p.d1[0], area, 1e-15);
        assert_eq!(
            curve.default_probability(4.0, 2.25).into_parts(),
            (-p).into_parts()
        );
        near(
            curve.conditional_default_probability(2.25, 4.0).val,
            p.val / survival,
            1e-35,
        );
        assert_eq!(curve.default_density(2.0).into_parts(), tiny.into_parts());
    }
}

#[test]
fn density_prefixes_retain_the_remaining_survival_near_exhaustion() {
    use DefaultDensityInterpolation::{BackwardFlat, Linear};
    use ql_ad::{TapeScope, TapeVar};
    fn curve<T: Real>(
        scheme: DefaultDensityInterpolation,
        end: usize,
        tiny: T,
    ) -> Result<InterpolatedDefaultDensityCurve<T>, CreditError> {
        let first = 1. - f64::EPSILON / 2.;
        let (start, high) = if scheme == Linear {
            (0, 2. * first)
        } else {
            (1, first)
        };
        let mut densities = vec![tiny; end + 1 - start];
        densities[0] = T::from_f64(high);
        InterpolatedDefaultDensityCurve::try_new(
            origin(),
            (start..=end).map(|i| i as f64).collect(),
            densities,
            scheme,
        )
    }

    let _guard = TapeScope::guard_with_hessian();
    for (scheme, first_weight) in [(BackwardFlat, 0.), (Linear, 0.5)] {
        let scale = TapeScope::with_active(|t| t.input(1.));
        let tiny: TapeVar = scale * 4e-17;
        let before = TapeScope::with_active(|t| t.len());
        assert!(curve(scheme, 7, tiny).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let valid = curve(scheme, 3, tiny).unwrap();
        let x = Dual2::<1>::variable(1., 0) * 4e-17;
        let start = Dual2::from_value(f64::EPSILON / 2.) - x * first_weight;
        let expected = x * 2. / start;
        let got = valid.conditional_default_probability(1., 3.);
        let (_, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&got, &[scale]));
        near(got.val, expected.val, 1e-15);
        near(g[0], expected.d1[0], 1e-14);
        near(h[0][0], expected.d2[0][0], 1e-14);
        for t in [1., 1.5, 2., 3., 3.1] {
            near(
                valid.try_survival_probability(t).unwrap().val,
                start.val - (t - 1.) * x.val,
                3e-32,
            );
        }
        near(valid.max_survivable_time(), 1. + start.val / x.val, 1e-14);
        assert!(valid.try_survival_probability(4.).is_err());
    }
}

#[test]
fn linear_density_keeps_the_positive_remainder_within_a_period() {
    for remaining in [f64::EPSILON / 2., f64::EPSILON] {
        let first = 1. - remaining;
        let tiny = Dual2::<1>::variable(1., 0) * (remaining * 0.995 / 1.5);
        let curve = InterpolatedDefaultDensityCurve::try_new(
            origin(),
            vec![0., 1., 2.],
            vec![Dual2::from_value(2. * first), tiny, tiny],
            DefaultDensityInterpolation::Linear,
        )
        .unwrap();
        for t in [0.4245600626628431, 0.49, 0.5, 0.51, 0.9999999930816903] {
            let tail = first * (1. - t) * (1. - t) + tiny * (0.5 * (1. - t) * (1. + t));
            let survival = remaining - tiny * 0.5 + tail;
            let expected = (tail + tiny) / survival;
            let actual = curve.conditional_default_probability(t, 2.);
            near(curve.survival_probability(t).val / survival.val, 1., 2e-15);
            assert!(actual.val <= 1.);
            near(actual.val, expected.val, 1e-14);
            near(actual.d1[0], expected.d1[0], 1e-14);
            near(actual.d2[0][0], expected.d2[0][0], 1e-13);
        }
    }
}

#[test]
fn interpolated_default_density_curve_backward_flat_and_linear() {
    let d = origin();

    // Backward-flat unconditional density: p(t) = 0.02 on (0, 2], 0.03 on (2, 5].
    let bf = InterpolatedDefaultDensityCurve::try_new(
        d,
        vec![2.0, 5.0],
        vec![0.02, 0.03],
        DefaultDensityInterpolation::BackwardFlat,
    )
    .unwrap();
    near(bf.survival_probability(0.0), 1.0, 0.0);
    near(bf.survival_probability(1.5), 1.0 - 0.03, 1e-15);
    near(bf.survival_probability(3.5), 1.0 - (0.04 + 0.045), 1e-15);
    near(bf.survival_probability(5.0), 0.87, 1e-15);
    near(bf.max_survivable_time(), 5.0 + 0.87 / 0.03, 1e-12);
    assert!(bf.try_survival_probability(35.0).is_err());

    // Piecewise-linear unconditional density starting at t = 0:
    // p(0) = 0.01, p(2) = 0.03, p(5) = 0.06 => integral(2) = 0.04, integral(5) = 0.04 + 0.135 = 0.175.
    let dates = [d, d.add_days(730), d.add_days(1825)];
    let lin = InterpolatedDefaultDensityCurve::from_dates(
        &dates,
        vec![0.01, 0.03, 0.06],
        DayCounter::Act365Fixed,
        DefaultDensityInterpolation::Linear,
    )
    .unwrap();
    near(lin.survival_probability(2.0), 0.96, 1e-15);
    near(lin.survival_probability(5.0), 0.825, 1e-15);

    // Verify -S'(t) == p(t), S(t) * h(t) == p(t), and conditional survival factorization.
    let eps = 1e-5;
    for t in [0.4, 1.3, 2.7, 4.4] {
        let num_deriv =
            -(lin.survival_probability(t + eps) - lin.survival_probability(t - eps)) / (2.0 * eps);
        near(num_deriv, lin.default_density(t), 1e-10);
        near(
            lin.survival_probability(t) * lin.hazard_rate(t),
            lin.default_density(t),
            1e-15,
        );
    }
    let s1 = lin.survival_probability(1.2);
    let s2 = lin.survival_probability(3.8);
    let q12 = lin.conditional_default_probability(1.2, 3.8);
    near(s1 * (1.0 - q12), s2, 1e-15);
    near(lin.default_probability(1.2, 3.8), s1 - s2, 1e-15);

    // Reject density curves whose cumulative default mass reaches or exceeds 1.0 on [0, max_time].
    assert!(
        InterpolatedDefaultDensityCurve::try_new(
            d,
            vec![0.0, 4.0],
            vec![0.2, 0.3],
            DefaultDensityInterpolation::Linear,
        )
        .is_err()
    );

    // Dual2 sensitivities wrt density nodes.
    type D = Dual2<2>;
    let p0 = D::variable(0.01, 0);
    let p1 = D::variable(0.03, 1);
    let lin_ad = InterpolatedDefaultDensityCurve::try_new(
        d,
        vec![0.0, 2.0],
        vec![p0, p1],
        DefaultDensityInterpolation::Linear,
    )
    .unwrap();
    // At t = 1.0: p(1) = 0.5*p0 + 0.5*p1; integral(1) = 0.75*p0 + 0.25*p1 = 0.015; S(1) = 0.985.
    let s_ad = lin_ad.survival_probability(1.0);
    near(s_ad.val, 0.985, 1e-15);
    near(s_ad.d1[0], -0.75, 1e-15);
    near(s_ad.d1[1], -0.25, 1e-15);
    let h_ad = lin_ad.hazard_rate(1.0);
    near(h_ad.val, 0.02 / 0.985, 1e-15);
    assert!(h_ad.all_lanes_finite());
}

#[test]
fn explicit_cds_periods_separate_exposure_and_payment_times() {
    type D = Dual2<2>;
    let (r, h): (f64, f64) = (0.03, 0.02);
    let g = r + h;
    let discount = FlatForwardCurve::new(origin(), D::variable(r, 0));
    // Include a knot inside the premium period on each side of step-in.
    let credit =
        SurvivalProbabilityCurve::new(origin(), vec![0.3, 0.75, 2.0], vec![D::variable(h, 1); 3]);
    let mut cds = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 100.0,
        running_spread: 0.01,
        recovery_rate: 0.4,
        payment_times: vec![1.25],
        accrual_fractions: vec![],
    };
    let t = 0.5;
    let value =
        IsdaCdsEngine::try_price_with_accruals(&cds, &discount, &credit, t, &[(0.0, 1.0)]).unwrap();
    // Discounted density h exp(-(r+h)s) and its first moment on [t,1].
    let mass = ((-g * t).exp() - (-g).exp()) * h / g;
    let accrued = ((t + 1.0 / g) * (-g * t).exp() - (1.0 + 1.0 / g) * (-g).exp()) * h / g;
    let scheduled = (-1.25 * r - h).exp();
    near(value.protection_leg_npv.val, 60.0 * mass, 2e-14);
    near(value.accrual_on_default_npv.val, accrued, 2e-14);
    near(
        value.fair_spread.val,
        0.6 * mass / (scheduled + accrued),
        2e-15,
    );
    let premium = value.premium_leg_npv;
    near(premium.val, scheduled, 2e-15);
    near(premium.d1[0], -1.25 * scheduled, 2e-15);
    near(premium.d1[1], -scheduled, 2e-15);
    near(premium.d2[0][1], 1.25 * scheduled, 2e-15);

    cds.payment_times = vec![1.0];
    let price = |t, start| {
        IsdaCdsEngine::try_price_with_accruals(&cds, &discount, &credit, t, &[(start, 1.0)])
            .unwrap()
    };
    let [period, plain] = [
        price(0.0, 0.0),
        IsdaCdsEngine::try_price(&cds, &discount, &credit).unwrap(),
    ]
    .map(|p| {
        [
            p.protection_leg_npv,
            p.premium_leg_npv,
            p.accrual_on_default_npv,
            p.risky_annuity,
            p.npv,
            p.fair_spread,
        ]
        .map(D::into_parts)
    });
    assert_eq!(period, plain);
    // Protection may precede the first coupon without any premium due yet.
    let forward_coupon = price(0.0, 0.5);
    near(
        forward_coupon.protection_leg_npv.val,
        60.0 * (1.0 - (-g).exp()) * h / g,
        2e-14,
    );
    near(forward_coupon.premium_leg_npv.val, 0.5 * (-g).exp(), 2e-15);
    near(
        forward_coupon.accrual_on_default_npv.val,
        accrued - t * mass,
        2e-14,
    );
}

#[test]
fn explicit_cds_periods_reject_invalid_timing_and_restore_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let cds = CreditDefaultSwap {
        side: ProtectionSide::Buyer,
        notional: 1.0,
        running_spread: 0.01,
        recovery_rate: 0.4,
        payment_times: vec![1.0, 2.0],
        accrual_fractions: vec![],
    };
    TapeScope::start_recording();
    let hazard = TapeScope::with_active(|t| t.input(0.02));
    let credit = SurvivalProbabilityCurve::new(origin(), vec![2.0], vec![hazard]);
    let price = |date, t, periods: &[(f64, f64)]| {
        let discount = FlatForwardCurve::new(date, TapeVar::from_f64(0.03));
        IsdaCdsEngine::try_price_with_accruals(&cds, &discount, &credit, t, periods)
    };
    let before = TapeScope::with_active(|t| t.len());
    let periods = &[(0.0, 1.0), (1.0, 2.0)][..];
    for (date, step_in, invalid) in [
        (origin().add_days(1), 0.0, periods),
        (origin(), -0.1, periods),
        (origin(), f64::NAN, periods),
        (origin(), 2.0, periods),
        (origin(), 0.0, &periods[..1]),
        (origin(), 0.0, &[(0.0, 1.0), (0.5, 2.0)]),
        (origin(), 0.0, &[(0.0, 1.0), (1.0, 2.1)]),
        (origin(), 0.0, &[(0.0, 1.0), (1.0, f64::NAN)]),
    ] {
        assert_eq!(
            price(date, step_in, invalid).unwrap_err(),
            CreditError::InvalidInput
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    let val = price(origin(), 1.0, periods).unwrap();
    near(val.premium_leg_npv.val(), 0.01 * (-0.1_f64).exp(), 1e-16);
    near(
        TapeScope::gradient_from(val.premium_leg_npv).gradient(hazard),
        -2.0 * val.premium_leg_npv.val(),
        1e-16,
    );
    TapeScope::stop_recording();
}

#[test]
fn quarterly_cds_schedule_ends_exactly_at_maturity_and_respects_the_grid_limit() {
    let edge = 0.25 * ql_time::MAX_SCHEDULE_PERIODS as f64;
    for t in [f64::NAN, f64::INFINITY, -1., 0., edge.next_up()] {
        assert_eq!(
            quarterly_cds_payment_times(t),
            Err(CreditError::InvalidInput)
        );
    }
    for t in [
        f64::from_bits(1),
        0.5_f64.next_down(),
        0.5,
        0.5_f64.next_up(),
        edge,
    ] {
        let grid = quarterly_cds_payment_times(t).unwrap();
        assert_eq!(grid.len(), (t * 4.).ceil() as usize);
        assert_eq!(grid.last(), Some(&t));
        assert!(grid.windows(2).all(|p| p[0] < p[1]));
    }
}

#[test]
fn density_integrals_keep_product_residuals_and_subnormal_widths() {
    type D = Dual2<1>;
    for scheme in [
        DefaultDensityInterpolation::BackwardFlat,
        DefaultDensityInterpolation::Linear,
    ] {
        let curve =
            |t, p| InterpolatedDefaultDensityCurve::try_new(origin(), vec![t], vec![p], scheme);
        // Binary 1/3 is just below one third, even though its rounded triple is 1.
        let p = D::variable(1. / 3., 0);
        let valid = curve(3., p).unwrap();
        let survival = valid.try_survival_probability(3.).unwrap();
        assert_eq!(survival.val, (-p.val).mul_add(3., 1.));
        assert_eq!(survival.d1[0], -3.);
        assert!(curve(3., D::from_value(p.val.next_up())).is_err());
        assert!(curve(4., D::from_value(0.25)).is_err());

        let dt = f64::from_bits(1);
        let p = D::variable(1., 0) * 1e307;
        let small = curve(dt, p).unwrap().default_probability(0., dt);
        assert_eq!(small.val, dt * p.val);
        assert_eq!(small.d1[0], dt * p.val);
    }
}

#[test]
fn large_hazard_can_have_a_finite_density_after_survival_underflows() {
    type D = Dual2<1>;
    let t = 7.5e-306;
    let h = D::variable(1., 0) * 1e308;
    let base = SurvivalProbabilityCurve::new(origin(), vec![1.], vec![h]);
    let additive = SpreadedHazardRateCurve::try_new_constant(base.clone(), D::zero()).unwrap();
    let factor = FactorSpreadedHazardRateCurve::try_new_constant(base.clone(), D::one()).unwrap();
    let through_trait = |curve: &dyn DefaultProbabilityTermStructure<D>| curve.default_density(t);
    let z = h.val * t;
    let expected = (h.val.ln() - z).exp();
    assert_eq!(base.survival_probability(t).val, 0.);
    for got in [
        base.default_density(t),
        additive.default_density(t),
        factor.default_density(t),
        through_trait(&additive),
        through_trait(&factor),
    ] {
        near(got.val / expected, 1., 1e-13);
        near(got.d1[0] / (expected * (1. - z)), 1., 1e-13);
        near(got.d2[0][0] / (expected * z * (z - 2.)), 1., 1e-13);
    }
}

#[test]
fn tiny_density_is_conditioned_before_rounding_on_both_curve_clocks() {
    use ql_ad::{TapeScope, TapeVar};
    let d = origin();
    let tiny = f64::from_bits(1);
    let first = 1. - f64::EPSILON / 2.;
    let expected = tiny / (1. - first);
    for scheme in [
        DefaultDensityInterpolation::BackwardFlat,
        DefaultDensityInterpolation::Linear,
    ] {
        let (target, knots, head, start) = match scheme {
            DefaultDensityInterpolation::BackwardFlat => (
                DefaultCurveTarget::BackwardFlatDefaultDensity,
                vec![1., 2.],
                vec![first],
                1.,
            ),
            DefaultDensityInterpolation::Linear => (
                DefaultCurveTarget::LinearDefaultDensity,
                vec![1., 3., 4.],
                vec![0.5 * first, 0.],
                3.,
            ),
        };
        let mut densities = head.clone();
        densities.push(tiny);
        let strict =
            InterpolatedDefaultDensityCurve::try_new(d, knots.clone(), densities.clone(), scheme)
                .unwrap();
        let dated = PiecewiseDefaultCurve::try_new(
            d,
            DayCounter::Act365Fixed,
            target,
            knots
                .iter()
                .map(|t| d.add_days((365. * t) as i32))
                .collect(),
            densities,
        )
        .unwrap();
        let linear = scheme == DefaultDensityInterpolation::Linear;
        let area = |dt: f64| {
            if linear {
                if dt < 1. { 0.5 * dt * dt } else { dt - 0.5 }
            } else {
                dt
            }
        };
        for curve in [&strict as &dyn DefaultProbabilityTermStructure, &dated] {
            let mut last = 0.;
            for dt in [0.125, 0.5, 0.75, 1., 1.5] {
                let t = start + dt;
                let p = curve.conditional_default_probability(start, t);
                assert_eq!(p, expected * area(dt));
                assert_eq!(
                    curve.hazard_rate(t),
                    expected * if linear { dt.min(1.) } else { 1. }
                );
                assert!(p > last);
                last = p;
            }
        }
        let mut ds: Vec<_> = head.iter().copied().map(Dual2::<1>::from_value).collect();
        ds.push(Dual2::variable(1., 0) * tiny);
        let forward =
            InterpolatedDefaultDensityCurve::try_new(d, knots.clone(), ds, scheme).unwrap();
        let result = forward.conditional_default_probability(start, start + 0.5);
        assert_eq!(result, Dual2::variable(1., 0) * (expected * area(0.5)));
        let _guard = TapeScope::guard_with_hessian();
        let scale = TapeScope::with_active(|t| t.input(1.));
        let mut ds: Vec<_> = head.into_iter().map(TapeVar::from_f64).collect();
        ds.push(scale * tiny);
        let reverse = InterpolatedDefaultDensityCurve::try_new(d, knots, ds, scheme).unwrap();
        let p = reverse.conditional_default_probability(start, start + 0.5);
        let (v, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&p, &[scale]));
        assert_eq!(
            (v, g[0], h[0][0]),
            (result.val, result.d1[0], result.d2[0][0])
        );
    }
}

#[test]
fn conditional_mass_saturates_only_on_the_clamped_curve() {
    let d = origin();
    let strict = InterpolatedDefaultDensityCurve::try_new(
        d,
        vec![1.],
        vec![0.25],
        DefaultDensityInterpolation::BackwardFlat,
    )
    .unwrap();
    let dated = PiecewiseDefaultCurve::try_new(
        d,
        DayCounter::Act365Fixed,
        DefaultCurveTarget::BackwardFlatDefaultDensity,
        vec![d.add_days(365)],
        vec![0.25],
    )
    .unwrap();
    let mut previous = 0.;
    for t in [3., 3.5, 4f64.next_down(), 4., 4f64.next_up(), 5.] {
        let got = dated.conditional_default_probability(3., t);
        assert_eq!(got, (t - 3.).min(1.));
        assert!(got >= previous);
        previous = got;
        let p = strict.conditional_default_probability(3., t);
        if t < 4. {
            assert_eq!(p, got);
        } else {
            assert!(p.is_nan());
        }
    }
    assert!(dated.conditional_default_probability(4., 5.).is_nan());
    assert_eq!(dated.default_density(4.), 0.25);
    assert_eq!(dated.default_density(4f64.next_up()), 0.);

    use ql_ad::TapeScope;
    let _guard = TapeScope::guard_with_hessian();
    let density = TapeScope::with_active(|a| a.input(0.25));
    for target in [
        DefaultCurveTarget::BackwardFlatDefaultDensity,
        DefaultCurveTarget::LinearDefaultDensity,
    ] {
        let curve = PiecewiseDefaultCurve::try_new(
            d,
            DayCounter::Act365Fixed,
            target,
            vec![d.add_days(365)],
            vec![density],
        )
        .unwrap();
        let before = TapeScope::with_active(|a| a.len());
        for t in [4., 5.] {
            assert!(curve.hazard_rate(t).val().is_nan());
            assert!(
                curve
                    .conditional_default_probability(t, t + 1.)
                    .val()
                    .is_nan()
            );
            assert_eq!(TapeScope::with_active(|a| a.len()), before);
        }
        let h = curve.hazard_rate(3.);
        assert_eq!(h.val(), 1.);
        assert_eq!(TapeScope::gradient_from(h).gradient(density), 16.);
    }
}

#[test]
fn density_conditioning_retains_finite_high_rates_and_large_survival_seeds() {
    use ql_ad::Dual;
    for scheme in [
        DefaultDensityInterpolation::BackwardFlat,
        DefaultDensityInterpolation::Linear,
    ] {
        let c =
            InterpolatedDefaultDensityCurve::try_new(origin(), vec![4e-309], vec![1e308], scheme)
                .unwrap();
        for t in [1e-309, 2e-309, 4e-309] {
            near(
                c.hazard_rate(t) / 1e308,
                1. / c.survival_probability(t),
                5e-16,
            );
        }
    }
    let mut first = Dual::<1>::from_value(0.75);
    first.d[0] = 1e308;
    let c = InterpolatedDefaultDensityCurve::try_new(
        origin(),
        vec![1., 2.],
        vec![first, Dual::from_value(1e-310)],
        DefaultDensityInterpolation::BackwardFlat,
    )
    .unwrap();
    let p = c.conditional_default_probability(1., 1.5);
    assert_eq!(p.val, 2. * 1e-310);
    near(p.d[0], 8. * (1e308 * 1e-310), 1e-15);
}
