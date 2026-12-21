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
        assert_eq!(curve.default_probability(4.0, 2.25), -p);
        near(
            curve.conditional_default_probability(2.25, 4.0).val,
            p.val / survival,
            1e-35,
        );
        assert_eq!(curve.default_density(2.0), tiny);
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
