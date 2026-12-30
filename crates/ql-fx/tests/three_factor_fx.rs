use ql_ad::{Dual2, Real, TapeScope};
use ql_curves::FlatForwardCurve;
use ql_fx::{
    Adi3dConfig, CallableTarnPrdcSpec, FxSkewSpec, FxVolCalibrationInput, LsmcConfig,
    PiecewiseVolSchedule, PrdcError, PrdcFundingLeg, PrdcKnockoutTiming, PrdcNoteSpec,
    PrdcTarnSpec, TargetRedemptionStyle, XccyHybrid3fModel, XccyMarketCurves, XccyPrdc3fError,
    calibrate_3f_xccy_fx_vols, try_price_callable_tarn_prdc_adi_3d,
    try_price_callable_tarn_prdc_lsmc, try_price_prdc_note_hybrid, validate_corr_3x3,
};
use ql_time::Date;

type D = Dual2<1>;

fn model<T: Real>([sd, sf, sx]: [T; 3], [df, dx, fx]: [T; 3]) -> XccyHybrid3fModel<T> {
    XccyHybrid3fModel::constant_vol(
        T::one(),
        T::zero(),
        sd,
        T::zero(),
        sf,
        sx,
        df,
        dx,
        fx,
        FxSkewSpec::FlatLognormal,
    )
}

fn note<T: Real>(m: &XccyHybrid3fModel<T>) -> PrdcNoteSpec<T> {
    PrdcNoteSpec {
        notional: T::one(),
        spot_fx: m.spot_fx,
        r_dom: T::zero(),
        r_for: T::zero(),
        a_dom: m.a_dom,
        a_for: m.a_for,
        sigma_dom: m.sigma_dom.values[0],
        sigma_for: m.sigma_for.values[0],
        sigma_fx: m.sigma_fx.values[0],
        rho_fx_dom: m.rho_dom_fx,
        rho_fx_for: m.rho_for_fx,
        rho_dom_for: m.rho_dom_for,
        coupon_times: vec![1.],
        foreign_gearing: T::one(),
        domestic_gearing: T::one(),
        coupon_cap: T::one(),
        fx_knockout_barrier: None,
    }
}

fn calibration<T: Real>(m: &XccyHybrid3fModel<T>, quotes: Vec<T>) -> FxVolCalibrationInput<T> {
    FxVolCalibrationInput {
        maturities: (1..=quotes.len()).map(|i| i as f64).collect(),
        atm_implied_vols: quotes,
        a_dom: m.a_dom,
        a_for: m.a_for,
        sigma_dom: m.sigma_dom.clone(),
        sigma_for: m.sigma_for.clone(),
        rho_dom_for: m.rho_dom_for,
        rho_dom_fx: m.rho_dom_fx,
        rho_for_fx: m.rho_for_fx,
    }
}

fn relative(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-13 * expected.abs(),
        "{value} vs {expected}"
    );
}

#[test]
fn fx_vanilla_and_digital_retain_carry_smaller_than_a_forward_ulp() {
    use ql_fx::{
        FxSmileQuote, FxVannaVolgaSmile, garman_kohlhagen_price as price,
        garman_kohlhagen_spot_delta as delta, garman_kohlhagen_vega as vega,
    };
    let s = 100.;
    let sigma = 1e-18;
    let phi = (-0.5_f64).exp() / std::f64::consts::TAU.sqrt();
    for sign in [-1_f64, 1.] {
        let rd = sign * sigma;
        let smile = FxVannaVolgaSmile::new(
            s,
            rd,
            0.,
            1.,
            FxSmileQuote {
                atm_vol: sigma,
                rr_25d: 0.,
                bf_25d: 0.,
            },
        );
        assert_eq!(vega(s, s, 0., 1., rd, 0.), 0.);
        relative(vega(s, s, sigma, 1., rd, 0.), s * phi);
        for side in [-1_f64, 1.] {
            let call = side > 0.;
            let x = sign * side;
            let prob = x.norm_cdf();
            relative(price(s, s, 0., 1., rd, 0., call), s * sigma * x.max(0.));
            assert_eq!(
                delta(s, s, 0., 1., rd, 0., call),
                if x > 0. { side } else { 0. }
            );
            relative(delta(s, s, sigma, 1., rd, 0., call), side * prob);
            relative(smile.price_digital_cash_dom(s, call), prob);
            let c = D::from_value;
            let pv = price(c(s), c(s), D::variable(sigma, 0), c(1.), c(rd), c(0.), call);
            relative(pv.val, s * sigma * (phi + x * prob));
            relative(pv.d1[0], s * phi);
            relative(pv.d2[0][0], s * phi / sigma);
        }
    }
}

#[test]
fn narrow_coupon_price_and_cap_jets_match_surviving_terminal_density() {
    let z = D::zero();
    let sigma = 0.2_f64;
    let mut s = note(&model([z, z, D::from_value(sigma)], [z; 3]));
    for wall in [None, Some(1.2_f64)] {
        s.fx_knockout_barrier = wall.map(D::from_value);
        // Reflection principle for log spot with drift -sigma²/2.
        let digital = |k: f64| {
            let a = k / sigma + sigma * 0.5;
            match wall {
                None => (-a).norm_cdf(),
                Some(upper) => {
                    let b = upper.ln() / sigma;
                    let c = b + sigma * 0.5;
                    c.norm_cdf()
                        - a.norm_cdf()
                        - ((c - 2. * b).norm_cdf() - (a - 2. * b).norm_cdf()) / upper
                }
            }
        };
        for cap in [0_f64, 1e-18, 1e-16, 1e-12] {
            s.coupon_cap = D::variable(cap, 0);
            let k = cap.ln_1p();
            let bridge = wall.map_or(1., |u| {
                -(-2. * u.ln() * (u.ln() - k) / sigma.powi(2)).exp_m1()
            });
            let density = (k / sigma + sigma * 0.5).norm_pdf() * bridge / (sigma * (1. + cap));
            let pv = try_price_prdc_note_hybrid(&s, false).unwrap().npv;
            relative(pv.val, cap * digital((cap * 0.5).ln_1p()));
            relative(pv.d1[0], digital(k));
            relative(pv.d2[0][0], -density);
        }
    }

    // At a wall one ULP above strike, the live density is linear in
    // distance to the wall to relative order epsilon.
    let h = f64::EPSILON;
    let cap = h * 0.25;
    s.fx_knockout_barrier = Some(D::from_value(1. + h));
    s.coupon_cap = D::variable(cap, 0);
    let pv = try_price_prdc_note_hybrid(&s, false).unwrap().npv;
    let a = (sigma * 0.5).norm_pdf() * h / sigma.powi(3);
    relative(pv.val, a * cap * (h * h - h * cap + cap.powi(2) / 3.));
    relative(pv.d1[0], a * (h - cap).powi(2));
    relative(pv.d2[0][0], -2. * a * (h - cap));

    // At vanishing volatility the same wall can be several deviations
    // away. The leading payoff integrates z[phi(z)-phi(z-2b)] on [0,b].
    let sigma = 1e-16;
    let b = h / sigma;
    s.sigma_fx = D::from_value(sigma);
    s.coupon_cap = D::from_value(1e-14);
    let p = try_price_prdc_note_hybrid(&s, false).unwrap();
    relative(
        p.npv.val,
        sigma
            * (0_f64.norm_pdf()
                - (2. * b).norm_pdf()
                - 2. * b * ((-b).norm_cdf() - (-2. * b).norm_cdf())),
    );
    s.coupon_cap = D::variable(sigma, 0);
    let pv = try_price_prdc_note_hybrid(&s, false).unwrap().npv;
    let image = 1. - 2. * b;
    let d = b.norm_cdf() - 1_f64.norm_cdf() - (-b).norm_cdf() + image.norm_cdf();
    let upper_call =
        1_f64.norm_pdf() - image.norm_pdf() - 2. * b * ((-b).norm_cdf() - image.norm_cdf()) - d;
    relative(pv.val, p.npv.val - sigma * upper_call);
    relative(pv.d1[0], d);
    relative(pv.d2[0][0], (image.norm_pdf() - 1_f64.norm_pdf()) / sigma);

    s.sigma_fx = D::from_value(2.);
    s.domestic_gearing = z;
    let p = try_price_prdc_note_hybrid(&s, false).unwrap();
    relative(
        p.survival_probability.val,
        h * (1_f64.norm_pdf() + 1_f64.norm_cdf()),
    );

    // At eighteen standard deviations the upper wall has negligible hit
    // mass. The digital at nine deviations still has a nonzero premium.
    s.sigma_fx = D::from_value(0.01);
    s.domestic_gearing = D::from_value(1.1);
    s.coupon_cap = D::variable(1e-18, 0);
    s.fx_knockout_barrier = Some(D::from_value(1.2));
    let pv = try_price_prdc_note_hybrid(&s, false).unwrap().npv;
    let z = 1.1_f64.ln() / 0.01 + 0.005;
    relative(pv.val, 1e-18 * (-z).norm_cdf());
    relative(pv.d1[0], (-z).norm_cdf());
    relative(pv.d2[0][0], -z.norm_pdf() / 0.011);
}

#[test]
fn tiny_coupon_bound_is_retained_at_zero_or_similarly_small_volatility() {
    let z = D::zero();
    let mut s = note(&model([z; 3], [z; 3]));
    let cap = 1e-18;
    s.coupon_cap = D::variable(cap, 0);
    for sigma in [0., cap, 0.2] {
        s.sigma_fx = D::from_value(sigma);
        s.domestic_gearing = z;
        for wall in [None, Some(D::from_value(1.2))] {
            s.fx_knockout_barrier = wall;
            let v = try_price_prdc_note_hybrid(&s, false).unwrap();
            relative(v.npv.val, cap * v.survival_probability.val);
            relative(v.npv.d1[0], v.survival_probability.val);
        }
    }
    s.fx_knockout_barrier = None;
    s.domestic_gearing = D::one();
    s.sigma_fx = D::from_value(cap);
    let pv = try_price_prdc_note_hybrid(&s, false).unwrap().npv;
    relative(
        pv.val,
        cap * (0_f64.norm_pdf() - 1_f64.norm_pdf() + (-1_f64).norm_cdf()),
    );
    relative(pv.d1[0], (-1_f64).norm_cdf());
    relative(pv.d2[0][0], -1_f64.norm_pdf() / cap);
    s.coupon_cap = D::from_value(cap);
    s.sigma_fx = D::variable(0., 0);
    relative(
        try_price_prdc_note_hybrid(&s, false).unwrap().npv.d1[0],
        0_f64.norm_pdf(),
    );
}

#[test]
fn perfect_pairs_require_signed_matching_loadings_in_all_three_engines() {
    for sign in [-1., 1.] {
        for x in [0.5, 0.5_f64.next_up(), 0.5000001] {
            let mut r = [sign, 0.5, sign * x];
            for _ in 0..3 {
                let m = model([0., 0., 0.12], r);
                let check = m.validate();
                let pv = try_price_prdc_note_hybrid(&note(&m), false);
                let fit = calibrate_3f_xccy_fx_vols(&calibration(&m, vec![0.12]));
                if x == 0.5 {
                    check.unwrap();
                    assert!(pv.unwrap().npv > 0.);
                    relative(fit.unwrap().sigma_fx_schedule.values[0], 0.12);
                } else {
                    assert!(
                        matches!(check, Err(XccyPrdc3fError::InvalidCorrelation(_))),
                        "{r:?}"
                    );
                    assert!(matches!(pv, Err(PrdcError::InvalidInput(_))));
                    assert!(matches!(fit, Err(XccyPrdc3fError::InvalidCorrelation(_))));
                }
                r.rotate_left(1);
            }
        }
    }
    validate_corr_3x3(-0.5, -0.5, -0.5).unwrap();
    validate_corr_3x3(1_f64.next_down(), 0., 1e-8).unwrap();
    assert!(validate_corr_3x3(1_f64.next_down(), 0., 2e-8).is_err());
    let z = D::zero();
    let mut bad = z;
    bad.d2[0][0] = f64::NAN;
    assert!(validate_corr_3x3(z, bad, z).is_err());

    let _scope = TapeScope::guard();
    let r = TapeScope::with_active(|t| [1., 0.5, 0.5_f64.next_up()].map(|v| t.input(v)));
    let m = model([r[1]; 3], r);
    let snap = TapeScope::with_active(|t| t.len());
    assert!(try_price_prdc_note_hybrid(&note(&m), false).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
}

#[test]
fn near_perfect_rate_pair_preserves_the_second_fx_innovation_and_its_jet() {
    let curve = FlatForwardCurve::new(Date::from_ymd(2026, 1, 2).unwrap(), D::zero());
    let curves = XccyMarketCurves::single_foreign_curve(&curve, &curve);
    let (z, o) = (D::zero(), D::one());
    let spec = CallableTarnPrdcSpec::uniform(
        o,
        &[1.],
        o,
        o,
        z,
        o,
        None,
        o,
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: false,
        },
        None,
    );
    let cfg = LsmcConfig {
        stage1_paths: 32,
        stage2_paths: 64,
        substeps_per_year: 1,
        ..Default::default()
    };
    // With no rate volatility the payoff depends only on the common seeded FX draws.
    let price = |rdf: f64| {
        let c = D::variable(0.5, 0) * ((1. - rdf) * (1. + rdf)).sqrt();
        let m = model([z, z, D::from_value(0.2)], [D::from_value(rdf), z, c]);
        try_price_callable_tarn_prdc_lsmc(&m, &curves, &spec, &cfg)
            .unwrap()
            .npv
    };
    let a = price(0.);
    assert!(a.d1[0].abs() > 1e-5);
    for rdf in [1_f64.next_down(), -1_f64.next_down()] {
        let b = price(rdf);
        relative(b.val, a.val);
        relative(b.d1[0], a.d1[0]);
        relative(b.d2[0][0], a.d2[0][0]);
    }
}

#[test]
fn equal_rate_loadings_cancel_before_calibrating_a_small_fx_volatility() {
    let z = D::zero();
    let x = D::variable(1e-10, 0);
    for sd in [z, D::from_value(0.1)] {
        let m = model(
            [sd, sd, x],
            [D::one(), D::from_value(0.5), D::from_value(0.5)],
        );
        let v = m.total_forward_fx_variance(1.);
        relative(v.val, x.val * x.val);
        relative(v.d1[0], 2. * x.val);
        relative(v.d2[0][0], 2.);
        let fit = calibrate_3f_xccy_fx_vols(&calibration(&m, vec![x, x])).unwrap();
        for step in &fit.sigma_fx_schedule.values {
            relative(step.val, x.val);
            relative(step.d1[0], 1.);
        }
        let jac = fit.lower_triangular_jacobian;
        relative(jac[1][0], -1.);
        relative(jac[1][1], 2.);
    }
}

#[test]
fn matching_rate_hedges_keep_the_first_nonzero_reversion_spread() {
    let b = D::variable(1e-10, 0);
    let t = 5_f64;
    let sd = D::from_value(0.02);
    let x = b * t;
    // Integrate B(0,u) - B(b,u) = b u²/2 - b² u³/6 + O(b³).
    let mean = sd * t * t * x * (D::from_value(1. / 6.) - x / 24.);
    let squared = sd * sd * t.powi(3) * x * x * (D::from_value(0.05) - x / 36.);
    let z = D::zero();
    let mut at_zero = model([sd, sd, z], [D::one(), z, z]);
    at_zero.a_dom = D::variable(0., 0);
    let v = at_zero.total_forward_fx_variance(t);
    assert_eq!((v.val, v.d1[0]), (0., 0.));
    relative(v.d2[0][0], 0.02_f64.powi(2) * t.powi(5) / 10.);
    for (sx, rho) in [(0., 0.), (1e-11, 0.4)] {
        let expected = squared + mean * (2. * rho * sx) + sx * sx * t;
        for swap in [false, true] {
            let r = D::from_value(if swap { -rho } else { rho });
            let mut m = model([sd, sd, D::from_value(sx)], [D::one(), r, r]);
            if swap {
                m.a_dom = b
            } else {
                m.a_for = b
            }
            // Split the same constant rate loading to exercise the offset tenors.
            m.sigma_dom = PiecewiseVolSchedule::new(vec![0.1, 3.2, 5.], vec![sd; 3]);
            let value = m.total_forward_fx_variance(t);
            relative(value.val, expected.val);
            relative(value.d1[0], expected.d1[0]);
            relative(value.d2[0][0], expected.d2[0][0]);
            if sx > 0. {
                let mut input = calibration(&m, vec![(expected / t).sqrt()]);
                input.maturities = vec![t];
                let fit = calibrate_3f_xccy_fx_vols(&input).unwrap();
                relative(fit.sigma_fx_schedule.values[0].val, sx);
            }
        }
    }
}

#[test]
fn distinct_schedule_knots_keep_right_closed_intervals_even_one_ulp_apart() {
    let end = 1_f64.next_up();
    let mut m = model([0.; 3], [0.; 3]);
    m.sigma_fx = PiecewiseVolSchedule::new(vec![1., end], vec![0., 0.2]);
    assert_eq!(m.sigma_fx.value_at(1.), 0.);
    assert_eq!(m.sigma_fx.value_at(end), 0.2);
    relative(m.total_forward_fx_variance(end), 0.04 * (end - 1.));
    relative(
        XccyHybrid3fModel::state_variance(0., &m.sigma_fx, end),
        0.04 * (end - 1.),
    );
}

#[test]
fn deterministic_hybrid_coupons_preserve_zero_option_value_and_small_gearings() {
    for h in [None, Some(1.05)] {
        let mut s = note(&model([0.; 3], [0.; 3]));
        s.fx_knockout_barrier = h;
        assert_eq!(try_price_prdc_note_hybrid(&s, false).unwrap().npv, 0.);
        s.foreign_gearing = 1e-10;
        s.domestic_gearing = 0.;
        relative(
            try_price_prdc_note_hybrid(&s, false).unwrap().npv,
            s.foreign_gearing,
        );
        if h.is_some() {
            s.r_dom = 0.1;
            let ko = try_price_prdc_note_hybrid(&s, true).unwrap();
            assert_eq!(ko.survival_probability, 0.);
            assert_eq!(ko.expected_coupon_pv, 0.);
            relative(ko.npv, (-s.r_dom).exp());
        }
    }
}

#[test]
fn forward_uses_the_discount_ratio_before_multiplying_by_spot() {
    let curve = FlatForwardCurve::new(Date::from_ymd(2026, 1, 2).unwrap(), -500.);
    let curves = XccyMarketCurves::single_foreign_curve(&curve, &curve);
    let mut m = model([0.; 3], [0.; 3]);
    m.spot_fx = 1e200;
    relative(m.forward_fx(&curves, 1.).unwrap(), m.spot_fx);
}

fn cash_note(n: usize) -> CallableTarnPrdcSpec {
    let times: Vec<_> = (1..=n).map(|i| i as f64).collect();
    CallableTarnPrdcSpec::uniform(
        1.,
        &times,
        0.,
        0.,
        0.1,
        0.1,
        None,
        1.,
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: false,
        },
        None,
    )
}

#[test]
fn adi_checks_dimension_limits_before_building_axes() {
    let curve = FlatForwardCurve::new(Date::from_ymd(2026, 1, 2).unwrap(), 0.);
    let curves = XccyMarketCurves::single_foreign_curve(&curve, &curve);
    let m = model([0.01, 0.01, 0.1], [0.; 3]);
    for cfg in [
        Adi3dConfig {
            n_fx: usize::MAX,
            ..Default::default()
        },
        Adi3dConfig {
            steps_per_period: usize::MAX,
            ..Default::default()
        },
        Adi3dConfig {
            n_dom: usize::MAX,
            n_for: 3,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            try_price_callable_tarn_prdc_adi_3d(&m, &curves, &cash_note(1), &cfg),
            Err(XccyPrdc3fError::GridLimitExceeded(_))
        ));
    }
}

#[test]
fn deterministic_touch_is_an_event_not_a_partial_cell_average() {
    let curve = FlatForwardCurve::new(Date::from_ymd(2026, 1, 2).unwrap(), 0.);
    let curves = XccyMarketCurves::single_foreign_curve(&curve, &curve);
    let m = model([0.; 3], [0.; 3]);
    let mut spec = cash_note(2);
    spec.periods[0].fx_knockout_barrier = Some(1.);
    for n_fx in [10, 11] {
        let cfg = Adi3dConfig {
            n_fx,
            ..Default::default()
        };
        for (timing, want) in [
            (PrdcKnockoutTiming::PreCoupon, 0.),
            (PrdcKnockoutTiming::PostCoupon, 0.1),
        ] {
            spec.knockout_timing = timing;
            let report = try_price_callable_tarn_prdc_adi_3d(&m, &curves, &spec, &cfg).unwrap();
            relative(report.npv, want);
        }
    }
}

#[test]
fn tarn_uses_the_cumulative_gain_without_premature_redemption() {
    let curve = FlatForwardCurve::new(Date::from_ymd(2026, 1, 2).unwrap(), 0.);
    let curves = XccyMarketCurves::single_foreign_curve(&curve, &curve);
    let m = model([0.; 3], [0.; 3]);
    let cfg = LsmcConfig {
        stage1_paths: 32,
        stage2_paths: 32,
        substeps_per_year: 1,
        ..Default::default()
    };
    for (cap, want) in [(1e-16, 0.1), (1., 1.), (1_f64.next_up(), 1.1)] {
        let mut spec = cash_note(12);
        spec.periods[0].coupon_floor = 0.;
        spec.tarn = Some(PrdcTarnSpec {
            target_cap: cap,
            initial_accumulated: 0.,
            redemption_style: TargetRedemptionStyle::FullCoupon,
        });
        let mc = try_price_callable_tarn_prdc_lsmc(&m, &curves, &spec, &cfg).unwrap();
        relative(mc.npv, want);
        let adi =
            try_price_callable_tarn_prdc_adi_3d(&m, &curves, &spec, &Default::default()).unwrap();
        relative(adi.npv, want);
    }
}

#[test]
fn deterministic_issuer_call_retains_the_fixed_reference_delta() {
    let (z, o) = (D::zero(), D::one());
    let curve = FlatForwardCurve::new(Date::from_ymd(2026, 1, 2).unwrap(), z);
    let curves = XccyMarketCurves::single_foreign_curve(&curve, &curve);
    let mut m = model([z; 3], [z; 3]);
    m.spot_fx = D::variable(2.2, 0);
    let mut spec = CallableTarnPrdcSpec::uniform(
        o,
        &[1., 2.],
        o,
        o,
        z,
        o,
        Some(0),
        D::from_value(0.02),
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: false,
        },
        None,
    );
    spec.reference_fx = Some(D::from_value(2.));
    let out = try_price_callable_tarn_prdc_adi_3d(&m, &curves, &spec, &Default::default()).unwrap();
    relative(out.npv.val, 0.12);
    relative(out.npv.d1[0], 0.5);
    relative(out.spot_delta.val, 0.5);
    assert_eq!(out.spot_gamma.val, 0.);
}

#[test]
fn hybrid_atm_volatility_risk_matches_black_when_a_barrier_is_distant() {
    let z = D::zero();
    let vega = 1. / std::f64::consts::TAU.sqrt();
    for x in [0., 1e-16, 1e-10] {
        let mut s = note(&model([z, z, D::variable(x, 0)], [z; 3]));
        s.fx_knockout_barrier = Some(D::from_value(1.05));
        let v = try_price_prdc_note_hybrid(&s, false).unwrap();
        relative(v.npv.val, x * vega);
        relative(v.npv.d1[0], vega);
        assert_eq!(v.survival_probability.val, 1.);
    }
}

#[test]
fn one_step_domestic_discount_and_foreign_spot_are_martingales() {
    type J = ql_ad::Dual<1>;
    let (z, o) = (J::zero(), J::one());
    let curve = FlatForwardCurve::new(Date(0), z);
    let curves = XccyMarketCurves::single_foreign_curve(&curve, &curve);
    let cfg = LsmcConfig {
        stage1_paths: 32,
        stage2_paths: 8192,
        substeps_per_year: 1,
        ..Default::default()
    };
    for a in [0., 0.2] {
        for domestic in [true, false] {
            let v = J::variable(0.03, 0);
            let mut m = model(if domestic { [v, z, z] } else { [z, v, z] }, [z; 3]);
            m.a_dom = J::from_value(a);
            m.a_for = J::from_value(a);
            // Domestic principal, or one unit of foreign cash at the terminal fixing.
            let spec = CallableTarnPrdcSpec::uniform(
                o,
                &[1.],
                if domestic { z } else { o },
                z,
                z,
                J::from_value(100.),
                None,
                o,
                None,
                PrdcFundingLeg::OutrightNote {
                    include_principal: domestic,
                },
                None,
            );
            let p = try_price_callable_tarn_prdc_lsmc(&m, &curves, &spec, &cfg).unwrap();
            assert!((p.npv.val - 1.).abs() < 5. * p.std_error, "{p:?}");
            assert!(p.npv.d[0].abs() < 1e-3, "{p:?}");
        }
    }
}

// Integrate the final-maturity bond loadings directly over each half year.
// This bypasses both the short-rate transition and the stepwise convexity
// shifts. Conditioning on the published Philox draws gives a pathwise check.
fn two_step_coupon(a: f64, b: f64, [df, dx, fx]: [f64; 3], cfg: LsmcConfig) -> (f64, f64) {
    let (sd, sf, sx) = (0.03, 0.06, 0.15);
    let loading = |k: f64, u: f64| if k == 0. { u } else { -(-k * u).exp_m1() / k };
    let (d, f) = (|u| loading(a, u), |u| loading(b, u));
    let integral = |lo: f64, hi: f64, g: &dyn Fn(f64) -> f64| {
        let h = (hi - lo) / 2048.;
        let mut v = g(lo) + g(hi);
        for i in 1..2048 {
            v += g(lo + i as f64 * h) * if i % 2 == 0 { 2. } else { 4. };
        }
        v * h / 3.
    };
    let phi_d = 0.5 * sd * sd * integral(0., 1., &|u| d(u) * d(u));
    let phi_f =
        0.5 * sf * sf * integral(0., 1., &|u| f(u) * f(u)) - fx * sf * sx * integral(0., 1., &f);
    let steps = [0.5, 0.].map(|lo| {
        let integrate = |g: &dyn Fn(f64) -> f64| integral(lo, lo + 0.5, g);
        let md = 2. * integrate(&d);
        let mf = 2. * integrate(&f);
        let vd = integrate(&|u| (d(u) - md).powi(2));
        let vf = integrate(&|u| (f(u) - mf).powi(2));
        let slope = integrate(&|u| (d(u) - md) * (f(u) - mf)) / vd;
        let orth = integrate(&|u| (f(u) - mf - slope * (d(u) - md)).powi(2));
        (
            md,
            mf,
            vd.sqrt(),
            df * slope * vd.sqrt(),
            ((1. - df * df) * vf + df * df * orth).sqrt(),
        )
    });
    let y = (1. - df * df).sqrt();
    let z = if y > 0. { (fx - df * dx) / y } else { 0. };
    let rng = ql_mc::PhiloxRng::new(cfg.seed ^ 0x9E37_79B9_7F4A_7C15);
    let pairs = cfg.stage2_paths / 2;
    let mut prices = Vec::with_capacity(pairs);
    for p in 0..pairs as u64 {
        let (mut id, mut ifor, mut w) = (0., 0., 0.);
        for (i, (md, mf, bd, bf, orth)) in steps.into_iter().enumerate() {
            let [u, v, s, t] = rng.normal4(p, i as u32);
            let r = rng.normal4(p, i as u32 | 0x8000_0000)[0];
            id += sd * (md * u * 0.5_f64.sqrt() + bd * t);
            ifor += sf * (mf * (df * u + y * v) * 0.5_f64.sqrt() + bf * t + orth * r);
            w += (dx * u + z * v + (1. - dx * dx - z * z).sqrt() * s) * 0.5_f64.sqrt();
        }
        let price = |sign: f64| {
            let discount = (-phi_d - sign * id).exp();
            let spot = (phi_d - phi_f - 0.5 * sx * sx + sign * (id - ifor + sx * w)).exp();
            discount * (0.7 * spot - 0.55).clamp(0., 0.27)
        };
        prices.push(0.5 * (price(1.) + price(-1.)));
    }
    let mean = prices.iter().sum::<f64>() / pairs as f64;
    let variance =
        prices.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (pairs * (pairs - 1)) as f64;
    (mean, variance.sqrt())
}

#[test]
fn integrated_rate_shocks_match_terminal_bond_loadings_and_the_quanto_shift() {
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let curves = XccyMarketCurves::single_foreign_curve(&curve, &curve);
    let cfg = LsmcConfig {
        stage1_paths: 32,
        stage2_paths: 64,
        substeps_per_year: 2,
        ..Default::default()
    };
    let spec = CallableTarnPrdcSpec::uniform(
        1.,
        &[1.],
        0.7,
        0.55,
        0.,
        0.27,
        None,
        1.,
        None,
        PrdcFundingLeg::OutrightNote {
            include_principal: false,
        },
        None,
    );
    for (a, b, rho) in [
        (0., 0., [0.35, -0.2, 0.4]),
        (0.25, 0.1, [-0.65, 0.12, -0.5]),
        (0.1, 8., [0.25, 0.4, -0.6]),
        (4., 7., [-0.35, 0.25, -0.2]),
        (0.1, 0.10000001, [1., 0.2, 0.2]),
        (8.000001, 8., [-1., 0.2, -0.2]),
    ] {
        let mut m = model([0.03, 0.06, 0.15], rho);
        m.a_dom = a;
        m.a_for = b;
        let actual = try_price_callable_tarn_prdc_lsmc(&m, &curves, &spec, &cfg).unwrap();
        let (price, se) = two_step_coupon(a, b, rho, cfg);
        assert!((actual.npv - price).abs() < 2e-13, "{actual:?} vs {price}");
        assert!((actual.std_error - se).abs() < 2e-13, "{actual:?} vs {se}");
    }
}
