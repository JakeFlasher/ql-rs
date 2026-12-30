use ql_ad::Dual;
use ql_curves::{
    Compounding, FixingPolicy, FlatForwardCurve, IndexFixings, InterestRate, RateIndex,
    SwapValuationDates, YieldTermStructure,
};
use ql_fixed_income::*;
use ql_instruments::{
    DatedFixedBond, DatedFixedCoupon, DatedPrincipal, IborCoupon, IborCouponConvention,
    OvernightMarket,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Frequency,
    Period, ScheduleBuilder,
};
use std::sync::Arc;

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "mismatch: actual={actual:.16}, expected={expected:.16}, diff={:.3e}, tol={tol:.3e}",
        (actual - expected).abs()
    );
}

#[test]
fn beta_cat_risk_validation_analytical_distribution_and_cpp_moment_convergence() {
    // Parameter validation: sigma^2 < mean * (max_loss - mean)
    assert!(BetaCatRisk::new(100.0, 50.0, 10.0, 31.0).is_err()); // 31^2 = 961 > 10 * 90 = 900
    assert!(BetaCatRisk::new(100.0, 50.0, 100.0, 5.0).is_err());
    assert!(BetaCatRisk::new(100.0, 0.0, 10.0, 5.0).is_err());

    // `testBetaRisk` from QuantLib `test-suite/catbonds.cpp`: BetaRisk(100, 100, 10, 15)
    let risk = BetaCatRisk::new(100.0, 100.0, 10.0, 15.0).unwrap();
    near(risk.lambda(), 0.01, 1e-16);
    near(risk.alpha(), 0.3, 1e-15);
    near(risk.beta(), 2.7, 1e-15);

    // Power-law change of variables `x = 100 * s^4` removes the integrable `x^(alpha - 1)`
    // singularity at `x = 0` (`alpha = 0.3 < 1`) so midpoint quadrature recovers exact moments!
    let n_grid = 40_000;
    let ds = 1.0 / n_grid as f64;
    let mut mass = 0.0;
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    for k in 0..n_grid {
        let s = (k as f64 + 0.5) * ds;
        let x = 100.0 * s.powi(5);
        let dx = 500.0 * s.powi(4) * ds;
        let p = risk.single_event_pdf(x) * dx;
        mass += p;
        m1 += x * p;
        m2 += x * x * p;
    }
    near(mass, 1.0, 1e-6);
    near(m1, 10.0, 1e-5);
    near(m2 - m1 * m1, 225.0, 1e-4);

    for x in [2.0, 10.0, 25.0, 60.0] {
        near(
            risk.single_event_cdf(x) + risk.single_event_survival(x),
            1.0,
            1e-15,
        );
    }

    // Compound-Poisson terminal distribution check over [2015-01-02, 2018-01-02] (`catbonds.cpp`)
    let start = Date::from_ymd(2015, 1, 2).unwrap();
    let end = Date::from_ymd(2018, 1, 2).unwrap();
    let moments = risk.window_aggregate_moments(start, end).unwrap();
    near(moments.expected_event_count, 0.03, 5e-5);
    near(moments.expected_aggregate_loss, 0.3, 5e-4);
    near(moments.variance_aggregate_loss, 9.75, 2e-2);

    // Monte Carlo digital loss probability & moments vs exact analytical formulas
    let active_risk = BetaCatRisk::new(100.0, 2.0, 25.0, 15.0).unwrap();
    let d0 = Date::from_ymd(2025, 1, 1).unwrap();
    let d1 = Date::from_ymd(2026, 1, 1).unwrap();
    let n_paths = 80_000;
    let book = active_risk
        .simulate_scenario_book(d0, d1, CatMeasure::Pricing, 0, n_paths, 42)
        .unwrap();

    let threshold = 35.0;
    let exact_digital_prob = active_risk
        .digital_loss_probability(d0, d1, threshold)
        .unwrap();

    let cpn = DatedFixedCoupon {
        accrual_start: d0,
        accrual_end: d1,
        reference_start: d0,
        reference_end: d1,
        payment_date: d1,
        ex_coupon_date: None,
        notional: 100.0,
        rate: InterestRate::try_new(0.05, DayCounter::Act365Fixed, Compounding::Simple).unwrap(),
    };
    let fixed_bond = DatedFixedBond::try_new(
        d0,
        vec![cpn],
        vec![DatedPrincipal {
            payment_date: d1,
            face_repaid: 100.0,
            amount: 100.0,
        }],
    )
    .unwrap();
    let cat_digital = DatedCatBond::from_fixed(
        &fixed_bond,
        CatCover {
            start: d0,
            end: d1,
            rule: CatLossRule::OccurrenceDigital { threshold },
        },
        CatCouponVesting::AtPayment,
    )
    .unwrap();
    let flat = FlatForwardCurve::new(d0, 0.03);
    let val = cat_digital
        .value(
            &book,
            SwapValuationDates::at(d0),
            CatEntitlement::Buyer,
            &flat,
            &DayCounter::Act365Fixed,
            None,
        )
        .unwrap();
    near(val.loss.loss_probability, exact_digital_prob, 4e-3);
}

#[test]
fn cpp_catbonds_floating_proportional_parity_and_par_fair_spread_round_trip() {
    // Replicate `testCatBondWithGeneratedEventsProportional` from `test-suite/catbonds.cpp`:
    // today = 22 Nov 2004, settlement = 23 Nov 2004, issue = 30 Nov 2004? Note in `DatedCatBond`,
    // settlement >= issue_date, so settle on 30 Nov 2004 (or issue 22 Nov 2004) for the 4Y semiannual USD Libor 6M cat bond!
    let as_of = Date::from_ymd(2004, 11, 22).unwrap();
    let issue = Date::from_ymd(2004, 11, 30).unwrap();
    let maturity = Date::from_ymd(2008, 11, 30).unwrap();
    let us_cal = Arc::new(BitsetCalendar::us_sofr());
    let dc_curve = DayCounter::Act360;

    let sched = ScheduleBuilder::new(issue, maturity, Period::Months(6), us_cal)
        .convention(Bdc::ModifiedFollowing)
        .termination_convention(Bdc::ModifiedFollowing)
        .rule(DateGenerationRule::Backward)
        .try_build()
        .unwrap();

    let usd_libor = Arc::new(RateIndex::usd_libor(Period::Months(6)).unwrap());
    let mut ibor_legs = Vec::new();
    for w in sched.dates().windows(2) {
        let coupon = IborCoupon::resolve(
            usd_libor.clone(),
            w[0],
            w[1],
            w[1],
            DayCounter::ActActIcma {
                frequency: Frequency::Semiannual,
            },
            None,
            IborCouponConvention {
                fixing_days: Some(1),
                ..IborCouponConvention::default()
            },
        )
        .unwrap();
        ibor_legs.push(CatIborCoupon {
            coupon,
            notional: 1_000_000.0,
            gearing: 1.0,
            spread: 0.0,
        });
    }
    let last_pay = ibor_legs.last().unwrap().coupon.payment_date();
    let principal = vec![DatedPrincipal {
        payment_date: last_pay,
        face_repaid: 1_000_000.0,
        amount: 1_000_000.0,
    }];
    let cover = CatCover {
        start: issue,
        end: last_pay,
        rule: CatLossRule::AggregateLayer {
            attachment: 500.0,
            exhaustion: 1500.0,
        },
    };
    let cat_bond = DatedCatBond::from_ibor(
        as_of,
        ibor_legs,
        principal.clone(),
        cover,
        CatCouponVesting::AtPayment,
    )
    .unwrap();

    let beta_risk = BetaCatRisk::new(5000.0, 50.0, 500.0, 500.0).unwrap();
    // Single-event analytical expected loss check in [500, 1500]
    let single_ev_loss = beta_risk.single_event_expected_loss(cover.rule).unwrap();
    assert!(single_ev_loss > 0.15 && single_ev_loss < 0.25);

    let book = beta_risk
        .simulate_scenario_book(as_of, last_pay, CatMeasure::Pricing, 0, 60_000, 20261201)
        .unwrap();

    let rf = FlatForwardCurve::new(as_of, 0.025);
    let disc = FlatForwardCurve::new(as_of, 0.03);
    let empty_fixings = IndexFixings::empty(&usd_libor);
    let market = OvernightMarket {
        as_of,
        history: &empty_fixings,
        policy: FixingPolicy::default(),
        forward: &rf as &dyn YieldTermStructure<f64>,
        curve_clock: &dc_curve,
    };
    let dates = SwapValuationDates {
        settlement: issue,
        npv_date: as_of,
        include_settlement_payments: false,
    };

    let val = cat_bond
        .value(
            &book,
            dates,
            CatEntitlement::Buyer,
            &disc,
            &dc_curve,
            Some(&market),
        )
        .unwrap();

    // Compare against C++ QuantLib `MonteCarloCatBondEngine` oracle (`CAT_BETA_CLEAN=96.5358`,
    // `LOSS_PROB=0.03148`, `EXH_PROB=0.00562`, `EXP_LOSS=0.01515`) within Monte Carlo SE!
    near(val.dirty_per_100.unwrap(), 96.5358, 0.15);
    near(val.loss.loss_probability, 0.0315, 3e-3);
    near(val.loss.exhaustion_probability, 0.0056, 2e-3);
    near(val.loss.loss_fraction_at_final_redemption, 0.01515, 2e-3);

    // Par fair-spread round-trip on the IBOR cat bond (`dirty_per_100 == 100.0` at settlement!)
    let fair_spread = solve_dated_cat_fair_spread(
        &cat_bond,
        &book,
        dates,
        CatEntitlement::Buyer,
        &disc,
        &dc_curve,
        Some(&market),
    )
    .unwrap();
    assert!(fair_spread > 0.005 && fair_spread < 0.02);

    let par_cat_bond = cat_bond.with_coupon_spread(fair_spread).unwrap();
    let par_val = par_cat_bond
        .value(
            &book,
            dates,
            CatEntitlement::Buyer,
            &disc,
            &dc_curve,
            Some(&market),
        )
        .unwrap();
    near(par_val.dirty_per_100.unwrap(), 100.0, 1e-12);
    near(par_val.settlement_value, 1_000_000.0, 1e-8);

    // Dual<2> AD sensitivity of fair cat spread wrt (forward_rate, discount_rate) vs FD
    let fair_spread_ad = |r_fwd: Dual<2>, r_dsc: Dual<2>| -> Dual<2> {
        let f_c = FlatForwardCurve::new(as_of, r_fwd);
        let d_c = FlatForwardCurve::new(as_of, r_dsc);
        let mkt = OvernightMarket {
            as_of,
            history: &empty_fixings,
            policy: FixingPolicy::default(),
            forward: &f_c as &dyn YieldTermStructure<Dual<2>>,
            curve_clock: &dc_curve,
        };
        solve_dated_cat_fair_spread(
            &cat_bond,
            &book,
            dates,
            CatEntitlement::Buyer,
            &d_c,
            &dc_curve,
            Some(&mkt),
        )
        .unwrap()
    };

    let s_dual = fair_spread_ad(Dual::variable(0.025, 0), Dual::variable(0.03, 1));
    near(s_dual.val, fair_spread, 1e-15);

    let fair_spread_f64 = |r_fwd: f64, r_dsc: f64| -> f64 {
        let f_c = FlatForwardCurve::new(as_of, r_fwd);
        let d_c = FlatForwardCurve::new(as_of, r_dsc);
        let mkt = OvernightMarket {
            as_of,
            history: &empty_fixings,
            policy: FixingPolicy::default(),
            forward: &f_c as &dyn YieldTermStructure<f64>,
            curve_clock: &dc_curve,
        };
        solve_dated_cat_fair_spread(
            &cat_bond,
            &book,
            dates,
            CatEntitlement::Buyer,
            &d_c,
            &dc_curve,
            Some(&mkt),
        )
        .unwrap()
    };
    let h = 1e-5;
    near(
        s_dual.d[0],
        (fair_spread_f64(0.025 + h, 0.03) - fair_spread_f64(0.025 - h, 0.03)) / (2.0 * h),
        1e-9,
    );
    near(
        s_dual.d[1],
        (fair_spread_f64(0.025, 0.03 + h) - fair_spread_f64(0.025, 0.03 - h)) / (2.0 * h),
        1e-9,
    );

    // Fixed-coupon cat bond par fair-spread round-trip (both Simple & Compounded)
    for comp in [
        Compounding::Simple,
        Compounding::Compounded(Frequency::Semiannual),
    ] {
        let fixed_cpns: Vec<_> = sched
            .dates()
            .windows(2)
            .map(|w| DatedFixedCoupon {
                accrual_start: w[0],
                accrual_end: w[1],
                reference_start: w[0],
                reference_end: w[1],
                payment_date: w[1],
                ex_coupon_date: None,
                notional: 1_000_000.0,
                rate: InterestRate::try_new(0.01, DayCounter::Act365Fixed, comp).unwrap(),
            })
            .collect();
        let fb = DatedFixedBond::try_new(as_of, fixed_cpns, principal.clone()).unwrap();
        let fixed_cat = DatedCatBond::from_fixed(&fb, cover, CatCouponVesting::AtPayment).unwrap();
        let fair_fixed_rate = solve_dated_cat_fair_spread(
            &fixed_cat,
            &book,
            dates,
            CatEntitlement::Buyer,
            &disc,
            &dc_curve,
            None,
        )
        .unwrap();
        let rebuilt = fixed_cat.with_coupon_spread(fair_fixed_rate).unwrap();
        let v_rebuilt = rebuilt
            .value(&book, dates, CatEntitlement::Buyer, &disc, &dc_curve, None)
            .unwrap();
        near(v_rebuilt.dirty_per_100.unwrap(), 100.0, 1e-10);
    }
}

#[test]
fn scaled_beta_moments_and_unrepresentable_path_clocks_are_checked() {
    let a = Date::from_ymd(2023, 1, 1).unwrap();
    let b = Date::from_ymd(2024, 1, 1).unwrap();
    for scale in [1e-200, 1., 1e200] {
        let risk = BetaCatRisk::new(100. * scale, 100., 10. * scale, 15. * scale).unwrap();
        near(risk.alpha(), 0.3, 2e-15);
        near(risk.beta(), 2.7, 5e-15);
        near(
            risk.single_event_expected_loss(CatLossRule::AggregateLayer {
                attachment: 0.,
                exhaustion: 100. * scale,
            })
            .unwrap(),
            0.1,
            1e-14,
        );
    }
    let risk = BetaCatRisk::new(1e201, 1e200, 1e200, 1e200).unwrap();
    let m = risk.window_aggregate_moments(a, b).unwrap();
    near(m.expected_aggregate_loss, 1., 1e-15);
    near(m.variance_aggregate_loss / 1e200, 2., 1e-15);
    assert!(BetaCatRisk::new(100., f64::from_bits(1), 10., 15.).is_err());
    let risk = BetaCatRisk::new(100., 1e-307, 10., 15.).unwrap();
    assert!(risk.window_aggregate_moments(a, b).is_err());
    assert!(
        risk.simulate_scenario_book(a, b, CatMeasure::Physical, 0, 1, 1)
            .is_err()
    );
    let risk = BetaCatRisk::new(100., 100., 10., 15.).unwrap();
    assert!(
        risk.simulate_scenario_book(a, b, CatMeasure::Physical, 0, usize::MAX, 1)
            .is_err()
    );
}

#[test]
fn analytical_beta_layers_retain_narrow_bands_and_both_tails() {
    for (m, a, b) in [
        (1., 0.6_f64, 0.6_f64.next_up()),
        (1., 0.99999999, 1.),
        (100., 100_f64.next_down(), 100.),
        (100., 99., 101.),
    ] {
        // Uniform severity gives the trapezoid under the linear survival function.
        let risk = BetaCatRisk::new(m, 100., m / 2., m / 12.0_f64.sqrt()).unwrap();
        let capped = b.min(m);
        let expected = 0.5 * ((m - a) + (m - capped)) / m * ((capped - a) / (b - a));
        let el = risk
            .single_event_expected_loss(CatLossRule::AggregateLayer {
                attachment: a,
                exhaustion: b,
            })
            .unwrap();
        near(el / expected, 1., 1e-12);
        near(risk.single_event_survival(a) / ((m - a) / m), 1., 1e-12);
    }
    let beta22 = BetaCatRisk::new(1., 10., 0.5, 0.05_f64.sqrt()).unwrap();
    let k = 0.6_f64;
    let el = beta22
        .single_event_expected_loss(CatLossRule::OccurrenceLayer {
            attachment: k,
            exhaustion: k.next_up(),
        })
        .unwrap();
    near(el, 1. - 3. * k * k + 2. * k * k * k, 1e-14);
}

#[test]
fn concentrated_symmetric_beta_retains_density_and_positive_part_at_the_mean() {
    // At this concentration the O(σ²) relative correction to the Gaussian
    // limits of both the density and the centered positive part is below one ulp.
    let sigma = 1e-10;
    let risk = BetaCatRisk::new(1., 10., 0.5, sigma).unwrap();
    let phi = 1. / std::f64::consts::TAU.sqrt();
    near(risk.single_event_pdf(0.5) * sigma, phi, 1e-13);
    let loss = risk
        .single_event_expected_loss(CatLossRule::OccurrenceLayer {
            attachment: 0.5,
            exhaustion: 1.,
        })
        .unwrap();
    near(loss / (2. * sigma), phi, 1e-13);
}

#[test]
fn beta_severity_retains_a_representable_density_at_subnormal_scaled_loss() {
    let m = 1e200;
    let x = 1e-200;
    let uniform = BetaCatRisk::new(m, 2., m / 2., m / 12.0_f64.sqrt()).unwrap();
    near(uniform.single_event_pdf(x) * m, 1., 2e-12);
    near(
        uniform
            .single_event_expected_loss(CatLossRule::OccurrenceLayer {
                attachment: x,
                exhaustion: m,
            })
            .unwrap(),
        0.5,
        1e-13,
    );
    // The arcsine CDF at x/M=10⁻⁴⁰⁰ is still representable.
    let arcsine = BetaCatRisk::new(m, 2., m / 2., m / 8.0_f64.sqrt()).unwrap();
    near(
        arcsine.single_event_cdf(x) * m,
        2. / std::f64::consts::PI,
        1e-12,
    );
}
