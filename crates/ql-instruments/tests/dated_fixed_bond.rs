use ql_ad::Dual2;
use ql_curves::{Compounding, InterestRate};
use ql_instruments::{
    DatedBondPrice::{Clean, Dirty},
    DatedFixedBond, DatedFixedBondError, DatedFixedCoupon, DatedPrincipal,
};
use ql_time::{BitsetCalendar, Date, DayCounter, Frequency::Semiannual};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x} != {y}");
}
fn coupon(from: Date, to: Date, face: f64, rate: f64, dc: DayCounter) -> DatedFixedCoupon {
    DatedFixedCoupon {
        accrual_start: from,
        accrual_end: to,
        reference_start: from,
        reference_end: to,
        payment_date: to,
        ex_coupon_date: None,
        notional: face,
        rate: InterestRate::try_new(rate, dc, Compounding::Simple).unwrap(),
    }
}
fn principal(pay: Date, face: f64) -> DatedPrincipal {
    DatedPrincipal {
        payment_date: pay,
        face_repaid: face,
        amount: face,
    }
}

#[test]
fn nested_quote_risk_matches_one_year_zero_coupon_inversions() {
    use ql_ad::{Jet1, Real};
    use ql_instruments::{CallableBondTreeConfig, FixedRateBondSpec};
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual};
    type J = Jet1<Dual2<1>>;
    let a = d(2025, 1, 1);
    let b = d(2026, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let bond = DatedFixedBond::try_new(a, vec![], vec![principal(b, 100.)]).unwrap();
    let fixed = FixedRateBondSpec::new(
        a,
        b,
        0.,
        Annual,
        100.,
        BitsetCalendar::weekend_only().into(),
        Unadjusted,
        dc.clone(),
    )
    .resolve(a);
    let tree = CallableBondTreeConfig {
        steps: 8,
        rate_volatility: 0.01,
        exercises: vec![],
    };
    let p = J::variable(Dual2::variable(0.97, 0));
    let price = p * 100.;
    let base = ql_curves::FlatForwardCurve::new(a, J::from_f64(0.02));
    let check = |x: J, expected: J| {
        close(x.val(), expected.val(), 1e-12);
        close(x.dv.val, expected.dv.val, 1e-11);
        close(x.dv.d1[0], expected.dv.d1[0], 1e-10);
        close(x.dv.d2[0][0], expected.dv.d2[0][0], 1e-9);
    };
    let y = |comp| {
        bond.yield_from_price(a, Dirty(price), dc.clone(), comp)
            .unwrap()
    };
    let annual = p.powf(-1.) - 1.;
    check(y(Compounding::Compounded(Annual)), annual);
    check(fixed.yield_to_maturity(price), annual);
    check(y(Compounding::Continuous), -p.ln());
    let spread = -p.ln() - 0.02;
    check(fixed.z_spread(&base, price), spread);
    check(fixed.option_adjusted_spread(&base, price, &tree), spread);
    check(
        bond.z_spread(a, Dirty(price), &base, &dc, Compounding::Continuous)
            .unwrap(),
        spread,
    );
}

#[test]
fn inclusive_curve_clock_prices_a_new_floater_at_par_without_reset_date_accrual() {
    use ql_instruments::{FixedRateBondSpec, FloatingRateBondSpec};
    use ql_time::BusinessDayConvention::Unadjusted;
    let a = d(2025, 1, 1);
    let spec = FloatingRateBondSpec {
        effective_date: a,
        maturity_date: a.add_months(12, false),
        gearing: 1.,
        spread: 0.,
        cap: None,
        floor: None,
        frequency: Semiannual,
        notional: 100.,
        calendar: BitsetCalendar::weekend_only().into(),
        bdc: Unadjusted,
        day_counter: DayCounter::Act360IncludeLast,
    };
    let fixed = FixedRateBondSpec::new(
        a,
        spec.maturity_date,
        0.06,
        Semiannual,
        100.,
        spec.calendar.clone(),
        Unadjusted,
        spec.day_counter.clone(),
    )
    .resolve(a);
    for (i, start) in [a, a.add_months(6, false)].into_iter().enumerate() {
        let curve = ql_curves::FlatForwardCurve::new(start, 0.06);
        let bond = spec.clone().resolve(start);
        assert_eq!(fixed.accrued_interest(start), 0.);
        assert_eq!(bond.accrued_interest(start, &curve), 0.);
        close(
            bond.dirty_price_from_curves(&curve, &curve, 0.),
            100.,
            1e-13,
        );
        close(
            bond.clean_price_from_curves(&curve, &curve, 0.),
            100.,
            1e-13,
        );

        // The next day is inside the period even though the inclusive
        // year fraction back to the coupon start is zero.
        let next = start.add_days(1);
        let curve = ql_curves::FlatForwardCurve::new(next, 0.06);
        let started = spec.clone().resolve(next);
        let tau = f64::from(started.payment_dates[i] - start) / 360.;
        let rate = (0.06 * tau).exp_m1() / tau;
        close(started.coupon_rate(&curve, i), rate, 1e-15);
        close(
            started.accrued_interest(next, &curve),
            100. * rate * 2. / 360.,
            1e-15,
        );
    }
}

#[test]
fn zero_coupon_has_face_at_maturity_and_no_remaining_value_afterward() {
    let settlement = d(2025, 1, 7);
    let curve = ql_curves::FlatForwardCurve::new(settlement, 0.06);
    for (days, expected) in [(0, 100.), (-1, 0.), (-30, 0.)] {
        let bond = ql_instruments::ZeroCouponBondSpec {
            settlement_date: settlement,
            maturity_date: settlement.add_days(days),
            face_value: 100.,
            day_counter: DayCounter::Act360IncludeLast,
        }
        .resolve();
        assert_eq!(bond.dirty_price_from_curve(&curve), expected);
        assert_eq!(bond.dirty_price(0.06), expected);
        assert_eq!(bond.macaulay_duration(0.06), 0.);
        assert_eq!(bond.modified_duration(0.06), 0.);
        assert_eq!(bond.convexity(0.06), 0.);
        assert!(bond.yield_to_maturity(99.).is_nan());
        assert_eq!(bond.z_spread(&curve, expected), 0.);
    }
}

#[test]
fn future_bond_cash_at_zero_curve_time_remains_entitled() {
    use ql_instruments::{FixedRateBondSpec, FloatingRateBondSpec, TimeBasket};
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual, Thirty360Convention};
    let settlement = d(2025, 1, 30);
    let curve = ql_curves::FlatForwardCurve::new(settlement, 0.06);
    let spec = FloatingRateBondSpec {
        effective_date: d(2024, 1, 31),
        maturity_date: d(2025, 1, 31),
        gearing: 1.,
        spread: 0.02,
        cap: None,
        floor: None,
        frequency: Annual,
        notional: 100.,
        calendar: BitsetCalendar::weekend_only().into(),
        bdc: Unadjusted,
        day_counter: DayCounter::Thirty360(Thirty360Convention::European),
    };
    let bond = spec.clone().resolve(settlement);
    assert_eq!(bond.payment_times, [0.]);
    assert_eq!(bond.dirty_price_from_curves(&curve, &curve, 0.), 102.);
    assert!(bond.discount_margin(&curve, &curve, 102.).is_nan());
    let fixed = FixedRateBondSpec::new(
        spec.effective_date,
        spec.maturity_date,
        spec.spread,
        spec.frequency,
        spec.notional,
        spec.calendar,
        spec.bdc,
        spec.day_counter.clone(),
    )
    .resolve(settlement);
    let basket =
        TimeBasket::<f64>::from_fixed_rate_bond(settlement, &spec.day_counter, &fixed).unwrap();
    assert_eq!(
        basket.present_value(&curve, &spec.day_counter).unwrap(),
        102.
    );
    assert_eq!(basket.amount_at(spec.maturity_date), 102.);
}

#[test]
fn long_initial_icma_coupon_allocates_cash_before_the_regular_reference_start() {
    let (issue, reference, pay) = (d(2024, 12, 1), d(2025, 1, 1), d(2025, 7, 1));
    let mut c = coupon(
        issue,
        pay,
        1_000.,
        0.06,
        DayCounter::ActActIcma {
            frequency: Semiannual,
        },
    );
    c.reference_start = reference;
    let b = DatedFixedBond::try_new(issue, vec![c], vec![principal(pay, 1_000.)]).unwrap();
    close(b.cashflows()[0].amount, 30. * (1. + 31. / 184.), 1e-13);
    close(
        b.accrued_per_100(reference).unwrap(),
        3. * 31. / 184.,
        1e-14,
    );
}

#[test]
fn seasoned_coupon_dates_price_inverse_and_yield_risk() {
    let (issue, maturity, settle) = (d(2023, 1, 1), d(2025, 1, 1), d(2024, 4, 1));
    let cf = (1..=4)
        .map(|i| {
            coupon(
                issue.add_months(6 * (i - 1), false),
                issue.add_months(6 * i, false),
                100.,
                0.06,
                DayCounter::Act365Fixed,
            )
        })
        .collect();
    let b = DatedFixedBond::try_new(issue, cf, vec![principal(maturity, 100.)]).unwrap();
    let comp = Compounding::Compounded(Semiannual);
    let val = b
        .price_at_yield(
            settle,
            &InterestRate::try_new(0.04, DayCounter::Act365Fixed, comp).unwrap(),
        )
        .unwrap();
    // QuantLib deb55dc FixedRateBond, excluding coupons already settled.
    close(val.dirty_per_100, 102.95824404986958, 4e-13);
    close(val.accrued_per_100, 1.4958904109589, 2e-13);
    close(val.clean_per_100, 101.46235363891068, 4e-13);
    let y = b
        .yield_from_price(
            settle,
            Clean(Dual2::<1>::variable(val.clean_per_100, 0)),
            DayCounter::Act365Fixed,
            comp,
        )
        .unwrap();
    close(y.val, 0.04, 1e-14);
    let dp = -val.dirty_per_100 * val.modified_duration;
    close(y.d1[0], 1. / dp, 1e-14);
    close(
        y.d2[0][0],
        -val.dirty_per_100 * val.convexity / dp.powi(3),
        1e-14,
    );
    // Re-solve neighboring price quotes rather than comparing only the analytic jet.
    let bump = |v| {
        b.yield_from_price(settle, Dirty(v), DayCounter::Act365Fixed, comp)
            .unwrap()
    };
    let h = 1e-2;
    let (up, dn) = (bump(val.dirty_per_100 + h), bump(val.dirty_per_100 - h));
    close((up - dn) / (2. * h), y.d1[0], 2e-10);
    close((up + dn - 2. * y.val) / (h * h), y.d2[0][0], 4e-10);
}

#[test]
fn ex_gilt_normalized_quotes_face_invariance_and_entitlement() {
    // QuantLib deb55dc, UK 8% gilt; ex six UK business days before payment.
    let issue = d(1996, 2, 29);
    let maturity = d(2021, 6, 7);
    let cal = BitsetCalendar::uk_settlement();
    for face in [100., 1234.] {
        let mut from = issue;
        let mut to = d(1996, 6, 7);
        let mut cs = Vec::new();
        while to <= maturity {
            let mut c = coupon(from, to, face, 0.08, DayCounter::ActActIsma);
            c.reference_start = to.add_months(-6, false);
            let mut ex = to;
            for _ in 0..6 {
                loop {
                    ex = ex.add_days(-1);
                    if cal.is_business_day(ex) {
                        break;
                    }
                }
            }
            c.ex_coupon_date = Some(ex);
            cs.push(c);
            from = to;
            to = from.add_months(6, false);
        }
        let b = DatedFixedBond::try_new(issue, cs, vec![principal(maturity, face)]).unwrap();
        for (settle, accrued, ytm, duration, convexity) in [
            (
                d(2013, 5, 29),
                3.802197802197793,
                0.07495180587686172,
                5.676044458777135,
                42.15314859854555,
            ),
            (
                d(2013, 5, 30),
                -0.17582417582417964,
                0.07496183543315692,
                5.892816328120784,
                43.7562186170272,
            ),
            (
                d(2013, 5, 31),
                -0.15384615384614886,
                0.07495987498912193,
                5.890186027095851,
                43.72394380734649,
            ),
            (
                d(2013, 6, 7),
                0.,
                0.07494632011628181,
                5.87177226190041,
                43.498388462417665,
            ),
        ] {
            let comp = Compounding::Compounded(Semiannual);
            let y = b
                .yield_from_price(settle, Clean(103.), DayCounter::ActActIsma, comp)
                .unwrap();
            close(y, ytm, 2e-14);
            let v = b
                .price_at_yield(
                    settle,
                    &InterestRate::try_new(y, DayCounter::ActActIsma, comp).unwrap(),
                )
                .unwrap();
            close(v.clean_per_100, 103., 2e-12);
            close(v.accrued_per_100, accrued, 2e-13);
            close(v.currency_npv, (103. + accrued) * face / 100., 2e-11);
            close(v.modified_duration, duration, 2e-12);
            close(v.convexity, convexity, 2e-11);
        }
    }
}

#[test]
fn final_period_redemption_delay_and_amortization() {
    let issue = d(2025, 12, 1);
    let pay = d(2026, 6, 1);
    let settle = d(2026, 3, 5);
    let c = coupon(issue, pay, 100., 0.02125, DayCounter::ActActIsma);
    for (delay, comp, expected) in [
        (
            0,
            Compounding::SimpleThenCompounded(Semiannual),
            0.013498678862,
        ),
        (
            3,
            Compounding::SimpleThenCompounded(Semiannual),
            0.013059382713,
        ),
        (
            3,
            Compounding::CompoundedThenSimple(Semiannual),
            0.013079316928,
        ),
    ] {
        let b = DatedFixedBond::try_new(
            issue,
            vec![c.clone()],
            vec![principal(pay.add_days(delay), 100.)],
        )
        .unwrap();
        close(
            b.yield_from_price(settle, Clean(100.185), DayCounter::ActActIsma, comp)
                .unwrap(),
            expected,
            8e-10,
        );
        if delay > 0 {
            let s = pay.add_days(1);
            close(b.accrued_per_100(s).unwrap(), 0., 0.);
            close(
                b.yield_from_price(s, Clean(99.99), DayCounter::ActActIsma, comp)
                    .unwrap(),
                0.018251825183,
                1e-9,
            );
        }
    }
    let b = DatedFixedBond::try_new(
        issue,
        vec![],
        vec![principal(issue.add_days(15), 40.), principal(pay, 60.)],
    )
    .unwrap();
    assert_eq!(b.outstanding_face(issue.add_days(15)).unwrap(), 60.);
    let y = b
        .yield_from_price(
            issue.add_days(15),
            Clean(102.),
            DayCounter::Act365Fixed,
            Compounding::Simple,
        )
        .unwrap();
    close(
        y,
        (100. / 102. - 1.) * 365. / f64::from(pay - issue.add_days(15)),
        3e-15,
    );
    assert_eq!(
        b.outstanding_face(pay),
        Err(DatedFixedBondError::NotTradable)
    );
}

#[test]
fn validates_signed_flows_and_coupon_inputs() {
    let issue = d(2025, 1, 1);
    let maturity = d(2026, 1, 1);
    let c = coupon(issue, maturity, 100., -0.1, DayCounter::Act365Fixed);
    let principal = principal(maturity, 100.);
    let b = DatedFixedBond::try_new(issue, vec![c.clone()], vec![principal]).unwrap();
    assert_eq!(
        b.yield_from_price(
            issue,
            Dirty(100.),
            DayCounter::Act365Fixed,
            Compounding::Continuous
        ),
        Err(DatedFixedBondError::InvalidYieldTarget)
    );
    assert!(
        b.price_at_yield(
            issue,
            &InterestRate::try_new(0., DayCounter::Act365Fixed, Compounding::Continuous).unwrap()
        )
        .is_ok()
    );
    assert!(
        DatedFixedBond::try_new(
            issue,
            vec![DatedFixedCoupon {
                ex_coupon_date: Some(maturity.add_days(1)),
                ..c
            }],
            vec![principal]
        )
        .is_err()
    );
    assert!(
        DatedFixedBond::try_new(
            issue,
            vec![],
            vec![DatedPrincipal {
                face_repaid: f64::NAN,
                ..principal
            }]
        )
        .is_err()
    );
    let zero = DatedFixedBond::try_new(
        issue,
        vec![],
        vec![DatedPrincipal {
            amount: 0.,
            ..principal
        }],
    )
    .unwrap();
    assert!(
        zero.yield_from_price(
            issue,
            Dirty(0.),
            DayCounter::Act365Fixed,
            Compounding::Simple
        )
        .is_err()
    );
}

#[test]
fn negative_ex_accrued_uses_the_remaining_coupon_convention() {
    use ql_time::Thirty360Convention;
    let (a, b, s) = (d(2025, 1, 31), d(2025, 3, 31), d(2025, 2, 28));
    let dc = DayCounter::Thirty360(Thirty360Convention::Us);
    let mut c = coupon(a, b, 1000., 0.12, dc.clone());
    c.ex_coupon_date = Some(s);
    c.rate = InterestRate::try_new(0.12, dc, Compounding::Compounded(Semiannual)).unwrap();
    let bond = DatedFixedBond::try_new(a, vec![c], vec![principal(b, 1000.)]).unwrap();
    // Feb EOM -> Mar 31 counts 30, NOT the full 60 less the elapsed 28.
    let accrued = -100. * ((0.06_f64.ln_1p() * 2. * 30. / 360.).exp_m1());
    close(bond.accrued_per_100(s).unwrap(), accrued, 2e-15);
    // Ex-coupon excludes only interest; redemption shares its pay date.
    close(
        bond.price_at_yield(
            s,
            &InterestRate::try_new(0., DayCounter::Act360, Compounding::Continuous).unwrap(),
        )
        .unwrap()
        .dirty_per_100,
        100.,
        0.,
    );
}

#[test]
fn inverse_does_not_certify_a_flat_price_or_cross_compounding_poles() {
    let (issue, mat) = (d(2024, 2, 28), d(2024, 2, 29));
    let b = DatedFixedBond::try_new(issue, vec![], vec![principal(mat, 100.)]).unwrap();
    assert_eq!(
        b.yield_from_price(
            issue,
            Dirty(100.),
            DayCounter::Act365NoLeap,
            Compounding::Continuous
        ),
        Err(DatedFixedBondError::NoYield)
    );
    let b =
        DatedFixedBond::try_new(issue, vec![], vec![principal(issue.add_days(245), 100.)]).unwrap();
    for (conv, negative) in [
        (Compounding::Compounded(Semiannual), -1.99),
        (Compounding::Simple, -1.45),
    ] {
        let y = InterestRate::try_new(negative, DayCounter::Act365Fixed, conv).unwrap();
        let dirty = b.price_at_yield(issue, &y).unwrap().dirty_per_100;
        close(
            b.yield_from_price(issue, Dirty(dirty), DayCounter::Act365Fixed, conv)
                .unwrap(),
            negative,
            1e-14,
        );
    }

    use ql_ad::TapeScope;
    let guard = TapeScope::guard();
    let bad_clean = TapeScope::with_active(|t| t.input(-5.0));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        b.yield_from_price(
            issue,
            Clean(bad_clean),
            DayCounter::Act365Fixed,
            Compounding::Continuous
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn legacy_step_up_entitlement_uses_the_payment_date_even_at_zero_curve_time() {
    use ql_instruments::StepUpBondSpec;
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual};
    let pay = d(2025, 1, 31);
    let issue = d(2024, 1, 31);
    let spec = StepUpBondSpec {
        effective_date: issue,
        maturity_date: pay,
        coupon_rates: vec![0.02],
        frequency: Annual,
        notional: 100.,
        maturity_redemption_pct: 100.,
        final_coupon_included_in_redemption: false,
        calendar: BitsetCalendar::weekend_only().into(),
        bdc: Unadjusted,
        day_counter: DayCounter::Thirty360Euro,
    };
    for (date, cash) in [(pay.add_days(-1), 102.), (pay, 0.)] {
        let bond = spec.clone().resolve(date);
        let curve = ql_curves::FlatForwardCurve::new(date, 0.06);
        assert_eq!(bond.dirty_price_from_curve(&curve), cash);
        assert_eq!(bond.risky_bond_floor(&curve, 0.02, 0.4), cash);
        let tree = ql_instruments::CallableBondTreeConfig {
            rate_volatility: 0.01,
            steps: 8,
            exercises: vec![],
        };
        assert_eq!(bond.price_with_embedded_options(&curve, 0., &tree), cash);
    }
}

#[test]
fn legacy_accrual_uses_the_same_coupon_reference_for_elapsed_and_full_time() {
    use ql_instruments::{FixedRateBondSpec, StepUpBondSpec};
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Quarterly};
    let a = d(2025, 1, 1);
    let b = d(2025, 4, 1);
    for dc in [DayCounter::ActActIsma, DayCounter::Act365FixedCanadian] {
        let spec = StepUpBondSpec {
            effective_date: a,
            maturity_date: b,
            coupon_rates: vec![0.06],
            frequency: Quarterly,
            notional: 100.,
            maturity_redemption_pct: 100.,
            final_coupon_included_in_redemption: false,
            calendar: BitsetCalendar::weekend_only().into(),
            bdc: Unadjusted,
            day_counter: dc.clone(),
        };
        let fixed = FixedRateBondSpec::new(
            a,
            b,
            0.06,
            Quarterly,
            100.,
            spec.calendar.clone(),
            Unadjusted,
            dc,
        )
        .resolve(a);
        let step = spec.resolve(a);
        for days in [0, 15, 16, 31, 89, 90] {
            let settlement = a.add_days(days);
            let expected = 1.5 * f64::from(days % 90) / 90.;
            close(fixed.accrued_interest(settlement), expected, 1e-14);
            close(step.accrued_interest(settlement), expected, 1e-14);
        }
    }
}

#[test]
fn coupon_clocks_match_stepwise_yields_in_a_regular_period_and_short_tail() {
    use ql_instruments::{CallableBondTreeConfig, FixedRateBondSpec, FloatingRateBondSpec};
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Quarterly};
    let start = d(2025, 1, 1);
    let maturity = d(2025, 7, 9);
    let tree = CallableBondTreeConfig {
        steps: 8,
        rate_volatility: 0.,
        exercises: vec![],
    };
    // QuantLib 1.44.1 CashFlows::npv on a zero-coupon FixedRateBond.
    // The final eight days use the nominal July 1 to October 1 period.
    for (dc, prices) in [
        (
            DayCounter::ActActIsma,
            [97.19751676821575, 99.96763868850292],
        ),
        (
            DayCounter::Act365FixedCanadian,
            [97.21278323763313, 99.96737274851696],
        ),
    ] {
        let spec = FixedRateBondSpec::new(
            start,
            maturity,
            0.,
            Quarterly,
            100.,
            BitsetCalendar::weekend_only().into(),
            Unadjusted,
            dc.clone(),
        );
        let floater = FloatingRateBondSpec {
            effective_date: start,
            maturity_date: maturity,
            gearing: 0.,
            spread: 0.,
            cap: None,
            floor: None,
            frequency: Quarterly,
            notional: 100.,
            calendar: spec.calendar.clone(),
            bdc: Unadjusted,
            day_counter: dc.clone(),
        };
        let rate =
            InterestRate::try_new(0.06, dc.clone(), Compounding::Compounded(Quarterly)).unwrap();
        let dated = spec.try_resolve_dated().unwrap();
        for (s, price) in [d(2025, 1, 17), d(2025, 7, 7)].into_iter().zip(prices) {
            let fixed = spec.clone().resolve(s);
            let floating = floater.clone().resolve(s);
            let curve = ql_curves::FlatForwardCurve::new(s, 4. * 0.015_f64.ln_1p());
            close(
                dated.price_at_yield(s, &rate).unwrap().dirty_per_100,
                price,
                1e-12,
            );
            close(fixed.dirty_price(0.06), price, 1e-12);
            close(fixed.yield_to_maturity(price), 0.06, 1e-12);
            close(
                fixed.price_with_embedded_options(&curve, 0., &tree),
                price,
                1e-12,
            );
            close(
                floating.dirty_price_from_curves(&curve, &curve, 0.),
                price,
                1e-12,
            );
        }
        let mut paying = spec;
        paying.coupon_rate = 0.06;
        let mut callable = tree.clone();
        callable
            .exercises
            .push(ql_instruments::BondCallPutExercise {
                exercise_time: 0.,
                call_clean_price: Some(80.),
                put_clean_price: None,
            });
        for (s, elapsed) in [(d(2025, 1, 17), 16. / 90.), (d(2025, 7, 7), 6. / 8.)] {
            let fixed = paying.clone().resolve(s);
            let curve = ql_curves::FlatForwardCurve::new(s, 0.);
            close(fixed.accrued_interest(s), 1.5 * elapsed, 1e-13);
            close(
                fixed.price_with_embedded_options(&curve, 0., &callable),
                80. + 1.5 * elapsed,
                1e-13,
            );
        }
    }
}

#[test]
fn small_periodic_yields_accumulate_over_the_full_bond_term() {
    use ql_instruments::FixedRateBondSpec;
    use ql_time::BusinessDayConvention::Unadjusted;
    let a = d(2025, 1, 1);
    let bond = FixedRateBondSpec::new(
        a,
        a.add_days(3650),
        0.,
        Semiannual,
        100.,
        BitsetCalendar::weekend_only().into(),
        Unadjusted,
        DayCounter::Act365Fixed,
    )
    .resolve(a);
    for y in [-1e-16_f64, 1e-16] {
        let price = bond.dirty_price(Dual2::<1>::variable(y, 0));
        let expected = 100. * (-20. * (y * 0.5).ln_1p()).exp();
        close(price.val, expected, 1.5e-14);
        close(price.d1[0], -10. * expected, 3e-13);
        close(price.d2[0][0], 105. * expected, 5e-12);
    }
}

#[test]
fn fixed_and_step_up_yields_are_invariant_to_face_units() {
    use ql_instruments::{BondTaxRegime, FixedRateBondSpec, StepUpBondSpec};
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual};
    let a = d(2025, 1, 1);
    let b = d(2027, 1, 1);
    let y = 0.13_f64;
    let tax = BondTaxRegime::IndividualOrPublicFund20Pct;
    for face in [1e-200, 1e-24, 100., 1e200, 1e308] {
        let spec = StepUpBondSpec {
            effective_date: a,
            maturity_date: b,
            coupon_rates: vec![0.02],
            frequency: Annual,
            notional: face,
            maturity_redemption_pct: 100.,
            final_coupon_included_in_redemption: false,
            calendar: BitsetCalendar::weekend_only().into(),
            bdc: Unadjusted,
            day_counter: DayCounter::Act365Fixed,
        };
        let fixed = FixedRateBondSpec::new(
            a,
            b,
            0.02,
            Annual,
            face,
            spec.calendar.clone(),
            Unadjusted,
            spec.day_counter.clone(),
        )
        .resolve(a);
        let step = spec.resolve(a);
        let p = |coupon: f64| coupon / (1. + y) + (1. + coupon) / (1. + y).powi(2);
        let market = Dual2::<1>::variable(p(0.02), 0) * face;
        let dp = -0.02 / (1. + y).powi(2) - 2. * 1.02 / (1. + y).powi(3);
        let ddp = 0.04 / (1. + y).powi(3) + 6. * 1.02 / (1. + y).powi(4);
        for solved in [
            fixed.yield_to_maturity(market),
            step.yield_to_maturity(market),
        ] {
            close(solved.val, y, 1e-13);
            close(solved.d1[0], 1. / dp, 1e-12);
            close(solved.d2[0][0], -ddp / dp.powi(3), 1e-11);
        }
        for risk in [fixed.risk_profile(y), step.risk_profile(y)] {
            close(risk.modified_duration, -dp / p(0.02), 1e-13);
            close(risk.convexity, ddp / p(0.02), 1e-13);
        }
        let keys = fixed.key_rate_durations(y, &[1., 2.], 0.0001);
        close(keys[0].1, 0.02 / (1. + y).powi(2) / p(0.02), 1e-13);
        close(keys[1].1, 2.04 / (1. + y).powi(3) / p(0.02), 1e-13);
        let net = p(0.016) * face;
        close(fixed.post_tax_yield_to_maturity(net, tax), y, 1e-13);
        close(step.post_tax_yield_to_maturity(net, tax), y, 1e-13);
    }
}

#[test]
fn nominal_yields_match_discount_spreads_one_ulp_above_the_compounding_pole() {
    use ql_curves::FlatForwardCurve;
    use ql_instruments::FixedRateBondSpec;
    use ql_time::{
        BusinessDayConvention::Unadjusted,
        Frequency::{Annual, Monthly},
    };
    let a = d(2025, 1, 1);
    for (freq, days) in [(Monthly, 31), (Monthly, 16), (Annual, 360)] {
        let m = freq.periods_per_year() as f64;
        let t = f64::from(days) / 360.;
        let b = a.add_days(days);
        let spec = FixedRateBondSpec::new(
            a,
            b,
            0.,
            freq,
            100.,
            BitsetCalendar::weekend_only().into(),
            Unadjusted,
            DayCounter::Act360,
        );
        let bond = spec.try_resolve_dated().unwrap();
        let legacy = spec.resolve(a);
        let comp = Compounding::Compounded(freq);
        let y = (-m).next_up();
        let rate = InterestRate::try_new(y, DayCounter::Act360, comp).unwrap();
        let price = bond.price_at_yield(a, &rate).unwrap().dirty_per_100;
        let curve = FlatForwardCurve::new(a, 0.);
        let pv = bond
            .dirty_price_with_z_spread(a, &curve, &DayCounter::Act360, y, comp)
            .unwrap();
        close(pv / price, 1., 1e-13);
        close(legacy.dirty_price(y) / price, 1., 1e-13);
        close(legacy.macaulay_duration(y), t, 1e-14);
        let quote = Dual2::<1>::variable(1., 0) * price;
        let curve = FlatForwardCurve::new(a, Dual2::from_value(0.));
        let power = 1. / (m * t);
        for r in [
            legacy.yield_to_maturity(quote),
            bond.yield_from_price(a, Dirty(quote), DayCounter::Act360, comp)
                .unwrap(),
            bond.z_spread(a, Dirty(quote), &curve, &DayCounter::Act360, comp)
                .unwrap(),
        ] {
            assert_eq!(r.val, y);
            close(r.d1[0] / (y + m), -power, 1e-12);
            close(r.d2[0][0] / (y + m), power * (power + 1.), 1e-12);
        }
    }
}

#[test]
fn curve_helper_preserves_the_per_hundred_value_of_a_small_redemption() {
    use ql_curves::FlatForwardCurve;
    use ql_instruments::FixedBondCurveHelper;
    let a = Date::EPOCH;
    let principal = DatedPrincipal {
        payment_date: a.add_days(365),
        face_repaid: 1e308,
        amount: 1e-16,
    };
    let bond = DatedFixedBond::try_new(a, vec![], vec![principal]).unwrap();
    let curve = FlatForwardCurve::new(a, 0.);
    let pv = bond
        .dirty_price_with_z_spread(
            a,
            &curve,
            &DayCounter::Act365Fixed,
            0.,
            Compounding::Continuous,
        )
        .unwrap();
    assert!(pv > 0.);
    let helper =
        FixedBondCurveHelper::try_new(&bond, a, DayCounter::Act365Fixed, Dirty(pv)).unwrap();
    assert_eq!(helper.implied_quote(&curve), Ok(pv));
}

#[test]
fn zero_coupon_spread_uses_the_log_price_ratio_even_outside_a_fixed_bracket() {
    use ql_curves::FlatForwardCurve;
    use ql_instruments::ZeroCouponBondSpec;
    let a = d(2025, 1, 1);
    let flat = FlatForwardCurve::new(a, Dual2::from_value(0.));
    for face in [1e-200, 1., 1e308] {
        let zero = ZeroCouponBondSpec {
            settlement_date: a,
            maturity_date: a.add_days(730),
            face_value: face,
            day_counter: DayCounter::Act365Fixed,
        }
        .resolve();
        for z in [0.03, 6.] {
            let price = (-2_f64 * z).exp();
            let relative = Dual2::<1>::variable(1., 0);
            let spread = zero.z_spread(&flat, relative * (face * price));
            close(spread.val, z, 1e-13);
            close(spread.d1[0], -0.5, 1e-13);
            close(spread.d2[0][0], 0.5, 1e-13);
        }
    }
}

#[test]
fn periodic_yield_recovers_subnormal_prices_and_wide_relative_quote_risk() {
    use ql_ad::{Jet1, Real};
    use ql_instruments::FixedRateBondSpec;
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual};
    type J = Jet1<Dual2<1>>;
    let start = d(2025, 1, 1);
    let zero = |years, frequency, face| {
        FixedRateBondSpec::new(
            start,
            start.add_months(12 * years, false),
            0.,
            frequency,
            face,
            BitsetCalendar::weekend_only().into(),
            Unadjusted,
            DayCounter::Thirty360Euro,
        )
        .resolve(start)
    };
    let bond = zero(10, Semiannual, 100.);
    let quote = bond.dirty_price(1e16);
    assert!(quote.is_subnormal() && (100. / quote).is_infinite());
    for p in [quote.next_down(), quote, quote.next_up(), f64::from_bits(1)] {
        let expected = 2. * ((100_f64.ln() - p.ln()) / 20.).exp_m1();
        let relative = J::variable(Dual2::variable(1., 0));
        let y = bond.yield_to_maturity(relative * p);
        close(y.val() / expected, 1., 2e-13);
        close(y.dv.val / (expected + 2.), -0.05, 2e-14);
        close(y.dv.d1[0] / (expected + 2.), 0.05 * 1.05, 2e-14);
        close(y.dv.d2[0][0] / (expected + 2.), -0.05 * 1.05 * 2.05, 4e-14);
        assert_eq!(bond.dirty_price(y.val()), p);
    }
    let premium = zero(100, Annual, 1e-200);
    close(premium.yield_to_maturity(1e200), -0.9999, 1e-15);
    let annual = zero(1, Annual, 1.);
    close(annual.yield_to_maturity(1e-180) / 1e180, 1., 1e-13);
    close(annual.yield_to_maturity(1e-308) / 1e308, 1., 1e-13);
    // The next quote requires a yield above f64::MAX.
    let guard = ql_ad::TapeScope::guard_with_hessian();
    let tiny = ql_ad::TapeScope::with_active(|tx| tx.input(1e-310));
    let before = ql_ad::TapeScope::with_active(|tx| tx.len());
    assert!(annual.yield_to_maturity(tiny).val().is_nan());
    assert_eq!(guard.stop().unwrap().len(), before);
}

#[test]
fn periodic_yield_preserves_the_sign_of_deeply_discounted_step_coupons() {
    use ql_instruments::StepUpBondSpec;
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual};
    let start = d(2025, 1, 1);
    let discount = 10_f64.powf(-3.5);
    let expected = 1. / discount - 1.;
    for fraction in [-0.5, 0., 0.5] {
        let mut rates = vec![0.; 100];
        rates[98] = fraction * discount;
        let bond = StepUpBondSpec {
            effective_date: start,
            maturity_date: start.add_months(1200, false),
            coupon_rates: rates,
            frequency: Annual,
            notional: 1e250,
            maturity_redemption_pct: 100.,
            final_coupon_included_in_redemption: false,
            calendar: BitsetCalendar::weekend_only().into(),
            bdc: Unadjusted,
            day_counter: DayCounter::Thirty360Euro,
        }
        .resolve(start);
        // The year-99 coupon contributes exactly fraction times the redemption PV.
        let quote = 1e-100 * (1. + fraction);
        close(bond.dirty_price(expected) / quote, 1., 5e-13);
        let solved = bond.yield_to_maturity(Dual2::<1>::variable(1., 0) * quote);
        close(solved.val / expected, 1., 1e-13);
        let duration = (100. + 99. * fraction) / (1. + fraction);
        close(solved.d1[0] / (1. + expected), -1. / duration, 1e-14);
    }
}

#[test]
fn distant_zero_coupon_yield_reprices_even_if_the_face_price_ratio_overflows() {
    let b = ql_instruments::ZeroCouponBondSpec {
        settlement_date: Date::EPOCH,
        maturity_date: Date::EPOCH.add_days(36500),
        face_value: 1e250,
        day_counter: DayCounter::Act365Fixed,
    }
    .resolve();
    let y = b.yield_to_maturity(1e-100);
    close(y / (10_f64.powf(3.5) - 1.), 1., 1e-13);
    close(b.dirty_price(y) / 1e-100, 1., 2e-13);
}

#[test]
fn detached_coupon_is_excluded_before_converting_to_remaining_face() {
    let a = Date::EPOCH;
    let b = a.add_days(365);
    let settle = b.add_days(1);
    let end = a.add_days(730);
    let dc = DayCounter::Act365Fixed;
    let flat = ql_curves::FlatForwardCurve::new(a, 0.);
    let mut c = coupon(a, b, 1e200, 0.05, dc.clone());
    c.payment_date = b.add_days(3);
    c.ex_coupon_date = Some(b);
    let bond = DatedFixedBond::try_new(
        a,
        vec![c],
        vec![principal(b, 1e200), principal(end, 1e-200)],
    )
    .unwrap();
    let comp = Compounding::Continuous;
    assert_eq!(
        bond.dirty_price_with_z_spread(settle, &flat, &dc, 0., comp),
        Ok(100.)
    );
    assert_eq!(bond.yield_from_price(settle, Dirty(100.), dc, comp), Ok(0.));
}

#[test]
fn dated_bond_risk_keeps_per_hundred_and_currency_units_separate() {
    use ql_curves::FlatForwardCurve;
    let a = d(2025, 1, 1);
    let b = d(2027, 1, 1);
    let dc = DayCounter::Act365Fixed;
    let c = Compounding::Continuous;
    let rate = InterestRate::try_new(0.03, dc.clone(), c).unwrap();
    let flat = FlatForwardCurve::new(a, 0.);
    let discount = (-0.06_f64).exp();
    for face in [1e-310, 1e-200, 100., 1e200, 1e308] {
        let bond = DatedFixedBond::try_new(a, vec![], vec![principal(b, face)]).unwrap();
        let value = bond.price_at_yield(a, &rate).unwrap();
        close(value.currency_npv / face, discount, 1e-13);
        close(value.dirty_per_100, 100. * discount, 1e-12);
        close(value.modified_duration, 2., 1e-14);
        close(value.convexity, 4., 1e-14);
        let price = Dirty(100. * discount);
        close(
            bond.yield_from_price(a, price, dc.clone(), c).unwrap(),
            0.03,
            1e-14,
        );
        close(
            bond.dirty_price_with_z_spread(a, &flat, &dc, 0.03, c)
                .unwrap(),
            100. * discount,
            1e-12,
        );
        close(bond.z_spread(a, price, &flat, &dc, c).unwrap(), 0.03, 1e-14);
        close(
            bond.basis_point_value(a, &rate).unwrap() / face,
            (-2e-4 + 2e-8) * discount,
            1e-13,
        );
        close(
            bond.yield_value_basis_point(a, &rate).unwrap() * face,
            -0.005 / discount,
            1e-13,
        );
    }
}

#[test]
fn legacy_tree_delivers_coupon_once_and_exercises_only_during_the_contract() {
    use ql_curves::FlatForwardCurve;
    use ql_instruments::{
        BondCallPutExercise, CallableBondTreeConfig, FixedRateBondSpec, StepUpBondSpec,
    };
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual};
    let a = d(2025, 1, 1);
    let b = d(2027, 1, 1);
    let fixed = FixedRateBondSpec::new(
        a,
        b,
        0.05,
        Annual,
        100.,
        BitsetCalendar::weekend_only().into(),
        Unadjusted,
        DayCounter::Act365Fixed,
    )
    .resolve(a);
    let step = StepUpBondSpec {
        effective_date: a,
        maturity_date: b,
        coupon_rates: vec![0.05, 0.06],
        frequency: Annual,
        notional: 100.,
        maturity_redemption_pct: 106.,
        final_coupon_included_in_redemption: true,
        calendar: BitsetCalendar::weekend_only().into(),
        bdc: Unadjusted,
        day_counter: DayCounter::Act365Fixed,
    }
    .resolve(a);
    let config = |time| CallableBondTreeConfig {
        rate_volatility: 0.,
        steps: 8,
        exercises: vec![BondCallPutExercise {
            exercise_time: time,
            call_clean_price: Some(90.),
            put_clean_price: None,
        }],
    };
    let r = Dual2::<1>::variable(0.03, 0);
    let df = ql_ad::Real::exp(-r);
    let curve = FlatForwardCurve::new(a, r);
    for (time, first, last) in [
        (-0.5, 5., 105.),
        (0.95, 94.75, 0.),
        (1., 95., 0.),
        (1.05, 5., 90.25),
        (2., 5., 95.),
        (2.01, 5., 105.),
    ] {
        let v = fixed.price_with_embedded_options(&curve, Dual2::from_value(0.), &config(time));
        let expected = if time == 0.95 {
            ql_ad::Real::exp(-r * time) * first
        } else if time == 1.05 {
            df * first + ql_ad::Real::exp(-r * time) * last
        } else {
            df * first + df * df * last
        };
        close(v.val, expected.val, 1e-12);
        close(v.d1[0], expected.d1[0], 2e-11);
        close(v.d2[0][0], expected.d2[0][0], 2e-10);
    }
    let final_call = step.price_with_embedded_options(&curve, Dual2::from_value(0.), &config(2.));
    close(final_call.val, 5. * df.val + 96. * df.val.powi(2), 1e-12);
    let quote = Dual2::from_value(95. * (-0.04_f64).exp());
    let oas = fixed.option_adjusted_spread(&curve, quote, &config(1.));
    close(oas.val, 0.01, 1e-12);
    close(oas.d1[0], -1., 1e-11);
    close(oas.d2[0][0], 0., 1e-10);
    // Immediate exercise at the same put and call removes all OAS sensitivity.
    let mut at_spot = config(0.);
    at_spot.exercises[0].put_clean_price = Some(90.);
    let flat = FlatForwardCurve::new(a, 0.);
    assert_eq!(fixed.price_with_embedded_options(&flat, -1., &at_spot), 90.);
    assert_eq!(fixed.price_with_embedded_options(&flat, 1., &at_spot), 90.);
    assert!(fixed.option_adjusted_spread(&flat, 90., &at_spot).is_nan());
}

#[test]
fn immediate_exercise_uses_contractual_accrual_even_when_the_clock_is_not_additive() {
    use ql_curves::FlatForwardCurve;
    use ql_instruments::{BondCallPutExercise, CallableBondTreeConfig, FixedRateBondSpec};
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual, Thirty360Convention};
    let issue = d(2025, 1, 31);
    let end = d(2027, 1, 31);
    let tree = CallableBondTreeConfig {
        rate_volatility: 0.,
        steps: 8,
        exercises: vec![BondCallPutExercise {
            exercise_time: 0.,
            call_clean_price: Some(80.),
            put_clean_price: None,
        }],
    };
    for (dc, settlement, accrued) in [
        (
            DayCounter::Thirty360(Thirty360Convention::Us),
            d(2025, 2, 28),
            12. * 28. / 360.,
        ),
        (
            DayCounter::Act360IncludeLast,
            d(2026, 2, 1),
            12. * 2. / 366.,
        ),
        // The redemption is still entitled. Its clock time is zero, so
        // exercise replaces principal and the terminal coupon is paid once.
        (DayCounter::Thirty360Euro, end.add_days(-1), 12.),
    ] {
        let bond = FixedRateBondSpec::new(
            issue,
            end,
            0.12,
            Annual,
            100.,
            BitsetCalendar::weekend_only().into(),
            Unadjusted,
            dc,
        )
        .resolve(settlement);
        let curve = FlatForwardCurve::new(settlement, 0.);
        close(bond.accrued_interest(settlement), accrued, 1e-13);
        close(
            bond.price_with_embedded_options(&curve, 0., &tree),
            80. + accrued,
            1e-13,
        );
    }
}

#[test]
fn sinking_fund_uses_normal_short_rate_volatility_and_only_contractual_events() {
    use ql_curves::FlatForwardCurve;
    use ql_instruments::{
        EmbeddedOptionBondScheduleRow as Row, EmbeddedOptionBondSpec as Spec,
        evaluate_embedded_option_bond_oas_and_effective_risk as price,
    };
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.);
    let row = |time, principal, call| Row {
        time,
        coupon_per_100: 0.,
        sinking_principal_per_100: principal,
        call_price_per_100_remaining: call,
        put_price_per_100_remaining: None,
    };
    let call = row(1., 0., Some(100.));
    let par = row(2., 100., None);
    let mut spec = Spec {
        schedule: vec![call, par],
        short_rate_volatility: 0.1,
        rate_bump_bps: 5.,
    };
    // Enumerate the 256 paths up to exercise with eight equally spaced
    // increments ±0.1/√8, pricing the remaining one-year zero on each path.
    let value = 96.02438602963144;
    for time in [0.5, 1.5] {
        spec.schedule = vec![call, par];
        spec.schedule
            .insert(if time < 1. { 0 } else { 1 }, row(time, 0., None));
        let report = price(&curve, &spec, 0., value).unwrap();
        close(report.model_dirty_price, value, 2e-12);
        close(report.implied_oas_bps, 0., 1e-9);
        assert_eq!(report.embedded_put_option_value, 0.);
    }
    spec.short_rate_volatility = 0.;
    spec.schedule = vec![
        Row {
            coupon_per_100: 4.,
            ..row(1., 20., Some(90.))
        },
        row(2., 80., None),
    ];
    // Income and sinking principal are paid before the call on remaining face.
    close(
        price(&curve, &spec, 0., 96.).unwrap().model_dirty_price,
        24. + 0.9 * 80.,
        1e-12,
    );
    spec.schedule = vec![row(100., 100., None)];
    let tiny = price(&curve, &spec, 0., 100. * (-40_f64).exp()).unwrap();
    close(tiny.implied_oas_bps, 4000., 1e-8);
    close(tiny.zero_volatility_spread_bps, 4000., 1e-8);
}

#[test]
fn legacy_tree_risk_remains_identifiable_across_face_units() {
    use ql_curves::FlatForwardCurve;
    use ql_instruments::{CallableBondTreeConfig, FixedRateBondSpec};
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual};
    let a = d(2025, 1, 1);
    let curve = FlatForwardCurve::new(a, 0.02);
    let config = CallableBondTreeConfig {
        rate_volatility: 0.01,
        steps: 8,
        exercises: vec![],
    };
    let dr = 0.001_f64;
    for face in [1e-200, 100., 1e308] {
        let bond = FixedRateBondSpec::new(
            a,
            a.add_days(365),
            0.,
            Annual,
            face,
            BitsetCalendar::weekend_only().into(),
            Unadjusted,
            DayCounter::Act365Fixed,
        )
        .resolve(a);
        let target = face * (-0.03_f64).exp();
        let value = bond.evaluate_callable_bond_risk(&curve, target, &config, 10.);
        close(value.oas, 0.01, 1e-12);
        if face == 100. {
            let unidentified = bond.evaluate_callable_bond_risk(&curve, 1e-15, &config, 10.);
            assert!(unidentified.oas.is_nan());
            assert_eq!(unidentified.effective_duration, 0.);
            assert_eq!(unidentified.effective_convexity, 0.);
        }
        close(value.effective_duration, dr.sinh() / dr, 1e-10);
        close(
            value.effective_convexity,
            ((0.5 * dr).sinh() / (0.5 * dr)).powi(2),
            1e-8,
        );
    }
}

#[test]
fn short_coupon_cash_survives_scaling_before_and_after_detachment() {
    use ql_curves::{FlatForwardCurve, IndexFixings, RateIndex};
    use ql_instruments::{IborCoupon, IndexMarket};
    use ql_time::Period;
    let start = d(2025, 8, 6);
    let ex = start.add_days(1);
    let end = start.add_days(2);
    let face = 1e300;
    let rate = f64::from_bits(4);
    let daily_cash = face * rate / 360.;
    let dc = DayCounter::Act360;
    let mut fixed = coupon(start, end, face, rate, dc.clone());
    fixed.ex_coupon_date = Some(ex);
    let bond = DatedFixedBond::try_new(start, vec![fixed], vec![principal(end, face)]).unwrap();
    close(bond.cashflows()[0].amount, 2. * daily_cash, 1e-40);
    assert_eq!(bond.accrued_per_100(ex), Ok(-f64::from_bits(1)));

    let index = RateIndex::euribor(Period::Months(3)).unwrap();
    let floating = IborCoupon::resolve(
        index.clone().into(),
        start,
        end,
        end,
        dc.clone(),
        None,
        Default::default(),
    )
    .unwrap()
    .with_ex_coupon_date(ex)
    .unwrap();
    let market = IndexMarket {
        as_of: start,
        history: &IndexFixings::try_new(&index, vec![(floating.fixing_date(), rate)]).unwrap(),
        policy: Default::default(),
        forward: &FlatForwardCurve::new(start, Dual2::from_value(0.)),
        curve_clock: &dc,
    };
    let gearing = Dual2::<1>::variable(1., 0);
    let spread = Dual2::from_value(0.);
    let whole = floating
        .value(&market, face, gearing, spread)
        .unwrap()
        .amount;
    let accrued = floating
        .accrued_amount(ex, &market, face, gearing, spread)
        .unwrap();
    for (cash, expected) in [(whole, 2. * daily_cash), (accrued, -daily_cash)] {
        close(cash.val, expected, 1e-40);
        close(cash.d1[0], expected, 1e-40);
        assert_eq!(cash.d2[0][0], 0.);
    }
}

#[test]
fn fixed_income_mark_can_be_known_even_when_the_hypothetical_bump_overflows() {
    use ql_instruments::BondIncomeSource;
    let a = Date::from_days(0);
    let b = Date::from_days(365 * 20_000);
    let bond = DatedFixedBond::try_new(
        a,
        vec![coupon(a, b, 1e308, 1e-8, DayCounter::Act365Fixed)],
        vec![principal(b, 1e308)],
    )
    .unwrap();
    let mut src = &bond;
    assert_eq!(
        BondIncomeSource::<f64>::amount_at(&mut src, 0),
        Ok(bond.cashflows()[0].amount)
    );
    assert_eq!(
        BondIncomeSource::<f64>::cash_at(&mut src, 0),
        Err(DatedFixedBondError::InvalidNotional)
    );
    assert_eq!(BondIncomeSource::<f64>::amount_at(&mut src, 1), Ok(1e308));
}

#[test]
fn failed_spread_inversions_preserve_existing_reverse_risk() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_curves::FlatForwardCurve;
    use ql_instruments::{FixedRateBondSpec, FloatingRateBondSpec, StepUpBondSpec};
    use ql_time::{BusinessDayConvention::Unadjusted, Frequency::Annual};
    let a = d(2025, 1, 1);
    let b = d(2026, 1, 1);
    let fixed = FixedRateBondSpec::new(
        a,
        b,
        0.,
        Annual,
        100.,
        BitsetCalendar::weekend_only().into(),
        Unadjusted,
        DayCounter::Act365Fixed,
    )
    .resolve(a);
    let step = StepUpBondSpec {
        effective_date: a,
        maturity_date: b,
        coupon_rates: vec![0.],
        frequency: Annual,
        notional: 100.,
        maturity_redemption_pct: 100.,
        final_coupon_included_in_redemption: false,
        calendar: BitsetCalendar::weekend_only().into(),
        bdc: Unadjusted,
        day_counter: DayCounter::Act365Fixed,
    }
    .resolve(a);
    let floater = FloatingRateBondSpec {
        effective_date: a,
        maturity_date: b,
        gearing: 1.,
        spread: 0.,
        cap: None,
        floor: None,
        frequency: Annual,
        notional: 100.,
        calendar: BitsetCalendar::weekend_only().into(),
        bdc: Unadjusted,
        day_counter: DayCounter::Act365Fixed,
    }
    .resolve(a);
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.variable(0.02));
    let curve = FlatForwardCurve::new(a, rate);
    let fitted = fixed.z_spread(&curve, TapeVar::from_f64(100.));
    close(fitted.val(), -0.02, 1e-14);
    let before = TapeScope::with_active(|t| t.len());
    let bad = TapeVar::from_f64(-1.);
    assert!(fixed.z_spread(&curve, bad).val().is_nan());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert_eq!(step.z_spread(&curve, bad).val(), 0.);
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(floater.discount_margin(&curve, &curve, bad).val().is_nan());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    close(TapeScope::gradient_from(fitted).gradient(rate), -1., 1e-13);
}
