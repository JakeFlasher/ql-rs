#![allow(clippy::excessive_precision)]

use ql_ad::Dual2;
use ql_curves::{Compounding, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{
    DatedBondPrice::{Clean, Dirty},
    DatedFloatingBondError, DatedFloatingRateBond, FloatingBondPayments, IborCouponConvention,
    IndexMarket, OvernightConvention,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Frequency,
    Period, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "actual {actual:.16e} != expected {expected:.16e} (diff {:.3e}, tol {tol:.1e})",
        (actual - expected).abs()
    );
}

#[test]
fn bullet_and_amortizing_ibor_frns_match_cpp_quantlib_and_discount_margin_ad() {
    // Matches C++ QuantLib 2bcbddf [FLOATINGBOND] oracle:
    // today = 2024-03-15, settle = 2024-03-19, TARGET, fwd = 0.038, disc = 0.034 (Act/365Fixed).
    let today = d(2024, 3, 15);
    let settle = d(2024, 3, 19);
    let cal = Arc::new(BitsetCalendar::target());
    let dc = DayCounter::Act365Fixed;
    let fwd = FlatForwardCurve::with_day_counter(today, 0.038, dc.clone());
    let disc = FlatForwardCurve::with_day_counter(today, 0.034, dc.clone());

    // 1. Bullet Euribor6M FloatingRateBond
    let eur6m = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let hist6m = IndexFixings::try_new(&eur6m, vec![(d(2024, 1, 11), 0.0395)]).unwrap();
    let market6m = IndexMarket {
        as_of: today,
        history: &hist6m,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };

    let sch = ScheduleBuilder::new(
        d(2024, 1, 15),
        d(2027, 1, 15),
        Period::Months(6),
        Arc::clone(&cal),
    )
    .convention(Bdc::ModifiedFollowing)
    .termination_convention(Bdc::ModifiedFollowing)
    .rule(DateGenerationRule::Backward)
    .try_build()
    .unwrap();

    let frn = DatedFloatingRateBond::from_ibor_schedule(
        Some(d(2024, 1, 15)),
        &sch,
        Period::Months(6),
        Arc::clone(&eur6m),
        DayCounter::Act360,
        &[1000.0],
        &[1.0],
        &[0.0025],
        IborCouponConvention::default(),
        FloatingBondPayments::par(&cal, Bdc::ModifiedFollowing),
    )
    .unwrap();

    let val = frn.price(settle, &market6m, &disc, &dc).unwrap();
    close(val.accrued_per_100, 0.74666666666666659, 1e-13);
    close(val.dirty_per_100, 102.56241642550147, 1e-12);
    close(val.clean_per_100, 101.8157497588348, 1e-12);
    close(val.currency_npv, 1025.2420850677804, 1e-11);
    close(val.settlement_value, 1025.6241642550146, 1e-11);

    let dm = frn
        .discount_margin(
            settle,
            Clean(99.80),
            &market6m,
            &disc,
            &dc,
            Compounding::Continuous,
        )
        .unwrap();
    close(dm, 0.007407778683949936, 1e-13);
    close(
        frn.clean_price_with_discount_margin(
            settle,
            &market6m,
            &disc,
            &dc,
            dm,
            Compounding::Continuous,
        )
        .unwrap(),
        99.80,
        1e-12,
    );

    // 2. Amortizing Euribor3M FloatingRateBond ([1000, 750, 500, 250])
    let eur3m = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let hist3m = IndexFixings::try_new(&eur3m, vec![(d(2024, 1, 11), 0.0390)]).unwrap();
    let market3m = IndexMarket {
        as_of: today,
        history: &hist3m,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &dc,
    };

    let amort_sch = ScheduleBuilder::new(
        d(2024, 1, 15),
        d(2025, 1, 15),
        Period::Months(3),
        Arc::clone(&cal),
    )
    .convention(Bdc::ModifiedFollowing)
    .termination_convention(Bdc::ModifiedFollowing)
    .rule(DateGenerationRule::Backward)
    .try_build()
    .unwrap();

    let afrn = DatedFloatingRateBond::from_ibor_schedule(
        Some(d(2024, 1, 15)),
        &amort_sch,
        Period::Months(3),
        Arc::clone(&eur3m),
        DayCounter::Act360,
        &[1000.0, 750.0, 500.0, 250.0],
        &[1.0],
        &[0.0015],
        IborCouponConvention::default(),
        FloatingBondPayments::par(&cal, Bdc::ModifiedFollowing),
    )
    .unwrap();

    assert_eq!(afrn.outstanding_face(settle).unwrap(), 1000.0);
    assert_eq!(afrn.outstanding_face(d(2024, 5, 2)).unwrap(), 750.0);
    assert_eq!(afrn.outstanding_face(d(2024, 8, 2)).unwrap(), 500.0);
    assert_eq!(afrn.outstanding_face(d(2024, 11, 4)).unwrap(), 250.0);
    assert_eq!(
        afrn.outstanding_face(d(2025, 1, 15)),
        Err(DatedFloatingBondError::NotTradable)
    );

    let aval = afrn.price(settle, &market3m, &disc, &dc).unwrap();
    close(aval.accrued_per_100, 0.72, 1e-13);
    close(aval.dirty_per_100, 100.97548566748591, 1e-12);
    close(aval.clean_per_100, 100.25548566748591, 1e-12);
    close(aval.currency_npv, 1009.3786893336535, 1e-11);

    let adm = afrn
        .discount_margin(
            settle,
            Dirty(100.10),
            &market3m,
            &disc,
            &dc,
            Compounding::Continuous,
        )
        .unwrap();
    close(adm, 0.019639202137699912, 1e-13);

    // 3. Joint 3-parameter Dual2 IFT test on discount_margin wrt (clean_quote, fwd_rate, disc_rate)!
    let q_jet = Dual2::<3>::variable(99.80, 0);
    let f_jet = Dual2::<3>::variable(0.038, 1);
    let d_jet = Dual2::<3>::variable(0.034, 2);
    let fwd_j = FlatForwardCurve::with_day_counter(today, f_jet, dc.clone());
    let disc_j = FlatForwardCurve::with_day_counter(today, d_jet, dc.clone());
    let mkt_j = IndexMarket {
        as_of: today,
        history: &hist6m,
        policy: FixingPolicy::default(),
        forward: &fwd_j,
        curve_clock: &dc,
    };
    let dm_jet = frn
        .discount_margin(
            settle,
            Clean(q_jet),
            &mkt_j,
            &disc_j,
            &dc,
            Compounding::Compounded(Frequency::Semiannual),
        )
        .unwrap();

    let eval_dm = |q: f64, rf: f64, rd: f64| {
        let fc = FlatForwardCurve::with_day_counter(today, rf, dc.clone());
        let dc_curve = FlatForwardCurve::with_day_counter(today, rd, dc.clone());
        let m = IndexMarket {
            as_of: today,
            history: &hist6m,
            policy: FixingPolicy::default(),
            forward: &fc,
            curve_clock: &dc,
        };
        frn.discount_margin(
            settle,
            Clean(q),
            &m,
            &dc_curve,
            &dc,
            Compounding::Compounded(Frequency::Semiannual),
        )
        .unwrap()
    };
    let hq = 1e-3;
    let hr = 1e-5;
    close(
        dm_jet.d1[0],
        (eval_dm(99.80 + hq, 0.038, 0.034) - eval_dm(99.80 - hq, 0.038, 0.034)) / (2.0 * hq),
        1e-10,
    );
    close(
        dm_jet.d1[1],
        (eval_dm(99.80, 0.038 + hr, 0.034) - eval_dm(99.80, 0.038 - hr, 0.034)) / (2.0 * hr),
        1e-9,
    );
    close(
        dm_jet.d1[2],
        (eval_dm(99.80, 0.038, 0.034 + hr) - eval_dm(99.80, 0.038, 0.034 - hr)) / (2.0 * hr),
        1e-9,
    );
    let d_qf = (eval_dm(99.80 + hq, 0.038 + hr, 0.034)
        - eval_dm(99.80 + hq, 0.038 - hr, 0.034)
        - eval_dm(99.80 - hq, 0.038 + hr, 0.034)
        + eval_dm(99.80 - hq, 0.038 - hr, 0.034))
        / (4.0 * hq * hr);
    close(dm_jet.d2[0][1], d_qf, 1e-7);
}

#[test]
fn overnight_frn_par_invariance_and_ex_coupon_entitlement() {
    let sofr = Arc::new(RateIndex::sofr());
    let cal = Arc::new(sofr.fixing_calendar().clone());
    let start = d(2024, 6, 3);
    let mat = d(2026, 6, 3);
    let sch = ScheduleBuilder::new(start, mat, Period::Months(3), Arc::clone(&cal))
        .convention(Bdc::ModifiedFollowing)
        .try_build()
        .unwrap();

    // Single-curve par SOFR FRN at issue with zero spread prices to exactly 100.0 -> DM = 0.0!
    let frn = DatedFloatingRateBond::from_overnight_schedule(
        Some(start),
        &sch,
        Period::Months(3),
        Arc::clone(&sofr),
        DayCounter::Act360,
        &[100.0],
        &[1.0],
        &[0.0],
        OvernightConvention::default(),
        FloatingBondPayments::par(&cal, Bdc::ModifiedFollowing),
    )
    .unwrap();
    let hist = IndexFixings::empty(&sofr);
    let curve = FlatForwardCurve::with_day_counter(start, 0.045, DayCounter::Act365Fixed);
    let mkt = IndexMarket {
        as_of: start,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let v = frn
        .price(start, &mkt, &curve, &DayCounter::Act365Fixed)
        .unwrap();
    close(v.clean_per_100, 100.0, 1e-12);
    close(v.dirty_per_100, 100.0, 1e-12);
    let dm0 = frn
        .discount_margin(
            start,
            Clean(100.0),
            &mkt,
            &curve,
            &DayCounter::Act365Fixed,
            Compounding::Continuous,
        )
        .unwrap();
    close(dm0, 0.0, 1e-14);

    // Ex-coupon FRN: negative accrued interest inside ex-coupon window and coupon detached!
    let frn_ex = DatedFloatingRateBond::from_overnight_schedule(
        Some(start),
        &sch,
        Period::Months(3),
        Arc::clone(&sofr),
        DayCounter::Act360,
        &[100.0],
        &[1.0],
        &[0.0050],
        OvernightConvention::default(),
        FloatingBondPayments {
            calendar: &cal,
            convention: Bdc::ModifiedFollowing,
            payment_lag_days: 0,
            ex_coupon_days: Some((&cal, 5)),
            redemptions_per_100: &[100.0],
        },
    )
    .unwrap();
    let ex_date = frn_ex.coupons()[0].ex_coupon_date().unwrap();
    assert!(frn_ex.accrued_per_100(ex_date, &mkt).unwrap() < 0.0);
}

#[test]
fn ungeared_term_note_accrual_is_signed_contract_time_not_a_ratio_of_fixings() {
    use ql_instruments::{DatedFloatingBondCoupon, FloatingBondCouponKind, IborCoupon};
    let (a, b, pay) = (d(2023, 12, 17), d(2024, 6, 17), d(2024, 6, 20));
    let idx = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let ib = IborCoupon::resolve(
        idx.clone(),
        a,
        b,
        pay,
        DayCounter::Act360,
        Some((a, b)),
        Default::default(),
    )
    .unwrap();
    let empty = IndexFixings::empty(&idx);
    let at_zero = IndexFixings::try_new(&idx, vec![(ib.fixing_date(), 0.)]).unwrap();
    let curve = FlatForwardCurve::new(d(2024, 6, 3), 0.041);
    for fixings in [&empty, &at_zero] {
        let market = IndexMarket {
            as_of: d(2024, 6, 3),
            history: fixings,
            policy: FixingPolicy::default(),
            forward: &curve,
            curve_clock: &DayCounter::Act365Fixed,
        };
        let fixed = DatedFloatingBondCoupon {
            coupon: FloatingBondCouponKind::Ibor(ib.clone()),
            notional: 240.,
            gearing: 0.,
            spread: 0.025,
        };
        close(fixed.amount(&market).unwrap(), 3.05, 1e-14);
        close(
            fixed.accrued_amount(market.as_of, &market).unwrap(),
            2.816666666666667,
            1e-14,
        );
        for date in [b, d(2024, 6, 18), pay] {
            close(fixed.accrued_amount(date, &market).unwrap(), 3.05, 1e-14);
        }
        for date in [a, pay.add_days(1)] {
            close(fixed.accrued_amount(date, &market).unwrap(), 0., 1e-16);
        }
        let ex = d(2024, 6, 10);
        let mut detached = fixed.clone();
        detached.coupon = FloatingBondCouponKind::Ibor(ib.clone().with_ex_coupon_date(ex).unwrap());
        for (dt, want) in [
            (ex, -7. / 360. * 6.),
            (d(2024, 6, 16), -6. / 360.),
            (b, 0.),
            (pay, 0.),
        ] {
            close(detached.accrued_amount(dt, &market).unwrap(), want, 1e-14);
        }
        detached.spread = -0.025;
        close(
            detached.accrued_amount(ex, &market).unwrap(),
            7. / 360. * 6.,
            1e-14,
        );
    }
}

#[test]
fn overnight_bond_zero_gearing_distinguishes_external_and_daily_spreads() {
    use ql_instruments::{DatedFloatingBondCoupon, FloatingBondCouponKind, OvernightCoupon};
    let idx = Arc::new(RateIndex::estr());
    let (a, b, pay, at) = (
        d(2024, 5, 20),
        d(2024, 6, 17),
        d(2024, 6, 20),
        d(2024, 6, 3),
    );
    let empty = IndexFixings::empty(&idx);
    let fwd = FlatForwardCurve::new(at, 0.02);
    let market = IndexMarket {
        as_of: at,
        history: &empty,
        policy: FixingPolicy::default(),
        forward: &fwd,
        curve_clock: &DayCounter::Act365Fixed,
    };
    for daily_spread in [false, true] {
        let on = OvernightCoupon::resolve(
            idx.clone(),
            a,
            b,
            pay,
            DayCounter::Act360,
            OvernightConvention {
                daily_spread,
                ..Default::default()
            },
        )
        .unwrap();
        let fixed = DatedFloatingBondCoupon {
            coupon: FloatingBondCouponKind::Overnight(on.clone()),
            notional: 240.,
            gearing: 0.,
            spread: 0.025,
        };
        let annual = if daily_spread { 0. } else { 6. };
        close(fixed.amount(&market).unwrap(), annual * 28. / 360., 1e-14);
        close(
            on.accrued_amount(at, &market, 240., 0., 0.025).unwrap(),
            annual * 14. / 360.,
            1e-14,
        );
        let ex = d(2024, 6, 10);
        let detached = DatedFloatingBondCoupon {
            coupon: FloatingBondCouponKind::Overnight(on.clone().with_ex_coupon_date(ex).unwrap()),
            ..fixed
        };
        close(
            detached.accrued_amount(ex, &market).unwrap(),
            -annual * 7. / 360.,
            1e-14,
        );
        // Here gearing is a seeded variable, not an economically fixed zero:
        // the needed derivative genuinely depends on the missing daily fixings.
        let rate = Dual2::<1>::from_value;
        let forward = FlatForwardCurve::new(at, rate(0.02));
        let active = IndexMarket {
            as_of: at,
            history: &empty,
            policy: FixingPolicy::default(),
            forward: &forward,
            curve_clock: &DayCounter::Act365Fixed,
        };
        assert!(
            on.accrued_amount(at, &active, 240., Dual2::new(0., 0), rate(0.025))
                .is_err()
        );

        let known = IndexFixings::try_new(
            &idx,
            (a.days()..=at.days())
                .map(Date::from_days)
                .filter(|&d| idx.fixing_calendar().is_business_day(d))
                .map(|d| (d, 0.013))
                .collect(),
        )
        .unwrap();
        let active = IndexMarket {
            history: &known,
            ..active
        };
        let seeded = on
            .accrued_amount(at, &active, 240., Dual2::new(0., 0), rate(0.025))
            .unwrap();
        let unit = on
            .accrued_amount(at, &active, 240., rate(1.), rate(0.025))
            .unwrap();
        close(seeded.val, annual * 14. / 360., 1e-14);
        close(seeded.d1[0], unit.val - seeded.val, 1e-14);
        assert!(seeded.d1[0] > 0.);
    }
}

#[test]
fn per_100_prices_and_discount_margin_do_not_require_a_representable_unit_multiplier() {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let tenor = Period::Years(1);
    let dc = DayCounter::Act365Fixed;
    let index = Arc::new(
        RateIndex::ibor(
            "annual",
            tenor,
            cal.clone(),
            0,
            Bdc::Unadjusted,
            false,
            dc.clone(),
        )
        .unwrap(),
    );
    let issue = d(2021, 1, 1);
    let today = d(2021, 2, 1);
    let end = d(2022, 1, 1);
    let schedule = ScheduleBuilder::new(issue, end, tenor, cal.clone())
        .try_build()
        .unwrap();
    let history = IndexFixings::empty(&index);
    let c = Dual2::<1>::from_value;
    let curve = FlatForwardCurve::new(today, Dual2::variable(0.03, 0));
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &dc,
    };
    let t = 334. / 365.;
    for face in [1., 1e-307, 1e305] {
        let bond = DatedFloatingRateBond::from_ibor_schedule(
            None,
            &schedule,
            tenor,
            index.clone(),
            dc.clone(),
            &[face],
            &[0.],
            &[0.04],
            IborCouponConvention::default(),
            FloatingBondPayments::par(&cal, Bdc::Unadjusted),
        )
        .unwrap();
        let mark = bond.price(today, &market, &curve, &dc).unwrap();
        let exact = 104. * (-0.03_f64 * t).exp();
        close(mark.dirty_per_100.val, exact, 3e-12);
        close(mark.dirty_per_100.d1[0], -t * exact, 3e-12);
        close(mark.accrued_per_100.val, 4. * 31. / 365., 5e-14);
        close(
            bond.clean_price(today, &market, &curve, &dc).unwrap().val,
            mark.clean_per_100.val,
            3e-12,
        );
        let y = 104. * (-0.05 * t).exp();
        let inv = bond
            .discount_margin(
                today,
                Dirty(c(y)),
                &market,
                &curve,
                &dc,
                Compounding::Continuous,
            )
            .unwrap();
        close(inv.val, 0.02, 2e-13);
        close(inv.d1[0], -1., 2e-13);
        close(inv.d2[0][0], 0., 2e-12);
        close(
            bond.dirty_price_with_discount_margin(
                today,
                &market,
                &curve,
                &dc,
                c(0.02),
                Compounding::Continuous,
            )
            .unwrap()
            .val,
            y,
            3e-12,
        );
    }
}

#[test]
fn the_discount_origin_and_settlement_have_distinct_cash_entitlements() {
    use ql_curves::InterestRate;
    use ql_instruments::{DatedFixedBond, DatedFixedCoupon};
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let tenor = Period::Years(1);
    let dc = DayCounter::Act365Fixed;
    let index = Arc::new(
        RateIndex::ibor(
            "annual",
            tenor,
            cal.clone(),
            0,
            Bdc::Unadjusted,
            false,
            dc.clone(),
        )
        .unwrap(),
    );
    let start = d(2021, 1, 1);
    let first = d(2022, 1, 1);
    let end = d(2023, 1, 1);
    let schedule = ScheduleBuilder::new(start, end, tenor, cal.clone())
        .try_build()
        .unwrap();
    let history = IndexFixings::empty(&index);
    let mut pay = FloatingBondPayments::par(&cal, Bdc::Unadjusted);
    pay.ex_coupon_days = Some((&cal, 5));
    let bond = DatedFloatingRateBond::from_ibor_schedule(
        None,
        &schedule,
        tenor,
        index.clone(),
        dc.clone(),
        &[100., 70.],
        &[0.],
        &[0.05],
        IborCouponConvention::default(),
        pay,
    )
    .unwrap();
    let fixed = DatedFixedBond::try_new(
        start,
        [(start, first, 100.), (first, end, 70.)]
            .into_iter()
            .map(|(a, b, n)| DatedFixedCoupon {
                accrual_start: a,
                accrual_end: b,
                reference_start: a,
                reference_end: b,
                payment_date: b,
                ex_coupon_date: Some(b.add_days(-5)),
                notional: n,
                rate: InterestRate::try_new(0.05, dc.clone(), Compounding::Simple).unwrap(),
            })
            .collect(),
        bond.principal_payments().to_vec(),
    )
    .unwrap();
    let curve = FlatForwardCurve::new(start, Dual2::<1>::variable(0.03, 0));
    for (days, settle) in [(-6, -5), (-6, 1), (-5, 1), (0, 1)] {
        let as_of = first.add_days(days);
        let settlement = first.add_days(settle);
        let market = IndexMarket {
            as_of,
            history: &history,
            forward: &curve,
            curve_clock: &dc,
            policy: Default::default(),
        };
        let mark = bond.price(settlement, &market, &curve, &dc).unwrap();
        let pv = |date, origin| {
            fixed
                .entitled_cashflows(date)
                .unwrap()
                .fold(Dual2::from_value(0.), |sum, row| {
                    use ql_ad::Real;
                    let t = dc.year_fraction(origin, row.payment_date, None, None);
                    sum + (-Dual2::<1>::variable(0.03, 0) * t).exp() * row.amount
                })
        };
        let unit = pv(as_of, start);
        close(mark.currency_npv.val, unit.val, 2e-13);
        close(mark.currency_npv.d1[0], unit.d1[0], 3e-13);
        close(mark.currency_npv.d2[0][0], unit.d2[0][0], 5e-13);
        let owned = pv(settlement, settlement);
        let face = fixed.outstanding_face(settlement).unwrap();
        let accrued = fixed.accrued_per_100(settlement).unwrap();
        close(mark.settlement_value.val, owned.val, 2e-13);
        close(mark.accrued_per_100.val, accrued, 1e-14);
        close(
            mark.clean_per_100.val,
            owned.val * 100. / face - accrued,
            3e-13,
        );
    }
}
