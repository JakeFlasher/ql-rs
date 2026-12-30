use ql_curves::{Compounding, InterestRate};
use ql_instruments::{
    BondTaxRegime, DatedBondPrice, DatedFixedBond, FixedBondPayments, FixedRateBondSpec,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention::Unadjusted, Date, DateGenerationRule, DayCounter,
    Frequency, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, i: u8) -> Date {
    Date::from_ymd(y, m, i).unwrap()
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} vs {b}");
}

#[test]
fn seasoned_bond_from_terms_separates_equal_coupons_from_day_count_coupons() {
    let s = d(2024, 4, 1);
    let spec = FixedRateBondSpec::new(
        d(2023, 1, 1),
        d(2025, 1, 1),
        0.06,
        Frequency::Semiannual,
        100.,
        Arc::new(BitsetCalendar::weekend_only()),
        Unadjusted,
        DayCounter::Act365Fixed,
    );
    let rate = InterestRate::try_new(
        0.04,
        DayCounter::Act365Fixed,
        Compounding::Compounded(Frequency::Semiannual),
    )
    .unwrap();
    let bond = spec.try_resolve_dated().unwrap();
    let value = bond.price_at_yield(s, &rate).unwrap();
    close(value.dirty_per_100, 102.95824404986958, 5e-12);
    close(value.accrued_per_100, 1.4958904109589, 2e-13);
    close(
        bond.yield_from_price(
            s,
            DatedBondPrice::Clean(101.46235363891068),
            DayCounter::Act365Fixed,
            rate.compounding(),
        )
        .unwrap(),
        0.04,
        5e-13,
    );
    // Equal 3-unit semiannual coupons are the legacy contract; the two prior coupons
    // must not be discounted back from negative times. Keep the full schedule visible.
    let legacy = spec.clone().resolve(s);
    assert_eq!(legacy.payment_dates.len(), 4);
    let disc = |end: Date| 1.02_f64.powf(-2.0 * f64::from(end - s) / 365.);
    let expected = 3. * disc(d(2024, 7, 1)) + 103. * disc(d(2025, 1, 1));
    close(legacy.dirty_price(0.04), expected, 5e-13);
    close(
        legacy.post_tax_dirty_price(0.04, BondTaxRegime::InstitutionalExempt),
        expected,
        5e-13,
    );
    close(legacy.yield_to_maturity(expected), 0.04, 5e-13);
    let final_date = spec.maturity_date;
    let expired = spec.resolve(final_date);
    assert_eq!(expired.dirty_price(0.04), 0.);
    assert!(expired.yield_to_maturity(100.).is_nan());
}

#[test]
fn gilt_schedule_to_ex_coupon_yield_and_risk() {
    let cal = Arc::new(BitsetCalendar::uk_settlement());
    let tenor = Period::Months(6);
    let schedule = ScheduleBuilder::new(d(1996, 2, 29), d(2021, 6, 7), tenor, cal.clone())
        .convention(Unadjusted)
        .rule(DateGenerationRule::Forward)
        .end_of_month(true)
        .first_date(Some(d(1996, 6, 7)))
        .try_build()
        .unwrap();
    let dc = DayCounter::try_isma_schedule(&schedule, tenor).unwrap();
    let comp = Compounding::Compounded(Frequency::Semiannual);
    let coupon = InterestRate::try_new(0.08, dc.clone(), Compounding::Simple).unwrap();
    let b = DatedFixedBond::from_schedule(
        &schedule,
        tenor,
        coupon,
        1234.,
        FixedBondPayments {
            calendar: &cal,
            convention: Unadjusted,
            payment_lag_days: 0,
            ex_coupon_days: Some((&cal, 6)),
            redemption_per_100: 100.,
        },
    )
    .unwrap();
    let june = b
        .cashflows()
        .iter()
        .find(|f| f.payment_date == d(2013, 6, 7))
        .unwrap();
    assert_eq!(june.coupon.unwrap().ex_coupon_date, Some(d(2013, 5, 30)));
    for (s, accrued, y, duration, convexity) in [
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
            5.892_816_328_120_785,
            43.7562186170272,
        ),
        (
            d(2013, 6, 7),
            0.,
            0.07494632011628181,
            5.87177226190041,
            43.498388462417665,
        ),
    ] {
        let implied = b
            .yield_from_price(s, DatedBondPrice::Clean(103.), dc.clone(), comp)
            .unwrap();
        close(implied, y, 2e-12);
        let v = b
            .price_at_yield(s, &InterestRate::try_new(y, dc.clone(), comp).unwrap())
            .unwrap();
        close(v.accrued_per_100, accrued, 1e-11);
        close(v.currency_npv, (103. + accrued) * 12.34, 5e-10);
        close(v.modified_duration, duration, 3e-10);
        close(v.convexity, convexity, 5e-10);
    }
}

#[test]
fn preceding_payment_preserves_contractual_accrual_end() {
    use ql_time::BusinessDayConvention::Preceding;
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let start = d(2023, 9, 30);
    let end = d(2024, 3, 30);
    let schedule = ScheduleBuilder::new(start, end, Period::Months(6), cal.clone())
        .convention(Unadjusted)
        .try_build()
        .unwrap();
    let dc = DayCounter::Act365Fixed;
    let b = DatedFixedBond::from_schedule(
        &schedule,
        Period::Months(6),
        InterestRate::try_new(0.05, dc.clone(), Compounding::Simple).unwrap(),
        100.,
        FixedBondPayments {
            calendar: &cal,
            convention: Preceding,
            payment_lag_days: 0,
            ex_coupon_days: None,
            redemption_per_100: 100.,
        },
    )
    .unwrap();
    assert!(
        b.cashflows()
            .iter()
            .all(|f| f.payment_date == d(2024, 3, 29))
    );
    close(b.cashflows()[0].amount, 2.49315068493150, 5e-14);
    let s = d(2024, 3, 28);
    let c = Compounding::Compounded(Frequency::Semiannual);
    let q = b
        .price_at_yield(s, &InterestRate::try_new(0.04, dc.clone(), c).unwrap())
        .unwrap();
    close(q.accrued_per_100, 2.465_753_424_657_535, 3e-13);
    close(q.dirty_per_100, 102.48203000793357, 3e-12);
    close(
        b.yield_from_price(s, DatedBondPrice::Clean(100.01627658327604), dc, c)
            .unwrap(),
        0.04,
        2e-12,
    );
}

#[test]
fn entitled_zero_clock_cash_is_not_a_yield_pillar() {
    let settlement = d(2024, 2, 28);
    let b = FixedRateBondSpec::new(
        d(2023, 8, 29),
        d(2024, 2, 29),
        0.06,
        Frequency::Semiannual,
        100.,
        Arc::new(BitsetCalendar::weekend_only()),
        Unadjusted,
        DayCounter::Act365NoLeap,
    )
    .resolve(settlement);
    let curve = ql_curves::FlatForwardCurve::new(settlement, 0.04);
    assert_eq!(b.dirty_price(0.08), 103.);
    assert_eq!(b.dirty_price_from_curve(&curve), 103.);
    assert_eq!(b.dirty_price_with_z_spread(&curve, 0.05), 103.);
    assert!(b.yield_to_maturity(103.).is_nan());
    assert!(b.z_spread(&curve, 103.).is_nan());
}

#[test]
fn payment_lag_and_ex_date_keep_representable_principal() {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let tenor = Period::Months(6);
    let schedule = ScheduleBuilder::new(d(2024, 1, 1), d(2024, 7, 1), tenor, cal.clone())
        .convention(Unadjusted)
        .try_build()
        .unwrap();
    let face = 1e308;
    let quote = f64::from_bits(1);
    let bond = DatedFixedBond::from_schedule(
        &schedule,
        tenor,
        InterestRate::try_new(0.05, DayCounter::Act365Fixed, Compounding::Simple).unwrap(),
        face,
        FixedBondPayments {
            calendar: &cal,
            convention: Unadjusted,
            payment_lag_days: 3,
            ex_coupon_days: Some((&cal, 1)),
            redemption_per_100: quote,
        },
    )
    .unwrap();
    assert_eq!(bond.entitled_cashflows(d(2024, 7, 2)).unwrap().count(), 2);
    let mut ex = bond.entitled_cashflows(d(2024, 7, 3)).unwrap();
    let principal = ex.next().unwrap();
    assert_eq!(principal.payment_date, d(2024, 7, 4));
    assert!(principal.coupon.is_none() && ex.next().is_none());
    assert_eq!(principal.amount, face * quote / 100.);
}
