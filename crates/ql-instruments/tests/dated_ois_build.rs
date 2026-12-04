use ql_curves::{FlatForwardCurve, IndexFixings, RateIndex, bootstrap_piecewise_curve_helpers};
use ql_instruments::{
    BuiltOisSwap, DatedOisError, DatedOisRateHelper, DatedOisTerms, OisMaturity, OisPayment,
    OisSwapBuilder, OisValuationDates, OvernightMarket, SwapType,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, DayCounter, Frequency,
    Period,
};
use std::sync::Arc;

const CLOCK: DayCounter = DayCounter::Act365Fixed;
fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}
fn cal(holidays: &[Date]) -> Arc<BitsetCalendar> {
    let mut c = BitsetCalendar::weekend_only();
    for &d in holidays {
        c.add_holiday(d).unwrap();
    }
    Arc::new(c)
}
fn index(c: &Arc<BitsetCalendar>) -> Arc<RateIndex> {
    // The trade currency, not the name or publication delay, governs spot.
    Arc::new(RateIndex::overnight("CAD in the name", c.clone(), 0, 3, CLOCK).unwrap())
}
fn terms<'a>(i: &Arc<RateIndex>, pay_cal: &'a BitsetCalendar, lag: u32) -> DatedOisTerms<'a> {
    let pay = OisPayment {
        calendar: pay_cal,
        convention: Bdc::Following,
        lag_business_days: lag,
    };
    DatedOisTerms {
        side: SwapType::Payer,
        notional: 1e6,
        index: i.clone(),
        fixed_tenor: Period::Years(1),
        overnight_tenor: Period::Years(1),
        fixed_clock: CLOCK,
        overnight_clock: CLOCK,
        fixed_payment: pay,
        overnight_payment: pay,
        overnight_convention: Default::default(),
    }
}
fn close(x: f64, expected: f64, tol: f64) {
    assert!(
        (x - expected).abs() <= tol,
        "{x:.17} vs {expected:.17} (tol {tol})"
    );
}

#[test]
fn currency_spot_from_holiday_reference_then_signed_civil_forward() {
    let cal_roll = cal(&[]);
    let idx = index(&cal_roll);
    let s = d(2024, 6, 8); // Saturday
    let holidays = cal(&[d(2024, 6, 10), d(2024, 6, 4)]);
    // No pre-adjustment: from Saturday GBP+0 and CAD+1 both land on Monday.
    for (cc, custom, override_days, fw, expected) in [
        (*b"GBP", false, None, 0, 10),
        (*b"CAD", false, None, 0, 10),
        (*b"GBP", false, Some(2), 0, 11),
        (*b"USD", false, None, 0, 11),
        (*b"CAD", true, None, 0, 11),
        (*b"USD", true, None, 0, 12),
        (*b"GBP", true, Some(3), 0, 13),
        // June 11 minus three *calendar* days is Saturday: roll backwards to Friday.
        (*b"CAD", true, None, -3, 7),
        (*b"CAD", true, None, 3, 14),
    ] {
        let mut b = OisSwapBuilder::new(
            s,
            cc,
            OisMaturity::Tenor(Period::Months(2)),
            cal_roll.clone(),
        );
        b.settlement_days = override_days;
        b.settlement_calendar = custom.then(|| holidays.clone());
        b.forward_start = Period::Days(fw);
        let x = b.build(terms(&idx, &cal_roll, 0)).unwrap();
        assert_eq!(x.effective_date, d(2024, 6, expected));
        assert_eq!(x.fixed_schedule.dates()[0], x.effective_date);
    }
}

#[test]
fn built_aged_swap_prices_and_calibrates_the_same_forward_deposits() {
    let day = d(2024, 6, 3);
    let c = cal(&[]);
    let idx = index(&c);
    let mut b = OisSwapBuilder::new(
        day,
        *b"USD",
        OisMaturity::Tenor(Period::Months(2)),
        c.clone(),
    );
    b.forward_start = Period::Days(-3);
    let x = b.build(terms(&idx, &c, 0)).unwrap();
    assert_eq!(
        (x.effective_date, x.termination_date),
        (d(2024, 5, 31), d(2024, 7, 31))
    );
    let fw = FlatForwardCurve::new(day, 0.067);
    let discount = FlatForwardCurve::new(day, 0.023);
    let history = IndexFixings::try_new(&idx, vec![(d(2024, 5, 31), 0.039)]).unwrap();
    let m = OvernightMarket {
        as_of: day,
        history: &history,
        policy: Default::default(),
        forward: &fw,
        curve_clock: &CLOCK,
    };
    let value = x
        .swap
        .price(
            &m,
            &discount,
            &CLOCK,
            OisValuationDates::at(day),
            0.045,
            1.,
            0.,
        )
        .unwrap();
    // Independently price the past 3-day fixing times the 58-day forecast.
    let growth = (1. + 0.039 * 3. / 365.) * (0.067_f64 * 58. / 365.).exp() - 1.;
    let df = (-0.023_f64 * 58. / 365.).exp();
    close(value.overnight_leg_npv, 1e6 * df * growth, 5e-10);
    close(value.npv, 3494.0892196911764, 6e-10); // linked MakeOIS
    close(value.fair_fixed_rate.unwrap(), 0.06598380669346682, 3e-15);

    let fair = 0.052; // rebind to the calibrated projection, keep independent discounting.
    let helper = DatedOisRateHelper::try_new(
        x.swap.clone(),
        day,
        history.clone(),
        Default::default(),
        CLOCK,
        0.,
        fair,
    )
    .unwrap()
    .with_discount_curve(Arc::new(discount.clone()), CLOCK)
    .unwrap();
    let fitted = bootstrap_piecewise_curve_helpers(day, &[&helper]).unwrap();
    let fitted_market = OvernightMarket {
        as_of: day,
        history: &history,
        policy: Default::default(),
        forward: &fitted,
        curve_clock: &CLOCK,
    };
    let at_par = x
        .swap
        .price(
            &fitted_market,
            &discount,
            &CLOCK,
            OisValuationDates::at(day),
            fair,
            1.,
            0.,
        )
        .unwrap();
    close(at_par.fair_fixed_rate.unwrap(), fair, 3e-12);
    close(at_par.npv, 0., 5e-7);
}

#[test]
fn separate_leg_rolls_and_raw_eom_match_multicoupon_swap() {
    let base = d(2024, 6, 3);
    let fcal = cal(&[d(2024, 6, 28), d(2024, 11, 29)]);
    let ocal = cal(&[d(2025, 11, 28)]);
    let pay = cal(&[d(2025, 12, 2)]);
    let idx = index(&ocal);
    let mut b = OisSwapBuilder::new(
        base,
        *b"GBP",
        OisMaturity::Tenor(Period::Months(17)),
        ocal.clone(),
    );
    b.effective_date = Some(d(2024, 6, 29)); // Saturday; still used for EOM inference.
    b.forward_start = Period::Months(19); // explicit effective suppresses forward offset
    b.fixed.calendar = fcal;
    b.fixed.convention = Bdc::Following;
    b.fixed.termination_convention = Bdc::ModifiedPreceding;
    b.fixed.rule = DateGenerationRule::Forward;
    b.overnight.termination_convention = Bdc::Following;
    let build = |b: OisSwapBuilder| {
        let mut t = terms(&idx, &pay, 2);
        t.notional = 2.5e6;
        t.fixed_tenor = Period::Months(6);
        t.overnight_tenor = Period::Months(3);
        b.build(t).unwrap()
    };
    let inspect = |x: BuiltOisSwap, f: &[i32], o: &[i32], p: &[i32], npv: f64, fair: f64| {
        assert_eq!(x.effective_date, base.add_days(26)); // before either leg's roll
        let days = |v: &[Date]| v.iter().map(|d| d.days() - base.days()).collect::<Vec<_>>();
        assert_eq!(days(x.fixed_schedule.dates()), f);
        assert_eq!(days(x.overnight_schedule.dates()), o);
        assert_eq!(x.fixed_schedule.is_regular(), &[true, true, false]);
        assert_eq!(
            x.overnight_schedule.is_regular(),
            &[false, true, true, true, true, true]
        );
        assert_eq!(
            days(
                &x.swap
                    .overnight_leg()
                    .iter()
                    .map(|cp| cp.payment_date())
                    .collect::<Vec<_>>()
            ),
            p
        );
        let history = IndexFixings::empty(&idx);
        let fw = FlatForwardCurve::new(base, 0.071);
        let dis = FlatForwardCurve::new(base, -0.021);
        let m = OvernightMarket {
            as_of: base,
            history: &history,
            policy: Default::default(),
            forward: &fw,
            curve_clock: &CLOCK,
        };
        let pv = x
            .swap
            .price(&m, &dis, &CLOCK, OisValuationDates::at(base), 0.052, 1., 0.)
            .unwrap();
        close(pv.npv, npv, 5e-9);
        close(pv.fair_fixed_rate.unwrap(), fair, 4e-15);
    };
    // Two independently linked source books; one raw Saturday, two accrual
    // starts and, with the explicit termination, two distinct accrual ends.
    let x = build(b.clone());
    assert_eq!(x.termination_date, d(2025, 11, 27));
    inspect(
        x,
        &[28, 211, 392, 542],
        &[25, 88, 179, 270, 361, 452, 542],
        &[92, 183, 274, 365, 456, 546],
        71401.50076133822,
        0.07184911561521828,
    );
    b.maturity = OisMaturity::Date(d(2025, 11, 30));
    b.maturity_end_of_month = Some(false);
    let x = build(b);
    assert_eq!(x.termination_date, d(2025, 11, 30));
    inspect(
        x,
        &[28, 210, 392, 543],
        &[25, 88, 179, 270, 361, 452, 546],
        &[92, 183, 274, 365, 456, 549],
        73079.32948387461,
        0.0722750112664943,
    );
}

#[test]
fn explicit_stubs_single_coupon_and_invalid_combinations() {
    let start = d(2024, 6, 28);
    let base = d(2024, 6, 3);
    let c = cal(&[]);
    let i = index(&c);
    let mut b = OisSwapBuilder::new(
        base,
        *b"GBP",
        OisMaturity::Tenor(Period::Months(26)),
        c.clone(),
    );
    b.effective_date = Some(start);
    let mut once = terms(&i, &c, 2);
    once.fixed_tenor = Period::Frequency(1, Frequency::Once);
    once.overnight_tenor = once.fixed_tenor;
    let x = b.clone().build(once).unwrap();
    let mut z = b.clone();
    z.fixed.rule = DateGenerationRule::Zero;
    z.overnight.rule = DateGenerationRule::Zero;
    assert_eq!(z.build(terms(&i, &c, 2)).unwrap(), x);
    assert_eq!(x.fixed_schedule.dates(), &[start, d(2026, 8, 31)]);
    assert_eq!(x.swap.overnight_leg()[0].payment_date(), d(2026, 9, 2));
    b.fixed.first_date = Some(d(2024, 9, 16));
    b.fixed.next_to_last_date = Some(d(2026, 2, 16));
    let stubs = b.clone().build(terms(&i, &c, 0)).unwrap();
    for stub in [d(2024, 9, 16), d(2026, 2, 16)] {
        assert!(stubs.fixed_schedule.dates().contains(&stub));
    }
    assert!(!stubs.fixed_schedule.is_regular()[0]);
    assert!(!stubs.fixed_schedule.is_regular().last().unwrap());

    b.settlement_days = Some(0);
    assert_eq!(
        b.clone().build(terms(&i, &c, 0)),
        Err(DatedOisError::InvalidTerms)
    );
    b.settlement_days = None;
    b.currency = *b"gbp";
    assert!(b.clone().build(terms(&i, &c, 0)).is_err());
    b.currency = *b"GBP";
    b.effective_date = None;
    b.settlement_days = Some(u32::MAX);
    assert!(b.clone().build(terms(&i, &c, 0)).is_err());
    b.settlement_days = None;
    b.forward_start = Period::Weeks(i32::MAX);
    assert!(b.clone().build(terms(&i, &c, 0)).is_err());
    b.forward_start = Period::Days(0);
    b.maturity = OisMaturity::Tenor(Period::Months(-5));
    assert!(b.clone().build(terms(&i, &c, 0)).is_err());
    b.maturity = OisMaturity::Tenor(Period::Frequency(1, Frequency::Once));
    assert!(b.build(terms(&i, &c, 0)).is_err());
}
