use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{
    DatedOisSwap, DatedOisTerms, OisPayment, OisValuationDates, OvernightConvention,
    OvernightMarket, SwapType,
};
use ql_time::{BusinessDayConvention as B, Date, DayCounter, Period, ScheduleBuilder};
use std::sync::Arc;

fn d(m: u8, day: u8) -> Date {
    Date::from_ymd(2024, m, day).unwrap()
}
fn resolved(idx: Arc<RateIndex>, side: SwapType, shift: bool) -> DatedOisSwap {
    resolved_spread(idx, side, shift, false)
}

fn resolved_spread(
    idx: Arc<RateIndex>,
    side: SwapType,
    shift: bool,
    daily_spread: bool,
) -> DatedOisSwap {
    let cal = Arc::new(idx.fixing_calendar().clone());
    let sched = |months| {
        ScheduleBuilder::new(d(7, 1), d(9, 1), Period::Months(months), cal.clone())
            .convention(B::ModifiedFollowing)
            .try_build()
            .unwrap()
    };
    let pay = OisPayment {
        calendar: &cal,
        convention: B::Following,
        lag_business_days: 2,
    };
    DatedOisSwap::from_schedules(
        &sched(2),
        &sched(1),
        DatedOisTerms {
            side,
            notional: 1e6,
            index: idx,
            fixed_tenor: Period::Months(2),
            overnight_tenor: Period::Months(1),
            fixed_clock: DayCounter::Act360,
            overnight_clock: DayCounter::Act360,
            fixed_payment: pay,
            overnight_payment: pay,
            overnight_convention: OvernightConvention {
                lookback_days: Some(2),
                observation_shift: shift,
                daily_spread,
                ..Default::default()
            },
        },
    )
    .unwrap()
}
fn history(idx: &RateIndex, asof: Date) -> IndexFixings {
    IndexFixings::try_new(
        idx,
        (d(6, 18).days()..asof.days())
            .map(Date::from_days)
            .filter(|x| idx.fixing_calendar().is_business_day(*x))
            .map(|x| (x, 0.015 + 0.0025 * f64::from((x - d(6, 10)) % 10)))
            .collect(),
    )
    .unwrap()
}
fn near(v: f64, w: f64, t: f64) {
    assert!((v - w).abs() <= t, "{v} vs {w}");
}
#[test]
fn dated_ois_matches_seasoned_two_curve_cpp_and_reprices_both_quotes() {
    let idx = Arc::new(RateIndex::sofr());
    // Compiled MakeOIS: bimonthly fixed and monthly overnight leg, 2-day
    // lag, 2-day lookback spanning the July 4 holiday. No settlement-day cash.
    for (date, shift, npv, par, fixed) in [
        (
            d(6, 21),
            false,
            2145.930648708598,
            0.04714649742660473,
            -6183.475784573924,
        ),
        (
            d(7, 8),
            false,
            1613.501185814044,
            0.04412006317003675,
            -6192.121748567139,
        ),
        (
            d(7, 8),
            true,
            1645.804245537714,
            0.04430265116430383,
            -6192.121748567139,
        ),
        (
            d(8, 5),
            true,
            -2360.106588812923,
            0.02169053180829,
            -6206.388521210942,
        ),
    ] {
        let hist = history(&idx, date);
        let p = FlatForwardCurve::with_day_counter(date, 0.045, DayCounter::Act360);
        let c = FlatForwardCurve::new(date, 0.03);
        let market = OvernightMarket {
            as_of: date,
            history: &hist,
            policy: FixingPolicy::default(),
            forward: &p,
            curve_clock: &DayCounter::Act360,
        };
        for side in [SwapType::Payer, SwapType::Receiver] {
            let s = resolved(idx.clone(), side, shift);
            let eval = |r, spread| {
                s.price(
                    &market,
                    &c,
                    &DayCounter::Act365Fixed,
                    OisValuationDates::at(date),
                    r,
                    1.,
                    spread,
                )
                .unwrap()
            };
            let out = eval(0.035, 0.002);
            assert_eq!(
                out.fair_external_spread,
                eval(0.035, 1e14).fair_external_spread
            );
            let sign = if side == SwapType::Payer { 1. } else { -1. };
            near(out.npv, sign * npv, 1e-7);
            near(out.fixed_leg_npv, sign * fixed, 1e-8);
            near(out.overnight_leg_npv, sign * (npv - fixed), 1e-7);
            near(out.fair_fixed_rate.unwrap(), par, 2e-12);
            near(eval(out.fair_fixed_rate.unwrap(), 0.002).npv, 0., 1e-8);
            near(eval(0.035, out.fair_external_spread.unwrap()).npv, 0., 1e-8);
        }
    }
}
#[test]
fn settlement_and_npv_dates_have_independent_roles() {
    let idx = Arc::new(RateIndex::sofr());
    let date = d(8, 5);
    let s = resolved(idx.clone(), SwapType::Payer, false);
    let hist = history(&idx, date);
    let p = FlatForwardCurve::new(date, 0.045);
    let c = FlatForwardCurve::new(date, 0.031);
    let market = OvernightMarket {
        as_of: date,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &p,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let eval = |settlement, npv_date, include_settlement_payments| {
        s.price(
            &market,
            &c,
            &DayCounter::Act365Fixed,
            OisValuationDates {
                settlement,
                npv_date,
                include_settlement_payments,
            },
            0.035,
            1.,
            0.002,
        )
        .unwrap()
    };
    near(
        eval(date, date, true).npv - eval(date, date, false).npv,
        s.overnight_leg()[0]
            .value(&market, 1e6, 1., 0.002)
            .unwrap()
            .amount,
        1e-8,
    );
    near(
        eval(date, date.add_days(5), false).npv,
        eval(date, date, false).npv * (0.031 * 5.0_f64 / 365.).exp(),
        1e-8,
    );
    let expired = eval(d(9, 5), date, false);
    assert_eq!(expired.npv, 0.);
    assert!(expired.fair_fixed_rate.is_none());
}

#[test]
fn daily_compounded_spread_solves_nonlinear_zero_npv() {
    let idx = Arc::new(RateIndex::sofr());
    let as_of = d(7, 8);
    let hist = history(&idx, as_of);
    let c = FlatForwardCurve::new(as_of, 0.04);
    let m = OvernightMarket {
        as_of,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &c,
        curve_clock: &DayCounter::Act365Fixed,
    };
    for side in [SwapType::Payer, SwapType::Receiver] {
        let swap = resolved_spread(idx.clone(), side, true, true);
        let dates = OisValuationDates::at(as_of);
        for fixed in [-0.015, 0.035] {
            let par = swap
                .par_spread(&m, &c, m.curve_clock, dates, fixed, 1.)
                .unwrap();
            let v = swap
                .price(&m, &c, m.curve_clock, dates, fixed, 1., par)
                .unwrap();
            near(v.npv, 0., 1e-8);
            assert!(v.fair_external_spread.is_none());
        }
        let inactive = swap.par_spread(
            &m,
            &c,
            m.curve_clock,
            OisValuationDates::at(d(9, 10)),
            0.03,
            1.,
        );
        assert!(inactive.is_err());
    }
}
