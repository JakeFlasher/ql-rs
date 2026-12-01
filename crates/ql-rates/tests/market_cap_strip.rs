use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{IborCouponForecast, IndexMarket, SwapValuationDates};
use ql_rates::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period, Schedule, ScheduleBuilder,
};
use std::sync::Arc;
fn eval() -> Date {
    Date::from_ymd(2024, 5, 15).unwrap()
}
fn curves(sc: u8) -> (FlatForwardCurve<f64>, FlatForwardCurve<f64>) {
    (
        FlatForwardCurve::new(eval(), 0.023),
        FlatForwardCurve::new(eval(), if sc == 2 { 0.023 } else { 0.012 }),
    )
}
fn schedules() -> Vec<(Date, Schedule)> {
    let cal = Arc::new(BitsetCalendar::target());
    let start = Date::from_ymd(2024, 5, 17).unwrap();
    (2..=12)
        .map(|n| {
            let p = Period::Months(3 * n);
            let date = cal.try_advance(eval(), p, B::Following, false).unwrap();
            let sched = ScheduleBuilder::new(
                start,
                start.add_period(p, false),
                Period::Months(3),
                cal.clone(),
            )
            .convention(B::ModifiedFollowing)
            .try_build()
            .unwrap();
            (date, sched)
        })
        .collect()
}
fn ladder(idx: &Arc<RateIndex>) -> SpotIborCapLadder {
    SpotIborCapLadder::from_schedules(
        eval(),
        idx.clone(),
        &schedules(),
        2,
        IborCouponForecast::AtPar,
    )
    .unwrap()
}
fn terms(normal: bool, sc: u8) -> CapTermVolSurface {
    let mut rows = Vec::new();
    for i in 0..3 {
        let mut row = Vec::new();
        for j in 0..3 {
            let mut vol = if normal {
                0.009 + 0.0004 * i as f64 + if j == 1 { 0. } else { 0.00025 }
            } else {
                0.27 + 0.012 * i as f64 + if j == 1 { 0. } else { 0.008 }
            };
            if i == 1 && j == 1 {
                if sc == 1 {
                    vol += if normal { 0.0001 } else { 0.001 }
                } else if sc == 3 {
                    vol = 0.00001
                }
            }
            row.push(vol);
        }
        rows.push(row);
    }
    CapTermVolSurface::from_tenors(
        eval(),
        DayCounter::Act365Fixed,
        &BitsetCalendar::target(),
        B::Following,
        &[Period::Years(1), Period::Years(2), Period::Years(3)],
        vec![0.012, 0.025, 0.04],
        rows,
    )
    .unwrap()
}
fn model(n: bool) -> OptionletModel {
    if n {
        OptionletModel::Normal
    } else {
        OptionletModel::ShiftedLognormal { shift: 0.035 }
    }
}
#[allow(clippy::too_many_arguments)]
fn option_pv(
    l: &SpotIborCapLadder,
    rows: std::ops::Range<usize>,
    k: f64,
    call: bool,
    m: &IndexMarket<'_, FlatForwardCurve<f64>>,
    d: &FlatForwardCurve<f64>,
    model: OptionletModel,
    vol: impl FnMut(Date, f64) -> Result<f64, OptionletError>,
) -> f64 {
    DatedCapFloor::new(
        l.coupons()[rows]
            .iter()
            .cloned()
            .map(|coupon| DatedCapFloorlet {
                coupon,
                notional: 1.,
                gearing: 1.,
                spread: 0.,
                timing: None,
                strikes: if call {
                    DatedCapFloorStrike::Cap(k)
                } else {
                    DatedCapFloorStrike::Floor(k)
                },
            })
            .collect(),
    )
    .unwrap()
    .price(
        m,
        d,
        &DayCounter::Act365Fixed,
        SwapValuationDates::at(eval()),
        model,
        eval(),
        &DayCounter::Act365Fixed,
        vol,
    )
    .unwrap()
    .npv
}
fn check(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a:.17e} vs {b:.17e}");
}

#[test]
fn sparse_quote_shock_moves_an_earlier_optionlet_and_both_sides_reprice() {
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let l = ladder(&idx);
    let (dc, discount) = curves(0);
    let hist = IndexFixings::empty(&idx);
    let m = IndexMarket {
        as_of: eval(),
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &dc,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let (mut first, mut last) = (0., 0.);
    for sc in [0, 1] {
        let t = terms(true, sc);
        let modl = model(true);
        let fit = l
            .calibrate(&m, &discount, &DayCounter::Act365Fixed, &t, modl)
            .unwrap();
        assert_eq!(fit.dates()[0], Date::from_ymd(2024, 8, 15).unwrap());
        let a = fit.volatility(fit.dates()[0], 0.025, false).unwrap();
        let b = fit
            .volatility(*fit.dates().last().unwrap(), 0.025, false)
            .unwrap();
        if sc == 0 {
            (first, last) = (a, b)
        } else {
            check(a - first, -0.0000681845, 1e-9);
            check(b - last, -0.000252911, 1e-9);
        }
        for (n, term) in [(3, 1), (7, 2), (11, 3)] {
            let expiry = BitsetCalendar::target()
                .try_advance(eval(), Period::Years(term), B::Following, false)
                .unwrap();
            for &k in t.strikes() {
                for call in [false, true] {
                    let flat = t.volatility(expiry, k, false).unwrap();
                    let pv = option_pv(&l, 0..n, k, call, &m, &discount, modl, |dt, k| {
                        fit.volatility(dt, k, false)
                            .map_err(|_| OptionletError::InvalidInput)
                    });
                    check(
                        pv,
                        option_pv(&l, 0..n, k, call, &m, &discount, modl, |_, _| Ok(flat)),
                        3e-13,
                    );
                    if term == 1 && k == 0.012 && call {
                        check(pv, 0.008199528, 1e-9);
                    }
                }
            }
        }
    }
    assert!(
        l.calibrate(
            &m,
            &discount,
            &DayCounter::Act365Fixed,
            &terms(true, 3),
            model(true)
        )
        .is_err()
    );
    // With discount settlement on the first caplet payment, its market PV is
    // zero for any volatility; a bootstrap cannot infer a node from that quote.
    let first_pay = l.coupons()[0].payment_date();
    for (d, identifiable) in [(first_pay.add_days(-1), true), (first_pay, false)] {
        let later = FlatForwardCurve::new(d, 0.012);
        assert_eq!(
            l.calibrate(
                &m,
                &later,
                &DayCounter::Act365Fixed,
                &terms(true, 0),
                model(true)
            )
            .is_ok(),
            identifiable
        );
    }
    let mut bad = schedules();
    bad[1].1.dates[1] = bad[1].1.dates[1].add_days(1);
    assert!(
        SpotIborCapLadder::from_schedules(eval(), idx, &bad, 2, IborCouponForecast::AtPar).is_err()
    );
}

#[test]
fn fixed_payoff_has_no_black_support_restriction() {
    use ql_instruments::IborCoupon;
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let date = |m, d| Date::from_ymd(2024, m, d).unwrap();
    let c = IborCoupon::resolve(
        idx.clone(),
        date(5, 17),
        date(7, 2),
        date(7, 5),
        DayCounter::Act360,
        None,
        Default::default(),
    )
    .unwrap();
    let hist = IndexFixings::try_new(&idx, vec![(c.fixing_date(), -0.025)]).unwrap();
    let dt = date(6, 14);
    let yc = FlatForwardCurve::new(dt, 0.);
    let m = IndexMarket {
        as_of: dt,
        policy: FixingPolicy::default(),
        history: &hist,
        forward: &yc,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let floor = DatedCapFloor::new(vec![DatedCapFloorlet {
        coupon: c,
        notional: 1e6,
        gearing: 1.,
        spread: 0.,
        timing: None,
        strikes: DatedCapFloorStrike::Floor(0.01),
    }])
    .unwrap();
    for model in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift: 0.01 },
    ] {
        let v = floor
            .price(
                &m,
                &yc,
                &DayCounter::Act365Fixed,
                SwapValuationDates::at(dt),
                model,
                dt,
                &DayCounter::Act365Fixed,
                |_, _| panic!("known cash"),
            )
            .unwrap();
        check(v.npv, 4472.222222222223, 1e-9);
    }
}
