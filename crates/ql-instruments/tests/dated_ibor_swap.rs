use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::*;
use ql_time::{BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period};
use std::sync::Arc;

fn d(m: u8, k: u8) -> Date {
    Date::from_ymd(2024, m, k).unwrap()
}
fn spec(side: SwapType) -> VanillaSwapSpec {
    VanillaSwapSpec {
        effective_date: d(5, 17),
        termination_date: Date::from_ymd(2025, 5, 19).unwrap(),
        notional: 1e6,
        fixed_rate_or_coupon: 0.036,
        fixed_tenor: Period::Months(6),
        float_tenor: Period::Months(3),
        calendar: Arc::new(BitsetCalendar::target()),
        bdc: B::ModifiedFollowing,
        fixed_dc: DayCounter::Act365Fixed,
        float_dc: DayCounter::Act360,
        swap_type: side,
    }
}
fn swap(side: SwapType, forecast: IborCouponForecast, idx: Arc<RateIndex>) -> DatedIborSwap {
    spec(side)
        .try_resolve_dated(
            idx,
            IborCouponConvention {
                forecast,
                ..Default::default()
            },
        )
        .unwrap()
}
fn history(i: &RateIndex, swap: &DatedIborSwap, as_of: Date, include_today: bool) -> IndexFixings {
    let rows = swap
        .floating_leg()
        .iter()
        .map(|c| c.fixing_date())
        .filter(|&f| f < as_of || (f == as_of && include_today))
        .map(|f| (f, 0.0125 + 0.001 * f64::from((f.days() + 25569) % 7)))
        .collect();
    IndexFixings::try_new(i, rows).unwrap()
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() < t, "{x} vs {y}");
}

#[test]
fn seasoned_market_swap_matches_cpp_and_both_par_quotes_reprice() {
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    for side in [SwapType::Payer, SwapType::Receiver] {
        let s = swap(side, IborCouponForecast::AtPar, idx.clone());
        for (as_of, known, rate, expected, fpv, par, margin) in [
            (
                d(5, 15),
                false,
                0.047,
                13084.50084005353,
                -35543.97962640297,
                0.0492523717150688,
                -0.0112314068415253,
            ),
            (
                d(5, 15),
                true,
                0.047,
                5264.690724981949,
                -35543.97962640297,
                0.04133223539095668,
                -0.003443327779232567,
            ),
            (
                d(6, 10),
                true,
                0.047,
                5273.698880478085,
                -35604.79719616199,
                0.04133223539095667,
                -0.003443327779232565,
            ),
            (
                d(6, 10),
                true,
                0.0471,
                5348.133189095388,
                -35604.79719616199,
                0.04140749589856355,
                -0.003517333422509962,
            ),
            (
                d(11, 18),
                true,
                0.047,
                -791.5348628763277,
                -17737.14713681694,
                0.03439347022135256,
                0.003379781991458021,
            ),
        ] {
            let h = history(&idx, &s, as_of, known);
            let dc = FlatForwardCurve::new(as_of, 0.024);
            let fc = FlatForwardCurve::new(as_of, rate);
            let m = IndexMarket {
                as_of,
                history: &h,
                policy: FixingPolicy::default(),
                forward: &fc,
                curve_clock: &DayCounter::Act365Fixed,
            };
            let price = |r, b| {
                s.price(
                    &m,
                    &dc,
                    &DayCounter::Act365Fixed,
                    SwapValuationDates::at(as_of),
                    r,
                    1.,
                    b,
                )
                .unwrap()
            };
            let v = price(0.036, 0.0018);
            let sign = if side == SwapType::Payer { 1. } else { -1. };
            close(sign * v.npv, expected, 2e-7);
            close(sign * v.fixed_leg_npv, fpv, 1e-7);
            close(v.fair_fixed_rate.unwrap(), par, 1e-12);
            close(v.fair_spread.unwrap(), margin, 1e-12);
            close(price(v.fair_fixed_rate.unwrap(), 0.0018).npv, 0., 1e-9);
            close(price(0.036, v.fair_spread.unwrap()).npv, 0., 1e-9);
        }
    }
}

#[test]
fn historical_coupons_skip_settled_fixings_and_keep_projection_pv01() {
    use ql_ad::Dual;
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let s = swap(SwapType::Payer, IborCouponForecast::Indexed, idx.clone());
    let dt = d(11, 18);
    let dc = DayCounter::Act365Fixed;
    let h = IndexFixings::try_new(
        &idx,
        s.floating_leg()
            .iter()
            .filter(|c| c.payment_date() > dt && c.fixing_date() <= dt)
            .map(|c| (c.fixing_date(), 0.02))
            .collect(),
    )
    .unwrap();
    let f = FlatForwardCurve::new(dt, Dual::<1>::variable(0.047, 0));
    let dis = FlatForwardCurve::new(dt, Dual::<1>::from_value(0.024));
    let v = s
        .price(
            &IndexMarket {
                as_of: dt,
                history: &h,
                policy: FixingPolicy::default(),
                forward: &f,
                curve_clock: &dc,
            },
            &dis,
            &dc,
            SwapValuationDates::at(dt),
            Dual::from_value(0.036),
            Dual::from_value(1.),
            Dual::from_value(0.0018),
        )
        .unwrap();
    let pv = |r| {
        let ff = FlatForwardCurve::new(dt, r);
        s.price(
            &IndexMarket {
                as_of: dt,
                history: &h,
                policy: FixingPolicy::default(),
                forward: &ff,
                curve_clock: &dc,
            },
            &FlatForwardCurve::new(dt, 0.024),
            &dc,
            SwapValuationDates::at(dt),
            0.036,
            1.,
            0.0018,
        )
        .unwrap()
        .npv
    };
    let step = 1e-6;
    close(
        v.npv.d[0],
        (pv(0.047 + step) - pv(0.047 - step)) / (2. * step),
        2e-4,
    );
}

#[test]
fn legacy_fair_spread_prices_float_over_fixed_and_excludes_settled_cash() {
    let dt = d(11, 18);
    let discount = FlatForwardCurve::new(dt, 0.025);
    let f = FlatForwardCurve::new(dt, 0.041);
    let mut s = spec(SwapType::Payer).resolve(dt);
    s.floating_leg.rates_or_spreads.fill(0.0018);
    let par = s.fair_spread(&discount, &f);
    assert!((par - s.fair_rate(&discount, &f)).abs() > 0.01);
    s.floating_leg.rates_or_spreads.fill(par);
    close(s.npv(&discount, &f), 0., 5e-10);
    let k = s
        .fixed_leg
        .payment_dates
        .iter()
        .position(|&p| p == dt)
        .unwrap();
    s.fixed_leg.rates_or_spreads[k] = 123.;
    close(s.npv(&discount, &f), 0., 5e-10);
}

#[test]
fn single_stub_rolls_both_references_and_zero_gearing_is_fixed_cash() {
    use ql_ad::Dual;
    let mut s = spec(SwapType::Payer);
    s.termination_date = d(7, 2);
    s.fixed_tenor = Period::Months(3);
    s.float_dc = DayCounter::ActActIsma;
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let swap = s
        .try_resolve_dated(idx.clone(), Default::default())
        .unwrap();
    let tau = swap.floating_leg()[0].accrual_fraction();
    close(tau, 0.13788968824940048, 1e-15);
    let dt = d(5, 15);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(s.effective_date, 0.047);
    let h = IndexFixings::empty(&idx);
    let m = IndexMarket {
        as_of: dt,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };
    let dates = SwapValuationDates {
        npv_date: s.termination_date,
        ..SwapValuationDates::at(s.effective_date)
    };
    for (g, expected) in [(0., 137.88968824934855), (1., 6_548.895_113_889_606)] {
        close(
            swap.price(&m, &f, &dc, dates, 0., g, 0.001).unwrap().npv,
            expected,
            2e-8,
        );
    }
    let f = FlatForwardCurve::new(s.effective_date, Dual::<1>::from_value(0.047));
    let m = IndexMarket {
        as_of: dt,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };
    let zero = Dual::from_value(0.);
    let a = swap
        .price(&m, &f, &dc, dates, zero, Dual::variable(0., 0), zero)
        .unwrap();
    close(a.npv.d[0], 6_548.895_113_889_606 - 137.88968824934855, 2e-8);
    // After the fixing date a constant-zero leg needs neither a fixing nor volatility.
    let m = IndexMarket {
        as_of: d(5, 16),
        ..m
    };
    close(
        swap.price_with_timing(
            &m,
            &f,
            &dc,
            dates,
            zero,
            zero,
            Dual::from_value(0.001),
            |_| panic!("unused timing"),
        )
        .unwrap()
        .npv
        .val,
        137.88968824934855,
        1e-8,
    );
    assert!(
        swap.price(&m, &f, &dc, dates, zero, Dual::variable(0., 0), zero)
            .is_err()
    );
}

#[test]
fn standalone_ibor_leg_distinguishes_principal_only_from_missing_schedule() {
    let cal = Arc::new(BitsetCalendar::target());
    let mut schedule = ql_time::Schedule {
        dates: std::iter::once(d(5, 17)).collect(),
        is_regular: Default::default(),
        convention: B::ModifiedFollowing,
        calendar: cal.clone(),
        end_of_month: false,
    };
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Following,
        lag_business_days: 2,
    };
    let resolve = |s: &ql_time::Schedule| {
        resolve_ibor_leg(
            s,
            Period::Months(3),
            &DayCounter::Act360,
            pay,
            Arc::new(RateIndex::euribor(Period::Months(3)).unwrap()),
            IborCouponConvention::default(),
        )
    };
    assert!(resolve(&schedule).unwrap().is_empty());
    schedule.dates.clear();
    assert!(resolve(&schedule).is_err());
}
