use ql_ad::Dual2;
use ql_curves::{
    FixingBasis, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, TodayFixing,
};
use ql_instruments::{
    B3CdiRounding, CdiSwapError, DatedCdiSwap, OvernightConvention, OvernightCoupon,
    OvernightLocalBounds, OvernightLocalProjection, OvernightMarket, SwapType, SwapValuationDates,
    implied_daily_spread,
};
use ql_time::{BusinessDayConvention::Following, Date, DayCounter, Period};
use std::sync::Arc;

fn start() -> Date {
    Date::from_ymd(2024, 6, 3).unwrap()
}
fn day(idx: &RateIndex, offset: i32) -> Date {
    idx.fixing_calendar()
        .try_advance(start(), Period::Days(offset), Following, false)
        .unwrap()
}
fn coupon(ix: &Arc<RateIndex>, end: Date) -> OvernightCoupon {
    OvernightCoupon::resolve(
        ix.clone(),
        start(),
        end,
        end.add_days(7),
        ix.day_counter().clone(),
        OvernightConvention {
            daily_spread: true,
            ..Default::default()
        },
    )
    .unwrap()
}
fn close(x: f64, expected: f64, tol: f64) {
    assert!(
        (x - expected).abs() <= tol,
        "{x:.17e} vs {expected:.17e}, tolerance {tol:e}"
    );
}

#[test]
fn unchanged_cdi_rolls_from_forecasts_into_history_without_repricing() {
    let a = start().add_days(7);
    let e = a.add_days(7);
    let pay = e.add_days(2);
    let idx = RateIndex::cdi();
    let dc = idx.day_counter();
    let q = 0.1_f64.exp_m1();
    let policy = FixingPolicy {
        basis: FixingBasis::PublicationDate,
        today: TodayFixing::UseIfKnown,
    };
    let hist = IndexFixings::try_new(&idx, (0..5).map(|i| (a.add_days(i), q)).collect()).unwrap();
    let f = FlatForwardCurve::new(start(), 0.1);
    let dis = FlatForwardCurve::new(start(), -0.023);
    let tr = DatedCdiSwap::new(SwapType::Payer, 1e6, a, e, pay).unwrap();
    for (offset, observed) in [(-7, 0), (2, 2), (8, 5)] {
        let v = a.add_days(offset);
        let m = OvernightMarket {
            as_of: v,
            history: &hist,
            policy,
            forward: &f,
            curve_clock: dc,
        };
        let fixed = (5. * 0.1_f64 / 252.).exp_m1() * 1e6;
        close(
            tr.coupon().value(&m, 1e6, 1., 0.).unwrap().amount,
            fixed,
            5e-10,
        );
        for p in [0., 1., 1.123456] {
            let z = tr
                .price(
                    &m,
                    &dis,
                    &DayCounter::Act365Fixed,
                    SwapValuationDates::at(v),
                    q,
                    p,
                )
                .unwrap();
            let floating = (5. * (p * (0.1_f64 / 252.).exp_m1()).ln_1p()).exp_m1() * 1e6;
            close(z.fixed_interest, fixed, 2e-10);
            close(z.floating_interest, floating, 5e-10);
            close(z.net_cash, floating - fixed, 6e-10);
            close(
                z.npv,
                (floating - fixed) * (0.023 * f64::from(pay - v) / 365.).exp(),
                6e-10,
            );
            let counts = if p == 0. {
                (0, 0)
            } else {
                (observed, 5 - observed)
            };
            assert_eq!((z.known_resets, z.projected_resets), counts);
        }
    }

    // Friday's last observation publishes Monday. Monday/today-forecast may
    // not silently use the callback's known close. Endpoint cash uses actual ticks.
    let forecast = FixingPolicy {
        today: TodayFixing::Forecast,
        ..policy
    };
    assert!(
        matches!(tr.published_factor_e8(e,forecast,1_000_000,B3CdiRounding::HalfUp,|_|Some(1040)),
        Err(CdiSwapError::Unpublished(d)) if d==a.add_days(4))
    );
    assert_eq!(
        tr.published_factor_e8(e, policy, 1_000_000, B3CdiRounding::HalfUp, |_| Some(1040))
            .unwrap(),
        100_196_504
    ); // five published factors 1.00039270, not the smooth curve
    let empty = IndexFixings::empty(&idx);
    let settled = OvernightMarket {
        as_of: pay,
        history: &empty,
        policy,
        forward: &f,
        curve_clock: dc,
    };
    let paid = tr
        .price(
            &settled,
            &dis,
            &DayCounter::Act365Fixed,
            SwapValuationDates::at(pay),
            q,
            1.,
        )
        .unwrap();
    assert_eq!((paid.npv, paid.fair_fixed_rate), (0., None));
    assert!(
        tr.price(
            &settled,
            &dis,
            &DayCounter::Act365Fixed,
            SwapValuationDates {
                include_settlement_payments: true,
                ..SwapValuationDates::at(pay)
            },
            q,
            1.
        )
        .is_err()
    );
}

#[test]
fn signed_par_cash_is_not_the_difference_of_displayed_legs() {
    let idx = RateIndex::cdi();
    let end = day(&idx, 17);
    let face = 1e17;
    let (r, p, k) = (0.2145724552370063, 0.22, 0.043707351621612704);
    let hist = IndexFixings::try_new(&idx, (0..17).map(|i| (day(&idx, i), r)).collect()).unwrap();
    type T = Dual2<2>;
    let curve = FlatForwardCurve::new(start(), T::from_value(0.));
    let m = OvernightMarket {
        as_of: end,
        history: &hist,
        policy: Default::default(),
        forward: &curve,
        curve_clock: idx.day_counter(),
    };
    for (side, sign) in [(SwapType::Payer, 1.), (SwapType::Receiver, -1.)] {
        let tr = DatedCdiSwap::new(side, face, start(), end, end.add_days(7)).unwrap();
        let z = tr
            .price(
                &m,
                &curve,
                &DayCounter::Act365Fixed,
                SwapValuationDates::at(end),
                T::variable(k, 0),
                T::variable(p, 1),
            )
            .unwrap();
        // 410-digit independent product: this is less than one displayed-leg ULP.
        close(z.net_cash.val, sign * -0.03222714167801771, 3e-15);
        assert_eq!(z.npv.into_parts(), z.net_cash.into_parts());
        assert_eq!(z.fair_fixed_rate.unwrap().val, 0.0437073516216127);
        let daily = (r.ln_1p() / 252.).exp_m1();
        close(
            z.npv.d1[1],
            sign * face * 17. * daily * (1. + p * daily).powi(16),
            100.,
        );
        assert_eq!(z.npv.d2[0][1], 0.); // independent fixed and floating legs
    }
}

#[test]
fn split_loose_cap_denormal_cash_and_inside_spread_inversion() {
    let ix = Arc::new(RateIndex::cdi());
    let a = start();
    let e = day(&ix, 1);
    let c = coupon(&ix, e);
    let curve = FlatForwardCurve::new(a, 0.);
    let history = IndexFixings::try_new(&ix, vec![(a, 0.2)]).unwrap();
    let m = OvernightMarket {
        as_of: e,
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: ix.day_counter(),
    };
    // Exact 1 + .2 − 1.2 in these binary inputs is 2^-54, despite (.2−1.2)==−1.
    let loose = c
        .local_bounded_value(
            &m,
            1e6,
            1.,
            -1.2,
            OvernightLocalBounds::Cap(0.5),
            OvernightLocalProjection::KnownOnly,
        )
        .unwrap();
    close(loose.bounded_amount, -138027.17875302228, 1e-8);
    assert_eq!(loose.bounded_amount, loose.plain.amount);
    let t = c.daily_spread_accrual(&m).unwrap();
    let s = -0.11;
    let bump = 1e-14;
    let g = (0.2_f64 + s).ln_1p() / 252.;
    let ch = g.exp() * ((bump / (1. + 0.2 + s)).ln_1p() / 252.).exp_m1();
    close(t.cash_change(s, bump).unwrap(), ch, ch.abs() * 1e-14);
    close(
        implied_daily_spread(&[(1., t)], g.exp_m1())
            .unwrap()
            .unwrap(),
        s,
        5e-16,
    );
    let tiny = f64::from_bits(1);
    let h = IndexFixings::try_new(&ix, vec![(a, tiny)]).unwrap();
    let thin = c
        .value(&OvernightMarket { history: &h, ..m }, 1e300, 1., 0.)
        .unwrap();
    assert_eq!((thin.rate, thin.effective_index_rate), (tiny, tiny));
    close(thin.amount, tiny * (1e300_f64 / 252.), 1e-40);
}

#[test]
fn one_business_year_uniform_or_nearly_uniform_inside_spread_jets() {
    type T = Dual2<1>;
    let ix = Arc::new(RateIndex::cdi());
    let e = day(&ix, 252);
    let c = coupon(&ix, e);
    let center = -1. + 2f64.powi(-45);
    let curve = FlatForwardCurve::new(start(), T::from_value(0.));
    for r0 in [center, center.next_up()] {
        let h = IndexFixings::try_new(
            &ix,
            (0..252)
                .map(|i| (day(&ix, i), if i == 0 { r0 } else { center }))
                .collect(),
        )
        .unwrap();
        let m = OvernightMarket {
            as_of: e,
            history: &h,
            policy: Default::default(),
            forward: &curve,
            curve_clock: ix.day_counter(),
        };
        if r0 == center {
            // At exactly one business year the factor is 1+r+s, not the
            // difference of two huge reciprocal-rate moments.
            let spr = T::variable(0., 0);
            let one = T::from_value(1.);
            let val = c.value(&m, 1., one, spr).unwrap();
            assert_eq!((val.amount.d1[0], val.amount.d2[0][0]), (1., 0.));
            let b = (1. + center) * 0.125;
            let change = c
                .daily_spread_accrual(&m)
                .unwrap()
                .cash_change(spr, b)
                .unwrap();
            assert_eq!((change.val, change.d1[0], change.d2[0][0]), (b, 0., 0.));
            let trade =
                DatedCdiSwap::new(SwapType::Payer, 1., start(), e, c.payment_date()).unwrap();
            let fixed = trade.price(
                &m,
                &curve,
                ix.day_counter(),
                SwapValuationDates::at(start()),
                T::variable(center, 0),
                one,
            );
            // Settlement cannot precede the market; keep the coupon pending.
            assert!(fixed.is_err());
            let fixed = trade
                .price(
                    &m,
                    &curve,
                    ix.day_counter(),
                    SwapValuationDates::at(e),
                    T::variable(center, 0),
                    one,
                )
                .unwrap();
            assert_eq!(
                (fixed.fixed_interest.d2[0][0], fixed.npv.d2[0][0]),
                (0., 0.)
            );
        }
        let (cash, slope, bend) = c
            .daily_spread_accrual(&m)
            .unwrap()
            .cash_jet(T::variable(0., 0))
            .unwrap();
        // G=(a+s)^(251/252)(b+s)^(1/252). G''/G is minus the weighted
        // variance of the two reciprocal gross rates; exactly zero if a=b.
        let (a, b) = (1. + center, 1. + r0);
        let w = 1. / 252.;
        let (u, v) = (1. / a, 1. / b);
        let mu = (1. - w) * u + w * v;
        let gross = a * (w * ((b - a) / a).ln_1p()).exp();
        let curvature = -gross * w * (1. - w) * ((a - b) / (a * b)).powi(2);
        let log_slope = mu - 2. * (u + v);
        let third = curvature * log_slope;
        let fourth = curvature * (log_slope.powi(2) + (1. + w) * u * u + (2. - w) * v * v);
        for (x, y) in [
            (cash.d1[0], gross * mu),
            (slope.val, gross * mu),
            (cash.d2[0][0], curvature),
            (slope.d1[0], curvature),
            (bend.val, curvature),
            (slope.d2[0][0], third),
            (bend.d1[0], third),
            (bend.d2[0][0], fourth),
        ] {
            close(x, y, y.abs().max(1.) * 3e-13);
        }
    }
}

#[test]
fn a_positive_daily_factor_can_have_no_representable_annual_par_quote() {
    let index = RateIndex::cdi();
    let end = day(&index, 1);
    let history = IndexFixings::try_new(&index, vec![(start(), -0.99)]).unwrap();
    let curve = FlatForwardCurve::new(start(), 0.);
    let market = OvernightMarket {
        as_of: end,
        history: &history,
        forward: &curve,
        curve_clock: index.day_counter(),
        policy: Default::default(),
    };
    let swap = DatedCdiSwap::new(SwapType::Payer, 1., start(), end, day(&index, 2)).unwrap();
    let v = swap
        .price(
            &market,
            &curve,
            index.day_counter(),
            SwapValuationDates::at(end),
            0.,
            10.,
        )
        .unwrap();
    let daily = 10. * ((-0.99_f64).ln_1p() / 252.).exp_m1();
    close(v.npv, daily, 5e-16);
    assert_eq!((daily.ln_1p() * 252.).exp_m1(), -1.);
    assert_eq!(v.fair_fixed_rate, None);
}
