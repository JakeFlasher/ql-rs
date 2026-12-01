use ql_ad::{Dual, Real};
use ql_curves::{DiscountCurve, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{
    DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IndexMarket, SwapPayment, SwapType,
};
use ql_rates::{
    CashAnnuityModel, DatedEuropeanSwaption, DatedSwaptionError, DatedSwaptionSettlement as Settle,
    DatedSwaptionValue, SwaptionVolQuote,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention::ModifiedFollowing as Roll, Date, DateGenerationRule,
    DayCounter as Dc, Period, ScheduleBuilder, Thirty360Convention,
};
use ql_vol::OptionletModel;
use std::sync::Arc;
fn d(y: i32, m: u8, k: u8) -> Date {
    Date::from_ymd(y, m, k).unwrap()
}
fn now() -> Date {
    d(2024, 5, 15)
}
fn exercise() -> Date {
    d(2024, 10, 15)
}
fn reference() -> Date {
    d(2024, 5, 17)
}
fn ix() -> Arc<RateIndex> {
    Arc::new(RateIndex::euribor(Period::Months(3)).unwrap())
}
fn swap(index: Arc<RateIndex>, start: Date, payer: bool, dc: Dc) -> DatedIborSwap {
    let cal = Arc::new(BitsetCalendar::target());
    let end = d(2027, 9, 2);
    let leg = |n| {
        ScheduleBuilder::new(start, end, Period::Months(n), cal.clone())
            .convention(Roll)
            .rule(DateGenerationRule::Forward)
            .try_build()
            .unwrap()
    };
    let payment = SwapPayment {
        calendar: &cal,
        convention: Roll,
        lag_business_days: 0,
    };
    DatedIborSwap::from_schedules(
        &leg(6),
        &leg(3),
        DatedIborSwapTerms {
            side: if payer {
                SwapType::Payer
            } else {
                SwapType::Receiver
            },
            notional: 1e6,
            index,
            fixed_tenor: Period::Months(6),
            float_tenor: Period::Months(3),
            fixed_clock: dc,
            float_clock: Dc::Act360,
            fixed_payment: payment,
            float_payment: payment,
            coupon_convention: IborCouponConvention::default(),
        },
    )
    .unwrap()
}
fn curve<T: Real>(refd: Date, dc: &Dc, dfs: [f64; 3], shift: T) -> DiscountCurve<T> {
    let t = [200, 711, 1500].map(|n| dc.year_fraction(refd, refd.add_days(n), None, None));
    DiscountCurve::new(
        refd,
        t.to_vec(),
        dfs.into_iter()
            .zip(t)
            .map(|(v, y)| (-shift * y).exp() * v)
            .collect(),
    )
}
#[allow(clippy::too_many_arguments)]
fn price<T: Real>(
    spot: bool,
    spread: f64,
    payer: bool,
    normal: bool,
    settle: Settle,
    df_shift: T,
    ff_shift: T,
    v_shift: T,
    skew: bool,
) -> DatedSwaptionValue<T> {
    let f = curve(reference(), &Dc::Act360, [0.975, 0.911, 0.806], ff_shift);
    let disc = curve(now(), &Dc::Act365Fixed, [0.988, 0.925, 0.84], df_shift);
    let i = ix();
    let h = IndexFixings::empty(&i);
    let underlying = swap(
        i,
        if spot { d(2024, 10, 17) } else { exercise() },
        payer,
        Dc::Thirty360(Thirty360Convention::BondBasis),
    );
    let trade = DatedEuropeanSwaption::new(
        underlying,
        exercise(),
        T::from_f64(0.041),
        T::from_f64(spread),
        settle,
    )
    .unwrap();
    trade
        .price(
            &IndexMarket {
                as_of: now(),
                history: &h,
                policy: Default::default(),
                forward: &f,
                curve_clock: &Dc::Act360,
            },
            &disc,
            &Dc::Act365Fixed,
            reference(),
            &Dc::Act360,
            false,
            |req| {
                assert_eq!(req.exercise, exercise());
                let x = f64::from(exercise() - d(2024, 8, 19))
                    / f64::from(d(2025, 2, 17) - d(2024, 8, 19));
                let y = (req.swap_length - 1.) / 2.;
                let volatility = T::from_f64(if normal {
                    0.007 + 0.0007 * x + 0.0004 * y
                } else {
                    0.22 + 0.023 * x + 0.014 * y
                }) + v_shift
                    + (req.strike - 0.04)
                        * if !skew {
                            0.
                        } else if normal {
                            0.15
                        } else {
                            1.2
                        };
                Ok(SwaptionVolQuote {
                    model: if normal {
                        OptionletModel::Normal
                    } else {
                        OptionletModel::ShiftedLognormal {
                            shift: T::from_f64(0.02 + 0.001 * x + 0.0005 * y),
                        }
                    },
                    volatility,
                })
            },
        )
        .unwrap()
}
fn near(x: f64, y: f64, eps: f64) {
    assert!((x - y).abs() <= eps, "{x} vs {y}");
}
#[test]
fn shaped_curve_quotes_match_cash_and_physical_settlement() {
    // Compiled QuantLib deb55dc; the cash annuities use actual BondBasis
    // stub coupons at a semiannual yield. Only payment numeraire differs.
    for (settle, pv, ann, delta, vega) in [
        (
            Settle::Physical,
            36424.29091737029,
            2644539.536757443,
            2637839.153704901,
            13454.001731955741,
        ),
        (
            Settle::CollateralizedCashPrice,
            36424.29091737029,
            2644539.536757443,
            2637839.153704901,
            13454.001731955741,
        ),
        (
            Settle::ParYield(CashAnnuityModel::DiscountCurve),
            35977.62434358002,
            2612109.8755509695,
            2605491.6584669556,
            13289.016972993277,
        ),
        (
            Settle::ParYield(CashAnnuityModel::SwapRate),
            35526.47795669833,
            2579354.9631854706,
            2572819.736148174,
            13122.377510217151,
        ),
    ] {
        let value = price(true, 0.002, true, true, settle, 0., 0., 0., false);
        let v = value.details.unwrap();
        near(value.npv, pv, 2e-8);
        near(v.annuity, ann, 2e-8);
        near(v.delta.unwrap(), delta, 4e-8);
        near(v.vega, vega, 2e-8);
        near(v.swap_length, 34. / 12., 1e-15);
        near(v.expiry_time, 151. / 360., 1e-15);
        near(v.forward, 0.052729584360370264, 2e-15);
        near(v.strike, 0.038959893289891634, 2e-15);
        let put = price(true, 0.002, false, true, settle, 0., 0., 0., false);
        near(value.npv - put.npv, ann * (v.forward - v.strike), 2e-8);
    }
    let r = price(false, 0., false, false, Settle::Physical, 0., 0., 0., false);
    near(r.npv, 1853.4488447800122, 2e-8);
    near(r.details.unwrap().swap_length, 35. / 12., 1e-15);
}

#[test]
fn skew_full_curve_risk_is_not_held_annuity_delta() {
    let s = Settle::ParYield(CashAnnuityModel::DiscountCurve);
    let x = price(
        true,
        0.002,
        true,
        true,
        s,
        Dual::<3>::variable(0., 0),
        Dual::variable(0., 1),
        Dual::variable(0., 2),
        true,
    );
    near(x.npv.val, 35975.71296646451, 2e-8);
    let pv = |dd, ff, v| price(true, 0.002, true, true, s, dd, ff, v, true).npv;
    let h = 1e-7;
    for axis in 0..3 {
        let mut shocks = [0.; 3];
        shocks[axis] = h;
        let hi = pv(shocks[0], shocks[1], shocks[2]);
        let lo = pv(-shocks[0], -shocks[1], -shocks[2]);
        near(x.npv.d[axis], (hi - lo) / (2. * h), 0.003);
    }
    near(x.npv.d[2], x.details.unwrap().vega, 2e-8);
}

#[test]
fn exercise_day_is_an_explicit_event_and_uses_real_fixings() {
    let ex = exercise();
    let idx = ix();
    let f = FlatForwardCurve::new(ex, 0.043);
    let start = ex;
    let missing = IndexFixings::empty(&idx);
    let history = IndexFixings::try_new(&idx, vec![(d(2024, 10, 11), 0.01)]).unwrap();
    let vanilla = swap(idx.clone(), start, true, Dc::Act365Fixed);
    assert!(
        DatedEuropeanSwaption::new(
            vanilla.clone(),
            ex.add_days(1),
            0.041,
            0.002,
            Settle::Physical
        )
        .is_err()
    );
    let o = DatedEuropeanSwaption::new(vanilla, ex, 0.041, 0.002, Settle::Physical).unwrap();
    let run = |as_of, history, include| {
        o.price(
            &IndexMarket {
                as_of,
                history,
                policy: Default::default(),
                forward: &f,
                curve_clock: &Dc::Act365Fixed,
            },
            &f,
            &Dc::Act365Fixed,
            ex,
            &Dc::Act365Fixed,
            include,
            |_| panic!("no smile on/after exercise"),
        )
    };
    assert!(run(ex, &missing, false).unwrap().details.is_none());
    assert!(
        run(ex.add_days(1), &missing, true)
            .unwrap()
            .details
            .is_none()
    );
    assert!(matches!(
        run(ex, &missing, true),
        Err(DatedSwaptionError::Underlying(_))
    ));
    let x = run(ex, &history, true).unwrap();
    near(x.npv, 3792.65286201009, 2e-8);
    assert_eq!(x.details.unwrap().implied_volatility, None);
    assert_eq!(x.details.unwrap().vega, 0.);
}

#[test]
fn negative_rate_short_underlier_keeps_the_one_month_smile_floor() {
    let ex = exercise();
    let cal = Arc::new(BitsetCalendar::target());
    let tenor = Period::Months(6);
    let sc = ScheduleBuilder::new(ex, ex.add_days(7), tenor, cal.clone())
        .rule(DateGenerationRule::Forward)
        .convention(Roll)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: Roll,
        lag_business_days: 0,
    };
    let idx = ix();
    let empty = IndexFixings::empty(&idx);
    let underlying = DatedIborSwap::from_schedules(
        &sc,
        &sc,
        DatedIborSwapTerms {
            side: SwapType::Payer,
            notional: 1e6,
            index: idx,
            fixed_tenor: tenor,
            float_tenor: tenor,
            fixed_clock: Dc::Act365Fixed,
            float_clock: Dc::Act360,
            fixed_payment: pay,
            float_payment: pay,
            coupon_convention: Default::default(),
        },
    )
    .unwrap();
    let o = DatedEuropeanSwaption::new(underlying, ex, -0.005, 0., Settle::Physical).unwrap();
    let disc = FlatForwardCurve::new(now(), -0.004);
    let fwd = FlatForwardCurve::new(now(), -0.003);
    let m = IndexMarket {
        as_of: now(),
        history: &empty,
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &Dc::Act365Fixed,
    };
    let price = |model, v| {
        o.price(
            &m,
            &disc,
            &Dc::Act365Fixed,
            now(),
            &Dc::Act365Fixed,
            false,
            |q| {
                assert_eq!(q.swap_length, 1. / 12.);
                Ok(SwaptionVolQuote {
                    model,
                    volatility: v,
                })
            },
        )
    };
    assert!(matches!(
        price(OptionletModel::ShiftedLognormal { shift: 0. }, 0.22),
        Err(DatedSwaptionError::Optionlet(_))
    ));
    near(
        price(OptionletModel::Normal, 0.006).unwrap().npv,
        52.8473,
        1e-4,
    );
    near(
        price(OptionletModel::ShiftedLognormal { shift: 0.02 }, 0.22)
            .unwrap()
            .npv,
        42.9802,
        1e-4,
    );
    assert!(matches!(
        o.price(
            &m,
            &disc,
            &Dc::Act365Fixed,
            ex.add_days(1),
            &Dc::Act365Fixed,
            false,
            |_| panic!()
        ),
        Err(DatedSwaptionError::InvalidDates)
    ));
}
