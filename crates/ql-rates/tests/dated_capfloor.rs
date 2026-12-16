mod common;

use common::{d, near};
use ql_ad::Dual;
use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, TodayFixing};
use ql_instruments::{IborCoupon, IborTiming, IborVarianceModel, IndexMarket, SwapValuationDates};
use ql_rates::{
    DatedCapFloor, DatedCapFloorError, DatedCapFloorStrike as Strike, DatedCapFloorValue,
    DatedCapFloorlet, OptionletError, OptionletModel,
};
use ql_time::{DayCounter as Dc, Period};
use std::sync::Arc;
type Jet = Dual<3>;
fn fixture(
    sc: u8,
    normal: bool,
    g: f64,
    kind: u8,
) -> (DatedCapFloor<Jet>, DatedCapFloorValue<Jet>) {
    let today = match sc {
        0 => d(2024, 5, 13),
        1 | 2 => d(2024, 5, 15),
        _ => d(2024, 6, 10),
    };
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let history = IndexFixings::try_new(
        &idx,
        if sc >= 2 {
            vec![(d(2024, 5, 15), 0.019)]
        } else {
            vec![]
        },
    )
    .unwrap();
    let f = FlatForwardCurve::new(
        today,
        Jet::variable(if sc == 4 { -0.0039 } else { -0.004 }, 1),
    );
    let disc = FlatForwardCurve::new(today, Jet::variable(0.023, 2));
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &f,
        curve_clock: &Dc::Act365Fixed,
    };
    let j = Jet::from_value;
    let strikes = match kind {
        0 => Strike::Cap(j(0.005)),
        1 => Strike::Floor(j(-0.001)),
        _ => Strike::Collar {
            cap: j(0.005),
            floor: j(-0.001),
        },
    };
    let trade = DatedCapFloor::new(
        [
            (d(2024, 1, 15), d(2024, 4, 15), d(2024, 4, 17)),
            (d(2024, 5, 17), d(2024, 7, 2), d(2024, 7, 5)),
            (d(2024, 7, 2), d(2024, 10, 2), d(2024, 10, 4)),
            (d(2024, 10, 2), d(2025, 1, 2), d(2025, 1, 6)),
        ]
        .map(|(a, b, p)| DatedCapFloorlet {
            coupon: IborCoupon::resolve(
                idx.clone(),
                a,
                b,
                p,
                Dc::Act365Fixed,
                None,
                Default::default(),
            )
            .unwrap(),
            notional: 1e6,
            gearing: j(g),
            spread: j(0.003),
            strikes,
            timing: None,
        })
        .into(),
    )
    .unwrap();
    let model = if normal {
        OptionletModel::Normal
    } else {
        OptionletModel::ShiftedLognormal { shift: j(0.035) }
    };
    let value = trade
        .price(
            &market,
            &disc,
            &Dc::Act365Fixed,
            SwapValuationDates::at(today),
            model,
            today,
            &Dc::Act365Fixed,
            |_, _| Ok(Jet::variable(if normal { 0.011 } else { 0.39 }, 0)),
        )
        .unwrap();
    (trade, value)
}

#[test]
fn compiled_seasoned_cap_varies_with_today_policy_not_fixed_coupon_vega() {
    for (sc, pv) in [
        (0, 290.9267670987206),
        (1, 282.81313670169584),
        (2, 3015.1141106794007),
        (3, 2926.751244781346),
        (4, 2932.754734469595),
    ] {
        let (_, v) = fixture(sc, true, 1.25, 0);
        near(v.npv.val, pv, 1e-8);
        assert!(v.optionlets[0].forward.is_none());
        if sc >= 1 {
            assert_eq!(v.optionlets[1].npv.d[0], 0.);
        }
        if sc >= 2 {
            let amount = v.optionlets[1].npv;
            assert_eq!(amount.d[1], 0.);
            let as_of = if sc == 2 {
                d(2024, 5, 15)
            } else {
                d(2024, 6, 10)
            };
            near(
                amount.d[2],
                -f64::from(d(2024, 7, 5) - as_of) / 365. * amount.val,
                1e-10,
            );
        }
    }
    let (_, collar) = fixture(2, false, -1.25, 2);
    near(collar.npv.val, -447.73547026002507, 1e-8);
    near(collar.optionlets[2].npv.d[0], 741.1845371767267, 1e-7);
}

#[test]
fn negative_gearing_smile_and_common_strike_collar_parity() {
    let a = d(2024, 5, 17);
    let b = d(2024, 7, 2);
    let pay = d(2024, 7, 5);
    let now = d(2024, 5, 7);
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let c = IborCoupon::resolve(
        idx.clone(),
        a,
        b,
        pay,
        Dc::Act365Fixed,
        None,
        Default::default(),
    )
    .unwrap();
    let h = IndexFixings::empty(&idx);
    let yc = FlatForwardCurve::new(now, 0.026);
    let disc = FlatForwardCurve::new(now, 0.031);
    let m = IndexMarket {
        as_of: now,
        history: &h,
        policy: Default::default(),
        forward: &yc,
        curve_clock: &Dc::Act365Fixed,
    };
    let fresh = |strikes| {
        DatedCapFloor::new(vec![DatedCapFloorlet {
            coupon: c.clone(),
            notional: 1e6,
            gearing: -1.25,
            spread: 0.003,
            strikes,
            timing: None,
        }])
        .unwrap()
    };
    let k = -0.02;
    let volref = d(2024, 5, 10);
    let dates = SwapValuationDates {
        settlement: now,
        npv_date: volref,
        include_settlement_payments: false,
    };
    let mut hits = vec![];
    let x = fresh(Strike::Collar { cap: k, floor: k })
        .price(
            &m,
            &disc,
            &Dc::Act360,
            dates,
            OptionletModel::Normal,
            volref,
            &Dc::Act360,
            |date, strike| {
                hits.push((date, strike));
                Ok(0.01 + 0.1 * strike)
            },
        )
        .unwrap();
    assert_eq!(hits, vec![(c.fixing_date(), (k - 0.003) / (-1.25)); 2]);
    let f = c.value(&m, 1., 1., 0.).unwrap().fixing;
    let df = (-0.031 * f64::from(pay - volref) / 360.).exp();
    let swaplet = 1e6 * c.accrual_fraction() * (-1.25 * f + 0.003 - k) * df;
    near(x.npv, swaplet, 1e-9);
    let lo = -0.025;
    let out = fresh(Strike::Collar { cap: k, floor: lo })
        .price(
            &m,
            &disc,
            &Dc::Act360,
            dates,
            OptionletModel::Normal,
            volref,
            &Dc::Act360,
            |date, strike| {
                assert_eq!(date, c.fixing_date());
                Ok(0.012 + strike * 0.3)
            },
        )
        .unwrap();
    let leg = |s: f64, cap: bool| {
        let effective = (s - 0.003) / (-1.25);
        OptionletModel::Normal
            .unit_price(
                f,
                effective,
                f64::from(c.fixing_date() - volref) / 360.,
                0.012 + effective * 0.3,
                !cap,
            )
            .unwrap()
    };
    near(
        out.npv,
        (leg(k, true) - leg(lo, false)) * 1.25e6 * c.accrual_fraction() * df,
        1e-9,
    );
}
#[test]
fn entitled_payments_require_observations_but_zero_time_never_requests_vol() {
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let a = d(2024, 5, 17);
    let b = d(2024, 7, 2);
    let p = d(2024, 7, 5);
    let c =
        IborCoupon::resolve(idx.clone(), a, b, p, Dc::Act360, None, Default::default()).unwrap();
    let row = DatedCapFloorlet {
        coupon: c.clone(),
        notional: 100.,
        gearing: 1.,
        spread: 0.,
        strikes: Strike::Cap(0.01),
        timing: None,
    };
    assert!(
        DatedCapFloor::new(vec![DatedCapFloorlet {
            gearing: 0.,
            ..row.clone()
        }])
        .is_err()
    );
    let trade = DatedCapFloor::new(vec![row.clone()]).unwrap();
    let h = IndexFixings::empty(&idx);
    let asof = c.fixing_date();
    let yc = FlatForwardCurve::new(asof, 0.026);
    let m = IndexMarket {
        as_of: asof,
        history: &h,
        policy: FixingPolicy {
            today: TodayFixing::Require,
            ..Default::default()
        },
        forward: &yc,
        curve_clock: &Dc::Act365Fixed,
    };
    let price = |t: &DatedCapFloor, dates, m: &IndexMarket<'_, FlatForwardCurve>| {
        t.price(
            m,
            &yc,
            &Dc::Act365Fixed,
            dates,
            OptionletModel::Normal,
            asof,
            &Dc::Act365Fixed,
            |_, _| panic!("unexpected vol query"),
        )
    };
    let dates = SwapValuationDates::at(p);
    assert_eq!(price(&trade, dates, &m).unwrap().npv, 0.);
    let include = SwapValuationDates {
        include_settlement_payments: true,
        ..dates
    };
    assert!(matches!(
        price(&trade, include, &m),
        Err(DatedCapFloorError::Coupon(_))
    ));
    let mixed = IndexMarket {
        policy: FixingPolicy::default(),
        ..m
    };
    assert!(price(&trade, include, &mixed).unwrap().npv > 0.);
    let ex = DatedCapFloor::new(vec![DatedCapFloorlet {
        coupon: c.with_ex_coupon_date(b).unwrap(),
        ..row.clone()
    }])
    .unwrap();
    assert_eq!(price(&ex, include, &m).unwrap().npv, 0.);
    // An unfixed arrears underlying needs its own variance, even if the payoff has a vol.
    let arr = IborCoupon::resolve(
        idx,
        a,
        b,
        p,
        Dc::Act360,
        None,
        ql_instruments::IborCouponConvention {
            in_arrears: true,
            ..Default::default()
        },
    )
    .unwrap();
    let option = |timing| {
        DatedCapFloor::new(vec![DatedCapFloorlet {
            coupon: arr.clone(),
            timing,
            ..row.clone()
        }])
        .unwrap()
    };
    assert!(matches!(
        price(&option(None), SwapValuationDates::at(asof), &mixed),
        Err(DatedCapFloorError::Coupon(_))
    ));
    let timed = option(Some(IborTiming {
        model: IborVarianceModel::Normal,
        total_variance: 0.0002,
        payment_correlation: None,
    }));
    assert!(matches!(
        timed.price(
            &mixed,
            &yc,
            &Dc::Act365Fixed,
            SwapValuationDates::at(asof),
            OptionletModel::Normal,
            asof,
            &Dc::Act365Fixed,
            |_, _| Err(OptionletError::InvalidInput)
        ),
        Err(DatedCapFloorError::Optionlet(_))
    ));
}

#[test]
fn dated_capfloor_price_rolls_back_tape_on_err() {
    use ql_ad::{Real, TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let a = d(2025, 3, 17);
    let b = d(2025, 9, 17);
    let p = d(2025, 9, 17);
    let c =
        IborCoupon::resolve(idx.clone(), a, b, p, Dc::Act360, None, Default::default()).unwrap();
    let (r_tv, k_tv) = TapeScope::with_active(|t| (t.input(0.03), t.input(0.02)));
    let trade = DatedCapFloor::new(vec![DatedCapFloorlet {
        coupon: c,
        notional: 1e6,
        gearing: TapeVar::from_f64(1.0),
        spread: TapeVar::from_f64(0.0),
        strikes: Strike::Cap(k_tv),
        timing: None,
    }])
    .unwrap();
    let asof = d(2024, 9, 17);
    let h = IndexFixings::empty(&idx);
    let yc = FlatForwardCurve::new(asof, r_tv);
    let m = IndexMarket {
        as_of: asof,
        history: &h,
        policy: FixingPolicy::default(),
        forward: &yc,
        curve_clock: &Dc::Act365Fixed,
    };
    let before = TapeScope::with_active(|t| t.len());
    let res = trade.price(
        &m,
        &yc,
        &Dc::Act365Fixed,
        SwapValuationDates::at(asof),
        OptionletModel::Normal,
        asof,
        &Dc::Act365Fixed,
        |_, _| Err(OptionletError::InvalidInput),
    );
    assert!(matches!(res, Err(DatedCapFloorError::Optionlet(_))));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}
