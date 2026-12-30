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
fn dated_cash_annuity_preserves_subnormal_tails_and_large_coupon_risk() {
    use ql_ad::{Dual2, Real};
    type D = Dual2<1>;
    let c = D::from_value;
    let today = d(2024, 5, 15);
    let start = d(2025, 5, 19);
    let end = d(2027, 5, 19);
    let clock = Dc::Act365Fixed;
    let index = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let curve = FlatForwardCurve::new(today, c(0.));
    let market = IndexMarket {
        as_of: today,
        history: &IndexFixings::empty(&index),
        forward: &curve,
        policy: Default::default(),
        curve_clock: &clock,
    };
    let coupon = IborCoupon::resolve(
        index,
        start,
        end,
        end.add_days(7),
        clock.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    assert_eq!(coupon.fixing_date(), d(2025, 5, 15));
    assert_eq!(coupon.accrual_fraction(), 2.);
    let normal = OptionletModel::Normal;
    let black = OptionletModel::ShiftedLognormal { shift: c(1.) };
    // Independent 110-digit Bachelier and Black PV, vega and volga per accrual year.
    let tail = [
        9.128344722912972e-52,
        1.4632702508383034e-48,
        2.3412324013412854e-45,
    ];
    let tail_black = [
        1.1149246229004963e-53,
        1.7872199799181684e-48,
        2.85955192318857e-43,
    ];
    let atm_normal = [3.989422804014327e305, 3.989422804014327e307, 0.];
    let atm_black = [
        3.989406181481645e305,
        3.989372936540949e307,
        -9.973432341352372e304,
    ];
    let atm = |cash| {
        let slope = cash / std::f64::consts::TAU.sqrt();
        [0.01 * slope, slope, 0.]
    };
    for (model, notional, gearing, strike, vol, rate_time, expected) in [
        (normal, 1e300, 1., 40., 1., 0., tail),
        (normal, 1e300, -1., 40., 1., 0., tail),
        (black, 1e300, 1., 0.4f64.exp_m1(), 0.01, 0., tail_black),
        (normal, 1e308, 1., 0., 0.01, 0., atm_normal),
        (black, 1e308, 1., 0., 0.01, 0., atm_black),
        (black, 1e308, 1., 0., 0., 0., [0., atm_normal[1], 0.]),
        // The intermediate product of gearing and discount is outside f64 range.
        (
            normal,
            1e300,
            1e-200,
            0.,
            0.01,
            450.,
            atm(1e100 * (-450_f64).exp()),
        ),
        (
            normal,
            1e-300,
            1e200,
            0.,
            0.01,
            -450.,
            atm(1e-100 * 450_f64.exp()),
        ),
    ] {
        let payment = f64::from(coupon.payment_date() - today) / 365.;
        let discount = FlatForwardCurve::new(today, c(rate_time / payment));
        let trade = DatedCapFloor::new(vec![DatedCapFloorlet {
            coupon: coupon.clone(),
            notional,
            gearing: c(gearing),
            spread: D::zero(),
            strikes: Strike::Cap(c(strike)),
            timing: None,
        }])
        .unwrap();
        let pv = trade
            .price(
                &market,
                &discount,
                &clock,
                SwapValuationDates::at(today),
                model,
                today,
                &clock,
                |_, _| Ok(D::variable(vol, 0)),
            )
            .unwrap()
            .npv;
        for (x, y) in [pv.val, pv.d1[0], pv.d2[0][0]].into_iter().zip(expected) {
            near(x / 2., y, 2e-12 * y.abs());
        }
    }
}

#[test]
fn common_coupon_strikes_preserve_parity_and_independent_smile_risk() {
    let c = Jet::from_value;
    let today = d(2024, 5, 15);
    let clock = Dc::Act365Fixed;
    let index = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let coupon = IborCoupon::resolve(
        index.clone(),
        d(2025, 5, 19),
        d(2026, 5, 19),
        d(2026, 5, 26),
        clock.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let projection = FlatForwardCurve::new(today, c(0.03));
    let discount = FlatForwardCurve::new(today, c(0.));
    let market = IndexMarket {
        as_of: today,
        history: &IndexFixings::empty(&index),
        forward: &projection,
        policy: Default::default(),
        curve_clock: &clock,
    };
    let f = coupon.value(&market, 1., c(1.), c(0.)).unwrap().fixing.val;
    let trade = |gearing, spread, strikes| {
        DatedCapFloor::new(vec![DatedCapFloorlet {
            coupon: coupon.clone(),
            notional: 1e20,
            gearing: c(gearing),
            spread: c(spread),
            strikes,
            timing: None,
        }])
        .unwrap()
    };
    let dates = SwapValuationDates::at(today);
    let normal = OptionletModel::Normal;
    let black = OptionletModel::ShiftedLognormal { shift: c(1.) };
    for (model, slope) in [
        (normal, 1.),
        (black, (1. + f) * (-0.005_f64.powi(2) / 2.).exp()),
    ] {
        for g in [1., -1.] {
            let k = c(1e-20);
            let collar = trade(g, -g * f, Strike::Collar { cap: k, floor: k });
            let mut lane = 0;
            let value = collar
                .price(
                    &market,
                    &discount,
                    &clock,
                    dates,
                    model,
                    today,
                    &clock,
                    |fixing, strike| {
                        assert_eq!(fixing, coupon.fixing_date());
                        assert_eq!(strike.val, f);
                        let vol = Jet::variable(0.01, lane);
                        lane += 1;
                        Ok(vol)
                    },
                )
                .unwrap()
                .npv;
            assert_eq!(lane, 2);
            assert_eq!(value.val, -1.);
            let vega = 1e20 * slope / std::f64::consts::TAU.sqrt();
            near(value.d[0] / vega, 1., 1e-13);
            near(value.d[1] / vega, -1., 1e-13);
        }
    }
    // At expiry a common coupon spread and strike cancel before rounding.
    let cap = trade(1., 1e15, Strike::Cap(c(1e15)));
    let fixed = cap
        .price(
            &market,
            &discount,
            &clock,
            dates,
            normal,
            coupon.fixing_date(),
            &clock,
            |_, _| panic!("unexpected zero-time volatility request"),
        )
        .unwrap()
        .npv;
    assert_eq!(fixed.val, 1e20 * f);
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

fn flat_collars<T: ql_ad::Real>(
    gearing: f64,
    legs: &[(f64, T)],
    model: OptionletModel<T>,
    volatility: Option<T>,
) -> DatedCapFloorValue<T> {
    let k = T::zero();
    flat_option(
        gearing,
        legs,
        Strike::Collar { cap: k, floor: k },
        model,
        volatility,
    )
}

fn flat_option<T: ql_ad::Real>(
    gearing: f64,
    legs: &[(f64, T)],
    strikes: Strike<T>,
    model: OptionletModel<T>,
    volatility: Option<T>,
) -> DatedCapFloorValue<T> {
    let today = d(2024, 5, 15);
    let dc = Dc::Act365Fixed;
    let index = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let coupon = IborCoupon::resolve(
        index.clone(),
        d(2025, 5, 19),
        d(2026, 5, 19),
        d(2026, 5, 26),
        dc.clone(),
        None,
        Default::default(),
    )
    .unwrap();
    let flat = FlatForwardCurve::new(today, T::zero());
    let market = IndexMarket {
        as_of: today,
        history: &IndexFixings::empty(&index),
        forward: &flat,
        policy: Default::default(),
        curve_clock: &dc,
    };
    let trade = DatedCapFloor::new(
        legs.iter()
            .map(|&(notional, spread)| DatedCapFloorlet {
                coupon: coupon.clone(),
                notional,
                gearing: T::from_f64(gearing),
                spread,
                strikes,
                timing: None,
            })
            .collect(),
    )
    .unwrap();
    let mut calls = 0;
    let result = trade
        .price(
            &market,
            &flat,
            &dc,
            SwapValuationDates::at(today),
            model,
            if volatility.is_some() {
                today
            } else {
                coupon.fixing_date()
            },
            &dc,
            |_, _| {
                calls += 1;
                Ok(volatility.unwrap())
            },
        )
        .unwrap();
    assert_eq!(
        calls,
        if volatility.is_some() {
            let sides = if matches!(strikes, Strike::Collar { .. }) {
                2
            } else {
                1
            };
            sides * legs.len()
        } else {
            0
        }
    );
    result
}

#[test]
fn subnormal_index_gap_keeps_single_option_cash_and_delta() {
    use ql_ad::Real;
    let c = Dual::<1>::from_value;
    let x = Dual::<1>::variable(1., 0);
    for g in [-1e50_f64, 1e50] {
        for sigma in [0., f64::from_bits(2)] {
            // In cash units the spread is one. At unit displacement the
            // Black correction to the Gaussian limit is below one ulp.
            let width = sigma * g.abs() * 1e280;
            let z = 1. / width;
            let delta = z.norm_cdf();
            let price = delta + width * z.norm_pdf();
            for model in [
                OptionletModel::Normal,
                OptionletModel::ShiftedLognormal { shift: c(1.) },
            ] {
                for (st, s) in [(Strike::Cap(c(0.)), 1.), (Strike::Floor(c(0.)), -1.)] {
                    let cash = [(1e280, x * (s * 1e-280))];
                    let v = flat_option(g, &cash, st, model, Some(c(sigma))).npv;
                    near(v.val, price, price * 2e-14);
                    near(v.d[0], delta, 2e-14);
                }
            }
        }
    }
}

#[test]
fn same_strike_collar_is_linear_at_the_deterministic_kink() {
    type J = ql_ad::Dual2<1>;
    let c = J::from_value;
    let x = J::variable(0., 0);
    for model in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift: c(0.1) },
    ] {
        for g in [-1., 1.] {
            for vol in [None, Some(c(0.)), Some(c(1e-20)), Some(c(0.01))] {
                let v = flat_collars(g, &[(100., x + x * x)], model, vol);
                assert_eq!(v.npv.into_parts(), (0., [100.], [[200.]]));
            }
        }
    }
}

#[test]
fn signed_collar_payments_preserve_the_intervening_cash_and_risk() {
    type J = ql_ad::Dual2<1>;
    let x = J::variable(1., 0);
    let all = [(1e18, x * x), (1., x * x), (1e18, -x * x)];
    let v = flat_collars(1., &all, OptionletModel::Normal, None);
    assert_eq!(v.optionlets[0].npv.val, 1e18);
    assert_eq!(v.optionlets[2].npv.val, -1e18);
    assert_eq!(v.npv.into_parts(), (1., [2.], [[2.]]));

    // Same-sign payments can still have offsetting deltas and gammas.
    let positive = [all[0], all[1], (1e18, J::from_value(2.) - x * x)];
    let v = flat_collars(1., &positive, OptionletModel::Normal, None);
    assert_eq!(v.npv.into_parts(), (2e18, [2.], [[2.]]));
}

#[test]
fn live_collar_nets_the_coupon_before_dividing_by_a_large_gearing() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    let x = Dual2::<1>::variable(1., 0);
    for g in [-1e50, 1e50] {
        let cash = [(1e280, x * x * 1e-280)];
        for vol in [None, Some(0.), Some(0.01)] {
            let v = flat_collars(g, &cash, OptionletModel::Normal, vol.map(Dual2::from_value)).npv;
            for (p, want) in [v.val, v.d1[0], v.d2[0][0]].into_iter().zip([1., 2., 2.]) {
                near(p, want, 5e-16);
            }
        }
        let guard = TapeScope::guard_with_hessian();
        let spread = TapeScope::with_active(|t| t.input(1.));
        let v = flat_collars(
            g,
            &[(1e280, spread * spread * 1e-280)],
            OptionletModel::Normal,
            Some(TapeVar::from_f64(0.01)),
        )
        .npv;
        let (_, grad, hess) = guard.stop().unwrap().value_grad_and_hessian(&v, &[spread]);
        near(grad[0], 2., 5e-16);
        near(hess[0][0], 2., 5e-16);
    }
}
