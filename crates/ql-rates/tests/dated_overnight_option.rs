mod common;

use common::near;
use ql_ad::Dual;
use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, TodayFixing};
use ql_instruments::{IndexMarket, OvernightConvention, OvernightCoupon, SwapValuationDates};
use ql_rates::{
    DatedCapFloorStrike as Strike, DatedOvernightOption, OptionletModel,
    OvernightOptionPosition::{Covered, Naked},
    OvernightOptionVol,
    OvernightVolInput::{Effective, Instantaneous},
};
use ql_time::{Date, DayCounter as Dc};
use std::sync::Arc;
fn d(m: u8, k: u8) -> Date {
    Date::from_ymd(2024, m, k).unwrap()
}
fn coupon(i: &Arc<RateIndex>, conv: OvernightConvention) -> OvernightCoupon {
    OvernightCoupon::resolve(i.clone(), d(7, 1), d(7, 12), d(7, 15), Dc::Act360, conv).unwrap()
}
#[test]
fn failed_vol_lookup_and_discounting_discard_their_tape_nodes() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_rates::{OptionletError, OvernightOptionError};
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(0.045));
    let today = d(6, 21);
    let curve = FlatForwardCurve::new(today, rate);
    let idx = Arc::new(RateIndex::sofr());
    let market = IndexMarket {
        as_of: today,
        policy: Default::default(),
        history: &IndexFixings::empty(&idx),
        forward: &curve,
        curve_clock: &Dc::Act360,
    };
    let op = DatedOvernightOption::new(
        coupon(&idx, Default::default()),
        1e6,
        TapeVar::one(),
        TapeVar::zero(),
        Strike::Cap(TapeVar::from_f64(0.045)),
        Naked,
    )
    .unwrap();
    let vol = OvernightOptionVol {
        model: OptionletModel::Normal,
        input: Effective,
        reference_date: today,
        clock: &Dc::Act365Fixed,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        op.cash(&market, vol, |_, _| Err(OptionletError::Numerical)),
        Err(OvernightOptionError::Optionlet(OptionletError::Numerical)),
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let price = |clock: &Dc| {
        op.price(
            &market,
            &curve,
            clock,
            SwapValuationDates::at(today),
            vol,
            |_, _| Ok(TapeVar::from_f64(0.012)),
        )
    };
    assert!(matches!(
        price(&Dc::Act365FixedCanadian),
        Err(OvernightOptionError::Discount(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(TapeScope::gradient_from(price(&Dc::Act365Fixed).unwrap().npv).gradient(rate) > 0.);
}

#[test]
fn term_smile_date_and_independent_forward_vega_and_discount_risk() {
    let idx = Arc::new(RateIndex::sofr());
    let c = coupon(&idx, Default::default());
    let e = d(6, 21);
    let h = IndexFixings::empty(&idx);
    let make = |r| FlatForwardCurve::new(e, r);
    let f = make(Dual::<3>::variable(0.045, 0));
    let disc = make(Dual::variable(0.024, 2));
    let market = IndexMarket {
        as_of: e,
        policy: Default::default(),
        history: &h,
        forward: &f,
        curve_clock: &Dc::Act360,
    };
    for (input, expected, vega, query) in [
        (
            Instantaneous,
            51.74900947861809,
            2604.1638061181966,
            d(7, 1),
        ),
        (Effective, 58.86455004130722, 3265.822970457079, d(7, 11)),
    ] {
        let op = DatedOvernightOption::new(
            c.clone(),
            1e6,
            Dual::from_value(1.2),
            Dual::from_value(0.002),
            Strike::Cap(Dual::from_value(0.055)),
            Naked,
        )
        .unwrap();
        let q = op
            .price(
                &market,
                &disc,
                &Dc::Act365Fixed,
                SwapValuationDates::at(e),
                OvernightOptionVol {
                    model: OptionletModel::Normal,
                    input,
                    reference_date: e,
                    clock: &Dc::Act365Fixed,
                },
                |date, k| {
                    assert_eq!(date, query);
                    near(k.val, (0.055 - 0.002) / 1.2, 1e-15);
                    Ok(Dual::variable(0.012, 1))
                },
            )
            .unwrap();
        let cash = q.cash.unwrap();
        assert!(!cash.all_known);
        near(cash.amount.val, expected, 3e-9);
        near(cash.amount.d[1], vega, 2e-8);
        let dt = f64::from(d(7, 15) - e) / 365.;
        near(q.npv.d[2], -dt * q.npv.val, 1e-12);
        let bump = |r| {
            let f = FlatForwardCurve::new(e, r);
            let m = IndexMarket {
                as_of: e,
                policy: Default::default(),
                history: &h,
                forward: &f,
                curve_clock: &Dc::Act360,
            };
            DatedOvernightOption::new(c.clone(), 1e6, 1.2, 0.002, Strike::Cap(0.055), Naked)
                .unwrap()
                .cash(
                    &m,
                    OvernightOptionVol {
                        model: OptionletModel::Normal,
                        input,
                        reference_date: e,
                        clock: &Dc::Act365Fixed,
                    },
                    |_, _| Ok(0.012),
                )
                .unwrap()
                .amount
        };
        near(
            cash.amount.d[0],
            (bump(0.0450001) - bump(0.0449999)) / 2e-7,
            0.0003,
        );
    }
}

#[test]
fn net_strikes_reverse_negative_gearing_and_freeze_only_the_daily_spread() {
    let idx = Arc::new(RateIndex::sofr());
    let e = d(7, 8);
    let h = IndexFixings::try_new(
        &idx,
        vec![
            (d(7, 1), 0.01),
            (d(7, 2), 0.09),
            (d(7, 3), 0.01),
            (d(7, 5), 0.09),
        ],
    )
    .unwrap();
    let f = FlatForwardCurve::new(e, 0.045);
    let m = IndexMarket {
        as_of: e,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &Dc::Act360,
    };
    for (g, daily) in [(-1.2, false), (1.0, true)] {
        let c = coupon(
            &idx,
            OvernightConvention {
                daily_spread: daily,
                ..Default::default()
            },
        );
        let spread = 0.003;
        let plain = c.value(&m, 1., g, spread).unwrap();
        let k = plain.rate;
        let price = |strikes, pos| {
            DatedOvernightOption::new(c.clone(), 1., g, spread, strikes, pos)
                .unwrap()
                .cash(
                    &m,
                    OvernightOptionVol {
                        model: OptionletModel::ShiftedLognormal { shift: 0.02 },
                        input: Instantaneous,
                        reference_date: e,
                        clock: &Dc::Act365Fixed,
                    },
                    |dt, eff| {
                        assert_eq!(dt, d(7, 9));
                        if let Strike::Cap(cap) = strikes {
                            near(eff, (cap - plain.effective_spread) / g, 1e-15);
                        }
                        Ok(0.3)
                    },
                )
                .unwrap()
                .rate
        };
        let high = k + 0.0002;
        let low = k - 0.0007;
        let cap = price(Strike::Cap(high), Naked);
        let put = price(Strike::Floor(low), Naked);
        near(
            price(
                Strike::Collar {
                    cap: high,
                    floor: low,
                },
                Covered,
            ),
            plain.rate + put - cap,
            1e-15,
        );
        near(
            price(
                Strike::Collar {
                    cap: high,
                    floor: low,
                },
                Naked,
            ),
            put - cap,
            1e-15,
        );
        near(price(Strike::Cap(low), Naked) - put, k - low, 1e-15);
        let time = (3. / 365.) * (3. / 10.) * (3. / 10.) / 3.;
        let correct = OptionletModel::ShiftedLognormal { shift: 0.02 }
            .unit_price(
                plain.effective_index_rate,
                (high - plain.effective_spread) / g,
                time,
                0.3,
                g > 0.,
            )
            .unwrap()
            * g.abs();
        near(correct, cap, 1e-15);
    }
}

#[test]
fn known_or_unpublished_lockout_and_payment_entitlement_are_distinct() {
    let idx = Arc::new(RateIndex::sofr());
    let e = d(7, 9);
    let pay = d(7, 15);
    let c = coupon(
        &idx,
        OvernightConvention {
            lockout_days: 2,
            ..Default::default()
        },
    );
    let dates: Vec<_> = c
        .resets()
        .iter()
        .map(|r| r.observation.fixing_date)
        .collect();
    assert_eq!(dates[dates.len() - 3..], [e; 3]);
    let h = IndexFixings::try_new(
        &idx,
        vec![
            (d(7, 1), 0.01),
            (d(7, 2), 0.09),
            (d(7, 3), 0.01),
            (d(7, 5), 0.09),
            (d(7, 8), 0.01),
            (e, 0.20),
        ],
    )
    .unwrap();
    let f = FlatForwardCurve::new(e, 0.045);
    let opt =
        DatedOvernightOption::new(c.clone(), 1e6, 1., 0., Strike::Cap(-0.03), Covered).unwrap();
    let vol = OvernightOptionVol {
        model: OptionletModel::ShiftedLognormal { shift: 0. },
        input: Effective,
        reference_date: e,
        clock: &Dc::Act365Fixed,
    };
    let no_vol = |_, _| panic!("known or zero remaining time");
    for p in [TodayFixing::UseIfKnown, TodayFixing::Forecast] {
        let m = IndexMarket {
            as_of: e,
            history: &h,
            policy: FixingPolicy {
                today: p,
                ..Default::default()
            },
            forward: &f,
            curve_clock: &Dc::Act360,
        };
        let x = opt.cash(&m, vol, no_vol).unwrap();
        assert_eq!(x.all_known, p == TodayFixing::UseIfKnown);
        assert_eq!(x.rate, -0.03);
        assert!(x.underlying_rate.unwrap() > 0.);
    }
    let missing = IndexFixings::empty(&idx);
    let m = IndexMarket {
        as_of: pay,
        history: &missing,
        policy: Default::default(),
        forward: &f,
        curve_clock: &Dc::Act360,
    };
    let dates = SwapValuationDates::at(pay);
    assert!(
        opt.price(&m, &f, &Dc::Act360, dates, vol, no_vol)
            .unwrap()
            .cash
            .is_none()
    );
    let inc = SwapValuationDates {
        include_settlement_payments: true,
        ..dates
    };
    assert!(opt.price(&m, &f, &Dc::Act360, inc, vol, no_vol).is_err());
    let ex = DatedOvernightOption::new(
        c.with_ex_coupon_date(e).unwrap(),
        1e6,
        1.,
        0.,
        Strike::Cap(-0.03),
        Covered,
    )
    .unwrap();
    assert!(
        ex.price(&m, &f, &Dc::Act360, inc, vol, no_vol)
            .unwrap()
            .cash
            .is_none()
    );
}

#[test]
fn single_fixing_volatility_clock_and_checked_bounds() {
    let idx = Arc::new(RateIndex::sofr());
    let fixing = d(7, 1);
    let c = OvernightCoupon::resolve(
        idx.clone(),
        fixing,
        d(7, 2),
        d(7, 2),
        Dc::Act360,
        Default::default(),
    )
    .unwrap();
    assert!(
        DatedOvernightOption::new(
            c.clone(),
            1.,
            1.,
            0.,
            Strike::Collar {
                cap: 0.03,
                floor: 0.04
            },
            Covered
        )
        .is_err()
    );
    let op = DatedOvernightOption::new(c, 100., 1., 0., Strike::Cap(0.04), Naked).unwrap();
    let e = d(6, 21);
    let h = IndexFixings::empty(&idx);
    let f = FlatForwardCurve::new(e, 0.045);
    let market = IndexMarket {
        as_of: e,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &Dc::Act360,
    };
    let spec = OvernightOptionVol {
        model: OptionletModel::Normal,
        input: Instantaneous,
        reference_date: e,
        clock: &Dc::Act365Fixed,
    };
    let x = op
        .cash(&market, spec, |date, _| {
            assert_eq!(date, fixing);
            Ok(0.012)
        })
        .unwrap();
    let y = op
        .cash(
            &market,
            OvernightOptionVol {
                input: Effective,
                ..spec
            },
            |_, _| Ok(0.012),
        )
        .unwrap();
    assert_eq!(x, y);
    let frozen = op
        .cash(
            &market,
            OvernightOptionVol {
                reference_date: fixing,
                ..spec
            },
            |_, _| panic!(),
        )
        .unwrap();
    assert!(!frozen.all_known);
    assert!(x.rate > frozen.rate);
}
