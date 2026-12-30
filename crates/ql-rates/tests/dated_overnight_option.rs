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

#[test]
fn initial_observation_on_vol_reference_date_has_zero_elapsed_time() {
    let today = d(7, 1);
    let curve = FlatForwardCurve::new(today, 0.);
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
        1.,
        1.,
        0.,
        Strike::Cap(0.),
        Naked,
    )
    .unwrap();
    let clock = Dc::Act360IncludeLast;
    let vol = OvernightOptionVol {
        model: OptionletModel::Normal,
        input: Instantaneous,
        reference_date: today,
        clock: &clock,
    };
    let cash = op.cash(&market, vol, |_, _| Ok(0.01)).unwrap();
    let horizon = clock.year_fraction(today, d(7, 11), None, None) / 3.;
    near(
        cash.rate,
        0.01 * (horizon / std::f64::consts::TAU).sqrt(),
        1e-16,
    );
}

#[test]
fn covered_live_options_preserve_tiny_binding_strikes_and_signed_risk() {
    let idx = Arc::new(RateIndex::sofr());
    let today = d(6, 21);
    type J = Dual<2>;
    let curve = FlatForwardCurve::new(today, J::variable(0.04, 0));
    let m = IndexMarket {
        as_of: today,
        history: &IndexFixings::empty(&idx),
        policy: Default::default(),
        forward: &curve,
        curve_clock: &Dc::Act365Fixed,
    };
    let vol = OvernightOptionVol {
        model: OptionletModel::Normal,
        input: Effective,
        reference_date: today,
        clock: &Dc::Act365Fixed,
    };
    let c = coupon(&idx, Default::default());
    let zero = J::from_value(0.);
    for sign in [1., -1.] {
        let k = J::variable(sign * 1e-19, 1);
        let (one, collar) = if sign > 0. {
            (
                Strike::Cap(k),
                Strike::Collar {
                    floor: zero,
                    cap: k,
                },
            )
        } else {
            (
                Strike::Floor(k),
                Strike::Collar {
                    floor: k,
                    cap: zero,
                },
            )
        };
        for strikes in [one, collar] {
            let option = DatedOvernightOption::new(
                c.clone(),
                1e18,
                J::from_value(sign),
                zero,
                strikes,
                Covered,
            )
            .unwrap();
            let v = option
                .cash(&m, vol, |_, _| Ok(J::from_value(1e-8)))
                .unwrap();
            assert_eq!(v.rate.into_parts(), k.into_parts());
            near(v.amount.val, sign * 0.1 * c.accrual_fraction(), 1e-18);
        }
    }
    let tiny = J::from_value(f64::from_bits(1));
    let fixed = DatedOvernightOption::new(
        c.clone(),
        1e300,
        J::from_value(1.),
        zero,
        Strike::Collar {
            floor: tiny,
            cap: tiny,
        },
        Covered,
    )
    .unwrap();
    let v = fixed.cash(&m, vol, |_, _| panic!("constant")).unwrap();
    assert!(v.amount.val > 0.);
}

#[test]
fn common_outside_spread_and_strike_cancel_before_intrinsic_and_live_pricing() {
    let idx = Arc::new(RateIndex::sofr());
    let today = d(6, 21);
    type J = Dual<2>;
    let curve = FlatForwardCurve::new(today, J::variable(0.04, 0));
    let m = IndexMarket {
        as_of: today,
        history: &IndexFixings::empty(&idx),
        policy: Default::default(),
        forward: &curve,
        curve_clock: &Dc::Act365Fixed,
    };
    let c = coupon(&idx, Default::default());
    let k = J::from_value(1e15);
    let spread = J::variable(k.val, 1);
    for (gear, strike) in [(1., Strike::Cap(k)), (-1., Strike::Floor(k))] {
        let plain = c
            .value(&m, 1., J::from_value(gear), J::from_value(0.))
            .unwrap()
            .rate;
        for date in [today, d(7, 31)] {
            let vol = OvernightOptionVol {
                model: OptionletModel::Normal,
                input: Effective,
                reference_date: date,
                clock: &Dc::Act365Fixed,
            };
            let price = |position| {
                DatedOvernightOption::new(
                    c.clone(),
                    1.,
                    J::from_value(gear),
                    spread,
                    strike,
                    position,
                )
                .unwrap()
                .cash(&m, vol, |_, _| Ok(J::from_value(1e-8)))
                .unwrap()
                .rate
            };
            assert_eq!(
                price(Naked).into_parts(),
                ((plain + (spread - k)) * gear).into_parts()
            );
            assert_eq!(price(Covered).into_parts(), k.into_parts());
        }
    }
}

fn single_reset(idx: &Arc<RateIndex>) -> OvernightCoupon {
    OvernightCoupon::resolve(
        idx.clone(),
        d(7, 1),
        d(7, 2),
        d(7, 2),
        Dc::Act360,
        Default::default(),
    )
    .unwrap()
}

#[test]
fn same_covered_bound_is_known_even_when_the_strike_has_risk() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let guard = TapeScope::guard_with_hessian();
    let (a, b) = TapeScope::with_active(|g| (g.input(0.02), g.input(0.02)));
    let idx = Arc::new(RateIndex::sofr());
    let today = d(7, 2);
    let curve = FlatForwardCurve::new(today, TapeVar::zero());
    let m = IndexMarket {
        as_of: today,
        policy: Default::default(),
        history: &IndexFixings::empty(&idx),
        forward: &curve,
        curve_clock: &Dc::Act365Fixed,
    };
    let price = |cap, position| {
        DatedOvernightOption::new(
            coupon(&idx, Default::default()),
            360.,
            TapeVar::one(),
            TapeVar::zero(),
            Strike::Collar { floor: a, cap },
            position,
        )
        .unwrap()
        .cash(
            &m,
            OvernightOptionVol {
                model: OptionletModel::Normal,
                input: Effective,
                reference_date: today,
                clock: &Dc::Act360,
            },
            |_, _| panic!("No volatility quote is needed"),
        )
    };
    let before = TapeScope::with_active(|t| t.len());
    // Distinct live bounds and a naked option still need the July 1 fixing.
    assert!(matches!(
        price(b, Covered),
        Err(ql_rates::OvernightOptionError::Coupon(_))
    ));
    assert!(matches!(
        price(a, Naked),
        Err(ql_rates::OvernightOptionError::Coupon(_))
    ));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    let value = price(a, Covered).unwrap();
    assert!(value.all_known && value.underlying_rate.is_none());
    let (_, g, _) = guard
        .stop()
        .unwrap()
        .value_grad_and_hessian(&value.amount, &[a, b]);
    assert_eq!(g, [11., 0.]);
}

#[test]
fn common_overnight_strike_nets_through_expiry_and_zero_volatility() {
    use ql_ad::{Dual2, Real};
    type J = Dual2<4>;
    let idx = Arc::new(RateIndex::sofr());
    let k = J::variable(0., 0);
    let spread = J::variable(0., 1);
    for days in [365, 0] {
        let today = d(7, 1).add_days(-days);
        let curve = FlatForwardCurve::new(today, J::zero());
        let market = IndexMarket {
            as_of: today,
            policy: Default::default(),
            history: &IndexFixings::empty(&idx),
            forward: &curve,
            curve_clock: &Dc::Act365Fixed,
        };
        for gear in [1., -1.] {
            for sigma in [0., 0.01] {
                for position in [Naked, Covered] {
                    let mut n = 0;
                    let v = DatedOvernightOption::new(
                        single_reset(&idx),
                        360.,
                        J::from_value(gear),
                        spread,
                        Strike::Collar { cap: k, floor: k },
                        position,
                    )
                    .unwrap()
                    .cash(
                        &market,
                        OvernightOptionVol {
                            model: OptionletModel::Normal,
                            input: Effective,
                            reference_date: today,
                            clock: &Dc::Act365Fixed,
                        },
                        |_, _| {
                            n += 1;
                            Ok(J::variable(sigma, n + 1))
                        },
                    )
                    .unwrap();
                    let known = position == Covered;
                    assert_eq!(v.underlying_rate.is_none(), known);
                    assert_eq!(v.all_known, known);
                    let live = days > 0 && !known;
                    assert_eq!(n, if live { 2 } else { 0 });
                    let vega = if live { 0_f64.norm_pdf() } else { 0. };
                    for (g, want) in
                        v.amount
                            .d1
                            .into_iter()
                            .zip([1., if known { 0. } else { -1. }, vega, -vega])
                    {
                        near(g, want, 2e-15);
                    }
                }
            }
        }
    }
}

#[test]
fn forward_struck_cap_and_equal_strike_naked_collar_keep_a_sub_ulp_spread() {
    let today = d(6, 21);
    let idx = Arc::new(RateIndex::sofr());
    let c = single_reset(&idx);
    let m = IndexMarket {
        as_of: today,
        policy: Default::default(),
        history: &IndexFixings::empty(&idx),
        forward: &FlatForwardCurve::new(today, 0.04),
        curve_clock: &Dc::Act365Fixed,
    };
    let forward = c.value(&m, 1., 1., 0.).unwrap().effective_index_rate;
    let vol = OvernightOptionVol {
        model: OptionletModel::Normal,
        input: Effective,
        reference_date: today,
        clock: &Dc::Act365Fixed,
    };
    for g in [1., -1.] {
        let k = g * forward;
        let option =
            |strike| DatedOvernightOption::new(c.clone(), 1e18, g, 1e-18, strike, Naked).unwrap();
        let cap = option(Strike::Cap(k));
        for date in [today, d(7, 1)] {
            let v = cap
                .cash(
                    &m,
                    OvernightOptionVol {
                        reference_date: date,
                        ..vol
                    },
                    |_, _| Ok(0.),
                )
                .unwrap();
            near(v.amount, 1. / 360., 1e-18);
        }
        let collared = option(Strike::Collar { floor: k, cap: k });
        let v = collared.cash(&m, vol, |_, _| Ok(0.03)).unwrap();
        near(v.amount, -1. / 360., 1e-18);
    }
}

#[test]
fn narrow_overnight_collar_retains_both_strikes_and_smile_risk() {
    use ql_ad::{Dual2, Real};
    type J = Dual2<5>;
    let today = Date::from_ymd(2023, 7, 7).unwrap();
    let idx = Arc::new(RateIndex::sofr());
    let c = single_reset(&idx);
    let m = IndexMarket {
        as_of: today,
        policy: Default::default(),
        history: &IndexFixings::empty(&idx),
        forward: &FlatForwardCurve::new(today, J::from_value(0.)),
        curve_clock: &Dc::Act365Fixed,
    };
    // One year to fixing on ACT/360. To first order in the collar width,
    // the capped rate equals that width times the probability of exceeding zero.
    let width = 1e-19;
    for (model, level, sigma, adj) in [
        (OptionletModel::Normal, 1., 0.02, 0.),
        (
            OptionletModel::ShiftedLognormal {
                shift: J::from_value(0.04),
            },
            0.04,
            0.25,
            0.125,
        ),
    ] {
        for g in [2f64, -2.] {
            let vol = OvernightOptionVol {
                model,
                input: Effective,
                reference_date: today,
                clock: &Dc::Act360,
            };
            let strike = Strike::Collar {
                floor: J::variable(0., 1),
                cap: J::variable(width, 2),
            };
            let op = DatedOvernightOption::new(
                c.clone(),
                360.,
                J::from_value(g),
                J::variable(0., 0),
                strike,
                Covered,
            )
            .unwrap();
            let mut lane = 3;
            let rate = op
                .cash(&m, vol, |_, _| {
                    let v = J::variable(sigma, lane);
                    lane += 1;
                    Ok(v)
                })
                .unwrap()
                .rate;
            assert_eq!(lane, 5);
            let above = (-g.signum() * adj).norm_cdf();
            let vega = level * g.abs() * adj.norm_pdf();
            near(rate.val / width, above, 5e-16);
            near(
                rate.d1[0] / width,
                adj.norm_pdf() / (sigma * g.abs() * level),
                1e-13,
            );
            near(rate.d1[1], 1. - above, 5e-16);
            near(rate.d1[2], above, 5e-16);
            near(rate.d1[3], vega, 5e-16);
            near(rate.d1[4], -vega, 5e-16);
            near(rate.d2[1][2], 0., 1e-13);
            near(rate.d2[3][4], 0., 1e-13);
        }
    }
}

#[test]
fn extreme_tail_is_scaled_before_rounding_the_option_premium() {
    let today = d(6, 21);
    let idx = Arc::new(RateIndex::sofr());
    let c = single_reset(&idx);
    let m = IndexMarket {
        as_of: today,
        policy: Default::default(),
        history: &IndexFixings::empty(&idx),
        forward: &FlatForwardCurve::new(today, 0.),
        curve_clock: &Dc::Act365Fixed,
    };
    let vol = OvernightOptionVol {
        model: OptionletModel::Normal,
        input: Effective,
        reference_date: today,
        clock: &Dc::Act365Fixed,
    };
    let cap = DatedOvernightOption::new(c.clone(), 360e280, -1e50, 1e-280, Strike::Cap(0.), Naked)
        .unwrap();
    let v = cap
        .cash(&m, vol, |_, k| {
            assert_eq!(k, 0.);
            Ok(0.)
        })
        .unwrap();
    assert_eq!(v.amount, 1.);
    // s[phi(40)-40 Phi(-40)] = 9.128344722912972e-354 at s=0.01.
    for (gearing, notional, expected) in [
        (1., 1e100, 2.53565131192027e-256),
        (-1e200, 1., 2.53565131192027e-156),
    ] {
        let trade = DatedOvernightOption::new(
            c.clone(),
            notional,
            gearing,
            0.,
            Strike::Cap(gearing.abs() * 0.4),
            Naked,
        )
        .unwrap();
        let mut calls = 0;
        let value = trade
            .cash(&m, vol, |_, _| {
                calls += 1;
                Ok(0.01 / (10f64 / 365.).sqrt())
            })
            .unwrap();
        assert_eq!(calls, 1);
        near(value.amount / expected, 1., 1e-12);
    }
}
