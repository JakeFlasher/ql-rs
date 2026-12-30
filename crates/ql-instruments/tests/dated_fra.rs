use ql_ad::Dual;
use ql_curves::{
    DiscountCurve, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SingleCurveHelper,
    bootstrap_piecewise_curve_helpers,
};
use ql_instruments::{DatedFra, DatedFraRateHelper, FraForecast as Mode, FraSide, IndexMarket};
use ql_time::{Date, DayCounter as Dc, Period};
use std::sync::Arc;

fn d(month: u8, day: u8) -> Date {
    Date::from_ymd(2024, month, day).unwrap()
}
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x} != {y}");
}

#[test]
fn par_and_indexed_same_maturity_diverge_only_when_fixing_is_known() {
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let value = d(6, 17);
    let indexed = DatedFra::indexed(idx.clone(), value).unwrap();
    let par = DatedFra::par(idx.clone(), value, d(9, 17)).unwrap();
    let stub = DatedFra::par(idx.clone(), value, d(8, 24)).unwrap();
    assert_eq!(stub.maturity_date(), d(8, 26));
    assert_eq!(indexed.fixing_date(), d(6, 13));
    let today = d(6, 14);
    let history = IndexFixings::try_new(&idx, vec![(d(6, 13), 0.021)]).unwrap();
    let f = FlatForwardCurve::new(today, Dual::<2>::variable(0.047, 0));
    let disc = FlatForwardCurve::new(today, Dual::<2>::variable(0.024, 1));
    let m = IndexMarket {
        as_of: today,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &f,
        curve_clock: &Dc::Act365Fixed,
    };
    for (fra, expected) in [(&indexed, -2795.553839645907), (&par, 3694.481399783704)] {
        let long = fra
            .npv(
                FraSide::Long,
                1e6,
                Dual::from_value(0.032),
                &m,
                &disc,
                &Dc::Act365Fixed,
                false,
            )
            .unwrap();
        let short = fra
            .npv(
                FraSide::Short,
                1e6,
                Dual::from_value(0.032),
                &m,
                &disc,
                &Dc::Act365Fixed,
                false,
            )
            .unwrap();
        near(long.val, expected, 3e-9);
        assert_eq!(short.into_parts(), (-long).into_parts());
        near(long.d[1], -long.val * (3. / 365.), 1e-9);
        if fra == &indexed {
            assert_eq!(long.d[0], 0.);
        } else {
            let pv = |r| {
                let f = FlatForwardCurve::new(today, r);
                let disc = FlatForwardCurve::new(today, 0.024);
                let m = IndexMarket {
                    as_of: today,
                    history: &history,
                    policy: FixingPolicy::default(),
                    forward: &f,
                    curve_clock: &Dc::Act365Fixed,
                };
                fra.npv(
                    FraSide::Long,
                    1e6,
                    0.032,
                    &m,
                    &disc,
                    &Dc::Act365Fixed,
                    false,
                )
                .unwrap()
            };
            let h = 1e-6;
            near(
                long.d[0],
                (pv(0.047 + h) - pv(0.047 - h)) / (2. * h),
                0.0002,
            );
        }
    }
    let h = IndexFixings::empty(&idx);
    let missing = IndexMarket { history: &h, ..m };
    assert!(indexed.forward_rate(&missing).is_err());
    assert!(par.forward_rate(&missing).is_ok());
}

#[test]
fn settlement_eligibility_and_accrual_pole() {
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let value = d(6, 17);
    let fra = DatedFra::indexed(idx.clone(), value).unwrap();
    let f = FlatForwardCurve::new(value, 0.04);
    let empty = IndexFixings::empty(&idx);
    let hist = IndexFixings::try_new(&idx, vec![(fra.fixing_date(), 0.021)]).unwrap();
    let m = IndexMarket {
        as_of: value,
        history: &empty,
        policy: Default::default(),
        forward: &f,
        curve_clock: &Dc::Act365Fixed,
    };
    assert_eq!(
        fra.npv(FraSide::Long, 1e6, 0.032, &m, &f, &Dc::Act365Fixed, false)
            .unwrap(),
        0.
    );
    assert!(
        fra.npv(FraSide::Long, 1e6, 0.032, &m, &f, &Dc::Act365Fixed, true)
            .is_err()
    );
    let m = IndexMarket {
        history: &hist,
        ..m
    };
    let t = 92. / 360.;
    for dc in [Dc::Act365Fixed, Dc::Act360IncludeLast] {
        near(
            fra.npv(FraSide::Long, 1e6, 0.032, &m, &f, &dc, true)
                .unwrap(),
            1e6 * (0.021 - 0.032) * t / (1. + 0.021 * t),
            1e-11,
        );
    }
    let illegal = IndexFixings::try_new(&idx, vec![(fra.fixing_date(), -5.)]).unwrap();
    assert!(
        fra.settlement_amount(
            FraSide::Long,
            1e6,
            0.032,
            &IndexMarket {
                history: &illegal,
                ..m
            }
        )
        .is_err()
    );
    let par = DatedFra::par(idx.clone(), value, fra.maturity_date()).unwrap();
    let deep_negative = FlatForwardCurve::new(value, -160.);
    let unit = par
        .settlement_amount(
            FraSide::Long,
            1.,
            0.,
            &IndexMarket {
                forward: &deep_negative,
                ..m
            },
        )
        .unwrap();
    near(unit / -(160.0_f64 * 92. / 365.).exp_m1(), 1., 2e-14);
    assert!(DatedFra::par(idx, value, d(6, 13)).is_err());
}

#[test]
fn helper_always_uses_trial_curve_and_native_date_pillar() {
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let r = d(5, 15);
    let first =
        DatedFraRateHelper::months(idx.clone(), r, 0, Mode::Indexed, Dc::Act365Fixed, 0.038)
            .unwrap();
    let second =
        DatedFraRateHelper::months(idx.clone(), r, 3, Mode::Par, Dc::Act365Fixed, 0.0392).unwrap();
    assert_eq!(
        (
            first.earliest_date(),
            first.maturity_date(),
            first.latest_relevant_date()
        ),
        (d(5, 17), d(8, 19), d(8, 19))
    );
    assert_eq!(
        (second.earliest_date(), second.latest_relevant_date()),
        (d(8, 19), d(11, 18))
    );
    let c = bootstrap_piecewise_curve_helpers(r, &[&first, &second]).unwrap();
    // Pinned QL mixed book, par 3m→6m row and indexed 0m→3m row share the
    // same first deposits with their respective uniform-mode curve.
    near(c.discounts[0], 0.9899672761146747, 5e-12);
    near(c.discounts[1], 0.9802540476731555, 5e-12);
    for h in [&first, &second] {
        near(h.implied_quote(&c).unwrap(), h.quote_value(), 3e-13);
    }
    let dv = [0.3, -0.7];
    let curve = DiscountCurve::new(
        r,
        c.times.clone(),
        c.discounts
            .iter()
            .zip(dv)
            .map(|(&x, v)| Dual { val: x, d: [v] })
            .collect(),
    );
    let res = second.residual_curve_dual(&curve);
    let bump = |h| {
        second
            .residual(&DiscountCurve::new(
                r,
                c.times.clone(),
                c.discounts.iter().zip(dv).map(|(x, v)| x + h * v).collect(),
            ))
            .unwrap()
    };
    near(res.d[0], (bump(1e-6) - bump(-1e-6)) / 2e-6, 3e-9);
    let on_weekend = d(6, 8);
    let march =
        DatedFraRateHelper::imm_offsets(idx, on_weekend, 1, 2, Mode::Par, Dc::Act365Fixed, 0.04)
            .unwrap();
    assert_eq!(
        (march.earliest_date(), march.latest_relevant_date()),
        (d(6, 19), d(9, 18))
    );
}

#[test]
fn july_libor_uses_two_accrual_spans_and_the_actual_projection_pillar() {
    let d = |m, day| Date::from_ymd(2014, m, day).unwrap();
    let index = Arc::new(RateIndex::usd_libor(Period::Months(3)).unwrap());
    let value = d(7, 4); // London is open, New York is not.
    let as_of = d(6, 30);
    let fra = DatedFra::indexed(index.clone(), value).unwrap();
    let f = FlatForwardCurve::new(as_of, 0.047);
    let disc = FlatForwardCurve::new(as_of, 0.024);
    let clock = Dc::Act365Fixed;
    let history = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of,
        history: &history,
        policy: Default::default(),
        forward: &f,
        curve_clock: &clock,
    };
    let h = DatedFraRateHelper::dated(
        index,
        value,
        fra.maturity_date(),
        Mode::Indexed,
        clock.clone(),
        0.04,
    )
    .unwrap();
    assert_eq!(fra.fixing_date(), d(7, 2));
    assert_eq!(fra.maturity_date(), d(10, 6));
    assert_eq!(h.latest_relevant_date(), d(10, 7));
    let fair = fra.forward_rate(&market).unwrap();
    near(fair, 0.046631832780512736, 2e-14);
    assert_eq!(h.implied_quote(&f).unwrap(), fair);
    assert_eq!(
        fra.settlement_amount(FraSide::Long, 1e6, fair, &market)
            .unwrap(),
        0.
    );
    near(
        fra.npv(FraSide::Long, 1e6, 0.032, &market, &disc, &clock, false)
            .unwrap(),
        3773.58192237115,
        2e-9,
    );
}

#[test]
fn the_advance_payment_preserves_a_small_gap_to_a_known_fixing() {
    let index = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let today = d(6, 17);
    let fra = DatedFra::indexed(index.clone(), today).unwrap();
    let t = fra.accrual_fraction();
    for (forward, strike, n) in [
        (-2.5_f64, (-2.5_f64).next_up(), 1e15),
        (0., f64::from_bits(1), 1e300),
        (0., -f64::from_bits(1), 1e300),
    ] {
        let history = IndexFixings::try_new(&index, vec![(fra.fixing_date(), forward)]).unwrap();
        let f = FlatForwardCurve::new(today, Dual::<1>::from_value(0.));
        let market = IndexMarket {
            as_of: today,
            history: &history,
            policy: Default::default(),
            forward: &f,
            curve_clock: &Dc::Act365Fixed,
        };
        let cash = fra
            .settlement_amount(FraSide::Long, n, Dual::variable(strike, 0), &market)
            .unwrap();
        let growth = forward.mul_add(t, 1.);
        near(cash.val / (n * (forward - strike) * t / growth), 1., 3e-15);
        near(cash.d[0] / (-n * t / growth), 1., 3e-15);
    }
}

#[test]
fn advancing_settlement_and_discounting_can_offset_each_other() {
    let index = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let today = d(3, 18);
    let value = d(6, 17);
    let fra = DatedFra::par(index.clone(), value, d(9, 17)).unwrap();
    let history = IndexFixings::empty(&index);
    let curve = FlatForwardCurve::new(today, -160.);
    let discount = FlatForwardCurve::new(today, 160.);
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &Dc::Act365Fixed,
    };
    let n = 1e300;
    let t0 = Dc::Act365Fixed.year_fraction(today, value, None, None);
    let t1 = Dc::Act365Fixed.year_fraction(value, fra.maturity_date(), None, None);
    assert!(
        fra.settlement_amount(FraSide::Long, n, 0., &market)
            .is_err()
    );
    let pv = fra
        .npv(
            FraSide::Long,
            n,
            0.,
            &market,
            &discount,
            &Dc::Act365Fixed,
            false,
        )
        .unwrap();
    near(pv / n, (-160. * t0).exp() - (160. * (t1 - t0)).exp(), 2e-14);
}

#[test]
fn the_exponential_deposit_limit_retains_cash_and_rate_curvature() {
    use ql_ad::Dual2;
    use ql_time::{BitsetCalendar, BusinessDayConvention};
    let index = Arc::new(
        RateIndex::ibor(
            "annual",
            Period::Years(1),
            Arc::new(BitsetCalendar::null_calendar()),
            0,
            BusinessDayConvention::Unadjusted,
            false,
            Dc::Act365Fixed,
        )
        .unwrap(),
    );
    let today = Date::from_ymd(2021, 1, 1).unwrap();
    let fra = DatedFra::par(index.clone(), today, Date::from_ymd(2022, 1, 1).unwrap()).unwrap();
    let history = IndexFixings::empty(&index);
    // 1 - (1 + K) exp(20) evaluated with 75 decimal places on the exact
    // binary strike one step above the rounded deposit rate.
    let fwd = FlatForwardCurve::new(today, -20.);
    let market = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &fwd,
        curve_clock: &Dc::Act365Fixed,
    };
    let k = (-20_f64).exp_m1().next_up();
    near(
        fra.settlement_amount(FraSide::Long, 1., k, &market)
            .unwrap(),
        -3.383_017_704_682_724e-8,
        1e-21,
    );
    for (r, n) in [(40., 1e20), (-705., 1e-100)] {
        let fwd = FlatForwardCurve::new(today, Dual2::<1>::variable(r, 0));
        let market = IndexMarket {
            as_of: today,
            history: &history,
            policy: Default::default(),
            forward: &fwd,
            curve_clock: &Dc::Act365Fixed,
        };
        let cash = fra
            .settlement_amount(FraSide::Long, n, Dual2::from_value(0.), &market)
            .unwrap();
        let delta = (n.ln() - r).exp();
        near(cash.val / (n - delta), 1., 1e-13);
        near(cash.d1[0] / delta, 1., 1e-13);
        near(cash.d2[0][0] / (-delta), 1., 1e-13);
    }
}
