use ql_ad::{Dual2, Real};
use ql_exotics::*;
use ql_instruments::{
    DatedEquityIndex, EquityDiscountCurve, EquityFixings, EquityReturnType, EquityVarianceCurve,
    SwapValuationDates,
};
use ql_models::{HestonParams, PiecewiseTimeDependentHestonModel, PtdHestonPiece};
use ql_time::{BitsetCalendar, Date, DayCounter};
use std::sync::Arc;
fn origin() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}
fn day(n: i32) -> Date {
    origin().add_days(n)
}
fn idx() -> DatedEquityIndex {
    DatedEquityIndex::price_index("price", Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn flat<T: Real>(at: Date, end: Date, r: T, dc: DayCounter) -> EquityDiscountCurve<T> {
    let t = dc.year_fraction(at, end, None, None);
    EquityDiscountCurve::from_log_discounts(at, dc, vec![(end, -r * t)]).unwrap()
}
fn empty<'a, T: Real>() -> VarianceSwapMarket<'a, T> {
    VarianceSwapMarket {
        spot: None,
        dynamics: None,
        history: VarianceHistory::None,
        todays_close: VarianceTodayClose::BookedOnly,
        dividend_yield: None,
        financing: None,
    }
}
fn close(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a:.17e} vs {b:.17e}");
}
#[test]
fn forward_window_sampled_drift_and_continuous_accrual_are_distinct() {
    let i = idx();
    let cal = DayCounter::Act365Fixed;
    let r = flat(day(0), day(370), 0.05, cal.clone());
    let q = flat(day(0), day(365), 0.015, cal.clone());
    let v = EquityVarianceCurve::new(
        day(0),
        cal.clone(),
        vec![(day(180), 0.01), (day(365), 0.09)],
    )
    .unwrap();
    let m = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Deterministic(&v)),
        financing: Some(&r),
        dividend_yield: Some(&q),
        ..empty()
    };
    let c = |obs| {
        DatedVarianceSwap::new(
            i.clone(),
            obs,
            day(365),
            VarianceAnnualization::Elapsed(cal.clone()),
            0.09,
            10000.,
        )
        .unwrap()
    };
    let cv = c(VarianceObservations::Continuous {
        start: day(180),
        end: day(365),
    });
    let f = cv
        .price(day(0), SwapValuationDates::at(day(0)), &r, &m)
        .unwrap();
    close(f.fair_variance.unwrap(), 0.15783783783783784, 1e-15);
    close(f.npv, 645.2934744585925, 3e-12);
    let s = c(VarianceObservations::Sampled(
        [180, 225, 320, 365].map(day).to_vec(),
    ))
    .price(day(0), SwapValuationDates::at(day(0)), &r, &m)
    .unwrap();
    close(s.fair_variance.unwrap(), 0.1582113290494633, 5e-16);
    assert!(matches!(
        cv.price(day(245), SwapValuationDates::at(day(245)), &r, &m),
        Err(DatedVarianceSwapError::MissingVariation)
    ));
    let accrued = VarianceSwapMarket {
        history: VarianceHistory::QuadraticVariation {
            index: &i,
            from: day(180),
            through: day(245),
            variation: 0.012,
        },
        ..m
    };
    let f = cv
        .price(day(245), SwapValuationDates::at(day(245)), &r, &accrued)
        .unwrap();
    close(f.fixed_variation, 0.012, 0.);
    close(f.projected_variation, 0.08 * 120. / 185., 4e-17);
}
#[test]
fn official_close_live_mark_and_payment_are_three_different_observations() {
    type A = Dual2<1>;
    let idx =
        DatedEquityIndex::price_index("auction", Arc::new(BitsetCalendar::weekend_only())).unwrap();
    let fri = Date::from_ymd(2025, 3, 7).unwrap();
    let mon = fri.add_days(3);
    let tue = fri.add_days(4);
    let pay = fri.add_days(7);
    let swap = DatedVarianceSwap::new(
        idx.clone(),
        VarianceObservations::Sampled(vec![fri, mon, tue]),
        pay,
        VarianceAnnualization::ReturnsPerYear(252.),
        A::from_f64(0.09),
        A::from_f64(25000.),
    )
    .unwrap();
    let d = flat(mon, pay, A::from_f64(0.036), DayCounter::Act360);
    let v = EquityVarianceCurve::new(
        mon,
        DayCounter::Act365Fixed,
        vec![(tue, A::from_f64(0.0004))],
    )
    .unwrap();
    let h = EquityFixings::try_new(&idx, vec![(fri, 100.), (mon, 110.), (tue, 89.)]).unwrap();
    let live = A::variable(108., 0);
    let m = VarianceSwapMarket {
        history: VarianceHistory::Closes(&h),
        spot: Some(live),
        dynamics: Some(VarianceDynamics::Deterministic(&v)),
        financing: Some(&d),
        ..empty()
    };
    let x = swap
        .price(mon, SwapValuationDates::at(mon), &d, &m)
        .unwrap();
    let y = (108_f64 / 110.).ln() - 0.0001;
    close(x.fair_variance.unwrap().val, 1.237874537583316, 4e-15);
    close(x.npv.val, 28685.38698965007, 9e-11);
    close(x.fair_variance.unwrap().d1[0], 252. * y / 108., 2e-15);
    close(
        x.fair_variance.unwrap().d2[0][0],
        252. * (1. - y) / (108. * 108.),
        1e-16,
    );
    let late = VarianceSwapMarket {
        history: VarianceHistory::Closes(&h),
        ..empty()
    };
    let held = swap
        .price(tue, SwapValuationDates::at(tue), &d, &late)
        .unwrap();
    close(held.projected_variation.val, 0., 0.);
    assert_eq!(held.fair_variance.unwrap().d1, [0.]);
    // At payment, a retained known cash needs no part of the future curve.
    let short = flat(fri, mon, A::zero(), DayCounter::Act360);
    let due = SwapValuationDates {
        include_settlement_payments: true,
        ..SwapValuationDates::at(pay)
    };
    let settled = swap.price(pay, due, &short, &late).unwrap();
    assert_eq!(settled.npv.val, held.payment_amount.val);
    let none = swap
        .price(pay, SwapValuationDates::at(pay), &d, &empty())
        .unwrap();
    assert_eq!(none.fair_variance, None);
    let h1 = EquityFixings::try_new(&idx, vec![(fri, 100.)]).unwrap();
    let fresh = VarianceSwapMarket {
        history: VarianceHistory::Closes(&h1),
        ..m
    };
    assert!(
        matches!(swap.price(mon,SwapValuationDates::at(mon),&d,&fresh),Err(DatedVarianceSwapError::MissingFixing(x)) if x == mon)
    );
    let fresh = VarianceSwapMarket {
        todays_close: VarianceTodayClose::SpotIfUnpublished,
        ..fresh
    };
    close(
        swap.price(mon, SwapValuationDates::at(mon), &d, &fresh)
            .unwrap()
            .fair_variance
            .unwrap()
            .val,
        0.7966994934,
        5e-11,
    );
}
#[test]
fn heston_forward_reset_retains_the_variance_distribution() {
    let clock = DayCounter::Act365Fixed;
    let index = idx();
    let d = flat(day(0), day(520), 0.045, clock.clone());
    let model = PiecewiseTimeDependentHestonModel::new(
        0.035,
        vec![0., 3.],
        vec![PtdHestonPiece::from_heston(&HestonParams {
            v0: 0.035,
            kappa: 1.15,
            theta: 0.06,
            sigma_v: 0.65,
            rho: -0.8,
        })],
    );
    let m = VarianceSwapMarket {
        dynamics: Some(VarianceDynamics::Heston {
            model: &model,
            origin: day(0),
            clock: &clock,
            observed_variance: None,
        }),
        financing: Some(&d),
        ..empty()
    };
    let swap = DatedVarianceSwap::new(
        index,
        VarianceObservations::Sampled(vec![day(292), day(511)]),
        day(520),
        VarianceAnnualization::Elapsed(clock.clone()),
        0.06,
        1e5,
    )
    .unwrap();
    let v = swap
        .price(day(0), SwapValuationDates::at(day(0)), &d, &m)
        .unwrap();
    close(v.projected_variation, 0.03630307648920052, 5e-16);
    close(v.fair_variance.unwrap(), 0.06050512748200088, 1e-15);
    assert!(v.npv > 0.);
    assert!(matches!(
        swap.price(day(1), SwapValuationDates::at(day(1)), &d, &m),
        Err(DatedVarianceSwapError::MissingMarket)
    ));
}
#[test]
fn dead_financing_inputs_and_invalid_observation_terms() {
    let clock = DayCounter::Act365Fixed;
    let i = DatedEquityIndex::try_new(
        "ER",
        Arc::new(BitsetCalendar::null_calendar()),
        EquityReturnType::ExcessReturn,
    )
    .unwrap();
    let c = DatedVarianceSwap::new(
        i.clone(),
        VarianceObservations::Sampled(vec![day(10), day(20)]),
        day(22),
        VarianceAnnualization::ReturnsPerYear(250.),
        0.,
        -200.,
    )
    .unwrap();
    let v = EquityVarianceCurve::new(day(0), clock.clone(), vec![(day(20), 0.08)]).unwrap();
    let d = flat(day(0), day(22), 0., clock.clone());
    let x = c
        .price(
            day(0),
            SwapValuationDates::at(day(0)),
            &d,
            &VarianceSwapMarket {
                dynamics: Some(VarianceDynamics::Deterministic(&v)),
                ..empty()
            },
        )
        .unwrap();
    close(x.fair_variance.unwrap(), 250. * (0.04 + 0.02 * 0.02), 1e-13);
    assert!(x.npv < 0.);
    assert!(
        DatedVarianceSwap::new(
            i.clone(),
            VarianceObservations::Sampled(vec![day(10), day(10)]),
            day(22),
            VarianceAnnualization::ReturnsPerYear(250.),
            0.,
            1.
        )
        .is_err()
    );
    assert!(
        DatedVarianceSwap::new(
            i,
            VarianceObservations::Continuous {
                start: day(10),
                end: day(20)
            },
            day(22),
            VarianceAnnualization::ReturnsPerYear(250.),
            0.,
            1.
        )
        .is_err()
    );
}

#[test]
fn opposing_carry_nodes_do_not_change_a_partly_observed_log_return() {
    let c = DayCounter::Act365Fixed;
    let index = idx();
    let swap = DatedVarianceSwap::new(
        index.clone(),
        VarianceObservations::Sampled(vec![day(-1), day(7)]),
        day(10),
        VarianceAnnualization::ReturnsPerYear(252.),
        0.,
        1000.,
    )
    .unwrap();
    let h = EquityFixings::try_new(&index, vec![(day(-1), 100.)]).unwrap();
    let v = EquityVarianceCurve::new(day(0), c.clone(), vec![(day(7), 0.02)]).unwrap();
    let d = flat(day(0), day(10), 0., c.clone());
    let other = EquityDiscountCurve::from_log_discounts(day(0), c, vec![(day(7), -1e120)]).unwrap();
    let price = |f| {
        swap.price(
            day(0),
            SwapValuationDates::at(day(0)),
            &d,
            &VarianceSwapMarket {
                spot: Some(102.),
                dynamics: Some(VarianceDynamics::Deterministic(&v)),
                history: VarianceHistory::Closes(&h),
                financing: Some(f),
                dividend_yield: Some(f),
                ..empty()
            },
        )
        .unwrap()
    };
    close(price(&d).npv, price(&other).npv, 2e-12);
}

#[test]
fn original_variance_units_and_vega_strike_rebuild_the_same_cash() {
    type A = Dual2<2>;
    let a = day(0);
    let z = day(365);
    let p = day(366);
    let index = idx();
    let dc = DayCounter::Act365Fixed;
    let d = flat(a, p, A::zero(), dc.clone());
    let pay = |quote, f| {
        DatedVarianceSwap::from_quote(
            index.clone(),
            VarianceObservations::Continuous { start: a, end: z },
            p,
            VarianceAnnualization::Elapsed(dc.clone()),
            quote,
        )
        .unwrap()
        .price(
            z,
            SwapValuationDates::at(z),
            &d,
            &VarianceSwapMarket {
                history: VarianceHistory::QuadraticVariation {
                    index: &index,
                    from: a,
                    through: z,
                    variation: A::from_f64(f),
                },
                ..empty()
            },
        )
        .unwrap()
        .npv
    };
    let pnt = VarianceTradeQuote::VariancePoints {
        strike_points: A::from_f64(625.),
        signed_notional_per_point: A::from_f64(16.),
    };
    let dec = VarianceTradeQuote::Decimal {
        strike: A::from_f64(0.0625),
        signed_notional: A::from_f64(160000.),
    };
    let vol = VarianceTradeQuote::VolatilityVega {
        strike_vol_points: A::variable(25., 0),
        signed_vega: A::variable(800., 1),
    };
    for quoted in [pnt, dec, vol] {
        assert_eq!(pay(quoted, 0.0625).val, 0.);
        near_cash(pay(quoted, 0.078125).val, 2500.);
    }
    let q = pay(vol, 0.078125);
    near_cash(q.d1[0], -900.);
    near_cash(q.d1[1], 3.125);
    near_cash(q.d2[0][0], 40.);
    near_cash(q.d2[0][1], -1.125);
    fn near_cash(a: f64, b: f64) {
        assert!(
            (a - b).abs() <= 4. * f64::EPSILON * b.abs(),
            "{a:e} vs {b:e}"
        );
    }
}

#[test]
fn an_underflowed_unit_variation_is_not_a_zero_monetary_claim() {
    let c = DayCounter::Act365Fixed;
    let index = idx();
    let d = flat(day(0), day(731), 0., c.clone());
    let n = 1e300;
    let trade = |first, last| {
        DatedVarianceSwap::new(
            index.clone(),
            VarianceObservations::Continuous {
                start: day(first),
                end: day(last),
            },
            day(last),
            VarianceAnnualization::Elapsed(c.clone()),
            0.,
            n,
        )
        .unwrap()
    };
    let v =
        EquityVarianceCurve::new(day(0), c.clone(), vec![(day(365), f64::from_bits(1))]).unwrap();
    let price = |t: DatedVarianceSwap, law| {
        t.price(
            day(0),
            SwapValuationDates::at(day(0)),
            &d,
            &VarianceSwapMarket {
                dynamics: Some(law),
                ..empty()
            },
        )
        .unwrap()
    };
    let y = price(trade(0, 1), VarianceDynamics::Deterministic(&v));
    assert_eq!(y.projected_variation, 0.);
    assert_eq!(y.fair_variance, Some(f64::from_bits(1)));
    close(y.npv / (f64::from_bits(1) * n), 1., 1e-14);
    let h = PiecewiseTimeDependentHestonModel::new(
        0.035,
        vec![0., 3.],
        vec![PtdHestonPiece {
            kappa: 800.,
            theta: 0.,
            sigma_v: 0.,
            rho: 0.,
        }],
    );
    let x = price(
        trade(365, 730),
        VarianceDynamics::Heston {
            model: &h,
            origin: day(0),
            clock: &c,
            observed_variance: None,
        },
    );
    let expected = (n.ln() - 800.).exp() * 0.035 / 800.;
    assert!(expected > 0.);
    assert_eq!(x.fair_variance, Some(0.));
    close(x.npv / expected, 1., 6e-14);
}

#[test]
fn a_small_positive_vol_quote_does_not_make_zero_variance_cash_singular() {
    type A = Dual2<1>;
    let idx = idx();
    let cal = DayCounter::Act365Fixed;
    let p = A::variable(1e-310, 0);
    let t = DatedVarianceSwap::from_quote(
        idx.clone(),
        VarianceObservations::Continuous {
            start: day(0),
            end: day(365),
        },
        day(366),
        VarianceAnnualization::Elapsed(cal.clone()),
        VarianceTradeQuote::VolatilityVega {
            strike_vol_points: p,
            signed_vega: A::one(),
        },
    )
    .unwrap();
    let x = t
        .price(
            day(365),
            SwapValuationDates::at(day(365)),
            &flat(day(0), day(366), A::zero(), cal),
            &VarianceSwapMarket {
                history: VarianceHistory::QuadraticVariation {
                    index: &idx,
                    from: day(0),
                    through: day(365),
                    variation: A::zero(),
                },
                ..empty()
            },
        )
        .unwrap()
        .npv;
    assert_eq!(x.val, -0.5 * p.val);
    assert_eq!(x.d1, [-0.5]);
    assert_eq!(x.d2, [[0.]]);
}

#[test]
fn dated_variance_swap_price_rolls_back_tape_on_error() {
    use ql_ad::{TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let idx = idx();
    let cal = DayCounter::Act365Fixed;
    let (strike_tv, rate_tv) = TapeScope::with_active(|t| (t.input(0.04), t.input(0.02)));
    let trade = DatedVarianceSwap::new(
        idx.clone(),
        VarianceObservations::Continuous {
            start: day(0),
            end: day(365),
        },
        day(366),
        VarianceAnnualization::Elapsed(cal.clone()),
        strike_tv,
        TapeVar::from_f64(100.0),
    )
    .unwrap();
    let disc = flat(day(0), day(366), rate_tv, cal);
    let before = TapeScope::with_active(|t| t.len());
    // Missing dynamics for unfixed future interval triggers Err after recording discount ops.
    assert!(
        trade
            .price(day(0), SwapValuationDates::at(day(0)), &disc, &empty())
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}
