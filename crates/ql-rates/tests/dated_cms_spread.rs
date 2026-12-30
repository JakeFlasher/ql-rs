mod common;

use common::{d, near};
use ql_ad::{Dual, Real};
use ql_curves::{
    DiscountCurve, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SwapValuationDates,
    TodayFixing,
};
use ql_instruments::IndexMarket;
use ql_rates::*;
use ql_time::{BitsetCalendar, BusinessDayConvention as B, Date, DayCounter as Dc, Period};
use std::sync::Arc;
type Pay<T = f64> = DatedCmsSpreadPayoff<T>;
type K<T = f64> = DatedCapFloorStrike<T>;
fn fixing() -> Date {
    d(2025, 5, 15)
}
fn index(long: bool, hist: Option<f64>) -> DatedSwapIndex {
    let tenor = Period::Years(if long { 7 } else { 2 });
    let i = RateIndex::euribor(Period::Months(if long { 6 } else { 3 })).unwrap();
    DatedSwapIndex::new(
        DatedSwapIndexTerms {
            family_name: if long { "EUR7" } else { "EUR2" }.into(),
            tenor,
            fixing_days: 2,
            fixing_calendar: Arc::new(BitsetCalendar::target()),
            fixed_leg_tenor: Period::Years(1),
            fixed_leg_convention: B::ModifiedFollowing,
            fixed_leg_clock: Dc::Act365Fixed,
            ibor_index: Arc::new(i),
            forecast: Default::default(),
        },
        hist.into_iter().map(|x| (tenor, fixing(), x)).collect(),
    )
    .unwrap()
}
fn terms<T: Real>(payoff: Pay<T>, g: f64, late: bool) -> DatedCmsTerms<T, Pay<T>> {
    let end = d(2025, 8, 21);
    let payment = BitsetCalendar::target()
        .try_advance(
            end,
            Period::Days(if late { 36 } else { 2 }),
            B::Following,
            false,
        )
        .unwrap();
    DatedCmsTerms {
        start: d(2025, 5, 19),
        end,
        payment,
        reference_period: None,
        ex_coupon: None,
        day_counter: Dc::Act365Fixed,
        fixing_days: 2,
        fixing_convention: B::Preceding,
        in_arrears: false,
        notional: 1e6,
        gearing: T::from_f64(g),
        spread: T::from_f64(0.0015),
        payoff,
    }
}
fn curve<T: Real>(refd: Date, dc: &Dc, data: [f64; 3], shock: T) -> DiscountCurve<T> {
    let ts = [365, 1000, 4000].map(|n| dc.year_fraction(refd, refd.add_days(n), None, None));
    DiscountCurve::new(
        refd,
        ts.to_vec(),
        data.into_iter()
            .zip(ts)
            .map(|(x, t)| (-shock * t).exp() * x)
            .collect(),
    )
}
#[derive(Clone, Copy, Default)]
struct Book {
    normal: bool,
    reverse: bool,
    late: bool,
    second_clock: bool,
    hagan_first: bool,
}
fn value<T: Real>(
    book: Book,
    g: f64,
    payoff: Pay<T>,
    shocks: [T; 4],
) -> Result<DatedCmsSpreadValue<T>, DatedCmsSpreadError> {
    let eval = d(2024, 5, 15);
    let vref = eval.add_days(2);
    let ids = [index(!book.reverse, None), index(book.reverse, None)];
    let long = |i: usize| (i == 0) != book.reverse;
    let hist = ids
        .each_ref()
        .map(|idx| IndexFixings::empty(&idx.terms().ibor_index));
    let f = [0, 1].map(|i| {
        curve(
            vref,
            &Dc::Act360,
            if long(i) {
                [0.959, 0.873, 0.606]
            } else {
                [0.978, 0.917, 0.75]
            },
            if long(i) { shocks[0] } else { T::zero() },
        )
    });
    let disc = [0, 1].map(|i| {
        curve(
            eval,
            &Dc::Act365Fixed,
            if long(i) {
                [0.979, 0.918, 0.702]
            } else {
                [0.983, 0.943, 0.76]
            },
            T::zero(),
        )
    });
    let markets = [0, 1].map(|i| DatedSwapIndexMarket {
        index: &ids[i],
        ibor: IndexMarket {
            as_of: eval,
            history: &hist[i],
            forward: &f[i],
            policy: Default::default(),
            curve_clock: &Dc::Act360,
        },
        discount: &disc[i],
        discount_clock: &Dc::Act365Fixed,
        today: Default::default(),
    });
    let marginals = [0, 1].map(|i| {
        let (vol_reference, vol_clock) = if book.second_clock && i == 1 {
            (vref.add_days(50), &Dc::Act365Fixed)
        } else {
            (vref, &Dc::Act360)
        };
        if book.hagan_first && i == 0 {
            CmsMarginalPricer::Hagan(CmsHagan {
                vol_reference,
                vol_clock,
                yield_curve: HaganYieldCurve::ExactYield,
                replication: HaganReplication::Analytic,
            })
        } else {
            CmsMarginalPricer::LinearTsr(CmsLinearTsr {
                vol_reference,
                vol_clock,
                mean_reversion: T::from_f64(0.027),
                smile_forward: None,
                bounds: CmsRateBounds {
                    lower: if book.normal { -0.075 } else { 0.0001 },
                    upper: 0.24,
                    outside: CmsWingPolicy::Reject,
                },
                quadrature_order: 64,
            })
        }
    });
    let coupon = DatedCmsSpreadCoupon::new(
        [&ids[0], &ids[1]],
        [T::from_f64(1.1), T::from_f64(-1.2)],
        terms(payoff, g, book.late),
    )?;
    let holder = FlatForwardCurve::new(eval, shocks[2] + 0.032);
    coupon.price(
        [&markets[0], &markets[1]],
        CmsSpreadPricing {
            marginals,
            correlation: shocks[3],
            integration: Default::default(),
        },
        &holder,
        &Dc::Act365Fixed,
        SwapValuationDates::at(eval),
        |i, q| {
            let (slope, vol, shift) = match (book.normal, long(i)) {
                (true, true) => (0.22, 0.012, 0.),
                (true, false) => (-0.18, 0.009, 0.),
                (false, true) => (0.22, 0.27, 0.025),
                (false, false) => (-0.18, 0.22, 0.012),
            };
            let v = T::from_f64(vol) + if long(i) { shocks[1] } else { T::zero() };
            Ok(SwaptionVolQuote {
                model: if book.normal {
                    OptionletModel::Normal
                } else {
                    OptionletModel::ShiftedLognormal {
                        shift: T::from_f64(shift),
                    }
                },
                volatility: v * ((((q.strike - q.forward) / 0.018).tanh() * slope) + 1.),
            })
        },
    )
}
fn digital<T: Real>(
    k: T,
    payout: CmsDigitalPayout<T>,
    method: CmsDigitalMethod,
    call: bool,
) -> Pay<T> {
    Pay::Digital {
        strike: k,
        is_call: call,
        include_atm: false,
        payout,
        method,
    }
}
#[test]
fn actual_dated_marginals_collars_and_digital_books() {
    let s = [0., 0., 0., 0.41];
    let quotes = [
        (
            Book::default(),
            1.15,
            0.01,
            1425.08250139362,
            0.00811189133260821,
            0.0171081463863495,
        ),
        (
            Book {
                normal: true,
                reverse: true,
                ..Default::default()
            },
            -1.15,
            -0.025,
            -6181.39717637722,
            0.0149810667824629,
            0.0229207924071077,
        ),
    ];
    for (book, g, k, pv, cash, asset) in quotes {
        let res = value(
            book,
            g,
            Pay::Rate(CmsPayoff::Covered(K::Collar {
                cap: k,
                floor: k - 0.012,
            })),
            s,
        )
        .unwrap();
        near(res.npv, pv, 4e-6);
        let gap = CmsDigitalMethod::CentralSpread { width: 1e-4 };
        let eval = |pay| value(book, g, pay, s).unwrap().cash.unwrap().rate;
        near(
            eval(digital(k, CmsDigitalPayout::Cash(0.015), gap, true)),
            cash,
            2e-10,
        );
        near(
            eval(digital(k, CmsDigitalPayout::Asset, gap, true)),
            asset,
            2e-10,
        );
        let exact = CmsDigitalMethod::Indicator;
        let p = eval(digital(k, CmsDigitalPayout::Cash(1.), exact, true));
        if !book.normal {
            near(p, 0.54079272564, 2e-9)
        }
        near(
            p + eval(digital(k, CmsDigitalPayout::Cash(1.), exact, false)),
            1.,
            2e-10,
        );
        let expected = eval(Pay::Rate(CmsPayoff::Plain));
        near(
            eval(digital(k, CmsDigitalPayout::Asset, exact, true))
                + eval(digital(k, CmsDigitalPayout::Asset, exact, false)),
            expected,
            2e-10,
        );
        let covered = eval(Pay::Rate(CmsPayoff::Covered(K::Floor(k))));
        let naked = eval(Pay::Rate(CmsPayoff::Naked(K::Floor(k))));
        near(covered - naked, expected, 2e-13);
    }
}
#[test]
fn two_volatility_clocks_joint_correlation_and_holder_discount_propagate_independently() {
    let book = Book {
        normal: true,
        hagan_first: true,
        second_clock: true,
        ..Default::default()
    };
    let (a, b) = (0.01, -0.002);
    let x = [0., 0., 0., 0.41];
    let scalar = |s| {
        value(
            book,
            -1.15,
            Pay::Rate(CmsPayoff::Covered(K::Collar { cap: a, floor: b })),
            s,
        )
        .unwrap()
    };
    let p = scalar(x);
    let comp = p.cash.unwrap().fixings.unwrap();
    let refd = d(2024, 5, 17);
    for (i, t) in [
        Dc::Act360.year_fraction(refd, fixing(), None, None),
        Dc::Act365Fixed.year_fraction(refd.add_days(50), fixing(), None, None),
    ]
    .into_iter()
    .enumerate()
    {
        near(
            comp[i].total_deviation,
            comp[i].atm.unwrap().volatility * t.sqrt(),
            1e-15,
        );
    }
    let ad = value(
        book,
        -1.15,
        Pay::Rate(CmsPayoff::Covered(K::Collar {
            cap: Dual::<4>::from_value(a),
            floor: Dual::from_value(b),
        })),
        std::array::from_fn(|i| Dual::variable(x[i], i)),
    )
    .unwrap();
    for (i, &delta) in ad.npv.d.iter().enumerate() {
        let mut up = x;
        let mut dn = x;
        let h = 1e-6;
        up[i] += h;
        dn[i] -= h;
        near(
            delta,
            (scalar(up).npv - scalar(dn).npv) / (2. * h),
            0.0003 + 2e-7 * delta.abs(),
        );
        assert!(delta.abs() > 1.);
    }
    assert_eq!(ad.cash.unwrap().rate.d[2], 0.);
}
fn observed(
    eval: Date,
    mask: u8,
    policy: TodayFixing,
    mut t: DatedCmsTerms<f64, Pay>,
    settle: Date,
) -> Result<DatedCmsSpreadValue, DatedCmsSpreadError> {
    let ids = [
        index(true, (mask & 1 != 0).then_some(0.05)),
        index(false, (mask & 2 != 0).then_some(0.03)),
    ];
    let hist = [0, 1].map(|i| {
        IndexFixings::try_new(
            &ids[i].terms().ibor_index,
            if policy == TodayFixing::Require && eval == fixing() {
                vec![(fixing(), [0.021, 0.019][i])]
            } else {
                vec![]
            },
        )
        .unwrap()
    });
    let c = FlatForwardCurve::new(eval, 0.037);
    let markets = [0, 1].map(|i| DatedSwapIndexMarket {
        index: &ids[i],
        ibor: IndexMarket {
            as_of: eval,
            history: &hist[i],
            forward: &c,
            policy: FixingPolicy {
                today: policy,
                ..Default::default()
            },
            curve_clock: &Dc::Act365Fixed,
        },
        discount: &c,
        discount_clock: &Dc::Act365Fixed,
        today: policy,
    });
    let model = CmsMarginalPricer::Hagan(CmsHagan {
        vol_reference: eval,
        vol_clock: &Dc::Act365Fixed,
        yield_curve: HaganYieldCurve::Standard,
        replication: HaganReplication::Analytic,
    });
    t.spread = 0.;
    let coupon = DatedCmsSpreadCoupon::new([&ids[0], &ids[1]], [1., -1.], t)?;
    coupon.price(
        [&markets[0], &markets[1]],
        CmsSpreadPricing {
            marginals: [model; 2],
            correlation: f64::NAN,
            integration: Default::default(),
        },
        &c,
        &Dc::Act365Fixed,
        SwapValuationDates {
            npv_date: eval,
            settlement: settle,
            include_settlement_payments: false,
        },
        |_, _| panic!("a resolved fixing must not fetch a smile"),
    )
}
#[test]
fn each_print_resolves_under_its_own_history_and_digital_tie_is_contractual() {
    let today = fixing();
    let spread = 0.05 - 0.03;
    for (asof, policy) in [
        (today, TodayFixing::UseIfKnown),
        (today, TodayFixing::Require),
        (today.add_days(1), TodayFixing::Require),
    ] {
        for inc in [false, true] {
            let p = Pay::Digital {
                strike: spread,
                is_call: true,
                include_atm: inc,
                payout: CmsDigitalPayout::Cash(0.015),
                method: CmsDigitalMethod::CentralSpread { width: 1e-4 },
            };
            let c = observed(asof, 3, policy, terms(p, 1., false), asof)
                .unwrap()
                .cash
                .unwrap();
            assert_eq!(c.underlying_rate, Some(spread));
            assert_eq!(c.rate, if inc { 0.015 } else { 0. });
            let [l, s] = c.fixings.unwrap();
            assert_eq!((l.atm, s.atm), (None, None));
        }
    }
    let plain = || terms(Pay::Rate(CmsPayoff::Plain), 1., false);
    let mixed = observed(today, 1, TodayFixing::UseIfKnown, plain(), today)
        .unwrap()
        .cash
        .unwrap();
    near(mixed.rate, 0.012306979161843, 1e-12);
    for (day, policy) in [
        (today, TodayFixing::Require),
        (today.add_days(1), TodayFixing::UseIfKnown),
    ] {
        assert!(matches!(
            observed(day, 1, policy, plain(), day),
            Err(DatedCmsSpreadError::Marginal(CmsError::Index(
                SwapIndexError::MissingFixing { .. }
            )))
        ));
    }
}
#[test]
fn fixed_coupon_or_detached_right_does_not_resolve_an_irrelevant_fixing() {
    let today = fixing().add_days(1);
    let mut t = terms(Pay::Rate(CmsPayoff::Plain), 1., false);
    t.ex_coupon = Some(today);
    let zero = observed(today, 0, TodayFixing::Require, t, today).unwrap();
    assert_eq!(zero.cash, None);
    assert_eq!(zero.npv, 0.);
    let fixed = terms(
        Pay::Rate(CmsPayoff::Covered(K::Collar {
            cap: 0.027,
            floor: 0.027,
        })),
        1.,
        false,
    );
    let c = observed(today, 0, TodayFixing::Require, fixed, today)
        .unwrap()
        .cash
        .unwrap();
    assert_eq!(c.rate, 0.027);
    assert_eq!(c.fixings, None);
    assert!(c.amount > 0.);
    let live = terms(
        Pay::Rate(CmsPayoff::Naked(K::Collar {
            cap: 0.02,
            floor: 0.02,
        })),
        -1.,
        false,
    );
    assert!(matches!(
        observed(today, 1, TodayFixing::Require, live.clone(), today),
        Err(DatedCmsSpreadError::Marginal(CmsError::Index(
            SwapIndexError::MissingFixing { .. }
        )))
    ));
    let c = observed(today, 3, TodayFixing::Require, live, today)
        .unwrap()
        .cash
        .unwrap();
    near(c.rate, -0.04, 1e-16);
    assert!(c.fixings.is_some());
}

#[test]
fn dated_cms_spread_cash_rolls_back_tape_on_err() {
    use ql_ad::{TapeScope, TapeVar};

    let guard = TapeScope::guard();
    let (r_tv, rho_tv) = TapeScope::with_active(|t| (t.input(0.035), t.input(0.75)));
    let ids = [index(true, None), index(false, None)];
    let hist = [0, 1].map(|i| IndexFixings::empty(&ids[i].terms().ibor_index));
    let asof = d(2024, 5, 17);
    let c = FlatForwardCurve::new(asof, r_tv);
    let markets = [0, 1].map(|i| DatedSwapIndexMarket {
        index: &ids[i],
        ibor: IndexMarket {
            as_of: asof,
            history: &hist[i],
            forward: &c,
            policy: Default::default(),
            curve_clock: &Dc::Act365Fixed,
        },
        discount: &c,
        discount_clock: &Dc::Act365Fixed,
        today: TodayFixing::Forecast,
    });
    let mut t = terms::<TapeVar>(Pay::Rate(CmsPayoff::Plain), 1.0, false);
    t.spread = TapeVar::from_f64(0.0);
    let coupon = DatedCmsSpreadCoupon::new(
        [&ids[0], &ids[1]],
        [TapeVar::from_f64(1.0), TapeVar::from_f64(-1.0)],
        t,
    )
    .unwrap();
    let model = CmsMarginalPricer::Hagan(CmsHagan {
        vol_reference: asof,
        vol_clock: &Dc::Act365Fixed,
        yield_curve: HaganYieldCurve::Standard,
        replication: HaganReplication::Analytic,
    });
    let before = TapeScope::with_active(|t| t.len());
    let res = coupon.cash(
        [&markets[0], &markets[1]],
        CmsSpreadPricing {
            marginals: [model; 2],
            correlation: rho_tv,
            integration: Default::default(),
        },
        |_, _| Err(CmsError::InvalidSmile),
    );
    assert!(res.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn deterministic_cms_spread_collars_with_shared_bounds_have_linear_risk() {
    let k = Dual::<1>::variable(0.0015, 0);
    let strikes = K::Collar { cap: k, floor: k };
    for (g, payoff, derivative) in [
        (0., CmsPayoff::Naked(strikes), -1.),
        (0., CmsPayoff::Covered(strikes), 1.),
        (-1., CmsPayoff::Covered(strikes), 1.),
        (1., CmsPayoff::Covered(strikes), 1.),
    ] {
        let x = value(Book::default(), g, Pay::Rate(payoff), [Dual::zero(); 4])
            .unwrap()
            .cash
            .unwrap();
        assert_eq!(x.rate.d, [derivative]);
        assert!(x.fixings.is_none());
    }
    let different = K::Collar {
        cap: k,
        floor: Dual::from_value(k.val),
    };
    assert!(matches!(
        value(
            Book::default(),
            0.,
            Pay::Rate(CmsPayoff::Naked(different)),
            [Dual::zero(); 4]
        ),
        Err(DatedCmsSpreadError::Joint(CmsSpreadError::UndefinedRisk))
    ));
}
