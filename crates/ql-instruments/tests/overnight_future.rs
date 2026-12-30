use ql_ad::Dual;
use ql_curves::{
    DiscountCurve, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, SingleCurveHelper,
    YieldTermStructure, bootstrap_piecewise_curve_helpers,
};
use ql_instruments::{
    DatedOvernightFuture, OvernightAveraging as Avg, OvernightFutureError,
    OvernightFutureRateHelper, OvernightMarket,
    SofrFutureTenor::{Monthly, Quarterly},
};
use ql_time::{Date, DayCounter};
use std::sync::Arc;
fn d(m: u8, day: u8) -> Date {
    Date::from_ymd(2024, m, day).unwrap()
}
fn h(idx: &RateIndex, date: Date, today: bool, omit: Option<Date>) -> IndexFixings {
    let data = (d(5, 31).days()..date.days() + i32::from(today))
        .map(Date::from_days)
        .filter(|&day| idx.fixing_calendar().is_business_day(day) && Some(day) != omit)
        .map(|day| (day, 0.015 + 0.0025 * f64::from((day - d(6, 1)) % 10)))
        .collect();
    IndexFixings::try_new(idx, data).unwrap()
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() < t, "{x} vs {y}");
}
#[test]
fn nonfinite_quote_restores_the_projection_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let idx = Arc::new(RateIndex::sofr());
    let start = d(7, 1);
    let future =
        DatedOvernightFuture::try_new(idx.clone(), start, d(7, 12), Avg::Compounded).unwrap();
    let curve = FlatForwardCurve::new(start, TapeScope::with_active(|t| t.input(0.03)));
    let m = OvernightMarket {
        as_of: start,
        history: &IndexFixings::empty(&idx),
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        future.price(&m, TapeVar::from_f64(f64::MAX), false),
        Err(OvernightFutureError::InvalidQuote),
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn mixed_contract_price_and_convexity_risk() {
    let idx = Arc::new(RateIndex::sofr());
    for (mode, unknown, known) in [
        (Avg::Arithmetic, 96.94504371893625, 97.05310097102074),
        (Avg::Compounded, 96.94390689067012, 97.0520484122019),
    ] {
        let f = DatedOvernightFuture::try_new(idx.clone(), d(7, 1), d(7, 12), mode).unwrap();
        for supplied in [false, true] {
            let date = d(7, 8);
            let history = h(&idx, date, supplied, None);
            let c = FlatForwardCurve::new(date, Dual::<2>::variable(0.045, 0));
            let market = OvernightMarket {
                as_of: date,
                history: &history,
                policy: FixingPolicy::default(),
                forward: &c,
                curve_clock: &DayCounter::Act365Fixed,
            };
            let v = f.price(&market, Dual::variable(0.001, 1), false).unwrap();
            close(v.val, if supplied { known } else { unknown }, 1e-10);
            assert!(v.d[0] < 0.);
            assert_eq!(v.d[1], -100.);
            let missing = h(&idx, date, true, Some(d(7, 3)));
            assert!(
                f.price(
                    &OvernightMarket {
                        history: &missing,
                        ..market
                    },
                    Dual::from_value(0.),
                    false
                )
                .is_err()
            );
        }
    }
}
#[test]
fn clipped_last_fixing_and_settled_maturity() {
    let idx = Arc::new(RateIndex::sofr());
    let f =
        DatedOvernightFuture::try_new(idx.clone(), d(6, 17), d(6, 23), Avg::Compounded).unwrap();
    assert_eq!(f.latest_relevant_date(), d(6, 24));
    let as_of = d(6, 22);
    let history = h(&idx, as_of, false, None);
    for rate in [-0.05, 0.045] {
        let forward = FlatForwardCurve::new(as_of, rate);
        let m = OvernightMarket {
            as_of,
            history: &history,
            policy: FixingPolicy::default(),
            forward: &forward,
            curve_clock: &DayCounter::Act365Fixed,
        };
        // Friday carries two days, not all three days to Monday.
        close(f.price(&m, 0.001, false).unwrap(), 97.19122739988347, 1e-11);
        assert_eq!(
            f.final_settlement_price(&m),
            Err(OvernightFutureError::NotSettled)
        );
        let at = OvernightMarket {
            as_of: d(6, 23),
            ..m
        };
        assert_eq!(f.price(&at, 0.001, false).unwrap(), 0.);
        close(f.price(&at, 0.001, true).unwrap(), 97.19122739988347, 1e-11);
        close(
            f.final_settlement_price(&at).unwrap(),
            97.29122739988347,
            1e-11,
        );
    }
}
#[test]
fn monthly_quarterly_reference_periods_and_bootstrap() {
    let idx = RateIndex::sofr();
    let as_of = d(6, 27);
    let history = h(&idx, as_of, false, None);
    let prices = [97.3, 96.9, 96.75, 96.55];
    let base = [
        0.9994891010616835,
        0.9968162066831915,
        0.9924125764617626,
        0.9839067030143692,
    ];
    let bumps = [
        0.9994974275340073,
        0.9968247890541599,
        0.9924374595969424,
        0.9839313614405341,
    ];
    for shock in 0..=8 {
        let mut helpers = Vec::new();
        for (j, (m, tenor, adjust, first, last)) in [
            (6, Monthly, 0.0002, d(6, 1), d(7, 1)),
            (7, Monthly, -0.0001, d(7, 1), d(8, 1)),
            (6, Quarterly, 0.00015, d(6, 19), d(9, 18)),
            (9, Quarterly, 0.0003, d(9, 18), d(12, 18)),
        ]
        .into_iter()
        .enumerate()
        {
            let f = DatedOvernightFuture::sofr(2024, m, tenor).unwrap();
            assert_eq!((f.start_date(), f.maturity_date()), (first, last));
            helpers.push(
                OvernightFutureRateHelper::try_new(
                    f,
                    as_of,
                    history.clone(),
                    FixingPolicy::default(),
                    DayCounter::Act365Fixed,
                    prices[j] + if shock == j + 1 { 0.01 } else { 0. },
                    adjust + if shock == j + 5 { 0.0001 } else { 0. },
                )
                .unwrap(),
            );
        }
        let hp: Vec<&dyn SingleCurveHelper> = helpers.iter().map(|h| h as _).collect();
        let curve = bootstrap_piecewise_curve_helpers(as_of, &hp).unwrap();
        for (i, h) in helpers.iter().enumerate() {
            close(h.residual(&curve).unwrap(), 0., 1e-9);
            if shock == 0 {
                close(curve.discounts[i], base[i], 1e-11);
            }
            if shock == i + 1 {
                close(curve.discounts[i], bumps[i], 1e-11);
            }
        }
        if shock == 0 {
            close(curve.discount_factor(80. / 365.), 0.9926872325184708, 1e-11);
            let bumps = [1., -1., 0.7, 0.11];
            let jet = DiscountCurve::new(
                as_of,
                curve.times.clone(),
                curve
                    .discounts
                    .iter()
                    .zip(bumps)
                    .map(|(&val, x)| Dual { val, d: [x] })
                    .collect(),
            );
            let j = helpers[2].residual_curve_dual(&jet);
            let bumped = |sign: f64| {
                DiscountCurve::new(
                    as_of,
                    curve.times.clone(),
                    curve
                        .discounts
                        .iter()
                        .zip(bumps)
                        .map(|(&val, x)| val + sign * x * 1e-6)
                        .collect(),
                )
            };
            close(
                j.d[0],
                (helpers[2].residual_curve(&bumped(1.)) - helpers[2].residual_curve(&bumped(-1.)))
                    / 2e-6,
                1e-6,
            );
        }
    }
    let f = DatedOvernightFuture::sofr(2024, 12, Quarterly).unwrap();
    assert_eq!(f.maturity_date(), Date::from_ymd(2025, 3, 19).unwrap());
}

#[test]
fn fully_fixed_future_is_not_a_curve_pillar() {
    let idx = Arc::new(RateIndex::sofr());
    let date = d(6, 22);
    let f =
        DatedOvernightFuture::try_new(idx.clone(), d(6, 17), d(6, 23), Avg::Compounded).unwrap();
    let hist = h(&idx, date, false, None);
    let c = FlatForwardCurve::new(date, 0.03);
    let m = OvernightMarket {
        as_of: date,
        history: &hist,
        policy: FixingPolicy::default(),
        forward: &c,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let q = f.price(&m, 0., false).unwrap();
    let h = OvernightFutureRateHelper::try_new(
        f.clone(),
        date,
        hist.clone(),
        m.policy,
        DayCounter::Act365Fixed,
        q,
        0.,
    )
    .unwrap();
    assert!(bootstrap_piecewise_curve_helpers(date, &[&h]).is_err());
    let at = OvernightMarket {
        as_of: d(6, 23),
        policy: FixingPolicy {
            basis: ql_curves::FixingBasis::PublicationDate,
            ..m.policy
        },
        ..m
    };
    // Last Friday fixing publishes on Monday. Existing data cannot bypass the policy.
    assert_eq!(
        f.final_settlement_price(&at),
        Err(OvernightFutureError::NotSettled)
    );
    close(
        f.final_settlement_price(&OvernightMarket {
            as_of: d(6, 24),
            ..at
        })
        .unwrap(),
        q,
        1e-13,
    );
}
