use ql_ad::{Dual, Real};
use ql_commodities::*;
use ql_curves::{FlatForwardCurve, SwapValuationDates, TodayFixing};
use ql_time::{BitsetCalendar, Date, DayCounter};
fn d(n: u8) -> Date {
    Date::from_ymd(2024, 5, n).unwrap()
}
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() < tol, "{x} vs {y}");
}
fn calendar() -> BitsetCalendar {
    BitsetCalendar::from_business_day_mask(
        "weekdays",
        d(1),
        d(31),
        &(1..=31).map(|q| !d(q).is_weekend()).collect::<Vec<_>>(),
    )
    .unwrap()
}
fn idx(name: &str, currency: &str, unit: EnergyUnit) -> EnergyIndex {
    EnergyIndex::new(name, currency, unit, EnergyPriceDomain::Signed).unwrap()
}

#[test]
fn log_futures_anchor_at_the_reference_date_with_an_inclusive_clock() {
    let c = CommodityFuturesCurve::new(vec![0., 1. / 360.], vec![50., 70.]).unwrap();
    let curve = DatedLogFutures::new(
        idx("oil", "USD", EnergyUnit::Barrel),
        d(3),
        DayCounter::Act360IncludeLast,
        &c,
    )
    .unwrap();
    near(curve.forward_price(d(3)).unwrap(), 50., 1e-12);
    assert!(matches!(
        curve.forward_price(d(2)),
        Err(EnergyError::CurveRange(_))
    ));
}

#[test]
fn failed_energy_projections_and_unit_conversions_preserve_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard_with_hessian();
    let input = TapeScope::with_active(|t| t.input(1_000.));
    let mut raw = CommodityFuturesCurve::new(vec![0.], vec![TapeVar::one()]).unwrap();
    raw.log_base_forwards[0] = input;
    let oil = idx("oil", "USD", EnergyUnit::Barrel);
    let curve = DatedLogFutures::new(oil.clone(), d(3), DayCounter::Act360, &raw).unwrap();
    let n = || TapeScope::with_active(|t| t.len());
    let before = n();
    assert_eq!(curve.forward_price(d(3)), Err(EnergyError::InvalidPrice));
    let extra_projection = n() - before;
    let before = n();
    // The individual prices convert successfully, but their dates collide.
    let prices = DatedCommodityPrices::from_price_unit(
        oil,
        EnergyUnit::UsGallon.into(),
        vec![d(4), d(4)],
        vec![input, input],
        EnergyExtrapolation::Reject,
    );
    assert!(matches!(prices, Err(EnergyError::InvalidTerms)));
    let extra_curve = n() - before;
    let large = TapeScope::with_active(|t| t.input(f64::MAX));
    let before = n();
    let barrels = StandardCommodityUnit::from(EnergyUnit::Barrel);
    assert_eq!(
        barrels.quantity_in(large, EnergyUnit::UsGallon.into()),
        Err(EnergyError::InvalidValue)
    );
    assert_eq!([extra_projection, extra_curve, n() - before], [0; 3]);
}

fn quote<T: Real>(x: T, c: &str, u: EnergyUnit) -> EnergyUnitPrice<T> {
    EnergyUnitPrice {
        amount: x,
        currency: c.to_owned(),
        unit: u,
    }
}
const BASE: [f64; 7] = [80., 1.12, 0.027, 0.052, 58., 1.35, 75.];
// The four contracts are fixed payer, fixed receiver, basis on pay, basis on receive.
fn book<T: Real>(
    n: u8,
    mode: u8,
    kind: u8,
    vars: [T; 7],
    same_pay: bool,
) -> Result<EnergySwapValue<T>, EnergyError> {
    let today = d(n);
    let [a17, fx, rp, rr, fix, spread, b17] = vars;
    let cal = calendar();
    let unit = EnergyUnit::Barrel;
    let a = idx("A", "USD", unit);
    let b = idx("B", "EUR", unit);
    let dates = vec![d(1), d(7), d(13), d(17), d(22), d(31)];
    let fa = DatedCommodityPrices::new(
        a.clone(),
        dates.clone(),
        vec![
            T::from_f64(68.),
            T::from_f64(if mode == 4 { 80. } else { 72. }),
            T::from_f64(74.),
            if mode == 9 { T::from_f64(-37.) } else { a17 },
            T::from_f64(82.),
            T::from_f64(84.),
        ],
        EnergyExtrapolation::Reject,
    )?;
    let fb = DatedCommodityPrices::new(
        b.clone(),
        dates,
        vec![
            T::from_f64(63.),
            T::from_f64(61.),
            T::from_f64(67.),
            b17,
            T::from_f64(74.),
            T::from_f64(65.),
        ],
        EnergyExtrapolation::Reject,
    )?;
    let history = |index: &EnergyIndex, pay: bool| {
        let end = if mode == 8 { 17 } else { n };
        EnergyFixings::new(
            index.clone(),
            (1..=end)
                .filter(|&q| {
                    mode != 6
                        && !d(q).is_weekend()
                        && !(pay && mode == 7 && q == 7)
                        && !(!pay && mode == 10 && q >= 7)
                })
                .map(|i| {
                    (
                        d(i),
                        if pay {
                            71.5 + 0.38 * f64::from(i - 1) + 0.22 * f64::from((i - 1) % 3)
                        } else {
                            59.2 + 0.23 * f64::from(i - 1)
                        },
                    )
                })
                .collect(),
        )
    };
    let (ha, hb) = (history(&a, true)?, history(&b, false)?);
    let market_a = || EnergyIndexMarket {
        history: Some(&ha),
        forward: Some(&fa as &dyn EnergyForwardCurve<T>),
        today: TodayFixing::UseIfKnown,
    };
    let market_b = || EnergyIndexMarket {
        history: Some(&hb),
        forward: Some(&fb as &dyn EnergyForwardCurve<T>),
        today: TodayFixing::UseIfKnown,
    };
    let qu = if mode == 1 || mode == 3 {
        EnergyUnit::UsGallon
    } else {
        unit
    };
    let pu = if mode == 1 || mode == 2 {
        EnergyUnit::UsGallon
    } else {
        unit
    };
    let periods = [
        (6, 10, if same_pay { 24 } else { 15 }, 100.),
        (13, 21, 24, 175.),
    ]
    .map(|(x, y, z, q)| {
        let qu = if mode == 13 && x == 13 {
            EnergyUnit::UsGallon
        } else {
            qu
        };
        let s = EnergyLegPeriod::business_days(d(x), d(y), d(z), &cal).unwrap();
        EnergyDeliveryPeriod {
            start: d(x),
            end: d(y),
            quantity: q * unit.units_in(qu).unwrap(),
            unit: qu,
            pay: s.clone(),
            receive: s,
        }
    })
    .to_vec();
    let fixed = EnergyPrice::Fixed(quote(fix / unit.units_in(pu)?, "EUR", pu));
    let ap = EnergyPrice::Indexed {
        index: a.clone(),
        basis: (kind == 2).then(|| quote(spread, "USD", unit)),
    };
    let bp = EnergyPrice::Indexed {
        index: b.clone(),
        basis: (kind == 3).then(|| quote(spread, "USD", unit)),
    };
    let (pay, recv, pm, rm) = match kind {
        0 => (fixed, ap, None, Some(market_a())),
        1 => (ap, fixed, Some(market_a()), None),
        _ => (ap, bp, Some(market_a()), Some(market_b())),
    };
    let leg = |price, c: &str| EnergyLeg {
        price,
        payment_currency: c.to_owned(),
        price_fx: EnergyFxTiming::Valuation,
    };
    let deal = DatedEnergySwap::new(leg(pay, "EUR"), leg(recv, "USD"), periods)?;
    let pd = FlatForwardCurve::new(today, if mode == 12 { T::from_f64(0.087) } else { rp });
    let rd = FlatForwardCurve::new(today, rr);
    let market = EnergyMarket {
        as_of: today,
        report_currency: "USD",
        pay: Some(EnergyLegMarket {
            index: pm,
            discount_currency: "EUR",
            discount: &pd,
            discount_clock: &DayCounter::Act365Fixed,
        }),
        receive: Some(EnergyLegMarket {
            index: rm,
            discount_currency: "USD",
            discount: &rd,
            discount_clock: &DayCounter::Act365Fixed,
        }),
    };
    let fx = if mode == 5 { T::from_f64(1.16) } else { fx };
    deal.price(&market, SwapValuationDates::at(today), |q| {
        match (q.source, q.target) {
            ("EUR", "USD") => Ok(fx),
            ("USD", "EUR") => Ok(T::one() / fx),
            _ => Err(EnergyError::InvalidFx),
        }
    })
}
#[test]
fn both_energy_legs_match_independent_dated_cash_through_payment_not_delivery_expiry() {
    // Compiled QL 49db970 early rows; later values are the independent *remaining* cash
    // equation (the vendor keeps an already-paid period and expires vanilla on May 21).
    #[rustfmt::skip]
    let cases=[
       (3, [2627.217548337686, -2673.938596220715, -235.82964437618375, 505.2475121906373]),
       (8, [2835.0034032562853, -2868.7185542249063, -501.69641836478695, 239.78177431218865]),
       (14, [3080.582210790084, -3098.563260683456, -997.8287667492859, -255.8690155446002]),
       (16, [2302.6433733144786, -2316.3561539930433, -644.4822060478582, -172.3910797980643]),
       (21, [2215.2168896004205, -2220.3428621399653, -1519.780893908568, -1047.4342672019393]),
       (22, [2216.311046238223, -2219.7287311002783, -1519.0507700033013, -1046.6530249520474]),
       (24, [0.0, 0.0, 0.0, 0.0]),
    ];
    for (n, refp) in cases {
        for (k, p) in refp.into_iter().enumerate() {
            let v = book(n, 0, k as u8, BASE, false).unwrap();
            near(v.npv, p, 2e-9);
            near(v.payments.iter().map(|x| x.reporting_pv).sum(), p, 2e-9);
            assert_eq!(
                v.payments.len(),
                if n < 15 {
                    4
                } else if n < 24 {
                    2
                } else {
                    0
                }
            );
        }
    }
    let v = book(8, 0, 0, BASE, true).unwrap();
    assert_eq!(v.payments.len(), 4);
    assert!(v.payments.iter().all(|c| c.payment_date == d(24)));
    near(v.npv, 2_829.954_180_121_086, 2e-9);
}
#[test]
fn physical_units_and_fixing_source_do_not_leak_forecasts_or_change_notional() {
    use EnergyPriceSource::{Forecast, Known};
    let b = book(8, 0, 0, BASE, false).unwrap();
    for m in [1, 2, 3, 13] {
        near(book(8, m, 0, BASE, false).unwrap().npv, b.npv, 2e-9);
    }
    let obs = &b.payments[1].observations;
    assert_eq!(
        obs.iter().map(|o| o.source).collect::<Vec<_>>(),
        [Known, Known, Known, Forecast, Forecast]
    );
    near(book(8, 8, 0, BASE, false).unwrap().npv, b.npv, 2e-9); // future prints preloaded
    near(
        book(3, 6, 0, BASE, false).unwrap().npv,
        2_627.217_548_337_686,
        2e-9,
    ); // no historical requirement yet
    assert_eq!(
        book(8, 7, 0, BASE, false).unwrap_err(),
        EnergyError::MissingFixing("A".into(), d(7))
    );
    assert_eq!(
        book(8, 10, 2, BASE, false).unwrap_err(),
        EnergyError::MissingFixing("B".into(), d(7))
    );
    near(
        book(8, 9, 0, BASE, false).unwrap().npv,
        -5_920.017_184_669_769,
        2e-9,
    ); // negative oil forward
    assert!(
        EnergyUnit::MetricTonne
            .units_in(EnergyUnit::Barrel)
            .is_err()
    );
}
#[test]
fn daily_quote_fx_and_both_discount_curves_match_independent_risk_bumps() {
    for k in [0, 2, 3] {
        let x = std::array::from_fn(|i| Dual::<7>::variable(BASE[i], i));
        let r = book(8, 0, k, x, false).unwrap();
        for j in 0..7 {
            let h = if j == 1 { 1e-5 } else { 1e-4 };
            let mut a = BASE;
            let mut b = BASE;
            a[j] += h;
            b[j] -= h;
            near(
                r.npv.d[j],
                (book(8, 0, k, a, false).unwrap().npv - book(8, 0, k, b, false).unwrap().npv)
                    / (2. * h),
                2e-6,
            );
        }
        let k0 = r.payments[1]
            .observations
            .iter()
            .find(|o| o.fixing_date == d(6))
            .unwrap();
        assert_eq!(k0.source, EnergyPriceSource::Known);
        assert_eq!(k0.price.d[0], 0.);
    }
}
#[test]
fn signed_step_curve_and_existing_log_curve_are_distinct_models() {
    let oil = idx("oil", "USD", EnergyUnit::Barrel);
    let step = DatedCommodityPrices::new(
        oil.clone(),
        vec![d(1), d(7), d(13)],
        vec![68., 72., 74.],
        EnergyExtrapolation::Reject,
    )
    .unwrap();
    near(step.forward_price(d(6)).unwrap(), 68., 1e-14);
    assert!(step.forward_price(d(14)).is_err());
    let x = CommodityFuturesCurve::new_typed(vec![0., 6. / 365., 12. / 365.], vec![68., 72., 74.])
        .unwrap();
    let log = DatedLogFutures::new(oil, d(1), DayCounter::Act365Fixed, &x).unwrap();
    near(
        log.forward_price(d(6)).unwrap(),
        68. * (72. / 68_f64).powf(5. / 6.),
        1e-12,
    );
    near(log.forward_price(d(7)).unwrap(), 72., 1e-12);
    let gas = EnergyIndex::new(
        "gas",
        "USD",
        EnergyUnit::MegawattHour,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();
    assert!(
        DatedCommodityPrices::new(
            gas.clone(),
            vec![d(1)],
            vec![-1.],
            EnergyExtrapolation::Flat
        )
        .is_err()
    );
    assert!(EnergyFixings::new(gas, vec![(d(4), 0.)]).is_err());
}

#[test]
fn unequal_weights_and_per_fixing_fx_are_not_the_fx_rate_on_the_average() {
    let index = idx("EUR oil", "EUR", EnergyUnit::UsGallon);
    let fixed = EnergyPrice::Fixed(quote(70., "USD", EnergyUnit::Barrel));
    let floating = EnergyPrice::Indexed {
        index: index.clone(),
        basis: Some(quote(1., "USD", EnergyUnit::Barrel)),
    };
    let leg = |price, timing| EnergyLeg {
        price,
        payment_currency: "USD".into(),
        price_fx: timing,
    };
    let ob = |date, fix, w| EnergyObservation {
        delivery_date: d(date),
        fixing_date: d(fix),
        weight: w,
    };
    let clause = EnergyDeliveryPeriod {
        start: d(6),
        end: d(10),
        quantity: 4.,
        unit: EnergyUnit::Barrel,
        pay: EnergyLegPeriod::business_days(d(6), d(10), d(10), &calendar()).unwrap(),
        receive: EnergyLegPeriod {
            payment_date: d(13),
            observations: vec![ob(6, 3, 1.), ob(7, 2, 0.), ob(8, 7, 3.)],
        },
    };
    let past = EnergyFixings::new(index.clone(), vec![(d(3), 2.), (d(7), -2.)]).unwrap();
    let f = DatedCommodityPrices::new(
        index.clone(),
        vec![d(6), d(13)],
        vec![-0.5, -0.5],
        EnergyExtrapolation::Reject,
    )
    .unwrap();
    let c = FlatForwardCurve::new(d(1), 0.036);
    for (timing, expected) in [
        (EnergyFxTiming::Fixing, 20.8),
        (EnergyFxTiming::Payment, 30.25),
        (EnergyFxTiming::Valuation, 28.78),
    ] {
        let tr = DatedEnergySwap::new(
            leg(fixed.clone(), EnergyFxTiming::Valuation),
            leg(floating.clone(), timing),
            vec![clause.clone()],
        )
        .unwrap();
        let mk = EnergyMarket {
            as_of: d(6),
            report_currency: "EUR",
            pay: None,
            receive: Some(EnergyLegMarket {
                discount: &c,
                discount_currency: "USD",
                discount_clock: &DayCounter::Act360,
                index: Some(EnergyIndexMarket {
                    today: TodayFixing::UseIfKnown,
                    history: Some(&past),
                    forward: Some(&f),
                }),
            }),
        };
        let dates = SwapValuationDates {
            settlement: d(10),
            npv_date: d(12),
            include_settlement_payments: false,
        };
        let value = tr
            .price(&mk, dates, |q| {
                match (q.source, q.target, q.purpose, q.date.day()) {
                    ("EUR", "USD", EnergyFxUse::Fixing, 3) => Ok(1.1),
                    ("EUR", "USD", EnergyFxUse::Fixing, 7) => Ok(1.2),
                    ("EUR", "USD", EnergyFxUse::Payment, 13) => Ok(1.25),
                    ("EUR", "USD", EnergyFxUse::Valuation, 6) => Ok(1.18),
                    ("USD", "EUR", EnergyFxUse::Reporting, 12) => Ok(0.8),
                    _ => Err(EnergyError::InvalidFx),
                }
            })
            .unwrap();
        assert_eq!(value.payments.len(), 1);
        let row = &value.payments[0];
        near(row.signed_cash, expected, 1e-12);
        near(value.npv, expected * 0.8 * (-0.036_f64 / 360.).exp(), 1e-12);
        assert_eq!(
            row.observations
                .iter()
                .map(|o| (o.source, o.quantity, o.index_level))
                .collect::<Vec<_>>(),
            [
                (EnergyPriceSource::Known, 1., Some(2.)),
                (EnergyPriceSource::Forecast, 3., Some(-0.5))
            ]
        );
        let inclusive = SwapValuationDates {
            include_settlement_payments: true,
            ..dates
        };
        assert_eq!(
            tr.price(&mk, inclusive, |_| panic!(
                "per-leg market checked before FX"
            ))
            .unwrap_err(),
            EnergyError::MissingMarket
        );
        let expired = tr
            .price(
                &EnergyMarket {
                    as_of: d(17),
                    report_currency: "EUR",
                    pay: None,
                    receive: None,
                },
                SwapValuationDates::at(d(17)),
                |_| panic!("settled cash requested FX"),
            )
            .unwrap();
        assert!(expired.payments.is_empty());
        assert_eq!(expired.npv, 0.);
    }
}
#[test]
fn todays_price_distinguishes_missing_print_forecast_and_wrong_named_index() {
    let i = idx("B", "USD", EnergyUnit::Barrel);
    let other = idx("A", "USD", EnergyUnit::Barrel);
    let forward = DatedCommodityPrices::new(
        i.clone(),
        vec![d(1), d(12)],
        vec![40., 48.],
        EnergyExtrapolation::Reject,
    )
    .unwrap();
    let known = EnergyFixings::new(i.clone(), vec![(d(7), 52.)]).unwrap();
    let wrong = EnergyFixings::new(other, vec![(d(7), 84.)]).unwrap();
    let period = EnergyLegPeriod {
        payment_date: d(9),
        observations: vec![EnergyObservation {
            delivery_date: d(7),
            fixing_date: d(7),
            weight: 1.,
        }],
    };
    let leg = |price| EnergyLeg {
        price,
        payment_currency: "USD".into(),
        price_fx: EnergyFxTiming::Valuation,
    };
    let tr = DatedEnergySwap::new(
        leg(EnergyPrice::Fixed(quote(45., "USD", EnergyUnit::Barrel))),
        leg(EnergyPrice::Indexed {
            index: i,
            basis: None,
        }),
        vec![EnergyDeliveryPeriod {
            start: d(7),
            end: d(7),
            quantity: 2.,
            unit: EnergyUnit::Barrel,
            pay: period.clone(),
            receive: period,
        }],
    )
    .unwrap();
    let ds = FlatForwardCurve::new(d(7), 0.);
    let compute =
        |hist: Option<&EnergyFixings>, forward: Option<&dyn EnergyForwardCurve<f64>>, today| {
            let mkt = |index| EnergyLegMarket {
                index,
                discount: &ds,
                discount_currency: "USD",
                discount_clock: &DayCounter::Act365Fixed,
            };
            tr.price(
                &EnergyMarket {
                    as_of: d(7),
                    report_currency: "USD",
                    pay: Some(mkt(None)),
                    receive: Some(mkt(Some(EnergyIndexMarket {
                        history: hist,
                        forward,
                        today,
                    }))),
                },
                SwapValuationDates::at(d(7)),
                |_| panic!("same currency requires no FX"),
            )
        };
    assert_eq!(
        compute(Some(&known), None, TodayFixing::UseIfKnown)
            .unwrap()
            .npv,
        14.
    );
    assert_eq!(
        compute(Some(&known), Some(&forward), TodayFixing::Forecast)
            .unwrap()
            .npv,
        -10.
    );
    assert_eq!(
        compute(None, Some(&forward), TodayFixing::Require).unwrap_err(),
        EnergyError::MissingFixing("B".into(), d(7))
    );
    assert_eq!(
        compute(Some(&wrong), None, TodayFixing::UseIfKnown).unwrap_err(),
        EnergyError::WrongIndex
    );
}
