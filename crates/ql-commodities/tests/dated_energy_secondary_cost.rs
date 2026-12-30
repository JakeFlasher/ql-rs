use ql_ad::{Dual2, Real};
use ql_commodities::*;
use ql_curves::{FlatForwardCurve, SwapValuationDates, TodayFixing, YieldTermStructure};
use ql_time::{Date, DayCounter};

const DC: DayCounter = DayCounter::Act365Fixed;
fn d(offset: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(offset)
}
fn period(q: f64, unit: EnergyUnit, observation: i32, payment: i32) -> EnergyDeliveryPeriod {
    let date = d(observation);
    let p = EnergyLegPeriod {
        payment_date: d(payment),
        observations: vec![EnergyObservation {
            delivery_date: date,
            fixing_date: date,
            weight: 1.,
        }],
    };
    EnergyDeliveryPeriod {
        start: date,
        end: date,
        quantity: q,
        unit,
        pay: p.clone(),
        receive: p,
    }
}
fn fixed<T: Real>(x: T) -> EnergyLeg<T> {
    EnergyLeg {
        price: EnergyPrice::Fixed(EnergyUnitPrice {
            amount: x,
            currency: "USD".into(),
            unit: EnergyUnit::Barrel,
        }),
        payment_currency: "USD".into(),
        price_fx: EnergyFxTiming::Valuation,
    }
}
fn fee<T: Real>(ccy: &str, pay: i32, basis: EnergySwapFeeBasis<T>) -> EnergySwapFee<T> {
    EnergySwapFee {
        label: "handling".into(),
        quote_currency: ccy.into(),
        payment_date: d(pay),
        basis,
        invoice: None,
    }
}
fn two_periods() -> Vec<EnergyDeliveryPeriod> {
    vec![
        period(2000., EnergyUnit::Barrel, 4, 8),
        period(31500., EnergyUnit::UsGallon, 5, 12),
    ]
}
fn leg<'a, T: Real>(curve: &'a dyn YieldTermStructure<T>) -> EnergyLegMarket<'a, T> {
    EnergyLegMarket {
        index: None,
        discount_currency: "USD",
        discount: curve,
        discount_clock: &DC,
    }
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x} vs {y} (tol {tol})");
}

#[test]
fn actual_homogeneous_costs_reprice_with_heterogeneous_delivery_units() {
    // Linked QuantLib EnergyVanillaSwap/EnergyBasisSwap: 2,750 bbl, EUR/USD 1.25.
    // Represent the second 750 bbl instead as 31,500 US gal; it must not inherit
    // the first period's UOM conversion or get charged again on the receive leg.
    let ix = EnergyIndex::new("oil", "USD", EnergyUnit::Barrel, EnergyPriceDomain::Signed).unwrap();
    let f = DatedCommodityPrices::new(
        ix.clone(),
        vec![d(4), d(5)],
        vec![43., 43.],
        EnergyExtrapolation::Reject,
    )
    .unwrap();
    let dis = FlatForwardCurve::new(d(0), 0.);
    let fees = [
        fee("EUR", 20, EnergySwapFeeBasis::Flat(7.5)),
        fee(
            "USD",
            20,
            EnergySwapFeeBasis::PerUnit {
                rate: 100.,
                unit: StandardCommodityUnit::ThousandBarrels,
                period: None,
            },
        ),
        fee(
            "EUR",
            20,
            EnergySwapFeeBasis::PerUnit {
                rate: -0.01,
                unit: EnergyUnit::UsGallon.into(),
                period: None,
            },
        ),
    ];
    for (pay_price, gross) in [(40., 8250.), (43., 0.)] {
        let sw = DatedEnergySwap::new(
            fixed(pay_price),
            EnergyLeg {
                price: EnergyPrice::Indexed {
                    index: ix.clone(),
                    basis: None,
                },
                payment_currency: "USD".into(),
                price_fx: EnergyFxTiming::Valuation,
            },
            two_periods(),
        )
        .unwrap();
        let m = EnergyMarket {
            as_of: d(0),
            report_currency: "USD",
            pay: Some(leg(&dis)),
            receive: Some(EnergyLegMarket {
                index: Some(EnergyIndexMarket {
                    history: None,
                    forward: Some(&f),
                    today: TodayFixing::Forecast,
                }),
                ..leg(&dis)
            }),
        };
        let v = sw
            .price_with_fees(
                &m,
                SwapValuationDates::at(d(0)),
                &fees,
                |_| Some((&dis, &DC)),
                |q| {
                    assert_eq!(
                        (q.source, q.target, q.date, q.purpose),
                        ("EUR", "USD", d(0), EnergyFxUse::Reporting)
                    );
                    Ok(1.25)
                },
            )
            .unwrap();
        close(v.swap.npv, gross, 1e-10);
        assert_eq!(
            v.fees.iter().map(|x| x.fee_index).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(
            v.fees.iter().map(|x| x.reporting_pv).collect::<Vec<_>>(),
            [-9.375, -275., 1443.75]
        );
        assert_eq!(v.fee_pv, 1159.375);
        close(v.npv, gross + 1159.375, 1e-10);
    }
}

#[test]
fn pending_original_volume_costs_outlive_both_settled_legs() {
    let sw = DatedEnergySwap::new(fixed(40.), fixed(43.), two_periods()).unwrap();
    let market = EnergyMarket {
        as_of: d(14),
        report_currency: "USD",
        pay: None,
        receive: None,
    };
    let dates = SwapValuationDates {
        npv_date: d(15),
        ..SwapValuationDates::at(d(14))
    };
    let gbp = FlatForwardCurve::new(d(0), 0.041);
    let chf = FlatForwardCurve::new(d(0), -0.032);
    let mut f = fee(
        "EUR",
        21,
        EnergySwapFeeBasis::PerUnit {
            rate: 1.25,
            unit: EnergyUnit::Barrel.into(),
            period: None,
        },
    );
    f.invoice = Some(EnergyFeeConversion {
        currency: "GBP".into(),
        fx: EnergyFeeFx::Booked {
            date: d(3),
            rate: 0.80,
        },
    });
    let mut r = fee(
        "EUR",
        21,
        EnergySwapFeeBasis::PerUnit {
            rate: -0.01,
            unit: EnergyUnit::UsGallon.into(),
            period: Some(1),
        },
    );
    r.invoice = Some(EnergyFeeConversion {
        currency: "GBP".into(),
        fx: EnergyFeeFx::Fixing(d(17)),
    });
    let fees = [
        fee("CAD", 14, EnergySwapFeeBasis::Flat(500.)),
        f,
        r,
        fee("CHF", 23, EnergySwapFeeBasis::Flat(17.)),
        fee("CAD", 21, EnergySwapFeeBasis::Flat(0.)),
    ];
    let mut lookups = vec![];
    let result = sw
        .price_with_fees(
            &market,
            dates,
            &fees,
            |k| match k {
                "GBP" => Some((&gbp, &DC)),
                "CHF" => Some((&chf, &DC)),
                _ => None,
            },
            |q| {
                lookups.push((q.date, q.purpose));
                match (q.source, q.target, q.date, q.purpose) {
                    ("EUR", "GBP", when, EnergyFxUse::Fixing) if when == d(17) => Ok(0.79),
                    ("GBP", "USD", when, EnergyFxUse::Reporting) if when == d(15) => Ok(1.34),
                    ("CHF", "USD", when, EnergyFxUse::Reporting) if when == d(15) => Ok(1.10),
                    _ => Err(EnergyError::InvalidFx),
                }
            },
        )
        .unwrap();
    assert!(result.swap.payments.is_empty());
    assert_eq!(
        result.fees.iter().map(|x| x.fee_index).collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );
    assert_eq!(result.fees[0].quoted_cash, -3437.5);
    assert_eq!(result.fees[0].invoice_cash, -2750.);
    assert_eq!(result.fees[1].invoice_cash, 315. * 0.79);
    assert_eq!(lookups.len(), 4); // no booked FX lookup, no CAD market
    let expected = (315. * 0.79 - 2750.) * (-0.041_f64 * 6. / 365.).exp() * 1.34
        - 17. * (0.032_f64 * 8. / 365.).exp() * 1.10;
    close(result.fee_pv, expected, 2e-12);
    assert_eq!(result.npv, result.fee_pv);
    assert!(matches!(
        sw.price_with_fees(&market, dates, &fees, |_| None, |_| Ok(1.)),
        Err(EnergyError::MissingMarket)
    ));
}

#[test]
fn net_cash_and_mixed_risk_survive_rounded_standalone_pvs() {
    type T = Dual2<2>;
    let big = 2f64.powi(53);
    let r = T::variable(1., 0);
    let fx = T::variable(1.25, 1);
    let sw = DatedEnergySwap::new(
        fixed(T::from_value(0.)),
        fixed(r),
        vec![
            period(big, EnergyUnit::Barrel, 4, 8),
            period(1., EnergyUnit::Barrel, 5, 8),
        ],
    )
    .unwrap();
    let curve = FlatForwardCurve::new(d(0), T::from_value(0.));
    let m = EnergyMarket {
        as_of: d(0),
        report_currency: "EUR",
        pay: Some(leg(&curve)),
        receive: Some(leg(&curve)),
    };
    let v = sw
        .price_with_fees(
            &m,
            SwapValuationDates::at(d(0)),
            &[fee("USD", 8, EnergySwapFeeBasis::Flat(r * big))],
            |_| Some((&curve, &DC)),
            |_| Ok(fx),
        )
        .unwrap();
    assert_eq!((v.swap.npv + v.fee_pv).val, 2.);
    assert_eq!(v.npv.val, 1.25);
    assert_eq!(v.npv.d1, [1.25, 1.]);
    assert_eq!(v.npv.d2, [[0., 1.], [1., 0.]]);

    // Per-unit replication (2^53+1 original bbl) is a zero-risk offset,
    // including the reporting FX and the price/FX cross.
    let per = fee(
        "USD",
        8,
        EnergySwapFeeBasis::PerUnit {
            rate: r,
            unit: EnergyUnit::Barrel.into(),
            period: None,
        },
    );
    let hedged = sw
        .price_with_fees(
            &m,
            SwapValuationDates::at(d(0)),
            &[per],
            |_| Some((&curve, &DC)),
            |_| Ok(fx),
        )
        .unwrap();
    assert_eq!(hedged.npv.into_parts(), T::from_value(0.).into_parts());

    // (1+u) physical × (1+u) FX versus a 1+2u reporting-currency fee.
    // Individually rounded rows erase the premium, both deltas and mixed Greek.
    let u = f64::EPSILON;
    let rate = T::variable(1., 0) * T::variable(1., 1);
    let book = DatedEnergySwap::new(
        fixed(T::from_value(0.)),
        fixed(rate),
        vec![period(1. + u, EnergyUnit::Barrel, 4, 8)],
    )
    .unwrap();
    let f = fee("EUR", 8, EnergySwapFeeBasis::Flat(rate * (1. + 2. * u)));
    let v = book
        .price_with_fees(
            &m,
            SwapValuationDates::at(d(0)),
            &[f],
            |_| Some((&curve, &DC)),
            |_| Ok(T::from_value(1. + u)),
        )
        .unwrap();
    assert_eq!(
        (v.swap.npv + v.fee_pv).into_parts(),
        T::from_value(0.).into_parts()
    );
    assert_eq!(
        (v.npv.val, v.npv.d1, v.npv.d2[0][1]),
        (u * u, [u * u; 2], u * u)
    );
}

#[test]
fn fee_domain_duplicate_dates_and_live_zero_are_not_silently_discarded() {
    type T = Dual2<1>;
    let sw = DatedEnergySwap::new(
        fixed(T::from_value(1.)),
        fixed(T::from_value(1.)),
        two_periods(),
    )
    .unwrap();
    let m = EnergyMarket {
        as_of: d(14),
        report_currency: "USD",
        pay: None,
        receive: None,
    };
    let curve = FlatForwardCurve::new(d(0), T::from_value(0.));
    let dates = SwapValuationDates::at(d(14));
    let mut f = fee("EUR", 20, EnergySwapFeeBasis::Flat(T::variable(0., 0)));
    f.invoice = Some(EnergyFeeConversion {
        currency: "GBP".into(),
        fx: EnergyFeeFx::Booked {
            date: d(3),
            rate: 0.8,
        },
    });
    let value = |f: EnergySwapFee<T>| {
        sw.price_with_fees(
            &m,
            dates,
            &[f],
            |_| Some((&curve, &DC)),
            |q| {
                assert_eq!((q.source, q.target), ("GBP", "USD"));
                Ok(T::from_value(1.25))
            },
        )
    };
    // A booked conversion can round nominal invoice cash to zero without
    // erasing a representable reporting-currency payoff.
    let mut tiny = f.clone();
    tiny.basis = EnergySwapFeeBasis::Flat(T::from_value(f64::from_bits(1)));
    tiny.invoice.as_mut().unwrap().fx = EnergyFeeFx::Booked {
        date: d(3),
        rate: 0.5,
    };
    let recovered = sw
        .price_with_fees(
            &m,
            dates,
            &[tiny],
            |_| Some((&curve, &DC)),
            |_| Ok(T::from_value(2.)),
        )
        .unwrap();
    assert_eq!(recovered.fees[0].invoice_cash.val, 0.);
    assert_eq!(recovered.npv.val, -f64::from_bits(1));
    let pv = value(f.clone()).unwrap();
    assert_eq!(pv.npv.d1, [-1.]);
    f.invoice.as_mut().unwrap().fx = EnergyFeeFx::Booked {
        date: d(15),
        rate: 1.,
    };
    assert!(matches!(value(f.clone()), Err(EnergyError::InvalidTerms)));
    f.invoice.as_mut().unwrap().fx = EnergyFeeFx::Fixing(d(21));
    assert!(matches!(value(f.clone()), Err(EnergyError::InvalidTerms)));
    f.invoice = None;
    f.basis = EnergySwapFeeBasis::PerUnit {
        rate: T::from_value(0.),
        unit: StandardCommodityUnit::MmbtuIt,
        period: None,
    };
    assert!(matches!(value(f), Err(EnergyError::IncompatibleUnits)));
}

#[test]
fn swap_netting_keeps_the_basis_before_rounding_the_two_outstanding_legs() {
    type D = Dual2<2>;
    let c = D::from_value;
    let ix = EnergyIndex::new("oil", "USD", EnergyUnit::Barrel, EnergyPriceDomain::Signed).unwrap();
    let common = D::variable(1e20, 0);
    let basis = D::variable(0.75, 1);
    let fwd = DatedCommodityPrices::new(
        ix.clone(),
        vec![d(4)],
        vec![common],
        EnergyExtrapolation::Reject,
    )
    .unwrap();
    let dis = FlatForwardCurve::new(d(0), c(0.));
    let swap = DatedEnergySwap::new(
        fixed(common),
        EnergyLeg {
            price: EnergyPrice::Indexed {
                index: ix,
                basis: Some(EnergyUnitPrice {
                    amount: basis,
                    currency: "USD".into(),
                    unit: EnergyUnit::Barrel,
                }),
            },
            payment_currency: "USD".into(),
            price_fx: EnergyFxTiming::Valuation,
        },
        vec![period(10., EnergyUnit::Barrel, 4, 8)],
    )
    .unwrap();
    let market = EnergyMarket {
        as_of: d(0),
        report_currency: "EUR",
        pay: Some(leg(&dis)),
        receive: Some(EnergyLegMarket {
            index: Some(EnergyIndexMarket {
                history: None,
                forward: Some(&fwd),
                today: TodayFixing::Forecast,
            }),
            ..leg(&dis)
        }),
    };
    let date = SwapValuationDates::at(d(0));
    let exchange = c(1.25);
    let mut fx_count = 0;
    let plain = swap
        .price(&market, date, |q| {
            fx_count += 1;
            assert_eq!(q.purpose, EnergyFxUse::Reporting);
            Ok(exchange)
        })
        .unwrap();
    assert_eq!(fx_count, 2);
    let repriced = swap
        .price_with_fees(&market, date, &[], |_| None, |_| Ok(exchange))
        .unwrap();
    assert_eq!(
        repriced.npv.into_parts(),
        (basis * exchange * 10.).into_parts()
    );
    assert_eq!(plain.npv.into_parts(), repriced.npv.into_parts());
    assert_eq!(plain.npv.into_parts(), repriced.swap.npv.into_parts());
    assert_eq!(plain.npv.d1, [0., 12.5]);
}
