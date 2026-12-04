use StandardCommodityUnit as U;
use ql_ad::Dual2 as J;
use ql_commodities::*;
use ql_curves::{FlatForwardCurve, SwapValuationDates, TodayFixing};
use ql_time::{BitsetCalendar, Date, DayCounter as DC};

fn close(x: f64, y: f64) {
    assert!(
        (x - y).abs() <= 3e-14 * y.abs().max(1e-12),
        "{x:.17e} vs {y:.17e}"
    );
}
fn d(n: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(n)
}

#[test]
fn standard_volume_mass_and_thermal_energy_roundtrip_with_reciprocal_price_units() {
    use EnergyUnit as N;
    // Independent canonical quantities in litres, grams and joules. MB means
    // thousand barrels; the US therm and IT Btu are not interchangeable units.
    let ref_ = [
        (U::from(N::Barrel), 0, 158.987294928),
        (U::from(N::UsGallon), 0, 3.785411784),
        (U::from(N::Litre), 0, 1.),
        (U::ThousandBarrels, 0, 158987.294928),
        (U::Kilolitre, 0, 1000.),
        (U::TokyoKilolitre, 0, 1000.),
        (U::from(N::MetricTonne), 1, 1e6),
        (U::Kilogram, 1, 1000.),
        (U::Gram, 1, 1.),
        (U::Pound, 1, 453.59237),
        (U::ShortTon, 1, 907184.74),
        (U::LongTon, 1, 1016046.9088),
        (U::TroyOunce, 1, 31.1034768),
        (U::from(N::MegawattHour), 2, 3.6e9),
        (U::from(N::KilowattHour), 2, 3.6e6),
        (U::MmbtuIt, 2, 1055055852.62),
        (U::UsTherm, 2, 105480400.),
    ];
    let (mut ok, mut no) = (0, 0);
    for &(a, dim, q) in &ref_ {
        for &(b, dim2, r) in &ref_ {
            if dim != dim2 {
                assert_eq!(a.units_in(b), Err(EnergyError::IncompatibleUnits));
                assert_eq!(a.price_factor_in(b), Err(EnergyError::IncompatibleUnits));
                no += 1;
                continue;
            }
            let v = a.units_in(b).unwrap();
            let p = a.price_factor_in(b).unwrap();
            assert_eq!(a.price_factor_in(b), b.units_in(a));
            close(v, q / r);
            close(p, r / q);
            close(v * b.units_in(a).unwrap(), 1.);
            let y = a.price_in(J::<2>::new(-3.25, 0), b).unwrap()
                * a.quantity_in(J::new(-4., 1), b).unwrap();
            close(y.val, 13.);
            close(y.d1[0], -4.);
            close(y.d1[1], -3.25);
            close(y.d2[0][1], 1.);
            for &(c, k, _) in &ref_ {
                if dim == k {
                    close(a.units_in(c).unwrap() * c.units_in(b).unwrap(), v);
                }
            }
            ok += 1;
        }
    }
    assert_eq!((ok, no), (101, 188));
    assert_eq!(U::ShortTon.units_in(U::Pound), Ok(2000.));
    assert_eq!(U::LongTon.units_in(U::Pound), Ok(2240.));
    assert_eq!(U::Kilogram.units_in(U::Gram), Ok(1000.0));
    assert_eq!(U::Gram.price_factor_in(U::Kilogram), Ok(1000.0));
    assert_eq!(
        StandardCommodityUnit::from(EnergyUnit::Barrel).price_factor_in(U::ThousandBarrels),
        Ok(1000.0)
    );
    assert_eq!(U::from(N::MetricTonne).units_in(U::Kilogram), Ok(1000.0));
    assert_eq!(
        U::Kilogram.price_factor_in(U::from(N::MetricTonne)),
        Ok(1000.0)
    );
    assert_eq!(U::from(N::MetricTonne).units_in(U::Gram), Ok(1_000_000.0));
    assert_eq!(
        U::Gram.price_factor_in(U::from(N::MetricTonne)),
        Ok(1_000_000.0)
    );
    assert_eq!(
        U::from(N::UsGallon).price_factor_in(U::from(N::Barrel)),
        Ok(42.0)
    );
    assert_eq!(U::from(N::Litre).price_factor_in(U::Kilolitre), Ok(1000.0));
    assert_eq!(
        U::from(N::KilowattHour).price_factor_in(U::from(N::MegawattHour)),
        Ok(1000.0)
    );
}

#[test]
fn native_basis_prices_keep_their_own_period_unit_and_date() {
    let cal = BitsetCalendar::null_calendar();
    let ix = EnergyIndex::new("oil", "USD", EnergyUnit::Barrel, EnergyPriceDomain::Signed).unwrap();
    // Fixed basis $125 per MB is $0.125 per bbl, not 125,000 per bbl.
    let b = U::ThousandBarrels
        .unit_price(125., "USD", EnergyUnit::Barrel)
        .unwrap();
    assert_eq!(
        (b.amount, b.currency.as_str(), b.unit),
        (0.125, "USD", EnergyUnit::Barrel)
    );
    let past =
        EnergyFixings::from_price_unit(ix.clone(), U::ThousandBarrels, vec![(d(1), -10_000.)])
            .unwrap();
    let future = DatedCommodityPrices::from_price_unit(
        ix.clone(),
        U::ThousandBarrels,
        vec![d(4)],
        vec![J::<1>::new(12000., 0)],
        EnergyExtrapolation::Reject,
    )
    .unwrap();
    let b = U::ThousandBarrels
        .unit_price(J::from_value(125.), "USD", EnergyUnit::Barrel)
        .unwrap();
    let leg = |price| EnergyLeg {
        price,
        payment_currency: "USD".into(),
        price_fx: EnergyFxTiming::Valuation,
    };
    let pay = leg(EnergyPrice::Fixed(
        U::ThousandBarrels
            .unit_price(J::from_value(1000.), "USD", EnergyUnit::Barrel)
            .unwrap(),
    ));
    let recv = leg(EnergyPrice::Indexed {
        index: ix,
        basis: Some(b),
    });
    let periods =
        [(1, 1., EnergyUnit::Barrel), (4, 42., EnergyUnit::UsGallon)].map(|(i, quantity, unit)| {
            let l = EnergyLegPeriod::business_days(d(i), d(i), d(i + 4), &cal).unwrap();
            EnergyDeliveryPeriod {
                start: d(i),
                end: d(i),
                quantity,
                unit,
                pay: l.clone(),
                receive: l,
            }
        });
    let deal = DatedEnergySwap::new(pay, recv, periods.into()).unwrap();
    let df = FlatForwardCurve::new(d(2), J::from_value(0.));
    let m = EnergyMarket {
        as_of: d(2),
        report_currency: "USD",
        pay: Some(EnergyLegMarket {
            index: None,
            discount_currency: "USD",
            discount: &df,
            discount_clock: &DC::Act365Fixed,
        }),
        receive: Some(EnergyLegMarket {
            index: Some(EnergyIndexMarket {
                history: Some(&past),
                forward: Some(&future),
                today: TodayFixing::Require,
            }),
            discount_currency: "USD",
            discount: &df,
            discount_clock: &DC::Act365Fixed,
        }),
    };
    let p = deal
        .price(&m, SwapValuationDates::at(d(2)), |_| panic!("domestic"))
        .unwrap();
    close(p.npv.val, (-10. + 0.125 - 1.) + (12. + 0.125 - 1.));
    close(p.npv.d1[0], 0.001);
    let known = &p.payments[1].observations[0];
    assert_eq!(known.source, EnergyPriceSource::Known);
    assert_eq!(known.index_level.unwrap().val, -10.);
    let projected = &p.payments[3].observations[0];
    assert_eq!(projected.source, EnergyPriceSource::Forecast);
    close(projected.price.val, 12.125 / 42.);
}
#[test]
fn signed_conversions_validate_price_domain_dimensions_and_representability() {
    let k = U::MmbtuIt
        .unit_price(-2.75, "USD", EnergyUnit::MegawattHour)
        .unwrap();
    close(k.amount, -2.75 * 3.6e9 / 1055055852.62);
    let t = U::UsTherm
        .unit_price(-1., "EUR", EnergyUnit::KilowattHour)
        .unwrap();
    close(t.amount, -3.6e6 / 105480400.);
    assert!(matches!(
        U::Pound.unit_price(0., "USD", EnergyUnit::Barrel),
        Err(EnergyError::IncompatibleUnits)
    ));
    assert!(matches!(
        U::Gram.unit_price(1., "", EnergyUnit::MetricTonne),
        Err(EnergyError::InvalidFx)
    ));
    assert_eq!(
        U::Gram.price_in(f64::MAX, U::Native(EnergyUnit::MetricTonne)),
        Err(EnergyError::InvalidValue)
    );
    assert_eq!(
        U::ThousandBarrels.price_in(f64::from_bits(1), U::Native(EnergyUnit::Barrel)),
        Err(EnergyError::InvalidValue)
    );
    assert_eq!(
        U::Pound.quantity_in(f64::NAN, U::Gram),
        Err(EnergyError::InvalidValue)
    );
    let ix = EnergyIndex::new(
        "heat",
        "USD",
        EnergyUnit::MegawattHour,
        EnergyPriceDomain::StrictlyPositive,
    )
    .unwrap();
    assert!(matches!(
        EnergyFixings::from_price_unit(ix.clone(), U::MmbtuIt, vec![(d(1), -1.)]),
        Err(EnergyError::InvalidPrice)
    ));
    assert!(matches!(
        DatedCommodityPrices::from_price_unit(
            ix,
            U::UsTherm,
            vec![d(4)],
            vec![0.],
            EnergyExtrapolation::Reject
        ),
        Err(EnergyError::InvalidPrice)
    ));
}
