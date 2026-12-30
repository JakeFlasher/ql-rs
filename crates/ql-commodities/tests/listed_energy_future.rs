use ql_ad::{Dual2, Real};
use ql_commodities::*;
use ql_time::Date;
fn d(day: u8) -> Date {
    Date::from_ymd(2025, 5, day).unwrap()
}
fn contract(code: &str, lot: f64, unit: EnergyUnit) -> ListedEnergyFuture {
    ListedEnergyFuture::new(
        code,
        EnergyIndex::new("WTI", "USD", EnergyUnit::Barrel, EnergyPriceDomain::Signed).unwrap(),
        d(21),
        d(19),
        d(20),
        unit,
        lot,
    )
    .unwrap()
}
fn no_fx<T: Real>(_: EnergyFxQuery<'_>) -> Result<T, EnergyError> {
    panic!("no exchange needed")
}
#[test]
fn the_physical_lot_and_its_cost_enter_once_on_either_side() {
    use ListedEnergyPriceKind::{Settlement, Trade};
    // 42 US gallons = one barrel; the quoted move is USD per barrel.
    for (n, u) in [(1000., EnergyUnit::Barrel), (42000., EnergyUnit::UsGallon)] {
        let f = contract("CLK", n, u);
        let x = f.quote(d(2), Trade, 65.125).unwrap();
        let m = f.quote(d(19), Settlement, 72.25).unwrap();
        for lots in [-11, 11] {
            let v = f.value(lots, x, m, &[], "USD", no_fx).unwrap();
            assert_eq!(v.gross, if lots > 0 { 78375. } else { -78375. });
            assert_eq!(v.reporting_value, v.gross);
        }
        let m = f.quote(d(19), Settlement, 65.125).unwrap();
        for lots in [-3, 3] {
            let fees = [
                EnergyFutureFee::Fixed(1.25),
                EnergyFutureFee::PerUnit {
                    rate: 0.07,
                    unit: EnergyUnit::Barrel,
                },
            ];
            let v = f.value(lots, x, m, &fees, "USD", no_fx).unwrap();
            assert_eq!(v.gross, 0.);
            assert!((v.net + 211.25).abs() < 4e-14);
        }
    }
}
#[test]
fn delivery_curve_is_not_settlement_history_and_expiry_is_part_of_the_mark() {
    use ListedEnergyPriceKind::{Market, Settlement, Trade};
    let f = contract("CLK", 1000., EnergyUnit::Barrel);
    let g = contract("CLM", 1000., EnergyUnit::Barrel);
    let curve = DatedCommodityPrices::new(
        f.index().clone(),
        vec![d(1), d(21)],
        vec![10., -37.63],
        EnergyExtrapolation::Reject,
    )
    .unwrap();
    let m = f.curve_mark(d(18), &curve).unwrap();
    assert_eq!((m.price(), m.kind(), m.date()), (-37.63, Market, d(18)));
    let x = f.quote(d(3), Trade, 0.).unwrap();
    assert_eq!(f.value(1, x, m, &[], "USD", no_fx).unwrap().net, -37630.);
    assert!(matches!(
        f.value(1, g.quote(d(3), Trade, 0.).unwrap(), m, &[], "USD", no_fx),
        Err(EnergyError::WrongIndex)
    ));
    assert!(f.value(1, m, m, &[], "USD", no_fx).is_err());
    assert!(f.quote(d(20), Trade, 0.).is_err());
    assert!(f.quote(d(20), Settlement, 0.).is_ok());
    assert!(f.quote(d(21), Settlement, 0.).is_err());
    assert!(f.curve_mark(d(21), &curve).is_err());
}
#[test]
fn rejected_custom_curve_mark_restores_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    struct BadCurve<'a>(&'a EnergyIndex, TapeVar);
    impl EnergyForwardCurve<TapeVar> for BadCurve<'_> {
        fn index(&self) -> &EnergyIndex {
            self.0
        }
        fn forward_price(&self, _: Date) -> Result<TapeVar, EnergyError> {
            Ok(self.1.exp())
        }
    }
    let contract = contract("CLK", 1_000., EnergyUnit::Barrel);
    let _guard = TapeScope::guard_with_hessian();
    let curve = BadCurve(
        contract.index(),
        TapeScope::with_active(|t| t.input(1_000.)),
    );
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        contract.curve_mark(d(18), &curve),
        Err(EnergyError::InvalidPrice)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn booked_quote_fx_and_reporting_fx_price_different_objects() {
    use ListedEnergyPriceKind::{Settlement, Trade};
    let f = contract("CLK", 1000., EnergyUnit::Barrel);
    let x = f
        .quote_in(
            d(2),
            Trade,
            &EnergyUnitPrice {
                amount: 1.5,
                currency: "EUR".into(),
                unit: EnergyUnit::UsGallon,
            },
            |q| {
                assert_eq!(
                    (q.source, q.target, q.date, q.purpose),
                    ("EUR", "USD", d(2), EnergyFxUse::Fixing)
                );
                Ok(2.)
            },
        )
        .unwrap();
    assert_eq!(x.price(), 126.);
    let m = f.quote(d(10), Settlement, 128.).unwrap();
    let v = f
        .value(1, x, m, &[], "EUR", |q| {
            assert_eq!(
                (q.source, q.target, q.date, q.purpose),
                ("USD", "EUR", d(10), EnergyFxUse::Reporting)
            );
            Ok(0.83)
        })
        .unwrap();
    assert_eq!((v.net, v.reporting_value), (2000., 1660.));
    assert!(f.value(1, x, m, &[], "JPY", |_| Ok(-1.)).is_err());
    let bad = EnergyUnitPrice {
        amount: 10.,
        currency: "USD".into(),
        unit: EnergyUnit::KilowattHour,
    };
    assert!(matches!(
        f.quote_in(d(2), Trade, &bad, no_fx),
        Err(EnergyError::IncompatibleUnits)
    ));
}
#[test]
fn analytic_report_risk_retains_price_fx_cross_and_does_not_round_to_cash_ticks() {
    let f = contract("CLK", 1000., EnergyUnit::Barrel);
    type J = Dual2<3>;
    let x = f
        .quote(
            d(3),
            ListedEnergyPriceKind::Settlement,
            J::variable(-10., 0),
        )
        .unwrap();
    let m = f
        .quote(d(7), ListedEnergyPriceKind::Market, J::variable(-10., 1))
        .unwrap();
    let v = f
        .value(-3, x, m, &[], "EUR", |_| Ok(J::variable(0.9, 2)))
        .unwrap();
    assert_eq!(v.net.d1, [3000., -3000., 0.]);
    assert_eq!(v.reporting_value.d1, [2700., -2700., 0.]);
    assert_eq!(v.reporting_value.d2[0][2], 3000.);
    assert_eq!(v.reporting_value.d2[1][2], -3000.);
}

#[test]
fn reciprocal_unit_and_fx_scales_are_applied_before_overflow() {
    let f = contract("CLK", 1., EnergyUnit::Barrel);
    let price = EnergyUnitPrice {
        amount: 1e307,
        currency: "LOCAL".into(),
        unit: EnergyUnit::UsGallon,
    };
    let mark = f
        .quote_in(d(3), ListedEnergyPriceKind::Trade, &price, |_| Ok(1e-20))
        .unwrap();
    assert!((mark.price() / 4.2e288 - 1.).abs() < 3e-16);
}

#[test]
fn last_official_mark_of_the_same_expiry_can_be_pending_after_trading_ends() {
    use ListedEnergyPriceKind::{Market, Settlement, Trade};
    use ql_instruments::{FuturesClearingSession as S, FuturesRounding, FuturesTickValue};
    let f = contract("CLK", 1000., EnergyUnit::Barrel);
    let g = contract("CLM", 1000., EnergyUnit::Barrel);
    let point = FuturesTickValue::new(1000, 1).unwrap(); // one USD-cent per barrel × 1000 barrels in cents
    let sess = vec![
        S {
            date: d(19),
            bank_date: d(20),
        },
        S {
            date: d(20),
            bank_date: d(22),
        },
    ];
    let mut book = EnergyFutureClearing::new(
        &f,
        point,
        FuturesRounding::Normal,
        sess,
        1,
        Some(f.tick_quote(d(16), Settlement, 7000).unwrap()),
    )
    .unwrap();
    let wrong = g.tick_quote(d(19), Settlement, 9000).unwrap();
    assert!(matches!(
        book.post(wrong, &[]),
        Err(EnergyFutureClearingError::Energy(EnergyError::WrongIndex))
    ));
    assert!(
        book.post(f.tick_quote(d(19), Market, 7010).unwrap(), &[])
            .is_err()
    );
    let bought = f.tick_quote(d(19), Trade, 7005).unwrap();
    let a = book
        .post(
            f.tick_quote(d(19), Settlement, 7010).unwrap(),
            &[(2, bought)],
        )
        .unwrap();
    assert_eq!((a.variation.total_minor, a.carrying_lots), (20000, 3));
    let b = book
        .post(f.tick_quote(d(20), Settlement, 6990).unwrap(), &[])
        .unwrap();
    assert_eq!(
        (
            b.variation.total_minor,
            b.variation.closing_lots,
            b.carrying_lots
        ),
        (-60000, 3, 0)
    );
    let v = book.ledger().balance(d(21), true, true).unwrap();
    assert_eq!(
        (v.banked_minor, v.pending_minor, v.carrying_lots),
        (20000, -60000, 0)
    );
    assert_eq!(book.ledger().banked_minor(d(22), true).unwrap(), -40000);
}

#[test]
fn the_unrounded_net_is_what_gets_reported_and_differentiated() {
    type J = Dual2<1>;
    let f = contract("CLK", 1., EnergyUnit::Barrel);
    let x = f
        .quote(d(3), ListedEnergyPriceKind::Trade, J::from_value(0.))
        .unwrap();
    let m = f
        .quote(d(4), ListedEnergyPriceKind::Market, J::from_value(1.))
        .unwrap();
    let big = 1_i64 << 53;
    let v = f
        .value(
            big + 1,
            x,
            m,
            &[EnergyFutureFee::Fixed(J::from_value(big as f64))],
            "EUR",
            |_| Ok(J::variable(1.25, 0)),
        )
        .unwrap();
    assert_eq!(v.gross.val, v.fees.val);
    assert_eq!(
        (v.net.val, v.reporting_value.val, v.reporting_value.d1[0]),
        (1., 1.25, 1.)
    );
    let f = contract("EDGE", 0.5, EnergyUnit::Barrel);
    let x = f.quote(d(3), ListedEnergyPriceKind::Trade, 0.).unwrap();
    let m = f
        .quote(d(4), ListedEnergyPriceKind::Market, f64::from_bits(1))
        .unwrap();
    let v = f.value(1, x, m, &[], "JPY", |_| Ok(1e300)).unwrap();
    assert_eq!(v.net, 0.);
    assert_eq!(v.reporting_value, f64::from_bits(1) * 5e299);
}
