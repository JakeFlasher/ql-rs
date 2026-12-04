use ql_instruments::{
    FuturesClearingBalance as Balance, FuturesClearingBook as Book,
    FuturesClearingSession as Session, FuturesFill as Fill,
    FuturesRounding::{Normal, SpecialNotional},
    FuturesTickValue as Tick, FuturesVariationError as E,
};
use ql_time::Date;
fn d(n: i32) -> Date {
    Date::from_ymd(2025, 1, 1).unwrap().add_days(n)
}
fn day(n: i32, bank: i32) -> Session {
    Session {
        date: d(n),
        bank_date: d(bank),
    }
}
fn fill(lots: i64, price_ticks: i64) -> Fill {
    Fill { lots, price_ticks }
}

#[test]
fn normal_rounding_is_on_each_contract_price_before_netting_or_scaling() {
    let t = Tick::new(1, 100).unwrap();
    assert_eq!(t, Tick::new(4, 400).unwrap());
    assert_eq!(Tick::new(0, 100), Err(E::TickValue));
    assert_eq!(Tick::new(1, 0), Err(E::TickValue));
    // Price unit .0001 USD and one unit per contract -> .01 US cent/tick.
    for (px, expected) in [
        (325649, 3256),
        (325650, 3257),
        (325651, 3257),
        (-325649, -3256),
        (-325650, -3257),
    ] {
        for mode in [Normal, SpecialNotional] {
            let v = t.variation(mode, 0, None, &[fill(1, 0)], px).unwrap();
            assert_eq!(v.total_minor, expected);
            assert_eq!(v.trades_minor, Some(expected));
            assert_eq!(v.opening_minor, Some(0));
        }
    }
    let t = Tick::new(1, 4).unwrap();
    let delta = |mode, prior, current| {
        t.variation(mode, 17, Some(prior), &[], current)
            .unwrap()
            .total_minor
    };
    assert_eq!(
        [
            delta(Normal, 1001, 1002),
            delta(Normal, 1002, 1003),
            delta(Normal, 1001, 1003)
        ],
        [17, 0, 17]
    );
    assert_eq!(
        [
            delta(SpecialNotional, 1001, 1002),
            delta(SpecialNotional, 1002, 1003),
            delta(SpecialNotional, 1001, 1003)
        ],
        [4, 4, 9]
    );
    let one = vec![fill(1, 1001); 17];
    assert_eq!(
        t.variation(Normal, 0, None, &one, 1002)
            .unwrap()
            .total_minor,
        delta(Normal, 1001, 1002)
    );
    assert_eq!(
        t.variation(Normal, 1, None, &[], 4),
        Err(E::MissingPrevious)
    );
}

#[test]
fn special_notional_is_per_fill_and_a_closed_position_still_can_need_the_close() {
    let t = Tick::new(1, 2).unwrap();
    for close in [0, 1, 2] {
        let n = t
            .variation(Normal, 1, Some(0), &[fill(-1, 1)], close)
            .unwrap();
        let s = t
            .variation(SpecialNotional, 1, Some(0), &[fill(-1, 1)], close)
            .unwrap();
        assert_eq!((n.closing_lots, s.closing_lots), (0, 0));
        assert_eq!(n.total_minor, 1);
        assert_eq!(s.total_minor, i128::from(close < 2));
        let short = t
            .variation(SpecialNotional, -1, Some(0), &[fill(1, 1)], close)
            .unwrap();
        assert_eq!(short.total_minor, -s.total_minor);
    }
    let t = Tick::new(2, 5).unwrap();
    assert_eq!(
        t.variation(SpecialNotional, 0, None, &[fill(1, 0), fill(1, 0)], 1)
            .unwrap()
            .total_minor,
        0
    );
    assert_eq!(
        t.variation(SpecialNotional, 0, None, &[fill(2, 0)], 1)
            .unwrap()
            .total_minor,
        1
    );
}

#[test]
fn economically_representable_net_cash_survives_extreme_intermediate_products() {
    let h = i64::MAX;
    let l = i64::MIN;
    let t = Tick::new(u64::MAX, 1).unwrap();
    let near = Tick::new(u64::MAX - 1, u64::MAX).unwrap();
    for mode in [Normal, SpecialNotional] {
        let v = t.variation(mode, h, Some(l), &[fill(-h, l)], h).unwrap();
        assert_eq!((v.opening_minor, v.trades_minor), (None, None));
        assert_eq!((v.total_minor, v.closing_lots), (0, 0));
        assert_eq!(t.variation(mode, h, Some(l), &[], h), Err(E::CashOverflow));
        let v = near.variation(mode, h, Some(l), &[], h).unwrap();
        assert_eq!(v.total_minor, i128::from(h) * (i128::from(u64::MAX) - 1));
        assert_eq!(
            t.variation(mode, h, Some(0), &[fill(1, 0), fill(-1, 0)], 0)
                .unwrap()
                .closing_lots,
            h
        );
        assert_eq!(
            t.variation(mode, h, Some(0), &[fill(1, 0)], 0),
            Err(E::PositionOverflow)
        );
    }
}

#[test]
fn reset_at_each_official_close_but_cash_banks_only_on_its_payment_date() {
    let mut b = Book::new(
        Tick::new(5, 2).unwrap(),
        Normal,
        d(1),
        vec![day(0, 1), day(1, 3)],
        0,
        None,
    )
    .unwrap();
    let c = b.post(d(0), -2, &[fill(3, -1), fill(-1, 1)]).unwrap();
    assert_eq!((c.variation.total_minor, c.carrying_lots), (2, 2));
    assert_eq!(b.banked_minor(d(1), true), Ok(2)); // day 1 close is not yet posted, nor due for banking
    assert_eq!(b.balance(d(1), true, true), Err(E::MissingSettlement(d(1))));
    let c = b.post(d(1), 4, &[fill(1, 2), fill(-3, 1)]).unwrap();
    assert_eq!(c.variation.opening_minor, Some(30));
    assert_eq!(c.variation.trades_minor, Some(-16));
    let balance = |b_, p, lots| Balance {
        banked_minor: b_,
        pending_minor: p,
        lifetime_minor: b_ + p,
        carrying_lots: lots,
    };
    assert_eq!(b.balance(d(0), false, false), Ok(balance(0, 0, 0)));
    assert_eq!(b.balance(d(0), true, false), Ok(balance(0, 2, 2)));
    assert_eq!(b.balance(d(1), false, true), Ok(balance(2, 0, 2)));
    assert_eq!(b.balance(d(1), true, true), Ok(balance(2, 14, 0)));
    assert_eq!(b.balance(d(3), true, false), Ok(balance(2, 14, 0)));
    assert_eq!(b.balance(d(3), true, true), Ok(balance(16, 0, 0)));
}

#[test]
fn a_final_mark_extinguishes_contracts_but_not_its_unpaid_cash() {
    let mut b = Book::new(
        Tick::new(1, 1).unwrap(),
        Normal,
        d(0),
        vec![day(0, 0), day(2, 3)],
        2,
        Some((d(-1), 10)),
    )
    .unwrap();
    assert_eq!(b.post(d(2), 17, &[]), Err(E::WrongSession(d(0))));
    assert_eq!(b.balance(d(-2), true, true), Err(E::Dates));
    assert_eq!(b.balance(d(-1), false, true), Err(E::Dates));
    assert_eq!(b.balance(d(-1), true, true).unwrap().carrying_lots, 2);
    b.post(d(0), 12, &[]).unwrap();
    assert_eq!(b.banked_minor(d(1), true), Ok(4));
    assert_eq!(b.post(d(2), 17, &[fill(1, 5)]), Err(E::AfterLastTrade));
    assert_eq!(b.next_session(), Some(day(2, 3)));
    let z = b.post(d(2), 17, &[]).unwrap();
    assert_eq!(
        (
            z.variation.closing_lots,
            z.carrying_lots,
            z.variation.total_minor
        ),
        (2, 0, 10)
    );
    assert_eq!(b.balance(d(2), true, true).unwrap().pending_minor, 10);
    assert_eq!(b.banked_minor(d(3), true), Ok(14));
    assert_eq!(b.post(d(3), 99, &[]), Err(E::Final));
}

#[test]
fn posted_signed_cash_aggregates_before_minor_unit_range_checks() {
    let h = i64::MAX;
    let l = i64::MIN;
    let a = i128::from(h) * i128::from(u64::MAX);
    let mut b = Book::new(
        Tick::new(1, 1).unwrap(),
        Normal,
        d(2),
        vec![day(0, 3), day(1, 3), day(2, 3)],
        h,
        Some((d(-1), l)),
    )
    .unwrap();
    assert_eq!(b.post(d(0), h, &[]).unwrap().variation.total_minor, a);
    assert_eq!(
        b.post(d(1), l, &[fill(-h, h), fill(-h, h)])
            .unwrap()
            .variation
            .total_minor,
        a
    );
    assert_eq!(b.balance(d(1), true, true), Err(E::CashOverflow));
    assert_eq!(b.post(d(2), h, &[]).unwrap().variation.total_minor, -a);
    assert_eq!(b.banked_minor(d(3), true), Ok(a));
    assert_eq!(b.balance(d(3), true, true).unwrap().lifetime_minor, a);
    let t = Tick::new(1, 1).unwrap();
    for ss in [
        vec![],
        vec![day(1, 0)],
        vec![day(1, 3), day(1, 3)],
        vec![day(0, 4), day(2, 3)],
    ] {
        assert_eq!(
            Book::new(t, Normal, d(0), ss, 0, None).unwrap_err(),
            E::Dates
        );
    }
    assert_eq!(
        Book::new(t, Normal, d(0), vec![day(0, 0)], 1, None).unwrap_err(),
        E::MissingPrevious
    );
}
