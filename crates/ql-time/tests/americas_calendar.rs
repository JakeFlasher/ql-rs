use ql_time::{BitsetCalendar as Cal, BusinessDayConvention as B, Date, Period};
fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}
fn next(c: &Cal, day: Date) -> Date {
    c.try_advance(day, Period::Days(1), B::Following, false)
        .unwrap()
}
#[test]
fn tsx_can_trade_without_canadian_settlement() {
    let (t, s) = (Cal::canada_tsx(), Cal::canada_settlement());
    let trade = d(2026, 9, 29);
    assert_eq!(next(&t, trade), d(2026, 9, 30));
    assert_eq!(next(&s, trade), d(2026, 10, 1));
    assert!(t.is_business_day(d(2026, 11, 11)) && s.is_holiday(d(2026, 11, 11)));
    assert_eq!(next(&s, d(2021, 12, 24)), d(2021, 12, 29));
    assert!(t.is_business_day(d(2007, 2, 19)) && t.is_holiday(d(2008, 2, 18)));
}
#[test]
fn mexican_and_brazilian_settlement_lags_cross_actual_closures() {
    let mx = Cal::mexico_bmv();
    assert_eq!(next(&mx, d(2026, 4, 1)), d(2026, 4, 6));
    assert_eq!(next(&mx, d(2024, 9, 30)), d(2024, 10, 2));
    // CNBV resolution 5159251 added September 17 to the 2010 closure.
    assert_eq!(next(&mx, d(2010, 9, 15)), d(2010, 9, 20));
    assert!(mx.is_business_day(d(2009, 9, 17)) && mx.is_business_day(d(2012, 9, 17)));
    assert!(mx.is_business_day(d(2005, 2, 7)) && mx.is_holiday(d(2006, 2, 6)));
    let (br, b3) = (Cal::brazil_settlement(), Cal::brazil_exchange());
    for c in [&br, &b3] {
        assert_eq!(next(c, d(2026, 2, 13)), d(2026, 2, 18));
    }
    assert!(br.is_business_day(d(2021, 7, 9)) && b3.is_holiday(d(2021, 7, 9)));
    assert!(b3.is_business_day(d(2024, 7, 9)) && b3.is_business_day(d(2023, 11, 20)));
    assert!(br.is_business_day(d(2019, 11, 20)) && b3.is_holiday(d(2019, 11, 20)));
    assert!(br.is_holiday(d(2024, 11, 20)));
    assert_eq!(
        b3.try_adjust(d(2023, 12, 31), B::ModifiedFollowing)
            .unwrap(),
        d(2023, 12, 28)
    );
    assert_eq!(
        br.try_adjust(d(2023, 12, 31), B::ModifiedFollowing)
            .unwrap(),
        d(2023, 12, 29)
    );
}
#[test]
fn santiago_solstice_and_historical_merval_are_specific_market_rules() {
    let s = Cal::chile_sse();
    assert_eq!(next(&s, d(2021, 6, 18)), d(2021, 6, 22));
    assert!(s.is_holiday(d(2024, 6, 20)) && s.is_business_day(d(2024, 6, 21)));
    assert_eq!(next(&s, d(2018, 1, 15)), d(2018, 1, 17));
    assert!(s.is_holiday(d(2022, 9, 16)));
    let a = Cal::argentina_merval();
    assert_eq!(next(&a, d(2026, 4, 1)), d(2026, 4, 6));
    // The upstream MERVAL convention is not the current BYMA bulletin.
    assert!(a.is_holiday(d(2026, 12, 24)) && a.is_business_day(d(2026, 12, 25)));
}
#[test]
fn us_early_close_trading_is_not_a_fixing_and_saturday_observance_depends_on_market() {
    let (gov, sofr, wire, s, nerc) = (
        Cal::us_government_bond(),
        Cal::us_sofr(),
        Cal::us_federal_reserve(),
        Cal::us_settlement(),
        Cal::us_nerc(),
    );
    let eve = d(2026, 4, 2);
    assert_eq!(next(&gov, eve), d(2026, 4, 3));
    assert_eq!(next(&sofr, eve), d(2026, 4, 6));
    assert!(gov.is_holiday(d(2025, 4, 18)) && wire.is_business_day(d(2025, 4, 18)));
    let jul = d(2026, 7, 3);
    assert!(
        s.is_holiday(jul)
            && gov.is_holiday(jul)
            && wire.is_business_day(jul)
            && nerc.is_business_day(jul)
    );
    assert!(nerc.is_business_day(d(2026, 1, 19)) && s.is_holiday(d(2026, 1, 19)));
}

#[test]
fn bovespa_trading_days_follow_the_exchange_archive() {
    let (b3, bank) = (Cal::brazil_exchange(), Cal::brazil_settlement());
    // B3 historical quotation files record 246 sessions in 2006 and 248 in 2014.
    for (before, closed, after) in [
        (d(2006, 11, 17), d(2006, 11, 20), d(2006, 11, 21)),
        (d(2014, 6, 11), d(2014, 6, 12), d(2014, 6, 13)),
    ] {
        assert!(b3.is_business_day(before));
        assert_eq!(next(&b3, before), after);
        assert!(bank.is_business_day(closed));
    }
    for (year, sessions) in [(2006, 246), (2014, 248)] {
        assert_eq!(
            b3.business_days_between(d(year, 1, 1), d(year + 1, 1, 1)),
            sessions
        );
    }
    // Circular 072/2020-PRE kept Corpus Christi closed and superseded
    // the usual July and November exchange closures.
    assert_eq!(next(&b3, d(2020, 6, 10)), d(2020, 6, 12));
    assert_eq!(next(&b3, d(2020, 7, 8)), d(2020, 7, 9));
    assert_eq!(next(&b3, d(2020, 11, 19)), d(2020, 11, 20));
}

#[test]
fn santiago_corpus_christi_replacement_and_bicentennial() {
    let c = Cal::chile_sse();
    // Laws 19.668 and 20.148. The preceding Monday applied through 2006.
    for (year, month, day) in [
        (2000, 6, 19),
        (2001, 6, 11),
        (2002, 5, 27),
        (2003, 6, 16),
        (2004, 6, 7),
        (2005, 5, 23),
        (2006, 6, 12),
    ] {
        let monday = d(year, month, day);
        assert_eq!(next(&c, monday.add_days(-3)), monday.add_days(1));
        assert!(c.is_business_day(monday.add_days(3)));
        let july = d(year, 7, 16);
        assert_eq!(c.is_business_day(july), !july.is_weekend());
    }
    assert!(c.is_business_day(d(2007, 6, 4)));
    assert!(c.is_holiday(d(2007, 7, 16)));
    // Law 20.450 added two public holidays only for the bicentennial.
    assert_eq!(next(&c, d(2010, 9, 16)), d(2010, 9, 21));
}
