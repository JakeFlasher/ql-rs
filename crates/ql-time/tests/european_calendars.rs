use ql_time::{
    BitsetCalendar as C, BusinessDayConvention as B, CalendarMaskError, Date, EuropeanMarket as M,
    Period,
};
fn d(y: i32, m: u8, k: u8) -> Date {
    Date::from_ymd(y, m, k).unwrap()
}
#[test]
fn western_and_orthodox_cash_rolls_and_year_limited_holidays() {
    let rom = C::european(M::RomanianPublic);
    let fra = C::european(M::FrenchSettlement);
    assert_eq!(
        fra.try_advance(d(2024, 3, 28), Period::Days(2), B::Following, false)
            .unwrap(),
        d(2024, 4, 2)
    );
    assert_eq!(
        rom.try_advance(d(2024, 5, 2), Period::Days(1), B::Following, false)
            .unwrap(),
        d(2024, 5, 7)
    );
    assert!(rom.is_business_day(d(2024, 4, 1)) && !fra.is_business_day(d(2024, 4, 1)));
    let dk = C::european(M::Denmark);
    assert!(!dk.is_business_day(d(2023, 5, 5)));
    assert!(dk.is_business_day(d(2024, 4, 26)));
    assert!(!dk.is_business_day(d(2026, 5, 15)));
    let it = C::european(M::ItalianSettlement);
    assert!(!it.is_business_day(d(2027, 10, 4)));
    assert!(C::european(M::MilanExchange).is_business_day(d(2027, 10, 4)));
    assert!(!C::european(M::BucharestExchange).is_business_day(d(2014, 12, 24)));
    assert!(rom.is_business_day(d(2014, 12, 24)));
}
#[test]
fn reference_day_and_trading_override_do_not_change_the_source_calendar() {
    let date = d(2026, 12, 24);
    let paris = C::european(M::ParisExchange);
    let mut traded = paris.clone();
    assert!(!paris.is_business_day(date));
    traded.remove_holiday(date).unwrap();
    assert!(traded.is_business_day(date));
    assert!(!paris.is_business_day(date));
    // A half-day occurred in the published Paris trading schedule. The reference
    // calendar classifies whole days only; the adjustment is owned by this copy.
    assert_eq!(
        traded
            .try_advance(d(2026, 12, 23), Period::Days(1), B::Following, false)
            .unwrap(),
        date
    );
    let ny = d(2026, 12, 31);
    let mut xetra = C::european(M::Xetra);
    assert!(xetra.is_business_day(ny));
    assert!(!C::european(M::Eurex).is_business_day(ny));
    xetra.add_holiday(ny).unwrap();
    assert!(!xetra.is_business_day(ny));
    let saturday = d(2026, 12, 19);
    traded.remove_holiday(saturday).unwrap();
    assert!(traded.is_business_day(saturday));
    assert_eq!(
        traded.remove_holiday(C::END.add_days(1)),
        Err(CalendarMaskError::OutOfRange)
    );
}
