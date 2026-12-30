use ql_time::{BitsetCalendar as Cal, BusinessDayConvention as Bdc, Date, Period};

fn day(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}

fn next(cal: &Cal, start: Date) -> Date {
    cal.try_advance(start, Period::Days(1), Bdc::Following, false)
        .unwrap()
}

#[test]
fn mexican_exchange_follows_cnbv_transitions() {
    let c = Cal::mexico_bmv();
    // CNBV annual notices for 2000–07. The January 25, 2006 amendment
    // kept March 21 for the bicentennial, moving it to Monday from 2007.
    for (before, after) in [
        (day(2000, 5, 4), day(2000, 5, 8)),
        (day(2000, 11, 30), day(2000, 12, 4)),
        (day(2006, 2, 3), day(2006, 2, 7)),
        (day(2006, 3, 17), day(2006, 3, 20)),
        (day(2006, 3, 20), day(2006, 3, 22)),
        (day(2006, 11, 30), day(2006, 12, 4)),
        (day(2007, 3, 16), day(2007, 3, 20)),
    ] {
        assert_eq!(next(&c, before), after);
    }
    for y in [2000, 2001, 2004, 2005, 2006] {
        assert_eq!(c.is_holiday(day(y, 11, 2)), matches!(y, 2000 | 2006));
    }
}

#[test]
fn borsa_istanbul_counts_half_sessions_and_excludes_cancelled_trades() {
    let c = Cal::turkey();
    // BIST equity schedules and KAP 1111497, cancelling all February 8 trades.
    for (before, after) in [
        (day(2011, 8, 29), day(2011, 9, 2)),
        (day(2011, 11, 4), day(2011, 11, 10)),
        (day(2015, 9, 23), day(2015, 9, 28)),
        (day(2023, 2, 7), day(2023, 2, 15)),
        (day(2025, 3, 28), day(2025, 4, 2)),
        (day(2026, 5, 25), day(2026, 5, 26)),
        (day(2026, 5, 26), day(2026, 6, 1)),
        (day(2027, 3, 8), day(2027, 3, 12)),
    ] {
        assert!(c.is_business_day(before));
        assert_eq!(next(&c, before), after);
    }
}

#[test]
fn russia_distinguishes_public_holidays_from_exchange_trade_dates() {
    let (bank, exchange) = (Cal::russia_settlement(), Cal::russia_moex());
    // MOEX n44399 superseded its normal working Saturday in March 2022.
    assert_eq!(next(&exchange, day(2022, 3, 4)), day(2022, 3, 9));
    assert_eq!(next(&exchange, day(2024, 4, 26)), day(2024, 4, 27));
    assert_eq!(next(&bank, day(2024, 4, 26)), day(2024, 5, 2));
    assert_eq!(next(&exchange, day(2025, 10, 31)), day(2025, 11, 1));
    // An additional weekend session belongs to the next regular trading day.
    assert_eq!(next(&exchange, day(2026, 3, 6)), day(2026, 3, 9));
    assert_eq!(next(&bank, day(2026, 3, 6)), day(2026, 3, 10));
    assert_eq!(next(&exchange, day(2026, 12, 30)), day(2027, 1, 4));
    assert_eq!(next(&bank, day(2026, 12, 30)), day(2027, 1, 11));
}

#[test]
fn uzse_moves_the_last_session_of_2026_to_a_working_saturday() {
    let c = Cal::uzbekistan_uzse();
    // Toshkent notices 4155, 4184 and 4451.
    assert_eq!(next(&c, day(2025, 12, 30)), day(2026, 1, 5));
    assert_eq!(next(&c, day(2026, 3, 6)), day(2026, 3, 10));
    assert_eq!(next(&c, day(2026, 12, 11)), day(2026, 12, 12));
    assert_eq!(next(&c, day(2026, 12, 12)), day(2026, 12, 14));
    assert!(c.is_holiday(day(2026, 12, 31)));
}

#[test]
fn southern_africa_substitute_days_are_year_specific() {
    let (za, bw) = (Cal::south_africa(), Cal::botswana());
    assert_eq!(next(&za, day(2011, 12, 23)), day(2011, 12, 28));
    assert_eq!(next(&za, day(2016, 12, 23)), day(2016, 12, 28));
    assert_eq!(next(&za, day(2019, 5, 7)), day(2019, 5, 9));
    assert_eq!(next(&bw, day(2021, 12, 24)), day(2021, 12, 29));
    assert_eq!(next(&bw, day(2021, 12, 31)), day(2022, 1, 5));
    assert_eq!(next(&bw, day(2027, 12, 24)), day(2027, 12, 28));
}

#[test]
fn displaced_sessions_and_exchange_overrides_affect_advances() {
    // Decree UP-131 transfers the day off from 7 May to 4 May.
    // Toshkent notice 3000 separately suspends trading on 5 May for maintenance.
    let uzse = Cal::uzbekistan();
    assert_eq!(next(&uzse, day(2022, 4, 29)), day(2022, 5, 6));
    assert_eq!(next(&uzse, day(2022, 5, 6)), day(2022, 5, 7));
    assert_eq!(next(&uzse, day(2022, 5, 7)), day(2022, 5, 10));

    let bank = Cal::russia_settlement();
    let exchange = Cal::russia_moex();
    // MOEX n33651 and n34329 supersede the 2021 advance holiday list.
    assert_eq!(next(&exchange, day(2021, 5, 7)), day(2021, 5, 10));
    assert_eq!(next(&exchange, day(2021, 6, 11)), day(2021, 6, 14));
    // In 2025 the substitutes for 23 February and 8 March moved to 8 May and 13 June.
    for (before, after) in [
        (day(2025, 2, 21), day(2025, 2, 24)),
        (day(2025, 3, 7), day(2025, 3, 10)),
    ] {
        assert_eq!(next(&bank, before), after);
        assert_eq!(next(&exchange, before), after);
    }
    assert_eq!(next(&bank, day(2025, 5, 7)), day(2025, 5, 12));
    assert_eq!(next(&exchange, day(2025, 5, 7)), day(2025, 5, 8));
    assert_eq!(next(&bank, day(2025, 6, 11)), day(2025, 6, 16));
    assert_eq!(next(&exchange, day(2025, 6, 11)), day(2025, 6, 13));
}
