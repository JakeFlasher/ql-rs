use ql_time::{BitsetCalendar, BusinessDayConvention, Date};

fn date(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}

#[test]
fn nyse_historical_closures_observance_and_reopenings() {
    let c = BitsetCalendar::us_nyse();
    for (y, m, d, open) in [
        (1906, 4, 13, true), // Good Friday exceptions
        (1907, 3, 29, true),
        (1927, 6, 13, false), // Lindbergh parade
        (1928, 11, 22, true), // Thanksgiving moved from last to fourth Thursday
        (1928, 11, 29, false),
        (1929, 11, 1, false),
        (1940, 11, 21, false),
        (1940, 11, 28, true),
        (1945, 8, 15, false),
        (1945, 8, 16, false),
        (1951, 12, 24, true), // early close
        (1953, 2, 12, false),
        (1953, 10, 12, false),
        (1953, 11, 11, false),
        (1954, 2, 12, true),
        (1954, 10, 12, true),
        (1954, 11, 11, true),
        (1958, 2, 21, true), // Saturday observance
        (1959, 5, 29, true),
        (1959, 7, 3, false),
        (1964, 5, 29, false),
        (1970, 5, 29, true),
    ] {
        let day = date(y, m, d);
        assert_eq!(c.is_business_day(day), open, "{day:?}");
    }
    for (closed, before, after) in [
        (date(1914, 8, 3), date(1914, 7, 30), date(1914, 11, 30)),
        (date(1933, 3, 8), date(1933, 3, 3), date(1933, 3, 15)),
    ] {
        assert_eq!(c.adjust(closed, BusinessDayConvention::Preceding), before);
        assert_eq!(c.adjust(closed, BusinessDayConvention::Following), after);
    }
}

#[test]
fn nyse_elections_are_the_tuesday_after_the_first_monday() {
    let nyse = BitsetCalendar::us_nyse();
    for year in [1904, 1910, 1921, 1927, 1932, 1938, 1949, 1955, 1960, 1966] {
        assert!(nyse.is_business_day(date(year, 11, 1)), "{year}");
        let election = date(year, 11, 8);
        for (roll, day) in [
            (BusinessDayConvention::Preceding, 7),
            (BusinessDayConvention::Following, 9),
        ] {
            assert_eq!(nyse.adjust(election, roll), date(year, 11, day));
        }
    }
}

#[test]
fn nyse_and_sofr_have_distinct_observance_and_special_closures() {
    let (nyse, sofr) = (BitsetCalendar::us_nyse(), BitsetCalendar::us_sofr());
    for (y, m, d, ny, sf) in [
        (1968, 2, 12, false, true),
        (1968, 6, 5, true, true), // before Wednesday closures
        (1968, 6, 12, false, true),
        (1968, 7, 3, true, true), // four-day weeks with a holiday
        (1968, 9, 4, true, true),
        (1968, 11, 6, true, true),
        (1968, 11, 11, false, false),
        (1968, 11, 13, true, true),
        (1968, 11, 20, false, true),
        (1968, 11, 27, true, true),
        (1976, 11, 2, false, true), // presidential election
        (1984, 11, 6, true, true),
        (1997, 1, 20, true, false), // MLK: SOFR rule predates NYSE rule
        (1998, 1, 19, false, false),
        (2001, 9, 11, false, true),
        (2001, 9, 12, false, false),
        (2021, 6, 18, true, true),
        (2022, 6, 20, false, false),
        (2021, 12, 31, true, true), // Saturday New Year does not move to Friday
        (2023, 11, 10, true, true), // Saturday Veterans Day
        (2024, 10, 14, true, false), // Columbus Day
        (2025, 1, 9, false, true),  // Carter funeral
    ] {
        let day = date(y, m, d);
        assert_eq!(
            (nyse.is_business_day(day), sofr.is_business_day(day)),
            (ny, sf),
            "{day:?}"
        );
    }
    assert_eq!(
        nyse.adjust(date(2001, 9, 11), BusinessDayConvention::Following),
        date(2001, 9, 17),
    );
    let legacy = BitsetCalendar::us_federal();
    assert_eq!(legacy.name(), "US-SOFR");
    assert!(!legacy.is_business_day(date(2021, 12, 31)));
    assert!(!legacy.is_business_day(date(2021, 6, 18)));
    assert!(legacy.is_business_day(date(2018, 12, 5)));
}

#[test]
fn target_transitions_and_london_moved_holidays() {
    let target = BitsetCalendar::target();
    for (y, m, d, open) in [
        (1999, 4, 2, true),
        (2000, 4, 21, false), // Good Friday
        (1998, 12, 31, false),
        (2001, 12, 31, false),
        (2002, 12, 31, true),
        (1997, 5, 1, true),
        (2000, 5, 1, false),
    ] {
        assert_eq!(target.is_business_day(date(y, m, d)), open);
    }
    let uk = BitsetCalendar::uk_settlement();
    for (y, m, d, open) in [
        (1999, 12, 31, false),
        (2011, 4, 29, false),
        (2020, 5, 4, true),
        (2020, 5, 8, false),
        (2022, 5, 30, true),
        (2022, 6, 2, false),
        (2022, 6, 3, false),
        (2022, 9, 19, false),
        (2023, 5, 8, false),
    ] {
        assert_eq!(uk.is_business_day(date(y, m, d)), open);
    }
}

#[test]
fn jakarta_announced_weekday_closures_and_eid_settlement() {
    use ql_time::{BitsetCalendar, BusinessDayConvention, Date, Period, Weekday};
    let c = BitsetCalendar::indonesia_idx();
    let start = Date::from_ymd(2027, 1, 1).unwrap();
    let closures = [
        101, 105, 205, 308, 309, 310, 311, 312, 315, 325, 326, 506, 517, 518, 519, 520, 601, 817,
        1224, 1231,
    ];
    for n in 0..365 {
        let date = start.add_days(n);
        let (_, m, d) = date.ymd();
        let open = !matches!(date.weekday(), Weekday::Saturday | Weekday::Sunday)
            && !closures.contains(&(u16::from(m) * 100 + u16::from(d)));
        assert_eq!(c.is_business_day(date), open, "{date:?}");
    }
    assert_eq!(
        c.try_advance(
            Date::from_ymd(2027, 3, 5).unwrap(),
            Period::Days(2),
            BusinessDayConvention::Following,
            false
        )
        .unwrap(),
        Date::from_ymd(2027, 3, 17).unwrap()
    );
}

#[test]
fn sydney_bank_holidays_are_not_asx_trading_holidays() {
    use ql_time::{BitsetCalendar, BusinessDayConvention, Date, Period};
    let d = |y, m, k| Date::from_ymd(y, m, k).unwrap();
    let (bank, asx) = (
        BitsetCalendar::australia_settlement(),
        BitsetCalendar::australia_asx(),
    );
    for day in [
        d(2004, 4, 26),
        d(2007, 9, 7),
        d(2011, 4, 26),
        d(2026, 4, 27),
        d(2027, 4, 26),
        d(2027, 8, 2),
        d(2027, 10, 4),
    ] {
        assert!(
            !bank.is_business_day(day) && asx.is_business_day(day),
            "{day:?}"
        );
    }
    assert!(bank.is_business_day(d(2021, 4, 26)));
    for c in [&bank, &asx] {
        for day in [d(2022, 9, 22), d(2027, 12, 28), d(2027, 3, 29)] {
            assert!(!c.is_business_day(day));
        }
    }
    assert_eq!(
        bank.try_advance(
            d(2026, 4, 24),
            Period::Days(1),
            BusinessDayConvention::Following,
            false
        )
        .unwrap(),
        d(2026, 4, 28)
    );
}

#[test]
fn nse_clearing_uses_published_annual_closures_not_only_fixed_holidays() {
    use ql_time::{BitsetCalendar, BusinessDayConvention, Date, Period};
    let c = BitsetCalendar::india_nse();
    let d = |y, m, k| Date::from_ymd(y, m, k).unwrap();
    // 2015 annual bank closing and Mahavir Jayanti followed by Good Friday.
    for day in [
        d(2015, 4, 1),
        d(2015, 4, 2),
        d(2015, 4, 3),
        d(2015, 7, 1),
        d(2016, 2, 19),
        d(2016, 3, 24),
    ] {
        assert!(!c.is_business_day(day));
    }
    assert_eq!(
        c.try_advance(
            d(2015, 3, 31),
            Period::Days(1),
            BusinessDayConvention::Following,
            false
        )
        .unwrap(),
        d(2015, 4, 6)
    );
}
