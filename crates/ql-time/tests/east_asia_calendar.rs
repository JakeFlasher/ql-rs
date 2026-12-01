use ql_time::{BitsetCalendar, BusinessDayConvention as Bdc, Date, Period};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn open_count_1901_2155(cal: &BitsetCalendar) -> u32 {
    let lo = d(1901, 1, 1).days();
    let hi = d(2155, 12, 31).days();
    (lo..=hi)
        .map(|day| u32::from(cal.is_business_day(Date::from_days(day))))
        .sum()
}

#[test]
fn east_and_southeast_asia_calendars_match_reference_open_day_totals() {
    let expected = [
        (
            BitsetCalendar::china_sse(),
            "Shanghai stock exchange",
            64_669,
        ),
        (
            BitsetCalendar::china_ib(),
            "China inter bank market",
            64_818,
        ),
        (
            BitsetCalendar::hong_kong_hkex(),
            "Hong Kong stock exchange",
            64_542,
        ),
        (
            BitsetCalendar::singapore_sgx(),
            "Singapore exchange",
            65_367,
        ),
        (
            BitsetCalendar::south_korea_settlement(),
            "South-Korean settlement",
            64_123,
        ),
        (
            BitsetCalendar::south_korea_krx(),
            "South-Korea exchange",
            63_866,
        ),
        (
            BitsetCalendar::malaysia_klse(),
            "Kuala Lumpur stock exchange",
            65_364,
        ),
        (
            BitsetCalendar::philippines_pse(),
            "Philippine stock exchange",
            63_890,
        ),
        (
            BitsetCalendar::thailand_set(),
            "Thailand stock exchange",
            63_260,
        ),
    ];
    for (cal, name, count) in expected {
        assert_eq!(cal.name(), name);
        assert_eq!(open_count_1901_2155(&cal), count, "mismatch for {name}");
    }
}

#[test]
fn china_sse_vs_interbank_working_weekends_and_golden_week_rolls() {
    let sse = BitsetCalendar::china_sse();
    let ib = BitsetCalendar::china_ib();
    for weekend_workday in [
        d(2024, 2, 4),
        d(2024, 2, 18),
        d(2025, 1, 26),
        d(2026, 2, 14),
        d(2027, 1, 31),
    ] {
        assert!(!sse.is_business_day(weekend_workday));
        assert!(ib.is_business_day(weekend_workday));
    }
    // Pre-2008 fixed Golden Week rule vs tabulated modern schedule.
    assert!(!sse.is_business_day(d(2007, 5, 4)));
    assert!(!sse.is_business_day(d(2007, 10, 4)));
    assert_eq!(
        sse.try_advance(d(2024, 9, 30), Period::Days(1), Bdc::Following, false)
            .unwrap(),
        d(2024, 10, 8)
    );
    assert_eq!(ib.business_days_between(d(2024, 2, 2), d(2024, 2, 19)), 8);
    assert_eq!(sse.business_days_between(d(2024, 2, 2), d(2024, 2, 19)), 5);
}

#[test]
fn hong_kong_singapore_and_korea_substitution_and_year_end_rules() {
    let hk = BitsetCalendar::hong_kong_hkex();
    // 2020-12-26 is Saturday; Dec 27 is Sunday, so Dec 27 is not Monday/Tuesday,
    // whereas in 2021 Dec 25 is Saturday, Dec 26 Sunday, Dec 27 Monday (closed).
    assert!(!hk.is_business_day(d(2021, 12, 27)));
    // 2023-07-01 is Saturday: HKEX does not observe Saturday holidays on Friday.
    assert!(hk.is_business_day(d(2023, 6, 30)));
    // 2018-07-01 is Sunday: observed on Monday Jul 2.
    assert!(!hk.is_business_day(d(2018, 7, 2)));

    let sgx = BitsetCalendar::singapore_sgx();
    // 2026-08-09 National Day is Sunday -> Monday Aug 10 closed.
    assert!(!sgx.is_business_day(d(2026, 8, 10)));

    let kr_set = BitsetCalendar::south_korea_settlement();
    let krx = BitsetCalendar::south_korea_krx();
    // Constitution Day (Jul 17): open 2008..=2025, reinstated 2026+.
    assert!(kr_set.is_business_day(d(2025, 7, 17)));
    assert!(!kr_set.is_business_day(d(2026, 7, 17)));
    // KRX closes the last weekday of December (2023-12-31 Sunday -> Fri Dec 29 closed)
    // and special closures 2016-05-06 / 2017-10-02 while settlement stays open on Dec 29.
    assert!(kr_set.is_business_day(d(2023, 12, 29)));
    assert!(!krx.is_business_day(d(2023, 12, 29)));
    assert!(!krx.is_business_day(d(2016, 5, 6)));
    assert!(!krx.is_business_day(d(2017, 10, 2)));
}

#[test]
fn asean_proclamations_and_songkran_suspension() {
    let klse = BitsetCalendar::malaysia_klse();
    assert!(klse.is_business_day(d(2009, 9, 16)));
    assert!(!klse.is_business_day(d(2010, 9, 16)));

    let pse = BitsetCalendar::philippines_pse();
    // Proclaimed working days overriding recurring holidays.
    assert!(pse.is_business_day(d(2021, 12, 31)));
    assert!(pse.is_business_day(d(2023, 11, 30)));
    assert!(pse.is_business_day(d(2024, 8, 21)));
    assert!(!pse.is_business_day(d(2022, 11, 30)));

    let set = BitsetCalendar::thailand_set();
    // Songkran April closure was suspended in 2020.
    assert!(set.is_business_day(d(2020, 4, 13)));
    assert!(set.is_business_day(d(2020, 4, 14)));
    assert!(set.is_business_day(d(2020, 4, 15)));
    assert!(!set.is_business_day(d(2021, 4, 13)));
}
