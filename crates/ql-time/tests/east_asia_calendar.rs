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
            64_678,
        ),
        (
            BitsetCalendar::china_ib(),
            "China inter bank market",
            64_827,
        ),
        (
            BitsetCalendar::hong_kong_hkex(),
            "Hong Kong stock exchange",
            64_529,
        ),
        (
            BitsetCalendar::singapore_sgx(),
            "Singapore exchange",
            65_333,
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
            65_363,
        ),
        (
            BitsetCalendar::philippines_pse(),
            "Philippine stock exchange",
            63_887,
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
    // The new festival holidays began in 2008. CSI index 000001 has turnover
    // on every weekday below through 2007.
    for (m, day) in [(4, 4), (6, 9), (9, 15)] {
        for year in 2004..=2007 {
            let date = d(year, m, day);
            assert_eq!(sse.is_business_day(date), !date.is_weekend(), "{date}");
        }
        assert!(!sse.is_business_day(d(2008, m, day)));
    }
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
    let payments = BitsetCalendar::hong_kong_settlement();
    for day in [d(2008, 8, 22), d(2023, 9, 1), d(2023, 9, 8), d(2024, 9, 6)] {
        assert!(payments.is_business_day(day));
        assert!(!hk.is_business_day(day));
    }
    // A shortened session, severe weather after the 2024 rule change, and a trading half-day.
    for day in [d(2022, 11, 2), d(2025, 9, 24), d(2026, 2, 16)] {
        assert!(hk.is_business_day(day));
    }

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
fn singapore_uses_observed_holidays_and_actual_trading_fridays() {
    let sgx = BitsetCalendar::singapore_sgx();
    for (date, open) in [
        (d(2008, 10, 27), false),
        (d(2008, 10, 28), true),
        (d(2009, 11, 16), true),
        (d(2010, 1, 15), true),
        (d(2010, 2, 15), false),
        (d(2010, 2, 16), false),
        (d(2011, 12, 26), false),
        (d(2014, 10, 22), false),
        (d(2014, 10, 23), true),
        (d(2015, 8, 7), false),
        (d(2015, 9, 11), false),
        (d(2016, 7, 6), false),
        (d(2017, 1, 30), false),
        (d(2018, 2, 16), false),
        (d(2020, 7, 10), false), // general election
        // SGX daily acquisition notice SG260320OTHRHQSO. Hari Raya was on Saturday.
        (d(2026, 3, 20), true),
    ] {
        assert_eq!(sgx.is_business_day(date), open, "{date}");
    }
    assert_eq!(
        sgx.try_advance(d(2020, 7, 9), Period::Days(1), Bdc::Following, false),
        Ok(d(2020, 7, 13))
    );
}

#[test]
fn jakarta_revised_holidays_and_indian_clearing_days() {
    let idx = BitsetCalendar::indonesia_idx();
    // IDX Peng-00090/BEI.POP/04-2022 and Peng-00149/BEI.POP/08-2025.
    for (before, next) in [
        (d(2022, 4, 28), d(2022, 5, 9)),
        (d(2025, 8, 15), d(2025, 8, 19)),
    ] {
        assert!(idx.is_business_day(before));
        assert_eq!(
            idx.try_advance(before, Period::Days(1), Bdc::Following, false),
            Ok(next)
        );
    }
    // NCL/CMPT/70039 retained the September 5 settlement holiday on moving
    // the public holiday. NCL/CMPT/72224 added January 15 for local elections.
    let clearing = BitsetCalendar::india_nse();
    assert_eq!(
        clearing.try_advance(d(2025, 9, 4), Period::Days(1), Bdc::Following, false),
        Ok(d(2025, 9, 9))
    );
    assert!(!clearing.is_business_day(d(2026, 1, 15)));
    assert!(!clearing.is_business_day(d(2026, 4, 1)));
    // Capital Market Segment settlement holidays, NCL/CMPT/78129 (22 December 2026).
    let days = [
        126, 219, 310, 322, 326, 401, 407, 414, 415, 419, 517, 520, 616, 1029,
    ];
    for offset in 0..365 {
        let day = d(2027, 1, 1).add_days(offset);
        let md = u16::from(day.month()) * 100 + u16::from(day.day());
        assert_eq!(
            clearing.is_business_day(day),
            !day.is_weekend() && !days.contains(&md),
            "{day}"
        );
    }
}

#[test]
fn asean_proclamations_and_songkran_suspension() {
    let klse = BitsetCalendar::malaysia_klse();
    assert!(klse.is_business_day(d(2009, 9, 16)));
    assert!(!klse.is_business_day(d(2010, 9, 16)));
    // Wesak and the King's Birthday closed both June 1 and 2.
    assert_eq!(
        klse.try_advance(d(2026, 5, 29), Period::Days(1), Bdc::Following, false),
        Ok(d(2026, 6, 3))
    );

    let pse = BitsetCalendar::philippines_pse();
    // PSE CN 2020-0002 suspended trading and settlement during the Taal eruption.
    assert_eq!(
        pse.try_advance(d(2020, 1, 10), Period::Days(1), Bdc::Following, false),
        Ok(d(2020, 1, 14))
    );
    // Proclaimed working days overriding recurring holidays.
    assert!(pse.is_business_day(d(2021, 12, 31)));
    assert!(pse.is_business_day(d(2023, 11, 30)));
    assert!(pse.is_business_day(d(2024, 8, 21)));
    assert!(!pse.is_business_day(d(2022, 11, 30)));
    // Proclamation No. 1427, special non-working days for 2027.
    assert!(!pse.is_business_day(d(2027, 11, 2)));
    assert!(!pse.is_business_day(d(2027, 12, 24)));
    assert!(pse.is_business_day(d(2027, 2, 25)));

    let set = BitsetCalendar::thailand_set();
    // Songkran April closure was suspended in 2020.
    assert!(set.is_business_day(d(2020, 4, 13)));
    assert!(set.is_business_day(d(2020, 4, 14)));
    assert!(set.is_business_day(d(2020, 4, 15)));
    assert!(!set.is_business_day(d(2021, 4, 13)));
}
