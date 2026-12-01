use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, IsraelMarket, NewZealandMarket, Period,
    RussiaMarket, SaudiArabiaMarket, TimeError, UzbekistanMarket, Weekday, islamic_holidays,
};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn fnv1a_and_open_count(cal: &BitsetCalendar, start: Date, end: Date) -> (u32, u64) {
    let mut hash = 14695981039346656037u64;
    let mut open_count = 0u32;
    for s in start.days()..=end.days() {
        let open = cal.is_business_day(Date::from_days(s));
        open_count += u32::from(open);
        hash = (hash ^ u64::from(open)).wrapping_mul(1099511628211);
    }
    (open_count, hash)
}

#[test]
fn nine_calendars_match_cpp_quantlib_2bcbddf_counts_and_bit_hashes() {
    let d1901 = d(1901, 1, 1);
    let d1901_jan22 = d(1901, 1, 22);
    let d2012 = d(2012, 1, 1);
    let d2155 = d(2155, 12, 31);

    let expected = [
        (
            BitsetCalendar::new_zealand(NewZealandMarket::Wellington),
            "New Zealand (Wellington)",
            d1901,
            63_757,
            13945638095070195688u64,
            96u8,
        ),
        (
            BitsetCalendar::new_zealand(NewZealandMarket::Auckland),
            "New Zealand (Auckland)",
            d1901,
            63_757,
            11403977013597219894,
            96,
        ),
        (
            BitsetCalendar::new_zealand(NewZealandMarket::Nzfma),
            "New Zealand (NZFMA)",
            d1901,
            63_762,
            6422287916166634869,
            96,
        ),
        (
            BitsetCalendar::south_africa(),
            "South Africa",
            d1901,
            63_861,
            5162451132707476712,
            96,
        ),
        (
            BitsetCalendar::botswana(),
            "Botswana",
            d1901,
            63_503,
            4823174499179274968,
            96,
        ),
        (
            BitsetCalendar::russia(RussiaMarket::Settlement),
            "Russian settlement",
            d1901,
            64_034,
            18411855449374474485,
            96,
        ),
        (
            BitsetCalendar::russia(RussiaMarket::Moex),
            "Moscow exchange",
            d2012,
            36_694,
            2529092981338296043,
            96,
        ),
        (
            BitsetCalendar::turkey(),
            "Turkey",
            d1901,
            65_169,
            13761143546112308818,
            96,
        ),
        (
            BitsetCalendar::uzbekistan_market(UzbekistanMarket::Uzse),
            "Uzbekistan Stock Exchange",
            d1901,
            65_230,
            2883280236942340077,
            96,
        ),
        (
            BitsetCalendar::israel(IsraelMarket::Settlement),
            "Tel Aviv stock exchange",
            d1901_jan22,
            65_851,
            2791286850078678416,
            96,
        ),
        (
            BitsetCalendar::israel(IsraelMarket::Tase),
            "Tel Aviv stock exchange",
            d1901_jan22,
            65_851,
            2791286850078678416,
            96,
        ),
        (
            BitsetCalendar::israel(IsraelMarket::Shir),
            "SHIR fixing calendar",
            d1901_jan22,
            64_897,
            6448199810976847540,
            96,
        ),
        (
            BitsetCalendar::israel(IsraelMarket::Telbor),
            "Telbor fixing calendar",
            d1901_jan22,
            65_278,
            980840525277599833,
            96,
        ),
        (
            BitsetCalendar::saudi_arabia(SaudiArabiaMarket::Tadawul),
            "Tadawul",
            d1901,
            65_923,
            6404421821595441636,
            48,
        ),
    ];

    for (cal, name, start, exp_open, exp_hash, exp_wmask) in expected {
        assert_eq!(cal.name(), name);
        assert_eq!(cal.weekend_mask(), exp_wmask, "weekend_mask for {name}");
        let (open, hash) = fnv1a_and_open_count(&cal, start, d2155);
        assert_eq!(open, exp_open, "open count mismatch for {name}");
        assert_eq!(hash, exp_hash, "date-by-date hash mismatch for {name}");
    }

    // Moon-sighting Islamic holiday tables over 1901..=2155.
    let mut h_fitr = 14695981039346656037u64;
    let mut h_adha = 14695981039346656037u64;
    let mut c_fitr = 0u32;
    let mut c_adha = 0u32;
    for s in d1901.days()..=d2155.days() {
        let dt = Date::from_days(s);
        let fitr = islamic_holidays::is_eid_al_fitr(dt);
        let adha = islamic_holidays::is_eid_al_adha(dt);
        c_fitr += u32::from(fitr);
        c_adha += u32::from(adha);
        h_fitr = (h_fitr ^ u64::from(fitr)).wrapping_mul(1099511628211);
        h_adha = (h_adha ^ u64::from(adha)).wrapping_mul(1099511628211);
    }
    assert_eq!((c_fitr, h_fitr), (16, 3125384873572445991));
    assert_eq!((c_adha, h_adha), (16, 3056154691875452521));
}

#[test]
fn weekend_transitions_working_weekends_and_anniversary_cutoffs() {
    // Israel TASE switches from Fri/Sat weekend to Sat/Sun weekend on Monday 2026-01-05.
    let tase = BitsetCalendar::israel_tase();
    assert!(!tase.is_business_day(d(2026, 1, 2))); // Friday before switch: weekend
    assert!(!tase.is_business_day(d(2026, 1, 3))); // Saturday: weekend
    assert!(tase.is_business_day(d(2026, 1, 4))); // Sunday before switch: business day
    assert!(tase.is_business_day(d(2026, 1, 9))); // First Friday after switch: business day
    assert!(!tase.is_business_day(d(2026, 1, 11))); // First Sunday after switch: weekend

    // Saudi Arabia Tadawul switches from Thu/Fri to Fri/Sat weekend on 2013-06-29.
    let sa = BitsetCalendar::saudi_arabia_tadawul();
    assert!(!sa.is_business_day(d(2013, 6, 27))); // Last Thursday weekend
    assert!(!sa.is_business_day(d(2013, 6, 28))); // Friday weekend
    assert!(!sa.is_business_day(d(2013, 6, 29))); // First Saturday weekend
    assert!(sa.is_business_day(d(2013, 6, 30))); // Sunday open
    assert!(sa.is_business_day(d(2013, 7, 4))); // First Thursday open
    assert!(sa.is_weekend(Weekday::Friday));
    assert!(sa.is_weekend(Weekday::Saturday));
    assert!(!sa.is_weekend(Weekday::Sunday));
    // Out-of-range (> 2155) respects Tadawul's Fri/Sat weekend_mask.
    assert!(!sa.is_business_day(d(2160, 1, 4))); // Friday in 2160
    assert!(!sa.is_business_day(d(2160, 1, 5))); // Saturday in 2160
    assert!(sa.is_business_day(d(2160, 1, 6))); // Sunday in 2160

    // NZFMA closes Wellington & Auckland Anniversary Days through 2025, open from 2026.
    let wlg = BitsetCalendar::new_zealand_wellington();
    let akl = BitsetCalendar::new_zealand_auckland();
    let nzfma = BitsetCalendar::new_zealand_nzfma();
    assert!(!nzfma.is_business_day(d(2025, 1, 20)));
    assert!(!nzfma.is_business_day(d(2025, 1, 27)));
    assert!(!wlg.is_business_day(d(2026, 1, 19)));
    assert!(!akl.is_business_day(d(2026, 1, 26)));
    assert!(nzfma.is_business_day(d(2026, 1, 19)));
    assert!(nzfma.is_business_day(d(2026, 1, 26)));

    // MOEX working Saturdays/Sundays override weekends while settlement stays closed.
    let ru_set = BitsetCalendar::russia_settlement();
    let moex = BitsetCalendar::russia_moex();
    for wd in [d(2012, 3, 11), d(2016, 2, 20), d(2018, 12, 29)] {
        assert!(!ru_set.is_business_day(wd));
        assert!(moex.is_business_day(wd));
    }
}

#[test]
fn null_calendar_weekends_only_and_bespoke_custom_weekends() {
    let d1901 = d(1901, 1, 1);
    let d2155 = d(2155, 12, 31);

    let null = BitsetCalendar::null_calendar();
    assert_eq!(null.name(), "Null");
    assert_eq!(null.weekend_mask(), 0);
    assert_eq!(
        fnv1a_and_open_count(&null, d1901, d2155),
        (93_137, 17131345748820804956)
    );
    // Out-of-range dates (including weekends before 1900 and after 2155) are open.
    for out_of_range in [d(1850, 1, 5), d(1850, 1, 6), d(2200, 1, 4), d(2200, 1, 5)] {
        assert!(null.is_business_day(out_of_range));
    }
    assert_eq!(
        null.business_days_between(d(2200, 1, 1), d(2200, 1, 15)),
        14
    );
    assert_eq!(
        null.try_advance(d(2200, 1, 4), Period::Days(2), Bdc::Following, false)
            .unwrap(),
        d(2200, 1, 6)
    );

    let wo = BitsetCalendar::weekends_only();
    assert_eq!(wo.name(), "weekends only");
    assert_eq!(
        fnv1a_and_open_count(&wo, d1901, d2155),
        (66_527, 10176145158971061758)
    );

    let mut bespoke = BitsetCalendar::bespoke("FriSatBespoke")
        .with_weekend(Weekday::Friday)
        .with_weekend(Weekday::Saturday);
    assert_eq!(
        fnv1a_and_open_count(&bespoke, d1901, d2155),
        (66_527, 9653722763268530710)
    );
    // Add holiday on Sunday and open an exceptional Friday inside 1900..=2155.
    bespoke.add_holiday(d(2025, 3, 2)).unwrap();
    bespoke.remove_holiday(d(2025, 3, 7)).unwrap();
    assert!(!bespoke.is_business_day(d(2025, 3, 2)));
    assert!(bespoke.is_business_day(d(2025, 3, 7)));

    // Joint calendars combine weekend_mask for out-of-range queries.
    let joint_hols = bespoke.join_holidays(&wo, "Fri-Sat-Sun closed");
    let joint_bus = bespoke.join_business_days(&wo, "Only Sat closed");
    assert!(!joint_hols.is_business_day(d(2200, 1, 3))); // Friday
    assert!(!joint_hols.is_business_day(d(2200, 1, 4))); // Saturday
    assert!(!joint_hols.is_business_day(d(2200, 1, 5))); // Sunday
    assert!(joint_hols.is_business_day(d(2200, 1, 6))); // Monday
    assert_eq!(
        joint_hols.business_days_between(d(2200, 1, 3), d(2200, 1, 17)),
        8
    );

    assert!(joint_bus.is_business_day(d(2200, 1, 3))); // Friday open in WeekendsOnly
    assert!(!joint_bus.is_business_day(d(2200, 1, 4))); // Saturday closed in both
    assert!(joint_bus.is_business_day(d(2200, 1, 5))); // Sunday open in FriSatBespoke
    assert_eq!(
        joint_bus.business_days_between(d(2200, 1, 3), d(2200, 1, 17)),
        12
    );

    // Entirely closed calendar fails cleanly without hanging.
    let all_closed = BitsetCalendar::with_weekend_mask("Closed", 0x7f);
    assert_eq!(
        all_closed.try_adjust(d(2025, 6, 1), Bdc::Following),
        Err(TimeError::OutOfRange)
    );
}
