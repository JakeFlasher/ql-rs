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
    // Deutsche Börse 2026 calendar. Both the 24th and 31st are settlement-only.
    let ny = d(2026, 12, 31);
    let mut xetra = C::european(M::Xetra);
    assert!(!xetra.is_business_day(ny));
    assert!(!C::european(M::Eurex).is_business_day(ny));
    assert!(C::european(M::GermanSettlement).is_business_day(ny));
    let last_session = d(2026, 12, 30);
    assert!(xetra.is_business_day(last_session));
    xetra.add_holiday(last_session).unwrap();
    assert!(!xetra.is_business_day(last_session));
    assert!(C::european(M::Xetra).is_business_day(last_session));
    let saturday = d(2026, 12, 19);
    traded.remove_holiday(saturday).unwrap();
    assert!(traded.is_business_day(saturday));
    assert_eq!(
        traded.remove_holiday(C::END.add_days(1)),
        Err(CalendarMaskError::OutOfRange)
    );
}

#[test]
fn vienna_started_holiday_trading_in_2019() {
    let vienna = C::european(M::ViennaExchange);
    let at = C::european(M::AustrianSettlement);
    // Wiener Börse ATX calendars and the 2019 holiday trading announcement.
    for (before, after) in [
        (d(2017, 1, 6), d(2020, 1, 6)),
        (d(2018, 5, 10), d(2019, 5, 30)),
        (d(2018, 5, 31), d(2019, 6, 20)),
        (d(2018, 8, 15), d(2019, 8, 15)),
        (d(2018, 11, 1), d(2019, 11, 1)),
        (d(2017, 12, 8), d(2020, 12, 8)),
    ] {
        assert!(!vienna.is_business_day(before), "{before}");
        assert!(vienna.is_business_day(after), "{after}");
        assert!(!at.is_business_day(before) && !at.is_business_day(after));
    }
    for (y, sessions) in [(2017, 247), (2018, 247), (2019, 252)] {
        assert_eq!(
            vienna.business_days_between(d(y, 1, 1), d(y + 1, 1, 1)),
            sessions
        );
    }
}

#[test]
fn german_and_austrian_banking_days_and_exchange_trading_differ() {
    let at = C::european(M::AustrianSettlement);
    let vienna = C::european(M::ViennaExchange);
    let german = C::european(M::GermanSettlement);
    // OeNB bank holidays and Vienna Stock Exchange additional holiday trading days.
    assert!(!at.is_business_day(d(2025, 12, 24)));
    assert!(at.is_business_day(d(2026, 4, 3)));
    assert!(!vienna.is_business_day(d(2026, 4, 3)));
    // Vienna's June 2022 and May 2023 ATX close series bracket the change.
    assert!(!vienna.is_business_day(d(2022, 6, 6)));
    for whit in [
        d(2023, 5, 29),
        d(2024, 5, 20),
        d(2025, 6, 9),
        d(2026, 5, 25),
        d(2027, 5, 17),
    ] {
        assert!(vienna.is_business_day(whit));
        assert!(!at.is_business_day(whit));
    }
    // FWB trading calendars. The 2017 Reformation centenary was a nationwide holiday.
    assert!(!german.is_business_day(d(2017, 10, 31)));
    assert!(german.is_business_day(d(2018, 10, 31)));
    for market in [M::Xetra, M::Frankfurt] {
        let c = C::european(market);
        for date in [
            d(2007, 5, 28),
            d(2014, 10, 3),
            d(2017, 10, 31),
            d(2021, 5, 24),
            d(2025, 12, 31),
            d(2027, 12, 31),
        ] {
            assert!(!c.is_business_day(date), "{market:?} {date}");
        }
        for date in [
            d(2013, 10, 3),
            d(2022, 6, 6),
            d(2025, 10, 3),
            d(2026, 5, 25),
        ] {
            assert!(c.is_business_day(date), "{market:?} {date}");
        }
    }
    let euwax = C::european(M::Euwax);
    assert!(euwax.is_business_day(d(2026, 5, 25)));
    assert!(!euwax.is_business_day(d(2026, 12, 31)));
}

#[test]
fn exchange_only_closures_preserve_bank_and_public_dates() {
    let pl = C::european(M::PolishSettlement);
    let gpw = C::european(M::WarsawExchange);
    for good_friday in [
        d(2023, 4, 7),
        d(2024, 3, 29),
        d(2025, 4, 18),
        d(2026, 4, 3),
        d(2027, 3, 26),
    ] {
        assert!(pl.is_business_day(good_friday));
        assert!(!gpw.is_business_day(good_friday));
    }
    let ro = C::european(M::RomanianPublic);
    let bvb = C::european(M::BucharestExchange);
    for year in [2020, 2021, 2025, 2026] {
        for day in [24, 31] {
            assert!(ro.is_business_day(d(year, 12, day)));
            assert!(!bvb.is_business_day(d(year, 12, day)));
        }
    }
    let prague = C::european(M::PragueExchange);
    let banking = C::czech_settlement();
    for year in [2020, 2021, 2024, 2025, 2026, 2027] {
        assert!(!prague.is_business_day(d(year, 12, 31)));
        assert!(banking.is_business_day(d(year, 12, 31)));
    }
    let ice = C::european(M::IcelandExchange);
    for year in 2024..=2027 {
        assert!(!ice.is_business_day(d(year, 12, 24)));
        assert!(!ice.is_business_day(d(year, 12, 31)));
    }
}

#[test]
fn bratislava_follows_the_published_schedule_through_temporary_2026_changes() {
    let c = C::european(M::BratislavaExchange);
    // Exchange trading days and monthly statistics, including the September 2025 sessions.
    assert!(c.is_business_day(d(2018, 12, 31)));
    assert!(!c.is_business_day(d(2019, 12, 31)));
    assert!(c.is_business_day(d(2025, 9, 1)));
    assert!(c.is_business_day(d(2025, 11, 17)));
    for (year, closed) in [
        (2026, &[101, 106, 403, 406, 501, 1224, 1225, 1231][..]),
        (2027, &[101, 106, 326, 329, 705, 915, 1101, 1224, 1231][..]),
    ] {
        for i in 0..365 {
            let date = d(year, 1, 1).add_days(i);
            let md = u16::from(date.month()) * 100 + u16::from(date.day());
            assert_eq!(
                c.is_business_day(date),
                !date.is_weekend() && !closed.contains(&md),
                "{date}"
            );
        }
    }
}

#[test]
fn skopje_and_belgrade_include_nontrading_days_for_operational_reasons() {
    // The MSE daily trading lists supersede generic estimates for both Eid holidays.
    let mse = C::european(M::MacedonianExchange);
    for date in [
        d(2020, 5, 25),
        d(2023, 12, 29),
        d(2025, 3, 31),
        d(2026, 5, 29),
        d(2027, 3, 9),
    ] {
        assert!(!mse.is_business_day(date), "{date}");
    }
    for date in [d(2026, 5, 27), d(2027, 3, 10), d(2027, 5, 17)] {
        assert!(mse.is_business_day(date), "{date}");
    }
    let belex = C::european(M::BelgradeExchange);
    assert!(belex.is_business_day(d(2020, 12, 31)));
    assert!(!belex.is_business_day(d(2021, 12, 31)));
    for (start, next) in [
        (d(2022, 12, 29), d(2023, 1, 9)),
        (d(2024, 1, 5), d(2024, 1, 9)),
        (d(2024, 12, 30), d(2025, 1, 8)),
        // Decision 01/1 no. 3320/25 added a Monday closure for the depository move.
        (d(2025, 11, 7), d(2025, 11, 12)),
        (d(2026, 1, 5), d(2026, 1, 8)),
        (d(2026, 12, 30), d(2027, 1, 5)),
    ] {
        assert!(belex.is_business_day(start));
        assert_eq!(
            belex.try_advance(start, Period::Days(1), B::Following, false),
            Ok(next),
            "{start}"
        );
    }
}

#[test]
fn montenegro_new_year_breaks_and_orthodox_easter_match_exchange_decisions() {
    let exchange = C::european(M::MontenegroExchange);
    for (year, first) in [(2023, 9), (2024, 9), (2025, 9), (2026, 9), (2027, 11)] {
        assert_eq!(
            exchange.try_adjust(d(year, 1, 1), B::Following),
            Ok(d(year, 1, first))
        );
    }
    // MNSE 398/1 and the 2027 calendar include both Good Friday and Easter Monday.
    for (before, next) in [
        (d(2026, 4, 9), d(2026, 4, 14)),
        (d(2027, 4, 29), d(2027, 5, 4)),
        (d(2027, 11, 12), d(2027, 11, 16)),
    ] {
        assert_eq!(
            exchange.try_advance(before, Period::Days(1), B::Following, false),
            Ok(next)
        );
    }
}

#[test]
fn bucharest_trading_records_distinguish_early_closes_and_full_closures() {
    let bvb = C::european(M::BucharestExchange);
    let public = C::european(M::RomanianPublic);
    // BVB monthly bulletins, daily traded volumes and BET index values.
    for day in [
        d(2008, 5, 2),
        d(2008, 12, 29),
        d(2009, 12, 28),
        d(2012, 1, 3),
        d(2017, 6, 2),
        d(2019, 12, 24),
        d(2024, 12, 31),
    ] {
        assert!(public.is_business_day(day), "{day}");
        assert!(!bvb.is_business_day(day), "{day}");
    }
    for day in [
        d(2008, 6, 16),
        d(2008, 8, 15),
        d(2011, 11, 30),
        d(2014, 1, 24),
        d(2018, 12, 24),
        d(2018, 12, 31),
    ] {
        assert!(bvb.is_business_day(day), "{day}");
        assert!(public.is_business_day(day), "{day}");
    }
}

#[test]
fn annual_session_counts_match_central_bank_and_exchange_archives() {
    // MNB settlement grids, MSE daily lists, BVB monthly volume records and PSE annual calendars.
    let check = |market, first, totals: &[i32]| {
        let calendar = C::european(market);
        for (i, &expected) in totals.iter().enumerate() {
            let year = first + i as i32;
            assert_eq!(
                calendar.business_days_between(d(year, 1, 1), d(year + 1, 1, 1)),
                expected,
                "{market:?} {year}"
            );
        }
    };
    check(
        M::Hungary,
        2013,
        &[
            251, 253, 254, 255, 251, 250, 250, 254, 254, 254, 251, 251, 252, 252, 253,
        ],
    );
    check(
        M::MacedonianExchange,
        2020,
        &[247, 247, 246, 244, 246, 248, 244, 247],
    );
    check(
        M::BucharestExchange,
        2009,
        &[
            250, 255, 255, 250, 251, 250, 251, 254, 248, 249, 249, 249, 252, 251, 248, 250, 246,
        ],
    );
    check(
        M::PragueExchange,
        2020,
        &[250, 251, 252, 250, 251, 250, 249, 251],
    );
}

#[test]
fn zagreb_euro_conversion_ends_trading_after_december_28() {
    // Zagreb Stock Exchange resolution of 8 September 2022, article 1.
    let zse = C::european(M::ZagrebExchange);
    let last = d(2022, 12, 28);
    let first = d(2023, 1, 2);
    assert!(zse.is_business_day(last));
    assert_eq!(
        zse.try_advance(last, Period::Days(1), B::Following, false),
        Ok(first)
    );
    assert_eq!(
        zse.try_advance(first, Period::Days(-1), B::Preceding, false),
        Ok(last)
    );
    assert!(zse.is_business_day(d(2021, 12, 29)) && zse.is_business_day(d(2021, 12, 30)));
}
