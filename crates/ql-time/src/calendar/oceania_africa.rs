use super::{BitsetCalendar, Date, Weekday, easter_sunday, weekday_on_or_after};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NewZealandMarket {
    Wellington,
    Auckland,
    Nzfma,
}

// Official NZ Government Matariki dates (MMDD) for 2022..=2052.
#[rustfmt::skip]
const MATARIKI_2022_2052: [u16; 31] = [
    624, 714, 628, 620, 710, 625, 714, 706, // 2022–2029
    621, 711, 702, 624, 707, 629, 718, 710, 625, 715, // 2030–2039
    706, 719, 711, 703, 624, 707, 629, 719, 703, 625, // 2040–2049
    715, 630, 621, // 2050–2052
];

impl BitsetCalendar {
    pub fn new_zealand(market: NewZealandMarket) -> Self {
        let name = match market {
            NewZealandMarket::Wellington => "New Zealand (Wellington)",
            NewZealandMarket::Auckland => "New Zealand (Auckland)",
            NewZealandMarket::Nzfma => "New Zealand (NZFMA)",
        };
        let mut c = Self::weekend_only();
        c.name = Arc::from(name);
        for y in Self::START.year()..=Self::END.year() {
            // New Year's Day and Jan 2 (moved to Mon/Tue on weekend).
            c.add_fixed(y, 1, 1);
            c.add_fixed(y, 1, 2);
            let jan3 = Date::from_ymd(y, 1, 3).expect("valid date");
            if matches!(jan3.weekday(), Weekday::Monday | Weekday::Tuesday) {
                c.set(jan3, false);
            }
            let jan4 = Date::from_ymd(y, 1, 4).expect("valid date");
            if matches!(jan4.weekday(), Weekday::Monday | Weekday::Tuesday) {
                c.set(jan4, false);
            }

            // Waitangi Day (moved to Monday when on weekend after 2013).
            if y > 2013 {
                c.observe_on_monday(y, 2, 6);
            } else {
                c.add_fixed(y, 2, 6);
            }

            // Good Friday and Easter Monday.
            c.add_easter(y, -2);
            c.add_easter(y, 1);

            // ANZAC Day (moved to Monday when on weekend after 2013).
            if y > 2013 {
                c.observe_on_monday(y, 4, 25);
            } else {
                c.add_fixed(y, 4, 25);
            }

            // Queen's Birthday (1st Monday in June) and Labour Day (4th Monday in October).
            c.nth_weekday(y, 6, Weekday::Monday, 1);
            c.nth_weekday(y, 10, Weekday::Monday, 4);

            // Christmas and Boxing Day substitutes.
            c.christmas_boxing_substitutes(y);

            // Matariki (2022..=2052).
            if (2022..=2052).contains(&y) {
                let md = MATARIKI_2022_2052[(y - 2022) as usize];
                c.add_fixed(y, (md / 100) as u8, (md % 100) as u8);
            }

            // The Monday nearest January 22 or 29. NZFMA adopted national
            // business days in October 2025, before the 2026 anniversaries.
            if market == NewZealandMarket::Wellington
                || (market == NewZealandMarket::Nzfma && y <= 2025)
            {
                c.set(weekday_on_or_after(y, 1, 19, Weekday::Monday), false);
            }
            if market == NewZealandMarket::Auckland
                || (market == NewZealandMarket::Nzfma && y <= 2025)
            {
                c.set(weekday_on_or_after(y, 1, 26, Weekday::Monday), false);
            }
        }
        // Queen Elizabeth II Memorial Day.
        c.add_fixed(2022, 9, 26);
        c
    }

    pub fn new_zealand_wellington() -> Self {
        Self::new_zealand(NewZealandMarket::Wellington)
    }

    pub fn new_zealand_auckland() -> Self {
        Self::new_zealand(NewZealandMarket::Auckland)
    }

    pub fn new_zealand_nzfma() -> Self {
        Self::new_zealand(NewZealandMarket::Nzfma)
    }

    pub fn south_africa() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("South Africa");
        for y in Self::START.year()..=Self::END.year() {
            for (m, d) in [
                (1, 1),
                (3, 21),
                (4, 27),
                (5, 1),
                (6, 16),
                (8, 9),
                (9, 24),
                (12, 16),
                (12, 26),
            ] {
                c.observed_fixed(y, m, d, false);
            }
            c.add_fixed(y, 12, 25);
            c.add_easter(y, -2);
            c.add_easter(y, 1);
        }
        // Election dates and one-off declarations under the Public Holidays Act.
        for (y, m, d) in [
            (2004, 4, 14),
            (2006, 3, 1),
            (2008, 5, 2),
            (2009, 4, 22),
            (2011, 5, 18),
            (2011, 12, 27),
            (2014, 5, 7),
            (2016, 8, 3),
            (2016, 12, 27),
            (2019, 5, 8),
            (2021, 11, 1),
            (2022, 12, 27),
            (2023, 12, 15),
            (2024, 5, 29),
            (2026, 11, 4),
        ] {
            c.add_fixed(y, m, d);
        }
        c
    }

    pub fn botswana() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("Botswana");
        for y in Self::START.year()..=Self::END.year() {
            // New Year's Day and Jan 2 (plus Jan 3 if Mon/Tue).
            c.add_fixed(y, 1, 1);
            c.add_fixed(y, 1, 2);
            let jan3 = Date::from_ymd(y, 1, 3).expect("valid date");
            if matches!(jan3.weekday(), Weekday::Monday | Weekday::Tuesday) {
                c.set(jan3, false);
            }

            let e = easter_sunday(y);
            c.set(e.add_days(-2), false); // Good Friday
            c.set(e.add_days(1), false); // Easter Monday
            c.set(e.add_days(39), false); // Ascension (Easter Monday + 38)

            // Labour Day (May 1) and Sir Seretse Khama Day (July 1), moved to Monday if Sunday.
            c.observed_fixed(y, 5, 1, false);
            c.observed_fixed(y, 7, 1, false);

            // Presidents' Day (3rd Monday of July) and following Tuesday.
            let july_mon = weekday_on_or_after(y, 7, 15, Weekday::Monday);
            c.set(july_mon, false);
            c.set(july_mon.add_days(1), false);

            // Independence Day (Sep 30, moved to Oct 1 if Sunday) and Botswana Day (Oct 1, Oct 2 if Mon/Tue).
            c.add_fixed(y, 9, 30);
            c.add_fixed(y, 10, 1);
            let oct2 = Date::from_ymd(y, 10, 2).expect("valid date");
            if matches!(oct2.weekday(), Weekday::Monday | Weekday::Tuesday) {
                c.set(oct2, false);
            }

            // Christmas and Boxing Day (Dec 27 if Mon/Tue).
            c.add_fixed(y, 12, 25);
            c.add_fixed(y, 12, 26);
            let dec27 = Date::from_ymd(y, 12, 27).expect("valid date");
            if matches!(dec27.weekday(), Weekday::Monday | Weekday::Tuesday) {
                c.set(dec27, false);
            }
        }
        // Year-specific BSE notices and presidential declarations.
        for (y, m, d) in [
            (2021, 12, 28),
            (2022, 1, 4),
            (2023, 7, 3),
            (2024, 10, 30),
            (2024, 10, 31),
            (2024, 11, 8),
            (2026, 5, 15), // Former President Festus Mogae.
        ] {
            c.add_fixed(y, m, d);
        }
        c
    }
}
