use super::{BitsetCalendar, Date, Weekday, easter_sunday};
use std::sync::Arc;

impl BitsetCalendar {
    /// Sydney banking settlement calendar, including NSW bank-only holidays.
    pub fn australia_settlement() -> Self {
        let mut cal = Self::australian_market("Australia settlement");
        for y in 1900..=2155 {
            if y <= 2010 {
                cal.observed_fixed(y, 4, 25, false);
            }
            cal.nth_weekday(y, 8, Weekday::Monday, 1);
            cal.nth_weekday(y, 10, Weekday::Monday, 1);
        }
        cal.add_fixed(2007, 9, 7);
        cal.add_fixed(2011, 4, 26);
        cal.add_fixed(2026, 4, 27);
        cal.add_fixed(2027, 4, 26);
        cal
    }

    /// RBA overnight cash-rate fixing days. [RITS](https://www.rba.gov.au/payments-and-infrastructure/rits/business-hours.html)
    /// opens when banks in either Sydney or Melbourne are open.
    pub fn australia_cash_rate() -> Self {
        let mut cal = Self::australian_market("Australia cash rate");
        // Additional closures in RBA F1, series FIRMMCRID.
        cal.add_fixed(2007, 9, 7);
        cal.add_fixed(2010, 4, 26);
        cal.add_fixed(2011, 4, 26);
        cal
    }

    /// ASX cash-market trading calendar, distinct from Sydney bank holidays.
    pub fn australia_asx() -> Self {
        Self::australian_market("Australia exchange")
    }

    fn australian_market(name: &'static str) -> Self {
        let mut cal = Self::weekend_only();
        cal.name = Arc::from(name);
        for y in 1900..=2155 {
            cal.observe_on_monday(y, 1, 1);
            cal.observe_on_monday(y, 1, 26);
            cal.add_easter(y, -2);
            cal.add_easter(y, 1);
            cal.add_fixed(y, 4, 25);
            cal.nth_weekday(y, 6, Weekday::Monday, 2);
            cal.christmas_boxing_substitutes(y);
        }
        cal.add_fixed(2022, 9, 22);
        cal
    }

    pub fn switzerland() -> Self {
        let mut cal = Self::weekend_only();
        cal.name = Arc::from("Switzerland");
        for y in 1900..=2155 {
            for (m, d) in [(1, 1), (1, 2), (5, 1), (8, 1), (12, 25), (12, 26)] {
                cal.add_fixed(y, m, d);
            }
            let easter = easter_sunday(y);
            for offset in [-2, 1, 39, 50] {
                cal.set(easter.add_days(offset), false);
            }
        }
        cal
    }

    /// Japanese bank holidays and the calendar's projected equinox convention.
    pub fn japan() -> Self {
        let mut cal = Self::weekend_only();
        cal.name = Arc::from("Japan");
        for y in 1900..=2155 {
            let since = y - 2000;
            let leap = since / 4 - since / 100 + since / 400;
            let equinox = |base| (base + 0.242194 * f64::from(since) - f64::from(leap)) as u8;
            let autumn = equinox(23.09);
            for (m, d) in [(1, 1), (1, 2), (1, 3), (5, 3), (5, 5), (12, 31)] {
                cal.add_fixed(y, m, d);
            }
            // These fixed holidays are observed on Monday when they fall on Sunday.
            for (m, d) in [
                (2, 11),
                (3, equinox(20.69115)),
                (4, 29),
                (9, autumn),
                (11, 3),
                (11, 23),
            ] {
                cal.observed_fixed(y, m, d, false);
            }
            match y {
                1989..=2018 => cal.observed_fixed(y, 12, 23, false),
                2020.. => cal.observed_fixed(y, 2, 23, false),
                _ => {}
            }
            if y < 2000 {
                cal.observed_fixed(y, 1, 15, false);
            } else {
                cal.nth_weekday(y, 1, Weekday::Monday, 2);
            }
            // Golden Week: Sunday substitution sometimes crosses consecutive holidays.
            let may4 = Date::from_ymd(y, 5, 4).expect("valid date");
            let may6 = may4.add_days(2);
            if y >= 1986 || (y >= 1973 && may4.weekday() == Weekday::Monday) {
                cal.set(may4, false);
            }
            if (y >= 1973 && may6.weekday() == Weekday::Monday)
                || (y >= 2007 && matches!(may6.weekday(), Weekday::Tuesday | Weekday::Wednesday))
            {
                cal.set(may6, false);
            }
            if y < 2003 {
                cal.observed_fixed(y, 9, 15, false);
            } else {
                cal.nth_weekday(y, 9, Weekday::Monday, 3);
                let eve = Date::from_ymd(y, 9, autumn - 1).expect("valid equinox");
                if eve.weekday() == Weekday::Tuesday && (16..=22).contains(&eve.day()) {
                    cal.set(eve, false);
                }
            }
            // Marine, Sports and Mountain Day moved for the Tokyo Olympics.
            match y {
                2020 => {
                    for (m, d) in [(7, 23), (7, 24), (8, 10)] {
                        cal.add_fixed(y, m, d);
                    }
                }
                2021 => {
                    for (m, d) in [(7, 22), (7, 23), (8, 9)] {
                        cal.add_fixed(y, m, d);
                    }
                }
                _ => {
                    if y >= 2003 {
                        cal.nth_weekday(y, 7, Weekday::Monday, 3);
                    } else if y >= 1996 {
                        cal.observed_fixed(y, 7, 20, false);
                    }
                    if y >= 2000 {
                        cal.nth_weekday(y, 10, Weekday::Monday, 2);
                    } else {
                        cal.observed_fixed(y, 10, 10, false);
                    }
                    if y >= 2016 {
                        cal.observed_fixed(y, 8, 11, false);
                    }
                }
            }
        }
        for (y, m, d) in [
            (1959, 4, 10),
            (1989, 2, 24),
            (1990, 11, 12),
            (1993, 6, 9),
            (2019, 4, 30),
            (2019, 5, 1),
            (2019, 5, 2),
            (2019, 10, 22),
        ] {
            cal.add_fixed(y, m, d);
        }
        cal
    }
}
