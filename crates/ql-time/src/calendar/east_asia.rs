//! QuantLib exchange-day conventions. Half-days are open; settlement sessions
//! and lunar holidays beyond each source's date list are not inferred.
use super::{BitsetCalendar, Date, Weekday};
use std::sync::Arc;
mod dates;

type YearDates = (i32, &'static [&'static [u16]]);
fn apply(c: &mut BitsetCalendar, (start, rows): YearDates, open: bool) {
    for (i, days) in rows.iter().enumerate() {
        for &md in *days {
            let d = Date::from_ymd(start + i as i32, (md / 100) as u8, (md % 100) as u8)
                .expect("valid tabulated date");
            c.set(d, open);
        }
    }
}
fn exchange(
    name: &'static str,
    table: YearDates,
    mut annual: impl FnMut(&mut BitsetCalendar, i32),
) -> BitsetCalendar {
    let mut c = BitsetCalendar::weekend_only();
    c.name = Arc::from(name);
    for y in BitsetCalendar::START.year()..=BitsetCalendar::END.year() {
        annual(&mut c, y);
    }
    apply(&mut c, table, false);
    c
}

impl BitsetCalendar {
    /// Shanghai Stock Exchange. Annual holiday arrangements cover 2004–2027;
    /// beyond 2027 only weekends and January 1 remain in the source convention.
    pub fn china_sse() -> Self {
        exchange("Shanghai stock exchange", dates::SSE, |c, y| {
            c.add_fixed(y, 1, 1);
            if y <= 2007 {
                for d in 1..=7 {
                    c.add_fixed(y, 5, d);
                    c.add_fixed(y, 10, d);
                }
            }
            if y <= 2008 {
                for (m, d) in [(4, 4), (6, 9), (9, 15)] {
                    c.add_fixed(y, m, d);
                }
            }
        })
    }
    /// China interbank market: SSE days plus specifically designated
    /// working dates (2005–2027), including Saturdays and Sundays.
    pub fn china_ib() -> Self {
        let mut c = Self::china_sse();
        c.name = Arc::from("China inter bank market");
        apply(&mut c, dates::IB_OPEN, true);
        c
    }
    /// Hong Kong exchange trading days. Lunar and exceptional closures
    /// cover 2004–2027. A trading half-day need not be a stock settlement day.
    pub fn hong_kong_hkex() -> Self {
        exchange("Hong Kong stock exchange", dates::HKEX, |c, y| {
            for m in [1, 5, 7, 10] {
                c.observed_fixed(y, m, 1, false);
            }
            c.add_easter(y, -2);
            c.add_easter(y, 1);
            c.add_fixed(y, 12, 25);
            c.add_fixed(y, 12, 26);
            let d = Date::from_ymd(y, 12, 27).unwrap();
            if matches!(d.weekday(), Weekday::Monday | Weekday::Tuesday) {
                c.set(d, false);
            }
        })
    }
    /// Singapore Exchange. Additional holiday lists cover 2004–2010,
    /// 2012–2014 and 2019–2027; other years apply recurring rules only.
    pub fn singapore_sgx() -> Self {
        exchange("Singapore exchange", dates::SGX, |c, y| {
            c.observed_fixed(y, 1, 1, false);
            c.add_easter(y, -2);
            c.add_fixed(y, 5, 1);
            c.observed_fixed(y, 8, 9, false);
            c.add_fixed(y, 12, 25);
        })
    }
    /// Korean settlement convention. Seollal, Chuseok and Buddha's Birthday
    /// are year-specific through 2050, not a perpetual lunar algorithm.
    pub fn south_korea_settlement() -> Self {
        exchange("South-Korean settlement", dates::KOREA, |c, y| {
            c.add_fixed(y, 1, 1);
            c.add_fixed(y, 6, 6);
            for (m, d, substitute_from) in [
                (3, 1, 2022),
                (5, 1, 2026),
                (5, 5, 2014),
                (8, 15, 2021),
                (10, 3, 2021),
                (12, 25, 2023),
            ] {
                if y >= substitute_from {
                    c.observe_on_monday(y, m, d);
                } else {
                    c.add_fixed(y, m, d);
                }
            }
            if y <= 2005 {
                c.add_fixed(y, 4, 5);
            }
            if y <= 2007 {
                c.add_fixed(y, 7, 17);
            } else if y >= 2026 {
                c.observe_on_monday(y, 7, 17);
            }
            if y >= 2021 {
                c.observe_on_monday(y, 10, 9);
            } else if y >= 2013 {
                c.add_fixed(y, 10, 9);
            }
        })
    }
    /// Korea Exchange trading: settlement holidays and KRX year-end/special closings.
    pub fn south_korea_krx() -> Self {
        let mut c = Self::south_korea_settlement();
        c.name = Arc::from("South-Korea exchange");
        for y in Self::START.year()..=Self::END.year() {
            let last = Date::from_ymd(y, 12, 31).unwrap();
            let prior = match last.weekday() {
                Weekday::Saturday => 1,
                Weekday::Sunday => 2,
                _ => 0,
            };
            c.set(last.add_days(-prior), false);
        }
        c.add_fixed(2016, 5, 6);
        c.add_fixed(2017, 10, 2);
        c
    }
    /// Kuala Lumpur stock exchange (not all Malaysian states). Festival and
    /// substitute dates are tabulated for 2015–2027 only.
    pub fn malaysia_klse() -> Self {
        exchange("Kuala Lumpur stock exchange", dates::KLSE, |c, y| {
            for (m, d) in [(1, 1), (2, 1), (5, 1), (8, 31), (12, 25)] {
                c.add_fixed(y, m, d);
            }
            if y >= 2010 {
                c.add_fixed(y, 9, 16);
            }
        })
    }
    /// Philippine stock exchange. Special closures cover 2020–2027 (partial
    /// final year); recurring rules alone do not reconstruct early proclamations.
    pub fn philippines_pse() -> Self {
        let mut c = exchange("Philippine stock exchange", dates::PSE, |c, y| {
            for (m, d) in [
                (1, 1),
                (4, 9),
                (5, 1),
                (6, 12),
                (11, 1),
                (11, 30),
                (12, 25),
                (12, 30),
                (12, 31),
            ] {
                c.add_fixed(y, m, d);
            }
            c.add_easter(y, -3);
            c.add_easter(y, -2);
            c.last_weekday(y, 8, Weekday::Monday);
            if y >= 2004 {
                c.add_fixed(y, 8, 21);
            }
            if y >= 2018 {
                c.add_fixed(y, 12, 8);
            }
        });
        // Working day / proclamation transferring Bonifacio and Ninoy Aquino days.
        for (y, m, d) in [(2021, 12, 31), (2023, 11, 30), (2024, 8, 21)] {
            c.set(Date::from_ymd(y, m, d).unwrap(), true);
        }
        c
    }
    /// Stock Exchange of Thailand. Additional holidays cover 2000–2001 and
    /// 2005–2027. Songkran's ordinary April closure was suspended in 2020.
    pub fn thailand_set() -> Self {
        exchange("Thailand stock exchange", dates::SET, |c, y| {
            c.observe_on_monday(y, 1, 1);
            c.add_fixed(y, 12, 31);
            for (m, d) in [(4, 6), (5, 1), (8, 12), (12, 5), (12, 10)] {
                c.observe_on_monday(y, m, d);
            }
            if y >= 2017 {
                c.observe_on_monday(y, 7, 28);
                c.observe_on_monday(y, 10, 13);
            }
            if y >= 2019 {
                c.observe_on_monday(y, 5, 4);
                c.observe_on_monday(y, 6, 3);
            }
            if y != 2021 {
                c.observe_on_monday(y, 10, 23);
            }
            if y != 2020 {
                for d in 13..=15 {
                    c.add_fixed(y, 4, d);
                }
                let d = Date::from_ymd(y, 4, 16).unwrap();
                if matches!(d.weekday(), Weekday::Monday | Weekday::Tuesday) {
                    c.set(d, false);
                }
            }
        })
    }
}
