use super::{BitsetCalendar, Date};
use std::sync::Arc;

/// Shared moon-sighting Islamic holiday lookup tables matching QuantLib `MoonSightingMethod`.
pub mod islamic_holidays {
    use crate::Date;

    #[rustfmt::skip]
    const EID_AL_FITR: [(i32, u8, u8); 16] = [
        (2026, 3, 20), (2027, 3, 10), (2028, 2, 27), (2029, 2, 15),
        (2030, 2, 5),  (2031, 1, 25), (2032, 1, 14), (2033, 1, 2),
        (2033, 12, 23),(2034, 12, 12),(2035, 12, 1), (2036, 11, 19),
        (2037, 11, 8), (2038, 10, 29),(2039, 10, 19),(2040, 10, 7),
    ];

    #[rustfmt::skip]
    const EID_AL_ADHA: [(i32, u8, u8); 16] = [
        (2026, 5, 27), (2027, 5, 17), (2028, 5, 5),  (2029, 4, 24),
        (2030, 4, 13), (2031, 4, 3),  (2032, 3, 22), (2033, 3, 11),
        (2034, 2, 28), (2035, 2, 18), (2036, 2, 7),  (2037, 1, 27),
        (2038, 1, 16), (2039, 1, 5),  (2039, 12, 26),(2040, 12, 15),
    ];

    pub const fn eid_al_fitr_ymd() -> &'static [(i32, u8, u8)] {
        &EID_AL_FITR
    }

    pub const fn eid_al_adha_ymd() -> &'static [(i32, u8, u8)] {
        &EID_AL_ADHA
    }

    pub fn is_eid_al_fitr(date: Date) -> bool {
        EID_AL_FITR.binary_search(&date.ymd()).is_ok()
    }

    pub fn is_eid_al_adha(date: Date) -> bool {
        EID_AL_ADHA.binary_search(&date.ymd()).is_ok()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RussiaMarket {
    Settlement,
    Moex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UzbekistanMarket {
    Uzse,
}

#[rustfmt::skip]
const TURKEY_LOCAL_RANGES: &[(i32, u8, u8, u8)] = &[
    // (year, month, start_day_inclusive, end_day_inclusive)
    (2004, 2, 1, 4),   (2004, 11, 14, 16),
    (2005, 1, 19, 21), (2005, 11, 2, 5),
    (2006, 1, 10, 13), (2006, 10, 23, 25), (2006, 12, 31, 31),
    (2007, 1, 1, 3),   (2007, 10, 12, 14), (2007, 12, 20, 23),
    (2008, 9, 30, 30), (2008, 10, 1, 2),   (2008, 12, 8, 11),
    (2009, 9, 20, 22), (2009, 11, 27, 30),
    (2010, 9, 9, 11),  (2010, 11, 16, 19),
    (2011, 10, 1, 1),  (2011, 11, 9, 13),
    (2012, 8, 18, 21), (2012, 10, 24, 28),
    (2013, 8, 7, 10),  (2013, 10, 14, 18), (2013, 10, 28, 28),
    (2014, 7, 27, 30), (2014, 10, 4, 7),   (2014, 10, 29, 29),
    (2015, 7, 17, 19), (2015, 10, 24, 27),
    (2016, 7, 5, 7),   (2016, 9, 12, 15),
    (2017, 6, 25, 27), (2017, 9, 1, 4),
    (2018, 6, 15, 17), (2018, 8, 21, 24),
    (2019, 6, 4, 6),   (2019, 8, 11, 14),
    (2020, 5, 24, 26), (2020, 7, 31, 31),  (2020, 8, 1, 3),
    (2021, 5, 13, 15), (2021, 7, 20, 23),
    (2022, 5, 2, 4),   (2022, 7, 9, 12),
    (2023, 4, 21, 23), (2023, 6, 28, 30),
    (2024, 4, 10, 12), (2024, 6, 17, 19),
    (2025, 3, 31, 31), (2025, 4, 1, 2),    (2025, 6, 6, 9),
    (2026, 3, 20, 22), (2026, 5, 26, 29),
    (2027, 3, 10, 12), (2027, 5, 16, 19),
    (2028, 2, 27, 29), (2028, 5, 4, 7),
    (2029, 2, 15, 17), (2029, 4, 23, 26),
    (2030, 2, 5, 7),   (2030, 4, 13, 16),
    (2031, 1, 25, 27), (2031, 4, 2, 5),
    (2032, 1, 14, 16), (2032, 3, 21, 24),
    (2033, 1, 3, 5),   (2033, 3, 11, 14),  (2033, 12, 23, 23),
    (2034, 2, 28, 28), (2034, 3, 1, 3),    (2034, 12, 12, 14),
];

impl BitsetCalendar {
    pub fn russia(market: RussiaMarket) -> Self {
        match market {
            RussiaMarket::Settlement => Self::russia_settlement(),
            RussiaMarket::Moex => Self::russia_moex(),
        }
    }

    pub fn russia_settlement() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("Russian settlement");
        for y in Self::START.year()..=Self::END.year() {
            let ny_end = if y >= 2005 { 5 } else { 2 };
            for d in 1..=ny_end {
                c.add_fixed(y, 1, d);
            }
            for (m, d) in [(1, 7), (2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4)] {
                c.observe_on_monday(y, m, d);
            }
        }
        c.add_fixed(2012, 1, 6);
        for (y, m, d) in [
            (2017, 2, 24),
            (2017, 5, 8),
            (2017, 11, 6),
            (2018, 3, 9),
            (2018, 4, 30),
            (2018, 5, 2),
            (2018, 6, 11),
            (2018, 12, 31),
            (2019, 5, 2),
            (2019, 5, 3),
            (2019, 5, 10),
            (2020, 3, 30),
            (2020, 3, 31),
            (2020, 4, 1),
            (2020, 4, 2),
            (2020, 4, 3),
            (2020, 5, 4),
            (2020, 5, 5),
        ] {
            c.add_fixed(y, m, d);
        }
        c
    }

    /// Moscow Exchange (MOEX) trading calendar. QuantLib defines MOEX from 2012 onward;
    /// earlier years apply the recurring MOEX weekday/holiday convention.
    pub fn russia_moex() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("Moscow exchange");
        for y in Self::START.year()..=Self::END.year() {
            for (m, d) in [(2, 23), (5, 1), (6, 12), (12, 31)] {
                c.add_fixed(y, m, d);
            }
            for (m, d) in [(3, 8), (5, 9), (11, 4)] {
                c.observe_on_monday(y, m, d);
            }
        }
        for (y, days) in [
            (2012, &[102u16, 309, 430, 611][..]),
            (2013, &[101, 102, 103, 104, 107]),
            (2014, &[101, 102, 103, 107]),
            (2015, &[101, 102, 107]),
            (2016, &[101, 107, 108, 502, 503, 613, 1230]),
            (2017, &[102, 508]),
            (2018, &[101, 102, 108, 1231]),
            (2019, &[101, 102, 107, 1231]),
            (2020, &[101, 102, 107, 224, 624, 701]),
        ] {
            for &md in days {
                c.add_fixed(y, (md / 100) as u8, (md % 100) as u8);
            }
        }
        // Working weekends override weekends and recurring closures.
        for (y, m, d) in [
            (2012, 3, 11),
            (2012, 4, 28),
            (2012, 5, 5),
            (2012, 5, 12),
            (2012, 6, 9),
            (2016, 2, 20),
            (2018, 4, 28),
            (2018, 6, 9),
            (2018, 12, 29),
        ] {
            c.set(
                Date::from_ymd(y, m, d).expect("valid working weekend"),
                true,
            );
        }
        c
    }

    pub fn turkey() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("Turkey");
        for y in Self::START.year()..=Self::END.year() {
            for (m, d) in [(1, 1), (4, 23), (5, 1), (5, 19), (8, 30), (10, 29)] {
                c.add_fixed(y, m, d);
            }
            if y >= 2017 {
                c.add_fixed(y, 7, 15);
            }
        }
        for &(y, m, d_lo, d_hi) in TURKEY_LOCAL_RANGES {
            for d in d_lo..=d_hi {
                c.add_fixed(y, m, d);
            }
        }
        c
    }

    pub fn uzbekistan_market(_market: UzbekistanMarket) -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("Uzbekistan Stock Exchange");
        for y in Self::START.year()..=Self::END.year() {
            for (m, d) in [(1, 1), (3, 8), (3, 21), (5, 9), (9, 1), (10, 1), (12, 8)] {
                c.add_fixed(y, m, d);
            }
        }
        for &(y, m, d) in islamic_holidays::eid_al_fitr_ymd() {
            c.add_fixed(y, m, d);
        }
        for &(y, m, d) in islamic_holidays::eid_al_adha_ymd() {
            c.add_fixed(y, m, d);
        }
        c
    }

    pub fn uzbekistan() -> Self {
        Self::uzbekistan_market(UzbekistanMarket::Uzse)
    }

    pub fn uzbekistan_uzse() -> Self {
        Self::uzbekistan_market(UzbekistanMarket::Uzse)
    }
}
