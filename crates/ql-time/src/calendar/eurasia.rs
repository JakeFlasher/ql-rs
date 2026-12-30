use super::{BitsetCalendar, YearDates};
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

// Bank of Russia public holidays and annual transfers (MMDD). Settlement
// retains its five-weekday convention, including on MOEX working Saturdays.
#[rustfmt::skip]
const RU_ADDITIONAL: YearDates = (2012, &[
    &[106, 109, 309, 430, 507, 508, 611, 1105, 1231], // 2012
    &[502, 503, 510], // 2013
    &[310, 502, 613, 1103], // 2014
    &[109, 309, 504, 511], // 2015
    &[222, 307, 502, 503, 613], // 2016
    &[224, 508, 1106], // 2017
    &[309, 430, 502, 611, 1105, 1231], // 2018
    &[502, 503, 510], // 2019
    &[224, 309, 330, 331, 401, 402, 403, 504, 505, 511, 624, 701], // 2020
    &[222, 503, 510, 614, 1105, 1231], // 2021
    &[307, 502, 503, 510, 613], // 2022
    &[224, 508, 1106], // 2023
    &[429, 430, 510, 1230, 1231], // 2024
    &[502, 508, 613, 1103, 1231], // 2025
    &[109, 309, 511, 1231], // 2026
    &[222, 503, 510, 614, 1105, 1231], // 2027
]);

// MOEX notices n33651 and n34329 supersede the 2021 advance calendar.
// In 2022 n44399, n47055 and n48076 override March, May and June.
#[rustfmt::skip]
const MOEX_ADDITIONAL: YearDates = (2012, &[
    &[102, 309, 430, 611], // 2012
    &[101, 102, 103, 104, 107], // 2013
    &[101, 102, 103, 107], // 2014
    &[101, 102, 107, 504], // 2015
    &[101, 107, 108, 502, 503, 613], // 2016
    &[102, 508], // 2017
    &[101, 102, 108, 1231], // 2018
    &[101, 102, 107, 1231], // 2019
    &[101, 102, 107, 224, 624, 701], // 2020
    &[101, 107, 503], // 2021
    &[307, 502, 503, 510, 613], // 2022
    &[101, 102, 107], // 2023
    &[101, 102, 107], // 2024
    &[101, 102, 107], // 2025
    &[101, 102, 107], // 2026
    &[101, 107], // 2027
]);

// Working weekends and the limited 23 February 2022 session (n41053)
// have their own trade date.
#[rustfmt::skip]
const MOEX_OPEN: YearDates = (2012, &[
    &[311, 428, 505, 512, 609], &[], &[], &[], // 2012–2015
    &[220], &[], &[428, 609, 1229], &[], // 2016–2019
    &[], &[220], &[223], &[], // 2020–2023
    &[427, 1102, 1228], &[1101], &[], &[220], // 2024–2027
]);

// Toshkent notices and five-day transfers (UP-35 as amended, UP-270,
// UP-213, PP-452 and UP-257). May 5, 2022 was suspended for maintenance.
#[rustfmt::skip]
const UZSE_ADDITIONAL: YearDates = (2021, &[
    &[1231], // 2021
    &[103, 104, 322, 323, 502, 503, 504, 505, 711, 712, 902], // 2022
    &[102, 103, 320, 322, 421, 424, 628, 629, 630, 1002], // 2023
    &[102, 322, 410, 411, 412, 617, 618, 902, 903, 1209, 1230, 1231], // 2024
    &[102, 310, 331, 606, 1231], // 2025
    &[102, 309, 323, 511, 528, 529, 831, 1231], // 2026
]);

#[rustfmt::skip]
const UZSE_SATURDAYS: YearDates = (2022, &[
    &[108, 507, 716], // 2022
    &[107, 311, 325], // 2023
    &[106, 413, 1214], // 2024
    &[104], // 2025
    &[1212], // 2026
]);

#[rustfmt::skip]
const TURKEY_LOCAL_RANGES: &[(i32, u8, u8, u8)] = &[
    // (year, month, start_day_inclusive, end_day_inclusive)
    (2004, 1, 23, 23), // Snow closure, ISE daily bulletin 16, p. 5.
    (2004, 2, 1, 4),   (2004, 11, 14, 16), (2004, 12, 30, 31), // YTL transition.
    (2005, 1, 20, 23), (2005, 11, 3, 5),
    (2006, 1, 9, 13),  (2006, 10, 23, 25), (2006, 12, 31, 31),
    (2007, 1, 1, 3),   (2007, 10, 12, 14), (2007, 12, 20, 23),
    (2008, 9, 30, 30), (2008, 10, 1, 2),   (2008, 12, 8, 11),
    (2009, 9, 20, 22), (2009, 11, 27, 30),
    (2010, 9, 9, 11),  (2010, 11, 16, 19),
    (2011, 8, 30, 31), (2011, 9, 1, 1),    (2011, 11, 6, 9),
    (2012, 8, 19, 21), (2012, 10, 25, 28),
    (2013, 8, 8, 10),  (2013, 10, 15, 18),
    (2014, 7, 28, 30), (2014, 10, 4, 7),
    (2015, 7, 17, 19), (2015, 9, 24, 27),
    (2016, 7, 5, 7),   (2016, 9, 12, 15),
    (2017, 6, 25, 27), (2017, 9, 1, 4),
    (2018, 6, 15, 17), (2018, 8, 21, 24),
    (2019, 6, 4, 6),   (2019, 8, 11, 14),
    (2020, 5, 24, 26), (2020, 7, 31, 31),  (2020, 8, 1, 3),
    (2021, 5, 13, 15), (2021, 7, 20, 23),
    (2022, 5, 2, 4),   (2022, 7, 9, 12),
    (2023, 2, 8, 14), // KAP 1111497 cancelled all trades on the 8th.
    (2023, 4, 21, 23), (2023, 6, 28, 30), (2023, 7, 1, 1),
    (2024, 4, 10, 12), (2024, 6, 16, 19),
    (2025, 3, 30, 31), (2025, 4, 1, 1),    (2025, 6, 6, 9),
    (2026, 3, 20, 22), (2026, 5, 27, 30),
    (2027, 3, 9, 11),  (2027, 5, 16, 19),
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

    /// Russian weekday settlement with annual public-holiday transfers for 2012–2027.
    pub fn russia_settlement() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("Russian settlement");
        for y in Self::START.year()..=Self::END.year() {
            let ny_end = match y {
                ..=2004 => 2,
                2013..=2027 => 8,
                _ => 5,
            };
            for d in 1..=ny_end {
                c.add_fixed(y, 1, d);
            }
            for (m, d) in [(1, 7), (2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4)] {
                if (2012..=2027).contains(&y) {
                    c.add_fixed(y, m, d);
                } else {
                    c.observe_on_monday(y, m, d);
                }
            }
        }
        c.apply_year_dates(RU_ADDITIONAL, false);
        c
    }

    /// MOEX trade dates across market segments. Additional weekend sessions
    /// belong to the following trade date. Published overrides cover 2012–2027.
    pub fn russia_moex() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("Moscow exchange");
        for y in Self::START.year()..=Self::END.year() {
            for (m, d) in [(2, 23), (5, 1), (6, 12), (12, 31)] {
                c.add_fixed(y, m, d);
            }
            for (m, d) in [(3, 8), (5, 9), (11, 4)] {
                if (2021..=2027).contains(&y) {
                    c.add_fixed(y, m, d);
                } else {
                    c.observe_on_monday(y, m, d);
                }
            }
        }
        c.apply_year_dates(MOEX_ADDITIONAL, false);
        c.apply_year_dates(MOEX_OPEN, true);
        c
    }

    /// Borsa Istanbul equity trading dates. A half session counts as open.
    pub fn turkey() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("Turkey");
        for y in Self::START.year()..=Self::END.year() {
            for (m, d) in [(1, 1), (4, 23), (5, 19), (8, 30), (10, 29)] {
                c.add_fixed(y, m, d);
            }
            // ISE bulletins 82A, 83A and 86A report May Day trading.
            if !(2006..=2008).contains(&y) {
                c.add_fixed(y, 5, 1);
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

    /// Toshkent trading dates, including working Saturdays for 2022–2026.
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
        c.apply_year_dates(UZSE_ADDITIONAL, false);
        c.apply_year_dates(UZSE_SATURDAYS, true);
        c
    }

    pub fn uzbekistan() -> Self {
        Self::uzbekistan_market(UzbekistanMarket::Uzse)
    }

    pub fn uzbekistan_uzse() -> Self {
        Self::uzbekistan_market(UzbekistanMarket::Uzse)
    }
}
