//! European day classifications under the respective QuantLib market conventions.
//! These whole-day calendars are not intraday exchange session schedules.
use super::{BitsetCalendar, Date, Weekday, easter_sunday};
use std::sync::Arc;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EuropeanMarket {
    AustrianSettlement,
    ViennaExchange,
    Denmark,
    Finland,
    FrenchSettlement,
    ParisExchange,
    GermanSettlement,
    Frankfurt,
    Xetra,
    Eurex,
    Euwax,
    Hungary,
    IcelandExchange,
    ItalianSettlement,
    MilanExchange,
    Norway,
    PolishSettlement,
    WarsawExchange,
    RomanianPublic,
    BucharestExchange,
    BratislavaExchange,
    Sweden,
    PragueExchange,
    ZagrebExchange,
    MaltaExchange,
    MontenegroExchange,
    MacedonianExchange,
    BelgradeExchange,
    LjubljanaExchange,
    UkrainianExchange,
    LondonStockExchange,
    LondonMetalsExchange,
}
impl EuropeanMarket {
    // Additional fixed holidays (MMDD) and offsets from Easter Monday.
    fn rules(self) -> (&'static str, &'static [u16], &'static [i32]) {
        use EuropeanMarket::*;
        match self {
            AustrianSettlement => (
                "Austrian settlement",
                &[106, 501, 815, 1101, 1208, 1226],
                &[0, 38, 49, 59],
            ),
            ViennaExchange => (
                "Vienna stock exchange",
                &[501, 1224, 1226, 1231],
                &[-3, 0, 49],
            ),
            Denmark => ("Denmark", &[605, 1224, 1226, 1231], &[-4, -3, 0, 38, 49]),
            Finland => ("Finland", &[106, 501, 1206, 1224, 1226], &[-3, 0, 38]),
            FrenchSettlement => (
                "French settlement",
                &[501, 508, 714, 815, 1101, 1111],
                &[0, 38, 49],
            ),
            ParisExchange => ("Paris stock exchange", &[501, 1224, 1226, 1231], &[-3, 0]),
            GermanSettlement => (
                "German settlement",
                &[501, 1003, 1224, 1226],
                &[-3, 0, 38, 49, 59],
            ),
            Frankfurt => ("Frankfurt stock exchange", &[501, 1224, 1226], &[-3, 0]),
            Xetra => ("Xetra", &[501, 1224, 1226], &[-3, 0]),
            Eurex => ("Eurex", &[501, 1224, 1226, 1231], &[-3, 0]),
            Euwax => ("Euwax", &[501, 1224, 1226], &[-3, 0, 49]),
            Hungary => ("Hungary", &[315, 501, 820, 1023, 1101, 1226], &[0, 49]),
            IcelandExchange => (
                "Iceland stock exchange",
                &[501, 617, 1226],
                &[-4, -3, 0, 38, 49],
            ),
            ItalianSettlement => (
                "Italian settlement",
                &[106, 425, 501, 815, 1101, 1208, 1226],
                &[0],
            ),
            MilanExchange => (
                "Milan stock exchange",
                &[501, 815, 1224, 1226, 1231],
                &[-3, 0],
            ),
            Norway => ("Norway", &[501, 517, 1226], &[-4, -3, 0, 38, 49]),
            PolishSettlement => (
                "Poland Settlement",
                &[501, 503, 815, 1101, 1111, 1226],
                &[0, 59],
            ),
            WarsawExchange => (
                "Warsaw stock exchange",
                &[501, 503, 815, 1101, 1111, 1224, 1226, 1231],
                &[0, 59],
            ),
            RomanianPublic => ("Romania", &[102, 124, 501, 815, 1130, 1201, 1226], &[0, 49]),
            BucharestExchange => (
                "Bucharest stock exchange",
                &[102, 124, 501, 815, 1130, 1201, 1226],
                &[0, 49],
            ),
            BratislavaExchange => (
                "Bratislava stock exchange",
                &[106, 501, 508, 705, 829, 901, 915, 1101, 1117, 1224, 1226],
                &[-3, 0],
            ),
            Sweden => ("Sweden", &[106, 501, 1224, 1226, 1231], &[-3, 0, 38]),
            PragueExchange => (
                "Prague stock exchange",
                &[501, 508, 705, 706, 928, 1028, 1117, 1224, 1226],
                &[0],
            ),
            ZagrebExchange => (
                "Zagreb stock exchange",
                &[106, 501, 530, 622, 805, 815, 1101, 1118, 1224, 1226, 1231],
                &[0, 59],
            ),
            MaltaExchange => (
                "Malta Stock Exchange",
                &[
                    102, 210, 319, 331, 501, 607, 629, 815, 908, 921, 1208, 1213, 1224, 1226, 1231,
                ],
                &[-3, 0],
            ),
            MontenegroExchange => (
                "Montenegro Stock Exchange",
                &[102, 501, 502, 521, 522, 713, 714, 1113, 1114],
                &[],
            ),
            MacedonianExchange => (
                "Macedonian Stock Exchange",
                &[107, 501, 524, 802, 908, 1011, 1023, 1208],
                &[0],
            ),
            BelgradeExchange => (
                "Belgrade stock exchange",
                &[102, 107, 215, 216, 501, 502, 1111, 1231],
                &[0],
            ),
            LjubljanaExchange => (
                "Ljubljana stock exchange",
                &[
                    102, 208, 427, 501, 502, 625, 815, 1031, 1101, 1224, 1226, 1231,
                ],
                &[-3, 0],
            ),
            UkrainianExchange => ("Ukrainian stock exchange", &[502, 628, 824], &[0, 49]),
            LondonStockExchange => ("London stock exchange", &[], &[]),
            LondonMetalsExchange => ("London metals exchange", &[], &[]),
        }
    }
}
/// Gregorian civil date of the Julian-calendar Easter Sunday.
pub(super) fn orthodox_easter(y: i32) -> Date {
    let d = (19 * (y % 19) + 15) % 30;
    let f = d + (2 * (y % 4) + 4 * (y % 7) - d + 34) % 7 + 114;
    Date::from_ymd(y, (f / 31) as u8, (f % 31 + 1) as u8)
        .expect("Julian Easter")
        .add_days(y / 100 - y / 400 - 2)
}
fn weekday_on_or_after(y: i32, m: u8, d: u8, w: Weekday) -> Date {
    let mut k = Date::from_ymd(y, m, d).expect("annual calendar date");
    while k.weekday() != w {
        k = k.add_days(1);
    }
    k
}
impl BitsetCalendar {
    /// The named banking or exchange full-day convention, not a real-time
    /// session feed. For example, short Paris sessions on 24/31 December are
    /// holidays in the reference exchange calendar.
    pub fn european(market: EuropeanMarket) -> Self {
        use EuropeanMarket::*;
        let (name, fixed, offsets) = market.rules();
        if matches!(market, LondonStockExchange | LondonMetalsExchange) {
            let mut c = Self::uk_settlement();
            c.name = Arc::from(name);
            return c;
        }
        let mut c = Self::weekend_only();
        c.name = Arc::from(name);
        for y in 1900..=2155 {
            let orthodox = matches!(
                market,
                RomanianPublic
                    | BucharestExchange
                    | MacedonianExchange
                    | BelgradeExchange
                    | UkrainianExchange
            );
            let em = (if orthodox {
                orthodox_easter(y)
            } else {
                easter_sunday(y)
            })
            .add_days(1);
            c.add_fixed(y, 1, 1);
            if !matches!(
                market,
                MontenegroExchange | MacedonianExchange | BelgradeExchange | UkrainianExchange
            ) {
                c.add_fixed(y, 12, 25);
            }
            for &md in fixed {
                c.add_fixed(y, (md / 100) as u8, (md % 100) as u8);
            }
            for &d in offsets {
                c.set(em.add_days(d), false);
            }
            match market {
                AustrianSettlement | ViennaExchange => {
                    if y >= 1967 {
                        c.add_fixed(y, 10, 26)
                    } else if (1919..=1934).contains(&y) {
                        c.add_fixed(y, 11, 12)
                    }
                }
                Denmark => {
                    if y <= 2023 {
                        c.set(em.add_days(25), false)
                    }
                    if y >= 2009 {
                        c.set(em.add_days(39), false)
                    }
                }
                Finland | Sweden => {
                    c.set(weekday_on_or_after(y, 6, 19, Weekday::Friday), false);
                    if market == Sweden {
                        if y >= 2005 {
                            c.add_fixed(y, 6, 6)
                        } else {
                            c.set(em.add_days(49), false)
                        }
                    }
                }
                Hungary if y >= 2017 => c.set(em.add_days(-3), false),
                IcelandExchange => {
                    c.set(weekday_on_or_after(y, 4, 19, Weekday::Thursday), false);
                    c.nth_weekday(y, 8, Weekday::Monday, 1);
                }
                ItalianSettlement => {
                    if y >= 2000 {
                        c.add_fixed(y, 6, 2)
                    }
                    if y >= 2026 {
                        c.add_fixed(y, 10, 4)
                    }
                    if y == 1999 {
                        c.add_fixed(y, 12, 31)
                    }
                }
                Norway if y >= 2002 => c.add_fixed(y, 12, 24),
                PolishSettlement | WarsawExchange => {
                    if y >= 2011 {
                        c.add_fixed(y, 1, 6)
                    }
                    if y >= 2025 {
                        c.add_fixed(y, 12, 24)
                    }
                }
                RomanianPublic | BucharestExchange => {
                    if y >= 2017 {
                        c.add_fixed(y, 6, 1)
                    }
                    if y >= 2018 {
                        c.set(em.add_days(-3), false)
                    }
                    if y >= 2024 {
                        c.add_fixed(y, 1, 6);
                        c.add_fixed(y, 1, 7)
                    }
                    if market == BucharestExchange && y == 2014 {
                        c.add_fixed(y, 12, 24);
                        c.add_fixed(y, 12, 31)
                    }
                }
                BratislavaExchange if (2004..=2005).contains(&y) => {
                    for day in 24..=31 {
                        c.add_fixed(y, 12, day)
                    }
                }
                PragueExchange | ZagrebExchange => {
                    if y >= 2016 {
                        c.set(em.add_days(-3), false)
                    }
                    if market == PragueExchange && y == 2004 {
                        c.add_fixed(y, 1, 2);
                        c.add_fixed(y, 12, 31)
                    }
                    if market == ZagrebExchange && y == 2024 {
                        c.add_fixed(y, 4, 17)
                    }
                }
                BelgradeExchange => {
                    if y >= 2016 {
                        c.set(em.add_days(-3), false)
                    }
                    for (m, d) in [(1, 3), (2, 17), (5, 3)] {
                        let day = Date::from_ymd(y, m, d).unwrap();
                        if matches!(day.weekday(), Weekday::Monday | Weekday::Tuesday) {
                            c.set(day, false)
                        }
                    }
                    if em == Date::from_ymd(y, 5, 3).unwrap() {
                        c.add_fixed(y, 5, 4)
                    }
                    if Date::from_ymd(y, 11, 12).unwrap().weekday() == Weekday::Monday {
                        c.add_fixed(y, 11, 12)
                    }
                }
                LjubljanaExchange if y == 2023 => c.add_fixed(y, 8, 14),
                UkrainianExchange => {
                    for (m, d) in [(1, 1), (1, 7), (3, 8), (5, 9)] {
                        c.observe_on_monday(y, m, d)
                    }
                    c.add_fixed(y, 5, 1);
                    if Date::from_ymd(y, 5, 3).unwrap().weekday() == Weekday::Monday {
                        c.add_fixed(y, 5, 3)
                    }
                    if y >= 2015 {
                        c.add_fixed(y, 10, 14)
                    }
                }
                MacedonianExchange => {
                    if let Some(ds) = y
                        .checked_sub(2026)
                        .and_then(|i| MACEDONIAN_EID.get(i as usize))
                    {
                        for &md in *ds {
                            c.add_fixed(y, (md / 100) as u8, (md % 100) as u8)
                        }
                    }
                }
                _ => {}
            }
        }
        c
    }
}

// Reference moon-sighting dates (MMDD, 2026–2040 only).
#[rustfmt::skip]
const MACEDONIAN_EID:&[&[u16]]=&[
    &[320, 527], // 2026
    &[310, 517], // 2027
    &[227, 505], // 2028
    &[215, 424], // 2029
    &[205, 413], // 2030
    &[125, 403], // 2031
    &[114, 322], // 2032
    &[102, 311, 1223], // 2033
    &[228, 1212], // 2034
    &[218, 1201], // 2035
    &[207, 1119], // 2036
    &[127, 1108], // 2037
    &[116, 1029], // 2038
    &[105, 1019, 1226], // 2039
    &[1007, 1215], // 2040
];
