//! European whole-day calendars using QuantLib conventions and published market exceptions.
use super::{BitsetCalendar, Date, Weekday, YearDates, easter_sunday, weekday_on_or_after};
use std::sync::Arc;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EuropeanMarket {
    AustrianSettlement,
    ViennaExchange,
    Denmark,
    Finland,
    FrenchSettlement,
    ParisExchange,
    /// Frankfurt banking convention, including weekday settlement on December 31.
    GermanSettlement,
    Frankfurt,
    Xetra,
    Eurex,
    /// Stuttgart's full-day exchange schedule. TradeRebel has separate session hours.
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
    /// QuantLib reference holiday rules. Venue licensing suspensions are outside this calendar.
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
            ViennaExchange => ("Vienna stock exchange", &[501, 1224, 1226, 1231], &[-3, 0]),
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
            Euwax => ("Euwax", &[501, 1224, 1226], &[-3, 0]),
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
            RomanianPublic => ("Romania", &[102, 501, 1201, 1226], &[0]),
            BucharestExchange => ("Bucharest stock exchange", &[102, 501, 1201, 1226], &[0]),
            BratislavaExchange => (
                "Bratislava stock exchange",
                &[106, 501, 705, 829, 1101, 1224, 1226],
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
impl BitsetCalendar {
    /// Czech banking days for PRIBOR. The exchange has additional year-end closures.
    pub fn czech_settlement() -> Self {
        let mut c = Self::european_annual(EuropeanMarket::PragueExchange);
        c.name = Arc::from("Czech settlement");
        c
    }

    /// Whole-day banking or exchange convention. The reference calendar
    /// classifies short Paris sessions on December 24 and 31 as holidays.
    /// Published exceptions include VIBER workday changes in 2013–2027 and
    /// Macedonian exchange schedules in 2020–2027. Outside the documented
    /// ranges the underlying QuantLib conventions apply.
    pub fn european(market: EuropeanMarket) -> Self {
        use EuropeanMarket::*;
        let mut c = Self::european_annual(market);
        match market {
            ViennaExchange => {
                // ATX sessions before Wiener Börse introduced holiday trading in 2019.
                c.apply_year_dates(
                    (
                        2017,
                        &[&[106, 525, 615, 815, 1101, 1208], &[510, 531, 815, 1101]],
                    ),
                    false,
                );
            }
            Hungary => {
                c.apply_year_dates(VIBER_CLOSED, false);
                c.apply_year_dates(VIBER_SATURDAYS, true);
            }
            BucharestExchange => c.apply_year_dates(BVB_CLOSED, false),
            MontenegroExchange => c.apply_year_dates(MNSE_CLOSED, false),
            PragueExchange => {
                c.add_fixed(2004, 1, 2);
                c.add_fixed(2004, 12, 31);
                // Prague Stock Exchange trading calendars.
                for year in 2020..=2027 {
                    c.add_fixed(year, 12, 31);
                }
            }
            ZagrebExchange => {
                // ZSE suspended all segments for the euro conversion.
                c.add_fixed(2022, 12, 29);
                c.add_fixed(2022, 12, 30);
            }
            BelgradeExchange => {
                // BELEX introduced the year-end maintenance closure in 2021.
                c.apply_year_dates((2019, &[&[1231], &[1231]]), true);
                c.apply_year_dates(BELEX_CLOSED, false);
            }
            MacedonianExchange => c.apply_year_dates(MSE_CLOSED, false),
            _ => {}
        }
        c
    }

    fn european_annual(market: EuropeanMarket) -> Self {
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
                    // OeNB bank holidays and additional Vienna Exchange trading days.
                    if market == AustrianSettlement && (2018..=2027).contains(&y) {
                        c.add_fixed(y, 12, 24);
                    } else if market == ViennaExchange && !(2023..=2027).contains(&y) {
                        c.set(em.add_days(49), false);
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
                GermanSettlement if y == 2017 => c.add_fixed(y, 10, 31),
                Frankfurt | Xetra => {
                    // FWB trading calendars. Some closures still permit settlement.
                    if (2003..=2027).contains(&y) {
                        c.add_fixed(y, 12, 31);
                    }
                    if y == 2007 || (2015..=2021).contains(&y) {
                        c.set(em.add_days(49), false);
                    }
                    if (2014..=2019).contains(&y) {
                        c.add_fixed(y, 10, 3);
                    }
                    if y == 2017 {
                        c.add_fixed(y, 10, 31);
                    }
                }
                Euwax => {
                    if matches!(y, 2026 | 2027) {
                        c.add_fixed(y, 12, 31);
                    } else {
                        c.set(em.add_days(49), false);
                    }
                }
                Hungary if y >= 2017 => c.set(em.add_days(-3), false),
                IcelandExchange => {
                    c.set(weekday_on_or_after(y, 4, 19, Weekday::Thursday), false);
                    c.nth_weekday(y, 8, Weekday::Monday, 1);
                    if (2024..=2027).contains(&y) {
                        c.add_fixed(y, 12, 24);
                        c.add_fixed(y, 12, 31);
                    }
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
                    if market == WarsawExchange && (2023..=2027).contains(&y) {
                        c.set(em.add_days(-3), false);
                    }
                }
                RomanianPublic | BucharestExchange => {
                    // Labour Code amendments 202/2008, 147/2012 and 176/2016.
                    // Retain the reference mask before the 2008 archive.
                    if y != 2008 {
                        c.add_fixed(y, 8, 15);
                        c.set(em.add_days(49), false);
                    }
                    if !(2008..2012).contains(&y) {
                        c.add_fixed(y, 11, 30);
                    }
                    if !(2008..2017).contains(&y) {
                        c.add_fixed(y, 1, 24);
                    }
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
                }
                BratislavaExchange => {
                    if y != 2026 {
                        c.add_fixed(y, 5, 8);
                        c.add_fixed(y, 9, 15);
                    }
                    if !(2025..=2027).contains(&y) {
                        c.add_fixed(y, 9, 1);
                        c.add_fixed(y, 11, 17);
                    }
                    if (2004..=2005).contains(&y) {
                        for day in 24..=31 {
                            c.add_fixed(y, 12, day)
                        }
                    } else if (2019..=2027).contains(&y) {
                        c.add_fixed(y, 12, 31);
                    }
                }
                PragueExchange | ZagrebExchange => {
                    if y >= 2016 {
                        c.set(em.add_days(-3), false)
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
                _ => {}
            }
        }
        c
    }
}

// Magyar Nemzeti Bank VIBER annual settlement calendars, including the 2026-11-16 revision.
#[rustfmt::skip]
const VIBER_CLOSED: YearDates = (2013, &[
    &[819, 1224, 1227], // 2013
    &[502, 1024, 1224], // 2014
    &[102, 821, 1224], // 2015
    &[314, 1031], // 2016
    &[], // 2017
    &[316, 430, 1022, 1102, 1224, 1231], // 2018
    &[819, 1224, 1227], // 2019
    &[821, 1224], // 2020
    &[1224], // 2021
    &[314, 1031], // 2022
    &[], // 2023
    &[819, 1224, 1227], // 2024
    &[502, 1024, 1224], // 2025
    &[102, 821, 1224], // 2026
    &[1224], // 2027
]);
#[rustfmt::skip]
const VIBER_SATURDAYS: YearDates = (2013, &[
    &[824, 1207, 1221], // 2013
    &[510, 1018, 1213], // 2014
    &[110, 808, 1212], // 2015
    &[305, 1015], // 2016
    &[], // 2017
    &[310, 421, 1013, 1110, 1201, 1215], // 2018
    &[810, 1207, 1214], // 2019
    &[829, 1212], // 2020
    &[1211], // 2021
    &[326, 1015], // 2022
    &[], // 2023
    &[803, 1207, 1214], // 2024
    &[517, 1018, 1213], // 2025
    &[110, 808], // 2026
]);

// BVB monthly bulletins, daily market indicators, and exchange closing notices.
#[rustfmt::skip]
const BVB_CLOSED: YearDates = (2008, &[
    &[502, 1224, 1229, 1230, 1231], // 2008
    &[1228, 1229, 1230, 1231], // 2009
    &[1224, 1231], // 2010
    &[], // 2011
    &[103, 1224, 1231], // 2012
    &[1224, 1231], // 2013
    &[1224, 1231], // 2014
    &[1224, 1231], // 2015
    &[], // 2016
    &[602], // 2017
    &[], // 2018
    &[1224, 1231], // 2019
    &[1224, 1231], // 2020
    &[1224, 1231], // 2021
    &[], // 2022
    &[], // 2023
    &[1224, 1231], // 2024
    &[1224, 1231], // 2025
    &[1224, 1231], // 2026
]);

// Montenegroberza annual decisions. The exchange publishes its own holiday bridges.
#[rustfmt::skip]
const MNSE_CLOSED: YearDates = (2023, &[
    &[103, 104, 105, 106, 414, 417, 523], // 2023
    &[103, 104, 105, 108, 503, 506, 715], // 2024
    &[103, 106, 107, 108, 418, 421, 715], // 2025
    &[105, 106, 107, 108, 410, 413], // 2026
    &[104, 105, 106, 107, 108, 430, 503, 1115], // 2027
]);

// BELEX calendar decisions, including the 2024 and 2025 amendments.
#[rustfmt::skip]
const BELEX_CLOSED: YearDates = (2020, &[
    &[103, 106], // 2020
    &[108], // 2021
    &[1230], // 2022
    &[104, 105, 106, 1229], // 2023
    &[108], // 2024
    &[103, 106, 1110], // 2025
    &[106], // 2026
    &[104], // 2027
]);

// MSE daily trading lists through 2027. Later rows retain QuantLib's estimated Eid dates.
#[rustfmt::skip]
const MSE_CLOSED: YearDates = (2020, &[
    &[106, 417, 525, 605, 803, 828, 1012, 1231], // 2020
    &[106, 119, 430, 513, 618, 1231], // 2021
    &[106, 119, 422, 502, 610, 1024, 1230], // 2022
    &[102, 106, 119, 414, 421, 602, 828, 1229], // 2023
    &[108, 119, 410, 503, 621, 828, 909, 1209, 1231], // 2024
    &[106, 331, 418, 606, 828, 1231], // 2025
    &[106, 119, 320, 410, 525, 529, 803, 828, 1012, 1231], // 2026
    &[106, 119, 309, 430, 618, 1231], // 2027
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
]);
