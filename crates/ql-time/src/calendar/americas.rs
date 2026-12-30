use super::{
    BitsetCalendar, BusinessDayConvention, Date, Weekday, easter_sunday, weekday_on_or_after,
};
use std::sync::Arc;

fn market(name: &'static str, mut year: impl FnMut(&mut BitsetCalendar, i32)) -> BitsetCalendar {
    let mut cal = BitsetCalendar::weekend_only();
    cal.name = Arc::from(name);
    for y in BitsetCalendar::START.year()..=BitsetCalendar::END.year() {
        year(&mut cal, y);
    }
    cal
}

fn weekday_dates(c: &mut BitsetCalendar, y: i32, m: u8, days: &[u8], w: Weekday) {
    for &day in days {
        let d = Date::from_ymd(y, m, day).expect("valid holiday");
        if d.weekday() == w {
            c.set(d, false);
        }
    }
}

impl BitsetCalendar {
    /// Canadian settlement convention, including observed Remembrance Day
    /// and (from 2021) National Day for Truth and Reconciliation.
    pub fn canada_settlement() -> Self {
        Self::canadian_market(true)
    }
    /// Toronto Stock Exchange trading days; banking-only holidays can trade.
    pub fn canada_tsx() -> Self {
        Self::canadian_market(false)
    }
    fn canadian_market(settlement: bool) -> Self {
        market(if settlement { "Canada" } else { "TSX" }, |c, y| {
            c.observe_on_monday(y, 1, 1);
            if y >= 2008 {
                c.nth_weekday(y, 2, Weekday::Monday, 3);
            }
            c.add_easter(y, -2);
            c.set(weekday_on_or_after(y, 5, 18, Weekday::Monday), false);
            c.observe_on_monday(y, 7, 1);
            c.nth_weekday(y, 8, Weekday::Monday, 1);
            c.nth_weekday(y, 9, Weekday::Monday, 1);
            c.nth_weekday(y, 10, Weekday::Monday, 2);
            if settlement {
                if y >= 2021 {
                    c.observe_on_monday(y, 9, 30);
                }
                c.observe_on_monday(y, 11, 11);
            }
            c.christmas_boxing_substitutes(y);
        })
    }

    /// Bolsa Mexicana de Valores, including the six-year presidential
    /// inauguration closure on October 1 from 2024.
    pub fn mexico_bmv() -> Self {
        market("Mexican stock exchange", |c, y| {
            for (m, d) in [(1, 1), (5, 1), (9, 16), (12, 12), (12, 25)] {
                c.add_fixed(y, m, d);
            }
            // CNBV annual closures and the January 25, 2006 amendment.
            if !(2001..=2005).contains(&y) {
                c.add_fixed(y, 11, 2);
            }
            if y < 2006 {
                c.add_fixed(y, 2, 5);
                c.add_fixed(y, 11, 20);
            } else {
                c.nth_weekday(y, 2, Weekday::Monday, 1);
                c.nth_weekday(y, 11, Weekday::Monday, 3);
            }
            if y <= 2006 {
                c.add_fixed(y, 3, 21);
            } else {
                c.nth_weekday(y, 3, Weekday::Monday, 3);
            }
            c.add_easter(y, -3);
            c.add_easter(y, -2);
            if y == 2000 {
                c.add_fixed(y, 5, 5);
            } else if y == 2010 {
                c.add_fixed(y, 9, 17); // CNBV resolution 5159251, bicentennial.
            }
            if matches!(y, 2000 | 2006 | 2012 | 2018) {
                c.add_fixed(y, 12, 1);
            } else if y >= 2024 && (y - 2024) % 6 == 0 {
                c.add_fixed(y, 10, 1);
            }
        })
    }

    /// Brazilian settlement convention; distinct from B3 exchange trading.
    pub fn brazil_settlement() -> Self {
        Self::brazilian_market(false)
    }
    /// BOVESPA/B3 exchange calendar. Ash Wednesday's shortened session trades.
    pub fn brazil_exchange() -> Self {
        Self::brazilian_market(true)
    }
    fn brazilian_market(exchange: bool) -> Self {
        market(if exchange { "BOVESPA" } else { "Brazil" }, |c, y| {
            for (m, d) in [
                (1, 1),
                (4, 21),
                (5, 1),
                (9, 7),
                (10, 12),
                (11, 2),
                (11, 15),
                (12, 25),
            ] {
                c.add_fixed(y, m, d);
            }
            let easter = easter_sunday(y);
            for k in [-48, -47, -2, 60] {
                c.set(easter.add_days(k), false);
            }
            // B3 circular 072/2020-PRE kept July 9 and November 20 open.
            if y >= 2024 || exchange && matches!(y, 2006..=2019 | 2021) {
                c.add_fixed(y, 11, 20);
            }
            if exchange {
                if y < 2022 {
                    c.add_fixed(y, 1, 25);
                    if y != 2020 {
                        c.add_fixed(y, 7, 9);
                    }
                }
                if y == 2014 {
                    c.add_fixed(y, 6, 12); // World Cup opening in São Paulo.
                }
                c.add_fixed(y, 12, 24);
                let last = c.adjust(
                    Date::from_ymd(y, 12, 31).unwrap(),
                    BusinessDayConvention::Preceding,
                );
                c.set(last, false);
            }
        })
    }

    /// QuantLib's historical MERVAL convention, not the current BYMA
    /// exchange bulletin. In particular the source omits Christmas Day and Carnival.
    pub fn argentina_merval() -> Self {
        market("Buenos Aires stock exchange", |c, y| {
            for (m, d) in [(1, 1), (5, 1), (5, 25), (7, 9), (12, 8), (12, 24), (12, 31)] {
                c.add_fixed(y, m, d);
            }
            c.add_easter(y, -3);
            c.add_easter(y, -2);
            c.nth_weekday(y, 6, Weekday::Monday, 3);
            c.nth_weekday(y, 8, Weekday::Monday, 3);
            weekday_dates(c, y, 10, &[10, 11, 12, 15, 16], Weekday::Monday);
            weekday_dates(c, y, 12, &[30], Weekday::Friday);
        })
    }

    /// Santiago Stock Exchange convention, including the Indigenous Peoples'
    /// Day at the June solstice from 2021 (a statutory exception in that year).
    pub fn chile_sse() -> Self {
        market("Santiago Stock Exchange", |c, y| {
            for (m, d) in [
                (1, 1),
                (5, 1),
                (5, 21),
                (8, 15),
                (9, 18),
                (9, 19),
                (11, 1),
                (12, 8),
                (12, 25),
                (12, 31),
            ] {
                c.add_fixed(y, m, d);
            }
            // Laws 19.668 and 20.148. The Virgin of Carmen holiday
            // replaced the Monday preceding Corpus Christi in 2007.
            if (2000..=2006).contains(&y) {
                c.add_easter(y, 57);
            } else {
                c.add_fixed(y, 7, 16);
            }
            if y > 2016 {
                weekday_dates(c, y, 1, &[2], Weekday::Monday);
            }
            match y {
                2010 => {
                    c.add_fixed(y, 9, 17); // Bicentennial, law 20.450.
                    c.add_fixed(y, 9, 20);
                }
                2017 => c.add_fixed(y, 4, 19),
                2018 => c.add_fixed(y, 1, 16),
                2022 => c.add_fixed(y, 9, 16),
                _ => {}
            }
            c.add_easter(y, -2);
            if y >= 2021 {
                c.add_fixed(y, 6, SOLSTICE[(y - 2021) as usize]);
            }
            weekday_dates(c, y, 6, &[26, 27, 28, 29], Weekday::Monday);
            weekday_dates(c, y, 7, &[2], Weekday::Monday);
            if y >= 2007 {
                weekday_dates(c, y, 9, &[17], Weekday::Monday);
                weekday_dates(c, y, 9, &[20], Weekday::Friday);
            }
            if y > 2016 {
                weekday_dates(c, y, 9, &[17], Weekday::Friday);
            }
            weekday_dates(c, y, 10, &[9, 10, 11, 12, 15], Weekday::Monday);
            if y >= 2008 {
                let d = Date::from_ymd(y, 10, 31).unwrap();
                let shift = match d.weekday() {
                    Weekday::Tuesday => -4,
                    Weekday::Wednesday => 2,
                    _ => 0,
                };
                c.set(d.add_days(shift), false);
            }
        })
    }

    /// US settlement, with Saturday July 4 observed on Friday even after 2014.
    pub fn us_settlement() -> Self {
        let mut c = Self::us_libor_impact();
        c.name = Arc::from("US settlement");
        for y in 2015..=Self::END.year() {
            c.observed_fixed(y, 7, 4, true);
        }
        c
    }
    /// US government bond trading days, not a Fedwire or SOFR fixing calendar.
    /// A Good Friday payroll release from 1996 is an early close, not a full close.
    pub fn us_government_bond() -> Self {
        let mut c = Self::us_sofr();
        c.name = Arc::from("US government bond market");
        for y in 1996..=Self::END.year() {
            let friday = easter_sunday(y).add_days(-2);
            if friday.day() <= 7 {
                c.set(friday, true);
            }
        }
        c
    }
    /// NERC business days, not a complete hourly power delivery profile.
    pub fn us_nerc() -> Self {
        market("North American Energy Reliability Council", |c, y| {
            for (m, d) in [(1, 1), (7, 4), (12, 25)] {
                c.observed_fixed(y, m, d, false);
            }
            if y >= 1971 {
                c.last_weekday(y, 5, Weekday::Monday);
            } else {
                c.observed_fixed(y, 5, 30, true);
            }
            c.nth_weekday(y, 9, Weekday::Monday, 1);
            c.nth_weekday(y, 11, Weekday::Thursday, 4);
        })
    }
}

// Day in June: published solstice convention over the bitset domain.
#[rustfmt::skip]
const SOLSTICE: [u8; 135] = [
    21, 21, 21, 20, 20, 21, 21, 20, 20, // 2021–2029
    21, 21, 20, 20, 21, 21, 20, 20, 21, 21, // 2030–2039
    20, 20, 21, 21, 20, 20, 21, 21, 20, 20, // 2040–2049
    20, 21, 20, 20, 20, 21, 20, 20, 20, 21, // 2050–2059
    20, 20, 20, 21, 20, 20, 20, 21, 20, 20, // 2060–2069
    20, 21, 20, 20, 20, 21, 20, 20, 20, 20, // 2070–2079
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, // 2080–2089
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, // 2090–2099
    21, 21, 21, 21, 21, 21, 21, 21, 20, 21, // 2100–2109
    21, 21, 20, 21, 21, 21, 20, 21, 21, 21, // 2110–2119
    20, 21, 21, 21, 20, 21, 21, 21, 20, 21, // 2120–2129
    21, 21, 20, 21, 21, 21, 20, 20, 21, 21, // 2130–2139
    20, 20, 21, 21, 20, 20, 21, 21, 20, 20, // 2140–2149
    21, 21, 20, 20, 21, 21, // 2150–2155
];
