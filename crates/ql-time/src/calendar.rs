use crate::date::{Date, Frequency, Period, TimeError, Weekday, days_in_month};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use thiserror::Error;

mod americas;
mod east_asia;
mod eurasia;
pub use eurasia::{RussiaMarket, UzbekistanMarket, islamic_holidays};
mod europe;
pub use europe::EuropeanMarket;
mod index_markets;
mod india;
mod indonesia;
mod middle_east;
pub use middle_east::{IsraelMarket, SaudiArabiaMarket};
mod oceania_africa;
pub use oceania_africa::NewZealandMarket;
mod taiwan;

pub(crate) const START_DAY: i32 = -25_567; // 1900-01-01 relative to 1970-01-01
pub(crate) const END_DAY: i32 = 67_934; // 2155-12-31
const N_WORDS: usize = 1461;
type YearDates = (i32, &'static [&'static [u16]]);

fn weekday_on_or_after(y: i32, m: u8, d: u8, w: Weekday) -> Date {
    let mut k = Date::from_ymd(y, m, d).expect("annual calendar date");
    while k.weekday() != w {
        k = k.add_days(1);
    }
    k
}

pub(crate) const fn weekday_bit(w: Weekday) -> u8 {
    1 << w as u8
}

pub const WEEKEND_MASK_SAT_SUN: u8 = weekday_bit(Weekday::Saturday) | weekday_bit(Weekday::Sunday);

#[derive(Clone, Copy, PartialEq, Eq)]
enum UsMarket {
    Nyse,
    Sofr,
    LegacyFederal,
    FederalReserve,
    LiborImpact,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BusinessDayConvention {
    Unadjusted,
    Following,
    ModifiedFollowing,
    Preceding,
    ModifiedPreceding,
    HalfMonthModifiedFollowing,
    /// Closest business day, preferring the following day at a tie.
    Nearest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum CalendarMaskError {
    #[error("calendar mask start is after its end")]
    InvalidRange,
    #[error("calendar mask length does not match its date range")]
    LengthMismatch,
    #[error("calendar mask range is outside the bitset domain")]
    OutOfRange,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitsetCalendar {
    pub name: Arc<str>,
    pub(crate) bits: [u64; N_WORDS],
    pub(crate) weekend_mask: u8,
}
impl BitsetCalendar {
    pub const START: Date = Date::from_days(START_DAY);
    pub const END: Date = Date::from_days(END_DAY);

    pub const fn weekday_mask(w: Weekday) -> u8 {
        weekday_bit(w)
    }

    pub fn new(name: impl Into<Arc<str>>) -> Self {
        Self {
            name: name.into(),
            bits: [0; N_WORDS],
            weekend_mask: WEEKEND_MASK_SAT_SUN,
        }
    }

    /// Construct a calendar whose open days in `1900..=2155` and out-of-range
    /// fallback are initialized from `weekend_mask` (`0` = all days open).
    pub fn with_weekend_mask(name: impl Into<Arc<str>>, weekend_mask: u8) -> Self {
        let mut c = Self {
            name: name.into(),
            bits: [0; N_WORDS],
            weekend_mask: weekend_mask & 0x7f,
        };
        c.fill_from_weekend_mask();
        c
    }

    /// Calendar with no weekends and no holidays (`QuantLib::NullCalendar`),
    /// open on every civil date including outside `1900..=2155`.
    pub fn null_calendar() -> Self {
        Self::with_weekend_mask("Null", 0)
    }

    /// Empty bespoke calendar (`QuantLib::BespokeCalendar`) starting with no
    /// weekends or holidays; configure weekend days via [`Self::add_weekend`]
    /// or [`Self::with_weekend`] and date overrides via [`Self::add_holiday`].
    pub fn bespoke(name: impl Into<Arc<str>>) -> Self {
        Self::with_weekend_mask(name, 0)
    }

    pub fn weekend_mask(&self) -> u8 {
        self.weekend_mask
    }

    pub fn is_weekend(&self, w: Weekday) -> bool {
        (self.weekend_mask & weekday_bit(w)) != 0
    }

    /// Mark `w` as part of the weekend, closing all occurrences in `1900..=2155`
    /// and adding `w` to the out-of-range weekend fallback mask.
    pub fn add_weekend(&mut self, w: Weekday) -> &mut Self {
        self.weekend_mask |= weekday_bit(w);
        let mut day = START_DAY;
        while day <= END_DAY && Date::from_days(day).weekday() != w {
            day += 1;
        }
        while day <= END_DAY {
            self.set(Date::from_days(day), false);
            day += 7;
        }
        self
    }

    pub fn with_weekend(mut self, w: Weekday) -> Self {
        self.add_weekend(w);
        self
    }

    /// Build a value-owned calendar from an explicit inclusive business-day
    /// mask.  The checked constructor keeps callers away from the private
    /// bitset representation and is suitable for versioned exchange data.
    pub fn from_business_day_mask(
        name: impl Into<Arc<str>>,
        start: Date,
        end: Date,
        mask: &[bool],
    ) -> Result<Self, CalendarMaskError> {
        if start > end {
            return Err(CalendarMaskError::InvalidRange);
        }
        if start.0 < START_DAY || end.0 > END_DAY {
            return Err(CalendarMaskError::OutOfRange);
        }
        let expected = (i64::from(end.0) - i64::from(start.0) + 1) as usize;
        if mask.len() != expected {
            return Err(CalendarMaskError::LengthMismatch);
        }
        let mut calendar = Self::new(name);
        for (offset, business) in mask.iter().copied().enumerate() {
            calendar.set(start.add_days(offset as i32), business);
        }
        Ok(calendar)
    }
    pub fn weekend_only() -> Self {
        Self::with_weekend_mask("Weekend", WEEKEND_MASK_SAT_SUN)
    }
    /// QuantLib `WeekendsOnly` calendar (`"weekends only"`).
    pub fn weekends_only() -> Self {
        Self::with_weekend_mask("weekends only", WEEKEND_MASK_SAT_SUN)
    }
    pub fn target() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("TARGET2");
        for y in 1900..=2155 {
            c.add_fixed(y, 1, 1);
            c.add_fixed(y, 12, 25);
            if y >= 2000 {
                let e = easter_sunday(y);
                c.set(e.add_days(-2), false);
                c.set(e.add_days(1), false);
                c.add_fixed(y, 5, 1);
                c.add_fixed(y, 12, 26);
            }
            if matches!(y, 1998 | 1999 | 2001) {
                c.add_fixed(y, 12, 31);
            }
        }
        c
    }
    pub fn us_sofr() -> Self {
        Self::us_market(UsMarket::Sofr)
    }
    /// NYSE full-day closures, retaining Saturday and Sunday weekends throughout.
    /// Historical observance follows the NYSE's [2011 holiday and special closing record](
    /// https://web.archive.org/web/20150711120027id_/http://www1.nyse.com/pdfs/closings.pdf).
    pub fn us_nyse() -> Self {
        Self::us_market(UsMarket::Nyse)
    }
    /// Federal Reserve Bankwire holidays, distinct from the SOFR fixing calendar.
    pub fn us_federal_reserve() -> Self {
        Self::us_market(UsMarket::FederalReserve)
    }
    /// US settlement calendar with the historical USD LIBOR Independence Day exception.
    pub fn us_libor_impact() -> Self {
        Self::us_market(UsMarket::LiborImpact)
    }
    fn us_market(market: UsMarket) -> Self {
        let nyse = market == UsMarket::Nyse;
        let legacy = market == UsMarket::LegacyFederal;
        let fedwire = market == UsMarket::FederalReserve;
        let libor = market == UsMarket::LiborImpact;
        let mlk_start = match market {
            UsMarket::Nyse => 1998,
            UsMarket::Sofr | UsMarket::FederalReserve | UsMarket::LiborImpact => 1983,
            UsMarket::LegacyFederal => 1900,
        };
        let juneteenth_start = if legacy { 2021 } else { 2022 };
        let mut c = Self::weekend_only();
        c.name = Arc::from(match market {
            UsMarket::Nyse => "US-NYSE",
            UsMarket::Sofr | UsMarket::LegacyFederal => "US-SOFR",
            UsMarket::FederalReserve => "Federal Reserve Bankwire System",
            UsMarket::LiborImpact => "US with Libor impact",
        });
        for y in 1900..=2155 {
            c.observed_fixed(y, 1, 1, legacy || libor);
            if y >= mlk_start {
                c.nth_weekday(y, 1, Weekday::Monday, 3); // MLK Day
            }
            if legacy || y >= 1971 {
                c.nth_weekday(y, 2, Weekday::Monday, 3);
                c.last_weekday(y, 5, Weekday::Monday);
            } else {
                // NYSE Friday observance began July 1959. May 29, 1970 was open.
                c.observed_fixed(y, 2, 22, !nyse || y >= 1960); // Washington's Birthday
                c.observed_fixed(y, 5, 30, !nyse || (1960..1970).contains(&y)); // Memorial Day
            }
            if !libor && !fedwire && !(nyse && matches!(y, 1906 | 1907)) {
                c.add_easter(y, -2);
            }
            if y >= juneteenth_start {
                c.observed_fixed(y, 6, 19, !fedwire);
            }
            let friday = !fedwire && (!nyse || y >= 1959);
            if libor && y >= 2015 {
                c.add_fixed(y, 7, 4);
            } else {
                c.observed_fixed(y, 7, 4, friday);
            }
            c.nth_weekday(y, 9, Weekday::Monday, 1);
            c.observed_fixed(y, 12, 25, friday);
            if nyse {
                c.nyse_holidays(y);
            } else {
                c.nth_weekday(y, 11, Weekday::Thursday, 4);
                if legacy || y >= 1971 {
                    c.nth_weekday(y, 10, Weekday::Monday, 2); // Columbus Day
                }
                if !legacy && (1971..=1977).contains(&y) {
                    c.nth_weekday(y, 10, Weekday::Monday, 4); // Veterans Day
                } else {
                    c.observed_fixed(y, 11, 11, legacy || libor);
                }
            }
        }
        if matches!(market, UsMarket::Nyse | UsMarket::Sofr) {
            for (y, m, d) in [(2001, 9, 12), (2004, 6, 11), (2012, 10, 30), (2018, 12, 5)] {
                c.add_fixed(y, m, d);
            }
        }
        if nyse {
            c.close_range((1914, 7, 31), (1914, 11, 27)); // World War I
            c.close_range((1933, 3, 6), (1933, 3, 14)); // bank holiday
            for (y, m, d) in [
                (1900, 12, 24),
                (1901, 7, 5),
                (1901, 9, 19),
                (1903, 4, 22),
                (1917, 6, 5),
                (1918, 1, 28),
                (1918, 2, 4),
                (1918, 2, 11),
                (1918, 9, 12),
                (1919, 3, 25),
                (1919, 5, 6),
                (1919, 9, 10),
                (1923, 8, 3),
                (1923, 8, 10),
                (1927, 6, 13),
                (1929, 11, 1),
                (1929, 11, 29),
                (1945, 8, 15),
                (1945, 8, 16),
                (1945, 12, 24),
                (1954, 12, 24),
                (1956, 12, 24),
                (1958, 12, 26),
                (1961, 5, 29),
                (1963, 11, 25),
                (1965, 12, 24),
                (1968, 2, 12),
                (1968, 4, 9),
                (1968, 7, 5),
                (1968, 11, 11),
                (1969, 2, 10),
                (1969, 3, 31),
                (1969, 7, 21),
                (1972, 12, 28),
                (1973, 1, 25),
                (1977, 7, 14),
                (1985, 9, 27),
                (1994, 4, 27),
                (2001, 9, 11),
                (2001, 9, 13),
                (2001, 9, 14),
                (2007, 1, 2),
                (2012, 10, 29),
                (2025, 1, 9),
            ] {
                c.add_fixed(y, m, d);
            }
            // During the 1968 paperwork crisis a holiday replaced the Wednesday closure.
            let mut d = Date::from_ymd(1968, 6, 12).expect("valid closure date");
            while d.year() == 1968 {
                if (-2..=2).all(|offset| c.is_business_day(d.add_days(offset))) {
                    c.set(d, false);
                }
                d = d.add_days(7);
            }
        }
        c
    }
    fn nyse_holidays(&mut self, y: i32) {
        if y <= 1953 {
            self.observed_fixed(y, 2, 12, false); // Lincoln's Birthday
            if y >= 1909 {
                self.observed_fixed(y, 10, 12, false); // Columbus Day
            }
            if matches!(y, 1918 | 1921 | 1934..=1953) {
                self.observed_fixed(y, 11, 11, false); // Armistice Day
            }
        }
        if y <= 1968 || (y <= 1980 && y % 4 == 0) {
            // Election Day is the Tuesday after the first Monday.
            let monday =
                crate::nth_weekday_of_month(y, 11, Weekday::Monday, 1).expect("valid November");
            self.set(monday.add_days(1), false);
        }
        // Thanksgiving moved from the last to the penultimate Thursday in
        // 1939, then to the fourth Thursday from 1942.
        match y {
            ..=1938 => self.last_weekday(y, 11, Weekday::Thursday),
            1940 | 1941 => self.nth_weekday(y, 11, Weekday::Thursday, 3),
            _ => self.nth_weekday(y, 11, Weekday::Thursday, 4),
        }
    }
    pub fn uk_settlement() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("UK-Settlement");
        for y in 1900..=2155 {
            c.uk_holidays(y);
        }
        c
    }
    fn fill_from_weekend_mask(&mut self) {
        if self.weekend_mask == 0 {
            self.bits[..N_WORDS - 1].fill(u64::MAX);
            let last_bits = ((END_DAY - START_DAY + 1) as usize) & 63;
            self.bits[N_WORDS - 1] = if last_bits == 0 {
                u64::MAX
            } else {
                (1u64 << last_bits) - 1
            };
            return;
        }
        self.bits = [0; N_WORDS];
        for day in START_DAY..=END_DAY {
            let d = Date::from_days(day);
            if (self.weekend_mask & weekday_bit(d.weekday())) == 0 {
                self.set(d, true);
            }
        }
    }
    fn close_range(&mut self, start: (i32, u8, u8), end: (i32, u8, u8)) {
        let lo = Date::from_ymd(start.0, start.1, start.2).expect("valid range start");
        let hi = Date::from_ymd(end.0, end.1, end.2).expect("valid range end");
        for day in lo.days()..=hi.days() {
            self.set(Date::from_days(day), false);
        }
    }
    // Consecutive annual rows, each containing dates as MMDD.
    fn apply_year_dates(&mut self, (start, rows): YearDates, open: bool) {
        for (i, days) in rows.iter().enumerate() {
            for &md in *days {
                let d = Date::from_ymd(start + i as i32, (md / 100) as u8, (md % 100) as u8)
                    .expect("valid tabulated date");
                self.set(d, open);
            }
        }
    }
    fn add_fixed(&mut self, y: i32, m: u8, d: u8) {
        if let Ok(x) = Date::from_ymd(y, m, d) {
            self.set(x, false);
        }
    }
    fn observed_fixed(&mut self, y: i32, m: u8, d: u8, friday_if_saturday: bool) {
        if let Ok(x) = Date::from_ymd(y, m, d) {
            self.set(x, false);
            match x.weekday() {
                Weekday::Saturday if friday_if_saturday => self.set(x.add_days(-1), false),
                Weekday::Sunday => self.set(x.add_days(1), false),
                _ => {}
            }
        }
    }
    fn add_easter(&mut self, y: i32, offset: i32) {
        let e = easter_sunday(y);
        self.set(e.add_days(offset), false);
    }
    fn nth_weekday(&mut self, y: i32, m: u8, w: Weekday, n: u8) {
        if let Ok(d) = crate::nth_weekday_of_month(y, m, w, n) {
            self.set(d, false);
        }
    }
    fn last_weekday(&mut self, y: i32, m: u8, w: Weekday) {
        if let Ok(mut d) = Date::from_ymd(y, m, crate::date::days_in_month(y, m)) {
            while d.weekday() != w {
                d = d.add_days(-1);
            }
            self.set(d, false);
        }
    }
    fn observe_on_monday(&mut self, y: i32, m: u8, d: u8) {
        if let Ok(date) = Date::from_ymd(y, m, d) {
            self.set(date, false);
            match date.weekday() {
                Weekday::Saturday => self.set(date.add_days(2), false),
                Weekday::Sunday => self.set(date.add_days(1), false),
                _ => {}
            }
        }
    }
    fn uk_holidays(&mut self, y: i32) {
        self.observe_on_monday(y, 1, 1);
        let e = easter_sunday(y);
        self.set(e.add_days(-2), false);
        self.set(e.add_days(1), false);
        if matches!(y, 1995 | 2020) {
            self.add_fixed(y, 5, 8); // VE Day anniversary
        } else {
            self.nth_weekday(y, 5, Weekday::Monday, 1);
        }
        // Jubilee bank holidays replace the usual spring bank holiday.
        let jubilee = match y {
            2002 => Some(3),
            2012 => Some(4),
            2022 => Some(2),
            _ => None,
        };
        if let Some(first) = jubilee {
            self.add_fixed(y, 6, first);
            self.add_fixed(y, 6, first + 1);
        } else {
            self.last_weekday(y, 5, Weekday::Monday);
        }
        match y {
            1999 => self.add_fixed(y, 12, 31),
            2011 => self.add_fixed(y, 4, 29),
            2022 => self.add_fixed(y, 9, 19),
            2023 => self.add_fixed(y, 5, 8),
            _ => {}
        }
        self.last_weekday(y, 8, Weekday::Monday);
        self.christmas_boxing_substitutes(y);
    }
    fn christmas_boxing_substitutes(&mut self, y: i32) {
        if let Ok(christmas) = Date::from_ymd(y, 12, 25)
            && let Ok(boxing) = Date::from_ymd(y, 12, 26)
        {
            self.set(christmas, false);
            self.set(boxing, false);
            match (christmas.weekday(), boxing.weekday()) {
                (Weekday::Saturday, Weekday::Sunday) => {
                    self.set(boxing.add_days(1), false); // Mon 27
                    self.set(boxing.add_days(2), false); // Tue 28
                }
                (Weekday::Sunday, _) => self.set(boxing.add_days(1), false),
                (_, Weekday::Saturday) => self.set(boxing.add_days(2), false),
                (_, Weekday::Sunday) => self.set(boxing.add_days(1), false),
                _ => {}
            }
        }
    }
    #[inline(always)]
    pub fn is_business_day(&self, d: Date) -> bool {
        if d.0 < START_DAY || d.0 > END_DAY {
            return (self.weekend_mask & weekday_bit(d.weekday())) == 0;
        }
        let i = (d.0 - START_DAY) as usize;
        ((self.bits[i >> 6] >> (i & 63)) & 1) != 0
    }
    #[inline]
    fn set(&mut self, d: Date, business: bool) {
        if d.0 < START_DAY || d.0 > END_DAY {
            return;
        }
        let i = (d.0 - START_DAY) as usize;
        let bit = 1u64 << (i & 63);
        if business {
            self.bits[i >> 6] |= bit
        } else {
            self.bits[i >> 6] &= !bit
        }
    }
    /// Override one date in this value-owned calendar. Removing a holiday
    /// can open a weekend (for example, an exceptional exchange session).
    pub fn add_holiday(&mut self, date: Date) -> Result<(), CalendarMaskError> {
        self.override_day(date, false)
    }
    pub fn remove_holiday(&mut self, date: Date) -> Result<(), CalendarMaskError> {
        self.override_day(date, true)
    }
    fn override_day(&mut self, date: Date, open: bool) -> Result<(), CalendarMaskError> {
        if !(Self::START..=Self::END).contains(&date) {
            return Err(CalendarMaskError::OutOfRange);
        }
        self.set(date, open);
        Ok(())
    }
    pub fn join(&self, other: &Self, name: &str) -> Self {
        self.join_holidays(other, name)
    }

    pub fn join_holidays(&self, other: &Self, name: &str) -> Self {
        let mut c = Self::new(Arc::<str>::from(name));
        c.weekend_mask = self.weekend_mask | other.weekend_mask;
        for i in 0..N_WORDS {
            c.bits[i] = self.bits[i] & other.bits[i];
        }
        c
    }
    /// A date is open if either constituent calendar is open.
    pub fn join_business_days(&self, other: &Self, name: &str) -> Self {
        let mut c = Self::new(Arc::<str>::from(name));
        c.weekend_mask = self.weekend_mask & other.weekend_mask;
        for i in 0..N_WORDS {
            c.bits[i] = self.bits[i] | other.bits[i];
        }
        c
    }

    /// Find the nth open date strictly after (positive) or before (negative) d.
    fn seek_business_day(&self, date: Date, n: i32) -> Result<Date, TimeError> {
        let d = i64::from(date.0);
        let distance = i64::from(n).abs();
        date.first_matching_day(n, |candidate| {
            let end = i64::from(candidate.0);
            let count = if n > 0 {
                self.count_half_open(d + 1, end + 1)
            } else {
                self.count_half_open(end, d)
            };
            count >= distance
        })
    }

    pub fn try_adjust(&self, d: Date, bdc: BusinessDayConvention) -> Result<Date, TimeError> {
        use BusinessDayConvention::*;
        if bdc == Unadjusted || self.is_business_day(d) {
            return Ok(d);
        }
        let same_month = |x: Date| (x.year(), x.month()) == (d.year(), d.month());
        match bdc {
            Following | ModifiedFollowing | HalfMonthModifiedFollowing => {
                let next = self.seek_business_day(d, 1)?;
                if bdc != Following
                    && (!same_month(next)
                        || (bdc == HalfMonthModifiedFollowing && d.day() <= 15 && next.day() > 15))
                {
                    self.seek_business_day(d, -1)
                } else {
                    Ok(next)
                }
            }
            Preceding | ModifiedPreceding => {
                let prev = self.seek_business_day(d, -1)?;
                if bdc == ModifiedPreceding && !same_month(prev) {
                    self.seek_business_day(d, 1)
                } else {
                    Ok(prev)
                }
            }
            Nearest => match (self.seek_business_day(d, 1), self.seek_business_day(d, -1)) {
                (Ok(next), Ok(prev))
                    if i64::from(next.0) - i64::from(d.0) > i64::from(d.0) - i64::from(prev.0) =>
                {
                    Ok(prev)
                }
                (Ok(next), _) => Ok(next),
                (_, prev) => prev,
            },
            Unadjusted => Ok(d),
        }
    }

    pub fn adjust(&self, d: Date, bdc: BusinessDayConvention) -> Date {
        self.try_adjust(d, bdc).unwrap_or(d)
    }

    /// Last open date in d's civil month. An entirely closed month has no business EOM.
    pub fn try_end_of_month(&self, d: Date) -> Result<Date, TimeError> {
        let (y, m, _) = d.ymd();
        let end = Date::from_ymd(y, m, days_in_month(y, m))?;
        let result = self.try_adjust(end, BusinessDayConvention::Preceding)?;
        if (result.year(), result.month()) != (y, m) {
            return Err(TimeError::InvalidSchedule("month contains no business day"));
        }
        Ok(result)
    }

    /// Includes any holidays after the last open day of the month.
    pub fn try_is_end_of_month(&self, d: Date) -> Result<bool, TimeError> {
        Ok(d >= self.try_end_of_month(d)?)
    }

    /// Market-period advance. A nonzero day lag counts open days (excluding d)
    /// regardless of convention. Weeks use civil days; months/years honor
    /// business EOM for adjusted conventions and civil EOM for Unadjusted.
    pub fn try_advance(
        &self,
        d: Date,
        p: Period,
        bdc: BusinessDayConvention,
        eom: bool,
    ) -> Result<Date, TimeError> {
        let n = match p {
            Period::Days(n)
            | Period::Weeks(n)
            | Period::Months(n)
            | Period::Years(n)
            | Period::Frequency(n, _) => n,
        };
        if n == 0 {
            return self.try_adjust(d, bdc);
        }
        if matches!(p, Period::Days(_) | Period::Frequency(_, Frequency::Daily)) {
            return self.seek_business_day(d, n);
        }
        if bdc == BusinessDayConvention::Unadjusted {
            return d.try_add_period(p, eom);
        }
        let shifted = d.try_add_period(p, false)?;
        if eom && p.months() != 0 && self.try_is_end_of_month(d)? {
            return self.try_end_of_month(shifted);
        }
        self.try_adjust(shifted, bdc)
    }

    /// Legacy civil-period addition followed by adjustment. For a settlement
    /// lag in business days or a market EOM roll, use [`Self::try_advance`].
    pub fn advance(&self, d: Date, p: Period, bdc: BusinessDayConvention, eom: bool) -> Date {
        self.adjust(d.add_period(p, eom), bdc)
    }

    /// Legacy signed count on the canonical half-open interval [earlier,later).
    pub fn business_days_between(&self, d1: Date, d2: Date) -> i32 {
        let (a, b) = (i64::from(d1.0), i64::from(d2.0));
        let count = if a <= b {
            self.count_half_open(a, b)
        } else {
            -self.count_half_open(b, a)
        };
        count.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }

    /// Directed business-day count with inclusion flags attached to the
    /// original arguments. On equal dates both endpoints must be included.
    pub fn business_days_between_with(
        &self,
        d1: Date,
        d2: Date,
        include_first: bool,
        include_last: bool,
    ) -> i64 {
        let (a, b) = (i64::from(d1.0), i64::from(d2.0));
        if a <= b {
            self.count_half_open(a + i64::from(!include_first), b + i64::from(include_last))
        } else {
            -self.count_half_open(b + i64::from(!include_last), a + i64::from(include_first))
        }
    }

    // Wide endpoints allow half-open intervals to include i32::MAX.
    fn count_half_open(&self, a: i64, b: i64) -> i64 {
        if a >= b {
            return 0;
        }
        let mut n: i64 = 0;
        let lo = a.max(i64::from(START_DAY));
        let hi = b.min(i64::from(END_DAY) + 1);
        if lo < hi {
            let start = (lo - i64::from(START_DAY)) as usize;
            let end = (hi - i64::from(START_DAY)) as usize; // exclusive
            let first_word = start >> 6;
            let last_word = (end - 1) >> 6;
            if first_word == last_word {
                let from = start & 63;
                let to = ((end - 1) & 63) + 1;
                let width_mask = if to == 64 { u64::MAX } else { (1u64 << to) - 1 };
                n += (self.bits[first_word] & width_mask & (!0u64 << from)).count_ones() as i64;
            } else {
                n += (self.bits[first_word] & (!0u64 << (start & 63))).count_ones() as i64;
                n += self.bits[first_word + 1..last_word]
                    .iter()
                    .map(|word| word.count_ones() as i64)
                    .sum::<i64>();
                let last_bits = ((end - 1) & 63) + 1;
                let last_mask = if last_bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << last_bits) - 1
                };
                n += (self.bits[last_word] & last_mask).count_ones() as i64;
            }
        }
        // Handle portions outside the precomputed range (normally only when
        // users request dates beyond 2155/1900).
        n + open_days_in_half_open_range(a, b.min(i64::from(START_DAY)), self.weekend_mask)
            + open_days_in_half_open_range(a.max(i64::from(END_DAY) + 1), b, self.weekend_mask)
    }
    pub fn holidays_word(&self, i: usize) -> u64 {
        self.bits.get(i).copied().unwrap_or(0)
    }

    /// Preserves the legacy US holiday mask and its historical calendar name.
    pub fn us_federal() -> Self {
        Self::us_market(UsMarket::LegacyFederal)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn is_holiday(&self, d: Date) -> bool {
        !self.is_business_day(d)
    }
}

fn open_days_in_half_open_range(lo: i64, hi: i64, weekend_mask: u8) -> i64 {
    if lo >= hi {
        return 0;
    }
    let mask = weekend_mask & 0x7f;
    let total = hi - lo;
    if mask == 0 {
        return total;
    }
    if mask == 0x7f {
        return 0;
    }
    let open_per_week = 7 - i64::from(mask.count_ones());
    let full_weeks = total / 7;
    let rem = total % 7;
    let mut count = full_weeks * open_per_week;
    for k in 0..rem {
        if (mask & weekday_bit(Date::from_days((lo + k) as i32).weekday())) == 0 {
            count += 1;
        }
    }
    count
}

fn easter_sunday(y: i32) -> Date {
    let a = y % 19;
    let b = y / 100;
    let c = y % 100;
    let d = b / 4;
    let e = b % 4;
    let f = (b + 8) / 25;
    let g = (b - f + 1) / 3;
    let h = (19 * a + b - d - g + 15) % 30;
    let i = c / 4;
    let k = c % 4;
    let l = (32 + 2 * e + 2 * i - h - k) % 7;
    let m = (a + 11 * h + 22 * l) / 451;
    let month = (h + l - 7 * m + 114) / 31;
    let day = (h + l - 7 * m + 114) % 31 + 1;
    Date::from_ymd(y, month as u8, day as u8).expect("easter")
}
