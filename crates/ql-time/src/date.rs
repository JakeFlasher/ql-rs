use serde::{Deserialize, Serialize};
use thiserror::Error;

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Date(pub i32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum TimeError {
    #[error("invalid date: {0:04}-{1:02}-{2:02}")]
    InvalidDate(i32, u8, u8),
    #[error("invalid month {0}")]
    InvalidMonth(u8),
    #[error("date out of supported calendar range")]
    OutOfRange,
    #[error("invalid schedule: {0}")]
    InvalidSchedule(&'static str),
    #[error("invalid cycle code: {0}")]
    InvalidCode(&'static str),
    #[error("invalid day count: {0}")]
    InvalidDayCount(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Weekday {
    Monday,
    Tuesday,
    Wednesday,
    Thursday,
    Friday,
    Saturday,
    Sunday,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Frequency {
    Once,
    NoFrequency,
    Annual,
    Semiannual,
    Biannual,
    Quarterly,
    EveryFourthMonth,
    Bimonthly,
    Monthly,
    Weekly,
    Daily,
}

impl Frequency {
    pub fn months(self) -> i32 {
        match self {
            Self::Once | Self::NoFrequency | Self::Weekly | Self::Daily => 0,
            Self::Annual => 12,
            Self::Semiannual | Self::Biannual => 6,
            Self::Quarterly => 3,
            Self::EveryFourthMonth => 4,
            Self::Bimonthly => 2,
            Self::Monthly => 1,
        }
    }
    pub fn periods_per_year(self) -> i32 {
        match self {
            Self::Once | Self::NoFrequency | Self::Annual => 1,
            Self::Semiannual | Self::Biannual => 2,
            Self::Quarterly => 4,
            Self::EveryFourthMonth => 3,
            Self::Bimonthly => 6,
            Self::Monthly => 12,
            Self::Weekly => 52,
            Self::Daily => 365,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Period {
    Days(i32),
    Weeks(i32),
    Months(i32),
    Years(i32),
    Frequency(i32, Frequency),
}
impl Period {
    /// Reverse a positive, recurring coupon tenor without changing its unit.
    pub(crate) fn backward_tenor(self) -> Option<Self> {
        match self {
            Self::Days(n) if n > 0 => Some(Self::Days(-n)),
            Self::Weeks(n) if n > 0 => Some(Self::Weeks(-n)),
            Self::Months(n) if n > 0 => Some(Self::Months(-n)),
            Self::Years(n) if n > 0 => Some(Self::Years(-n)),
            Self::Frequency(_, Frequency::Once | Frequency::NoFrequency) => None,
            Self::Frequency(n, f) if n > 0 => Some(Self::Frequency(-n, f)),
            _ => None,
        }
    }

    /// Compare civil lengths, not the dates reached after a calendar roll.
    /// Months/years and days/weeks compare exactly within each family. Across
    /// families return None when the possible day counts overlap.
    pub fn compare_length(self, other: Self) -> Option<std::cmp::Ordering> {
        use std::cmp::Ordering;
        fn bounds(p: Period) -> Option<(bool, i64, i64, i64)> {
            let months = |n: i64, lo: i64, hi: i64| (true, n, lo.min(hi), lo.max(hi));
            let days = |n: i64| (false, n, n, n);
            Some(match p {
                Period::Days(n) | Period::Frequency(n, Frequency::Daily) => days(i64::from(n)),
                Period::Weeks(n) | Period::Frequency(n, Frequency::Weekly) => {
                    days(i64::from(n) * 7)
                }
                Period::Years(n) | Period::Frequency(n, Frequency::Annual) => {
                    let n = i64::from(n);
                    months(12 * n, 365 * n, 366 * n)
                }
                Period::Months(n) => {
                    let n = i64::from(n);
                    months(n, 28 * n, 31 * n)
                }
                Period::Frequency(_, Frequency::NoFrequency | Frequency::Once) => return None,
                Period::Frequency(n, f) => {
                    let n = i64::from(n) * i64::from(f.months());
                    months(n, 28 * n, 31 * n)
                }
            })
        }
        let (a, x, al, au) = bounds(self)?;
        let (b, y, bl, bu) = bounds(other)?;
        if a == b || x == 0 || y == 0 {
            Some(x.cmp(&y))
        } else if au < bl {
            Some(Ordering::Less)
        } else if bu < al {
            Some(Ordering::Greater)
        } else {
            None
        }
    }
    pub fn months(self) -> i32 {
        match self {
            Self::Months(x) => x,
            Self::Years(x) => x.saturating_mul(12),
            Self::Frequency(n, f) => n.saturating_mul(f.months()),
            _ => 0,
        }
    }
}

impl Date {
    pub const EPOCH: Self = Self(0);
    /// Practical lower bound of 0000-03-01. Signed serial days extend further back.
    pub const MIN: Self = Self(-719_468);
    pub const MAX: Self = Self(i32::MAX);
    pub const fn from_days(days: i32) -> Self {
        Self(days)
    }
    pub const fn days(self) -> i32 {
        self.0
    }
    pub const fn to_epoch_days(self) -> i32 {
        self.0
    }
    pub fn from_ymd(year: i32, month: u8, day: u8) -> Result<Self, TimeError> {
        if !(1..=12).contains(&month) {
            return Err(TimeError::InvalidMonth(month));
        }
        let dim = days_in_month(year, month);
        if day == 0 || day > dim {
            return Err(TimeError::InvalidDate(year, month, day));
        }
        let days = days_from_civil(year, month as i32, day as i32);
        if days < i32::MIN as i64 || days > i32::MAX as i64 {
            return Err(TimeError::OutOfRange);
        }
        Ok(Self(days as i32))
    }
    pub fn ymd(self) -> (i32, u8, u8) {
        civil_from_days(self.0)
    }
    pub fn year_month_day(self) -> (i32, u8, u8) {
        self.ymd()
    }
    pub fn year(self) -> i32 {
        self.ymd().0
    }
    pub fn month(self) -> u8 {
        self.ymd().1
    }
    pub fn day(self) -> u8 {
        self.ymd().2
    }
    pub fn weekday(self) -> Weekday {
        match self.0.rem_euclid(7) {
            0 => Weekday::Thursday,
            1 => Weekday::Friday,
            2 => Weekday::Saturday,
            3 => Weekday::Sunday,
            4 => Weekday::Monday,
            5 => Weekday::Tuesday,
            _ => Weekday::Wednesday,
        }
    }
    pub fn is_weekend(self) -> bool {
        matches!(self.weekday(), Weekday::Saturday | Weekday::Sunday)
    }
    pub const fn is_leap_year(year: i32) -> bool {
        year % 4 == 0 && (year % 100 != 0 || year % 400 == 0)
    }
    pub fn end_of_month(self) -> Self {
        let (year, month, _) = self.ymd();
        Self::from_ymd(year, month, days_in_month(year, month)).unwrap_or(Self::MAX)
    }
    pub const fn add_days(self, days: i32) -> Self {
        Self(self.0.saturating_add(days))
    }

    /// Find the first date satisfying a monotone predicate in the direction
    /// of the signed minimum offset. Bracket locally, then search by rank.
    pub(crate) fn first_matching_day(
        self,
        minimum: i32,
        reached: impl Fn(Date) -> bool,
    ) -> Result<Date, TimeError> {
        debug_assert_ne!(minimum, 0);
        let start = i64::from(self.0);
        let dir = i64::from(minimum.signum());
        let end = if dir > 0 { i32::MAX } else { i32::MIN };
        let limit = (i64::from(end) - start).abs();
        let at = |k: i64| Date((start + dir * k) as i32);
        let mut lo = i64::from(minimum).abs();
        if lo > limit {
            return Err(TimeError::OutOfRange);
        }
        let mut hi = lo;
        while !reached(at(hi)) {
            if hi == limit {
                return Err(TimeError::OutOfRange);
            }
            lo = hi + 1;
            hi = (2 * hi).min(limit);
        }
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if reached(at(mid)) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Ok(at(lo))
    }

    pub(crate) fn month_index(self) -> i64 {
        let (y, m, _) = self.ymd();
        i64::from(y) * 12 + i64::from(m) - 1
    }

    pub(crate) fn is_civil_month_end(self) -> bool {
        let (y, m, d) = self.ymd();
        d == days_in_month(y, m)
    }

    /// Roll from the original anchor. The caller chooses civil or business EOM.
    pub(crate) fn shift_months(self, months: i64, snap_eom: bool) -> Result<Self, TimeError> {
        let i = self
            .month_index()
            .checked_add(months)
            .ok_or(TimeError::OutOfRange)?;
        let y = i32::try_from(i.div_euclid(12)).map_err(|_| TimeError::OutOfRange)?;
        let m = (i.rem_euclid(12) + 1) as u8;
        let last = days_in_month(y, m);
        Self::from_ymd(y, m, if snap_eom { last } else { self.day().min(last) })
    }

    pub fn add_months(self, months: i32, eom: bool) -> Self {
        self.shift_months(i64::from(months), eom && self.is_civil_month_end())
            .unwrap_or(if months < 0 {
                Self(i32::MIN)
            } else {
                Self::MAX
            })
    }
    pub fn imm_date(year: i32, month: u8) -> Result<Self, TimeError> {
        crate::imm_date(year, month)
    }
    pub fn cds_date(year: i32, month: u8) -> Result<Self, TimeError> {
        crate::cds_date(year, month)
    }
    /// Add a civil tenor without adjusting for business days or saturating
    /// at a serial limit. For a market lag use [`crate::BitsetCalendar::try_advance`].
    pub fn try_add_period(self, p: Period, eom: bool) -> Result<Self, TimeError> {
        let days = match p {
            Period::Days(n) | Period::Frequency(n, Frequency::Daily) => i64::from(n),
            Period::Weeks(n) | Period::Frequency(n, Frequency::Weekly) => 7 * i64::from(n),
            Period::Frequency(_, Frequency::Once | Frequency::NoFrequency) => {
                return Err(TimeError::InvalidSchedule(
                    "advance requires a recurring frequency",
                ));
            }
            _ => return self.shift_months(i64::from(p.months()), eom && self.is_civil_month_end()),
        };
        i32::try_from(i64::from(self.0) + days)
            .map(Self)
            .map_err(|_| TimeError::OutOfRange)
    }

    /// Legacy saturating civil addition. Nonrecurring frequencies count as days.
    pub fn add_period(self, p: Period, eom: bool) -> Self {
        match p {
            Period::Days(n)
            | Period::Frequency(n, Frequency::Daily | Frequency::NoFrequency | Frequency::Once) => {
                self.add_days(n)
            }
            Period::Weeks(n) | Period::Frequency(n, Frequency::Weekly) => self
                .try_add_period(p, eom)
                .unwrap_or(if n < 0 { Self(i32::MIN) } else { Self::MAX }),
            _ => self.add_months(p.months(), eom),
        }
    }
}

pub fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if Date::is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}
pub fn is_leap_year(year: i32) -> bool {
    Date::is_leap_year(year)
}
fn days_from_civil(y: i32, m: i32, d: i32) -> i64 {
    // Evaluate all civil-to-epoch intermediates in i64 so extreme i32 years
    // cannot wrap before Date's representable serial-day range check runs.
    let y = y as i64 - if m <= 2 { 1 } else { 0 };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = m as i64 + if m > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2).div_euclid(5) + d as i64 - 1;
    let doe = yoe * 365 + yoe.div_euclid(4) - yoe.div_euclid(100) + doy;
    era * 146097 + doe - 719468
}
fn civil_from_days(z: i32) -> (i32, u8, u8) {
    let z = z as i64 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096).div_euclid(365);
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2).div_euclid(153);
    let d = doy - (153 * mp + 2).div_euclid(5) + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    ((y + if m <= 2 { 1 } else { 0 }) as i32, m as u8, d as u8)
}

pub(crate) fn nth_weekday_of_month(
    year: i32,
    month: u8,
    target: Weekday,
    nth: u8,
) -> Result<Date, TimeError> {
    let first = Date::from_ymd(year, month, 1)?;
    let offset = (target as i32 - first.weekday() as i32).rem_euclid(7);
    let day = 1 + offset + 7 * (i32::from(nth) - 1);
    Date::from_ymd(year, month, day as u8)
}
pub fn imm_date(year: i32, month: u8) -> Result<Date, TimeError> {
    nth_weekday_of_month(year, month, Weekday::Wednesday, 3)
}
pub fn cds_date(year: i32, month: u8) -> Result<Date, TimeError> {
    if matches!(month, 3 | 6 | 9 | 12) {
        Date::from_ymd(year, month, 20)
    } else {
        Err(TimeError::InvalidMonth(month))
    }
}
pub fn cds_imm_date(year: i32, month: u8) -> Result<Date, TimeError> {
    cds_date(year, month)
}
impl std::fmt::Display for Date {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (y, m, d) = self.ymd();
        write!(f, "{y:04}-{m:02}-{d:02}")
    }
}
impl From<i32> for Date {
    fn from(v: i32) -> Self {
        Self(v)
    }
}
impl From<Date> for i32 {
    fn from(v: Date) -> Self {
        v.0
    }
}
