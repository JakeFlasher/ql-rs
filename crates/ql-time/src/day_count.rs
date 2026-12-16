mod isma;
mod isma_schedule;
use crate::{BitsetCalendar, Date, Frequency, TimeError, days_in_month};
pub use isma_schedule::IsmaSchedule;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DayCounter {
    Act360,
    /// Actual/360 including the last day (`(d2 - d1 + 1) / 360`).
    Act360IncludeLast,
    #[default]
    Act365Fixed,
    /// Actual/365 (Fixed) Canadian bond reference-period convention.
    /// Invalid or missing reference periods give NaN in `year_fraction`.
    Act365FixedCanadian,
    Act364,
    Act36525,
    /// Actual/365.25 including the last day (`(d2 - d1 + 1) / 365.25`).
    Act36525IncludeLast,
    Act366,
    /// Actual/366 including the last day (`(d2 - d1 + 1) / 366`).
    Act366IncludeLast,
    Act365Leap,
    ActActIsda,
    ActActIcma {
        frequency: Frequency,
    },
    /// Legacy variants use actual elapsed days for `day_count` and antisymmetric year fractions.
    Thirty360Us,
    Thirty360Euro,
    Thirty360Isda,
    #[serde(skip)]
    Business252(Arc<BitsetCalendar>),
    /// Adjust both dates in caller order for both the numerator and the year fraction.
    Thirty360(Thirty360Convention),
    /// ISO 20022 30/365 convention (`30E` numerator divided by `365`).
    Thirty365,
    /// QuantLib `1/1` day counter (`1` when `d2 >= d1`, `-1` otherwise).
    OneDayCounter,
    /// QuantLib `SimpleDayCounter`: exact whole-month fractions on matching days
    /// or month-ends, falling back to `30/360 (Bond Basis)`.
    SimpleDayCounter,
    /// Actual/Actual AFB (Euro): whole years count back from the end date.
    ActActAfb,
    /// Actual/365 Fixed (No Leap): February 28 and 29 share a day number.
    Act365NoLeap,
    /// Actual/Actual ISMA inferred from reference coupon dates, without a schedule.
    /// Invalid reference periods give NaN.
    ActActIsma,
    /// Schedule-bound Actual/Actual ISMA; nonempty intervals outside the reference dates give NaN.
    ActActIsmaSchedule(IsmaSchedule),
}
impl DayCounter {
    pub const fn actual_360(include_last_day: bool) -> Self {
        if include_last_day {
            Self::Act360IncludeLast
        } else {
            Self::Act360
        }
    }

    pub const fn actual_36525(include_last_day: bool) -> Self {
        if include_last_day {
            Self::Act36525IncludeLast
        } else {
            Self::Act36525
        }
    }

    pub const fn actual_366(include_last_day: bool) -> Self {
        if include_last_day {
            Self::Act366IncludeLast
        } else {
            Self::Act366
        }
    }

    /// Construct the schedule-bound form of Actual/Actual ISMA. The coupon
    /// tenor is explicit because the resolved Schedule does not retain it.
    pub fn try_isma_schedule(s: &crate::Schedule, tenor: crate::Period) -> Result<Self, TimeError> {
        Ok(Self::ActActIsmaSchedule(IsmaSchedule::from_schedule(
            s, tenor,
        )?))
    }

    pub fn day_count(&self, d1: Date, d2: Date) -> i32 {
        match self {
            Self::Act360IncludeLast | Self::Act36525IncludeLast | Self::Act366IncludeLast => {
                saturate_days(i64::from(d2.days()) - i64::from(d1.days()) + 1)
            }
            Self::Act365NoLeap => saturate_days(no_leap_serial(d2) - no_leap_serial(d1)),
            Self::Business252(c) => c.business_days_between(d1, d2),
            Self::Thirty360(c) => saturate_days(c.day_count(d1, d2)),
            Self::Thirty365 => saturate_days(Thirty360Convention::European.day_count(d1, d2)),
            Self::OneDayCounter => {
                if d2 >= d1 {
                    1
                } else {
                    -1
                }
            }
            Self::SimpleDayCounter => {
                saturate_days(Thirty360Convention::BondBasis.day_count(d1, d2))
            }
            _ => d2.days().saturating_sub(d1.days()),
        }
    }
    pub fn year_fraction(
        &self,
        d1: Date,
        d2: Date,
        ref_start: Option<Date>,
        ref_end: Option<Date>,
    ) -> f64 {
        match self {
            Self::Thirty360(c) => return c.day_count(d1, d2) as f64 / 360.0,
            Self::Thirty365 => {
                return Thirty360Convention::European.day_count(d1, d2) as f64 / 365.0;
            }
            Self::Act360IncludeLast => {
                return (i64::from(d2.days()) - i64::from(d1.days()) + 1) as f64 / 360.0;
            }
            Self::Act36525IncludeLast => {
                return (i64::from(d2.days()) - i64::from(d1.days()) + 1) as f64 / 365.25;
            }
            Self::Act366IncludeLast => {
                return (i64::from(d2.days()) - i64::from(d1.days()) + 1) as f64 / 366.0;
            }
            Self::OneDayCounter => return if d2 >= d1 { 1.0 } else { -1.0 },
            Self::SimpleDayCounter => return simple_year_fraction(d1, d2),
            Self::Act365FixedCanadian => {
                return act365_canadian(d1, d2, ref_start, ref_end).unwrap_or(f64::NAN);
            }
            _ => {}
        }
        let sign = if d2 > d1 { 1.0 } else { -1.0 };
        let (a, b) = if sign > 0.0 { (d1, d2) } else { (d2, d1) };
        if a == b {
            return 0.0;
        }
        let value = match self {
            Self::Act360 => (i64::from(b.days()) - i64::from(a.days())) as f64 / 360.0,
            Self::Act364 => (i64::from(b.days()) - i64::from(a.days())) as f64 / 364.0,
            Self::Act365Fixed => (i64::from(b.days()) - i64::from(a.days())) as f64 / 365.0,
            Self::Act36525 => (i64::from(b.days()) - i64::from(a.days())) as f64 / 365.25,
            Self::Act366 => (i64::from(b.days()) - i64::from(a.days())) as f64 / 366.0,
            Self::Act365Leap => act365_l(a, b),
            Self::Act365NoLeap => (no_leap_serial(b) - no_leap_serial(a)) as f64 / 365.0,
            Self::ActActAfb => act_act_afb(a, b),
            Self::ActActIsmaSchedule(s) => s.fraction(a, b),
            Self::ActActIsma => isma::year_fraction(a, b, ref_start, ref_end),
            Self::ActActIsda => act365_isda(a, b),
            Self::ActActIcma { frequency } => {
                let rs = ref_start.unwrap_or(a);
                let re = ref_end.unwrap_or_else(|| match frequency {
                    Frequency::Weekly => rs.add_days(7),
                    Frequency::Daily => rs.add_days(1),
                    _ => rs.add_months(12 / frequency.periods_per_year(), false),
                });
                if ref_start.is_none()
                    && ref_end.is_none()
                    && b > re
                    && !matches!(frequency, Frequency::Weekly | Frequency::Daily)
                {
                    let months = i64::from(12 / frequency.periods_per_year());
                    isma::year_fraction_with_months(a, b, rs, re, months).unwrap_or(f64::NAN)
                } else {
                    let numerator = (i64::from(b.days()) - i64::from(a.days())) as f64;
                    let denom = (i64::from(re.days()) - i64::from(rs.days())) as f64
                        * frequency.periods_per_year() as f64;
                    if denom == 0.0 {
                        if numerator == 0.0 {
                            0.0
                        } else {
                            numerator / 365.0
                        }
                    } else {
                        numerator / denom
                    }
                }
            }
            Self::Thirty360Us => Thirty360Convention::Us.legacy_fraction(a, b),
            Self::Thirty360Euro => Thirty360Convention::European.legacy_fraction(a, b),
            Self::Thirty360Isda => {
                Thirty360Convention::Isda { termination: None }.legacy_fraction(a, b)
            }
            Self::Business252(c) => c.business_days_between(a, b) as f64 / 252.0,
            Self::Thirty360(_)
            | Self::Thirty365
            | Self::Act360IncludeLast
            | Self::Act36525IncludeLast
            | Self::Act366IncludeLast
            | Self::OneDayCounter
            | Self::SimpleDayCounter
            | Self::Act365FixedCanadian => unreachable!(),
        };
        sign * value
    }

    pub fn try_year_fraction(
        &self,
        d1: Date,
        d2: Date,
        ref_start: Option<Date>,
        ref_end: Option<Date>,
    ) -> Result<f64, TimeError> {
        if matches!(self, Self::Act365FixedCanadian) {
            return act365_canadian(d1, d2, ref_start, ref_end);
        }
        let yf = self.year_fraction(d1, d2, ref_start, ref_end);
        if yf.is_finite() {
            Ok(yf)
        } else {
            Err(TimeError::InvalidDayCount("undefined reference period"))
        }
    }

    pub fn year_fraction_to_date(&self, reference_date: Date, t: f64) -> Result<Date, TimeError> {
        year_fraction_to_date(self, reference_date, t)
    }
}

fn act365_canadian(
    d1: Date,
    d2: Date,
    ref_start: Option<Date>,
    ref_end: Option<Date>,
) -> Result<f64, TimeError> {
    if d1 == d2 {
        return Ok(0.0);
    }
    if d1 > d2 {
        return act365_canadian(d2, d1, ref_start, ref_end).map(|fraction| -fraction);
    }
    let rs = ref_start.ok_or(TimeError::InvalidDayCount(
        "Act/365 Canadian requires refPeriodStart",
    ))?;
    let re = ref_end.ok_or(TimeError::InvalidDayCount(
        "Act/365 Canadian requires refPeriodEnd",
    ))?;
    let dcs = (i64::from(d2.days()) - i64::from(d1.days())) as f64;
    let dcc = (i64::from(re.days()) - i64::from(rs.days())) as f64;
    let months = (12.0 * dcc / 365.0).round() as i64;
    if months <= 0 {
        return Err(TimeError::InvalidDayCount(
            "Act/365 Canadian reference period must be longer than a month",
        ));
    }
    let frequency = 12 / months;
    if frequency <= 0 {
        return Err(TimeError::InvalidDayCount(
            "Act/365 Canadian reference period must not exceed a year",
        ));
    }
    if dcs < (365 / frequency) as f64 {
        Ok(dcs / 365.0)
    } else {
        Ok(1.0 / (frequency as f64) - (dcc - dcs) / 365.0)
    }
}

fn simple_year_fraction(d1: Date, d2: Date) -> f64 {
    let (y1, m1, dm1) = d1.ymd();
    let (y2, m2, dm2) = d2.ymd();
    if dm1 == dm2
        || (dm1 > dm2 && dm2 == days_in_month(y2, m2))
        || (dm1 < dm2 && dm1 == days_in_month(y1, m1))
    {
        (i64::from(y2) - i64::from(y1)) as f64 + (i64::from(m2) - i64::from(m1)) as f64 / 12.0
    } else {
        Thirty360Convention::BondBasis.day_count(d1, d2) as f64 / 360.0
    }
}

fn ql_close_enough(x: f64, y: f64) -> bool {
    if x == y {
        return true;
    }
    let diff = (x - y).abs();
    const TOL: f64 = 42.0 * f64::EPSILON;
    if x == 0.0 || y == 0.0 {
        return diff < TOL * TOL;
    }
    diff <= TOL * x.abs() || diff <= TOL * y.abs()
}

fn checked_add_days_f64(d: Date, delta: f64) -> Result<Date, TimeError> {
    if !delta.is_finite() {
        return Err(TimeError::InvalidDayCount("non-finite year fraction"));
    }
    let rounded = delta.round();
    if rounded < (i64::MIN / 2) as f64 || rounded > (i64::MAX / 2) as f64 {
        return Err(TimeError::OutOfRange);
    }
    let serial = i64::from(d.days()) + (rounded as i64);
    i32::try_from(serial)
        .map(Date::from_days)
        .map_err(|_| TimeError::OutOfRange)
}

fn checked_add_days_i32(d: Date, days: i32) -> Result<Date, TimeError> {
    d.days()
        .checked_add(days)
        .map(Date::from_days)
        .ok_or(TimeError::OutOfRange)
}

fn checked_add_months(d: Date, months: i32) -> Result<Date, TimeError> {
    let (y, m, day) = d.ymd();
    let z = i64::from(y) * 12 + i64::from(m) - 1 + i64::from(months);
    let ny = i32::try_from(z.div_euclid(12)).map_err(|_| TimeError::OutOfRange)?;
    let nm = (z.rem_euclid(12) + 1) as u8;
    Date::from_ymd(ny, nm, day.min(days_in_month(ny, nm)))
}

/// Invert a `DayCounter` year fraction from `reference_date` (`QuantLib::yearFractionToDate`).
pub fn year_fraction_to_date(
    day_counter: &DayCounter,
    reference_date: Date,
    t: f64,
) -> Result<Date, TimeError> {
    if !t.is_finite() {
        return Err(TimeError::InvalidDayCount("year fraction must be finite"));
    }
    if let DayCounter::Business252(cal) = day_counter
        && cal.weekend_mask == 0x7f
        && cal.bits.iter().all(|&w| w == 0)
        && !ql_close_enough(0.0, t)
    {
        return Err(TimeError::InvalidDayCount(
            "Business252 calendar has no open days",
        ));
    }
    let mut guess_date = checked_add_days_f64(reference_date, t * 365.25)?;
    let mut guess_time = day_counter.year_fraction(reference_date, guess_date, None, None);
    if !guess_time.is_finite() {
        return Err(TimeError::InvalidDayCount(
            "day counter cannot evaluate year fraction without reference period",
        ));
    }

    guess_date = checked_add_days_f64(guess_date, (t - guess_time) * 365.25)?;
    guess_time = day_counter.year_fraction(reference_date, guess_date, None, None);
    if !guess_time.is_finite() {
        return Err(TimeError::InvalidDayCount(
            "day counter cannot evaluate year fraction without reference period",
        ));
    }

    if ql_close_enough(guess_time, t) {
        return Ok(guess_date);
    }
    if matches!(day_counter, DayCounter::OneDayCounter) {
        return Err(TimeError::InvalidDayCount(
            "OneDayCounter cannot invert year fractions outside {-1, 1}",
        ));
    }

    let dir: i32 = if (t - guess_time).is_sign_negative() {
        -1
    } else {
        1
    };
    let dir_f = f64::from(dir);
    let comp_t = t + dir_f * 500.0 * f64::EPSILON;

    for step in [0u8, 1, 2] {
        loop {
            let next_date = match step {
                0 => checked_add_months(guess_date, 12 * dir)?,
                1 => checked_add_months(guess_date, dir)?,
                _ => checked_add_days_i32(guess_date, dir)?,
            };
            let next_time = day_counter.year_fraction(reference_date, next_date, None, None);
            if !next_time.is_finite() {
                return Err(TimeError::InvalidDayCount(
                    "day counter returned non-finite year fraction during inversion",
                ));
            }
            if dir_f * (next_time - comp_t) < 0.0 {
                guess_date = next_date;
            } else {
                break;
            }
        }
    }

    guess_time = day_counter.year_fraction(reference_date, guess_date, None, None);
    if ql_close_enough(guess_time, t) {
        return Ok(guess_date);
    }
    let next_date = checked_add_days_i32(guess_date, dir)?;
    let next_time = day_counter.year_fraction(reference_date, next_date, None, None);
    if !next_time.is_finite() {
        return Err(TimeError::InvalidDayCount(
            "day counter returned non-finite year fraction during rounding",
        ));
    }
    if (next_time - comp_t).abs() > (guess_time - comp_t).abs() {
        Ok(guess_date)
    } else {
        Ok(next_date)
    }
}
fn no_leap_serial(d: Date) -> i64 {
    const MONTH_START: [i64; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let (y, m, day) = d.ymd();
    let day = if m == 2 { day.min(28) } else { day };
    i64::from(y) * 365 + MONTH_START[usize::from(m - 1)] + i64::from(day)
}

fn act_act_afb(a: Date, b: Date) -> f64 {
    let (ay, am, ad) = a.ymd();
    let (by, bm, bd) = b.ymd();
    // After the first backward year step, either Feb 28 or 29 rolls to
    // the last day of February. The original end date itself is not rolled.
    let anniversary_day = |y| {
        if bm == 2 && bd >= 28 {
            days_in_month(y, 2)
        } else {
            bd
        }
    };
    let mut years = by - ay;
    if years > 0 && (bm, anniversary_day(ay)) < (am, ad) {
        years -= 1;
    }
    let y = by - years;
    let anchor = if years == 0 {
        b
    } else {
        // Comparing month/day above ensures the constructed date lies in [a,b],
        // even when the earlier candidate anniversary was outside Date's range.
        Date::from_ymd(y, bm, anniversary_day(y)).expect("anniversary within accrual interval")
    };
    let includes_leap = [ay, y]
        .into_iter()
        .any(|year| Date::from_ymd(year, 2, 29).is_ok_and(|leap| a <= leap && leap < anchor));
    let residual = anchor.days() - a.days(); // At most one year.
    f64::from(years) + f64::from(residual) / if includes_leap { 366.0 } else { 365.0 }
}

fn act365_l(a: Date, b: Date) -> f64 {
    let days = (i64::from(b.days()) - i64::from(a.days())) as f64;
    let yb = b.year();
    let mut y = a.year();
    while y <= yb {
        if Date::is_leap_year(y)
            && let Ok(feb29) = Date::from_ymd(y, 2, 29)
            && feb29 >= a
            && feb29 < b
        {
            return days / 366.0;
        }
        y += 1;
    }
    days / 365.0
}
fn act365_isda(a: Date, b: Date) -> f64 {
    let ya = a.year();
    let yb = b.year();
    if ya == yb {
        return (i64::from(b.days()) - i64::from(a.days())) as f64
            / if Date::is_leap_year(ya) { 366.0 } else { 365.0 };
    }
    let ye_a = ya
        .checked_add(1)
        .and_then(|y| Date::from_ymd(y, 1, 1).ok())
        .unwrap_or(b);
    let ys_b = Date::from_ymd(yb, 1, 1).unwrap_or(a);
    let first = (i64::from(ye_a.days()) - i64::from(a.days())) as f64
        / if Date::is_leap_year(ya) { 366.0 } else { 365.0 };
    let middle = (i64::from(yb) - i64::from(ya) - 1).max(0) as f64;
    let last = (i64::from(b.days()) - i64::from(ys_b.days())) as f64
        / if Date::is_leap_year(yb) { 366.0 } else { 365.0 };
    first + middle + last
}
/// 30/360 conventions with distinct start- and end-date adjustments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Thirty360Convention {
    Us,
    /// Also known as ISMA.
    BondBasis,
    /// Also known as Eurobond Basis.
    European,
    Italian,
    /// German or 30E/360 ISDA. A final February maturity keeps its actual day.
    Isda {
        termination: Option<Date>,
    },
    Nasd,
}

impl Thirty360Convention {
    /// Ordered numerator, without saturating to the legacy 32-bit count.
    /// In particular, reversing endpoints need not negate the result.
    pub fn day_count(self, start: Date, end: Date) -> i64 {
        let (ay, am, mut ad) = start.ymd();
        let (by, bm, mut bd) = end.ymd();
        let start_feb_end = am == 2 && ad == days_in_month(ay, am);
        let end_feb_end = bm == 2 && bd == days_in_month(by, bm);
        ad = ad.min(30);
        match self {
            Self::Us => {
                if start_feb_end {
                    ad = 30;
                    if end_feb_end {
                        bd = 30;
                    }
                }
                if ad == 30 {
                    bd = bd.min(30);
                }
            }
            Self::BondBasis | Self::Nasd => {
                // NASD rolls an unmatched 31st to next month's first, which
                // has the same ordinal on a 30-day-month grid.
                if ad == 30 {
                    bd = bd.min(30);
                }
            }
            Self::European => bd = bd.min(30),
            Self::Italian => {
                if am == 2 && ad >= 28 {
                    ad = 30;
                }
                bd = if bm == 2 && bd >= 28 { 30 } else { bd.min(30) };
            }
            Self::Isda { termination } => {
                if start_feb_end {
                    ad = 30;
                }
                bd = if end_feb_end && Some(end) != termination {
                    30
                } else {
                    bd.min(30)
                };
            }
        }
        (i64::from(by) - i64::from(ay)) * 360 + (i64::from(bm) - i64::from(am)) * 30 + i64::from(bd)
            - i64::from(ad)
    }

    fn legacy_fraction(self, a: Date, b: Date) -> f64 {
        f64::from(saturate_days(self.day_count(a, b))) / 360.0
    }
}

fn saturate_days(days: i64) -> i32 {
    days.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}
impl std::ops::Sub for Date {
    type Output = i32;
    fn sub(self, rhs: Self) -> i32 {
        self.days().saturating_sub(rhs.days())
    }
}
