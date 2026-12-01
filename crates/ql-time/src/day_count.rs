mod isma;
mod isma_schedule;
use crate::{BitsetCalendar, Date, Frequency, days_in_month};
pub use isma_schedule::IsmaSchedule;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum DayCounter {
    Act360,
    #[default]
    Act365Fixed,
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
    /// Construct the schedule-bound form of Actual/Actual ISMA. The coupon
    /// tenor is explicit because the resolved Schedule does not retain it.
    pub fn try_isma_schedule(
        s: &crate::Schedule,
        tenor: crate::Period,
    ) -> Result<Self, crate::TimeError> {
        Ok(Self::ActActIsmaSchedule(IsmaSchedule::from_schedule(
            s, tenor,
        )?))
    }

    pub fn day_count(&self, d1: Date, d2: Date) -> i32 {
        match self {
            Self::Act365NoLeap => saturate_days(no_leap_serial(d2) - no_leap_serial(d1)),
            Self::Business252(c) => c.business_days_between(d1, d2),
            Self::Thirty360(c) => saturate_days(c.day_count(d1, d2)),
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
        let sign = if d2 > d1 { 1.0 } else { -1.0 };
        let (a, b) = if sign > 0.0 { (d1, d2) } else { (d2, d1) };
        let value = match self {
            Self::Thirty360(c) => return c.day_count(d1, d2) as f64 / 360.0,
            _ if a == b => return 0.0,
            Self::Act360 => (i64::from(b.days()) - i64::from(a.days())) as f64 / 360.0,
            Self::Act365Fixed => (i64::from(b.days()) - i64::from(a.days())) as f64 / 365.0,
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
            Self::Thirty360Us => Thirty360Convention::Us.legacy_fraction(a, b),
            Self::Thirty360Euro => Thirty360Convention::European.legacy_fraction(a, b),
            Self::Thirty360Isda => {
                Thirty360Convention::Isda { termination: None }.legacy_fraction(a, b)
            }
            Self::Business252(c) => c.business_days_between(a, b) as f64 / 252.0,
        };
        sign * value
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
