//! Actual/Actual ISMA and ICMA without a coupon schedule.

use crate::{Date, Frequency};

fn days(a: Date, b: Date) -> i64 {
    i64::from(b.days()) - i64::from(a.days())
}

fn inferred_months(a: Date, b: Date) -> i64 {
    (12 * days(a, b) + 182) / 365
}

fn part(a: Date, b: Date, start: Date, end: Date, months: i64) -> f64 {
    months as f64 / 12.0 * days(a, b) as f64 / days(start, end) as f64
}

// Count quasi-coupons backwards. Unlike the forward extension, each
// month shift is based on the preceding result (Jan 31 -> Dec 31 -> Nov 30).
fn before(a: Date, b: Date, mut end: Date, mut months: i64) -> Option<f64> {
    let mut value = 0.0;
    let mut anchor = end;
    while end > a {
        let start = end.shift_months(-months, false).ok()?;
        let next_months = inferred_months(start, end);
        let (lo, hi) = (a.max(start), b.min(end));
        if lo < hi {
            value += part(lo, hi, start, end, next_months);
        }
        if next_months != months || start.day() != end.day() {
            anchor = start;
        }
        months = next_months;
        end = start;

        // When a whole Gregorian cycle repeats with unchanged tenor and day
        // of month, skip repetitions wholly inside or outside the accrual.
        let span = days(end, anchor);
        if span > 0 && span % 146097 == 0 {
            let inside = end <= b;
            let limit = if inside { a } else { b };
            let cycles = days(limit, end).max(0) / span;
            if cycles > 0 {
                if inside {
                    value += (400 * (span / 146097) * cycles) as f64;
                }
                end = Date::from_days((i64::from(end.days()) - cycles * span) as i32);
            }
        }
    }
    Some(value)
}

pub(super) fn year_fraction(
    a: Date,
    b: Date,
    ref_start: Option<Date>,
    ref_end: Option<Date>,
) -> f64 {
    calculate(a, b, ref_start.unwrap_or(a), ref_end.unwrap_or(b)).unwrap_or(f64::NAN)
}

/// Nominal coupon dates roll from one anchor. Locate the first and last
/// overlaps directly to avoid subtracting two large cumulative fractions.
fn regular_grid(
    anchor: Date,
    a: Date,
    b: Date,
    months: i64,
    eom: bool,
    mut front: f64,
) -> Option<f64> {
    let roll = |i| anchor.shift_months(i * months, eom).ok();
    let locate = |date: Date| {
        let i = (date.month_index() - anchor.month_index()).div_euclid(months);
        let d = roll(i)?;
        if d <= date {
            Some((i, d))
        } else {
            Some((i - 1, roll(i - 1)?))
        }
    };
    let (mut first, start) = locate(a)?;
    if start < a {
        first += 1;
        let next = roll(first)?;
        front += part(a, b.min(next), start, next, months);
        if b <= next {
            return Some(front);
        }
    }
    let (periods, last) = locate(b)?;
    let full = front + ((periods - first) * months) as f64 / 12.0;
    if last == b {
        return Some(full);
    }
    let next = roll(periods + 1)?;
    Some(full + part(last, b, last, next, inferred_months(last, next)))
}

pub(super) fn icma(
    a: Date,
    b: Date,
    ref_start: Option<Date>,
    ref_end: Option<Date>,
    frequency: Frequency,
) -> Option<f64> {
    let n = frequency.periods_per_year();
    let months = i64::from(12 / n);
    let start = ref_start.unwrap_or(a);
    let end = match ref_end {
        Some(end) => end,
        None => start.try_add_period(frequency.into(), false).ok()?,
    };
    if end < start {
        return None;
    }
    let denom = days(start, end) as f64 * f64::from(n);
    if denom == 0. {
        return Some(days(a, b) as f64 / 365.);
    }
    if months == 0 || (start <= a && b <= end) {
        return Some(days(a, b) as f64 / denom);
    }
    // Keep the original day of month across a clipped February when either
    // boundary generates the other by a whole coupon tenor.
    let eom = ref_start.is_some_and(Date::is_civil_month_end)
        && ref_end.is_some_and(Date::is_civil_month_end);
    if start.shift_months(months, eom) == Ok(end) {
        return regular_grid(start, a, b, months, eom, 0.);
    }
    if end.shift_months(-months, false) == Ok(start) {
        return regular_grid(end, a, b, months, false, 0.);
    }
    // ICMA Handbook A5 §1.3. The supplied determination period is exact.
    // Extend it on either side using the contractual coupon frequency.
    let mut value = if a < start {
        regular_grid(start, a, b.min(start), months, eom, 0.)?
    } else {
        0.
    };
    value += days(a.max(start), b.min(end)).max(0) as f64 / denom;
    if b > end {
        return regular_grid(end, a.max(end), b, months, eom, value);
    }
    Some(value)
}

fn calculate(a: Date, b: Date, mut start: Date, mut end: Date) -> Option<f64> {
    if a == b {
        return Some(0.0);
    }
    if end <= start || end <= a {
        return None;
    }
    let mut months = inferred_months(start, end);
    if months == 0 {
        start = a;
        end = start.shift_months(12, false).ok()?;
        months = 12;
    }
    if b <= end {
        if a >= start {
            return Some(part(a, b, start, end, months));
        }
        let tail = if b > start {
            part(start, b, start, end, months)
        } else {
            0.0
        };
        return Some(before(a, b.min(start), start, months)? + tail);
    }
    if start > a {
        return None;
    }
    regular_grid(end, end, b, months, false, part(a, end, start, end, months))
}
