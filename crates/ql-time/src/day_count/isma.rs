//! Actual/Actual ISMA without a coupon schedule and multi-coupon `ActActIcma`
//! intervals when reference dates are omitted.

use crate::{Date, days_in_month};

fn days(a: Date, b: Date) -> i64 {
    i64::from(b.days()) - i64::from(a.days())
}

fn inferred_months(a: Date, b: Date) -> i64 {
    (12 * days(a, b) + 182) / 365
}

fn month_index(d: Date) -> i64 {
    let (y, m, _) = d.ymd();
    12 * i64::from(y) + i64::from(m) - 1
}

// Notional dates must not silently saturate at the ends of the serial range.
fn shifted(d: Date, n: i64) -> Option<Date> {
    let index = month_index(d) + n;
    let y = i32::try_from(index.div_euclid(12)).ok()?;
    let m = (index.rem_euclid(12) + 1) as u8;
    Date::from_ymd(y, m, d.day().min(days_in_month(y, m))).ok()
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
        let start = shifted(end, -months)?;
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

pub(super) fn year_fraction_with_months(
    a: Date,
    b: Date,
    start: Date,
    end: Date,
    months: i64,
) -> Option<f64> {
    if a == b {
        return Some(0.0);
    }
    if end <= start || end <= a || months <= 0 {
        return None;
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
    if start == a {
        let mut periods = (month_index(b) - month_index(start)) / months;
        let mut last = shifted(start, periods * months)?;
        if last > b {
            periods -= 1;
            last = shifted(start, periods * months)?;
        }
        let full = (periods * months) as f64 / 12.0;
        if last == b {
            return Some(full);
        }
        let next = shifted(start, (periods + 1) * months)?;
        return Some(full + part(last, b, last, next, months));
    }
    let front = part(a, end, start, end, months);
    let mut periods = (month_index(b) - month_index(end)) / months;
    let mut last = shifted(end, periods * months)?;
    if last > b {
        periods -= 1;
        last = shifted(end, periods * months)?;
    }
    let full = front + (periods * months) as f64 / 12.0;
    if last == b {
        return Some(full);
    }
    let next = shifted(end, (periods + 1) * months)?;
    Some(full + part(last, b, last, next, months))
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
        end = shifted(start, 12)?;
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
    let front = part(a, end, start, end, months);
    // Anchor every forward quasi-coupon at the original reference end.
    let mut periods = (month_index(b) - month_index(end)) / months;
    let mut last = shifted(end, periods * months)?;
    if last > b {
        periods -= 1;
        last = shifted(end, periods * months)?;
    }
    let full = front + (periods * months) as f64 / 12.0;
    if last == b {
        return Some(full);
    }
    let next = shifted(end, (periods + 1) * months)?;
    Some(full + part(last, b, last, next, inferred_months(last, next)))
}
