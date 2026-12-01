//! ICMA reference periods derived from the whole coupon schedule.
use crate::{Date, Frequency, Period, Schedule, TimeError};
use serde::{Deserialize, Serialize, Serializer};
use std::sync::Arc;

/// Immutable quasi-coupon boundaries. Clones share the dates, including when
/// the same day counter is used on every coupon of a long bond.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(try_from = "Vec<Date>")]
pub struct IsmaSchedule(Arc<[Date]>);

impl Serialize for IsmaSchedule {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.as_ref().serialize(serializer)
    }
}

fn days(a: Date, b: Date) -> i64 {
    i64::from(b.days()) - i64::from(a.days())
}

fn coupons_per_year(span: i64) -> i64 {
    let months = (12 * span + 182) / 365;
    (12 + months / 2) / months
}

impl TryFrom<Vec<Date>> for IsmaSchedule {
    type Error = TimeError;

    fn try_from(dates: Vec<Date>) -> Result<Self, TimeError> {
        if dates.len() < 2 || dates.windows(2).any(|w| w[0] >= w[1]) {
            return Err(TimeError::InvalidSchedule("invalid ISMA reference periods"));
        }
        Ok(Self(dates.into()))
    }
}

impl IsmaSchedule {
    pub fn from_schedule(s: &Schedule, tenor: Period) -> Result<Self, TimeError> {
        let dates = s.dates();
        if dates.len() < 2
            || dates.windows(2).any(|w| w[0] >= w[1])
            || s.is_regular.len() != dates.len() - 1
        {
            return Err(TimeError::InvalidSchedule("invalid ISMA coupon schedule"));
        }
        let back = match tenor {
            Period::Days(n) if n > 0 => Period::Days(-n),
            Period::Weeks(n) if n > 0 => Period::Weeks(-n),
            Period::Months(n) if n > 0 => Period::Months(-n),
            Period::Years(n) if n > 0 => Period::Years(-n),
            Period::Frequency(n, f)
                if n > 0 && !matches!(f, Frequency::Once | Frequency::NoFrequency) =>
            {
                Period::Frequency(-n, f)
            }
            _ => return Err(TimeError::InvalidSchedule("nonrecurring ISMA tenor")),
        };
        let advance = |date, p| {
            s.calendar
                .try_advance(date, p, s.convention, s.end_of_month)
        };
        let n = dates.len();
        let mut boundaries = dates.to_vec();
        if !s.is_regular[0] {
            let first = advance(dates[1], back)?;
            boundaries[0] = first;
            if first > dates[0] {
                boundaries.insert(0, advance(first, back)?);
            }
        }
        if !s.is_regular[n - 2] {
            let last = advance(dates[n - 2], tenor)?;
            *boundaries.last_mut().unwrap() = last;
            if last < dates[n - 1] {
                boundaries.push(advance(last, tenor)?);
            }
        }
        // With a single double-length stub the two central quasi-dates can
        // coincide. Such an empty period contributes nothing.
        boundaries.dedup();
        boundaries.try_into()
    }

    /// Domain for nonempty queries; the first/last quasi-date can lie
    /// outside the contractual issue/maturity dates.
    pub fn reference_dates(&self) -> &[Date] {
        &self.0
    }

    pub(super) fn fraction(&self, a: Date, b: Date) -> f64 {
        if a < self.0[0] || b > self.0[self.0.len() - 1] {
            return f64::NAN;
        }
        let first = self.0.partition_point(|&d| d <= a) - 1;
        let mut result = 0.;
        for w in self.0[first..].windows(2).take_while(|w| w[0] < b) {
            let start = a.max(w[0]);
            let span = days(w[0], w[1]);
            let denom = if span < 16 {
                // Actual days from the overlap start to its one-year anniversary;
                // a Feb 29 start rolls to Feb 28. No out-of-range Date needed.
                let (y, m, d) = start.ymd();
                let leap = Date::is_leap_year(if m <= 2 && (m, d) != (2, 29) {
                    y
                } else {
                    y + 1
                });
                365 + i64::from(leap)
            } else {
                span * coupons_per_year(span)
            };
            // A reference period longer than two years may have zero inferred
            // coupons per year. Only a query overlapping that period is undefined.
            if denom == 0 {
                return f64::NAN;
            }
            result += days(start, b.min(w[1])) as f64 / denom as f64;
        }
        result
    }
}
