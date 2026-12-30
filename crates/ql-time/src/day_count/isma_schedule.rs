//! ICMA reference periods derived from the whole coupon schedule.
use crate::{Date, Period, Schedule, TimeError, schedule::MAX_SCHEDULE_PERIODS};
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
    /// Extend irregular end coupons from their adjacent coupon dates. A lone
    /// irregular coupon has no interior anchor, so its two endpoint rolls
    /// may meet but cannot cross or span more than two tenors.
    pub fn from_schedule(s: &Schedule, tenor: Period) -> Result<Self, TimeError> {
        let dates = s.dates();
        let n = dates.len();
        if !(2..=MAX_SCHEDULE_PERIODS + 1).contains(&n)
            || dates.windows(2).any(|w| w[0] >= w[1])
            || s.is_regular.len() != n - 1
        {
            return Err(TimeError::InvalidSchedule("invalid ISMA coupon schedule"));
        }
        let back = tenor
            .backward_tenor()
            .ok_or(TimeError::InvalidSchedule("nonrecurring ISMA tenor"))?;
        let extend = |grid: &mut Vec<Date>, mut anchor: Date, endpoint: Date, step| {
            grid.pop();
            let limit = if n == 2 {
                grid.len() + 2
            } else {
                MAX_SCHEDULE_PERIODS + 1
            };
            let direction = anchor.cmp(&endpoint);
            while anchor.cmp(&endpoint) == direction {
                if grid.len() >= limit {
                    return Err(TimeError::InvalidSchedule(
                        "ISMA reference grid exceeds schedule limits",
                    ));
                }
                let next = s
                    .calendar
                    .try_advance(anchor, step, s.convention, s.end_of_month)?;
                if anchor.cmp(&next) != direction {
                    return Err(TimeError::InvalidSchedule(
                        "ISMA reference dates fail to advance",
                    ));
                }
                grid.push(next);
                anchor = next;
            }
            Ok(())
        };
        let mut boundaries = dates.to_vec();
        if !s.is_regular[0] {
            boundaries.reverse();
            extend(&mut boundaries, dates[1], dates[0], back)?;
            boundaries.reverse();
        }
        if !s.is_regular[n - 2] {
            extend(&mut boundaries, dates[n - 2], dates[n - 1], tenor)?;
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
