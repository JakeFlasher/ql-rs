//! Published DI-B3 accumulated factor from 1998: annual DI in basis points,
//! daily net rate to 8 decimals, running product truncated to 16. This is the
//! benchmark, not a rounded forecast or a complete CCP swap cash settlement.

use num_bigint::BigUint;
use num_traits::ToPrimitive;
use ql_time::{BitsetCalendar, BusinessDayConvention::Following, Date, Period, TimeError};
use std::sync::LazyLock;

const E8: u64 = 100_000_000;
const E16: u64 = E8 * E8;
const BUSINESS_YEAR: u32 = 252;

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum B3CdiError {
    #[error("published annual DI must be greater than -100 percent")]
    AnnualRate,
    #[error("participation makes the daily factor nonpositive")]
    DailyFactor,
    #[error("modern DI requires an ordered interval starting in 1998 or later")]
    Period,
    #[error("missing published annual DI on {0:?}")]
    MissingFixing(Date),
    #[error("scaled benchmark does not fit the requested integer")]
    Overflow,
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum B3CdiRounding {
    HalfUp,
    HalfEven,
}

/// Exact 8-decimal **net** daily rate. For example BCB SGS 4389's 10.40%
/// annual is 1,040 bp; the resulting 39,270 ticks are 0.039270% per day.
pub fn b3_cdi_daily_rate_e8(annual_bp: i64) -> Result<i64, B3CdiError> {
    if annual_bp <= -10_000 {
        return Err(B3CdiError::AnnualRate);
    }
    // floor(2 E8 * (1 + annual_bp/10000)^(1/252)) locates the half tick *exactly*.
    // The integer radicand is even, so its root cannot equal an odd integer:
    // there is no half-tie, including for a negative annual rate.
    static SCALE: LazyLock<BigUint> =
        LazyLock::new(|| BigUint::from(2 * E8).pow(BUSINESS_YEAR) / 10_000u32);
    let bp = (i128::from(annual_bp) + 10_000) as u64;
    let target = &*SCALE * bp;
    // A floating estimate only selects *which* neighboring half-tick powers
    // to test. Exact inequalities decide; use the integer root at a crossed bound.
    let estimate =
        ((bp as f64 / 10_000.).powf(1. / f64::from(BUSINESS_YEAR)) * E8 as f64).round() as u64;
    let bound = |x: u64| BigUint::from(x).pow(BUSINESS_YEAR);
    let rounded = if bound(2 * estimate - 1) < target && target < bound(2 * estimate + 1) {
        estimate
    } else {
        target
            .nth_root(BUSINESS_YEAR)
            .to_u64()
            .ok_or(B3CdiError::Overflow)?
            .div_ceil(2)
    };
    Ok(rounded as i64 - E8 as i64)
}

#[derive(Clone, Debug)]
pub struct B3CdiAccumulator {
    participation: i64,
    gross: BigUint,
    last: Option<(i64, i64)>,
}

impl B3CdiAccumulator {
    /// Four decimal places in the quoted *percent*: 100% is 1,000,000.
    /// Signed participation is possible provided every daily gross is positive.
    pub fn new(participation_1e4_percent: i64) -> Self {
        Self {
            participation: participation_1e4_percent,
            gross: E16.into(),
            last: None,
        }
    }

    /// Append exactly one published business-day observation, in chronology.
    /// A rejected observation does not update the accumulator.
    pub fn push(&mut self, annual_bp: i64) -> Result<(), B3CdiError> {
        let daily = match self.last {
            Some((bp, daily)) if annual_bp == bp => daily,
            _ => b3_cdi_daily_rate_e8(annual_bp)?,
        };
        // At the benchmark precisions the daily factor itself is exact at 16
        // places. Each multiplication of the running product must still truncate.
        let factor = i128::from(E16) + 100 * i128::from(daily) * i128::from(self.participation);
        if factor <= 0 {
            return Err(B3CdiError::DailyFactor);
        }
        self.gross *= factor as u128;
        self.gross /= E16;
        self.last = Some((annual_bp, daily));
        Ok(())
    }

    /// Unrounded result for chaining: units of 10^-16 *after* each day's
    /// contractual truncation. A sequence of tiny positive factors can truncate to zero.
    pub fn gross_e16(&self) -> Result<u128, B3CdiError> {
        self.gross.to_u128().ok_or(B3CdiError::Overflow)
    }

    /// Final benchmark in units of 10^-8, with half-up at an exact midpoint.
    /// B3 specifies nearest rounding but does not state a tie policy in the
    /// accumulated-DI methodology; a feed using half-even can select it explicitly.
    pub fn gross_e8(&self) -> Result<u128, B3CdiError> {
        self.gross_e8_with_ties(B3CdiRounding::HalfUp)
    }

    pub fn gross_e8_with_ties(&self, ties: B3CdiRounding) -> Result<u128, B3CdiError> {
        let remainder = &self.gross % E8;
        let mut q = &self.gross / E8;
        let half = BigUint::from(E8 / 2);
        if remainder > half || (remainder == half && (ties == B3CdiRounding::HalfUp || q.bit(0))) {
            q += 1u8;
        }
        q.to_u128().ok_or(B3CdiError::Overflow)
    }

    /// Apply every open date in [start,end), once and in order, on the supplied
    /// DI calendar. The lookup must return an actual published close visible
    /// at the requested as-of; no manager, forecast or previous close is consulted.
    pub fn from_business_period(
        participation_1e4_percent: i64,
        start: Date,
        end: Date,
        calendar: &BitsetCalendar,
        mut annual_bp: impl FnMut(Date) -> Option<i64>,
    ) -> Result<Self, B3CdiError> {
        if start > end || start.year() < 1998 {
            return Err(B3CdiError::Period);
        }
        let mut acc = Self::new(participation_1e4_percent);
        let count = calendar.business_days_between_with(start, end, true, false);
        if count > 0 {
            let mut d = calendar.try_adjust(start, Following)?;
            for i in 0..count {
                if i != 0 {
                    d = calendar.try_advance(d, Period::Days(1), Following, false)?;
                }
                acc.push(annual_bp(d).ok_or(B3CdiError::MissingFixing(d))?)?;
            }
        }
        Ok(acc)
    }
}
