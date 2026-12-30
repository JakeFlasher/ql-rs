//! ATM swaption matrix. Interpolate annual volatility and displacement separately
//! in actual option time and swap length. An ATM matrix does not infer a strike smile.
use crate::swaption_grid::SwaptionGrid;
use crate::{OptionletModel, SwaptionVolQuote};
use ql_ad::{Real, TapeScope};
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, TimeError};
use thiserror::Error;

#[derive(Clone, Debug)]
pub enum SwaptionMatrixRegime<T: Real = f64> {
    Normal,
    ShiftedLognormal { shifts: Vec<Vec<T>> },
}
#[derive(Debug, Error, PartialEq)]
pub enum SwaptionMatrixError {
    #[error(
        "a swaption matrix needs two increasing expiry dates and swap tenors and rectangular quotes"
    )]
    InvalidGrid,
    #[error("invalid swaption volatility or shift")]
    InvalidValue,
    #[error("invalid swap length or expiry/tenor outside the allowed domain")]
    OutOfRange,
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

/// QuantLib's date-based swap length in years, rounded to the nearest whole month.
/// A short positive period can round to zero; the Black swaption engine (not the matrix)
/// floors such a length to one month before consulting volatility.
pub fn rounded_swap_length(start: Date, end: Date) -> Result<f64, SwaptionMatrixError> {
    if end <= start {
        return Err(SwaptionMatrixError::OutOfRange);
    }
    let days = i64::from(end.days()) - i64::from(start.days());
    Ok((days as f64 / 365.25 * 12.).round() / 12.)
}

#[derive(Clone, Debug)]
pub struct DatedSwaptionVolMatrix<T: Real = f64> {
    reference: Date,
    clock: DayCounter,
    grid: SwaptionGrid,
    annual_vols: Vec<Vec<T>>,
    regime: SwaptionMatrixRegime<T>,
    flat_extrapolation: bool,
}
impl<T: Real> DatedSwaptionVolMatrix<T> {
    pub fn new(
        reference: Date,
        clock: DayCounter,
        expiries: Vec<Date>,
        swap_tenors: Vec<Period>,
        annual_vols: Vec<Vec<T>>,
        regime: SwaptionMatrixRegime<T>,
        flat_extrapolation: bool,
    ) -> Result<Self, SwaptionMatrixError> {
        let grid = SwaptionGrid::new(reference, &clock, expiries, swap_tenors)?;
        let check = |rows: &[Vec<T>]| {
            if !grid.accepts(rows) {
                return Err(SwaptionMatrixError::InvalidGrid);
            }
            if rows
                .iter()
                .flatten()
                .any(|x| !x.all_lanes_finite() || x.val() < 0.)
            {
                return Err(SwaptionMatrixError::InvalidValue);
            }
            Ok(())
        };
        check(&annual_vols)?;
        if let SwaptionMatrixRegime::ShiftedLognormal { shifts } = &regime {
            check(shifts)?;
        }
        Ok(Self {
            reference,
            clock,
            grid,
            annual_vols,
            regime,
            flat_extrapolation,
        })
    }

    /// Option tenors advance from the given volatility reference date (not a swap spot date).
    #[allow(clippy::too_many_arguments)]
    pub fn from_tenors(
        reference: Date,
        clock: DayCounter,
        calendar: &BitsetCalendar,
        convention: BusinessDayConvention,
        option_tenors: &[Period],
        swap_tenors: Vec<Period>,
        annual_vols: Vec<Vec<T>>,
        regime: SwaptionMatrixRegime<T>,
        flat_extrapolation: bool,
    ) -> Result<Self, SwaptionMatrixError> {
        if option_tenors
            .first()
            .is_none_or(|&p| Period::Days(0).compare_length(p) != Some(std::cmp::Ordering::Less))
            || option_tenors
                .windows(2)
                .any(|w| w[0].compare_length(w[1]) != Some(std::cmp::Ordering::Less))
        {
            return Err(SwaptionMatrixError::InvalidGrid);
        }
        let dates = option_tenors
            .iter()
            .map(|&tenor| calendar.try_advance(reference, tenor, convention, false))
            .collect::<Result<_, _>>()?;
        Self::new(
            reference,
            clock,
            dates,
            swap_tenors,
            annual_vols,
            regime,
            flat_extrapolation,
        )
    }
    pub fn reference_date(&self) -> Date {
        self.reference
    }
    pub fn clock(&self) -> &DayCounter {
        &self.clock
    }
    pub fn expiries(&self) -> &[Date] {
        &self.grid.expiries
    }
    pub fn times(&self) -> &[f64] {
        &self.grid.times
    }
    pub fn swap_tenors(&self) -> &[Period] {
        &self.grid.tenors
    }
    pub fn swap_lengths(&self) -> &[f64] {
        &self.grid.lengths
    }

    pub(crate) fn exercise_time(
        &self,
        exercise: Date,
        allow_extrapolation: bool,
    ) -> Result<f64, SwaptionMatrixError> {
        if exercise < self.reference
            || (!allow_extrapolation && exercise > self.grid.expiries[self.grid.expiries.len() - 1])
        {
            return Err(SwaptionMatrixError::OutOfRange);
        }
        Ok(ql_curves::curve_time(&self.clock, self.reference, exercise))
    }

    /// The local curve clock fixes time zero at the reference date.
    /// QuantLib's native timeFromReference counts a day there under
    /// inclusive Actual/360. Later dates keep the full contractual count.
    pub fn quote(
        &self,
        exercise: Date,
        swap_length: f64,
        effective_strike: T,
        allow_extrapolation: bool,
    ) -> Result<SwaptionVolQuote<T>, SwaptionMatrixError> {
        self.quote_at_time(
            self.exercise_time(exercise, allow_extrapolation)?,
            swap_length,
            effective_strike,
            allow_extrapolation,
        )
    }
    /// Times before the first positive option expiry and positive lengths below
    /// the first tenor are always admissible. Beyond either maximum, callers must
    /// opt in. Flat extrapolation selects edge values; it never grants permission.
    pub fn quote_at_time(
        &self,
        t: f64,
        length: f64,
        effective_strike: T,
        allow_extrapolation: bool,
    ) -> Result<SwaptionVolQuote<T>, SwaptionMatrixError> {
        TapeScope::rollback_on_err(|| {
            if !effective_strike.all_lanes_finite() {
                return Err(SwaptionMatrixError::OutOfRange);
            }
            self.grid.check_domain(t, length, allow_extrapolation)?;
            let cell = self.grid.cell(t, length, self.flat_extrapolation);
            let interpolate = |rows: &[Vec<T>]| {
                let q = cell.interpolate(rows);
                if q.all_lanes_finite() && q.val() >= 0. {
                    Ok(q)
                } else {
                    Err(SwaptionMatrixError::InvalidValue)
                }
            };
            let volatility = interpolate(&self.annual_vols)?;
            let model = match &self.regime {
                SwaptionMatrixRegime::Normal => OptionletModel::Normal,
                SwaptionMatrixRegime::ShiftedLognormal { shifts } => {
                    OptionletModel::ShiftedLognormal {
                        shift: interpolate(shifts)?,
                    }
                }
            };
            Ok(SwaptionVolQuote { volatility, model })
        })
    }
}
