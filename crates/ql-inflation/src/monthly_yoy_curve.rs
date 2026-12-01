//! Linear interpolation of annual monthly YoY rates, not annual zero-inflation rates.
mod bootstrap;
pub use crate::MonthlyZeroExtrapolation as MonthlyYoyExtrapolation;
pub use bootstrap::*;

use crate::{DatedCpiError, DatedYoyError, DatedYoySwapError, cpi_month_start};
use ql_ad::Real;
use ql_math::{Interpolator1D, LinearInterpolator};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Debug)]
pub struct MonthlyYoyTerms {
    pub reference_date: Date,
    pub base_month: Date,
    pub base_rate: f64,
    pub clock: DayCounter,
    pub extrapolation: MonthlyYoyExtrapolation,
}

#[derive(Debug, Error)]
pub enum MonthlyYoyCurveError {
    #[error("invalid monthly year-on-year curve or annual rate")]
    InvalidCurve,
    #[error("month outside the requested year-on-year curve domain")]
    OutOfRange,
    #[error("invalid or nonidentifying year-on-year helper ladder")]
    InvalidLadder,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Observation(#[from] DatedYoyError),
    #[error(transparent)]
    Trade(#[from] DatedYoySwapError),
}

#[derive(Clone, Debug)]
pub struct MonthlyYoyCurve<T: Real = f64> {
    terms: MonthlyYoyTerms,
    dates: Vec<Date>,
    rates: LinearInterpolator<T>,
}
impl<T: Real> MonthlyYoyCurve<T> {
    /// Pillar dates and rates exclude the specified, fixed base-month rate.
    pub fn new(
        terms: MonthlyYoyTerms,
        pillars: &[Date],
        rates: &[T],
    ) -> Result<Self, MonthlyYoyCurveError> {
        if terms.base_month.day() != 1
            || terms.base_month > terms.reference_date
            || !terms.base_rate.is_finite()
            || terms.base_rate <= -1.
            || pillars.is_empty()
            || pillars.len() != rates.len()
            || pillars[0] <= terms.base_month
            || pillars.iter().any(|d| d.day() != 1)
            || pillars.windows(2).any(|w| w[0] >= w[1])
            || rates
                .iter()
                .any(|r| !r.all_lanes_finite() || r.val() <= -1.)
        {
            return Err(MonthlyYoyCurveError::InvalidCurve);
        }
        let dates: Vec<_> = std::iter::once(terms.base_month)
            .chain(pillars.iter().copied())
            .collect();
        let times = dates
            .iter()
            .map(|&d| {
                terms
                    .clock
                    .year_fraction(terms.reference_date, d, None, None)
            })
            .collect();
        let r = LinearInterpolator::try_new(
            times,
            std::iter::once(T::from_f64(terms.base_rate))
                .chain(rates.iter().copied())
                .collect(),
        )
        .map_err(|_| MonthlyYoyCurveError::InvalidCurve)?
        .with_flat_extrapolation(terms.extrapolation == MonthlyYoyExtrapolation::Flat);
        Ok(Self {
            terms,
            dates,
            rates: r,
        })
    }
    pub fn terms(&self) -> &MonthlyYoyTerms {
        &self.terms
    }
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }
    /// Annual YoY rates including the fixed base rate.
    pub fn rates(&self) -> &[T] {
        &self.rates.y
    }
    /// Dates within one fixing month are aliases, not daily interpolated rates.
    pub fn monthly_rate(&self, date: Date) -> Result<T, MonthlyYoyCurveError> {
        let m = cpi_month_start(date)?;
        if m < self.terms.base_month
            || self.terms.extrapolation == MonthlyYoyExtrapolation::Reject
                && m > *self.dates.last().unwrap()
        {
            return Err(MonthlyYoyCurveError::OutOfRange);
        }
        let t = self
            .terms
            .clock
            .year_fraction(self.terms.reference_date, m, None, None);
        if !t.is_finite() {
            return Err(MonthlyYoyCurveError::InvalidCurve);
        }
        let r = self.rates.eval(T::from_f64(t));
        (r.all_lanes_finite() && r.val() > -1.)
            .then_some(r)
            .ok_or(MonthlyYoyCurveError::InvalidCurve)
    }
}
