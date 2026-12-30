//! Linear interpolation of annual monthly YoY rates, not annual zero-inflation rates.
mod bootstrap;
pub use crate::MonthlyZeroExtrapolation as MonthlyYoyExtrapolation;
pub use bootstrap::*;

use crate::{
    DatedCpiError, DatedMultiplicativeSeasonality, DatedSeasonalityError, DatedYoyError,
    DatedYoySwapError, SeasonalityMode, cpi_month_start,
};
use ql_ad::{Real, TapeScope};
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
    Seasonality(#[from] DatedSeasonalityError),
    #[error(transparent)]
    Observation(#[from] DatedYoyError),
    #[error(transparent)]
    Trade(#[from] DatedYoySwapError),
}

#[derive(Clone, Debug)]
pub struct MonthlyYoyCurve<T: Real = f64> {
    terms: MonthlyYoyTerms,
    seasonality: Option<DatedMultiplicativeSeasonality>,
    dates: Vec<Date>,
    rates: LinearInterpolator<T>,
}
impl MonthlyYoyTerms {
    fn raw_base_rate(
        &self,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
    ) -> Result<f64, MonthlyYoyCurveError> {
        if let Some(s) = seasonality {
            if s.mode() == SeasonalityMode::PriceLevel
                && !s.is_consistent_with_zero_base(self.base_month)?
            {
                return Err(DatedSeasonalityError::InconsistentMultiYear.into());
            }
            let f0 = s.yoy_growth_ratio(self.base_month, self.base_month)?;
            let rb = if f0 == 1.0 {
                self.base_rate
            } else {
                (1.0 + self.base_rate) / f0 - 1.0
            };
            if !rb.is_finite() || rb <= -1.0 {
                return Err(MonthlyYoyCurveError::InvalidCurve);
            }
            Ok(rb)
        } else {
            Ok(self.base_rate)
        }
    }
}

impl<T: Real> MonthlyYoyCurve<T> {
    /// Pillar dates and rates exclude the specified, fixed base-month rate.
    pub fn new(
        terms: MonthlyYoyTerms,
        pillars: &[Date],
        rates: &[T],
    ) -> Result<Self, MonthlyYoyCurveError> {
        Self::new_with_seasonality(terms, pillars, rates, None)
    }

    /// Construct with an optional `DatedMultiplicativeSeasonality`. The base-month rate
    /// evaluates to `terms.base_rate`, while `rates` are the unadjusted pillar knots.
    pub fn new_with_seasonality(
        terms: MonthlyYoyTerms,
        pillars: &[Date],
        rates: &[T],
        seasonality: Option<DatedMultiplicativeSeasonality>,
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
        let raw_base = terms.raw_base_rate(seasonality.as_ref())?;
        let dates: Vec<_> = std::iter::once(terms.base_month)
            .chain(pillars.iter().copied())
            .collect();
        let times = dates
            .iter()
            .map(|&d| ql_curves::curve_time(&terms.clock, terms.reference_date, d))
            .collect();
        let r = LinearInterpolator::try_new(
            times,
            std::iter::once(T::from_f64(raw_base))
                .chain(rates.iter().copied())
                .collect(),
        )
        .map_err(|_| MonthlyYoyCurveError::InvalidCurve)?
        .with_flat_extrapolation(terms.extrapolation == MonthlyYoyExtrapolation::Flat);
        Ok(Self {
            terms,
            seasonality,
            dates,
            rates: r,
        })
    }

    pub fn terms(&self) -> &MonthlyYoyTerms {
        &self.terms
    }
    pub fn seasonality(&self) -> Option<&DatedMultiplicativeSeasonality> {
        self.seasonality.as_ref()
    }
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }
    /// Unadjusted annual YoY rates including the base-month knot.
    pub fn rates(&self) -> &[T] {
        &self.rates.y
    }
    /// Dates within one fixing month are aliases, not daily interpolated rates.
    pub fn monthly_rate(&self, date: Date) -> Result<T, MonthlyYoyCurveError> {
        TapeScope::rollback_on_err(|| {
            let m = cpi_month_start(date)?;
            if m < self.terms.base_month
                || self.terms.extrapolation == MonthlyYoyExtrapolation::Reject
                    && m > *self.dates.last().unwrap()
            {
                return Err(MonthlyYoyCurveError::OutOfRange);
            }
            let t = ql_curves::curve_time(&self.terms.clock, self.terms.reference_date, m);
            if !t.is_finite() {
                return Err(MonthlyYoyCurveError::InvalidCurve);
            }
            let raw = self.rates.eval(T::from_f64(t));
            if !raw.all_lanes_finite() || raw.val() <= -1. {
                return Err(MonthlyYoyCurveError::InvalidCurve);
            }
            let r = match &self.seasonality {
                None => raw,
                Some(s) => s.correct_yoy_rate(raw, self.terms.base_month, m)?,
            };
            (r.all_lanes_finite() && r.val() > -1.)
                .then_some(r)
                .ok_or(MonthlyYoyCurveError::InvalidCurve)
        })
    }
}
