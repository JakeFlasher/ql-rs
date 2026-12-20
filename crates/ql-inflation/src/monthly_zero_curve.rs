//! Dated monthly zero-inflation projection. Quotes are annually compounded rates;
//! deterministic seasonality scales the CPI level relative to the historical base month.
mod bootstrap;
use crate::{
    DatedCpiError, DatedMultiplicativeSeasonality, DatedSeasonalityError, DatedZciisError,
    MultiplicativeSeasonality, SeasonalityMode, cpi_month_start,
};
pub use bootstrap::*;
use ql_ad::{Real, TapeScope};
use ql_math::{Interpolator1D, LinearInterpolator};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonthlyZeroExtrapolation {
    /// Do not project beyond the last raw rate knot. Months before the base always require history.
    Reject,
    /// Hold the last unadjusted annual zero rate constant, not the CPI level.
    Flat,
    /// Extend the last raw rate segment, as in QuantLib's extrapolating linear curve.
    Linear,
}

#[derive(Clone, Debug)]
pub struct MonthlyZeroTerms {
    pub reference_date: Date,
    pub base_month: Date,
    pub base_cpi: f64,
    pub clock: DayCounter,
    /// Multiplicative *level* factors, January through December.
    pub seasonality: Option<MultiplicativeSeasonality>,
    pub extrapolation: MonthlyZeroExtrapolation,
}

#[derive(Debug, Error, PartialEq)]
pub enum MonthlyZeroError {
    #[error("invalid monthly zero-inflation curve or nonpositive historical base")]
    InvalidCurve,
    #[error("month outside the allowed projection interval")]
    OutOfRange,
    #[error("unrepresentable CPI level or annual zero rate")]
    InvalidValue,
    #[error("invalid or nonidentifying ZCIIS quote ladder")]
    InvalidLadder,
    #[error("ZCIIS calibration did not converge")]
    NoConvergence,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Seasonality(#[from] DatedSeasonalityError),
    #[error(transparent)]
    Trade(#[from] DatedZciisError),
}

#[derive(Clone, Debug)]
pub struct MonthlyZeroCurve<T: Real = f64> {
    terms: MonthlyZeroTerms,
    dated_seasonality: Option<DatedMultiplicativeSeasonality>,
    dates: Vec<Date>,
    raw: LinearInterpolator<T>,
}

impl<T: Real> MonthlyZeroCurve<T> {
    /// Include the base month as the first rate knot. Its CPI is always the known print.
    pub fn new(
        terms: MonthlyZeroTerms,
        dates: Vec<Date>,
        rates: Vec<T>,
    ) -> Result<Self, MonthlyZeroError> {
        Self::new_with_seasonality(terms, dates, rates, None)
    }

    /// Construct with an optional `DatedMultiplicativeSeasonality` (mutually exclusive with
    /// `terms.seasonality`). Base-month CPI remains anchored at `terms.base_cpi`.
    pub fn new_with_seasonality(
        terms: MonthlyZeroTerms,
        dates: Vec<Date>,
        rates: Vec<T>,
        dated_seasonality: Option<DatedMultiplicativeSeasonality>,
    ) -> Result<Self, MonthlyZeroError> {
        if terms.base_month > terms.reference_date
            || !terms.base_cpi.is_finite()
            || terms.base_cpi <= 0.
            || dates.len() < 2
            || dates.len() != rates.len()
            || dates[0] != terms.base_month
            || dates.iter().any(|d| d.day() != 1)
            || dates.windows(2).any(|w| w[0] >= w[1])
            || rates
                .iter()
                .any(|r| !r.all_lanes_finite() || r.val() <= -1.)
            || terms
                .seasonality
                .is_some_and(|s| s.factors.iter().any(|f| !f.is_finite() || *f <= 0.))
            || (terms.seasonality.is_some() && dated_seasonality.is_some())
        {
            return Err(MonthlyZeroError::InvalidCurve);
        }
        if let Some(s) = &dated_seasonality {
            if s.mode() != SeasonalityMode::PriceLevel {
                return Err(MonthlyZeroError::InvalidCurve);
            }
            if !s.is_consistent_with_zero_base(terms.base_month)? {
                return Err(DatedSeasonalityError::InconsistentMultiYear.into());
            }
        }
        let times = dates
            .iter()
            .map(|&d| {
                terms
                    .clock
                    .year_fraction(terms.reference_date, d, None, None)
            })
            .collect();
        let raw = LinearInterpolator::try_new(times, rates)
            .map_err(|_| MonthlyZeroError::InvalidCurve)?
            .with_flat_extrapolation(terms.extrapolation == MonthlyZeroExtrapolation::Flat);
        Ok(Self {
            terms,
            dated_seasonality,
            dates,
            raw,
        })
    }

    pub fn terms(&self) -> &MonthlyZeroTerms {
        &self.terms
    }
    pub fn dated_seasonality(&self) -> Option<&DatedMultiplicativeSeasonality> {
        self.dated_seasonality.as_ref()
    }
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }
    /// Unadjusted annual rates, including the base-month knot.
    pub fn rates(&self) -> &[T] {
        &self.raw.y
    }
    fn parts(&self, date: Date) -> Result<(T, f64, f64), MonthlyZeroError> {
        let m = cpi_month_start(date)?;
        if m < self.terms.base_month
            || (m > *self.dates.last().unwrap()
                && self.terms.extrapolation == MonthlyZeroExtrapolation::Reject)
        {
            return Err(MonthlyZeroError::OutOfRange);
        }
        if m == self.terms.base_month {
            return Ok((self.raw.y[0], 0., 0.));
        }
        let t = self
            .terms
            .clock
            .year_fraction(self.terms.reference_date, m, None, None);
        let years = self
            .terms
            .clock
            .year_fraction(self.terms.base_month, m, None, None);
        if !t.is_finite() || !years.is_finite() || years <= 0. {
            return Err(MonthlyZeroError::InvalidCurve);
        }
        let rate = self.raw.eval(T::from_f64(t));
        if !rate.all_lanes_finite() || rate.val() <= -1. {
            return Err(MonthlyZeroError::InvalidValue);
        }
        let seasonal_log = if let Some(s) = &self.dated_seasonality {
            s.cpi_growth_ratio(self.terms.base_month, m)?.ln()
        } else {
            self.terms.seasonality.map_or(0., |s| {
                s.factor_for_month(m.month()).ln()
                    - s.factor_for_month(self.terms.base_month.month()).ln()
            })
        };
        Ok((rate, years, seasonal_log))
    }
    /// Seasonally adjusted annual zero-inflation rate of this fixing month.
    pub fn zero_rate(&self, date: Date) -> Result<T, MonthlyZeroError> {
        TapeScope::rollback_on_err(|| {
            let (rate, years, seasonal_log) = self.parts(date)?;
            let z = if seasonal_log == 0. {
                rate
            } else {
                (rate.ln_1p() + seasonal_log / years).exp_m1()
            };
            if z.all_lanes_finite() && z.val() > -1. {
                Ok(z)
            } else {
                Err(MonthlyZeroError::InvalidValue)
            }
        })
    }
    pub fn monthly_level(&self, date: Date) -> Result<T, MonthlyZeroError> {
        TapeScope::rollback_on_err(|| {
            let (rate, years, seasonal_log) = self.parts(date)?;
            if years == 0. {
                return Ok(T::from_f64(self.terms.base_cpi));
            }
            let cpi = (rate.ln_1p() * years + seasonal_log).exp() * self.terms.base_cpi;
            if cpi.all_lanes_finite() && cpi.val() > 0. {
                Ok(cpi)
            } else {
                Err(MonthlyZeroError::InvalidValue)
            }
        })
    }
}
