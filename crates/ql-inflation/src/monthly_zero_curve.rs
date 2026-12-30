//! Dated monthly zero-inflation projection. Quotes are annually compounded rates;
//! deterministic seasonality scales the CPI level relative to the historical base month.
mod bootstrap;
use crate::dated_zciis::{CpiProjection, annual_power_terms};
use crate::{
    DatedCpiError, DatedMultiplicativeSeasonality, DatedSeasonalityError, DatedZciisError,
    MultiplicativeSeasonality, SeasonalRatio, SeasonalityMode, cpi_month_start,
};
pub use bootstrap::*;
use ql_ad::{Jet2Term, Real, ScaledJetCoeff, TapeScope};
use ql_math::scaled_math::{scaled_exp, scaled_ln, scaled_ln_1p};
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
            .map(|&d| ql_curves::curve_time(&terms.clock, terms.reference_date, d))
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
    fn parts(&self, date: Date) -> Result<(T, f64, SeasonalRatio), MonthlyZeroError> {
        let m = cpi_month_start(date)?;
        if m < self.terms.base_month
            || (m > *self.dates.last().unwrap()
                && self.terms.extrapolation == MonthlyZeroExtrapolation::Reject)
        {
            return Err(MonthlyZeroError::OutOfRange);
        }
        if m == self.terms.base_month {
            return Ok((self.raw.y[0], 0., SeasonalRatio(1., 1.)));
        }
        let t = ql_curves::curve_time(&self.terms.clock, self.terms.reference_date, m);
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
        let base = self.terms.base_month;
        let factors = if let Some(s) = &self.dated_seasonality {
            s.cpi_ratio(base, m)
        } else if let Some(s) = self.terms.seasonality {
            SeasonalRatio(
                s.factor_for_month(m.month()),
                s.factor_for_month(base.month()),
            )
        } else {
            SeasonalRatio(1., 1.)
        };
        Ok((rate, years, factors))
    }
    /// Seasonally adjusted annual zero-inflation rate of this fixing month.
    pub fn zero_rate(&self, date: Date) -> Result<T, MonthlyZeroError> {
        TapeScope::rollback_on_err(|| {
            let (rate, years, factors) = self.parts(date)?;
            factors
                .adjust(rate, years)
                .map_err(|_| MonthlyZeroError::InvalidValue)
        })
    }

    fn level_and_log_growth(&self, date: Date, keep_log: bool) -> Result<(T, T), MonthlyZeroError> {
        let (rate, years, factors) = self.parts(date)?;
        let base = self.terms.base_cpi;
        if years == 0. {
            return Ok((T::from_f64(base), T::zero()));
        }
        let seasonal = factors.ln();
        let annual = rate.val().ln_1p();
        let log = annual * years + seasonal;
        // Leave exponent range for two gross-rate divisions in the Hessian.
        let range = log.abs() + 2. * annual.abs();
        let (cpi, log) = if years == 1. && seasonal == 0. {
            let level = rate.mul_add(T::from_f64(base), T::from_f64(base));
            (
                level,
                if keep_log && annual.abs() <= 0.5 {
                    rate.ln_1p()
                } else {
                    T::from_f64(annual)
                },
            )
        } else if range < 600. && log.abs() >= 0.5 * seasonal.abs() {
            let log = rate.ln_1p() * years + seasonal;
            (log.exp() * base, log)
        } else {
            // Recover offsetting seasonal growth and keep the base inside the
            // scaled product. The CPI and either derivative may span very different ranges.
            let c = ScaledJetCoeff::from_f64;
            let growth = scaled_ln_1p(c(rate.val())) * years + scaled_ln(c(factors.0) / factors.1);
            let level = scaled_exp(growth) * base;
            let gross = c(1.) + c(rate.val());
            let log = if keep_log && growth.to_f64().abs() <= 0.5 {
                ((rate - rate.val()) / gross.to_f64()).ln_1p() * years + growth.to_f64()
            } else {
                T::from_f64(growth.to_f64())
            };
            let cpi = if T::has_nested_derivatives() {
                T::sum_products(&annual_power_terms(
                    rate - rate.val(),
                    years,
                    T::one(),
                    gross,
                    |_| level,
                ))
            } else {
                let delta = level * years / gross;
                T::lift_jet2(
                    &[rate],
                    level.to_f64(),
                    &Jet2Term {
                        grad: [delta],
                        hess: [[delta * (years - 1.) / gross]],
                    },
                )
            };
            (cpi, log)
        };
        if cpi.all_lanes_finite() && cpi.val() > 0. {
            Ok((cpi, log))
        } else {
            Err(MonthlyZeroError::InvalidValue)
        }
    }

    pub(crate) fn monthly_projection(
        &self,
        date: Date,
    ) -> Result<CpiProjection<T>, MonthlyZeroError> {
        let (level, log) = self.level_and_log_growth(date, true)?;
        Ok(CpiProjection::exact(T::from_f64(self.terms.base_cpi)).adjusted(level, log))
    }

    pub(crate) fn projection_with_seasonality(
        &self,
        date: Date,
        seasonality: Option<&DatedMultiplicativeSeasonality>,
    ) -> Result<CpiProjection<T>, crate::CpiVolSurfaceError> {
        let p = self.monthly_projection(date)?;
        let (level, factor) =
            crate::cpi_vol_surface::apply_cpi_seasonality(self, seasonality, date, p.level)?;
        Ok(p.scaled(level, factor))
    }

    pub fn monthly_level(&self, date: Date) -> Result<T, MonthlyZeroError> {
        TapeScope::rollback_on_err(|| self.level_and_log_growth(date, false).map(|p| p.0))
    }
}
