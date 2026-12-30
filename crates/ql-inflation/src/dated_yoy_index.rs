//! Monthly year-on-year observations: quoted rates or ratios of UK-style CPI levels.
use crate::dated_index::{interpolate, normalize_months, published_fixing};
use crate::dated_zciis::CpiProjection;
use crate::{
    CpiInterpolation, CpiObservation, DatedCpiError, MonthlyCpiHistory, MonthlyCpiIndex,
    cpi_month_offset, cpi_month_start,
};
use ql_ad::{Real, TapeScope};
use ql_time::{Date, days_in_month};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DatedYoyError {
    #[error("year-on-year rate must be finite and greater than -100%")]
    InvalidRate,
    #[error("required year-on-year fixing missing for {0}")]
    MissingFixing(Date),
    #[error("ratio interpolation requires a CPI projection for {0}")]
    MissingCpiProjection(Date),
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
}
fn checked_rate<T: Real>(v: T) -> Result<T, DatedYoyError> {
    (v.val() > -1. && v.all_lanes_finite())
        .then_some(v)
        .ok_or(DatedYoyError::InvalidRate)
}

/// Genuine monthly YoY prints, not index levels: signed annual rates must have
/// positive finite growth. Every day of a month is
/// an alias for the same fixing; future stored rates do not override forecasts.
#[derive(Clone, Debug, PartialEq)]
pub struct MonthlyYoyHistory {
    index: MonthlyCpiIndex,
    rates: Vec<(Date, f64)>,
}
impl MonthlyYoyHistory {
    pub fn try_new(
        index: &MonthlyCpiIndex,
        mut rates: Vec<(Date, f64)>,
    ) -> Result<Self, DatedYoyError> {
        for &(_, v) in &rates {
            checked_rate(v)?;
        }
        normalize_months(&mut rates)?;
        Ok(Self {
            index: index.clone(),
            rates,
        })
    }
    pub fn empty(index: &MonthlyCpiIndex) -> Self {
        Self {
            index: index.clone(),
            rates: vec![],
        }
    }
    pub fn index(&self) -> &MonthlyCpiIndex {
        &self.index
    }
    pub(crate) fn historical_rate(
        &self,
        month: Date,
        as_of: Date,
    ) -> Result<Option<f64>, DatedYoyError> {
        let m = cpi_month_start(month)?;
        let boundary = self.index.availability_month(as_of)?;
        published_fixing(&self.rates, m, boundary, DatedYoyError::MissingFixing)
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum YoyHistory<'a> {
    Ratio(&'a MonthlyCpiHistory),
    Quoted(&'a MonthlyYoyHistory),
}
impl<'a> YoyHistory<'a> {
    pub fn index(self) -> &'a MonthlyCpiIndex {
        match self {
            Self::Ratio(h) => h.index(),
            Self::Quoted(h) => h.index(),
        }
    }
}
/// Contractual lags and unlagged interpolation weights are date conventions,
/// not a stochastic measure change. Linear ratio indices interpolate CPI
/// levels before dividing only when the unlagged month is historical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YoyObservation {
    contract: Date,
    lag: u32,
    observation: CpiObservation,
}

// Carry user projection errors through the CPI-level observation.
struct CpiLookup<E>(E);
impl<E: From<DatedYoyError>> From<DatedCpiError> for CpiLookup<E> {
    fn from(e: DatedCpiError) -> Self {
        Self(E::from(e.into()))
    }
}

impl YoyObservation {
    pub fn resolve(
        contract: Date,
        lag_months: u32,
        style: CpiInterpolation,
    ) -> Result<Self, DatedYoyError> {
        Ok(Self {
            contract,
            lag: lag_months,
            observation: CpiObservation::resolve(contract, lag_months, style)?,
        })
    }
    pub fn first_month(self) -> Date {
        self.observation.first_month()
    }
    pub fn contract_date(self) -> Date {
        self.contract
    }
    pub fn latest_month(self) -> Date {
        self.observation.latest_month()
    }
    /// Forecast monthly YoY rates, not changes between forecast CPI levels.
    /// If level interpolation straddles the CPI publication boundary, use
    /// `rate_with_cpi_forecast` to provide the separate missing endpoint.
    pub fn rate<T: Real, E: From<DatedYoyError>>(
        self,
        as_of: Date,
        history: YoyHistory<'_>,
        forecast_yoy: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        self.rate_with_cpi_forecast(as_of, history, forecast_yoy, |d| {
            Err(DatedYoyError::MissingCpiProjection(d).into())
        })
    }

    pub fn rate_with_cpi_forecast<T: Real, E: From<DatedYoyError>>(
        self,
        as_of: Date,
        history: YoyHistory<'_>,
        mut forecast_yoy: impl FnMut(Date) -> Result<T, E>,
        mut forecast_cpi: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        TapeScope::rollback_on_err(|| {
            let idx = history.index();
            let boundary = idx.availability_month(as_of).map_err(DatedYoyError::from)?;
            if let YoyHistory::Ratio(levels) = history
                && self.observation.second_month().is_some()
            {
                // The regime follows the *unlagged* contract month. Merely deciding
                // the regime must not require an otherwise-unused mandatory print.
                let month = cpi_month_start(self.contract).map_err(DatedYoyError::from)?;
                if month < boundary
                    || month == boundary
                        && idx
                            .historical_level(month, as_of, levels)
                            .map_err(DatedYoyError::from)?
                            .is_some()
                {
                    let (y, m, d) = self.contract.ymd();
                    let prev = Date::from_ymd(y - 1, m, d.min(days_in_month(y - 1, m)))
                        .map_err(DatedCpiError::from)
                        .map_err(DatedYoyError::from)?;
                    let prior = CpiObservation::resolve(prev, self.lag, CpiInterpolation::Linear)
                        .map_err(DatedYoyError::from)?;
                    let mut level = |o: CpiObservation| {
                        CpiProjection::observe(o, idx, as_of, levels, |d| {
                            forecast_cpi(d).map(CpiProjection::exact).map_err(CpiLookup)
                        })
                        .map_err(|e| e.0)
                    };
                    let a = level(self.observation)?;
                    let b = level(prior)?;
                    return Ok(checked_rate(b.growth_to(a).net)?);
                }
            }
            let mut rate = |month| -> Result<T, E> {
                match history {
                    YoyHistory::Quoted(h) => {
                        if let Some(r) = published_fixing(
                            &h.rates,
                            month,
                            boundary,
                            DatedYoyError::MissingFixing,
                        )? {
                            return Ok(T::from_f64(r));
                        }
                    }
                    YoyHistory::Ratio(h) => {
                        if let Some(a) = idx
                            .historical_level(month, as_of, h)
                            .map_err(DatedYoyError::from)?
                        {
                            let prior =
                                cpi_month_offset(month, -12).map_err(DatedYoyError::from)?;
                            let b = idx
                                .historical_level(prior, as_of, h)
                                .map_err(DatedYoyError::from)?
                                .ok_or(DatedYoyError::Cpi(DatedCpiError::MissingFixing(prior)))?;
                            let net = CpiProjection::exact(b)
                                .growth_to(CpiProjection::exact(a))
                                .net;
                            return Ok(checked_rate(T::from_f64(net))?);
                        }
                    }
                }
                Ok(checked_rate(forecast_yoy(month)?)?)
            };
            let a = rate(self.observation.first_month())?;
            if let Some((m, w)) = self.observation.weighted_month() {
                let b = rate(m)?;
                Ok(checked_rate(interpolate(a, b, w))?)
            } else {
                Ok(a)
            }
        })
    }
}
