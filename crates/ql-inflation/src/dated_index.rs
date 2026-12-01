//! Monthly CPI levels. Index availability and cashflow observation lag are
//! distinct. Forecasts are requested only for months the index may project.
use crate::ZeroInflationCurve;
use ql_ad::Real;
use ql_time::{Date, TimeError, days_in_month};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DatedCpiError {
    #[error("invalid index name or monthly lag")]
    InvalidConvention,
    #[error("CPI level must be positive and finite")]
    InvalidLevel,
    #[error("duplicate CPI fixing for {0}")]
    DuplicateMonth(Date),
    #[error("required CPI fixing missing for {0}")]
    MissingFixing(Date),
    #[error("CPI history belongs to another index")]
    WrongHistory,
    #[error(transparent)]
    Date(#[from] TimeError),
}

/// Month-start, displaced by signed calendar months. No business-day roll.
pub fn cpi_month_offset(date: Date, months: i32) -> Result<Date, DatedCpiError> {
    let (y, m, _) = date.ymd();
    let t = i64::from(y) * 12 + i64::from(m) - 1 + i64::from(months);
    let year = i32::try_from(t.div_euclid(12)).map_err(|_| TimeError::OutOfRange)?;
    Ok(Date::from_ymd(year, (t.rem_euclid(12) + 1) as u8, 1)?)
}
pub fn cpi_month_start(date: Date) -> Result<Date, DatedCpiError> {
    cpi_month_offset(date, 0)
}
fn months_back(lag: u32) -> Result<i32, DatedCpiError> {
    i32::try_from(lag)
        .map(|n| -n)
        .map_err(|_| DatedCpiError::InvalidConvention)
}
fn checked_level<T: Real>(v: T) -> Result<T, DatedCpiError> {
    (v.all_lanes_finite() && v.val() > 0.)
        .then_some(v)
        .ok_or(DatedCpiError::InvalidLevel)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonthlyCpiIndex {
    name: String,
    availability_lag_months: u32,
}

impl MonthlyCpiIndex {
    pub fn new(
        name: impl Into<String>,
        availability_lag_months: u32,
    ) -> Result<Self, DatedCpiError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(DatedCpiError::InvalidConvention);
        }
        months_back(availability_lag_months)?;
        Ok(Self {
            name,
            availability_lag_months,
        })
    }
    fn named(name: &str) -> Self {
        Self {
            name: name.into(),
            availability_lag_months: 1,
        }
    }
    pub fn uk_rpi() -> Self {
        Self::named("UK RPI")
    }
    pub fn eu_hicpxt() -> Self {
        Self::named("EU HICPXT")
    }
    pub fn us_cpi() -> Self {
        Self::named("USA CPI")
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn availability_lag_months(&self) -> u32 {
        self.availability_lag_months
    }
    /// The single month for which either a print or a projection is admissible.
    pub fn availability_month(&self, as_of: Date) -> Result<Date, DatedCpiError> {
        cpi_month_offset(as_of, months_back(self.availability_lag_months)?)
    }
    pub fn historical_level(
        &self,
        date: Date,
        as_of: Date,
        history: &MonthlyCpiHistory,
    ) -> Result<Option<f64>, DatedCpiError> {
        if self != &history.index {
            return Err(DatedCpiError::WrongHistory);
        }
        let month = cpi_month_start(date)?;
        let boundary = self.availability_month(as_of)?;
        if month > boundary {
            return Ok(None);
        }
        let known = lookup_month(&history.levels, month);
        if month < boundary && known.is_none() {
            return Err(DatedCpiError::MissingFixing(month));
        }
        Ok(known)
    }
    pub fn monthly_level<T: Real, E: From<DatedCpiError>>(
        &self,
        date: Date,
        as_of: Date,
        history: &MonthlyCpiHistory,
        mut forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        if let Some(v) = self.historical_level(date, as_of, history)? {
            return Ok(T::from_f64(v));
        }
        Ok(checked_level(forecast(cpi_month_start(date)?)?)?)
    }
}

pub(crate) fn lookup_month(rows: &[(Date, f64)], month: Date) -> Option<f64> {
    rows.binary_search_by_key(&month, |&(d, _)| d)
        .ok()
        .map(|i| rows[i].1)
}
pub(crate) fn normalize_months(rows: &mut [(Date, f64)]) -> Result<(), DatedCpiError> {
    for (d, _) in rows.iter_mut() {
        *d = cpi_month_start(*d)?;
    }
    rows.sort_unstable_by_key(|&(d, _)| d);
    if let Some(w) = rows.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(DatedCpiError::DuplicateMonth(w[0].0));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
pub struct MonthlyCpiHistory {
    index: MonthlyCpiIndex,
    levels: Vec<(Date, f64)>,
}
impl MonthlyCpiHistory {
    pub fn empty(index: &MonthlyCpiIndex) -> Self {
        Self {
            index: index.clone(),
            levels: Vec::new(),
        }
    }
    /// Any calendar day identifies its month; two aliases of one month are duplicates.
    pub fn try_new(
        index: &MonthlyCpiIndex,
        mut levels: Vec<(Date, f64)>,
    ) -> Result<Self, DatedCpiError> {
        for &(_, v) in &levels {
            checked_level(v)?;
        }
        normalize_months(&mut levels)?;
        Ok(Self {
            index: index.clone(),
            levels,
        })
    }
    pub fn index(&self) -> &MonthlyCpiIndex {
        &self.index
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpiInterpolation {
    Flat,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpiObservation {
    first: Date,
    second: Option<Date>,
    day: u8,
    days: u8,
}
impl CpiObservation {
    pub fn resolve(
        contract_date: Date,
        lag_months: u32,
        style: CpiInterpolation,
    ) -> Result<Self, DatedCpiError> {
        let first = cpi_month_offset(contract_date, months_back(lag_months)?)?;
        let (y, m, day) = contract_date.ymd();
        let second = if day > 1 && style == CpiInterpolation::Linear {
            Some(cpi_month_offset(first, 1)?)
        } else {
            None
        };
        Ok(Self {
            first,
            second,
            day,
            days: days_in_month(y, m),
        })
    }
    pub fn first_month(self) -> Date {
        self.first
    }
    /// Second fixing and its weight in the unlagged contract month, if required.
    pub fn second_month(self) -> Option<(Date, f64)> {
        self.second
            .map(|d| (d, f64::from(self.day - 1) / f64::from(self.days)))
    }
    pub fn latest_month(self) -> Date {
        self.second.unwrap_or(self.first)
    }
    /// Preserve the caller's forecast error. Known prints carry no forecast AD.
    pub fn level<T: Real, E: From<DatedCpiError>>(
        self,
        index: &MonthlyCpiIndex,
        as_of: Date,
        history: &MonthlyCpiHistory,
        mut forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        let first = index.monthly_level(self.first, as_of, history, &mut forecast)?;
        let Some(month) = self.second else {
            return Ok(first);
        };
        let second = index.monthly_level(month, as_of, history, forecast)?;
        Ok(checked_level(ZeroInflationCurve::interpolated_cpi(
            first, second, self.day, self.days,
        ))?)
    }
}
