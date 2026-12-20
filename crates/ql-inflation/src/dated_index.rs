//! Monthly and quarterly CPI levels. Index availability and cashflow observation
//! lag are distinct. Forecasts are requested only for periods the index may project.
use crate::ZeroInflationCurve;
use ql_ad::{Real, TapeScope};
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
/// Quarter-start (`Jan 1`, `Apr 1`, `Jul 1`, `Oct 1`), matching QuantLib `inflationPeriod(d, Quarterly).first`.
pub fn cpi_quarter_start(date: Date) -> Result<Date, DatedCpiError> {
    let (y, m, _) = date.ymd();
    let start_m = m - (m - 1) % 3;
    Ok(Date::from_ymd(y, start_m, 1)?)
}
///Inclusive `(quarter_start, quarter_end)` matching QuantLib `inflationPeriod(d, Quarterly)`.
pub fn cpi_quarter_period(date: Date) -> Result<(Date, Date), DatedCpiError> {
    let (y, m, _) = date.ymd();
    let start_m = m - (m - 1) % 3;
    let end_m = start_m + 2;
    Ok((
        Date::from_ymd(y, start_m, 1)?,
        Date::from_ymd(y, end_m, days_in_month(y, end_m))?,
    ))
}
/// Quarter-start displaced by signed calendar quarters.
pub fn cpi_quarter_offset(date: Date, quarters: i32) -> Result<Date, DatedCpiError> {
    let months = quarters
        .checked_mul(3)
        .ok_or(DatedCpiError::InvalidConvention)?;
    cpi_month_offset(cpi_quarter_start(date)?, months)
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
fn validate_index_args(
    name: impl Into<String>,
    availability_lag_months: u32,
) -> Result<(String, u32), DatedCpiError> {
    let name = name.into();
    if name.trim().is_empty() {
        return Err(DatedCpiError::InvalidConvention);
    }
    months_back(availability_lag_months)?;
    Ok((name, availability_lag_months))
}
fn normalize_periods(
    rows: &mut [(Date, f64)],
    period_start: fn(Date) -> Result<Date, DatedCpiError>,
) -> Result<(), DatedCpiError> {
    for (d, _) in rows.iter_mut() {
        *d = period_start(*d)?;
    }
    rows.sort_unstable_by_key(|&(d, _)| d);
    if let Some(w) = rows.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(DatedCpiError::DuplicateMonth(w[0].0));
    }
    Ok(())
}
fn lookup_historical_fixing<I: PartialEq>(
    index: &I,
    history_index: &I,
    levels: &[(Date, f64)],
    period: impl FnOnce() -> Result<Date, DatedCpiError>,
    boundary: impl FnOnce() -> Result<Date, DatedCpiError>,
) -> Result<Option<f64>, DatedCpiError> {
    if index != history_index {
        return Err(DatedCpiError::WrongHistory);
    }
    let period = period()?;
    let boundary = boundary()?;
    if period > boundary {
        return Ok(None);
    }
    let known = lookup_month(levels, period);
    if period < boundary && known.is_none() {
        return Err(DatedCpiError::MissingFixing(period));
    }
    Ok(known)
}
fn resolve_level<T: Real, E: From<DatedCpiError>>(
    historical: Option<f64>,
    period: Date,
    mut forecast: impl FnMut(Date) -> Result<T, E>,
) -> Result<T, E> {
    if let Some(v) = historical {
        return Ok(T::from_f64(v));
    }
    TapeScope::rollback_on_err(|| Ok(checked_level(forecast(period)?)?))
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
        let (name, availability_lag_months) = validate_index_args(name, availability_lag_months)?;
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
    pub fn uk_hicp() -> Self {
        Self::named("UK HICP")
    }
    pub fn eu_hicp() -> Self {
        Self::named("EU HICP")
    }
    pub fn eu_hicpxt() -> Self {
        Self::named("EU HICPXT")
    }
    pub fn fr_hicp() -> Self {
        Self::named("France HICP")
    }
    pub fn us_cpi() -> Self {
        Self::named("USA CPI")
    }
    pub fn za_cpi() -> Self {
        Self::named("South Africa CPI")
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
        lookup_historical_fixing(
            self,
            &history.index,
            &history.levels,
            || cpi_month_start(date),
            || self.availability_month(as_of),
        )
    }
    pub fn monthly_level<T: Real, E: From<DatedCpiError>>(
        &self,
        date: Date,
        as_of: Date,
        history: &MonthlyCpiHistory,
        forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        resolve_level(
            self.historical_level(date, as_of, history)?,
            cpi_month_start(date)?,
            forecast,
        )
    }
}

pub(crate) fn lookup_month(rows: &[(Date, f64)], month: Date) -> Option<f64> {
    rows.binary_search_by_key(&month, |&(d, _)| d)
        .ok()
        .map(|i| rows[i].1)
}
pub(crate) fn normalize_months(rows: &mut [(Date, f64)]) -> Result<(), DatedCpiError> {
    normalize_periods(rows, cpi_month_start)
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
        TapeScope::rollback_on_err(|| {
            let first = index.monthly_level(self.first, as_of, history, &mut forecast)?;
            let Some(month) = self.second else {
                return Ok(first);
            };
            let second = index.monthly_level(month, as_of, history, forecast)?;
            Ok(checked_level(ZeroInflationCurve::interpolated_cpi(
                first, second, self.day, self.days,
            ))?)
        })
    }
}

/// Quarterly CPI index (e.g. QuantLib `AUCPI(Quarterly, false)` with 2-month availability lag).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuarterlyCpiIndex {
    name: String,
    availability_lag_months: u32,
}

impl QuarterlyCpiIndex {
    pub fn new(
        name: impl Into<String>,
        availability_lag_months: u32,
    ) -> Result<Self, DatedCpiError> {
        let (name, availability_lag_months) = validate_index_args(name, availability_lag_months)?;
        Ok(Self {
            name,
            availability_lag_months,
        })
    }
    /// Australian CPI (`Australia CPI`, quarterly publication, 2-month availability lag),
    /// matching QuantLib `AUCPI(Quarterly, false)`.
    pub fn au_cpi() -> Self {
        Self {
            name: "Australia CPI".into(),
            availability_lag_months: 2,
        }
    }
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn availability_lag_months(&self) -> u32 {
        self.availability_lag_months
    }
    /// Quarter-start of `as_of - availability_lag_months`: the latest quarter for which
    /// a published print is admissible (earlier quarters must be published; later quarters
    /// must be projected).
    pub fn availability_quarter(&self, as_of: Date) -> Result<Date, DatedCpiError> {
        let lagged = cpi_month_offset(as_of, months_back(self.availability_lag_months)?)?;
        cpi_quarter_start(lagged)
    }
    pub fn historical_level(
        &self,
        date: Date,
        as_of: Date,
        history: &QuarterlyCpiHistory,
    ) -> Result<Option<f64>, DatedCpiError> {
        lookup_historical_fixing(
            self,
            &history.index,
            &history.levels,
            || cpi_quarter_start(date),
            || self.availability_quarter(as_of),
        )
    }
    pub fn quarterly_level<T: Real, E: From<DatedCpiError>>(
        &self,
        date: Date,
        as_of: Date,
        history: &QuarterlyCpiHistory,
        forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        resolve_level(
            self.historical_level(date, as_of, history)?,
            cpi_quarter_start(date)?,
            forecast,
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct QuarterlyCpiHistory {
    index: QuarterlyCpiIndex,
    levels: Vec<(Date, f64)>,
}

impl QuarterlyCpiHistory {
    pub fn empty(index: &QuarterlyCpiIndex) -> Self {
        Self {
            index: index.clone(),
            levels: Vec::new(),
        }
    }
    /// Any calendar day within a quarter identifies that quarter's fixing (`cpi_quarter_start`).
    /// Two dates in the same quarter are rejected as `DuplicateMonth(quarter_start)`.
    pub fn try_new(
        index: &QuarterlyCpiIndex,
        mut levels: Vec<(Date, f64)>,
    ) -> Result<Self, DatedCpiError> {
        for &(_, v) in &levels {
            checked_level(v)?;
        }
        normalize_periods(&mut levels, cpi_quarter_start)?;
        Ok(Self {
            index: index.clone(),
            levels,
        })
    }
    pub fn index(&self) -> &QuarterlyCpiIndex {
        &self.index
    }
    pub fn last_fixing_date(&self) -> Option<Date> {
        self.levels.last().map(|&(d, _)| d)
    }
}

/// Lagged quarterly CPI observation matching QuantLib `CPI::laggedFixing` for `Quarterly` indices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuarterlyCpiObservation {
    first: Date,
    second: Option<Date>,
    elapsed_days: u16,
    period_days: u16,
}

impl QuarterlyCpiObservation {
    pub fn resolve(
        contract_date: Date,
        lag_months: u32,
        style: CpiInterpolation,
    ) -> Result<Self, DatedCpiError> {
        let lagged = cpi_month_offset(contract_date, months_back(lag_months)?)?;
        let first = cpi_quarter_start(lagged)?;
        let (interp_start, interp_end) = cpi_quarter_period(contract_date)?;
        let elapsed = u16::try_from(contract_date - interp_start)
            .map_err(|_| DatedCpiError::InvalidConvention)?;
        let total = u16::try_from((interp_end - interp_start) + 1)
            .map_err(|_| DatedCpiError::InvalidConvention)?;
        let second = if elapsed > 0 && style == CpiInterpolation::Linear {
            Some(cpi_quarter_offset(first, 1)?)
        } else {
            None
        };
        Ok(Self {
            first,
            second,
            elapsed_days: elapsed,
            period_days: total,
        })
    }
    pub fn first_quarter(self) -> Date {
        self.first
    }
    /// Second quarter start and its interpolation weight in the unlagged contract quarter, if required.
    pub fn second_quarter(self) -> Option<(Date, f64)> {
        self.second.map(|q| {
            (
                q,
                f64::from(self.elapsed_days) / f64::from(self.period_days),
            )
        })
    }
    pub fn latest_quarter(self) -> Date {
        self.second.unwrap_or(self.first)
    }
    pub fn level<T: Real, E: From<DatedCpiError>>(
        self,
        index: &QuarterlyCpiIndex,
        as_of: Date,
        history: &QuarterlyCpiHistory,
        mut forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<T, E> {
        TapeScope::rollback_on_err(|| {
            let a = index.quarterly_level(self.first, as_of, history, &mut forecast)?;
            let Some((second_q, w)) = self.second_quarter() else {
                return Ok(a);
            };
            let b = index.quarterly_level(second_q, as_of, history, forecast)?;
            Ok(checked_level((b - a).mul_add(T::from_f64(w), a))?)
        })
    }
}
