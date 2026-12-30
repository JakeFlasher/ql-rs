//! Deterministic realized-volatility estimators for adjusted OHLC data.
//!
//! The routines in this module deliberately do not infer missing observations
//! or silently repair malformed bars.  Every estimator validates its input and
//! returns a typed error instead of panicking.
//! Positive finite prices yield finite log returns even when their quotient
//! overflows. Annualization scales the variance by observations per year.

use ql_math::scaled_math::log_ratio;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OhlcBar {
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum RealizedVolError {
    #[error("insufficient observations for realized-volatility estimator")]
    InsufficientObservations,
    #[error("price must be finite and strictly positive")]
    NonPositiveOrNonFinitePrice,
    #[error("OHLC high/low envelope is invalid")]
    InvalidHighLowEnvelope,
    #[error("annualization factor must be finite and strictly positive")]
    InvalidAnnualizationFactor,
    #[error("EWMA decay lambda must be finite and lie in (0, 1)")]
    InvalidDecayLambda,
}

pub trait CloseValue {
    fn close_value(&self) -> f64;
    fn try_close_value(&self) -> Result<f64, RealizedVolError> {
        let close = self.close_value();
        validate_price(close)?;
        Ok(close)
    }
}

impl CloseValue for f64 {
    fn close_value(&self) -> f64 {
        *self
    }
}

impl CloseValue for OhlcBar {
    fn close_value(&self) -> f64 {
        self.close
    }
    fn try_close_value(&self) -> Result<f64, RealizedVolError> {
        validate_bar(self)?;
        Ok(self.close)
    }
}

fn validate_annualization(annualization_days: f64) -> Result<(), RealizedVolError> {
    if annualization_days.is_finite() && annualization_days > 0.0 {
        Ok(())
    } else {
        Err(RealizedVolError::InvalidAnnualizationFactor)
    }
}

fn validate_price(value: f64) -> Result<(), RealizedVolError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(RealizedVolError::NonPositiveOrNonFinitePrice)
    }
}

fn validate_bar(bar: &OhlcBar) -> Result<(), RealizedVolError> {
    validate_price(bar.open)?;
    validate_price(bar.high)?;
    validate_price(bar.low)?;
    validate_price(bar.close)?;
    if bar.low > bar.high
        || bar.open < bar.low
        || bar.open > bar.high
        || bar.close < bar.low
        || bar.close > bar.high
    {
        return Err(RealizedVolError::InvalidHighLowEnvelope);
    }
    Ok(())
}

fn finite(value: f64) -> Result<f64, RealizedVolError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(RealizedVolError::NonPositiveOrNonFinitePrice)
    }
}

fn sample_variance(values: &[f64]) -> Result<f64, RealizedVolError> {
    if values.len() < 2 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    // Center before summing. Equal nonzero returns have zero sample risk.
    let anchor = values[0];
    let mean = values.iter().map(|x| x - anchor).sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| {
            let delta = (*value - anchor) - mean;
            delta * delta
        })
        .sum::<f64>()
        / (values.len() - 1) as f64;
    Ok(finite(variance)?.max(0.0))
}

fn annual_vol(variance: f64, days: f64) -> Result<f64, RealizedVolError> {
    let annual = variance * days;
    finite(if annual.is_normal() {
        annual.sqrt()
    } else {
        variance.sqrt() * days.sqrt()
    })
}

fn close_log_returns<T: CloseValue>(prices: &[T]) -> Result<Vec<f64>, RealizedVolError> {
    let mut returns = Vec::with_capacity(prices.len() - 1);
    let mut previous = prices[0].try_close_value()?;
    for price in &prices[1..] {
        let current = price.try_close_value()?;
        returns.push(finite(log_ratio(current, previous))?);
        previous = current;
    }
    Ok(returns)
}

/// Close-to-close annualized volatility.  `prices` may be either close
/// prices (`f64`) or OHLC bars; the latter use their close field.
pub fn realized_vol_close_to_close<T: CloseValue>(
    prices: &[T],
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    validate_annualization(annualization_days)?;
    if prices.len() < 3 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    let returns = close_log_returns(prices)?;
    annual_vol(sample_variance(&returns)?, annualization_days)
}

/// Rolling close-to-close annualized volatility, aligned to the ending close
/// of each window.  A window of `W` means `W+1` closes.
pub fn rolling_vol_close_to_close<T: CloseValue>(
    prices: &[T],
    window: usize,
    annualization_days: f64,
) -> Result<Vec<f64>, RealizedVolError> {
    validate_annualization(annualization_days)?;
    if window < 2 || prices.len() <= window {
        return Err(RealizedVolError::InsufficientObservations);
    }
    rolling(close_log_returns(prices)?, window, |slice| {
        annual_vol(sample_variance(slice)?, annualization_days)
    })
}

// Window i never again reads positions before i. Preserve ordered window
// reductions and reuse their input buffer for the output.
fn rolling(
    mut terms: Vec<f64>,
    window: usize,
    value: impl Fn(&[f64]) -> Result<f64, RealizedVolError>,
) -> Result<Vec<f64>, RealizedVolError> {
    let count = terms.len() - window + 1;
    for i in 0..count {
        terms[i] = value(&terms[i..i + window])?;
    }
    terms.truncate(count);
    Ok(terms)
}

fn validate_bars(bars: &[OhlcBar], minimum: usize) -> Result<(), RealizedVolError> {
    if bars.len() < minimum {
        return Err(RealizedVolError::InsufficientObservations);
    }
    bars.iter().try_for_each(validate_bar)
}

fn rolling_range_vol(
    bars: &[OhlcBar],
    window: usize,
    annualization_days: f64,
    daily_term: impl Fn(&OhlcBar) -> f64,
    annualize: impl Fn(f64, usize, f64) -> Result<f64, RealizedVolError>,
) -> Result<Vec<f64>, RealizedVolError> {
    validate_annualization(annualization_days)?;
    if window == 0 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    validate_bars(bars, window)?;
    rolling(bars.iter().map(daily_term).collect(), window, |slice| {
        annualize(slice.iter().sum(), window, annualization_days)
    })
}

fn parkinson_term(bar: &OhlcBar) -> f64 {
    let range = log_ratio(bar.high, bar.low);
    range * range
}

fn parkinson_vol(sum: f64, n: usize, days: f64) -> Result<f64, RealizedVolError> {
    annual_vol(sum / (4.0 * n as f64 * std::f64::consts::LN_2), days)
}

/// Parkinson high-low estimator.
pub fn realized_vol_parkinson(
    bars: &[OhlcBar],
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    validate_annualization(annualization_days)?;
    validate_bars(bars, 1)?;
    let sum = bars.iter().map(parkinson_term).sum();
    parkinson_vol(sum, bars.len(), annualization_days)
}

pub fn rolling_vol_parkinson(
    bars: &[OhlcBar],
    window: usize,
    annualization_days: f64,
) -> Result<Vec<f64>, RealizedVolError> {
    rolling_range_vol(
        bars,
        window,
        annualization_days,
        parkinson_term,
        parkinson_vol,
    )
}

fn range_vol(variance: f64, days: f64) -> Result<f64, RealizedVolError> {
    // Nearly constant bars can leave a small negative roundoff residual.
    let tolerance = 64.0 * f64::EPSILON * (1.0 + variance.abs());
    if variance < -tolerance {
        return Err(RealizedVolError::InvalidHighLowEnvelope);
    }
    annual_vol(variance.max(0.0), days)
}

fn garman_klass_term(bar: &OhlcBar) -> f64 {
    let range = log_ratio(bar.high, bar.low);
    let close_open = log_ratio(bar.close, bar.open);
    0.5 * range * range - (2. * std::f64::consts::LN_2 - 1.) * close_open * close_open
}

fn garman_klass_vol(sum: f64, n: usize, days: f64) -> Result<f64, RealizedVolError> {
    range_vol(sum / n as f64, days)
}

/// Garman--Klass OHLC estimator.
pub fn realized_vol_garman_klass(
    bars: &[OhlcBar],
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    validate_annualization(annualization_days)?;
    validate_bars(bars, 1)?;
    let sum = bars.iter().map(garman_klass_term).sum();
    garman_klass_vol(sum, bars.len(), annualization_days)
}

pub fn rolling_vol_garman_klass(
    bars: &[OhlcBar],
    window: usize,
    annualization_days: f64,
) -> Result<Vec<f64>, RealizedVolError> {
    rolling_range_vol(
        bars,
        window,
        annualization_days,
        garman_klass_term,
        garman_klass_vol,
    )
}

fn yang_zhang_day(bar: &OhlcBar) -> (f64, f64) {
    // A one-tick high/close difference can vanish in log(H/O) − log(C/O).
    let rs = log_ratio(bar.high, bar.open) * log_ratio(bar.high, bar.close)
        + log_ratio(bar.low, bar.open) * log_ratio(bar.low, bar.close);
    (log_ratio(bar.close, bar.open), rs)
}

fn finalize_yang_zhang_vol(
    overnight: &[f64],
    close_open: &[f64],
    rs_sum: f64,
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    let sigma_o = sample_variance(overnight)?;
    let sigma_c = sample_variance(close_open)?;
    let w = close_open.len() as f64;
    let sigma_rs = rs_sum / w;
    let k = 0.34 / (1.34 + (w + 1.0) / (w - 1.0));
    range_vol(
        sigma_o + k * sigma_c + (1.0 - k) * sigma_rs,
        annualization_days,
    )
}

/// Yang--Zhang minimum-variance unbiased estimator.  Without a supplied prior
/// close, overnight returns begin at the second bar so every jump is genuine.
pub fn realized_vol_yang_zhang(
    bars: &[OhlcBar],
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    validate_annualization(annualization_days)?;
    validate_bars(bars, 3)?;
    yang_zhang(bars, None, annualization_days)
}

pub fn realized_vol_yang_zhang_with_previous_close(
    bars: &[OhlcBar],
    previous_close: f64,
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    validate_annualization(annualization_days)?;
    validate_bars(bars, 2)?;
    validate_price(previous_close)?;
    yang_zhang(bars, Some(previous_close), annualization_days)
}

fn yang_zhang(
    bars: &[OhlcBar],
    mut prior: Option<f64>,
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    let mut overnight = Vec::with_capacity(bars.len());
    let mut close_open = Vec::with_capacity(bars.len());
    let mut rs_sum = 0.0;
    for bar in bars {
        if let Some(previous) = prior {
            overnight.push(log_ratio(bar.open, previous));
        }
        prior = Some(bar.close);
        let (c, range) = yang_zhang_day(bar);
        close_open.push(c);
        rs_sum += range;
    }
    finalize_yang_zhang_vol(&overnight, &close_open, rs_sum, annualization_days)
}

pub fn rolling_vol_yang_zhang(
    bars: &[OhlcBar],
    window: usize,
    annualization_days: f64,
) -> Result<Vec<f64>, RealizedVolError> {
    validate_annualization(annualization_days)?;
    if window < 3 || bars.len() < window {
        return Err(RealizedVolError::InsufficientObservations);
    }
    bars.iter().try_for_each(validate_bar)?;
    let overnight = bars
        .windows(2)
        .map(|p| log_ratio(p[1].open, p[0].close))
        .collect::<Vec<_>>();
    let mut close_open = Vec::with_capacity(bars.len());
    let mut ranges = Vec::with_capacity(bars.len());
    for bar in bars {
        let (c, rs) = yang_zhang_day(bar);
        close_open.push(c);
        ranges.push(rs);
    }
    let mut result = Vec::with_capacity(bars.len() - window + 1);
    for start in 0..=bars.len() - window {
        let end = start + window;
        result.push(finalize_yang_zhang_vol(
            &overnight[start.saturating_sub(1)..end - 1],
            &close_open[start..end],
            ranges[start..end].iter().sum(),
            annualization_days,
        )?);
    }
    Ok(result)
}

/// Annualized EWMA volatility for each return.  The first result is seeded by
/// the first squared log return; subsequent values use the recursive update.
pub fn realized_vol_ewma_series(
    prices: &[f64],
    annualization_days: f64,
    lambda: f64,
) -> Result<Vec<f64>, RealizedVolError> {
    validate_annualization(annualization_days)?;
    if !(lambda > 0.0 && lambda < 1.0) {
        return Err(RealizedVolError::InvalidDecayLambda);
    }
    if prices.len() < 2 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    let mut result = close_log_returns(prices)?;
    let mut variance = 0.0;
    let mut previous = 0.0;
    for (index, value) in result.iter_mut().enumerate() {
        let squared = *value * *value;
        variance = if index == 0 {
            squared
        } else {
            lambda * variance + (1.0 - lambda) * squared
        };
        // A run of flat closes can underflow the daily variance while
        // the annualized standard deviation is still representable.
        *value = if *value == 0. && variance < f64::MIN_POSITIVE {
            previous * lambda.sqrt()
        } else {
            annual_vol(variance, annualization_days)?
        };
        previous = *value;
    }
    Ok(result)
}
