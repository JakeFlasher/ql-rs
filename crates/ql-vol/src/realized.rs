//! Deterministic realized-volatility estimators for adjusted OHLC data.
//!
//! The routines in this module deliberately do not infer missing observations
//! or silently repair malformed bars.  Every estimator validates its input and
//! returns a typed error instead of panicking.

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

fn sample_variance(values: &[f64]) -> Result<f64, RealizedVolError> {
    if values.len() < 2 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| {
            let delta = *value - mean;
            delta * delta
        })
        .sum::<f64>()
        / (values.len() - 1) as f64;
    if variance.is_finite() {
        Ok(variance.max(0.0))
    } else {
        Err(RealizedVolError::NonPositiveOrNonFinitePrice)
    }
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
    let mut returns = Vec::with_capacity(prices.len() - 1);
    let mut previous = prices[0].try_close_value()?;
    for price in &prices[1..] {
        let current = price.try_close_value()?;
        let return_value = (current / previous).ln();
        if !return_value.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        returns.push(return_value);
        previous = current;
    }
    let vol = (sample_variance(&returns)? * annualization_days).sqrt();
    if vol.is_finite() {
        Ok(vol)
    } else {
        Err(RealizedVolError::NonPositiveOrNonFinitePrice)
    }
}

/// Rolling close-to-close annualized volatility, aligned to the ending close
/// of each window.  A window of `W` means `W+1` closes.
pub fn rolling_vol_close_to_close<T: CloseValue>(
    prices: &[T],
    window: usize,
    annualization_days: f64,
) -> Result<Vec<f64>, RealizedVolError> {
    validate_annualization(annualization_days)?;
    if window < 2 || window == usize::MAX || prices.len() < window + 1 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    let mut returns = Vec::with_capacity(prices.len() - 1);
    let mut previous = prices[0].try_close_value()?;
    for price in &prices[1..] {
        let current = price.try_close_value()?;
        let value = (current / previous).ln();
        if !value.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        returns.push(value);
        previous = current;
    }
    returns
        .windows(window)
        .map(|slice| Ok((sample_variance(slice)? * annualization_days).sqrt()))
        .collect()
}

fn validate_bars(bars: &[OhlcBar], minimum: usize) -> Result<(), RealizedVolError> {
    if bars.len() < minimum {
        return Err(RealizedVolError::InsufficientObservations);
    }
    bars.iter().try_for_each(validate_bar)
}

/// Parkinson high-low estimator.
pub fn realized_vol_parkinson(
    bars: &[OhlcBar],
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    validate_annualization(annualization_days)?;
    validate_bars(bars, 1)?;
    let mut sum = 0.0;
    for bar in bars {
        let log_range = (bar.high / bar.low).ln();
        if !log_range.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        sum += log_range * log_range;
    }
    let vol = (annualization_days * sum / (4.0 * bars.len() as f64 * 2.0_f64.ln())).sqrt();
    if vol.is_finite() {
        Ok(vol)
    } else {
        Err(RealizedVolError::NonPositiveOrNonFinitePrice)
    }
}

pub fn rolling_vol_parkinson(
    bars: &[OhlcBar],
    window: usize,
    annualization_days: f64,
) -> Result<Vec<f64>, RealizedVolError> {
    validate_annualization(annualization_days)?;
    if window == 0 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    validate_bars(bars, window)?;
    let terms = bars
        .iter()
        .map(|bar| {
            let log_range = (bar.high / bar.low).ln();
            if !log_range.is_finite() {
                return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
            }
            Ok(log_range * log_range)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let denominator = 4.0 * window as f64 * 2.0_f64.ln();
    terms
        .windows(window)
        .map(|slice| {
            let sum = slice.iter().sum::<f64>();
            let vol = (annualization_days * sum / denominator).sqrt();
            if vol.is_finite() {
                Ok(vol)
            } else {
                Err(RealizedVolError::NonPositiveOrNonFinitePrice)
            }
        })
        .collect()
}

/// Garman--Klass OHLC estimator.
pub fn realized_vol_garman_klass(
    bars: &[OhlcBar],
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    validate_annualization(annualization_days)?;
    validate_bars(bars, 1)?;
    let coefficient = 2.0 * 2.0_f64.ln() - 1.0;
    let mut sum = 0.0;
    for bar in bars {
        let log_range = (bar.high / bar.low).ln();
        let log_close_open = (bar.close / bar.open).ln();
        if !log_range.is_finite() || !log_close_open.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        sum += 0.5 * log_range * log_range - coefficient * log_close_open * log_close_open;
    }
    let variance = sum / bars.len() as f64;
    // Tiny negative values can arise from cancellation for almost constant
    // bars.  A materially negative estimate is an invalid input/result.
    let tolerance = 64.0 * f64::EPSILON * (1.0 + variance.abs());
    if variance < -tolerance {
        return Err(RealizedVolError::InvalidHighLowEnvelope);
    }
    let vol = (annualization_days * variance.max(0.0)).sqrt();
    if vol.is_finite() {
        Ok(vol)
    } else {
        Err(RealizedVolError::NonPositiveOrNonFinitePrice)
    }
}

pub fn rolling_vol_garman_klass(
    bars: &[OhlcBar],
    window: usize,
    annualization_days: f64,
) -> Result<Vec<f64>, RealizedVolError> {
    validate_annualization(annualization_days)?;
    if window == 0 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    validate_bars(bars, window)?;
    let coefficient = 2.0 * 2.0_f64.ln() - 1.0;
    let terms = bars
        .iter()
        .map(|bar| {
            let log_range = (bar.high / bar.low).ln();
            let log_close_open = (bar.close / bar.open).ln();
            if !log_range.is_finite() || !log_close_open.is_finite() {
                return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
            }
            Ok(0.5 * log_range * log_range - coefficient * log_close_open * log_close_open)
        })
        .collect::<Result<Vec<_>, _>>()?;
    terms
        .windows(window)
        .map(|slice| {
            let sum = slice.iter().sum::<f64>();
            let variance = sum / window as f64;
            let tolerance = 64.0 * f64::EPSILON * (1.0 + variance.abs());
            if variance < -tolerance {
                return Err(RealizedVolError::InvalidHighLowEnvelope);
            }
            let vol = (annualization_days * variance.max(0.0)).sqrt();
            if vol.is_finite() {
                Ok(vol)
            } else {
                Err(RealizedVolError::NonPositiveOrNonFinitePrice)
            }
        })
        .collect()
}

fn finalize_yang_zhang_vol(
    sigma_o: f64,
    sigma_c: f64,
    sigma_rs: f64,
    window_len: usize,
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    if window_len < 2 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    let w = window_len as f64;
    let k = 0.34 / (1.34 + (w + 1.0) / (w - 1.0));
    let variance = sigma_o + k * sigma_c + (1.0 - k) * sigma_rs;
    let tolerance = 64.0 * f64::EPSILON * (1.0 + variance.abs());
    if variance < -tolerance {
        return Err(RealizedVolError::InvalidHighLowEnvelope);
    }
    let vol = (annualization_days * variance.max(0.0)).sqrt();
    if vol.is_finite() {
        Ok(vol)
    } else {
        Err(RealizedVolError::NonPositiveOrNonFinitePrice)
    }
}

/// Yang--Zhang minimum-variance unbiased estimator.  Without a supplied prior
/// close, overnight returns begin at the second bar so every jump is genuine.
pub fn realized_vol_yang_zhang(
    bars: &[OhlcBar],
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    validate_annualization(annualization_days)?;
    validate_bars(bars, 3)?;
    let mut overnight = Vec::with_capacity(bars.len() - 1);
    for i in 1..bars.len() {
        let value = (bars[i].open / bars[i - 1].close).ln();
        if !value.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        overnight.push(value);
    }
    let mut close_open = Vec::with_capacity(bars.len());
    let mut rs_sum = 0.0;
    for bar in bars {
        let c = (bar.close / bar.open).ln();
        if !c.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        close_open.push(c);
        let u = (bar.high / bar.open).ln();
        let d = (bar.low / bar.open).ln();
        let range_component = u * (u - c) + d * (d - c);
        if !range_component.is_finite() {
            return Err(RealizedVolError::InvalidHighLowEnvelope);
        }
        rs_sum += range_component;
    }
    let sigma_o = sample_variance(&overnight)?;
    let sigma_c = sample_variance(&close_open)?;
    let sigma_rs = rs_sum / bars.len() as f64;
    finalize_yang_zhang_vol(sigma_o, sigma_c, sigma_rs, bars.len(), annualization_days)
}

pub fn realized_vol_yang_zhang_with_previous_close(
    bars: &[OhlcBar],
    previous_close: f64,
    annualization_days: f64,
) -> Result<f64, RealizedVolError> {
    validate_annualization(annualization_days)?;
    validate_bars(bars, 2)?;
    validate_price(previous_close)?;
    let mut overnight = Vec::with_capacity(bars.len());
    let mut close_open = Vec::with_capacity(bars.len());
    let mut rs_sum = 0.0;
    let mut prior = previous_close;
    for bar in bars {
        let overnight_return = (bar.open / prior).ln();
        let close_open_return = (bar.close / bar.open).ln();
        if !overnight_return.is_finite() || !close_open_return.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        overnight.push(overnight_return);
        close_open.push(close_open_return);
        let u = (bar.high / bar.open).ln();
        let d = (bar.low / bar.open).ln();
        let c = close_open_return;
        let range_component = u * (u - c) + d * (d - c);
        if !range_component.is_finite() {
            return Err(RealizedVolError::InvalidHighLowEnvelope);
        }
        rs_sum += range_component;
        prior = bar.close;
    }
    let sigma_o = sample_variance(&overnight)?;
    let sigma_c = sample_variance(&close_open)?;
    let sigma_rs = rs_sum / bars.len() as f64;
    finalize_yang_zhang_vol(sigma_o, sigma_c, sigma_rs, bars.len(), annualization_days)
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
    let mut overnight = Vec::with_capacity(bars.len());
    let mut close_open = Vec::with_capacity(bars.len());
    let mut ranges = Vec::with_capacity(bars.len());
    for (index, bar) in bars.iter().enumerate() {
        let previous = if index == 0 {
            bar.open
        } else {
            bars[index - 1].close
        };
        let o = (bar.open / previous).ln();
        let c = (bar.close / bar.open).ln();
        let u = (bar.high / bar.open).ln();
        let d = (bar.low / bar.open).ln();
        let rs = u * (u - c) + d * (d - c);
        if !o.is_finite() || !c.is_finite() || !rs.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        overnight.push(o);
        close_open.push(c);
        ranges.push(rs);
    }
    let mut result = Vec::with_capacity(bars.len() - window + 1);
    for start in 0..=bars.len() - window {
        let end = start + window;
        let overnight_slice = if start == 0 {
            &overnight[1..end]
        } else {
            &overnight[start..end]
        };
        let sigma_o = sample_variance(overnight_slice)?;
        let sigma_c = sample_variance(&close_open[start..end])?;
        let sigma_rs = ranges[start..end].iter().sum::<f64>() / window as f64;
        result.push(finalize_yang_zhang_vol(
            sigma_o,
            sigma_c,
            sigma_rs,
            window,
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
    if !lambda.is_finite() || !(0.0..1.0).contains(&lambda) {
        return Err(RealizedVolError::InvalidDecayLambda);
    }
    if prices.len() < 2 {
        return Err(RealizedVolError::InsufficientObservations);
    }
    let mut result = Vec::with_capacity(prices.len() - 1);
    let mut variance = 0.0;
    let mut previous = prices[0];
    validate_price(previous)?;
    for (index, current) in prices.iter().copied().enumerate().skip(1) {
        validate_price(current)?;
        let return_value = (current / previous).ln();
        if !return_value.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        let squared = return_value * return_value;
        variance = if index == 1 {
            squared
        } else {
            lambda * variance + (1.0 - lambda) * squared
        };
        let vol = (annualization_days * variance.max(0.0)).sqrt();
        if !vol.is_finite() {
            return Err(RealizedVolError::NonPositiveOrNonFinitePrice);
        }
        result.push(vol);
        previous = current;
    }
    Ok(result)
}
