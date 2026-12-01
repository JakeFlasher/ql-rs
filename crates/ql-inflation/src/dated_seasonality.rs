//! Dated multiplicative seasonality for monthly zero-inflation and YoY curves.
//!
//! Matches QuantLib `MultiplicativePriceSeasonality` (`ql/termstructures/inflation/seasonality.cpp`)
//! with normalized positive factors ($\prod_{m=1}^{12} S_m = 1$) anchored at a dated
//! seasonality base month, plus multi-year non-stationary price factors and direct
//! 12-month YoY ratio seasonality.
use crate::{DatedCpiError, MultiplicativeSeasonality, cpi_month_offset, cpi_month_start};
use ql_ad::Real;
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DatedSeasonalityError {
    #[error("seasonality factors must be positive, finite, and a nonzero multiple of 12")]
    InvalidFactors,
    #[error("12-month seasonality product must equal 1 within tolerance")]
    UnnormalizedProduct,
    #[error("multi-year price seasonality is inconsistent at whole-year multiples of curve base")]
    InconsistentMultiYear,
    #[error("unrepresentable seasonally adjusted inflation rate")]
    InvalidAdjustedRate,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeasonalityMode {
    /// Multiplicative seasonality on CPI price levels (`MultiplicativePriceSeasonality`):
    /// zero-curve growth scales by `S(m_obs) / S(m_base)`, and YoY 1-year growth scales
    /// by `S(m_obs) / S(m_obs - 12m)` (which equals `1` for stationary 12-month price factors).
    PriceLevel,
    /// Multiplicative 1-year ratio seasonality anchored at the curve's base month:
    /// `1 + y_SA(m_obs) = (1 + y_NSA(m_obs)) * S(m_obs) / S(m_base)`.
    YoyRate,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedMultiplicativeSeasonality {
    base_month: Date,
    factors: Vec<f64>,
    mode: SeasonalityMode,
}

fn normalize_geometric(raw: &[f64]) -> Result<Vec<f64>, DatedSeasonalityError> {
    if raw.is_empty() || !raw.len().is_multiple_of(12) {
        return Err(DatedSeasonalityError::InvalidFactors);
    }
    let mut log_sum = 0.0;
    for &f in raw {
        if !f.is_finite() || f <= 0.0 {
            return Err(DatedSeasonalityError::InvalidFactors);
        }
        log_sum += f.ln();
    }
    let mean_log = log_sum / (raw.len() as f64);
    let out: Vec<f64> = raw.iter().map(|&f| (f.ln() - mean_log).exp()).collect();
    if out.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(DatedSeasonalityError::InvalidFactors);
    }
    Ok(out)
}

impl DatedMultiplicativeSeasonality {
    /// Stationary 12-month price-level seasonality anchored at `seasonality_base_date`'s month,
    /// requiring $\prod_{m=1}^{12} S_m = 1$ within `1e-6` and polishing $\sum \ln S_m = 0$
    /// to machine precision.
    pub fn new(
        seasonality_base_date: Date,
        factors: [f64; 12],
    ) -> Result<Self, DatedSeasonalityError> {
        if factors.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(DatedSeasonalityError::InvalidFactors);
        }
        let prod: f64 = factors.iter().product();
        if !prod.is_finite() || (prod - 1.0).abs() > 1e-6 {
            return Err(DatedSeasonalityError::UnnormalizedProduct);
        }
        Ok(Self {
            base_month: cpi_month_start(seasonality_base_date)?,
            factors: normalize_geometric(&factors)?,
            mode: SeasonalityMode::PriceLevel,
        })
    }

    /// Normalizes arbitrary positive 12-month price-level factors by their geometric mean
    /// so $\prod_{m=1}^{12} S_m = 1$ while preserving every ratio $S(m_a) / S(m_b)$
    /// (matching QuantLib `MultiplicativePriceSeasonality(base, Monthly, factors)`).
    pub fn from_unnormalized(
        seasonality_base_date: Date,
        factors: [f64; 12],
    ) -> Result<Self, DatedSeasonalityError> {
        Ok(Self {
            base_month: cpi_month_start(seasonality_base_date)?,
            factors: normalize_geometric(&factors)?,
            mode: SeasonalityMode::PriceLevel,
        })
    }

    /// Convenience constructor for January-through-December normalized price factors.
    pub fn jan_to_dec(factors: [f64; 12]) -> Result<Self, DatedSeasonalityError> {
        Self::new(Date::from_ymd(2000, 1, 1).unwrap(), factors)
    }

    /// Convert legacy `MultiplicativeSeasonality` (Jan..Dec) into `DatedMultiplicativeSeasonality`.
    pub fn from_jan_dec_legacy(
        s: MultiplicativeSeasonality,
    ) -> Result<Self, DatedSeasonalityError> {
        Self::from_unnormalized(Date::from_ymd(2000, 1, 1).unwrap(), s.factors)
    }

    /// Kerkhof-style monthly step growth multipliers $g_0, \dots, g_{11}$ ($\prod g_k = 1$),
    /// where moving from `base + k` to `base + k + 1` multiplies CPI by $g_k$.
    /// Converts to normalized price-level factors $S_m$ ($\prod S_m = 1$) so cumulative
    /// seasonal growth from `m_base` to `m_obs` equals $\prod g_k = S(m_{\text{obs}}) / S(m_{\text{base}})$.
    pub fn from_monthly_steps(
        seasonality_base_date: Date,
        monthly_steps: [f64; 12],
    ) -> Result<Self, DatedSeasonalityError> {
        if monthly_steps.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(DatedSeasonalityError::InvalidFactors);
        }
        let prod: f64 = monthly_steps.iter().product();
        if !prod.is_finite() || (prod - 1.0).abs() > 1e-6 {
            return Err(DatedSeasonalityError::UnnormalizedProduct);
        }
        let mut log_steps: Vec<f64> = monthly_steps.iter().map(|x| x.ln()).collect();
        let drift = log_steps.iter().sum::<f64>() / 12.0;
        for s in &mut log_steps {
            *s -= drift;
        }
        let mut levels = [1.0; 12];
        let mut acc = 0.0;
        for k in 1..12 {
            acc += log_steps[k - 1];
            levels[k] = acc.exp();
        }
        Self::from_unnormalized(seasonality_base_date, levels)
    }

    /// Multi-year non-stationary price-level seasonality ($12 \times K$ positive factors,
    /// wrapping every $12 K$ months) as in QuantLib `MultiplicativePriceSeasonality`.
    pub fn multi_year(
        seasonality_base_date: Date,
        factors: Vec<f64>,
    ) -> Result<Self, DatedSeasonalityError> {
        Ok(Self {
            base_month: cpi_month_start(seasonality_base_date)?,
            factors: normalize_geometric(&factors)?,
            mode: SeasonalityMode::PriceLevel,
        })
    }

    /// Stationary 12-month multiplicative YoY 1-year ratio seasonality anchored at
    /// `seasonality_base_date`, normalizing geometric mean to $\prod_{m=1}^{12} S_m = 1$
    /// after validating $|\prod S_m - 1| \le 10^{-6}$.
    pub fn yoy_monthly(
        seasonality_base_date: Date,
        factors: [f64; 12],
    ) -> Result<Self, DatedSeasonalityError> {
        let mut s = Self::new(seasonality_base_date, factors)?;
        s.mode = SeasonalityMode::YoyRate;
        Ok(s)
    }

    pub fn seasonality_base_month(&self) -> Date {
        self.base_month
    }

    pub fn factors(&self) -> &[f64] {
        &self.factors
    }

    pub fn mode(&self) -> SeasonalityMode {
        self.mode
    }

    /// Raw normalized factor $S(m)$ at the fixing month containing `date`.
    pub fn factor_at(&self, date: Date) -> Result<f64, DatedSeasonalityError> {
        let m = cpi_month_start(date)?;
        let diff = (i64::from(m.year()) - i64::from(self.base_month.year())) * 12
            + (i64::from(m.month()) - i64::from(self.base_month.month()));
        let idx = diff.rem_euclid(self.factors.len() as i64) as usize;
        Ok(self.factors[idx])
    }

    /// QuantLib `MultiplicativePriceSeasonality::isConsistent` check at whole-year
    /// offsets from `curve_base_month`.
    pub fn is_consistent_with_zero_base(
        &self,
        curve_base_month: Date,
    ) -> Result<bool, DatedSeasonalityError> {
        let base = cpi_month_start(curve_base_month)?;
        let years = self.factors.len() / 12;
        if years <= 1 {
            return Ok(true);
        }
        let f_base = self.factor_at(base)?;
        for y in 1..years {
            let later = cpi_month_offset(base, (y * 12) as i32)?;
            let f_later = self.factor_at(later)?;
            if (f_later - f_base).abs() >= 1e-5 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Seasonal CPI level multiplier $S(m_{\text{obs}}) / S(m_{\text{base}})$, equal to `1.0`
    /// when `obs_date` is in `curve_base_month`.
    pub fn cpi_growth_ratio(
        &self,
        curve_base_month: Date,
        obs_date: Date,
    ) -> Result<f64, DatedSeasonalityError> {
        let base = cpi_month_start(curve_base_month)?;
        let obs = cpi_month_start(obs_date)?;
        if obs == base {
            return Ok(1.0);
        }
        let r = self.factor_at(obs)? / self.factor_at(base)?;
        (r.is_finite() && r > 0.0)
            .then_some(r)
            .ok_or(DatedSeasonalityError::InvalidFactors)
    }

    /// Seasonal 1-year growth multiplier for YoY projections:
    /// - `PriceLevel`: $S(m_{\text{obs}}) / S(m_{\text{obs}} - 12\text{m})$ (QuantLib `correctYoYRate`)
    /// - `YoyRate`: $S(m_{\text{obs}}) / S(m_{\text{base}})$ (`1.0` at `curve_base_month`)
    pub fn yoy_growth_ratio(
        &self,
        curve_base_month: Date,
        obs_date: Date,
    ) -> Result<f64, DatedSeasonalityError> {
        let obs = cpi_month_start(obs_date)?;
        let r = match self.mode {
            SeasonalityMode::PriceLevel => {
                if self.factors.len() == 12 {
                    1.0
                } else {
                    let prior = cpi_month_offset(obs, -12)?;
                    self.factor_at(obs)? / self.factor_at(prior)?
                }
            }
            SeasonalityMode::YoyRate => {
                let base = cpi_month_start(curve_base_month)?;
                if obs == base {
                    1.0
                } else {
                    self.factor_at(obs)? / self.factor_at(base)?
                }
            }
        };
        (r.is_finite() && r > 0.0)
            .then_some(r)
            .ok_or(DatedSeasonalityError::InvalidFactors)
    }

    /// Adjust an unadjusted annual zero-inflation rate at `obs_date`.
    pub fn correct_zero_rate<T: Real>(
        &self,
        raw_rate: T,
        curve_base_month: Date,
        obs_date: Date,
        clock: &DayCounter,
    ) -> Result<T, DatedSeasonalityError> {
        let base = cpi_month_start(curve_base_month)?;
        let obs = cpi_month_start(obs_date)?;
        if !raw_rate.all_lanes_finite() || raw_rate.val() <= -1.0 {
            return Err(DatedSeasonalityError::InvalidAdjustedRate);
        }
        if obs == base {
            return Ok(raw_rate);
        }
        let years = clock.year_fraction(base, obs, None, None);
        if !years.is_finite() || years <= 0.0 {
            return Err(DatedSeasonalityError::InvalidAdjustedRate);
        }
        let ratio = self.cpi_growth_ratio(base, obs)?;
        if ratio == 1.0 {
            return Ok(raw_rate);
        }
        let z = (raw_rate.ln_1p() + ratio.ln() / years).exp_m1();
        (z.all_lanes_finite() && z.val() > -1.0)
            .then_some(z)
            .ok_or(DatedSeasonalityError::InvalidAdjustedRate)
    }

    /// Adjust an unadjusted annual YoY inflation rate: `(1 + raw_rate) * f - 1`.
    pub fn correct_yoy_rate<T: Real>(
        &self,
        raw_rate: T,
        curve_base_month: Date,
        obs_date: Date,
    ) -> Result<T, DatedSeasonalityError> {
        if !raw_rate.all_lanes_finite() || raw_rate.val() <= -1.0 {
            return Err(DatedSeasonalityError::InvalidAdjustedRate);
        }
        let ratio = self.yoy_growth_ratio(curve_base_month, obs_date)?;
        if ratio == 1.0 {
            return Ok(raw_rate);
        }
        let y = raw_rate.mul_add(T::from_f64(ratio), T::from_f64(ratio - 1.0));
        (y.all_lanes_finite() && y.val() > -1.0)
            .then_some(y)
            .ok_or(DatedSeasonalityError::InvalidAdjustedRate)
    }
}
