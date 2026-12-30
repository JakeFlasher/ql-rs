//! Dated multiplicative seasonality for monthly zero-inflation and YoY curves.
//!
//! Matches QuantLib `MultiplicativePriceSeasonality` (`ql/termstructures/inflation/seasonality.cpp`)
//! with normalized positive factors ($\prod_{m=1}^{12} S_m = 1$) anchored at a dated
//! seasonality base month, plus multi-year non-stationary price factors and direct
//! 12-month YoY ratio seasonality.
use crate::{DatedCpiError, MultiplicativeSeasonality, cpi_month_start};
use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::scaled_math::{log_ratio, scaled_exp, scaled_ln};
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

/// The two positive monthly factors, retained separately until annualization.
#[derive(Clone, Copy)]
pub(crate) struct SeasonalRatio(pub f64, pub f64);

impl SeasonalRatio {
    fn value(self) -> Result<f64, DatedSeasonalityError> {
        let f = self.0 / self.1;
        (f.is_finite() && f > 0.)
            .then_some(f)
            .ok_or(DatedSeasonalityError::InvalidFactors)
    }

    pub(crate) fn ln(self) -> f64 {
        log_ratio(self.0, self.1)
    }

    // Only the multiplier is annualized. The adjusted quote is affine in the raw rate.
    pub(crate) fn adjust<T: Real>(self, raw: T, years: f64) -> Result<T, DatedSeasonalityError> {
        if self.0 == self.1 {
            return Ok(raw);
        }
        TapeScope::rollback_on_err(|| {
            let (factor, shift) = if years == 1. {
                (self.0 / self.1, (self.0 - self.1) / self.1)
            } else {
                let shift = (self.ln() / years).exp_m1();
                (1. + shift, shift)
            };
            let adjusted = if raw.val() > -0.5
                && (0.5..=2.).contains(&factor)
                && (raw.val() * factor + shift).abs() >= 0.5 * shift.abs()
            {
                raw.mul_add(T::from_f64(factor), T::from_f64(shift))
            } else {
                // For cancellation or extreme factors, contract gross growth before rounding.
                let c = ScaledJetCoeff::from_f64;
                let mut f = c(self.0) / self.1;
                let mut t = years;
                // Dyadic year fractions such as a half or quarter reduce to repeated squaring.
                while t > 0. && t < 1. {
                    f = f * f;
                    t *= 2.;
                }
                if t != 1. {
                    f = scaled_exp(scaled_ln(f) / t);
                }
                if raw.val() <= -0.5 {
                    T::sum_products(&[(f, [raw + 1.]), (c(-1.), [T::one()])])
                } else {
                    T::sum_products(&[(f, [raw]), (f, [T::one()]), (c(-1.), [T::one()])])
                }
            };
            (adjusted.all_lanes_finite() && adjusted.val() > -1.)
                .then_some(adjusted)
                .ok_or(DatedSeasonalityError::InvalidAdjustedRate)
        })
    }
}

fn normalized_factors(mut logs: Vec<f64>) -> Result<Vec<f64>, DatedSeasonalityError> {
    let mean_log = logs.iter().sum::<f64>() / (logs.len() as f64);
    for factor in &mut logs {
        *factor = (*factor - mean_log).exp();
        if !factor.is_finite() || *factor <= 0. {
            return Err(DatedSeasonalityError::InvalidFactors);
        }
    }
    Ok(logs)
}

fn normalize_geometric(raw: &[f64]) -> Result<Vec<f64>, DatedSeasonalityError> {
    if raw.is_empty()
        || !raw.len().is_multiple_of(12)
        || raw.iter().any(|x| !x.is_finite() || *x <= 0.)
    {
        return Err(DatedSeasonalityError::InvalidFactors);
    }
    // Normalize away a common scale before taking logarithms.
    normalized_factors(raw.iter().map(|&x| log_ratio(x, raw[0])).collect())
}

fn checked_year(factors: [f64; 12]) -> Result<[f64; 12], DatedSeasonalityError> {
    if factors.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err(DatedSeasonalityError::InvalidFactors);
    }
    let logs = factors.map(f64::ln);
    if logs.iter().sum::<f64>().exp_m1().abs() > 1e-6 {
        return Err(DatedSeasonalityError::UnnormalizedProduct);
    }
    Ok(logs)
}

impl DatedMultiplicativeSeasonality {
    /// Stationary 12-month price-level seasonality anchored at `seasonality_base_date`'s month,
    /// requiring $\prod_{m=1}^{12} S_m = 1$ within `1e-6` and polishing $\sum \ln S_m = 0$
    /// to machine precision.
    pub fn new(
        seasonality_base_date: Date,
        factors: [f64; 12],
    ) -> Result<Self, DatedSeasonalityError> {
        let logs = checked_year(factors)?;
        let scale = (-logs.iter().sum::<f64>() / 12.).exp();
        let factors = factors.map(|f| f * scale);
        if factors.iter().any(|f| !f.is_finite() || *f <= 0.) {
            return Err(DatedSeasonalityError::InvalidFactors);
        }
        Ok(Self {
            base_month: cpi_month_start(seasonality_base_date)?,
            factors: factors.into(),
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
        let steps = checked_year(monthly_steps)?;
        let drift = steps.iter().sum::<f64>() / 12.;
        let mut logs = [0.; 12];
        for k in 1..12 {
            logs[k] = logs[k - 1] + (steps[k - 1] - drift);
        }
        Ok(Self {
            base_month: cpi_month_start(seasonality_base_date)?,
            factors: normalized_factors(logs.into())?,
            mode: SeasonalityMode::PriceLevel,
        })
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

    fn factor_index(&self, month: Date) -> usize {
        let diff = (i64::from(month.year()) - i64::from(self.base_month.year())) * 12
            + (i64::from(month.month()) - i64::from(self.base_month.month()));
        diff.rem_euclid(self.factors.len() as i64) as usize
    }

    /// Raw normalized factor $S(m)$ at the fixing month containing `date`.
    pub fn factor_at(&self, date: Date) -> Result<f64, DatedSeasonalityError> {
        Ok(self.factors[self.factor_index(cpi_month_start(date)?)])
    }

    /// QuantLib `MultiplicativePriceSeasonality::isConsistent` check at whole-year
    /// offsets from `curve_base_month`.
    pub fn is_consistent_with_zero_base(
        &self,
        curve_base_month: Date,
    ) -> Result<bool, DatedSeasonalityError> {
        let i = self.factor_index(cpi_month_start(curve_base_month)?);
        Ok(self.factors[i % 12..]
            .iter()
            .step_by(12)
            .all(|f| (f - self.factors[i]).abs() < 1e-5))
    }

    pub(crate) fn cpi_ratio(&self, base: Date, obs: Date) -> SeasonalRatio {
        SeasonalRatio(
            self.factors[self.factor_index(obs)],
            self.factors[self.factor_index(base)],
        )
    }

    fn yoy_ratio(&self, base: Date, obs: Date) -> Result<SeasonalRatio, DatedSeasonalityError> {
        let obs = cpi_month_start(obs)?;
        Ok(match self.mode {
            SeasonalityMode::PriceLevel => {
                let i = self.factor_index(obs);
                let n = self.factors.len();
                SeasonalRatio(self.factors[i], self.factors[(i + n - 12) % n])
            }
            SeasonalityMode::YoyRate => self.cpi_ratio(cpi_month_start(base)?, obs),
        })
    }

    /// Seasonal CPI level multiplier $S(m_{\text{obs}}) / S(m_{\text{base}})$, equal to `1.0`
    /// when `obs_date` is in `curve_base_month`.
    pub fn cpi_growth_ratio(
        &self,
        curve_base_month: Date,
        obs_date: Date,
    ) -> Result<f64, DatedSeasonalityError> {
        self.cpi_ratio(
            cpi_month_start(curve_base_month)?,
            cpi_month_start(obs_date)?,
        )
        .value()
    }

    /// Seasonal 1-year growth multiplier for YoY projections:
    /// - `PriceLevel`: $S(m_{\text{obs}}) / S(m_{\text{obs}} - 12\text{m})$ (QuantLib `correctYoYRate`)
    /// - `YoyRate`: $S(m_{\text{obs}}) / S(m_{\text{base}})$ (`1.0` at `curve_base_month`)
    pub fn yoy_growth_ratio(
        &self,
        curve_base_month: Date,
        obs_date: Date,
    ) -> Result<f64, DatedSeasonalityError> {
        self.yoy_ratio(curve_base_month, obs_date)?.value()
    }

    /// Adjust an annual zero rate using the supplied clock between month starts.
    /// The gross multiplier is `(S(obs) / S(base))^(1 / years)` and the
    /// factor ratio may exceed binary64 if the final rate is representable.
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
        self.cpi_ratio(base, obs).adjust(raw_rate, years)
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
        self.yoy_ratio(curve_base_month, obs_date)?
            .adjust(raw_rate, 1.)
    }
}
