//! Composable generic `YieldTermStructure<T>` adapters.
//!
//! All adapters preserve exact first- and second-order automatic differentiation (`f64`,
//! `Dual<N>`, `Dual2<N>`) with respect to both underlying curve pillars and adapter parameters.

use crate::{Compounding, InterestRate, YieldTermStructure};
use ql_ad::Real;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DayCounter, Frequency, Period, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum YieldAdapterError {
    #[error("implied reference date {implied} precedes base reference date {base}")]
    ReferenceDateBeforeBase { base: Date, implied: Date },
    #[error("curve reference date mismatch: expected {expected}, got {actual}")]
    ReferenceDateMismatch { expected: Date, actual: Date },
    #[error("base curve discount factor must be finite and strictly positive")]
    InvalidBaseDiscount,
    #[error("adapter rate, spread, or parameter must be finite")]
    NonFiniteInput,
    #[error("unsupported or invalid compounding convention for zero spread")]
    InvalidCompounding,
    #[error("spreaded periodic or simple compounding factor must remain strictly positive")]
    NonPositiveCompoundingBase,
    #[error("piecewise spread adapter requires at least one pillar")]
    EmptyPillars,
    #[error("pillar time/date and spread slices must have equal length")]
    LengthMismatch,
    #[error("pillar times must be finite and non-negative")]
    InvalidPillarTime,
    #[error("pillar times or dates must be strictly increasing")]
    NonIncreasingTimes,
    #[error("quanto correlation must be finite and within [-1, 1]")]
    InvalidCorrelation,
    #[error("volatility must be finite and non-negative")]
    NegativeVolatility,
    #[error("last liquid point (LLP) must be finite and strictly positive")]
    InvalidLastLiquidPoint,
    #[error("Smith-Wilson convergence speed alpha must be finite and strictly positive")]
    NonPositiveAlpha,
    #[error(transparent)]
    Time(#[from] TimeError),
}

impl<T: Real, C: YieldTermStructure<T> + ?Sized> YieldTermStructure<T> for Arc<C> {
    fn reference_date(&self) -> Date {
        (**self).reference_date()
    }
    fn discount_factor(&self, t: f64) -> T {
        (**self).discount_factor(t)
    }
    fn zero_rate(&self, t: f64) -> T {
        (**self).zero_rate(t)
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        (**self).instantaneous_forward(t)
    }
    fn integration_knots(&self) -> &[f64] {
        (**self).integration_knots()
    }
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> T {
        (**self).forward_rate(d1, d2, dc)
    }
}

impl<T: Real, C: YieldTermStructure<T> + ?Sized> YieldTermStructure<T> for Box<C> {
    fn reference_date(&self) -> Date {
        (**self).reference_date()
    }
    fn discount_factor(&self, t: f64) -> T {
        (**self).discount_factor(t)
    }
    fn zero_rate(&self, t: f64) -> T {
        (**self).zero_rate(t)
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        (**self).instantaneous_forward(t)
    }
    fn integration_knots(&self) -> &[f64] {
        (**self).integration_knots()
    }
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> T {
        (**self).forward_rate(d1, d2, dc)
    }
}

impl<T: Real, C: YieldTermStructure<T> + ?Sized> YieldTermStructure<T> for &C {
    fn reference_date(&self) -> Date {
        (**self).reference_date()
    }
    fn discount_factor(&self, t: f64) -> T {
        (**self).discount_factor(t)
    }
    fn zero_rate(&self, t: f64) -> T {
        (**self).zero_rate(t)
    }
    fn instantaneous_forward(&self, t: f64) -> T {
        (**self).instantaneous_forward(t)
    }
    fn integration_knots(&self) -> &[f64] {
        (**self).integration_knots()
    }
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> T {
        (**self).forward_rate(d1, d2, dc)
    }
}

#[inline]
fn effective_base_zero_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(base: &C, t: f64) -> T {
    if t.abs() < 1e-14 {
        base.instantaneous_forward(0.0)
    } else {
        base.zero_rate(t)
    }
}

fn merge_knots(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut knots: Vec<f64> = a
        .iter()
        .chain(b.iter())
        .copied()
        .filter(|t| t.is_finite() && *t > 0.0)
        .collect();
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|x, y| (*x - *y).abs() <= 1e-14);
    knots
}

fn validate_spread_compounding(compounding: Compounding) -> Result<(), YieldAdapterError> {
    match compounding {
        Compounding::Continuous | Compounding::Simple => Ok(()),
        Compounding::Compounded(freq)
            if !matches!(freq, Frequency::NoFrequency | Frequency::Once) =>
        {
            Ok(())
        }
        _ => Err(YieldAdapterError::InvalidCompounding),
    }
}

fn check_compounding_base<T: Real, C: YieldTermStructure<T>>(
    base: &C,
    t: f64,
    s: T,
    compounding: Compounding,
) -> Result<(), YieldAdapterError> {
    match compounding {
        Compounding::Continuous => Ok(()),
        Compounding::Compounded(freq) => {
            let f = freq.periods_per_year() as f64;
            let z_b = effective_base_zero_rate(base, t);
            let base_factor = (z_b / f).exp() + s / f;
            if !base_factor.all_lanes_finite() || base_factor.val() <= 0.0 {
                return Err(YieldAdapterError::NonPositiveCompoundingBase);
            }
            Ok(())
        }
        Compounding::Simple => {
            let df_b = if t == 0.0 {
                T::one()
            } else {
                base.discount_factor(t)
            };
            let denom = T::one() + s * t * df_b;
            if !denom.all_lanes_finite() || denom.val() <= 0.0 {
                return Err(YieldAdapterError::NonPositiveCompoundingBase);
            }
            Ok(())
        }
        _ => Err(YieldAdapterError::InvalidCompounding),
    }
}

fn spreaded_zero_rate<T: Real, C: YieldTermStructure<T>>(
    base: &C,
    t: f64,
    s: T,
    compounding: Compounding,
) -> T {
    let z_b = effective_base_zero_rate(base, t);
    match compounding {
        Compounding::Continuous => z_b + s,
        Compounding::Compounded(freq) => {
            let f = freq.periods_per_year() as f64;
            let ratio = (s / f) * (-z_b / f).exp();
            if ratio.val() <= -1.0 {
                T::from_f64(f64::NAN)
            } else if ratio.val() < -0.5 {
                ((z_b / f).exp() + s / f).ln() * f
            } else {
                z_b + ratio.ln_1p() * f
            }
        }
        Compounding::Simple => {
            if t.abs() < 1e-12 {
                z_b + s
            } else {
                let x = s * t * base.discount_factor(t);
                if x.val() <= -1.0 {
                    T::from_f64(f64::NAN)
                } else {
                    z_b + x.ln_1p() / t
                }
            }
        }
        _ => T::from_f64(f64::NAN),
    }
}

fn spreaded_discount_factor<T: Real, C: YieldTermStructure<T>>(
    base: &C,
    t: f64,
    s: T,
    compounding: Compounding,
) -> T {
    if t == 0.0 {
        return T::one();
    }
    match compounding {
        Compounding::Continuous => base.discount_factor(t) * (-s * t).exp(),
        Compounding::Compounded(_) => (-spreaded_zero_rate(base, t, s, compounding) * t).exp(),
        Compounding::Simple => {
            let df_b = base.discount_factor(t);
            let denom = T::one() + s * t * df_b;
            if denom.val() <= 0.0 {
                T::from_f64(f64::NAN)
            } else {
                df_b / denom
            }
        }
        _ => T::from_f64(f64::NAN),
    }
}

fn spreaded_instantaneous_forward<T: Real, C: YieldTermStructure<T>>(
    base: &C,
    t: f64,
    s: T,
    ds_dt: T,
    compounding: Compounding,
) -> T {
    let f_b = base.instantaneous_forward(t);
    match compounding {
        Compounding::Continuous => f_b + s + ds_dt * t,
        Compounding::Compounded(freq) => {
            let f = freq.periods_per_year() as f64;
            let z_b = effective_base_zero_rate(base, t);
            let z_new = spreaded_zero_rate(base, t, s, compounding);
            let exp_neg = (-z_b / f).exp();
            let denom = T::one() + (s / f) * exp_neg;
            if denom.val() <= 0.0 {
                T::from_f64(f64::NAN)
            } else {
                z_new + ((f_b - z_b) + ds_dt * t * exp_neg) / denom
            }
        }
        Compounding::Simple => {
            let df_b = if t == 0.0 {
                T::one()
            } else {
                base.discount_factor(t)
            };
            let denom = T::one() + s * t * df_b;
            if denom.val() <= 0.0 {
                T::from_f64(f64::NAN)
            } else {
                f_b + df_b * (s + ds_dt * t - s * f_b * t) / denom
            }
        }
        _ => T::from_f64(f64::NAN),
    }
}

// ============================================================================
// 1. ImpliedYieldCurve
// ============================================================================

/// Rolls a base [`YieldTermStructure`] forward to `new_reference_date` using
/// `D_implied(t) = D_base(t_ref + t) / D_base(t_ref)` (`ql/termstructures/yield/impliedtermstructure.hpp`).
#[derive(Clone, PartialEq)]
pub struct ImpliedYieldCurve<T: Real = f64, C = Arc<dyn YieldTermStructure<T>>> {
    base: C,
    new_reference_date: Date,
    t_ref: f64,
    ref_df: T,
    knots: Vec<f64>,
}

impl<T: Real, C> std::fmt::Debug for ImpliedYieldCurve<T, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImpliedYieldCurve")
            .field("new_reference_date", &self.new_reference_date)
            .field("t_ref", &self.t_ref)
            .field("ref_df", &self.ref_df)
            .finish()
    }
}

impl<T: Real, C: YieldTermStructure<T>> ImpliedYieldCurve<T, C> {
    pub fn try_new(
        base: C,
        new_reference_date: Date,
        day_counter: DayCounter,
    ) -> Result<Self, YieldAdapterError> {
        let base_ref = base.reference_date();
        if new_reference_date < base_ref {
            return Err(YieldAdapterError::ReferenceDateBeforeBase {
                base: base_ref,
                implied: new_reference_date,
            });
        }
        let t_ref = day_counter.year_fraction(base_ref, new_reference_date, None, None);
        if !t_ref.is_finite() || t_ref < 0.0 {
            return Err(YieldAdapterError::NonFiniteInput);
        }
        let ref_df = if t_ref == 0.0 {
            T::one()
        } else {
            base.discount_factor(t_ref)
        };
        if !ref_df.all_lanes_finite() || ref_df.val() <= 0.0 {
            return Err(YieldAdapterError::InvalidBaseDiscount);
        }
        let knots = base
            .integration_knots()
            .iter()
            .copied()
            .filter(|&k| k.is_finite() && k > t_ref)
            .map(|k| k - t_ref)
            .collect();
        Ok(Self {
            base,
            new_reference_date,
            t_ref,
            ref_df,
            knots,
        })
    }

    pub fn try_from_settlement(
        base: C,
        calendar: &BitsetCalendar,
        settlement_days: u32,
        day_counter: DayCounter,
    ) -> Result<Self, YieldAdapterError> {
        let lag = i32::try_from(settlement_days).map_err(|_| TimeError::OutOfRange)?;
        let new_ref = calendar.try_advance(
            base.reference_date(),
            Period::Days(lag),
            Bdc::Following,
            false,
        )?;
        Self::try_new(base, new_ref, day_counter)
    }

    pub fn base(&self) -> &C {
        &self.base
    }

    pub fn shift_time(&self) -> f64 {
        self.t_ref
    }

    pub fn reference_discount_factor(&self) -> T {
        self.ref_df
    }
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for ImpliedYieldCurve<T, C> {
    fn reference_date(&self) -> Date {
        self.new_reference_date
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t == 0.0 {
            return T::one();
        }
        self.base.discount_factor(self.t_ref + t) / self.ref_df
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.abs() < 1e-14 {
            return self.base.instantaneous_forward(self.t_ref);
        }
        let d0 = self.ref_df;
        let d1 = self.base.discount_factor(self.t_ref + t);
        let log_growth = if (d0.val() - d1.val()).abs() <= 0.5 * d1.val().abs() {
            ((d0 - d1) / d1).ln_1p()
        } else {
            (d0 / d1).ln()
        };
        log_growth / t
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        self.base.instantaneous_forward(self.t_ref + t)
    }

    fn integration_knots(&self) -> &[f64] {
        &self.knots
    }
}

// ============================================================================
// 2. ZeroSpreadedCurve
// ============================================================================

/// Adds a constant zero-yield spread under continuous, periodic, or simple compounding
/// (`ql/termstructures/yield/zerospreadedtermstructure.hpp`).
#[derive(Clone, PartialEq)]
pub struct ZeroSpreadedCurve<T: Real = f64, C = Arc<dyn YieldTermStructure<T>>> {
    base: C,
    spread: T,
    compounding: Compounding,
}

impl<T: Real, C> std::fmt::Debug for ZeroSpreadedCurve<T, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeroSpreadedCurve")
            .field("spread", &self.spread)
            .field("compounding", &self.compounding)
            .finish()
    }
}

impl<T: Real, C: YieldTermStructure<T>> ZeroSpreadedCurve<T, C> {
    pub fn try_new(
        base: C,
        spread: T,
        compounding: Compounding,
    ) -> Result<Self, YieldAdapterError> {
        if !spread.all_lanes_finite() {
            return Err(YieldAdapterError::NonFiniteInput);
        }
        validate_spread_compounding(compounding)?;
        check_compounding_base(&base, 0.0, spread, compounding)?;
        for &knot in base.integration_knots() {
            if knot.is_finite() && knot >= 0.0 {
                check_compounding_base(&base, knot, spread, compounding)?;
            }
        }
        Ok(Self {
            base,
            spread,
            compounding,
        })
    }

    pub fn try_continuous(base: C, spread: T) -> Result<Self, YieldAdapterError> {
        Self::try_new(base, spread, Compounding::Continuous)
    }

    pub fn try_from_interest_rate(
        base: C,
        spread: InterestRate<T>,
    ) -> Result<Self, YieldAdapterError> {
        Self::try_new(base, spread.rate(), spread.compounding())
    }

    pub fn base(&self) -> &C {
        &self.base
    }

    pub fn spread(&self) -> T {
        self.spread
    }

    pub fn compounding(&self) -> Compounding {
        self.compounding
    }
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for ZeroSpreadedCurve<T, C> {
    fn reference_date(&self) -> Date {
        self.base.reference_date()
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        spreaded_discount_factor(&self.base, t, self.spread, self.compounding)
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        spreaded_zero_rate(&self.base, t, self.spread, self.compounding)
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        spreaded_instantaneous_forward(&self.base, t, self.spread, T::zero(), self.compounding)
    }

    fn integration_knots(&self) -> &[f64] {
        self.base.integration_knots()
    }
}

// ============================================================================
// 3. PiecewiseZeroSpreadedCurve
// ============================================================================

/// Extrapolation behavior outside the first and last spread pillars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpreadExtrapolation {
    /// Clamp to the first spread on the left and the last spread on the right (QuantLib default).
    #[default]
    Flat,
    /// Extend the boundary segment slope linearly (flat when only one pillar is supplied).
    Linear,
}

/// Adds linearly interpolated zero-yield spreads `(t_i, s_i)` onto a base curve
/// (`ql/termstructures/yield/piecewisezerospreadedtermstructure.hpp`).
#[derive(Clone, PartialEq)]
pub struct PiecewiseZeroSpreadedCurve<T: Real = f64, C = Arc<dyn YieldTermStructure<T>>> {
    base: C,
    times: Vec<f64>,
    spreads: Vec<T>,
    compounding: Compounding,
    extrapolation: SpreadExtrapolation,
    knots: Vec<f64>,
}

impl<T: Real, C> std::fmt::Debug for PiecewiseZeroSpreadedCurve<T, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseZeroSpreadedCurve")
            .field("times", &self.times)
            .field("spreads", &self.spreads)
            .field("compounding", &self.compounding)
            .field("extrapolation", &self.extrapolation)
            .finish()
    }
}

impl<T: Real, C: YieldTermStructure<T>> PiecewiseZeroSpreadedCurve<T, C> {
    pub fn try_new(
        base: C,
        times: Vec<f64>,
        spreads: Vec<T>,
        compounding: Compounding,
        extrapolation: SpreadExtrapolation,
    ) -> Result<Self, YieldAdapterError> {
        if times.len() != spreads.len() {
            return Err(YieldAdapterError::LengthMismatch);
        }
        if times.is_empty() {
            return Err(YieldAdapterError::EmptyPillars);
        }
        if times.iter().any(|t| !t.is_finite() || *t < 0.0) {
            return Err(YieldAdapterError::InvalidPillarTime);
        }
        if times.windows(2).any(|w| w[1] <= w[0]) {
            return Err(YieldAdapterError::NonIncreasingTimes);
        }
        if spreads.iter().any(|s| !s.all_lanes_finite()) {
            return Err(YieldAdapterError::NonFiniteInput);
        }
        validate_spread_compounding(compounding)?;
        for (&t_i, &s_i) in times.iter().zip(spreads.iter()) {
            check_compounding_base(&base, t_i, s_i, compounding)?;
        }
        let knots = merge_knots(base.integration_knots(), &times);
        Ok(Self {
            base,
            times,
            spreads,
            compounding,
            extrapolation,
            knots,
        })
    }

    pub fn try_continuous(
        base: C,
        times: Vec<f64>,
        spreads: Vec<T>,
        flat_extrapolation: bool,
    ) -> Result<Self, YieldAdapterError> {
        let extrapolation = if flat_extrapolation {
            SpreadExtrapolation::Flat
        } else {
            SpreadExtrapolation::Linear
        };
        Self::try_new(base, times, spreads, Compounding::Continuous, extrapolation)
    }

    pub fn try_from_dates(
        base: C,
        dates: &[Date],
        spreads: Vec<T>,
        day_counter: &DayCounter,
        compounding: Compounding,
        extrapolation: SpreadExtrapolation,
    ) -> Result<Self, YieldAdapterError> {
        if dates.len() != spreads.len() {
            return Err(YieldAdapterError::LengthMismatch);
        }
        if dates.is_empty() {
            return Err(YieldAdapterError::EmptyPillars);
        }
        let ref_date = base.reference_date();
        if dates[0] < ref_date {
            return Err(YieldAdapterError::InvalidPillarTime);
        }
        if dates.windows(2).any(|w| w[1] <= w[0]) {
            return Err(YieldAdapterError::NonIncreasingTimes);
        }
        let times: Vec<f64> = dates
            .iter()
            .map(|&d| day_counter.year_fraction(ref_date, d, None, None))
            .collect();
        Self::try_new(base, times, spreads, compounding, extrapolation)
    }

    pub fn base(&self) -> &C {
        &self.base
    }

    pub fn times(&self) -> &[f64] {
        &self.times
    }

    pub fn spreads(&self) -> &[T] {
        &self.spreads
    }

    pub fn compounding(&self) -> Compounding {
        self.compounding
    }

    pub fn extrapolation(&self) -> SpreadExtrapolation {
        self.extrapolation
    }

    pub fn spread_at(&self, t: f64) -> T {
        self.spread_and_slope(t).0
    }

    fn spread_and_slope(&self, t: f64) -> (T, T) {
        let n = self.times.len();
        if n == 1 {
            return (self.spreads[0], T::zero());
        }
        if t <= self.times[0] {
            return match self.extrapolation {
                SpreadExtrapolation::Flat => (self.spreads[0], T::zero()),
                SpreadExtrapolation::Linear => {
                    let h = self.times[1] - self.times[0];
                    let slope = (self.spreads[1] - self.spreads[0]) / h;
                    (self.spreads[0] + slope * (t - self.times[0]), slope)
                }
            };
        }
        if t >= self.times[n - 1] {
            return match self.extrapolation {
                SpreadExtrapolation::Flat => (self.spreads[n - 1], T::zero()),
                SpreadExtrapolation::Linear => {
                    let h = self.times[n - 1] - self.times[n - 2];
                    let slope = (self.spreads[n - 1] - self.spreads[n - 2]) / h;
                    (self.spreads[n - 1] + slope * (t - self.times[n - 1]), slope)
                }
            };
        }
        let i = self.times.partition_point(|&x| x <= t).saturating_sub(1);
        let h = self.times[i + 1] - self.times[i];
        let slope = (self.spreads[i + 1] - self.spreads[i]) / h;
        (self.spreads[i] + slope * (t - self.times[i]), slope)
    }
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for PiecewiseZeroSpreadedCurve<T, C> {
    fn reference_date(&self) -> Date {
        self.base.reference_date()
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let (s, _) = self.spread_and_slope(t);
        spreaded_discount_factor(&self.base, t, s, self.compounding)
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let (s, _) = self.spread_and_slope(t);
        spreaded_zero_rate(&self.base, t, s, self.compounding)
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let (s, ds_dt) = self.spread_and_slope(t);
        spreaded_instantaneous_forward(&self.base, t, s, ds_dt, self.compounding)
    }

    fn integration_knots(&self) -> &[f64] {
        &self.knots
    }
}

// ============================================================================
// 4. ForwardSpreadedCurve
// ============================================================================

/// Interpolation convention for piecewise instantaneous forward spreads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ForwardSpreadInterpolation {
    /// Constant `s_0` on `[0, t_0]`, `s_i` on `(t_{i-1}, t_i]`, and `s_{n-1}` beyond `t_{n-1}`.
    #[default]
    BackwardFlat,
    /// Constant `s_0` on `[0, t_1)`, `s_i` on `[t_i, t_{i+1})`, and `s_{n-1}` from `t_{n-1}` onward.
    ForwardFlat,
    /// Flat `s_0` on `[0, t_0]`, linear on `[t_i, t_{i+1}]`, and flat `s_{n-1}` beyond `t_{n-1}`.
    Linear,
}

/// Adds an instantaneous constant or piecewise forward spread `s(u)` to a base curve via
/// `D(t) = D_base(t) * exp(-int_0^t s(u) du)`
/// (`ql/termstructures/yield/forwardspreadedtermstructure.hpp`,
/// `ql/termstructures/yield/piecewiseforwardspreadedtermstructure.hpp`).
#[derive(Clone, PartialEq)]
pub struct ForwardSpreadedCurve<T: Real = f64, C = Arc<dyn YieldTermStructure<T>>> {
    base: C,
    times: Vec<f64>,
    spreads: Vec<T>,
    interpolation: ForwardSpreadInterpolation,
    knots: Vec<f64>,
}

impl<T: Real, C> std::fmt::Debug for ForwardSpreadedCurve<T, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForwardSpreadedCurve")
            .field("times", &self.times)
            .field("spreads", &self.spreads)
            .field("interpolation", &self.interpolation)
            .finish()
    }
}

impl<T: Real, C: YieldTermStructure<T>> ForwardSpreadedCurve<T, C> {
    /// Constant instantaneous forward spread `s` across all maturities (`ForwardSpreadedTermStructure`).
    pub fn try_new(base: C, spread: T) -> Result<Self, YieldAdapterError> {
        if !spread.all_lanes_finite() {
            return Err(YieldAdapterError::NonFiniteInput);
        }
        let knots = base.integration_knots().to_vec();
        Ok(Self {
            base,
            times: Vec::new(),
            spreads: vec![spread],
            interpolation: ForwardSpreadInterpolation::BackwardFlat,
            knots,
        })
    }

    /// Piecewise-constant instantaneous forward spreads `{(t_i, s_i)}` (`BackwardFlat`).
    pub fn try_piecewise_constant(
        base: C,
        times: Vec<f64>,
        spreads: Vec<T>,
    ) -> Result<Self, YieldAdapterError> {
        Self::try_piecewise(
            base,
            times,
            spreads,
            ForwardSpreadInterpolation::BackwardFlat,
        )
    }

    /// Piecewise instantaneous forward spreads `{(t_i, s_i)}` with chosen interpolation rule.
    pub fn try_piecewise(
        base: C,
        times: Vec<f64>,
        spreads: Vec<T>,
        interpolation: ForwardSpreadInterpolation,
    ) -> Result<Self, YieldAdapterError> {
        if times.len() != spreads.len() {
            return Err(YieldAdapterError::LengthMismatch);
        }
        if times.is_empty() {
            return Err(YieldAdapterError::EmptyPillars);
        }
        if times.iter().any(|t| !t.is_finite() || *t < 0.0) {
            return Err(YieldAdapterError::InvalidPillarTime);
        }
        if times.windows(2).any(|w| w[1] <= w[0]) {
            return Err(YieldAdapterError::NonIncreasingTimes);
        }
        if spreads.iter().any(|s| !s.all_lanes_finite()) {
            return Err(YieldAdapterError::NonFiniteInput);
        }
        let knots = merge_knots(base.integration_knots(), &times);
        Ok(Self {
            base,
            times,
            spreads,
            interpolation,
            knots,
        })
    }

    pub fn try_piecewise_from_dates(
        base: C,
        dates: &[Date],
        spreads: Vec<T>,
        day_counter: &DayCounter,
        interpolation: ForwardSpreadInterpolation,
    ) -> Result<Self, YieldAdapterError> {
        if dates.len() != spreads.len() {
            return Err(YieldAdapterError::LengthMismatch);
        }
        if dates.is_empty() {
            return Err(YieldAdapterError::EmptyPillars);
        }
        let ref_date = base.reference_date();
        if dates[0] < ref_date {
            return Err(YieldAdapterError::InvalidPillarTime);
        }
        if dates.windows(2).any(|w| w[1] <= w[0]) {
            return Err(YieldAdapterError::NonIncreasingTimes);
        }
        let times: Vec<f64> = dates
            .iter()
            .map(|&d| day_counter.year_fraction(ref_date, d, None, None))
            .collect();
        Self::try_piecewise(base, times, spreads, interpolation)
    }

    pub fn base(&self) -> &C {
        &self.base
    }

    pub fn times(&self) -> &[f64] {
        &self.times
    }

    pub fn spreads(&self) -> &[T] {
        &self.spreads
    }

    pub fn interpolation(&self) -> ForwardSpreadInterpolation {
        self.interpolation
    }

    /// Instantaneous forward spread `s(t)` at time `t`.
    pub fn forward_spread(&self, t: f64) -> T {
        let n = self.times.len();
        if n <= 1 {
            return self.spreads[0];
        }
        if t <= self.times[0] {
            return self.spreads[0];
        }
        if t >= self.times[n - 1] {
            return self.spreads[n - 1];
        }
        match self.interpolation {
            ForwardSpreadInterpolation::BackwardFlat => {
                let idx = self.times.partition_point(|&x| x < t);
                self.spreads[idx.min(n - 1)]
            }
            ForwardSpreadInterpolation::ForwardFlat => {
                let idx = self.times.partition_point(|&x| x <= t).saturating_sub(1);
                self.spreads[idx]
            }
            ForwardSpreadInterpolation::Linear => {
                let idx = self.times.partition_point(|&x| x <= t).saturating_sub(1);
                let h = self.times[idx + 1] - self.times[idx];
                self.spreads[idx]
                    + (self.spreads[idx + 1] - self.spreads[idx]) * ((t - self.times[idx]) / h)
            }
        }
    }

    /// Exact integral `int_0^t s(u) du` preserving AD tangents and Hessians.
    pub fn integrated_spread(&self, t: f64) -> T {
        if t == 0.0 {
            return T::zero();
        }
        let n = self.times.len();
        if n <= 1 || t < 0.0 {
            return self.spreads[0] * t;
        }
        match self.interpolation {
            ForwardSpreadInterpolation::BackwardFlat => {
                let mut acc = T::zero();
                let mut prev = 0.0;
                for (&knot, &s_i) in self.times.iter().zip(self.spreads.iter()) {
                    let end = t.min(knot);
                    if end > prev {
                        acc += s_i * (end - prev);
                    }
                    if t <= knot {
                        return acc;
                    }
                    prev = knot;
                }
                if t > prev {
                    acc += self.spreads[n - 1] * (t - prev);
                }
                acc
            }
            ForwardSpreadInterpolation::ForwardFlat => {
                let mut acc = self.spreads[0] * t.min(self.times[1]);
                if t <= self.times[1] {
                    return acc;
                }
                for i in 1..n - 1 {
                    let end = t.min(self.times[i + 1]);
                    if end > self.times[i] {
                        acc += self.spreads[i] * (end - self.times[i]);
                    }
                    if t <= self.times[i + 1] {
                        return acc;
                    }
                }
                if t > self.times[n - 1] {
                    acc += self.spreads[n - 1] * (t - self.times[n - 1]);
                }
                acc
            }
            ForwardSpreadInterpolation::Linear => {
                let mut acc = self.spreads[0] * t.min(self.times[0]);
                if t <= self.times[0] {
                    return acc;
                }
                for i in 0..n - 1 {
                    let t0 = self.times[i];
                    let t1 = self.times[i + 1];
                    let dt = t.min(t1) - t0;
                    if dt > 0.0 {
                        let slope = (self.spreads[i + 1] - self.spreads[i]) / (t1 - t0);
                        acc += (self.spreads[i] + slope * (0.5 * dt)) * dt;
                    }
                    if t <= t1 {
                        return acc;
                    }
                }
                if t > self.times[n - 1] {
                    acc += self.spreads[n - 1] * (t - self.times[n - 1]);
                }
                acc
            }
        }
    }
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for ForwardSpreadedCurve<T, C> {
    fn reference_date(&self) -> Date {
        self.base.reference_date()
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t == 0.0 {
            return T::one();
        }
        self.base.discount_factor(t) * (-self.integrated_spread(t)).exp()
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.abs() < 1e-14 {
            return effective_base_zero_rate(&self.base, 0.0) + self.spreads[0];
        }
        effective_base_zero_rate(&self.base, t) + self.integrated_spread(t) / t
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        self.base.instantaneous_forward(t) + self.forward_spread(t)
    }

    fn integration_knots(&self) -> &[f64] {
        &self.knots
    }
}

// ============================================================================
// 5. QuantoYieldCurve
// ============================================================================

/// Quanto-adjusted dividend / foreign yield term structure
/// (`ql/termstructures/yield/quantotermstructure.hpp`).
///
/// - [`QuantoYieldCurve::try_new`] applies the pure quanto covariance shift
///   `r_q(t) = r_div(t) + rho * sigma_s * sigma_fx`.
/// - [`QuantoYieldCurve::try_with_rates`] implements QuantLib's full three-curve
///   effective dividend yield `r_q(t) = r_div(t) + r_dom(t) - r_for(t) + rho * sigma_s * sigma_fx`.
#[derive(Clone, PartialEq)]
pub struct QuantoYieldCurve<
    T: Real = f64,
    CDiv = Arc<dyn YieldTermStructure<T>>,
    CRf = CDiv,
    CFor = CDiv,
> {
    dividend: CDiv,
    rate_diff: Option<(CRf, CFor)>,
    rho: T,
    sigma_s: T,
    sigma_fx: T,
    knots: Vec<f64>,
}

impl<T: Real, CDiv, CRf, CFor> std::fmt::Debug for QuantoYieldCurve<T, CDiv, CRf, CFor> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuantoYieldCurve")
            .field("has_rate_diff", &self.rate_diff.is_some())
            .field("rho", &self.rho)
            .field("sigma_s", &self.sigma_s)
            .field("sigma_fx", &self.sigma_fx)
            .finish()
    }
}

fn validate_quanto_params<T: Real>(
    rho: T,
    sigma_s: T,
    sigma_fx: T,
) -> Result<(), YieldAdapterError> {
    if !rho.all_lanes_finite() || !(-1.0..=1.0).contains(&rho.val()) {
        return Err(YieldAdapterError::InvalidCorrelation);
    }
    if !sigma_s.all_lanes_finite() || sigma_s.val() < 0.0 {
        return Err(YieldAdapterError::NegativeVolatility);
    }
    if !sigma_fx.all_lanes_finite() || sigma_fx.val() < 0.0 {
        return Err(YieldAdapterError::NegativeVolatility);
    }
    Ok(())
}

impl<T: Real, C: YieldTermStructure<T>> QuantoYieldCurve<T, C, C, C> {
    /// Adjusts `dividend` by the quanto covariance term `r_q(t) = r_div(t) + rho * sigma_s * sigma_fx`.
    pub fn try_new(
        dividend: C,
        rho: T,
        sigma_s: T,
        sigma_fx: T,
    ) -> Result<Self, YieldAdapterError> {
        validate_quanto_params(rho, sigma_s, sigma_fx)?;
        let knots = dividend.integration_knots().to_vec();
        Ok(Self {
            dividend,
            rate_diff: None,
            rho,
            sigma_s,
            sigma_fx,
            knots,
        })
    }
}

impl<T, CDiv, CRf, CFor> QuantoYieldCurve<T, CDiv, CRf, CFor>
where
    T: Real,
    CDiv: YieldTermStructure<T>,
    CRf: YieldTermStructure<T>,
    CFor: YieldTermStructure<T>,
{
    /// Full QuantLib `QuantoTermStructure`:
    /// `r_q(t) = r_div(t) + r_dom(t) - r_for(t) + rho * sigma_s * sigma_fx`.
    pub fn try_with_rates(
        dividend: CDiv,
        domestic_risk_free: CRf,
        foreign_risk_free: CFor,
        rho: T,
        sigma_s: T,
        sigma_fx: T,
    ) -> Result<Self, YieldAdapterError> {
        validate_quanto_params(rho, sigma_s, sigma_fx)?;
        let ref_date = dividend.reference_date();
        if domestic_risk_free.reference_date() != ref_date {
            return Err(YieldAdapterError::ReferenceDateMismatch {
                expected: ref_date,
                actual: domestic_risk_free.reference_date(),
            });
        }
        if foreign_risk_free.reference_date() != ref_date {
            return Err(YieldAdapterError::ReferenceDateMismatch {
                expected: ref_date,
                actual: foreign_risk_free.reference_date(),
            });
        }
        let merged = merge_knots(
            dividend.integration_knots(),
            domestic_risk_free.integration_knots(),
        );
        let knots = merge_knots(&merged, foreign_risk_free.integration_knots());
        Ok(Self {
            dividend,
            rate_diff: Some((domestic_risk_free, foreign_risk_free)),
            rho,
            sigma_s,
            sigma_fx,
            knots,
        })
    }

    pub fn dividend_curve(&self) -> &CDiv {
        &self.dividend
    }

    pub fn correlation(&self) -> T {
        self.rho
    }

    pub fn asset_vol(&self) -> T {
        self.sigma_s
    }

    pub fn fx_vol(&self) -> T {
        self.sigma_fx
    }

    /// Constant continuous quanto adjustment `rho * sigma_s * sigma_fx`.
    pub fn quanto_adjustment(&self) -> T {
        self.rho * self.sigma_s * self.sigma_fx
    }
}

impl<T, CDiv, CRf, CFor> YieldTermStructure<T> for QuantoYieldCurve<T, CDiv, CRf, CFor>
where
    T: Real,
    CDiv: YieldTermStructure<T>,
    CRf: YieldTermStructure<T>,
    CFor: YieldTermStructure<T>,
{
    fn reference_date(&self) -> Date {
        self.dividend.reference_date()
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t == 0.0 {
            return T::one();
        }
        let base_df = match &self.rate_diff {
            None => self.dividend.discount_factor(t),
            Some((dom, foreign)) => {
                self.dividend.discount_factor(t) * dom.discount_factor(t)
                    / foreign.discount_factor(t)
            }
        };
        base_df * (-self.quanto_adjustment() * t).exp()
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let base_z = match &self.rate_diff {
            None => effective_base_zero_rate(&self.dividend, t),
            Some((dom, foreign)) => {
                effective_base_zero_rate(&self.dividend, t) + effective_base_zero_rate(dom, t)
                    - effective_base_zero_rate(foreign, t)
            }
        };
        base_z + self.quanto_adjustment()
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let base_f = match &self.rate_diff {
            None => self.dividend.instantaneous_forward(t),
            Some((dom, foreign)) => {
                self.dividend.instantaneous_forward(t) + dom.instantaneous_forward(t)
                    - foreign.instantaneous_forward(t)
            }
        };
        base_f + self.quanto_adjustment()
    }

    fn integration_knots(&self) -> &[f64] {
        &self.knots
    }
}

// ============================================================================
// 6. UltimateForwardCurve
// ============================================================================

/// Cancellation-safe `B(x) = (1 - exp(-x)) / x` with smooth `Dual2` derivatives near `x = 0`.
#[inline]
fn smith_wilson_b<T: Real>(x: T) -> T {
    if x.val().abs() < 1e-4 {
        T::one()
            - x * (T::from_f64(0.5)
                - x * (T::from_f64(1.0 / 6.0)
                    - x * (T::from_f64(1.0 / 24.0)
                        - x * (T::from_f64(1.0 / 120.0) - x * T::from_f64(1.0 / 720.0)))))
    } else {
        (-(-x).exp_m1()) / x
    }
}

/// Smith–Wilson / EIOPA / DNB Ultimate Forward Rate term structure
/// (`ql/termstructures/yield/ultimateforwardtermstructure.hpp`).
///
/// Beyond the Last Liquid Point (`llp > 0`), the instantaneous forward rate converges
/// exponentially toward the continuously compounded Ultimate Forward Rate (`ufr`) at speed
/// `alpha > 0`:
/// `f(t) = ufr + (llfr - ufr) * exp(-alpha * (t - llp))`,
/// yielding integrated zero rate
/// `z(t) = (llp * z_base(llp) + (t - llp) * [ufr + (llfr - ufr) * B(alpha * (t - llp))]) / t`.
#[derive(Clone, PartialEq)]
pub struct UltimateForwardCurve<T: Real = f64, C = Arc<dyn YieldTermStructure<T>>> {
    base: C,
    llp: f64,
    llfr: Option<T>,
    ufr: T,
    alpha: T,
    knots: Vec<f64>,
}

impl<T: Real, C> std::fmt::Debug for UltimateForwardCurve<T, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UltimateForwardCurve")
            .field("llp", &self.llp)
            .field("llfr", &self.llfr)
            .field("ufr", &self.ufr)
            .field("alpha", &self.alpha)
            .finish()
    }
}

impl<T: Real, C: YieldTermStructure<T>> UltimateForwardCurve<T, C> {
    /// Smooth `C^1` extrapolation: sets `llfr = base.instantaneous_forward(llp)` so both
    /// discount factor and instantaneous forward rate are continuous across `llp`.
    pub fn try_new(base: C, llp: f64, ufr: T, alpha: T) -> Result<Self, YieldAdapterError> {
        Self::build(base, llp, None, ufr, alpha)
    }

    /// Explicit `llfr` constructor matching `QuantLib::UltimateForwardTermStructure`
    /// (e.g., DNB FTK weighted forward average at the First Smoothing Point).
    pub fn try_with_llfr(
        base: C,
        llp: f64,
        llfr: T,
        ufr: T,
        alpha: T,
    ) -> Result<Self, YieldAdapterError> {
        if !llfr.all_lanes_finite() {
            return Err(YieldAdapterError::NonFiniteInput);
        }
        Self::build(base, llp, Some(llfr), ufr, alpha)
    }

    /// Period-based cut-off constructor matching QuantLib's `firstSmoothingPoint` signature.
    pub fn try_from_period(
        base: C,
        first_smoothing_point: Period,
        llfr: Option<T>,
        ufr: T,
        alpha: T,
        day_counter: &DayCounter,
    ) -> Result<Self, YieldAdapterError> {
        let positive_period = match first_smoothing_point {
            Period::Days(n) | Period::Weeks(n) | Period::Months(n) | Period::Years(n) => n > 0,
            Period::Frequency(n, f) => {
                n > 0 && !matches!(f, Frequency::NoFrequency | Frequency::Once)
            }
        };
        if !positive_period {
            return Err(YieldAdapterError::InvalidLastLiquidPoint);
        }
        if let Some(l) = llfr
            && !l.all_lanes_finite()
        {
            return Err(YieldAdapterError::NonFiniteInput);
        }
        let ref_date = base.reference_date();
        let cutoff_date = ref_date.add_period(first_smoothing_point, false);
        if cutoff_date <= ref_date {
            return Err(YieldAdapterError::InvalidLastLiquidPoint);
        }
        let llp = day_counter.year_fraction(ref_date, cutoff_date, None, None);
        Self::build(base, llp, llfr, ufr, alpha)
    }

    fn build(
        base: C,
        llp: f64,
        llfr: Option<T>,
        ufr: T,
        alpha: T,
    ) -> Result<Self, YieldAdapterError> {
        if !llp.is_finite() || llp <= 0.0 {
            return Err(YieldAdapterError::InvalidLastLiquidPoint);
        }
        if !ufr.all_lanes_finite() {
            return Err(YieldAdapterError::NonFiniteInput);
        }
        if !alpha.all_lanes_finite() || alpha.val() <= 0.0 {
            return Err(YieldAdapterError::NonPositiveAlpha);
        }
        let df_llp = base.discount_factor(llp);
        if !df_llp.all_lanes_finite() || df_llp.val() <= 0.0 {
            return Err(YieldAdapterError::InvalidBaseDiscount);
        }
        if !base.zero_rate(llp).all_lanes_finite()
            || (llfr.is_none() && !base.instantaneous_forward(llp).all_lanes_finite())
        {
            return Err(YieldAdapterError::NonFiniteInput);
        }
        let clipped: Vec<f64> = base
            .integration_knots()
            .iter()
            .copied()
            .filter(|&k| k.is_finite() && k > 0.0 && k < llp)
            .collect();
        let knots = merge_knots(&clipped, &[llp]);
        Ok(Self {
            base,
            llp,
            llfr,
            ufr,
            alpha,
            knots,
        })
    }

    pub fn base(&self) -> &C {
        &self.base
    }

    pub fn llp(&self) -> f64 {
        self.llp
    }

    pub fn ufr(&self) -> T {
        self.ufr
    }

    pub fn alpha(&self) -> T {
        self.alpha
    }

    pub fn llfr(&self) -> T {
        self.llfr
            .unwrap_or_else(|| self.base.instantaneous_forward(self.llp))
    }

    #[inline]
    fn extrapolated_average_forward(&self, delta_t: f64) -> T {
        let llfr = self.llfr();
        let beta = smith_wilson_b(self.alpha * delta_t);
        self.ufr + (llfr - self.ufr) * beta
    }
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for UltimateForwardCurve<T, C> {
    fn reference_date(&self) -> Date {
        self.base.reference_date()
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= self.llp {
            return self.base.discount_factor(t);
        }
        let delta_t = t - self.llp;
        let avg_fwd = self.extrapolated_average_forward(delta_t);
        self.base.discount_factor(self.llp) * (-avg_fwd * delta_t).exp()
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= self.llp {
            return self.base.zero_rate(t);
        }
        let delta_t = t - self.llp;
        let base_z = self.base.zero_rate(self.llp);
        let avg_fwd = self.extrapolated_average_forward(delta_t);
        (base_z * self.llp + avg_fwd * delta_t) / t
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t < self.llp {
            return self.base.instantaneous_forward(t);
        }
        let delta_t = t - self.llp;
        let llfr = self.llfr();
        self.ufr + (llfr - self.ufr) * (-self.alpha * delta_t).exp()
    }

    fn integration_knots(&self) -> &[f64] {
        &self.knots
    }
}
