//! Composable generic `YieldTermStructure<T>` adapters.
//!
//! All adapters preserve exact first- and second-order automatic differentiation (`f64`,
//! `Dual<N>`, `Dual2<N>`) with respect to both underlying curve pillars and adapter parameters.

use crate::{
    BootstrapError, CalibrationHelper, Compounding, InterestRate, IrsSwapInstrument,
    SingleCurveHelper, YieldTermStructure,
};
use nalgebra::{DMatrix, DVector, LU};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope, TapeVar};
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

macro_rules! impl_forwarding_yield_term_structure {
    ($c:ident; $($ty:ty),+ $(,)?) => {
        $(
            impl<T: Real, $c: YieldTermStructure<T> + ?Sized> YieldTermStructure<T> for $ty {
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
        )+
    };
}

impl_forwarding_yield_term_structure!(C; Arc<C>, Box<C>, &C);

macro_rules! impl_adapter_debug {
    ($name:ident : $($field:ident),+ $(,)?) => {
        impl<T: Real, C> std::fmt::Debug for $name<T, C> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name))
                    $(.field(stringify!($field), &self.$field))+
                    .finish()
            }
        }
    };
}

macro_rules! impl_yield_adapter_yts {
    (
        $ty:ident,
        ref_date: |$s_ref:ident| $ref_date:expr,
        knots: |$s_k:ident| $knots:expr,
        df: |$s_df:ident, $t_df:ident| $df:expr,
        zero: |$s_z:ident, $t_z:ident| $zero:expr,
        fwd: |$s_f:ident, $t_f:ident| $fwd:expr $(,)?
    ) => {
        impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for $ty<T, C> {
            fn reference_date(&self) -> Date {
                let $s_ref = self;
                $ref_date
            }
            fn discount_factor(&self, t: f64) -> T {
                if t.is_nan() {
                    return T::from_f64(f64::NAN);
                }
                let ($s_df, $t_df) = (self, t);
                $df
            }
            fn zero_rate(&self, t: f64) -> T {
                if t.is_nan() {
                    return T::from_f64(f64::NAN);
                }
                let ($s_z, $t_z) = (self, t);
                $zero
            }
            fn instantaneous_forward(&self, t: f64) -> T {
                if t.is_nan() {
                    return T::from_f64(f64::NAN);
                }
                let ($s_f, $t_f) = (self, t);
                $fwd
            }
            fn integration_knots(&self) -> &[f64] {
                let $s_k = self;
                $knots
            }
        }
    };
}

fn validate_spread_pillars<T: Real>(times: &[f64], spreads: &[T]) -> Result<(), YieldAdapterError> {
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
    Ok(())
}

fn validate_spread_pillar_dates<T: Real>(
    ref_date: Date,
    dates: &[Date],
    spreads: &[T],
    day_counter: &DayCounter,
) -> Result<Vec<f64>, YieldAdapterError> {
    if dates.len() != spreads.len() {
        return Err(YieldAdapterError::LengthMismatch);
    }
    if dates.is_empty() {
        return Err(YieldAdapterError::EmptyPillars);
    }
    if dates[0] < ref_date {
        return Err(YieldAdapterError::InvalidPillarTime);
    }
    if dates.windows(2).any(|w| w[1] <= w[0]) {
        return Err(YieldAdapterError::NonIncreasingTimes);
    }
    Ok(dates
        .iter()
        .map(|&d| day_counter.year_fraction(ref_date, d, None, None))
        .collect())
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

impl_adapter_debug!(ImpliedYieldCurve: new_reference_date, t_ref, ref_df);

impl<T: Real, C: YieldTermStructure<T>> ImpliedYieldCurve<T, C> {
    pub fn try_new(
        base: C,
        new_reference_date: Date,
        day_counter: DayCounter,
    ) -> Result<Self, YieldAdapterError> {
        TapeScope::rollback_on_err(|| {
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
        })
    }

    pub fn try_from_settlement(
        base: C,
        calendar: &BitsetCalendar,
        settlement_days: u32,
        day_counter: DayCounter,
    ) -> Result<Self, YieldAdapterError> {
        TapeScope::rollback_on_err(|| {
            let lag = i32::try_from(settlement_days).map_err(|_| TimeError::OutOfRange)?;
            let new_ref = calendar.try_advance(
                base.reference_date(),
                Period::Days(lag),
                Bdc::Following,
                false,
            )?;
            Self::try_new(base, new_ref, day_counter)
        })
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

impl_yield_adapter_yts!(
    ImpliedYieldCurve,
    ref_date: |s| s.new_reference_date,
    knots: |s| &s.knots,
    df: |s, t| if t == 0.0 {
        T::one()
    } else {
        s.base.discount_factor(s.t_ref + t) / s.ref_df
    },
    zero: |s, t| if t.abs() < 1e-14 {
        s.base.instantaneous_forward(s.t_ref)
    } else {
        let d0 = s.ref_df;
        let d1 = s.base.discount_factor(s.t_ref + t);
        let log_growth = if (d0.val() - d1.val()).abs() <= 0.5 * d1.val().abs() {
            ((d0 - d1) / d1).ln_1p()
        } else {
            (d0 / d1).ln()
        };
        log_growth / t
    },
    fwd: |s, t| s.base.instantaneous_forward(s.t_ref + t),
);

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

impl_adapter_debug!(ZeroSpreadedCurve: spread, compounding);

impl<T: Real, C: YieldTermStructure<T>> ZeroSpreadedCurve<T, C> {
    pub fn try_new(
        base: C,
        spread: T,
        compounding: Compounding,
    ) -> Result<Self, YieldAdapterError> {
        TapeScope::rollback_on_err(|| {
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

impl_yield_adapter_yts!(
    ZeroSpreadedCurve,
    ref_date: |s| s.base.reference_date(),
    knots: |s| s.base.integration_knots(),
    df: |s, t| spreaded_discount_factor(&s.base, t, s.spread, s.compounding),
    zero: |s, t| spreaded_zero_rate(&s.base, t, s.spread, s.compounding),
    fwd: |s, t| spreaded_instantaneous_forward(&s.base, t, s.spread, T::zero(), s.compounding),
);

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

impl_adapter_debug!(PiecewiseZeroSpreadedCurve: times, spreads, compounding, extrapolation);

impl<T: Real, C: YieldTermStructure<T>> PiecewiseZeroSpreadedCurve<T, C> {
    pub fn try_new(
        base: C,
        times: Vec<f64>,
        spreads: Vec<T>,
        compounding: Compounding,
        extrapolation: SpreadExtrapolation,
    ) -> Result<Self, YieldAdapterError> {
        TapeScope::rollback_on_err(|| {
            validate_spread_pillars(&times, &spreads)?;
            validate_spread_compounding(compounding)?;
            let knots = merge_knots(base.integration_knots(), &times);
            let curve = Self {
                base,
                times,
                spreads,
                compounding,
                extrapolation,
                knots,
            };
            for (&t_i, &s_i) in curve.times.iter().zip(curve.spreads.iter()) {
                check_compounding_base(&curve.base, t_i, s_i, compounding)?;
            }
            if !matches!(compounding, Compounding::Continuous) {
                if curve.times[0] > 0.0 {
                    let s0 = curve.spread_at(0.0);
                    check_compounding_base(&curve.base, 0.0, s0, compounding)?;
                }
                for &knot in curve.base.integration_knots() {
                    if knot.is_finite() && knot > 0.0 {
                        let s_k = curve.spread_at(knot);
                        check_compounding_base(&curve.base, knot, s_k, compounding)?;
                    }
                }
            }
            Ok(curve)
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
        let times =
            validate_spread_pillar_dates(base.reference_date(), dates, &spreads, day_counter)?;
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

impl_yield_adapter_yts!(
    PiecewiseZeroSpreadedCurve,
    ref_date: |s| s.base.reference_date(),
    knots: |s| &s.knots,
    df: |s, t| spreaded_discount_factor(&s.base, t, s.spread_and_slope(t).0, s.compounding),
    zero: |s, t| spreaded_zero_rate(&s.base, t, s.spread_and_slope(t).0, s.compounding),
    fwd: |s, t| {
        let (sp, ds_dt) = s.spread_and_slope(t);
        spreaded_instantaneous_forward(&s.base, t, sp, ds_dt, s.compounding)
    },
);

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

impl_adapter_debug!(ForwardSpreadedCurve: times, spreads, interpolation);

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
        validate_spread_pillars(&times, &spreads)?;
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
        let times =
            validate_spread_pillar_dates(base.reference_date(), dates, &spreads, day_counter)?;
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

impl_yield_adapter_yts!(
    ForwardSpreadedCurve,
    ref_date: |s| s.base.reference_date(),
    knots: |s| &s.knots,
    df: |s, t| if t == 0.0 {
        T::one()
    } else {
        s.base.discount_factor(t) * (-s.integrated_spread(t)).exp()
    },
    zero: |s, t| if t.abs() < 1e-14 {
        effective_base_zero_rate(&s.base, 0.0) + s.spreads[0]
    } else {
        effective_base_zero_rate(&s.base, t) + s.integrated_spread(t) / t
    },
    fwd: |s, t| s.base.instantaneous_forward(t) + s.forward_spread(t),
);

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

impl_adapter_debug!(UltimateForwardCurve: llp, llfr, ufr, alpha);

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
        TapeScope::rollback_on_err(|| {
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

impl_yield_adapter_yts!(
    UltimateForwardCurve,
    ref_date: |s| s.base.reference_date(),
    knots: |s| &s.knots,
    df: |s, t| if t <= s.llp {
        s.base.discount_factor(t)
    } else {
        let delta_t = t - s.llp;
        s.base.discount_factor(s.llp) * (-s.extrapolated_average_forward(delta_t) * delta_t).exp()
    },
    zero: |s, t| if t <= s.llp {
        s.base.zero_rate(t)
    } else {
        let delta_t = t - s.llp;
        (s.base.zero_rate(s.llp) * s.llp + s.extrapolated_average_forward(delta_t) * delta_t) / t
    },
    fwd: |s, t| if t < s.llp {
        s.base.instantaneous_forward(t)
    } else {
        let llfr = s.llfr();
        s.ufr + (llfr - s.ufr) * (-s.alpha * (t - s.llp)).exp()
    },
);

// ============================================================================
// 7. PiecewiseSpreadYieldCurve & CalibratedSpreadCurveSystem
// ============================================================================

/// Lifts a fixed `f64` base [`YieldTermStructure`] into any AD scalar domain `T: Real`
/// (with zero base-curve tangents) so spread-pillar sensitivities and bootstrap Jacobians
/// can be evaluated over any `C: YieldTermStructure<f64>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstantBaseCurve<B>(pub B);

impl<T: Real, B: YieldTermStructure<f64>> YieldTermStructure<T> for ConstantBaseCurve<B> {
    fn reference_date(&self) -> Date {
        self.0.reference_date()
    }

    fn discount_factor(&self, t: f64) -> T {
        T::from_f64(self.0.discount_factor(t))
    }

    fn zero_rate(&self, t: f64) -> T {
        T::from_f64(self.0.zero_rate(t))
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        T::from_f64(self.0.instantaneous_forward(t))
    }

    fn integration_knots(&self) -> &[f64] {
        self.0.integration_knots()
    }
}

/// Piecewise linear-interpolated zero-spread curve `(t_i, s_i)` over a base
/// [`YieldTermStructure<T>`] (`ql/termstructures/yield/piecewisespreadyieldcurve.hpp`,
/// `ql/termstructures/yield/piecewisezerospreadedtermstructure.hpp`).
#[derive(Clone, PartialEq)]
pub struct PiecewiseSpreadYieldCurve<T: Real = f64, C = Arc<dyn YieldTermStructure<T>>> {
    inner: PiecewiseZeroSpreadedCurve<T, C>,
}

impl<T: Real, C> std::fmt::Debug for PiecewiseSpreadYieldCurve<T, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PiecewiseSpreadYieldCurve")
            .field("times", &self.inner.times)
            .field("spreads", &self.inner.spreads)
            .field("compounding", &self.inner.compounding)
            .field("extrapolation", &self.inner.extrapolation)
            .finish()
    }
}

impl<T: Real, C: YieldTermStructure<T>> PiecewiseSpreadYieldCurve<T, C> {
    pub fn try_new(
        base: C,
        times: Vec<f64>,
        spreads: Vec<T>,
        compounding: Compounding,
        extrapolation: SpreadExtrapolation,
    ) -> Result<Self, YieldAdapterError> {
        TapeScope::rollback_on_err(|| {
            Ok(Self {
                inner: PiecewiseZeroSpreadedCurve::try_new(
                    base,
                    times,
                    spreads,
                    compounding,
                    extrapolation,
                )?,
            })
        })
    }

    /// Piecewise-linear continuous zero-spread pillars with QuantLib's default flat
    /// left/right spread extrapolation.
    pub fn try_continuous(
        base: C,
        times: Vec<f64>,
        spreads: Vec<T>,
    ) -> Result<Self, YieldAdapterError> {
        Self::try_new(
            base,
            times,
            spreads,
            Compounding::Continuous,
            SpreadExtrapolation::Flat,
        )
    }

    pub fn try_continuous_with_extrapolation(
        base: C,
        times: Vec<f64>,
        spreads: Vec<T>,
        extrapolation: SpreadExtrapolation,
    ) -> Result<Self, YieldAdapterError> {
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
        TapeScope::rollback_on_err(|| {
            Ok(Self {
                inner: PiecewiseZeroSpreadedCurve::try_from_dates(
                    base,
                    dates,
                    spreads,
                    day_counter,
                    compounding,
                    extrapolation,
                )?,
            })
        })
    }

    pub fn try_with_spreads<S: Real, CS: YieldTermStructure<S>>(
        &self,
        ad_base: CS,
        spreads: Vec<S>,
    ) -> Result<PiecewiseSpreadYieldCurve<S, CS>, YieldAdapterError> {
        TapeScope::rollback_on_err(|| {
            PiecewiseSpreadYieldCurve::try_new(
                ad_base,
                self.inner.times.clone(),
                spreads,
                self.inner.compounding,
                self.inner.extrapolation,
            )
        })
    }

    pub fn base(&self) -> &C {
        self.inner.base()
    }

    pub fn times(&self) -> &[f64] {
        self.inner.times()
    }

    pub fn spreads(&self) -> &[T] {
        self.inner.spreads()
    }

    pub fn compounding(&self) -> Compounding {
        self.inner.compounding()
    }

    pub fn extrapolation(&self) -> SpreadExtrapolation {
        self.inner.extrapolation()
    }

    pub fn spread_at(&self, t: f64) -> T {
        self.inner.spread_at(t)
    }
}

impl_yield_adapter_yts!(
    PiecewiseSpreadYieldCurve,
    ref_date: |s| s.inner.reference_date(),
    knots: |s| s.inner.integration_knots(),
    df: |s, t| s.inner.discount_factor(t),
    zero: |s, t| s.inner.zero_rate(t),
    fwd: |s, t| s.inner.instantaneous_forward(t),
);

type SpreadRowJet2Evaluator = Arc<
    dyn Fn(
            &PiecewiseSpreadYieldCurve<Dual2<2>, ConstantBaseCurve<&dyn YieldTermStructure<f64>>>,
            Dual2<2>,
        ) -> Option<Dual2<2>>
        + Send
        + Sync,
>;

#[derive(Clone)]
struct RetainedSpreadRowJet2(SpreadRowJet2Evaluator);

impl std::fmt::Debug for RetainedSpreadRowJet2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RetainedSpreadRowJet2(..)")
    }
}

#[derive(Debug, Clone, PartialEq)]
struct SpreadSystemSnapshot {
    times: Vec<f64>,
    spreads: Vec<f64>,
    quotes: Vec<f64>,
    compounding: Compounding,
    extrapolation: SpreadExtrapolation,
    j_s: DMatrix<f64>,
    j_q: DMatrix<f64>,
}

/// Calibrated piecewise zero-spread curve system with exact first- and second-order
/// implicit-function par-quote sensitivities (`dv01`, `gamma`, `vjp`, `jvp`).
#[derive(Debug, Clone)]
pub struct CalibratedSpreadCurveSystem<C = Arc<dyn YieldTermStructure<f64>>> {
    pub curve: PiecewiseSpreadYieldCurve<f64, C>,
    pub times: Vec<f64>,
    pub spreads: Vec<f64>,
    pub quotes: Vec<f64>,
    pub compounding: Compounding,
    pub extrapolation: SpreadExtrapolation,
    pub sensitivity: IftSystemSensitivity,
    row_jets: Vec<Option<RetainedSpreadRowJet2>>,
    snapshot: Option<SpreadSystemSnapshot>,
}

impl<C: YieldTermStructure<f64>> YieldTermStructure<f64> for CalibratedSpreadCurveSystem<C> {
    fn reference_date(&self) -> Date {
        self.curve.reference_date()
    }
    fn discount_factor(&self, t: f64) -> f64 {
        self.curve.discount_factor(t)
    }
    fn zero_rate(&self, t: f64) -> f64 {
        self.curve.zero_rate(t)
    }
    fn instantaneous_forward(&self, t: f64) -> f64 {
        self.curve.instantaneous_forward(t)
    }
    fn integration_knots(&self) -> &[f64] {
        self.curve.integration_knots()
    }
    fn forward_rate(&self, d1: Date, d2: Date, dc: DayCounter) -> f64 {
        self.curve.forward_rate(d1, d2, dc)
    }
}

fn eval_helper_on_spread_curve_f64<B: YieldTermStructure<f64>>(
    helper: &dyn SingleCurveHelper,
    sc: &PiecewiseSpreadYieldCurve<f64, B>,
) -> Option<f64> {
    if let Some(v) = helper.residual_yts(sc) {
        Some(v)
    } else if let Some(x) = helper.as_any().downcast_ref::<IrsSwapInstrument>() {
        Some(x.residual(sc))
    } else {
        None
    }
}

fn eval_helper_on_spread_curve_dual<B: YieldTermStructure<Dual<1>>>(
    helper: &dyn SingleCurveHelper,
    sc: &PiecewiseSpreadYieldCurve<Dual<1>, B>,
) -> Option<Dual<1>> {
    if let Some(v) = helper.residual_yts_dual(sc) {
        Some(v)
    } else {
        helper
            .as_any()
            .downcast_ref::<IrsSwapInstrument>()
            .map(|x| x.residual_with_discount(sc, sc))
    }
}

fn make_spread_row_jet2(helper: &dyn SingleCurveHelper) -> Option<SpreadRowJet2Evaluator> {
    if let Some(eval) = helper.boxed_yts_jet2_evaluator() {
        Some(Arc::new(move |sc, q| Some(eval(sc, q))))
    } else if let Some(x) = helper.as_any().downcast_ref::<IrsSwapInstrument>().cloned() {
        Some(Arc::new(move |sc, q| {
            Some(x.par_rate_with_discount(sc, sc) - q)
        }))
    } else {
        None
    }
}

fn spread_lower_bound<C: YieldTermStructure<f64>>(
    base: &C,
    times: &[f64],
    compounding: Compounding,
) -> f64 {
    match compounding {
        Compounding::Continuous => -20.0,
        Compounding::Compounded(freq) => {
            let f = freq.periods_per_year() as f64;
            let mut bound = -20.0_f64;
            for &t in times {
                let zb = effective_base_zero_rate(base, t);
                let lim = -f * (zb / f).exp() * (1.0 - 1e-7);
                bound = bound.max(lim);
            }
            bound
        }
        Compounding::Simple => {
            let mut bound = -20.0_f64;
            for &t in times {
                if t > 0.0 {
                    let df = base.discount_factor(t);
                    if df > 0.0 && df.is_finite() {
                        let lim = -(1.0 - 1e-7) / (t * df);
                        bound = bound.max(lim);
                    }
                }
            }
            bound
        }
        _ => -20.0,
    }
}

/// Calibrate a [`PiecewiseSpreadYieldCurve`] (with `Compounding::Continuous` and
/// `SpreadExtrapolation::Flat`) to `helpers`, returning a [`CalibratedSpreadCurveSystem`]
/// with analytical implicit-function par-quote sensitivities.
pub fn bootstrap_piecewise_spread_curve<C: YieldTermStructure<f64>>(
    base: C,
    helpers: &[&dyn SingleCurveHelper],
) -> Result<CalibratedSpreadCurveSystem<C>, BootstrapError> {
    bootstrap_piecewise_spread_curve_with_conventions(
        base,
        helpers,
        Compounding::Continuous,
        SpreadExtrapolation::Flat,
    )
}

/// Calibrate a [`PiecewiseSpreadYieldCurve`] under arbitrary `compounding` and `extrapolation`
/// conventions to `helpers`.
pub fn bootstrap_piecewise_spread_curve_with_conventions<C: YieldTermStructure<f64>>(
    base: C,
    helpers: &[&dyn SingleCurveHelper],
    compounding: Compounding,
    extrapolation: SpreadExtrapolation,
) -> Result<CalibratedSpreadCurveSystem<C>, BootstrapError> {
    CalibratedSpreadCurveSystem::from_helpers(base, helpers, compounding, extrapolation)
}

struct SpreadEquilibratedIft {
    row_scales: Vec<f64>,
    b_hat: DMatrix<f64>,
    lu: LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
    lu_t: LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
}

impl SpreadEquilibratedIft {
    fn try_from_system<C: YieldTermStructure<f64>>(
        sys: &CalibratedSpreadCurveSystem<C>,
        require_jets: bool,
    ) -> Result<Self, BootstrapError> {
        let k = sys.spreads.len();
        if k == 0
            || sys.quotes.len() != k
            || sys.times.len() != k
            || sys.sensitivity.j_theta.nrows() != k
            || sys.sensitivity.j_theta.ncols() != k
            || sys.sensitivity.j_q.nrows() != k
            || sys.sensitivity.j_q.ncols() != k
            || sys.spreads.iter().any(|s| !s.is_finite())
            || sys.quotes.iter().any(|q| !q.is_finite())
        {
            return Err(BootstrapError::InvalidInput);
        }
        if require_jets && sys.row_jets.iter().any(Option::is_none) {
            return Err(BootstrapError::Solver(
                "incomplete exact second-order spread calibration evaluators".into(),
            ));
        }
        if !sys.matches_snapshot() {
            return Err(BootstrapError::Solver(
                "stale or mutated calibrated spread curve snapshot".into(),
            ));
        }

        let a = &sys.sensitivity.j_theta;
        let b = &sys.sensitivity.j_q;
        let mut row_scales = Vec::with_capacity(k);
        let mut phys_scales = Vec::with_capacity(k);
        for i in 0..k {
            let mut r_max = 0.0_f64;
            let mut p_max = 0.0_f64;
            for j in 0..k {
                let a_ij = a[(i, j)];
                if !a_ij.is_finite() {
                    return Err(BootstrapError::Solver(
                        "non-finite spread calibration Jacobian".into(),
                    ));
                }
                r_max = r_max.max(a_ij.abs());
                let p_ij = (a_ij / sys.times[j].max(1e-4)).abs();
                p_max = p_max.max(p_ij);
            }
            if r_max == 0.0 || !r_max.is_finite() || p_max == 0.0 || !p_max.is_finite() {
                return Err(BootstrapError::Solver(
                    "singular spread calibration Jacobian".into(),
                ));
            }
            row_scales.push(r_max);
            phys_scales.push(p_max);
        }

        let a_hat = DMatrix::from_fn(k, k, |i, j| a[(i, j)] / row_scales[i]);
        let b_hat = DMatrix::from_fn(k, k, |i, j| b[(i, j)] / row_scales[i]);
        let m_hat = DMatrix::from_fn(k, k, |i, j| {
            (a[(i, j)] / sys.times[j].max(1e-4)) / phys_scales[i]
        });
        let sv = m_hat.svd(false, false).singular_values;
        let s_max = sv.iter().copied().fold(0.0_f64, f64::max);
        let s_min = sv.iter().copied().fold(f64::INFINITY, f64::min);
        if sv.iter().any(|s| !s.is_finite()) || s_max == 0.0 || s_min <= 1e-12 * s_max {
            return Err(BootstrapError::Solver(
                "rank-deficient spread calibration Jacobian".into(),
            ));
        }

        let lu = a_hat.clone().lu();
        let lu_t = a_hat.transpose().lu();
        if !lu.is_invertible() || !lu_t.is_invertible() {
            return Err(BootstrapError::Solver(
                "singular spread calibration Jacobian".into(),
            ));
        }

        Ok(Self {
            row_scales,
            b_hat,
            lu,
            lu_t,
        })
    }
}

impl<C: YieldTermStructure<f64>> CalibratedSpreadCurveSystem<C> {
    pub fn from_helpers_continuous(
        base: C,
        helpers: &[&dyn SingleCurveHelper],
    ) -> Result<Self, BootstrapError> {
        Self::from_helpers(
            base,
            helpers,
            Compounding::Continuous,
            SpreadExtrapolation::Flat,
        )
    }

    pub fn from_helpers(
        base: C,
        helpers: &[&dyn SingleCurveHelper],
        compounding: Compounding,
        extrapolation: SpreadExtrapolation,
    ) -> Result<Self, BootstrapError> {
        if helpers.is_empty() {
            return Err(BootstrapError::InvalidInput);
        }
        validate_spread_compounding(compounding).map_err(|_| BootstrapError::InvalidInput)?;
        let ref_date = base.reference_date();
        let d0 = base.discount_factor(0.0);
        if !d0.is_finite() || d0 <= 0.0 {
            return Err(BootstrapError::InvalidInput);
        }

        let k = helpers.len();
        let mut times = Vec::with_capacity(k);
        let mut quotes = Vec::with_capacity(k);
        for h in helpers {
            let t = h.pillar_time(ref_date);
            let q = h.quote_value();
            if !t.is_finite() || t <= 0.0 || !q.is_finite() {
                return Err(BootstrapError::InvalidInput);
            }
            let df_b = base.discount_factor(t);
            if !df_b.is_finite() || df_b <= 0.0 {
                return Err(BootstrapError::InvalidInput);
            }
            times.push(t);
            quotes.push(q);
        }
        if times.windows(2).any(|w| w[1] <= w[0]) {
            return Err(BootstrapError::InvalidInput);
        }

        let s_lo = spread_lower_bound(&base, &times, compounding);
        let s_hi = 20.0_f64;

        // Stage 1: Sequential 1D Brent initialization across pillars 0..k.
        let mut spreads = vec![0.0_f64; k];
        for idx in 0..k {
            let h = helpers[idx];
            let eval_1d = |s_val: f64, cur_spreads: &[f64]| -> Option<f64> {
                let mut trial = cur_spreads.to_vec();
                for tail in &mut trial[idx..] {
                    *tail = s_val;
                }
                let Ok(sc) = PiecewiseSpreadYieldCurve::try_new(
                    &base,
                    times.clone(),
                    trial,
                    compounding,
                    extrapolation,
                ) else {
                    return Some(f64::NAN);
                };
                eval_helper_on_spread_curve_f64(h, &sc)
            };

            let grid = [
                0.0,
                -0.02,
                0.02,
                -0.1,
                0.1,
                -0.5,
                0.5,
                -2.0,
                2.0,
                0.95 * s_lo,
                5.0,
                0.999 * s_lo,
                s_hi,
            ];
            let mut neg_pt = None;
            let mut pos_pt = None;
            let mut exact_pt = None;
            for &cand in &grid {
                if cand <= s_lo || cand > s_hi {
                    continue;
                }
                let y = eval_1d(cand, &spreads).ok_or(BootstrapError::InvalidInput)?;
                if y == 0.0 {
                    exact_pt = Some(cand);
                    break;
                } else if y.is_finite() {
                    if y < 0.0 {
                        neg_pt = Some(cand);
                    } else {
                        pos_pt = Some(cand);
                    }
                    if neg_pt.is_some() && pos_pt.is_some() {
                        break;
                    }
                }
            }
            let s_k = if let Some(ex) = exact_pt {
                ex
            } else if let (Some(a), Some(b)) = (neg_pt, pos_pt) {
                ql_math::brent_solve(
                    |x| eval_1d(x, &spreads).unwrap_or(f64::NAN),
                    a.min(b),
                    a.max(b),
                    2e-15,
                    256,
                )
                .map_err(|e| BootstrapError::Solver(e.to_string()))?
            } else {
                return Err(BootstrapError::Solver(
                    "no identifiable spread root on valid compounding domain".into(),
                ));
            };
            for tail in &mut spreads[idx..] {
                *tail = s_k;
            }
        }

        // Stage 2: Simultaneous analytical Dual<1> Newton polish (exact under both Flat and Linear
        // boundary extrapolation).
        let eval_vec = |sp: &[f64]| -> Result<DVector<f64>, BootstrapError> {
            let sc = PiecewiseSpreadYieldCurve::try_new(
                &base,
                times.clone(),
                sp.to_vec(),
                compounding,
                extrapolation,
            )
            .map_err(|_| BootstrapError::Solver("spread step left valid domain".into()))?;
            let mut r = DVector::zeros(k);
            for (i, &h) in helpers.iter().enumerate() {
                let v =
                    eval_helper_on_spread_curve_f64(h, &sc).ok_or(BootstrapError::InvalidInput)?;
                if !v.is_finite() {
                    return Err(BootstrapError::Solver("non-finite spread residual".into()));
                }
                r[i] = v;
            }
            Ok(r)
        };

        let eval_jac = |sp: &[f64]| -> Result<DMatrix<f64>, BootstrapError> {
            let mut js = DMatrix::zeros(k, k);
            let mut dual_sp: Vec<Dual<1>> = sp.iter().copied().map(Dual::from_value).collect();
            for j in 0..k {
                dual_sp[j].d[0] = 1.0;
                let sc = PiecewiseSpreadYieldCurve::try_new(
                    ConstantBaseCurve(&base),
                    times.clone(),
                    dual_sp.clone(),
                    compounding,
                    extrapolation,
                )
                .map_err(|_| BootstrapError::Solver("invalid Dual spread state".into()))?;
                for (i, &h) in helpers.iter().enumerate() {
                    let dr = if let Some(d_res) = eval_helper_on_spread_curve_dual(h, &sc) {
                        d_res.d[0]
                    } else {
                        let eps = 1e-7 * sp[j].abs().max(1.0);
                        let mut sp_hi = sp.to_vec();
                        let mut sp_lo = sp.to_vec();
                        sp_hi[j] += eps;
                        sp_lo[j] -= eps;
                        let sc_hi = PiecewiseSpreadYieldCurve::try_new(
                            &base,
                            times.clone(),
                            sp_hi,
                            compounding,
                            extrapolation,
                        )
                        .map_err(|_| BootstrapError::Solver("invalid FD spread state".into()))?;
                        let sc_lo = PiecewiseSpreadYieldCurve::try_new(
                            &base,
                            times.clone(),
                            sp_lo,
                            compounding,
                            extrapolation,
                        )
                        .map_err(|_| BootstrapError::Solver("invalid FD spread state".into()))?;
                        let r_hi = eval_helper_on_spread_curve_f64(h, &sc_hi)
                            .ok_or(BootstrapError::InvalidInput)?;
                        let r_lo = eval_helper_on_spread_curve_f64(h, &sc_lo)
                            .ok_or(BootstrapError::InvalidInput)?;
                        (r_hi - r_lo) / (2.0 * eps)
                    };
                    if !dr.is_finite() {
                        return Err(BootstrapError::Solver("non-finite spread Jacobian".into()));
                    }
                    js[(i, j)] = dr;
                }
                dual_sp[j].d[0] = 0.0;
            }
            Ok(js)
        };

        for _ in 0..40 {
            let r = eval_vec(&spreads)?;
            let js = eval_jac(&spreads)?;
            let mut row_eq = vec![1.0_f64; k];
            for i in 0..k {
                let mut m_i = 0.0_f64;
                for j in 0..k {
                    m_i = m_i.max(js[(i, j)].abs());
                }
                row_eq[i] = m_i.max(1e-30);
            }
            let r_eq = DVector::from_fn(k, |i, _| r[i] / row_eq[i]);
            let j_eq = DMatrix::from_fn(k, k, |i, j| js[(i, j)] / row_eq[i]);
            let Some(ds) = j_eq.lu().solve(&(-&r_eq)) else {
                break;
            };
            if ds.iter().any(|x| !x.is_finite())
                || (r.amax() <= 1e-15 && ds.amax() <= 1e-14)
                || ds.amax() <= 1e-16
            {
                break;
            }
            let phi0 = 0.5 * r_eq.norm_squared();
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for _ in 0..30 {
                let trial: Vec<f64> = (0..k).map(|j| spreads[j] + alpha * ds[j]).collect();
                if trial.iter().all(|&v| v > s_lo && v < s_hi)
                    && let Ok(r_try) = eval_vec(&trial)
                {
                    let phi_try = 0.5
                        * (0..k)
                            .map(|i| {
                                let v = r_try[i] / row_eq[i];
                                v * v
                            })
                            .sum::<f64>();
                    if phi_try.is_finite()
                        && (phi_try <= (1.0 - 1e-4 * alpha) * phi0 || phi_try <= 1e-30)
                    {
                        spreads = trial;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        let final_r = eval_vec(&spreads)?;
        let j_s = eval_jac(&spreads)?;
        for i in 0..k {
            let mut r_scale = quotes[i].abs().max(1.0);
            for j in 0..k {
                r_scale = r_scale.max(j_s[(i, j)].abs());
            }
            if final_r[i].abs() > 1e-10 * r_scale {
                return Err(BootstrapError::Solver(format!(
                    "piecewise spread residual {i} failed verification: {:.3e}",
                    final_r[i]
                )));
            }
        }

        // Assemble J_q and retained Dual2 evaluators.
        let mut j_q = DMatrix::zeros(k, k);
        let mut row_jets = Vec::with_capacity(k);
        let d2_spreads: Vec<Dual2<2>> = spreads.iter().copied().map(Dual2::from_value).collect();
        let base_dyn: &dyn YieldTermStructure<f64> = &base;
        let sc_d2 = PiecewiseSpreadYieldCurve::try_new(
            ConstantBaseCurve(base_dyn),
            times.clone(),
            d2_spreads,
            compounding,
            extrapolation,
        )
        .map_err(|_| BootstrapError::InvalidInput)?;

        for (i, &h) in helpers.iter().enumerate() {
            let jet = make_spread_row_jet2(h);
            if let Some(ref f) = jet
                && let Some(q_eval) = f(&sc_d2, Dual2::variable(quotes[i], 0))
                && q_eval.all_lanes_finite()
            {
                j_q[(i, i)] = q_eval.d1[0];
            } else {
                j_q[(i, i)] = -1.0;
            }
            row_jets.push(jet.map(RetainedSpreadRowJet2));
        }

        let curve = PiecewiseSpreadYieldCurve::try_new(
            base,
            times.clone(),
            spreads.clone(),
            compounding,
            extrapolation,
        )
        .map_err(|_| BootstrapError::InvalidInput)?;

        let mut sys = Self {
            curve,
            times,
            spreads,
            quotes,
            compounding,
            extrapolation,
            sensitivity: IftSystemSensitivity::new(j_s, j_q),
            row_jets,
            snapshot: None,
        };
        sys.capture_snapshot();
        // Verify full physical rank at calibrated spreads.
        let _ = SpreadEquilibratedIft::try_from_system(&sys, false)?;
        Ok(sys)
    }

    fn capture_snapshot(&mut self) {
        self.snapshot = Some(SpreadSystemSnapshot {
            times: self.times.clone(),
            spreads: self.spreads.clone(),
            quotes: self.quotes.clone(),
            compounding: self.compounding,
            extrapolation: self.extrapolation,
            j_s: self.sensitivity.j_theta.clone(),
            j_q: self.sensitivity.j_q.clone(),
        });
    }

    pub fn matches_snapshot(&self) -> bool {
        let Some(snap) = &self.snapshot else {
            return false;
        };
        self.times == snap.times
            && self.spreads == snap.spreads
            && self.quotes == snap.quotes
            && self.compounding == snap.compounding
            && self.extrapolation == snap.extrapolation
            && self.curve.times() == self.times.as_slice()
            && self.curve.spreads() == self.spreads.as_slice()
            && self.sensitivity.j_theta == snap.j_s
            && self.sensitivity.j_q == snap.j_q
    }

    /// Construct an AD [`PiecewiseSpreadYieldCurve`] over `spread_vars` holding `base` fixed.
    pub fn try_ad_spread_curve<S: Real>(
        &self,
        spread_vars: &[S],
    ) -> Result<PiecewiseSpreadYieldCurve<S, ConstantBaseCurve<&C>>, YieldAdapterError> {
        TapeScope::rollback_on_err(|| {
            PiecewiseSpreadYieldCurve::try_new(
                ConstantBaseCurve(self.curve.base()),
                self.times.clone(),
                spread_vars.to_vec(),
                self.compounding,
                self.extrapolation,
            )
        })
    }

    pub fn to_ad_spread_curve<S: Real>(
        &self,
        spread_vars: &[S],
    ) -> PiecewiseSpreadYieldCurve<S, ConstantBaseCurve<&C>> {
        self.try_ad_spread_curve(spread_vars)
            .expect("valid AD spread curve variables")
    }

    /// Analytical spread-to-quote Jacobian $\partial s / \partial q$ (`K x K`).
    pub fn jacobian_ds_dq(&self) -> DMatrix<f64> {
        self.sensitivity.jacobian_dtheta_dq()
    }

    pub fn vjp(&self, spread_sensitivities: &[f64]) -> Vec<f64> {
        self.sensitivity.vjp(spread_sensitivities)
    }

    pub fn jvp(&self, quote_tangents: &[f64]) -> Vec<f64> {
        self.sensitivity.jvp(quote_tangents)
    }

    pub fn value_and_par_dv01<F>(&self, pricer: F) -> (f64, Vec<f64>)
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let guard = TapeScope::guard();
        let vars: Vec<_> = self
            .spreads
            .iter()
            .map(|&s| TapeScope::with_active(|t| t.input(s)))
            .collect();
        let out = pricer(&vars);
        let adj = TapeScope::gradient_from(out);
        let g_s: Vec<f64> = vars.iter().map(|v| adj.gradient(*v)).collect();
        let val = out.val;
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        (val, self.sensitivity.vjp(&g_s))
    }

    pub fn try_value_and_par_dv01<F>(&self, pricer: F) -> Result<(f64, Vec<f64>), BootstrapError>
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let ift = SpreadEquilibratedIft::try_from_system(self, false)?;
        let guard = TapeScope::guard();
        let vars: Vec<_> = self
            .spreads
            .iter()
            .map(|&s| TapeScope::with_active(|t| t.input(s)))
            .collect();
        let out = pricer(&vars);
        let adj = TapeScope::gradient_from(out);
        let g_s: Vec<f64> = vars.iter().map(|v| adj.gradient(*v)).collect();
        let val = out.val;
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        if !val.is_finite() || g_s.iter().any(|x| !x.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite holding value or spread gradient".into(),
            ));
        }
        let hat_lambda = ift
            .lu_t
            .solve(&DVector::from_column_slice(&g_s))
            .ok_or_else(|| BootstrapError::Solver("singular spread Jacobian".into()))?;
        let dv: Vec<f64> = (-&ift.b_hat.transpose() * hat_lambda)
            .iter()
            .copied()
            .collect();
        if dv.iter().any(|x| !x.is_finite()) {
            return Err(BootstrapError::Solver("non-finite quote DV01".into()));
        }
        Ok((val, dv))
    }

    /// Exact value, par-quote DV01, and second-order quote Hessian $\partial^2 V / \partial q^2$.
    pub fn try_value_par_dv01_and_gamma<F>(
        &self,
        pricer: F,
    ) -> Result<(f64, Vec<f64>, DMatrix<f64>), BootstrapError>
    where
        F: Fn(&[TapeVar<f64>]) -> TapeVar<f64>,
    {
        let ift = SpreadEquilibratedIft::try_from_system(self, true)?;
        let guard = TapeScope::guard_with_hessian();
        let vars: Vec<_> = self
            .spreads
            .iter()
            .map(|&s| TapeScope::with_active(|t| t.input(s)))
            .collect();
        let out = pricer(&vars);
        let mut tape = guard.stop().expect("active Hessian tape");
        let (val, g_s, h_ss) = tape.value_grad_and_hessian(&out, &vars);
        tape.clear();
        if !val.is_finite()
            || g_s.iter().any(|x| !x.is_finite())
            || h_ss.iter().any(|r| r.iter().any(|x| !x.is_finite()))
        {
            return Err(BootstrapError::Solver(
                "non-finite holding value, gradient, or Hessian".into(),
            ));
        }

        let k = self.spreads.len();
        let x_mat = ift
            .lu
            .solve(&(-&ift.b_hat))
            .ok_or_else(|| BootstrapError::Solver("singular spread Jacobian".into()))?;
        let hat_lambda = ift
            .lu_t
            .solve(&DVector::from_column_slice(&g_s))
            .ok_or_else(|| BootstrapError::Solver("singular spread Jacobian".into()))?;
        let dv01: Vec<f64> = (-&ift.b_hat.transpose() * &hat_lambda)
            .iter()
            .copied()
            .collect();

        let h_mat = DMatrix::from_fn(k, k, |i, j| h_ss[i][j]);
        let mut gamma = x_mat.transpose() * h_mat * &x_mat;

        let base_dyn: &dyn YieldTermStructure<f64> = self.curve.base();
        let mut d2_sp: Vec<Dual2<2>> = self
            .spreads
            .iter()
            .copied()
            .map(Dual2::from_value)
            .collect();

        for a in 0..k {
            for b in a..k {
                for p in 0..k {
                    d2_sp[p].d1 = [x_mat[(p, a)], x_mat[(p, b)]];
                }
                let sc_d2 = PiecewiseSpreadYieldCurve::try_new(
                    ConstantBaseCurve(base_dyn),
                    self.times.clone(),
                    d2_sp.clone(),
                    self.compounding,
                    self.extrapolation,
                )
                .map_err(|_| BootstrapError::Solver("invalid Dual2 spread state".into()))?;

                let mut corr = 0.0_f64;
                for r in 0..k {
                    if hat_lambda[r] == 0.0 {
                        continue;
                    }
                    let q_seed = Dual2 {
                        val: self.quotes[r],
                        d1: [
                            if r == a { 1.0 } else { 0.0 },
                            if r == b { 1.0 } else { 0.0 },
                        ],
                        d2: [[0.0; 2]; 2],
                    };
                    let Some(RetainedSpreadRowJet2(ref eval)) = self.row_jets[r] else {
                        return Err(BootstrapError::Solver(
                            "missing second-order spread evaluator".into(),
                        ));
                    };
                    let res = eval(&sc_d2, q_seed).ok_or_else(|| {
                        BootstrapError::Solver("failed second-order spread residual".into())
                    })?;
                    if !res.all_lanes_finite() {
                        return Err(BootstrapError::Solver(
                            "non-finite second-order spread residual".into(),
                        ));
                    }
                    corr += hat_lambda[r] * (res.d2[0][1] / ift.row_scales[r]);
                }
                gamma[(a, b)] -= corr;
                if a != b {
                    gamma[(b, a)] -= corr;
                }
            }
        }

        if dv01.iter().any(|x| !x.is_finite()) || gamma.iter().any(|x| !x.is_finite()) {
            return Err(BootstrapError::Solver(
                "non-finite spread quote sensitivities".into(),
            ));
        }
        Ok((val, dv01, gamma))
    }
}

// ============================================================================
// 8. SplicedYieldCurve
// ============================================================================

/// Continuous splice of front-end `curve1` and long-end `curve2` at `switch_time` / `switch_date`
/// via $D(t) = D_1(t)$ for $t \le t_s$ and $D(t) = D_1(t_s) \cdot D_2(t) / D_2(t_s)$ for $t > t_s$
/// (`ql/termstructures/yield/splicedtermstructure.hpp`).
#[derive(Clone, PartialEq)]
pub struct SplicedYieldCurve<C1 = Arc<dyn YieldTermStructure<f64>>, C2 = C1> {
    curve1: C1,
    curve2: C2,
    switch_time: f64,
    offset: f64,
    knots: Vec<f64>,
}

impl<C1, C2> std::fmt::Debug for SplicedYieldCurve<C1, C2> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplicedYieldCurve")
            .field("switch_time", &self.switch_time)
            .field("offset", &self.offset)
            .finish()
    }
}

fn build_spliced_knots(k1: &[f64], k2: &[f64], switch_time: f64, offset: f64) -> Vec<f64> {
    let mut front: Vec<f64> = k1
        .iter()
        .copied()
        .filter(|&k| k.is_finite() && k > 0.0 && k < switch_time)
        .collect();
    if switch_time > 0.0 {
        front.push(switch_time);
    }
    let tail: Vec<f64> = k2
        .iter()
        .copied()
        .filter(|k| k.is_finite())
        .map(|k| k + offset)
        .filter(|&k| k > switch_time)
        .collect();
    merge_knots(&front, &tail)
}

impl<C1, C2> SplicedYieldCurve<C1, C2> {
    /// Splice `curve1` and `curve2` (sharing a common `reference_date`) at `switch_time >= 0`.
    pub fn try_new<T: Real>(
        curve1: C1,
        curve2: C2,
        switch_time: f64,
    ) -> Result<Self, YieldAdapterError>
    where
        C1: YieldTermStructure<T>,
        C2: YieldTermStructure<T>,
    {
        TapeScope::rollback_on_err(|| {
            if curve1.reference_date() != curve2.reference_date() {
                return Err(YieldAdapterError::ReferenceDateMismatch {
                    expected: curve1.reference_date(),
                    actual: curve2.reference_date(),
                });
            }
            if !switch_time.is_finite() || switch_time < 0.0 {
                return Err(YieldAdapterError::InvalidPillarTime);
            }
            let d1 = if switch_time == 0.0 {
                T::one()
            } else {
                curve1.discount_factor(switch_time)
            };
            let d2 = if switch_time == 0.0 {
                T::one()
            } else {
                curve2.discount_factor(switch_time)
            };
            if !d1.all_lanes_finite()
                || d1.val() <= 0.0
                || !d2.all_lanes_finite()
                || d2.val() <= 0.0
            {
                return Err(YieldAdapterError::InvalidBaseDiscount);
            }
            let knots = build_spliced_knots(
                curve1.integration_knots(),
                curve2.integration_knots(),
                switch_time,
                0.0,
            );
            Ok(Self {
                curve1,
                curve2,
                switch_time,
                offset: 0.0,
                knots,
            })
        })
    }

    /// Date-based constructor matching `QuantLib::SplicedYieldTermStructure(curve1, curve2, switchDate)`,
    /// supporting both shared and offset reference dates on `curve2`.
    pub fn try_from_switch_date<T: Real>(
        curve1: C1,
        curve2: C2,
        switch_date: Date,
        day_counter: &DayCounter,
    ) -> Result<Self, YieldAdapterError>
    where
        C1: YieldTermStructure<T>,
        C2: YieldTermStructure<T>,
    {
        TapeScope::rollback_on_err(|| {
            let ref1 = curve1.reference_date();
            if switch_date < ref1 {
                return Err(YieldAdapterError::InvalidPillarTime);
            }
            let switch_time = day_counter.year_fraction(ref1, switch_date, None, None);
            let offset = day_counter.year_fraction(ref1, curve2.reference_date(), None, None);
            if !switch_time.is_finite()
                || switch_time < 0.0
                || !offset.is_finite()
                || switch_time < offset
            {
                return Err(YieldAdapterError::InvalidPillarTime);
            }
            let d1 = if switch_time == 0.0 {
                T::one()
            } else {
                curve1.discount_factor(switch_time)
            };
            let t2_switch = switch_time - offset;
            let d2 = if t2_switch == 0.0 {
                T::one()
            } else {
                curve2.discount_factor(t2_switch)
            };
            if !d1.all_lanes_finite()
                || d1.val() <= 0.0
                || !d2.all_lanes_finite()
                || d2.val() <= 0.0
            {
                return Err(YieldAdapterError::InvalidBaseDiscount);
            }
            let knots = build_spliced_knots(
                curve1.integration_knots(),
                curve2.integration_knots(),
                switch_time,
                offset,
            );
            Ok(Self {
                curve1,
                curve2,
                switch_time,
                offset,
                knots,
            })
        })
    }

    pub fn curve1(&self) -> &C1 {
        &self.curve1
    }

    pub fn curve2(&self) -> &C2 {
        &self.curve2
    }

    pub fn switch_time(&self) -> f64 {
        self.switch_time
    }

    pub fn offset(&self) -> f64 {
        self.offset
    }
}

impl<T, C1, C2> YieldTermStructure<T> for SplicedYieldCurve<C1, C2>
where
    T: Real,
    C1: YieldTermStructure<T>,
    C2: YieldTermStructure<T>,
{
    fn reference_date(&self) -> Date {
        self.curve1.reference_date()
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t == 0.0 {
            return T::one();
        }
        if t <= self.switch_time {
            self.curve1.discount_factor(t)
        } else {
            let d1_s = if self.switch_time == 0.0 {
                T::one()
            } else {
                self.curve1.discount_factor(self.switch_time)
            };
            let t2_s = self.switch_time - self.offset;
            let d2_s = if t2_s == 0.0 {
                T::one()
            } else {
                self.curve2.discount_factor(t2_s)
            };
            (d1_s / d2_s) * self.curve2.discount_factor(t - self.offset)
        }
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= self.switch_time {
            if t == 0.0 && self.switch_time == 0.0 {
                self.curve2.instantaneous_forward(-self.offset)
            } else if t.abs() < 1e-14 {
                effective_base_zero_rate(&self.curve1, t)
            } else {
                self.curve1.zero_rate(t)
            }
        } else {
            -self.discount_factor(t).ln() / t
        }
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t < self.switch_time {
            self.curve1.instantaneous_forward(t)
        } else {
            self.curve2.instantaneous_forward(t - self.offset)
        }
    }

    fn integration_knots(&self) -> &[f64] {
        &self.knots
    }
}

// ============================================================================
// 9. ShiftedYieldCurve
// ============================================================================

/// Shifts `reference_date` to `new_reference_date` while preserving raw time-from-reference
/// discount factors $D_{\text{shifted}}(t) = D_{\text{base}}(t)$
/// (`ql/termstructures/yield/shiftedtermstructure.hpp`).
///
/// Unlike [`ImpliedYieldCurve`] (which rolls along a fixed forward curve via
/// $D_{\text{base}}(t_{\text{ref}} + t) / D_{\text{base}}(t_{\text{ref}})$),
/// `ShiftedYieldCurve` freezes the term-structure shape as a function of time-to-maturity $t$.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ShiftedYieldCurve<C = Arc<dyn YieldTermStructure<f64>>> {
    base: C,
    new_reference_date: Date,
}

impl<C> std::fmt::Debug for ShiftedYieldCurve<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShiftedYieldCurve")
            .field("new_reference_date", &self.new_reference_date)
            .finish()
    }
}

impl<C> ShiftedYieldCurve<C> {
    pub fn new(base: C, new_reference_date: Date) -> Self {
        Self {
            base,
            new_reference_date,
        }
    }

    pub fn try_new<T: Real>(base: C, new_reference_date: Date) -> Result<Self, YieldAdapterError>
    where
        C: YieldTermStructure<T>,
    {
        TapeScope::rollback_on_err(|| {
            let d0 = base.discount_factor(0.0);
            if !d0.all_lanes_finite() || d0.val() <= 0.0 {
                return Err(YieldAdapterError::InvalidBaseDiscount);
            }
            Ok(Self {
                base,
                new_reference_date,
            })
        })
    }

    pub fn try_from_settlement<T: Real>(
        base: C,
        calendar: &BitsetCalendar,
        settlement_days: u32,
    ) -> Result<Self, YieldAdapterError>
    where
        C: YieldTermStructure<T>,
    {
        TapeScope::rollback_on_err(|| {
            let lag = i32::try_from(settlement_days).map_err(|_| TimeError::OutOfRange)?;
            let new_ref = calendar.try_advance(
                base.reference_date(),
                Period::Days(lag),
                Bdc::Following,
                false,
            )?;
            Self::try_new(base, new_ref)
        })
    }

    pub fn base(&self) -> &C {
        &self.base
    }

    pub fn new_reference_date(&self) -> Date {
        self.new_reference_date
    }
}

impl<T: Real, C: YieldTermStructure<T>> YieldTermStructure<T> for ShiftedYieldCurve<C> {
    fn reference_date(&self) -> Date {
        self.new_reference_date
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t == 0.0 {
            T::one()
        } else {
            self.base.discount_factor(t)
        }
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        effective_base_zero_rate(&self.base, t)
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        self.base.instantaneous_forward(t)
    }

    fn integration_knots(&self) -> &[f64] {
        self.base.integration_knots()
    }
}

// ============================================================================
// 10. CompositeZeroCurve
// ============================================================================

/// Combines zero yields $z_1(t), z_2(t)$ of two curves via `op(z_1, z_2)` into
/// $D(t) = \exp(-t \cdot z_{\text{comp}}(t))$ (`D(0) = 1`), matching
/// `QuantLib::CompositeZeroYieldStructure` (`ql/termstructures/yield/compositezeroyieldstructure.hpp`).
#[derive(Clone, PartialEq)]
pub struct CompositeZeroCurve<C1, C2, F> {
    curve1: C1,
    curve2: C2,
    op: F,
    compounding: Compounding,
    knots: Vec<f64>,
}

impl<C1, C2, F> std::fmt::Debug for CompositeZeroCurve<C1, C2, F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompositeZeroCurve")
            .field("compounding", &self.compounding)
            .field("knots", &self.knots)
            .finish()
    }
}

fn composite_continuous_zero<T, C1, C2, F>(
    c1: &C1,
    c2: &C2,
    op: &F,
    compounding: Compounding,
    t: f64,
) -> T
where
    T: Real,
    C1: YieldTermStructure<T>,
    C2: YieldTermStructure<T>,
    F: Fn(T, T) -> T,
{
    let z1 = effective_base_zero_rate(c1, t);
    let z2 = effective_base_zero_rate(c2, t);
    match compounding {
        Compounding::Continuous => op(z1, z2),
        Compounding::Compounded(freq) => {
            let m = freq.periods_per_year() as f64;
            let r1 = (z1 / m).exp_m1() * m;
            let r2 = (z2 / m).exp_m1() * m;
            let rc = op(r1, r2);
            let u = rc / m;
            if u.val() <= -1.0 {
                T::from_f64(f64::NAN)
            } else {
                u.ln_1p() * m
            }
        }
        Compounding::Simple => {
            if t.abs() < 1e-12 {
                op(z1, z2)
            } else {
                let r1 = (z1 * t).exp_m1() / t;
                let r2 = (z2 * t).exp_m1() / t;
                let rc = op(r1, r2);
                let u = rc * t;
                if u.val() <= -1.0 {
                    T::from_f64(f64::NAN)
                } else {
                    u.ln_1p() / t
                }
            }
        }
        _ => T::from_f64(f64::NAN),
    }
}

impl<C1, C2, F> CompositeZeroCurve<C1, C2, F> {
    /// Combine continuously compounded zero yields $z_1(t), z_2(t)$ via `op(z_1, z_2)`.
    pub fn try_new<T: Real>(curve1: C1, curve2: C2, op: F) -> Result<Self, YieldAdapterError>
    where
        C1: YieldTermStructure<T>,
        C2: YieldTermStructure<T>,
        F: Fn(T, T) -> T,
    {
        Self::try_with_compounding(curve1, curve2, op, Compounding::Continuous)
    }

    /// Combine zero yields expressed under `compounding` via `op(r_1, r_2)` and convert
    /// back to continuously compounded equivalent zero yield at every maturity `t`.
    pub fn try_with_compounding<T: Real>(
        curve1: C1,
        curve2: C2,
        op: F,
        compounding: Compounding,
    ) -> Result<Self, YieldAdapterError>
    where
        C1: YieldTermStructure<T>,
        C2: YieldTermStructure<T>,
        F: Fn(T, T) -> T,
    {
        TapeScope::rollback_on_err(|| {
            if curve1.reference_date() != curve2.reference_date() {
                return Err(YieldAdapterError::ReferenceDateMismatch {
                    expected: curve1.reference_date(),
                    actual: curve2.reference_date(),
                });
            }
            validate_spread_compounding(compounding)?;
            let knots = merge_knots(curve1.integration_knots(), curve2.integration_knots());
            let z0 = composite_continuous_zero(&curve1, &curve2, &op, compounding, 0.0);
            if !z0.all_lanes_finite() {
                return Err(YieldAdapterError::NonFiniteInput);
            }
            for &knot in &knots {
                let zk = composite_continuous_zero(&curve1, &curve2, &op, compounding, knot);
                if !zk.all_lanes_finite() {
                    return Err(YieldAdapterError::NonFiniteInput);
                }
            }
            Ok(Self {
                curve1,
                curve2,
                op,
                compounding,
                knots,
            })
        })
    }

    pub fn curve1(&self) -> &C1 {
        &self.curve1
    }

    pub fn curve2(&self) -> &C2 {
        &self.curve2
    }

    pub fn compounding(&self) -> Compounding {
        self.compounding
    }
}

impl<T, C1, C2, F> YieldTermStructure<T> for CompositeZeroCurve<C1, C2, F>
where
    T: Real,
    C1: YieldTermStructure<T>,
    C2: YieldTermStructure<T>,
    F: Fn(T, T) -> T + Send + Sync,
{
    fn reference_date(&self) -> Date {
        self.curve1.reference_date()
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t == 0.0 {
            return T::one();
        }
        let z =
            composite_continuous_zero(&self.curve1, &self.curve2, &self.op, self.compounding, t);
        (-z * t).exp()
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        composite_continuous_zero(&self.curve1, &self.curve2, &self.op, self.compounding, t)
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t.abs() < 1e-12 {
            return self.zero_rate(0.0);
        }
        let g = |u: f64| -> T { self.zero_rate(u) * u };
        let idx = self.knots.partition_point(|&k| k <= t);
        let left_knot = if idx == 0 {
            0.0_f64.min(t)
        } else {
            self.knots[idx - 1]
        };
        let right_knot = self.knots.get(idx).copied();
        let base_h = 1e-6 * t.abs().max(1.0);

        if (t - left_knot) > 2.0 * base_h && right_knot.is_none_or(|rk| (rk - t) > 2.0 * base_h) {
            (g(t + base_h) - g(t - base_h)) / (2.0 * base_h)
        } else if right_knot.is_none_or(|rk| (rk - t) > 1e-9) {
            let h = right_knot.map_or(base_h, |rk| base_h.min(0.25 * (rk - t)));
            (g(t) * -3.0 + g(t + h) * 4.0 - g(t + 2.0 * h)) / (2.0 * h)
        } else {
            let h = base_h.min(0.25 * (t - left_knot).max(1e-9));
            (g(t) * 3.0 - g(t - h) * 4.0 + g(t - 2.0 * h)) / (2.0 * h)
        }
    }

    fn integration_knots(&self) -> &[f64] {
        &self.knots
    }
}
