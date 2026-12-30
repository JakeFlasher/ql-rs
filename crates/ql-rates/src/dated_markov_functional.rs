//! One-factor Markov Functional (`MarkovFunctional`) smile short-rate model
//! (Hunt, Kennedy & Pelsser 2000; Caspers 2013) with `MfStateProcess` Gaussian driver,
//! multi-expiry numeraire surface $N(t_i, y_j)$ calibrated to market swaption or caplet
//! smiles, Gauss–Hermite deflated zero-bond rollback, European/Bermudan swaption & caplet
//! valuation, and secondary step-volatility calibration.

use crate::dated_hw_swaption::events::acquired_coupon;
use crate::g2::decay_ratio;
use crate::gaussian_spline::GaussianSpline;
use crate::{
    CashAnnuityModel, DatedBermudanSwaption, DatedSwapIndex, DatedSwapIndexMarket,
    DatedSwaptionSettlement, SwapIndexError,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, try_ift_lift_1d_fallible};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FixedCouponPeriod, RateIndex, RateIndexError,
    SwapValuationDates, TodayFixing, YieldTermStructure,
};
use ql_instruments::{
    DatedIborError, DatedIborSwap, IndexMarket, OvernightCoupon, OvernightCouponError, SwapType,
};
use ql_math::{MathError, probabilist_gauss_hermite, try_brent_solve};
use ql_time::{Date, DayCounter, Frequency, Period, TimeError};
use ql_vol::{
    AdSabrSmile, DEFAULT_KAHALE_MONEYNESS_GRID, KahaleError, KahaleInterpolation,
    KahaleSmileConfig, OptionletError, OptionletModel,
};
use std::collections::BTreeMap;
use thiserror::Error;

const MF_TIME_EPS: f64 = 1e-12;

#[derive(Debug, Error)]
pub enum MarkovFunctionalError {
    #[error("invalid MarkovFunctional step dates, volatilities, or mean reversion")]
    InvalidParameters,
    #[error("invalid MarkovFunctional numerical or smile settings")]
    InvalidSettings,
    #[error("invalid or nonmonotone model/curve date or day-count time")]
    InvalidClock,
    #[error("invalid market smile quote, strike domain, or digital call inversion")]
    InvalidSmile,
    #[error("invalid calibration or pricing instrument terms")]
    InvalidInstrument,
    #[error("secondary step-volatility calibration failed to converge")]
    NoConvergence,
    #[error("non-finite MarkovFunctional numeraire, zero-bond, or payoff value")]
    Numerical,
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    SwapIndex(#[from] SwapIndexError),
    #[error(transparent)]
    Overnight(#[from] OvernightCouponError),
    #[error(transparent)]
    Swap(#[from] DatedIborError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Optionlet(#[from] OptionletError),
    #[error(transparent)]
    Kahale(#[from] KahaleError),
    #[error(transparent)]
    Math(#[from] MathError),
}

fn validate_strike<T: Real>(strike: T) -> Result<(), MarkovFunctionalError> {
    strike
        .all_lanes_finite()
        .then_some(())
        .ok_or(MarkovFunctionalError::InvalidInstrument)
}

fn checked_value<T: Real>(value: T) -> Result<T, MarkovFunctionalError> {
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(MarkovFunctionalError::Numerical)
}

fn intrinsic<T: Real>(forward: T, strike: T, sign: f64) -> Result<T, MarkovFunctionalError> {
    // Validate before the zero floor can mask a non-finite value or derivative.
    Ok(checked_value((forward - strike) * sign)?.max_val(T::zero()))
}

/// Wing extrapolation rule for Gaussian state-grid payoff and deflated-annuity integrals
/// (`MarkovFunctional::ModelSettings::Adjustments`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MfPayoffExtrapolation {
    /// Extend the outer cubic spline piece analytically across $(-\infty, y_{\min}]$ and $[y_{\max}, +\infty)$.
    #[default]
    Cubic,
    /// Constant extrapolation from the endpoint grid values (`ExtrapolatePayoffFlat`).
    Flat,
    /// Truncate payoff integration strictly to $[y_{\min}, y_{\max}]$ (`NoPayoffExtrapolation`).
    None,
}

/// Smile arbitrage-repair pretreatment applied to market calibration slices.
#[derive(Clone, Debug, PartialEq)]
pub enum MfSmilePretreatment {
    /// Query input smile call / digital prices directly without pretreatment (`AdjustNone`).
    None,
    /// Apply Kahale (2004) arbitrage-free $C^1$ interpolation and wing extrapolation (`KahaleSmile`).
    Kahale {
        interpolate_interior: bool,
        exponential_extrapolation: bool,
        delete_arbitrage_points: bool,
        moneyness_checkpoints: Vec<f64>,
    },
}

impl Default for MfSmilePretreatment {
    fn default() -> Self {
        Self::Kahale {
            interpolate_interior: false,
            exponential_extrapolation: true,
            delete_arbitrage_points: false,
            moneyness_checkpoints: Vec::new(),
        }
    }
}

/// Numerical and smile-pretreatment configuration matching `QuantLib::MarkovFunctional::ModelSettings`.
#[derive(Clone, Debug, PartialEq)]
pub struct MfModelSettings {
    /// Half-grid count (`2 * y_grid_points + 1` total state nodes on `[-y_std_devs, +y_std_devs]`).
    pub y_grid_points: usize,
    /// Standardized Gaussian half-width in standard deviations.
    pub y_std_devs: f64,
    /// Order of probabilists' Gauss–Hermite quadrature used in `deflated_zerobond`.
    pub gauss_hermite_points: usize,
    /// Central finite-difference strike gap for digital call prices.
    pub digital_gap: f64,
    /// Brent solver tolerance for inverting digital call prices to swap/IBOR rates.
    pub market_rate_accuracy: f64,
    /// Lower rate bound (relative to `-shift` for shifted-lognormal smiles).
    pub lower_rate_bound: f64,
    /// Upper rate bound for inverted swap/IBOR rates.
    pub upper_rate_bound: f64,
    /// Rescale deflated-annuity integral so total digital probability equals $1$ (`AdjustDigitals`).
    pub adjust_digitals: bool,
    /// Rescale discrete numeraire slice so $\mathbb{E}^{T^*}[1 / N(t_i, y_{t_i})] = P(0, t_i)/P(0, T^*)$ (`AdjustYts`).
    pub adjust_yts: bool,
    /// Tail extrapolation mode for state-space integrals.
    pub payoff_extrapolation: MfPayoffExtrapolation,
    /// Smile arbitrage-repair mode.
    pub smile_pretreatment: MfSmilePretreatment,
    /// Enforce Hyman monotonicity filter on cubic state splines (default `true`, matching QuantLib).
    pub monotonic_spline: bool,
}

impl Default for MfModelSettings {
    fn default() -> Self {
        Self {
            y_grid_points: 64,
            y_std_devs: 7.0,
            gauss_hermite_points: 32,
            digital_gap: 1e-5,
            market_rate_accuracy: 1e-7,
            lower_rate_bound: 0.0,
            upper_rate_bound: 2.0,
            adjust_digitals: false,
            adjust_yts: true,
            payoff_extrapolation: MfPayoffExtrapolation::Cubic,
            smile_pretreatment: MfSmilePretreatment::default(),
            monotonic_spline: true,
        }
    }
}

impl MfModelSettings {
    /// Exact QuantLib `MarkovFunctional::ModelSettings()` defaults (`AdjustYts` disabled).
    pub fn quantlib_default() -> Self {
        Self {
            adjust_yts: false,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<(), MarkovFunctionalError> {
        if !MfStateProcess::<f64>::valid_grid(self.y_std_devs, self.y_grid_points)
            || self.gauss_hermite_points == 0
            || !self.digital_gap.is_finite()
            || self.digital_gap <= 0.0
            || !self.market_rate_accuracy.is_finite()
            || self.market_rate_accuracy <= 0.0
            || !self.lower_rate_bound.is_finite()
            || !self.upper_rate_bound.is_finite()
            || self.lower_rate_bound >= self.upper_rate_bound
        {
            return Err(MarkovFunctionalError::InvalidSettings);
        }
        if matches!(self.smile_pretreatment, MfSmilePretreatment::Kahale { .. })
            && self.lower_rate_bound != 0.0
        {
            return Err(MarkovFunctionalError::InvalidSettings);
        }
        Ok(())
    }

    pub fn with_y_grid_points(mut self, n: usize) -> Self {
        self.y_grid_points = n;
        self
    }
    pub fn with_y_std_devs(mut self, s: f64) -> Self {
        self.y_std_devs = s;
        self
    }
    pub fn with_gauss_hermite_points(mut self, n: usize) -> Self {
        self.gauss_hermite_points = n;
        self
    }
    pub fn with_digital_gap(mut self, d: f64) -> Self {
        self.digital_gap = d;
        self
    }
    pub fn with_market_rate_accuracy(mut self, a: f64) -> Self {
        self.market_rate_accuracy = a;
        self
    }
    pub fn with_rate_bounds(mut self, lower: f64, upper: f64) -> Self {
        self.lower_rate_bound = lower;
        self.upper_rate_bound = upper;
        self
    }
    pub fn with_adjust_digitals(mut self, v: bool) -> Self {
        self.adjust_digitals = v;
        self
    }
    pub fn with_adjust_yts(mut self, v: bool) -> Self {
        self.adjust_yts = v;
        self
    }
    pub fn with_payoff_extrapolation(mut self, p: MfPayoffExtrapolation) -> Self {
        self.payoff_extrapolation = p;
        self
    }
    pub fn with_smile_pretreatment(mut self, s: MfSmilePretreatment) -> Self {
        self.smile_pretreatment = s;
        self
    }
}

/// Market volatility smile specification at a calibration expiry.
#[derive(Clone, Debug, PartialEq)]
pub enum MfSmileSource<T: Real = f64> {
    /// Flat analytical normal (Bachelier) or shifted-lognormal (Black76) volatility.
    Flat {
        model: OptionletModel<T>,
        volatility: T,
    },
    /// Hagan shifted-lognormal or normal SABR smile parameters.
    /// For normal smiles the shifted volatility quote has a lower strike
    /// of 1e-5, as in QuantLib's SabrSmileSection. The Bachelier payoff
    /// and digital spread retain their actual strikes.
    Sabr {
        alpha: T,
        beta: f64,
        nu: T,
        rho: T,
        shift: f64,
        normal: bool,
    },
    /// Sampled shifted-Black volatility smile `(strikes, black_vols)` with displacement `shift >= 0`.
    InterpolatedBlack {
        strikes: Vec<f64>,
        black_vols: Vec<f64>,
        shift: f64,
    },
}

impl<T: Real> MfSmileSource<T> {
    pub fn flat_black(volatility: T) -> Self {
        Self::Flat {
            model: OptionletModel::ShiftedLognormal { shift: T::zero() },
            volatility,
        }
    }

    pub fn flat_shifted_black(volatility: T, shift: T) -> Self {
        Self::Flat {
            model: OptionletModel::ShiftedLognormal { shift },
            volatility,
        }
    }

    pub fn flat_normal(volatility: T) -> Self {
        Self::Flat {
            model: OptionletModel::Normal,
            volatility,
        }
    }

    pub fn sabr_shifted_lognormal(alpha: T, beta: f64, nu: T, rho: T, shift: f64) -> Self {
        Self::Sabr {
            alpha,
            beta,
            nu,
            rho,
            shift,
            normal: false,
        }
    }

    pub fn shift_f64(&self) -> f64 {
        match self {
            Self::Flat { model, .. } => match model {
                OptionletModel::Normal => 0.0,
                OptionletModel::ShiftedLognormal { shift } => shift.val(),
            },
            Self::Sabr { shift, .. } | Self::InterpolatedBlack { shift, .. } => *shift,
        }
    }

    fn shift_ad(&self) -> T {
        match self {
            Self::Flat { model, .. } => match model {
                OptionletModel::Normal => T::zero(),
                OptionletModel::ShiftedLognormal { shift } => *shift,
            },
            Self::Sabr { shift, .. } | Self::InterpolatedBlack { shift, .. } => T::from_f64(*shift),
        }
    }

    fn is_normal(&self) -> bool {
        match self {
            Self::Flat { model, .. } => matches!(model, OptionletModel::Normal),
            Self::Sabr { normal, .. } => *normal,
            Self::InterpolatedBlack { .. } => false,
        }
    }

    fn validate(&self, atm: T) -> Result<(), MarkovFunctionalError> {
        if !atm.all_lanes_finite() {
            return Err(MarkovFunctionalError::InvalidSmile);
        }
        match self {
            Self::Flat { model, volatility } => {
                if !volatility.all_lanes_finite() || volatility.val() <= 0.0 {
                    return Err(MarkovFunctionalError::InvalidSmile);
                }
                if let OptionletModel::ShiftedLognormal { shift } = model
                    && (!shift.all_lanes_finite()
                        || shift.val() < 0.0
                        || (atm + *shift).val() <= 0.0)
                {
                    return Err(MarkovFunctionalError::InvalidSmile);
                }
                Ok(())
            }
            Self::Sabr {
                alpha,
                beta,
                nu,
                rho,
                shift,
                ..
            } => {
                if !alpha.all_lanes_finite()
                    || alpha.val() <= 0.0
                    || !beta.is_finite()
                    || !(0.0..=1.0).contains(beta)
                    || !nu.all_lanes_finite()
                    || nu.val() < 0.0
                    || !rho.all_lanes_finite()
                    || !(-1.0..1.0).contains(&rho.val())
                    || rho.val() <= -1.0
                    || !shift.is_finite()
                    || *shift < 0.0
                    || atm.val() + *shift <= 0.0
                {
                    return Err(MarkovFunctionalError::InvalidSmile);
                }
                Ok(())
            }
            Self::InterpolatedBlack {
                strikes,
                black_vols,
                shift,
            } => {
                if !shift.is_finite()
                    || *shift < 0.0
                    || atm.val() + *shift <= 0.0
                    || strikes.is_empty()
                    || strikes.len() != black_vols.len()
                    || strikes.iter().any(|&k| !k.is_finite() || k + *shift <= 0.0)
                    || strikes.windows(2).any(|w| w[0] >= w[1])
                    || black_vols.iter().any(|&v| !v.is_finite() || v <= 0.0)
                {
                    return Err(MarkovFunctionalError::InvalidSmile);
                }
                Ok(())
            }
        }
    }
}

/// Markov functional Gaussian state process $dx_t = \sigma(t) e^{a t}\,dW_t$ with $x_0 = 0$,
/// matching `QuantLib::MfStateProcess`.
#[derive(Clone, Debug, PartialEq)]
pub struct MfStateProcess<T: Real = f64> {
    reversion: T,
    step_times: Vec<f64>,
    volatilities: Vec<T>,
}

impl<T: Real> MfStateProcess<T> {
    pub fn new(
        reversion: T,
        step_times: Vec<f64>,
        volatilities: Vec<T>,
    ) -> Result<Self, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if volatilities.len() != step_times.len() + 1
                || !reversion.all_lanes_finite()
                || step_times.iter().any(|t| !t.is_finite())
                || step_times.windows(2).any(|w| w[0] >= w[1])
                || volatilities
                    .iter()
                    .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
            {
                return Err(MarkovFunctionalError::InvalidParameters);
            }
            Ok(Self {
                reversion,
                step_times,
                volatilities,
            })
        })
    }

    #[inline]
    pub fn reversion(&self) -> T {
        self.reversion
    }

    #[inline]
    pub fn step_times(&self) -> &[f64] {
        &self.step_times
    }

    #[inline]
    pub fn volatilities(&self) -> &[T] {
        &self.volatilities
    }

    #[inline]
    pub fn x0(&self) -> T {
        T::zero()
    }

    #[inline]
    pub fn drift(&self, _t: f64, _x: T) -> T {
        T::zero()
    }

    /// Piecewise-constant volatility $\sigma(t)$ (`std::upper_bound` right-continuous convention).
    #[inline]
    pub fn diffusion(&self, t: f64) -> T {
        let idx = self
            .step_times
            .partition_point(|&tau| tau <= t)
            .min(self.volatilities.len() - 1);
        self.volatilities[idx]
    }

    #[inline]
    pub fn expectation(&self, _t0: f64, x0: T, _dt: f64) -> T {
        x0
    }

    fn segments(&self, t: f64, dt: f64, mut visit: impl FnMut(T, f64, f64)) {
        if dt <= 0. {
            return;
        }
        let first = self.step_times.partition_point(|&tau| tau <= t);
        let mut elapsed = 0.;
        for k in first..self.volatilities.len() {
            let next = self.step_times.get(k).map_or(dt, |end| (end - t).min(dt));
            if next > elapsed {
                visit(self.volatilities[k], t + elapsed, next - elapsed);
            }
            if next >= dt {
                break;
            }
            elapsed = next;
        }
    }

    /// Exact conditional variance $\operatorname{Var}(x_{t + \Delta t} \mid x_t) = \int_t^{t+\Delta t} \sigma(u)^2 e^{2 a u}\,du$.
    /// Analytic and smooth across $a = 0$ for `f64`, `Dual`, and `Dual2`.
    pub fn variance(&self, t: f64, dt: f64) -> T {
        let mut v = T::zero();
        self.segments(t, dt, |s, lo, h| {
            let exp_lo = (self.reversion * (2. * lo)).exp();
            let integral = exp_lo * (decay_ratio(-self.reversion * (2. * h)) * h);
            v += s * s * integral;
        });
        v
    }

    #[inline]
    pub fn std_deviation(&self, t: f64, dt: f64) -> T {
        if self
            .volatilities
            .iter()
            .any(|s| s.val() != 0. && !(1e-50..=1e50).contains(&s.val()))
        {
            let mut widths = Vec::new();
            self.segments(t, dt, |s, lo, h| {
                let scale = (self.reversion * lo).exp();
                widths.push(s * scale * (decay_ratio(-self.reversion * (2. * h)) * h).sqrt());
            });
            return crate::dated_gsr::gaussian_width(widths);
        }
        let var = self.variance(t, dt);
        if var.val() <= 0.0 {
            T::zero()
        } else {
            var.sqrt()
        }
    }

    fn grid_shape(std_devs: f64, points: usize) -> Option<(usize, f64)> {
        let n = points.checked_mul(2)?.checked_add(1)?;
        std::alloc::Layout::array::<f64>(n).ok()?;
        std::alloc::Layout::array::<T>(n).ok()?;
        let step = std_devs / points as f64;
        (step > 0. && step - std_devs > -std_devs && (step * points as f64).is_finite())
            .then_some((n, step))
    }

    pub(crate) fn valid_grid(std_devs: f64, points: usize) -> bool {
        points >= 2 && Self::grid_shape(std_devs, points).is_some()
    }

    /// Standard unconditional grid `[-std_devs, ..., +std_devs]` of length `2 * grid_points + 1`.
    /// An unrepresentable grid yields no nodes.
    pub fn standard_y_grid(std_devs: f64, grid_points: usize) -> Vec<f64> {
        let Some((_, h)) = Self::grid_shape(std_devs, grid_points) else {
            return Vec::new();
        };
        let gp = grid_points as isize;
        (-gp..=gp).map(|j| j as f64 * h).collect()
    }

    /// Conditional standardized state grid at `big_t` given standardized state `y` at `t`,
    /// matching `QuantLib::Gaussian1dModel::yGrid(stdDevs, gridPoints, T, t, y)`.
    /// An unrepresentable grid yields no nodes.
    pub fn y_grid(&self, std_devs: f64, grid_points: usize, big_t: f64, t: f64, y: T) -> Vec<T> {
        let Some((n, h)) = Self::grid_shape(std_devs, grid_points) else {
            return Vec::new();
        };
        let sd_0_big_t = self.std_deviation(0.0, big_t);
        if sd_0_big_t.val() <= 0.0 {
            return vec![T::zero(); n];
        }
        let gp = grid_points as isize;
        if t < MF_TIME_EPS {
            return (-gp..=gp).map(|j| T::from_f64((j as f64) * h)).collect();
        }
        let sd_0_t = self.std_deviation(0.0, t);
        let sd_t_big_t = self.std_deviation(t, (big_t - t).max(0.0));
        let mean_x = y * sd_0_t;
        (-gp..=gp)
            .map(|j| (mean_x + sd_t_big_t * ((j as f64) * h)) / sd_0_big_t)
            .collect()
    }
}

// =============================================================================
// Calibration Slice Smile Representation
// =============================================================================

#[derive(Clone, Debug)]
struct RawSmileData<T: Real> {
    expiry_time: f64,
    forward: T,
    annuity: T,
    source: MfSmileSource<T>,
}

impl<T: Real> RawSmileData<T> {
    fn map<U: Real>(&self, convert: impl Fn(T) -> U + Copy) -> RawSmileData<U> {
        RawSmileData {
            expiry_time: self.expiry_time,
            forward: convert(self.forward),
            annuity: convert(self.annuity),
            source: map_smile_source(&self.source, convert),
        }
    }

    fn undiscounted_option_ad(&self, strike: T, is_call: bool) -> Result<T, MarkovFunctionalError> {
        use MfSmileSource::*;
        let gap = self.forward - strike;
        let shift = self.source.shift_ad();
        if !self.source.is_normal() && (strike + shift).val() <= 0. {
            return intrinsic(self.forward, strike, if is_call { 1. } else { -1. });
        }
        let (model, vol) = match &self.source {
            Flat { model, volatility } => (*model, *volatility),
            Sabr {
                alpha,
                beta,
                rho,
                nu,
                normal,
                ..
            } => {
                let smile = AdSabrSmile {
                    forward: self.forward + shift,
                    expiry: T::from_f64(self.expiry_time),
                    alpha: *alpha,
                    beta: T::from_f64(*beta),
                    rho: *rho,
                    nu: *nu,
                };
                let k = strike + shift;
                if *normal {
                    let (quote_strike, quote_gap) = if k.val() <= 1e-5 {
                        let floor = T::from_f64(1e-5);
                        (floor, smile.forward - floor)
                    } else {
                        (k, gap)
                    };
                    (
                        OptionletModel::Normal,
                        smile.quantlib_normal_vol_with_difference(quote_strike, quote_gap),
                    )
                } else {
                    (
                        OptionletModel::ShiftedLognormal { shift },
                        smile.vol_with_difference(k, gap),
                    )
                }
            }
            InterpolatedBlack {
                strikes,
                black_vols,
                ..
            } => {
                let i = strikes.partition_point(|&k| k <= strike.val());
                let vol = if i == 0 {
                    T::from_f64(black_vols[0])
                } else if i == strikes.len() {
                    T::from_f64(black_vols[i - 1])
                } else {
                    let w = (strike - strikes[i - 1]) / (strikes[i] - strikes[i - 1]);
                    T::from_f64(black_vols[i - 1]) + w * (black_vols[i] - black_vols[i - 1])
                };
                (OptionletModel::ShiftedLognormal { shift }, vol)
            }
        };
        Ok(model.unit_price_with_difference(
            self.forward,
            strike,
            gap,
            self.expiry_time,
            vol,
            is_call,
        )?)
    }
}

fn build_kahale_pieces_ad<T: Real>(
    raw: &RawSmileData<T>,
    moneyness_grid: Option<&[f64]>,
    interpolate_interior: bool,
    exponential_right_wing: bool,
    delete_arbitrage_points: bool,
    gap: f64,
) -> Result<KahaleInterpolation<T>, MarkovFunctionalError> {
    let shift_t = raw.source.shift_ad();
    let f_s = raw.forward + shift_t;
    let raw_m = moneyness_grid.unwrap_or(&DEFAULT_KAHALE_MONEYNESS_GRID);
    if raw_m.iter().any(|&m| !m.is_finite() || m < 0.) || raw_m.windows(2).any(|p| p[0] >= p[1]) {
        return Err(KahaleError::InvalidInput(
            "moneyness grid must be non-negative and strictly increasing",
        )
        .into());
    }

    let mut strikes = vec![T::zero()];
    let mut calls = vec![f_s];
    for &m in raw_m {
        if m > 0. {
            let k = f_s * m;
            strikes.push(k);
            calls.push(raw.undiscounted_option_ad(k - shift_t, true)?);
        }
    }
    let cfg = KahaleSmileConfig {
        interpolate_interior,
        exponential_right_wing,
        delete_arbitrage_points,
        gap,
        shift: shift_t.val(),
        ..Default::default()
    };
    KahaleInterpolation::fit(strikes, calls, cfg, |k| {
        digital_spread(raw, k - shift_t, gap, T::one(), |k, call| {
            raw.undiscounted_option_ad(k, call)
        })
    })
}

// Evaluate the out-of-the-money spread. Subtracting two deep intrinsic
// values would discard a small tail before the digital inversion.
fn digital_spread<T: Real>(
    raw: &RawSmileData<T>,
    strike: T,
    gap: f64,
    annuity: T,
    price: impl Fn(T, bool) -> Result<T, MarkovFunctionalError>,
) -> Result<T, MarkovFunctionalError> {
    let g = gap.max(strike.val().abs() * 1e-10).max(1e-12);
    let mut left = strike - 0.5 * g;
    if !raw.source.is_normal() && left.val() < -raw.source.shift_f64() {
        left = -raw.source.shift_ad();
    }
    let right = left + g;
    let call = strike.val() >= raw.forward.val();
    let spread = (price(left, call)? - price(right, call)?) / (right - left);
    checked_value(if call { spread } else { annuity + spread })
}

#[derive(Clone, Debug)]
enum PreparedSmile<T: Real> {
    Raw(RawSmileData<T>),
    Kahale {
        raw: RawSmileData<T>,
        grid: KahaleInterpolation<T>,
    },
}

impl<T: Real> PreparedSmile<T> {
    fn raw(&self) -> &RawSmileData<T> {
        match self {
            Self::Raw(r) | Self::Kahale { raw: r, .. } => r,
        }
    }

    fn shift_ad(&self) -> T {
        self.raw().source.shift_ad()
    }

    fn map<U: Real>(&self, convert: impl Fn(T) -> U + Copy) -> PreparedSmile<U> {
        match self {
            Self::Raw(r) => PreparedSmile::Raw(r.map(convert)),
            Self::Kahale { raw, grid } => PreparedSmile::Kahale {
                raw: raw.map(convert),
                grid: grid.map(convert),
            },
        }
    }

    fn option_price_ad(&self, strike: T, is_call: bool) -> Result<T, MarkovFunctionalError> {
        match self {
            Self::Raw(raw) => Ok(raw.annuity * raw.undiscounted_option_ad(strike, is_call)?),
            Self::Kahale { raw, grid } => {
                let shift_t = raw.source.shift_ad();
                let f_s = raw.forward + shift_t;
                let ks = strike + shift_t;
                if ks.val() <= 0.0 {
                    return Ok(raw.annuity
                        * intrinsic(raw.forward, strike, if is_call { 1. } else { -1. })?);
                }
                if let Some(undisc) = grid.price(ks, f_s, is_call) {
                    Ok(raw.annuity * checked_value(undisc)?.max_val(T::zero()))
                } else {
                    Ok(raw.annuity * raw.undiscounted_option_ad(strike, is_call)?)
                }
            }
        }
    }

    /// Central finite-difference digital call price matching `SmileSection::digitalOptionPrice`.
    fn digital_call_ad(&self, strike: T, gap: f64) -> Result<T, MarkovFunctionalError> {
        let raw = self.raw();
        Ok(digital_spread(raw, strike, gap, raw.annuity, |k, call| {
            self.option_price_ad(k, call)
        })?
        .max_val(T::zero()))
    }
}

fn map_smile_source<T: Real, U: Real>(
    src: &MfSmileSource<T>,
    convert: impl Fn(T) -> U,
) -> MfSmileSource<U> {
    match src {
        MfSmileSource::Flat { model, volatility } => MfSmileSource::Flat {
            model: match model {
                OptionletModel::Normal => OptionletModel::Normal,
                OptionletModel::ShiftedLognormal { shift } => OptionletModel::ShiftedLognormal {
                    shift: convert(*shift),
                },
            },
            volatility: convert(*volatility),
        },
        MfSmileSource::Sabr {
            alpha,
            beta,
            nu,
            rho,
            shift,
            normal,
        } => MfSmileSource::Sabr {
            alpha: convert(*alpha),
            beta: *beta,
            nu: convert(*nu),
            rho: convert(*rho),
            shift: *shift,
            normal: *normal,
        },
        MfSmileSource::InterpolatedBlack {
            strikes,
            black_vols,
            shift,
        } => MfSmileSource::InterpolatedBlack {
            strikes: strikes.clone(),
            black_vols: black_vols.clone(),
            shift: *shift,
        },
    }
}

// Convert once per expiry. Brent trials are scalar. At the solved strike,
// differentiate the same finite call spread, including its smile skew.
struct DigitalInverter<'a, T: Real> {
    smile: &'a PreparedSmile<T>,
    primal: PreparedSmile<f64>,
    strike_jet: PreparedSmile<Dual<1>>,
    gap: f64,
    accuracy: f64,
}

impl<'a, T: Real> DigitalInverter<'a, T> {
    fn new(smile: &'a PreparedSmile<T>, settings: &MfModelSettings) -> Self {
        Self {
            smile,
            primal: smile.map(Real::val),
            strike_jet: smile.map(|x| Dual::from_value(x.val())),
            gap: settings.digital_gap,
            accuracy: settings.market_rate_accuracy,
        }
    }

    fn rate(&self, target: T, guess: f64, lo: f64, hi: f64) -> Result<T, MarkovFunctionalError> {
        let gap = self.gap;
        let residual = |k| {
            self.primal
                .digital_call_ad(k, gap)
                .map(|d| d - target.val())
        };
        let guess = guess.clamp(lo, hi);
        let step = 0.01_f64.min(0.25 * (hi - lo));
        let near_lo = (guess - step).max(lo);
        let near_hi = (guess + step).min(hi);
        let (a, b) = if residual(near_lo)? >= 0. && residual(near_hi)? <= 0. {
            (near_lo, near_hi)
        } else {
            (lo, hi)
        };
        let solve = |tol| try_brent_solve(residual, a, b, tol, 200, MarkovFunctionalError::Math);
        let mut root = solve(self.accuracy)?;
        // A tight rate bracket can still sit on the flat side of a steep
        // wing. Resolve the smaller probability tail before lifting the root.
        let tail = target
            .val()
            .min(self.primal.raw().annuity - target.val())
            .max(0.);
        if residual(root)?.abs() > f64::EPSILON.sqrt() * tail {
            root = solve(0.)?;
        }
        // A final Newton step can move the strike by a significant
        // fraction of a narrow smile. Evaluate risk at the reported rate.
        let digital = |k| self.strike_jet.digital_call_ad(Dual::variable(k, 0), gap);
        let trial = digital(root)?;
        let rate = root - (trial.val - target.val()) / trial.d[0];
        if !(lo..=hi).contains(&rate) {
            return Err(MarkovFunctionalError::InvalidSmile);
        }
        if T::derivative_order() == 0 {
            return Ok(T::from_f64(rate));
        }
        let slope = if rate == root {
            trial.d[0]
        } else {
            digital(rate)?.d[0]
        };
        try_ift_lift_1d_fallible(
            rate,
            slope,
            |k| {
                let r = self.smile.digital_call_ad(k, gap)? - target;
                Ok(r - r.val())
            },
            |_| MarkovFunctionalError::InvalidSmile,
        )
    }
}

#[derive(Clone, Debug)]
struct CalibrationPointData<T: Real> {
    expiry: Date,
    expiry_time: f64,
    is_caplet: bool,
    tenor: Period,
    payment_times: Vec<f64>,
    year_fractions: Vec<f64>,
    atm: T,
    market_zero_rate: T,
    annuity: T,
    smile: PreparedSmile<T>,
    min_rate_digital: T,
    max_rate_digital: T,
}

/// Diagnostic row for a MarkovFunctional smile calibration slice.
#[derive(Clone, Debug, PartialEq)]
pub struct MfCalibrationSliceDiagnostics<T: Real = f64> {
    pub expiry: Date,
    pub tenor: Period,
    pub is_caplet: bool,
    pub atm_rate: T,
    pub annuity: T,
    pub market_zero_rate: T,
    pub model_zero_rate: T,
    pub yts_adjustment_factor: T,
    pub digitals_adjustment_factor: T,
}

/// Calibration instrument for secondary step-volatility fitting on [`DatedMarkovFunctional`].
#[derive(Clone, Debug)]
pub enum MfCalibrationInstrument<T: Real = f64> {
    /// European swaption calibration target with market volatility quote.
    Swaption {
        swap: DatedIborSwap,
        expiry: Date,
        strike: Option<T>,
        quote_model: OptionletModel<T>,
        volatility: T,
    },
    /// European IBOR caplet calibration target with market volatility quote.
    Caplet {
        fixing_date: Date,
        index: RateIndex,
        strike: Option<T>,
        quote_model: OptionletModel<T>,
        volatility: T,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct MfCalibrationRow<T: Real = f64> {
    pub expiry: Date,
    pub market_value: T,
    pub model_value: T,
    pub residual: T,
}

#[derive(Clone, Debug)]
pub struct DatedMarkovFunctionalCalibrationResult {
    pub model: DatedMarkovFunctional<f64>,
    pub calibrated_volatilities: Vec<f64>,
    pub rows: Vec<MfCalibrationRow<f64>>,
    pub rmse: f64,
    pub iterations: usize,
}

/// Genuine 1-factor Markov Functional short-rate model (`QuantLib::MarkovFunctional`)
/// with exact `MfStateProcess` Gaussian driver, backward-inducted multi-expiry numeraire
/// surface $N(t_i, y_j)$, Gauss–Hermite zero-bond reconstruction, and swaption/caplet pricing.
#[derive(Clone, Debug)]
pub struct DatedMarkovFunctional<T: Real = f64> {
    reference_date: Date,
    model_clock: DayCounter,
    state_process: MfStateProcess<T>,
    step_dates: Vec<Date>,
    settings: MfModelSettings,
    numeraire_date: Date,
    numeraire_time: f64,
    /// `[0.0, t_1, ..., t_M, T*]`
    times: Vec<f64>,
    /// Discount factors `P(0, t)` at `times` on the model's initial curve.
    time_discounts: Vec<T>,
    /// Discount knots `(t, P(0, t))` for continuous/dated evaluation on the model curve.
    curve_log_df_spline: crate::dated_markov_functional::LinearCurveCache<T>,
    /// Standardized state grid `[-y_std_devs, ..., +y_std_devs]` of length `2 * y_grid_points + 1`.
    y_grid: Vec<f64>,
    /// Probabilists' Gauss–Hermite nodes and weights for `deflated_zerobond`.
    gh_nodes: Vec<f64>,
    gh_weights: Vec<f64>,
    /// Normalized discrete numeraire rows `n(t_k, y_j) = N(t_k, y_j) * P(0, t_k) / P(0, T*)`.
    discrete_numeraire: Vec<Vec<T>>,
    numeraire_splines: Vec<GaussianSpline<T>>,
    calibration_points: Vec<CalibrationPointData<T>>,
    yts_adjustment_factors: Vec<T>,
    digitals_adjustment_factors: Vec<T>,
    swap_index: Option<DatedSwapIndex>,
    ibor_index: RateIndex,
}

#[derive(Clone, Debug)]
struct LinearCurveCache<T: Real> {
    times: Vec<f64>,
    log_dfs: Vec<T>,
}

impl<T: Real> LinearCurveCache<T> {
    fn from_curve<C: YieldTermStructure<T> + ?Sized>(
        curve: &C,
        clock: &DayCounter,
        extra_dates: &[Date],
        max_time: f64,
    ) -> Result<Self, MarkovFunctionalError> {
        let origin = curve.reference_date();
        let disc = CashflowDiscount::new(curve, clock, origin)?;
        let mut pts: Vec<(f64, T)> = Vec::new();
        pts.push((0.0, T::zero()));
        for &kt in curve.integration_knots() {
            if kt.is_finite() && kt > 0.0 {
                let df = curve.discount_factor(kt);
                if df.val() > 0.0 && df.all_lanes_finite() {
                    pts.push((kt, df.ln()));
                }
            }
        }
        for &d in extra_dates {
            if d > origin {
                let t = clock.year_fraction(origin, d, None, None);
                if t.is_finite() && t > 0.0 {
                    let df = disc.at(d)?;
                    pts.push((t, df.ln()));
                }
            }
        }
        let n_uniform = 64;
        for k in 1..=n_uniform {
            let t = max_time * (k as f64) / (n_uniform as f64);
            let df = curve.discount_factor(t);
            if df.val() > 0.0 && df.all_lanes_finite() {
                pts.push((t, df.ln()));
            }
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        pts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-13);
        Ok(Self {
            times: pts.iter().map(|p| p.0).collect(),
            log_dfs: pts.iter().map(|p| p.1).collect(),
        })
    }

    fn discount(&self, t: f64) -> T {
        if t <= 0.0 || self.times.len() < 2 {
            return T::one();
        }
        let n = self.times.len();
        if t >= self.times[n - 1] {
            let slope = self.log_dfs[n - 1] / self.times[n - 1];
            return (slope * t).exp();
        }
        let idx = self
            .times
            .partition_point(|&x| x <= t)
            .saturating_sub(1)
            .min(n - 2);
        let h = self.times[idx + 1] - self.times[idx];
        if h <= 0.0 {
            return self.log_dfs[idx].exp();
        }
        let w = (t - self.times[idx]) / h;
        (self.log_dfs[idx] + (self.log_dfs[idx + 1] - self.log_dfs[idx]) * w).exp()
    }
}

impl<T: Real> DatedMarkovFunctional<T> {
    /// Construct a swaption-smile-calibrated `DatedMarkovFunctional` model from a volatility
    /// lookup closure `(expiry, tenor, atm_forward) -> MfSmileSource<T>`.
    ///
    /// When `complete_intermediate_dates` is `true` (QuantLib default), intermediate swap
    /// payment dates strictly before $T^*$ are automatically added to the numeraire schedule
    /// using coterminal swaptions, matching `MarkovFunctional::initialize()`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_swaption_surface<C: YieldTermStructure<T> + ?Sized>(
        curve: &C,
        model_clock: DayCounter,
        reversion: T,
        step_dates: Vec<Date>,
        volatilities: Vec<T>,
        swaption_expiries: &[Date],
        swaption_tenors: &[Period],
        swap_index: &DatedSwapIndex,
        settings: MfModelSettings,
        complete_intermediate_dates: bool,
        mut smile_lookup: impl FnMut(Date, Period, T) -> Result<MfSmileSource<T>, MarkovFunctionalError>,
    ) -> Result<Self, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            settings.validate()?;
            if swaption_expiries.is_empty() || swaption_expiries.len() != swaption_tenors.len() {
                return Err(MarkovFunctionalError::InvalidInstrument);
            }
            let origin = curve.reference_date();
            let step_times = validate_step_dates(origin, &model_clock, &step_dates)?;
            let state_process = MfStateProcess::new(reversion, step_times, volatilities)?;

            let mut raw_map: BTreeMap<Date, (Period, Vec<Date>, Vec<f64>)> = BTreeMap::new();
            for (&exp, &ten) in swaption_expiries.iter().zip(swaption_tenors) {
                if exp <= origin || raw_map.contains_key(&exp) {
                    return Err(MarkovFunctionalError::InvalidInstrument);
                }
                let (pay_dates, yfs) = make_swaption_schedule_point(swap_index, exp, ten)?;
                raw_map.insert(exp, (ten, pay_dates, yfs));
            }

            let mut numeraire_date = raw_map
                .values()
                .filter_map(|v| v.1.last().copied())
                .max()
                .ok_or(MarkovFunctionalError::InvalidInstrument)?;

            if complete_intermediate_dates {
                loop {
                    let mut numeraire_known = numeraire_date;
                    let mut done = true;
                    let snapshot: Vec<(Date, Vec<Date>)> = raw_map
                        .iter()
                        .rev()
                        .map(|(&e, v)| (e, v.1.clone()))
                        .collect();
                    for (idx_rev, (exp, pay_dates)) in snapshot.iter().enumerate() {
                        if let Some(&back) = pay_dates.last()
                            && back > numeraire_date
                        {
                            numeraire_date = back;
                            numeraire_known = back;
                            done = idx_rev == 0;
                        }
                        if !done {
                            break;
                        }
                        for &pd in pay_dates.iter().rev() {
                            if pd < numeraire_known && !raw_map.contains_key(&pd) {
                                let days = (numeraire_known - pd).max(1) as f64;
                                let mut months = ((days / 365.25) * 12.0).floor().max(1.0) as i32;
                                loop {
                                    let swap =
                                        swap_index.underlying_swap(pd, Period::Months(months))?;
                                    let mat = swap
                                        .fixed_leg()
                                        .last()
                                        .ok_or(MarkovFunctionalError::InvalidInstrument)?
                                        .payment_date;
                                    if mat >= numeraire_known || months >= 720 {
                                        break;
                                    }
                                    months += 1;
                                }
                                let ten = Period::Months(months);
                                let (pds, yfs) = make_swaption_schedule_point(swap_index, pd, ten)?;
                                raw_map.insert(pd, (ten, pds, yfs));
                                done = false;
                                break;
                            }
                        }
                        if done {
                            numeraire_known = *exp;
                        } else {
                            break;
                        }
                    }
                    if done {
                        break;
                    }
                }
            }

            let disc = CashflowDiscount::new(curve, &model_clock, origin)?;
            let mut points = Vec::with_capacity(raw_map.len());
            let mut all_dates = vec![numeraire_date];
            all_dates.extend(step_dates.iter().copied());

            for (exp, (ten, pay_dates, yfs)) in raw_map {
                all_dates.push(exp);
                all_dates.extend(pay_dates.iter().copied());
                let exp_time = time_pos(origin, &model_clock, exp)?;
                let mut pay_times = Vec::with_capacity(pay_dates.len());
                let mut annuity = T::zero();
                for (&pd, &yf) in pay_dates.iter().zip(&yfs) {
                    pay_times.push(time_pos(origin, &model_clock, pd)?);
                    annuity += disc.at(pd)? * yf;
                }
                if annuity.val() <= 0.0 || !annuity.all_lanes_finite() {
                    return Err(MarkovFunctionalError::Numerical);
                }
                let last_pay = *pay_dates.last().unwrap();
                let (atm, market_zero_rate) = calibration_rates(
                    curve,
                    exp_time,
                    disc.at(exp)?,
                    *pay_times.last().unwrap(),
                    disc.at(last_pay)?,
                    annuity,
                )?;
                let src = smile_lookup(exp, ten, atm)?;
                let (smile, min_dig, max_dig) =
                    prepare_calibration_smile(exp_time, atm, annuity, src, &settings)?;
                points.push(CalibrationPointData {
                    expiry: exp,
                    expiry_time: exp_time,
                    is_caplet: false,
                    tenor: ten,
                    payment_times: pay_times,
                    year_fractions: yfs,
                    atm,
                    market_zero_rate,
                    annuity,
                    smile,
                    min_rate_digital: min_dig,
                    max_rate_digital: max_dig,
                });
            }

            Self::assemble(
                curve,
                model_clock,
                state_process,
                step_dates,
                settings,
                numeraire_date,
                points,
                &all_dates,
                Some(swap_index.clone()),
                (*swap_index.terms().ibor_index).clone(),
            )
        })
    }

    /// Construct a swaption-smile-calibrated `DatedMarkovFunctional` from explicit `(expiry, tenor, smile)` tuples.
    #[allow(clippy::too_many_arguments)]
    pub fn from_swaption_smiles<C: YieldTermStructure<T> + ?Sized>(
        curve: &C,
        model_clock: DayCounter,
        reversion: T,
        step_dates: Vec<Date>,
        volatilities: Vec<T>,
        slices: &[(Date, Period, MfSmileSource<T>)],
        swap_index: &DatedSwapIndex,
        settings: MfModelSettings,
    ) -> Result<Self, MarkovFunctionalError> {
        let expiries: Vec<Date> = slices.iter().map(|s| s.0).collect();
        let tenors: Vec<Period> = slices.iter().map(|s| s.1).collect();
        Self::from_swaption_surface(
            curve,
            model_clock,
            reversion,
            step_dates,
            volatilities,
            &expiries,
            &tenors,
            swap_index,
            settings,
            false,
            |exp, _ten, _atm| {
                slices
                    .iter()
                    .find(|s| s.0 == exp)
                    .map(|s| s.2.clone())
                    .ok_or(MarkovFunctionalError::InvalidInstrument)
            },
        )
    }

    /// Construct an IBOR caplet-smile-calibrated `DatedMarkovFunctional` from a caplet smile lookup
    /// `(expiry, atm_forward) -> MfSmileSource<T>`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_caplet_surface<C: YieldTermStructure<T> + ?Sized>(
        curve: &C,
        model_clock: DayCounter,
        reversion: T,
        step_dates: Vec<Date>,
        volatilities: Vec<T>,
        caplet_expiries: &[Date],
        ibor_index: &RateIndex,
        settings: MfModelSettings,
        complete_intermediate_dates: bool,
        mut smile_lookup: impl FnMut(Date, T) -> Result<MfSmileSource<T>, MarkovFunctionalError>,
    ) -> Result<Self, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            settings.validate()?;
            if caplet_expiries.is_empty() || ibor_index.is_overnight() {
                return Err(MarkovFunctionalError::InvalidInstrument);
            }
            let origin = curve.reference_date();
            let step_times = validate_step_dates(origin, &model_clock, &step_dates)?;
            let state_process = MfStateProcess::new(reversion, step_times, volatilities)?;

            let mut raw_map: BTreeMap<Date, (Date, f64)> = BTreeMap::new();
            for &exp in caplet_expiries {
                if exp <= origin || raw_map.contains_key(&exp) {
                    return Err(MarkovFunctionalError::InvalidInstrument);
                }
                raw_map.insert(exp, make_caplet_schedule_point(ibor_index, exp)?);
            }

            let mut numeraire_date = raw_map
                .values()
                .map(|v| v.0)
                .max()
                .ok_or(MarkovFunctionalError::InvalidInstrument)?;

            if complete_intermediate_dates {
                loop {
                    let mut numeraire_known = numeraire_date;
                    let mut done = true;
                    let snapshot: Vec<(Date, Date)> =
                        raw_map.iter().rev().map(|(&e, &(pd, _))| (e, pd)).collect();
                    for (idx_rev, &(exp, pd)) in snapshot.iter().enumerate() {
                        if pd > numeraire_date {
                            numeraire_date = pd;
                            numeraire_known = pd;
                            done = idx_rev == 0;
                        }
                        if !done {
                            break;
                        }
                        if pd < numeraire_known && !raw_map.contains_key(&pd) {
                            raw_map.insert(pd, make_caplet_schedule_point(ibor_index, pd)?);
                            done = false;
                            break;
                        }
                        numeraire_known = exp;
                    }
                    if done {
                        break;
                    }
                }
            }

            let disc = CashflowDiscount::new(curve, &model_clock, origin)?;
            let mut points = Vec::with_capacity(raw_map.len());
            let mut all_dates = vec![numeraire_date];
            all_dates.extend(step_dates.iter().copied());

            for (exp, (end_date, yf)) in raw_map {
                all_dates.push(exp);
                all_dates.push(end_date);
                let exp_time = time_pos(origin, &model_clock, exp)?;
                let pay_time = time_pos(origin, &model_clock, end_date)?;
                let end_discount = disc.at(end_date)?;
                let annuity = end_discount * yf;
                if annuity.val() <= 0.0 || !annuity.all_lanes_finite() {
                    return Err(MarkovFunctionalError::Numerical);
                }
                let (atm, market_zero_rate) = calibration_rates(
                    curve,
                    exp_time,
                    disc.at(exp)?,
                    pay_time,
                    end_discount,
                    annuity,
                )?;
                let src = smile_lookup(exp, atm)?;
                let (smile, min_dig, max_dig) =
                    prepare_calibration_smile(exp_time, atm, annuity, src, &settings)?;
                points.push(CalibrationPointData {
                    expiry: exp,
                    expiry_time: exp_time,
                    is_caplet: true,
                    tenor: ibor_index.tenor(),
                    payment_times: vec![pay_time],
                    year_fractions: vec![yf],
                    atm,
                    market_zero_rate,
                    annuity,
                    smile,
                    min_rate_digital: min_dig,
                    max_rate_digital: max_dig,
                });
            }

            Self::assemble(
                curve,
                model_clock,
                state_process,
                step_dates,
                settings,
                numeraire_date,
                points,
                &all_dates,
                None,
                ibor_index.clone(),
            )
        })
    }

    /// Construct an IBOR caplet-smile-calibrated `DatedMarkovFunctional` from explicit `(expiry, smile)` pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn from_caplet_smiles<C: YieldTermStructure<T> + ?Sized>(
        curve: &C,
        model_clock: DayCounter,
        reversion: T,
        step_dates: Vec<Date>,
        volatilities: Vec<T>,
        slices: &[(Date, MfSmileSource<T>)],
        ibor_index: &RateIndex,
        settings: MfModelSettings,
    ) -> Result<Self, MarkovFunctionalError> {
        let expiries: Vec<Date> = slices.iter().map(|s| s.0).collect();
        Self::from_caplet_surface(
            curve,
            model_clock,
            reversion,
            step_dates,
            volatilities,
            &expiries,
            ibor_index,
            settings,
            false,
            |exp, _atm| {
                slices
                    .iter()
                    .find(|s| s.0 == exp)
                    .map(|s| s.1.clone())
                    .ok_or(MarkovFunctionalError::InvalidInstrument)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble<C: YieldTermStructure<T> + ?Sized>(
        curve: &C,
        model_clock: DayCounter,
        state_process: MfStateProcess<T>,
        step_dates: Vec<Date>,
        settings: MfModelSettings,
        numeraire_date: Date,
        points: Vec<CalibrationPointData<T>>,
        all_dates: &[Date],
        swap_index: Option<DatedSwapIndex>,
        ibor_index: RateIndex,
    ) -> Result<Self, MarkovFunctionalError> {
        let origin = curve.reference_date();
        let disc = CashflowDiscount::new(curve, &model_clock, origin)?;
        let numeraire_time = time_pos(origin, &model_clock, numeraire_date)?;

        let mut times = Vec::with_capacity(points.len() + 2);
        let mut time_discounts = Vec::with_capacity(points.len() + 2);
        times.push(0.0);
        time_discounts.push(T::one());
        for p in &points {
            if p.expiry_time <= *times.last().unwrap() || p.expiry_time > numeraire_time {
                return Err(MarkovFunctionalError::InvalidClock);
            }
            times.push(p.expiry_time);
            time_discounts.push(disc.at(p.expiry)?);
        }
        times.push(numeraire_time);
        time_discounts.push(disc.at(numeraire_date)?);

        let curve_log_df_spline =
            LinearCurveCache::from_curve(curve, &model_clock, all_dates, numeraire_time + 1.0)?;

        if !MfStateProcess::<T>::valid_grid(settings.y_std_devs, settings.y_grid_points) {
            return Err(MarkovFunctionalError::InvalidSettings);
        }
        let y_grid =
            MfStateProcess::<T>::standard_y_grid(settings.y_std_devs, settings.y_grid_points);
        let gh_rule = probabilist_gauss_hermite(settings.gauss_hermite_points)?;
        let gh_nodes = gh_rule.nodes().to_vec();
        let gh_weights = gh_rule.weights().to_vec();

        let n_rows = times.len();
        let n_y = y_grid.len();
        let ones = vec![T::one(); n_y];
        let default_spline = GaussianSpline::new(&y_grid, &ones, settings.monotonic_spline);
        let discrete_numeraire = vec![ones; n_rows];
        let numeraire_splines = vec![default_spline; n_rows];

        let mut model = Self {
            reference_date: origin,
            model_clock,
            state_process,
            step_dates,
            settings,
            numeraire_date,
            numeraire_time,
            times,
            time_discounts,
            curve_log_df_spline,
            y_grid,
            gh_nodes,
            gh_weights,
            discrete_numeraire,
            numeraire_splines,
            calibration_points: points,
            yts_adjustment_factors: Vec::new(),
            digitals_adjustment_factors: Vec::new(),
            swap_index,
            ibor_index,
        };
        model.tabulate_numeraire()?;
        Ok(model)
    }

    /// Rebuild the multi-expiry numeraire surface for a new piecewise volatility vector.
    pub fn with_volatilities(&self, volatilities: Vec<T>) -> Result<Self, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let sp = MfStateProcess::new(
                self.state_process.reversion,
                self.state_process.step_times.clone(),
                volatilities,
            )?;
            let mut out = self.clone();
            out.state_process = sp;
            // A payment between expiries can interpolate from the row
            // being rebuilt. Start there with the same unit spline as a fresh model.
            out.numeraire_splines
                .fill(self.numeraire_splines[0].clone());
            out.tabulate_numeraire()?;
            Ok(out)
        })
    }

    /// Backward-induct the multi-expiry numeraire surface $N(t_i, y_j)$ from $T^*$ (`times.last()`),
    /// matching `MarkovFunctional::updateNumeraireTabulation()`.
    fn tabulate_numeraire(&mut self) -> Result<(), MarkovFunctionalError> {
        let n_y = self.y_grid.len();
        let n_pts = self.calibration_points.len();
        let numeraire0 = *self.time_discounts.last().unwrap();

        let mut yts_adj = vec![T::one(); n_pts];
        let mut dig_adj = vec![T::one(); n_pts];

        // Work strictly backward from latest expiry t_M down to t_1!
        for pt_idx in (0..n_pts).rev() {
            let row_idx = pt_idx + 1;
            let t_exp = self.times[row_idx];
            let normalization = self.time_discounts[row_idx] / numeraire0;

            let mut deflated_annuities = vec![T::zero(); n_y];
            let mut deflated_final = vec![T::zero(); n_y];
            let n_pay = self.calibration_points[pt_idx].payment_times.len();
            for k in 0..n_pay {
                let t_pay = self.calibration_points[pt_idx].payment_times[k];
                let yf = self.calibration_points[pt_idx].year_fractions[k];
                deflated_final = self.deflated_zerobond_grid(t_exp, t_pay)?;
                for j in 0..n_y {
                    deflated_annuities[j] += deflated_final[j] * yf;
                }
            }

            let annuity_spline = GaussianSpline::new(
                &self.y_grid,
                &deflated_annuities,
                self.settings.monotonic_spline,
            );

            let cp = &self.calibration_points[pt_idx];
            let inverse = DigitalInverter::new(&cp.smile, &self.settings);
            let lo_bound_t = T::from_f64(self.settings.lower_rate_bound) - cp.smile.shift_ad();
            let lo_bound = lo_bound_t.val();
            let hi_bound = self.settings.upper_rate_bound;
            if !lo_bound_t.all_lanes_finite() || lo_bound >= hi_bound {
                return Err(MarkovFunctionalError::InvalidSettings);
            }

            // The adjustment only needs the total mass in the first pass.
            let mut masses = Vec::with_capacity(n_y);
            for j in (0..n_y).rev() {
                let integral = checked_value(
                    annuity_spline.interval_or_right_tail(j, self.settings.payoff_extrapolation),
                )?;
                let mass = if integral.val() < 0. {
                    T::zero()
                } else {
                    integral * numeraire0
                };
                masses.push(mass);
            }
            if self.settings.adjust_digitals {
                let total = checked_value(masses.iter().copied().fold(T::zero(), |x, y| x + y))?;
                if total.val() > 0. {
                    dig_adj[pt_idx] = checked_value(cp.annuity / total)?;
                }
            }
            let mut new_row = vec![T::one(); n_y];
            let mut digital = T::zero();
            let mut prev_rate = T::from_f64(0.5 * hi_bound);
            for (j, mass) in (0..n_y).rev().zip(masses) {
                digital = checked_value(digital + mass * dig_adj[pt_idx])?;
                let rate = if digital.val() >= cp.min_rate_digital.val() {
                    lo_bound_t
                } else if digital.val() <= cp.max_rate_digital.val() {
                    T::from_f64(hi_bound)
                } else {
                    let solved = inverse.rate(digital, prev_rate.val(), lo_bound, hi_bound)?;
                    if j < n_y - 1 && solved.val() > prev_rate.val() {
                        prev_rate
                    } else {
                        solved
                    }
                };
                prev_rate = rate;
                let denom = checked_value(rate * deflated_annuities[j] + deflated_final[j])?
                    .max_val(T::from_f64(1e-6));
                let val = checked_value((T::one() / denom) * normalization)?;
                if val.val() <= 0. {
                    return Err(MarkovFunctionalError::Numerical);
                }
                new_row[j] = val;
            }

            self.discrete_numeraire[row_idx] = new_row;
            self.numeraire_splines[row_idx] = GaussianSpline::new(
                &self.y_grid,
                &self.discrete_numeraire[row_idx],
                self.settings.monotonic_spline,
            );

            if self.settings.adjust_yts {
                let model_deflated = self.deflated_zerobond_scalar_unchecked(0.0, t_exp, T::zero());
                let factor = model_deflated / normalization;
                if !factor.all_lanes_finite() || factor.val() <= 0.0 {
                    return Err(MarkovFunctionalError::Numerical);
                }
                for v in &mut self.discrete_numeraire[row_idx] {
                    *v *= factor;
                }
                self.numeraire_splines[row_idx] = GaussianSpline::new(
                    &self.y_grid,
                    &self.discrete_numeraire[row_idx],
                    self.settings.monotonic_spline,
                );
                yts_adj[pt_idx] = factor;
            }
        }

        self.yts_adjustment_factors = yts_adj;
        self.digitals_adjustment_factors = dig_adj;
        Ok(())
    }

    #[inline]
    fn model_curve_discount(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::one();
        }
        for (&tk, &dfk) in self.times.iter().zip(&self.time_discounts) {
            if (t - tk).abs() <= 1e-13 {
                return dfk;
            }
        }
        self.curve_log_df_spline.discount(t)
    }

    #[inline]
    fn numeraire_model_curve_scalar(&self, t: f64, y: T) -> T {
        let p0_t_star = *self.time_discounts.last().unwrap();
        if t < MF_TIME_EPS {
            return p0_t_star;
        }
        let inv_norm = p0_t_star / self.model_curve_discount(t);
        if t >= self.numeraire_time {
            // For T >= T*, normalized numeraire is 1.0 (N(T, y) = P(0, T*) / P(0, T) for T >= T*).
            return inv_norm;
        }
        let i = self
            .times
            .partition_point(|&tau| tau <= t)
            .clamp(1, self.times.len() - 1);
        let ta = self.times[i - 1];
        let tb = self.times[i];
        let dt = tb - ta;
        let na = self.numeraire_splines[i - 1].eval_flat(y);
        if (t - ta).abs() <= 1e-14 || dt <= 1e-15 {
            return inv_norm * na;
        }
        let nb = self.numeraire_splines[i].eval_flat(y);
        inv_norm * dt / (T::from_f64(t - ta) / nb + T::from_f64(tb - t) / na)
    }

    #[inline]
    fn numeraire_model_curve_jet(&self, t: f64, y: T) -> (T, T, f64) {
        let p0_t_star = *self.time_discounts.last().unwrap();
        if t < MF_TIME_EPS {
            return (p0_t_star, T::zero(), 0.0);
        }
        let inv_norm = p0_t_star / self.model_curve_discount(t);
        if t >= self.numeraire_time {
            return (inv_norm, T::zero(), 0.0);
        }
        let i = self
            .times
            .partition_point(|&tau| tau <= t)
            .clamp(1, self.times.len() - 1);
        let ta = self.times[i - 1];
        let tb = self.times[i];
        let dt = tb - ta;
        let (na, na_y, na_yy) = self.numeraire_splines[i - 1].eval_flat_jet(y);
        if (t - ta).abs() <= 1e-14 || dt <= 1e-15 {
            return (inv_norm * na, inv_norm * na_y, inv_norm.val() * na_yy);
        }
        let (nb, nb_y, nb_yy) = self.numeraire_splines[i].eval_flat_jet(y);
        let w_b = t - ta;
        let w_a = tb - t;
        let inv_recip = |w: f64, u: T, u_y: T, u_yy: f64| -> (T, T, f64) {
            let wt = T::from_f64(w);
            let r = wt / u;
            let r_y = -(wt * u_y) / (u * u);
            let uv = u.val();
            let uyv = u_y.val();
            let r_yy = w * (2.0 * uyv * uyv - uv * u_yy) / (uv * uv * uv);
            (r, r_y, r_yy)
        };
        let (rb, rb_y, rb_yy) = inv_recip(w_b, nb, nb_y, nb_yy);
        let (ra, ra_y, ra_yy) = inv_recip(w_a, na, na_y, na_yy);
        let d = rb + ra;
        let d_y = rb_y + ra_y;
        let d_yy = rb_yy + ra_yy;
        let c = inv_norm * dt;
        let n = c / d;
        let n_y = -(c * d_y) / (d * d);
        let dv = d.val();
        let dyv = d_y.val();
        let n_yy = c.val() * (2.0 * dyv * dyv - dv * d_yy) / (dv * dv * dv);
        (n, n_y, n_yy)
    }

    #[inline]
    fn deflated_zerobond_jet(&self, t: f64, big_t: f64, y: T) -> (T, T, f64) {
        if big_t <= t {
            let (n, n_y, n_yy) = self.numeraire_model_curve_jet(t, y);
            let inv = T::one() / n;
            let inv_y = -n_y / (n * n);
            let nv = n.val();
            let nyv = n_y.val();
            let inv_yy = (2.0 * nyv * nyv - nv * n_yy) / (nv * nv * nv);
            return (inv, inv_y, inv_yy);
        }
        let sd_0_big_t = self.state_process.std_deviation(0.0, big_t);
        if sd_0_big_t.val() <= 0.0 {
            return (
                T::one() / self.numeraire_model_curve_scalar(big_t, T::zero()),
                T::zero(),
                0.0,
            );
        }
        let sd_0_t = self.state_process.std_deviation(0.0, t);
        let sd_t_big_t = self.state_process.std_deviation(t, big_t - t);
        let scale = sd_0_t / sd_0_big_t;
        let scale_v2 = scale.val() * scale.val();
        let base = y * sd_0_t;
        let mut sum = T::zero();
        let mut sum_y = T::zero();
        let mut sum_yy = 0.0;
        for (&xh, &wh) in self.gh_nodes.iter().zip(&self.gh_weights) {
            let ya = (base + sd_t_big_t * xh) / sd_0_big_t;
            let (num, num_y, num_yy) = self.numeraire_model_curve_jet(big_t, ya);
            let wt = T::from_f64(wh);
            sum += wt / num;
            sum_y -= wt * num_y * scale / (num * num);
            let nv = num.val();
            let nyv = num_y.val();
            sum_yy += wh * (2.0 * nyv * nyv - nv * num_yy) / (nv * nv * nv) * scale_v2;
        }
        (sum, sum_y, sum_yy)
    }

    fn deflated_zerobond_grid(&self, t: f64, big_t: f64) -> Result<Vec<T>, MarkovFunctionalError> {
        let n_y = self.y_grid.len();
        let sd_0_t = self.state_process.std_deviation(0.0, t);
        let sd_0_big_t = self.state_process.std_deviation(0.0, big_t);
        let sd_t_big_t = self.state_process.std_deviation(t, (big_t - t).max(0.0));

        let mut out = Vec::with_capacity(n_y);
        if sd_0_big_t.val() <= 0.0 {
            let inv_n = T::one() / self.numeraire_model_curve_scalar(big_t, T::zero());
            out.resize(n_y, inv_n);
            return Ok(out);
        }
        for &yj in &self.y_grid {
            let mut sum = T::zero();
            let base = sd_0_t * yj;
            for (&xh, &wh) in self.gh_nodes.iter().zip(&self.gh_weights) {
                let ya = (base + sd_t_big_t * xh) / sd_0_big_t;
                let num = self.numeraire_model_curve_scalar(big_t, ya);
                sum += T::from_f64(wh) / num;
            }
            if !sum.all_lanes_finite() {
                return Err(MarkovFunctionalError::Numerical);
            }
            out.push(sum);
        }
        Ok(out)
    }

    #[inline]
    fn deflated_zerobond_scalar_unchecked(&self, t: f64, big_t: f64, y: T) -> T {
        if big_t <= t {
            return T::one() / self.numeraire_model_curve_scalar(t, y);
        }
        let sd_0_big_t = self.state_process.std_deviation(0.0, big_t);
        if sd_0_big_t.val() <= 0.0 {
            return T::one() / self.numeraire_model_curve_scalar(big_t, T::zero());
        }
        let sd_0_t = self.state_process.std_deviation(0.0, t);
        let sd_t_big_t = self.state_process.std_deviation(t, big_t - t);
        let base = y * sd_0_t;
        let mut sum = T::zero();
        for (&xh, &wh) in self.gh_nodes.iter().zip(&self.gh_weights) {
            let ya = (base + sd_t_big_t * xh) / sd_0_big_t;
            sum += T::from_f64(wh) / self.numeraire_model_curve_scalar(big_t, ya);
        }
        sum
    }

    // =========================================================================
    // Public Accessors & Zero-Bond / Numeraire / Rate Reconstruction API
    // =========================================================================

    pub fn reference_date(&self) -> Date {
        self.reference_date
    }
    pub fn model_clock(&self) -> &DayCounter {
        &self.model_clock
    }
    pub fn state_process(&self) -> &MfStateProcess<T> {
        &self.state_process
    }
    pub fn step_dates(&self) -> &[Date] {
        &self.step_dates
    }
    pub fn volatilities(&self) -> &[T] {
        self.state_process.volatilities()
    }
    pub fn reversion(&self) -> T {
        self.state_process.reversion()
    }
    pub fn settings(&self) -> &MfModelSettings {
        &self.settings
    }
    pub fn numeraire_date(&self) -> Date {
        self.numeraire_date
    }
    pub fn numeraire_time(&self) -> f64 {
        self.numeraire_time
    }
    pub fn y_grid_standard(&self) -> &[f64] {
        &self.y_grid
    }
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    pub fn calibration_slices_len(&self) -> usize {
        self.calibration_points.len()
    }
    pub fn discrete_numeraire_surface(&self) -> &[Vec<T>] {
        &self.discrete_numeraire
    }

    pub fn time_from_reference(&self, date: Date) -> Result<f64, MarkovFunctionalError> {
        if date < self.reference_date {
            return Err(MarkovFunctionalError::InvalidClock);
        }
        if date == self.reference_date {
            return Ok(0.0);
        }
        let t = self
            .model_clock
            .year_fraction(self.reference_date, date, None, None);
        if !t.is_finite() || t < 0.0 {
            return Err(MarkovFunctionalError::InvalidClock);
        }
        Ok(t)
    }

    /// Martingale residual $\mathbb{E}^{T^*}[1 / N(t_i, y_{t_i})] - P(0, t_i)/P(0, T^*)$
    /// at calibration slice index `slice_idx` (`0..calibration_slices_len()`).
    pub fn martingale_residual(&self, slice_idx: usize) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if slice_idx >= self.calibration_points.len() {
                return Err(MarkovFunctionalError::InvalidInstrument);
            }
            let row_idx = slice_idx + 1;
            let t_i = self.times[row_idx];
            let model_def = self.deflated_zerobond_scalar_unchecked(0.0, t_i, T::zero());
            let target_def = self.time_discounts[row_idx] / *self.time_discounts.last().unwrap();
            Ok(model_def - target_def)
        })
    }

    /// Diagnostics across all calibrated numeraire slices (`MarkovFunctional::modelOutputs()`).
    pub fn slice_diagnostics(
        &self,
    ) -> Result<Vec<MfCalibrationSliceDiagnostics<T>>, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let mut out = Vec::with_capacity(self.calibration_points.len());
            for (idx, cp) in self.calibration_points.iter().enumerate() {
                let t_i = cp.expiry_time;
                let zb_tiny = self.zerobond(1e-10, t_i, T::zero())?;
                let mod_zr = -zb_tiny.ln() / t_i;
                out.push(MfCalibrationSliceDiagnostics {
                    expiry: cp.expiry,
                    tenor: cp.tenor,
                    is_caplet: cp.is_caplet,
                    atm_rate: cp.atm,
                    annuity: cp.annuity,
                    market_zero_rate: cp.market_zero_rate,
                    model_zero_rate: mod_zr,
                    yts_adjustment_factor: self.yts_adjustment_factors[idx],
                    digitals_adjustment_factor: self.digitals_adjustment_factors[idx],
                });
            }
            Ok(out)
        })
    }

    /// $T^*$-forward numeraire $N(t, y)$ on the model's initial term structure.
    #[inline]
    pub fn numeraire(&self, t: f64, y: T) -> T {
        self.numeraire_model_curve_scalar(t, y)
    }

    /// $T^*$-forward numeraire $N(t, y; \text{curve})$ adjusted to an external discounting curve,
    /// matching `MarkovFunctional::numeraireImpl(t, y, yts)`.
    pub fn numeraire_on_curve<C: YieldTermStructure<T> + ?Sized>(
        &self,
        t: f64,
        y: T,
        discount_curve: &C,
        discount_clock: &DayCounter,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let disc = CashflowDiscount::new(discount_curve, discount_clock, self.reference_date)?;
            let d_t_star = disc.at(self.numeraire_date)?;
            if t < MF_TIME_EPS {
                return Ok(d_t_star);
            }
            let d_t = discount_curve.discount_factor(t);
            let m_t = self.model_curve_discount(t);
            let m_t_star = *self.time_discounts.last().unwrap();
            Ok(self.numeraire_model_curve_scalar(t, y) * (d_t_star / d_t) * (m_t / m_t_star))
        })
    }

    /// Deflated zero-coupon bond $\mathbb{E}^{T^*}[1 / N(T, y_T) \mid y_t = y]$ via Gauss–Hermite quadrature.
    pub fn deflated_zerobond(&self, t: f64, big_t: f64, y: T) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || !big_t.is_finite() || t < 0.0 || big_t < t || !y.all_lanes_finite()
            {
                return Err(MarkovFunctionalError::InvalidClock);
            }
            checked_value(self.deflated_zerobond_scalar_unchecked(t, big_t, y))
        })
    }

    /// Zero-coupon bond $P(t, T; y)$ on the model's initial term structure (`MarkovFunctional::zerobondImpl`).
    pub fn zerobond(&self, t: f64, big_t: f64, y: T) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !t.is_finite() || !big_t.is_finite() || t < 0.0 || big_t < t || !y.all_lanes_finite()
            {
                return Err(MarkovFunctionalError::InvalidClock);
            }
            if (big_t - t).abs() <= 1e-15 {
                return Ok(T::one());
            }
            if t == 0.0 {
                return Ok(self.model_curve_discount(big_t));
            }
            let v = self.deflated_zerobond_scalar_unchecked(t, big_t, y) * self.numeraire(t, y);
            (v.all_lanes_finite() && v.val() > 0.0)
                .then_some(v)
                .ok_or(MarkovFunctionalError::Numerical)
        })
    }

    /// Dated zero-coupon bond $P(\text{obs}, \text{maturity}; y)$ adjusted to an arbitrary curve `curve`.
    pub fn zerobond_at_dates<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        y: T,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if maturity_date < obs_date || obs_date < self.reference_date {
                return Err(MarkovFunctionalError::InvalidClock);
            }
            if maturity_date == obs_date {
                return Ok(T::one());
            }
            let disc = CashflowDiscount::new(curve, curve_clock, self.reference_date)?;
            if obs_date == self.reference_date {
                return Ok(disc.at(maturity_date)?);
            }
            let t = self.time_from_reference(obs_date)?;
            let big_t = self.time_from_reference(maturity_date)?;
            let zb_model = self.zerobond(t, big_t, y)?;
            let ratio_ext = disc.at(maturity_date)? / disc.at(obs_date)?;
            let ratio_mod = self.model_curve_discount(big_t) / self.model_curve_discount(t);
            let out = zb_model * (ratio_ext / ratio_mod);
            (out.all_lanes_finite() && out.val() > 0.0)
                .then_some(out)
                .ok_or(MarkovFunctionalError::Numerical)
        })
    }

    /// Exact `(P, dP/dy, d^2P/dy^2)` wrt standardized state `y` at scalar `y_val`.
    pub(crate) fn zerobond_at_dates_jet_z<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        y_val: f64,
    ) -> Result<(T, T, f64), MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if maturity_date < obs_date || obs_date < self.reference_date {
                return Err(MarkovFunctionalError::InvalidClock);
            }
            if maturity_date == obs_date {
                return Ok((T::one(), T::zero(), 0.0));
            }
            let disc = CashflowDiscount::new(curve, curve_clock, self.reference_date)?;
            if obs_date == self.reference_date {
                return Ok((disc.at(maturity_date)?, T::zero(), 0.0));
            }
            let t = self.time_from_reference(obs_date)?;
            let big_t = self.time_from_reference(maturity_date)?;
            if (big_t - t).abs() <= 1e-15 {
                let ratio_ext = disc.at(maturity_date)? / disc.at(obs_date)?;
                let ratio_mod = self.model_curve_discount(big_t) / self.model_curve_discount(t);
                return Ok((ratio_ext / ratio_mod, T::zero(), 0.0));
            }
            let y = T::from_f64(y_val);
            let (def, def_y, def_yy) = self.deflated_zerobond_jet(t, big_t, y);
            let (num, num_y, num_yy) = self.numeraire_model_curve_jet(t, y);
            let zb_m = def * num;
            let zb_m_y = def_y * num + def * num_y;
            let zb_m_yy = def_yy * num.val() + 2.0 * def_y.val() * num_y.val() + def.val() * num_yy;
            let ratio_ext = disc.at(maturity_date)? / disc.at(obs_date)?;
            let ratio_mod = self.model_curve_discount(big_t) / self.model_curve_discount(t);
            let adj = ratio_ext / ratio_mod;
            let out = zb_m * adj;
            let out_y = zb_m_y * adj;
            let out_yy = zb_m_yy * adj.val();
            (out.all_lanes_finite()
                && out.val() > 0.0
                && out_y.all_lanes_finite()
                && out_yy.is_finite())
            .then_some((out, out_y, out_yy))
            .ok_or(MarkovFunctionalError::Numerical)
        })
    }

    /// Dated $T^*$-forward numeraire at `obs_date` on an arbitrary discounting curve `curve`.
    pub fn numeraire_at_date<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        y: T,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if obs_date < self.reference_date {
                return Err(MarkovFunctionalError::InvalidClock);
            }
            let disc = CashflowDiscount::new(curve, curve_clock, self.reference_date)?;
            let d_t_star = disc.at(self.numeraire_date)?;
            if obs_date == self.reference_date {
                return Ok(d_t_star);
            }
            let t = self.time_from_reference(obs_date)?;
            let d_t = disc.at(obs_date)?;
            let m_t = self.model_curve_discount(t);
            let m_t_star = *self.time_discounts.last().unwrap();
            let out = self.numeraire_model_curve_scalar(t, y) * (d_t_star / d_t) * (m_t / m_t_star);
            (out.all_lanes_finite() && out.val() > 0.0)
                .then_some(out)
                .ok_or(MarkovFunctionalError::Numerical)
        })
    }

    /// Conditional IBOR forward rate at `obs_date` and standardized state `y` (`Gaussian1dModel::forwardRate`).
    pub fn ibor_forward_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &RateIndex,
        market: &IndexMarket<'_, F>,
        fixing_date: Date,
        obs_date: Date,
        y: T,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if let Some(hist) =
                index.historical_fixing(fixing_date, market.as_of, market.policy, market.history)?
            {
                return Ok(T::from_f64(hist));
            }
            let value_date = index.value_date(fixing_date)?;
            let end_date = index.maturity_date(value_date)?;
            self.projected_ibor_rate(index, market, value_date, end_date, obs_date, y)
        })
    }

    fn projected_ibor_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &RateIndex,
        market: &IndexMarket<'_, F>,
        start: Date,
        end: Date,
        obs: Date,
        y: T,
    ) -> Result<T, MarkovFunctionalError> {
        let dcf = index.day_counter().year_fraction(start, end, None, None);
        if !dcf.is_finite() || dcf <= 0. {
            return Err(MarkovFunctionalError::InvalidInstrument);
        }
        let growth = if obs == self.reference_date {
            ql_curves::forecast_log_growth(start, end, market.forward, market.curve_clock)?.exp_m1()
        } else {
            let p = self.zerobond_at_dates(market.forward, market.curve_clock, obs, start, y)?;
            let q = self.zerobond_at_dates(market.forward, market.curve_clock, obs, end, y)?;
            (p - q) / q
        };
        checked_value(growth / dcf)
    }

    // A published fixing is an index print. A projection uses the resolved
    // coupon deposit, which may be shorter than the full index tenor.
    fn coupon_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        c: &ql_instruments::IborCoupon,
        market: &IndexMarket<'_, F>,
        obs: Date,
        y: T,
    ) -> Result<T, MarkovFunctionalError> {
        if let Some(hist) = c.index().historical_fixing(
            c.fixing_date(),
            market.as_of,
            market.policy,
            market.history,
        )? {
            return Ok(T::from_f64(hist));
        }
        self.projected_ibor_rate(
            c.index(),
            market,
            c.fixing_value_date(),
            c.fixing_end_date(),
            obs,
            y,
        )
    }

    /// Conditional compounded overnight coupon rate at `obs_date` and standardized state `y`.
    pub fn overnight_compounded_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &OvernightCoupon,
        market: &IndexMarket<'_, F>,
        obs_date: Date,
        y: T,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.time_from_reference(obs_date)?;
            if obs_date == self.reference_date {
                return Ok(coupon.value(market, 1., T::one(), T::zero())?.rate);
            }
            let mut last = None;
            let plan = coupon.prepare_projection(
                market,
                |start, end| -> Result<T, MarkovFunctionalError> {
                    let mut growth = if start < obs_date {
                        ql_curves::forecast_log_growth(
                            start,
                            end.min(obs_date),
                            market.forward,
                            market.curve_clock,
                        )?
                    } else {
                        T::zero()
                    };
                    if end > obs_date {
                        let bond = |d| {
                            self.zerobond_at_dates(
                                market.forward,
                                market.curve_clock,
                                obs_date,
                                d,
                                y,
                            )
                        };
                        let p = if start <= obs_date {
                            T::one()
                        } else if let Some((_, p)) = last.filter(|(date, _)| *date == start) {
                            p
                        } else {
                            bond(start)?
                        };
                        let q = bond(end)?;
                        last = Some((end, q));
                        growth += ql_math::scaled_math::log_ratio(p, q);
                    }
                    Ok(growth)
                },
            )?;
            Ok(plan.value(1., T::one(), T::zero(), |growth| growth)?.rate)
        })
    }

    /// Conditional swap annuity at `obs_date` and standardized state `y`.
    pub fn cms_swap_annuity(
        &self,
        swap_market: &DatedSwapIndexMarket<'_, T>,
        fixing_date: Date,
        tenor: Period,
        obs_date: Date,
        y: T,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let swap = swap_market.index.underlying_swap(fixing_date, tenor)?;
            let mut annuity = T::zero();
            for f in swap.fixed_leg() {
                let zb = self.zerobond_at_dates(
                    swap_market.discount,
                    swap_market.discount_clock,
                    obs_date,
                    f.payment_date,
                    y,
                )?;
                annuity += zb * f.fraction;
            }
            Ok(annuity)
        })
    }

    /// Conditional forward swap rate at `obs_date` and standardized state `y`.
    pub fn cms_swap_rate(
        &self,
        swap_market: &DatedSwapIndexMarket<'_, T>,
        fixing_date: Date,
        tenor: Period,
        obs_date: Date,
        y: T,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let as_of = swap_market.ibor.as_of;
            if fixing_date < as_of
                || (fixing_date == as_of && swap_market.today != TodayFixing::Forecast)
            {
                return Ok(swap_market.rate(fixing_date, tenor)?);
            }
            let swap = swap_market.index.underlying_swap(fixing_date, tenor)?;
            let annuity = self.cms_swap_annuity(swap_market, fixing_date, tenor, obs_date, y)?;
            if annuity.val() <= 0.0 || !annuity.all_lanes_finite() {
                return Err(MarkovFunctionalError::Numerical);
            }
            let mut float_leg = T::zero();
            for c in swap.floating_leg() {
                let rate = self.projected_ibor_rate(
                    c.index(),
                    &swap_market.ibor,
                    c.fixing_value_date(),
                    c.fixing_end_date(),
                    obs_date,
                    y,
                )?;
                let zb = self.zerobond_at_dates(
                    swap_market.discount,
                    swap_market.discount_clock,
                    obs_date,
                    c.payment_date(),
                    y,
                )?;
                float_leg += rate * c.accrual_fraction() * zb;
            }
            checked_value(float_leg / annuity)
        })
    }

    /// Zero-coupon bond call/put option (`Gaussian1dModel::zerobondOption`).
    pub fn zerobond_option<C: YieldTermStructure<T> + ?Sized>(
        &self,
        expiry: Date,
        value_date: Date,
        maturity: Date,
        strike: T,
        is_call: bool,
        discount_curve: Option<(&C, &DayCounter)>,
    ) -> Result<T, MarkovFunctionalError> {
        self.zerobond_option_with_grid(
            expiry,
            value_date,
            maturity,
            strike,
            is_call,
            discount_curve,
            self.settings.y_grid_points,
            self.settings.y_std_devs,
        )
    }

    /// Zero-coupon bond call/put option with explicit `(integration_points, std_devs)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zerobond_option_with_grid<C: YieldTermStructure<T> + ?Sized>(
        &self,
        expiry: Date,
        value_date: Date,
        maturity: Date,
        strike: T,
        is_call: bool,
        discount_curve: Option<(&C, &DayCounter)>,
        integration_points: usize,
        std_devs: f64,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !MfStateProcess::<T>::valid_grid(std_devs, integration_points) {
                return Err(MarkovFunctionalError::InvalidSettings);
            }
            validate_strike(strike)?;
            if expiry < self.reference_date || value_date < expiry || maturity < value_date {
                return Err(MarkovFunctionalError::InvalidClock);
            }
            let t_exp = self.time_from_reference(expiry)?;
            let custom_z;
            let z_ref: &[f64] = if integration_points == self.settings.y_grid_points
                && std_devs.to_bits() == self.settings.y_std_devs.to_bits()
            {
                &self.y_grid
            } else {
                custom_z = MfStateProcess::<T>::standard_y_grid(std_devs, integration_points);
                &custom_z
            };
            let yg = self
                .state_process
                .y_grid(std_devs, integration_points, t_exp, 0.0, T::zero());
            let mut p = Vec::with_capacity(yg.len());
            let sign = if is_call { 1.0 } else { -1.0 };
            for &yi in &yg {
                let (zb_val, zb_mat, num) = if let Some((dc, dc_clk)) = discount_curve {
                    (
                        self.zerobond_at_dates(dc, dc_clk, expiry, value_date, yi)?,
                        self.zerobond_at_dates(dc, dc_clk, expiry, maturity, yi)?,
                        self.numeraire_at_date(dc, dc_clk, expiry, yi)?,
                    )
                } else {
                    let tv = self.time_from_reference(value_date)?;
                    let tm = self.time_from_reference(maturity)?;
                    (
                        self.zerobond(t_exp, tv, yi)?,
                        self.zerobond(t_exp, tm, yi)?,
                        self.numeraire(t_exp, yi),
                    )
                };
                let fwd_df = zb_mat / zb_val;
                p.push(checked_value(
                    intrinsic(fwd_df, strike, sign)? * zb_val / num,
                )?);
            }
            let spline = GaussianSpline::new(z_ref, &p, self.settings.monotonic_spline);
            // Bond prices decrease with state `y`: calls are ITM on the left wing (`Some(false)`)
            // and puts are ITM on the right wing (`Some(true)`).
            let integral =
                spline.integrate_gaussian(self.settings.payoff_extrapolation, Some(!is_call));
            let num0 = if let Some((dc, dc_clk)) = discount_curve {
                self.numeraire_at_date(dc, dc_clk, self.reference_date, T::zero())?
            } else {
                self.numeraire(0.0, T::zero())
            };
            checked_value(integral * num0)
        })
    }

    /// Internal zero-delay European swaption diagnostic price matching `MarkovFunctional::swaptionPriceInternal`.
    pub fn model_swaption_price_internal(
        &self,
        expiry: Date,
        tenor: Period,
        strike: T,
        is_payer: bool,
        zero_fixing_days: bool,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            validate_strike(strike)?;
            let Some(swap_idx) = &self.swap_index else {
                return Err(MarkovFunctionalError::InvalidInstrument);
            };
            let t_exp = self.time_from_reference(expiry)?;
            let yg = self.state_process.y_grid(
                self.settings.y_std_devs,
                self.settings.y_grid_points,
                t_exp,
                0.0,
                T::zero(),
            );
            let swap = swap_idx.underlying_swap(expiry, tenor)?;
            let fixed = swap.fixed_leg();
            let t_start = if zero_fixing_days {
                t_exp
            } else {
                self.time_from_reference(fixed[0].accrual_start)?
            };
            let t_end = self.time_from_reference(fixed.last().unwrap().payment_date)?;
            let mut pay_times_and_yf = Vec::with_capacity(fixed.len());
            for (k, f) in fixed.iter().enumerate() {
                let yf = if k == 0 && zero_fixing_days {
                    swap.fixed_clock()
                        .year_fraction(expiry, f.accrual_end, None, None)
                } else {
                    f.fraction
                };
                pay_times_and_yf.push((self.time_from_reference(f.payment_date)?, yf));
            }
            let sign = if is_payer { 1.0 } else { -1.0 };
            let mut p = Vec::with_capacity(yg.len());
            for &yi in &yg {
                let mut ann = T::zero();
                for &(tp, yf) in &pay_times_and_yf {
                    ann += self.zerobond(t_exp, tp, yi)? * yf;
                }
                let zb0 = self.zerobond(t_exp, t_start, yi)?;
                let zb1 = self.zerobond(t_exp, t_end, yi)?;
                let atm = (zb0 - zb1) / ann;
                let payoff = ann * intrinsic(atm, strike, sign)?;
                p.push(checked_value(payoff / self.numeraire(t_exp, yi))?);
            }
            let spline = GaussianSpline::new(&self.y_grid, &p, self.settings.monotonic_spline);
            let integral =
                spline.integrate_gaussian(self.settings.payoff_extrapolation, Some(is_payer));
            checked_value(integral * self.numeraire(0.0, T::zero()))
        })
    }

    /// Internal zero-delay IBOR caplet diagnostic price matching `MarkovFunctional::capletPriceInternal`.
    pub fn model_caplet_price_internal(
        &self,
        expiry: Date,
        strike: T,
        is_cap: bool,
        zero_fixing_days: bool,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            validate_strike(strike)?;
            let t_exp = self.time_from_reference(expiry)?;
            let value_date = self.ibor_index.value_date(expiry)?;
            let end_date = self.ibor_index.fixing_calendar().try_advance(
                value_date,
                self.ibor_index.tenor(),
                self.ibor_index.business_day_convention(),
                self.ibor_index.end_of_month(),
            )?;
            let dcf = self.ibor_index.day_counter().year_fraction(
                if zero_fixing_days { expiry } else { value_date },
                end_date,
                None,
                None,
            );
            if !dcf.is_finite() || dcf <= 0.0 {
                return Err(MarkovFunctionalError::InvalidInstrument);
            }
            let t_val = if zero_fixing_days {
                t_exp
            } else {
                self.time_from_reference(value_date)?
            };
            let t_end = self.time_from_reference(end_date)?;
            let yg = self.state_process.y_grid(
                self.settings.y_std_devs,
                self.settings.y_grid_points,
                t_exp,
                0.0,
                T::zero(),
            );
            let sign = if is_cap { 1.0 } else { -1.0 };
            let mut p = Vec::with_capacity(yg.len());
            for &yi in &yg {
                let zb_val = self.zerobond(t_exp, t_val, yi)?;
                let zb_end = self.zerobond(t_exp, t_end, yi)?;
                let ann = zb_end * dcf;
                let fwd = (zb_val - zb_end) / ann;
                let payoff = ann * intrinsic(fwd, strike, sign)?;
                p.push(checked_value(payoff / self.numeraire(t_exp, yi))?);
            }
            let spline = GaussianSpline::new(&self.y_grid, &p, self.settings.monotonic_spline);
            let integral =
                spline.integrate_gaussian(self.settings.payoff_extrapolation, Some(is_cap));
            checked_value(integral * self.numeraire(0.0, T::zero()))
        })
    }

    /// Price a physical, collateralized-cash, or par-yield cash-settled `DatedEuropeanSwaption<T>`
    /// via 1D Gaussian state integration (`QuantLib::Gaussian1dSwaptionEngine`).
    #[allow(clippy::too_many_arguments)]
    pub fn price_european_swaption<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedIborSwap,
        exercise: Date,
        fixed_rate: T,
        spread: T,
        settlement: DatedSwaptionSettlement,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        integration_points: usize,
        std_devs: f64,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if let DatedSwaptionSettlement::ParYield(cash_model) = settlement {
                return self.price_european_par_yield_swaption(
                    swap,
                    exercise,
                    fixed_rate,
                    spread,
                    cash_model,
                    market,
                    discount,
                    discount_clock,
                    integration_points,
                    std_devs,
                );
            }
            let swaption = DatedBermudanSwaption::new(
                swap.clone(),
                vec![crate::HwExerciseRight {
                    notice: exercise,
                    effective: exercise,
                }],
                fixed_rate,
                T::one(),
                spread,
            )
            .map_err(|_| MarkovFunctionalError::InvalidInstrument)?;
            self.price_bermudan_swaption(
                &swaption,
                market,
                discount,
                discount_clock,
                integration_points,
                std_devs,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_european_par_yield_swaption<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedIborSwap,
        exercise: Date,
        fixed_rate: T,
        spread: T,
        cash_model: CashAnnuityModel,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        integration_points: usize,
        std_devs: f64,
    ) -> Result<T, MarkovFunctionalError> {
        if !MfStateProcess::<T>::valid_grid(std_devs, integration_points) {
            return Err(MarkovFunctionalError::InvalidSettings);
        }
        if !fixed_rate.all_lanes_finite() || !spread.all_lanes_finite() {
            return Err(MarkovFunctionalError::InvalidInstrument);
        }
        let fixed_frequency = par_yield_fixed_frequency(swap.fixed_tenor())?;
        let first_swap_fixed = swap
            .fixed_leg()
            .first()
            .ok_or(MarkovFunctionalError::InvalidInstrument)?;
        let first_swap_float = swap
            .floating_leg()
            .first()
            .ok_or(MarkovFunctionalError::InvalidInstrument)?;
        if first_swap_fixed.accrual_start < exercise || first_swap_float.accrual_start() < exercise
        {
            return Err(MarkovFunctionalError::InvalidInstrument);
        }
        if exercise <= self.reference_date {
            return Ok(T::zero());
        }

        let active_fixed: Vec<&FixedCouponPeriod> = swap
            .fixed_leg()
            .iter()
            .filter(|f| f.accrual_start >= exercise && f.payment_date > exercise)
            .collect();
        let Some(&first_fixed) = active_fixed.first() else {
            return Err(MarkovFunctionalError::InvalidInstrument);
        };
        let active_float: Vec<_> = swap
            .floating_leg()
            .iter()
            .filter(|c| acquired_coupon(c, exercise))
            .collect();
        if active_float.is_empty() {
            return Err(MarkovFunctionalError::InvalidInstrument);
        }
        let first_start = first_fixed.accrual_start;
        let origin_date = match cash_model {
            CashAnnuityModel::DiscountCurve => first_start,
            CashAnnuityModel::SwapRate => exercise,
        };
        let irr_terms = par_yield_fixed_irr_terms(swap.fixed_clock(), origin_date, &active_fixed)?;

        let t_ex = self.time_from_reference(exercise)?;
        let custom_z;
        let z_ref: &[f64] = if integration_points == self.settings.y_grid_points
            && std_devs.to_bits() == self.settings.y_std_devs.to_bits()
        {
            &self.y_grid
        } else {
            custom_z = MfStateProcess::<T>::standard_y_grid(std_devs, integration_points);
            &custom_z
        };
        let yg = self
            .state_process
            .y_grid(std_devs, integration_points, t_ex, 0.0, T::zero());

        let is_payer = swap.side() == SwapType::Payer;
        let sign = if is_payer { 1.0 } else { -1.0 };
        let notional = swap.notional();
        let mut p = Vec::with_capacity(yg.len());

        for &yi in &yg {
            let mut fixed_annuity = T::zero();
            for f in &active_fixed {
                let zb =
                    self.zerobond_at_dates(discount, discount_clock, exercise, f.payment_date, yi)?;
                fixed_annuity += zb * (notional * f.fraction);
            }
            let mut float_leg = T::zero();
            for c in &active_float {
                let fwd = self.coupon_rate(c, market, exercise, yi)?;
                let zb = self.zerobond_at_dates(
                    discount,
                    discount_clock,
                    exercise,
                    c.payment_date(),
                    yi,
                )?;
                float_leg += (fwd + spread) * (notional * c.accrual_fraction()) * zb;
            }
            if !fixed_annuity.all_lanes_finite()
                || !float_leg.all_lanes_finite()
                || fixed_annuity.val() <= 0.0
            {
                return Err(MarkovFunctionalError::Numerical);
            }

            let s = float_leg / fixed_annuity;
            let s_over_nu = s / fixed_frequency;
            let base = T::one() + s_over_nu;
            if !s.all_lanes_finite() || !base.all_lanes_finite() || base.val() <= 0.0 {
                return Err(MarkovFunctionalError::Numerical);
            }
            let ln_base = if s_over_nu.val().abs() < 0.5 {
                s_over_nu.ln_1p()
            } else {
                base.ln()
            };
            let neg_nu_ln_base = ln_base * (-fixed_frequency);
            let mut irr_annuity = T::zero();
            for &(tau, cum_dt) in &irr_terms {
                irr_annuity += (neg_nu_ln_base * cum_dt).exp() * (notional * tau);
            }
            let df_settle = match cash_model {
                CashAnnuityModel::DiscountCurve => {
                    self.zerobond_at_dates(discount, discount_clock, exercise, first_start, yi)?
                }
                CashAnnuityModel::SwapRate => T::one(),
            };

            let payoff = df_settle * irr_annuity * intrinsic(s, fixed_rate, sign)?;
            let num = self.numeraire_at_date(discount, discount_clock, exercise, yi)?;
            p.push(checked_value(payoff / num)?);
        }

        let spline = GaussianSpline::new(z_ref, &p, self.settings.monotonic_spline);
        let integral =
            spline.integrate_gaussian(self.settings.payoff_extrapolation, Some(is_payer));
        let num0 =
            self.numeraire_at_date(discount, discount_clock, self.reference_date, T::zero())?;
        checked_value(integral * num0)
    }

    /// Price a physical `DatedBermudanSwaption<T>` via backward induction over standardized state
    /// grids, matching `QuantLib::Gaussian1dSwaptionEngine`.
    pub fn price_bermudan_swaption<
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swaption: &DatedBermudanSwaption<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        integration_points: usize,
        std_devs: f64,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !MfStateProcess::<T>::valid_grid(std_devs, integration_points) {
                return Err(MarkovFunctionalError::InvalidSettings);
            }
            let swap = swaption.underlying_swap();
            let rights = swaption.exercise_rights();
            let fixed_rate = swaption.fixed_rate();
            let gearing = swaption.gearing();
            let spread = swaption.spread();
            let live: Vec<_> = rights
                .iter()
                .copied()
                .filter(|r| r.notice > self.reference_date)
                .collect();
            if live.is_empty() {
                return Ok(T::zero());
            }

            let is_payer = swap.side() == SwapType::Payer;
            let sign = if is_payer { 1.0 } else { -1.0 };
            let notional = swap.notional();
            let z = MfStateProcess::<T>::standard_y_grid(std_devs, integration_points);
            let n_z = z.len();

            let mut npv_next = vec![T::zero(); n_z];
            let mut next_time: Option<f64> = None;

            for idx in (0..=live.len()).rev() {
                let (obs_date, eff_date, is_origin) = if idx == 0 {
                    (self.reference_date, self.reference_date, true)
                } else {
                    (live[idx - 1].notice, live[idx - 1].effective, false)
                };
                let t0 = self.time_from_reference(obs_date)?;
                let count = if is_origin { 1 } else { n_z };
                let mut npv_curr = vec![T::zero(); n_z];

                let prev_spline = next_time
                    .map(|_| GaussianSpline::new(&z, &npv_next, self.settings.monotonic_spline));

                for k in 0..count {
                    let zk = if is_origin {
                        T::zero()
                    } else {
                        T::from_f64(z[k])
                    };
                    let mut cont = T::zero();
                    if let (Some(t1), Some(sp0)) = (next_time, &prev_spline) {
                        let yg =
                            self.state_process
                                .y_grid(std_devs, integration_points, t1, t0, zk);
                        let p_vals: Vec<T> = yg.into_iter().map(|y_i| sp0.eval(y_i)).collect();
                        let sp1 = GaussianSpline::new(&z, &p_vals, self.settings.monotonic_spline);
                        cont = sp1
                            .integrate_gaussian(self.settings.payoff_extrapolation, Some(is_payer));
                    }

                    if !is_origin {
                        let mut float_npv = T::zero();
                        for c in swap.floating_leg() {
                            if acquired_coupon(c, eff_date) {
                                let fwd = if gearing.val() != 0.
                                    || gearing.has_nonzero_derivative_lanes()
                                {
                                    self.coupon_rate(c, market, obs_date, zk)?
                                } else {
                                    T::zero()
                                };
                                let zb = self.zerobond_at_dates(
                                    discount,
                                    discount_clock,
                                    obs_date,
                                    c.payment_date(),
                                    zk,
                                )?;
                                float_npv += (gearing * fwd + spread)
                                    * (notional * c.accrual_fraction())
                                    * zb;
                            }
                        }
                        let mut fixed_npv = T::zero();
                        for f in swap.fixed_leg() {
                            if f.accrual_start >= eff_date && f.payment_date > eff_date {
                                let zb = self.zerobond_at_dates(
                                    discount,
                                    discount_clock,
                                    obs_date,
                                    f.payment_date,
                                    zk,
                                )?;
                                fixed_npv += fixed_rate * (notional * f.fraction) * zb;
                            }
                        }
                        let num = self.numeraire_at_date(discount, discount_clock, obs_date, zk)?;
                        let ex_val = (float_npv - fixed_npv) * sign / num;
                        npv_curr[k] = checked_value(cont)?.max_val(checked_value(ex_val)?);
                    } else {
                        npv_curr[k] = cont;
                    }
                }

                npv_next = npv_curr;
                next_time = Some(t0);
            }

            let num0 =
                self.numeraire_at_date(discount, discount_clock, self.reference_date, T::zero())?;
            checked_value(npv_next[0] * num0)
        })
    }

    /// Price a dated IBOR caplet/floorlet under `DatedMarkovFunctional<T>`.
    #[allow(clippy::too_many_arguments)]
    pub fn price_caplet<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        fixing_date: Date,
        index: &RateIndex,
        strike: T,
        is_cap: bool,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        integration_points: usize,
        std_devs: f64,
    ) -> Result<T, MarkovFunctionalError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !MfStateProcess::<T>::valid_grid(std_devs, integration_points) {
                return Err(MarkovFunctionalError::InvalidSettings);
            }
            validate_strike(strike)?;
            let value_date = index.value_date(fixing_date)?;
            let end_date = index.maturity_date(value_date)?;
            let dcf = index
                .day_counter()
                .year_fraction(value_date, end_date, None, None);
            if !dcf.is_finite() || dcf <= 0.0 {
                return Err(MarkovFunctionalError::InvalidInstrument);
            }
            if end_date <= self.reference_date {
                return Ok(T::zero());
            }
            let omega = if is_cap { 1.0 } else { -1.0 };
            if fixing_date <= self.reference_date {
                let fwd = self.ibor_forward_rate(
                    index,
                    market,
                    fixing_date,
                    self.reference_date,
                    T::zero(),
                )?;
                let df = self.zerobond_at_dates(
                    discount,
                    discount_clock,
                    self.reference_date,
                    end_date,
                    T::zero(),
                )?;
                return checked_value(intrinsic(fwd, strike, omega)? * dcf * df);
            }
            let z = MfStateProcess::<T>::standard_y_grid(std_devs, integration_points);
            let mut p = Vec::with_capacity(z.len());
            for &zj in &z {
                let zt = T::from_f64(zj);
                let fwd = self.ibor_forward_rate(index, market, fixing_date, fixing_date, zt)?;
                let df_d =
                    self.zerobond_at_dates(discount, discount_clock, fixing_date, end_date, zt)?;
                let num = self.numeraire_at_date(discount, discount_clock, fixing_date, zt)?;
                let payoff = intrinsic(fwd, strike, omega)? * dcf * df_d;
                p.push(checked_value(payoff / num)?);
            }
            let spline = GaussianSpline::new(&z, &p, self.settings.monotonic_spline);
            let integral =
                spline.integrate_gaussian(self.settings.payoff_extrapolation, Some(is_cap));
            let num0 =
                self.numeraire_at_date(discount, discount_clock, self.reference_date, T::zero())?;
            checked_value(integral * num0)
        })
    }
}

impl DatedMarkovFunctional<f64> {
    /// Calibrate piecewise step volatilities $\sigma_k$ to a secondary basket of coterminal
    /// swaptions or caplets via damped Levenberg–Marquardt (`MarkovFunctional::calibrate`).
    ///
    /// By default (`fix_mask = None`), $\sigma_0$ is held fixed (`FixedFirstVolatility()`)
    /// because standardized state correlations depend only on the ratios $\sigma_k / \sigma_0$.
    #[allow(clippy::too_many_arguments)]
    pub fn calibrate_step_volatilities<
        F: YieldTermStructure<f64> + ?Sized,
        D: YieldTermStructure<f64> + ?Sized,
    >(
        &self,
        basket: &[MfCalibrationInstrument<f64>],
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        vol_clock: &DayCounter,
        fix_mask: Option<&[bool]>,
        integration_points: usize,
        std_devs: f64,
        max_iterations: usize,
        tolerance: f64,
    ) -> Result<DatedMarkovFunctionalCalibrationResult, MarkovFunctionalError> {
        if !tolerance.is_finite() || tolerance < 0. {
            return Err(MarkovFunctionalError::InvalidSettings);
        }
        if basket.is_empty() {
            return Err(MarkovFunctionalError::InvalidInstrument);
        }
        let n_params = self.volatilities().len();
        let default_mask: Vec<bool> = (0..n_params).map(|i| i == 0).collect();
        let mask = fix_mask.unwrap_or(&default_mask);
        if mask.len() != n_params {
            return Err(MarkovFunctionalError::InvalidParameters);
        }
        let free_indices: Vec<usize> = (0..n_params).filter(|&i| !mask[i]).collect();
        if free_indices.is_empty() {
            return Err(MarkovFunctionalError::InvalidParameters);
        }

        // Precompute market target prices and resolved strikes for each basket instrument.
        struct TargetItem<'a> {
            expiry: Date,
            market_price: f64,
            kind: TargetKind<'a>,
        }
        enum TargetKind<'a> {
            Swaption {
                swap: &'a DatedIborSwap,
                strike: f64,
            },
            Caplet {
                index: &'a RateIndex,
                strike: f64,
            },
        }

        let disc = CashflowDiscount::new(discount, discount_clock, self.reference_date)?;
        let mut targets = Vec::with_capacity(basket.len());
        for item in basket {
            match item {
                MfCalibrationInstrument::Swaption {
                    swap,
                    expiry,
                    strike,
                    quote_model,
                    volatility,
                } => {
                    let val = swap.price(
                        market,
                        discount,
                        discount_clock,
                        SwapValuationDates {
                            settlement: self.reference_date,
                            npv_date: self.reference_date,
                            include_settlement_payments: false,
                        },
                        0.0,
                        1.0,
                        0.0,
                    )?;
                    let fwd = val
                        .fair_fixed_rate
                        .ok_or(MarkovFunctionalError::InvalidInstrument)?;
                    let k = strike.unwrap_or(fwd);
                    let t_q = vol_clock.year_fraction(self.reference_date, *expiry, None, None);
                    if !t_q.is_finite() || t_q <= 0.0 || *volatility <= 0.0 {
                        return Err(MarkovFunctionalError::InvalidInstrument);
                    }
                    let is_payer = swap.side() == SwapType::Payer;
                    let mkt_pv = crate::dated_swaption::swaption_premium(
                        *quote_model,
                        fwd,
                        k,
                        t_q,
                        *volatility,
                        is_payer,
                        val.fixed_annuity,
                    )?;
                    targets.push(TargetItem {
                        expiry: *expiry,
                        market_price: mkt_pv,
                        kind: TargetKind::Swaption { swap, strike: k },
                    });
                }
                MfCalibrationInstrument::Caplet {
                    fixing_date,
                    index,
                    strike,
                    quote_model,
                    volatility,
                } => {
                    let vd = index.value_date(*fixing_date)?;
                    let ed = index.maturity_date(vd)?;
                    let dcf = index.day_counter().year_fraction(vd, ed, None, None);
                    let fwd = self.ibor_forward_rate(
                        index,
                        market,
                        *fixing_date,
                        self.reference_date,
                        0.0,
                    )?;
                    let k = strike.unwrap_or(fwd);
                    let t_q =
                        vol_clock.year_fraction(self.reference_date, *fixing_date, None, None);
                    if !t_q.is_finite() || t_q <= 0.0 || *volatility <= 0.0 {
                        return Err(MarkovFunctionalError::InvalidInstrument);
                    }
                    let mkt_pv = quote_model.unit_price(fwd, k, t_q, *volatility, true)?
                        * dcf
                        * disc.at(ed)?;
                    targets.push(TargetItem {
                        expiry: *fixing_date,
                        market_price: mkt_pv,
                        kind: TargetKind::Caplet { index, strike: k },
                    });
                }
            }
        }

        // A common cash scale preserves the absolute-price objective
        // while keeping the normal equations independent of currency units.
        let cash_scale = targets
            .iter()
            .map(|t| match t.kind {
                TargetKind::Swaption { swap, .. } => swap.notional(),
                TargetKind::Caplet { .. } => 1.,
            })
            .fold(0., f64::max);

        let eval_residuals = |vols: &[f64]| -> Result<
            (DatedMarkovFunctional<f64>, DVector<f64>),
            MarkovFunctionalError,
        > {
            let m = if vols == self.volatilities() {
                self.clone()
            } else {
                self.with_volatilities(vols.to_vec())?
            };
            let mut res = DVector::zeros(targets.len());
            for (i, t) in targets.iter().enumerate() {
                let mod_pv = match &t.kind {
                    TargetKind::Swaption { swap, strike } => m.price_european_swaption(
                        swap,
                        t.expiry,
                        *strike,
                        0.0,
                        DatedSwaptionSettlement::Physical,
                        market,
                        discount,
                        discount_clock,
                        integration_points,
                        std_devs,
                    )?,
                    TargetKind::Caplet { index, strike } => m.price_caplet(
                        t.expiry,
                        index,
                        *strike,
                        true,
                        market,
                        discount,
                        discount_clock,
                        integration_points,
                        std_devs,
                    )?,
                };
                res[i] = checked_value((mod_pv - t.market_price) / cash_scale)?;
            }
            Ok((m, res))
        };

        // Optimize in log-volatility space u_p = ln(sigma_{free[p]}) so sigma > 0 strictly.
        let mut current_vols = self.volatilities().to_vec();
        // A common volatility scale cancels from standardized transitions.
        // Seed zero free parameters in the units of the supplied curve.
        let seed = current_vols
            .iter()
            .copied()
            .find(|&v| v > 0.)
            .unwrap_or(1e-4);
        for &idx in &free_indices {
            if current_vols[idx] == 0. {
                current_vols[idx] = seed;
            }
        }
        let (mut current_model, mut current_res) = eval_residuals(&current_vols)?;
        let mut current_cost = 0.5 * current_res.dot(&current_res);
        let mut lambda = 1e-3_f64;
        let n_free = free_indices.len();
        let n_obs = targets.len();
        let mut iters = 0;

        'fit: for iter in 0..max_iterations.max(1) {
            iters = iter + 1;
            let rmse = (2.0 * current_cost / n_obs as f64).sqrt();
            if rmse <= tolerance / cash_scale {
                break;
            }
            let mut jac = DMatrix::zeros(n_obs, n_free);
            let eps = 1e-4;
            for (col, &p_idx) in free_indices.iter().enumerate() {
                let mut bumped = current_vols.clone();
                let step = (current_vols[p_idx] * eps).max(f64::from_bits(1));
                bumped[p_idx] += step;
                let (_, res_p) = eval_residuals(&bumped)?;
                // Chain rule wrt u = ln(sigma): d r / d u = sigma * (d r / d sigma)
                let scale = current_vols[p_idx] / step;
                for row in 0..n_obs {
                    jac[(row, col)] = (res_p[row] - current_res[row]) * scale;
                }
            }

            let jtj = jac.transpose() * &jac;
            let grad = jac.transpose() * &current_res;
            if grad.norm() <= 1e-13 {
                break;
            }

            let mut accepted = false;
            for _sub in 0..12 {
                let mut lhs = jtj.clone();
                for d in 0..n_free {
                    lhs[(d, d)] += lambda * lhs[(d, d)].max(1e-6);
                }
                let Some(delta_u) = lhs.lu().solve(&(-&grad)) else {
                    lambda *= 10.0;
                    continue;
                };
                if delta_u.norm() <= 1e-10 {
                    break 'fit;
                }
                let mut cand_vols = current_vols.clone();
                for (col, &p_idx) in free_indices.iter().enumerate() {
                    let du = delta_u[col].clamp(-1.5, 1.5);
                    cand_vols[p_idx] *= du.exp();
                }
                if let Ok((cand_model, cand_res)) = eval_residuals(&cand_vols) {
                    let cand_cost = 0.5 * cand_res.dot(&cand_res);
                    if cand_cost < current_cost {
                        current_vols = cand_vols;
                        current_model = cand_model;
                        current_res = cand_res;
                        current_cost = cand_cost;
                        lambda = (lambda * 0.3).max(1e-9);
                        accepted = true;
                        break;
                    }
                }
                lambda *= 5.0;
                if lambda > 1e10 {
                    break;
                }
            }
            if !accepted {
                break;
            }
        }

        let mut rows = Vec::with_capacity(n_obs);
        for (i, t) in targets.iter().enumerate() {
            let residual = checked_value(current_res[i] * cash_scale)?;
            let mod_pv = checked_value(t.market_price + residual)?;
            rows.push(MfCalibrationRow {
                expiry: t.expiry,
                market_value: t.market_price,
                model_value: mod_pv,
                residual,
            });
        }
        let rmse = checked_value((2.0 * current_cost / n_obs as f64).sqrt() * cash_scale)?;
        Ok(DatedMarkovFunctionalCalibrationResult {
            calibrated_volatilities: current_vols,
            model: current_model,
            rows,
            rmse,
            iterations: iters,
        })
    }
}

// =============================================================================
// Internal Schedule & Smile Construction Helpers
// =============================================================================

fn validate_step_dates(
    origin: Date,
    clock: &DayCounter,
    step_dates: &[Date],
) -> Result<Vec<f64>, MarkovFunctionalError> {
    let mut step_times = Vec::with_capacity(step_dates.len());
    let mut prev_d = origin;
    let mut prev_t = 0.0;
    for &d in step_dates {
        if d <= prev_d {
            return Err(MarkovFunctionalError::InvalidParameters);
        }
        let t = clock.year_fraction(origin, d, None, None);
        if !t.is_finite() || t <= prev_t {
            return Err(MarkovFunctionalError::InvalidClock);
        }
        step_times.push(t);
        prev_d = d;
        prev_t = t;
    }
    Ok(step_times)
}

fn time_pos(origin: Date, clock: &DayCounter, d: Date) -> Result<f64, MarkovFunctionalError> {
    if d <= origin {
        return Err(MarkovFunctionalError::InvalidClock);
    }
    let t = clock.year_fraction(origin, d, None, None);
    (t.is_finite() && t > 0.0)
        .then_some(t)
        .ok_or(MarkovFunctionalError::InvalidClock)
}

fn par_yield_fixed_frequency(period: Period) -> Result<f64, MarkovFunctionalError> {
    let freq = match period {
        Period::Days(1) | Period::Frequency(1, Frequency::Daily) => Frequency::Daily,
        Period::Weeks(1) | Period::Frequency(1, Frequency::Weekly) => Frequency::Weekly,
        p => match p.months() {
            1 => Frequency::Monthly,
            2 => Frequency::Bimonthly,
            3 => Frequency::Quarterly,
            4 => Frequency::EveryFourthMonth,
            6 => Frequency::Semiannual,
            12 => Frequency::Annual,
            _ => return Err(MarkovFunctionalError::InvalidInstrument),
        },
    };
    Ok(freq.periods_per_year() as f64)
}

fn par_yield_fixed_irr_terms(
    fixed_clock: &DayCounter,
    origin_date: Date,
    active_fixed: &[&FixedCouponPeriod],
) -> Result<Vec<(f64, f64)>, MarkovFunctionalError> {
    if active_fixed.is_empty() {
        return Ok(Vec::new());
    }
    let mut last = origin_date;
    let mut cum_t = 0.0;
    let mut terms = Vec::with_capacity(active_fixed.len());
    for f in active_fixed {
        let pay = f.payment_date;
        if pay < last {
            return Err(MarkovFunctionalError::InvalidInstrument);
        }
        let dt = if pay == last {
            0.0
        } else {
            let frac = |from, to| {
                fixed_clock.year_fraction(from, to, Some(f.reference_start), Some(f.reference_end))
            };
            if last != f.accrual_start {
                frac(f.accrual_start, pay) - frac(f.accrual_start, last)
            } else {
                frac(last, pay)
            }
        };
        if !dt.is_finite() || dt < 0.0 {
            return Err(MarkovFunctionalError::InvalidClock);
        }
        cum_t += dt;
        terms.push((f.fraction, cum_t));
        last = pay;
    }
    Ok(terms)
}

fn make_swaption_schedule_point(
    swap_index: &DatedSwapIndex,
    expiry: Date,
    tenor: Period,
) -> Result<(Vec<Date>, Vec<f64>), MarkovFunctionalError> {
    let swap = swap_index.underlying_swap(expiry, tenor)?;
    let fixed = swap.fixed_leg();
    if fixed.is_empty() {
        return Err(MarkovFunctionalError::InvalidInstrument);
    }
    let dc = swap.fixed_clock();
    let mut pay_dates = Vec::with_capacity(fixed.len());
    let mut yfs = Vec::with_capacity(fixed.len());
    for (k, f) in fixed.iter().enumerate() {
        let start = if k == 0 { expiry } else { f.accrual_start };
        let yf = dc.year_fraction(start, f.accrual_end, None, None);
        if !yf.is_finite() || yf <= 0.0 {
            return Err(MarkovFunctionalError::InvalidInstrument);
        }
        pay_dates.push(f.payment_date);
        yfs.push(yf);
    }
    Ok((pay_dates, yfs))
}

fn make_caplet_schedule_point(
    ibor_index: &RateIndex,
    expiry: Date,
) -> Result<(Date, f64), MarkovFunctionalError> {
    let value_date = ibor_index.value_date(expiry)?;
    let end_date = ibor_index.fixing_calendar().try_advance(
        value_date,
        ibor_index.tenor(),
        ibor_index.business_day_convention(),
        ibor_index.end_of_month(),
    )?;
    if end_date <= expiry {
        return Err(MarkovFunctionalError::InvalidInstrument);
    }
    let yf = ibor_index
        .day_counter()
        .year_fraction(expiry, end_date, None, None);
    if !yf.is_finite() || yf <= 0.0 {
        return Err(MarkovFunctionalError::InvalidInstrument);
    }
    Ok((end_date, yf))
}

// The same floating leg D(expiry) - D(last) underlies both par rates.
// Close discount factors can round together even with nonzero curve carry.
fn calibration_rates<T: Real>(
    curve: &(impl YieldTermStructure<T> + ?Sized),
    expiry: f64,
    d0: T,
    last: f64,
    d1: T,
    annuity: T,
) -> Result<(T, T), MarkovFunctionalError> {
    if last <= expiry {
        return Err(MarkovFunctionalError::InvalidClock);
    }
    let atm = if (d0.val() - d1.val()).abs() <= f64::EPSILON.sqrt() * d1.val() {
        ql_curves::discount_growth(curve, expiry, d0, last, d1) * (d1 / annuity)
    } else {
        (d0 - d1) / annuity
    };
    let zero = ql_curves::log_discount_ratio(curve, 0., T::one(), expiry, d0) / expiry;
    Ok((checked_value(atm)?, checked_value(zero)?))
}

fn prepare_calibration_smile<T: Real>(
    expiry_time: f64,
    atm: T,
    annuity: T,
    source: MfSmileSource<T>,
    settings: &MfModelSettings,
) -> Result<(PreparedSmile<T>, T, T), MarkovFunctionalError> {
    source.validate(atm)?;
    let shift = source.shift_f64();
    let raw = RawSmileData {
        expiry_time,
        forward: atm,
        annuity,
        source,
    };
    let smile = match &settings.smile_pretreatment {
        MfSmilePretreatment::None => PreparedSmile::Raw(raw),
        MfSmilePretreatment::Kahale {
            interpolate_interior,
            exponential_extrapolation,
            delete_arbitrage_points,
            moneyness_checkpoints,
        } => {
            if raw.source.is_normal() || atm.val() + shift <= 0.0 {
                // Normal smiles have unrestricted domain (-inf, +inf) and do not use shifted-Black Kahale
                PreparedSmile::Raw(raw)
            } else {
                let grid_opt =
                    (!moneyness_checkpoints.is_empty()).then_some(moneyness_checkpoints.as_slice());
                let grid = build_kahale_pieces_ad(
                    &raw,
                    grid_opt,
                    *interpolate_interior,
                    *exponential_extrapolation,
                    *delete_arbitrage_points,
                    settings.digital_gap,
                )?;
                PreparedSmile::Kahale { raw, grid }
            }
        }
    };

    let lo_strike = T::from_f64(settings.lower_rate_bound) - smile.shift_ad();
    let hi_strike = T::from_f64(settings.upper_rate_bound);
    let min_dig = smile.digital_call_ad(lo_strike, settings.digital_gap)?;
    let max_dig = smile.digital_call_ad(hi_strike, settings.digital_gap)?;
    Ok((smile, min_dig, max_dig))
}
