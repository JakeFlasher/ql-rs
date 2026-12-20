//! One-factor Markov Functional (`MarkovFunctional`) smile short-rate model
//! (Hunt, Kennedy & Pelsser 2000; Caspers 2013) with `MfStateProcess` Gaussian driver,
//! multi-expiry numeraire surface $N(t_i, y_j)$ calibrated to market swaption or caplet
//! smiles, Gauss–Hermite deflated zero-bond rollback, European/Bermudan swaption & caplet
//! valuation, and secondary step-volatility calibration.

use crate::g2::decay_ratio;
use crate::{
    CashAnnuityModel, DatedBermudanSwaption, DatedSwapIndex, DatedSwapIndexMarket,
    DatedSwaptionSettlement, SwapIndexError,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, try_ift_lift_1d};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FixedCouponPeriod, RateIndex, RateIndexError,
    SwapValuationDates, TodayFixing, YieldTermStructure,
};
use ql_instruments::{
    DatedIborError, DatedIborSwap, IndexMarket, OvernightCoupon, OvernightCouponError, SwapType,
};
use ql_math::quadrature::gauss_legendre;
use ql_math::{
    MathError, brent_solve, erfc, inv_norm_cdf, probabilist_gauss_hermite, solve_tridiagonal,
    try_inv_norm_cdf_f64,
};
use ql_time::{Date, DayCounter, Frequency, Period, TimeError};
use ql_vol::{
    AdSabrSmile, KahaleError, KahaleSmileConfig, KahaleSmileSection, OptionletError,
    OptionletModel, SmileSectionSlice, black76_undiscounted, sabr_z_over_chi,
};
use std::collections::BTreeMap;
use std::sync::Arc;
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
        if self.y_grid_points < 2
            || !self.y_std_devs.is_finite()
            || self.y_std_devs <= 0.0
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

    /// Exact conditional variance $\operatorname{Var}(x_{t + \Delta t} \mid x_t) = \int_t^{t+\Delta t} \sigma(u)^2 e^{2 a u}\,du$.
    /// Analytic and smooth across $a = 0$ for `f64`, `Dual`, and `Dual2`.
    pub fn variance(&self, t: f64, dt: f64) -> T {
        if dt <= f64::EPSILON {
            return T::zero();
        }
        let t_end = t + dt;
        let integrate_interval = |lo: f64, hi: f64| -> T {
            let h = hi - lo;
            if h <= 0.0 {
                return T::zero();
            }
            // \int_{lo}^{hi} e^{2 a u} du = e^{2 a lo} * h * (e^{2 a h} - 1) / (2 a h)
            //                             = e^{2 a lo} * h * decay_ratio(-2 a h).
            let exp_lo = (self.reversion * (2.0 * lo)).exp();
            exp_lo * (decay_ratio(-self.reversion * (2.0 * h)) * h)
        };
        if self.step_times.is_empty() {
            let s = self.volatilities[0];
            return s * s * integrate_interval(t, t_end);
        }
        let i = self.step_times.partition_point(|&tau| tau <= t);
        let j = self.step_times.partition_point(|&tau| tau <= t_end);
        let mut v = T::zero();
        for k in i..j {
            let lo = if k > 0 {
                self.step_times[k - 1].max(t)
            } else {
                t
            };
            let hi = self.step_times[k];
            let s = self.volatilities[k];
            v += s * s * integrate_interval(lo, hi);
        }
        let lo_last = if j > 0 {
            self.step_times[j - 1].max(t)
        } else {
            t
        };
        let s_last = self.volatilities[j.min(self.volatilities.len() - 1)];
        v + s_last * s_last * integrate_interval(lo_last, t_end)
    }

    #[inline]
    pub fn std_deviation(&self, t: f64, dt: f64) -> T {
        let var = self.variance(t, dt);
        if var.val() <= 0.0 {
            T::zero()
        } else {
            var.sqrt()
        }
    }

    /// Standard unconditional grid `[-std_devs, ..., +std_devs]` of length `2 * grid_points + 1`.
    pub fn standard_y_grid(std_devs: f64, grid_points: usize) -> Vec<f64> {
        let h = std_devs / grid_points as f64;
        let n = 2 * grid_points + 1;
        let mut out = Vec::with_capacity(n);
        let gp = grid_points as isize;
        for j in -gp..=gp {
            out.push((j as f64) * h);
        }
        out
    }

    /// Conditional standardized state grid at `big_t` given standardized state `y` at `t`,
    /// matching `QuantLib::Gaussian1dModel::yGrid(stdDevs, gridPoints, T, t, y)`.
    pub fn y_grid(&self, std_devs: f64, grid_points: usize, big_t: f64, t: f64, y: T) -> Vec<T> {
        let n = 2 * grid_points + 1;
        let sd_0_big_t = self.std_deviation(0.0, big_t);
        if sd_0_big_t.val() <= 0.0 {
            return vec![T::zero(); n];
        }
        let h = std_devs / grid_points as f64;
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
// Shared QuantLib-exact Monotonic Lagrange Cubic Spline & Gaussian Integrals
// =============================================================================

#[inline]
#[allow(clippy::too_many_arguments)]
fn lagrange_4pt_derivative<T: Real>(
    x0: f64,
    x1: f64,
    x2: f64,
    x3: f64,
    y0: T,
    y1: T,
    y2: T,
    y3: T,
    x_eval: f64,
) -> T {
    let l0 = ((x_eval - x1) * (x_eval - x2)
        + (x_eval - x0) * (x_eval - x2)
        + (x_eval - x0) * (x_eval - x1))
        / ((x0 - x1) * (x0 - x2) * (x0 - x3));
    let l1 = ((x_eval - x0) * (x_eval - x2)
        + (x_eval - x0) * (x_eval - x3)
        + (x_eval - x2) * (x_eval - x3))
        / ((x1 - x0) * (x1 - x2) * (x1 - x3));
    let l2 = ((x_eval - x0) * (x_eval - x1)
        + (x_eval - x0) * (x_eval - x3)
        + (x_eval - x1) * (x_eval - x3))
        / ((x2 - x0) * (x2 - x1) * (x2 - x3));
    let l3 = ((x_eval - x0) * (x_eval - x1)
        + (x_eval - x0) * (x_eval - x2)
        + (x_eval - x1) * (x_eval - x2))
        / ((x3 - x0) * (x3 - x1) * (x3 - x2));
    y0 * l0 + y1 * l1 + y2 * l2 + y3 * l3
}

/// QuantLib `CubicInterpolation(Spline, monotonic, Lagrange, 0, Lagrange, 0)` representation:
/// on `[x[j], x[j+1]]`, $S(z) = y_j + a_j (z - x_j) + b_j (z - x_j)^2 + c_j (z - x_j)^3$.
#[derive(Clone, Debug)]
pub(crate) struct QlMonotonicCubicSpline<T: Real> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    pub a: Vec<T>,
    pub b: Vec<T>,
    pub c: Vec<T>,
}

impl<T: Real> QlMonotonicCubicSpline<T> {
    pub fn new(x: &[f64], y: &[T], monotonic: bool) -> Self {
        let n = x.len();
        assert!(n >= 2 && x.len() == y.len());
        if n == 2 {
            let s0 = (y[1] - y[0]) / (x[1] - x[0]);
            return Self {
                x: x.to_vec(),
                y: y.to_vec(),
                a: vec![s0],
                b: vec![T::zero()],
                c: vec![T::zero()],
            };
        }
        let mut dx = Vec::with_capacity(n - 1);
        let mut sec = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let h = x[i + 1] - x[i];
            dx.push(h);
            sec.push((y[i + 1] - y[i]) / h);
        }

        let mut lo = vec![T::zero(); n - 1];
        let mut di = vec![T::zero(); n];
        let mut up = vec![T::zero(); n - 1];
        let mut rhs = vec![T::zero(); n];

        if n >= 4 {
            di[0] = T::one();
            up[0] = T::zero();
            rhs[0] = lagrange_4pt_derivative(x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], x[0]);

            lo[n - 2] = T::zero();
            di[n - 1] = T::one();
            rhs[n - 1] = lagrange_4pt_derivative(
                x[n - 4],
                x[n - 3],
                x[n - 2],
                x[n - 1],
                y[n - 4],
                y[n - 3],
                y[n - 2],
                y[n - 1],
                x[n - 1],
            );
        } else {
            // n == 3 fallback: natural second-derivative boundary condition
            di[0] = T::from_f64(2.0);
            up[0] = T::one();
            rhs[0] = sec[0] * 3.0;
            lo[n - 2] = T::one();
            di[n - 1] = T::from_f64(2.0);
            rhs[n - 1] = sec[n - 2] * 3.0;
        }

        for i in 1..n - 1 {
            lo[i - 1] = T::from_f64(dx[i]);
            di[i] = T::from_f64(2.0 * (dx[i] + dx[i - 1]));
            up[i] = T::from_f64(dx[i - 1]);
            rhs[i] = (sec[i - 1] * dx[i] + sec[i] * dx[i - 1]) * 3.0;
        }

        let mut tmp = vec![T::zero(); n];
        let mut scratch = vec![T::zero(); n];
        solve_tridiagonal(&lo, &di, &up, &rhs, &mut tmp, &mut scratch);

        // Hyman (1983) monotonicity-constrained slope filter matching QuantLib CubicInterpolationImpl
        if monotonic {
            for i in 0..n {
                if i == 0 {
                    if tmp[0].val() * sec[0].val() > 0.0 {
                        let sgn = if tmp[0].val() >= 0.0 { 1.0 } else { -1.0 };
                        tmp[0] = tmp[0].abs().min_val(sec[0].abs() * 3.0) * sgn;
                    } else {
                        tmp[0] = T::zero();
                    }
                } else if i == n - 1 {
                    if tmp[n - 1].val() * sec[n - 2].val() > 0.0 {
                        let sgn = if tmp[n - 1].val() >= 0.0 { 1.0 } else { -1.0 };
                        tmp[n - 1] = tmp[n - 1].abs().min_val(sec[n - 2].abs() * 3.0) * sgn;
                    } else {
                        tmp[n - 1] = T::zero();
                    }
                } else {
                    let pm = (sec[i - 1] * dx[i] + sec[i] * dx[i - 1]) / (dx[i - 1] + dx[i]);
                    let mut m_bound =
                        sec[i - 1].abs().min_val(sec[i].abs()).min_val(pm.abs()) * 3.0;
                    if i > 1
                        && (sec[i - 1].val() - sec[i - 2].val()) * (sec[i].val() - sec[i - 1].val())
                            > 0.0
                    {
                        let pd = (sec[i - 1] * (2.0 * dx[i - 1] + dx[i - 2])
                            - sec[i - 2] * dx[i - 1])
                            / (dx[i - 2] + dx[i - 1]);
                        if pm.val() * pd.val() > 0.0
                            && pm.val() * (sec[i - 1].val() - sec[i - 2].val()) > 0.0
                        {
                            m_bound = m_bound.max_val(pm.abs().min_val(pd.abs()) * 1.5);
                        }
                    }
                    if i < n - 2
                        && (sec[i].val() - sec[i - 1].val()) * (sec[i + 1].val() - sec[i].val())
                            > 0.0
                    {
                        let pu = (sec[i] * (2.0 * dx[i] + dx[i + 1]) - sec[i + 1] * dx[i])
                            / (dx[i] + dx[i + 1]);
                        if pm.val() * pu.val() > 0.0
                            && -pm.val() * (sec[i].val() - sec[i - 1].val()) > 0.0
                        {
                            m_bound = m_bound.max_val(pm.abs().min_val(pu.abs()) * 1.5);
                        }
                    }
                    if tmp[i].val() * pm.val() > 0.0 {
                        let sgn = if tmp[i].val() >= 0.0 { 1.0 } else { -1.0 };
                        tmp[i] = tmp[i].abs().min_val(m_bound) * sgn;
                    } else {
                        tmp[i] = T::zero();
                    }
                }
            }
        }

        let mut a = Vec::with_capacity(n - 1);
        let mut b = Vec::with_capacity(n - 1);
        let mut c = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let h = dx[i];
            a.push(tmp[i]);
            b.push((sec[i] * 3.0 - tmp[i + 1] - tmp[i] * 2.0) / h);
            c.push((tmp[i + 1] + tmp[i] - sec[i] * 2.0) / (h * h));
        }
        Self {
            x: x.to_vec(),
            y: y.to_vec(),
            a,
            b,
            c,
        }
    }

    #[inline]
    fn locate(&self, zv: f64) -> usize {
        let n = self.x.len();
        if zv <= self.x[0] {
            0
        } else if zv >= self.x[n - 1] {
            n - 2
        } else {
            self.x
                .partition_point(|&v| v <= zv)
                .saturating_sub(1)
                .min(n - 2)
        }
    }

    /// Evaluate the spline with cubic piece extrapolation outside `[x[0], x[n-1]]`.
    #[inline]
    pub fn eval(&self, z: T) -> T {
        let j = self.locate(z.val());
        let dz = z - T::from_f64(self.x[j]);
        self.y[j] + dz * (self.a[j] + dz * (self.b[j] + dz * self.c[j]))
    }

    /// Evaluate the spline with flat constant clamping outside `[x[0], x[n-1]]`,
    /// matching `FlatExtrapolator(CubicInterpolation)` on `MarkovFunctional::numeraire_`.
    #[inline]
    pub fn eval_flat(&self, z: T) -> T {
        let n = self.x.len();
        if z.val() <= self.x[0] {
            return self.y[0];
        }
        if z.val() >= self.x[n - 1] {
            return self.y[n - 1];
        }
        self.eval(z)
    }

    /// Evaluate `(S(z), dS/dz, d^2S/dz^2)` with flat clamping outside `[x[0], x[n-1]]`.
    #[inline]
    pub fn eval_flat_jet(&self, z: T) -> (T, T, f64) {
        let n = self.x.len();
        let zv = z.val();
        if zv <= self.x[0] {
            return (self.y[0], T::zero(), 0.0);
        }
        if zv >= self.x[n - 1] {
            return (self.y[n - 1], T::zero(), 0.0);
        }
        let j = self.locate(zv);
        let dz = z - T::from_f64(self.x[j]);
        let dz_v = dz.val();
        let v = self.y[j] + dz * (self.a[j] + dz * (self.b[j] + dz * self.c[j]));
        let d1 = self.a[j] + dz * (self.b[j] * 2.0 + dz * (self.c[j] * 3.0));
        let d2 = self.b[j].val() * 2.0 + dz_v * (self.c[j].val() * 6.0);
        (v, d1, d2)
    }

    /// Integrate $\int_{-\infty}^{+\infty} S(z)\,\phi(z)\,dz$ with the requested wing policy.
    /// For `Cubic`, `tail_call` selects `Some(true)` -> right-wing cubic only (Call),
    /// `Some(false)` -> left-wing cubic only (Put), or `None` -> both wings.
    pub fn integrate_gaussian(
        &self,
        extrapolation: MfPayoffExtrapolation,
        tail_call: Option<bool>,
    ) -> T {
        let n = self.x.len();
        let mut acc = T::zero();
        for j in 0..n - 1 {
            acc += gaussian_shifted_cubic_integral(
                self.c[j],
                self.b[j],
                self.a[j],
                self.y[j],
                self.x[j],
                self.x[j],
                self.x[j + 1],
            );
        }
        match extrapolation {
            MfPayoffExtrapolation::None => {}
            MfPayoffExtrapolation::Flat => {
                acc += self.y[n - 1] * normal_prob_interval(self.x[n - 1], 100.0);
                acc += self.y[0] * normal_prob_interval(-100.0, self.x[0]);
            }
            MfPayoffExtrapolation::Cubic => {
                let last = n - 2;
                if tail_call.unwrap_or(true) {
                    acc += gaussian_shifted_cubic_integral(
                        self.c[last],
                        self.b[last],
                        self.a[last],
                        self.y[last],
                        self.x[last],
                        self.x[n - 1],
                        100.0,
                    );
                }
                if !tail_call.unwrap_or(false) {
                    acc += gaussian_shifted_cubic_integral(
                        self.c[0], self.b[0], self.a[0], self.y[0], self.x[0], -100.0, self.x[0],
                    );
                }
            }
        }
        acc
    }
}

#[inline]
pub(crate) fn normal_prob_interval(y0: f64, y1: f64) -> f64 {
    if y1 <= y0 {
        return 0.0;
    }
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    if y0 >= 0.0 {
        0.5 * (erfc(y0 * s2) - erfc(y1 * s2))
    } else if y1 <= 0.0 {
        0.5 * (erfc(-y1 * s2) - erfc(-y0 * s2))
    } else {
        1.0 - 0.5 * (erfc(y1 * s2) + erfc(-y0 * s2))
    }
}

#[inline]
fn std_norm_pdf(y: f64) -> f64 {
    (-0.5 * y * y).exp() / std::f64::consts::TAU.sqrt()
}

/// Exact non-cancelling integral $\int_{x_0}^{x_1} \bigl(e + d(y - h) + c(y - h)^2 + b(y - h)^3\bigr)\phi(y)\,dy$
/// matching `QuantLib::Gaussian1dModel::gaussianShiftedPolynomialIntegral(0, b, c, d, e, h, x0, x1)`
/// without catastrophic polynomial-expansion cancellation in extreme Gaussian wings.
pub(crate) fn gaussian_shifted_cubic_integral<T: Real>(
    b_cub: T,
    c_quad: T,
    d_lin: T,
    e_const: T,
    h: f64,
    x0: f64,
    x1: f64,
) -> T {
    if x1 <= x0 {
        return T::zero();
    }
    // On bounded panels of moderate width, 16-point Gauss–Legendre is exact to ~1e-16
    // with strictly positive weights and zero subtraction cancellation at large |h|.
    if x1 - x0 <= 4.0 {
        let rule = gauss_legendre(16);
        let mid = 0.5 * (x0 + x1);
        let half = 0.5 * (x1 - x0);
        let mut m0 = 0.0;
        let mut m1 = 0.0;
        let mut m2 = 0.0;
        let mut m3 = 0.0;
        for (&nd, &wt) in rule.nodes().iter().zip(rule.weights()) {
            let y = mid + half * nd;
            let u = y - h;
            let w_phi = half * wt * std_norm_pdf(y);
            let u2 = u * u;
            m0 += w_phi;
            m1 += w_phi * u;
            m2 += w_phi * u2;
            m3 += w_phi * u2 * u;
        }
        return e_const * m0 + d_lin * m1 + c_quad * m2 + b_cub * m3;
    }

    // Wide or tail interval (e.g. [z_max, 100] or [-100, z_min]): re-center around the nearer
    // finite endpoint z_anchor so u = y - z_anchor has exact positive tail moments J_k.
    if x0 >= 0.0 {
        let delta = x0 - h;
        let p0 = e_const + (d_lin + (c_quad + b_cub * delta) * delta) * delta;
        let p1 = d_lin + (c_quad * 2.0 + b_cub * (3.0 * delta)) * delta;
        let p2 = c_quad + b_cub * (3.0 * delta);
        let (j0, j1, j2, j3) = upper_tail_moments(x0, x1);
        return p0 * j0 + p1 * j1 + p2 * j2 + b_cub * j3;
    }
    if x1 <= 0.0 {
        let delta = x1 - h;
        let p0 = e_const + (d_lin + (c_quad + b_cub * delta) * delta) * delta;
        let p1 = d_lin + (c_quad * 2.0 + b_cub * (3.0 * delta)) * delta;
        let p2 = c_quad + b_cub * (3.0 * delta);
        // Let v = x1 - y >= 0 on [x0, x1]: y - x1 = -v.
        let (j0, j1, j2, j3) = upper_tail_moments(-x1, -x0);
        return p0 * j0 - p1 * j1 + p2 * j2 - b_cub * j3;
    }
    // Straddling 0: split at 0.
    gaussian_shifted_cubic_integral(b_cub, c_quad, d_lin, e_const, h, x0, 0.0)
        + gaussian_shifted_cubic_integral(b_cub, c_quad, d_lin, e_const, h, 0.0, x1)
}

/// Moments $J_k = \int_a^b (y - a)^k \phi(y)\,dy$ for $0 \le a < b$.
fn upper_tail_moments(a: f64, b: f64) -> (f64, f64, f64, f64) {
    if a > 38.0 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    if a >= 4.0 && b >= a + 20.0 {
        // Non-cancelling Gauss–Laguerre / asymptotic Mills moments on [a, +inf):
        // Map u = t / a, or integrate directly with 24-pt Gauss-Legendre on [a, a + 14] (since phi(a+14)/phi(a) < e^{-98}).
        let hi = b.min(a + 14.0);
        let rule = gauss_legendre(24);
        let mid = 0.5 * (a + hi);
        let half = 0.5 * (hi - a);
        let mut j = (0.0, 0.0, 0.0, 0.0);
        for (&nd, &wt) in rule.nodes().iter().zip(rule.weights()) {
            let y = mid + half * nd;
            let u = y - a;
            let w_phi = half * wt * std_norm_pdf(y);
            let u2 = u * u;
            j.0 += w_phi;
            j.1 += w_phi * u;
            j.2 += w_phi * u2;
            j.3 += w_phi * u2 * u;
        }
        return j;
    }
    let m0 = normal_prob_interval(a, b);
    let pa = std_norm_pdf(a);
    let pb = std_norm_pdf(b);
    let m1 = pa - pb;
    let m2 = m0 + a * pa - b * pb;
    let m3 = (a * a + 2.0) * pa - (b * b + 2.0) * pb;
    let j0 = m0;
    let j1 = m1 - a * m0;
    let j2 = m2 - 2.0 * a * m1 + a * a * m0;
    let j3 = m3 - 3.0 * a * m2 + 3.0 * a * a * m1 - a * a * a * m0;
    (j0.max(0.0), j1.max(0.0), j2.max(0.0), j3.max(0.0))
}

// =============================================================================
// Calibration Slice Smile Representation
// =============================================================================

struct RawSmileSliceAdapter {
    forward: f64,
    expiry: f64,
    shift: f64,
    source: MfSmileSource<f64>,
}

impl SmileSectionSlice for RawSmileSliceAdapter {
    fn forward(&self) -> f64 {
        self.forward
    }
    fn expiry(&self) -> f64 {
        self.expiry
    }
    fn shift(&self) -> f64 {
        self.shift
    }
    fn volatility(&self, strike: f64) -> f64 {
        match &self.source {
            MfSmileSource::Flat { volatility, .. } => *volatility,
            MfSmileSource::Sabr {
                alpha,
                beta,
                nu,
                rho,
                shift,
                normal,
            } => {
                let f = (self.forward + shift).max(1e-12);
                let k = (strike + shift).max(1e-12);
                if *normal {
                    let l = (f / k).ln();
                    let prod = f * k;
                    let m = prod.powf((1.0 - *beta) / 2.0);
                    let z = nu / alpha * m * l;
                    let l2 = l * l;
                    let c = l2 * (1.0 - *beta).powi(2);
                    let chord =
                        (1.0 + l2 / 24.0 + l2 * l2 / 1920.0) / (1.0 + c / 24.0 + c * c / 1920.0);
                    let corr = -(alpha / m).powi(2) * (*beta * (2.0 - *beta) / 24.0)
                        + rho * nu * alpha / m * (*beta / 4.0)
                        + (2.0 - 3.0 * rho * rho) * nu * nu / 24.0;
                    alpha
                        * prod.powf(*beta / 2.0)
                        * chord
                        * sabr_z_over_chi(z, *rho)
                        * (1.0 + corr * self.expiry)
                } else {
                    AdSabrSmile {
                        forward: f,
                        expiry: self.expiry,
                        alpha: *alpha,
                        beta: *beta,
                        rho: *rho,
                        nu: *nu,
                    }
                    .vol(k)
                }
            }
            MfSmileSource::InterpolatedBlack {
                strikes,
                black_vols,
                ..
            } => {
                let n = strikes.len();
                if strike <= strikes[0] {
                    black_vols[0]
                } else if strike >= strikes[n - 1] {
                    black_vols[n - 1]
                } else {
                    let idx = strikes
                        .partition_point(|&x| x <= strike)
                        .saturating_sub(1)
                        .min(n - 2);
                    let w = (strike - strikes[idx]) / (strikes[idx + 1] - strikes[idx]);
                    black_vols[idx] + w * (black_vols[idx + 1] - black_vols[idx])
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct RawSmileData<T: Real> {
    expiry_time: f64,
    forward: T,
    annuity: T,
    source: MfSmileSource<T>,
}

impl<T: Real> RawSmileData<T> {
    fn to_primal(&self) -> RawSmileData<f64> {
        RawSmileData {
            expiry_time: self.expiry_time,
            forward: self.forward.val(),
            annuity: self.annuity.val(),
            source: to_primal_smile_source(&self.source),
        }
    }

    fn undiscounted_option_ad(&self, strike: T, is_call: bool) -> Result<T, MarkovFunctionalError> {
        match &self.source {
            MfSmileSource::Flat { model, volatility } => Ok(model.unit_price(
                self.forward,
                strike,
                self.expiry_time,
                *volatility,
                is_call,
            )?),
            MfSmileSource::Sabr {
                alpha,
                beta,
                nu,
                rho,
                shift,
                normal,
            } => {
                let f_s = self.forward + *shift;
                let k_s = strike + *shift;
                if f_s.val() <= 0.0 {
                    return Err(MarkovFunctionalError::InvalidSmile);
                }
                if !*normal && k_s.val() <= 1e-15 {
                    let d = f_s - k_s;
                    let intr = if is_call {
                        d.max_val(T::zero())
                    } else {
                        (-d).max_val(T::zero())
                    };
                    return Ok(intr);
                }
                let vol = if *normal {
                    if k_s.val() <= 1e-12 {
                        return Err(MarkovFunctionalError::InvalidSmile);
                    }
                    let l = (f_s / k_s).ln();
                    let prod = f_s * k_s;
                    let m = prod.powf((1.0 - *beta) / 2.0);
                    let z = *nu / *alpha * m * l;
                    let l2 = l * l;
                    let c = l2 * (1.0 - *beta).powi(2);
                    let chord = (T::one() + l2 / 24.0 + l2 * l2 / 1920.0)
                        / (T::one() + c / 24.0 + c * c / 1920.0);
                    let corr = -(*alpha / m) * (*alpha / m) * (*beta * (2.0 - *beta) / 24.0)
                        + *rho * *nu * *alpha / m * (*beta / 4.0)
                        + (T::from_f64(2.0) - *rho * *rho * 3.0) * *nu * *nu / 24.0;
                    *alpha
                        * prod.powf(*beta / 2.0)
                        * chord
                        * sabr_z_over_chi(z, *rho)
                        * corr.mul_add(T::from_f64(self.expiry_time), T::one())
                } else {
                    AdSabrSmile {
                        forward: f_s,
                        expiry: T::from_f64(self.expiry_time),
                        alpha: *alpha,
                        beta: T::from_f64(*beta),
                        rho: *rho,
                        nu: *nu,
                    }
                    .vol(k_s)
                };
                if *normal {
                    Ok(OptionletModel::Normal.unit_price(
                        self.forward,
                        strike,
                        self.expiry_time,
                        vol,
                        is_call,
                    )?)
                } else {
                    Ok((OptionletModel::ShiftedLognormal {
                        shift: T::from_f64(*shift),
                    })
                    .unit_price(
                        self.forward,
                        strike,
                        self.expiry_time,
                        vol,
                        is_call,
                    )?)
                }
            }
            MfSmileSource::InterpolatedBlack {
                strikes,
                black_vols,
                shift,
            } => {
                let f_s = self.forward + *shift;
                let k_s = strike + *shift;
                if k_s.val() <= 1e-15 {
                    let d = f_s - k_s;
                    let intr = if is_call {
                        d.max_val(T::zero())
                    } else {
                        (-d).max_val(T::zero())
                    };
                    return Ok(intr);
                }
                let n = strikes.len();
                let kv = strike.val();
                let vol = if kv <= strikes[0] {
                    T::from_f64(black_vols[0])
                } else if kv >= strikes[n - 1] {
                    T::from_f64(black_vols[n - 1])
                } else {
                    let idx = strikes
                        .partition_point(|&x| x <= kv)
                        .saturating_sub(1)
                        .min(n - 2);
                    let w = (strike - strikes[idx]) / (strikes[idx + 1] - strikes[idx]);
                    T::from_f64(black_vols[idx]) + w * (black_vols[idx + 1] - black_vols[idx])
                };
                Ok(black76_undiscounted(
                    f_s,
                    k_s,
                    vol,
                    T::from_f64(self.expiry_time),
                    is_call,
                ))
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum KahalePieceAd<T: Real> {
    BlackFunctional { f: T, s: T, a: T, b: T, f_plus_b: T },
    Exponential { alpha: T, beta: T },
}

impl<T: Real> KahalePieceAd<T> {
    fn to_primal(self) -> KahalePieceAd<f64> {
        match self {
            Self::BlackFunctional {
                f,
                s,
                a,
                b,
                f_plus_b,
            } => KahalePieceAd::BlackFunctional {
                f: f.val(),
                s: s.val(),
                a: a.val(),
                b: b.val(),
                f_plus_b: f_plus_b.val(),
            },
            Self::Exponential { alpha, beta } => KahalePieceAd::Exponential {
                alpha: alpha.val(),
                beta: beta.val(),
            },
        }
    }

    #[inline]
    fn eval_undiscounted(&self, ks: T, f_s: T, is_call: bool) -> T {
        match *self {
            Self::Exponential { alpha, beta } => {
                let call = (-alpha * ks + beta).exp();
                if is_call { call } else { call + ks - f_s }
            }
            Self::BlackFunctional {
                f,
                s,
                a,
                b,
                f_plus_b,
            } => eval_kahale_black_piece_ad(f, s, a, b, f_plus_b, ks, f_s, is_call),
        }
    }
}

#[inline]
fn kahale_otm_put_ad<T: Real>(f: T, ks: T, s: T) -> T {
    let d1 = (f / ks).ln() / s + s * 0.5;
    let d2 = d1 - s;
    if d2.val() > 8.0 {
        ks * d2.norm_pdf() * (kahale_mills_ratio_ad(d2) - kahale_mills_ratio_ad(d1))
    } else if d1.val() > 8.0 {
        ks * (-d2).norm_cdf() - ks * d2.norm_pdf() * kahale_mills_ratio_ad(d1)
    } else {
        black76_undiscounted(f, ks, s, T::one(), false)
    }
}

#[inline]
fn kahale_otm_call_ad<T: Real>(f: T, ks: T, s: T) -> T {
    let d1 = (f / ks).ln() / s + s * 0.5;
    let d2 = d1 - s;
    if d1.val() < -8.0 {
        ks * d2.norm_pdf() * (kahale_mills_ratio_ad(-d1) - kahale_mills_ratio_ad(-d2))
    } else if d2.val() < -8.0 {
        f * d1.norm_cdf() - ks * d2.norm_pdf() * kahale_mills_ratio_ad(-d2)
    } else {
        black76_undiscounted(f, ks, s, T::one(), true)
    }
}

#[inline]
fn kahale_anchor_b_and_f_plus_b<T: Real>(f: T, s: T, a: T, k0: T, c0: T) -> (T, T) {
    if s.val() <= f64::EPSILON {
        if k0.val() < f.val() {
            let f_plus_b = c0 + (T::one() - a) * k0;
            (f_plus_b - f, f_plus_b)
        } else {
            let b = c0 - a * k0;
            (b, f + b)
        }
    } else if k0.val() < f.val() {
        let put0 = kahale_otm_put_ad(f, k0, s);
        let f_plus_b = c0 + (T::one() - a) * k0 - put0;
        (f_plus_b - f, f_plus_b)
    } else {
        let call0 = kahale_otm_call_ad(f, k0, s);
        let b = c0 - a * k0 - call0;
        (b, f + b)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_kahale_black_piece_ad<T: Real>(
    f: T,
    s: T,
    a: T,
    b: T,
    f_plus_b: T,
    ks: T,
    f_s: T,
    is_call: bool,
) -> T {
    if is_call {
        if ks.val() <= 0.0 {
            return f_plus_b;
        }
        if s.val() <= f64::EPSILON {
            let intrinsic = (f - ks).max_val(T::zero());
            return intrinsic + a * ks + b;
        }
        if ks.val() < f.val() {
            let put_bs = kahale_otm_put_ad(f, ks, s);
            f_plus_b + (a - 1.0) * ks + put_bs
        } else {
            let call_bs = kahale_otm_call_ad(f, ks, s);
            call_bs + a * ks + b
        }
    } else {
        if ks.val() <= 0.0 {
            return f_plus_b - f_s;
        }
        if s.val() <= f64::EPSILON {
            let intrinsic = (f - ks).max_val(T::zero());
            return intrinsic + (a + 1.0) * ks + (b - f_s);
        }
        if ks.val() <= f.val() {
            let put_bs = kahale_otm_put_ad(f, ks, s);
            put_bs + a * ks + (f_plus_b - f_s)
        } else {
            let call_bs = kahale_otm_call_ad(f, ks, s);
            call_bs + (a + 1.0) * ks + (b - f_s)
        }
    }
}

#[inline]
fn kahale_mills_ratio_ad<T: Real>(x: T) -> T {
    if x.val() <= 8.0 {
        let pdf = x.norm_pdf();
        let cdf_neg = erfc(x * std::f64::consts::FRAC_1_SQRT_2) * 0.5;
        cdf_neg / pdf
    } else {
        let inv = T::one() / x;
        let inv2 = inv * inv;
        let mut term = inv;
        let mut sum = term;
        for n in 1..24 {
            term = term * inv2 * (-(2 * n - 1) as f64);
            sum += term;
            if term.val().abs() <= f64::EPSILON * sum.val().abs() {
                break;
            }
        }
        sum
    }
}

const DEFAULT_KAHALE_MONEYNESS_GRID: [f64; 21] = [
    0.0, 0.01, 0.05, 0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0, 1.25, 1.5, 1.75, 2.0,
    5.0, 7.5, 10.0, 15.0, 20.0,
];

#[inline]
fn kahale_af_check_ad<T: Real>(k: &[T], c: &[T], i0: usize, i: usize, i1: usize) -> bool {
    if i == 0 {
        return true;
    }
    let im = if i > i0 { i - 1 } else { 0 };
    let q1 = (c[i].val() - c[im].val()) / (k[i].val() - k[im].val());
    if !(-1.0..=0.0).contains(&q1) {
        return false;
    }
    if i >= i1 {
        return true;
    }
    let q2 = (c[i + 1].val() - c[i].val()) / (k[i + 1].val() - k[i].val());
    q1 <= q2 && q2 <= 0.0
}

fn locate_kahale_af_core_ad<T: Real>(
    k: &mut Vec<T>,
    c: &mut Vec<T>,
    f_shifted: f64,
    delete_arbitrage_points: bool,
) -> Result<(usize, usize), MarkovFunctionalError> {
    if k.len() < 3 {
        return Err(MarkovFunctionalError::InvalidSmile);
    }
    let mut central = k
        .partition_point(|x| x.val() <= f_shifted - f64::EPSILON)
        .clamp(1, k.len() - 2);
    while central < k.len() - 1 && !kahale_af_check_ad(k, c, central, central, central + 1) {
        central += 1;
    }
    if central >= k.len() {
        return Err(MarkovFunctionalError::InvalidSmile);
    }
    let mut left_idx = central;
    let mut right_idx = central;
    let mut done = false;
    while !done {
        done = true;
        let mut is_af = true;
        while is_af && right_idx < k.len() - 1 {
            right_idx += 1;
            is_af = kahale_af_check_ad(k, c, left_idx, right_idx, right_idx)
                && kahale_af_check_ad(k, c, left_idx, right_idx - 1, right_idx);
        }
        if !is_af {
            right_idx -= 1;
        }
        is_af = true;
        while is_af && left_idx > 1 {
            left_idx -= 1;
            is_af = kahale_af_check_ad(k, c, left_idx, left_idx, right_idx)
                && kahale_af_check_ad(k, c, left_idx, left_idx + 1, right_idx);
        }
        if !is_af {
            left_idx += 1;
        }
        if right_idx < left_idx {
            right_idx = left_idx;
        }
        if delete_arbitrage_points && left_idx > 1 {
            k.remove(left_idx - 1);
            c.remove(left_idx - 1);
            left_idx -= 1;
            right_idx = right_idx.saturating_sub(1);
            done = false;
        }
        if delete_arbitrage_points && right_idx < k.len() - 1 {
            k.remove(right_idx + 1);
            c.remove(right_idx + 1);
            right_idx = right_idx.saturating_sub(1).max(left_idx);
            done = false;
        }
    }
    if right_idx <= left_idx {
        return Err(MarkovFunctionalError::InvalidSmile);
    }
    Ok((left_idx, right_idx))
}

fn try_lift_kahale_left_wing_ad<T: Real>(k1: T, c0: T, c1: T, c1p: T) -> Option<KahalePieceAd<T>> {
    let k1v = k1.val();
    let c0v = c0.val();
    let c1v = c1.val();
    let c1pv = c1p.val();
    if !(c1pv > -1.0 && c1pv < 0.0) {
        return None;
    }
    let d21_0 = try_inv_norm_cdf_f64(-c1pv).ok()?;
    let pdf_0 = (-0.5 * d21_0 * d21_0).exp() / std::f64::consts::TAU.sqrt();
    let res_f64 = |s: f64| -> f64 {
        let s = s.max(0.0);
        if s == 0.0 {
            (c0v - k1v) - c1v
        } else {
            c0v - c1v + k1v * c1pv - k1v * pdf_0 * kahale_mills_ratio_ad(d21_0 + s)
        }
    };
    let r_lo = res_f64(0.0);
    let r_hi = res_f64(5.0);
    if !r_lo.is_finite() || !r_hi.is_finite() || r_lo >= 0.0 || r_hi <= 0.0 {
        return None;
    }
    let s_star = brent_solve(res_f64, 0.0, 5.0, 1e-12, 200).ok()?;
    let exp_arg = s_star * d21_0 + 0.5 * s_star * s_star;
    if !exp_arg.is_finite() || exp_arg > 650.0 {
        return None;
    }
    let f_scalar = k1v * exp_arg.exp();
    if !f_scalar.is_finite() || f_scalar <= 0.0 {
        return None;
    }
    let mid_ks = 0.5 * k1v;
    let dig_mid = if s_star <= f64::EPSILON {
        if mid_ks < f_scalar { 1.0 } else { 0.0 }
    } else {
        let d2 = (f_scalar / mid_ks).ln() / s_star - 0.5 * s_star;
        d2.norm_cdf().clamp(0.0, 1.0)
    };
    if !(dig_mid >= -c1pv - 1e-12 && dig_mid <= 1.0 + 1e-12) {
        return None;
    }

    let s_t = if -c1pv > 1e-13 && -c1pv < 1.0 - 1e-13 {
        let d21 = inv_norm_cdf(-c1p);
        let scale = k1 * d21.norm_pdf();
        let s0 = T::from_f64(s_star);
        let d1_0 = d21 + s0;
        let m_0 = kahale_mills_ratio_ad(d1_0);
        let f_x = scale * (T::one() - d1_0 * m_0);
        let d1v = d1_0.val();
        let f_xx = scale.val() * (d1v - (d1v * d1v + 1.0) * m_0.val());
        if f_x.val().abs() > 1e-14 && f_x.all_lanes_finite() {
            let lifted_s = try_ift_lift_1d(
                s_star,
                |s| c0 - c1 + k1 * c1p - scale * kahale_mills_ratio_ad(d21 + s),
                f_x,
                f_xx,
            )
            .unwrap_or_else(|_| T::from_f64(s_star));
            let f_t = k1 * (lifted_s * d21 + lifted_s * lifted_s * 0.5).exp();
            if f_t.all_lanes_finite() {
                let b_t = c0 - f_t;
                return Some(KahalePieceAd::BlackFunctional {
                    f: f_t,
                    s: lifted_s,
                    a: T::zero(),
                    b: b_t,
                    f_plus_b: c0,
                });
            }
        }
        T::from_f64(s_star)
    } else {
        T::from_f64(s_star)
    };
    let f_t = T::from_f64(f_scalar);
    let b_t = c0 - f_t;
    Some(KahalePieceAd::BlackFunctional {
        f: f_t,
        s: s_t,
        a: T::zero(),
        b: b_t,
        f_plus_b: c0,
    })
}

fn try_lift_kahale_right_wing_ad<T: Real>(k0: T, c0: T, cp0: T) -> Option<KahalePieceAd<T>> {
    let k0v = k0.val();
    let c0v = c0.val();
    let cp0v = cp0.val();
    if !(cp0v > -1.0 && cp0v < 0.0) || c0v <= 0.0 {
        return None;
    }
    let d20_0 = try_inv_norm_cdf_f64(-cp0v).ok()?;
    let eval_f_scalar = |s: f64| -> Option<f64> {
        let arg = s * d20_0 + 0.5 * s * s;
        if arg > 650.0 {
            None
        } else {
            let f = k0v * arg.exp();
            f.is_finite().then_some(f)
        }
    };
    let mut hi = 5.0_f64;
    while hi > 1e-6 && eval_f_scalar(hi).is_none() {
        hi *= 0.5;
    }
    eval_f_scalar(hi)?;
    let res_f64 = |s: f64| -> f64 {
        let s = s.max(0.0);
        let Some(f) = eval_f_scalar(s) else {
            return f64::NAN;
        };
        black76_undiscounted(f, k0v, s, 1.0, true) - c0v
    };
    let r_lo = res_f64(0.0);
    let r_hi = res_f64(hi);
    if !r_lo.is_finite() || !r_hi.is_finite() || r_lo > 0.0 || r_hi < 0.0 {
        return None;
    }
    let s_star = brent_solve(res_f64, 0.0, hi, 1e-12, 200).ok()?;
    let f_scalar = eval_f_scalar(s_star)?;
    if -cp0v > 1e-13 && -cp0v < 1.0 - 1e-13 {
        let d20 = inv_norm_cdf(-cp0);
        let pdf_d20 = d20.norm_pdf();
        let s0 = T::from_f64(s_star);
        let d1_0 = d20 + s0;
        let f_0 = k0 * (s0 * d20 + s0 * s0 * 0.5).exp();
        let cdf_d1 = d1_0.norm_cdf();
        let f_x = f_0 * d1_0 * cdf_d1 + k0 * pdf_d20;
        let d1v = d1_0.val();
        let f_xx = f_0.val() * (d1v * d1v + 1.0) * cdf_d1.val() + d1v * k0v * pdf_d20.val();
        if f_x.val().abs() > 1e-14 && f_x.all_lanes_finite() {
            let s_t = try_ift_lift_1d(
                s_star,
                |s| {
                    let f = k0 * (s * d20 + s * s * 0.5).exp();
                    black76_undiscounted(f, k0, s, T::one(), true) - c0
                },
                f_x,
                f_xx,
            )
            .unwrap_or_else(|_| T::from_f64(s_star));
            let f_t = k0 * (s_t * d20 + s_t * s_t * 0.5).exp();
            if f_t.all_lanes_finite() {
                return Some(KahalePieceAd::BlackFunctional {
                    f: f_t,
                    s: s_t,
                    a: T::zero(),
                    b: T::zero(),
                    f_plus_b: f_t,
                });
            }
        }
    }
    let f_t = T::from_f64(f_scalar);
    Some(KahalePieceAd::BlackFunctional {
        f: f_t,
        s: T::from_f64(s_star),
        a: T::zero(),
        b: T::zero(),
        f_plus_b: f_t,
    })
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn eval_kahale_interior_logit<U: Real>(
    u: U,
    k0: U,
    k1: U,
    c0: U,
    c1: U,
    cp0: U,
    cp1: U,
    log_dk: U,
) -> (U, U, U, U, U, U, U, U, U, U, U, U) {
    let delta = (U::one() + cp0) - cp1;
    let dc = cp1 - cp0;
    let (p1, q0, a) = if u.val() >= 0.0 {
        let em = (-u).exp();
        let denom = U::one() + em;
        let p1 = delta / denom;
        let q0 = delta * em / denom;
        (p1, q0, (U::one() + cp0) - q0)
    } else {
        let ep = u.exp();
        let denom = U::one() + ep;
        let p1 = delta * ep / denom;
        let q0 = delta / denom;
        (p1, q0, cp1 + p1)
    };
    let p0 = dc + p1;
    let q1 = dc + q0;
    let d20 = if q0.val() < 0.5 {
        -inv_norm_cdf(q0)
    } else {
        inv_norm_cdf(p0)
    };
    let d21 = if p1.val() < 0.5 {
        inv_norm_cdf(p1)
    } else {
        -inv_norm_cdf(q1)
    };
    let alpha = (d20 - d21) / log_dk;
    let s = -U::one() / alpha;
    let f = k0 * (s * d20 + s * s * 0.5).exp();
    let (b, f_plus_b) = kahale_anchor_b_and_f_plus_b(f, s, a, k0, c0);
    let c_k1 = eval_kahale_black_piece_ad(f, s, a, b, f_plus_b, k1, f, true);
    (f, s, a, b, f_plus_b, p0, q0, p1, q1, d20, d21, c_k1 - c1)
}

fn try_lift_kahale_interior_piece_ad<T: Real>(
    k0: T,
    k1: T,
    c0: T,
    c1: T,
    cp0: T,
    cp1: T,
) -> Option<KahalePieceAd<T>> {
    let sec = (c1 - c0) / (k1 - k0);
    let secv = sec.val();
    let cp0v = cp0.val();
    let cp1v = cp1.val();
    if (cp1v - cp0v).abs() <= 1e-14 && (secv - cp0v).abs() <= 1e-14 {
        let a = sec;
        let b = c0 - a * k0;
        return Some(KahalePieceAd::BlackFunctional {
            f: k0,
            s: T::zero(),
            a,
            b,
            f_plus_b: k0 + b,
        });
    }
    if !(cp0v >= -1.0 && cp0v < secv && secv < cp1v && cp1v <= 0.0) {
        return None;
    }
    let k0v = k0.val();
    let k1v = k1.val();
    let c0v = c0.val();
    let c1v = c1.val();
    let lo_bound = cp1v;
    let hi_bound = 1.0 + cp0v;
    if hi_bound <= lo_bound + 4.0 * f64::EPSILON {
        return None;
    }
    let log_dk_v = k0v.ln() - k1v.ln();

    let eval_scalar = |a: f64| -> Option<f64> {
        let p0 = -cp0v + a;
        let p1 = -cp1v + a;
        if !(p0 > 0.0 && p0 < 1.0 && p1 > 0.0 && p1 < 1.0) {
            return None;
        }
        let d20 = try_inv_norm_cdf_f64(p0).ok()?;
        let d21 = try_inv_norm_cdf_f64(p1).ok()?;
        let alpha = (d20 - d21) / log_dk_v;
        if !alpha.is_finite() || alpha >= 0.0 {
            return None;
        }
        let s = -1.0 / alpha;
        if !s.is_finite() || s <= 0.0 {
            return None;
        }
        let beta = d20 - alpha * k0v.ln();
        let exp_arg = s * (beta + 0.5 * s);
        if !exp_arg.is_finite() || exp_arg > 650.0 {
            return None;
        }
        let f = exp_arg.exp();
        if !f.is_finite() || f <= 0.0 {
            return None;
        }
        let c_tmp0 = if k0v < f {
            f + (a - 1.0) * k0v + black76_undiscounted(f, k0v, s, 1.0, false)
        } else {
            black76_undiscounted(f, k0v, s, 1.0, true) + a * k0v
        };
        let b = c0v - c_tmp0;
        let f_plus_b = f + b;
        let c_k1 = if k1v < f {
            f_plus_b + (a - 1.0) * k1v + black76_undiscounted(f, k1v, s, 1.0, false)
        } else {
            black76_undiscounted(f, k1v, s, 1.0, true) + a * k1v + b
        };
        let res = c_k1 - c1v;
        res.is_finite().then_some(res)
    };

    let span = hi_bound - lo_bound;
    let mid = 0.5 * (lo_bound + hi_bound);
    let mut a_lo = None;
    let mut d = 0.25 * span;
    for _ in 0..52 {
        let cand = lo_bound + d;
        if let Some(r) = eval_scalar(cand)
            && r >= 0.0
        {
            a_lo = Some(cand);
            break;
        }
        d *= 0.5;
    }
    let mut a_hi = None;
    let mut d = 0.25 * span;
    for _ in 0..52 {
        let cand = hi_bound - d;
        if let Some(r) = eval_scalar(cand)
            && r <= 0.0
        {
            a_hi = Some(cand);
            break;
        }
        d *= 0.5;
    }
    if let Some(r_mid) = eval_scalar(mid) {
        if r_mid >= 0.0 {
            a_lo = Some(a_lo.map_or(mid, |lo: f64| lo.max(mid)));
        } else {
            a_hi = Some(a_hi.map_or(mid, |hi: f64| hi.min(mid)));
        }
    }
    let (lo, hi) = a_lo.zip(a_hi)?;
    let a_star = brent_solve(|x| eval_scalar(x).unwrap_or(f64::NAN), lo, hi, 1e-12, 200).ok()?;
    eval_scalar(a_star)?;

    let u_init = ((a_star - lo_bound).max(1e-300) / (hi_bound - a_star).max(1e-300))
        .ln()
        .clamp(-650.0, 650.0);
    let eval_u_scalar = |u: f64| -> Option<f64> {
        if !u.is_finite() || u.abs() > 680.0 {
            return None;
        }
        let delta = hi_bound - lo_bound;
        let dc = cp1v - cp0v;
        let (p1, q0, a) = if u >= 0.0 {
            let em = (-u).exp();
            let denom = 1.0 + em;
            let p1 = delta / denom;
            let q0 = delta * em / denom;
            (p1, q0, hi_bound - q0)
        } else {
            let ep = u.exp();
            let denom = 1.0 + ep;
            let p1 = delta * ep / denom;
            let q0 = delta / denom;
            (p1, q0, lo_bound + p1)
        };
        let p0 = dc + p1;
        let q1 = dc + q0;
        if !(p0 > 0.0 && q0 > 0.0 && p1 > 0.0 && q1 > 0.0) {
            return None;
        }
        let d20 = if q0 < 0.5 {
            -try_inv_norm_cdf_f64(q0).ok()?
        } else {
            try_inv_norm_cdf_f64(p0).ok()?
        };
        let d21 = if p1 < 0.5 {
            try_inv_norm_cdf_f64(p1).ok()?
        } else {
            -try_inv_norm_cdf_f64(q1).ok()?
        };
        let alpha = (d20 - d21) / log_dk_v;
        if !alpha.is_finite() || alpha >= 0.0 {
            return None;
        }
        let s = -1.0 / alpha;
        if !s.is_finite() || s <= 0.0 {
            return None;
        }
        let exp_arg = s * d20 + 0.5 * s * s;
        if !exp_arg.is_finite() || exp_arg > 650.0 {
            return None;
        }
        let f = k0v * exp_arg.exp();
        if !f.is_finite() || f <= 0.0 {
            return None;
        }
        let (b, f_plus_b) = kahale_anchor_b_and_f_plus_b(f, s, a, k0v, c0v);
        let c_k1 = eval_kahale_black_piece_ad(f, s, a, b, f_plus_b, k1v, f, true);
        let res = c_k1 - c1v;
        res.is_finite().then_some(res)
    };

    let mut u_bracket = None;
    let mut step = 0.25_f64;
    for _ in 0..16 {
        let ulo = (u_init - step).max(-680.0);
        let uhi = (u_init + step).min(680.0);
        if let (Some(rlo), Some(rhi)) = (eval_u_scalar(ulo), eval_u_scalar(uhi))
            && rlo >= 0.0
            && rhi <= 0.0
        {
            u_bracket = Some((ulo, uhi));
            break;
        }
        step *= 2.0;
    }

    if let Some((ulo, uhi)) = u_bracket
        && let Ok(u_star) = brent_solve(
            |u| eval_u_scalar(u).unwrap_or(f64::NAN),
            ulo,
            uhi,
            1e-12,
            200,
        )
        && eval_u_scalar(u_star).is_some()
    {
        let log_dk = (k0 / k1).ln();
        let u0 = T::from_f64(u_star);
        let (f_0, s_0, _a_0, _b_0, _fpb_0, p0_0, q0_0, p1_0, q1_0, d20_0, d21_0, _r0) =
            eval_kahale_interior_logit(u0, k0, k1, c0, c1, cp0, cp1, log_dk);
        let delta_t = (T::one() + cp0) - cp1;
        let da_du = p1_0 * q0_0 / delta_t;
        let pdf20 = d20_0.norm_pdf();
        let pdf21 = d21_0.norm_pdf();
        let dd20_du = if q0_0.val() < 0.5 {
            (p1_0 / delta_t) * kahale_mills_ratio_ad(d20_0)
        } else {
            (q0_0 / delta_t) * (p1_0 / p0_0) * kahale_mills_ratio_ad(-d20_0)
        };
        let dd21_du = if p1_0.val() < 0.5 {
            (q0_0 / delta_t) * kahale_mills_ratio_ad(-d21_0)
        } else {
            (p1_0 / delta_t) * (q0_0 / q1_0) * kahale_mills_ratio_ad(d21_0)
        };
        let ds_du = s_0 * s_0 * ((dd20_du - dd21_du) / log_dk);
        let d10 = d20_0 + s_0;
        let d11 = d21_0 + s_0;
        let f_over_f_du = ds_du * d10 + s_0 * dd20_du;
        let f0_cdf_diff = if d10.val() > 0.0 && d11.val() > 0.0 {
            k0 * pdf20 * kahale_mills_ratio_ad(d10) - k1 * pdf21 * kahale_mills_ratio_ad(d11)
        } else if d10.val() < 0.0 && d11.val() < 0.0 {
            k1 * pdf21 * kahale_mills_ratio_ad(-d11) - k0 * pdf20 * kahale_mills_ratio_ad(-d10)
        } else {
            f_0 * (d11.norm_cdf() - d10.norm_cdf())
        };
        let f_u = f0_cdf_diff * f_over_f_du + (k1 - k0) * da_du + (k1 * pdf21 - k0 * pdf20) * ds_du;

        let f_uu = eval_kahale_interior_logit(
            ql_ad::Dual2::<1>::variable(u_star, 0),
            ql_ad::Dual2::from_value(k0v),
            ql_ad::Dual2::from_value(k1v),
            ql_ad::Dual2::from_value(c0v),
            ql_ad::Dual2::from_value(c1v),
            ql_ad::Dual2::from_value(cp0v),
            ql_ad::Dual2::from_value(cp1v),
            ql_ad::Dual2::from_value(log_dk_v),
        )
        .11
        .d2[0][0];

        if f_u.val().abs() > 1e-30 && f_u.all_lanes_finite() && f_uu.is_finite() {
            let u_t = try_ift_lift_1d(
                u_star,
                |u_in| eval_kahale_interior_logit(u_in, k0, k1, c0, c1, cp0, cp1, log_dk).11,
                f_u,
                f_uu,
            )
            .unwrap_or_else(|_| T::from_f64(u_star));
            let (f_t, s_t, a_t, b_t, f_plus_b_t, ..) =
                eval_kahale_interior_logit(u_t, k0, k1, c0, c1, cp0, cp1, log_dk);
            if f_t.all_lanes_finite()
                && s_t.all_lanes_finite()
                && a_t.all_lanes_finite()
                && b_t.all_lanes_finite()
                && f_plus_b_t.all_lanes_finite()
            {
                return Some(KahalePieceAd::BlackFunctional {
                    f: f_t,
                    s: s_t,
                    a: a_t,
                    b: b_t,
                    f_plus_b: f_plus_b_t,
                });
            }
        }
    }

    // Fallback: hold converged scalar `(f, s, a)` and anchor `(b, f_plus_b)` in `T` at `c0`
    let p0_star = -cp0v + a_star;
    let p1_star = -cp1v + a_star;
    let d20_s = try_inv_norm_cdf_f64(p0_star).ok()?;
    let d21_s = try_inv_norm_cdf_f64(p1_star).ok()?;
    let alpha_s = (d20_s - d21_s) / log_dk_v;
    let s_s = -1.0 / alpha_s;
    let beta_s = d20_s - alpha_s * k0v.ln();
    let f_s = (s_s * (beta_s + 0.5 * s_s)).exp();
    let f_t = T::from_f64(f_s);
    let s_t = T::from_f64(s_s);
    let a_t = T::from_f64(a_star);
    let (b_t, f_plus_b_t) = kahale_anchor_b_and_f_plus_b(f_t, s_t, a_t, k0, c0);
    Some(KahalePieceAd::BlackFunctional {
        f: f_t,
        s: s_t,
        a: a_t,
        b: b_t,
        f_plus_b: f_plus_b_t,
    })
}

fn build_kahale_pieces_ad<T: Real>(
    raw: &RawSmileData<T>,
    moneyness_grid: Option<&[f64]>,
    interpolate_interior: bool,
    exponential_right_wing: bool,
    delete_arbitrage_points: bool,
    gap: f64,
) -> Result<Vec<Option<KahalePieceAd<T>>>, MarkovFunctionalError> {
    let shift_t = raw.source.shift_ad();
    let f_s = raw.forward + shift_t;
    let raw_m = moneyness_grid.unwrap_or(&DEFAULT_KAHALE_MONEYNESS_GRID);

    let mut k_unshifted: Vec<T> = Vec::new();
    if raw_m.first().copied().unwrap_or(0.0) > f64::EPSILON {
        k_unshifted.push(-shift_t);
    }
    for &m in raw_m {
        k_unshifted.push(f_s * m - shift_t);
    }
    let mut k_shifted = Vec::with_capacity(k_unshifted.len());
    let mut c_undisc = Vec::with_capacity(k_unshifted.len());
    k_shifted.push(T::zero());
    c_undisc.push(f_s);
    for &k in k_unshifted.iter().skip(1) {
        k_shifted.push(k + shift_t);
        c_undisc.push(raw.undiscounted_option_ad(k, true)?);
    }

    let raw_dig_undisc = |strike_t: T| -> Result<T, MarkovFunctionalError> {
        let g = gap.max(strike_t.val().abs() * 1e-10).max(1e-12);
        let min_k = -shift_t;
        let kl = if (strike_t - 0.5 * g).val() < min_k.val() {
            min_k
        } else {
            strike_t - 0.5 * g
        };
        let kr = kl + g;
        Ok((raw.undiscounted_option_ad(kl, true)? - raw.undiscounted_option_ad(kr, true)?) / g)
    };

    let (mut left_idx, mut right_idx) = locate_kahale_af_core_ad(
        &mut k_shifted,
        &mut c_undisc,
        f_s.val(),
        delete_arbitrage_points,
    )?;

    // 1. Left-wing extrapolation matching `KahaleSmileSection::build`
    let mut left_piece = None;
    let mut secl = T::zero();
    while left_idx < right_idx {
        let k1 = k_shifted[left_idx];
        let c1 = c_undisc[left_idx];
        let c0 = c_undisc[0];
        secl = (c1 - c0) / (k1 - k_shifted[0]);
        let sec = (c_undisc[left_idx + 1] - c1) / (k_shifted[left_idx + 1] - k1);
        let c1p_opt = if interpolate_interior {
            Some((secl + sec) * 0.5)
        } else {
            let slope = -raw_dig_undisc(k1 - shift_t + 0.5 * gap)?;
            (secl.val() < slope.val() && slope.val() <= 0.0).then_some(slope)
        };
        if let Some(c1p) = c1p_opt
            && let Some(piece) = try_lift_kahale_left_wing_ad(k1, c0, c1, c1p)
        {
            left_piece = Some(piece);
            break;
        }
        left_idx += 1;
    }
    let left_piece = left_piece.ok_or(MarkovFunctionalError::InvalidSmile)?;
    if left_idx >= right_idx {
        return Err(MarkovFunctionalError::InvalidSmile);
    }

    // 2. Interior & right-wing extrapolation matching `KahaleSmileSection::build`
    let mut interior_pieces: Vec<KahalePieceAd<T>> = Vec::new();
    let mut right_piece = None;
    while right_idx > left_idx {
        if interpolate_interior {
            interior_pieces.clear();
            let mut cp0 = T::zero();
            let mut i = left_idx;
            while i < right_idx {
                let k0 = k_shifted[i];
                let k1 = k_shifted[i + 1];
                let c0 = c_undisc[i];
                let c1 = c_undisc[i + 1];
                let sec = (c1 - c0) / (k1 - k0);
                if i == left_idx {
                    cp0 = if left_idx > 0 {
                        (secl + sec) * 0.5
                    } else {
                        sec
                    };
                }
                let secr = if i == right_idx - 1 {
                    T::zero()
                } else {
                    (c_undisc[i + 2] - c_undisc[i + 1]) / (k_shifted[i + 2] - k_shifted[i + 1])
                };
                let cp1 = (sec + secr) * 0.5;
                if let Some(piece) = try_lift_kahale_interior_piece_ad(k0, k1, c0, c1, cp0, cp1) {
                    interior_pieces.push(piece);
                    cp0 = cp1;
                    i += 1;
                } else {
                    k_shifted.remove(i + 1);
                    c_undisc.remove(i + 1);
                    right_idx -= 1;
                    if right_idx <= left_idx {
                        return Err(MarkovFunctionalError::InvalidSmile);
                    }
                }
            }
        }

        let k0 = k_shifted[right_idx];
        let c0 = c_undisc[right_idx];
        let cp0 = if interpolate_interior {
            (c_undisc[right_idx] - c_undisc[right_idx - 1])
                / (k_shifted[right_idx] - k_shifted[right_idx - 1])
                * 0.5
        } else {
            -raw_dig_undisc(k0 - shift_t - 0.5 * gap)?
        };
        let solved_right = if exponential_right_wing {
            if c0.val() > 0.0 && (-cp0.val() / c0.val()) > 0.0 {
                let alpha = -cp0 / c0;
                let beta = c0.ln() - (cp0 / c0) * k0;
                (alpha.all_lanes_finite() && beta.all_lanes_finite())
                    .then_some(KahalePieceAd::Exponential { alpha, beta })
            } else {
                None
            }
        } else {
            try_lift_kahale_right_wing_ad(k0, c0, cp0)
        };
        if let Some(rp) = solved_right {
            right_piece = Some(rp);
            break;
        }
        right_idx -= 1;
    }

    let right_piece = right_piece.ok_or(MarkovFunctionalError::InvalidSmile)?;
    let n_segments = right_idx - left_idx + 2;
    let mut pieces = vec![None; n_segments];
    pieces[0] = Some(left_piece);
    if interpolate_interior {
        for (offset, p) in interior_pieces.into_iter().enumerate() {
            pieces[offset + 1] = Some(p);
        }
    }
    pieces[n_segments - 1] = Some(right_piece);
    Ok(pieces)
}

#[derive(Clone, Debug)]
enum PreparedSmile<T: Real> {
    Raw(RawSmileData<T>),
    Kahale {
        raw: RawSmileData<T>,
        section: KahaleSmileSection,
        pieces: Vec<Option<KahalePieceAd<T>>>,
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

    fn to_primal(&self) -> PreparedSmile<f64> {
        match self {
            Self::Raw(r) => PreparedSmile::Raw(r.to_primal()),
            Self::Kahale {
                raw,
                section,
                pieces,
            } => PreparedSmile::Kahale {
                raw: raw.to_primal(),
                section: section.clone(),
                pieces: pieces
                    .iter()
                    .map(|p| p.map(KahalePieceAd::to_primal))
                    .collect(),
            },
        }
    }

    fn option_price_ad(&self, strike: T, is_call: bool) -> Result<T, MarkovFunctionalError> {
        match self {
            Self::Raw(raw) => Ok(raw.annuity * raw.undiscounted_option_ad(strike, is_call)?),
            Self::Kahale {
                raw,
                section,
                pieces,
            } => {
                let shift_t = raw.source.shift_ad();
                let f_s = raw.forward + shift_t;
                let ks = strike + shift_t;
                if ks.val() <= 0.0 {
                    let d = f_s - ks;
                    let intr = if is_call {
                        d.max_val(T::zero())
                    } else {
                        (-d).max_val(T::zero())
                    };
                    return Ok(raw.annuity * intr);
                }
                let (left_idx, right_idx) = section.core_indices();
                let k_grid = section.shifted_strike_grid();
                let raw_seg =
                    k_grid.partition_point(|&x| x <= ks.val()) as isize - left_idx as isize;
                let seg = raw_seg.clamp(0, (right_idx - left_idx + 1) as isize) as usize;
                if let Some(piece) = &pieces[seg] {
                    let undisc = piece.eval_undiscounted(ks, f_s, is_call);
                    Ok(raw.annuity * undisc.max_val(T::zero()))
                } else {
                    Ok(raw.annuity * raw.undiscounted_option_ad(strike, is_call)?)
                }
            }
        }
    }

    /// Central finite-difference digital call price matching `SmileSection::digitalOptionPrice`.
    fn digital_call_ad(&self, strike: T, gap: f64) -> Result<T, MarkovFunctionalError> {
        let is_normal = matches!(
            self,
            Self::Raw(RawSmileData {
                source: MfSmileSource::Flat {
                    model: OptionletModel::Normal,
                    ..
                } | MfSmileSource::Sabr { normal: true, .. },
                ..
            })
        );
        let g = gap.max(strike.val().abs() * 1e-10).max(1e-12);
        let kl = if is_normal {
            strike - 0.5 * g
        } else {
            let min_k = -self.shift_ad();
            if (strike - 0.5 * g).val() < min_k.val() {
                min_k
            } else {
                strike - 0.5 * g
            }
        };
        let kr = kl + g;
        let cl = self.option_price_ad(kl, true)?;
        let cr = self.option_price_ad(kr, true)?;
        Ok(((cl - cr) / g).max_val(T::zero()))
    }
}

fn to_primal_smile_source<T: Real>(src: &MfSmileSource<T>) -> MfSmileSource<f64> {
    match src {
        MfSmileSource::Flat { model, volatility } => MfSmileSource::Flat {
            model: match model {
                OptionletModel::Normal => OptionletModel::Normal,
                OptionletModel::ShiftedLognormal { shift } => {
                    OptionletModel::ShiftedLognormal { shift: shift.val() }
                }
            },
            volatility: volatility.val(),
        },
        MfSmileSource::Sabr {
            alpha,
            beta,
            nu,
            rho,
            shift,
            normal,
        } => MfSmileSource::Sabr {
            alpha: alpha.val(),
            beta: *beta,
            nu: nu.val(),
            rho: rho.val(),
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

#[derive(Clone, Debug)]
struct CalibrationPointData<T: Real> {
    expiry: Date,
    expiry_time: f64,
    is_caplet: bool,
    tenor: Period,
    payment_times: Vec<f64>,
    year_fractions: Vec<f64>,
    atm: T,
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
    numeraire_splines: Vec<QlMonotonicCubicSpline<T>>,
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
                let atm = (disc.at(exp)? - disc.at(last_pay)?) / annuity;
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
                let annuity = disc.at(end_date)? * yf;
                if annuity.val() <= 0.0 || !annuity.all_lanes_finite() {
                    return Err(MarkovFunctionalError::Numerical);
                }
                let atm = (disc.at(exp)? - disc.at(end_date)?) / annuity;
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

        let y_grid =
            MfStateProcess::<T>::standard_y_grid(settings.y_std_devs, settings.y_grid_points);
        let gh_rule = probabilist_gauss_hermite(settings.gauss_hermite_points)?;
        let gh_nodes = gh_rule.nodes().to_vec();
        let gh_weights = gh_rule.weights().to_vec();

        let n_rows = times.len();
        let n_y = y_grid.len();
        let ones = vec![T::one(); n_y];
        let default_spline = QlMonotonicCubicSpline::new(&y_grid, &ones, settings.monotonic_spline);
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

        // Reset terminal row (t = T*) and t = 0 row to 1.0 (normalized numeraire).
        self.discrete_numeraire[0] = vec![T::one(); n_y];
        self.numeraire_splines[0] = QlMonotonicCubicSpline::new(
            &self.y_grid,
            &self.discrete_numeraire[0],
            self.settings.monotonic_spline,
        );
        let last_row = self.times.len() - 1;
        self.discrete_numeraire[last_row] = vec![T::one(); n_y];
        self.numeraire_splines[last_row] = QlMonotonicCubicSpline::new(
            &self.y_grid,
            &self.discrete_numeraire[last_row],
            self.settings.monotonic_spline,
        );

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

            let annuity_spline = QlMonotonicCubicSpline::new(
                &self.y_grid,
                &deflated_annuities,
                self.settings.monotonic_spline,
            );

            let mut digitals_corr = T::one();
            let mut digital = T::zero();
            let passes = if self.settings.adjust_digitals { 2 } else { 1 };
            let mut new_row = vec![T::one(); n_y];

            for pass in 0..passes {
                if pass == 1 && digital.val() > 0.0 {
                    digitals_corr = self.calibration_points[pt_idx].annuity / digital;
                    dig_adj[pt_idx] = digitals_corr;
                }
                digital = T::zero();
                let mut prev_rate = T::from_f64(0.5 * self.settings.upper_rate_bound);

                for j in (0..n_y).rev() {
                    let mut seg_int = if j == n_y - 1 {
                        match self.settings.payoff_extrapolation {
                            MfPayoffExtrapolation::None => T::zero(),
                            MfPayoffExtrapolation::Flat => {
                                deflated_annuities[n_y - 1]
                                    * normal_prob_interval(self.y_grid[n_y - 1], 100.0)
                            }
                            MfPayoffExtrapolation::Cubic => gaussian_shifted_cubic_integral(
                                annuity_spline.c[n_y - 2],
                                annuity_spline.b[n_y - 2],
                                annuity_spline.a[n_y - 2],
                                deflated_annuities[n_y - 2],
                                self.y_grid[n_y - 2],
                                self.y_grid[n_y - 1],
                                100.0,
                            ),
                        }
                    } else {
                        gaussian_shifted_cubic_integral(
                            annuity_spline.c[j],
                            annuity_spline.b[j],
                            annuity_spline.a[j],
                            deflated_annuities[j],
                            self.y_grid[j],
                            self.y_grid[j],
                            self.y_grid[j + 1],
                        )
                    };
                    if seg_int.val() < 0.0 {
                        seg_int = T::zero();
                    }
                    digital += seg_int * numeraire0 * digitals_corr;

                    let cp = &self.calibration_points[pt_idx];
                    let shift_t = cp.smile.shift_ad();
                    let lo_bound_t = T::from_f64(self.settings.lower_rate_bound) - shift_t;
                    let lo_bound = lo_bound_t.val();
                    let hi_bound = self.settings.upper_rate_bound;

                    let (mut rate, check_monotone) = if digital.val() >= cp.min_rate_digital.val() {
                        (lo_bound_t, false)
                    } else if digital.val() <= cp.max_rate_digital.val() {
                        (T::from_f64(hi_bound), false)
                    } else {
                        let solved = self.invert_market_digital(
                            pt_idx,
                            digital,
                            prev_rate.val().clamp(lo_bound + 1e-6, hi_bound - 1e-6),
                            lo_bound,
                            hi_bound,
                        )?;
                        (solved, true)
                    };

                    if check_monotone && j < n_y - 1 && rate.val() > prev_rate.val() {
                        rate = prev_rate;
                    }
                    prev_rate = rate;

                    let denom = (rate * deflated_annuities[j] + deflated_final[j])
                        .max_val(T::from_f64(1e-6));
                    let num_raw = T::one() / denom;
                    let val = num_raw * normalization;
                    if !val.all_lanes_finite() || val.val() <= 0.0 {
                        return Err(MarkovFunctionalError::Numerical);
                    }
                    new_row[j] = val;
                }
            }

            self.discrete_numeraire[row_idx] = new_row;
            self.numeraire_splines[row_idx] = QlMonotonicCubicSpline::new(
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
                self.numeraire_splines[row_idx] = QlMonotonicCubicSpline::new(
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

    fn invert_market_digital(
        &self,
        pt_idx: usize,
        target_digital: T,
        guess: f64,
        lo_bound: f64,
        hi_bound: f64,
    ) -> Result<T, MarkovFunctionalError> {
        let cp = &self.calibration_points[pt_idx];
        let gap = self.settings.digital_gap;
        let target_val = target_digital.val();
        let primal_smile = cp.smile.to_primal();
        let f_scalar = |k: f64| -> f64 {
            primal_smile
                .digital_call_ad(k, gap)
                .map(|v| v - target_val)
                .unwrap_or(f64::NAN)
        };

        // Fast local bracket around `guess` first, falling back to full `[lo_bound, hi_bound]`.
        let mut a = lo_bound;
        let mut b = hi_bound;
        let step = 0.01_f64.min(0.25 * (hi_bound - lo_bound));
        let g_lo = (guess - step).max(lo_bound);
        let g_hi = (guess + step).min(hi_bound);
        let fg_lo = f_scalar(g_lo);
        let fg_hi = f_scalar(g_hi);
        if fg_lo.is_finite() && fg_hi.is_finite() && fg_lo >= 0.0 && fg_hi <= 0.0 {
            a = g_lo;
            b = g_hi;
        }
        let root = brent_solve(f_scalar, a, b, self.settings.market_rate_accuracy, 200)
            .unwrap_or_else(|_| guess.clamp(lo_bound, hi_bound));

        // Lift root to `T: Real` via 1D IFT when the digital call has non-zero density slope.
        let h_fd = gap.max(1e-6);
        let kl = (root - h_fd).max(lo_bound);
        let kr = (root + h_fd).min(hi_bound);
        if kr > kl {
            let dl = cp.smile.digital_call_ad(T::from_f64(kl), gap)?;
            let dr = cp.smile.digital_call_ad(T::from_f64(kr), gap)?;
            let slope = (dr - dl) / (kr - kl);
            if slope.val().abs() > 1e-12 && slope.all_lanes_finite() {
                let d0 = cp.smile.digital_call_ad(T::from_f64(root), gap)?;
                let curv = ((dr.val() - 2.0 * d0.val() + dl.val()) / (0.25 * (kr - kl).powi(2)))
                    .clamp(-1e8, 1e8);
                if let Ok(lifted) = try_ift_lift_1d(
                    root,
                    |k| {
                        cp.smile
                            .digital_call_ad(k, gap)
                            .unwrap_or_else(|_| T::zero())
                            - target_digital
                    },
                    slope,
                    curv,
                ) && lifted.all_lanes_finite()
                {
                    return Ok(lifted);
                }
            }
        }
        Ok(T::from_f64(root))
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
                let mkt_zr = -self.time_discounts[idx + 1].ln() / t_i;
                let zb_tiny = self.zerobond(1e-10, t_i, T::zero())?;
                let mod_zr = -zb_tiny.ln() / t_i;
                out.push(MfCalibrationSliceDiagnostics {
                    expiry: cp.expiry,
                    tenor: cp.tenor,
                    is_caplet: cp.is_caplet,
                    atm_rate: cp.atm,
                    annuity: cp.annuity,
                    market_zero_rate: mkt_zr,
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
            let dcf = index
                .day_counter()
                .year_fraction(value_date, end_date, None, None);
            if !dcf.is_finite() || dcf <= 0.0 {
                return Err(MarkovFunctionalError::InvalidInstrument);
            }
            let zb_val = self.zerobond_at_dates(
                market.forward,
                market.curve_clock,
                obs_date,
                value_date,
                y,
            )?;
            let zb_end =
                self.zerobond_at_dates(market.forward, market.curve_clock, obs_date, end_date, y)?;
            checked_value((zb_val / zb_end - T::one()) / dcf)
        })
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
            let resets = coupon.resets();
            let Some(first) = resets.first() else {
                return Err(MarkovFunctionalError::InvalidInstrument);
            };
            let last = resets.last().unwrap();
            // At the market date the coupon resolves published fixings and applies
            // the contractual observation, lookback and lockout conventions.
            if (obs_date == self.reference_date && obs_date == market.as_of)
                || last.observation.fixing_date < market.as_of
            {
                let plain = coupon.value(market, 1.0, T::one(), T::zero())?;
                return Ok(plain.effective_index_rate);
            }
            let shift = coupon.convention().observation_shift
                && coupon.convention().lookback_days.unwrap_or(0) > 0;
            let rate_start = if shift {
                first.observation.value_date
            } else {
                first.interest_start
            };
            let rate_end = if shift {
                last.observation.maturity_date
            } else {
                last.interest_end
            };
            let tau = coupon
                .index()
                .day_counter()
                .year_fraction(rate_start, rate_end, None, None);
            if !tau.is_finite() || tau <= 0.0 {
                return Err(MarkovFunctionalError::InvalidInstrument);
            }
            let disc =
                CashflowDiscount::new(market.forward, market.curve_clock, self.reference_date)?;
            let comp = if rate_start < obs_date {
                disc.at(rate_start)? / disc.at(obs_date)?
            } else {
                self.zerobond_at_dates(market.forward, market.curve_clock, obs_date, rate_start, y)?
            };
            let zb_end =
                self.zerobond_at_dates(market.forward, market.curve_clock, obs_date, rate_end, y)?;
            Ok((comp / zb_end - T::one()) / tau)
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
                let s = c.fixing_value_date();
                let e = c.fixing_end_date();
                let pay = c.payment_date();
                let zb_s = self.zerobond_at_dates(
                    swap_market.ibor.forward,
                    swap_market.ibor.curve_clock,
                    obs_date,
                    s,
                    y,
                )?;
                let zb_e = self.zerobond_at_dates(
                    swap_market.ibor.forward,
                    swap_market.ibor.curve_clock,
                    obs_date,
                    e,
                    y,
                )?;
                let zb_p = self.zerobond_at_dates(
                    swap_market.discount,
                    swap_market.discount_clock,
                    obs_date,
                    pay,
                    y,
                )?;
                let tau_idx = c.index().day_counter().year_fraction(s, e, None, None);
                let scale = if (c.accrual_fraction() - tau_idx).abs() <= 1e-15 {
                    1.0
                } else {
                    c.accrual_fraction() / tau_idx
                };
                float_leg += (zb_s / zb_e - T::one()) * zb_p * scale;
            }
            Ok(float_leg / annuity)
        })
    }

    /// Zero-coupon bond call/put option (`Gaussian1dModel::zerobondOption`).
    #[allow(clippy::too_many_arguments)]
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
            if integration_points < 2 || !std_devs.is_finite() || std_devs <= 0.0 {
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
            let spline = QlMonotonicCubicSpline::new(z_ref, &p, self.settings.monotonic_spline);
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
            let spline =
                QlMonotonicCubicSpline::new(&self.y_grid, &p, self.settings.monotonic_spline);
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
            let spline =
                QlMonotonicCubicSpline::new(&self.y_grid, &p, self.settings.monotonic_spline);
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
        if integration_points < 2 || !std_devs.is_finite() || std_devs <= 0.0 {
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
            .filter(|c| c.accrual_start() >= exercise && c.payment_date() > exercise)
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
                let fwd =
                    self.ibor_forward_rate(c.index(), market, c.fixing_date(), exercise, yi)?;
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

        let spline = QlMonotonicCubicSpline::new(z_ref, &p, self.settings.monotonic_spline);
        let integral =
            spline.integrate_gaussian(self.settings.payoff_extrapolation, Some(is_payer));
        let num0 =
            self.numeraire_at_date(discount, discount_clock, self.reference_date, T::zero())?;
        checked_value(integral * num0)
    }

    /// Price a physical `DatedBermudanSwaption<T>` via backward induction over standardized state
    /// grids, matching `QuantLib::Gaussian1dSwaptionEngine`.
    #[allow(clippy::too_many_arguments)]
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
            if integration_points < 2 || !std_devs.is_finite() || std_devs <= 0.0 {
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

                let prev_spline = next_time.map(|_| {
                    QlMonotonicCubicSpline::new(&z, &npv_next, self.settings.monotonic_spline)
                });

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
                        let sp1 = QlMonotonicCubicSpline::new(
                            &z,
                            &p_vals,
                            self.settings.monotonic_spline,
                        );
                        cont = sp1
                            .integrate_gaussian(self.settings.payoff_extrapolation, Some(is_payer));
                    }

                    if !is_origin {
                        let mut float_npv = T::zero();
                        for c in swap.floating_leg() {
                            if c.accrual_start() >= eff_date && c.payment_date() > eff_date {
                                let fwd = self.ibor_forward_rate(
                                    c.index(),
                                    market,
                                    c.fixing_date(),
                                    obs_date,
                                    zk,
                                )?;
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
            if integration_points < 2 || !std_devs.is_finite() || std_devs <= 0.0 {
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
            let spline = QlMonotonicCubicSpline::new(&z, &p, self.settings.monotonic_spline);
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
        struct TargetItem {
            expiry: Date,
            market_price: f64,
            kind: TargetKind,
        }
        enum TargetKind {
            Swaption { swap: DatedIborSwap, strike: f64 },
            Caplet { index: RateIndex, strike: f64 },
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
                    let mkt_pv = quote_model.unit_price(fwd, k, t_q, *volatility, is_payer)?
                        * val.fixed_annuity;
                    targets.push(TargetItem {
                        expiry: *expiry,
                        market_price: mkt_pv,
                        kind: TargetKind::Swaption {
                            swap: swap.clone(),
                            strike: k,
                        },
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
                        kind: TargetKind::Caplet {
                            index: index.clone(),
                            strike: k,
                        },
                    });
                }
            }
        }

        let eval_residuals = |vols: &[f64]| -> Result<
            (DatedMarkovFunctional<f64>, DVector<f64>),
            MarkovFunctionalError,
        > {
            let m = self.with_volatilities(vols.to_vec())?;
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
                res[i] = mod_pv - t.market_price;
            }
            Ok((m, res))
        };

        // Optimize in log-volatility space u_p = ln(sigma_{free[p]}) so sigma > 0 strictly.
        let mut current_vols = self.volatilities().to_vec();
        for &idx in &free_indices {
            current_vols[idx] = current_vols[idx].max(1e-4);
        }
        let (mut current_model, mut current_res) = eval_residuals(&current_vols)?;
        let mut current_cost = 0.5 * current_res.dot(&current_res);
        let mut lambda = 1e-3_f64;
        let n_free = free_indices.len();
        let n_obs = targets.len();
        let mut iters = 0;

        for iter in 0..max_iterations.max(1) {
            iters = iter + 1;
            let rmse = (2.0 * current_cost / n_obs as f64).sqrt();
            if rmse <= tolerance {
                break;
            }
            let mut jac = DMatrix::zeros(n_obs, n_free);
            let eps = 1e-4;
            for (col, &p_idx) in free_indices.iter().enumerate() {
                let mut bumped = current_vols.clone();
                let step = (current_vols[p_idx] * eps).max(1e-6);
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
                    accepted = true;
                    break;
                }
                let mut cand_vols = current_vols.clone();
                for (col, &p_idx) in free_indices.iter().enumerate() {
                    let du = delta_u[col].clamp(-1.5, 1.5);
                    cand_vols[p_idx] = (cand_vols[p_idx] * du.exp()).clamp(1e-5, 100.0);
                }
                if let Ok((cand_model, cand_res)) = eval_residuals(&cand_vols) {
                    let cand_cost = 0.5 * cand_res.dot(&cand_res);
                    if cand_cost < current_cost {
                        let rel_impr = (current_cost - cand_cost) / current_cost.max(1e-20);
                        current_vols = cand_vols;
                        current_model = cand_model;
                        current_res = cand_res;
                        current_cost = cand_cost;
                        lambda = (lambda * 0.3).max(1e-9);
                        accepted = true;
                        if rel_impr < 1e-10 {
                            break;
                        }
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
            let mod_pv = t.market_price + current_res[i];
            rows.push(MfCalibrationRow {
                expiry: t.expiry,
                market_value: t.market_price,
                model_value: mod_pv,
                residual: current_res[i],
            });
        }
        let rmse = (2.0 * current_cost / n_obs as f64).sqrt();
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
                let adapter = Arc::new(RawSmileSliceAdapter {
                    forward: atm.val(),
                    expiry: expiry_time,
                    shift,
                    source: to_primal_smile_source(&raw.source),
                });
                let cfg = KahaleSmileConfig {
                    interpolate_interior: *interpolate_interior,
                    exponential_right_wing: *exponential_extrapolation,
                    delete_arbitrage_points: *delete_arbitrage_points,
                    shift,
                    discount: 1.0,
                    gap: settings.digital_gap,
                    forced_left_index: None,
                    forced_right_index: None,
                };
                let grid_opt =
                    (!moneyness_checkpoints.is_empty()).then_some(moneyness_checkpoints.as_slice());
                let kahale = KahaleSmileSection::from_source(adapter, grid_opt, cfg)?;
                let pieces = build_kahale_pieces_ad(
                    &raw,
                    grid_opt,
                    *interpolate_interior,
                    *exponential_extrapolation,
                    *delete_arbitrage_points,
                    settings.digital_gap,
                )?;
                PreparedSmile::Kahale {
                    raw,
                    section: kahale,
                    pieces,
                }
            }
        }
    };

    let lo_strike = T::from_f64(settings.lower_rate_bound) - smile.shift_ad();
    let hi_strike = T::from_f64(settings.upper_rate_bound);
    let min_dig = smile.digital_call_ad(lo_strike, settings.digital_gap)?;
    let max_dig = smile.digital_call_ad(hi_strike, settings.digital_gap)?;
    Ok((smile, min_dig, max_dig))
}
