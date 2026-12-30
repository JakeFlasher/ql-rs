//! Piecewise-parameter 1-factor Gaussian short-rate (`Gsr`) model (Andersen–Piterbarg / Caspers)
//! under the $T^*$-forward measure, with exact analytical process integrals, affine zero-bond
//! reconstruction, and AD-capable iterative step-volatility swaption calibration.

use crate::g2::decay_ratio;
use crate::{
    DatedSwapIndexMarket, HwFitObjective, HwHelperConvention, HwHelperQuote, SwapIndexError,
};
use nalgebra::DMatrix;
use ql_ad::{Dual, Real};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndexError, SwapValuationDates, YieldTermStructure,
    forecast_log_growth,
};
use ql_instruments::{
    DatedIborError, DatedIborSwap, IndexMarket, OvernightCoupon, OvernightCouponError, SwapType,
};
use ql_math::try_brent_solve;
use ql_models::hull_white::forward_bond_option::{
    CashSum, GaussianTerm, gaussian_exposure_pair, price_gaussian_coupon_bond_option_core,
};
use ql_models::{HullWhite1F, HwBondCashflow, HwBondOptionError};
use ql_time::{Date, DayCounter, TimeError};
use ql_vol::{OptionletError, OptionletModel, implied_black_with_difference, implied_normal_vol};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum DatedGsrError {
    #[error("invalid GSR step dates, volatilities, mean reversions, or forward measure horizon")]
    InvalidParameters,
    #[error("invalid or nonmonotone model/curve date or day-count time")]
    InvalidClock,
    #[error("invalid swaption helper terms, schedule, or volatility quote")]
    InvalidHelper,
    #[error("moving moneyness at a deterministic payoff kink")]
    UndefinedRisk,
    #[error("prior step variance already exceeds target swaption price (calendar arbitrage)")]
    CalendarArbitrage { step: usize },
    #[error("step-volatility calibration failed to converge or locally identify sigma")]
    NoConvergence { step: usize },
    #[error("unrepresentable GSR value or singular calibration sensitivity")]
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
    BondOption(#[from] HwBondOptionError),
}

fn checked_rate<T: Real>(value: T) -> Result<T, DatedGsrError> {
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(DatedGsrError::Numerical)
}

// Sum independent segment widths without squaring at extreme scales.
// Start on a positive segment to retain the curvature of inactive ones.
pub(crate) fn gaussian_width<T: Real>(mut segments: Vec<T>) -> T {
    if let Some(i) = segments.iter().position(|v| v.val() > 0.) {
        let first = segments.remove(i);
        segments
            .into_iter()
            .fold(first, ql_math::scaled_math::hypot)
    } else {
        segments.into_iter().rev().fold(T::zero(), |sum, x| sum + x)
    }
}

pub(crate) fn checked_bond<T: Real>(value: T) -> Result<T, DatedGsrError> {
    (value.val() > 0. && value.all_lanes_finite())
        .then_some(value)
        .ok_or(DatedGsrError::Numerical)
}

// Price in units of N(0)/N(t,z). The terminal discount cancels before
// any cash is deflated, including when that discount is subnormal.
pub(crate) struct GsrDiscount<T> {
    initial: T,
    loading: T,
}

impl<T: Real> GsrDiscount<T> {
    pub(crate) fn at(&self, z: T) -> Result<T, DatedGsrError> {
        checked_bond(self.initial * (self.loading * (z - self.loading * 0.5)).exp())
    }
}

/// One-factor Gaussian short-rate (`Gsr`) model with piecewise-constant volatility $\sigma(t)$
/// on `step_dates` and constant or piecewise-constant mean reversion $\kappa(t)$.
///
/// The state variable $x_t = r_t - f(0, t)$ starts at $x_0 = 0$ and satisfies under the
/// $T^*$-forward measure $\mathbb{Q}^{T^*}$ (`forward_measure_time`):
/// $$dx_t = \bigl(y(t) - G(t, T^*)\sigma(t)^2 - \kappa(t)x_t\bigr)\,dt + \sigma(t)\,dW_t^{T^*},$$
/// where $y(t) = \int_0^t e^{-2\int_u^t \kappa(s)\,ds}\sigma(u)^2\,du$ and
/// $G(t, T) = \int_t^T e^{-\int_t^u \kappa(s)\,ds}\,du$.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedGsrModel<T: Real = f64> {
    reference_date: Date,
    model_clock: DayCounter,
    step_dates: Vec<Date>,
    step_times: Vec<f64>,
    volatilities: Vec<T>,
    reversions: Vec<T>,
    forward_measure_time: f64,
}

impl<T: Real> DatedGsrModel<T> {
    /// Construct a `DatedGsrModel` with `step_dates.len() + 1` piecewise volatilities and either
    /// `1` (constant) or `step_dates.len() + 1` (piecewise) mean reversions.
    pub fn new(
        reference_date: Date,
        model_clock: DayCounter,
        step_dates: Vec<Date>,
        volatilities: Vec<T>,
        reversions: Vec<T>,
        forward_measure_time: f64,
    ) -> Result<Self, DatedGsrError> {
        let m = step_dates.len();
        if volatilities.len() != m + 1
            || (reversions.len() != 1 && reversions.len() != m + 1)
            || !forward_measure_time.is_finite()
            || forward_measure_time <= 0.
            || volatilities
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.)
            || reversions.iter().any(|k| !k.all_lanes_finite())
        {
            return Err(DatedGsrError::InvalidParameters);
        }
        let mut step_times = Vec::with_capacity(m);
        let mut prev_date = reference_date;
        let mut prev_time = 0.0;
        for &d in &step_dates {
            if d <= prev_date {
                return Err(DatedGsrError::InvalidParameters);
            }
            let tau = model_clock.year_fraction(reference_date, d, None, None);
            if !tau.is_finite() || tau <= prev_time {
                return Err(DatedGsrError::InvalidParameters);
            }
            step_times.push(tau);
            prev_date = d;
            prev_time = tau;
        }
        if let Some(&last_tau) = step_times.last()
            && forward_measure_time < last_tau
        {
            return Err(DatedGsrError::InvalidParameters);
        }
        Ok(Self {
            reference_date,
            model_clock,
            step_dates,
            step_times,
            volatilities,
            reversions,
            forward_measure_time,
        })
    }

    /// Single-piece constant-parameter GSR model (reduces identically to Hull–White 1F).
    pub fn constant(
        reference_date: Date,
        model_clock: DayCounter,
        reversion: T,
        volatility: T,
        forward_measure_time: f64,
    ) -> Result<Self, DatedGsrError> {
        Self::new(
            reference_date,
            model_clock,
            Vec::new(),
            vec![volatility],
            vec![reversion],
            forward_measure_time,
        )
    }

    /// Lift a constant-parameter [`HullWhite1F`] into an equivalent single-piece `DatedGsrModel`.
    pub fn from_hull_white(
        reference_date: Date,
        model_clock: DayCounter,
        hw: &HullWhite1F<T>,
        forward_measure_time: f64,
    ) -> Result<Self, DatedGsrError> {
        Self::constant(
            reference_date,
            model_clock,
            hw.a,
            hw.sigma,
            forward_measure_time,
        )
    }

    pub fn with_volatilities(&self, volatilities: Vec<T>) -> Result<Self, DatedGsrError> {
        Self::new(
            self.reference_date,
            self.model_clock.clone(),
            self.step_dates.clone(),
            volatilities,
            self.reversions.clone(),
            self.forward_measure_time,
        )
    }

    pub fn with_reversions(&self, reversions: Vec<T>) -> Result<Self, DatedGsrError> {
        Self::new(
            self.reference_date,
            self.model_clock.clone(),
            self.step_dates.clone(),
            self.volatilities.clone(),
            reversions,
            self.forward_measure_time,
        )
    }

    pub fn with_forward_measure_time(
        &self,
        forward_measure_time: f64,
    ) -> Result<Self, DatedGsrError> {
        Self::new(
            self.reference_date,
            self.model_clock.clone(),
            self.step_dates.clone(),
            self.volatilities.clone(),
            self.reversions.clone(),
            forward_measure_time,
        )
    }

    pub fn reference_date(&self) -> Date {
        self.reference_date
    }
    pub fn model_clock(&self) -> &DayCounter {
        &self.model_clock
    }
    pub fn step_dates(&self) -> &[Date] {
        &self.step_dates
    }
    pub fn step_times(&self) -> &[f64] {
        &self.step_times
    }
    pub fn volatilities(&self) -> &[T] {
        &self.volatilities
    }
    pub fn reversions(&self) -> &[T] {
        &self.reversions
    }
    pub fn forward_measure_time(&self) -> f64 {
        self.forward_measure_time
    }

    pub fn is_deterministic(&self) -> bool {
        self.volatilities.iter().all(|v| v.val() == 0.)
    }

    pub fn has_zero_vol_with_nonzero_derivatives(&self) -> bool {
        self.volatilities
            .iter()
            .any(|v| v.val() == 0. && v.has_nonzero_derivative_lanes())
    }

    pub fn time_from_reference(&self, date: Date) -> Result<f64, DatedGsrError> {
        if date < self.reference_date {
            return Err(DatedGsrError::InvalidClock);
        }
        if date == self.reference_date {
            return Ok(0.0);
        }
        let t = self
            .model_clock
            .year_fraction(self.reference_date, date, None, None);
        if !t.is_finite() || t < 0.0 {
            return Err(DatedGsrError::InvalidClock);
        }
        Ok(t)
    }

    #[inline]
    fn piece_bounds(&self, i: usize) -> (f64, f64) {
        let lo = if i == 0 { 0.0 } else { self.step_times[i - 1] };
        let hi = self.step_times.get(i).copied().unwrap_or(f64::INFINITY);
        (lo, hi)
    }

    #[inline]
    fn reversion_piece(&self, i: usize) -> T {
        if self.reversions.len() == 1 {
            self.reversions[0]
        } else {
            self.reversions[i]
        }
    }

    /// Piecewise volatility $\sigma(t)$ (right-continuous on step times, matching `GsrProcessCore`).
    pub fn sigma_at(&self, t: f64) -> T {
        let idx = self
            .step_times
            .partition_point(|&tau| tau <= t)
            .min(self.volatilities.len() - 1);
        self.volatilities[idx]
    }

    /// Piecewise mean reversion $\kappa(t)$ (right-continuous on step times).
    pub fn reversion_at(&self, t: f64) -> T {
        let idx = self
            .step_times
            .partition_point(|&tau| tau <= t)
            .min(self.volatilities.len() - 1);
        self.reversion_piece(idx)
    }

    /// Exact damping factor $A(t, T) = \exp\bigl(-\int_t^T \kappa(s)\,ds\bigr)$ for $0 \le t \le T$.
    pub fn mean_reversion_decay(&self, t: f64, big_t: f64) -> T {
        if big_t <= t {
            return T::one();
        }
        let mut integral = T::zero();
        for i in 0..self.volatilities.len() {
            let (lo, hi) = self.piece_bounds(i);
            let a = t.max(lo);
            let b = big_t.min(hi);
            if b > a {
                integral += self.reversion_piece(i) * (b - a);
            }
        }
        (-integral).exp()
    }

    /// Exact analytical bond-loading integral $G(t, T) = \int_t^T \exp\bigl(-\int_t^u \kappa(s)\,ds\bigr)\,du$.
    /// Smooth across $\kappa_i = 0$ for `f64`, `Dual`, and `Dual2`.
    pub fn g_factor(&self, t: f64, big_t: f64) -> T {
        if big_t <= t {
            return T::zero();
        }
        if self.volatilities.len() == 1 {
            let dt = big_t - t;
            return decay_ratio(self.reversions[0] * dt) * dt;
        }
        let mut acc = T::zero();
        let mut decay = T::one();
        for i in 0..self.volatilities.len() {
            let (lo, hi) = self.piece_bounds(i);
            let a = t.max(lo);
            let b = big_t.min(hi);
            if b > a {
                let dt = b - a;
                let k = self.reversion_piece(i);
                acc += decay * (decay_ratio(k * dt) * dt);
                decay *= (-k * dt).exp();
            }
        }
        acc
    }

    /// Exact conditional variance $\operatorname{Var}(x_t \mid x_w) = \int_w^t e^{-2\int_u^t \kappa(s)\,ds}\sigma(u)^2\,du$.
    pub fn conditional_variance(&self, w: f64, t: f64) -> T {
        if t <= w {
            return T::zero();
        }
        if self.volatilities.len() == 1 {
            let dt = t - w;
            let s = self.volatilities[0];
            return s * s * (decay_ratio(self.reversions[0] * (2.0 * dt)) * dt);
        }
        let mut acc = T::zero();
        let mut decay2 = T::one();
        for i in (0..self.volatilities.len()).rev() {
            let (lo, hi) = self.piece_bounds(i);
            let a = w.max(lo);
            let b = t.min(hi);
            if b > a {
                let dt = b - a;
                let k = self.reversion_piece(i);
                let s = self.volatilities[i];
                acc += decay2 * s * s * (decay_ratio(k * (2.0 * dt)) * dt);
                decay2 *= (-k * (2.0 * dt)).exp();
            }
        }
        acc
    }

    fn extreme_scale(&self) -> bool {
        self.volatilities
            .iter()
            .any(|s| s.val() != 0. && !(1e-50..=1e50).contains(&s.val()))
    }

    /// Conditional state standard deviation on the model clock.
    pub fn deviation(&self, from: f64, to: f64) -> T {
        if to <= from {
            return T::zero();
        }
        if !self.extreme_scale() {
            let variance = self.conditional_variance(from, to);
            if variance.val() > 0. {
                return variance.sqrt();
            }
            if !self.has_zero_vol_with_nonzero_derivatives() {
                return T::zero();
            }
        }
        // Combine segment standard deviations before squaring can overflow
        // or underflow. At zero retain the one-sided volatility tangents.
        let mut segments = Vec::new();
        let mut decay = T::one();
        for i in (0..self.volatilities.len()).rev() {
            let (lo, hi) = self.piece_bounds(i);
            let dt = hi.min(to) - lo.max(from);
            if dt > 0. {
                let k = self.reversion_piece(i);
                let width = self.volatilities[i] * decay * (decay_ratio(k * (2. * dt)) * dt).sqrt();
                segments.push(width);
                decay *= (-k * dt).exp();
            }
        }
        gaussian_width(segments)
    }

    /// Auxiliary variance state $y(t) = \int_0^t e^{-2\int_u^t \kappa(s)\,ds}\sigma(u)^2\,du$.
    #[inline]
    pub fn state_variance(&self, t: f64) -> T {
        self.conditional_variance(0.0, t)
    }

    /// Alias for [`Self::state_variance`] matching QuantLib `GsrProcess::y(t)`.
    #[inline]
    pub fn y(&self, t: f64) -> T {
        self.state_variance(t)
    }

    /// Exact conditional mean $\mathbb{E}^{\mathbb{Q}^{T^*}}[x_t \mid x_w]$ under the $T^*$-forward measure
    /// for $0 \le w \le t \le T^*$.
    ///
    /// Uses the exact Fubini reduction
    /// $\mathbb{E}^{\mathbb{Q}^{T^*}}[x_t \mid x_w] = A(w, t)x_w + A(w, t)G(w, t)y(w) - G(t, T^*)\operatorname{Var}(x_t \mid x_w)$.
    pub fn expectation_forward(&self, w: f64, x_w: T, t: f64) -> T {
        if t <= w {
            return x_w;
        }
        let a_wt = self.mean_reversion_decay(w, t);
        let base = if w <= 0.0 {
            a_wt * x_w
        } else {
            a_wt * (x_w + self.g_factor(w, t) * self.state_variance(w))
        };
        base - self.g_factor(t, self.forward_measure_time) * self.conditional_variance(w, t)
    }

    /// Exact conditional mean $\mathbb{E}^{\mathbb{Q}}[x_t \mid x_w]$ under the risk-neutral bank-account
    /// measure $\mathbb{Q}$ for $0 \le w \le t$.
    pub fn expectation_rn(&self, w: f64, x_w: T, t: f64) -> T {
        if t <= w {
            return x_w;
        }
        let a_wt = self.mean_reversion_decay(w, t);
        let mut acc = a_wt * x_w;
        if w > 0.0 {
            acc += a_wt * self.g_factor(w, t) * self.state_variance(w);
        }
        // Remaining integral: \int_w^t \sigma(v)^2 A(v, t) G(v, t) dv.
        // Sweep backward over pieces [a_i, b_i] \subseteq [w, t], maintaining
        // D_i = A(b_i, t) and G_i = G(b_i, t).
        // On [a_i, b_i] of length dt with constant (k, s):
        //   A(v, t) = e^{-k (b_i - v)} D_i,
        //   G(v, t) = \phi_1(k (b_i - v)) (b_i - v) + e^{-k (b_i - v)} G_i.
        // Let u = b_i - v \in [0, dt]:
        //   \int_0^{dt} e^{-k u} G_i e^{-k u} du = G_i * \phi_1(2 k dt) * dt,
        //   \int_0^{dt} e^{-k u} \frac{1 - e^{-k u}}{k} du = \frac{1}{2} (\phi_1(k dt) * dt)^2!
        let mut d_after = T::one();
        let mut g_after = T::zero();
        for i in (0..self.volatilities.len()).rev() {
            let (lo, hi) = self.piece_bounds(i);
            let a = w.max(lo);
            let b = t.min(hi);
            if b > a {
                let dt = b - a;
                let k = self.reversion_piece(i);
                let s = self.volatilities[i];
                let g_local = decay_ratio(k * dt) * dt;
                let var_local = decay_ratio(k * (2.0 * dt)) * dt;
                let local_int = g_local * g_local * 0.5 + g_after * var_local;
                acc += s * s * d_after * local_int;
                let dec = (-k * dt).exp();
                g_after = g_local + dec * g_after;
                d_after *= dec;
            }
        }
        acc
    }

    /// Map standardized $T^*$-forward Gaussian state $z \sim \mathcal{N}(0, 1)$ at time $t$
    /// to raw short-rate state $x_t = r_t - f(0, t)$.
    #[inline]
    pub fn state_from_standardized(&self, t: f64, z: T) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let sd = self.deviation(0., t);
        z * sd - self.g_factor(t, self.forward_measure_time) * sd * sd
    }

    /// Conditional $(\rho, \text{sd})$ of standardized state $z_{\text{to}} \mid z_{\text{from}}$
    /// under $\mathbb{Q}^{T^*}$ for $0 \le \text{from} < \text{to}$:
    /// $z_{\text{to}} \mid z_{\text{from}} \sim \mathcal{N}(\rho z_{\text{from}}, \text{sd}^2)$.
    pub fn standardized_transition(&self, from: f64, to: f64) -> Option<(T, T)> {
        if to <= from {
            return None;
        }
        if self.extreme_scale() {
            let width = self.deviation(0., to);
            if width.val() == 0. {
                return Some((T::zero(), T::zero()));
            }
            let rho = ql_math::scaled_math::mul_ratio(
                self.mean_reversion_decay(from, to),
                self.deviation(0., from),
                width,
            );
            let sd = ql_math::scaled_math::mul_ratio(T::one(), self.deviation(from, to), width);
            return Some((rho, sd));
        }
        let y_to = self.state_variance(to);
        if y_to.val() <= 0.0 {
            return Some((T::zero(), T::zero()));
        }
        let v_step = self.conditional_variance(from, to);
        let sd = if v_step.val() <= 0.0 {
            T::zero()
        } else {
            (v_step / y_to).sqrt()
        };
        let rho = if from <= 0.0 {
            T::zero()
        } else {
            let y_from = self.state_variance(from);
            if y_from.val() <= 0.0 {
                T::zero()
            } else {
                self.mean_reversion_decay(from, to) * (y_from / y_to).sqrt()
            }
        };
        Some((rho, sd))
    }

    /// Affine zero-coupon bond reconstruction $P(t, T; x_t)$ from initial discount factors
    /// $P(0, t)$ and $P(0, T)$ and raw state $x_t = r_t - f(0, t)$:
    /// $$P(t, T; x_t) = \frac{P(0, T)}{P(0, t)} \exp\!\left(-G(t, T)x_t - \frac{1}{2}G(t, T)^2 y(t)\right).$$
    #[inline]
    pub fn zerobond(&self, p0_t: T, p0_big_t: T, t: f64, big_t: f64, x_t: T) -> T {
        if big_t < t {
            return T::one();
        }
        if big_t == t || t <= 0.0 && x_t.val() == 0.0 && !x_t.has_nonzero_derivative_lanes() {
            return p0_big_t / p0_t;
        }
        let g = self.g_factor(t, big_t);
        let y_t = self.state_variance(t);
        (p0_big_t / p0_t) * (-g * x_t - g * g * y_t * 0.5).exp()
    }

    /// Zero-coupon bond price on a continuous-time `YieldTermStructure`, matching
    /// `HullWhite1F::zcb_price(curve, t, big_t, curve.instantaneous_forward(t) + x_t)` when single-piece.
    pub fn zcb_price<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        t: f64,
        big_t: f64,
        x_t: T,
    ) -> T {
        let p0_t = if t <= 0.0 {
            T::one()
        } else {
            curve.discount_factor(t)
        };
        let p0_big_t = curve.discount_factor(big_t);
        self.zerobond(p0_t, p0_big_t, t, big_t, x_t)
    }

    /// Zero-coupon bond $P(t, T; z)$ evaluated at standardized $T^*$-forward state $z$,
    /// matching QuantLib `Gsr::zerobondImpl(T, t, y)`.
    #[inline]
    pub fn zerobond_standardized(&self, p0_t: T, p0_big_t: T, t: f64, big_t: f64, z: T) -> T {
        if big_t < t {
            return T::one();
        }
        // Two cash dates can coincide on the model clock alone.
        if big_t == t || t <= 0.0 {
            return p0_big_t / p0_t;
        }
        let g = self.g_factor(t, big_t);
        let g_star = self.g_factor(t, self.forward_measure_time);
        let shock = if self.extreme_scale() {
            let sd = self.deviation(0., t);
            let width = g * sd;
            width * ((g_star - g * 0.5) * sd - z)
        } else {
            let y_t = self.state_variance(t);
            if y_t.val() <= 0. {
                return p0_big_t / p0_t;
            }
            -g * y_t.sqrt() * z + g * (g_star - g * 0.5) * y_t
        };
        (p0_big_t / p0_t) * shock.exp()
    }

    /// $T^*$-forward numeraire $N(t, z) = P(t, T^*; z)$ at time $t \in [0, T^*]$.
    #[inline]
    pub fn numeraire(&self, p0_t: T, p0_t_star: T, t: f64, z: T) -> T {
        if t <= 0.0 {
            return p0_t_star;
        }
        self.zerobond_standardized(p0_t, p0_t_star, t, self.forward_measure_time, z)
    }

    pub(crate) fn rollback_discount(
        &self,
        p0_t: T,
        t: f64,
    ) -> Result<GsrDiscount<T>, DatedGsrError> {
        if !(0. ..=self.forward_measure_time).contains(&t) {
            return Err(DatedGsrError::InvalidClock);
        }
        let loading = self.g_factor(t, self.forward_measure_time) * self.deviation(0., t);
        Ok(GsrDiscount {
            initial: checked_bond(p0_t)?,
            loading,
        })
    }

    // Distinct calendar events can share a model time. Their continuation
    // then passes through unchanged.
    pub(crate) fn rollback_transition(&self, from: f64, to: f64) -> Result<(T, T), DatedGsrError> {
        if from == to {
            return Ok((T::one(), T::zero()));
        }
        self.standardized_transition(from, to)
            .ok_or(DatedGsrError::InvalidClock)
    }

    /// Dated zero-coupon bond $P(\text{obs}, \text{maturity}; z)$ on an arbitrary curve.
    pub fn zerobond_at_dates<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if maturity_date < obs_date || obs_date < self.reference_date {
                return Err(DatedGsrError::InvalidClock);
            }
            if maturity_date == obs_date {
                return Ok(T::one());
            }
            let disc = CashflowDiscount::new(curve, curve_clock, self.reference_date)?;
            let p0_t = disc.at(obs_date)?;
            let p0_big_t = disc.at(maturity_date)?;
            let t = self.time_from_reference(obs_date)?;
            let big_t = self.time_from_reference(maturity_date)?;
            if big_t < t {
                return Err(DatedGsrError::InvalidClock);
            }
            checked_bond(self.zerobond_standardized(p0_t, p0_big_t, t, big_t, z))
        })
    }

    /// Exact `(P, dP/dz, d^2P/dz^2)` wrt standardized state `z` at scalar `z_val`
    /// (`P` and `dP/dz` in `T` preserve exact mixed parameter derivatives for 2nd-order IFT).
    pub(crate) fn zerobond_at_dates_jet_z<C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        curve_clock: &DayCounter,
        obs_date: Date,
        maturity_date: Date,
        z_val: f64,
    ) -> Result<(T, T, f64), DatedGsrError> {
        if maturity_date < obs_date || obs_date < self.reference_date {
            return Err(DatedGsrError::InvalidClock);
        }
        if maturity_date == obs_date {
            return Ok((T::one(), T::zero(), 0.0));
        }
        let disc = CashflowDiscount::new(curve, curve_clock, self.reference_date)?;
        let p0_t = disc.at(obs_date)?;
        let p0_big_t = disc.at(maturity_date)?;
        let t = self.time_from_reference(obs_date)?;
        let big_t = self.time_from_reference(maturity_date)?;
        if big_t < t {
            return Err(DatedGsrError::InvalidClock);
        }
        let zb =
            checked_bond(self.zerobond_standardized(p0_t, p0_big_t, t, big_t, T::from_f64(z_val)))?;
        if big_t <= t || t <= 0.0 {
            return Ok((zb, T::zero(), 0.0));
        }
        let k = -self.g_factor(t, big_t) * self.deviation(0., t);
        let d1 = k * zb;
        let d2 = k.val() * k.val() * zb.val();
        Ok((zb, checked_rate(d1)?, checked_rate(d2)?))
    }

    /// Conditional IBOR forward rate at `obs_date` for `fixing_date` and standardized state `z`,
    /// matching QuantLib `Gaussian1dModel::forwardRate`.
    pub fn ibor_forward_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &ql_curves::RateIndex,
        market: &IndexMarket<'_, F>,
        fixing_date: Date,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if let Some(hist) =
                index.historical_fixing(fixing_date, market.as_of, market.policy, market.history)?
            {
                return checked_rate(T::from_f64(hist));
            }
            let value_date = index.value_date(fixing_date)?;
            let end_date = index.maturity_date(value_date)?;
            self.projected_ibor_rate(index, market, value_date, end_date, obs_date, z)
        })
    }

    /// Conditional growth on an already resolved deposit, including a stub.
    pub(crate) fn projected_ibor_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &ql_curves::RateIndex,
        market: &IndexMarket<'_, F>,
        value_date: Date,
        end_date: Date,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        let tau = index
            .day_counter()
            .year_fraction(value_date, end_date, None, None);
        if !tau.is_finite() || tau <= 0.0 {
            return Err(DatedGsrError::InvalidHelper);
        }
        let log_g = forecast_log_growth(value_date, end_date, market.forward, market.curve_clock)?;
        let t = self.time_from_reference(obs_date)?;
        if t <= 0.0 {
            return checked_rate(log_g.exp_m1() / tau);
        }
        let tv = self.time_from_reference(value_date)?;
        let te = self.time_from_reference(end_date)?;
        let (drift, width) = self.deposit_adjustment(t, tv, te);
        checked_rate((log_g + width * z + drift).exp_m1() / tau)
    }

    // Log of the conditional bond ratio minus its initial log growth.
    pub(crate) fn deposit_adjustment(&self, t: f64, start: f64, end: f64) -> (T, T) {
        let gs = self.g_factor(t, start);
        let ge = self.g_factor(t, end);
        let g_star = self.g_factor(t, self.forward_measure_time);
        let dg = ge - gs;
        if self.extreme_scale()
            || (dg.val().abs() <= ge.val().abs() * f64::EPSILON.sqrt() && t < end)
        {
            let sd = self.deviation(0., t);
            let width = self.mean_reversion_decay(t, start) * self.g_factor(start.max(t), end) * sd;
            return (width * ((ge - g_star) * sd - width * 0.5), width);
        }
        let variance = self.state_variance(t);
        if variance.val() <= 0. {
            return (T::zero(), T::zero());
        }
        (
            (-dg * g_star + (ge * ge - gs * gs) * 0.5) * variance,
            dg * variance.sqrt(),
        )
    }

    /// Remaining covariance between an overnight return and a deferred
    /// payment. Each deposit stops accumulating risk on its fixing date.
    #[doc(hidden)]
    pub fn overnight_payment_delay(
        &self,
        coupon: &OvernightCoupon,
        obs_date: Date,
        start: Date,
        end: Date,
    ) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let t = self.time_from_reference(obs_date)?;
            // Each arithmetic term fixes a separate simple deposit. For
            // compounded growth the natural numeraire is the final maturity.
            let anchor = match coupon.convention().averaging {
                ql_instruments::OvernightAveraging::Arithmetic => end,
                ql_instruments::OvernightAveraging::Compounded => {
                    coupon.latest_observation_maturity()
                }
            };
            let pay = coupon.payment_date();
            if pay == anchor || end <= obs_date {
                return Ok(T::zero());
            }
            let maturity = self.time_from_reference(anchor)?;
            let payment = self.time_from_reference(pay)?;
            let resets = coupon.resets();
            let first = resets.partition_point(|r| r.observation.value_date < start);
            let mut adjustment = CashSum::new(T::zero());
            for reset in &resets[first..] {
                let r = reset.observation;
                if r.value_date >= end {
                    break;
                }
                if r.fixing_date > obs_date {
                    let f = self.time_from_reference(r.fixing_date)?;
                    let s = self.time_from_reference(r.value_date)?;
                    let e = self.time_from_reference(r.maturity_date)?;
                    if f < t || s < f || e < s {
                        return Err(DatedGsrError::InvalidClock);
                    }
                    let width = self.mean_reversion_decay(f, s) * self.g_factor(s, e);
                    let lag = if payment >= maturity {
                        -self.mean_reversion_decay(f, maturity) * self.g_factor(maturity, payment)
                    } else {
                        self.g_factor(f, maturity) - self.g_factor(f, payment)
                    };
                    adjustment.add(width * lag * self.conditional_variance(t, f));
                }
                // A lockout reuses a single projected fixing with new weights.
                if r.maturity_date >= end {
                    break;
                }
            }
            checked_rate(adjustment.value())
        })
    }

    /// Log growth for each unresolved overnight deposit is affine in the
    /// raw state. Keep the two coefficients separate until observing that state.
    #[doc(hidden)]
    pub fn overnight_projection<'a, F: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &'a OvernightCoupon,
        market: &IndexMarket<'_, F>,
        obs_date: Date,
        payment_measure: bool,
    ) -> Result<ql_instruments::OvernightProjection<'a, (T, T)>, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let t = self.time_from_reference(obs_date)?;
            let sd = self.deviation(0., t);
            coupon.prepare_projection(market, |start, end| {
                // Use the initial forward for any unpublished part already
                // accrued by observation, including a split through a lockout.
                let mut growth =
                    forecast_log_growth(start, end, market.forward, market.curve_clock)?;
                if payment_measure {
                    growth += self.overnight_payment_delay(coupon, obs_date, start, end)?;
                }
                if end <= obs_date || obs_date == self.reference_date {
                    return Ok((growth, T::zero()));
                }
                let s = self.time_from_reference(start.max(obs_date))?;
                let e = self.time_from_reference(end)?;
                if s < t || e < s {
                    return Err(DatedGsrError::InvalidClock);
                }
                let dg = self.mean_reversion_decay(t, s) * self.g_factor(s, e);
                // (G_e²−G_s²) Var[x]/2 with G_e−G_s computed over the
                // actual deposit. A daily rate can lie below a bond tick.
                let drift = dg * sd * (self.g_factor(t, s) + dg * 0.5) * sd;
                Ok((checked_rate(growth + drift)?, checked_rate(dg)?))
            })
        })
    }

    /// Conditional overnight coupon at the standardized forward-measure state.
    pub fn overnight_compounded_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &OvernightCoupon,
        market: &IndexMarket<'_, F>,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let t = self.time_from_reference(obs_date)?;
            self.overnight_coupon_rate_at_state(
                coupon,
                market,
                obs_date,
                self.state_from_standardized(t, z),
                T::one(),
                T::zero(),
            )
        })
    }

    /// Overnight coupon rate projected at the raw Gaussian state `x_t`.
    /// The coupon applies the spread inside or outside daily compounding.
    pub fn overnight_coupon_rate_at_state<F: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &OvernightCoupon,
        market: &IndexMarket<'_, F>,
        obs_date: Date,
        x_t: T,
        gearing: T,
        spread: T,
    ) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !x_t.all_lanes_finite() {
                return Err(DatedGsrError::Numerical);
            }
            let plan = self.overnight_projection(coupon, market, obs_date, false)?;
            Ok(plan
                .value(1., gearing, spread, |(base, dg)| dg.mul_add(x_t, base))?
                .rate)
        })
    }

    /// Conditional swap annuity at `obs_date` and standardized state `z`,
    /// matching QuantLib `Gaussian1dModel::swapAnnuity`.
    pub fn cms_swap_annuity(
        &self,
        swap_market: &DatedSwapIndexMarket<'_, T>,
        fixing_date: Date,
        tenor: ql_time::Period,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            checked_bond(self.cms_swap_annuity_inner(
                swap_market,
                fixing_date,
                tenor,
                obs_date,
                z,
            )?)
        })
    }

    fn cms_swap_annuity_inner(
        &self,
        swap_market: &DatedSwapIndexMarket<'_, T>,
        fixing_date: Date,
        tenor: ql_time::Period,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        let swap = swap_market.index.underlying_swap(fixing_date, tenor)?;
        let disc = CashflowDiscount::new(
            swap_market.discount,
            swap_market.discount_clock,
            self.reference_date,
        )?;
        let p0_obs = disc.at(obs_date)?;
        let t_obs = self.time_from_reference(obs_date)?;
        let mut annuity = T::zero();
        for f in swap.fixed_leg() {
            let t_pay = self.time_from_reference(f.payment_date)?;
            let zb = self.zerobond_standardized(p0_obs, disc.at(f.payment_date)?, t_obs, t_pay, z);
            annuity += zb * f.fraction;
        }
        Ok(annuity)
    }

    /// Conditional forward swap rate at `obs_date` and standardized state `z`,
    /// matching QuantLib `Gaussian1dModel::swapRate` (including multi-curve projection + discounting).
    pub fn cms_swap_rate(
        &self,
        swap_market: &DatedSwapIndexMarket<'_, T>,
        fixing_date: Date,
        tenor: ql_time::Period,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            checked_rate(self.cms_swap_rate_inner(swap_market, fixing_date, tenor, obs_date, z)?)
        })
    }

    fn cms_swap_rate_inner(
        &self,
        swap_market: &DatedSwapIndexMarket<'_, T>,
        fixing_date: Date,
        tenor: ql_time::Period,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        let as_of = swap_market.ibor.as_of;
        if fixing_date < as_of
            || (fixing_date == as_of && swap_market.today != ql_curves::TodayFixing::Forecast)
        {
            return Ok(swap_market.rate(fixing_date, tenor)?);
        }
        let swap = swap_market.index.underlying_swap(fixing_date, tenor)?;
        let disc_d = CashflowDiscount::new(
            swap_market.discount,
            swap_market.discount_clock,
            self.reference_date,
        )?;
        let p0_obs_d = disc_d.at(obs_date)?;
        let t_obs = self.time_from_reference(obs_date)?;
        let mut annuity = T::zero();
        for f in swap.fixed_leg() {
            let t_pay = self.time_from_reference(f.payment_date)?;
            annuity +=
                self.zerobond_standardized(p0_obs_d, disc_d.at(f.payment_date)?, t_obs, t_pay, z)
                    * f.fraction;
        }
        if annuity.val() <= 0.0 || !annuity.all_lanes_finite() {
            return Err(DatedGsrError::Numerical);
        }
        let mut float_leg = T::zero();
        for c in swap.floating_leg() {
            let rate = self.projected_ibor_rate(
                c.index(),
                &swap_market.ibor,
                c.fixing_value_date(),
                c.fixing_end_date(),
                obs_date,
                z,
            )?;
            let pay = c.payment_date();
            let tp = self.time_from_reference(pay)?;
            let df = self.zerobond_standardized(p0_obs_d, disc_d.at(pay)?, t_obs, tp, z);
            float_leg += rate * c.accrual_fraction() * df;
        }
        Ok(float_leg / annuity)
    }

    /// Exact Jamshidian single-crossing forward coupon-bond option under `DatedGsrModel`,
    /// reducing identically to [`HullWhite1F::forward_coupon_bond_option`] when single-piece.
    pub fn forward_coupon_bond_option(
        &self,
        expiry: f64,
        start: f64,
        start_discount: T,
        cashflows: &[HwBondCashflow<T>],
        strike: T,
        is_call: bool,
    ) -> Result<T, HwBondOptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.forward_coupon_bond_option_inner(
                expiry,
                start,
                start_discount,
                cashflows,
                strike,
                is_call,
            )
        })
    }

    fn forward_coupon_bond_option_inner(
        &self,
        expiry: f64,
        start: f64,
        start_discount: T,
        cashflows: &[HwBondCashflow<T>],
        strike: T,
        is_call: bool,
    ) -> Result<T, HwBondOptionError> {
        use HwBondOptionError::*;
        if !expiry.is_finite()
            || expiry < 0.
            || !start.is_finite()
            || start < expiry
            || cashflows.is_empty()
            || !strike.all_lanes_finite()
            || !start_discount.all_lanes_finite()
            || start_discount.val() <= 0.
            || self
                .volatilities
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.)
            || self.reversions.iter().any(|k| !k.all_lanes_finite())
        {
            return Err(InvalidTerms);
        }
        let scale = self.bond_volatility_scale(expiry, start);
        price_gaussian_coupon_bond_option_core(
            start,
            start_discount,
            cashflows,
            strike,
            is_call,
            |payment_time| scale * self.g_factor(start, payment_time),
        )
    }

    /// Multiply by G(start, payment) for the bond loading relative to start.
    pub(crate) fn bond_volatility_scale(&self, expiry: f64, start: f64) -> T {
        self.deviation(0., expiry) * self.mean_reversion_decay(expiry, start)
    }
}

// A delayed deposit records fixing, accrual start and accrual end.
// Ordinary payments need only an amount and a payment time.
type GeneralSwaptionTerm<T> = (T, Option<(f64, f64, f64)>, f64);

/// Signed discounted cash flows of a swap at a Gaussian exercise date.
/// All times use the model clock. Positive amounts accrue to the holder.
#[doc(hidden)]
#[derive(Clone, Debug, Default)]
pub struct GsrSwaptionCashflows<T: Real>(Vec<GeneralSwaptionTerm<T>>);

impl<T: Real> GsrSwaptionCashflows<T> {
    pub fn payment(&mut self, pv: T, pay: f64) {
        self.0.push((pv, None, pay));
    }

    /// The floating payment has initial value `base * expm1(log_growth)`.
    /// Base includes gearing, accrual scaling and the payment discount.
    pub fn deposit(&mut self, base: T, log_growth: T, fixing: f64, start: f64, end: f64, pay: f64) {
        let (lag, time) = if pay == end {
            (None, start)
        } else {
            (Some((fixing, start, end)), pay)
        };
        // Keep the excess over one as a separate signed payment.
        if log_growth.val().abs() <= f64::EPSILON.sqrt() {
            self.0.push((base, lag, time));
            self.0.push((base * log_growth.exp_m1(), lag, time));
        } else {
            self.0.push((base * log_growth.exp(), lag, time));
        }
        self.payment(-base, pay);
    }

    /// Positive and negative exposure under a common exercise-forward measure.
    pub fn exposure_pair(
        &self,
        model: &DatedGsrModel<T>,
        expiry: f64,
    ) -> Result<(T, T), DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| self.pair(model, model, expiry))
    }

    fn pair(
        &self,
        model: &DatedGsrModel<T>,
        lag_model: &DatedGsrModel<T>,
        expiry: f64,
    ) -> Result<(T, T), DatedGsrError> {
        if !expiry.is_finite() || expiry < 0. {
            return Err(DatedGsrError::InvalidClock);
        }
        let sd = model.deviation(0., expiry);
        let mut terms = Vec::with_capacity(self.0.len());
        for &(pv, lag, payment) in &self.0 {
            if !payment.is_finite() || payment < expiry {
                return Err(DatedGsrError::InvalidClock);
            }
            let gp = model.g_factor(expiry, payment);
            if let Some((fixing, start, end)) = lag {
                if ![fixing, start, end].into_iter().all(f64::is_finite)
                    || end < start
                    || start < expiry
                {
                    return Err(DatedGsrError::InvalidClock);
                }
                // The payment delay accrues covariance until fixing. The
                // conditional randomness of the swap stops at exercise.
                let f = fixing.max(expiry);
                let ge = model.g_factor(f, end);
                let covariance = (model.g_factor(f, start) - ge)
                    * (model.g_factor(f, payment) - ge)
                    * lag_model.state_variance(f);
                let load = model.g_factor(expiry, start) - model.g_factor(expiry, end) + gp;
                let vol = load * sd;
                if covariance.val().abs() <= f64::EPSILON.sqrt() {
                    terms.push(GaussianTerm { pv, vol });
                    terms.push(GaussianTerm {
                        pv: pv * covariance.exp_m1(),
                        vol,
                    });
                } else {
                    terms.push(GaussianTerm {
                        pv: pv * covariance.exp(),
                        vol,
                    });
                }
            } else {
                terms.push(GaussianTerm { pv, vol: gp * sd });
            }
        }
        if terms.iter().all(|p| p.vol.val() == 0.) {
            let mut net = CashSum::new(T::zero());
            for p in &terms {
                if !p.vol.all_lanes_finite() {
                    return Err(DatedGsrError::Numerical);
                }
                net.add(p.pv);
            }
            let diff = checked_rate(net.value())?;
            if diff.val() == 0. && diff.has_nonzero_derivative_lanes() {
                return Err(DatedGsrError::UndefinedRisk);
            }
            return Ok((diff.max_val(T::zero()), (-diff).max_val(T::zero())));
        }
        Ok(gaussian_exposure_pair(&terms)?)
    }
}

/// European swaption calibration helper for [`DatedGsrModel`], supporting single-curve and
/// multi-curve (OIS discounting + IBOR forwarding) setups, arbitrary notionals, and ATM or
/// explicit strikes (including calibrating baskets generated by `BasketGeneratingEngine`).
#[derive(Clone, Debug)]
pub struct GsrSwaptionHelper<T: Real = f64> {
    reference_date: Date,
    model_clock: DayCounter,
    expiry: Date,
    start: Date,
    end: Date,
    model_expiry: f64,
    model_start: f64,
    quote_time: f64,
    notional: T,
    annuity: T,
    forward: T,
    strike: T,
    payer: bool,
    start_discount: T,
    /// Pure single-curve coupon-bond flows when the floating leg telescopes identically to `start - end`.
    bond_flows: Option<Vec<HwBondCashflow<T>>>,
    /// General multi-curve / non-telescoping signed payer cashflow terms (payer = +floating - fixed).
    general_terms: GsrSwaptionCashflows<T>,
    quote_model: OptionletModel<T>,
    volatility: T,
    market_value: T,
}

fn swaption_quote_value<T: Real>(
    model: OptionletModel<T>,
    forward: T,
    strike: T,
    time: f64,
    volatility: T,
    payer: bool,
    annuity: T,
) -> Result<T, DatedGsrError> {
    if !volatility.all_lanes_finite() || volatility.val() <= 0. {
        return Err(DatedGsrError::InvalidHelper);
    }
    let value = crate::dated_swaption::swaption_premium(
        model, forward, strike, time, volatility, payer, annuity,
    )?;
    (value.all_lanes_finite() && value.val() > 0.)
        .then_some(value)
        .ok_or(DatedGsrError::InvalidHelper)
}

impl<T: Real> GsrSwaptionHelper<T> {
    /// Resolve a standard spot-starting European swaption helper from market quote conventions,
    /// supporting distinct forwarding (`forward_curve`) and discounting (`discount_curve`) curves.
    pub fn resolve<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        c: &HwHelperConvention,
        q: HwHelperQuote,
        forward_curve: &F,
        forward_clock: &DayCounter,
        discount_curve: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<Self, DatedGsrError> {
        if c.index.is_overnight() || !q.volatility.is_finite() || q.volatility <= 0. {
            return Err(DatedGsrError::InvalidHelper);
        }
        let origin = discount_curve.reference_date();
        if forward_curve.reference_date() != origin {
            return Err(DatedGsrError::InvalidClock);
        }
        let (expiry, _, _, swap) = crate::dated_hw_calibration::resolve_helper_swap(
            c,
            q,
            origin,
            SwapType::Payer,
            DatedGsrError::InvalidHelper,
        )?;
        let model = match c.quote_model {
            OptionletModel::Normal => OptionletModel::Normal,
            OptionletModel::ShiftedLognormal { shift } => OptionletModel::ShiftedLognormal {
                shift: T::from_f64(shift),
            },
        };
        Self::from_swap(
            &swap,
            expiry,
            q.strike.map(T::from_f64),
            T::one(),
            None,
            model,
            T::from_f64(q.volatility),
            forward_curve,
            forward_clock,
            discount_curve,
            discount_clock,
            model_clock,
            &DayCounter::Act365Fixed,
        )
    }

    /// Build a European swaption calibration helper from an explicit underlying `DatedIborSwap`.
    /// When `strike` is `None`, the par forward swap rate is used; when `explicit_side` is `None`,
    /// the out-of-the-money side (`strike > forward` -> Payer, else Receiver) is chosen.
    #[allow(clippy::too_many_arguments)]
    pub fn from_swap<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        swap: &DatedIborSwap,
        expiry: Date,
        strike: Option<T>,
        notional: T,
        explicit_side: Option<SwapType>,
        quote_model: OptionletModel<T>,
        volatility: T,
        forward_curve: &F,
        forward_clock: &DayCounter,
        discount_curve: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
        vol_clock: &DayCounter,
    ) -> Result<Self, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            Self::from_swap_inner(
                swap,
                expiry,
                strike,
                notional,
                explicit_side,
                quote_model,
                volatility,
                forward_curve,
                forward_clock,
                discount_curve,
                discount_clock,
                model_clock,
                vol_clock,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn from_swap_inner<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        swap: &DatedIborSwap,
        expiry: Date,
        strike: Option<T>,
        notional: T,
        explicit_side: Option<SwapType>,
        quote_model: OptionletModel<T>,
        volatility: T,
        forward_curve: &F,
        forward_clock: &DayCounter,
        discount_curve: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
        vol_clock: &DayCounter,
    ) -> Result<Self, DatedGsrError> {
        let origin = discount_curve.reference_date();
        if forward_curve.reference_date() != origin
            || expiry <= origin
            || !notional.all_lanes_finite()
            || notional.val() <= 0.
            || !volatility.all_lanes_finite()
            || volatility.val() <= 0.
        {
            return Err(DatedGsrError::InvalidHelper);
        }
        let floating = swap.floating_leg();
        let fixed = swap.fixed_leg();
        if floating.is_empty() || fixed.is_empty() {
            return Err(DatedGsrError::InvalidHelper);
        }
        let start = floating[0].accrual_start().min(fixed[0].accrual_start);
        let end = floating
            .last()
            .unwrap()
            .payment_date()
            .max(fixed.last().unwrap().payment_date);
        if start < expiry || end <= start {
            return Err(DatedGsrError::InvalidHelper);
        }
        let mtime = |d: Date| -> Result<f64, DatedGsrError> {
            if d < origin {
                return Err(DatedGsrError::InvalidClock);
            }
            let t = model_clock.year_fraction(origin, d, None, None);
            (t.is_finite() && t >= 0.)
                .then_some(t)
                .ok_or(DatedGsrError::InvalidClock)
        };
        let model_expiry = mtime(expiry)?;
        let model_start = mtime(start)?;
        let quote_time = vol_clock.year_fraction(origin, expiry, None, None);
        if model_expiry <= 0.
            || model_start < model_expiry
            || !quote_time.is_finite()
            || quote_time <= 0.
        {
            return Err(DatedGsrError::InvalidHelper);
        }

        let empty_fixings = ql_curves::IndexFixings::empty(floating[0].index());
        let ibor_mkt = IndexMarket {
            as_of: origin,
            history: &empty_fixings,
            policy: Default::default(),
            forward: forward_curve,
            curve_clock: forward_clock,
        };
        let val = swap.price(
            &ibor_mkt,
            discount_curve,
            discount_clock,
            SwapValuationDates {
                settlement: origin,
                npv_date: origin,
                include_settlement_payments: false,
            },
            T::zero(),
            T::one(),
            T::zero(),
        )?;
        let forward = val.fair_fixed_rate.ok_or(DatedGsrError::InvalidHelper)?;
        let unit_annuity = val.fixed_annuity / swap.notional();
        let annuity = unit_annuity * notional;
        let strike = strike.unwrap_or(forward);
        if !forward.all_lanes_finite()
            || !strike.all_lanes_finite()
            || !annuity.all_lanes_finite()
            || annuity.val() <= 0.
        {
            return Err(DatedGsrError::InvalidHelper);
        }
        let payer = match explicit_side {
            Some(s) => s == SwapType::Payer,
            None => strike.val() > forward.val(),
        };
        let market_value = swaption_quote_value(
            quote_model,
            forward,
            strike,
            quote_time,
            volatility,
            payer,
            annuity,
        )?;

        let disc_d = CashflowDiscount::new(discount_curve, discount_clock, origin)?;
        let start_discount = disc_d.at(start)?;

        // Equality of small absolute discounts does not imply equality of
        // deposit growth. Compare the growth and all of its active lanes.
        let mut telescopes = fixed.last().is_some_and(|p| p.payment_date == end);
        let mut cursor = start;
        let mut deposits = Vec::with_capacity(floating.len());
        for c in floating {
            let s = c.fixing_value_date();
            let e = c.fixing_end_date();
            let tau = c.index().day_counter().year_fraction(s, e, None, None);
            if !tau.is_finite() || tau <= 0. {
                return Err(DatedGsrError::InvalidHelper);
            }
            let growth = forecast_log_growth(s, e, forward_curve, forward_clock)?;
            if telescopes {
                telescopes = s == cursor
                    && e == c.payment_date()
                    && c.fixing_date() >= expiry
                    && c.accrual_fraction() == tau
                    && ql_ad::TapeScope::probe(|| -> Result<bool, DatedGsrError> {
                        let basis =
                            growth - forecast_log_growth(s, e, discount_curve, discount_clock)?;
                        Ok(basis.val() == 0. && !basis.has_nonzero_derivative_lanes())
                    })?;
            }
            cursor = e;
            deposits.push((growth, tau));
        }
        telescopes &= cursor == end;
        let bond_flows = if telescopes {
            let mut flows = Vec::with_capacity(fixed.len());
            let last_idx = fixed.len() - 1;
            for (i, f) in fixed.iter().enumerate() {
                let amt = strike.mul_add(
                    T::from_f64(f.fraction),
                    if i == last_idx { T::one() } else { T::zero() },
                );
                if !amt.all_lanes_finite() {
                    return Err(DatedGsrError::Numerical);
                }
                flows.push(HwBondCashflow {
                    payment_time: mtime(f.payment_date)?,
                    discount: disc_d.at(f.payment_date)?,
                    amount: amt,
                });
            }
            Some(flows)
        } else {
            None
        };

        let mut general_terms = GsrSwaptionCashflows::default();
        if bond_flows.is_none() {
            general_terms.0.reserve(fixed.len() + 2 * floating.len());
            for f in fixed {
                let tp = mtime(f.payment_date)?;
                let pv = -notional * strike * f.fraction * disc_d.at(f.payment_date)?;
                general_terms.payment(pv, tp);
            }
            for (c, (growth, tau)) in floating.iter().zip(deposits) {
                let p = c.payment_date();
                let tp = mtime(p)?;
                let ts = mtime(c.fixing_value_date())?;
                let te = mtime(c.fixing_end_date())?;
                let base = notional * (c.accrual_fraction() / tau) * disc_d.at(p)?;
                let fixing = mtime(c.fixing_date().max(expiry))?;
                general_terms.deposit(base, growth, fixing, ts, te, tp);
            }
        }

        Ok(Self {
            reference_date: origin,
            model_clock: model_clock.clone(),
            expiry,
            start,
            end,
            model_expiry,
            model_start,
            quote_time,
            notional,
            annuity,
            forward,
            strike,
            payer,
            start_discount,
            bond_flows,
            general_terms,
            quote_model,
            volatility,
            market_value,
        })
    }

    pub fn expiry(&self) -> Date {
        self.expiry
    }
    pub fn start(&self) -> Date {
        self.start
    }
    pub fn end(&self) -> Date {
        self.end
    }
    pub fn model_expiry(&self) -> f64 {
        self.model_expiry
    }
    pub fn notional(&self) -> T {
        self.notional
    }
    pub fn annuity(&self) -> T {
        self.annuity
    }
    pub fn forward(&self) -> T {
        self.forward
    }
    pub fn strike(&self) -> T {
        self.strike
    }
    pub fn is_payer(&self) -> bool {
        self.payer
    }
    pub fn quote_model(&self) -> OptionletModel<T> {
        self.quote_model
    }
    pub fn volatility(&self) -> T {
        self.volatility
    }
    pub fn market_value(&self) -> T {
        self.market_value
    }

    pub fn with_volatility(&self, volatility: T) -> Result<Self, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let market_value = swaption_quote_value(
                self.quote_model,
                self.forward,
                self.strike,
                self.quote_time,
                volatility,
                self.payer,
                self.annuity,
            )?;
            let mut out = self.clone();
            out.volatility = volatility;
            out.market_value = market_value;
            Ok(out)
        })
    }

    /// Lift an `f64` helper into a generic `Real` type `U` (e.g. `Dual<N>` or `Dual2<N>`),
    /// optionally replacing the volatility quote with `vol_override`.
    pub fn lift_with_vol<U: Real>(
        &self,
        vol_override: U,
    ) -> Result<GsrSwaptionHelper<U>, DatedGsrError>
    where
        T: Copy,
    {
        ql_ad::TapeScope::rollback_on_err(|| {
            let mut out = self.snapshot::<U>();
            out.market_value = swaption_quote_value(
                out.quote_model,
                out.forward,
                out.strike,
                out.quote_time,
                vol_override,
                out.payer,
                out.annuity,
            )?;
            out.volatility = vol_override;
            Ok(out)
        })
    }

    fn snapshot<U: Real>(&self) -> GsrSwaptionHelper<U> {
        let quote_model = match self.quote_model {
            OptionletModel::Normal => OptionletModel::Normal,
            OptionletModel::ShiftedLognormal { shift } => OptionletModel::ShiftedLognormal {
                shift: U::from_f64(shift.val()),
            },
        };
        GsrSwaptionHelper {
            reference_date: self.reference_date,
            model_clock: self.model_clock.clone(),
            expiry: self.expiry,
            start: self.start,
            end: self.end,
            model_expiry: self.model_expiry,
            model_start: self.model_start,
            quote_time: self.quote_time,
            notional: U::from_f64(self.notional.val()),
            annuity: U::from_f64(self.annuity.val()),
            forward: U::from_f64(self.forward.val()),
            strike: U::from_f64(self.strike.val()),
            payer: self.payer,
            start_discount: U::from_f64(self.start_discount.val()),
            bond_flows: self.bond_flows.as_ref().map(|v| {
                v.iter()
                    .map(|f| HwBondCashflow {
                        payment_time: f.payment_time,
                        discount: U::from_f64(f.discount.val()),
                        amount: U::from_f64(f.amount.val()),
                    })
                    .collect()
            }),
            general_terms: GsrSwaptionCashflows(
                self.general_terms
                    .0
                    .iter()
                    .map(|&(pv, pair, tp)| (U::from_f64(pv.val()), pair, tp))
                    .collect(),
            ),
            quote_model,
            volatility: U::from_f64(self.volatility.val()),
            market_value: U::from_f64(self.market_value.val()),
        }
    }

    // All cached exercise, accrual and payment times share the resolution clock.
    fn check_clock(&self, reference: Date, clock: &DayCounter) -> Result<(), DatedGsrError> {
        if reference != self.reference_date || clock != &self.model_clock {
            return Err(DatedGsrError::InvalidClock);
        }
        Ok(())
    }

    /// European swaption PV under `model`. Uses exact Jamshidian bond-option decomposition when
    /// single-curve telescoping holds, and Gaussian integration over signed exercise regions
    /// for multi-curve or non-telescoping swaps.
    pub fn model_value(&self, model: &DatedGsrModel<T>) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.check_clock(model.reference_date(), model.model_clock())?;
            if let Some(flows) = &self.bond_flows {
                let width = model.bond_volatility_scale(self.model_expiry, self.model_start);
                let terms = flows
                    .iter()
                    .map(|cash| GaussianTerm {
                        pv: cash.amount * cash.discount,
                        vol: width * model.g_factor(self.model_start, cash.payment_time),
                    })
                    .collect();
                let gap = (self.strike - self.forward) * (self.annuity / self.notional);
                let unit =
                    crate::swaption::coupon_swaption(terms, self.start_discount, gap, self.payer)?;
                return checked_rate(unit * self.notional);
            }
            self.model_value_general(model, model)
        })
    }

    fn model_value_general(
        &self,
        model: &DatedGsrModel<T>,
        lag_model: &DatedGsrModel<T>,
    ) -> Result<T, DatedGsrError> {
        let (payer, receiver) = self
            .general_terms
            .pair(model, lag_model, self.model_expiry)?;
        Ok(if self.payer { payer } else { receiver })
    }

    pub fn implied_volatility(&self, model_npv: T) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let unit = model_npv / self.annuity;
            if !unit.all_lanes_finite() || unit.val() <= 0. {
                return Err(DatedGsrError::Numerical);
            }
            let t = T::from_f64(self.quote_time);
            let iv = match self.quote_model {
                OptionletModel::Normal => {
                    implied_normal_vol(self.forward, self.strike, t, unit, self.payer)
                }
                OptionletModel::ShiftedLognormal { shift } => implied_black_with_difference(
                    self.forward + shift,
                    self.strike + shift,
                    self.forward - self.strike,
                    t,
                    unit,
                    self.payer,
                ),
            }
            .map_err(|_| DatedGsrError::Numerical)?;
            (iv.all_lanes_finite() && iv.val() > 0.)
                .then_some(iv)
                .ok_or(DatedGsrError::Numerical)
        })
    }

    pub fn residual(
        &self,
        model: &DatedGsrModel<T>,
        objective: HwFitObjective,
    ) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let p = self.model_value(model)?;
            let r = match objective {
                HwFitObjective::AbsolutePrice => p - self.market_value,
                HwFitObjective::RelativePrice => (p - self.market_value) / self.market_value,
                HwFitObjective::ImpliedVolatility => self.implied_volatility(p)? - self.volatility,
            };
            r.all_lanes_finite()
                .then_some(r)
                .ok_or(DatedGsrError::Numerical)
        })
    }
}

impl From<&crate::HwCalibrationHelper> for GsrSwaptionHelper<f64> {
    fn from(h: &crate::HwCalibrationHelper) -> Self {
        Self {
            reference_date: h.reference_date,
            model_clock: h.model_clock.clone(),
            expiry: h.expiry(),
            start: h.start(),
            end: h.end(),
            model_expiry: h.model_expiry,
            model_start: h.model_start,
            quote_time: h.quote_time,
            notional: 1.0,
            annuity: h.annuity(),
            forward: h.forward(),
            strike: h.strike(),
            payer: h.is_payer(),
            start_discount: h.ds,
            bond_flows: Some(h.flows.clone()),
            general_terms: GsrSwaptionCashflows::default(),
            quote_model: h.quote_model,
            volatility: h.volatility(),
            market_value: h.market_value(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct GsrFitRow<T: Real = f64> {
    pub expiry: Date,
    pub step_volatility: T,
    pub market_value: T,
    pub model_value: T,
    pub model_implied_vol: T,
    pub residual: T,
}

#[derive(Clone, Debug)]
pub struct DatedGsrCalibrationResult {
    pub model: DatedGsrModel<f64>,
    pub rows: Vec<GsrFitRow<f64>>,
    pub sum_squared_error: f64,
    /// Jacobian $J_{i, j} = \partial \sigma_i / \partial q_j$ of calibrated step volatilities
    /// with respect to each annual quote. Payment lags can couple earlier rows to later quotes.
    pub quote_risk: Vec<Vec<f64>>,
}

impl DatedGsrCalibrationResult {
    /// Lift the calibrated `DatedGsrModel<f64>` into `DatedGsrModel<Dual<N>>` along `seeds`
    /// in annual market volatility quote space.
    pub fn with_quote_seeds<const N: usize>(
        &self,
        seeds: &[[f64; N]],
    ) -> Result<DatedGsrModel<Dual<N>>, DatedGsrError> {
        if seeds.len() != self.rows.len()
            || seeds.len() != self.model.volatilities.len()
            || self.quote_risk.len() != seeds.len()
            || self.quote_risk.iter().any(|r| r.len() != seeds.len())
            || seeds.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(DatedGsrError::InvalidParameters);
        }
        let mut vols = Vec::with_capacity(self.model.volatilities.len());
        for (i, &sigma_i) in self.model.volatilities.iter().enumerate() {
            let row = &self.quote_risk[i];
            let d = std::array::from_fn(|lane| {
                row.iter().zip(seeds).fold(0.0, |acc, (&sensitivity, q)| {
                    sensitivity.mul_add(q[lane], acc)
                })
            });
            let dual = Dual { val: sigma_i, d };
            if !dual.all_lanes_finite() {
                return Err(DatedGsrError::Numerical);
            }
            vols.push(dual);
        }
        let revs = self
            .model
            .reversions
            .iter()
            .map(|&k| Dual::from_value(k))
            .collect();
        DatedGsrModel::new(
            self.model.reference_date,
            self.model.model_clock.clone(),
            self.model.step_dates.clone(),
            vols,
            revs,
            self.model.forward_measure_time,
        )
    }
}

// A sequential solve is exact unless a lagged deposit resets in a later
// volatility bucket. For coupled rows it supplies the joint solve's initial guess.
fn solve_step_sigma_primal(
    i: usize,
    helper: &GsrSwaptionHelper,
    model: &mut DatedGsrModel,
    lag_model: Option<&DatedGsrModel>,
) -> Result<f64, DatedGsrError> {
    let mut hi = if i == 0 {
        0.01
    } else {
        model.volatilities[i - 1].max(1e-3)
    };
    let mut eval = |s: f64| {
        model.volatilities[i..].fill(s);
        let pv = if let Some(frozen) = lag_model
            && helper.bond_flows.is_none()
        {
            helper.model_value_general(model, frozen)?
        } else {
            helper.model_value(model)?
        };
        Ok(pv - helper.market_value)
    };
    let f_zero = eval(0.0)?;
    if f_zero >= 0.0 {
        if f_zero <= 1e-14 * helper.market_value {
            return Ok(1e-12);
        }
        return Err(DatedGsrError::CalendarArbitrage { step: i });
    }
    let fail = || DatedGsrError::NoConvergence { step: i };
    for _ in 0..=40 {
        if eval(hi)? >= 0. {
            let root = try_brent_solve(eval, 0., hi, 0., 200, |_| fail())?;
            return (root > 0. && root.is_finite())
                .then_some(root)
                .ok_or_else(fail);
        }
        hi *= 2.;
    }
    Err(fail())
}

// Scale each equation by its annuity to remove cash units. All three
// reporting objectives have the same price root and implicit derivatives.
fn inverse_price_jacobian(
    helpers: &[GsrSwaptionHelper],
    model: &DatedGsrModel,
    coupled: bool,
) -> Result<DMatrix<f64>, DatedGsrError> {
    let n = helpers.len();
    let mut jac = DMatrix::<f64>::zeros(n, n);
    let mut m = DatedGsrModel::new(
        model.reference_date,
        model.model_clock.clone(),
        model.step_dates.clone(),
        model
            .volatilities
            .iter()
            .copied()
            .map(Dual::<1>::from_value)
            .collect(),
        model
            .reversions
            .iter()
            .copied()
            .map(Dual::from_value)
            .collect(),
        model.forward_measure_time,
    )?;
    for (i, h) in helpers.iter().enumerate() {
        let q = h.snapshot::<Dual<1>>();
        for j in 0..if coupled { n } else { i + 1 } {
            m.volatilities[j].d[0] = 1.;
            jac[(i, j)] = q.model_value(&m)?.d[0] / h.annuity;
            m.volatilities[j].d[0] = 0.;
        }
    }
    let inverse = if coupled {
        jac.try_inverse()
    } else {
        jac.solve_lower_triangular(&DMatrix::identity(n, n))
    };
    inverse
        .filter(|m| m.iter().all(|v| v.is_finite()))
        .ok_or(DatedGsrError::Numerical)
}

fn solve_volatilities(
    helpers: &[GsrSwaptionHelper],
    model: &mut DatedGsrModel,
) -> Result<DMatrix<f64>, DatedGsrError> {
    let coupled = helpers.iter().zip(&model.step_times).any(|(h, &step)| {
        h.general_terms
            .0
            .iter()
            .any(|&(_, lag, p)| lag.is_some_and(|(f, _, end)| f > step && end != p))
    });
    // Freezing lag covariance on a second pass avoids starting the
    // joint solve on a wing with a numerically zero exercise probability.
    let bootstrap = |model: &mut DatedGsrModel, lag_model: Option<&DatedGsrModel>| {
        for (i, h) in helpers.iter().enumerate() {
            let sigma = match solve_step_sigma_primal(i, h, model, lag_model) {
                Ok(v) => v,
                Err(
                    DatedGsrError::CalendarArbitrage { .. } | DatedGsrError::NoConvergence { .. },
                ) if coupled => 0.01,
                Err(e) => return Err(e),
            };
            model.volatilities[i..].fill(sigma);
        }
        Ok(())
    };
    bootstrap(model, None)?;
    if !coupled {
        return inverse_price_jacobian(helpers, model, false);
    }
    let frozen = model.clone();
    bootstrap(model, Some(&frozen))?;

    // Only the lagged case needs a damped Newton correction. Reject
    // negative widths and keep all trial evaluations on primal values.
    let errors = |m: &DatedGsrModel| -> Result<_, DatedGsrError> {
        let mut r = nalgebra::DVector::zeros(helpers.len());
        let mut worst = (0, 0.);
        for (i, h) in helpers.iter().enumerate() {
            let diff = h.model_value(m)? - h.market_value;
            r[i] = diff / h.annuity;
            let relative = diff.abs() / h.market_value;
            if relative > worst.1 {
                worst = (i, relative);
            }
        }
        Ok((r, worst))
    };
    let (mut r, mut worst) = errors(model)?;
    let mut inv = inverse_price_jacobian(helpers, model, true)?;
    for _ in 0..20 {
        if worst.1 <= 5e-14 {
            break;
        }
        let step = &inv * &r;
        let old = model.volatilities.clone();
        let mut damping = 1.;
        let mut improved = false;
        for _ in 0..20 {
            for (i, v) in model.volatilities.iter_mut().enumerate() {
                *v = old[i] - damping * step[i];
            }
            if model.volatilities.iter().all(|s| *s > 0. && s.is_finite())
                && let Ok((trial, err)) = errors(model)
                && err.1 < worst.1
            {
                r = trial;
                worst = err;
                improved = true;
                break;
            }
            damping *= 0.5;
        }
        if !improved {
            model.volatilities = old;
            break;
        }
        inv = inverse_price_jacobian(helpers, model, true)?;
    }
    // A wing quote can move by more than a relative ulp with one
    // representable step in volatility.
    if worst.1 > 1e-10 {
        return Err(DatedGsrError::NoConvergence { step: worst.0 });
    }
    // Require a locally identified lag fit. A small relative
    // premium perturbation must not erase the entire volatility.
    for (i, &sigma) in model.volatilities.iter().enumerate() {
        let amplification = helpers.iter().enumerate().fold(0., |sum, (j, h)| {
            sum + inv[(i, j)].abs() * (h.market_value / h.annuity)
        });
        if !amplification.is_finite() || amplification * f64::EPSILON.sqrt() >= sigma {
            return Err(DatedGsrError::NoConvergence { step: i });
        }
    }
    Ok(inv)
}

struct GsrFit<T: Real> {
    model: DatedGsrModel<T>,
    rows: Vec<GsrFitRow<T>>,
    inverse: DMatrix<f64>,
}

/// Generic AD-capable (`f64`, `Dual<N>`, `Dual2<N>`) iterative step-volatility calibration of
/// [`DatedGsrModel<T>`] matching a sequence of European swaptions (`Gsr::calibrateVolatilitiesIterative`).
///
/// By default the first `helpers.len() - 1` expiries are the step dates.
/// A delayed payment whose fixing lies beyond its expiry bucket can
/// couple multiple volatilities. Those quotes are fitted jointly.
pub fn calibrate_dated_gsr_volatilities_ad<T: Real>(
    reference_date: Date,
    model_clock: DayCounter,
    helpers: &[GsrSwaptionHelper<T>],
    step_dates: Option<&[Date]>,
    reversions: &[T],
    forward_measure_time: Option<f64>,
    objective: HwFitObjective,
) -> Result<(DatedGsrModel<T>, Vec<GsrFitRow<T>>), DatedGsrError> {
    let fit = fit_gsr(
        reference_date,
        model_clock,
        helpers,
        step_dates,
        reversions,
        forward_measure_time,
        objective,
    )?;
    Ok((fit.model, fit.rows))
}

fn fit_gsr<T: Real>(
    reference_date: Date,
    model_clock: DayCounter,
    helpers: &[GsrSwaptionHelper<T>],
    step_dates: Option<&[Date]>,
    reversions: &[T],
    forward_measure_time: Option<f64>,
    objective: HwFitObjective,
) -> Result<GsrFit<T>, DatedGsrError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_count = helpers.len();
        if k_count == 0 {
            return Err(DatedGsrError::InvalidHelper);
        }
        for helper in helpers {
            helper.check_clock(reference_date, &model_clock)?;
        }
        for w in helpers.windows(2) {
            if w[0].expiry >= w[1].expiry || w[0].model_expiry >= w[1].model_expiry {
                return Err(DatedGsrError::InvalidHelper);
            }
        }
        let owned_steps: Vec<Date>;
        let steps: &[Date] = match step_dates {
            Some(s) => {
                if s.len() + 1 != k_count {
                    return Err(DatedGsrError::InvalidParameters);
                }
                s
            }
            None => {
                owned_steps = helpers[..k_count - 1].iter().map(|h| h.expiry).collect();
                &owned_steps
            }
        };
        if reversions.iter().any(|r| !r.all_lanes_finite()) {
            return Err(DatedGsrError::InvalidParameters);
        }
        let max_end_time = helpers
            .iter()
            .map(|h| model_clock.year_fraction(reference_date, h.end, None, None))
            .fold(0.0_f64, f64::max);
        let t_star = forward_measure_time.unwrap_or_else(|| (max_end_time + 1.0).max(60.0));
        let quotes: Vec<_> = helpers
            .iter()
            .map(GsrSwaptionHelper::snapshot::<f64>)
            .collect();
        let mut primal = DatedGsrModel::new(
            reference_date,
            model_clock.clone(),
            steps.to_vec(),
            vec![0.01; k_count],
            reversions.iter().map(|r| r.val()).collect(),
            t_star,
        )?;
        for (i, h) in helpers.iter().enumerate() {
            let (lo, hi) = primal.piece_bounds(i);
            if h.model_expiry <= lo || h.model_expiry > hi {
                return Err(DatedGsrError::InvalidParameters);
            }
        }
        let inverse = solve_volatilities(&quotes, &mut primal)?;
        let mut model = DatedGsrModel::new(
            reference_date,
            model_clock,
            steps.to_vec(),
            primal
                .volatilities
                .iter()
                .copied()
                .map(T::from_f64)
                .collect(),
            reversions.to_vec(),
            t_star,
        )?;
        // The inverse price Jacobian is fixed. Each centered correction
        // recovers one further derivative order at the same primal fit.
        for _ in 0..T::derivative_order() {
            let mut residuals = Vec::with_capacity(k_count);
            for h in helpers {
                let r = h.model_value(&model)? - h.market_value;
                residuals.push((r - r.val()) / h.annuity.val());
            }
            for (i, sigma) in model.volatilities.iter_mut().enumerate() {
                for (j, &r) in residuals.iter().enumerate() {
                    let w = inverse[(i, j)];
                    if w != 0. {
                        *sigma -= r * w;
                    }
                }
                checked_rate(*sigma)?;
            }
        }

        let mut rows = Vec::with_capacity(k_count);
        for (i, h) in helpers.iter().enumerate() {
            let mv = h.model_value(&model)?;
            let iv = h.implied_volatility(mv)?;
            let res = checked_rate(match objective {
                HwFitObjective::AbsolutePrice => mv - h.market_value,
                HwFitObjective::RelativePrice => (mv - h.market_value) / h.market_value,
                HwFitObjective::ImpliedVolatility => iv - h.volatility,
            })?;
            rows.push(GsrFitRow {
                expiry: h.expiry,
                step_volatility: model.volatilities[i],
                market_value: h.market_value,
                model_value: mv,
                model_implied_vol: iv,
                residual: res,
            });
        }

        Ok(GsrFit {
            model,
            rows,
            inverse,
        })
    })
}

/// Iterative step-volatility calibration of [`DatedGsrModel<f64>`] matching European swaptions
/// (`GsrSwaptionHelper<f64>`), returning exact quote-sensitivity Jacobian `quote_risk` and
/// `Dual` seed-lifting support.
pub fn calibrate_dated_gsr_volatilities(
    reference_date: Date,
    model_clock: DayCounter,
    helpers: &[GsrSwaptionHelper<f64>],
    step_dates: Option<&[Date]>,
    reversions: &[f64],
    forward_measure_time: Option<f64>,
    objective: HwFitObjective,
) -> Result<DatedGsrCalibrationResult, DatedGsrError> {
    let k_count = helpers.len();
    let GsrFit {
        model,
        rows,
        inverse,
    } = fit_gsr(
        reference_date,
        model_clock,
        helpers,
        step_dates,
        reversions,
        forward_measure_time,
        objective,
    )?;
    let mut quote_risk = vec![vec![0.; k_count]; k_count];
    for (j, h) in helpers.iter().enumerate() {
        let q = h.lift_with_vol(Dual::<1>::variable(h.volatility, 0))?;
        let vega = q.market_value.d[0] / h.annuity;
        for i in 0..k_count {
            quote_risk[i][j] = checked_rate(inverse[(i, j)] * vega)?;
        }
    }
    let sum_squared_error = rows.iter().map(|r| r.residual * r.residual).sum::<f64>();
    if !sum_squared_error.is_finite() {
        return Err(DatedGsrError::Numerical);
    }

    Ok(DatedGsrCalibrationResult {
        model,
        rows,
        sum_squared_error,
        quote_risk,
    })
}
