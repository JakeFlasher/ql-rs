//! Piecewise-parameter 1-factor Gaussian short-rate (`Gsr`) model (Andersen–Piterbarg / Caspers)
//! under the $T^*$-forward measure, with exact analytical process integrals, affine zero-bond
//! reconstruction, and AD-capable iterative step-volatility swaption calibration.

use crate::g2::decay_ratio;
use crate::{
    DatedSwapIndexMarket, HwFitObjective, HwHelperConvention, HwHelperQuote, SwapIndexError,
};
use nalgebra::DMatrix;
use ql_ad::{Dual, Dual2, Real, try_ift_lift_1d};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, RateIndexError, SwapValuationDates, YieldTermStructure,
    forecast_log_growth,
};
use ql_instruments::{
    DatedIborError, DatedIborSwap, DatedIborSwapTerms, IndexMarket, OvernightCoupon,
    OvernightCouponError, SwapPayment, SwapType,
};
use ql_math::brent_solve;
use ql_models::hull_white::forward_bond_option::{CashSum, price_gaussian_coupon_bond_option_core};
use ql_models::{HullWhite1F, HwBondCashflow, HwBondOptionError};
use ql_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, ScheduleBuilder, TimeError,
};
use ql_vol::{OptionletError, OptionletModel, implied_black_vol, implied_normal_vol};
use std::sync::Arc;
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
        let y_t = self.state_variance(t);
        if y_t.val() <= 0.0 {
            return T::zero();
        }
        z * y_t.sqrt() - self.g_factor(t, self.forward_measure_time) * y_t
    }

    /// Conditional $(\rho, \text{sd})$ of standardized state $z_{\text{to}} \mid z_{\text{from}}$
    /// under $\mathbb{Q}^{T^*}$ for $0 \le \text{from} < \text{to}$:
    /// $z_{\text{to}} \mid z_{\text{from}} \sim \mathcal{N}(\rho z_{\text{from}}, \text{sd}^2)$.
    pub fn standardized_transition(&self, from: f64, to: f64) -> Option<(T, T)> {
        if to <= from {
            return None;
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
        if big_t <= t {
            return T::one();
        }
        if t <= 0.0 && x_t.val() == 0.0 && !x_t.has_nonzero_derivative_lanes() {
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
        if big_t <= t {
            return T::one();
        }
        if t <= 0.0 {
            return p0_big_t / p0_t;
        }
        let y_t = self.state_variance(t);
        if y_t.val() <= 0.0 {
            return p0_big_t / p0_t;
        }
        let g = self.g_factor(t, big_t);
        let g_star = self.g_factor(t, self.forward_measure_time);
        (p0_big_t / p0_t) * (-g * y_t.sqrt() * z + g * (g_star - g * 0.5) * y_t).exp()
    }

    /// $T^*$-forward numeraire $N(t, z) = P(t, T^*; z)$ at time $t \in [0, T^*]$.
    #[inline]
    pub fn numeraire(&self, p0_t: T, p0_t_star: T, t: f64, z: T) -> T {
        if t <= 0.0 {
            return p0_t_star;
        }
        self.zerobond_standardized(p0_t, p0_t_star, t, self.forward_measure_time, z)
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
            Ok(self.zerobond_standardized(p0_t, p0_big_t, t, big_t, z))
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
        let zb = self.zerobond_standardized(p0_t, p0_big_t, t, big_t, T::from_f64(z_val));
        if big_t <= t || t <= 0.0 {
            return Ok((zb, T::zero(), 0.0));
        }
        let y_t = self.state_variance(t);
        if y_t.val() <= 0.0 {
            return Ok((zb, T::zero(), 0.0));
        }
        let k = -self.g_factor(t, big_t) * y_t.sqrt();
        let d1 = k * zb;
        let d2 = k.val() * k.val() * zb.val();
        Ok((zb, d1, d2))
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
            self.ibor_forward_rate_inner(index, market, fixing_date, obs_date, z)
        })
    }

    fn ibor_forward_rate_inner<F: YieldTermStructure<T> + ?Sized>(
        &self,
        index: &ql_curves::RateIndex,
        market: &IndexMarket<'_, F>,
        fixing_date: Date,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        if let Some(hist) =
            index.historical_fixing(fixing_date, market.as_of, market.policy, market.history)?
        {
            return Ok(T::from_f64(hist));
        }
        let value_date = index.value_date(fixing_date)?;
        let end_date = index.maturity_date(value_date)?;
        let tau = index
            .day_counter()
            .year_fraction(value_date, end_date, None, None);
        if !tau.is_finite() || tau <= 0.0 {
            return Err(DatedGsrError::InvalidHelper);
        }
        let log_g = forecast_log_growth(value_date, end_date, market.forward, market.curve_clock)?;
        let t = self.time_from_reference(obs_date)?;
        if t <= 0.0 {
            return Ok(log_g.exp_m1() / tau);
        }
        let y_t = self.state_variance(t);
        if y_t.val() <= 0.0 {
            return Ok(log_g.exp_m1() / tau);
        }
        let tv = self.time_from_reference(value_date)?;
        let te = self.time_from_reference(end_date)?;
        let gv = self.g_factor(t, tv);
        let ge = self.g_factor(t, te);
        let g_star = self.g_factor(t, self.forward_measure_time);
        // P(t, value; z) / P(t, end; z) = (P(0,value)/P(0,end)) * exp((ge - gv)*sqrt(y)*z + ((gv - ge)*g_star + 0.5*(ge^2 - gv^2))*y)
        let dg = ge - gv;
        let exponent =
            log_g + dg * y_t.sqrt() * z + (-dg * g_star + (ge * ge - gv * gv) * 0.5) * y_t;
        Ok(exponent.exp_m1() / tau)
    }

    /// Conditional compounded overnight coupon rate at `obs_date` and standardized state `z`,
    /// matching QuantLib `Gaussian1dModel::compoundedRate`.
    pub fn overnight_compounded_rate<F: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &OvernightCoupon,
        market: &IndexMarket<'_, F>,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.overnight_compounded_rate_inner(coupon, market, obs_date, z)
        })
    }

    fn overnight_compounded_rate_inner<F: YieldTermStructure<T> + ?Sized>(
        &self,
        coupon: &OvernightCoupon,
        market: &IndexMarket<'_, F>,
        obs_date: Date,
        z: T,
    ) -> Result<T, DatedGsrError> {
        let resets = coupon.resets();
        let Some(first) = resets.first() else {
            return Err(DatedGsrError::InvalidHelper);
        };
        let last = resets.last().unwrap();
        if last.observation.fixing_date < market.as_of {
            let (plain, _) = coupon.value_with_status(market, 1.0, T::one(), T::zero())?;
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
            return Err(DatedGsrError::InvalidHelper);
        }
        let disc = CashflowDiscount::new(market.forward, market.curve_clock, self.reference_date)?;
        let t = self.time_from_reference(obs_date)?;
        let compounding = if rate_start < obs_date {
            disc.at(rate_start)? / disc.at(obs_date)?
        } else {
            let ts = self.time_from_reference(rate_start)?;
            self.zerobond_standardized(disc.at(obs_date)?, disc.at(rate_start)?, t, ts, z)
        };
        let te = self.time_from_reference(rate_end)?;
        let zb_end = self.zerobond_standardized(disc.at(obs_date)?, disc.at(rate_end)?, t, te, z);
        Ok((compounding / zb_end - T::one()) / tau)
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
            self.cms_swap_annuity_inner(swap_market, fixing_date, tenor, obs_date, z)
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
            self.cms_swap_rate_inner(swap_market, fixing_date, tenor, obs_date, z)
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
        let disc_f = CashflowDiscount::new(
            swap_market.ibor.forward,
            swap_market.ibor.curve_clock,
            self.reference_date,
        )?;
        let p0_obs_d = disc_d.at(obs_date)?;
        let p0_obs_f = disc_f.at(obs_date)?;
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
            let s = c.fixing_value_date();
            let e = c.fixing_end_date();
            let pay = c.payment_date();
            let ts = self.time_from_reference(s)?;
            let te = self.time_from_reference(e)?;
            let tp = self.time_from_reference(pay)?;
            let zb_s = self.zerobond_standardized(p0_obs_f, disc_f.at(s)?, t_obs, ts, z);
            let zb_e = self.zerobond_standardized(p0_obs_f, disc_f.at(e)?, t_obs, te, z);
            let zb_p = self.zerobond_standardized(p0_obs_d, disc_d.at(pay)?, t_obs, tp, z);
            // Match QuantLib Gaussian1dModel::swapRate: (P_f(s)/P_f(e) - 1) * (accrual / index_tau) * P_d(pay)
            let tau_idx = c.index().day_counter().year_fraction(s, e, None, None);
            let scale = if (c.accrual_fraction() - tau_idx).abs() <= 1e-15 {
                1.0
            } else {
                c.accrual_fraction() / tau_idx
            };
            float_leg += (zb_s / zb_e - T::one()) * zb_p * scale;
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
        let sd = if expiry == 0. {
            T::zero()
        } else {
            let y_e = self.state_variance(expiry);
            if y_e.val() == 0. && y_e.has_nonzero_derivative_lanes() {
                // e.g. sigma == 0 with nonzero derivative seed
                let mut lin = T::zero();
                for (i, &s) in self.volatilities.iter().enumerate() {
                    let (lo, hi) = self.piece_bounds(i);
                    let a = lo;
                    let b = expiry.min(hi);
                    if b > a && s.has_nonzero_derivative_lanes() {
                        let dt = b - a;
                        let k = self.reversion_piece(i);
                        let w = self.mean_reversion_decay(b, expiry)
                            * (decay_ratio(k * (2.0 * dt)) * dt).sqrt();
                        lin += s * w;
                    }
                }
                lin
            } else {
                y_e.sqrt()
            }
        };
        let delay = self.mean_reversion_decay(expiry, start);
        price_gaussian_coupon_bond_option_core(
            start,
            start_discount,
            cashflows,
            strike,
            is_call,
            |payment_time| sd * delay * self.g_factor(start, payment_time),
        )
    }
}

type GeneralSwaptionTerm<T> = (T, Option<(f64, f64)>, f64);

/// European swaption calibration helper for [`DatedGsrModel`], supporting single-curve and
/// multi-curve (OIS discounting + IBOR forwarding) setups, arbitrary notionals, and ATM or
/// explicit strikes (including calibrating baskets generated by `BasketGeneratingEngine`).
#[derive(Clone, Debug)]
pub struct GsrSwaptionHelper<T: Real = f64> {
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
    general_terms: Vec<GeneralSwaptionTerm<T>>, // (pv_at_0, Some((t_val, t_end)) for floating ratio, t_pay)
    quote_model: OptionletModel<T>,
    volatility: T,
    market_value: T,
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
        let cal = c.index.fixing_calendar();
        let bdc = c.index.business_day_convention();
        let expiry = cal.try_advance(origin, q.expiry, bdc, false)?;
        let start = c
            .index
            .value_date(cal.try_adjust(expiry, BusinessDayConvention::Following)?)?;
        let end = cal.try_advance(start, q.tenor, bdc, false)?;
        if expiry <= origin || start < expiry || end <= start {
            return Err(DatedGsrError::InvalidHelper);
        }
        let schedule = |tenor| {
            ScheduleBuilder::new(start, end, tenor, Arc::new(cal.clone()))
                .rule(DateGenerationRule::Forward)
                .convention(bdc)
                .termination_convention(bdc)
                .end_of_month(false)
                .try_build()
        };
        let pay = SwapPayment {
            calendar: cal,
            convention: bdc,
            lag_business_days: 0,
        };
        let swap = DatedIborSwap::from_schedules(
            &schedule(c.fixed_tenor)?,
            &schedule(c.index.tenor())?,
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 1.0,
                index: c.index.clone(),
                fixed_tenor: c.fixed_tenor,
                float_tenor: c.index.tenor(),
                fixed_clock: c.fixed_clock.clone(),
                float_clock: c.float_clock.clone(),
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: Default::default(),
            },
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
        let market_value =
            quote_model.unit_price(forward, strike, quote_time, volatility, payer)? * annuity;
        if !market_value.all_lanes_finite() || market_value.val() <= 0. {
            return Err(DatedGsrError::InvalidHelper);
        }

        let disc_d = CashflowDiscount::new(discount_curve, discount_clock, origin)?;
        let disc_f = CashflowDiscount::new(forward_curve, forward_clock, origin)?;
        let start_discount = disc_d.at(start)?;

        // Check whether the floating leg telescopes identically to `start - end` on a single curve.
        let mut telescopes = floating[0].fixing_value_date() == start
            && fixed.last().is_some_and(|p| p.payment_date == end);
        let mut cursor = start;
        for f in floating {
            if !telescopes {
                break;
            }
            let s = f.fixing_value_date();
            let e = f.fixing_end_date();
            let tau_idx = f.index().day_counter().year_fraction(s, e, None, None);
            let same_curve = (disc_f.at(s)?.val() - disc_d.at(s)?.val()).abs() <= 1e-15
                && (disc_f.at(e)?.val() - disc_d.at(e)?.val()).abs() <= 1e-15
                && !disc_f.at(s)?.has_nonzero_derivative_lanes()
                && !disc_f.at(e)?.has_nonzero_derivative_lanes()
                && !disc_d.at(s)?.has_nonzero_derivative_lanes()
                && !disc_d.at(e)?.has_nonzero_derivative_lanes();
            // Even with AD curve derivatives, single-curve identity holds if ratios match in all lanes.
            let ds_f = disc_f.at(s)?;
            let de_f = disc_f.at(e)?;
            let ds_d = disc_d.at(s)?;
            let de_d = disc_d.at(e)?;
            let ratio_diff = ds_f * de_d - ds_d * de_f;
            let curve_identical = same_curve
                || (ratio_diff.val().abs() <= 1e-15 && !ratio_diff.has_nonzero_derivative_lanes());
            if s != cursor
                || e != f.payment_date()
                || f.fixing_date() < expiry
                || (f.accrual_fraction() - tau_idx).abs() > 1e-15
                || !curve_identical
            {
                telescopes = false;
            }
            cursor = e;
        }
        if cursor != end {
            telescopes = false;
        }

        let bond_flows = if telescopes {
            let mut flows = Vec::with_capacity(fixed.len());
            let last_idx = fixed.len() - 1;
            let mut valid_pos = true;
            for (i, f) in fixed.iter().enumerate() {
                let amt = strike.mul_add(
                    T::from_f64(f.fraction),
                    if i == last_idx { T::one() } else { T::zero() },
                );
                if !amt.all_lanes_finite() || amt.val() < 0. {
                    valid_pos = false;
                    break;
                }
                flows.push(HwBondCashflow {
                    payment_time: mtime(f.payment_date)?,
                    discount: disc_d.at(f.payment_date)?,
                    amount: amt,
                });
            }
            valid_pos.then_some(flows)
        } else {
            None
        };

        let mut general_terms = Vec::with_capacity(fixed.len() + 2 * floating.len());
        for f in fixed {
            let tp = mtime(f.payment_date)?;
            let pv = -notional * strike * f.fraction * disc_d.at(f.payment_date)?;
            general_terms.push((pv, None, tp));
        }
        for c in floating {
            let s = c.fixing_value_date();
            let e = c.fixing_end_date();
            let p = c.payment_date();
            let ts = mtime(s)?;
            let te = mtime(e)?;
            let tp = mtime(p)?;
            let tau_idx = c.index().day_counter().year_fraction(s, e, None, None);
            if !tau_idx.is_finite() || tau_idx <= 0. {
                return Err(DatedGsrError::InvalidHelper);
            }
            let scale = notional * (c.accrual_fraction() / tau_idx);
            let dp = disc_d.at(p)?;
            let ratio_f = disc_f.at(s)? / disc_f.at(e)?;
            if p == e {
                // (P_f(t_e, s)/P_f(t_e, e) - 1) * P_d(t_e, e):
                // First piece has g_load = G(t_e, s) and g2_shift = G(t_e, s)^2 when p == e!
                general_terms.push((scale * ratio_f * dp, None, ts));
                general_terms.push((-scale * dp, None, te));
            } else {
                general_terms.push((scale * ratio_f * dp, Some((ts, te)), tp));
                general_terms.push((-scale * dp, None, tp));
            }
        }

        Ok(Self {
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
            if !volatility.all_lanes_finite() || volatility.val() <= 0. {
                return Err(DatedGsrError::InvalidHelper);
            }
            let market_value = self.quote_model.unit_price(
                self.forward,
                self.strike,
                self.quote_time,
                volatility,
                self.payer,
            )? * self.annuity;
            if !market_value.all_lanes_finite() || market_value.val() <= 0. {
                return Err(DatedGsrError::InvalidHelper);
            }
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
            let quote_model = match self.quote_model {
                OptionletModel::Normal => OptionletModel::Normal,
                OptionletModel::ShiftedLognormal { shift } => OptionletModel::ShiftedLognormal {
                    shift: U::from_f64(shift.val()),
                },
            };
            let forward = U::from_f64(self.forward.val());
            let strike = U::from_f64(self.strike.val());
            let notional = U::from_f64(self.notional.val());
            let annuity = U::from_f64(self.annuity.val());
            let market_value = quote_model.unit_price(
                forward,
                strike,
                self.quote_time,
                vol_override,
                self.payer,
            )? * annuity;
            Ok(GsrSwaptionHelper {
                expiry: self.expiry,
                start: self.start,
                end: self.end,
                model_expiry: self.model_expiry,
                model_start: self.model_start,
                quote_time: self.quote_time,
                notional,
                annuity,
                forward,
                strike,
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
                general_terms: self
                    .general_terms
                    .iter()
                    .map(|&(pv, pair, tp)| (U::from_f64(pv.val()), pair, tp))
                    .collect(),
                quote_model,
                volatility: vol_override,
                market_value,
            })
        })
    }

    /// European swaption PV under `model`. Uses exact Jamshidian bond-option decomposition when
    /// single-curve telescoping holds, and exact expiry-measure exponential root/grid integration
    /// for multi-curve or non-telescoping swaps.
    pub fn model_value(&self, model: &DatedGsrModel<T>) -> Result<T, DatedGsrError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if let Some(flows) = &self.bond_flows {
                let unit = model.forward_coupon_bond_option(
                    self.model_expiry,
                    self.model_start,
                    self.start_discount,
                    flows,
                    T::one(),
                    !self.payer,
                )?;
                return Ok(unit * self.notional);
            }
            self.model_value_general(model)
        })
    }

    fn model_value_general(&self, model: &DatedGsrModel<T>) -> Result<T, DatedGsrError> {
        let te = self.model_expiry;
        let y_e = model.state_variance(te);
        let sign = if self.payer { 1.0 } else { -1.0 };
        let sd = if y_e.val() <= 0.0 {
            T::zero()
        } else {
            y_e.sqrt()
        };

        // Under the expiry-forward measure Q^{te}:
        // Each term has present-value factor `pv_signed = sign * pv * exp(0.5 * (g_load^2 - g2_shift) * y_e)`
        // (for pure bond terms `g2_shift == g_load^2`, so that factor is `sign * pv`!)
        // and state loading `alpha = g_load * sd`, so at state `z ~ N(0, 1)`:
        //   term(z) = w * exp(-alpha * z - 0.5 * alpha^2),  where E[term(z)] = w.
        #[derive(Clone, Copy)]
        struct ExpPiece<U: Real> {
            w: U,
            alpha: U,
        }
        let mut pieces = Vec::with_capacity(self.general_terms.len());
        let mut net = CashSum::new(T::zero());
        for &(pv, ratio_times, tp) in &self.general_terms {
            let gp = model.g_factor(te, tp);
            let (g_load, convexity) = if let Some((ts, t_end)) = ratio_times {
                let gs = model.g_factor(te, ts);
                let ge = model.g_factor(te, t_end);
                let gl = gs - ge + gp;
                let g2 = gs * gs - ge * ge + gp * gp;
                (gl, (gl * gl - g2) * y_e * 0.5)
            } else {
                (gp, T::zero())
            };
            let w = pv * sign * convexity.exp();
            let alpha = g_load * sd;
            net.add(w);
            pieces.push(ExpPiece { w, alpha });
        }
        let diff = net.value();
        if sd.val() <= 0.0 || pieces.iter().all(|p| p.alpha.val() == 0.0) {
            if diff.val() == 0.0 && diff.has_nonzero_derivative_lanes() {
                return Err(DatedGsrError::UndefinedRisk);
            }
            return Ok(diff.max_val(T::zero()));
        }

        // Shift by g_0 = G(te, model_start) * sd so the leading start-date term is O(1) in z:
        // V(z) has the same zero set as U(z) = exp(+alpha_0 * z + 0.5 * alpha_0^2) * V(z).
        let alpha0 = model.g_factor(te, self.model_start) * sd;
        let eval_u_raw = |z: f64| -> (f64, f64) {
            let mut val = 0.0;
            let mut der = 0.0;
            for p in &pieces {
                let da = p.alpha.val() - alpha0.val();
                let arg = -da * z - 0.5 * (p.alpha.val().powi(2) - alpha0.val().powi(2));
                let e = arg.exp();
                let term = p.w.val() * e;
                val += term;
                der -= term * da;
            }
            (val, der)
        };

        // Sample coarse grid on [-8, 8] to detect crossings (coalescing exact `v == 0.0` knots
        // by tracking the last nonzero `(anchor_z, anchor_v)`), then adaptively widen
        // non-overflowing wing bounds (#3072 parity) for deep ITM/OTM strikes.
        let mut crossings = Vec::new();
        let n_scan = 48;
        let mut anchor: Option<(f64, f64)> = None;
        let mut pending_zero: Option<f64> = None;
        for k in 0..=n_scan {
            let z = -8.0 + 16.0 * (k as f64) / (n_scan as f64);
            let (v, _) = eval_u_raw(z);
            if !v.is_finite() {
                anchor = None;
                pending_zero = None;
                continue;
            }
            if v == 0.0 {
                if pending_zero.is_none() {
                    pending_zero = Some(z);
                }
                continue;
            }
            if let Some((az, av)) = anchor {
                if (av < 0.0 && v > 0.0) || (av > 0.0 && v < 0.0) {
                    crossings.push((az, z, av, v));
                }
            } else if let Some(z0) = pending_zero {
                crossings.push((z0, z, 0.0, v));
            }
            anchor = Some((z, v));
            pending_zero = None;
        }
        if let (Some((az, av)), Some(z0)) = (anchor, pending_zero) {
            crossings.push((az, z0, av, 0.0));
        }

        if crossings.is_empty()
            && let Ok((lo_w, hi_w)) =
                crate::gaussian1d_capfloor::bracket_r_star(|z| eval_u_raw(z).0, -8.0, 8.0)
        {
            let (flo, _) = eval_u_raw(lo_w);
            let (fhi, _) = eval_u_raw(hi_w);
            if flo.is_finite() && fhi.is_finite() && flo * fhi <= 0.0 && flo != fhi {
                crossings.push((lo_w, hi_w, flo, fhi));
            }
        }

        if crossings.len() == 1 {
            let (a, b, fa, fb) = crossings[0];
            // If fb > fa, U(z) > 0 for z > root (integrate [root, +inf));
            // if fb < fa, U(z) > 0 for z < root (integrate (-inf, root]).
            let upper_tail = fb > fa;
            let root = brent_solve(|z| eval_u_raw(z).0, a, b, 1e-14, 400)
                .map_err(|_| DatedGsrError::Numerical)?;
            let z_star = if root.abs() > 38.0 {
                T::from_f64(root)
            } else {
                let mut slope = T::zero();
                let mut curv = 0.0;
                for p in &pieces {
                    let da = p.alpha - alpha0;
                    let arg = -da * root - (p.alpha * p.alpha - alpha0 * alpha0) * 0.5;
                    let term = p.w * arg.exp();
                    slope -= term * da;
                    curv += term.val() * da.val().powi(2);
                }
                try_ift_lift_1d(
                    root,
                    |z| {
                        pieces.iter().fold(T::zero(), |acc, p| {
                            let da = p.alpha - alpha0;
                            let arg = -da * z - (p.alpha * p.alpha - alpha0 * alpha0) * 0.5;
                            acc + p.w * arg.exp()
                        })
                    },
                    slope,
                    curv,
                )
                .map_err(|_| DatedGsrError::Numerical)?
            };

            // Exact Gaussian expectation of \sum_p w_p exp(-alpha_p z - 0.5 alpha_p^2):
            // Over [z*, +inf): \sum_p w_p * \Phi(-z* - alpha_p)
            // Over (-inf, z*]: \sum_p w_p * \Phi(z* + alpha_p)
            let total = pieces.iter().fold(T::zero(), |acc, p| {
                let arg = if upper_tail {
                    -z_star - p.alpha
                } else {
                    z_star + p.alpha
                };
                acc + p.w * arg.norm_cdf()
            });
            if !total.all_lanes_finite() {
                return Err(DatedGsrError::Numerical);
            }
            return Ok(total.max_val(T::zero()));
        }

        if crossings.is_empty() {
            let (v0, _) = eval_u_raw(0.0);
            return Ok(if v0 > 0.0 {
                diff.max_val(T::zero())
            } else {
                T::zero()
            });
        }

        // Rare multi-crossing fallback: high-resolution piecewise-linear Gaussian grid expectation.
        let grid = crate::HwSwaptionGrid {
            points: 513,
            std_devs: 9.0,
        };
        let step = 2.0 * grid.std_devs / (grid.points - 1) as f64;
        let mut vals = Vec::with_capacity(grid.points);
        for i in 0..grid.points {
            let z = step.mul_add(i as f64, -grid.std_devs);
            let v = pieces.iter().fold(T::zero(), |acc, p| {
                acc + p.w * (-p.alpha * z - p.alpha * p.alpha * 0.5).exp()
            });
            vals.push(v.max_val(T::zero()));
        }
        let price = crate::dated_hw_swaption::expectation(&vals, grid, step, T::zero(), T::one());
        price
            .all_lanes_finite()
            .then_some(price)
            .ok_or(DatedGsrError::Numerical)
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
                OptionletModel::ShiftedLognormal { shift } => implied_black_vol(
                    self.forward + shift,
                    self.strike + shift,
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

    fn to_primal(&self) -> GsrSwaptionHelper<f64> {
        GsrSwaptionHelper::<f64> {
            expiry: self.expiry,
            start: self.start,
            end: self.end,
            model_expiry: self.model_expiry,
            model_start: self.model_start,
            quote_time: self.quote_time,
            notional: self.notional.val(),
            annuity: self.annuity.val(),
            forward: self.forward.val(),
            strike: self.strike.val(),
            payer: self.payer,
            start_discount: self.start_discount.val(),
            bond_flows: self.bond_flows.as_ref().map(|v| {
                v.iter()
                    .map(|f| HwBondCashflow {
                        payment_time: f.payment_time,
                        discount: f.discount.val(),
                        amount: f.amount.val(),
                    })
                    .collect()
            }),
            general_terms: self
                .general_terms
                .iter()
                .map(|&(pv, pair, tp)| (pv.val(), pair, tp))
                .collect(),
            quote_model: match self.quote_model {
                OptionletModel::Normal => OptionletModel::Normal,
                OptionletModel::ShiftedLognormal { shift } => {
                    OptionletModel::ShiftedLognormal { shift: shift.val() }
                }
            },
            volatility: self.volatility.val(),
            market_value: self.market_value.val(),
        }
    }
}

impl From<&crate::HwCalibrationHelper> for GsrSwaptionHelper<f64> {
    fn from(h: &crate::HwCalibrationHelper) -> Self {
        Self {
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
            general_terms: Vec::new(),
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
    /// with respect to each helper's annual volatility quote (lower-triangular for iterative bootstrap).
    pub quote_risk: Vec<Vec<f64>>,
}

impl DatedGsrCalibrationResult {
    /// Lift the calibrated `DatedGsrModel<f64>` into `DatedGsrModel<Dual<N>>` along `seeds`
    /// in annual market volatility quote space.
    pub fn with_quote_seeds<const N: usize>(
        &self,
        seeds: &[[f64; N]],
    ) -> Result<DatedGsrModel<Dual<N>>, DatedGsrError> {
        if seeds.len() != self.rows.len() || seeds.iter().flatten().any(|v| !v.is_finite()) {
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

/// Lift primal step volatilities and reversions into `DatedGsrModel<S>`, optionally replacing
/// one step volatility index with a seeded AD variable.
#[allow(clippy::too_many_arguments)]
fn build_gsr_with_seeded_vol<S: Real>(
    reference_date: Date,
    model_clock: &DayCounter,
    step_dates: &[Date],
    vols_f64: &[f64],
    reversions_f64: &[f64],
    forward_measure_time: f64,
    seeded_idx: Option<(usize, S)>,
) -> Result<DatedGsrModel<S>, DatedGsrError> {
    let mut vols: Vec<S> = vols_f64.iter().map(|&v| S::from_f64(v)).collect();
    if let Some((idx, seeded)) = seeded_idx {
        vols[idx] = seeded;
    }
    let revs: Vec<S> = reversions_f64.iter().map(|&k| S::from_f64(k)).collect();
    DatedGsrModel::new(
        reference_date,
        model_clock.clone(),
        step_dates.to_vec(),
        vols,
        revs,
        forward_measure_time,
    )
}

/// Solve for positive step volatility $\sigma_i > 0$ on piece $i$ holding $\sigma_0, \dots, \sigma_{i-1}$ fixed.
#[allow(clippy::too_many_arguments)]
fn solve_step_sigma_primal(
    step_idx: usize,
    helper: &GsrSwaptionHelper<f64>,
    reference_date: Date,
    model_clock: &DayCounter,
    step_dates: &[Date],
    reversions: &[f64],
    forward_measure_time: f64,
    prior_vols: &[f64],
    objective: HwFitObjective,
) -> Result<f64, DatedGsrError> {
    let n_vols = step_dates.len() + 1;
    let eval_at = |sigma_i: f64| -> Result<f64, DatedGsrError> {
        let mut vols = vec![0.01; n_vols];
        for (j, &v) in prior_vols.iter().enumerate() {
            vols[j] = v;
        }
        vols[step_idx] = sigma_i.max(0.0);
        // Volatilities beyond helper expiry do not affect `model_value`, set to sigma_i for continuity.
        for v in &mut vols[step_idx + 1..] {
            *v = sigma_i.max(0.0);
        }
        let m = DatedGsrModel::new(
            reference_date,
            model_clock.clone(),
            step_dates.to_vec(),
            vols,
            reversions.to_vec(),
            forward_measure_time,
        )?;
        Ok(helper.model_value(&m)? - helper.market_value())
    };

    let f_zero = eval_at(0.0)?;
    if f_zero >= 0.0 {
        // Check if within roundoff of zero, otherwise prior variance already exceeds target price!
        if f_zero <= 1e-14 * helper.market_value().max(1.0) {
            return Ok(1e-12);
        }
        return Err(DatedGsrError::CalendarArbitrage { step: step_idx });
    }

    let mut hi = prior_vols.last().copied().unwrap_or(0.01).max(1e-3);
    let mut f_hi = eval_at(hi)?;
    let mut tries = 0;
    while f_hi < 0.0 && tries < 40 {
        hi *= 2.0;
        f_hi = eval_at(hi)?;
        tries += 1;
    }
    if !f_hi.is_finite() || f_hi < 0.0 {
        return Err(DatedGsrError::NoConvergence { step: step_idx });
    }

    let lo = 0.0;
    let mut root = brent_solve(|s| eval_at(s).unwrap_or(f64::NAN), lo, hi, 1e-14, 200)
        .map_err(|_| DatedGsrError::NoConvergence { step: step_idx })?;

    // Polish by 2 exact AD Newton steps on the requested objective (price or implied vol).
    for _ in 0..2 {
        let mut base_vols: Vec<f64> = prior_vols.iter().take(step_idx).copied().collect();
        base_vols.resize(n_vols, root);
        let m = build_gsr_with_seeded_vol(
            reference_date,
            model_clock,
            step_dates,
            &base_vols,
            reversions,
            forward_measure_time,
            Some((step_idx, Dual::<1>::variable(root, 0))),
        )?;
        let h_dual = helper.lift_with_vol(Dual::<1>::from_value(helper.volatility()))?;
        let r = h_dual.residual(&m, objective)?;
        if r.d[0].abs() > 1e-16 {
            let cand = root - r.val / r.d[0];
            if cand > 0.0 && cand < hi * 2.0 {
                root = cand;
            }
        }
    }
    if !root.is_finite() || root <= 0.0 {
        return Err(DatedGsrError::NoConvergence { step: step_idx });
    }
    Ok(root)
}

/// Generic AD-capable (`f64`, `Dual<N>`, `Dual2<N>`) iterative step-volatility calibration of
/// [`DatedGsrModel<T>`] matching a sequence of European swaptions (`Gsr::calibrateVolatilitiesIterative`).
///
/// If `step_dates` is `None`, the first `helpers.len() - 1` helper expiry dates are used as step dates,
/// so each helper $i$ uniquely identifies step volatility $\sigma_i$ on $(\tau_i, \tau_{i+1}]$.
pub fn calibrate_dated_gsr_volatilities_ad<T: Real>(
    reference_date: Date,
    model_clock: DayCounter,
    helpers: &[GsrSwaptionHelper<T>],
    step_dates: Option<&[Date]>,
    reversions: &[T],
    forward_measure_time: Option<f64>,
    objective: HwFitObjective,
) -> Result<(DatedGsrModel<T>, Vec<GsrFitRow<T>>), DatedGsrError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let k_count = helpers.len();
        if k_count == 0 {
            return Err(DatedGsrError::InvalidHelper);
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
        if (reversions.len() != 1 && reversions.len() != k_count)
            || reversions.iter().any(|r| !r.all_lanes_finite())
        {
            return Err(DatedGsrError::InvalidParameters);
        }

        // Validate that helper i's expiry lies strictly after step i-1 and on/before step i (for i < k-1).
        let mut step_times = Vec::with_capacity(steps.len());
        for (idx, &d) in steps.iter().enumerate() {
            if d <= reference_date || (idx > 0 && d <= steps[idx - 1]) {
                return Err(DatedGsrError::InvalidParameters);
            }
            let tau = model_clock.year_fraction(reference_date, d, None, None);
            if !tau.is_finite() || tau <= 0. || (idx > 0 && tau <= step_times[idx - 1]) {
                return Err(DatedGsrError::InvalidParameters);
            }
            step_times.push(tau);
        }
        for i in 0..k_count {
            let lo = if i == 0 { 0.0 } else { step_times[i - 1] };
            let hi = step_times.get(i).copied().unwrap_or(f64::INFINITY);
            if helpers[i].model_expiry <= lo || helpers[i].model_expiry > hi {
                return Err(DatedGsrError::InvalidParameters);
            }
        }

        let max_end_time = helpers
            .iter()
            .map(|h| model_clock.year_fraction(reference_date, h.end, None, None))
            .fold(0.0_f64, f64::max);
        let t_star = forward_measure_time.unwrap_or_else(|| (max_end_time + 1.0).max(60.0));
        if !t_star.is_finite()
            || t_star <= 0.0
            || step_times.last().is_some_and(|&last| t_star < last)
        {
            return Err(DatedGsrError::InvalidParameters);
        }

        let revs_f64: Vec<f64> = reversions.iter().map(|r| r.val()).collect();
        let mut calibrated_vols: Vec<T> = Vec::with_capacity(k_count);

        for (i, h) in helpers.iter().enumerate() {
            let h_f64 = h.to_primal();
            let mut prior_f64: Vec<f64> = calibrated_vols.iter().map(|v| v.val()).collect();
            let sigma_star = solve_step_sigma_primal(
                i,
                &h_f64,
                reference_date,
                &model_clock,
                steps,
                &revs_f64,
                t_star,
                &prior_f64,
                objective,
            )?;

            // Compute scalar first and second derivatives wrt sigma_i using Dual2<1> for exact IFT lift.
            prior_f64.resize(k_count, sigma_star);
            let m_d2 = build_gsr_with_seeded_vol(
                reference_date,
                &model_clock,
                steps,
                &prior_f64,
                &revs_f64,
                t_star,
                Some((i, Dual2::<1>::variable(sigma_star, 0))),
            )?;
            let h_d2 = h_f64.lift_with_vol(Dual2::<1>::from_value(h_f64.volatility))?;
            let r_d2 = h_d2.residual(&m_d2, objective)?;
            let f_xx = r_d2.d2[0][0];

            let prior_snapshot = calibrated_vols.clone();
            let eval_res = |s_cand: T| -> T {
                let mut vols_t = Vec::with_capacity(k_count);
                vols_t.extend_from_slice(&prior_snapshot[..i]);
                vols_t.resize(k_count, s_cand);
                let Ok(m_t) = DatedGsrModel::new(
                    reference_date,
                    model_clock.clone(),
                    steps.to_vec(),
                    vols_t,
                    reversions.to_vec(),
                    t_star,
                ) else {
                    return T::from_f64(f64::NAN);
                };
                h.residual(&m_t, objective)
                    .unwrap_or_else(|_| T::from_f64(f64::NAN))
            };
            let f_x = if T::needs_second_order() {
                let fd_fx = if sigma_star > 1e-9 {
                    let h_fd = (1e-6 * sigma_star).min(0.25 * sigma_star);
                    (eval_res(T::from_f64(sigma_star + h_fd))
                        - eval_res(T::from_f64(sigma_star - h_fd)))
                        / (2.0 * h_fd)
                } else {
                    let h_fd = 1e-8;
                    (eval_res(T::from_f64(sigma_star + h_fd)) - eval_res(T::from_f64(sigma_star)))
                        / h_fd
                };
                T::from_f64(r_d2.d1[0]) + (fd_fx - T::from_f64(fd_fx.val()))
            } else {
                T::from_f64(r_d2.d1[0])
            };
            let sigma_lifted = try_ift_lift_1d(sigma_star, eval_res, f_x, f_xx)
                .map_err(|_| DatedGsrError::Numerical)?;

            calibrated_vols.push(sigma_lifted);
        }

        let model = DatedGsrModel::new(
            reference_date,
            model_clock,
            steps.to_vec(),
            calibrated_vols.clone(),
            reversions.to_vec(),
            t_star,
        )?;

        let mut rows = Vec::with_capacity(k_count);
        for (i, h) in helpers.iter().enumerate() {
            let mv = h.model_value(&model)?;
            let iv = h.implied_volatility(mv)?;
            let res = h.residual(&model, objective)?;
            rows.push(GsrFitRow {
                expiry: h.expiry,
                step_volatility: calibrated_vols[i],
                market_value: h.market_value,
                model_value: mv,
                model_implied_vol: iv,
                residual: res,
            });
        }

        Ok((model, rows))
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
    let (model, rows) = calibrate_dated_gsr_volatilities_ad(
        reference_date,
        model_clock.clone(),
        helpers,
        step_dates,
        reversions,
        forward_measure_time,
        objective,
    )?;

    // Exact implicit-function Jacobian: J_sigma * (d sigma / d q) = - J_q.
    // Because helper i depends only on sigma_0..=sigma_i and quote q_i, J_sigma is lower-triangular!
    let mut j_sigma = DMatrix::<f64>::zeros(k_count, k_count);
    let mut rhs = DMatrix::<f64>::zeros(k_count, k_count);
    let m_const = build_gsr_with_seeded_vol::<Dual<1>>(
        reference_date,
        &model_clock,
        &model.step_dates,
        &model.volatilities,
        &model.reversions,
        model.forward_measure_time,
        None,
    )?;
    for (i, h) in helpers.iter().enumerate() {
        let h_dual = h.lift_with_vol(Dual::<1>::from_value(h.volatility))?;
        for m_idx in 0..=i {
            let m_dual = build_gsr_with_seeded_vol(
                reference_date,
                &model_clock,
                &model.step_dates,
                &model.volatilities,
                &model.reversions,
                model.forward_measure_time,
                Some((m_idx, Dual::<1>::variable(model.volatilities[m_idx], 0))),
            )?;
            j_sigma[(i, m_idx)] = h_dual.residual(&m_dual, objective)?.d[0];
        }
        let h_q = h.lift_with_vol(Dual::<1>::variable(h.volatility, 0))?;
        rhs[(i, i)] = -h_q.residual(&m_const, objective)?.d[0];
    }

    // Forward substitution on lower-triangular j_sigma.
    let mut sens = DMatrix::<f64>::zeros(k_count, k_count);
    for i in 0..k_count {
        let diag = j_sigma[(i, i)];
        if !diag.is_finite() || diag.abs() <= 1e-16 {
            return Err(DatedGsrError::Numerical);
        }
        for col in 0..=i {
            let mut s = rhs[(i, col)];
            for prev in col..i {
                s -= j_sigma[(i, prev)] * sens[(prev, col)];
            }
            let val = s / diag;
            if !val.is_finite() {
                return Err(DatedGsrError::Numerical);
            }
            sens[(i, col)] = val;
        }
    }

    let quote_risk: Vec<Vec<f64>> = (0..k_count)
        .map(|i| (0..k_count).map(|j| sens[(i, j)]).collect())
        .collect();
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
