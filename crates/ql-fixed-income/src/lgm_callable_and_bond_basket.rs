//! Numerical 1-factor LGM callable/putable risky bond pricing (`QuantExt::NumericLgmCallableBondEngine`,
//! `QuantExt::EffectiveBondDiscountCurve`), IFT-differentiable implied bond spread solver
//! (`solve_implied_bond_spread`), and multi-issuer risky bond basket aggregation (`DatedBondBasket`).
//!
//! Generic over `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`) with `TapeScope::rollback_on_err`.

use crate::callable_bond::exercise_bound;
use crate::dated_bond_option::DatedBondTerms;
use crate::dated_bond_trs_and_repo::BondCreditCurve;
use ql_ad::{Dual2, Real, ScaledJetCoeff, TapeScope};
use ql_curves::{YieldTermStructure, curve_time};
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature_ode::{GaussianQuadratureRule, probabilist_gauss_hermite};
use ql_math::scaled_math::{hypot, scaled_exp};
use ql_math::{solve_tridiagonal, try_brent_solve};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period,
    ScheduleBuilder, TimeError,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use thiserror::Error;

/// Errors returned by [`NumericLgmCallableBondEngine`], [`solve_implied_bond_spread`],
/// and [`DatedBondBasket`].
#[derive(Debug, Error)]
pub enum LgmCallableBondError {
    #[error("invalid bond, model, solver, or basket parameters: {0}")]
    InvalidInput(&'static str),
    #[error("invalid bond, exercise, valuation, or curve dates: {0}")]
    InvalidDates(&'static str),
    #[error("non-finite or non-positive numerical quantity: {0}")]
    Numerical(&'static str),
    #[error("implied bond spread solve failed: {0}")]
    SpreadSolveFailed(&'static str),
    #[error(transparent)]
    Time(#[from] TimeError),
    #[error(transparent)]
    Math(#[from] ql_math::MathError),
}

use LgmCallableBondError::{
    InvalidDates as BadDate, InvalidInput as BadIn, Numerical as Num, SpreadSolveFailed as SolveErr,
};
type Res<T> = Result<T, LgmCallableBondError>;

macro_rules! ensure {
    ($c:expr, $e:expr) => {
        let ok: bool = $c;
        if !ok {
            return Err($e);
        }
    };
}

#[inline]
fn fin_pos<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() > 0.0
}
#[inline]
fn fin_nonneg<T: Real>(x: T) -> bool {
    x.all_lanes_finite() && x.val() >= 0.0
}
#[inline]
fn freeze_vec<T: Real, U: Real>(xs: &[T]) -> Vec<U> {
    xs.iter().map(|v| U::from_f64(v.val())).collect()
}
#[inline]
fn nonneg_yf(dc: &DayCounter, a: Date, b: Date) -> Res<f64> {
    ensure!(b >= a, BadDate("target precedes reference"));
    let t = curve_time(dc, a, b);
    ensure!(t.is_finite() && t >= 0.0, BadDate("invalid year fraction"));
    Ok(t)
}
// =============================================================================
// 1F LGM / Hull-White Parametrization (H(t), zeta(t))
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
struct LgmBondSegment<T: Real> {
    start: f64,
    h_start: T,
    hprime_start: T,
    kappa: T,
    alpha_start: T,
    zeta_start: T,
    width_start: T,
}

// Keep the exponent separate when the peak level is out of range but
// the integral over the interval is finite.
fn peak_product<T: Real>(level: T, log_growth: T, integral: T) -> T {
    let g = log_growth.val();
    if g == 0. || !g.is_finite() || (level.val() * g.exp()).is_normal() {
        return level * log_growth.exp() * integral;
    }
    let growth = scaled_exp(ScaledJetCoeff::from_f64(g));
    T::sum_products(&[(growth, [level, (log_growth - g).exp(), integral])])
}

fn extend_width<T: Real>(width: T, variance: T, sd: T) -> T {
    if width.val() > 0. {
        hypot(width, sd)
    } else if sd.val() == 0. {
        T::zero()
    } else if variance.has_nonzero_derivative_lanes() {
        // A zero-width prefix may have nonzero variance curvature.
        sd + (variance / sd) * 0.5
    } else {
        sd
    }
}

impl<T: Real> LgmBondSegment<T> {
    fn h(&self, t: f64) -> T {
        let dt = t - self.start;
        let x = self.kappa * dt;
        self.h_start
            + if x.val() < -f64::MAX.ln() {
                peak_product(self.hprime_start, -x, decay_ratio(-x) * dt)
            } else {
                self.hprime_start * decay_ratio(x) * dt
            }
    }

    // Scaling at peak segment volatility leaves only a decaying
    // exponential in the variance integral.
    fn deviation(&self, from: f64, to: f64) -> T {
        if to <= from
            || (self.alpha_start.val() == 0. && !self.alpha_start.has_nonzero_derivative_lanes())
        {
            return T::zero();
        }
        let dt = to - from;
        let (peak, speed) = if self.kappa.val() > 0. {
            (to, self.kappa)
        } else {
            (from, -self.kappa)
        };
        let shift = self.kappa * (peak - self.start);
        let integral = if (speed.val() * (2. * dt)).is_finite() {
            decay_ratio(speed * (2. * dt)) * dt
        } else {
            T::from_f64(0.5) / speed
        };
        peak_product(self.alpha_start, shift, integral.sqrt())
    }
}

/// 1-factor Linear Gaussian Markov (`LGM1F`) / Hull–White parametrization $(a, \sigma)$ for
/// [`NumericLgmCallableBondEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct LgmCallableBondModel<T: Real = f64> {
    times: Vec<f64>,
    segments: Vec<LgmBondSegment<T>>,
}

impl<T: Real> LgmCallableBondModel<T> {
    /// Constant-parameter 1F Hull–White / LGM model `(mean_reversion, volatility >= 0)`.
    pub fn hull_white_constant(mean_reversion: T, volatility: T) -> Res<Self> {
        Self::hull_white_piecewise(Vec::new(), vec![mean_reversion], vec![volatility])
    }

    /// Piecewise-constant 1F Hull–White / LGM model on strictly increasing positive knot `times`
    /// with `reversions.len() == volatilities.len() == times.len() + 1`.
    pub fn hull_white_piecewise(
        times: Vec<f64>,
        reversions: Vec<T>,
        volatilities: Vec<T>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| build_lgm_model(times, reversions, volatilities))
    }

    fn freeze_to<U: Real>(&self) -> LgmCallableBondModel<U> {
        let f = |x: T| U::from_f64(x.val());
        let segments = self
            .segments
            .iter()
            .map(|s| LgmBondSegment {
                start: s.start,
                h_start: f(s.h_start),
                hprime_start: f(s.hprime_start),
                kappa: f(s.kappa),
                alpha_start: f(s.alpha_start),
                zeta_start: f(s.zeta_start),
                width_start: f(s.width_start),
            })
            .collect();
        LgmCallableBondModel {
            times: self.times.clone(),
            segments,
        }
    }

    #[inline]
    fn segment_at(&self, t: f64) -> &LgmBondSegment<T> {
        &self.segments[self
            .times
            .partition_point(|&k| k <= t)
            .min(self.segments.len() - 1)]
    }

    /// Evaluates $H(t)$ for $t \ge 0$.
    #[inline]
    pub fn h(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        self.segment_at(t).h(t)
    }

    /// Evaluates cumulative state variance $\zeta(t) = \int_0^t \alpha(u)^2\,du$ for $t \ge 0$.
    #[inline]
    pub fn zeta(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let s = self.segment_at(t);
        let sd = s.deviation(s.start, t);
        s.zeta_start + sd * sd
    }

    /// Evaluates $\sqrt{\zeta(t)}$ safely for $\zeta(t) \ge 0$.
    #[inline]
    pub fn sqrt_zeta(&self, t: f64) -> T {
        if t <= 0. {
            return T::zero();
        }
        let s = self.segment_at(t);
        extend_width(s.width_start, s.zeta_start, s.deviation(s.start, t))
    }

    // Subtracting two cumulative variances can erase a later innovation,
    // and squaring a volatility can lose an entire representable width.
    fn interval_deviation(&self, from: f64, to: f64) -> T {
        let start = self.times.partition_point(|&k| k <= from);
        let mut width = T::zero();
        let mut variance = T::zero();
        for (i, s) in self.segments.iter().enumerate().skip(start) {
            if s.start >= to {
                break;
            }
            let end = self.times.get(i).copied().unwrap_or(to).min(to);
            let sd = s.deviation(from.max(s.start), end);
            width = extend_width(width, variance, sd);
            if width.val() == 0. {
                variance += sd * sd;
            }
        }
        width
    }
}

fn build_lgm_model<T: Real>(
    times: Vec<f64>,
    reversions: Vec<T>,
    volatilities: Vec<T>,
) -> Res<LgmCallableBondModel<T>> {
    let n_seg = times.len() + 1;
    ensure!(
        times.iter().all(|t| t.is_finite() && *t > 0.0)
            && times.windows(2).all(|w| w[1] > w[0])
            && reversions.len() == n_seg
            && volatilities.len() == n_seg
            && reversions.iter().all(|a| a.all_lanes_finite())
            && volatilities.iter().all(|&s| fin_nonneg(s)),
        BadIn("invalid piecewise Hull-White LGM parameters")
    );
    let mut segments = Vec::with_capacity(n_seg);
    let (mut h_c, mut hp_c, mut z_c) = (T::zero(), T::one(), T::zero());
    let mut width = T::zero();
    for m in 0..n_seg {
        let start = if m == 0 { 0.0 } else { times[m - 1] };
        let (kappa, sigma) = (reversions[m], volatilities[m]);
        let alpha_start = sigma / hp_c;
        ensure!(
            alpha_start.all_lanes_finite() && h_c.all_lanes_finite() && z_c.all_lanes_finite(),
            Num("non-finite LGM segment")
        );
        segments.push(LgmBondSegment {
            start,
            h_start: h_c,
            hprime_start: hp_c,
            kappa,
            alpha_start,
            zeta_start: z_c,
            width_start: width,
        });
        if m < times.len() {
            let dt = times[m] - start;
            h_c = segments[m].h(times[m]);
            let sd = segments[m].deviation(start, times[m]);
            width = extend_width(width, z_c, sd);
            z_c += sd * sd;
            hp_c = peak_product(hp_c, -kappa * dt, T::one());
            ensure!(fin_pos(hp_c), Num("H'(t) overflow/underflow"));
        }
    }
    Ok(LgmCallableBondModel { times, segments })
}

// =============================================================================
// Quote, Configuration, and Bond Specification Types
// =============================================================================

/// Clean or dirty monetary price convention (`Dirty = Clean + AccruedInterest`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LgmCallPutPriceQuote<T: Real = f64> {
    Clean(T),
    Dirty(T),
}

impl<T: Real> LgmCallPutPriceQuote<T> {
    #[inline]
    pub fn value(self) -> T {
        match self {
            Self::Clean(v) | Self::Dirty(v) => v,
        }
    }
    #[inline]
    pub fn to_dirty(self, accrued: T) -> T {
        match self {
            Self::Clean(v) => v + accrued,
            Self::Dirty(v) => v,
        }
    }
}

/// Backward rollback discretization scheme for [`NumericLgmCallableBondEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LgmCallableBondRollbackMethod {
    #[default]
    GaussHermiteConvolution,
    CrankNicolson,
}

/// Credit discounting and recovery formulation for risky bonds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LgmCallableBondCreditMode {
    /// Stepwise survival $Q(t_{k+1})/Q(t_k)$ + default-step recovery $(Q(t_k)-Q(t_{k+1})) R N$.
    #[default]
    StepSurvivalRecovery,
    /// ORE `EffectiveBondDiscountCurve`: $P_{\mathrm{eff}}(0,t) = P_{\mathrm{ref}}(0,t) e^{-st} Q(0,t)^{1-R}$.
    EffectiveBondDiscount,
}

/// Numerical solver configuration for [`NumericLgmCallableBondEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NumericLgmCallableBondConfig {
    pub rollback_method: LgmCallableBondRollbackMethod,
    pub credit_mode: LgmCallableBondCreditMode,
    pub sx: f64,
    pub nx: usize,
    pub hermite_order: usize,
    pub cubic_interpolation: bool,
    pub american_steps_per_year: usize,
    pub credit_steps_per_year: usize,
    pub rannacher_steps: usize,
    pub smooth_exercise_eps: Option<f64>,
}

impl Default for NumericLgmCallableBondConfig {
    fn default() -> Self {
        Self {
            rollback_method: LgmCallableBondRollbackMethod::GaussHermiteConvolution,
            credit_mode: LgmCallableBondCreditMode::StepSurvivalRecovery,
            sx: 6.5,
            nx: 12,
            hermite_order: 25,
            cubic_interpolation: true,
            american_steps_per_year: 24,
            credit_steps_per_year: 12,
            rannacher_steps: 2,
            smooth_exercise_eps: None,
        }
    }
}

impl NumericLgmCallableBondConfig {
    fn validate(&self) -> Res<()> {
        ensure!(
            self.sx.is_finite()
                && self.sx > 0.0
                && self.nx >= 2
                && self.mx() <= (isize::MAX as usize / size_of::<f64>() - 1) / 2
                && self.rannacher_steps <= usize::MAX / 2
                && std::alloc::Layout::array::<f64>(self.hermite_order).is_ok()
                && self.hermite_order >= 5
                && self.american_steps_per_year >= 1
                && self.credit_steps_per_year >= 1
                && self
                    .smooth_exercise_eps
                    .is_none_or(|e| e.is_finite() && e >= 0.0),
            BadIn("invalid NumericLgmCallableBondConfig")
        );
        Ok(())
    }
    #[inline]
    fn mx(&self) -> usize {
        ((self.sx * self.nx as f64) + 0.5).floor().max(2.0) as usize
    }
}

/// Single fixed-coupon period for [`LgmCallableBondSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LgmCallableBondCoupon<T: Real = f64> {
    pub accrual_start: Date,
    pub accrual_end: Date,
    pub payment_date: Date,
    pub amount: T,
    pub notional: T,
}

/// Bermudan (`start_date == end_date`) or American (`start_date < end_date`) call/put right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LgmCallableBondCallPutEvent<T: Real = f64> {
    pub start_date: Date,
    pub end_date: Date,
    pub is_call: bool,
    pub strike: LgmCallPutPriceQuote<T>,
}

impl<T: Real> LgmCallableBondCallPutEvent<T> {
    fn make(
        start_date: Date,
        end_date: Date,
        is_call: bool,
        strike: LgmCallPutPriceQuote<T>,
    ) -> Self {
        Self {
            start_date,
            end_date,
            is_call,
            strike,
        }
    }
    pub fn bermudan_call(date: Date, strike: LgmCallPutPriceQuote<T>) -> Self {
        Self::make(date, date, true, strike)
    }
    pub fn bermudan_put(date: Date, strike: LgmCallPutPriceQuote<T>) -> Self {
        Self::make(date, date, false, strike)
    }
    pub fn american_call(start: Date, end: Date, strike: LgmCallPutPriceQuote<T>) -> Self {
        Self::make(start, end, true, strike)
    }
    pub fn american_put(start: Date, end: Date, strike: LgmCallPutPriceQuote<T>) -> Self {
        Self::make(start, end, false, strike)
    }
}

/// Fixed-coupon callable/putable bond specification for [`NumericLgmCallableBondEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct LgmCallableBondSpec<T: Real = f64> {
    pub coupons: Vec<LgmCallableBondCoupon<T>>,
    pub redemption_date: Date,
    pub redemption_amount: T,
    pub notional: T,
    pub coupon_dc: DayCounter,
    pub call_put_events: Vec<LgmCallableBondCallPutEvent<T>>,
}

impl<T: Real> LgmCallableBondSpec<T> {
    pub fn new(
        coupons: Vec<LgmCallableBondCoupon<T>>,
        redemption_date: Date,
        redemption_amount: T,
        notional: T,
        coupon_dc: DayCounter,
        call_put_events: Vec<LgmCallableBondCallPutEvent<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let bond = Self {
                coupons,
                redemption_date,
                redemption_amount,
                notional,
                coupon_dc,
                call_put_events,
            };
            bond.validate()?;
            Ok(bond)
        })
    }

    fn validate(&self) -> Res<()> {
        ensure!(
            fin_pos(self.notional) && fin_nonneg(self.redemption_amount),
            BadIn("invalid notional/redemption")
        );
        for c in &self.coupons {
            ensure!(
                c.accrual_start < c.accrual_end
                    && c.payment_date > c.accrual_start
                    && c.payment_date <= self.redemption_date,
                BadDate("invalid coupon dates")
            );
            ensure!(
                fin_nonneg(c.amount) && fin_pos(c.notional),
                BadIn("invalid coupon amount/notional")
            );
        }
        for ev in &self.call_put_events {
            ensure!(
                ev.start_date <= ev.end_date && ev.end_date <= self.redemption_date,
                BadDate("invalid call/put dates")
            );
            ensure!(
                fin_nonneg(ev.strike.value()),
                BadIn("invalid call/put strike")
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_fixed_schedule(
        effective_date: Date,
        maturity_date: Date,
        notional: T,
        coupon_rate: T,
        frequency: Frequency,
        calendar: Arc<BitsetCalendar>,
        bdc: BusinessDayConvention,
        coupon_dc: DayCounter,
        call_put_events: Vec<LgmCallableBondCallPutEvent<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                effective_date < maturity_date,
                BadDate("effective >= maturity")
            );
            ensure!(
                fin_pos(notional)
                    && fin_nonneg(coupon_rate)
                    && !matches!(frequency, Frequency::Once | Frequency::NoFrequency),
                BadIn("invalid schedule bond terms")
            );
            let tenor = Period::from(frequency);
            let sched = ScheduleBuilder::new(effective_date, maturity_date, tenor, calendar)
                .convention(bdc)
                .termination_convention(bdc)
                .rule(DateGenerationRule::Backward)
                .try_build()?;
            let dates = sched.dates();
            ensure!(dates.len() >= 2, BadDate("schedule needs >= 2 dates"));
            let mut coupons = Vec::with_capacity(dates.len() - 1);
            for (w, (start, end)) in dates.windows(2).zip(sched.coupon_reference_periods(tenor)?) {
                let tau = coupon_dc.year_fraction(w[0], w[1], Some(start), Some(end));
                ensure!(
                    tau.is_finite() && tau > 0.0,
                    BadDate("non-positive accrual")
                );
                coupons.push(LgmCallableBondCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    payment_date: w[1],
                    amount: notional * coupon_rate * tau,
                    notional,
                });
            }
            let redemption_date = *dates.last().ok_or(BadDate("empty schedule"))?;
            Self::new(
                coupons,
                redemption_date,
                notional,
                notional,
                coupon_dc,
                call_put_events,
            )
        })
    }

    /// The LGM schedule requires coupon entitlement to transfer on payment.
    pub fn from_dated_bond_terms(
        terms: &DatedBondTerms,
        notional: T,
        call_put_events: Vec<LgmCallableBondCallPutEvent<T>>,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            ensure!(fin_pos(notional), BadIn("notional must be positive"));
            ensure!(
                !terms.has_ex_coupons(),
                BadIn("LGM coupon rows cannot represent ex-coupon dates")
            );
            let scale = notional / 100.0;
            let coupons = terms
                .coupons()
                .iter()
                .map(|c| LgmCallableBondCoupon {
                    accrual_start: c.accrual_start,
                    accrual_end: c.accrual_end,
                    payment_date: c.payment_date,
                    amount: scale * c.coupon_per_100,
                    notional,
                })
                .collect();
            Self::new(
                coupons,
                terms.redemption_date(),
                scale * terms.redemption_per_100(),
                notional,
                terms.coupon_dc().clone(),
                call_put_events,
            )
        })
    }

    /// Exact date-based accrued interest on `date` in bond notional units.
    /// Includes any fully accrued unpaid coupon when `date` falls in `[accrual_end, payment_date)`.
    pub fn accrued_interest_at(&self, date: Date) -> Res<T> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            accrued_at_fractional_day(
                &self.coupons,
                self.redemption_date,
                &self.coupon_dc,
                f64::from(date.days()),
            )
        })
    }
}

pub(crate) fn accrued_at_fractional_day<T: Real>(
    coupons: &[LgmCallableBondCoupon<T>],
    redemption_date: Date,
    coupon_dc: &DayCounter,
    day_f: f64,
) -> Res<T> {
    if day_f >= (redemption_date.days() as f64) - 1e-9 {
        return Ok(T::zero());
    }
    let mut acc = T::zero();
    for c in coupons {
        let (s, e, p) = (c.accrual_start, c.accrual_end, c.payment_date);
        let (sd, ed, pd) = (s.days() as f64, e.days() as f64, p.days() as f64);
        if day_f <= sd + 1e-9 || day_f >= pd - 1e-9 {
            continue;
        }
        if day_f < ed - 1e-9 {
            let full = coupon_dc.year_fraction(s, e, Some(s), Some(e));
            ensure!(
                full.is_finite() && full > 0.0,
                BadDate("invalid accrued dc")
            );
            let n_lo = (day_f.floor() as i32).clamp(s.days(), e.days() - 1);
            let frac = (day_f - n_lo as f64).clamp(0.0, 1.0);
            let part_lo = if n_lo <= s.days() {
                0.0
            } else {
                coupon_dc.year_fraction(s, Date::from_days(n_lo), Some(s), Some(e))
            };
            let part = if frac <= 1e-12 {
                part_lo
            } else {
                let part_hi = if n_lo + 1 >= e.days() {
                    full
                } else {
                    coupon_dc.year_fraction(s, Date::from_days(n_lo + 1), Some(s), Some(e))
                };
                part_lo + frac * (part_hi - part_lo)
            };
            ensure!(
                part.is_finite() && part >= 0.0,
                BadDate("invalid accrued dc")
            );
            acc += c.amount * (part / full);
        } else {
            acc += c.amount;
        }
    }
    ensure!(acc.all_lanes_finite(), Num("non-finite accrued interest"));
    Ok(acc)
}

/// Valuation output returned by [`NumericLgmCallableBondEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LgmCallableBondValuation<T: Real = f64> {
    pub dirty_npv: T,
    pub clean_npv: T,
    pub accrued_interest: T,
    pub underlying_noncallable_dirty_npv: T,
    pub embedded_option_value: T,
}

// =============================================================================
// Rollback Solvers (Gauss-Hermite Convolution & Crank-Nicolson PDE)
// =============================================================================

fn uniform_natural_cubic_m<T: Real>(values: &[T]) -> Vec<T> {
    let n = values.len();
    let mut m = vec![T::zero(); n];
    if n <= 2 {
        return m;
    }
    let inner = n - 2;
    let (lo, di, up) = (
        vec![T::one(); inner.saturating_sub(1)],
        vec![T::from_f64(4.0); inner],
        vec![T::one(); inner.saturating_sub(1)],
    );
    let rhs: Vec<T> = (0..inner)
        .map(|j| T::from_f64(6.0) * (values[j + 2] - values[j + 1] * 2.0 + values[j]))
        .collect();
    let mut scratch = vec![T::zero(); inner];
    solve_tridiagonal(&lo, &di, &up, &rhs, &mut m[1..n - 1], &mut scratch);
    m
}

#[inline]
fn interp_uniform_grid<T: Real>(values: &[T], spline_m: Option<&[T]>, kp: T, last: usize) -> T {
    let v = kp.val();
    if v <= 0.0 {
        return values[0];
    }
    if v >= last as f64 {
        return values[last];
    }
    let kk = (v.floor() as usize).min(last - 1);
    let b = kp - T::from_f64(kk as f64);
    let a = T::one() - b;
    let lin = a * values[kk] + b * values[kk + 1];
    match spline_m {
        None => lin,
        Some(m) => lin + ((a * a * a - a) * m[kk] + (b * b * b - b) * m[kk + 1]) * (1.0 / 6.0),
    }
}

struct RollbackWorkspace {
    mx: usize,
    nx: usize,
    cubic: bool,
    gh: GaussianQuadratureRule,
    cn_dz: f64,
    rannacher_steps: usize,
}

impl RollbackWorkspace {
    fn new(cfg: &NumericLgmCallableBondConfig) -> Res<Self> {
        let mx = cfg.mx();
        let gh = if cfg.rollback_method == LgmCallableBondRollbackMethod::GaussHermiteConvolution {
            probabilist_gauss_hermite(cfg.hermite_order)?
        } else {
            probabilist_gauss_hermite(0)?
        };
        Ok(Self {
            mx,
            nx: cfg.nx,
            cubic: cfg.cubic_interpolation,
            gh,
            cn_dz: (2.0 * cfg.sx) / ((2 * mx) as f64),
            rannacher_steps: cfg.rannacher_steps,
        })
    }

    #[inline]
    fn grid_size(&self) -> usize {
        2 * self.mx + 1
    }

    fn state_grid<T: Real>(
        &self,
        method: LgmCallableBondRollbackMethod,
        model: &LgmCallableBondModel<T>,
        t: f64,
        t_max: f64,
    ) -> Vec<T> {
        let n = self.grid_size();
        let step = match method {
            LgmCallableBondRollbackMethod::GaussHermiteConvolution if t <= 0.0 => {
                return vec![T::zero(); n];
            }
            LgmCallableBondRollbackMethod::GaussHermiteConvolution => {
                model.sqrt_zeta(t) / (self.nx as f64)
            }
            LgmCallableBondRollbackMethod::CrankNicolson => {
                let s = model.sqrt_zeta(t_max);
                if s.val() <= 0.0 {
                    return vec![T::zero(); n];
                }
                s * self.cn_dz
            }
        };
        (0..n)
            .map(|k| step * ((k as isize - self.mx as isize) as f64))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn rollback<T: Real>(
        &self,
        method: LgmCallableBondRollbackMethod,
        model: &LgmCallableBondModel<T>,
        values: &[T],
        t1: f64,
        t0: f64,
        t_max: f64,
        after_disc: bool,
    ) -> Res<Vec<T>> {
        let n = self.grid_size();
        if (t1 - t0).abs() <= 1e-14 {
            return Ok(values.to_vec());
        }
        let innovation = model.interval_deviation(t0, t1);
        if innovation.val() <= 0.0 {
            return Ok(if t0 <= 1e-14 {
                vec![values[self.mx]; n]
            } else {
                values.to_vec()
            });
        }

        if method == LgmCallableBondRollbackMethod::GaussHermiteConvolution {
            let (last, mx_f) = (n - 1, self.mx as f64);
            let sm = self.cubic.then(|| uniform_natural_cubic_m(values));
            if t0 <= 1e-14 {
                let nx_f = self.nx as f64;
                let acc = self.gh.nodes().iter().zip(self.gh.weights()).fold(
                    T::zero(),
                    |a, (&yi, &wi)| {
                        a + interp_uniform_grid(
                            values,
                            sm.as_deref(),
                            T::from_f64(nx_f * yi + mx_f),
                            last,
                        ) * wi
                    },
                );
                return Ok(vec![acc; n]);
            }
            let width = model.sqrt_zeta(t1);
            let step_r = (innovation / width) * (self.nx as f64);
            let grid_r = model.sqrt_zeta(t0) / width;
            let out = (0..n)
                .map(|k| {
                    let base = grid_r * ((k as isize - self.mx as isize) as f64) + mx_f;
                    self.gh.nodes().iter().zip(self.gh.weights()).fold(
                        T::zero(),
                        |a, (&yi, &wi)| {
                            a + interp_uniform_grid(values, sm.as_deref(), base + step_r * yi, last)
                                * wi
                        },
                    )
                })
                .collect();
            return Ok(out);
        }

        let step = innovation / model.sqrt_zeta(t_max);
        let dtau = step * step;
        let inv_dz2 = 1.0 / (self.cn_dz * self.cn_dz);
        let cn_step = |u: &[T], step_tau: T, theta: f64| -> Vec<T> {
            let lam = step_tau * (0.5 * inv_dz2);
            let (imp, exp) = (lam * theta, lam * (1.0 - theta));
            let (mut lo, mut di, mut up, mut rhs) = (
                vec![T::zero(); n - 1],
                vec![T::one(); n],
                vec![T::zero(); n - 1],
                vec![T::zero(); n],
            );
            (rhs[0], rhs[n - 1]) = (u[0], u[n - 1]);
            for i in 1..n - 1 {
                (lo[i - 1], di[i], up[i]) = (-imp, T::one() + imp * 2.0, -imp);
                rhs[i] = u[i] + exp * (u[i - 1] - u[i] * 2.0 + u[i + 1]);
            }
            let (mut next, mut scratch) = (vec![T::zero(); n], vec![T::zero(); n]);
            solve_tridiagonal(&lo, &di, &up, &rhs, &mut next, &mut scratch);
            next
        };
        if after_disc && self.rannacher_steps > 0 {
            let sub = 2 * self.rannacher_steps;
            let half_tau = dtau / (sub as f64);
            let mut cur = cn_step(values, half_tau, 1.0);
            for _ in 1..sub {
                cur = cn_step(&cur, half_tau, 1.0);
            }
            Ok(cur)
        } else {
            Ok(cn_step(values, dtau, 0.5))
        }
    }
}

// =============================================================================
// Pre-Resolved Bond Grid & Shared Risky Discounting Core
// =============================================================================

#[derive(Clone)]
struct ResolvedBondGrid<T: Real> {
    times: Vec<f64>,
    p_ref_grid: Vec<T>,
    p_ref_mid: Vec<T>,
    q_surv_grid: Vec<T>,
    cf_at_grid: Vec<T>,
    terminal_cash: T,
    notional_at_grid: Vec<T>,
    call_at_grid: Vec<Option<T>>,
    put_at_grid: Vec<Option<T>>,
    accrued_as_of: T,
}

impl<T: Real> ResolvedBondGrid<T> {
    fn freeze_to<U: Real>(&self) -> ResolvedBondGrid<U> {
        ResolvedBondGrid {
            times: self.times.clone(),
            p_ref_grid: freeze_vec(&self.p_ref_grid),
            p_ref_mid: freeze_vec(&self.p_ref_mid),
            q_surv_grid: freeze_vec(&self.q_surv_grid),
            cf_at_grid: freeze_vec(&self.cf_at_grid),
            terminal_cash: U::from_f64(self.terminal_cash.val()),
            notional_at_grid: freeze_vec(&self.notional_at_grid),
            call_at_grid: self
                .call_at_grid
                .iter()
                .map(|o| o.map(|v| U::from_f64(v.val())))
                .collect(),
            put_at_grid: self
                .put_at_grid
                .iter()
                .map(|o| o.map(|v| U::from_f64(v.val())))
                .collect(),
            accrued_as_of: U::from_f64(self.accrued_as_of.val()),
        }
    }
}

pub(crate) fn eval_curve_df_rel<T: Real, C: YieldTermStructure<T> + ?Sized>(
    curve: &C,
    df_asof: T,
    t: f64,
) -> Res<T> {
    ensure!(t.is_finite() && t >= 0.0, BadDate("negative curve time"));
    let df = if t == 0.0 {
        T::one()
    } else {
        curve.discount_factor(t)
    };
    let rel = df / df_asof;
    ensure!(
        fin_pos(df) && fin_pos(rel),
        Num("reference discount factor")
    );
    Ok(rel)
}

// Distinct contractual dates may share model time. Keep their cash and
// exercise decisions ordered, with an identity rollback between equal times.
#[derive(Clone, Copy)]
pub(crate) struct GridPoint {
    pub(crate) day: f64,
    pub(crate) model: f64,
    pub(crate) discount: f64,
    pub(crate) credit: f64,
}

impl GridPoint {
    pub(crate) fn from_date<T: Real>(
        date: Date,
        as_of: Date,
        reference: Date,
        curve_dc: &DayCounter,
        credit_curve: Option<&BondCreditCurve<T>>,
    ) -> Res<Self> {
        let model = nonneg_yf(curve_dc, as_of, date)?;
        let discount = if reference == as_of {
            model
        } else {
            nonneg_yf(curve_dc, reference, date)?
        };
        let credit = if let Some(cc) = credit_curve {
            let (origin, dc) = cc.meta();
            nonneg_yf(dc, origin, date)?
        } else {
            0.
        };
        Ok(GridPoint {
            day: f64::from(date.days()),
            model,
            discount,
            credit,
        })
    }

    pub(crate) fn notional<T: Real>(self, coupons: &[LgmCallableBondCoupon<T>], fallback: T) -> T {
        let contains =
            |a: Date, b: Date| f64::from(a.days()) <= self.day && self.day < f64::from(b.days());
        coupons
            .iter()
            .find(|c| contains(c.accrual_start, c.accrual_end))
            .or_else(|| {
                coupons
                    .iter()
                    .find(|c| contains(c.accrual_end, c.payment_date))
            })
            .map_or(fallback, |c| c.notional)
    }

    pub(crate) fn interpolate(self, next: Self, weight: f64) -> Self {
        let lerp = |a, b| a + (b - a) * weight;
        Self {
            day: lerp(self.day, next.day),
            model: lerp(self.model, next.model),
            discount: lerp(self.discount, next.discount),
            credit: lerp(self.credit, next.credit),
        }
    }
}

fn build_resolved_bond_grid<T: Real, C: YieldTermStructure<T> + ?Sized>(
    bond: &LgmCallableBondSpec<T>,
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    credit_curve: Option<&BondCreditCurve<T>>,
    config: &NumericLgmCallableBondConfig,
) -> Res<ResolvedBondGrid<T>> {
    config.validate()?;
    let accrued_as_of = bond.accrued_interest_at(as_of)?;
    if let Some(cc) = credit_curve {
        cc.validate()
            .map_err(|_| BadIn("invalid credit survival curve"))?;
    }
    let point = |date| {
        GridPoint::from_date(
            date,
            as_of,
            reference_curve.reference_date(),
            curve_dc,
            credit_curve,
        )
    };
    let survival = |time| match credit_curve {
        Some(cc) => cc
            .survival_at_time(time)
            .map_err(|_| Num("survival probability")),
        None => Ok(T::one()),
    };
    let origin = point(as_of)?;
    let df_asof = eval_curve_df_rel(reference_curve, T::one(), origin.discount)?;
    let q_asof = survival(origin.credit)?;
    if bond.redemption_date <= as_of {
        return Ok(ResolvedBondGrid {
            times: vec![0.0],
            p_ref_grid: vec![T::one()],
            p_ref_mid: Vec::new(),
            q_surv_grid: vec![T::one()],
            cf_at_grid: vec![T::zero()],
            terminal_cash: T::zero(),
            notional_at_grid: vec![T::zero()],
            call_at_grid: vec![None],
            put_at_grid: vec![None],
            accrued_as_of: T::zero(),
        });
    }

    let need_credit = credit_curve.is_some()
        && config.credit_mode == LgmCallableBondCreditMode::StepSurvivalRecovery;
    let mut anchors = vec![as_of, bond.redemption_date];
    for c in &bond.coupons {
        // Recovery follows the active coupon notional, which may change
        // between payments (a gap, a payment lag or an early payment).
        if need_credit {
            anchors.extend(
                [c.accrual_start, c.accrual_end]
                    .into_iter()
                    .filter(|&d| d > as_of && d < bond.redemption_date),
            );
        }
        if c.payment_date > as_of {
            anchors.push(c.payment_date);
            if c.payment_date > c.accrual_end && c.accrual_end > as_of {
                anchors.push(c.accrual_end);
            }
        }
    }

    let live_events = bond
        .call_put_events
        .iter()
        .filter(|ev| ev.end_date >= as_of);
    let mut has_american = false;
    for ev in live_events.clone() {
        let start = ev.start_date.max(as_of);
        anchors.extend([start, ev.end_date]);
        has_american |= ev.end_date > start;
    }

    let steps_yr = match (
        config.rollback_method == LgmCallableBondRollbackMethod::CrankNicolson || has_american,
        need_credit,
    ) {
        (true, true) => config
            .american_steps_per_year
            .max(config.credit_steps_per_year),
        (true, false) => config.american_steps_per_year,
        (false, true) => config.credit_steps_per_year,
        (false, false) => 0,
    };

    anchors.sort_unstable();
    anchors.dedup();
    ensure!(
        anchors.last() == Some(&bond.redemption_date),
        BadDate("event after redemption")
    );
    let mut points = Vec::with_capacity(anchors.len());
    points.push(origin);
    let mut prev = origin;
    for &date in &anchors[1..] {
        let next = point(date)?;
        let dt = next.model - prev.model;
        ensure!(
            dt >= 0. && next.credit >= prev.credit && next.discount >= prev.discount,
            BadDate("decreasing curve time")
        );
        let n_sub = ((dt * steps_yr as f64).ceil() as usize).max(1);
        points
            .try_reserve(n_sub)
            .map_err(|_| BadIn("time grid size overflow"))?;
        for j in 1..n_sub {
            points.push(prev.interpolate(next, j as f64 / n_sub as f64));
        }
        points.push(next);
        prev = next;
    }

    let m = points.len();
    let mut p_ref_grid = Vec::with_capacity(m);
    let mut q_surv_grid = Vec::with_capacity(m);
    for p in &points {
        p_ref_grid.push(eval_curve_df_rel(reference_curve, df_asof, p.discount)?);
        let q = survival(p.credit)? / q_asof;
        ensure!(
            fin_pos(q) && q.val() <= 1.0 + 1e-12,
            Num("survival probability")
        );
        q_surv_grid.push(q);
    }
    let mut p_ref_mid = Vec::with_capacity(m - 1);
    for w in points.windows(2) {
        p_ref_mid.push(eval_curve_df_rel(
            reference_curve,
            df_asof,
            0.5 * (w[0].discount + w[1].discount),
        )?);
    }

    let index = |date: Date| points.partition_point(|p| p.day < f64::from(date.days()));
    let mut cf_at_grid = vec![T::zero(); m];
    cf_at_grid[m - 1] = bond.redemption_amount;
    for c in &bond.coupons {
        if c.payment_date > as_of {
            cf_at_grid[index(c.payment_date)] += c.amount;
        }
    }

    let notional_at_grid = points
        .iter()
        .map(|p| p.notional(&bond.coupons, bond.notional))
        .collect();

    let mut acc_cache = vec![None; m];
    acc_cache[0] = Some(accrued_as_of);
    let (mut call_at_grid, mut put_at_grid): (Vec<Option<T>>, Vec<Option<T>>) =
        (vec![None; m], vec![None; m]);
    for ev in live_events {
        for k in index(ev.start_date.max(as_of))..=index(ev.end_date) {
            let dirty_k = match ev.strike {
                LgmCallPutPriceQuote::Clean(v) => {
                    let accrued = if let Some(a) = acc_cache[k] {
                        a
                    } else {
                        let a = accrued_at_fractional_day(
                            &bond.coupons,
                            bond.redemption_date,
                            &bond.coupon_dc,
                            points[k].day,
                        )?;
                        acc_cache[k] = Some(a);
                        a
                    };
                    v + accrued
                }
                LgmCallPutPriceQuote::Dirty(v) => v,
            };
            if ev.is_call {
                call_at_grid[k] = Some(call_at_grid[k].map_or(dirty_k, |v| v.min_val(dirty_k)));
            } else {
                put_at_grid[k] = Some(put_at_grid[k].map_or(dirty_k, |v| v.max_val(dirty_k)));
            }
        }
    }

    // Redemption-day exercise replaces principal, leaving the final coupon payable.
    let mut principal = bond.redemption_amount;
    if let Some(put) = put_at_grid[m - 1] {
        principal = exercise_bound(principal, put, 1., config.smooth_exercise_eps.unwrap_or(0.)).0;
    }
    if let Some(call) = call_at_grid[m - 1] {
        ensure!(
            put_at_grid[m - 1].is_none_or(|p| p.val() <= call.val()),
            BadIn("put strike exceeds call strike")
        );
        principal = exercise_bound(
            principal,
            call,
            -1.,
            config.smooth_exercise_eps.unwrap_or(0.),
        )
        .0;
    }
    let terminal_cash = if call_at_grid[m - 1].is_some() || put_at_grid[m - 1].is_some() {
        bond.coupons
            .iter()
            .filter(|c| c.payment_date == bond.redemption_date)
            .fold(principal, |cash, c| cash + c.amount)
    } else {
        cf_at_grid[m - 1]
    };

    Ok(ResolvedBondGrid {
        times: points.iter().map(|p| p.model).collect(),
        terminal_cash,
        p_ref_grid,
        p_ref_mid,
        q_surv_grid,
        cf_at_grid,
        notional_at_grid,
        call_at_grid,
        put_at_grid,
        accrued_as_of,
    })
}

fn analytical_risky_bond_core<T: Real>(
    grid: &ResolvedBondGrid<T>,
    credit_mode: LgmCallableBondCreditMode,
    recovery_rate: T,
    static_spread: T,
) -> (Vec<T>, T, T, T) {
    let (m, one_m_r) = (grid.times.len(), T::one() - recovery_rate);
    let p_num: Vec<T> = (0..m)
        .map(|k| {
            let sp = (-static_spread * grid.times[k]).exp();
            match credit_mode {
                LgmCallableBondCreditMode::StepSurvivalRecovery => grid.p_ref_grid[k] * sp,
                LgmCallableBondCreditMode::EffectiveBondDiscount => {
                    grid.p_ref_grid[k] * sp * grid.q_surv_grid[k].pow(one_m_r)
                }
            }
        })
        .collect();

    let (mut dirty, mut dur) = (T::zero(), T::zero());
    let mut uncalled = None;
    for k in 1..m {
        let discount = |cf: T| match credit_mode {
            LgmCallableBondCreditMode::StepSurvivalRecovery => cf * p_num[k] * grid.q_surv_grid[k],
            LgmCallableBondCreditMode::EffectiveBondDiscount => cf * p_num[k],
        };
        // Include the actual terminal cash directly. Subtracting the
        // original redemption from its PV can erase a much smaller call.
        let cf = if k == m - 1 && (grid.call_at_grid[k].is_some() || grid.put_at_grid[k].is_some())
        {
            uncalled = Some(dirty + discount(grid.cf_at_grid[k]));
            grid.terminal_cash
        } else {
            grid.cf_at_grid[k]
        };
        if cf.val() != 0.0 || cf.has_nonzero_derivative_lanes() {
            let pv = discount(cf);
            dirty += pv;
            dur += pv * grid.times[k];
        }
        if credit_mode == LgmCallableBondCreditMode::StepSurvivalRecovery {
            let dq = grid.q_surv_grid[k - 1] - grid.q_surv_grid[k];
            if dq.val() > 0.0 || dq.has_nonzero_derivative_lanes() {
                let tm = 0.5 * (grid.times[k - 1] + grid.times[k]);
                let pv_r = dq
                    * recovery_rate
                    * grid.notional_at_grid[k - 1]
                    * grid.p_ref_mid[k - 1]
                    * (-static_spread * tm).exp();
                dirty += pv_r;
                if let Some(value) = &mut uncalled {
                    *value += pv_r;
                }
                dur += pv_r * tm;
            }
        }
    }
    (p_num, uncalled.unwrap_or(dirty), dirty, dur)
}

fn price_on_resolved_grid<T: Real>(
    model: &LgmCallableBondModel<T>,
    config: &NumericLgmCallableBondConfig,
    ws: &RollbackWorkspace,
    grid: &ResolvedBondGrid<T>,
    recovery_rate: T,
    static_spread: T,
) -> Res<LgmCallableBondValuation<T>> {
    price_on_resolved_grid_core(model, config, ws, grid, recovery_rate, static_spread, false)
        .map(|(v, _)| v)
}

fn price_on_resolved_grid_core<T: Real>(
    model: &LgmCallableBondModel<T>,
    config: &NumericLgmCallableBondConfig,
    ws: &RollbackWorkspace,
    grid: &ResolvedBondGrid<T>,
    recovery_rate: T,
    static_spread: T,
    compute_ds: bool,
) -> Res<(LgmCallableBondValuation<T>, T)> {
    ensure!(
        fin_nonneg(recovery_rate) && recovery_rate.val() <= 1.0 && static_spread.all_lanes_finite(),
        BadIn("invalid recovery or spread")
    );
    let m = grid.times.len();
    if m <= 1 {
        let z = T::zero();
        return Ok((
            LgmCallableBondValuation {
                dirty_npv: z,
                clean_npv: z,
                accrued_interest: z,
                underlying_noncallable_dirty_npv: z,
                embedded_option_value: z,
            },
            z,
        ));
    }

    let (p_num, underlying_npv, dirty, dur) =
        analytical_risky_bond_core(grid, config.credit_mode, recovery_rate, static_spread);
    ensure!(
        underlying_npv.all_lanes_finite(),
        Num("non-finite underlying bond price")
    );
    let last = m - 1;
    let has_early_exercise = grid.call_at_grid[..last]
        .iter()
        .chain(&grid.put_at_grid[..last])
        .any(Option::is_some);
    if !has_early_exercise {
        let terminal_df = match config.credit_mode {
            LgmCallableBondCreditMode::StepSurvivalRecovery => p_num[last] * grid.q_surv_grid[last],
            LgmCallableBondCreditMode::EffectiveBondDiscount => p_num[last],
        };
        let adjustment = (grid.terminal_cash - grid.cf_at_grid[last]) * terminal_df;
        let clean = dirty - grid.accrued_as_of;
        ensure!(
            dirty.all_lanes_finite() && clean.all_lanes_finite() && adjustment.all_lanes_finite(),
            Num("non-finite bond price")
        );
        return Ok((
            LgmCallableBondValuation {
                dirty_npv: dirty,
                clean_npv: clean,
                accrued_interest: grid.accrued_as_of,
                underlying_noncallable_dirty_npv: underlying_npv,
                embedded_option_value: adjustment,
            },
            -dur,
        ));
    }

    let (n, t_max, half) = (ws.grid_size(), grid.times[m - 1], T::from_f64(0.5));
    ensure!(
        std::alloc::Layout::array::<T>(n).is_ok(),
        BadIn("state grid size overflow")
    );
    let inv_num = |t: f64, p0: T, z_g: &[T]| -> Vec<T> {
        let h_t = model.h(t);
        let loading = h_t * model.sqrt_zeta(t);
        let drift = -half * loading * loading;
        z_g.iter().map(|&z| p0 * (-h_t * z + drift).exp()).collect()
    };
    let z_last = ws.state_grid(config.rollback_method, model, t_max, t_max);
    let mut u_val: Vec<T> = inv_num(t_max, p_num[m - 1], &z_last)
        .into_iter()
        .map(|x| grid.terminal_cash * x)
        .collect();
    let mut du_val: Vec<T> = if compute_ds {
        u_val.iter().map(|&u| -u * t_max).collect()
    } else {
        Vec::new()
    };
    let mut after_disc = false;

    for k in (0..m - 1).rev() {
        let (t_to, t_from) = (grid.times[k], grid.times[k + 1]);
        let mut u_cont = ws.rollback(
            config.rollback_method,
            model,
            &u_val,
            t_from,
            t_to,
            t_max,
            after_disc,
        )?;
        let mut du_cont = if compute_ds {
            ws.rollback(
                config.rollback_method,
                model,
                &du_val,
                t_from,
                t_to,
                t_max,
                after_disc,
            )?
        } else {
            Vec::new()
        };
        after_disc = false;
        let z_k = ws.state_grid(config.rollback_method, model, t_to, t_max);

        if config.credit_mode == LgmCallableBondCreditMode::StepSurvivalRecovery {
            let (q_k, q_next) = (grid.q_surv_grid[k], grid.q_surv_grid[k + 1]);
            let (q_step, p_def) = (q_next / q_k, (q_k - q_next) / q_k);
            if p_def.val() != 0.0 || p_def.has_nonzero_derivative_lanes() {
                let tm = 0.5 * (t_to + t_from);
                let h_m = model.h(tm);
                let loading = h_m * model.sqrt_zeta(t_to);
                let drift_m = -half * loading * loading;
                let rec = p_def
                    * recovery_rate
                    * grid.notional_at_grid[k]
                    * grid.p_ref_mid[k]
                    * (-static_spread * tm).exp();
                if compute_ds {
                    for ((u_i, du_i), &z_i) in
                        u_cont.iter_mut().zip(du_cont.iter_mut()).zip(z_k.iter())
                    {
                        let rec_i = rec * (-h_m * z_i + drift_m).exp();
                        *u_i = *u_i * q_step + rec_i;
                        *du_i = *du_i * q_step - rec_i * tm;
                    }
                } else {
                    for (u_i, &z_i) in u_cont.iter_mut().zip(z_k.iter()) {
                        *u_i = *u_i * q_step + rec * (-h_m * z_i + drift_m).exp();
                    }
                }
            } else {
                for u_i in &mut u_cont {
                    *u_i *= q_step;
                }
                if compute_ds {
                    for du_i in &mut du_cont {
                        *du_i *= q_step;
                    }
                }
            }
        }

        let has_opt = grid.call_at_grid[k].is_some() || grid.put_at_grid[k].is_some();
        let has_cf = k > 0
            && (grid.cf_at_grid[k].val() != 0.0
                || grid.cf_at_grid[k].has_nonzero_derivative_lanes());
        let inv_n = (has_opt || has_cf).then(|| inv_num(t_to, p_num[k], &z_k));

        if has_opt {
            let (call_d, put_d) = (grid.call_at_grid[k], grid.put_at_grid[k]);
            if let (Some(c), Some(p)) = (call_d, put_d) {
                ensure!(p.val() <= c.val(), BadIn("put strike exceeds call strike"));
            }
            let inv = inv_n.as_ref().unwrap();
            let eps = config.smooth_exercise_eps.unwrap_or(0.);
            for j in 0..n {
                let mut v = u_cont[j] / inv[j];
                let mut vs = if compute_ds {
                    du_cont[j] / inv[j] + v * t_to
                } else {
                    T::zero()
                };
                for (strike, sign) in [(put_d, 1.), (call_d, -1.)] {
                    if let Some(k) = strike {
                        let (bounded, weight) = exercise_bound(v, k, sign, eps);
                        v = bounded;
                        if compute_ds {
                            vs *= weight;
                        }
                    }
                }
                u_cont[j] = v * inv[j];
                if compute_ds {
                    du_cont[j] = (vs - v * t_to) * inv[j];
                }
            }
            after_disc = true;
        }
        if has_cf {
            let cf_k = grid.cf_at_grid[k];
            let inv = inv_n.as_ref().unwrap();
            if compute_ds {
                for ((u_i, du_i), &in_i) in
                    u_cont.iter_mut().zip(du_cont.iter_mut()).zip(inv.iter())
                {
                    let add = cf_k * in_i;
                    *u_i += add;
                    *du_i -= add * t_to;
                }
            } else {
                for (u_i, &in_i) in u_cont.iter_mut().zip(inv.iter()) {
                    *u_i += cf_k * in_i;
                }
            }
        }
        u_val = u_cont;
        if compute_ds {
            du_val = du_cont;
        }
    }

    let dirty_npv = u_val[ws.mx];
    let clean_npv = dirty_npv - grid.accrued_as_of;
    let embedded_option_value = dirty_npv - underlying_npv;
    let dp_ds = if compute_ds { du_val[ws.mx] } else { T::zero() };
    ensure!(
        dirty_npv.all_lanes_finite()
            && clean_npv.all_lanes_finite()
            && embedded_option_value.all_lanes_finite()
            && (!compute_ds || dp_ds.all_lanes_finite()),
        Num("non-finite callable valuation")
    );
    Ok((
        LgmCallableBondValuation {
            dirty_npv,
            clean_npv,
            accrued_interest: grid.accrued_as_of,
            underlying_noncallable_dirty_npv: underlying_npv,
            embedded_option_value,
        },
        dp_ds,
    ))
}

// =============================================================================
// Public Engine & Implied Bond Spread Solver
// =============================================================================

/// Numerical 1-factor LGM callable/putable risky bond pricing engine.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericLgmCallableBondEngine<T: Real = f64> {
    pub model: LgmCallableBondModel<T>,
    pub config: NumericLgmCallableBondConfig,
}

impl<T: Real> NumericLgmCallableBondEngine<T> {
    pub fn new(model: LgmCallableBondModel<T>, config: NumericLgmCallableBondConfig) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            config.validate()?;
            Ok(Self { model, config })
        })
    }

    pub fn from_hull_white(
        mean_reversion: T,
        volatility: T,
        config: NumericLgmCallableBondConfig,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            Self::new(
                LgmCallableBondModel::hull_white_constant(mean_reversion, volatility)?,
                config,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<C: YieldTermStructure<T> + ?Sized>(
        &self,
        bond: &LgmCallableBondSpec<T>,
        as_of: Date,
        reference_curve: &C,
        curve_dc: &DayCounter,
        static_spread: T,
        credit_curve: Option<&BondCreditCurve<T>>,
        recovery_rate: T,
    ) -> Res<LgmCallableBondValuation<T>> {
        TapeScope::rollback_on_err(|| {
            let grid = build_resolved_bond_grid(
                bond,
                as_of,
                reference_curve,
                curve_dc,
                credit_curve,
                &self.config,
            )?;
            let ws = RollbackWorkspace::new(&self.config)?;
            price_on_resolved_grid(
                &self.model,
                &self.config,
                &ws,
                &grid,
                recovery_rate,
                static_spread,
            )
        })
    }
}

/// Solve for the exact static discount/OAS spread $s$ matching `target_price` (`Clean` or `Dirty`)
/// via bracketed Brent and Newton polishing in `f64`, followed by implicit differentiation.
#[allow(clippy::too_many_arguments)]
pub fn solve_implied_bond_spread<T: Real, C: YieldTermStructure<T> + ?Sized>(
    engine: &NumericLgmCallableBondEngine<T>,
    bond: &LgmCallableBondSpec<T>,
    as_of: Date,
    reference_curve: &C,
    curve_dc: &DayCounter,
    credit_curve: Option<&BondCreditCurve<T>>,
    recovery_rate: T,
    target_price: LgmCallPutPriceQuote<T>,
    spread_bracket: (f64, f64),
) -> Res<T> {
    TapeScope::rollback_on_err(|| {
        let (lo, hi) = spread_bracket;
        ensure!(
            lo.is_finite()
                && hi.is_finite()
                && lo < hi
                && target_price.value().all_lanes_finite()
                && fin_nonneg(recovery_rate)
                && recovery_rate.val() <= 1.0,
            BadIn("invalid spread bracket, target price, or recovery")
        );
        let grid_t = build_resolved_bond_grid(
            bond,
            as_of,
            reference_curve,
            curve_dc,
            credit_curve,
            &engine.config,
        )?;
        ensure!(
            grid_t.times.len() > 1,
            BadIn("bond has no future cashflows")
        );
        let target_dirty_t = target_price.to_dirty(grid_t.accrued_as_of);
        ensure!(
            fin_pos(target_dirty_t),
            BadIn("target dirty price must be positive")
        );

        let ws = RollbackWorkspace::new(&engine.config)?;
        let (m_f64, g_f64) = (engine.model.freeze_to::<f64>(), grid_t.freeze_to::<f64>());
        let (rec_f64, tgt_f64) = (recovery_rate.val(), target_dirty_t.val());
        let eval_f64 = |s: f64| -> Res<f64> {
            Ok(price_on_resolved_grid(&m_f64, &engine.config, &ws, &g_f64, rec_f64, s)?.dirty_npv)
        };
        let (f_lo, f_hi) = (eval_f64(lo)? - tgt_f64, eval_f64(hi)? - tgt_f64);
        ensure!(
            !(f_lo == 0.0 && f_hi == 0.0),
            SolveErr("flat objective on bracket")
        );
        ensure!(
            f_lo == 0. || f_hi == 0. || f_lo.is_sign_positive() != f_hi.is_sign_positive(),
            SolveErr("target price not bracketed")
        );

        let mut s_star = try_brent_solve(
            |s| {
                if s == lo {
                    Ok(f_lo)
                } else if s == hi {
                    Ok(f_hi)
                } else {
                    eval_f64(s).map(|v| v - tgt_f64)
                }
            },
            lo,
            hi,
            4. * f64::EPSILON,
            128,
            LgmCallableBondError::Math,
        )?;

        let mut dp_ds = 0.0;
        for iter in 0..4 {
            let (v, slope) = price_on_resolved_grid_core(
                &m_f64,
                &engine.config,
                &ws,
                &g_f64,
                rec_f64,
                s_star,
                true,
            )?;
            dp_ds = slope;
            ensure!(
                dp_ds.is_finite() && dp_ds != 0.,
                SolveErr("singular spread slope")
            );
            let resid = v.dirty_npv - tgt_f64;
            if iter == 3 || resid.abs() / tgt_f64 <= 4.0 * f64::EPSILON {
                break;
            }
            let cand = s_star - resid / dp_ds;
            if cand >= lo && cand <= hi && cand.is_finite() {
                s_star = cand;
            } else {
                break;
            }
        }

        let s0 = T::from_f64(s_star);
        let need_d2 = T::needs_second_order();
        let (val_t, dp_ds_t) = price_on_resolved_grid_core(
            &engine.model,
            &engine.config,
            &ws,
            &grid_t,
            recovery_rate,
            s0,
            need_d2,
        )?;
        let (f_x, f_ss) = if need_d2 {
            let p_d2 = price_on_resolved_grid(
                &engine.model.freeze_to::<Dual2<1>>(),
                &engine.config,
                &ws,
                &grid_t.freeze_to::<Dual2<1>>(),
                Dual2::from_value(rec_f64),
                Dual2::variable(s_star, 0),
            )?
            .dirty_npv;
            (dp_ds_t, p_d2.d2[0][0])
        } else {
            (T::from_f64(dp_ds), 0.0)
        };
        let residual = val_t.dirty_npv - target_dirty_t;
        ensure!(
            residual.val().abs() / tgt_f64 <= 1e-10,
            SolveErr("spread did not reprice target")
        );
        let lifted = ql_instruments::try_lift_cashflow_rate(
            s_star,
            || residual / tgt_f64,
            f_x / tgt_f64,
            f_ss / tgt_f64,
            |s| {
                let price = price_on_resolved_grid(
                    &engine.model,
                    &engine.config,
                    &ws,
                    &grid_t,
                    recovery_rate,
                    s,
                )?;
                Ok((price.dirty_npv - target_dirty_t) / tgt_f64)
            },
            |e| match e {
                ql_ad::AdError::SingularJacobian => SolveErr("singular spread slope"),
                ql_ad::AdError::NonFiniteJacobian => Num("non-finite implied spread"),
            },
        )?;
        ensure!(lifted.all_lanes_finite(), Num("non-finite implied spread"));
        Ok(lifted)
    })
}

// =============================================================================
// Multi-Issuer Risky Bond Basket: DatedBondBasket
// =============================================================================

/// Single risky bond constituent inside a [`DatedBondBasket`].
#[derive(Clone, Debug, PartialEq)]
pub struct BondBasketConstituent<T: Real = f64> {
    pub issuer_id: String,
    pub bond_id: String,
    pub weight: T,
    pub fx_rate_to_base: T,
    pub bond: LgmCallableBondSpec<T>,
    pub static_spread: T,
    pub credit_curve: Option<BondCreditCurve<T>>,
    pub recovery_rate: T,
}

/// Per-constituent valuation metrics returned inside [`BondBasketValuation`].
#[derive(Clone, Debug, PartialEq)]
pub struct BondBasketConstituentValuation<T: Real = f64> {
    pub issuer_id: String,
    pub bond_id: String,
    pub standalone_dirty_npv: T,
    pub standalone_clean_npv: T,
    pub standalone_accrued_interest: T,
    pub weighted_dirty_npv: T,
    pub weighted_clean_npv: T,
    pub spread_dv01: T,
    pub jump_to_default: T,
}

/// Aggregated valuation and risk breakdown of a [`DatedBondBasket`].
#[derive(Clone, Debug, PartialEq)]
pub struct BondBasketValuation<T: Real = f64> {
    pub total_weighted_notional: T,
    pub dirty_npv: T,
    pub clean_npv: T,
    pub accrued_interest: T,
    pub basket_spread: T,
    pub spread_dv01: T,
    pub issuer_jtd: BTreeMap<String, T>,
    pub total_jtd: T,
    pub constituents: Vec<BondBasketConstituentValuation<T>>,
}

/// Multi-issuer risky bond basket (`QuantExt::BondBasket`). Values the
/// noncallable cashflows of each constituent in the basket currency.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedBondBasket<T: Real = f64> {
    pub constituents: Vec<BondBasketConstituent<T>>,
    pub credit_mode: LgmCallableBondCreditMode,
    pub credit_steps_per_year: usize,
}

impl<T: Real> DatedBondBasket<T> {
    pub fn new(constituents: Vec<BondBasketConstituent<T>>) -> Res<Self> {
        Self::with_options(
            constituents,
            LgmCallableBondCreditMode::StepSurvivalRecovery,
            12,
        )
    }

    pub fn with_options(
        constituents: Vec<BondBasketConstituent<T>>,
        credit_mode: LgmCallableBondCreditMode,
        credit_steps_per_year: usize,
    ) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let basket = Self {
                constituents,
                credit_mode,
                credit_steps_per_year,
            };
            basket.validate()?;
            Ok(basket)
        })
    }

    fn validate(&self) -> Res<()> {
        ensure!(
            !self.constituents.is_empty() && self.credit_steps_per_year >= 1,
            BadIn("invalid basket setup")
        );
        for c in &self.constituents {
            c.bond.validate()?;
            ensure!(
                !c.issuer_id.is_empty()
                    && c.weight.all_lanes_finite()
                    && fin_pos(c.fx_rate_to_base)
                    && c.static_spread.all_lanes_finite()
                    && fin_nonneg(c.recovery_rate)
                    && c.recovery_rate.val() <= 1.0,
                BadIn("invalid bond basket constituent")
            );
        }
        Ok(())
    }

    pub fn value<C: YieldTermStructure<T> + ?Sized>(
        &self,
        as_of: Date,
        reference_curve: &C,
        curve_dc: &DayCounter,
    ) -> Res<BondBasketValuation<T>> {
        TapeScope::rollback_on_err(|| self.value_by_index(as_of, curve_dc, |_| reference_curve))
    }

    pub fn value_with_curves(
        &self,
        as_of: Date,
        reference_curves: &[&dyn YieldTermStructure<T>],
        curve_dc: &DayCounter,
    ) -> Res<BondBasketValuation<T>> {
        TapeScope::rollback_on_err(|| {
            ensure!(
                reference_curves.len() == self.constituents.len(),
                BadIn("curve count mismatch")
            );
            self.value_by_index(as_of, curve_dc, |i| reference_curves[i])
        })
    }

    fn value_by_index<'a, C: YieldTermStructure<T> + ?Sized + 'a>(
        &self,
        as_of: Date,
        curve_dc: &DayCounter,
        curve_for: impl Fn(usize) -> &'a C,
    ) -> Res<BondBasketValuation<T>> {
        self.validate()?;
        let grid_cfg = NumericLgmCallableBondConfig {
            credit_mode: self.credit_mode,
            credit_steps_per_year: self.credit_steps_per_year,
            ..NumericLgmCallableBondConfig::default()
        };
        let (mut total_notl, mut total_dirty, mut total_clean, mut total_acc) =
            (T::zero(), T::zero(), T::zero(), T::zero());
        let (mut total_dv01, mut total_jtd) = (T::zero(), T::zero());
        let mut issuer_jtd: BTreeMap<String, T> = BTreeMap::new();
        let mut out = Vec::with_capacity(self.constituents.len());

        for (idx, c) in self.constituents.iter().enumerate() {
            let mut plain = c.bond.clone();
            plain.call_put_events.clear();
            let grid = build_resolved_bond_grid(
                &plain,
                as_of,
                curve_for(idx),
                curve_dc,
                c.credit_curve.as_ref(),
                &grid_cfg,
            )?;
            let (_, _, dirty_i, dur_i) = analytical_risky_bond_core(
                &grid,
                self.credit_mode,
                c.recovery_rate,
                c.static_spread,
            );
            let (acc_i, clean_i) = (grid.accrued_as_of, dirty_i - grid.accrued_as_of);
            let scale = c.weight * c.fx_rate_to_base;
            let (w_dirty, w_clean, dv01_i) =
                (scale * dirty_i, scale * clean_i, scale * dur_i * 1e-4);
            let is_matured = grid.times.len() <= 1;
            let active_notl = if is_matured {
                T::zero()
            } else {
                grid.notional_at_grid[0]
            };
            let jtd_i = if is_matured {
                T::zero()
            } else {
                scale * (dirty_i - c.recovery_rate * active_notl)
            };

            total_notl += scale * active_notl;
            total_dirty += w_dirty;
            total_clean += w_clean;
            total_acc += scale * acc_i;
            total_dv01 += dv01_i;
            total_jtd += jtd_i;
            issuer_jtd
                .entry(c.issuer_id.clone())
                .and_modify(|e| *e += jtd_i)
                .or_insert(jtd_i);
            out.push(BondBasketConstituentValuation {
                issuer_id: c.issuer_id.clone(),
                bond_id: c.bond_id.clone(),
                standalone_dirty_npv: dirty_i,
                standalone_clean_npv: clean_i,
                standalone_accrued_interest: acc_i,
                weighted_dirty_npv: w_dirty,
                weighted_clean_npv: w_clean,
                spread_dv01: dv01_i,
                jump_to_default: jtd_i,
            });
        }

        let basket_spread = if total_dv01.val() != 0. {
            out.iter()
                .zip(&self.constituents)
                .fold(T::zero(), |sum, (v, c)| {
                    sum + (v.spread_dv01 / total_dv01) * c.static_spread
                })
        } else {
            T::zero()
        };
        ensure!(
            total_dirty.all_lanes_finite()
                && total_notl.all_lanes_finite()
                && total_acc.all_lanes_finite()
                && issuer_jtd.values().all(Real::all_lanes_finite)
                && total_clean.all_lanes_finite()
                && basket_spread.all_lanes_finite()
                && total_dv01.all_lanes_finite()
                && total_jtd.all_lanes_finite(),
            Num("non-finite bond basket valuation")
        );
        Ok(BondBasketValuation {
            total_weighted_notional: total_notl,
            dirty_npv: total_dirty,
            clean_npv: total_clean,
            accrued_interest: total_acc,
            basket_spread,
            spread_dv01: total_dv01,
            issuer_jtd,
            total_jtd,
            constituents: out,
        })
    }
}
