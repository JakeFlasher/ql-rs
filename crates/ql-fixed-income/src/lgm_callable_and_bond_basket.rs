//! Numerical 1-factor LGM callable/putable risky bond pricing (`QuantExt::NumericLgmCallableBondEngine`,
//! `QuantExt::EffectiveBondDiscountCurve`), IFT-differentiable implied bond spread solver
//! (`solve_implied_bond_spread`), and multi-issuer risky bond basket aggregation (`DatedBondBasket`).
//!
//! Generic over `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`) with `TapeScope::rollback_on_err`.

use crate::dated_bond_option::DatedBondTerms;
use crate::dated_bond_trs_and_repo::BondCreditCurve;
use ql_ad::{Dual2, Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::ou_moments::decay_ratio;
use ql_math::quadrature_ode::{GaussianQuadratureRule, probabilist_gauss_hermite};
use ql_math::{brent_solve, solve_tridiagonal};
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
    let t = dc.year_fraction(a, b, None, None);
    ensure!(t.is_finite() && t >= 0.0, BadDate("invalid year fraction"));
    Ok(t)
}
#[inline]
fn smooth_or_exact_max<T: Real>(a: T, b: T, eps: Option<f64>) -> T {
    match eps {
        Some(e) if e > 0.0 => crate::smooth_max(a, b, T::from_f64(e * e)),
        _ => a.max_val(b),
    }
}
#[inline]
fn smooth_or_exact_min<T: Real>(a: T, b: T, eps: Option<f64>) -> T {
    match eps {
        Some(e) if e > 0.0 => crate::smooth_min(a, b, T::from_f64(e * e)),
        _ => a.min_val(b),
    }
}
#[inline]
fn apply_put_jet<T: Real>(v: T, vs: T, pk: T, eps: Option<f64>) -> (T, T) {
    match eps {
        Some(e) if e > 0.0 => {
            let d = v - pk;
            let r = (d * d + e * e).sqrt();
            ((v + pk + r) * 0.5, vs * ((T::one() + d / r) * 0.5))
        }
        _ => {
            if v.val() >= pk.val() {
                (v, vs)
            } else {
                (pk, T::zero())
            }
        }
    }
}
#[inline]
fn apply_call_jet<T: Real>(v: T, vs: T, ck: T, eps: Option<f64>) -> (T, T) {
    match eps {
        Some(e) if e > 0.0 => {
            let d = v - ck;
            let r = (d * d + e * e).sqrt();
            ((v + ck - r) * 0.5, vs * ((T::one() - d / r) * 0.5))
        }
        _ => {
            if v.val() <= ck.val() {
                (v, vs)
            } else {
                (ck, T::zero())
            }
        }
    }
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
        let s = self.segment_at(t);
        let dt = t - s.start;
        s.h_start + s.hprime_start * decay_ratio(s.kappa * dt) * dt
    }

    /// Evaluates cumulative state variance $\zeta(t) = \int_0^t \alpha(u)^2\,du$ for $t \ge 0$.
    #[inline]
    pub fn zeta(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let s = self.segment_at(t);
        let dt = t - s.start;
        s.zeta_start + s.alpha_start * s.alpha_start * decay_ratio(-s.kappa * (2.0 * dt)) * dt
    }

    /// Evaluates $\sqrt{\zeta(t)}$ safely for $\zeta(t) \ge 0$.
    #[inline]
    pub fn sqrt_zeta(&self, t: f64) -> T {
        let z = self.zeta(t);
        if z.val() <= 0.0 { T::zero() } else { z.sqrt() }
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
        });
        if m < times.len() {
            let dt = times[m] - start;
            h_c += hp_c * decay_ratio(kappa * dt) * dt;
            z_c += alpha_start * alpha_start * decay_ratio(-kappa * (2.0 * dt)) * dt;
            hp_c *= (-kappa * dt).exp();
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
            ensure!(
                fin_pos(notional) && fin_nonneg(redemption_amount),
                BadIn("invalid notional/redemption")
            );
            for c in &coupons {
                ensure!(
                    c.accrual_start < c.accrual_end
                        && c.payment_date > c.accrual_start
                        && c.payment_date <= redemption_date,
                    BadDate("invalid coupon dates")
                );
                ensure!(
                    fin_nonneg(c.amount) && fin_pos(c.notional),
                    BadIn("invalid coupon amount/notional")
                );
            }
            for ev in &call_put_events {
                ensure!(
                    ev.start_date <= ev.end_date && ev.end_date <= redemption_date,
                    BadDate("invalid call/put dates")
                );
                ensure!(
                    fin_nonneg(ev.strike.value()),
                    BadIn("invalid call/put strike")
                );
            }
            Ok(Self {
                coupons,
                redemption_date,
                redemption_amount,
                notional,
                coupon_dc,
                call_put_events,
            })
        })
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
            let sched = ScheduleBuilder::new(
                effective_date,
                maturity_date,
                Period::from(frequency),
                calendar,
            )
            .convention(bdc)
            .termination_convention(bdc)
            .rule(DateGenerationRule::Backward)
            .try_build()?;
            let dates = sched.dates();
            ensure!(dates.len() >= 2, BadDate("schedule needs >= 2 dates"));
            let mut coupons = Vec::with_capacity(dates.len() - 1);
            for w in dates.windows(2) {
                let tau = coupon_dc.year_fraction(w[0], w[1], Some(w[0]), Some(w[1]));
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
            if date >= self.redemption_date {
                return Ok(T::zero());
            }
            let mut acc = T::zero();
            for c in &self.coupons {
                if date > c.accrual_start && date < c.accrual_end {
                    let (s, e) = (c.accrual_start, c.accrual_end);
                    let full = self.coupon_dc.year_fraction(s, e, Some(s), Some(e));
                    let part = self.coupon_dc.year_fraction(s, date, Some(s), Some(e));
                    ensure!(
                        full.is_finite() && full > 0.0 && part.is_finite() && part >= 0.0,
                        BadDate("invalid accrued dc")
                    );
                    acc += c.amount * (part / full);
                } else if date >= c.accrual_end && date < c.payment_date {
                    acc += c.amount;
                }
            }
            Ok(acc)
        })
    }
}

fn accrued_at_fractional_day<T: Real>(bond: &LgmCallableBondSpec<T>, day_f: f64) -> Res<T> {
    if day_f >= (bond.redemption_date.days() as f64) - 1e-9 {
        return Ok(T::zero());
    }
    let mut acc = T::zero();
    for c in &bond.coupons {
        let (s, e, p) = (c.accrual_start, c.accrual_end, c.payment_date);
        let (sd, ed, pd) = (s.days() as f64, e.days() as f64, p.days() as f64);
        if day_f > sd + 1e-9 && day_f < ed - 1e-9 {
            let full = bond.coupon_dc.year_fraction(s, e, Some(s), Some(e));
            ensure!(
                full.is_finite() && full > 0.0,
                BadDate("invalid accrued dc")
            );
            let n_lo = (day_f.floor() as i32).clamp(s.days(), e.days() - 1);
            let frac = (day_f - n_lo as f64).clamp(0.0, 1.0);
            let part_lo = if n_lo <= s.days() {
                0.0
            } else {
                bond.coupon_dc
                    .year_fraction(s, Date::from_days(n_lo), Some(s), Some(e))
            };
            let part = if frac <= 1e-12 {
                part_lo
            } else {
                let part_hi = if n_lo + 1 >= e.days() {
                    full
                } else {
                    bond.coupon_dc
                        .year_fraction(s, Date::from_days(n_lo + 1), Some(s), Some(e))
                };
                part_lo + frac * (part_hi - part_lo)
            };
            ensure!(
                part.is_finite() && part >= 0.0,
                BadDate("invalid accrued dc")
            );
            acc += c.amount * (part / full);
        } else if day_f >= ed - 1e-9 && day_f < pd - 1e-9 {
            acc += c.amount;
        }
    }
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
        let (zeta1, zeta0) = (model.zeta(t1), model.zeta(t0));
        let dzeta = zeta1 - zeta0;
        if zeta1.val() <= 0.0 || dzeta.val() <= 0.0 {
            return Ok(if t0 <= 1e-14 {
                vec![values[self.mx]; n]
            } else {
                values.to_vec()
            });
        }

        if method == LgmCallableBondRollbackMethod::GaussHermiteConvolution {
            let dx1 = model.sqrt_zeta(t1) / (self.nx as f64);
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
            let (step_r, grid_r) = (
                dzeta.sqrt() / dx1,
                (model.sqrt_zeta(t0) / (self.nx as f64)) / dx1,
            );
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

        let zeta_max = model.zeta(t_max);
        if zeta_max.val() <= 0.0 {
            return Ok(vec![values[self.mx]; n]);
        }
        let dtau = dzeta / zeta_max;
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

fn eval_curve_df_rel<T: Real, C: YieldTermStructure<T> + ?Sized>(
    curve: &C,
    t_asof: f64,
    df_asof: T,
    t_rel: f64,
) -> Res<T> {
    let t = t_asof + t_rel;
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

fn credit_meta<T: Real>(cc: &BondCreditCurve<T>) -> (Date, &DayCounter) {
    match cc {
        BondCreditCurve::FlatHazardRate {
            reference_date,
            day_counter,
            ..
        }
        | BondCreditCurve::PiecewiseHazardRate {
            reference_date,
            day_counter,
            ..
        }
        | BondCreditCurve::SurvivalProbabilities {
            reference_date,
            day_counter,
            ..
        } => (*reference_date, day_counter),
    }
}

fn eval_survival_at_time<T: Real>(
    credit: Option<&BondCreditCurve<T>>,
    t_asof: f64,
    q_asof: T,
    t_rel: f64,
) -> Res<T> {
    let Some(cc) = credit else {
        return Ok(T::one());
    };
    let t = t_asof + t_rel;
    ensure!(t.is_finite() && t >= 0.0, BadDate("negative credit time"));
    let q = match cc {
        BondCreditCurve::FlatHazardRate { hazard_rate, .. } => (-(*hazard_rate) * t).exp(),
        BondCreditCurve::PiecewiseHazardRate {
            times,
            hazard_rates,
            ..
        } => {
            let (mut cum, mut prev) = (T::zero(), 0.0);
            for (&ti, &hi) in times.iter().zip(hazard_rates) {
                let dt = t.min(ti) - prev;
                if dt > 0.0 {
                    cum += hi * dt;
                    prev = t.min(ti);
                }
            }
            if t > prev {
                cum += *hazard_rates.last().ok_or(BadIn("empty hazard curve"))? * (t - prev);
            }
            (-cum).exp()
        }
        BondCreditCurve::SurvivalProbabilities {
            times: ts,
            survival_probs: sp,
            ..
        } => {
            if t == 0.0 {
                T::one()
            } else {
                let n = ts.len();
                let log_s = if t <= ts[0] {
                    sp[0].ln() * (t / ts[0])
                } else if t >= ts[n - 1] {
                    let slope = if n == 1 {
                        sp[0].ln() / ts[0]
                    } else {
                        (sp[n - 1].ln() - sp[n - 2].ln()) / (ts[n - 1] - ts[n - 2])
                    };
                    sp[n - 1].ln() + slope * (t - ts[n - 1])
                } else {
                    let i = ts.partition_point(|&x| x <= t).saturating_sub(1);
                    let (l, r) = (sp[i].ln(), sp[i + 1].ln());
                    l + (r - l) * ((t - ts[i]) / (ts[i + 1] - ts[i]))
                };
                log_s.exp()
            }
        }
    };
    let rel = q / q_asof;
    ensure!(
        fin_pos(rel) && rel.val() <= 1.0 + 1e-12,
        Num("survival probability")
    );
    Ok(rel)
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
    let t_asof_ref = nonneg_yf(curve_dc, reference_curve.reference_date(), as_of)?;
    let df_asof = if t_asof_ref == 0.0 {
        T::one()
    } else {
        reference_curve.discount_factor(t_asof_ref)
    };
    ensure!(fin_pos(df_asof), Num("df_asof"));

    let (t_asof_cr, q_asof) = if let Some(cc) = credit_curve {
        cc.validate()
            .map_err(|_| BadIn("invalid credit survival curve"))?;
        let (cr_ref, cr_dc) = credit_meta(cc);
        let t0 = nonneg_yf(cr_dc, cr_ref, as_of)?;
        (t0, eval_survival_at_time(Some(cc), t0, T::one(), 0.0)?)
    } else {
        (0.0, T::one())
    };

    let t_rel = |d: Date| -> Res<f64> {
        let t = curve_dc.year_fraction(as_of, d, None, None);
        ensure!(t.is_finite(), BadDate("non-finite year fraction"));
        Ok(t)
    };
    let accrued_as_of = bond.accrued_interest_at(as_of)?;
    let t_red = t_rel(bond.redemption_date)?;
    if t_red <= 0.0 {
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

    let mut raw_pts = vec![(0.0, as_of), (t_red, bond.redemption_date)];
    let mut coupon_times = Vec::with_capacity(bond.coupons.len());
    for c in &bond.coupons {
        let (ts, te, tp) = (
            t_rel(c.accrual_start)?,
            t_rel(c.accrual_end)?,
            t_rel(c.payment_date)?,
        );
        coupon_times.push((ts, te, tp, c.amount, c.notional));
        if tp > 0.0 {
            raw_pts.push((tp, c.payment_date));
        }
        if c.payment_date > c.accrual_end && te > 0.0 {
            raw_pts.push((te, c.accrual_end));
        }
    }

    let mut resolved_events = Vec::new();
    let mut has_american = false;
    for ev in &bond.call_put_events {
        let te_raw = t_rel(ev.end_date)?;
        if te_raw < -1e-12 {
            continue;
        }
        let (start_d, end_d) = (ev.start_date.max(as_of), ev.end_date.max(as_of));
        let (ts, te) = (t_rel(start_d)?.max(0.0), t_rel(end_d)?.max(0.0));
        raw_pts.extend([(ts, start_d), (te, end_d)]);
        if ev.end_date > ev.start_date && te > ts + 1e-12 {
            has_american = true;
        }
        resolved_events.push((ts, te, ev.is_call, ev.strike));
    }

    let need_credit = credit_curve.is_some()
        && config.credit_mode == LgmCallableBondCreditMode::StepSurvivalRecovery;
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

    raw_pts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    raw_pts.dedup_by(|b, a| (b.0 - a.0).abs() <= 1e-11);
    let mut times = Vec::with_capacity(raw_pts.len() * 2);
    let mut grid_dates: Vec<(f64, Option<Date>)> = Vec::with_capacity(raw_pts.len() * 2);
    times.push(raw_pts[0].0);
    grid_dates.push((raw_pts[0].1.days() as f64, Some(raw_pts[0].1)));
    for w in raw_pts.windows(2) {
        let dt = w[1].0 - w[0].0;
        if steps_yr > 0 && dt > 1e-11 {
            let n_sub = ((dt * steps_yr as f64).ceil() as usize).max(1);
            ensure!(
                std::alloc::Layout::array::<(f64, Option<Date>)>(n_sub).is_ok(),
                BadIn("time grid size overflow")
            );
            let (d0, d1) = (w[0].1.days() as f64, w[1].1.days() as f64);
            for j in 1..n_sub {
                let alpha = (j as f64) / (n_sub as f64);
                times.push(w[0].0 + dt * alpha);
                grid_dates.push((d0 + (d1 - d0) * alpha, None));
            }
        }
        times.push(w[1].0);
        grid_dates.push((w[1].1.days() as f64, Some(w[1].1)));
    }

    let m = times.len();
    let mut p_ref_grid = Vec::with_capacity(m);
    let mut q_surv_grid = Vec::with_capacity(m);
    for &t in &times {
        p_ref_grid.push(eval_curve_df_rel(reference_curve, t_asof_ref, df_asof, t)?);
        q_surv_grid.push(eval_survival_at_time(credit_curve, t_asof_cr, q_asof, t)?);
    }
    let mut p_ref_mid = Vec::with_capacity(m - 1);
    for w in times.windows(2) {
        p_ref_mid.push(eval_curve_df_rel(
            reference_curve,
            t_asof_ref,
            df_asof,
            0.5 * (w[0] + w[1]),
        )?);
    }

    let find_idx = |target: f64| -> usize {
        let p = times.partition_point(|&x| x < target);
        if p == 0 {
            0
        } else if p >= m {
            m - 1
        } else if (times[p] - target).abs() < (times[p - 1] - target).abs() {
            p
        } else {
            p - 1
        }
    };
    let mut cf_at_grid = vec![T::zero(); m];
    cf_at_grid[find_idx(t_red)] += bond.redemption_amount;
    for &(_, _, tp, amt, _) in &coupon_times {
        if tp > 1e-11 {
            cf_at_grid[find_idx(tp)] += amt;
        }
    }

    let mut notional_at_grid = vec![bond.notional; m];
    for (k, &t) in times.iter().enumerate() {
        let mut found = false;
        for &(ts, te, _, _, notl) in &coupon_times {
            if t >= ts - 1e-11 && t < te - 1e-11 {
                notional_at_grid[k] = notl;
                found = true;
                break;
            }
        }
        if !found {
            for &(_, te, tp, _, notl) in &coupon_times {
                if t >= te - 1e-11 && t < tp - 1e-11 {
                    notional_at_grid[k] = notl;
                    break;
                }
            }
        }
    }

    let mut acc_cache: Vec<Option<T>> = vec![None; m];
    let mut accrued_for = |k: usize| -> Res<T> {
        if let Some(a) = acc_cache[k] {
            return Ok(a);
        }
        let a = if k == 0 {
            accrued_as_of
        } else if let Some(date) = grid_dates[k].1 {
            bond.accrued_interest_at(date)?
        } else {
            accrued_at_fractional_day(bond, grid_dates[k].0)?
        };
        acc_cache[k] = Some(a);
        Ok(a)
    };

    let (mut call_at_grid, mut put_at_grid): (Vec<Option<T>>, Vec<Option<T>>) =
        (vec![None; m], vec![None; m]);
    for &(ts, te, is_call, strike) in &resolved_events {
        let is_amer = te > ts + 1e-11;
        for (k, &t) in times.iter().enumerate() {
            if if is_amer {
                t >= ts - 1e-11 && t <= te + 1e-11
            } else {
                (t - ts).abs() <= 1e-11
            } {
                let dirty_k = match strike {
                    LgmCallPutPriceQuote::Clean(v) => v + accrued_for(k)?,
                    LgmCallPutPriceQuote::Dirty(v) => v,
                };
                if is_call {
                    call_at_grid[k] = Some(match call_at_grid[k] {
                        Some(prev) => prev.min_val(dirty_k),
                        None => dirty_k,
                    });
                } else {
                    put_at_grid[k] = Some(match put_at_grid[k] {
                        Some(prev) => prev.max_val(dirty_k),
                        None => dirty_k,
                    });
                }
            }
        }
    }

    // Redemption-day exercise replaces principal, leaving the final coupon payable.
    let mut principal = bond.redemption_amount;
    if let Some(put) = put_at_grid[m - 1] {
        principal = smooth_or_exact_max(principal, put, config.smooth_exercise_eps);
    }
    if let Some(call) = call_at_grid[m - 1] {
        ensure!(
            put_at_grid[m - 1].is_none_or(|p| p.val() <= call.val() + 1e-12),
            BadIn("put strike exceeds call strike")
        );
        principal = smooth_or_exact_min(principal, call, config.smooth_exercise_eps);
    }
    let terminal_cash = if call_at_grid[m - 1].is_some() || put_at_grid[m - 1].is_some() {
        coupon_times
            .iter()
            .filter(|&&(_, _, tp, _, _)| tp > 1e-11 && find_idx(tp) == m - 1)
            .fold(principal, |cash, &(_, _, _, amount, _)| cash + amount)
    } else {
        cf_at_grid[m - 1]
    };

    Ok(ResolvedBondGrid {
        times,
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
) -> (Vec<T>, T, T) {
    let (m, one_m_r) = (grid.times.len(), T::one() - recovery_rate);
    let p_num: Vec<T> = (0..m)
        .map(|k| {
            let sp = (-static_spread * grid.times[k]).exp();
            match credit_mode {
                LgmCallableBondCreditMode::StepSurvivalRecovery => grid.p_ref_grid[k] * sp,
                LgmCallableBondCreditMode::EffectiveBondDiscount => {
                    let q = grid.q_surv_grid[k];
                    let qp = if (q.val() - 1.0).abs() <= 1e-15 && !q.has_nonzero_derivative_lanes()
                    {
                        T::one()
                    } else {
                        q.pow(one_m_r)
                    };
                    grid.p_ref_grid[k] * sp * qp
                }
            }
        })
        .collect();

    let (mut dirty, mut dur) = (T::zero(), T::zero());
    for k in 1..m {
        let cf = grid.cf_at_grid[k];
        if cf.val() != 0.0 || cf.has_nonzero_derivative_lanes() {
            let pv = match credit_mode {
                LgmCallableBondCreditMode::StepSurvivalRecovery => {
                    cf * p_num[k] * grid.q_surv_grid[k]
                }
                LgmCallableBondCreditMode::EffectiveBondDiscount => cf * p_num[k],
            };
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
                dur += pv_r * tm;
            }
        }
    }
    (p_num, dirty, dur)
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

    let (p_num, underlying_npv, dur) =
        analytical_risky_bond_core(grid, config.credit_mode, recovery_rate, static_spread);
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
        let dirty = underlying_npv + adjustment;
        let clean = dirty - grid.accrued_as_of;
        ensure!(
            dirty.all_lanes_finite() && clean.all_lanes_finite(),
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
            -dur - adjustment * grid.times[last],
        ));
    }

    let (n, t_max, half) = (ws.grid_size(), grid.times[m - 1], T::from_f64(0.5));
    ensure!(
        std::alloc::Layout::array::<T>(n).is_ok(),
        BadIn("state grid size overflow")
    );
    let inv_num = |t: f64, p0: T, z_g: &[T]| -> Vec<T> {
        let h_t = model.h(t);
        let drift = -half * h_t * h_t * model.zeta(t);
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
                let drift_m = -half * h_m * h_m * model.zeta(t_to);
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
                ensure!(
                    p.val() <= c.val() + 1e-12,
                    BadIn("put strike exceeds call strike")
                );
            }
            let inv = inv_n.as_ref().unwrap();
            if compute_ds {
                for j in 0..n {
                    let inv_j = inv[j];
                    let mut v = u_cont[j] / inv_j;
                    let mut vs = du_cont[j] / inv_j + v * t_to;
                    if let Some(pk) = put_d {
                        (v, vs) = apply_put_jet(v, vs, pk, config.smooth_exercise_eps);
                    }
                    if let Some(ck) = call_d {
                        (v, vs) = apply_call_jet(v, vs, ck, config.smooth_exercise_eps);
                    }
                    u_cont[j] = v * inv_j;
                    du_cont[j] = (vs - v * t_to) * inv_j;
                }
            } else {
                for j in 0..n {
                    let mut v = u_cont[j] / inv[j];
                    if let Some(pk) = put_d {
                        v = smooth_or_exact_max(v, pk, config.smooth_exercise_eps);
                    }
                    if let Some(ck) = call_d {
                        v = smooth_or_exact_min(v, ck, config.smooth_exercise_eps);
                    }
                    u_cont[j] = v * inv[j];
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
/// via bracketed Brent + Newton polishing in `f64` and a 1-step AD IFT tangent update.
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
        ensure!(f_lo * f_hi <= 0.0, SolveErr("target price not bracketed"));

        let mut s_star = if f_lo == 0.0 {
            lo
        } else if f_hi == 0.0 {
            hi
        } else {
            let mut err = None;
            let root = brent_solve(
                |s| {
                    if s == lo {
                        return f_lo;
                    }
                    if s == hi {
                        return f_hi;
                    }
                    match eval_f64(s) {
                        Ok(v) => v - tgt_f64,
                        Err(e) => {
                            err = Some(e);
                            f64::NAN
                        }
                    }
                },
                lo,
                hi,
                4.0 * f64::EPSILON,
                128,
            )?;
            if let Some(e) = err {
                return Err(e);
            }
            root
        };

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
                dp_ds.is_finite() && dp_ds.abs() > 1e-16 * tgt_f64.max(1.0),
                SolveErr("singular spread slope")
            );
            let resid = v.dirty_npv - tgt_f64;
            if iter == 3 || resid.abs() <= 4.0 * f64::EPSILON * tgt_f64.max(1.0) {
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
        let lifted =
            ql_ad::try_ift_lift_1d(s_star, |_| val_t.dirty_npv - target_dirty_t, f_x, f_ss)
                .map_err(|e| match e {
                    ql_ad::AdError::SingularJacobian => SolveErr("singular spread slope"),
                    ql_ad::AdError::NonFiniteJacobian => Num("non-finite implied spread"),
                })?;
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

/// Multi-issuer risky bond basket (`QuantExt::BondBasket`).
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
            ensure!(
                !constituents.is_empty() && credit_steps_per_year >= 1,
                BadIn("invalid basket setup")
            );
            for c in &constituents {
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
            Ok(Self {
                constituents,
                credit_mode,
                credit_steps_per_year,
            })
        })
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
        let grid_cfg = NumericLgmCallableBondConfig {
            credit_mode: self.credit_mode,
            credit_steps_per_year: self.credit_steps_per_year,
            ..NumericLgmCallableBondConfig::default()
        };
        let (mut total_notl, mut total_dirty, mut total_clean, mut total_acc) =
            (T::zero(), T::zero(), T::zero(), T::zero());
        let (mut total_dv01, mut spread_num, mut total_jtd) = (T::zero(), T::zero(), T::zero());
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
            let (_, dirty_i, dur_i) = analytical_risky_bond_core(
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
            spread_num += dv01_i * c.static_spread;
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

        let basket_spread = if total_dv01.val().abs() > 1e-18 {
            spread_num / total_dv01
        } else {
            T::zero()
        };
        ensure!(
            total_dirty.all_lanes_finite()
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
