//! Finite-difference swaption pricing engines:
//! - [`FdHullWhiteSwaptionEngine`]: 1D Crank–Nicolson / θ-scheme with optional Rannacher
//!   implicit-Euler damping steps on `FdmSimpleProcess1dMesher`, supporting European, Bermudan,
//!   and American exercise over dated swap schedules under constant [`HullWhite1F`] and
//!   piecewise-parameter [`DatedGsrModel`] (`QuantLib::FdHullWhiteSwaptionEngine`).
//! - [`FdG2SwaptionEngine`]: 2D Hundsdorfer–Verwer / Douglas / Craig–Sneyd ADI solver with
//!   optional Rannacher implicit BiCGStab damping steps on 2D `FdmSimpleProcess1dMesher`,
//!   supporting European and Bermudan dated swaptions under [`G2PlusPlus`]
//!   (`QuantLib::FdG2SwaptionEngine`).

use crate::g2::decay_ratio;
use crate::{
    CashAnnuityModel, DatedBermudanSwaption, DatedEuropeanSwaption, DatedGsrError, DatedGsrModel,
    DatedSwaptionSettlement, G2PlusPlus, HwExerciseRight,
};
use ql_ad::Real;
use ql_curves::{CashflowDiscount, DatedCashflowError, RateIndexError, YieldTermStructure};
use ql_instruments::{DatedIborSwap, IndexMarket, SwapType};
use ql_math::{
    Interpolator1D, MathError, NaturalCubicSpline, solve_tridiagonal, try_inv_norm_cdf_f64,
};
use ql_models::HullWhite1F;
use ql_time::{Date, DayCounter, Frequency, Period};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum FdSwaptionError {
    #[error("invalid swaption exercise, swap schedule, model parameters, or FD grid settings")]
    InvalidTerms,
    #[error("ParYield cash-settled swaptions are not priced with affine FD swaption engines")]
    UnsupportedParYieldSettlement,
    #[error("non-positive cash-settled IRR par-yield domain (1 + S / nu <= 0)")]
    InvalidIrrDomain,
    #[error("invalid or nonmonotone exercise or swap date relative to reference date")]
    InvalidClock,
    #[error("non-finite PDE state, operator stencil, or interpolated swaption value")]
    Numerical,
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Gsr(#[from] DatedGsrError),
    #[error(transparent)]
    Math(#[from] MathError),
}

/// Time-stepping scheme descriptor matching `QuantLib::FdmSchemeDesc`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FdSwaptionScheme {
    /// Crank–Nicolson / 1D Douglas ($\theta = 0.5$, default for [`FdHullWhiteSwaptionEngine`]).
    CrankNicolson,
    /// Fully implicit backward Euler ($\theta = 1.0$).
    ImplicitEuler,
    /// Generalized $\theta$-scheme / 2D Douglas ADI (`theta` $\in (0, 1]$).
    Douglas { theta: f64 },
    /// Craig–Sneyd 2D ADI ($\theta = 0.5, \mu = 0.5$).
    CraigSneyd,
    /// Modified Craig–Sneyd 2D ADI ($\theta = 1/3, \mu = 1/3$).
    ModifiedCraigSneyd,
    /// Hundsdorfer–Verwer 2D ADI ($\theta = \frac{1}{2} + \frac{\sqrt{3}}{6}, \mu = \frac{1}{2}$,
    /// default for [`FdG2SwaptionEngine`]).
    Hundsdorfer,
    /// Modified Hundsdorfer–Verwer 2D ADI ($\theta = 1 - \frac{\sqrt{2}}{2}, \mu = \frac{1}{2}$).
    ModifiedHundsdorfer,
    /// Custom Hundsdorfer–Verwer parameters $(\theta, \mu)$.
    CustomHundsdorfer { theta: f64, mu: f64 },
}

impl FdSwaptionScheme {
    fn theta_and_mu(self) -> Result<(f64, f64, bool), FdSwaptionError> {
        let out = match self {
            Self::CrankNicolson => (0.5, 0.0, false),
            Self::ImplicitEuler => (1.0, 0.0, false),
            Self::Douglas { theta } => {
                if !theta.is_finite() || !(0.0..=1.0).contains(&theta) || theta == 0.0 {
                    return Err(FdSwaptionError::InvalidTerms);
                }
                (theta, 0.0, false)
            }
            Self::CraigSneyd => (0.5, 0.5, false),
            Self::ModifiedCraigSneyd => (1.0 / 3.0, 1.0 / 3.0, false),
            Self::Hundsdorfer => (0.5 + 3.0_f64.sqrt() / 6.0, 0.5, true),
            Self::ModifiedHundsdorfer => (1.0 - 2.0_f64.sqrt() * 0.5, 0.5, true),
            Self::CustomHundsdorfer { theta, mu } => {
                if !theta.is_finite()
                    || !mu.is_finite()
                    || !(0.0..=1.0).contains(&theta)
                    || theta == 0.0
                    || !(0.0..=1.0).contains(&mu)
                {
                    return Err(FdSwaptionError::InvalidTerms);
                }
                (theta, mu, true)
            }
        };
        Ok(out)
    }
}

/// Dated swaption exercise style for finite-difference swaption engines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FdSwaptionExercise {
    /// Single exercise on `Date`.
    European(Date),
    /// Discrete Bermudan exercise on strictly increasing `Vec<Date>`.
    Bermudan(Vec<Date>),
    /// Continuous American whole-period exercise on `[start, end]` (`FdmAmericanStepCondition`).
    American { start: Date, end: Date },
}

// =============================================================================
// Shared 1D Quantile Mesher & Non-Uniform Difference Operators
// =============================================================================

/// Non-uniform 1D spatial mesh matching `QuantLib::FdmSimpleProcess1dMesher(size, ou, maturity, 1, invEps)`.
struct Fdm1dQuantileMesher {
    locations: Vec<f64>,
    d1_lower: Vec<f64>,
    d1_diag: Vec<f64>,
    d1_upper: Vec<f64>,
    d2_lower: Vec<f64>,
    d2_diag: Vec<f64>,
    d2_upper: Vec<f64>,
}

impl Fdm1dQuantileMesher {
    fn new(size: usize, terminal_std_dev: f64, inv_eps: f64) -> Result<Self, FdSwaptionError> {
        if size < 3 || !terminal_std_dev.is_finite() || terminal_std_dev < 0.0 {
            return Err(FdSwaptionError::InvalidTerms);
        }
        if !inv_eps.is_finite() || inv_eps <= 0.0 || inv_eps >= 0.5 {
            return Err(FdSwaptionError::InvalidTerms);
        }
        let sd = terminal_std_dev.max(1e-7);
        let q_min = (sd * try_inv_norm_cdf_f64(inv_eps)?).min(0.0);
        let q_max = (sd * try_inv_norm_cdf_f64(1.0 - inv_eps)?).max(0.0);
        let dp = (1.0 - 2.0 * inv_eps) / (size - 1) as f64;

        let mut locations = Vec::with_capacity(size);
        locations.push(q_min);
        for i in 1..size - 1 {
            let p = inv_eps + (i as f64) * dp;
            locations.push(sd * try_inv_norm_cdf_f64(p)?);
        }
        locations.push(q_max);

        let mut d1_lower = vec![0.0; size];
        let mut d1_diag = vec![0.0; size];
        let mut d1_upper = vec![0.0; size];
        let mut d2_lower = vec![0.0; size];
        let mut d2_diag = vec![0.0; size];
        let mut d2_upper = vec![0.0; size];

        // Boundary upwind / downwind stencils matching FirstDerivativeOp & SecondDerivativeOp
        let hp0 = locations[1] - locations[0];
        d1_diag[0] = -1.0 / hp0;
        d1_upper[0] = 1.0 / hp0;

        let hmn = locations[size - 1] - locations[size - 2];
        d1_lower[size - 1] = -1.0 / hmn;
        d1_diag[size - 1] = 1.0 / hmn;

        for i in 1..size - 1 {
            let hm = locations[i] - locations[i - 1];
            let hp = locations[i + 1] - locations[i];
            let zetam1 = hm * (hm + hp);
            let zeta0 = hm * hp;
            let zetap1 = hp * (hm + hp);

            d1_lower[i] = -hp / zetam1;
            d1_diag[i] = (hp - hm) / zeta0;
            d1_upper[i] = hm / zetap1;

            d2_lower[i] = 2.0 / zetam1;
            d2_diag[i] = -2.0 / zeta0;
            d2_upper[i] = 2.0 / zetap1;
        }

        Ok(Self {
            locations,
            d1_lower,
            d1_diag,
            d1_upper,
            d2_lower,
            d2_diag,
            d2_upper,
        })
    }
}

fn fixed_leg_frequency(period: Period) -> Result<f64, FdSwaptionError> {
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
            _ => return Err(FdSwaptionError::InvalidTerms),
        },
    };
    Ok(freq.periods_per_year() as f64)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn par_yield_payoff<T: Real>(
    is_payer: bool,
    notional: f64,
    fixed_rate: T,
    fixed_frequency: f64,
    cash_model: CashAnnuityModel,
    fixed_annuity: T,
    float_leg: T,
    active_fixed_fractions: &[f64],
    df_settle_curve: T,
    dt_gap: f64,
) -> Result<T, FdSwaptionError> {
    if active_fixed_fractions.is_empty() {
        return Ok(T::zero());
    }
    if !fixed_annuity.all_lanes_finite()
        || !float_leg.all_lanes_finite()
        || !df_settle_curve.all_lanes_finite()
        || fixed_annuity.val() <= 0.0
        || df_settle_curve.val() <= 0.0
    {
        return Err(FdSwaptionError::Numerical);
    }
    let s = float_leg / fixed_annuity;
    let s_over_nu = s / fixed_frequency;
    let base = T::one() + s_over_nu;
    if !s.all_lanes_finite() || !base.all_lanes_finite() {
        return Err(FdSwaptionError::Numerical);
    }
    if base.val() <= 0.0 {
        return Err(FdSwaptionError::InvalidIrrDomain);
    }
    // Evaluate A_IRR(S) = sum_{k=1}^M N * tau_k * (1 + S / nu)^(-k) directly so S -> 0 is
    // C^infinity smooth without any 0/0 removable singularity.
    let inv_base = T::one() / base;
    let mut disc = T::one();
    let mut irr_annuity = T::zero();
    for &tau in active_fixed_fractions {
        disc *= inv_base;
        irr_annuity += disc * (notional * tau);
    }
    let df_settle = match cash_model {
        CashAnnuityModel::DiscountCurve => df_settle_curve,
        CashAnnuityModel::SwapRate => {
            if dt_gap <= 0.0 {
                T::one()
            } else {
                let ln_base = if s_over_nu.val().abs() < 0.5 {
                    s_over_nu.ln_1p()
                } else {
                    base.ln()
                };
                (ln_base * (-fixed_frequency * dt_gap)).exp()
            }
        }
    };
    let rate_diff = if is_payer {
        s - fixed_rate
    } else {
        fixed_rate - s
    };
    let payoff = df_settle * irr_annuity * rate_diff.max_val(T::zero());
    if !payoff.all_lanes_finite() {
        return Err(FdSwaptionError::Numerical);
    }
    Ok(payoff)
}

/// Pre-resolved swap cashflows for fast exact inner-value evaluation across PDE nodes.
struct PrecomputedSwapSchedule<T: Real> {
    is_payer: bool,
    notional: f64,
    fixed_rate: T,
    gearing: T,
    spread: T,
    fixed_clock: DayCounter,
    fixed_frequency: Option<f64>,
    fixed_coupons: Vec<PrecomputedFixedCoupon<T>>,
    float_coupons: Vec<PrecomputedFloatCoupon<T>>,
}

struct PrecomputedFixedCoupon<T: Real> {
    accrual_start: Date,
    t_start: f64,
    t_pay: f64,
    fraction: f64,
    df_d_start: T,
    df_d_pay: T,
}

struct PrecomputedFloatCoupon<T: Real> {
    accrual_start: Date,
    t_start: f64,
    t_val: f64,
    t_end: f64,
    t_pay: f64,
    accrual_fraction: f64,
    index_dcf: f64,
    df_f_val: T,
    df_f_end: T,
    df_d_pay: T,
    historical_fixing: Option<f64>,
}

impl<T: Real> PrecomputedSwapSchedule<T> {
    #[allow(clippy::too_many_arguments)]
    fn build<F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        swap: &DatedIborSwap,
        fixed_rate: T,
        gearing: T,
        spread: T,
        settlement: DatedSwaptionSettlement,
        origin: Date,
        model_clock: &DayCounter,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<Self, FdSwaptionError> {
        let fixed_frequency = match settlement {
            DatedSwaptionSettlement::ParYield(_) => Some(fixed_leg_frequency(swap.fixed_tenor())?),
            DatedSwaptionSettlement::Physical
            | DatedSwaptionSettlement::CollateralizedCashPrice => None,
        };
        let disc_d = CashflowDiscount::new(discount, discount_clock, origin)?;
        let disc_f = CashflowDiscount::new(market.forward, market.curve_clock, origin)?;
        let mtime = |d: Date| -> Result<f64, FdSwaptionError> {
            if d < origin {
                return Err(FdSwaptionError::InvalidClock);
            }
            let t = model_clock.year_fraction(origin, d, None, None);
            (t.is_finite() && t >= 0.0)
                .then_some(t)
                .ok_or(FdSwaptionError::InvalidClock)
        };

        let mut fixed_coupons = Vec::with_capacity(swap.fixed_leg().len());
        for f in swap.fixed_leg() {
            if f.payment_date > origin {
                let (ts, df_d_start) = if f.accrual_start >= origin {
                    (mtime(f.accrual_start)?, disc_d.at(f.accrual_start)?)
                } else {
                    (-1.0, T::one())
                };
                let tp = mtime(f.payment_date)?;
                fixed_coupons.push(PrecomputedFixedCoupon {
                    accrual_start: f.accrual_start,
                    t_start: ts,
                    t_pay: tp,
                    fraction: f.fraction,
                    df_d_start,
                    df_d_pay: disc_d.at(f.payment_date)?,
                });
            }
        }

        let mut float_coupons = Vec::with_capacity(swap.floating_leg().len());
        for c in swap.floating_leg() {
            if c.payment_date() <= origin {
                continue;
            }
            let hist = c.index().historical_fixing(
                c.fixing_date(),
                market.as_of,
                market.policy,
                market.history,
            )?;
            let ts = if c.accrual_start() >= origin {
                mtime(c.accrual_start())?
            } else {
                -1.0
            };
            let s = c.fixing_value_date();
            let e = c.fixing_end_date();
            let p = c.payment_date();
            let index_dcf = c.index().day_counter().year_fraction(s, e, None, None);
            if !index_dcf.is_finite() || index_dcf <= 0.0 {
                return Err(FdSwaptionError::InvalidTerms);
            }
            let (t_val, df_f_val) = if s >= origin {
                (mtime(s)?, disc_f.at(s)?)
            } else {
                (0.0, T::one())
            };
            let t_end = mtime(e)?;
            let t_pay = mtime(p)?;
            float_coupons.push(PrecomputedFloatCoupon {
                accrual_start: c.accrual_start(),
                t_start: ts,
                t_val,
                t_end,
                t_pay,
                accrual_fraction: c.accrual_fraction(),
                index_dcf,
                df_f_val,
                df_f_end: disc_f.at(e)?,
                df_d_pay: disc_d.at(p)?,
                historical_fixing: hist,
            });
        }

        Ok(Self {
            is_payer: swap.side() == SwapType::Payer,
            notional: swap.notional(),
            fixed_rate,
            gearing,
            spread,
            fixed_clock: swap.fixed_clock().clone(),
            fixed_frequency,
            fixed_coupons,
            float_coupons,
        })
    }

    fn active_indices(&self, t: f64, effective_date: Option<Date>) -> (Vec<usize>, Vec<usize>) {
        let mut active_fixed = Vec::with_capacity(self.fixed_coupons.len());
        for (idx, f) in self.fixed_coupons.iter().enumerate() {
            let active = match effective_date {
                Some(d) => f.accrual_start >= d,
                None => f.t_start + 1e-10 >= t,
            };
            if active && f.t_pay >= t {
                active_fixed.push(idx);
            }
        }
        let mut active_float = Vec::with_capacity(self.float_coupons.len());
        for (idx, c) in self.float_coupons.iter().enumerate() {
            let active = match effective_date {
                Some(d) => c.accrual_start >= d,
                None => c.t_start + 1e-10 >= t,
            };
            if active && c.t_pay >= t {
                active_float.push(idx);
            }
        }
        (active_fixed, active_float)
    }

    fn settlement_gap(
        &self,
        t: f64,
        notice_date: Option<Date>,
        first_fixed: &PrecomputedFixedCoupon<T>,
    ) -> f64 {
        if first_fixed.t_start <= t + 1e-12 {
            return 0.0;
        }
        match notice_date {
            Some(d) if first_fixed.accrual_start > d => self
                .fixed_clock
                .year_fraction(d, first_fixed.accrual_start, None, None)
                .max(0.0),
            _ => (first_fixed.t_start - t).max(0.0),
        }
    }

    /// Evaluate the exercise value at `(t, notice_date, effective_date)` given pre-filtered
    /// active coupon indices and affine bond evaluators `(t_mat, p0_mat) -> P(t, t_mat)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn inner_value_with_active(
        &self,
        t: f64,
        notice_date: Option<Date>,
        settlement: DatedSwaptionSettlement,
        active_fixed: &[usize],
        active_float: &[usize],
        active_fixed_fractions: &[f64],
        mut zb_discount: impl FnMut(f64, T) -> T,
        mut zb_forward: impl FnMut(f64, T) -> T,
    ) -> Result<T, FdSwaptionError> {
        let mut fixed_annuity = T::zero();
        for &idx in active_fixed {
            let f = &self.fixed_coupons[idx];
            fixed_annuity += zb_discount(f.t_pay, f.df_d_pay) * (self.notional * f.fraction);
        }

        let mut float_leg = T::zero();
        for &idx in active_float {
            let c = &self.float_coupons[idx];
            let rate = if let Some(h) = c.historical_fixing {
                self.gearing * h + self.spread
            } else {
                let ps = if c.t_val <= t {
                    T::one()
                } else {
                    zb_forward(c.t_val, c.df_f_val)
                };
                let pe = zb_forward(c.t_end, c.df_f_end);
                let ibor = (ps / pe - T::one()) / c.index_dcf;
                self.gearing * ibor + self.spread
            };
            float_leg +=
                rate * (self.notional * c.accrual_fraction) * zb_discount(c.t_pay, c.df_d_pay);
        }

        match settlement {
            DatedSwaptionSettlement::Physical
            | DatedSwaptionSettlement::CollateralizedCashPrice => {
                let fixed_leg = self.fixed_rate * fixed_annuity;
                let signed = if self.is_payer {
                    float_leg - fixed_leg
                } else {
                    fixed_leg - float_leg
                };
                let iv = signed.max_val(T::zero());
                if !iv.all_lanes_finite() {
                    return Err(FdSwaptionError::Numerical);
                }
                Ok(iv)
            }
            DatedSwaptionSettlement::ParYield(cash_model) => {
                let Some(&first_idx) = active_fixed.first() else {
                    return Ok(T::zero());
                };
                let first = &self.fixed_coupons[first_idx];
                let df_settle_curve = if first.t_start <= t + 1e-12 {
                    T::one()
                } else {
                    zb_discount(first.t_start, first.df_d_start)
                };
                let dt_gap = self.settlement_gap(t, notice_date, first);
                let nu = self.fixed_frequency.ok_or(FdSwaptionError::InvalidTerms)?;
                par_yield_payoff(
                    self.is_payer,
                    self.notional,
                    self.fixed_rate,
                    nu,
                    cash_model,
                    fixed_annuity,
                    float_leg,
                    active_fixed_fractions,
                    df_settle_curve,
                    dt_gap,
                )
            }
        }
    }

    /// Evaluate the exercise value at `(t, notice_date, effective_date)` given affine bond
    /// evaluators `(t_mat, p0_mat) -> P(t, t_mat)` on the discounting and forwarding curves.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn inner_value(
        &self,
        t: f64,
        notice_date: Option<Date>,
        effective_date: Option<Date>,
        settlement: DatedSwaptionSettlement,
        zb_discount: impl FnMut(f64, T) -> T,
        zb_forward: impl FnMut(f64, T) -> T,
    ) -> Result<T, FdSwaptionError> {
        let (active_fixed, active_float) = self.active_indices(t, effective_date);
        let active_fixed_fractions: Vec<f64> = active_fixed
            .iter()
            .map(|&idx| self.fixed_coupons[idx].fraction)
            .collect();
        self.inner_value_with_active(
            t,
            notice_date,
            settlement,
            &active_fixed,
            &active_float,
            &active_fixed_fractions,
            zb_discount,
            zb_forward,
        )
    }
}

/// Execute QuantLib `FiniteDifferenceModel::rollbackImpl` over `[to, from]` with exact
/// stopping-time sub-stepping.
fn rollback_stopping_times<S>(
    steps: usize,
    from: f64,
    to: f64,
    stopping_times: &[f64],
    state: &mut S,
    mut step_fn: impl FnMut(&mut S, f64, f64) -> Result<(), FdSwaptionError>,
    mut apply_condition: impl FnMut(&mut S, f64) -> Result<(), FdSwaptionError>,
) -> Result<(), FdSwaptionError> {
    if steps == 0 || from <= to {
        return Ok(());
    }
    let dt = (from - to) / (steps as f64);
    if let Some(&last_stop) = stopping_times.last()
        && (last_stop - from).abs() <= 1e-12
    {
        apply_condition(state, from)?;
    }

    let mut t = from;
    for i in 0..steps {
        let mut now = t;
        let mut next = if i + 1 < steps { t - dt } else { to };
        if (to - next).abs() < f64::EPSILON.sqrt() {
            next = to;
        }
        let mut hit = false;
        for &st in stopping_times.iter().rev() {
            if next <= st && st < now - 1e-13 {
                hit = true;
                step_fn(state, now, now - st)?;
                apply_condition(state, st)?;
                now = st;
            } else if (st - next).abs() <= 1e-13 && next < now {
                // Exact hit at `next` handled at end of step
            }
        }
        if hit {
            if now > next + 1e-14 {
                step_fn(state, now, now - next)?;
                apply_condition(state, next)?;
            }
        } else {
            step_fn(state, now, now - next)?;
            apply_condition(state, next)?;
        }
        t -= dt;
    }
    Ok(())
}

// =============================================================================
// 1. FdHullWhiteSwaptionEngine (1D Crank-Nicolson / Rannacher)
// =============================================================================

/// 1D finite-difference swaption engine (`QuantLib::FdHullWhiteSwaptionEngine`) supporting
/// European, Bermudan, and American exercise over dated swaps under both constant
/// [`HullWhite1F`] and piecewise-parameter [`DatedGsrModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdHullWhiteSwaptionEngine {
    pub t_grid: usize,
    pub x_grid: usize,
    pub damping_steps: usize,
    pub inv_eps: f64,
    pub scheme: FdSwaptionScheme,
}

impl Default for FdHullWhiteSwaptionEngine {
    fn default() -> Self {
        Self {
            t_grid: 100,
            x_grid: 100,
            damping_steps: 0,
            inv_eps: 1e-5,
            scheme: FdSwaptionScheme::CrankNicolson,
        }
    }
}

impl FdHullWhiteSwaptionEngine {
    pub fn new(
        t_grid: usize,
        x_grid: usize,
        damping_steps: usize,
        inv_eps: f64,
        scheme: FdSwaptionScheme,
    ) -> Self {
        Self {
            t_grid,
            x_grid,
            damping_steps,
            inv_eps,
            scheme,
        }
    }

    /// Price a [`DatedEuropeanSwaption`] under constant [`HullWhite1F`], supporting physical,
    /// collateralized cash, and IRR par-yield cash settlement.
    pub fn price_european<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swaption: &DatedEuropeanSwaption<T>,
        model: &HullWhite1F<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let gsr = DatedGsrModel::from_hull_white(
                discount.reference_date(),
                model_clock.clone(),
                model,
                100.0,
            )?;
            self.price_gsr_with_settlement(
                swaption.underlying_swap(),
                &FdSwaptionExercise::European(swaption.exercise_date()),
                swaption.fixed_rate(),
                T::one(),
                swaption.spread(),
                swaption.settlement(),
                &gsr,
                market,
                discount,
                discount_clock,
            )
        })
    }

    /// Price a physically settled [`DatedBermudanSwaption`] under constant [`HullWhite1F`].
    pub fn price_bermudan<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swaption: &DatedBermudanSwaption<T>,
        model: &HullWhite1F<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_bermudan_with_settlement(
            swaption,
            DatedSwaptionSettlement::Physical,
            model,
            market,
            discount,
            discount_clock,
            model_clock,
        )
    }

    /// Price a [`DatedBermudanSwaption`] with explicit [`DatedSwaptionSettlement`] (physical,
    /// collateralized cash, or IRR par-yield cash settlement) under constant [`HullWhite1F`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_bermudan_with_settlement<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swaption: &DatedBermudanSwaption<T>,
        settlement: DatedSwaptionSettlement,
        model: &HullWhite1F<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let gsr = DatedGsrModel::from_hull_white(
                discount.reference_date(),
                model_clock.clone(),
                model,
                100.0,
            )?;
            self.price_bermudan_gsr_with_settlement(
                swaption,
                settlement,
                &gsr,
                market,
                discount,
                discount_clock,
            )
        })
    }

    /// Price a [`DatedBermudanSwaption`] with explicit [`DatedSwaptionSettlement`] under
    /// piecewise-parameter [`DatedGsrModel`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_bermudan_gsr_with_settlement<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swaption: &DatedBermudanSwaption<T>,
        settlement: DatedSwaptionSettlement,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_gsr_core(
            swaption.underlying_swap(),
            InternalExercise::BermudanRights(swaption.exercise_rights()),
            swaption.fixed_rate(),
            swaption.gearing(),
            swaption.spread(),
            settlement,
            model,
            market,
            discount,
            discount_clock,
        )
    }

    /// General dated European, Bermudan, or American physical swaption valuation under constant
    /// [`HullWhite1F`].
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedIborSwap,
        exercise: &FdSwaptionExercise,
        fixed_rate: T,
        gearing: T,
        spread: T,
        model: &HullWhite1F<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_with_settlement(
            swap,
            exercise,
            fixed_rate,
            gearing,
            spread,
            DatedSwaptionSettlement::Physical,
            model,
            market,
            discount,
            discount_clock,
            model_clock,
        )
    }

    /// General dated European, Bermudan, or American swaption valuation with explicit
    /// [`DatedSwaptionSettlement`] under constant [`HullWhite1F`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_with_settlement<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedIborSwap,
        exercise: &FdSwaptionExercise,
        fixed_rate: T,
        gearing: T,
        spread: T,
        settlement: DatedSwaptionSettlement,
        model: &HullWhite1F<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let gsr = DatedGsrModel::from_hull_white(
                discount.reference_date(),
                model_clock.clone(),
                model,
                100.0,
            )?;
            self.price_gsr_with_settlement(
                swap,
                exercise,
                fixed_rate,
                gearing,
                spread,
                settlement,
                &gsr,
                market,
                discount,
                discount_clock,
            )
        })
    }

    /// General dated European, Bermudan, or American physical swaption valuation under
    /// piecewise-parameter [`DatedGsrModel`] (reducing identically to `FdHullWhiteSwaptionEngine`
    /// when single-piece).
    #[allow(clippy::too_many_arguments)]
    pub fn price_gsr<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedIborSwap,
        exercise: &FdSwaptionExercise,
        fixed_rate: T,
        gearing: T,
        spread: T,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_gsr_with_settlement(
            swap,
            exercise,
            fixed_rate,
            gearing,
            spread,
            DatedSwaptionSettlement::Physical,
            model,
            market,
            discount,
            discount_clock,
        )
    }

    /// General dated European, Bermudan, or American swaption valuation with explicit
    /// [`DatedSwaptionSettlement`] under piecewise-parameter [`DatedGsrModel`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_gsr_with_settlement<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedIborSwap,
        exercise: &FdSwaptionExercise,
        fixed_rate: T,
        gearing: T,
        spread: T,
        settlement: DatedSwaptionSettlement,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_gsr_core(
            swap,
            InternalExercise::Standard(exercise),
            fixed_rate,
            gearing,
            spread,
            settlement,
            model,
            market,
            discount,
            discount_clock,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn price_gsr_core<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedIborSwap,
        exercise: InternalExercise<'_>,
        fixed_rate: T,
        gearing: T,
        spread: T,
        settlement: DatedSwaptionSettlement,
        model: &DatedGsrModel<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let origin = model.reference_date();
            let model_clock = model.model_clock();
            if self.t_grid == 0
                || self.x_grid < 3
                || !self.inv_eps.is_finite()
                || self.inv_eps <= 0.0
                || self.inv_eps >= 0.5
                || discount.reference_date() != origin
                || market.forward.reference_date() != origin
                || ![fixed_rate, gearing, spread]
                    .iter()
                    .all(Real::all_lanes_finite)
            {
                return Err(FdSwaptionError::InvalidTerms);
            }
            let (theta, _mu, _) = self.scheme.theta_and_mu()?;

            // Resolve exercise dates and maturity
            let (maturity, stopping_times, bermudan_map, american_start) =
                resolve_internal_exercise(exercise, origin, model_clock)?;

            let disc_d = CashflowDiscount::new(discount, discount_clock, origin)?;
            let disc_f = CashflowDiscount::new(market.forward, market.curve_clock, origin)?;
            let sched = PrecomputedSwapSchedule::build(
                swap,
                fixed_rate,
                gearing,
                spread,
                settlement,
                origin,
                model_clock,
                market,
                discount,
                discount_clock,
            )?;

            if maturity == 0.0 {
                let (_, d_notice, d_eff) = bermudan_map
                    .last()
                    .copied()
                    .unwrap_or((0.0, origin, origin));
                return sched.inner_value(
                    0.0,
                    Some(d_notice),
                    Some(d_eff),
                    settlement,
                    |_tp, df0| df0,
                    |_tp, df0| df0,
                );
            }

            // Exact zero-volatility deterministic limit for European and Bermudan exercise.
            if model.is_deterministic()
                && !model.has_zero_vol_with_nonzero_derivatives()
                && american_start.is_none()
            {
                let mut best = T::zero();
                for &(t_ex, d_notice, d_eff) in &bermudan_map {
                    let p0_d_t = disc_d.at(d_notice)?;
                    let p0_f_t = disc_f.at(d_notice)?;
                    let iv = sched.inner_value(
                        t_ex,
                        Some(d_notice),
                        Some(d_eff),
                        settlement,
                        |tp, df0| {
                            if tp <= t_ex + 1e-12 {
                                T::one()
                            } else {
                                df0 / p0_d_t
                            }
                        },
                        |tp, df0| {
                            if tp <= t_ex + 1e-12 {
                                T::one()
                            } else {
                                df0 / p0_f_t
                            }
                        },
                    )?;
                    let pv = p0_d_t * iv;
                    if !pv.all_lanes_finite() {
                        return Err(FdSwaptionError::Numerical);
                    }
                    best = best.max_val(pv);
                }
                return Ok(best);
            }

            let sd_mat = model.state_variance(maturity).val().max(0.0).sqrt();
            let mesher = Fdm1dQuantileMesher::new(self.x_grid, sd_mat, self.inv_eps)?;

            let n = self.x_grid;
            let eval_inner_slice = |t: f64,
                                    notice_date: Option<Date>,
                                    effective_date: Option<Date>|
             -> Result<Vec<T>, FdSwaptionError> {
                let p0_d_t = match notice_date {
                    Some(d) => disc_d.at(d)?,
                    None if t <= 0.0 => T::one(),
                    None => discount.discount_factor(t),
                };
                let p0_f_t = match notice_date {
                    Some(d) => disc_f.at(d)?,
                    None if t <= 0.0 => T::one(),
                    None => market.forward.discount_factor(t),
                };
                let rn_shift = model.expectation_rn(0.0, T::zero(), t);
                let (active_fixed, active_float) = sched.active_indices(t, effective_date);
                let active_fixed_fractions: Vec<f64> = active_fixed
                    .iter()
                    .map(|&idx| sched.fixed_coupons[idx].fraction)
                    .collect();
                let mut out = Vec::with_capacity(n);
                for &x_ou in &mesher.locations {
                    let x_gsr = rn_shift + x_ou;
                    let iv = sched.inner_value_with_active(
                        t,
                        notice_date,
                        settlement,
                        &active_fixed,
                        &active_float,
                        &active_fixed_fractions,
                        |tp, df0| model.zerobond(p0_d_t, df0, t, tp, x_gsr),
                        |tp, df0| model.zerobond(p0_f_t, df0, t, tp, x_gsr),
                    )?;
                    out.push(iv);
                }
                Ok(out)
            };

            let (term_notice, term_eff) = bermudan_map
                .last()
                .map(|&(_, dn, de)| (Some(dn), Some(de)))
                .unwrap_or((None, None));
            let mut rhs = eval_inner_slice(maturity, term_notice, term_eff)?;

            // Build operator action & tridiagonal solver for [t1, t2]
            let mut lo_buf = vec![T::zero(); n - 1];
            let mut di_buf = vec![T::zero(); n];
            let mut up_buf = vec![T::zero(); n - 1];
            let mut rhs_buf = vec![T::zero(); n];
            let mut out_buf = vec![T::zero(); n];
            let mut scratch = vec![T::zero(); n];

            let mut do_1d_step =
                |u: &mut Vec<T>, t_now: f64, dt: f64, th: f64| -> Result<(), FdSwaptionError> {
                    if dt <= 0.0 {
                        return Ok(());
                    }
                    let t1 = (t_now - dt).max(0.0);
                    let t2 = t_now;
                    let t_mid = 0.5 * (t1 + t2);
                    let kappa = model.reversion_at(t_mid);
                    let sigma = model.sigma_at(t_mid);
                    let half_sig2 = sigma * sigma * 0.5;
                    let phi1 = discount.instantaneous_forward(t1)
                        + model.expectation_rn(0.0, T::zero(), t1);
                    let phi2 = discount.instantaneous_forward(t2)
                        + model.expectation_rn(0.0, T::zero(), t2);
                    let phi = (phi1 + phi2) * 0.5;

                    // Assemble L = (-kappa * x) D1 + (0.5 * sigma^2) D2 - (x + phi) I
                    // Compute rhs_buf = (I + (1 - th) * dt * L) u
                    let exp_w = 1.0 - th;
                    for i in 0..n {
                        let xi = mesher.locations[i];
                        let drift = -kappa * xi;
                        let l_lo = drift * mesher.d1_lower[i] + half_sig2 * mesher.d2_lower[i];
                        let l_di =
                            drift * mesher.d1_diag[i] + half_sig2 * mesher.d2_diag[i] - (phi + xi);
                        let l_up = drift * mesher.d1_upper[i] + half_sig2 * mesher.d2_upper[i];

                        if exp_w == 0.0 {
                            rhs_buf[i] = u[i];
                        } else {
                            let mut lu = l_di * u[i];
                            if i > 0 {
                                lu += l_lo * u[i - 1];
                            }
                            if i + 1 < n {
                                lu += l_up * u[i + 1];
                            }
                            rhs_buf[i] = u[i] + lu * (exp_w * dt);
                        }

                        let imp = -th * dt;
                        if i > 0 {
                            lo_buf[i - 1] = l_lo * imp;
                        }
                        di_buf[i] = T::one() + l_di * imp;
                        if i + 1 < n {
                            up_buf[i] = l_up * imp;
                        }
                    }
                    solve_tridiagonal(
                        &lo_buf,
                        &di_buf,
                        &up_buf,
                        &rhs_buf,
                        &mut out_buf,
                        &mut scratch,
                    );
                    u.copy_from_slice(&out_buf);
                    Ok(())
                };

            let apply_step_cond = |u: &mut Vec<T>, t: f64| -> Result<(), FdSwaptionError> {
                if let Some(t_am) = american_start {
                    if t + 1e-12 >= t_am {
                        let exact = bermudan_map
                            .iter()
                            .find(|&&(tk, _, _)| (tk - t).abs() <= 1e-11)
                            .map(|&(_, dn, de)| (dn, de));
                        let (dn, de) = match exact {
                            Some((n, e)) => (Some(n), Some(e)),
                            None => (None, None),
                        };
                        let iv = eval_inner_slice(t, dn, de)?;
                        for (val, ex) in u.iter_mut().zip(iv) {
                            *val = val.max_val(ex);
                        }
                    }
                } else if let Some(&(_, dn, de)) = bermudan_map
                    .iter()
                    .find(|&&(tk, _, _)| (tk - t).abs() <= 1e-11)
                {
                    let iv = eval_inner_slice(t, Some(dn), Some(de))?;
                    for (val, ex) in u.iter_mut().zip(iv) {
                        *val = val.max_val(ex);
                    }
                }
                Ok(())
            };

            let all_steps = self.t_grid + self.damping_steps;
            let damping_to =
                maturity - (maturity * (self.damping_steps as f64)) / (all_steps as f64);

            if self.damping_steps > 0 && !matches!(self.scheme, FdSwaptionScheme::ImplicitEuler) {
                rollback_stopping_times(
                    self.damping_steps,
                    maturity,
                    damping_to,
                    &stopping_times,
                    &mut rhs,
                    |u, now, dt| do_1d_step(u, now, dt, 1.0),
                    &apply_step_cond,
                )?;
                rollback_stopping_times(
                    self.t_grid,
                    damping_to,
                    0.0,
                    &stopping_times,
                    &mut rhs,
                    |u, now, dt| do_1d_step(u, now, dt, theta),
                    &apply_step_cond,
                )?;
            } else {
                let th_eff = if matches!(self.scheme, FdSwaptionScheme::ImplicitEuler) {
                    1.0
                } else {
                    theta
                };
                let n_st = if matches!(self.scheme, FdSwaptionScheme::ImplicitEuler) {
                    all_steps
                } else {
                    self.t_grid
                };
                rollback_stopping_times(
                    n_st,
                    maturity,
                    0.0,
                    &stopping_times,
                    &mut rhs,
                    |u, now, dt| do_1d_step(u, now, dt, th_eff),
                    &apply_step_cond,
                )?;
            }

            let spline = NaturalCubicSpline::try_new(mesher.locations, rhs)
                .map_err(|_| FdSwaptionError::Numerical)?;
            let npv = spline.eval(T::zero());
            (npv.all_lanes_finite() && npv.val() >= -1e-12)
                .then(|| npv.max_val(T::zero()))
                .ok_or(FdSwaptionError::Numerical)
        })
    }
}

// =============================================================================
// 2. FdG2SwaptionEngine (2D Hundsdorfer-Verwer ADI)
// =============================================================================

struct FdmG2Operator<T: Real> {
    nx: usize,
    ny: usize,
    x_mesh: Fdm1dQuantileMesher,
    y_mesh: Fdm1dQuantileMesher,
    dx_lo: Vec<T>,
    dx_di_base: Vec<T>,
    dx_up: Vec<T>,
    dy_lo: Vec<T>,
    dy_di_base: Vec<T>,
    dy_up: Vec<T>,
    corr_coeff: T,
    phi: T,
}

impl<T: Real> FdmG2Operator<T> {
    fn new(
        model: &G2PlusPlus<T>,
        x_mesh: Fdm1dQuantileMesher,
        y_mesh: Fdm1dQuantileMesher,
    ) -> Self {
        let nx = x_mesh.locations.len();
        let ny = y_mesh.locations.len();
        let half_s2 = model.sigma * model.sigma * 0.5;
        let half_e2 = model.eta * model.eta * 0.5;

        let mut dx_lo = vec![T::zero(); nx];
        let mut dx_di_base = vec![T::zero(); nx];
        let mut dx_up = vec![T::zero(); nx];
        for i in 0..nx {
            let xi = x_mesh.locations[i];
            let drift = -model.a * xi;
            dx_lo[i] = drift * x_mesh.d1_lower[i] + half_s2 * x_mesh.d2_lower[i];
            dx_di_base[i] = drift * x_mesh.d1_diag[i] + half_s2 * x_mesh.d2_diag[i];
            dx_up[i] = drift * x_mesh.d1_upper[i] + half_s2 * x_mesh.d2_upper[i];
        }

        let mut dy_lo = vec![T::zero(); ny];
        let mut dy_di_base = vec![T::zero(); ny];
        let mut dy_up = vec![T::zero(); ny];
        for j in 0..ny {
            let yj = y_mesh.locations[j];
            let drift = -model.b * yj;
            dy_lo[j] = drift * y_mesh.d1_lower[j] + half_e2 * y_mesh.d2_lower[j];
            dy_di_base[j] = drift * y_mesh.d1_diag[j] + half_e2 * y_mesh.d2_diag[j];
            dy_up[j] = drift * y_mesh.d1_upper[j] + half_e2 * y_mesh.d2_upper[j];
        }

        Self {
            nx,
            ny,
            x_mesh,
            y_mesh,
            dx_lo,
            dx_di_base,
            dx_up,
            dy_lo,
            dy_di_base,
            dy_up,
            corr_coeff: model.rho * model.sigma * model.eta,
            phi: T::zero(),
        }
    }

    fn set_time<D: YieldTermStructure<T> + ?Sized>(
        &mut self,
        model: &G2PlusPlus<T>,
        discount: &D,
        t1: f64,
        t2: f64,
    ) {
        let g2_phi = |t: f64| -> T {
            let fwd = discount.instantaneous_forward(t);
            let t1_b = model.sigma * G2PlusPlus::b_fn(model.a, t);
            let t2_b = model.eta * G2PlusPlus::b_fn(model.b, t);
            fwd + (t1_b * t1_b + t2_b * t2_b) * 0.5 + model.rho * t1_b * t2_b
        };
        self.phi = (g2_phi(t1) + g2_phi(t2)) * 0.5;
    }

    /// Layout matches QuantLib `FdmLinearOpLayout`: index = `j * nx + i` (`x` fastest).
    fn apply_x(&self, u: &[T], out: &mut [T]) {
        let nx = self.nx;
        for j in 0..self.ny {
            let yj = self.y_mesh.locations[j];
            let row = j * nx;
            for i in 0..nx {
                let xi = self.x_mesh.locations[i];
                let hr = -(self.phi + (xi + yj)) * 0.5;
                let mut acc = (self.dx_di_base[i] + hr) * u[row + i];
                if i > 0 {
                    acc += self.dx_lo[i] * u[row + i - 1];
                }
                if i + 1 < nx {
                    acc += self.dx_up[i] * u[row + i + 1];
                }
                out[row + i] = acc;
            }
        }
    }

    fn apply_y(&self, u: &[T], out: &mut [T]) {
        let nx = self.nx;
        let ny = self.ny;
        for j in 0..ny {
            let yj = self.y_mesh.locations[j];
            let row = j * nx;
            for i in 0..nx {
                let xi = self.x_mesh.locations[i];
                let hr = -(self.phi + (xi + yj)) * 0.5;
                let mut acc = (self.dy_di_base[j] + hr) * u[row + i];
                if j > 0 {
                    acc += self.dy_lo[j] * u[row - nx + i];
                }
                if j + 1 < ny {
                    acc += self.dy_up[j] * u[row + nx + i];
                }
                out[row + i] = acc;
            }
        }
    }

    /// Exact 9-point `SecondOrderMixedDerivativeOp` $\rho \sigma \eta \, (D_x^{(1)} \otimes D_y^{(1)}) u$.
    fn apply_mixed(&self, u: &[T], tmp: &mut [T], out: &mut [T]) {
        if self.corr_coeff.val() == 0.0 && !self.corr_coeff.has_nonzero_derivative_lanes() {
            out.fill(T::zero());
            return;
        }
        let nx = self.nx;
        let ny = self.ny;
        // 1. Apply D_x^{(1)} row-wise into `tmp`
        for j in 0..ny {
            let row = j * nx;
            for i in 0..nx {
                let mut d = u[row + i] * self.x_mesh.d1_diag[i];
                if i > 0 {
                    d += u[row + i - 1] * self.x_mesh.d1_lower[i];
                }
                if i + 1 < nx {
                    d += u[row + i + 1] * self.x_mesh.d1_upper[i];
                }
                tmp[row + i] = d;
            }
        }
        // 2. Apply corr_coeff * D_y^{(1)} column-wise into `out`
        for j in 0..ny {
            let row = j * nx;
            for i in 0..nx {
                let mut d = tmp[row + i] * self.y_mesh.d1_diag[j];
                if j > 0 {
                    d += tmp[row - nx + i] * self.y_mesh.d1_lower[j];
                }
                if j + 1 < ny {
                    d += tmp[row + nx + i] * self.y_mesh.d1_upper[j];
                }
                out[row + i] = d * self.corr_coeff;
            }
        }
    }

    fn apply_full(&self, u: &[T], tmp1: &mut [T], tmp2: &mut [T], out: &mut [T]) {
        self.apply_x(u, out);
        self.apply_y(u, tmp1);
        for (o, &ay) in out.iter_mut().zip(tmp1.iter()) {
            *o += ay;
        }
        self.apply_mixed(u, tmp1, tmp2);
        for (o, &am) in out.iter_mut().zip(tmp2.iter()) {
            *o += am;
        }
    }

    /// Solve `(I + scale * mapX_) out = rhs` (`scale = -theta * dt`).
    fn solve_splitting_x(&self, rhs: &[T], scale: f64, out: &mut [T]) {
        let nx = self.nx;
        let mut lo = vec![T::zero(); nx - 1];
        let mut di = vec![T::zero(); nx];
        let mut up = vec![T::zero(); nx - 1];
        let mut scratch = vec![T::zero(); nx];
        for i in 0..nx - 1 {
            lo[i] = self.dx_lo[i + 1] * scale;
            up[i] = self.dx_up[i] * scale;
        }
        for j in 0..self.ny {
            let yj = self.y_mesh.locations[j];
            let row = j * nx;
            for i in 0..nx {
                let xi = self.x_mesh.locations[i];
                let hr = -(self.phi + (xi + yj)) * 0.5;
                di[i] = T::one() + (self.dx_di_base[i] + hr) * scale;
            }
            solve_tridiagonal(
                &lo,
                &di,
                &up,
                &rhs[row..row + nx],
                &mut out[row..row + nx],
                &mut scratch,
            );
        }
    }

    /// Solve `(I + scale * mapY_) out = rhs` (`scale = -theta * dt`).
    fn solve_splitting_y(&self, rhs: &[T], scale: f64, out: &mut [T]) {
        let nx = self.nx;
        let ny = self.ny;
        let mut lo = vec![T::zero(); ny - 1];
        let mut di = vec![T::zero(); ny];
        let mut up = vec![T::zero(); ny - 1];
        let mut col_rhs = vec![T::zero(); ny];
        let mut col_out = vec![T::zero(); ny];
        let mut scratch = vec![T::zero(); ny];
        for j in 0..ny - 1 {
            lo[j] = self.dy_lo[j + 1] * scale;
            up[j] = self.dy_up[j] * scale;
        }
        for i in 0..nx {
            let xi = self.x_mesh.locations[i];
            for j in 0..ny {
                let yj = self.y_mesh.locations[j];
                let hr = -(self.phi + (xi + yj)) * 0.5;
                di[j] = T::one() + (self.dy_di_base[j] + hr) * scale;
                col_rhs[j] = rhs[j * nx + i];
            }
            solve_tridiagonal(&lo, &di, &up, &col_rhs, &mut col_out, &mut scratch);
            for j in 0..ny {
                out[j * nx + i] = col_out[j];
            }
        }
    }
}

/// 2D Hundsdorfer–Verwer ADI finite-difference swaption engine (`QuantLib::FdG2SwaptionEngine`)
/// supporting European, Bermudan, and American dated swaptions under [`G2PlusPlus`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdG2SwaptionEngine {
    pub t_grid: usize,
    pub x_grid: usize,
    pub y_grid: usize,
    pub damping_steps: usize,
    pub inv_eps: f64,
    pub scheme: FdSwaptionScheme,
}

impl Default for FdG2SwaptionEngine {
    fn default() -> Self {
        Self {
            t_grid: 100,
            x_grid: 50,
            y_grid: 50,
            damping_steps: 0,
            inv_eps: 1e-5,
            scheme: FdSwaptionScheme::Hundsdorfer,
        }
    }
}

impl FdG2SwaptionEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        t_grid: usize,
        x_grid: usize,
        y_grid: usize,
        damping_steps: usize,
        inv_eps: f64,
        scheme: FdSwaptionScheme,
    ) -> Self {
        Self {
            t_grid,
            x_grid,
            y_grid,
            damping_steps,
            inv_eps,
            scheme,
        }
    }

    /// Price a [`DatedEuropeanSwaption`] under [`G2PlusPlus`], supporting physical,
    /// collateralized cash, and IRR par-yield cash settlement.
    pub fn price_european<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swaption: &DatedEuropeanSwaption<T>,
        model: &G2PlusPlus<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_with_settlement(
            swaption.underlying_swap(),
            &FdSwaptionExercise::European(swaption.exercise_date()),
            swaption.fixed_rate(),
            T::one(),
            swaption.spread(),
            swaption.settlement(),
            model,
            market,
            discount,
            discount_clock,
            model_clock,
        )
    }

    /// Price a physically settled [`DatedBermudanSwaption`] under [`G2PlusPlus`].
    pub fn price_bermudan<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swaption: &DatedBermudanSwaption<T>,
        model: &G2PlusPlus<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_bermudan_with_settlement(
            swaption,
            DatedSwaptionSettlement::Physical,
            model,
            market,
            discount,
            discount_clock,
            model_clock,
        )
    }

    /// Price a [`DatedBermudanSwaption`] with explicit [`DatedSwaptionSettlement`] (physical,
    /// collateralized cash, or IRR par-yield cash settlement) under [`G2PlusPlus`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_bermudan_with_settlement<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swaption: &DatedBermudanSwaption<T>,
        settlement: DatedSwaptionSettlement,
        model: &G2PlusPlus<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_core(
            swaption.underlying_swap(),
            InternalExercise::BermudanRights(swaption.exercise_rights()),
            swaption.fixed_rate(),
            swaption.gearing(),
            swaption.spread(),
            settlement,
            model,
            market,
            discount,
            discount_clock,
            model_clock,
        )
    }

    /// General dated European, Bermudan, or American physical swaption valuation under
    /// [`G2PlusPlus`].
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedIborSwap,
        exercise: &FdSwaptionExercise,
        fixed_rate: T,
        gearing: T,
        spread: T,
        model: &G2PlusPlus<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_with_settlement(
            swap,
            exercise,
            fixed_rate,
            gearing,
            spread,
            DatedSwaptionSettlement::Physical,
            model,
            market,
            discount,
            discount_clock,
            model_clock,
        )
    }

    /// General dated European, Bermudan, or American swaption valuation with explicit
    /// [`DatedSwaptionSettlement`] under [`G2PlusPlus`].
    #[allow(clippy::too_many_arguments)]
    pub fn price_with_settlement<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        swap: &DatedIborSwap,
        exercise: &FdSwaptionExercise,
        fixed_rate: T,
        gearing: T,
        spread: T,
        settlement: DatedSwaptionSettlement,
        model: &G2PlusPlus<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        self.price_core(
            swap,
            InternalExercise::Standard(exercise),
            fixed_rate,
            gearing,
            spread,
            settlement,
            model,
            market,
            discount,
            discount_clock,
            model_clock,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn price_core<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        swap: &DatedIborSwap,
        exercise: InternalExercise<'_>,
        fixed_rate: T,
        gearing: T,
        spread: T,
        settlement: DatedSwaptionSettlement,
        model: &G2PlusPlus<T>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
    ) -> Result<T, FdSwaptionError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let origin = discount.reference_date();
            if self.t_grid == 0
                || self.x_grid < 3
                || self.y_grid < 3
                || !self.inv_eps.is_finite()
                || self.inv_eps <= 0.0
                || self.inv_eps >= 0.5
                || market.forward.reference_date() != origin
                || ![model.a, model.sigma, model.b, model.eta, model.rho]
                    .iter()
                    .all(Real::all_lanes_finite)
                || model.a.val() < 0.0
                || model.b.val() < 0.0
                || model.sigma.val() < 0.0
                || model.eta.val() < 0.0
                || !(-1.0..=1.0).contains(&model.rho.val())
                || ![fixed_rate, gearing, spread]
                    .iter()
                    .all(Real::all_lanes_finite)
            {
                return Err(FdSwaptionError::InvalidTerms);
            }
            let (theta, mu, is_hv) = self.scheme.theta_and_mu()?;
            let (maturity, stopping_times, bermudan_map, american_start) =
                resolve_internal_exercise(exercise, origin, model_clock)?;

            let disc_d = CashflowDiscount::new(discount, discount_clock, origin)?;
            let disc_f = CashflowDiscount::new(market.forward, market.curve_clock, origin)?;
            let sched = PrecomputedSwapSchedule::build(
                swap,
                fixed_rate,
                gearing,
                spread,
                settlement,
                origin,
                model_clock,
                market,
                discount,
                discount_clock,
            )?;

            if maturity == 0.0 {
                let (_, d_notice, d_eff) = bermudan_map
                    .last()
                    .copied()
                    .unwrap_or((0.0, origin, origin));
                return sched.inner_value(
                    0.0,
                    Some(d_notice),
                    Some(d_eff),
                    settlement,
                    |_tp, df0| df0,
                    |_tp, df0| df0,
                );
            }

            // Exact zero-volatility deterministic limit for European and Bermudan exercise.
            let is_deterministic = model.sigma.val() == 0.0
                && model.eta.val() == 0.0
                && !model.sigma.has_nonzero_derivative_lanes()
                && !model.eta.has_nonzero_derivative_lanes();
            if is_deterministic && american_start.is_none() {
                let mut best = T::zero();
                for &(t_ex, d_notice, d_eff) in &bermudan_map {
                    let p0_d_t = disc_d.at(d_notice)?;
                    let p0_f_t = disc_f.at(d_notice)?;
                    let iv = sched.inner_value(
                        t_ex,
                        Some(d_notice),
                        Some(d_eff),
                        settlement,
                        |tp, df0| {
                            if tp <= t_ex + 1e-12 {
                                T::one()
                            } else {
                                df0 / p0_d_t
                            }
                        },
                        |tp, df0| {
                            if tp <= t_ex + 1e-12 {
                                T::one()
                            } else {
                                df0 / p0_f_t
                            }
                        },
                    )?;
                    let pv = p0_d_t * iv;
                    if !pv.all_lanes_finite() {
                        return Err(FdSwaptionError::Numerical);
                    }
                    best = best.max_val(pv);
                }
                return Ok(best);
            }

            let sd_x =
                model.sigma.val() * (decay_ratio(model.a.val() * 2.0 * maturity) * maturity).sqrt();
            let sd_y =
                model.eta.val() * (decay_ratio(model.b.val() * 2.0 * maturity) * maturity).sqrt();
            let x_mesh = Fdm1dQuantileMesher::new(self.x_grid, sd_x, self.inv_eps)?;
            let y_mesh = Fdm1dQuantileMesher::new(self.y_grid, sd_y, self.inv_eps)?;
            let nx = self.x_grid;
            let ny = self.y_grid;
            let total = nx * ny;

            // Pre-evaluate fast inner-value slices at time `t`:
            // Under G2++, P_c(t, T; x, y) = (P_c(0, T) / P_c(0, t)) * exp(0.5*(V(T-t) - V(T) + V(t)) - B_a(T-t)x - B_b(T-t)y).
            // Factoring `A_ratio(t, T) * exp(-B_a x - B_b y)` keeps the inner-value sweep O(nx * ny * n_coupons)
            // without recomputing `v_fn` at every grid point.
            let eval_inner_2d = |x_locs: &[f64],
                                 y_locs: &[f64],
                                 t: f64,
                                 notice_date: Option<Date>,
                                 effective_date: Option<Date>|
             -> Result<Vec<T>, FdSwaptionError> {
                let p0_d_t = match notice_date {
                    Some(d) => disc_d.at(d)?,
                    None if t <= 0.0 => T::one(),
                    None => discount.discount_factor(t),
                };
                let p0_f_t = match notice_date {
                    Some(d) => disc_f.at(d)?,
                    None if t <= 0.0 => T::one(),
                    None => market.forward.discount_factor(t),
                };
                let vt = model.v_fn(t);
                // Cache (v_shift, ba, bb) for all unique horizons needed at `t`
                let zb_coeff = |tp: f64| -> (T, T, T) {
                    if tp <= t {
                        return (T::one(), T::zero(), T::zero());
                    }
                    let tau = tp - t;
                    let a_exp = ((model.v_fn(tau) - model.v_fn(tp) + vt) * 0.5).exp();
                    (
                        a_exp,
                        G2PlusPlus::b_fn(model.a, tau),
                        G2PlusPlus::b_fn(model.b, tau),
                    )
                };
                let (active_fixed, active_float) = sched.active_indices(t, effective_date);
                let active_fixed_fractions: Vec<f64> = active_fixed
                    .iter()
                    .map(|&idx| sched.fixed_coupons[idx].fraction)
                    .collect();

                let fix_cache: Vec<_> = active_fixed
                    .iter()
                    .map(|&idx| {
                        let f = &sched.fixed_coupons[idx];
                        let (ae, ba, bb) = zb_coeff(f.t_pay);
                        (f.fraction, f.df_d_pay / p0_d_t * ae, ba, bb)
                    })
                    .collect();
                let flt_cache: Vec<_> = active_float
                    .iter()
                    .map(|&idx| {
                        let c = &sched.float_coupons[idx];
                        let (ae_s, ba_s, bb_s) = zb_coeff(c.t_val);
                        let (ae_e, ba_e, bb_e) = zb_coeff(c.t_end);
                        let (ae_p, ba_p, bb_p) = zb_coeff(c.t_pay);
                        (
                            c,
                            (c.df_f_val / p0_f_t * ae_s, ba_s, bb_s),
                            (c.df_f_end / p0_f_t * ae_e, ba_e, bb_e),
                            (c.df_d_pay / p0_d_t * ae_p, ba_p, bb_p),
                        )
                    })
                    .collect();

                let par_settle_cache = match (settlement, active_fixed.first()) {
                    (DatedSwaptionSettlement::ParYield(cash_model), Some(&first_idx)) => {
                        let first = &sched.fixed_coupons[first_idx];
                        let dt_gap = sched.settlement_gap(t, notice_date, first);
                        let coeff = if first.t_start <= t + 1e-12 {
                            None
                        } else {
                            let (ae, ba, bb) = zb_coeff(first.t_start);
                            Some((first.df_d_start / p0_d_t * ae, ba, bb))
                        };
                        let nu = sched.fixed_frequency.ok_or(FdSwaptionError::InvalidTerms)?;
                        Some((cash_model, nu, dt_gap, coeff))
                    }
                    _ => None,
                };

                let mut grid_iv = vec![T::zero(); total];
                for (j, &yj) in y_locs.iter().enumerate() {
                    let row = j * nx;
                    for (i, &xi) in x_locs.iter().enumerate() {
                        let mut fixed_annuity = T::zero();
                        for &(frac, base, ba, bb) in &fix_cache {
                            let zb = base * (-ba * xi - bb * yj).exp();
                            fixed_annuity += zb * (sched.notional * frac);
                        }

                        let mut float_leg = T::zero();
                        for &(c, (bs, bas, bbs), (be, bae, bbe), (bp, bap, bbp)) in &flt_cache {
                            let zp = bp * (-bap * xi - bbp * yj).exp();
                            let rate = if let Some(h) = c.historical_fixing {
                                sched.gearing * h + sched.spread
                            } else {
                                let zs = if c.t_val <= t {
                                    T::one()
                                } else {
                                    bs * (-bas * xi - bbs * yj).exp()
                                };
                                let ze = be * (-bae * xi - bbe * yj).exp();
                                sched.gearing * ((zs / ze - T::one()) / c.index_dcf) + sched.spread
                            };
                            float_leg += rate * (sched.notional * c.accrual_fraction) * zp;
                        }

                        grid_iv[row + i] = match settlement {
                            DatedSwaptionSettlement::Physical
                            | DatedSwaptionSettlement::CollateralizedCashPrice => {
                                let fixed_leg = sched.fixed_rate * fixed_annuity;
                                let signed = if sched.is_payer {
                                    float_leg - fixed_leg
                                } else {
                                    fixed_leg - float_leg
                                };
                                let iv = signed.max_val(T::zero());
                                if !iv.all_lanes_finite() {
                                    return Err(FdSwaptionError::Numerical);
                                }
                                iv
                            }
                            DatedSwaptionSettlement::ParYield(_) => {
                                if let Some((cash_model, nu, dt_gap, coeff)) = par_settle_cache {
                                    let df_settle_curve = match coeff {
                                        Some((base, ba, bb)) => base * (-ba * xi - bb * yj).exp(),
                                        None => T::one(),
                                    };
                                    par_yield_payoff(
                                        sched.is_payer,
                                        sched.notional,
                                        sched.fixed_rate,
                                        nu,
                                        cash_model,
                                        fixed_annuity,
                                        float_leg,
                                        &active_fixed_fractions,
                                        df_settle_curve,
                                        dt_gap,
                                    )?
                                } else {
                                    T::zero()
                                }
                            }
                        };
                    }
                }
                Ok(grid_iv)
            };

            let (term_notice, term_eff) = bermudan_map
                .last()
                .map(|&(_, dn, de)| (Some(dn), Some(de)))
                .unwrap_or((None, None));
            let x_locs = x_mesh.locations.clone();
            let y_locs = y_mesh.locations.clone();
            let mut rhs = eval_inner_2d(&x_locs, &y_locs, maturity, term_notice, term_eff)?;
            let mut op = FdmG2Operator::new(model, x_mesh, y_mesh);

            // Scratch buffers reused across all ADI steps
            let mut tmp1 = vec![T::zero(); total];
            let mut tmp2 = vec![T::zero(); total];
            let mut y0 = vec![T::zero(); total];
            let mut y_stage = vec![T::zero(); total];
            let mut y_mid = vec![T::zero(); total];
            let mut dir_buf = vec![T::zero(); total];
            let mut rhs_buf = vec![T::zero(); total];
            let mut diff_buf = vec![T::zero(); total];

            let mut do_adi_step = |a: &mut Vec<T>,
                                   t_now: f64,
                                   dt: f64,
                                   damping: bool|
             -> Result<(), FdSwaptionError> {
                if dt <= 0.0 {
                    return Ok(());
                }
                let t1 = (t_now - dt).max(0.0);
                op.set_time(model, discount, t1, t_now);

                if damping || matches!(self.scheme, FdSwaptionScheme::ImplicitEuler) {
                    // L-stable implicit ADI Rannacher step (1st-order Peaceman-Rachford / Douglas theta=1
                    // followed by 2 fixed-point mixed-derivative Picard sweeps so rho != 0 is implicit too!)
                    op.apply_mixed(a, &mut tmp1, &mut tmp2);
                    for k in 0..total {
                        rhs_buf[k] = a[k] + tmp2[k] * dt;
                    }
                    op.solve_splitting_x(&rhs_buf, -dt, &mut y_mid);
                    op.solve_splitting_y(&y_mid, -dt, &mut y_stage);
                    // 1 Picard refinement of mixed derivative at `y_stage`:
                    op.apply_mixed(&y_stage, &mut tmp1, &mut tmp2);
                    for k in 0..total {
                        rhs_buf[k] = a[k] + tmp2[k] * dt;
                    }
                    op.solve_splitting_x(&rhs_buf, -dt, &mut y_mid);
                    op.solve_splitting_y(&y_mid, -dt, a);
                    return Ok(());
                }

                // Stage 0: Explicit predictor y0 = a + dt * L(a)
                op.apply_full(a, &mut tmp1, &mut tmp2, &mut dir_buf);
                for k in 0..total {
                    y0[k] = a[k] + dir_buf[k] * dt;
                }

                // Stage 1a: (I - theta * dt * L_x) y_mid = y0 - theta * dt * L_x(a)
                op.apply_x(a, &mut dir_buf);
                let th_dt = theta * dt;
                for k in 0..total {
                    rhs_buf[k] = y0[k] - dir_buf[k] * th_dt;
                }
                op.solve_splitting_x(&rhs_buf, -th_dt, &mut y_mid);

                // Stage 1b: (I - theta * dt * L_y) y = y_mid - theta * dt * L_y(a)
                op.apply_y(a, &mut dir_buf);
                for k in 0..total {
                    rhs_buf[k] = y_mid[k] - dir_buf[k] * th_dt;
                }
                op.solve_splitting_y(&rhs_buf, -th_dt, &mut y_stage);

                if mu == 0.0 {
                    // Douglas ADI finishes after Stage 1
                    a.copy_from_slice(&y_stage);
                    return Ok(());
                }

                if is_hv {
                    // Hundsdorfer-Verwer Stage 2:
                    // yt = y0 + mu * dt * L(y - a)
                    for k in 0..total {
                        diff_buf[k] = y_stage[k] - a[k];
                    }
                    op.apply_full(&diff_buf, &mut tmp1, &mut tmp2, &mut dir_buf);
                    let mu_dt = mu * dt;
                    for k in 0..total {
                        y0[k] += dir_buf[k] * mu_dt;
                    }
                    // (I - theta * dt * L_x) yt_mid = yt - theta * dt * L_x(y)
                    op.apply_x(&y_stage, &mut dir_buf);
                    for k in 0..total {
                        rhs_buf[k] = y0[k] - dir_buf[k] * th_dt;
                    }
                    op.solve_splitting_x(&rhs_buf, -th_dt, &mut y_mid);

                    // (I - theta * dt * L_y) a_new = yt_mid - theta * dt * L_y(y)
                    op.apply_y(&y_stage, &mut dir_buf);
                    for k in 0..total {
                        rhs_buf[k] = y_mid[k] - dir_buf[k] * th_dt;
                    }
                    op.solve_splitting_y(&rhs_buf, -th_dt, a);
                } else {
                    // Craig-Sneyd / Modified Craig-Sneyd Stage 2:
                    // yt = y0 + mu * dt * L_mixed(y - a) + (0.5 - mu) * dt * L(y - a)
                    for k in 0..total {
                        diff_buf[k] = y_stage[k] - a[k];
                    }
                    op.apply_mixed(&diff_buf, &mut tmp1, &mut dir_buf);
                    let mu_dt = mu * dt;
                    for k in 0..total {
                        y0[k] += dir_buf[k] * mu_dt;
                    }
                    if (0.5 - mu).abs() > 1e-15 {
                        op.apply_full(&diff_buf, &mut tmp1, &mut tmp2, &mut dir_buf);
                        let w_full = (0.5 - mu) * dt;
                        for k in 0..total {
                            y0[k] += dir_buf[k] * w_full;
                        }
                    }
                    op.apply_x(a, &mut dir_buf);
                    for k in 0..total {
                        rhs_buf[k] = y0[k] - dir_buf[k] * th_dt;
                    }
                    op.solve_splitting_x(&rhs_buf, -th_dt, &mut y_mid);
                    op.apply_y(a, &mut dir_buf);
                    for k in 0..total {
                        rhs_buf[k] = y_mid[k] - dir_buf[k] * th_dt;
                    }
                    op.solve_splitting_y(&rhs_buf, -th_dt, a);
                }
                Ok(())
            };

            let apply_step_cond = |u: &mut Vec<T>, t: f64| -> Result<(), FdSwaptionError> {
                if let Some(t_am) = american_start {
                    if t + 1e-12 >= t_am {
                        let exact = bermudan_map
                            .iter()
                            .find(|&&(tk, _, _)| (tk - t).abs() <= 1e-11)
                            .map(|&(_, dn, de)| (dn, de));
                        let (dn, de) = match exact {
                            Some((n, e)) => (Some(n), Some(e)),
                            None => (None, None),
                        };
                        let iv = eval_inner_2d(&x_locs, &y_locs, t, dn, de)?;
                        for (val, ex) in u.iter_mut().zip(iv) {
                            *val = val.max_val(ex);
                        }
                    }
                } else if let Some(&(_, dn, de)) = bermudan_map
                    .iter()
                    .find(|&&(tk, _, _)| (tk - t).abs() <= 1e-11)
                {
                    let iv = eval_inner_2d(&x_locs, &y_locs, t, Some(dn), Some(de))?;
                    for (val, ex) in u.iter_mut().zip(iv) {
                        *val = val.max_val(ex);
                    }
                }
                Ok(())
            };

            let all_steps = self.t_grid + self.damping_steps;
            let damping_to =
                maturity - (maturity * (self.damping_steps as f64)) / (all_steps as f64);

            if self.damping_steps > 0 && !matches!(self.scheme, FdSwaptionScheme::ImplicitEuler) {
                rollback_stopping_times(
                    self.damping_steps,
                    maturity,
                    damping_to,
                    &stopping_times,
                    &mut rhs,
                    |u, now, dt| do_adi_step(u, now, dt, true),
                    &apply_step_cond,
                )?;
                rollback_stopping_times(
                    self.t_grid,
                    damping_to,
                    0.0,
                    &stopping_times,
                    &mut rhs,
                    |u, now, dt| do_adi_step(u, now, dt, false),
                    &apply_step_cond,
                )?;
            } else {
                let n_st = if matches!(self.scheme, FdSwaptionScheme::ImplicitEuler) {
                    all_steps
                } else {
                    self.t_grid
                };
                rollback_stopping_times(
                    n_st,
                    maturity,
                    0.0,
                    &stopping_times,
                    &mut rhs,
                    |u, now, dt| do_adi_step(u, now, dt, false),
                    &apply_step_cond,
                )?;
            }

            // Bicubic natural-spline interpolation at (x, y) = (0.0, 0.0) (`Fdm2DimSolver::interpolateAt(0, 0)`)
            let mut col_at_x0 = Vec::with_capacity(ny);
            for j in 0..ny {
                let row = j * nx;
                let sp_x = NaturalCubicSpline::try_new(x_locs.clone(), rhs[row..row + nx].to_vec())
                    .map_err(|_| FdSwaptionError::Numerical)?;
                col_at_x0.push(sp_x.eval(T::zero()));
            }
            let sp_y = NaturalCubicSpline::try_new(y_locs, col_at_x0)
                .map_err(|_| FdSwaptionError::Numerical)?;
            let npv = sp_y.eval(T::zero());
            (npv.all_lanes_finite() && npv.val() >= -1e-12)
                .then(|| npv.max_val(T::zero()))
                .ok_or(FdSwaptionError::Numerical)
        })
    }
}

#[derive(Clone, Copy)]
enum InternalExercise<'a> {
    Standard(&'a FdSwaptionExercise),
    BermudanRights(&'a [HwExerciseRight]),
}

type ResolvedFdExercise = (f64, Vec<f64>, Vec<(f64, Date, Date)>, Option<f64>);

fn resolve_internal_exercise(
    exercise: InternalExercise<'_>,
    origin: Date,
    clock: &DayCounter,
) -> Result<ResolvedFdExercise, FdSwaptionError> {
    let time_fn = |d: Date| -> Result<f64, FdSwaptionError> {
        if d < origin {
            return Err(FdSwaptionError::InvalidClock);
        }
        if d == origin {
            return Ok(0.0);
        }
        let t = clock.year_fraction(origin, d, None, None);
        (t.is_finite() && t > 0.0)
            .then_some(t)
            .ok_or(FdSwaptionError::InvalidClock)
    };
    match exercise {
        InternalExercise::Standard(FdSwaptionExercise::European(d)) => {
            let t = time_fn(*d)?;
            Ok((t, Vec::new(), vec![(t, *d, *d)], None))
        }
        InternalExercise::Standard(FdSwaptionExercise::Bermudan(dates)) => {
            if dates.is_empty() || dates.windows(2).any(|w| w[0] >= w[1]) {
                return Err(FdSwaptionError::InvalidTerms);
            }
            let mut stops = Vec::with_capacity(dates.len());
            let mut map = Vec::with_capacity(dates.len());
            for &d in dates {
                let t = time_fn(d)?;
                stops.push(t);
                map.push((t, d, d));
            }
            let mat = *stops.last().unwrap();
            Ok((mat, stops, map, None))
        }
        InternalExercise::Standard(FdSwaptionExercise::American { start, end }) => {
            if end < start {
                return Err(FdSwaptionError::InvalidTerms);
            }
            let ts = time_fn(*start)?;
            let te = time_fn(*end)?;
            let mut stops = vec![ts, te];
            stops.dedup_by(|a, b| (*a - *b).abs() <= 1e-14);
            Ok((
                te,
                stops,
                vec![(ts, *start, *start), (te, *end, *end)],
                Some(ts),
            ))
        }
        InternalExercise::BermudanRights(rights) => {
            if rights.is_empty()
                || rights.iter().any(|r| r.notice > r.effective)
                || rights
                    .windows(2)
                    .any(|w| w[0].notice >= w[1].notice || w[0].effective > w[1].effective)
            {
                return Err(FdSwaptionError::InvalidTerms);
            }
            let mut stops = Vec::with_capacity(rights.len());
            let mut map = Vec::with_capacity(rights.len());
            for r in rights {
                let t = time_fn(r.notice)?;
                stops.push(t);
                map.push((t, r.notice, r.effective));
            }
            let mat = *stops.last().unwrap();
            Ok((mat, stops, map, None))
        }
    }
}
