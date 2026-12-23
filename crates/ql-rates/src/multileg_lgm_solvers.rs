//! Multi-leg Bermudan/European interest-rate option instrument (`QuantExt::MultiLegOption`)
//! and two independent 1-factor LGM numerical backward solvers (`QuantExt::LgmConvolutionSolver2`,
//! `QuantExt::LgmFdSolver`, and `QuantExt::NumericLgmMultiLegOptionEngine`):
//! - [`DatedMultiLegOption`]: arbitrary number of fixed, floating IBOR, compounded OIS,
//!   stepped-notional, capped/floored, or simple-cashflow legs with payer/receiver flags,
//!   European/Bermudan exercise dates, optional notice period, mid-coupon exercise, and rebates.
//! - [`LgmConvolutionSolver`]: spatial $z$-grid of $2 m_x + 1$ nodes on
//!   $[-s_x \sqrt{\zeta(t)}, +s_x \sqrt{\zeta(t)}]$ rolling numeraire-deflated values
//!   $U(t) = V(t)/N(t, z)$ backward via $2 m_y + 1$ Hagan piecewise-linear or probabilists'
//!   Gauss–Hermite quadrature with AD-safe linear or natural-cubic interpolation.
//! - [`LgmFdSolver`]: Crank–Nicolson finite-difference PDE solver with Rannacher implicit-Euler
//!   half-steps after exercise/payoff discontinuities for
//!   $\partial_t U + \frac{1}{2} \alpha(t)^2 \partial_{zz} U = 0$ on a standardized $z$-grid.

use crate::quadrature::gauss_legendre;
use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::quadrature_ode::probabilist_gauss_hermite;
use ql_math::solve_tridiagonal;
use ql_models::IrLgm1fParametrization;
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

/// Errors returned by [`DatedMultiLegOption`], [`LgmConvolutionSolver`], and [`LgmFdSolver`].
#[derive(Debug, Error)]
pub enum MultiLegLgmError {
    #[error("invalid multi-leg option or solver parameters: {0}")]
    InvalidTerms(&'static str),
    #[error("invalid schedule, exercise, notice, or curve dates: {0}")]
    InvalidDates(&'static str),
    #[error("non-finite or non-positive numerical value: {0}")]
    Numerical(&'static str),
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Math(#[from] ql_math::MathError),
}

// =============================================================================
// Instrument Model: DatedMultiLegOption
// =============================================================================

/// Individual cashflow belonging to a leg of a [`DatedMultiLegOption`].
#[derive(Clone, Debug, PartialEq)]
pub enum MultiLegCashflow<T: Real = f64> {
    /// Fixed-rate coupon paying `notional * rate * accrual_fraction` at `payment_date`.
    FixedCoupon {
        accrual_start: Date,
        accrual_end: Date,
        payment_date: Date,
        notional: T,
        rate: T,
        accrual_fraction: f64,
    },
    /// Floating IBOR coupon with optional gearing, spread, cap, floor, and historical fixing.
    IborCoupon {
        accrual_start: Date,
        accrual_end: Date,
        fixing_date: Date,
        fixing_start: Date,
        fixing_end: Date,
        payment_date: Date,
        notional: T,
        accrual_fraction: f64,
        index_accrual_fraction: f64,
        gearing: T,
        spread: T,
        cap: Option<T>,
        floor: Option<T>,
        historical_fixing: Option<T>,
    },
    /// Compounded overnight (OIS/RFR) coupon with optional cap/floor and seasoned accrued factor.
    OisCoupon {
        accrual_start: Date,
        accrual_end: Date,
        payment_date: Date,
        notional: T,
        accrual_fraction: f64,
        gearing: T,
        spread: T,
        cap: Option<T>,
        floor: Option<T>,
        /// Already-accrued compounding factor $\prod_{j < i}(1 + \delta_j r_j)$ for seasoned coupons.
        accrued_compound_factor: Option<T>,
        /// Start date of the remaining unfixed overnight projection (defaults to `accrual_start`).
        remaining_start: Option<Date>,
    },
    /// Deterministic lump-sum cashflow (e.g., notional exchange, upfront/termination fee).
    SimpleCashFlow { payment_date: Date, amount: T },
}

impl<T: Real> MultiLegCashflow<T> {
    fn validate(&self) -> Result<(), MultiLegLgmError> {
        let check_cf = |cap: Option<T>, floor: Option<T>| -> Result<(), MultiLegLgmError> {
            req_terms(
                cap.is_none_or(|c| c.all_lanes_finite())
                    && floor.is_none_or(|f| f.all_lanes_finite()),
                "cap/floor must be finite",
            )?;
            if let (Some(c), Some(f)) = (cap, floor) {
                req_terms(f.val() <= c.val(), "floor cannot exceed cap")?;
            }
            Ok(())
        };
        match self {
            Self::FixedCoupon {
                accrual_start,
                accrual_end,
                payment_date,
                notional,
                rate,
                accrual_fraction,
            } => req_terms(
                accrual_start < accrual_end
                    && payment_date > accrual_start
                    && accrual_fraction.is_finite()
                    && *accrual_fraction > 0.0
                    && notional.all_lanes_finite()
                    && rate.all_lanes_finite(),
                "invalid FixedCoupon",
            ),
            Self::IborCoupon {
                accrual_start,
                accrual_end,
                fixing_date,
                fixing_start,
                fixing_end,
                payment_date,
                notional,
                accrual_fraction,
                index_accrual_fraction,
                gearing,
                spread,
                cap,
                floor,
                historical_fixing,
            } => {
                req_terms(
                    accrual_start < accrual_end
                        && fixing_start < fixing_end
                        && payment_date > accrual_start
                        && fixing_date <= payment_date
                        && accrual_fraction.is_finite()
                        && *accrual_fraction > 0.0
                        && index_accrual_fraction.is_finite()
                        && *index_accrual_fraction > 0.0
                        && [*notional, *gearing, *spread]
                            .iter()
                            .all(|v| v.all_lanes_finite())
                        && historical_fixing.is_none_or(|h| h.all_lanes_finite()),
                    "invalid IborCoupon",
                )?;
                check_cf(*cap, *floor)
            }
            Self::OisCoupon {
                accrual_start,
                accrual_end,
                payment_date,
                notional,
                accrual_fraction,
                gearing,
                spread,
                cap,
                floor,
                accrued_compound_factor,
                remaining_start,
            } => {
                req_terms(
                    accrual_start < accrual_end
                        && payment_date >= accrual_end
                        && accrual_fraction.is_finite()
                        && *accrual_fraction > 0.0
                        && [*notional, *gearing, *spread]
                            .iter()
                            .all(|v| v.all_lanes_finite())
                        && accrued_compound_factor
                            .is_none_or(|a| a.all_lanes_finite() && a.val() > 0.0),
                    "invalid OisCoupon",
                )?;
                if let Some(rs) = remaining_start {
                    req_dates(
                        *rs >= *accrual_start && *rs <= *accrual_end,
                        "OisCoupon remaining_start",
                    )?;
                }
                check_cf(*cap, *floor)
            }
            Self::SimpleCashFlow { amount, .. } => req_terms(
                amount.all_lanes_finite(),
                "SimpleCashFlow amount must be finite",
            ),
        }
    }
}

/// Single leg of a [`DatedMultiLegOption`].
///
/// Convention matches `QuantExt::MultiLegOption`: `is_payer = true` multiplies cashflows by `-1`,
/// `is_payer = false` multiplies cashflows by `+1`. Thus a payer swaption has `fixed_leg` with
/// `is_payer = true` and `float_leg` with `is_payer = false` (option value = $\max(0, V_{\text{flt}} - V_{\text{fix}})$).
#[derive(Clone, Debug, PartialEq)]
pub struct MultiLegSpec<T: Real = f64> {
    pub is_payer: bool,
    pub cashflows: Vec<MultiLegCashflow<T>>,
}

/// Exercise rebate `(amount, payment_date)` paid upon exercising at the associated date.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiLegRebate<T: Real = f64> {
    pub amount: T,
    pub payment_date: Date,
}

/// Exercise schedule for [`DatedMultiLegOption`].
#[derive(Clone, Debug, PartialEq)]
pub enum MultiLegExercise<T: Real = f64> {
    /// No optionality: values the underlying multi-leg instrument directly.
    None,
    /// Single European exercise date with optional rebate.
    European {
        exercise_date: Date,
        rebate: Option<MultiLegRebate<T>>,
    },
    /// Discrete Bermudan exercise on strictly increasing dates with optional per-date rebates.
    Bermudan {
        exercise_dates: Vec<Date>,
        rebates: Option<Vec<MultiLegRebate<T>>>,
    },
}

/// Optional exercise notice-period adjustment (`QuantExt::MultiLegOption`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiLegNoticePeriod {
    /// Non-negative number of business days between exercise notification and settlement.
    pub days: i32,
    pub calendar: BitsetCalendar,
    pub convention: BusinessDayConvention,
}

impl Default for MultiLegNoticePeriod {
    fn default() -> Self {
        Self {
            days: 0,
            calendar: BitsetCalendar::null_calendar(),
            convention: BusinessDayConvention::Following,
        }
    }
}

/// Multi-leg interest-rate option instrument (`QuantExt::MultiLegOption`).
#[derive(Clone, Debug, PartialEq)]
pub struct DatedMultiLegOption<T: Real = f64> {
    pub legs: Vec<MultiLegSpec<T>>,
    pub exercise: MultiLegExercise<T>,
    pub notice_period: Option<MultiLegNoticePeriod>,
    pub mid_coupon_exercise: bool,
}

impl<T: Real> DatedMultiLegOption<T> {
    /// Construct a validated [`DatedMultiLegOption`].
    pub fn new(
        legs: Vec<MultiLegSpec<T>>,
        exercise: MultiLegExercise<T>,
        notice_period: Option<MultiLegNoticePeriod>,
        mid_coupon_exercise: bool,
    ) -> Result<Self, MultiLegLgmError> {
        TapeScope::rollback_on_err(|| {
            req_terms(!legs.is_empty(), "DatedMultiLegOption requires >= 1 leg")?;
            if let Some(ref np) = notice_period {
                req_terms(np.days >= 0, "notice_period days must be >= 0")?;
            }
            for leg in &legs {
                for cf in &leg.cashflows {
                    cf.validate()?;
                }
            }
            match &exercise {
                MultiLegExercise::None => {}
                MultiLegExercise::European { rebate, .. } => {
                    req_terms(
                        rebate.is_none_or(|r| r.amount.all_lanes_finite()),
                        "non-finite rebate",
                    )?;
                }
                MultiLegExercise::Bermudan {
                    exercise_dates,
                    rebates,
                } => {
                    req_terms(!exercise_dates.is_empty(), "empty Bermudan dates")?;
                    req_dates(
                        exercise_dates.windows(2).all(|w| w[1] > w[0]),
                        "non-increasing dates",
                    )?;
                    if let Some(rbs) = rebates {
                        req_terms(
                            rbs.len() == exercise_dates.len()
                                && rbs.iter().all(|r| r.amount.all_lanes_finite()),
                            "invalid Bermudan rebates",
                        )?;
                    }
                }
            }
            Ok(Self {
                legs,
                exercise,
                notice_period,
                mid_coupon_exercise,
            })
        })
    }

    /// Convenience constructor for a vanilla European or Bermudan payer/receiver swaption.
    #[allow(clippy::too_many_arguments)]
    pub fn vanilla_swaption(
        is_payer: bool,
        notional: T,
        swap_start: Date,
        swap_maturity: Date,
        fixed_rate: T,
        fixed_period: Period,
        float_period: Period,
        fixed_dc: &DayCounter,
        float_dc: &DayCounter,
        calendar: &BitsetCalendar,
        convention: BusinessDayConvention,
        float_spread: T,
        fixing_days: i32,
        exercise: MultiLegExercise<T>,
    ) -> Result<Self, MultiLegLgmError> {
        TapeScope::rollback_on_err(|| {
            req_dates(
                swap_start < swap_maturity && fixing_days >= 0,
                "invalid swap dates",
            )?;
            let cal_arc = Arc::new(calendar.clone());
            let fixed_sched = forward_schedule(
                swap_start,
                swap_maturity,
                fixed_period,
                Arc::clone(&cal_arc),
                convention,
            )?;
            let float_sched =
                forward_schedule(swap_start, swap_maturity, float_period, cal_arc, convention)?;

            let fixed_flows: Vec<MultiLegCashflow<T>> = fixed_sched
                .dates()
                .windows(2)
                .map(|w| MultiLegCashflow::FixedCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    payment_date: w[1],
                    notional,
                    rate: fixed_rate,
                    accrual_fraction: fixed_dc.year_fraction(w[0], w[1], None, None),
                })
                .collect();

            let mut float_flows = Vec::with_capacity(float_sched.dates().len().saturating_sub(1));
            for w in float_sched.dates().windows(2) {
                let fixing_date = if fixing_days == 0 {
                    w[0]
                } else {
                    calendar.try_advance(
                        w[0],
                        Period::Days(-fixing_days),
                        BusinessDayConvention::Preceding,
                        false,
                    )?
                };
                let tau = float_dc.year_fraction(w[0], w[1], None, None);
                float_flows.push(MultiLegCashflow::IborCoupon {
                    accrual_start: w[0],
                    accrual_end: w[1],
                    fixing_date,
                    fixing_start: w[0],
                    fixing_end: w[1],
                    payment_date: w[1],
                    notional,
                    accrual_fraction: tau,
                    index_accrual_fraction: tau,
                    gearing: T::one(),
                    spread: float_spread,
                    cap: None,
                    floor: None,
                    historical_fixing: None,
                });
            }

            Self::new(
                vec![
                    MultiLegSpec {
                        is_payer,
                        cashflows: fixed_flows,
                    },
                    MultiLegSpec {
                        is_payer: !is_payer,
                        cashflows: float_flows,
                    },
                ],
                exercise,
                None,
                false,
            )
        })
    }
}

/// Valuation output returned by both [`LgmConvolutionSolver`] and [`LgmFdSolver`].
#[derive(Clone, Debug, PartialEq)]
pub struct MultiLegOptionValuation<T: Real = f64> {
    /// Option present value at `as_of` (equals `underlying_npv` when `MultiLegExercise::None`).
    pub npv: T,
    /// Underlying multi-leg swap present value at `as_of`.
    pub underlying_npv: T,
    /// Per-exercise-date standalone European option values (empty if `MultiLegExercise::None`).
    pub european_npvs: Vec<T>,
}

// =============================================================================
// Shared LGM1F Math, Cashflow Evaluation, and Backward Induction Engine
// =============================================================================

#[inline]
fn req_terms(ok: bool, msg: &'static str) -> Result<(), MultiLegLgmError> {
    if ok {
        Ok(())
    } else {
        Err(MultiLegLgmError::InvalidTerms(msg))
    }
}

#[inline]
fn req_dates(ok: bool, msg: &'static str) -> Result<(), MultiLegLgmError> {
    if ok {
        Ok(())
    } else {
        Err(MultiLegLgmError::InvalidDates(msg))
    }
}

fn forward_schedule(
    start: Date,
    end: Date,
    tenor: Period,
    cal: Arc<BitsetCalendar>,
    conv: BusinessDayConvention,
) -> Result<ql_time::Schedule, MultiLegLgmError> {
    Ok(ScheduleBuilder::new(start, end, tenor, cal)
        .convention(conv)
        .termination_convention(conv)
        .rule(DateGenerationRule::Forward)
        .try_build()?)
}

#[inline]
fn time_from_date(origin: Date, d: Date, clock: &DayCounter) -> Result<f64, MultiLegLgmError> {
    let t = clock.year_fraction(origin, d, None, None);
    if !t.is_finite() {
        return Err(MultiLegLgmError::InvalidDates("non-finite year fraction"));
    }
    Ok(t)
}

#[inline]
fn smooth_or_exact_max<T: Real>(a: T, b: T, smooth_eps: Option<f64>) -> T {
    match smooth_eps {
        Some(eps) if eps > 0.0 => {
            let diff = a - b;
            let eps_t = T::from_f64(eps);
            (a + b + (diff * diff + eps_t * eps_t).sqrt()) * 0.5
        }
        _ => a.max_val(b),
    }
}

/// Piecewise 16-point Gauss–Legendre integral over `[t_s, t_e]` split at LGM1F knots.
fn lgm1f_integrate_over_knots<T: Real>(
    lgm: &IrLgm1fParametrization<T>,
    t_s: f64,
    t_e: f64,
    mut integrand: impl FnMut(f64) -> T,
) -> T {
    if t_e <= t_s {
        return T::zero();
    }
    let mut knots = Vec::with_capacity(lgm.knot_times().len() + 2);
    knots.push(t_s);
    for &k in lgm.knot_times() {
        if k > t_s && k < t_e {
            knots.push(k);
        }
    }
    knots.push(t_e);
    let gl = gauss_legendre(16);
    let mut total = T::zero();
    for seg in knots.windows(2) {
        let (a, b) = (seg[0], seg[1]);
        if b <= a {
            continue;
        }
        let (mid, half) = (0.5 * (a + b), 0.5 * (b - a));
        let mut acc = T::zero();
        for (&x, &w) in gl.nodes().iter().zip(gl.weights().iter()) {
            acc += integrand(mid + half * x) * w;
        }
        total += acc * half;
    }
    total
}

/// Exact integrated LGM1F variance $\int_{t_s}^{t_e} (H(t_e) - H(u))^2 \alpha(u)^2\,du$.
fn lgm1f_ois_integrated_variance<T: Real>(
    lgm: &IrLgm1fParametrization<T>,
    t_s: f64,
    t_e: f64,
) -> T {
    let h_e = lgm.h(t_e);
    lgm1f_integrate_over_knots(lgm, t_s, t_e, |u| {
        let x = (h_e - lgm.h(u)) * lgm.alpha(u);
        x * x
    })
}

/// Exact integrated payment-delay covariance $\int_{t_s}^{t_e} (H(t_e) - H(u))(H(t_e) - H(t_p))\alpha(u)^2\,du$.
fn lgm1f_ois_delay_covariance<T: Real>(
    lgm: &IrLgm1fParametrization<T>,
    t_s: f64,
    t_e: f64,
    t_p: f64,
) -> T {
    if (t_p - t_e).abs() <= 1e-14 {
        return T::zero();
    }
    let h_e = lgm.h(t_e);
    let dh_ep = h_e - lgm.h(t_p);
    lgm1f_integrate_over_knots(lgm, t_s, t_e, |u| {
        let a_u = lgm.alpha(u);
        (h_e - lgm.h(u)) * dh_ep * a_u * a_u
    })
}

#[inline]
fn clamp_opt_rate<T: Real>(mut rate: T, cap: Option<T>, floor: Option<T>) -> T {
    if let Some(c) = cap {
        rate = rate.min_val(c);
    }
    if let Some(f) = floor {
        rate = rate.max_val(f);
    }
    rate
}

/// Undiscounted Black-76 call/put on lognormal forward $F > 0$, strike $K$, total log-std $\sigma_T \ge 0$.
#[inline]
fn black76_unit<T: Real>(forward: T, strike: T, total_std: T, is_call: bool) -> T {
    if strike.val() <= 0.0 {
        return if is_call { forward - strike } else { T::zero() };
    }
    if total_std.val() <= 1e-14 {
        let intrinsic = if is_call {
            forward - strike
        } else {
            strike - forward
        };
        return intrinsic.max_val(T::zero());
    }
    let d1 = ((forward / strike).ln() + T::from_f64(0.5) * total_std * total_std) / total_std;
    let d2 = d1 - total_std;
    if is_call {
        forward * d1.norm_cdf() - strike * d2.norm_cdf()
    } else {
        strike * (-d2).norm_cdf() - forward * (-d1).norm_cdf()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CashflowStatus {
    Open,
    Cached,
    Done,
}

#[derive(Clone, Debug)]
enum ResolvedCfKind<T: Real> {
    Deterministic {
        signed_amount: T,
        p0_pay: T,
        t_pay: f64,
    },
    Ibor {
        signed_notional_accrual: T,
        index_accrual: f64,
        gearing: T,
        spread: T,
        cap: Option<T>,
        floor: Option<T>,
        t_fixing: f64,
        t_start: f64,
        t_end: f64,
        t_pay: f64,
        p0_f_start: T,
        p0_f_end: T,
        p0_d_pay: T,
    },
    Ois {
        signed_notional: T,
        accrual_fraction: f64,
        gearing: T,
        spread: T,
        cap: Option<T>,
        floor: Option<T>,
        accrued_factor: T,
        t_rem_start: f64,
        t_end: f64,
        t_pay: f64,
        p0_f_start: T,
        p0_f_end: T,
        p0_d_pay: T,
    },
}

#[derive(Clone, Debug)]
struct ResolvedCashflow<T: Real> {
    belongs_max_time: f64,
    max_estimation_time: Option<f64>,
    exact_estimation_time: Option<f64>,
    coupon_start_time: Option<f64>,
    coupon_end_time: Option<f64>,
    notice_lag_years: f64,
    kind: ResolvedCfKind<T>,
}

impl<T: Real> ResolvedCashflow<T> {
    #[inline]
    fn is_part_of_underlying(&self, t: f64) -> bool {
        t <= self.belongs_max_time + 1e-11
    }

    #[inline]
    fn can_be_estimated(&self, t: f64) -> bool {
        match (self.max_estimation_time, self.exact_estimation_time) {
            (Some(t_max), _) => t <= t_max + 1e-11,
            (None, Some(t_exact)) => (t - t_exact).abs() <= 1e-11,
            (None, None) => false,
        }
    }

    #[inline]
    fn must_be_estimated(&self, t: f64) -> bool {
        match (self.max_estimation_time, self.exact_estimation_time) {
            (Some(_), _) => false,
            (None, Some(t_exact)) => t <= t_exact + 1e-11,
            (None, None) => false,
        }
    }

    #[inline]
    fn coupon_ratio(&self, t: f64) -> f64 {
        match (self.coupon_start_time, self.coupon_end_time) {
            (Some(ts), Some(te)) if te > ts => {
                ((te - t - self.notice_lag_years) / (te - ts)).clamp(0.0, 1.0)
            }
            _ => 1.0,
        }
    }

    /// Evaluate numeraire-deflated PV $V(t, z_k) / N(t, z_k)$ across the spatial grid `z_grid`.
    fn deflated_pv(&self, lgm: &IrLgm1fParametrization<T>, t: f64, z_grid: &[T]) -> Vec<T> {
        let zeta_t = lgm.zeta(t);
        let half = T::from_f64(0.5);
        let reduced_bond = |p0_mat: T, t_mat: f64, z: T| -> T {
            let h_mat = lgm.h(t_mat);
            p0_mat * (-h_mat * z - half * h_mat * h_mat * zeta_t).exp()
        };

        match &self.kind {
            ResolvedCfKind::Deterministic {
                signed_amount,
                p0_pay,
                t_pay,
            } => {
                let h_p = lgm.h(*t_pay);
                let drift = -half * h_p * h_p * zeta_t;
                let coeff = *signed_amount * *p0_pay;
                z_grid
                    .iter()
                    .map(|&z| coeff * (-h_p * z + drift).exp())
                    .collect()
            }
            ResolvedCfKind::Ibor {
                signed_notional_accrual,
                index_accrual,
                gearing,
                spread,
                cap,
                floor,
                t_fixing,
                t_start,
                t_end,
                t_pay,
                p0_f_start,
                p0_f_end,
                p0_d_pay,
            } => {
                let (h_s, h_e, h_p) = (lgm.h(*t_start), lgm.h(*t_end), lgm.h(*t_pay));
                let dh_es = h_e - h_s;
                let has_opt = cap.is_some() || floor.is_some();
                let delay = if has_opt {
                    T::one()
                } else {
                    (dh_es * (h_e - h_p) * (lgm.zeta((*t_fixing).max(t)) - zeta_t)).exp()
                };
                let fwd_ratio0 = (*p0_f_start / *p0_f_end) * delay;
                let h2_diff_half = half * (h_e * h_e - h_s * h_s) * zeta_t;
                let inv_idx = 1.0 / *index_accrual;

                z_grid
                    .iter()
                    .map(|&z| {
                        let ratio = fwd_ratio0 * (dh_es * z + h2_diff_half).exp();
                        let rate = clamp_opt_rate(
                            *gearing * ((ratio - T::one()) * inv_idx) + *spread,
                            *cap,
                            *floor,
                        );
                        *signed_notional_accrual * rate * reduced_bond(*p0_d_pay, *t_pay, z)
                    })
                    .collect()
            }
            ResolvedCfKind::Ois {
                signed_notional,
                accrual_fraction,
                gearing,
                spread,
                cap,
                floor,
                accrued_factor,
                t_rem_start,
                t_end,
                t_pay,
                p0_f_start,
                p0_f_end,
                p0_d_pay,
            } => {
                let (h_s, h_e, h_p) = (lgm.h(*t_rem_start), lgm.h(*t_end), lgm.h(*t_pay));
                let dh_es = h_e - h_s;
                let has_opt = cap.is_some() || floor.is_some();
                let t_lo = (*t_rem_start).max(t);
                let zeta_s = lgm.zeta(t_lo);
                let delay = (dh_es * (h_e - h_p) * (zeta_s - zeta_t)
                    + lgm1f_ois_delay_covariance(lgm, t_lo, *t_end, *t_pay))
                .exp();
                let fwd_ratio0 = *accrued_factor * (*p0_f_start / *p0_f_end) * delay;
                let h2_diff_half = half * (h_e * h_e - h_s * h_s) * zeta_t;
                let tau = *accrual_fraction;
                let std_ois = if has_opt {
                    let v = lgm1f_ois_integrated_variance(lgm, t_lo, *t_end);
                    if v.val() > 0.0 { v.sqrt() } else { T::zero() }
                } else {
                    T::zero()
                };

                z_grid
                    .iter()
                    .map(|&z| {
                        let f_y = fwd_ratio0 * (dh_es * z + h2_diff_half).exp();
                        let amt = if !has_opt {
                            *signed_notional * (*gearing * (f_y - T::one()) + *spread * tau)
                        } else {
                            let mut eff_rate = *gearing * ((f_y - T::one()) / tau) + *spread;
                            if gearing.val().abs() > 0.0 {
                                let scale = gearing.abs() / tau;
                                let pos_g = gearing.val() > 0.0;
                                if let Some(c) = cap {
                                    let k_y = T::one() + (*c - *spread) * tau / *gearing;
                                    eff_rate -= scale * black76_unit(f_y, k_y, std_ois, pos_g);
                                }
                                if let Some(f) = floor {
                                    let k_y = T::one() + (*f - *spread) * tau / *gearing;
                                    eff_rate += scale * black76_unit(f_y, k_y, std_ois, !pos_g);
                                }
                            } else {
                                eff_rate = clamp_opt_rate(eff_rate, *cap, *floor);
                            }
                            (*signed_notional * tau) * eff_rate
                        };
                        amt * reduced_bond(*p0_d_pay, *t_pay, z)
                    })
                    .collect()
            }
        }
    }
}

/// Abstract backward rollback interface shared by [`LgmConvolutionSolver`] and [`LgmFdSolver`].
trait BackwardSolverBackend<T: Real> {
    fn grid_size(&self) -> usize;
    fn state_grid(&self, lgm: &IrLgm1fParametrization<T>, t: f64, t_max: f64) -> Vec<T>;
    fn rollback(
        &self,
        lgm: &IrLgm1fParametrization<T>,
        values: &[T],
        t1: f64,
        t0: f64,
        t_max: f64,
        after_discontinuity: bool,
    ) -> Result<Vec<T>, MultiLegLgmError>;
    fn value_at_zero(&self, values: &[T]) -> T;
    fn smooth_exercise_eps(&self) -> Option<f64>;
}

/// Shared backward induction engine (`QuantExt::NumericLgmMultiLegOptionEngineBase::calculate`).
#[allow(clippy::too_many_arguments)]
fn run_multileg_backward_induction<
    T: Real,
    D: YieldTermStructure<T> + ?Sized,
    F: YieldTermStructure<T> + ?Sized,
    B: BackwardSolverBackend<T>,
>(
    option: &DatedMultiLegOption<T>,
    as_of: Date,
    lgm: &IrLgm1fParametrization<T>,
    discount_curve: &D,
    forward_curve: &F,
    clock: &DayCounter,
    backend: &B,
) -> Result<MultiLegOptionValuation<T>, MultiLegLgmError> {
    let d_ref = discount_curve.reference_date();
    let f_ref = forward_curve.reference_date();
    if as_of < d_ref || as_of < f_ref {
        return Err(MultiLegLgmError::InvalidDates(
            "as_of precedes discount or forward curve reference_date",
        ));
    }
    let t_asof_d = time_from_date(d_ref, as_of, clock)?;
    let t_asof_f = time_from_date(f_ref, as_of, clock)?;
    let df_d_asof = crate::checked_discount_factor(
        discount_curve,
        t_asof_d,
        "discount df at as_of",
        MultiLegLgmError::InvalidDates,
        MultiLegLgmError::Numerical,
    )?;
    let df_f_asof = crate::checked_discount_factor(
        forward_curve,
        t_asof_f,
        "forward df at as_of",
        MultiLegLgmError::InvalidDates,
        MultiLegLgmError::Numerical,
    )?;

    let df_d = |d: Date| -> Result<T, MultiLegLgmError> {
        let t = time_from_date(d_ref, d, clock)?;
        Ok(crate::checked_discount_factor(
            discount_curve,
            t,
            "discount curve df",
            MultiLegLgmError::InvalidDates,
            MultiLegLgmError::Numerical,
        )? / df_d_asof)
    };
    let df_f = |d: Date| -> Result<T, MultiLegLgmError> {
        let t = time_from_date(f_ref, d, clock)?;
        Ok(crate::checked_discount_factor(
            forward_curve,
            t,
            "forward curve df",
            MultiLegLgmError::InvalidDates,
            MultiLegLgmError::Numerical,
        )? / df_f_asof)
    };

    let notice = option.notice_period.as_ref();
    let shift_back_notice = |d: Date| -> Result<Date, MultiLegLgmError> {
        match notice {
            Some(np) if np.days > 0 => {
                Ok(np
                    .calendar
                    .try_advance(d, Period::Days(-np.days), np.convention, false)?)
            }
            _ => Ok(d),
        }
    };
    let notice_lag_years = notice.map_or(0.0, |np| (np.days as f64) / 365.25);

    let t_rel = |d: Date| time_from_date(as_of, d, clock);
    let belongs_time = |s: Date, e: Date| -> Result<f64, MultiLegLgmError> {
        t_rel(shift_back_notice(if option.mid_coupon_exercise {
            e
        } else {
            s
        })?)
    };

    // 1. Build active cashflows (payment_date > as_of).
    let mut cashflows: Vec<ResolvedCashflow<T>> = Vec::new();
    for leg in &option.legs {
        let sign = if leg.is_payer { -T::one() } else { T::one() };
        for cf in &leg.cashflows {
            match cf {
                MultiLegCashflow::FixedCoupon {
                    accrual_start,
                    accrual_end,
                    payment_date,
                    notional,
                    rate,
                    accrual_fraction,
                } if *payment_date > as_of => {
                    let t_pay = t_rel(*payment_date)?.max(0.0);
                    cashflows.push(ResolvedCashflow {
                        belongs_max_time: belongs_time(*accrual_start, *accrual_end)?,
                        max_estimation_time: Some(t_pay),
                        exact_estimation_time: None,
                        coupon_start_time: option
                            .mid_coupon_exercise
                            .then_some(t_rel(*accrual_start)?),
                        coupon_end_time: option.mid_coupon_exercise.then_some(t_rel(*accrual_end)?),
                        notice_lag_years,
                        kind: ResolvedCfKind::Deterministic {
                            signed_amount: sign * *notional * *rate * *accrual_fraction,
                            p0_pay: df_d(*payment_date)?,
                            t_pay,
                        },
                    });
                }
                MultiLegCashflow::IborCoupon {
                    accrual_start,
                    accrual_end,
                    fixing_date,
                    fixing_start,
                    fixing_end,
                    payment_date,
                    notional,
                    accrual_fraction,
                    index_accrual_fraction,
                    gearing,
                    spread,
                    cap,
                    floor,
                    historical_fixing,
                } if *payment_date > as_of => {
                    let t_pay = t_rel(*payment_date)?.max(0.0);
                    let t_fix = t_rel(*fixing_date)?;
                    let p0_d_pay = df_d(*payment_date)?;
                    let fixed_ibor = if let Some(h) = historical_fixing {
                        Some(*h)
                    } else if t_fix <= 0.0 {
                        let p0_fs = if *fixing_start <= as_of {
                            T::one()
                        } else {
                            df_f(*fixing_start)?
                        };
                        Some((p0_fs / df_f(*fixing_end)? - T::one()) / *index_accrual_fraction)
                    } else {
                        None
                    };
                    let (max_est, exact_est, kind) = if let Some(ibor) = fixed_ibor {
                        let rate = clamp_opt_rate(*gearing * ibor + *spread, *cap, *floor);
                        (
                            Some(t_pay),
                            None,
                            ResolvedCfKind::Deterministic {
                                signed_amount: sign * *notional * *accrual_fraction * rate,
                                p0_pay: p0_d_pay,
                                t_pay,
                            },
                        )
                    } else {
                        let has_opt = cap.is_some() || floor.is_some();
                        (
                            (!has_opt).then_some(t_fix),
                            has_opt.then_some(t_fix),
                            ResolvedCfKind::Ibor {
                                signed_notional_accrual: sign * *notional * *accrual_fraction,
                                index_accrual: *index_accrual_fraction,
                                gearing: *gearing,
                                spread: *spread,
                                cap: *cap,
                                floor: *floor,
                                t_fixing: t_fix,
                                t_start: t_rel(*fixing_start)?.max(0.0),
                                t_end: t_rel(*fixing_end)?.max(0.0),
                                t_pay,
                                p0_f_start: df_f(*fixing_start)?,
                                p0_f_end: df_f(*fixing_end)?,
                                p0_d_pay,
                            },
                        )
                    };
                    cashflows.push(ResolvedCashflow {
                        belongs_max_time: belongs_time(*accrual_start, *accrual_end)?,
                        max_estimation_time: max_est,
                        exact_estimation_time: exact_est,
                        coupon_start_time: option
                            .mid_coupon_exercise
                            .then_some(t_rel(*accrual_start)?),
                        coupon_end_time: option.mid_coupon_exercise.then_some(t_rel(*accrual_end)?),
                        notice_lag_years,
                        kind,
                    });
                }
                MultiLegCashflow::OisCoupon {
                    accrual_start,
                    accrual_end,
                    payment_date,
                    notional,
                    accrual_fraction,
                    gearing,
                    spread,
                    cap,
                    floor,
                    accrued_compound_factor,
                    remaining_start,
                } if *payment_date > as_of => {
                    let t_pay = t_rel(*payment_date)?.max(0.0);
                    let p0_d_pay = df_d(*payment_date)?;
                    let accrued = accrued_compound_factor.unwrap_or_else(T::one);
                    let rem_start = remaining_start.unwrap_or(*accrual_start).max(as_of);
                    let (max_est, exact_est, kind) = if rem_start >= *accrual_end {
                        let rate = clamp_opt_rate(
                            *gearing * ((accrued - T::one()) / *accrual_fraction) + *spread,
                            *cap,
                            *floor,
                        );
                        (
                            Some(t_pay),
                            None,
                            ResolvedCfKind::Deterministic {
                                signed_amount: sign * *notional * *accrual_fraction * rate,
                                p0_pay: p0_d_pay,
                                t_pay,
                            },
                        )
                    } else {
                        let t_rem = t_rel(rem_start)?.max(0.0);
                        let has_opt = cap.is_some() || floor.is_some();
                        (
                            (!has_opt).then_some(t_rem),
                            has_opt.then_some(t_rem),
                            ResolvedCfKind::Ois {
                                signed_notional: sign * *notional,
                                accrual_fraction: *accrual_fraction,
                                gearing: *gearing,
                                spread: *spread,
                                cap: *cap,
                                floor: *floor,
                                accrued_factor: accrued,
                                t_rem_start: t_rem,
                                t_end: t_rel(*accrual_end)?.max(0.0),
                                t_pay,
                                p0_f_start: df_f(rem_start)?,
                                p0_f_end: df_f(*accrual_end)?,
                                p0_d_pay,
                            },
                        )
                    };
                    cashflows.push(ResolvedCashflow {
                        belongs_max_time: belongs_time(*accrual_start, *accrual_end)?,
                        max_estimation_time: max_est,
                        exact_estimation_time: exact_est,
                        coupon_start_time: option
                            .mid_coupon_exercise
                            .then_some(t_rel(*accrual_start)?),
                        coupon_end_time: option.mid_coupon_exercise.then_some(t_rel(*accrual_end)?),
                        notice_lag_years,
                        kind,
                    });
                }
                MultiLegCashflow::SimpleCashFlow {
                    payment_date,
                    amount,
                } if *payment_date > as_of => {
                    let t_pay = t_rel(*payment_date)?.max(0.0);
                    cashflows.push(ResolvedCashflow {
                        belongs_max_time: t_rel(shift_back_notice(*payment_date)?)?,
                        max_estimation_time: Some(t_pay),
                        exact_estimation_time: None,
                        coupon_start_time: None,
                        coupon_end_time: None,
                        notice_lag_years: 0.0,
                        kind: ResolvedCfKind::Deterministic {
                            signed_amount: sign * *amount,
                            p0_pay: df_d(*payment_date)?,
                            t_pay,
                        },
                    });
                }
                _ => {}
            }
        }
    }

    // 2. Collect exercise times and optional rebates.
    struct ExerciseEntry<U: Real> {
        time: f64,
        rebate: Option<(U, f64, U)>,
    }
    let resolve_rebate =
        |r: Option<&MultiLegRebate<T>>| -> Result<Option<(T, f64, T)>, MultiLegLgmError> {
            match r {
                Some(rb) if rb.payment_date > as_of => Ok(Some((
                    rb.amount,
                    time_from_date(as_of, rb.payment_date, clock)?.max(0.0),
                    df_d(rb.payment_date)?,
                ))),
                Some(rb) => Ok(Some((rb.amount, 0.0, T::one()))),
                None => Ok(None),
            }
        };
    let mut exercises: Vec<ExerciseEntry<T>> = Vec::new();
    let has_exercise_spec = !matches!(option.exercise, MultiLegExercise::None);
    match &option.exercise {
        MultiLegExercise::None => {}
        MultiLegExercise::European {
            exercise_date,
            rebate,
        } if *exercise_date >= as_of => {
            exercises.push(ExerciseEntry {
                time: time_from_date(as_of, *exercise_date, clock)?.max(0.0),
                rebate: resolve_rebate(rebate.as_ref())?,
            });
        }
        MultiLegExercise::European { .. } => {}
        MultiLegExercise::Bermudan {
            exercise_dates,
            rebates,
        } => {
            for (idx, &ex_date) in exercise_dates.iter().enumerate() {
                if ex_date >= as_of {
                    exercises.push(ExerciseEntry {
                        time: time_from_date(as_of, ex_date, clock)?.max(0.0),
                        rebate: resolve_rebate(rebates.as_ref().and_then(|v| v.get(idx)))?,
                    });
                }
            }
        }
    }

    // 3. Build sorted unique backward time grid containing 0.0, exercise times, and exact cf times.
    let mut raw_times: Vec<f64> = vec![0.0];
    for ex in &exercises {
        raw_times.push(ex.time);
    }
    for cf in &cashflows {
        if let Some(t_exact) = cf.exact_estimation_time
            && t_exact > 0.0
        {
            raw_times.push(t_exact);
        }
    }
    raw_times.sort_by(|a, b| a.total_cmp(b));
    let mut time_grid: Vec<f64> = Vec::with_capacity(raw_times.len());
    for t in raw_times {
        if time_grid
            .last()
            .is_none_or(|&prev| (t - prev).abs() > 1e-11)
        {
            time_grid.push(t);
        }
    }
    let t_max = *time_grid.last().unwrap_or(&0.0);

    // 4. Backward induction across time_grid.
    let n_grid = backend.grid_size();
    let smooth_eps = backend.smooth_exercise_eps();
    let mut underlying_npv = vec![T::zero(); n_grid];
    let mut option_npv = vec![T::zero(); n_grid];
    let mut cache: Vec<Option<Vec<T>>> = vec![None; cashflows.len()];
    let mut cache_discontinuity: Vec<bool> = vec![false; cashflows.len()];
    let mut status: Vec<CashflowStatus> = vec![CashflowStatus::Open; cashflows.len()];
    let mut european_npvs: Vec<Vec<T>> = vec![vec![T::zero(); n_grid]; exercises.len()];
    let mut euro_active: Vec<bool> = vec![false; exercises.len()];
    let mut euro_discontinuity: Vec<bool> = vec![false; exercises.len()];

    let mut option_discontinuity = false;

    for step_idx in (0..time_grid.len()).rev() {
        let t_from = time_grid[step_idx];
        let t_to = if step_idx > 0 {
            time_grid[step_idx - 1]
        } else {
            t_from
        };

        let z_grid = backend.state_grid(lgm, t_from, t_max);
        let mut provisional = vec![T::zero(); n_grid];
        let mut provisional_non_cached = vec![T::zero(); n_grid];

        let add_scaled = |dst: &mut [T], src: &[T], scale: f64| {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += s * scale;
            }
        };
        for i in 0..cashflows.len() {
            if status[i] == CashflowStatus::Done {
                continue;
            }
            if cashflows[i].is_part_of_underlying(t_from) {
                let ratio = cashflows[i].coupon_ratio(t_from);
                let is_broken = (ratio - 1.0).abs() > 1e-11;
                if status[i] == CashflowStatus::Cached {
                    if let Some(ref cached) = cache[i] {
                        if is_broken {
                            add_scaled(&mut provisional, cached, ratio);
                        } else {
                            add_scaled(&mut underlying_npv, cached, 1.0);
                            cache[i] = None;
                            cache_discontinuity[i] = false;
                            status[i] = CashflowStatus::Done;
                        }
                    }
                } else if cashflows[i].can_be_estimated(t_from) {
                    let vals = cashflows[i].deflated_pv(lgm, t_from, &z_grid);
                    if is_broken {
                        add_scaled(&mut provisional, &vals, ratio);
                        cache[i] = Some(vals);
                        cache_discontinuity[i] = cashflows[i].exact_estimation_time.is_some();
                        status[i] = CashflowStatus::Cached;
                    } else {
                        add_scaled(&mut underlying_npv, &vals, 1.0);
                        status[i] = CashflowStatus::Done;
                    }
                } else {
                    let vals = cashflows[i].deflated_pv(lgm, t_from, &z_grid);
                    add_scaled(&mut provisional_non_cached, &vals, ratio);
                }
            } else if cashflows[i].must_be_estimated(t_from) && status[i] == CashflowStatus::Open {
                cache[i] = Some(cashflows[i].deflated_pv(lgm, t_from, &z_grid));
                cache_discontinuity[i] = true;
                status[i] = CashflowStatus::Cached;
            }
        }

        // Process exercise opportunity if t_from matches an exercise date.
        if let Some((ex_idx, ex)) = exercises
            .iter()
            .enumerate()
            .find(|(_, e)| (e.time - t_from).abs() <= 1e-11)
        {
            let zeta_t = lgm.zeta(t_from);
            let half = T::from_f64(0.5);
            let rebate_grid: Vec<T> = match ex.rebate {
                Some((amt, t_rb, p0_rb)) => {
                    let h_rb = lgm.h(t_rb);
                    let drift = -half * h_rb * h_rb * zeta_t;
                    z_grid
                        .iter()
                        .map(|&z| amt * p0_rb * (-h_rb * z + drift).exp())
                        .collect()
                }
                None => vec![T::zero(); n_grid],
            };
            for k in 0..n_grid {
                let ex_val =
                    underlying_npv[k] + provisional[k] + provisional_non_cached[k] + rebate_grid[k];
                option_npv[k] = smooth_or_exact_max(option_npv[k], ex_val, smooth_eps);
                european_npvs[ex_idx][k] = smooth_or_exact_max(T::zero(), ex_val, smooth_eps);
            }
            option_discontinuity = true;
            euro_active[ex_idx] = true;
            euro_discontinuity[ex_idx] = true;
        }

        // Roll back from t_from to t_to.
        if t_from > t_to {
            underlying_npv = backend.rollback(lgm, &underlying_npv, t_from, t_to, t_max, false)?;
            option_npv =
                backend.rollback(lgm, &option_npv, t_from, t_to, t_max, option_discontinuity)?;
            option_discontinuity = false;

            for ex_idx in 0..exercises.len() {
                if euro_active[ex_idx] {
                    let disc_flag = euro_discontinuity[ex_idx];
                    european_npvs[ex_idx] = backend.rollback(
                        lgm,
                        &european_npvs[ex_idx],
                        t_from,
                        t_to,
                        t_max,
                        disc_flag,
                    )?;
                    euro_discontinuity[ex_idx] = false;
                }
            }
            for i in 0..cashflows.len() {
                if let Some(ref c_vals) = cache[i] {
                    let disc_flag = cache_discontinuity[i];
                    cache[i] = Some(backend.rollback(lgm, c_vals, t_from, t_to, t_max, disc_flag)?);
                    cache_discontinuity[i] = false;
                }
            }
        } else if step_idx == 0 {
            add_scaled(&mut underlying_npv, &provisional_non_cached, 1.0);
            for i in 0..cashflows.len() {
                if status[i] == CashflowStatus::Open {
                    let vals = cashflows[i].deflated_pv(lgm, 0.0, &z_grid);
                    add_scaled(&mut underlying_npv, &vals, 1.0);
                    status[i] = CashflowStatus::Done;
                }
            }
        }
    }

    let mut und_at_zero = backend.value_at_zero(&underlying_npv);
    for c in cache.into_iter().flatten() {
        und_at_zero += backend.value_at_zero(&c);
    }
    let opt_at_zero = if has_exercise_spec {
        backend.value_at_zero(&option_npv)
    } else {
        und_at_zero
    };
    let euro_out: Vec<T> = european_npvs
        .iter()
        .map(|v| backend.value_at_zero(v))
        .collect();

    if !opt_at_zero.all_lanes_finite()
        || !und_at_zero.all_lanes_finite()
        || euro_out.iter().any(|v| !v.all_lanes_finite())
    {
        return Err(MultiLegLgmError::Numerical(
            "non-finite multi-leg LGM valuation",
        ));
    }

    Ok(MultiLegOptionValuation {
        npv: opt_at_zero,
        underlying_npv: und_at_zero,
        european_npvs: euro_out,
    })
}

// =============================================================================
// Solver 1: LgmConvolutionSolver (QuantExt::LgmConvolutionSolver2)
// =============================================================================

/// Gaussian transition quadrature rule for [`LgmConvolutionSolver`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LgmConvolutionQuadrature {
    /// Exact Hagan (2015) / `QuantExt::LgmConvolutionSolver2` piecewise-linear hat-function weights
    /// over $2 m_y + 1$ uniformly spaced standard-normal nodes on $[-s_y, +s_y]$.
    #[default]
    HaganLinear,
    /// Probabilists' Gauss–Hermite quadrature of order $2 m_y + 1$.
    GaussHermite,
}

/// Spatial interpolation mode for [`LgmConvolutionSolver`] rollbacks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LgmConvolutionInterpolation {
    /// AD-safe piecewise-linear interpolation with flat tail extrapolation (`LgmConvolutionSolver2`).
    #[default]
    Linear,
    /// AD-safe natural cubic spline interpolation on the uniform $z$-grid with flat tail extrapolation.
    NaturalCubic,
}

/// Numerical convolution backward solver for LGM1F (`QuantExt::LgmConvolutionSolver2`).
///
/// Uses a spatial $z$-grid of $2 m_x + 1$ nodes spanning $[-s_x \sqrt{\zeta(t)}, +s_x \sqrt{\zeta(t)}]$
/// (with $m_x = \lfloor s_x n_x + 0.5 \rfloor$) and $2 m_y + 1$ transition quadrature nodes.
#[derive(Clone, Debug, PartialEq)]
pub struct LgmConvolutionSolver {
    pub sx: f64,
    pub nx: usize,
    pub sy: f64,
    pub ny: usize,
    pub quadrature: LgmConvolutionQuadrature,
    pub interpolation: LgmConvolutionInterpolation,
    pub smooth_exercise_eps: Option<f64>,
    mx: usize,
    my: usize,
    y_nodes: Vec<f64>,
    y_weights: Vec<f64>,
}

impl LgmConvolutionSolver {
    /// Standard normal PDF $\phi(x)$.
    #[inline]
    fn norm_pdf(x: f64) -> f64 {
        (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
    }

    /// Standard normal CDF $\Phi(x)$.
    #[inline]
    fn norm_cdf(x: f64) -> f64 {
        Real::norm_cdf(x)
    }

    /// Construct a validated [`LgmConvolutionSolver`] with Hagan linear weights and linear interpolation.
    pub fn new(sy: f64, ny: usize, sx: f64, nx: usize) -> Result<Self, MultiLegLgmError> {
        Self::with_options(
            sy,
            ny,
            sx,
            nx,
            LgmConvolutionQuadrature::HaganLinear,
            LgmConvolutionInterpolation::Linear,
            None,
        )
    }

    /// Construct a validated [`LgmConvolutionSolver`] with custom quadrature, interpolation, and
    /// optional smooth exercise regularization.
    pub fn with_options(
        sy: f64,
        ny: usize,
        sx: f64,
        nx: usize,
        quadrature: LgmConvolutionQuadrature,
        interpolation: LgmConvolutionInterpolation,
        smooth_exercise_eps: Option<f64>,
    ) -> Result<Self, MultiLegLgmError> {
        req_terms(
            sx.is_finite()
                && sx > 0.0
                && nx > 0
                && sy.is_finite()
                && sy > 0.0
                && ny > 0
                && smooth_exercise_eps.is_none_or(|e| e.is_finite() && e >= 0.0),
            "invalid LgmConvolutionSolver grid parameters",
        )?;
        let mx = (sx * (nx as f64) + 0.5).floor() as usize;
        let my = (sy * (ny as f64) + 0.5).floor() as usize;
        req_terms(mx > 0 && my > 0, "mx and my must be >= 1")?;

        let (y_nodes, y_weights) = match quadrature {
            LgmConvolutionQuadrature::HaganLinear => {
                let h = 1.0 / (ny as f64);
                let n_y = 2 * my + 1;
                let mut y = vec![0.0; n_y];
                let mut w = vec![0.0; n_y];
                for i in 0..n_y {
                    let yi = h * ((i as isize - my as isize) as f64);
                    y[i] = yi;
                    let wi = if i == 0 || i == 2 * my {
                        let y0 = -h * (my as f64);
                        (1.0 + y0 / h) * Self::norm_cdf(y0 + h) - (y0 / h) * Self::norm_cdf(y0)
                            + (Self::norm_pdf(y0 + h) - Self::norm_pdf(y0)) / h
                    } else {
                        (1.0 + yi / h) * Self::norm_cdf(yi + h)
                            - 2.0 * (yi / h) * Self::norm_cdf(yi)
                            - (1.0 - yi / h) * Self::norm_cdf(yi - h)
                            + (Self::norm_pdf(yi + h) - 2.0 * Self::norm_pdf(yi)
                                + Self::norm_pdf(yi - h))
                                / h
                    };
                    if wi < -1e-10 {
                        return Err(MultiLegLgmError::Numerical(
                            "negative Hagan convolution quadrature weight",
                        ));
                    }
                    w[i] = wi.max(0.0);
                }
                (y, w)
            }
            LgmConvolutionQuadrature::GaussHermite => {
                let n_y = 2 * my + 1;
                let rule = probabilist_gauss_hermite(n_y)?;
                (rule.nodes().to_vec(), rule.weights().to_vec())
            }
        };

        Ok(Self {
            sx,
            nx,
            sy,
            ny,
            quadrature,
            interpolation,
            smooth_exercise_eps,
            mx,
            my,
            y_nodes,
            y_weights,
        })
    }

    /// Number of spatial grid points $2 m_x + 1$.
    #[inline]
    pub fn grid_size(&self) -> usize {
        2 * self.mx + 1
    }

    /// Number of transition quadrature nodes $2 m_y + 1$.
    #[inline]
    pub fn quadrature_size(&self) -> usize {
        2 * self.my + 1
    }

    /// Spatial state grid $z_k(t) = (k - m_x) \frac{\sqrt{\zeta(t)}}{n_x}$ for $k = 0, \dots, 2 m_x$.
    pub fn state_grid<T: Real>(&self, lgm: &IrLgm1fParametrization<T>, t: f64) -> Vec<T> {
        let n = self.grid_size();
        if t <= 0.0 {
            return vec![T::zero(); n];
        }
        let dx = lgm.sqrt_zeta(t) / (self.nx as f64);
        (0..n)
            .map(|k| dx * ((k as isize - self.mx as isize) as f64))
            .collect()
    }

    /// Compute AD-safe natural cubic spline second derivatives on unit-spaced grid $0, 1, \dots, n-1$.
    fn uniform_natural_cubic_m<T: Real>(values: &[T]) -> Vec<T> {
        let n = values.len();
        let mut m = vec![T::zero(); n];
        if n <= 2 {
            return m;
        }
        let inner = n - 2;
        let lo = vec![T::one(); inner.saturating_sub(1)];
        let di = vec![T::from_f64(4.0); inner];
        let up = vec![T::one(); inner.saturating_sub(1)];
        let mut rhs = vec![T::zero(); inner];
        for (j, rhs_j) in rhs.iter_mut().enumerate() {
            let i = j + 1;
            *rhs_j = T::from_f64(6.0) * (values[i + 1] - values[i] * 2.0 + values[i - 1]);
        }
        let mut scratch = vec![T::zero(); inner];
        solve_tridiagonal(&lo, &di, &up, &rhs, &mut m[1..n - 1], &mut scratch);
        m
    }

    #[inline]
    fn interp_at_index<T: Real>(values: &[T], spline_m: Option<&[T]>, kp: T, last_idx: usize) -> T {
        let kp_val = kp.val();
        if kp_val <= 0.0 {
            return values[0];
        }
        let max_f = last_idx as f64;
        if kp_val >= max_f {
            return values[last_idx];
        }
        let kk = (kp_val.floor() as usize).min(last_idx - 1);
        let b = kp - T::from_f64(kk as f64);
        let a = T::one() - b;
        match spline_m {
            None => a * values[kk] + b * values[kk + 1],
            Some(m) => {
                let sixth = T::from_f64(1.0 / 6.0);
                a * values[kk]
                    + b * values[kk + 1]
                    + ((a * a * a - a) * m[kk] + (b * b * b - b) * m[kk + 1]) * sixth
            }
        }
    }

    /// Roll numeraire-deflated values backward from `t1` to `t0` ($0 \le t_0 \le t_1$).
    pub fn rollback<T: Real>(
        &self,
        lgm: &IrLgm1fParametrization<T>,
        values: &[T],
        t1: f64,
        t0: f64,
    ) -> Result<Vec<T>, MultiLegLgmError> {
        TapeScope::rollback_on_err(|| {
            let n = self.grid_size();
            req_terms(values.len() == n, "rollback values length mismatch")?;
            req_dates(
                t0.is_finite() && t1.is_finite() && t0 >= 0.0 && t0 <= t1 + 1e-12,
                "rollback requires 0 <= t0 <= t1",
            )?;
            if (t1 - t0).abs() <= 1e-14 {
                return Ok(values.to_vec());
            }
            let zeta1 = lgm.zeta(t1);
            let zeta0 = lgm.zeta(t0);
            let dzeta = zeta1 - zeta0;
            if zeta1.val() <= 0.0 || dzeta.val() <= 0.0 {
                return if t0 <= 1e-14 {
                    Ok(vec![values[self.mx]; n])
                } else {
                    Ok(values.to_vec())
                };
            }

            let sigma1 = lgm.sqrt_zeta(t1);
            let dx1 = sigma1 / (self.nx as f64);
            let last_idx = n - 1;
            let mx_f = self.mx as f64;
            let spline_m = match self.interpolation {
                LgmConvolutionInterpolation::Linear => None,
                LgmConvolutionInterpolation::NaturalCubic => {
                    Some(Self::uniform_natural_cubic_m(values))
                }
            };

            if t0 <= 1e-14 {
                // Rollback to t0 = 0: z_0 = 0, so z_1 ~ N(0, zeta(t1)), kp = nx * y_i + mx.
                let nx_f = self.nx as f64;
                let mut acc = T::zero();
                for (&yi, &wi) in self.y_nodes.iter().zip(self.y_weights.iter()) {
                    let kp = T::from_f64(nx_f * yi + mx_f);
                    let v_i = Self::interp_at_index(values, spline_m.as_deref(), kp, last_idx);
                    acc += v_i * wi;
                }
                Ok(vec![acc; n])
            } else {
                let std_step = dzeta.sqrt();
                let dx0 = lgm.sqrt_zeta(t0) / (self.nx as f64);
                let step_ratio = std_step / dx1;
                let grid_ratio = dx0 / dx1;
                let mut out = vec![T::zero(); n];
                for (k, out_k) in out.iter_mut().enumerate() {
                    let base = grid_ratio * ((k as isize - self.mx as isize) as f64) + mx_f;
                    let mut acc = T::zero();
                    for (&yi, &wi) in self.y_nodes.iter().zip(self.y_weights.iter()) {
                        let kp = base + step_ratio * yi;
                        let v_i = Self::interp_at_index(values, spline_m.as_deref(), kp, last_idx);
                        acc += v_i * wi;
                    }
                    *out_k = acc;
                }
                Ok(out)
            }
        })
    }

    /// Price a [`DatedMultiLegOption`] using this convolution solver.
    pub fn price<T: Real, D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        option: &DatedMultiLegOption<T>,
        as_of: Date,
        lgm: &IrLgm1fParametrization<T>,
        discount_curve: &D,
        forward_curve: &F,
        clock: &DayCounter,
    ) -> Result<MultiLegOptionValuation<T>, MultiLegLgmError> {
        TapeScope::rollback_on_err(|| {
            run_multileg_backward_induction(
                option,
                as_of,
                lgm,
                discount_curve,
                forward_curve,
                clock,
                self,
            )
        })
    }
}

impl<T: Real> BackwardSolverBackend<T> for LgmConvolutionSolver {
    fn grid_size(&self) -> usize {
        self.grid_size()
    }

    fn state_grid(&self, lgm: &IrLgm1fParametrization<T>, t: f64, _t_max: f64) -> Vec<T> {
        self.state_grid(lgm, t)
    }

    fn rollback(
        &self,
        lgm: &IrLgm1fParametrization<T>,
        values: &[T],
        t1: f64,
        t0: f64,
        _t_max: f64,
        _after_discontinuity: bool,
    ) -> Result<Vec<T>, MultiLegLgmError> {
        self.rollback(lgm, values, t1, t0)
    }

    fn value_at_zero(&self, values: &[T]) -> T {
        values[self.mx]
    }

    fn smooth_exercise_eps(&self) -> Option<f64> {
        self.smooth_exercise_eps
    }
}

// =============================================================================
// Solver 2: LgmFdSolver (Crank–Nicolson + Rannacher Half-Steps PDE Solver)
// =============================================================================

/// Crank–Nicolson finite-difference PDE solver with Rannacher implicit-Euler half-steps
/// for $\partial_t U + \frac{1}{2} \alpha(t)^2 \partial_{zz} U = 0$ under the LGM numeraire measure.
///
/// Uses a standardized spatial grid $\tilde{z}_i \in [-s_x, +s_x]$ with physical state
/// $z_i = \sqrt{\zeta(T_{\max})}\,\tilde{z}_i$, exact integrated variance step
/// $\Delta\tilde{\zeta} = (\zeta(t_{\text{hi}}) - \zeta(t_{\text{lo}})) / \zeta(T_{\max})$,
/// free-boundary ($\partial_{zz} U = 0$) endpoints, and Rannacher implicit-Euler half-step
/// damping immediately following exercise or cap/floor discontinuities.
#[derive(Clone, Debug, PartialEq)]
pub struct LgmFdSolver {
    pub state_grid_points: usize,
    pub time_steps_per_year: usize,
    pub sx: f64,
    /// Optional Tavella–Randall sinh concentration around $\tilde{z} = 0$ (`None` = uniform grid).
    pub sinh_concentration: Option<f64>,
    /// Number of full steps after a payoff discontinuity split into two implicit-Euler half-steps.
    pub rannacher_steps: usize,
    pub smooth_exercise_eps: Option<f64>,
    z_hat: Vec<f64>,
    d2_lower: Vec<f64>,
    d2_diag: Vec<f64>,
    d2_upper: Vec<f64>,
}

impl LgmFdSolver {
    /// Construct a validated [`LgmFdSolver`] with sensible defaults (`sx = 6.5`,
    /// `sinh_concentration = Some(2.0)`, `rannacher_steps = 2`).
    pub fn new(
        state_grid_points: usize,
        time_steps_per_year: usize,
    ) -> Result<Self, MultiLegLgmError> {
        Self::with_options(
            state_grid_points,
            time_steps_per_year,
            6.5,
            Some(2.0),
            2,
            None,
        )
    }

    /// Construct a validated [`LgmFdSolver`] with full grid and Rannacher configuration.
    pub fn with_options(
        state_grid_points: usize,
        time_steps_per_year: usize,
        sx: f64,
        sinh_concentration: Option<f64>,
        rannacher_steps: usize,
        smooth_exercise_eps: Option<f64>,
    ) -> Result<Self, MultiLegLgmError> {
        req_terms(
            state_grid_points >= 5
                && time_steps_per_year > 0
                && sx.is_finite()
                && sx > 0.0
                && sinh_concentration.is_none_or(|c| c.is_finite() && c > 0.0)
                && smooth_exercise_eps.is_none_or(|e| e.is_finite() && e >= 0.0),
            "invalid LgmFdSolver grid parameters",
        )?;

        let n = state_grid_points;
        let mut z_hat: Vec<f64> = (0..n)
            .map(|i| {
                let u = -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
                match sinh_concentration {
                    Some(c) => c * (u * (sx / c).asinh()).sinh(),
                    None => sx * u,
                }
            })
            .collect();
        if n % 2 == 1 {
            z_hat[n / 2] = 0.0;
        }

        let (mut d2_lower, mut d2_diag, mut d2_upper) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 1..n - 1 {
            let (hm, hp) = (z_hat[i] - z_hat[i - 1], z_hat[i + 1] - z_hat[i]);
            d2_lower[i] = 2.0 / (hm * (hm + hp));
            d2_diag[i] = -2.0 / (hm * hp);
            d2_upper[i] = 2.0 / (hp * (hm + hp));
        }

        Ok(Self {
            state_grid_points: n,
            time_steps_per_year,
            sx,
            sinh_concentration,
            rannacher_steps,
            smooth_exercise_eps,
            z_hat,
            d2_lower,
            d2_diag,
            d2_upper,
        })
    }

    /// Standardized grid coordinates $\tilde{z}_i \in [-s_x, +s_x]$.
    #[inline]
    pub fn standardized_grid(&self) -> &[f64] {
        &self.z_hat
    }

    /// Physical state grid $z_i = \sqrt{\zeta(T_{\max})}\,\tilde{z}_i$.
    pub fn state_grid<T: Real>(&self, lgm: &IrLgm1fParametrization<T>, t_max: f64) -> Vec<T> {
        if t_max <= 0.0 {
            return vec![T::zero(); self.state_grid_points];
        }
        let sigma_max = lgm.sqrt_zeta(t_max);
        self.z_hat.iter().map(|&zh| sigma_max * zh).collect()
    }

    /// Single $\theta$-scheme PDE step for $\partial_\tau U = \frac{1}{2} D_2 U$ over dimensionless
    /// variance increment $\Delta\tilde{\zeta} \ge 0$.
    fn theta_step<T: Real>(&self, u: &mut [T], d_zeta_tilde: T, theta: f64, work: &mut FdWork<T>) {
        let n = self.state_grid_points;
        let half_dz = d_zeta_tilde * 0.5;
        let imp = half_dz * theta;
        let exp_w = half_dz * (1.0 - theta);

        // Build RHS = (I + (1 - theta) * (1/2) * d_zeta_tilde * D_2) u
        work.rhs[0] = u[0];
        work.rhs[n - 1] = u[n - 1];
        for i in 1..n - 1 {
            let d2_u =
                u[i - 1] * self.d2_lower[i] + u[i] * self.d2_diag[i] + u[i + 1] * self.d2_upper[i];
            work.rhs[i] = u[i] + exp_w * d2_u;
        }

        // Build tridiagonal LHS = I - theta * (1/2) * d_zeta_tilde * D_2
        work.diag[0] = T::one();
        work.upper[0] = T::zero();
        work.lower[n - 2] = T::zero();
        work.diag[n - 1] = T::one();
        for i in 1..n - 1 {
            work.lower[i - 1] = -imp * self.d2_lower[i];
            work.diag[i] = T::one() - imp * self.d2_diag[i];
            work.upper[i] = -imp * self.d2_upper[i];
        }

        solve_tridiagonal(
            &work.lower,
            &work.diag,
            &work.upper,
            &work.rhs,
            &mut work.sol,
            &mut work.scratch,
        );
        u.copy_from_slice(&work.sol);
    }

    /// Roll numeraire-deflated values backward from `t1` to `t0` via Crank–Nicolson with optional
    /// Rannacher implicit-Euler half-step damping.
    pub fn rollback<T: Real>(
        &self,
        lgm: &IrLgm1fParametrization<T>,
        values: &[T],
        t1: f64,
        t0: f64,
        t_max: f64,
        after_discontinuity: bool,
    ) -> Result<Vec<T>, MultiLegLgmError> {
        TapeScope::rollback_on_err(|| {
            let n = self.state_grid_points;
            req_terms(
                values.len() == n,
                "LgmFdSolver::rollback values length mismatch",
            )?;
            req_dates(
                t0.is_finite() && t1.is_finite() && t0 >= 0.0 && t0 <= t1 + 1e-12,
                "LgmFdSolver::rollback requires 0 <= t0 <= t1",
            )?;
            if (t1 - t0).abs() <= 1e-14 || t_max <= 0.0 {
                return Ok(values.to_vec());
            }
            let zeta_max = lgm.zeta(t_max);
            if zeta_max.val() <= 0.0 {
                return Ok(values.to_vec());
            }

            let dt_total = t1 - t0;
            let n_steps = ((dt_total * (self.time_steps_per_year as f64)).ceil() as usize).max(1);
            let dt = dt_total / (n_steps as f64);
            let n_rannacher = if after_discontinuity {
                self.rannacher_steps.min(n_steps)
            } else {
                0
            };
            let mut u = values.to_vec();
            let mut work = FdWork::new(n);

            for step in 0..n_steps {
                let t_hi = t1 - (step as f64) * dt;
                let t_lo = if step + 1 == n_steps {
                    t0
                } else {
                    t1 - ((step + 1) as f64) * dt
                };
                if step < n_rannacher {
                    let t_mid = 0.5 * (t_hi + t_lo);
                    for (a, b) in [(t_hi, t_mid), (t_mid, t_lo)] {
                        let dz = (lgm.zeta(a) - lgm.zeta(b)) / zeta_max;
                        if dz.val() > 0.0 {
                            self.theta_step(&mut u, dz, 1.0, &mut work);
                        }
                    }
                } else {
                    let dz = (lgm.zeta(t_hi) - lgm.zeta(t_lo)) / zeta_max;
                    if dz.val() > 0.0 {
                        self.theta_step(&mut u, dz, 0.5, &mut work);
                    }
                }
            }
            Ok(u)
        })
    }

    /// Evaluate the grid solution at $z = 0$ (exact center node for odd `state_grid_points`,
    /// 4-point symmetric cubic Lagrange interpolation for even `state_grid_points`).
    pub fn evaluate_at_zero<T: Real>(&self, values: &[T]) -> T {
        if values.is_empty() {
            return T::zero();
        }
        let n = self.state_grid_points;
        if values.len() != n {
            return values[values.len() / 2];
        }
        if n % 2 == 1 {
            return values[n / 2];
        }
        let (i0, i1) = (n / 2 - 1, n / 2);
        let xs = [
            self.z_hat[i0 - 1],
            self.z_hat[i0],
            self.z_hat[i1],
            self.z_hat[i1 + 1],
        ];
        let ys = [values[i0 - 1], values[i0], values[i1], values[i1 + 1]];
        let mut acc = T::zero();
        for j in 0..4 {
            let mut basis = 1.0;
            for m in 0..4 {
                if m != j {
                    basis *= -xs[m] / (xs[j] - xs[m]);
                }
            }
            acc += ys[j] * basis;
        }
        acc
    }

    /// Price a [`DatedMultiLegOption`] using this Crank–Nicolson + Rannacher FD solver.
    pub fn price<T: Real, D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        &self,
        option: &DatedMultiLegOption<T>,
        as_of: Date,
        lgm: &IrLgm1fParametrization<T>,
        discount_curve: &D,
        forward_curve: &F,
        clock: &DayCounter,
    ) -> Result<MultiLegOptionValuation<T>, MultiLegLgmError> {
        TapeScope::rollback_on_err(|| {
            run_multileg_backward_induction(
                option,
                as_of,
                lgm,
                discount_curve,
                forward_curve,
                clock,
                self,
            )
        })
    }
}

struct FdWork<T: Real> {
    lower: Vec<T>,
    diag: Vec<T>,
    upper: Vec<T>,
    rhs: Vec<T>,
    sol: Vec<T>,
    scratch: Vec<T>,
}

impl<T: Real> FdWork<T> {
    fn new(n: usize) -> Self {
        Self {
            lower: vec![T::zero(); n.saturating_sub(1)],
            diag: vec![T::zero(); n],
            upper: vec![T::zero(); n.saturating_sub(1)],
            rhs: vec![T::zero(); n],
            sol: vec![T::zero(); n],
            scratch: vec![T::zero(); n],
        }
    }
}

impl<T: Real> BackwardSolverBackend<T> for LgmFdSolver {
    fn grid_size(&self) -> usize {
        self.state_grid_points
    }

    fn state_grid(&self, lgm: &IrLgm1fParametrization<T>, _t: f64, t_max: f64) -> Vec<T> {
        self.state_grid(lgm, t_max)
    }

    fn rollback(
        &self,
        lgm: &IrLgm1fParametrization<T>,
        values: &[T],
        t1: f64,
        t0: f64,
        t_max: f64,
        after_discontinuity: bool,
    ) -> Result<Vec<T>, MultiLegLgmError> {
        self.rollback(lgm, values, t1, t0, t_max, after_discontinuity)
    }

    fn value_at_zero(&self, values: &[T]) -> T {
        self.evaluate_at_zero(values)
    }

    fn smooth_exercise_eps(&self) -> Option<f64> {
        self.smooth_exercise_eps
    }
}
