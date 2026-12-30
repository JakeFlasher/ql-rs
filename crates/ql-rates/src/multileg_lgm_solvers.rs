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

use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::quadrature_ode::probabilist_gauss_hermite;
use ql_math::sample_moments::OrderedRiskSum;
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
        /// Required before as_of and optional on that date.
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
        /// Required after accrual starts. Already-accrued compounding factor $\prod_{j < i}(1 + \delta_j r_j)$ for seasoned coupons.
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
        let value = Self {
            legs,
            exercise,
            notice_period,
            mid_coupon_exercise,
        };
        value.validate()?;
        Ok(value)
    }

    fn validate(&self) -> Result<(), MultiLegLgmError> {
        req_terms(
            !self.legs.is_empty(),
            "DatedMultiLegOption requires >= 1 leg",
        )?;
        if let Some(np) = &self.notice_period {
            req_terms(np.days >= 0, "notice_period days must be >= 0")?;
        }
        for leg in &self.legs {
            for cf in &leg.cashflows {
                cf.validate()?;
            }
        }
        match &self.exercise {
            MultiLegExercise::None => {}
            MultiLegExercise::European {
                exercise_date,
                rebate,
            } => {
                req_dates(
                    rebate.is_none_or(|r| r.payment_date >= *exercise_date),
                    "rebate payment precedes exercise",
                )?;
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
                    req_dates(
                        rbs.iter()
                            .zip(exercise_dates)
                            .all(|(r, d)| r.payment_date >= *d),
                        "rebate payment precedes exercise",
                    )?;
                }
            }
        }
        Ok(())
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

fn grid_buffer<T>(n: usize) -> Result<Vec<T>, MultiLegLgmError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(n)
        .map_err(|_| MultiLegLgmError::InvalidTerms("unrepresentable LGM grid"))?;
    Ok(buffer)
}

fn finite_grid<T: Real>(v: &[T]) -> Result<(), MultiLegLgmError> {
    if v.iter().all(Real::all_lanes_finite) {
        Ok(())
    } else {
        Err(MultiLegLgmError::Numerical("non-finite LGM rollback grid"))
    }
}

// Measure an interval in terminal standard deviations. A single volatility
// level cancels, including its right-hand limit at zero. For multiple pieces
// integrate only the requested interval, before squaring or normalizing.
pub(super) fn relative_width<T: Real>(
    lgm: &IrLgm1fParametrization<T>,
    lo: f64,
    hi: f64,
    end: f64,
    sd: T,
) -> Result<T, MultiLegLgmError> {
    let width = if lo == 0. && hi == end {
        T::one()
    } else if lgm.knot_times().first().is_none_or(|&k| k >= end) {
        let k = lgm.alpha_rate(0.);
        let (shift, rate) = if k.val() >= 0. {
            (end - hi, k)
        } else {
            (lo, -k)
        };
        let unit = |t: f64| ql_math::ou_moments::decay_ratio(rate * (2. * t)) * t;
        (-rate * shift).exp() * (unit(hi - lo) / unit(end)).sqrt()
    } else {
        lgm.sqrt_zeta_increment(lo, hi) / sd
    };
    if width.all_lanes_finite() && width.val() >= 0. {
        Ok(width)
    } else {
        Err(MultiLegLgmError::Numerical(
            "invalid LGM interval standard deviation",
        ))
    }
}

fn rollback_scale<T: Real>(
    lgm: &IrLgm1fParametrization<T>,
    v: &[T],
    t0: f64,
    t1: f64,
    end: f64,
) -> Result<T, MultiLegLgmError> {
    req_dates(
        t0.is_finite() && t1.is_finite() && end.is_finite() && t0 >= 0. && t0 <= t1 && t1 <= end,
        "rollback requires 0 <= t0 <= t1 <= terminal time",
    )?;
    finite_grid(v)?;
    let sd = lgm.sqrt_zeta(end);
    if !sd.all_lanes_finite() || sd.val() < 0. {
        Err(MultiLegLgmError::Numerical(
            "invalid terminal LGM standard deviation",
        ))
    } else {
        Ok(sd)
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
    let t = ql_curves::curve_time(clock, origin, d);
    if !t.is_finite() {
        return Err(MultiLegLgmError::InvalidDates("non-finite year fraction"));
    }
    Ok(t)
}

#[inline]
fn smooth_or_exact_max<T: Real>(a: T, b: T, smooth_eps: Option<f64>) -> T {
    match smooth_eps {
        Some(eps) if eps > 0.0 => {
            // Rationalize the positive tail of the smoothed maximum.
            // Normalize before squaring to retain small exercise scales.
            let (x, y) = (a.val(), b.val());
            if !x.is_finite() || !y.is_finite() {
                return T::from_f64(f64::NAN);
            }
            let d = (x - y).abs();
            let scale = if d.is_finite() { d.max(eps) } else { f64::MAX };
            let gap = if d.is_finite() {
                d / scale
            } else {
                (x / scale - y / scale).abs()
            };
            let r = gap.hypot(eps / scale);
            let e = Wide::from_f64(eps) / scale;
            let value = x.max(y) + (e * eps * 0.5 / (r + gap)).to_f64();
            let small = e * e * 0.5 / r / (r + gap);
            let curvature = e * e * 0.5 / (r * r * r) / scale;
            T::lift_jet2_fn(
                &[a, b],
                value,
                |i| {
                    if (i == 0) == (x >= y) {
                        Wide::from_f64(1.) - small
                    } else {
                        small
                    }
                },
                |i, j| if i == j { curvature } else { -curvature },
            )
        }
        _ => a.max_val(b),
    }
}

/// Covariance of two LGM bond loadings over the unfixed interval.
/// A squared state width can overflow even with finite loaded risk.
pub(super) fn lgm_coupon_covariance<T: Real>(
    model: &IrLgm1fParametrization<T>,
    from: f64,
    to: f64,
    a: T,
    b: T,
) -> T {
    if to <= from
        || [a, b]
            .iter()
            .any(|x| x.val() == 0. && !x.has_nonzero_derivative_lanes())
    {
        return T::zero();
    }
    let z = model.zeta_increment(from, to);
    if z.all_lanes_finite() {
        (a * z) * b
    } else {
        let width = model.sqrt_zeta_increment(from, to);
        (a * width) * (b * width)
    }
}

/// Payment-lag covariance. If a late loading itself underflows, apply
/// the state width before combining the two halves of its decay.
pub(super) fn lgm_payment_delay<T: Real>(
    model: &IrLgm1fParametrization<T>,
    from: f64,
    to: f64,
    dh: T,
    payment: f64,
    end: f64,
) -> T {
    if to <= from || payment == end {
        return T::zero();
    }
    let lag = model.h_increment(payment, end);
    if lag.val().abs() >= 1e-280 {
        return lgm_coupon_covariance(model, from, to, dh, lag);
    }
    let width = model.sqrt_zeta_increment(from, to);
    let mut at = payment.min(end);
    let until = payment.max(end);
    let knots = model.knot_times();
    let first = knots.partition_point(|&k| k <= at);
    let mut start = knots[..first].last().copied().unwrap_or(0.);
    let mut loaded = T::zero();
    for b in knots[first..]
        .iter()
        .copied()
        .take_while(|&k| k < until)
        .chain([until])
    {
        let k = model.kappa(at);
        let half = (-k * ((at - start) * 0.5)).exp();
        let dt = b - at;
        loaded += T::sum_products(&[(
            Wide::from_f64(dt),
            [
                width,
                model.h_prime(start),
                half,
                half,
                ql_math::ou_moments::decay_ratio(k * dt),
            ],
        )]);
        start = b;
        at = b;
    }
    (dh * width) * if payment < end { loaded } else { -loaded }
}

/// Integrate (H(end)−H(u)) alpha(u)^2 and optionally the root integral
/// of its squared bond loading against alpha(u)^2. The first is also the
/// futures mean shift and determines the payment-lag covariance.
pub(crate) fn lgm_coupon_moments<T: Real>(
    lgm: &IrLgm1fParametrization<T>,
    start: f64,
    end: f64,
    need_std: bool,
) -> (T, T) {
    use ql_math::ou_moments::{decay_ratio, exponential_b, integrated_decay_square};
    let (mut shift, mut sd) = (T::zero(), T::zero());
    let mut active_zeros = Vec::new();
    if end <= start {
        return (shift, sd);
    }
    let mut a = start;
    for b in lgm
        .knot_times()
        .iter()
        .copied()
        .filter(|&t| t > start && t < end)
        .chain([end])
    {
        let dt = b - a;
        let alpha = lgm.alpha(a);
        let k = lgm.kappa(a);
        let r = lgm.alpha_rate(a);
        let h = lgm.h_prime(a);
        let tail = lgm.h_increment(b, end);
        a = b;
        if alpha.val() == 0. && !alpha.has_nonzero_derivative_lanes() {
            continue;
        }
        let (mean, variance) = if r.val() == 0. && k.val() * dt > 1. {
            // Native LGM with fast reversion. Integrate from the left to
            // avoid the compensating, potentially overflowing exp(k*dt).
            let q = h / k;
            let p = tail - q * (-k * dt).exp();
            let u = decay_ratio(k * dt) * dt;
            let v = if need_std {
                p * p * dt + p * q * u * 2. + q * q * decay_ratio(k * (2. * dt)) * dt
            } else {
                T::zero()
            };
            (p * dt + q * u, v)
        } else {
            // With v=b-u and B_k(v)=int exp(-k s)ds, the normalized
            // loading is p exp(-r v)+q B_{2r-k}(v), since r is 0 or k.
            let beta = r * 2. - k;
            let growth = (r * dt).exp();
            let p = tail * growth;
            let q = h * ((r - k) * dt).exp();
            let u = decay_ratio(r * (2. * dt)) * dt;
            let w = exponential_b(r, beta, dt);
            let v = if need_std {
                p * p * u + p * q * w * 2. + q * q * integrated_decay_square(beta * dt) * dt.powi(3)
            } else {
                T::zero()
            };
            (growth * (p * u + q * w), v)
        };
        shift += alpha * mean * alpha;
        if need_std {
            let term = alpha * variance.sqrt();
            if term.val() == 0. && sd.val() == 0. {
                if term.has_nonzero_derivative_lanes() {
                    active_zeros.push(term);
                }
            } else {
                sd = ql_math::correlated_difference_std_dev(sd, term, T::zero());
            }
        }
    }
    // A single zero volatility admits a right vega. When other pieces
    // are live a zero segment can still contribute second-order risk.
    if sd.val() == 0. {
        if let [v] = active_zeros.as_slice() {
            sd = *v;
        }
    } else {
        for v in active_zeros {
            sd = ql_math::correlated_difference_std_dev(sd, v, T::zero());
        }
    }
    (shift, sd)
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
        log_growth: T,
        p0_d_pay: T,
    },
    Ois {
        signed_notional: T,
        accrual_fraction: f64,
        gearing: T,
        spread: T,
        cap: Option<T>,
        floor: Option<T>,
        t_rem_start: f64,
        t_end: f64,
        t_pay: f64,
        log_growth: T,
        p0_d_pay: T,
    },
}

#[derive(Clone, Debug)]
struct ResolvedCashflow<T: Real> {
    last_settlement: Date,
    max_estimation_time: Option<f64>,
    exact_estimation_time: Option<f64>,
    accrual: Option<(Date, Date)>,
    kind: ResolvedCfKind<T>,
}

impl<T: Real> ResolvedCashflow<T> {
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

    fn coupon_ratio(&self, settlement: Date, clock: &DayCounter) -> Result<f64, MultiLegLgmError> {
        let Some((start, end)) = self.accrual else {
            return Ok(1.);
        };
        if settlement <= start {
            return Ok(1.);
        }
        if settlement >= end {
            return Ok(0.);
        }
        let total = time_from_date(start, end, clock)?;
        let elapsed = time_from_date(start, settlement, clock)?;
        req_dates(total > 0., "zero length mid-coupon period")?;
        Ok(((total - elapsed) / total).clamp(0., 1.))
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
                log_growth,
                p0_d_pay,
            } => {
                let dh_es = lgm.h_increment(*t_start, *t_end);
                let mut base =
                    *log_growth + half * dh_es * (lgm.h(*t_end) + lgm.h(*t_start)) * zeta_t;
                if cap.is_none() && floor.is_none() {
                    base += lgm_payment_delay(lgm, t, *t_fixing, dh_es, *t_pay, *t_end);
                }
                let inv_idx = 1.0 / *index_accrual;

                z_grid
                    .iter()
                    .map(|&z| {
                        let interest = (base + dh_es * z).exp_m1();
                        let rate =
                            clamp_opt_rate(*gearing * (interest * inv_idx) + *spread, *cap, *floor);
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
                t_rem_start,
                t_end,
                t_pay,
                log_growth,
                p0_d_pay,
            } => {
                let dh_es = lgm.h_increment(*t_rem_start, *t_end);
                let has_opt = cap.is_some() || floor.is_some();
                let t_lo = (*t_rem_start).max(t);
                let (shift, std_ois) = if has_opt || t_pay != t_end {
                    lgm_coupon_moments(lgm, t_lo, *t_end, has_opt)
                } else {
                    (T::zero(), T::zero())
                };
                let payment = lgm.h_increment(*t_pay, *t_end);
                let delay =
                    lgm_payment_delay(lgm, t, t_lo, dh_es, *t_pay, *t_end) + payment * shift;
                let base = *log_growth
                    + delay
                    + half * dh_es * (lgm.h(*t_end) + lgm.h(*t_rem_start)) * zeta_t;
                let tau = *accrual_fraction;

                z_grid
                    .iter()
                    .map(|&z| {
                        let log = base + dh_es * z;
                        let interest = log.exp_m1();
                        let raw = gearing.mul_add(interest, *spread * tau);
                        let on_bound = gearing.val() == 0.
                            && [cap, floor]
                                .into_iter()
                                .flatten()
                                .any(|k| k.val() == spread.val());
                        let mut amount = if on_bound {
                            clamp_opt_rate(*spread, *cap, *floor) * tau
                        } else {
                            clamp_opt_rate(raw, cap.map(|c| c * tau), floor.map(|f| f * tau))
                        };
                        if has_opt && gearing.val() != 0. {
                            // Start at the clipped mean and add only OTM time
                            // values. A binding cap can be much smaller than the index.
                            let gross = log.exp();
                            let time_value = |strike: T, cap: bool| {
                                // At equality keep the raw coupon tangent, then
                                // subtract the actual cap or add the actual floor.
                                let call = raw.val() < strike.val() * tau
                                    || (cap && raw.val() == strike.val() * tau);
                                let delta = (strike - *spread) * tau / *gearing;
                                let gap = interest - delta;
                                gearing.abs()
                                    * ql_vol::black76_with_difference(
                                        gross,
                                        T::one() + delta,
                                        gap,
                                        std_ois,
                                        T::one(),
                                        call == (gearing.val() > 0.),
                                    )
                            };
                            if let Some(c) = cap {
                                amount -= time_value(*c, true);
                            }
                            if let Some(f) = floor {
                                amount += time_value(*f, false);
                            }
                        }
                        let amt = *signed_notional * amount;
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
    option.validate()?;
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
    crate::checked_discount_factor(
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
    let forecast = |start: Date, end: Date| {
        ql_curves::forecast_log_growth(start, end, forward_curve, clock)
            .map_err(|_| MultiLegLgmError::Numerical("invalid forward projection"))
    };
    let t_rel = |d: Date| time_from_date(as_of, d, clock);
    let last_settlement = |s: Date, e: Date| if option.mid_coupon_exercise { e } else { s };

    // 1. Build active cashflows (payment_date > as_of).
    let mut cashflows: Vec<ResolvedCashflow<T>> = Vec::new();
    // A linear spread is a separate fixed cashflow with the coupon's
    // settlement rule. Net the index against the other legs only on the grid.
    let mut append = |start, end, max_estimation_time, exact_estimation_time, kind| {
        cashflows.push(ResolvedCashflow {
            last_settlement: last_settlement(start, end),
            max_estimation_time,
            exact_estimation_time,
            accrual: (option.mid_coupon_exercise && start < end).then_some((start, end)),
            kind,
        });
    };
    for leg in &option.legs {
        let sign = if leg.is_payer { -T::one() } else { T::one() };
        for cf in &leg.cashflows {
            let mut separate_spread =
                |start, end, t_pay, p0_pay, notional, accrual, spread: T, bounded| {
                    if bounded || (spread.val() == 0. && !spread.has_nonzero_derivative_lanes()) {
                        return spread;
                    }
                    let signed_amount =
                        T::sum_products(&[(Wide::from_f64(accrual), [sign, notional, spread])]);
                    append(
                        start,
                        end,
                        Some(t_pay),
                        None,
                        ResolvedCfKind::Deterministic {
                            signed_amount,
                            p0_pay,
                            t_pay,
                        },
                    );
                    T::zero()
                };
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
                    append(
                        *accrual_start,
                        *accrual_end,
                        Some(t_pay),
                        None,
                        ResolvedCfKind::Deterministic {
                            signed_amount: T::sum_products(&[(
                                Wide::from_f64(*accrual_fraction),
                                [sign, *notional, *rate],
                            )]),
                            p0_pay: df_d(*payment_date)?,
                            t_pay,
                        },
                    );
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
                    let observed = crate::observed_fixing(
                        *fixing_date,
                        as_of,
                        *historical_fixing,
                        MultiLegLgmError::InvalidDates("missing historical IBOR fixing"),
                    )?;
                    let t_fix = t_rel((*fixing_date).max(as_of))?;
                    let p0_d_pay = df_d(*payment_date)?;
                    let spread = separate_spread(
                        *accrual_start,
                        *accrual_end,
                        t_pay,
                        p0_d_pay,
                        *notional,
                        *accrual_fraction,
                        *spread,
                        cap.is_some() || floor.is_some(),
                    );

                    let fixed_ibor = if observed.is_some() {
                        observed
                    } else if t_fix <= 0.0 {
                        Some(
                            forecast((*fixing_start).max(as_of), *fixing_end)?.exp_m1()
                                / *index_accrual_fraction,
                        )
                    } else {
                        None
                    };
                    let (max_est, exact_est, kind) = if let Some(ibor) = fixed_ibor {
                        let rate = clamp_opt_rate(*gearing * ibor + spread, *cap, *floor);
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
                                spread,
                                cap: *cap,
                                floor: *floor,
                                t_fixing: t_fix,
                                t_start: t_rel(*fixing_start)?.max(0.0),
                                t_end: t_rel(*fixing_end)?.max(0.0),
                                t_pay,
                                log_growth: forecast(*fixing_start, *fixing_end)?,
                                p0_d_pay,
                            },
                        )
                    };
                    append(*accrual_start, *accrual_end, max_est, exact_est, kind);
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
                    let spread = separate_spread(
                        *accrual_start,
                        *accrual_end,
                        t_pay,
                        p0_d_pay,
                        *notional,
                        *accrual_fraction,
                        *spread,
                        cap.is_some() || floor.is_some(),
                    );

                    let known = crate::observed_fixing(
                        *accrual_start,
                        as_of,
                        *accrued_compound_factor,
                        MultiLegLgmError::InvalidDates("missing accrued OIS compound factor"),
                    )?;
                    let accrued = known.unwrap_or_else(T::one);
                    let rem_start = if known.is_some() {
                        remaining_start.unwrap_or(*accrual_start).max(as_of)
                    } else {
                        *accrual_start
                    };
                    let (max_est, exact_est, kind) = if rem_start >= *accrual_end {
                        let rate = clamp_opt_rate(
                            *gearing * ((accrued - T::one()) / *accrual_fraction) + spread,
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
                                spread,
                                cap: *cap,
                                floor: *floor,
                                t_rem_start: t_rem,
                                t_end: t_rel(*accrual_end)?.max(0.0),
                                t_pay,
                                log_growth: accrued.ln() + forecast(rem_start, *accrual_end)?,
                                p0_d_pay,
                            },
                        )
                    };
                    append(*accrual_start, *accrual_end, max_est, exact_est, kind);
                }
                MultiLegCashflow::SimpleCashFlow {
                    payment_date,
                    amount,
                } if *payment_date > as_of => {
                    let t_pay = t_rel(*payment_date)?.max(0.0);
                    append(
                        *payment_date,
                        *payment_date,
                        Some(t_pay),
                        None,
                        ResolvedCfKind::Deterministic {
                            signed_amount: sign * *amount,
                            p0_pay: df_d(*payment_date)?,
                            t_pay,
                        },
                    );
                }
                _ => {}
            }
        }
    }

    // Actual settlement controls entitlement and broken coupon fractions.
    // Business/252 and other clocks can map distinct rights to one model time.
    struct ExerciseEntry<U: Real> {
        time: f64,
        settlement: Date,
        rebate: Option<(U, f64, U)>,
    }
    let mut exercises = Vec::new();
    let mut record =
        |date: Date, rebate: Option<MultiLegRebate<T>>| -> Result<(), MultiLegLgmError> {
            if date < as_of {
                return Ok(());
            }
            let settlement = match &option.notice_period {
                Some(np) if np.days > 0 => {
                    np.calendar
                        .try_advance(date, Period::Days(np.days), np.convention, false)?
                }
                _ => date,
            };
            let rebate = match rebate {
                Some(r) if r.payment_date > as_of => Some((
                    r.amount,
                    t_rel(r.payment_date)?.max(0.),
                    df_d(r.payment_date)?,
                )),
                Some(r) => Some((r.amount, 0., T::one())),
                None => None,
            };
            exercises.push(ExerciseEntry {
                time: t_rel(date)?.max(0.),
                settlement,
                rebate,
            });
            Ok(())
        };
    let has_exercise_spec = !matches!(option.exercise, MultiLegExercise::None);
    match &option.exercise {
        MultiLegExercise::None => {}
        MultiLegExercise::European {
            exercise_date,
            rebate,
        } => record(*exercise_date, *rebate)?,
        MultiLegExercise::Bermudan {
            exercise_dates,
            rebates,
        } => {
            for (i, &date) in exercise_dates.iter().enumerate() {
                record(date, rebates.as_ref().map(|r| r[i]))?;
            }
        }
    }

    // Visit later rights first at tied times. No rollback between them.
    let mut time_grid = vec![(0., None)];
    time_grid.extend(
        cashflows
            .iter()
            .filter_map(|c| c.exact_estimation_time)
            .filter(|&t| t > 0.)
            .map(|t| (t, None)),
    );
    time_grid.extend(exercises.iter().enumerate().map(|(i, e)| (e.time, Some(i))));
    time_grid.sort_by(|(a, i), (b, j)| a.total_cmp(b).then(i.cmp(j)));
    time_grid.dedup();
    let t_max = time_grid.last().map_or(0., |p| p.0);

    // 4. Backward induction across time_grid.
    let n_grid = backend.grid_size();
    let smooth_eps = backend.smooth_exercise_eps();
    req_terms(
        smooth_eps.is_none_or(|e| e.is_finite() && e >= 0.),
        "invalid smoothing width",
    )?;
    let mut underlying_npv = grid_buffer(n_grid)?;
    underlying_npv.resize(n_grid, T::zero());
    let mut option_npv = vec![T::zero(); n_grid];
    let mut cache: Vec<Option<Vec<T>>> = vec![None; cashflows.len()];
    let mut cache_discontinuity: Vec<bool> = vec![false; cashflows.len()];
    let mut status: Vec<CashflowStatus> = vec![CashflowStatus::Open; cashflows.len()];
    let mut european_npvs: Vec<Vec<T>> = vec![vec![T::zero(); n_grid]; exercises.len()];
    let mut euro_active: Vec<bool> = vec![false; exercises.len()];
    let mut euro_discontinuity: Vec<bool> = vec![false; exercises.len()];

    let mut option_discontinuity = false;

    for step_idx in (0..time_grid.len()).rev() {
        let (t_from, event) = time_grid[step_idx];
        let t_to = if step_idx > 0 {
            time_grid[step_idx - 1].0
        } else {
            t_from
        };

        let z_grid = backend.state_grid(lgm, t_from, t_max);
        let sums = || {
            (0..n_grid)
                .map(|_| OrderedRiskSum::default())
                .collect::<Vec<_>>()
        };
        let mut total = sums();
        let mut provisional = sums();
        let mut provisional_non_cached = sums();
        let add_scaled = |dst: &mut [OrderedRiskSum<T>], src: &[T], scale: f64| {
            for (d, &s) in dst.iter_mut().zip(src) {
                d.add(s * scale);
            }
        };
        add_scaled(&mut total, &underlying_npv, 1.);
        for i in 0..cashflows.len() {
            if status[i] == CashflowStatus::Done {
                continue;
            }
            if let Some(idx) = event
                && exercises[idx].settlement <= cashflows[i].last_settlement
            {
                let ratio = cashflows[i].coupon_ratio(exercises[idx].settlement, clock)?;
                let is_broken = (ratio - 1.0).abs() > 1e-11;
                if status[i] == CashflowStatus::Cached {
                    if let Some(ref cached) = cache[i] {
                        if is_broken {
                            add_scaled(&mut provisional, cached, ratio);
                        } else {
                            add_scaled(&mut total, cached, 1.0);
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
                        add_scaled(&mut total, &vals, 1.0);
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

        if step_idx == 0 {
            for i in 0..cashflows.len() {
                if status[i] == CashflowStatus::Open {
                    let vals = cashflows[i].deflated_pv(lgm, 0.0, &z_grid);
                    add_scaled(&mut total, &vals, 1.0);
                    status[i] = CashflowStatus::Done;
                }
            }
        }

        for (u, s) in underlying_npv.iter_mut().zip(&total) {
            *u = s.value();
        }
        if let Some(ex_idx) = event {
            let ex = &exercises[ex_idx];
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
                total[k].add(provisional[k].value());
                total[k].add(provisional_non_cached[k].value());
                total[k].add(rebate_grid[k]);
                let ex_val = total[k].value();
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
        }
    }

    let mut und = OrderedRiskSum::default();
    und.add(backend.value_at_zero(&underlying_npv));
    for c in cache.into_iter().flatten() {
        und.add(backend.value_at_zero(&c));
    }
    let und_at_zero = und.value();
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
        let size = |m: usize| {
            m.checked_mul(2)
                .and_then(|n| n.checked_add(1))
                .filter(|&n| n >= 3 && std::alloc::Layout::array::<f64>(n).is_ok())
                .ok_or(MultiLegLgmError::InvalidTerms("invalid LGM grid size"))
        };
        size(mx)?;
        let n_y = size(my)?;

        let (y_nodes, y_weights) = match quadrature {
            LgmConvolutionQuadrature::HaganLinear => {
                let h = 1.0 / (ny as f64);
                let mut y = grid_buffer(n_y)?;
                let mut w = grid_buffer(n_y)?;
                for i in 0..n_y {
                    let yi = h * ((i as isize - my as isize) as f64);
                    y.push(yi);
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
                    if !wi.is_finite() || wi < -1e-10 {
                        return Err(MultiLegLgmError::Numerical(
                            "negative Hagan convolution quadrature weight",
                        ));
                    }
                    w.push(wi.max(0.0));
                }
                (y, w)
            }
            LgmConvolutionQuadrature::GaussHermite => {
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
        let mx = last_idx / 2;
        let edge = mx as f64;
        if kp.val() <= -edge {
            return values[0];
        }
        if kp.val() >= edge {
            return values[last_idx];
        }
        // Form weights before adding the integer grid offset. A late shock
        // can be smaller than one ulp of the central array index.
        let left = kp.val().floor();
        let kk = (left as isize + mx as isize) as usize;
        let b = kp - left;
        let a = T::from_f64(left + 1.) - kp;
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
            req_terms(self.nx > 0, "invalid LGM state grid")?;
            let sigma1 = rollback_scale(lgm, values, t0, t1, t1)?;
            if t0 == t1 {
                return Ok(values.to_vec());
            }
            if sigma1.val() == 0. && !sigma1.has_nonzero_derivative_lanes() {
                return if t0 == 0. {
                    Ok(vec![values[self.mx]; n])
                } else {
                    Ok(values.to_vec())
                };
            }
            let last_idx = n - 1;
            let spline_m = match self.interpolation {
                LgmConvolutionInterpolation::Linear => None,
                LgmConvolutionInterpolation::NaturalCubic => {
                    Some(Self::uniform_natural_cubic_m(values))
                }
            };

            if t0 == 0. {
                // z_0=0, so the quadrature already samples terminal standard units.
                let nx_f = self.nx as f64;
                let mut acc = T::zero();
                for (&yi, &wi) in self.y_nodes.iter().zip(self.y_weights.iter()) {
                    let kp = T::from_f64(nx_f * yi);
                    let v_i = Self::interp_at_index(values, spline_m.as_deref(), kp, last_idx);
                    acc += v_i * wi;
                }
                finite_grid(&[acc])?;
                Ok(vec![acc; n])
            } else {
                let step_ratio = relative_width(lgm, t0, t1, t1, sigma1)? * self.nx as f64;
                let grid_ratio = relative_width(lgm, 0., t0, t1, sigma1)?;
                if step_ratio.val() == 0. && !step_ratio.has_nonzero_derivative_lanes() {
                    return Ok(values.to_vec());
                }
                let mut out = vec![T::zero(); n];
                for (k, out_k) in out.iter_mut().enumerate() {
                    let base = grid_ratio * ((k as isize - self.mx as isize) as f64);
                    let mut acc = T::zero();
                    for (&yi, &wi) in self.y_nodes.iter().zip(self.y_weights.iter()) {
                        let kp = base + step_ratio * yi;
                        let v_i = Self::interp_at_index(values, spline_m.as_deref(), kp, last_idx);
                        acc += v_i * wi;
                    }
                    *out_k = acc;
                }
                finite_grid(&out)?;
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
        let mut z_hat = grid_buffer(n)?;
        z_hat.extend((0..n).map(|i| {
            let u = -1.0 + 2.0 * (i as f64) / ((n - 1) as f64);
            match sinh_concentration {
                Some(c) => c * (u * (sx / c).asinh()).sinh(),
                None => sx * u,
            }
        }));
        if n % 2 == 1 {
            z_hat[n / 2] = 0.0;
        }

        let (mut d2_lower, mut d2_diag, mut d2_upper) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        for i in 1..n - 1 {
            let (hm, hp) = (z_hat[i] - z_hat[i - 1], z_hat[i + 1] - z_hat[i]);
            d2_lower[i] = 2.0 / (hm * (hm + hp));
            d2_diag[i] = -2.0 / (hm * hp);
            d2_upper[i] = 2.0 / (hp * (hm + hp));
            req_terms(
                [d2_lower[i], -d2_diag[i], d2_upper[i]]
                    .iter()
                    .all(|&d| d.is_finite() && d > 0.),
                "unrepresentable LGM difference stencil",
            )?;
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
            return vec![T::zero(); self.z_hat.len()];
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
            req_terms(
                n == self.z_hat.len() && self.time_steps_per_year > 0,
                "invalid LGM difference grid",
            )?;
            let sd_max = rollback_scale(lgm, values, t0, t1, t_max)?;
            if t1 == t0 || (sd_max.val() == 0. && !sd_max.has_nonzero_derivative_lanes()) {
                return Ok(values.to_vec());
            }

            let dt_total = t1 - t0;
            let n_steps = ((dt_total * self.time_steps_per_year as f64).ceil() as usize).max(1);
            let dt = dt_total / n_steps as f64;
            req_terms(t1 - dt < t1, "unrepresentable LGM time step")?;
            let variance = |lo, hi| -> Result<T, MultiLegLgmError> {
                let sd = relative_width(lgm, lo, hi, t_max, sd_max)?;
                Ok(sd * sd)
            };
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
                    let t_mid = t_hi.midpoint(t_lo);
                    for (a, b) in [(t_hi, t_mid), (t_mid, t_lo)] {
                        let dz = variance(b, a)?;
                        if dz.val() > 0.0 || dz.has_nonzero_derivative_lanes() {
                            self.theta_step(&mut u, dz, 1.0, &mut work);
                        }
                    }
                } else {
                    let dz = variance(t_lo, t_hi)?;
                    if dz.val() > 0.0 || dz.has_nonzero_derivative_lanes() {
                        self.theta_step(&mut u, dz, 0.5, &mut work);
                    }
                }
            }
            finite_grid(&u)?;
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
        if values.len() != n || n != self.z_hat.len() {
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
            req_terms(
                self.state_grid_points == self.z_hat.len() && self.time_steps_per_year > 0,
                "invalid LGM difference grid",
            )?;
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
