//! Callable and puttable fixed-rate bond pricing engines:
//! - [`DatedGsrCallableBondEngine`]: piecewise-step-volatility `DatedGsrModel` backward induction,
//! - [`TreeCallableFixedRateBondEngine`]: curve-fitted 1F trinomial short-rate trees for
//!   `HullWhite`, `BlackKarasinski`, and `ExtendedCir` (`QuantLib::TreeCallableFixedRateBondEngine`),
//! - [`BlackCallableFixedRateBondEngine`]: forward clean/dirty cash price, YTM/duration yield-vol
//!   conversion, and Black76 valuation (`QuantLib::BlackCallableFixedRateBondEngine`).

use crate::dated_callable_bond::{
    BondCallPut, BondNoticeState, CallableBondRollback, CallableBondValue, DatedCallableBond,
    DatedCallableBondError, GaussianModel, cancelled, contract_cash, points, resolve_open_or_known,
};
use crate::g2::decay_ratio;
use crate::{DatedGsrError, DatedGsrModel, HwSwaptionGrid};
use ql_ad::Real;
use ql_curves::{
    CashflowDiscount, Compounding, DatedCashflowError, InterestRate, InterestRateError,
    YieldTermStructure, curve_time,
};
use ql_instruments::{
    DatedBondPrice, DatedFixedBond, DatedFixedBondError, YieldCashflow, YieldCashflowError,
};
use ql_math::{MathError, brent_solve_ad_analytic};
use ql_time::{Date, DayCounter, Frequency};
use ql_vol::black76_undiscounted;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CallableEngineError {
    #[error("invalid callable bond terms, schedule, volatility, or short-rate parameters")]
    InvalidTerms,
    #[error("BlackCallableFixedRateBondEngine requires exactly one open call or put date")]
    NotSingleExercise,
    #[error("missing or inconsistent call/put decision at notice {0}")]
    UnresolvedNotice(Date),
    #[error("bond already redeemed or delivery at settlement is uncertain")]
    NotDeliverable,
    #[error("invalid or non-increasing model/volatility clock")]
    InvalidClock,
    #[error("undefined transverse risk at a tied exercise mesh branch")]
    ExerciseKink,
    #[error("non-finite callable bond cash, tree state price, or forward yield")]
    Numerical,
    #[error(transparent)]
    Callable(#[from] DatedCallableBondError),
    #[error(transparent)]
    Bond(#[from] DatedFixedBondError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Rate(#[from] InterestRateError),
    #[error(transparent)]
    YieldCash(#[from] YieldCashflowError),
    #[error(transparent)]
    Gsr(#[from] DatedGsrError),
    #[error(transparent)]
    Math(#[from] MathError),
}

fn finite<T: Real>(x: T) -> Result<T, CallableEngineError> {
    x.all_lanes_finite()
        .then_some(x)
        .ok_or(CallableEngineError::Numerical)
}

fn engine_error(error: DatedCallableBondError) -> CallableEngineError {
    use DatedCallableBondError as E;
    match error {
        E::InvalidTerms => CallableEngineError::InvalidTerms,
        E::InvalidClock => CallableEngineError::InvalidClock,
        E::NotDeliverable => CallableEngineError::NotDeliverable,
        E::UnresolvedNotice(d) => CallableEngineError::UnresolvedNotice(d),
        E::Numerical => CallableEngineError::Numerical,
        E::Bond(e) => e.into(),
        E::Discount(e) => e.into(),
        E::ExerciseKink => error.into(),
    }
}

// =============================================================================
// 1. DatedGsrCallableBondEngine
// =============================================================================

/// Piecewise-parameter `DatedGsrModel` backward-induction engine on [`DatedCallableBond`].
///
/// Reduces identically to [`DatedCallableBond::price_with_mode`] when `DatedGsrModel` has
/// constant volatility and mean reversion, while supporting general multi-step `Gsr` models.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedGsrCallableBondEngine {
    pub grid: HwSwaptionGrid,
    pub rollback: CallableBondRollback,
}

impl Default for DatedGsrCallableBondEngine {
    fn default() -> Self {
        Self {
            grid: HwSwaptionGrid::default(),
            rollback: CallableBondRollback::SplitExerciseCells,
        }
    }
}

impl DatedGsrCallableBondEngine {
    pub fn new(grid: HwSwaptionGrid, rollback: CallableBondRollback) -> Self {
        Self { grid, rollback }
    }

    pub fn price<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        callable: &DatedCallableBond<T>,
        model: &DatedGsrModel<T>,
        settlement: Date,
        curve: &D,
        curve_clock: &DayCounter,
        spread: T,
    ) -> Result<CallableBondValue<T>, CallableEngineError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !crate::GsrSwaptionGrid::from_hw_grid(self.grid).valid_for::<T>()
                || model.has_zero_vol_with_nonzero_derivatives()
            {
                return Err(CallableEngineError::InvalidTerms);
            }
            callable
                .gaussian_value(
                    GaussianModel::Gsr(model),
                    settlement,
                    curve,
                    curve_clock,
                    spread,
                    (self.grid, self.rollback),
                )
                .map_err(engine_error)
        })
    }
}

// =============================================================================
// 2. TreeCallableFixedRateBondEngine (HullWhite, BlackKarasinski, ExtendedCir)
// =============================================================================

/// Short-rate dynamics specification for [`TreeCallableFixedRateBondEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CallableTreeShortRateDynamics<T: Real = f64> {
    /// Hull–White 1F: $dr_t = (\theta(t) - a r_t)\,dt + \sigma\,dW_t$.
    HullWhite { a: T, sigma: T },
    /// Black–Karasinski 1F: $d\ln r_t = (\theta(t) - a \ln r_t)\,dt + \sigma\,dW_t$.
    BlackKarasinski { a: T, sigma: T },
    /// Extended Cox–Ingersoll–Ross (`CIR++`): $r_t = \varphi(t) + y_t$,
    /// $dy_t = \kappa(\theta - y_t)\,dt + \sigma\sqrt{y_t}\,dW_t$, $y_0 = x_0$.
    ExtendedCir { theta: T, kappa: T, sigma: T, x0: T },
}

impl<T: Real> CallableTreeShortRateDynamics<T> {
    fn validate(&self) -> Result<(), CallableEngineError> {
        match *self {
            Self::HullWhite { a, sigma } | Self::BlackKarasinski { a, sigma } => {
                if !a.all_lanes_finite()
                    || !sigma.all_lanes_finite()
                    || a.val() < 0.0
                    || sigma.val() <= 0.0
                {
                    return Err(CallableEngineError::InvalidTerms);
                }
            }
            Self::ExtendedCir {
                theta,
                kappa,
                sigma,
                x0,
            } => {
                if ![theta, kappa, sigma, x0].iter().all(Real::all_lanes_finite)
                    || theta.val() <= 0.0
                    || kappa.val() <= 0.0
                    || sigma.val() <= 0.0
                    || x0.val() <= 0.0
                {
                    return Err(CallableEngineError::InvalidTerms);
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn x0(&self) -> T {
        match *self {
            Self::HullWhite { .. } | Self::BlackKarasinski { .. } => T::zero(),
            Self::ExtendedCir { x0, .. } => x0,
        }
    }

    #[inline]
    fn is_positive_underlying(&self) -> bool {
        matches!(self, Self::ExtendedCir { .. })
    }

    #[inline]
    fn process_expectation(&self, x: T, dt: f64) -> T {
        match *self {
            Self::HullWhite { a, .. } | Self::BlackKarasinski { a, .. } => x * (-a * dt).exp(),
            Self::ExtendedCir { theta, kappa, .. } => theta + (x - theta) * (-kappa * dt).exp(),
        }
    }

    #[inline]
    fn process_variance(&self, dt: f64) -> T {
        match *self {
            Self::HullWhite { a, sigma } | Self::BlackKarasinski { a, sigma } => {
                sigma * sigma * (decay_ratio(a * (2.0 * dt)) * dt)
            }
            Self::ExtendedCir {
                theta,
                kappa,
                sigma,
                x0,
            } => {
                // Matches QuantLib::CoxIngersollRossProcess::variance(t, 0, dt)
                let e1 = (-kappa * dt).exp();
                let d1 = decay_ratio(kappa * dt) * dt;
                let sig2 = sigma * sigma;
                x0 * sig2 * e1 * d1 + theta * sig2 * d1 * (T::one() - e1)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TrinomialBranch<T> {
    temp: i32,
    p1: T,
    p2: T,
    p3: T,
}

struct FittedShortRateTree<T: Real> {
    dynamics: CallableTreeShortRateDynamics<T>,
    times: Vec<f64>,
    dx: Vec<T>,
    j_min: Vec<i32>,
    j_max: Vec<i32>,
    shift_theta: Vec<T>,
    branchings: Vec<Vec<TrinomialBranch<T>>>,
}

impl<T: Real> FittedShortRateTree<T> {
    fn build<D: YieldTermStructure<T> + ?Sized>(
        dynamics: CallableTreeShortRateDynamics<T>,
        curve: &D,
        times: Vec<f64>,
        curve_times: &[f64],
    ) -> Result<Self, CallableEngineError> {
        if times.len() < 2 || times[0].abs() > 1e-14 {
            return Err(CallableEngineError::InvalidTerms);
        }
        let n_steps = times.len() - 1;
        let x0 = dynamics.x0();
        let is_pos = dynamics.is_positive_underlying();

        // Preflight variance pass matching QuantLib::TrinomialTree (Clewlow-Strickland dxFloor)
        let mut dt_max = 0.0_f64;
        let mut v2_cache = Vec::with_capacity(n_steps);
        let mut dx_floor_var = T::zero();
        for i in 0..n_steps {
            let dt = times[i + 1] - times[i];
            if dt <= 0.0 {
                return Err(CallableEngineError::InvalidClock);
            }
            dt_max = dt_max.max(dt);
            let v2 = dynamics.process_variance(dt);
            dx_floor_var = dx_floor_var.max_val(v2);
            v2_cache.push(v2);
        }
        let dx_floor = (dx_floor_var * 3.0).sqrt();

        let mut dx = Vec::with_capacity(n_steps + 1);
        dx.push(T::zero());
        let mut j_min = Vec::with_capacity(n_steps + 1);
        let mut j_max = Vec::with_capacity(n_steps + 1);
        j_min.push(0);
        j_max.push(0);
        let mut branchings = Vec::with_capacity(n_steps);

        for i in 0..n_steps {
            let dt = times[i + 1] - times[i];
            let v2 = v2_cache[i];
            if v2.val() <= 0.0 || !v2.all_lanes_finite() {
                return Err(CallableEngineError::Numerical);
            }
            let v = v2.sqrt();
            let dx_nat = v * 3.0_f64.sqrt();
            let dx_next = if dt < 0.01 * dt_max && dx_floor.val() > dx_nat.val() {
                dx_floor
            } else {
                dx_nat
            };
            let floored = dx_next.val() > dx_nat.val();
            dx.push(dx_next);
            let dx2 = dx_next * dx_next;

            let lo_j = j_min[i];
            let hi_j = j_max[i];
            let mut step_br = Vec::with_capacity((hi_j - lo_j + 1) as usize);
            let mut next_lo = i32::MAX;
            let mut next_hi = i32::MIN;

            for j in lo_j..=hi_j {
                let x = x0 + dx[i] * (j as f64);
                let m = dynamics.process_expectation(x, dt);
                let mut temp = ((m.val() - x0.val()) / dx_next.val() + 0.5).floor() as i32;
                if is_pos {
                    while x0.val() + ((temp - 1) as f64) * dx_next.val() <= 0.0 {
                        temp += 1;
                    }
                }
                let e = m - (x0 + dx_next * (temp as f64));
                let e2 = e * e;
                let (p1, p2, p3) = if floored {
                    (
                        (v2 + e2 - e * dx_next) / (dx2 * 2.0),
                        T::one() - (v2 + e2) / dx2,
                        (v2 + e2 + e * dx_next) / (dx2 * 2.0),
                    )
                } else {
                    let e3 = e * 3.0_f64.sqrt();
                    (
                        (T::one() + e2 / v2 - e3 / v) / 6.0,
                        (T::from_f64(2.0) - e2 / v2) / 3.0,
                        (T::one() + e2 / v2 + e3 / v) / 6.0,
                    )
                };
                next_lo = next_lo.min(temp - 1);
                next_hi = next_hi.max(temp + 1);
                step_br.push(TrinomialBranch { temp, p1, p2, p3 });
            }
            j_min.push(next_lo);
            j_max.push(next_hi);
            branchings.push(step_br);
        }

        // Forward Arrow-Debreu induction calibrating shift_theta[i] to P_mkt(as_of, t_{i+1})
        let df_as_of = curve.discount_factor(curve_times[0]);
        let mut q_curr = vec![T::one()];
        let mut shift_theta = Vec::with_capacity(n_steps);

        for i in 0..n_steps {
            let dt = times[i + 1] - times[i];
            let target_df = finite(curve.discount_factor(curve_times[i + 1]) / df_as_of)?;
            if target_df.val() <= 0. {
                return Err(CallableEngineError::Numerical);
            }
            let lo_j = j_min[i];
            let n_curr = q_curr.len();

            let th_i = match dynamics {
                CallableTreeShortRateDynamics::HullWhite { .. }
                | CallableTreeShortRateDynamics::ExtendedCir { .. } => {
                    let mut weighted = T::zero();
                    for (idx, &qv) in q_curr.iter().enumerate() {
                        let x = x0 + dx[i] * ((lo_j + idx as i32) as f64);
                        weighted += qv * (-x * dt).exp();
                    }
                    finite(-(target_df / weighted).ln() / dt)?
                }
                CallableTreeShortRateDynamics::BlackKarasinski { .. } => {
                    let sum_q = q_curr
                        .iter()
                        .copied()
                        .fold(T::zero(), |acc, q| acc + q)
                        .val();
                    let fwd_approx = (-(target_df.val() / sum_q.max(1e-15)).ln() / dt).max(1e-8);
                    let center = fwd_approx.ln();
                    let psi = |g: T| -> T {
                        let mut s = T::zero();
                        for (idx, &qv) in q_curr.iter().enumerate() {
                            let x = dx[i] * ((lo_j + idx as i32) as f64);
                            let r_node = (g + x).exp();
                            s += qv * (-r_node * dt).exp();
                        }
                        s - target_df
                    };
                    let mut lo = center - 6.0;
                    let mut hi = center + 6.0;
                    while psi(T::from_f64(lo)).val() <= 0.0 && lo > -55.0 {
                        lo -= 6.0;
                    }
                    while psi(T::from_f64(hi)).val() >= 0.0 && hi < 55.0 {
                        hi += 6.0;
                    }
                    let derivs = |gv: f64| -> (T, f64) {
                        let gt = T::from_f64(gv);
                        let mut d1 = T::zero();
                        let mut d2 = 0.0;
                        for (idx, &qv) in q_curr.iter().enumerate() {
                            let x = dx[i] * ((lo_j + idx as i32) as f64);
                            let r_node = (gt + x).exp();
                            let disc = (-r_node * dt).exp();
                            let w = qv * disc * r_node * dt;
                            d1 -= w;
                            d2 += w.val() * (r_node.val() * dt - 1.0);
                        }
                        (d1, d2)
                    };
                    brent_solve_ad_analytic(psi, derivs, lo, hi, 1e-13, 200)?
                }
            };
            shift_theta.push(th_i);

            let n_next = (j_max[i + 1] - j_min[i + 1] + 1) as usize;
            let mut q_next = vec![T::zero(); n_next];
            let next_lo = j_min[i + 1];
            for idx in 0..n_curr {
                let x = x0 + dx[i] * ((lo_j + idx as i32) as f64);
                let r_node = match dynamics {
                    CallableTreeShortRateDynamics::HullWhite { .. }
                    | CallableTreeShortRateDynamics::ExtendedCir { .. } => th_i + x,
                    CallableTreeShortRateDynamics::BlackKarasinski { .. } => (th_i + x).exp(),
                };
                let q_disc = q_curr[idx] * (-r_node * dt).exp();
                let br = &branchings[i][idx];
                let c_idx = (br.temp - next_lo) as usize;
                q_next[c_idx - 1] += q_disc * br.p1;
                q_next[c_idx] += q_disc * br.p2;
                q_next[c_idx + 1] += q_disc * br.p3;
            }
            q_curr = q_next;
        }

        Ok(Self {
            dynamics,
            times,
            dx,
            j_min,
            j_max,
            shift_theta,
            branchings,
        })
    }

    #[inline]
    fn level_size(&self, step: usize) -> usize {
        (self.j_max[step] - self.j_min[step] + 1) as usize
    }

    fn rollback_step(&self, step: usize, next_vals: &[T], spread: T) -> Vec<T> {
        let dt = self.times[step + 1] - self.times[step];
        let x0 = self.dynamics.x0();
        let lo_j = self.j_min[step];
        let next_lo = self.j_min[step + 1];
        let th = self.shift_theta[step];
        let n_curr = self.level_size(step);
        let mut curr = Vec::with_capacity(n_curr);
        for idx in 0..n_curr {
            let x = x0 + self.dx[step] * ((lo_j + idx as i32) as f64);
            let r_node = match self.dynamics {
                CallableTreeShortRateDynamics::HullWhite { .. }
                | CallableTreeShortRateDynamics::ExtendedCir { .. } => th + x,
                CallableTreeShortRateDynamics::BlackKarasinski { .. } => (th + x).exp(),
            };
            let df = (-(r_node + spread) * dt).exp();
            let br = &self.branchings[step][idx];
            let c_idx = (br.temp - next_lo) as usize;
            let cont = br.p1 * next_vals[c_idx - 1]
                + br.p2 * next_vals[c_idx]
                + br.p3 * next_vals[c_idx + 1];
            curr.push(df * cont);
        }
        curr
    }

    // Discount all cash retained on exercise jointly, conditional on the
    // notice node. Ordinary same-day exercise needs no extra tree levels.
    fn delayed_cash(
        &self,
        step: usize,
        spread: T,
        mut payments: Vec<(f64, T)>,
    ) -> Result<Vec<T>, CallableEngineError> {
        payments.sort_by(|a, b| b.0.total_cmp(&a.0));
        let Some(&(last, _)) = payments.first() else {
            return Ok(Vec::new());
        };
        let end = self
            .times
            .partition_point(|&t| t < last && !close_time(t, last));
        if end >= self.times.len() || end <= step {
            return Err(CallableEngineError::InvalidClock);
        }
        let mut branch = vec![T::zero(); self.level_size(end)];
        let mut cash = payments.into_iter().peekable();
        for i in (step + 1..=end).rev() {
            while let Some((_, amount)) = cash.next_if(|&(t, _)| close_time(t, self.times[i])) {
                for value in &mut branch {
                    *value += amount;
                }
            }
            branch = self.rollback_step(i - 1, &branch, spread);
        }
        if cash.next().is_some() {
            return Err(CallableEngineError::InvalidClock);
        }
        Ok(branch)
    }
}

// A non-additive day count can give different intervals from today's
// date and from the curve origin. Interpolate between adjacent days so
// the conversion of a regular time does not depend on other exercise dates.
fn regular_curve_time(
    clock: &DayCounter,
    reference: Date,
    today: Date,
    last: Date,
    t: f64,
) -> Result<f64, CallableEngineError> {
    if reference == today {
        return Ok(t);
    }
    if clock.is_linear_in_days() {
        return Ok(curve_time(clock, reference, today) + t);
    }
    let (mut lo, mut hi) = (today, last);
    while lo.add_days(1) < hi {
        let mid = Date::from_days(lo.days().midpoint(hi.days()));
        if curve_time(clock, today, mid) < t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t0 = curve_time(clock, today, lo);
    let u = (t - t0) / (curve_time(clock, today, hi) - t0);
    if !(0.0..=1.0).contains(&u) {
        return Err(CallableEngineError::InvalidClock);
    }
    let start = curve_time(clock, reference, lo);
    Ok(start + u * (curve_time(clock, reference, hi) - start))
}

/// QuantLib's mandatory-plus-regular time grid and its curve lookup coordinates.
fn build_quantlib_time_grid(
    mut mandatory: Vec<(Date, f64)>,
    steps: usize,
    clock: &DayCounter,
    reference: Date,
    today: Date,
) -> Result<(Vec<f64>, Vec<f64>), CallableEngineError> {
    mandatory.sort_unstable_by_key(|&(d, _)| d);
    mandatory.dedup_by_key(|pair| pair.0);
    let &(last, end) = mandatory.last().ok_or(CallableEngineError::InvalidTerms)?;
    if steps == 0 || end <= 0. {
        return Err(CallableEngineError::InvalidTerms);
    }
    let dt_max = end / steps as f64;
    let (mut times, mut curve_times) = (Vec::new(), Vec::new());
    for grid in [&mut times, &mut curve_times] {
        grid.try_reserve_exact(steps.saturating_add(mandatory.len() + 1))
            .map_err(|_| CallableEngineError::InvalidTerms)?;
    }
    times.push(0.);
    curve_times.push(curve_time(clock, reference, today));
    let mut begin = 0.;
    for (date, end) in mandatory {
        if date == today {
            continue;
        }
        if end <= begin || close_time(end, begin) {
            return Err(CallableEngineError::InvalidClock);
        }
        let count = (((end - begin) / dt_max).round() as usize).max(1);
        let dt = (end - begin) / count as f64;
        for k in 1..count {
            let t = begin + k as f64 * dt;
            times.push(t);
            curve_times.push(regular_curve_time(clock, reference, today, last, t)?);
        }
        times.push(end);
        curve_times.push(curve_time(clock, reference, date));
        begin = end;
    }
    if curve_times.iter().any(|t| !t.is_finite() || *t < 0.) {
        return Err(CallableEngineError::InvalidClock);
    }
    Ok((times, curve_times))
}

#[inline]
fn close_time(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-10
}

/// Curve-fitted 1-factor trinomial tree callable bond engine (`QuantLib::TreeCallableFixedRateBondEngine`)
/// supporting `HullWhite`, `BlackKarasinski`, and `ExtendedCir` short-rate models.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeCallableFixedRateBondEngine<T: Real = f64> {
    pub dynamics: CallableTreeShortRateDynamics<T>,
    pub time_steps: usize,
    /// Match `DiscretizedCallableFixedRateBond`'s `withinNextWeek` exercise-to-coupon snapping.
    pub snap_within_next_week: bool,
}

impl<T: Real> TreeCallableFixedRateBondEngine<T> {
    pub fn new(dynamics: CallableTreeShortRateDynamics<T>, time_steps: usize) -> Self {
        Self {
            dynamics,
            time_steps,
            snap_within_next_week: true,
        }
    }

    pub fn hull_white(a: T, sigma: T, time_steps: usize) -> Self {
        Self::new(
            CallableTreeShortRateDynamics::HullWhite { a, sigma },
            time_steps,
        )
    }

    pub fn black_karasinski(a: T, sigma: T, time_steps: usize) -> Self {
        Self::new(
            CallableTreeShortRateDynamics::BlackKarasinski { a, sigma },
            time_steps,
        )
    }

    pub fn extended_cir(theta: T, kappa: T, sigma: T, x0: T, time_steps: usize) -> Self {
        Self::new(
            CallableTreeShortRateDynamics::ExtendedCir {
                theta,
                kappa,
                sigma,
                x0,
            },
            time_steps,
        )
    }

    pub fn with_snap_within_next_week(mut self, snap: bool) -> Self {
        self.snap_within_next_week = snap;
        self
    }

    pub fn price<D: YieldTermStructure<T> + ?Sized>(
        &self,
        callable: &DatedCallableBond<T>,
        as_of: Date,
        settlement: Date,
        curve: &D,
        curve_clock: &DayCounter,
        spread: T,
    ) -> Result<CallableBondValue<T>, CallableEngineError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.dynamics.validate()?;
            if self.time_steps == 0
                || !spread.all_lanes_finite()
                || settlement < as_of
                || as_of < curve.reference_date()
            {
                return Err(CallableEngineError::InvalidTerms);
            }

            let bond = callable.bond();
            let face = bond.outstanding_face(settlement)?;
            let ai = bond.accrued_per_100(settlement)?;
            let discount = CashflowDiscount::new(curve, curve_clock, as_of)?;
            let settle_df = discount.at(settlement)?;
            let time = |d: Date| -> Result<f64, CallableEngineError> {
                let t = curve_time(curve_clock, as_of, d);
                if !t.is_finite() || t < 0.0 || (d > as_of && t == 0.0) {
                    Err(CallableEngineError::InvalidClock)
                } else {
                    Ok(t)
                }
            };
            let settle_t = time(settlement)?;
            let df_incl_spread = |d: Date| -> Result<T, CallableEngineError> {
                let t = time(d)?;
                finite(discount.at(d)? * (-spread * t).exp())
            };

            struct EntitledFlow<'a, U> {
                flow: &'a YieldCashflow,
                date: Date,
                time: f64,
                amount: U,
            }
            let mut coupons: Vec<EntitledFlow<'_, T>> = Vec::new();
            let mut redemptions: Vec<EntitledFlow<'_, T>> = Vec::new();
            let mut straight = T::zero();
            for f in bond.entitled_cashflows(settlement)? {
                let t_pay = time(f.payment_date)?;
                let pv =
                    discount.at(f.payment_date)? * (-spread * (t_pay - settle_t)).exp() * f.amount;
                straight += pv;
                let item = EntitledFlow {
                    flow: f,
                    date: f.payment_date,
                    time: t_pay,
                    amount: T::from_f64(f.amount),
                };
                if f.coupon.is_some() {
                    coupons.push(item);
                } else {
                    redemptions.push(item);
                }
            }
            finite(straight)?;

            let report = |pv: T| -> Result<CallableBondValue<T>, CallableEngineError> {
                let dirty = finite(points(pv / settle_df, face))?;
                Ok(CallableBondValue {
                    currency_npv: finite(pv)?,
                    straight_npv: straight,
                    dirty_per_100: dirty,
                    clean_per_100: finite(dirty - ai)?,
                    accrued_per_100: ai,
                })
            };

            let (open, known) = resolve_open_or_known(callable.rights(), as_of, settlement)
                .map_err(engine_error)?;
            if let Some(r) = known {
                let k = if r.state == BondNoticeState::Called {
                    r.call
                } else {
                    r.put
                }
                .ok_or(CallableEngineError::InvalidTerms)?;
                let (r_face, accrued) = bond.redemption_basis(r.redemption)?;
                let mut retained = T::zero();
                for f in bond
                    .entitled_cashflows(settlement)?
                    .filter(|f| !cancelled(f, r))
                {
                    retained += discount.at(f.payment_date)?
                        * (-spread * (time(f.payment_date)? - settle_t)).exp()
                        * f.amount;
                }
                let red_pv = discount.at(r.redemption)?
                    * (-spread * (time(r.redemption)? - settle_t)).exp()
                    * contract_cash(k, r_face, accrued);
                return report(retained + red_pv);
            }
            if open.is_empty() {
                return report(straight);
            }

            // Prepare coupon pre/post flags and snapped callability events matching
            // DiscretizedCallableFixedRateBond (ql/experimental/callablebonds/discretizedcallablefixedratebond.cpp).
            #[derive(Clone, Copy)]
            struct CallEvent<'a, U: Real> {
                right: &'a BondCallPut<U>,
                eval_date: Date,
                time: f64,
                redemption_time: f64,
            }
            let mut coupon_is_pre = vec![false; coupons.len()];
            let mut events = Vec::with_capacity(open.len());

            for &r in &open {
                let mut eval_date = r.notice;
                let mut ex_time = time(eval_date)?;
                if self.snap_within_next_week {
                    for (j, c) in coupons.iter().enumerate() {
                        if ex_time <= c.time && c.time <= ex_time + 1.0 / 52.0 && eval_date < c.date
                        {
                            eval_date = c.date;
                            ex_time = c.time;
                            coupon_is_pre[j] = true;
                            break;
                        }
                    }
                }
                // Put a cancellable same-step coupon in continuation. Adding
                // it after exercise would require subtracting it from strike
                // cash first, which can erase a small redemption.
                for (pre, c) in coupon_is_pre.iter_mut().zip(&coupons) {
                    if close_time(c.time, ex_time) && cancelled(c.flow, r) {
                        *pre = true;
                    }
                }
                events.push(CallEvent {
                    right: r,
                    eval_date,
                    time: ex_time,
                    redemption_time: time(r.redemption)?,
                });
            }

            let mut mandatory: Vec<_> = redemptions
                .iter()
                .chain(&coupons)
                .map(|c| (c.date, c.time))
                .collect();
            for ev in &events {
                mandatory.push((ev.eval_date, ev.time));
                if ev.right.redemption > ev.eval_date {
                    mandatory.push((ev.right.redemption, ev.redemption_time));
                }
            }
            let (times, curve_times) = build_quantlib_time_grid(
                mandatory,
                self.time_steps,
                curve_clock,
                curve.reference_date(),
                as_of,
            )?;
            let tree = FittedShortRateTree::build(self.dynamics, curve, times, &curve_times)?;
            let last_step = tree.times.len() - 1;
            let apply_exercise = |step: usize,
                                  ev: &CallEvent<'_, T>,
                                  vals: &mut [T]|
             -> Result<(), CallableEngineError> {
                let r = ev.right;
                let (face, accrued) = bond.redemption_basis(r.redemption)?;
                for (price, is_put) in [(r.put, true), (r.call, false)] {
                    let Some(price) = price else { continue };
                    let mut immediate = T::zero();
                    let mut delayed = Vec::new();
                    let mut add =
                        |date: Date, t: f64, amount: T| -> Result<(), CallableEngineError> {
                            if t > ev.time && !close_time(t, ev.time) {
                                delayed.push((t, amount));
                            } else if date < ev.eval_date {
                                // QuantLib's within-week snap moves an earlier cash
                                // amount forward to the adjusted decision date.
                                immediate += amount
                                    * (df_incl_spread(date)? / df_incl_spread(ev.eval_date)?);
                            } else {
                                immediate += amount;
                            }
                            Ok(())
                        };
                    add(
                        r.redemption,
                        ev.redemption_time,
                        contract_cash(price, face, accrued),
                    )?;
                    // Exercise replaces everything already in the continuation.
                    // Restore retained cash and offset any cancelled post coupon.
                    for (c, pre) in coupons
                        .iter()
                        .zip(coupon_is_pre.iter().copied())
                        .chain(redemptions.iter().map(|c| (c, true)))
                    {
                        let in_vals = if close_time(c.time, ev.time) {
                            pre
                        } else {
                            c.time > ev.time
                        };
                        if in_vals != cancelled(c.flow, r) {
                            add(c.date, c.time, if in_vals { c.amount } else { -c.amount })?;
                        }
                    }
                    let branch = tree.delayed_cash(step, spread, delayed)?;
                    for (j, v) in vals.iter_mut().enumerate() {
                        let k = finite(if branch.is_empty() {
                            immediate
                        } else {
                            immediate + branch[j]
                        })?;
                        *v = if is_put { v.max_val(k) } else { v.min_val(k) };
                    }
                }
                Ok(())
            };
            let apply_step_events =
                |step: usize, vals: &mut [T]| -> Result<(), CallableEngineError> {
                    let t_step = tree.times[step];
                    for red in &redemptions {
                        if close_time(red.time, t_step) {
                            for v in vals.iter_mut() {
                                *v += red.amount;
                            }
                        }
                    }
                    for (j, c) in coupons.iter().enumerate() {
                        if coupon_is_pre[j] && close_time(c.time, t_step) {
                            for v in vals.iter_mut() {
                                *v += c.amount;
                            }
                        }
                    }
                    for ev in events.iter().rev() {
                        if close_time(ev.time, t_step) {
                            apply_exercise(step, ev, vals)?;
                        }
                    }
                    for (j, c) in coupons.iter().enumerate() {
                        if !coupon_is_pre[j] && close_time(c.time, t_step) {
                            for v in vals.iter_mut() {
                                *v += c.amount;
                            }
                        }
                    }
                    Ok(())
                };

            let mut vals = vec![T::zero(); tree.level_size(last_step)];
            apply_step_events(last_step, &mut vals)?;

            for step in (0..last_step).rev() {
                vals = tree.rollback_step(step, &vals, spread);
                apply_step_events(step, &mut vals)?;
            }

            // Note: In QuantLib TreeCallableFixedRateBondEngine, spread discounts from t = 0 (`as_of`);
            // when `settlement > as_of`, `settlementValue = value / discountCurve->discount(settlement)`
            // if spread is from `as_of`, or `* exp(spread * settle_t)` if spread starts at `settlement`.
            // Matching `DatedCallableBond` convention where spread accrues from `settlement`:
            let pv_at_as_of = vals[0] * (spread * settle_t).exp();
            report(pv_at_as_of)
        })
    }
}

// =============================================================================
// 3. BlackCallableFixedRateBondEngine
// =============================================================================

/// Diagnostic breakdown from [`BlackCallableFixedRateBondEngine`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlackCallableBondDetails<T: Real = f64> {
    pub spot_income: T,
    pub forward_cash_price: T,
    pub cash_strike: T,
    pub forward_ytm: T,
    pub forward_modified_duration: T,
    pub forward_yield_volatility: T,
    pub forward_price_volatility: T,
    pub embedded_option_value: T,
}

/// Black76 forward-bond / yield-volatility callable fixed-rate bond engine
/// (`QuantLib::BlackCallableFixedRateBondEngine`).
#[derive(Clone, Debug)]
pub struct BlackCallableFixedRateBondEngine {
    pub vol_reference: Date,
    pub vol_clock: DayCounter,
    pub yield_day_counter: DayCounter,
    pub frequency: Frequency,
}

impl BlackCallableFixedRateBondEngine {
    pub fn new(
        vol_reference: Date,
        vol_clock: DayCounter,
        yield_day_counter: DayCounter,
        frequency: Frequency,
    ) -> Self {
        let freq = match frequency {
            Frequency::NoFrequency | Frequency::Once => Frequency::Annual,
            other => other,
        };
        Self {
            vol_reference,
            vol_clock,
            yield_day_counter,
            frequency: freq,
        }
    }

    fn forward_yield_duration<T: Real>(
        &self,
        bond: &DatedFixedBond,
        redemption: Date,
        ex_price: T,
        full_price: T,
    ) -> Result<(T, T), CallableEngineError> {
        // A coupon detaching on the redemption date remains in the option
        // basket. Ordinary settlement on its ex-date would exclude it.
        let detaches = |c: &ql_instruments::DatedFixedCoupon| {
            c.ex_coupon_date == Some(redemption) && c.payment_date > redemption
        };
        let adjusted;
        let bond = if bond.fixed_coupons().iter().any(detaches) {
            let mut coupons = bond.fixed_coupons().to_vec();
            for c in coupons.iter_mut().filter(|c| detaches(c)) {
                c.ex_coupon_date = None;
            }
            adjusted = DatedFixedBond::try_new(
                bond.issue_date(),
                coupons,
                bond.principal_payments().to_vec(),
            )?;
            &adjusted
        } else {
            bond
        };

        // Yield is quoted against the outstanding face after same-day
        // principal. The price volatility uses the duration of all cash,
        // including that principal with zero time to payment.
        let comp = Compounding::Compounded(self.frequency);
        let y = bond.yield_from_price(
            redemption,
            DatedBondPrice::Dirty(points(ex_price, bond.outstanding_face(redemption)?)),
            self.yield_day_counter.clone(),
            comp,
        )?;
        let rate = InterestRate::try_new(y, self.yield_day_counter.clone(), comp)?;
        let mut last = redemption;
        let mut time = 0.;
        let mut df = T::one();
        let mut duration = T::zero();
        for f in bond
            .cashflows()
            .iter()
            .filter(|f| f.payment_date > redemption)
        {
            let dt = f.step_time(&self.yield_day_counter, last, redemption);
            if dt != 0. {
                df *= rate.discount_factor(T::from_f64(dt))?;
                time += dt;
            }
            last = f.payment_date;
            if !f.is_ex_coupon(redemption) {
                duration +=
                    ql_math::scaled_math::mul_ratio(df * time, T::from_f64(f.amount), full_price);
            }
        }
        let m = self.frequency.periods_per_year() as f64;
        Ok((y, finite(duration / (T::one() + y / m))?))
    }

    /// Price a single-exercise callable or puttable fixed-rate bond with constant forward yield volatility.
    pub fn price_constant_vol<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        callable: &DatedCallableBond<T>,
        settlement: Date,
        discount_curve: &D,
        discount_clock: &DayCounter,
        forward_yield_vol: T,
    ) -> Result<(CallableBondValue<T>, BlackCallableBondDetails<T>), CallableEngineError> {
        self.price_with_vol(
            callable,
            settlement,
            discount_curve,
            discount_clock,
            |_ex_time, _rem_tenor, _strike| Ok(forward_yield_vol),
        )
    }

    /// Price a single-exercise callable or puttable fixed-rate bond with a general
    /// yield-volatility lookup `(exercise_time, remaining_bond_time, cash_strike) -> yield_vol`.
    pub fn price_with_vol<T: Real, D: YieldTermStructure<T> + ?Sized>(
        &self,
        callable: &DatedCallableBond<T>,
        settlement: Date,
        discount_curve: &D,
        discount_clock: &DayCounter,
        mut yield_vol_lookup: impl FnMut(f64, f64, T) -> Result<T, CallableEngineError>,
    ) -> Result<(CallableBondValue<T>, BlackCallableBondDetails<T>), CallableEngineError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let ref_date = discount_curve.reference_date();
            if settlement < ref_date {
                return Err(CallableEngineError::InvalidClock);
            }
            let (open, known) = resolve_open_or_known(callable.rights(), ref_date, settlement)
                .map_err(engine_error)?;
            if known.is_some() || open.len() != 1 {
                return Err(CallableEngineError::NotSingleExercise);
            }
            let right = open[0];
            let exercise_date = right.notice;
            let redemption_date = right.redemption;
            if exercise_date < settlement || exercise_date < self.vol_reference {
                return Err(CallableEngineError::InvalidClock);
            }
            let (is_call, strike_quote) = match (right.call, right.put) {
                (Some(c), None) => (true, c),
                (None, Some(p)) => (false, p),
                _ => return Err(CallableEngineError::NotSingleExercise),
            };

            let bond = callable.bond();
            let face = bond.outstanding_face(settlement)?;
            let ai = bond.accrued_per_100(settlement)?;
            let disc_ref = CashflowDiscount::new(discount_curve, discount_clock, ref_date)?;
            let df_settle = disc_ref.at(settlement)?;
            let df_red = disc_ref.at(redemption_date)?;

            // Partition entitled cashflows via `cancelled(f, right)` anchored at `right.redemption`:
            let mut npv_ref = T::zero();
            let mut income_ref = T::zero();
            let mut same_day_cancelled_cash = 0.0;
            let mut after_ref = T::zero();
            for f in bond.entitled_cashflows(settlement)? {
                let pv = disc_ref.at(f.payment_date)? * f.amount;
                npv_ref += pv;
                if !cancelled(f, right) {
                    income_ref += pv;
                } else if f.payment_date == redemption_date {
                    same_day_cancelled_cash += f.amount;
                } else {
                    after_ref += pv;
                }
            }
            let value_settle = npv_ref / df_settle;
            let spot_income = income_ref / df_settle;

            // Forward cash price of cancelled bond flows at `redemption_date`:
            let fwd_ex_cash_price = after_ref / df_red;
            let fwd_cash_price = fwd_ex_cash_price + same_day_cancelled_cash;
            if !fwd_cash_price.all_lanes_finite()
                || fwd_cash_price.val() <= 0.0
                || !fwd_ex_cash_price.all_lanes_finite()
                || fwd_ex_cash_price.val() <= 0.0
            {
                return Err(CallableEngineError::Numerical);
            }

            let (red_face, red_accrued) = bond.redemption_basis(redemption_date)?;
            let cash_strike = contract_cash(strike_quote, red_face, red_accrued);
            if !cash_strike.all_lanes_finite() || cash_strike.val() <= 0.0 {
                return Err(CallableEngineError::InvalidTerms);
            }

            let (fwd_ytm, fwd_dur) = self.forward_yield_duration(
                bond,
                redemption_date,
                fwd_ex_cash_price,
                fwd_cash_price,
            )?;
            let exercise_time = curve_time(&self.vol_clock, self.vol_reference, exercise_date);
            let maturity_time =
                curve_time(&self.vol_clock, self.vol_reference, callable.maturity());
            if !exercise_time.is_finite()
                || exercise_time < 0.0
                || !maturity_time.is_finite()
                || maturity_time < exercise_time
            {
                return Err(CallableEngineError::InvalidClock);
            }

            let yield_vol =
                yield_vol_lookup(exercise_time, maturity_time - exercise_time, cash_strike)?;
            if !yield_vol.all_lanes_finite() || yield_vol.val() < 0.0 {
                return Err(CallableEngineError::InvalidTerms);
            }
            if yield_vol.val() > 0.0 && exercise_time > 0.0 && fwd_ytm.val() <= 0.0 {
                return Err(CallableEngineError::Numerical);
            }
            let fwd_price_vol = yield_vol * fwd_dur * fwd_ytm;

            // A binding call replaces the underlying with strike cash
            // minus a put. Keep that small amount directly.
            let binding = is_call && fwd_cash_price.val() > cash_strike.val();
            let call = is_call && !binding;
            let option = if exercise_time == 0.0 || fwd_price_vol.val() <= 0.0 {
                (if call {
                    fwd_cash_price - cash_strike
                } else {
                    cash_strike - fwd_cash_price
                })
                .max_val(T::zero())
            } else {
                black76_undiscounted(
                    fwd_cash_price,
                    cash_strike,
                    fwd_price_vol,
                    T::from_f64(exercise_time),
                    call,
                )
            };

            let disc_to_settle = df_red / df_settle;
            let (currency_npv, settle_val, embedded_opt) = if binding {
                let covered = cash_strike - option;
                (
                    covered.mul_add(df_red, income_ref),
                    covered.mul_add(disc_to_settle, spot_income),
                    (fwd_cash_price - cash_strike) + option,
                )
            } else {
                let signed = if is_call { -option } else { option };
                (
                    npv_ref + signed * df_red,
                    value_settle + signed * disc_to_settle,
                    option,
                )
            };

            let dirty_per_100 = finite(points(settle_val, face))?;
            let clean_per_100 = finite(dirty_per_100 - ai)?;
            let val = CallableBondValue {
                currency_npv: finite(currency_npv)?,
                straight_npv: finite(npv_ref)?,
                clean_per_100,
                dirty_per_100,
                accrued_per_100: ai,
            };
            let details = BlackCallableBondDetails {
                spot_income: finite(spot_income)?,
                forward_cash_price: finite(fwd_cash_price)?,
                cash_strike: finite(cash_strike)?,
                forward_ytm: finite(fwd_ytm)?,
                forward_modified_duration: finite(fwd_dur)?,
                forward_yield_volatility: finite(yield_vol)?,
                forward_price_volatility: finite(fwd_price_vol)?,
                embedded_option_value: finite(embedded_opt)?,
            };
            Ok((val, details))
        })
    }
}
