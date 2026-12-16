//! 1D Black–Scholes / Local-Vol and 2D Heston Finite-Difference Barrier & Rebate Engines
//! matching QuantLib `156c70ecb`:
//! - [`FdmPointHistoryCondition`]: records 1D mesher point trajectories and full ex-dividend
//!   solution slices (`ql/methods/finitedifferences/stepconditions/fdmpointhistorycondition.cpp`).
//! - [`FdBlackScholesBarrierEngine`] & [`FdBlackScholesRebateEngine`]: 1D Crank–Nicolson + Rannacher
//!   (and TR-BDF2) barrier/rebate engines over flat, dated term-structure, or Dupire local-vol
//!   processes with single (`UpIn`, `UpOut`, `DownIn`, `DownOut`) and double (`KnockIn`, `KnockOut`)
//!   barriers, `RebateAtHit` vs `RebateAtExpiry`, European/Bermudan/American exercise, and
//!   `156c70ecb`'s two-pass `FdmPointHistoryCondition` discrete-dividend knock-in algorithm.
//! - [`FdHestonBarrierEngine`], [`FdHestonDoubleBarrierEngine`], & [`FdHestonRebateEngine`]:
//!   2D $(x = \ln S, v)$ Hundsdorfer–Verwer ADI engines under Heston / zero-jump Bates parameters
//!   with optional leverage function $L(t, S)$ and discrete cash dividends.

use crate::fd_models_ext::{
    Fd1dScheme, FdExerciseStyle, FdValuation, build_aligned_time_steps,
    build_log_spot_cell_averaged_payoff, lagrange_2d_x_jet,
};
use crate::fokker_planck_and_slv::{
    AdiStep2D, AdiWorkspace2D, RiskNeutralDensity, SquareRootCirRnd, TrBdf2Stepper, TridiagOp1D,
    interp_quadratic_2d,
};
use crate::{AdiScheme, PdeError, SinhGrid1D};
use ql_instruments::{BarrierType, DatedEquityMarket, OptionType};
use ql_math::inv_norm_cdf_f64;
use ql_models::{BatesParams, HestonParams};
use ql_time::Date;
use std::sync::Arc;

/// Double-barrier knock direction for finite-difference PDE engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FdDoubleBarrierType {
    KnockOut,
    KnockIn,
}

/// Rebate payment timing convention for finite-difference barrier and rebate engines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FdRebateTiming {
    /// Knock-out rebate paid immediately upon hitting the barrier; knock-in rebate paid at expiry if never hit.
    #[default]
    RebateAtHit,
    /// Rebate settled at option maturity $T$ (discounted by $D_r(t, T)$ on a knock-out hit at time $t$,
    /// or paid at $T$ on survival for a knock-in / no-touch).
    RebateAtExpiry,
}

/// Standalone payoff mode for [`FdBlackScholesRebateEngine`] and [`FdHestonRebateEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FdRebatePayoffMode {
    /// One-touch rebate: pays `rebate` when the barrier is hit (immediately if `RebateAtHit`,
    /// or deferred to $T$ if `RebateAtExpiry`), and `0` if never hit.
    #[default]
    PayAtHit,
    /// No-touch / knock-in survival rebate: pays `rebate` at expiry $T$ if the barrier is never hit,
    /// and `0` if hit.
    PayAtExpiryIfNoHit,
    /// QuantLib `FdBlackScholesRebateEngine` / `FdHestonRebateEngine` parity helper:
    /// pays `rebate` at hit AND `rebate` at expiry on survival.
    QuantLibParityHelper,
}

/// Optional local-volatility or Heston-SLV leverage callback $f(t, S) \to \sigma_{\text{loc}}(t, S)$.
pub type LocalSurfaceFn = Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>;

/// 1D Black–Scholes / Dupire local-volatility process specification on physical time $t \in [0, T]$.
#[derive(Clone)]
pub struct FdBsProcessSpec {
    /// Risk-free discount factor $D_r(t) = \exp(-\int_0^t r(u)\,du)$ with $D_r(0) = 1$.
    risk_free_df: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    /// Dividend discount factor $D_q(t) = \exp(-\int_0^t q(u)\,du)$ with $D_q(0) = 1$.
    dividend_df: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    /// Accumulated Black ATM/strike variance $V(t) = \int_0^t \sigma(u)^2\,du$ with $V(0) = 0$.
    black_variance: Arc<dyn Fn(f64) -> f64 + Send + Sync>,
    /// Optional Dupire local volatility $\sigma_{\text{loc}}(t, S)$.
    pub local_vol: Option<LocalSurfaceFn>,
    /// Optional overwrite value when local volatility is non-finite or non-positive (`> 0` enables overwrite).
    pub illegal_local_vol_overwrite: Option<f64>,
    /// Mandatory curve knot times in $(0, T)$ to include in PDE time stepping.
    pub curve_knots: Vec<f64>,
}

impl std::fmt::Debug for FdBsProcessSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdBsProcessSpec")
            .field("has_local_vol", &self.local_vol.is_some())
            .field(
                "illegal_local_vol_overwrite",
                &self.illegal_local_vol_overwrite,
            )
            .field("curve_knots", &self.curve_knots)
            .finish()
    }
}

impl FdBsProcessSpec {
    /// Constant continuous risk-free rate `rate`, dividend yield `div`, and Black volatility `sigma`.
    pub fn flat(rate: f64, div: f64, sigma: f64) -> Result<Self, PdeError> {
        if ![rate, div, sigma].iter().all(|v| v.is_finite()) || sigma <= 0.0 {
            return Err(PdeError::InvalidParameters(
                "invalid flat Black-Scholes parameters",
            ));
        }
        Ok(Self {
            risk_free_df: Arc::new(move |t| (-rate * t).exp()),
            dividend_df: Arc::new(move |t| (-div * t).exp()),
            black_variance: Arc::new(move |t| sigma * sigma * t.max(0.0)),
            local_vol: None,
            illegal_local_vol_overwrite: None,
            curve_knots: Vec::new(),
        })
    }

    /// Construct a time-dependent Black–Scholes process from a [`DatedEquityMarket`] between
    /// `valuation` and `maturity` using ACT/365F physical time $t = (\text{days}(d) - \text{days}(a)) / 365$.
    pub fn from_dated_market(
        market: &DatedEquityMarket<f64>,
        valuation: Date,
        maturity: Date,
    ) -> Result<(Self, f64), PdeError> {
        if maturity < valuation {
            return Err(PdeError::InvalidParameters(
                "maturity precedes valuation date",
            ));
        }
        let time_of = |d: Date| (i64::from(d.days()) - i64::from(valuation.days())) as f64 / 365.0;
        let expiry = time_of(maturity);

        let mut dates = vec![valuation, maturity];
        for knots in [
            market.risk_free.knot_dates(),
            market.carry.knot_dates(),
            market.variance.knot_dates(),
        ] {
            dates.extend(
                knots
                    .iter()
                    .copied()
                    .filter(|d| valuation < *d && *d < maturity),
            );
        }
        dates.sort_unstable();
        dates.dedup();

        let ts: Vec<f64> = dates.iter().map(|&d| time_of(d)).collect();
        let mut log_r = Vec::with_capacity(dates.len());
        let mut log_q = Vec::with_capacity(dates.len());
        let mut var = Vec::with_capacity(dates.len());
        for &d in &dates {
            log_r.push(market.risk_free.log_discount_change(valuation, d)?);
            log_q.push(market.carry.log_discount_change(valuation, d)?);
            var.push(market.variance.variance_increment(valuation, d)?);
        }
        if var.windows(2).any(|w| w[1] < w[0] - 1e-15) {
            return Err(PdeError::InvalidParameters(
                "decreasing dated equity variance",
            ));
        }
        if expiry > 0.0 && var.last().copied().unwrap_or(0.0) <= 0.0 {
            return Err(PdeError::InvalidParameters(
                "dated equity variance over option life must be positive",
            ));
        }

        let interp_piecewise = |knots_t: &[f64], vals: &[f64], t: f64| -> f64 {
            if knots_t.len() <= 1 || t <= 0.0 {
                return vals[0];
            }
            let last = knots_t.len() - 1;
            if t >= knots_t[last] {
                let dt = (knots_t[last] - knots_t[last - 1]).max(1e-14);
                let slope = (vals[last] - vals[last - 1]) / dt;
                return vals[last] + slope * (t - knots_t[last]);
            }
            let idx = knots_t.partition_point(|&tk| tk <= t).clamp(1, last);
            let w = (t - knots_t[idx - 1]) / (knots_t[idx] - knots_t[idx - 1]).max(1e-14);
            vals[idx - 1] + w * (vals[idx] - vals[idx - 1])
        };

        let ts_r = ts.clone();
        let ts_q = ts.clone();
        let ts_v = ts.clone();
        let curve_knots: Vec<f64> = ts
            .iter()
            .copied()
            .filter(|&t| t > 0.0 && t < expiry)
            .collect();

        Ok((
            Self {
                risk_free_df: Arc::new(move |t| interp_piecewise(&ts_r, &log_r, t).exp()),
                dividend_df: Arc::new(move |t| interp_piecewise(&ts_q, &log_q, t).exp()),
                black_variance: Arc::new(move |t| interp_piecewise(&ts_v, &var, t).max(0.0)),
                local_vol: None,
                illegal_local_vol_overwrite: None,
                curve_knots,
            },
            expiry,
        ))
    }

    /// Attach a Dupire local-volatility surface $\sigma_{\text{loc}}(t, S)$.
    pub fn with_local_vol(
        mut self,
        local_vol: LocalSurfaceFn,
        illegal_overwrite: Option<f64>,
    ) -> Self {
        self.local_vol = Some(local_vol);
        self.illegal_local_vol_overwrite = illegal_overwrite;
        self
    }

    #[inline]
    pub fn discount_r(&self, t: f64) -> f64 {
        (self.risk_free_df)(t.max(0.0))
    }

    #[inline]
    pub fn discount_q(&self, t: f64) -> f64 {
        (self.dividend_df)(t.max(0.0))
    }

    #[inline]
    pub fn forward_rate_r(&self, t1: f64, t2: f64) -> f64 {
        let dt = (t2 - t1).abs();
        if dt <= 1e-14 {
            let h = 1e-6;
            -(self.discount_r(t1 + h) / self.discount_r(t1)).ln() / h
        } else {
            let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
            -(self.discount_r(hi) / self.discount_r(lo)).ln() / (hi - lo)
        }
    }

    #[inline]
    pub fn forward_rate_q(&self, t1: f64, t2: f64) -> f64 {
        let dt = (t2 - t1).abs();
        if dt <= 1e-14 {
            let h = 1e-6;
            -(self.discount_q(t1 + h) / self.discount_q(t1)).ln() / h
        } else {
            let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
            -(self.discount_q(hi) / self.discount_q(lo)).ln() / (hi - lo)
        }
    }

    #[inline]
    pub fn forward_variance_rate(&self, t1: f64, t2: f64) -> f64 {
        let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        let dt = hi - lo;
        if dt <= 1e-14 {
            let h = 1e-6;
            (((self.black_variance)(lo + h) - (self.black_variance)(lo)) / h).max(0.0)
        } else {
            (((self.black_variance)(hi) - (self.black_variance)(lo)) / dt).max(0.0)
        }
    }

    #[inline]
    pub fn reference_vol(&self, expiry: f64) -> f64 {
        if expiry <= 1e-14 {
            self.forward_variance_rate(0.0, 1e-4).sqrt().max(1e-4)
        } else {
            (((self.black_variance)(expiry) - (self.black_variance)(0.0)).max(0.0) / expiry)
                .sqrt()
                .max(1e-4)
        }
    }
}

// -----------------------------------------------------------------------------
// Monotone Cubic Natural Spline (Fritsch-Carlson / Hyman 1983, matching QuantLib)
// -----------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct MonotoneCubicSpline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    ms: Vec<f64>,
}

impl MonotoneCubicSpline {
    pub(crate) fn new(xs: &[f64], ys: &[f64]) -> Self {
        let n = xs.len();
        assert!(n >= 2 && ys.len() == n);
        if n == 2 {
            let s = (ys[1] - ys[0]) / (xs[1] - xs[0]).max(1e-30);
            return Self {
                xs: xs.to_vec(),
                ys: ys.to_vec(),
                ms: vec![s, s],
            };
        }

        let mut h = vec![0.0; n - 1];
        let mut sec = vec![0.0; n - 1];
        for i in 0..n - 1 {
            h[i] = (xs[i + 1] - xs[i]).max(1e-30);
            sec[i] = (ys[i + 1] - ys[i]) / h[i];
        }

        // Solve natural cubic spline second derivatives M_i (M_0 = M_{n-1} = 0), then convert to slopes m_i.
        let m_int = n - 2;
        let mut c_star = vec![0.0; m_int];
        let mut d_star = vec![0.0; m_int];
        for k in 0..m_int {
            let i = k + 1;
            let a = if k == 0 { 0.0 } else { h[i - 1] };
            let b = 2.0 * (h[i - 1] + h[i]);
            let c = if k + 1 == m_int { 0.0 } else { h[i] };
            let r = 6.0 * (sec[i] - sec[i - 1]);
            let den = if k == 0 { b } else { b - a * c_star[k - 1] };
            c_star[k] = c / den;
            d_star[k] = if k == 0 {
                r / den
            } else {
                (r - a * d_star[k - 1]) / den
            };
        }
        let mut second = vec![0.0; n];
        for k in (0..m_int).rev() {
            second[k + 1] = if k + 1 == m_int {
                d_star[k]
            } else {
                d_star[k] - c_star[k] * second[k + 2]
            };
        }

        let mut ms = vec![0.0; n];
        for i in 0..n - 1 {
            ms[i] = sec[i] - h[i] * (2.0 * second[i] + second[i + 1]) / 6.0;
        }
        ms[n - 1] = sec[n - 2] + h[n - 2] * (second[n - 2] + 2.0 * second[n - 1]) / 6.0;

        // Apply Fritsch-Carlson / Hyman monotonicity filter so the cubic never overshoots.
        if ms[0] * sec[0] <= 0.0 {
            ms[0] = 0.0;
        } else if ms[0].abs() > 3.0 * sec[0].abs() {
            ms[0] = 3.0 * sec[0];
        }
        if ms[n - 1] * sec[n - 2] <= 0.0 {
            ms[n - 1] = 0.0;
        } else if ms[n - 1].abs() > 3.0 * sec[n - 2].abs() {
            ms[n - 1] = 3.0 * sec[n - 2];
        }
        for i in 1..n - 1 {
            if sec[i - 1] * sec[i] <= 0.0 {
                ms[i] = 0.0;
            } else {
                let bound = 3.0 * sec[i - 1].abs().min(sec[i].abs());
                let sign = sec[i].signum();
                if ms[i] * sign <= 0.0 {
                    ms[i] = 0.0;
                } else if ms[i].abs() > bound {
                    ms[i] = sign * bound;
                }
            }
        }
        for i in 0..n - 1 {
            if sec[i].abs() <= 1e-30 {
                ms[i] = 0.0;
                ms[i + 1] = 0.0;
            } else {
                let alpha = ms[i] / sec[i];
                let beta = ms[i + 1] / sec[i];
                let r2 = alpha * alpha + beta * beta;
                if r2 > 9.0 {
                    let tau = 3.0 / r2.sqrt();
                    ms[i] = tau * alpha * sec[i];
                    ms[i + 1] = tau * beta * sec[i];
                }
            }
        }

        Self {
            xs: xs.to_vec(),
            ys: ys.to_vec(),
            ms,
        }
    }

    #[inline]
    pub(crate) fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ys[0] + self.ms[0] * (x - self.xs[0]);
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1] + self.ms[n - 1] * (x - self.xs[n - 1]);
        }
        let idx = self.xs.partition_point(|&xi| xi <= x).clamp(1, n - 1) - 1;
        let h = self.xs[idx + 1] - self.xs[idx];
        let t = (x - self.xs[idx]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.ys[idx]
            + h10 * h * self.ms[idx]
            + h01 * self.ys[idx + 1]
            + h11 * h * self.ms[idx + 1]
    }

    #[inline]
    pub(crate) fn jet(&self, x: f64) -> (f64, f64, f64) {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return (self.ys[0] + self.ms[0] * (x - self.xs[0]), self.ms[0], 0.0);
        }
        if x >= self.xs[n - 1] {
            return (
                self.ys[n - 1] + self.ms[n - 1] * (x - self.xs[n - 1]),
                self.ms[n - 1],
                0.0,
            );
        }
        let idx = self.xs.partition_point(|&xi| xi <= x).clamp(1, n - 1) - 1;
        let h = self.xs[idx + 1] - self.xs[idx];
        let t = (x - self.xs[idx]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let val = (2.0 * t3 - 3.0 * t2 + 1.0) * self.ys[idx]
            + (t3 - 2.0 * t2 + t) * h * self.ms[idx]
            + (-2.0 * t3 + 3.0 * t2) * self.ys[idx + 1]
            + (t3 - t2) * h * self.ms[idx + 1];
        let dval = ((6.0 * t2 - 6.0 * t) * (self.ys[idx] - self.ys[idx + 1])) / h
            + (3.0 * t2 - 4.0 * t + 1.0) * self.ms[idx]
            + (3.0 * t2 - 2.0 * t) * self.ms[idx + 1];
        let ddval = ((12.0 * t - 6.0) * (self.ys[idx] - self.ys[idx + 1])) / (h * h)
            + ((6.0 * t - 4.0) * self.ms[idx] + (6.0 * t - 2.0) * self.ms[idx + 1]) / h;
        (val, dval, ddval)
    }
}

#[inline]
pub(crate) fn linear_interp_clamped(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let idx = xs.partition_point(|&xi| xi <= x).clamp(1, n - 1) - 1;
    let w = (x - xs[idx]) / (xs[idx + 1] - xs[idx]).max(1e-30);
    ys[idx] + w * (ys[idx + 1] - ys[idx])
}

#[inline]
pub(crate) fn uniform_grid_1d(n: usize, min: f64, max: f64) -> SinhGrid1D {
    let n = n.max(3);
    let step = (max - min) / (n - 1) as f64;
    let nodes: Vec<f64> = (0..n)
        .map(|i| {
            if i + 1 == n {
                max
            } else {
                min + i as f64 * step
            }
        })
        .collect();
    build_grid_from_nodes(nodes)
}

pub(crate) fn build_grid_from_nodes(nodes: Vec<f64>) -> SinhGrid1D {
    let n = nodes.len();
    let mut g = SinhGrid1D {
        nodes,
        first_minus: vec![0.0; n],
        first_zero: vec![0.0; n],
        first_plus: vec![0.0; n],
        second_minus: vec![0.0; n],
        second_zero: vec![0.0; n],
        second_plus: vec![0.0; n],
    };
    for i in 1..n - 1 {
        let hm = g.nodes[i] - g.nodes[i - 1];
        let hp = g.nodes[i + 1] - g.nodes[i];
        g.first_minus[i] = -hp / (hm * (hm + hp));
        g.first_zero[i] = (hp - hm) / (hm * hp);
        g.first_plus[i] = hm / (hp * (hm + hp));
        g.second_minus[i] = 2.0 / (hm * (hm + hp));
        g.second_zero[i] = -2.0 / (hm * hp);
        g.second_plus[i] = 2.0 / (hp * (hm + hp));
    }
    g
}

// -----------------------------------------------------------------------------
// FdmPointHistoryCondition (QuantLib 156c70ecb fdmpointhistorycondition.cpp)
// -----------------------------------------------------------------------------

/// Step condition recording the interpolated value at a given 1D mesher coordinate $x$
/// across time steps, together with full solution slices at specified `solution_times`
/// (matching `QuantLib::FdmPointHistoryCondition` introduced in `156c70ecb`).
#[derive(Clone, Debug)]
pub struct FdmPointHistoryCondition {
    locations: Vec<f64>,
    x: f64,
    solution_times: Vec<f64>,
    time_tol: f64,
    values: Vec<(f64, f64)>,
    solutions: Vec<(f64, Vec<f64>)>,
}

impl FdmPointHistoryCondition {
    /// Create a point-history recorder on `locations` at coordinate `x`, keeping full
    /// grid solutions at `solution_times`.
    pub fn new(locations: Vec<f64>, x: f64, solution_times: Vec<f64>) -> Result<Self, PdeError> {
        if locations.len() < 2
            || locations.windows(2).any(|w| w[1] <= w[0])
            || !x.is_finite()
            || x < locations[0] - 1e-12
            || x > locations[locations.len() - 1] + 1e-12
        {
            return Err(PdeError::InvalidParameters(
                "FdmPointHistoryCondition target x outside 1D mesher range",
            ));
        }
        let max_t = solution_times
            .iter()
            .copied()
            .fold(1.0_f64, |acc, t| acc.max(t.abs()));
        Ok(Self {
            x: x.clamp(locations[0], locations[locations.len() - 1]),
            locations,
            solution_times,
            time_tol: 1e-11 * max_t,
            values: Vec::new(),
            solutions: Vec::new(),
        })
    }

    /// Record the solution `a` at physical time `t`.
    pub fn apply_to(&mut self, a: &[f64], t: f64) -> Result<(), PdeError> {
        if a.len() != self.locations.len() {
            return Err(PdeError::InvalidGrid);
        }
        let spline = MonotoneCubicSpline::new(&self.locations, a);
        let val = spline.eval(self.x);

        if let Some(pos) = self
            .values
            .iter()
            .position(|&(tk, _)| (tk - t).abs() <= self.time_tol)
        {
            self.values[pos] = (t, val);
        } else {
            let idx = self.values.partition_point(|&(tk, _)| tk < t);
            self.values.insert(idx, (t, val));
        }

        if self
            .solution_times
            .iter()
            .any(|&st| (st - t).abs() <= self.time_tol)
        {
            if let Some(pos) = self
                .solutions
                .iter()
                .position(|&(tk, _)| (tk - t).abs() <= self.time_tol)
            {
                self.solutions[pos] = (t, a.to_vec());
            } else {
                self.solutions.push((t, a.to_vec()));
            }
        }
        Ok(())
    }

    /// Recorded value at physical time `t` (linear between recorded times, flat beyond endpoints).
    pub fn value_at(&self, t: f64) -> Result<f64, PdeError> {
        if self.values.is_empty() {
            return Err(PdeError::SolverFailed(
                "FdmPointHistoryCondition has no recorded values",
            ));
        }
        let n = self.values.len();
        if t <= self.values[0].0 + self.time_tol {
            return Ok(self.values[0].1);
        }
        if t >= self.values[n - 1].0 - self.time_tol {
            return Ok(self.values[n - 1].1);
        }
        let upper = self.values.partition_point(|&(tk, _)| tk < t);
        if (self.values[upper].0 - t).abs() <= self.time_tol {
            return Ok(self.values[upper].1);
        }
        let lower = upper - 1;
        let w = (t - self.values[lower].0) / (self.values[upper].0 - self.values[lower].0);
        Ok((1.0 - w) * self.values[lower].1 + w * self.values[upper].1)
    }

    /// Full solution slice recorded at `t` (must be one of `solution_times`).
    pub fn solution_at(&self, t: f64) -> Result<&[f64], PdeError> {
        self.solutions
            .iter()
            .find(|&&(tk, _)| (tk - t).abs() <= self.time_tol)
            .map(|(_, sol)| sol.as_slice())
            .ok_or(PdeError::SolverFailed(
                "FdmPointHistoryCondition has no solution recorded at requested time",
            ))
    }
}

// -----------------------------------------------------------------------------
// 1. FdBlackScholesBarrierEngine & FdBlackScholesRebateEngine
// -----------------------------------------------------------------------------

/// Single-barrier contract specification for [`FdBlackScholesBarrierEngine`] and [`FdBlackScholesRebateEngine`].
#[derive(Clone, Debug)]
pub struct FdBsSingleBarrierSpec {
    pub spot: f64,
    pub strike: f64,
    pub barrier: f64,
    pub rebate: f64,
    pub rebate_timing: FdRebateTiming,
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub expiry: f64,
    pub exercise: FdExerciseStyle,
    /// Optional start time $t_{\text{start}} \in [0, T]$ for deferred American exercise (`0.0` for standard American).
    pub american_exercise_start: f64,
    /// Discrete cash ex-dividends `(time_in_years, cash_amount)` in $[0, T]$.
    pub cash_dividends: Vec<(f64, f64)>,
    pub process: FdBsProcessSpec,
}

/// Double-barrier contract specification for [`FdBlackScholesBarrierEngine`] and [`FdBlackScholesRebateEngine`].
#[derive(Clone, Debug)]
pub struct FdBsDoubleBarrierSpec {
    pub spot: f64,
    pub strike: f64,
    pub barrier_lo: f64,
    pub barrier_hi: f64,
    pub rebate: f64,
    pub rebate_timing: FdRebateTiming,
    pub option_type: OptionType,
    pub barrier_type: FdDoubleBarrierType,
    pub expiry: f64,
    pub exercise: FdExerciseStyle,
    pub american_exercise_start: f64,
    pub cash_dividends: Vec<(f64, f64)>,
    pub process: FdBsProcessSpec,
}

/// 1D Finite-Difference Black–Scholes / Dupire Local-Vol Barrier Option Engine (`FdBlackScholesBarrierEngine`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FdBlackScholesBarrierEngine {
    pub nt: usize,
    pub nx: usize,
    pub damping_steps: usize,
    pub scheme: Fd1dScheme,
}

impl Default for FdBlackScholesBarrierEngine {
    fn default() -> Self {
        Self {
            nt: 200,
            nx: 400,
            damping_steps: 2,
            scheme: Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
        }
    }
}

/// 1D Finite-Difference Black–Scholes / Dupire Local-Vol Barrier Rebate Engine (`FdBlackScholesRebateEngine`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FdBlackScholesRebateEngine {
    pub nt: usize,
    pub nx: usize,
    pub damping_steps: usize,
    pub scheme: Fd1dScheme,
    pub mode: FdRebatePayoffMode,
}

impl Default for FdBlackScholesRebateEngine {
    fn default() -> Self {
        Self {
            nt: 200,
            nx: 200,
            damping_steps: 2,
            scheme: Fd1dScheme::CrankNicolsonRannacher { rannacher_steps: 2 },
            mode: FdRebatePayoffMode::PayAtHit,
        }
    }
}

fn coalesce_dividends(raw: &[(f64, f64)], expiry: f64) -> Result<Vec<(f64, f64)>, PdeError> {
    let mut filtered = Vec::new();
    let tol = 1e-11 * expiry.max(1.0);
    for &(td, amt) in raw {
        if !td.is_finite() || !amt.is_finite() || amt < 0.0 {
            return Err(PdeError::InvalidParameters("invalid discrete dividend"));
        }
        if amt == 0.0 || td < -tol || td > expiry + tol {
            continue;
        }
        let t_clamped = td.clamp(0.0, expiry);
        filtered.push((t_clamped, amt));
    }
    filtered.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(filtered.len());
    for (t, amt) in filtered {
        if let Some(last) = merged.last_mut()
            && (last.0 - t).abs() <= tol
        {
            last.1 += amt;
            continue;
        }
        merged.push((t, amt));
    }
    Ok(merged)
}

#[allow(clippy::too_many_arguments)]
fn build_bs_mesher(
    nx: usize,
    spot: f64,
    strike: f64,
    expiry: f64,
    process: &FdBsProcessSpec,
    dividends: &[(f64, f64)],
    x_min_constraint: Option<f64>,
    x_max_constraint: Option<f64>,
    c_point: Option<(f64, f64)>,
) -> SinhGrid1D {
    let n_inter = (24.0 * expiry).max(2.0) as usize;
    let mut steps: Vec<(f64, f64)> = dividends.to_vec();
    for k in 1..=n_inter {
        steps.push((k as f64 * expiry / n_inter as f64, 0.0));
    }
    steps.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut last_t = 0.0;
    let mut fwd = spot;
    let mut mi = spot;
    let mut ma = spot;
    let floor_s = (spot * 1e-3).min(strike * 1e-3).max(1e-4);
    for (t_step, div_amt) in steps {
        let ratio = (process.discount_q(t_step) / process.discount_q(last_t))
            / (process.discount_r(t_step) / process.discount_r(last_t));
        fwd = (fwd * ratio).max(floor_s);
        mi = mi.min(fwd);
        ma = ma.max(fwd);
        if div_amt > 0.0 {
            fwd = (fwd - div_amt).max(floor_s);
            mi = mi.min(fwd);
            ma = ma.max(fwd);
        }
        last_t = t_step;
    }

    let sigma_sqrt_t = process.reference_vol(expiry) * expiry.max(1e-8).sqrt();
    let norm_inv_eps = inv_norm_cdf_f64(1.0 - 1e-4);
    let span = (sigma_sqrt_t * norm_inv_eps * 1.5).max(0.25);

    let x_min = x_min_constraint.unwrap_or_else(|| mi.ln() - span);
    let x_max = x_max_constraint.unwrap_or_else(|| ma.ln() + span);

    if let Some((focus_s, c_rel)) = c_point
        && focus_s > 0.0
    {
        let fx = focus_s.ln();
        if fx > x_min + 1e-8 && fx < x_max - 1e-8 {
            let c = (c_rel * (x_max - x_min)).max(1e-4);
            return SinhGrid1D::new(nx, x_min, x_max, fx, c);
        }
    }
    uniform_grid_1d(nx, x_min, x_max)
}

#[allow(clippy::too_many_arguments)]
fn fill_bs_operator_for_step(
    op: &mut TridiagOp1D<f64>,
    grid: &SinhGrid1D,
    s_nodes: &[f64],
    process: &FdBsProcessSpec,
    t_to: f64,
    t_from: f64,
    dirichlet_lo: bool,
    dirichlet_hi: bool,
) -> Result<(), PdeError> {
    let nx = s_nodes.len();
    let r = process.forward_rate_r(t_to, t_from);
    let q = process.forward_rate_q(t_to, t_from);
    let t_mid = 0.5 * (t_to + t_from);
    let base_v = process.forward_variance_rate(t_to, t_from);

    op.forcing.fill(0.0);
    if dirichlet_lo {
        op.lower[0] = 0.0;
        op.diag[0] = 0.0;
        op.upper[0] = 0.0;
    } else {
        let ds_lo = s_nodes[1] - s_nodes[0];
        let c0 = (r - q) * s_nodes[0] / ds_lo;
        op.lower[0] = 0.0;
        op.diag[0] = -c0 - r;
        op.upper[0] = c0;
    }

    for i in 1..nx - 1 {
        let v_i = if let Some(loc_fn) = &process.local_vol {
            let raw = loc_fn(t_mid, s_nodes[i]);
            if !raw.is_finite() || raw < 0.0 {
                if let Some(ov) = process.illegal_local_vol_overwrite
                    && ov >= 0.0
                {
                    ov * ov
                } else {
                    return Err(PdeError::InvalidParameters(
                        "illegal local volatility encountered on PDE mesh",
                    ));
                }
            } else {
                raw * raw
            }
        } else {
            base_v
        };
        let half_v = 0.5 * v_i;
        let mu = r - q - half_v;
        op.lower[i] = mu * grid.first_minus[i] + half_v * grid.second_minus[i];
        op.diag[i] = mu * grid.first_zero[i] + half_v * grid.second_zero[i] - r;
        op.upper[i] = mu * grid.first_plus[i] + half_v * grid.second_plus[i];
    }

    if dirichlet_hi {
        op.lower[nx - 1] = 0.0;
        op.diag[nx - 1] = 0.0;
        op.upper[nx - 1] = 0.0;
    } else {
        let ds_hi = s_nodes[nx - 1] - s_nodes[nx - 2];
        let cn = (r - q) * s_nodes[nx - 1] / ds_hi;
        op.lower[nx - 1] = -cn;
        op.diag[nx - 1] = cn - r;
        op.upper[nx - 1] = 0.0;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn step_1d_bs(
    u: &mut Vec<f64>,
    grid: &SinhGrid1D,
    s_nodes: &[f64],
    process: &FdBsProcessSpec,
    t_from: f64,
    t_to: f64,
    is_damp: bool,
    scheme: Fd1dScheme,
    bc_lo: Option<&dyn Fn(f64) -> f64>,
    bc_hi: Option<&dyn Fn(f64) -> f64>,
    op: &mut TridiagOp1D<f64>,
    lu: &mut [f64],
    rhs: &mut [f64],
    next_u: &mut Vec<f64>,
    c_scratch: &mut [f64],
    trbdf2: &TrBdf2Stepper,
) -> Result<(), PdeError> {
    let nx = u.len();
    let h = t_from - t_to;
    let dir_lo = bc_lo.is_some();
    let dir_hi = bc_hi.is_some();

    if is_damp {
        fill_bs_operator_for_step(op, grid, s_nodes, process, t_to, t_from, dir_lo, dir_hi)?;
        rhs.copy_from_slice(u);
        if let Some(blo) = bc_lo {
            rhs[0] = blo(t_to);
        }
        if let Some(bhi) = bc_hi {
            rhs[nx - 1] = bhi(t_to);
        }
        op.solve_implicit(rhs, h, false, next_u, c_scratch);
        if let Some(blo) = bc_lo {
            next_u[0] = blo(t_to);
        }
        if let Some(bhi) = bc_hi {
            next_u[nx - 1] = bhi(t_to);
        }
        std::mem::swap(u, next_u);
        return Ok(());
    }

    match scheme {
        Fd1dScheme::CrankNicolsonRannacher { .. } => {
            fill_bs_operator_for_step(op, grid, s_nodes, process, t_to, t_from, dir_lo, dir_hi)?;
            op.apply_into(u, lu);
            for i in 0..nx {
                rhs[i] = u[i] + 0.5 * h * lu[i];
            }
            if let Some(blo) = bc_lo {
                rhs[0] = blo(t_to);
            }
            if let Some(bhi) = bc_hi {
                rhs[nx - 1] = bhi(t_to);
            }
            op.solve_implicit(rhs, 0.5 * h, false, next_u, c_scratch);
            if let Some(blo) = bc_lo {
                next_u[0] = blo(t_to);
            }
            if let Some(bhi) = bc_hi {
                next_u[nx - 1] = bhi(t_to);
            }
            std::mem::swap(u, next_u);
        }
        Fd1dScheme::TrBdf2 => {
            let alpha = trbdf2.alpha;
            let t_mid = t_from - alpha * h;
            let blo_to = bc_lo.map(|blo| blo(t_to));
            let bhi_to = bc_hi.map(|bhi| bhi(t_to));
            let blo_mid = blo_to.map(|v_to| (1.0 - alpha) * u[0] + alpha * v_to);
            let bhi_mid = bhi_to.map(|v_to| (1.0 - alpha) * u[nx - 1] + alpha * v_to);
            // Stage 1: Trapezoidal on [t_mid, t_from]
            fill_bs_operator_for_step(op, grid, s_nodes, process, t_mid, t_from, dir_lo, dir_hi)?;
            op.apply_into(u, lu);
            for i in 0..nx {
                rhs[i] = u[i] + 0.5 * alpha * h * lu[i];
            }
            if let Some(v_lo) = blo_mid {
                rhs[0] = v_lo;
            }
            if let Some(v_hi) = bhi_mid {
                rhs[nx - 1] = v_hi;
            }
            op.solve_implicit(rhs, 0.5 * alpha * h, false, next_u, c_scratch);
            if let Some(v_lo) = blo_mid {
                next_u[0] = v_lo;
            }
            if let Some(v_hi) = bhi_mid {
                next_u[nx - 1] = v_hi;
            }

            // Stage 2: BDF2 on [t_to, t_mid]
            fill_bs_operator_for_step(op, grid, s_nodes, process, t_to, t_mid, dir_lo, dir_hi)?;
            let c1 = 1.0 / (alpha * (2.0 - alpha));
            let c2 = (1.0 - alpha) * (1.0 - alpha) / (alpha * (2.0 - alpha));
            let s2 = (1.0 - alpha) / (2.0 - alpha) * h;
            for i in 0..nx {
                rhs[i] = c1 * next_u[i] - c2 * u[i];
            }
            if let Some(v_lo) = blo_to {
                rhs[0] = v_lo;
            }
            if let Some(v_hi) = bhi_to {
                rhs[nx - 1] = v_hi;
            }
            op.solve_implicit(rhs, s2, false, u, c_scratch);
            if let Some(v_lo) = blo_to {
                u[0] = v_lo;
            }
            if let Some(v_hi) = bhi_to {
                u[nx - 1] = v_hi;
            }
        }
    }
    Ok(())
}

fn apply_dividend_1d(s_nodes: &[f64], u: &mut [f64], div_amount: f64) {
    let copy = u.to_vec();
    for (k, val) in u.iter_mut().enumerate() {
        let target_s = (s_nodes[k] - div_amount).max(s_nodes[0]);
        *val = linear_interp_clamped(s_nodes, &copy, target_s);
    }
}

fn is_exercise_active_at(
    exercise: &FdExerciseStyle,
    american_start: f64,
    t: f64,
    expiry: f64,
) -> bool {
    let tol = 1e-10 * expiry.max(1.0);
    match exercise {
        FdExerciseStyle::European => false,
        FdExerciseStyle::American => t + tol >= american_start && t <= expiry + tol,
        FdExerciseStyle::Bermudan(dates) => dates.iter().any(|&d| (d - t).abs() <= tol),
    }
}

fn plain_intrinsic(s: f64, strike: f64, option_type: OptionType) -> f64 {
    if option_type.is_call() {
        (s - strike).max(0.0)
    } else {
        (strike - s).max(0.0)
    }
}

fn extract_1d_valuation(
    grid: &SinhGrid1D,
    u: &[f64],
    prev_u: &[f64],
    last_dt: f64,
    spot: f64,
) -> FdValuation {
    extract_1d_valuation_with_floor(grid, u, prev_u, last_dt, spot, None)
}

fn extract_1d_valuation_with_floor(
    grid: &SinhGrid1D,
    u: &[f64],
    prev_u: &[f64],
    last_dt: f64,
    spot: f64,
    floor: Option<f64>,
) -> FdValuation {
    let x0 = spot.ln();
    let spline = MonotoneCubicSpline::new(&grid.nodes, u);
    let (mut price, dx, dxx) = spline.jet(x0);
    let prev_spline = MonotoneCubicSpline::new(&grid.nodes, prev_u);
    let mut prev_price = prev_spline.eval(x0);
    if let Some(ex0) = floor {
        price = price.max(ex0);
        prev_price = prev_price.max(ex0);
    }
    FdValuation {
        price,
        delta: dx / spot,
        gamma: (dxx - dx) / (spot * spot),
        theta: if last_dt > 0.0 {
            (prev_price - price) / last_dt
        } else {
            0.0
        },
    }
}

impl FdBlackScholesBarrierEngine {
    pub fn new(nt: usize, nx: usize, damping_steps: usize, scheme: Fd1dScheme) -> Self {
        Self {
            nt,
            nx,
            damping_steps,
            scheme,
        }
    }

    fn effective_damping(&self) -> usize {
        match self.scheme {
            Fd1dScheme::CrankNicolsonRannacher { rannacher_steps } => {
                self.damping_steps.max(rannacher_steps)
            }
            Fd1dScheme::TrBdf2 => self.damping_steps.max(1),
        }
    }

    /// Price the underlying dividend-adjusted vanilla option on the same 1D FDM framework.
    #[allow(clippy::too_many_arguments)]
    pub fn price_vanilla(
        &self,
        spot: f64,
        strike: f64,
        option_type: OptionType,
        expiry: f64,
        exercise: &FdExerciseStyle,
        american_exercise_start: f64,
        cash_dividends: &[(f64, f64)],
        process: &FdBsProcessSpec,
    ) -> Result<FdValuation, PdeError> {
        if ![spot, strike, expiry, american_exercise_start]
            .iter()
            .all(|v| v.is_finite())
            || spot <= 0.0
            || strike <= 0.0
            || expiry < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid vanilla FDM option inputs",
            ));
        }
        if self.nx < 15 || self.nt < 2 {
            return Err(PdeError::InvalidGrid);
        }
        if let FdExerciseStyle::Bermudan(dates) = exercise
            && dates.iter().any(|d| !d.is_finite() || *d < 0.0)
        {
            return Err(PdeError::InvalidParameters(
                "invalid Bermudan exercise dates",
            ));
        }
        let divs = coalesce_dividends(cash_dividends, expiry)?;
        if expiry == 0.0 {
            let ex_spot = divs
                .iter()
                .fold(spot, |acc, &(_, amt)| (acc - amt).max(0.0));
            let mut p = plain_intrinsic(ex_spot, strike, option_type);
            if is_exercise_active_at(exercise, american_exercise_start, 0.0, 0.0) {
                p = p.max(plain_intrinsic(spot, strike, option_type));
            }
            return Ok(FdValuation {
                price: p,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }

        let grid = build_bs_mesher(
            self.nx,
            spot,
            strike,
            expiry,
            process,
            &divs,
            None,
            None,
            Some((strike, 0.1)),
        );
        let s_nodes: Vec<f64> = grid.nodes.iter().map(|&x| x.exp()).collect();
        let (mut u, intrinsic) = build_log_spot_cell_averaged_payoff(
            &grid.nodes,
            &s_nodes,
            strike,
            option_type.is_call(),
            1,
        );

        let mut mandatory = process.curve_knots.clone();
        for &(td, _) in &divs {
            if td > 0.0 && td < expiry {
                mandatory.push(td);
            }
        }
        if matches!(exercise, FdExerciseStyle::American)
            && american_exercise_start > 0.0
            && american_exercise_start < expiry
        {
            mandatory.push(american_exercise_start);
        }
        if let FdExerciseStyle::Bermudan(ds) = exercise {
            mandatory.extend_from_slice(ds);
        }
        let steps = build_aligned_time_steps(expiry, self.nt, &mandatory, self.effective_damping());

        let time_tol = 1e-10 * expiry.max(1.0);
        // Apply maturity dividend jump if one occurs right at t = expiry.
        for &(td, amt) in &divs {
            if (td - expiry).abs() <= time_tol {
                apply_dividend_1d(&s_nodes, &mut u, amt);
                if is_exercise_active_at(exercise, american_exercise_start, expiry, expiry) {
                    for i in 0..s_nodes.len() {
                        u[i] = u[i].max(intrinsic[i]);
                    }
                }
            }
        }

        let nx = s_nodes.len();
        let mut op = TridiagOp1D::new(nx);
        let mut lu = vec![0.0; nx];
        let mut rhs = vec![0.0; nx];
        let mut next_u = vec![0.0; nx];
        let mut c_scratch = vec![0.0; nx];
        let trbdf2 = TrBdf2Stepper::default();
        let mut prev_u = u.clone();
        let mut last_dt = 0.0;

        for &(t_from, t_to, is_damp) in &steps {
            last_dt = t_from - t_to;
            prev_u.copy_from_slice(&u);
            step_1d_bs(
                &mut u,
                &grid,
                &s_nodes,
                process,
                t_from,
                t_to,
                is_damp,
                self.scheme,
                None,
                None,
                &mut op,
                &mut lu,
                &mut rhs,
                &mut next_u,
                &mut c_scratch,
                &trbdf2,
            )?;

            if is_exercise_active_at(exercise, american_exercise_start, t_to, expiry) {
                for i in 0..nx {
                    u[i] = u[i].max(intrinsic[i]);
                }
            }
            for &(td, amt) in &divs {
                if (td - t_to).abs() <= time_tol {
                    apply_dividend_1d(&s_nodes, &mut u, amt);
                    if is_exercise_active_at(exercise, american_exercise_start, t_to, expiry) {
                        for i in 0..nx {
                            u[i] = u[i].max(intrinsic[i]);
                        }
                    }
                }
            }
        }

        let ex_active_0 = is_exercise_active_at(exercise, american_exercise_start, 0.0, expiry);
        if last_dt > 0.0 {
            for &(td, amt) in &divs {
                if td <= time_tol {
                    apply_dividend_1d(&s_nodes, &mut prev_u, amt);
                    if ex_active_0 {
                        for i in 0..nx {
                            prev_u[i] = prev_u[i].max(intrinsic[i]);
                        }
                    }
                }
            }
        }

        let floor = ex_active_0.then(|| plain_intrinsic(spot, strike, option_type));
        Ok(extract_1d_valuation_with_floor(
            &grid, &u, &prev_u, last_dt, spot, floor,
        ))
    }

    /// Price a single-barrier (`UpIn`, `UpOut`, `DownIn`, `DownOut`) option, explicitly running
    /// `156c70ecb`'s two-pass [`FdmPointHistoryCondition`] algorithm for knock-in contracts.
    pub fn price_single(&self, spec: &FdBsSingleBarrierSpec) -> Result<FdValuation, PdeError> {
        if ![
            spec.spot,
            spec.strike,
            spec.barrier,
            spec.rebate,
            spec.expiry,
            spec.american_exercise_start,
        ]
        .iter()
        .all(|v| v.is_finite())
            || spec.spot <= 0.0
            || spec.strike <= 0.0
            || spec.barrier <= 0.0
            || spec.expiry < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid FdBsSingleBarrierSpec inputs",
            ));
        }
        if self.nx < 15 || self.nt < 2 {
            return Err(PdeError::InvalidGrid);
        }
        if let FdExerciseStyle::Bermudan(dates) = &spec.exercise
            && dates.iter().any(|d| !d.is_finite() || *d < 0.0)
        {
            return Err(PdeError::InvalidParameters(
                "invalid Bermudan exercise dates",
            ));
        }

        let is_down = matches!(
            spec.barrier_type,
            BarrierType::DownIn | BarrierType::DownOut
        );
        let is_knock_in = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
        let eps = 1e-12 * spec.barrier.max(1.0);
        let touched = if is_down {
            spec.spot <= spec.barrier + eps
        } else {
            spec.spot >= spec.barrier - eps
        };

        if touched {
            if is_knock_in {
                return self.price_vanilla(
                    spec.spot,
                    spec.strike,
                    spec.option_type,
                    spec.expiry,
                    &spec.exercise,
                    spec.american_exercise_start,
                    &spec.cash_dividends,
                    &spec.process,
                );
            }
            let r_val = match spec.rebate_timing {
                FdRebateTiming::RebateAtHit => spec.rebate,
                FdRebateTiming::RebateAtExpiry => {
                    spec.rebate * spec.process.discount_r(spec.expiry)
                }
            };
            return Ok(FdValuation {
                price: r_val,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }

        let divs = coalesce_dividends(&spec.cash_dividends, spec.expiry)?;
        if spec.expiry == 0.0 {
            let ex_spot = divs
                .iter()
                .fold(spec.spot, |acc, &(_, amt)| (acc - amt).max(0.0));
            let hit_by_div = if is_down {
                ex_spot <= spec.barrier + eps
            } else {
                ex_spot >= spec.barrier - eps
            };
            let mut p = if is_knock_in {
                if hit_by_div {
                    plain_intrinsic(ex_spot, spec.strike, spec.option_type)
                } else {
                    spec.rebate
                }
            } else if hit_by_div {
                spec.rebate
            } else {
                plain_intrinsic(ex_spot, spec.strike, spec.option_type)
            };
            if !is_knock_in
                && is_exercise_active_at(&spec.exercise, spec.american_exercise_start, 0.0, 0.0)
            {
                p = p.max(plain_intrinsic(spec.spot, spec.strike, spec.option_type));
            }
            return Ok(FdValuation {
                price: p,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }

        let (lo_bar, hi_bar) = if is_down {
            (Some(spec.barrier), None)
        } else {
            (None, Some(spec.barrier))
        };

        if is_knock_in {
            self.solve_two_pass_knock_in(
                spec.spot,
                spec.strike,
                lo_bar,
                hi_bar,
                spec.rebate,
                spec.rebate_timing,
                spec.option_type,
                spec.expiry,
                &spec.exercise,
                spec.american_exercise_start,
                &divs,
                &spec.process,
            )
        } else {
            self.solve_knock_out(
                spec.spot,
                spec.strike,
                lo_bar,
                hi_bar,
                spec.rebate,
                spec.rebate_timing,
                spec.option_type,
                spec.expiry,
                &spec.exercise,
                spec.american_exercise_start,
                &divs,
                &spec.process,
            )
        }
    }

    /// Price a double-barrier (`KnockOut` or `KnockIn`) option, including discrete cash dividends
    /// and two-pass [`FdmPointHistoryCondition`] knock-in evolution.
    pub fn price_double(&self, spec: &FdBsDoubleBarrierSpec) -> Result<FdValuation, PdeError> {
        if ![
            spec.spot,
            spec.strike,
            spec.barrier_lo,
            spec.barrier_hi,
            spec.rebate,
            spec.expiry,
            spec.american_exercise_start,
        ]
        .iter()
        .all(|v| v.is_finite())
            || spec.spot <= 0.0
            || spec.strike <= 0.0
            || spec.barrier_lo <= 0.0
            || spec.barrier_hi <= spec.barrier_lo
            || spec.expiry < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid FdBsDoubleBarrierSpec inputs",
            ));
        }
        if self.nx < 15 || self.nt < 2 {
            return Err(PdeError::InvalidGrid);
        }
        if let FdExerciseStyle::Bermudan(dates) = &spec.exercise
            && dates.iter().any(|d| !d.is_finite() || *d < 0.0)
        {
            return Err(PdeError::InvalidParameters(
                "invalid Bermudan exercise dates",
            ));
        }

        let eps_lo = 1e-12 * spec.barrier_lo.max(1.0);
        let eps_hi = 1e-12 * spec.barrier_hi.max(1.0);
        if spec.spot <= spec.barrier_lo + eps_lo || spec.spot >= spec.barrier_hi - eps_hi {
            if spec.barrier_type == FdDoubleBarrierType::KnockIn {
                return self.price_vanilla(
                    spec.spot,
                    spec.strike,
                    spec.option_type,
                    spec.expiry,
                    &spec.exercise,
                    spec.american_exercise_start,
                    &spec.cash_dividends,
                    &spec.process,
                );
            }
            let r_val = match spec.rebate_timing {
                FdRebateTiming::RebateAtHit => spec.rebate,
                FdRebateTiming::RebateAtExpiry => {
                    spec.rebate * spec.process.discount_r(spec.expiry)
                }
            };
            return Ok(FdValuation {
                price: r_val,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }

        let divs = coalesce_dividends(&spec.cash_dividends, spec.expiry)?;
        if spec.expiry == 0.0 {
            let ex_spot = divs
                .iter()
                .fold(spec.spot, |acc, &(_, amt)| (acc - amt).max(0.0));
            let hit = ex_spot <= spec.barrier_lo + eps_lo || ex_spot >= spec.barrier_hi - eps_hi;
            let mut p = match (spec.barrier_type, hit) {
                (FdDoubleBarrierType::KnockIn, true) | (FdDoubleBarrierType::KnockOut, false) => {
                    plain_intrinsic(ex_spot, spec.strike, spec.option_type)
                }
                (FdDoubleBarrierType::KnockIn, false) | (FdDoubleBarrierType::KnockOut, true) => {
                    spec.rebate
                }
            };
            if spec.barrier_type == FdDoubleBarrierType::KnockOut
                && is_exercise_active_at(&spec.exercise, spec.american_exercise_start, 0.0, 0.0)
            {
                p = p.max(plain_intrinsic(spec.spot, spec.strike, spec.option_type));
            }
            return Ok(FdValuation {
                price: p,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }

        match spec.barrier_type {
            FdDoubleBarrierType::KnockOut => self.solve_knock_out(
                spec.spot,
                spec.strike,
                Some(spec.barrier_lo),
                Some(spec.barrier_hi),
                spec.rebate,
                spec.rebate_timing,
                spec.option_type,
                spec.expiry,
                &spec.exercise,
                spec.american_exercise_start,
                &divs,
                &spec.process,
            ),
            FdDoubleBarrierType::KnockIn => self.solve_two_pass_knock_in(
                spec.spot,
                spec.strike,
                Some(spec.barrier_lo),
                Some(spec.barrier_hi),
                spec.rebate,
                spec.rebate_timing,
                spec.option_type,
                spec.expiry,
                &spec.exercise,
                spec.american_exercise_start,
                &divs,
                &spec.process,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_knock_out(
        &self,
        spot: f64,
        strike: f64,
        barrier_lo: Option<f64>,
        barrier_hi: Option<f64>,
        rebate: f64,
        rebate_timing: FdRebateTiming,
        option_type: OptionType,
        expiry: f64,
        exercise: &FdExerciseStyle,
        american_start: f64,
        divs: &[(f64, f64)],
        process: &FdBsProcessSpec,
    ) -> Result<FdValuation, PdeError> {
        let grid = build_bs_mesher(
            self.nx,
            spot,
            strike,
            expiry,
            process,
            divs,
            barrier_lo.map(f64::ln),
            barrier_hi.map(f64::ln),
            None,
        );
        let nx = grid.nodes.len();
        let s_nodes: Vec<f64> = grid.nodes.iter().map(|&x| x.exp()).collect();
        let (mut u, intrinsic) = build_log_spot_cell_averaged_payoff(
            &grid.nodes,
            &s_nodes,
            strike,
            option_type.is_call(),
            1,
        );

        let df_t = process.discount_r(expiry);
        let pure_rebate_at = |t: f64| -> f64 {
            match rebate_timing {
                FdRebateTiming::RebateAtHit => rebate,
                FdRebateTiming::RebateAtExpiry => {
                    rebate * (df_t / process.discount_r(t).max(1e-300))
                }
            }
        };
        let ko_boundary_at = |b_level: f64, t: f64| -> f64 {
            let reb_t = pure_rebate_at(t);
            if is_exercise_active_at(exercise, american_start, t, expiry) {
                reb_t.max(plain_intrinsic(b_level, strike, option_type))
            } else {
                reb_t
            }
        };
        let i_start = usize::from(barrier_lo.is_some());
        let i_end = nx - usize::from(barrier_hi.is_some());
        let apply_ko_div_jump = |t_ex: f64, t_bc: f64, amt: f64, state: &mut [f64]| {
            let reb_t = pure_rebate_at(t_bc);
            if barrier_lo.is_some() {
                state[0] = reb_t;
            }
            if barrier_hi.is_some() {
                state[nx - 1] = reb_t;
            }
            apply_dividend_1d(&s_nodes, state, amt);
            for (k, &sk) in s_nodes.iter().enumerate() {
                let s_ex = sk - amt;
                if barrier_lo.is_some_and(|blo| s_ex <= blo + 1e-12 * blo.max(1.0))
                    || barrier_hi.is_some_and(|bhi| s_ex >= bhi - 1e-12 * bhi.max(1.0))
                {
                    state[k] = reb_t;
                }
            }
            if is_exercise_active_at(exercise, american_start, t_ex, expiry) {
                for i in i_start..i_end {
                    state[i] = state[i].max(intrinsic[i]);
                }
            }
            if let Some(blo) = barrier_lo {
                state[0] = ko_boundary_at(blo, t_bc);
            }
            if let Some(bhi) = barrier_hi {
                state[nx - 1] = ko_boundary_at(bhi, t_bc);
            }
        };

        if let Some(blo) = barrier_lo {
            u[0] = ko_boundary_at(blo, expiry);
        }
        if let Some(bhi) = barrier_hi {
            u[nx - 1] = ko_boundary_at(bhi, expiry);
        }

        let mut mandatory = process.curve_knots.clone();
        for &(td, _) in divs {
            if td > 0.0 && td < expiry {
                mandatory.push(td);
            }
        }
        if matches!(exercise, FdExerciseStyle::American)
            && american_start > 0.0
            && american_start < expiry
        {
            mandatory.push(american_start);
        }
        if let FdExerciseStyle::Bermudan(ds) = exercise {
            mandatory.extend_from_slice(ds);
        }
        let steps = build_aligned_time_steps(expiry, self.nt, &mandatory, self.effective_damping());
        let time_tol = 1e-10 * expiry.max(1.0);

        for &(td, amt) in divs {
            if (td - expiry).abs() <= time_tol {
                apply_ko_div_jump(expiry, expiry, amt, &mut u);
            }
        }

        let bc_lo_closure = |t: f64| ko_boundary_at(barrier_lo.unwrap(), t);
        let bc_hi_closure = |t: f64| ko_boundary_at(barrier_hi.unwrap(), t);
        let bc_lo_ref: Option<&dyn Fn(f64) -> f64> =
            barrier_lo.map(|_| &bc_lo_closure as &dyn Fn(f64) -> f64);
        let bc_hi_ref: Option<&dyn Fn(f64) -> f64> =
            barrier_hi.map(|_| &bc_hi_closure as &dyn Fn(f64) -> f64);

        let mut op = TridiagOp1D::new(nx);
        let mut lu = vec![0.0; nx];
        let mut rhs = vec![0.0; nx];
        let mut next_u = vec![0.0; nx];
        let mut c_scratch = vec![0.0; nx];
        let trbdf2 = TrBdf2Stepper::default();
        let mut prev_u = u.clone();
        let mut last_dt = 0.0;

        for &(t_from, t_to, is_damp) in &steps {
            last_dt = t_from - t_to;
            prev_u.copy_from_slice(&u);
            step_1d_bs(
                &mut u,
                &grid,
                &s_nodes,
                process,
                t_from,
                t_to,
                is_damp,
                self.scheme,
                bc_lo_ref,
                bc_hi_ref,
                &mut op,
                &mut lu,
                &mut rhs,
                &mut next_u,
                &mut c_scratch,
                &trbdf2,
            )?;

            if is_exercise_active_at(exercise, american_start, t_to, expiry) {
                for i in i_start..i_end {
                    u[i] = u[i].max(intrinsic[i]);
                }
                if let Some(blo) = barrier_lo {
                    u[0] = ko_boundary_at(blo, t_to);
                }
                if let Some(bhi) = barrier_hi {
                    u[nx - 1] = ko_boundary_at(bhi, t_to);
                }
            }

            for &(td, amt) in divs {
                if (td - t_to).abs() <= time_tol {
                    apply_ko_div_jump(t_to, t_to, amt, &mut u);
                }
            }
        }

        if last_dt > 0.0 {
            for &(td, amt) in divs {
                if td <= time_tol {
                    apply_ko_div_jump(0.0, last_dt, amt, &mut prev_u);
                }
            }
        }

        let floor = is_exercise_active_at(exercise, american_start, 0.0, expiry)
            .then(|| plain_intrinsic(spot, strike, option_type));
        Ok(extract_1d_valuation_with_floor(
            &grid, &u, &prev_u, last_dt, spot, floor,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_two_pass_knock_in(
        &self,
        spot: f64,
        strike: f64,
        barrier_lo: Option<f64>,
        barrier_hi: Option<f64>,
        rebate: f64,
        _rebate_timing: FdRebateTiming,
        option_type: OptionType,
        expiry: f64,
        exercise: &FdExerciseStyle,
        american_start: f64,
        divs: &[(f64, f64)],
        process: &FdBsProcessSpec,
    ) -> Result<FdValuation, PdeError> {
        // Shared time steps across Pass 1 (active vanilla) and Pass 2 (inactive knock-in).
        let mut mandatory = process.curve_knots.clone();
        let ex_div_times: Vec<f64> = divs.iter().map(|&(td, _)| td).collect();
        for &td in &ex_div_times {
            if td > 0.0 && td < expiry {
                mandatory.push(td);
            }
        }
        if matches!(exercise, FdExerciseStyle::American)
            && american_start > 0.0
            && american_start < expiry
        {
            mandatory.push(american_start);
        }
        if let FdExerciseStyle::Bermudan(ds) = exercise {
            mandatory.extend_from_slice(ds);
        }
        let steps = build_aligned_time_steps(expiry, self.nt, &mandatory, self.effective_damping());
        let time_tol = 1e-10 * expiry.max(1.0);

        // Pass 1: Active dividend-adjusted vanilla option on widened mesher covering
        // both barriers and post-dividend shifted spots `barrier_lo - D`.
        let mut active_grid = build_bs_mesher(
            self.nx,
            spot,
            strike,
            expiry,
            process,
            divs,
            None,
            None,
            Some((strike, 0.1)),
        );
        let x_min_0 = active_grid.nodes[0];
        let x_max_0 = active_grid.nodes[active_grid.nodes.len() - 1];
        let margin = 0.1 * (x_max_0 - x_min_0);
        let mut lowest_needed = x_min_0 + margin;
        if let Some(blo) = barrier_lo {
            lowest_needed = lowest_needed.min(blo.ln());
            for &(_, amt) in divs {
                let post = (blo - amt).max(blo * 1e-3).max(1e-4);
                lowest_needed = lowest_needed.min(post.ln());
            }
        }
        let mut highest_needed = x_max_0 - margin;
        if let Some(bhi) = barrier_hi {
            highest_needed = highest_needed.max(bhi.ln());
        }
        if lowest_needed < x_min_0 + margin || highest_needed > x_max_0 - margin {
            active_grid = build_bs_mesher(
                self.nx,
                spot,
                strike,
                expiry,
                process,
                divs,
                Some(x_min_0.min(lowest_needed - margin)),
                Some(x_max_0.max(highest_needed + margin)),
                Some((strike, 0.1)),
            );
        }

        let nx_act = active_grid.nodes.len();
        let active_spots: Vec<f64> = active_grid.nodes.iter().map(|&x| x.exp()).collect();
        let (mut u_act, intrinsic_act) = build_log_spot_cell_averaged_payoff(
            &active_grid.nodes,
            &active_spots,
            strike,
            option_type.is_call(),
            1,
        );

        let mut ex_lo_hist = barrier_lo
            .map(|b| {
                FdmPointHistoryCondition::new(
                    active_grid.nodes.clone(),
                    b.ln(),
                    ex_div_times.clone(),
                )
            })
            .transpose()?;
        let mut cum_lo_hist = barrier_lo
            .map(|b| FdmPointHistoryCondition::new(active_grid.nodes.clone(), b.ln(), Vec::new()))
            .transpose()?;
        let mut ex_hi_hist = barrier_hi
            .map(|b| FdmPointHistoryCondition::new(active_grid.nodes.clone(), b.ln(), Vec::new()))
            .transpose()?;
        let mut cum_hi_hist = barrier_hi
            .map(|b| FdmPointHistoryCondition::new(active_grid.nodes.clone(), b.ln(), Vec::new()))
            .transpose()?;

        let record_active = |t: f64,
                             state: &mut [f64],
                             ex_lo: &mut Option<FdmPointHistoryCondition>,
                             cum_lo: &mut Option<FdmPointHistoryCondition>,
                             ex_hi: &mut Option<FdmPointHistoryCondition>,
                             cum_hi: &mut Option<FdmPointHistoryCondition>|
         -> Result<(), PdeError> {
            if is_exercise_active_at(exercise, american_start, t, expiry) {
                for i in 0..nx_act {
                    state[i] = state[i].max(intrinsic_act[i]);
                }
            }
            if let Some(h) = ex_lo {
                h.apply_to(state, t)?;
            }
            if let Some(h) = ex_hi {
                h.apply_to(state, t)?;
            }
            for &(td, amt) in divs {
                if (td - t).abs() <= time_tol {
                    apply_dividend_1d(&active_spots, state, amt);
                    if is_exercise_active_at(exercise, american_start, t, expiry) {
                        for i in 0..nx_act {
                            state[i] = state[i].max(intrinsic_act[i]);
                        }
                    }
                }
            }
            if let Some(h) = cum_lo {
                h.apply_to(state, t)?;
            }
            if let Some(h) = cum_hi {
                h.apply_to(state, t)?;
            }
            Ok(())
        };

        record_active(
            expiry,
            &mut u_act,
            &mut ex_lo_hist,
            &mut cum_lo_hist,
            &mut ex_hi_hist,
            &mut cum_hi_hist,
        )?;

        let mut op_act = TridiagOp1D::new(nx_act);
        let mut lu_act = vec![0.0; nx_act];
        let mut rhs_act = vec![0.0; nx_act];
        let mut next_act = vec![0.0; nx_act];
        let mut c_act = vec![0.0; nx_act];
        let trbdf2 = TrBdf2Stepper::default();

        let mut prev_u_act = u_act.clone();
        for &(t_from, t_to, is_damp) in &steps {
            prev_u_act.copy_from_slice(&u_act);
            step_1d_bs(
                &mut u_act,
                &active_grid,
                &active_spots,
                process,
                t_from,
                t_to,
                is_damp,
                self.scheme,
                None,
                None,
                &mut op_act,
                &mut lu_act,
                &mut rhs_act,
                &mut next_act,
                &mut c_act,
                &trbdf2,
            )?;
            record_active(
                t_to,
                &mut u_act,
                &mut ex_lo_hist,
                &mut cum_lo_hist,
                &mut ex_hi_hist,
                &mut cum_hi_hist,
            )?;
        }

        // Pass 2: Inactive (not-yet-knocked-in) option on mesher bounded by the barrier(s).
        // Interior terminal payoff is `rebate` (paid at expiry if never knocked in), and on the
        // barrier node(s) equals the active option's value (`FdmKnockInBarrierCondition`).
        let inactive_grid = build_bs_mesher(
            self.nx,
            spot,
            strike,
            expiry,
            process,
            divs,
            barrier_lo.map(f64::ln),
            barrier_hi.map(f64::ln),
            None,
        );
        let nx_in = inactive_grid.nodes.len();
        let inactive_spots: Vec<f64> = inactive_grid.nodes.iter().map(|&x| x.exp()).collect();
        let mut u_in = vec![rebate; nx_in];
        if let Some(blo) = barrier_lo {
            u_in[0] = plain_intrinsic(blo, strike, option_type);
        }
        if let Some(bhi) = barrier_hi {
            u_in[nx_in - 1] = plain_intrinsic(bhi, strike, option_type);
        }

        let apply_knock_in_condition = |t: f64, state: &mut [f64]| -> Result<(), PdeError> {
            for &(td, amt) in divs {
                if (td - t).abs() <= time_tol {
                    apply_dividend_1d(&inactive_spots, state, amt);
                    if let (Some(blo), Some(ex_lo)) = (barrier_lo, &ex_lo_hist) {
                        let active_slice = ex_lo.solution_at(td)?;
                        for i in 0..nx_in {
                            let ex_spot = inactive_spots[i] - amt;
                            if ex_spot < blo {
                                let target = ex_spot.max(active_spots[0]);
                                state[i] =
                                    linear_interp_clamped(&active_spots, active_slice, target);
                            }
                        }
                    }
                    if let Some(cum_lo) = &cum_lo_hist {
                        state[0] = cum_lo.value_at(td)?;
                    }
                    if let Some(cum_hi) = &cum_hi_hist {
                        state[nx_in - 1] = cum_hi.value_at(td)?;
                    }
                }
            }
            Ok(())
        };

        apply_knock_in_condition(expiry, &mut u_in)?;

        let bc_lo_fn = |t: f64| {
            ex_lo_hist
                .as_ref()
                .and_then(|h| h.value_at(t).ok())
                .unwrap_or(0.0)
        };
        let bc_hi_fn = |t: f64| {
            ex_hi_hist
                .as_ref()
                .and_then(|h| h.value_at(t).ok())
                .unwrap_or(0.0)
        };
        let bc_lo_ref: Option<&dyn Fn(f64) -> f64> =
            barrier_lo.map(|_| &bc_lo_fn as &dyn Fn(f64) -> f64);
        let bc_hi_ref: Option<&dyn Fn(f64) -> f64> =
            barrier_hi.map(|_| &bc_hi_fn as &dyn Fn(f64) -> f64);

        let mut op_in = TridiagOp1D::new(nx_in);
        let mut lu_in = vec![0.0; nx_in];
        let mut rhs_in = vec![0.0; nx_in];
        let mut next_in = vec![0.0; nx_in];
        let mut c_in = vec![0.0; nx_in];
        let mut prev_in = u_in.clone();
        let mut last_dt = 0.0;

        for &(t_from, t_to, is_damp) in &steps {
            last_dt = t_from - t_to;
            prev_in.copy_from_slice(&u_in);
            step_1d_bs(
                &mut u_in,
                &inactive_grid,
                &inactive_spots,
                process,
                t_from,
                t_to,
                is_damp,
                self.scheme,
                bc_lo_ref,
                bc_hi_ref,
                &mut op_in,
                &mut lu_in,
                &mut rhs_in,
                &mut next_in,
                &mut c_in,
                &trbdf2,
            )?;
            apply_knock_in_condition(t_to, &mut u_in)?;
        }

        if last_dt > 0.0 {
            let ex_active_0 = is_exercise_active_at(exercise, american_start, 0.0, expiry);
            if ex_active_0 && divs.iter().any(|&(td, _)| td <= time_tol) {
                for i in 0..nx_act {
                    prev_u_act[i] = prev_u_act[i].max(intrinsic_act[i]);
                }
            }
            for &(td, amt) in divs {
                if td <= time_tol {
                    apply_dividend_1d(&inactive_spots, &mut prev_in, amt);
                    if let Some(blo) = barrier_lo {
                        for i in 0..nx_in {
                            let ex_spot = inactive_spots[i] - amt;
                            if ex_spot < blo {
                                let target = ex_spot.max(active_spots[0]);
                                prev_in[i] =
                                    linear_interp_clamped(&active_spots, &prev_u_act, target);
                            }
                        }
                    }
                    let mut prev_u_act_cum = prev_u_act.clone();
                    apply_dividend_1d(&active_spots, &mut prev_u_act_cum, amt);
                    if ex_active_0 {
                        for i in 0..nx_act {
                            prev_u_act_cum[i] = prev_u_act_cum[i].max(intrinsic_act[i]);
                        }
                    }
                    let spline_cum = MonotoneCubicSpline::new(&active_grid.nodes, &prev_u_act_cum);
                    if let Some(blo) = barrier_lo {
                        prev_in[0] = spline_cum.eval(blo.ln());
                    }
                    if let Some(bhi) = barrier_hi {
                        prev_in[nx_in - 1] = spline_cum.eval(bhi.ln());
                    }
                    prev_u_act = prev_u_act_cum;
                }
            }
        }

        Ok(extract_1d_valuation(
            &inactive_grid,
            &u_in,
            &prev_in,
            last_dt,
            spot,
        ))
    }
}

impl FdBlackScholesRebateEngine {
    pub fn new(
        nt: usize,
        nx: usize,
        damping_steps: usize,
        scheme: Fd1dScheme,
        mode: FdRebatePayoffMode,
    ) -> Self {
        Self {
            nt,
            nx,
            damping_steps,
            scheme,
            mode,
        }
    }

    /// Price a single-barrier cash rebate claim (`PayAtHit`, `PayAtExpiryIfNoHit`, or `QuantLibParityHelper`).
    pub fn price_single(&self, spec: &FdBsSingleBarrierSpec) -> Result<FdValuation, PdeError> {
        let is_down = matches!(
            spec.barrier_type,
            BarrierType::DownIn | BarrierType::DownOut
        );
        let (lo_bar, hi_bar) = if is_down {
            (Some(spec.barrier), None)
        } else {
            (None, Some(spec.barrier))
        };
        self.solve_rebate(
            spec.spot,
            spec.strike,
            lo_bar,
            hi_bar,
            spec.rebate,
            spec.rebate_timing,
            spec.expiry,
            &spec.cash_dividends,
            &spec.process,
        )
    }

    /// Price a double-barrier cash rebate claim (`PayAtHit`, `PayAtExpiryIfNoHit`, or `QuantLibParityHelper`).
    pub fn price_double(&self, spec: &FdBsDoubleBarrierSpec) -> Result<FdValuation, PdeError> {
        if spec.barrier_lo <= 0.0 || spec.barrier_hi <= spec.barrier_lo {
            return Err(PdeError::InvalidParameters(
                "invalid double barrier bounds in FdBlackScholesRebateEngine",
            ));
        }
        self.solve_rebate(
            spec.spot,
            spec.strike,
            Some(spec.barrier_lo),
            Some(spec.barrier_hi),
            spec.rebate,
            spec.rebate_timing,
            spec.expiry,
            &spec.cash_dividends,
            &spec.process,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_rebate(
        &self,
        spot: f64,
        strike: f64,
        barrier_lo: Option<f64>,
        barrier_hi: Option<f64>,
        rebate: f64,
        rebate_timing: FdRebateTiming,
        expiry: f64,
        cash_dividends: &[(f64, f64)],
        process: &FdBsProcessSpec,
    ) -> Result<FdValuation, PdeError> {
        if ![spot, strike, rebate, expiry].iter().all(|v| v.is_finite())
            || spot <= 0.0
            || strike <= 0.0
            || expiry < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid FdBlackScholesRebateEngine inputs",
            ));
        }
        if self.nx < 15 || self.nt < 2 {
            return Err(PdeError::InvalidGrid);
        }

        let df_t = process.discount_r(expiry);
        let hit_val_at = |t: f64| match self.mode {
            FdRebatePayoffMode::PayAtHit | FdRebatePayoffMode::QuantLibParityHelper => {
                match rebate_timing {
                    FdRebateTiming::RebateAtHit => rebate,
                    FdRebateTiming::RebateAtExpiry => {
                        rebate * (df_t / process.discount_r(t).max(1e-300))
                    }
                }
            }
            FdRebatePayoffMode::PayAtExpiryIfNoHit => 0.0,
        };
        let survival_payoff = match self.mode {
            FdRebatePayoffMode::PayAtHit => 0.0,
            FdRebatePayoffMode::PayAtExpiryIfNoHit | FdRebatePayoffMode::QuantLibParityHelper => {
                rebate
            }
        };

        let touched_lo = barrier_lo.is_some_and(|b| spot <= b + 1e-12 * b.max(1.0));
        let touched_hi = barrier_hi.is_some_and(|b| spot >= b - 1e-12 * b.max(1.0));
        if touched_lo || touched_hi {
            return Ok(FdValuation {
                price: hit_val_at(0.0),
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }
        let divs = coalesce_dividends(cash_dividends, expiry)?;
        if expiry == 0.0 {
            let ex_spot = divs
                .iter()
                .fold(spot, |acc, &(_, amt)| (acc - amt).max(0.0));
            let ex_touched_lo = barrier_lo.is_some_and(|b| ex_spot <= b + 1e-12 * b.max(1.0));
            let ex_touched_hi = barrier_hi.is_some_and(|b| ex_spot >= b - 1e-12 * b.max(1.0));
            let price = if ex_touched_lo || ex_touched_hi {
                hit_val_at(0.0)
            } else {
                survival_payoff
            };
            return Ok(FdValuation {
                price,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }
        let grid = build_bs_mesher(
            self.nx,
            spot,
            strike,
            expiry,
            process,
            &divs,
            barrier_lo.map(f64::ln),
            barrier_hi.map(f64::ln),
            None,
        );
        let nx = grid.nodes.len();
        let s_nodes: Vec<f64> = grid.nodes.iter().map(|&x| x.exp()).collect();
        let mut u = vec![survival_payoff; nx];
        if barrier_lo.is_some() {
            u[0] = hit_val_at(expiry);
        }
        if barrier_hi.is_some() {
            u[nx - 1] = hit_val_at(expiry);
        }

        let mut mandatory = process.curve_knots.clone();
        for &(td, _) in &divs {
            if td > 0.0 && td < expiry {
                mandatory.push(td);
            }
        }
        let damp = match self.scheme {
            Fd1dScheme::CrankNicolsonRannacher { rannacher_steps } => {
                self.damping_steps.max(rannacher_steps)
            }
            Fd1dScheme::TrBdf2 => self.damping_steps.max(1),
        };
        let steps = build_aligned_time_steps(expiry, self.nt, &mandatory, damp);
        let time_tol = 1e-10 * expiry.max(1.0);

        for &(td, amt) in &divs {
            if (td - expiry).abs() <= time_tol {
                apply_dividend_1d(&s_nodes, &mut u, amt);
                if barrier_lo.is_some() {
                    u[0] = hit_val_at(expiry);
                }
                if barrier_hi.is_some() {
                    u[nx - 1] = hit_val_at(expiry);
                }
            }
        }

        let bc_lo_ref: Option<&dyn Fn(f64) -> f64> =
            barrier_lo.map(|_| &hit_val_at as &dyn Fn(f64) -> f64);
        let bc_hi_ref: Option<&dyn Fn(f64) -> f64> =
            barrier_hi.map(|_| &hit_val_at as &dyn Fn(f64) -> f64);

        let mut op = TridiagOp1D::new(nx);
        let mut lu = vec![0.0; nx];
        let mut rhs = vec![0.0; nx];
        let mut next_u = vec![0.0; nx];
        let mut c_scratch = vec![0.0; nx];
        let trbdf2 = TrBdf2Stepper::default();
        let mut prev_u = u.clone();
        let mut last_dt = 0.0;

        for &(t_from, t_to, is_damp) in &steps {
            last_dt = t_from - t_to;
            prev_u.copy_from_slice(&u);
            step_1d_bs(
                &mut u,
                &grid,
                &s_nodes,
                process,
                t_from,
                t_to,
                is_damp,
                self.scheme,
                bc_lo_ref,
                bc_hi_ref,
                &mut op,
                &mut lu,
                &mut rhs,
                &mut next_u,
                &mut c_scratch,
                &trbdf2,
            )?;
            for &(td, amt) in &divs {
                if (td - t_to).abs() <= time_tol {
                    apply_dividend_1d(&s_nodes, &mut u, amt);
                    if barrier_lo.is_some() {
                        u[0] = hit_val_at(t_to);
                    }
                    if barrier_hi.is_some() {
                        u[nx - 1] = hit_val_at(t_to);
                    }
                }
            }
        }

        if last_dt > 0.0 {
            for &(td, amt) in &divs {
                if td <= time_tol {
                    apply_dividend_1d(&s_nodes, &mut prev_u, amt);
                    if barrier_lo.is_some() {
                        prev_u[0] = hit_val_at(last_dt);
                    }
                    if barrier_hi.is_some() {
                        prev_u[nx - 1] = hit_val_at(last_dt);
                    }
                }
            }
        }

        Ok(extract_1d_valuation(&grid, &u, &prev_u, last_dt, spot))
    }
}

// -----------------------------------------------------------------------------
// 2. 2D Heston Barrier, Double-Barrier & Rebate Engines
//    (FdHestonBarrierEngine, FdHestonDoubleBarrierEngine, FdHestonRebateEngine)
// -----------------------------------------------------------------------------

/// Heston / Bates-zero-jump model + optional SLV leverage specification for 2D barrier PDE engines.
#[derive(Clone)]
pub struct FdHestonModelSpec {
    pub heston: HestonParams<f64>,
    pub rate: f64,
    pub div: f64,
    /// Optional local-volatility leverage function $L(t, S)$ (`None` means $L \equiv 1$).
    pub leverage: Option<LocalSurfaceFn>,
    /// Stochastic-volatility mixing factor $\xi_{\text{mix}}$ scaling $\sigma_v$ (default `1.0`).
    pub mixing_factor: f64,
}

impl std::fmt::Debug for FdHestonModelSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdHestonModelSpec")
            .field("heston", &self.heston)
            .field("rate", &self.rate)
            .field("div", &self.div)
            .field("has_leverage", &self.leverage.is_some())
            .field("mixing_factor", &self.mixing_factor)
            .finish()
    }
}

impl FdHestonModelSpec {
    pub fn new(heston: HestonParams<f64>, rate: f64, div: f64) -> Self {
        Self {
            heston,
            rate,
            div,
            leverage: None,
            mixing_factor: 1.0,
        }
    }

    /// Construct from [`BatesParams`] when jump intensity `lambda == 0.0`.
    pub fn from_bates_zero_jump(
        bates: &BatesParams<f64>,
        rate: f64,
        div: f64,
    ) -> Result<Self, PdeError> {
        if !bates.lambda.is_finite() || bates.lambda.abs() > 1e-14 {
            return Err(PdeError::InvalidParameters(
                "FdHestonModelSpec::from_bates_zero_jump requires zero jump intensity lambda == 0",
            ));
        }
        Ok(Self::new(bates.heston, rate, div))
    }

    pub fn with_leverage(mut self, leverage: LocalSurfaceFn, mixing_factor: f64) -> Self {
        self.leverage = Some(leverage);
        self.mixing_factor = mixing_factor;
        self
    }

    fn validate(&self) -> Result<(), PdeError> {
        let p = &self.heston;
        if ![
            p.v0,
            p.kappa,
            p.theta,
            p.sigma_v,
            p.rho,
            self.rate,
            self.div,
            self.mixing_factor,
        ]
        .iter()
        .all(|v| v.is_finite())
            || p.v0 < 0.0
            || p.kappa < 0.0
            || p.theta < 0.0
            || p.sigma_v < 0.0
            || p.rho.abs() > 1.0
            || self.mixing_factor < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid Heston barrier model parameters",
            ));
        }
        Ok(())
    }
}

/// Single-barrier specification for [`FdHestonBarrierEngine`] and [`FdHestonRebateEngine`].
#[derive(Clone, Debug)]
pub struct FdHestonSingleBarrierSpec {
    pub spot: f64,
    pub strike: f64,
    pub barrier: f64,
    pub rebate: f64,
    pub rebate_timing: FdRebateTiming,
    pub option_type: OptionType,
    pub barrier_type: BarrierType,
    pub expiry: f64,
    pub cash_dividends: Vec<(f64, f64)>,
    pub model: FdHestonModelSpec,
}

/// Double-barrier specification for [`FdHestonDoubleBarrierEngine`] and [`FdHestonRebateEngine`].
#[derive(Clone, Debug)]
pub struct FdHestonDoubleBarrierSpec {
    pub spot: f64,
    pub strike: f64,
    pub barrier_lo: f64,
    pub barrier_hi: f64,
    pub rebate: f64,
    pub rebate_timing: FdRebateTiming,
    pub option_type: OptionType,
    pub barrier_type: FdDoubleBarrierType,
    pub expiry: f64,
    pub cash_dividends: Vec<(f64, f64)>,
    pub model: FdHestonModelSpec,
}

/// 2D Hundsdorfer–Verwer ADI Heston Single-Barrier Engine (`FdHestonBarrierEngine`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdHestonBarrierEngine {
    pub nt: usize,
    pub nx: usize,
    pub nv: usize,
    pub damping_steps: usize,
    pub scheme: AdiScheme,
}

impl Default for FdHestonBarrierEngine {
    fn default() -> Self {
        Self {
            nt: 100,
            nx: 200,
            nv: 41,
            damping_steps: 2,
            scheme: AdiScheme::HundsdorferVerwer,
        }
    }
}

/// 2D Hundsdorfer–Verwer ADI Heston Double-Barrier Engine (`FdHestonDoubleBarrierEngine`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdHestonDoubleBarrierEngine {
    pub nt: usize,
    pub nx: usize,
    pub nv: usize,
    pub damping_steps: usize,
    pub scheme: AdiScheme,
}

impl Default for FdHestonDoubleBarrierEngine {
    fn default() -> Self {
        Self {
            nt: 100,
            nx: 151,
            nv: 31,
            damping_steps: 2,
            scheme: AdiScheme::HundsdorferVerwer,
        }
    }
}

/// 2D Hundsdorfer–Verwer ADI Heston Barrier Rebate Engine (`FdHestonRebateEngine`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FdHestonRebateEngine {
    pub nt: usize,
    pub nx: usize,
    pub nv: usize,
    pub damping_steps: usize,
    pub scheme: AdiScheme,
    pub mode: FdRebatePayoffMode,
}

impl Default for FdHestonRebateEngine {
    fn default() -> Self {
        Self {
            nt: 100,
            nx: 101,
            nv: 25,
            damping_steps: 2,
            scheme: AdiScheme::HundsdorferVerwer,
            mode: FdRebatePayoffMode::PayAtHit,
        }
    }
}

enum HestonTerminalPayoff {
    Vanilla { strike: f64, is_call: bool },
    Constant(f64),
}

#[allow(clippy::too_many_arguments)]
fn solve_heston_2d_core(
    spot: f64,
    strike_ref: f64,
    barrier_lo: Option<f64>,
    barrier_hi: Option<f64>,
    bc_lo_fn: Option<&dyn Fn(f64) -> f64>,
    bc_hi_fn: Option<&dyn Fn(f64) -> f64>,
    terminal: HestonTerminalPayoff,
    expiry: f64,
    divs: &[(f64, f64)],
    model: &FdHestonModelSpec,
    nt: usize,
    nx_req: usize,
    nv_req: usize,
    damping_steps: usize,
    scheme: AdiScheme,
) -> Result<FdValuation, PdeError> {
    if nx_req < 11 || nv_req < 3 || nt < 2 {
        return Err(PdeError::InvalidGrid);
    }
    model.validate()?;

    let p = &model.heston;
    let mixed_sigma_v = p.sigma_v * model.mixing_factor;

    // Variance mesher (`FdmHestonLocalVolatilityVarianceMesher` style).
    let v_ref = p.v0.max(p.theta).max(1e-4);
    let v_upper: f64 = if mixed_sigma_v > 1e-5 && p.kappa > 1e-6 && p.theta > 1e-6 {
        if let Ok(rnd) = SquareRootCirRnd::new(p.v0.max(1e-6), p.kappa, p.theta, mixed_sigma_v) {
            (rnd.invcdf(1.0 - 1e-4, expiry.max(1e-3)) * 1.2)
                .max(v_ref * 4.0)
                .max(0.25)
        } else {
            (v_ref * 6.0).max(0.4)
        }
    } else {
        (v_ref * 2.5).max(0.08)
    };
    let vg = if nv_req <= 5 || mixed_sigma_v <= 1e-5 {
        let lo_v = if mixed_sigma_v <= 1e-5 {
            (p.v0.min(p.theta) * 0.5).max(0.0)
        } else {
            0.0
        };
        let hi_v = if mixed_sigma_v <= 1e-5 {
            (p.v0.max(p.theta) * 1.5).max(lo_v + 1e-4)
        } else {
            v_upper
        };
        uniform_grid_1d(nv_req, lo_v, hi_v)
    } else {
        SinhGrid1D::new(
            nv_req,
            0.0,
            v_upper,
            p.v0.clamp(1e-4, v_upper - 1e-4),
            (0.1 * v_upper).max(0.01),
        )
    };
    let nv = vg.nodes.len();

    let vol_est = {
        let l0 = model
            .leverage
            .as_ref()
            .map_or(1.0, |f| f(0.0, spot).max(0.01));
        (v_ref.sqrt() * l0).max(0.05)
    };
    let bs_helper = FdBsProcessSpec::flat(model.rate, model.div, vol_est)?;
    let c_point = if barrier_lo.is_none() && barrier_hi.is_none() {
        Some((strike_ref, 0.1))
    } else {
        None
    };
    let xg = build_bs_mesher(
        nx_req,
        spot,
        strike_ref,
        expiry,
        &bs_helper,
        divs,
        barrier_lo.map(f64::ln),
        barrier_hi.map(f64::ln),
        c_point,
    );
    let nx = xg.nodes.len();
    let s_nodes: Vec<f64> = xg.nodes.iter().map(|&x| x.exp()).collect();

    let mut u = match terminal {
        HestonTerminalPayoff::Vanilla { strike, is_call } => {
            build_log_spot_cell_averaged_payoff(&xg.nodes, &s_nodes, strike, is_call, nv).0
        }
        HestonTerminalPayoff::Constant(c) => vec![c; nx * nv],
    };
    if let Some(blo) = bc_lo_fn {
        u[0..nv].fill(blo(expiry));
    }
    if let Some(bhi) = bc_hi_fn {
        u[(nx - 1) * nv..nx * nv].fill(bhi(expiry));
    }

    let mut mandatory = Vec::new();
    for &(td, _) in divs {
        if td > 0.0 && td < expiry {
            mandatory.push(td);
        }
    }
    let steps = build_aligned_time_steps(expiry, nt, &mandatory, damping_steps);
    let time_tol = 1e-10 * expiry.max(1.0);

    let apply_div_2d = |t_div: f64, t_bc: f64, state: &mut [f64]| {
        for &(td, amt) in divs {
            if (td - t_div).abs() <= time_tol {
                let mut col = vec![0.0; nx];
                let mut out_col = vec![0.0; nx];
                for j in 0..nv {
                    for i in 0..nx {
                        col[i] = state[i * nv + j];
                    }
                    for i in 0..nx {
                        let target = (s_nodes[i] - amt).max(s_nodes[0]);
                        out_col[i] = linear_interp_clamped(&s_nodes, &col, target);
                    }
                    for i in 0..nx {
                        state[i * nv + j] = out_col[i];
                    }
                }
                if let Some(blo) = bc_lo_fn {
                    state[0..nv].fill(blo(t_bc));
                }
                if let Some(bhi) = bc_hi_fn {
                    state[(nx - 1) * nv..nx * nv].fill(bhi(t_bc));
                }
            }
        }
    };

    apply_div_2d(expiry, expiry, &mut u);

    // Precompute constant 1D variance operator (`direction == 1`).
    let half_r = 0.5 * model.rate;
    let half_sv2 = 0.5 * mixed_sigma_v * mixed_sigma_v;
    let mut op_v = TridiagOp1D::new(nv);
    {
        let dv0 = vg.nodes[1] - vg.nodes[0];
        let mu0 = p.kappa * (p.theta - vg.nodes[0]);
        op_v.lower[0] = 0.0;
        if mu0 >= 0.0 {
            op_v.diag[0] = -mu0 / dv0 - half_r;
            op_v.upper[0] = mu0 / dv0;
        } else {
            op_v.diag[0] = -half_r;
            op_v.upper[0] = 0.0;
        }
        for j in 1..nv - 1 {
            let v = vg.nodes[j];
            let mu = p.kappa * (p.theta - v);
            let diff = half_sv2 * v;
            op_v.lower[j] = mu * vg.first_minus[j] + diff * vg.second_minus[j];
            op_v.diag[j] = mu * vg.first_zero[j] + diff * vg.second_zero[j] - half_r;
            op_v.upper[j] = mu * vg.first_plus[j] + diff * vg.second_plus[j];
        }
        let dvn = vg.nodes[nv - 1] - vg.nodes[nv - 2];
        let mun = p.kappa * (p.theta - vg.nodes[nv - 1]);
        op_v.upper[nv - 1] = 0.0;
        if mun <= 0.0 {
            op_v.lower[nv - 1] = -mun / dvn;
            op_v.diag[nv - 1] = mun / dvn - half_r;
        } else {
            op_v.lower[nv - 1] = 0.0;
            op_v.diag[nv - 1] = -half_r;
        }
    }

    let dir_lo = bc_lo_fn.is_some();
    let dir_hi = bc_hi_fn.is_some();
    let ds_lo = s_nodes[1] - s_nodes[0];
    let ds_hi = s_nodes[nx - 1] - s_nodes[nx - 2];
    let rho_sv = p.rho * mixed_sigma_v;

    let mut lev_slice = vec![1.0; nx];
    let mut ops_x: Vec<TridiagOp1D<f64>> = (0..nv).map(|_| TridiagOp1D::new(nx)).collect();
    let mut col_rhs = vec![0.0; nx];
    let mut col_sol = vec![0.0; nx];
    let mut c_scratch_x = vec![0.0; nx];
    let mut c_scratch_v = vec![0.0; nv];

    let n2 = nx * nv;
    let mut adi = AdiWorkspace2D::new(n2);
    let hv_theta = 1.0 - 0.5 * std::f64::consts::SQRT_2;
    let mut prev_u = u.clone();
    let mut last_dt = 0.0;

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;
        last_dt = h;
        prev_u.copy_from_slice(&u);

        let t_mid = 0.5 * (t_from + t_to);
        if let Some(lev_fn) = &model.leverage {
            for i in 0..nx {
                let lv = lev_fn(t_mid, s_nodes[i]);
                lev_slice[i] = if lv.is_finite() { lv.max(0.01) } else { 1.0 };
            }
        }

        for j in 0..nv {
            let op_x = &mut ops_x[j];
            let vj = vg.nodes[j];
            if dir_lo {
                op_x.lower[0] = 0.0;
                op_x.diag[0] = 0.0;
                op_x.upper[0] = 0.0;
            } else {
                let c0 = (model.rate - model.div) * s_nodes[0] / ds_lo;
                op_x.lower[0] = 0.0;
                op_x.diag[0] = -c0 - half_r;
                op_x.upper[0] = c0;
            }
            for i in 1..nx - 1 {
                let v_eff = vj * lev_slice[i] * lev_slice[i];
                let half_veff = 0.5 * v_eff;
                let mu = model.rate - model.div - half_veff;
                op_x.lower[i] = mu * xg.first_minus[i] + half_veff * xg.second_minus[i];
                op_x.diag[i] = mu * xg.first_zero[i] + half_veff * xg.second_zero[i] - half_r;
                op_x.upper[i] = mu * xg.first_plus[i] + half_veff * xg.second_plus[i];
            }
            if dir_hi {
                op_x.lower[nx - 1] = 0.0;
                op_x.diag[nx - 1] = 0.0;
                op_x.upper[nx - 1] = 0.0;
            } else {
                let cn = (model.rate - model.div) * s_nodes[nx - 1] / ds_hi;
                op_x.lower[nx - 1] = -cn;
                op_x.diag[nx - 1] = cn - half_r;
                op_x.upper[nx - 1] = 0.0;
            }
        }

        let b_lo_to = bc_lo_fn.map(|f| f(t_to));
        let b_hi_to = bc_hi_fn.map(|f| f(t_to));

        adi.step_in_place(
            &mut u,
            AdiStep2D {
                h,
                scheme,
                is_damp,
                hv_theta,
            },
            &mut (),
            |_, _, state, a0, a1, a2| {
                a0.fill(0.0);
                a1.fill(0.0);
                a2.fill(0.0);

                for j in 0..nv {
                    let op_x = &ops_x[j];
                    if !dir_lo {
                        a1[j] = op_x.diag[0] * state[j] + op_x.upper[0] * state[nv + j];
                    }
                    for i in 1..nx - 1 {
                        let id = i * nv + j;
                        a1[id] = op_x.lower[i] * state[(i - 1) * nv + j]
                            + op_x.diag[i] * state[id]
                            + op_x.upper[i] * state[(i + 1) * nv + j];
                    }
                    if !dir_hi {
                        let id_n = (nx - 1) * nv + j;
                        a1[id_n] = op_x.lower[nx - 1] * state[(nx - 2) * nv + j]
                            + op_x.diag[nx - 1] * state[id_n];
                    }
                }

                let i_start = usize::from(dir_lo);
                let i_end = nx - usize::from(dir_hi);
                for i in i_start..i_end {
                    let row = &state[i * nv..(i + 1) * nv];
                    op_v.apply_into(row, &mut a2[i * nv..(i + 1) * nv]);
                }

                if rho_sv.abs() > 0.0 {
                    for i in 1..nx - 1 {
                        let xa = [xg.first_minus[i], xg.first_zero[i], xg.first_plus[i]];
                        let l_i = lev_slice[i];
                        for j in 1..nv - 1 {
                            let id = i * nv + j;
                            let scale = rho_sv * vg.nodes[j] * l_i;
                            let va = [vg.first_minus[j], vg.first_zero[j], vg.first_plus[j]];
                            let mut acc = 0.0;
                            for (di, &wx) in xa.iter().enumerate() {
                                for (dj, &wv) in va.iter().enumerate() {
                                    acc += wx * wv * state[(i + di - 1) * nv + j + dj - 1];
                                }
                            }
                            a0[id] = scale * acc;
                        }
                    }
                }
            },
            |_, rhs, out, s| {
                for j in 0..nv {
                    for i in 0..nx {
                        col_rhs[i] = rhs[i * nv + j];
                    }
                    if let Some(blo) = b_lo_to {
                        col_rhs[0] = blo;
                    }
                    if let Some(bhi) = b_hi_to {
                        col_rhs[nx - 1] = bhi;
                    }
                    ops_x[j].solve_implicit(&col_rhs, s, false, &mut col_sol, &mut c_scratch_x);
                    if let Some(blo) = b_lo_to {
                        col_sol[0] = blo;
                    }
                    if let Some(bhi) = b_hi_to {
                        col_sol[nx - 1] = bhi;
                    }
                    for i in 0..nx {
                        out[i * nv + j] = col_sol[i];
                    }
                }
            },
            |_, rhs, out, s| {
                if let Some(blo) = b_lo_to {
                    out[0..nv].fill(blo);
                }
                if let Some(bhi) = b_hi_to {
                    out[(nx - 1) * nv..nx * nv].fill(bhi);
                }
                let i_start = usize::from(dir_lo);
                let i_end = nx - usize::from(dir_hi);
                for i in i_start..i_end {
                    op_v.solve_implicit(
                        &rhs[i * nv..(i + 1) * nv],
                        s,
                        false,
                        &mut out[i * nv..(i + 1) * nv],
                        &mut c_scratch_v,
                    );
                }
            },
        );

        apply_div_2d(t_to, t_to, &mut u);
    }

    if last_dt > 0.0 {
        apply_div_2d(0.0, last_dt, &mut prev_u);
    }

    let x0 = spot.ln();
    let v0 = p.v0.clamp(vg.nodes[0], vg.nodes[nv - 1]);
    let (price, dx, dxx) = lagrange_2d_x_jet(&xg.nodes, &vg.nodes, &u, x0, v0);
    let prev_price = interp_quadratic_2d(&xg.nodes, &vg.nodes, &prev_u, x0, v0);

    Ok(FdValuation {
        price,
        delta: dx / spot,
        gamma: (dxx - dx) / (spot * spot),
        theta: if last_dt > 0.0 {
            (prev_price - price) / last_dt
        } else {
            0.0
        },
    })
}

impl FdHestonBarrierEngine {
    pub fn new(nt: usize, nx: usize, nv: usize, damping_steps: usize, scheme: AdiScheme) -> Self {
        Self {
            nt,
            nx,
            nv,
            damping_steps,
            scheme,
        }
    }

    /// Price a European Heston vanilla option on the same 2D ADI grid.
    pub fn price_vanilla(
        &self,
        spot: f64,
        strike: f64,
        option_type: OptionType,
        expiry: f64,
        cash_dividends: &[(f64, f64)],
        model: &FdHestonModelSpec,
    ) -> Result<FdValuation, PdeError> {
        if ![spot, strike, expiry].iter().all(|v| v.is_finite())
            || spot <= 0.0
            || strike <= 0.0
            || expiry < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid Heston vanilla FDM inputs",
            ));
        }
        let divs = coalesce_dividends(cash_dividends, expiry)?;
        if expiry == 0.0 {
            let ex_spot = divs
                .iter()
                .fold(spot, |acc, &(_, amt)| (acc - amt).max(0.0));
            return Ok(FdValuation {
                price: plain_intrinsic(ex_spot, strike, option_type),
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }
        solve_heston_2d_core(
            spot,
            strike,
            None,
            None,
            None,
            None,
            HestonTerminalPayoff::Vanilla {
                strike,
                is_call: option_type.is_call(),
            },
            expiry,
            &divs,
            model,
            self.nt,
            self.nx,
            self.nv,
            self.damping_steps,
            self.scheme,
        )
    }

    /// Price a single-barrier option under Heston / Heston-SLV (`FdHestonBarrierEngine`).
    pub fn price(&self, spec: &FdHestonSingleBarrierSpec) -> Result<FdValuation, PdeError> {
        if ![
            spec.spot,
            spec.strike,
            spec.barrier,
            spec.rebate,
            spec.expiry,
        ]
        .iter()
        .all(|v| v.is_finite())
            || spec.spot <= 0.0
            || spec.strike <= 0.0
            || spec.barrier <= 0.0
            || spec.expiry < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid FdHestonSingleBarrierSpec inputs",
            ));
        }
        model_check_and_single_heston(self, spec)
    }
}

fn model_check_and_single_heston(
    engine: &FdHestonBarrierEngine,
    spec: &FdHestonSingleBarrierSpec,
) -> Result<FdValuation, PdeError> {
    spec.model.validate()?;
    let is_down = matches!(
        spec.barrier_type,
        BarrierType::DownIn | BarrierType::DownOut
    );
    let is_knock_in = matches!(spec.barrier_type, BarrierType::DownIn | BarrierType::UpIn);
    let eps = 1e-12 * spec.barrier.max(1.0);
    let touched = if is_down {
        spec.spot <= spec.barrier + eps
    } else {
        spec.spot >= spec.barrier - eps
    };

    if touched {
        if is_knock_in {
            return engine.price_vanilla(
                spec.spot,
                spec.strike,
                spec.option_type,
                spec.expiry,
                &spec.cash_dividends,
                &spec.model,
            );
        }
        let r_val = match spec.rebate_timing {
            FdRebateTiming::RebateAtHit => spec.rebate,
            FdRebateTiming::RebateAtExpiry => spec.rebate * (-spec.model.rate * spec.expiry).exp(),
        };
        return Ok(FdValuation {
            price: r_val,
            delta: 0.0,
            gamma: 0.0,
            theta: 0.0,
        });
    }

    let divs = coalesce_dividends(&spec.cash_dividends, spec.expiry)?;
    if spec.expiry == 0.0 {
        let ex_spot = divs
            .iter()
            .fold(spec.spot, |acc, &(_, amt)| (acc - amt).max(0.0));
        let hit_by_div = if is_down {
            ex_spot <= spec.barrier + eps
        } else {
            ex_spot >= spec.barrier - eps
        };
        let p = if is_knock_in {
            if hit_by_div {
                plain_intrinsic(ex_spot, spec.strike, spec.option_type)
            } else {
                spec.rebate
            }
        } else if hit_by_div {
            spec.rebate
        } else {
            plain_intrinsic(ex_spot, spec.strike, spec.option_type)
        };
        return Ok(FdValuation {
            price: p,
            delta: 0.0,
            gamma: 0.0,
            theta: 0.0,
        });
    }

    let (lo_bar, hi_bar) = if is_down {
        (Some(spec.barrier), None)
    } else {
        (None, Some(spec.barrier))
    };

    if !is_knock_in {
        let bc_fn = |t: f64| match spec.rebate_timing {
            FdRebateTiming::RebateAtHit => spec.rebate,
            FdRebateTiming::RebateAtExpiry => {
                spec.rebate * (-spec.model.rate * (spec.expiry - t).max(0.0)).exp()
            }
        };
        let bc_lo: Option<&dyn Fn(f64) -> f64> = lo_bar.map(|_| &bc_fn as &dyn Fn(f64) -> f64);
        let bc_hi: Option<&dyn Fn(f64) -> f64> = hi_bar.map(|_| &bc_fn as &dyn Fn(f64) -> f64);

        return solve_heston_2d_core(
            spec.spot,
            spec.strike,
            lo_bar,
            hi_bar,
            bc_lo,
            bc_hi,
            HestonTerminalPayoff::Vanilla {
                strike: spec.strike,
                is_call: spec.option_type.is_call(),
            },
            spec.expiry,
            &divs,
            &spec.model,
            engine.nt,
            engine.nx,
            engine.nv,
            engine.damping_steps,
            engine.scheme,
        );
    }

    // Knock-in parity matching QuantLib `FdHestonBarrierEngine`:
    // KI(rebate) = Vanilla - KO(rebate=0) + SurvivalRebate(rebate).
    let zero_bc = |_: f64| 0.0;
    let bc_lo_zero: Option<&dyn Fn(f64) -> f64> = lo_bar.map(|_| &zero_bc as &dyn Fn(f64) -> f64);
    let bc_hi_zero: Option<&dyn Fn(f64) -> f64> = hi_bar.map(|_| &zero_bc as &dyn Fn(f64) -> f64);

    let vanilla = engine.price_vanilla(
        spec.spot,
        spec.strike,
        spec.option_type,
        spec.expiry,
        &spec.cash_dividends,
        &spec.model,
    )?;
    let ko_zero = solve_heston_2d_core(
        spec.spot,
        spec.strike,
        lo_bar,
        hi_bar,
        bc_lo_zero,
        bc_hi_zero,
        HestonTerminalPayoff::Vanilla {
            strike: spec.strike,
            is_call: spec.option_type.is_call(),
        },
        spec.expiry,
        &divs,
        &spec.model,
        engine.nt,
        engine.nx,
        engine.nv,
        engine.damping_steps,
        engine.scheme,
    )?;

    let reb = if spec.rebate.abs() > 0.0 {
        let reb_eng = FdHestonRebateEngine {
            nt: engine.nt,
            nx: (engine.nx / 2).max(31),
            nv: (engine.nv / 2).max(11),
            damping_steps: engine.damping_steps.min(1),
            scheme: engine.scheme,
            mode: FdRebatePayoffMode::PayAtExpiryIfNoHit,
        };
        reb_eng.price(spec)?
    } else {
        FdValuation {
            price: 0.0,
            delta: 0.0,
            gamma: 0.0,
            theta: 0.0,
        }
    };

    Ok(FdValuation {
        price: vanilla.price - ko_zero.price + reb.price,
        delta: vanilla.delta - ko_zero.delta + reb.delta,
        gamma: vanilla.gamma - ko_zero.gamma + reb.gamma,
        theta: vanilla.theta - ko_zero.theta + reb.theta,
    })
}

impl FdHestonDoubleBarrierEngine {
    pub fn new(nt: usize, nx: usize, nv: usize, damping_steps: usize, scheme: AdiScheme) -> Self {
        Self {
            nt,
            nx,
            nv,
            damping_steps,
            scheme,
        }
    }

    /// Price a double-barrier (`KnockOut` or `KnockIn`) option under Heston / Heston-SLV (`FdHestonDoubleBarrierEngine`).
    pub fn price(&self, spec: &FdHestonDoubleBarrierSpec) -> Result<FdValuation, PdeError> {
        if ![
            spec.spot,
            spec.strike,
            spec.barrier_lo,
            spec.barrier_hi,
            spec.rebate,
            spec.expiry,
        ]
        .iter()
        .all(|v| v.is_finite())
            || spec.spot <= 0.0
            || spec.strike <= 0.0
            || spec.barrier_lo <= 0.0
            || spec.barrier_hi <= spec.barrier_lo
            || spec.expiry < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid FdHestonDoubleBarrierSpec inputs",
            ));
        }
        spec.model.validate()?;

        let eps_lo = 1e-12 * spec.barrier_lo.max(1.0);
        let eps_hi = 1e-12 * spec.barrier_hi.max(1.0);
        if spec.spot <= spec.barrier_lo + eps_lo || spec.spot >= spec.barrier_hi - eps_hi {
            if spec.barrier_type == FdDoubleBarrierType::KnockIn {
                let single_eng = FdHestonBarrierEngine {
                    nt: self.nt,
                    nx: self.nx,
                    nv: self.nv,
                    damping_steps: self.damping_steps,
                    scheme: self.scheme,
                };
                return single_eng.price_vanilla(
                    spec.spot,
                    spec.strike,
                    spec.option_type,
                    spec.expiry,
                    &spec.cash_dividends,
                    &spec.model,
                );
            }
            let r_val = match spec.rebate_timing {
                FdRebateTiming::RebateAtHit => spec.rebate,
                FdRebateTiming::RebateAtExpiry => {
                    spec.rebate * (-spec.model.rate * spec.expiry).exp()
                }
            };
            return Ok(FdValuation {
                price: r_val,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }

        let divs = coalesce_dividends(&spec.cash_dividends, spec.expiry)?;
        if spec.expiry == 0.0 {
            let ex_spot = divs
                .iter()
                .fold(spec.spot, |acc, &(_, amt)| (acc - amt).max(0.0));
            let hit = ex_spot <= spec.barrier_lo + eps_lo || ex_spot >= spec.barrier_hi - eps_hi;
            let p = match (spec.barrier_type, hit) {
                (FdDoubleBarrierType::KnockIn, true) | (FdDoubleBarrierType::KnockOut, false) => {
                    plain_intrinsic(ex_spot, spec.strike, spec.option_type)
                }
                (FdDoubleBarrierType::KnockIn, false) | (FdDoubleBarrierType::KnockOut, true) => {
                    spec.rebate
                }
            };
            return Ok(FdValuation {
                price: p,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }

        if spec.barrier_type == FdDoubleBarrierType::KnockOut {
            let bc_fn = |t: f64| match spec.rebate_timing {
                FdRebateTiming::RebateAtHit => spec.rebate,
                FdRebateTiming::RebateAtExpiry => {
                    spec.rebate * (-spec.model.rate * (spec.expiry - t).max(0.0)).exp()
                }
            };
            return solve_heston_2d_core(
                spec.spot,
                spec.strike,
                Some(spec.barrier_lo),
                Some(spec.barrier_hi),
                Some(&bc_fn),
                Some(&bc_fn),
                HestonTerminalPayoff::Vanilla {
                    strike: spec.strike,
                    is_call: spec.option_type.is_call(),
                },
                spec.expiry,
                &divs,
                &spec.model,
                self.nt,
                self.nx,
                self.nv,
                self.damping_steps,
                self.scheme,
            );
        }

        let single_eng = FdHestonBarrierEngine {
            nt: self.nt,
            nx: self.nx,
            nv: self.nv,
            damping_steps: self.damping_steps,
            scheme: self.scheme,
        };
        let vanilla = single_eng.price_vanilla(
            spec.spot,
            spec.strike,
            spec.option_type,
            spec.expiry,
            &spec.cash_dividends,
            &spec.model,
        )?;
        let zero_bc = |_: f64| 0.0;
        let ko_zero = solve_heston_2d_core(
            spec.spot,
            spec.strike,
            Some(spec.barrier_lo),
            Some(spec.barrier_hi),
            Some(&zero_bc),
            Some(&zero_bc),
            HestonTerminalPayoff::Vanilla {
                strike: spec.strike,
                is_call: spec.option_type.is_call(),
            },
            spec.expiry,
            &divs,
            &spec.model,
            self.nt,
            self.nx,
            self.nv,
            self.damping_steps,
            self.scheme,
        )?;
        let reb = if spec.rebate.abs() > 0.0 {
            let reb_eng = FdHestonRebateEngine {
                nt: self.nt,
                nx: (self.nx / 2).max(31),
                nv: (self.nv / 2).max(11),
                damping_steps: self.damping_steps.min(1),
                scheme: self.scheme,
                mode: FdRebatePayoffMode::PayAtExpiryIfNoHit,
            };
            reb_eng.price_double(spec)?
        } else {
            FdValuation {
                price: 0.0,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            }
        };

        Ok(FdValuation {
            price: vanilla.price - ko_zero.price + reb.price,
            delta: vanilla.delta - ko_zero.delta + reb.delta,
            gamma: vanilla.gamma - ko_zero.gamma + reb.gamma,
            theta: vanilla.theta - ko_zero.theta + reb.theta,
        })
    }
}

impl FdHestonRebateEngine {
    pub fn new(
        nt: usize,
        nx: usize,
        nv: usize,
        damping_steps: usize,
        scheme: AdiScheme,
        mode: FdRebatePayoffMode,
    ) -> Self {
        Self {
            nt,
            nx,
            nv,
            damping_steps,
            scheme,
            mode,
        }
    }

    /// Price a single-barrier cash rebate under Heston / Heston-SLV (`FdHestonRebateEngine`).
    pub fn price(&self, spec: &FdHestonSingleBarrierSpec) -> Result<FdValuation, PdeError> {
        let is_down = matches!(
            spec.barrier_type,
            BarrierType::DownIn | BarrierType::DownOut
        );
        let (lo_bar, hi_bar) = if is_down {
            (Some(spec.barrier), None)
        } else {
            (None, Some(spec.barrier))
        };
        self.solve_rebate_heston(
            spec.spot,
            spec.strike,
            lo_bar,
            hi_bar,
            spec.rebate,
            spec.rebate_timing,
            spec.expiry,
            &spec.cash_dividends,
            &spec.model,
        )
    }

    /// Price a double-barrier cash rebate under Heston / Heston-SLV.
    pub fn price_double(&self, spec: &FdHestonDoubleBarrierSpec) -> Result<FdValuation, PdeError> {
        if spec.barrier_lo <= 0.0 || spec.barrier_hi <= spec.barrier_lo {
            return Err(PdeError::InvalidParameters(
                "invalid double barrier bounds in FdHestonRebateEngine",
            ));
        }
        self.solve_rebate_heston(
            spec.spot,
            spec.strike,
            Some(spec.barrier_lo),
            Some(spec.barrier_hi),
            spec.rebate,
            spec.rebate_timing,
            spec.expiry,
            &spec.cash_dividends,
            &spec.model,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_rebate_heston(
        &self,
        spot: f64,
        strike: f64,
        barrier_lo: Option<f64>,
        barrier_hi: Option<f64>,
        rebate: f64,
        rebate_timing: FdRebateTiming,
        expiry: f64,
        cash_dividends: &[(f64, f64)],
        model: &FdHestonModelSpec,
    ) -> Result<FdValuation, PdeError> {
        if ![spot, strike, rebate, expiry].iter().all(|v| v.is_finite())
            || spot <= 0.0
            || strike <= 0.0
            || expiry < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid FdHestonRebateEngine inputs",
            ));
        }
        model.validate()?;

        let hit_val_at = |t: f64| match self.mode {
            FdRebatePayoffMode::PayAtHit | FdRebatePayoffMode::QuantLibParityHelper => {
                match rebate_timing {
                    FdRebateTiming::RebateAtHit => rebate,
                    FdRebateTiming::RebateAtExpiry => {
                        rebate * (-model.rate * (expiry - t).max(0.0)).exp()
                    }
                }
            }
            FdRebatePayoffMode::PayAtExpiryIfNoHit => 0.0,
        };
        let survival_payoff = match self.mode {
            FdRebatePayoffMode::PayAtHit => 0.0,
            FdRebatePayoffMode::PayAtExpiryIfNoHit | FdRebatePayoffMode::QuantLibParityHelper => {
                rebate
            }
        };

        let touched_lo = barrier_lo.is_some_and(|b| spot <= b + 1e-12 * b.max(1.0));
        let touched_hi = barrier_hi.is_some_and(|b| spot >= b - 1e-12 * b.max(1.0));
        if touched_lo || touched_hi {
            return Ok(FdValuation {
                price: hit_val_at(0.0),
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }
        let divs = coalesce_dividends(cash_dividends, expiry)?;
        if expiry == 0.0 {
            let ex_spot = divs
                .iter()
                .fold(spot, |acc, &(_, amt)| (acc - amt).max(0.0));
            let ex_touched_lo = barrier_lo.is_some_and(|b| ex_spot <= b + 1e-12 * b.max(1.0));
            let ex_touched_hi = barrier_hi.is_some_and(|b| ex_spot >= b - 1e-12 * b.max(1.0));
            let price = if ex_touched_lo || ex_touched_hi {
                hit_val_at(0.0)
            } else {
                survival_payoff
            };
            return Ok(FdValuation {
                price,
                delta: 0.0,
                gamma: 0.0,
                theta: 0.0,
            });
        }
        let bc_lo: Option<&dyn Fn(f64) -> f64> =
            barrier_lo.map(|_| &hit_val_at as &dyn Fn(f64) -> f64);
        let bc_hi: Option<&dyn Fn(f64) -> f64> =
            barrier_hi.map(|_| &hit_val_at as &dyn Fn(f64) -> f64);

        solve_heston_2d_core(
            spot,
            strike,
            barrier_lo,
            barrier_hi,
            bc_lo,
            bc_hi,
            HestonTerminalPayoff::Constant(survival_payoff),
            expiry,
            &divs,
            model,
            self.nt,
            self.nx,
            self.nv,
            self.damping_steps,
            self.scheme,
        )
    }
}
