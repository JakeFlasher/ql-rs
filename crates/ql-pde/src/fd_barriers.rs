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
//!
//! Spot is quoted before a dividend at valuation. Monitor both the
//! quoted and ex-dividend spot. A live Bermudan right acts before the
//! jump, an American window covers both sides, and a knock-in activated
//! by the jump can be exercised only after it.
//!
//! On flat European paths without cash dividends, Black and a single-wall
//! reflection formula supply the low-diffusion limit when the mesh cannot
//! resolve the transition. A smooth weight restores the ordinary rollback
//! as resolution improves. A double barrier uses this reduction only when
//! the opposite wall is remote in both the stock and cash measures.

use crate::fd_models_ext::{
    Fd1dScheme, FdExerciseStyle, FdValuation, adi_theta, build_aligned_time_steps,
    build_log_spot_cell_averaged_payoff, finite_valuation, heston_variance_grid, lagrange_1d_jet,
    mean_variance, validate_exercise,
};
use crate::fokker_planck_and_slv::{
    AdiStep2D, AdiWorkspace2D, TRBDF2_DEFAULT_ALPHA, TridiagOp1D, cir_backward, slv_stock_rates,
};
use crate::{AdiScheme, PdeError, SinhGrid1D, checked_grid_size};
use ql_instruments::{BarrierType, DatedEquityMarket, OptionType};
use ql_math::inv_norm_cdf_f64;
use ql_models::{BatesParams, HestonParams};
use ql_time::Date;
use std::sync::Arc;

mod transport;
use transport::Claim;

const REFERENCE_LOG_SPAN: f64 = 0.25;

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

impl FdRebateTiming {
    fn cash_value(self, price: f64, expiry: f64, rate: f64) -> FdValuation {
        FdValuation {
            price,
            delta: 0.,
            gamma: 0.,
            theta: if expiry > 0. && self == Self::RebateAtExpiry {
                rate * price
            } else {
                0.
            },
        }
    }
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

struct BsInterval {
    start: f64,
    // Prefix integrals for discounting from valuation. Rollback uses the
    // individual forward rates, including on short intervals near a knot.
    prefix: [f64; 3],
    rates: [f64; 3],
}

/// 1D Black–Scholes / Dupire local-volatility process specification on physical time $t \in [0, T]$.
#[derive(Clone)]
pub struct FdBsProcessSpec {
    intervals: Arc<[BsInterval]>,
    /// Optional Dupire local volatility $\sigma_{\text{loc}}(t, S)$.
    pub local_vol: Option<LocalSurfaceFn>,
    /// Optional overwrite value when local volatility is non-finite or negative.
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
    pub(crate) fn first_interval(&self, expiry: f64) -> f64 {
        self.curve_knots
            .iter()
            .copied()
            .filter(|&x| x > 0.)
            .fold(expiry, f64::min)
    }

    pub(crate) fn best_payment_date(
        &self,
        exercise: &FdExerciseStyle,
        start: f64,
        expiry: f64,
        discount: impl Fn(f64) -> f64,
    ) -> f64 {
        // Log discounts are affine between successive knots.
        let mut pay = expiry;
        let mut observe = |t| {
            if t <= expiry && discount(t) > discount(pay) {
                pay = t;
            }
        };
        match exercise {
            FdExerciseStyle::European => {}
            FdExerciseStyle::Bermudan(ds) => ds.iter().copied().for_each(observe),
            FdExerciseStyle::American => {
                observe(start.max(0.));
                self.curve_knots
                    .iter()
                    .copied()
                    .filter(|&x| x > start.max(0.))
                    .for_each(observe);
            }
        }
        pay
    }

    fn zero_stock_payoff(
        &self,
        strike: f64,
        option: OptionType,
        expiry: f64,
        exercise: &FdExerciseStyle,
        start: f64,
    ) -> Result<FdValuation, PdeError> {
        let pay = self.best_payment_date(exercise, start, expiry, |t| self.discount_r(t));
        let pv = plain_intrinsic(0., strike, option) * self.discount_r(pay);
        finite_valuation(FdRebateTiming::RebateAtExpiry.cash_value(
            pv,
            pay,
            self.forward_rate_r(0., 0.),
        ))
    }

    fn flat_coefficients(&self, t: f64) -> Option<(f64, f64, f64)> {
        (self.local_vol.is_none() && self.curve_knots.is_empty() && self.intervals.len() <= 1)
            .then(|| self.forwards(0., t).into())
    }

    /// Constant continuous risk-free rate `rate`, dividend yield `div`, and Black volatility `sigma`.
    /// The annualized variance must be finite and strictly positive.
    pub fn flat(rate: f64, div: f64, sigma: f64) -> Result<Self, PdeError> {
        let variance = sigma * sigma;
        if ![rate, div, variance].iter().all(|v| v.is_finite()) || sigma <= 0. || variance == 0. {
            return Err(PdeError::InvalidParameters(
                "invalid flat Black-Scholes parameters",
            ));
        }
        Ok(Self {
            intervals: Arc::new([BsInterval {
                start: 0.,
                prefix: [0.; 3],
                rates: [rate, div, variance],
            }]),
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

        let mut dates = crate::dated_equity_fd::market_dates(market, valuation, maturity)?;
        dates.sort_unstable();
        dates.dedup();
        let prefix = |d| -> Result<_, PdeError> {
            Ok([
                -market.risk_free.log_discount_change(valuation, d)?,
                -market.carry.log_discount_change(valuation, d)?,
                market.variance.variance_increment(valuation, d)?,
            ])
        };
        let mut intervals = Vec::with_capacity(dates.len() - 1);
        let mut total = prefix(valuation)?;
        for w in dates.windows(2) {
            let (a, b) = (w[0], w[1]);
            let start = time_of(a);
            let dt = time_of(b) - start;
            let rates = [
                -market.risk_free.log_discount_change(a, b)? / dt,
                -market.carry.log_discount_change(a, b)? / dt,
                crate::dated_equity_fd::variance_rate(market, a, b, dt)?,
            ];
            if !rates.iter().all(|x| x.is_finite()) {
                return Err(PdeError::InvalidParameters("nonfinite dated forward rate"));
            }
            intervals.push(BsInterval {
                start,
                prefix: total,
                rates,
            });
            total = prefix(b)?;
        }
        if expiry > 0.0 && intervals.iter().all(|i| i.rates[2] == 0.) {
            return Err(PdeError::InvalidParameters(
                "dated equity variance over option life must be positive",
            ));
        }

        let curve_knots = intervals.iter().skip(1).map(|i| i.start).collect();
        Ok((
            Self {
                intervals: intervals.into(),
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

    // Work with slopes on each physical-time interval. A small step can
    // straddle a knot or end one ulp before it, where ratios of discounts
    // lose the rate or a fixed forward difference sees the next interval.
    fn forwards(&self, t1: f64, t2: f64) -> [f64; 3] {
        let c = &self.intervals;
        if c.is_empty() {
            return [0.; 3];
        }
        let lo = t1.min(t2).max(0.);
        let hi = t1.max(t2).max(0.);
        let interval = |t| c.partition_point(|x| x.start <= t).saturating_sub(1);
        let i = interval(lo);
        if i + 1 == c.len() || hi <= c[i + 1].start {
            return c[i].rates;
        }
        let j = interval(hi);
        let mut sum = c[j].prefix;
        if lo != 0. {
            // Sum only covered intervals so that a large earlier movement
            // cannot consume all significant digits of a later forward.
            sum = [0.; 3];
            for pair in c[i..=j].windows(2) {
                let dt = pair[1].start - lo.max(pair[0].start);
                for (value, rate) in sum.iter_mut().zip(pair[0].rates) {
                    *value += rate * dt;
                }
            }
        }
        std::array::from_fn(|k| (sum[k] + c[j].rates[k] * (hi - c[j].start)) / (hi - lo))
    }

    #[inline]
    pub fn discount_r(&self, t: f64) -> f64 {
        (-self.forward_rate_r(0., t) * t.max(0.)).exp()
    }

    #[inline]
    pub fn discount_q(&self, t: f64) -> f64 {
        (-self.forward_rate_q(0., t) * t.max(0.)).exp()
    }

    #[inline]
    pub fn forward_rate_r(&self, t1: f64, t2: f64) -> f64 {
        self.forwards(t1, t2)[0]
    }

    #[inline]
    pub fn forward_rate_q(&self, t1: f64, t2: f64) -> f64 {
        self.forwards(t1, t2)[1]
    }

    #[inline]
    pub fn forward_variance_rate(&self, t1: f64, t2: f64) -> f64 {
        self.forwards(t1, t2)[2]
    }

    #[inline]
    pub fn reference_vol(&self, expiry: f64) -> f64 {
        self.forward_variance_rate(0., expiry).sqrt()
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
            let s = (ys[1] - ys[0]) / (xs[1] - xs[0]);
            return Self {
                xs: xs.to_vec(),
                ys: ys.to_vec(),
                ms: vec![s, s],
            };
        }

        let mut h = vec![0.0; n - 1];
        let mut sec = vec![0.0; n - 1];
        for i in 0..n - 1 {
            h[i] = xs[i + 1] - xs[i];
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
        let turns =
            |a: f64, b: f64| a == 0. || b == 0. || a.is_sign_negative() != b.is_sign_negative();
        if turns(ms[0], sec[0]) {
            ms[0] = 0.0;
        } else if ms[0].abs() > 3.0 * sec[0].abs() {
            ms[0] = 3.0 * sec[0];
        }
        if turns(ms[n - 1], sec[n - 2]) {
            ms[n - 1] = 0.0;
        } else if ms[n - 1].abs() > 3.0 * sec[n - 2].abs() {
            ms[n - 1] = 3.0 * sec[n - 2];
        }
        for i in 1..n - 1 {
            if turns(sec[i - 1], sec[i]) {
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
            if sec[i] == 0. {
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
        self.jet(x).0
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
    let w = (x - xs[idx]) / (xs[idx + 1] - xs[idx]);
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
    SinhGrid1D::from_nodes(nodes)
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
    values: Vec<(f64, f64)>,
    solutions: Vec<(f64, Option<Vec<f64>>)>,
}

impl FdmPointHistoryCondition {
    /// Create a point-history recorder on `locations` at coordinate `x`, keeping full
    /// grid solutions at `solution_times`.
    pub fn new(locations: Vec<f64>, x: f64, solution_times: Vec<f64>) -> Result<Self, PdeError> {
        if locations.len() < 2
            || locations.iter().any(|v| !v.is_finite())
            || locations.windows(2).any(|w| w[1] <= w[0])
            || !x.is_finite()
            || x < locations[0]
            || x > locations[locations.len() - 1]
        {
            return Err(PdeError::InvalidParameters(
                "FdmPointHistoryCondition target x outside 1D mesher range",
            ));
        }
        if solution_times.iter().any(|t| !t.is_finite()) {
            return Err(PdeError::InvalidParameters("non-finite solution time"));
        }
        Ok(Self {
            x,
            locations,
            values: Vec::new(),
            solutions: solution_times.into_iter().map(|t| (t, None)).collect(),
        })
    }

    /// Record the solution `a` at physical time `t`.
    pub fn apply_to(&mut self, a: &[f64], t: f64) -> Result<(), PdeError> {
        if a.len() != self.locations.len() {
            return Err(PdeError::InvalidGrid);
        }
        if !t.is_finite() || a.iter().any(|v| !v.is_finite()) {
            return Err(PdeError::InvalidParameters("non-finite history sample"));
        }
        let spline = MonotoneCubicSpline::new(&self.locations, a);
        let val = spline.eval(self.x);
        if !val.is_finite() {
            return Err(PdeError::SolverFailed("non-finite history interpolation"));
        }

        // A cash jump may separate even adjacent representable times.
        let idx = self.values.partition_point(|&(tk, _)| tk < t);
        if self.values.get(idx).is_some_and(|&(tk, _)| tk == t) {
            self.values[idx].1 = val;
        } else {
            self.values.insert(idx, (t, val));
        }
        if let Some((_, sol)) = self.solutions.iter_mut().find(|(tk, _)| *tk == t) {
            *sol = Some(a.to_vec());
        }
        Ok(())
    }

    /// Recorded value at physical time `t` (linear between recorded times, flat beyond endpoints).
    pub fn value_at(&self, t: f64) -> Result<f64, PdeError> {
        if !t.is_finite() {
            return Err(PdeError::InvalidParameters("non-finite history time"));
        }
        if self.values.is_empty() {
            return Err(PdeError::SolverFailed(
                "FdmPointHistoryCondition has no recorded values",
            ));
        }
        let n = self.values.len();
        if t <= self.values[0].0 {
            return Ok(self.values[0].1);
        }
        if t >= self.values[n - 1].0 {
            return Ok(self.values[n - 1].1);
        }
        let upper = self.values.partition_point(|&(tk, _)| tk < t);
        if self.values[upper].0 == t {
            return Ok(self.values[upper].1);
        }
        let lower = upper - 1;
        let w = (t - self.values[lower].0) / (self.values[upper].0 - self.values[lower].0);
        Ok((1.0 - w) * self.values[lower].1 + w * self.values[upper].1)
    }

    /// Full solution slice recorded at `t` (must be one of `solution_times`).
    pub fn solution_at(&self, t: f64) -> Result<&[f64], PdeError> {
        if !t.is_finite() {
            return Err(PdeError::InvalidParameters("non-finite history time"));
        }
        self.solutions
            .iter()
            .find(|&&(tk, _)| tk == t)
            .and_then(|(_, sol)| sol.as_deref())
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

fn validate_bs_grid(nt: usize, nx: usize) -> Result<(), PdeError> {
    if nx < 15 || nt < 2 {
        return Err(PdeError::InvalidGrid);
    }
    checked_grid_size(nt, nx, 1)?;
    Ok(())
}

pub(crate) fn coalesce_dividends(
    raw: &[(f64, f64)],
    expiry: f64,
) -> Result<Vec<(f64, f64)>, PdeError> {
    let mut filtered = Vec::new();
    let tol = 1e-11 * expiry.max(1.0);
    for &(td, amt) in raw {
        if !td.is_finite() || !amt.is_finite() || amt < 0.0 {
            return Err(PdeError::InvalidParameters("invalid discrete dividend"));
        }
        if amt == 0.0 || td < -tol || td > expiry + tol {
            continue;
        }
        let t_clamped = if td <= 0. { 0. } else { td.min(expiry) };
        filtered.push((t_clamped, amt));
    }
    filtered.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(filtered.len());
    for (t, amt) in filtered {
        if let Some(last) = merged.last_mut()
            && last.0 == t
        {
            last.1 += amt;
            if !last.1.is_finite() {
                return Err(PdeError::InvalidParameters("dividend amount overflow"));
            }
            continue;
        }
        merged.push((t, amt));
    }
    Ok(merged)
}

pub(crate) fn effective_damping(scheme: Fd1dScheme, steps: usize) -> usize {
    match scheme {
        Fd1dScheme::CrankNicolsonRannacher { rannacher_steps } => steps.max(rannacher_steps),
        Fd1dScheme::TrBdf2 => steps.max(1),
    }
}

pub(crate) fn dividend_steps(
    expiry: f64,
    nt: usize,
    damping: usize,
    mut mandatory: Vec<f64>,
    dividends: &[(f64, f64)],
) -> Vec<(f64, f64, bool)> {
    mandatory.extend(dividends.iter().map(|&(t, _)| t));
    build_aligned_time_steps(expiry, nt, &mandatory, damping)
}

pub(crate) fn dividend_at(dividends: &[(f64, f64)], t: f64) -> Option<f64> {
    dividends
        .binary_search_by(|&(time, _)| time.total_cmp(&t))
        .ok()
        .map(|i| dividends[i].1)
}

fn diffusion_span(sd: f64) -> f64 {
    sd * inv_norm_cdf_f64(1.0 - 1e-4) * 1.5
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
) -> Result<SinhGrid1D, PdeError> {
    // Between curve knots the log-forward is affine. Its extrema occur
    // at knots, immediately before/after dividends, or at expiry.
    let mut steps = dividends.to_vec();
    steps.extend(
        process
            .curve_knots
            .iter()
            .filter(|&&t| t > 0. && t < expiry)
            .map(|&t| (t, 0.)),
    );
    steps.push((expiry, 0.));
    steps.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut last_t = 0.0;
    let mut fwd = spot;
    let mut mi = spot;
    let mut ma = spot;
    let floor_s = (spot.min(strike) * 1e-3).max(f64::MIN_POSITIVE);
    for (t_step, div_amt) in steps {
        let [r, q, _] = process.forwards(last_t, t_step);
        let ratio = ((r - q) * (t_step - last_t)).exp();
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

    let sd = process.reference_vol(expiry) * expiry.sqrt();
    let span = diffusion_span(sd);
    let x_min = x_min_constraint.unwrap_or_else(|| mi.ln() - span);
    let x_max = x_max_constraint.unwrap_or_else(|| ma.ln() + span);
    let width = x_max - x_min;
    if !(x_min.is_finite() && x_max.is_finite() && width > 0.) {
        return Err(PdeError::InvalidGrid);
    }
    // Resolve a narrow transition around spot even with a remote wall.
    let grid = if span < REFERENCE_LOG_SPAN && width > 3. * span {
        SinhGrid1D::new(nx, x_min, x_max, spot.ln().clamp(x_min, x_max), 0.2 * span)
    } else if let Some((focus, rel)) = c_point
        && let x = focus.ln()
        && x > x_min
        && x < x_max
    {
        SinhGrid1D::new(nx, x_min, x_max, x, rel * width)
    } else {
        uniform_grid_1d(nx, x_min, x_max)
    };
    if grid.nodes.windows(2).any(|p| p[0] >= p[1]) || x_min.exp() <= 0. || !x_max.exp().is_finite()
    {
        return Err(PdeError::InvalidGrid);
    }
    Ok(grid)
}

#[derive(Clone, Copy)]
struct VarianceRange {
    min: f64,
    max: f64,
}

impl Default for VarianceRange {
    fn default() -> Self {
        Self {
            min: f64::INFINITY,
            max: 0.,
        }
    }
}

impl VarianceRange {
    fn include(&mut self, (lo, hi): (f64, f64)) {
        self.min = self.min.min(lo);
        self.max = self.max.max(hi);
    }
}

// One stock generator for the 1D process and each Heston variance slice.
fn fill_stock_operator(
    op: &mut TridiagOp1D,
    grid: &SinhGrid1D,
    s_nodes: &[f64],
    carry: f64,
    discount: f64,
    (dir_lo, dir_hi): (bool, bool),
    mut variance: impl FnMut(usize) -> Result<f64, PdeError>,
) -> Result<(f64, f64), PdeError> {
    let n = op.len();
    let mut range = VarianceRange::default();
    let c0 = if dir_lo {
        0.
    } else {
        carry * s_nodes[0] / (s_nodes[1] - s_nodes[0])
    };
    op.lower[0] = 0.;
    op.diag[0] = if dir_lo { 0. } else { -c0 - discount };
    op.upper[0] = c0;
    for i in 1..n - 1 {
        let v = variance(i)?;
        if !v.is_finite() {
            return Err(PdeError::InvalidParameters("nonfinite diffusion variance"));
        }
        range.include((v, v));
        let half = 0.5 * v;
        let mu = carry - half;
        let mut lo = mu * grid.first_minus[i] + half * grid.second_minus[i];
        let mut hi = mu * grid.first_plus[i] + half * grid.second_plus[i];
        if lo < 0. || hi < 0. {
            // In drift-dominated cells use the fitted flux against the
            // drift and match the stock moment in the other direction.
            let (mut a, mut b) = slv_stock_rates(&grid.nodes, i, carry, v);
            let hm = grid.nodes[i - 1] - grid.nodes[i];
            let hp = grid.nodes[i + 1] - grid.nodes[i];
            if carry >= 0. {
                b = (carry - a * hm.exp_m1()) / hp.exp_m1();
            } else {
                a = (carry - b * hp.exp_m1()) / hm.exp_m1();
            }
            lo = a;
            hi = b;
        }
        op.lower[i] = lo;
        op.upper[i] = hi;
        op.diag[i] = -lo - hi - discount;
    }
    let i = n - 1;
    let cn = if dir_hi {
        0.
    } else {
        carry * s_nodes[i] / (s_nodes[i] - s_nodes[i - 1])
    };
    op.lower[i] = -cn;
    op.diag[i] = if dir_hi { 0. } else { cn - discount };
    op.upper[i] = 0.;
    Ok((range.min, range.max))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fill_bs_operator_for_step(
    op: &mut TridiagOp1D,
    grid: &SinhGrid1D,
    s_nodes: &[f64],
    process: &FdBsProcessSpec,
    t_to: f64,
    t_from: f64,
    dirichlet_lo: bool,
    dirichlet_hi: bool,
) -> Result<(f64, f64), PdeError> {
    let [r, q, base_v] = process.forwards(t_to, t_from);
    let mid = t_to.midpoint(t_from);
    fill_stock_operator(
        op,
        grid,
        s_nodes,
        r - q,
        r,
        (dirichlet_lo, dirichlet_hi),
        |i| {
            let Some(local) = &process.local_vol else {
                return Ok(base_v);
            };
            let raw = local(mid, s_nodes[i]);
            let valid = |v: &f64| v.is_finite() && *v >= 0. && (v * v).is_finite();
            let sigma = Some(raw)
                .filter(valid)
                .or(process.illegal_local_vol_overwrite.filter(valid))
                .ok_or(PdeError::InvalidParameters(
                    "illegal local volatility encountered on PDE mesh",
                ))?;
            Ok(sigma * sigma)
        },
    )
}

struct BsStepper<'a> {
    process: &'a FdBsProcessSpec,
    scheme: Fd1dScheme,
    op: TridiagOp1D,
    rhs: Vec<f64>,
    next: Vec<f64>,
    scratch: Vec<f64>,
    range: VarianceRange,
}

impl<'a> BsStepper<'a> {
    fn new(process: &'a FdBsProcessSpec, scheme: Fd1dScheme, n: usize) -> Self {
        Self {
            process,
            scheme,
            op: TridiagOp1D::new(n),
            rhs: vec![0.; n],
            next: vec![0.; n],
            scratch: vec![0.; n],
            range: VarianceRange::default(),
        }
    }

    fn step(
        &mut self,
        u: &mut Vec<f64>,
        grid: &SinhGrid1D,
        spots: &[f64],
        (from, to, damp): (f64, f64, bool),
        lo: Option<&dyn Fn(f64) -> f64>,
        hi: Option<&dyn Fn(f64) -> f64>,
    ) -> Result<(), PdeError> {
        let h = from - to;
        let tr = !damp && self.scheme == Fd1dScheme::TrBdf2;
        let alpha = if tr { TRBDF2_DEFAULT_ALPHA } else { 1. };
        let mid = from - alpha * h;
        let split = tr && mid > to && mid < from;
        let n = u.len();
        let left = lo.map(|f| f(to));
        let right = hi.map(|f| f(to));
        let set = |rhs: &mut [f64], a: Option<f64>, b: Option<f64>| {
            if let Some(x) = a {
                rhs[0] = x;
            }
            if let Some(x) = b {
                rhs[n - 1] = x;
            }
        };
        let mut fill = |op: &mut TridiagOp1D, a, b| -> Result<(), PdeError> {
            self.range.include(fill_bs_operator_for_step(
                op,
                grid,
                spots,
                self.process,
                a,
                b,
                lo.is_some(),
                hi.is_some(),
            )?);
            Ok(())
        };

        // Backward Euler, Crank–Nicolson or the first TR-BDF2 stage.
        fill(&mut self.op, if split { mid } else { to }, from)?;
        let s = if damp { h } else { 0.5 * alpha * h };
        if damp {
            self.rhs.copy_from_slice(u);
        } else {
            self.op.apply_into(u, &mut self.rhs);
            for (p, &x) in self.rhs.iter_mut().zip(u.iter()) {
                *p = x + s * *p;
            }
        }
        set(
            &mut self.rhs,
            left.map(|x| (1. - alpha) * u[0] + alpha * x),
            right.map(|x| (1. - alpha) * u[n - 1] + alpha * x),
        );
        self.op
            .solve_implicit(&self.rhs, s, false, &mut self.next, &mut self.scratch);
        if !tr {
            std::mem::swap(u, &mut self.next);
            return Ok(());
        }

        fill(&mut self.op, to, if split { mid } else { from })?;
        let den = alpha * (2. - alpha);
        for ((p, &y), &x) in self.rhs.iter_mut().zip(&self.next).zip(u.iter()) {
            *p = x + (y - x) / den;
        }
        set(&mut self.rhs, left, right);
        self.op.solve_implicit(
            &self.rhs,
            h * (1. - alpha) / (2. - alpha),
            false,
            u,
            &mut self.scratch,
        );
        Ok(())
    }

    fn finish(
        &self,
        value: FdValuation,
        (spot, expiry): (f64, f64),
        bounds: (Option<f64>, Option<f64>),
        claim: Claim,
        (rebate, timing): (f64, FdRebateTiming),
        plain: bool,
    ) -> Result<FdValuation, PdeError> {
        // A callback which supplied identical variance at every stage
        // and node has the same discrete operator as a flat market.
        if plain
            && self.process.local_vol.is_some()
            && self.process.intervals.len() <= 1
            && self.process.curve_knots.is_empty()
            && self.range.min == self.range.max
        {
            let [r, q, _] = self.process.forwards(0., expiry);
            transport::resolve(
                spot,
                expiry,
                Some((r, q, self.range.min)),
                (self.op.len(), Some(self.process.reference_vol(expiry))),
                bounds,
                claim,
                rebate,
                timing,
                || Ok(value),
            )
        } else {
            finite_valuation(value)
        }
    }
}

// A cash jump always reads the current or a lower spot row. Traverse backwards
// so all variance/average columns can use the same bracket and update in place.
pub(crate) fn apply_dividend(s_nodes: &[f64], u: &mut [f64], amount: f64) {
    let width = u.len() / s_nodes.len();
    let mut lo = s_nodes.len() - 2;
    for i in (1..s_nodes.len()).rev() {
        let target = s_nodes[i] - amount;
        if target <= s_nodes[0] {
            u.copy_within(..width, i * width);
            continue;
        }
        if target == s_nodes[i] {
            continue;
        }
        while lo > 0 && s_nodes[lo] > target {
            lo -= 1;
        }
        let w = (target - s_nodes[lo]) / (s_nodes[lo + 1] - s_nodes[lo]);
        for j in 0..width {
            let a = u[lo * width + j];
            u[i * width + j] = a + w * (u[(lo + 1) * width + j] - a);
        }
    }
}

fn is_exercise_active_at(
    exercise: &FdExerciseStyle,
    american_start: f64,
    t: f64,
    expiry: f64,
) -> bool {
    match exercise {
        FdExerciseStyle::American => t >= american_start && t <= expiry,
        _ => exercise.is_active(t),
    }
}

fn validate_bs_exercise(
    exercise: &FdExerciseStyle,
    start: f64,
    expiry: f64,
) -> Result<(), PdeError> {
    if !start.is_finite()
        || matches!(exercise, FdExerciseStyle::American) && !(0.0..=expiry).contains(&start)
    {
        return Err(PdeError::InvalidParameters(
            "invalid American exercise start",
        ));
    }
    validate_exercise(exercise, expiry)
}

// Cash paid at valuation consumes a live Bermudan right, even when it
// liquidates the stock. Schedules need not be sorted.
fn after_valuation_cash(exercise: &FdExerciseStyle) -> std::borrow::Cow<'_, FdExerciseStyle> {
    use std::borrow::Cow;
    match exercise {
        FdExerciseStyle::Bermudan(ds) if ds.contains(&0.) => Cow::Owned(FdExerciseStyle::Bermudan(
            ds.iter().copied().filter(|&t| t > 0.).collect(),
        )),
        _ => Cow::Borrowed(exercise),
    }
}

fn plain_intrinsic(s: f64, strike: f64, option_type: OptionType) -> f64 {
    if option_type.is_call() {
        (s - strike).max(0.0)
    } else {
        (strike - s).max(0.0)
    }
}

fn expiry_intrinsic(ex: f64, strike: f64, option: OptionType) -> FdValuation {
    let mut value = FdValuation::intrinsic(ex, strike, option.is_call());
    if ex == 0. {
        value.delta = 0.;
    }
    value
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
    floor: Option<FdValuation>,
) -> FdValuation {
    let x0 = spot.ln();
    let spline = MonotoneCubicSpline::new(&grid.nodes, u);
    let (price, dx, dxx) = spline.jet(x0);
    let prev_spline = MonotoneCubicSpline::new(&grid.nodes, prev_u);
    let prev_price = prev_spline.eval(x0);
    if let Some(immediate) = floor
        && immediate.price > 0.
        && price <= immediate.price
    {
        return immediate;
    }
    FdValuation {
        price,
        delta: dx / spot,
        gamma: (dxx - dx) / spot / spot,
        theta: if last_dt > 0.0 {
            (prev_price - price) / last_dt
        } else {
            0.0
        },
    }
}

fn single_bounds(barrier: f64, kind: BarrierType) -> (Option<f64>, Option<f64>) {
    match kind {
        BarrierType::DownIn | BarrierType::DownOut => (Some(barrier), None),
        BarrierType::UpIn | BarrierType::UpOut => (None, Some(barrier)),
    }
}

fn touches(spot: f64, (lo, hi): (Option<f64>, Option<f64>)) -> bool {
    lo.is_some_and(|b| spot <= b) || hi.is_some_and(|b| spot >= b)
}

fn detach_today(spot: f64, dividends: &mut Vec<(f64, f64)>) -> f64 {
    if dividends.first().is_some_and(|d| d.0 == 0.) {
        (spot - dividends.remove(0).1).max(0.)
    } else {
        spot
    }
}

#[derive(Clone, Copy)]
struct BarrierOption<'a> {
    spot: f64,
    strike: f64,
    bounds: (Option<f64>, Option<f64>),
    rebate: f64,
    timing: FdRebateTiming,
    option_type: OptionType,
    knock_in: bool,
    expiry: f64,
    cash: &'a [(f64, f64)],
}

impl BarrierOption<'_> {
    fn price(
        self,
        active_now: bool,
        (df, rate): (f64, f64),
        nx: usize,
        coefficients: Option<(f64, f64, f64)>,
        vanilla: impl FnOnce(f64, &[(f64, f64)]) -> Result<FdValuation, PdeError>,
        rollback: impl FnOnce(f64, Vec<(f64, f64)>) -> Result<FdValuation, PdeError>,
    ) -> Result<FdValuation, PdeError> {
        let (lo, hi) = self.bounds;
        validate_barrier(self.spot, self.strike, lo, hi, self.rebate, self.expiry)?;
        let mut divs = coalesce_dividends(self.cash, self.expiry)?;
        let hit_cash = || {
            let price = match self.timing {
                FdRebateTiming::RebateAtHit => self.rebate,
                FdRebateTiming::RebateAtExpiry => self.rebate * df,
            };
            finite_valuation(self.timing.cash_value(price, self.expiry, rate))
        };
        if touches(self.spot, self.bounds) {
            return if self.knock_in {
                vanilla(self.spot, &divs)
            } else {
                hit_cash()
            };
        }
        let ex = detach_today(self.spot, &mut divs);
        let hit = touches(ex, self.bounds);
        let value = if hit || self.expiry == 0. || ex == 0. {
            if hit == self.knock_in {
                vanilla(ex, &divs)?
            } else if hit {
                hit_cash()?
            } else {
                FdRebateTiming::RebateAtExpiry.cash_value(self.rebate * df, self.expiry, rate)
            }
        } else {
            transport::resolve(
                ex,
                self.expiry,
                coefficients.filter(|_| divs.is_empty()),
                (nx, None),
                self.bounds,
                Claim::Option {
                    strike: self.strike,
                    kind: self.option_type,
                    knock_in: self.knock_in,
                },
                self.rebate,
                self.timing,
                || rollback(ex, divs),
            )?
        };
        if active_now && !self.knock_in && ex < self.spot {
            let prior = expiry_intrinsic(self.spot, self.strike, self.option_type);
            if prior.price > value.price {
                return Ok(prior);
            }
        }
        finite_valuation(value)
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

    fn time_steps(
        &self,
        expiry: f64,
        process: &FdBsProcessSpec,
        exercise: &FdExerciseStyle,
        american_start: f64,
        dividends: &[(f64, f64)],
    ) -> Vec<(f64, f64, bool)> {
        let mut mandatory = process.curve_knots.clone();
        match exercise {
            FdExerciseStyle::American => mandatory.push(american_start),
            FdExerciseStyle::Bermudan(ds) => mandatory.extend_from_slice(ds),
            FdExerciseStyle::European => {}
        }
        dividend_steps(
            expiry,
            self.nt,
            effective_damping(self.scheme, self.damping_steps),
            mandatory,
            dividends,
        )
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
        if ![spot, strike, expiry].iter().all(|v| v.is_finite())
            || spot <= 0.0
            || strike <= 0.0
            || expiry < 0.0
        {
            return Err(PdeError::InvalidParameters(
                "invalid vanilla FDM option inputs",
            ));
        }
        validate_bs_grid(self.nt, self.nx)?;
        validate_bs_exercise(exercise, american_exercise_start, expiry)?;
        let divs = coalesce_dividends(cash_dividends, expiry)?;
        if expiry == 0.0 {
            let ex = (spot - dividend_at(&divs, 0.).unwrap_or(0.)).max(0.);
            let mut p = expiry_intrinsic(ex, strike, option_type);
            if is_exercise_active_at(exercise, american_exercise_start, 0.0, 0.0) {
                let prior = expiry_intrinsic(spot, strike, option_type);
                if prior.price > p.price {
                    p = prior;
                }
            }
            return Ok(p);
        }

        if dividend_at(&divs, 0.).is_some_and(|d| d >= spot) {
            let value = process.zero_stock_payoff(
                strike,
                option_type,
                expiry,
                &after_valuation_cash(exercise),
                american_exercise_start,
            )?;
            let prior = expiry_intrinsic(spot, strike, option_type);
            return if is_exercise_active_at(exercise, american_exercise_start, 0., expiry)
                && prior.price > value.price
            {
                Ok(prior)
            } else {
                Ok(value)
            };
        }
        let flat = if divs.is_empty() && matches!(exercise, FdExerciseStyle::European) {
            process.flat_coefficients(expiry)
        } else {
            None
        };
        transport::resolve(
            spot,
            expiry,
            flat,
            (self.nx, None),
            (None, None),
            Claim::Option {
                strike,
                kind: option_type,
                knock_in: false,
            },
            0.,
            FdRebateTiming::RebateAtHit,
            || {
                self.rollback_vanilla(
                    spot,
                    strike,
                    option_type,
                    expiry,
                    exercise,
                    american_exercise_start,
                    divs,
                    process,
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rollback_vanilla(
        &self,
        spot: f64,
        strike: f64,
        option_type: OptionType,
        expiry: f64,
        exercise: &FdExerciseStyle,
        american_exercise_start: f64,
        divs: Vec<(f64, f64)>,
        process: &FdBsProcessSpec,
    ) -> Result<FdValuation, PdeError> {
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
        )?;
        let s_nodes: Vec<f64> = grid.nodes.iter().map(|&x| x.exp()).collect();
        let (mut u, intrinsic) = build_log_spot_cell_averaged_payoff(
            &grid.nodes,
            &s_nodes,
            strike,
            option_type.is_call(),
            1,
        );

        let steps = self.time_steps(expiry, process, exercise, american_exercise_start, &divs);
        // Apply maturity dividend jump if one occurs right at t = expiry.
        if let Some(amt) = dividend_at(&divs, expiry) {
            apply_dividend(&s_nodes, &mut u, amt);
            if is_exercise_active_at(exercise, american_exercise_start, expiry, expiry) {
                for i in 0..s_nodes.len() {
                    u[i] = u[i].max(intrinsic[i]);
                }
            }
        }

        let nx = s_nodes.len();
        let mut stepper = BsStepper::new(process, self.scheme, grid.nodes.len());
        let mut prev_u = u.clone();
        let mut last_dt = 0.0;

        for &(t_from, t_to, is_damp) in &steps {
            last_dt = t_from - t_to;
            prev_u.copy_from_slice(&u);
            stepper.step(&mut u, &grid, &s_nodes, (t_from, t_to, is_damp), None, None)?;

            let active =
                t_to > 0. && is_exercise_active_at(exercise, american_exercise_start, t_to, expiry);
            let cash = dividend_at(&divs, t_to);
            if active && (cash.is_none() || matches!(exercise, FdExerciseStyle::American)) {
                for i in 0..nx {
                    u[i] = u[i].max(intrinsic[i]);
                }
            }
            if let Some(amt) = cash {
                apply_dividend(&s_nodes, &mut u, amt);
                if active {
                    for i in 0..nx {
                        u[i] = u[i].max(intrinsic[i]);
                    }
                }
            }
        }

        let ex_active_0 = is_exercise_active_at(exercise, american_exercise_start, 0.0, expiry);
        // At valuation compare at the quoted spot after interpolation.
        // Projecting either side of today's jump at mesh nodes perturbs
        // both derivatives of an otherwise affine immediate exercise.
        let mut ex_spot = spot;
        if let Some(amt) = dividend_at(&divs, 0.) {
            ex_spot = (spot - amt).max(0.);
            apply_dividend(&s_nodes, &mut prev_u, amt);
        }
        let floor = ex_active_0.then(|| {
            expiry_intrinsic(
                if !option_type.is_call() && matches!(exercise, FdExerciseStyle::American) {
                    ex_spot
                } else {
                    spot
                },
                strike,
                option_type,
            )
        });
        stepper.finish(
            extract_1d_valuation_with_floor(&grid, &u, &prev_u, last_dt, spot, floor),
            (spot, expiry),
            (None, None),
            Claim::Option {
                strike,
                kind: option_type,
                knock_in: false,
            },
            (0., FdRebateTiming::RebateAtHit),
            divs.is_empty() && matches!(exercise, FdExerciseStyle::European),
        )
    }

    /// Price a single-barrier (`UpIn`, `UpOut`, `DownIn`, `DownOut`) option, explicitly running
    /// `156c70ecb`'s two-pass [`FdmPointHistoryCondition`] algorithm for knock-in contracts.
    pub fn price_single(&self, spec: &FdBsSingleBarrierSpec) -> Result<FdValuation, PdeError> {
        self.price_option(
            BarrierOption {
                spot: spec.spot,
                strike: spec.strike,
                bounds: single_bounds(spec.barrier, spec.barrier_type),
                rebate: spec.rebate,
                timing: spec.rebate_timing,
                option_type: spec.option_type,
                knock_in: matches!(spec.barrier_type, BarrierType::UpIn | BarrierType::DownIn),
                expiry: spec.expiry,
                cash: &spec.cash_dividends,
            },
            &spec.exercise,
            spec.american_exercise_start,
            &spec.process,
        )
    }

    /// Price a double-barrier (`KnockOut` or `KnockIn`) option, including discrete cash dividends
    /// and two-pass [`FdmPointHistoryCondition`] knock-in evolution.
    pub fn price_double(&self, spec: &FdBsDoubleBarrierSpec) -> Result<FdValuation, PdeError> {
        self.price_option(
            BarrierOption {
                spot: spec.spot,
                strike: spec.strike,
                bounds: (Some(spec.barrier_lo), Some(spec.barrier_hi)),
                rebate: spec.rebate,
                timing: spec.rebate_timing,
                option_type: spec.option_type,
                knock_in: spec.barrier_type == FdDoubleBarrierType::KnockIn,
                expiry: spec.expiry,
                cash: &spec.cash_dividends,
            },
            &spec.exercise,
            spec.american_exercise_start,
            &spec.process,
        )
    }

    fn price_option(
        &self,
        option: BarrierOption<'_>,
        exercise: &FdExerciseStyle,
        start: f64,
        process: &FdBsProcessSpec,
    ) -> Result<FdValuation, PdeError> {
        validate_bs_grid(self.nt, self.nx)?;
        validate_bs_exercise(exercise, start, option.expiry)?;
        let BarrierOption {
            strike,
            bounds: (lo, hi),
            rebate,
            timing,
            option_type,
            knock_in,
            expiry,
            ..
        } = option;
        let flat = if matches!(exercise, FdExerciseStyle::European) {
            process.flat_coefficients(expiry)
        } else {
            None
        };
        // A newly activated knock-in first acquires its right on the ex side.
        let remaining = |spot| {
            if !knock_in && spot < option.spot {
                after_valuation_cash(exercise)
            } else {
                std::borrow::Cow::Borrowed(exercise)
            }
        };
        option.price(
            is_exercise_active_at(exercise, start, 0., expiry),
            (
                process.discount_r(expiry),
                process.forward_rate_r(0., process.first_interval(expiry)),
            ),
            self.nx,
            flat,
            |spot, cash| {
                let exercise = &*remaining(spot);
                if spot == 0. {
                    return process.zero_stock_payoff(strike, option_type, expiry, exercise, start);
                }
                self.price_vanilla(
                    spot,
                    strike,
                    option_type,
                    expiry,
                    exercise,
                    start,
                    cash,
                    process,
                )
            },
            |spot, divs| {
                let exercise = &*remaining(spot);
                let solve = if knock_in {
                    Self::solve_two_pass_knock_in
                } else {
                    Self::solve_knock_out
                };
                solve(
                    self,
                    spot,
                    strike,
                    lo,
                    hi,
                    rebate,
                    timing,
                    option_type,
                    expiry,
                    exercise,
                    start,
                    divs,
                    process,
                )
            },
        )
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
        divs: Vec<(f64, f64)>,
        process: &FdBsProcessSpec,
    ) -> Result<FdValuation, PdeError> {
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
        )?;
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
            apply_dividend(&s_nodes, state, amt);
            for (k, &sk) in s_nodes.iter().enumerate() {
                let s_ex = sk - amt;
                if touches(s_ex, (barrier_lo, barrier_hi)) {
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

        let steps = self.time_steps(expiry, process, exercise, american_start, &divs);
        if let Some(amt) = dividend_at(&divs, expiry) {
            apply_ko_div_jump(expiry, expiry, amt, &mut u);
        }

        let bc_lo_closure = |t: f64| ko_boundary_at(barrier_lo.unwrap(), t);
        let bc_hi_closure = |t: f64| ko_boundary_at(barrier_hi.unwrap(), t);
        let bc_lo_ref: Option<&dyn Fn(f64) -> f64> =
            barrier_lo.map(|_| &bc_lo_closure as &dyn Fn(f64) -> f64);
        let bc_hi_ref: Option<&dyn Fn(f64) -> f64> =
            barrier_hi.map(|_| &bc_hi_closure as &dyn Fn(f64) -> f64);

        let mut stepper = BsStepper::new(process, self.scheme, grid.nodes.len());
        let mut prev_u = u.clone();
        let mut last_dt = 0.0;

        for &(t_from, t_to, is_damp) in &steps {
            last_dt = t_from - t_to;
            prev_u.copy_from_slice(&u);
            stepper.step(
                &mut u,
                &grid,
                &s_nodes,
                (t_from, t_to, is_damp),
                bc_lo_ref,
                bc_hi_ref,
            )?;

            let cash = dividend_at(&divs, t_to);
            if t_to > 0.
                && (cash.is_none() || matches!(exercise, FdExerciseStyle::American))
                && is_exercise_active_at(exercise, american_start, t_to, expiry)
            {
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

            if let Some(amt) = cash {
                apply_ko_div_jump(t_to, t_to, amt, &mut u);
            }
        }

        let floor = is_exercise_active_at(exercise, american_start, 0.0, expiry)
            .then(|| expiry_intrinsic(spot, strike, option_type));
        stepper.finish(
            extract_1d_valuation_with_floor(&grid, &u, &prev_u, last_dt, spot, floor),
            (spot, expiry),
            (barrier_lo, barrier_hi),
            Claim::Option {
                strike,
                kind: option_type,
                knock_in: false,
            },
            (rebate, rebate_timing),
            divs.is_empty() && matches!(exercise, FdExerciseStyle::European),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_two_pass_knock_in(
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
        divs: Vec<(f64, f64)>,
        process: &FdBsProcessSpec,
    ) -> Result<FdValuation, PdeError> {
        // Shared time steps across Pass 1 (active vanilla) and Pass 2 (inactive knock-in).
        let steps = self.time_steps(expiry, process, exercise, american_start, &divs);

        // Pass 1: Active dividend-adjusted vanilla option on widened mesher covering
        // both barriers and post-dividend shifted spots `barrier_lo - D`.
        let mut active_grid = build_bs_mesher(
            self.nx,
            spot,
            strike,
            expiry,
            process,
            &divs,
            None,
            None,
            Some((strike, 0.1)),
        )?;
        let x_min_0 = active_grid.nodes[0];
        let x_max_0 = active_grid.nodes[active_grid.nodes.len() - 1];
        let margin = 0.1 * (x_max_0 - x_min_0);
        let mut lowest_needed = x_min_0 + margin;
        if let Some(blo) = barrier_lo {
            lowest_needed = lowest_needed.min(blo.ln());
            for &(_, amt) in &divs {
                let post = (blo - amt).max(blo * 1e-3).max(f64::MIN_POSITIVE);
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
                &divs,
                Some(x_min_0.min(lowest_needed - margin)),
                Some(x_max_0.max(highest_needed + margin)),
                Some((strike, 0.1)),
            )?;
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

        let history =
            |b: f64, times| FdmPointHistoryCondition::new(active_grid.nodes.clone(), b.ln(), times);
        let mut ex_lo_hist = barrier_lo
            .map(|b| history(b, divs.iter().map(|&(td, _)| td).collect()))
            .transpose()?;
        let mut cum_lo_hist = barrier_lo.map(|b| history(b, vec![])).transpose()?;
        let mut ex_hi_hist = barrier_hi.map(|b| history(b, vec![])).transpose()?;
        let mut cum_hi_hist = barrier_hi.map(|b| history(b, vec![])).transpose()?;

        let record_active = |t: f64,
                             state: &mut [f64],
                             ex_lo: &mut Option<FdmPointHistoryCondition>,
                             cum_lo: &mut Option<FdmPointHistoryCondition>,
                             ex_hi: &mut Option<FdmPointHistoryCondition>,
                             cum_hi: &mut Option<FdmPointHistoryCondition>|
         -> Result<(), PdeError> {
            let active = is_exercise_active_at(exercise, american_start, t, expiry);
            let cash = dividend_at(&divs, t);
            if active && (cash.is_none() || matches!(exercise, FdExerciseStyle::American)) {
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
            if let Some(amt) = cash {
                apply_dividend(&active_spots, state, amt);
                if active {
                    for i in 0..nx_act {
                        state[i] = state[i].max(intrinsic_act[i]);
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

        let mut stepper = BsStepper::new(process, self.scheme, active_grid.nodes.len());
        for &(t_from, t_to, is_damp) in &steps {
            stepper.step(
                &mut u_act,
                &active_grid,
                &active_spots,
                (t_from, t_to, is_damp),
                None,
                None,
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
            &divs,
            barrier_lo.map(f64::ln),
            barrier_hi.map(f64::ln),
            None,
        )?;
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
            if let Some(amt) = dividend_at(&divs, t) {
                apply_dividend(&inactive_spots, state, amt);
                if let (Some(blo), Some(ex_lo)) = (barrier_lo, &ex_lo_hist) {
                    let active_slice = ex_lo.solution_at(t)?;
                    let new_right = exercise.bermudan_dates().contains(&t);
                    for i in 0..nx_in {
                        let ex_spot = (inactive_spots[i] - amt).max(0.);
                        if ex_spot <= blo {
                            let target = ex_spot.max(active_spots[0]);
                            state[i] = linear_interp_clamped(&active_spots, active_slice, target);
                            if new_right {
                                state[i] =
                                    state[i].max(plain_intrinsic(ex_spot, strike, option_type));
                            }
                        }
                    }
                }
                if let Some(cum_lo) = &cum_lo_hist {
                    state[0] = cum_lo.value_at(t)?;
                }
                if let Some(cum_hi) = &cum_hi_hist {
                    state[nx_in - 1] = cum_hi.value_at(t)?;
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

        let mut prev_in = u_in.clone();
        let mut last_dt = 0.0;

        for &(t_from, t_to, is_damp) in &steps {
            last_dt = t_from - t_to;
            prev_in.copy_from_slice(&u_in);
            stepper.step(
                &mut u_in,
                &inactive_grid,
                &inactive_spots,
                (t_from, t_to, is_damp),
                bc_lo_ref,
                bc_hi_ref,
            )?;
            apply_knock_in_condition(t_to, &mut u_in)?;
        }

        stepper.finish(
            extract_1d_valuation(&inactive_grid, &u_in, &prev_in, last_dt, spot),
            (spot, expiry),
            (barrier_lo, barrier_hi),
            Claim::Option {
                strike,
                kind: option_type,
                knock_in: true,
            },
            (rebate, rebate_timing),
            divs.is_empty() && matches!(exercise, FdExerciseStyle::European),
        )
    }
}

fn validate_barrier(
    spot: f64,
    strike: f64,
    lo: Option<f64>,
    hi: Option<f64>,
    rebate: f64,
    expiry: f64,
) -> Result<(), PdeError> {
    if ![spot, strike, rebate, expiry].iter().all(|v| v.is_finite())
        || spot <= 0.0
        || strike <= 0.0
        || expiry < 0.0
        || [lo, hi]
            .into_iter()
            .flatten()
            .any(|b| !b.is_finite() || b <= 0.0)
        || matches!((lo, hi), (Some(l), Some(h)) if l >= h)
    {
        return Err(PdeError::InvalidParameters("invalid barrier inputs"));
    }
    Ok(())
}

impl FdRebatePayoffMode {
    fn payoffs(
        self,
        rebate: f64,
        timing: FdRebateTiming,
        discount_to_expiry: impl Fn(f64) -> f64,
    ) -> (impl Fn(f64) -> f64, f64) {
        let on_hit = move |t| match (self, timing) {
            (Self::PayAtExpiryIfNoHit, _) => 0.0,
            (_, FdRebateTiming::RebateAtHit) => rebate,
            (_, FdRebateTiming::RebateAtExpiry) => rebate * discount_to_expiry(t),
        };
        let on_survival = if self == Self::PayAtHit { 0.0 } else { rebate };
        (on_hit, on_survival)
    }
}

fn resolved_rebate(
    (spot, ex): (f64, f64),
    expiry: f64,
    bounds: (Option<f64>, Option<f64>),
    on_hit: &impl Fn(f64) -> f64,
    on_survival: f64,
    (timing, rate, df): (FdRebateTiming, f64, f64),
) -> Option<FdValuation> {
    if touches(spot, bounds) || touches(ex, bounds) {
        Some(timing.cash_value(on_hit(0.), expiry, rate))
    } else if expiry == 0. || ex == 0. {
        Some(FdRebateTiming::RebateAtExpiry.cash_value(on_survival * df, expiry, rate))
    } else {
        None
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
        let (lo_bar, hi_bar) = single_bounds(spec.barrier, spec.barrier_type);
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
        validate_barrier(spot, strike, barrier_lo, barrier_hi, rebate, expiry)?;
        validate_bs_grid(self.nt, self.nx)?;
        let mut divs = coalesce_dividends(cash_dividends, expiry)?;
        let ex = detach_today(spot, &mut divs);
        let df_t = process.discount_r(expiry);
        let (hit_val_at, survival_payoff) = self.mode.payoffs(rebate, rebate_timing, |t| {
            df_t / process.discount_r(t).max(1e-300)
        });
        if let Some(value) = resolved_rebate(
            (spot, ex),
            expiry,
            (barrier_lo, barrier_hi),
            &hit_val_at,
            survival_payoff,
            (
                rebate_timing,
                process.forward_rate_r(0., process.first_interval(expiry)),
                df_t,
            ),
        ) {
            return finite_valuation(value);
        }
        let spot = ex;
        transport::resolve(
            spot,
            expiry,
            process
                .flat_coefficients(expiry)
                .filter(|_| divs.is_empty()),
            (self.nx, None),
            (barrier_lo, barrier_hi),
            Claim::Rebate(self.mode),
            rebate,
            rebate_timing,
            || {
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
                )?;
                let nx = grid.nodes.len();
                let s_nodes: Vec<f64> = grid.nodes.iter().map(|&x| x.exp()).collect();
                let mut u = vec![survival_payoff; nx];
                if barrier_lo.is_some() {
                    u[0] = hit_val_at(expiry);
                }
                if barrier_hi.is_some() {
                    u[nx - 1] = hit_val_at(expiry);
                }

                let steps = dividend_steps(
                    expiry,
                    self.nt,
                    effective_damping(self.scheme, self.damping_steps),
                    process.curve_knots.clone(),
                    &divs,
                );

                if let Some(amt) = dividend_at(&divs, expiry) {
                    apply_dividend(&s_nodes, &mut u, amt);
                    if barrier_lo.is_some() {
                        u[0] = hit_val_at(expiry);
                    }
                    if barrier_hi.is_some() {
                        u[nx - 1] = hit_val_at(expiry);
                    }
                }

                let bc_lo_ref: Option<&dyn Fn(f64) -> f64> =
                    barrier_lo.map(|_| &hit_val_at as &dyn Fn(f64) -> f64);
                let bc_hi_ref: Option<&dyn Fn(f64) -> f64> =
                    barrier_hi.map(|_| &hit_val_at as &dyn Fn(f64) -> f64);

                let mut stepper = BsStepper::new(process, self.scheme, grid.nodes.len());
                let mut prev_u = u.clone();
                let mut last_dt = 0.0;

                for &(t_from, t_to, is_damp) in &steps {
                    last_dt = t_from - t_to;
                    prev_u.copy_from_slice(&u);
                    stepper.step(
                        &mut u,
                        &grid,
                        &s_nodes,
                        (t_from, t_to, is_damp),
                        bc_lo_ref,
                        bc_hi_ref,
                    )?;
                    if let Some(amt) = dividend_at(&divs, t_to) {
                        apply_dividend(&s_nodes, &mut u, amt);
                        if barrier_lo.is_some() {
                            u[0] = hit_val_at(t_to);
                        }
                        if barrier_hi.is_some() {
                            u[nx - 1] = hit_val_at(t_to);
                        }
                    }
                }

                stepper.finish(
                    extract_1d_valuation(&grid, &u, &prev_u, last_dt, spot),
                    (spot, expiry),
                    (barrier_lo, barrier_hi),
                    Claim::Rebate(self.mode),
                    (rebate, rebate_timing),
                    divs.is_empty(),
                )
            },
        )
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
    /// Optional finite, nonnegative leverage $L(t, S)$ (`None` means $L \equiv 1$).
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
        if bates.lambda != 0. {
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

    fn leverage_at(&self, t: f64, s: f64) -> Result<f64, PdeError> {
        let l = self.leverage.as_ref().map_or(1., |f| f(t, s));
        if !l.is_finite() || l < 0. {
            return Err(PdeError::InvalidParameters("invalid Heston leverage"));
        }
        Ok(l)
    }

    fn flat_coefficients(&self, nt: usize, nx: usize, nv: usize) -> Option<(f64, f64, f64)> {
        // Invalid grids still go through the checked rollback. Already
        // settled claims do not require a grid.
        validate_heston_grid(nt, nx, nv).ok()?;
        let p = self.heston;
        (self.leverage.is_none()
            && (p.kappa == 0. || p.v0 == p.theta)
            && (p.v0 == 0. || p.sigma_v == 0. || self.mixing_factor == 0.))
            .then_some((self.rate, self.div, p.v0))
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
            || !(p.sigma_v * self.mixing_factor).is_finite()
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

fn validate_heston_grid(nt: usize, nx: usize, nv: usize) -> Result<usize, PdeError> {
    if nx < 11 || nv < 3 || nt < 2 {
        return Err(PdeError::InvalidGrid);
    }
    checked_grid_size(nt, nx, nv)
}

#[allow(clippy::too_many_arguments)]
fn solve_heston_2d_core(
    spot: f64,
    strike_ref: f64,
    barrier_lo: Option<f64>,
    barrier_hi: Option<f64>,
    claim: Claim,
    rebate: f64,
    timing: FdRebateTiming,
    expiry: f64,
    divs: &[(f64, f64)],
    model: &FdHestonModelSpec,
    nt: usize,
    nx_req: usize,
    nv_req: usize,
    damping_steps: usize,
    scheme: AdiScheme,
) -> Result<FdValuation, PdeError> {
    validate_heston_grid(nt, nx_req, nv_req)?;
    model.validate()?;
    let p = HestonParams {
        sigma_v: model.heston.sigma_v * model.mixing_factor,
        ..model.heston
    };
    let vg = heston_variance_grid(&p, expiry, nv_req)?;
    let nv = vg.nodes.len();
    let n2 = nv * nx_req;
    let vol_est = mean_variance(&p, 0., expiry).sqrt() * model.leverage_at(0., spot)?;
    let bs_helper = FdBsProcessSpec::flat(
        model.rate,
        model.div,
        if vol_est > 0. { vol_est } else { 0.05 },
    )?;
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
    )?;
    let nx = xg.nodes.len();
    let s_nodes: Vec<f64> = xg.nodes.iter().map(|&x| x.exp()).collect();

    let mode = match claim {
        Claim::Rebate(mode) => mode,
        Claim::Option { .. } => FdRebatePayoffMode::PayAtHit,
    };
    let (on_hit, survival) = mode.payoffs(rebate, timing, |t| (-model.rate * (expiry - t)).exp());
    let mut u = match claim {
        Claim::Option { strike, kind, .. } => {
            build_log_spot_cell_averaged_payoff(&xg.nodes, &s_nodes, strike, kind.is_call(), nv).0
        }
        Claim::Rebate(_) => vec![survival; n2],
    };
    let pin = |state: &mut [f64], t: f64| {
        if barrier_lo.is_some() {
            state[..nv].fill(on_hit(t));
        }
        if barrier_hi.is_some() {
            state[(nx - 1) * nv..].fill(on_hit(t));
        }
    };
    pin(&mut u, expiry);
    let steps = dividend_steps(expiry, nt, damping_steps, Vec::new(), divs);
    let apply_div_2d = |t_div: f64, t_bc: f64, state: &mut [f64]| {
        if let Some(amt) = dividend_at(divs, t_div) {
            apply_dividend(&s_nodes, state, amt);
            pin(state, t_bc);
        }
    };
    apply_div_2d(expiry, expiry, &mut u);

    let half_r = 0.5 * model.rate;
    let op_v = cir_backward(&vg.nodes, p.kappa, p.theta, p.sigma_v, half_r);
    let dir_lo = barrier_lo.is_some();
    let dir_hi = barrier_hi.is_some();
    let rho_sv = p.rho * p.sigma_v;

    let mut lev_slice = vec![1.0; nx];
    let mut ops_x: Vec<TridiagOp1D<f64>> = (0..nv).map(|_| TridiagOp1D::new(nx)).collect();
    let mut col_rhs = vec![0.0; nx];
    let mut col_sol = vec![0.0; nx];
    let mut c_scratch_x = vec![0.0; nx];
    let mut c_scratch_v = vec![0.0; nv];

    let mut adi = AdiWorkspace2D::new(n2);
    let hv_theta = adi_theta(scheme);
    let mut range = VarianceRange::default();
    let mut prev_u = u.clone();
    let mut last_dt = 0.0;

    for &(t_from, t_to, is_damp) in &steps {
        let h = t_from - t_to;
        last_dt = h;
        prev_u.copy_from_slice(&u);

        let t_mid = 0.5 * (t_from + t_to);
        if model.leverage.is_some() {
            for i in 0..nx {
                lev_slice[i] = model.leverage_at(t_mid, s_nodes[i])?;
            }
        }

        for (j, op) in ops_x.iter_mut().enumerate() {
            let vj = if nv == 1 {
                mean_variance(&p, t_to, h)
            } else {
                vg.nodes[j]
            };
            range.include(fill_stock_operator(
                op,
                &xg,
                &s_nodes,
                model.rate - model.div,
                half_r,
                (dir_lo, dir_hi),
                |i| Ok(vj * lev_slice[i] * lev_slice[i]),
            )?);
        }

        let b_lo_to = barrier_lo.map(|_| on_hit(t_to));
        let b_hi_to = barrier_hi.map(|_| on_hit(t_to));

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
                    out[(nx - 1) * nv..].fill(bhi);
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

    // Interpolate at the initial variance first. Use the same smooth
    // stock interpolant as the one-dimensional barrier solver.
    let at_variance = |u: &[f64]| -> Vec<f64> {
        u.chunks_exact(nv)
            .map(|row| {
                if nv == 1 {
                    row[0]
                } else {
                    lagrange_1d_jet(&vg.nodes, row, p.v0).0
                }
            })
            .collect()
    };
    let grid_value = || {
        finite_valuation(extract_1d_valuation(
            &xg,
            &at_variance(&u),
            &at_variance(&prev_u),
            last_dt,
            spot,
        ))
    };
    if model.leverage.is_some() && range.min == range.max && divs.is_empty() {
        transport::resolve(
            spot,
            expiry,
            Some((model.rate, model.div, range.min)),
            (nx, Some(vol_est)),
            (barrier_lo, barrier_hi),
            claim,
            rebate,
            timing,
            grid_value,
        )
    } else {
        grid_value()
    }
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
            let ex = (spot - dividend_at(&divs, 0.).unwrap_or(0.)).max(0.);
            return Ok(expiry_intrinsic(ex, strike, option_type));
        }
        model.validate()?;
        if dividend_at(&divs, 0.).is_some_and(|d| d >= spot) {
            let pv = plain_intrinsic(0., strike, option_type) * (-model.rate * expiry).exp();
            return finite_valuation(
                FdRebateTiming::RebateAtExpiry.cash_value(pv, expiry, model.rate),
            );
        }
        let flat = model
            .flat_coefficients(self.nt, self.nx, self.nv)
            .filter(|_| divs.is_empty());
        transport::resolve(
            spot,
            expiry,
            flat,
            (self.nx, None),
            (None, None),
            Claim::Option {
                strike,
                kind: option_type,
                knock_in: false,
            },
            0.,
            FdRebateTiming::RebateAtHit,
            || self.rollback_vanilla(spot, strike, option_type, expiry, &divs, model),
        )
    }

    fn rollback_vanilla(
        &self,
        spot: f64,
        strike: f64,
        option_type: OptionType,
        expiry: f64,
        divs: &[(f64, f64)],
        model: &FdHestonModelSpec,
    ) -> Result<FdValuation, PdeError> {
        solve_heston_2d_core(
            spot,
            strike,
            None,
            None,
            Claim::Option {
                strike,
                kind: option_type,
                knock_in: false,
            },
            0.,
            FdRebateTiming::RebateAtHit,
            expiry,
            divs,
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
        self.price_option(
            BarrierOption {
                spot: spec.spot,
                strike: spec.strike,
                bounds: single_bounds(spec.barrier, spec.barrier_type),
                rebate: spec.rebate,
                timing: spec.rebate_timing,
                option_type: spec.option_type,
                knock_in: matches!(spec.barrier_type, BarrierType::UpIn | BarrierType::DownIn),
                expiry: spec.expiry,
                cash: &spec.cash_dividends,
            },
            &spec.model,
        )
    }

    fn price_option(
        &self,
        option: BarrierOption<'_>,
        model: &FdHestonModelSpec,
    ) -> Result<FdValuation, PdeError> {
        model.validate()?;
        let BarrierOption {
            strike,
            bounds: (lo, hi),
            rebate,
            timing,
            option_type,
            knock_in,
            expiry,
            ..
        } = option;
        let vanilla = |spot, cash: &[(f64, f64)]| {
            if spot == 0. {
                let pv = plain_intrinsic(0., strike, option_type) * (-model.rate * expiry).exp();
                return finite_valuation(
                    FdRebateTiming::RebateAtExpiry.cash_value(pv, expiry, model.rate),
                );
            }
            self.price_vanilla(spot, strike, option_type, expiry, cash, model)
        };
        let coeff = model.flat_coefficients(self.nt, self.nx, self.nv);
        option.price(
            false,
            ((-model.rate * expiry).exp(), model.rate),
            self.nx,
            coeff,
            vanilla,
            |spot, divs| {
                let active = knock_in
                    .then(|| self.rollback_vanilla(spot, strike, option_type, expiry, &divs, model))
                    .transpose()?;
                let ko = solve_heston_2d_core(
                    spot,
                    strike,
                    lo,
                    hi,
                    Claim::Option {
                        strike,
                        kind: option_type,
                        knock_in: false,
                    },
                    if knock_in { 0. } else { rebate },
                    timing,
                    expiry,
                    &divs,
                    model,
                    self.nt,
                    self.nx,
                    self.nv,
                    self.damping_steps,
                    self.scheme,
                )?;
                let Some(v) = active else {
                    return Ok(ko);
                };
                // KI = vanilla - KO with zero rebate + survival rebate.
                let reb = if rebate != 0. {
                    FdHestonRebateEngine {
                        nt: self.nt,
                        nx: self.nx,
                        nv: self.nv,
                        damping_steps: self.damping_steps,
                        scheme: self.scheme,
                        mode: FdRebatePayoffMode::PayAtExpiryIfNoHit,
                    }
                    .solve_rebate_heston(
                        spot, strike, lo, hi, rebate, timing, expiry, &divs, model,
                    )?
                } else {
                    FdValuation {
                        price: 0.,
                        delta: 0.,
                        gamma: 0.,
                        theta: 0.,
                    }
                };
                Ok(FdValuation {
                    price: v.price - ko.price + reb.price,
                    delta: v.delta - ko.delta + reb.delta,
                    gamma: v.gamma - ko.gamma + reb.gamma,
                    theta: v.theta - ko.theta + reb.theta,
                })
            },
        )
    }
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
        FdHestonBarrierEngine::new(self.nt, self.nx, self.nv, self.damping_steps, self.scheme)
            .price_option(
                BarrierOption {
                    spot: spec.spot,
                    strike: spec.strike,
                    bounds: (Some(spec.barrier_lo), Some(spec.barrier_hi)),
                    rebate: spec.rebate,
                    timing: spec.rebate_timing,
                    option_type: spec.option_type,
                    knock_in: spec.barrier_type == FdDoubleBarrierType::KnockIn,
                    expiry: spec.expiry,
                    cash: &spec.cash_dividends,
                },
                &spec.model,
            )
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
        let (lo_bar, hi_bar) = single_bounds(spec.barrier, spec.barrier_type);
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
        validate_barrier(spot, strike, barrier_lo, barrier_hi, rebate, expiry)?;
        model.validate()?;
        let mut divs = coalesce_dividends(cash_dividends, expiry)?;
        let ex = detach_today(spot, &mut divs);
        let (hit_val_at, survival_payoff) = self.mode.payoffs(rebate, rebate_timing, |t| {
            (-model.rate * (expiry - t).max(0.0)).exp()
        });
        if let Some(value) = resolved_rebate(
            (spot, ex),
            expiry,
            (barrier_lo, barrier_hi),
            &hit_val_at,
            survival_payoff,
            (rebate_timing, model.rate, (-model.rate * expiry).exp()),
        ) {
            return finite_valuation(value);
        }
        let coeff = model
            .flat_coefficients(self.nt, self.nx, self.nv)
            .filter(|_| divs.is_empty());
        let spot = ex;
        transport::resolve(
            spot,
            expiry,
            coeff,
            (self.nx, None),
            (barrier_lo, barrier_hi),
            Claim::Rebate(self.mode),
            rebate,
            rebate_timing,
            || {
                solve_heston_2d_core(
                    spot,
                    strike,
                    barrier_lo,
                    barrier_hi,
                    Claim::Rebate(self.mode),
                    rebate,
                    rebate_timing,
                    expiry,
                    &divs,
                    model,
                    self.nt,
                    self.nx,
                    self.nv,
                    self.damping_steps,
                    self.scheme,
                )
            },
        )
    }
}
