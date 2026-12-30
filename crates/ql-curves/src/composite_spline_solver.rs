//! Hybrid composite log-discount B-spline + central-bank step + turn-window
//! multi-curve and FX/XCCY global solver with chained 2nd-order adjoint IFT.
//!
//! References:
//! - Darbyshire, S. *Pricing and Trading Interest Rate Derivatives* (`rateslib`
//!   log-discount `PPSpline` / hybrid composite curves and global curve solver).
//! - Andersen, L. & Piterbarg, V. *Interest Rate Modeling*, Vol. I, Ch. 6
//!   (multi-curve OIS/IBOR, FX forwards, constant-notional and MtM-resetting
//!   cross-currency basis swaps, and quote sensitivity Jacobians/Hessians).

use crate::{
    curves::YieldTermStructure,
    multicurve_system::{normalized_curve_weights, positive_loss_hessian},
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_math::sample_moments::{OrderedRiskSum, OrderedSum};
use ql_time::{Date, DayCounter};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::OnceLock;
use thiserror::Error;

/// Errors returned by composite log-discount curve construction, staged
/// multi-curve solving, and chained implicit-function sensitivity evaluation.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum CompositeSolverError {
    /// Invalid or unsorted B-spline knot specification.
    #[error("invalid spline knots: {0}")]
    InvalidKnots(String),
    /// Invalid or unsorted central-bank meeting jump times.
    #[error("invalid meeting times: {0}")]
    InvalidMeetingTimes(String),
    /// Invalid overnight/repo/FX turn window `[start, end]`.
    #[error("invalid turn window [{start}, {end}]: {reason}")]
    InvalidTurnWindow {
        /// Window start time in year fractions.
        start: f64,
        /// Window end time in year fractions.
        end: f64,
        /// Diagnostic failure reason.
        reason: String,
    },
    /// Invalid calibration instrument specification.
    #[error("invalid instrument specification: {0}")]
    InvalidInstrument(String),
    /// Invalid curve template, stage layout, or solver configuration.
    #[error("invalid stage specification: {0}")]
    InvalidStageConfig(String),
    /// Cycle detected in the stage dependency graph.
    #[error("cyclic stage dependency detected in multi-curve DAG")]
    CyclicStageDependency,
    /// Rank-deficient stage/global system or a nonpositive stage loss Hessian.
    #[error("singular or indefinite curve system in stage '{stage}'")]
    SingularSystem {
        /// Name of the failing stage.
        stage: String,
    },
    /// Stage solver failed to reach the requested first-order optimality tolerance.
    #[error(
        "solver failed to converge in stage '{stage}' (optimality inf-norm {optimality_norm:.3e} > {tol:.3e})"
    )]
    ConvergenceFailure {
        /// Name of the non-convergent stage.
        stage: String,
        /// Final infinity norm of the optimality residual.
        optimality_norm: f64,
        /// Target optimality tolerance.
        tol: f64,
    },
    /// Non-finite numerical value encountered in inputs or intermediate state.
    #[error("non-finite value encountered in {0}")]
    NonFiniteValue(String),
}

/// Quarter-end or year-end overnight repo/FX turn window `[start, end]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnWindowSpec {
    /// Window start time in year fractions (`start >= 0`).
    pub start: f64,
    /// Window end time in year fractions (`end > start`).
    pub end: f64,
}

impl TurnWindowSpec {
    /// Construct a turn window after validating `0 <= start < end` and finiteness.
    pub fn try_new(start: f64, end: f64) -> Result<Self, CompositeSolverError> {
        let spec = Self { start, end };
        spec.validate()?;
        Ok(spec)
    }

    /// Construct a turn window, panicking if `try_new` rejects `(start, end)`.
    pub fn new(start: f64, end: f64) -> Self {
        Self::try_new(start, end).expect("valid turn window")
    }

    /// Validate that `start` and `end` are finite with `0.0 <= start < end`.
    pub fn validate(&self) -> Result<(), CompositeSolverError> {
        if !self.start.is_finite() || !self.end.is_finite() {
            return Err(CompositeSolverError::InvalidTurnWindow {
                start: self.start,
                end: self.end,
                reason: "turn boundaries must be finite".into(),
            });
        }
        if self.start < 0.0 {
            return Err(CompositeSolverError::InvalidTurnWindow {
                start: self.start,
                end: self.end,
                reason: "turn start must be non-negative".into(),
            });
        }
        if self.end <= self.start {
            return Err(CompositeSolverError::InvalidTurnWindow {
                start: self.start,
                end: self.end,
                reason: "turn end must be strictly greater than start".into(),
            });
        }
        Ok(())
    }

    #[inline]
    fn integrated_exposure(&self, t: f64) -> f64 {
        if t <= self.start {
            0.0
        } else {
            (t.min(self.end) - t.min(self.start)).max(0.0)
        }
    }

    #[inline]
    fn active_indicator(&self, t: f64) -> f64 {
        if t >= self.start && t < self.end {
            1.0
        } else {
            0.0
        }
    }
}

/// Active span index `mu` in `3..=m_b` for a clamped order-4 knot vector on `[0, t_max]`.
#[inline]
fn find_clamped_cubic_span(clamped_knots: &[f64], m_b: usize, t: f64) -> usize {
    if t <= 0.0 {
        return 3;
    }
    let t_max = clamped_knots[m_b + 1];
    if t >= t_max {
        return m_b;
    }
    // Interior knots are strictly increasing: clamped_knots[3] < clamped_knots[4] < ... < clamped_knots[m_b + 1].
    let rel = clamped_knots[3..=m_b + 1]
        .partition_point(|&k| k <= t)
        .saturating_sub(1);
    (3 + rel).min(m_b)
}

// Cox-de Boor recurrence on the active interval. Divide distances by
// knot widths before multiplying, including on subnormal spans.
#[inline]
fn local_basis(u: &[f64], mu: usize, t: f64, degree: usize) -> [f64; 4] {
    let mut b = [1., 0., 0., 0.];
    for d in 1..=degree {
        let mut carry = 0.;
        for r in 0..d {
            let lo = u[mu + 1 - d + r];
            let hi = u[mu + 1 + r];
            let old = b[r];
            b[r] = carry + old * ((hi - t) / (hi - lo));
            carry = old * ((t - lo) / (hi - lo));
        }
        b[d] = carry;
    }
    b
}

// Differentiate the basis by expanding only the required lower degree.
#[inline]
fn cubic_basis(u: &[f64], mu: usize, t: f64, order: usize) -> [f64; 4] {
    let mut b = local_basis(u, mu, t, 3 - order);
    for d in 4 - order..=3 {
        let mut carry = 0.;
        for r in 0..d {
            let value = d as f64 * b[r] / (u[mu + 1 + r] - u[mu + 1 - d + r]);
            b[r] = carry - value;
            carry = value;
        }
        b[d] = carry;
    }
    b
}

fn greville(u: &[f64], j: usize) -> f64 {
    let (a, b, c) = (u[j + 1], u[j + 2], u[j + 3]);
    let sum = a + b + c;
    if sum.is_finite() {
        sum / 3.
    } else {
        a + (b - a).midpoint(c - a) * (2. / 3.)
    }
}

fn build_clamped_knot_vector(
    t_max: f64,
    interior_knots: &[f64],
) -> Result<Vec<f64>, CompositeSolverError> {
    if !t_max.is_finite() || t_max <= 0.0 {
        return Err(CompositeSolverError::InvalidKnots(
            "t_max must be finite and strictly positive".into(),
        ));
    }
    if interior_knots
        .iter()
        .any(|&xi| !xi.is_finite() || xi <= 0.0 || xi >= t_max)
    {
        return Err(CompositeSolverError::InvalidKnots(
            "interior knots must be finite and strictly inside (0, t_max)".into(),
        ));
    }
    if interior_knots.windows(2).any(|w| w[1] <= w[0]) {
        return Err(CompositeSolverError::InvalidKnots(
            "interior knots must be strictly increasing".into(),
        ));
    }
    let mut knots = Vec::with_capacity(interior_knots.len() + 8);
    knots.extend_from_slice(&[0.0; 4]);
    knots.extend_from_slice(interior_knots);
    knots.extend_from_slice(&[t_max; 4]);
    Ok(knots)
}

/// Clamped cubic Cox-de Boor B-spline (order `k = 4`, degree `3`) for log-discount
/// factors on `[0, t_max]` with `c_0 = 0` fixed (`D(0) = 1`) and linear log-discount
/// extrapolation beyond `t_max`.
#[derive(Debug, Clone, PartialEq)]
pub struct LogDfBSpline<T: Real = f64> {
    clamped_knots: Vec<f64>,
    t_max: f64,
    coeffs: Vec<T>,
}

impl<T: Real> LogDfBSpline<T> {
    /// Construct a clamped cubic log-discount B-spline from `t_max`, simple interior
    /// knots in `(0, t_max)`, and free basis coefficients `c_1 .. c_{m_b}` (`m_b = r + 3`).
    pub fn try_new(
        t_max: f64,
        interior_knots: &[f64],
        coeffs: Vec<T>,
    ) -> Result<Self, CompositeSolverError> {
        let clamped_knots = build_clamped_knot_vector(t_max, interior_knots)?;
        let m_b = interior_knots.len() + 3;
        if coeffs.len() != m_b {
            return Err(CompositeSolverError::InvalidKnots(format!(
                "expected {m_b} free B-spline coefficients, got {}",
                coeffs.len()
            )));
        }
        if coeffs.iter().any(|c| !c.all_lanes_finite()) {
            return Err(CompositeSolverError::NonFiniteValue(
                "B-spline coefficients".into(),
            ));
        }
        Ok(Self {
            clamped_knots,
            t_max,
            coeffs,
        })
    }

    /// Construct a clamped cubic log-discount B-spline, panicking on invalid inputs.
    pub fn new(t_max: f64, interior_knots: &[f64], coeffs: Vec<T>) -> Self {
        Self::try_new(t_max, interior_knots, coeffs).expect("valid LogDfBSpline specification")
    }

    /// Construct directly from a full clamped knot vector with 4-fold boundary knots
    /// at `0.0` and `t_max` and strictly increasing interior simple knots.
    pub fn try_from_clamped_knots(
        clamped_knots: Vec<f64>,
        coeffs: Vec<T>,
    ) -> Result<Self, CompositeSolverError> {
        if clamped_knots.len() < 8 {
            return Err(CompositeSolverError::InvalidKnots(
                "clamped order-4 knot vector requires at least 8 knots".into(),
            ));
        }
        if clamped_knots.iter().any(|k| !k.is_finite()) {
            return Err(CompositeSolverError::InvalidKnots(
                "knot values must be finite".into(),
            ));
        }
        let n_knots = clamped_knots.len();
        let t_max = clamped_knots[n_knots - 1];
        if clamped_knots[..4].iter().any(|&k| k != 0.0) {
            return Err(CompositeSolverError::InvalidKnots(
                "first four clamped knots must equal 0.0".into(),
            ));
        }
        if t_max <= 0.0
            || clamped_knots[n_knots - 4..]
                .iter()
                .any(|&k| (k - t_max).abs() > 0.0)
        {
            return Err(CompositeSolverError::InvalidKnots(
                "last four clamped knots must equal a positive t_max".into(),
            ));
        }
        let interior = &clamped_knots[4..n_knots - 4];
        Self::try_new(t_max, interior, coeffs)
    }

    /// Full clamped knot vector `[0, 0, 0, 0, xi_1, ..., xi_r, t_max, t_max, t_max, t_max]`.
    pub fn clamped_knots(&self) -> &[f64] {
        &self.clamped_knots
    }

    /// Simple interior knots `(xi_1, ..., xi_r)` inside `(0, t_max)`.
    pub fn interior_knots(&self) -> &[f64] {
        &self.clamped_knots[4..self.clamped_knots.len() - 4]
    }

    /// Right boundary horizon `T_max`.
    pub fn t_max(&self) -> f64 {
        self.t_max
    }

    /// Number of free B-spline coefficients `m_b` (`c_1 .. c_{m_b}`, with `c_0 = 0` fixed).
    pub fn num_free_coeffs(&self) -> usize {
        self.coeffs.len()
    }

    /// Free B-spline coefficients `c_1 .. c_{m_b}`.
    pub fn coeffs(&self) -> &[T] {
        &self.coeffs
    }

    /// Greville abscissae `t^*_j = (t_{j+1} + t_{j+2} + t_{j+3}) / 3` for `j = 1..=m_b`.
    ///
    /// By Marsden's identity, `c_j = -r * t^*_j` reproduces the exact flat-forward
    /// log-discount `-r * t` across all `t >= 0`.
    pub fn greville_abscissae(&self) -> Vec<f64> {
        let m_b = self.coeffs.len();
        (1..=m_b)
            .map(|j| greville(&self.clamped_knots, j))
            .collect()
    }

    #[inline]
    fn active_basis(&self, t: f64, order: usize) -> (usize, [f64; 4]) {
        let m = self.coeffs.len();
        if t > self.t_max {
            let width = self.t_max - self.clamped_knots[m];
            let row = match order {
                0 => {
                    let w = 3. * ((t - self.t_max) / width);
                    [0., 0., -w, 1. + w]
                }
                1 => [0., 0., -3. / width, 3. / width],
                _ => [0.; 4],
            };
            return (m - 3, row);
        }
        let t = t.max(0.);
        let mu = find_clamped_cubic_span(&self.clamped_knots, m, t);
        (mu - 3, cubic_basis(&self.clamped_knots, mu, t, order))
    }

    /// Evaluate all `m_b + 1` order-4 B-spline basis functions `[B_{0,4}(t), ..., B_{m_b,4}(t)]`,
    /// satisfying partition of unity `sum_{j=0}^{m_b} B_{j,4}(t) == 1`.
    pub fn basis_all(&self, t: f64) -> Vec<f64> {
        let mut out = vec![0.; self.coeffs.len() + 1];
        let (first, row) = self.active_basis(t, 0);
        out[first..first + 4].copy_from_slice(&row);
        out
    }

    /// Evaluate the `m_b` free basis functions `[B_{1,4}(t), ..., B_{m_b,4}(t)]` with
    /// linear extrapolation beyond `t_max`.
    pub fn free_basis(&self, t: f64) -> Vec<f64> {
        self.free_basis_derivative(t, 0)
    }

    /// Evaluate the `order`-th time derivative (`order <= 3`) of `[B_{1,4}(t), ..., B_{m_b,4}(t)]`.
    pub fn free_basis_derivative(&self, t: f64, order: usize) -> Vec<f64> {
        let mut out = vec![0.; self.coeffs.len()];
        if order <= 3 {
            let (first, row) = self.active_basis(t, order);
            let start = first.saturating_sub(1);
            out[start..first + 3].copy_from_slice(&row[usize::from(first == 0)..]);
        }
        out
    }

    /// Evaluate `ln D_spline(t)` without heap allocation.
    #[inline]
    pub fn log_discount(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= 0.0 {
            return T::zero();
        }
        let m = self.coeffs.len();
        if t > self.t_max {
            let width = self.t_max - self.clamped_knots[m];
            return self.coeffs[m - 1]
                + (self.coeffs[m - 1] - self.coeffs[m - 2]) * (3. * ((t - self.t_max) / width));
        }
        let (first, row) = self.active_basis(t, 0);
        let mut value = T::zero();
        for (r, weight) in row.into_iter().enumerate() {
            let i = first + r;
            if i != 0 {
                value += self.coeffs[i - 1] * weight;
            }
        }
        value
    }

    /// Evaluate `D_spline(t) = exp(ln D_spline(t))`.
    #[inline]
    pub fn discount_factor(&self, t: f64) -> T {
        self.log_discount(t).exp()
    }

    /// Evaluate the spline instantaneous forward rate `-d/dt ln D_spline(t)`.
    #[inline]
    pub fn instantaneous_forward(&self, t: f64) -> T {
        self.forward_derivative(t, 0)
    }

    /// Evaluate `d^{order}/dt^{order} f_spline(t) = -d^{order + 1}/dt^{order + 1} ln D_spline(t)`
    /// for `order` in `0..=2`.
    #[inline]
    pub fn forward_derivative(&self, t: f64, order: usize) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if order > 2 {
            return T::zero();
        }
        if t > self.t_max && order > 0 {
            return T::zero();
        }
        let t = t.clamp(0., self.t_max);
        let u = &self.clamped_knots;
        let mu = find_clamped_cubic_span(u, self.coeffs.len(), t);
        // Difference neighboring coefficients before dividing by the span.
        // On a flat section this avoids subtracting two large basis products.
        let mut c = [T::zero(); 4];
        for (r, x) in c.iter_mut().enumerate() {
            let i = mu - 3 + r;
            if i != 0 {
                *x = self.coeffs[i - 1];
            }
        }
        for d in (3 - order..=3).rev() {
            for r in 0..d {
                c[r] = (c[r + 1] - c[r]) * d as f64 / (u[mu + 1 + r] - u[mu + 1 - d + r]);
            }
        }
        let weights = local_basis(u, mu, t, 2 - order);
        let mut result = T::zero();
        for r in 0..=2 - order {
            result -= c[r] * weights[r];
        }
        result
    }

    /// Re-bind the same knot vector to a new scalar/AD coefficient slice.
    pub fn to_ad_spline<S: Real>(
        &self,
        coeffs: &[S],
    ) -> Result<LogDfBSpline<S>, CompositeSolverError> {
        if coeffs.len() != self.coeffs.len() {
            return Err(CompositeSolverError::InvalidKnots(
                "AD coefficient length mismatch".into(),
            ));
        }
        if coeffs.iter().any(|c| !c.all_lanes_finite()) {
            return Err(CompositeSolverError::NonFiniteValue(
                "AD B-spline coefficients".into(),
            ));
        }
        Ok(LogDfBSpline {
            clamped_knots: self.clamped_knots.clone(),
            t_max: self.t_max,
            coeffs: coeffs.to_vec(),
        })
    }
}

/// Exact symmetric positive-semidefinite matrix `R_spline` for the integrated squared
/// 2nd derivative of the instantaneous forward curve `int_0^{T_max} (f''(t))^2 dt`.
fn build_spline_forward_d2_roughness_matrix(u: &[f64], num_params: usize) -> DMatrix<f64> {
    let mut r = DMatrix::zeros(num_params, num_params);
    // The third derivative is constant on a cubic span. Its midpoint
    // can round to the following knot when the endpoints are adjacent.
    for mu in 3..u.len() - 4 {
        let dt = u[mu + 1] - u[mu];
        let d = cubic_basis(u, mu, u[mu], 3);
        for a in 0..4 {
            let i = mu - 3 + a;
            if i == 0 {
                continue;
            }
            for b in a..4 {
                let j = mu - 3 + b;
                r[(i - 1, j - 1)] += dt * d[a] * d[b];
                r[(j - 1, i - 1)] = r[(i - 1, j - 1)];
            }
        }
    }
    r
}

fn validate_meeting_times(meeting_times: &[f64]) -> Result<(), CompositeSolverError> {
    if meeting_times
        .iter()
        .any(|&tau| !tau.is_finite() || tau <= 0.0)
    {
        return Err(CompositeSolverError::InvalidMeetingTimes(
            "meeting times must be finite and strictly positive".into(),
        ));
    }
    if meeting_times.windows(2).any(|w| w[1] <= w[0]) {
        return Err(CompositeSolverError::InvalidMeetingTimes(
            "meeting times must be strictly increasing".into(),
        ));
    }
    Ok(())
}

fn validate_turn_windows(turn_windows: &[TurnWindowSpec]) -> Result<(), CompositeSolverError> {
    for w in turn_windows {
        w.validate()?;
    }
    Ok(())
}

fn compute_integration_knots(
    spline: &LogDfBSpline<impl Real>,
    meeting_times: &[f64],
    turn_windows: &[TurnWindowSpec],
) -> Vec<f64> {
    let mut knots = Vec::with_capacity(
        spline.interior_knots().len() + 1 + meeting_times.len() + 2 * turn_windows.len(),
    );
    knots.extend_from_slice(spline.interior_knots());
    knots.push(spline.t_max());
    knots.extend_from_slice(meeting_times);
    for w in turn_windows {
        if w.start > 0.0 {
            knots.push(w.start);
        }
        knots.push(w.end);
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    knots
}

/// Structural template defining a hybrid composite log-discount curve's fixed
/// knots, central-bank meeting dates, and overnight/FX turn windows.
#[derive(Debug, Clone, PartialEq)]
pub struct CompositeCurveTemplate {
    /// Human-readable curve identifier (e.g. `"USD_SOFR"`, `"EUR_ESTR"`).
    pub name: String,
    /// Curve valuation reference date (`t = 0`).
    pub reference_date: Date,
    /// Day-count convention associated with curve times.
    pub day_counter: DayCounter,
    /// Right boundary horizon `T_max > 0` of the clamped cubic B-spline.
    pub t_max: f64,
    /// Strictly increasing interior simple B-spline knots inside `(0, t_max)`.
    pub interior_knots: Vec<f64>,
    /// Strictly increasing central-bank policy meeting times `tau_l > 0`.
    pub meeting_times: Vec<f64>,
    /// Turn spike windows `[t_q^{start}, t_q^{end}]`.
    pub turn_windows: Vec<TurnWindowSpec>,
}

impl CompositeCurveTemplate {
    /// Create a composite curve template with B-spline horizon `t_max` and `interior_knots`.
    pub fn new(
        name: impl Into<String>,
        reference_date: Date,
        day_counter: DayCounter,
        t_max: f64,
        interior_knots: Vec<f64>,
    ) -> Self {
        Self {
            name: name.into(),
            reference_date,
            day_counter,
            t_max,
            interior_knots,
            meeting_times: Vec::new(),
            turn_windows: Vec::new(),
        }
    }

    /// Attach central-bank meeting jump times `tau_1 < ... < tau_{m_cb}`.
    pub fn with_meeting_times(mut self, meeting_times: Vec<f64>) -> Self {
        self.meeting_times = meeting_times;
        self
    }

    /// Attach quarter-end / year-end turn spike windows.
    pub fn with_turn_windows(mut self, turn_windows: Vec<TurnWindowSpec>) -> Self {
        self.turn_windows = turn_windows;
        self
    }

    /// Number of free B-spline coefficients `m_b = interior_knots.len() + 3`.
    pub fn num_spline_params(&self) -> usize {
        self.interior_knots.len() + 3
    }

    /// Total number of free curve parameters `m_b + m_cb + m_turn`.
    pub fn num_params(&self) -> usize {
        self.num_spline_params() + self.meeting_times.len() + self.turn_windows.len()
    }

    /// Validate knots, meeting times, and turn windows.
    pub fn validate(&self) -> Result<(), CompositeSolverError> {
        self.checked_knots().map(|_| ())
    }

    fn checked_knots(&self) -> Result<Vec<f64>, CompositeSolverError> {
        let knots = build_clamped_knot_vector(self.t_max, &self.interior_knots)?;
        validate_meeting_times(&self.meeting_times)?;
        validate_turn_windows(&self.turn_windows)?;
        Ok(knots)
    }

    /// Construct a Greville initial parameter guess corresponding to a flat forward rate `r0`.
    pub fn initial_parameters(&self, r0: f64) -> Result<Vec<f64>, CompositeSolverError> {
        let clamped_knots = self.checked_knots()?;
        let m_b = self.num_spline_params();
        let mut x0 = Vec::with_capacity(self.num_params());
        for j in 1..=m_b {
            let value = -r0 * greville(&clamped_knots, j);
            if !value.is_finite() {
                return Err(CompositeSolverError::NonFiniteValue(
                    "initial spline parameters".into(),
                ));
            }
            x0.push(value);
        }
        x0.resize(self.num_params(), 0.0);
        Ok(x0)
    }

    /// Build the exact curve-level forward 2nd-derivative roughness matrix `R_pen`
    /// (`m_params x m_params`), acting on the B-spline block and zero on steps/turns.
    pub fn roughness_matrix(&self) -> Result<DMatrix<f64>, CompositeSolverError> {
        let clamped_knots = self.checked_knots()?;
        let r_full = build_spline_forward_d2_roughness_matrix(&clamped_knots, self.num_params());
        if r_full.iter().any(|x| !x.is_finite()) {
            return Err(CompositeSolverError::NonFiniteValue(
                "spline roughness".into(),
            ));
        }
        Ok(r_full)
    }
}

/// Hybrid composite log-discount curve:
///
/// `ln D(t; x) = sum_{j=1}^{m_b} c_j B_{j,4}(t) - sum_{l=1}^{m_cb} s_l (t - tau_l)_+`
/// `             - sum_{q=1}^{m_turn} u_q (min(t, t_q^{end}) - min(t, t_q^{start}))_+`
///
/// Because knot spans and meeting/turn intervals depend strictly on `t: f64` (never
/// on `T`), `ln D(t; x) = phi(t)^T x` is an exact linear form in `x` and `D(t; x)`
/// is `C^\infty` in `x` over `f64`, `Dual<N>`, `Dual2<N>`, and `TapeVar`.
#[derive(Debug, Clone, PartialEq)]
pub struct CompositeDiscountCurve<T: Real = f64> {
    reference_date: Date,
    day_counter: DayCounter,
    spline: LogDfBSpline<T>,
    meeting_times: Vec<f64>,
    meeting_steps: Vec<T>,
    turn_windows: Vec<TurnWindowSpec>,
    turn_spikes: Vec<T>,
    parameters: Vec<T>,
    integration_knots: Vec<f64>,
}

impl<T: Real> CompositeDiscountCurve<T> {
    /// Construct a validated `CompositeDiscountCurve<T>` from explicit components.
    pub fn try_new(
        reference_date: Date,
        day_counter: DayCounter,
        spline: LogDfBSpline<T>,
        meeting_times: Vec<f64>,
        meeting_steps: Vec<T>,
        turn_windows: Vec<TurnWindowSpec>,
        turn_spikes: Vec<T>,
    ) -> Result<Self, CompositeSolverError> {
        validate_meeting_times(&meeting_times)?;
        validate_turn_windows(&turn_windows)?;
        if meeting_times.len() != meeting_steps.len() {
            return Err(CompositeSolverError::InvalidMeetingTimes(
                "meeting_times and meeting_steps must have equal length".into(),
            ));
        }
        if turn_windows.len() != turn_spikes.len() {
            return Err(CompositeSolverError::InvalidStageConfig(
                "turn_windows and turn_spikes must have equal length".into(),
            ));
        }
        if meeting_steps
            .iter()
            .chain(turn_spikes.iter())
            .any(|v| !v.all_lanes_finite())
        {
            return Err(CompositeSolverError::NonFiniteValue(
                "meeting steps or turn spikes".into(),
            ));
        }
        let mut parameters =
            Vec::with_capacity(spline.num_free_coeffs() + meeting_steps.len() + turn_spikes.len());
        parameters.extend_from_slice(spline.coeffs());
        parameters.extend_from_slice(&meeting_steps);
        parameters.extend_from_slice(&turn_spikes);
        let integration_knots = compute_integration_knots(&spline, &meeting_times, &turn_windows);
        Ok(Self {
            reference_date,
            day_counter,
            spline,
            meeting_times,
            meeting_steps,
            turn_windows,
            turn_spikes,
            parameters,
            integration_knots,
        })
    }

    /// Construct a `CompositeDiscountCurve<T>` from a `CompositeCurveTemplate` and flat
    /// parameter slice `[c_1..c_{m_b}, s_1..s_{m_cb}, u_1..u_{m_turn}]`.
    pub fn from_template_and_params(
        template: &CompositeCurveTemplate,
        params: &[T],
    ) -> Result<Self, CompositeSolverError> {
        template.validate()?;
        let n_expected = template.num_params();
        if params.len() != n_expected {
            return Err(CompositeSolverError::InvalidStageConfig(format!(
                "curve '{}' expected {n_expected} parameters, got {}",
                template.name,
                params.len()
            )));
        }
        if params.iter().any(|p| !p.all_lanes_finite()) {
            return Err(CompositeSolverError::NonFiniteValue(format!(
                "parameters for curve '{}'",
                template.name
            )));
        }
        let m_b = template.num_spline_params();
        let m_cb = template.meeting_times.len();
        let spline = LogDfBSpline::try_new(
            template.t_max,
            &template.interior_knots,
            params[..m_b].to_vec(),
        )?;
        let meeting_steps = params[m_b..m_b + m_cb].to_vec();
        let turn_spikes = params[m_b + m_cb..].to_vec();
        Self::try_new(
            template.reference_date,
            template.day_counter.clone(),
            spline,
            template.meeting_times.clone(),
            meeting_steps,
            template.turn_windows.clone(),
            turn_spikes,
        )
    }

    // Current-stage trials change values only. Keep the resolved geometry
    // and the concatenated parameter view in sync without rebuilding knots.
    fn set_parameters(&mut self, values: &[T]) -> Result<(), CompositeSolverError> {
        if values.iter().any(|v| !v.all_lanes_finite()) {
            return Err(CompositeSolverError::NonFiniteValue(
                "stage parameters".into(),
            ));
        }
        let (spline, extra) = values.split_at(self.spline.coeffs.len());
        let (meetings, turns) = extra.split_at(self.meeting_steps.len());
        self.spline.coeffs.copy_from_slice(spline);
        self.meeting_steps.copy_from_slice(meetings);
        self.turn_spikes.copy_from_slice(turns);
        self.parameters.copy_from_slice(values);
        Ok(())
    }

    /// Associated day-count convention.
    pub fn day_counter(&self) -> DayCounter {
        self.day_counter.clone()
    }

    /// Underlying clamped cubic log-discount B-spline component.
    pub fn spline(&self) -> &LogDfBSpline<T> {
        &self.spline
    }

    /// Central-bank meeting jump times `tau_1 .. tau_{m_cb}`.
    pub fn meeting_times(&self) -> &[f64] {
        &self.meeting_times
    }

    /// Calibrated central-bank overnight jump sizes `s_1 .. s_{m_cb}`.
    pub fn meeting_steps(&self) -> &[T] {
        &self.meeting_steps
    }

    /// Overnight/FX turn windows `[t_q^{start}, t_q^{end}]`.
    pub fn turn_windows(&self) -> &[TurnWindowSpec] {
        &self.turn_windows
    }

    /// Calibrated overnight/FX turn spike amplitudes `u_1 .. u_{m_turn}`.
    pub fn turn_spikes(&self) -> &[T] {
        &self.turn_spikes
    }

    /// Concatenated parameter vector `x = [c_1..c_{m_b}, s_1..s_{m_cb}, u_1..u_{m_turn}]`.
    pub fn parameters(&self) -> &[T] {
        &self.parameters
    }

    /// Exact pure-`f64` basis row `phi(t)` such that `ln D(t; x) = phi(t)^T x`.
    pub fn basis_row(&self, t: f64) -> Vec<f64> {
        let m_b = self.spline.num_free_coeffs();
        let m_cb = self.meeting_times.len();
        let m_turn = self.turn_windows.len();
        let mut phi = Vec::with_capacity(m_b + m_cb + m_turn);
        if t <= 0.0 {
            phi.resize(m_b + m_cb + m_turn, 0.0);
            return phi;
        }
        phi.extend(self.spline.free_basis(t));
        for &tau in &self.meeting_times {
            phi.push(-(t - tau).max(0.0));
        }
        for w in &self.turn_windows {
            phi.push(-w.integrated_exposure(t));
        }
        phi
    }

    /// Exact pure-`f64` forward basis row `phi_fwd(t) = -phi'(t)` such that `f(t; x) = phi_fwd(t)^T x`.
    pub fn forward_basis_row(&self, t: f64) -> Vec<f64> {
        let m_b = self.spline.num_free_coeffs();
        let m_cb = self.meeting_times.len();
        let m_turn = self.turn_windows.len();
        let mut phi_f = Vec::with_capacity(m_b + m_cb + m_turn);
        for d1 in self.spline.free_basis_derivative(t.max(0.0), 1) {
            phi_f.push(-d1);
        }
        let t_eval = t.max(0.0);
        for &tau in &self.meeting_times {
            phi_f.push(if t_eval >= tau { 1.0 } else { 0.0 });
        }
        for w in &self.turn_windows {
            phi_f.push(w.active_indicator(t_eval));
        }
        phi_f
    }

    /// Accumulate `weight * phi(t)` directly into `out[offset .. offset + num_params]`
    /// without heap allocation.
    #[inline]
    fn accumulate_basis_scaled(&self, t: f64, weight: T, out: &mut [T]) {
        if t <= 0.0 {
            return;
        }
        let m_b = self.spline.num_free_coeffs();
        let (first, row) = self.spline.active_basis(t, 0);
        for (r, b) in row.into_iter().enumerate() {
            let i = first + r;
            if i != 0 {
                out[i - 1] += weight * b;
            }
        }
        let mut col = m_b;
        for &tau in &self.meeting_times {
            if t > tau {
                out[col] -= weight * T::from_f64(t - tau);
            }
            col += 1;
        }
        for w in &self.turn_windows {
            let exp_t = w.integrated_exposure(t);
            if exp_t > 0.0 {
                out[col] -= weight * T::from_f64(exp_t);
            }
            col += 1;
        }
    }

    // Common carries can dwarf the spread. Identical curve geometry
    // permits subtracting coefficients before contracting the basis.
    fn log_spread(&self, other: &Self, t: f64, left: T, right: T) -> T {
        if std::ptr::eq(self, other) {
            return T::zero();
        }
        let delta = left - right;
        if delta.val().abs() > f64::EPSILON.sqrt() * right.val().abs()
            || self.spline.clamped_knots != other.spline.clamped_knots
            || self.meeting_times != other.meeting_times
            || self.turn_windows != other.turn_windows
        {
            return delta;
        }
        let mut sum = OrderedSum::default();
        for ((&a, &b), w) in self
            .parameters
            .iter()
            .zip(&other.parameters)
            .zip(self.basis_row(t))
        {
            if w != 0. {
                sum.add((a - b) * w);
            }
        }
        sum.value()
    }

    // Integrate the quadratic forward basis on each span before
    // dividing by knot widths. No interior machine time is required.
    fn short_growth_weights(&self, start: f64, end: f64, mut visit: impl FnMut(usize, f64)) {
        let spline = &self.spline;
        let u = spline.clamped_knots();
        let m = spline.num_free_coeffs();
        let mut a = start;
        while a < end {
            if a >= spline.t_max() {
                let w = 3. * ((end - a) / (spline.t_max() - u[m]));
                visit(m - 2, w);
                visit(m - 1, -w);
                break;
            }
            let mu = find_clamped_cubic_span(u, m, a);
            let b = end.min(u[mu + 1]);
            let dt = b - a;
            let left = local_basis(u, mu, a, 1);
            let right = local_basis(u, mu, b, 1);
            let mut average = [0.; 3];
            for j in 0..2 {
                let (lo, hi) = (u[mu + j - 1], u[mu + j + 1]);
                // Exact mean of two linear factors on [a,b].
                let product =
                    |x, y| ((2. * left[j] + right[j]) * x + (left[j] + 2. * right[j]) * y) / 6.;
                average[j] += product((hi - a) / (hi - lo), (hi - b) / (hi - lo));
                average[j + 1] += product((a - lo) / (hi - lo), (b - lo) / (hi - lo));
            }
            let mut carry = 0.;
            for (j, w) in average.into_iter().enumerate() {
                let next = 3. * w * (dt / (u[mu + j + 1] - u[mu + j - 2]));
                let i = mu - 3 + j;
                if i != 0 {
                    visit(i - 1, next - carry);
                }
                carry = next;
            }
            visit(mu - 1, -carry);
            a = b;
        }
        for (i, &tau) in self.meeting_times.iter().enumerate() {
            if tau < end {
                visit(m + i, end - start.max(tau));
            }
        }
        for (i, w) in self.turn_windows.iter().enumerate() {
            let width = end.min(w.end) - start.max(w.start);
            if width > 0. {
                visit(m + self.meeting_times.len() + i, width);
            }
        }
    }

    /// Exact log-discount `ln D(t; x)` evaluated without intermediate heap allocation.
    #[inline]
    pub fn log_discount(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= 0.0 {
            return T::zero();
        }
        let base = self.spline.log_discount(t);
        if self.meeting_steps.is_empty() && self.turn_spikes.is_empty() {
            return base;
        }
        let mut acc = OrderedSum::default();
        acc.add(base);
        for (&tau, &step) in self.meeting_times.iter().zip(&self.meeting_steps) {
            if t > tau {
                acc.add(-step * (t - tau));
            }
        }
        for (w, &spike) in self.turn_windows.iter().zip(&self.turn_spikes) {
            let exp_t = w.integrated_exposure(t);
            if exp_t > 0.0 {
                acc.add(-spike * exp_t);
            }
        }
        acc.value()
    }

    /// Evaluate `d/dt f_spline(t) = -d^2/dt^2 ln D_spline(t)` (continuous across simple interior knots).
    pub fn instantaneous_forward_slope(&self, t: f64) -> T {
        self.spline.forward_derivative(t, 1)
    }

    /// Integrated squared 2nd derivative of the smooth spline forward curve:
    /// `int_0^{T_max} (f_spline''(t))^2 dt`.
    pub fn forward_roughness_l2(&self) -> T {
        let u = self.spline.clamped_knots();
        let mut energy = T::zero();
        for mu in 3..u.len() - 4 {
            let d = self.spline.forward_derivative(u[mu], 2);
            energy += d * (u[mu + 1] - u[mu]) * d;
        }
        energy
    }

    /// Re-bind this curve's fixed geometry to a new scalar/AD parameter slice `params`.
    pub fn to_ad_curve<S: Real>(
        &self,
        params: &[S],
    ) -> Result<CompositeDiscountCurve<S>, CompositeSolverError> {
        if params.len() != self.parameters.len() {
            return Err(CompositeSolverError::InvalidStageConfig(
                "AD parameter vector length mismatch".into(),
            ));
        }
        let m_b = self.spline.num_free_coeffs();
        let m_cb = self.meeting_times.len();
        let spline = self.spline.to_ad_spline(&params[..m_b])?;
        CompositeDiscountCurve::try_new(
            self.reference_date,
            self.day_counter.clone(),
            spline,
            self.meeting_times.clone(),
            params[m_b..m_b + m_cb].to_vec(),
            self.turn_windows.clone(),
            params[m_b + m_cb..].to_vec(),
        )
    }
}

impl<T: Real> YieldTermStructure<T> for CompositeDiscountCurve<T> {
    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn discount_factor(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= 0.0 {
            return T::one();
        }
        self.log_discount(t).exp()
    }

    fn zero_rate(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        if t <= 0. {
            return self.instantaneous_forward(0.0);
        }
        -self.log_discount(t) / T::from_f64(t)
    }

    fn instantaneous_forward(&self, t: f64) -> T {
        if t.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let t_eval = t.max(0.0);
        let base = self.spline.instantaneous_forward(t_eval);
        if self.meeting_steps.is_empty() && self.turn_spikes.is_empty() {
            return base;
        }
        let mut f = OrderedSum::default();
        f.add(base);
        for (&tau, &step) in self.meeting_times.iter().zip(&self.meeting_steps) {
            if t_eval >= tau {
                f.add(step);
            }
        }
        for (w, &spike) in self.turn_windows.iter().zip(&self.turn_spikes) {
            if w.active_indicator(t_eval) > 0.0 {
                f.add(spike);
            }
        }
        f.value()
    }

    fn integration_knots(&self) -> &[f64] {
        &self.integration_knots
    }
}

/// Multi-curve, FX-forward, and constant/MtM-resetting cross-currency calibration instruments.
#[derive(Debug, Clone, PartialEq)]
pub enum CompositeInstrumentSpec {
    /// Single-period money-market or overnight deposit on `curve_idx`.
    Deposit {
        /// Curve index.
        curve_idx: usize,
        /// Start time `t_start >= 0`.
        start_t: f64,
        /// Maturity time `t_end > t_start`.
        end_t: f64,
        /// Simply-compounded accrual factor `tau > 0`.
        accrual: f64,
        /// Market deposit rate quote.
        quote: f64,
    },
    /// Spot-starting single-curve OIS par swap on `curve_idx`.
    OisSwap {
        /// Discount and RFR projection curve index.
        curve_idx: usize,
        /// Strictly increasing coupon payment times `0 < t_1 < ... < t_n`.
        payment_times: Vec<f64>,
        /// Fixed-leg accrual year fractions `alpha_1 .. alpha_n > 0`.
        accruals: Vec<f64>,
        /// Market par OIS fixed rate quote.
        quote: f64,
    },
    /// Central-bank meeting-date forward rate agreement / OIS meeting forward on `[start_t, end_t]`.
    MeetingStepFra {
        /// OIS curve index.
        curve_idx: usize,
        /// Period start time `t_start >= 0`.
        start_t: f64,
        /// Period end time `t_end > t_start`.
        end_t: f64,
        /// Accrual year fraction `tau > 0`.
        accrual: f64,
        /// Market forward OIS rate quote over the meeting period.
        quote: f64,
    },
    /// Quarter-end / year-end turn forward OIS swap over `[start_t, end_t]`.
    TurnForwardSwap {
        /// OIS/funding curve index.
        curve_idx: usize,
        /// Turn start time `t_start >= 0`.
        start_t: f64,
        /// Turn end time `t_end > t_start`.
        end_t: f64,
        /// Accrual year fraction `tau > 0`.
        accrual: f64,
        /// Market turn forward rate quote.
        quote: f64,
    },
    /// Spot-starting multi-curve fixed-vs-IBOR swap discounted on `disc_curve_idx`
    /// and projected on `proj_curve_idx`.
    TenorIborSwap {
        /// CSA/OIS discount curve index.
        disc_curve_idx: usize,
        /// Tenor IBOR projection curve index.
        proj_curve_idx: usize,
        /// Fixed-leg payment times `0 < t_1 < ... < t_{n_fix}`.
        fixed_times: Vec<f64>,
        /// Fixed-leg accrual year fractions.
        fixed_accruals: Vec<f64>,
        /// Floating-leg payment times `0 < u_1 < ... < u_{n_flt}`.
        float_times: Vec<f64>,
        /// Floating-leg accrual year fractions.
        float_accruals: Vec<f64>,
        /// Market par fixed rate quote.
        quote: f64,
    },
    /// Outright FX forward points `F(0, T) - S_0 = S_0 * (D_for(T) / D_dom(T) - 1)`
    /// (`S_0` in domestic units per 1 foreign unit).
    FxForwardPoints {
        /// Domestic CSA discount curve index.
        dom_disc_idx: usize,
        /// Foreign domestic-CSA-collateralized discount curve index.
        for_disc_idx: usize,
        /// Spot FX rate `S_0 > 0` (domestic per 1 foreign).
        spot_fx: f64,
        /// Maturity time `T > 0`.
        maturity_t: f64,
        /// Market FX forward points `F_mkt(0, T) - S_0`.
        quote: f64,
    },
    /// Spot-starting cross-currency basis swap (both constant-notional and MtM-resetting),
    /// quoting the par spread `b` added to the foreign floating leg against flat domestic floating.
    XccyBasisSwap {
        /// Domestic CSA discount curve index.
        dom_disc_idx: usize,
        /// Domestic floating projection curve index.
        dom_proj_idx: usize,
        /// Foreign CSA-collateralized discount curve index.
        for_disc_idx: usize,
        /// Foreign floating projection curve index.
        for_proj_idx: usize,
        /// Common leg payment/reset schedule `0 < t_1 < ... < t_n`.
        payment_times: Vec<f64>,
        /// Period accrual year fractions `alpha_1 .. alpha_n > 0`.
        accruals: Vec<f64>,
        /// `true` for MtM-resetting notional (`N_{f,i} = 1 / X(t_{i-1})` against unit domestic notional),
        /// `false` for constant notional on both legs.
        is_mtm_resetting: bool,
        /// Market cross-currency basis spread quote on the foreign leg.
        quote: f64,
    },
}

fn validate_schedule(
    times: &[f64],
    accruals: &[f64],
    label: &str,
) -> Result<(), CompositeSolverError> {
    if times.is_empty() || times.len() != accruals.len() {
        return Err(CompositeSolverError::InvalidInstrument(format!(
            "{label}: times and accruals must be non-empty and equal length"
        )));
    }
    if times.iter().any(|&t| !t.is_finite() || t <= 0.0) {
        return Err(CompositeSolverError::InvalidInstrument(format!(
            "{label}: payment times must be finite and strictly positive"
        )));
    }
    if times.windows(2).any(|w| w[1] <= w[0]) {
        return Err(CompositeSolverError::InvalidInstrument(format!(
            "{label}: payment times must be strictly increasing"
        )));
    }
    if accruals.iter().any(|&a| !a.is_finite() || a <= 0.0) {
        return Err(CompositeSolverError::InvalidInstrument(format!(
            "{label}: accruals must be finite and strictly positive"
        )));
    }
    Ok(())
}

fn validate_single_period(
    start_t: f64,
    end_t: f64,
    accrual: f64,
    quote: f64,
    label: &str,
) -> Result<(), CompositeSolverError> {
    let growth = quote.mul_add(accrual, 1.);
    if !start_t.is_finite()
        || !end_t.is_finite()
        || !accrual.is_finite()
        || !quote.is_finite()
        || start_t < 0.0
        || end_t <= start_t
        || accrual <= 0.0
        || !growth.is_finite()
        || growth <= 0.
    {
        return Err(CompositeSolverError::InvalidInstrument(format!(
            "{label}: invalid period [{start_t}, {end_t}], accrual {accrual}, or quote {quote}"
        )));
    }
    Ok(())
}

// Net and gross return on a discounted unit. In the tails the gross
// return can survive even if the deposit ratio by itself overflows.
#[inline]
fn discounted_return<T: Real>(log_base: T, growth: T) -> (T, T) {
    let base = log_base.exp();
    if growth.val().abs() < 0.5 {
        let cash = base * growth.exp_m1();
        (cash, base + cash)
    } else {
        let gross = (log_base + growth).exp();
        (gross - base, gross)
    }
}

// Subtract a common foreign gross rate before dividing by the foreign
// annuity. An additive shift in every period cancels from the ratio,
// avoiding large spurious discount sensitivities on extreme forwards.
fn centered_basis_spread<T: Real>(
    curves: &[CompositeDiscountCurve<T>],
    indices: [usize; 4],
    times: &[f64],
    accruals: &[f64],
    resetting: bool,
    shift: T,
    annuity: T,
) -> T {
    let mut previous = [T::zero(); 4];
    let mut cash = OrderedRiskSum::<T>::default();
    for (&t, &alpha) in times.iter().zip(accruals) {
        let now = indices.map(|i| curves[i].log_discount(t));
        cash.add((now[0] + (previous[1] - now[1])).exp());
        let pay = if resetting {
            previous[0] + (now[2] - previous[2])
        } else {
            cash.add(-previous[0].exp());
            cash.add(previous[2].exp());
            now[2]
        };
        let base = shift + alpha.ln();
        cash.add(-discounted_return(pay + base, (previous[3] - now[3]) - base).0);
        previous = now;
    }
    cash.value() / annuity - shift.exp()
}

impl CompositeInstrumentSpec {
    /// Extract the scalar market quote `s_i`.
    pub fn quote(&self) -> f64 {
        match self {
            Self::Deposit { quote, .. }
            | Self::OisSwap { quote, .. }
            | Self::MeetingStepFra { quote, .. }
            | Self::TurnForwardSwap { quote, .. }
            | Self::TenorIborSwap { quote, .. }
            | Self::FxForwardPoints { quote, .. }
            | Self::XccyBasisSwap { quote, .. } => *quote,
        }
    }

    /// Return a copy of this instrument with `quote` replaced by `new_quote`.
    pub fn with_quote(&self, new_quote: f64) -> Self {
        let mut copy = self.clone();
        match &mut copy {
            Self::Deposit { quote, .. }
            | Self::OisSwap { quote, .. }
            | Self::MeetingStepFra { quote, .. }
            | Self::TurnForwardSwap { quote, .. }
            | Self::TenorIborSwap { quote, .. }
            | Self::FxForwardPoints { quote, .. }
            | Self::XccyBasisSwap { quote, .. } => *quote = new_quote,
        }
        copy
    }

    /// Curve indices referenced by this instrument.
    pub fn referenced_curves(&self) -> Vec<usize> {
        match *self {
            Self::Deposit { curve_idx, .. }
            | Self::OisSwap { curve_idx, .. }
            | Self::MeetingStepFra { curve_idx, .. }
            | Self::TurnForwardSwap { curve_idx, .. } => vec![curve_idx],
            Self::TenorIborSwap {
                disc_curve_idx,
                proj_curve_idx,
                ..
            } => vec![disc_curve_idx, proj_curve_idx],
            Self::FxForwardPoints {
                dom_disc_idx,
                for_disc_idx,
                ..
            } => vec![dom_disc_idx, for_disc_idx],
            Self::XccyBasisSwap {
                dom_disc_idx,
                dom_proj_idx,
                for_disc_idx,
                for_proj_idx,
                ..
            } => vec![dom_disc_idx, dom_proj_idx, for_disc_idx, for_proj_idx],
        }
    }

    /// Validate structural invariants and curve bounds.
    pub fn validate(&self, num_curves: usize) -> Result<(), CompositeSolverError> {
        for c in self.referenced_curves() {
            if c >= num_curves {
                return Err(CompositeSolverError::InvalidInstrument(format!(
                    "instrument references curve index {c}, but system has {num_curves} curves"
                )));
            }
        }
        match self {
            Self::Deposit {
                start_t,
                end_t,
                accrual,
                quote,
                ..
            } => validate_single_period(*start_t, *end_t, *accrual, *quote, "Deposit"),
            Self::MeetingStepFra {
                start_t,
                end_t,
                accrual,
                quote,
                ..
            } => validate_single_period(*start_t, *end_t, *accrual, *quote, "MeetingStepFra"),
            Self::TurnForwardSwap {
                start_t,
                end_t,
                accrual,
                quote,
                ..
            } => validate_single_period(*start_t, *end_t, *accrual, *quote, "TurnForwardSwap"),
            Self::OisSwap {
                payment_times,
                accruals,
                quote,
                ..
            } => {
                if !quote.is_finite() {
                    return Err(CompositeSolverError::InvalidInstrument(
                        "OisSwap quote must be finite".into(),
                    ));
                }
                validate_schedule(payment_times, accruals, "OisSwap")
            }
            Self::TenorIborSwap {
                fixed_times,
                fixed_accruals,
                float_times,
                float_accruals,
                quote,
                ..
            } => {
                if !quote.is_finite() {
                    return Err(CompositeSolverError::InvalidInstrument(
                        "TenorIborSwap quote must be finite".into(),
                    ));
                }
                validate_schedule(fixed_times, fixed_accruals, "TenorIborSwap fixed leg")?;
                validate_schedule(float_times, float_accruals, "TenorIborSwap float leg")
            }
            Self::FxForwardPoints {
                spot_fx,
                maturity_t,
                quote,
                ..
            } => {
                if !spot_fx.is_finite()
                    || *spot_fx <= 0.0
                    || !maturity_t.is_finite()
                    || *maturity_t <= 0.0
                    || !quote.is_finite()
                    || !(*spot_fx + *quote).is_finite()
                    || *spot_fx + *quote <= 0.0
                {
                    return Err(CompositeSolverError::InvalidInstrument(
                        "FxForwardPoints requires positive spot_fx, maturity_t, and outright forward"
                            .into(),
                    ));
                }
                Ok(())
            }
            Self::XccyBasisSwap {
                payment_times,
                accruals,
                quote,
                ..
            } => {
                if !quote.is_finite() {
                    return Err(CompositeSolverError::InvalidInstrument(
                        "XccyBasisSwap quote must be finite".into(),
                    ));
                }
                validate_schedule(payment_times, accruals, "XccyBasisSwap")
            }
        }
    }

    /// Evaluate the model par rate / FX forward points implied by `curves`.
    pub fn implied_quote<T: Real>(&self, curves: &[CompositeDiscountCurve<T>]) -> T {
        self.residual_with_quote(curves, T::zero())
    }

    /// Evaluate the calibration residual `r_i(z, s_i) = implied_quote(curves) - quote_val`.
    pub fn residual_with_quote<T: Real>(
        &self,
        curves: &[CompositeDiscountCurve<T>],
        quote_val: T,
    ) -> T {
        let mut dummy = Vec::new();
        self.residual_and_grad(curves, quote_val, None, &mut dummy)
    }

    /// Evaluate `r_i(z, quote_val)` and optionally accumulate exact parameter sensitivities
    /// `dr_i / dx` into `grad_out` (for curves mapped in `curve_param_offsets`).
    fn residual_and_grad<T: Real>(
        &self,
        curves: &[CompositeDiscountCurve<T>],
        quote_val: T,
        curve_param_offsets: Option<&[Option<usize>]>,
        grad_out: &mut [T],
    ) -> T {
        let mut add_sens = |c_idx: usize, t: f64, weight: T| {
            if let Some(offsets) = curve_param_offsets
                && let Some(off) = offsets[c_idx]
            {
                let n_p = curves[c_idx].parameters().len();
                curves[c_idx].accumulate_basis_scaled(t, weight, &mut grad_out[off..off + n_p]);
            }
        };

        match self {
            Self::Deposit {
                curve_idx,
                start_t,
                end_t,
                accrual,
                ..
            }
            | Self::MeetingStepFra {
                curve_idx,
                start_t,
                end_t,
                accrual,
                ..
            }
            | Self::TurnForwardSwap {
                curve_idx,
                start_t,
                end_t,
                accrual,
                ..
            } => {
                let curve = &curves[*curve_idx];
                let short = *end_t - *start_t <= f64::EPSILON.sqrt() * *end_t;
                let growth = if short {
                    let mut sum = OrderedSum::default();
                    curve.short_growth_weights(*start_t, *end_t, |i, w| {
                        sum.add(curve.parameters[i] * w)
                    });
                    sum.value()
                } else {
                    curve.log_discount(*start_t) - curve.log_discount(*end_t)
                };
                let par = growth.exp_m1() / *accrual;
                if let Some(off) = curve_param_offsets.and_then(|offsets| offsets[*curve_idx]) {
                    let gross = growth.exp();
                    if short {
                        curve.short_growth_weights(*start_t, *end_t, |i, w| {
                            grad_out[off + i] += gross * (w / *accrual)
                        });
                    } else {
                        let sens = gross / *accrual;
                        add_sens(*curve_idx, *start_t, sens);
                        add_sens(*curve_idx, *end_t, -sens);
                    }
                }
                par - quote_val
            }
            Self::OisSwap {
                curve_idx,
                payment_times,
                accruals,
                ..
            } => {
                let n = payment_times.len();
                let mut dfs = Vec::with_capacity(n);
                let mut ann = T::zero();
                let mut last = T::zero();
                for (&t, &alpha) in payment_times.iter().zip(accruals) {
                    last = curves[*curve_idx].log_discount(t);
                    let df = last.exp();
                    dfs.push(df);
                    ann += df * alpha;
                }
                let par = -last.exp_m1() / ann;
                if curve_param_offsets.is_some() {
                    let inv_ann = T::one() / ann;
                    for (i, (&t, &alpha)) in payment_times.iter().zip(accruals).enumerate() {
                        let mut w = -par * T::from_f64(alpha) * dfs[i] * inv_ann;
                        if i + 1 == n {
                            w -= dfs[i] * inv_ann;
                        }
                        add_sens(*curve_idx, t, w);
                    }
                }
                par - quote_val
            }
            Self::TenorIborSwap {
                disc_curve_idx,
                proj_curve_idx,
                fixed_times,
                fixed_accruals,
                float_times,
                ..
            } => {
                let mut ann = T::zero();
                let mut fix_dfs = Vec::with_capacity(fixed_times.len());
                for (&t, &alpha) in fixed_times.iter().zip(fixed_accruals) {
                    let df = curves[*disc_curve_idx].discount_factor(t);
                    fix_dfs.push(df);
                    ann += df * T::from_f64(alpha);
                }

                let mut v_flt = OrderedSum::default();
                let mut prev_t = 0.;
                let mut prev_log = T::zero();
                let mut flt_terms = Vec::with_capacity(float_times.len());
                for &t in float_times {
                    let disc = curves[*disc_curve_idx].log_discount(t);
                    let proj = curves[*proj_curve_idx].log_discount(t);
                    let (cash, gross) = discounted_return(disc, prev_log - proj);
                    v_flt.add(cash);
                    flt_terms.push((prev_t, t, cash, gross));
                    prev_t = t;
                    prev_log = proj;
                }
                let par = v_flt.value() / ann;
                if curve_param_offsets.is_some() {
                    for ((&t, &alpha), &df) in fixed_times.iter().zip(fixed_accruals).zip(&fix_dfs)
                    {
                        add_sens(*disc_curve_idx, t, -par * alpha * df / ann);
                    }
                    for (prev, t, cash, gross) in flt_terms {
                        add_sens(*disc_curve_idx, t, cash / ann);
                        let weight = gross / ann;
                        add_sens(*proj_curve_idx, prev, weight);
                        add_sens(*proj_curve_idx, t, -weight);
                    }
                }
                par - quote_val
            }
            Self::FxForwardPoints {
                dom_disc_idx,
                for_disc_idx,
                spot_fx,
                maturity_t,
                ..
            } => {
                let left = &curves[*for_disc_idx];
                let right = &curves[*dom_disc_idx];
                let carry = left.log_spread(
                    right,
                    *maturity_t,
                    left.log_discount(*maturity_t),
                    right.log_discount(*maturity_t),
                );
                let (pts, outright) = if carry.val().abs() < 0.5 {
                    let points = carry.exp_m1() * *spot_fx;
                    (points, points + *spot_fx)
                } else {
                    let full = (carry + spot_fx.ln()).exp();
                    (full - *spot_fx, full)
                };
                if curve_param_offsets.is_some() {
                    add_sens(*for_disc_idx, *maturity_t, outright);
                    add_sens(*dom_disc_idx, *maturity_t, -outright);
                }
                pts - quote_val
            }
            Self::XccyBasisSwap {
                dom_disc_idx,
                dom_proj_idx,
                for_disc_idx,
                for_proj_idx,
                payment_times,
                accruals,
                is_mtm_resetting,
                ..
            } => {
                // Include principal exchanges period by period. On each leg,
                // the net amount is preceding notional times expm1(g_proj-g_disc).
                // FX resets change the foreign preceding notional to D_dom(prev).
                let mut net = OrderedSum::default();
                let mut annuity = T::zero();
                let mut terms = Vec::with_capacity(payment_times.len());
                let mut prev = [T::zero(); 4];
                let mut previous_spread = [T::zero(); 2];
                let mut prev_t = 0.;
                let indices = [*dom_disc_idx, *dom_proj_idx, *for_disc_idx, *for_proj_idx];
                let mut shift = None;
                for (&t, &alpha) in payment_times.iter().zip(accruals) {
                    let now = indices.map(|i| curves[i].log_discount(t));
                    let spread = [0, 2].map(|i| {
                        curves[indices[i + 1]].log_spread(
                            &curves[indices[i]],
                            t,
                            now[i + 1],
                            now[i],
                        )
                    });
                    let d_forward = previous_spread[0] - spread[0];
                    let f_forward = previous_spread[1] - spread[1];
                    previous_spread = spread;
                    let base = if *is_mtm_resetting { prev[0] } else { prev[2] };
                    let (dc, dg) = discounted_return(prev[0], d_forward);
                    let (fc, fg) = discounted_return(base, f_forward);
                    let log_payment = if *is_mtm_resetting {
                        prev[0] + (now[2] - prev[2])
                    } else {
                        now[2]
                    };
                    let accrual = log_payment.exp() * alpha;
                    let growth = prev[3] - now[3];
                    if growth.val() > -0.25 * f64::EPSILON.ln() && shift.is_none() {
                        shift = Some(growth - alpha.ln());
                    }
                    if d_forward.val() < -0.5 && f_forward.val() < -0.5 {
                        let shift = base - prev[0];
                        net.add(
                            discounted_return(base + f_forward, d_forward - f_forward - shift).0,
                        );
                        net.add(discounted_return(prev[0], shift).0);
                    } else {
                        net.add(dc);
                        net.add(-fc);
                    }
                    annuity += accrual;
                    terms.push((prev_t, t, dc, dg, fc, fg, accrual));
                    prev_t = t;
                    prev = now;
                }
                let mut spread = net.value() / annuity;
                if let Some(anchor) = shift
                    && (annuity.has_nonzero_derivative_lanes()
                        || spread.has_nonzero_derivative_lanes())
                {
                    let centered = centered_basis_spread(
                        curves,
                        indices,
                        payment_times,
                        accruals,
                        *is_mtm_resetting,
                        anchor,
                        annuity,
                    );
                    // The unshifted price preserves tiny differences between the legs.
                    if centered.all_lanes_finite() {
                        spread = T::from_f64(spread.val()) + (centered - centered.val());
                    }
                }
                if curve_param_offsets.is_some() {
                    for (start, end, dc, dg, fc, fg, accrual) in terms {
                        let wd = dg / annuity;
                        let wf = fg / annuity;
                        let fee = spread * accrual / annuity;
                        if dom_disc_idx != dom_proj_idx {
                            add_sens(*dom_proj_idx, start, wd);
                            add_sens(*dom_proj_idx, end, -wd);
                            add_sens(*dom_disc_idx, start, -wd);
                            add_sens(*dom_disc_idx, end, wd);
                        }
                        if for_disc_idx != for_proj_idx {
                            add_sens(*for_proj_idx, start, -wf);
                            add_sens(*for_proj_idx, end, wf);
                            add_sens(*for_disc_idx, start, wf);
                            add_sens(*for_disc_idx, end, -wf);
                        }
                        if *is_mtm_resetting {
                            add_sens(*dom_disc_idx, start, (dc - fc) / annuity - fee);
                            add_sens(*for_disc_idx, start, fee);
                        } else {
                            add_sens(*dom_disc_idx, start, dc / annuity);
                            add_sens(*for_disc_idx, start, -fc / annuity);
                        }
                        add_sens(*for_disc_idx, end, -fee);
                    }
                }
                spread - quote_val
            }
        }
    }
}

/// Assignment of a global `curve_idx` to its `CompositeCurveTemplate` inside a calibration stage.
#[derive(Debug, Clone, PartialEq)]
pub struct StageCurveEntry {
    /// Global curve index in `0..num_curves`.
    pub curve_idx: usize,
    /// Structural knot, meeting, and turn-window template for this curve.
    pub template: CompositeCurveTemplate,
}

impl StageCurveEntry {
    /// Create a `(curve_idx, template)` stage entry.
    pub fn new(curve_idx: usize, template: CompositeCurveTemplate) -> Self {
        Self {
            curve_idx,
            template,
        }
    }
}

/// Specification for one node (stage) of a topological multi-curve calibration DAG.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiCurveStageSpec {
    /// Stage name (e.g. `"USD_SOFR"`, `"EUR_MULTICURVE_FX_XCCY"`).
    pub name: String,
    /// Curves simultaneously solved in this stage.
    pub curves: Vec<StageCurveEntry>,
    /// Calibration instruments belonging to this stage.
    pub instruments: Vec<CompositeInstrumentSpec>,
    /// Optional positive diagonal residual weights `W_k` (defaults to `1.0` per instrument when empty).
    pub weights: Vec<f64>,
    /// Roughness penalty multiplier `lambda_pen >= 0` on integrated squared forward 2nd derivative.
    pub roughness_penalty: f64,
    /// Optional explicit upstream stage indices in addition to automatic curve-reference DAG edges.
    pub depends_on_stages: Vec<usize>,
}

impl MultiCurveStageSpec {
    /// Create a stage with default unit weights, zero roughness penalty, and automatic DAG inference.
    pub fn new(
        name: impl Into<String>,
        curves: Vec<StageCurveEntry>,
        instruments: Vec<CompositeInstrumentSpec>,
    ) -> Self {
        Self {
            name: name.into(),
            curves,
            instruments,
            weights: Vec::new(),
            roughness_penalty: 0.0,
            depends_on_stages: Vec::new(),
        }
    }

    /// Set the forward 2nd-derivative roughness penalty multiplier `lambda_pen >= 0`.
    pub fn with_roughness_penalty(mut self, roughness_penalty: f64) -> Self {
        self.roughness_penalty = roughness_penalty;
        self
    }

    /// Set custom positive diagonal instrument weights `W_k`.
    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.weights = weights;
        self
    }

    /// Declare explicit upstream stage dependencies `depends_on_stages`.
    pub fn with_depends_on(mut self, depends_on_stages: Vec<usize>) -> Self {
        self.depends_on_stages = depends_on_stages;
        self
    }
}

/// Numerical configuration for the staged regularized Levenberg-Marquardt + exact Newton solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobalCurveSolverConfig {
    /// Maximum iterations per stage.
    pub max_iterations: usize,
    /// Infinity-norm tolerance on normalized optimality and, for exact stages, quote residuals.
    pub optimality_tol: f64,
    /// Minimum step tolerance before termination check.
    pub step_tol: f64,
    /// Initial Levenberg-Marquardt damping factor `mu_0 > 0`.
    pub initial_damping: f64,
    /// Multiplicative damping increase on rejected step (`> 1`).
    pub damping_up_factor: f64,
    /// Multiplicative damping decrease on accepted step (`in (0, 1)`).
    pub damping_down_factor: f64,
    /// Relative singular-value threshold `sigma_min / sigma_max` for rank-deficiency detection.
    pub min_singular_value_ratio: f64,
}

impl Default for GlobalCurveSolverConfig {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            optimality_tol: 1e-14,
            step_tol: 1e-15,
            initial_damping: 1e-6,
            damping_up_factor: 10.0,
            damping_down_factor: 0.2,
            min_singular_value_ratio: 1e-12,
        }
    }
}

impl GlobalCurveSolverConfig {
    fn validate(&self) -> Result<(), CompositeSolverError> {
        if self.max_iterations == 0
            || !self.optimality_tol.is_finite()
            || self.optimality_tol <= 0.0
            || !self.step_tol.is_finite()
            || self.step_tol <= 0.0
            || !self.initial_damping.is_finite()
            || self.initial_damping <= 0.0
            || !self.damping_up_factor.is_finite()
            || self.damping_up_factor <= 1.0
            || !self.damping_down_factor.is_finite()
            || self.damping_down_factor <= 0.0
            || self.damping_down_factor >= 1.0
            || !self.min_singular_value_ratio.is_finite()
            || self.min_singular_value_ratio <= 0.0
        {
            return Err(CompositeSolverError::InvalidStageConfig(
                "invalid GlobalCurveSolverConfig parameters".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct PreparedStage {
    spec_idx: usize,
    name: String,
    curve_indices: Vec<usize>,
    local_offsets: Vec<usize>,
    curve_to_local_offset: Vec<Option<usize>>,
    n_stage_params: usize,
    global_z_offset: usize,
    global_quote_offset: usize,
    weights: Vec<f64>,
    roughness_penalty: f64,
    r_pen: DMatrix<f64>,
    instruments: Vec<CompositeInstrumentSpec>,
}

/// Calibrated multi-stage composite curve system equipped with exact chained
/// 1st- and 2nd-order adjoint implicit-function quote sensitivities.
#[derive(Debug, Clone)]
pub struct ChainedMultiCurveSystem {
    /// Calibrated curves indexed `0..num_curves`.
    pub curves: Vec<CompositeDiscountCurve<f64>>,
    /// Concatenated calibrated curve parameters `z^*` ordered by topological stage execution.
    pub parameters: Vec<f64>,
    /// Concatenated market quotes `s` ordered by `(stage_idx, instrument_idx)` in input stage slice order.
    pub quotes: Vec<f64>,
    /// Topological stage execution order of indices into `stages`.
    pub stage_execution_order: Vec<usize>,
    /// Maximum infinity norm of stage optimality after normalizing the stage weights.
    pub max_optimality_inf_norm: f64,
    /// Maximum absolute instrument residual `|r_i|` across all exact-fit (`lambda_pen == 0`, square) stages.
    pub max_exact_stage_residual: f64,

    templates_by_curve: Vec<CompositeCurveTemplate>,
    curve_z_offsets: Vec<usize>,
    prepared_stages: Vec<PreparedStage>,
    calibrated_parameters: Vec<f64>,
    lu_gz_t: nalgebra::LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
    z_s: DMatrix<f64>,
    stale_jacobian: OnceLock<DMatrix<f64>>,
}

impl ChainedMultiCurveSystem {
    /// Borrow calibrated curve `curve_idx`.
    pub fn curve(&self, curve_idx: usize) -> Option<&CompositeDiscountCurve<f64>> {
        self.curves.get(curve_idx)
    }

    /// First-order Jacobian `dz^* / ds` (`N_params x M_quotes`). A changed
    /// calibration returns NaNs of the same shape until the inputs are restored.
    pub fn parameter_quote_jacobian(&self) -> &DMatrix<f64> {
        if self.validate_snapshot().is_ok() {
            &self.z_s
        } else {
            self.stale_jacobian
                .get_or_init(|| DMatrix::from_element(self.z_s.nrows(), self.z_s.ncols(), f64::NAN))
        }
    }

    fn validate_snapshot(&self) -> Result<(), CompositeSolverError> {
        if self.parameters != self.calibrated_parameters
            || self.quotes.len() != self.z_s.ncols()
            || self.stage_execution_order.len() != self.prepared_stages.len()
            || self
                .prepared_stages
                .iter()
                .zip(&self.stage_execution_order)
                .any(|(stage, &idx)| {
                    let offset = stage.global_quote_offset;
                    idx != stage.spec_idx
                        || !self.quotes[offset..offset + stage.instruments.len()]
                            .iter()
                            .copied()
                            .eq(stage.instruments.iter().map(CompositeInstrumentSpec::quote))
                })
            || self.curves.len() != self.templates_by_curve.len()
            || self
                .curves
                .iter()
                .zip(&self.templates_by_curve)
                .zip(&self.curve_z_offsets)
                .any(|((curve, t), &off)| {
                    curve.reference_date != t.reference_date
                        || curve.day_counter != t.day_counter
                        || curve.spline.t_max() != t.t_max
                        || curve.spline.interior_knots() != t.interior_knots
                        || curve.meeting_times != t.meeting_times
                        || curve.turn_windows != t.turn_windows
                        || curve.parameters != self.parameters[off..off + t.num_params()]
                })
        {
            return Err(CompositeSolverError::InvalidStageConfig(
                "curve system changed after calibration".into(),
            ));
        }
        Ok(())
    }

    fn build_curves_from_z<T: Real>(
        &self,
        z: &[T],
    ) -> Result<Vec<CompositeDiscountCurve<T>>, CompositeSolverError> {
        let num_curves = self.templates_by_curve.len();
        let mut out = Vec::with_capacity(num_curves);
        for c_idx in 0..num_curves {
            let tmpl = &self.templates_by_curve[c_idx];
            let off = self.curve_z_offsets[c_idx];
            let n_p = tmpl.num_params();
            out.push(CompositeDiscountCurve::from_template_and_params(
                tmpl,
                &z[off..off + n_p],
            )?);
        }
        Ok(out)
    }

    /// Evaluate the global first-order optimality vector `G(z, s) = [F_0, ..., F_{K-1}] in T^N`.
    fn evaluate_global_optimality<T: Real>(
        &self,
        curves: &[CompositeDiscountCurve<T>],
        z: &[T],
        s: &[T],
    ) -> Vec<T> {
        let mut g_vec = vec![T::zero(); z.len()];
        let mut grad_row = Vec::new();

        for st in &self.prepared_stages {
            let z_off = st.global_z_offset;
            let n_k = st.n_stage_params;
            grad_row.resize(n_k, T::zero());

            for (m_idx, inst) in st.instruments.iter().enumerate() {
                grad_row.fill(T::zero());
                let q_val = s[st.global_quote_offset + m_idx];
                let res = inst.residual_and_grad(
                    curves,
                    q_val,
                    Some(&st.curve_to_local_offset),
                    &mut grad_row,
                );
                let w_res = res * T::from_f64(st.weights[m_idx]);
                for p in 0..n_k {
                    g_vec[z_off + p] += grad_row[p] * w_res;
                }
            }

            if st.roughness_penalty > 0.0 {
                for row in 0..n_k {
                    let mut r_x = T::zero();
                    for col in 0..n_k {
                        let r_val = st.r_pen[(row, col)];
                        if r_val != 0.0 {
                            r_x += z[z_off + col] * T::from_f64(r_val);
                        }
                    }
                    g_vec[z_off + row] += r_x * T::from_f64(st.roughness_penalty);
                }
            }
        }
        g_vec
    }

    /// Compute exact portfolio quote Delta `nabla_s P in R^M` and full `M x M` Cross-Gamma
    /// `nabla^2_{ss} P in R^{M x M}` across all staged curves and instruments without a single
    /// curve re-solve, using chained 1st- and 2nd-order adjoint IFT and `Dual2<1>` polarization.
    pub fn portfolio_quote_delta_and_cross_gamma<F>(
        &self,
        pricer: F,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), CompositeSolverError>
    where
        F: Fn(&[CompositeDiscountCurve<Dual2<1>>]) -> Dual2<1>,
    {
        self.validate_snapshot()?;
        TapeScope::probe(|| self.quote_risk(pricer))
    }
    fn quote_risk<F>(&self, pricer: F) -> Result<(Vec<f64>, Vec<Vec<f64>>), CompositeSolverError>
    where
        F: Fn(&[CompositeDiscountCurve<Dual2<1>>]) -> Dual2<1>,
    {
        let n_z = self.parameters.len();
        let m_s = self.quotes.len();

        // 1. Evaluate exact parameter gradient nabla_z P(z^*) via Dual2<1> unit tangents.
        let mut z_seeded: Vec<Dual2<1>> = self
            .parameters
            .iter()
            .copied()
            .map(Dual2::from_value)
            .collect();
        let mut grad_z_p = DVector::zeros(n_z);
        for j in 0..n_z {
            z_seeded[j].d1[0] = 1.0;
            let curves_j = self.build_curves_from_z(&z_seeded)?;
            let val_j = pricer(&curves_j);
            if !val_j.all_lanes_finite() {
                return Err(CompositeSolverError::NonFiniteValue(
                    "portfolio pricer parameter gradient".into(),
                ));
            }
            grad_z_p[j] = val_j.d1[0];
            z_seeded[j].d1[0] = 0.0;
        }

        // 2. Solve adjoint Lagrangian system G_z^T * lambda = -nabla_z P(z^*).
        let neg_grad_z_p = -&grad_z_p;
        let lambda = self.lu_gz_t.solve(&neg_grad_z_p).ok_or_else(|| {
            CompositeSolverError::SingularSystem {
                stage: "global_adjoint_ift".into(),
            }
        })?;

        // Helper evaluating psi(z_0 + eps * dz, s_0 + eps * ds) = P(z) + lambda_const^T G(z, s) in Dual2<1>.
        let eval_psi_ray =
            |dz: &[f64], ds: &[(usize, f64)]| -> Result<Dual2<1>, CompositeSolverError> {
                let z_ray: Vec<Dual2<1>> = self
                    .parameters
                    .iter()
                    .zip(dz)
                    .map(|(&val, &v)| Dual2 {
                        val,
                        d1: [v],
                        d2: [[0.0]],
                    })
                    .collect();
                let mut s_ray: Vec<Dual2<1>> =
                    self.quotes.iter().copied().map(Dual2::from_value).collect();
                for &(idx, u_val) in ds {
                    s_ray[idx].d1[0] += u_val;
                }
                let curves_ray = self.build_curves_from_z(&z_ray)?;
                let p_jet = pricer(&curves_ray);
                let g_jet = self.evaluate_global_optimality(&curves_ray, &z_ray, &s_ray);
                let mut psi = p_jet;
                for (lam_i, g_i) in lambda.iter().zip(&g_jet) {
                    if *lam_i != 0.0 {
                        psi += *g_i * Dual2::from_value(*lam_i);
                    }
                }
                if !psi.all_lanes_finite() {
                    return Err(CompositeSolverError::NonFiniteValue(
                        "Lagrangian Dual2 directional evaluation".into(),
                    ));
                }
                Ok(psi)
            };

        // 3. Diagonal rays (z_{s, .a}, e_a) give exact Delta_a and diagonal Gamma_{aa}.
        let mut delta = vec![0.0_f64; m_s];
        let mut gamma = vec![vec![0.0_f64; m_s]; m_s];
        let mut dz_a = vec![0.0_f64; n_z];
        let mut dz_sum = vec![0.0_f64; n_z];

        for a in 0..m_s {
            for i in 0..n_z {
                dz_a[i] = self.z_s[(i, a)];
            }
            let psi_a = eval_psi_ray(&dz_a, &[(a, 1.0)])?;
            delta[a] = psi_a.d1[0];
            gamma[a][a] = psi_a.d2[0][0];
        }

        // 4. Off-diagonal polarization along (z_{s, .a} + z_{s, .b}, e_a + e_b):
        //    Gamma_{ab} = 0.5 * (D^2_{a+b} psi - Gamma_{aa} - Gamma_{bb}).
        for a in 0..m_s {
            for b in (a + 1)..m_s {
                for (i, dz_i) in dz_sum.iter_mut().enumerate() {
                    *dz_i = self.z_s[(i, a)] + self.z_s[(i, b)];
                }
                let psi_ab = eval_psi_ray(&dz_sum, &[(a, 1.0), (b, 1.0)])?;
                let g_ab = 0.5 * (psi_ab.d2[0][0] - gamma[a][a] - gamma[b][b]);
                gamma[a][b] = g_ab;
                gamma[b][a] = g_ab;
            }
        }

        Ok((delta, gamma))
    }
}

type StagePrimalState = (f64, DVector<f64>, DMatrix<f64>, DVector<f64>);

fn set_stage_parameters<T: Real>(
    st: &PreparedStage,
    curves: &mut [CompositeDiscountCurve<T>],
    x: &[T],
) -> Result<(), CompositeSolverError> {
    for (&index, &start) in st.curve_indices.iter().zip(&st.local_offsets) {
        let curve = &mut curves[index];
        curve.set_parameters(&x[start..start + curve.parameters.len()])?;
    }
    Ok(())
}

fn evaluate_stage_primal(
    st: &PreparedStage,
    curves: &mut [CompositeDiscountCurve<f64>],
    x_k: &[f64],
) -> Result<StagePrimalState, CompositeSolverError> {
    set_stage_parameters(st, curves, x_k)?;

    let m_k = st.instruments.len();
    let n_k = st.n_stage_params;
    let mut r_vec = DVector::zeros(m_k);
    let mut j_mat = DMatrix::zeros(m_k, n_k);
    let mut grad_row = vec![0.0_f64; n_k];
    let mut obj = 0.0_f64;

    for (m_idx, inst) in st.instruments.iter().enumerate() {
        grad_row.fill(0.0);
        let q_val = inst.quote();
        let res = inst.residual_and_grad(
            curves,
            q_val,
            Some(&st.curve_to_local_offset),
            &mut grad_row,
        );
        if !res.is_finite() || grad_row.iter().any(|g| !g.is_finite()) {
            return Err(CompositeSolverError::NonFiniteValue(format!(
                "stage '{}' residual or Jacobian",
                st.name
            )));
        }
        r_vec[m_idx] = res;
        obj += 0.5 * st.weights[m_idx] * res * res;
        for (col, &g) in grad_row.iter().enumerate() {
            j_mat[(m_idx, col)] = g;
        }
    }

    let mut wr = DVector::zeros(m_k);
    for m_idx in 0..m_k {
        wr[m_idx] = st.weights[m_idx] * r_vec[m_idx];
    }
    let mut f_opt = j_mat.transpose() * wr;
    if st.roughness_penalty > 0.0 {
        let x_vec = DVector::from_column_slice(x_k);
        let rx = &st.r_pen * &x_vec;
        obj += 0.5 * st.roughness_penalty * x_vec.dot(&rx);
        f_opt += st.roughness_penalty * rx;
    }

    if !obj.is_finite() || f_opt.iter().any(|f| !f.is_finite()) {
        return Err(CompositeSolverError::NonFiniteValue(format!(
            "stage '{}' objective or optimality",
            st.name
        )));
    }
    Ok((obj, r_vec, j_mat, f_opt))
}

/// Evaluate exact `nabla_{x_k} F_k(x_k)` (`n_k x n_k`) using forward-mode `Dual<1>`.
fn evaluate_stage_optimality_jacobian(
    st: &PreparedStage,
    curves: &[CompositeDiscountCurve<f64>],
    x_k: &[f64],
) -> Result<DMatrix<f64>, CompositeSolverError> {
    let n_k = st.n_stage_params;
    let mut work_curves = curves
        .iter()
        .map(|curve| {
            let p: Vec<_> = curve
                .parameters()
                .iter()
                .copied()
                .map(Dual::<1>::from_value)
                .collect();
            curve.to_ad_curve(&p)
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut h_mat = DMatrix::zeros(n_k, n_k);
    let mut x_dual: Vec<Dual<1>> = x_k.iter().copied().map(Dual::from_value).collect();
    let mut grad_row = vec![Dual::from_value(0.0); n_k];

    for col in 0..n_k {
        x_dual[col].d[0] = 1.0;
        set_stage_parameters(st, &mut work_curves, &x_dual)?;
        let mut f_dual = vec![Dual::from_value(0.0); n_k];
        for (m_idx, inst) in st.instruments.iter().enumerate() {
            grad_row.fill(Dual::from_value(0.0));
            let res = inst.residual_and_grad(
                &work_curves,
                Dual::from_value(inst.quote()),
                Some(&st.curve_to_local_offset),
                &mut grad_row,
            );
            let w_res = res * Dual::from_value(st.weights[m_idx]);
            for p in 0..n_k {
                f_dual[p] += grad_row[p] * w_res;
            }
        }
        if st.roughness_penalty > 0.0 {
            for row in 0..n_k {
                f_dual[row] += Dual {
                    val: 0.0,
                    d: [st.roughness_penalty * st.r_pen[(row, col)]],
                };
            }
        }

        for row in 0..n_k {
            h_mat[(row, col)] = f_dual[row].d[0];
        }
        x_dual[col].d[0] = 0.0;
    }

    Ok(h_mat)
}

fn check_stage_hessian(
    h: &DMatrix<f64>,
    min_ratio: f64,
    stage: &str,
) -> Result<(), CompositeSolverError> {
    if positive_loss_hessian(h, min_ratio) {
        Ok(())
    } else {
        Err(CompositeSolverError::SingularSystem {
            stage: stage.into(),
        })
    }
}

/// Solve a topological DAG of composite log-discount curve stages via regularized
/// Levenberg-Marquardt with exact Newton polishing, returning a `ChainedMultiCurveSystem`
/// ready for exact 1st- and 2nd-order adjoint IFT quote Delta and Cross-Gamma.
pub fn solve_chained_multicurve_system(
    stages: &[MultiCurveStageSpec],
    cfg: &GlobalCurveSolverConfig,
) -> Result<ChainedMultiCurveSystem, CompositeSolverError> {
    cfg.validate()?;
    if stages.is_empty() {
        return Err(CompositeSolverError::InvalidStageConfig(
            "at least one MultiCurveStageSpec is required".into(),
        ));
    }

    let num_stages = stages.len();
    let total_curves: usize = stages.iter().map(|s| s.curves.len()).sum();
    if total_curves == 0 {
        return Err(CompositeSolverError::InvalidStageConfig(
            "system must define at least one curve".into(),
        ));
    }

    // 1. Validate curve ownership bijection 0..total_curves and templates.
    let mut owner_stage: Vec<Option<usize>> = vec![None; total_curves];
    let mut templates_opt: Vec<Option<CompositeCurveTemplate>> = vec![None; total_curves];

    for (s_idx, st) in stages.iter().enumerate() {
        if st.curves.is_empty() {
            return Err(CompositeSolverError::InvalidStageConfig(format!(
                "stage '{}' owns zero curves",
                st.name
            )));
        }
        if st.instruments.is_empty() {
            return Err(CompositeSolverError::InvalidStageConfig(format!(
                "stage '{}' has zero calibration instruments",
                st.name
            )));
        }
        if !st.roughness_penalty.is_finite() || st.roughness_penalty < 0.0 {
            return Err(CompositeSolverError::InvalidStageConfig(format!(
                "stage '{}' roughness_penalty must be finite and >= 0",
                st.name
            )));
        }
        if !st.weights.is_empty() {
            if st.weights.len() != st.instruments.len() {
                return Err(CompositeSolverError::InvalidStageConfig(format!(
                    "stage '{}' weights length does not match instruments length",
                    st.name
                )));
            }
            if st.weights.iter().any(|&w| !w.is_finite() || w <= 0.0) {
                return Err(CompositeSolverError::InvalidStageConfig(format!(
                    "stage '{}' weights must be finite and strictly positive",
                    st.name
                )));
            }
        }
        for entry in &st.curves {
            if entry.curve_idx >= total_curves {
                return Err(CompositeSolverError::InvalidStageConfig(format!(
                    "curve_idx {} out of range 0..{total_curves}",
                    entry.curve_idx
                )));
            }
            if owner_stage[entry.curve_idx].is_some() {
                return Err(CompositeSolverError::InvalidStageConfig(format!(
                    "duplicate curve_idx {} across stages",
                    entry.curve_idx
                )));
            }
            entry.template.validate()?;
            owner_stage[entry.curve_idx] = Some(s_idx);
            templates_opt[entry.curve_idx] = Some(entry.template.clone());
        }
    }

    let templates_by_curve: Vec<CompositeCurveTemplate> = templates_opt
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| {
            CompositeSolverError::InvalidStageConfig(
                "curve indices must cover 0..total_curves contiguously".into(),
            )
        })?;

    // 2. Validate instruments and construct stage dependency DAG (explicit + curve-reference edges).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_stages];
    let mut in_degree: Vec<usize> = vec![0; num_stages];

    for (s_idx, st) in stages.iter().enumerate() {
        for &dep in &st.depends_on_stages {
            if dep >= num_stages {
                return Err(CompositeSolverError::InvalidStageConfig(format!(
                    "stage '{}' depends_on_stages index {dep} out of range",
                    st.name
                )));
            }
            if dep == s_idx {
                return Err(CompositeSolverError::CyclicStageDependency);
            }
            if !adj[dep].contains(&s_idx) {
                adj[dep].push(s_idx);
                in_degree[s_idx] += 1;
            }
        }
        for inst in &st.instruments {
            inst.validate(total_curves)?;
            for c_ref in inst.referenced_curves() {
                let upstream = owner_stage[c_ref].expect("validated curve owner");
                if upstream != s_idx && !adj[upstream].contains(&s_idx) {
                    adj[upstream].push(s_idx);
                    in_degree[s_idx] += 1;
                }
            }
        }
    }

    // Deterministic Kahn topological sort (lowest stage index first).
    let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
    for (s_idx, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            ready.push(Reverse(s_idx));
        }
    }
    let mut topo_order = Vec::with_capacity(num_stages);
    while let Some(Reverse(u)) = ready.pop() {
        topo_order.push(u);
        for &v in &adj[u] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                ready.push(Reverse(v));
            }
        }
    }
    if topo_order.len() != num_stages {
        return Err(CompositeSolverError::CyclicStageDependency);
    }

    // 3. Prepare quote offsets (in input `stages` order) and parameter offsets (in topological stage order).
    let mut stage_quote_offsets = vec![0usize; num_stages];
    let mut quotes = Vec::new();
    for (s_idx, st) in stages.iter().enumerate() {
        stage_quote_offsets[s_idx] = quotes.len();
        for inst in &st.instruments {
            quotes.push(inst.quote());
        }
    }

    let mut prepared_stages = Vec::with_capacity(num_stages);
    let mut curve_z_offsets = vec![0usize; total_curves];
    let mut z_cursor = 0usize;

    for &s_idx in &topo_order {
        let st = &stages[s_idx];
        let mut curve_indices = Vec::with_capacity(st.curves.len());
        let mut local_offsets = Vec::with_capacity(st.curves.len());
        let mut curve_to_local_offset = vec![None; total_curves];
        let mut local_cursor = 0usize;

        for entry in &st.curves {
            curve_indices.push(entry.curve_idx);
            local_offsets.push(local_cursor);
            curve_to_local_offset[entry.curve_idx] = Some(local_cursor);
            curve_z_offsets[entry.curve_idx] = z_cursor + local_cursor;
            local_cursor += entry.template.num_params();
        }

        let n_k = local_cursor;
        if st.roughness_penalty == 0.0 && st.instruments.len() < n_k {
            return Err(CompositeSolverError::SingularSystem {
                stage: st.name.clone(),
            });
        }

        let mut r_pen = DMatrix::zeros(0, 0);
        if st.roughness_penalty > 0. {
            r_pen = DMatrix::zeros(n_k, n_k);
            for (entry, &loc_off) in st.curves.iter().zip(&local_offsets) {
                let r_c = entry.template.roughness_matrix()?;
                let n_p = entry.template.num_params();
                r_pen
                    .view_mut((loc_off, loc_off), (n_p, n_p))
                    .copy_from(&r_c);
            }
        }
        let exact = st.roughness_penalty == 0. && st.instruments.len() == n_k;
        let (weights, roughness_penalty) = normalized_curve_weights(
            &st.weights,
            st.instruments.len(),
            st.roughness_penalty,
            exact,
        )
        .ok_or_else(|| {
            CompositeSolverError::InvalidStageConfig(format!(
                "stage '{}' relative weights are out of range",
                st.name,
            ))
        })?;

        prepared_stages.push(PreparedStage {
            spec_idx: s_idx,
            name: st.name.clone(),
            curve_indices,
            local_offsets,
            curve_to_local_offset,
            n_stage_params: n_k,
            global_z_offset: z_cursor,
            global_quote_offset: stage_quote_offsets[s_idx],
            weights,
            roughness_penalty,
            r_pen,
            instruments: st.instruments.clone(),
        });
        z_cursor += n_k;
    }

    let total_params = z_cursor;
    let mut parameters = vec![0.0_f64; total_params];
    let mut curves = templates_by_curve
        .iter()
        .map(|template| {
            CompositeDiscountCurve::from_template_and_params(
                template,
                &vec![0.; template.num_params()],
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut neg_g_s = DMatrix::zeros(total_params, quotes.len());
    let mut max_optimality_inf_norm = 0.0_f64;
    let mut max_exact_stage_residual = 0.0_f64;

    // 4. Solve stages sequentially in topological DAG order.
    for st in &prepared_stages {
        let n_k = st.n_stage_params;
        let exact = st.roughness_penalty == 0. && st.instruments.len() == n_k;
        let convergence_norm = |f: &DVector<f64>, r: &DVector<f64>| {
            // J' r can vanish before the quotes reprice on flat parts of the objective.
            if exact {
                f.amax().max(r.amax())
            } else {
                f.amax()
            }
        };
        let mut x_k = Vec::with_capacity(n_k);
        for &c_idx in &st.curve_indices {
            x_k.extend(templates_by_curve[c_idx].initial_parameters(0.025)?);
        }

        let (mut obj, mut r_vec, mut j_mat, mut f_opt) =
            evaluate_stage_primal(st, &mut curves, &x_k)?;

        // Check initial Gauss-Newton normal matrix rank to reject structurally singular stages early.
        let build_gn_matrix = |j: &DMatrix<f64>| -> DMatrix<f64> {
            let m_k = st.instruments.len();
            let mut wj = DMatrix::zeros(m_k, n_k);
            for row in 0..m_k {
                let w = st.weights[row];
                for col in 0..n_k {
                    wj[(row, col)] = w * j[(row, col)];
                }
            }
            let mut gn = j.transpose() * wj;
            if st.roughness_penalty > 0.0 {
                gn += st.roughness_penalty * &st.r_pen;
            }
            gn
        };

        let gn0 = build_gn_matrix(&j_mat);
        check_stage_hessian(&gn0, cfg.min_singular_value_ratio, &st.name)?;

        let mut mu = cfg.initial_damping;
        'fit: for _iter in 0..cfg.max_iterations {
            let opt_inf = convergence_norm(&f_opt, &r_vec);
            if opt_inf <= cfg.optimality_tol {
                break;
            }

            // Near the basin, attempt an exact Newton step on F_k(x_k) = 0 for quadratic polish
            // (essential when lambda_pen > 0 or overdetermined with non-zero optimal residual).
            let mut accepted_step = false;
            if opt_inf < 1e-2
                && let Ok(h_exact) = evaluate_stage_optimality_jacobian(st, &curves, &x_k)
                && let Some(dx_newton) = h_exact.lu().solve(&(-&f_opt))
                && dx_newton.iter().all(|d| d.is_finite())
            {
                for alpha in [1.0_f64, 0.5, 0.25] {
                    let x_trial: Vec<f64> = x_k
                        .iter()
                        .zip(dx_newton.iter())
                        .map(|(&x, &dx)| x + alpha * dx)
                        .collect();
                    if let Ok((obj_t, r_t, j_t, f_t)) =
                        evaluate_stage_primal(st, &mut curves, &x_trial)
                    {
                        let f_t_norm = f_t.norm();
                        let in_deep_basin = opt_inf < 1e-6 && alpha == 1.0;
                        if (in_deep_basin || obj_t <= obj + 1e-14 * obj.abs().max(1.0))
                            && f_t_norm < f_opt.norm()
                        {
                            x_k = x_trial;
                            obj = obj_t;
                            r_vec = r_t;
                            j_mat = j_t;
                            f_opt = f_t;
                            accepted_step = true;
                            break;
                        }
                    }
                }
            }

            if accepted_step {
                continue;
            }

            // Damped Levenberg-Marquardt step.
            let gn = build_gn_matrix(&j_mat);
            let mut inner_accepted = false;
            for _sub in 0..25 {
                let mut damped = gn.clone();
                for i in 0..n_k {
                    let scale = damped[(i, i)].abs().max(1.0);
                    damped[(i, i)] += mu * scale;
                }
                let Some(dx) = damped.lu().solve(&(-&f_opt)) else {
                    mu *= cfg.damping_up_factor;
                    continue;
                };
                if dx.iter().any(|d| !d.is_finite()) {
                    mu *= cfg.damping_up_factor;
                    continue;
                }
                let step_inf = dx.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
                let x_trial: Vec<f64> = x_k.iter().zip(dx.iter()).map(|(&x, &d)| x + d).collect();
                if let Ok((obj_t, r_t, j_t, f_t)) = evaluate_stage_primal(st, &mut curves, &x_trial)
                    && (obj_t < obj || f_t.norm() < f_opt.norm() && obj_t <= obj + 1e-15)
                {
                    x_k = x_trial;
                    obj = obj_t;
                    r_vec = r_t;
                    j_mat = j_t;
                    f_opt = f_t;
                    mu = (mu * cfg.damping_down_factor).max(1e-15);
                    inner_accepted = true;
                    if step_inf <= cfg.step_tol
                        && convergence_norm(&f_opt, &r_vec) <= cfg.optimality_tol
                    {
                        break 'fit;
                    }
                    break;
                }
                mu *= cfg.damping_up_factor;
            }

            if !inner_accepted {
                break;
            }
        }

        let (_, mut r_final, mut j_final, mut f_final) =
            evaluate_stage_primal(st, &mut curves, &x_k)?;
        let final_opt_inf = convergence_norm(&f_final, &r_final);
        if final_opt_inf > cfg.optimality_tol {
            return Err(CompositeSolverError::ConvergenceFailure {
                stage: st.name.clone(),
                optimality_norm: final_opt_inf,
                tol: cfg.optimality_tol,
            });
        }
        let mut h_final = evaluate_stage_optimality_jacobian(st, &curves, &x_k)?;
        check_stage_hessian(&h_final, cfg.min_singular_value_ratio, &st.name)?;

        if let Some(dx_polish) = h_final.clone().lu().solve(&(-&f_final))
            && dx_polish.iter().all(|d| d.is_finite())
            && dx_polish.norm() < 1e-8
        {
            let x_pol: Vec<f64> = x_k
                .iter()
                .zip(dx_polish.iter())
                .map(|(&x, &d)| x + d)
                .collect();
            if let Ok((_, r_pol, j_pol, f_pol)) = evaluate_stage_primal(st, &mut curves, &x_pol)
                && convergence_norm(&f_pol, &r_pol)
                    <= final_opt_inf.max(1e-15).min(cfg.optimality_tol)
            {
                x_k = x_pol;
                r_final = r_pol;
                j_final = j_pol;
                f_final = f_pol;
                h_final = evaluate_stage_optimality_jacobian(st, &curves, &x_k)?;
                check_stage_hessian(&h_final, cfg.min_singular_value_ratio, &st.name)?;
            } else {
                evaluate_stage_primal(st, &mut curves, &x_k)?;
            }
        }

        max_optimality_inf_norm = max_optimality_inf_norm.max(f_final.amax());
        if exact {
            max_exact_stage_residual = max_exact_stage_residual.max(r_final.amax());
        }

        // Each residual is model quote minus market quote. Differentiate
        // Jᵀ W r holding all parameters fixed, in the caller's quote order.
        for (i, &w) in st.weights.iter().enumerate() {
            for p in 0..n_k {
                neg_g_s[(st.global_z_offset + p, st.global_quote_offset + i)] = w * j_final[(i, p)];
            }
        }
        parameters[st.global_z_offset..st.global_z_offset + n_k].copy_from_slice(&x_k);
    }

    // 5. Differentiate the coupled stage equations and solve for dz/dq.
    let m_quotes = quotes.len();
    let mut z_dual: Vec<Dual<1>> = parameters.iter().copied().map(Dual::from_value).collect();
    let s_const_dual: Vec<Dual<1>> = quotes.iter().copied().map(Dual::from_value).collect();
    let mut sys = ChainedMultiCurveSystem {
        curves,
        parameters: parameters.clone(),
        quotes,
        stage_execution_order: prepared_stages.iter().map(|p| p.spec_idx).collect(),
        max_optimality_inf_norm,
        max_exact_stage_residual,
        templates_by_curve,
        curve_z_offsets,
        prepared_stages,
        calibrated_parameters: parameters,
        lu_gz_t: DMatrix::<f64>::identity(1, 1).lu(),
        z_s: DMatrix::zeros(total_params, m_quotes),
        stale_jacobian: OnceLock::new(),
    };

    let mut g_z = DMatrix::zeros(total_params, total_params);

    for col in 0..total_params {
        z_dual[col].d[0] = 1.0;
        let dual_curves = sys.build_curves_from_z(&z_dual)?;
        let g_col = sys.evaluate_global_optimality(&dual_curves, &z_dual, &s_const_dual);
        for row in 0..total_params {
            g_z[(row, col)] = g_col[row].d[0];
        }
        z_dual[col].d[0] = 0.0;
    }

    // Cross-stage derivatives make the chained Jacobian asymmetric.
    let singular = || CompositeSolverError::SingularSystem {
        stage: "global_chained_system".into(),
    };
    if g_z.iter().any(|v| !v.is_finite()) {
        return Err(singular());
    }
    let sv = g_z.clone().svd(false, false).singular_values;
    if sv.iter().any(|v| !v.is_finite()) || sv.min() <= cfg.min_singular_value_ratio * sv.amax() {
        return Err(singular());
    }

    let g_z_t = g_z.transpose();
    let lu_gz = g_z.lu();
    let lu_gz_t = g_z_t.lu();
    let z_s = lu_gz
        .solve(&neg_g_s)
        .ok_or_else(|| CompositeSolverError::SingularSystem {
            stage: "global_chained_system".into(),
        })?;

    if z_s.iter().any(|v| !v.is_finite()) {
        return Err(CompositeSolverError::NonFiniteValue(
            "parameter quote Jacobian".into(),
        ));
    }
    sys.lu_gz_t = lu_gz_t;
    sys.z_s = z_s;
    Ok(sys)
}
