//! Polynomial regression designs and limited-memory quasi-Newton optimization
//! on a closed box.

use std::fmt;
mod compact;

/// Number of monomials with total degree at most `degree`, including the
/// intercept. Returns `None` if the binomial coefficient cannot fit in usize.
pub fn total_degree_basis_size(dimension: usize, degree: usize) -> Option<usize> {
    let n = dimension.checked_add(degree)?;
    let k = dimension.min(degree);
    (1..=k).try_fold(1usize, |count, j| {
        usize::try_from(count as u128 * (n - k + j) as u128 / j as u128).ok()
    })
}

/// Exponent vectors in lexicographic order, varying the last coordinate
/// first. Inactive coordinates retain a zero exponent. Returns `None` if
/// the design cannot be represented or its storage cannot be reserved.
pub fn total_degree_multi_indices(active: &[bool], degree: usize) -> Option<Vec<Vec<usize>>> {
    let dimension = active.iter().filter(|&&a| a).count();
    let n = total_degree_basis_size(dimension, degree)?;
    std::alloc::Layout::array::<usize>(n.checked_mul(active.len())?).ok()?;
    let mut indices = Vec::new();
    indices.try_reserve_exact(n).ok()?;
    let mut current = Vec::new();
    current.try_reserve_exact(active.len()).ok()?;
    current.resize(active.len(), 0usize);
    let mut remaining = degree;
    for _ in 0..n {
        let mut row = Vec::new();
        row.try_reserve_exact(active.len()).ok()?;
        row.extend_from_slice(&current);
        indices.push(row);
        // Carry into the previous active coordinate when the budget is spent.
        for j in (0..active.len()).rev() {
            if active[j] && remaining > 0 {
                current[j] += 1;
                remaining -= 1;
                break;
            }
            remaining += current[j];
            current[j] = 0;
        }
    }
    Some(indices)
}

/// Box constraints and stopping criteria for both limited-memory methods.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedLbfgsConfig {
    /// Inclusive lower bounds. Use `f64::NEG_INFINITY` for an unbounded side.
    pub lower: Vec<f64>,
    /// Inclusive upper bounds. Use `f64::INFINITY` for an unbounded side.
    pub upper: Vec<f64>,
    /// Number of `(s,y)` inverse-Hessian correction pairs to retain.
    pub memory: usize,
    /// Infinity norm of the projected gradient at which to stop.
    pub projected_gradient_tol: f64,
    /// Relative objective and step tolerance used for stagnation detection.
    pub relative_f_tol: f64,
    /// Maximum outer iterations.
    pub max_iterations: usize,
    /// Maximum line-search trials per outer iteration.
    pub max_line_search: usize,
    /// Armijo and (strong) Wolfe constants.
    pub armijo_c1: f64,
    pub wolfe_c2: f64,
}

impl Default for ProjectedLbfgsConfig {
    fn default() -> Self {
        Self {
            lower: Vec::new(),
            upper: Vec::new(),
            memory: 8,
            projected_gradient_tol: 1e-8,
            relative_f_tol: 1e-12,
            max_iterations: 1_000,
            max_line_search: 32,
            armijo_c1: 1e-4,
            wolfe_c2: 0.9,
        }
    }
}

/// Why an optimisation call failed before producing a usable result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectedLbfgsError {
    InvalidConfig(&'static str),
    DimensionMismatch { expected: usize, actual: usize },
    InvalidBounds { index: usize },
    NonFiniteEvaluation,
    Callback(String),
    LineSearchFailed,
}

impl fmt::Display for ProjectedLbfgsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(s) => write!(f, "invalid projected L-BFGS configuration: {s}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "projected L-BFGS dimension mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidBounds { index } => {
                write!(f, "invalid projected L-BFGS bounds at index {index}")
            }
            Self::NonFiniteEvaluation => {
                write!(f, "non-finite projected L-BFGS objective evaluation")
            }
            Self::Callback(s) => write!(f, "projected L-BFGS callback failed: {s}"),
            Self::LineSearchFailed => write!(f, "projected L-BFGS feasible line search failed"),
        }
    }
}
impl std::error::Error for ProjectedLbfgsError {}

/// Only the projected-gradient tolerance certifies convergence. Stagnation and
/// iteration exhaustion return the last valid point with `converged = false`.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedLbfgsResult {
    pub solution: Vec<f64>,
    pub objective: f64,
    pub gradient: Vec<f64>,
    pub projected_gradient_norm: f64,
    pub iterations: usize,
    pub converged: bool,
}

fn validate_config(config: &ProjectedLbfgsConfig, n: usize) -> Result<(), ProjectedLbfgsError> {
    if config.lower.len() != n {
        return Err(ProjectedLbfgsError::DimensionMismatch {
            expected: n,
            actual: config.lower.len(),
        });
    }
    if config.upper.len() != n {
        return Err(ProjectedLbfgsError::DimensionMismatch {
            expected: n,
            actual: config.upper.len(),
        });
    }
    if config.memory == 0 {
        return Err(ProjectedLbfgsError::InvalidConfig(
            "memory must be positive",
        ));
    }
    if !config.projected_gradient_tol.is_finite() || config.projected_gradient_tol <= 0.0 {
        return Err(ProjectedLbfgsError::InvalidConfig(
            "projected_gradient_tol must be positive and finite",
        ));
    }
    if !config.relative_f_tol.is_finite() || config.relative_f_tol <= 0.0 {
        return Err(ProjectedLbfgsError::InvalidConfig(
            "relative_f_tol must be positive and finite",
        ));
    }
    if config.max_iterations == 0 || config.max_line_search == 0 {
        return Err(ProjectedLbfgsError::InvalidConfig(
            "iteration and line-search budgets must be positive",
        ));
    }
    if !config.armijo_c1.is_finite()
        || !config.wolfe_c2.is_finite()
        || !(0.0 < config.armijo_c1 && config.armijo_c1 < config.wolfe_c2)
        || config.wolfe_c2 >= 1.0
    {
        return Err(ProjectedLbfgsError::InvalidConfig(
            "require 0 < armijo_c1 < wolfe_c2 < 1",
        ));
    }
    for i in 0..n {
        let lo = config.lower[i];
        let hi = config.upper[i];
        // Infinities are the documented unbounded sentinel; NaNs and reversed
        // finite/infinite intervals are not admissible.
        if lo.is_nan() || hi.is_nan() || lo > hi || lo == f64::INFINITY || hi == f64::NEG_INFINITY {
            return Err(ProjectedLbfgsError::InvalidBounds { index: i });
        }
    }
    Ok(())
}

#[inline]
fn project(x: f64, lo: f64, hi: f64) -> f64 {
    x.max(lo).min(hi)
}

pub(crate) fn projected_grad_inf(x: &[f64], g: &[f64], lo: &[f64], hi: &[f64]) -> (Vec<f64>, f64) {
    let mut pg = Vec::with_capacity(x.len());
    let mut norm: f64 = 0.0;
    for i in 0..x.len() {
        // P(x-g)-x, formed in displacement coordinates so a small live
        // gradient at a large x does not disappear when subtracted from x.
        let step = (-g[i]).clamp(lo[i] - x[i], hi[i] - x[i]);
        norm = norm.max(step.abs());
        pg.push(step);
    }
    (pg, norm)
}

#[inline]
pub(crate) fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn two_loop_direction(g: &[f64], pairs: &[(Vec<f64>, Vec<f64>, f64)]) -> Vec<f64> {
    if pairs.is_empty() {
        return g.iter().map(|v| -v).collect();
    }
    let mut q = g.to_vec();
    let mut alpha = vec![0.0; pairs.len()];
    for (j, (s, y, rho)) in pairs.iter().enumerate().rev() {
        alpha[j] = *rho * dot_slice(s, &q);
        for i in 0..q.len() {
            q[i] -= alpha[j] * y[i];
        }
    }
    let (last_s, last_y, _) = pairs.last().expect("non-empty pair history");
    let sy = dot_slice(last_s, last_y);
    let yy = dot_slice(last_y, last_y);
    let gamma = if yy > 0.0 { sy / yy } else { 1.0 };
    let mut r: Vec<f64> = q.into_iter().map(|v| gamma * v).collect();
    for (j, (s, y, rho)) in pairs.iter().enumerate() {
        let beta = *rho * dot_slice(y, &r);
        for i in 0..r.len() {
            r[i] += s[i] * (alpha[j] - beta);
        }
    }
    r.into_iter().map(|v| -v).collect()
}

fn feasible_direction(x: &[f64], d: &mut [f64], lo: &[f64], hi: &[f64]) {
    for i in 0..d.len() {
        if (x[i] <= lo[i] && d[i] < 0.0) || (x[i] >= hi[i] && d[i] > 0.0) {
            d[i] = 0.0;
        }
    }
}

pub(crate) fn max_feasible_step(x: &[f64], d: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    let mut max_step = f64::INFINITY;
    for i in 0..d.len() {
        if d[i] < 0.0 && lo[i].is_finite() {
            max_step = max_step.min((lo[i] - x[i]) / d[i]);
        } else if d[i] > 0.0 && hi[i].is_finite() {
            max_step = max_step.min((hi[i] - x[i]) / d[i]);
        }
    }
    max_step.max(0.0)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn box_wolfe_line_search<E, F>(
    x: &[f64],
    f0: f64,
    direction: &[f64],
    gd0: f64,
    lo: &[f64],
    hi: &[f64],
    c1: f64,
    c2: f64,
    max_ls: usize,
    require_strict_decrease: bool,
    line_search_failed: E,
    eval_fg: &mut F,
) -> Result<(Vec<f64>, f64, Vec<f64>), E>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), E>,
{
    let cap = max_feasible_step(x, direction, lo, hi);
    let mut step = 1.0_f64.min(cap);
    let mut lower = 0.0_f64;
    let mut upper: Option<f64> = None;
    let mut best: Option<(Vec<f64>, f64, Vec<f64>)> = None;
    for _ in 0..max_ls {
        if step <= 0.0 || !step.is_finite() {
            break;
        }
        let candidate: Vec<f64> = x
            .iter()
            .zip(direction)
            .enumerate()
            .map(|(i, (&xi, &di))| di.mul_add(step, xi).clamp(lo[i], hi[i]))
            .collect();
        if candidate == x {
            // A larger step may cross the next representable coordinate.
            lower = step;
        } else if candidate.iter().any(|v| !v.is_finite()) {
            upper = Some(step);
        } else {
            let (f, g) = eval_fg(&candidate)?;
            let slope = dot_slice(&g, direction);
            if f <= f0 + c1 * step * gd0 {
                let curvature = slope.abs() <= c2 * gd0.abs();
                let at_bound = step == cap;
                if !require_strict_decrease || curvature || at_bound || f < f0 {
                    if best.as_ref().is_none_or(|(_, best_f, _)| f <= *best_f) {
                        best = Some((candidate, f, g));
                    }
                    if curvature || at_bound {
                        break;
                    }
                }
                if slope < 0.0 {
                    lower = step;
                } else {
                    upper = Some(step);
                }
            } else {
                upper = Some(step);
            }
        }
        let next = upper.map_or_else(|| (2.0 * step).min(cap), |hi| lower + 0.5 * (hi - lower));
        if next == step || next <= lower || upper.is_some_and(|hi| next >= hi) {
            break;
        }
        step = next;
    }
    best.ok_or(line_search_failed)
}

fn evaluate<F>(f: &mut F, x: &[f64]) -> Result<(f64, Vec<f64>), ProjectedLbfgsError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), ProjectedLbfgsError>,
{
    let (value, gradient) = ql_ad::TapeScope::probe(|| f(x))?;
    if !value.is_finite() || gradient.len() != x.len() || gradient.iter().any(|v| !v.is_finite()) {
        return Err(if gradient.len() != x.len() {
            ProjectedLbfgsError::DimensionMismatch {
                expected: x.len(),
                actual: gradient.len(),
            }
        } else {
            ProjectedLbfgsError::NonFiniteEvaluation
        });
    }
    Ok((value, gradient))
}

pub use ProjectedLbfgsConfig as LbfgsbConfig;
pub use ProjectedLbfgsError as LbfgsbError;
pub use ProjectedLbfgsResult as LbfgsbResult;

/// Minimize using a projected two-loop inverse-Hessian direction.
pub fn minimize_projected_lbfgs<F>(
    start: &[f64],
    config: &ProjectedLbfgsConfig,
    objective: F,
) -> Result<ProjectedLbfgsResult, ProjectedLbfgsError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), ProjectedLbfgsError>,
{
    minimize_box(start, config, objective, Direction::Projected)
}

/// Minimize using the L-BFGS-B generalized Cauchy point and a Newton step
/// on its free coordinates. `converged` refers to the projected gradient of
/// the accepted point, not a global optimality guarantee.
pub fn minimize_lbfgsb<F>(
    start: &[f64],
    config: &LbfgsbConfig,
    objective: F,
) -> Result<LbfgsbResult, LbfgsbError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), LbfgsbError>,
{
    minimize_box(start, config, objective, Direction::Compact)
}

enum Direction {
    Projected,
    Compact,
}

fn minimize_box<F>(
    start: &[f64],
    config: &LbfgsbConfig,
    mut objective: F,
    method: Direction,
) -> Result<LbfgsbResult, LbfgsbError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), LbfgsbError>,
{
    let n = start.len();
    if n == 0 {
        return Err(ProjectedLbfgsError::InvalidConfig(
            "optimization dimension must be positive",
        ));
    }
    validate_config(config, n)?;
    if start.iter().any(|v| !v.is_finite()) {
        return Err(ProjectedLbfgsError::NonFiniteEvaluation);
    }
    let mut x: Vec<f64> = start
        .iter()
        .enumerate()
        .map(|(i, v)| project(*v, config.lower[i], config.upper[i]))
        .collect();
    let (mut value, mut gradient) = evaluate(&mut objective, &x)?;
    let mut pairs: Vec<(Vec<f64>, Vec<f64>, f64)> = Vec::new();
    let (mut pg, mut pg_norm) = projected_grad_inf(&x, &gradient, &config.lower, &config.upper);
    let mut iterations = 0;
    while iterations < config.max_iterations && pg_norm > config.projected_gradient_tol {
        let mut direction = match method {
            Direction::Projected => {
                // Hold a stationary bound coordinate fixed while optimizing free coordinates.
                let tangent_gradient: Vec<f64> = gradient
                    .iter()
                    .zip(&pg)
                    .map(|(&g, &p)| if p == 0.0 { 0.0 } else { g })
                    .collect();
                let mut d = two_loop_direction(&tangent_gradient, &pairs);
                for i in 0..n {
                    if pg[i] == 0.0 && (x[i] == config.lower[i] || x[i] == config.upper[i]) {
                        d[i] = 0.0;
                    }
                }
                d
            }
            Direction::Compact => {
                compact::model_direction(&x, &gradient, &config.lower, &config.upper, &pairs)
                    .unwrap_or_else(|| {
                        // Identity model when a compact history is numerically unusable.
                        pairs.clear();
                        pg.clone()
                    })
            }
        };
        feasible_direction(&x, &mut direction, &config.lower, &config.upper);
        let mut gd0 = dot_slice(&gradient, &direction);
        if !gd0.is_finite() || gd0 >= 0.0 {
            direction.clone_from(&pg);
            gd0 = dot_slice(&gradient, &direction);
        }
        if !gd0.is_finite() || gd0 >= 0.0 {
            return Err(ProjectedLbfgsError::LineSearchFailed);
        }
        let (new_x, new_value, new_gradient) = box_wolfe_line_search(
            &x,
            value,
            &direction,
            gd0,
            &config.lower,
            &config.upper,
            config.armijo_c1,
            config.wolfe_c2,
            config.max_line_search,
            true,
            ProjectedLbfgsError::LineSearchFailed,
            &mut |candidate| evaluate(&mut objective, candidate),
        )?;
        let s: Vec<_> = new_x.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<_> = new_gradient
            .iter()
            .zip(&gradient)
            .map(|(a, b)| a - b)
            .collect();
        let stagnant = (new_value - value).abs() <= config.relative_f_tol * (1.0 + value.abs())
            && s.iter()
                .zip(&x)
                .all(|(dx, xi)| dx.abs() / xi.abs().max(1.0) <= config.relative_f_tol);
        iterations += 1;
        x = new_x;
        value = new_value;
        gradient = new_gradient;
        (pg, pg_norm) = projected_grad_inf(&x, &gradient, &config.lower, &config.upper);
        if stagnant || pg_norm <= config.projected_gradient_tol {
            break;
        }
        let sy = dot_slice(&s, &y);
        let yy = dot_slice(&y, &y);
        let ss = dot_slice(&s, &s);
        if sy.is_finite()
            && sy.recip().is_finite()
            && yy > 0.0
            && sy > 1e-12 * ss.sqrt() * yy.sqrt()
        {
            if pairs.len() == config.memory {
                pairs.remove(0);
            }
            pairs.push((s, y, sy.recip()));
        }
    }
    Ok(ProjectedLbfgsResult {
        solution: x,
        objective: value,
        gradient,
        projected_gradient_norm: pg_norm,
        iterations,
        converged: pg_norm <= config.projected_gradient_tol,
    })
}
