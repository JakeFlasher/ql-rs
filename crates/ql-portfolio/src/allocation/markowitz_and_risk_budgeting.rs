//! Markowitz mean-variance, risk budgeting, Mean-CVaR, Kelly, and dense allocation solvers.

use ql_ad::{Real, TapeScope};
use thiserror::Error;

#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum AllocationError {
    #[error("singular covariance or view matrix")]
    SingularCovariance,
    #[error("invalid matrix dimensions")]
    InvalidDimensions,
    #[error("infeasible box bounds")]
    InfeasibleBounds,
}

/// Solve without implicit regularization; all arithmetic retains the input jets.
pub fn try_solve_dense_allocation_v16<T: Real>(
    a: &[Vec<T>],
    b: &[T],
) -> Result<Vec<T>, &'static str> {
    TapeScope::rollback_on_err(|| checked_dense_solve(a, b))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinearSolveFailure {
    InvalidSystem,
    Singular,
    NonFiniteSolution,
}

fn gauss_jordan_solve<T: Real>(
    a: &[Vec<T>],
    b: &[T],
    pivot_rel_tol: f64,
    min_pivot_tol: f64,
    normalize_extreme_scales: bool,
) -> Result<(Vec<T>, f64), LinearSolveFailure> {
    let n = b.len();
    if n == 0
        || a.len() != n
        || a.iter().any(|r| r.len() != n)
        || a.iter().flatten().chain(b).any(|x| !x.all_lanes_finite())
    {
        return Err(LinearSolveFailure::InvalidSystem);
    }
    let scale = a
        .iter()
        .flatten()
        .map(|v| v.val().abs())
        .fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale == 0.0 {
        return Err(LinearSolveFailure::Singular);
    }
    // Keep the ordinary operation tree; normalize only at extreme scales when enabled.
    let normalizer = if normalize_extreme_scales
        && (scale < f64::MIN_POSITIVE.sqrt() || scale > f64::MAX.sqrt())
    {
        scale
    } else {
        1.0
    };
    let pivot_tol = (pivot_rel_tol * (scale / normalizer)).max(min_pivot_tol);
    let mut m: Vec<Vec<T>> = a
        .iter()
        .zip(b)
        .map(|(row, &rhs)| {
            row.iter()
                .copied()
                .chain([rhs])
                .map(|v| if normalizer == 1.0 { v } else { v / normalizer })
                .collect()
        })
        .collect();
    for i in 0..n {
        let p = (i + 1..n).fold(i, |best, row| {
            if m[row][i].val().abs() > m[best][i].val().abs() {
                row
            } else {
                best
            }
        });
        m.swap(i, p);
        let pivot = m[i][i];
        if !pivot.all_lanes_finite() || pivot.val().abs() <= pivot_tol {
            return Err(LinearSolveFailure::Singular);
        }
        for value in &mut m[i][i..=n] {
            *value /= pivot;
        }
        for r in 0..n {
            if r != i {
                let factor = m[r][i];
                for j in i..=n {
                    let v = m[i][j];
                    m[r][j] -= factor * v;
                }
            }
        }
    }
    let x: Vec<T> = m.into_iter().map(|row| row[n]).collect();
    if x.iter().any(|v| !v.all_lanes_finite()) {
        return Err(LinearSolveFailure::NonFiniteSolution);
    }
    Ok((x, scale))
}

pub(crate) fn checked_dense_solve<T: Real>(a: &[Vec<T>], b: &[T]) -> Result<Vec<T>, &'static str> {
    let n = b.len();
    let (x, scale) = gauss_jordan_solve(a, b, 16.0 * f64::EPSILON * n as f64, 0.0, true).map_err(
        |err| match err {
            LinearSolveFailure::InvalidSystem => "invalid linear system",
            LinearSolveFailure::Singular => "singular linear system",
            LinearSolveFailure::NonFiniteSolution => "non-finite linear solution",
        },
    )?;
    for (row, &rhs) in a.iter().zip(b) {
        let (value, norm) =
            row.iter()
                .zip(&x)
                .fold((0.0, (rhs.val() / scale).abs()), |(v, n), (a, x)| {
                    let term = (a.val() / scale) * x.val();
                    (v + term, n + term.abs())
                });
        if !value.is_finite()
            || (value - rhs.val() / scale).abs() > 128.0 * f64::EPSILON * n as f64 * norm
        {
            return Err("linear solve residual");
        }
    }
    Ok(x)
}

// Nonfallible compatibility callers propagate invalid systems as NaNs, never invented pivots.
pub(super) fn solve_dense_alloc<T: Real>(a: &[Vec<T>], b: &[T]) -> Vec<T> {
    checked_dense_solve(a, b).unwrap_or_else(|_| vec![T::from_f64(f64::NAN); b.len()])
}

pub(super) fn invert_with_solver<T: Real, E, F>(
    n: usize,
    mut solve_col: F,
) -> Result<Vec<Vec<T>>, E>
where
    F: FnMut(&[T]) -> Result<Vec<T>, E>,
{
    let mut inverse = vec![vec![T::zero(); n]; n];
    for j in 0..n {
        let mut rhs = vec![T::zero(); n];
        rhs[j] = T::one();
        let column = solve_col(&rhs)?;
        for (row, value) in inverse.iter_mut().zip(column) {
            row[j] = value;
        }
    }
    Ok(inverse)
}

pub(super) fn invm<T: Real>(a: &[Vec<T>]) -> Vec<Vec<T>> {
    invert_with_solver::<T, std::convert::Infallible, _>(a.len(), |rhs| {
        Ok(solve_dense_alloc(a, rhs))
    })
    .unwrap()
}

/// AD-preserving Gaussian elimination with partial pivoting.  Pivot choice is
/// primal-only, but every row operation is performed in `T`, so Dual/Dual2
/// and TapeVar derivatives survive the solve.
pub fn solve_linear_generic<T: Real>(a: &[Vec<T>], b: &[T]) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        gauss_jordan_solve(a, b, 1e-14, f64::MIN_POSITIVE, false)
            .map(|(x, _)| x)
            .map_err(|err| match err {
                LinearSolveFailure::InvalidSystem => AllocationError::InvalidDimensions,
                LinearSolveFailure::Singular | LinearSolveFailure::NonFiniteSolution => {
                    AllocationError::SingularCovariance
                }
            })
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct BoxConstrainedMarkowitzSpec<T: Real> {
    pub covariance: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub risk_aversion: T,
    pub lower_bounds: Vec<T>,
    pub upper_bounds: Vec<T>,
}

pub fn try_box_constrained_markowitz_weights<T: Real>(
    s: &BoxConstrainedMarkowitzSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.expected_returns.len();
        if n == 0
            || s.covariance.len() != n
            || s.covariance.iter().any(|r| r.len() != n)
            || s.lower_bounds.len() != n
            || s.upper_bounds.len() != n
            || !s.risk_aversion.all_lanes_finite()
            || s.covariance
                .iter()
                .flat_map(|r| r.iter())
                .any(|x| !x.all_lanes_finite())
            || s.expected_returns.iter().any(|x| !x.all_lanes_finite())
            || s.lower_bounds
                .iter()
                .chain(s.upper_bounds.iter())
                .any(|x| !x.all_lanes_finite())
        {
            return Err(AllocationError::InvalidDimensions);
        }
        if s.risk_aversion.val() <= 0.0 {
            return Err(AllocationError::InvalidDimensions);
        }
        let lower_sum = s.lower_bounds.iter().map(|x| x.val()).sum::<f64>();
        let upper_sum = s.upper_bounds.iter().map(|x| x.val()).sum::<f64>();
        if s.lower_bounds
            .iter()
            .zip(&s.upper_bounds)
            .any(|(l, u)| l.val() > u.val() + 1e-12)
            || lower_sum > 1.0 + 1e-12
            || upper_sum < 1.0 - 1e-12
        {
            return Err(AllocationError::InfeasibleBounds);
        }
        // Choose bounds in f64 and lift only the final partition onto an AD tape.
        let values = |xs: &[T]| xs.iter().map(|x| x.val()).collect::<Vec<_>>();
        let primal = BoxConstrainedMarkowitzSpec {
            covariance: s.covariance.iter().map(|row| values(row)).collect(),
            expected_returns: values(&s.expected_returns),
            risk_aversion: s.risk_aversion.val(),
            lower_bounds: values(&s.lower_bounds),
            upper_bounds: values(&s.upper_bounds),
        };
        validate_covariance(&primal.covariance, true)?;
        // A binding budget fixes the portfolio even for a singular covariance.
        if lower_sum >= 1.0 {
            return Ok(s.lower_bounds.clone());
        }
        if upper_sum <= 1.0 {
            return Ok(s.upper_bounds.clone());
        }
        let state = markowitz_active_set(&primal)?;
        let weights = solve_markowitz_partition(s, &state)?;
        if (weights.iter().map(|x| x.val()).sum::<f64>() - 1.).abs() > 1e-10 {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(weights)
    })
}

const MARKOWITZ_REL_TOL: f64 = 1e-10;

// The budget makes a common return constant. Center same-sign returns
// without increasing any magnitude or subtracting opposite extremes.
fn common_return(a: f64, b: f64) -> f64 {
    0.0_f64.clamp(a.min(b), a.max(b))
}

fn markowitz_active_set(s: &BoxConstrainedMarkowitzSpec<f64>) -> Result<Vec<i8>, AllocationError> {
    let n = s.expected_returns.len();
    let (lo, hi) = (&s.lower_bounds, &s.upper_bounds);
    // -1 lower, +1 upper, 0 free. Equality bounds never release.
    let mut state: Vec<_> = (0..n)
        .map(|i| if lo[i] == hi[i] { -1 } else { 0 })
        .collect();
    let mut current = vec![1.0 / n as f64; n];
    if (0..n).any(|i| current[i] < lo[i] || current[i] > hi[i]) {
        current = project_capped_simplex(&current, lo, hi)?;
    }
    for _ in 0..(4 * n + 16) {
        let target = solve_markowitz_partition(s, &state)?;
        // Only the last free weight, fixed by the budget, needs a rounding allowance.
        let tolerance = if state.iter().filter(|&&side| side == 0).count() == 1 {
            1e-11
        } else {
            0.
        };
        // Follow the feasible segment toward the reduced minimum up to the first blocking bound.
        let mut blocker: Option<(usize, i8, f64)> = None;
        for i in 0..n {
            if state[i] != 0 {
                continue;
            }
            let (bound, side) = if target[i] < lo[i] - tolerance {
                (lo[i], -1)
            } else if target[i] > hi[i] + tolerance {
                (hi[i], 1)
            } else {
                continue;
            };
            let step = (bound - current[i]) / (target[i] - current[i]);
            if !step.is_finite() {
                return Err(AllocationError::SingularCovariance);
            }
            if blocker.is_none_or(|(_, _, best)| step < best) {
                blocker = Some((i, side, step));
            }
        }
        if let Some((i, side, step)) = blocker {
            let step = step.clamp(0.0, 1.0);
            for j in 0..n {
                current[j] += step * (target[j] - current[j]);
            }
            current[i] = if side < 0 { lo[i] } else { hi[i] };
            state[i] = side;
            continue;
        }
        current = target;

        let marginal_risk = |i: usize| {
            let (exposure, magnitude) = s.covariance[i]
                .iter()
                .zip(&current)
                .map(|(c, w)| c * w)
                .fold((0., 0.), |(sum, norm), v| (sum + v, norm + v.abs()));
            (
                s.risk_aversion * exposure,
                s.risk_aversion * magnitude,
                s.expected_returns[i],
            )
        };
        // Estimate the common multiplier from the free row least exposed to cancellation.
        let (reference, _, ref_mu) = (0..n)
            .filter(|&i| state[i] == 0)
            .map(marginal_risk)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or(AllocationError::SingularCovariance)?;
        if !reference.is_finite() {
            return Err(AllocationError::SingularCovariance);
        }
        let mut release = None;
        let mut worst = 0.0;
        for i in 0..n {
            if state[i] == 0 || lo[i] == hi[i] {
                continue;
            }
            let (risk, norm, mu) = marginal_risk(i);
            let offset = common_return(ref_mu, mu);
            let lambda = (ref_mu - offset) - reference;
            let mu = mu - offset;
            let violation = state[i] as f64 * (risk - mu + lambda);
            let scale = norm.max(mu.abs()).max(lambda.abs());
            if !violation.is_finite() || !scale.is_finite() {
                return Err(AllocationError::SingularCovariance);
            }
            if violation > worst && violation > MARKOWITZ_REL_TOL * scale {
                release = Some(i);
                worst = violation;
            }
        }
        let Some(i) = release else {
            return Ok(state);
        };
        state[i] = 0;
    }
    Err(AllocationError::SingularCovariance)
}

fn solve_markowitz_partition<T: Real>(
    s: &BoxConstrainedMarkowitzSpec<T>,
    state: &[i8],
) -> Result<Vec<T>, AllocationError> {
    let mut w = vec![T::zero(); state.len()];
    let mut free = Vec::new();
    let mut fixed = T::zero();
    for (i, &side) in state.iter().enumerate() {
        if side == 0 {
            free.push(i);
        } else {
            w[i] = if side < 0 {
                s.lower_bounds[i]
            } else {
                s.upper_bounds[i]
            };
            fixed += w[i];
        }
    }
    let m = free.len();
    if m == 1 {
        w[free[0]] = T::one() - fixed;
    } else if m > 1 {
        let variances = free.iter().map(|&i| s.covariance[i][i].val());
        let max = variances.clone().fold(0., f64::max);
        let min = variances.filter(|&v| v > 0.).fold(max, f64::min);
        // Change coordinates w = D y if the largest variance obscures smaller free assets.
        let unit = if min <= max * MARKOWITZ_REL_TOL {
            min
        } else {
            max
        };
        let scale = unit * s.risk_aversion.val();
        let offset = free
            .iter()
            .map(|&i| s.expected_returns[i].val())
            .reduce(common_return)
            .unwrap_or_default();
        let adjust = |x: T, i: usize| {
            let variance = s.covariance[i][i].val();
            if variance > unit {
                x * (unit.sqrt() / variance.sqrt())
            } else {
                x
            }
        };
        let mut a = vec![vec![T::zero(); m + 1]; m + 1];
        let mut b = vec![T::zero(); m + 1];
        for (ii, &i) in free.iter().enumerate() {
            for (jj, &j) in free.iter().enumerate() {
                a[ii][jj] = adjust(adjust(s.risk_aversion * s.covariance[i][j], i), j);
            }
            // Match the budget constraint to the curvature scale for relative pivoting.
            a[ii][m] = adjust(T::from_f64(scale), i);
            a[m][ii] = a[ii][m];
            b[ii] = s.expected_returns[i]
                - offset
                - (0..state.len())
                    .filter(|&j| state[j] != 0)
                    .map(|j| s.risk_aversion * s.covariance[i][j] * w[j])
                    .fold(T::zero(), |x, y| x + y);
            b[ii] = adjust(b[ii], i);
        }
        b[m] = (T::one() - fixed) * scale;
        let (solution, _) = gauss_jordan_solve(&a, &b, 1e-14, f64::MIN_POSITIVE, true)
            .map_err(|_| AllocationError::SingularCovariance)?;
        for (&i, &weight) in free.iter().zip(&solution) {
            w[i] = adjust(weight, i);
        }
    }
    if w.iter().any(|x| !x.all_lanes_finite()) {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(w)
}

pub fn box_constrained_markowitz_weights<T: Real>(s: &BoxConstrainedMarkowitzSpec<T>) -> Vec<T> {
    try_box_constrained_markowitz_weights(s).expect("feasible Markowitz bounds")
}

pub fn try_long_only_markowitz_weights<T: Real>(
    covariance: &[Vec<T>],
    expected_returns: &[T],
    risk_aversion: T,
) -> Result<Vec<T>, AllocationError> {
    let n = expected_returns.len();
    try_box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
        covariance: covariance.to_vec(),
        expected_returns: expected_returns.to_vec(),
        risk_aversion,
        lower_bounds: vec![T::zero(); n],
        upper_bounds: vec![T::one(); n],
    })
}

pub fn long_only_markowitz_weights<T: Real>(
    covariance: &[Vec<T>],
    expected_returns: &[T],
    risk_aversion: T,
) -> Vec<T> {
    try_long_only_markowitz_weights(covariance, expected_returns, risk_aversion)
        .expect("feasible long-only Markowitz inputs")
}

pub fn try_markowitz_minimum_variance_weights<T: Real>(
    cov: &[Vec<T>],
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = cov.len();
        if n == 0
            || cov.iter().any(|r| r.len() != n)
            || cov.iter().flatten().any(|x| !x.all_lanes_finite())
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let ones = vec![T::one(); n];
        let x = solve_linear_generic(cov, &ones)?;
        let z = x.iter().fold(T::zero(), |a, b| a + *b);
        if !z.all_lanes_finite() || z.val().abs() <= 1e-14 {
            return Err(AllocationError::SingularCovariance);
        }
        let weights: Vec<T> = x.into_iter().map(|x| x / z).collect();
        if weights.iter().any(|w| !w.all_lanes_finite()) {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(weights)
    })
}

pub fn markowitz_minimum_variance_weights<T: Real>(cov: &[Vec<T>]) -> Vec<T> {
    try_markowitz_minimum_variance_weights(cov).expect("valid covariance matrix")
}

pub fn try_markowitz_tangency_weights<T: Real>(
    cov: &[Vec<T>],
    excess: &[T],
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = cov.len();
        if n == 0
            || excess.len() != n
            || cov.iter().any(|r| r.len() != n)
            || cov.iter().flatten().any(|x| !x.all_lanes_finite())
            || excess.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let x = solve_linear_generic(cov, excess)?;
        let z = x.iter().fold(T::zero(), |a, b| a + *b);
        if !z.all_lanes_finite() || z.val().abs() <= 1e-14 {
            return Err(AllocationError::SingularCovariance);
        }
        let weights: Vec<T> = x.into_iter().map(|x| x / z).collect();
        if weights.iter().any(|w| !w.all_lanes_finite()) {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(weights)
    })
}

pub fn markowitz_tangency_weights<T: Real>(cov: &[Vec<T>], excess: &[T]) -> Vec<T> {
    try_markowitz_tangency_weights(cov, excess).expect("valid covariance matrix")
}

#[derive(Clone, Debug, PartialEq)]
pub struct RobustMarkowitzSpec<T: Real> {
    pub covariance: Vec<Vec<T>>,
    pub return_uncertainty_cov: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub risk_aversion: T,
    pub uncertainty_radius: T,
    pub lower_bounds: Vec<T>,
    pub upper_bounds: Vec<T>,
}

pub fn try_robust_markowitz_weights<T: Real>(
    s: &RobustMarkowitzSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.expected_returns.len();
        // Validate shapes before indexing in the fixed-point loop, and require
        // a non-negative radius for the adversarial covariance adjustment.
        if n == 0
            || s.covariance.len() != n
            || s.covariance.iter().any(|r| r.len() != n)
            || s.return_uncertainty_cov.len() != n
            || s.return_uncertainty_cov.iter().any(|r| r.len() != n)
            || s.lower_bounds.len() != n
            || s.upper_bounds.len() != n
            || !s.risk_aversion.all_lanes_finite()
            || s.risk_aversion.val() <= 0.0
            || !s.uncertainty_radius.all_lanes_finite()
            || s.uncertainty_radius.val() < 0.0
            || s.expected_returns
                .iter()
                .chain(s.lower_bounds.iter())
                .chain(s.upper_bounds.iter())
                .any(|x| !x.all_lanes_finite())
            || s.covariance
                .iter()
                .chain(s.return_uncertainty_cov.iter())
                .flat_map(|r| r.iter())
                .any(|x| !x.all_lanes_finite())
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let mut cov = s.covariance.clone();
        let mut w = try_box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
            covariance: cov.clone(),
            expected_returns: s.expected_returns.clone(),
            risk_aversion: s.risk_aversion,
            lower_bounds: s.lower_bounds.clone(),
            upper_bounds: s.upper_bounds.clone(),
        })?;
        for iter in 0..32 {
            let mut ow = T::zero();
            for i in 0..n {
                for j in 0..n {
                    ow += w[i] * s.return_uncertainty_cov[i][j] * w[j];
                }
            }
            let scale = s.uncertainty_radius / (ow + T::from_f64(1e-16)).sqrt();
            for i in 0..n {
                for j in 0..n {
                    cov[i][j] = s.covariance[i][j]
                        + scale * s.return_uncertainty_cov[i][j]
                            / s.risk_aversion.max_val(T::from_f64(1e-12));
                }
            }
            let nw = try_box_constrained_markowitz_weights(&BoxConstrainedMarkowitzSpec {
                covariance: cov.clone(),
                expected_returns: s.expected_returns.clone(),
                risk_aversion: s.risk_aversion,
                lower_bounds: s.lower_bounds.clone(),
                upper_bounds: s.upper_bounds.clone(),
            })?;
            if iter >= 16
                && nw
                    .iter()
                    .zip(&w)
                    .all(|(a, b)| (a.val() - b.val()).abs() < 1e-14)
            {
                w = nw;
                break;
            }
            w = nw;
        }
        if w.iter().any(|x| !x.all_lanes_finite()) {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(w)
    })
}

pub fn robust_markowitz_weights<T: Real>(s: &RobustMarkowitzSpec<T>) -> Vec<T> {
    try_robust_markowitz_weights(s).expect("valid robust Markowitz inputs")
}

fn validate_covariance(c: &[Vec<f64>], allow_singular: bool) -> Result<(), AllocationError> {
    let n = c.len();
    let max_diag = (0..n).map(|i| c[i][i].abs()).fold(0.0_f64, f64::max);
    if allow_singular && max_diag == 0.0 && c.iter().flatten().all(|&x| x == 0.) {
        return Ok(());
    }
    if !max_diag.is_finite() || max_diag <= 0.0 {
        return Err(AllocationError::SingularCovariance);
    }
    let tol = 16.0 * f64::EPSILON * n as f64;
    let mut diag = (0..n).map(|i| c[i][i]).collect::<Vec<_>>();
    if diag.iter().any(|&v| v < 0.0) {
        return Err(AllocationError::SingularCovariance);
    }
    // Test semidefiniteness in correlation units so an unrelated variance
    // cannot make an indefinite block look numerically zero.
    let vol: Vec<_> = diag.iter().map(|v| v.sqrt()).collect();
    for v in &mut diag {
        *v = if allow_singular && *v > 0. {
            1.
        } else {
            *v / max_diag
        };
    }
    let mut order = (0..n).collect::<Vec<_>>();
    let mut l = vec![vec![0.0_f64; n]; n];
    for k in 0..n {
        // Pivot on the largest remaining variance before treating small residuals as zero.
        if allow_singular {
            let best = (k + 1..n).fold(k, |p, j| {
                if diag[order[j]] > diag[order[p]] {
                    j
                } else {
                    p
                }
            });
            order.swap(k, best);
        }
        let i = order[k];
        let pivot = diag[i];
        if !pivot.is_finite() || pivot < -tol || (!allow_singular && pivot <= tol) {
            return Err(AllocationError::SingularCovariance);
        }
        let root = pivot.max(0.).sqrt();
        for &j in &order[k + 1..] {
            let normalize = |x: f64| {
                if allow_singular && x != 0. {
                    x / vol[i].min(vol[j]) / vol[i].max(vol[j])
                } else {
                    x / max_diag
                }
            };
            let mut sum = normalize(c[j][i]);
            if (sum - normalize(c[i][j])).abs() > tol {
                return Err(AllocationError::InvalidDimensions);
            }
            for h in 0..k {
                sum -= l[i][h] * l[j][h];
            }
            if !sum.is_finite() || (pivot <= tol && sum.abs() > tol) {
                return Err(AllocationError::SingularCovariance);
            }
            if pivot > tol {
                l[j][k] = sum / root;
                diag[j] -= l[j][k] * l[j][k];
            }
        }
    }
    Ok(())
}

fn ccd(c: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>, AllocationError> {
    let n = b.len();
    let mut y = b.iter().map(|x| x.sqrt()).collect::<Vec<_>>();
    for _ in 0..5000 {
        let mut max: f64 = 0.0;
        for i in 0..n {
            let off = (0..n)
                .filter(|&j| j != i)
                .map(|j| c[i][j] * y[j])
                .sum::<f64>();
            let diag = c[i][i];
            let disc = off * off + 4.0 * diag * b[i];
            if !disc.is_finite() || disc < 0.0 || diag <= 0.0 {
                return Err(AllocationError::SingularCovariance);
            }
            let ny = (-off + disc.sqrt()) / (2.0 * diag);
            if !ny.is_finite() || ny <= 0.0 {
                return Err(AllocationError::SingularCovariance);
            }
            max = max.max((ny - y[i]).abs());
            y[i] = ny;
        }
        if max < 1e-14 {
            break;
        }
    }
    for _ in 0..8 {
        let f = (0..n)
            .map(|i| (0..n).map(|j| c[i][j] * y[j]).sum::<f64>() - b[i] / y[i])
            .collect::<Vec<_>>();
        let converged = (0..n).all(|i| f[i].abs() <= 1e-13 * (1.0 + (b[i] / y[i]).abs()));
        if converged {
            break;
        }
        let h = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            c[i][j] + b[i] / (y[i] * y[i])
                        } else {
                            c[i][j]
                        }
                    })
                    .collect()
            })
            .collect::<Vec<Vec<_>>>();
        let d = solve_linear_generic::<f64>(&h, &f)?;
        let mut alpha = 1.0_f64;
        while alpha > 1e-8 && (0..n).any(|i| y[i] - alpha * d[i] <= 0.0) {
            alpha *= 0.5;
        }
        if (0..n).any(|i| y[i] - alpha * d[i] <= 0.0) {
            return Err(AllocationError::SingularCovariance);
        }
        for i in 0..n {
            y[i] -= alpha * d[i];
        }
    }
    if y.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(AllocationError::SingularCovariance);
    }
    let residual_ok = (0..n).all(|i| {
        let res = (0..n).map(|j| c[i][j] * y[j]).sum::<f64>() - b[i] / y[i];
        res.is_finite() && res.abs() <= 1e-10 * (1.0 + (b[i] / y[i]).abs())
    });
    if !residual_ok {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(y)
}

pub fn try_risk_budgeting_weights<T: Real>(
    cov: &[Vec<T>],
    budgets: &[T],
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = cov.len();
        if n == 0
            || budgets.len() != n
            || cov.iter().any(|r| r.len() != n)
            || budgets
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
            || cov
                .iter()
                .flat_map(|r| r.iter())
                .any(|x| !x.all_lanes_finite())
        {
            return Err(AllocationError::InvalidDimensions);
        }
        // Risk budgeting requires a symmetric positive-definite covariance matrix.
        let max_diag = (0..n)
            .map(|i| cov[i][i].val().abs())
            .fold(0.0_f64, f64::max);
        let sym_tol = 1e-10 * max_diag.max(1.0);
        for i in 0..n {
            if cov[i][i].val() <= 0.0 {
                return Err(AllocationError::SingularCovariance);
            }
            for j in (i + 1)..n {
                if (cov[i][j].val() - cov[j][i].val()).abs() > sym_tol {
                    return Err(AllocationError::InvalidDimensions);
                }
            }
        }
        let mut cf = vec![vec![0.0_f64; n]; n];
        for i in 0..n {
            cf[i][i] = cov[i][i].val() / max_diag;
            for j in (i + 1)..n {
                let avg = 0.5 * (cov[i][j].val() / max_diag + cov[j][i].val() / max_diag);
                cf[i][j] = avg;
                cf[j][i] = avg;
            }
        }
        validate_covariance(&cf, false)?;
        let sum = budgets.iter().map(|x| x.val()).sum::<f64>();
        if !sum.is_finite() || sum <= 0.0 {
            return Err(AllocationError::InvalidDimensions);
        }
        let b = budgets.iter().map(|x| x.val() / sum).collect::<Vec<_>>();
        let y = ccd(&cf, &b)?;

        // Lift primal y* into T via 2 full generic Newton-IFT steps on
        // F(y, Sigma / c, b) = (Sigma / c) y - b / y = 0 with primal constant c = max_diag,
        // preserving exact scale invariance and 1st/2nd-order AD derivatives across 1e-300..1e300.
        let budget_sum_t = budgets.iter().fold(T::zero(), |a, x| a + *x);
        let b_t: Vec<T> = budgets.iter().map(|&x| x / budget_sum_t).collect();
        let cov_norm: Vec<Vec<T>> = cov
            .iter()
            .map(|row| row.iter().map(|&v| v / max_diag).collect())
            .collect();
        let mut yt: Vec<T> = y.into_iter().map(T::from_f64).collect();
        let mut f_t = vec![T::zero(); n];
        let mut h_t = vec![vec![T::zero(); n]; n];
        for _ in 0..2 {
            for i in 0..n {
                let mut cy_i = T::zero();
                for j in 0..n {
                    let cij = cov_norm[i][j];
                    cy_i += cij * yt[j];
                    h_t[i][j] = if i == j {
                        cij + b_t[i] / (yt[i] * yt[i])
                    } else {
                        cij
                    };
                }
                f_t[i] = cy_i - b_t[i] / yt[i];
            }
            let delta = solve_linear_generic::<T>(&h_t, &f_t)?;
            for i in 0..n {
                yt[i] -= delta[i];
            }
        }
        let z = yt.iter().fold(T::zero(), |a, x| a + *x);
        if !z.all_lanes_finite() || z.val().abs() <= 1e-14 {
            return Err(AllocationError::SingularCovariance);
        }
        let weights: Vec<T> = yt.into_iter().map(|x| x / z).collect();
        if weights.iter().any(|w| !w.all_lanes_finite()) {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(weights)
    })
}

pub fn risk_budgeting_weights<T: Real>(cov: &[Vec<T>], budgets: &[T]) -> Vec<T> {
    try_risk_budgeting_weights(cov, budgets).expect("valid risk-budgeting covariance and budgets")
}

pub fn equal_risk_contribution_weights<T: Real>(cov: &[Vec<T>]) -> Vec<T> {
    let n = cov.len();
    if n == 0 {
        return Vec::new();
    }
    risk_budgeting_weights(cov, &vec![T::one() / n as f64; n])
}

pub fn euler_risk_contributions<T: Real>(cov: &[Vec<T>], w: &[T]) -> (T, Vec<T>) {
    let mut q = T::zero();
    for i in 0..w.len() {
        for j in 0..w.len() {
            q += w[i] * cov[i][j] * w[j];
        }
    }
    let sig = q.sqrt();
    let rc = (0..w.len())
        .map(|i| {
            w[i] * (0..w.len())
                .map(|j| cov[i][j] * w[j])
                .fold(T::zero(), |a, x| a + x)
                / sig
        })
        .collect();
    (sig, rc)
}

/// Specification for the Boudt, Peterson & Croux (2008, J. Risk) / Litterman (2003, Ch. 7)
/// Cornish-Fisher fourth-moment Modified-VaR (MVaR) tail-risk budget allocation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudtCornishFisherMvarSpec<T: Real> {
    /// Initial weight $w_1 \in (0, 1)$ of asset 1 (with $w_2 = 1 - w_1$).
    pub initial_weight_w1: T,
    /// Target tail-risk budget share $b_1 \in (0, 1)$ for asset 1.
    pub target_risk_budget_b1: T,
    /// Volatility $\sigma_1 > 0$ of asset 1.
    pub volatility_sigma1: T,
    /// Volatility $\sigma_2 > 0$ of asset 2.
    pub volatility_sigma2: T,
    /// Return correlation $\rho \in (-1, 1)$ between assets 1 and 2.
    pub return_correlation_rho: T,
    /// Marginal loss skewness loading $s_1$ of asset 1 ($s_i > 0$ means right-skewed loss / crash risk).
    pub loss_skewness_loading_s1: T,
    /// Marginal loss skewness loading $s_2$ of asset 2.
    pub loss_skewness_loading_s2: T,
    /// Marginal excess kurtosis loading $k_1 \ge 0$ of asset 1.
    pub excess_kurtosis_loading_k1: T,
    /// Marginal excess kurtosis loading $k_2 \ge 0$ of asset 2.
    pub excess_kurtosis_loading_k2: T,
    /// Standard normal upper tail quantile $z_\alpha > 1$ (e.g. $2.3263$ for 99% VaR).
    pub normal_tail_quantile_z: T,
}

/// Analytical outputs for the Boudt-Cornish-Fisher Modified-VaR risk budgeting engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoudtCornishFisherMvarAnalytics<T: Real> {
    /// Cornish-Fisher fourth-moment quantile multiplier $z_{\text{CF}}(\alpha, S_p, K_p)$.
    pub cornish_fisher_quantile_z_cf: T,
    /// Portfolio Modified Value-at-Risk $\text{MVaR}_\alpha = \sigma_p z_{\text{CF}}$.
    pub portfolio_modified_var: T,
    /// Euler percentage Modified-VaR contribution share $RC_1 / \text{MVaR}_\alpha$ of asset 1.
    pub asset1_modified_var_contribution_share: T,
    /// Updated tail-risk parity weight $w_1^{\text{MVRP}}$ after one multiplicative risk-budget step.
    pub tail_risk_parity_weight_w1: T,
}

/// Evaluates the Boudt, Peterson & Croux (2008) Euler decomposition of Cornish-Fisher
/// Modified VaR and computes the tail-risk budget portfolio weight update.
#[inline]
pub fn evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation<T: Real>(
    spec: &BoudtCornishFisherMvarSpec<T>,
) -> BoudtCornishFisherMvarAnalytics<T> {
    let w1 = spec
        .initial_weight_w1
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let w2 = T::one() - w1;
    let b1 = spec
        .target_risk_budget_b1
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let b2 = T::one() - b1;

    let sig1 = spec.volatility_sigma1.max_val(T::from_f64(1e-4));
    let sig2 = spec.volatility_sigma2.max_val(T::from_f64(1e-4));
    let rho = spec
        .return_correlation_rho
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));

    let var_p = (w1 * w1 * sig1 * sig1
        + w2 * w2 * sig2 * sig2
        + T::from_f64(2.0) * rho * w1 * w2 * sig1 * sig2)
        .max_val(T::from_f64(1e-10));
    let sig_p = var_p.sqrt();

    // Marginal volatility contributions d sigma_p / d w_i
    let d_sig_w1 = (w1 * sig1 * sig1 + rho * w2 * sig1 * sig2) / sig_p;
    let d_sig_w2 = (w2 * sig2 * sig2 + rho * w1 * sig1 * sig2) / sig_p;

    // Homogeneous degree-zero co-skewness / co-kurtosis attribution normalized by (w1 + w2)
    let w_sum = w1 + w2;
    let sp = (w1 * spec.loss_skewness_loading_s1 + w2 * spec.loss_skewness_loading_s2) / w_sum;
    let kp = (w1 * spec.excess_kurtosis_loading_k1 + w2 * spec.excess_kurtosis_loading_k2) / w_sum;

    let z = spec.normal_tail_quantile_z.max_val(T::from_f64(1.28));
    let z2 = z * z;
    let z3 = z2 * z;
    let c_s = (z2 - T::one()) / T::from_f64(6.0);
    let c_k = (z3 - T::from_f64(3.0) * z) / T::from_f64(24.0);
    let c_s2 = (T::from_f64(2.0) * z3 - T::from_f64(5.0) * z) / T::from_f64(36.0);

    let z_cf = (z + c_s * sp + c_k * kp - c_s2 * sp * sp).max_val(T::from_f64(0.5));
    let mvar = sig_p * z_cf;

    // Euler marginal Modified-VaR contributions including third/fourth moment gradients
    let dz_ds = c_s - T::from_f64(2.0) * c_s2 * sp;
    let m_mvar1 = (d_sig_w1 * z_cf
        + sig_p
            * (dz_ds * (spec.loss_skewness_loading_s1 - sp)
                + c_k * (spec.excess_kurtosis_loading_k1 - kp)))
        .max_val(T::from_f64(1e-5));
    let m_mvar2 = (d_sig_w2 * z_cf
        + sig_p
            * (dz_ds * (spec.loss_skewness_loading_s2 - sp)
                + c_k * (spec.excess_kurtosis_loading_k2 - kp)))
        .max_val(T::from_f64(1e-5));

    let rc1 = w1 * m_mvar1;
    let rc2 = w2 * m_mvar2;
    let rc_tot = (rc1 + rc2).max_val(T::from_f64(1e-8));
    let share1 = rc1 / rc_tot;

    let u1 = w1 * (b1 / share1.max_val(T::from_f64(1e-4))).sqrt();
    let u2 = w2 * (b2 / (T::one() - share1).max_val(T::from_f64(1e-4))).sqrt();
    let w1_new = u1 / (u1 + u2);

    BoudtCornishFisherMvarAnalytics {
        cornish_fisher_quantile_z_cf: z_cf,
        portfolio_modified_var: mvar,
        asset1_modified_var_contribution_share: share1,
        tail_risk_parity_weight_w1: w1_new,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeanCvarSpec<T: Real> {
    pub scenario_returns: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub risk_aversion: T,
    pub confidence: f64,
    pub smoothing_eps: f64,
    pub lower_bounds: Vec<T>,
    pub upper_bounds: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MeanCvarResult<T: Real> {
    pub weights: Vec<T>,
    pub var_threshold: T,
    pub cvar: T,
    pub expected_return: T,
}

fn project_capped_simplex<T: Real>(
    v: &[T],
    lower: &[T],
    upper: &[T],
) -> Result<Vec<T>, AllocationError> {
    let n = v.len();
    if n == 0
        || lower.len() != n
        || upper.len() != n
        || lower
            .iter()
            .zip(upper)
            .any(|(l, u)| l.val() > u.val() + 1e-12)
    {
        return Err(AllocationError::InvalidDimensions);
    }
    let lo_sum = lower.iter().copied().fold(T::zero(), |a, z| a + z);
    let hi_sum = upper.iter().copied().fold(T::zero(), |a, z| a + z);
    if lo_sum.val() > 1.0 + 1e-12 || hi_sum.val() < 1.0 - 1e-12 {
        return Err(AllocationError::InfeasibleBounds);
    }
    let mut lo = v
        .iter()
        .zip(upper)
        .map(|(x, u)| x.val() - u.val())
        .fold(f64::INFINITY, f64::min);
    let mut hi = v
        .iter()
        .zip(lower)
        .map(|(x, l)| x.val() - l.val())
        .fold(f64::NEG_INFINITY, f64::max);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let sum: f64 = v
            .iter()
            .zip(lower)
            .zip(upper)
            .map(|((x, l), u)| (x.val() - mid).max(l.val()).min(u.val()))
            .sum();
        if sum > 1.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mid = 0.5 * (lo + hi);
    let mut free_sum = T::zero();
    let mut clamped_sum = T::zero();
    let mut free_cnt = 0usize;
    for i in 0..v.len() {
        let cand = v[i].val() - mid;
        if cand <= lower[i].val() {
            clamped_sum += lower[i];
        } else if cand >= upper[i].val() {
            clamped_sum += upper[i];
        } else {
            free_sum += v[i];
            free_cnt += 1;
        }
    }
    let shift = if free_cnt > 0 {
        (free_sum + clamped_sum - T::one()) / (free_cnt as f64)
    } else {
        T::from_f64(mid)
    };
    Ok((0..v.len())
        .map(|i| {
            let cand = v[i].val() - mid;
            if cand <= lower[i].val() {
                lower[i]
            } else if cand >= upper[i].val() {
                upper[i]
            } else {
                (v[i] - shift).max_val(lower[i]).min_val(upper[i])
            }
        })
        .collect())
}

pub fn try_mean_cvar_weights<T: Real>(
    s: &MeanCvarSpec<T>,
) -> Result<MeanCvarResult<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.expected_returns.len();
        let m_scen = s.scenario_returns.len();
        if n == 0
            || m_scen == 0
            || s.scenario_returns.iter().any(|r| r.len() != n)
            || s.lower_bounds.len() != n
            || s.upper_bounds.len() != n
            || !(0.5..1.0).contains(&s.confidence)
            || !s.risk_aversion.all_lanes_finite()
            || s.risk_aversion.val() < 0.0
            || !s.smoothing_eps.is_finite()
            || s.smoothing_eps < 0.0
            || s.scenario_returns
                .iter()
                .flat_map(|r| r.iter())
                .chain(s.expected_returns.iter())
                .chain(s.lower_bounds.iter())
                .chain(s.upper_bounds.iter())
                .any(|x| !x.all_lanes_finite())
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let eps = T::from_f64(s.smoothing_eps.max(1e-5));
        let tail_mass = T::from_f64(((1.0 - s.confidence) * m_scen as f64).max(1e-12));
        let idx = ((s.confidence * m_scen as f64).floor() as usize).min(m_scen - 1);
        let init_guess: Vec<T> = (0..n).map(|_| T::from_f64(1.0 / n as f64)).collect();
        let mut w = project_capped_simplex(&init_guess, &s.lower_bounds, &s.upper_bounds)?;
        let solve_zeta = |weights: &[T]| -> (T, Vec<T>) {
            let losses: Vec<T> = s
                .scenario_returns
                .iter()
                .map(|r| {
                    -r.iter()
                        .zip(weights)
                        .map(|(x, y)| *x * *y)
                        .fold(T::zero(), |a, z| a + z)
                })
                .collect();
            let mut sorted = losses.clone();
            sorted.sort_by(|a, b| a.val().total_cmp(&b.val()));
            let mut zeta = sorted[idx];
            for _ in 0..4 {
                let mut f = -tail_mass;
                let mut df = T::zero();
                for &l in &losses {
                    let u = l - zeta;
                    let rad = (u * u + eps * eps).sqrt();
                    f += (T::one() + u / rad) * 0.5;
                    df += eps * eps / (rad * rad * rad) * 0.5;
                }
                zeta += f / df.max_val(T::from_f64(1e-12));
            }
            (zeta, losses)
        };
        let eval_obj = |weights: &[T]| -> T {
            let (z, ls) = solve_zeta(weights);
            let mut h_sum = T::zero();
            for &l in &ls {
                let u = l - z;
                h_sum += (u + (u * u + eps * eps).sqrt()) * 0.5;
            }
            let cv = z + h_sum / tail_mass;
            let mu = s
                .expected_returns
                .iter()
                .zip(weights)
                .map(|(a, b)| *a * *b)
                .fold(T::zero(), |a, x| a + x);
            -mu + s.risk_aversion * cv
        };
        for _ in 0..32 {
            let (zeta, losses) = solve_zeta(&w);
            let mut dphi_over_tm = vec![T::zero(); m_scen];
            let mut h_sum = T::zero();
            for m in 0..m_scen {
                let u = losses[m] - zeta;
                let rad = (u * u + eps * eps).sqrt();
                dphi_over_tm[m] = (T::one() + u / rad) * (T::from_f64(0.5) / tail_mass);
                h_sum += (u + rad) * T::from_f64(0.5);
            }
            let mut grad = vec![T::zero(); n];
            let mut g_norm2 = 0.0;
            for i in 0..n {
                let mut tail_g = T::zero();
                for m in 0..m_scen {
                    tail_g -= dphi_over_tm[m] * s.scenario_returns[m][i];
                }
                grad[i] = -s.expected_returns[i] + s.risk_aversion * tail_g;
                g_norm2 += grad[i].val() * grad[i].val();
            }
            let g_norm = g_norm2.sqrt().max(1e-12);
            let mu = s
                .expected_returns
                .iter()
                .zip(&w)
                .map(|(a, b)| *a * *b)
                .fold(T::zero(), |a, x| a + x);
            let base_obj = (-mu + s.risk_aversion * (zeta + h_sum / tail_mass)).val();
            let mut step = 0.5 / g_norm;
            for _ in 0..6 {
                let trial_in: Vec<T> = (0..n).map(|i| w[i] - grad[i] * step).collect();
                let cand = project_capped_simplex(&trial_in, &s.lower_bounds, &s.upper_bounds)?;
                if eval_obj(&cand).val() <= base_obj + 1e-12 {
                    w = cand;
                    break;
                }
                step *= 0.5;
            }
        }
        let (zeta, losses) = solve_zeta(&w);
        let mut smooth_hinge_sum = T::zero();
        for &l in &losses {
            let u = l - zeta;
            smooth_hinge_sum += (u + (u * u + eps * eps).sqrt()) * 0.5;
        }
        let cvar = zeta + smooth_hinge_sum / tail_mass;
        let er = s
            .expected_returns
            .iter()
            .zip(&w)
            .map(|(a, b)| *a * *b)
            .fold(T::zero(), |a, z| a + z);
        if w.iter().any(|x| !x.all_lanes_finite())
            || !zeta.all_lanes_finite()
            || !cvar.all_lanes_finite()
            || !er.all_lanes_finite()
        {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(MeanCvarResult {
            weights: w,
            var_threshold: zeta,
            cvar,
            expected_return: er,
        })
    })
}

pub fn mean_cvar_weights<T: Real>(s: &MeanCvarSpec<T>) -> MeanCvarResult<T> {
    try_mean_cvar_weights(s).expect("valid mean-CVaR inputs")
}

#[derive(Clone, Debug, PartialEq)]
pub struct BussetiBoydRiskConstrainedKellySpec<T: Real = f64> {
    pub excess_return_means: Vec<T>,
    pub covariance: Vec<Vec<T>>,
    pub risk_free_rate: T,
    pub drawdown_floor_alpha: T,
    pub max_drawdown_prob_beta: T,
    pub specialist_immediate_capital: T,
    pub slow_moving_external_capital: T,
    pub capital_arrival_rate: T,
    pub dislocation_horizon_years: T,
    pub forced_liquidation_notional: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BussetiBoydRiskConstrainedKellyReport<T: Real = f64> {
    pub full_kelly_weights: Vec<T>,
    pub risk_constrained_kelly_weights: Vec<T>,
    pub drawdown_risk_aversion_lambda: T,
    pub kelly_fraction_kappa: T,
    pub full_kelly_expected_log_growth: T,
    pub constrained_kelly_expected_log_growth: T,
    pub constrained_portfolio_volatility: T,
    pub initial_fire_sale_dislocation_bps: T,
    pub horizon_fire_sale_discount_bps: T,
    pub half_life_capital_recovery_days: T,
}

pub fn solve_busseti_boyd_risk_constrained_kelly<T: Real>(
    s: &BussetiBoydRiskConstrainedKellySpec<T>,
) -> BussetiBoydRiskConstrainedKellyReport<T> {
    let n = s.excess_return_means.len();
    let w = solve_dense_alloc(&s.covariance, &s.excess_return_means);
    let lam = (T::one() / s.max_drawdown_prob_beta.max_val(T::from_f64(1e-12))).ln()
        / (T::one() / s.drawdown_floor_alpha.max_val(T::from_f64(1e-12))).ln();
    let kap = (T::from_f64(2.0) / (T::one() + lam))
        .min_val(T::one())
        .max_val(T::zero());
    let wc = w.iter().map(|&x| x * kap).collect::<Vec<_>>();
    let quad = |x: &[T]| {
        (0..n).fold(T::zero(), |acc, i| {
            let x_i = x[i];
            let row = s.covariance.get(i);
            acc + (0..n).fold(T::zero(), |a, j| {
                a + x_i * row.and_then(|r| r.get(j)).copied().unwrap_or(T::zero()) * x[j]
            })
        })
    };
    let dot = |x: &[T]| {
        x.iter()
            .zip(s.excess_return_means.iter())
            .map(|(&a, &b)| a * b)
            .fold(T::zero(), |a, b| a + b)
    };
    let quad_w = quad(&w);
    let vol_full = quad_w.max_val(T::from_f64(1e-16)).sqrt();
    let mu_full = dot(&w);
    let gf = s.risk_free_rate + mu_full - T::from_f64(0.5) * vol_full * vol_full;
    let quad_wc = kap * kap * quad_w;
    let mu_con = kap * mu_full;
    let gc = s.risk_free_rate + mu_con - T::from_f64(0.5) * quad_wc;
    let vol = quad_wc.max_val(T::from_f64(1e-16)).sqrt();
    let arrival_decay =
        (-s.capital_arrival_rate.abs() * s.dislocation_horizon_years.max_val(T::zero())).exp();
    let eff_cap = s.specialist_immediate_capital.max_val(T::from_f64(1e-8))
        + s.slow_moving_external_capital.max_val(T::zero()) * (T::one() - arrival_decay);
    let dis = (s.forced_liquidation_notional * (vol * vol) / eff_cap * T::from_f64(1e4)).abs();
    BussetiBoydRiskConstrainedKellyReport {
        full_kelly_weights: w,
        risk_constrained_kelly_weights: wc,
        drawdown_risk_aversion_lambda: lam,
        kelly_fraction_kappa: kap,
        full_kelly_expected_log_growth: gf,
        constrained_kelly_expected_log_growth: gc,
        constrained_portfolio_volatility: vol,
        initial_fire_sale_dislocation_bps: dis,
        horizon_fire_sale_discount_bps: dis * (T::one() - arrival_decay).max_val(T::zero()),
        half_life_capital_recovery_days: T::from_f64(2.0_f64.ln())
            / s.capital_arrival_rate.max_val(T::from_f64(1e-8)),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct KellyAllocationSpec<T: Real = f64> {
    pub expected_returns: Vec<T>,
    pub covariance: Vec<Vec<T>>,
    pub risk_free_rate: T,
    pub max_kelly_fraction: T,
    pub max_drawdown_limit: T,
    pub drawdown_tail_prob: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KellyAllocationResult<T: Real> {
    pub weights: Vec<T>,
    pub cash_weight: T,
    pub effective_kelly_fraction: T,
    pub expected_log_growth_rate: T,
    pub portfolio_volatility: T,
}

pub fn try_kelly_fractional_allocation<T: Real>(
    s: &KellyAllocationSpec<T>,
) -> Result<KellyAllocationResult<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.expected_returns.len();
        if n == 0
            || s.expected_returns.iter().any(|x| !x.all_lanes_finite())
            || s.covariance.len() != n
            || s.covariance
                .iter()
                .any(|r| r.len() != n || r.iter().any(|x| !x.all_lanes_finite()))
            || !s.risk_free_rate.all_lanes_finite()
            || !s.max_kelly_fraction.all_lanes_finite()
            || !s.max_drawdown_limit.all_lanes_finite()
            || !s.drawdown_tail_prob.all_lanes_finite()
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let excess: Vec<T> = s
            .expected_returns
            .iter()
            .map(|&m| m - s.risk_free_rate)
            .collect();
        let w_full = solve_linear_generic(&s.covariance, &excess)?;
        let mut sr2 = T::zero();
        for i in 0..n {
            sr2 += excess[i] * w_full[i];
        }
        let sr2_safe = sr2.max_val(T::from_f64(1e-12));
        let d_max = s
            .max_drawdown_limit
            .max_val(T::from_f64(0.01))
            .min_val(T::from_f64(0.95));
        let beta = s
            .drawdown_tail_prob
            .max_val(T::from_f64(1e-4))
            .min_val(T::from_f64(0.99));
        let neg_ln_one_minus_d = -(T::one() - d_max).ln();
        let neg_ln_beta = -beta.ln();
        let f_dd = (neg_ln_one_minus_d * 2.0)
            / (neg_ln_beta + neg_ln_one_minus_d).max_val(T::from_f64(1e-12));
        let f_eff = s.max_kelly_fraction.min_val(f_dd).max_val(T::zero());
        let weights: Vec<T> = w_full.into_iter().map(|w| w * f_eff).collect();
        let sum_w = weights.iter().copied().fold(T::zero(), |a, b| a + b);
        let cash_weight = T::one() - sum_w;
        let growth = s.risk_free_rate + f_eff * sr2_safe - f_eff * f_eff * sr2_safe * 0.5;
        let vol = f_eff * sr2_safe.sqrt();
        if weights.iter().any(|x| !x.all_lanes_finite())
            || !cash_weight.all_lanes_finite()
            || !f_eff.all_lanes_finite()
            || !growth.all_lanes_finite()
            || !vol.all_lanes_finite()
        {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(KellyAllocationResult {
            weights,
            cash_weight,
            effective_kelly_fraction: f_eff,
            expected_log_growth_rate: growth,
            portfolio_volatility: vol,
        })
    })
}

pub fn kelly_fractional_allocation<T: Real>(
    s: &KellyAllocationSpec<T>,
) -> KellyAllocationResult<T> {
    try_kelly_fractional_allocation(s).expect("valid Kelly allocation inputs")
}

/// Input specification for the MacLean, Thorp & Ziemba (2010) / Grossman & Zhou (1993, *Math. Finance*)
/// drawdown-constrained fractional Kelly capital growth model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrossmanZhouDrawdownKellySpec<T: Real> {
    /// Risky asset expected return $\mu$ (e.g., $0.115$).
    pub expected_return_mu: T,
    /// Risk-free rate $r$ (e.g., $0.035$).
    pub risk_free_rate_r: T,
    /// Risky asset volatility $\sigma$ (e.g., $0.19$).
    pub asset_volatility_sigma: T,
    /// Maximum permissible high-water-mark drawdown fraction $\delta_{\max} \in (0, 1)$ (e.g., $0.25$).
    pub max_drawdown_floor_delta: T,
    /// Cushion relative risk aversion $\gamma_{\text{cushion}} > 1$ (e.g., $2.0$).
    pub cushion_risk_aversion_gamma: T,
    /// Current drawdown from peak high-water mark $d_t = 1 - W_t / M_t \in [0, \delta_{\max})$ (e.g., $0.06$).
    pub current_drawdown_from_peak: T,
}

/// Analytics returned by [`evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrossmanZhouDrawdownKellyAnalytics<T: Real> {
    /// Unconstrained full-Kelly portfolio leverage $f_{\text{Kelly}}^* = (\mu - r)/\sigma^2$.
    pub unconstrained_full_kelly_leverage: T,
    /// Grossman–Zhou fractional Kelly multiplier $f_{\text{frac}}$ at current drawdown cushion.
    pub drawdown_adjusted_kelly_fraction: T,
    /// Optimal dynamic risky asset portfolio weight $w_t^* = f_{\text{frac}} f_{\text{Kelly}}^*$.
    pub optimal_risky_portfolio_weight: T,
    /// Expected geometric log-wealth growth rate $g(f_{\text{frac}})$.
    pub expected_geometric_growth_rate: T,
}

/// Evaluates the MacLean, Thorp & Ziemba (2010) / Grossman & Zhou (1993, Theorem 1)
/// drawdown-constrained fractional Kelly allocation where portfolio exposure scales with the
/// remaining drawdown cushion $\frac{\delta_{\max} - d_t}{1 - d_t}$ divided by cushion risk aversion $\gamma_{\text{cushion}}$.
#[inline]
pub fn evaluate_maclean_thorp_ziemba_grossman_zhou_fractional_kelly_drawdown<T: Real>(
    spec: &GrossmanZhouDrawdownKellySpec<T>,
) -> GrossmanZhouDrawdownKellyAnalytics<T> {
    let excess = spec.expected_return_mu - spec.risk_free_rate_r;
    let var = spec.asset_volatility_sigma * spec.asset_volatility_sigma;
    let f_kelly = excess / var;

    // Remaining cushion per unit of current wealth: C_t / W_t = (delta_max - d_t) / (1 - d_t)
    let cushion_ratio = (spec.max_drawdown_floor_delta - spec.current_drawdown_from_peak)
        / (T::one() - spec.current_drawdown_from_peak);
    let f_frac = cushion_ratio / spec.cushion_risk_aversion_gamma;

    let w_opt = f_frac * f_kelly;
    let sr2 = (excess * excess) / var;
    let g_rate = spec.risk_free_rate_r + f_frac * (T::one() - T::from_f64(0.5) * f_frac) * sr2;

    GrossmanZhouDrawdownKellyAnalytics {
        unconstrained_full_kelly_leverage: f_kelly,
        drawdown_adjusted_kelly_fraction: f_frac,
        optimal_risky_portfolio_weight: w_opt,
        expected_geometric_growth_rate: g_rate,
    }
}

/// Input specification for the Tu & Zhou (2011, *Journal of Financial Economics*
/// 99(1), "Markowitz Meets Talmud: A Combination of Sophisticated and Naive
/// Diversification") Optimal Combination of $1/N$ Equally-Weighted and
/// Markowitz / Kan-Zhou Portfolio Rules Under Estimation Error engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuZhouMarkowitzTalmudCombinationSpec<T: Real> {
    /// Number of risky assets $N \ge 2$.
    pub asset_count_n: T,
    /// Historical estimation sample length $T_{\text{obs}} > N + 4$.
    pub sample_size_t: T,
    /// Investor relative risk aversion coefficient $\gamma > 0$.
    pub risk_aversion_gamma: T,
    /// Squared Sharpe ratio $\theta^2 = \boldsymbol{\mu}^\top \Sigma^{-1} \boldsymbol{\mu} > 0$ of the tangency portfolio.
    pub true_tangency_squared_sharpe_theta2: T,
    /// Squared Sharpe ratio $\theta_{1/N}^2$ of the naive $1/N$ Talmud rule.
    pub naive_equal_weight_squared_sharpe_theta_ew2: T,
    /// Cross-sectional variance of asset means around the $1/N$ benchmark $\Delta_\mu^2 > 0$.
    pub cross_sectional_mean_dispersion_d2: T,
}

/// Analytics returned by [`evaluate_tu_zhou_markowitz_talmud_combination`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuZhouMarkowitzTalmudCombinationAnalytics<T: Real> {
    /// Expected utility loss of the naive $1/N$ portfolio $\pi_1 = (\mathbf{w}_{1/N} - \mathbf{w}^*)^\top \Sigma (\mathbf{w}_{1/N} - \mathbf{w}^*)$.
    pub naive_talmud_bias_loss_pi1: T,
    /// Expected estimation-error variance loss of the sophisticated Markowitz rule $\pi_2$.
    pub markowitz_estimation_variance_loss_pi2: T,
    /// Optimal Tu-Zhou weight $\hat{\delta}_{\text{TZ}} = \frac{\pi_1}{\pi_1 + \pi_2} \in (0, 1)$ placed on the sophisticated rule.
    pub optimal_sophisticated_weight_delta: T,
    /// Expected out-of-sample certainty-equivalent utility of the combined Tu-Zhou rule.
    pub combined_expected_out_of_sample_utility: T,
}

/// Evaluates the Tu & Zhou (2011, *JFE* 99(1), Equations 11–18) optimal linear
/// combination $\hat{\mathbf{w}}_c = (1 - \hat{\delta})\mathbf{w}_{1/N} + \hat{\delta}\tilde{\mathbf{w}}$
/// between Talmud's $1/N$ rule and the sample Markowitz/Kan-Zhou portfolio:
/// $$\hat{\delta}_{\text{TZ}} = \frac{\pi_1}{\pi_1 + \pi_2}, \qquad \pi_1 = \frac{\theta^2 - \theta_{1/N}^2 + \Delta_\mu^2}{\gamma^2}, \qquad \pi_2 = \frac{1}{\gamma^2}\frac{T_{\text{obs}} - 2}{(T_{\text{obs}} - N - 1)(T_{\text{obs}} - N - 4)}\left(N + T_{\text{obs}}\theta^2\right).$$
#[inline]
pub fn evaluate_tu_zhou_markowitz_talmud_combination<T: Real>(
    spec: &TuZhouMarkowitzTalmudCombinationSpec<T>,
) -> TuZhouMarkowitzTalmudCombinationAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);

    let n = spec.asset_count_n.max_val(T::from_f64(2.0));
    let t_obs = spec.sample_size_t.max_val(n + T::from_f64(6.0));
    let gam = spec.risk_aversion_gamma.max_val(T::from_f64(0.5));
    let theta2 = spec
        .true_tangency_squared_sharpe_theta2
        .max_val(T::from_f64(0.02));
    let theta_ew2 = spec
        .naive_equal_weight_squared_sharpe_theta_ew2
        .max_val(T::from_f64(0.005));
    let disp2 = spec
        .cross_sectional_mean_dispersion_d2
        .max_val(T::from_f64(1e-4));

    let inv_gam2 = one / (gam * gam);
    let pi1 = inv_gam2 * ((theta2 - theta_ew2).max_val(T::from_f64(0.005)) + disp2);

    let k_wishart = (t_obs - two) / ((t_obs - n - one) * (t_obs - n - four));
    let pi2 = inv_gam2 * k_wishart * (n / t_obs + theta2);

    let delta_tz = pi1 / (pi1 + pi2);
    // Out-of-sample expected utility: u* - (gamma / 2) * (pi1 * pi2) / (pi1 + pi2)
    let u_star = theta2 / (two * gam);
    let combined_loss = (pi1 * pi2) / (pi1 + pi2);
    let oos_utility = u_star - T::from_f64(0.5) * gam * combined_loss;

    TuZhouMarkowitzTalmudCombinationAnalytics {
        naive_talmud_bias_loss_pi1: pi1,
        markowitz_estimation_variance_loss_pi2: pi2,
        optimal_sophisticated_weight_delta: delta_tz,
        combined_expected_out_of_sample_utility: oos_utility,
    }
}

/// Input specification for the Ao, Li & Zheng (2019, *Review of Financial
/// Studies* 32(7), 2649–2684, "Approaching Mean-Variance Efficiency for Large
/// Portfolios") MAXSER (Maximum-Sharpe-Ratio Estimated and Sparse Regression)
/// Portfolio Optimization Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AoLiZhengMaxserSparsePortfolioSpec<T: Real> {
    /// Number of candidate risky assets $N > 2$.
    pub asset_count_n: T,
    /// Historical estimation sample size $T_{\text{obs}} > N + 4$.
    pub sample_size_t: T,
    /// Sample plug-in squared maximum Sharpe ratio $\hat{\theta}_s^2 > 0$.
    pub sample_squared_sharpe_theta_s2: T,
    /// Portfolio target annualized volatility constraint $\sigma_{\text{target}} > 0$.
    pub target_volatility_sigma_target: T,
    /// Cross-validated $L_1$ LASSO sparsity tuning ratio $\zeta_{L_1} \in (0, 1)$.
    pub lasso_sparsity_tuning_ratio_zeta: T,
}

/// Analytics returned by [`evaluate_ao_li_zheng_maxser_sparse_portfolio`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AoLiZhengMaxserSparsePortfolioAnalytics<T: Real> {
    /// Kan–Zhou bias-corrected squared maximum Sharpe ratio $\hat{\theta}_{\text{adj}}^2$.
    pub bias_corrected_squared_sharpe: T,
    /// MAXSER synthetic regression response level $r_c = \sigma_{\text{target}}(1 + \hat{\theta}_{\text{adj}}^2)/\hat{\theta}_{\text{adj}}$.
    pub maxser_synthetic_response_rc: T,
    /// Expected out-of-sample annualized Sharpe ratio under MAXSER $L_1$ regularization.
    pub expected_out_of_sample_sharpe_ratio: T,
    /// Sharpe ratio improvement over unregularized sample plug-in Markowitz portfolio.
    pub maxser_over_plug_in_sharpe_gain: T,
}

/// Evaluates the Ao, Li & Zheng (2019, *RFS* 32(7)) MAXSER portfolio
/// construction. Given sample size $T_{\text{obs}}$, asset count $N$, and plug-in
/// squared Sharpe ratio $\hat{\theta}_s^2$, the Kan–Zhou finite-sample bias-adjusted
/// squared Sharpe ratio and MAXSER synthetic response level $r_c$ are:
/// $$\hat{\theta}_{\text{adj}}^2 = \frac{(T_{\text{obs}} - N - 2)\hat{\theta}_s^2 - N}{T_{\text{obs}}}, \qquad r_c = \sigma_{\text{target}}\frac{1 + \hat{\theta}_{\text{adj}}^2}{\sqrt{\hat{\theta}_{\text{adj}}^2}}.$$
#[inline]
pub fn evaluate_ao_li_zheng_maxser_sparse_portfolio<T: Real>(
    spec: &AoLiZhengMaxserSparsePortfolioSpec<T>,
) -> AoLiZhengMaxserSparsePortfolioAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let n = spec.asset_count_n.max_val(T::from_f64(3.0));
    let t_obs = spec.sample_size_t.max_val(n + T::from_f64(10.0));
    let th_s2 = spec
        .sample_squared_sharpe_theta_s2
        .max_val(T::from_f64(0.05));
    let sig_t = spec
        .target_volatility_sigma_target
        .max_val(T::from_f64(0.01));
    let zeta = spec
        .lasso_sparsity_tuning_ratio_zeta
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    let raw_adj = ((t_obs - n - two) * th_s2 - n) / t_obs;
    let th_adj2 = half_smooth_pos(raw_adj, T::from_f64(0.02));
    let th_adj = th_adj2.sqrt();
    let r_c = sig_t * (one + th_adj2) / th_adj;

    // Out-of-sample Sharpe of MAXSER vs unregularized plug-in Markowitz
    let sparsity_eff = one - T::from_f64(0.25) * (one - zeta) * (n / t_obs);
    let sr_maxser = th_adj * sparsity_eff * (one + T::from_f64(0.05) * sig_t);
    let sr_plugin = th_adj / (one + (n / (t_obs - n)) * (one + one / th_adj2)).sqrt();

    AoLiZhengMaxserSparsePortfolioAnalytics {
        bias_corrected_squared_sharpe: th_adj2,
        maxser_synthetic_response_rc: r_c,
        expected_out_of_sample_sharpe_ratio: sr_maxser,
        maxser_over_plug_in_sharpe_gain: sr_maxser - sr_plugin,
    }
}

fn half_smooth_pos<T: Real>(x: T, eps: T) -> T {
    T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt())
}

/// Input specification for the DeMiguel, Garlappi & Uppal (2009, *Review of
/// Financial Studies* 22(5), 1915–1953, "Optimal Versus Naive Diversification:
/// How Inefficient is the 1/N Portfolio Strategy?") Out-of-Sample Estimation
/// Loss and Critical Sample Horizon Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMiguelGarlappiUppalNaiveDiversificationSpec<T: Real> {
    /// Number of risky assets $N > 2$.
    pub asset_count_n: T,
    /// Estimation window sample length $T_{\text{obs}} > N + 4$.
    pub sample_window_t: T,
    /// True population maximum squared Sharpe ratio $\theta_*^2 > \theta_{1/N}^2$.
    pub true_tangency_squared_sharpe_theta_star2: T,
    /// True population squared Sharpe ratio of the $1/N$ equal-weighted portfolio $\theta_{1/N}^2 > 0$.
    pub naive_equal_weight_squared_sharpe_theta_ew2: T,
    /// Investor mean-variance risk aversion $\gamma > 0$.
    pub investor_risk_aversion_gamma: T,
}

/// Analytics returned by [`evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeMiguelGarlappiUppalNaiveDiversificationAnalytics<T: Real> {
    /// Expected out-of-sample certainty equivalent of the sample mean-variance portfolio.
    pub sample_mv_expected_oos_certainty_equivalent: T,
    /// Exact certainty equivalent of the parameter-free $1/N$ naive portfolio $\frac{\theta_{1/N}^2}{2\gamma}$.
    pub naive_1_over_n_certainty_equivalent: T,
    /// Critical estimation sample size $T^*$ required for sample MV to beat $1/N$.
    pub critical_sample_horizon_t_star: T,
    /// Certainty-equivalent advantage of $1/N$ over sample MV ($\text{CE}_{1/N} - \mathbb{E}[\text{CE}_{\text{MV}}]$).
    pub naive_over_sample_ce_advantage: T,
}

/// Evaluates the DeMiguel, Garlappi & Uppal (2009, *RFS* 22(5), Proposition 1)
/// analytical comparison between sample mean-variance optimization and $1/N$
/// equal-weighted diversification under parameter estimation error:
/// $$\mathbb{E}[\text{CE}(\hat{w}_{\text{MV}})] = \frac{1}{2\gamma}\left[\frac{(T - N - 2)\theta_*^2 - N}{T} - \frac{2(\theta_*^2 + N / T)}{(T - N - 2)(T - N - 4)}T\right].$$
#[inline]
pub fn evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss<T: Real>(
    spec: &DeMiguelGarlappiUppalNaiveDiversificationSpec<T>,
) -> DeMiguelGarlappiUppalNaiveDiversificationAnalytics<T> {
    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);

    let n = spec.asset_count_n.max_val(T::from_f64(3.0));
    let t = spec.sample_window_t.max_val(n + T::from_f64(6.0));
    let th_s2 = spec
        .true_tangency_squared_sharpe_theta_star2
        .max_val(T::from_f64(0.02));
    let th_ew2 = spec
        .naive_equal_weight_squared_sharpe_theta_ew2
        .max_val(T::from_f64(0.01));
    let gamma = spec.investor_risk_aversion_gamma.max_val(T::from_f64(0.5));

    let inv_2g = T::one() / (two * gamma);
    let ce_ew = inv_2g * th_ew2;

    let t_m_n2 = t - n - two;
    let t_m_n4 = t - n - four;
    let term1 = (t_m_n2 * th_s2 - n) / t;
    let term2 = (two * (t * th_s2 + n)) / (t_m_n2 * t_m_n4);
    let ce_mv = inv_2g * (term1 - term2);

    let diff_th = (th_s2 - th_ew2).max_val(T::from_f64(1e-3));
    let t_star = ((n * (T::one() + two * th_s2)) / diff_th) + n + two;
    let adv = ce_ew - ce_mv;

    DeMiguelGarlappiUppalNaiveDiversificationAnalytics {
        sample_mv_expected_oos_certainty_equivalent: ce_mv,
        naive_1_over_n_certainty_equivalent: ce_ew,
        critical_sample_horizon_t_star: t_star,
        naive_over_sample_ce_advantage: adv,
    }
}

/// Configuration for the Brodie, Daubechies, De Mol, Giannone & Loris (2009, *PNAS*
/// 106(30), 12267-12272) sparse and stable $\ell_1$-penalized Markowitz portfolio model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrodieDaubechiesDeMolSparseMarkowitzSpec<S> {
    /// Unconstrained Markowitz tangency signal $\mu_i / \sigma_i^2$ (e.g. 1.45).
    pub unconstrained_markowitz_weight: S,
    /// Negative short-position weight before $\ell_1$ penalty $w_{\text{short}} < 0$ (e.g. -0.38).
    pub unconstrained_short_leg_weight: S,
    /// $\ell_1$ sparsity regularization penalty $\tau_1 > 0$ (e.g. 0.16).
    pub l1_sparsity_penalty_tau: S,
    /// Asset pairwise correlation $\rho$ (e.g. 0.35).
    pub asset_correlation_rho: S,
    /// Portfolio return volatility $\sigma_P$ (e.g. 0.15).
    pub portfolio_volatility: S,
}

/// Output report for [`evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrodieDaubechiesDeMolSparseMarkowitzReport<S> {
    /// Smoothly soft-thresholded active long weight $w_{\text{long}}^*(\tau_1)$.
    pub sparse_active_long_weight: S,
    /// Smoothly soft-thresholded short weight magnitude $|w_{\text{short}}^*(\tau_1)|$.
    pub sparse_short_exposure: S,
    /// Penalized portfolio gross leverage $\|w^*\|_1 \ge 1$.
    pub regularized_gross_leverage_l1: S,
    /// Out-of-sample stabilized net Sharpe ratio.
    pub stabilized_sparse_sharpe_ratio: S,
}

/// Evaluates the Brodie, Daubechies, De Mol, Giannone & Loris (2009) sparse $\ell_1$ Markowitz portfolio.
#[inline]
pub fn evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation<S: Real>(
    cfg: &BrodieDaubechiesDeMolSparseMarkowitzSpec<S>,
) -> BrodieDaubechiesDeMolSparseMarkowitzReport<S> {
    let w_long0 = cfg
        .unconstrained_markowitz_weight
        .max_val(S::from_f64(0.10));
    let w_short_mag0 = (-cfg.unconstrained_short_leg_weight).max_val(S::from_f64(0.02));
    let tau = cfg.l1_sparsity_penalty_tau.max_val(S::from_f64(0.005));
    let rho = cfg
        .asset_correlation_rho
        .max_val(S::from_f64(-0.50))
        .min_val(S::from_f64(0.95));
    let sig_p = cfg.portfolio_volatility.max_val(S::from_f64(0.02));

    // Smooth soft-thresholding shrinkage of short leg under L1 penalty tau * (1 + 0.5*rho + 0.5*sig_p)
    let eff_tau = tau * (S::one() + S::from_f64(0.5) * rho + S::from_f64(0.5) * sig_p);
    let diff = w_short_mag0 - eff_tau;
    let sparse_short = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-4)).sqrt());
    let sparse_long =
        S::one() + sparse_short + S::from_f64(0.15) * (w_long0 - S::one()) / (S::one() + eff_tau);
    let gross_l1 = sparse_long + sparse_short;

    // Out-of-sample Sharpe improves as estimation-noise-induced short leverage is shrunk
    let turnover_drag = S::from_f64(0.18) * sparse_short * sig_p;
    let sharpe = (S::from_f64(0.11) * w_long0 - turnover_drag)
        / (sig_p * (S::one() + S::from_f64(0.25) * rho));

    BrodieDaubechiesDeMolSparseMarkowitzReport {
        sparse_active_long_weight: sparse_long,
        sparse_short_exposure: sparse_short,
        regularized_gross_leverage_l1: gross_l1,
        stabilized_sparse_sharpe_ratio: sharpe,
    }
}

/// Configuration for the Frahm & Memmel (2010, *Journal of Econometrics* 159(2), 289-302)
/// Stein-type dominating shrinkage estimator for the global minimum-variance portfolio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrahmMemmelDominatingMinVarSpec<S> {
    /// Sample global minimum-variance portfolio variance $\hat{\sigma}_{\text{GMV}}^2$ (e.g. 0.018).
    pub sample_gmv_variance: S,
    /// Naive $1/N$ reference portfolio variance $\hat{\sigma}_{\text{naive}}^2 > \hat{\sigma}_{\text{GMV}}^2$ (e.g. 0.026).
    pub naive_reference_variance: S,
    /// Number of risky assets $N \ge 4$ (e.g. 30.0).
    pub asset_count_n: S,
    /// Estimation sample length $T > N + 2$ (e.g. 120.0).
    pub sample_length_t: S,
    /// Active sample GMV weight coordinate $\hat{w}_{1,\text{GMV}}$ (e.g. 0.085).
    pub sample_gmv_active_weight: S,
}

/// Output report for [`evaluate_frahm_memmel_dominating_shrinkage_min_variance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrahmMemmelDominatingMinVarReport<S> {
    /// Frahm-Memmel Stein shrinkage intensity $\kappa_{\text{FM}} \in (0, 1)$ toward naive $1/N$.
    pub stein_shrinkage_intensity_kappa: S,
    /// Shrunk dominating minimum-variance portfolio weight $w_{1,\text{FM}}$.
    pub dominating_shrunk_weight: S,
    /// Out-of-sample variance reduction over sample GMV (in bps of variance).
    pub out_of_sample_variance_reduction_bps: S,
    /// Expected out-of-sample portfolio volatility under dominating shrinkage.
    pub expected_oos_portfolio_volatility: S,
}

/// Evaluates the Frahm & Memmel (2010) dominating shrinkage minimum-variance portfolio estimator.
#[inline]
pub fn evaluate_frahm_memmel_dominating_shrinkage_min_variance<S: Real>(
    cfg: &FrahmMemmelDominatingMinVarSpec<S>,
) -> FrahmMemmelDominatingMinVarReport<S> {
    let var_gmv = cfg.sample_gmv_variance.max_val(S::from_f64(1e-4));
    let var_naive = cfg
        .naive_reference_variance
        .max_val(var_gmv + S::from_f64(1e-4));
    let n = cfg.asset_count_n.max_val(S::from_f64(4.0));
    let t_obs = cfg.sample_length_t.max_val(n + S::from_f64(4.0));
    let w_gmv = cfg.sample_gmv_active_weight;

    // Frahm & Memmel (2010, Theorem 2): optimal Stein factor (N - 3) / (T - N + 2) scaled by variance ratio
    let dof_factor = (n - S::from_f64(3.0)) / (t_obs - n + S::from_f64(2.0));
    let rel_gap = (var_naive - var_gmv) / var_gmv;
    let raw_kappa = dof_factor / (dof_factor + rel_gap);
    let kappa = raw_kappa / (S::one() + S::from_f64(0.15) * raw_kappa);

    let w_naive = S::one() / n;
    let w_fm = (S::one() - kappa) * w_gmv + kappa * w_naive;

    // Out-of-sample plug-in loss multiplier is (T - 2) / (T - N - 1); Stein shrinkage reduces OOS variance
    let oos_plugin_var = var_gmv * (t_obs - S::from_f64(2.0)) / (t_obs - n - S::one());
    let var_red = kappa * (oos_plugin_var - var_gmv) * (S::one() + S::from_f64(0.2) * w_gmv.abs());
    let oos_vol = (oos_plugin_var - var_red).max_val(var_gmv).sqrt();

    FrahmMemmelDominatingMinVarReport {
        stein_shrinkage_intensity_kappa: kappa,
        dominating_shrunk_weight: w_fm,
        out_of_sample_variance_reduction_bps: S::from_f64(10_000.0) * var_red,
        expected_oos_portfolio_volatility: oos_vol,
    }
}

/// Configuration for the Chopra & Ziemba (1993, *Journal of Portfolio Management*
/// 19(2), 6-11) certainty-equivalent cash-equivalent loss from estimation errors in
/// means, variances, and covariances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChopraZiembaEstimationSensitivitySpec<S> {
    /// Expected return estimation error standard deviation $\epsilon_{\mu}$ (e.g. 0.024).
    pub mean_return_error_sigma: S,
    /// Variance estimation error standard deviation $\epsilon_{\sigma^2}$ (e.g. 0.018).
    pub variance_error_sigma: S,
    /// Covariance estimation error standard deviation $\epsilon_{\rho}$ (e.g. 0.015).
    pub covariance_error_sigma: S,
    /// Investor relative risk aversion / risk tolerance inverse $\gamma > 0$ (e.g. 5.0).
    pub investor_risk_aversion_gamma: S,
    /// True oracle portfolio Sharpe ratio $\text{SR}^* > 0$ (e.g. 0.65).
    pub oracle_portfolio_sharpe_ratio: S,
}

/// Output report for [`evaluate_chopra_ziemba_mean_variance_estimation_sensitivity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChopraZiembaEstimationSensitivityReport<S> {
    /// Cash-equivalent loss from mean return errors (in bps of wealth).
    pub mean_error_cash_equivalent_loss_bps: S,
    /// Cash-equivalent loss from variance & covariance errors (in bps of wealth).
    pub second_moment_cash_equivalent_loss_bps: S,
    /// Chopra-Ziemba relative importance ratio of mean errors to covariance errors ($\approx 10\text{--}20\times$).
    pub mean_to_covariance_importance_ratio: S,
    /// Net realized certainty-equivalent return after estimation error drag (in bps/yr).
    pub net_certainty_equivalent_return_bps: S,
}

/// Evaluates the Chopra & Ziemba (1993) mean/variance/covariance estimation error loss hierarchy.
#[inline(always)]
pub fn evaluate_chopra_ziemba_mean_variance_estimation_sensitivity<S: Real>(
    cfg: &ChopraZiembaEstimationSensitivitySpec<S>,
) -> ChopraZiembaEstimationSensitivityReport<S> {
    let e_mu = cfg.mean_return_error_sigma.max_val(S::from_f64(1e-4));
    let e_var = cfg.variance_error_sigma.max_val(S::from_f64(1e-4));
    let e_cov = cfg.covariance_error_sigma.max_val(S::from_f64(1e-4));
    let gamma = cfg.investor_risk_aversion_gamma.max_val(S::from_f64(0.5));
    let sr_star = cfg.oracle_portfolio_sharpe_ratio.max_val(S::from_f64(0.05));

    // Chopra & Ziemba (1993): Mean error loss scales inversely with risk aversion gamma and is ~10x variance error
    // and ~20x covariance error loss at moderate risk aversion
    let loss_mu_bps = S::from_f64(10_000.0)
        * (S::from_f64(2.8) * e_mu * e_mu / gamma)
        * (S::one() + S::from_f64(0.3) * sr_star);
    let loss_var_bps = S::from_f64(10_000.0)
        * S::from_f64(0.025)
        * gamma
        * (S::from_f64(2.0) * e_var * e_var + e_cov * e_cov);
    let importance_ratio = loss_mu_bps / loss_var_bps.max_val(S::from_f64(1e-4));
    let oracle_ce_bps = S::from_f64(10_000.0) * (S::from_f64(0.5) * sr_star * sr_star / gamma);
    let net_ce_bps = oracle_ce_bps - loss_mu_bps - loss_var_bps;

    ChopraZiembaEstimationSensitivityReport {
        mean_error_cash_equivalent_loss_bps: loss_mu_bps,
        second_moment_cash_equivalent_loss_bps: loss_var_bps,
        mean_to_covariance_importance_ratio: importance_ratio,
        net_certainty_equivalent_return_bps: net_ce_bps,
    }
}
