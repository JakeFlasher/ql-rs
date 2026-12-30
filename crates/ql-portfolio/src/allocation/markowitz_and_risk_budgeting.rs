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
    reduce_augmented(&mut m, pivot_tol).map_err(|_| LinearSolveFailure::Singular)?;
    let x: Vec<T> = m.into_iter().map(|row| row[n]).collect();
    if x.iter().any(|v| !v.all_lanes_finite()) {
        return Err(LinearSolveFailure::NonFiniteSolution);
    }
    Ok((x, scale))
}

/// Solve all right-hand sides in the columns after the square left block.
pub(crate) fn reduce_augmented<T: Real>(
    m: &mut [Vec<T>],
    pivot_tol: f64,
) -> Result<(), AllocationError> {
    let n = m.len();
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
            return Err(AllocationError::SingularCovariance);
        }
        for value in &mut m[i][i..] {
            *value /= pivot;
        }
        for r in 0..n {
            if r != i {
                let factor = m[r][i];
                for j in i..m[i].len() {
                    let v = m[i][j];
                    m[r][j] -= factor * v;
                }
            }
        }
    }
    Ok(())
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

fn checked_markowitz_primal<T: Real>(
    s: &BoxConstrainedMarkowitzSpec<T>,
) -> Result<BoxConstrainedMarkowitzSpec<f64>, AllocationError> {
    let n = s.expected_returns.len();
    if n == 0
        || s.covariance.len() != n
        || s.lower_bounds.len() != n
        || s.upper_bounds.len() != n
        || !s.risk_aversion.all_lanes_finite()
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
    validate_covariance(&s.covariance, true)?;
    // Choose bounds in f64 and lift only the final partition onto an AD tape.
    let values = |xs: &[T]| xs.iter().map(|x| x.val()).collect::<Vec<_>>();
    Ok(BoxConstrainedMarkowitzSpec {
        covariance: s.covariance.iter().map(|row| values(row)).collect(),
        expected_returns: values(&s.expected_returns),
        risk_aversion: s.risk_aversion.val(),
        lower_bounds: values(&s.lower_bounds),
        upper_bounds: values(&s.upper_bounds),
    })
}

pub fn try_box_constrained_markowitz_weights<T: Real>(
    s: &BoxConstrainedMarkowitzSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let primal = checked_markowitz_primal(s)?;
        let state = markowitz_active_set(&primal)?;
        let weights = solve_markowitz_partition(s, &state)?;
        if !valid_budget(&weights, &primal.lower_bounds, &primal.upper_bounds) {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(weights)
    })
}

fn valid_budget<T: Real>(w: &[T], lo: &[f64], hi: &[f64]) -> bool {
    (w.iter().map(|x| x.val()).sum::<f64>() - 1.).abs() <= 1e-10
        && w.iter().enumerate().all(|(i, x)| {
            x.all_lanes_finite() && x.val() >= lo[i] - 1e-10 && x.val() <= hi[i] + 1e-10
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
    // A binding budget fixes the portfolio even for a singular covariance.
    if lo.iter().sum::<f64>() >= 1. {
        return Ok(vec![-1; n]);
    }
    if hi.iter().sum::<f64>() <= 1. {
        return Ok(vec![1; n]);
    }
    // -1 lower, +1 upper, 0 free. Equality bounds never release.
    let mut state: Vec<_> = (0..n)
        .map(|i| if lo[i] == hi[i] { -1 } else { 0 })
        .collect();
    let equal = 1. / n as f64;
    let mut current = if (0..n).any(|i| equal < lo[i] || equal > hi[i]) {
        project_equal_weights(lo, hi)?
    } else {
        vec![equal; n]
    };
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

        // A transfer between assets cancels any common return and covariance.
        // Test the bound against that directional derivative on its own scale.
        let reference = (0..n)
            .filter(|&i| state[i] == 0)
            .min_by(|&i, &j| s.covariance[i][i].total_cmp(&s.covariance[j][j]))
            .ok_or(AllocationError::SingularCovariance)?;
        let mut release = None;
        let mut worst = 0.0;
        for i in 0..n {
            if state[i] == 0 || lo[i] == hi[i] {
                continue;
            }
            let (risk, norm) = s.covariance[i]
                .iter()
                .zip(&s.covariance[reference])
                .zip(&current)
                .map(|((&a, &b), &w)| (a - b) * w)
                .fold((0., 0.), |(sum, norm), v| (sum + v, norm + v.abs()));
            let excess = s.expected_returns[i] - s.expected_returns[reference];
            let violation = state[i] as f64 * (s.risk_aversion * risk - excess);
            let scale = (s.risk_aversion * norm).max(excess.abs());
            if !violation.is_finite() || !scale.is_finite() {
                return Err(AllocationError::SingularCovariance);
            }
            // At a tie, an ulp of weight can move the marginal by the
            // curvature along this transfer even when its current exposure is zero.
            let curvature = (s.covariance[i][i] - s.covariance[reference][i])
                + (s.covariance[reference][reference] - s.covariance[i][reference]);
            let roundoff = 16. * f64::EPSILON * s.risk_aversion * curvature.abs();
            if violation > worst && violation > MARKOWITZ_REL_TOL * scale + roundoff {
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

pub(crate) fn solve_markowitz_partition<T: Real>(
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
        if free
            .iter()
            .any(|&i| !s.expected_returns[i].all_lanes_finite())
        {
            return Err(AllocationError::SingularCovariance);
        }
        // Subtract a common covariance only after validating the original
        // matrix. Its contribution to the objective is constant at unit budget.
        let common = s
            .covariance
            .iter()
            .flatten()
            .copied()
            .min_by(|a, b| a.val().total_cmp(&b.val()))
            .filter(|v| v.val() > 0.)
            .unwrap_or_else(T::zero);
        let cov = |i: usize, j: usize| s.covariance[i][j] - common;
        let variances = free.iter().map(|&i| cov(i, i).val());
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
            let variance = cov(i, i).val();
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
                a[ii][jj] = adjust(adjust(s.risk_aversion * cov(i, j), i), j);
            }
            // Match the budget constraint to the curvature scale for relative pivoting.
            a[ii][m] = adjust(T::from_f64(scale), i);
            a[m][ii] = a[ii][m];
            b[ii] = s.expected_returns[i]
                - offset
                - (0..state.len())
                    .filter(|&j| state[j] != 0)
                    .map(|j| s.risk_aversion * cov(i, j) * w[j])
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
    try_markowitz_tangency_weights(cov, &vec![T::one(); cov.len()])
}

pub fn markowitz_minimum_variance_weights<T: Real>(cov: &[Vec<T>]) -> Vec<T> {
    try_markowitz_minimum_variance_weights(cov).expect("valid covariance matrix")
}

pub fn try_markowitz_tangency_weights<T: Real>(
    cov: &[Vec<T>],
    excess: &[T],
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let scale = excess.iter().map(|x| x.val().abs()).fold(0., f64::max);
        let (exposures, vol) = solve_exposures(cov, excess, scale)?;
        normalize_exposures(exposures, &vol)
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

/// Penalize the expected return by the uncertainty radius times
/// `sqrt(w' Omega w + 1e-16)`, with the same budget and box constraints.
pub fn try_robust_markowitz_weights<T: Real>(
    s: &RobustMarkowitzSpec<T>,
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = s.expected_returns.len();
        let omega = &s.return_uncertainty_cov;
        if omega.len() != n
            || !s.uncertainty_radius.all_lanes_finite()
            || s.uncertainty_radius.val() < 0.
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let mut model = BoxConstrainedMarkowitzSpec {
            covariance: s.covariance.clone(),
            expected_returns: s.expected_returns.clone(),
            risk_aversion: s.risk_aversion,
            lower_bounds: s.lower_bounds.clone(),
            upper_bounds: s.upper_bounds.clone(),
        };
        let mut primal = checked_markowitz_primal(&model)?;
        let uncertainty = validate_covariance(omega, true)?;
        let max_vol = uncertainty.vol.iter().copied().fold(0., f64::max);

        // For fixed t the objective has the same gradient as a quadratic
        // with covariance gamma * Sigma + t * Omega. Solve t * norm(w) = radius.
        let gamma = s.risk_aversion.val();
        let radius = s.uncertainty_radius.val();
        primal.risk_aversion = 1.;
        let mut solve = |t: f64| {
            for i in 0..n {
                for j in 0..n {
                    primal.covariance[i][j] =
                        gamma * s.covariance[i][j].val() + t * omega[i][j].val();
                }
            }
            let state = markowitz_active_set(&primal)?;
            let w = solve_markowitz_partition(&primal, &state)?;
            Ok::<_, AllocationError>((w, state))
        };
        const FLOOR: f64 = 1e-16;
        let mut residual = |t: f64| {
            if t == 0. {
                return -radius;
            }
            let Ok((w, _)) = solve(t) else {
                return f64::NAN;
            };
            t * (uncertainty.variance(&w) + FLOOR).sqrt() - radius
        };
        // The unpenalized problem can be singular. Start at the asset scale
        // and grow the bracket only as needed to avoid swamping the base risk.
        let limit = 2. * radius / FLOOR.sqrt();
        let mut hi = radius / max_vol.max(FLOOR.sqrt());
        while hi > 0. && hi < limit && residual(hi) < 0. {
            hi = (hi * 2.).min(limit);
        }
        let t = ql_math::brent_solve(residual, 0., hi, 0., 128)
            .map_err(|_| AllocationError::SingularCovariance)?;
        let (w, state) = solve(t)?;
        let mut weights: Vec<T> = w.iter().copied().map(T::from_f64).collect();

        // On the selected face two Newton corrections with the Hessian
        // frozen at the optimum lift first and second risk. Center the
        // residuals so roundoff in a nearly hedged book cannot move the root.
        let live = s
            .expected_returns
            .iter()
            .chain(&s.lower_bounds)
            .chain(&s.upper_bounds)
            .chain(s.covariance.iter().flatten())
            .chain(omega.iter().flatten())
            .chain([&s.risk_aversion, &s.uncertainty_radius])
            .any(|x| x.has_nonzero_derivative_lanes());
        model.risk_aversion = T::one();
        let corrections = if live { 2 } else { 0 };
        for pass in 0..corrections {
            let (variance, v) =
                ql_math::covariance_variance_and_marginals(omega, &uncertainty.loadings, &weights)
                    .map_err(|_| AllocationError::SingularCovariance)?;
            let norm2 = variance + FLOOR;
            let scale = s.uncertainty_radius / norm2.sqrt();
            for i in 0..n {
                if pass == 0 {
                    for j in 0..n {
                        model.covariance[i][j] = T::from_f64(
                            gamma * s.covariance[i][j].val()
                                + scale.val()
                                    * (omega[i][j].val() - v[i].val() * v[j].val() / norm2.val()),
                        );
                    }
                }
                let marginal = s.expected_returns[i]
                    - s.risk_aversion * dot(&s.covariance[i], &weights)
                    - scale * v[i];
                model.expected_returns[i] =
                    dot(&model.covariance[i], &weights) + (marginal - marginal.val());
            }
            weights = solve_markowitz_partition(&model, &state)?;
            for (x, &base) in weights.iter_mut().zip(&w) {
                *x = (*x - x.val()) + base;
            }
        }
        if !valid_budget(&weights, &primal.lower_bounds, &primal.upper_bounds) {
            return Err(AllocationError::SingularCovariance);
        }
        Ok(weights)
    })
}

pub fn robust_markowitz_weights<T: Real>(s: &RobustMarkowitzSpec<T>) -> Vec<T> {
    try_robust_markowitz_weights(s).expect("valid robust Markowitz inputs")
}

// Keep the factor from PSD validation. Near a hedge the squared factor
// exposures can remain meaningful when summing w_i C_ij w_j loses every bit.
pub(crate) struct CovarianceFactors {
    pub(super) vol: Vec<f64>,
    pub(super) loadings: Vec<Vec<f64>>,
}

impl CovarianceFactors {
    pub(crate) fn variance<T: Real>(&self, w: &[T]) -> T {
        ql_math::covariance_factor_variance(&self.loadings, w)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
    }
}

pub(crate) fn validate_covariance<T: Real>(
    c: &[Vec<T>],
    allow_singular: bool,
) -> Result<CovarianceFactors, AllocationError> {
    let (vol, loadings) =
        ql_math::covariance_factors(c, allow_singular).map_err(|error| match error {
            ql_math::CovarianceError::InvalidMatrix => AllocationError::InvalidDimensions,
            ql_math::CovarianceError::NotPositive | ql_math::CovarianceError::NonFiniteResult => {
                AllocationError::SingularCovariance
            }
        })?;
    Ok(CovarianceFactors { vol, loadings })
}

// Two-asset covariance solve in volatility units. Factoring 1−ρ² keeps
// the small eigenvalue even when both covariance products underflow.
pub(crate) fn solve_two_asset_covariance<T: Real>(vol: [T; 2], rho: T, rhs: [T; 2]) -> [T; 2] {
    let [x, y] = [rhs[0] / vol[0], rhs[1] / vol[1]];
    let det = (T::one() - rho) * (T::one() + rho);
    [(x - rho * y) / det / vol[0], (y - rho * x) / det / vol[1]]
}

// Freeze the change of coordinates, keeping the covariance and its jets live.
// With C = D R D, solve in units of volatility and recover weights via D^-1.
pub(super) fn checked_correlation<T: Real>(
    cov: &[Vec<T>],
) -> Result<(Vec<Vec<T>>, CovarianceFactors), AllocationError> {
    let factors = validate_covariance(cov, false)?;
    Ok((covariance_in_units(cov, &factors.vol), factors))
}

fn covariance_in_units<T: Real>(cov: &[Vec<T>], vol: &[f64]) -> Vec<Vec<T>> {
    cov.iter()
        .zip(vol)
        .map(|(row, &s)| {
            row.iter()
                .zip(vol)
                .map(|(&x, &t)| x / s.min(t) / s.max(t))
                .collect()
        })
        .collect()
}

pub(super) fn solve_exposures<T: Real>(
    cov: &[Vec<T>],
    excess: &[T],
    scale: f64,
) -> Result<(Vec<T>, Vec<f64>), AllocationError> {
    if cov.len() != excess.len() || excess.iter().any(|x| !x.all_lanes_finite()) {
        return Err(AllocationError::InvalidDimensions);
    }
    let (corr, CovarianceFactors { vol, .. }) = checked_correlation(cov)?;
    if scale == 0. {
        return Err(AllocationError::SingularCovariance);
    }
    let rhs: Vec<_> = excess
        .iter()
        .zip(&vol)
        .map(|(&x, &s)| x / scale / s)
        .collect();
    Ok((solve_linear_generic(&corr, &rhs)?, vol))
}

fn normalize_exposures<T: Real>(mut x: Vec<T>, vol: &[f64]) -> Result<Vec<T>, AllocationError> {
    let unit = vol.iter().copied().fold(f64::INFINITY, f64::min);
    for (v, &s) in x.iter_mut().zip(vol) {
        *v = *v * (unit / s);
    }
    let z = x.iter().fold(T::zero(), |a, b| a + *b);
    let gross = x.iter().map(|v| v.val().abs()).sum::<f64>();
    if !z.all_lanes_finite() || z.val().abs() <= 1e-14 * gross {
        return Err(AllocationError::SingularCovariance);
    }
    for v in &mut x {
        *v /= z;
        if !v.all_lanes_finite() {
            return Err(AllocationError::SingularCovariance);
        }
    }
    Ok(x)
}

fn budget_residual<T: Real>(c: &[Vec<T>], b: &[T], y: &[T]) -> Vec<T> {
    c.iter()
        .enumerate()
        .map(|(i, row)| crate::wdro_evar_allocation::dot(row, y) - b[i] / y[i])
        .collect()
}

fn budget_newton_step<T: Real>(
    c: &[Vec<T>],
    b: &[T],
    y: &[T],
    mut f: Vec<T>,
) -> Result<Vec<T>, AllocationError> {
    let mut h = c.to_vec();
    for (i, row) in h.iter_mut().enumerate() {
        row[i] += b[i] / y[i] / y[i];
        // Very small positive budgets can give the Hessian a large diagonal.
        let scale = row[i].val();
        f[i] = f[i] / scale;
        for v in row {
            *v = *v / scale;
        }
    }
    solve_linear_generic(&h, &f)
}

fn solve_budget_exposures(c: &[Vec<f64>], b: &[f64]) -> Result<Vec<f64>, AllocationError> {
    let n = b.len();
    let mut y = b.iter().map(|x| x.sqrt()).collect::<Vec<_>>();
    // Coordinate descent is cheap on ordinary books. Near a hedge, the
    // common scale of two offsetting exposures grows very slowly.
    for _ in 0..64 {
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
            let ny = if off > 0. {
                2. * b[i] / (off + disc.sqrt())
            } else {
                (disc.sqrt() - off) / (2. * diag)
            };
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
    const MAX_STEPS: usize = 32;
    for step in 0..=MAX_STEPS {
        let f = budget_residual(c, b, &y);
        // Check the actual risk shares. At the iteration limit retain the
        // residual tolerance for solutions at the resolution of the weights.
        if (0..n).all(|i| {
            f[i].is_finite()
                && (f[i].abs() * y[i] <= 1e-13 * b[i]
                    || (step == MAX_STEPS && f[i].abs() <= 1e-10 * (1. + b[i] / y[i])))
        }) {
            return Ok(y);
        }
        if step == MAX_STEPS {
            break;
        }
        let d = budget_newton_step(c, b, &y, f)?;
        let mut alpha = 1.0_f64;
        while alpha > 1e-8 && (0..n).any(|i| y[i] - alpha * d[i] <= 0.0) {
            alpha *= 0.5;
        }
        for i in 0..n {
            y[i] -= alpha * d[i];
            if !y[i].is_finite() || y[i] <= 0. {
                return Err(AllocationError::SingularCovariance);
            }
        }
    }
    Err(AllocationError::SingularCovariance)
}

pub fn try_risk_budgeting_weights<T: Real>(
    cov: &[Vec<T>],
    budgets: &[T],
) -> Result<Vec<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        let n = cov.len();
        if budgets.len() != n
            || budgets
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let CovarianceFactors { mut vol, .. } = validate_covariance(cov, false)?;
        if n > 2 {
            // Exact binary scaling preserves the small difference between
            // two almost offsetting covariance entries before netting.
            for v in &mut vol {
                *v = binary_unit(*v);
            }
        }
        let cov_norm = covariance_in_units(cov, &vol);
        let unit = budgets.iter().map(|x| x.val()).fold(0., f64::max);
        let mut b_t: Vec<T> = budgets.iter().map(|&x| x / unit).collect();
        let sum = b_t.iter().fold(T::zero(), |a, &x| a + x);
        for b in &mut b_t {
            *b /= sum;
        }
        if n == 2 {
            // The risk ratio satisfies A r² + B r - C = 0. Solving for
            // the ratio directly avoids the divergent scale as rho tends to -1.
            let a = b_t[1] * cov_norm[0][0];
            let b = b_t[1] * cov_norm[0][1] - b_t[0] * cov_norm[1][0];
            let c = b_t[0] * cov_norm[1][1];
            let root = (b * b + a * c * 4.).sqrt();
            let y = if b.val() >= 0. {
                vec![c * 2., root + b]
            } else {
                vec![root - b, a * 2.]
            };
            return normalize_exposures(y, &vol);
        }
        let cf: Vec<Vec<_>> = cov_norm
            .iter()
            .map(|r| r.iter().map(|v| v.val()).collect())
            .collect();
        let b: Vec<_> = b_t.iter().map(|x| x.val()).collect();
        let y = solve_budget_exposures(&cf, &b)?;

        // Lift the derivatives of R y - b / y = 0 only for live inputs.
        let mut yt: Vec<T> = y.iter().copied().map(T::from_f64).collect();
        if cov_norm
            .iter()
            .flatten()
            .chain(&b_t)
            .any(|x| x.has_nonzero_derivative_lanes())
        {
            // Repeat the two lifts if offsetting exposures cancel more
            // than half the significant bits of a standalone contribution.
            let hedged = (0..n).any(|i| cf[i][i] * y[i] * y[i] * f64::EPSILON.sqrt() > b[i]);
            for _ in 0..if hedged { 4 } else { 2 } {
                let f = budget_residual(&cov_norm, &b_t, &yt);
                let delta = budget_newton_step(&cov_norm, &b_t, &yt, f)?;
                for i in 0..n {
                    yt[i] -= delta[i] - delta[i].val();
                }
            }
        }
        normalize_exposures(yt, &vol)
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

// Keep unchecked Euler calculations quadratic unless cancellation or overflow
// threatens the variance. Use primal values so a trial sum never reaches a tape.
pub(crate) fn hedge_factors<T: Real>(cov: &[Vec<T>], w: &[T]) -> Option<CovarianceFactors> {
    if cov.len() != w.len() {
        return None;
    }
    let mut q = 0.;
    let mut norm = 0.;
    for i in 0..w.len() {
        // The symmetric tape sum doubles each off-diagonal exposure.
        if cov[i][i].val() > f64::MAX / 4. {
            return validate_covariance(cov, true).ok();
        }
        for j in 0..w.len() {
            let term = w[i].val() * cov[i][j].val() * w[j].val();
            q += term;
            norm += term.abs();
        }
    }
    if !q.is_finite() || norm > 0. && q.abs() <= f64::EPSILON.sqrt() * norm {
        validate_covariance(cov, true).ok()
    } else {
        None
    }
}

// Binary scaling preserves adjacent offsetting exposures.
pub(crate) fn binary_unit(peak: f64) -> f64 {
    ql_ad::scalbn_bits(0.5, ql_ad::frexp_bits(peak.min(f64::MAX)).1)
}

pub(crate) fn exposure_unit(peak: f64) -> f64 {
    binary_unit(crate::allocation::extreme_unit(peak))
}

// Volatility can be representable when its square is out of range.
// Return the weights and peak standalone volatility in a common unit.
pub(crate) fn euler_exposures<'a, C: Real, T: Real>(
    cov: &[Vec<C>],
    w: &'a [T],
) -> (std::borrow::Cow<'a, [T]>, f64, f64) {
    let peak = w
        .iter()
        .enumerate()
        .map(|(i, x)| cov[i][i].val().sqrt() * x.val().abs())
        .fold(0., f64::max);
    let unit = exposure_unit(peak);
    if unit == 1. {
        return (std::borrow::Cow::Borrowed(w), unit, peak);
    }
    let scaled = w
        .iter()
        .zip(cov)
        .map(|(&x, row)| {
            // A cash holding can dwarf every risky exposure.
            if x.all_lanes_finite()
                && !(x.val() / unit).is_finite()
                && row.iter().all(|v| v.same_value_and_risk(&C::zero()))
            {
                T::zero()
            } else {
                x / unit
            }
        })
        .collect();
    (std::borrow::Cow::Owned(scaled), unit, peak / unit)
}

// For fixed C = l lᵀ, σ = |lᵀw| is locally linear off the hedge.
// Differentiating wᵢ(Cw)ᵢ/σ there can subtract two huge opposing Greeks.
pub(crate) fn rank_one_euler<T: Real>(cov: &[Vec<T>], w: &[T]) -> Option<(T, Vec<T>)> {
    if !w.iter().any(Real::has_nonzero_derivative_lanes)
        || cov.len() != w.len()
        || cov.iter().any(|row| row.len() != w.len())
    {
        return None;
    }
    let p = (0..w.len()).max_by(|&i, &j| cov[i][i].val().total_cmp(&cov[j][j].val()))?;
    let pivot = cov[p][p].val();
    if !pivot.is_finite() || pivot <= 0. {
        return None;
    }
    // Test every entry against the pivot column before any rounding.
    // Even one ulp of independent variance requires the general formula.
    let wide = ql_ad::ScaledJetCoeff::from_f64;
    for (i, row) in cov.iter().enumerate() {
        for (j, x) in row.iter().enumerate() {
            if x.has_nonzero_derivative_lanes()
                || !x.val().is_finite()
                || x.val() != cov[j][i].val()
                || (wide(x.val()) * pivot - wide(row[p].val()) * cov[j][p].val()).hi != 0.
            {
                return None;
            }
        }
    }
    let vol = pivot.sqrt();
    let unit = 2. * binary_unit(vol);
    let terms: Vec<_> = w
        .iter()
        .zip(cov)
        .map(|(&x, row)| (wide(row[p].val()) / unit, [x]))
        .collect();
    let net = T::sum_products(&terms);
    if net.val() == 0. {
        return Some((T::zero(), vec![T::zero(); w.len()]));
    }
    let sign = net.val().signum();
    let contributions = w
        .iter()
        .zip(cov)
        .map(|(&x, row)| x * (sign * row[p].val() / vol))
        .collect();
    Some((net.abs() * (unit / vol), contributions))
}

pub fn euler_risk_contributions<T: Real>(cov: &[Vec<T>], w: &[T]) -> (T, Vec<T>) {
    if let [x] = w
        && x.val() != 0.
        && cov[0][0].val() > 0.
    {
        let sigma = x.abs() * cov[0][0].sqrt();
        return (sigma, vec![sigma]);
    }
    if let Some(result) = rank_one_euler(cov, w) {
        return result;
    }
    let (scaled, unit, _) = euler_exposures(cov, w);
    if unit == 1. {
        return euler_in_units(cov, w);
    }
    let (sigma, mut contributions) = euler_in_units(cov, &scaled);
    for x in &mut contributions {
        *x = *x * unit;
    }
    (sigma * unit, contributions)
}

fn euler_in_units<T: Real>(cov: &[Vec<T>], w: &[T]) -> (T, Vec<T>) {
    let (q, marginal) = if let Some(factors) = hedge_factors(cov, w) {
        let Ok(result) = ql_math::covariance_variance_and_marginals(cov, &factors.loadings, w)
        else {
            let nan = T::from_f64(f64::NAN);
            return (nan, vec![nan; w.len()]);
        };
        result
    } else {
        let mut q = T::zero();
        for i in 0..w.len() {
            for j in 0..w.len() {
                q += w[i] * cov[i][j] * w[j];
            }
        }
        (q, cov.iter().map(|row| dot(row, w)).collect())
    };
    if q.val() == 0. {
        return (T::zero(), vec![T::zero(); w.len()]);
    }
    let sig = q.sqrt();
    let rc = w.iter().zip(marginal).map(|(&x, v)| x * v / sig).collect();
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
    /// One multiplicative step. Nonpositive contributions make the update undefined (`NaN`).
    pub tail_risk_parity_weight_w1: T,
}

pub(super) fn input<T: Real>(x: T, admissible: bool) -> T {
    if admissible && x.all_lanes_finite() {
        x
    } else {
        T::from_f64(f64::NAN)
    }
}

pub(super) fn positive_input<T: Real>(x: T) -> T {
    input(x, x.val() > 0.)
}

pub(super) fn nonnegative_input<T: Real>(x: T) -> T {
    input(x, x.val() >= 0.)
}

/// Euler allocation for a two-asset Cornish–Fisher approximation.
/// The portfolio skew and excess kurtosis are weight-averaged loadings.
/// Full co-moment tensors are unavailable. A hedge can have negative risk.
pub fn evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation<T: Real>(
    spec: &BoudtCornishFisherMvarSpec<T>,
) -> BoudtCornishFisherMvarAnalytics<T> {
    let fraction = |x: T| input(x, x.val() > 0. && x.val() < 1.);
    let w = fraction(spec.initial_weight_w1);
    let u = T::one() - w;
    let budget = fraction(spec.target_risk_budget_b1);
    let s1 = positive_input(spec.volatility_sigma1);
    let s2 = positive_input(spec.volatility_sigma2);
    let rho = input(
        spec.return_correlation_rho,
        spec.return_correlation_rho.val().abs() < 1.,
    );
    let unit = s1.val().max(s2.val());
    let x = w * (s1 / unit);
    let y = u * (s2 / unit);
    let variance = (x - y) * (x - y) + (rho + 1.) * x * y * 2.;
    let vol_share = x * ((x - y) + (rho + 1.) * y) / variance;

    let skew1 = spec.loss_skewness_loading_s1;
    let skew2 = spec.loss_skewness_loading_s2;
    let kurt1 = nonnegative_input(spec.excess_kurtosis_loading_k1);
    let kurt2 = nonnegative_input(spec.excess_kurtosis_loading_k2);
    let skew = w * skew1 + u * skew2;
    let kurt = w * kurt1 + u * kurt2;
    let z = input(
        spec.normal_tail_quantile_z,
        spec.normal_tail_quantile_z.val() > 1.,
    );
    let z2 = z * z;
    let a = (z2 - 1.) / 6.;
    let b = z * (z2 - 3.) / 24.;
    let c = z * (z2 * 2. - 5.) / 36.;
    let quantile = z + a * skew + b * kurt - c * skew * skew;
    let slope = (a - c * skew * 2.) * (skew1 - skew2) + b * (kurt1 - kurt2);

    // Differentiating R(w,1-w) gives RC1/R = w + w(1−w) R'/R.
    let share = vol_share + w * u * slope / input(quantile, quantile.val() != 0.);
    let updated = if quantile.val() > 0. && share.val() > 0. && share.val() < 1. {
        let a = w * budget.sqrt() * (T::one() - share).sqrt();
        let b = u * (T::one() - budget).sqrt() * share.sqrt();
        a / (a + b)
    } else {
        T::from_f64(f64::NAN)
    };
    BoudtCornishFisherMvarAnalytics {
        cornish_fisher_quantile_z_cf: quantile,
        portfolio_modified_var: variance.sqrt() * quantile * unit,
        asset1_modified_var_contribution_share: share,
        tail_risk_parity_weight_w1: updated,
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

// Starting point for the primal box-constrained solves. Free assets receive
// the same weight after accounting for the assets fixed at their bounds.
fn project_equal_weights(lower: &[f64], upper: &[f64]) -> Result<Vec<f64>, AllocationError> {
    let n = lower.len();
    if lower.iter().zip(upper).any(|(l, u)| *l > u + 1e-12) {
        return Err(AllocationError::InvalidDimensions);
    }
    if lower.iter().sum::<f64>() > 1. + 1e-12 || upper.iter().sum::<f64>() < 1. - 1e-12 {
        return Err(AllocationError::InfeasibleBounds);
    }
    let equal = 1. / n as f64;
    let mut lo = upper
        .iter()
        .map(|u| equal - u)
        .fold(f64::INFINITY, f64::min);
    let mut hi = lower
        .iter()
        .map(|l| equal - l)
        .fold(f64::NEG_INFINITY, f64::max);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let sum: f64 = lower
            .iter()
            .zip(upper)
            .map(|(&l, &u)| (equal - mid).max(l).min(u))
            .sum();
        if sum > 1. {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let candidate = equal - 0.5 * (lo + hi);
    let (mut free, mut fixed, mut count) = (0., 0., 0);
    for (&l, &u) in lower.iter().zip(upper) {
        if candidate <= l {
            fixed += l;
        } else if candidate >= u {
            fixed += u;
        } else {
            free += equal;
            count += 1;
        }
    }
    let weight = if count > 0 {
        equal - (free + fixed - 1.) / count as f64
    } else {
        candidate
    };
    Ok(lower
        .iter()
        .zip(upper)
        .map(|(&l, &u)| {
            if candidate <= l {
                l
            } else if candidate >= u {
                u
            } else {
                weight.max(l).min(u)
            }
        })
        .collect())
}

// The smooth positive part, its derivative and the regularized absolute value.
pub(crate) fn smooth_hinge<T: Real>(u: T, eps: T) -> (T, T, T) {
    let radius = (u * u + eps * eps).sqrt();
    let value = if u.val() < 0. {
        eps * (eps * 0.5 / (radius - u))
    } else {
        (u + radius) * 0.5
    };
    (value, value / radius, radius)
}

// Accumulate the small corrections separately from the integer number
// of exceedances. On an empirical quantile interval those corrections can
// determine the entire root even when each positive slope rounds to one.
fn cvar_slope_residual<T: Real>(
    losses: impl Iterator<Item = T>,
    z: T,
    tail_mass: T,
    eps: T,
) -> (T, T) {
    let (mut correction, mut density) = (T::zero(), T::zero());
    let mut above = 0.;
    for loss in losses {
        let u = loss - z;
        let positive = u.val() > 0.;
        let (_, slope, r) = smooth_hinge(if positive { -u } else { u }, eps);
        if positive {
            above += 1.;
            correction -= slope;
        } else {
            correction += slope;
        }
        density += (eps / r) * (eps / r) * 0.5 / r;
    }
    (T::from_f64(above) - tail_mass + correction, density)
}

pub(crate) fn smooth_cvar_threshold<T: Real>(
    losses: &[T],
    tail_mass: T,
    eps: T,
) -> Result<T, AllocationError> {
    // At the minimum loss each hinge slope is at least 1/2. Above the maximum
    // loss by d each slope is bounded by eps^2 / (4 d^2).
    let low = losses.iter().map(|l| l.val()).fold(f64::INFINITY, f64::min);
    let high = losses
        .iter()
        .map(|l| l.val())
        .fold(f64::NEG_INFINITY, f64::max)
        + eps.val() * (losses.len() as f64 / tail_mass.val()).sqrt();
    let residual = |z: f64| {
        cvar_slope_residual(
            losses.iter().map(|l| l.val()),
            z,
            tail_mass.val(),
            eps.val(),
        )
        .0
    };
    let root = ql_math::brent_solve(residual, low, high, 0., 512)
        .map_err(|_| AllocationError::SingularCovariance)?;
    let mut z = T::from_f64(root);
    for _ in 0..2 {
        let (residual, density) = cvar_slope_residual(losses.iter().copied(), z, tail_mass, eps);
        z += residual / density;
    }
    if !z.all_lanes_finite() {
        return Err(AllocationError::SingularCovariance);
    }
    Ok(z)
}

pub(super) fn dot<T: Real>(x: &[T], y: &[T]) -> T {
    x.iter().zip(y).fold(T::zero(), |a, (&x, &y)| a + x * y)
}

// Eliminating the optimal threshold from smoothed CVaR leaves a Hessian
// given by the covariance of scenario returns under hinge curvature.
fn cvar_model<T: Real>(
    s: &MeanCvarSpec<T>,
    w: &[T],
    tail_mass: f64,
    eps: f64,
) -> Result<(BoxConstrainedMarkowitzSpec<T>, Vec<T>), AllocationError> {
    let n = w.len();
    let losses: Vec<_> = s.scenario_returns.iter().map(|r| -dot(r, w)).collect();
    let z = smooth_cvar_threshold(&losses, T::from_f64(tail_mass), T::from_f64(eps))?;
    let mut density = Vec::with_capacity(losses.len());
    let mut mass = T::zero();
    let mut center = vec![T::zero(); n];
    let mut gradient: Vec<_> = s.expected_returns.iter().map(|&x| -x).collect();
    let scale = s.risk_aversion / tail_mass;
    for (&loss, row) in losses.iter().zip(&s.scenario_returns) {
        let (_, p, r) = smooth_hinge(loss - z, T::from_f64(eps));
        let h = T::from_f64(0.5 * eps * eps) / r / r / r;
        density.push(h);
        mass += h;
        for i in 0..n {
            center[i] += h * row[i];
            gradient[i] -= scale * p * row[i];
        }
    }
    if !mass.all_lanes_finite()
        || mass.val() <= 0.
        || gradient.iter().any(|x| !x.all_lanes_finite())
    {
        return Err(AllocationError::SingularCovariance);
    }
    for x in &mut center {
        *x /= mass;
    }
    let mut hessian = vec![vec![T::zero(); n]; n];
    for (&h, row) in density.iter().zip(&s.scenario_returns) {
        for i in 0..n {
            for j in 0..=i {
                hessian[i][j] += scale * h * (row[i] - center[i]) * (row[j] - center[j]);
                hessian[j][i] = hessian[i][j];
            }
        }
    }
    let expected_returns = hessian
        .iter()
        .zip(&gradient)
        .map(|(r, &g)| dot(r, w) - g)
        .collect();
    Ok((
        BoxConstrainedMarkowitzSpec {
            covariance: hessian,
            expected_returns,
            risk_aversion: T::one(),
            lower_bounds: s.lower_bounds.clone(),
            upper_bounds: s.upper_bounds.clone(),
        },
        gradient,
    ))
}

fn cvar_minimum(
    s: &MeanCvarSpec<f64>,
    tail_mass: f64,
    eps: f64,
) -> Result<Vec<f64>, AllocationError> {
    let n = s.expected_returns.len();
    let mut w = project_equal_weights(&s.lower_bounds, &s.upper_bounds)?;
    let max_return = s
        .expected_returns
        .iter()
        .map(|&x| x.abs())
        .fold(0., f64::max);
    let max_scenario = s
        .scenario_returns
        .iter()
        .flatten()
        .map(|x| x.abs())
        .fold(0., f64::max);
    let tolerance = 1e-12 * (max_return + s.risk_aversion * max_scenario);
    for _ in 0..96 {
        let (mut model, gradient) = cvar_model(s, &w, tail_mass, eps)?;
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..n {
            if w[i] < s.upper_bounds[i] {
                low = low.min(gradient[i]);
            }
            if w[i] > s.lower_bounds[i] {
                high = high.max(gradient[i]);
            }
        }
        let gap = high - low;
        // An ulp of weight can move a sharp hinge by its local curvature.
        let curvature = (0..n).map(|i| model.covariance[i][i]).fold(0., f64::max);
        if gap <= tolerance + 16. * f64::EPSILON * curvature {
            return Ok(w);
        }
        // Regularize the search direction only. Line search and final risk
        // use the original objective, including on rank-deficient scenarios.
        let damping = 1e-10 * curvature.max(gap);
        for i in 0..n {
            model.covariance[i][i] += damping;
            model.expected_returns[i] += damping * w[i];
        }
        let candidate = try_box_constrained_markowitz_weights(&model)?;
        let dir: Vec<_> = candidate.iter().zip(&w).map(|(&a, &b)| a - b).collect();
        let base: Vec<_> = s.scenario_returns.iter().map(|r| -dot(r, &w)).collect();
        // The direction sums to zero. Center each row to avoid cancellation
        // in the directional derivative close to the optimum.
        let pivot = (1..n).fold(0, |p, i| if dir[i].abs() > dir[p].abs() { i } else { p });
        let along = |r: &[f64]| {
            r.iter()
                .zip(&dir)
                .map(|(&x, &d)| (x - r[pivot]) * d)
                .sum::<f64>()
        };
        let dl: Vec<_> = s.scenario_returns.iter().map(|r| -along(r)).collect();
        let dm = along(&s.expected_returns);
        let derivative = |t: f64| {
            let trial: Vec<_> = base.iter().zip(&dl).map(|(&l, &d)| l + t * d).collect();
            let Ok(z) = smooth_cvar_threshold(&trial, tail_mass, eps) else {
                return f64::NAN;
            };
            s.risk_aversion / tail_mass
                * trial
                    .iter()
                    .zip(&dl)
                    .map(|(&l, &d)| smooth_hinge(l - z, eps).1 * d)
                    .sum::<f64>()
                - dm
        };
        if derivative(1.) <= 0. {
            w = candidate;
        } else if derivative(0.) >= 0. {
            return Err(AllocationError::SingularCovariance);
        } else {
            let t = ql_math::brent_solve(derivative, 0., 1., 0., 128)
                .map_err(|_| AllocationError::SingularCovariance)?;
            for (x, d) in w.iter_mut().zip(dir) {
                *x += t * d;
            }
        }
    }
    Err(AllocationError::SingularCovariance)
}

/// Minimize smoothed CVaR times risk aversion minus expected return.
/// The hinge width is at least 1e-5. Risk is local to the selected active bounds.
/// A failed solve or a singular active-face lift returns `SingularCovariance`.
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
        // Under the unit budget a common return translates every loss
        // equally. Keep that level out of all hinge evaluations, including AD.
        let shift = s.scenario_returns[0][0];
        let mean_shift = s.expected_returns[0];
        let mut centered = s.clone();
        for r in centered.scenario_returns.iter_mut().flatten() {
            *r -= shift;
        }
        for r in &mut centered.expected_returns {
            *r -= mean_shift;
        }
        let s = &centered;
        let eps = s.smoothing_eps.max(1e-5);
        let tail_mass = (1.0 - s.confidence) * m_scen as f64;
        let values = |xs: &[T]| xs.iter().map(|x| x.val()).collect::<Vec<_>>();
        let scalar = MeanCvarSpec {
            scenario_returns: s.scenario_returns.iter().map(|r| values(r)).collect(),
            expected_returns: values(&s.expected_returns),
            risk_aversion: s.risk_aversion.val(),
            confidence: s.confidence,
            smoothing_eps: eps,
            lower_bounds: values(&s.lower_bounds),
            upper_bounds: values(&s.upper_bounds),
        };
        let optimum = cvar_minimum(&scalar, tail_mass, eps)?;
        let mut w: Vec<_> = optimum.iter().map(|&v| T::from_f64(v)).collect();
        if s.scenario_returns
            .iter()
            .flatten()
            .chain(&s.expected_returns)
            .chain(&s.lower_bounds)
            .chain(&s.upper_bounds)
            .chain([&s.risk_aversion])
            .any(|x| x.has_nonzero_derivative_lanes())
        {
            let state: Vec<_> = (0..n)
                .map(|i| {
                    if optimum[i] <= scalar.lower_bounds[i] {
                        -1
                    } else if optimum[i] >= scalar.upper_bounds[i] {
                        1
                    } else {
                        0
                    }
                })
                .collect();
            for _ in 0..2 {
                let (model, _) = cvar_model(s, &w, tail_mass, eps)?;
                w = solve_markowitz_partition(&model, &state)?;
            }
        }
        let ls: Vec<_> = s.scenario_returns.iter().map(|r| -dot(r, &w)).collect();
        let eps = T::from_f64(eps);
        let zeta = smooth_cvar_threshold(&ls, T::from_f64(tail_mass), eps)?;
        let cvar = zeta
            + ls.iter()
                .fold(T::zero(), |sum, &l| sum + smooth_hinge(l - zeta, eps).0)
                / tail_mass;
        let cvar = cvar - shift;
        let zeta = zeta - shift;
        let er = dot(&s.expected_returns, &w) + mean_shift;
        if !valid_budget(&w, &scalar.lower_bounds, &scalar.upper_bounds)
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

// For full Kelly, C w = excess, so excess' w is also the full portfolio variance.
fn full_kelly<T: Real>(cov: &[Vec<T>], excess: &[T]) -> Result<(Vec<T>, T), AllocationError> {
    let (mut w, vol) = solve_exposures(cov, excess, 1.)?;
    for (x, sigma) in w.iter_mut().zip(vol) {
        *x = *x / sigma;
    }
    let variance = dot(excess, &w);
    if !variance.all_lanes_finite() || variance.val() < 0. {
        return Err(AllocationError::SingularCovariance);
    }
    Ok((w, variance))
}

fn fractional_kelly_stats<T: Real>(cash_rate: T, variance: T, fraction: T) -> (T, T) {
    let growth = cash_rate + fraction * variance - fraction * fraction * variance * 0.5;
    let volatility = if variance.val() == 0. {
        T::zero()
    } else {
        fraction * variance.sqrt()
    };
    (growth, volatility)
}

#[derive(Clone, Debug, PartialEq)]
pub struct BussetiBoydRiskConstrainedKellySpec<T: Real = f64> {
    pub excess_return_means: Vec<T>,
    pub covariance: Vec<Vec<T>>,
    pub risk_free_rate: T,
    pub drawdown_floor_alpha: T,
    pub max_drawdown_prob_beta: T,
    /// Nonnegative capital available immediately. A positive charge
    /// against zero available capital gives an infinite dislocation.
    pub specialist_immediate_capital: T,
    pub slow_moving_external_capital: T,
    /// Annualized exponential arrival rate of external capital.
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
    /// Arrival half-life in calendar days (365 per year). Infinite at zero arrival rate.
    pub half_life_capital_recovery_days: T,
}

/// Covariance-based fractional Kelly approximation with a separate fire-sale
/// discount that decays as external capital arrives. The allocation uses the
/// quadratic growth approximation and does not guarantee a drawdown probability.
pub fn solve_busseti_boyd_risk_constrained_kelly<T: Real>(
    s: &BussetiBoydRiskConstrainedKellySpec<T>,
) -> BussetiBoydRiskConstrainedKellyReport<T> {
    use ql_math::scaled_math::mul_ratio;
    let (w, variance) =
        TapeScope::rollback_on_err(|| full_kelly(&s.covariance, &s.excess_return_means))
            .unwrap_or_else(|_| {
                let nan = T::from_f64(f64::NAN);
                (vec![nan; s.excess_return_means.len()], nan)
            });
    let probability = |x: T| input(x, x.val() > 0. && x.val() < 1.);
    let lam = probability(s.max_drawdown_prob_beta).ln() / probability(s.drawdown_floor_alpha).ln();
    let bound = T::from_f64(2.0) / (T::one() + lam);
    let kap = if bound.val() > 1. { T::one() } else { bound };
    let wc = w.iter().map(|&x| x * kap).collect::<Vec<_>>();
    let gf = s.risk_free_rate + variance * 0.5;
    let (gc, vol) = fractional_kelly_stats(s.risk_free_rate, variance, kap);
    let rate = nonnegative_input(s.capital_arrival_rate);
    let log_decay = -rate * nonnegative_input(s.dislocation_horizon_years);
    let initial = nonnegative_input(s.specialist_immediate_capital);
    let arrived = -nonnegative_input(s.slow_moving_external_capital) * log_decay.exp_m1();
    let notional = s.forced_liquidation_notional.abs();
    let exposure = kap * kap * variance;
    let dis = mul_ratio(exposure, notional, initial) * 1e4;
    // Horizon capital can cover a charge even if the initial ratio
    // overflows. Both capital amounts can be finite while their sum overflows.
    let unit = if initial.val() > f64::MAX - arrived.val() {
        2.
    } else {
        1.
    };
    let remaining = mul_ratio(exposure, notional / unit, initial / unit + arrived / unit) * 1e4;
    BussetiBoydRiskConstrainedKellyReport {
        full_kelly_weights: w,
        risk_constrained_kelly_weights: wc,
        drawdown_risk_aversion_lambda: lam,
        kelly_fraction_kappa: kap,
        full_kelly_expected_log_growth: gf,
        constrained_kelly_expected_log_growth: gc,
        constrained_portfolio_volatility: vol,
        initial_fire_sale_dislocation_bps: dis,
        horizon_fire_sale_discount_bps: remaining * log_decay.exp(),
        half_life_capital_recovery_days: if rate.val() == 0. {
            T::from_f64(f64::INFINITY)
        } else {
            T::from_f64(365. * std::f64::consts::LN_2) / rate
        },
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct KellyAllocationSpec<T: Real = f64> {
    pub expected_returns: Vec<T>,
    pub covariance: Vec<Vec<T>>,
    pub risk_free_rate: T,
    /// Nonnegative cap on the fraction of the full Kelly portfolio.
    pub max_kelly_fraction: T,
    /// Maximum loss fraction in (0, 1). The corresponding wealth floor is one minus this value.
    pub max_drawdown_limit: T,
    /// Target tail probability in (0, 1) for the covariance approximation.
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

/// Scale the full Kelly portfolio using a covariance approximation to
/// Busseti, Ryu and Boyd (2016), eq. (14). This gives no exact probability guarantee.
pub fn try_kelly_fractional_allocation<T: Real>(
    s: &KellyAllocationSpec<T>,
) -> Result<KellyAllocationResult<T>, AllocationError> {
    TapeScope::rollback_on_err(|| {
        if !s.risk_free_rate.all_lanes_finite()
            || !s.max_kelly_fraction.all_lanes_finite()
            || !s.max_drawdown_limit.all_lanes_finite()
            || !s.drawdown_tail_prob.all_lanes_finite()
            || s.max_kelly_fraction.val() < 0.
            || !(0. < s.max_drawdown_limit.val() && s.max_drawdown_limit.val() < 1.)
            || !(0. < s.drawdown_tail_prob.val() && s.drawdown_tail_prob.val() < 1.)
        {
            return Err(AllocationError::InvalidDimensions);
        }
        let excess: Vec<T> = s
            .expected_returns
            .iter()
            .map(|&m| m - s.risk_free_rate)
            .collect();
        let (w_full, sr2) = full_kelly(&s.covariance, &excess)?;
        let log_floor = (-s.max_drawdown_limit).ln_1p();
        let f_dd = log_floor * 2.0 / (s.drawdown_tail_prob.ln() + log_floor);
        let f_eff = s.max_kelly_fraction.min_val(f_dd).min_val(T::one());
        let weights: Vec<T> = w_full.into_iter().map(|w| w * f_eff).collect();
        let sum_w = weights.iter().copied().fold(T::zero(), |a, b| a + b);
        let cash_weight = T::one() - sum_w;
        let (growth, vol) = fractional_kelly_stats(s.risk_free_rate, sr2, f_eff);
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
    /// Unavailable (`NaN`). The fixed equal-weight portfolio mean and variance are missing.
    pub naive_talmud_bias_loss_pi1: T,
    /// Expected estimation-error variance loss of the sophisticated Markowitz rule $\pi_2$.
    pub markowitz_estimation_variance_loss_pi2: T,
    /// Unavailable without the fixed-weight loss (`NaN`).
    pub optimal_sophisticated_weight_delta: T,
    /// Unavailable without the fixed-weight loss (`NaN`).
    pub combined_expected_out_of_sample_utility: T,
}

/// Tu & Zhou (2011), equations (4)–(10). The scaled Markowitz rule is
/// unbiased. The loss of a fixed 1/N portfolio also depends on its scale
/// and signed mean, which squared Sharpe and mean dispersion do not give.
pub fn evaluate_tu_zhou_markowitz_talmud_combination<T: Real>(
    spec: &TuZhouMarkowitzTalmudCombinationSpec<T>,
) -> TuZhouMarkowitzTalmudCombinationAnalytics<T> {
    let n = positive_input(spec.asset_count_n);
    let t = input(spec.sample_size_t, spec.sample_size_t.val() > n.val() + 4.);
    let gamma = positive_input(spec.risk_aversion_gamma);
    let theta = nonnegative_input(spec.true_tangency_squared_sharpe_theta2);
    let excess = crate::factor_and_shrinkage::inverse_wishart_excess(n, t);
    let pi2 = (excess * theta + (excess + 1.) * (n / t)) / gamma / gamma;
    let unavailable = T::from_f64(f64::NAN);
    TuZhouMarkowitzTalmudCombinationAnalytics {
        naive_talmud_bias_loss_pi1: unavailable,
        markowitz_estimation_variance_loss_pi2: pi2,
        optimal_sophisticated_weight_delta: unavailable,
        combined_expected_out_of_sample_utility: unavailable,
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
    /// Signed unbiased estimator from equation (2.8), which can be negative.
    pub bias_corrected_squared_sharpe: T,
    /// Synthetic response for a positive estimate, otherwise `NaN`.
    pub maxser_synthetic_response_rc: T,
    /// Unavailable (`NaN`). The fitted weights and future return moments are missing.
    pub expected_out_of_sample_sharpe_ratio: T,
    /// Unavailable without out-of-sample performance (`NaN`).
    pub maxser_over_plug_in_sharpe_gain: T,
}

/// Ao, Li & Zheng, equations (2.8)–(2.12). Use the unbiased squared
/// Sharpe estimate for the regression response. Measure target volatility
/// and Sharpe in the same period. A sparsity tuning ratio cannot replace
/// fitting the LASSO to the matrix of observed excess returns.
pub fn evaluate_ao_li_zheng_maxser_sparse_portfolio<T: Real>(
    spec: &AoLiZhengMaxserSparsePortfolioSpec<T>,
) -> AoLiZhengMaxserSparsePortfolioAnalytics<T> {
    let n = positive_input(spec.asset_count_n);
    let t = input(spec.sample_size_t, spec.sample_size_t.val() > n.val() + 2.);
    let theta = nonnegative_input(spec.sample_squared_sharpe_theta_s2);
    let sigma = positive_input(spec.target_volatility_sigma_target);
    let estimate = ((t - n - 2.) * theta - n) / t;
    let response = sigma * ((estimate + 1.) / positive_input(estimate).sqrt());
    AoLiZhengMaxserSparsePortfolioAnalytics {
        bias_corrected_squared_sharpe: estimate,
        maxser_synthetic_response_rc: response,
        expected_out_of_sample_sharpe_ratio: T::from_f64(f64::NAN),
        maxser_over_plug_in_sharpe_gain: T::from_f64(f64::NAN),
    }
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
    /// First whole sample size at which sample MV wins. Infinite if the population ratios tie.
    pub critical_sample_horizon_t_star: T,
    /// Certainty-equivalent advantage of $1/N$ over sample MV ($\text{CE}_{1/N} - \mathbb{E}[\text{CE}_{\text{MV}}]$).
    pub naive_over_sample_ce_advantage: T,
}

// Sample utility and equal-weight advantage, both times 2γ.
// Evaluate the loss as (1−k)θ²+h to retain small losses for long
// estimation windows. DeMiguel et al., Eqs. 25–27.
fn sample_markowitz_comparison<T: Real>(n: T, t: T, theta: T, equal: T) -> (T, T) {
    let a = (n + 1.) / t;
    let b = (n + 2.) / t;
    let c = (n + 4.) / t;
    let one = T::one();
    let denom = (one - a) * (one - b) * (one - c);
    let covariance_loss = a * (one - c) + b * (a + c * (one - a));
    let loss = (theta * covariance_loss + (n / t) * (one - T::from_f64(2.) / t)) / denom;
    let margin = loss - (theta - equal);
    if margin.val().abs() <= 64. * f64::EPSILON * loss.val() && loss.val().is_finite() {
        // A tie must not count as a win. Sum the cross-products before rounding.
        let a = t - n - 1.;
        let b = t - n - 2.;
        let c = t - n - 4.;
        let q = ql_ad::ScaledJetCoeff::from_f64(1.) / a.val() / b.val() / c.val();
        let gap = T::sum_products(&[
            (q, [theta, n + 1., c, t]),
            (q, [theta, n + 2., n + 1., t]),
            (q, [theta, n + 2., n + 4., a]),
            (q, [n, t, t - 2., one]),
            (q, [equal, a, b, c]),
            (-q, [theta, a, b, c]),
        ]) / ((a / a.val()) * (b / b.val()) * (c / c.val()));
        (equal - gap, gap)
    } else {
        (theta - loss, margin)
    }
}

fn critical_window(n: f64, theta: f64, equal: f64) -> f64 {
    if ![n, theta, equal].iter().all(|x| x.is_finite()) || equal > theta {
        return f64::NAN;
    }
    if theta == equal {
        return f64::INFINITY;
    }
    let better = |t| sample_markowitz_comparison(n, t, theta, equal).1 < 0.;
    let mut lo = (n + 4.).floor();
    let mut hi = lo * 2.;
    while !better(hi) {
        lo = hi;
        hi *= 2.;
        if !hi.is_finite() {
            return f64::INFINITY;
        }
    }
    while hi - lo > 1. {
        let mid = (lo + (hi - lo) * 0.5).floor();
        if mid == lo || mid == hi {
            break;
        }
        if better(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

/// DeMiguel, Garlappi & Uppal (2009), Proposition 1, case 3. Estimate
/// both means and covariance from independent normal observations, using
/// divisor T. The comparison scales the equal-weight portfolio optimally
/// against cash. The critical window is a discrete count.
pub fn evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss<T: Real>(
    spec: &DeMiguelGarlappiUppalNaiveDiversificationSpec<T>,
) -> DeMiguelGarlappiUppalNaiveDiversificationAnalytics<T> {
    let n = positive_input(spec.asset_count_n);
    let t = input(
        spec.sample_window_t,
        spec.sample_window_t.val() > n.val() + 4.,
    );
    let theta = nonnegative_input(spec.true_tangency_squared_sharpe_theta_star2);
    let equal = nonnegative_input(spec.naive_equal_weight_squared_sharpe_theta_ew2);
    let gamma = positive_input(spec.investor_risk_aversion_gamma);
    let (sample, advantage) = sample_markowitz_comparison(n, t, theta, equal);
    let scale = T::from_f64(0.5) / gamma;
    DeMiguelGarlappiUppalNaiveDiversificationAnalytics {
        sample_mv_expected_oos_certainty_equivalent: sample * scale,
        naive_1_over_n_certainty_equivalent: equal * scale,
        critical_sample_horizon_t_star: T::from_f64(critical_window(
            n.val(),
            theta.val(),
            equal.val(),
        )),
        naive_over_sample_ce_advantage: advantage * scale,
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
    /// Aggregate volatility retained for compatibility. It cannot determine out-of-sample Sharpe.
    pub portfolio_volatility: S,
}

/// Output report for [`evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrodieDaubechiesDeMolSparseMarkowitzReport<S> {
    /// Long weight after enforcing the unit budget and L1 penalty.
    pub sparse_active_long_weight: S,
    /// Magnitude of the remaining short leg.
    pub sparse_short_exposure: S,
    /// Penalized portfolio gross leverage $\|w^*\|_1 \ge 1$.
    pub regularized_gross_leverage_l1: S,
    /// Unavailable (`NaN`). Future return moments are missing.
    pub stabilized_sparse_sharpe_ratio: S,
}

/// Two standardized assets with correlation matrix C and supplied
/// unpenalized weights u. Minimize (w−u)′C(w−u)/2 + τ‖w‖₁ at unit
/// budget. This is a two-leg projection with the L1 penalty of Brodie
/// et al. (2009). Their full constrained regression needs a return panel.
pub fn evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation<S: Real>(
    cfg: &BrodieDaubechiesDeMolSparseMarkowitzSpec<S>,
) -> BrodieDaubechiesDeMolSparseMarkowitzReport<S> {
    let long = nonnegative_input(cfg.unconstrained_markowitz_weight);
    let short = nonnegative_input(-cfg.unconstrained_short_leg_weight);
    let penalty = nonnegative_input(cfg.l1_sparsity_penalty_tau);
    let rho = input(
        cfg.asset_correlation_rho,
        cfg.asset_correlation_rho.val().abs() < 1.,
    );
    let budget_long = (long + short + 1.) * 0.5;
    let threshold = penalty / (S::one() - rho);
    let (long, short) = if budget_long.val() <= 1. && threshold.val() >= 0. {
        (budget_long, S::zero())
    } else {
        let excess = budget_long - 1. - threshold;
        let short = if excess.val() < 0. { S::zero() } else { excess };
        (short + 1., short)
    };
    BrodieDaubechiesDeMolSparseMarkowitzReport {
        sparse_active_long_weight: long,
        sparse_short_exposure: short,
        regularized_gross_leverage_l1: short * 2. + 1.,
        stabilized_sparse_sharpe_ratio: S::from_f64(f64::NAN),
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
    /// Modified Stein intensity toward 1/N, capped at one.
    pub stein_shrinkage_intensity_kappa: S,
    /// Shrunk dominating minimum-variance portfolio weight $w_{1,\text{FM}}$.
    pub dominating_shrunk_weight: S,
    /// Unavailable (`NaN`). The population relative loss is missing.
    pub out_of_sample_variance_reduction_bps: S,
    /// Unavailable (`NaN`). The population return covariance is missing.
    pub expected_oos_portfolio_volatility: S,
}

/// Frahm & Memmel, equations (7) and (9). The modified shrinkage
/// estimator caps the reference weight at one. Dominance in expectation
/// does not identify a realized gain or an expected volatility.
pub fn evaluate_frahm_memmel_dominating_shrinkage_min_variance<S: Real>(
    cfg: &FrahmMemmelDominatingMinVarSpec<S>,
) -> FrahmMemmelDominatingMinVarReport<S> {
    let gmv = positive_input(cfg.sample_gmv_variance);
    let gap = nonnegative_input(cfg.naive_reference_variance - gmv);
    let n = input(cfg.asset_count_n, cfg.asset_count_n.val() >= 4.);
    let t = input(
        cfg.sample_length_t,
        cfg.sample_length_t.val() > n.val() + 2.,
    );
    let factor = (n - 3.) / (t - n + 2.);
    let kappa = if gap.val() <= (factor.val() * gmv.val()) {
        S::one()
    } else {
        ql_math::scaled_math::mul_ratio(factor, gmv, gap)
    };
    FrahmMemmelDominatingMinVarReport {
        stein_shrinkage_intensity_kappa: kappa,
        dominating_shrunk_weight: (S::one() - kappa) * cfg.sample_gmv_active_weight + kappa / n,
        out_of_sample_variance_reduction_bps: S::from_f64(f64::NAN),
        expected_oos_portfolio_volatility: S::from_f64(f64::NAN),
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

impl<S: Real> ChopraZiembaEstimationSensitivitySpec<S> {
    /// Certainty equivalent of the optimally scaled oracle portfolio in basis points.
    pub fn oracle_certainty_equivalent_bps(&self) -> S {
        let sr = self.oracle_portfolio_sharpe_ratio;
        let gamma = self.investor_risk_aversion_gamma;
        if gamma.val() > 0. && gamma.all_lanes_finite() && sr.all_lanes_finite() {
            ql_math::scaled_math::mul_ratio(sr, sr, gamma) * 5000.
        } else {
            S::from_f64(f64::NAN)
        }
    }
}

/// Output report for [`evaluate_chopra_ziemba_mean_variance_estimation_sensitivity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChopraZiembaEstimationSensitivityReport<S> {
    /// Zero without mean errors, otherwise unavailable (`NaN`).
    pub mean_error_cash_equivalent_loss_bps: S,
    /// Zero without variance or covariance errors, otherwise unavailable (`NaN`).
    pub second_moment_cash_equivalent_loss_bps: S,
    /// Unavailable (`NaN`). The relative cost depends on the investment universe.
    pub mean_to_covariance_importance_ratio: S,
    /// Oracle utility if all error scales vanish, otherwise unavailable (`NaN`).
    pub net_certainty_equivalent_return_bps: S,
}

/// Chopra & Ziemba (1993) measure losses by reoptimizing perturbed
/// portfolios. Scalar error magnitudes do not supply the investment
/// opportunity set or optimizer. The oracle certainty equivalent remains
/// available via [`ChopraZiembaEstimationSensitivitySpec::oracle_certainty_equivalent_bps`].
pub fn evaluate_chopra_ziemba_mean_variance_estimation_sensitivity<S: Real>(
    cfg: &ChopraZiembaEstimationSensitivitySpec<S>,
) -> ChopraZiembaEstimationSensitivityReport<S> {
    let no_error = |x: S| x.val() == 0. && x.all_lanes_finite();
    let means = no_error(cfg.mean_return_error_sigma);
    let covariance = no_error(cfg.variance_error_sigma) && no_error(cfg.covariance_error_sigma);
    let unavailable = S::from_f64(f64::NAN);
    ChopraZiembaEstimationSensitivityReport {
        mean_error_cash_equivalent_loss_bps: if means { S::zero() } else { unavailable },
        second_moment_cash_equivalent_loss_bps: if covariance { S::zero() } else { unavailable },
        mean_to_covariance_importance_ratio: unavailable,
        net_certainty_equivalent_return_bps: if means && covariance {
            cfg.oracle_certainty_equivalent_bps()
        } else {
            unavailable
        },
    }
}
