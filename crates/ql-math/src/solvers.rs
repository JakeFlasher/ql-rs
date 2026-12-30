use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, try_ift_lift_1d};
use thiserror::Error;
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum MathError {
    #[error("root is not bracketed")]
    NotBracketed,
    #[error("solver failed to converge")]
    MaxIterations,
    #[error("singular Jacobian")]
    Singular,
    #[error("non-finite solver evaluation")]
    NonFiniteEvaluation,
}

/// Compatibility spelling used by solver-service callers.
pub type SolverError = MathError;

pub(crate) fn root_error(error: ql_ad::AdError) -> MathError {
    match error {
        ql_ad::AdError::SingularJacobian => MathError::Singular,
        ql_ad::AdError::NonFiniteJacobian => MathError::NonFiniteEvaluation,
    }
}

pub fn checked_small_solve<T: Real, const N: usize>(a: [[T; N]; N], b: [T; N]) -> Option<[T; N]> {
    ql_ad::TapeScope::rollback_on_err(|| checked_small_solve_inner(a, b).ok_or(())).ok()
}

fn checked_small_solve_inner<T: Real, const N: usize>(
    mut a: [[T; N]; N],
    mut b: [T; N],
) -> Option<[T; N]> {
    for i in 0..N {
        if a[i]
            .iter()
            .chain(std::iter::once(&b[i]))
            .any(|x| !x.all_lanes_finite())
        {
            return None;
        }
        let scale = a[i].iter().map(|x| x.val().abs()).fold(0.0, f64::max);
        if scale == 0.0 {
            return None;
        }
        for value in &mut a[i] {
            *value = *value / scale;
        }
        b[i] = b[i] / scale;
    }
    let (original, rhs) = (a, b);
    for i in 0..N {
        let p = (i..N).max_by(|&r, &q| a[r][i].val().abs().total_cmp(&a[q][i].val().abs()))?;
        a.swap(i, p);
        b.swap(i, p);
        let pivot = a[i][i];
        if !pivot.all_lanes_finite() || pivot.val() == 0.0 {
            return None;
        }
        for value in &mut a[i][i..] {
            *value /= pivot;
        }
        b[i] /= pivot;
        let row = a[i];
        let target = b[i];
        for r in i + 1..N {
            let factor = a[r][i];
            for (value, &coefficient) in a[r][i..].iter_mut().zip(&row[i..]) {
                *value -= factor * coefficient;
            }
            b[r] -= factor * target;
        }
    }
    let mut x = [T::zero(); N];
    for i in (0..N).rev() {
        let mut value = b[i];
        for (&coefficient, &unknown) in a[i][i + 1..].iter().zip(&x[i + 1..]) {
            value -= coefficient * unknown;
        }
        x[i] = value;
    }
    if x.iter().any(|x| !x.all_lanes_finite()) {
        return None;
    }
    for i in 0..N {
        let mut value = -rhs[i];
        let mut scale = rhs[i].val().abs();
        for (&coefficient, &unknown) in original[i].iter().zip(&x) {
            let term = coefficient * unknown;
            value += term;
            scale += term.val().abs();
        }
        if !value.all_lanes_finite() || value.val().abs() > 1e-12 * scale.max(f64::MIN_POSITIVE) {
            return None;
        }
    }
    Some(x)
}

pub(crate) enum RootBracket {
    Exact(f64),
    OppositeSigns(f64, f64),
}

pub(crate) fn root_tolerance(x: f64, tol: f64) -> f64 {
    2.0 * f64::EPSILON * x.abs() + 0.5 * tol
}

pub(crate) fn checked_bracket(
    mut f: impl FnMut(f64) -> f64,
    a: f64,
    b: f64,
    tol: f64,
) -> Result<RootBracket, MathError> {
    if !a.is_finite() || !b.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NotBracketed);
    }
    let (fa, fb) = (f(a), f(b));
    if !fa.is_finite() || !fb.is_finite() {
        Err(MathError::NotBracketed)
    } else if fa == 0.0 {
        Ok(RootBracket::Exact(a))
    } else if fb == 0.0 {
        Ok(RootBracket::Exact(b))
    } else if fa.is_sign_positive() != fb.is_sign_positive() {
        Ok(RootBracket::OppositeSigns(fa, fb))
    } else {
        Err(MathError::NotBracketed)
    }
}

// Every evaluation of a scalar-only callback is a trial. Keep external
// callback effects, but never retain its intermediate derivative graph.
pub(crate) fn scalar_trials<R>(mut f: impl FnMut(f64) -> R) -> impl FnMut(f64) -> R {
    move |x| ql_ad::TapeScope::probe(|| f(x))
}

/// Brent solve with a fallible pricing callback. Stop at its first error,
/// including at an endpoint, and translate only errors from the solver.
/// As for [`brent_solve`], each scalar probe restores the caller's tape.
pub fn try_brent_solve<E>(
    mut f: impl FnMut(f64) -> Result<f64, E>,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
    solver_error: impl FnOnce(MathError) -> E,
) -> Result<f64, E> {
    let mut failure = None;
    let root = brent_solve(
        |x| {
            if failure.is_some() {
                return f64::NAN;
            }
            f(x).unwrap_or_else(|e| {
                failure = Some(e);
                f64::NAN
            })
        },
        a,
        b,
        tol,
        max_iter,
    );
    match failure {
        Some(e) => Err(e),
        None => root.map_err(solver_error),
    }
}

pub fn brent_solve<F: FnMut(f64) -> f64>(
    f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    let mut f = scalar_trials(f);
    let (mut fa, mut fb) = match checked_bracket(&mut f, a, b, tol)? {
        RootBracket::Exact(x) => return Ok(x),
        RootBracket::OppositeSigns(fa, fb) => (fa, fb),
    };
    let mut c = b;
    let mut fc = fb;
    let mut d = b - a;
    let mut e = d;
    for _ in 0..max_iter {
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = root_tolerance(b, tol);
        // Compute (c - b) / 2 without overflowing or halving subnormals first.
        let xm = c.midpoint(-b);
        if xm.abs() <= tol1 {
            return Ok(b);
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p0, q0) = if a == c {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0)),
                    (q - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p0 > 0.0 { (p0, -q0) } else { (-p0, q0) };
            if 2.0 * p < (3.0 * xm * q - (tol1 * q).abs()).min((e * q).abs()) {
                e = d;
                d = p / q
            } else {
                d = xm;
                e = d
            }
        } else {
            d = xm;
            e = d
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d
        } else {
            b += tol1.copysign(xm)
        }
        if !b.is_finite() {
            return Err(MathError::NotBracketed);
        }
        fb = f(b);
        if !fb.is_finite() {
            return Err(MathError::NotBracketed);
        }
        if fb == 0.0 {
            return Ok(b);
        }
    }
    Err(MathError::MaxIterations)
}

pub fn newton_solve<F: FnMut(f64) -> (f64, f64)>(
    mut f: F,
    x: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    halley_solve(
        |x| {
            let (v, d) = f(x);
            (v, d, 0.)
        },
        x,
        tol,
        max_iter,
    )
}

pub fn halley_solve<F: FnMut(f64) -> (f64, f64, f64)>(
    f: F,
    mut x: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !x.is_finite() || !tol.is_finite() || tol < 0. {
        return Err(MathError::NotBracketed);
    }
    let mut eval = scalar_trials(f);
    let mut initial = 0.;
    let eps = tol.max(4. * f64::EPSILON);
    for iteration in 0..max_iter {
        let (v, d, dd) = eval(x);
        if !v.is_finite() || !d.is_finite() || !dd.is_finite() {
            return Err(MathError::Singular);
        }
        if v == 0. {
            return Ok(x);
        }
        if d == 0. {
            return Err(MathError::Singular);
        }
        if iteration == 0 {
            initial = v.abs();
        }
        let mut step = v / d;
        if dd != 0. {
            // Scale the quadratic terms together. A curvature correction
            // of magnitude >= 1 can reverse the Newton direction.
            let scale = d.abs().max(v.abs().sqrt() * dd.abs().sqrt());
            let first = 2. * (d / scale).powi(2);
            let second = (v / scale) * (dd / scale);
            if second.abs() < first {
                step /= 1. - second / first;
            }
        }
        let next = x - step;
        if !next.is_finite() {
            return Err(MathError::Singular);
        }
        let (value, slope, _) = eval(next);
        if !value.is_finite() {
            return Err(MathError::Singular);
        }
        if value == 0. {
            return Ok(next);
        }
        let window = eps * (1. + next.abs());
        let correction = value / slope;
        if slope.is_finite() && correction.abs() <= window {
            if value.abs() <= eps * initial {
                return Ok(next);
            }
            // A steep transition can make the estimated displacement
            // arbitrarily small far from a root. Verify a local crossing.
            let beyond = next - window.copysign(correction);
            if beyond.is_finite() && beyond != next {
                let other = eval(beyond).0;
                if other.is_finite()
                    && (other == 0. || other.is_sign_positive() != value.is_sign_positive())
                {
                    return Ok(next);
                }
            }
        }
        if next == x {
            return Err(MathError::Singular);
        }
        x = next;
    }
    Err(MathError::MaxIterations)
}

/// Scale-invariant implicit lifting of a simple root.
/// Checks all stored forward lanes; reverse scalars check primal storage only.
/// Derivative probes stay inside distinct bounds. Adjacent floating-point
/// endpoints only allow a secant. Use [`brent_solve_ad_analytic`] for curvature
/// in that case. Equal endpoints denote a supplied root with one-sided probes.
/// On narrow brackets or with nested AD, built-in types seed the root at its converged value.
/// The callback must preserve derivatives of the root and its parameters.
pub fn brent_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    crate::solvers_opt_ext::lift_scalar_root_with_stencil(f, Some((a, b)), |fp| {
        brent_solve(fp, a, b, tol, max_iter)
    })
}

/// Lift a simple Brent root using exact root derivatives, without finite differences.
/// `derivatives(root)` returns `(f_x, f_xx)` at a fixed scalar root. Keep `f_x`
/// in `T` so its parameter lanes/graph supply the mixed partials for the Hessian.
/// Higher orders replay the differentiable residual once per derivative order.
/// Brent probes are discarded and errors restore the caller's tape checkpoint.
pub fn brent_solve_ad_analytic<T: Real, F: FnMut(T) -> T, D: FnOnce(f64) -> (T, f64)>(
    mut f: F,
    derivatives: D,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let root = solve_root_detached(&mut f, |fp| brent_solve(fp, a, b, tol, max_iter))?;
        let (fx, fxx) = derivatives(root);
        lift_scaled_root(root, f, fx, fxx)
    })
}

pub(crate) fn solve_root_detached<T, F, S>(f: &mut F, solve_primal: S) -> Result<f64, MathError>
where
    T: Real,
    F: FnMut(T) -> T,
    S: FnOnce(&mut dyn FnMut(f64) -> f64) -> Result<f64, MathError>,
{
    let mut nonfinite = false;
    let root = solve_primal(&mut |x| {
        let y = f(T::from_f64(x));
        if y.all_lanes_finite() {
            y.val()
        } else {
            nonfinite = true;
            f64::NAN
        }
    });
    if nonfinite {
        Err(MathError::NonFiniteEvaluation)
    } else {
        root
    }
}

pub(crate) fn lift_scaled_root<T: Real, F: FnMut(T) -> T>(
    root: f64,
    mut f: F,
    fx: T,
    fxx: f64,
) -> Result<T, MathError> {
    if !fx.all_lanes_finite() || !fxx.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if T::derivative_order() > 2 {
        return ql_ad::try_ift_lift_1d_iterated(root, fx.val(), f).map_err(root_error);
    }
    let scale = fx.val().abs();
    if scale == 0.0 {
        return Err(MathError::Singular);
    }
    // Normalizing a large curvature by a tiny slope (or conversely)
    // can destroy a representable root Hessian. The direct lift retains
    // separate exponents as long as its slope floor is met.
    let floor = f64::MIN_POSITIVE * root.abs().max(1.);
    let (first, second) = if scale > floor && fxx != 0. && !(fxx / scale).is_normal() {
        (1., 1.)
    } else {
        // A single reciprocal can overflow for subnormal residual units.
        let first = if scale < 1e-150 {
            1e150
        } else if scale > 1e150 {
            1e-150
        } else {
            1.0
        };
        (first, (2. * floor).max(1.) / (scale * first))
    };
    let fx = (fx * first) * second;
    let fxx = (fxx * first) * second;
    if !fxx.is_finite() {
        return Err(MathError::Singular);
    }
    try_ift_lift_1d(root, |x| (f(x) * first) * second, fx, fxx).map_err(root_error)
}

pub fn levenberg_marquardt<F>(
    mut theta: DVector<f64>,
    residual: F,
    tol: f64,
    max_iter: usize,
) -> Result<DVector<f64>, MathError>
where
    F: Fn(&DVector<f64>) -> (DVector<f64>, DMatrix<f64>),
{
    if theta.iter().any(|value| !value.is_finite()) || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NonFiniteEvaluation);
    }
    let evaluate = |x: &DVector<f64>, rows: Option<usize>| {
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MathError::NonFiniteEvaluation);
        }
        let (r, j) = ql_ad::TapeScope::probe(|| residual(x));
        if j.shape() != (r.len(), x.len()) || rows.is_some_and(|m| m != r.len()) {
            return Err(MathError::Singular);
        }
        if r.iter().chain(j.iter()).any(|v| !v.is_finite()) {
            return Err(MathError::NonFiniteEvaluation);
        }
        Ok((r, j))
    };
    let mut lambda: f64 = 1e-3;
    let cos_tol = tol.sqrt().clamp(64.0 * f64::EPSILON, 1e-4);
    let mut rows = None;
    for _ in 0..max_iter {
        let (mut r, mut j) = evaluate(&theta, rows)?;
        rows = Some(r.len());
        // Keep a common residual unit through the trust-region trials.
        // Below the damping floor's square root, or when quartic terms
        // could overflow, normalize the equations before forming JᵀJ.
        let magnitude = r.amax().max(j.amax());
        let unit = if magnitude > 0. && !(1e-6..=2_f64.powi(200)).contains(&magnitude) {
            r.unscale_mut(magnitude);
            j.unscale_mut(magnitude);
            magnitude
        } else {
            1.
        };
        let residual_tol = tol / unit;
        let at_roundoff_root = |rv: &DVector<f64>, th: &DVector<f64>, jac: &DMatrix<f64>| {
            rv.iter().zip(jac.row_iter()).all(|(&v, row)| {
                // Only parameters on which this row depends can account
                // for its rounding error.
                let noise = row
                    .iter()
                    .zip(th.iter())
                    .map(|(&s, &x)| s.abs() * (256. * f64::EPSILON * (1. + x.abs())))
                    .sum::<f64>();
                v.abs() <= residual_tol.max(noise)
            })
        };
        let cost = r.norm_squared();
        if !cost.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if r.amax() == 0. || cost < residual_tol * residual_tol {
            return Ok(theta);
        }
        let m = r.nrows();
        let n = theta.nrows();
        let r_norm = cost.sqrt();
        let j_norm = j.norm();
        if j_norm <= 1e-12 {
            return Err(MathError::Singular);
        }
        // Retry a rejected step with stronger damping at the same iterate
        // before advancing the Levenberg--Marquardt trust-region update.
        let jt = j.transpose();
        let rhs = -&jt * &r;
        let grad_norm = rhs.norm();
        let col_cos_max = (0..n).fold(0.0_f64, |acc, k| {
            let col_norm = j.column(k).norm();
            if col_norm > 0.0 {
                acc.max(rhs[k].abs() / (col_norm * r_norm))
            } else {
                acc
            }
        });
        if m > n
            && (col_cos_max <= 64.0 * f64::EPSILON || (grad_norm <= tol && col_cos_max <= cos_tol))
        {
            return Ok(theta);
        }
        if m <= n && grad_norm == 0.0 {
            return Err(MathError::Singular);
        }
        let jtj = &jt * &j;
        let mut accepted = false;
        let mut first_pred = f64::INFINITY;
        for inner in 0..32 {
            let damped = || {
                let mut a = jtj.clone();
                for i in 0..a.nrows() {
                    a[(i, i)] += lambda;
                }
                a
            };
            // QR is more robust than an LU solve of the normal equations near
            // rank-deficient calibration Jacobians.  Fall back to SVD when QR
            // detects a singular factorization.
            let d = match damped().qr().solve(&rhs) {
                Some(d) => d,
                None => damped()
                    .svd(true, true)
                    .solve(&rhs, 1e-12)
                    .map_err(|_| MathError::Singular)?,
            };
            if inner == 0 {
                let jd = &j * &d;
                first_pred = (2.0 * rhs.dot(&d) - jd.norm_squared()).max(0.0);
            }
            if d.amax() == 0.0 {
                break;
            }
            let trial = &theta + &d;
            let (mut rt, mut trial_j) = evaluate(&trial, rows)?;
            if unit != 1. {
                rt.unscale_mut(unit);
                trial_j.unscale_mut(unit);
            }
            let trial_cost = rt.norm_squared();
            if !trial_cost.is_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            if trial_cost < cost {
                let rel_step = d
                    .iter()
                    .zip(theta.iter())
                    .map(|(step, x)| step.abs() / (1. + x.abs()))
                    .fold(0., f64::max);
                theta = trial;
                lambda = (lambda * 0.3).max(1e-12);
                accepted = true;
                if rt.amax() == 0.
                    || trial_cost < residual_tol * residual_tol
                    || (rel_step <= 16.0 * f64::EPSILON && at_roundoff_root(&rt, &theta, &trial_j))
                    || (m > n && rel_step < tol && col_cos_max <= cos_tol.max(1e-2))
                {
                    return Ok(theta);
                }
                break;
            }
            lambda = (lambda * 10.0).min(1e16);
        }
        if !accepted {
            // Accept only when stalled at floating-point roundoff around a true
            // zero-residual root or at a genuine overdetermined stationary minimum.
            if at_roundoff_root(&r, &theta, &j) {
                return Ok(theta);
            }
            if m > n
                && col_cos_max <= cos_tol.max(1e-2)
                && (first_pred <= (1e-10 * cost).max(tol * tol)
                    || grad_norm <= tol * (1.0 + j_norm * r_norm))
            {
                return Ok(theta);
            }
            if m <= n && grad_norm <= tol {
                return Err(MathError::Singular);
            }
            return Err(MathError::MaxIterations);
        }
    }
    Err(MathError::MaxIterations)
}

/// Interior root or bracketing endpoints for a monotone spread equation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MonotoneBracket {
    Exact { root: f64, lo: f64, hi: f64 },
    Bracket { lo: f64, hi: f64 },
}

impl MonotoneBracket {
    pub fn bounds(self) -> (f64, f64) {
        match self {
            Self::Exact { lo, hi, .. } | Self::Bracket { lo, hi } => (lo, hi),
        }
    }
}

/// Outward-doubling + domain-boundary bisection bracket search from `0.0` in
/// direction `dir` for a monotone residual with non-zero value `at_zero` at `0.0`.
/// `eval(trial)` returns `Ok(Some(val))` inside the domain, `Ok(None)` outside
/// the valid growth/finite domain, or `Err(e)` for fatal errors.
pub fn bracket_monotone_spread<E>(
    at_zero: f64,
    dir: f64,
    eval: impl FnMut(f64) -> Result<Option<f64>, E>,
) -> Result<Option<MonotoneBracket>, E> {
    bracket_from_trial(at_zero, 0.01 * dir, eval)
}

fn bracket_from_trial<E>(
    at_zero: f64,
    mut trial: f64,
    mut eval: impl FnMut(f64) -> Result<Option<f64>, E>,
) -> Result<Option<MonotoneBracket>, E> {
    if !at_zero.is_finite() || at_zero == 0.0 {
        return Ok(None);
    }
    let mut good = 0.0;
    let mut bad = None;
    for _ in 0..1150 {
        if !trial.is_finite() || trial == good || bad == Some(trial) {
            break;
        }
        match eval(trial)? {
            Some(0.0) => {
                return Ok(Some(MonotoneBracket::Exact {
                    root: trial,
                    lo: good.min(trial),
                    hi: good.max(trial),
                }));
            }
            Some(v) if !v.is_finite() => bad = Some(trial),
            Some(v) if v.is_sign_positive() != at_zero.is_sign_positive() => {
                return Ok(Some(MonotoneBracket::Bracket {
                    lo: good.min(trial),
                    hi: good.max(trial),
                }));
            }
            Some(_) => good = trial,
            None => bad = Some(trial),
        }
        trial = bad.map_or_else(
            || (2.0 * trial).clamp(f64::MIN, f64::MAX),
            |stop| good + 0.5 * (stop - good),
        );
    }
    Ok(None)
}

/// Bracket a monotone spread root with `bracket_monotone_spread` and refine with Brent.
/// Solve from an admissible zero spread in the indicated direction;
/// undefined trial cash outside the admissible domain is returned as None.
pub fn solve_monotone_spread_brent<E>(
    at_zero: f64,
    dir: f64,
    max_iter: usize,
    no_root: E,
    eval: impl FnMut(f64) -> Result<Option<f64>, E>,
) -> Result<f64, E> {
    solve_monotone_spread_with_bracket(at_zero, 0.01 * dir, max_iter, no_root, eval)
        .map(|(root, _)| root)
}

/// Solve a spread equation starting at zero with a signed first trial.
/// Returns the root and the bracketing interval for any subsequent refinement.
/// As in [`bracket_monotone_spread`], `Ok(None)` denotes an inadmissible trial.
pub fn solve_monotone_spread_with_bracket<E>(
    at_zero: f64,
    first_trial: f64,
    max_iter: usize,
    no_root: E,
    mut eval: impl FnMut(f64) -> Result<Option<f64>, E>,
) -> Result<(f64, (f64, f64)), E> {
    if at_zero == 0.0 {
        return Ok((0.0, (0.0, 0.0)));
    }
    let Some(bracket) = bracket_from_trial(at_zero, first_trial, &mut eval)? else {
        return Err(no_root);
    };
    let root = match bracket {
        MonotoneBracket::Exact { root, .. } => root,
        MonotoneBracket::Bracket { lo, hi } => try_brent_solve(
            |s| Ok(eval(s)?.unwrap_or(f64::NAN)),
            lo,
            hi,
            0.,
            max_iter,
            |_| no_root,
        )?,
    };
    Ok((root, bracket.bounds()))
}
