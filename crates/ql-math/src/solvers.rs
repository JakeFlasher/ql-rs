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

pub fn checked_small_solve<T: Real, const N: usize>(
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
pub fn brent_solve<F: FnMut(f64) -> f64>(
    mut f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !a.is_finite() || !b.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NotBracketed);
    }
    let mut fa = f(a);
    let mut fb = f(b);
    if !fa.is_finite() || !fb.is_finite() || (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(MathError::NotBracketed);
    }
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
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
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        // Form the half-distance after scaling each endpoint.  Computing
        // `c - b` first overflows for a perfectly valid bracket such as
        // `[-1e308, 1e308]`.
        let xm = 0.5 * c - 0.5 * b;
        if xm.abs() <= tol1 || fb == 0.0 {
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
        if !b.is_finite() || !fb.is_finite() {
            return Err(MathError::NotBracketed);
        }
    }
    Err(MathError::MaxIterations)
}
pub fn newton_solve<F: FnMut(f64) -> (f64, f64)>(
    mut f: F,
    mut x: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !x.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NotBracketed);
    }
    for _ in 0..max_iter {
        let (v, d) = f(x);
        if !v.is_finite() || !d.is_finite() {
            return Err(MathError::Singular);
        }
        if d == 0.0 {
            return Err(MathError::Singular);
        }
        if v == 0.0 {
            return Ok(x);
        }
        let step = v / d;
        if !step.is_finite() || step.abs() > f64::MAX * 0.5 {
            return Err(MathError::Singular);
        }
        let n = x - step;
        if !n.is_finite() {
            return Err(MathError::Singular);
        }
        let (v_next, d_next) = f(n);
        if !v_next.is_finite() {
            return Err(MathError::Singular);
        }
        let step_small = step.abs() <= tol * (1.0 + n.abs());
        let roundoff_step =
            v_next.abs() <= v.abs() && step.abs() <= 4.0 * f64::EPSILON * (1.0 + n.abs());
        let next_disp = if d_next.is_finite() && d_next != 0.0 {
            (v_next / d_next).abs()
        } else {
            f64::INFINITY
        };
        let displacement_small = next_disp <= tol.max(4.0 * f64::EPSILON) * (1.0 + n.abs());
        if (step_small || n == x || displacement_small)
            && (v_next == 0.0 || v_next.abs() < v.abs() || roundoff_step || displacement_small)
        {
            return Ok(n);
        }
        if n == x {
            return Err(MathError::Singular);
        }
        x = n;
    }
    Err(MathError::MaxIterations)
}
pub fn halley_solve<F: FnMut(f64) -> (f64, f64, f64)>(
    mut f: F,
    mut x: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !x.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NotBracketed);
    }
    for _ in 0..max_iter {
        let (v, d, dd) = f(x);
        if !v.is_finite() || !d.is_finite() || !dd.is_finite() {
            return Err(MathError::Singular);
        }
        if v == 0.0 {
            return Ok(x);
        }
        // The Halley denominator is homogeneous of degree two in the
        // residual scale.  Normalize all three terms before forming it so a
        // residual multiplied by 1e-200 or 1e200 follows the same path.
        let cross_scale = v.abs().sqrt() * dd.abs().sqrt();
        let scale = d.abs().max(cross_scale);
        if scale == 0.0 || !scale.is_finite() {
            return Err(MathError::Singular);
        }
        let vn = v / scale;
        let dn = d / scale;
        let ddn = dd / scale;
        let den = 2.0 * dn * dn - vn * ddn;
        if !den.is_finite() || den == 0.0 {
            return Err(MathError::Singular);
        }
        let step = 2.0 * vn * dn / den;
        if !step.is_finite() || step.abs() > f64::MAX * 0.5 {
            return Err(MathError::Singular);
        }
        let n = x - step;
        if !n.is_finite() {
            return Err(MathError::Singular);
        }
        let (v_next, d_next, ..) = f(n);
        if !v_next.is_finite() {
            return Err(MathError::Singular);
        }
        let step_small = step.abs() <= tol * (1.0 + n.abs());
        let roundoff_step =
            v_next.abs() <= v.abs() && step.abs() <= 4.0 * f64::EPSILON * (1.0 + n.abs());
        let next_disp = if d_next.is_finite() && d_next != 0.0 {
            (v_next / d_next).abs()
        } else {
            f64::INFINITY
        };
        let displacement_small = next_disp <= tol.max(4.0 * f64::EPSILON) * (1.0 + n.abs());
        if (step_small || n == x || displacement_small)
            && (v_next == 0.0 || v_next.abs() < v.abs() || roundoff_step || displacement_small)
        {
            return Ok(n);
        }
        if n == x {
            return Err(MathError::Singular);
        }
        x = n;
    }
    Err(MathError::MaxIterations)
}
/// Scale-invariant implicit lifting of a simple root.
/// Checks all stored forward lanes; reverse scalars check primal storage only.
pub fn brent_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    crate::solvers_opt_ext::lift_scalar_root_with_stencil(f, Some(a.min(b)), Some(a.max(b)), |fp| {
        brent_solve(fp, a, b, tol, max_iter)
    })
}

/// Lift a simple Brent root using exact root derivatives, without finite differences.
/// `derivatives(root)` returns `(f_x, f_xx)` at a fixed scalar root. Keep `f_x`
/// in `T` so its parameter lanes/graph supply the mixed partials for the Hessian.
/// Brent probes are discarded; errors restore the caller's tape checkpoint.
pub fn brent_solve_ad_analytic<T: Real, F: FnMut(T) -> T, D: FnOnce(f64) -> (T, f64)>(
    mut f: F,
    derivatives: D,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    let saved = ql_ad::TapeScope::try_with_active(|t| (t.len(), t.mark()));
    let result = (|| {
        let root = solve_root_detached(&mut f, saved, |fp| brent_solve(fp, a, b, tol, max_iter))?;
        let (fx, fxx) = derivatives(root);
        lift_scaled_root(root, f, fx, fxx)
    })();
    if let Some((len, mark)) = saved.filter(|_| result.is_err()) {
        ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
    }
    result
}

pub(crate) fn solve_root_detached<T, F, S>(
    f: &mut F,
    saved: Option<(usize, usize)>,
    solve_primal: S,
) -> Result<f64, MathError>
where
    T: Real,
    F: FnMut(T) -> T,
    S: FnOnce(&mut dyn FnMut(f64) -> f64) -> Result<f64, MathError>,
{
    let mut nonfinite = false;
    let root = solve_primal(&mut |x| {
        let y = f(T::from_f64(x));
        if let Some((len, mark)) = saved {
            ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
        }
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
    let scale = fx.val().abs();
    if scale == 0.0 {
        return Err(MathError::Singular);
    }
    // Balance exponents before IFT's slope guard and reciprocal powers. A
    // single 1/scale can overflow for subnormal residual units.
    let first = if scale < 1e-150 {
        1e150
    } else if scale > 1e150 {
        1e-150
    } else {
        1.0
    };
    let second = 1.0 / (scale * first);
    let fx = (fx * first) * second;
    let fxx = (fxx * first) * second;
    if !fxx.is_finite() {
        return Err(MathError::Singular);
    }
    try_ift_lift_1d(root, |x| (f(x) * first) * second, fx, fxx).map_err(|e| match e {
        ql_ad::AdError::SingularJacobian => MathError::Singular,
        ql_ad::AdError::NonFiniteJacobian => MathError::NonFiniteEvaluation,
    })
}

#[inline(always)]
pub(crate) fn probe_detached<T: Real, F: FnMut(T) -> T>(
    f: &mut F,
    x: f64,
    saved: Option<(usize, usize)>,
) -> T {
    let y = f(T::from_f64(x));
    let recorded_on_tape = saved.is_some_and(|(len, mark)| {
        ql_ad::TapeScope::try_with_active(|t| {
            let recorded = t.len() > len;
            t.truncate_to(len, mark);
            recorded
        })
        .unwrap_or(false)
    });
    // Detach truncated nodes, but preserve unrecorded forward lanes/variables.
    if recorded_on_tape {
        T::from_f64(y.val())
    } else {
        y
    }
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
    let mut lambda: f64 = 1e-3;
    for _ in 0..max_iter {
        let (r, j) = residual(&theta);
        if r.ncols() != 1 || j.nrows() != r.nrows() || j.ncols() != theta.nrows() {
            return Err(MathError::Singular);
        }
        let cost = r.norm_squared();
        if !cost.is_finite()
            || r.iter().any(|value| !value.is_finite())
            || j.iter().any(|value| !value.is_finite())
        {
            return Err(MathError::NonFiniteEvaluation);
        }
        if cost < tol * tol {
            return Ok(theta);
        }
        // Retry a rejected step with stronger damping at the same iterate
        // before advancing the Levenberg--Marquardt trust-region update.
        let jt = j.transpose();
        let rhs = -&jt * &r;
        let jtj = &jt * &j;
        let mut accepted = false;
        for _ in 0..32 {
            let mut a = jtj.clone();
            for i in 0..a.nrows() {
                a[(i, i)] += lambda;
            }
            // QR is more robust than an LU solve of the normal equations near
            // rank-deficient calibration Jacobians.  Fall back to SVD when QR
            // detects a singular factorization.
            let d = match a.qr().solve(&rhs) {
                Some(d) => d,
                None => {
                    let mut damped = jtj.clone();
                    for i in 0..damped.nrows() {
                        damped[(i, i)] += lambda;
                    }
                    damped
                        .svd(true, true)
                        .solve(&rhs, 1e-12)
                        .map_err(|_| MathError::Singular)?
                }
            };
            if d.norm() < tol {
                return Ok(theta);
            }
            let trial = &theta + &d;
            let (rt, _) = residual(&trial);
            // A residual callback is allowed to be dynamically assembled;
            // reject a shape change before touching the trust-region state.
            if rt.ncols() != 1 || rt.nrows() != r.nrows() {
                return Err(MathError::Singular);
            }
            let trial_cost = rt.norm_squared();
            if !trial_cost.is_finite() || rt.iter().any(|value| !value.is_finite()) {
                return Err(MathError::NonFiniteEvaluation);
            }
            if trial_cost < cost {
                theta = trial;
                lambda = (lambda * 0.3).max(1e-12);
                accepted = true;
                break;
            }
            lambda = (lambda * 10.0).min(1e16);
        }
        if !accepted && lambda >= 1e16 {
            return Err(MathError::MaxIterations);
        }
    }
    Err(MathError::MaxIterations)
}
