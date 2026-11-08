use nalgebra::{DMatrix, DVector};
use ql_ad::{Real, ift_lift_1d};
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
        let xm = 0.5 * (c - b);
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
        if v.abs() < tol {
            return Ok(x);
        };
        if d.abs() < f64::EPSILON {
            return Err(MathError::Singular);
        };
        let n = x - v / d;
        if !n.is_finite() {
            return Err(MathError::Singular);
        }
        if (n - x).abs() < tol {
            let (v_next, _) = f(n);
            if !v_next.is_finite() {
                return Err(MathError::Singular);
            }
            if v_next.abs() <= tol.max(1e-12) || v_next.abs() < v.abs() {
                return Ok(n);
            }
        };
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
        if v.abs() < tol {
            return Ok(x);
        }
        let den = 2.0 * d * d - v * dd;
        if !den.is_finite() || den.abs() < f64::EPSILON {
            return Err(MathError::Singular);
        };
        let n = x - 2.0 * v * d / den;
        if !n.is_finite() {
            return Err(MathError::Singular);
        }
        if (n - x).abs() < tol {
            let (v_next, ..) = f(n);
            if !v_next.is_finite() {
                return Err(MathError::Singular);
            }
            if v_next.abs() <= tol.max(1e-12) || v_next.abs() < v.abs() {
                return Ok(n);
            }
        }
        x = n;
    }
    Err(MathError::MaxIterations)
}
pub fn brent_solve_ad<T: Real, F: FnMut(T) -> T>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    let saved = ql_ad::TapeScope::try_with_active(|t| (t.len(), t.mark()));
    let root = brent_solve(
        |x| {
            let y = f(T::from_f64(x)).val();
            if let Some((len, mark)) = saved {
                ql_ad::TapeScope::try_with_active(|t| {
                    t.ops.truncate(len);
                    t.mark = mark;
                });
            }
            y
        },
        a,
        b,
        tol,
        max_iter,
    )?;
    let h_nom = (1e-5_f64).max(root.abs() * 1e-5);
    let lo = a.min(b);
    let hi = a.max(b);
    let centered = |f: &mut F, step: f64| {
        let fp_ad = f(T::from_f64(root + step));
        let f0_ad = f(T::from_f64(root));
        let fm_ad = f(T::from_f64(root - step));
        (
            (fp_ad - fm_ad) / (2.0 * step),
            (fp_ad.val() - 2.0 * f0_ad.val() + fm_ad.val()) / (step * step),
        )
    };
    let (fx, fxx) = if root - h_nom >= lo && root + h_nom <= hi {
        centered(&mut f, h_nom)
    } else {
        let span = hi - lo;
        if span > 0.0 {
            let h = h_nom.min(0.25 * span);
            if root - h >= lo && root + h <= hi {
                centered(&mut f, h)
            } else if root - lo < h {
                // Near the lower boundary, a relative step avoids a large
                // one-sided truncation error for square-root/log domains.
                let h = if root > lo {
                    h.min(0.01 * (root - lo))
                } else {
                    h
                };
                let f0_ad = f(T::from_f64(root));
                let f1_ad = f(T::from_f64(root + h));
                let f2_ad = f(T::from_f64(root + 2.0 * h));
                (
                    (-T::from_f64(3.0) * f0_ad + T::from_f64(4.0) * f1_ad - f2_ad) / (2.0 * h),
                    (f0_ad.val() - 2.0 * f1_ad.val() + f2_ad.val()) / (h * h),
                )
            } else {
                // Apply the same boundary-relative refinement at the upper
                // edge for the backward stencil.
                let h = if root < hi {
                    h.min(0.01 * (hi - root))
                } else {
                    h
                };
                let f0_ad = f(T::from_f64(root - 2.0 * h));
                let f1_ad = f(T::from_f64(root - h));
                let f2_ad = f(T::from_f64(root));
                (
                    (f2_ad - T::from_f64(4.0) * f1_ad + T::from_f64(3.0) * f0_ad) / (2.0 * h),
                    (f0_ad.val() - 2.0 * f1_ad.val() + f2_ad.val()) / (h * h),
                )
            }
        } else {
            centered(&mut f, h_nom)
        }
    };
    if !fx.val().is_finite() || fx.val().abs() < f64::EPSILON || !fxx.is_finite() {
        return Err(MathError::Singular);
    }
    Ok(ift_lift_1d(root, f, fx, fxx))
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
    if theta.iter().any(|value| !value.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let mut lambda: f64 = 1e-3;
    for _ in 0..max_iter {
        let (r, j) = residual(&theta);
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
        // A rejected step must be retried with stronger damping.  The old
        // implementation increased lambda based on the *previous* iterate,
        // then silently discarded a rejected step, which is not a
        // Levenberg--Marquardt trust-region update and can stall calibration.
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
