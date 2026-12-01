//! Extended 1D root-finders with `try_ift_lift_1d` AD wrappers and unconstrained /
//! box-constrained gradient & global metaheuristic optimizers matching QuantLib
//! `ql/math/solvers1d` and `ql/math/optimization`.

use crate::philox::PhiloxRng;
use crate::solvers::MathError;
use ql_ad::{Real, try_ift_lift_1d};
use std::fmt;

// ============================================================================
// 1. 1D Bracketed & Derivative Root-Finders + IFT AD Lifts
// ============================================================================

/// Bracketed bisection 1D solver matching `QuantLib::Bisection`.
pub fn bisection_solve<F: FnMut(f64) -> f64>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !a.is_finite() || !b.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NotBracketed);
    }
    let fa = f(a);
    let fb = f(b);
    if !fa.is_finite() || !fb.is_finite() || (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(MathError::NotBracketed);
    }
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    let (mut root, mut hi) = if fa < 0.0 { (a, b) } else { (b, a) };
    for _ in 0..max_iter {
        let half_dx = 0.5 * hi - 0.5 * root;
        let x_mid = root + half_dx;
        if !x_mid.is_finite() {
            return Err(MathError::NotBracketed);
        }
        let f_mid = f(x_mid);
        if !f_mid.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if f_mid <= 0.0 {
            root = x_mid;
        } else {
            hi = x_mid;
        }
        let tol1 = 2.0 * f64::EPSILON * x_mid.abs() + 0.5 * tol;
        if half_dx.abs() <= tol1 || f_mid == 0.0 {
            return Ok(if f_mid == 0.0 { x_mid } else { root });
        }
    }
    Err(MathError::MaxIterations)
}

/// Bracketed false-position (regula falsi) 1D solver matching `QuantLib::FalsePosition`
/// with Illinois anti-stagnation scaling when one endpoint stays fixed repeatedly.
pub fn false_position_solve<F: FnMut(f64) -> f64>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !a.is_finite() || !b.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NotBracketed);
    }
    let fa = f(a);
    let fb = f(b);
    if !fa.is_finite() || !fb.is_finite() || (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(MathError::NotBracketed);
    }
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }

    let (mut xl, mut fl, mut xh, mut fh) = if fa < 0.0 {
        (a, fa, b, fb)
    } else {
        (b, fb, a, fa)
    };
    let mut same_side: i32 = 0;

    for _ in 0..max_iter {
        let denom = fl - fh;
        if denom == 0.0 || !denom.is_finite() {
            return Err(MathError::Singular);
        }
        let weight = fl / denom;
        let root = xl + (xh - xl) * weight;
        if !root.is_finite() {
            return Err(MathError::NotBracketed);
        }
        let f_root = f(root);
        if !f_root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        let del = if f_root < 0.0 {
            let d = xl - root;
            xl = root;
            fl = f_root;
            if same_side < 0 {
                fh *= 0.5;
            }
            same_side = same_side.min(0) - 1;
            d
        } else {
            let d = xh - root;
            xh = root;
            fh = f_root;
            if same_side > 0 {
                fl *= 0.5;
            }
            same_side = same_side.max(0) + 1;
            d
        };
        let tol1 = 2.0 * f64::EPSILON * root.abs() + 0.5 * tol;
        if del.abs() <= tol1 || (xh - xl).abs() <= 2.0 * tol1 || f_root == 0.0 {
            return Ok(root);
        }
    }
    Err(MathError::MaxIterations)
}

/// Two-point secant 1D solver matching `QuantLib::Secant`.
pub fn secant_solve<F: FnMut(f64) -> f64>(
    mut f: F,
    x0: f64,
    x1: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !x0.is_finite() || !x1.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NotBracketed);
    }
    let f0 = f(x0);
    let f1 = f(x1);
    if !f0.is_finite() || !f1.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if f0 == 0.0 {
        return Ok(x0);
    }
    if f1 == 0.0 {
        return Ok(x1);
    }
    if x0 == x1 {
        return Err(MathError::Singular);
    }

    let (mut root, mut f_root, mut xl, mut fl) = if f0.abs() < f1.abs() {
        (x0, f0, x1, f1)
    } else {
        (x1, f1, x0, f0)
    };

    for _ in 0..max_iter {
        let denom = f_root - fl;
        if denom == 0.0 || !denom.is_finite() {
            return Err(MathError::Singular);
        }
        let dx = (xl - root) * (f_root / denom);
        if !dx.is_finite() {
            return Err(MathError::Singular);
        }
        xl = root;
        fl = f_root;
        root += dx;
        if !root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        f_root = f(root);
        if !f_root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        let tol1 = 2.0 * f64::EPSILON * root.abs() + 0.5 * tol;
        if dx.abs() <= tol1 || f_root == 0.0 {
            return Ok(root);
        }
    }
    Err(MathError::MaxIterations)
}

/// Ridders' exponential false-position 1D solver matching `QuantLib::Ridder`.
pub fn ridder_solve<F: FnMut(f64) -> f64>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !a.is_finite() || !b.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NotBracketed);
    }
    let fa = f(a);
    let fb = f(b);
    if !fa.is_finite() || !fb.is_finite() || (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(MathError::NotBracketed);
    }
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }

    let (mut x_min, mut fx_min, mut x_max, mut fx_max) = if a <= b {
        (a, fa, b, fb)
    } else {
        (b, fb, a, fa)
    };
    let mut root = f64::NEG_INFINITY;

    for _ in 0..max_iter {
        let x_mid = 0.5 * x_min + 0.5 * x_max;
        let fx_mid = f(x_mid);
        if !fx_mid.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if fx_mid == 0.0 {
            return Ok(x_mid);
        }
        let scale = fx_mid.abs().max(fx_min.abs()).max(fx_max.abs());
        let fm_s = fx_mid / scale;
        let fl_s = fx_min / scale;
        let fh_s = fx_max / scale;
        let s = (fm_s * fm_s - fl_s * fh_s).sqrt();
        if s == 0.0 || !s.is_finite() {
            return if root.is_finite() {
                Ok(root)
            } else {
                Ok(x_mid)
            };
        }
        let sign = if fx_min >= fx_max { 1.0 } else { -1.0 };
        let next_root = x_mid + (x_mid - x_min) * (sign * fm_s / s);
        if !next_root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        let tol1 = 2.0 * f64::EPSILON * next_root.abs() + 0.5 * tol;
        if (next_root - root).abs() <= tol1 {
            return Ok(next_root);
        }
        root = next_root;
        let f_root = f(root);
        if !f_root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if f_root == 0.0 {
            return Ok(root);
        }

        if (fx_mid > 0.0) != (f_root > 0.0) {
            if x_mid <= root {
                x_min = x_mid;
                fx_min = fx_mid;
                x_max = root;
                fx_max = f_root;
            } else {
                x_min = root;
                fx_min = f_root;
                x_max = x_mid;
                fx_max = fx_mid;
            }
        } else if (fx_min > 0.0) != (f_root > 0.0) {
            x_max = root;
            fx_max = f_root;
        } else {
            x_min = root;
            fx_min = f_root;
        }

        if (0.5 * x_max - 0.5 * x_min).abs() <= 0.5 * tol1 {
            return Ok(root);
        }
    }
    Err(MathError::MaxIterations)
}

/// Safeguarded bracketed Newton–Raphson 1D solver with explicit initial guess in `[a, b]`,
/// matching `QuantLib::NewtonSafe`.
pub fn newton_safe_solve_with_guess<F: FnMut(f64) -> (f64, f64)>(
    mut f: F,
    a: f64,
    b: f64,
    guess: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    if !a.is_finite() || !b.is_finite() || !guess.is_finite() || !tol.is_finite() || tol < 0.0 {
        return Err(MathError::NotBracketed);
    }
    let lo = a.min(b);
    let hi = a.max(b);
    if guess < lo || guess > hi {
        return Err(MathError::NotBracketed);
    }
    let (fa, dfa) = f(lo);
    let (fb, dfb) = f(hi);
    if !fa.is_finite() || !fb.is_finite() || !dfa.is_finite() || !dfb.is_finite() {
        return Err(MathError::NotBracketed);
    }
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return Err(MathError::NotBracketed);
    }
    if fa == 0.0 {
        return Ok(lo);
    }
    if fb == 0.0 {
        return Ok(hi);
    }

    let (mut xl, mut xh) = if fa < 0.0 { (lo, hi) } else { (hi, lo) };
    let mut root = guess;
    let mut dx_old = (hi - lo).abs();
    let mut dx = dx_old;
    let (mut f_root, mut df_root) = f(root);
    if !f_root.is_finite() || !df_root.is_finite() {
        return Err(MathError::NonFiniteEvaluation);
    }
    if f_root == 0.0 {
        return Ok(root);
    }

    for _ in 0..max_iter {
        let out_of_bracket = df_root == 0.0
            || (((root - xh) * df_root - f_root) * ((root - xl) * df_root - f_root) > 0.0);
        let too_slow = (2.0 * f_root).abs() > (dx_old * df_root).abs();
        if out_of_bracket || too_slow {
            dx_old = dx;
            dx = 0.5 * xh - 0.5 * xl;
            root = xl + dx;
        } else {
            dx_old = dx;
            dx = f_root / df_root;
            root -= dx;
        }
        let tol1 = 2.0 * f64::EPSILON * root.abs() + 0.5 * tol;
        if dx.abs() <= tol1 {
            return Ok(root);
        }
        (f_root, df_root) = f(root);
        if !f_root.is_finite() || !df_root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if f_root == 0.0 {
            return Ok(root);
        }
        if f_root < 0.0 {
            xl = root;
        } else {
            xh = root;
        }
    }
    Err(MathError::MaxIterations)
}

/// Safeguarded bracketed Newton–Raphson 1D solver starting at the bracket midpoint
/// (`QuantLib::NewtonSafe`).
pub fn newton_safe_solve<F: FnMut(f64) -> (f64, f64)>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    let mid = 0.5 * a + 0.5 * b;
    newton_safe_solve_with_guess(f, a, b, mid, tol, max_iter)
}

// Shared detached-probe and scale-invariant IFT lift helpers for AD 1D solvers.
#[inline(always)]
fn probe_detached_ext<T: Real, F: FnMut(T) -> T>(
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
    if recorded_on_tape {
        T::from_f64(y.val())
    } else {
        y
    }
}

fn lift_scaled_root_ext<T: Real, F: FnMut(T) -> T>(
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
    let first = if scale < 1e-150 {
        1e150
    } else if scale > 1e150 {
        1e-150
    } else {
        1.0
    };
    let second = 1.0 / (scale * first);
    let fx_scaled = (fx * first) * second;
    let fxx_scaled = (fxx * first) * second;
    if !fxx_scaled.is_finite() {
        return Err(MathError::Singular);
    }
    try_ift_lift_1d(root, |x| (f(x) * first) * second, fx_scaled, fxx_scaled).map_err(|e| match e {
        ql_ad::AdError::SingularJacobian => MathError::Singular,
        ql_ad::AdError::NonFiniteJacobian => MathError::NonFiniteEvaluation,
    })
}

fn lift_scalar_root_with_stencil<T, F, S>(
    mut f: F,
    bound_lo: Option<f64>,
    bound_hi: Option<f64>,
    solve_primal: S,
) -> Result<T, MathError>
where
    T: Real,
    F: FnMut(T) -> T,
    S: FnOnce(&mut dyn FnMut(f64) -> f64) -> Result<f64, MathError>,
{
    let saved = ql_ad::TapeScope::try_with_active(|t| (t.len(), t.mark()));
    let result = (|| {
        let mut nonfinite = false;
        let root_res = solve_primal(&mut |x| {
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
        let root = if nonfinite {
            return Err(MathError::NonFiniteEvaluation);
        } else {
            root_res?
        };

        let derivatives =
            |f: &mut F, h_nom: f64, detach_tape: bool| -> Result<(T, f64), MathError> {
                let mut h = h_nom;
                if let (Some(lo), Some(hi)) = (bound_lo, bound_hi) {
                    let span = hi - lo;
                    if span > 0.0 {
                        h = h.min(0.25 * span);
                    }
                    if root > lo && root < hi {
                        h = h.min(0.01 * (root - lo).min(hi - root));
                    }
                }
                let mut points = match (bound_lo, bound_hi) {
                    (Some(lo), _) if root == lo => (root, root + h, root + 2.0 * h),
                    (_, Some(hi)) if root == hi => (root - 2.0 * h, root - h, root),
                    _ => (root - h, root, root + h),
                };
                if points.0 == points.1 || points.1 == points.2 {
                    points = match (bound_lo, bound_hi) {
                        (Some(lo), _) if root == lo => {
                            let x1 = root.next_up();
                            (root, x1, x1.next_up())
                        }
                        (_, Some(hi)) if root == hi => {
                            let x1 = root.next_down();
                            (x1.next_down(), x1, root)
                        }
                        _ => (root.next_down(), root, root.next_up()),
                    };
                }
                let (x0, x1, x2) = points;
                if x0 == x1 || x1 == x2 || !x0.is_finite() || !x1.is_finite() || !x2.is_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                let checkpoint = saved.filter(|_| detach_tape);
                let f0 = probe_detached_ext(f, x0, checkpoint);
                let f1 = probe_detached_ext(f, x1, checkpoint);
                let f2 = probe_detached_ext(f, x2, checkpoint);
                if !f0.all_lanes_finite() || !f1.all_lanes_finite() || !f2.all_lanes_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                let left = (f1 - f0) / (x1 - x0);
                let right = (f2 - f1) / (x2 - x1);
                let curvature = (right - left) / (x2 - x0);
                let slope = left + curvature * (2.0 * root - x0 - x1);
                let curvature2 = curvature * 2.0;
                if !slope.all_lanes_finite() || !curvature2.all_lanes_finite() {
                    return Err(MathError::NonFiniteEvaluation);
                }
                Ok((slope, curvature2.val()))
            };

        let h = 1e-7 * (1.0 + root.abs());
        let (fx_detached, _) = derivatives(&mut f, h, true)?;
        let (fx_half, _) = derivatives(&mut f, 0.5 * h, true)?;
        let scale = fx_detached.val().abs();
        if !fx_detached.val().is_finite()
            || scale == 0.0
            || !fx_half.val().is_finite()
            || (fx_half.val() - fx_detached.val()).abs() > 0.25 * scale.max(fx_half.val().abs())
        {
            return Err(MathError::Singular);
        }
        let (_, fxx) = derivatives(&mut f, 1e-4 * (1.0 + root.abs()), true)?;
        if !fxx.is_finite() {
            return Err(MathError::Singular);
        }
        let fx = if saved.is_some() {
            derivatives(&mut f, h, false)?.0
        } else {
            fx_detached
        };
        lift_scaled_root_ext(root, f, fx, fxx)
    })();
    if let Some((len, mark)) = saved.filter(|_| result.is_err()) {
        ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
    }
    result
}

/// Checked AD-lifted bisection solver via [`try_ift_lift_1d`].
pub fn try_bisection_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    let lo = a.min(b);
    let hi = a.max(b);
    lift_scalar_root_with_stencil(f, Some(lo), Some(hi), |fp| {
        bisection_solve(fp, a, b, tol, max_iter)
    })
}

/// Checked AD-lifted false-position solver via [`try_ift_lift_1d`].
pub fn try_false_position_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    let lo = a.min(b);
    let hi = a.max(b);
    lift_scalar_root_with_stencil(f, Some(lo), Some(hi), |fp| {
        false_position_solve(fp, a, b, tol, max_iter)
    })
}

/// Checked AD-lifted secant solver via [`try_ift_lift_1d`].
pub fn try_secant_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    x0: f64,
    x1: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    lift_scalar_root_with_stencil(f, None, None, |fp| secant_solve(fp, x0, x1, tol, max_iter))
}

/// Checked AD-lifted Ridders' solver via [`try_ift_lift_1d`].
pub fn try_ridder_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    let lo = a.min(b);
    let hi = a.max(b);
    lift_scalar_root_with_stencil(f, Some(lo), Some(hi), |fp| {
        ridder_solve(fp, a, b, tol, max_iter)
    })
}

/// Checked AD-lifted safeguarded Newton–Raphson solver via [`try_ift_lift_1d`],
/// using the exact analytical slope $f_x(x^*, \theta)$ returned by `f` for mixed partials.
pub fn try_newton_safe_solve_ad<T: Real, F: FnMut(T) -> (T, T)>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    let saved = ql_ad::TapeScope::try_with_active(|t| (t.len(), t.mark()));
    let result = (|| {
        let mut nonfinite = false;
        let root_res = newton_safe_solve(
            |x| {
                let (v, dv) = f(T::from_f64(x));
                if let Some((len, mark)) = saved {
                    ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
                }
                if v.all_lanes_finite() && dv.all_lanes_finite() {
                    (v.val(), dv.val())
                } else {
                    nonfinite = true;
                    (f64::NAN, f64::NAN)
                }
            },
            a,
            b,
            tol,
            max_iter,
        );
        let root = if nonfinite {
            return Err(MathError::NonFiniteEvaluation);
        } else {
            root_res?
        };

        let lo = a.min(b);
        let hi = a.max(b);
        let mut h = 1e-6 * (1.0 + root.abs());
        if hi > lo {
            h = h.min(0.25 * (hi - lo));
            if root > lo && root < hi {
                h = h.min(0.05 * (root - lo).min(hi - root));
            }
        }
        let (x_minus, x_plus) = if root == lo {
            (root, (root + h).max(root.next_up()))
        } else if root == hi {
            ((root - h).min(root.next_down()), root)
        } else {
            let xm = root - h;
            let xp = root + h;
            if xm == xp {
                (root.next_down(), root.next_up())
            } else {
                (xm, xp)
            }
        };
        if x_minus == x_plus || !x_minus.is_finite() || !x_plus.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        let df_m = {
            let (_, dv) = f(T::from_f64(x_minus));
            if let Some((len, mark)) = saved {
                ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
            }
            if !dv.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            dv.val()
        };
        let df_p = {
            let (_, dv) = f(T::from_f64(x_plus));
            if let Some((len, mark)) = saved {
                ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
            }
            if !dv.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            dv.val()
        };
        let fxx = (df_p - df_m) / (x_plus - x_minus);
        // Evaluate f_x in T once (recording on reverse tape if active) for exact mixed Hessians.
        let (_, fx) = f(T::from_f64(root));
        if !fx.all_lanes_finite() || !fxx.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        lift_scaled_root_ext(root, |x| f(x).0, fx, fxx)
    })();
    if let Some((len, mark)) = saved.filter(|_| result.is_err()) {
        ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
    }
    result
}

// ============================================================================
// 2. Unconstrained & Box-Constrained Gradient & Global Optimizers
// ============================================================================

/// Error returned by optimizers in [`crate::solvers_opt_ext`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptimizationError {
    InvalidConfig(&'static str),
    DimensionMismatch { expected: usize, actual: usize },
    InvalidBounds { index: usize },
    NonFiniteEvaluation,
    LineSearchFailed,
    MaxIterations,
}

impl fmt::Display for OptimizationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid optimizer configuration: {msg}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(
                    f,
                    "optimizer dimension mismatch: expected {expected}, got {actual}"
                )
            }
            Self::InvalidBounds { index } => write!(f, "invalid optimizer bounds at index {index}"),
            Self::NonFiniteEvaluation => write!(f, "non-finite objective or gradient evaluation"),
            Self::LineSearchFailed => write!(f, "optimizer line search failed"),
            Self::MaxIterations => write!(f, "optimizer exceeded maximum iterations"),
        }
    }
}

impl std::error::Error for OptimizationError {}

/// Solution report returned by gradient-free, gradient-based, and global optimizers.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerResult {
    pub solution: Vec<f64>,
    pub objective: f64,
    pub iterations: usize,
    pub evaluations: usize,
    pub converged: bool,
}

fn validate_optional_bounds(
    n: usize,
    lower: &[f64],
    upper: &[f64],
    require_finite: bool,
) -> Result<(Vec<f64>, Vec<f64>), OptimizationError> {
    let lo = if lower.is_empty() {
        if require_finite {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: 0,
            });
        }
        vec![f64::NEG_INFINITY; n]
    } else if lower.len() != n {
        return Err(OptimizationError::DimensionMismatch {
            expected: n,
            actual: lower.len(),
        });
    } else {
        lower.to_vec()
    };
    let hi = if upper.is_empty() {
        if require_finite {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: 0,
            });
        }
        vec![f64::INFINITY; n]
    } else if upper.len() != n {
        return Err(OptimizationError::DimensionMismatch {
            expected: n,
            actual: upper.len(),
        });
    } else {
        upper.to_vec()
    };
    for i in 0..n {
        if lo[i].is_nan()
            || hi[i].is_nan()
            || lo[i] > hi[i]
            || lo[i] == f64::INFINITY
            || hi[i] == f64::NEG_INFINITY
            || (require_finite && (!lo[i].is_finite() || !hi[i].is_finite()))
        {
            return Err(OptimizationError::InvalidBounds { index: i });
        }
    }
    Ok((lo, hi))
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[inline]
fn norm2_slice(a: &[f64]) -> f64 {
    dot_slice(a, a).sqrt()
}

#[inline]
fn in_box(x: &[f64], lo: &[f64], hi: &[f64]) -> bool {
    x.iter()
        .enumerate()
        .all(|(i, &xi)| xi.is_finite() && xi >= lo[i] && xi <= hi[i])
}

#[inline]
fn clamp_vec(x: &[f64], lo: &[f64], hi: &[f64]) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, &xi)| xi.clamp(lo[i], hi[i]))
        .collect()
}

fn compute_simplex_size(vertices: &[Vec<f64>]) -> f64 {
    let m = vertices.len();
    let n = vertices[0].len();
    let mut center = vec![0.0; n];
    for v in vertices {
        for (c, &vi) in center.iter_mut().zip(v) {
            *c += vi;
        }
    }
    let inv_m = 1.0 / m as f64;
    for c in &mut center {
        *c *= inv_m;
    }
    let mut acc = 0.0;
    for v in vertices {
        let mut sq = 0.0;
        for j in 0..n {
            let d = v[j] - center[j];
            sq += d * d;
        }
        acc += sq.sqrt();
    }
    acc * inv_m
}

/// Configuration for [`minimize_nelder_mead`] (`QuantLib::Simplex`).
#[derive(Clone, Debug, PartialEq)]
pub struct NelderMeadConfig {
    pub step_size: f64,
    pub x_tol: f64,
    pub f_tol: f64,
    pub max_iterations: usize,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl Default for NelderMeadConfig {
    fn default() -> Self {
        Self {
            step_size: 0.1,
            x_tol: 1e-8,
            f_tol: 1e-12,
            max_iterations: 5_000,
            lower: Vec::new(),
            upper: Vec::new(),
        }
    }
}

/// Nelder–Mead downhill simplex optimizer (`QuantLib::Simplex`) with optional box bounds.
pub fn minimize_nelder_mead<F: FnMut(&[f64]) -> f64>(
    start: &[f64],
    config: &NelderMeadConfig,
    mut objective: F,
) -> Result<OptimizerResult, OptimizationError> {
    let n = start.len();
    if n == 0 {
        return Err(OptimizationError::InvalidConfig(
            "dimension must be positive",
        ));
    }
    if start.iter().any(|v| !v.is_finite()) {
        return Err(OptimizationError::NonFiniteEvaluation);
    }
    if !config.step_size.is_finite()
        || config.step_size <= 0.0
        || !config.x_tol.is_finite()
        || config.x_tol <= 0.0
        || !config.f_tol.is_finite()
        || config.f_tol <= 0.0
        || config.max_iterations == 0
    {
        return Err(OptimizationError::InvalidConfig(
            "step_size, tolerances, and max_iterations must be positive",
        ));
    }
    let (lo, hi) = validate_optional_bounds(n, &config.lower, &config.upper, false)?;
    let x0 = clamp_vec(start, &lo, &hi);

    let mut evals = 0_usize;
    let mut eval_checked = |x: &[f64]| -> Result<f64, OptimizationError> {
        evals += 1;
        let v = objective(x);
        if !v.is_finite() {
            Err(OptimizationError::NonFiniteEvaluation)
        } else {
            Ok(v)
        }
    };

    let mut vertices = vec![x0.clone(); n + 1];
    for i in 0..n {
        let mut step = config.step_size * x0[i].abs().max(1.0);
        if x0[i] + step > hi[i] {
            step = -step;
        }
        let candidate = (x0[i] + step).clamp(lo[i], hi[i]);
        vertices[i + 1][i] = if candidate != x0[i] {
            candidate
        } else {
            (x0[i] - step).clamp(lo[i], hi[i])
        };
    }

    let mut values = Vec::with_capacity(n + 1);
    for v in &vertices {
        values.push(eval_checked(v)?);
    }

    let extrapolate = |vertices: &mut [Vec<f64>],
                       values: &mut [f64],
                       sum: &mut [f64],
                       i_highest: usize,
                       factor_in: f64,
                       eval_fn: &mut dyn FnMut(&[f64]) -> Result<f64, OptimizationError>|
     -> Result<(f64, f64), OptimizationError> {
        let mut factor = factor_in;
        let mut p_try = vec![0.0; n];
        loop {
            let factor1 = (1.0 - factor) / n as f64;
            let factor2 = factor1 - factor;
            for j in 0..n {
                p_try[j] = sum[j] * factor1 - vertices[i_highest][j] * factor2;
            }
            if in_box(&p_try, &lo, &hi) {
                break;
            }
            factor *= 0.5;
            if factor.abs() <= f64::EPSILON {
                return Ok((values[i_highest], factor));
            }
        }
        let v_try = eval_fn(&p_try)?;
        if v_try < values[i_highest] {
            values[i_highest] = v_try;
            for (s_j, (&pt_j, &vh_j)) in sum.iter_mut().zip(p_try.iter().zip(&vertices[i_highest]))
            {
                *s_j += pt_j - vh_j;
            }
            vertices[i_highest].copy_from_slice(&p_try);
        }
        Ok((v_try, factor))
    };

    let mut iterations = 0_usize;
    loop {
        let mut sum = vec![0.0; n];
        for v in &vertices {
            for j in 0..n {
                sum[j] += v[j];
            }
        }

        let mut i_lowest = 0;
        let (mut i_highest, mut i_next_highest) = if values[0] < values[1] {
            (1, 0)
        } else {
            (0, 1)
        };
        for i in 1..=n {
            if values[i] > values[i_highest] {
                i_next_highest = i_highest;
                i_highest = i;
            } else if values[i] > values[i_next_highest] && i != i_highest {
                i_next_highest = i;
            }
            if values[i] < values[i_lowest] {
                i_lowest = i;
            }
        }

        let simplex_size = compute_simplex_size(&vertices);
        let f_spread = (values[i_highest] - values[i_lowest]).abs();
        if simplex_size <= config.x_tol && f_spread <= config.f_tol * (1.0 + values[i_lowest].abs())
        {
            return Ok(OptimizerResult {
                solution: vertices[i_lowest].clone(),
                objective: values[i_lowest],
                iterations,
                evaluations: evals,
                converged: true,
            });
        }
        if simplex_size <= config.x_tol {
            return Ok(OptimizerResult {
                solution: vertices[i_lowest].clone(),
                objective: values[i_lowest],
                iterations,
                evaluations: evals,
                converged: true,
            });
        }
        if iterations >= config.max_iterations {
            return Ok(OptimizerResult {
                solution: vertices[i_lowest].clone(),
                objective: values[i_lowest],
                iterations,
                evaluations: evals,
                converged: false,
            });
        }
        iterations += 1;

        let (mut v_try, mut factor_used) = extrapolate(
            &mut vertices,
            &mut values,
            &mut sum,
            i_highest,
            -1.0,
            &mut eval_checked,
        )?;
        if v_try <= values[i_lowest] && factor_used == -1.0 {
            let (_, f2) = extrapolate(
                &mut vertices,
                &mut values,
                &mut sum,
                i_highest,
                2.0,
                &mut eval_checked,
            )?;
            factor_used = f2;
        } else if factor_used.abs() > f64::EPSILON && v_try >= values[i_next_highest] {
            let v_save = values[i_highest];
            (v_try, factor_used) = extrapolate(
                &mut vertices,
                &mut values,
                &mut sum,
                i_highest,
                0.5,
                &mut eval_checked,
            )?;
            if v_try >= v_save && factor_used.abs() > f64::EPSILON {
                let best_v = vertices[i_lowest].clone();
                for i in 0..=n {
                    if i != i_lowest {
                        for j in 0..n {
                            vertices[i][j] = 0.5 * (vertices[i][j] + best_v[j]);
                        }
                        values[i] = eval_checked(&vertices[i])?;
                    }
                }
            }
        }

        if factor_used.abs() <= f64::EPSILON {
            return Ok(OptimizerResult {
                solution: vertices[i_lowest].clone(),
                objective: values[i_lowest],
                iterations,
                evaluations: evals,
                converged: simplex_size <= 10.0 * config.x_tol,
            });
        }
    }
}

/// Configuration for [`minimize_bfgs`] (`QuantLib::BFGS`).
#[derive(Clone, Debug, PartialEq)]
pub struct BfgsConfig {
    pub grad_tol: f64,
    pub f_tol: f64,
    pub max_iterations: usize,
    pub max_line_search: usize,
    pub armijo_c1: f64,
    pub wolfe_c2: f64,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl Default for BfgsConfig {
    fn default() -> Self {
        Self {
            grad_tol: 1e-8,
            f_tol: 1e-12,
            max_iterations: 1_000,
            max_line_search: 40,
            armijo_c1: 1e-4,
            wolfe_c2: 0.9,
            lower: Vec::new(),
            upper: Vec::new(),
        }
    }
}

fn projected_grad_inf(x: &[f64], g: &[f64], lo: &[f64], hi: &[f64]) -> (Vec<f64>, f64) {
    let mut pg = Vec::with_capacity(x.len());
    let mut norm = 0.0_f64;
    for i in 0..x.len() {
        let step = (-g[i]).clamp(lo[i] - x[i], hi[i] - x[i]);
        norm = norm.max(step.abs());
        pg.push(step);
    }
    (pg, norm)
}

#[allow(clippy::too_many_arguments)]
fn box_wolfe_line_search<F>(
    x: &[f64],
    f0: f64,
    direction: &[f64],
    gd0: f64,
    lo: &[f64],
    hi: &[f64],
    c1: f64,
    c2: f64,
    max_ls: usize,
    eval_fg: &mut F,
) -> Result<(Vec<f64>, f64, Vec<f64>), OptimizationError>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>), OptimizationError>,
{
    let mut cap = f64::INFINITY;
    for i in 0..x.len() {
        if direction[i] < 0.0 && lo[i].is_finite() {
            cap = cap.min((lo[i] - x[i]) / direction[i]);
        } else if direction[i] > 0.0 && hi[i].is_finite() {
            cap = cap.min((hi[i] - x[i]) / direction[i]);
        }
    }
    cap = cap.max(0.0);
    let mut step = 1.0_f64.min(cap);
    let mut alpha_lo = 0.0_f64;
    let mut alpha_hi: Option<f64> = None;
    let mut best: Option<(Vec<f64>, f64, Vec<f64>)> = None;

    for _ in 0..max_ls {
        if step <= 0.0 || !step.is_finite() {
            break;
        }
        let cand: Vec<f64> = x
            .iter()
            .zip(direction)
            .enumerate()
            .map(|(i, (&xi, &di))| di.mul_add(step, xi).clamp(lo[i], hi[i]))
            .collect();
        if cand == x {
            alpha_lo = step;
        } else if cand.iter().any(|v| !v.is_finite()) {
            alpha_hi = Some(step);
        } else {
            let (fc, gc) = eval_fg(&cand)?;
            let slope = dot_slice(&gc, direction);
            if fc <= f0 + c1 * step * gd0 {
                let curvature = slope.abs() <= c2 * gd0.abs();
                let at_cap = step == cap;
                if best.as_ref().is_none_or(|(_, bf, _)| fc <= *bf) {
                    best = Some((cand, fc, gc));
                }
                if curvature || at_cap {
                    break;
                }
                if slope < 0.0 {
                    alpha_lo = step;
                } else {
                    alpha_hi = Some(step);
                }
            } else {
                alpha_hi = Some(step);
            }
        }
        let next = alpha_hi.map_or_else(
            || (2.0 * step).min(cap),
            |ub| alpha_lo + 0.5 * (ub - alpha_lo),
        );
        if next == step || next <= alpha_lo || alpha_hi.is_some_and(|ub| next >= ub) {
            break;
        }
        step = next;
    }

    best.ok_or(OptimizationError::LineSearchFailed)
}

/// Full inverse-Hessian BFGS quasi-Newton optimizer (`QuantLib::BFGS`) with strong Wolfe
/// line search and optional box constraints.
pub fn minimize_bfgs<F>(
    start: &[f64],
    config: &BfgsConfig,
    mut objective: F,
) -> Result<OptimizerResult, OptimizationError>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let n = start.len();
    if n == 0 {
        return Err(OptimizationError::InvalidConfig(
            "dimension must be positive",
        ));
    }
    if start.iter().any(|v| !v.is_finite()) {
        return Err(OptimizationError::NonFiniteEvaluation);
    }
    if !config.grad_tol.is_finite()
        || config.grad_tol <= 0.0
        || !config.f_tol.is_finite()
        || config.f_tol <= 0.0
        || config.max_iterations == 0
        || config.max_line_search == 0
        || !(0.0 < config.armijo_c1 && config.armijo_c1 < config.wolfe_c2 && config.wolfe_c2 < 1.0)
    {
        return Err(OptimizationError::InvalidConfig(
            "invalid BFGS tolerances or Wolfe parameters",
        ));
    }
    let (lo, hi) = validate_optional_bounds(n, &config.lower, &config.upper, false)?;

    let mut evals = 0_usize;
    let mut eval_fg = |pt: &[f64]| -> Result<(f64, Vec<f64>), OptimizationError> {
        evals += 1;
        let (v, g) = objective(pt);
        if g.len() != n {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: g.len(),
            });
        }
        if !v.is_finite() || g.iter().any(|gi| !gi.is_finite()) {
            return Err(OptimizationError::NonFiniteEvaluation);
        }
        Ok((v, g))
    };

    let mut x = clamp_vec(start, &lo, &hi);
    let (mut val, mut grad) = eval_fg(&x)?;
    let (mut pg, mut pg_norm) = projected_grad_inf(&x, &grad, &lo, &hi);

    // Dense inverse Hessian H (row-major n x n), initialized to identity.
    let mut inv_h = vec![0.0_f64; n * n];
    for i in 0..n {
        inv_h[i * n + i] = 1.0;
    }
    let mut first_update = true;
    let mut iterations = 0_usize;

    while iterations < config.max_iterations && pg_norm > config.grad_tol {
        // Compute -H * g_free, holding active bound coordinates with inward-pointing gradient fixed.
        let g_eff: Vec<f64> = grad
            .iter()
            .zip(&pg)
            .map(|(&gi, &pi)| if pi == 0.0 { 0.0 } else { gi })
            .collect();
        let mut dir = vec![0.0_f64; n];
        for i in 0..n {
            if pg[i] == 0.0 && (x[i] == lo[i] || x[i] == hi[i]) {
                dir[i] = 0.0;
            } else {
                let row = &inv_h[i * n..(i + 1) * n];
                dir[i] = -dot_slice(row, &g_eff);
            }
            if (x[i] <= lo[i] && dir[i] < 0.0) || (x[i] >= hi[i] && dir[i] > 0.0) {
                dir[i] = 0.0;
            }
        }

        let mut gd0 = dot_slice(&grad, &dir);
        if !gd0.is_finite() || gd0 >= -1e-14 * norm2_slice(&grad) * norm2_slice(&dir) {
            // Reset inverse Hessian to identity and fall back to projected steepest descent.
            inv_h.fill(0.0);
            for i in 0..n {
                inv_h[i * n + i] = 1.0;
            }
            first_update = true;
            dir.clone_from(&pg);
            gd0 = dot_slice(&grad, &dir);
        }
        if !gd0.is_finite() || gd0 >= 0.0 {
            return Err(OptimizationError::LineSearchFailed);
        }

        let (new_x, new_val, new_grad) = box_wolfe_line_search(
            &x,
            val,
            &dir,
            gd0,
            &lo,
            &hi,
            config.armijo_c1,
            config.wolfe_c2,
            config.max_line_search,
            &mut eval_fg,
        )?;

        let s: Vec<f64> = new_x.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = new_grad.iter().zip(&grad).map(|(a, b)| a - b).collect();
        let stagnant = (new_val - val).abs() <= config.f_tol * (1.0 + val.abs())
            && s.iter()
                .zip(&x)
                .all(|(dx, xi)| dx.abs() <= config.f_tol * xi.abs().max(1.0));

        iterations += 1;
        x = new_x;
        val = new_val;
        grad = new_grad;
        (pg, pg_norm) = projected_grad_inf(&x, &grad, &lo, &hi);

        if stagnant || pg_norm <= config.grad_tol {
            break;
        }

        let sy = dot_slice(&s, &y);
        let yy = dot_slice(&y, &y);
        let ss = dot_slice(&s, &s);
        if sy > 1e-10 * ss.sqrt() * yy.sqrt() && yy > 0.0 {
            if first_update {
                let scale = sy / yy;
                for i in 0..n {
                    inv_h[i * n + i] = scale;
                }
                first_update = false;
            }
            // Hy = H * y
            let mut hy = vec![0.0_f64; n];
            for i in 0..n {
                hy[i] = dot_slice(&inv_h[i * n..(i + 1) * n], &y);
            }
            let yhy = dot_slice(&y, &hy);
            let rho = 1.0 / sy;
            // H <- (I - rho s y^T) H (I - rho y s^T) + rho s s^T
            //    = H - rho (s hy^T + hy s^T) + rho (1 + rho yhy) s s^T
            let c_ss = rho * (1.0 + rho * yhy);
            for i in 0..n {
                let si = s[i];
                let hyi = hy[i];
                let row = &mut inv_h[i * n..(i + 1) * n];
                for j in 0..n {
                    row[j] += c_ss * si * s[j] - rho * (si * hy[j] + hyi * s[j]);
                }
            }
        }
    }

    Ok(OptimizerResult {
        solution: x,
        objective: val,
        iterations,
        evaluations: evals,
        converged: pg_norm <= config.grad_tol,
    })
}

/// Update formula for nonlinear [`minimize_conjugate_gradient`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConjugateGradientUpdate {
    /// Fletcher–Reeves: $\beta_k = \|g_{k+1}\|^2 / \|g_k\|^2$ (`QuantLib::ConjugateGradient`).
    FletcherReeves,
    /// Polak–Ribière+: $\beta_k = \max(0, g_{k+1}^T (g_{k+1} - g_k) / \|g_k\|^2)$.
    PolakRibiere,
}

/// Configuration for [`minimize_conjugate_gradient`].
#[derive(Clone, Debug, PartialEq)]
pub struct ConjugateGradientConfig {
    pub update: ConjugateGradientUpdate,
    pub grad_tol: f64,
    pub f_tol: f64,
    pub max_iterations: usize,
    pub max_line_search: usize,
    pub armijo_c1: f64,
    pub wolfe_c2: f64,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

impl Default for ConjugateGradientConfig {
    fn default() -> Self {
        Self {
            update: ConjugateGradientUpdate::PolakRibiere,
            grad_tol: 1e-8,
            f_tol: 1e-12,
            max_iterations: 2_000,
            max_line_search: 40,
            armijo_c1: 1e-4,
            wolfe_c2: 0.1,
            lower: Vec::new(),
            upper: Vec::new(),
        }
    }
}

/// Nonlinear Conjugate Gradient optimizer supporting Fletcher–Reeves and Polak–Ribière+
/// updates (`QuantLib::ConjugateGradient`) with strong Wolfe line search and optional box bounds.
pub fn minimize_conjugate_gradient<F>(
    start: &[f64],
    config: &ConjugateGradientConfig,
    mut objective: F,
) -> Result<OptimizerResult, OptimizationError>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let n = start.len();
    if n == 0 {
        return Err(OptimizationError::InvalidConfig(
            "dimension must be positive",
        ));
    }
    if start.iter().any(|v| !v.is_finite()) {
        return Err(OptimizationError::NonFiniteEvaluation);
    }
    if !config.grad_tol.is_finite()
        || config.grad_tol <= 0.0
        || !config.f_tol.is_finite()
        || config.f_tol <= 0.0
        || config.max_iterations == 0
        || config.max_line_search == 0
        || !(0.0 < config.armijo_c1 && config.armijo_c1 < config.wolfe_c2 && config.wolfe_c2 < 1.0)
    {
        return Err(OptimizationError::InvalidConfig(
            "invalid conjugate-gradient tolerances or Wolfe parameters",
        ));
    }
    let (lo, hi) = validate_optional_bounds(n, &config.lower, &config.upper, false)?;

    let mut evals = 0_usize;
    let mut eval_fg = |pt: &[f64]| -> Result<(f64, Vec<f64>), OptimizationError> {
        evals += 1;
        let (v, g) = objective(pt);
        if g.len() != n {
            return Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: g.len(),
            });
        }
        if !v.is_finite() || g.iter().any(|gi| !gi.is_finite()) {
            return Err(OptimizationError::NonFiniteEvaluation);
        }
        Ok((v, g))
    };

    let mut x = clamp_vec(start, &lo, &hi);
    let (mut val, mut grad) = eval_fg(&x)?;
    let (mut pg, mut pg_norm) = projected_grad_inf(&x, &grad, &lo, &hi);
    let mut dir = pg.clone();
    let mut iterations = 0_usize;

    while iterations < config.max_iterations && pg_norm > config.grad_tol {
        for i in 0..n {
            if (x[i] <= lo[i] && dir[i] < 0.0) || (x[i] >= hi[i] && dir[i] > 0.0) {
                dir[i] = 0.0;
            }
        }
        let mut gd0 = dot_slice(&grad, &dir);
        if !gd0.is_finite() || gd0 >= -1e-12 * norm2_slice(&grad) * norm2_slice(&dir) {
            dir.clone_from(&pg);
            gd0 = dot_slice(&grad, &dir);
        }
        if !gd0.is_finite() || gd0 >= 0.0 {
            return Err(OptimizationError::LineSearchFailed);
        }

        let (new_x, new_val, new_grad) = box_wolfe_line_search(
            &x,
            val,
            &dir,
            gd0,
            &lo,
            &hi,
            config.armijo_c1,
            config.wolfe_c2,
            config.max_line_search,
            &mut eval_fg,
        )?;

        let stagnant = (new_val - val).abs() <= config.f_tol * (1.0 + val.abs())
            && new_x
                .iter()
                .zip(&x)
                .all(|(nx, ox)| (nx - ox).abs() <= config.f_tol * ox.abs().max(1.0));

        let old_pg = pg;
        let old_norm2 = dot_slice(&old_pg, &old_pg);
        iterations += 1;
        x = new_x;
        val = new_val;
        grad = new_grad;
        (pg, pg_norm) = projected_grad_inf(&x, &grad, &lo, &hi);

        if stagnant || pg_norm <= config.grad_tol {
            break;
        }

        let beta = if iterations.is_multiple_of(n.max(1) * 4) || old_norm2 <= f64::MIN_POSITIVE {
            0.0
        } else {
            match config.update {
                ConjugateGradientUpdate::FletcherReeves => dot_slice(&pg, &pg) / old_norm2,
                ConjugateGradientUpdate::PolakRibiere => {
                    let mut num = 0.0;
                    for i in 0..n {
                        num += pg[i] * (pg[i] - old_pg[i]);
                    }
                    (num / old_norm2).max(0.0)
                }
            }
        };

        for i in 0..n {
            dir[i] = pg[i] + beta * dir[i];
        }
    }

    Ok(OptimizerResult {
        solution: x,
        objective: val,
        iterations,
        evaluations: evals,
        converged: pg_norm <= config.grad_tol,
    })
}

/// Deterministic uniform stream wrapper over [`PhiloxRng`].
struct UniformStream {
    rng: PhiloxRng,
    counter: u64,
    buf: [f64; 4],
    idx: usize,
}

impl UniformStream {
    fn new(seed: u64) -> Self {
        Self {
            rng: PhiloxRng::new(seed),
            counter: 0,
            buf: [0.0; 4],
            idx: 4,
        }
    }

    #[inline]
    fn next_u01(&mut self) -> f64 {
        if self.idx >= 4 {
            self.buf = self.rng.uniform4(self.counter, 0);
            self.counter = self.counter.wrapping_add(1);
            self.idx = 0;
        }
        let v = self.buf[self.idx];
        self.idx += 1;
        v
    }

    #[inline]
    fn next_usize(&mut self, upper_exclusive: usize) -> usize {
        ((self.next_u01() * upper_exclusive as f64) as usize).min(upper_exclusive.saturating_sub(1))
    }
}

/// Mutation strategy for [`minimize_differential_evolution`] (`QuantLib::DifferentialEvolution::Strategy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DifferentialEvolutionStrategy {
    /// Classic `DE/rand/1/bin`: $v = x_{r_1} + F (x_{r_2} - x_{r_3})$.
    Rand1Bin,
    /// `DE/best/1/jitter`: $v = x_{\text{best}} + F (1 + 10^{-3}(u - 0.5))(x_{r_1} - x_{r_2})$
    /// (`QuantLib::DifferentialEvolution::BestMemberWithJitter`).
    BestMemberWithJitter,
}

/// Configuration for [`minimize_differential_evolution`] (`QuantLib::DifferentialEvolution`).
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentialEvolutionConfig {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub population_size: usize,
    pub stepsize_weight: f64,
    pub crossover_probability: f64,
    pub max_generations: usize,
    pub f_tol: f64,
    pub seed: u64,
    pub strategy: DifferentialEvolutionStrategy,
}

impl DifferentialEvolutionConfig {
    pub fn with_bounds(lower: Vec<f64>, upper: Vec<f64>) -> Self {
        let dim = lower.len().max(1);
        Self {
            lower,
            upper,
            population_size: (15 * dim).clamp(30, 120),
            stepsize_weight: 0.7,
            crossover_probability: 0.7,
            max_generations: 500,
            f_tol: 1e-10,
            seed: 42,
            strategy: DifferentialEvolutionStrategy::Rand1Bin,
        }
    }
}

/// Seeded deterministic Differential Evolution global optimizer on a closed box `[lower, upper]`
/// (`QuantLib::DifferentialEvolution`, Price & Storn 1997).
pub fn minimize_differential_evolution<F: FnMut(&[f64]) -> f64>(
    config: &DifferentialEvolutionConfig,
    mut objective: F,
) -> Result<OptimizerResult, OptimizationError> {
    let n = config.lower.len();
    if n == 0 {
        return Err(OptimizationError::InvalidConfig(
            "dimension must be positive",
        ));
    }
    let (lo, hi) = validate_optional_bounds(n, &config.lower, &config.upper, true)?;
    if config.population_size < 4
        || !config.stepsize_weight.is_finite()
        || !(0.0..=2.0).contains(&config.stepsize_weight)
        || !config.crossover_probability.is_finite()
        || !(0.0..=1.0).contains(&config.crossover_probability)
        || config.max_generations == 0
        || !config.f_tol.is_finite()
        || config.f_tol <= 0.0
    {
        return Err(OptimizationError::InvalidConfig(
            "invalid differential evolution parameters",
        ));
    }

    let pop_size = config.population_size;
    let mut rng = UniformStream::new(config.seed);
    let mut evals = 0_usize;
    let mut eval_checked = |x: &[f64]| -> Result<f64, OptimizationError> {
        evals += 1;
        let v = objective(x);
        if !v.is_finite() {
            Err(OptimizationError::NonFiniteEvaluation)
        } else {
            Ok(v)
        }
    };

    let mut pop = Vec::with_capacity(pop_size);
    let mut costs = Vec::with_capacity(pop_size);
    let mut best_idx = 0;
    for i in 0..pop_size {
        let mut ind = Vec::with_capacity(n);
        for d in 0..n {
            ind.push(lo[d] + rng.next_u01() * (hi[d] - lo[d]));
        }
        let c = eval_checked(&ind)?;
        if i == 0 || c < costs[best_idx] {
            best_idx = i;
        }
        pop.push(ind);
        costs.push(c);
    }

    let mut best_x = pop[best_idx].clone();
    let mut best_f = costs[best_idx];
    let mut next_pop = pop.clone();
    let mut next_costs = costs.clone();
    let mut trial = vec![0.0_f64; n];

    for generation in 1..=config.max_generations {
        let gen_best_x = best_x.clone();
        for i in 0..pop_size {
            // Pick 3 distinct indices r1, r2, r3 != i from the frozen current generation.
            let mut r1 = rng.next_usize(pop_size - 1);
            if r1 >= i {
                r1 += 1;
            }
            let mut r2 = rng.next_usize(pop_size - 2);
            if r2 >= r1.min(i) {
                r2 += 1;
            }
            if r2 >= r1.max(i) {
                r2 += 1;
            }
            let mut r3 = rng.next_usize(pop_size - 3);
            let mut sorted3 = [i, r1, r2];
            sorted3.sort_unstable();
            for &skip in &sorted3 {
                if r3 >= skip {
                    r3 += 1;
                }
            }

            let j_rand = rng.next_usize(n);
            for d in 0..n {
                if d == j_rand || rng.next_u01() < config.crossover_probability {
                    let mut v = match config.strategy {
                        DifferentialEvolutionStrategy::Rand1Bin => {
                            pop[r1][d] + config.stepsize_weight * (pop[r2][d] - pop[r3][d])
                        }
                        DifferentialEvolutionStrategy::BestMemberWithJitter => {
                            let jitter = 1.0 + 0.001 * (rng.next_u01() - 0.5);
                            gen_best_x[d]
                                + config.stepsize_weight * jitter * (pop[r1][d] - pop[r2][d])
                        }
                    };
                    // Bounce/clamp within box bounds.
                    if v < lo[d] {
                        v = lo[d] + 0.5 * rng.next_u01() * (pop[i][d] - lo[d]);
                    } else if v > hi[d] {
                        v = hi[d] - 0.5 * rng.next_u01() * (hi[d] - pop[i][d]);
                    }
                    trial[d] = v.clamp(lo[d], hi[d]);
                } else {
                    trial[d] = pop[i][d];
                }
            }

            let f_trial = eval_checked(&trial)?;
            if f_trial <= costs[i] {
                next_pop[i].copy_from_slice(&trial);
                next_costs[i] = f_trial;
                if f_trial < best_f {
                    best_f = f_trial;
                    best_x.copy_from_slice(&trial);
                }
            } else {
                next_pop[i].copy_from_slice(&pop[i]);
                next_costs[i] = costs[i];
            }
        }
        std::mem::swap(&mut pop, &mut next_pop);
        std::mem::swap(&mut costs, &mut next_costs);

        let worst_f = costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if (worst_f - best_f).abs() <= config.f_tol * (1.0 + best_f.abs()) {
            return Ok(OptimizerResult {
                solution: best_x,
                objective: best_f,
                iterations: generation,
                evaluations: evals,
                converged: true,
            });
        }
    }

    let worst_f = costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok(OptimizerResult {
        solution: best_x,
        objective: best_f,
        iterations: config.max_generations,
        evaluations: evals,
        converged: (worst_f - best_f).abs() <= 10.0 * config.f_tol * (1.0 + best_f.abs()),
    })
}

/// Cooling schedule for [`minimize_simulated_annealing`] (`QuantLib::SimulatedAnnealing::Scheme`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SimulatedAnnealingScheme {
    /// Multiply temperature by $(1 - \epsilon)$ every `moves_per_step` iterations.
    ConstantFactor { epsilon: f64, moves_per_step: usize },
    /// Cool according to $T = T_0 (1 - k / K)^\alpha$ over `budget_moves` $K$, then quench at $T = 0$.
    ConstantBudget { budget_moves: usize, alpha: f64 },
}

/// Configuration for [`minimize_simulated_annealing`] (`QuantLib::SimulatedAnnealing`).
#[derive(Clone, Debug, PartialEq)]
pub struct SimulatedAnnealingConfig {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub step_size: f64,
    pub initial_temperature: f64,
    pub scheme: SimulatedAnnealingScheme,
    pub x_tol: f64,
    pub max_iterations: usize,
    pub seed: u64,
}

impl SimulatedAnnealingConfig {
    pub fn with_bounds(lower: Vec<f64>, upper: Vec<f64>) -> Self {
        Self {
            lower,
            upper,
            step_size: 0.5,
            initial_temperature: 10.0,
            scheme: SimulatedAnnealingScheme::ConstantBudget {
                budget_moves: 3_000,
                alpha: 2.0,
            },
            x_tol: 1e-7,
            max_iterations: 6_000,
            seed: 42,
        }
    }
}

/// Seeded deterministic thermal-simplex Simulated Annealing optimizer on a box `[lower, upper]`
/// (`QuantLib::SimulatedAnnealing`, Numerical Recipes Ch. 10.9).
pub fn minimize_simulated_annealing<F: FnMut(&[f64]) -> f64>(
    start: &[f64],
    config: &SimulatedAnnealingConfig,
    mut objective: F,
) -> Result<OptimizerResult, OptimizationError> {
    let n = start.len();
    if n == 0 {
        return Err(OptimizationError::InvalidConfig(
            "dimension must be positive",
        ));
    }
    if start.iter().any(|v| !v.is_finite()) {
        return Err(OptimizationError::NonFiniteEvaluation);
    }
    let (lo, hi) = validate_optional_bounds(n, &config.lower, &config.upper, false)?;
    if !config.step_size.is_finite()
        || config.step_size <= 0.0
        || !config.initial_temperature.is_finite()
        || config.initial_temperature < 0.0
        || !config.x_tol.is_finite()
        || config.x_tol <= 0.0
        || config.max_iterations == 0
    {
        return Err(OptimizationError::InvalidConfig(
            "invalid simulated annealing configuration",
        ));
    }
    match config.scheme {
        SimulatedAnnealingScheme::ConstantFactor {
            epsilon,
            moves_per_step,
        } => {
            if !epsilon.is_finite() || !(0.0 < epsilon && epsilon < 1.0) || moves_per_step == 0 {
                return Err(OptimizationError::InvalidConfig(
                    "ConstantFactor requires 0 < epsilon < 1 and moves_per_step > 0",
                ));
            }
        }
        SimulatedAnnealingScheme::ConstantBudget {
            budget_moves,
            alpha,
        } => {
            if budget_moves == 0 || !alpha.is_finite() || alpha <= 0.0 {
                return Err(OptimizationError::InvalidConfig(
                    "ConstantBudget requires budget_moves > 0 and alpha > 0",
                ));
            }
        }
    }

    let mut rng = UniformStream::new(config.seed);
    let mut evals = 0_usize;
    let mut eval_checked = |pt: &[f64]| -> Result<f64, OptimizationError> {
        evals += 1;
        let v = objective(pt);
        if !v.is_finite() {
            Err(OptimizationError::NonFiniteEvaluation)
        } else {
            Ok(v)
        }
    };

    let x0 = clamp_vec(start, &lo, &hi);
    let spans: Vec<f64> = (0..n)
        .map(|i| {
            if lo[i].is_finite() && hi[i].is_finite() {
                ((hi[i] - lo[i]) * config.step_size.min(0.5)).max(config.x_tol * 10.0)
            } else {
                (config.step_size * x0[i].abs().max(1.0)).max(config.x_tol * 10.0)
            }
        })
        .collect();
    let avg_span = spans.iter().sum::<f64>() / n as f64;

    let build_simplex = |center: &[f64], scale: f64| -> Vec<Vec<f64>> {
        let mut verts = vec![center.to_vec(); n + 1];
        for i in 0..n {
            let step = (spans[i] * scale).max(config.x_tol * 4.0);
            let mut cand = center[i] + step;
            if cand > hi[i] {
                cand = center[i] - step;
            }
            verts[i + 1][i] = cand.clamp(lo[i], hi[i]);
        }
        verts
    };

    let mut vertices = build_simplex(&x0, 1.0);
    let mut values = Vec::with_capacity(n + 1);
    let mut best_x = x0;
    let mut best_f = f64::INFINITY;
    for v in &vertices {
        let fv = eval_checked(v)?;
        if fv < best_f {
            best_f = fv;
            best_x.clone_from(v);
        }
        values.push(fv);
    }

    let mut curr_x = best_x.clone();
    let mut curr_f = best_f;
    let mut quench_reseeded = config.initial_temperature <= 1e-12;
    let mut temp = config.initial_temperature;
    let mut iteration = 0_usize;
    let mut p_try = vec![0.0_f64; n];

    loop {
        if temp <= 1e-12 && !quench_reseeded {
            quench_reseeded = true;
            vertices = build_simplex(&best_x, 0.05);
            values.clear();
            for v in &vertices {
                let fv = eval_checked(v)?;
                if fv < best_f {
                    best_f = fv;
                    best_x.clone_from(v);
                }
                values.push(fv);
            }
        } else if temp > 1e-12 {
            // Boltzmann-Metropolis basin-hopping proposal + simplex re-inflation if prematurely collapsed.
            let t_ratio = if config.initial_temperature > 0.0 {
                (temp / config.initial_temperature).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let hop_scale = t_ratio.sqrt().max(0.02);
            let coord_only = rng.next_u01() < 0.5;
            let j_pick = rng.next_usize(n);
            for j in 0..n {
                if !coord_only || j == j_pick {
                    let delta = spans[j] * hop_scale * (2.0 * rng.next_u01() - 1.0);
                    p_try[j] = (curr_x[j] + delta).clamp(lo[j], hi[j]);
                } else {
                    p_try[j] = curr_x[j];
                }
            }
            let f_prop = eval_checked(&p_try)?;
            iteration += 1;
            if f_prop < best_f {
                best_f = f_prop;
                best_x.copy_from_slice(&p_try);
            }
            if f_prop <= curr_f || rng.next_u01() < ((curr_f - f_prop) / temp).exp() {
                curr_f = f_prop;
                curr_x.copy_from_slice(&p_try);
            }
            if compute_simplex_size(&vertices) < 0.02 * avg_span * hop_scale {
                let anchor = if rng.next_u01() < 0.5 {
                    &curr_x
                } else {
                    &best_x
                };
                vertices = build_simplex(anchor, 0.25 * hop_scale);
                values.clear();
                for v in &vertices {
                    let fv = eval_checked(v)?;
                    if fv < best_f {
                        best_f = fv;
                        best_x.clone_from(v);
                    }
                    values.push(fv);
                }
            }
        }

        let iter_t = iteration;
        let inner_budget = match config.scheme {
            SimulatedAnnealingScheme::ConstantFactor { moves_per_step, .. } => moves_per_step,
            SimulatedAnnealingScheme::ConstantBudget { .. } => 1,
        };

        while iteration < iter_t + inner_budget {
            let mut sum = vec![0.0_f64; n];
            for v in &vertices {
                for j in 0..n {
                    sum[j] += v[j];
                }
            }

            // Add positive thermal upward fluctuations (-temp * ln(u)) to vertex values.
            let tt = -temp;
            let mut ilo = 0;
            let mut ihi = 1;
            let mut ynhi = values[0] + tt * rng.next_u01().ln();
            let mut ylo = ynhi;
            let mut yhi = values[1] + tt * rng.next_u01().ln();
            if ylo > yhi {
                ihi = 0;
                ilo = 1;
                std::mem::swap(&mut ylo, &mut yhi);
                ynhi = ylo;
            }
            for (i, &vi) in values.iter().enumerate().skip(2) {
                let yt = vi + tt * rng.next_u01().ln();
                if yt <= ylo {
                    ilo = i;
                    ylo = yt;
                }
                if yt > yhi {
                    ynhi = yhi;
                    ihi = i;
                    yhi = yt;
                } else if yt > ynhi {
                    ynhi = yt;
                }
            }

            let s_size = compute_simplex_size(&vertices);
            if (temp <= 1e-12 && s_size <= config.x_tol) || iteration >= config.max_iterations {
                return Ok(OptimizerResult {
                    solution: best_x,
                    objective: best_f,
                    iterations: iteration,
                    evaluations: evals,
                    converged: s_size <= config.x_tol,
                });
            }

            let mut amotsa = |vertices: &mut [Vec<f64>],
                              values: &mut [f64],
                              sum: &mut [f64],
                              yhi_ref: &mut f64,
                              best_x_ref: &mut Vec<f64>,
                              best_f_ref: &mut f64,
                              fac: f64|
             -> Result<f64, OptimizationError> {
                let fac1 = (1.0 - fac) / n as f64;
                let fac2 = fac1 - fac;
                for j in 0..n {
                    p_try[j] = (sum[j] * fac1 - vertices[ihi][j] * fac2).clamp(lo[j], hi[j]);
                }
                let y_try = if in_box(&p_try, &lo, &hi) {
                    eval_checked(&p_try)?
                } else {
                    f64::MAX * 0.25
                };
                if y_try < *best_f_ref {
                    *best_f_ref = y_try;
                    best_x_ref.copy_from_slice(&p_try);
                }
                let y_flu = y_try - tt * rng.next_u01().ln();
                if y_flu < *yhi_ref {
                    values[ihi] = y_try;
                    *yhi_ref = y_flu;
                    for (s_j, (&pt_j, &vh_j)) in
                        sum.iter_mut().zip(p_try.iter().zip(&vertices[ihi]))
                    {
                        *s_j += pt_j - vh_j;
                    }
                    vertices[ihi].copy_from_slice(&p_try);
                }
                Ok(y_flu)
            };

            iteration += 2;
            let y_try = amotsa(
                &mut vertices,
                &mut values,
                &mut sum,
                &mut yhi,
                &mut best_x,
                &mut best_f,
                -1.0,
            )?;
            if y_try <= ylo {
                amotsa(
                    &mut vertices,
                    &mut values,
                    &mut sum,
                    &mut yhi,
                    &mut best_x,
                    &mut best_f,
                    2.0,
                )?;
            } else if y_try >= ynhi {
                let y_save = yhi;
                let y_contract = amotsa(
                    &mut vertices,
                    &mut values,
                    &mut sum,
                    &mut yhi,
                    &mut best_x,
                    &mut best_f,
                    0.5,
                )?;
                if y_contract >= y_save {
                    let v_lo = vertices[ilo].clone();
                    for i in 0..=n {
                        if i != ilo {
                            for j in 0..n {
                                vertices[i][j] = 0.5 * (vertices[i][j] + v_lo[j]);
                            }
                            let fv = eval_checked(&vertices[i])?;
                            if fv < best_f {
                                best_f = fv;
                                best_x.clone_from(&vertices[i]);
                            }
                            values[i] = fv;
                        }
                    }
                    iteration += n;
                }
            } else {
                iteration = iteration.saturating_sub(1);
            }
        }

        match config.scheme {
            SimulatedAnnealingScheme::ConstantFactor { epsilon, .. } => {
                temp *= 1.0 - epsilon;
            }
            SimulatedAnnealingScheme::ConstantBudget {
                budget_moves,
                alpha,
            } => {
                if iteration < budget_moves {
                    temp = config.initial_temperature
                        * (1.0 - iteration as f64 / budget_moves as f64).powf(alpha);
                } else {
                    temp = 0.0;
                }
            }
        }
    }
}

/// Configuration for [`minimize_particle_swarm`] (`QuantLib::ParticleSwarmOptimization`, Clerc & Kennedy 2002).
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleSwarmConfig {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub swarm_size: usize,
    pub inertia: f64,
    pub cognitive_c1: f64,
    pub social_c2: f64,
    pub max_iterations: usize,
    pub f_tol: f64,
    pub seed: u64,
}

impl ParticleSwarmConfig {
    /// Clerc–Kennedy (2002) canonical constriction factor defaults ($\phi = 4.1, \chi \approx 0.72984$).
    pub fn with_bounds(lower: Vec<f64>, upper: Vec<f64>) -> Self {
        let c1 = 2.05_f64;
        let c2 = 2.05_f64;
        let phi = c1 + c2;
        let chi = 2.0 / (2.0 - phi - (phi * phi - 4.0 * phi).sqrt()).abs();
        let dim = lower.len().max(1);
        Self {
            lower,
            upper,
            swarm_size: (12 * dim).clamp(30, 100),
            inertia: chi,
            cognitive_c1: chi * c1,
            social_c2: chi * c2,
            max_iterations: 500,
            f_tol: 1e-10,
            seed: 42,
        }
    }
}

/// Seeded deterministic Particle Swarm Optimization (PSO) on a closed box `[lower, upper]`
/// (`QuantLib::ParticleSwarmOptimization`, Clerc & Kennedy 2002).
pub fn minimize_particle_swarm<F: FnMut(&[f64]) -> f64>(
    config: &ParticleSwarmConfig,
    mut objective: F,
) -> Result<OptimizerResult, OptimizationError> {
    let n = config.lower.len();
    if n == 0 {
        return Err(OptimizationError::InvalidConfig(
            "dimension must be positive",
        ));
    }
    let (lo, hi) = validate_optional_bounds(n, &config.lower, &config.upper, true)?;
    if config.swarm_size < 2
        || !config.inertia.is_finite()
        || config.inertia <= 0.0
        || !config.cognitive_c1.is_finite()
        || config.cognitive_c1 < 0.0
        || !config.social_c2.is_finite()
        || config.social_c2 < 0.0
        || config.max_iterations == 0
        || !config.f_tol.is_finite()
        || config.f_tol <= 0.0
    {
        return Err(OptimizationError::InvalidConfig(
            "invalid particle swarm configuration",
        ));
    }

    let m = config.swarm_size;
    let mut rng = UniformStream::new(config.seed);
    let mut evals = 0_usize;
    let mut eval_checked = |pt: &[f64]| -> Result<f64, OptimizationError> {
        evals += 1;
        let v = objective(pt);
        if !v.is_finite() {
            Err(OptimizationError::NonFiniteEvaluation)
        } else {
            Ok(v)
        }
    };

    let mut pos = Vec::with_capacity(m);
    let mut vel = Vec::with_capacity(m);
    let mut p_best_x = Vec::with_capacity(m);
    let mut p_best_f = Vec::with_capacity(m);
    let mut g_best_x = vec![0.0_f64; n];
    let mut g_best_f = f64::INFINITY;

    for _ in 0..m {
        let mut x_i = Vec::with_capacity(n);
        let mut v_i = Vec::with_capacity(n);
        for d in 0..n {
            let span = hi[d] - lo[d];
            x_i.push(lo[d] + rng.next_u01() * span);
            v_i.push((rng.next_u01() - 0.5) * span * 0.25);
        }
        let f_i = eval_checked(&x_i)?;
        if f_i < g_best_f {
            g_best_f = f_i;
            g_best_x.copy_from_slice(&x_i);
        }
        p_best_x.push(x_i.clone());
        p_best_f.push(f_i);
        pos.push(x_i);
        vel.push(v_i);
    }

    let mut stagnant_iters = 0_usize;

    for iter in 1..=config.max_iterations {
        let prev_best = g_best_f;
        let mut max_dist = 0.0_f64;

        for i in 0..m {
            let mut dist_sq = 0.0_f64;
            for d in 0..n {
                let r1 = rng.next_u01();
                let r2 = rng.next_u01();
                let v_max = 0.5 * (hi[d] - lo[d]);
                let mut vd = config.inertia * vel[i][d]
                    + config.cognitive_c1 * r1 * (p_best_x[i][d] - pos[i][d])
                    + config.social_c2 * r2 * (g_best_x[d] - pos[i][d]);
                vd = vd.clamp(-v_max, v_max);
                let mut xd = pos[i][d] + vd;
                if xd < lo[d] {
                    xd = lo[d];
                    vd = 0.0;
                } else if xd > hi[d] {
                    xd = hi[d];
                    vd = 0.0;
                }
                vel[i][d] = vd;
                pos[i][d] = xd;
                let diff = xd - g_best_x[d];
                dist_sq += diff * diff;
            }
            max_dist = max_dist.max(dist_sq.sqrt());

            let f_i = eval_checked(&pos[i])?;
            if f_i < p_best_f[i] {
                p_best_f[i] = f_i;
                p_best_x[i].copy_from_slice(&pos[i]);
                if f_i < g_best_f {
                    g_best_f = f_i;
                    g_best_x.copy_from_slice(&pos[i]);
                }
            }
        }

        if (prev_best - g_best_f).abs() <= config.f_tol * (1.0 + g_best_f.abs()) {
            stagnant_iters += 1;
        } else {
            stagnant_iters = 0;
        }
        if max_dist <= config.f_tol.sqrt() || stagnant_iters >= 40 {
            return Ok(OptimizerResult {
                solution: g_best_x,
                objective: g_best_f,
                iterations: iter,
                evaluations: evals,
                converged: max_dist <= 1e-4 || stagnant_iters >= 40,
            });
        }
    }

    Ok(OptimizerResult {
        solution: g_best_x,
        objective: g_best_f,
        iterations: config.max_iterations,
        evaluations: evals,
        converged: false,
    })
}
