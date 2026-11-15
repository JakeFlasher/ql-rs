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
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    let saved = ql_ad::TapeScope::try_with_active(|t| (t.len(), t.mark()));
    let result = (|| {
        let root = brent_root_detached(&mut f, a, b, tol, max_iter, saved)?;
        let lo = a.min(b);
        let hi = a.max(b);
        let derivatives = |f: &mut F, h_nom: f64, detach_tape: bool| {
            let span = hi - lo;
            let mut h = if span > 0.0 {
                h_nom.min(0.25 * span)
            } else {
                h_nom
            };
            // Keep probes inside the bracket, including sqrt/log domain edges.
            if root > lo && root < hi {
                h = h.min(0.01 * (root - lo).min(hi - root));
            }
            let mut points = if root == lo {
                (root, root + h, root + 2.0 * h)
            } else if root == hi {
                (root - 2.0 * h, root - h, root)
            } else {
                (root - h, root, root + h)
            };
            // A tiny bracket can contain three distinct f64 abscissae even
            // though the nominal step rounds to zero.  Use adjacent
            // representable points before giving up on the derivative jet.
            if points.0 == points.1 || points.1 == points.2 {
                points = if root > lo && root < hi {
                    (root.next_down(), root, root.next_up())
                } else if root == lo {
                    let x1 = root.next_up();
                    (root, x1, x1.next_up())
                } else {
                    let x1 = root.next_down();
                    (x1.next_down(), x1, root)
                };
            }
            let (x0, x1, x2) = points;
            if x0 == x1 || x1 == x2 || !x0.is_finite() || !x1.is_finite() || !x2.is_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            let checkpoint = saved.filter(|_| detach_tape);
            let f0 = probe_detached(f, x0, checkpoint);
            let f1 = probe_detached(f, x1, checkpoint);
            let f2 = probe_detached(f, x2, checkpoint);
            if !f0.all_lanes_finite() || !f1.all_lanes_finite() || !f2.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            // Use the actual representable spacing, not the nominal h.
            let left = (f1 - f0) / (x1 - x0);
            let right = (f2 - f1) / (x2 - x1);
            let curvature = (right - left) / (x2 - x0);
            let slope = left + curvature * (2.0 * root - x0 - x1);
            let curvature = curvature * 2.0;
            if !slope.all_lanes_finite() || !curvature.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            Ok((slope, curvature.val()))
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
        // A wider stencil avoids cancellation in the second difference; the
        // smaller full/half steps above discriminate simple from multiple roots.
        let (_, fxx) = derivatives(&mut f, 1e-4 * (1.0 + root.abs()), true)?;
        if !fxx.is_finite() {
            return Err(MathError::Singular);
        }
        // Retain one slope stencil on a reverse tape for the mixed partials.
        // Forward scalars already carry those lanes in the diagnostic slope.
        let fx = if saved.is_some() {
            derivatives(&mut f, h, false)?.0
        } else {
            fx_detached
        };
        lift_scaled_root(root, f, fx, fxx)
    })();
    if let Some((len, mark)) = saved.filter(|_| result.is_err()) {
        ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
    }
    result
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
        let root = brent_root_detached(&mut f, a, b, tol, max_iter, saved)?;
        let (fx, fxx) = derivatives(root);
        lift_scaled_root(root, f, fx, fxx)
    })();
    if let Some((len, mark)) = saved.filter(|_| result.is_err()) {
        ql_ad::TapeScope::try_with_active(|t| t.truncate_to(len, mark));
    }
    result
}

fn brent_root_detached<T: Real, F: FnMut(T) -> T>(
    f: &mut F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
    saved: Option<(usize, usize)>,
) -> Result<f64, MathError> {
    let mut nonfinite = false;
    let root = brent_solve(
        |x| {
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
        },
        a,
        b,
        tol,
        max_iter,
    );
    if nonfinite {
        Err(MathError::NonFiniteEvaluation)
    } else {
        root
    }
}

fn lift_scaled_root<T: Real, F: FnMut(T) -> T>(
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
fn probe_detached<T: Real, F: FnMut(T) -> T>(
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

#[cfg(test)]
mod tests {
    use super::*;
    use ql_ad::{Dual, Dual2, TapeScope, TapeVar};

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn detached_probes_preserve_unrecorded_lanes_and_discard_recorded_nodes() {
        let _guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| {
            let p = t.input(2.0);
            t.set_mark();
            p
        });
        let saved = Some((1, 1));
        let forward = Dual2::<1>::variable(2.0, 0);
        let y = probe_detached(&mut |x: Dual2<1>| x * forward * forward - 1.0, 0.5, saved);
        assert_eq!(
            y,
            Dual2::<1> {
                val: 1.0,
                d1: [2.0],
                d2: [[1.0]]
            }
        );
        let y = probe_detached(&mut |_| p, 0.5, saved);
        assert_eq!(y.idx, p.idx);
        let y = probe_detached(&mut |x: TapeVar| x * p - 1.0, 0.5, saved);
        assert_eq!(y.idx, ql_ad::CONST_IDX);
        close(y.val, 0.0);
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
    }

    #[test]
    fn brent_multi_op_reverse_mixed_hessian_matches_dual2() {
        let p = Dual2::<1>::variable(2.0, 0);
        let mut forward_calls = 0;
        let expected = brent_solve_ad(
            |x: Dual2<1>| {
                forward_calls += 1;
                x * p - 1.0
            },
            0.1,
            2.0,
            1e-13,
            100,
        )
        .unwrap();
        let guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| t.input(2.0));
        let mut reverse_calls = 0;
        let root = brent_solve_ad(
            |x: TapeVar| {
                reverse_calls += 1;
                x * p - 1.0
            },
            0.1,
            2.0,
            1e-13,
            100,
        )
        .unwrap();
        assert_eq!(reverse_calls, forward_calls + 3);
        let tape = guard.stop().unwrap();
        let reverse_gradient = tape.gradient_from(root).gradient(p);
        let (value, gradient, hessian) = tape.value_grad_and_hessian(&root, &[p]);
        for (actual, forward, exact) in [
            (value, expected.val, 0.5),
            (reverse_gradient, expected.d1[0], -0.25),
            (gradient[0], expected.d1[0], -0.25),
            (hessian[0][0], expected.d2[0][0], 0.25),
        ] {
            assert!((actual - forward).abs() < 1e-9, "{actual} != {forward}");
            assert!((actual - exact).abs() < 1e-9, "{actual} != {exact}");
        }
    }

    #[test]
    fn brent_multi_op_singular_root_restores_hessian_checkpoint() {
        let _guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| {
            let p = t.input(2.0);
            t.set_mark();
            p
        });
        assert_eq!(
            brent_solve_ad(|x: TapeVar| (x * p - 1.0).powf(3.0), 0.0, 1.0, 1e-13, 100),
            Err(MathError::Singular)
        );
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
    }

    #[test]
    fn analytical_brent_uses_no_derivative_probes_and_rejects_multiple_roots() {
        let mut brent_calls = 0;
        brent_solve(
            |x| {
                brent_calls += 1;
                x * x - 2.0
            },
            0.0,
            2.0,
            1e-13,
            100,
        )
        .unwrap();
        let mut residual_calls = 0;
        let mut derivative_calls = 0;
        let root = brent_solve_ad_analytic(
            |x: f64| {
                residual_calls += 1;
                x * x - 2.0
            },
            |x| {
                derivative_calls += 1;
                (2.0 * x, 2.0)
            },
            0.0,
            2.0,
            1e-13,
            100,
        )
        .unwrap();
        close(root, 2.0_f64.sqrt());
        assert_eq!((residual_calls, derivative_calls), (brent_calls + 1, 1));
        assert_eq!(
            brent_solve_ad_analytic(
                |x: f64| x.powi(3),
                |x| (3.0 * x * x, 6.0 * x),
                -1.0,
                1.0,
                1e-13,
                100
            ),
            Err(MathError::Singular)
        );
        assert_eq!(
            brent_solve_ad_analytic(|x: f64| x - 1.0, |_| (1.0, 0.0), 1.0, 1.0, 0.0, 0),
            Ok(1.0)
        );
    }

    #[test]
    fn analytical_brent_exact_mixed_hessians_are_scale_invariant() {
        fn root<T: Real>(p: T, q: T, scale: f64) -> T {
            brent_solve_ad_analytic(
                |x| (q * x * x - p) * scale,
                |x| ((q * (2.0 * x)) * scale, (2.0 * q.val()) * scale),
                0.0,
                2.0,
                1e-13,
                100,
            )
            .unwrap()
        }
        let expected = (Dual2::<2>::variable(2.0, 0) / Dual2::variable(3.0, 1)).sqrt();
        for scale in [1e-200, 1.0, 1e200] {
            let dual = root(Dual::<2>::variable(2.0, 0), Dual::variable(3.0, 1), scale);
            let dual2 = root(Dual2::<2>::variable(2.0, 0), Dual2::variable(3.0, 1), scale);
            let guard = TapeScope::guard_with_hessian();
            let vars = TapeScope::with_active(|t| [t.input(2.0), t.input(3.0)]);
            let out = root(vars[0], vars[1], scale);
            let (value, gradient, hessian) =
                guard.stop().unwrap().value_grad_and_hessian(&out, &vars);
            close(value, expected.val);
            close(dual.val, expected.val);
            close(dual2.val, expected.val);
            for (i, row) in hessian.iter().enumerate() {
                close(gradient[i], expected.d1[i]);
                close(dual.d[i], expected.d1[i]);
                close(dual2.d1[i], expected.d1[i]);
                for (j, &entry) in row.iter().enumerate() {
                    close(entry, expected.d2[i][j]);
                    close(dual2.d2[i][j], expected.d2[i][j]);
                }
            }
        }
    }

    #[test]
    fn analytical_brent_rejects_poisoned_lanes_and_rolls_back_hessian_tapes() {
        let p = Dual2::<1>::variable(0.5, 0);
        for poison in [f64::NAN, f64::INFINITY] {
            for lane in 0..3 {
                let mut slope = Dual2::<1>::from_value(1.0);
                match lane {
                    0 => slope.val = poison,
                    1 => slope.d1[0] = poison,
                    _ => slope.d2[0][0] = poison,
                }
                assert_eq!(
                    brent_solve_ad_analytic(|x| x - p, |_| (slope, 0.0), 0.0, 1.0, 1e-12, 100),
                    Err(MathError::NonFiniteEvaluation)
                );
            }
        }
        let guard = TapeScope::guard_with_hessian();
        let p = TapeScope::with_active(|t| {
            let p = t.input(0.5);
            t.set_mark();
            p
        });
        for (slope, curvature, error) in [
            (0.0, 0.0, MathError::Singular),
            (f64::NAN, 0.0, MathError::NonFiniteEvaluation),
            (1.0, f64::INFINITY, MathError::NonFiniteEvaluation),
        ] {
            assert_eq!(
                brent_solve_ad_analytic(
                    |x| x - p,
                    |_| (p * slope, curvature),
                    0.0,
                    1.0,
                    1e-12,
                    100
                ),
                Err(error)
            );
            assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
        }
        assert!(
            brent_solve_ad_analytic(|x| x - p, |_| (TapeVar::one(), 0.0), 2.0, 3.0, 1e-12, 100)
                .is_err()
        );
        assert!(
            brent_solve_ad_analytic(
                |x| (x - p) * f64::INFINITY,
                |_| (TapeVar::one(), 0.0),
                0.0,
                1.0,
                1e-12,
                100
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
        let lifting = std::cell::Cell::new(false);
        assert!(
            brent_solve_ad_analytic(
                |x| if lifting.get() {
                    p * f64::INFINITY
                } else {
                    x - p
                },
                |_| {
                    lifting.set(true);
                    (p * 2.0, 0.0)
                },
                0.0,
                1.0,
                1e-12,
                100,
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
        // The compatibility solver must remain usable after rollback.
        let out = brent_solve_ad(|x| x - p, 0.0, 1.0, 1e-12, 100).unwrap();
        let (value, gradient, hessian) = guard.stop().unwrap().value_grad_and_hessian(&out, &[p]);
        close(value, 0.5);
        close(gradient[0], 1.0);
        close(hessian[0][0], 0.0);
    }
}
