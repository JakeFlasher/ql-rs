//! Extended 1D root-finders with implicit AD wrappers and unconstrained /
//! box-constrained gradient & global metaheuristic optimizers matching QuantLib
//! `ql/math/solvers1d` and `ql/math/optimization`.
//! Bracketed AD callbacks must preserve root derivatives on narrow intervals,
//! as described by [`crate::brent_solve_ad`].

use crate::optimization::{box_wolfe_line_search, dot_slice, projected_grad_inf};
use crate::philox::PhiloxRng;
use crate::solvers::{
    MathError, RootBracket, checked_bracket, lift_scaled_root, root_error, root_tolerance,
    scalar_trials, solve_root_detached,
};
use ql_ad::{Real, ScaledJetCoeff, TapeScope, sum_products};
use std::fmt;

// ============================================================================
// 1. 1D Bracketed & Derivative Root-Finders + IFT AD Lifts
// ============================================================================

/// Bracketed bisection 1D solver matching `QuantLib::Bisection`.
pub fn bisection_solve<F: FnMut(f64) -> f64>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    let mut f = scalar_trials(f);
    let (mut root, mut hi) = match checked_bracket(&mut f, a, b, tol)? {
        RootBracket::Exact(x) => return Ok(x),
        RootBracket::OppositeSigns(fa, _) if fa < 0.0 => (a, b),
        RootBracket::OppositeSigns(..) => (b, a),
    };
    for _ in 0..max_iter {
        let half_dx = hi.midpoint(-root);
        let x_mid = root.midpoint(hi);
        let f_mid = f(x_mid);
        if !f_mid.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if f_mid <= 0.0 {
            root = x_mid;
        } else {
            hi = x_mid;
        }
        let tol1 = root_tolerance(x_mid, tol);
        if half_dx.abs() <= tol1 || f_mid == 0.0 {
            return Ok(if f_mid == 0.0 { x_mid } else { root });
        }
    }
    Err(MathError::MaxIterations)
}

// The ratio may underflow before multiplication by a long interval.
fn weighted_span(span: f64, numerator: f64, denominator: f64) -> f64 {
    let ratio = numerator / denominator;
    if ratio == 0.0 {
        span * numerator / denominator
    } else {
        span * ratio
    }
}

fn secant_point(x: f64, fx: f64, y: f64, fy: f64) -> Result<f64, MathError> {
    let denom = fx - fy;
    if denom == 0.0 {
        return Err(MathError::Singular);
    }
    let (num, den) = if denom.is_finite() {
        (fx, denom)
    } else {
        (0.5 * fx, 0.5 * fx - 0.5 * fy)
    };
    let span = y - x;
    if !span.is_finite() {
        let weight = num / den;
        if (0.0..=1.0).contains(&weight) {
            return Ok(x * (1.0 - weight) + y * weight);
        }
    }
    let step = weighted_span(span, num, den);
    if !step.is_finite() {
        return Err(MathError::Singular);
    }
    Ok(x + step)
}

/// Bracketed false-position (regula falsi) 1D solver matching `QuantLib::FalsePosition`
/// with Illinois anti-stagnation scaling when one endpoint stays fixed repeatedly.
pub fn false_position_solve<F: FnMut(f64) -> f64>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    let mut f = scalar_trials(f);
    let (mut xl, mut fl, mut xh, mut fh) = match checked_bracket(&mut f, a, b, tol)? {
        RootBracket::Exact(x) => return Ok(x),
        RootBracket::OppositeSigns(fa, fb) if fa < 0.0 => (a, fa, b, fb),
        RootBracket::OppositeSigns(fa, fb) => (b, fb, a, fa),
    };
    let mut previous_negative = None;

    for _ in 0..max_iter {
        let candidate = secant_point(xl, fl, xh, fh)?;
        // A step rounded to an endpoint can leave a wide bracket unchanged.
        let root = if xl.min(xh) < candidate && candidate < xl.max(xh) {
            candidate
        } else {
            xl.midpoint(xh)
        };
        let f_root = f(root);
        if !f_root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if f_root < 0.0 {
            xl = root;
            fl = f_root;
            if previous_negative == Some(true) {
                fh *= 0.5;
            }
        } else {
            xh = root;
            fh = f_root;
            if previous_negative == Some(false) {
                fl *= 0.5;
            }
        }
        previous_negative = Some(f_root < 0.0);
        let tol1 = root_tolerance(root, tol);
        if (xh - xl).abs() <= 2.0 * tol1 || f_root == 0.0 {
            return Ok(root);
        }
    }
    Err(MathError::MaxIterations)
}

/// Two-point secant 1D solver matching `QuantLib::Secant`.
pub fn secant_solve<F: FnMut(f64) -> f64>(
    f: F,
    x0: f64,
    x1: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    let mut f = scalar_trials(f);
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
        let previous_span = (root - xl).abs();
        let next = secant_point(root, f_root, xl, fl)?;
        xl = root;
        fl = f_root;
        root = next;
        if !root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        f_root = f(root);
        if !f_root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if f_root == 0.0 {
            return Ok(root);
        }
        // Test the projected correction before rounding the next point. Require
        // contraction as well as a small displacement, even on a flat residual.
        if root != xl && f_root.abs() < fl.abs() {
            let ratio = f_root / fl;
            let dx = (root - xl).abs();
            // An expanding same-sign extrapolation still needs another sample
            // unless the projected correction is already at roundoff.
            let expanding = ratio.is_sign_positive() && dx > previous_span;
            let limit = root_tolerance(root, if expanding { 0.0 } else { tol });
            if weighted_span(dx, f_root, fl).abs() <= dx.min(limit) * (1.0 - ratio) {
                return Ok(root);
            }
        }
    }
    Err(MathError::MaxIterations)
}

/// Ridders' exponential false-position 1D solver matching `QuantLib::Ridder`.
pub fn ridder_solve<F: FnMut(f64) -> f64>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    let mut f = scalar_trials(f);
    let (mut x_min, mut fx_min, mut x_max, mut fx_max) = match checked_bracket(&mut f, a, b, tol)? {
        RootBracket::Exact(x) => return Ok(x),
        RootBracket::OppositeSigns(fa, fb) if a <= b => (a, fa, b, fb),
        RootBracket::OppositeSigns(fa, fb) => (b, fb, a, fa),
    };

    for _ in 0..max_iter {
        let x_mid = x_min.midpoint(x_max);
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
        let sign = if fx_min >= fx_max { 1.0 } else { -1.0 };
        // A good endpoint can round directly back to itself. Sample just
        // inside the bracket and verify the sign before accepting a root.
        let candidate = if s > 0.0 {
            let trial = x_mid + (x_mid - x_min) * (sign * fm_s / s);
            let margin = root_tolerance(trial, tol) * 0.5;
            trial.clamp((x_min + margin).min(x_mid), (x_max - margin).max(x_mid))
        } else {
            x_mid
        };
        let (root, f_root) = if x_min < candidate && candidate < x_max && candidate != x_mid {
            (candidate, f(candidate))
        } else {
            (x_mid, fx_mid)
        };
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

        let tol1 = root_tolerance(root, tol);
        if x_max - x_min <= tol1 {
            return Ok(root);
        }
    }
    Err(MathError::MaxIterations)
}

/// Safeguarded bracketed Newton–Raphson 1D solver with explicit initial guess in `[a, b]`,
/// matching `QuantLib::NewtonSafe`.
pub fn newton_safe_solve_with_guess<F: FnMut(f64) -> (f64, f64)>(
    f: F,
    a: f64,
    b: f64,
    guess: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64, MathError> {
    let mut f = scalar_trials(f);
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

    let mut bisect_next = false;
    for _ in 0..max_iter {
        // Compare coordinates directly: a product of two scaled residuals can underflow.
        let step = f_root / df_root;
        let candidate = root - step;
        let tol1 = root_tolerance(root, tol);
        let (lo, hi) = (xl.min(xh), xl.max(xh));
        let bisect =
            bisect_next || step.abs() > 0.5 * dx_old.abs() || !(lo..=hi).contains(&candidate);
        let verify_step = !bisect && step.abs() <= tol1;
        dx_old = dx;
        if bisect {
            dx = xh.midpoint(-xl);
            root = xl.midpoint(xh);
            if dx.abs() <= root_tolerance(root, tol) {
                return Ok(root);
            }
        } else {
            dx = step;
            // A steep transition can produce an arbitrarily short step far from a root.
            // Probe across the tolerance interval, even if the proposal rounds back.
            root = if verify_step {
                (root - tol1.copysign(step)).clamp(lo, hi)
            } else {
                candidate
            };
        }
        let previous = f_root;
        (f_root, df_root) = f(root);
        if !f_root.is_finite() || !df_root.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        if f_root == 0.0 {
            return Ok(root);
        }
        if verify_step && f_root.is_sign_positive() != previous.is_sign_positive() {
            return Ok(candidate);
        }
        bisect_next = verify_step;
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
    let mid = a.midpoint(b);
    newton_safe_solve_with_guess(f, a, b, mid, tol, max_iter)
}

struct RootStencil {
    root: f64,
    lo: f64,
    hi: f64,
}

impl RootStencil {
    fn new(root: f64, a: f64, b: f64) -> Self {
        let (mut lo, mut hi) = (a.min(b), a.max(b));
        // A single supplied root has historically used a right-hand stencil.
        if lo == hi {
            if root < f64::MAX {
                hi = f64::MAX;
            } else {
                lo = f64::MIN;
            }
        }
        Self { root, lo, hi }
    }

    fn local_step(&self) -> f64 {
        let distance = (self.root - self.lo).min(self.hi - self.root);
        if distance > 0. {
            (0.01 * distance).max(4. * f64::EPSILON * self.root.abs())
        } else {
            f64::INFINITY
        }
    }

    fn step(&self, relative: f64) -> f64 {
        let x = self.root.abs();
        (relative * (1. + x))
            .min(self.local_step().max(relative * x))
            .min(0.25 * (self.hi - self.lo))
    }

    fn narrow_for_curvature(&self) -> bool {
        0.25 * (self.hi - self.lo) < 1e-4 * (1. + self.root.abs())
    }

    // Keep a useful step near either bound by sampling into the bracket.
    fn points(&self, h: f64) -> [f64; 3] {
        let Self { root, lo, hi } = *self;
        let left = (root - h).min(root.next_down());
        let right = (root + h).max(root.next_up());
        if left < lo && right < hi {
            [root, right, (root + 2. * h).max(right.next_up()).min(hi)]
        } else if right > hi && left > lo {
            [(root - 2. * h).min(left.next_down()).max(lo), left, root]
        } else {
            [left.max(lo), root, right.min(hi)]
        }
    }
}

// Differentiate the interpolating quadratic using the actual rounded coordinates.
fn quadratic_derivatives<T: Real>(root: f64, [a, b, c]: [f64; 3], [fa, fb, fc]: [T; 3]) -> (T, T) {
    let left = (fb - fa) / (b - a);
    let right = (fc - fb) / (c - b);
    let curvature = (right - left) / (c - a);
    (left + curvature * ((root - a) + (root - b)), curvature * 2.)
}

// When rounded probes coincide, two slope checks can sample the same
// abscissae. Use an independent root seed where the AD type supports one.
trait RootSlope: Real {
    fn seeded_slope(s: &RootStencil, f: &mut impl FnMut(Self) -> Self) -> Option<f64>;
}

impl<T: Real> RootSlope for T {
    default fn seeded_slope(_: &RootStencil, _: &mut impl FnMut(Self) -> Self) -> Option<f64> {
        None
    }
}

fn forward_slope<T: Real, V: Real>(
    s: &RootStencil,
    f: &mut impl FnMut(T) -> T,
    lane: impl Fn(&mut T) -> Option<&mut V>,
) -> Option<f64> {
    let mut x = T::from_f64(s.root);
    let mut residual = f(x);
    let baseline = lane(&mut residual)?.val();
    let mut seed = 1.;
    if baseline != 0. {
        // Balance the root seed against an existing parameter sensitivity.
        // A unit perturbation could be lost entirely in their sum.
        let edge = if s.root - s.lo > s.hi - s.root {
            s.lo
        } else {
            s.hi
        };
        let secant = (f(T::from_f64(edge)).val() - residual.val()) / (edge - s.root);
        let estimate = -baseline / secant;
        if estimate.is_finite() && estimate != 0. {
            seed = estimate;
        }
    }
    *lane(&mut x)? = V::from_f64(seed);
    Some((lane(&mut f(x))?.val() - baseline) / seed)
}

impl<const N: usize> RootSlope for ql_ad::Dual<N> {
    fn seeded_slope(s: &RootStencil, f: &mut impl FnMut(Self) -> Self) -> Option<f64> {
        forward_slope(s, f, |x| x.d.first_mut())
    }
}

impl<const N: usize> RootSlope for ql_ad::Dual2<N> {
    fn seeded_slope(s: &RootStencil, f: &mut impl FnMut(Self) -> Self) -> Option<f64> {
        // A pure second-order input seed is multiplied by f_x alone.
        forward_slope(s, f, |x| x.d2.first_mut()?.first_mut())
    }
}

impl<T: Real, const D2: bool> RootSlope for ql_ad::Jet1<T, D2> {
    fn seeded_slope(s: &RootStencil, f: &mut impl FnMut(Self) -> Self) -> Option<f64> {
        forward_slope(s, f, |x| Some(&mut x.dv))
    }
}

impl RootSlope for ql_ad::TapeVar {
    fn seeded_slope(s: &RootStencil, f: &mut impl FnMut(Self) -> Self) -> Option<f64> {
        let x = ql_ad::TapeScope::try_with_active(|t| t.input(s.root))?;
        ql_ad::TapeScope::try_gradient_from(f(x))?
            .try_gradient(x)
            .ok()
    }
}

pub(crate) fn lift_scalar_root_with_stencil<T, F, S>(
    mut f: F,
    bounds: Option<(f64, f64)>,
    solve_primal: S,
) -> Result<T, MathError>
where
    T: Real,
    F: FnMut(T) -> T,
    S: FnOnce(&mut dyn FnMut(f64) -> f64) -> Result<f64, MathError>,
{
    ql_ad::TapeScope::rollback_on_err(|| {
        let recording = ql_ad::TapeScope::try_with_active(|_| ()).is_some();
        let root = solve_root_detached(&mut f, solve_primal)?;
        let (a, b) = bounds.unwrap_or((f64::MIN, f64::MAX));
        let stencil = RootStencil::new(root, a, b);
        if stencil.lo.next_up() == stencil.hi {
            // Only two distinct samples exist. A curvature is unidentifiable.
            if T::needs_second_order() {
                return Err(MathError::Singular);
            }
            let fa = f(T::from_f64(stencil.lo));
            let fb = f(T::from_f64(stencil.hi));
            let fx = (fb - fa) / (stencil.hi - stencil.lo);
            return lift_scaled_root(root, f, fx, 0.);
        }
        // A small interval amplifies second-difference roundoff. Nested
        // tangents can also require terms beyond the local quadratic.
        if stencil.narrow_for_curvature() || T::has_nested_derivatives() {
            let mut valid = true;
            let slope = ql_ad::TapeScope::probe(|| {
                T::seeded_slope(&stencil, &mut |x| {
                    let y = f(x);
                    valid &= y.all_lanes_finite();
                    y
                })
            });
            if !valid {
                return Err(MathError::NonFiniteEvaluation);
            }
            if let Some(slope) = slope {
                return ql_ad::try_ift_lift_1d_iterated(root, slope, f).map_err(root_error);
            }
        }

        enum Estimate {
            Slope,
            Secant,
            Curvature,
            RecordedSlope,
        }
        let derivatives = |f: &mut F, h: f64, estimate: Estimate| -> Result<(T, f64), MathError> {
            let points @ [x0, x1, x2] = stencil.points(h);
            let mut sample = |x| {
                let mut checked = || {
                    let y = f(T::from_f64(x));
                    y.all_lanes_finite()
                        .then_some(y)
                        .ok_or(MathError::NonFiniteEvaluation)
                };
                if recording && !matches!(estimate, Estimate::RecordedSlope) {
                    ql_ad::TapeScope::probe(|| checked().map(|y| T::from_f64(y.val())))
                } else {
                    checked()
                }
            };
            let f0 = sample(x0)?;
            let f1 = sample(x1)?;
            let f2 = sample(x2)?;
            if matches!(estimate, Estimate::Secant) {
                return Ok(((f2 - f0) / (x2 - x0), 0.));
            }
            let (slope, curvature) = quadratic_derivatives(root, points, [f0, f1, f2]);
            if !slope.all_lanes_finite() || !curvature.all_lanes_finite() {
                return Err(MathError::NonFiniteEvaluation);
            }
            let mut fxx = curvature.val();
            if matches!(estimate, Estimate::Curvature) && x1 != root {
                // A one-sided second difference has a first-order bias.
                // Cancel its cubic term with one more interior sample.
                let mid = root.midpoint(x1);
                if mid != root && mid != x1 {
                    let (far, fr) = if root == x0 { (x2, f0) } else { (x0, f2) };
                    let (_, finer) = quadratic_derivatives(
                        root,
                        [root, mid, x1],
                        [fr.val(), sample(mid)?.val(), f1.val()],
                    );
                    fxx += (finer - fxx) * (((x1 - root) + (far - root)) / (far - mid));
                }
            }
            Ok((slope, fxx))
        };

        let mut h = stencil.step(1e-7);
        let (mut fx_detached, mut curvature) = derivatives(&mut f, h, Estimate::Slope)?;
        // A genuine domain boundary (e.g. sqrt(x - a)) may make the
        // derivative vary rapidly even on the scale of the slope probes.
        let local = stencil.local_step();
        if local < h && h * curvature.abs() > 0.01 * fx_detached.val().abs() {
            h = local;
            (fx_detached, curvature) = derivatives(&mut f, h, Estimate::Slope)?;
        }
        // Halve the step after bounding it so the two slope checks stay distinct.
        let check = if stencil.points(h) == stencil.points(0.5 * h) {
            Estimate::Secant
        } else {
            Estimate::Slope
        };
        let (fx_half, _) = derivatives(&mut f, 0.5 * h, check)?;
        let scale = fx_detached.val().abs();
        if !fx_detached.val().is_finite()
            || scale == 0.0
            || !fx_half.val().is_finite()
            || (fx_half.val() - fx_detached.val()).abs() > 0.25 * scale.max(fx_half.val().abs())
        {
            return Err(MathError::Singular);
        }
        let h2 = stencil
            .step(1e-4)
            .min(local.max(0.001 * (scale / curvature.abs())));
        let (_, fxx) = derivatives(&mut f, h2, Estimate::Curvature)?;
        if !fxx.is_finite() {
            return Err(MathError::Singular);
        }
        let fx = if recording {
            derivatives(&mut f, h, Estimate::RecordedSlope)?.0
        } else {
            fx_detached
        };
        lift_scaled_root(root, f, fx, fxx)
    })
}

/// Checked AD-lifted bisection solver.
pub fn try_bisection_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    lift_scalar_root_with_stencil(f, Some((a, b)), |fp| {
        bisection_solve(fp, a, b, tol, max_iter)
    })
}

/// Checked AD-lifted false-position solver.
pub fn try_false_position_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    lift_scalar_root_with_stencil(f, Some((a, b)), |fp| {
        false_position_solve(fp, a, b, tol, max_iter)
    })
}

/// Checked AD-lifted secant solver via [`ql_ad::try_ift_lift_1d`].
pub fn try_secant_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    x0: f64,
    x1: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    lift_scalar_root_with_stencil(f, None, |fp| secant_solve(fp, x0, x1, tol, max_iter))
}

/// Checked AD-lifted Ridders' solver.
pub fn try_ridder_solve_ad<T: Real, F: FnMut(T) -> T>(
    f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    lift_scalar_root_with_stencil(f, Some((a, b)), |fp| ridder_solve(fp, a, b, tol, max_iter))
}

/// Checked AD-lifted safeguarded Newton–Raphson solver,
/// using the exact analytical slope $f_x(x^*, \theta)$ returned by `f` for mixed partials.
pub fn try_newton_safe_solve_ad<T: Real, F: FnMut(T) -> (T, T)>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<T, MathError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let mut evaluate = |x| {
            let (v, dv) = f(T::from_f64(x));
            if v.all_lanes_finite() && dv.all_lanes_finite() {
                Ok((v.val(), dv.val()))
            } else {
                Err(MathError::NonFiniteEvaluation)
            }
        };
        let mut nonfinite = false;
        let result = newton_safe_solve(
            |x| {
                evaluate(x).unwrap_or_else(|_| {
                    nonfinite = true;
                    (f64::NAN, f64::NAN)
                })
            },
            a,
            b,
            tol,
            max_iter,
        );
        if nonfinite {
            return Err(MathError::NonFiniteEvaluation);
        }
        let root = result?;
        let mut probe = |x| TapeScope::probe(|| evaluate(x));
        let stencil = RootStencil::new(root, a, b);
        if T::derivative_order() > 2 || T::needs_second_order() && stencil.narrow_for_curvature() {
            let (_, slope) = probe(root)?;
            return ql_ad::try_ift_lift_1d_iterated(root, slope, |x| {
                let (v, dv) = f(x);
                if dv.all_lanes_finite() {
                    v
                } else {
                    T::from_f64(f64::NAN)
                }
            })
            .map_err(root_error);
        }
        let mut curvature = |h| -> Result<_, MathError> {
            let points @ [x_minus, center, x_plus] = stencil.points(h);
            let (_, df_m) = probe(x_minus)?;
            let (_, df_p) = probe(x_plus)?;
            let fxx = if center == root {
                (df_p - df_m) / (x_plus - x_minus)
            } else {
                let (_, df_center) = probe(center)?;
                quadratic_derivatives(root, points, [df_m, df_center, df_p]).0
            };
            Ok((fxx, df_m.abs().max(df_p.abs())))
        };
        let h = stencil.step(1e-6);
        let (mut fxx, scale) = curvature(h)?;
        let local = stencil.local_step();
        if local < h && h * fxx.abs() > 0.01 * scale {
            fxx = curvature(local)?.0;
        }
        // Retain one evaluation for the residual and its exact mixed partials.
        let (residual, fx) = f(T::from_f64(root));
        if !fx.all_lanes_finite() || !fxx.is_finite() {
            return Err(MathError::NonFiniteEvaluation);
        }
        lift_scaled_root(root, |_| residual, fx, fxx)
    })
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
    let bounds = |values: &[f64], unbounded| {
        if values.is_empty() && !require_finite {
            Ok(vec![unbounded; n])
        } else if values.len() == n {
            Ok(values.to_vec())
        } else {
            Err(OptimizationError::DimensionMismatch {
                expected: n,
                actual: values.len(),
            })
        }
    };
    let lo = bounds(lower, f64::NEG_INFINITY)?;
    let hi = bounds(upper, f64::INFINITY)?;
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

struct CheckedEval<F> {
    f: F,
    evals: usize,
}

impl<F: FnMut(&[f64]) -> f64> CheckedEval<F> {
    fn new(f: F) -> Self {
        Self { f, evals: 0 }
    }

    fn eval(&mut self, x: &[f64]) -> Result<f64, OptimizationError> {
        if x.iter().any(|v| !v.is_finite()) {
            return Err(OptimizationError::NonFiniteEvaluation);
        }
        self.evals += 1;
        let v = TapeScope::probe(|| (self.f)(x));
        if v.is_finite() {
            Ok(v)
        } else {
            Err(OptimizationError::NonFiniteEvaluation)
        }
    }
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

#[cold]
fn simplex_coordinate(
    vertices: &[Vec<f64>],
    j: usize,
    weight: impl Fn(usize) -> ScaledJetCoeff,
) -> f64 {
    let terms: Vec<_> = vertices
        .iter()
        .enumerate()
        .map(|(i, v)| (weight(i), [v[j]]))
        .collect();
    sum_products(&terms)
}

fn simplex_trial(vertices: &[Vec<f64>], sum: &[f64], worst: usize, factor: f64, trial: &mut [f64]) {
    let n = trial.len() as f64;
    let a = (1. - factor) / n;
    let b = a - factor;
    for (j, value) in trial.iter_mut().enumerate() {
        *value = sum[j] * a - vertices[worst][j] * b;
        if !value.is_finite() {
            let other = ScaledJetCoeff::from_f64(1. - factor) / n;
            *value = simplex_coordinate(vertices, j, |i| {
                if i == worst {
                    ScaledJetCoeff::from_f64(factor)
                } else {
                    other
                }
            });
        }
    }
}

fn replace_vertex(sum: &mut [f64], vertex: &mut [f64], trial: &[f64]) {
    for (s, (&x, &old)) in sum.iter_mut().zip(trial.iter().zip(vertex.iter())) {
        *s += x - old;
    }
    vertex.copy_from_slice(trial);
}

fn simplex_sum_and_size(vertices: &[Vec<f64>]) -> (Vec<f64>, f64) {
    let m = vertices.len();
    let n = vertices[0].len();
    let mut sum = vec![0.0; n];
    for v in vertices {
        for (c, &vi) in sum.iter_mut().zip(v) {
            *c += vi;
        }
    }
    let inv_m = 1.0 / m as f64;
    let mut acc = 0.0;
    for v in vertices {
        let mut sq = 0.0;
        for j in 0..n {
            let d = v[j] - sum[j] * inv_m;
            sq += d * d;
        }
        if !sq.is_normal() {
            // Extremely small or large distances can be representable
            // even though their squares, or the coordinate sums, are not.
            let weight = ScaledJetCoeff::from_f64(1.) / m as f64;
            let center: Vec<_> = (0..n)
                .map(|j| {
                    if sum[j].is_finite() {
                        sum[j] * inv_m
                    } else {
                        simplex_coordinate(vertices, j, |_| weight)
                    }
                })
                .collect();
            let radius = vertices
                .iter()
                .map(|v| {
                    v.iter().zip(&center).fold(0_f64, |norm, (&x, &c)| {
                        let d = x - c;
                        let scaled = if d.is_finite() {
                            d * inv_m
                        } else {
                            x * inv_m - c * inv_m
                        };
                        norm.hypot(scaled)
                    })
                })
                .sum();
            return (sum, radius);
        }
        acc += sq.sqrt();
    }
    (sum, acc * inv_m)
}

/// Configuration for [`minimize_nelder_mead`] (`QuantLib::Simplex`).
#[derive(Clone, Debug, PartialEq)]
pub struct NelderMeadConfig {
    pub step_size: f64,
    /// Maximum mean distance to the simplex center at convergence.
    pub x_tol: f64,
    /// Maximum absolute spread of the vertex objectives at convergence.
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
    objective: F,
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
    let mut eval = CheckedEval::new(objective);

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
        values.push(eval.eval(v)?);
    }

    let extrapolate = |vertices: &mut [Vec<f64>],
                       values: &mut [f64],
                       sum: &mut [f64],
                       i_highest: usize,
                       factor_in: f64,
                       eval: &mut CheckedEval<F>|
     -> Result<(f64, f64), OptimizationError> {
        let mut factor = factor_in;
        let mut p_try = vec![0.0; n];
        loop {
            simplex_trial(vertices, sum, i_highest, factor, &mut p_try);
            if in_box(&p_try, &lo, &hi) {
                break;
            }
            // Reflecting almost onto the centroid can collapse the simplex
            // along a box face. Prefer contraction if a half-step is blocked.
            if factor.abs() <= 0.5 {
                return Ok((values[i_highest], factor));
            }
            factor *= 0.5;
        }
        let v_try = eval.eval(&p_try)?;
        if v_try < values[i_highest] {
            values[i_highest] = v_try;
            replace_vertex(sum, &mut vertices[i_highest], &p_try);
        }
        Ok((v_try, factor))
    };

    let mut iterations = 0_usize;
    loop {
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

        let (mut sum, simplex_size) = simplex_sum_and_size(&vertices);
        let converged =
            simplex_size <= config.x_tol && values[i_highest] - values[i_lowest] <= config.f_tol;
        if converged || iterations >= config.max_iterations {
            return Ok(OptimizerResult {
                solution: vertices[i_lowest].clone(),
                objective: values[i_lowest],
                iterations,
                evaluations: eval.evals,
                converged,
            });
        }
        iterations += 1;

        let previous_worst = values[i_highest];
        let (v_try, factor_used) = extrapolate(
            &mut vertices,
            &mut values,
            &mut sum,
            i_highest,
            -1.0,
            &mut eval,
        )?;
        // Expanding a rejected tie would repeat the same simplex forever.
        if v_try < previous_worst && v_try <= values[i_lowest] && factor_used == -1.0 {
            extrapolate(
                &mut vertices,
                &mut values,
                &mut sum,
                i_highest,
                2.0,
                &mut eval,
            )?;
        } else if v_try >= values[i_next_highest] {
            // A bound may block every outward reflection. Contraction toward
            // the other vertices is still feasible.
            let v_save = values[i_highest];
            let (contracted, _) = extrapolate(
                &mut vertices,
                &mut values,
                &mut sum,
                i_highest,
                0.5,
                &mut eval,
            )?;
            if contracted >= v_save {
                let best_v = vertices[i_lowest].clone();
                for i in 0..=n {
                    if i != i_lowest {
                        for j in 0..n {
                            vertices[i][j] = vertices[i][j].midpoint(best_v[j]);
                        }
                        values[i] = eval.eval(&vertices[i])?;
                    }
                }
            }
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

struct CheckedGradEval<F> {
    f: F,
    dim: usize,
    evals: usize,
}

impl<F: FnMut(&[f64]) -> (f64, Vec<f64>)> CheckedGradEval<F> {
    fn eval(&mut self, pt: &[f64]) -> Result<(f64, Vec<f64>), OptimizationError> {
        self.evals += 1;
        let (v, g) = TapeScope::probe(|| (self.f)(pt));
        if g.len() != self.dim {
            return Err(OptimizationError::DimensionMismatch {
                expected: self.dim,
                actual: g.len(),
            });
        }
        if !v.is_finite() || g.iter().any(|gi| !gi.is_finite()) {
            return Err(OptimizationError::NonFiniteEvaluation);
        }
        Ok((v, g))
    }
}

struct GradBoxState<F> {
    lo: Vec<f64>,
    hi: Vec<f64>,
    eval: CheckedGradEval<F>,
    x: Vec<f64>,
    val: f64,
    grad: Vec<f64>,
    pg: Vec<f64>,
    pg_norm: f64,
}

#[allow(clippy::too_many_arguments)]
fn init_grad_box_problem<F: FnMut(&[f64]) -> (f64, Vec<f64>)>(
    start: &[f64],
    lower: &[f64],
    upper: &[f64],
    grad_tol: f64,
    f_tol: f64,
    max_iterations: usize,
    max_line_search: usize,
    armijo_c1: f64,
    wolfe_c2: f64,
    invalid_msg: &'static str,
    objective: F,
) -> Result<GradBoxState<F>, OptimizationError> {
    let n = start.len();
    if n == 0 {
        return Err(OptimizationError::InvalidConfig(
            "dimension must be positive",
        ));
    }
    if start.iter().any(|v| !v.is_finite()) {
        return Err(OptimizationError::NonFiniteEvaluation);
    }
    if !grad_tol.is_finite()
        || grad_tol <= 0.0
        || !f_tol.is_finite()
        || f_tol <= 0.0
        || max_iterations == 0
        || max_line_search == 0
        || !(0.0 < armijo_c1 && armijo_c1 < wolfe_c2 && wolfe_c2 < 1.0)
    {
        return Err(OptimizationError::InvalidConfig(invalid_msg));
    }
    let (lo, hi) = validate_optional_bounds(n, lower, upper, false)?;
    let mut eval = CheckedGradEval {
        f: objective,
        dim: n,
        evals: 0,
    };
    let x = clamp_vec(start, &lo, &hi);
    let (val, grad) = eval.eval(&x)?;
    let (pg, pg_norm) = projected_grad_inf(&x, &grad, &lo, &hi);
    Ok(GradBoxState {
        lo,
        hi,
        eval,
        x,
        val,
        grad,
        pg,
        pg_norm,
    })
}

/// Full inverse-Hessian BFGS quasi-Newton optimizer (`QuantLib::BFGS`) with strong Wolfe
/// line search and optional box constraints.
pub fn minimize_bfgs<F>(
    start: &[f64],
    config: &BfgsConfig,
    objective: F,
) -> Result<OptimizerResult, OptimizationError>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let n = start.len();
    let GradBoxState {
        lo,
        hi,
        mut eval,
        mut x,
        mut val,
        mut grad,
        mut pg,
        mut pg_norm,
    } = init_grad_box_problem(
        start,
        &config.lower,
        &config.upper,
        config.grad_tol,
        config.f_tol,
        config.max_iterations,
        config.max_line_search,
        config.armijo_c1,
        config.wolfe_c2,
        "invalid BFGS tolerances or Wolfe parameters",
        objective,
    )?;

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
            false,
            OptimizationError::LineSearchFailed,
            &mut |pt| eval.eval(pt),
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
        evaluations: eval.evals,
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
    objective: F,
) -> Result<OptimizerResult, OptimizationError>
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let n = start.len();
    let GradBoxState {
        lo,
        hi,
        mut eval,
        mut x,
        mut val,
        mut grad,
        mut pg,
        mut pg_norm,
    } = init_grad_box_problem(
        start,
        &config.lower,
        &config.upper,
        config.grad_tol,
        config.f_tol,
        config.max_iterations,
        config.max_line_search,
        config.armijo_c1,
        config.wolfe_c2,
        "invalid conjugate-gradient tolerances or Wolfe parameters",
        objective,
    )?;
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
            false,
            OptimizationError::LineSearchFailed,
            &mut |pt| eval.eval(pt),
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
        evaluations: eval.evals,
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

    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        let u = self.next_u01();
        let span = hi - lo;
        if span.is_finite() {
            lo + u * span
        } else {
            lo * (1. - u) + hi * u
        }
    }
}

fn population_buffer<T>(size: usize) -> Result<Vec<T>, OptimizationError> {
    crate::checked_buffer(
        size,
        OptimizationError::InvalidConfig("population too large"),
    )
}

// Weighted displacements in a finite box can be finite even when the
// unweighted span overflows. Keep the ordinary proposal order and draws.
fn displaced<const N: usize>(base: f64, moves: [(f64, f64, f64); N]) -> f64 {
    let trial = moves.iter().fold(base, |v, &(w, a, b)| v + w * (a - b));
    if trial.is_finite() {
        return trial;
    }
    let mut terms = vec![(ScaledJetCoeff::from_f64(1.), [base])];
    for (w, a, b) in moves {
        let c = ScaledJetCoeff::from_f64(w);
        terms.extend([(c, [a]), (-c, [b])]);
    }
    sum_products(&terms)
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
    objective: F,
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
    let mut eval = CheckedEval::new(objective);

    let mut pop = population_buffer(pop_size)?;
    let mut costs = population_buffer(pop_size)?;
    let mut best_idx = 0;
    for i in 0..pop_size {
        let mut ind = Vec::with_capacity(n);
        for d in 0..n {
            ind.push(rng.between(lo[d], hi[d]));
        }
        let c = eval.eval(&ind)?;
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
                        DifferentialEvolutionStrategy::Rand1Bin => displaced(
                            pop[r1][d],
                            [(config.stepsize_weight, pop[r2][d], pop[r3][d])],
                        ),
                        DifferentialEvolutionStrategy::BestMemberWithJitter => {
                            let jitter = 1.0 + 0.001 * (rng.next_u01() - 0.5);
                            displaced(
                                gen_best_x[d],
                                [(config.stepsize_weight * jitter, pop[r1][d], pop[r2][d])],
                            )
                        }
                    };
                    // Bounce/clamp within box bounds.
                    if v < lo[d] {
                        v = displaced(lo[d], [(0.5 * rng.next_u01(), pop[i][d], lo[d])]);
                    } else if v > hi[d] {
                        v = displaced(hi[d], [(-0.5 * rng.next_u01(), hi[d], pop[i][d])]);
                    }
                    trial[d] = v.clamp(lo[d], hi[d]);
                } else {
                    trial[d] = pop[i][d];
                }
            }

            let f_trial = eval.eval(&trial)?;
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
                evaluations: eval.evals,
                converged: true,
            });
        }
    }

    let worst_f = costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok(OptimizerResult {
        solution: best_x,
        objective: best_f,
        iterations: config.max_generations,
        evaluations: eval.evals,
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
    objective: F,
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
    let mut eval = CheckedEval::new(objective);

    let x0 = clamp_vec(start, &lo, &hi);
    let spans: Vec<f64> = (0..n)
        .map(|i| {
            if lo[i].is_finite() && hi[i].is_finite() {
                displaced(0., [(config.step_size.min(0.5), hi[i], lo[i])]).max(config.x_tol * 10.0)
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

    fn eval_simplex<F: FnMut(&[f64]) -> f64>(
        vertices: &[Vec<f64>],
        values: &mut Vec<f64>,
        best_x: &mut Vec<f64>,
        best_f: &mut f64,
        eval: &mut CheckedEval<F>,
    ) -> Result<(), OptimizationError> {
        values.clear();
        for v in vertices {
            let fv = eval.eval(v)?;
            if fv < *best_f {
                *best_f = fv;
                best_x.clone_from(v);
            }
            values.push(fv);
        }
        Ok(())
    }

    let mut vertices = build_simplex(&x0, 1.0);
    let mut values = Vec::with_capacity(n + 1);
    let mut best_x = x0;
    let mut best_f = f64::INFINITY;
    eval_simplex(&vertices, &mut values, &mut best_x, &mut best_f, &mut eval)?;

    let mut curr_x = best_x.clone();
    let mut curr_f = best_f;
    let mut quench_reseeded = config.initial_temperature <= 1e-12;
    let mut temp = config.initial_temperature;
    let mut iteration = 0_usize;
    let mut p_try = vec![0.0_f64; n];

    'anneal: while iteration < config.max_iterations {
        if temp <= 1e-12 && !quench_reseeded {
            quench_reseeded = true;
            vertices = build_simplex(&best_x, 0.05);
            eval_simplex(&vertices, &mut values, &mut best_x, &mut best_f, &mut eval)?;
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
            let f_prop = eval.eval(&p_try)?;
            iteration += 1;
            if f_prop < best_f {
                best_f = f_prop;
                best_x.copy_from_slice(&p_try);
            }
            if f_prop <= curr_f || rng.next_u01() < ((curr_f - f_prop) / temp).exp() {
                curr_f = f_prop;
                curr_x.copy_from_slice(&p_try);
            }
            if iteration == config.max_iterations {
                break;
            }
            if simplex_sum_and_size(&vertices).1 < 0.02 * avg_span * hop_scale {
                let anchor = if rng.next_u01() < 0.5 {
                    &curr_x
                } else {
                    &best_x
                };
                vertices = build_simplex(anchor, 0.25 * hop_scale);
                eval_simplex(&vertices, &mut values, &mut best_x, &mut best_f, &mut eval)?;
            }
        }

        let inner_budget = match config.scheme {
            SimulatedAnnealingScheme::ConstantFactor { moves_per_step, .. } => moves_per_step,
            SimulatedAnnealingScheme::ConstantBudget { .. } => 1,
        };

        let end = iteration
            .saturating_add(inner_budget)
            .min(config.max_iterations);
        while iteration < end {
            let (mut sum, s_size) = simplex_sum_and_size(&vertices);
            if temp <= 1e-12 && s_size <= config.x_tol {
                break 'anneal;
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

            let mut amotsa = |vertices: &mut [Vec<f64>],
                              values: &mut [f64],
                              sum: &mut [f64],
                              yhi_ref: &mut f64,
                              best_x_ref: &mut Vec<f64>,
                              best_f_ref: &mut f64,
                              fac: f64|
             -> Result<f64, OptimizationError> {
                simplex_trial(vertices, sum, ihi, fac, &mut p_try);
                for j in 0..n {
                    p_try[j] = p_try[j].clamp(lo[j], hi[j]);
                }
                let y_try = eval.eval(&p_try)?;
                if y_try < *best_f_ref {
                    *best_f_ref = y_try;
                    best_x_ref.copy_from_slice(&p_try);
                }
                let y_flu = y_try - tt * rng.next_u01().ln();
                if y_flu < *yhi_ref {
                    values[ihi] = y_try;
                    *yhi_ref = y_flu;
                    replace_vertex(sum, &mut vertices[ihi], &p_try);
                }
                Ok(y_flu)
            };

            iteration += 1;
            let y_try = amotsa(
                &mut vertices,
                &mut values,
                &mut sum,
                &mut yhi,
                &mut best_x,
                &mut best_f,
                -1.0,
            )?;
            if iteration == config.max_iterations {
                break 'anneal;
            }
            if y_try <= ylo {
                iteration += 1;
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
                iteration += 1;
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
                            if iteration == config.max_iterations {
                                break 'anneal;
                            }
                            iteration += 1;
                            for j in 0..n {
                                vertices[i][j] = vertices[i][j].midpoint(v_lo[j]);
                            }
                            let fv = eval.eval(&vertices[i])?;
                            if fv < best_f {
                                best_f = fv;
                                best_x.clone_from(&vertices[i]);
                            }
                            values[i] = fv;
                        }
                    }
                }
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
    Ok(OptimizerResult {
        solution: best_x,
        objective: best_f,
        iterations: iteration,
        evaluations: eval.evals,
        converged: temp <= 1e-12 && simplex_sum_and_size(&vertices).1 <= config.x_tol,
    })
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
    objective: F,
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
    let mut eval = CheckedEval::new(objective);

    let mut pos = population_buffer(m)?;
    let mut vel = population_buffer(m)?;
    let mut p_best_x = population_buffer(m)?;
    let mut p_best_f = population_buffer(m)?;
    let mut g_best_x = vec![0.0_f64; n];
    let mut g_best_f = f64::INFINITY;

    for _ in 0..m {
        let mut x_i = Vec::with_capacity(n);
        let mut v_i = Vec::with_capacity(n);
        for d in 0..n {
            let span = hi[d] - lo[d];
            x_i.push(rng.between(lo[d], hi[d]));
            let u = rng.next_u01() - 0.5;
            v_i.push(if span.is_finite() {
                u * span * 0.25
            } else {
                u * hi[d].midpoint(-lo[d]) * 0.5
            });
        }
        let f_i = eval.eval(&x_i)?;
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
                let v_max = hi[d].midpoint(-lo[d]);
                let mut vd = displaced(
                    0.,
                    [
                        (config.inertia, vel[i][d], 0.),
                        (config.cognitive_c1 * r1, p_best_x[i][d], pos[i][d]),
                        (config.social_c2 * r2, g_best_x[d], pos[i][d]),
                    ],
                );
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

            let f_i = eval.eval(&pos[i])?;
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
                evaluations: eval.evals,
                converged: max_dist <= 1e-4 || stagnant_iters >= 40,
            });
        }
    }

    Ok(OptimizerResult {
        solution: g_best_x,
        objective: g_best_f,
        iterations: config.max_iterations,
        evaluations: eval.evals,
        converged: false,
    })
}
