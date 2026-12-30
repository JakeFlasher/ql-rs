use crate::{Jet2Term, Real, ScaledJetCoeff, dual::lane_in_division_box};
use std::fmt;

mod forward_start;
pub mod kkt_qp;
mod residual_income;
mod system;

pub use forward_start::*;
pub use kkt_qp::*;
pub use residual_income::*;
pub use system::IftSystemSensitivity;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdError {
    SingularJacobian,
    NonFiniteJacobian,
}
impl fmt::Display for AdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SingularJacobian => f.write_str("singular IFT Jacobian"),
            Self::NonFiniteJacobian => f.write_str("non-finite IFT Jacobian"),
        }
    }
}
impl std::error::Error for AdError {}

/// Lift a converged scalar root into an AD scalar. The residual is evaluated once
/// at the converged root; `f_x` is the scalar derivative with respect to the root.
pub fn ift_lift_1d<T: Real, F: FnOnce(T) -> T>(x_star: f64, residual: F, f_x: T, f_xx: f64) -> T {
    // The compatibility API returns a primal constant when a lift is invalid.
    try_ift_lift_1d(x_star, residual, f_x, f_xx).unwrap_or_else(|_| T::from_f64(x_star))
}

/// Checked single-evaluation lift through second order. For higher orders
/// supply a replayable residual to [`try_ift_lift_1d_iterated`].
/// A zero slope is singular. Conditioning cutoffs
/// depend on the residual units and belong to the caller. Reject non-finite
/// stored lanes and restore the active tape checkpoint on error. Reverse
/// scalars check primal storage only.
pub fn try_ift_lift_1d<T: Real, F: FnOnce(T) -> T>(
    x_star: f64,
    residual: F,
    f_x: T,
    f_xx: f64,
) -> Result<T, AdError> {
    crate::TapeScope::rollback_on_err(|| {
        let fx0 = f_x.val();
        if !x_star.is_finite() || !f_x.all_lanes_finite() || !f_xx.is_finite() {
            return Err(AdError::NonFiniteJacobian);
        }
        if fx0 == 0.0 {
            return Err(AdError::SingularJacobian);
        }
        // Evaluate the residual once: repeated calls would duplicate tape graphs.
        let r_eval = residual(T::from_f64(x_star));
        if !r_eval.all_lanes_finite() {
            return Err(AdError::NonFiniteJacobian);
        }
        // A nonzero residual contributes to the mixed and second partials
        // of both Newton corrections, even though only the first polishes x.
        let lifted = if f_xx != 0.
            && (![fx0, f_xx, r_eval.val()]
                .into_iter()
                .all(lane_in_division_box)
                || r_eval.has_extreme_derivative_lanes()
                || f_x.has_extreme_derivative_lanes())
        {
            scaled_root_lift(x_star, r_eval, f_x, f_xx)?
        } else {
            let delta = -r_eval / f_x;
            let first = T::from_f64(x_star + delta.val()) + (delta - delta.val());
            if f_xx == 0. || (r_eval.val() == 0. && !T::needs_second_order()) {
                first
            } else {
                let second = -T::from_f64(0.5 * f_xx) * delta * delta / f_x;
                first + (second - second.val())
            }
        };
        if !lifted.all_lanes_finite() {
            return Err(AdError::NonFiniteJacobian);
        }
        Ok(lifted)
    })
}

/// Lift a simple root using its scalar slope and a differentiable residual.
/// A correction with the fixed inverse slope recovers one derivative order.
/// The first evaluation also polishes the primal once. To preserve the
/// supplied root, return `r - r.val()` from the residual.
pub fn try_ift_lift_1d_iterated<T: Real>(
    root: f64,
    slope: f64,
    mut residual: impl FnMut(T) -> T,
) -> Result<T, AdError> {
    try_ift_lift_1d_fallible(root, slope, |x| Ok(residual(x)), std::convert::identity)
}

/// As [`try_ift_lift_1d_iterated`] with a fallible pricing callback.
/// Stop at the first callback error and translate only errors from the lift.
pub fn try_ift_lift_1d_fallible<T: Real, E>(
    root: f64,
    slope: f64,
    mut residual: impl FnMut(T) -> Result<T, E>,
    map_error: impl Fn(AdError) -> E,
) -> Result<T, E> {
    if !root.is_finite() || !slope.is_finite() {
        return Err(map_error(AdError::NonFiniteJacobian));
    }
    if slope == 0. {
        return Err(map_error(AdError::SingularJacobian));
    }
    crate::TapeScope::rollback_on_err(|| {
        let mut lifted = T::from_f64(root);
        let mut polished = root;
        for pass in 0..T::derivative_order().max(1) {
            let r = residual(lifted)?;
            if !r.all_lanes_finite() {
                return Err(map_error(AdError::NonFiniteJacobian));
            }
            if pass == 0 {
                polished -= r.val() / slope;
            }
            lifted -= (r - r.val()) / slope;
            if !lifted.all_lanes_finite() || !polished.is_finite() {
                return Err(map_error(AdError::NonFiniteJacobian));
            }
        }
        if polished == root {
            Ok(lifted)
        } else {
            Ok(T::from_f64(polished) + (lifted - root))
        }
    })
}

// Differentiate −r/s − c r²/(2s³) before contracting with the input jets.
// Neither c/s nor its product with just one input tangent need fit binary64.
#[cold]
fn scaled_root_lift<T: Real>(x: f64, r: T, s: T, c: f64) -> Result<T, AdError> {
    let one = ScaledJetCoeff::from_f64(1.);
    let inv = one / s.val();
    let delta = -inv * r.val();
    let relative = delta * c * inv;
    let value = x - r.val() / s.val();
    if !value.is_finite() || !(delta * relative).scale_exp2(-1).to_f64().is_finite() {
        return Err(AdError::NonFiniteJacobian);
    }
    let h_rr = -(inv * inv * inv * c);
    let h_rs = inv * inv * (one - relative * 3.);
    let h_ss = h_rs * delta * 2.;
    Ok(T::lift_jet2(
        &[r, s],
        value,
        &Jet2Term {
            grad: [
                -inv * (one - relative),
                -inv * delta * (one - relative * 1.5),
            ],
            hess: [[h_rr, h_rs], [h_rs, h_ss]],
        },
    ))
}

/// Checked implicit-root lift under the descriptive API name used by newer
/// callers.  This additive alias retains the legacy single-evaluation and
/// tape-checkpoint behavior of [`try_ift_lift_1d`].
#[inline(always)]
pub fn try_implicit_root_lift_1d<T: Real, F: FnOnce(T) -> T>(
    x_star: f64,
    residual: F,
    f_x: T,
    f_xx: f64,
) -> Result<T, AdError> {
    try_ift_lift_1d(x_star, residual, f_x, f_xx)
}
