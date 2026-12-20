//! Stretched-Brownian Bass local volatility calibration and multi-marginal
//! martingale optimal transport (MOT) exotic bounds with implicit-function AD.
//!
//! References:
//! - Backhoff-Veraguas, Beiglböck, Huesmann & Källblad (2020), *Martingale
//!   Benamou–Brenier: A Probabilistic Perspective*.
//! - Conze & Henry-Labordère (2021), *Bass Construction for Multi-Marginal
//!   Martingale Optimal Transport*.
//! - Guyon (2024), *The Bass Local Volatility Model*.

use crate::black::black76_undiscounted;
use microlp::{ComparisonOp::Eq, OptimizationDirection, Problem, SolutionStatus, SolveOptions};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, ScaledJetCoeff, TapeScope};
use ql_math::quadrature::gauss_legendre;
use ql_math::sample_moments::AntitheticStats;
use ql_math::{PhiloxRng, probabilist_gauss_hermite, try_inv_norm_cdf};
use thiserror::Error;

/// Error type for Bass local volatility calibration and multi-period MOT solvers.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum BassMotError {
    #[error("invalid Bass/MOT input: {0}")]
    InvalidInput(&'static str),
    #[error("marginal slice violates static no-arbitrage (butterfly or monotonicity)")]
    StaticArbitrageViolation,
    #[error("marginals violate convex order")]
    ConvexOrderViolation,
    #[error("non-finite value or derivative lane encountered")]
    NonFinite,
    #[error("solver did not converge within iteration limit")]
    NotConverged,
    #[error("numerical or LP certification failure: {0}")]
    Numerical(&'static str),
}

/// Applies 1 (first-order AD) or 2 (second-order AD) scalar Newton–IFT passes
/// to lift derivative lanes of a converged primal root solving `residual(x) = 0`.
#[inline]
fn ift_lift_scalar<T: Real>(
    x: &mut T,
    slope: f64,
    mut residual: impl FnMut(T) -> Result<T, BassMotError>,
) -> Result<(), BassMotError> {
    let passes = if T::needs_second_order() { 2 } else { 1 };
    for _ in 0..passes {
        let r = residual(*x)?;
        *x -= (r - r.val()) / slope;
    }
    Ok(())
}

/// Applies 1 (first-order AD) or 2 (second-order AD) Newton–IFT passes with a precomputed
/// primal inverse Jacobian to lift derivative lanes of a converged root vector `x`.
fn ift_lift_vec<T: Real>(
    x: &mut [T],
    inv_jac: &DMatrix<f64>,
    mut residual: impl FnMut(&[T]) -> Result<Vec<T>, BassMotError>,
) -> Result<(), BassMotError> {
    let passes = if T::needs_second_order() { 2 } else { 1 };
    for _ in 0..passes {
        let r = residual(x)?;
        for (i, xi) in x.iter_mut().enumerate() {
            for (j, &rj) in r.iter().enumerate() {
                let c = inv_jac[(i, j)];
                if c != 0.0 {
                    *xi -= (rj - rj.val()) * c;
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// Smooth Monotone PCHIP (Fritsch-Butland Harmonic Mean) with Exact Inversion
// ============================================================================

#[derive(Clone, Debug)]
struct HarmonicPchip<T: Real> {
    x: Vec<T>,
    y: Vec<T>,
    m: Vec<T>,
}

impl<T: Real> HarmonicPchip<T> {
    /// Builds a $C^1$ strictly monotone cubic Hermite interpolant using
    /// Fritsch-Butland weighted harmonic slopes (guaranteed overshoot-free and
    /// branch-free for strictly increasing nodal data, exact for linear data).
    fn try_new(x: Vec<T>, y: Vec<T>) -> Result<Self, BassMotError> {
        let n = x.len();
        if n < 2 || y.len() != n {
            return Err(BassMotError::InvalidInput(
                "PCHIP requires >= 2 matching nodes",
            ));
        }
        if x.iter().chain(&y).any(|v| !v.all_lanes_finite()) {
            return Err(BassMotError::NonFinite);
        }
        if x.windows(2).any(|w| w[1].val() <= w[0].val()) {
            return Err(BassMotError::InvalidInput(
                "PCHIP x nodes must strictly increase",
            ));
        }
        let mut h = Vec::with_capacity(n - 1);
        let mut s = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            let hi = x[i + 1] - x[i];
            let si = (y[i + 1] - y[i]) / hi;
            if si.val() <= 0.0 || !si.all_lanes_finite() {
                return Err(BassMotError::StaticArbitrageViolation);
            }
            h.push(hi);
            s.push(si);
        }
        let mut m = vec![T::zero(); n];
        m[0] = s[0];
        m[n - 1] = s[n - 2];
        for i in 1..n - 1 {
            let w1 = h[i] * 2.0 + h[i - 1];
            let w2 = h[i] + h[i - 1] * 2.0;
            // Weighted harmonic mean: strictly in (0, 2*min(s[i-1], s[i])),
            // so a^2 + b^2 < 8 < 9 everywhere with zero clamping kinks.
            m[i] = (s[i - 1] * s[i] * (w1 + w2)) / (s[i] * w1 + s[i - 1] * w2);
        }
        Ok(Self { x, y, m })
    }

    fn eval_and_deriv(&self, z: T) -> (T, T) {
        let n = self.x.len();
        let zv = z.val();
        if zv <= self.x[0].val() {
            let slope = self.m[0];
            return (self.y[0] + slope * (z - self.x[0]), slope);
        }
        if zv >= self.x[n - 1].val() {
            let slope = self.m[n - 1];
            return (self.y[n - 1] + slope * (z - self.x[n - 1]), slope);
        }
        let i = self
            .x
            .partition_point(|xi| xi.val() <= zv)
            .saturating_sub(1)
            .min(n - 2);
        let h = self.x[i + 1] - self.x[i];
        let t = (z - self.x[i]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = t3 * 2.0 - t2 * 3.0 + 1.0;
        let h10 = t3 - t2 * 2.0 + t;
        let h01 = -t3 * 2.0 + t2 * 3.0;
        let h11 = t3 - t2;
        let val = h00 * self.y[i]
            + h10 * (self.m[i] * h)
            + h01 * self.y[i + 1]
            + h11 * (self.m[i + 1] * h);
        let dval = ((t2 * 6.0 - t * 6.0) * self.y[i]
            + (t2 * 3.0 - t * 4.0 + 1.0) * (self.m[i] * h)
            + (-t2 * 6.0 + t * 6.0) * self.y[i + 1]
            + (t2 * 3.0 - t * 2.0) * (self.m[i + 1] * h))
            / h;
        (val, dval)
    }

    fn xs(&self) -> &[T] {
        &self.x
    }

    fn max_slope_from(&self, x_start: f64) -> f64 {
        let start = self
            .x
            .partition_point(|xi| xi.val() < x_start)
            .saturating_sub(1);
        self.m[start..]
            .iter()
            .map(|v| v.val())
            .fold(self.m[self.m.len() - 1].val(), f64::max)
    }

    fn eval(&self, z: T) -> T {
        let n = self.x.len();
        let zv = z.val();
        if zv <= self.x[0].val() {
            return self.y[0] + self.m[0] * (z - self.x[0]);
        }
        if zv >= self.x[n - 1].val() {
            return self.y[n - 1] + self.m[n - 1] * (z - self.x[n - 1]);
        }
        let i = self
            .x
            .partition_point(|xi| xi.val() <= zv)
            .saturating_sub(1)
            .min(n - 2);
        let h = self.x[i + 1] - self.x[i];
        let t = (z - self.x[i]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = t3 * 2.0 - t2 * 3.0 + 1.0;
        let h10 = t3 - t2 * 2.0 + t;
        let h01 = -t3 * 2.0 + t2 * 3.0;
        let h11 = t3 - t2;
        h00 * self.y[i] + h10 * (self.m[i] * h) + h01 * self.y[i + 1] + h11 * (self.m[i + 1] * h)
    }

    /// Evaluates `(y(z), y'(z), y''(z), y'''(z))` on the piecewise-cubic Hermite spline.
    fn eval_jet3(&self, z: T) -> (T, T, T, T) {
        let n = self.x.len();
        let zv = z.val();
        if zv <= self.x[0].val() {
            let slope = self.m[0];
            return (
                self.y[0] + slope * (z - self.x[0]),
                slope,
                T::zero(),
                T::zero(),
            );
        }
        if zv >= self.x[n - 1].val() {
            let slope = self.m[n - 1];
            return (
                self.y[n - 1] + slope * (z - self.x[n - 1]),
                slope,
                T::zero(),
                T::zero(),
            );
        }
        let i = self
            .x
            .partition_point(|xi| xi.val() <= zv)
            .saturating_sub(1)
            .min(n - 2);
        let h = self.x[i + 1] - self.x[i];
        let t = (z - self.x[i]) / h;
        let dy = self.y[i + 1] - self.y[i];
        let a0 = self.y[i];
        let a1 = self.m[i] * h;
        let a2 = dy * 3.0 - (self.m[i] * 2.0 + self.m[i + 1]) * h;
        let a3 = -dy * 2.0 + (self.m[i] + self.m[i + 1]) * h;
        let y0 = a0 + t * (a1 + t * (a2 + t * a3));
        let y1 = (a1 + t * (a2 * 2.0 + t * a3 * 3.0)) / h;
        let y2 = (a2 * 2.0 + t * a3 * 6.0) / (h * h);
        let y3 = (a3 * 6.0) / (h * h * h);
        (y0, y1, y2, y3)
    }

    fn invert(&self, target: T) -> Result<T, BassMotError> {
        let n = self.x.len();
        let tv = target.val();
        if !target.all_lanes_finite() {
            return Err(BassMotError::NonFinite);
        }
        if tv <= self.y[0].val() {
            return Ok(self.x[0] + (target - self.y[0]) / self.m[0]);
        }
        if tv >= self.y[n - 1].val() {
            return Ok(self.x[n - 1] + (target - self.y[n - 1]) / self.m[n - 1]);
        }
        let i = self
            .y
            .partition_point(|yi| yi.val() <= tv)
            .saturating_sub(1)
            .min(n - 2);
        let mut lo = self.x[i].val();
        let mut hi = self.x[i + 1].val();
        let mut w =
            lo + (hi - lo) * ((tv - self.y[i].val()) / (self.y[i + 1].val() - self.y[i].val()));
        let f64_pchip = self.to_f64();
        let mut slope = 1.0;
        for _ in 0..40 {
            let (val, der) = f64_pchip.eval_and_deriv(w);
            let diff = val - tv;
            slope = der;
            if diff.abs() <= 1e-15 * (1.0 + tv.abs())
                || (hi - lo) <= 4.0 * f64::EPSILON * (1.0 + w.abs())
            {
                break;
            }
            if diff < 0.0 {
                lo = w;
            } else {
                hi = w;
            }
            let cand = w - diff / der.max(1e-30);
            w = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
        }
        if !w.is_finite() || slope <= 0.0 || !slope.is_finite() {
            return Err(BassMotError::Numerical("PCHIP inversion failed"));
        }
        let mut out = T::from_f64(w);
        let has_derivs = target.has_nonzero_derivative_lanes()
            || self.x.iter().any(|v| v.has_nonzero_derivative_lanes())
            || self.y.iter().any(|v| v.has_nonzero_derivative_lanes());
        if has_derivs {
            ift_lift_scalar(&mut out, slope, |v| Ok(self.eval(v) - target))?;
        }
        if !out.all_lanes_finite() {
            return Err(BassMotError::NonFinite);
        }
        Ok(out)
    }

    fn to_f64(&self) -> HarmonicPchip<f64> {
        HarmonicPchip {
            x: self.x.iter().map(|v| v.val()).collect(),
            y: self.y.iter().map(|v| v.val()).collect(),
            m: self.m.iter().map(|v| v.val()).collect(),
        }
    }
}

// ============================================================================
// Part 1: Stretched-Brownian Bass Local Volatility
// ============================================================================

/// Arbitrage-free marginal specification at a single expiry $T_k > 0$.
#[derive(Clone, Debug, PartialEq)]
pub enum BassMarginalSlice<T: Real = f64> {
    /// Exact lognormal Black-Scholes marginal with flat implied volatility `vol > 0`.
    FlatVol { expiry: T, vol: T },
    /// Smooth eSSVI smile marginal with total variance
    /// $w(k) = \tfrac{1}{2}\big(\theta + \rho\psi k + \sqrt{(\psi k + \rho\theta)^2 + (1-\rho^2)\theta^2}\big)$.
    Essvi { expiry: T, theta: T, rho: T, psi: T },
    /// Model-free implied-volatility strip converted to a $C^1$ strictly convex call spline.
    ImpliedVolStrip {
        expiry: T,
        strikes: Vec<T>,
        implied_vols: Vec<T>,
    },
    /// Model-free undiscounted European call-price strip $C(K) = \mathbb{E}[(S_T - K)^+]$.
    CallPriceStrip {
        expiry: T,
        strikes: Vec<T>,
        call_prices: Vec<T>,
    },
}

impl<T: Real> BassMarginalSlice<T> {
    pub fn expiry(&self) -> T {
        match *self {
            Self::FlatVol { expiry, .. }
            | Self::Essvi { expiry, .. }
            | Self::ImpliedVolStrip { expiry, .. }
            | Self::CallPriceStrip { expiry, .. } => expiry,
        }
    }

    fn has_nonzero_derivs(&self) -> bool {
        match self {
            Self::FlatVol { expiry, vol } => {
                expiry.has_nonzero_derivative_lanes() || vol.has_nonzero_derivative_lanes()
            }
            Self::Essvi {
                expiry,
                theta,
                rho,
                psi,
            } => [expiry, theta, rho, psi]
                .iter()
                .any(|v| v.has_nonzero_derivative_lanes()),
            Self::ImpliedVolStrip {
                expiry,
                strikes,
                implied_vols,
            } => {
                expiry.has_nonzero_derivative_lanes()
                    || strikes.iter().any(|v| v.has_nonzero_derivative_lanes())
                    || implied_vols
                        .iter()
                        .any(|v| v.has_nonzero_derivative_lanes())
            }
            Self::CallPriceStrip {
                expiry,
                strikes,
                call_prices,
            } => {
                expiry.has_nonzero_derivative_lanes()
                    || strikes.iter().any(|v| v.has_nonzero_derivative_lanes())
                    || call_prices.iter().any(|v| v.has_nonzero_derivative_lanes())
            }
        }
    }
}

/// Configuration for the stretched-Brownian Bass local volatility solver.
#[derive(Clone, Debug, PartialEq)]
pub struct BassCalibrationConfig {
    /// Number of normal-quantile grid nodes per slice (odd, >= 11).
    pub grid_size: usize,
    /// Symmetric normal-quantile domain half-width $Z_{\max}$ (typically 4.0..5.0).
    pub z_max: f64,
    /// Order of the probabilists' Gauss–Hermite quadrature rule (>= 17).
    pub quad_order: usize,
    /// Maximum Picard fixed-point warm-up iterations per slice.
    pub max_picard_iters: usize,
    /// Maximum damped Newton polish iterations per slice.
    pub max_newton_iters: usize,
    /// Convergence tolerance on the Bass fixed-point residual $\|\psi - \mathcal{T}(\psi)\|_\infty$.
    pub tolerance: f64,
}

impl Default for BassCalibrationConfig {
    fn default() -> Self {
        Self {
            grid_size: 33,
            z_max: 4.5,
            quad_order: 33,
            max_picard_iters: 80,
            max_newton_iters: 20,
            tolerance: 1e-11,
        }
    }
}

/// Per-slice diagnostics produced during Bass local volatility calibration.
#[derive(Clone, Debug, PartialEq)]
pub struct BassSliceCalibrationDiagnostics<T: Real = f64> {
    pub expiry: T,
    pub fixed_point_residual: f64,
    pub iterations: usize,
    pub max_call_repricing_error: f64,
    pub max_martingale_error: f64,
}

/// Locally and globally capped/floored cliquet contract specification.
///
/// Over reset dates $0 = T_0 < T_1 < \dots < T_M$ with $S_0 = F$, the payoff is
/// $$\Phi(S_{T_1}, \dots, S_{T_M}) = \min\!\Big(C_{\mathrm{glob}},\, \max\!\Big(F_{\mathrm{glob}},\, \sum_{k=1}^M \min\!\big(c_{\mathrm{loc}},\, \max\!\big(f_{\mathrm{loc}},\, S_{T_k}/S_{T_{k-1}} - 1\big)\big)\Big)\Big).$$
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CliquetSpec<T: Real = f64> {
    pub local_floor: T,
    pub local_cap: T,
    pub global_floor: T,
    pub global_cap: T,
}

/// Monte Carlo pricing result from exact Bass Markov simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BassMcResult<T: Real = f64> {
    pub price: T,
    /// Sampling error from antithetic pairs and any final unpaired path.
    pub std_error: f64,
}

#[derive(Clone, Debug)]
enum PreparedMarginal<T: Real> {
    FlatVol {
        forward: T,
        expiry: T,
        vol: T,
    },
    Essvi {
        forward: T,
        expiry: T,
        theta: T,
        rho: T,
        psi: T,
    },
    SchumakerStrip {
        forward: T,
        /// Input strikes and call prices (for diagnostics / convex order checks).
        strikes: Vec<T>,
        call_prices: Vec<T>,
        /// Strictly increasing Schumaker CDF knots `(k, u)` with `2*J - 1` nodes.
        knots_k: Vec<T>,
        knots_u: Vec<T>,
        /// Left power-law exponent $\alpha > 1$ for $K \le K_1$: $P(K) = P_1 (K/K_1)^\alpha$.
        left_alpha: T,
        /// Right exponential decay $\lambda > 0$ for $K \ge K_J$: $C(K) = C_J e^{-\lambda(K - K_J)}$.
        right_lambda: T,
    },
}

fn essvi_w_dw_d2w<T: Real>(theta: T, rho: T, psi: T, k: T) -> (T, T, T) {
    let u = psi * k + rho * theta;
    let one_m_r2 = (T::one() - rho) * (T::one() + rho);
    let r = (u * u + one_m_r2 * theta * theta).sqrt();
    let w = (theta + rho * psi * k + r) * 0.5;
    let dw = psi * 0.5 * (rho + u / r);
    let d2w = (psi * psi * one_m_r2 * theta * theta) / (r * r * r * 2.0);
    (w, dw, d2w)
}

#[inline]
fn essvi_durrleman_g<T: Real>(k: T, w: T, dw: T, d2w: T) -> T {
    let term1 = T::one() - (k * dw) / (w * 2.0);
    term1 * term1 - (dw * dw * 0.25) * (T::one() / w + 0.25) + d2w * 0.5
}

fn essvi_cdf_and_dk<T: Real>(theta: T, rho: T, psi: T, k: T, upper_tail: bool) -> (T, T) {
    let (w, dw, d2w) = essvi_w_dw_d2w(theta, rho, psi, k);
    let s = w.sqrt();
    let z = k / s + s * 0.5; // -d2
    let pdf = z.norm_pdf();
    let val = if upper_tail {
        (-z).norm_cdf() - pdf * (dw / (s * 2.0))
    } else {
        z.norm_cdf() + pdf * (dw / (s * 2.0))
    };
    let g = essvi_durrleman_g(k, w, dw, d2w);
    let dval = (pdf / s) * g * if upper_tail { -1.0 } else { 1.0 };
    (val, dval)
}

impl<T: Real> PreparedMarginal<T> {
    fn from_slice(forward: T, slice: &BassMarginalSlice<T>) -> Result<Self, BassMotError> {
        if !forward.all_lanes_finite() || forward.val() <= 0.0 {
            return Err(BassMotError::InvalidInput(
                "forward must be finite and positive",
            ));
        }
        let expiry = slice.expiry();
        if !expiry.all_lanes_finite() || expiry.val() <= 0.0 {
            return Err(BassMotError::InvalidInput(
                "expiry must be finite and positive",
            ));
        }
        match slice {
            BassMarginalSlice::FlatVol { expiry, vol } => {
                if !vol.all_lanes_finite() || vol.val() <= 0.0 {
                    return Err(BassMotError::InvalidInput(
                        "flat vol must be finite and positive",
                    ));
                }
                Ok(Self::FlatVol {
                    forward,
                    expiry: *expiry,
                    vol: *vol,
                })
            }
            BassMarginalSlice::Essvi {
                expiry,
                theta,
                rho,
                psi,
            } => {
                if ![*theta, *rho, *psi].iter().all(Real::all_lanes_finite) {
                    return Err(BassMotError::NonFinite);
                }
                if theta.val() <= 0.0 || psi.val() <= 0.0 || rho.val().abs() >= 1.0 {
                    return Err(BassMotError::InvalidInput(
                        "eSSVI requires theta > 0, psi > 0, |rho| < 1",
                    ));
                }
                let d = 1.0 + rho.val().abs();
                // Exact Gatheral-Jacquier Rogers-Lee wing bound and SSVI butterfly bound:
                // psi * (1 + |rho|) < 4 and psi^2 * (1 + |rho|) <= 4 * theta.
                if psi.val() * d >= 4.0 || psi.val() * psi.val() * d > 4.0 * theta.val() + 1e-12 {
                    return Err(BassMotError::StaticArbitrageViolation);
                }
                // Check strict Gatheral-Jacquier butterfly density g(k) > 0 across
                // sqrt(theta)-scaled core, vertex bend scale theta/psi, and wide wings.
                let th_v = theta.val();
                let rh_v = rho.val();
                let ps_v = psi.val();
                let check_g = |k: f64| -> Result<(), BassMotError> {
                    let (w, dw, d2w) = essvi_w_dw_d2w(th_v, rh_v, ps_v, k);
                    let g = essvi_durrleman_g(k, w, dw, d2w);
                    if !w.is_finite() || w <= 0.0 || !g.is_finite() || g <= 1e-10 {
                        return Err(BassMotError::StaticArbitrageViolation);
                    }
                    Ok(())
                };
                let s_scale = th_v.sqrt();
                for idx in -80..=80 {
                    check_g((idx as f64) * 0.1 * s_scale)?;
                }
                let k_vertex = -rh_v * th_v / ps_v;
                let bend_scale = th_v / ps_v;
                for idx in -40..=40 {
                    check_g(k_vertex + (idx as f64) * 0.2 * bend_scale)?;
                }
                for idx in -40..=40 {
                    check_g((idx as f64) * 0.25)?;
                }
                Ok(Self::Essvi {
                    forward,
                    expiry: *expiry,
                    theta: *theta,
                    rho: *rho,
                    psi: *psi,
                })
            }
            BassMarginalSlice::ImpliedVolStrip {
                expiry,
                strikes,
                implied_vols,
            } => {
                if strikes.len() < 2 || strikes.len() != implied_vols.len() {
                    return Err(BassMotError::InvalidInput(
                        "implied vol strip requires >= 2 matching strikes and vols",
                    ));
                }
                if strikes
                    .iter()
                    .chain(implied_vols)
                    .any(|v| !v.all_lanes_finite())
                {
                    return Err(BassMotError::NonFinite);
                }
                if implied_vols.iter().any(|v| v.val() <= 0.0) {
                    return Err(BassMotError::InvalidInput("implied vols must be positive"));
                }
                let call_prices: Vec<T> = strikes
                    .iter()
                    .zip(implied_vols)
                    .map(|(&k, &v)| black76_undiscounted(forward, k, v, *expiry, true))
                    .collect();
                Self::build_schumaker(forward, strikes.clone(), call_prices)
            }
            BassMarginalSlice::CallPriceStrip {
                strikes,
                call_prices,
                ..
            } => {
                if strikes.len() < 2 || strikes.len() != call_prices.len() {
                    return Err(BassMotError::InvalidInput(
                        "call strip requires >= 2 matching strikes and prices",
                    ));
                }
                if strikes
                    .iter()
                    .chain(call_prices)
                    .any(|v| !v.all_lanes_finite())
                {
                    return Err(BassMotError::NonFinite);
                }
                Self::build_schumaker(forward, strikes.clone(), call_prices.clone())
            }
        }
    }

    fn build_schumaker(
        forward: T,
        strikes: Vec<T>,
        call_prices: Vec<T>,
    ) -> Result<Self, BassMotError> {
        let j = strikes.len();
        if strikes[0].val() <= 0.0 || strikes.windows(2).any(|w| w[1].val() <= w[0].val()) {
            return Err(BassMotError::InvalidInput(
                "strip strikes must be strictly positive and strictly increasing",
            ));
        }
        for i in 0..j {
            let intrinsic = (forward.val() - strikes[i].val()).max(0.0);
            if call_prices[i].val() <= intrinsic + 1e-14 * forward.val()
                || call_prices[i].val() >= forward.val()
            {
                return Err(BassMotError::StaticArbitrageViolation);
            }
        }
        // Secants s[0] = (C_0 - F) / K_0, s[i] = (C_i - C_{i-1}) / (K_i - K_{i-1}) for i = 1..J.
        let mut s = Vec::with_capacity(j);
        s.push((call_prices[0] - forward) / strikes[0]);
        for i in 0..j - 1 {
            s.push((call_prices[i + 1] - call_prices[i]) / (strikes[i + 1] - strikes[i]));
        }
        if s[0].val() <= -1.0 + 1e-13 || s[j - 1].val() >= -1e-13 {
            return Err(BassMotError::StaticArbitrageViolation);
        }
        if s.windows(2).any(|w| w[1].val() <= w[0].val() + 1e-13) {
            return Err(BassMotError::StaticArbitrageViolation);
        }
        // Strictly increasing nodal derivatives d[i] in (s[i], s[i+1]) for i = 0..J-1.
        // At K_0, use the geometric mean of tail probabilities; at interior strikes,
        // interpolate in logit(1 + s) space so skewed wings produce a smooth bell density.
        let mut d = Vec::with_capacity(j);
        let u0 = ((T::one() + s[0]) * (T::one() + s[1])).sqrt();
        d.push(u0 - T::one());
        for i in 1..j - 1 {
            let h_prev = strikes[i] - strikes[i - 1];
            let h_next = strikes[i + 1] - strikes[i];
            let u_prev = T::one() + s[i];
            let u_next = T::one() + s[i + 1];
            let l_prev = (u_prev / (T::one() - u_prev)).ln();
            let l_next = (u_next / (T::one() - u_next)).ln();
            let l_mid = (h_next * l_prev + h_prev * l_next) / (h_prev + h_next);
            let u_i = T::one() / (T::one() + (-l_mid).exp());
            d.push(u_i - T::one());
        }
        // Right boundary slope in (s[J-1], 0).
        d.push(s[j - 1] * 0.5);
        // Build Schumaker interior knots ensuring C(K_i) == call_prices[i] and exact mean F.
        let mut knots_k = Vec::with_capacity(2 * j - 1);
        let mut knots_u = Vec::with_capacity(2 * j - 1);
        for i in 0..j - 1 {
            let u_i = T::one() + d[i];
            let u_mid = T::one() + s[i + 1];
            let frac = (d[i + 1] - s[i + 1]) / (d[i + 1] - d[i]);
            let k_mid = strikes[i] + frac * (strikes[i + 1] - strikes[i]);
            knots_k.push(strikes[i]);
            knots_u.push(u_i);
            knots_k.push(k_mid);
            knots_u.push(u_mid);
        }
        knots_k.push(strikes[j - 1]);
        knots_u.push(T::one() + d[j - 1]);

        let put_0 = call_prices[0] - (forward - strikes[0]);
        let left_alpha = (strikes[0] * knots_u[0]) / put_0;
        let right_lambda = (T::one() - knots_u[2 * j - 2]) / call_prices[j - 1];
        if left_alpha.val() <= 1.0 || right_lambda.val() <= 0.0 {
            return Err(BassMotError::StaticArbitrageViolation);
        }
        Ok(Self::SchumakerStrip {
            forward,
            strikes,
            call_prices,
            knots_k,
            knots_u,
            left_alpha,
            right_lambda,
        })
    }

    fn to_const_real<U: Real>(&self) -> PreparedMarginal<U> {
        let c = U::from_f64;
        match self {
            Self::FlatVol {
                forward,
                expiry,
                vol,
            } => PreparedMarginal::FlatVol {
                forward: c(forward.val()),
                expiry: c(expiry.val()),
                vol: c(vol.val()),
            },
            Self::Essvi {
                forward,
                expiry,
                theta,
                rho,
                psi,
            } => PreparedMarginal::Essvi {
                forward: c(forward.val()),
                expiry: c(expiry.val()),
                theta: c(theta.val()),
                rho: c(rho.val()),
                psi: c(psi.val()),
            },
            Self::SchumakerStrip {
                forward,
                strikes,
                call_prices,
                knots_k,
                knots_u,
                left_alpha,
                right_lambda,
            } => PreparedMarginal::SchumakerStrip {
                forward: c(forward.val()),
                strikes: strikes.iter().map(|v| c(v.val())).collect(),
                call_prices: call_prices.iter().map(|v| c(v.val())).collect(),
                knots_k: knots_k.iter().map(|v| c(v.val())).collect(),
                knots_u: knots_u.iter().map(|v| c(v.val())).collect(),
                left_alpha: c(left_alpha.val()),
                right_lambda: c(right_lambda.val()),
            },
        }
    }

    /// Evaluates $\ln F_\mu^{-1}(\Phi(\xi))$ cleanly across both tails.
    fn log_quantile(&self, xi: T) -> Result<T, BassMotError> {
        if !xi.all_lanes_finite() {
            return Err(BassMotError::NonFinite);
        }
        match self {
            Self::FlatVol {
                forward,
                expiry,
                vol,
            } => {
                let s = *vol * expiry.sqrt();
                Ok(forward.ln() - s * s * 0.5 + s * xi)
            }
            Self::Essvi {
                forward,
                theta,
                rho,
                psi,
                ..
            } => {
                let upper = xi.val() > 0.0;
                let target_t = if upper {
                    (-xi).norm_cdf()
                } else {
                    xi.norm_cdf()
                };
                let target = target_t.val();
                let (th, rh, ps) = (theta.val(), rho.val(), psi.val());
                let s0 = th.sqrt();
                let mut k = -0.5 * th + s0 * xi.val();
                // Bracket around k using monotone f(k) - target (increasing if !upper, decreasing if upper).
                let eval_diff = |kv: f64| essvi_cdf_and_dk(th, rh, ps, kv, upper).0 - target;
                let mut lo = k - 2.0 * s0.max(0.25);
                let mut hi = k + 2.0 * s0.max(0.25);
                for _ in 0..40 {
                    let fl = eval_diff(lo);
                    if (!upper && fl <= 0.0) || (upper && fl >= 0.0) {
                        break;
                    }
                    lo -= 2.0 * (hi - lo).max(1.0);
                }
                for _ in 0..40 {
                    let fh = eval_diff(hi);
                    if (!upper && fh >= 0.0) || (upper && fh <= 0.0) {
                        break;
                    }
                    hi += 2.0 * (hi - lo).max(1.0);
                }
                let fl_end = eval_diff(lo);
                let fh_end = eval_diff(hi);
                if (!upper && (fl_end > 0.0 || fh_end < 0.0))
                    || (upper && (fl_end < 0.0 || fh_end > 0.0))
                {
                    return Err(BassMotError::StaticArbitrageViolation);
                }
                k = k.clamp(lo, hi);
                let mut slope = if upper { -1.0 } else { 1.0 };
                let mut last_diff = f64::INFINITY;
                for _ in 0..80 {
                    let (w, dw, d2w) = essvi_w_dw_d2w(th, rh, ps, k);
                    let g = essvi_durrleman_g(k, w, dw, d2w);
                    if !w.is_finite() || w <= 0.0 || !g.is_finite() || g <= 0.0 {
                        return Err(BassMotError::StaticArbitrageViolation);
                    }
                    let (fv, df) = essvi_cdf_and_dk(th, rh, ps, k, upper);
                    if !fv.is_finite() || !df.is_finite() {
                        return Err(BassMotError::StaticArbitrageViolation);
                    }
                    let diff = fv - target;
                    slope = df;
                    last_diff = diff;
                    if diff.abs() <= 1e-14 * target.max(1e-16) {
                        break;
                    }
                    if (!upper && diff < 0.0) || (upper && diff > 0.0) {
                        lo = k;
                    } else {
                        hi = k;
                    }
                    // Use log-probability Newton step in deep tails so super-exponential
                    // decay converges in ~6 iterations instead of stalling.
                    let cand = if fv > 0.0 && target > 0.0 && df != 0.0 {
                        k - (fv * (fv / target).ln()) / df
                    } else if df != 0.0 {
                        k - diff / df
                    } else {
                        f64::NAN
                    };
                    k = if cand.is_finite() && cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    };
                }
                let wrong_sign = (!upper && slope <= 0.0) || (upper && slope >= 0.0);
                if !k.is_finite()
                    || !slope.is_finite()
                    || wrong_sign
                    || last_diff.abs() > 1e-11 * target.max(1e-15)
                {
                    return Err(BassMotError::StaticArbitrageViolation);
                }
                let mut kt = T::from_f64(k);
                let has_derivs = [xi, *theta, *rho, *psi]
                    .iter()
                    .any(|v| v.has_nonzero_derivative_lanes());
                if has_derivs {
                    ift_lift_scalar(&mut kt, slope, |v| {
                        Ok(essvi_cdf_and_dk(*theta, *rho, *psi, v, upper).0 - target_t)
                    })?;
                }
                Ok(forward.ln() + kt)
            }
            Self::SchumakerStrip {
                knots_k,
                knots_u,
                left_alpha,
                right_lambda,
                ..
            } => {
                let m = knots_u.len();
                let u_lo = knots_u[0];
                let u_hi = knots_u[m - 1];
                let surv_hi = T::one() - u_hi;
                let (u, surv) = if xi.val() <= 0.0 {
                    let u = xi.norm_cdf();
                    (u, T::one() - u)
                } else {
                    let surv = (-xi).norm_cdf();
                    (T::one() - surv, surv)
                };
                if u.val() <= u_lo.val() {
                    let ratio = (u / u_lo).ln();
                    return Ok(knots_k[0].ln() + ratio / (*left_alpha - 1.0));
                }
                if surv.val() <= surv_hi.val() {
                    let s = knots_k[m - 1] - ((surv / surv_hi).ln()) / *right_lambda;
                    return Ok(s.ln());
                }
                let idx = knots_u
                    .partition_point(|ui| ui.val() <= u.val())
                    .saturating_sub(1)
                    .min(m - 2);
                let frac = (u - knots_u[idx]) / (knots_u[idx + 1] - knots_u[idx]);
                let s = knots_k[idx] + frac * (knots_k[idx + 1] - knots_k[idx]);
                Ok(s.ln())
            }
        }
    }

    /// Evaluates undiscounted European call price $C(K) = \mathbb{E}[(S_T - K)^+]$ in `f64`.
    fn call_price_f64(&self, strike: f64) -> f64 {
        match self {
            Self::FlatVol {
                forward,
                expiry,
                vol,
            } => black76_undiscounted(forward.val(), strike, vol.val(), expiry.val(), true),
            Self::Essvi {
                forward,
                expiry,
                theta,
                rho,
                psi,
            } => {
                let f = forward.val();
                if strike <= 0.0 {
                    return f;
                }
                let k = (strike / f).ln();
                let (w, _, _) = essvi_w_dw_d2w(theta.val(), rho.val(), psi.val(), k);
                let vol = (w / expiry.val()).sqrt();
                black76_undiscounted(f, strike, vol, expiry.val(), true)
            }
            Self::SchumakerStrip {
                forward,
                strikes,
                call_prices,
                knots_k,
                knots_u,
                left_alpha,
                right_lambda,
            } => {
                let f = forward.val();
                if strike <= 0.0 {
                    return f;
                }
                let k0 = strikes[0].val();
                if strike <= k0 {
                    let p0 = call_prices[0].val() - (f - k0);
                    let p = p0 * (strike / k0).powf(left_alpha.val());
                    return (f - strike) + p;
                }
                let j = strikes.len();
                let kj = strikes[j - 1].val();
                if strike >= kj {
                    return call_prices[j - 1].val() * (-right_lambda.val() * (strike - kj)).exp();
                }
                // Integrate 1 - F(x) from strike to K_J plus C(K_J).
                let m = knots_k.len();
                let mut integral = call_prices[j - 1].val();
                for r in (0..m - 1).rev() {
                    let a = knots_k[r].val();
                    let b = knots_k[r + 1].val();
                    if b <= strike {
                        break;
                    }
                    let ua = knots_u[r].val();
                    let ub = knots_u[r + 1].val();
                    if strike <= a {
                        integral += (b - a) * (1.0 - 0.5 * (ua + ub));
                    } else {
                        let u_s = ua + (ub - ua) * ((strike - a) / (b - a));
                        integral += (b - strike) * (1.0 - 0.5 * (u_s + ub));
                        break;
                    }
                }
                integral
            }
        }
    }

    /// Evaluates undiscounted OTM European option price ($P(K)$ for $K < F$, $C(K)$ for $K \ge F$)
    /// in `f64`, avoiding deep-ITM cancellation during convex-order verification.
    fn otm_price_f64(&self, strike: f64) -> f64 {
        match self {
            Self::FlatVol {
                forward,
                expiry,
                vol,
            } => {
                let f = forward.val();
                if strike <= 0.0 {
                    return 0.0;
                }
                black76_undiscounted(f, strike, vol.val(), expiry.val(), strike >= f)
            }
            Self::Essvi {
                forward,
                expiry,
                theta,
                rho,
                psi,
            } => {
                let f = forward.val();
                if strike <= 0.0 {
                    return 0.0;
                }
                let k = (strike / f).ln();
                let (w, _, _) = essvi_w_dw_d2w(theta.val(), rho.val(), psi.val(), k);
                let vol = (w / expiry.val()).sqrt();
                black76_undiscounted(f, strike, vol, expiry.val(), strike >= f)
            }
            Self::SchumakerStrip {
                forward,
                strikes,
                call_prices,
                knots_k,
                knots_u,
                left_alpha,
                ..
            } => {
                let f = forward.val();
                if strike <= 0.0 {
                    return 0.0;
                }
                if strike >= f {
                    return self.call_price_f64(strike);
                }
                let k0 = strikes[0].val();
                let p0 = call_prices[0].val() - (f - k0);
                if strike <= k0 {
                    return p0 * (strike / k0).powf(left_alpha.val());
                }
                let j = strikes.len();
                if strike >= strikes[j - 1].val() {
                    return self.call_price_f64(strike) - (f - strike);
                }
                let mut integral = p0;
                for r in 0..knots_k.len() - 1 {
                    let a = knots_k[r].val();
                    let b = knots_k[r + 1].val();
                    if a >= strike {
                        break;
                    }
                    let ua = knots_u[r].val();
                    let ub = knots_u[r + 1].val();
                    if strike >= b {
                        integral += (b - a) * 0.5 * (ua + ub);
                    } else {
                        let u_s = ua + (ub - ua) * ((strike - a) / (b - a));
                        integral += (strike - a) * 0.5 * (ua + u_s);
                        break;
                    }
                }
                integral
            }
        }
    }

    fn diagnostic_strikes_f64(&self) -> Vec<f64> {
        let mut ks = Vec::new();
        for xi in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
            if let Ok(lk) = self.to_const_real::<f64>().log_quantile(xi) {
                ks.push(lk.exp());
            }
        }
        if let Self::SchumakerStrip { strikes, .. } = self {
            for s in strikes {
                ks.push(s.val());
            }
        }
        ks
    }

    fn convex_order_strikes_f64(&self, z_max: f64) -> Vec<f64> {
        let z_lim = z_max.max(4.5);
        let n_pts = 65usize;
        let m_f64 = self.to_const_real::<f64>();
        let mut ks = Vec::with_capacity(n_pts + 32);
        for i in 0..n_pts {
            let xi = -z_lim + 2.0 * z_lim * (i as f64) / ((n_pts - 1) as f64);
            if let Ok(lk) = m_f64.log_quantile(xi) {
                let k = lk.exp();
                if k.is_finite() && k > 0.0 {
                    ks.push(k);
                }
            }
        }
        if let Self::SchumakerStrip {
            strikes, knots_k, ..
        } = self
        {
            for s in strikes.iter().chain(knots_k) {
                ks.push(s.val());
            }
        }
        ks
    }
}

fn verify_strict_convex_order<T: Real>(
    prev: &PreparedMarginal<T>,
    curr: &PreparedMarginal<T>,
    forward: f64,
    z_max: f64,
) -> Result<(), BassMotError> {
    match (prev, curr) {
        (
            PreparedMarginal::FlatVol {
                expiry: t0,
                vol: v0,
                ..
            },
            PreparedMarginal::FlatVol {
                expiry: t1,
                vol: v1,
                ..
            },
        ) => {
            if v1.val() * v1.val() * t1.val() <= v0.val() * v0.val() * t0.val() + 1e-15 {
                return Err(BassMotError::ConvexOrderViolation);
            }
        }
        (
            PreparedMarginal::Essvi {
                theta: th0,
                rho: r0,
                psi: p0,
                ..
            },
            PreparedMarginal::Essvi {
                theta: th1,
                rho: r1,
                psi: p1,
                ..
            },
        ) => {
            // Asymptotic wing total-variance slopes must be non-decreasing in both wings.
            let right0 = p0.val() * (1.0 + r0.val());
            let right1 = p1.val() * (1.0 + r1.val());
            let left0 = p0.val() * (1.0 - r0.val());
            let left1 = p1.val() * (1.0 - r1.val());
            if right1 + 1e-12 < right0 || left1 + 1e-12 < left0 {
                return Err(BassMotError::ConvexOrderViolation);
            }
            // Direct total-variance comparison across scaled core and wide log-moneyness wings.
            let s_scale = th0.val().sqrt().max(th1.val().sqrt());
            for idx in -80..=80 {
                let k = (idx as f64) * 0.1 * s_scale;
                let w0 = essvi_w_dw_d2w(th0.val(), r0.val(), p0.val(), k).0;
                let w1 = essvi_w_dw_d2w(th1.val(), r1.val(), p1.val(), k).0;
                if w1 <= w0 + 1e-15 * w1.max(1e-15) {
                    return Err(BassMotError::ConvexOrderViolation);
                }
            }
            for idx in -40..=40 {
                let k = (idx as f64) * 0.25;
                let w0 = essvi_w_dw_d2w(th0.val(), r0.val(), p0.val(), k).0;
                let w1 = essvi_w_dw_d2w(th1.val(), r1.val(), p1.val(), k).0;
                if w1 <= w0 + 1e-15 * w1.max(1e-15) {
                    return Err(BassMotError::ConvexOrderViolation);
                }
            }
        }
        (
            PreparedMarginal::SchumakerStrip {
                left_alpha: a0,
                right_lambda: l0,
                ..
            },
            PreparedMarginal::SchumakerStrip {
                left_alpha: a1,
                right_lambda: l1,
                ..
            },
        ) if a1.val() > a0.val() + 1e-12 || l1.val() > l0.val() + 1e-12 => {
            return Err(BassMotError::ConvexOrderViolation);
        }
        _ => {}
    }

    let atm_prev = prev.call_price_f64(forward);
    let atm_curr = curr.call_price_f64(forward);
    if atm_curr <= atm_prev + 1e-13 * forward {
        return Err(BassMotError::ConvexOrderViolation);
    }

    let mut test_strikes = prev.convex_order_strikes_f64(z_max);
    test_strikes.extend(curr.convex_order_strikes_f64(z_max));
    for s in test_strikes {
        if !s.is_finite() || s <= 0.0 {
            continue;
        }
        let o_prev = prev.otm_price_f64(s);
        let o_curr = curr.otm_price_f64(s);
        if o_curr < o_prev || (o_curr > 0.0 && o_curr <= o_prev + 1e-15 * o_curr) {
            return Err(BassMotError::ConvexOrderViolation);
        }
    }
    Ok(())
}

/// Evaluates $\Phi^{-1}(F_{W_{T_k}}(w))$ using Gauss-Hermite convolution of $\psi_{k-1}$
/// with $\mathcal{N}(0, \Delta t_k)$, switching automatically between the two dual
/// convolution forms depending on $\mathrm{Std}(\psi(Z_0)) / \sqrt{\Delta t_k}$.
fn bass_normal_score<T: Real>(
    psi_pchip: &HarmonicPchip<T>,
    w: T,
    sqrt_dt: T,
    use_inverse_form: bool,
    gh_nodes: &[f64],
    gh_weights: &[f64],
) -> Result<T, BassMotError> {
    let upper = w.val() > 0.0;
    let mut prob = T::zero();
    if !use_inverse_form {
        for (&z, &wt) in gh_nodes.iter().zip(gh_weights) {
            let psi_z = psi_pchip.eval(T::from_f64(z));
            let arg = if upper {
                (psi_z - w) / sqrt_dt
            } else {
                (w - psi_z) / sqrt_dt
            };
            prob += arg.norm_cdf() * wt;
        }
    } else {
        for (&z, &wt) in gh_nodes.iter().zip(gh_weights) {
            let shifted = w + sqrt_dt * z;
            let inv = psi_pchip.invert(shifted)?;
            let arg = if upper { -inv } else { inv };
            prob += arg.norm_cdf() * wt;
        }
    }
    if !prob.all_lanes_finite() || prob.val() <= 0.0 || prob.val() >= 1.0 {
        return Err(BassMotError::Numerical(
            "Bass convolution probability left (0, 1)",
        ));
    }
    let xi = try_inv_norm_cdf(prob).map_err(|_| BassMotError::Numerical("inv_norm_cdf failed"))?;
    Ok(if upper { -xi } else { xi })
}

/// Computes the small-$\tau$ heat-kernel Taylor cutoff for a PCHIP log-spot map.
fn heat_kernel_tau_switch<T: Real>(log_f: &HarmonicPchip<T>) -> f64 {
    let h_min = log_f
        .x
        .windows(2)
        .map(|w| w[1].val() - w[0].val())
        .fold(f64::INFINITY, f64::min)
        .max(1e-12);
    let s_max = log_f
        .m
        .iter()
        .map(|v| v.val().abs())
        .fold(0.0_f64, f64::max);
    let inv_scale = (1.0 / h_min).max(s_max).max(1e-12);
    (1e-4 / (inv_scale * inv_scale)).min(1e-4)
}

/// Evaluates $\ln(K_\tau * f_k)(w)$ and its exact $w$-derivative $\partial_w \ln(K_\tau * f_k)(w)$
/// from the monotone PCHIP representation of $\ln f_k$.
///
/// For small $\tau = T_k - t$ (including $\tau = 0$), uses the exact smooth heat-equation
/// Taylor series in $\tau$ (free of $\sqrt{\tau}$ singularities so `Dual`, `Dual2`, and
/// `TapeVar` remain exact down to $\tau = 0$).
fn heat_kernel_log_spot_and_vol<T: Real>(
    log_f: &HarmonicPchip<T>,
    w: T,
    tau: T,
    gh_nodes: &[f64],
    gh_weights: &[f64],
) -> Result<(T, T), BassMotError> {
    let tau_switch = heat_kernel_tau_switch(log_f);
    if tau.val() <= tau_switch {
        let (y0, y1, y2, y3) = log_f.eval_jet3(w);
        // Taylor coefficients c[k] of exp(y1 u + (y2/2) u^2 + (y3/6) u^3) = sum c[k] u^k,
        // where k * c[k] = y1 * c[k-1] + y2 * c[k-2] + (y3/2) * c[k-3].
        let mut c = [T::zero(); 10];
        c[0] = T::one();
        c[1] = y1;
        for k in 2..10 {
            let mut s = y1 * c[k - 1] + y2 * c[k - 2];
            if k >= 3 {
                s += y3 * c[k - 3] * 0.5;
            }
            c[k] = s / (k as f64);
        }
        let mut a = T::zero();
        let mut b = T::zero();
        let mut tau_pow = T::one();
        let mut odd_dfact = 1.0_f64;
        for n in 0..5 {
            a += c[2 * n] * (tau_pow * odd_dfact);
            let next_dfact = odd_dfact * ((2 * n + 1) as f64);
            b += c[2 * n + 1] * (tau_pow * next_dfact);
            tau_pow *= tau;
            odd_dfact = next_dfact;
        }
        if !a.all_lanes_finite() || a.val() <= 0.0 || !b.all_lanes_finite() {
            return Err(BassMotError::NonFinite);
        }
        return Ok((y0 + a.ln(), b / a));
    }
    let sqrt_tau = tau.sqrt();
    let mut vals = Vec::with_capacity(gh_nodes.len());
    let mut ders = Vec::with_capacity(gh_nodes.len());
    let mut max_v = f64::NEG_INFINITY;
    for &z in gh_nodes {
        let (v, d) = log_f.eval_and_deriv(w + sqrt_tau * z);
        if v.val() > max_v {
            max_v = v.val();
        }
        vals.push(v);
        ders.push(d);
    }
    if !max_v.is_finite() {
        return Err(BassMotError::NonFinite);
    }
    let mut sum = T::zero();
    let mut dsum = T::zero();
    for ((v, d), &wt) in vals.into_iter().zip(ders).zip(gh_weights) {
        let e = (v - max_v).exp() * wt;
        sum += e;
        dsum += e * d;
    }
    if !sum.all_lanes_finite() || sum.val() <= 0.0 || !dsum.all_lanes_finite() {
        return Err(BassMotError::NonFinite);
    }
    Ok((sum.ln() + max_v, dsum / sum))
}

fn invert_log_g<T: Real>(
    log_f: &HarmonicPchip<T>,
    target_log_s: T,
    w_guess: f64,
    tau: T,
    gh_nodes: &[f64],
    gh_weights: &[f64],
) -> Result<T, BassMotError> {
    let tv = target_log_s.val();
    let tau_f64 = tau.val();
    let log_f_f64 = log_f.to_f64();
    let eval_f64 = |wv: f64| -> Result<(f64, f64), BassMotError> {
        heat_kernel_log_spot_and_vol(&log_f_f64, wv, tau_f64, gh_nodes, gh_weights)
    };
    let mut w = w_guess;
    let mut lo = w - 1.0;
    let mut hi = w + 1.0;
    for _ in 0..32 {
        if eval_f64(lo)?.0 <= tv {
            break;
        }
        lo -= 2.0 * (hi - lo);
    }
    for _ in 0..32 {
        if eval_f64(hi)?.0 >= tv {
            break;
        }
        hi += 2.0 * (hi - lo);
    }
    w = w.clamp(lo, hi);
    let mut slope = 1.0;
    for _ in 0..40 {
        let (val, der) = eval_f64(w)?;
        let diff = val - tv;
        slope = der;
        if diff.abs() <= 1e-14 * (1.0 + tv.abs()) {
            break;
        }
        if diff < 0.0 {
            lo = w;
        } else {
            hi = w;
        }
        let cand = w - diff / der.max(1e-30);
        w = if cand.is_finite() && cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }
    if !w.is_finite() || slope <= 0.0 || !slope.is_finite() {
        return Err(BassMotError::Numerical("heat-kernel spot inversion failed"));
    }
    let mut wt = T::from_f64(w);
    let has_derivs = target_log_s.has_nonzero_derivative_lanes()
        || tau.has_nonzero_derivative_lanes()
        || log_f.x.iter().any(|v| v.has_nonzero_derivative_lanes())
        || log_f.y.iter().any(|v| v.has_nonzero_derivative_lanes());
    if has_derivs {
        ift_lift_scalar(&mut wt, slope, |v| {
            Ok(heat_kernel_log_spot_and_vol(log_f, v, tau, gh_nodes, gh_weights)?.0 - target_log_s)
        })?;
    }
    if !wt.all_lanes_finite() {
        return Err(BassMotError::NonFinite);
    }
    Ok(wt)
}

fn marginal_log_variance<T: Real>(
    marg: &PreparedMarginal<T>,
    forward: T,
    gh_nodes: &[f64],
    gh_weights: &[f64],
) -> Result<T, BassMotError> {
    let mut e_log_s = T::zero();
    for (&z, &wt) in gh_nodes.iter().zip(gh_weights) {
        e_log_s += marg.log_quantile(T::from_f64(z))? * wt;
    }
    let v = (forward.ln() - e_log_s) * 2.0;
    if v.val() <= 1e-16 {
        Ok(T::from_f64(1e-16))
    } else {
        Ok(v)
    }
}

fn psi_std_and_w_bounds(
    psi: &[f64],
    z_grid: &[f64],
    z_max: f64,
    dt: f64,
    gh_nodes: &[f64],
    gh_weights: &[f64],
) -> Result<(f64, f64, f64), BassMotError> {
    let pchip = HarmonicPchip::try_new(z_grid.to_vec(), psi.to_vec())?;
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (&z, &wt) in gh_nodes.iter().zip(gh_weights) {
        let v = pchip.eval(z);
        mean += wt * v;
        m2 += wt * v * v;
    }
    let psi_std = (m2 - mean * mean).max(0.0).sqrt();
    let a_neg = psi[0].abs() / z_max;
    let a_pos = psi[psi.len() - 1].abs() / z_max;
    let sigma_core = (psi_std * psi_std + dt).sqrt();
    let sigma_neg = (a_neg * a_neg + dt).sqrt().max(0.5 * sigma_core);
    let sigma_pos = (a_pos * a_pos + dt).sqrt().max(0.5 * sigma_core);
    let raw_neg = (z_max + 1.8) * sigma_neg;
    let raw_pos = (z_max + 1.8) * sigma_pos;
    Ok((psi_std, raw_neg, raw_pos))
}

struct BassSliceContext<'a, T: Real> {
    z_grid: &'a [f64],
    w_grid: &'a [T],
    y_prev: &'a [T],
    marg_curr: &'a PreparedMarginal<T>,
    dt: T,
    sqrt_dt: T,
    use_inverse_form: bool,
    gh_nodes: &'a [f64],
    gh_weights: &'a [f64],
}

impl<T: Real> BassSliceContext<'_, T> {
    /// Applies one step of the centered Bass fixed-point operator $\mathcal{T}(\psi)$,
    /// returning `(T(psi), log_f_nodes)`.
    fn fixed_point_map(&self, psi: &[T]) -> Result<(Vec<T>, Vec<T>), BassMotError> {
        let z_nodes: Vec<T> = self.z_grid.iter().map(|&z| T::from_f64(z)).collect();
        let psi_pchip = HarmonicPchip::try_new(z_nodes, psi.to_vec())?;
        let mut log_f_nodes = Vec::with_capacity(self.w_grid.len());
        for &w in self.w_grid {
            let xi = bass_normal_score(
                &psi_pchip,
                w,
                self.sqrt_dt,
                self.use_inverse_form,
                self.gh_nodes,
                self.gh_weights,
            )?;
            log_f_nodes.push(self.marg_curr.log_quantile(xi)?);
        }
        let log_f_pchip = HarmonicPchip::try_new(self.w_grid.to_vec(), log_f_nodes.clone())?;
        let mut raw = Vec::with_capacity(self.z_grid.len());
        for (i, &y_target) in self.y_prev.iter().enumerate() {
            let w_hat = invert_log_g(
                &log_f_pchip,
                y_target,
                psi[i].val(),
                self.dt,
                self.gh_nodes,
                self.gh_weights,
            )?;
            raw.push(w_hat);
        }
        let mid = self.z_grid.len() / 2;
        let shift = raw[mid];
        let mapped = raw.into_iter().map(|v| v - shift).collect();
        Ok((mapped, log_f_nodes))
    }

    fn residual(&self, psi: &[T]) -> Result<Vec<T>, BassMotError> {
        let (mapped, _) = self.fixed_point_map(psi)?;
        Ok(psi.iter().zip(mapped).map(|(&p, m)| p - m).collect())
    }
}

fn bass_residual_jacobian(
    ctx_f64: &BassSliceContext<'_, f64>,
    psi: &[f64],
) -> Result<DMatrix<f64>, BassMotError> {
    let n = psi.len();
    let w_dual: Vec<Dual<1>> = ctx_f64
        .w_grid
        .iter()
        .map(|&v| Dual::from_value(v))
        .collect();
    let y_dual: Vec<Dual<1>> = ctx_f64
        .y_prev
        .iter()
        .map(|&v| Dual::from_value(v))
        .collect();
    let marg_dual = ctx_f64.marg_curr.to_const_real::<Dual<1>>();
    let ctx_dual = BassSliceContext {
        z_grid: ctx_f64.z_grid,
        w_grid: &w_dual,
        y_prev: &y_dual,
        marg_curr: &marg_dual,
        dt: Dual::from_value(ctx_f64.dt),
        sqrt_dt: Dual::from_value(ctx_f64.sqrt_dt),
        use_inverse_form: ctx_f64.use_inverse_form,
        gh_nodes: ctx_f64.gh_nodes,
        gh_weights: ctx_f64.gh_weights,
    };
    let mut jac = DMatrix::zeros(n, n);
    let mut psi_d: Vec<Dual<1>> = psi.iter().map(|&v| Dual::from_value(v)).collect();
    for j in 0..n {
        psi_d[j] = Dual::variable(psi[j], 0);
        let r = ctx_dual.residual(&psi_d)?;
        for i in 0..n {
            if !r[i].d[0].is_finite() {
                return Err(BassMotError::NonFinite);
            }
            jac[(i, j)] = r[i].d[0];
        }
        psi_d[j] = Dual::from_value(psi[j]);
    }
    Ok(jac)
}

/// Fixed PCHIP-knot-aligned segment partition and precomputed Gaussian integrals
/// on `[z_lo, z_hi]` so conditional expectations and kink-split call/put integrals
/// share the exact same $C^\infty$ piecewise partition with zero seam jump.
struct KnotAlignedPartition<U: Real> {
    knots: Vec<f64>,
    seg_spot: Vec<U>,
    seg_phi: Vec<f64>,
    cond_mean: U,
}

impl<U: Real> KnotAlignedPartition<U> {
    fn build(
        knots: Vec<f64>,
        gl_nodes: &[f64],
        gl_weights: &[f64],
        mut spot_at: impl FnMut(U) -> U,
    ) -> Self {
        let m = knots.len() - 1;
        let mut seg_spot = Vec::with_capacity(m);
        let mut seg_phi = Vec::with_capacity(m);
        let mut cond_mean = U::zero();
        for s in 0..m {
            let a = knots[s];
            let b = knots[s + 1];
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            let mut spot_acc = U::zero();
            let mut phi_acc = 0.0_f64;
            for (&xn, &wn) in gl_nodes.iter().zip(gl_weights) {
                let z = mid + half * xn;
                let phi_w = z.norm_pdf() * wn;
                spot_acc += spot_at(U::from_f64(z)) * phi_w;
                phi_acc += phi_w;
            }
            let s_val = spot_acc * half;
            cond_mean += s_val;
            seg_spot.push(s_val);
            seg_phi.push(phi_acc * half);
        }
        Self {
            knots,
            seg_spot,
            seg_phi,
            cond_mean,
        }
    }

    fn put_integral(
        &self,
        z_star: U,
        strike: U,
        gl_nodes: &[f64],
        gl_weights: &[f64],
        mut spot_at: impl FnMut(U) -> U,
    ) -> U {
        let zv = z_star.val();
        let idx = self
            .knots
            .partition_point(|&x| x < zv)
            .saturating_sub(1)
            .min(self.seg_spot.len() - 1);
        let mut spot_left = U::zero();
        let mut phi_left = 0.0_f64;
        for s in 0..idx {
            spot_left += self.seg_spot[s];
            phi_left += self.seg_phi[s];
        }
        let a = U::from_f64(self.knots[idx]);
        let mid = (a + z_star) * 0.5;
        let half = (z_star - a) * 0.5;
        let mut split_acc = U::zero();
        for (&xn, &wn) in gl_nodes.iter().zip(gl_weights) {
            let z = mid + half * xn;
            split_acc += (strike - spot_at(z)) * (z.norm_pdf() * wn);
        }
        (strike * phi_left - spot_left) + split_acc * half
    }

    fn call_value(
        &self,
        z_star: U,
        strike: U,
        gl_nodes: &[f64],
        gl_weights: &[f64],
        mut spot_at: impl FnMut(U) -> U,
    ) -> U {
        let zv = z_star.val();
        let z_lo = self.knots[0];
        let z_hi = self.knots[self.knots.len() - 1];
        if zv >= z_hi {
            return U::zero();
        }
        if zv <= z_lo {
            return self.cond_mean - strike;
        }
        if zv >= 0.0 {
            let idx = self
                .knots
                .partition_point(|&x| x <= zv)
                .saturating_sub(1)
                .min(self.seg_spot.len() - 1);
            let b = U::from_f64(self.knots[idx + 1]);
            let mid = (z_star + b) * 0.5;
            let half = (b - z_star) * 0.5;
            let mut split_acc = U::zero();
            for (&xn, &wn) in gl_nodes.iter().zip(gl_weights) {
                let z = mid + half * xn;
                split_acc += (spot_at(z) - strike) * (z.norm_pdf() * wn);
            }
            let mut spot_right = U::zero();
            let mut phi_right = 0.0_f64;
            for s in (idx + 1)..self.seg_spot.len() {
                spot_right += self.seg_spot[s];
                phi_right += self.seg_phi[s];
            }
            split_acc * half + (spot_right - strike * phi_right)
        } else {
            (self.cond_mean - strike)
                + self.put_integral(z_star, strike, gl_nodes, gl_weights, spot_at)
        }
    }

    fn put_value(
        &self,
        z_star: U,
        strike: U,
        gl_nodes: &[f64],
        gl_weights: &[f64],
        spot_at: impl FnMut(U) -> U,
    ) -> U {
        let zv = z_star.val();
        let z_lo = self.knots[0];
        let z_hi = self.knots[self.knots.len() - 1];
        if zv <= z_lo {
            return U::zero();
        }
        if zv >= z_hi {
            return strike - self.cond_mean;
        }
        if zv < 0.0 {
            self.put_integral(z_star, strike, gl_nodes, gl_weights, spot_at)
        } else {
            self.call_value(z_star, strike, gl_nodes, gl_weights, spot_at)
                + (strike - self.cond_mean)
        }
    }
}

#[derive(Clone, Debug)]
struct CalibratedBassSlice<T: Real> {
    expiry: T,
    dt: T,
    /// Variance-scale quadrature branch: `true` when $\mathrm{Std}(\psi(Z_0)) > \sqrt{\Delta t}$.
    use_z0_split: bool,
    /// `None` for slice 0 ($T_0 = 0, \alpha_0 = \delta_0$), `Some(psi)` for slice $k \ge 1$.
    psi_pchip: Option<HarmonicPchip<T>>,
    log_f_pchip: HarmonicPchip<T>,
}

/// Calibrated continuous-time stretched-Brownian Bass local volatility surface.
#[derive(Clone, Debug)]
pub struct BassLocalVolSurface<T: Real = f64> {
    forward: T,
    expiries: Vec<T>,
    quad_nodes: Vec<f64>,
    quad_weights: Vec<f64>,
    slices: Vec<CalibratedBassSlice<T>>,
    diagnostics: Vec<BassSliceCalibrationDiagnostics<T>>,
}

impl<T: Real> BassLocalVolSurface<T> {
    /// Calibrates a multi-slice stretched-Brownian Bass local volatility surface
    /// to $M \ge 2$ arbitrage-free marginal slices in strict convex order.
    ///
    /// Wrapped in [`TapeScope::rollback_on_err`] so error paths leave reverse tapes untouched.
    pub fn calibrate(
        forward: T,
        slices: &[BassMarginalSlice<T>],
        config: &BassCalibrationConfig,
    ) -> Result<Self, BassMotError> {
        TapeScope::rollback_on_err(|| Self::calibrate_inner(forward, slices, config))
    }

    fn calibrate_inner(
        forward: T,
        slices: &[BassMarginalSlice<T>],
        config: &BassCalibrationConfig,
    ) -> Result<Self, BassMotError> {
        if slices.len() < 2 {
            return Err(BassMotError::InvalidInput(
                "Bass calibration requires at least two maturity slices",
            ));
        }
        if config.grid_size < 11
            || config.grid_size % 2 == 0
            || !config.z_max.is_finite()
            || config.z_max < 3.0
            || config.quad_order < 17
            || !config.tolerance.is_finite()
            || config.tolerance <= 0.0
        {
            return Err(BassMotError::InvalidInput(
                "invalid Bass calibration config",
            ));
        }
        let prepared: Vec<PreparedMarginal<T>> = slices
            .iter()
            .map(|s| PreparedMarginal::from_slice(forward, s))
            .collect::<Result<Vec<_>, _>>()?;
        let expiries: Vec<T> = slices.iter().map(BassMarginalSlice::expiry).collect();
        if expiries.windows(2).any(|w| w[1].val() <= w[0].val()) {
            return Err(BassMotError::InvalidInput(
                "slice expiries must be strictly increasing",
            ));
        }
        // Verify strict convex order across every consecutive marginal pair.
        for k in 1..prepared.len() {
            verify_strict_convex_order(
                &prepared[k - 1],
                &prepared[k],
                forward.val(),
                config.z_max,
            )?;
        }

        let n = config.grid_size;
        let z_grid: Vec<f64> = (0..n)
            .map(|i| -config.z_max + 2.0 * config.z_max * (i as f64) / ((n - 1) as f64))
            .collect();
        let gh = probabilist_gauss_hermite(config.quad_order)
            .map_err(|_| BassMotError::Numerical("Gauss-Hermite quadrature build failed"))?;
        let gh_nodes = gh.nodes().to_vec();
        let gh_weights = gh.weights().to_vec();
        let any_derivs = forward.has_nonzero_derivative_lanes()
            || slices.iter().any(BassMarginalSlice::has_nonzero_derivs);

        let mut calibrated = Vec::with_capacity(slices.len());
        let mut diagnostics = Vec::with_capacity(slices.len());

        // Slice 0: [0, T_1], alpha_0 = delta_0, f_1(w) = q_1(w / sqrt(T_1)).
        let t1 = expiries[0];
        let nw = 4 * n - 3;
        let sqrt_t1 = t1.sqrt();
        let w1_max_t = sqrt_t1 * (config.z_max + 1.8);
        let w1_grid: Vec<T> = (0..nw)
            .map(|j| w1_max_t * (-1.0 + 2.0 * (j as f64) / ((nw - 1) as f64)))
            .collect();
        let mut log_f1_nodes = Vec::with_capacity(nw);
        for &w in &w1_grid {
            log_f1_nodes.push(prepared[0].log_quantile(w / sqrt_t1)?);
        }
        let log_f1_pchip = HarmonicPchip::try_new(w1_grid, log_f1_nodes)?;
        calibrated.push(CalibratedBassSlice {
            expiry: t1,
            dt: t1,
            use_z0_split: false,
            psi_pchip: None,
            log_f_pchip: log_f1_pchip,
        });
        diagnostics.push(BassSliceCalibrationDiagnostics {
            expiry: t1,
            fixed_point_residual: 0.0,
            iterations: 0,
            max_call_repricing_error: 0.0,
            max_martingale_error: 0.0,
        });

        // Slices k = 1..M: Bass fixed-point iteration + damped Newton polish + IFT AD lift.
        for k in 1..slices.len() {
            let t_prev = expiries[k - 1];
            let t_curr = expiries[k];
            let dt = t_curr - t_prev;
            let dt_f64 = dt.val();
            let sqrt_dt_f64 = dt_f64.sqrt();

            let marg_prev_f64 = prepared[k - 1].to_const_real::<f64>();
            let marg_curr_f64 = prepared[k].to_const_real::<f64>();
            let y_prev_f64: Vec<f64> = z_grid
                .iter()
                .map(|&z| marg_prev_f64.log_quantile(z))
                .collect::<Result<Vec<_>, _>>()?;

            // Estimate variance-scaled initial stretching map psi_0(z) = alpha_0 * z
            // from exact log-contract variances v_log = 2 * (ln F - E[ln S]), and snap
            // the W_{T_k} scale to clean power-of-2 octaves so w_grid adapts across all
            // variance regimes (both expanding and shrinking) without jittering under
            // small parameter perturbations.
            let v_prev =
                marginal_log_variance(&marg_prev_f64, forward.val(), &gh_nodes, &gh_weights)?;
            let v_curr =
                marginal_log_variance(&marg_curr_f64, forward.val(), &gh_nodes, &gh_weights)?;
            let dv = (v_curr - v_prev).max(1e-14 * v_curr);
            let alpha0 = (dt_f64 * v_prev / dv).sqrt();
            let sigma_w0 = (dt_f64 * v_curr / dv).sqrt();
            let mut psi_f64: Vec<f64> = z_grid.iter().map(|&z| z * alpha0).collect();

            let snap_octave = |s: f64| -> f64 { 2.0_f64.powf(s.max(1e-12).log2().ceil()) };
            let (init_psi_std, _, _) = psi_std_and_w_bounds(
                &psi_f64,
                &z_grid,
                config.z_max,
                dt_f64,
                &gh_nodes,
                &gh_weights,
            )?;
            let mut use_inverse_form = init_psi_std > sqrt_dt_f64;
            let mut w_max = (config.z_max + 1.5) * snap_octave(sigma_w0);
            let make_w_grid_f64 = |wm: f64| -> Vec<f64> {
                (0..nw)
                    .map(|j| -wm + 2.0 * wm * (j as f64) / ((nw - 1) as f64))
                    .collect()
            };
            let mut w_grid = make_w_grid_f64(w_max);

            let mut iters = 0usize;
            let mut stable_grid_iters = 0usize;
            // Phase 1: contractive Picard warm-up with dynamic variance-scale switching
            // and bidirectional (expand/shrink) octave-snapped w_grid adaptation.
            for iter in 0..config.max_picard_iters {
                let ctx_f64 = BassSliceContext {
                    z_grid: &z_grid,
                    w_grid: &w_grid,
                    y_prev: &y_prev_f64,
                    marg_curr: &marg_curr_f64,
                    dt: dt_f64,
                    sqrt_dt: sqrt_dt_f64,
                    use_inverse_form,
                    gh_nodes: &gh_nodes,
                    gh_weights: &gh_weights,
                };
                let (next_psi, _) = ctx_f64.fixed_point_map(&psi_f64)?;
                let picard_norm = psi_f64
                    .iter()
                    .zip(&next_psi)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                psi_f64 = next_psi;
                iters = iter + 1;

                let mut grid_or_mode_changed = false;
                if iter < config.max_picard_iters / 2 {
                    let (psi_std, raw_neg, raw_pos) = psi_std_and_w_bounds(
                        &psi_f64,
                        &z_grid,
                        config.z_max,
                        dt_f64,
                        &gh_nodes,
                        &gh_weights,
                    )?;
                    let want_inv = if use_inverse_form {
                        psi_std >= 0.95 * sqrt_dt_f64
                    } else {
                        psi_std > 1.05 * sqrt_dt_f64
                    };
                    if want_inv != use_inverse_form {
                        use_inverse_form = want_inv;
                        grid_or_mode_changed = true;
                    }
                    let raw_max = raw_neg.max(raw_pos);
                    let sigma_eff = raw_max / (config.z_max + 1.8);
                    let need_expand = raw_max > 1.15 * w_max;
                    let need_shrink = raw_max < 0.40 * w_max;
                    if need_expand || need_shrink {
                        let new_wm = (config.z_max + 1.5) * snap_octave(sigma_eff);
                        if (new_wm - w_max).abs() > 1e-12 * w_max {
                            w_max = new_wm;
                            w_grid = make_w_grid_f64(w_max);
                            grid_or_mode_changed = true;
                        }
                    }
                }
                if grid_or_mode_changed {
                    stable_grid_iters = 0;
                } else {
                    stable_grid_iters += 1;
                }
                let picard_handoff = if config.max_newton_iters > 0 {
                    (config.tolerance * 100.0).max(1e-7)
                } else {
                    config.tolerance
                };
                if picard_norm <= picard_handoff && stable_grid_iters >= 3 {
                    break;
                }
                if picard_norm <= config.tolerance && stable_grid_iters >= 1 {
                    break;
                }
            }

            // Phase 2: damped Newton polish on frozen w_grid for quadratic convergence.
            let ctx_f64 = BassSliceContext {
                z_grid: &z_grid,
                w_grid: &w_grid,
                y_prev: &y_prev_f64,
                marg_curr: &marg_curr_f64,
                dt: dt_f64,
                sqrt_dt: sqrt_dt_f64,
                use_inverse_form,
                gh_nodes: &gh_nodes,
                gh_weights: &gh_weights,
            };
            let mut r_vec = ctx_f64.residual(&psi_f64)?;
            let mut res_norm = r_vec.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            for _ in 0..config.max_newton_iters {
                if res_norm <= config.tolerance {
                    break;
                }
                let jac = bass_residual_jacobian(&ctx_f64, &psi_f64)?;
                let rhs = DVector::from_column_slice(&r_vec);
                let step_vec = jac
                    .lu()
                    .solve(&rhs)
                    .ok_or(BassMotError::Numerical("singular Bass Newton Jacobian"))?;
                let mut alpha = 1.0;
                let mut accepted = false;
                for _ in 0..12 {
                    let cand: Vec<f64> = psi_f64
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| p - alpha * step_vec[i])
                        .collect();
                    if cand.windows(2).all(|w| w[1] > w[0])
                        && let Ok(r_cand) = ctx_f64.residual(&cand)
                    {
                        let cand_norm = r_cand.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                        if cand_norm < res_norm {
                            psi_f64 = cand;
                            r_vec = r_cand;
                            res_norm = cand_norm;
                            accepted = true;
                            break;
                        }
                    }
                    alpha *= 0.5;
                }
                iters += 1;
                if !accepted {
                    break;
                }
            }
            if res_norm > config.tolerance.max(1e-12) {
                return Err(BassMotError::NotConverged);
            }

            // Phase 3: Implicit-Function-Theorem AD lift of converged psi* in <T: Real>.
            let w_grid_t: Vec<T> = w_grid.iter().map(|&w| T::from_f64(w)).collect();
            let y_prev_t: Vec<T> = z_grid
                .iter()
                .map(|&z| prepared[k - 1].log_quantile(T::from_f64(z)))
                .collect::<Result<Vec<_>, _>>()?;
            let ctx_t = BassSliceContext {
                z_grid: &z_grid,
                w_grid: &w_grid_t,
                y_prev: &y_prev_t,
                marg_curr: &prepared[k],
                dt,
                sqrt_dt: dt.sqrt(),
                use_inverse_form,
                gh_nodes: &gh_nodes,
                gh_weights: &gh_weights,
            };
            let mut psi_t: Vec<T> = psi_f64.iter().map(|&v| T::from_f64(v)).collect();
            if any_derivs {
                let jac = bass_residual_jacobian(&ctx_f64, &psi_f64)?;
                let svd = jac.svd(true, true);
                let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
                let s_min = svd
                    .singular_values
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                if !s_max.is_finite() || s_max <= 0.0 || s_min <= 1e-12 * s_max {
                    return Err(BassMotError::Numerical("singular Bass IFT Jacobian"));
                }
                let inv = svd
                    .pseudo_inverse(1e-12 * s_max)
                    .map_err(|_| BassMotError::Numerical("singular Bass IFT Jacobian"))?;
                ift_lift_vec(&mut psi_t, &inv, |psi| ctx_t.residual(psi))?;
            }
            let (_, log_f_t) = ctx_t.fixed_point_map(&psi_t)?;
            if psi_t.iter().chain(&log_f_t).any(|v| !v.all_lanes_finite()) {
                return Err(BassMotError::NonFinite);
            }
            let z_nodes_t: Vec<T> = z_grid.iter().map(|&z| T::from_f64(z)).collect();
            calibrated.push(CalibratedBassSlice {
                expiry: t_curr,
                dt,
                use_z0_split: use_inverse_form,
                psi_pchip: Some(HarmonicPchip::try_new(z_nodes_t, psi_t)?),
                log_f_pchip: HarmonicPchip::try_new(w_grid_t, log_f_t)?,
            });
            diagnostics.push(BassSliceCalibrationDiagnostics {
                expiry: t_curr,
                fixed_point_residual: res_norm,
                iterations: iters,
                max_call_repricing_error: 0.0,
                max_martingale_error: 0.0,
            });
        }

        let mut surface = Self {
            forward,
            expiries,
            quad_nodes: gh_nodes,
            quad_weights: gh_weights,
            slices: calibrated,
            diagnostics,
        };
        // Populate call repricing & martingale diagnostics in f64 (primal only).
        let primal = surface.primal_view();
        for k in 0..prepared.len() {
            let mut max_call_err = 0.0_f64;
            for strike in prepared[k].diagnostic_strikes_f64() {
                let target = prepared[k].call_price_f64(strike);
                let model = primal.marginal_call_price(k, strike)?;
                max_call_err = max_call_err.max((model - target).abs());
            }
            surface.diagnostics[k].max_call_repricing_error = max_call_err;
            if k >= 1 {
                let mut max_mart_err = 0.0_f64;
                for s_prev in prepared[k - 1].diagnostic_strikes_f64() {
                    let cond = primal.martingale_conditional_mean(k, s_prev)?;
                    max_mart_err = max_mart_err.max((cond - s_prev).abs());
                }
                surface.diagnostics[k].max_martingale_error = max_mart_err;
            }
        }
        Ok(surface)
    }

    fn primal_view(&self) -> BassLocalVolSurface<f64> {
        BassLocalVolSurface {
            forward: self.forward.val(),
            expiries: self.expiries.iter().map(|v| v.val()).collect(),
            quad_nodes: self.quad_nodes.clone(),
            quad_weights: self.quad_weights.clone(),
            slices: self
                .slices
                .iter()
                .map(|s| CalibratedBassSlice {
                    expiry: s.expiry.val(),
                    dt: s.dt.val(),
                    use_z0_split: s.use_z0_split,
                    psi_pchip: s.psi_pchip.as_ref().map(HarmonicPchip::to_f64),
                    log_f_pchip: s.log_f_pchip.to_f64(),
                })
                .collect(),
            diagnostics: Vec::new(),
        }
    }

    pub fn forward(&self) -> T {
        self.forward
    }

    pub fn expiries(&self) -> &[T] {
        &self.expiries
    }

    pub fn diagnostics(&self) -> &[BassSliceCalibrationDiagnostics<T>] {
        &self.diagnostics
    }

    /// Evaluates Bass local volatility $\sigma_{\mathrm{Bass}}(t, S) = \frac{1}{S}\partial_w(K_{T_k - t} * f_k)(w)$
    /// at the unique $w$ satisfying $(K_{T_k - t} * f_k)(w) = S$, with full `<T: Real>` AD.
    ///
    /// Wrapped in [`TapeScope::rollback_on_err`] so error paths leave reverse tapes untouched.
    pub fn local_vol(&self, t: T, spot: T) -> Result<T, BassMotError> {
        TapeScope::rollback_on_err(|| {
            if !t.all_lanes_finite() || !spot.all_lanes_finite() {
                return Err(BassMotError::NonFinite);
            }
            let tv = t.val();
            let last_t = self.expiries[self.expiries.len() - 1].val();
            if tv <= 0.0 || tv > last_t || spot.val() <= 0.0 {
                return Err(BassMotError::InvalidInput(
                    "local_vol requires 0 < t <= T_M and spot > 0",
                ));
            }
            let k = self
                .expiries
                .iter()
                .position(|e| tv <= e.val())
                .unwrap_or(self.expiries.len() - 1);
            let slice = &self.slices[k];
            // tv <= slice.expiry.val(), so tau = T_k - t >= 0 preserves exact AD lanes down to tau = 0.
            let tau = slice.expiry - t;
            let log_s = spot.ln();
            let w = invert_log_g(
                &slice.log_f_pchip,
                log_s,
                0.0,
                tau,
                &self.quad_nodes,
                &self.quad_weights,
            )?;
            let (_, vol) = heat_kernel_log_spot_and_vol(
                &slice.log_f_pchip,
                w,
                tau,
                &self.quad_nodes,
                &self.quad_weights,
            )?;
            if !vol.all_lanes_finite() || vol.val() <= 0.0 {
                return Err(BassMotError::NonFinite);
            }
            Ok(vol)
        })
    }

    /// Evaluates the exact conditional expectation $\mathbb{E}[S_{T_k} \mid S_{T_{k-1}} = s]$
    /// under the calibrated Bass transition kernel for `slice_idx >= 1`.
    ///
    /// Wrapped in [`TapeScope::rollback_on_err`] so error paths leave reverse tapes untouched.
    pub fn martingale_conditional_mean(
        &self,
        slice_idx: usize,
        spot_prev: T,
    ) -> Result<T, BassMotError> {
        TapeScope::rollback_on_err(|| {
            if slice_idx == 0 || slice_idx >= self.slices.len() {
                return Err(BassMotError::InvalidInput(
                    "martingale_conditional_mean requires 1 <= slice_idx < M",
                ));
            }
            if !spot_prev.all_lanes_finite() || spot_prev.val() <= 0.0 {
                return Err(BassMotError::InvalidInput(
                    "spot_prev must be finite and positive",
                ));
            }
            let slice = &self.slices[slice_idx];
            let w = invert_log_g(
                &slice.log_f_pchip,
                spot_prev.ln(),
                0.0,
                slice.dt,
                &self.quad_nodes,
                &self.quad_weights,
            )?;
            let (log_mean, _) = heat_kernel_log_spot_and_vol(
                &slice.log_f_pchip,
                w,
                slice.dt,
                &self.quad_nodes,
                &self.quad_weights,
            )?;
            Ok(log_mean.exp())
        })
    }

    /// Builds a fixed primal breakpoint grid on `[z_lo, z_hi]` aligned to every
    /// $C^1$ PCHIP knot, preserving `z_lo`, `0.0`, and `z_hi` exactly and subdividing
    /// any gap wider than `1.0` so composite GL8 integrates every $C^\infty$ piece
    /// to machine precision.
    fn build_knot_grid(z_lo: f64, z_hi: f64, raw_knots: impl IntoIterator<Item = f64>) -> Vec<f64> {
        const MAX_QUAD_GAP: f64 = 1.0;
        const KNOT_DEDUP_TOL: f64 = 1e-12;
        let mut pts = Vec::with_capacity(96);
        pts.push(z_lo);
        pts.push(0.0);
        pts.push(z_hi);
        for zk in raw_knots {
            if zk.is_finite()
                && zk > z_lo + KNOT_DEDUP_TOL
                && zk < z_hi - KNOT_DEDUP_TOL
                && zk.abs() > KNOT_DEDUP_TOL
            {
                pts.push(zk);
            }
        }
        pts.sort_by(f64::total_cmp);
        let mut deduped = Vec::with_capacity(pts.len());
        for p in pts {
            if deduped.last().is_none_or(|&prev| p - prev > KNOT_DEDUP_TOL) {
                deduped.push(p);
            }
        }
        let mut out = Vec::with_capacity(deduped.len() + 24);
        out.push(deduped[0]);
        for w in deduped.windows(2) {
            let (a, b) = (w[0], w[1]);
            let gap = b - a;
            if gap > MAX_QUAD_GAP {
                let sub = (gap / MAX_QUAD_GAP).ceil() as usize;
                for s in 1..sub {
                    out.push(a + gap * (s as f64) / (sub as f64));
                }
            }
            out.push(b);
        }
        out
    }

    /// Evaluates the calibrated marginal European call price $\mathbb{E}[(S_{T_k} - K)^+]$
    /// using PCHIP-knot-aligned fixed-partition Gaussian quadrature and exact forward
    /// normalization so $(F - K)^+ \le C \le F$, $\partial_K^2 C \ge 0$, and full
    /// `<T: Real>` AD hold across all strikes and volatility regimes.
    ///
    /// Wrapped in [`TapeScope::rollback_on_err`] so error paths leave reverse tapes untouched.
    pub fn marginal_call_price(&self, slice_idx: usize, strike: T) -> Result<T, BassMotError> {
        TapeScope::rollback_on_err(|| {
            if slice_idx >= self.slices.len() {
                return Err(BassMotError::InvalidInput("slice_idx out of bounds"));
            }
            if !strike.all_lanes_finite() || strike.val() <= 0.0 {
                return Err(BassMotError::InvalidInput(
                    "strike must be finite and positive",
                ));
            }
            let slice = &self.slices[slice_idx];
            let sqrt_dt = slice.dt.sqrt();
            let sqrt_dt_v = sqrt_dt.val();
            let gl = gauss_legendre(8);
            let z_lo = -10.0_f64;
            let use_put_parity = strike.val() < self.forward.val();

            match &slice.psi_pchip {
                None => {
                    let upper_slope_z = slice.log_f_pchip.max_slope_from(0.0) * sqrt_dt_v;
                    let z_hi = (upper_slope_z + 10.0).max(10.0);
                    let knots = Self::build_knot_grid(
                        z_lo,
                        z_hi,
                        slice.log_f_pchip.xs().iter().map(|w| w.val() / sqrt_dt_v),
                    );
                    let part = KnotAlignedPartition::build(knots, gl.nodes(), gl.weights(), |z| {
                        slice.log_f_pchip.eval(sqrt_dt * z).exp()
                    });
                    let model_forward = part.cond_mean;
                    if !model_forward.all_lanes_finite() || model_forward.val() <= 0.0 {
                        return Err(BassMotError::NonFinite);
                    }
                    let scale = self.forward / model_forward;
                    let strike_eff = strike / scale;
                    let w_k = slice.log_f_pchip.invert(strike_eff.ln())?;
                    let z_star = w_k / sqrt_dt;
                    if use_put_parity {
                        let put =
                            part.put_value(z_star, strike_eff, gl.nodes(), gl.weights(), |z| {
                                slice.log_f_pchip.eval(sqrt_dt * z).exp()
                            });
                        Ok((self.forward - strike) + scale * put)
                    } else {
                        let call =
                            part.call_value(z_star, strike_eff, gl.nodes(), gl.weights(), |z| {
                                slice.log_f_pchip.eval(sqrt_dt * z).exp()
                            });
                        Ok(scale * call)
                    }
                }
                Some(psi) if slice.use_z0_split => {
                    let psi_f64 = psi.to_f64();
                    let psi_slope = psi.max_slope_from(0.0);
                    let psi_zero = psi_f64.eval(0.0);
                    let wt_sum: f64 = self.quad_weights.iter().sum();
                    let mut nodes_data = Vec::with_capacity(self.quad_nodes.len());
                    let mut model_forward = T::zero();
                    for (&z, &wt) in self.quad_nodes.iter().zip(&self.quad_weights) {
                        let wt_norm = wt / wt_sum;
                        let shift_w = sqrt_dt * z;
                        let shift_v = shift_w.val();
                        let upper_slope_z =
                            slice.log_f_pchip.max_slope_from(psi_zero + shift_v) * psi_slope;
                        let z_hi = (upper_slope_z + 10.0).max(10.0);
                        let w_lo_psi = psi_f64.eval(z_lo);
                        let w_hi_psi = psi_f64.eval(z_hi);
                        let mut raw_knots =
                            Vec::with_capacity(psi.xs().len() + slice.log_f_pchip.xs().len());
                        raw_knots.extend(psi.xs().iter().map(|z0| z0.val()));
                        for w in slice.log_f_pchip.xs() {
                            let target = w.val() - shift_v;
                            if target > w_lo_psi && target < w_hi_psi {
                                raw_knots.push(psi_f64.invert(target)?);
                            }
                        }
                        let knots = Self::build_knot_grid(z_lo, z_hi, raw_knots);
                        let part =
                            KnotAlignedPartition::build(knots, gl.nodes(), gl.weights(), |z0| {
                                slice.log_f_pchip.eval(psi.eval(z0) + shift_w).exp()
                            });
                        model_forward += part.cond_mean * wt_norm;
                        nodes_data.push((shift_w, wt_norm, part));
                    }
                    if !model_forward.all_lanes_finite() || model_forward.val() <= 0.0 {
                        return Err(BassMotError::NonFinite);
                    }
                    let scale = self.forward / model_forward;
                    let strike_eff = strike / scale;
                    let w_k = slice.log_f_pchip.invert(strike_eff.ln())?;
                    let mut total = T::zero();
                    for (shift_w, wt_norm, part) in &nodes_data {
                        let z_star = psi.invert(w_k - *shift_w)?;
                        let contrib = if use_put_parity {
                            part.put_value(z_star, strike_eff, gl.nodes(), gl.weights(), |z0| {
                                slice.log_f_pchip.eval(psi.eval(z0) + *shift_w).exp()
                            })
                        } else {
                            part.call_value(z_star, strike_eff, gl.nodes(), gl.weights(), |z0| {
                                slice.log_f_pchip.eval(psi.eval(z0) + *shift_w).exp()
                            })
                        };
                        total += contrib * *wt_norm;
                    }
                    if use_put_parity {
                        Ok((self.forward - strike) + scale * total)
                    } else {
                        Ok(scale * total)
                    }
                }
                Some(psi) => {
                    let wt_sum: f64 = self.quad_weights.iter().sum();
                    let mut nodes_data = Vec::with_capacity(self.quad_nodes.len());
                    let mut model_forward = T::zero();
                    for (&z, &wt) in self.quad_nodes.iter().zip(&self.quad_weights) {
                        let wt_norm = wt / wt_sum;
                        let w0 = psi.eval(T::from_f64(z));
                        let w0_v = w0.val();
                        let upper_slope_z = slice.log_f_pchip.max_slope_from(w0_v) * sqrt_dt_v;
                        let z_hi = (upper_slope_z + 10.0).max(10.0);
                        let knots = Self::build_knot_grid(
                            z_lo,
                            z_hi,
                            slice
                                .log_f_pchip
                                .xs()
                                .iter()
                                .map(|w| (w.val() - w0_v) / sqrt_dt_v),
                        );
                        let part =
                            KnotAlignedPartition::build(knots, gl.nodes(), gl.weights(), |z1| {
                                slice.log_f_pchip.eval(w0 + sqrt_dt * z1).exp()
                            });
                        model_forward += part.cond_mean * wt_norm;
                        nodes_data.push((w0, wt_norm, part));
                    }
                    if !model_forward.all_lanes_finite() || model_forward.val() <= 0.0 {
                        return Err(BassMotError::NonFinite);
                    }
                    let scale = self.forward / model_forward;
                    let strike_eff = strike / scale;
                    let w_k = slice.log_f_pchip.invert(strike_eff.ln())?;
                    let mut total = T::zero();
                    for (w0, wt_norm, part) in &nodes_data {
                        let z_star = (w_k - *w0) / sqrt_dt;
                        let contrib = if use_put_parity {
                            part.put_value(z_star, strike_eff, gl.nodes(), gl.weights(), |z1| {
                                slice.log_f_pchip.eval(*w0 + sqrt_dt * z1).exp()
                            })
                        } else {
                            part.call_value(z_star, strike_eff, gl.nodes(), gl.weights(), |z1| {
                                slice.log_f_pchip.eval(*w0 + sqrt_dt * z1).exp()
                            })
                        };
                        total += contrib * *wt_norm;
                    }
                    if use_put_parity {
                        Ok((self.forward - strike) + scale * total)
                    } else {
                        Ok(scale * total)
                    }
                }
            }
        })
    }

    /// Prices an undiscounted forward-start call $\mathbb{E}[(S_{T_{\mathrm{end}}}/S_{T_{\mathrm{start}}} - \kappa)^+]$
    /// under the calibrated Bass local volatility model.
    ///
    /// For consecutive slices (`end_slice == start_slice + 1`), evaluates exact
    /// knot-aligned fixed-partition quadrature with full `<T: Real>` AD. For wider
    /// gaps, uses exact antithetic Bass Monte Carlo.
    ///
    /// Wrapped in [`TapeScope::rollback_on_err`] so error paths leave reverse tapes untouched.
    pub fn price_forward_start_call(
        &self,
        start_slice: usize,
        end_slice: usize,
        rel_strike: T,
    ) -> Result<T, BassMotError> {
        TapeScope::rollback_on_err(|| {
            if start_slice >= end_slice || end_slice >= self.slices.len() {
                return Err(BassMotError::InvalidInput(
                    "require 0 <= start_slice < end_slice < M",
                ));
            }
            if !rel_strike.all_lanes_finite() || rel_strike.val() < 0.0 {
                return Err(BassMotError::InvalidInput(
                    "forward-start strike must be finite and nonnegative",
                ));
            }
            if end_slice == start_slice + 1 {
                if rel_strike.val() == 0.0 {
                    // Exact E[S_{end}/S_{start} - kappa] = 1 - kappa preserves d/dkappa = -1.
                    return Ok(T::one() - rel_strike);
                }
                let slice = &self.slices[end_slice];
                let psi = slice
                    .psi_pchip
                    .as_ref()
                    .ok_or(BassMotError::Numerical("missing Bass psi map"))?;
                let sqrt_dt = slice.dt.sqrt();
                let sqrt_dt_v = sqrt_dt.val();
                let gl = gauss_legendre(8);
                let z_lo = -10.0_f64;
                let wt_sum: f64 = self.quad_weights.iter().sum();
                let use_put_parity = rel_strike.val() < 1.0;
                let mut total = T::zero();
                for (&z, &wt) in self.quad_nodes.iter().zip(&self.quad_weights) {
                    let wt_norm = wt / wt_sum;
                    let w0 = psi.eval(T::from_f64(z));
                    let w0_v = w0.val();
                    let upper_slope_z = slice.log_f_pchip.max_slope_from(w0_v) * sqrt_dt_v;
                    let z_hi = (upper_slope_z + 10.0).max(10.0);
                    let knots = Self::build_knot_grid(
                        z_lo,
                        z_hi,
                        slice
                            .log_f_pchip
                            .xs()
                            .iter()
                            .map(|w| (w.val() - w0_v) / sqrt_dt_v),
                    );
                    let part = KnotAlignedPartition::build(knots, gl.nodes(), gl.weights(), |z1| {
                        slice.log_f_pchip.eval(w0 + sqrt_dt * z1).exp()
                    });
                    let s_prev = part.cond_mean;
                    if !s_prev.all_lanes_finite() || s_prev.val() <= 0.0 {
                        return Err(BassMotError::NonFinite);
                    }
                    let k_eff = rel_strike * s_prev;
                    let contrib = if k_eff.val() <= 0.0 {
                        if use_put_parity {
                            T::zero()
                        } else {
                            T::one() - rel_strike
                        }
                    } else {
                        let w_k = slice.log_f_pchip.invert(k_eff.ln())?;
                        let z_star = (w_k - w0) / sqrt_dt;
                        if use_put_parity {
                            part.put_value(z_star, k_eff, gl.nodes(), gl.weights(), |z1| {
                                slice.log_f_pchip.eval(w0 + sqrt_dt * z1).exp()
                            }) / s_prev
                        } else {
                            part.call_value(z_star, k_eff, gl.nodes(), gl.weights(), |z1| {
                                slice.log_f_pchip.eval(w0 + sqrt_dt * z1).exp()
                            }) / s_prev
                        }
                    };
                    total += contrib * wt_norm;
                }
                if use_put_parity {
                    return Ok((T::one() - rel_strike) + total);
                }
                return Ok(total);
            }
            let mc = self.price_payoff_mc(
                |path| (path[end_slice] / path[start_slice] - rel_strike).max_val(T::zero()),
                32_768,
                0xB455_F570,
            )?;
            Ok(mc.price)
        })
    }

    /// Prices an arbitrary path-dependent payoff $\Phi(S_{T_1}, \dots, S_{T_M})$
    /// via exact antithetic Bass Markov simulation (zero time-stepping bias).
    /// An odd path count ends with one unpaired draw.
    ///
    /// Wrapped in [`TapeScope::rollback_on_err`] so error paths leave reverse tapes untouched.
    pub fn price_payoff_mc<F>(
        &self,
        payoff: F,
        num_paths: usize,
        seed: u64,
    ) -> Result<BassMcResult<T>, BassMotError>
    where
        F: Fn(&[T]) -> T,
    {
        TapeScope::rollback_on_err(|| {
            if num_paths == 0 {
                return Err(BassMotError::InvalidInput("num_paths must be positive"));
            }
            let m = self.slices.len();
            let rng = PhiloxRng::new(seed);
            let sqrt_dts: Vec<T> = self.slices.iter().map(|s| s.dt.sqrt()).collect();
            let mut paths = [vec![T::zero(); m], vec![T::zero(); m]];
            let mut z_draws = vec![0.; m];
            let mut stats = AntitheticStats::new(true);
            let mut sample = |path: &[T]| {
                let value = payoff(path);
                if !value.all_lanes_finite() {
                    return Err(BassMotError::NonFinite);
                }
                stats
                    .push(value.val())
                    .map_err(|_| BassMotError::NonFinite)?;
                Ok(value)
            };
            let mut sum = T::zero();
            let mut averaging = false;
            let finite_add = |a: T, b: T| {
                if !(a.val() + b.val()).is_finite() {
                    return None;
                }
                let total = a + b;
                total.all_lanes_finite().then_some(total)
            };

            for p in 0..num_paths.div_ceil(2) {
                for (step, chunk) in z_draws.chunks_mut(4).enumerate() {
                    chunk.copy_from_slice(&rng.normal4(p as u64, step as u32)[..chunk.len()]);
                }
                let lanes = if p < num_paths / 2 { 2 } else { 1 };
                for (path, sign) in paths[..lanes].iter_mut().zip([1., -1.]) {
                    let w1 = sqrt_dts[0] * (sign * z_draws[0]);
                    path[0] = self.slices[0].log_f_pchip.eval(w1).exp();
                    for k in 1..m {
                        let w_prev = invert_log_g(
                            &self.slices[k].log_f_pchip,
                            path[k - 1].ln(),
                            0.0,
                            self.slices[k].dt,
                            &self.quad_nodes,
                            &self.quad_weights,
                        )?;
                        let w_next = w_prev + sqrt_dts[k] * (sign * z_draws[k]);
                        path[k] = self.slices[k].log_f_pchip.eval(w_next).exp();
                    }
                }
                let first = sample(&paths[0])?;
                let second = if lanes == 2 {
                    sample(&paths[1])?
                } else {
                    T::zero()
                };
                if !averaging {
                    // Sum pair means in order. A singleton restores raw path units.
                    let next = if lanes == 2 {
                        finite_add(first, second).and_then(|both| finite_add(sum, both * 0.5))
                    } else {
                        finite_add(sum, sum).and_then(|total| finite_add(total, first))
                    };
                    if let Some(next) = next {
                        sum = next;
                        continue;
                    }
                }
                // Switch to a running mean if a price or derivative sum would overflow.
                let weight = ScaledJetCoeff::from_f64(1.) / (2 * p + lanes) as f64;
                let previous = if averaging { 2 * p } else { 2 };
                sum = T::sum_products(&[
                    (weight * previous as f64, [sum]),
                    (weight, [first]),
                    (weight, [second]),
                ]);
                averaging = true;
            }
            let price = if averaging {
                sum
            } else if num_paths.is_multiple_of(2) {
                sum / (num_paths / 2) as f64
            } else {
                sum / num_paths as f64
            };
            let (_, std_error) = stats.finish().map_err(|_| BassMotError::NonFinite)?;
            Ok(BassMcResult { price, std_error })
        })
    }

    /// Prices a locally and globally capped/floored cliquet via exact antithetic Bass MC.
    ///
    /// Wrapped in [`TapeScope::rollback_on_err`] so error paths leave reverse tapes untouched.
    pub fn price_cliquet_mc(
        &self,
        spec: &CliquetSpec<T>,
        num_paths: usize,
        seed: u64,
    ) -> Result<BassMcResult<T>, BassMotError> {
        TapeScope::rollback_on_err(|| {
            if ![
                spec.local_floor,
                spec.local_cap,
                spec.global_floor,
                spec.global_cap,
            ]
            .iter()
            .all(Real::all_lanes_finite)
                || spec.local_floor.val() > spec.local_cap.val()
                || spec.global_floor.val() > spec.global_cap.val()
            {
                return Err(BassMotError::InvalidInput("invalid cliquet caps/floors"));
            }
            let f0 = self.forward;
            self.price_payoff_mc(
                |path| {
                    eval_cliquet_payoff(
                        f0,
                        path,
                        spec.local_floor,
                        spec.local_cap,
                        spec.global_floor,
                        spec.global_cap,
                    )
                },
                num_paths,
                seed,
            )
        })
    }
}

fn eval_cliquet_payoff<T: Real>(
    forward: T,
    path: &[T],
    local_floor: T,
    local_cap: T,
    global_floor: T,
    global_cap: T,
) -> T {
    let mut prev = forward;
    let mut acc = T::zero();
    for &s in path {
        let ret = s / prev - T::one();
        acc += ret.max_val(local_floor).min_val(local_cap);
        prev = s;
    }
    acc.max_val(global_floor).min_val(global_cap)
}

// ============================================================================
// Part 2: Multi-Marginal Martingale Optimal Transport Bounds + LP Certification
// ============================================================================

/// Discrete marginal law $\mu_m = \sum_i p_{m, i} \delta_{x_{m, i}}$ at maturity $T_{m+1}$.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscreteMarginal<T: Real = f64> {
    pub support: Vec<T>,
    pub probabilities: Vec<T>,
}

/// Built-in path-dependent payoffs $\Phi(S_{T_1}, \dots, S_{T_M})$ for multi-period MOT.
#[derive(Clone, Debug, PartialEq)]
pub enum MultiPeriodMotPayoff<T: Real = f64> {
    /// Forward-start call $\max(S_{T_{\mathrm{end}+1}}/S_{T_{\mathrm{start}+1}} - \kappa, 0)$.
    ForwardStartCall {
        start_period: usize,
        end_period: usize,
        rel_strike: T,
    },
    /// Locally and globally capped/floored cliquet over $(S_{T_1}/F - 1, S_{T_2}/S_{T_1} - 1, \dots)$.
    CliquetCapped {
        local_floor: T,
        local_cap: T,
        global_floor: T,
        global_cap: T,
    },
    /// Fixed-strike discrete lookback call $\max(\max_m S_{T_{m+1}} - K, 0)$.
    DiscreteLookbackCall { strike: T },
    /// Fixed-strike arithmetic Asian call $\max(\frac{1}{M}\sum_m S_{T_{m+1}} - K, 0)$.
    ArithmeticAsianCall { strike: T },
}

/// Specification for multi-period entropic & exact LP martingale optimal transport.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiPeriodMotSpec<T: Real = f64> {
    pub marginals: Vec<DiscreteMarginal<T>>,
    /// Positive entropic regularization parameter $\varepsilon > 0$.
    pub epsilon: T,
    pub max_iterations: usize,
    pub tolerance: f64,
    /// When true, cross-certifies exact zero-regularization primal/dual LP bounds via `microlp`.
    pub certify_lp: bool,
}

/// Semi-static trading strategy $(u_m(x_i), h_m(x_1, \dots, x_m))$ for an $M$-period MOT bound.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiPeriodMotDualHedge<T: Real = f64> {
    /// Static vanilla potentials `static_potentials[m][i_m]` for period $m \in \{0, \dots, M-1\}$.
    pub static_potentials: Vec<Vec<T>>,
    /// Dynamic martingale hedges `dynamic_hedges[m][prefix_idx]` for $m \in \{0, \dots, M-2\}$,
    /// flattened in row-major order over path prefixes $(i_0, \dots, i_m)$.
    pub dynamic_hedges: Vec<Vec<T>>,
}

impl<T: Real> MultiPeriodMotDualHedge<T> {
    /// Evaluates the semi-static hedge payoff
    /// $\sum_{m=0}^{M-1} u_m(i_m) + \sum_{m=0}^{M-2} h_m(i_0, \dots, i_m)(x_{m+1, i_{m+1}} - x_{m, i_m})$
    /// along the discrete path `path_indices`.
    pub fn evaluate_path(&self, marginals: &[DiscreteMarginal<T>], path_indices: &[usize]) -> T {
        let m = marginals.len();
        let mut total = T::zero();
        let mut prefix_idx = 0usize;
        for t in 0..m {
            let it = path_indices[t];
            total += self.static_potentials[t][it];
            if t == 0 {
                prefix_idx = it;
            } else {
                prefix_idx = prefix_idx * marginals[t].support.len() + it;
            }
            if t + 1 < m {
                let h = self.dynamic_hedges[t][prefix_idx];
                let dx = marginals[t + 1].support[path_indices[t + 1]] - marginals[t].support[it];
                total += h * dx;
            }
        }
        total
    }
}

/// Exact zero-regularization primal/dual LP certification from `microlp`.
#[derive(Clone, Debug, PartialEq)]
pub struct LpMotCertification {
    pub exact_lower_bound: f64,
    pub exact_upper_bound: f64,
    pub lower_duality_gap: f64,
    pub upper_duality_gap: f64,
    pub max_marginal_error: f64,
    pub max_martingale_error: f64,
    pub max_sub_replication_violation: f64,
    pub max_super_replication_violation: f64,
    pub lower_hedge: MultiPeriodMotDualHedge<f64>,
    pub upper_hedge: MultiPeriodMotDualHedge<f64>,
}

/// Complete report for multi-period entropic MOT bounds, semi-static hedges, and LP certification.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiPeriodMotReport<T: Real = f64> {
    /// Entropic sub-replication bound $\inf_{\pi \in \mathcal{M}} (\mathbb{E}_\pi[\Phi] - \varepsilon S(\pi)) \le \text{exact\_lower}$.
    pub entropic_lower_bound: T,
    /// Entropic super-replication bound $\sup_{\pi \in \mathcal{M}} (\mathbb{E}_\pi[\Phi] + \varepsilon S(\pi)) \ge \text{exact\_upper}$.
    pub entropic_upper_bound: T,
    /// Unregularized payoff expectation under the lower entropic optimal plan $\pi^*_{\mathrm{low}}$.
    pub lower_primal_expectation: T,
    /// Unregularized payoff expectation under the upper entropic optimal plan $\pi^*_{\mathrm{up}}$.
    pub upper_primal_expectation: T,
    pub lower_hedge: MultiPeriodMotDualHedge<T>,
    pub upper_hedge: MultiPeriodMotDualHedge<T>,
    pub max_marginal_error: f64,
    pub max_martingale_error: f64,
    pub lp_certification: Option<LpMotCertification>,
}

struct MotTopology {
    dims: Vec<usize>,
    /// Row-major prefix sizes for each $m \in \{0, \dots, M-2\}$.
    prefix_counts: Vec<usize>,
    /// Admissible discrete paths `(i_0, ..., i_{M-1})`.
    paths: Vec<Vec<usize>>,
    /// Per-path prefix index at each $m \in \{0, \dots, M-2\}$.
    path_prefixes: Vec<Vec<usize>>,
    /// Map `(m, i_m) -> Option<var_idx>` for free static potentials $u_m(i_m)$.
    u_var: Vec<Vec<Option<usize>>>,
    /// Map `(m, prefix_idx) -> Option<var_idx>` for active dynamic hedges $h_m(i_0, \dots, i_m)$.
    h_var: Vec<Vec<Option<usize>>>,
    /// Per-prefix `max |dx|` scaling for well-conditioned dynamic hedge variables.
    h_scale: Vec<Vec<f64>>,
    n_vars: usize,
    x_scale: f64,
    input_prob_mismatch: f64,
    input_mean_mismatch: f64,
}

impl MotTopology {
    const MAX_PATHS: usize = 200_000;

    fn build(marginals: &[DiscreteMarginal<f64>]) -> Result<Self, BassMotError> {
        let m = marginals.len();
        if m < 2 {
            return Err(BassMotError::InvalidInput(
                "MOT requires at least 2 marginals",
            ));
        }
        let mut dims = Vec::with_capacity(m);
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut means = Vec::with_capacity(m);
        let mut input_prob_mismatch = 0.0_f64;
        for marg in marginals {
            let n = marg.support.len();
            if n < 2 || marg.probabilities.len() != n {
                return Err(BassMotError::InvalidInput(
                    "each discrete marginal requires >= 2 matching support/probability entries",
                ));
            }
            if marg
                .support
                .iter()
                .chain(&marg.probabilities)
                .any(|v| !v.is_finite())
            {
                return Err(BassMotError::NonFinite);
            }
            if marg.support.windows(2).any(|w| w[1] <= w[0]) {
                return Err(BassMotError::InvalidInput(
                    "marginal support points must strictly increase",
                ));
            }
            if marg.probabilities.iter().any(|&p| p < 0.0) {
                return Err(BassMotError::InvalidInput(
                    "marginal probabilities must be nonnegative",
                ));
            }
            let sum_p: f64 = marg.probabilities.iter().sum();
            let pm = (sum_p - 1.0).abs();
            if pm > 1e-9 {
                return Err(BassMotError::InvalidInput(
                    "marginal probabilities must sum to 1",
                ));
            }
            input_prob_mismatch = input_prob_mismatch.max(pm);
            let mut mean = 0.0;
            for (&x, &p) in marg.support.iter().zip(&marg.probabilities) {
                if p > 0.0 {
                    x_min = x_min.min(x);
                    x_max = x_max.max(x);
                    mean += p * x;
                }
            }
            means.push(mean);
            dims.push(n);
        }
        let x_scale = (x_max - x_min).max(1e-12);
        if !x_scale.is_finite() {
            return Err(BassMotError::NonFinite);
        }
        let mean_f64 = means[0];
        let mut input_mean_mismatch = 0.0_f64;
        for &mu in &means {
            let dm = (mu - mean_f64).abs();
            if dm > 1e-9 * x_scale.max(1.0) {
                return Err(BassMotError::ConvexOrderViolation);
            }
            input_mean_mismatch = input_mean_mismatch.max(dm / x_scale);
        }

        // Check discrete convex order between consecutive marginals, detect true
        // irreducible-component contacts, and record per-component gauge pins for u_{t+1}.
        let mut allowed_edges: Vec<Vec<Vec<usize>>> = Vec::with_capacity(m - 1);
        let mut pinned_u: Vec<Vec<bool>> = dims.iter().map(|&d| vec![false; d]).collect();
        for t in 0..m - 1 {
            let a = &marginals[t];
            let b = &marginals[t + 1];
            let active_a: Vec<usize> = (0..dims[t]).filter(|&i| a.probabilities[i] > 0.0).collect();
            let active_b: Vec<usize> = (0..dims[t + 1])
                .filter(|&j| b.probabilities[j] > 0.0)
                .collect();
            if active_a.is_empty() || active_b.is_empty() {
                return Err(BassMotError::InvalidInput("empty active marginal support"));
            }
            let x_min_a = a.support[active_a[0]];
            let x_max_a = a.support[*active_a.last().unwrap()];
            let y_min_b = b.support[active_b[0]];
            let y_max_b = b.support[*active_b.last().unwrap()];
            if x_min_a < y_min_b - 1e-11 * x_scale || x_max_a > y_max_b + 1e-11 * x_scale {
                return Err(BassMotError::ConvexOrderViolation);
            }
            let call = |marg: &DiscreteMarginal<f64>, k: f64| -> f64 {
                marg.support
                    .iter()
                    .zip(&marg.probabilities)
                    .map(|(&x, &p)| p * (x - k).max(0.0))
                    .sum()
            };
            let mut strikes: Vec<f64> = active_a
                .iter()
                .map(|&i| a.support[i])
                .chain(active_b.iter().map(|&j| b.support[j]))
                .collect();
            strikes.sort_by(f64::total_cmp);
            strikes.dedup();
            let neg_tol = (1e-10 * x_scale)
                .max(2.0 * ((means[t] - means[t + 1]).max(0.0) + x_scale * input_prob_mismatch));
            // Outer support endpoints always bracket all active atoms of a.
            let mut contacts = vec![y_min_b];
            for k in strikes {
                let gap = call(b, k) - call(a, k);
                if gap < -neg_tol {
                    return Err(BassMotError::ConvexOrderViolation);
                }
                if k > y_min_b && k < y_max_b && gap <= 1e-14 * x_scale {
                    // Verify true global minimum of C_b - C_a via left/right CDF slopes and atom mass:
                    // F_b(k-) <= F_a(k-), F_b(k) >= F_a(k), and p_b(k) >= p_a(k).
                    let scan_cdf =
                        |marg: &DiscreteMarginal<f64>, active: &[usize]| -> (f64, f64, f64) {
                            let (mut f_left, mut p_at) = (0.0, 0.0);
                            for &idx in active {
                                let x = marg.support[idx];
                                let p = marg.probabilities[idx];
                                if x < k {
                                    f_left += p;
                                } else if x == k {
                                    p_at += p;
                                }
                            }
                            (f_left, p_at, f_left + p_at)
                        };
                    let (fa_left, pa_at, fa_right) = scan_cdf(a, &active_a);
                    let (fb_left, pb_at, fb_right) = scan_cdf(b, &active_b);
                    let tol_l = 1e-14 * fa_left.min(1.0 - fa_left).max(0.0);
                    let tol_r = 1e-14 * fa_right.min(1.0 - fa_right).max(0.0);
                    let mass_ok = pa_at == 0.0 || pb_at >= pa_at * (1.0 - 1e-12);
                    if fb_left <= fa_left + tol_l && fb_right >= fa_right - tol_r && mass_ok {
                        contacts.push(k);
                    }
                }
            }
            if y_max_b > y_min_b {
                contacts.push(y_max_b);
            }

            let mut edges_t = Vec::with_capacity(dims[t]);
            let mut reached_b = vec![false; dims[t + 1]];
            for (i, &xi) in a.support.iter().enumerate() {
                let mut row = Vec::new();
                if a.probabilities[i] > 0.0 {
                    let left = if xi <= y_min_b {
                        y_min_b
                    } else {
                        contacts
                            .iter()
                            .copied()
                            .filter(|&c| c <= xi)
                            .fold(y_min_b, f64::max)
                    };
                    let right = if xi >= y_max_b {
                        y_max_b
                    } else {
                        contacts
                            .iter()
                            .copied()
                            .filter(|&c| c >= xi)
                            .fold(y_max_b, f64::min)
                    };
                    if left == right {
                        // Exact contact atom (boundary or interior): must stay put at left.
                        let target_j = active_b
                            .iter()
                            .copied()
                            .min_by(|&j1, &j2| {
                                (b.support[j1] - left)
                                    .abs()
                                    .total_cmp(&(b.support[j2] - left).abs())
                            })
                            .filter(|&j| (b.support[j] - left).abs() <= 1e-11 * x_scale)
                            .ok_or(BassMotError::ConvexOrderViolation)?;
                        if b.probabilities[target_j] + 1e-9 < a.probabilities[i] {
                            return Err(BassMotError::ConvexOrderViolation);
                        }
                        row.push(target_j);
                        reached_b[target_j] = true;
                        pinned_u[t + 1][target_j] = true;
                    } else {
                        for &j in &active_b {
                            let yj = b.support[j];
                            if yj >= left && yj <= right {
                                row.push(j);
                                reached_b[j] = true;
                            }
                        }
                        if row.len() < 2
                            || b.support[row[0]] >= xi
                            || b.support[*row.last().unwrap()] <= xi
                        {
                            return Err(BassMotError::ConvexOrderViolation);
                        }
                        // Pin the two endpoint states of this irreducible component in u_{t+1}
                        // to eliminate its exact 2 constant/affine martingale gauge DOFs.
                        pinned_u[t + 1][row[0]] = true;
                        pinned_u[t + 1][*row.last().unwrap()] = true;
                    }
                }
                edges_t.push(row);
            }
            if active_b.iter().any(|&j| !reached_b[j]) {
                return Err(BassMotError::ConvexOrderViolation);
            }
            allowed_edges.push(edges_t);
        }

        // Enumerate admissible paths via DFS with path-space size guard.
        let mut paths = Vec::new();
        let mut stack: Vec<Vec<usize>> = (0..dims[0])
            .filter(|&i0| marginals[0].probabilities[i0] > 0.0)
            .map(|i0| vec![i0])
            .collect();
        stack.reverse();
        while let Some(prefix) = stack.pop() {
            let depth = prefix.len();
            if depth == m {
                paths.push(prefix);
                if paths.len() > Self::MAX_PATHS {
                    return Err(BassMotError::InvalidInput(
                        "discrete path space exceeds 200,000 paths",
                    ));
                }
            } else {
                let last = prefix[depth - 1];
                for &next in allowed_edges[depth - 1][last].iter().rev() {
                    let mut ext = prefix.clone();
                    ext.push(next);
                    stack.push(ext);
                }
            }
        }
        if paths.is_empty() {
            return Err(BassMotError::ConvexOrderViolation);
        }

        let mut prefix_counts = Vec::with_capacity(m - 1);
        let mut prod = 1usize;
        for &d in &dims[..m - 1] {
            prod *= d;
            prefix_counts.push(prod);
        }
        let mut path_prefixes = Vec::with_capacity(paths.len());
        let mut prefix_has_neg = prefix_counts
            .iter()
            .map(|&c| vec![false; c])
            .collect::<Vec<_>>();
        let mut prefix_has_pos = prefix_counts
            .iter()
            .map(|&c| vec![false; c])
            .collect::<Vec<_>>();
        let mut h_scale = prefix_counts
            .iter()
            .map(|&c| vec![0.0_f64; c])
            .collect::<Vec<_>>();
        let mut state_in_paths: Vec<Vec<bool>> = dims.iter().map(|&d| vec![false; d]).collect();
        for path in &paths {
            let mut prefs = Vec::with_capacity(m - 1);
            let mut idx = 0usize;
            for t in 0..m {
                state_in_paths[t][path[t]] = true;
                if t + 1 < m {
                    idx = if t == 0 {
                        path[0]
                    } else {
                        idx * dims[t] + path[t]
                    };
                    prefs.push(idx);
                    let dx = marginals[t + 1].support[path[t + 1]] - marginals[t].support[path[t]];
                    if dx < 0.0 {
                        prefix_has_neg[t][idx] = true;
                    } else if dx > 0.0 {
                        prefix_has_pos[t][idx] = true;
                    }
                    h_scale[t][idx] = h_scale[t][idx].max(dx.abs());
                }
            }
            path_prefixes.push(prefs);
        }

        // Assign free variable indices: u_0 active states are free; for t >= 1, per-component
        // boundary/singleton states in pinned_u[t] are pinned to 0; h_t is created only for
        // prefixes with strictly both negative and positive outgoing dx.
        let mut n_vars = 0usize;
        let mut u_var = Vec::with_capacity(m);
        for (t, marg) in marginals.iter().enumerate() {
            let mut row = vec![None; dims[t]];
            for i in 0..dims[t] {
                if marg.probabilities[i] > 0.0 && state_in_paths[t][i] && !(t > 0 && pinned_u[t][i])
                {
                    row[i] = Some(n_vars);
                    n_vars += 1;
                }
            }
            u_var.push(row);
        }
        let mut h_var = Vec::with_capacity(m - 1);
        for t in 0..m - 1 {
            let mut row = vec![None; prefix_counts[t]];
            for p_idx in 0..prefix_counts[t] {
                if prefix_has_neg[t][p_idx] && prefix_has_pos[t][p_idx] && h_scale[t][p_idx] > 0.0 {
                    row[p_idx] = Some(n_vars);
                    n_vars += 1;
                }
            }
            h_var.push(row);
        }

        Ok(Self {
            dims,
            prefix_counts,
            paths,
            path_prefixes,
            u_var,
            h_var,
            h_scale,
            n_vars,
            x_scale,
            input_prob_mismatch,
            input_mean_mismatch,
        })
    }

    fn unpack_hedge<T: Real>(
        &self,
        theta: &[T],
        c_scale: f64,
        sign: f64,
    ) -> MultiPeriodMotDualHedge<T> {
        let m = self.dims.len();
        let mut static_potentials = Vec::with_capacity(m);
        for t in 0..m {
            let mut row = vec![T::zero(); self.dims[t]];
            for i in 0..self.dims[t] {
                if let Some(v) = self.u_var[t][i] {
                    row[i] = theta[v] * (sign * c_scale);
                }
            }
            static_potentials.push(row);
        }
        let mut dynamic_hedges = Vec::with_capacity(m - 1);
        for t in 0..m - 1 {
            let mut row = vec![T::zero(); self.prefix_counts[t]];
            for p in 0..self.prefix_counts[t] {
                if let Some(v) = self.h_var[t][p] {
                    row[p] = theta[v] * (sign * c_scale / self.h_scale[t][p]);
                }
            }
            dynamic_hedges.push(row);
        }
        MultiPeriodMotDualHedge {
            static_potentials,
            dynamic_hedges,
        }
    }

    /// Visits each active dual variable `(var_idx, dynamic_dx)` along path `p_idx`,
    /// where `None` denotes a unit-coefficient static potential and `Some(dx)` a scaled
    /// dynamic hedge increment.
    #[inline]
    fn for_each_path_var<T: Real>(
        &self,
        marginals: &[DiscreteMarginal<T>],
        p_idx: usize,
        mut visit: impl FnMut(usize, Option<T>),
    ) {
        let m = self.dims.len();
        let path = &self.paths[p_idx];
        for t in 0..m {
            if let Some(v) = self.u_var[t][path[t]] {
                visit(v, None);
            }
            if t + 1 < m {
                let pid = self.path_prefixes[p_idx][t];
                if let Some(v) = self.h_var[t][pid] {
                    let dx = (marginals[t + 1].support[path[t + 1]]
                        - marginals[t].support[path[t]])
                        / self.h_scale[t][pid];
                    visit(v, Some(dx));
                }
            }
        }
    }

    fn path_hedge_val<T: Real>(
        &self,
        marginals: &[DiscreteMarginal<T>],
        theta: &[T],
        p_idx: usize,
    ) -> T {
        let mut h_val = T::zero();
        self.for_each_path_var(marginals, p_idx, |v, dx| {
            h_val += match dx {
                Some(d) => theta[v] * d,
                None => theta[v],
            };
        });
        h_val
    }
}

struct EntropicEval {
    obj: f64,
    grad: Vec<f64>,
    hess: Option<DMatrix<f64>>,
    pi: Vec<f64>,
}

/// Evaluates the normalized entropic dual objective, gradient, Hessian, and coupling in `f64`.
fn entropic_dual_eval_f64(
    topo: &MotTopology,
    marginals: &[DiscreteMarginal<f64>],
    norm_cost: &[f64],
    theta: &[f64],
    eps_norm: f64,
    build_hessian: bool,
) -> Result<EntropicEval, BassMotError> {
    let m = topo.dims.len();
    let nv = topo.n_vars;
    let np = topo.paths.len();
    let mut log_pi = Vec::with_capacity(np);
    let mut max_lp = f64::NEG_INFINITY;
    for (p_idx, &cost) in norm_cost.iter().enumerate() {
        let h_val = topo.path_hedge_val(marginals, theta, p_idx);
        let lp = (h_val - cost) / eps_norm;
        if lp > max_lp {
            max_lp = lp;
        }
        log_pi.push(lp);
    }
    if !max_lp.is_finite() || max_lp > 500.0 {
        return Err(BassMotError::NonFinite);
    }
    let mut pi = Vec::with_capacity(np);
    let mut sum_pi = 0.0;
    for &lp in &log_pi {
        let w = lp.exp();
        sum_pi += w;
        pi.push(w);
    }
    let mut lin = 0.0;
    let mut grad = vec![0.0; nv];
    for t in 0..m {
        for i in 0..topo.dims[t] {
            if let Some(v) = topo.u_var[t][i] {
                let p = marginals[t].probabilities[i];
                lin += p * theta[v];
                grad[v] = -p;
            }
        }
    }
    let mut hess = if build_hessian {
        Some(DMatrix::zeros(nv, nv))
    } else {
        None
    };
    let mut active_idx = Vec::with_capacity(2 * m);
    let mut active_val = Vec::with_capacity(2 * m);
    let inv_eps = 1.0 / eps_norm;
    for (p_idx, &w) in pi.iter().enumerate() {
        active_idx.clear();
        active_val.clear();
        topo.for_each_path_var(marginals, p_idx, |v, dx| {
            active_idx.push(v);
            active_val.push(dx.unwrap_or(1.0));
        });
        for (&r, &ar) in active_idx.iter().zip(&active_val) {
            grad[r] += w * ar;
        }
        if let Some(hmat) = hess.as_mut() {
            let scale = w * inv_eps;
            for a in 0..active_idx.len() {
                let r = active_idx[a];
                let sr = scale * active_val[a];
                for b in a..active_idx.len() {
                    let c = active_idx[b];
                    let add = sr * active_val[b];
                    hmat[(r, c)] += add;
                    if r != c {
                        hmat[(c, r)] += add;
                    }
                }
            }
        }
    }
    let obj = eps_norm * (sum_pi - 1.0) - lin;
    Ok(EntropicEval {
        obj,
        grad,
        hess,
        pi,
    })
}

/// Evaluates the normalized entropic KKT stationarity gradient and coupling in `<T: Real>`.
fn entropic_kkt_grad_t<T: Real>(
    topo: &MotTopology,
    marginals: &[DiscreteMarginal<T>],
    norm_cost: &[T],
    theta: &[T],
    eps_norm: T,
) -> Result<(Vec<T>, Vec<T>), BassMotError> {
    let m = topo.dims.len();
    let nv = topo.n_vars;
    let np = topo.paths.len();
    let mut grad = vec![T::zero(); nv];
    for t in 0..m {
        for i in 0..topo.dims[t] {
            if let Some(v) = topo.u_var[t][i] {
                grad[v] = -marginals[t].probabilities[i];
            }
        }
    }
    let mut pi = Vec::with_capacity(np);
    for (p_idx, &cost) in norm_cost.iter().enumerate() {
        let h_val = topo.path_hedge_val(marginals, theta, p_idx);
        let w = ((h_val - cost) / eps_norm).exp();
        if !w.all_lanes_finite() {
            return Err(BassMotError::NonFinite);
        }
        pi.push(w);
        topo.for_each_path_var(marginals, p_idx, |v, dx| {
            grad[v] += match dx {
                Some(d) => w * d,
                None => w,
            };
        });
    }
    Ok((grad, pi))
}

/// Stabilized log-domain Sinkhorn-coordinate warm-start sweeps at regularization `eps_norm`.
fn sinkhorn_warm_start(
    topo: &MotTopology,
    marginals: &[DiscreteMarginal<f64>],
    norm_cost: &[f64],
    theta: &mut [f64],
    eps_norm: f64,
    sweeps: usize,
) {
    let m = topo.dims.len();
    let np = topo.paths.len();
    let mut alpha = vec![0.0; np];
    let recompute_alpha = |theta: &[f64], alpha: &mut [f64]| {
        for (p_idx, slot) in alpha.iter_mut().enumerate() {
            let h_val = topo.path_hedge_val(marginals, theta, p_idx);
            *slot = (h_val - norm_cost[p_idx]) / eps_norm;
        }
    };
    for _ in 0..sweeps {
        recompute_alpha(theta, &mut alpha);
        // Log-domain Sinkhorn scaling on free static potentials u_m(i_m).
        for t in 0..m {
            let nt = topo.dims[t];
            let mut max_a = vec![f64::NEG_INFINITY; nt];
            for (p_idx, path) in topo.paths.iter().enumerate() {
                let it = path[t];
                if alpha[p_idx] > max_a[it] {
                    max_a[it] = alpha[p_idx];
                }
            }
            let mut sum_e = vec![0.0; nt];
            for (p_idx, path) in topo.paths.iter().enumerate() {
                let it = path[t];
                if max_a[it].is_finite() {
                    sum_e[it] += (alpha[p_idx] - max_a[it]).exp();
                }
            }
            let mut delta_u = vec![0.0; nt];
            for i in 0..nt {
                if let Some(v) = topo.u_var[t][i]
                    && sum_e[i] > 0.0
                {
                    let lse = max_a[i] + sum_e[i].ln();
                    let du = eps_norm * (marginals[t].probabilities[i].ln() - lse);
                    theta[v] += du;
                    delta_u[i] = du / eps_norm;
                }
            }
            for (p_idx, path) in topo.paths.iter().enumerate() {
                alpha[p_idx] += delta_u[path[t]];
            }
        }
        // Stabilized 1D Newton scaling on active dynamic martingale hedges h_m(prefix).
        for t in 0..m - 1 {
            let nc = topo.prefix_counts[t];
            let mut max_a = vec![f64::NEG_INFINITY; nc];
            for (p_idx, prefs) in topo.path_prefixes.iter().enumerate() {
                let pid = prefs[t];
                if alpha[p_idx] > max_a[pid] {
                    max_a[pid] = alpha[p_idx];
                }
            }
            let mut num = vec![0.0; nc];
            let mut den = vec![0.0; nc];
            for (p_idx, path) in topo.paths.iter().enumerate() {
                let pid = topo.path_prefixes[p_idx][t];
                if topo.h_var[t][pid].is_some() && max_a[pid].is_finite() {
                    let w = (alpha[p_idx] - max_a[pid]).exp();
                    let dx = (marginals[t + 1].support[path[t + 1]]
                        - marginals[t].support[path[t]])
                        / topo.h_scale[t][pid];
                    num[pid] += w * dx;
                    den[pid] += w * dx * dx;
                }
            }
            let mut delta_h = vec![0.0; nc];
            for pid in 0..nc {
                if let Some(v) = topo.h_var[t][pid]
                    && den[pid] > 1e-30
                {
                    let dh =
                        (-eps_norm * (num[pid] / den[pid])).clamp(-2.0 * eps_norm, 2.0 * eps_norm);
                    theta[v] += dh;
                    delta_h[pid] = dh / eps_norm;
                }
            }
            for (p_idx, path) in topo.paths.iter().enumerate() {
                let pid = topo.path_prefixes[p_idx][t];
                if topo.h_var[t][pid].is_some() {
                    let dx = (marginals[t + 1].support[path[t + 1]]
                        - marginals[t].support[path[t]])
                        / topo.h_scale[t][pid];
                    alpha[p_idx] += delta_h[pid] * dx;
                }
            }
        }
    }
}

/// Solves one entropic MOT direction ($\min \mathbb{E}_\pi[\mathrm{sign}\cdot\Phi] - \varepsilon S(\pi)$)
/// via $\varepsilon$-continuation, stabilized log-domain Sinkhorn scaling, damped Newton, and IFT AD.
#[allow(clippy::too_many_arguments)]
fn solve_entropic_direction<T: Real>(
    topo: &MotTopology,
    marginals_f64: &[DiscreteMarginal<f64>],
    marginals_t: &[DiscreteMarginal<T>],
    payoffs_f64: &[f64],
    payoffs_t: &[T],
    c_scale: f64,
    sign: f64,
    eps_t: T,
    max_iters: usize,
    tol: f64,
    any_derivs: bool,
) -> Result<(T, T, MultiPeriodMotDualHedge<T>, f64, f64), BassMotError> {
    let norm_cost_f64: Vec<f64> = payoffs_f64.iter().map(|&c| sign * c / c_scale).collect();
    let target_eps = eps_t.val() / c_scale;
    let nv = topo.n_vars;
    let mut theta = vec![0.0; nv];

    // Geometric continuation schedule from moderate regularization down to target_eps.
    let mut schedule = Vec::new();
    let mut cur = target_eps.max(0.25);
    while cur > target_eps * 1.001 {
        schedule.push(cur);
        cur = (cur * 0.35).max(target_eps);
    }
    schedule.push(target_eps);

    for (stage_idx, &stage_eps) in schedule.iter().enumerate() {
        let is_final = stage_idx + 1 == schedule.len();
        let stage_tol = if is_final { tol } else { (tol * 1e4).max(1e-7) };
        let stage_iters = if is_final {
            max_iters
        } else {
            max_iters.min(35)
        };
        sinkhorn_warm_start(
            topo,
            marginals_f64,
            &norm_cost_f64,
            &mut theta,
            stage_eps,
            8,
        );
        let EntropicEval {
            mut obj,
            mut grad,
            hess: mut hess_opt,
            ..
        } = entropic_dual_eval_f64(topo, marginals_f64, &norm_cost_f64, &theta, stage_eps, true)?;
        let mut g_norm = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let mut damping = 1e-10;
        for _ in 0..stage_iters {
            if g_norm <= stage_tol {
                break;
            }
            let hess = hess_opt.as_ref().unwrap();
            let rhs = DVector::from_column_slice(&grad);
            let mut step_vec = None;
            for _ in 0..10 {
                let mut h_reg = hess.clone();
                for i in 0..nv {
                    h_reg[(i, i)] += damping;
                }
                if let Some(chol) = h_reg.cholesky() {
                    step_vec = Some(chol.solve(&rhs));
                    break;
                }
                damping = (damping * 10.0).max(1e-10);
            }
            let dir = match step_vec {
                Some(d) => d,
                None => hess
                    .clone()
                    .svd(true, true)
                    .solve(&rhs, 1e-12)
                    .map_err(|_| BassMotError::Numerical("entropic MOT Newton SVD failed"))?,
            };
            let slope = -grad.iter().zip(dir.iter()).map(|(g, d)| g * d).sum::<f64>();
            let mut alpha = 1.0;
            let mut accepted = false;
            while alpha >= 1e-12 {
                let cand: Vec<f64> = theta
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v - alpha * dir[i])
                    .collect();
                if let Ok(cand_eval) = entropic_dual_eval_f64(
                    topo,
                    marginals_f64,
                    &norm_cost_f64,
                    &cand,
                    stage_eps,
                    false,
                ) {
                    let cand_gn = cand_eval
                        .grad
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0_f64, f64::max);
                    if cand_eval.obj <= obj + 1e-4 * alpha * slope.min(0.0) + 1e-14 * obj.abs()
                        || cand_gn < g_norm
                    {
                        theta = cand;
                        let ev2 = entropic_dual_eval_f64(
                            topo,
                            marginals_f64,
                            &norm_cost_f64,
                            &theta,
                            stage_eps,
                            true,
                        )?;
                        obj = ev2.obj;
                        grad = ev2.grad;
                        hess_opt = ev2.hess;
                        g_norm = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                        damping = (damping * 0.25).max(1e-13);
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                damping *= 10.0;
                if damping > 1e4 {
                    break;
                }
            }
        }
        if is_final && g_norm > tol.max(1e-12) {
            return Err(BassMotError::NotConverged);
        }
    }

    // Verify full primal marginal and martingale feasibility (including pinned gauge states).
    let EntropicEval {
        hess: hess_star,
        pi: pi_f64,
        ..
    } = entropic_dual_eval_f64(
        topo,
        marginals_f64,
        &norm_cost_f64,
        &theta,
        target_eps,
        true,
    )?;
    let (marg_err, mart_err) = check_coupling_feasibility(
        &topo.dims,
        &topo.prefix_counts,
        &topo.paths,
        &topo.path_prefixes,
        marginals_f64,
        &pi_f64,
    );
    let feas_tol =
        (10.0 * tol).max(1e-12) + 4.0 * (topo.input_prob_mismatch + topo.input_mean_mismatch);
    if marg_err > feas_tol || mart_err / topo.x_scale > feas_tol {
        return Err(BassMotError::NotConverged);
    }

    // Implicit Function Theorem AD lift of converged dual optimum theta* in <T: Real>.
    // Always use SVD with relative singular-value cutoff (never zero-tolerance LU try_inverse)
    // so any residual near-nullspace is cleanly pseudoinverted without O(1e16) blowup.
    let norm_cost_t: Vec<T> = payoffs_t.iter().map(|&c| c * (sign / c_scale)).collect();
    let eps_norm_t = eps_t / c_scale;
    let mut theta_t: Vec<T> = theta.iter().map(|&v| T::from_f64(v)).collect();
    if any_derivs && nv > 0 {
        let hmat = hess_star.unwrap();
        let svd = hmat.svd(true, true);
        let sigma_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
        if !sigma_max.is_finite() || sigma_max <= 0.0 {
            return Err(BassMotError::Numerical(
                "entropic MOT IFT Hessian inversion failed",
            ));
        }
        let inv = svd
            .pseudo_inverse(1e-11 * sigma_max)
            .map_err(|_| BassMotError::Numerical("entropic MOT IFT Hessian inversion failed"))?;
        ift_lift_vec(&mut theta_t, &inv, |th| {
            Ok(entropic_kkt_grad_t(topo, marginals_t, &norm_cost_t, th, eps_norm_t)?.0)
        })?;
    }
    let (_, pi_t) = entropic_kkt_grad_t(topo, marginals_t, &norm_cost_t, &theta_t, eps_norm_t)?;
    let hedge = topo.unpack_hedge(&theta_t, c_scale, sign);
    let mut dual_val = T::zero();
    for (t, marg) in marginals_t.iter().enumerate() {
        for (i, &p) in marg.probabilities.iter().enumerate() {
            dual_val += p * hedge.static_potentials[t][i];
        }
    }
    // Include stationary sum(pi)-1 correction so envelope theorem holds identically.
    let mut sum_pi_t = T::zero();
    let mut primal_exp = T::zero();
    for (&w, &c) in pi_t.iter().zip(payoffs_t) {
        sum_pi_t += w;
        primal_exp += w * c;
    }
    let entropic_bound = dual_val - eps_t * (sum_pi_t - T::one()) * sign;
    if !entropic_bound.all_lanes_finite()
        || !primal_exp.all_lanes_finite()
        || hedge
            .static_potentials
            .iter()
            .flatten()
            .chain(hedge.dynamic_hedges.iter().flatten())
            .any(|v| !v.all_lanes_finite())
    {
        return Err(BassMotError::NonFinite);
    }
    Ok((entropic_bound, primal_exp, hedge, marg_err, mart_err))
}

fn check_coupling_feasibility(
    dims: &[usize],
    prefix_counts: &[usize],
    paths: &[Vec<usize>],
    path_prefixes: &[Vec<usize>],
    marginals: &[DiscreteMarginal<f64>],
    pi: &[f64],
) -> (f64, f64) {
    let m = dims.len();
    let mut max_marg = 0.0_f64;
    for (t, marg) in marginals.iter().enumerate() {
        let mut sums = vec![0.0; dims[t]];
        for (p_idx, path) in paths.iter().enumerate() {
            sums[path[t]] += pi[p_idx];
        }
        for (s, &p) in sums.iter().zip(&marg.probabilities) {
            max_marg = max_marg.max((s - p).abs());
        }
    }
    let mut max_mart = 0.0_f64;
    for t in 0..m - 1 {
        let mut sums = vec![0.0; prefix_counts[t]];
        for (p_idx, path) in paths.iter().enumerate() {
            let pid = path_prefixes[p_idx][t];
            let dx = marginals[t + 1].support[path[t + 1]] - marginals[t].support[path[t]];
            sums[pid] += pi[p_idx] * dx;
        }
        for s in sums {
            max_mart = max_mart.max(s.abs());
        }
    }
    (max_marg, max_mart)
}

struct ProductGrid {
    paths: Vec<Vec<usize>>,
    prefixes: Vec<Vec<usize>>,
}

/// Enumerates all product-grid paths $\prod_m \mathrm{supp}(\mu_m)$ and their row-major prefixes.
fn enumerate_product_grid_paths(
    marginals: &[DiscreteMarginal<f64>],
    dims: &[usize],
) -> Result<ProductGrid, BassMotError> {
    let m = dims.len();
    let active: Vec<Vec<usize>> = marginals
        .iter()
        .map(|marg| {
            (0..marg.support.len())
                .filter(|&i| marg.probabilities[i] > 0.0)
                .collect()
        })
        .collect();
    let mut total_paths = 1usize;
    for a in &active {
        total_paths = total_paths
            .checked_mul(a.len())
            .filter(|&n| n <= MotTopology::MAX_PATHS)
            .ok_or(BassMotError::InvalidInput(
                "product path space exceeds 200,000 paths for LP certification",
            ))?;
    }
    let mut paths = Vec::with_capacity(total_paths);
    let mut prefixes = Vec::with_capacity(total_paths);
    let mut pos = vec![0usize; m];
    loop {
        let path: Vec<usize> = (0..m).map(|t| active[t][pos[t]]).collect();
        let mut prefs = Vec::with_capacity(m - 1);
        let mut idx = 0usize;
        for t in 0..m - 1 {
            idx = if t == 0 {
                path[0]
            } else {
                idx * dims[t] + path[t]
            };
            prefs.push(idx);
        }
        paths.push(path);
        prefixes.push(prefs);
        let mut d = m;
        while d > 0 {
            d -= 1;
            pos[d] += 1;
            if pos[d] < active[d].len() {
                break;
            }
            pos[d] = 0;
            if d == 0 {
                return Ok(ProductGrid { paths, prefixes });
            }
        }
    }
}

struct LpDirResult {
    value: f64,
    duality_gap: f64,
    marg_err: f64,
    mart_err: f64,
    max_viol: f64,
    hedge: MultiPeriodMotDualHedge<f64>,
}

/// Cross-certifies exact zero-regularization primal/dual multi-period MOT LP bounds via `microlp`
/// over the FULL product grid $\prod_m \mathrm{supp}(\mu_m)$ so returned dual hedges satisfy
/// pointwise sub-/super-replication on every product-grid path (including contact-crossing paths).
fn certify_lp_bounds(
    topo: &MotTopology,
    marginals: &[DiscreteMarginal<f64>],
    prod_paths: &[Vec<usize>],
    prod_prefixes: &[Vec<usize>],
    prod_payoffs: &[f64],
    c_scale: f64,
) -> Result<LpMotCertification, BassMotError> {
    let c_scale_lp = prod_payoffs.iter().map(|v| v.abs()).fold(c_scale, f64::max);
    let lp_feas = (1e-10_f64).max(4.0 * (topo.input_prob_mismatch + topo.input_mean_mismatch));

    let solve_lp = |sign: f64| -> Result<LpDirResult, BassMotError> {
        let m = topo.dims.len();
        let np = prod_paths.len();
        let mut lp = Problem::new(OptimizationDirection::Minimize);
        let vars: Vec<_> = prod_payoffs
            .iter()
            .map(|&c| lp.add_var(sign * c / c_scale_lp, (0.0, f64::INFINITY)))
            .collect();
        let mut marg_con = Vec::with_capacity(m);
        for (t, marg) in marginals.iter().enumerate() {
            let mut buckets: Vec<Vec<(microlp::Variable, f64)>> = vec![Vec::new(); topo.dims[t]];
            for (p_idx, path) in prod_paths.iter().enumerate() {
                buckets[path[t]].push((vars[p_idx], 1.0));
            }
            let mut cons_t = Vec::with_capacity(topo.dims[t]);
            for (i, bucket) in buckets.into_iter().enumerate() {
                if marg.probabilities[i] > 0.0 {
                    cons_t.push(Some(lp.add_constraint(bucket, Eq, marg.probabilities[i])));
                } else {
                    cons_t.push(None);
                }
            }
            marg_con.push(cons_t);
        }
        let mut mart_con = Vec::with_capacity(m - 1);
        let mut mart_scale = Vec::with_capacity(m - 1);
        for t in 0..m - 1 {
            let nc = topo.prefix_counts[t];
            let mut scales = vec![0.0_f64; nc];
            for (p_idx, path) in prod_paths.iter().enumerate() {
                let pid = prod_prefixes[p_idx][t];
                let dx =
                    (marginals[t + 1].support[path[t + 1]] - marginals[t].support[path[t]]).abs();
                scales[pid] = scales[pid].max(dx);
            }
            let mut buckets: Vec<Vec<(microlp::Variable, f64)>> = vec![Vec::new(); nc];
            for (p_idx, path) in prod_paths.iter().enumerate() {
                let pid = prod_prefixes[p_idx][t];
                let s = scales[pid];
                if s > 0.0 {
                    let dx =
                        (marginals[t + 1].support[path[t + 1]] - marginals[t].support[path[t]]) / s;
                    if dx != 0.0 {
                        buckets[pid].push((vars[p_idx], dx));
                    }
                }
            }
            let mut cons_t = Vec::with_capacity(nc);
            for bucket in buckets {
                if !bucket.is_empty() {
                    cons_t.push(Some(lp.add_constraint(bucket, Eq, 0.0)));
                } else {
                    cons_t.push(None);
                }
            }
            mart_con.push(cons_t);
            mart_scale.push(scales);
        }
        let mut options = SolveOptions::default();
        options.tolerances.feasibility = lp_feas;
        options.tolerances.prune_epsilon = 1e-14;
        let sol = lp
            .solve_with(options)
            .map_err(|e| match e {
                microlp::Error::Infeasible => BassMotError::ConvexOrderViolation,
                _ => BassMotError::Numerical("microlp solver error"),
            })?
            .into_solution()
            .map_err(|_| BassMotError::NotConverged)?;
        if sol.status() != SolutionStatus::Optimal {
            return Err(BassMotError::NotConverged);
        }
        let mut pi = Vec::with_capacity(np);
        let mut primal_val = 0.0;
        for (p_idx, &v) in vars.iter().enumerate() {
            let w = sol[v].max(0.0);
            if !w.is_finite() {
                return Err(BassMotError::NonFinite);
            }
            pi.push(w);
            primal_val += w * prod_payoffs[p_idx];
        }
        let mut static_potentials = Vec::with_capacity(m);
        for t in 0..m {
            let mut row = vec![0.0; topo.dims[t]];
            for (i, c_opt) in marg_con[t].iter().enumerate() {
                if let Some(c) = *c_opt {
                    let d = sol
                        .dual(c)
                        .filter(|v| v.is_finite())
                        .ok_or(BassMotError::Numerical("non-finite LP marginal dual"))?;
                    row[i] = d * sign * c_scale_lp;
                }
            }
            static_potentials.push(row);
        }
        let mut dynamic_hedges = Vec::with_capacity(m - 1);
        for t in 0..m - 1 {
            let mut row = vec![0.0; topo.prefix_counts[t]];
            for (pid, c_opt) in mart_con[t].iter().enumerate() {
                if let Some(c) = *c_opt {
                    let d = sol
                        .dual(c)
                        .filter(|v| v.is_finite())
                        .ok_or(BassMotError::Numerical("non-finite LP martingale dual"))?;
                    row[pid] = d * sign * c_scale_lp / mart_scale[t][pid];
                }
            }
            dynamic_hedges.push(row);
        }
        let hedge = MultiPeriodMotDualHedge {
            static_potentials,
            dynamic_hedges,
        };
        let mut dual_val = 0.0;
        for (t, marg) in marginals.iter().enumerate() {
            for (&p, &u) in marg.probabilities.iter().zip(&hedge.static_potentials[t]) {
                dual_val += p * u;
            }
        }
        // Measure pointwise sub-/super-replication violation over ALL product-grid paths.
        let mut max_viol = 0.0_f64;
        for (p_idx, path) in prod_paths.iter().enumerate() {
            let hv = hedge.evaluate_path(marginals, path);
            let viol = if sign > 0.0 {
                (hv - prod_payoffs[p_idx]).max(0.0)
            } else {
                (prod_payoffs[p_idx] - hv).max(0.0)
            };
            max_viol = max_viol.max(viol);
        }
        let (marg_err, mart_err) = check_coupling_feasibility(
            &topo.dims,
            &topo.prefix_counts,
            prod_paths,
            prod_prefixes,
            marginals,
            &pi,
        );
        Ok(LpDirResult {
            value: primal_val,
            duality_gap: (primal_val - dual_val).abs(),
            marg_err,
            mart_err,
            max_viol,
            hedge,
        })
    };

    let low = solve_lp(1.0)?;
    let up = solve_lp(-1.0)?;
    Ok(LpMotCertification {
        exact_lower_bound: low.value,
        exact_upper_bound: up.value,
        lower_duality_gap: low.duality_gap,
        upper_duality_gap: up.duality_gap,
        max_marginal_error: low.marg_err.max(up.marg_err),
        max_martingale_error: low.mart_err.max(up.mart_err),
        max_sub_replication_violation: low.max_viol,
        max_super_replication_violation: up.max_viol,
        lower_hedge: low.hedge,
        upper_hedge: up.hedge,
    })
}

/// Solves multi-period entropic MOT sub- and super-replication bounds for a built-in
/// path-dependent payoff, with optional exact `microlp` LP certification and IFT AD.
pub fn solve_multiperiod_mot_bounds<T: Real>(
    spec: &MultiPeriodMotSpec<T>,
    payoff: &MultiPeriodMotPayoff<T>,
) -> Result<MultiPeriodMotReport<T>, BassMotError> {
    TapeScope::rollback_on_err(|| {
        let m = spec.marginals.len();
        if m < 2 {
            return Err(BassMotError::InvalidInput("MOT requires >= 2 marginals"));
        }
        let forward_t = spec.marginals[0]
            .support
            .iter()
            .zip(&spec.marginals[0].probabilities)
            .fold(T::zero(), |acc, (&x, &p)| acc + x * p);
        match payoff {
            MultiPeriodMotPayoff::ForwardStartCall {
                start_period,
                end_period,
                rel_strike,
            } => {
                if *start_period >= *end_period || *end_period >= m {
                    return Err(BassMotError::InvalidInput(
                        "forward-start periods must satisfy 0 <= start < end < M",
                    ));
                }
                if !rel_strike.all_lanes_finite() || rel_strike.val() < 0.0 {
                    return Err(BassMotError::InvalidInput("invalid forward-start strike"));
                }
                if spec.marginals[*start_period]
                    .support
                    .iter()
                    .any(|x| x.val() <= 0.0)
                {
                    return Err(BassMotError::InvalidInput(
                        "forward-start requires strictly positive start-period support",
                    ));
                }
                let (s_idx, e_idx, k) = (*start_period, *end_period, *rel_strike);
                solve_multiperiod_mot_bounds_with_payoff(spec, |path| {
                    (path[e_idx] / path[s_idx] - k).max_val(T::zero())
                })
            }
            MultiPeriodMotPayoff::CliquetCapped {
                local_floor,
                local_cap,
                global_floor,
                global_cap,
            } => {
                if ![local_floor, local_cap, global_floor, global_cap]
                    .iter()
                    .all(|v| v.all_lanes_finite())
                    || local_floor.val() > local_cap.val()
                    || global_floor.val() > global_cap.val()
                {
                    return Err(BassMotError::InvalidInput("invalid cliquet caps/floors"));
                }
                if forward_t.val() <= 0.0
                    || spec
                        .marginals
                        .iter()
                        .any(|marg| marg.support.iter().any(|x| x.val() <= 0.0))
                {
                    return Err(BassMotError::InvalidInput(
                        "cliquet requires strictly positive supports",
                    ));
                }
                let (lf, lc, gf, gc) = (*local_floor, *local_cap, *global_floor, *global_cap);
                solve_multiperiod_mot_bounds_with_payoff(spec, |path| {
                    eval_cliquet_payoff(forward_t, path, lf, lc, gf, gc)
                })
            }
            MultiPeriodMotPayoff::DiscreteLookbackCall { strike } => {
                if !strike.all_lanes_finite() {
                    return Err(BassMotError::NonFinite);
                }
                let k = *strike;
                solve_multiperiod_mot_bounds_with_payoff(spec, |path| {
                    let mut hi = path[0];
                    for &s in &path[1..] {
                        hi = hi.max_val(s);
                    }
                    (hi - k).max_val(T::zero())
                })
            }
            MultiPeriodMotPayoff::ArithmeticAsianCall { strike } => {
                if !strike.all_lanes_finite() {
                    return Err(BassMotError::NonFinite);
                }
                let k = *strike;
                let inv_m = 1.0 / (m as f64);
                solve_multiperiod_mot_bounds_with_payoff(spec, |path| {
                    let sum = path.iter().copied().fold(T::zero(), |a, b| a + b);
                    (sum * inv_m - k).max_val(T::zero())
                })
            }
        }
    })
}

/// Solves multi-period entropic MOT sub- and super-replication bounds for a custom
/// path-dependent payoff closure $\Phi(S_{T_1}, \dots, S_{T_M})$ with IFT AD and
/// optional exact `microlp` LP cross-certification.
///
/// Wrapped in [`TapeScope::rollback_on_err`] so error paths restore reverse tapes cleanly.
pub fn solve_multiperiod_mot_bounds_with_payoff<T: Real, F>(
    spec: &MultiPeriodMotSpec<T>,
    payoff: F,
) -> Result<MultiPeriodMotReport<T>, BassMotError>
where
    F: Fn(&[T]) -> T,
{
    TapeScope::rollback_on_err(|| {
        if !spec.epsilon.all_lanes_finite()
            || spec.epsilon.val() <= 0.0
            || spec.max_iterations == 0
            || !spec.tolerance.is_finite()
            || spec.tolerance <= 0.0
        {
            return Err(BassMotError::InvalidInput(
                "require finite epsilon > 0, tolerance > 0, and max_iterations > 0",
            ));
        }
        for marg in &spec.marginals {
            if marg
                .support
                .iter()
                .chain(&marg.probabilities)
                .any(|v| !v.all_lanes_finite())
            {
                return Err(BassMotError::NonFinite);
            }
        }
        let marginals_f64: Vec<DiscreteMarginal<f64>> = spec
            .marginals
            .iter()
            .map(|marg| DiscreteMarginal {
                support: marg.support.iter().map(|v| v.val()).collect(),
                probabilities: marg.probabilities.iter().map(|v| v.val()).collect(),
            })
            .collect();
        let topo = MotTopology::build(&marginals_f64)?;
        let m = topo.dims.len();
        let mut path_buf = vec![T::zero(); m];
        let mut payoffs_t = Vec::with_capacity(topo.paths.len());
        let mut payoffs_f64 = Vec::with_capacity(topo.paths.len());
        let mut max_abs_c = 0.0_f64;
        for path in &topo.paths {
            for t in 0..m {
                path_buf[t] = spec.marginals[t].support[path[t]];
            }
            let val = payoff(&path_buf);
            if !val.all_lanes_finite() {
                return Err(BassMotError::NonFinite);
            }
            max_abs_c = max_abs_c.max(val.val().abs());
            payoffs_f64.push(val.val());
            payoffs_t.push(val);
        }
        let c_scale = max_abs_c.max(1.0);
        let any_derivs = spec.epsilon.has_nonzero_derivative_lanes()
            || spec.marginals.iter().any(|marg| {
                marg.support
                    .iter()
                    .chain(&marg.probabilities)
                    .any(|v| v.has_nonzero_derivative_lanes())
            })
            || payoffs_t.iter().any(|v| v.has_nonzero_derivative_lanes());

        let (ent_low, prim_low, low_hedge, low_me, low_mte) = solve_entropic_direction(
            &topo,
            &marginals_f64,
            &spec.marginals,
            &payoffs_f64,
            &payoffs_t,
            c_scale,
            1.0,
            spec.epsilon,
            spec.max_iterations,
            spec.tolerance,
            any_derivs,
        )?;
        let (ent_up, prim_up, up_hedge, up_me, up_mte) = solve_entropic_direction(
            &topo,
            &marginals_f64,
            &spec.marginals,
            &payoffs_f64,
            &payoffs_t,
            c_scale,
            -1.0,
            spec.epsilon,
            spec.max_iterations,
            spec.tolerance,
            any_derivs,
        )?;
        let lp_cert = if spec.certify_lp {
            let prod_grid = enumerate_product_grid_paths(&marginals_f64, &topo.dims)?;
            let mut prod_payoffs = Vec::with_capacity(prod_grid.paths.len());
            let mut eval_err: Option<BassMotError> = None;
            let _ = TapeScope::rollback_on_err(|| -> Result<(), ()> {
                for path in &prod_grid.paths {
                    for t in 0..m {
                        path_buf[t] = T::from_f64(marginals_f64[t].support[path[t]]);
                    }
                    let val = payoff(&path_buf);
                    if !val.val().is_finite() {
                        eval_err = Some(BassMotError::NonFinite);
                        return Err(());
                    }
                    prod_payoffs.push(val.val());
                }
                Err(())
            });
            if let Some(e) = eval_err {
                return Err(e);
            }
            Some(certify_lp_bounds(
                &topo,
                &marginals_f64,
                &prod_grid.paths,
                &prod_grid.prefixes,
                &prod_payoffs,
                c_scale,
            )?)
        } else {
            None
        };
        Ok(MultiPeriodMotReport {
            entropic_lower_bound: ent_low,
            entropic_upper_bound: ent_up,
            lower_primal_expectation: prim_low,
            upper_primal_expectation: prim_up,
            lower_hedge: low_hedge,
            upper_hedge: up_hedge,
            max_marginal_error: low_me.max(up_me),
            max_martingale_error: low_mte.max(up_mte),
            lp_certification: lp_cert,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ql_ad::Dual2;

    #[test]
    fn heat_kernel_exact_cubic_small_tau_dual2_has_zero_blowup() {
        // Exact cubic ln f(w) = 0.2 w + 0.015 w^2 + 0.002 w^3 on [0, 1] at w = 0.5:
        // y(0) = 0, y(1) = 0.217, y'(0) = 0.2, y'(1) = 0.236.
        let c = Dual2::<1>::from_f64;
        let log_f = HarmonicPchip {
            x: vec![c(0.0), c(1.0)],
            y: vec![c(0.0), c(0.217)],
            m: vec![c(0.2), c(0.236)],
        };
        let gh = probabilist_gauss_hermite(33).unwrap();
        let nodes = gh.nodes();
        let weights = gh.weights();
        // Exact analytic fixed-w derivatives at w = 0.5, tau = 0:
        // d/dtau sigma|_{0+} = 0.01379400..., d^2/dtau^2 sigma|_{0+} = 0.00198762...
        let expected_sig_d1 = 0.013_794_001_529_625;
        let expected_sig_d2 = 0.001_987_624_62;

        // Also test fixed-spot local_vol(tau, S = f(0.5)) = d/dw ln G(w(tau), tau) via micro-step
        // Dual<1> FD so second-derivative verification has no 1e-14/h^2 cancellation noise.
        let log_f_f64 = log_f.to_f64();
        let c1 = Dual::<1>::from_f64;
        let log_f_d1 = HarmonicPchip {
            x: vec![c1(0.0), c1(1.0)],
            y: vec![c1(0.0), c1(0.217)],
            m: vec![c1(0.2), c1(0.236)],
        };
        let target_log_s = c(log_f_f64.eval(0.5));
        let target_log_s_d1 = c1(target_log_s.val);
        let lv_d1 = |tau: f64| -> Dual<1> {
            let td = Dual::<1>::variable(tau, 0);
            let w = invert_log_g(&log_f_d1, target_log_s_d1, 0.5, td, nodes, weights).unwrap();
            heat_kernel_log_spot_and_vol(&log_f_d1, w, td, nodes, weights)
                .unwrap()
                .1
        };
        let h_d1 = 1e-6;
        let d1_0 = lv_d1(0.0);
        let d1_h = lv_d1(h_d1);
        let lv_fd_d1 = d1_0.d[0];
        let lv_fd_d2 = (d1_h.d[0] - d1_0.d[0]) / h_d1;

        for &tau in &[1e-8_f64, 1e-12_f64, 1e-16_f64, 1e-23_f64, 0.0_f64] {
            let tau_d2 = Dual2::<1>::variable(tau, 0);
            let (_, sig) =
                heat_kernel_log_spot_and_vol(&log_f, c(0.5), tau_d2, nodes, weights).unwrap();
            assert!(
                (sig.d1[0] - expected_sig_d1).abs() < 1e-6,
                "tau={tau}: d1={} vs {expected_sig_d1}",
                sig.d1[0]
            );
            assert!(
                (sig.d2[0][0] - expected_sig_d2).abs() < 1e-6,
                "tau={tau}: d2={} vs {expected_sig_d2}",
                sig.d2[0][0]
            );

            let w_d2 = invert_log_g(&log_f, target_log_s, 0.5, tau_d2, nodes, weights).unwrap();
            let (_, lv) =
                heat_kernel_log_spot_and_vol(&log_f, w_d2, tau_d2, nodes, weights).unwrap();
            assert!(
                (lv.d1[0] - lv_fd_d1).abs() < 1e-6,
                "lv tau={tau}: d1={} vs {lv_fd_d1}",
                lv.d1[0]
            );
            assert!(
                (lv.d2[0][0] - lv_fd_d2).abs() < 1e-6,
                "lv tau={tau}: d2={} vs {lv_fd_d2}",
                lv.d2[0][0]
            );
        }
    }
}
