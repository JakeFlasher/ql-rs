//! Multi-Asset Local-Stochastic Correlation (`LSC`) Joint Index–Constituent Smile Calibration,
//! Nonlinear Dispersion & Realized-Correlation Derivatives, and Worst-Of Autocallable / Barrier
//! 8-Lane `ArenaTape<F64x8>` SIMD-AAD Engine.
//!
//! # Mathematical Architecture
//!
//! **1. Marginal-Exact Constituent Local-Vol + $O(d)$ Cholesky-Free Strictly-SPD Convex-Factor
//! Jacobi LSC** (Langnau 2010; Reghai 2010; Guyon 2014–2017; van Emmerich 2006):
//! Constituents $S_{i,t}$ ($i = 1, \dots, d$) evolve under their exact Dupire local-volatility
//! surfaces $\sigma_{\mathrm{LV}, i}(t, S_{i,t})$ and deterministic carry $(r(t) - q_i)$ with
//! dynamic correlation matrix
//! $\Sigma(t, I_t, \alpha_t) = (1 - \lambda(t, I_t, \alpha_t)) R^{(0)} + \lambda(t, I_t, \alpha_t)\mathbf{1}\mathbf{1}^\top$
//! ($\lambda \in [0, \lambda_{\max}] \subset [0, 1)$), where $R^{(0)} = L_0 L_0^\top$ is
//! validated strictly SPD and factored once at $t = 0$. Correlated increments are mixed in
//! $O(d)$ FMA operations without per-path Cholesky via
//! $\Delta W = [\sqrt{1 - \lambda}(L_0 \varepsilon) + \sqrt{\lambda}\varepsilon_{\mathrm{sys}}\mathbf{1}]\sqrt{\Delta t}$,
//! preserving $\mathrm{Cov}(\Delta W \mid \mathcal{F}_t) = \Sigma(\lambda)\Delta t$ and unit
//! marginal variance $\mathrm{Var}(\Delta W_i \mid \mathcal{F}_t) = \Delta t$ identically.
//! The bounded Jacobi factor evolves as
//! $d\alpha_t = \kappa_\rho(\bar\alpha - \alpha_t)\,dt + \xi_\rho\sqrt{1 - \alpha_t^2}\,dB_t^\rho$
//! with $dB_t^\rho = \eta_{\rho I}\,dW_{\mathrm{sys},t} + \sqrt{1 - \eta_{\rho I}^2}\,dW_{\perp,t}$.
//!
//! **2. Dual Gyöngy Markovian-Projection Calibrators** ([`calibration`]):
//! [`LangnauQuantileLcCalibrator`] (deterministic `<T: Real>` comonotonic quantile matching via
//! 1D Brent+Newton + [`ql_ad::try_ift_lift_1d`] and exact [`ql_ad::IftSystemSensitivity`] quote
//! pullbacks) and [`GuyonParticleLscCalibrator`] (McKean–Vlasov particle calibration with
//! Nadaraya–Watson quartic-biweight conditional expectations and $C^2$ PCHIP strike
//! interpolation).
//!
//! **3. Exotic Valuation & 8-Lane `ArenaTape<F64x8>` SIMD-AAD Suite** ([`pricing_simd`]):
//! Nonlinear realized variance, volatility, and corridor dispersion options; realized
//! correlation swaps and options; LSC-calibrated multi-asset worst-of autocallables
//! (`StepDown`, `PhoenixMemory`) and knock-in/knock-out barriers; and index/constituent
//! European options.

pub mod calibration;
pub mod pricing_simd;

pub use calibration::*;
pub use pricing_simd::*;

use pricing_simd::{LscAdNum, RealAd};
use ql_ad::{IftSystemSensitivity, Real, TapeScope};
use ql_instruments::OptionType;
use ql_math::PhiloxRng;
use thiserror::Error;

/// SIMD lane width of [`ArenaTape<F64x8>`](ql_ad::ArenaTape).
pub const LSC_SIMD_LANES: usize = 8;

/// Maximum supported constituent asset count $d$.
pub const MAX_LSC_ASSETS: usize = 64;

/// Maximum supported simulation time steps $M$.
pub const MAX_LSC_STEPS: usize = 4_096;

/// Maximum supported strike grid nodes per time slice.
pub const MAX_LSC_STRIKES: usize = 512;

/// Maximum supported Monte Carlo valuation paths.
pub const MAX_LSC_PATHS: usize = 2_000_000;

/// Maximum supported Guyon McKean–Vlasov calibration particles.
pub const MAX_LSC_PARTICLES: usize = 500_000;

pub(crate) const MIN_CHOLESKY_PIVOT: f64 = 1e-12;
pub(crate) const MIN_DUPIRE_DENOM: f64 = 1e-6;
pub(crate) const MIN_VOL_FLOOR: f64 = 1e-5;
pub(crate) const MAX_VOL_CAP: f64 = 5.0;
pub(crate) const JACOBI_SMOOTH_START: f64 = 0.98;
pub(crate) const JACOBI_CLAMP_MAX: f64 = 0.999;

/// Typed errors for LSC calibration, validation, and 8-lane SIMD-AAD exotic valuation.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum LscExoticError {
    /// Invalid numerical parameter, schedule, strike, barrier, or configuration.
    #[error("invalid LSC exotic input: {0}")]
    InvalidInput(String),
    /// Mismatched asset, expiry, strike, or matrix dimension.
    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },
    /// Non-symmetric, non-unit-diagonal, or non-strictly-SPD base correlation matrix $R^{(0)}$.
    #[error("invalid base correlation matrix: {0}")]
    InvalidCorrelation(String),
    /// Static or calendar arbitrage detected in an input implied volatility surface.
    #[error("surface arbitrage violation: {0}")]
    NoArbitrageViolation(String),
    /// Calibration root-finder, IFT Jacobian, or particle projection failure.
    #[error("LSC calibration failed: {0}")]
    CalibrationFailed(String),
    /// Requested asset count, grid size, path count, or particle count exceeds work cap.
    #[error("LSC work limit exceeded: {0}")]
    WorkLimitExceeded(String),
    /// Scalar or SIMD AD tape scope error.
    #[error("AD tape error: {0}")]
    TapeError(String),
    /// Non-finite intermediate or final numerical result.
    #[error("numerical failure: {0}")]
    Numerical(String),
}

pub(crate) fn check_dim(
    expected: usize,
    actual: usize,
    context: &'static str,
) -> Result<(), LscExoticError> {
    if expected != actual {
        return Err(LscExoticError::DimensionMismatch {
            expected,
            actual,
            context,
        });
    }
    Ok(())
}

/// Validates a symmetric unit-diagonal strictly-SPD correlation matrix and returns its
/// row-major lower-triangular Cholesky factor $L_0$ ($L_0 L_0^\top = R^{(0)}$).
pub fn cholesky_spd<T: Real>(corr: &[Vec<T>]) -> Result<Vec<T>, LscExoticError> {
    TapeScope::rollback_on_err(|| {
        let d = corr.len();
        if d == 0 {
            return Err(LscExoticError::InvalidCorrelation(
                "correlation matrix cannot be empty".into(),
            ));
        }
        if d > MAX_LSC_ASSETS {
            return Err(LscExoticError::WorkLimitExceeded(format!(
                "asset count {d} exceeds MAX_LSC_ASSETS ({MAX_LSC_ASSETS})"
            )));
        }
        for (i, row) in corr.iter().enumerate() {
            if row.len() != d {
                return Err(LscExoticError::DimensionMismatch {
                    expected: d,
                    actual: row.len(),
                    context: "base_correlation row",
                });
            }
            if !row[i].all_lanes_finite() || (row[i].val() - 1.0).abs() > 1e-10 {
                return Err(LscExoticError::InvalidCorrelation(format!(
                    "diagonal entry ({i},{i}) must equal 1.0"
                )));
            }
            for j in 0..i {
                let a = row[j];
                let b = corr[j][i];
                if !a.all_lanes_finite() || !b.all_lanes_finite() {
                    return Err(LscExoticError::InvalidCorrelation(
                        "non-finite correlation entry".into(),
                    ));
                }
                if (a.val() - b.val()).abs() > 1e-10 {
                    return Err(LscExoticError::InvalidCorrelation(format!(
                        "correlation matrix is not symmetric at ({i},{j})"
                    )));
                }
                if a.val().abs() >= 1.0 {
                    return Err(LscExoticError::InvalidCorrelation(format!(
                        "off-diagonal entry ({i},{j}) = {} must lie in (-1, 1) for strict SPD",
                        a.val()
                    )));
                }
            }
        }
        let mut l = vec![T::zero(); d * d];
        for i in 0..d {
            for j in 0..=i {
                let mut sum = if i == j {
                    T::one()
                } else {
                    (corr[i][j] + corr[j][i]) * 0.5
                };
                for k in 0..j {
                    sum -= l[i * d + k] * l[j * d + k];
                }
                if i == j {
                    if !sum.all_lanes_finite() || sum.val() <= MIN_CHOLESKY_PIVOT {
                        return Err(LscExoticError::InvalidCorrelation(format!(
                            "correlation matrix is not strictly positive definite (pivot {i} = {})",
                            sum.val()
                        )));
                    }
                    l[i * d + j] = sum.sqrt();
                } else {
                    l[i * d + j] = sum / l[j * d + j];
                }
            }
        }
        Ok(l)
    })
}

/// $C^2$-smooth clamp mapping $\mathbb{R} \to (-a_{\max}, a_{\max})$ that is the exact
/// identity on $[-a_0, a_0]$ ($a_0 = 0.98$, $a_{\max} = 0.999$).
#[inline]
pub(crate) fn smooth_jacobi_clamp<T: Real>(x: T) -> T {
    let xv = x.val();
    let margin = JACOBI_CLAMP_MAX - JACOBI_SMOOTH_START;
    if xv > JACOBI_SMOOTH_START {
        T::from_f64(JACOBI_SMOOTH_START)
            + ((x - T::from_f64(JACOBI_SMOOTH_START)) / margin).tanh() * margin
    } else if xv < -JACOBI_SMOOTH_START {
        T::from_f64(-JACOBI_SMOOTH_START)
            - ((T::from_f64(-JACOBI_SMOOTH_START) - x) / margin).tanh() * margin
    } else {
        x
    }
}

/// Deterministic interest-rate term structure supporting flat or piecewise-constant forward rates.
#[derive(Clone, Debug, PartialEq)]
pub enum LscRateSchedule<T: Real = f64> {
    /// Constant continuously compounded risk-free rate $r$.
    Flat(T),
    /// Piecewise-constant continuously compounded rates `rates[k]` on `(t_{k-1}, t_k]`
    /// with $t_{-1} = 0$ and flat extrapolation beyond `times.last()`.
    PiecewiseConstant { times: Vec<f64>, rates: Vec<T> },
}

impl<T: Real> LscRateSchedule<T> {
    /// Validates finiteness and strict time monotonicity.
    pub fn validate(&self) -> Result<(), LscExoticError> {
        match self {
            Self::Flat(r) => {
                if !r.all_lanes_finite() {
                    return Err(LscExoticError::InvalidInput("rate must be finite".into()));
                }
            }
            Self::PiecewiseConstant { times, rates } => {
                if times.is_empty() {
                    return Err(LscExoticError::InvalidInput(
                        "rate schedule times cannot be empty".into(),
                    ));
                }
                check_dim(times.len(), rates.len(), "rate_schedule rates")?;
                let mut prev = 0.0;
                for (&t, &r) in times.iter().zip(rates) {
                    if !t.is_finite() || t <= prev {
                        return Err(LscExoticError::InvalidInput(
                            "rate schedule times must be finite, positive, and strictly increasing"
                                .into(),
                        ));
                    }
                    if !r.all_lanes_finite() {
                        return Err(LscExoticError::InvalidInput(
                            "rate schedule rates must be finite".into(),
                        ));
                    }
                    prev = t;
                }
            }
        }
        Ok(())
    }

    /// Number of rate buckets (`1` for `Flat`).
    pub fn bucket_count(&self) -> usize {
        match self {
            Self::Flat(_) => 1,
            Self::PiecewiseConstant { rates, .. } => rates.len(),
        }
    }

    /// Integrated rate $\int_0^t r(u)\,du$ for $t \ge 0$.
    pub fn integrated_rate(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        match self {
            Self::Flat(r) => *r * t,
            Self::PiecewiseConstant { times, rates } => {
                let mut acc = T::zero();
                let mut prev = 0.0;
                for (&tk, &rk) in times.iter().zip(rates) {
                    if t <= tk {
                        acc += rk * (t - prev);
                        return acc;
                    }
                    acc += rk * (tk - prev);
                    prev = tk;
                }
                acc += *rates.last().unwrap() * (t - prev);
                acc
            }
        }
    }

    /// Average rate $\frac{1}{t_1 - t_0}\int_{t_0}^{t_1} r(u)\,du$ over $[t_0, t_1]$.
    pub fn interval_rate(&self, t0: f64, t1: f64) -> T {
        if t1 <= t0 {
            return self.instantaneous_rate(t0);
        }
        (self.integrated_rate(t1) - self.integrated_rate(t0)) / (t1 - t0)
    }

    /// Instantaneous rate $r(t)$ at $t \ge 0$.
    pub fn instantaneous_rate(&self, t: f64) -> T {
        match self {
            Self::Flat(r) => *r,
            Self::PiecewiseConstant { times, rates } => {
                let idx = times.partition_point(|&tk| tk < t).min(rates.len() - 1);
                rates[idx]
            }
        }
    }

    /// Discount factor $P(0, t) = \exp(-\int_0^t r(u)\,du)$.
    pub fn discount_factor(&self, t: f64) -> T {
        (-self.integrated_rate(t)).exp()
    }

    /// Convert to primal `f64`.
    pub fn to_f64(&self) -> LscRateSchedule<f64> {
        match self {
            Self::Flat(r) => LscRateSchedule::Flat(r.val()),
            Self::PiecewiseConstant { times, rates } => LscRateSchedule::PiecewiseConstant {
                times: times.clone(),
                rates: rates.iter().map(|r| r.val()).collect(),
            },
        }
    }
}

/// Shape-preserving $C^2$ quintic Hermite interpolator built from Fritsch–Carlson PCHIP
/// first derivatives and bounded continuous knot curvatures, with globally $C^2$ flat
/// extrapolation outside $[x_0, x_{G-1}]$.
#[derive(Clone, Debug, PartialEq)]
pub struct C2PchipSlice<T: Real = f64> {
    pub x: Vec<f64>,
    pub y: Vec<T>,
    pub slopes: Vec<T>,
    pub curvatures: Vec<T>,
}

impl<T: Real> C2PchipSlice<T> {
    fn validate_inputs(x: &[f64], y: &[T]) -> Result<(), LscExoticError> {
        let n = x.len();
        if n == 0 {
            return Err(LscExoticError::InvalidInput(
                "C2PchipSlice requires at least 1 node".into(),
            ));
        }
        if n > MAX_LSC_STRIKES {
            return Err(LscExoticError::WorkLimitExceeded(format!(
                "strike slice size {n} exceeds MAX_LSC_STRIKES ({MAX_LSC_STRIKES})"
            )));
        }
        check_dim(n, y.len(), "C2PchipSlice values")?;
        if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.all_lanes_finite()) {
            return Err(LscExoticError::InvalidInput(
                "C2PchipSlice nodes and values must be finite".into(),
            ));
        }
        if x.windows(2).any(|w| w[1] <= w[0]) {
            return Err(LscExoticError::InvalidInput(
                "C2PchipSlice x nodes must be strictly increasing".into(),
            ));
        }
        Ok(())
    }

    /// Construct a $C^2$ PCHIP slice from strictly increasing `x` and aligned values `y`.
    pub fn try_new(x: Vec<f64>, y: Vec<T>) -> Result<Self, LscExoticError> {
        Self::validate_inputs(&x, &y)?;
        let (slopes, curvatures) = compute_c2_pchip_derivatives(&x, &y);
        Ok(Self {
            x,
            y,
            slopes,
            curvatures,
        })
    }

    #[inline]
    fn eval_interval_core(
        x: &[f64],
        y: &[T],
        slopes: &[T],
        curvatures: &[T],
        z: T,
        need_derivs: bool,
    ) -> (T, T, T) {
        let n = x.len();
        if n == 1 {
            return (y[0], T::zero(), T::zero());
        }
        let zv = z.val();
        if zv <= x[0] {
            return (y[0], T::zero(), T::zero());
        }
        if zv >= x[n - 1] {
            return (y[n - 1], T::zero(), T::zero());
        }
        let i = x
            .partition_point(|&xk| xk <= zv)
            .saturating_sub(1)
            .min(n - 2);
        let (val, d1, d2) = eval_quintic_hermite_ad(
            RealAd(z),
            x[i],
            x[i + 1],
            RealAd(y[i]),
            RealAd(y[i + 1]),
            RealAd(slopes[i]),
            RealAd(slopes[i + 1]),
            RealAd(curvatures[i]),
            RealAd(curvatures[i + 1]),
            need_derivs,
        );
        (val.0, d1.0, d2.0)
    }

    /// Validate and evaluate $(Q(z), Q'(z), Q''(z))$ directly on borrowed slices without cloning `x` or `y`.
    pub(crate) fn eval_borrowed(
        x: &[f64],
        y: &[T],
        z: T,
        need_derivs: bool,
    ) -> Result<(T, T, T), LscExoticError> {
        Self::validate_inputs(x, y)?;
        let n = x.len();
        let zv = z.val();
        if n == 1 || zv <= x[0] {
            return Ok((y[0], T::zero(), T::zero()));
        }
        if zv >= x[n - 1] {
            return Ok((y[n - 1], T::zero(), T::zero()));
        }
        let (slopes, curvatures) = compute_c2_pchip_derivatives(x, y);
        Ok(Self::eval_interval_core(
            x,
            y,
            &slopes,
            &curvatures,
            z,
            need_derivs,
        ))
    }

    /// Evaluate $(Q(z), Q'(z), Q''(z))$ at `z`.
    pub fn eval_value_derivs(&self, z: T) -> (T, T, T) {
        Self::eval_interval_core(&self.x, &self.y, &self.slopes, &self.curvatures, z, true)
    }

    /// Evaluate $Q(z)$.
    #[inline]
    pub fn eval(&self, z: T) -> T {
        Self::eval_interval_core(&self.x, &self.y, &self.slopes, &self.curvatures, z, false).0
    }
}

/// Computes Fritsch–Carlson PCHIP slopes and bounded continuous $C^2$ knot curvatures
/// with zero endpoint slope and curvature so flat extrapolation is globally $C^2$.
/// Shared across `<T: Real>`, `F64x8`, and `TapeVar8` via [`LscAdNum`].
pub(crate) fn compute_c2_pchip_derivatives_ad<V: LscAdNum>(
    x: &[f64],
    y_at: impl Fn(usize) -> V,
) -> (Vec<V>, Vec<V>) {
    let n = x.len();
    if n <= 1 {
        return (vec![V::zero(); n], vec![V::zero(); n]);
    }
    let mut h = Vec::with_capacity(n - 1);
    let mut sec = Vec::with_capacity(n - 1);
    for i in 0..n - 1 {
        let hi = x[i + 1] - x[i];
        h.push(hi);
        sec.push((y_at(i + 1) - y_at(i)).mul_f64(1.0 / hi));
    }
    let mut slopes = vec![V::zero(); n];
    // Interior Fritsch-Carlson weighted harmonic mean slopes; endpoints zero for global C^2 flat tails.
    for i in 1..n - 1 {
        let (s_l, s_r) = (sec[i - 1], sec[i]);
        let (sl0, sr0) = (s_l.val_lanes()[0], s_r.val_lanes()[0]);
        if sl0 * sr0 > 0.0 {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            let denom = s_r.mul_f64(w1) + s_l.mul_f64(w2);
            if denom.val_lanes()[0].abs() > 1e-30 {
                let raw = (s_l * s_r).mul_f64(w1 + w2) / denom;
                // Cap slope magnitude at 2.4 * min(|s_l|, |s_r|) for quintic monotonicity.
                let (lim_l, lim_r) = (s_l.mul_f64(2.4), s_r.mul_f64(2.4));
                slopes[i] = if sl0 > 0.0 {
                    raw.min_val(lim_l).min_val(lim_r)
                } else {
                    raw.max_val(lim_l).max_val(lim_r)
                };
            }
        }
    }
    // Enforce interval sum constraint alpha_0 + alpha_1 <= 2.4 so quintic Bernstein
    // derivative coefficients stay non-negative on every monotone interval.
    for i in 0..n - 1 {
        let s = sec[i];
        if s.val_lanes()[0].abs() > 1e-30 {
            let sum_alpha = (slopes[i] + slopes[i + 1]) / s;
            if sum_alpha.val_lanes()[0] > 2.4 {
                let scale = V::from_f64(2.4) / sum_alpha;
                slopes[i] *= scale;
                slopes[i + 1] *= scale;
            }
        }
    }
    let mut curvatures = vec![V::zero(); n];
    for i in 1..n - 1 {
        // Only assign interior curvature when both neighboring intervals share strict monotonicity.
        if sec[i - 1].val_lanes()[0] * sec[i].val_lanes()[0] > 0.0 {
            let d_l = (slopes[i] - slopes[i - 1]).mul_f64(1.0 / h[i - 1]);
            let d_r = (slopes[i + 1] - slopes[i]).mul_f64(1.0 / h[i]);
            let raw_c =
                (d_l.mul_f64(h[i]) + d_r.mul_f64(h[i - 1])).mul_f64(1.0 / (h[i - 1] + h[i]));
            let abs_s_min = sec[i - 1].abs().min_val(sec[i].abs());
            let c_cap = abs_s_min
                .mul_f64(0.4)
                .min_val(slopes[i].abs().mul_f64(4.0))
                .mul_f64(1.0 / h[i - 1].max(h[i]));
            curvatures[i] = raw_c.max_val(-c_cap).min_val(c_cap);
        }
    }
    (slopes, curvatures)
}

pub(crate) fn compute_c2_pchip_derivatives<T: Real>(x: &[f64], y: &[T]) -> (Vec<T>, Vec<T>) {
    let (slopes, curvatures) = compute_c2_pchip_derivatives_ad(x, |i| RealAd(y[i]));
    (
        slopes.into_iter().map(|v| v.0).collect(),
        curvatures.into_iter().map(|v| v.0).collect(),
    )
}

/// Evaluates the $C^2$ quintic Hermite polynomial (and optionally its first two derivatives)
/// on $[x_0, x_1]$. Shared across `<T: Real>`, `F64x8`, and `TapeVar8` via [`LscAdNum`].
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn eval_quintic_hermite_ad<V: LscAdNum>(
    z: V,
    x0: f64,
    x1: f64,
    y0: V,
    y1: V,
    m0: V,
    m1: V,
    c0: V,
    c1: V,
    need_derivs: bool,
) -> (V, V, V) {
    let h = x1 - x0;
    let inv_h = 1.0 / h;
    let u = z.sub_f64(x0).mul_f64(inv_h);
    let u2 = u * u;
    let u3 = u2 * u;
    let u4 = u3 * u;
    let u5 = u4 * u;

    let hm0 = m0.mul_f64(h);
    let hm1 = m1.mul_f64(h);
    let h2c0 = c0.mul_f64(h * h);
    let h2c1 = c1.mul_f64(h * h);

    let h01 = u3.mul_f64(10.0) - u4.mul_f64(15.0) + u5.mul_f64(6.0);
    let val = (V::one() - h01) * y0
        + h01 * y1
        + (u - u3.mul_f64(6.0) + u4.mul_f64(8.0) - u5.mul_f64(3.0)) * hm0
        + (-u3.mul_f64(4.0) + u4.mul_f64(7.0) - u5.mul_f64(3.0)) * hm1
        + (u2 - u3.mul_f64(3.0) + u4.mul_f64(3.0) - u5).mul_f64(0.5) * h2c0
        + (u3 - u4.mul_f64(2.0) + u5).mul_f64(0.5) * h2c1;
    if !need_derivs {
        return (val, V::zero(), V::zero());
    }

    let dh01 = u2.mul_f64(30.0) - u3.mul_f64(60.0) + u4.mul_f64(30.0);
    let d1 = (-dh01 * y0
        + dh01 * y1
        + (V::one() - u2.mul_f64(18.0) + u3.mul_f64(32.0) - u4.mul_f64(15.0)) * hm0
        + (-u2.mul_f64(12.0) + u3.mul_f64(28.0) - u4.mul_f64(15.0)) * hm1
        + (u.mul_f64(2.0) - u2.mul_f64(9.0) + u3.mul_f64(12.0) - u4.mul_f64(5.0)).mul_f64(0.5)
            * h2c0
        + (u2.mul_f64(3.0) - u3.mul_f64(8.0) + u4.mul_f64(5.0)).mul_f64(0.5) * h2c1)
        .mul_f64(inv_h);

    let d2h01 = u.mul_f64(60.0) - u2.mul_f64(180.0) + u3.mul_f64(120.0);
    let d2 = (-d2h01 * y0
        + d2h01 * y1
        + (-u.mul_f64(36.0) + u2.mul_f64(96.0) - u3.mul_f64(60.0)) * hm0
        + (-u.mul_f64(24.0) + u2.mul_f64(84.0) - u3.mul_f64(60.0)) * hm1
        + (V::one() - u.mul_f64(9.0) + u2.mul_f64(18.0) - u3.mul_f64(10.0)) * h2c0
        + (u.mul_f64(3.0) - u2.mul_f64(12.0) + u3.mul_f64(10.0)) * h2c1)
        .mul_f64(inv_h * inv_h);

    (val, d1, d2)
}

/// Option implied-volatility and Dupire local-volatility surface for a constituent or index.
#[derive(Clone, Debug, PartialEq)]
pub enum LscSmileSurface<T: Real = f64> {
    /// Constant Black–Scholes implied and local volatility $\sigma > 0$.
    Flat(T),
    /// Smooth arbitrage-free bounded-wing parametric smile:
    /// $\sigma_{\mathrm{imp}}(t, K) = \sigma_0 + s\tanh(y/\omega) + \frac{1}{2} c\tanh^2(y/\omega)$
    /// in log-forward moneyness $y = \ln(K / F_t)$, with exact closed-form Gatheral Dupire
    /// local volatility valid down to $t = 0$.
    ParametricSmile {
        atm_vol: T,
        skew: T,
        convexity: T,
        wing_scale: T,
    },
    /// Tabulated implied-volatility quotes `implied_vols[expiry_idx][moneyness_idx]` on
    /// `expiries` ($0 < T_1 < \dots < T_M$) and `log_moneyness` ($y_1 < \dots < y_G$),
    /// interpolated by $C^2$ PCHIP in $y$ and linear total variance $w(t, y) = t\sigma^2$ in $t$.
    QuotedGrid {
        expiries: Vec<f64>,
        log_moneyness: Vec<f64>,
        implied_vols: Vec<Vec<T>>,
    },
}

impl<T: Real> LscSmileSurface<T> {
    /// Validates positivity, dimensions, monotonicity, and static/calendar no-arbitrage bounds.
    pub fn validate(&self) -> Result<(), LscExoticError> {
        match self {
            Self::Flat(v) => {
                if !v.all_lanes_finite() || v.val() <= 0.0 || v.val() > MAX_VOL_CAP {
                    return Err(LscExoticError::InvalidInput(
                        "flat volatility must be finite and in (0, 5.0]".into(),
                    ));
                }
            }
            Self::ParametricSmile {
                atm_vol,
                skew,
                convexity,
                wing_scale,
            } => {
                if !atm_vol.all_lanes_finite()
                    || !skew.all_lanes_finite()
                    || !convexity.all_lanes_finite()
                    || !wing_scale.all_lanes_finite()
                {
                    return Err(LscExoticError::InvalidInput(
                        "parametric smile parameters must be finite".into(),
                    ));
                }
                if atm_vol.val() <= 0.0 || atm_vol.val() > MAX_VOL_CAP || wing_scale.val() <= 0.0 {
                    return Err(LscExoticError::InvalidInput(
                        "parametric smile requires atm_vol in (0, 5.0] and wing_scale > 0".into(),
                    ));
                }
                // Check positivity at ATM, extreme asymptotic wings u in {-1, 0, +1},
                // and any interior parabola extremum u* = -skew / convexity in (-1, 1).
                let check_u = |u: f64| -> Result<(), LscExoticError> {
                    let s = atm_vol.val() + skew.val() * u + 0.5 * convexity.val() * u * u;
                    if s <= MIN_VOL_FLOOR || s > MAX_VOL_CAP {
                        return Err(LscExoticError::NoArbitrageViolation(format!(
                            "parametric smile volatility {s} outside ({MIN_VOL_FLOOR}, {MAX_VOL_CAP}] at u={u}"
                        )));
                    }
                    Ok(())
                };
                for u in [-1.0_f64, 0.0, 1.0] {
                    check_u(u)?;
                }
                if convexity.val().abs() > 1e-15 {
                    let u_star = -skew.val() / convexity.val();
                    if u_star.is_finite() && u_star.abs() < 1.0 {
                        check_u(u_star)?;
                    }
                }
                // Static butterfly no-arbitrage check: Gatheral density factor g(t, y) > 0
                // across diagnostic tenors and log-moneyness probes (evaluated in primal f64
                // so validation records zero AD tape operations).
                let (atm0, sk0, cv0, ws0) =
                    (atm_vol.val(), skew.val(), convexity.val(), wing_scale.val());
                let inv_w = 1.0 / ws0;
                let check_g = |t: f64, y: f64| -> Result<(), LscExoticError> {
                    let u = (y * inv_w).tanh();
                    let sech2 = 1.0 - u * u;
                    let sig = atm0 + sk0 * u + 0.5 * cv0 * u * u;
                    let sc = sk0 + cv0 * u;
                    let sig_y = sech2 * inv_w * sc;
                    let sig_yy = sech2 * (inv_w * inv_w) * (cv0 * sech2 - 2.0 * u * sc);
                    let one_m = 1.0 - y * sig_y / sig;
                    let g = one_m * one_m + t * sig * sig_yy
                        - 0.25 * t * t * (sig * sig_y) * (sig * sig_y);
                    if !g.is_finite() || g <= 0.0 {
                        return Err(LscExoticError::NoArbitrageViolation(format!(
                            "butterfly arbitrage in ParametricSmile at t={t}, y={y}: g={g} <= 0"
                        )));
                    }
                    Ok(())
                };
                const WING_PROBES: [f64; 13] = [
                    -2.5, -2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5,
                ];
                const STD_PROBES: [f64; 8] = [-2.5, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.5];
                for t in [0.25_f64, 1.0, 2.0] {
                    for p in WING_PROBES {
                        check_g(t, p * ws0)?;
                    }
                    let st = atm0 * t.sqrt();
                    for p in STD_PROBES {
                        check_g(t, p * st)?;
                    }
                }
            }
            Self::QuotedGrid {
                expiries,
                log_moneyness,
                implied_vols,
            } => {
                if expiries.is_empty() || log_moneyness.len() < 2 {
                    return Err(LscExoticError::InvalidInput(
                        "QuotedGrid requires >= 1 expiry and >= 2 log-moneyness nodes".into(),
                    ));
                }
                if expiries.len() > MAX_LSC_STEPS || log_moneyness.len() > MAX_LSC_STRIKES {
                    return Err(LscExoticError::WorkLimitExceeded(
                        "QuotedGrid exceeds time or strike work limit".into(),
                    ));
                }
                check_dim(
                    expiries.len(),
                    implied_vols.len(),
                    "QuotedGrid implied_vols expiries",
                )?;
                if expiries.iter().any(|&t| !t.is_finite() || t <= 0.0)
                    || expiries.windows(2).any(|w| w[1] <= w[0])
                {
                    return Err(LscExoticError::InvalidInput(
                        "QuotedGrid expiries must be finite, positive, and strictly increasing"
                            .into(),
                    ));
                }
                if log_moneyness.iter().any(|y| !y.is_finite())
                    || log_moneyness.windows(2).any(|w| w[1] <= w[0])
                {
                    return Err(LscExoticError::InvalidInput(
                        "QuotedGrid log_moneyness must be finite and strictly increasing".into(),
                    ));
                }
                const SUB_FRACS: [f64; 7] = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0];
                for (m, row) in implied_vols.iter().enumerate() {
                    check_dim(
                        log_moneyness.len(),
                        row.len(),
                        "QuotedGrid implied_vols row",
                    )?;
                    let tm = expiries[m];
                    let mut w_vals = Vec::with_capacity(row.len());
                    for (g, &v) in row.iter().enumerate() {
                        if !v.all_lanes_finite() || v.val() <= 0.0 || v.val() > MAX_VOL_CAP {
                            return Err(LscExoticError::InvalidInput(format!(
                                "QuotedGrid vol at ({m},{g}) must be finite and in (0, {MAX_VOL_CAP}]"
                            )));
                        }
                        let w_curr = tm * v.val().powi(2);
                        if m > 0 {
                            let w_prev = expiries[m - 1] * implied_vols[m - 1][g].val().powi(2);
                            if w_curr <= w_prev {
                                return Err(LscExoticError::NoArbitrageViolation(format!(
                                    "calendar variance arbitrage at expiry {m}, moneyness {g}: {w_curr} <= {w_prev}"
                                )));
                            }
                        }
                        w_vals.push(w_curr);
                    }
                    // Static butterfly no-arbitrage check (primal f64 only -> zero AD tape ops):
                    // 1) Discrete Gatheral density factor g(t_m, y_g) > 0 at every quote knot
                    //    using exact nonuniform 2nd-order finite differences (avoids the artificial
                    //    zero-slope flat-tail clamping knee on the outermost PCHIP segments).
                    let n_k = log_moneyness.len();
                    for g in 0..n_k {
                        let y = log_moneyness[g];
                        let w = w_vals[g];
                        let (w_y, w_yy) = if g == 0 {
                            let h_p = log_moneyness[1] - log_moneyness[0];
                            ((w_vals[1] - w_vals[0]) / h_p, 0.0)
                        } else if g + 1 == n_k {
                            let h_m = log_moneyness[n_k - 1] - log_moneyness[n_k - 2];
                            ((w_vals[n_k - 1] - w_vals[n_k - 2]) / h_m, 0.0)
                        } else {
                            let h_m = log_moneyness[g] - log_moneyness[g - 1];
                            let h_p = log_moneyness[g + 1] - log_moneyness[g];
                            let s_m = (w_vals[g] - w_vals[g - 1]) / h_m;
                            let s_p = (w_vals[g + 1] - w_vals[g]) / h_p;
                            (
                                (h_p * s_m + h_m * s_p) / (h_m + h_p),
                                2.0 * (s_p - s_m) / (h_m + h_p),
                            )
                        };
                        let g_knot = LscSmileSurface::<f64>::gatheral_dupire_denom(y, w, w_y, w_yy);
                        if !g_knot.is_finite() || g_knot <= 0.0 {
                            return Err(LscExoticError::NoArbitrageViolation(format!(
                                "butterfly arbitrage in QuotedGrid at expiry {tm}, y={y}: g={g_knot} <= 0"
                            )));
                        }
                    }
                    // 2) Continuous PCHIP Gatheral density check across all interior intervals
                    //    (excluding the two flat-tail boundary transition intervals).
                    if n_k >= 4 {
                        let (slopes, curvatures) =
                            compute_c2_pchip_derivatives(log_moneyness, &w_vals);
                        for g in 1..n_k - 2 {
                            let (y0, y1) = (log_moneyness[g], log_moneyness[g + 1]);
                            for frac in SUB_FRACS {
                                let y = y0 + frac * (y1 - y0);
                                let (w, w_y, w_yy) = eval_quintic_hermite_ad(
                                    RealAd(y),
                                    y0,
                                    y1,
                                    RealAd(w_vals[g]),
                                    RealAd(w_vals[g + 1]),
                                    RealAd(slopes[g]),
                                    RealAd(slopes[g + 1]),
                                    RealAd(curvatures[g]),
                                    RealAd(curvatures[g + 1]),
                                    true,
                                );
                                let g_val = LscSmileSurface::<f64>::gatheral_dupire_denom(
                                    y, w.0, w_y.0, w_yy.0,
                                );
                                if !g_val.is_finite() || g_val <= 0.0 {
                                    return Err(LscExoticError::NoArbitrageViolation(format!(
                                        "butterfly arbitrage in QuotedGrid at expiry {tm}, y={y}: g={g_val} <= 0"
                                    )));
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Number of scalar parameters / quotes defining this surface.
    pub fn num_quotes(&self) -> usize {
        match self {
            Self::Flat(_) => 1,
            Self::ParametricSmile { .. } => 4,
            Self::QuotedGrid { implied_vols, .. } => implied_vols.iter().map(Vec::len).sum(),
        }
    }

    /// Flattened quote / parameter vector for sensitivity analysis and IFT pullbacks.
    pub fn quote_values(&self) -> Vec<T> {
        match self {
            Self::Flat(v) => vec![*v],
            Self::ParametricSmile {
                atm_vol,
                skew,
                convexity,
                wing_scale,
            } => vec![*atm_vol, *skew, *convexity, *wing_scale],
            Self::QuotedGrid { implied_vols, .. } => {
                implied_vols.iter().flatten().copied().collect()
            }
        }
    }

    /// Reconstructs the surface structure with updated quote / parameter values `quotes`.
    pub fn with_updated_quotes<U: Real>(
        &self,
        quotes: &[U],
    ) -> Result<LscSmileSurface<U>, LscExoticError> {
        check_dim(self.num_quotes(), quotes.len(), "surface quotes")?;
        let out = match self {
            Self::Flat(_) => LscSmileSurface::Flat(quotes[0]),
            Self::ParametricSmile { .. } => LscSmileSurface::ParametricSmile {
                atm_vol: quotes[0],
                skew: quotes[1],
                convexity: quotes[2],
                wing_scale: quotes[3],
            },
            Self::QuotedGrid {
                expiries,
                log_moneyness,
                implied_vols,
            } => {
                let g_len = log_moneyness.len();
                let mut rows = Vec::with_capacity(implied_vols.len());
                for m in 0..implied_vols.len() {
                    rows.push(quotes[m * g_len..(m + 1) * g_len].to_vec());
                }
                LscSmileSurface::QuotedGrid {
                    expiries: expiries.clone(),
                    log_moneyness: log_moneyness.clone(),
                    implied_vols: rows,
                }
            }
        };
        out.validate()?;
        Ok(out)
    }

    /// Convert to primal `f64`.
    pub fn to_f64(&self) -> LscSmileSurface<f64> {
        match self {
            Self::Flat(v) => LscSmileSurface::Flat(v.val()),
            Self::ParametricSmile {
                atm_vol,
                skew,
                convexity,
                wing_scale,
            } => LscSmileSurface::ParametricSmile {
                atm_vol: atm_vol.val(),
                skew: skew.val(),
                convexity: convexity.val(),
                wing_scale: wing_scale.val(),
            },
            Self::QuotedGrid {
                expiries,
                log_moneyness,
                implied_vols,
            } => LscSmileSurface::QuotedGrid {
                expiries: expiries.clone(),
                log_moneyness: log_moneyness.clone(),
                implied_vols: implied_vols
                    .iter()
                    .map(|r| r.iter().map(|v| v.val()).collect())
                    .collect(),
            },
        }
    }

    /// Evaluates implied volatility $\sigma_{\mathrm{imp}}(t, K)$ given forward $F_t$.
    pub fn implied_vol(&self, t: f64, strike: T, forward: T) -> Result<T, LscExoticError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || t < 0.0
                || !strike.all_lanes_finite()
                || !forward.all_lanes_finite()
                || strike.val() <= 0.0
                || forward.val() <= 0.0
            {
                return Err(LscExoticError::InvalidInput(
                    "implied_vol requires finite t >= 0, strike > 0, forward > 0".into(),
                ));
            }
            let y = (strike / forward).ln();
            self.implied_vol_at_log_moneyness(t, y)
        })
    }

    /// Evaluates implied volatility $\sigma_{\mathrm{imp}}(t, y)$ at log-moneyness $y = \ln(K / F_t)$.
    pub fn implied_vol_at_log_moneyness(&self, t: f64, y: T) -> Result<T, LscExoticError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !y.all_lanes_finite() {
                return Err(LscExoticError::InvalidInput(
                    "implied_vol_at_log_moneyness requires finite t >= 0 and finite y".into(),
                ));
            }
            match self {
                Self::Flat(v) => Ok(*v),
                Self::ParametricSmile {
                    atm_vol,
                    skew,
                    convexity,
                    wing_scale,
                } => {
                    let u = (y / *wing_scale).tanh();
                    let sig = *atm_vol + *skew * u + *convexity * (u * u * 0.5);
                    Ok(sig.max_val(T::from_f64(MIN_VOL_FLOOR)))
                }
                Self::QuotedGrid {
                    expiries,
                    log_moneyness,
                    implied_vols,
                } => {
                    if expiries.is_empty() || implied_vols.len() != expiries.len() {
                        return Err(LscExoticError::InvalidInput(
                            "QuotedGrid expiries and implied_vols must be non-empty and aligned"
                                .into(),
                        ));
                    }
                    if t <= expiries[0] {
                        let t0 = expiries[0];
                        let (w0, _, _) = Self::eval_quoted_w_slice(
                            expiries,
                            log_moneyness,
                            implied_vols,
                            0,
                            y,
                            false,
                        )?;
                        let v0 = (w0 / t0).max_val(T::from_f64(MIN_VOL_FLOOR * MIN_VOL_FLOOR));
                        return Ok(v0.sqrt());
                    }
                    let (w, _, _, _) = self.quoted_total_variance_jet(t, y)?;
                    Ok((w / t)
                        .max_val(T::from_f64(MIN_VOL_FLOOR * MIN_VOL_FLOOR))
                        .sqrt())
                }
            }
        })
    }

    /// Returns `(w, w_t, w_y, w_yy)` for total variance $w(t, y) = t \sigma_{\mathrm{imp}}^2(t, y)$
    /// at strictly positive $t > 0$.
    pub fn total_variance_jet(&self, t: f64, y: T) -> Result<(T, T, T, T), LscExoticError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t <= 0.0 || !y.all_lanes_finite() {
                return Err(LscExoticError::InvalidInput(
                    "total_variance_jet requires finite t > 0 and finite y".into(),
                ));
            }
            match self {
                Self::Flat(v) => {
                    let v2 = *v * *v;
                    Ok((v2 * t, v2, T::zero(), T::zero()))
                }
                Self::ParametricSmile {
                    atm_vol,
                    skew,
                    convexity,
                    wing_scale,
                } => {
                    let u = (y / *wing_scale).tanh();
                    let sech2 = T::one() - u * u;
                    let inv_w = T::one() / *wing_scale;
                    let sig = (*atm_vol + *skew * u + *convexity * (u * u * 0.5))
                        .max_val(T::from_f64(MIN_VOL_FLOOR));
                    let sig_y = sech2 * inv_w * (*skew + *convexity * u);
                    let sig_yy = sech2
                        * (inv_w * inv_w)
                        * (*convexity * sech2 - u * (*skew + *convexity * u) * 2.0);
                    let sig2 = sig * sig;
                    let w = sig2 * t;
                    let w_t = sig2;
                    let w_y = sig * sig_y * (2.0 * t);
                    let w_yy = (sig_y * sig_y + sig * sig_yy) * (2.0 * t);
                    Ok((w, w_t, w_y, w_yy))
                }
                Self::QuotedGrid { .. } => self.quoted_total_variance_jet(t, y),
            }
        })
    }

    fn eval_quoted_w_slice(
        expiries: &[f64],
        log_moneyness: &[f64],
        implied_vols: &[Vec<T>],
        idx: usize,
        y: T,
        need_derivs: bool,
    ) -> Result<(T, T, T), LscExoticError> {
        if expiries.len() != implied_vols.len() || idx >= expiries.len() {
            return Err(LscExoticError::InvalidInput(
                "QuotedGrid expiries and implied_vols must be non-empty and aligned".into(),
            ));
        }
        let ti = expiries[idx];
        if !ti.is_finite() || ti <= 0.0 {
            return Err(LscExoticError::InvalidInput(
                "QuotedGrid expiries must be finite and > 0".into(),
            ));
        }
        let w_vals: Vec<T> = implied_vols[idx].iter().map(|&v| v * v * ti).collect();
        C2PchipSlice::eval_borrowed(log_moneyness, &w_vals, y, need_derivs)
    }

    fn quoted_total_variance_jet(&self, t: f64, y: T) -> Result<(T, T, T, T), LscExoticError> {
        let Self::QuotedGrid {
            expiries,
            log_moneyness,
            implied_vols,
        } = self
        else {
            unreachable!();
        };
        let m_len = expiries.len();
        if m_len == 0 || implied_vols.len() != m_len {
            return Err(LscExoticError::InvalidInput(
                "QuotedGrid expiries and implied_vols must be non-empty and aligned".into(),
            ));
        }
        if m_len == 1 || t <= expiries[0] {
            let (w0, w0_y, w0_yy) =
                Self::eval_quoted_w_slice(expiries, log_moneyness, implied_vols, 0, y, true)?;
            let scale = t / expiries[0];
            let w_t = w0 / expiries[0];
            return Ok((w0 * scale, w_t, w0_y * scale, w0_yy * scale));
        }
        if t >= expiries[m_len - 1] {
            let (wl, wl_y, wl_yy) = Self::eval_quoted_w_slice(
                expiries,
                log_moneyness,
                implied_vols,
                m_len - 1,
                y,
                true,
            )?;
            let t_last = expiries[m_len - 1];
            let scale = t / t_last;
            return Ok((wl * scale, wl / t_last, wl_y * scale, wl_yy * scale));
        }
        let idx = expiries.partition_point(|&tk| tk <= t).saturating_sub(1);
        let t0 = expiries[idx];
        let t1 = expiries[idx + 1];
        let dt = t1 - t0;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(LscExoticError::InvalidInput(
                "QuotedGrid expiries must be strictly increasing".into(),
            ));
        }
        let alpha = (t - t0) / dt;
        let (w0, w0_y, w0_yy) =
            Self::eval_quoted_w_slice(expiries, log_moneyness, implied_vols, idx, y, true)?;
        let (w1, w1_y, w1_yy) =
            Self::eval_quoted_w_slice(expiries, log_moneyness, implied_vols, idx + 1, y, true)?;
        let w = w0 * (1.0 - alpha) + w1 * alpha;
        let w_t = (w1 - w0) / dt;
        let w_y = w0_y * (1.0 - alpha) + w1_y * alpha;
        let w_yy = w0_yy * (1.0 - alpha) + w1_yy * alpha;
        Ok((w, w_t, w_y, w_yy))
    }

    #[inline]
    fn gatheral_dupire_denom(y: T, w: T, w_y: T, w_yy: T) -> T {
        let w_safe = w.max_val(T::from_f64(1e-12));
        let term1 = T::one() - (y * w_y) / (w_safe * 2.0);
        term1 * term1 - (w_y * w_y) * (T::from_f64(0.25) / w_safe + T::from_f64(0.0625))
            + w_yy * 0.5
    }

    /// Evaluates Gatheral's Dupire local volatility $\sigma_{\mathrm{LV}}(t, K)$ given forward $F_t$.
    /// Smooth all the way down to $t = 0$.
    pub fn dupire_local_vol(&self, t: f64, strike: T, forward: T) -> Result<T, LscExoticError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite()
                || t < 0.0
                || !strike.all_lanes_finite()
                || !forward.all_lanes_finite()
                || strike.val() <= 0.0
                || forward.val() <= 0.0
            {
                return Err(LscExoticError::InvalidInput(
                    "dupire_local_vol requires finite t >= 0, strike > 0, forward > 0".into(),
                ));
            }
            let y = (strike / forward).ln();
            self.dupire_local_vol_at_log_moneyness(t, y)
        })
    }

    /// Evaluates Gatheral's Dupire local volatility $\sigma_{\mathrm{LV}}(t, y)$ at log-moneyness
    /// $y = \ln(K / F_t)$, cancellation-free at $t = 0$.
    pub fn dupire_local_vol_at_log_moneyness(&self, t: f64, y: T) -> Result<T, LscExoticError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !y.all_lanes_finite() {
                return Err(LscExoticError::InvalidInput(
                    "dupire_local_vol_at_log_moneyness requires finite t >= 0 and finite y".into(),
                ));
            }
            match self {
                Self::Flat(v) => Ok(*v),
                Self::ParametricSmile {
                    atm_vol,
                    skew,
                    convexity,
                    wing_scale,
                } => {
                    // Exact algebraic cancellation of t in Gatheral's denominator for w(t,y) = t*sigma(y)^2:
                    // g(t,y) = (1 - y*sig_y/sig)^2 + t*sig*sig_yy - 0.25*t^2*sig^2*sig_y^2.
                    let u = (y / *wing_scale).tanh();
                    let sech2 = T::one() - u * u;
                    let inv_w = T::one() / *wing_scale;
                    let sig = (*atm_vol + *skew * u + *convexity * (u * u * 0.5))
                        .max_val(T::from_f64(MIN_VOL_FLOOR));
                    let sig_y = sech2 * inv_w * (*skew + *convexity * u);
                    let sig_yy = sech2
                        * (inv_w * inv_w)
                        * (*convexity * sech2 - u * (*skew + *convexity * u) * 2.0);
                    let one_m = T::one() - y * sig_y / sig;
                    let g = one_m * one_m + sig * sig_yy * t
                        - (sig * sig_y) * (sig * sig_y) * (0.25 * t * t);
                    let g_safe = g.max_val(T::from_f64(MIN_DUPIRE_DENOM));
                    let lv = (sig * sig / g_safe).sqrt();
                    Ok(lv
                        .max_val(T::from_f64(MIN_VOL_FLOOR))
                        .min_val(T::from_f64(MAX_VOL_CAP)))
                }
                Self::QuotedGrid {
                    expiries,
                    log_moneyness,
                    implied_vols,
                } => {
                    if expiries.is_empty() || implied_vols.len() != expiries.len() {
                        return Err(LscExoticError::InvalidInput(
                            "QuotedGrid expiries and implied_vols must be non-empty and aligned"
                                .into(),
                        ));
                    }
                    if t <= expiries[0] {
                        // For t <= T_0, w(t, y) = t * v_0(y) with v_0 = PCHIP(T_0 * sigma_0^2) / T_0:
                        // exact t-cancelled variance-jet Dupire denominator.
                        let (w0, w0_y, w0_yy) = Self::eval_quoted_w_slice(
                            expiries,
                            log_moneyness,
                            implied_vols,
                            0,
                            y,
                            true,
                        )?;
                        let inv_t0 = 1.0 / expiries[0];
                        let v0 = (w0 * inv_t0).max_val(T::from_f64(MIN_VOL_FLOOR * MIN_VOL_FLOOR));
                        let v0_y = w0_y * inv_t0;
                        let v0_yy = w0_yy * inv_t0;
                        let one_m = T::one() - (y * v0_y) / (v0 * 2.0);
                        let v0_y2 = v0_y * v0_y;
                        let g = one_m * one_m + (v0_yy * 0.5 - v0_y2 / (v0 * 4.0)) * t
                            - v0_y2 * (0.0625 * t * t);
                        let g_safe = g.max_val(T::from_f64(MIN_DUPIRE_DENOM));
                        let lv = (v0 / g_safe).sqrt();
                        return Ok(lv
                            .max_val(T::from_f64(MIN_VOL_FLOOR))
                            .min_val(T::from_f64(MAX_VOL_CAP)));
                    }
                    let (w, w_t, w_y, w_yy) = self.quoted_total_variance_jet(t, y)?;
                    let g = Self::gatheral_dupire_denom(y, w, w_y, w_yy);
                    let g_safe = g.max_val(T::from_f64(MIN_DUPIRE_DENOM));
                    let num = w_t.max_val(T::from_f64(MIN_VOL_FLOOR * MIN_VOL_FLOOR));
                    let lv = (num / g_safe).sqrt();
                    Ok(lv
                        .max_val(T::from_f64(MIN_VOL_FLOOR))
                        .min_val(T::from_f64(MAX_VOL_CAP)))
                }
            }
        })
    }

    /// Evaluates the exact Breeden–Litzenberger marginal CDF $F(y) = \mathbb{P}(\ln(S_t/F_t) \le y)$
    /// and log-moneyness density $f_Y(y) = \partial_y F(y)$ at $(t > 0, y)$.
    pub fn marginal_cdf_and_density_y(&self, t: f64, y: T) -> Result<(T, T), LscExoticError> {
        TapeScope::rollback_on_err(|| {
            let (w, _, w_y, w_yy) = self.total_variance_jet(t, y)?;
            let w_safe = w.max_val(T::from_f64(1e-12));
            let sw = w_safe.sqrt();
            let x0 = y / sw + sw * 0.5; // -d2
            let pdf = x0.norm_pdf();
            let cdf = x0.norm_cdf() + pdf * (w_y / (sw * 2.0));
            let g = Self::gatheral_dupire_denom(y, w, w_y, w_yy);
            let density_y = (pdf / sw) * g.max_val(T::from_f64(MIN_DUPIRE_DENOM));
            Ok((cdf, density_y))
        })
    }
}

/// Bounded Jacobi stochastic correlation factor parameters (van Emmerich 2006):
/// $$d\alpha_t = \kappa_\rho(\bar\alpha - \alpha_t)\,dt + \xi_\rho\sqrt{1 - \alpha_t^2}\,dB_t^\rho,$$
/// with spot-correlation leverage $\eta_{\rho I} = \mathrm{Corr}(dB_t^\rho, dW_{\mathrm{sys},t}) \in (-1, 1)$
/// and coupling $\lambda(t, I_t, \alpha_t) = \mathrm{clamp}_{[0, \lambda_{\max}]}(\ell(t, I_t) + c_\alpha \alpha_t)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LscJacobiParams<T: Real = f64> {
    /// Initial Jacobi state $\alpha_0 \in (-1, 1)$.
    pub alpha_0: T,
    /// Mean-reversion speed $\kappa_\rho \ge 0$.
    pub kappa_rho: T,
    /// Long-run mean $\bar\alpha \in (-1, 1)$.
    pub alpha_bar: T,
    /// Correlation volatility $\xi_\rho \ge 0$.
    pub xi_rho: T,
    /// Spot-correlation leverage $\eta_{\rho I} \in (-1, 1)$ (negative means correlation rises in sell-offs).
    pub eta_rho_index: T,
    /// Linear coupling scale $c_\alpha \ge 0$ mapping $\alpha_t$ into $\lambda(t, I_t, \alpha_t)$.
    pub coupling_scale: T,
}

impl<T: Real> LscJacobiParams<T> {
    /// Deterministic pure Local Correlation (`LC`) setting ($\alpha_t \equiv 0$, $\xi_\rho = 0$).
    pub fn deterministic() -> Self {
        Self {
            alpha_0: T::zero(),
            kappa_rho: T::zero(),
            alpha_bar: T::zero(),
            xi_rho: T::zero(),
            eta_rho_index: T::zero(),
            coupling_scale: T::zero(),
        }
    }

    /// Stochastic Jacobi LSC parameter constructor.
    pub fn stochastic(
        alpha_0: T,
        kappa_rho: T,
        alpha_bar: T,
        xi_rho: T,
        eta_rho_index: T,
        coupling_scale: T,
    ) -> Self {
        Self {
            alpha_0,
            kappa_rho,
            alpha_bar,
            xi_rho,
            eta_rho_index,
            coupling_scale,
        }
    }

    /// Validates all Jacobi parameters strictly inside their admissible mathematical domain.
    pub fn validate(&self) -> Result<(), LscExoticError> {
        let vals = [
            self.alpha_0,
            self.kappa_rho,
            self.alpha_bar,
            self.xi_rho,
            self.eta_rho_index,
            self.coupling_scale,
        ];
        if vals.iter().any(|v| !v.all_lanes_finite()) {
            return Err(LscExoticError::InvalidInput(
                "Jacobi parameters must be finite".into(),
            ));
        }
        if self.alpha_0.val().abs() >= JACOBI_CLAMP_MAX
            || self.alpha_bar.val().abs() >= JACOBI_CLAMP_MAX
        {
            return Err(LscExoticError::InvalidInput(
                "Jacobi alpha_0 and alpha_bar must lie strictly in (-0.999, 0.999)".into(),
            ));
        }
        if self.kappa_rho.val() < 0.0 || self.xi_rho.val() < 0.0 || self.coupling_scale.val() < 0.0
        {
            return Err(LscExoticError::InvalidInput(
                "Jacobi kappa_rho, xi_rho, and coupling_scale must be non-negative".into(),
            ));
        }
        if self.eta_rho_index.val().abs() >= 1.0 {
            return Err(LscExoticError::InvalidInput(
                "spot-correlation leverage eta_rho_index must lie strictly in (-1, 1)".into(),
            ));
        }
        Ok(())
    }

    /// Whether stochastic correlation dynamics are active.
    pub fn is_stochastic_active(&self) -> bool {
        self.coupling_scale.val() > 0.0
            && (self.xi_rho.val() > 0.0
                || self.alpha_0.val().abs() > 0.0
                || self.alpha_bar.val().abs() > 0.0)
    }

    /// Convert to primal `f64`.
    pub fn to_f64(&self) -> LscJacobiParams<f64> {
        LscJacobiParams {
            alpha_0: self.alpha_0.val(),
            kappa_rho: self.kappa_rho.val(),
            alpha_bar: self.alpha_bar.val(),
            xi_rho: self.xi_rho.val(),
            eta_rho_index: self.eta_rho_index.val(),
            coupling_scale: self.coupling_scale.val(),
        }
    }
}

/// Time-strike grid of local correlation leverage $\ell(t_m, K_{m,g})$ interpolated by
/// $C^2$ PCHIP in index level $I_t$ and piecewise-constant in time, plus a global parallel
/// shift $\delta_\lambda$ for first-class parallel correlation-mixing sensitivity.
#[derive(Clone, Debug, PartialEq)]
pub struct LscLocalCorrelationGrid<T: Real = f64> {
    /// Sorted non-negative time knots $0 \le t_0 < t_1 < \dots < t_{M-1}$.
    pub times: Vec<f64>,
    /// Per-time strictly increasing positive index strike knots `strikes[m][g]`.
    pub strikes: Vec<Vec<f64>>,
    /// Per-time leverage values `lambdas[m][g]` at `(times[m], strikes[m][g])`.
    pub lambdas: Vec<Vec<T>>,
    /// Upper mixing ceiling $\lambda_{\max} \in (0, 1)$ preserving strict SPD of $\Sigma(\lambda)$.
    pub lambda_max: f64,
    /// Global parallel leverage shift $\delta_\lambda$ (default `0.0`).
    pub lambda_shift: T,
}

impl<T: Real> LscLocalCorrelationGrid<T> {
    /// Constant local correlation mixing $\ell(t, I) \equiv \lambda_0$.
    pub fn flat(lambda: T, lambda_max: f64) -> Result<Self, LscExoticError> {
        Self::try_new(vec![0.0], vec![vec![1.0]], vec![vec![lambda]], lambda_max)
    }

    /// Zero mixing ($\Sigma \equiv R^{(0)}$ identically).
    pub fn zero(lambda_max: f64) -> Result<Self, LscExoticError> {
        Self::flat(T::zero(), lambda_max)
    }

    /// Validated constructor for a time-strike local correlation leverage surface.
    pub fn try_new(
        times: Vec<f64>,
        strikes: Vec<Vec<f64>>,
        lambdas: Vec<Vec<T>>,
        lambda_max: f64,
    ) -> Result<Self, LscExoticError> {
        let grid = Self {
            times,
            strikes,
            lambdas,
            lambda_max,
            lambda_shift: T::zero(),
        };
        grid.validate()?;
        Ok(grid)
    }

    /// Validates time monotonicity, strike positivity/monotonicity, finiteness, and $\lambda_{\max} \in (0, 1)$.
    pub fn validate(&self) -> Result<(), LscExoticError> {
        if !self.lambda_max.is_finite() || self.lambda_max <= 0.0 || self.lambda_max >= 1.0 {
            return Err(LscExoticError::InvalidInput(
                "lambda_max must be finite and strictly in (0, 1)".into(),
            ));
        }
        if !self.lambda_shift.all_lanes_finite() {
            return Err(LscExoticError::InvalidInput(
                "lambda_shift must be finite".into(),
            ));
        }
        let m = self.times.len();
        if m == 0 {
            return Err(LscExoticError::InvalidInput(
                "local correlation grid times cannot be empty".into(),
            ));
        }
        if m > MAX_LSC_STEPS {
            return Err(LscExoticError::WorkLimitExceeded(format!(
                "local correlation time slices {m} exceed MAX_LSC_STEPS ({MAX_LSC_STEPS})"
            )));
        }
        check_dim(m, self.strikes.len(), "local_correlation strikes")?;
        check_dim(m, self.lambdas.len(), "local_correlation lambdas")?;
        if self.times.iter().any(|&t| !t.is_finite() || t < 0.0)
            || self.times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(LscExoticError::InvalidInput(
                "local correlation times must be finite, non-negative, and strictly increasing"
                    .into(),
            ));
        }
        for k in 0..m {
            let g = self.strikes[k].len();
            if g == 0 {
                return Err(LscExoticError::InvalidInput(
                    "local correlation strike slice cannot be empty".into(),
                ));
            }
            if g > MAX_LSC_STRIKES {
                return Err(LscExoticError::WorkLimitExceeded(format!(
                    "local correlation strike slice {k} size {g} exceeds MAX_LSC_STRIKES ({MAX_LSC_STRIKES})"
                )));
            }
            check_dim(g, self.lambdas[k].len(), "local_correlation slice lambdas")?;
            if self.strikes[k].iter().any(|&s| !s.is_finite() || s <= 0.0)
                || self.strikes[k].windows(2).any(|w| w[1] <= w[0])
            {
                return Err(LscExoticError::InvalidInput(
                    "local correlation strikes must be finite, positive, and strictly increasing"
                        .into(),
                ));
            }
            if self.lambdas[k].iter().any(|v| !v.all_lanes_finite()) {
                return Err(LscExoticError::InvalidInput(
                    "local correlation leverage entries must be finite".into(),
                ));
            }
        }
        Ok(())
    }

    /// Total number of time-strike nodes $\sum_m G_m$.
    pub fn total_nodes(&self) -> usize {
        self.lambdas.iter().map(Vec::len).sum()
    }

    /// Evaluates $\ell(t, I) + \delta_\lambda$ using $C^2$ PCHIP strike interpolation and
    /// left-continuous/nearest time-slice lookup.
    pub fn eval_leverage(&self, t: f64, index_level: T) -> Result<T, LscExoticError> {
        TapeScope::rollback_on_err(|| {
            if !t.is_finite() || t < 0.0 || !index_level.all_lanes_finite() {
                return Err(LscExoticError::InvalidInput(
                    "eval_leverage requires finite t >= 0 and finite index_level".into(),
                ));
            }
            if self.times.is_empty() {
                return Err(LscExoticError::InvalidInput(
                    "local correlation grid times cannot be empty".into(),
                ));
            }
            check_dim(
                self.times.len(),
                self.strikes.len(),
                "local_correlation strikes",
            )?;
            check_dim(
                self.times.len(),
                self.lambdas.len(),
                "local_correlation lambdas",
            )?;
            let idx = self
                .times
                .partition_point(|&tk| tk <= t)
                .saturating_sub(1)
                .min(self.times.len() - 1);
            let (val, _, _) = C2PchipSlice::eval_borrowed(
                &self.strikes[idx],
                &self.lambdas[idx],
                index_level,
                false,
            )?;
            Ok(val + self.lambda_shift)
        })
    }

    /// Convert to primal `f64`.
    pub fn to_f64(&self) -> LscLocalCorrelationGrid<f64> {
        LscLocalCorrelationGrid {
            times: self.times.clone(),
            strikes: self.strikes.clone(),
            lambdas: self
                .lambdas
                .iter()
                .map(|r| r.iter().map(|v| v.val()).collect())
                .collect(),
            lambda_max: self.lambda_max,
            lambda_shift: self.lambda_shift.val(),
        }
    }
}

/// Multi-asset equity market specification for LSC calibration and valuation.
#[derive(Clone, Debug, PartialEq)]
pub struct LscMarketSpec<T: Real = f64> {
    /// Initial constituent spots $S_{i,0} > 0$, length $d \ge 2$.
    pub spots: Vec<T>,
    /// Strictly positive index share weights $\omega_i > 0$ defining $I_t = \sum_i \omega_i S_{i,t}$.
    pub index_weights: Vec<T>,
    /// Deterministic continuously compounded risk-free rate schedule $r(t)$.
    pub rate: LscRateSchedule<T>,
    /// Continuous constituent dividend yields $q_i$, length $d$.
    pub div_yields: Vec<T>,
    /// Constituent Dupire / implied-volatility smile surfaces, length $d$.
    pub constituent_surfaces: Vec<LscSmileSurface<T>>,
    /// Strictly SPD $d \times d$ base correlation matrix $R^{(0)}$ with unit diagonal.
    pub base_correlation: Vec<Vec<T>>,
    /// Upper mixing ceiling $\lambda_{\max} \in (0, 1)$.
    pub lambda_max: f64,
    /// Bounded Jacobi stochastic correlation parameters.
    pub jacobi: LscJacobiParams<T>,
}

impl<T: Real> LscMarketSpec<T> {
    /// Number of constituent equities $d$.
    pub fn num_assets(&self) -> usize {
        self.spots.len()
    }

    /// Validates all inputs, dimensions, surfaces, Jacobi parameters, and strict SPD of $R^{(0)}$.
    pub fn validate(&self) -> Result<Vec<T>, LscExoticError> {
        TapeScope::rollback_on_err(|| {
            let d = self.spots.len();
            if d < 2 {
                return Err(LscExoticError::InvalidInput(
                    "LSC model requires at least 2 constituent assets".into(),
                ));
            }
            if d > MAX_LSC_ASSETS {
                return Err(LscExoticError::WorkLimitExceeded(format!(
                    "asset count {d} exceeds MAX_LSC_ASSETS ({MAX_LSC_ASSETS})"
                )));
            }
            check_dim(d, self.index_weights.len(), "index_weights")?;
            check_dim(d, self.div_yields.len(), "div_yields")?;
            check_dim(d, self.constituent_surfaces.len(), "constituent_surfaces")?;
            if self
                .spots
                .iter()
                .any(|s| !s.all_lanes_finite() || s.val() <= 0.0)
            {
                return Err(LscExoticError::InvalidInput(
                    "constituent spots must be finite and strictly positive".into(),
                ));
            }
            if self
                .index_weights
                .iter()
                .any(|w| !w.all_lanes_finite() || w.val() <= 0.0)
            {
                return Err(LscExoticError::InvalidInput(
                    "index_weights must be finite and strictly positive".into(),
                ));
            }
            if self.div_yields.iter().any(|q| !q.all_lanes_finite()) {
                return Err(LscExoticError::InvalidInput(
                    "dividend yields must be finite".into(),
                ));
            }
            if !self.lambda_max.is_finite() || self.lambda_max <= 0.0 || self.lambda_max >= 1.0 {
                return Err(LscExoticError::InvalidInput(
                    "lambda_max must be finite and strictly in (0, 1)".into(),
                ));
            }
            self.rate.validate()?;
            for surf in &self.constituent_surfaces {
                surf.validate()?;
            }
            self.jacobi.validate()?;
            cholesky_spd(&self.base_correlation)
        })
    }

    /// Initial index level $I_0 = \sum_{i=1}^d \omega_i S_{i,0}$.
    pub fn initial_index(&self) -> T {
        self.spots
            .iter()
            .zip(&self.index_weights)
            .fold(T::zero(), |acc, (&s, &w)| acc + w * s)
    }

    /// Forward price $F_i(t) = S_{i,0} \exp(\int_0^t r(u)\,du - q_i t)$ of constituent `i`.
    pub fn constituent_forward(&self, i: usize, t: f64) -> T {
        let carry = self.rate.integrated_rate(t) - self.div_yields[i] * t;
        self.spots[i] * carry.exp()
    }

    /// Arbitrage-free index forward $F_I(t) = \sum_{i=1}^d \omega_i F_i(t)$.
    pub fn index_forward(&self, t: f64) -> T {
        (0..self.spots.len()).fold(T::zero(), |acc, i| {
            acc + self.index_weights[i] * self.constituent_forward(i, t)
        })
    }

    /// Risk-free discount factor $P(0, t)$.
    pub fn discount_factor(&self, t: f64) -> T {
        self.rate.discount_factor(t)
    }

    /// Convert to primal `f64`.
    pub fn to_f64(&self) -> LscMarketSpec<f64> {
        LscMarketSpec {
            spots: self.spots.iter().map(|v| v.val()).collect(),
            index_weights: self.index_weights.iter().map(|v| v.val()).collect(),
            rate: self.rate.to_f64(),
            div_yields: self.div_yields.iter().map(|v| v.val()).collect(),
            constituent_surfaces: self
                .constituent_surfaces
                .iter()
                .map(|s| s.to_f64())
                .collect(),
            base_correlation: self
                .base_correlation
                .iter()
                .map(|r| r.iter().map(|v| v.val()).collect())
                .collect(),
            lambda_max: self.lambda_max,
            jacobi: self.jacobi.to_f64(),
        }
    }
}

/// Metadata mapping flat quote indices in [`IftSystemSensitivity`] back to index surface
/// quotes, per-constituent smile quotes, and lower-triangular base correlation entries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LscCalibrationQuoteLayout {
    pub index_quote_count: usize,
    pub constituent_quote_counts: Vec<usize>,
    pub base_corr_pair_count: usize,
    pub total_quotes: usize,
}

/// Calibrated multi-asset Local-Stochastic Correlation (`LSC`) model ready for 8-lane
/// SIMD-AAD exotic pricing and optional [`IftSystemSensitivity`] quote pullbacks.
#[derive(Clone, Debug, PartialEq)]
pub struct LscCalibratedModel<T: Real = f64> {
    pub market: LscMarketSpec<T>,
    pub local_correlation: LscLocalCorrelationGrid<T>,
    pub calibration_ift: Option<IftSystemSensitivity>,
    pub quote_layout: Option<LscCalibrationQuoteLayout>,
}

impl<T: Real> LscCalibratedModel<T> {
    /// Validates the market specification, local correlation grid, and cross-field consistency
    /// (including matching `lambda_max` ceilings).
    pub fn validate(&self) -> Result<(), LscExoticError> {
        TapeScope::rollback_on_err(|| {
            self.market.validate()?;
            self.local_correlation.validate()?;
            if (self.market.lambda_max - self.local_correlation.lambda_max).abs() > 1e-12 {
                return Err(LscExoticError::InvalidInput(format!(
                    "mismatched lambda_max between market ({}) and local_correlation ({})",
                    self.market.lambda_max, self.local_correlation.lambda_max
                )));
            }
            Ok(())
        })
    }

    /// Construct a validated calibrated LSC model without an attached IFT system.
    pub fn try_new(
        market: LscMarketSpec<T>,
        local_correlation: LscLocalCorrelationGrid<T>,
    ) -> Result<Self, LscExoticError> {
        let model = Self {
            market,
            local_correlation,
            calibration_ift: None,
            quote_layout: None,
        };
        model.validate()?;
        Ok(model)
    }

    /// Construct a constant-correlation degenerate model ($\lambda \equiv 0$, $\xi_\rho = 0$)
    /// matching correlated multi-asset local-vol / Black–Scholes dynamics on $R^{(0)}$.
    pub fn constant_correlation(market: LscMarketSpec<T>) -> Result<Self, LscExoticError> {
        let lmax = market.lambda_max;
        let lc = LscLocalCorrelationGrid::zero(lmax)?;
        Self::try_new(market, lc)
    }

    /// Convert to primal `f64`.
    pub fn to_f64(&self) -> LscCalibratedModel<f64> {
        LscCalibratedModel {
            market: self.market.to_f64(),
            local_correlation: self.local_correlation.to_f64(),
            calibration_ift: self.calibration_ift.clone(),
            quote_layout: self.quote_layout.clone(),
        }
    }
}

/// Deterministic pseudo-random normal generator packed into 8-lane SIMD chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LscPathGenerator {
    /// Counter-based Philox with exact antithetic pairing: path `2q+1` negates path `2q`'s shocks.
    PhiloxAntithetic { seed: u64 },
    /// Counter-based independent Philox normal draws per path.
    Philox { seed: u64 },
}

impl Default for LscPathGenerator {
    fn default() -> Self {
        Self::PhiloxAntithetic { seed: 2026 }
    }
}

/// Generates path-indexed standard normal shocks `(eps[0..d], eps_sys, eps_perp)` for every
/// step `0..n_steps` so that path `p` receives bit-identical shocks under 8-lane SIMD and
/// 1-lane scalar execution.
#[inline]
pub(crate) fn fill_path_step_normals(
    rng: &PhiloxRng,
    antithetic: bool,
    path_idx: usize,
    step_idx: usize,
    n_factors: usize,
    out: &mut [f64],
) {
    let (base_path, sign) = if antithetic {
        (
            (path_idx / 2) as u64,
            if path_idx % 2 == 1 { -1.0 } else { 1.0 },
        )
    } else {
        (path_idx as u64, 1.0)
    };
    let blocks_per_step = n_factors.div_ceil(4);
    let step_block_base = (step_idx * blocks_per_step) as u32;
    let mut f = 0;
    let mut b = 0u32;
    while f < n_factors {
        let z4 = rng.normal4(base_path, step_block_base + b);
        let take = (n_factors - f).min(4);
        for j in 0..take {
            out[f + j] = sign * z4[j];
        }
        f += take;
        b += 1;
    }
}

/// Option or linear swap payoff sign for dispersion and realized-correlation contracts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LscPayoffPosition {
    /// Nonlinear call option $\max(X - K, 0)$.
    Call,
    /// Nonlinear put option $\max(K - X, 0)$.
    Put,
    /// Linear swap $X - K$ (satisfies exact pathwise parity $\mathrm{Call}(K) - \mathrm{Put}(K) = \mathrm{Swap}(K)$).
    Swap,
}

/// Realized dispersion metric underlying [`LscDispersionOptionSpec`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LscDispersionMetric {
    /// Realized variance dispersion $\sum_i w_i \mathrm{RV}_i - \mathrm{RV}_I$.
    Variance,
    /// Realized volatility dispersion $\sum_i w_i \sqrt{\mathrm{RV}_i} - \sqrt{\mathrm{RV}_I}$.
    Volatility,
    /// Corridor realized variance dispersion gated by $I_{t_m} \in [L, U]$.
    CorridorVariance {
        lower_index: f64,
        upper_index: f64,
        corridor_smoothing_eps: f64,
    },
    /// Corridor realized volatility dispersion gated by $I_{t_m} \in [L, U]$.
    CorridorVolatility {
        lower_index: f64,
        upper_index: f64,
        corridor_smoothing_eps: f64,
    },
}

/// Nonlinear realized variance, volatility, or corridor dispersion option / swap specification.
#[derive(Clone, Debug, PartialEq)]
pub struct LscDispersionOptionSpec {
    pub metric: LscDispersionMetric,
    pub position: LscPayoffPosition,
    /// Positive constituent dispersion weights $w_i > 0$ (length $d$).
    pub constituent_weights: Vec<f64>,
    /// Dispersion strike $K$ (variance units for `Variance`, volatility units for `Volatility`).
    pub strike: f64,
    /// Contract notional $N > 0$.
    pub notional: f64,
    /// Strictly increasing positive observation dates $0 < t_1 < \dots < t_M = T$.
    pub observation_times: Vec<f64>,
    /// Optional annualization factor (defaults to $1 / T$ when `None`).
    pub annualization_factor: Option<f64>,
}

/// Realized correlation estimator convention for [`LscRealizedCorrelationSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LscRealizedCorrConvention {
    /// Weighted average pairwise realized correlation.
    #[default]
    WeightedPairwise,
    /// Basket-variance proxy implied realized correlation.
    IndexVarianceProxy,
}

/// Realized correlation swap or nonlinear correlation call / put option specification.
#[derive(Clone, Debug, PartialEq)]
pub struct LscRealizedCorrelationSpec {
    pub convention: LscRealizedCorrConvention,
    pub position: LscPayoffPosition,
    /// Positive constituent weights $w_i > 0$ (length $d$).
    pub constituent_weights: Vec<f64>,
    /// Correlation strike $K_\rho \in [-1, 1]$.
    pub strike: f64,
    /// Contract notional $N > 0$.
    pub notional: f64,
    /// Strictly increasing positive observation dates $0 < t_1 < \dots < t_M = T$.
    pub observation_times: Vec<f64>,
}

/// Worst-of autocallable coupon / early-redemption structure.
#[derive(Clone, Debug, PartialEq)]
pub enum LscAutocallStyle {
    /// Step-down autocall redeeming `notional * (1 + redemption_bonuses[k])` on first date
    /// $W_k \ge B_{\text{call}, k}$ (`f64::INFINITY` denotes lock-out), plus `maturity_coupon`
    /// if never called and never knocked in.
    StepDown {
        autocall_barriers: Vec<f64>,
        redemption_bonuses: Vec<f64>,
        maturity_coupon: f64,
    },
    /// Phoenix (optionally memory) autocall paying per-period `coupon_rates[k]` (+ unpaid
    /// memory if `memory_coupon`) when $W_k \ge B_{\text{cpn}, k}$ and redeeming
    /// `notional * (1 + redemption_bonuses[k])` on $W_k \ge B_{\text{call}, k}$.
    PhoenixMemory {
        autocall_barriers: Vec<f64>,
        redemption_bonuses: Vec<f64>,
        coupon_barriers: Vec<f64>,
        coupon_rates: Vec<f64>,
        memory_coupon: bool,
    },
}

/// LSC-calibrated multi-asset worst-of autocallable specification.
#[derive(Clone, Debug, PartialEq)]
pub struct LscWorstOfAutocallSpec {
    pub notional: f64,
    /// Contractual initial fixing levels $S_{i,\text{ref}} > 0$ (length $d$).
    pub initial_fixings: Vec<f64>,
    /// Strictly increasing positive observation dates $0 < t_1 < \dots < t_M = T$.
    pub observation_times: Vec<f64>,
    pub style: LscAutocallStyle,
    /// Knock-in barrier in relative worst-of performance units ($> 0$, or `0.0` for no KI).
    pub knock_in_barrier: f64,
    /// Knock-in put strike in relative performance units (typically `1.0`).
    pub put_strike: f64,
    /// If `true`, knock-in is monitored on all observation dates; else only at maturity $t_M$.
    pub observe_ki_all_dates: bool,
    /// $C^2$ Hermite barrier smoothing half-width ($\ge 0$; `> 0` required for smooth barrier AAD).
    pub barrier_smoothing_eps: f64,
    /// Smooth log-sum-exp minimum temperature $\tau_{\min} \ge 0$ (`0.0` = crisp min).
    pub smooth_min_temp: f64,
}

/// Worst-of barrier option type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LscWorstOfBarrierKind {
    /// Vanilla European worst-of option (matches 2-asset `StulzRainbowEngine` when flat-vol constant-$\rho$).
    Vanilla,
    DownAndIn,
    DownAndOut,
    UpAndIn,
    UpAndOut,
}

/// Multi-asset worst-of knock-in / knock-out barrier or vanilla rainbow option specification.
#[derive(Clone, Debug, PartialEq)]
pub struct LscWorstOfBarrierSpec {
    pub notional: f64,
    /// Scaling reference levels $S_{i,\text{ref}} > 0$ (use `vec![1.0; d]` for absolute spot worst-of).
    pub initial_fixings: Vec<f64>,
    pub option_type: OptionType,
    pub barrier_kind: LscWorstOfBarrierKind,
    pub strike: f64,
    pub barrier: f64,
    pub rebate: f64,
    /// Discrete barrier monitoring dates $0 < t_1 < \dots < t_M = T$.
    pub monitoring_times: Vec<f64>,
    /// $C^2$ Hermite barrier smoothing half-width ($\ge 0$).
    pub barrier_smoothing_eps: f64,
    /// Smooth log-sum-exp minimum temperature $\tau_{\min} \ge 0$.
    pub smooth_min_temp: f64,
}

/// European call / put on the weighted index $I_T = \sum_i \omega_i S_{i,T}$ or on a single
/// constituent $S_{i,T}$ (when `single_asset_index = Some(i)`).
#[derive(Clone, Debug, PartialEq)]
pub struct LscBasketEuropeanSpec {
    pub notional: f64,
    pub option_type: OptionType,
    pub strike: f64,
    pub maturity: f64,
    /// Optional explicit time grid ending at `maturity`; if `None`, uses `[maturity]` subdivided by `substeps_per_obs`.
    pub simulation_times: Option<Vec<f64>>,
    /// If `Some(i)`, evaluates a European option on constituent $S_{i,T}$; if `None`, on index $I_T$.
    pub single_asset_index: Option<usize>,
}

/// Unified exotic contract enum handled by the 8-lane SIMD-AAD and generic `<T: Real>` LSC engines.
#[derive(Clone, Debug, PartialEq)]
pub enum LscExoticPayoff {
    Dispersion(LscDispersionOptionSpec),
    RealizedCorrelation(LscRealizedCorrelationSpec),
    WorstOfAutocall(LscWorstOfAutocallSpec),
    WorstOfBarrier(LscWorstOfBarrierSpec),
    BasketEuropean(LscBasketEuropeanSpec),
}

/// Monte Carlo simulation configuration for LSC exotic pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LscMcConfig {
    /// Number of Monte Carlo evaluation paths (`>= 1`, arbitrary non-multiples of 8 supported).
    pub n_paths: usize,
    /// Number of SDE substeps per observation interval (`>= 1`, default `1`).
    pub substeps_per_obs: usize,
    /// Deterministic Philox generator (default `PhiloxAntithetic { seed: 2026 }`).
    pub generator: LscPathGenerator,
}

impl Default for LscMcConfig {
    fn default() -> Self {
        Self {
            n_paths: 16_384,
            substeps_per_obs: 1,
            generator: LscPathGenerator::default(),
        }
    }
}

/// Complete single-sweep AAD market, correlation, and LSC sensitivities.
#[derive(Clone, Debug, PartialEq)]
pub struct LscMarketGreeks {
    /// Spot deltas $\partial V / \partial S_{0,i}$ ($i = 0 \dots d-1$).
    pub spot_deltas: Vec<f64>,
    /// Per-constituent smile parameter / quote vegas holding $\lambda$ fixed.
    pub constituent_vol_vegas: Vec<Vec<f64>>,
    /// Parallel constituent volatility vega per asset $i$.
    pub constituent_parallel_vegas: Vec<f64>,
    /// Total parallel interest-rate sensitivity $\partial V / \partial r$.
    pub rate_rho: f64,
    /// Per-bucket interest-rate sensitivities.
    pub rate_bucket_rhos: Vec<f64>,
    /// Per-constituent dividend yield sensitivities $\partial V / \partial q_i$.
    pub div_sensitivities: Vec<f64>,
    /// Symmetric $d \times d$ base correlation cega matrix $\partial V / \partial R^{(0)}_{ij}$
    /// (zero diagonal; lower-triangular entries from differentiable `<TapeVar8>` Cholesky).
    pub corr_cega: Vec<Vec<f64>>,
    /// Parallel local-correlation shift sensitivity $\partial V / \partial \delta_\lambda$.
    pub lambda_parallel_sensitivity: f64,
    /// Per time-strike node local-correlation sensitivities $\partial V / \partial \ell_{m,g}$.
    pub lambda_grid_sensitivities: Vec<Vec<f64>>,
    /// Jacobi initial-state sensitivity $\partial V / \partial \alpha_0$.
    pub jacobi_alpha0_sens: f64,
    /// Jacobi mean-reversion sensitivity $\partial V / \partial \kappa_\rho$.
    pub jacobi_kappa_sens: f64,
    /// Jacobi long-run-mean sensitivity $\partial V / \partial \bar\alpha$.
    pub jacobi_alpha_bar_sens: f64,
    /// Jacobi vol-of-correlation sensitivity $\partial V / \partial \xi_\rho$.
    pub jacobi_xi_rho_sens: f64,
    /// Spot-correlation leverage sensitivity $\partial V / \partial \eta_{\rho I}$.
    pub jacobi_eta_sens: f64,
    /// Jacobi-to-$\lambda$ coupling scale sensitivity $\partial V / \partial c_\alpha$.
    pub jacobi_coupling_sens: f64,
    /// Market index smile quote vegas pulled back via [`ql_ad::IftSystemSensitivity::vjp`]
    /// when `model.calibration_ift` is attached.
    pub index_quote_vegas: Option<Vec<f64>>,
    /// Total constituent smile quote vegas (direct local-vol vega + IFT correlation-recalibration
    /// pullback) when `model.calibration_ift` is attached.
    pub recalibrated_constituent_quote_vegas: Option<Vec<Vec<f64>>>,
}

impl LscMarketGreeks {
    pub(crate) fn all_finite(&self) -> bool {
        self.spot_deltas.iter().all(|v| v.is_finite())
            && self
                .constituent_vol_vegas
                .iter()
                .flatten()
                .all(|v| v.is_finite())
            && self
                .constituent_parallel_vegas
                .iter()
                .all(|v| v.is_finite())
            && self.rate_rho.is_finite()
            && self.rate_bucket_rhos.iter().all(|v| v.is_finite())
            && self.div_sensitivities.iter().all(|v| v.is_finite())
            && self.corr_cega.iter().flatten().all(|v| v.is_finite())
            && self.lambda_parallel_sensitivity.is_finite()
            && self
                .lambda_grid_sensitivities
                .iter()
                .flatten()
                .all(|v| v.is_finite())
            && self.jacobi_alpha0_sens.is_finite()
            && self.jacobi_kappa_sens.is_finite()
            && self.jacobi_alpha_bar_sens.is_finite()
            && self.jacobi_xi_rho_sens.is_finite()
            && self.jacobi_eta_sens.is_finite()
            && self.jacobi_coupling_sens.is_finite()
            && self
                .index_quote_vegas
                .as_ref()
                .is_none_or(|v| v.iter().all(|x| x.is_finite()))
            && self
                .recalibrated_constituent_quote_vegas
                .as_ref()
                .is_none_or(|vv| vv.iter().flatten().all(|x| x.is_finite()))
    }
}

/// SIMD tape, chunking, and payoff diagnostics returned with valuation results.
#[derive(Clone, Debug, PartialEq)]
pub struct LscSimdDiagnostics {
    pub simd_lanes: usize,
    pub n_chunks: usize,
    pub prefix_tape_len: usize,
    pub peak_tape_len: usize,
    pub autocall_probability: Option<f64>,
    pub knock_in_probability: Option<f64>,
    pub fair_metric_expectation: Option<f64>,
}

/// Complete output of [`try_price_lsc_exotic_simd_aad`] and [`try_price_lsc_exotic_scalar_aad`].
#[derive(Clone, Debug, PartialEq)]
pub struct LscPricingResult {
    pub price: f64,
    pub std_error: f64,
    pub greeks: LscMarketGreeks,
    pub diagnostics: LscSimdDiagnostics,
}
