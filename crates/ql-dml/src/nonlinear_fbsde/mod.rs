//! High-Dimensional Coupled $(Y_t, Z_t)$ Nonlinear and Doubly-Reflected FBSDE Engine.
//!
//! Backward regression follows the [Huré--Pham--Warin](https://arxiv.org/abs/1902.01599)
//! squared-residual scheme with fitted basis functions. The engine also supports
//! Bender--Denk centered martingale projection and [out-of-sample primal-dual
//! diagnostics](try_evaluate_fbsde_primal_dual) for correlated GBM and
//! Ornstein--Uhlenbeck states ($d = 1 \dots 30$).

pub mod dbdp_solver;
pub mod drivers;
pub mod dual_bounds;

pub use dbdp_solver::*;
pub use drivers::*;
pub use dual_bounds::*;

use crate::chebyshev_tensor_train::ChebyshevTtError;
use crate::cholesky_aad::cholesky_lower_typed;
use core::simd::prelude::SimdFloat;
pub(crate) use ql_ad::smooth_positive_part as smooth_pos_and_d1_real;
use ql_ad::{Dual, F64x8, Real, ScaledJetCoeff, TapeVar8};
use ql_math::PhiloxRng;
use std::f64::consts::TAU;
use thiserror::Error;

/// Maximum supported forward state dimension for the FBSDE engine.
pub const MAX_FBSDE_DIM: usize = 30;
/// Maximum supported forward state dimension for [`FbsdeBasisKind::ChebyshevTensorTrain`].
pub const MAX_TT_FBSDE_DIM: usize = 6;
/// Maximum polynomial multi-index basis cardinality before rejecting combinatorial explosion.
pub const MAX_FBSDE_BASIS_DIM: usize = 512;
/// Minimum strictly positive smoothing width keeping $\varepsilon^3$ normal in binary64.
pub(crate) const MIN_FBSDE_SMOOTHING_EPS: f64 = 1e-12;

/// Typed errors returned by the nonlinear & doubly-reflected FBSDE engine.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum NonlinearFbsdeError {
    #[error("invalid nonlinear FBSDE input: {0}")]
    InvalidInput(String),
    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },
    #[error("non-finite value encountered in {0}")]
    NonFinite(&'static str),
    #[error("matrix is not symmetric positive definite in {0}")]
    NotPositiveDefinite(&'static str),
    #[error("FBSDE nonlinear solver failed to converge: {0}")]
    ConvergenceFailure(String),
    #[error("singular or ill-conditioned IFT Jacobian: {0}")]
    SingularJacobian(String),
    #[error("Chebyshev tensor-train surrogate error: {0}")]
    TensorTrain(#[from] ChebyshevTtError),
}

#[inline]
pub(crate) fn fbsde_invalid(msg: impl Into<String>) -> NonlinearFbsdeError {
    NonlinearFbsdeError::InvalidInput(msg.into())
}
#[inline]
pub(crate) fn fbsde_dim_err(exp: usize, act: usize, ctx: &'static str) -> NonlinearFbsdeError {
    NonlinearFbsdeError::DimensionMismatch {
        expected: exp,
        actual: act,
        context: ctx,
    }
}
#[inline]
pub(crate) fn is_valid_smoothing_eps(eps: f64) -> bool {
    eps.is_finite() && (eps == 0.0 || eps >= MIN_FBSDE_SMOOTHING_EPS)
}
#[inline]
pub(crate) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
#[inline]
pub(crate) fn smooth_pos_and_d1_simd8(u: TapeVar8, eps: f64) -> (TapeVar8, TapeVar8) {
    if eps <= 0.0 {
        let neg_u = -u;
        return (
            neg_u.select_ge_zero(TapeVar8::zero(), u),
            neg_u.select_ge_zero(TapeVar8::zero(), TapeVar8::one()),
        );
    }
    let ev = F64x8::splat(eps);
    let s = u.val().abs().simd_max(ev);
    let (us, es) = (u / s, ev / s);
    let rs = (us * us + es * es).sqrt();
    let denom = rs + u.select_ge_zero(us, -us);
    let tail = TapeVar8::from_simd(F64x8::splat(0.5 * eps) * es) / denom;
    let slope = TapeVar8::from_simd(F64x8::splat(0.5) * es * es) / (rs * denom);
    (
        u.select_ge_zero(u, TapeVar8::zero()) + tail,
        u.select_ge_zero(TapeVar8::one() - slope, slope),
    )
}

pub(crate) fn solve_lower_triangular_real<T: Real>(
    lower: &[Vec<T>],
    rhs: &[T],
) -> Result<Vec<T>, NonlinearFbsdeError> {
    let n = lower.len();
    if n == 0 || rhs.len() != n {
        return Err(fbsde_dim_err(n, rhs.len(), "solve_lower_triangular_real"));
    }
    if let Some(row) = lower.iter().find(|r| r.len() != n) {
        return Err(fbsde_dim_err(n, row.len(), "solve_lower_triangular_real"));
    }
    let mut x = vec![T::zero(); n];
    for i in 0..n {
        let s = (0..i).fold(rhs[i], |a, j| a - lower[i][j] * x[j]);
        let diag = lower[i][i];
        if !diag.all_lanes_finite() || diag.val().abs() <= 1e-15 {
            return Err(NonlinearFbsdeError::SingularJacobian(
                "singular lower".into(),
            ));
        }
        x[i] = s / diag;
    }
    Ok(x)
}

/// Cholesky factor $L$, instantaneous diffusion $\Sigma_0 = \mathrm{diag}(\sigma) L$, and $\Sigma_0^{-1}\mathbf{1}$.
pub type ForwardSdeFactorization = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>);

/// $d$-dimensional correlated forward SDE specification ($1 \le d \le 30$).
#[derive(Clone, Debug, PartialEq)]
pub enum ForwardSdeSpec {
    GbmLogNormal {
        spots: Vec<f64>,
        drifts: Vec<f64>,
        dividends: Vec<f64>,
        vols: Vec<f64>,
        corr: Vec<Vec<f64>>,
    },
    OrnsteinUhlenbeck {
        initial_states: Vec<f64>,
        mean_reversion: Vec<f64>,
        long_run_mean: Vec<f64>,
        vols: Vec<f64>,
        corr: Vec<Vec<f64>>,
    },
}

impl ForwardSdeSpec {
    fn equicorr(d: usize, rho: f64) -> Vec<Vec<f64>> {
        (0..d)
            .map(|i| (0..d).map(|j| if i == j { 1.0 } else { rho }).collect())
            .collect()
    }
    pub fn gbm_equicorrelated(d: usize, s: f64, mu: f64, q: f64, v: f64, rho: f64) -> Self {
        Self::GbmLogNormal {
            spots: vec![s; d],
            drifts: vec![mu; d],
            dividends: vec![q; d],
            vols: vec![v; d],
            corr: Self::equicorr(d, rho),
        }
    }
    pub fn ou_equicorrelated(d: usize, x0: f64, kap: f64, th: f64, v: f64, rho: f64) -> Self {
        Self::OrnsteinUhlenbeck {
            initial_states: vec![x0; d],
            mean_reversion: vec![kap; d],
            long_run_mean: vec![th; d],
            vols: vec![v; d],
            corr: Self::equicorr(d, rho),
        }
    }
    pub fn dim(&self) -> usize {
        self.initial_state().len()
    }
    pub fn is_gbm(&self) -> bool {
        matches!(self, Self::GbmLogNormal { .. })
    }
    pub fn initial_state(&self) -> &[f64] {
        match self {
            Self::GbmLogNormal { spots: s, .. }
            | Self::OrnsteinUhlenbeck {
                initial_states: s, ..
            } => s,
        }
    }
    pub fn vols(&self) -> &[f64] {
        match self {
            Self::GbmLogNormal { vols: v, .. } | Self::OrnsteinUhlenbeck { vols: v, .. } => v,
        }
    }
    pub fn corr(&self) -> &[Vec<f64>] {
        match self {
            Self::GbmLogNormal { corr: c, .. } | Self::OrnsteinUhlenbeck { corr: c, .. } => c,
        }
    }

    pub fn validate_and_factor(&self) -> Result<ForwardSdeFactorization, NonlinearFbsdeError> {
        let d = self.dim();
        if d == 0 || d > MAX_FBSDE_DIM {
            return Err(fbsde_invalid("dim out of bounds"));
        }
        let fin = |v: &[f64]| v.len() == d && v.iter().all(|x| x.is_finite());
        let pos = |v: &[f64]| v.len() == d && v.iter().all(|&x| x.is_finite() && x > 0.0);
        let ok = match self {
            Self::GbmLogNormal {
                spots: s,
                drifts: mu,
                dividends: q,
                vols: v,
                corr: c,
            } => c.len() == d && pos(s) && pos(v) && fin(mu) && fin(q),
            Self::OrnsteinUhlenbeck {
                initial_states: s,
                mean_reversion: k,
                long_run_mean: m,
                vols: v,
                corr: c,
            } => {
                c.len() == d && fin(s) && fin(m) && pos(v) && fin(k) && k.iter().all(|&x| x >= 0.0)
            }
        };
        if !ok {
            return Err(fbsde_invalid("invalid forward SDE parameters"));
        }
        let chol = validate_and_factor_corr_f64(self.corr(), d, "forward SDE corr")?;
        let vols = self.vols();
        let mut sigma0 = vec![vec![0.0_f64; d]; d];
        for i in 0..d {
            for j in 0..=i {
                sigma0[i][j] = vols[i] * chol[i][j];
            }
        }
        let inv_w = solve_lower_triangular_real(&sigma0, &vec![1.0; d])?;
        Ok((chol, sigma0, inv_w))
    }

    #[inline]
    pub fn state_to_coords_f64(&self, state: &[f64], anchor: &[f64], out: &mut [f64]) {
        for i in 0..state.len() {
            out[i] = if self.is_gbm() {
                log_relative(state[i], anchor[i])
            } else {
                state[i] - anchor[i]
            };
        }
    }

    pub(crate) fn with_uniform_gbm_drift_if_matching(
        &self,
        expected: f64,
        new_drift: f64,
    ) -> Option<Self> {
        let mut cloned = self.clone();
        if let Self::GbmLogNormal { drifts, .. } = &mut cloned
            && drifts.iter().all(|&m| (m - expected).abs() <= 1e-12)
        {
            drifts.fill(new_drift);
            return Some(cloned);
        }
        None
    }
}

pub(crate) fn validate_and_factor_corr_f64(
    corr: &[Vec<f64>],
    d: usize,
    ctx: &'static str,
) -> Result<Vec<Vec<f64>>, NonlinearFbsdeError> {
    if corr.len() != d || corr.iter().any(|row| row.len() != d) {
        return Err(fbsde_invalid(format!("{ctx}: correlation must be square")));
    }
    for i in 0..d {
        let diag = corr[i][i];
        if !diag.is_finite() || (diag - 1.0).abs() > 1e-12 {
            return Err(fbsde_invalid(format!(
                "{ctx}: correlation diagonal must be finite and equal to 1"
            )));
        }
        for j in (i + 1)..d {
            let cij = corr[i][j];
            let cji = corr[j][i];
            if !cij.is_finite() || !cji.is_finite() || (cij - cji).abs() > 1e-10 {
                return Err(fbsde_invalid(format!(
                    "{ctx}: correlation entries must be finite and symmetric"
                )));
            }
        }
    }
    let mut sym = vec![vec![1.0_f64; d]; d];
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = 0.5 * (corr[i][j] + corr[j][i]);
            sym[i][j] = avg;
            sym[j][i] = avg;
        }
    }
    cholesky_lower_typed(&sym).map_err(|_| NonlinearFbsdeError::NotPositiveDefinite(ctx))
}

#[inline]
pub(crate) fn ou_diffusion_scale(kappa: f64, dt: f64) -> f64 {
    let t = (kappa * dt) * 2.0;
    if t.is_infinite() {
        std::f64::consts::FRAC_1_SQRT_2 / kappa.sqrt() / dt.sqrt()
    } else if t <= 1e-12 {
        1.0
    } else {
        (-(-t).exp_m1() / t).sqrt()
    }
}

#[inline]
fn ou_step_mean<T>(state: T, target: f64, time: f64) -> T
where
    T: std::ops::Mul<f64, Output = T>
        + std::ops::Add<f64, Output = T>
        + std::ops::Sub<f64, Output = T>,
{
    if time == 0. {
        return state;
    }
    let decay = (-time).exp();
    if time < f64::EPSILON.sqrt() || target.abs() > f64::MAX * 0.5 {
        // Keep the small mean-reverting drift even when exp(−time) rounds to one.
        state * decay + target * -(-time).exp_m1()
    } else {
        (state - target) * decay + target
    }
}

#[inline]
fn log_relative<T: Real>(state: T, anchor: f64) -> T {
    if (state.val() / anchor).is_normal() {
        (state / anchor).ln()
    } else {
        state.ln() - anchor.ln()
    }
}

#[inline]
fn log_relative_simd8(state: TapeVar8, anchor: f64) -> TapeVar8 {
    if state.to_array().iter().all(|&s| (s / anchor).is_normal()) {
        (state / anchor).ln()
    } else {
        state.ln() - anchor.ln()
    }
}

#[inline]
fn needs_log_level(x: f64) -> bool {
    x < f64::MIN_POSITIVE.ln() || x > f64::MAX.ln()
}

#[inline]
fn gbm_level<T: Real>(anchor: T, x: T) -> T {
    if needs_log_level(x.val()) {
        (anchor.ln() + x).exp()
    } else {
        anchor * x.exp()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_forward_state_f64(
    sde: &ForwardSdeSpec,
    sigma0: &[Vec<f64>],
    dt: f64,
    s_c: &[f64],
    x_c: &[f64],
    dw: &[f64],
    anc: &[f64],
    s_n: &mut [f64],
    x_n: &mut [f64],
) -> Result<(), NonlinearFbsdeError> {
    for i in 0..s_c.len() {
        let diff: f64 = (0..=i).map(|j| sigma0[i][j] * dw[j]).sum();
        match sde {
            ForwardSdeSpec::GbmLogNormal {
                drifts: mu,
                dividends: q,
                vols: v,
                ..
            } => {
                x_n[i] = x_c[i] + (mu[i] - q[i] - 0.5 * v[i] * v[i]) * dt + diff;
                s_n[i] = gbm_level(anc[i], x_n[i]);
            }
            ForwardSdeSpec::OrnsteinUhlenbeck {
                mean_reversion: k,
                long_run_mean: m,
                ..
            } => {
                let ds = ou_diffusion_scale(k[i], dt);
                s_n[i] = ou_step_mean(s_c[i], m[i], k[i] * dt) + ds * diff;
                x_n[i] = s_n[i] - anc[i];
            }
        }
        if !s_n[i].is_finite() || !x_n[i].is_finite() || (sde.is_gbm() && s_n[i] <= 0.) {
            return Err(NonlinearFbsdeError::NonFinite("simulated forward path"));
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct SimulatedFbsdePaths {
    pub dim: usize,
    pub n_steps: usize,
    pub n_paths: usize,
    pub times: Vec<f64>,
    pub dts: Vec<f64>,
    pub anchor: Vec<f64>,
    pub sigma0: Vec<Vec<f64>>,
    pub inv_sigma0_ones: Vec<f64>,
    pub states: Vec<Vec<Vec<f64>>>,
    pub coords: Vec<Vec<Vec<f64>>>,
    pub dw: Vec<Vec<Vec<f64>>>,
}

#[inline]
pub(crate) fn fbsde_antithetic_pair(p: usize, anti: bool) -> (u64, f64) {
    if anti {
        ((p / 2) as u64, if p % 2 == 0 { 1.0 } else { -1.0 })
    } else {
        (p as u64, 1.0)
    }
}

pub(crate) fn fill_philox_normals(
    rng: &PhiloxRng,
    base: u64,
    step: usize,
    sign: f64,
    out: &mut [f64],
) -> Result<(), NonlinearFbsdeError> {
    let (d, chunks) = (out.len(), out.len().div_ceil(4));
    let step_u32 = u32::try_from(step).map_err(|_| fbsde_invalid("RNG step overflow"))?;
    let chunks_u32 = u32::try_from(chunks).map_err(|_| fbsde_invalid("RNG chunk overflow"))?;
    let sb = step_u32
        .checked_mul(chunks_u32)
        .ok_or_else(|| fbsde_invalid("RNG counter overflow"))?;
    for c in 0..chunks {
        let c_u32 = u32::try_from(c).map_err(|_| fbsde_invalid("RNG counter overflow"))?;
        let ctr = sb
            .checked_add(c_u32)
            .ok_or_else(|| fbsde_invalid("RNG counter overflow"))?;
        let draws = rng.normal4(base, ctr);
        for (o, v) in out[c * 4..(c * 4 + 4).min(d)].iter_mut().enumerate() {
            *v = draws[o] * sign;
        }
    }
    Ok(())
}

fn validate_time_grid(
    maturity: f64,
    n_steps: usize,
    dim: usize,
) -> Result<f64, NonlinearFbsdeError> {
    let dt = maturity / n_steps as f64;
    if !dt.is_finite()
        || dt <= 0.0
        || n_steps == usize::MAX
        || (n_steps - 1) as f64 * dt >= maturity
    {
        return Err(fbsde_invalid(
            "require positive finite maturity and time step",
        ));
    }
    let draws = n_steps.checked_mul(dim.div_ceil(4));
    if draws.is_none_or(|n| n == 0 || u32::try_from(n - 1).is_err()) {
        return Err(fbsde_invalid("RNG counter overflow"));
    }
    Ok(dt)
}

/// Simulate correlated forward SDE paths on a uniform time grid $0 = t_0 < \dots < t_N = T$.
pub fn simulate_fbsde_paths(
    sde: &ForwardSdeSpec,
    maturity: f64,
    n_steps: usize,
    n_paths: usize,
    anti: bool,
    seed: u64,
) -> Result<SimulatedFbsdePaths, NonlinearFbsdeError> {
    let (_, sigma0, inv_sigma0_ones) = sde.validate_and_factor()?;
    let d = sde.dim();
    let dt = validate_time_grid(maturity, n_steps, d)?;
    let row_size = size_of::<Vec<f64>>() + d * size_of::<f64>();
    if n_paths < 2
        || (n_steps + 1)
            .checked_mul(n_paths)
            .is_none_or(|n| n > isize::MAX as usize / row_size)
    {
        return Err(fbsde_invalid("invalid path count or path storage overflow"));
    }
    let sqrt_dt = dt.sqrt();
    let times: Vec<f64> = (0..n_steps)
        .map(|k| dt * k as f64)
        .chain([maturity])
        .collect();
    let anchor = sde.initial_state().to_vec();
    let mut states = vec![vec![vec![0.0; d]; n_paths]; n_steps + 1];
    let mut coords = vec![vec![vec![0.0; d]; n_paths]; n_steps + 1];
    let mut dw = vec![vec![vec![0.0; d]; n_paths]; n_steps];
    let (rng, mut z) = (PhiloxRng::new(seed), vec![0.0; d]);
    for p in 0..n_paths {
        states[0][p].copy_from_slice(&anchor);
        let (bp, sgn) = fbsde_antithetic_pair(p, anti);
        for k in 0..n_steps {
            fill_philox_normals(&rng, bp, k, sgn, &mut z)?;
            for j in 0..d {
                dw[k][p][j] = z[j] * sqrt_dt;
            }
            let (s_lo, s_hi) = states.split_at_mut(k + 1);
            let (x_lo, x_hi) = coords.split_at_mut(k + 1);
            step_forward_state_f64(
                sde,
                &sigma0,
                dt,
                &s_lo[k][p],
                &x_lo[k][p],
                &dw[k][p],
                &anchor,
                &mut s_hi[0][p],
                &mut x_hi[0][p],
            )?;
        }
    }
    Ok(SimulatedFbsdePaths {
        dim: d,
        n_steps,
        n_paths,
        times,
        dts: vec![dt; n_steps],
        anchor,
        sigma0,
        inv_sigma0_ones,
        states,
        coords,
        dw,
    })
}

/// Terminal payoff and obstacle function families for nonlinear and reflected FBSDEs.
#[derive(Clone, Debug, PartialEq)]
pub enum FbsdePayoffKind {
    EuropeanCall {
        strike: f64,
        asset_index: usize,
    },
    EuropeanPut {
        strike: f64,
        asset_index: usize,
    },
    CallSpread {
        lower_strike: f64,
        upper_strike: f64,
        short_ratio: f64,
        asset_index: usize,
    },
    Scaled {
        scale: f64,
        inner: Box<FbsdePayoffKind>,
    },
    PlusSpread {
        base: Box<FbsdePayoffKind>,
        spread: f64,
    },
    ArithmeticBasketCall {
        strike: f64,
        weights: Vec<f64>,
    },
    ArithmeticBasketPut {
        strike: f64,
        weights: Vec<f64>,
    },
    GeometricBasketCall {
        strike: f64,
        weights: Vec<f64>,
    },
    GeometricBasketPut {
        strike: f64,
        weights: Vec<f64>,
    },
    MaxCall {
        strike: f64,
    },
    MinPut {
        strike: f64,
    },
    AffineLogSpot {
        constant: f64,
        weights: Vec<f64>,
        anchor_spots: Vec<f64>,
    },
    LogSumExpLogSpot {
        gamma: f64,
        weights: Vec<f64>,
        loadings: Vec<Vec<f64>>,
        anchor_spots: Vec<f64>,
    },
    LinearStateSum {
        constant: f64,
        weights: Vec<f64>,
    },
}

// For a subnormal strike 1/S can overflow before multiplication by the
// basket level G restores finite slopes w_i G/S_i.
fn geometric_point(state: &[f64], weights: &[f64], strike: f64) -> (f64, ScaledJetCoeff) {
    let relative = state.iter().all(|&x| (x - strike).abs() <= strike * 0.5);
    if relative {
        let r = state
            .iter()
            .zip(weights)
            .map(|(&x, &a)| ((x - strike) / strike).ln_1p() * a)
            .sum::<f64>()
            .exp_m1();
        let k = ScaledJetCoeff::from_f64(strike);
        (strike * r, k + k * r)
    } else {
        let log = state.iter().zip(weights).map(|(&x, &a)| x.ln() * a).sum();
        let level = ScaledJetCoeff::from_log_product(1., log);
        (level.to_f64() - strike, level)
    }
}

fn scaled_geo_gap<T: Real>(state: &[T], weights: &[f64], strike: f64) -> Option<T> {
    if T::derivative_order() > 2 {
        return None;
    }
    let levels: Vec<_> = state.iter().map(|x| x.val()).collect();
    let (gap, g) = geometric_point(&levels, weights, strike);
    let slope = |i: usize| g * weights[i] / levels[i];
    Some(T::lift_jet2_fn(state, gap, slope, |i, j| {
        slope(i) * (weights[j] - if i == j { 1. } else { 0. }) / levels[j]
    }))
}

fn scaled_geo_gap_simd8(state: &[TapeVar8], weights: &[f64], strike: f64) -> Option<TapeVar8> {
    let mut slopes = vec![[0.; 8]; state.len()];
    let mut levels = vec![0.; state.len()];
    let gaps = std::array::from_fn(|lane| {
        for (i, x) in state.iter().enumerate() {
            levels[i] = x.val()[lane];
        }
        let (gap, g) = geometric_point(&levels, weights, strike);
        for (i, &weight) in weights.iter().enumerate() {
            slopes[i][lane] = (g * weight / levels[i]).to_f64();
        }
        gap
    });
    let mut out = TapeVar8::from_array(gaps);
    for (x, slope) in state.iter().zip(slopes) {
        out += (*x - x.val()) * F64x8::from_array(slope);
    }
    Some(out)
}

macro_rules! eval_payoff_body {
    ($self:expr, $s:expr, $e:expr, $ty:ty, $pos:ident, $rec:ident, $log_relative:ident, $scaled_geo:ident, $lse:expr) => {{
        let c = <$ty>::from_f64;
        let pos = |v: $ty| $pos(v, $e).0;
        let dot = |w: &[f64]| $s.iter().zip(w).fold(<$ty>::zero(), |a, (&x, &wi)| a + x * wi);
        let geo_gap = |w: &[f64], strike: f64| {
            let zero = <$ty>::zero();
            let normalized = strike > 0. && w.iter().all(|&a| a >= 0.) && w.iter().sum::<f64>() == 1.;
            if normalized && strike.is_subnormal() && $s.len() == w.len()
                && let Some(gap) = $scaled_geo($s, w, strike)
            {
                return gap;
            }
            let log_level = $s.iter().zip(w).fold(zero, |a, (&x, &wi)| a + x.ln() * wi);
            let gap = log_level.exp() - c(strike);
            if !normalized {
                return gap;
            }
            // Near a common strike, resolve the return before converting
            // back to cash. Mask distant SIMD lanes before taking log1p.
            let radius = $s.iter().fold(zero, |r, &x| r.max_val((x - c(strike)).abs()));
            let near = c(0.5 * strike) - radius;
            let y = $s.iter().zip(w).fold(zero, |a, (&x, &wi)| {
                let d = near.select_ge_zero(x - c(strike), zero);
                a + (d / strike).ln_1p() * wi
            });
            near.select_ge_zero(y.exp_m1() * strike, gap)
        };
        match $self {
            Self::EuropeanCall { strike: k, asset_index: i } => pos($s[*i] - c(*k)),
            Self::EuropeanPut { strike: k, asset_index: i } => pos(c(*k) - $s[*i]),
            Self::CallSpread { lower_strike: lo, upper_strike: hi, short_ratio: r, asset_index: i } => {
                pos($s[*i] - c(*lo)) - pos($s[*i] - c(*hi)) * (*r)
            }
            Self::Scaled { scale, inner } => inner.$rec($s, $e) * (*scale),
            Self::PlusSpread { base, spread } => base.$rec($s, $e) + c(*spread),
            Self::ArithmeticBasketCall { strike: k, weights: w } => pos(dot(w) - c(*k)),
            Self::ArithmeticBasketPut { strike: k, weights: w } => pos(c(*k) - dot(w)),
            Self::GeometricBasketCall { strike: k, weights: w } => pos(geo_gap(w, *k)),
            Self::GeometricBasketPut { strike: k, weights: w } => pos(-geo_gap(w, *k)),
            Self::MaxCall { strike: k } => pos($s[1..].iter().fold($s[0], |a, &x| a.max_val(x)) - c(*k)),
            Self::MinPut { strike: k } => pos(c(*k) - $s[1..].iter().fold($s[0], |a, &x| a.min_val(x))),
            Self::AffineLogSpot { constant: c0, weights: w, anchor_spots: a } => {
                $s.iter().zip(w).zip(a).fold(c(*c0), |acc, ((&x, &wi), &ai)| acc + $log_relative(x, ai) * wi)
            }
            Self::LogSumExpLogSpot { gamma, weights, loadings, anchor_spots } => {
                ($lse)(*gamma, weights, loadings, anchor_spots, $s)
            }
            Self::LinearStateSum { constant: c0, weights: w } => c(*c0) + dot(w),
        }
    }};
}

impl FbsdePayoffKind {
    #[inline]
    pub(crate) fn is_nonnegative_option(&self) -> bool {
        matches!(
            self,
            Self::EuropeanCall { .. }
                | Self::EuropeanPut { .. }
                | Self::ArithmeticBasketCall { .. }
                | Self::ArithmeticBasketPut { .. }
                | Self::GeometricBasketCall { .. }
                | Self::GeometricBasketPut { .. }
                | Self::MaxCall { .. }
                | Self::MinPut { .. }
        )
    }

    pub(crate) fn is_guaranteed_nonnegative(&self) -> bool {
        if self.is_nonnegative_option() {
            return true;
        }
        match self {
            Self::CallSpread { short_ratio, .. } => *short_ratio <= 1.0,
            Self::Scaled { scale, inner } => *scale >= 0.0 && inner.is_guaranteed_nonnegative(),
            Self::PlusSpread { base, spread } => *spread >= 0.0 && base.is_guaranteed_nonnegative(),
            _ => false,
        }
    }

    pub fn validate(&self, d: usize, gbm: bool) -> Result<(), NonlinearFbsdeError> {
        if d == 0 {
            return Err(fbsde_invalid("empty payoff state"));
        }
        let fv = |v: &[f64]| v.len() == d && v.iter().all(|x| x.is_finite());
        let pv = |v: &[f64]| v.len() == d && v.iter().all(|&x| x.is_finite() && x > 0.0);
        let nn = |k: &f64| k.is_finite() && *k >= 0.0;
        let ok = match self {
            Self::EuropeanCall {
                strike: k,
                asset_index: i,
            }
            | Self::EuropeanPut {
                strike: k,
                asset_index: i,
            } => nn(k) && *i < d,
            Self::CallSpread {
                lower_strike: lo,
                upper_strike: hi,
                short_ratio: r,
                asset_index: i,
            } => nn(lo) && hi.is_finite() && nn(r) && *hi >= *lo && *i < d,
            Self::Scaled { scale, inner } => {
                inner.validate(d, gbm)?;
                scale.is_finite()
            }
            Self::PlusSpread { base, spread } => {
                base.validate(d, gbm)?;
                spread.is_finite()
            }
            Self::ArithmeticBasketCall {
                strike: k,
                weights: w,
            }
            | Self::ArithmeticBasketPut {
                strike: k,
                weights: w,
            } => nn(k) && fv(w),
            Self::GeometricBasketCall {
                strike: k,
                weights: w,
            }
            | Self::GeometricBasketPut {
                strike: k,
                weights: w,
            } => gbm && nn(k) && fv(w),
            Self::MaxCall { strike: k } | Self::MinPut { strike: k } => nn(k),
            Self::AffineLogSpot {
                constant: c0,
                weights: w,
                anchor_spots: a,
            } => gbm && c0.is_finite() && fv(w) && pv(a),
            Self::LogSumExpLogSpot {
                gamma: g,
                weights: w,
                loadings: l,
                anchor_spots: a,
            } => {
                gbm && g.is_finite()
                    && g.abs() > 1e-12
                    && !w.is_empty()
                    && l.len() == w.len()
                    && w.iter().all(|&x| x.is_finite() && x > 0.0)
                    && pv(a)
                    && l.iter().all(|r| fv(r))
            }
            Self::LinearStateSum {
                constant: c0,
                weights: w,
            } => c0.is_finite() && fv(w),
        };
        if ok {
            Ok(())
        } else {
            Err(fbsde_invalid("invalid FbsdePayoffKind"))
        }
    }

    #[inline]
    pub fn eval_f64(&self, state: &[f64], eps: f64) -> f64 {
        self.eval_real(state, eps)
    }

    pub fn eval_real<T: Real>(&self, state: &[T], eps: f64) -> T {
        eval_payoff_body!(
            self,
            state,
            eps,
            T,
            smooth_pos_and_d1_real,
            eval_real,
            log_relative,
            scaled_geo_gap,
            |g: f64, w: &[f64], l: &[Vec<f64>], anc: &[f64], s: &[T]| {
                let mut mx = f64::NEG_INFINITY;
                let exps: Vec<T> = w
                    .iter()
                    .enumerate()
                    .map(|(m, &wm)| {
                        let e = (0..s.len())
                            .fold(T::zero(), |a, i| a + log_relative(s[i], anc[i]) * l[m][i])
                            * g
                            + T::from_f64(wm.ln());
                        mx = mx.max(e.val());
                        e
                    })
                    .collect();
                let sum = exps
                    .into_iter()
                    .fold(T::zero(), |a, e| a + (e - T::from_f64(mx)).exp());
                (T::from_f64(mx) + sum.ln()) / g
            }
        )
    }
    pub fn eval_simd8(&self, state: &[TapeVar8], eps: f64) -> TapeVar8 {
        eval_payoff_body!(
            self,
            state,
            eps,
            TapeVar8,
            smooth_pos_and_d1_simd8,
            eval_simd8,
            log_relative_simd8,
            scaled_geo_gap_simd8,
            |g: f64, w: &[f64], l: &[Vec<f64>], anc: &[f64], s: &[TapeVar8]| {
                let mut mx = [f64::NEG_INFINITY; 8];
                let exps: Vec<TapeVar8> = w
                    .iter()
                    .enumerate()
                    .map(|(m, &wm)| {
                        let e = (0..s.len()).fold(TapeVar8::zero(), |a, i| {
                            a + log_relative_simd8(s[i], anc[i]) * l[m][i]
                        }) * g
                            + wm.ln();
                        for (slot, &ea) in mx.iter_mut().zip(e.to_array().iter()) {
                            *slot = slot.max(ea);
                        }
                        e
                    })
                    .collect();
                let mv = F64x8::from_array(mx);
                let sum = exps
                    .into_iter()
                    .fold(TapeVar8::zero(), |a, e| a + (e - mv).exp());
                (TapeVar8::from_simd(mv) + sum.ln()) / g
            }
        )
    }
}

/// Obstacle configuration for unreflected, singly-reflected Bermudan, or doubly-reflected Dynkin games.
#[derive(Clone, Debug, PartialEq)]
pub enum FbsdeObstacleSpec {
    Unreflected,
    SinglyReflected {
        lower_payoff: FbsdePayoffKind,
        exercise_mask: Option<Vec<bool>>,
    },
    DoublyReflected {
        lower_payoff: FbsdePayoffKind,
        upper_payoff: FbsdePayoffKind,
        exercise_mask: Option<Vec<bool>>,
        cancel_mask: Option<Vec<bool>>,
    },
}

impl FbsdeObstacleSpec {
    fn lower_parts(&self) -> Option<(&FbsdePayoffKind, Option<&[bool]>)> {
        match self {
            Self::SinglyReflected {
                lower_payoff: l,
                exercise_mask: m,
            }
            | Self::DoublyReflected {
                lower_payoff: l,
                exercise_mask: m,
                ..
            } => Some((l, m.as_deref())),
            Self::Unreflected => None,
        }
    }
    fn upper_parts(&self) -> Option<(&FbsdePayoffKind, Option<&[bool]>)> {
        match self {
            Self::DoublyReflected {
                upper_payoff: u,
                cancel_mask: m,
                ..
            } => Some((u, m.as_deref())),
            _ => None,
        }
    }
    pub fn validate(&self, d: usize, n: usize, gbm: bool) -> Result<(), NonlinearFbsdeError> {
        for (p, mask) in [self.lower_parts(), self.upper_parts()]
            .into_iter()
            .flatten()
        {
            p.validate(d, gbm)?;
            if let Some(m) = mask
                && m.len() != n
            {
                return Err(fbsde_dim_err(n, m.len(), "obstacle mask"));
            }
        }
        Ok(())
    }
    #[inline]
    pub(crate) fn active_lower(&self, k: usize) -> Option<&FbsdePayoffKind> {
        self.lower_parts().and_then(|(p, m)| {
            m.is_none_or(|v| v.get(k).copied().unwrap_or(false))
                .then_some(p)
        })
    }
    #[inline]
    pub(crate) fn active_upper(&self, k: usize) -> Option<&FbsdePayoffKind> {
        self.upper_parts().and_then(|(p, m)| {
            m.is_none_or(|v| v.get(k).copied().unwrap_or(false))
                .then_some(p)
        })
    }
    #[inline]
    pub fn can_exercise(&self, k: usize) -> bool {
        self.active_lower(k).is_some()
    }
    #[inline]
    pub fn can_cancel(&self, k: usize) -> bool {
        self.active_upper(k).is_some()
    }
    #[inline]
    pub(crate) fn lower_payoff(&self) -> Option<&FbsdePayoffKind> {
        self.lower_parts().map(|(p, _)| p)
    }
    #[inline]
    pub(crate) fn lower_is_nonnegative_option(&self) -> bool {
        self.lower_payoff()
            .is_some_and(FbsdePayoffKind::is_nonnegative_option)
    }
    pub fn eval_bounds_f64(
        &self,
        k: usize,
        s: &[f64],
        eps: f64,
    ) -> Result<(Option<f64>, Option<f64>), NonlinearFbsdeError> {
        if !is_valid_smoothing_eps(eps) {
            return Err(fbsde_invalid("invalid obstacle smoothing"));
        }
        if self.can_exercise(k) || self.can_cancel(k) {
            if s.iter().any(|v| !v.is_finite()) {
                return Err(NonlinearFbsdeError::NonFinite("obstacle bound"));
            }
            for payoff in [self.active_lower(k), self.active_upper(k)]
                .into_iter()
                .flatten()
            {
                payoff.validate(s.len(), s.iter().all(|&x| x > 0.))?;
            }
        }
        let (lo, hi) = self.eval_bounds_real(k, s, eps);
        if lo.is_some_and(|v| !v.is_finite()) || hi.is_some_and(|v| !v.is_finite()) {
            return Err(NonlinearFbsdeError::NonFinite("obstacle bound"));
        }
        if let (Some(l), Some(u)) = (lo, hi)
            && l > u
        {
            return Err(fbsde_invalid(format!(
                "obstacle violated at step {k}: L={l:.4e} > U={u:.4e}"
            )));
        }
        Ok((lo, hi))
    }
    pub(crate) fn eval_bounds_real<T: Real>(
        &self,
        k: usize,
        s: &[T],
        eps: f64,
    ) -> (Option<T>, Option<T>) {
        (
            self.active_lower(k).map(|p| p.eval_real(s, eps)),
            self.active_upper(k).map(|p| p.eval_real(s, eps)),
        )
    }
}

/// Complete coupled nonlinear / doubly-reflected FBSDE problem specification.
#[derive(Clone, Debug, PartialEq)]
pub struct NonlinearFbsdeProblem {
    pub forward_sde: ForwardSdeSpec,
    pub driver: FbsdeDriverSpec,
    pub terminal_payoff: FbsdePayoffKind,
    pub obstacle: FbsdeObstacleSpec,
    pub maturity: f64,
    pub n_steps: usize,
}

impl NonlinearFbsdeProblem {
    pub fn validate(&self) -> Result<ForwardSdeFactorization, NonlinearFbsdeError> {
        let f = self.forward_sde.validate_and_factor()?;
        let (d, gbm) = (self.forward_sde.dim(), self.forward_sde.is_gbm());
        let dt = validate_time_grid(self.maturity, self.n_steps, d)?;
        self.driver.validate()?;
        let bounds = self.driver.dual_bounds_meta(&f.2);
        dual_bounds::disc_step_factor(bounds.beta_min, dt)?;
        dual_bounds::disc_step_factor(bounds.beta_max, dt)?;
        self.terminal_payoff.validate(d, gbm)?;
        self.obstacle.validate(d, self.n_steps, gbm)?;
        Ok(f)
    }

    pub(crate) fn use_itm_only_exercise(&self, payoff_smoothing_eps: f64) -> bool {
        if payoff_smoothing_eps != 0.0
            || !self.obstacle.lower_is_nonnegative_option()
            || !self.terminal_payoff.is_nonnegative_option()
            || !self
                .obstacle
                .upper_parts()
                .is_none_or(|(p, _)| p.is_guaranteed_nonnegative())
        {
            return false;
        }
        let d = self.forward_sde.dim();
        let zeros = vec![0.0; d];
        let mut df_dz = vec![0.0; d];
        let (f0, _) = self
            .driver
            .eval_val_and_grad_f64(0.0, &zeros, &zeros, &mut df_dz);
        f0.is_finite() && f0 >= 0.0
    }
}

/// Basis family for `DBDP` and `BenderDenk` backward regressions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FbsdeBasisKind {
    HermitePolynomial {
        degree: usize,
    },
    ChebyshevPolynomial {
        degree: usize,
        clip_sigma: f64,
    },
    CosineRandomFourier {
        num_features: usize,
        length_scale: Option<f64>,
        seed: u64,
    },
    ChebyshevTensorTrain {
        degree: usize,
        max_rank: usize,
        tolerance: f64,
        domain_sigmas: f64,
    },
}

impl FbsdeBasisKind {
    pub fn validate(&self, dim: usize) -> Result<(), NonlinearFbsdeError> {
        if dim == 0 || dim > MAX_FBSDE_DIM {
            return Err(fbsde_invalid("dim out of bounds"));
        }
        let fit = |m: usize| {
            m <= 8
                && ql_math::total_degree_basis_size(dim, m)
                    .is_some_and(|n| n <= MAX_FBSDE_BASIS_DIM)
        };
        let ok = match *self {
            Self::HermitePolynomial { degree: m } => fit(m),
            Self::ChebyshevPolynomial {
                degree: m,
                clip_sigma: c,
            } => fit(m) && c.is_finite() && c > 0.0,
            Self::CosineRandomFourier {
                num_features: nf,
                length_scale: ls,
                ..
            } => {
                nf > 0
                    && nf < MAX_FBSDE_BASIS_DIM - dim
                    && ls.is_none_or(|x| x.is_finite() && x > 0.0)
            }
            Self::ChebyshevTensorTrain {
                degree: m,
                max_rank: r,
                tolerance: t,
                domain_sigmas: ds,
            } => {
                dim <= MAX_TT_FBSDE_DIM
                    && (1..=12).contains(&m)
                    && r > 0
                    && t.is_finite()
                    && t > 0.0
                    && ds.is_finite()
                    && ds > 0.0
            }
        };
        if ok {
            Ok(())
        } else {
            Err(fbsde_invalid("invalid FbsdeBasisKind parameters"))
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum SliceBasisKind {
    Poly {
        degree: usize,
        multi_indices: Vec<Vec<usize>>,
        clip_sigma: Option<f64>,
        inv_sqrt_fact: Vec<f64>,
    },
    CosineRff {
        omegas: Vec<Vec<f64>>,
        phases: Vec<f64>,
        scale: f64,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct SliceBasis {
    pub(crate) dim: usize,
    pub(crate) mean: Vec<f64>,
    pub(crate) inv_std: Vec<f64>,
    pub(crate) kind: SliceBasisKind,
}

pub(crate) fn compute_slice_stats_real<T: Real>(coords_k: &[Vec<T>]) -> (Vec<T>, Vec<T>) {
    let (d, inv_n) = (coords_k[0].len(), 1.0 / (coords_k.len() as f64));
    (0..d)
        .map(|j| {
            // A fixed variance floor changes the effective ridge penalty when
            // state units change. Only a constant slice needs a default scale.
            let column: Vec<_> = coords_k.iter().map(|row| row[j]).collect();
            let (centered, mean, unit) = crate::regression::centered_column(&column);
            let var = centered
                .into_iter()
                .fold(T::zero(), |a, v| a + v * v * inv_n);
            let inv_std = if var.val() == 0. {
                T::from_f64(1e6)
            } else {
                T::one() / var.sqrt() / unit
            };
            (mean, inv_std)
        })
        .unzip()
}

macro_rules! eval_1d_basis {
    ($ty:ty, $clip:expr, $deg:expr, $x:expr, $mean:expr, $inv_std:expr, $isf:expr) => {{
        let (d, deg1) = ($x.len(), $deg + 1);
        let (mut p, mut dp) = (vec![<$ty>::zero(); d * deg1], vec![<$ty>::zero(); d * deg1]);
        for i in 0..d {
            let (off, z) = (i * deg1, ($x[i] - $mean[i]) * $inv_std[i]);
            p[off] = <$ty>::one();
            let (u, du) = if let Some(c) = $clip {
                let arg = z / c;
                let u = arg.tanh();
                // sech(x) stays representable after tanh(x) rounds to ±1.
                let sech = (u.abs() + 1.) * (-arg.abs()).exp();
                (u, (sech * $inv_std[i] / c) * sech)
            } else {
                (z, <$ty>::one())
            };
            if $deg >= 1 {
                p[off + 1] = u;
                dp[off + 1] = <$ty>::one();
            }
            if $clip.is_some() {
                for n in 2..=$deg {
                    p[off + n] = u * p[off + n - 1] * 2.0 - p[off + n - 2];
                    dp[off + n] =
                        p[off + n - 1] * 2.0 + u * dp[off + n - 1] * 2.0 - dp[off + n - 2];
                }
                for n in 1..=$deg {
                    dp[off + n] *= du;
                }
            } else {
                for n in 2..=$deg {
                    p[off + n] = u * p[off + n - 1] - p[off + n - 2] * ((n - 1) as f64);
                    dp[off + n] = p[off + n - 1] * (n as f64);
                }
                for n in 0..=$deg {
                    p[off + n] *= <$ty>::from_f64($isf[n]);
                    dp[off + n] = dp[off + n] * $inv_std[i] * $isf[n];
                }
            }
        }
        (p, dp)
    }};
}

pub(crate) use eval_1d_basis;

impl SliceBasis {
    pub(crate) fn fit_from_coords(
        kind: FbsdeBasisKind,
        coords_k: &[Vec<f64>],
        slice_idx: usize,
    ) -> Result<Self, NonlinearFbsdeError> {
        if coords_k.is_empty() {
            return Err(fbsde_invalid("empty coords"));
        }
        let (d, (mean, inv_std)) = (coords_k[0].len(), compute_slice_stats_real(coords_k));
        let inner = match kind {
            FbsdeBasisKind::HermitePolynomial { degree } => Self::poly_kind(d, degree, None)?,
            FbsdeBasisKind::ChebyshevPolynomial { degree, clip_sigma } => {
                Self::poly_kind(d, degree, Some(clip_sigma))?
            }
            FbsdeBasisKind::CosineRandomFourier {
                num_features,
                length_scale,
                seed,
            } => {
                let inv_ls = 1.0 / length_scale.unwrap_or_else(|| (d as f64).sqrt().max(1.0));
                let rng =
                    PhiloxRng::new(seed ^ ((slice_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
                let (mut omegas, mut phases) =
                    (vec![vec![0.0; d]; num_features], vec![0.0; num_features]);
                for m in 0..num_features {
                    fill_philox_normals(&rng, m as u64, 0, inv_ls, &mut omegas[m])?;
                    phases[m] = rng.uniform4(m as u64, (d.div_ceil(4) + 1) as u32)[0] * TAU;
                }
                SliceBasisKind::CosineRff {
                    omegas,
                    phases,
                    scale: (2.0 / (num_features as f64)).sqrt(),
                }
            }
            FbsdeBasisKind::ChebyshevTensorTrain { degree, .. } => {
                let eff = match d {
                    1..=2 => degree.min(5),
                    3..=4 => degree.min(3),
                    _ => degree.min(2),
                };
                Self::poly_kind(d, eff, None)?
            }
        };
        Ok(Self {
            dim: d,
            mean,
            inv_std,
            kind: inner,
        })
    }

    fn poly_kind(
        d: usize,
        degree: usize,
        clip_sigma: Option<f64>,
    ) -> Result<SliceBasisKind, NonlinearFbsdeError> {
        let (mut isf, mut fact) = (vec![1.0_f64; degree + 1], 1.0_f64);
        for (m, slot) in isf.iter_mut().enumerate().skip(1) {
            fact *= m as f64;
            *slot = 1.0 / fact.sqrt();
        }
        let mut multi_indices = crate::regression::enumerate_total_degree(d, degree)
            .ok_or_else(|| fbsde_invalid("polynomial design too large"))?;
        // Keep the original degree-first order without repeating lower-degree terms.
        multi_indices.sort_by_key(|row| row.iter().sum::<usize>());
        Ok(SliceBasisKind::Poly {
            degree,
            multi_indices,
            clip_sigma,
            inv_sqrt_fact: isf,
        })
    }

    pub(crate) fn len(&self) -> usize {
        match &self.kind {
            SliceBasisKind::Poly { multi_indices, .. } => multi_indices.len(),
            SliceBasisKind::CosineRff { omegas, .. } => 1 + self.dim + omegas.len(),
        }
    }

    pub(crate) fn mean_and_inv_std(&self) -> (&[f64], &[f64]) {
        (&self.mean, &self.inv_std)
    }

    #[inline]
    pub(crate) fn eval_val_and_grad_f64(&self, x: &[f64], phi: &mut [f64], grad_x: &mut [f64]) {
        self.eval_val_and_grad_real_with_stats(x, &self.mean, &self.inv_std, phi, grad_x);
    }

    pub(crate) fn eval_val_and_grad_real_with_stats<T: Real>(
        &self,
        x: &[T],
        mean: &[T],
        inv_std: &[T],
        phi: &mut [T],
        grad_x: &mut [T],
    ) {
        let d = self.dim;
        match &self.kind {
            SliceBasisKind::Poly {
                degree,
                multi_indices,
                clip_sigma,
                inv_sqrt_fact,
            } => {
                let (p, dp) =
                    eval_1d_basis!(T, *clip_sigma, *degree, x, mean, inv_std, inv_sqrt_fact);
                let deg1 = degree + 1;
                for (b, a) in multi_indices.iter().enumerate() {
                    let mut pb = T::one();
                    for i in 0..d {
                        pb *= p[i * deg1 + a[i]];
                    }
                    phi[b] = pb;
                    for j in 0..d {
                        if a[j] == 0 {
                            grad_x[b * d + j] = T::zero();
                            continue;
                        }
                        let mut gj = dp[j * deg1 + a[j]];
                        for i in 0..d {
                            if i != j {
                                gj *= p[i * deg1 + a[i]];
                            }
                        }
                        grad_x[b * d + j] = gj;
                    }
                }
            }
            SliceBasisKind::CosineRff {
                omegas,
                phases,
                scale,
            } => {
                let z: Vec<T> = (0..d).map(|i| (x[i] - mean[i]) * inv_std[i]).collect();
                phi[0] = T::one();
                grad_x[..(1 + d) * d].fill(T::zero());
                for i in 0..d {
                    phi[1 + i] = z[i];
                    grad_x[(1 + i) * d + i] = inv_std[i];
                }
                for (m, w) in omegas.iter().enumerate() {
                    let b = 1 + d + m;
                    let arg = (0..d).fold(T::from_f64(phases[m]), |a, i| a + z[i] * w[i]);
                    phi[b] = arg.cos() * (*scale);
                    let fac = arg.sin() * (-(*scale));
                    for i in 0..d {
                        grad_x[b * d + i] = fac * inv_std[i] * w[i];
                    }
                }
            }
        }
    }

    pub(crate) fn eval_u_grad_hess_f64(
        &self,
        x: &[f64],
        theta: &[f64],
    ) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        let (d, b) = (self.dim, self.len());
        let to_d = |v: &[f64]| {
            v.iter()
                .map(|&y| Dual::<1>::from_f64(y))
                .collect::<Vec<_>>()
        };
        let (m_d, s_d, mut x_d) = (to_d(&self.mean), to_d(&self.inv_std), to_d(x));
        let (mut phi_d, mut gx_d) = (vec![Dual::<1>::zero(); b], vec![Dual::<1>::zero(); b * d]);
        let (mut u, mut grad, mut hess) = (0.0, vec![0.0; d], vec![vec![0.0; d]; d]);
        for j in 0..d {
            x_d[j] = Dual::variable(x[j], 0);
            self.eval_val_and_grad_real_with_stats(&x_d, &m_d, &s_d, &mut phi_d, &mut gx_d);
            x_d[j] = Dual::from_f64(x[j]);
            for (k, &tb) in theta.iter().enumerate() {
                if j == 0 {
                    u += tb * phi_d[k].val;
                    for i in 0..d {
                        grad[i] += tb * gx_d[k * d + i].val;
                    }
                }
                for i in j..d {
                    let h = tb * gx_d[k * d + i].d[0];
                    hess[i][j] += h;
                    hess[j][i] = hess[i][j];
                }
            }
        }
        (u, grad, hess)
    }
}
