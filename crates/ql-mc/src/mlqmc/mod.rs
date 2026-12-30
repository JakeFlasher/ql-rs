//! Hierarchical Brownian-Bridge Multi-Level Quasi-Monte Carlo (`MLQMC`) Engine.
//!
//! Implements Giles & Waterhouse (2009), Giles & Szpruch (2014), and
//! Kuo–Schwab–Sloan (2015) multilevel randomized quasi-Monte Carlo pricing and
//! automatic differentiation:
//!
//! 1. **Dyadic Hierarchical Sobol Coordinate Tree ([`HierarchicalSobolTree`])**:
//!    On $M_\ell = M_0 2^\ell$ uniform steps across $d$ independent Brownian
//!    factors ($D_\ell = d M_\ell \le 21{,}200$), coordinates $[0, d M_0)$ build
//!    the level-0 coarse bridge and each refinement $k = 1 \dots \ell$ maps
//!    coordinates $[d M_{k-1}, d M_k)$ to orthogonal conditional midpoints
//!    $\Delta W_{2j}^{(k)} = \frac{1}{2}\Delta W_j^{(k-1)} + \sqrt{\Delta t_k / 2}\,Z_{k,j}$,
//!    $\Delta W_{2j+1}^{(k)} = \frac{1}{2}\Delta W_j^{(k-1)} - \sqrt{\Delta t_k / 2}\,Z_{k,j}$.
//!    Coarse increments at level $\ell$ occupy the exact prefix coordinates
//!    $[0, d M_{\ell-1})$ of level $\ell - 1$ under the same scramble.
//!    Effective dimension depends on the payoff and time discretization.
//! 2. **Coupled SDE Steppers**:
//!    - Multi-asset correlated GBM & smooth local-volatility baskets ($d \ge 1$)
//!      with Giles–Szpruch antithetic fine-pair Milstein coupling
//!      $\frac{1}{2}(P_\ell^{(+)} + P_\ell^{(-)}) - P_{\ell-1}$.
//!    - Coupled smooth-$C^2$ Andersen-QE Heston with quintic blending across
//!      $\psi \in [1.2, 1.8]$, cancellation-free right-tail `norm_cdf(-z_v)`,
//!      and Simpson/trapezoidal integrated-variance log-spot coupling that
//!      preserves strict variance non-negativity in Feller-violating regimes.
//! 3. **Multi-Asset Conditional Pre-Integration (Koksma–Hlawka Smoothing)**:
//!    Analytically integrates the principal conditional Gaussian direction on
//!    terminal steps (multi-asset baskets, Margrabe exchange, arithmetic Asians,
//!    basket/worst-of digitals, Romano–Touzi Heston) and intra-step
//!    Brownian-bridge survival for single barriers. For two correlated
//!    barriers, multiplying marginal survivals introduces finite-step bias.
//! 4. **$R$-Replicate Owen-Scrambled Variance & Giles–Waterhouse Allocator**:
//!    Estimates unbiased RQMC level variance across $R \ge 8$ independent
//!    Owen-scrambled digital-net replicates of size $N_\ell = 2^{m_\ell}$ and
//!    greedily doubles $N_{\ell^*} \leftarrow 2 N_{\ell^*}$ on
//!    $\arg\max_\ell (\hat V_\ell^{\mathrm{RQMC}} / C_\ell(N_\ell))$.
//! 5. **Generic `<T: Real>` AD & 8-Lane SIMD AAD**:
//!    Supports `f64`, `Dual`, `Dual2`, and `TapeVar` on fixed or pilot-frozen
//!    allocations with [`ql_ad::TapeScope::rollback_on_err`], plus prefix-checkpointed
//!    8-lane `ArenaTape<F64x8>` ([`ql_ad::TapeVar8`], [`ql_ad::SimdTapeScope`],
//!    [`ql_ad::SimdAdjointAccumulator`]) streaming 8 QMC points per chunk.

pub mod allocator;
pub mod bridge;
pub mod gbm_local_vol;
pub mod heston_qe;
mod simd_aad;

pub use allocator::{
    MlqmcLevelEvaluator, MlqmcVarianceRatePoint, MlqmcVarianceRateReport, adaptive_mlqmc,
    adaptive_mlqmc_with_cost, estimate_rqmc_variance_rate,
};
pub use bridge::{
    HierarchicalBrownianIncrements, HierarchicalSobolStream, HierarchicalSobolTree,
    MlqmcScrambleMode, derive_mlqmc_scramble_seed,
};
pub use gbm_local_vol::{
    GbmLocalVolMlqmcSpec, MlqmcGbmScheme, MlqmcLevelRateStats, MlqmcLocalVol, MlqmcPayoff,
    MlqmcRateReport, TwoAssetBarrierPayoff, try_estimate_gbm_mlqmc_rates,
    try_estimate_gbm_rqmc_variance_rate, try_price_gbm_mlqmc, try_price_gbm_mlqmc_real,
};
pub use heston_qe::{
    HestonIntegratedVarRule, HestonMlqmcPayoff, HestonMlqmcSpec, SmoothQeStepResult,
    try_evaluate_smooth_qe_step_real, try_price_heston_mlqmc, try_price_heston_mlqmc_real,
};
pub use simd_aad::{
    MlqmcGbmSimdAadReport, MlqmcHestonSimdAadReport, try_price_and_greeks_gbm_mlqmc_simd_aad,
    try_price_and_greeks_heston_mlqmc_simd_aad,
};

use crate::{
    BridgeError, MAX_SOBOL_DIMENSION, MonteCarloMoments, QmcError, SobolFamily,
    sample_moments::{AntitheticMean, OrderedSum},
};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use ql_ad::{F64x8, Real, TapeVar8};
use thiserror::Error;

/// Maximum supported MLQMC level (bounded by `MAX_SOBOL_DIMENSION = 21_200`).
pub const MLQMC_MAX_LEVEL_CAP: usize = 14;

/// Minimum number of independent Owen-scrambled replicates required for
/// unbiased RQMC variance estimation.
pub const MLQMC_MIN_REPLICATES: usize = 8;

/// Maximum number of independent Owen-scrambled replicates per level.
pub const MLQMC_MAX_REPLICATES: usize = 65_536;

/// Maximum log2 point count per replicate per level (`2^24 = 16,777,216`).
pub const MLQMC_MAX_LOG2_POINTS: u32 = 24;

/// Typed error boundary for all MLQMC operations.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum MlqmcError {
    #[error("invalid MLQMC input: {0}")]
    InvalidInput(&'static str),
    #[error("MLQMC dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },
    #[error("required Sobol dimension {required} exceeds maximum {max}")]
    DimensionExceeded { required: usize, max: usize },
    #[error("correlation matrix is not symmetric unit-diagonal SPD: {0}")]
    InvalidCorrelation(&'static str),
    #[error("QMC sequence error: {0}")]
    Qmc(#[from] QmcError),
    #[error("Brownian bridge error: {0}")]
    Bridge(#[from] BridgeError),
    #[error("MLQMC sample or power-of-two doubling limit exceeded")]
    SampleLimitExceeded,
    #[error("SIMD/AD tape error: {0}")]
    TapeError(&'static str),
    #[error("numerical failure in MLQMC: {0}")]
    Numerical(&'static str),
}

/// Configuration for adaptive Giles–Waterhouse MLQMC estimation.
#[derive(Clone, Debug, PartialEq)]
pub struct MlqmcConfig {
    /// Target root-mean-square error $\varepsilon > 0$ (split equally in squared
    /// error between RQMC sampling variance $\le \varepsilon^2 / 2$ and squared
    /// weak bias $\le \varepsilon^2 / 2$).
    pub tolerance: f64,
    /// Maximum refinement level $L_{\max} \ge 1$ (also constrained by
    /// $d M_0 2^{L_{\max}} \le 21{,}200$).
    pub max_level: usize,
    /// Initial finest level evaluated before bias checks (default `2`, clamped
    /// to `max_level`).
    pub initial_max_level: usize,
    /// Number of independent Owen-scrambled digital-net replicates $R \ge 8$.
    pub replicates: usize,
    /// Initial power-of-two exponent $m_0$ per replicate ($N_\ell^{\text{init}} = 2^{m_0}$).
    pub initial_log2_points: u32,
    /// Maximum power-of-two exponent $m_{\max}$ per replicate per level.
    pub max_log2_points: u32,
    /// Optional fixed weak-convergence order $\alpha > 0$ for bias extrapolation
    /// $|\hat Y_L| / (2^\alpha - 1)$. When `None`, estimated dynamically with a
    /// safe `[0.5, 2.0]` clamp and fallback `1.0`.
    pub weak_order_alpha: Option<f64>,
    /// Deterministic master seed for independent `(level, replicate)` scrambles.
    pub seed: u64,
    /// Sobol direction-number family (default `SobolFamily::JoeKuoD6`).
    pub sobol_family: SobolFamily,
    /// Nonzero direction seed used for untabulated dimensions in non-D6 families.
    pub direction_seed: u32,
    /// Owen scrambling implementation mode (default `MlqmcScrambleMode::OwenDigitalNet`).
    pub scramble_mode: MlqmcScrambleMode,
}

impl Default for MlqmcConfig {
    fn default() -> Self {
        Self {
            tolerance: 1e-3,
            max_level: 6,
            initial_max_level: 2,
            replicates: 16,
            initial_log2_points: 4,
            max_log2_points: 18,
            weak_order_alpha: None,
            seed: 1,
            sobol_family: SobolFamily::JoeKuoD6,
            direction_seed: 1,
            scramble_mode: MlqmcScrambleMode::OwenDigitalNet,
        }
    }
}

impl MlqmcConfig {
    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<(), MlqmcError> {
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(MlqmcError::InvalidInput(
                "tolerance must be finite and strictly positive",
            ));
        }
        if self.max_level == 0 || self.max_level > MLQMC_MAX_LEVEL_CAP {
            return Err(MlqmcError::InvalidInput(
                "max_level must lie in 1..=MLQMC_MAX_LEVEL_CAP",
            ));
        }
        if !(MLQMC_MIN_REPLICATES..=MLQMC_MAX_REPLICATES).contains(&self.replicates) {
            return Err(MlqmcError::InvalidInput(
                "replicates R must lie in MLQMC_MIN_REPLICATES..=MLQMC_MAX_REPLICATES",
            ));
        }
        if self.initial_log2_points == 0
            || self.initial_log2_points > self.max_log2_points
            || self.max_log2_points > MLQMC_MAX_LOG2_POINTS
        {
            return Err(MlqmcError::InvalidInput(
                "initial_log2_points and max_log2_points must satisfy 1 <= m0 <= mmax <= 24",
            ));
        }
        if let Some(alpha) = self.weak_order_alpha
            && (!alpha.is_finite() || alpha <= 0.0)
        {
            return Err(MlqmcError::InvalidInput(
                "weak_order_alpha must be finite and strictly positive",
            ));
        }
        if self.direction_seed == 0 && self.sobol_family != SobolFamily::JoeKuoD6 {
            return Err(MlqmcError::InvalidInput(
                "direction_seed must be nonzero for non-JoeKuoD6 Sobol families",
            ));
        }
        Ok(())
    }

    /// Check that the required Sobol dimension at `level` fits within `MAX_SOBOL_DIMENSION`.
    pub fn check_dimension(
        factors: usize,
        base_steps: usize,
        level: usize,
    ) -> Result<usize, MlqmcError> {
        // A checked shift only checks the shift count, not discarded high bits.
        let dim = u32::try_from(level)
            .ok()
            .and_then(|n| 1_usize.checked_shl(n))
            .and_then(|refinement| base_steps.checked_mul(refinement))
            .and_then(|steps| factors.checked_mul(steps))
            .ok_or(MlqmcError::DimensionExceeded {
                required: usize::MAX,
                max: MAX_SOBOL_DIMENSION,
            })?;
        if dim == 0 {
            return Err(MlqmcError::InvalidInput(
                "factors and base_steps must be strictly positive",
            ));
        }
        if dim > MAX_SOBOL_DIMENSION {
            return Err(MlqmcError::DimensionExceeded {
                required: dim,
                max: MAX_SOBOL_DIMENSION,
            });
        }
        Ok(dim)
    }

    // Match the first unsupported level reported by the SIMD evaluators.
    // A genuinely adaptive run requires only its initial levels up front.
    fn check_hierarchy(factors: usize, base_steps: usize, last: usize) -> Result<(), MlqmcError> {
        for level in 0..=last {
            Self::check_dimension(factors, base_steps, level)?;
        }
        Ok(())
    }
}

/// Per-level summary from an adaptive MLQMC run.
#[derive(Clone, Debug, PartialEq)]
pub struct MlqmcLevelReport {
    pub level: usize,
    pub log2_points: u32,
    pub points_per_replicate: usize,
    pub replicates: usize,
    pub mean: f64,
    /// Unbiased RQMC variance of the level estimator $\hat Y_\ell$:
    /// $\hat V_\ell^{\mathrm{RQMC}} = \frac{1}{R(R-1)}\sum_{r=1}^R (\bar Y_{\ell,r} - \hat Y_\ell)^2$.
    pub rqmc_variance: f64,
    /// Sampling standard error of level $\ell$. This can be positive even
    /// when its square rounds to zero in `rqmc_variance`.
    pub standard_error: f64,
    /// Total work executed across all $R$ replicates at level $\ell$.
    pub work: f64,
    /// Mean work per single coupled QMC point at level $\ell$.
    pub mean_cost_per_sample: f64,
}

/// Complete report from an adaptive Giles–Waterhouse MLQMC run.
#[derive(Clone, Debug, PartialEq)]
pub struct MlqmcReport {
    pub estimate: f64,
    /// Total sampling standard error. Use this field for comparisons when
    /// the variance in squared cash units underflows.
    pub standard_error: f64,
    /// Total RQMC estimator variance $\sum_\ell \hat V_\ell^{\mathrm{RQMC}}$.
    pub total_rqmc_variance: f64,
    /// Extrapolated weak discretization bias $|\hat Y_L| / (2^\alpha - 1)$.
    pub estimated_bias: f64,
    /// Weak convergence order $\alpha$ used for bias extrapolation.
    pub estimated_alpha: f64,
    /// Whether both sampling error and estimated bias are $\le \varepsilon / \sqrt{2}$.
    pub tolerance_met: bool,
    /// Cumulative work across all levels and replicates.
    pub total_work: f64,
    /// Per-level diagnostics for levels `0..=L`.
    pub levels: Vec<MlqmcLevelReport>,
}

impl MlqmcReport {
    /// Extract a frozen power-of-two allocation matching this adaptive report
    /// for exact pathwise AD (`Dual`, `Dual2`, `TapeVar`) or 8-lane SIMD AAD.
    pub fn fixed_allocation(&self, cfg: &MlqmcConfig) -> MlqmcFixedAllocation {
        MlqmcFixedAllocation {
            log2_points_per_level: self.levels.iter().map(|l| l.log2_points).collect(),
            replicates: cfg.replicates,
            seed: cfg.seed,
            sobol_family: cfg.sobol_family,
            direction_seed: cfg.direction_seed,
            scramble_mode: cfg.scramble_mode,
        }
    }
}

/// Frozen per-level power-of-two QMC allocation for deterministic AD and SIMD AAD.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlqmcFixedAllocation {
    /// Power-of-two exponent $m_\ell$ per replicate for each level $\ell = 0 \dots L$
    /// ($N_\ell = 2^{m_\ell}$ points per replicate).
    pub log2_points_per_level: Vec<u32>,
    /// Number of independent Owen-scrambled replicates $R \ge 1$ (`>= 8` recommended
    /// when standard errors are needed; `>= 2` for finite standard error).
    pub replicates: usize,
    /// Master scramble seed.
    pub seed: u64,
    /// Sobol direction family.
    pub sobol_family: SobolFamily,
    /// Direction seed for untabulated dimensions.
    pub direction_seed: u32,
    /// Scrambling mode.
    pub scramble_mode: MlqmcScrambleMode,
}

impl MlqmcFixedAllocation {
    /// Validate fixed allocation invariants.
    pub fn validate(&self) -> Result<(), MlqmcError> {
        if self.log2_points_per_level.is_empty()
            || self.log2_points_per_level.len() > MLQMC_MAX_LEVEL_CAP + 1
        {
            return Err(MlqmcError::InvalidInput(
                "log2_points_per_level must have length in 1..=MLQMC_MAX_LEVEL_CAP+1",
            ));
        }
        if !(1..=MLQMC_MAX_REPLICATES).contains(&self.replicates) {
            return Err(MlqmcError::InvalidInput(
                "replicates must lie in 1..=MLQMC_MAX_REPLICATES",
            ));
        }
        if self
            .log2_points_per_level
            .iter()
            .any(|&m| m > MLQMC_MAX_LOG2_POINTS)
        {
            return Err(MlqmcError::InvalidInput(
                "each log2_points_per_level entry must be <= 24",
            ));
        }
        if self.direction_seed == 0 && self.sobol_family != SobolFamily::JoeKuoD6 {
            return Err(MlqmcError::InvalidInput(
                "direction_seed must be nonzero for non-JoeKuoD6 Sobol families",
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Internal zero-overhead scalar abstraction unifying `<T: Real>` and `TapeVar8`
// ---------------------------------------------------------------------------

/// Transparent wrapper allowing a blanket impl of [`MlqmcScalar`] for all
/// `T: Real` alongside a distinct impl for [`TapeVar8`] with zero overhead.
#[repr(transparent)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct RealScalar<T: Real>(pub T);

// A one-dimensional conditional payoff depends on the forward and its
// difference from strike. Keep the unrounded carry for narrow distributions.
fn conditional_black<T: Real>(
    [spot, strike, carry, width, cash]: [T; 5],
    call: bool,
    digital: bool,
) -> T {
    let forward = spot * carry.exp();
    // At narrow widths even a few basis points of carry can move the
    // forward by several standard deviations. Keep that move unrounded.
    let gap = if width.val() <= 0.002
        && carry.val().abs() <= 0.01
        && (spot.val() - strike.val()).abs() <= 0.01 * strike.val()
    {
        spot.mul_add(carry.exp_m1(), spot - strike)
    } else {
        ql_math::scaled_math::forward_gap(spot, strike, carry, forward)
    };
    if width.val() == 0. || strike.val() <= 0. {
        // Both sampled cash digitals pay on a true tie. Rounding the
        // forward before comparison can falsely turn a gain into a tie.
        let signed = if call { gap } else { -gap };
        return if digital {
            signed.select_ge_zero(cash, T::zero())
        } else {
            cash * signed.max_val(T::zero())
        };
    }
    if digital {
        ql_vol::black76_digital_with_difference(forward, strike, gap, width, cash, call)
    } else {
        ql_vol::black76_price_with_difference(forward, strike, gap, width, T::one(), cash, call)
    }
}

// Terminal European cash is homogeneous in S₀ exp(-qT) and K exp(-rT).
// Use this reduction only where the random growth is independent of carry.
// Splitting the two discounts keeps a representable product even when a
// full discount alone underflows.
fn discounted_european<S: MlqmcScalar>(
    spot: S,
    strike: S,
    rate: S,
    div: S,
    t: S,
) -> Option<(S, S)> {
    let [s, k, r, q, expiry] = [spot, strike, rate, div, t].map(|x| x.primal_lanes()[0]);
    if !crate::paths::discount_before_payoff(s, k, r, q, expiry) {
        return None;
    }
    let pv = |x: S, y: S| {
        let half = (-(y * t).mul_f64(0.5)).exp();
        x * half * half
    };
    Some((pv(spot, div), pv(strike, rate)))
}

// Compare with either log(S) or the centered path log(S/S₀).
fn log_level<S: MlqmcScalar>(level: S, spot: S, log_spot: S, centered: bool) -> S {
    if !centered {
        level.ln()
    } else if (level.primal_lanes()[0] - spot.primal_lanes()[0]).abs()
        <= 0.5 * spot.primal_lanes()[0]
    {
        ((level - spot) / spot).ln_1p()
    } else {
        level.ln() - log_spot
    }
}

pub(crate) trait MlqmcScalar:
    Copy
    + Clone
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    type Shock: Copy;
    const LANES: usize;
    fn needs_second_order() -> bool;
    fn conditional_black(input: [Self; 5], call: bool, digital: bool) -> Self;

    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(v: f64) -> Self;
    fn from_shock(z: Self::Shock) -> Self;
    fn from_lane_array(arr: [f64; 8]) -> Self;
    fn to_lane_array(self) -> [f64; 8];
    fn primal_lanes(self) -> [f64; 8];
    fn all_lanes_finite(self, valid_lanes: usize) -> bool;
    fn has_nonzero_derivative_lanes(self) -> bool;

    fn midpoint(self, other: Self) -> Self {
        let sum = self + other;
        if sum.all_lanes_finite(Self::LANES) {
            sum.mul_f64(0.5)
        } else {
            self.mul_f64(0.5) + other.mul_f64(0.5)
        }
    }

    fn mul_f64(self, c: f64) -> Self;
    fn add_f64(self, c: f64) -> Self;
    fn div_f64(self, c: f64) -> Self;
    fn mul_shock(self, z: Self::Shock) -> Self;

    fn exp(self) -> Self;
    fn exp_m1(self) -> Self;
    fn ln(self) -> Self;
    fn ln_1p(self) -> Self;
    fn sqrt(self) -> Self;
    fn tanh(self) -> Self;
    fn powf(self, p: f64) -> Self;
    fn max_val(self, other: Self) -> Self;
    fn min_val(self, other: Self) -> Self;
    fn norm_cdf(self) -> Self;
    fn smooth_heaviside_c2(self, threshold: Self, half_width: f64) -> Self;
    fn select_ge_zero(self, if_ge: Self, if_lt: Self) -> Self;
}

impl<T: Real> Add for RealScalar<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}
impl<T: Real> Sub for RealScalar<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}
impl<T: Real> Mul for RealScalar<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}
impl<T: Real> Div for RealScalar<T> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        Self(self.0 / rhs.0)
    }
}
impl<T: Real> Neg for RealScalar<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}
impl<T: Real> AddAssign for RealScalar<T> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}
impl<T: Real> SubAssign for RealScalar<T> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}
impl<T: Real> MulAssign for RealScalar<T> {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        self.0 *= rhs.0;
    }
}
impl<T: Real> DivAssign for RealScalar<T> {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        self.0 /= rhs.0;
    }
}

impl<T: Real> MlqmcScalar for RealScalar<T> {
    type Shock = f64;
    const LANES: usize = 1;

    #[inline(always)]
    fn needs_second_order() -> bool {
        T::needs_second_order()
    }

    #[inline]
    fn conditional_black(input: [Self; 5], call: bool, digital: bool) -> Self {
        Self(conditional_black(input.map(|x| x.0), call, digital))
    }

    #[inline(always)]
    fn zero() -> Self {
        Self(T::zero())
    }
    #[inline(always)]
    fn one() -> Self {
        Self(T::one())
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        Self(T::from_f64(v))
    }
    #[inline(always)]
    fn from_shock(z: f64) -> Self {
        Self(T::from_f64(z))
    }
    #[inline(always)]
    fn from_lane_array(arr: [f64; 8]) -> Self {
        Self(T::from_f64(arr[0]))
    }
    #[inline(always)]
    fn to_lane_array(self) -> [f64; 8] {
        [self.0.val(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }
    #[inline(always)]
    fn primal_lanes(self) -> [f64; 8] {
        self.to_lane_array()
    }
    #[inline(always)]
    fn all_lanes_finite(self, _valid_lanes: usize) -> bool {
        self.0.all_lanes_finite()
    }
    #[inline(always)]
    fn has_nonzero_derivative_lanes(self) -> bool {
        self.0.has_nonzero_derivative_lanes()
    }
    #[inline(always)]
    fn mul_f64(self, c: f64) -> Self {
        Self(self.0 * c)
    }
    #[inline(always)]
    fn add_f64(self, c: f64) -> Self {
        Self(self.0 + c)
    }
    #[inline(always)]
    fn div_f64(self, c: f64) -> Self {
        Self(self.0 / c)
    }
    #[inline(always)]
    fn mul_shock(self, z: f64) -> Self {
        Self(self.0 * z)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        Self(self.0.exp())
    }
    #[inline(always)]
    fn exp_m1(self) -> Self {
        Self(self.0.exp_m1())
    }
    #[inline(always)]
    fn ln(self) -> Self {
        Self(self.0.ln())
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        Self(self.0.ln_1p())
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self(self.0.sqrt())
    }
    #[inline(always)]
    fn tanh(self) -> Self {
        Self(self.0.tanh())
    }
    #[inline(always)]
    fn powf(self, p: f64) -> Self {
        Self(self.0.powf(p))
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        Self(self.0.max_val(other.0))
    }
    #[inline(always)]
    fn min_val(self, other: Self) -> Self {
        Self(self.0.min_val(other.0))
    }
    #[inline(always)]
    fn norm_cdf(self) -> Self {
        Self(self.0.norm_cdf())
    }
    #[inline(always)]
    fn smooth_heaviside_c2(self, threshold: Self, half_width: f64) -> Self {
        Self(self.0.smooth_heaviside_c2(threshold.0, half_width))
    }
    #[inline(always)]
    fn select_ge_zero(self, if_ge: Self, if_lt: Self) -> Self {
        Self(self.0.select_ge_zero(if_ge.0, if_lt.0))
    }
}

impl MlqmcScalar for TapeVar8 {
    type Shock = F64x8;
    const LANES: usize = 8;

    #[inline(always)]
    fn needs_second_order() -> bool {
        false
    }

    fn conditional_black(input: [Self; 5], call: bool, digital: bool) -> Self {
        let [spot, strike, carry, width, cash] = input;
        if width.to_array().iter().any(|&w| w <= 0.002 || w > 12.) {
            // Recover each lane's local partials from the shared scalar Black
            // kernel. Keep the batch on the existing first-order SIMD tape.
            let jets: [_; 8] = std::array::from_fn(|lane| {
                let active =
                    std::array::from_fn(|i| ql_ad::Dual::<5>::variable(input[i].val()[lane], i));
                conditional_black(active, call, digital)
            });
            return ql_ad::SimdTapeScope::with_active(|tape| {
                let value = F64x8::from_array(jets.map(|x| x.val));
                let mut out = tape.constant(value);
                for (i, x) in input.iter().enumerate() {
                    let weight = F64x8::from_array(jets.map(|x| x.d[i]));
                    out = tape.record_binary(out, x.raw(), value, F64x8::splat(1.), weight);
                }
                Self(out)
            });
        }
        let f = spot * carry.exp();
        let k = (-strike).select_ge_zero(f, strike);
        let sign = if call { 1. } else { -1. };
        let m = (f / k).ln() / width;
        let lo = ((m - width * 0.5) * sign).norm_cdf();
        if digital {
            return cash * lo;
        }
        let hi = ((m + width * 0.5) * sign).norm_cdf();
        let bs = (f * hi - k * lo) * sign;
        cash * (-strike).select_ge_zero(if call { f - strike } else { Self::zero() }, bs)
    }

    #[inline(always)]
    fn zero() -> Self {
        Self::zero()
    }
    #[inline(always)]
    fn one() -> Self {
        Self::one()
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        Self::from_f64(v)
    }
    #[inline(always)]
    fn from_shock(z: F64x8) -> Self {
        Self::from_simd(z)
    }
    #[inline(always)]
    fn from_lane_array(arr: [f64; 8]) -> Self {
        Self::from_array(arr)
    }
    #[inline(always)]
    fn to_lane_array(self) -> [f64; 8] {
        self.to_array()
    }
    #[inline(always)]
    fn primal_lanes(self) -> [f64; 8] {
        self.to_array()
    }
    #[inline(always)]
    fn all_lanes_finite(self, valid_lanes: usize) -> bool {
        let arr = self.to_array();
        arr[..valid_lanes.min(8)].iter().all(|v| v.is_finite())
    }
    #[inline(always)]
    fn has_nonzero_derivative_lanes(self) -> bool {
        self.0.idx != Self::zero().0.idx
    }
    #[inline(always)]
    fn mul_f64(self, c: f64) -> Self {
        self * c
    }
    #[inline(always)]
    fn add_f64(self, c: f64) -> Self {
        self + c
    }
    #[inline(always)]
    fn div_f64(self, c: f64) -> Self {
        self / c
    }
    #[inline(always)]
    fn mul_shock(self, z: F64x8) -> Self {
        self * z
    }
    #[inline(always)]
    fn exp(self) -> Self {
        Self::exp(self)
    }
    #[inline(always)]
    fn exp_m1(self) -> Self {
        Self::exp_m1(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        Self::ln(self)
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        Self::ln_1p(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }
    #[inline(always)]
    fn tanh(self) -> Self {
        Self::tanh(self)
    }
    #[inline(always)]
    fn powf(self, p: f64) -> Self {
        Self::powf(self, p)
    }
    #[inline(always)]
    fn max_val(self, other: Self) -> Self {
        Self::max_val(self, other)
    }
    #[inline(always)]
    fn min_val(self, other: Self) -> Self {
        Self::min_val(self, other)
    }
    #[inline(always)]
    fn norm_cdf(self) -> Self {
        Self::norm_cdf(self)
    }
    #[inline(always)]
    fn smooth_heaviside_c2(self, threshold: Self, half_width: f64) -> Self {
        Self::smooth_heaviside_c2(self, threshold, half_width)
    }
    #[inline(always)]
    fn select_ge_zero(self, if_ge: Self, if_lt: Self) -> Self {
        Self::select_ge_zero(self, if_ge, if_lt)
    }
}

/// Branchless lane-safe check for whether any active lane satisfies `x <= threshold`.
#[inline]
pub(crate) fn any_active_lane_le<S: MlqmcScalar>(x: S, threshold: f64, valid_lanes: usize) -> bool {
    let arr = x.primal_lanes();
    arr[..valid_lanes.min(S::LANES)]
        .iter()
        .any(|&v| !v.is_finite() || v <= threshold)
}

// Keep the sampling error in cash units when the variance underflows.
// Preserve the original variance summation for ordinary-sized estimates.
#[derive(Clone, Copy, Debug, Default)]
struct SamplingVariance {
    variance: f64,
    standard_error: f64,
}

impl SamplingVariance {
    fn from_error(standard_error: f64) -> Self {
        Self {
            variance: standard_error * standard_error,
            standard_error,
        }
    }

    fn combine(self, other: Self) -> Self {
        let variance = self.variance + other.variance;
        if variance.is_normal() {
            Self {
                variance,
                standard_error: variance.sqrt(),
            }
        } else {
            Self::from_error(self.standard_error.hypot(other.standard_error))
        }
    }
}

impl From<crate::SampleError> for MlqmcError {
    fn from(_: crate::SampleError) -> Self {
        Self::Numerical("invalid MLQMC sample or statistic")
    }
}

fn fixed_price<T: Real>(
    alloc: &MlqmcFixedAllocation,
    params: bridge::SobolLevelParams,
    mut payoff: impl FnMut(usize, HierarchicalBrownianIncrements<'_>) -> Result<T, MlqmcError>,
) -> Result<T, MlqmcError> {
    MlqmcConfig::check_hierarchy(
        params.factors,
        params.base_steps,
        alloc.log2_points_per_level.len() - 1,
    )?;
    let mut total = OrderedSum::default();
    for (level, &m) in alloc.log2_points_per_level.iter().enumerate() {
        let mut level_mean = AntitheticMean::new(false);
        bridge::for_each_replicate_tree(level, params, |tree| {
            let mut net = AntitheticMean::new(false);
            for ordinal in 0..(1_u32 << m) {
                let value = payoff(level, tree.sample_increments_at(ordinal)?)?;
                if !value.all_lanes_finite() {
                    return Err(MlqmcError::Numerical(
                        "non-finite AD lane in MLQMC evaluation",
                    ));
                }
                net.push(value);
            }
            level_mean.push(net.finish()?);
            Ok(())
        })?;
        total.add(level_mean.finish()?);
    }
    let estimate = total.value();
    if !estimate.all_lanes_finite() {
        return Err(MlqmcError::Numerical(
            "non-finite AD output in MLQMC pricer",
        ));
    }
    Ok(estimate)
}

#[derive(Clone, Debug)]
struct Net {
    points: MonteCarloMoments,
    mean: f64,
}

impl Net {
    fn new(points: MonteCarloMoments) -> Result<Self, MlqmcError> {
        Ok(Self {
            mean: points.sample_mean()?,
            points,
        })
    }
}

/// Preserve the two-pass centered reduction for ordinary replicates.
/// Near cancellation, tightly clustered replicates, and lost squares require
/// the low part of each net mean and scaled dispersion.
fn rqmc_mean_and_variance<'a>(
    nets: impl ExactSizeIterator<Item = &'a Net> + Clone,
) -> Result<(f64, SamplingVariance), MlqmcError> {
    let means = nets.clone().map(|n| n.mean);
    let base = means.clone().next().expect("nonempty allocation");
    if means.len() == 1 {
        return Ok((base, SamplingVariance::default()));
    }
    let r = means.len() as f64;
    let offset = means.clone().map(|m| m - base).sum::<f64>() / r;
    let mean = base + offset;
    let sum_sq = means
        .clone()
        .map(|m| ((m - base) - offset).powi(2))
        .sum::<f64>();
    let variance = sum_sq / (r * (r - 1.));
    let peak = means.map(f64::abs).fold(0., f64::max);
    if variance.is_normal() && mean.abs() > 1e-8 * peak && sum_sq.sqrt() > 1e-8 * peak {
        return Ok((
            mean,
            SamplingVariance {
                variance,
                standard_error: variance.sqrt(),
            },
        ));
    }
    let mut stats = MonteCarloMoments::default();
    for net in nets {
        stats.push_replicate_mean(&net.points)?;
    }
    let (mean, se) = stats.estimate()?;
    Ok((mean, SamplingVariance::from_error(se)))
}

/// Ordinary least squares slope of `y` on `x` for `(x, y)` pairs.
/// Returns `None` if fewer than 2 points, zero `x`-variance, or non-finite slope.
#[inline]
pub(crate) fn ols_slope(pairs: &[(f64, f64)]) -> Option<f64> {
    if pairs.len() < 2 {
        return None;
    }
    let n = pairs.len() as f64;
    let mx = pairs.iter().map(|&(x, _)| x).sum::<f64>() / n;
    let my = pairs.iter().map(|&(_, y)| y).sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for &(x, y) in pairs {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den <= 0.0 || !num.is_finite() {
        return None;
    }
    let slope = num / den;
    slope.is_finite().then_some(slope)
}
