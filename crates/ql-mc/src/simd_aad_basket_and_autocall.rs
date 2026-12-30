//! 8-Lane `ArenaTape<F64x8>` Portable-SIMD Prefix-Checkpointed Reverse-Mode AAD
//! Multi-Asset Basket Bermudan/American LSMC (Danskin + Full Regression-VJP) and
//! Structured Autocallable Engine.
//!
//! # Architecture
//! 1. **Single-Record Market Prefix (`0..mark`):** All $d$ spots $S_{0,i}$, bucketed
//!    piecewise-constant term volatilities $\sigma_{k,i}$, dividend yields $q_i$,
//!    piecewise-constant interval rates $r_k$, and $d(d-1)/2$ lower-triangular
//!    correlations (factored via differentiable `<TapeVar8>` Cholesky $L L^\top = \Sigma$)
//!    are registered once via [`SimdTapeScope::input_splat`] before [`SimdTapeScope::set_mark`].
//! 2. **8-Lane Branchless SIMD Path Streaming:** Correlated multi-asset paths from
//!    `PhiloxAntithetic`, `Philox`, `SobolBridge`, or `BurleyOwenBridge` are packed into
//!    8-lane [`F64x8`] chunks with safe `0.0` normal shocks and zero cotangent tail masks
//!    for arbitrary `n_paths` (including non-multiples of 8 such as `1, 7, 13, 19`).
//! 3. **Constant-Memory Reverse Sweep:** Each chunk sweeps masked adjoints back to `mark`
//!    into a reusable [`SimdAdjointAccumulator`] and rewinds via
//!    [`SimdTapeScope::rewind_to_mark`], yielding strictly constant
//!    $O(N_{\text{prefix}} + N_{\text{chunk}})$ peak tape memory independent of `n_paths`.
//! 4. **Engine 1 — Multi-Asset Basket Bermudan/American LSMC:**
//!    - Stage 1 fits cross-asset Chebyshev/Laguerre polynomial ridge continuation
//!      regressions $(A_k^\top A_k + \lambda I)\hat\beta_k = A_k^\top Y_k$ in primal
//!      `F64x8`/`f64` with zero tape cost.
//!    - Stage 2 supports both [`LsmcAdMode::FrozenPolicyDanskin`] (branchless
//!      [`TapeVar8::select_ge_zero`] stopping) and [`LsmcAdMode::FullRegressionVjp`]
//!      ($C^2$ Hermite exercise blending + exact implicit-function ridge adjoint solve
//!      $(A_k^\top A_k + \lambda I) w_k = \bar\beta_k$ + Stage-2b 8-lane training pullback).
//! 5. **Engine 2 — Multi-Asset Structured Autocallables:**
//!    Supports `StepDownAutocall`, `PhoenixMemory`, `Snowball`, `Lizard`, and
//!    `BermudanCallable` (issuer callability via Stage-1 LSMC + optional full regression
//!    VJP) with $C^2$ Hermite fuzzy barriers and knock-in put at maturity.

use crate::mc_multi_asset_stopping::{
    MultiAssetMcError, MultiAssetPathDriver, NormalPathSource, check_basis_size, check_dimension,
    checked_path_len, enumerate_multi_indices, validate_coefficients, validate_correlation_entries,
    validate_frozen_basis, valuation_seed_for,
};
use crate::sample_moments::AntitheticStats;
use crate::{BridgeOrdering, SobolFamily};
use core::fmt;
use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};
use core::simd::num::SimdFloat;
use ql_ad::{
    AdjointResult, CONST_IDX, F64x8, Real, SimdAdjointAccumulator, SimdAdjointResult, SimdReal,
    SimdTapeScope, TapeScope, TapeVar, TapeVar8,
};

/// SIMD lane width of [`ql_ad::ArenaTape<F64x8>`].
pub const SIMD_AAD_MC_LANES: usize = 8;

const CHOLESKY_PIVOT_TOL: f64 = 1e-12;
const MAX_LSMC_BASIS_LEN: usize = 2_048;
const MIN_SMOOTHING_EPS: f64 = 1e-150;

// ---------------------------------------------------------------------------
// Error, Market, and Generator Specifications
// ---------------------------------------------------------------------------

/// Errors returned by the 8-lane SIMD AAD multi-asset basket & autocallable engines.
#[derive(Clone, Debug, PartialEq)]
pub enum SimdAadMcError {
    /// Invalid numerical parameter, time grid, smoothing width, or sample count.
    InvalidInput(String),
    /// Mismatched asset, time-bucket, or matrix dimension.
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },
    /// Non-symmetric, non-unit-diagonal, or non-strictly-SPD correlation matrix.
    InvalidCorrelation(String),
    /// QMC sequence or Brownian bridge construction/draw failure.
    SequenceError(String),
    /// Singular or ill-conditioned ridge regression system.
    SingularRegression(String),
    /// Tape scope or adjoint accumulation failure.
    TapeError(String),
    /// Non-finite valuation or AAD gradient output.
    NonFiniteOutput(String),
}

impl fmt::Display for SimdAadMcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(m) => write!(f, "invalid SIMD AAD MC input: {m}"),
            Self::DimensionMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::InvalidCorrelation(m) => write!(f, "invalid SPD correlation matrix: {m}"),
            Self::SequenceError(m) => write!(f, "QMC/RNG sequence error: {m}"),
            Self::SingularRegression(m) => write!(f, "singular LSMC ridge regression: {m}"),
            Self::TapeError(m) => write!(f, "SIMD tape error: {m}"),
            Self::NonFiniteOutput(m) => write!(f, "non-finite SIMD AAD MC output: {m}"),
        }
    }
}

impl From<crate::SampleError> for SimdAadMcError {
    fn from(error: crate::SampleError) -> Self {
        Self::NonFiniteOutput(error.to_string())
    }
}

impl std::error::Error for SimdAadMcError {}

impl From<MultiAssetMcError> for SimdAadMcError {
    fn from(error: MultiAssetMcError) -> Self {
        match error {
            MultiAssetMcError::InvalidInput(message) => Self::InvalidInput(message),
            MultiAssetMcError::DimensionMismatch {
                expected,
                actual,
                context,
            } => Self::DimensionMismatch {
                expected,
                actual,
                context,
            },
            MultiAssetMcError::InvalidCorrelation(message) => Self::InvalidCorrelation(message),
            MultiAssetMcError::SequenceError(message) => Self::SequenceError(message),
        }
    }
}

/// Correlated multi-asset Black–Scholes market with piecewise-constant term volatilities
/// and interval continuously compounded rates over observation/simulation dates
/// $0 < t_1 < \dots < t_M$.
#[derive(Clone, Debug, PartialEq)]
pub struct SimdMultiAssetMarket {
    /// Initial asset spots $S_{0,i} > 0$, length $d \ge 1$.
    pub spots: Vec<f64>,
    /// Strictly increasing positive observation/simulation dates $0 < t_1 < \dots < t_M$.
    pub times: Vec<f64>,
    /// Piecewise-constant bucket volatilities `vols[k][i]` ($\sigma_{k,i} > 0$) on interval
    /// $(t_k, t_{k+1}]$ (with $t_0 = 0$), shape $M \times d$.
    pub vols: Vec<Vec<f64>>,
    /// Per-asset continuous dividend yields $q_i$, length $d$.
    pub divs: Vec<f64>,
    /// Piecewise-constant continuously compounded rates `rates[k]` ($r_k$) on interval
    /// $(t_k, t_{k+1}]$, length $M$. Discount factor to $t_m$ is
    /// $P(0, t_m) = \exp(-\sum_{k=0}^{m-1} r_k \Delta t_k)$.
    pub rates: Vec<f64>,
    /// Symmetric strictly positive-definite $d \times d$ correlation matrix $\Sigma$ with unit diagonal.
    pub correlation: Vec<Vec<f64>>,
}

impl SimdMultiAssetMarket {
    /// Construct a market with flat term volatilities and flat rate across `times`.
    pub fn flat(
        spots: Vec<f64>,
        vols: Vec<f64>,
        divs: Vec<f64>,
        rate: f64,
        correlation: Vec<Vec<f64>>,
        times: Vec<f64>,
    ) -> Self {
        let m = times.len();
        Self {
            spots,
            times,
            vols: vec![vols; m],
            divs,
            rates: vec![rate; m],
            correlation,
        }
    }

    /// Number of underlying assets $d$.
    pub fn num_assets(&self) -> usize {
        self.spots.len()
    }

    /// Number of observation/simulation dates $M$.
    pub fn num_steps(&self) -> usize {
        self.times.len()
    }

    /// Number of unique lower-triangular correlation pairs $d(d-1)/2$.
    pub fn num_corr_pairs(&self) -> usize {
        let d = self.spots.len();
        usize::try_from((d as u128) * d.saturating_sub(1) as u128 / 2).unwrap_or(usize::MAX)
    }

    /// Validate all market inputs, dimensions, strict time monotonicity, and SPD Cholesky.
    pub fn validate(&self) -> Result<ValidatedMarket, SimdAadMcError> {
        let (d, m) = (self.spots.len(), self.times.len());
        if d == 0 || m == 0 {
            return Err(SimdAadMcError::InvalidInput(
                "at least one asset and one observation date are required".into(),
            ));
        }
        if self.spots.iter().any(|&s| !s.is_finite() || s <= 0.0) {
            return Err(SimdAadMcError::InvalidInput(
                "spots must be finite and strictly positive".into(),
            ));
        }
        check_dimension(d, self.divs.len(), "divs")?;
        if self.divs.iter().any(|&q| !q.is_finite()) {
            return Err(SimdAadMcError::InvalidInput(
                "dividend yields must be finite".into(),
            ));
        }
        check_dimension(m, self.rates.len(), "rates")?;
        if self.rates.iter().any(|&r| !r.is_finite()) {
            return Err(SimdAadMcError::InvalidInput("rates must be finite".into()));
        }
        check_dimension(m, self.vols.len(), "vols time buckets")?;
        for row in &self.vols {
            check_dimension(d, row.len(), "vols asset row")?;
            if row.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(SimdAadMcError::InvalidInput(
                    "volatilities must be finite and strictly positive".into(),
                ));
            }
        }
        let mut dts = Vec::with_capacity(m);
        let mut sqrt_dts = Vec::with_capacity(m);
        let mut prev_t = 0.0;
        for &t in &self.times {
            if !t.is_finite() || t <= prev_t {
                return Err(SimdAadMcError::InvalidInput(
                    "times must be finite, strictly positive, and strictly increasing".into(),
                ));
            }
            let dt = t - prev_t;
            dts.push(dt);
            sqrt_dts.push(dt.sqrt());
            prev_t = t;
        }
        let chol_l = validate_and_cholesky_f64(&self.correlation, d)?;
        let mut drifts = vec![vec![0.0; d]; m];
        let mut vol_sqrt_dts = vec![vec![0.0; d]; m];
        let mut step_dfs = Vec::with_capacity(m);
        for k in 0..m {
            let (dt, sdt) = (dts[k], sqrt_dts[k]);
            step_dfs.push((-self.rates[k] * dt).exp());
            for i in 0..d {
                let sig = self.vols[k][i];
                drifts[k][i] = (self.rates[k] - self.divs[i] - 0.5 * sig * sig) * dt;
                vol_sqrt_dts[k][i] = sig * sdt;
            }
        }
        Ok(ValidatedMarket {
            d,
            m,
            dts,
            sqrt_dts,
            chol_l,
            drifts,
            vol_sqrt_dts,
            step_dfs,
        })
    }
}

/// Pre-validated primal market arrays shared across Stage 1 and Stage 2.
#[derive(Clone, Debug)]
pub struct ValidatedMarket {
    d: usize,
    m: usize,
    dts: Vec<f64>,
    sqrt_dts: Vec<f64>,
    chol_l: Vec<Vec<f64>>,
    drifts: Vec<Vec<f64>>,
    vol_sqrt_dts: Vec<Vec<f64>>,
    step_dfs: Vec<f64>,
}

/// Lower-triangular pair index for correlation entry `(i, j)` with `i != j`.
#[inline]
pub fn corr_pair_index(i: usize, j: usize) -> Option<usize> {
    if i == j {
        return None;
    }
    let (row, col) = if i > j { (i, j) } else { (j, i) };
    usize::try_from((row as u128) * ((row - 1) as u128) / 2 + col as u128).ok()
}

fn validate_and_cholesky_f64(corr: &[Vec<f64>], d: usize) -> Result<Vec<Vec<f64>>, SimdAadMcError> {
    check_dimension(d, corr.len(), "correlation matrix")?;
    validate_correlation_entries(corr, 1e-12, 1.0)?;
    let mut l = vec![vec![0.0; d]; d];
    for i in 0..d {
        for j in 0..i {
            let mut sum = corr[i][j];
            for p in 0..j {
                sum -= l[i][p] * l[j][p];
            }
            l[i][j] = sum / l[j][j];
        }
        let mut diag = 1.0;
        for &lip in l[i].iter().take(i) {
            diag -= lip * lip;
        }
        if !diag.is_finite() || diag <= CHOLESKY_PIVOT_TOL {
            return Err(SimdAadMcError::InvalidCorrelation(format!(
                "correlation matrix is not strictly positive definite (pivot {i} = {diag:.3e})"
            )));
        }
        l[i][i] = diag.sqrt();
    }
    Ok(l)
}

/// Deterministic RNG / QMC generator policy packed into 8-lane `F64x8` chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdPathGenerator {
    /// Counter-based [`crate::PhiloxRng`] with antithetic path pairing (`z`, `-z`).
    PhiloxAntithetic { seed: u64 },
    /// Counter-based [`crate::PhiloxRng`] without antithetic pairing.
    Philox { seed: u64 },
    /// Unscrambled Sobol sequence bridged across time via [`crate::SobolBrownianGenerator`].
    SobolBridge {
        family: SobolFamily,
        direction_seed: u32,
        ordering: BridgeOrdering,
    },
    /// Burley-2020 Owen-scrambled Sobol sequence bridged across time via [`crate::SobolBrownianGenerator`].
    BurleyOwenBridge {
        family: SobolFamily,
        direction_seed: u32,
        scramble_seed: u32,
        ordering: BridgeOrdering,
    },
}

impl Default for SimdPathGenerator {
    fn default() -> Self {
        Self::PhiloxAntithetic { seed: 42 }
    }
}

impl SimdPathGenerator {
    fn driver(self) -> (MultiAssetPathDriver, u64) {
        use MultiAssetPathDriver as Driver;
        match self {
            Self::PhiloxAntithetic { seed } => (Driver::Philox { antithetic: true }, seed),
            Self::Philox { seed } => (Driver::Philox { antithetic: false }, seed),
            Self::SobolBridge {
                family,
                direction_seed,
                ordering,
            } => (
                Driver::SobolBridge {
                    family,
                    direction_seed,
                    ordering,
                },
                0,
            ),
            Self::BurleyOwenBridge {
                family,
                direction_seed,
                scramble_seed,
                ordering,
            } => (
                Driver::BurleyBridge {
                    family,
                    direction_seed,
                    scramble_seed,
                    ordering,
                },
                0,
            ),
        }
    }
}

struct SimdNormalChunkStream {
    inner: NormalPathSource,
    total_paths: usize,
    emitted_paths: usize,
    path_buf: Vec<f64>,
    lane_scratch: Vec<[f64; SIMD_AAD_MC_LANES]>,
}

impl SimdNormalChunkStream {
    fn try_new(
        gen_cfg: SimdPathGenerator,
        d: usize,
        times: &[f64],
        total_paths: usize,
        training_paths: usize,
    ) -> Result<Self, SimdAadMcError> {
        let (driver, seed) = gen_cfg.driver();
        let seed = if training_paths == 0 {
            seed
        } else {
            valuation_seed_for(seed)
        };
        let skip = driver.checked_qmc_skip(training_paths, total_paths)?;
        let total = checked_path_len(SIMD_AAD_MC_LANES, times.len(), d)? / SIMD_AAD_MC_LANES;
        let inner = NormalPathSource::try_new(driver, d, times.to_vec(), seed, skip)?;
        Ok(Self {
            inner,
            total_paths,
            emitted_paths: 0,
            path_buf: vec![0.0; total],
            lane_scratch: vec![[0.0; SIMD_AAD_MC_LANES]; total],
        })
    }

    fn next_scalar_path(&mut self, out: &mut [f64]) -> Result<bool, SimdAadMcError> {
        if self.emitted_paths >= self.total_paths {
            return Ok(false);
        }
        self.inner.next_standard_normals(out)?;
        self.emitted_paths += 1;
        Ok(true)
    }

    fn next_simd_chunk(
        &mut self,
        chunk_out: &mut [F64x8],
    ) -> Result<Option<usize>, SimdAadMcError> {
        if self.emitted_paths >= self.total_paths {
            return Ok(None);
        }
        let valid = (self.total_paths - self.emitted_paths).min(SIMD_AAD_MC_LANES);
        self.lane_scratch.fill([0.0; SIMD_AAD_MC_LANES]);
        for lane in 0..valid {
            self.inner.next_standard_normals(&mut self.path_buf)?;
            for (dst, &val) in self.lane_scratch.iter_mut().zip(&self.path_buf) {
                dst[lane] = val;
            }
        }
        for (dst, &arr) in chunk_out.iter_mut().zip(&self.lane_scratch) {
            *dst = F64x8::from_array(arr);
        }
        self.emitted_paths += valid;
        Ok(Some(valid))
    }
}

// ---------------------------------------------------------------------------
// Diagnostics, Greeks, Statistics & AD Backend Abstraction
// ---------------------------------------------------------------------------

/// Tape and chunking diagnostics confirming constant $O(N_{\text{prefix}} + N_{\text{chunk}})$
/// peak tape memory independent of `n_paths`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimdAadTapeDiagnostics {
    /// SIMD lanes per tape node (`8` for `ArenaTape<F64x8>`, `1` for scalar `TapeVar<f64>`).
    pub simd_lanes: usize,
    /// Number of SIMD chunks streamed for valuation (`n_paths.div_ceil(simd_lanes)`).
    pub n_simd_chunks: usize,
    /// Prefix tape ops recorded before `set_mark()`.
    pub prefix_tape_ops: usize,
    /// Peak tape length reached across all streamed chunks.
    pub peak_tape_ops: usize,
}

/// Complete first-order AAD market Greeks across all $d$ assets, $M$ time buckets,
/// and $d(d-1)/2$ lower-triangular Cholesky correlations.
#[derive(Clone, Debug, PartialEq)]
pub struct SimdMultiAssetGreeks {
    /// Spot Deltas $\partial V / \partial S_{0,i}$, length $d$.
    pub deltas: Vec<f64>,
    /// Bucketed term Vegas $\partial V / \partial \sigma_{k,i}$, shape $M \times d$.
    pub bucketed_vegas: Vec<Vec<f64>>,
    /// Parallel Vegas $\sum_{k=0}^{M-1} \partial V / \partial \sigma_{k,i}$, length $d$.
    pub total_vegas: Vec<f64>,
    /// Bucketed rate Rhos $\partial V / \partial r_k$, length $M$.
    pub bucketed_rhos: Vec<f64>,
    /// Parallel Rho $\sum_{k=0}^{M-1} \partial V / \partial r_k$.
    pub total_rho: f64,
    /// Dividend yield sensitivities $\partial V / \partial q_i$, length $d$.
    pub dividend_sensitivities: Vec<f64>,
    /// Correlation Cegas $\partial V / \partial \rho_{i,j}$ for $1 \le i < d$, $0 \le j < i$
    /// (row-major lower triangle, length $d(d-1)/2$, symmetric perturbation $\delta\Sigma_{i,j}=\delta\Sigma_{j,i}$).
    pub cegas: Vec<f64>,
    /// Symmetric $d \times d$ Cega matrix with `0.0` diagonal and `cega_matrix[i][j] = cegas[pair]`.
    pub cega_matrix: Vec<Vec<f64>>,
}

impl SimdMultiAssetGreeks {
    fn from_raw(
        deltas: Vec<f64>,
        bucketed_vegas: Vec<Vec<f64>>,
        bucketed_rhos: Vec<f64>,
        dividend_sensitivities: Vec<f64>,
        cegas: Vec<f64>,
    ) -> Result<Self, SimdAadMcError> {
        let d = deltas.len();
        let mut total_vegas = vec![0.0; d];
        for row in &bucketed_vegas {
            for (acc, &v) in total_vegas.iter_mut().zip(row) {
                *acc += v;
            }
        }
        let total_rho: f64 = bucketed_rhos.iter().sum();
        let mut cega_matrix = vec![vec![0.0; d]; d];
        let mut pair = 0usize;
        for i in 1..d {
            for j in 0..i {
                let c = cegas[pair];
                cega_matrix[i][j] = c;
                cega_matrix[j][i] = c;
                pair += 1;
            }
        }
        let all_finite = deltas.iter().all(|x| x.is_finite())
            && bucketed_vegas.iter().flatten().all(|x| x.is_finite())
            && total_vegas.iter().all(|x| x.is_finite())
            && bucketed_rhos.iter().all(|x| x.is_finite())
            && total_rho.is_finite()
            && dividend_sensitivities.iter().all(|x| x.is_finite())
            && cegas.iter().all(|x| x.is_finite());
        if !all_finite {
            return Err(SimdAadMcError::NonFiniteOutput(
                "non-finite AAD Greek detected".into(),
            ));
        }
        Ok(Self {
            deltas,
            bucketed_vegas,
            total_vegas,
            bucketed_rhos,
            total_rho,
            dividend_sensitivities,
            cegas,
            cega_matrix,
        })
    }
}

trait AdNum:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    type Shock: Copy;
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(v: f64) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn max_val(self, other: Self) -> Self;
    fn min_val(self, other: Self) -> Self;
    fn mul_f64(self, c: f64) -> Self;
    fn sub_f64(self, c: f64) -> Self;
    fn mul_shock(self, z: Self::Shock) -> Self;
    fn lane(self, i: usize) -> f64;
    fn local(self, f: impl Fn(usize, f64) -> (f64, f64)) -> Self;
    fn apply_return(self, change: Self) -> Self;
    fn select_ge_zero_shock(cond: Self::Shock, pos: Self, neg: Self) -> Self;
}

impl AdNum for f64 {
    type Shock = f64;
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn exp(self) -> Self {
        f64::exp(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        f64::ln(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline(always)]
    fn max_val(self, o: Self) -> Self {
        if self >= o { self } else { o }
    }
    #[inline(always)]
    fn min_val(self, o: Self) -> Self {
        if self <= o { self } else { o }
    }
    #[inline(always)]
    fn mul_f64(self, c: f64) -> Self {
        self * c
    }
    #[inline(always)]
    fn sub_f64(self, c: f64) -> Self {
        self - c
    }
    #[inline(always)]
    fn mul_shock(self, z: f64) -> Self {
        self * z
    }
    fn lane(self, _: usize) -> f64 {
        self
    }
    fn local(self, f: impl Fn(usize, f64) -> (f64, f64)) -> Self {
        f(0, self).0
    }
    fn apply_return(self, change: Self) -> Self {
        crate::paths::spot_from_log_return(self, change)
    }
    #[inline(always)]
    fn select_ge_zero_shock(c: f64, p: Self, n: Self) -> Self {
        if c >= 0.0 { p } else { n }
    }
}

impl AdNum for TapeVar<f64> {
    type Shock = f64;
    #[inline(always)]
    fn zero() -> Self {
        <Self as Real>::zero()
    }
    #[inline(always)]
    fn one() -> Self {
        <Self as Real>::one()
    }
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        <Self as Real>::from_f64(v)
    }
    #[inline(always)]
    fn exp(self) -> Self {
        <Self as Real>::exp(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        <Self as Real>::ln(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        <Self as Real>::sqrt(self)
    }
    #[inline(always)]
    fn max_val(self, o: Self) -> Self {
        <Self as Real>::max_val(self, o)
    }
    #[inline(always)]
    fn min_val(self, o: Self) -> Self {
        <Self as Real>::min_val(self, o)
    }
    #[inline(always)]
    fn mul_f64(self, c: f64) -> Self {
        self * c
    }
    #[inline(always)]
    fn sub_f64(self, c: f64) -> Self {
        self - c
    }
    #[inline(always)]
    fn mul_shock(self, z: f64) -> Self {
        self * z
    }
    fn lane(self, _: usize) -> f64 {
        self.val
    }
    fn local(self, f: impl Fn(usize, f64) -> (f64, f64)) -> Self {
        let (v, d) = f(0, self.val);
        if self.idx == CONST_IDX {
            return <Self as Real>::from_f64(v);
        }
        TapeScope::with_active(|t| t.record_unary(self, v, d))
    }
    fn apply_return(self, change: Self) -> Self {
        crate::paths::spot_from_log_return(self, change)
    }
    #[inline(always)]
    fn select_ge_zero_shock(c: f64, p: Self, n: Self) -> Self {
        if c >= 0.0 { p } else { n }
    }
}

impl AdNum for TapeVar8 {
    type Shock = F64x8;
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
    fn exp(self) -> Self {
        Self::exp(self)
    }
    #[inline(always)]
    fn ln(self) -> Self {
        Self::ln(self)
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        Self::sqrt(self)
    }
    #[inline(always)]
    fn max_val(self, o: Self) -> Self {
        Self::max_val(self, o)
    }
    #[inline(always)]
    fn min_val(self, o: Self) -> Self {
        Self::min_val(self, o)
    }
    #[inline(always)]
    fn mul_f64(self, c: f64) -> Self {
        self * c
    }
    #[inline(always)]
    fn sub_f64(self, c: f64) -> Self {
        self - c
    }
    #[inline(always)]
    fn mul_shock(self, z: F64x8) -> Self {
        self * z
    }
    fn lane(self, i: usize) -> f64 {
        self.val[i]
    }
    fn local(self, f: impl Fn(usize, f64) -> (f64, f64)) -> Self {
        let mut v = F64x8::splat(0.);
        let mut d = v;
        for i in 0..SIMD_AAD_MC_LANES {
            (v[i], d[i]) = f(i, self.val[i]);
        }
        if self.idx == CONST_IDX {
            return Self::from_simd(v);
        }
        SimdTapeScope::with_active(|t| Self(t.record_unary(self.0, v, d)))
    }
    fn apply_return(self, change: Self) -> Self {
        let growth = change.exp();
        if growth.val.is_normal().all() {
            self * growth
        } else {
            // Scale the growth before multiplying, so the spot and its
            // carry sensitivity can survive underflow of exp(change).
            let quarter = (change * 0.25).exp();
            self * quarter * quarter * quarter * quarter
        }
    }
    #[inline(always)]
    fn select_ge_zero_shock(c: F64x8, p: Self, n: Self) -> Self {
        Self::from_simd(c).select_ge_zero(p, n)
    }
}

trait TapeBackend: Sized {
    type Var: AdNum;
    const LANES: usize;

    fn new_active() -> Self;
    fn input_splat(&mut self, v: f64) -> Self::Var;
    fn set_mark(&mut self) -> usize;
    fn propagate_chunk(
        &mut self,
        out: Self::Var,
        valid_lanes: usize,
        scale: f64,
        peak_ops: &mut usize,
    ) -> Result<(), SimdAadMcError>;
    fn rewind_to_mark(&mut self);
    fn seed_prefix_scalar(&mut self, var: Self::Var, weight: f64) -> Result<(), SimdAadMcError>;
    fn read_prefix_scalar(&self, var: Self::Var) -> f64;
    fn finalize_greeks(
        self,
        prefix: &MarketTapePrefix<Self::Var>,
    ) -> Result<SimdMultiAssetGreeks, SimdAadMcError>;
    fn zero_shock() -> <Self::Var as AdNum>::Shock;
    fn shock_from_lanes(lanes: [f64; SIMD_AAD_MC_LANES]) -> <Self::Var as AdNum>::Shock;
    fn var_to_lanes(v: Self::Var) -> [f64; SIMD_AAD_MC_LANES];
    fn next_chunk(
        stream: &mut SimdNormalChunkStream,
        buf: &mut [<Self::Var as AdNum>::Shock],
    ) -> Result<Option<usize>, SimdAadMcError>;
}

struct SimdBackend {
    acc: SimdAdjointAccumulator,
}

impl TapeBackend for SimdBackend {
    type Var = TapeVar8;
    const LANES: usize = SIMD_AAD_MC_LANES;

    fn new_active() -> Self {
        Self {
            acc: SimdAdjointAccumulator::new(),
        }
    }
    fn input_splat(&mut self, v: f64) -> TapeVar8 {
        SimdTapeScope::input_splat(v)
    }
    fn set_mark(&mut self) -> usize {
        SimdTapeScope::set_mark();
        SimdTapeScope::with_active(|t| {
            self.acc.reset_for_mark(t);
            t.mark()
        })
    }
    fn propagate_chunk(
        &mut self,
        out: TapeVar8,
        valid_lanes: usize,
        scale: f64,
        peak_ops: &mut usize,
    ) -> Result<(), SimdAadMcError> {
        let mut seed_arr = [0.0_f64; SIMD_AAD_MC_LANES];
        seed_arr[..valid_lanes].fill(scale);
        let seed = F64x8::from_array(seed_arr);
        SimdTapeScope::with_active(|tape| {
            *peak_ops = (*peak_ops).max(tape.len());
            self.acc
                .try_propagate_to_mark_with_seed(tape, out, seed)
                .map_err(|e| SimdAadMcError::TapeError(e.to_string()))
        })
    }
    fn rewind_to_mark(&mut self) {
        SimdTapeScope::rewind_to_mark();
    }
    fn seed_prefix_scalar(&mut self, var: TapeVar8, weight: f64) -> Result<(), SimdAadMcError> {
        if weight != 0.0 && var.idx != CONST_IDX {
            let seed = F64x8::from_array([weight, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            SimdTapeScope::with_active(|tape| {
                self.acc
                    .try_propagate_to_mark_with_seed(tape, var, seed)
                    .map_err(|e| SimdAadMcError::TapeError(e.to_string()))
            })?;
        }
        Ok(())
    }
    fn read_prefix_scalar(&self, var: TapeVar8) -> f64 {
        self.acc.reduce_lanes_to_f64(var.idx)
    }
    fn finalize_greeks(
        mut self,
        prefix: &MarketTapePrefix<TapeVar8>,
    ) -> Result<SimdMultiAssetGreeks, SimdAadMcError> {
        SimdTapeScope::with_active(|tape| self.acc.propagate_mark_to_start(tape));
        let adj: SimdAdjointResult = self.acc.into_result();
        let g = |v: TapeVar8| adj.reduce_lanes_to_f64(v.idx);
        SimdMultiAssetGreeks::from_raw(
            prefix.spots.iter().map(|&v| g(v)).collect(),
            prefix
                .vols
                .iter()
                .map(|r| r.iter().map(|&v| g(v)).collect())
                .collect(),
            prefix.rate_greeks(&g),
            prefix.divs.iter().map(|&v| g(v)).collect(),
            prefix.corr_lower.iter().map(|&v| g(v)).collect(),
        )
    }
    #[inline]
    fn zero_shock() -> F64x8 {
        F64x8::splat(0.0)
    }
    #[inline]
    fn shock_from_lanes(lanes: [f64; SIMD_AAD_MC_LANES]) -> F64x8 {
        F64x8::from_array(lanes)
    }
    #[inline]
    fn var_to_lanes(v: TapeVar8) -> [f64; SIMD_AAD_MC_LANES] {
        v.to_array()
    }
    fn next_chunk(
        stream: &mut SimdNormalChunkStream,
        buf: &mut [F64x8],
    ) -> Result<Option<usize>, SimdAadMcError> {
        stream.next_simd_chunk(buf)
    }
}

struct ScalarBackend {
    adjoints: Vec<f64>,
    mark: usize,
}

impl TapeBackend for ScalarBackend {
    type Var = TapeVar<f64>;
    const LANES: usize = 1;

    fn new_active() -> Self {
        Self {
            adjoints: Vec::new(),
            mark: 0,
        }
    }
    fn input_splat(&mut self, v: f64) -> TapeVar<f64> {
        TapeScope::with_active(|t| t.input(v))
    }
    fn set_mark(&mut self) -> usize {
        TapeScope::set_mark();
        let m = TapeScope::with_active(|t| t.mark());
        self.mark = m;
        self.adjoints.clear();
        self.adjoints.resize(m, 0.0);
        m
    }
    fn propagate_chunk(
        &mut self,
        out: TapeVar<f64>,
        _valid_lanes: usize,
        scale: f64,
        peak_ops: &mut usize,
    ) -> Result<(), SimdAadMcError> {
        TapeScope::with_active(|tape| {
            *peak_ops = (*peak_ops).max(tape.len());
            if out.idx != CONST_IDX {
                self.adjoints.resize(tape.len(), 0.0);
                self.adjoints[out.idx as usize] += scale;
                tape.propagate_to_mark(&mut self.adjoints);
                self.adjoints.truncate(self.mark);
            }
        });
        Ok(())
    }
    fn rewind_to_mark(&mut self) {
        TapeScope::rewind_to_mark();
    }
    fn seed_prefix_scalar(&mut self, var: TapeVar<f64>, weight: f64) -> Result<(), SimdAadMcError> {
        if weight != 0.0 && var.idx != CONST_IDX {
            self.adjoints[var.idx as usize] += weight;
        }
        Ok(())
    }
    fn read_prefix_scalar(&self, var: TapeVar<f64>) -> f64 {
        if var.idx == CONST_IDX {
            0.0
        } else {
            self.adjoints[var.idx as usize]
        }
    }
    fn finalize_greeks(
        mut self,
        prefix: &MarketTapePrefix<TapeVar<f64>>,
    ) -> Result<SimdMultiAssetGreeks, SimdAadMcError> {
        let tape_id = TapeScope::with_active(|tape| {
            tape.propagate_mark_to_start(&mut self.adjoints);
            tape.tape_id
        });
        let adj = AdjointResult {
            adjoints: self.adjoints,
            output: CONST_IDX,
            tape_id,
        };
        let g = |v: TapeVar<f64>| adj.gradient(v);
        SimdMultiAssetGreeks::from_raw(
            prefix.spots.iter().map(|&v| g(v)).collect(),
            prefix
                .vols
                .iter()
                .map(|r| r.iter().map(|&v| g(v)).collect())
                .collect(),
            prefix.rate_greeks(&g),
            prefix.divs.iter().map(|&v| g(v)).collect(),
            prefix.corr_lower.iter().map(|&v| g(v)).collect(),
        )
    }
    #[inline]
    fn zero_shock() -> f64 {
        0.0
    }
    #[inline]
    fn shock_from_lanes(lanes: [f64; SIMD_AAD_MC_LANES]) -> f64 {
        lanes[0]
    }
    #[inline]
    fn var_to_lanes(v: TapeVar<f64>) -> [f64; SIMD_AAD_MC_LANES] {
        [v.val(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    }
    fn next_chunk(
        stream: &mut SimdNormalChunkStream,
        buf: &mut [f64],
    ) -> Result<Option<usize>, SimdAadMcError> {
        Ok(stream.next_scalar_path(buf)?.then_some(1))
    }
}

// ---------------------------------------------------------------------------
// C^2 Quintic Hermite Smooth Steps, Dense SPD Cholesky & Market Prefix
// ---------------------------------------------------------------------------

// Evaluate the shorter tail directly. Differentiating the expanded
// quintic near one loses the same information as subtracting it from one.
#[inline]
fn hermite(x: f64, eps: f64, positive: bool) -> (f64, f64, f64) {
    if x <= if positive { 0. } else { -eps } {
        return (0., 1., 0.);
    }
    if x >= eps {
        return (1., 0., 0.);
    }
    let high = x > if positive { 0.5 * eps } else { 0. };
    let t = if positive {
        if high { (eps - x) / eps } else { x / eps }
    } else {
        0.5 * ((eps - x.abs()) / eps)
    };
    let u = 1. - t;
    let small = (t * t * t) * (t * (6. * t - 15.) + 10.);
    let slope = ((if positive { 30. } else { 15. }) / eps) * t * t * u * u;
    if high {
        (1. - small, small, slope)
    } else {
        (small, 1. - small, slope)
    }
}

#[inline]
fn smooth<T: AdNum>(x: T, eps: f64, positive: bool) -> (T, T) {
    let yes = x.local(|_, x| {
        let (p, _, d) = hermite(x, eps, positive);
        (p, d)
    });
    let no = x.local(|_, x| {
        let (_, q, d) = hermite(x, eps, positive);
        (q, -d)
    });
    (yes, no)
}

#[derive(Clone, Debug)]
struct DenseSpdCholesky {
    n: usize,
    l: Vec<f64>,
}

impl DenseSpdCholesky {
    fn factorize(mat: &[f64], n: usize) -> Result<Self, SimdAadMcError> {
        let mut max_diag = 0.0_f64;
        for r in 0..n {
            let d = mat[r * n + r];
            if !d.is_finite() || d <= 0.0 {
                return Err(SimdAadMcError::SingularRegression(format!(
                    "normal matrix diagonal at {r} is non-positive or non-finite ({d:.3e})"
                )));
            }
            if d > max_diag {
                max_diag = d;
            }
        }
        if max_diag <= 0.0 {
            return Err(SimdAadMcError::SingularRegression(
                "normal matrix diagonal is non-positive or non-finite".into(),
            ));
        }
        let pivot_tol = 256.0 * f64::EPSILON * max_diag;
        let mut l = vec![0.0; n * n];
        let mut u = vec![0.0; n];
        for i in 0..n {
            for j in 0..i {
                let mut sum = mat[i * n + j];
                for p in 0..j {
                    sum -= l[i * n + p] * l[j * n + p];
                }
                let entry = sum / l[j * n + j];
                if !entry.is_finite() {
                    return Err(SimdAadMcError::SingularRegression(format!(
                        "non-finite Cholesky factor entry at ({i}, {j})"
                    )));
                }
                l[i * n + j] = entry;
            }
            let mut diag = mat[i * n + i];
            for p in 0..i {
                let v = l[i * n + p];
                diag -= v * v;
            }
            if !diag.is_finite() || diag <= pivot_tol {
                return Err(SimdAadMcError::SingularRegression(format!(
                    "normal matrix not SPD at pivot {i} (diag = {diag:.3e}, tol = {pivot_tol:.3e})"
                )));
            }
            // Solve L_{0..i}^T u = l[i, 0..i] so v = (-u, 1) has Rayleigh quotient
            // v^T M v / ||v||_2^2 = diag / (1 + ||u||_2^2) >= lambda_min(M).
            let mut u_norm_sq = 0.0_f64;
            for r in (0..i).rev() {
                let mut sum = l[i * n + r];
                for c in (r + 1)..i {
                    sum -= l[c * n + r] * u[c];
                }
                let ur = sum / l[r * n + r];
                if !ur.is_finite() {
                    return Err(SimdAadMcError::SingularRegression(format!(
                        "ill-conditioned Cholesky factor at pivot {i}"
                    )));
                }
                u[r] = ur;
                u_norm_sq += ur * ur;
            }
            let rayleigh = diag / (1.0 + u_norm_sq);
            if !rayleigh.is_finite() || rayleigh <= pivot_tol {
                return Err(SimdAadMcError::SingularRegression(format!(
                    "normal matrix numerically rank-deficient at pivot {i} (diag = {diag:.3e}, rayleigh = {rayleigh:.3e}, tol = {pivot_tol:.3e})"
                )));
            }
            l[i * n + i] = diag.sqrt();
        }
        Ok(Self { n, l })
    }

    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = rhs[i];
            for j in 0..i {
                sum -= self.l[i * n + j] * y[j];
            }
            y[i] = sum / self.l[i * n + i];
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum -= self.l[j * n + i] * x[j];
            }
            x[i] = sum / self.l[i * n + i];
        }
        x
    }
}

struct MarketTapePrefix<T: AdNum> {
    spots: Vec<T>,
    vols: Vec<Vec<T>>,
    divs: Vec<T>,
    rates: Vec<T>,
    dts: Vec<f64>,
    corr_lower: Vec<T>,
    chol_l: Vec<Vec<T>>,
    drifts: Vec<Vec<T>>,
    vol_sqrt_dts: Vec<Vec<T>>,
    step_dfs: Vec<T>,
    cum_dfs: Vec<T>,
}

impl<T: AdNum> MarketTapePrefix<T> {
    fn build(
        market: &SimdMultiAssetMarket,
        val: &ValidatedMarket,
        mut input: impl FnMut(f64) -> T,
    ) -> Self {
        let (d, m) = (val.d, val.m);
        let spots: Vec<T> = market.spots.iter().map(|&s| input(s)).collect();
        let vols: Vec<Vec<T>> = market
            .vols
            .iter()
            .map(|r| r.iter().map(|&v| input(v)).collect())
            .collect();
        let divs: Vec<T> = market.divs.iter().map(|&q| input(q)).collect();
        let rates: Vec<T> = market.rates.iter().map(|&r| input(r)).collect();

        let mut corr_lower = Vec::with_capacity(d * d.saturating_sub(1) / 2);
        for (i, row) in market.correlation.iter().enumerate().take(d).skip(1) {
            for &rij in row.iter().take(i) {
                corr_lower.push(input(rij));
            }
        }

        // Differentiable lower-triangular Cholesky L L^T = Sigma recorded once in prefix.
        let mut chol_l = vec![vec![T::zero(); d]; d];
        let mut pair_idx = 0usize;
        for i in 0..d {
            for j in 0..i {
                let mut sum = corr_lower[pair_idx];
                pair_idx += 1;
                for p in 0..j {
                    sum -= chol_l[i][p] * chol_l[j][p];
                }
                chol_l[i][j] = if j == 0 { sum } else { sum / chol_l[j][j] };
            }
            if i == 0 {
                chol_l[0][0] = T::one();
            } else {
                let mut diag = T::one();
                for &lip in chol_l[i].iter().take(i) {
                    diag -= lip * lip;
                }
                chol_l[i][i] = diag.sqrt();
            }
        }

        let mut drifts = Vec::with_capacity(m);
        let mut vol_sqrt_dts = Vec::with_capacity(m);
        let mut step_dfs = Vec::with_capacity(m);
        let mut cum_dfs = Vec::with_capacity(m);
        let mut running_df = T::one();
        for k in 0..m {
            let (dt, sdt) = (val.dts[k], val.sqrt_dts[k]);
            let sdf = (-rates[k].mul_f64(dt)).exp();
            running_df = if k == 0 { sdf } else { running_df * sdf };
            step_dfs.push(sdf);
            cum_dfs.push(running_df);
            let mut row_d = Vec::with_capacity(d);
            let mut row_v = Vec::with_capacity(d);
            for i in 0..d {
                let sig = vols[k][i];
                row_d.push((rates[k] - divs[i] - (sig * sig).mul_f64(0.5)).mul_f64(dt));
                row_v.push(sig.mul_f64(sdt));
            }
            drifts.push(row_d);
            vol_sqrt_dts.push(row_v);
        }

        Self {
            spots,
            vols,
            divs,
            rates,
            dts: val.dts.clone(),
            corr_lower,
            chol_l,
            drifts,
            vol_sqrt_dts,
            step_dfs,
            cum_dfs,
        }
    }

    fn rate_greeks(&self, gradient: &impl Fn(T) -> f64) -> Vec<f64> {
        self.rates
            .iter()
            .enumerate()
            .map(|(k, &rate)| {
                let rho = gradient(rate);
                let dt = self.dts[k];
                let drifts = &self.drifts[k];
                if rho.is_finite()
                    && !drifts
                        .iter()
                        .any(|&x| rho.abs() < 1e-8 * gradient(x).abs() * dt)
                {
                    return rho;
                }
                // Restore the common rate sensitivity from the drift and
                // discount adjoints before signed asset legs cancel.
                let dt = ql_ad::ScaledJetCoeff::from_f64(dt);
                let mut terms: Vec<_> = drifts.iter().map(|&x| (dt, [gradient(x)])).collect();
                let df = self.step_dfs[k];
                terms.push((dt * df.lane(0), [-gradient(df)]));
                ql_ad::sum_products(&terms)
            })
            .collect()
    }

    #[inline]
    fn advance_step(&self, step_k: usize, z_step: &[T::Shock], curr_s: &mut [T]) {
        for i in 0..self.spots.len() {
            let mut dz = self.chol_l[i][0].mul_shock(z_step[0]);
            for col in 1..=i {
                dz += self.chol_l[i][col].mul_shock(z_step[col]);
            }
            let log_step = self.drifts[step_k][i] + self.vol_sqrt_dts[step_k][i] * dz;
            curr_s[i] = curr_s[i].apply_return(log_step);
        }
    }
}

/// Primal 8-lane `F64x8` simulation of correlated multi-asset GBM paths (zero tape cost).
fn simulate_paths_primal_simd(
    market: &SimdMultiAssetMarket,
    val: &ValidatedMarket,
    gen_cfg: SimdPathGenerator,
    n_paths: usize,
) -> Result<Vec<f64>, SimdAadMcError> {
    let (d, m) = (val.d, val.m);
    let len = checked_path_len(n_paths, m, d)?;
    let mut stream = SimdNormalChunkStream::try_new(gen_cfg, d, &market.times, n_paths, 0)?;
    let mut z_chunk = vec![F64x8::splat(0.0); m * d];
    let mut states = vec![0.0_f64; len];
    let mut curr_s = vec![F64x8::splat(0.0); d];
    let mut base_path = 0usize;

    while let Some(valid) = stream.next_simd_chunk(&mut z_chunk)? {
        for i in 0..d {
            curr_s[i] = F64x8::splat(market.spots[i]);
        }
        for k in 0..m {
            let z_step = &z_chunk[k * d..(k + 1) * d];
            for i in 0..d {
                let mut dz = F64x8::splat(val.chol_l[i][0]) * z_step[0];
                for col in 1..=i {
                    dz += F64x8::splat(val.chol_l[i][col]) * z_step[col];
                }
                let log_step =
                    F64x8::splat(val.drifts[k][i]) + F64x8::splat(val.vol_sqrt_dts[k][i]) * dz;
                let growth = <F64x8 as SimdReal>::exp(log_step);
                if growth.is_normal().all() {
                    curr_s[i] *= growth;
                } else {
                    let quarter = <F64x8 as SimdReal>::exp(log_step * F64x8::splat(0.25));
                    curr_s[i] = curr_s[i] * quarter * quarter * quarter * quarter;
                }
                let arr = curr_s[i].to_array();
                for (lane, &s_val) in arr.iter().enumerate().take(valid) {
                    states[((base_path + lane) * m + k) * d + i] = s_val;
                }
            }
        }
        base_path += valid;
    }
    Ok(states)
}

/// Evaluate cross-asset Chebyshev or Laguerre polynomial basis (plus optional extra feature).
#[allow(clippy::too_many_arguments)]
fn eval_poly_basis_ad<T: AdNum>(
    basis_kind: SimdLsmcBasisKind,
    basis_degree: usize,
    multi_indices: &[Vec<usize>],
    asset_scales: &[f64],
    spots: &[T],
    extra_feature: Option<T>,
    out: &mut [T],
) {
    let (d, p) = (spots.len(), basis_degree);
    let stride = p + 1;
    let mut uni = vec![T::one(); d * stride];
    for i in 0..d {
        let x = spots[i].mul_f64(asset_scales[i]);
        let row = &mut uni[i * stride..(i + 1) * stride];
        if p >= 1 {
            match basis_kind {
                SimdLsmcBasisKind::Chebyshev => {
                    let z = x.sub_f64(1.0);
                    row[1] = z;
                    for deg in 2..=p {
                        row[deg] = (z * row[deg - 1]).mul_f64(2.0) - row[deg - 2];
                    }
                }
                SimdLsmcBasisKind::Laguerre => {
                    let damp = x.mul_f64(-0.5).exp();
                    let mut l0 = T::one();
                    let mut l1 = T::one() - x;
                    row[1] = damp * l1;
                    for (deg, slot) in row.iter_mut().enumerate().take(p + 1).skip(2) {
                        let kf = deg as f64;
                        let l2 = ((T::from_f64(2.0 * kf - 1.0) - x) * l1 - l0.mul_f64(kf - 1.0))
                            .mul_f64(1.0 / kf);
                        *slot = damp * l2;
                        l0 = l1;
                        l1 = l2;
                    }
                }
            }
        }
    }
    for (b_idx, tuple) in multi_indices.iter().enumerate() {
        let mut prod = T::one();
        let mut started = false;
        for (coord, &deg) in tuple.iter().enumerate() {
            if deg > 0 {
                let f = uni[coord * stride + deg];
                prod = if started { prod * f } else { f };
                started = true;
            }
        }
        out[b_idx] = prod;
    }
    if let Some(feat) = extra_feature {
        out[multi_indices.len()] = feat;
    }
}

#[inline]
fn dot_ad_f64<T: AdNum>(xs: &[T], ws: &[f64]) -> T {
    let mut acc = xs[0].mul_f64(ws[0]);
    for (&x, &w) in xs[1..].iter().zip(&ws[1..]) {
        acc += x.mul_f64(w);
    }
    acc
}

#[inline]
fn dot_ad_var<T: AdNum>(xs: &[T], ws: &[T]) -> T {
    let mut acc = xs[0] * ws[0];
    for (&x, &w) in xs[1..].iter().zip(&ws[1..]) {
        acc += x * w;
    }
    acc
}

// On a nearly cancelled lane, repair the signed value before the exercise
// comparison. The linear map on the tape already has the correct partials.
fn weighted_value<T: AdNum>(xs: &[T], weight: impl Fn(usize) -> f64) -> T {
    let mut total = xs[0].mul_f64(weight(0));
    let mut signed = weight(0) < 0.;
    for (i, &x) in xs.iter().enumerate().skip(1) {
        let w = weight(i);
        total += x.mul_f64(w);
        signed |= w < 0.;
    }
    if !signed {
        return total;
    }
    total.local(|lane, value| {
        if value.is_finite()
            && !xs
                .iter()
                .enumerate()
                .any(|(i, x)| value.abs() < 1e-8 * (x.lane(lane) * weight(i)).abs())
        {
            return (value, 1.);
        }
        let terms: Vec<_> = xs
            .iter()
            .enumerate()
            .map(|(i, x)| (ql_ad::ScaledJetCoeff::from_f64(weight(i)), [x.lane(lane)]))
            .collect();
        (ql_ad::sum_products(&terms), 1.)
    })
}

// ---------------------------------------------------------------------------
// Engine 1: Multi-Asset Basket Bermudan/American LSMC
// ---------------------------------------------------------------------------

/// Multi-asset basket option payoff style for Engine 1.
#[derive(Clone, Debug, PartialEq)]
pub enum SimdBasketPayoff {
    /// Weighted arithmetic basket call: $(\sum_{i=0}^{d-1} w_i S_i - K)^+$.
    WeightedCall { weights: Vec<f64>, strike: f64 },
    /// Weighted arithmetic basket put: $(K - \sum_{i=0}^{d-1} w_i S_i)^+$.
    WeightedPut { weights: Vec<f64>, strike: f64 },
    /// Worst-of (MinOf) call: $(\min_i S_i - K)^+$.
    WorstOfCall { strike: f64 },
    /// Worst-of (MinOf) put: $(K - \min_i S_i)^+$.
    WorstOfPut { strike: f64 },
    /// Best-of (MaxOf) call: $(\max_i S_i - K)^+$.
    BestOfCall { strike: f64 },
    /// Best-of (MaxOf) put: $(K - \max_i S_i)^+$.
    BestOfPut { strike: f64 },
    /// Multi-asset spread call ($d \ge 2$): empty `weights` defaults to
    /// $S_0 - \frac{1}{d-1}\sum_{i=1}^{d-1} S_i$ (exact $S_0 - S_1$ for $d = 2$).
    SpreadCall { weights: Vec<f64>, strike: f64 },
    /// Multi-asset spread put ($d \ge 2$): $(K - \text{spread})^+$.
    SpreadPut { weights: Vec<f64>, strike: f64 },
    /// Geometric weighted basket call: $(\prod_{i=0}^{d-1} S_i^{w_i} - K)^+$.
    GeometricCall { weights: Vec<f64>, strike: f64 },
    /// Geometric weighted basket put: $(K - \prod_{i=0}^{d-1} S_i^{w_i})^+$.
    GeometricPut { weights: Vec<f64>, strike: f64 },
}

impl SimdBasketPayoff {
    /// Canonical spread call $(S_0 - \frac{1}{d-1}\sum_{i=1}^{d-1} S_i - K)^+$.
    pub fn spread_call(strike: f64) -> Self {
        Self::SpreadCall {
            weights: Vec::new(),
            strike,
        }
    }

    /// Canonical spread put $(K - (S_0 - \frac{1}{d-1}\sum_{i=1}^{d-1} S_i))^+$.
    pub fn spread_put(strike: f64) -> Self {
        Self::SpreadPut {
            weights: Vec::new(),
            strike,
        }
    }

    fn strike(&self) -> f64 {
        match self {
            Self::WeightedCall { strike, .. }
            | Self::WeightedPut { strike, .. }
            | Self::WorstOfCall { strike }
            | Self::WorstOfPut { strike }
            | Self::BestOfCall { strike }
            | Self::BestOfPut { strike }
            | Self::SpreadCall { strike, .. }
            | Self::SpreadPut { strike, .. }
            | Self::GeometricCall { strike, .. }
            | Self::GeometricPut { strike, .. } => *strike,
        }
    }

    fn validate(&self, d: usize) -> Result<(), SimdAadMcError> {
        if !self.strike().is_finite() {
            return Err(SimdAadMcError::InvalidInput(
                "basket strike must be finite".into(),
            ));
        }
        match self {
            Self::WeightedCall { weights, .. }
            | Self::WeightedPut { weights, .. }
            | Self::GeometricCall { weights, .. }
            | Self::GeometricPut { weights, .. } => {
                check_dimension(d, weights.len(), "basket payoff weights")?;
                if weights.iter().any(|w| !w.is_finite()) {
                    return Err(SimdAadMcError::InvalidInput(
                        "basket weights must be finite".into(),
                    ));
                }
            }
            Self::SpreadCall { weights, .. } | Self::SpreadPut { weights, .. } => {
                if d < 2 {
                    return Err(SimdAadMcError::InvalidInput(
                        "spread basket requires at least 2 assets".into(),
                    ));
                }
                if !weights.is_empty() {
                    check_dimension(d, weights.len(), "spread payoff weights")?;
                    if weights.iter().any(|w| !w.is_finite()) {
                        return Err(SimdAadMcError::InvalidInput(
                            "spread weights must be finite".into(),
                        ));
                    }
                }
            }
            Self::WorstOfCall { .. }
            | Self::WorstOfPut { .. }
            | Self::BestOfCall { .. }
            | Self::BestOfPut { .. } => {}
        }
        Ok(())
    }
}

#[inline]
fn eval_basket_payoff_ad<T: AdNum>(payoff: &SimdBasketPayoff, spots: &[T]) -> T {
    let lin = |w: &[f64]| weighted_value(spots, |i| w[i]);
    let spr = |w: &[f64]| {
        if !w.is_empty() {
            lin(w)
        } else {
            let inv = -1.0 / ((spots.len() - 1) as f64);
            weighted_value(spots, |i| if i == 0 { 1. } else { inv })
        }
    };
    let geom = |w: &[f64]| {
        let mut log_acc = T::zero();
        let mut started = false;
        for (&s, &wi) in spots.iter().zip(w.iter()) {
            if wi != 0.0 {
                let term = s.ln().mul_f64(wi);
                log_acc = if started { log_acc + term } else { term };
                started = true;
            }
        }
        if started { log_acc.exp() } else { T::one() }
    };
    let (agg, strike, is_call) = match payoff {
        SimdBasketPayoff::WeightedCall { weights, strike } => (lin(weights), *strike, true),
        SimdBasketPayoff::WeightedPut { weights, strike } => (lin(weights), *strike, false),
        SimdBasketPayoff::WorstOfCall { strike } => {
            let mut m = spots[0];
            for &s in &spots[1..] {
                m = m.min_val(s);
            }
            (m, *strike, true)
        }
        SimdBasketPayoff::WorstOfPut { strike } => {
            let mut m = spots[0];
            for &s in &spots[1..] {
                m = m.min_val(s);
            }
            (m, *strike, false)
        }
        SimdBasketPayoff::BestOfCall { strike } => {
            let mut m = spots[0];
            for &s in &spots[1..] {
                m = m.max_val(s);
            }
            (m, *strike, true)
        }
        SimdBasketPayoff::BestOfPut { strike } => {
            let mut m = spots[0];
            for &s in &spots[1..] {
                m = m.max_val(s);
            }
            (m, *strike, false)
        }
        SimdBasketPayoff::SpreadCall { weights, strike } => (spr(weights), *strike, true),
        SimdBasketPayoff::SpreadPut { weights, strike } => (spr(weights), *strike, false),
        SimdBasketPayoff::GeometricCall { weights, strike } => (geom(weights), *strike, true),
        SimdBasketPayoff::GeometricPut { weights, strike } => (geom(weights), *strike, false),
    };
    let raw = if is_call {
        agg.sub_f64(strike)
    } else {
        T::from_f64(strike) - agg
    };
    raw.max_val(T::zero())
}

/// Cross-asset orthogonal polynomial basis family for Stage-1 LSMC ridge regressions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLsmcBasisKind {
    /// First-kind Chebyshev polynomials $T_n(x - 1)$ centered at $x = 1$.
    Chebyshev,
    /// Weighted Laguerre polynomials $e^{-x/2} L_n(x)$ for $n \ge 1$ ($1$ for $n = 0$).
    Laguerre,
}

/// Differentiation mode for Stage-2 Longstaff–Schwartz reverse AAD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsmcAdMode {
    /// Freeze Stage-1 continuation regression coefficients $\hat\beta_k$ and differentiate
    /// Stage-2 evaluation paths through branchless stopping (Danskin / Envelope theorem).
    FrozenPolicyDanskin,
    /// Smoothly blend exercise with $C^2$ Hermite width $\varepsilon > 0$, accumulate exact
    /// cotangents $\bar\beta_k = \partial V / \partial \hat\beta_k$, solve symmetric adjoint
    /// systems $(A_k^\top A_k + \lambda I) w_k = \bar\beta_k$, and pull back through Stage-1
    /// training paths ($A_k$, $Y_k$, $D_{k+1}$) in 8-path SIMD chunks.
    FullRegressionVjp,
}

/// Specification for Engine 1: Multi-Asset Basket Bermudan/American LSMC with 8-lane SIMD AAD.
#[derive(Clone, Debug, PartialEq)]
pub struct SimdBasketBermudanSpec {
    /// Multi-asset basket payoff specification.
    pub payoff: SimdBasketPayoff,
    /// Stage-1 training paths for fitting continuation regressions.
    pub n_training_paths: usize,
    /// Stage-2 independent out-of-sample evaluation paths.
    pub n_eval_paths: usize,
    /// Cross-asset polynomial basis family (`Chebyshev` or `Laguerre`).
    pub basis_kind: SimdLsmcBasisKind,
    /// Total polynomial degree $p$ across assets.
    pub basis_degree: usize,
    /// Append scaled intrinsic payoff $g(S_k) \cdot \text{state\_scale}$ as an extra basis function.
    pub include_payoff_basis: bool,
    /// Ridge regularization parameter $\lambda \ge 0$ in $(A_k^\top A_k + \lambda I)\hat\beta_k = A_k^\top Y_k$.
    pub ridge_lambda: f64,
    /// Weight Stage-1 regression rows by ITM indicator (crisp in `FrozenPolicyDanskin`,
    /// smooth $H^+_\varepsilon(g)$ in `FullRegressionVjp`).
    pub use_itm_weighting: bool,
    /// Exercise smoothing half-width $\varepsilon$: `0.0` uses crisp branchless stopping in
    /// `FrozenPolicyDanskin`; strictly `> 0.0` is required in `FullRegressionVjp`.
    pub exercise_smoothing_eps: f64,
    /// Stage-2 reverse-mode differentiation policy.
    pub ad_mode: LsmcAdMode,
    /// Deterministic RNG / QMC generator packed into 8-lane chunks.
    pub generator: SimdPathGenerator,
    /// Optional fixed contract reference scale $K_{\text{ref}} > 0$ for basis normalization.
    /// Defaults to `|strike|` for nonzero strikes and `100.0` otherwise (never reads live `market.spots`).
    pub basis_scale: Option<f64>,
}

impl SimdBasketBermudanSpec {
    fn validate(&self, d: usize) -> Result<f64, SimdAadMcError> {
        self.payoff.validate(d)?;
        check_basis_size(
            d,
            self.basis_degree,
            usize::from(self.include_payoff_basis),
            MAX_LSMC_BASIS_LEN,
        )?;
        if self.n_training_paths == 0 || self.n_eval_paths == 0 {
            return Err(SimdAadMcError::InvalidInput(
                "n_training_paths and n_eval_paths must be >= 1".into(),
            ));
        }
        let (driver, _) = self.generator.driver();
        driver.checked_qmc_skip(self.n_training_paths, self.n_eval_paths)?;
        if !self.ridge_lambda.is_finite() || self.ridge_lambda < 0.0 {
            return Err(SimdAadMcError::InvalidInput(
                "ridge_lambda must be finite and non-negative".into(),
            ));
        }
        if !self.exercise_smoothing_eps.is_finite() || self.exercise_smoothing_eps < 0.0 {
            return Err(SimdAadMcError::InvalidInput(
                "exercise_smoothing_eps must be finite and non-negative".into(),
            ));
        }
        if self.exercise_smoothing_eps > 0.0
            && (self.exercise_smoothing_eps < MIN_SMOOTHING_EPS
                || !(30.0 / self.exercise_smoothing_eps).is_finite())
        {
            return Err(SimdAadMcError::InvalidInput(format!(
                "positive exercise_smoothing_eps must be >= {MIN_SMOOTHING_EPS:.0e}"
            )));
        }
        if self.ad_mode == LsmcAdMode::FullRegressionVjp && self.exercise_smoothing_eps <= 0.0 {
            return Err(SimdAadMcError::InvalidInput(
                "FullRegressionVjp requires strictly positive exercise_smoothing_eps > 0".into(),
            ));
        }
        let denom = match self.basis_scale {
            Some(s) if s.is_finite() && s > 0.0 => s,
            Some(_) => {
                return Err(SimdAadMcError::InvalidInput(
                    "basis_scale must be finite and strictly positive".into(),
                ));
            }
            None => {
                let k = self.payoff.strike().abs();
                if k > 0. { k } else { 100.0 }
            }
        };
        Ok(denom.recip().min(f64::MAX))
    }
}

/// Fitted Stage-1 LSMC continuation regression policy.
#[derive(Clone, Debug, PartialEq)]
pub struct SimdLsmcPolicy {
    pub n_assets: usize,
    pub n_steps: usize,
    pub basis_kind: SimdLsmcBasisKind,
    pub basis_degree: usize,
    pub include_payoff_basis: bool,
    pub state_scale: f64,
    pub multi_indices: Vec<Vec<usize>>,
    /// Per-exercise-date continuation coefficients $\hat\beta_k$ for $k = 0 \dots M-2$.
    pub coeffs: Vec<Vec<f64>>,
}

impl SimdLsmcPolicy {
    /// Number of regression basis functions $B$ per exercise date.
    pub fn basis_len(&self) -> usize {
        self.multi_indices.len() + usize::from(self.include_payoff_basis)
    }

    fn validate(&self, d: usize, m: usize) -> Result<(), SimdAadMcError> {
        check_dimension(d, self.n_assets, "frozen policy n_assets")?;
        check_dimension(m, self.n_steps, "frozen policy n_steps")?;
        check_basis_size(
            d,
            self.basis_degree,
            usize::from(self.include_payoff_basis),
            MAX_LSMC_BASIS_LEN,
        )?;
        validate_frozen_basis(d, self.basis_degree, self.state_scale, &self.multi_indices)?;
        let n_basis = self.basis_len();
        if n_basis == 0 || n_basis > MAX_LSMC_BASIS_LEN {
            return Err(SimdAadMcError::InvalidInput(
                "frozen policy basis_len must be in 1..=MAX_LSMC_BASIS_LEN".into(),
            ));
        }
        let n_reg = m.saturating_sub(1);
        check_dimension(n_reg, self.coeffs.len(), "frozen policy coeffs")?;
        for row in &self.coeffs {
            validate_coefficients(row, n_basis)?;
        }
        Ok(())
    }
}

/// Result of Engine 1 (`try_price_simd_aad_basket_bermudan`).
#[derive(Clone, Debug, PartialEq)]
pub struct SimdBasketBermudanResult {
    /// Out-of-sample Bermudan/American basket NPV.
    pub price: f64,
    /// Monte Carlo standard error (antithetic-pair aware).
    pub std_error: f64,
    /// Expected probability of exercising strictly before maturity (dates $0 \dots M-2$).
    pub early_exercise_probability: f64,
    /// Complete AAD market Greeks (Deltas, bucketed Vegas, Rhos, dividend sensitivities, Cholesky Cegas).
    pub greeks: SimdMultiAssetGreeks,
    /// Fitted Stage-1 continuation regression policy.
    pub policy: SimdLsmcPolicy,
    /// SIMD tape and chunking diagnostics.
    pub diagnostics: SimdAadTapeDiagnostics,
}

struct Stage1BasketStepData {
    chol: DenseSpdCholesky,
    g: Vec<f64>,
    m_weight: Vec<f64>,
    dm_dg: Vec<f64>,
    y_disc: Vec<f64>,
    y_next: Vec<f64>,
    c_hat: Vec<f64>,
    u_ex: Vec<(f64, f64)>,
    du_dg: Vec<f64>,
    du_dc: Vec<f64>,
}

struct Stage1BasketFit {
    policy: SimdLsmcPolicy,
    step_data: Vec<Stage1BasketStepData>,
    train_states: Vec<f64>,
}

fn fit_stage1_basket_lsmc(
    market: &SimdMultiAssetMarket,
    val: &ValidatedMarket,
    spec: &SimdBasketBermudanSpec,
    state_scale: f64,
) -> Result<Stage1BasketFit, SimdAadMcError> {
    let (d, m) = (val.d, val.m);
    let n_train = spec.n_training_paths;
    let multi_indices = enumerate_multi_indices(d, spec.basis_degree);
    let n_basis = multi_indices.len() + usize::from(spec.include_payoff_basis);
    let n_reg = m.saturating_sub(1);
    let scales = vec![state_scale; d];

    let mut policy = SimdLsmcPolicy {
        n_assets: d,
        n_steps: m,
        basis_kind: spec.basis_kind,
        basis_degree: spec.basis_degree,
        include_payoff_basis: spec.include_payoff_basis,
        state_scale,
        multi_indices,
        coeffs: vec![vec![0.0; n_basis]; n_reg],
    };
    if n_reg == 0 {
        return Ok(Stage1BasketFit {
            policy,
            step_data: Vec::new(),
            train_states: Vec::new(),
        });
    }

    let states = simulate_paths_primal_simd(market, val, spec.generator, n_train)?;
    let smooth_stage1 =
        spec.ad_mode == LsmcAdMode::FullRegressionVjp || spec.exercise_smoothing_eps > 0.0;
    let eps = spec.exercise_smoothing_eps;
    let keep_vjp = spec.ad_mode == LsmcAdMode::FullRegressionVjp;

    let mut y_curr: Vec<f64> = (0..n_train)
        .map(|p| {
            let s = &states[(p * m + (m - 1)) * d..(p * m + m) * d];
            eval_basket_payoff_ad(&spec.payoff, s)
        })
        .collect();

    let mut step_data_rev = Vec::with_capacity(if keep_vjp { n_reg } else { 0 });
    let mut phi = vec![0.0_f64; n_basis];
    let mut g_step = vec![0.0_f64; n_train];
    let mut m_weight = vec![1.0_f64; n_train];
    let mut dm_dg = vec![0.0_f64; n_train];
    let mut y_disc = vec![0.0_f64; n_train];
    let mut y_next_copy = vec![0.0_f64; if keep_vjp { n_train } else { 0 }];
    let mut ata = vec![0.0_f64; n_basis * n_basis];
    let mut aty = vec![0.0_f64; n_basis];

    for k in (0..n_reg).rev() {
        let step_df = val.step_dfs[k + 1];
        ata.fill(0.0);
        aty.fill(0.0);
        let mut active_rows = 0usize;

        for p in 0..n_train {
            if keep_vjp {
                y_next_copy[p] = y_curr[p];
            }
            let yk = step_df * y_curr[p];
            y_disc[p] = yk;
            let s = &states[(p * m + k) * d..(p * m + k + 1) * d];
            let g = eval_basket_payoff_ad(&spec.payoff, s);
            g_step[p] = g;
            let (mw, dmw) = if spec.use_itm_weighting {
                if smooth_stage1 {
                    let (p, _, d) = hermite(g, eps, true);
                    (p, d)
                } else {
                    (if g > 0.0 { 1.0 } else { 0.0 }, 0.0)
                }
            } else {
                (1.0, 0.0)
            };
            m_weight[p] = mw;
            dm_dg[p] = dmw;

            let w2 = mw * mw;
            if w2 > 0.0 {
                active_rows += 1;
                let extra = policy.include_payoff_basis.then_some(g * state_scale);
                eval_poly_basis_ad(
                    policy.basis_kind,
                    policy.basis_degree,
                    &policy.multi_indices,
                    &scales,
                    s,
                    extra,
                    &mut phi,
                );
                for a in 0..n_basis {
                    let pa = w2 * phi[a];
                    aty[a] += pa * yk;
                    for b in 0..=a {
                        ata[a * n_basis + b] += pa * phi[b];
                    }
                }
            }
        }
        if spec.ridge_lambda == 0.0 && active_rows < n_basis {
            return Err(SimdAadMcError::SingularRegression(format!(
                "underdetermined unregularized regression at step {k}: {active_rows} active rows < {n_basis} basis functions"
            )));
        }
        for a in 0..n_basis {
            ata[a * n_basis + a] += spec.ridge_lambda;
            for b in 0..a {
                ata[b * n_basis + a] = ata[a * n_basis + b];
            }
        }

        let chol = DenseSpdCholesky::factorize(&ata, n_basis)?;
        let beta = chol.solve(&aty);
        if beta.iter().any(|x| !x.is_finite()) {
            return Err(SimdAadMcError::SingularRegression(format!(
                "non-finite regression coefficients at exercise step {k}"
            )));
        }

        let mut c_hat = vec![0.0_f64; if keep_vjp { n_train } else { 0 }];
        let mut u_ex = vec![(0., 0.); if keep_vjp { n_train } else { 0 }];
        let mut du_dg = vec![0.0_f64; if keep_vjp { n_train } else { 0 }];
        let mut du_dc = vec![0.0_f64; if keep_vjp { n_train } else { 0 }];

        for p in 0..n_train {
            let s = &states[(p * m + k) * d..(p * m + k + 1) * d];
            let g = g_step[p];
            let extra = policy.include_payoff_basis.then_some(g * state_scale);
            eval_poly_basis_ad(
                policy.basis_kind,
                policy.basis_degree,
                &policy.multi_indices,
                &scales,
                s,
                extra,
                &mut phi,
            );
            let cont: f64 = beta.iter().zip(&phi).map(|(b, f)| b * f).sum();
            if smooth_stage1 {
                let (h1, q1, dh1) = hermite(g - cont, eps, false);
                let (h2, q2, dh2) = hermite(g, eps, true);
                let u = h1 * h2;
                let q = q1 + h1 * q2;
                y_curr[p] = u * g + q * y_disc[p];
                if keep_vjp {
                    c_hat[p] = cont;
                    u_ex[p] = (u, q);
                    du_dg[p] = dh1 * h2 + h1 * dh2;
                    du_dc[p] = -dh1 * h2;
                }
            } else {
                y_curr[p] = if g > 0.0 && g >= cont { g } else { y_disc[p] };
            }
        }

        policy.coeffs[k] = beta;
        if keep_vjp {
            step_data_rev.push(Stage1BasketStepData {
                chol,
                g: g_step.clone(),
                m_weight: m_weight.clone(),
                dm_dg: dm_dg.clone(),
                y_disc: y_disc.clone(),
                y_next: y_next_copy.clone(),
                c_hat,
                u_ex,
                du_dg,
                du_dc,
            });
        }
    }

    step_data_rev.reverse();
    Ok(Stage1BasketFit {
        policy,
        step_data: step_data_rev,
        train_states: if keep_vjp { states } else { Vec::new() },
    })
}

struct BasketStage1Adjoints {
    w_vecs: Vec<Vec<f64>>,
    bar_g: Vec<f64>,
    coeff_w: Vec<f64>,
    coeff_beta: Vec<f64>,
    bar_step_df: Vec<f64>,
}

fn compute_basket_stage1_adjoints(
    val: &ValidatedMarket,
    spec: &SimdBasketBermudanSpec,
    fit: &Stage1BasketFit,
    bar_beta_stage2: &[Vec<f64>],
) -> BasketStage1Adjoints {
    let (d, m) = (val.d, val.m);
    let n_train = spec.n_training_paths;
    let n_reg = m.saturating_sub(1);
    let n_basis = fit.policy.basis_len();
    let scales = vec![fit.policy.state_scale; d];

    let mut w_vecs = Vec::with_capacity(n_reg);
    let mut bar_g = vec![0.0_f64; n_train * m];
    let mut coeff_w = vec![0.0_f64; n_train * n_reg];
    let mut coeff_beta = vec![0.0_f64; n_train * n_reg];
    let mut bar_step_df = vec![0.0_f64; m];

    let mut bar_y_curr = vec![0.0_f64; n_train];
    let mut bar_c_step = vec![0.0_f64; n_train];
    let mut bar_y_from_update = vec![0.0_f64; n_train];
    let mut phi = vec![0.0_f64; n_basis];

    // Forward Stage 1 ran backward (M-2..=0); reverse Stage 1 runs forward (0..M-1).
    for k in 0..n_reg {
        let sd = &fit.step_data[k];
        let mut bar_beta_tot = bar_beta_stage2[k].clone();

        for p in 0..n_train {
            let by = bar_y_curr[p];
            if by != 0.0 {
                let bu = by * (sd.g[p] - sd.y_disc[p]);
                bar_g[p * m + k] = by * sd.u_ex[p].0 + bu * sd.du_dg[p];
                let bc = bu * sd.du_dc[p];
                bar_c_step[p] = bc;
                bar_y_from_update[p] = by * sd.u_ex[p].1;
                if bc != 0.0 {
                    let s = &fit.train_states[(p * m + k) * d..(p * m + k + 1) * d];
                    let extra = fit
                        .policy
                        .include_payoff_basis
                        .then_some(sd.g[p] * fit.policy.state_scale);
                    eval_poly_basis_ad(
                        fit.policy.basis_kind,
                        fit.policy.basis_degree,
                        &fit.policy.multi_indices,
                        &scales,
                        s,
                        extra,
                        &mut phi,
                    );
                    for a in 0..n_basis {
                        bar_beta_tot[a] += bc * phi[a];
                    }
                }
            } else {
                bar_g[p * m + k] = 0.0;
                bar_c_step[p] = 0.0;
                bar_y_from_update[p] = 0.0;
            }
        }

        let wk = sd.chol.solve(&bar_beta_tot);
        let step_df = val.step_dfs[k + 1];
        let mut d_df_acc = 0.0_f64;

        for p in 0..n_train {
            let s = &fit.train_states[(p * m + k) * d..(p * m + k + 1) * d];
            let extra = fit
                .policy
                .include_payoff_basis
                .then_some(sd.g[p] * fit.policy.state_scale);
            eval_poly_basis_ad(
                fit.policy.basis_kind,
                fit.policy.basis_degree,
                &fit.policy.multi_indices,
                &scales,
                s,
                extra,
                &mut phi,
            );
            let qp: f64 = wk.iter().zip(&phi).map(|(w, f)| w * f).sum();
            let ep = sd.y_disc[p] - sd.c_hat[p];
            let mw = sd.m_weight[p];
            let m2 = mw * mw;

            if spec.use_itm_weighting {
                bar_g[p * m + k] += (2.0 * mw * qp * ep) * sd.dm_dg[p];
            }
            coeff_w[p * n_reg + k] = m2 * ep;
            coeff_beta[p * n_reg + k] = bar_c_step[p] - m2 * qp;

            let bar_y_disc = bar_y_from_update[p] + m2 * qp;
            d_df_acc += bar_y_disc * sd.y_next[p];
            bar_y_curr[p] = step_df * bar_y_disc;
        }
        bar_step_df[k + 1] = d_df_acc;
        w_vecs.push(wk);
    }

    for (p, &by) in bar_y_curr.iter().enumerate() {
        bar_g[p * m + (m - 1)] = by;
    }

    BasketStage1Adjoints {
        w_vecs,
        bar_g,
        coeff_w,
        coeff_beta,
        bar_step_df,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_basket_eval_chunk<B: TapeBackend>(
    prefix: &MarketTapePrefix<B::Var>,
    policy: &SimdLsmcPolicy,
    spec: &SimdBasketBermudanSpec,
    scales: &[f64],
    beta_vars: Option<&[Vec<B::Var>]>,
    z_chunk: &[<B::Var as AdNum>::Shock],
    s_curr: &mut [B::Var],
    phi_buf: &mut [B::Var],
    s_lane: &mut [f64],
    phi_f64: &mut [f64],
) -> (B::Var, [f64; SIMD_AAD_MC_LANES]) {
    let (d, m) = (policy.n_assets, policy.n_steps);
    let n_reg = m.saturating_sub(1);
    let smooth_eval =
        spec.ad_mode == LsmcAdMode::FullRegressionVjp || spec.exercise_smoothing_eps > 0.0;
    s_curr.copy_from_slice(&prefix.spots);

    if smooth_eval {
        let eps = spec.exercise_smoothing_eps;
        let mut survival = B::Var::one();
        let mut pv = B::Var::zero();
        let mut early = [0.; SIMD_AAD_MC_LANES];
        for k in 0..m {
            prefix.advance_step(k, &z_chunk[k * d..(k + 1) * d], s_curr);
            let g_k = eval_basket_payoff_ad(&spec.payoff, s_curr);
            if k < n_reg {
                let extra = policy
                    .include_payoff_basis
                    .then(|| g_k.mul_f64(policy.state_scale));
                eval_poly_basis_ad(
                    policy.basis_kind,
                    policy.basis_degree,
                    &policy.multi_indices,
                    scales,
                    s_curr,
                    extra,
                    phi_buf,
                );
                let c_k = match beta_vars {
                    Some(bv) => dot_ad_var(phi_buf, &bv[k]),
                    None => dot_ad_f64(phi_buf, &policy.coeffs[k]),
                };
                let (p1, q1) = smooth(g_k - c_k, eps, false);
                let (p2, q2) = smooth(g_k, eps, true);
                let exercise = survival * (p1 * p2);
                for (e, x) in early.iter_mut().zip(B::var_to_lanes(exercise)) {
                    *e += x;
                }
                pv += exercise * g_k * prefix.cum_dfs[k];
                survival *= q1 + p1 * q2;
            } else {
                pv += survival * g_k * prefix.cum_dfs[k];
            }
        }
        return (pv, early);
    }

    // Crisp FrozenPolicyDanskin via branchless `select_ge_zero_shock`.
    let mut alive = [1.0_f64; SIMD_AAD_MC_LANES];
    let mut early = [0.0_f64; SIMD_AAD_MC_LANES];
    let mut stopped_pv = B::Var::zero();
    let mut s_arrs = vec![[0.0_f64; SIMD_AAD_MC_LANES]; d];

    for k in 0..m {
        prefix.advance_step(k, &z_chunk[k * d..(k + 1) * d], s_curr);
        let g_k = eval_basket_payoff_ad(&spec.payoff, s_curr);
        let disc_g = g_k * prefix.cum_dfs[k];

        if k < n_reg {
            for i in 0..d {
                s_arrs[i] = B::var_to_lanes(s_curr[i]);
            }
            let g_arr = B::var_to_lanes(g_k);
            let mut ex_cond = [-1.0_f64; SIMD_AAD_MC_LANES];
            let beta = &policy.coeffs[k];
            for lane in 0..B::LANES {
                let g_l = g_arr[lane];
                if alive[lane] > 0.0 && g_l > 0.0 {
                    for i in 0..d {
                        s_lane[i] = s_arrs[i][lane];
                    }
                    let extra = policy
                        .include_payoff_basis
                        .then_some(g_l * policy.state_scale);
                    eval_poly_basis_ad(
                        policy.basis_kind,
                        policy.basis_degree,
                        &policy.multi_indices,
                        scales,
                        s_lane,
                        extra,
                        phi_f64,
                    );
                    let cont: f64 = beta.iter().zip(phi_f64.iter()).map(|(b, f)| b * f).sum();
                    if g_l >= cont {
                        ex_cond[lane] = 1.0;
                        alive[lane] = -1.0;
                        early[lane] = 1.0;
                    }
                }
            }
            stopped_pv =
                B::Var::select_ge_zero_shock(B::shock_from_lanes(ex_cond), disc_g, stopped_pv);
        } else {
            stopped_pv =
                B::Var::select_ge_zero_shock(B::shock_from_lanes(alive), disc_g, stopped_pv);
        }
    }
    (stopped_pv, early)
}

#[allow(clippy::too_many_arguments)]
fn eval_basket_train_pullback_chunk<B: TapeBackend>(
    prefix: &MarketTapePrefix<B::Var>,
    policy: &SimdLsmcPolicy,
    spec: &SimdBasketBermudanSpec,
    scales: &[f64],
    adj: &BasketStage1Adjoints,
    z_chunk: &[<B::Var as AdNum>::Shock],
    base_path: usize,
    valid_lanes: usize,
    s_curr: &mut [B::Var],
    phi_buf: &mut [B::Var],
) -> B::Var {
    let (d, m) = (policy.n_assets, policy.n_steps);
    let n_reg = m.saturating_sub(1);
    s_curr.copy_from_slice(&prefix.spots);
    let mut obj = B::Var::zero();

    for k in 0..m {
        prefix.advance_step(k, &z_chunk[k * d..(k + 1) * d], s_curr);
        let g_k = eval_basket_payoff_ad(&spec.payoff, s_curr);

        let mut bg = [0.0_f64; SIMD_AAD_MC_LANES];
        for lane in 0..valid_lanes {
            bg[lane] = adj.bar_g[(base_path + lane) * m + k];
        }
        obj += g_k.mul_shock(B::shock_from_lanes(bg));

        if k < n_reg {
            let extra = policy
                .include_payoff_basis
                .then(|| g_k.mul_f64(policy.state_scale));
            eval_poly_basis_ad(
                policy.basis_kind,
                policy.basis_degree,
                &policy.multi_indices,
                scales,
                s_curr,
                extra,
                phi_buf,
            );
            let dot_w = dot_ad_f64(phi_buf, &adj.w_vecs[k]);
            let dot_b = dot_ad_f64(phi_buf, &policy.coeffs[k]);
            let mut cw = [0.0_f64; SIMD_AAD_MC_LANES];
            let mut cb = [0.0_f64; SIMD_AAD_MC_LANES];
            for lane in 0..valid_lanes {
                let idx = (base_path + lane) * n_reg + k;
                cw[lane] = adj.coeff_w[idx];
                cb[lane] = adj.coeff_beta[idx];
            }
            obj +=
                dot_w.mul_shock(B::shock_from_lanes(cw)) + dot_b.mul_shock(B::shock_from_lanes(cb));
        }
    }
    obj
}

fn run_basket_stage2<B: TapeBackend>(
    market: &SimdMultiAssetMarket,
    val: &ValidatedMarket,
    spec: &SimdBasketBermudanSpec,
    policy: &SimdLsmcPolicy,
    fit_for_vjp: Option<&Stage1BasketFit>,
) -> Result<SimdBasketBermudanResult, SimdAadMcError> {
    let (d, m) = (val.d, val.m);
    let n_reg = m.saturating_sub(1);
    let n_eval = spec.n_eval_paths;
    let n_simd_chunks = n_eval.div_ceil(B::LANES);
    let do_vjp =
        spec.ad_mode == LsmcAdMode::FullRegressionVjp && n_reg > 0 && fit_for_vjp.is_some();
    let scales = vec![policy.state_scale; d];

    let mut eval_stream = SimdNormalChunkStream::try_new(
        spec.generator,
        d,
        &market.times,
        n_eval,
        spec.n_training_paths,
    )?;

    let mut backend = B::new_active();
    let prefix = MarketTapePrefix::build(market, val, |x| backend.input_splat(x));
    let beta_vars: Option<Vec<Vec<B::Var>>> = if do_vjp {
        Some(
            policy
                .coeffs
                .iter()
                .map(|r| r.iter().map(|&c| backend.input_splat(c)).collect())
                .collect(),
        )
    } else {
        None
    };

    let prefix_tape_ops = backend.set_mark();
    let mut peak_tape_ops = prefix_tape_ops;

    let mut z_chunk = vec![B::zero_shock(); m * d];
    let mut s_curr = vec![B::Var::zero(); d];
    let mut phi_buf = vec![B::Var::zero(); policy.basis_len()];
    let mut s_lane = vec![0.0_f64; d];
    let mut phi_f64 = vec![0.0_f64; policy.basis_len()];
    let mut stats = AntitheticStats::new(eval_stream.inner.is_antithetic());
    let mut early_sum = 0.0_f64;
    let inv_n_eval = 1.0 / (n_eval as f64);

    while let Some(valid) = B::next_chunk(&mut eval_stream, &mut z_chunk)? {
        let (pv_chunk, early_arr) = eval_basket_eval_chunk::<B>(
            &prefix,
            policy,
            spec,
            &scales,
            beta_vars.as_deref(),
            &z_chunk,
            &mut s_curr,
            &mut phi_buf,
            &mut s_lane,
            &mut phi_f64,
        );
        let pv_arr = B::var_to_lanes(pv_chunk);
        for lane in 0..valid {
            stats.push(pv_arr[lane])?;
            early_sum += early_arr[lane];
        }
        backend.propagate_chunk(pv_chunk, valid, inv_n_eval, &mut peak_tape_ops)?;
        backend.rewind_to_mark();
    }

    if let (Some(fit), Some(bvars)) = (fit_for_vjp.filter(|_| do_vjp), beta_vars.as_ref()) {
        let bar_beta: Vec<Vec<f64>> = bvars
            .iter()
            .map(|r| r.iter().map(|&v| backend.read_prefix_scalar(v)).collect())
            .collect();
        let stage1_adj = compute_basket_stage1_adjoints(val, spec, fit, &bar_beta);

        let mut train_stream = SimdNormalChunkStream::try_new(
            spec.generator,
            d,
            &market.times,
            spec.n_training_paths,
            0,
        )?;
        let mut base_path = 0usize;
        while let Some(valid) = B::next_chunk(&mut train_stream, &mut z_chunk)? {
            let obj_chunk = eval_basket_train_pullback_chunk::<B>(
                &prefix,
                policy,
                spec,
                &scales,
                &stage1_adj,
                &z_chunk,
                base_path,
                valid,
                &mut s_curr,
                &mut phi_buf,
            );
            backend.propagate_chunk(obj_chunk, valid, 1.0, &mut peak_tape_ops)?;
            backend.rewind_to_mark();
            base_path += valid;
        }
        for k in 1..m {
            backend.seed_prefix_scalar(prefix.step_dfs[k], stage1_adj.bar_step_df[k])?;
        }
    }

    let greeks = backend.finalize_greeks(&prefix)?;
    let (price, std_error) = stats.finish()?;
    let early_exercise_probability = early_sum * inv_n_eval;
    if !price.is_finite() || !std_error.is_finite() || !early_exercise_probability.is_finite() {
        return Err(SimdAadMcError::NonFiniteOutput(
            "non-finite basket LSMC valuation".into(),
        ));
    }

    Ok(SimdBasketBermudanResult {
        price,
        std_error,
        early_exercise_probability,
        greeks,
        policy: policy.clone(),
        diagnostics: SimdAadTapeDiagnostics {
            simd_lanes: B::LANES,
            n_simd_chunks,
            prefix_tape_ops,
            peak_tape_ops,
        },
    })
}

/// Engine 1: Price a correlated multi-asset Bermudan/American basket option and compute all
/// market Greeks via 8-lane `ArenaTape<F64x8>` prefix-checkpointed reverse-mode AAD.
///
/// Isolates its internal SIMD tape via [`SimdTapeScope::guard`] and
/// [`SimdTapeScope::rollback_on_err`], preserving any enclosing SIMD tape on both success
/// and error paths.
pub fn try_price_simd_aad_basket_bermudan(
    market: &SimdMultiAssetMarket,
    spec: &SimdBasketBermudanSpec,
) -> Result<SimdBasketBermudanResult, SimdAadMcError> {
    SimdTapeScope::rollback_on_err(|| {
        let val = market.validate()?;
        let state_scale = spec.validate(val.d)?;
        let fit = fit_stage1_basket_lsmc(market, &val, spec, state_scale)?;
        let guard = SimdTapeScope::guard();
        let res = SimdTapeScope::rollback_on_err(|| {
            run_basket_stage2::<SimdBackend>(market, &val, spec, &fit.policy, Some(&fit))
        });
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        res
    })
}

/// Evaluate a pre-fitted frozen [`SimdLsmcPolicy`] on Stage-2 paths via 8-lane SIMD AAD
/// (`FrozenPolicyDanskin` differentiation, holding `policy.coeffs` fixed).
pub fn try_price_simd_aad_basket_bermudan_with_policy(
    market: &SimdMultiAssetMarket,
    spec: &SimdBasketBermudanSpec,
    policy: &SimdLsmcPolicy,
) -> Result<SimdBasketBermudanResult, SimdAadMcError> {
    SimdTapeScope::rollback_on_err(|| {
        let val = market.validate()?;
        let _ = spec.validate(val.d)?;
        policy.validate(val.d, val.m)?;
        let frozen_spec = SimdBasketBermudanSpec {
            ad_mode: LsmcAdMode::FrozenPolicyDanskin,
            ..spec.clone()
        };
        let guard = SimdTapeScope::guard();
        let res = SimdTapeScope::rollback_on_err(|| {
            run_basket_stage2::<SimdBackend>(market, &val, &frozen_spec, policy, None)
        });
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        res
    })
}

/// Scalar `TapeVar<f64>` prefix-checkpointed reference implementation of Engine 1
/// for exact `< 1e-12` parity verification against 8-lane `TapeVar8` SIMD AAD.
pub fn try_price_scalar_aad_basket_bermudan(
    market: &SimdMultiAssetMarket,
    spec: &SimdBasketBermudanSpec,
) -> Result<SimdBasketBermudanResult, SimdAadMcError> {
    TapeScope::rollback_on_err(|| {
        let val = market.validate()?;
        let state_scale = spec.validate(val.d)?;
        let fit = fit_stage1_basket_lsmc(market, &val, spec, state_scale)?;
        let guard = TapeScope::guard();
        let res = TapeScope::rollback_on_err(|| {
            run_basket_stage2::<ScalarBackend>(market, &val, spec, &fit.policy, Some(&fit))
        });
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        res
    })
}

// ---------------------------------------------------------------------------
// Engine 2: Multi-Asset Structured Autocallables with 8-Lane SIMD AAD
// ---------------------------------------------------------------------------

/// Underlying performance aggregation rule relative to fixed contractual `initial_fixings`.
#[derive(Clone, Debug, PartialEq)]
pub enum AutocallUnderlyingKind {
    /// Worst-of performance $\min_i (S_i(t) / S_{i,\text{ref}})$.
    WorstOf,
    /// Best-of performance $\max_i (S_i(t) / S_{i,\text{ref}})$.
    BestOf,
    /// Weighted performance $\sum_i w_i (S_i(t) / S_{i,\text{ref}})$.
    Weighted(Vec<f64>),
}

/// Knock-in put feature at maturity (European or discrete observation-date American KI).
#[derive(Clone, Debug, PartialEq)]
pub struct KnockInPutSpec {
    /// Knock-in barrier as fraction of initial fixing (e.g. `0.65`).
    pub barrier: f64,
    /// Put strike as fraction of initial fixing (typically `1.0`).
    pub put_strike: f64,
    /// If `true`, monitored at every observation date $t_1, \dots, t_M$; else only at $t_M$.
    pub monitor_all_dates: bool,
    /// Put floor (typically `0.0`, capping loss at `notional * (put_strike - floor)`).
    pub floor: f64,
}

/// Structured autocallable payoff family for Engine 2.
#[derive(Clone, Debug, PartialEq)]
pub enum AutocallPayoffKind {
    /// Step-down autocallable paying `notional * (1 + call_coupons[k])` on first date
    /// $P_k \ge B_{\text{call}, k}$ (`f64::INFINITY` marks a non-callable lock-out date),
    /// plus optional `maturity_coupon` if never called and never knocked in.
    StepDownAutocall {
        autocall_barriers: Vec<f64>,
        call_coupons: Vec<f64>,
        maturity_coupon: f64,
    },
    /// Phoenix memory autocallable accumulating unpaid per-period coupons `coupon_rate`
    /// whenever $P_k < B_{\text{cpn}, k}$ and paying all accumulated coupons when
    /// $P_k \ge B_{\text{cpn}, k}$, redeeming par on $P_k \ge B_{\text{call}, k}$.
    PhoenixMemory {
        autocall_barriers: Vec<f64>,
        coupon_barriers: Vec<f64>,
        coupon_rate: f64,
    },
    /// Snowball autocallable paying `notional * (1 + coupon_annual_rate * t_{k+1})` on
    /// knock-out $P_k \ge B_{\text{KO}, k}$, or full-tenor bonus
    /// `notional * (1 + maturity_bonus_rate * t_M)` at maturity if neither KO nor KI.
    Snowball {
        knock_out_barriers: Vec<f64>,
        coupon_annual_rate: f64,
        maturity_bonus_rate: Option<f64>,
    },
    /// Lizard autocallable with an early step-down lizard coupon trigger `lizard_barrier`
    /// active on dates `0..=lizard_end_index`: pays `lizard_coupon` (and redeems early when
    /// `lizard_terminates == true`) when $B_{\text{liz}} \le P_k < B_{\text{call}, k}$.
    Lizard {
        autocall_barriers: Vec<f64>,
        call_coupons: Vec<f64>,
        lizard_barrier: f64,
        lizard_coupon: f64,
        lizard_end_index: usize,
        lizard_terminates: bool,
    },
    /// Issuer-callable Bermudan structured note: pays conditional coupons `coupon_rate`
    /// above `coupon_barriers[k]`; on callable dates `first_call_index..M-1`, the issuer
    /// minimizes PV by calling at `notional * call_prices[k]` whenever LSMC continuation
    /// exceeds the call price.
    BermudanCallable {
        first_call_index: usize,
        call_prices: Vec<f64>,
        coupon_barriers: Vec<f64>,
        coupon_rate: f64,
        n_training_paths: usize,
        basis_kind: SimdLsmcBasisKind,
        basis_degree: usize,
        ridge_lambda: f64,
        ad_mode: LsmcAdMode,
    },
}

/// Specification for Engine 2: Multi-Asset Structured Autocallables with 8-lane SIMD AAD.
#[derive(Clone, Debug, PartialEq)]
pub struct SimdAutocallableSpec {
    /// Trade notional $N > 0$ (e.g. `100.0` or `1.0`).
    pub notional: f64,
    /// Fixed contractual initial fixing levels $S_{i,\text{ref}} > 0$ (length $d$).
    pub initial_fixings: Vec<f64>,
    /// Underlying performance aggregation rule (`WorstOf`, `BestOf`, `Weighted`).
    pub underlying: AutocallUnderlyingKind,
    /// Structured autocallable payoff structure.
    pub payoff: AutocallPayoffKind,
    /// Optional maturity knock-in put protection loss.
    pub knock_in: Option<KnockInPutSpec>,
    /// $C^2$ Hermite fuzzy barrier half-width $\varepsilon > 0$ in performance units.
    /// All performance thresholds on a date share the same smoothed observation.
    pub barrier_smoothing_eps: f64,
    /// Number of Monte Carlo evaluation paths (`>= 1`, arbitrary non-multiples of 8 supported).
    pub n_paths: usize,
    /// Deterministic RNG / QMC generator packed into 8-lane chunks.
    pub generator: SimdPathGenerator,
}

impl SimdAutocallableSpec {
    fn validate(&self, d: usize, m: usize) -> Result<Vec<f64>, SimdAadMcError> {
        if !self.notional.is_finite() || self.notional <= 0.0 {
            return Err(SimdAadMcError::InvalidInput(
                "notional must be finite and strictly positive".into(),
            ));
        }
        check_dimension(d, self.initial_fixings.len(), "initial_fixings")?;
        if self
            .initial_fixings
            .iter()
            .any(|&s| !s.is_finite() || s <= 0.0)
        {
            return Err(SimdAadMcError::InvalidInput(
                "initial_fixings must be finite and strictly positive".into(),
            ));
        }
        if !self.barrier_smoothing_eps.is_finite()
            || self.barrier_smoothing_eps < MIN_SMOOTHING_EPS
            || !(30.0 / self.barrier_smoothing_eps).is_finite()
        {
            return Err(SimdAadMcError::InvalidInput(format!(
                "barrier_smoothing_eps must be finite and >= {MIN_SMOOTHING_EPS:.0e}"
            )));
        }
        if self.n_paths == 0 {
            return Err(SimdAadMcError::InvalidInput("n_paths must be >= 1".into()));
        }
        if let AutocallUnderlyingKind::Weighted(w) = &self.underlying {
            check_dimension(d, w.len(), "autocall underlying weights")?;
            if w.iter().any(|x| !x.is_finite()) {
                return Err(SimdAadMcError::InvalidInput(
                    "autocall underlying weights must be finite".into(),
                ));
            }
        }
        if let Some(ki) = &self.knock_in
            && (!ki.barrier.is_finite()
                || ki.barrier < 0.0
                || !ki.put_strike.is_finite()
                || ki.put_strike < 0.0
                || !ki.floor.is_finite()
                || ki.floor < 0.0
                || ki.floor > ki.put_strike)
        {
            return Err(SimdAadMcError::InvalidInput(
                "knock_in barrier, put_strike, and floor must be finite with 0 <= floor <= put_strike"
                    .into(),
            ));
        }
        let check_call_barriers = |v: &[f64], ctx: &'static str| -> Result<(), SimdAadMcError> {
            check_dimension(m, v.len(), ctx)?;
            if v.iter()
                .any(|&b| b.is_nan() || b <= 0.0 || (b.is_infinite() && b.is_sign_negative()))
            {
                return Err(SimdAadMcError::InvalidInput(format!(
                    "{ctx} entries must be positive finite or +inf"
                )));
            }
            Ok(())
        };
        let check_cpn_barriers = |v: &[f64], ctx: &'static str| -> Result<(), SimdAadMcError> {
            check_dimension(m, v.len(), ctx)?;
            if v.iter().any(|&b| b.is_nan()) {
                return Err(SimdAadMcError::InvalidInput(format!(
                    "{ctx} entries must not be NaN"
                )));
            }
            Ok(())
        };
        match &self.payoff {
            AutocallPayoffKind::StepDownAutocall {
                autocall_barriers,
                call_coupons,
                maturity_coupon,
            } => {
                check_call_barriers(autocall_barriers, "StepDown autocall_barriers")?;
                check_dimension(m, call_coupons.len(), "StepDown call_coupons")?;
                if call_coupons.iter().any(|x| !x.is_finite()) || !maturity_coupon.is_finite() {
                    return Err(SimdAadMcError::InvalidInput(
                        "StepDown coupons must be finite".into(),
                    ));
                }
            }
            AutocallPayoffKind::PhoenixMemory {
                autocall_barriers,
                coupon_barriers,
                coupon_rate,
            } => {
                check_call_barriers(autocall_barriers, "Phoenix autocall_barriers")?;
                check_cpn_barriers(coupon_barriers, "Phoenix coupon_barriers")?;
                if !coupon_rate.is_finite() {
                    return Err(SimdAadMcError::InvalidInput(
                        "Phoenix coupon_rate must be finite".into(),
                    ));
                }
            }
            AutocallPayoffKind::Snowball {
                knock_out_barriers,
                coupon_annual_rate,
                maturity_bonus_rate,
            } => {
                check_call_barriers(knock_out_barriers, "Snowball knock_out_barriers")?;
                if !coupon_annual_rate.is_finite()
                    || maturity_bonus_rate.is_some_and(|r| !r.is_finite())
                {
                    return Err(SimdAadMcError::InvalidInput(
                        "Snowball coupon rates must be finite".into(),
                    ));
                }
            }
            AutocallPayoffKind::Lizard {
                autocall_barriers,
                call_coupons,
                lizard_barrier,
                lizard_coupon,
                lizard_end_index,
                ..
            } => {
                check_call_barriers(autocall_barriers, "Lizard autocall_barriers")?;
                check_dimension(m, call_coupons.len(), "Lizard call_coupons")?;
                if call_coupons.iter().any(|x| !x.is_finite())
                    || !lizard_barrier.is_finite()
                    || *lizard_barrier <= 0.0
                    || !lizard_coupon.is_finite()
                    || *lizard_end_index >= m
                {
                    return Err(SimdAadMcError::InvalidInput(
                        "Lizard barriers, coupons, and lizard_end_index < M must be valid".into(),
                    ));
                }
            }
            AutocallPayoffKind::BermudanCallable {
                first_call_index,
                call_prices,
                coupon_barriers,
                coupon_rate,
                n_training_paths,
                basis_degree,
                ridge_lambda,
                ..
            } => {
                let extra = usize::from(
                    self.knock_in
                        .as_ref()
                        .is_some_and(|ki| ki.monitor_all_dates),
                );
                check_basis_size(d, *basis_degree, extra, MAX_LSMC_BASIS_LEN)?;
                if *first_call_index < m.saturating_sub(1) {
                    let (driver, _) = self.generator.driver();
                    driver.checked_qmc_skip(*n_training_paths, self.n_paths)?;
                }
                if *first_call_index > m {
                    return Err(SimdAadMcError::InvalidInput(
                        "BermudanCallable first_call_index must be <= M".into(),
                    ));
                }
                check_dimension(m, call_prices.len(), "BermudanCallable call_prices")?;
                if call_prices.iter().any(|&p| !p.is_finite() || p <= 0.0) {
                    return Err(SimdAadMcError::InvalidInput(
                        "BermudanCallable call_prices must be finite and positive".into(),
                    ));
                }
                check_cpn_barriers(coupon_barriers, "BermudanCallable coupon_barriers")?;
                if !coupon_rate.is_finite()
                    || *n_training_paths == 0
                    || !ridge_lambda.is_finite()
                    || *ridge_lambda < 0.0
                {
                    return Err(SimdAadMcError::InvalidInput(
                        "BermudanCallable coupon_rate, n_training_paths >= 1, and ridge_lambda >= 0 required"
                            .into(),
                    ));
                }
                let eps_v = self.notional * self.barrier_smoothing_eps;
                if !eps_v.is_finite() || eps_v < MIN_SMOOTHING_EPS || !(30.0 / eps_v).is_finite() {
                    return Err(SimdAadMcError::InvalidInput(format!(
                        "BermudanCallable notional * barrier_smoothing_eps must be finite and >= {MIN_SMOOTHING_EPS:.0e}"
                    )));
                }
            }
        }
        Ok(self.initial_fixings.iter().map(|&s| 1.0 / s).collect())
    }
}

/// Result of Engine 2 (`try_price_simd_aad_autocallable`).
#[derive(Clone, Debug, PartialEq)]
pub struct SimdAutocallableResult {
    /// Discounted autocallable present value.
    pub price: f64,
    /// Monte Carlo standard error (antithetic-pair aware).
    pub std_error: f64,
    /// Expected probability of autocall / early issuer call redemption.
    pub autocall_probability: f64,
    /// Expected probability of surviving to maturity AND triggering knock-in.
    pub knock_in_probability: f64,
    /// Complete AAD market Greeks (Deltas, bucketed Vegas, Rhos, dividend sensitivities, Cholesky Cegas).
    pub greeks: SimdMultiAssetGreeks,
    /// SIMD tape and chunking diagnostics.
    pub diagnostics: SimdAadTapeDiagnostics,
}

#[inline]
fn eval_autocall_perf_ad<T: AdNum>(
    underlying: &AutocallUnderlyingKind,
    spots: &[T],
    inv_fixings: &[f64],
) -> T {
    match underlying {
        AutocallUnderlyingKind::WorstOf => {
            let mut m = spots[0].mul_f64(inv_fixings[0]);
            for (&s, &inv) in spots[1..].iter().zip(&inv_fixings[1..]) {
                m = m.min_val(s.mul_f64(inv));
            }
            m
        }
        AutocallUnderlyingKind::BestOf => {
            let mut m = spots[0].mul_f64(inv_fixings[0]);
            for (&s, &inv) in spots[1..].iter().zip(&inv_fixings[1..]) {
                m = m.max_val(s.mul_f64(inv));
            }
            m
        }
        AutocallUnderlyingKind::Weighted(w) => weighted_value(spots, |i| w[i] * inv_fixings[i]),
    }
}

#[inline]
fn trigger<T: AdNum>(perf: T, barrier: f64, eps: f64) -> (T, T) {
    if barrier.is_infinite() {
        if barrier.is_sign_negative() {
            (T::one(), T::zero())
        } else {
            (T::zero(), T::one())
        }
    } else {
        smooth(perf.sub_f64(barrier), eps, false)
    }
}

// P(lo <= performance < hi), using the nearer tail at either endpoint.
fn interval<B: TapeBackend>(lo: (B::Var, B::Var), hi: (B::Var, B::Var)) -> B::Var {
    let side = B::var_to_lanes(lo.0).map(|x| x - 0.5);
    B::Var::select_ge_zero_shock(B::shock_from_lanes(side), hi.1 - lo.1, lo.0 - hi.0)
}

#[inline]
fn eval_put_loss_ad<T: AdNum>(
    knock_in: Option<&KnockInPutSpec>,
    perf_term: T,
    q_ki: T,
    notional: f64,
    eps: f64,
) -> (T, T) {
    let Some(ki) = knock_in else {
        return (T::zero(), T::zero());
    };
    let k_in = if ki.monitor_all_dates {
        q_ki
    } else {
        trigger(perf_term, ki.barrier, eps).1
    };
    (k_in, weighted_put_loss(ki, perf_term, k_in, notional))
}

fn weighted_put_loss<T: AdNum>(ki: &KnockInPutSpec, perf: T, weight: T, notional: f64) -> T {
    let eff_perf = perf.max_val(T::from_f64(ki.floor));
    let raw_put = (T::from_f64(ki.put_strike) - eff_perf).max_val(T::zero());
    (weight * raw_put).mul_f64(notional)
}

struct CallableStage1StepData {
    chol: DenseSpdCholesky,
    v_disc: Vec<f64>,
    v_next: Vec<f64>,
    c_hat: Vec<f64>,
    q_continue: Vec<f64>,
    du_dc: Vec<f64>,
}

struct CallableStage1Fit {
    first_call_index: usize,
    basis_kind: SimdLsmcBasisKind,
    basis_degree: usize,
    include_ki_feature: bool,
    multi_indices: Vec<Vec<usize>>,
    n_basis: usize,
    n_training_paths: usize,
    ad_mode: LsmcAdMode,
    coeffs: Vec<Vec<f64>>,
    step_data: Vec<Option<CallableStage1StepData>>,
    v_next_noncall: Vec<Vec<f64>>,
    train_states: Vec<f64>,
    train_q_no_ki: Vec<f64>,
}

fn fit_stage1_bermudan_callable(
    market: &SimdMultiAssetMarket,
    val: &ValidatedMarket,
    spec: &SimdAutocallableSpec,
    inv_fixings: &[f64],
) -> Result<Option<CallableStage1Fit>, SimdAadMcError> {
    let AutocallPayoffKind::BermudanCallable {
        first_call_index,
        call_prices,
        coupon_barriers,
        coupon_rate,
        n_training_paths,
        basis_kind,
        basis_degree,
        ridge_lambda,
        ad_mode,
    } = &spec.payoff
    else {
        return Ok(None);
    };

    let (d, m) = (val.d, val.m);
    let n_reg = m.saturating_sub(1);
    let first_call = (*first_call_index).min(n_reg);
    let include_ki_feature = spec
        .knock_in
        .as_ref()
        .is_some_and(|ki| ki.monitor_all_dates);
    let multi_indices = enumerate_multi_indices(d, *basis_degree);
    let n_basis = multi_indices.len() + usize::from(include_ki_feature);
    let n_train = *n_training_paths;
    let keep_vjp = *ad_mode == LsmcAdMode::FullRegressionVjp && first_call < n_reg;

    let mut coeffs = vec![Vec::new(); n_reg];
    if first_call >= n_reg {
        return Ok(Some(CallableStage1Fit {
            first_call_index: first_call,
            basis_kind: *basis_kind,
            basis_degree: *basis_degree,
            include_ki_feature,
            multi_indices,
            n_basis,
            n_training_paths: n_train,
            ad_mode: *ad_mode,
            coeffs,
            step_data: Vec::new(),
            v_next_noncall: Vec::new(),
            train_states: Vec::new(),
            train_q_no_ki: Vec::new(),
        }));
    }

    let states = simulate_paths_primal_simd(market, val, spec.generator, n_train)?;
    let eps = spec.barrier_smoothing_eps;
    let eps_v = spec.notional * eps;

    let mut cpn_mat = vec![0.0_f64; n_train * m];
    let mut q_no_ki_mat = vec![1.0_f64; n_train * m];
    let mut v_curr = vec![0.0_f64; n_train];

    for p in 0..n_train {
        let mut q_no_ki = 1.0_f64;
        let mut q_ki = 0.;
        for k in 0..m {
            let s = &states[(p * m + k) * d..(p * m + k + 1) * d];
            let perf = eval_autocall_perf_ad(&spec.underlying, s, inv_fixings);
            if let Some(ki) = &spec.knock_in
                && ki.monitor_all_dates
            {
                let (miss, hit) = trigger(perf, ki.barrier, eps);
                q_ki += q_no_ki * hit;
                q_no_ki *= miss;
            }
            q_no_ki_mat[p * m + k] = q_no_ki;
            let q_cpn = trigger(perf, coupon_barriers[k], eps).0;
            cpn_mat[p * m + k] = spec.notional * (*coupon_rate) * q_cpn;
            if k == m - 1 {
                let (_, put_loss) =
                    eval_put_loss_ad(spec.knock_in.as_ref(), perf, q_ki, spec.notional, eps);
                v_curr[p] = cpn_mat[p * m + k] + spec.notional - put_loss;
            }
        }
    }

    let mut step_data: Vec<Option<CallableStage1StepData>> = (0..n_reg).map(|_| None).collect();
    let mut v_next_noncall: Vec<Vec<f64>> = vec![Vec::new(); n_reg];
    let mut phi = vec![0.0_f64; n_basis];
    let mut ata = vec![0.0_f64; n_basis * n_basis];
    let mut aty = vec![0.0_f64; n_basis];
    let mut v_disc = vec![0.0_f64; n_train];
    let mut v_next_buf = vec![0.0_f64; n_train];

    for k in (0..n_reg).rev() {
        let step_df = val.step_dfs[k + 1];
        for p in 0..n_train {
            v_next_buf[p] = v_curr[p];
            v_disc[p] = step_df * v_curr[p];
        }

        if k >= first_call {
            if *ridge_lambda == 0.0 && n_train < n_basis {
                return Err(SimdAadMcError::SingularRegression(format!(
                    "underdetermined unregularized BermudanCallable regression at step {k}: {n_train} training paths < {n_basis} basis functions"
                )));
            }
            ata.fill(0.0);
            aty.fill(0.0);
            for p in 0..n_train {
                let s = &states[(p * m + k) * d..(p * m + k + 1) * d];
                let extra = include_ki_feature.then_some(q_no_ki_mat[p * m + k]);
                eval_poly_basis_ad(
                    *basis_kind,
                    *basis_degree,
                    &multi_indices,
                    inv_fixings,
                    s,
                    extra,
                    &mut phi,
                );
                let yk = v_disc[p];
                for a in 0..n_basis {
                    let pa = phi[a];
                    aty[a] += pa * yk;
                    for b in 0..=a {
                        ata[a * n_basis + b] += pa * phi[b];
                    }
                }
            }
            for a in 0..n_basis {
                ata[a * n_basis + a] += *ridge_lambda;
                for b in 0..a {
                    ata[b * n_basis + a] = ata[a * n_basis + b];
                }
            }
            let chol = DenseSpdCholesky::factorize(&ata, n_basis)?;
            let beta = chol.solve(&aty);
            if beta.iter().any(|x| !x.is_finite()) {
                return Err(SimdAadMcError::SingularRegression(format!(
                    "non-finite BermudanCallable regression coefficients at step {k}"
                )));
            }

            let k_call = spec.notional * call_prices[k];
            let mut c_hat_vec = vec![0.0_f64; if keep_vjp { n_train } else { 0 }];
            let mut q_continue = vec![0.0_f64; if keep_vjp { n_train } else { 0 }];
            let mut du_dc_vec = vec![0.0_f64; if keep_vjp { n_train } else { 0 }];

            for p in 0..n_train {
                let s = &states[(p * m + k) * d..(p * m + k + 1) * d];
                let extra = include_ki_feature.then_some(q_no_ki_mat[p * m + k]);
                eval_poly_basis_ad(
                    *basis_kind,
                    *basis_degree,
                    &multi_indices,
                    inv_fixings,
                    s,
                    extra,
                    &mut phi,
                );
                let cont: f64 = beta.iter().zip(&phi).map(|(b, f)| b * f).sum();
                if *ad_mode == LsmcAdMode::FullRegressionVjp {
                    let (u, q, du) = hermite(cont - k_call, eps_v, false);
                    v_curr[p] = cpn_mat[p * m + k] + u * k_call + q * v_disc[p];
                    if keep_vjp {
                        c_hat_vec[p] = cont;
                        q_continue[p] = q;
                        du_dc_vec[p] = du;
                    }
                } else {
                    v_curr[p] =
                        cpn_mat[p * m + k] + if cont >= k_call { k_call } else { v_disc[p] };
                }
            }
            coeffs[k] = beta;
            if keep_vjp {
                step_data[k] = Some(CallableStage1StepData {
                    chol,
                    v_disc: v_disc.clone(),
                    v_next: v_next_buf.clone(),
                    c_hat: c_hat_vec,
                    q_continue,
                    du_dc: du_dc_vec,
                });
            }
        } else {
            for p in 0..n_train {
                v_curr[p] = cpn_mat[p * m + k] + v_disc[p];
            }
            if keep_vjp {
                v_next_noncall[k] = v_next_buf.clone();
            }
        }
    }

    Ok(Some(CallableStage1Fit {
        first_call_index: first_call,
        basis_kind: *basis_kind,
        basis_degree: *basis_degree,
        include_ki_feature,
        multi_indices,
        n_basis,
        n_training_paths: n_train,
        ad_mode: *ad_mode,
        coeffs,
        step_data,
        v_next_noncall,
        train_states: if keep_vjp { states } else { Vec::new() },
        train_q_no_ki: if keep_vjp { q_no_ki_mat } else { Vec::new() },
    }))
}

struct CallableStage1Adjoints {
    w_vecs: Vec<Vec<f64>>,
    bar_cpn: Vec<f64>,
    bar_put_loss: Vec<f64>,
    coeff_w: Vec<f64>,
    coeff_beta: Vec<f64>,
    bar_step_df: Vec<f64>,
}

fn compute_callable_stage1_adjoints(
    val: &ValidatedMarket,
    spec: &SimdAutocallableSpec,
    inv_fixings: &[f64],
    fit: &CallableStage1Fit,
    call_prices: &[f64],
    bar_beta_stage2: &[Vec<f64>],
) -> CallableStage1Adjoints {
    let (d, m) = (val.d, val.m);
    let n_reg = m.saturating_sub(1);
    let n_train = fit.n_training_paths;
    let n_basis = fit.n_basis;

    let mut w_vecs: Vec<Vec<f64>> = vec![Vec::new(); n_reg];
    let mut bar_cpn = vec![0.0_f64; n_train * m];
    let mut coeff_w = vec![0.0_f64; n_train * n_reg];
    let mut coeff_beta = vec![0.0_f64; n_train * n_reg];
    let mut bar_step_df = vec![0.0_f64; m];

    let mut bar_v = vec![0.0_f64; n_train];
    let mut bar_c_step = vec![0.0_f64; n_train];
    let mut phi = vec![0.0_f64; n_basis];

    for k in 0..n_reg {
        for p in 0..n_train {
            bar_cpn[p * m + k] = bar_v[p];
        }
        let step_df = val.step_dfs[k + 1];
        let mut d_df_acc = 0.0_f64;

        if k >= fit.first_call_index {
            let sd = fit.step_data[k]
                .as_ref()
                .expect("callable step data present for FullRegressionVjp");
            let k_call = spec.notional * call_prices[k];
            let mut bar_beta_tot = bar_beta_stage2[k].clone();

            for p in 0..n_train {
                let bv = bar_v[p];
                if bv != 0.0 {
                    let bc = bv * (k_call - sd.v_disc[p]) * sd.du_dc[p];
                    bar_c_step[p] = bc;
                    if bc != 0.0 {
                        let s = &fit.train_states[(p * m + k) * d..(p * m + k + 1) * d];
                        let extra = fit
                            .include_ki_feature
                            .then_some(fit.train_q_no_ki[p * m + k]);
                        eval_poly_basis_ad(
                            fit.basis_kind,
                            fit.basis_degree,
                            &fit.multi_indices,
                            inv_fixings,
                            s,
                            extra,
                            &mut phi,
                        );
                        for a in 0..n_basis {
                            bar_beta_tot[a] += bc * phi[a];
                        }
                    }
                } else {
                    bar_c_step[p] = 0.0;
                }
            }

            let wk = sd.chol.solve(&bar_beta_tot);
            for p in 0..n_train {
                let s = &fit.train_states[(p * m + k) * d..(p * m + k + 1) * d];
                let extra = fit
                    .include_ki_feature
                    .then_some(fit.train_q_no_ki[p * m + k]);
                eval_poly_basis_ad(
                    fit.basis_kind,
                    fit.basis_degree,
                    &fit.multi_indices,
                    inv_fixings,
                    s,
                    extra,
                    &mut phi,
                );
                let qp: f64 = wk.iter().zip(&phi).map(|(w, f)| w * f).sum();
                let ep = sd.v_disc[p] - sd.c_hat[p];
                coeff_w[p * n_reg + k] = ep;
                coeff_beta[p * n_reg + k] = bar_c_step[p] - qp;
                let bar_v_disc = bar_v[p] * sd.q_continue[p] + qp;
                d_df_acc += bar_v_disc * sd.v_next[p];
                bar_v[p] = step_df * bar_v_disc;
            }
            w_vecs[k] = wk;
        } else {
            let vn = &fit.v_next_noncall[k];
            for p in 0..n_train {
                let bar_v_disc = bar_v[p];
                d_df_acc += bar_v_disc * vn[p];
                bar_v[p] = step_df * bar_v_disc;
            }
        }
        bar_step_df[k + 1] = d_df_acc;
    }

    let mut bar_put_loss = vec![0.0_f64; n_train];
    for p in 0..n_train {
        let bv = bar_v[p];
        bar_cpn[p * m + (m - 1)] = bv;
        bar_put_loss[p] = -bv;
    }

    CallableStage1Adjoints {
        w_vecs,
        bar_cpn,
        bar_put_loss,
        coeff_w,
        coeff_beta,
        bar_step_df,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_autocall_chunk<B: TapeBackend>(
    market: &SimdMultiAssetMarket,
    prefix: &MarketTapePrefix<B::Var>,
    spec: &SimdAutocallableSpec,
    inv_fixings: &[f64],
    callable_fit: Option<&CallableStage1Fit>,
    beta_vars: Option<&[Vec<B::Var>]>,
    z_chunk: &[<B::Var as AdNum>::Shock],
    s_curr: &mut [B::Var],
    phi_buf: &mut [B::Var],
    s_lane: &mut [f64],
    phi_f64: &mut [f64],
) -> (B::Var, [f64; SIMD_AAD_MC_LANES], [f64; SIMD_AAD_MC_LANES]) {
    let (d, m) = (market.num_assets(), market.num_steps());
    let n_amt = spec.notional;
    let eps = spec.barrier_smoothing_eps;
    let monitor_all = spec
        .knock_in
        .as_ref()
        .is_some_and(|ki| ki.monitor_all_dates);
    let ki_barrier = spec.knock_in.as_ref().map_or(0.0, |ki| ki.barrier);
    let is_danskin_callable = matches!(
        &spec.payoff,
        AutocallPayoffKind::BermudanCallable {
            ad_mode: LsmcAdMode::FrozenPolicyDanskin,
            ..
        }
    );

    s_curr.copy_from_slice(&prefix.spots);
    let mut survival = B::Var::one();
    let mut alive_ki = B::Var::zero();
    let mut clean = B::Var::one();
    let mut call_prob = [0.; SIMD_AAD_MC_LANES];
    let mut q_no_ki = B::Var::one();
    let mut q_ki = B::Var::zero();
    let mut pv = B::Var::zero();
    let mut mem_cpn = B::Var::zero();
    let mut perf_last = B::Var::one();
    let mut alive_crisp = [1.0_f64; SIMD_AAD_MC_LANES];
    let mut s_arrs = if is_danskin_callable {
        vec![[0.0_f64; SIMD_AAD_MC_LANES]; d]
    } else {
        Vec::new()
    };

    for k in 0..m {
        prefix.advance_step(k, &z_chunk[k * d..(k + 1) * d], s_curr);
        let perf_k = eval_autocall_perf_ad(&spec.underlying, s_curr, inv_fixings);
        perf_last = perf_k;
        let df = prefix.cum_dfs[k];
        let observe = |barrier| trigger(perf_k, barrier, eps);
        let redeem = |pv: &mut B::Var, barrier: f64, coupon: f64| {
            if barrier.is_infinite() {
                return (B::Var::zero(), B::Var::one());
            }
            let call = observe(barrier);
            *pv += (survival * call.0 * df).mul_f64(n_amt * (1. + coupon));
            call
        };
        // All thresholds at this observation act on one performance. Nested
        // events use the lower threshold, and an interval is a CDF difference.
        let (call_barrier, call) = match &spec.payoff {
            AutocallPayoffKind::StepDownAutocall {
                autocall_barriers,
                call_coupons,
                ..
            } => {
                let b = autocall_barriers[k];
                (b, redeem(&mut pv, b, call_coupons[k]))
            }
            AutocallPayoffKind::PhoenixMemory {
                autocall_barriers,
                coupon_barriers,
                coupon_rate,
            } => {
                let b = autocall_barriers[k];
                let call = observe(b);
                let coupon = observe(coupon_barriers[k]);
                // Memory is the unpaid amount on surviving paths only.
                let available = mem_cpn + survival.mul_f64(*coupon_rate);
                let reset = if coupon_barriers[k] <= b {
                    coupon
                } else {
                    call
                };
                mem_cpn = reset.1 * available;
                pv += (coupon.0 * available * df).mul_f64(n_amt);
                pv += (survival * call.0 * df).mul_f64(n_amt);
                (b, call)
            }
            AutocallPayoffKind::Snowball {
                knock_out_barriers,
                coupon_annual_rate,
                ..
            } => {
                let b = knock_out_barriers[k];
                (b, redeem(&mut pv, b, coupon_annual_rate * market.times[k]))
            }
            AutocallPayoffKind::Lizard {
                autocall_barriers,
                call_coupons,
                lizard_barrier,
                lizard_coupon,
                lizard_end_index,
                lizard_terminates,
            } => {
                let b = autocall_barriers[k];
                let call = redeem(&mut pv, b, call_coupons[k]);
                if k <= *lizard_end_index && *lizard_barrier < b {
                    let liz = observe(*lizard_barrier);
                    let amount = if *lizard_terminates {
                        1. + lizard_coupon
                    } else {
                        *lizard_coupon
                    };
                    pv += (survival * interval::<B>(liz, call) * df).mul_f64(n_amt * amount);
                    if *lizard_terminates {
                        (*lizard_barrier, liz)
                    } else {
                        (b, call)
                    }
                } else {
                    (b, call)
                }
            }
            AutocallPayoffKind::BermudanCallable {
                call_prices,
                coupon_barriers,
                coupon_rate,
                ad_mode,
                ..
            } => {
                if monitor_all {
                    let (miss, hit) = observe(ki_barrier);
                    q_ki += q_no_ki * hit;
                    q_no_ki *= miss;
                }
                let q_cpn = trigger(perf_k, coupon_barriers[k], eps).0;
                let cpn_disc = q_cpn.mul_f64(n_amt * (*coupon_rate)) * prefix.cum_dfs[k];
                let fit = callable_fit.expect("BermudanCallable Stage-1 fit present");

                if *ad_mode == LsmcAdMode::FullRegressionVjp {
                    pv += survival * cpn_disc;
                    if k + 1 < m && k >= fit.first_call_index {
                        let extra = fit.include_ki_feature.then_some(q_no_ki);
                        eval_poly_basis_ad(
                            fit.basis_kind,
                            fit.basis_degree,
                            &fit.multi_indices,
                            inv_fixings,
                            s_curr,
                            extra,
                            phi_buf,
                        );
                        let c_hat = match beta_vars {
                            Some(bv) => dot_ad_var(phi_buf, &bv[k]),
                            None => dot_ad_f64(phi_buf, &fit.coeffs[k]),
                        };
                        let k_call = n_amt * call_prices[k];
                        let (call, keep) = trigger(c_hat, k_call, n_amt * eps);
                        let called = survival * call;
                        for (p, x) in call_prob.iter_mut().zip(B::var_to_lanes(called)) {
                            *p += x;
                        }
                        pv += (called * prefix.cum_dfs[k]).mul_f64(k_call);
                        survival *= keep;
                    }
                } else {
                    pv += B::Var::select_ge_zero_shock(
                        B::shock_from_lanes(alive_crisp),
                        cpn_disc,
                        B::Var::zero(),
                    );
                    if k + 1 < m && k >= fit.first_call_index {
                        for i in 0..d {
                            s_arrs[i] = B::var_to_lanes(s_curr[i]);
                        }
                        let q_arr = B::var_to_lanes(q_no_ki);
                        let k_call = n_amt * call_prices[k];
                        let beta = &fit.coeffs[k];
                        let mut call_cond = [-1.0_f64; SIMD_AAD_MC_LANES];
                        for lane in 0..B::LANES {
                            if alive_crisp[lane] > 0.0 {
                                for i in 0..d {
                                    s_lane[i] = s_arrs[i][lane];
                                }
                                let extra = fit.include_ki_feature.then_some(q_arr[lane]);
                                eval_poly_basis_ad(
                                    fit.basis_kind,
                                    fit.basis_degree,
                                    &fit.multi_indices,
                                    inv_fixings,
                                    s_lane,
                                    extra,
                                    phi_f64,
                                );
                                let cont: f64 =
                                    beta.iter().zip(phi_f64.iter()).map(|(b, f)| b * f).sum();
                                if cont >= k_call {
                                    call_cond[lane] = 1.0;
                                    alive_crisp[lane] = -1.0;
                                }
                            }
                        }
                        pv += B::Var::select_ge_zero_shock(
                            B::shock_from_lanes(call_cond),
                            prefix.cum_dfs[k].mul_f64(k_call),
                            B::Var::zero(),
                        );
                    }
                }
                continue;
            }
        };
        let s = B::var_to_lanes(survival);
        let called = B::var_to_lanes(call.0);
        for lane in 0..B::LANES {
            call_prob[lane] += s[lane] * called[lane];
        }
        survival *= call.1;
        if spec.knock_in.is_some() && (monitor_all || k + 1 == m) {
            if ki_barrier >= call_barrier {
                alive_ki = survival;
                clean = B::Var::zero();
            } else {
                let ki = observe(ki_barrier);
                alive_ki = alive_ki * call.1 + clean * ki.1;
                clean *= interval::<B>(ki, call);
            }
        } else {
            clean = survival;
        }
    }

    let df = prefix.cum_dfs[m - 1];
    if callable_fit.is_some() {
        // Issuer calls use a continuation estimate rather than a performance trigger.
        let (k_in, loss) = eval_put_loss_ad(spec.knock_in.as_ref(), perf_last, q_ki, n_amt, eps);
        if is_danskin_callable {
            survival = B::Var::select_ge_zero_shock(
                B::shock_from_lanes(alive_crisp),
                B::Var::one(),
                B::Var::zero(),
            );
        }
        pv += survival * ((B::Var::from_f64(n_amt) - loss) * df);
        alive_ki = survival * k_in;
    } else {
        let bonus = match &spec.payoff {
            AutocallPayoffKind::StepDownAutocall {
                maturity_coupon, ..
            } => *maturity_coupon,
            AutocallPayoffKind::Snowball {
                coupon_annual_rate,
                maturity_bonus_rate,
                ..
            } => maturity_bonus_rate.unwrap_or(*coupon_annual_rate) * market.times[m - 1],
            _ => 0.,
        };
        let loss = spec.knock_in.as_ref().map_or_else(B::Var::zero, |ki| {
            weighted_put_loss(ki, perf_last, alive_ki, n_amt)
        });
        let redemption = survival.mul_f64(n_amt) + clean.mul_f64(n_amt * bonus) - loss;
        pv += redemption * df;
    }

    if is_danskin_callable {
        call_prob = B::var_to_lanes(survival).map(|p| 1. - p);
    }
    let ki_prob = B::var_to_lanes(alive_ki);
    (pv, call_prob, ki_prob)
}

#[allow(clippy::too_many_arguments)]
fn eval_callable_train_pullback_chunk<B: TapeBackend>(
    market: &SimdMultiAssetMarket,
    prefix: &MarketTapePrefix<B::Var>,
    spec: &SimdAutocallableSpec,
    inv_fixings: &[f64],
    fit: &CallableStage1Fit,
    coupon_barriers: &[f64],
    coupon_rate: f64,
    adj: &CallableStage1Adjoints,
    z_chunk: &[<B::Var as AdNum>::Shock],
    base_path: usize,
    valid_lanes: usize,
    s_curr: &mut [B::Var],
    phi_buf: &mut [B::Var],
) -> B::Var {
    let (d, m) = (market.num_assets(), market.num_steps());
    let n_reg = m.saturating_sub(1);
    let n_amt = spec.notional;
    let eps = spec.barrier_smoothing_eps;
    let monitor_all = spec
        .knock_in
        .as_ref()
        .is_some_and(|ki| ki.monitor_all_dates);
    let ki_barrier = spec.knock_in.as_ref().map_or(0.0, |ki| ki.barrier);

    s_curr.copy_from_slice(&prefix.spots);
    let mut q_no_ki = B::Var::one();
    let mut q_ki = B::Var::zero();
    let mut obj = B::Var::zero();
    let mut perf_last = B::Var::one();

    for k in 0..m {
        prefix.advance_step(k, &z_chunk[k * d..(k + 1) * d], s_curr);
        let perf_k = eval_autocall_perf_ad(&spec.underlying, s_curr, inv_fixings);
        perf_last = perf_k;
        if monitor_all {
            let (miss, hit) = trigger(perf_k, ki_barrier, eps);
            q_ki += q_no_ki * hit;
            q_no_ki *= miss;
        }
        let q_cpn = trigger(perf_k, coupon_barriers[k], eps).0;
        let cpn_k = q_cpn.mul_f64(n_amt * coupon_rate);
        let mut bc = [0.0_f64; SIMD_AAD_MC_LANES];
        for lane in 0..valid_lanes {
            bc[lane] = adj.bar_cpn[(base_path + lane) * m + k];
        }
        obj += cpn_k.mul_shock(B::shock_from_lanes(bc));

        if k < n_reg && k >= fit.first_call_index {
            let extra = fit.include_ki_feature.then_some(q_no_ki);
            eval_poly_basis_ad(
                fit.basis_kind,
                fit.basis_degree,
                &fit.multi_indices,
                inv_fixings,
                s_curr,
                extra,
                phi_buf,
            );
            let dot_w = dot_ad_f64(phi_buf, &adj.w_vecs[k]);
            let dot_b = dot_ad_f64(phi_buf, &fit.coeffs[k]);
            let mut cw = [0.0_f64; SIMD_AAD_MC_LANES];
            let mut cb = [0.0_f64; SIMD_AAD_MC_LANES];
            for lane in 0..valid_lanes {
                let idx = (base_path + lane) * n_reg + k;
                cw[lane] = adj.coeff_w[idx];
                cb[lane] = adj.coeff_beta[idx];
            }
            obj +=
                dot_w.mul_shock(B::shock_from_lanes(cw)) + dot_b.mul_shock(B::shock_from_lanes(cb));
        }
    }

    let (_, put_loss) = eval_put_loss_ad(spec.knock_in.as_ref(), perf_last, q_ki, n_amt, eps);
    let mut bp = [0.0_f64; SIMD_AAD_MC_LANES];
    bp[..valid_lanes].copy_from_slice(&adj.bar_put_loss[base_path..base_path + valid_lanes]);
    obj += put_loss.mul_shock(B::shock_from_lanes(bp));
    obj
}

fn run_autocallable<B: TapeBackend>(
    market: &SimdMultiAssetMarket,
    val: &ValidatedMarket,
    spec: &SimdAutocallableSpec,
    inv_fixings: &[f64],
    callable_fit: Option<&CallableStage1Fit>,
) -> Result<SimdAutocallableResult, SimdAadMcError> {
    let (d, m) = (val.d, val.m);
    let n_paths = spec.n_paths;
    let n_simd_chunks = n_paths.div_ceil(B::LANES);
    let n_reg = m.saturating_sub(1);

    let training_paths = callable_fit
        .filter(|fit| fit.first_call_index < n_reg)
        .map_or(0, |fit| fit.n_training_paths);
    let mut eval_stream =
        SimdNormalChunkStream::try_new(spec.generator, d, &market.times, n_paths, training_paths)?;

    let do_callable_vjp = callable_fit
        .is_some_and(|f| f.ad_mode == LsmcAdMode::FullRegressionVjp && f.first_call_index < n_reg);

    let mut backend = B::new_active();
    let prefix = MarketTapePrefix::build(market, val, |x| backend.input_splat(x));
    let beta_vars: Option<Vec<Vec<B::Var>>> = callable_fit.filter(|_| do_callable_vjp).map(|fit| {
        fit.coeffs
            .iter()
            .map(|r| r.iter().map(|&c| backend.input_splat(c)).collect())
            .collect()
    });

    let prefix_tape_ops = backend.set_mark();
    let mut peak_tape_ops = prefix_tape_ops;

    let mut z_chunk = vec![B::zero_shock(); m * d];
    let mut s_curr = vec![B::Var::zero(); d];
    let basis_len = callable_fit.map_or(0, |f| f.n_basis);
    let mut phi_buf = vec![B::Var::zero(); basis_len];
    let mut s_lane = vec![0.0_f64; d];
    let mut phi_f64 = vec![0.0_f64; basis_len];
    let mut stats = AntitheticStats::new(eval_stream.inner.is_antithetic());
    let mut call_prob_sum = 0.0_f64;
    let mut ki_prob_sum = 0.0_f64;
    let inv_n = 1.0 / (n_paths as f64);

    while let Some(valid) = B::next_chunk(&mut eval_stream, &mut z_chunk)? {
        let (pv_chunk, call_arr, ki_arr) = eval_autocall_chunk::<B>(
            market,
            &prefix,
            spec,
            inv_fixings,
            callable_fit,
            beta_vars.as_deref(),
            &z_chunk,
            &mut s_curr,
            &mut phi_buf,
            &mut s_lane,
            &mut phi_f64,
        );
        let pv_arr = B::var_to_lanes(pv_chunk);
        for lane in 0..valid {
            stats.push(pv_arr[lane])?;
            call_prob_sum += call_arr[lane];
            ki_prob_sum += ki_arr[lane];
        }
        backend.propagate_chunk(pv_chunk, valid, inv_n, &mut peak_tape_ops)?;
        backend.rewind_to_mark();
    }

    if let (Some(fit), Some(bvars)) = (callable_fit.filter(|_| do_callable_vjp), beta_vars.as_ref())
    {
        let AutocallPayoffKind::BermudanCallable {
            call_prices,
            coupon_barriers,
            coupon_rate,
            ..
        } = &spec.payoff
        else {
            unreachable!()
        };
        let bar_beta: Vec<Vec<f64>> = bvars
            .iter()
            .map(|r| r.iter().map(|&v| backend.read_prefix_scalar(v)).collect())
            .collect();
        let stage1_adj =
            compute_callable_stage1_adjoints(val, spec, inv_fixings, fit, call_prices, &bar_beta);

        let mut train_stream = SimdNormalChunkStream::try_new(
            spec.generator,
            d,
            &market.times,
            fit.n_training_paths,
            0,
        )?;
        let mut base_path = 0usize;
        while let Some(valid) = B::next_chunk(&mut train_stream, &mut z_chunk)? {
            let obj_chunk = eval_callable_train_pullback_chunk::<B>(
                market,
                &prefix,
                spec,
                inv_fixings,
                fit,
                coupon_barriers,
                *coupon_rate,
                &stage1_adj,
                &z_chunk,
                base_path,
                valid,
                &mut s_curr,
                &mut phi_buf,
            );
            backend.propagate_chunk(obj_chunk, valid, 1.0, &mut peak_tape_ops)?;
            backend.rewind_to_mark();
            base_path += valid;
        }
        for k in 1..m {
            backend.seed_prefix_scalar(prefix.step_dfs[k], stage1_adj.bar_step_df[k])?;
        }
    }

    let greeks = backend.finalize_greeks(&prefix)?;
    let (price, std_error) = stats.finish()?;
    let autocall_probability = call_prob_sum * inv_n;
    let knock_in_probability = ki_prob_sum * inv_n;
    if !price.is_finite()
        || !std_error.is_finite()
        || !autocall_probability.is_finite()
        || !knock_in_probability.is_finite()
    {
        return Err(SimdAadMcError::NonFiniteOutput(
            "non-finite autocallable valuation".into(),
        ));
    }

    Ok(SimdAutocallableResult {
        price,
        std_error,
        autocall_probability,
        knock_in_probability,
        greeks,
        diagnostics: SimdAadTapeDiagnostics {
            simd_lanes: B::LANES,
            n_simd_chunks,
            prefix_tape_ops,
            peak_tape_ops,
        },
    })
}

/// Engine 2: Price a multi-asset structured autocallable (`StepDownAutocall`,
/// `PhoenixMemory`, `Snowball`, `Lizard`, or `BermudanCallable`) and compute all market
/// Greeks via 8-lane `ArenaTape<F64x8>` prefix-checkpointed reverse-mode AAD.
///
/// Isolates its internal SIMD tape via [`SimdTapeScope::guard`] and
/// [`SimdTapeScope::rollback_on_err`], preserving any enclosing SIMD tape on both success
/// and error paths.
pub fn try_price_simd_aad_autocallable(
    market: &SimdMultiAssetMarket,
    spec: &SimdAutocallableSpec,
) -> Result<SimdAutocallableResult, SimdAadMcError> {
    SimdTapeScope::rollback_on_err(|| {
        let val = market.validate()?;
        let inv_fixings = spec.validate(val.d, val.m)?;
        let callable_fit = fit_stage1_bermudan_callable(market, &val, spec, &inv_fixings)?;
        let guard = SimdTapeScope::guard();
        let res = SimdTapeScope::rollback_on_err(|| {
            run_autocallable::<SimdBackend>(market, &val, spec, &inv_fixings, callable_fit.as_ref())
        });
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        res
    })
}

/// Scalar `TapeVar<f64>` prefix-checkpointed reference implementation of Engine 2
/// for exact `< 1e-12` parity verification against 8-lane `TapeVar8` SIMD AAD.
pub fn try_price_scalar_aad_autocallable(
    market: &SimdMultiAssetMarket,
    spec: &SimdAutocallableSpec,
) -> Result<SimdAutocallableResult, SimdAadMcError> {
    TapeScope::rollback_on_err(|| {
        let val = market.validate()?;
        let inv_fixings = spec.validate(val.d, val.m)?;
        let callable_fit = fit_stage1_bermudan_callable(market, &val, spec, &inv_fixings)?;
        let guard = TapeScope::guard();
        let res = TapeScope::rollback_on_err(|| {
            run_autocallable::<ScalarBackend>(
                market,
                &val,
                spec,
                &inv_fixings,
                callable_fit.as_ref(),
            )
        });
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
        res
    })
}
