//! Multilevel Monte Carlo (MLMC) Greeks for smooth and discontinuous payoffs.
//!
//! Implements Giles (2008), Giles--Szpruch (2014) antithetic Milstein coupling,
//! Burgos--Giles (2012) vibrato splitting, Giles--Haji-Ali (2019) adaptive
//! branching, and Giles (2008) Brownian-bridge midpoint coupling for continuous
//! knock-out barriers, paired with exact first-macro-step likelihood ratio
//! (LRM) scores and pathwise automatic differentiation.
//!
//! With total GBM log variance at most machine epsilon, digital risks and
//! Vibrato prices use the Gaussian limit with the grid's second-order log
//! correction. Hard indicators still sample their payoffs. The integrated
//! estimate has no sampling error, but can retain a discretization bias.
//! For deterministic Heston variance, Vibrato integrates both spot drivers.
//!
//! For GBM digitals, the identity Vega = σ T S² Gamma applies to exact
//! log-Euler. On Euler and Milstein grids the estimator integrates the first
//! Gaussian score conditional on later shocks, including the derivative of
//! each discrete multiplier. Discretely monitored Milstein barriers include
//! the derivative of the Gaussian crossing threshold.

use crate::mlmc::{
    LevelTracker, MlmcConfig, MlmcDiagnostics, MlmcError, MlmcReport, adaptive_mlmc_with_cost,
};
use crate::{
    MonteCarloMoments,
    paths::{gbm_origin, gbm_step, spot_from_log_return},
    sample_moments::{AntitheticMean, OrderedSum},
};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_math::{PhiloxRng, norm_cdf, norm_pdf, scaled_math::log_ratio};
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

const MAX_MLMC_LEVEL: usize = 16;
const MILSTEIN_FLOOR: f64 = 1e-12;
const CORR_TOL: f64 = 1e-12;
const BRANCH_BAND_SIGMA: f64 = 3.0;
const VIBRATO_SPLIT_GH_SIGMA_MAX: f64 = 0.25;
const VIBRATO_SPLIT_MC_DRAWS: usize = 8;
const BEL_C_BUDGET: f64 = 0.25;
const TINY_VOL_TOL: f64 = 1e-12;

/// Exact 5-point probabilist Gauss--Hermite quadrature nodes for `Z ~ N(0, 1)`.
const GH5_NODES: [f64; 5] = [
    -2.856_970_013_872_805_6,
    -1.355_626_179_974_266,
    0.0,
    1.355_626_179_974_266,
    2.856_970_013_872_805_6,
];

/// Exact 5-point probabilist Gauss--Hermite weights summing to `1.0` (exact to degree 9).
const GH5_WEIGHTS: [f64; 5] = [
    0.011_257_411_327_720_69,
    0.222_075_922_005_612_64,
    0.533_333_333_333_333_3,
    0.222_075_922_005_612_64,
    0.011_257_411_327_720_69,
];

/// Errors returned by MLMC Greek estimators and validators.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum MlmcGreeksError {
    #[error("invalid MLMC Greeks input: {0}")]
    InvalidInput(&'static str),
    #[error("dimension mismatch in multi-asset MLMC specification")]
    DimensionMismatch,
    #[error("correlation matrix is not symmetric positive definite")]
    NonSpdCorrelation,
    #[error("non-finite value encountered: {0}")]
    NonFinite(&'static str),
    #[error("MLMC core error: {0}")]
    Mlmc(#[from] MlmcError),
}

/// Time-stepping scheme for multi-asset GBM MLMC paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GbmScheme {
    /// Giles--Szpruch (2014) antithetic diagonal Milstein coupling (strong order 1, beta ~ 2).
    AntitheticMilstein,
    /// Exact log-Euler scheme (zero discretization error for constant-parameter GBM).
    ExactLogEuler,
    /// Euler--Maruyama scheme (strong order 0.5; useful for rate benchmarks).
    EulerMaruyama,
}

/// Greek and discontinuity-handling strategy for MLMC estimators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlmcDiscontinuousMethod {
    /// Exact pathwise Delta/Vega paired with fixed first-macro-step LRM Gamma (smooth payoffs).
    PathwiseAndFirstStepLrm,
    /// Burgos--Giles (2012) conditional Gaussian terminal expectation with 5-point Gauss--Hermite
    /// coupling over the final coarse interval and first-macro-step LRM Greeks.
    VibratoSplit,
    /// Giles--Haji-Ali (2019) adaptive antithetic branching over the final coarse interval near
    /// the strike, with exact branch work accounting and first-macro-step LRM Greeks.
    VibratoAdaptiveBranch,
    /// Unsmoothed indicator with CRN/first-macro-step LRM (baseline variance-decay benchmark).
    NaiveIndicator,
    /// Exact intra-step Brownian-bridge survival with Giles (2008) midpoint coupling, exact
    /// first-macro-step product-rule LRM Delta/Gamma (`beta >= 1.4`), and pathwise/CRN Vega.
    ///
    /// Note: on GBM continuous barriers, pathwise differentiation of fine-grid Brownian-bridge
    /// survival probabilities yields Vega variance decay rate `beta ~ 0.56 < gamma = 1`
    /// (while Price, Delta, and Gamma achieve `beta >= 1.4`).
    BrownianBridgeBarrier,
}

/// Payoff definitions supported by MLMC Greek estimators.
#[derive(Clone, Debug, PartialEq)]
pub enum MlmcPayoff<T: Real = f64> {
    EuropeanCall { strike: T },
    EuropeanPut { strike: T },
    BasketCall { strike: T },
    BasketPut { strike: T },
    ArithmeticAsianCall { strike: T },
    DigitalCall { strike: T, payout: T },
    DigitalPut { strike: T, payout: T },
    DownAndOutCall { strike: T, barrier: T },
    UpAndOutCall { strike: T, barrier: T },
    DownAndOutPut { strike: T, barrier: T },
    UpAndOutPut { strike: T, barrier: T },
}

/// Multi-asset correlated GBM specification for MLMC pricing and Greeks.
#[derive(Clone, Debug, PartialEq)]
pub struct GbmBasketMlmcSpec<T: Real = f64> {
    pub spots: Vec<T>,
    pub vols: Vec<T>,
    pub dividends: Vec<T>,
    pub weights: Vec<T>,
    /// Row-major `d x d` correlation matrix (symmetric, unit diagonal, SPD).
    pub corr: Vec<f64>,
    pub rate: T,
    pub maturity: T,
    pub base_steps: usize,
    pub scheme: GbmScheme,
}

impl<T: Real> GbmBasketMlmcSpec<T> {
    /// Construct a single-asset GBM specification.
    #[allow(clippy::too_many_arguments)]
    pub fn single_asset(
        spot: T,
        vol: T,
        dividend: T,
        rate: T,
        maturity: T,
        base_steps: usize,
        scheme: GbmScheme,
    ) -> Self {
        Self {
            spots: vec![spot],
            vols: vec![vol],
            dividends: vec![dividend],
            weights: vec![T::one()],
            corr: vec![1.0],
            rate,
            maturity,
            base_steps,
            scheme,
        }
    }
}

/// Full-truncation Heston specification (Lord--Koekkoek--Van Dijk, 2010) for MLMC.
///
/// # Vega Convention
///
/// Reported Heston `vega` is the initial-volatility sensitivity
/// `dV / d(sqrt(v0))` holding `(kappa, theta, sigma_v, rho)` fixed, so
/// `dV / dv0 = vega / (2 * sqrt(v0))` for `v0 > 0`, and `vega = 0.0` at `v0 = 0.0`.
#[derive(Clone, Debug, PartialEq)]
pub struct HestonMlmcSpec<T: Real = f64> {
    pub spot: T,
    pub rate: T,
    pub dividend: T,
    pub maturity: T,
    pub v0: T,
    pub kappa: T,
    pub theta: T,
    pub sigma_v: T,
    pub rho: T,
    pub base_steps: usize,
}

/// Target quantity for single-quantity adaptive MLMC or convergence-rate estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlmcGreekTarget {
    Price,
    Delta(usize),
    Gamma(usize),
    Vega(usize),
}

/// Scalar MLMC estimate with sampling standard error and full multilevel diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct MlmcScalarEstimate {
    pub value: f64,
    pub standard_error: f64,
    pub diagnostics: MlmcDiagnostics,
}

/// Combined MLMC price and Greek estimates with per-asset sensitivities.
#[derive(Clone, Debug, PartialEq)]
pub struct MlmcGreekEstimates {
    pub price: MlmcScalarEstimate,
    pub delta: MlmcScalarEstimate,
    pub gamma: MlmcScalarEstimate,
    pub vega: MlmcScalarEstimate,
    pub deltas: Vec<f64>,
    pub delta_ses: Vec<f64>,
    pub gammas: Vec<f64>,
    pub gamma_ses: Vec<f64>,
    pub vegas: Vec<f64>,
    pub vega_ses: Vec<f64>,
    pub total_work: f64,
}

/// Per-level pilot statistics and telescoping verification diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct MlmcLevelRateStats {
    pub level: usize,
    pub samples: usize,
    pub mean: f64,
    pub mean_se: f64,
    /// Sample variance of the correction, which may round to zero even
    /// when `mean_se` is positive. The rate fit uses the latter in this case.
    pub variance: f64,
    pub cost: f64,
    pub fine_mean: f64,
    pub coarse_mean: f64,
    pub shared_telescoping_residual: f64,
    pub indep_diff_mean: f64,
    pub indep_telescoping_se: f64,
}

/// OLS-estimated MLMC convergence rates (`alpha`, `beta`, `gamma`) and telescoping checks.
#[derive(Clone, Debug, PartialEq)]
pub struct MlmcRateReport {
    pub levels: Vec<MlmcLevelRateStats>,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
}

/// Fixed per-level sample counts for deterministic `<T: Real>` pathwise AD MLMC pricing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlmcFixedAllocation {
    pub samples_per_level: Vec<usize>,
    pub seed: u64,
}

// ---------------------------------------------------------------------------
// Deterministic RNG and correlation helpers
// ---------------------------------------------------------------------------

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn derive_path_key(seed: u64, level: usize, sample_idx: usize, domain: u64) -> u64 {
    let mut h = splitmix64(seed ^ domain);
    h = splitmix64(h.wrapping_add((level as u64).wrapping_mul(0x517c_c1b7_2722_0a95)));
    splitmix64(h.wrapping_add(sample_idx as u64))
}

struct PhiloxNormalCursor {
    rng: PhiloxRng,
    stream: u64,
    draw: u64,
    buf: [f64; 4],
}

impl PhiloxNormalCursor {
    #[inline]
    fn new(key: u64, stream: u64) -> Self {
        Self {
            rng: PhiloxRng::new(key),
            stream,
            draw: 0,
            buf: [0.0; 4],
        }
    }

    #[inline]
    fn next_normal(&mut self) -> f64 {
        let lane = (self.draw % 4) as usize;
        if lane == 0 {
            debug_assert!(self.draw / 4 <= u64::from(u32::MAX));
            self.buf = self.rng.normal4(self.stream, (self.draw / 4) as u32);
        }
        self.draw += 1;
        self.buf[lane]
    }
}

#[derive(Clone, Debug)]
struct ValidatedCorr {
    dim: usize,
    /// Lower-triangular Cholesky factor `L` (`L L^T = corr`), row-major `d x d`.
    chol_l: Vec<f64>,
    /// Diagonal entries `(corr^{-1})_{ii}` for exact multi-asset LRM Gamma weights.
    inv_diag: Vec<f64>,
}

impl ValidatedCorr {
    fn from_row_major(corr: &[f64], d: usize) -> Result<Self, MlmcGreeksError> {
        if d.checked_mul(d) != Some(corr.len()) {
            return Err(MlmcGreeksError::DimensionMismatch);
        }
        for &c in corr {
            if !c.is_finite() {
                return Err(MlmcGreeksError::NonFinite("correlation matrix entry"));
            }
        }
        for i in 0..d {
            if (corr[i * d + i] - 1.0).abs() > CORR_TOL {
                return Err(MlmcGreeksError::NonSpdCorrelation);
            }
            for j in (i + 1)..d {
                if (corr[i * d + j] - corr[j * d + i]).abs() > CORR_TOL {
                    return Err(MlmcGreeksError::NonSpdCorrelation);
                }
            }
        }
        let mut l = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..i {
                let mut sum = corr[i * d + j];
                for p in 0..j {
                    sum -= l[i * d + p] * l[j * d + p];
                }
                l[i * d + j] = sum / l[j * d + j];
            }
            let mut diag = corr[i * d + i];
            for p in 0..i {
                let v = l[i * d + p];
                diag -= v * v;
            }
            if !diag.is_finite() || diag <= CORR_TOL {
                return Err(MlmcGreeksError::NonSpdCorrelation);
            }
            l[i * d + i] = diag.sqrt();
        }
        // Invert L column-by-column to obtain (Sigma^{-1})_{ii} = sum_{k >= i} (L^{-1})_{k, i}^2.
        let mut inv_diag = vec![0.0_f64; d];
        let mut col = vec![0.0_f64; d];
        for i in 0..d {
            col.fill(0.0);
            col[i] = 1.0 / l[i * d + i];
            let mut sq_sum = col[i] * col[i];
            for k in (i + 1)..d {
                let mut s = 0.0;
                for p in i..k {
                    s += l[k * d + p] * col[p];
                }
                let val = -s / l[k * d + k];
                col[k] = val;
                sq_sum += val * val;
            }
            inv_diag[i] = sq_sum;
        }
        Ok(Self {
            dim: d,
            chol_l: l,
            inv_diag,
        })
    }

    /// Compute `out = scale * L * z`.
    #[inline]
    fn correlate_scaled(&self, z: &[f64], scale: f64, out: &mut [f64]) {
        let d = self.dim;
        for (i, dst) in out.iter_mut().enumerate().take(d) {
            let row = i * d;
            let mut s = 0.0;
            for (j, &zj) in z.iter().enumerate().take(i + 1) {
                s += self.chol_l[row + j] * zj;
            }
            *dst = scale * s;
        }
    }

    /// Solve `L^T eta = z` by backward substitution.
    #[inline]
    fn solve_lt(&self, z: &[f64], eta: &mut [f64]) {
        let d = self.dim;
        for i in (0..d).rev() {
            let mut s = z[i];
            for k in (i + 1)..d {
                s -= self.chol_l[k * d + i] * eta[k];
            }
            eta[i] = s / self.chol_l[i * d + i];
        }
    }
}

// ---------------------------------------------------------------------------
// Input validation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PayoffFamily {
    European,
    Basket,
    Asian,
    Digital,
    Barrier,
}

fn payoff_family<T: Real>(payoff: &MlmcPayoff<T>) -> PayoffFamily {
    match payoff {
        MlmcPayoff::EuropeanCall { .. } | MlmcPayoff::EuropeanPut { .. } => PayoffFamily::European,
        MlmcPayoff::BasketCall { .. } | MlmcPayoff::BasketPut { .. } => PayoffFamily::Basket,
        MlmcPayoff::ArithmeticAsianCall { .. } => PayoffFamily::Asian,
        MlmcPayoff::DigitalCall { .. } | MlmcPayoff::DigitalPut { .. } => PayoffFamily::Digital,
        MlmcPayoff::DownAndOutCall { .. }
        | MlmcPayoff::UpAndOutCall { .. }
        | MlmcPayoff::DownAndOutPut { .. }
        | MlmcPayoff::UpAndOutPut { .. } => PayoffFamily::Barrier,
    }
}

fn check_finite_pos(v: f64, name: &'static str, msg: &'static str) -> Result<(), MlmcGreeksError> {
    if !v.is_finite() {
        Err(MlmcGreeksError::NonFinite(name))
    } else if v <= 0.0 {
        Err(MlmcGreeksError::InvalidInput(msg))
    } else {
        Ok(())
    }
}

fn check_real_finite<T: Real>(v: T, name: &'static str) -> Result<(), MlmcGreeksError> {
    if !v.all_lanes_finite() {
        Err(MlmcGreeksError::NonFinite(name))
    } else {
        Ok(())
    }
}

fn check_real_finite_pos<T: Real>(
    v: T,
    name: &'static str,
    msg: &'static str,
) -> Result<(), MlmcGreeksError> {
    check_real_finite(v, name)?;
    if v.val() <= 0.0 {
        Err(MlmcGreeksError::InvalidInput(msg))
    } else {
        Ok(())
    }
}

fn validate_mlmc_config(cfg: &MlmcConfig) -> Result<(), MlmcGreeksError> {
    check_finite_pos(cfg.tolerance, "tolerance", "tolerance must be positive")?;
    if cfg.max_level == 0 || cfg.max_level > MAX_MLMC_LEVEL {
        return Err(MlmcGreeksError::InvalidInput("max_level must be in 1..=16"));
    }
    if cfg.min_samples == 0 {
        return Err(MlmcGreeksError::InvalidInput("min_samples must be >= 1"));
    }
    Ok(())
}

fn validate_payoff_and_method<T: Real>(
    dim: usize,
    payoff: &MlmcPayoff<T>,
    method: MlmcDiscontinuousMethod,
) -> Result<(), MlmcGreeksError> {
    if payoff_family(payoff) != PayoffFamily::Basket && dim != 1 {
        return Err(MlmcGreeksError::DimensionMismatch);
    }
    match payoff {
        MlmcPayoff::EuropeanCall { strike }
        | MlmcPayoff::EuropeanPut { strike }
        | MlmcPayoff::BasketCall { strike }
        | MlmcPayoff::BasketPut { strike }
        | MlmcPayoff::ArithmeticAsianCall { strike } => {
            check_real_finite_pos(*strike, "strike", "strike must be positive")?;
            if method != MlmcDiscontinuousMethod::PathwiseAndFirstStepLrm {
                return Err(MlmcGreeksError::InvalidInput(
                    "smooth payoffs require PathwiseAndFirstStepLrm",
                ));
            }
        }
        MlmcPayoff::DigitalCall { strike, payout } | MlmcPayoff::DigitalPut { strike, payout } => {
            check_real_finite_pos(*strike, "strike", "strike must be positive")?;
            check_real_finite_pos(*payout, "payout", "digital payout must be positive")?;
            if !matches!(
                method,
                MlmcDiscontinuousMethod::VibratoSplit
                    | MlmcDiscontinuousMethod::VibratoAdaptiveBranch
                    | MlmcDiscontinuousMethod::NaiveIndicator
            ) {
                return Err(MlmcGreeksError::InvalidInput(
                    "digital payoffs require VibratoSplit, VibratoAdaptiveBranch, or NaiveIndicator",
                ));
            }
        }
        MlmcPayoff::DownAndOutCall { strike, barrier }
        | MlmcPayoff::UpAndOutCall { strike, barrier }
        | MlmcPayoff::DownAndOutPut { strike, barrier }
        | MlmcPayoff::UpAndOutPut { strike, barrier } => {
            check_real_finite_pos(*strike, "strike", "strike must be positive")?;
            check_real_finite_pos(*barrier, "barrier", "barrier must be positive")?;
            if !matches!(
                method,
                MlmcDiscontinuousMethod::BrownianBridgeBarrier
                    | MlmcDiscontinuousMethod::NaiveIndicator
            ) {
                return Err(MlmcGreeksError::InvalidInput(
                    "barrier payoffs require BrownianBridgeBarrier or NaiveIndicator",
                ));
            }
        }
    }
    Ok(())
}

fn validate_path_size(
    base_steps: usize,
    factors: usize,
    max_level: usize,
) -> Result<(), MlmcGreeksError> {
    if base_steps < 2 || max_level > MAX_MLMC_LEVEL {
        return Err(MlmcGreeksError::InvalidInput(
            "base_steps must be >= 2 and max_level <= 16",
        ));
    }
    // Each zero-based Philox block supplies four normals. A coupled sample
    // performs at most five updates per coarse step and factor.
    let draws = base_steps
        .checked_mul(1usize << max_level)
        .and_then(|n| n.checked_mul(factors));
    if draws.is_none_or(|n| {
        n.saturating_sub(1) / 4 > u32::MAX as usize || (max_level > 0 && n / 2 > usize::MAX / 5)
    }) {
        return Err(MlmcGreeksError::InvalidInput(
            "refined MLMC path exceeds the generator or work counter range",
        ));
    }
    Ok(())
}

fn validate_gbm_spec<T: Real>(
    spec: &GbmBasketMlmcSpec<T>,
    payoff: &MlmcPayoff<T>,
    method: MlmcDiscontinuousMethod,
    max_level: usize,
) -> Result<ValidatedCorr, MlmcGreeksError> {
    let d = spec.spots.len();
    if d == 0 {
        return Err(MlmcGreeksError::InvalidInput("spots must be non-empty"));
    }
    if spec.vols.len() != d || spec.dividends.len() != d || spec.weights.len() != d {
        return Err(MlmcGreeksError::DimensionMismatch);
    }
    validate_path_size(spec.base_steps, d, max_level)?;
    check_real_finite(spec.rate, "rate")?;
    check_real_finite_pos(spec.maturity, "maturity", "maturity must be positive")?;
    let mut weight_sum = 0.0_f64;
    for i in 0..d {
        check_real_finite_pos(spec.spots[i], "spot", "spots must be positive")?;
        check_real_finite_pos(spec.vols[i], "volatility", "vols must be positive")?;
        check_real_finite(spec.dividends[i], "dividend")?;
        check_real_finite(spec.weights[i], "weight")?;
        let w = spec.weights[i].val();
        if w < 0.0 {
            return Err(MlmcGreeksError::InvalidInput(
                "basket weights must be non-negative",
            ));
        }
        weight_sum += w;
    }
    if payoff_family(payoff) == PayoffFamily::Basket && weight_sum <= 0.0 {
        return Err(MlmcGreeksError::InvalidInput(
            "basket weights must have positive sum",
        ));
    }
    let corr = ValidatedCorr::from_row_major(&spec.corr, d)?;
    validate_payoff_and_method(d, payoff, method)?;
    Ok(corr)
}

fn validate_heston_spec<T: Real>(
    spec: &HestonMlmcSpec<T>,
    payoff: &MlmcPayoff<T>,
    method: MlmcDiscontinuousMethod,
    max_level: usize,
) -> Result<(), MlmcGreeksError> {
    // Variance-conditioned digitals only draw the variance driver.
    let factors = match method {
        MlmcDiscontinuousMethod::VibratoSplit | MlmcDiscontinuousMethod::VibratoAdaptiveBranch => 1,
        _ => 2,
    };
    validate_path_size(spec.base_steps, factors, max_level)?;
    for (v, name) in [
        (spec.spot, "spot"),
        (spec.rate, "rate"),
        (spec.dividend, "dividend"),
        (spec.maturity, "maturity"),
        (spec.v0, "v0"),
        (spec.kappa, "kappa"),
        (spec.theta, "theta"),
        (spec.sigma_v, "sigma_v"),
        (spec.rho, "rho"),
    ] {
        check_real_finite(v, name)?;
    }
    if spec.spot.val() <= 0.0 {
        return Err(MlmcGreeksError::InvalidInput("spot must be positive"));
    }
    if spec.maturity.val() <= 0.0 {
        return Err(MlmcGreeksError::InvalidInput("maturity must be positive"));
    }
    if spec.v0.val() < 0.0
        || spec.kappa.val() < 0.0
        || spec.theta.val() < 0.0
        || spec.sigma_v.val() < 0.0
    {
        return Err(MlmcGreeksError::InvalidInput(
            "Heston variance parameters (v0, kappa, theta, sigma_v) must be non-negative",
        ));
    }
    if spec.rho.val().abs() >= 1.0 {
        return Err(MlmcGreeksError::InvalidInput(
            "Heston correlation rho must satisfy |rho| < 1",
        ));
    }
    if matches!(
        payoff,
        MlmcPayoff::BasketCall { .. } | MlmcPayoff::BasketPut { .. }
    ) {
        return Err(MlmcGreeksError::InvalidInput(
            "Heston MLMC supports 1D payoffs only",
        ));
    }
    validate_payoff_and_method(1, payoff, method)
}

// ---------------------------------------------------------------------------
// Step, barrier, and LRM primitives
// ---------------------------------------------------------------------------

#[inline]
fn gbm_step_f64(
    s: f64,
    ds_dsigma: f64,
    r_minus_q: f64,
    sigma: f64,
    h: f64,
    dw: f64,
    scheme: GbmScheme,
) -> (f64, f64) {
    match scheme {
        GbmScheme::ExactLogEuler => {
            let expo = (r_minus_q - 0.5 * sigma * sigma) * h + sigma * dw;
            let (s_next, ds_grown) = if expo.abs() <= 700. {
                let mult = expo.exp();
                (s * mult, ds_dsigma * mult)
            } else {
                (
                    spot_from_log_return(s, expo),
                    spot_from_log_return(ds_dsigma, expo),
                )
            };
            let ds_next = ds_grown + s_next * (dw - sigma * h);
            (s_next, ds_next)
        }
        GbmScheme::AntitheticMilstein => {
            let mult = 1.0 + r_minus_q * h + sigma * dw + 0.5 * sigma * sigma * (dw * dw - h);
            if mult <= MILSTEIN_FLOOR {
                (s * MILSTEIN_FLOOR, ds_dsigma * MILSTEIN_FLOOR)
            } else {
                let dmult = dw + sigma * (dw * dw - h);
                (s * mult, ds_dsigma * mult + s * dmult)
            }
        }
        GbmScheme::EulerMaruyama => {
            let mult = 1.0 + r_minus_q * h + sigma * dw;
            if mult <= MILSTEIN_FLOOR {
                (s * MILSTEIN_FLOOR, ds_dsigma * MILSTEIN_FLOOR)
            } else {
                (s * mult, ds_dsigma * mult + s * dw)
            }
        }
    }
}

#[inline]
fn midpoint<T: Real>(a: T, b: T) -> T {
    let pair = a + b;
    if pair.all_lanes_finite() {
        pair * 0.5
    } else {
        a * 0.5 + b * 0.5
    }
}

#[inline]
fn gbm_step_real<T: Real>(s: T, r_minus_q: T, sigma: T, h: T, dw: T, scheme: GbmScheme) -> T {
    if s.val() == 0.0 {
        return T::zero();
    }
    match scheme {
        GbmScheme::ExactLogEuler => {
            let expo = (r_minus_q - sigma * sigma * 0.5) * h + sigma * dw;
            spot_from_log_return(s, expo)
        }
        GbmScheme::AntitheticMilstein => {
            let mult = T::one() + r_minus_q * h + sigma * dw + sigma * sigma * (dw * dw - h) * 0.5;
            if mult.val() <= MILSTEIN_FLOOR {
                s * MILSTEIN_FLOOR
            } else {
                s * mult
            }
        }
        GbmScheme::EulerMaruyama => {
            let mult = T::one() + r_minus_q * h + sigma * dw;
            if mult.val() <= MILSTEIN_FLOOR {
                s * MILSTEIN_FLOOR
            } else {
                s * mult
            }
        }
    }
}

// A rounded level can equal the strike on both signs of a nonzero move.
// Keep the displacement from spot on narrow one-asset terminal paths.
fn terminal_origin<T: Real>(spec: &GbmBasketMlmcSpec<T>, strike: T) -> T {
    let t = spec.maturity.val();
    gbm_origin(
        spec.spots[0],
        strike,
        (spec.rate.val() - spec.dividends[0].val()) * t,
        spec.vols[0].val() * t.sqrt(),
        1,
    )
}

// Subtract the initial basket in one reduction, before introducing the
// small path displacements. The same calculation retains active weights.
fn shifted_strike<T: Real>(spec: &GbmBasketMlmcSpec<T>, strike: T, basket: bool) -> Option<T> {
    if !basket {
        let origin = terminal_origin(spec, strike);
        return (origin.val() != 0.).then(|| strike - origin);
    }
    let t = spec.maturity.val();
    if spec.vols.iter().zip(&spec.dividends).any(|(v, q)| {
        !crate::paths::small_gbm_moves((spec.rate.val() - q.val()) * t, v.val() * t.sqrt(), 1)
    }) {
        return None;
    }
    let mut terms = Vec::with_capacity(spec.spots.len() + 1);
    terms.push((ql_ad::ScaledJetCoeff::from_f64(1.), [strike, T::one()]));
    for (&s, &w) in spec.spots.iter().zip(&spec.weights) {
        terms.push((ql_ad::ScaledJetCoeff::from_f64(-1.), [s, w]));
    }
    Some(ql_ad::sum_products(&terms))
}

fn terminal_step<T: Real>(s: T, origin: T, rq: T, sig: T, h: T, dw: T, scheme: GbmScheme) -> T {
    if origin.val() == 0. {
        return gbm_step_real(s, rq, sig, h, dw, scheme);
    }
    let change = match scheme {
        GbmScheme::ExactLogEuler => {
            return gbm_step(s, (rq - sig * sig * 0.5) * h + sig * dw, origin);
        }
        GbmScheme::EulerMaruyama => rq * h + sig * dw,
        GbmScheme::AntitheticMilstein => rq * h + sig * dw + sig * sig * (dw * dw - h) * 0.5,
    };
    s + (origin + s) * change
}

// Keep the sampled path arithmetic where the ordinary ratio is
// well-resolved. Near equality or extreme scales need the shared log ratio.
#[inline]
fn path_log_ratio<T: Real>(num: T, den: T) -> T {
    let (a, b) = (num.val(), den.val());
    if (a - b).abs() <= f64::EPSILON.sqrt() * b || a.min(b) < 1e-50 || a.max(b) > 1e50 {
        log_ratio(num, den)
    } else {
        (num / den).ln()
    }
}

#[inline]
fn bridge_probabilities<T: Real>(expo: T) -> (T, T) {
    let hit = (-expo).exp();
    let survive = if expo.val() < f64::EPSILON.sqrt() {
        -(-expo).exp_m1()
    } else {
        T::one() - hit
    };
    (survive, hit)
}

#[inline]
fn barrier_alive(s: f64, barrier: f64, is_down: bool) -> bool {
    if is_down { s > barrier } else { s < barrier }
}

/// Intra-step Brownian-bridge survival probability `p_surv` and dimensionless spot-scaled
/// derivatives `(p, s0 * dp/ds0, s0^2 * d2p/ds0^2)` holding `s1` fixed.
#[inline]
fn barrier_bridge_s0_log_derivs(
    s0: f64,
    s1: f64,
    barrier: f64,
    sigma: f64,
    h: f64,
    is_down: bool,
) -> (f64, f64, f64) {
    if !barrier_alive(s0, barrier, is_down) || !barrier_alive(s1, barrier, is_down) {
        return (0.0, 0.0, 0.0);
    }
    if s0 <= 0.0 || s1 <= 0.0 {
        return (1.0, 0.0, 0.0);
    }
    let u = path_log_ratio(s0, barrier);
    let v = path_log_ratio(s1, barrier);
    let var = sigma * sigma * h;
    if var <= 0.0 {
        return (1.0, 0.0, 0.0);
    }
    let expo = 2.0 * u * v / var;
    if !expo.is_finite() || expo > 700.0 {
        return (1.0, 0.0, 0.0);
    }
    let a = 2.0 * v / var;
    if !a.is_finite() {
        return (1.0, 0.0, 0.0);
    }
    let (p, e) = bridge_probabilities(expo);
    let dp_log = a * e;
    let d2p_log = -dp_log * (1.0 + a);
    (p, dp_log, d2p_log)
}

/// Intra-step Brownian-bridge survival probability `p_surv` and its pathwise derivative w.r.t.
/// constant volatility `sigma`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn barrier_bridge_sigma_deriv(
    sa: f64,
    dsa: f64,
    sb: f64,
    dsb: f64,
    barrier: f64,
    sigma: f64,
    h: f64,
    is_down: bool,
) -> (f64, f64) {
    if !barrier_alive(sa, barrier, is_down) || !barrier_alive(sb, barrier, is_down) {
        return (0.0, 0.0);
    }
    if sa <= 0.0 || sb <= 0.0 {
        return (1.0, 0.0);
    }
    let u = path_log_ratio(sa, barrier);
    let v = path_log_ratio(sb, barrier);
    let var = sigma * sigma * h;
    if var <= 0.0 {
        return (1.0, 0.0);
    }
    let expo = 2.0 * u * v / var;
    if !expo.is_finite() || expo > 700.0 {
        return (1.0, 0.0);
    }
    let (p, e) = bridge_probabilities(expo);
    let du = dsa / sa;
    let dv = dsb / sb;
    let dexpo = (2.0 * (du * v + u * dv)) / var - (2.0 * expo / sigma);
    let dp = if dexpo.is_finite() { e * dexpo } else { 0.0 };
    (p, dp)
}

/// Intra-step Brownian-bridge survival probability in log-spot coordinates with local variance `var`.
#[inline]
fn barrier_bridge_ln_var(ln_sa: f64, ln_sb: f64, ln_barrier: f64, var: f64, is_down: bool) -> f64 {
    let alive_a = if is_down {
        ln_sa > ln_barrier
    } else {
        ln_sa < ln_barrier
    };
    let alive_b = if is_down {
        ln_sb > ln_barrier
    } else {
        ln_sb < ln_barrier
    };
    if !alive_a || !alive_b {
        return 0.0;
    }
    if var <= 0. {
        return 1.0;
    }
    let u = ln_sa - ln_barrier;
    let v = ln_sb - ln_barrier;
    let expo = 2.0 * u * v / var;
    if !expo.is_finite() || expo > 700.0 {
        return 1.0;
    }
    bridge_probabilities(expo).0
}

/// Intra-step Brownian-bridge survival probability and its tangent derivative in log-spot
/// coordinates with local variance `(var, dvar)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn barrier_bridge_ln_var_deriv(
    ln_sa: f64,
    dln_sa: f64,
    ln_sb: f64,
    dln_sb: f64,
    ln_barrier: f64,
    var: f64,
    dvar: f64,
    is_down: bool,
) -> (f64, f64) {
    let alive_a = if is_down {
        ln_sa > ln_barrier
    } else {
        ln_sa < ln_barrier
    };
    let alive_b = if is_down {
        ln_sb > ln_barrier
    } else {
        ln_sb < ln_barrier
    };
    if !alive_a || !alive_b {
        return (0.0, 0.0);
    }
    if var <= 0. {
        return (1.0, 0.0);
    }
    let u = ln_sa - ln_barrier;
    let v = ln_sb - ln_barrier;
    let expo = 2.0 * u * v / var;
    if !expo.is_finite() || expo > 700.0 {
        return (1.0, 0.0);
    }
    let (p, e) = bridge_probabilities(expo);
    let dexpo = (2.0 * (dln_sa * v + u * dln_sb) - expo * dvar) / var;
    let dp = if dexpo.is_finite() { e * dexpo } else { 0.0 };
    (p, dp)
}

#[inline]
fn barrier_bridge_real<T: Real>(sa: T, sb: T, barrier: T, sigma: T, h: T, is_down: bool) -> T {
    if !barrier_alive(sa.val(), barrier.val(), is_down)
        || !barrier_alive(sb.val(), barrier.val(), is_down)
    {
        return T::zero();
    }
    if sa.val() <= 0.0 || sb.val() <= 0.0 {
        return T::one();
    }
    let var = sigma * sigma * h;
    if var.val() <= 0.0 {
        return T::one();
    }
    let u = path_log_ratio(sa, barrier);
    let v = path_log_ratio(sb, barrier);
    let expo = (u * v * 2.0) / var;
    if !expo.val().is_finite() || expo.val() > 700.0 {
        return T::one();
    }
    bridge_probabilities(expo).0
}

#[inline]
fn digital_d(s: f64, strike: f64, r_minus_q: f64, sigma: f64, h: f64) -> f64 {
    if s <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let num = path_log_ratio(s, strike) + (r_minus_q - 0.5 * sigma * sigma) * h;
    let sd = sigma * h.sqrt();
    if sd <= 0.0 {
        if num >= 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        num / sd
    }
}

#[inline]
fn digital_d_real<T: Real>(s: T, strike: T, r_minus_q: T, sigma: T, h: T) -> T {
    let log_ratio = path_log_ratio(s, strike);
    (log_ratio + (r_minus_q - sigma * sigma * 0.5) * h) / (sigma * h.sqrt())
}

#[inline]
fn digital_prob_real<T: Real>(s: T, strike: T, r_minus_q: T, sigma: T, h: T, dir: f64) -> T {
    if s.val() <= 0.0 {
        return if dir > 0.0 { T::zero() } else { T::one() };
    }
    (digital_d_real(s, strike, r_minus_q, sigma, h) * dir).norm_cdf()
}

fn vibrato_digital<T: Real>(
    payoff: &MlmcPayoff<T>,
    method: MlmcDiscontinuousMethod,
) -> Option<(T, T, f64)> {
    if !matches!(
        method,
        MlmcDiscontinuousMethod::VibratoSplit | MlmcDiscontinuousMethod::VibratoAdaptiveBranch
    ) {
        return None;
    }
    digital_terms(payoff)
}

fn digital_terms<T: Real>(payoff: &MlmcPayoff<T>) -> Option<(T, T, f64)> {
    match *payoff {
        MlmcPayoff::DigitalCall { strike, payout } => Some((strike, payout, 1.)),
        MlmcPayoff::DigitalPut { strike, payout } => Some((strike, payout, -1.)),
        _ => None,
    }
}

struct DigitalLaw<T> {
    log_forward: T,
    shape: T,
    sd: T,
    cash: T,
    dir: f64,
}

impl<T: Real> DigitalLaw<T> {
    fn price(&self) -> T {
        let m = self.log_forward.val();
        let sd = self.sd.val();
        if sd == 0. || (m / sd).is_infinite() {
            return if self.dir * m > 0. {
                self.cash
            } else {
                T::zero()
            };
        }
        let d2 = self.log_forward / self.sd - self.sd * 0.5;
        let d = if d2.val().abs() < 40. {
            d2 + self.shape * self.sd * (d2 * d2 - 1.)
        } else {
            d2
        };
        self.cash * (d * self.dir).norm_cdf()
    }
}

impl DigitalLaw<f64> {
    fn greeks(&self, spot: f64, d_sd: f64) -> (f64, f64, f64, f64) {
        let shape = self.shape;
        let p = self.price();
        if self.sd == 0. {
            return (p, 0., 0., 0.);
        }
        let z = self.log_forward / self.sd;
        let d2 = z - 0.5 * self.sd;
        if d2.abs() >= 40. {
            return (p, 0., 0., 0.);
        }
        let d = d2 + shape * self.sd * (d2 * d2 - 1.);
        let density = self.dir * self.cash * norm_pdf(d);
        if density == 0. {
            return (p, 0., 0., 0.);
        }
        let d1_over_sd = z / self.sd + 0.5;
        let delta = (density / spot) / self.sd;
        if shape != 0. {
            let slope = 1. + 2. * shape * self.sd * d2;
            let curvature = 2. * shape - slope - d / self.sd * slope * slope;
            let tangent = shape * (d2 * d2 - 1.) - slope * d1_over_sd;
            return (
                p,
                delta * slope,
                delta * curvature / spot,
                density * tangent * d_sd,
            );
        }
        (
            p,
            delta,
            -delta * d1_over_sd / spot,
            -density * d1_over_sd * d_sd,
        )
    }
}

// For a discrete multiplier a + sigma sqrt(h) Z + m sigma² h (Z²-1)/2,
// m = 0 for Euler and 1 for Milstein. The centered quadratic log term is
// sigma² h (m a - 1) (Z²-1)/(2 a²). Conditional on the standardized linear
// sum D at exercise, E[Z²-1 | D] = h (D²-1)/(a² V), V the sum of h/a².
// This term survives in ATM Vega and Gamma as volatility tends to zero.
fn narrow_gbm_digital<T: Real>(
    spec: &GbmBasketMlmcSpec<T>,
    payoff: &MlmcPayoff<T>,
    method: MlmcDiscontinuousMethod,
    level: usize,
) -> Option<(DigitalLaw<T>, T)> {
    let (strike, payout, dir) = digital_terms(payoff)?;
    let t = spec.maturity;
    // Choose the branch before recording AD operations. The discrete
    // expansion needs positive gross factors away from the floor.
    let discrete = spec.scheme != GbmScheme::ExactLogEuler;
    let base_carry =
        (spec.rate.val() - spec.dividends[0].val()) * (t.val() / spec.base_steps as f64);
    if spec.vols[0].val() * t.val().sqrt() > f64::EPSILON.sqrt()
        || (discrete && base_carry.abs() > 0.5)
    {
        return None;
    }
    let carry = spec.rate - spec.dividends[0];
    let mut m = carry.mul_add(t, log_ratio(spec.spots[0], strike));
    let mut v = t;
    let mut shape = T::zero();
    if discrete {
        let h = t / (spec.base_steps << level) as f64;
        let n = (((spec.base_steps - 1) << level)
            - usize::from(method != MlmcDiscontinuousMethod::NaiveIndicator))
            as f64;
        let x = carry * h;
        let a = T::one() + x;
        let variance = h / a / a;
        v += (variance - h) * n;
        let correction = if x.val().abs() < f64::EPSILON.sqrt() {
            x * x * (x / 3. - 0.5)
        } else {
            x.ln_1p() - x
        };
        m += correction * n;
        let fraction = variance / v;
        let curvature = if spec.scheme == GbmScheme::EulerMaruyama {
            -T::one()
        } else {
            x
        };
        shape = curvature * (0.5 * n) * fraction * fraction;
    }
    let root = v.sqrt();
    Some((
        DigitalLaw {
            log_forward: m,
            shape,
            sd: spec.vols[0] * root,
            cash: payout * (-spec.rate * t).exp(),
            dir,
        },
        root,
    ))
}

// ---------------------------------------------------------------------------
// Coupled GBM sample evaluation (f64)
// ---------------------------------------------------------------------------

struct CoupledSample {
    fine_price: f64,
    fine_deltas: Vec<f64>,
    fine_gammas: Vec<f64>,
    fine_vegas: Vec<f64>,
    coarse_price: f64,
    coarse_deltas: Vec<f64>,
    coarse_gammas: Vec<f64>,
    coarse_vegas: Vec<f64>,
    work: f64,
}

impl CoupledSample {
    fn zeros(dim: usize) -> Self {
        Self {
            fine_price: 0.0,
            fine_deltas: vec![0.0; dim],
            fine_gammas: vec![0.0; dim],
            fine_vegas: vec![0.0; dim],
            coarse_price: 0.0,
            coarse_deltas: vec![0.0; dim],
            coarse_gammas: vec![0.0; dim],
            coarse_vegas: vec![0.0; dim],
            work: 0.0,
        }
    }

    #[inline]
    fn add_scaled(&mut self, other: &Self, w: f64) {
        self.fine_price += w * other.fine_price;
        self.coarse_price += w * other.coarse_price;
        for i in 0..self.fine_deltas.len() {
            self.fine_deltas[i] += w * other.fine_deltas[i];
            self.coarse_deltas[i] += w * other.coarse_deltas[i];
            self.fine_gammas[i] += w * other.fine_gammas[i];
            self.coarse_gammas[i] += w * other.coarse_gammas[i];
            self.fine_vegas[i] += w * other.fine_vegas[i];
            self.coarse_vegas[i] += w * other.coarse_vegas[i];
        }
        self.work += other.work;
    }

    #[inline]
    fn target_pair(&self, target: MlmcGreekTarget) -> (f64, f64) {
        match target {
            MlmcGreekTarget::Price => (self.fine_price, self.coarse_price),
            MlmcGreekTarget::Delta(i) => (self.fine_deltas[i], self.coarse_deltas[i]),
            MlmcGreekTarget::Gamma(i) => (self.fine_gammas[i], self.coarse_gammas[i]),
            MlmcGreekTarget::Vega(i) => (self.fine_vegas[i], self.coarse_vegas[i]),
        }
    }
    #[inline]
    fn set_1d(&mut self, fine: (f64, f64, f64, f64), coarse: (f64, f64, f64, f64), work: f64) {
        (
            self.fine_price,
            self.fine_deltas[0],
            self.fine_gammas[0],
            self.fine_vegas[0],
        ) = fine;
        (
            self.coarse_price,
            self.coarse_deltas[0],
            self.coarse_gammas[0],
            self.coarse_vegas[0],
        ) = coarse;
        self.work = work;
    }
}

/// Evaluate one coupled MLMC sample for GBM.
///
/// Level 0 uses a sign-antithetic pair `(+W, -W)` for low base variance; levels `l >= 1`
/// use pure Giles--Szpruch antithetic swap `(dW_1, dW_2) <-> (dW_2, dW_1)` without extra
/// sign pairing (which preserves exact telescoping and avoids ATM parity cancellation distortion).
fn eval_gbm_coupled_sample(
    spec: &GbmBasketMlmcSpec<f64>,
    corr: &ValidatedCorr,
    payoff: &MlmcPayoff<f64>,
    method: MlmcDiscontinuousMethod,
    level: usize,
    path_key: u64,
) -> CoupledSample {
    let dim = corr.dim;
    let narrow = |l| {
        let (law, root) = narrow_gbm_digital(spec, payoff, method, l)?;
        Some(law.greeks(spec.spots[0], root))
    };
    let integrated = narrow(level);
    let sampled = integrated.is_none() || method == MlmcDiscontinuousMethod::NaiveIndicator;
    if let Some((barrier, is_down)) = barrier_params(payoff)
        && !barrier_alive(spec.spots[0], barrier, is_down)
    {
        let mut s = CoupledSample::zeros(dim);
        s.work = 1.0;
        return s;
    }
    let mut out = if !sampled {
        CoupledSample::zeros(1)
    } else if level == 0 {
        let pos = eval_gbm_one_sign(spec, corr, payoff, method, 0, path_key, 1.0, 1);
        let neg = eval_gbm_one_sign(spec, corr, payoff, method, 0, path_key, -1.0, 2);
        let mut out = CoupledSample::zeros(dim);
        out.add_scaled(&pos, 0.5);
        out.add_scaled(&neg, 0.5);
        out
    } else {
        eval_gbm_one_sign(spec, corr, payoff, method, level, path_key, 1.0, 1)
    };
    if let Some(mut fine) = integrated {
        let coarse = level.checked_sub(1).and_then(narrow);
        let work = out.work + if coarse.is_some() { 2. } else { 1. };
        let mut coarse = coarse.unwrap_or_default();
        if sampled {
            fine.0 = out.fine_price;
            coarse.0 = out.coarse_price;
        }
        out.set_1d(fine, coarse, work);
    }
    out
}

#[inline]
fn barrier_params<T: Real>(payoff: &MlmcPayoff<T>) -> Option<(T, bool)> {
    match *payoff {
        MlmcPayoff::DownAndOutCall { barrier, .. } | MlmcPayoff::DownAndOutPut { barrier, .. } => {
            Some((barrier, true))
        }
        MlmcPayoff::UpAndOutCall { barrier, .. } | MlmcPayoff::UpAndOutPut { barrier, .. } => {
            Some((barrier, false))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_gbm_one_sign(
    spec: &GbmBasketMlmcSpec<f64>,
    corr: &ValidatedCorr,
    payoff: &MlmcPayoff<f64>,
    method: MlmcDiscontinuousMethod,
    level: usize,
    path_key: u64,
    sign: f64,
    branch_stream: u64,
) -> CoupledSample {
    match payoff {
        MlmcPayoff::EuropeanCall { strike } => {
            eval_gbm_smooth_terminal(spec, corr, *strike, true, false, level, path_key, sign)
        }
        MlmcPayoff::EuropeanPut { strike } => {
            eval_gbm_smooth_terminal(spec, corr, *strike, false, false, level, path_key, sign)
        }
        MlmcPayoff::BasketCall { strike } => {
            eval_gbm_smooth_terminal(spec, corr, *strike, true, true, level, path_key, sign)
        }
        MlmcPayoff::BasketPut { strike } => {
            eval_gbm_smooth_terminal(spec, corr, *strike, false, true, level, path_key, sign)
        }
        MlmcPayoff::ArithmeticAsianCall { strike } => {
            eval_gbm_asian(spec, *strike, level, path_key, sign)
        }
        MlmcPayoff::DigitalCall { strike, payout } => eval_gbm_digital(
            spec,
            *strike,
            *payout,
            true,
            method,
            level,
            path_key,
            sign,
            branch_stream,
        ),
        MlmcPayoff::DigitalPut { strike, payout } => eval_gbm_digital(
            spec,
            *strike,
            *payout,
            false,
            method,
            level,
            path_key,
            sign,
            branch_stream,
        ),
        MlmcPayoff::DownAndOutCall { strike, barrier } => eval_gbm_barrier(
            spec, *strike, *barrier, true, true, method, level, path_key, sign,
        ),
        MlmcPayoff::UpAndOutCall { strike, barrier } => eval_gbm_barrier(
            spec, *strike, *barrier, true, false, method, level, path_key, sign,
        ),
        MlmcPayoff::DownAndOutPut { strike, barrier } => eval_gbm_barrier(
            spec, *strike, *barrier, false, true, method, level, path_key, sign,
        ),
        MlmcPayoff::UpAndOutPut { strike, barrier } => eval_gbm_barrier(
            spec, *strike, *barrier, false, false, method, level, path_key, sign,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_gbm_smooth_terminal(
    spec: &GbmBasketMlmcSpec<f64>,
    corr: &ValidatedCorr,
    strike: f64,
    is_call: bool,
    is_basket: bool,
    level: usize,
    path_key: u64,
    sign: f64,
) -> CoupledSample {
    let d = corr.dim;
    let m0 = spec.base_steps;
    let t = spec.maturity;
    let h0 = t / (m0 as f64);
    let sqrt_h0 = h0.sqrt();
    let df = (-spec.rate * t).exp();

    // Forward intrinsic control variate for zero-mean LRM Gamma variance reduction.
    let fwd_level: f64 = if is_basket {
        (0..d)
            .map(|i| {
                spot_from_log_return(
                    spec.weights[i] * spec.spots[i],
                    (spec.rate - spec.dividends[i]) * t,
                )
            })
            .sum()
    } else {
        spot_from_log_return(spec.spots[0], (spec.rate - spec.dividends[0]) * t)
    };
    let cv_const = df
        * if is_call {
            (fwd_level - strike).max(0.0)
        } else {
            (strike - fwd_level).max(0.0)
        };

    let mut rng = PhiloxNormalCursor::new(path_key, 0);
    let mut z0 = vec![0.0_f64; d];
    for zi in &mut z0 {
        *zi = sign * rng.next_normal();
    }
    let mut dw0 = vec![0.0_f64; d];
    corr.correlate_scaled(&z0, sqrt_h0, &mut dw0);

    let mut eta = vec![0.0_f64; d];
    corr.solve_lt(&z0, &mut eta);

    let shifted = shifted_strike(spec, strike, is_basket);
    let origin = |i: usize| if shifted.is_some() { spec.spots[i] } else { 0. };
    let strike = shifted.unwrap_or(strike);
    let step = |i, s, ds, h, dw, scheme| {
        let rq = spec.rate - spec.dividends[i];
        let sig = spec.vols[i];
        let origin = origin(i);
        if origin == 0. {
            return gbm_step_f64(s, ds, rq, sig, h, dw, scheme);
        }
        let v = terminal_step(
            Dual { val: s, d: [ds] },
            Dual::from_value(origin),
            Dual::from_value(rq),
            Dual::variable(sig, 0),
            Dual::from_value(h),
            Dual::from_value(dw),
            scheme,
        );
        (v.val, v.d[0])
    };

    // Macro-step 0: exact lognormal transition [0, h0] shared across fine, antithetic-fine, coarse.
    let mut s_h0 = vec![0.0_f64; d];
    let mut ds_h0 = vec![0.0_f64; d];
    for i in 0..d {
        let (sn, dsn) = step(
            i,
            spec.spots[i] - origin(i),
            0.0,
            h0,
            dw0[i],
            GbmScheme::ExactLogEuler,
        );
        s_h0[i] = sn;
        ds_h0[i] = dsn;
    }

    let eval_terminal = |s: &[f64], ds: &[f64]| -> (f64, Vec<f64>, Vec<f64>, Vec<f64>) {
        let level_val: f64 = if is_basket {
            (0..d).map(|i| spec.weights[i] * s[i]).sum()
        } else {
            s[0]
        };
        let (price, itm_sign) = if is_call {
            if level_val > strike {
                (df * (level_val - strike), 1.0)
            } else {
                (0.0, 0.0)
            }
        } else if level_val < strike {
            (df * (strike - level_val), -1.0)
        } else {
            (0.0, 0.0)
        };
        let mut deltas = vec![0.0_f64; d];
        let mut gammas = vec![0.0_f64; d];
        let mut vegas = vec![0.0_f64; d];
        for i in 0..d {
            let wi = if is_basket { spec.weights[i] } else { 1.0 };
            deltas[i] = if itm_sign == 0. || wi == 0. {
                0.
            } else {
                ql_math::scaled_math::mul_ratio(df * itm_sign * wi, s[i] + origin(i), spec.spots[i])
            };
            vegas[i] = df * itm_sign * wi * ds[i];
            let width = spec.vols[i] * sqrt_h0;
            let score = eta[i] * eta[i] - corr.inv_diag[i] - width * eta[i];
            let centered = (price - cv_const) / spec.spots[i];
            gammas[i] = if width >= TINY_VOL_TOL {
                (centered * (score / width / width)) / spec.spots[i]
            } else {
                // Integrate the singular first-step score conditional on all
                // other drivers. Its residual variance is 1 / precision[i,i].
                let leg = wi * (s[i] + origin(i));
                let gap = level_val - strike;
                if width == 0. || leg <= 0. || gap >= leg {
                    0.
                } else {
                    let precision = corr.inv_diag[i].sqrt();
                    let z = eta[i] / precision;
                    let sd = width / precision;
                    let d1 = -(-gap / leg).ln_1p() / sd - z + sd;
                    let fwd = leg * (sd * (sd * 0.5 - z)).exp();
                    df * norm_pdf(d1) * (fwd / spec.spots[i]) / spec.spots[i] / sd
                }
            };
        }
        (price, deltas, gammas, vegas)
    };

    let mut out = CoupledSample::zeros(d);
    if level == 0 {
        let mut s = s_h0;
        let mut ds = ds_h0;
        let mut z = vec![0.0_f64; d];
        let mut dw = vec![0.0_f64; d];
        for _ in 1..m0 {
            for zi in &mut z {
                *zi = sign * rng.next_normal();
            }
            corr.correlate_scaled(&z, sqrt_h0, &mut dw);
            for i in 0..d {
                let (sn, dsn) = step(i, s[i], ds[i], h0, dw[i], spec.scheme);
                s[i] = sn;
                ds[i] = dsn;
            }
        }
        let (p, del, gam, veg) = eval_terminal(&s, &ds);
        out.fine_price = p;
        out.fine_deltas = del;
        out.fine_gammas = gam;
        out.fine_vegas = veg;
        out.work = (m0 * d) as f64;
        return out;
    }

    let coarse_rest = (m0 - 1) << (level - 1);
    let h_c = t / ((m0 << (level - 1)) as f64);
    let h_f = 0.5 * h_c;
    let sqrt_hf = h_f.sqrt();

    let mut s_f = s_h0.clone();
    let mut ds_f = ds_h0.clone();
    let mut s_fa = s_h0.clone();
    let mut ds_fa = ds_h0.clone();
    let mut s_c = s_h0;
    let mut ds_c = ds_h0;

    let mut z1 = vec![0.0_f64; d];
    let mut z2 = vec![0.0_f64; d];
    let mut dw1 = vec![0.0_f64; d];
    let mut dw2 = vec![0.0_f64; d];

    for _ in 0..coarse_rest {
        for zi in &mut z1 {
            *zi = sign * rng.next_normal();
        }
        for zi in &mut z2 {
            *zi = sign * rng.next_normal();
        }
        corr.correlate_scaled(&z1, sqrt_hf, &mut dw1);
        corr.correlate_scaled(&z2, sqrt_hf, &mut dw2);
        for i in 0..d {
            let (s1, ds1) = step(i, s_f[i], ds_f[i], h_f, dw1[i], spec.scheme);
            let (s2, ds2) = step(i, s1, ds1, h_f, dw2[i], spec.scheme);
            s_f[i] = s2;
            ds_f[i] = ds2;

            let (sa1, dsa1) = step(i, s_fa[i], ds_fa[i], h_f, dw2[i], spec.scheme);
            let (sa2, dsa2) = step(i, sa1, dsa1, h_f, dw1[i], spec.scheme);
            s_fa[i] = sa2;
            ds_fa[i] = dsa2;

            let (sc, dsc) = step(i, s_c[i], ds_c[i], h_c, dw1[i] + dw2[i], spec.scheme);
            s_c[i] = sc;
            ds_c[i] = dsc;
        }
    }

    let (pf, df_vec, gf_vec, vf_vec) = eval_terminal(&s_f, &ds_f);
    let (pfa, dfa_vec, gfa_vec, vfa_vec) = eval_terminal(&s_fa, &ds_fa);
    let (pc, dc_vec, gc_vec, vc_vec) = eval_terminal(&s_c, &ds_c);

    out.fine_price = pf.midpoint(pfa);
    out.coarse_price = pc;
    for i in 0..d {
        out.fine_deltas[i] = df_vec[i].midpoint(dfa_vec[i]);
        out.coarse_deltas[i] = dc_vec[i];
        out.fine_gammas[i] = gf_vec[i].midpoint(gfa_vec[i]);
        out.coarse_gammas[i] = gc_vec[i];
        out.fine_vegas[i] = vf_vec[i].midpoint(vfa_vec[i]);
        out.coarse_vegas[i] = vc_vec[i];
    }
    out.work = ((1 + 5 * coarse_rest) * d) as f64;
    out
}

#[derive(Clone, Copy)]
struct AsianPath {
    r: f64,
    dr: f64,
    i0: f64,
    di0_ds: f64,
    di0_dz: f64,
    d2i0_dz: f64,
    ir: f64,
    dir_ds: f64,
}

impl AsianPath {
    fn new() -> Self {
        Self {
            r: 1.0,
            dr: 0.0,
            i0: 0.0,
            di0_ds: 0.0,
            di0_dz: 0.0,
            d2i0_dz: 0.0,
            ir: 0.0,
            dir_ds: 0.0,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step_macro0(
        &mut self,
        rq: f64,
        sig: f64,
        h: f64,
        dw: f64,
        t_start: f64,
        c_sig: f64,
        c_sig2: f64,
    ) {
        let (rn, drn) = gbm_step_f64(self.r, self.dr, rq, sig, h, dw, GbmScheme::ExactLogEuler);
        let t_end = t_start + h;
        let half_h = 0.5 * h;
        self.i0 += (self.r + rn) * half_h;
        self.di0_ds += (self.dr + drn) * half_h;
        self.di0_dz += c_sig * (t_start * self.r + t_end * rn) * half_h;
        self.d2i0_dz += c_sig2 * (t_start * t_start * self.r + t_end * t_end * rn) * half_h;
        self.r = rn;
        self.dr = drn;
    }

    #[inline]
    fn step_rest(&mut self, rq: f64, sig: f64, h: f64, dw: f64, scheme: GbmScheme) {
        let (rn, drn) = gbm_step_f64(self.r, self.dr, rq, sig, h, dw, scheme);
        let half_h = 0.5 * h;
        self.ir += (self.r + rn) * half_h;
        self.dir_ds += (self.dr + drn) * half_h;
        self.r = rn;
        self.dr = drn;
    }

    #[allow(clippy::too_many_arguments)]
    fn greeks(
        &self,
        s0: f64,
        strike: f64,
        df: f64,
        t: f64,
        sig: f64,
        h0: f64,
        z0: f64,
    ) -> (f64, f64, f64, f64) {
        let a = (self.i0 + self.ir) / t;
        let bar_s = s0 * a;
        if bar_s <= strike {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let da_ds = (self.di0_ds + self.dir_ds) / t;
        let da_dz = (self.di0_dz + sig * h0.sqrt() * self.ir) / t;
        let d2a_dz = (self.d2i0_dz + sig * sig * h0 * self.ir) / t;
        let gamma = if da_dz > 1e-15 * a {
            df * (z0 * a * a / (s0 * da_dz) - 2.0 * a / s0 + a * a * d2a_dz / (s0 * da_dz * da_dz))
        } else {
            0.0
        };
        (df * (bar_s - strike), df * a, gamma, df * s0 * da_ds)
    }
}

/// 1D Arithmetic Asian Call: exact log-Euler on `[0, h0]` (all `2^l` substeps integrated into
/// the trapezoidal average with exact `Z_0` integration-by-parts Gamma) and `spec.scheme` on
/// `[h0, T]`. Zero fixed-`h0` bias and exact telescoping at every level.
fn eval_gbm_asian(
    spec: &GbmBasketMlmcSpec<f64>,
    strike: f64,
    level: usize,
    path_key: u64,
    sign: f64,
) -> CoupledSample {
    let (s0, sig, rq, t, m0) = (
        spec.spots[0],
        spec.vols[0],
        spec.rate - spec.dividends[0],
        spec.maturity,
        spec.base_steps,
    );
    let h0 = t / (m0 as f64);
    let sqrt_h0 = h0.sqrt();
    let df = (-spec.rate * t).exp();
    let (c_sig, c_sig2) = (sig / sqrt_h0, sig * sig / h0);
    let mut rng = PhiloxNormalCursor::new(path_key, 0);
    let mut out = CoupledSample::zeros(1);

    if level == 0 {
        let mut p = AsianPath::new();
        let z0 = sign * rng.next_normal();
        p.step_macro0(rq, sig, h0, sqrt_h0 * z0, 0.0, c_sig, c_sig2);
        for _ in 1..m0 {
            p.step_rest(rq, sig, h0, sqrt_h0 * sign * rng.next_normal(), spec.scheme);
        }
        out.set_1d(
            p.greeks(s0, strike, df, t, sig, h0, z0),
            (0.0, 0.0, 0.0, 0.0),
            m0 as f64,
        );
        return out;
    }

    let n_c0 = 1_usize << (level - 1);
    let coarse_rest = (m0 - 1) << (level - 1);
    let h_c = t / ((m0 << (level - 1)) as f64);
    let h_f = 0.5 * h_c;
    let sqrt_hf = h_f.sqrt();
    let (mut pf, mut pfa, mut pc) = (AsianPath::new(), AsianPath::new(), AsianPath::new());
    let mut w_h0 = 0.0_f64;

    for k in 0..n_c0 {
        let dw1 = sqrt_hf * sign * rng.next_normal();
        let dw2 = sqrt_hf * sign * rng.next_normal();
        w_h0 += dw1 + dw2;
        let t0 = (k as f64) * h_c;
        pf.step_macro0(rq, sig, h_f, dw1, t0, c_sig, c_sig2);
        pf.step_macro0(rq, sig, h_f, dw2, t0 + h_f, c_sig, c_sig2);
        pfa.step_macro0(rq, sig, h_f, dw2, t0, c_sig, c_sig2);
        pfa.step_macro0(rq, sig, h_f, dw1, t0 + h_f, c_sig, c_sig2);
        pc.step_macro0(rq, sig, h_c, dw1 + dw2, t0, c_sig, c_sig2);
    }
    let z0 = w_h0 / sqrt_h0;
    for _ in 0..coarse_rest {
        let dw1 = sqrt_hf * sign * rng.next_normal();
        let dw2 = sqrt_hf * sign * rng.next_normal();
        pf.step_rest(rq, sig, h_f, dw1, spec.scheme);
        pf.step_rest(rq, sig, h_f, dw2, spec.scheme);
        pfa.step_rest(rq, sig, h_f, dw2, spec.scheme);
        pfa.step_rest(rq, sig, h_f, dw1, spec.scheme);
        pc.step_rest(rq, sig, h_c, dw1 + dw2, spec.scheme);
    }
    let gf = pf.greeks(s0, strike, df, t, sig, h0, z0);
    let gfa = pfa.greeks(s0, strike, df, t, sig, h0, z0);
    let gc = pc.greeks(s0, strike, df, t, sig, h0, z0);
    out.set_1d(
        (
            gf.0.midpoint(gfa.0),
            gf.1.midpoint(gfa.1),
            gf.2.midpoint(gfa.2),
            gf.3.midpoint(gfa.3),
        ),
        gc,
        (5 * (n_c0 + coarse_rest)) as f64,
    );
    out
}

#[derive(Clone, Copy)]
struct DigitalPath {
    spot: f64,
    origin: f64,
    // Multiplier after the common exact first step and its volatility tangent.
    growth: f64,
    d_growth: f64,
}

impl DigitalPath {
    fn new(spot: f64, origin: f64) -> Self {
        Self {
            spot,
            origin,
            growth: 1.,
            d_growth: 0.,
        }
    }

    fn step(self, rq: f64, sigma: f64, h: f64, dw: f64, scheme: GbmScheme) -> Self {
        if self.origin != 0. {
            // Only the sampled indicator uses a displaced state. Its narrow
            // Greeks are already integrated on the complete grid.
            return Self {
                spot: terminal_step(self.spot, self.origin, rq, sigma, h, dw, scheme),
                ..self
            };
        }
        if scheme == GbmScheme::ExactLogEuler {
            return Self::new(gbm_step_f64(self.spot, 0., rq, sigma, h, dw, scheme).0, 0.);
        }
        let (m, dm) = gbm_step_f64(1., 0., rq, sigma, h, dw, scheme);
        Self {
            spot: self.spot * m,
            origin: 0.,
            growth: self.growth * m,
            d_growth: self.d_growth * m + self.growth * dm,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn advance_1d_coupled_f64(
    initial: DigitalPath,
    steps: usize,
    rq: f64,
    sig: f64,
    h_c: f64,
    scheme: GbmScheme,
    sign: f64,
    rng: &mut PhiloxNormalCursor,
) -> (DigitalPath, DigitalPath, DigitalPath) {
    let h_f = 0.5 * h_c;
    let sqrt_hf = h_f.sqrt();
    let (mut fine, mut swapped, mut coarse) = (initial, initial, initial);
    for _ in 0..steps {
        let dw1 = sqrt_hf * sign * rng.next_normal();
        let dw2 = sqrt_hf * sign * rng.next_normal();
        fine = fine
            .step(rq, sig, h_f, dw1, scheme)
            .step(rq, sig, h_f, dw2, scheme);
        swapped = swapped
            .step(rq, sig, h_f, dw2, scheme)
            .step(rq, sig, h_f, dw1, scheme);
        coarse = coarse.step(rq, sig, h_c, dw1 + dw2, scheme);
    }
    (fine, swapped, coarse)
}

#[allow(clippy::too_many_arguments)]
fn eval_gbm_digital(
    spec: &GbmBasketMlmcSpec<f64>,
    strike: f64,
    payout: f64,
    is_call: bool,
    method: MlmcDiscontinuousMethod,
    level: usize,
    path_key: u64,
    sign: f64,
    branch_stream: u64,
) -> CoupledSample {
    let s0 = spec.spots[0];
    let sig = spec.vols[0];
    let rq = spec.rate - spec.dividends[0];
    let t = spec.maturity;
    let m0 = spec.base_steps;
    let h0 = t / (m0 as f64);
    let sqrt_h0 = h0.sqrt();
    let df = (-spec.rate * t).exp();
    let scale = payout * df;
    let cv = 0.5 * scale;
    let dir = if is_call { 1.0 } else { -1.0 };

    let mut rng = PhiloxNormalCursor::new(path_key, 0);
    let z0 = sign * rng.next_normal();
    let dw0 = sqrt_h0 * z0;
    let naive = method == MlmcDiscontinuousMethod::NaiveIndicator;
    let origin = if naive {
        terminal_origin(spec, strike)
    } else {
        0.
    };
    let s_h0 = terminal_step(
        s0 - origin,
        origin,
        rq,
        sig,
        h0,
        dw0,
        GbmScheme::ExactLogEuler,
    );

    // Exact fixed first-macro-step log-spot LRM scores (independent of level l and scale-safe).
    let sig_sh0 = sig * sqrt_h0;
    let (w_delta_log, w_gamma_log, w_vega) =
        if sig_sh0 < TINY_VOL_TOL || sig * t.sqrt() < TINY_VOL_TOL {
            (0.0, 0.0, 0.0)
        } else {
            let wd = z0 / sig_sh0;
            let wg = ((z0 * z0 - 1.0 - sig_sh0 * z0) / sig_sh0) / sig_sh0;
            (wd, wg, sig * t * wg)
        };

    let initial = DigitalPath::new(s_h0, origin);
    let exact = spec.scheme == GbmScheme::ExactLogEuler;
    let log_moneyness = if exact { 0. } else { log_ratio(s0, strike) };

    // Integrate the first Gaussian score conditional on the later multipliers.
    // The final analytic step (if present) contributes independent log variance.
    // A supplied half-step shock couples the exact coarse control to the fine path.
    let vega = |path: DigitalPath, last_h: f64, half_step: Option<f64>| {
        if exact || origin != 0. || path.growth == 0. {
            return 0.;
        }
        let duration = h0 + last_h;
        let root = duration.sqrt();
        let sd = sig * root;
        let mut forward = rq.mul_add(duration, log_moneyness + path.growth.ln());
        let mut d_forward = path.d_growth / path.growth;
        if let Some(dw) = half_step {
            forward += (rq - 0.5 * sig * sig) * last_h + sig * dw;
            d_forward += dw - sig * last_h;
        }
        let z = forward / sd;
        let density = dir * norm_pdf(z - 0.5 * sd);
        if density == 0. {
            0.
        } else {
            density * (d_forward / sd - (z / sd + 0.5) * root)
        }
    };

    let mut out = CoupledSample::zeros(1);
    let pack = |val: f64, dp: f64| {
        let centered = val - cv;
        (
            val,
            (centered * w_delta_log) / s0,
            ((centered * w_gamma_log) / s0) / s0,
            if exact { centered * w_vega } else { scale * dp },
        )
    };
    let analytic_steps = usize::from(!naive);
    let indicator = |s: f64| {
        if dir * (s - (strike - origin)) > 0. {
            scale
        } else {
            0.
        }
    };

    if level == 0 {
        let mut path = initial;
        for _ in 1..(m0 - analytic_steps) {
            path = path.step(rq, sig, h0, sqrt_h0 * sign * rng.next_normal(), spec.scheme);
        }
        let (val, dp) = if naive {
            (indicator(path.spot), vega(path, 0., None))
        } else {
            (
                scale * norm_cdf(dir * digital_d(path.spot, strike, rq, sig, h0)),
                vega(path, h0, None),
            )
        };
        out.set_1d(pack(val, dp), (0., 0., 0., 0.), m0 as f64);
        return out;
    }

    let coarse_steps = ((m0 - 1) << (level - 1)) - analytic_steps;
    let h_c = t / ((m0 << (level - 1)) as f64);
    let h_f = 0.5 * h_c;
    let sqrt_hf = h_f.sqrt();
    let (fine, swapped, coarse) = advance_1d_coupled_f64(
        initial,
        coarse_steps,
        rq,
        sig,
        h_c,
        spec.scheme,
        sign,
        &mut rng,
    );
    let work = (1 + 5 * coarse_steps) as f64;
    if naive {
        let val = indicator(fine.spot).midpoint(indicator(swapped.spot));
        let dp = vega(fine, 0., None).midpoint(vega(swapped, 0., None));
        out.set_1d(
            pack(val, dp),
            pack(indicator(coarse.spot), vega(coarse, 0., None)),
            work,
        );
        return out;
    }

    let d_c = digital_d(coarse.spot, strike, rq, sig, h_c);
    let advance = |p: DigitalPath, z: f64| p.step(rq, sig, h_f, sqrt_hf * z, spec.scheme);
    let prob_f = |p: DigitalPath| norm_cdf(dir * digital_d(p.spot, strike, rq, sig, h_f));
    let eval_randomized_half_step = |m_draws: usize| {
        let mut br_rng = PhiloxNormalCursor::new(path_key, branch_stream);
        let eval = |z: f64| {
            let a = advance(fine, z);
            let b = advance(swapped, z);
            [
                (prob_f(a) + prob_f(b)) * 0.5,
                norm_cdf(dir * (SQRT_2 * d_c + z)),
                vega(a, h_f, None).midpoint(vega(b, h_f, None)),
                vega(coarse, h_f, Some(sqrt_hf * z)),
            ]
        };
        let [pf, pc, vf, vc] = if m_draws == 1 {
            eval(br_rng.next_normal())
        } else {
            let mut sums = [0.; 4];
            for _ in 0..(m_draws / 2) {
                let z = br_rng.next_normal();
                let (a, b) = (eval(z), eval(-z));
                for j in 0..4 {
                    sums[j] += a[j] + b[j];
                }
            }
            sums.map(|s| s / m_draws as f64)
        };
        (pack(scale * pf, vf), pack(scale * pc, vc), m_draws as f64)
    };

    let (fine_sample, coarse_sample, extra_work) = match method {
        MlmcDiscontinuousMethod::VibratoSplit
            if !exact && sig * h_c.sqrt() > VIBRATO_SPLIT_GH_SIGMA_MAX =>
        {
            eval_randomized_half_step(VIBRATO_SPLIT_MC_DRAWS)
        }
        MlmcDiscontinuousMethod::VibratoSplit => {
            // Differentiate the same five-node residual as the price,
            // including the exact half-step control at each node.
            let eval = |path: DigitalPath| {
                let d = digital_d(path.spot, strike, rq, sig, h_c);
                let base = norm_cdf(dir * d);
                if exact {
                    return (scale * base, 0.);
                }
                let mut residual = 0.;
                let mut tangent = 0.;
                for (&z, &weight) in GH5_NODES.iter().zip(&GH5_WEIGHTS) {
                    let mid = advance(path, z);
                    residual += weight * (prob_f(mid) - norm_cdf(dir * (SQRT_2 * d + z)));
                    tangent += weight * (vega(mid, h_f, None) - vega(path, h_f, Some(sqrt_hf * z)));
                }
                (scale * (base + residual), vega(path, h_c, None) + tangent)
            };
            let (a, da) = eval(fine);
            let (b, db) = eval(swapped);
            (
                pack(a.midpoint(b), da.midpoint(db)),
                pack(scale * norm_cdf(dir * d_c), vega(coarse, h_c, None)),
                10.,
            )
        }
        MlmcDiscontinuousMethod::VibratoAdaptiveBranch => {
            let near =
                (coarse.spot - strike).abs() < BRANCH_BAND_SIGMA * sig * coarse.spot * h_c.sqrt();
            let draws = if near { (1_usize << level).min(16) } else { 1 };
            eval_randomized_half_step(draws)
        }
        _ => unreachable!(),
    };
    out.set_1d(fine_sample, coarse_sample, work + extra_work);
    out
}

#[allow(clippy::too_many_arguments)]
fn eval_gbm_barrier(
    spec: &GbmBasketMlmcSpec<f64>,
    strike: f64,
    barrier: f64,
    is_call: bool,
    is_down: bool,
    method: MlmcDiscontinuousMethod,
    level: usize,
    path_key: u64,
    sign: f64,
) -> CoupledSample {
    let s0 = spec.spots[0];
    let sig = spec.vols[0];
    let rq = spec.rate - spec.dividends[0];
    let t = spec.maturity;
    let m0 = spec.base_steps;
    let h0 = t / (m0 as f64);
    let sqrt_h0 = h0.sqrt();
    let df = (-spec.rate * t).exp();
    let dir_sign = if is_call { 1.0 } else { -1.0 };
    let mut rng = PhiloxNormalCursor::new(path_key, 0);
    let mut out = CoupledSample::zeros(1);

    if method == MlmcDiscontinuousMethod::NaiveIndicator {
        #[derive(Clone, Copy)]
        struct MonitoredPath {
            spot: f64,
            tangent: f64,
            extremum: f64,
            d_extremum: f64,
        }
        let initial = MonitoredPath {
            spot: s0,
            tangent: 0.,
            extremum: if is_down {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            },
            d_extremum: 0.,
        };
        let advance = |path: &mut MonitoredPath, h, dw, scheme| {
            (path.spot, path.tangent) =
                gbm_step_f64(path.spot, path.tangent, rq, sig, h, dw, scheme);
            if (is_down && path.spot < path.extremum) || (!is_down && path.spot > path.extremum) {
                path.extremum = path.spot;
                path.d_extremum = path.tangent;
            }
        };
        let eval_naive = |path: MonitoredPath| {
            let itm = dir_sign * (path.spot - strike);
            if itm > 0. && barrier_alive(path.extremum, barrier, is_down) {
                (df * itm, dir_sign * df * path.spot / s0)
            } else {
                (0., 0.)
            }
        };

        // Milstein's quadratic transition has a moving support. Conditional
        // on all draws after the first exact step, every monitored level is
        // proportional to exp(sd * z0). Differentiate the moving Gaussian
        // cutoff in addition to the smooth payoff on surviving paths.
        let milstein = spec.scheme == GbmScheme::AntitheticMilstein;
        let boundary_vega = |path: MonitoredPath, price: f64, z0: f64, sd: f64| {
            let smooth = if price > 0. {
                dir_sign * df * path.tangent
            } else {
                0.
            };
            if path.extremum <= 0. || !path.extremum.is_finite() {
                return smooth;
            }
            let shift = path_log_ratio(barrier, path.extremum) / sd;
            let density = norm_pdf(z0 + shift);
            if density == 0. {
                return smooth;
            }
            let d_cutoff = -shift / sig - (path.d_extremum / path.extremum) / sd;
            let terminal = ql_math::scaled_math::mul_ratio(path.spot, barrier, path.extremum);
            let jump = df * (dir_sign * (terminal - strike)).max(0.);
            let signed = if is_down { -jump } else { jump };
            smooth + signed * density * d_cutoff
        };
        let step_vega_score = |z: f64, sqrt_h: f64, sch: GbmScheme| -> f64 {
            match sch {
                GbmScheme::ExactLogEuler => (z * z - 1.0 - sig * sqrt_h * z) / sig,
                GbmScheme::EulerMaruyama => (z * z - 1.0) / sig,
                GbmScheme::AntitheticMilstein => unreachable!(),
            }
        };
        let lrm_log =
            |z: f64, sd: f64| -> (f64, f64) { (z / sd, ((z * z - 1.0 - sd * z) / sd) / sd) };

        if level == 0 {
            let tiny_vol = sig * t.sqrt() < TINY_VOL_TOL || sig * sqrt_h0 < TINY_VOL_TOL;
            let (mut path, mut z0, mut w_vega) = (initial, 0., 0.);
            for k in 0..m0 {
                let zk = sign * rng.next_normal();
                let sch = if k == 0 {
                    z0 = zk;
                    GbmScheme::ExactLogEuler
                } else {
                    spec.scheme
                };
                if !tiny_vol && !milstein {
                    w_vega += step_vega_score(zk, sqrt_h0, sch);
                }
                advance(&mut path, h0, sqrt_h0 * zk, sch);
            }
            let (val, pw_delta) = eval_naive(path);
            if val == 0.0 && !milstein {
                out.work = m0 as f64;
                return out;
            }
            let fine = if tiny_vol {
                (val, pw_delta, 0.0, 0.0)
            } else {
                let (wd, wg) = lrm_log(z0, sig * sqrt_h0);
                let val_s0 = val / s0;
                let vega = if milstein {
                    boundary_vega(path, val, z0, sig * sqrt_h0)
                } else {
                    val * w_vega
                };
                (val, wd * val_s0, (wg * val_s0) / s0, vega)
            };
            out.set_1d(fine, (0.0, 0.0, 0.0, 0.0), m0 as f64);
            return out;
        }

        let coarse_total = m0 << (level - 1);
        let n_c0 = 1_usize << (level - 1);
        let h_c = t / (coarse_total as f64);
        let h_f = 0.5 * h_c;
        let sqrt_hf = h_f.sqrt();
        let sqrt_hc = h_c.sqrt();
        let tiny_vol = sig * t.sqrt() < TINY_VOL_TOL || sig * sqrt_hf < TINY_VOL_TOL;

        let (mut sf, mut sfa, mut sc) = (initial, initial, initial);
        let (mut z1_0, mut z2_0, mut w_vega_f) = (0.0_f64, 0.0_f64, 0.0_f64);

        for k in 0..coarse_total {
            let sch = if k < n_c0 {
                GbmScheme::ExactLogEuler
            } else {
                spec.scheme
            };
            let z1 = sign * rng.next_normal();
            let z2 = sign * rng.next_normal();
            if k == 0 {
                z1_0 = z1;
                z2_0 = z2;
            }
            if !tiny_vol && !milstein {
                w_vega_f += step_vega_score(z1, sqrt_hf, sch) + step_vega_score(z2, sqrt_hf, sch);
            }
            let dw1 = sqrt_hf * z1;
            let dw2 = sqrt_hf * z2;

            advance(&mut sf, h_f, dw1, sch);
            advance(&mut sf, h_f, dw2, sch);
            advance(&mut sfa, h_f, dw2, sch);
            advance(&mut sfa, h_f, dw1, sch);
            advance(&mut sc, h_c, dw1 + dw2, sch);
        }

        let (ff, df_pw) = eval_naive(sf);
        let (ffa, dfa_pw) = eval_naive(sfa);
        let (fc, dc_pw) = eval_naive(sc);
        let f_fine = ff.midpoint(ffa);
        let (fine, coarse) = if tiny_vol {
            (
                (f_fine, df_pw.midpoint(dfa_pw), 0.0, 0.0),
                (fc, dc_pw, 0.0, 0.0),
            )
        } else {
            let (wd_f, wg_f) = lrm_log(z1_0, sig * sqrt_hf);
            let (wd_fa, wg_fa) = lrm_log(z2_0, sig * sqrt_hf);
            let z_c = (z1_0 + z2_0) * FRAC_1_SQRT_2;
            let (wd_c, wg_c) = lrm_log(z_c, sig * sqrt_hc);
            let (vf, vc) = if milstein {
                let v1 = boundary_vega(sf, ff, z1_0, sig * sqrt_hf);
                let v2 = boundary_vega(sfa, ffa, z2_0, sig * sqrt_hf);
                (v1.midpoint(v2), boundary_vega(sc, fc, z_c, sig * sqrt_hc))
            } else {
                (f_fine * w_vega_f, fc * w_vega_f)
            };
            let fc_s0 = fc / s0;
            (
                (
                    f_fine,
                    0.5 * (wd_f * ff + wd_fa * ffa) / s0,
                    0.5 * ((wg_f * ff + wg_fa * ffa) / s0) / s0,
                    vf,
                ),
                (fc, wd_c * fc_s0, (wg_c * fc_s0) / s0, vc),
            )
        };
        out.set_1d(fine, coarse, (5 * coarse_total) as f64);
        return out;
    }

    // BrownianBridgeBarrier: exact macro-step-0 product-rule LRM Delta/Gamma + pathwise Vega.
    let z0 = sign * rng.next_normal();
    let dw0 = sqrt_h0 * z0;
    let (s_h0, ds_h0) = gbm_step_f64(s0, 0.0, rq, sig, h0, dw0, GbmScheme::ExactLogEuler);

    let sig_sh0 = sig * sqrt_h0;
    let tiny_vol = sig * t.sqrt() < TINY_VOL_TOL || sig_sh0 < TINY_VOL_TOL;
    let (w_delta_log, w_gamma_log) = if tiny_vol {
        (0.0, 0.0)
    } else {
        (
            z0 / sig_sh0,
            ((z0 * z0 - 1.0 - sig_sh0 * z0) / sig_sh0) / sig_sh0,
        )
    };

    let (p, dp_log, d2p_log) = barrier_bridge_s0_log_derivs(s0, s_h0, barrier, sig, h0, is_down);
    let (_, dp0_dsigma) =
        barrier_bridge_sigma_deriv(s0, 0.0, s_h0, ds_h0, barrier, sig, h0, is_down);
    let (p0, w_bar_delta_log, w_bar_gamma_log) = (
        p,
        dp_log + p * w_delta_log,
        d2p_log + 2.0 * dp_log * w_delta_log + p * w_gamma_log,
    );

    if p0 == 0.0 {
        out.work = 1.0;
        return out;
    }

    let eval_payoff = |s_t: f64, ds_t: f64, surv: f64, dsurv: f64| -> (f64, f64, f64) {
        let (g, dg, pw_del) = if is_call {
            if s_t > strike {
                (df * (s_t - strike), df * ds_t, dir_sign * df * s_t / s0)
            } else {
                (0.0, 0.0, 0.0)
            }
        } else if s_t < strike {
            (df * (strike - s_t), -df * ds_t, dir_sign * df * s_t / s0)
        } else {
            (0.0, 0.0, 0.0)
        };
        (surv * g, dsurv * g + surv * dg, surv * pw_del)
    };

    let update_surv =
        |sa: f64, dsa: f64, sb: f64, dsb: f64, h: f64, surv: &mut f64, dsurv: &mut f64| {
            if *surv == 0.0 && *dsurv == 0.0 {
                return;
            }
            let (pb, dpb) = barrier_bridge_sigma_deriv(sa, dsa, sb, dsb, barrier, sig, h, is_down);
            *dsurv = *dsurv * pb + *surv * dpb;
            *surv *= pb;
        };

    if level == 0 {
        let (mut s, mut ds, mut surv, mut dsurv) = (s_h0, ds_h0, 1.0_f64, 0.0_f64);
        for _ in 1..m0 {
            let zk = sign * rng.next_normal();
            let (sn, dsn) = gbm_step_f64(s, ds, rq, sig, h0, sqrt_h0 * zk, spec.scheme);
            update_surv(s, ds, sn, dsn, h0, &mut surv, &mut dsurv);
            (s, ds) = (sn, dsn);
        }
        let (f_rest, df_rest, pw_del) = eval_payoff(s, ds, surv, dsurv);
        let fine = if tiny_vol {
            (p0 * f_rest, p0 * pw_del, 0.0, 0.0)
        } else {
            let f_over_s0 = f_rest / s0;
            (
                p0 * f_rest,
                w_bar_delta_log * f_over_s0,
                (w_bar_gamma_log * f_over_s0) / s0,
                dp0_dsigma * f_rest + p0 * df_rest,
            )
        };
        out.set_1d(fine, (0.0, 0.0, 0.0, 0.0), m0 as f64);
        return out;
    }

    let coarse_rest = (m0 - 1) << (level - 1);
    let h_c = t / ((m0 << (level - 1)) as f64);
    let h_f = 0.5 * h_c;
    let sqrt_hf = h_f.sqrt();

    let (mut s_f, mut ds_f, mut surv_f, mut dsurv_f) = (s_h0, ds_h0, 1.0_f64, 0.0_f64);
    let (mut s_fa, mut ds_fa, mut surv_fa, mut dsurv_fa) = (s_h0, ds_h0, 1.0_f64, 0.0_f64);
    let (mut s_c, mut ds_c) = (s_h0, ds_h0);
    let (mut surv_c_pos, mut dsurv_c_pos) = (1.0_f64, 0.0_f64);
    let (mut surv_c_neg, mut dsurv_c_neg) = (1.0_f64, 0.0_f64);

    let step_fine_pair =
        |s: &mut f64, ds: &mut f64, surv: &mut f64, dsurv: &mut f64, dwa: f64, dwb: f64| {
            let (s1, ds1) = gbm_step_f64(*s, *ds, rq, sig, h_f, dwa, spec.scheme);
            update_surv(*s, *ds, s1, ds1, h_f, surv, dsurv);
            let (s2, ds2) = gbm_step_f64(s1, ds1, rq, sig, h_f, dwb, spec.scheme);
            update_surv(s1, ds1, s2, ds2, h_f, surv, dsurv);
            (*s, *ds) = (s2, ds2);
        };

    for _ in 0..coarse_rest {
        let z1 = sign * rng.next_normal();
        let z2 = sign * rng.next_normal();
        let dw1 = sqrt_hf * z1;
        let dw2 = sqrt_hf * z2;
        step_fine_pair(&mut s_f, &mut ds_f, &mut surv_f, &mut dsurv_f, dw1, dw2);
        step_fine_pair(&mut s_fa, &mut ds_fa, &mut surv_fa, &mut dsurv_fa, dw2, dw1);

        let (sc1, dsc1) = gbm_step_f64(s_c, ds_c, rq, sig, h_c, dw1 + dw2, spec.scheme);
        if s_c > 0.0 && sc1 > 0.0 {
            let db = 0.5 * (dw1 - dw2);
            let geom = s_c.sqrt() * sc1.sqrt();
            let d_ln_geom = 0.5 * (ds_c / s_c + dsc1 / sc1);
            for (b_sign, sc_surv, sc_dsurv) in [
                (1.0, &mut surv_c_pos, &mut dsurv_c_pos),
                (-1.0, &mut surv_c_neg, &mut dsurv_c_neg),
            ] {
                let s_mid = geom * (b_sign * sig * db).exp();
                let ds_mid = s_mid * (d_ln_geom + b_sign * db);
                update_surv(s_c, ds_c, s_mid, ds_mid, h_f, sc_surv, sc_dsurv);
                update_surv(s_mid, ds_mid, sc1, dsc1, h_f, sc_surv, sc_dsurv);
            }
        } else {
            update_surv(s_c, ds_c, sc1, dsc1, h_c, &mut surv_c_pos, &mut dsurv_c_pos);
            (surv_c_neg, dsurv_c_neg) = (surv_c_pos, dsurv_c_pos);
        }
        (s_c, ds_c) = (sc1, dsc1);
    }

    let (ff, dff, pwf) = eval_payoff(s_f, ds_f, surv_f, dsurv_f);
    let (ffa, dffa, pwfa) = eval_payoff(s_fa, ds_fa, surv_fa, dsurv_fa);
    let (fcp, dfcp, pwcp) = eval_payoff(s_c, ds_c, surv_c_pos, dsurv_c_pos);
    let (fcn, dfcn, pwcn) = eval_payoff(s_c, ds_c, surv_c_neg, dsurv_c_neg);
    let (f_fine, df_fine, pw_fine) = (ff.midpoint(ffa), dff.midpoint(dffa), pwf.midpoint(pwfa));
    let (f_coarse, df_coarse, pw_coarse) =
        (fcp.midpoint(fcn), dfcp.midpoint(dfcn), pwcp.midpoint(pwcn));
    let (fine, coarse) = if tiny_vol {
        (
            (p0 * f_fine, p0 * pw_fine, 0.0, 0.0),
            (p0 * f_coarse, p0 * pw_coarse, 0.0, 0.0),
        )
    } else {
        let ff_over_s0 = f_fine / s0;
        let fc_over_s0 = f_coarse / s0;
        (
            (
                p0 * f_fine,
                w_bar_delta_log * ff_over_s0,
                (w_bar_gamma_log * ff_over_s0) / s0,
                dp0_dsigma * f_fine + p0 * df_fine,
            ),
            (
                p0 * f_coarse,
                w_bar_delta_log * fc_over_s0,
                (w_bar_gamma_log * fc_over_s0) / s0,
                dp0_dsigma * f_coarse + p0 * df_coarse,
            ),
        )
    };
    out.set_1d(fine, coarse, (1 + 5 * coarse_rest) as f64);
    out
}

// ---------------------------------------------------------------------------
// Coupled Heston full-truncation sample evaluation (f64)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Macro0BridgeSeg {
    ln_sa: f64,
    ln_sb: f64,
    iv_a: f64,
    iv_b: f64,
    var: f64,
}

/// Propagate exact 1st and 2nd derivatives of the `[0, h0]` Brownian-bridge survival product
/// w.r.t. `ln S_0` (holding `ln S_{h0}`, `W^v`, and the orthogonal bridge fixed).
fn eval_macro0_bridge_jet(
    segs: &[Macro0BridgeSeg],
    i0: f64,
    ln_barrier: f64,
    is_down: bool,
) -> Dual2<1> {
    let delta = Dual2::<1>::variable(0.0, 0);
    let mut p0 = Dual2::<1>::from_value(1.0);
    let inv_i0 = if i0 > 1e-24 { 1.0 / i0 } else { 0.0 };
    for seg in segs {
        let alive_a = if is_down {
            seg.ln_sa > ln_barrier
        } else {
            seg.ln_sa < ln_barrier
        };
        let alive_b = if is_down {
            seg.ln_sb > ln_barrier
        } else {
            seg.ln_sb < ln_barrier
        };
        if !alive_a || !alive_b {
            return Dual2::<1>::from_value(0.0);
        }
        if seg.var <= 0. {
            continue;
        }
        let alpha_a = if inv_i0 > 0.0 {
            1.0 - seg.iv_a * inv_i0
        } else {
            0.0
        };
        let alpha_b = if inv_i0 > 0.0 {
            1.0 - seg.iv_b * inv_i0
        } else {
            0.0
        };
        let u_a = Dual2::from_value(seg.ln_sa - ln_barrier) + delta * alpha_a;
        let u_b = Dual2::from_value(seg.ln_sb - ln_barrier) + delta * alpha_b;
        let expo = (u_a * u_b) * (2.0 / seg.var);
        if expo.val > 700.0 {
            continue;
        }
        p0 *= bridge_probabilities(expo).0;
    }
    p0
}

#[derive(Clone, Copy)]
struct HestonPrimal {
    ln_s: f64,
    v: f64,
    surv: f64,
    asian_i: f64,
}

impl HestonPrimal {
    #[inline]
    fn new(ln_s0: f64, v0: f64) -> Self {
        Self {
            ln_s: ln_s0,
            v: v0,
            surv: 1.0,
            asian_i: 0.0,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        spec: &HestonMlmcSpec<f64>,
        ln_s0: f64,
        rho_perp: f64,
        h: f64,
        dw_v: f64,
        dw_perp: f64,
        barrier_cfg: Option<(f64, bool, bool)>,
        track_asian: bool,
    ) {
        let ln_s_prev = self.ln_s;
        let v_pos = self.v.max(0.0);
        let sqrt_v = v_pos.sqrt();
        let dw_s = spec.rho * dw_v + rho_perp * dw_perp;
        self.ln_s += (spec.rate - spec.dividend - 0.5 * v_pos) * h + sqrt_v * dw_s;
        self.v += spec.kappa * (spec.theta - v_pos) * h + spec.sigma_v * sqrt_v * dw_v;

        if track_asian {
            let r_prev = (ln_s_prev - ln_s0).exp();
            let r_next = (self.ln_s - ln_s0).exp();
            self.asian_i += 0.5 * (r_prev + r_next) * h;
        }
        if let Some((ln_barrier, is_down, use_bridge)) = barrier_cfg
            && self.surv != 0.0
        {
            if use_bridge {
                self.surv *=
                    barrier_bridge_ln_var(ln_s_prev, self.ln_s, ln_barrier, v_pos * h, is_down);
            } else {
                let alive = if is_down {
                    self.ln_s > ln_barrier
                } else {
                    self.ln_s < ln_barrier
                };
                if !alive {
                    self.surv = 0.0;
                }
            }
        }
    }
}

#[inline]
fn is_feller_safe(spec: &HestonMlmcSpec<f64>) -> bool {
    spec.sigma_v == 0.0
        || spec.sigma_v * spec.maturity.sqrt() <= 0.25 * spec.v0.sqrt()
        || (2.0 * spec.kappa * spec.theta >= 1.25 * spec.sigma_v * spec.sigma_v
            && spec.v0 >= 0.25 * spec.theta)
}

#[inline]
fn is_small_sigma_v(spec: &HestonMlmcSpec<f64>) -> bool {
    if spec.sigma_v == 0.0 {
        return true;
    }
    if spec.v0 <= 0.0 {
        return false;
    }
    let v_det_end = spec.theta + (spec.v0 - spec.theta) * (-spec.kappa * spec.maturity).exp();
    let v_det_min = spec.v0.min(v_det_end).max(0.0);
    let sqrt_t = spec.maturity.sqrt();
    (v_det_min > 0.0 && spec.sigma_v * sqrt_t <= 0.10 * v_det_min.sqrt())
        || spec.sigma_v * sqrt_t <= 1e-4 * spec.v0.sqrt()
}

#[inline]
fn bs_price_delta(
    spot: f64,
    strike: f64,
    rate: f64,
    div: f64,
    t: f64,
    sig0: f64,
    is_call: bool,
) -> (f64, f64) {
    let df = (-rate * t).exp();
    let dq = (-div * t).exp();
    let fwd_disc = spot * dq;
    let sd = sig0 * t.sqrt();
    if sd > 1e-12 {
        let d1 = (log_ratio(spot, strike) + (rate - div + 0.5 * sig0 * sig0) * t) / sd;
        let d2 = d1 - sd;
        if is_call {
            (
                fwd_disc * norm_cdf(d1) - df * strike * norm_cdf(d2),
                dq * norm_cdf(d1),
            )
        } else {
            (
                df * strike * norm_cdf(-d2) - fwd_disc * norm_cdf(-d1),
                -dq * norm_cdf(-d1),
            )
        }
    } else if is_call {
        if fwd_disc > df * strike {
            (fwd_disc - df * strike, dq)
        } else {
            (0.0, 0.0)
        }
    } else if df * strike > fwd_disc {
        (df * strike - fwd_disc, -dq)
    } else {
        (0.0, 0.0)
    }
}

#[inline]
fn asian_fwd_disc(spec: &HestonMlmcSpec<f64>, df: f64, m: usize) -> f64 {
    let rq = spec.rate - spec.dividend;
    let h = spec.maturity / (m as f64);
    let rqh = rq * h;
    let den = rqh.exp_m1();
    if den == 0.0 {
        df * spec.spot
    } else {
        let num = (rq * spec.maturity).exp_m1();
        df * spec.spot * (0.5 / (m as f64)) * (1.0 + rqh.exp()) * (num / den)
    }
}

#[inline]
fn bs_asian_call_approx(asian_fwd: f64, strike_disc: f64, t: f64, sig0: f64) -> (f64, f64) {
    let sd = (sig0 / 3.0_f64.sqrt()) * t.sqrt();
    if sd > 1e-12 && asian_fwd > 0.0 && strike_disc > 0.0 {
        let d1 = log_ratio(asian_fwd, strike_disc) / sd + 0.5 * sd;
        let d2 = d1 - sd;
        let n1 = norm_cdf(d1);
        (asian_fwd * n1 - strike_disc * norm_cdf(d2), n1)
    } else if asian_fwd > strike_disc {
        (asian_fwd - strike_disc, 1.0)
    } else {
        (0.0, 0.0)
    }
}

/// Thalmaier random-clock Bismut-Elworthy-Li (BEL) Malliavin Vega tangent and weight state
/// for Feller-violating / borderline Heston regimes (`!is_feller_safe`).
#[derive(Clone, Copy)]
struct BelVegaState {
    k: f64,
    y: f64,
    dln_s: f64,
    dmu_s: f64,
    div_t: f64,
    d_asian_i: f64,
    w: f64,
    surv: f64,
    d_surv: f64,
}

impl BelVegaState {
    #[inline]
    fn new(v0: f64) -> Self {
        Self {
            k: 1.0,
            y: 2.0 * v0.sqrt(),
            dln_s: 0.0,
            dmu_s: 0.0,
            div_t: 0.0,
            d_asian_i: 0.0,
            w: 0.0,
            surv: 1.0,
            d_surv: 0.0,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step_core(
        &mut self,
        spec: &HestonMlmcSpec<f64>,
        rho_perp: f64,
        h: f64,
        v: f64,
        dw_v: f64,
        dw_p: f64,
    ) -> (f64, f64) {
        let dln_s_prev = self.dln_s;
        let y_before = self.y;
        if self.k > 0.0 && self.y != 0.0 && v > 0.0 {
            let sqrt_h = h.sqrt();
            let sqrt_v = v.sqrt();
            let z_v = dw_v / sqrt_h;
            let z_p = dw_p / sqrt_h;
            let v_low = 0.25 * spec.v0;
            let v_hi = 0.20 * spec.v0;
            let v_lo = 0.05 * spec.v0;
            let dk = if v <= v_low {
                self.k
            } else {
                let gap = v - v_low;
                (h / BEL_C_BUDGET * spec.sigma_v * spec.sigma_v * v / (gap * gap)).min(self.k)
            };
            let lam = dk / self.k;
            let v_next = v + spec.kappa * (spec.theta - v) * h + spec.sigma_v * sqrt_v * dw_v;
            let (chi, dchi) = if lam < 1.0 && v_next < v_hi {
                if v_next <= v_lo {
                    (0.0, 0.0)
                } else {
                    let span = v_hi - v_lo;
                    let s = (v_next - v_lo) / span;
                    (s * s * (3.0 - 2.0 * s), 6.0 * s * (1.0 - s) / span)
                }
            } else {
                (1.0, 0.0)
            };
            let keep = (1.0 - lam) * chi;
            let w_frac = 1.0 - keep;
            let y_raw =
                ((1.0 - spec.kappa * h) + (spec.sigma_v * sqrt_h / (2.0 * sqrt_v)) * z_v) * self.y;
            let denom = spec.sigma_v * sqrt_v * sqrt_h;
            let xi = (w_frac / denom) * y_raw;
            let dxi = -(1.0 - lam) * dchi * y_raw + w_frac * (self.y / (2.0 * v));
            self.w += z_v * xi - dxi;
            let sva_sh_xi = (w_frac * y_raw) / spec.sigma_v;
            self.dln_s += (-0.5 * h) * self.y
                + (sqrt_h / (2.0 * sqrt_v)) * self.y * (spec.rho * z_v + rho_perp * z_p)
                - spec.rho * sva_sh_xi;
            self.dmu_s += (-0.5 * h) * self.y
                + (sqrt_h / (2.0 * sqrt_v)) * self.y * (spec.rho * z_v)
                - spec.rho * sva_sh_xi;
            self.div_t += self.y * h;
            self.y = keep * y_raw;
            self.k = (self.k - dk) * chi;
        }
        (dln_s_prev, y_before)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step_full(
        &mut self,
        spec: &HestonMlmcSpec<f64>,
        ln_s0: f64,
        rho_perp: f64,
        h: f64,
        v_prev: f64,
        ln_s_prev: f64,
        ln_s_next: f64,
        dw_v: f64,
        dw_p: f64,
        barrier_cfg: Option<(f64, bool, bool)>,
        track_asian: bool,
    ) -> (f64, f64) {
        let (dln_s_prev, y_before) = self.step_core(spec, rho_perp, h, v_prev, dw_v, dw_p);
        if track_asian {
            let r_prev = (ln_s_prev - ln_s0).exp();
            let r_next = (ln_s_next - ln_s0).exp();
            self.d_asian_i += 0.5 * (r_prev * dln_s_prev + r_next * self.dln_s) * h;
        }
        if let Some((ln_barrier, is_down, true)) = barrier_cfg
            && (self.surv != 0.0 || self.d_surv != 0.0)
        {
            let v_pos = v_prev.max(0.0);
            let dvar = if v_pos > 0.0 { y_before * h } else { 0.0 };
            let (p, dp) = barrier_bridge_ln_var_deriv(
                ln_s_prev,
                dln_s_prev,
                ln_s_next,
                self.dln_s,
                ln_barrier,
                v_pos * h,
                dvar,
                is_down,
            );
            self.d_surv = self.d_surv * p + self.surv * dp;
            self.surv *= p;
        }
        (dln_s_prev, y_before)
    }
}

#[derive(Clone, Copy)]
struct HestonState {
    ln_s: f64,
    v: f64,
    /// Integrated variance `I_0 = sum v_m^+ h` over macro-step `[0, h0]`.
    i0: f64,
    /// Orthogonal Brownian integral `J_0 = sum sqrt(v_m^+) dW_perp` over `[0, h0]`.
    j0: f64,
    /// Total integrated variance `I_T = sum v_m^+ h` and orthogonal integral `J_T` over `[0, T]`.
    i_total: f64,
    j_total: f64,
    /// Survival probability on `[h0, T]` (bridge) and across `[0, T]` (discrete indicator).
    surv_rest: f64,
    surv_all: f64,
    /// Trapezoidal integrals of `S_t / S_0` on `[0, h0]` and `[h0, T]`, plus `I_v`-weighted
    /// moments on `[0, h0]` for exact Willard-conditioned `Z_{perp,0}` IBP Asian Gamma.
    asian_i0: f64,
    asian_ir: f64,
    asian_m1: f64,
    asian_m2: f64,
    /// First-step Gaussian draws and variance for exact step-0 bivariate LRM (`NaiveIndicator`).
    step0_zv: f64,
    step0_zp: f64,
    step0_h: f64,
    step0_v_pos: f64,
    step0_set: bool,
    /// Exact `Z^s`-rotated multi-step Gaussian score for Feller-safe `NaiveIndicator` barriers.
    rot_vega_score: f64,
    y_rot: f64,
    /// Pure pathwise variance-path tangent for Feller-safe `NaiveIndicator` digital Willard score.
    dmu_t: f64,
    di_total: f64,
    dv_path: f64,
}

impl HestonState {
    #[inline]
    fn new(ln_s0: f64, v0: f64) -> Self {
        let two_sig0 = 2.0 * v0.sqrt();
        Self {
            ln_s: ln_s0,
            v: v0,
            i0: 0.0,
            j0: 0.0,
            i_total: 0.0,
            j_total: 0.0,
            surv_rest: 1.0,
            surv_all: 1.0,
            asian_i0: 0.0,
            asian_ir: 0.0,
            asian_m1: 0.0,
            asian_m2: 0.0,
            step0_zv: 0.0,
            step0_zp: 0.0,
            step0_h: 0.0,
            step0_v_pos: 0.0,
            step0_set: false,
            rot_vega_score: 0.0,
            y_rot: two_sig0,
            dmu_t: 0.0,
            di_total: 0.0,
            dv_path: two_sig0,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        spec: &HestonMlmcSpec<f64>,
        ln_s0: f64,
        rho_perp: f64,
        h: f64,
        dw_v: f64,
        dw_perp: f64,
        in_first_macro: bool,
        barrier_cfg: Option<(f64, bool, bool)>,
        mut macro0_segs: Option<&mut Vec<Macro0BridgeSeg>>,
        track_asian: bool,
        track_rot_vega: bool,
        track_willard_pathwise: bool,
    ) {
        let ln_s_prev = self.ln_s;
        let iv_prev = self.i0;
        let v_pos = self.v.max(0.0);
        let sqrt_v = v_pos.sqrt();
        let dw_s = spec.rho * dw_v + rho_perp * dw_perp;

        if !self.step0_set {
            let inv_sqrt_h = 1.0 / h.sqrt();
            self.step0_zv = dw_v * inv_sqrt_h;
            self.step0_zp = dw_perp * inv_sqrt_h;
            self.step0_h = h;
            self.step0_v_pos = v_pos;
            self.step0_set = true;
        }
        if track_rot_vega && v_pos > 1e-24 && self.y_rot != 0.0 {
            let sqrt_h = h.sqrt();
            let z_v = dw_v / sqrt_h;
            let z_p = dw_perp / sqrt_h;
            let z_s = spec.rho * z_v + rho_perp * z_p;
            let z_q = rho_perp * z_v - spec.rho * z_p;
            self.rot_vega_score +=
                (self.y_rot / (2.0 * v_pos)) * (z_s * z_s - 1.0 - sqrt_v * sqrt_h * z_s);
            self.y_rot *= 1.0 - spec.kappa * h
                + 0.5 * spec.rho * spec.sigma_v * h
                + (rho_perp * spec.sigma_v * sqrt_h / (2.0 * sqrt_v)) * z_q;
        }
        if track_willard_pathwise && v_pos > 1e-24 && self.dv_path != 0.0 {
            self.dmu_t += (-0.5 * h + 0.5 * spec.rho * dw_v / sqrt_v) * self.dv_path;
            self.di_total += self.dv_path * h;
            self.dv_path *= (1.0 - spec.kappa * h) + (0.5 * spec.sigma_v * dw_v / sqrt_v);
        }

        self.i_total += v_pos * h;
        self.j_total += sqrt_v * dw_perp;
        if in_first_macro {
            self.i0 += v_pos * h;
            self.j0 += sqrt_v * dw_perp;
        }

        self.ln_s += (spec.rate - spec.dividend - 0.5 * v_pos) * h + sqrt_v * dw_s;
        self.v += spec.kappa * (spec.theta - v_pos) * h + spec.sigma_v * sqrt_v * dw_v;

        if track_asian {
            let r_prev = (ln_s_prev - ln_s0).exp();
            let r_next = (self.ln_s - ln_s0).exp();
            let half_h = 0.5 * h;
            if in_first_macro {
                let iv_next = self.i0;
                self.asian_i0 += (r_prev + r_next) * half_h;
                self.asian_m1 += (iv_prev * r_prev + iv_next * r_next) * half_h;
                self.asian_m2 += (iv_prev * iv_prev * r_prev + iv_next * iv_next * r_next) * half_h;
            } else {
                self.asian_ir += (r_prev + r_next) * half_h;
            }
        }

        if let Some((ln_barrier, is_down, use_bridge)) = barrier_cfg {
            if use_bridge {
                if in_first_macro {
                    if let Some(ref mut segs) = macro0_segs {
                        segs.push(Macro0BridgeSeg {
                            ln_sa: ln_s_prev,
                            ln_sb: self.ln_s,
                            iv_a: iv_prev,
                            iv_b: self.i0,
                            var: v_pos * h,
                        });
                    }
                } else if self.surv_rest != 0.0 {
                    self.surv_rest *=
                        barrier_bridge_ln_var(ln_s_prev, self.ln_s, ln_barrier, v_pos * h, is_down);
                }
            } else if self.surv_all != 0.0 {
                let alive = if is_down {
                    self.ln_s > ln_barrier
                } else {
                    self.ln_s < ln_barrier
                };
                if !alive {
                    self.surv_all = 0.0;
                }
            }
        }
    }
}

#[inline]
fn heston_bivariate_step0_vega(spec: &HestonMlmcSpec<f64>, rho_perp: f64, st: &HestonState) -> f64 {
    if spec.v0 <= 0.0 || !st.step0_set {
        return 0.0;
    }
    let sig0 = spec.v0.sqrt();
    let h = st.step0_h;
    let sqrt_h = h.sqrt();
    let denom = spec.sigma_v * sqrt_h;
    if denom <= 0.0 {
        return 0.0;
    }
    let (zv, zp) = (st.step0_zv, st.step0_zp);
    let mean_v_coeff = 2.0 * (1.0 - spec.kappa * h) / denom;
    (zv * zv - 1.0 + zp * zp - 1.0) / sig0 + mean_v_coeff * (zv - (spec.rho / rho_perp) * zp)
        - (sqrt_h / rho_perp) * zp
}

#[inline]
fn eval_heston_primal_payoff(
    spec: &HestonMlmcSpec<f64>,
    payoff: &MlmcPayoff<f64>,
    df: f64,
    st: &HestonPrimal,
    s_t: f64,
) -> f64 {
    match *payoff {
        MlmcPayoff::EuropeanCall { strike } => {
            if s_t > strike {
                df * (s_t - strike)
            } else {
                0.0
            }
        }
        MlmcPayoff::EuropeanPut { strike } => {
            if s_t < strike {
                df * (strike - s_t)
            } else {
                0.0
            }
        }
        MlmcPayoff::ArithmeticAsianCall { strike } => {
            let avg = spec.spot * (st.asian_i / spec.maturity);
            if avg > strike {
                df * (avg - strike)
            } else {
                0.0
            }
        }
        MlmcPayoff::DigitalCall { strike, payout } | MlmcPayoff::DigitalPut { strike, payout } => {
            let is_call = matches!(payoff, MlmcPayoff::DigitalCall { .. });
            let itm = if is_call { s_t > strike } else { s_t < strike };
            if itm { payout * df } else { 0.0 }
        }
        MlmcPayoff::DownAndOutCall { strike, .. } | MlmcPayoff::UpAndOutCall { strike, .. } => {
            if st.surv == 0.0 {
                return 0.0;
            }
            if s_t > strike {
                st.surv * df * (s_t - strike)
            } else {
                0.0
            }
        }
        MlmcPayoff::DownAndOutPut { strike, .. } | MlmcPayoff::UpAndOutPut { strike, .. } => {
            if st.surv == 0.0 {
                return 0.0;
            }
            if s_t < strike {
                st.surv * df * (strike - s_t)
            } else {
                0.0
            }
        }
        MlmcPayoff::BasketCall { .. } | MlmcPayoff::BasketPut { .. } => unreachable!(),
    }
}

fn eval_heston_coupled_sample(
    spec: &HestonMlmcSpec<f64>,
    payoff: &MlmcPayoff<f64>,
    method: MlmcDiscontinuousMethod,
    level: usize,
    path_key: u64,
) -> CoupledSample {
    if spec.sigma_v == 0.
        && let Some((strike, payout, dir)) = vibrato_digital(payoff, method)
    {
        // Both spot drivers are conditionally Gaussian. Retain the requested
        // full-truncation grid and differentiate it with theta held fixed.
        let terminal = |steps: usize| {
            let h = spec.maturity / steps as f64;
            let (mut v, mut dv) = (spec.v0, 2. * spec.v0.sqrt());
            let (mut v_sum, mut dv_sum) = (0., 0.);
            for _ in 0..steps {
                if v > 0. {
                    v_sum += v;
                    dv_sum += dv;
                    dv -= spec.kappa * dv * h;
                }
                v += spec.kappa * (spec.theta - v.max(0.)) * h;
            }
            // Take the square roots before multiplying to retain subnormal v.
            let sd = v_sum.sqrt() * h.sqrt();
            let law = DigitalLaw {
                shape: 0.,
                log_forward: (spec.rate - spec.dividend)
                    .mul_add(spec.maturity, log_ratio(spec.spot, strike)),
                sd,
                cash: payout * (-spec.rate * spec.maturity).exp(),
                dir,
            };
            law.greeks(
                spec.spot,
                if sd > 0. {
                    0.5 * dv_sum / v_sum.sqrt() * h.sqrt()
                } else {
                    0.
                },
            )
        };
        let n = spec.base_steps << level;
        let mut sample = CoupledSample::zeros(1);
        if level == 0 {
            sample.set_1d(terminal(n), (0., 0., 0., 0.), n as f64);
        } else {
            sample.set_1d(terminal(n), terminal(n / 2), (n + n / 2) as f64);
        }
        return sample;
    }
    if let Some((barrier, is_down)) = barrier_params(payoff)
        && !barrier_alive(spec.spot, barrier, is_down)
    {
        let mut s = CoupledSample::zeros(1);
        s.work = 1.0;
        return s;
    }
    if level == 0 {
        let pos = eval_heston_one_sign(spec, payoff, method, 0, path_key, 1.0);
        let neg = eval_heston_one_sign(spec, payoff, method, 0, path_key, -1.0);
        let mut out = CoupledSample::zeros(1);
        out.add_scaled(&pos, 0.5);
        out.add_scaled(&neg, 0.5);
        return out;
    }
    eval_heston_one_sign(spec, payoff, method, level, path_key, 1.0)
}

/// Willard (1997) variance-conditioned Heston Digital estimator for `VibratoSplit` and
/// `VibratoAdaptiveBranch`. Conditional on the variance trajectory `W^v` over `[0, T]`,
/// `ln S_T | W^v ~ N(mu_T, rho_perp^2 * I_T)` with `O(1)` variance `rho_perp^2 * I_T`
/// independent of step size `h_f`, yielding exact telescoping, smooth analytical Delta/Gamma,
/// and a pathwise Vega in the Feller-safe regime.
#[allow(clippy::too_many_arguments)]
fn eval_heston_digital_vibrato(
    spec: &HestonMlmcSpec<f64>,
    strike: f64,
    payout: f64,
    dir: f64,
    level: usize,
    path_key: u64,
    sign: f64,
) -> CoupledSample {
    let m0 = spec.base_steps;
    let t = spec.maturity;
    let scale = payout * (-spec.rate * t).exp();
    let log_forward = (spec.rate - spec.dividend).mul_add(t, log_ratio(spec.spot, strike));
    let rho_perp = (1.0 - spec.rho * spec.rho).sqrt();
    let sig0 = spec.v0.sqrt();
    let use_bel_vega = !is_feller_safe(spec) && spec.v0 > 0.0;

    // Express the BEL martingale control in forward units. Its delta
    // multiplier then needs neither a spot division nor an inverse discount.
    let sd_bs = sig0 * t.sqrt();
    let (bs_dig, alpha_cv) = if use_bel_vega && sd_bs > 0. {
        let d2 = log_forward / sd_bs - 0.5 * sd_bs;
        (
            scale * norm_cdf(dir * d2),
            0.5 * dir * scale * norm_pdf(d2) / sd_bs,
        )
    } else {
        (0.0, 0.0)
    };

    #[derive(Clone, Copy)]
    struct WillardState {
        v: f64,
        v_sum: f64,
        shock: f64,
        dv: f64,
        dv_sum: f64,
        dshock: f64,
        bel: Option<BelVegaState>,
    }
    let initial = WillardState {
        v: spec.v0,
        v_sum: 0.,
        shock: 0.,
        dv: 2. * sig0,
        dv_sum: 0.,
        dshock: 0.,
        bel: use_bel_vega.then(|| BelVegaState::new(spec.v0)),
    };
    let step = |st: &mut WillardState, h: f64, dw_v: f64| {
        let v = st.v.max(0.);
        let root = v.sqrt();
        if let Some(b) = &mut st.bel {
            b.step_core(spec, rho_perp, h, st.v, dw_v, 0.);
        } else if v > 0. {
            // Differentiate the full-truncation step with respect to sqrt(v0).
            // A central difference of two near-equal CDFs loses this signal.
            let droot = 0.5 * st.dv / root;
            st.dshock += spec.rho * droot * dw_v;
            st.dv_sum += st.dv;
            st.dv += spec.sigma_v * droot * dw_v - spec.kappa * st.dv * h;
        }
        st.shock += spec.rho * root * dw_v;
        st.v_sum += v;
        st.v += spec.kappa * (spec.theta - v) * h + spec.sigma_v * root * dw_v;
    };

    let eval = |st: &WillardState, h: f64| {
        let root_iv = st.v_sum.sqrt() * h.sqrt();
        let sd = rho_perp * root_iv;
        let m = log_forward + st.shock;
        if sd == 0. {
            let itm = dir * m > 0.;
            return (if itm { scale } else { 0. }, 0., 0., 0., 0.);
        }
        let z = m / sd;
        let d = z - 0.5 * root_iv / rho_perp;
        let price = scale * norm_cdf(dir * d);
        let density = dir * scale * norm_pdf(d);
        let delta = (density / sd) / spec.spot;
        let gamma = if density == 0. {
            0.
        } else {
            -delta * ((d + sd) / sd) / spec.spot
        };
        let (vega, p_adj) = if let Some(b) = st.bel {
            let log_growth = st.shock - 0.5 * spec.rho * spec.rho * (st.v_sum * h);
            let d_growth = b.dmu_s + 0.5 * rho_perp * rho_perp * b.div_t;
            let cv_pay = bs_dig + alpha_cv * log_growth.exp_m1();
            let cv_dpay = alpha_cv * log_growth.exp() * d_growth;
            let padj = price - cv_pay;
            let dpay = if density == 0. {
                0.
            } else {
                density * (b.dmu_s - d * rho_perp * (0.5 * b.div_t / root_iv)) / sd
            };
            ((dpay - cv_dpay) + padj * b.w, padj)
        } else if density == 0. {
            (0., 0.)
        } else {
            let d_root_iv = 0.5 * st.dv_sum / st.v_sum.sqrt() * h.sqrt();
            let d_z = (st.dshock - z * rho_perp * d_root_iv) / sd;
            (density * (d_z - 0.5 * d_root_iv / rho_perp), 0.)
        };
        (price, delta, gamma, vega, p_adj)
    };

    let mut rng = PhiloxNormalCursor::new(path_key, 0);
    let mut out = CoupledSample::zeros(1);
    let mut sf = initial;
    if level == 0 {
        let h0 = t / (m0 as f64);
        let sqrt_h0 = h0.sqrt();
        for _ in 0..m0 {
            step(&mut sf, h0, sqrt_h0 * sign * rng.next_normal());
        }
        let g = eval(&sf, h0);
        out.set_1d((g.0, g.1, g.2, g.3), (0.0, 0.0, 0.0, 0.0), m0 as f64);
        return out;
    }

    let m_c = m0 << (level - 1);
    let h_c = t / (m_c as f64);
    let h_f = 0.5 * h_c;
    let sqrt_hf = h_f.sqrt();
    let use_v0_orth_cv = use_bel_vega
        && ((h_f / BEL_C_BUDGET) * spec.sigma_v * spec.sigma_v * spec.v0
            / (0.75 * spec.v0).powi(2))
            >= 1.0;
    let mut sfa = initial;
    let mut sc = initial;
    let mut v0_orth = 0.0_f64;
    for k in 0..m_c {
        let dw_v1 = sqrt_hf * sign * rng.next_normal();
        let dw_v2 = sqrt_hf * sign * rng.next_normal();
        if k == 0 && use_v0_orth_cv {
            v0_orth = ((dw_v1 - dw_v2) / sqrt_hf) * FRAC_1_SQRT_2;
        }
        step(&mut sf, h_f, dw_v1);
        step(&mut sf, h_f, dw_v2);
        step(&mut sfa, h_f, dw_v2);
        step(&mut sfa, h_f, dw_v1);
        step(&mut sc, h_c, dw_v1 + dw_v2);
    }
    let gf = eval(&sf, h_f);
    let gfa = eval(&sfa, h_f);
    let gc = eval(&sc, h_c);
    let gc_vega = if use_v0_orth_cv {
        gc.3 + gc.4 * (0.5 / sig0) * (v0_orth * v0_orth - 1.0)
    } else {
        gc.3
    };
    out.set_1d(
        (
            gf.0.midpoint(gfa.0),
            gf.1.midpoint(gfa.1),
            gf.2.midpoint(gfa.2),
            gf.3.midpoint(gfa.3),
        ),
        (gc.0, gc.1, gc.2, gc_vega),
        (5 * m_c) as f64,
    );
    out
}

fn eval_heston_one_sign(
    spec: &HestonMlmcSpec<f64>,
    payoff: &MlmcPayoff<f64>,
    method: MlmcDiscontinuousMethod,
    level: usize,
    path_key: u64,
    sign: f64,
) -> CoupledSample {
    if let Some((strike, payout, dir)) = vibrato_digital(payoff, method) {
        return eval_heston_digital_vibrato(spec, strike, payout, dir, level, path_key, sign);
    }
    let m0 = spec.base_steps;
    let t = spec.maturity;
    let df = (-spec.rate * t).exp();
    let rho_perp = (1.0 - spec.rho * spec.rho).sqrt();

    let is_digital = matches!(
        payoff,
        MlmcPayoff::DigitalCall { .. } | MlmcPayoff::DigitalPut { .. }
    );
    let use_bridge = method == MlmcDiscontinuousMethod::BrownianBridgeBarrier;
    // Center at the initial spot near knock-out. Subtracting separately
    // rounded logarithms can erase or multiply a one-ulp barrier gap.
    let barrier = barrier_params(payoff);
    let relative = barrier.is_some_and(|(b, _)| (spec.spot - b).abs() <= f64::EPSILON.sqrt() * b);
    let ln_s0 = if relative { 0. } else { spec.spot.ln() };
    let barrier_cfg = barrier.map(|(b, down)| {
        let log_b = if relative {
            log_ratio(b, spec.spot)
        } else {
            b.ln()
        };
        (log_b, down, use_bridge)
    });
    let terminal = |x: f64| {
        if relative {
            spot_from_log_return(spec.spot, x)
        } else {
            x.exp()
        }
    };
    let track_asian = matches!(payoff, MlmcPayoff::ArithmeticAsianCall { .. });

    let feller_safe = is_feller_safe(spec);
    let small_sv = is_small_sigma_v(spec);
    let sig0 = spec.v0.sqrt();
    let is_naive_barrier =
        method == MlmcDiscontinuousMethod::NaiveIndicator && barrier_cfg.is_some();
    let is_naive_digital = method == MlmcDiscontinuousMethod::NaiveIndicator && is_digital;
    let use_crn_vega = !is_naive_barrier && !is_naive_digital && feller_safe && spec.v0 > 0.0;
    let use_bel_vega = !is_naive_barrier
        && ((is_naive_digital && !small_sv) || (!is_naive_digital && !feller_safe))
        && spec.v0 > 0.0;
    let track_rot_vega = is_naive_barrier && small_sv && spec.v0 > 0.0;
    let track_willard_pathwise = is_naive_digital && small_sv && spec.v0 > 0.0;

    let (v_up, v_dn, inv_2d) = if use_crn_vega {
        let base_d = 1e-4 * sig0.max(0.05);
        let delta_sig = if sig0 > 2.0 * base_d {
            base_d
        } else {
            0.25 * sig0
        };
        (
            (sig0 + delta_sig).powi(2),
            (sig0 - delta_sig).powi(2),
            0.5 / delta_sig,
        )
    } else {
        (spec.v0, spec.v0, 0.0)
    };
    let fwd_disc = spot_from_log_return(spec.spot, -spec.dividend * t);

    // Dimensionless Willard-conditioned first-macro-step log-spot LRM scores given W^v:
    // ln S_{h0} = ln S_0 + drift(W^v) + rho_perp * sqrt(I_0) * Z_perp, Z_perp = J_0 / sqrt(I_0).
    let heston_lrm_log = |st: &HestonState| -> (f64, f64) {
        if st.i0 <= 1e-24 {
            return (0.0, 0.0);
        }
        let sqrt_i0 = st.i0.sqrt();
        let sd0 = rho_perp * sqrt_i0;
        if sd0 <= 1e-24 {
            return (0.0, 0.0);
        }
        let z_perp = st.j0 / sqrt_i0;
        let wd_log = z_perp / sd0;
        let wg_log = ((z_perp * z_perp - 1.0 - sd0 * z_perp) / sd0) / sd0;
        (wd_log, wg_log)
    };

    let eval_state = |st: &HestonState,
                      crn: Option<(&HestonPrimal, &HestonPrimal)>,
                      bel: Option<&BelVegaState>,
                      segs: &[Macro0BridgeSeg],
                      m_steps: usize|
     -> (f64, f64, f64, f64, f64) {
        let crn_vega = if let Some((p_up, p_dn)) = crn {
            let vp = eval_heston_primal_payoff(spec, payoff, df, p_up, terminal(p_up.ln_s));
            let vm = eval_heston_primal_payoff(spec, payoff, df, p_dn, terminal(p_dn.ln_s));
            (vp - vm) * inv_2d
        } else {
            0.0
        };
        let s_t = terminal(st.ln_s);
        match *payoff {
            MlmcPayoff::EuropeanCall { strike } | MlmcPayoff::EuropeanPut { strike } => {
                let is_call = matches!(payoff, MlmcPayoff::EuropeanCall { .. });
                let (_, wg_log) = heston_lrm_log(st);
                let fwd_s = spot_from_log_return(spec.spot, (spec.rate - spec.dividend) * t);
                let cv = df
                    * if is_call {
                        (fwd_s - strike).max(0.0)
                    } else {
                        (strike - fwd_s).max(0.0)
                    };
                let (pay, delta, itm_sign) = if is_call {
                    if s_t > strike {
                        (df * (s_t - strike), df * s_t / spec.spot, 1.0)
                    } else {
                        (0.0, 0.0, 0.0)
                    }
                } else if s_t < strike {
                    (df * (strike - s_t), -df * s_t / spec.spot, -1.0)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let gamma = (((pay - cv) / spec.spot) * wg_log) / spec.spot;
                let (vega, p_adj) = if let Some(b) = bel {
                    let (bs_p, bs_d) = bs_price_delta(
                        spec.spot,
                        strike,
                        spec.rate,
                        spec.dividend,
                        t,
                        sig0,
                        is_call,
                    );
                    let cv_pay = bs_p + bs_d * (df * s_t - fwd_disc);
                    let cv_dpay = bs_d * (df * s_t * b.dln_s);
                    let dpay = itm_sign * df * s_t * b.dln_s;
                    let padj = pay - cv_pay;
                    ((dpay - cv_dpay) + padj * b.w, padj)
                } else {
                    (crn_vega, 0.0)
                };
                (pay, delta, gamma, vega, p_adj)
            }
            MlmcPayoff::ArithmeticAsianCall { strike } => {
                let a = (st.asian_i0 + st.asian_ir) / t;
                let avg = spec.spot * a;
                let (pay, delta, gamma, itm) = if avg > strike {
                    let gam = if st.i0 > 1e-24 {
                        let sqrt_i0 = st.i0.sqrt();
                        let sd0 = rho_perp * sqrt_i0;
                        let z_perp = st.j0 / sqrt_i0;
                        let c = rho_perp / sqrt_i0;
                        let da_dz = (c * st.asian_m1 + sd0 * st.asian_ir) / t;
                        let d2a_dz = (c * c * st.asian_m2 + sd0 * sd0 * st.asian_ir) / t;
                        if da_dz > 1e-15 * a {
                            let inv_da = 1.0 / da_dz;
                            df * (z_perp * a * a * inv_da - 2.0 * a
                                + a * a * d2a_dz * inv_da * inv_da)
                                / spec.spot
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    (df * (avg - strike), df * a, gam, true)
                } else {
                    (0.0, 0.0, 0.0, false)
                };
                let (vega, p_adj) = if let Some(b) = bel {
                    let afwd = asian_fwd_disc(spec, df, m_steps);
                    let (bs_ap, bs_ad) = bs_asian_call_approx(afwd, df * strike, t, sig0);
                    let d_avg = spec.spot * (b.d_asian_i / t);
                    let dpay = if itm { df * d_avg } else { 0.0 };
                    let cv_pay = bs_ap + bs_ad * (df * avg - afwd);
                    let cv_dpay = bs_ad * (df * d_avg);
                    let padj = pay - cv_pay;
                    ((dpay - cv_dpay) + padj * b.w, padj)
                } else {
                    (crn_vega, 0.0)
                };
                (pay, delta, gamma, vega, p_adj)
            }
            MlmcPayoff::DigitalCall { strike, payout }
            | MlmcPayoff::DigitalPut { strike, payout } => {
                let is_call = matches!(payoff, MlmcPayoff::DigitalCall { .. });
                let scale = payout * df;
                let cv = 0.5 * scale;
                let (wd_log, wg_log) = heston_lrm_log(st);
                let itm = if is_call { s_t > strike } else { s_t < strike };
                let val = if itm { scale } else { 0.0 };
                let c = val - cv;
                // Exact W^v-conditioned Willard single-Gaussian terminal score (never divides
                // by sigma_v or sqrt(h)): pure pathwise in Regime 1, Thalmaier BEL in Regime 2.
                let w_veg = if spec.v0 > 0.0 && st.i_total > 1e-24 && rho_perp > 1e-12 {
                    let sqrt_it = st.i_total.sqrt();
                    let sd_t = rho_perp * sqrt_it;
                    let z_p_t = st.j_total / sqrt_it;
                    let (dmu_t, di_t, w_bel_v) = if let Some(b) = bel {
                        (b.dmu_s, b.div_t, b.w)
                    } else {
                        (st.dmu_t, st.di_total, 0.0)
                    };
                    w_bel_v
                        + (dmu_t / sd_t) * z_p_t
                        + (di_t / (2.0 * st.i_total)) * (z_p_t * z_p_t - 1.0)
                } else {
                    0.0
                };
                (
                    val,
                    (c * wd_log) / spec.spot,
                    ((c * wg_log) / spec.spot) / spec.spot,
                    c * w_veg,
                    c,
                )
            }
            MlmcPayoff::DownAndOutCall { strike, .. }
            | MlmcPayoff::UpAndOutCall { strike, .. }
            | MlmcPayoff::DownAndOutPut { strike, .. }
            | MlmcPayoff::UpAndOutPut { strike, .. } => {
                let is_call = matches!(
                    payoff,
                    MlmcPayoff::DownAndOutCall { .. } | MlmcPayoff::UpAndOutCall { .. }
                );
                let (ln_barrier, is_down, _) = barrier_cfg.expect("barrier payoff");
                let dir_sign = if is_call { 1.0 } else { -1.0 };
                let (g, itm) = if is_call {
                    if s_t > strike {
                        (df * (s_t - strike), true)
                    } else {
                        (0.0, false)
                    }
                } else if s_t < strike {
                    (df * (strike - s_t), true)
                } else {
                    (0.0, false)
                };
                if use_bridge {
                    let bel_vega = if let Some(b) = bel {
                        let dg = if itm {
                            dir_sign * df * s_t * b.dln_s
                        } else {
                            0.0
                        };
                        (b.d_surv * g + b.surv * dg) + (b.surv * g) * b.w
                    } else {
                        crn_vega
                    };
                    let r_payoff = st.surv_rest * g;
                    if r_payoff == 0.0 {
                        return (0.0, 0.0, 0.0, bel_vega, 0.0);
                    }
                    let p0_jet = eval_macro0_bridge_jet(segs, st.i0, ln_barrier, is_down);
                    let p0 = p0_jet.val;
                    if p0 == 0.0 {
                        return (0.0, 0.0, 0.0, bel_vega, 0.0);
                    }
                    if st.i_total <= 1e-24 {
                        return (
                            p0 * r_payoff,
                            p0 * st.surv_rest * dir_sign * df * s_t / spec.spot,
                            0.0,
                            0.0,
                            0.0,
                        );
                    }
                    let dp0_log = p0_jet.d1[0];
                    let d2p0_log = p0_jet.d2[0][0] - dp0_log;
                    let (wd_log, wg_log) = heston_lrm_log(st);
                    let r_over_s0 = r_payoff / spec.spot;
                    let delta = (dp0_log + p0 * wd_log) * r_over_s0;
                    let gamma =
                        ((d2p0_log + 2.0 * dp0_log * wd_log + p0 * wg_log) * r_over_s0) / spec.spot;
                    (p0 * r_payoff, delta, gamma, bel_vega, 0.0)
                } else {
                    let val = st.surv_all * g;
                    if val == 0.0 {
                        return (0.0, 0.0, 0.0, 0.0, 0.0);
                    }
                    if st.i_total <= 1e-24 {
                        return (
                            val,
                            st.surv_all * dir_sign * df * s_t / spec.spot,
                            0.0,
                            0.0,
                            0.0,
                        );
                    }
                    let (wd_log, wg_log) = if st.step0_set && st.step0_v_pos > 1e-24 {
                        let sd0 = rho_perp * (st.step0_v_pos * st.step0_h).sqrt();
                        let zp = st.step0_zp;
                        (zp / sd0, ((zp * zp - 1.0 - sd0 * zp) / sd0) / sd0)
                    } else {
                        heston_lrm_log(st)
                    };
                    let val_over_s0 = val / spec.spot;
                    let w_veg = if spec.v0 <= 0.0 {
                        0.0
                    } else if small_sv {
                        st.rot_vega_score
                    } else {
                        heston_bivariate_step0_vega(spec, rho_perp, st)
                    };
                    (
                        val,
                        wd_log * val_over_s0,
                        (wg_log * val_over_s0) / spec.spot,
                        val * w_veg,
                        0.0,
                    )
                }
            }
            MlmcPayoff::BasketCall { .. } | MlmcPayoff::BasketPut { .. } => unreachable!(),
        }
    };

    let mut rng = PhiloxNormalCursor::new(path_key, 0);
    let mut out = CoupledSample::zeros(1);

    if level == 0 {
        let h0 = t / (m0 as f64);
        let sqrt_h0 = h0.sqrt();
        let mut st = HestonState::new(ln_s0, spec.v0);
        let mut crn = use_crn_vega.then(|| {
            (
                HestonPrimal::new(ln_s0, v_up),
                HestonPrimal::new(ln_s0, v_dn),
            )
        });
        let mut bel = use_bel_vega.then(|| BelVegaState::new(spec.v0));
        let mut segs0 = if use_bridge && barrier_cfg.is_some() {
            Vec::with_capacity(1)
        } else {
            Vec::new()
        };
        for k in 0..m0 {
            let dw_v = sqrt_h0 * sign * rng.next_normal();
            let dw_p = sqrt_h0 * sign * rng.next_normal();
            let v_prev = st.v;
            let ln_prev = st.ln_s;
            st.step(
                spec,
                ln_s0,
                rho_perp,
                h0,
                dw_v,
                dw_p,
                k == 0,
                barrier_cfg,
                if k == 0 && use_bridge && barrier_cfg.is_some() {
                    Some(&mut segs0)
                } else {
                    None
                },
                track_asian,
                track_rot_vega,
                track_willard_pathwise,
            );
            if let Some(ref mut b) = bel {
                b.step_full(
                    spec,
                    ln_s0,
                    rho_perp,
                    h0,
                    v_prev,
                    ln_prev,
                    st.ln_s,
                    dw_v,
                    dw_p,
                    barrier_cfg,
                    track_asian,
                );
            }
            if let Some((ref mut p_up, ref mut p_dn)) = crn {
                p_up.step(
                    spec,
                    ln_s0,
                    rho_perp,
                    h0,
                    dw_v,
                    dw_p,
                    barrier_cfg,
                    track_asian,
                );
                p_dn.step(
                    spec,
                    ln_s0,
                    rho_perp,
                    h0,
                    dw_v,
                    dw_p,
                    barrier_cfg,
                    track_asian,
                );
            }
        }
        let g = eval_state(
            &st,
            crn.as_ref().map(|(u, d)| (u, d)),
            bel.as_ref(),
            &segs0,
            m0,
        );
        out.set_1d((g.0, g.1, g.2, g.3), (0.0, 0.0, 0.0, 0.0), m0 as f64);
        return out;
    }

    let m_c = m0 << (level - 1);
    let macro0_coarse = 1_usize << (level - 1);
    let h_c = t / (m_c as f64);
    let h_f = 0.5 * h_c;
    let sqrt_hf = h_f.sqrt();
    let coarse_loop = m_c;
    let use_v0_orth_cv = use_bel_vega
        && ((h_f / BEL_C_BUDGET) * spec.sigma_v * spec.sigma_v * spec.v0
            / (0.75 * spec.v0).powi(2))
            >= 1.0;

    let mut st_f = HestonState::new(ln_s0, spec.v0);
    let mut st_fa = HestonState::new(ln_s0, spec.v0);
    let mut st_c = HestonState::new(ln_s0, spec.v0);
    let mut surv_c_rest_pos = 1.0_f64;
    let mut surv_c_rest_neg = 1.0_f64;
    let mut surv_c_coarse = 1.0_f64;
    let mut w_rot_orth = 0.0_f64;

    let mut crn = use_crn_vega.then(|| {
        (
            HestonPrimal::new(ln_s0, v_up),
            HestonPrimal::new(ln_s0, v_up),
            HestonPrimal::new(ln_s0, v_up),
            1.0_f64,
            1.0_f64,
            HestonPrimal::new(ln_s0, v_dn),
            HestonPrimal::new(ln_s0, v_dn),
            HestonPrimal::new(ln_s0, v_dn),
            1.0_f64,
            1.0_f64,
        )
    });
    let mut bel = use_bel_vega.then(|| {
        (
            BelVegaState::new(spec.v0),
            BelVegaState::new(spec.v0),
            BelVegaState::new(spec.v0),
            1.0_f64,
            0.0_f64,
            1.0_f64,
            0.0_f64,
        )
    });
    let mut v0_orth = 0.0_f64;

    let m0_cap = if use_bridge && barrier_cfg.is_some() {
        macro0_coarse * 2
    } else {
        0
    };
    let mut segs_f = Vec::with_capacity(m0_cap);
    let mut segs_fa = Vec::with_capacity(m0_cap);
    let mut segs_c_pos = Vec::with_capacity(m0_cap);
    let mut segs_c_neg = Vec::with_capacity(m0_cap);

    let step_coarse_primal_bridge = |pr: &mut HestonPrimal,
                                     surv_pos: &mut f64,
                                     surv_neg: &mut f64,
                                     dw_v1: f64,
                                     dw_p1: f64,
                                     dw_v2: f64,
                                     dw_p2: f64,
                                     db_s: f64| {
        let ln_prev = pr.ln_s;
        let v_pos = pr.v.max(0.0);
        let step_bar = if use_bridge { None } else { barrier_cfg };
        pr.step(
            spec,
            ln_s0,
            rho_perp,
            h_c,
            dw_v1 + dw_v2,
            dw_p1 + dw_p2,
            step_bar,
            track_asian,
        );
        if let Some((ln_barrier, is_down, true)) = barrier_cfg {
            let ln_next = pr.ln_s;
            let sqrt_vc = v_pos.sqrt();
            let var_hf = v_pos * h_f;
            for (b_sign, s_surv) in [(1.0, surv_pos), (-1.0, surv_neg)] {
                if *s_surv == 0.0 {
                    continue;
                }
                let ln_mid = 0.5 * (ln_prev + ln_next) + b_sign * sqrt_vc * db_s;
                *s_surv *= barrier_bridge_ln_var(ln_prev, ln_mid, ln_barrier, var_hf, is_down)
                    * barrier_bridge_ln_var(ln_mid, ln_next, ln_barrier, var_hf, is_down);
            }
        }
    };

    let step_fine_heston = |st: &mut HestonState,
                            b: Option<&mut BelVegaState>,
                            segs: Option<&mut Vec<Macro0BridgeSeg>>,
                            in_m0: bool,
                            dw_v: f64,
                            dw_p: f64| {
        let (v_p, ln_p) = (st.v, st.ln_s);
        st.step(
            spec,
            ln_s0,
            rho_perp,
            h_f,
            dw_v,
            dw_p,
            in_m0,
            barrier_cfg,
            segs,
            track_asian,
            track_rot_vega,
            track_willard_pathwise,
        );
        if let Some(b_st) = b {
            b_st.step_full(
                spec,
                ln_s0,
                rho_perp,
                h_f,
                v_p,
                ln_p,
                st.ln_s,
                dw_v,
                dw_p,
                barrier_cfg,
                track_asian,
            );
        }
    };
    let step_primal_pair =
        |pr: &mut HestonPrimal, dw_va: f64, dw_pa: f64, dw_vb: f64, dw_pb: f64| {
            pr.step(
                spec,
                ln_s0,
                rho_perp,
                h_f,
                dw_va,
                dw_pa,
                barrier_cfg,
                track_asian,
            );
            pr.step(
                spec,
                ln_s0,
                rho_perp,
                h_f,
                dw_vb,
                dw_pb,
                barrier_cfg,
                track_asian,
            );
        };

    for k in 0..coarse_loop {
        let in_m0 = k < macro0_coarse;
        let dw_v1 = sqrt_hf * sign * rng.next_normal();
        let dw_p1 = sqrt_hf * sign * rng.next_normal();
        let dw_v2 = sqrt_hf * sign * rng.next_normal();
        let dw_p2 = sqrt_hf * sign * rng.next_normal();
        if k == 0 && use_v0_orth_cv {
            v0_orth = ((dw_v1 - dw_v2) / sqrt_hf) * FRAC_1_SQRT_2;
        }
        let rec_m0 = in_m0 && use_bridge && barrier_cfg.is_some();

        // Fine path f: (1, 2) and antithetic fine path f^a: (2, 1)
        step_fine_heston(
            &mut st_f,
            bel.as_mut().map(|b| &mut b.0),
            rec_m0.then_some(&mut segs_f),
            in_m0,
            dw_v1,
            dw_p1,
        );
        step_fine_heston(
            &mut st_f,
            bel.as_mut().map(|b| &mut b.0),
            rec_m0.then_some(&mut segs_f),
            in_m0,
            dw_v2,
            dw_p2,
        );
        step_fine_heston(
            &mut st_fa,
            bel.as_mut().map(|b| &mut b.1),
            rec_m0.then_some(&mut segs_fa),
            in_m0,
            dw_v2,
            dw_p2,
        );
        step_fine_heston(
            &mut st_fa,
            bel.as_mut().map(|b| &mut b.1),
            rec_m0.then_some(&mut segs_fa),
            in_m0,
            dw_v1,
            dw_p1,
        );

        // Coarse path c with Giles Brownian-bridge midpoint coupling for barriers.
        let (ln_c_prev, iv_c_prev, v_c_prev) = (st_c.ln_s, st_c.i0, st_c.v);
        let v_c_pos = v_c_prev.max(0.0);
        if track_rot_vega && v_c_pos > 1e-24 && st_c.y_rot != 0.0 {
            let z_s_orth =
                (spec.rho * (dw_v1 - dw_v2) + rho_perp * (dw_p1 - dw_p2)) / (SQRT_2 * sqrt_hf);
            w_rot_orth += (st_c.y_rot / (2.0 * v_c_pos)) * (z_s_orth * z_s_orth - 1.0);
        }
        let step_bar_cfg = if use_bridge { None } else { barrier_cfg };
        st_c.step(
            spec,
            ln_s0,
            rho_perp,
            h_c,
            dw_v1 + dw_v2,
            dw_p1 + dw_p2,
            in_m0,
            step_bar_cfg,
            None,
            track_asian,
            track_rot_vega,
            track_willard_pathwise,
        );
        let bel_c_prev = bel.as_mut().map(|b| {
            b.2.step_full(
                spec,
                ln_s0,
                rho_perp,
                h_c,
                v_c_prev,
                ln_c_prev,
                st_c.ln_s,
                dw_v1 + dw_v2,
                dw_p1 + dw_p2,
                None,
                track_asian,
            )
        });
        let db_s = 0.5 * (spec.rho * (dw_v1 - dw_v2) + rho_perp * (dw_p1 - dw_p2));
        if let Some((ln_barrier, is_down, true)) = barrier_cfg {
            let ln_c_next = st_c.ln_s;
            let sqrt_vc = v_c_pos.sqrt();
            let var_hf = v_c_pos * h_f;
            if use_v0_orth_cv && surv_c_coarse != 0.0 {
                surv_c_coarse *=
                    barrier_bridge_ln_var(ln_c_prev, ln_c_next, ln_barrier, v_c_pos * h_c, is_down);
            }
            if let (Some(ref mut b), Some((dln_c_prev, y_c_before))) = (bel.as_mut(), bel_c_prev) {
                let dln_c_next = b.2.dln_s;
                let dvar_hf = if v_c_pos > 0.0 { y_c_before * h_f } else { 0.0 };
                let dsqrt_vc = if v_c_pos > 0.0 {
                    0.5 * y_c_before / sqrt_vc
                } else {
                    0.0
                };
                for (b_sign, s_surv, s_dsurv) in
                    [(1.0, &mut b.3, &mut b.4), (-1.0, &mut b.5, &mut b.6)]
                {
                    if *s_surv == 0.0 && *s_dsurv == 0.0 {
                        continue;
                    }
                    let ln_mid = 0.5 * (ln_c_prev + ln_c_next) + b_sign * sqrt_vc * db_s;
                    let dln_mid = 0.5 * (dln_c_prev + dln_c_next) + b_sign * dsqrt_vc * db_s;
                    for (la, dla, lb, dlb) in [
                        (ln_c_prev, dln_c_prev, ln_mid, dln_mid),
                        (ln_mid, dln_mid, ln_c_next, dln_c_next),
                    ] {
                        let (p, dp) = barrier_bridge_ln_var_deriv(
                            la, dla, lb, dlb, ln_barrier, var_hf, dvar_hf, is_down,
                        );
                        *s_dsurv = *s_dsurv * p + *s_surv * dp;
                        *s_surv *= p;
                    }
                }
            }
            if in_m0 {
                let iv_mid = iv_c_prev + var_hf;
                let iv_next = st_c.i0;
                for (b_sign, segs) in [(1.0, &mut segs_c_pos), (-1.0, &mut segs_c_neg)] {
                    let ln_mid = 0.5 * (ln_c_prev + ln_c_next) + b_sign * sqrt_vc * db_s;
                    segs.push(Macro0BridgeSeg {
                        ln_sa: ln_c_prev,
                        ln_sb: ln_mid,
                        iv_a: iv_c_prev,
                        iv_b: iv_mid,
                        var: var_hf,
                    });
                    segs.push(Macro0BridgeSeg {
                        ln_sa: ln_mid,
                        ln_sb: ln_c_next,
                        iv_a: iv_mid,
                        iv_b: iv_next,
                        var: var_hf,
                    });
                }
            } else {
                for (b_sign, s_surv) in [(1.0, &mut surv_c_rest_pos), (-1.0, &mut surv_c_rest_neg)]
                {
                    if *s_surv == 0.0 {
                        continue;
                    }
                    let ln_mid = 0.5 * (ln_c_prev + ln_c_next) + b_sign * sqrt_vc * db_s;
                    *s_surv *=
                        barrier_bridge_ln_var(ln_c_prev, ln_mid, ln_barrier, var_hf, is_down)
                            * barrier_bridge_ln_var(ln_mid, ln_c_next, ln_barrier, var_hf, is_down);
                }
            }
        }

        if let Some(ref mut c) = crn {
            step_primal_pair(&mut c.0, dw_v1, dw_p1, dw_v2, dw_p2);
            step_primal_pair(&mut c.1, dw_v2, dw_p2, dw_v1, dw_p1);
            step_coarse_primal_bridge(
                &mut c.2, &mut c.3, &mut c.4, dw_v1, dw_p1, dw_v2, dw_p2, db_s,
            );
            step_primal_pair(&mut c.5, dw_v1, dw_p1, dw_v2, dw_p2);
            step_primal_pair(&mut c.6, dw_v2, dw_p2, dw_v1, dw_p1);
            step_coarse_primal_bridge(
                &mut c.7, &mut c.8, &mut c.9, dw_v1, dw_p1, dw_v2, dw_p2, db_s,
            );
        }
    }

    type Greek5 = (f64, f64, f64, f64, f64);
    let avg4 = |a: Greek5, b: Greek5| -> (f64, f64, f64, f64) {
        (
            a.0.midpoint(b.0),
            a.1.midpoint(b.1),
            a.2.midpoint(b.2),
            a.3.midpoint(b.3),
        )
    };

    let fine_avg = avg4(
        eval_state(
            &st_f,
            crn.as_ref().map(|c| (&c.0, &c.5)),
            bel.as_ref().map(|b| &b.0),
            &segs_f,
            2 * m_c,
        ),
        eval_state(
            &st_fa,
            crn.as_ref().map(|c| (&c.1, &c.6)),
            bel.as_ref().map(|b| &b.1),
            &segs_fa,
            2 * m_c,
        ),
    );
    let coarse_val = if barrier_cfg.is_some() && use_bridge {
        let mut st_c1 = st_c;
        st_c1.surv_rest = surv_c_rest_pos;
        let mut st_c2 = st_c;
        st_c2.surv_rest = surv_c_rest_neg;

        let crn_c1 = crn.as_ref().map(|c| {
            let (mut u, mut d) = (c.2, c.7);
            (u.surv, d.surv) = (c.3, c.8);
            (u, d)
        });
        let crn_c2 = crn.as_ref().map(|c| {
            let (mut u, mut d) = (c.2, c.7);
            (u.surv, d.surv) = (c.4, c.9);
            (u, d)
        });
        let bel_c1 = bel.as_ref().map(|b| {
            let mut bc = b.2;
            (bc.surv, bc.d_surv) = (b.3, b.4);
            bc
        });
        let bel_c2 = bel.as_ref().map(|b| {
            let mut bc = b.2;
            (bc.surv, bc.d_surv) = (b.5, b.6);
            bc
        });
        let mut cv = avg4(
            eval_state(
                &st_c1,
                crn_c1.as_ref().map(|(u, d)| (u, d)),
                bel_c1.as_ref(),
                &segs_c_pos,
                m_c,
            ),
            eval_state(
                &st_c2,
                crn_c2.as_ref().map(|(u, d)| (u, d)),
                bel_c2.as_ref(),
                &segs_c_neg,
                m_c,
            ),
        );
        if use_v0_orth_cv {
            let s_tc = terminal(st_c.ln_s);
            let g_c = match *payoff {
                MlmcPayoff::DownAndOutCall { strike, .. }
                | MlmcPayoff::UpAndOutCall { strike, .. } => df * (s_tc - strike).max(0.0),
                MlmcPayoff::DownAndOutPut { strike, .. }
                | MlmcPayoff::UpAndOutPut { strike, .. } => df * (strike - s_tc).max(0.0),
                _ => 0.0,
            };
            cv.3 += (surv_c_coarse * g_c) * (0.5 / sig0) * (v0_orth * v0_orth - 1.0);
        }
        cv
    } else {
        let mut st_c_eval = st_c;
        if track_rot_vega {
            st_c_eval.rot_vega_score += w_rot_orth;
        }
        let g = eval_state(
            &st_c_eval,
            crn.as_ref().map(|c| (&c.2, &c.7)),
            bel.as_ref().map(|b| &b.2),
            &[],
            m_c,
        );
        let veg = if use_v0_orth_cv {
            g.3 + g.4 * (0.5 / sig0) * (v0_orth * v0_orth - 1.0)
        } else {
            g.3
        };
        (g.0, g.1, g.2, veg)
    };
    out.set_1d(fine_avg, coarse_val, (5 * coarse_loop) as f64);
    out
}

// ---------------------------------------------------------------------------
// Accumulators and adaptive MLMC drivers
// ---------------------------------------------------------------------------

fn build_scalar_estimate(
    trackers: &[LevelTracker],
    tolerance: f64,
) -> Result<MlmcScalarEstimate, MlmcGreeksError> {
    let mut levels = Vec::new();
    let mut total = OrderedSum::default();
    let mut se_total = 0.0_f64;
    let mut total_work = 0.0_f64;
    for (level, tr) in trackers.iter().enumerate() {
        if tr.count() == 0 {
            break;
        }
        let (rep, se, _) = tr.finish_level(level)?;
        total.add(rep.mean);
        se_total = se_total.hypot(se);
        total_work += tr.work;
        levels.push(rep);
    }
    let estimate = total.value();
    if !estimate.is_finite() || !se_total.is_finite() || !total_work.is_finite() {
        return Err(MlmcGreeksError::NonFinite("MLMC Greek estimate"));
    }
    let target = tolerance * std::f64::consts::FRAC_1_SQRT_2;
    let estimated_bias = if levels.len() > 1 {
        levels[1..]
            .iter()
            .rev()
            .take(3)
            .enumerate()
            .map(|(i, l)| l.mean.abs() / ((1_u64 << i) as f64))
            .fold(0.0, f64::max)
    } else {
        0.0
    };
    let tolerance_met = se_total <= target && estimated_bias <= target;
    Ok(MlmcScalarEstimate {
        value: estimate,
        standard_error: se_total,
        diagnostics: MlmcDiagnostics {
            report: MlmcReport {
                estimate,
                standard_error: se_total,
                levels,
                work: total_work,
            },
            estimated_bias,
            tolerance_met,
        },
    })
}

fn adaptive_mlmc_scaled<F>(
    cfg: &MlmcConfig,
    mut sample: F,
) -> Result<MlmcDiagnostics, MlmcGreeksError>
where
    F: FnMut(usize, u64) -> (f64, f64),
{
    if cfg.tolerance <= 1e100 {
        return Ok(adaptive_mlmc_with_cost(cfg, sample)?);
    }
    // A very large cash tolerance can admit an unrepresentably large
    // squared payoff. Rescale only the allocation statistics. Multiplying
    // every draw by the same small factor could erase a quiet cash leg.
    let scale = 2_f64.powi(-513);
    let scaled_cfg = MlmcConfig {
        tolerance: cfg.tolerance * scale,
        ..cfg.clone()
    };
    let mut raw = vec![LevelTracker::default(); cfg.max_level + 1];
    adaptive_mlmc_with_cost(&scaled_cfg, |level, seed| {
        let (y, w) = sample(level, seed);
        if raw[level].push(y, w).is_err() {
            return (f64::NAN, w);
        }
        (y * scale, w)
    })?;
    Ok(build_scalar_estimate(&raw, cfg.tolerance)?.diagnostics)
}

fn run_coupled_adaptive<F>(
    dim: usize,
    cfg: &MlmcConfig,
    mut sampler: F,
) -> Result<MlmcGreekEstimates, MlmcGreeksError>
where
    F: FnMut(usize, u64) -> CoupledSample,
{
    let n_levels = cfg.max_level + 1;
    let mut delta_tr = vec![vec![LevelTracker::default(); n_levels]; dim];
    let mut gamma_tr = delta_tr.clone();
    let mut vega_tr = delta_tr.clone();
    let mut first_err: Option<MlmcGreeksError> = None;

    let price_diag = adaptive_mlmc_scaled(cfg, |level, sample_seed| {
        let s = sampler(level, sample_seed);
        let dp = s.fine_price - s.coarse_price;
        if first_err.is_none() {
            'assets: for i in 0..dim {
                for (tracker, value) in [
                    (
                        &mut delta_tr[i][level],
                        s.fine_deltas[i] - s.coarse_deltas[i],
                    ),
                    (
                        &mut gamma_tr[i][level],
                        s.fine_gammas[i] - s.coarse_gammas[i],
                    ),
                    (&mut vega_tr[i][level], s.fine_vegas[i] - s.coarse_vegas[i]),
                ] {
                    if !value.is_finite() || !s.work.is_finite() {
                        first_err = Some(MlmcGreeksError::NonFinite("MLMC sample"));
                        break 'assets;
                    }
                    if let Err(e) = tracker.push(value, s.work) {
                        first_err = Some(e.into());
                        break 'assets;
                    }
                }
            }
        }
        (dp, s.work)
    })?;
    if let Some(e) = first_err {
        return Err(e);
    }

    let mut deltas = Vec::with_capacity(dim);
    let mut delta_ses = Vec::with_capacity(dim);
    let mut gammas = Vec::with_capacity(dim);
    let mut gamma_ses = Vec::with_capacity(dim);
    let mut vegas = Vec::with_capacity(dim);
    let mut vega_ses = Vec::with_capacity(dim);
    let mut delta0 = None;
    let mut gamma0 = None;
    let mut vega0 = None;

    for i in 0..dim {
        let d_est = build_scalar_estimate(&delta_tr[i], cfg.tolerance)?;
        let g_est = build_scalar_estimate(&gamma_tr[i], cfg.tolerance)?;
        let v_est = build_scalar_estimate(&vega_tr[i], cfg.tolerance)?;
        deltas.push(d_est.value);
        delta_ses.push(d_est.standard_error);
        gammas.push(g_est.value);
        gamma_ses.push(g_est.standard_error);
        vegas.push(v_est.value);
        vega_ses.push(v_est.standard_error);
        if i == 0 {
            delta0 = Some(d_est);
            gamma0 = Some(g_est);
            vega0 = Some(v_est);
        }
    }

    let total_work = price_diag.report.work;
    let price = MlmcScalarEstimate {
        value: price_diag.report.estimate,
        standard_error: price_diag.report.standard_error,
        diagnostics: price_diag,
    };

    Ok(MlmcGreekEstimates {
        price,
        delta: delta0.expect("dim >= 1"),
        gamma: gamma0.expect("dim >= 1"),
        vega: vega0.expect("dim >= 1"),
        deltas,
        delta_ses,
        gammas,
        gamma_ses,
        vegas,
        vega_ses,
        total_work,
    })
}

/// Adaptively price and compute Price, Delta, Gamma, and Vega for a GBM payoff via MLMC.
pub fn try_price_and_greeks_gbm_mlmc(
    spec: &GbmBasketMlmcSpec<f64>,
    payoff: &MlmcPayoff<f64>,
    method: MlmcDiscontinuousMethod,
    cfg: &MlmcConfig,
) -> Result<MlmcGreekEstimates, MlmcGreeksError> {
    TapeScope::rollback_on_err(|| {
        validate_mlmc_config(cfg)?;
        let corr = validate_gbm_spec(spec, payoff, method, cfg.max_level)?;
        run_coupled_adaptive(corr.dim, cfg, |level, sample_seed| {
            eval_gbm_coupled_sample(spec, &corr, payoff, method, level, sample_seed)
        })
    })
}

/// Adaptively estimate a single selected GBM quantity (`Price`, `Delta(i)`, `Gamma(i)`, or
/// `Vega(i)`) via `adaptive_mlmc_with_cost`.
pub fn try_adaptive_mlmc_greek_gbm(
    spec: &GbmBasketMlmcSpec<f64>,
    payoff: &MlmcPayoff<f64>,
    method: MlmcDiscontinuousMethod,
    target: MlmcGreekTarget,
    cfg: &MlmcConfig,
) -> Result<MlmcScalarEstimate, MlmcGreeksError> {
    TapeScope::rollback_on_err(|| {
        validate_mlmc_config(cfg)?;
        let corr = validate_gbm_spec(spec, payoff, method, cfg.max_level)?;
        validate_target(target, corr.dim)?;
        let diag = adaptive_mlmc_scaled(cfg, |level, sample_seed| {
            let s = eval_gbm_coupled_sample(spec, &corr, payoff, method, level, sample_seed);
            let (f, c) = s.target_pair(target);
            (f - c, s.work)
        })?;
        Ok(MlmcScalarEstimate {
            value: diag.report.estimate,
            standard_error: diag.report.standard_error,
            diagnostics: diag,
        })
    })
}

/// Adaptively price and compute Greeks for a full-truncation Heston payoff via MLMC.
///
/// Reported `vega` is the initial-volatility sensitivity `dV / d(sqrt(v0))` holding
/// `(kappa, theta, sigma_v, rho)` fixed (so `dV / dv0 = vega / (2 * sqrt(v0))` for `v0 > 0`,
/// and `vega = 0.0` at `v0 = 0.0`).
pub fn try_price_and_greeks_heston_mlmc(
    spec: &HestonMlmcSpec<f64>,
    payoff: &MlmcPayoff<f64>,
    method: MlmcDiscontinuousMethod,
    cfg: &MlmcConfig,
) -> Result<MlmcGreekEstimates, MlmcGreeksError> {
    TapeScope::rollback_on_err(|| {
        validate_mlmc_config(cfg)?;
        validate_heston_spec(spec, payoff, method, cfg.max_level)?;
        run_coupled_adaptive(1, cfg, |level, sample_seed| {
            eval_heston_coupled_sample(spec, payoff, method, level, sample_seed)
        })
    })
}

fn validate_target(target: MlmcGreekTarget, dim: usize) -> Result<(), MlmcGreeksError> {
    match target {
        MlmcGreekTarget::Price => Ok(()),
        MlmcGreekTarget::Delta(i) | MlmcGreekTarget::Gamma(i) | MlmcGreekTarget::Vega(i) => {
            if i < dim {
                Ok(())
            } else {
                Err(MlmcGreeksError::DimensionMismatch)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Convergence rate & telescoping diagnostics
// ---------------------------------------------------------------------------

fn estimate_rates_core<F>(
    max_level: usize,
    samples_per_level: usize,
    seed: u64,
    target: MlmcGreekTarget,
    mut sample_fn: F,
) -> Result<MlmcRateReport, MlmcGreeksError>
where
    F: FnMut(usize, u64) -> CoupledSample,
{
    if max_level == 0 || max_level > MAX_MLMC_LEVEL {
        return Err(MlmcGreeksError::InvalidInput("max_level must be in 1..=16"));
    }
    if samples_per_level < 4 {
        return Err(MlmcGreeksError::InvalidInput(
            "samples_per_level must be >= 4",
        ));
    }

    let mut indep_means = Vec::with_capacity(max_level + 1);
    let mut indep_ses = Vec::with_capacity(max_level + 1);
    let mut levels = Vec::with_capacity(max_level + 1);

    for level in 0..=max_level {
        let mut diff_m = MonteCarloMoments::default();
        let mut fine_m = MonteCarloMoments::default();
        let mut coarse_m = MonteCarloMoments::default();
        let mut work_sum = 0.0_f64;

        for idx in 0..samples_per_level {
            let key = derive_path_key(seed, level, idx, 0xA1B2_C3D4_E5F6_0718);
            let s = sample_fn(level, key);
            let (f, c) = s.target_pair(target);
            let d = f - c;
            if !d.is_finite() || !f.is_finite() || !c.is_finite() || !s.work.is_finite() {
                return Err(MlmcGreeksError::NonFinite("rate sample"));
            }
            diff_m
                .push(d)
                .map_err(|_| MlmcGreeksError::Mlmc(MlmcError::SamplingFailed))?;
            fine_m
                .push(f)
                .map_err(|_| MlmcGreeksError::Mlmc(MlmcError::SamplingFailed))?;
            coarse_m
                .push(c)
                .map_err(|_| MlmcGreeksError::Mlmc(MlmcError::SamplingFailed))?;
            work_sum += s.work;
        }

        // Independent single-level draws on a disjoint Philox domain for unbiased telescoping check.
        let mut indep_m = MonteCarloMoments::default();
        for idx in 0..samples_per_level {
            let key = derive_path_key(seed, level, idx, 0x9F8E_7D6C_5B4A_3210);
            let s = sample_fn(level, key);
            let (f, _) = s.target_pair(target);
            if !f.is_finite() {
                return Err(MlmcGreeksError::NonFinite("independent rate sample"));
            }
            indep_m
                .push(f)
                .map_err(|_| MlmcGreeksError::Mlmc(MlmcError::SamplingFailed))?;
        }

        let (mean, mean_se) = diff_m
            .estimate()
            .map_err(|_| MlmcGreeksError::Mlmc(MlmcError::SamplingFailed))?;
        let (fine_mean, _) = fine_m
            .estimate()
            .map_err(|_| MlmcGreeksError::Mlmc(MlmcError::SamplingFailed))?;
        let (coarse_mean, _) = coarse_m
            .estimate()
            .map_err(|_| MlmcGreeksError::Mlmc(MlmcError::SamplingFailed))?;
        let (indep_mean, indep_se) = indep_m
            .estimate()
            .map_err(|_| MlmcGreeksError::Mlmc(MlmcError::SamplingFailed))?;

        let sd = mean_se * (samples_per_level as f64).sqrt();
        let variance = sd * sd;
        let cost = work_sum / (samples_per_level as f64);
        let shared_telescoping_residual = mean - (fine_mean - coarse_mean);

        let (indep_diff_mean, indep_telescoping_se) = if level == 0 {
            (indep_mean, mean_se.hypot(indep_se))
        } else {
            let prev_m = indep_means[level - 1];
            let prev_se = indep_ses[level - 1];
            (indep_mean - prev_m, mean_se.hypot(indep_se).hypot(prev_se))
        };

        indep_means.push(indep_mean);
        indep_ses.push(indep_se);
        levels.push(MlmcLevelRateStats {
            level,
            samples: samples_per_level,
            mean,
            mean_se,
            variance,
            cost,
            fine_mean,
            coarse_mean,
            shared_telescoping_residual,
            indep_diff_mean,
            indep_telescoping_se,
        });
    }

    let slope = |value: fn(&MlmcLevelRateStats) -> f64| {
        let points: Vec<_> = levels[1..]
            .iter()
            .filter_map(|s| {
                let y = value(s);
                (y > 0.).then(|| (s.level as f64, y.log2()))
            })
            .collect();
        crate::mlqmc::ols_slope(&points).unwrap_or(f64::NAN)
    };
    Ok(MlmcRateReport {
        alpha: -slope(|l| l.mean.abs()),
        // Sample counts are fixed across levels, so log variance and
        // twice log standard error differ by the same constant throughout.
        beta: -2. * slope(|l| l.mean_se),
        gamma: slope(|l| l.cost),
        levels,
    })
}

/// Estimate MLMC weak (`alpha`), variance (`beta`), and cost (`gamma`) rates alongside shared
/// and independent telescoping diagnostics for GBM.
pub fn try_estimate_mlmc_rates(
    spec: &GbmBasketMlmcSpec<f64>,
    payoff: &MlmcPayoff<f64>,
    method: MlmcDiscontinuousMethod,
    target: MlmcGreekTarget,
    max_level: usize,
    samples_per_level: usize,
    seed: u64,
) -> Result<MlmcRateReport, MlmcGreeksError> {
    TapeScope::rollback_on_err(|| {
        let corr = validate_gbm_spec(spec, payoff, method, max_level)?;
        validate_target(target, corr.dim)?;
        estimate_rates_core(max_level, samples_per_level, seed, target, |level, key| {
            eval_gbm_coupled_sample(spec, &corr, payoff, method, level, key)
        })
    })
}

/// Estimate MLMC rates and telescoping diagnostics for full-truncation Heston.
pub fn try_estimate_mlmc_rates_heston(
    spec: &HestonMlmcSpec<f64>,
    payoff: &MlmcPayoff<f64>,
    method: MlmcDiscontinuousMethod,
    target: MlmcGreekTarget,
    max_level: usize,
    samples_per_level: usize,
    seed: u64,
) -> Result<MlmcRateReport, MlmcGreeksError> {
    TapeScope::rollback_on_err(|| {
        validate_heston_spec(spec, payoff, method, max_level)?;
        validate_target(target, 1)?;
        estimate_rates_core(max_level, samples_per_level, seed, target, |level, key| {
            eval_heston_coupled_sample(spec, payoff, method, level, key)
        })
    })
}

// ---------------------------------------------------------------------------
// Generic <T: Real> pathwise AAD MLMC pricer
// ---------------------------------------------------------------------------

/// Fixed-allocation generic `<T: Real>` MLMC pricer supporting `f64`, `Dual`, `Dual2`, and
/// `TapeVar` pathwise AD with automatic `TapeScope::rollback_on_err`.
pub fn try_price_gbm_mlmc_real<T: Real>(
    spec: &GbmBasketMlmcSpec<T>,
    payoff: &MlmcPayoff<T>,
    method: MlmcDiscontinuousMethod,
    alloc: &MlmcFixedAllocation,
) -> Result<T, MlmcGreeksError> {
    TapeScope::rollback_on_err(|| {
        if alloc.samples_per_level.is_empty() || alloc.samples_per_level.len() > MAX_MLMC_LEVEL + 1
        {
            return Err(MlmcGreeksError::InvalidInput(
                "samples_per_level must have length in 1..=17",
            ));
        }
        if alloc.samples_per_level.contains(&0) {
            return Err(MlmcGreeksError::InvalidInput(
                "every level sample count must be >= 1",
            ));
        }
        let corr = validate_gbm_spec(spec, payoff, method, alloc.samples_per_level.len() - 1)?;
        if method != MlmcDiscontinuousMethod::NaiveIndicator
            && let Some((law, _)) =
                narrow_gbm_digital(spec, payoff, method, alloc.samples_per_level.len() - 1)
        {
            let price = law.price();
            check_real_finite(price, "generic AD MLMC estimate")?;
            return Ok(price);
        }
        let mut total = OrderedSum::default();
        for (level, &n_samples) in alloc.samples_per_level.iter().enumerate() {
            let mut samples = AntitheticMean::new(false);
            for idx in 0..n_samples {
                let key = derive_path_key(alloc.seed, level, idx, 0x1357_9BDF_2468_ACE0);
                let sample = if level == 0 {
                    let pos = eval_gbm_price_real_sign(spec, &corr, payoff, method, 0, key, 1.0, 1);
                    let neg =
                        eval_gbm_price_real_sign(spec, &corr, payoff, method, 0, key, -1.0, 2);
                    midpoint(pos, neg)
                } else {
                    eval_gbm_price_real_sign(spec, &corr, payoff, method, level, key, 1.0, 1)
                };
                if !sample.all_lanes_finite() {
                    return Err(MlmcGreeksError::NonFinite("generic AD MLMC sample"));
                }
                samples.push(sample);
            }
            total.add(samples.finish().map_err(|_| MlmcError::SamplingFailed)?);
        }
        let total = total.value();
        if !total.all_lanes_finite() {
            return Err(MlmcGreeksError::NonFinite("generic AD MLMC estimate"));
        }
        Ok(total)
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_gbm_price_real_sign<T: Real>(
    spec: &GbmBasketMlmcSpec<T>,
    corr: &ValidatedCorr,
    payoff: &MlmcPayoff<T>,
    method: MlmcDiscontinuousMethod,
    level: usize,
    path_key: u64,
    sign: f64,
    branch_stream: u64,
) -> T {
    let d = corr.dim;
    let m0 = spec.base_steps;
    let t = spec.maturity;
    let h0 = t / (m0 as f64);
    let sqrt_h0 = h0.sqrt();
    let df = (-spec.rate * t).exp();

    if let Some((barrier, is_down)) = barrier_params(payoff)
        && !barrier_alive(spec.spots[0].val(), barrier.val(), is_down)
    {
        return T::zero();
    }

    let mut rng = PhiloxNormalCursor::new(path_key, 0);

    // Arithmetic Asian integrates all substeps on [0, h0] via ExactLogEuler and [h0, T] via scheme.
    if let MlmcPayoff::ArithmeticAsianCall { strike } = *payoff {
        let s0 = spec.spots[0];
        let sig = spec.vols[0];
        let rq = spec.rate - spec.dividends[0];
        if level == 0 {
            let mut s = s0;
            let mut integral = T::zero();
            for step_idx in 0..m0 {
                let dw = sqrt_h0 * (sign * rng.next_normal());
                let sch = if step_idx == 0 {
                    GbmScheme::ExactLogEuler
                } else {
                    spec.scheme
                };
                let sn = gbm_step_real(s, rq, sig, h0, dw, sch);
                integral += (s + sn) * (h0 * 0.5);
                s = sn;
            }
            return df * (integral / t - strike).max_val(T::zero());
        }
        let n_c0 = 1_usize << (level - 1);
        let coarse_total = m0 << (level - 1);
        let h_c = t / (coarse_total as f64);
        let h_f = h_c * 0.5;
        let sqrt_hf = h_f.sqrt();
        let (mut sf, mut sfa, mut sc) = (s0, s0, s0);
        let (mut int_f, mut int_fa, mut int_c) = (T::zero(), T::zero(), T::zero());
        for k in 0..coarse_total {
            let sch = if k < n_c0 {
                GbmScheme::ExactLogEuler
            } else {
                spec.scheme
            };
            let dw1 = sqrt_hf * (sign * rng.next_normal());
            let dw2 = sqrt_hf * (sign * rng.next_normal());
            let sf_m = gbm_step_real(sf, rq, sig, h_f, dw1, sch);
            let sf_1 = gbm_step_real(sf_m, rq, sig, h_f, dw2, sch);
            int_f += (sf + sf_m * 2.0 + sf_1) * (h_f * 0.5);
            sf = sf_1;

            let sfa_m = gbm_step_real(sfa, rq, sig, h_f, dw2, sch);
            let sfa_1 = gbm_step_real(sfa_m, rq, sig, h_f, dw1, sch);
            int_fa += (sfa + sfa_m * 2.0 + sfa_1) * (h_f * 0.5);
            sfa = sfa_1;

            let sc_1 = gbm_step_real(sc, rq, sig, h_c, dw1 + dw2, sch);
            int_c += (sc + sc_1) * (h_c * 0.5);
            sc = sc_1;
        }
        let pf = df * (int_f / t - strike).max_val(T::zero());
        let pfa = df * (int_fa / t - strike).max_val(T::zero());
        let pc = df * (int_c / t - strike).max_val(T::zero());
        return midpoint(pf, pfa) - pc;
    }

    // NaiveIndicator Barrier monitors every fine grid point including inside [0, h0]
    // using ExactLogEuler on [0, h0] and spec.scheme on [h0, T], matching eval_gbm_barrier.
    if method == MlmcDiscontinuousMethod::NaiveIndicator
        && let Some((strike, barrier, is_call, is_down)) = match *payoff {
            MlmcPayoff::DownAndOutCall { strike, barrier } => Some((strike, barrier, true, true)),
            MlmcPayoff::UpAndOutCall { strike, barrier } => Some((strike, barrier, true, false)),
            MlmcPayoff::DownAndOutPut { strike, barrier } => Some((strike, barrier, false, true)),
            MlmcPayoff::UpAndOutPut { strike, barrier } => Some((strike, barrier, false, false)),
            _ => None,
        }
    {
        let (s0, sig, rq) = (spec.spots[0], spec.vols[0], spec.rate - spec.dividends[0]);
        let eval_term = |s: T, alive: bool| -> T {
            if !alive {
                return T::zero();
            }
            let raw = if is_call { s - strike } else { strike - s };
            df * raw.max_val(T::zero())
        };
        if level == 0 {
            let (mut s, mut alive) = (s0, true);
            for k in 0..m0 {
                let dw = sqrt_h0 * (sign * rng.next_normal());
                let sch = if k == 0 {
                    GbmScheme::ExactLogEuler
                } else {
                    spec.scheme
                };
                s = gbm_step_real(s, rq, sig, h0, dw, sch);
                if alive && !barrier_alive(s.val(), barrier.val(), is_down) {
                    alive = false;
                }
            }
            return eval_term(s, alive);
        }
        let coarse_total = m0 << (level - 1);
        let n_c0 = 1_usize << (level - 1);
        let h_c = t / (coarse_total as f64);
        let h_f = h_c * 0.5;
        let sqrt_hf = h_f.sqrt();
        let (mut sf, mut sfa, mut sc) = (s0, s0, s0);
        let (mut alive_f, mut alive_fa, mut alive_c) = (true, true, true);
        for k in 0..coarse_total {
            let sch = if k < n_c0 {
                GbmScheme::ExactLogEuler
            } else {
                spec.scheme
            };
            let dw1 = sqrt_hf * (sign * rng.next_normal());
            let dw2 = sqrt_hf * (sign * rng.next_normal());

            let sf1 = gbm_step_real(sf, rq, sig, h_f, dw1, sch);
            if alive_f && !barrier_alive(sf1.val(), barrier.val(), is_down) {
                alive_f = false;
            }
            sf = gbm_step_real(sf1, rq, sig, h_f, dw2, sch);
            if alive_f && !barrier_alive(sf.val(), barrier.val(), is_down) {
                alive_f = false;
            }

            let sfa1 = gbm_step_real(sfa, rq, sig, h_f, dw2, sch);
            if alive_fa && !barrier_alive(sfa1.val(), barrier.val(), is_down) {
                alive_fa = false;
            }
            sfa = gbm_step_real(sfa1, rq, sig, h_f, dw1, sch);
            if alive_fa && !barrier_alive(sfa.val(), barrier.val(), is_down) {
                alive_fa = false;
            }

            sc = gbm_step_real(sc, rq, sig, h_c, dw1 + dw2, sch);
            if alive_c && !barrier_alive(sc.val(), barrier.val(), is_down) {
                alive_c = false;
            }
        }
        return midpoint(eval_term(sf, alive_f), eval_term(sfa, alive_fa)) - eval_term(sc, alive_c);
    }

    let shifted = match *payoff {
        MlmcPayoff::EuropeanCall { strike } | MlmcPayoff::EuropeanPut { strike } => {
            shifted_strike(spec, strike, false)
        }
        MlmcPayoff::BasketCall { strike } | MlmcPayoff::BasketPut { strike } => {
            shifted_strike(spec, strike, true)
        }
        MlmcPayoff::DigitalCall { strike, .. } | MlmcPayoff::DigitalPut { strike, .. }
            if method == MlmcDiscontinuousMethod::NaiveIndicator =>
        {
            shifted_strike(spec, strike, false)
        }
        _ => None,
    };
    let origin = |i: usize| {
        if shifted.is_some() {
            spec.spots[i]
        } else {
            T::zero()
        }
    };
    let step = |i, s, h, dw, scheme| {
        terminal_step(
            s,
            origin(i),
            spec.rate - spec.dividends[i],
            spec.vols[i],
            h,
            dw,
            scheme,
        )
    };
    // Macro-step 0: exact lognormal transition [0, h0].
    let mut z0 = vec![0.0_f64; d];
    for zi in &mut z0 {
        *zi = sign * rng.next_normal();
    }
    let mut corr_z0 = vec![0.0_f64; d];
    corr.correlate_scaled(&z0, 1.0, &mut corr_z0);
    let mut s_h0 = Vec::with_capacity(d);
    for i in 0..d {
        let dw0 = sqrt_h0 * corr_z0[i];
        s_h0.push(step(
            i,
            spec.spots[i] - origin(i),
            h0,
            dw0,
            GbmScheme::ExactLogEuler,
        ));
    }

    match *payoff {
        MlmcPayoff::EuropeanCall { strike }
        | MlmcPayoff::EuropeanPut { strike }
        | MlmcPayoff::BasketCall { strike }
        | MlmcPayoff::BasketPut { strike } => {
            let is_call = matches!(
                payoff,
                MlmcPayoff::EuropeanCall { .. } | MlmcPayoff::BasketCall { .. }
            );
            let is_basket = matches!(
                payoff,
                MlmcPayoff::BasketCall { .. } | MlmcPayoff::BasketPut { .. }
            );
            let strike = shifted.unwrap_or(strike);
            let eval_term = |s: &[T]| -> T {
                let lv = if is_basket {
                    let mut acc = T::zero();
                    for i in 0..d {
                        acc += spec.weights[i] * s[i];
                    }
                    acc
                } else {
                    s[0]
                };
                let intrinsic = if is_call { lv - strike } else { strike - lv };
                df * intrinsic.max_val(T::zero())
            };
            if level == 0 {
                let mut s = s_h0;
                let mut z = vec![0.0_f64; d];
                let mut cz = vec![0.0_f64; d];
                for _ in 1..m0 {
                    for zi in &mut z {
                        *zi = sign * rng.next_normal();
                    }
                    corr.correlate_scaled(&z, 1.0, &mut cz);
                    for i in 0..d {
                        s[i] = step(i, s[i], h0, sqrt_h0 * cz[i], spec.scheme);
                    }
                }
                return eval_term(&s);
            }
            let coarse_rest = (m0 - 1) << (level - 1);
            let h_c = t / ((m0 << (level - 1)) as f64);
            let h_f = h_c * 0.5;
            let sqrt_hf = h_f.sqrt();
            let mut s_f = s_h0.clone();
            let mut s_fa = s_h0.clone();
            let mut s_c = s_h0;
            let mut z1 = vec![0.0_f64; d];
            let mut z2 = vec![0.0_f64; d];
            let mut cz1 = vec![0.0_f64; d];
            let mut cz2 = vec![0.0_f64; d];
            for _ in 0..coarse_rest {
                for zi in &mut z1 {
                    *zi = sign * rng.next_normal();
                }
                for zi in &mut z2 {
                    *zi = sign * rng.next_normal();
                }
                corr.correlate_scaled(&z1, 1.0, &mut cz1);
                corr.correlate_scaled(&z2, 1.0, &mut cz2);
                for i in 0..d {
                    let dw1 = sqrt_hf * cz1[i];
                    let dw2 = sqrt_hf * cz2[i];
                    let sf1 = step(i, s_f[i], h_f, dw1, spec.scheme);
                    s_f[i] = step(i, sf1, h_f, dw2, spec.scheme);
                    let sfa1 = step(i, s_fa[i], h_f, dw2, spec.scheme);
                    s_fa[i] = step(i, sfa1, h_f, dw1, spec.scheme);
                    s_c[i] = step(i, s_c[i], h_c, dw1 + dw2, spec.scheme);
                }
            }
            midpoint(eval_term(&s_f), eval_term(&s_fa)) - eval_term(&s_c)
        }
        MlmcPayoff::DigitalCall { strike, payout } | MlmcPayoff::DigitalPut { strike, payout } => {
            let is_call = matches!(payoff, MlmcPayoff::DigitalCall { .. });
            let dir = if is_call { 1.0 } else { -1.0 };
            let (rq, sig, scale) = (spec.rate - spec.dividends[0], spec.vols[0], payout * df);
            let advance = |s, h, dw| step(0, s, h, dw, spec.scheme);
            let advance_1d_real =
                |s_init: T, steps: usize, h_c: T, rng: &mut PhiloxNormalCursor| -> (T, T, T) {
                    let h_f = h_c * 0.5;
                    let sqrt_hf = h_f.sqrt();
                    let (mut sf, mut sfa, mut sc) = (s_init, s_init, s_init);
                    for _ in 0..steps {
                        let dw1 = sqrt_hf * (sign * rng.next_normal());
                        let dw2 = sqrt_hf * (sign * rng.next_normal());
                        sf = advance(advance(sf, h_f, dw1), h_f, dw2);
                        sfa = advance(advance(sfa, h_f, dw2), h_f, dw1);
                        sc = advance(sc, h_c, dw1 + dw2);
                    }
                    (sf, sfa, sc)
                };
            if method == MlmcDiscontinuousMethod::NaiveIndicator {
                let strike = shifted.unwrap_or(strike);
                let ind = |s: T| -> T {
                    if if is_call {
                        s.val() > strike.val()
                    } else {
                        s.val() < strike.val()
                    } {
                        scale
                    } else {
                        T::zero()
                    }
                };
                if level == 0 {
                    let mut s = s_h0[0];
                    for _ in 1..m0 {
                        s = advance(s, h0, sqrt_h0 * (sign * rng.next_normal()));
                    }
                    return ind(s);
                }
                let h_c = t / ((m0 << (level - 1)) as f64);
                let (sf, sfa, sc) =
                    advance_1d_real(s_h0[0], (m0 - 1) << (level - 1), h_c, &mut rng);
                return midpoint(ind(sf), ind(sfa)) - ind(sc);
            }
            if level == 0 {
                let mut s = s_h0[0];
                for _ in 1..(m0 - 1) {
                    s = gbm_step_real(
                        s,
                        rq,
                        sig,
                        h0,
                        sqrt_h0 * (sign * rng.next_normal()),
                        spec.scheme,
                    );
                }
                return scale * digital_prob_real(s, strike, rq, sig, h0, dir);
            }
            let h_c = t / ((m0 << (level - 1)) as f64);
            let h_f = h_c * 0.5;
            let sqrt_hf = h_f.sqrt();
            let (sf, sfa, sc) =
                advance_1d_real(s_h0[0], ((m0 - 1) << (level - 1)) - 1, h_c, &mut rng);
            let eval_randomized_real = |m_draws: usize| -> T {
                let d_c = if sc.val() > 0.0 {
                    Some(digital_d_real(sc, strike, rq, sig, h_c))
                } else {
                    None
                };
                let mut br_rng = PhiloxNormalCursor::new(path_key, branch_stream);
                let eval_z = |z: f64| -> T {
                    let sm_f = gbm_step_real(sf, rq, sig, h_f, sqrt_hf * z, spec.scheme);
                    let sm_fa = gbm_step_real(sfa, rq, sig, h_f, sqrt_hf * z, spec.scheme);
                    let pf = (digital_prob_real(sm_f, strike, rq, sig, h_f, dir)
                        + digital_prob_real(sm_fa, strike, rq, sig, h_f, dir))
                        * 0.5;
                    let pc = match d_c {
                        Some(dc) => ((dc * SQRT_2 + z) * dir).norm_cdf(),
                        None => {
                            if is_call {
                                T::zero()
                            } else {
                                T::one()
                            }
                        }
                    };
                    pf - pc
                };
                let diff = if m_draws == 1 {
                    eval_z(br_rng.next_normal())
                } else {
                    let mut acc = T::zero();
                    for _ in 0..(m_draws / 2) {
                        let z = br_rng.next_normal();
                        acc += eval_z(z) + eval_z(-z);
                    }
                    acc / (m_draws as f64)
                };
                scale * diff
            };
            if method == MlmcDiscontinuousMethod::VibratoSplit {
                if spec.scheme != GbmScheme::ExactLogEuler
                    && sig.val() * h_c.val().sqrt() > VIBRATO_SPLIT_GH_SIGMA_MAX
                {
                    return eval_randomized_real(VIBRATO_SPLIT_MC_DRAWS);
                }
                let eval_gh = |s_pen: T| -> T {
                    if s_pen.val() <= 0.0 {
                        return if is_call { T::zero() } else { scale };
                    }
                    let d_c = digital_d_real(s_pen, strike, rq, sig, h_c);
                    let base = (d_c * dir).norm_cdf();
                    if spec.scheme == GbmScheme::ExactLogEuler {
                        return scale * base;
                    }
                    let mut res = T::zero();
                    for j in 0..5 {
                        let z = GH5_NODES[j];
                        let s_mid = gbm_step_real(s_pen, rq, sig, h_f, sqrt_hf * z, spec.scheme);
                        let p_mil = digital_prob_real(s_mid, strike, rq, sig, h_f, dir);
                        res += (p_mil - ((d_c * SQRT_2 + z) * dir).norm_cdf()) * GH5_WEIGHTS[j];
                    }
                    scale * (base + res)
                };
                return midpoint(eval_gh(sf), eval_gh(sfa))
                    - scale * digital_prob_real(sc, strike, rq, sig, h_c, dir);
            }
            let near = (sc.val() - strike.val()).abs()
                < BRANCH_BAND_SIGMA * sig.val() * sc.val() * h_c.val().sqrt();
            let m_branch = if near { (1_usize << level).min(16) } else { 1 };
            eval_randomized_real(m_branch)
        }
        MlmcPayoff::DownAndOutCall { strike, barrier }
        | MlmcPayoff::UpAndOutCall { strike, barrier }
        | MlmcPayoff::DownAndOutPut { strike, barrier }
        | MlmcPayoff::UpAndOutPut { strike, barrier } => {
            let is_call = matches!(
                payoff,
                MlmcPayoff::DownAndOutCall { .. } | MlmcPayoff::UpAndOutCall { .. }
            );
            let is_down = matches!(
                payoff,
                MlmcPayoff::DownAndOutCall { .. } | MlmcPayoff::DownAndOutPut { .. }
            );
            let rq = spec.rate - spec.dividends[0];
            let sig = spec.vols[0];
            let p0 = barrier_bridge_real(spec.spots[0], s_h0[0], barrier, sig, h0, is_down);
            if p0.val() == 0.0 {
                return T::zero();
            }
            let intrinsic = |s: T| -> T {
                let raw = if is_call { s - strike } else { strike - s };
                df * raw.max_val(T::zero())
            };
            let step_surv =
                |sa: T, sb: T, h: T| barrier_bridge_real(sa, sb, barrier, sig, h, is_down);
            if level == 0 {
                let mut s = s_h0[0];
                let mut surv = p0;
                for _ in 1..m0 {
                    let dw = sqrt_h0 * (sign * rng.next_normal());
                    let sn = gbm_step_real(s, rq, sig, h0, dw, spec.scheme);
                    surv *= step_surv(s, sn, h0);
                    s = sn;
                }
                return surv * intrinsic(s);
            }
            let coarse_rest = (m0 - 1) << (level - 1);
            let h_c = t / ((m0 << (level - 1)) as f64);
            let h_f = h_c * 0.5;
            let sqrt_hf = h_f.sqrt();
            let (mut sf, mut sfa, mut sc) = (s_h0[0], s_h0[0], s_h0[0]);
            let (mut surv_f, mut surv_fa, mut surv_cp, mut surv_cn) =
                (T::one(), T::one(), T::one(), T::one());
            for _ in 0..coarse_rest {
                let dw1 = sqrt_hf * (sign * rng.next_normal());
                let dw2 = sqrt_hf * (sign * rng.next_normal());

                let sf1 = gbm_step_real(sf, rq, sig, h_f, dw1, spec.scheme);
                surv_f *= step_surv(sf, sf1, h_f);
                let sf2 = gbm_step_real(sf1, rq, sig, h_f, dw2, spec.scheme);
                surv_f *= step_surv(sf1, sf2, h_f);
                sf = sf2;

                let sfa1 = gbm_step_real(sfa, rq, sig, h_f, dw2, spec.scheme);
                surv_fa *= step_surv(sfa, sfa1, h_f);
                let sfa2 = gbm_step_real(sfa1, rq, sig, h_f, dw1, spec.scheme);
                surv_fa *= step_surv(sfa1, sfa2, h_f);
                sfa = sfa2;

                let sc1 = gbm_step_real(sc, rq, sig, h_c, dw1 + dw2, spec.scheme);
                if sc.val() > 0.0 && sc1.val() > 0.0 {
                    let db = (dw1 - dw2) * 0.5;
                    let geom = sc.sqrt() * sc1.sqrt();
                    let sm_p = geom * (sig * db).exp();
                    let sm_n = geom * (-sig * db).exp();
                    surv_cp *= step_surv(sc, sm_p, h_f) * step_surv(sm_p, sc1, h_f);
                    surv_cn *= step_surv(sc, sm_n, h_f) * step_surv(sm_n, sc1, h_f);
                } else {
                    let ps = step_surv(sc, sc1, h_c);
                    surv_cp *= ps;
                    surv_cn *= ps;
                }
                sc = sc1;
            }
            let f_fine = midpoint(surv_f * intrinsic(sf), surv_fa * intrinsic(sfa));
            let f_coarse = (surv_cp + surv_cn) * 0.5 * intrinsic(sc);
            p0 * (f_fine - f_coarse)
        }
        MlmcPayoff::ArithmeticAsianCall { .. } => unreachable!(),
    }
}
