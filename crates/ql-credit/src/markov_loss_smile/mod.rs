//! 2D Top-Down Markovian Local-Stochastic Intensity (`BSLP`) Multi-Name Credit Loss,
//! Forward-Starting CDO Tranche, Tranche Swaption & Endogenous CDX Option Smile Engine.
//!
//! Implements the coupled 2D $(N_t, X_t)$ top-down birth–death + diffusive spread-factor +
//! downturn LGD framework of Arnsdorf & Halperin (2008), Lopatin & Misirpashaev (2008),
//! Cont & Minca (2013), and Krekel (2008) with generic `<T: Real>` algorithmic differentiation
//! (`f64`, `Dual`, `Dual2`, `TapeVar`) and [`TapeScope::rollback_on_err`] hygiene across every
//! fallible public entry point.
//!
//! # Dynamics
//! On a homogeneous pool of $N \in [1, 250]$ names, cumulative defaults $N_t \in \{0, \dots, N\}$
//! and diffusive spread factor $X_t \in \mathbb{R}$ evolve as
//! $$dX_t = -\kappa_X X_t\,dt + \sigma_X\,dW_t + \gamma_J\,dN_t, \qquad
//!   \lambda_n(t, x) = (N - n)\,a(t, n)\,\psi(x),$$
//! with Krekel (2008) logistic downturn LGD
//! $$R_{n+1} = R_{\min} + (R_{\max} - R_{\min})\,\sigma_{\mathrm{logis}}\!\left(\alpha_R - \beta_n \frac{n}{N}\right),
//!   \qquad \ell_{n+1} = \frac{1 - R_{n+1}}{N}, \qquad L_n = \sum_{m=1}^{n} \ell_m.$$
//!
//! # Coupled block-bidiagonal solvers
//! - **Spatial generator $G_X$**: Scharfetter–Gummel exponentially fitted tridiagonal
//!   conservative CTMC generator with non-negative off-diagonals and zero row sums, coupled with
//!   conservative barycentric jump splitting $J_\gamma$ on default.
//! - **Forward Fokker–Planck**: 2-stage $L$-stable Lawson–Swayne DIRK ($\theta = 1 - \sqrt{2}/2$),
//!   solving $(I - h G_X^\top + h\operatorname{diag}(\lambda_n))p_n^{(s)} = \mathrm{rhs}_n +
//!   h J_\gamma^\top(\lambda_{n-1}\odot p_{n-1}^{(s)})$ sequentially for $n = 0\dots N$ via
//!   column-diagonally dominant M-matrix Thomas sweeps on a positivity-capped time grid.
//!   The high-accuracy mode uses a nonnegative Poisson series for the
//!   exponential of the same sparse generator. Each stage or Poisson term
//!   costs $O(N M_x)$ time and space. Both preserve unit mass to roundoff.
//! - **Discrete-Adjoint Backward Kolmogorov**: exact discrete transpose
//!   $(I - h G_X + h\operatorname{diag}(\lambda_n))\tilde{V}_n^{(s)} = \mathrm{rhs}_n +
//!   h\operatorname{diag}(\lambda_n)(J_\gamma \tilde{V}_{n+1}^{(s)} + \tilde{\Phi}_n)$ for
//!   $n = N\dots 0$ scaled by exact step discount $D(t_{k-1}, t_k)$ (exploiting
//!   $\exp(\Delta t(\mathcal{Q} - r_m I)) = e^{-r_m \Delta t}\exp(\Delta t \mathcal{Q})$),
//!   guaranteeing the exact discrete tower-law identity
//!   $\langle p(0), V(0) \rangle \equiv D(0, T_e)\langle p(T_e), V(T_e) \rangle$.

mod swaptions_and_calibration;
mod tranches_and_mc;

pub use swaptions_and_calibration::{
    MarkovCdxOptionQuote, MarkovCdxOptionSmileReport, MarkovCdxOptionSmileSpec,
    MarkovCdxOptionStrikePoint, MarkovEtlSliceTarget, MarkovLossBaseSpec,
    MarkovSliceCalibrationConfig, MarkovSliceCalibrationReport, MarkovSmileCalibrationConfig,
    MarkovSmileCalibrationReport, MarkovTrancheSwaptionReport, MarkovTrancheSwaptionSpec,
    calibrate_markov_cdx_option_smile, calibrate_markov_local_contagion_slices,
    price_markov_cdx_option_smile, price_markov_tranche_swaption,
};
pub use tranches_and_mc::{
    ForwardTrancheConvention, MarkovCdoTrancheReport, MarkovCdoTrancheSpec, MarkovIndexCdsReport,
    MarkovIndexCdsSpec, MarkovMcConfig, MarkovMcMode, MarkovMcReport, MarkovOptionSide,
    invert_bachelier_spread_implied_vol, invert_black_spread_implied_vol, price_markov_cdo_tranche,
    price_markov_index_cds, simulate_markov_loss_mc,
};

use crate::dated_affine_survival::weighted_exp;
use ql_ad::{Real, TapeScope};
use std::f64::consts::FRAC_1_SQRT_2;
use thiserror::Error;

// ============================================================================
// 1. Constants, Caps & Typed Errors
// ============================================================================

/// Maximum homogeneous pool size $N$ accepted by the 2D Markov loss-smile engine.
pub const MAX_MARKOV_POOL_SIZE: usize = 250;
/// Maximum spatial grid nodes $M_x$ for the diffusive spread factor $X_t$.
pub const MAX_MARKOV_X_GRID: usize = 129;
/// Maximum time grid steps per sweep or internal substeps per transition.
pub const MAX_MARKOV_TIME_STEPS: usize = 4_096;
/// Maximum maturity slices in a piecewise-constant local intensity surface.
pub const MAX_MARKOV_MATURITY_SLICES: usize = 64;
/// Maximum Monte Carlo paths accepted by [`simulate_markov_loss_mc`].
pub const MAX_MARKOV_MC_PATHS: usize = 2_000_000;
/// Maximum CTMC jump events per path before raising [`MarkovLossSmileError::PathEventCapExceeded`].
pub const MAX_MARKOV_MC_EVENTS_PER_PATH: usize = 200_000;
/// $L$-stable 2-stage Lawson–Swayne DIRK parameter $\theta = 1 - \sqrt{2}/2$.
pub const LAWSON_SWAYNE_THETA: f64 = 1.0 - FRAC_1_SQRT_2;

const LS_ALPHA: f64 = (1.0 - LAWSON_SWAYNE_THETA) / LAWSON_SWAYNE_THETA;
const LS_BETA: f64 = 1.0 - LS_ALPHA;
const MAX_EXP_LINK_ARG: f64 = 60.0;

/// Typed domain, grid-cap, arbitrage, convergence, and numerical errors for the
/// 2D Markovian local-stochastic intensity credit loss-smile engine.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum MarkovLossSmileError {
    #[error("invalid Markov loss-smile input: {0}")]
    InvalidInput(String),
    #[error("grid or pool limit exceeded: {0}")]
    GridCapExceeded(String),
    #[error("arbitrage or monotonicity bound violated: {0}")]
    ArbitrageViolation(String),
    #[error("calibration or root solver failed to converge: {0}")]
    ConvergenceFailure(String),
    #[error("singular or ill-conditioned calibration IFT Jacobian: {0}")]
    SingularCalibrationJacobian(String),
    #[error("Monte Carlo path exceeded maximum event cap ({0})")]
    PathEventCapExceeded(usize),
    #[error("non-finite value or derivative lane produced: {0}")]
    NonFiniteResult(String),
}

type MResult<T> = Result<T, MarkovLossSmileError>;

// ============================================================================
// 2. Scalar aliases for nested calibration
// ============================================================================

use ql_ad::Real as MarkovScalar;
type Jet1<T> = ql_ad::Jet1<T, true>;

// ============================================================================
// 3. Public Model, Discount Curve & Solver Configurations + Private Ops Traits
// ============================================================================

/// Risk-free discounting curve for the Markov loss-smile engine.
#[derive(Clone, Debug, PartialEq)]
pub enum MarkovDiscountCurve<T = f64> {
    /// Continuous flat risk-free rate $r$: $D(0, t) = e^{-r t}$.
    Flat { rate: T },
    /// Piecewise-linear log-discount curve $D(0, t) = e^{-t z(t)}$ interpolated in $-t z(t)$.
    PiecewiseZero {
        pillar_times: Vec<f64>,
        zero_rates: Vec<T>,
    },
}

trait DiscountOps<S: MarkovScalar> {
    fn validate_inner(&self) -> MResult<()>;
    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovDiscountCurve<U>;
    fn has_active_lanes(&self) -> bool;
    fn neg_log_df_inner(&self, t: f64) -> S;
    fn discount_factor_inner(&self, t: f64) -> S;
    fn step_discount_inner(&self, t1: f64, t2: f64) -> S;
}

impl<S: MarkovScalar> DiscountOps<S> for MarkovDiscountCurve<S> {
    fn validate_inner(&self) -> MResult<()> {
        match self {
            Self::Flat { rate } => {
                if !rate.all_lanes_finite() || rate.val().abs() > 2.0 {
                    return Err(MarkovLossSmileError::InvalidInput(
                        "flat discount rate must be finite and within [-2, 2]".into(),
                    ));
                }
            }
            Self::PiecewiseZero {
                pillar_times,
                zero_rates,
            } => {
                if pillar_times.is_empty()
                    || pillar_times.len() != zero_rates.len()
                    || pillar_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
                    || pillar_times.windows(2).any(|w| w[1] <= w[0])
                    || zero_rates
                        .iter()
                        .any(|r| !r.all_lanes_finite() || r.val().abs() > 2.0)
                {
                    return Err(MarkovLossSmileError::InvalidInput(
                        "invalid piecewise zero discount curve".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovDiscountCurve<U> {
        match self {
            Self::Flat { rate } => MarkovDiscountCurve::Flat { rate: f(*rate) },
            Self::PiecewiseZero {
                pillar_times,
                zero_rates,
            } => MarkovDiscountCurve::PiecewiseZero {
                pillar_times: pillar_times.clone(),
                zero_rates: zero_rates.iter().copied().map(f).collect(),
            },
        }
    }

    fn has_active_lanes(&self) -> bool {
        match self {
            Self::Flat { rate } => rate.has_nonzero_derivative_lanes(),
            Self::PiecewiseZero { zero_rates, .. } => {
                zero_rates.iter().any(|r| r.has_nonzero_derivative_lanes())
            }
        }
    }

    fn neg_log_df_inner(&self, t: f64) -> S {
        if t <= 0.0 {
            return S::zero();
        }
        match self {
            Self::Flat { rate } => *rate * t,
            Self::PiecewiseZero {
                pillar_times,
                zero_rates,
            } => {
                let m = pillar_times.len();
                if t <= pillar_times[0] {
                    return zero_rates[0] * t;
                }
                if t >= pillar_times[m - 1] {
                    return zero_rates[m - 1] * t;
                }
                let hi = pillar_times.partition_point(|&x| x < t);
                let lo = hi - 1;
                let w = (t - pillar_times[lo]) / (pillar_times[hi] - pillar_times[lo]);
                zero_rates[lo] * (pillar_times[lo] * (1.0 - w))
                    + zero_rates[hi] * (pillar_times[hi] * w)
            }
        }
    }

    fn discount_factor_inner(&self, t: f64) -> S {
        if t <= 0.0 {
            S::one()
        } else {
            (-self.neg_log_df_inner(t)).exp()
        }
    }

    fn step_discount_inner(&self, t1: f64, t2: f64) -> S {
        if t2 <= t1 {
            S::one()
        } else {
            (-(self.neg_log_df_inner(t2) - self.neg_log_df_inner(t1))).exp()
        }
    }
}

impl<T: Real> MarkovDiscountCurve<T> {
    /// Validate finiteness and pillar monotonicity.
    pub fn validate(&self) -> MResult<()> {
        self.validate_inner()
    }
    /// Discount factor $D(0, t)$.
    pub fn discount_factor(&self, t: f64) -> T {
        self.discount_factor_inner(t)
    }
    /// Forward discount factor $D(t_1, t_2) = D(0, t_2) / D(0, t_1)$.
    pub fn step_discount(&self, t1: f64, t2: f64) -> T {
        self.step_discount_inner(t1, t2)
    }
}

/// Positive spread-factor intensity link function $\psi(x) > 0$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpreadFactorLink {
    /// Canonical Arnsdorf–Halperin exponential link $\psi(x) = e^x$.
    Exponential,
    /// Scaled exponential link $\psi(x) = e^{\beta_x x}$ with $\beta_x > 0$.
    ScaledExponential { beta_x: f64 },
}

impl SpreadFactorLink {
    fn validate(self) -> MResult<()> {
        match self {
            Self::Exponential => Ok(()),
            Self::ScaledExponential { beta_x } => {
                if !beta_x.is_finite() || beta_x <= 0.0 || beta_x > 20.0 {
                    Err(MarkovLossSmileError::InvalidInput(
                        "ScaledExponential beta_x must be finite in (0, 20]".into(),
                    ))
                } else {
                    Ok(())
                }
            }
        }
    }

    fn eval_inner<S: MarkovScalar>(self, x: S) -> MResult<S> {
        let arg = match self {
            Self::Exponential => x,
            Self::ScaledExponential { beta_x } => x * beta_x,
        };
        if !arg.all_lanes_finite() || arg.val().abs() > MAX_EXP_LINK_ARG {
            return Err(MarkovLossSmileError::NonFiniteResult(format!(
                "spread-factor link exponent out of safe range ({:.3e})",
                arg.val()
            )));
        }
        let v = arg.exp();
        if !v.all_lanes_finite() || v.val() <= 0.0 {
            return Err(MarkovLossSmileError::NonFiniteResult(
                "non-finite spread-factor link value".into(),
            ));
        }
        Ok(v)
    }
}

/// Ornstein–Uhlenbeck + self-exciting jump parameters for the diffusive spread factor $X_t$:
/// $dX_t = -\kappa_X X_t\,dt + \sigma_X\,dW_t + \gamma_J\,dN_t$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpreadFactorParams<T = f64> {
    pub mean_reversion: T,
    pub volatility: T,
    pub default_jump: T,
    pub initial_factor: T,
    pub link: SpreadFactorLink,
}

impl<T: Real> SpreadFactorParams<T> {
    /// Deterministic spread factor ($X_t \equiv 0$, $\psi(0) = 1$) for 1D birth–death limits.
    pub fn deterministic() -> Self {
        Self {
            mean_reversion: T::zero(),
            volatility: T::zero(),
            default_jump: T::zero(),
            initial_factor: T::zero(),
            link: SpreadFactorLink::Exponential,
        }
    }
}

trait SpreadFactorOps<S: MarkovScalar> {
    fn validate_inner(&self) -> MResult<()>;
    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> SpreadFactorParams<U>;
    fn has_active_lanes(&self) -> bool;
}

impl<S: MarkovScalar> SpreadFactorOps<S> for SpreadFactorParams<S> {
    fn validate_inner(&self) -> MResult<()> {
        self.link.validate()?;
        if !self.mean_reversion.all_lanes_finite()
            || self.mean_reversion.val() < 0.0
            || !self.volatility.all_lanes_finite()
            || self.volatility.val() < 0.0
            || !self.default_jump.all_lanes_finite()
            || self.default_jump.val() < 0.0
            || !self.initial_factor.all_lanes_finite()
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "spread factor requires finite kappa_X >= 0, sigma_X >= 0, gamma_J >= 0".into(),
            ));
        }
        Ok(())
    }

    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> SpreadFactorParams<U> {
        SpreadFactorParams {
            mean_reversion: f(self.mean_reversion),
            volatility: f(self.volatility),
            default_jump: f(self.default_jump),
            initial_factor: f(self.initial_factor),
            link: self.link,
        }
    }

    fn has_active_lanes(&self) -> bool {
        self.mean_reversion.has_nonzero_derivative_lanes()
            || self.volatility.has_nonzero_derivative_lanes()
            || self.default_jump.has_nonzero_derivative_lanes()
            || self.initial_factor.has_nonzero_derivative_lanes()
    }
}

/// Krekel (2008) logistic downturn LGD specification:
/// $R_{n+1} = R_{\min} + (R_{\max} - R_{\min})\,\sigma_{\mathrm{logis}}(\alpha_R - \beta_n n / N)$,
/// $\ell_{n+1} = (1 - R_{n+1}) / N$, $L_n = \sum_{m=1}^n \ell_m$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DownturnLgdSpec<T = f64> {
    pub r_min: T,
    pub r_max: T,
    pub alpha_r: T,
    pub beta_n: T,
}

impl<T: Real> DownturnLgdSpec<T> {
    /// Constant recovery $R_{n+1} \equiv R$ across all default counts ($\beta_n = 0$).
    pub fn constant(recovery: T) -> Self {
        Self {
            r_min: recovery,
            r_max: recovery,
            alpha_r: T::zero(),
            beta_n: T::zero(),
        }
    }
    /// Marginal recovery $R_{n+1}$ realized on the $(n+1)$-th pool default ($0 \le n < N$).
    pub fn marginal_recovery(&self, n: usize, pool_size: usize) -> T {
        self.marginal_recovery_inner(n, pool_size)
    }
    /// Compute `(marginal_losses, cumulative_losses)` of lengths `N` and `N + 1`.
    pub fn loss_schedule(&self, pool_size: usize) -> (Vec<T>, Vec<T>) {
        self.loss_schedule_inner(pool_size)
    }
}

trait LgdOps<S: MarkovScalar> {
    fn validate_inner(&self) -> MResult<()>;
    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> DownturnLgdSpec<U>;
    fn has_active_lanes(&self) -> bool;
    fn marginal_recovery_inner(&self, n: usize, pool_size: usize) -> S;
    fn loss_schedule_inner(&self, pool_size: usize) -> (Vec<S>, Vec<S>);
}

impl<S: MarkovScalar> LgdOps<S> for DownturnLgdSpec<S> {
    fn validate_inner(&self) -> MResult<()> {
        if !self.r_min.all_lanes_finite()
            || !self.r_max.all_lanes_finite()
            || !self.alpha_r.all_lanes_finite()
            || !self.beta_n.all_lanes_finite()
            || self.r_min.val() < 0.0
            || self.r_max.val() < self.r_min.val()
            || self.r_max.val() >= 1.0
            || self.beta_n.val() < 0.0
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "downturn LGD requires 0 <= r_min <= r_max < 1, finite alpha_r, beta_n >= 0".into(),
            ));
        }
        Ok(())
    }

    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> DownturnLgdSpec<U> {
        DownturnLgdSpec {
            r_min: f(self.r_min),
            r_max: f(self.r_max),
            alpha_r: f(self.alpha_r),
            beta_n: f(self.beta_n),
        }
    }

    fn has_active_lanes(&self) -> bool {
        self.r_min.has_nonzero_derivative_lanes()
            || self.r_max.has_nonzero_derivative_lanes()
            || self.alpha_r.has_nonzero_derivative_lanes()
            || self.beta_n.has_nonzero_derivative_lanes()
    }

    #[inline]
    fn marginal_recovery_inner(&self, n: usize, pool_size: usize) -> S {
        let z = self.alpha_r - self.beta_n * (n as f64 / pool_size as f64);
        let sig = if z.val() >= 0.0 {
            S::one() / (S::one() + (-z).exp())
        } else {
            let ez = z.exp();
            ez / (S::one() + ez)
        };
        self.r_min + (self.r_max - self.r_min) * sig
    }

    fn loss_schedule_inner(&self, pool_size: usize) -> (Vec<S>, Vec<S>) {
        let inv_n = 1.0 / pool_size as f64;
        let mut marg = Vec::with_capacity(pool_size);
        let mut cum = Vec::with_capacity(pool_size + 1);
        cum.push(S::zero());
        let mut acc = S::zero();
        for n in 0..pool_size {
            let ell = (S::one() - self.marginal_recovery_inner(n, pool_size)) * inv_n;
            marg.push(ell);
            acc += ell;
            cum.push(acc);
        }
        (marg, cum)
    }
}

/// Piecewise-constant maturity slice of local default-count contagion rates $a_k(n) \ge 0$.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalIntensitySlice<T = f64> {
    pub maturity: f64,
    pub rates_by_default_count: Vec<T>,
}

/// Complete 2D Markovian Local-Stochastic Intensity (`BSLP`) multi-name credit loss model.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovLossSmileModel<T = f64> {
    pub pool_size: usize,
    pub spread_factor: SpreadFactorParams<T>,
    pub downturn_lgd: DownturnLgdSpec<T>,
    pub slices: Vec<LocalIntensitySlice<T>>,
}

impl<T: Real> MarkovLossSmileModel<T> {
    /// Homogeneous binomial pure-birth limit ($\sigma_X = 0, \gamma_J = 0, a(t,n) \equiv \lambda_0, \beta_n = 0$).
    pub fn homogeneous_binomial(
        pool_size: usize,
        hazard_rate: T,
        recovery: T,
        maturity: f64,
    ) -> Self {
        Self {
            pool_size,
            spread_factor: SpreadFactorParams::deterministic(),
            downturn_lgd: DownturnLgdSpec::constant(recovery),
            slices: vec![LocalIntensitySlice {
                maturity,
                rates_by_default_count: vec![hazard_rate; pool_size],
            }],
        }
    }
    /// Validate all pool, slice, spread-factor, and downturn-LGD invariants.
    pub fn validate(&self) -> MResult<()> {
        self.validate_inner()
    }
}

trait ModelOps<S: MarkovScalar> {
    fn validate_inner(&self) -> MResult<()>;
    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovLossSmileModel<U>;
    fn slice_index_for_step(&self, t_right: f64) -> usize;
    fn reference_horizon(&self, query_horizon: f64) -> f64;
}

fn validate_base_model_params<S: MarkovScalar>(
    pool_size: usize,
    spread_factor: &SpreadFactorParams<S>,
    downturn_lgd: &DownturnLgdSpec<S>,
) -> MResult<()> {
    if pool_size == 0 {
        return Err(MarkovLossSmileError::InvalidInput(
            "pool_size must be >= 1".into(),
        ));
    }
    if pool_size > MAX_MARKOV_POOL_SIZE {
        return Err(MarkovLossSmileError::GridCapExceeded(format!(
            "pool_size {} exceeds MAX_MARKOV_POOL_SIZE {}",
            pool_size, MAX_MARKOV_POOL_SIZE
        )));
    }
    spread_factor.validate_inner()?;
    downturn_lgd.validate_inner()
}

impl<S: MarkovScalar> ModelOps<S> for MarkovLossSmileModel<S> {
    fn validate_inner(&self) -> MResult<()> {
        validate_base_model_params(self.pool_size, &self.spread_factor, &self.downturn_lgd)?;
        if self.slices.is_empty() {
            return Err(MarkovLossSmileError::InvalidInput(
                "at least one local intensity maturity slice is required".into(),
            ));
        }
        if self.slices.len() > MAX_MARKOV_MATURITY_SLICES {
            return Err(MarkovLossSmileError::GridCapExceeded(format!(
                "slice count {} exceeds MAX_MARKOV_MATURITY_SLICES {}",
                self.slices.len(),
                MAX_MARKOV_MATURITY_SLICES
            )));
        }
        let mut prev_t = 0.0_f64;
        for s in &self.slices {
            if !s.maturity.is_finite() || s.maturity <= prev_t {
                return Err(MarkovLossSmileError::InvalidInput(
                    "slice maturities must be finite and strictly increasing > 0".into(),
                ));
            }
            if s.rates_by_default_count.len() != self.pool_size {
                return Err(MarkovLossSmileError::InvalidInput(format!(
                    "slice rates length {} != pool_size {}",
                    s.rates_by_default_count.len(),
                    self.pool_size
                )));
            }
            if s.rates_by_default_count
                .iter()
                .any(|a| !a.all_lanes_finite() || a.val() < 0.0)
            {
                return Err(MarkovLossSmileError::InvalidInput(
                    "local intensity rates a_k(n) must be finite and >= 0".into(),
                ));
            }
            prev_t = s.maturity;
        }
        Ok(())
    }

    fn map_scalar<U, F: Fn(S) -> U>(&self, f: F) -> MarkovLossSmileModel<U> {
        MarkovLossSmileModel {
            pool_size: self.pool_size,
            spread_factor: self.spread_factor.map_scalar(&f),
            downturn_lgd: self.downturn_lgd.map_scalar(&f),
            slices: self
                .slices
                .iter()
                .map(|s| LocalIntensitySlice {
                    maturity: s.maturity,
                    rates_by_default_count: s
                        .rates_by_default_count
                        .iter()
                        .copied()
                        .map(&f)
                        .collect(),
                })
                .collect(),
        }
    }

    fn slice_index_for_step(&self, t_right: f64) -> usize {
        for (idx, sl) in self.slices.iter().enumerate() {
            if t_right <= sl.maturity {
                return idx;
            }
        }
        self.slices.len() - 1
    }

    /// Canonical reference horizon ensuring Chapman–Kolmogorov spatial grid consistency across
    /// single-horizon and multi-horizon queries for the same model.
    fn reference_horizon(&self, query_horizon: f64) -> f64 {
        self.slices
            .last()
            .map_or(query_horizon, |s| s.maturity.max(query_horizon))
            .max(1.0)
    }
}

/// Time integration for the conservative forward and backward sweeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkovTimeIntegrator {
    /// Second-order Lawson–Swayne DIRK. Internally subdivides a transition
    /// outside its positivity range, without moving any payment or exercise date.
    LawsonSwayneDirk2,
    /// High-accuracy mode. The historical variant name is retained for compatibility.
    /// Uses uniformization because signed Richardson weights can give negative probabilities.
    LawsonSwayneDirk2Richardson4,
}

/// Intra-step discounting convention for default protection and accrual-on-default cashflows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkovProtectionTiming {
    /// Discount step $(t_{k-1}, t_k]$ protection and AoD at cell midpoint $\frac{1}{2}(t_{k-1}+t_k)$.
    StepMidpoint,
    /// Discount step $(t_{k-1}, t_k]$ protection and AoD at cell end $t_k$.
    StepEnd,
}

/// Spatial and temporal discretization configuration for the 2D Markov PDE solvers.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovLossSolverConfig {
    /// One node follows the deterministic OU path $X_0 e^{-\kappa_X t}$
    /// and requires zero volatility and zero jump size.
    pub x_grid_points: usize,
    pub truncation_std_devs: f64,
    pub x_bounds: Option<(f64, f64)>,
    pub time_steps_per_year: usize,
    pub integrator: MarkovTimeIntegrator,
    pub protection_timing: MarkovProtectionTiming,
    /// Optional cap on $\Delta t \cdot q_{\max}$ for the payment grid. By default
    /// refine above 2.2. With `None` only the transition may be subdivided to
    /// respect the Lawson–Swayne positivity bound $1+\sqrt{2}$.
    pub positivity_cfl_cap: Option<f64>,
    pub extra_time_knots: Vec<f64>,
}

impl Default for MarkovLossSolverConfig {
    fn default() -> Self {
        Self {
            x_grid_points: 25,
            truncation_std_devs: 5.0,
            x_bounds: None,
            time_steps_per_year: 48,
            integrator: MarkovTimeIntegrator::LawsonSwayneDirk2,
            protection_timing: MarkovProtectionTiming::StepMidpoint,
            positivity_cfl_cap: Some(2.2),
            extra_time_knots: Vec::new(),
        }
    }
}

impl MarkovLossSolverConfig {
    /// High-accuracy 1D pure-birth configuration ($M_x = 1$, uniformized CTMC).
    pub fn pure_birth_1d(time_steps_per_year: usize) -> Self {
        Self {
            x_grid_points: 1,
            truncation_std_devs: 5.0,
            x_bounds: None,
            time_steps_per_year,
            integrator: MarkovTimeIntegrator::LawsonSwayneDirk2Richardson4,
            protection_timing: MarkovProtectionTiming::StepMidpoint,
            positivity_cfl_cap: None,
            extra_time_knots: Vec::new(),
        }
    }

    fn validate_for_model<S: MarkovScalar>(&self, sf: &SpreadFactorParams<S>) -> MResult<()> {
        if self.x_grid_points == 0 {
            return Err(MarkovLossSmileError::InvalidInput(
                "x_grid_points must be >= 1".into(),
            ));
        }
        if self.x_grid_points > MAX_MARKOV_X_GRID {
            return Err(MarkovLossSmileError::GridCapExceeded(format!(
                "x_grid_points {} exceeds MAX_MARKOV_X_GRID {}",
                self.x_grid_points, MAX_MARKOV_X_GRID
            )));
        }
        if self.x_grid_points == 1
            && (sf.volatility.val() > 0.0
                || sf.default_jump.val() > 0.0
                || sf.volatility.has_nonzero_derivative_lanes()
                || sf.default_jump.has_nonzero_derivative_lanes())
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "x_grid_points == 1 requires deterministic spread factor (sigma_X == 0, gamma_J == 0)".into(),
            ));
        }
        if !self.truncation_std_devs.is_finite()
            || self.truncation_std_devs <= 0.0
            || self.time_steps_per_year == 0
            || self
                .x_bounds
                .is_some_and(|(lo, hi)| !lo.is_finite() || !hi.is_finite() || hi <= lo)
            || self
                .positivity_cfl_cap
                .is_some_and(|c| !c.is_finite() || c <= 0.0)
            || self
                .extra_time_knots
                .iter()
                .any(|t| !t.is_finite() || *t < 0.0)
        {
            return Err(MarkovLossSmileError::InvalidInput(
                "invalid MarkovLossSolverConfig parameters".into(),
            ));
        }
        Ok(())
    }
}

// ============================================================================
// 4. Spatial Grid, Scharfetter–Gummel G_X & Barycentric Jump Matrix J_gamma
// ============================================================================

#[derive(Clone, Debug)]
struct SpatialDiscretization<S: MarkovScalar> {
    x_grid: Vec<S>,
    psi: Vec<S>,
    u_rate: Vec<S>,
    d_rate: Vec<S>,
    jump_rows: Vec<(usize, S, usize, S)>,
    init_weights: (usize, S, usize, S),
    moving_node: Option<SpreadFactorParams<S>>,
}

#[inline]
fn bernoulli_smooth<S: MarkovScalar>(z: S) -> S {
    let zv = z.val();
    if zv.abs() < 1e-3 {
        let z2 = z * z;
        let z4 = z2 * z2;
        S::one() - z * 0.5 + z2 / 12.0 - z4 / 720.0 + (z4 * z2) / 30_240.0
    } else if zv > 40.0 {
        z * (-z).exp()
    } else if zv < -40.0 {
        -z - z * z.exp()
    } else {
        z / z.exp_m1()
    }
}

fn ou_horizon_std<S: MarkovScalar>(kappa: S, sigma: S, horizon: f64) -> S {
    if kappa.val() * horizon > 350. {
        return sigma * (S::from_f64(0.5) / kappa).sqrt();
    }
    let ratio = ql_math::ou_moments::decay_ratio(kappa * (2. * horizon));
    sigma * (ratio * horizon).sqrt()
}

fn build_spatial_discretization<S: MarkovScalar>(
    sf: &SpreadFactorParams<S>,
    pool_size: usize,
    ref_horizon: f64,
    cfg: &MarkovLossSolverConfig,
) -> MResult<SpatialDiscretization<S>> {
    let m = cfg.x_grid_points;
    if m == 1 {
        let x0 = sf.initial_factor;
        let active = |x: S| x.val() != 0. || x.has_nonzero_derivative_lanes();
        return Ok(SpatialDiscretization {
            moving_node: (active(x0) && active(sf.mean_reversion)).then_some(*sf),
            x_grid: vec![x0],
            psi: vec![sf.link.eval_inner(x0)?],
            u_rate: vec![S::zero()],
            d_rate: vec![S::zero()],
            jump_rows: vec![(0, S::one(), 0, S::zero())],
            init_weights: (0, S::one(), 0, S::zero()),
        });
    }

    let (x_min, x_max, centered_on_x0) = if let Some((lo, hi)) = cfg.x_bounds {
        (S::from_f64(lo), S::from_f64(hi), false)
    } else {
        let sig_ref = if sf.volatility.val() == 0.0 && !sf.volatility.has_nonzero_derivative_lanes()
        {
            S::zero()
        } else {
            ou_horizon_std(sf.mean_reversion, sf.volatility, ref_horizon)
        };
        let jump_pad = sf.default_jump * ((pool_size as f64).min(12.0) + 0.37);
        let half_raw = sig_ref * cfg.truncation_std_devs + jump_pad;
        const HALF_FLOOR_EPS: f64 = 1e-3;
        let half = if half_raw.val() < HALF_FLOOR_EPS {
            let u = half_raw / HALF_FLOOR_EPS;
            let d = S::one() - u;
            (u + d * d * d / 3.0) * HALF_FLOOR_EPS
        } else {
            half_raw
        };
        // Include the deterministic OU displacement without introducing a
        // kink into the smooth truncation radius or losing volatility risk.
        let displacement = sf.initial_factor * (-sf.mean_reversion * ref_horizon).exp_m1();
        let half = if displacement.val() == 0. && !displacement.has_nonzero_derivative_lanes() {
            half
        } else {
            let unit = half.val().max(displacement.val().abs());
            let (a, b) = (half / unit, displacement / unit);
            (a * a + b * b).sqrt() * unit
        };
        (sf.initial_factor - half, sf.initial_factor + half, true)
    };

    let dx = (x_max - x_min) / (m - 1) as f64;
    if !dx.all_lanes_finite() || dx.val() <= 0.0 {
        return Err(MarkovLossSmileError::InvalidInput(
            "degenerate spatial grid spacing".into(),
        ));
    }
    let mut x_grid = Vec::with_capacity(m);
    let mut psi = Vec::with_capacity(m);
    for j in 0..m {
        let xj = if centered_on_x0 && m % 2 == 1 && j == m / 2 {
            sf.initial_factor
        } else {
            x_min + dx * j as f64
        };
        psi.push(sf.link.eval_inner(xj)?);
        x_grid.push(xj);
    }

    // Scharfetter–Gummel conservative CTMC tridiagonal generator G_X.
    let mut u_rate = vec![S::zero(); m];
    let mut d_rate = vec![S::zero(); m];
    let zero_vol = sf.volatility.val() == 0.0 && !sf.volatility.has_nonzero_derivative_lanes();
    let diff = if zero_vol {
        S::zero()
    } else {
        let sigma_cells = sf.volatility / dx;
        sigma_cells * 0.5 * sigma_cells
    };
    for j in 0..m {
        let drift_dx =
            if sf.mean_reversion.val() == 0. && !sf.mean_reversion.has_nonzero_derivative_lanes() {
                S::zero()
            } else {
                -sf.mean_reversion * (x_grid[j] / dx)
            };
        if diff.val() > 0.0 {
            let z = drift_dx / diff;
            if j + 1 < m {
                u_rate[j] = diff * bernoulli_smooth(-z);
            }
            if j > 0 {
                d_rate[j] = diff * bernoulli_smooth(z);
            }
        } else if drift_dx.val() > 0.0 {
            if j + 1 < m {
                u_rate[j] = drift_dx;
            }
        } else if drift_dx.val() < 0.0 {
            if j > 0 {
                d_rate[j] = -drift_dx;
            }
        } else {
            if j + 1 < m {
                u_rate[j] = diff;
            }
            if j > 0 {
                d_rate[j] = diff;
            }
        }
        if !u_rate[j].all_lanes_finite() || !d_rate[j].all_lanes_finite() {
            return Err(MarkovLossSmileError::NonFiniteResult(
                "non-finite spatial generator".into(),
            ));
        }
    }

    // Conservative barycentric jump matrix J_gamma.
    let mut jump_rows = Vec::with_capacity(m);
    let zero_jump = sf.default_jump.val() == 0.0 && !sf.default_jump.has_nonzero_derivative_lanes();
    for j in 0..m {
        if zero_jump {
            jump_rows.push((j, S::one(), j, S::zero()));
            continue;
        }
        let y = x_grid[j] + sf.default_jump;
        if y.val() >= x_grid[m - 1].val() {
            jump_rows.push((m - 1, S::one(), m - 1, S::zero()));
        } else if y.val() < x_grid[0].val() {
            jump_rows.push((0, S::one(), 0, S::zero()));
        } else {
            let mut k = j;
            while k + 1 < m - 1 && x_grid[k + 1].val() <= y.val() {
                k += 1;
            }
            while k > 0 && x_grid[k].val() > y.val() {
                k -= 1;
            }
            let w = (y - x_grid[k]) / (x_grid[k + 1] - x_grid[k]);
            jump_rows.push((k, S::one() - w, k + 1, w));
        }
    }

    let init_weights = if centered_on_x0 {
        if m % 2 == 1 {
            (m / 2, S::one(), m / 2, S::zero())
        } else {
            (m / 2 - 1, S::from_f64(0.5), m / 2, S::from_f64(0.5))
        }
    } else {
        let x0 = sf.initial_factor;
        if x0.val() < x_grid[0].val() - 1e-12 || x0.val() > x_grid[m - 1].val() + 1e-12 {
            return Err(MarkovLossSmileError::InvalidInput(
                "initial_factor X_0 lies outside explicit x_bounds".into(),
            ));
        }
        if x0.val() < x_grid[0].val() {
            (0, S::one(), 0, S::zero())
        } else if x0.val() > x_grid[m - 1].val() {
            (m - 1, S::one(), m - 1, S::zero())
        } else {
            let mut k = 0;
            while k + 1 < m - 1 && x_grid[k + 1].val() <= x0.val() {
                k += 1;
            }
            let w = (x0 - x_grid[k]) / (x_grid[k + 1] - x_grid[k]);
            (k, S::one() - w, k + 1, w)
        }
    };

    Ok(SpatialDiscretization {
        x_grid,
        psi,
        u_rate,
        d_rate,
        jump_rows,
        init_weights,
        moving_node: None,
    })
}

impl<S: MarkovScalar> SpatialDiscretization<S> {
    fn nodes_at(&self, t: f64) -> MResult<Vec<S>> {
        if let Some(sf) = self.moving_node {
            let x = weighted_exp(-sf.mean_reversion * t, sf.initial_factor);
            if !x.all_lanes_finite() {
                return Err(MarkovLossSmileError::NonFiniteResult(
                    "deterministic OU node".into(),
                ));
            }
            Ok(vec![x])
        } else {
            Ok(self.x_grid.clone())
        }
    }

    // With one deterministic node the count generator is a fixed matrix
    // times ψ(X0 exp(-κt)) on each slice. Its integrated clock is common to
    // both sweeps and the Gillespie simulation. Integrate the positive link
    // in panels of OU decay time to resolve a fast initial transient.
    fn first_link(&self, left: f64, right: f64) -> MResult<S> {
        let Some(sf) = self.moving_node else {
            return Ok(self.psi[0]);
        };
        let k = sf.mean_reversion;
        let dt = right - left;
        let x_left = weighted_exp(-k * left, sf.initial_factor);
        let rule = ql_math::quadrature::gauss_legendre(16);
        let mut start = 0.;
        let mut average = S::zero();
        for end in [0.25, 0.5, 1., 2., 4., 8., 16., 32., 64.] {
            let stop = (end / k.val().abs() / dt).min(1.);
            let half = (stop - start) * 0.5;
            for (&z, &w) in rule.nodes().iter().zip(rule.weights()) {
                let elapsed = dt * (start + (1. + z) * half);
                average += sf.link.eval_inner(x_left * (-k * elapsed).exp())? * (w * half);
            }
            start = stop;
            if start == 1. {
                break;
            }
        }
        // |log ψ| <= 60 exp(-64) on the remaining interval.
        Ok(average + (1. - start))
    }

    fn init_state_vector(&self, pool_size: usize) -> Vec<S> {
        let mut p = vec![S::zero(); (pool_size + 1) * self.x_grid.len()];
        let (j0, w0, j1, w1) = self.init_weights;
        p[j0] += w0;
        p[j1] += w1;
        p
    }
}

// ============================================================================
// 5. Time Grid & Pre-Factored Block-Bidiagonal Direct Thomas Solvers
// ============================================================================

fn build_time_grid(
    t_start: f64,
    t_end: f64,
    required_knots: &[f64],
    steps_per_year: usize,
    cfl_cap: Option<f64>,
    q_max_by_slice: &[(f64, f64)],
) -> MResult<Vec<f64>> {
    if !t_start.is_finite() || !t_end.is_finite() || t_start < 0.0 || t_end < t_start {
        return Err(MarkovLossSmileError::InvalidInput(
            "invalid PDE time interval".into(),
        ));
    }
    if t_end == t_start {
        return Ok(vec![t_start]);
    }
    let mut knots = vec![t_start, t_end];
    knots.extend(
        required_knots
            .iter()
            .copied()
            .filter(|&t| t.is_finite() && t > t_start && t < t_end),
    );
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    let q_max_at = |t_r: f64| -> f64 {
        q_max_by_slice
            .iter()
            .find(|&&(mat, _)| t_r <= mat)
            .or_else(|| q_max_by_slice.last())
            .map_or(0.0, |x| x.1)
    };
    let mut grid = vec![t_start];
    for w in knots.windows(2) {
        let (a, b) = (w[0], w[1]);
        let len = b - a;
        let mut n_sub = ((len * steps_per_year as f64).ceil() as usize).max(1);
        if let Some(cap) = cfl_cap {
            let qm = q_max_at(b);
            if qm.is_finite() && qm > 0.0 && (len / n_sub as f64) * qm > cap {
                n_sub = n_sub.max(((len * qm) / (cap * 0.90)).ceil() as usize);
            }
        }
        if n_sub > MAX_MARKOV_TIME_STEPS - (grid.len() - 1) {
            return Err(MarkovLossSmileError::GridCapExceeded(format!(
                "time step count exceeds MAX_MARKOV_TIME_STEPS ({MAX_MARKOV_TIME_STEPS})"
            )));
        }
        for s in 1..n_sub {
            let t = a + len * (s as f64 / n_sub as f64);
            if t > *grid.last().unwrap() && t < b {
                grid.push(t);
            }
        }
        grid.push(b);
    }
    Ok(grid)
}

fn compute_q_max_by_slice<S: MarkovScalar>(
    model: &MarkovLossSmileModel<S>,
    spatial: &SpatialDiscretization<S>,
) -> Vec<(f64, f64)> {
    let max_spatial = (0..spatial.x_grid.len())
        .map(|j| spatial.d_rate[j].val() + spatial.u_rate[j].val())
        .fold(0.0_f64, f64::max);
    let limit = if spatial.moving_node.is_some() {
        1.
    } else {
        0.
    };
    let max_psi = spatial.psi.iter().map(|x| x.val()).fold(limit, f64::max);
    model
        .slices
        .iter()
        .map(|sl| {
            let max_lam = sl
                .rates_by_default_count
                .iter()
                .enumerate()
                .map(|(n, &a)| (model.pool_size - n) as f64 * a.val() * max_psi)
                .fold(0.0_f64, f64::max);
            (sl.maturity, max_spatial + max_lam)
        })
        .collect()
}

fn build_model_time_grid<S: MarkovScalar>(
    model: &MarkovLossSmileModel<S>,
    spatial: &SpatialDiscretization<S>,
    horizon: f64,
    extra_knots: &[f64],
    cfg: &MarkovLossSolverConfig,
    disable_cfl: bool,
) -> MResult<Vec<f64>> {
    let mut knots: Vec<f64> = extra_knots.to_vec();
    for sl in &model.slices {
        if sl.maturity < horizon {
            knots.push(sl.maturity);
        }
    }
    knots.extend_from_slice(&cfg.extra_time_knots);
    let q_max = compute_q_max_by_slice(model, spatial);
    let cfl = if disable_cfl {
        None
    } else {
        cfg.positivity_cfl_cap
    };
    build_time_grid(0.0, horizon, &knots, cfg.time_steps_per_year, cfl, &q_max)
}

#[derive(Clone, Debug)]
struct RowTridiagFactors<S: MarkovScalar> {
    psi0: S,
    m: usize,
    sub: Vec<S>,
    inv_piv: Vec<S>,
    c_prime: Vec<S>,
}

impl<S: MarkovScalar> RowTridiagFactors<S> {
    fn factor(
        spatial: &SpatialDiscretization<S>,
        psi0: S,
        slice_rates: &[S],
        pool_size: usize,
        n_max: usize,
        h: f64,
        backward_transpose: bool,
    ) -> MResult<Self> {
        let m = spatial.x_grid.len();
        let rows = n_max + 1;
        let mut sub = vec![S::zero(); m];
        if m > 1 {
            for j in 1..m {
                sub[j] = if backward_transpose {
                    spatial.d_rate[j] * (-h)
                } else {
                    spatial.u_rate[j - 1] * (-h)
                };
            }
        }
        let sup_at = |j: usize| -> S {
            if backward_transpose {
                spatial.u_rate[j] * (-h)
            } else {
                spatial.d_rate[j + 1] * (-h)
            }
        };
        let mut inv_piv = vec![S::zero(); rows * m];
        let mut c_prime = vec![S::zero(); rows * m];
        for n in 0..rows {
            let base = n * m;
            let rate_n = slice_rates
                .get(n)
                .copied()
                .map_or(S::zero(), |a| a * (pool_size - n) as f64);
            let d0 = S::one() + (spatial.d_rate[0] + spatial.u_rate[0] + rate_n * psi0) * h;
            if !d0.all_lanes_finite() || d0.val() <= 0.0 {
                return Err(MarkovLossSmileError::NonFiniteResult(
                    "non-positive Thomas pivot".into(),
                ));
            }
            let inv0 = S::one() / d0;
            inv_piv[base] = inv0;
            if m > 1 {
                c_prime[base] = sup_at(0) * inv0;
            }
            for j in 1..m {
                let dj = S::one()
                    + (spatial.d_rate[j] + spatial.u_rate[j] + rate_n * spatial.psi[j]) * h;
                let denom = dj - sub[j] * c_prime[base + j - 1];
                if !denom.all_lanes_finite() || denom.val() <= 0.0 {
                    return Err(MarkovLossSmileError::NonFiniteResult(
                        "non-positive Thomas pivot".into(),
                    ));
                }
                let inv_d = S::one() / denom;
                inv_piv[base + j] = inv_d;
                if j + 1 < m {
                    c_prime[base + j] = sup_at(j) * inv_d;
                }
            }
        }
        Ok(Self {
            psi0,
            m,
            sub,
            inv_piv,
            c_prime,
        })
    }

    #[inline]
    fn solve_row_in_place(&self, n: usize, rhs_and_out: &mut [S]) {
        let m = self.m;
        let base = n * m;
        rhs_and_out[0] *= self.inv_piv[base];
        if m == 1 {
            return;
        }
        for j in 1..m {
            let prev = rhs_and_out[j - 1];
            rhs_and_out[j] = (rhs_and_out[j] - self.sub[j] * prev) * self.inv_piv[base + j];
        }
        for j in (0..(m - 1)).rev() {
            let next = rhs_and_out[j + 1];
            rhs_and_out[j] -= self.c_prime[base + j] * next;
        }
    }
}

struct SweepScratch<S: MarkovScalar> {
    stage1: Vec<S>,
    rhs2: Vec<S>,
}

impl<S: MarkovScalar> SweepScratch<S> {
    fn new(len: usize) -> Self {
        Self {
            stage1: vec![S::zero(); len],
            rhs2: vec![S::zero(); len],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_fp_stage<S: MarkovScalar>(
    factors: &RowTridiagFactors<S>,
    spatial: &SpatialDiscretization<S>,
    slice_rates: &[S],
    pool_size: usize,
    n_min: usize,
    n_max: usize,
    h: f64,
    rhs: &[S],
    out: &mut [S],
) {
    let m = spatial.x_grid.len();
    for n in n_min..=n_max {
        let rs = n * m;
        out[rs..rs + m].copy_from_slice(&rhs[rs..rs + m]);
        if n > n_min {
            let ps = (n - 1) * m;
            let rate_prev = slice_rates[n - 1] * ((pool_size - (n - 1)) as f64 * h);
            if m == 1 {
                out[rs] += rate_prev * factors.psi0 * out[ps];
            } else {
                for j in 0..m {
                    let flux = rate_prev * spatial.psi[j] * out[ps + j];
                    let (k0, w0, k1, w1) = spatial.jump_rows[j];
                    out[rs + k0] += flux * w0;
                    out[rs + k1] += flux * w1;
                }
            }
        }
        factors.solve_row_in_place(n, &mut out[rs..rs + m]);
    }
}

#[allow(clippy::too_many_arguments)]
fn backward_kolm_stage<S: MarkovScalar>(
    factors: &RowTridiagFactors<S>,
    spatial: &SpatialDiscretization<S>,
    slice_rates: &[S],
    pool_size: usize,
    n_min: usize,
    n_max: usize,
    h: f64,
    phi_by_n: Option<&[S]>,
    rhs: &[S],
    out: &mut [S],
) {
    let m = spatial.x_grid.len();
    for n in (n_min..=n_max).rev() {
        let rs = n * m;
        out[rs..rs + m].copy_from_slice(&rhs[rs..rs + m]);
        if n < n_max && n < pool_size {
            let ns = (n + 1) * m;
            let rate_n = slice_rates[n] * ((pool_size - n) as f64 * h);
            let phi_n = phi_by_n.map_or(S::zero(), |p| p[n]);
            if m == 1 {
                out[rs] += rate_n * factors.psi0 * (out[ns] + phi_n);
            } else {
                for j in 0..m {
                    let (k0, w0, k1, w1) = spatial.jump_rows[j];
                    let jv = out[ns + k0] * w0 + out[ns + k1] * w1;
                    out[rs + j] += rate_n * spatial.psi[j] * (jv + phi_n);
                }
            }
        }
        factors.solve_row_in_place(n, &mut out[rs..rs + m]);
    }
}

fn sparse_transition<const BACKWARD: bool, S: MarkovScalar>(
    spatial: &SpatialDiscretization<S>,
    n_min: usize,
    n_max: usize,
    term: &[S],
    next: &mut [S],
    phi: Option<(&[S], f64)>,
    weights: impl Fn(usize, usize, usize) -> (S, S, S, S),
) {
    let m = spatial.x_grid.len();
    let (lo, hi) = (n_min * m, (n_max + 1) * m);
    next[lo..hi].fill(S::zero());
    for n in n_min..=n_max {
        let row = n * m;
        for (j, &(k0, w0, k1, w1)) in spatial.jump_rows.iter().enumerate() {
            let i = row + j;
            // Use the identical edge list for Q and its transpose.
            let mut edge = |dest: usize, mass: S| {
                if BACKWARD {
                    next[i] += term[dest] * mass;
                } else {
                    next[dest] += term[i] * mass;
                }
            };
            let (stay, down, up, b) = weights(n, j, i);
            edge(i, stay);
            if j > 0 {
                edge(i - 1, down);
            }
            if j + 1 < m {
                edge(i + 1, up);
            }
            if n < n_max {
                if m == 1 {
                    edge(i + 1, b);
                } else {
                    edge(row + m + k0, b * w0);
                    edge(row + m + k1, b * w1);
                }
                if BACKWARD && let Some((cash, pk)) = phi {
                    next[i] += b * (cash[n] * pk);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dirk2_elementary<const BACKWARD: bool, S: MarkovScalar>(
    factors: &RowTridiagFactors<S>,
    spatial: &SpatialDiscretization<S>,
    rates: &[S],
    pool_size: usize,
    n_min: usize,
    n_max: usize,
    dt: f64,
    phi: Option<&[S]>,
    state: &mut [S],
    scratch: &mut SweepScratch<S>,
) {
    let m = spatial.x_grid.len();
    let h = LAWSON_SWAYNE_THETA * dt;
    let (lo, hi) = (n_min * m, (n_max + 1) * m);
    let implicit = |rhs: &[S], out: &mut [S]| {
        if BACKWARD {
            backward_kolm_stage(
                factors, spatial, rates, pool_size, n_min, n_max, h, phi, rhs, out,
            );
        } else {
            forward_fp_stage(
                factors, spatial, rates, pool_size, n_min, n_max, h, rhs, out,
            );
        }
    };
    let (stage1, rhs2) = (&mut scratch.stage1, &mut scratch.rhs2);
    implicit(state, stage1);
    // A subnormal first solve can round low enough to flip the sign
    // of the second RHS. In that case use its equivalent nonnegative
    // form (I - LS_BETA h Q) stage1, including default rewards.
    let cancellation = (lo..hi).any(|i| {
        let first = stage1[i].val();
        first.is_subnormal() && first > 0. && first * LS_ALPHA + state[i].val() * LS_BETA < 0.
    });
    if cancellation {
        let scale = -LS_BETA * h;
        sparse_transition::<BACKWARD, S>(
            spatial,
            n_min,
            n_max,
            stage1,
            rhs2,
            phi.map(|cash| (cash, 1.)),
            |n, j, _| {
                let down = spatial.d_rate[j] * scale;
                let up = spatial.u_rate[j] * scale;
                let link = if j == 0 { factors.psi0 } else { spatial.psi[j] };
                let birth = rates
                    .get(n)
                    .map_or(S::zero(), |&r| r * scale * (pool_size - n) as f64 * link);
                (S::one() - (down + up + birth), down, up, birth)
            },
        );
    } else {
        for i in lo..hi {
            rhs2[i] = stage1[i] * LS_ALPHA + state[i] * LS_BETA;
        }
    }
    implicit(rhs2, state);
}

fn positive_substeps(max_exit: f64, limit: f64) -> MResult<usize> {
    if !max_exit.is_finite() {
        return Err(MarkovLossSmileError::NonFiniteResult(
            "non-finite CTMC step".into(),
        ));
    }
    let parts = ((max_exit / limit).ceil() as usize).max(1);
    if parts > MAX_MARKOV_TIME_STEPS {
        return Err(MarkovLossSmileError::GridCapExceeded(
            "positive transition substep cap exceeded".into(),
        ));
    }
    Ok(parts)
}

// Use exp(hQ) = exp(-mu) sum_k (mu I + hQ)^k/k!. The sparse factors
// are nonnegative. Keeping mu passive and avoiding division by it preserves
// the response to a zero live rate, including mixed second derivatives.
struct UniformizedStep<S: MarkovScalar> {
    parts: usize,
    mu: f64,
    order: usize,
    down: Vec<S>,
    up: Vec<S>,
    stay: Vec<S>,
    birth: Vec<S>,
}

impl<S: MarkovScalar> UniformizedStep<S> {
    fn build(
        spatial: &SpatialDiscretization<S>,
        psi0: S,
        rates: &[S],
        pool_size: usize,
        n_max: usize,
        dt: f64,
        max_poisson_mean: f64,
    ) -> MResult<Self> {
        let m = spatial.x_grid.len();
        let mut down: Vec<_> = spatial.d_rate.iter().map(|&x| x * dt).collect();
        let mut up: Vec<_> = spatial.u_rate.iter().map(|&x| x * dt).collect();
        let mut birth = Vec::with_capacity((n_max + 1) * m);
        let mut stay = Vec::with_capacity((n_max + 1) * m);
        let mut max_exit = 0_f64;
        // The last row is absorbing in the default-count coordinate.
        let rows = rates.iter().copied().chain([S::zero()]);
        for (n, rate) in rows.take(n_max + 1).enumerate() {
            let rate = rate * dt * (pool_size - n) as f64;
            for j in 0..m {
                let b = rate * if j == 0 { psi0 } else { spatial.psi[j] };
                let exit = down[j] + up[j] + b;
                if !exit.all_lanes_finite() || exit.val() < 0. {
                    return Err(MarkovLossSmileError::NonFiniteResult(
                        "invalid integrated CTMC exit rate".into(),
                    ));
                }
                max_exit = max_exit.max(exit.val());
                birth.push(b);
                stay.push(exit);
            }
        }
        // Keep the leading Poisson weight representable and the series short.
        let parts = positive_substeps(max_exit, max_poisson_mean)?;
        let fraction = 1. / parts as f64;
        let mu = max_exit * fraction;
        for x in down.iter_mut().chain(&mut up).chain(&mut birth) {
            *x = *x * fraction;
        }
        for x in &mut stay {
            *x = (S::from_f64(max_exit) - *x) * fraction;
        }

        // Bound the omitted Poisson mass by a geometric series from k+1.
        // Each derivative or additive default reward shifts the tail by one.
        let mut p = (-mu).exp();
        for k in 0..512 {
            let next = k as f64 + 1.;
            if next > mu && p * mu <= 1e-21 * (next - mu) {
                let order = (k + 1 + S::derivative_order()).max(8);
                return Ok(Self {
                    parts,
                    mu,
                    order,
                    down,
                    up,
                    stay,
                    birth,
                });
            }
            p *= mu / next;
        }
        Err(MarkovLossSmileError::ConvergenceFailure(
            "uniformization tail bound".into(),
        ))
    }

    fn apply<const BACKWARD: bool>(
        &self,
        spatial: &SpatialDiscretization<S>,
        n_min: usize,
        n_max: usize,
        phi: Option<&[S]>,
        state: &mut [S],
        scratch: &mut SweepScratch<S>,
    ) {
        let m = spatial.x_grid.len();
        let (lo, hi) = (n_min * m, (n_max + 1) * m);
        let (term, next) = (&mut scratch.stage1, &mut scratch.rhs2);
        for _ in 0..self.parts {
            let mut pk = (-self.mu).exp();
            for i in lo..hi {
                state[i] = state[i] * pk;
                term[i] = state[i];
            }
            for k in 1..=self.order {
                sparse_transition::<BACKWARD, S>(
                    spatial,
                    n_min,
                    n_max,
                    term,
                    next,
                    phi.map(|cash| (cash, pk)),
                    |_, j, i| (self.stay[i], self.down[j], self.up[j], self.birth[i]),
                );
                // Scale before the next sparse product to bound intermediate values.
                let inv = 1. / (k + 1) as f64;
                for i in lo..hi {
                    state[i] += next[i];
                    term[i] = next[i] * inv;
                }
                pk *= self.mu * inv;
            }
        }
    }
}

/// Terminal PMF and average PMF over equal coupon dates. Each rate
/// includes the horizon but excludes the number of surviving names.
pub(crate) struct BirthWeights<S> {
    pub terminal: Vec<S>,
    pub premium: Vec<S>,
}

pub(crate) fn birth_weights<S: MarkovScalar>(
    rates: &[S],
    periods: usize,
    starts: std::ops::RangeInclusive<usize>,
) -> MResult<Vec<BirthWeights<S>>> {
    let n = rates.len();
    let spatial = build_spatial_discretization(
        &SpreadFactorParams::deterministic(),
        n,
        1.,
        &MarkovLossSolverConfig::pure_birth_1d(1),
    )?;
    // The generator is constant across all coupon dates. Combine the
    // Poisson weights for the cash dates within each integration step.
    let step = UniformizedStep::build(&spatial, S::one(), rates, n, n, 1., 128.)?;
    let parts = step.parts;
    let mut result: Vec<_> = starts
        .clone()
        .map(|start| {
            let mut terminal = vec![S::zero(); n + 1];
            let premium = terminal.clone();
            terminal[start] = S::one();
            BirthWeights { terminal, premium }
        })
        .collect();
    // Given a path with j actual defaults, the remaining virtual jumps
    // have conditional Poisson mean ≤ μ. Include j ≤ N additional orders
    // to control relative error even on very senior tranches.
    let order = step.order
        + if step.mu == 0. {
            0
        } else {
            n - *starts.start()
        };
    let mut coupon = vec![0.; order + 1];
    let mut term = vec![S::zero(); n + 1];
    let mut next = term.clone();
    let leading = (-step.mu).exp();
    for part in 0..parts {
        coupon.fill(0.);
        for date in (part * periods / parts + 1)..=((part + 1) * periods / parts) {
            let u = (date * parts - part * periods) as f64 / periods as f64;
            let mut weight = (-step.mu * u).exp() / periods as f64;
            for x in &mut coupon {
                *x += weight;
                weight *= u;
            }
        }
        for (start, p) in starts.clone().zip(&mut result) {
            term.copy_from_slice(&p.terminal);
            for k in start..=n {
                p.terminal[k] = term[k] * leading;
                p.premium[k] += term[k] * coupon[0];
            }
            for (j, &weight) in coupon.iter().enumerate().skip(1) {
                let hi = if part == 0 { (start + j).min(n) } else { n };
                sparse_transition::<false, S>(
                    &spatial,
                    start,
                    hi,
                    &term,
                    &mut next,
                    None,
                    |_, _, k| (step.stay[k], S::zero(), S::zero(), step.birth[k]),
                );
                let inv = 1. / j as f64;
                for k in start..=hi {
                    term[k] = next[k] * inv;
                    p.terminal[k] += term[k] * leading;
                    p.premium[k] += term[k] * weight;
                }
            }
        }
    }
    if !result
        .iter()
        .flat_map(|p| p.terminal.iter().chain(&p.premium))
        .all(S::all_lanes_finite)
    {
        return Err(MarkovLossSmileError::NonFiniteResult(
            "birth chain weights".into(),
        ));
    }
    Ok(result)
}

enum Transition<S: MarkovScalar> {
    Dirk(usize, RowTridiagFactors<S>),
    Uniformized(UniformizedStep<S>),
}

/// Pre-factored forward or backward macro-step operator.
struct StepOperator<S: MarkovScalar> {
    t_l: f64,
    t_r: f64,
    slice_idx: usize,
    step_df: S,
    pay_ratio: S,
    transition: Transition<S>,
}

impl<S: MarkovScalar> StepOperator<S> {
    #[allow(clippy::too_many_arguments)]
    fn build(
        spatial: &SpatialDiscretization<S>,
        slice_rates: &[S],
        slice_idx: usize,
        pool_size: usize,
        n_max: usize,
        t_l: f64,
        t_r: f64,
        integrator: MarkovTimeIntegrator,
        backward_transpose: bool,
        step_df: S,
        pay_ratio: S,
    ) -> MResult<Self> {
        let dt = t_r - t_l;
        let psi0 = spatial.first_link(t_l, t_r)?;
        let transition = if integrator == MarkovTimeIntegrator::LawsonSwayneDirk2 {
            // On frozen and uncapped grids enforce the stability function's
            // positivity bound without introducing additional cash dates.
            let worst = slice_rates
                .iter()
                .take(n_max + 1)
                .enumerate()
                .map(|(n, &rate)| rate.val() * dt * (pool_size - n) as f64)
                .fold(0_f64, f64::max);
            let max_exit = (0..spatial.psi.len())
                .map(|j| {
                    let link = if j == 0 {
                        psi0.val()
                    } else {
                        spatial.psi[j].val()
                    };
                    let drift = (spatial.d_rate[j].val() + spatial.u_rate[j].val()) * dt;
                    drift + worst * link
                })
                .fold(0_f64, f64::max);
            let parts = positive_substeps(max_exit, LS_ALPHA * (1. - 16. * f64::EPSILON))?;
            let h = LAWSON_SWAYNE_THETA * (dt / parts as f64);
            if h == 0. && max_exit > 0. {
                return Err(MarkovLossSmileError::NonFiniteResult(
                    "unrepresentable DIRK step".into(),
                ));
            }
            Transition::Dirk(
                parts,
                RowTridiagFactors::factor(
                    spatial,
                    psi0,
                    slice_rates,
                    pool_size,
                    n_max,
                    h,
                    backward_transpose,
                )?,
            )
        } else {
            Transition::Uniformized(UniformizedStep::build(
                spatial,
                psi0,
                slice_rates,
                pool_size,
                n_max,
                dt,
                16.,
            )?)
        };
        Ok(Self {
            t_l,
            t_r,
            slice_idx,
            step_df,
            pay_ratio,
            transition,
        })
    }

    fn build_backward(
        model: &MarkovLossSmileModel<S>,
        spatial: &SpatialDiscretization<S>,
        discount: &MarkovDiscountCurve<S>,
        t_l: f64,
        t_r: f64,
        cfg: &MarkovLossSolverConfig,
    ) -> MResult<Self> {
        let sl_idx = model.slice_index_for_step(t_r);
        let step_df = discount.step_discount_inner(t_l, t_r);
        let t_pay = step_payment_time(t_l, t_r, cfg.protection_timing);
        let pay_ratio = discount.step_discount_inner(t_l, t_pay) / step_df;
        Self::build(
            spatial,
            &model.slices[sl_idx].rates_by_default_count,
            sl_idx,
            model.pool_size,
            model.pool_size,
            t_l,
            t_r,
            cfg.integrator,
            true,
            step_df,
            pay_ratio,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_forward(
        &self,
        spatial: &SpatialDiscretization<S>,
        slice_rates: &[S],
        pool_size: usize,
        n_min: usize,
        n_max: usize,
        p: &mut [S],
        scratch: &mut SweepScratch<S>,
    ) {
        match &self.transition {
            Transition::Dirk(parts, factors) => {
                for _ in 0..*parts {
                    dirk2_elementary::<false, S>(
                        factors,
                        spatial,
                        slice_rates,
                        pool_size,
                        n_min,
                        n_max,
                        (self.t_r - self.t_l) / *parts as f64,
                        None,
                        p,
                        scratch,
                    );
                }
            }
            Transition::Uniformized(op) => {
                op.apply::<false>(spatial, n_min, n_max, None, p, scratch)
            }
        }
    }

    fn apply_backward(
        &self,
        model: &MarkovLossSmileModel<S>,
        spatial: &SpatialDiscretization<S>,
        n_min: usize,
        phi_scaled: Option<&[S]>,
        v: &mut [S],
        scratch: &mut SweepScratch<S>,
    ) {
        let m = spatial.x_grid.len();
        let dt = self.t_r - self.t_l;
        let (lo, hi) = (n_min * m, (model.pool_size + 1) * m);
        let rates = &model.slices[self.slice_idx].rates_by_default_count;
        match &self.transition {
            Transition::Dirk(parts, factors) => {
                for _ in 0..*parts {
                    dirk2_elementary::<true, S>(
                        factors,
                        spatial,
                        rates,
                        model.pool_size,
                        n_min,
                        model.pool_size,
                        dt / *parts as f64,
                        phi_scaled,
                        v,
                        scratch,
                    );
                }
            }
            Transition::Uniformized(op) => {
                op.apply::<true>(spatial, n_min, model.pool_size, phi_scaled, v, scratch)
            }
        }
        for x in &mut v[lo..hi] {
            *x *= self.step_df;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_macro_step<S: MarkovScalar>(
    spatial: &SpatialDiscretization<S>,
    slice_rates: &[S],
    pool_size: usize,
    n_min: usize,
    n_max: usize,
    (t_l, t_r): (f64, f64),
    integrator: MarkovTimeIntegrator,
    p: &mut [S],
    scratch: &mut SweepScratch<S>,
) -> MResult<()> {
    let op = StepOperator::build(
        spatial,
        slice_rates,
        0,
        pool_size,
        n_max,
        t_l,
        t_r,
        integrator,
        false,
        S::one(),
        S::one(),
    )?;
    op.apply_forward(spatial, slice_rates, pool_size, n_min, n_max, p, scratch);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_slice_sweep<S: MarkovScalar>(
    spatial: &SpatialDiscretization<S>,
    slice_rates: &[S],
    pool_size: usize,
    n_min: usize,
    n_max: usize,
    grid: &[f64],
    integrator: MarkovTimeIntegrator,
    p: &mut [S],
    scratch: &mut SweepScratch<S>,
) -> MResult<()> {
    let mut cached: Option<(f64, StepOperator<S>)> = None;
    for w in grid.windows(2) {
        let dt = w[1] - w[0];
        let reuse = cached
            .as_ref()
            .is_some_and(|(cdt, _)| spatial.moving_node.is_none() && dt == *cdt);
        if !reuse {
            let op = StepOperator::build(
                spatial,
                slice_rates,
                0,
                pool_size,
                n_max,
                w[0],
                w[1],
                integrator,
                false,
                S::one(),
                S::one(),
            )?;
            cached = Some((dt, op));
        }
        cached.as_ref().unwrap().1.apply_forward(
            spatial,
            slice_rates,
            pool_size,
            n_min,
            n_max,
            p,
            scratch,
        );
    }
    Ok(())
}

// ============================================================================
// 6. Distribution Snapshots, Forward & Backward Entry Points
// ============================================================================

/// Joint 2D $(N_t, X_t)$ probability distribution snapshot at time $t$.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovDistributionSnapshot<T = f64> {
    pub time: f64,
    pub x_grid: Vec<T>,
    /// Flat row-major $(N+1) \times M_x$ probabilities $p_{n, j}(t)$.
    pub joint_probabilities: Vec<T>,
    /// Marginal default-count PMF $p_n(t) = \sum_{j=0}^{M_x-1} p_{n, j}(t)$.
    pub default_count_pmf: Vec<T>,
    /// Cumulative portfolio loss $L_n$ for $n = 0, \dots, N$.
    pub cumulative_losses: Vec<T>,
    pub total_mass: T,
    pub min_probability: f64,
    pub expected_default_count: T,
    pub expected_portfolio_loss: T,
}

impl<T: Real> MarkovDistributionSnapshot<T> {
    /// Expected base tranche loss $\mathbb{E}[\min(L_t, K)]$ on $[0, K]$.
    pub fn expected_base_tranche_loss(&self, detachment: T) -> T {
        if detachment.val() <= 0.0 {
            return T::zero();
        }
        self.default_count_pmf
            .iter()
            .zip(self.cumulative_losses.iter())
            .fold(T::zero(), |acc, (&p_n, &l_n)| {
                acc + p_n * l_n.min_val(detachment)
            })
    }

    /// Expected mezzanine tranche loss $\mathbb{E}[(L_t - A)^+ - (L_t - D)^+]$ on $[A, D]$.
    pub fn expected_tranche_loss(&self, attachment: T, detachment: T) -> T {
        if detachment.val() <= attachment.val() {
            return T::zero();
        }
        self.default_count_pmf
            .iter()
            .zip(self.cumulative_losses.iter())
            .fold(T::zero(), |acc, (&p_n, &l_n)| {
                acc + p_n * tranche_layer_loss(l_n, attachment, detachment)
            })
    }
}

fn snapshot_from_joint<S: MarkovScalar>(
    time: f64,
    spatial: &SpatialDiscretization<S>,
    joint: &[S],
    cum_losses: &[S],
    pool_size: usize,
) -> MResult<MarkovDistributionSnapshot<S>> {
    let m = spatial.x_grid.len();
    let mut pmf = vec![S::zero(); pool_size + 1];
    let (mut total_mass, mut exp_n, mut exp_l, mut min_p) =
        (S::zero(), S::zero(), S::zero(), f64::INFINITY);
    for n in 0..=pool_size {
        let mut row_sum = S::zero();
        for &p_nj in &joint[n * m..(n + 1) * m] {
            if !p_nj.all_lanes_finite() {
                return Err(MarkovLossSmileError::NonFiniteResult(
                    "non-finite joint probability in FP sweep".into(),
                ));
            }
            if p_nj.val() < 0. {
                return Err(MarkovLossSmileError::ArbitrageViolation(
                    "negative joint probability".into(),
                ));
            }
            min_p = min_p.min(p_nj.val());
            row_sum += p_nj;
        }
        pmf[n] = row_sum;
        total_mass += row_sum;
        exp_n += row_sum * n as f64;
        exp_l += row_sum * cum_losses[n];
    }
    if !total_mass.all_lanes_finite() || !exp_n.all_lanes_finite() || !exp_l.all_lanes_finite() {
        return Err(MarkovLossSmileError::NonFiniteResult(
            "non-finite probability aggregate".into(),
        ));
    }
    Ok(MarkovDistributionSnapshot {
        time,
        x_grid: spatial.nodes_at(time)?,
        joint_probabilities: joint.to_vec(),
        default_count_pmf: pmf,
        cumulative_losses: cum_losses.to_vec(),
        total_mass,
        min_probability: min_p,
        expected_default_count: exp_n,
        expected_portfolio_loss: exp_l,
    })
}

fn solve_distributions_inner<S: MarkovScalar>(
    model: &MarkovLossSmileModel<S>,
    times: &[f64],
    cfg: &MarkovLossSolverConfig,
) -> MResult<Vec<MarkovDistributionSnapshot<S>>> {
    model.validate_inner()?;
    cfg.validate_for_model(&model.spread_factor)?;
    if times.is_empty() || times.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err(MarkovLossSmileError::InvalidInput(
            "evaluation times must be non-empty, finite, and >= 0".into(),
        ));
    }
    let max_t = times.iter().copied().fold(0.0_f64, f64::max);
    let spatial = build_spatial_discretization(
        &model.spread_factor,
        model.pool_size,
        model.reference_horizon(max_t),
        cfg,
    )?;
    let (_, cum_losses) = model.downturn_lgd.loss_schedule_inner(model.pool_size);
    let grid = build_model_time_grid(model, &spatial, max_t, times, cfg, false)?;

    let mut order: Vec<(usize, usize, f64)> = Vec::with_capacity(times.len());
    for (orig_idx, &qt) in times.iter().enumerate() {
        let target_idx =
            find_nearest_grid_knot(&grid, qt, "requested snapshot time missing from PDE grid")?;
        order.push((target_idx, orig_idx, qt));
    }
    order.sort_by_key(|&(target_idx, orig_idx, _)| (target_idx, orig_idx));

    let mut p = spatial.init_state_vector(model.pool_size);
    let mut scratch = SweepScratch::new(p.len());
    let mut results: Vec<Option<MarkovDistributionSnapshot<S>>> = vec![None; times.len()];
    let mut q_ptr = 0usize;

    while q_ptr < order.len() && order[q_ptr].0 == 0 {
        let (_, orig_idx, qt) = order[q_ptr];
        results[orig_idx] = Some(snapshot_from_joint(
            qt,
            &spatial,
            &p,
            &cum_losses,
            model.pool_size,
        )?);
        q_ptr += 1;
    }
    for (step_idx, w) in grid.windows(2).enumerate() {
        if q_ptr == order.len() {
            break;
        }
        let sl_idx = model.slice_index_for_step(w[1]);
        forward_macro_step(
            &spatial,
            &model.slices[sl_idx].rates_by_default_count,
            model.pool_size,
            0,
            model.pool_size,
            (w[0], w[1]),
            cfg.integrator,
            &mut p,
            &mut scratch,
        )?;
        let grid_idx = step_idx + 1;
        while q_ptr < order.len() && order[q_ptr].0 == grid_idx {
            let (_, orig_idx, qt) = order[q_ptr];
            results[orig_idx] = Some(snapshot_from_joint(
                qt,
                &spatial,
                &p,
                &cum_losses,
                model.pool_size,
            )?);
            q_ptr += 1;
        }
    }
    results
        .into_iter()
        .map(|o| {
            o.ok_or_else(|| {
                MarkovLossSmileError::ConvergenceFailure("missing snapshot time".into())
            })
        })
        .collect()
}

/// Solve the 2D forward Fokker–Planck PDE from $t = 0$ to `horizon`.
pub fn solve_markov_loss_distribution<T: Real>(
    model: &MarkovLossSmileModel<T>,
    horizon: f64,
    cfg: &MarkovLossSolverConfig,
) -> MResult<MarkovDistributionSnapshot<T>> {
    TapeScope::rollback_on_err(|| Ok(solve_distributions_inner(model, &[horizon], cfg)?.remove(0)))
}

/// Solve the 2D forward Fokker–Planck PDE once across multiple requested horizons.
pub fn solve_markov_loss_distributions_at_times<T: Real>(
    model: &MarkovLossSmileModel<T>,
    times: &[f64],
    cfg: &MarkovLossSolverConfig,
) -> MResult<Vec<MarkovDistributionSnapshot<T>>> {
    TapeScope::rollback_on_err(|| solve_distributions_inner(model, times, cfg))
}

/// Output of [`evaluate_markov_backward_terminal`], verifying exact discrete-adjoint tower law.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkovBackwardTerminalReport<T = f64> {
    pub value_at_zero: T,
    pub value_surface_t0: Vec<T>,
    pub forward_tower_value: T,
    pub tower_law_error: T,
}

/// Solve the discrete-adjoint backward Kolmogorov PDE from `expiry` to `0` for an arbitrary
/// $(N+1) \times M_x$ terminal payoff surface $V(T_e; n, j)$.
pub fn evaluate_markov_backward_terminal<T: Real>(
    model: &MarkovLossSmileModel<T>,
    discount: &MarkovDiscountCurve<T>,
    expiry: f64,
    terminal_payoff: &[T],
    cfg: &MarkovLossSolverConfig,
) -> MResult<MarkovBackwardTerminalReport<T>> {
    TapeScope::rollback_on_err(|| {
        model.validate_inner()?;
        discount.validate_inner()?;
        cfg.validate_for_model(&model.spread_factor)?;
        let expected_len = (model.pool_size + 1) * cfg.x_grid_points;
        if !expiry.is_finite()
            || expiry < 0.0
            || terminal_payoff.len() != expected_len
            || terminal_payoff.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(MarkovLossSmileError::InvalidInput(format!(
                "invalid expiry or terminal_payoff (expected finite length {expected_len})"
            )));
        }
        let spatial = build_spatial_discretization(
            &model.spread_factor,
            model.pool_size,
            model.reference_horizon(expiry),
            cfg,
        )?;
        let grid = build_model_time_grid(model, &spatial, expiry, &[], cfg, false)?;
        let p0 = spatial.init_state_vector(model.pool_size);
        let mut p = p0.clone();
        let mut scratch = SweepScratch::new(p.len());
        for w in grid.windows(2) {
            let sl_idx = model.slice_index_for_step(w[1]);
            forward_macro_step(
                &spatial,
                &model.slices[sl_idx].rates_by_default_count,
                model.pool_size,
                0,
                model.pool_size,
                (w[0], w[1]),
                cfg.integrator,
                &mut p,
                &mut scratch,
            )?;
        }
        let mut v = terminal_payoff.to_vec();
        for w in grid.windows(2).rev() {
            let op = StepOperator::build_backward(model, &spatial, discount, w[0], w[1], cfg)?;
            op.apply_backward(model, &spatial, 0, None, &mut v, &mut scratch);
        }
        let val0 = dot_slice(&p0, &v);
        let fwd_tower = discount.discount_factor_inner(expiry) * dot_slice(&p, terminal_payoff);
        if !val0.all_lanes_finite() || !fwd_tower.all_lanes_finite() {
            return Err(MarkovLossSmileError::NonFiniteResult(
                "non-finite backward valuation".into(),
            ));
        }
        Ok(MarkovBackwardTerminalReport {
            value_at_zero: val0,
            value_surface_t0: v,
            forward_tower_value: fwd_tower,
            tower_law_error: (val0 - fwd_tower).abs(),
        })
    })
}

fn resolve_coupon_periods(
    start_time: f64,
    payment_times: &[f64],
    accrual_fractions: &[f64],
) -> MResult<Vec<(f64, f64, f64)>> {
    if !start_time.is_finite()
        || start_time < 0.0
        || payment_times.is_empty()
        || payment_times
            .iter()
            .any(|t| !t.is_finite() || *t <= start_time + 1e-9)
        || payment_times.windows(2).any(|w| w[1] <= w[0] + 1e-9)
        || (!accrual_fractions.is_empty() && accrual_fractions.len() != payment_times.len())
    {
        return Err(MarkovLossSmileError::InvalidInput(
            "invalid coupon payment_times or accrual_fractions".into(),
        ));
    }
    let mut periods = Vec::with_capacity(payment_times.len());
    let mut prev = start_time;
    for (i, &t_end) in payment_times.iter().enumerate() {
        let alpha = if accrual_fractions.is_empty() {
            t_end - prev
        } else {
            let a = accrual_fractions[i];
            if !a.is_finite() || a <= 0.0 {
                return Err(MarkovLossSmileError::InvalidInput(
                    "accrual_fractions must be > 0".into(),
                ));
            }
            a
        };
        periods.push((prev, t_end, alpha));
        prev = t_end;
    }
    Ok(periods)
}

fn resolve_period_grid_indices(
    grid: &[f64],
    periods: &[(f64, f64, f64)],
    err_msg: &str,
) -> MResult<Vec<usize>> {
    periods
        .iter()
        .map(|&(_, end, _)| find_nearest_grid_knot(grid, end, err_msg))
        .collect()
}

fn find_nearest_grid_knot(grid: &[f64], target: f64, err_msg: &str) -> MResult<usize> {
    let i = grid.partition_point(|&v| v < target);
    // Keep the earlier knot at an exact tie.
    let nearest = if i > 0 && (i == grid.len() || target - grid[i - 1] <= grid[i] - target) {
        i - 1
    } else {
        i
    };
    if grid
        .get(nearest)
        .is_some_and(|&t| (t - target).abs() <= 1e-12)
    {
        Ok(nearest)
    } else {
        Err(MarkovLossSmileError::ConvergenceFailure(err_msg.into()))
    }
}

#[inline]
fn step_payment_time(t_l: f64, t_r: f64, timing: MarkovProtectionTiming) -> f64 {
    match timing {
        MarkovProtectionTiming::StepMidpoint => 0.5 * (t_l + t_r),
        MarkovProtectionTiming::StepEnd => t_r,
    }
}

#[inline]
pub(crate) fn tranche_layer_loss<S: MarkovScalar>(loss: S, a: S, d: S) -> S {
    // At detachment the second positive part is active.
    if loss.val() >= d.val() {
        d - a
    } else {
        (loss - a).max_val(S::zero())
    }
}

#[inline]
fn dot_slice<S: MarkovScalar>(a: &[S], b: &[S]) -> S {
    a.iter()
        .zip(b.iter())
        .fold(S::zero(), |acc, (&x, &y)| acc + x * y)
}

#[inline]
fn expect_state_vec<S: MarkovScalar, const N: usize>(
    p: &[S],
    g: [&[S]; N],
    n_min: usize,
    pool_size: usize,
    m: usize,
) -> [S; N] {
    let mut sum = [S::zero(); N];
    for n in n_min..=pool_size {
        let row_p = p[n * m..(n + 1) * m]
            .iter()
            .copied()
            .fold(S::zero(), |a, b| a + b);
        for i in 0..N {
            sum[i] += row_p * g[i][n];
        }
    }
    sum
}
