//! Filtered Historical Simulation (FHS) CCP Initial Margin engine with
//! EMIR RTS 153/2013 Art. 28 Anti-Procyclicality (APC) tools, smooth
//! Harrell–Davis quantiles and coherent Expected Shortfall, exact Euler
//! per-position allocation, rolling procyclicality diagnostics, and full
//! `<T: Real>` (`f64` / `Dual` / `Dual2` / `TapeVar`) automatic differentiation.
//!
//! # Mathematical Overview
//!
//! Given a chronological historical return matrix $R \in \mathbb{R}^{N \times d}$
//! ($N \ge 2$ daily observations, $d \ge 1$ risk factors) and portfolio factor
//! exposures $\Delta \in \mathbb{R}^d$, the 1-day portfolio loss on date $t$ is
//! $L_t(\Delta) = -\sum_{i=0}^{d-1} \Delta_i r_{t, i}$.
//!
//! ## Volatility Filtering & Scaling Modes
//!
//! Two standard CCP scaling conventions are supported:
//!
//! - **Factor-level FHS** ([`FhsScalingMode::FactorLevel`]): filters each risk
//!   factor $i$'s conditional variance series $\sigma_{t, i}^2$ independently
//!   (EWMA, GARCH(1,1), or unfiltered), standardizes historical innovations
//!   $z_{t, i} = r_{t, i} / \sigma_{t, i}$, and scales by the effective forecast
//!   volatility $\sigma_{\mathrm{eff}, T, i} = \max(\sigma_{T, i}, \sigma_{\mathrm{floor}})$
//!   to form $\tilde{r}_{t, i} = z_{t, i} \sigma_{\mathrm{eff}, T, i}$,
//!   preserving the full empirical cross-factor copula and tail dependence, and
//!   evaluates portfolio losses $\tilde{L}_t(\Delta) = -\sum_i \Delta_i \tilde{r}_{t, i}$.
//! - **Portfolio-level FHS** ([`FhsScalingMode::PortfolioLevel`]): normalizes
//!   exposures to the unit direction $\hat{\Delta} = \Delta / \|\Delta\|_2$,
//!   filters the unit-direction portfolio loss series
//!   $\ell_t(\hat{\Delta}) = -\sum_i \hat{\Delta}_i r_{t, i}$ with conditional
//!   volatility $\sigma_t(\hat{\Delta})$ and forecast volatility
//!   $\sigma_{\mathrm{eff}, T}(\hat{\Delta}) = \max(\sigma_T(\hat{\Delta}), \sigma_{\mathrm{floor}})$,
//!   and rescales $\tilde{L}_t(\Delta) = \|\Delta\|_2 (\ell_t(\hat{\Delta}) / \sigma_t(\hat{\Delta})) \sigma_{\mathrm{eff}, T}(\hat{\Delta})$,
//!   guaranteeing exact degree-1 positive homogeneity, unit consistency with
//!   `FactorLevel` `vol_floor`/`omega`, and exact Euler additivity.
//!
//! Variance recursions are normalized by a constant primal scale $S$ so neither
//! tiny ($10^{-150}$) nor huge ($10^{150}$) return/position magnitudes overflow
//! or underflow while preserving exact automatic derivatives.
//!
//! ## Smooth L-Estimators & Canonical Tie Symmetry
//!
//! For ascending sorted filtered losses $\tilde{L}_{(1)} \le \dots \le \tilde{L}_{(N)}$,
//! the 1-day risk measure is an L-estimator $\sum_{k=1}^N W_k \tilde{L}_{(k)}$
//! scaled by $\sqrt{\mathrm{MPOR}}$:
//!
//! - [`QuantileMethod::Empirical`]: linear-interpolated Type-7 quantile for VaR
//!   and exact Acerbi–Tasche tail average for ES (provably $\mathrm{ES} \ge \mathrm{VaR}$
//!   and coherent for all $N \ge 2, \alpha \in (0, 1)$).
//! - [`QuantileMethod::HarrellDavis`]: Harrell & Davis (1982) regularized
//!   incomplete beta weights $W_k(\alpha) = I_{k/N}(a, b) - I_{(k-1)/N}(a, b)$
//!   with $a = (N+1)\alpha, b = (N+1)(1-\alpha)$ for VaR, and spectral integrated
//!   weights $\widetilde{W}_k(\alpha) = \frac{1}{1-\alpha} \int_\alpha^1 W_k(u)\,du$
//!   evaluated via adaptive composite Gauss–Legendre quadrature with monotone
//!   isotonic projection (PAVA) for ES, guaranteeing strict coherence,
//!   $\mathrm{ES} \ge \mathrm{VaR}$, and positive homogeneity of degree 1.
//!
//! Exact primal ties in sorted losses average their order-statistic weights
//! across each tie group so permutation symmetry holds identically across all
//! AD derivative lanes.
//!
//! ## EMIR RTS 153/2013 Article 28 APC Tools
//!
//! - [`ApcTool::None`]: raw FHS margin without APC overlay.
//! - [`ApcTool::MarginBuffer`] (Art. 28(1)(a)): applies
//!   $\mathrm{IM}_{\mathrm{FHS}} + b \max(\mathrm{IM}_{\mathrm{FHS}}, 0)$
//!   in single-date evaluation (so the buffer add-on is always non-negative),
//!   and dynamically exhausts and rebuilds the buffer across rolling
//!   [`FhsCcpMarginModel::margin_path`] trajectories when raw margin spikes
//!   exceed calm baselines.
//! - [`ApcTool::StressedWeight`] (Art. 28(1)(b)): exact convex risk-measure blend
//!   $(1 - w_s)\,\mathrm{IM}_{\mathrm{live}} + w_s\,\mathrm{IM}_{\mathrm{stressed}}$,
//!   where $\mathrm{IM}_{\mathrm{stressed}}$ is evaluated on unfiltered stressed
//!   observations so crisis shocks are not scaled down during calm regimes.
//! - [`ApcTool::LookbackFloor`] (Art. 28(1)(c)): unfiltered lookback floor
//!   $\mathrm{IM}_{\mathrm{APC}} = \max(\mathrm{IM}_{\mathrm{FHS}}, \mathrm{IM}_{\mathrm{10Y}})$,
//!   or homogeneous smooth-max
//!   $h_\varepsilon(A, B) = \frac{1}{2}(A + B + \sqrt{(A - B)^2 + 4\varepsilon^2 A_+ B_+})$
//!   ($A_+ = \max(A, 0)$) for `floor_smoothing_eps` $\varepsilon \in (0, 1)$,
//!   preserving $h_\varepsilon(A, B) \ge \max(A, B)$ on all of $\mathbb{R}^2$,
//!   exact positive homogeneity, coherence, Euler additivity, and smooth `Dual2`
//!   Hessians across the positive-orthant floor kink.

use ql_ad::{Real, TapeScope};
use ql_math::quadrature::gauss_legendre;
use ql_math::{lgamma_f64, try_incomplete_beta_f64};
use thiserror::Error;

/// Default RiskMetrics daily EWMA decay factor ($\lambda = 0.94$).
pub const DEFAULT_EWMA_LAMBDA: f64 = 0.94;
/// Default EWMA initialization window (20 trading days).
pub const DEFAULT_EWMA_INIT_WINDOW: usize = 20;
/// Default CCP initial-margin confidence level (99%).
pub const DEFAULT_FHS_CONFIDENCE: f64 = 0.99;
/// Default CCP Margin Period of Risk (5 trading days for OTC derivatives).
pub const DEFAULT_CCP_MPOR_DAYS: f64 = 5.0;
/// Default EMIR RTS 153/2013 Art. 28(1)(a) minimum margin buffer fraction (25%).
pub const EMIR_MIN_MARGIN_BUFFER: f64 = 0.25;
/// Default EMIR RTS 153/2013 Art. 28(1)(b) minimum stressed observation weight (25%).
pub const EMIR_MIN_STRESSED_WEIGHT: f64 = 0.25;

/// Errors returned by FHS CCP initial margin configuration, filtering, and evaluation.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum FhsMarginError {
    /// Historical return matrix has too few observations.
    #[error("insufficient historical observations: got {got}, need at least {min_required}")]
    InsufficientObservations { got: usize, min_required: usize },
    /// Historical return matrix has zero risk factors.
    #[error("return matrix has zero risk factors")]
    EmptyRiskFactors,
    /// Historical return matrix rows do not all share the same factor count.
    #[error("ragged return matrix at row {row}: expected {expected} factors, got {got}")]
    RaggedReturns {
        row: usize,
        expected: usize,
        got: usize,
    },
    /// Non-finite value (primal or AD derivative lane) encountered in inputs or outputs.
    #[error("non-finite value encountered: {context}")]
    NonFiniteValue { context: String },
    /// Portfolio position vector length does not match risk-factor dimension.
    #[error("position vector length mismatch: expected {expected} factors, got {got}")]
    DimensionMismatch { expected: usize, got: usize },
    /// Confidence level outside the open unit interval `(0, 1)`.
    #[error("invalid confidence level {confidence}: must be finite and strictly in (0, 1)")]
    InvalidConfidence { confidence: f64 },
    /// Margin Period of Risk horizon is non-finite or non-positive.
    #[error("invalid MPOR horizon {mpor_days}: must be finite and strictly positive")]
    InvalidMpor { mpor_days: f64 },
    /// Invalid EWMA/GARCH filter parameter or volatility floor setting.
    #[error("invalid volatility filter specification: {reason}")]
    InvalidFilterSpec { reason: String },
    /// Invalid EMIR Art. 28 APC configuration or auxiliary return matrix.
    #[error("invalid APC specification: {reason}")]
    InvalidApcSpec { reason: String },
    /// Invalid rolling window length for [`FhsCcpMarginModel::margin_path`].
    #[error(
        "invalid rolling window {window} for {available} observations (require 2 <= window <= available)"
    )]
    InvalidWindow { window: usize, available: usize },
    /// Historical or forecast volatility is zero where a positive value is required.
    #[error("zero filtered volatility encountered ({context})")]
    ZeroFilteredVolatility { context: String },
    /// Underlying special-function or numerical kernel failure.
    #[error("numerical failure in {context}")]
    NumericalFailure { context: String },
}

/// Conditional variance filter specification for Filtered Historical Simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VolFilterSpec<T: Real = f64> {
    /// RiskMetrics exponentially weighted moving average variance filter:
    /// $\sigma_t^2 = \lambda \sigma_{t-1}^2 + (1 - \lambda) x_{t-1}^2$ with
    /// $\lambda \in (0, 1]$ (`lambda = 1.0` recovers exact plain historical simulation
    /// while preserving the left-hand derivative w.r.t. $\lambda$), initialized at
    /// the mean squared value over the first `init_window.min(n)` observations.
    Ewma { lambda: T, init_window: usize },
    /// Stationary GARCH(1,1) conditional variance filter:
    /// $\sigma_t^2 = \omega + \alpha x_{t-1}^2 + \beta \sigma_{t-1}^2$ with
    /// $\omega > 0, \alpha \ge 0, \beta \ge 0, \alpha + \beta < 1$.
    Garch11 { omega: T, alpha: T, beta: T },
    /// Unfiltered plain historical simulation ($\sigma_t \equiv 1$).
    Unfiltered,
}

impl<T: Real> Default for VolFilterSpec<T> {
    fn default() -> Self {
        Self::Ewma {
            lambda: T::from_f64(DEFAULT_EWMA_LAMBDA),
            init_window: DEFAULT_EWMA_INIT_WINDOW,
        }
    }
}

/// Initial variance convention $\sigma_0^2$ for [`VolFilterSpec::Garch11`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GarchInitMode {
    /// Stationary unconditional variance $\sigma_0^2 = \omega / (1 - \alpha - \beta)$.
    #[default]
    UnconditionalVariance,
    /// Initial sample second moment $\sigma_0^2 = \frac{1}{m}\sum_{t=0}^{m-1} x_t^2$
    /// with $m = \min(\text{init\_window}, N)$.
    SampleVariance { init_window: usize },
}

/// Volatility filtering and residual scaling convention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FhsScalingMode {
    /// Filter each risk factor $i$'s volatility $\sigma_{t, i}$ independently and
    /// form rescaled factor returns $\tilde{r}_{t, i} = (r_{t, i} / \sigma_{t, i}) \sigma_{\mathrm{eff}, T, i}$,
    /// preserving historical cross-factor copula and tail dependence.
    #[default]
    FactorLevel,
    /// Filter the unit-direction portfolio loss series $\ell_t(\hat{\Delta}) = -\sum_i \hat{\Delta}_i r_{t, i}$
    /// ($\hat{\Delta} = \Delta / \|\Delta\|_2$) with a single scalar conditional volatility $\sigma_t(\hat{\Delta})$
    /// and scale filtered losses back by $\|\Delta\|_2$.
    PortfolioLevel,
}

/// Tail risk measure used to compute CCP initial margin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MarginMeasure {
    /// Value-at-Risk at confidence level $\alpha$.
    Var,
    /// Coherent Expected Shortfall (Conditional VaR) at confidence level $\alpha$.
    #[default]
    ExpectedShortfall,
}

/// Quantile and tail-expectation estimator family.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum QuantileMethod {
    /// Linear-interpolated empirical order statistic (Type 7) for VaR and exact
    /// Acerbi–Tasche empirical tail average for Expected Shortfall.
    Empirical,
    /// Harrell–Davis (1982) smooth regularized-incomplete-beta L-estimator for VaR
    /// and composite Gauss–Legendre integrated spectral L-estimator for ES.
    #[default]
    HarrellDavis,
}

/// Dynamic buffer exhaustion and rebuilding parameters for [`ApcTool::MarginBuffer`]
/// along rolling [`FhsCcpMarginModel::margin_path`] trajectories.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarginBufferDynamics {
    /// Relative rise of raw margin above its trailing smoothed baseline that triggers
    /// buffer exhaustion (`>= 0.0`, default `0.03`).
    pub exhaustion_trigger: f64,
    /// Fraction of `buffer_fraction` rebuilt per calm day when not exhausting
    /// (`in (0, 1]`, default `0.05` -> ~20 calm days to rebuild full buffer).
    pub rebuild_rate: f64,
    /// Exponential decay factor in `(0, 1)` for the trailing raw-margin baseline
    /// (`default 0.96`).
    pub baseline_ema_decay: f64,
}

impl Default for MarginBufferDynamics {
    fn default() -> Self {
        Self {
            exhaustion_trigger: 0.03,
            rebuild_rate: 0.05,
            baseline_ema_decay: 0.96,
        }
    }
}

/// EMIR RTS 153/2013 Article 28 Anti-Procyclicality (APC) overlay tool.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ApcTool<T: Real = f64> {
    /// No APC overlay ($\mathrm{IM}_{\mathrm{APC}} = \mathrm{IM}_{\mathrm{FHS}}$).
    #[default]
    None,
    /// EMIR Art. 28(1)(a): margin buffer fraction $b \ge 0$ (typically $\ge 0.25$),
    /// applying $(1 + b)\,\mathrm{IM}_{\mathrm{FHS}}$ in calm periods and allowing
    /// dynamic exhaustion and rebuilding across rolling margin paths.
    MarginBuffer { buffer_fraction: T },
    /// EMIR Art. 28(1)(b): convex measure blend assigning weight $w_s \in [0, 1]$
    /// (typically $\ge 0.25$) to unfiltered historical stressed observations:
    /// $\mathrm{IM}_{\mathrm{APC}} = (1 - w_s)\,\mathrm{IM}_{\mathrm{live}} + w_s\,\mathrm{IM}_{\mathrm{stressed}}$.
    StressedWeight {
        stressed_weight: T,
        stressed_returns: Vec<Vec<f64>>,
    },
    /// EMIR Art. 28(1)(c): unfiltered long-horizon (e.g. 10-year) historical lookback
    /// floor $\mathrm{IM}_{\mathrm{APC}} = \max(\mathrm{IM}_{\mathrm{FHS}}, \mathrm{IM}_{\mathrm{10Y}})$
    /// when `floor_smoothing_eps == 0.0`, or homogeneous $C^\infty$ smooth-max
    /// $h_\varepsilon(\mathrm{IM}_{\mathrm{FHS}}, \mathrm{IM}_{\mathrm{10Y}})$ when
    /// `floor_smoothing_eps` $\in (0, 1)$.
    LookbackFloor {
        lookback_returns: Vec<Vec<f64>>,
        floor_smoothing_eps: f64,
    },
}

impl<T: Real> ApcTool<T> {
    /// Constructs an EMIR Art. 28(1)(a) margin buffer tool.
    pub fn margin_buffer(buffer_fraction: T) -> Self {
        Self::MarginBuffer { buffer_fraction }
    }

    /// Constructs an EMIR Art. 28(1)(b) stressed-weight tool.
    pub fn stressed_weight(stressed_weight: T, stressed_returns: Vec<Vec<f64>>) -> Self {
        Self::StressedWeight {
            stressed_weight,
            stressed_returns,
        }
    }

    /// Constructs an exact piecewise EMIR Art. 28(1)(c) lookback floor (`floor_smoothing_eps = 0.0`).
    pub fn lookback_floor(lookback_returns: Vec<Vec<f64>>) -> Self {
        Self::LookbackFloor {
            lookback_returns,
            floor_smoothing_eps: 0.0,
        }
    }

    /// Constructs a smooth homogeneous EMIR Art. 28(1)(c) lookback floor for `Dual2` curvature.
    pub fn lookback_floor_smooth(
        lookback_returns: Vec<Vec<f64>>,
        floor_smoothing_eps: f64,
    ) -> Self {
        Self::LookbackFloor {
            lookback_returns,
            floor_smoothing_eps,
        }
    }
}

/// Complete configuration for [`FhsCcpMarginModel`].
#[derive(Clone, Debug, PartialEq)]
pub struct FhsCcpMarginConfig<T: Real = f64> {
    /// Conditional variance filter (EWMA, GARCH(1,1), or unfiltered).
    pub filter: VolFilterSpec<T>,
    /// Initial variance convention used when `filter` is [`VolFilterSpec::Garch11`].
    pub garch_init_mode: GarchInitMode,
    /// Factor-level vs portfolio-level FHS volatility scaling convention.
    pub scaling_mode: FhsScalingMode,
    /// Tail risk measure (`Var` or `ExpectedShortfall`).
    pub measure: MarginMeasure,
    /// Quantile / ES L-estimator family (`Empirical` or `HarrellDavis`).
    pub quantile_method: QuantileMethod,
    /// Confidence level $\alpha \in (0, 1)$ (typically `0.99`, `0.995`, or `0.997`).
    pub confidence: f64,
    /// Margin Period of Risk in trading days (`> 0.0`, scaled by $\sqrt{\mathrm{mpor\_days}}$).
    pub mpor_days: f64,
    /// Optional forecast volatility floor $\sigma_{\mathrm{floor}} \ge 0$ applied to $\sigma_T$.
    pub vol_floor: Option<T>,
    /// Relative smooth-max parameter in `[0, 1)` for `vol_floor`; `0.0` gives exact `max`.
    pub vol_floor_smoothing_eps: f64,
    /// EMIR RTS 153/2013 Article 28 anti-procyclicality tool.
    pub apc_tool: ApcTool<T>,
    /// Dynamic exhaustion/rebuilding rule used by [`ApcTool::MarginBuffer`] in `margin_path`.
    pub buffer_dynamics: MarginBufferDynamics,
}

impl<T: Real> Default for FhsCcpMarginConfig<T> {
    fn default() -> Self {
        Self {
            filter: VolFilterSpec::default(),
            garch_init_mode: GarchInitMode::default(),
            scaling_mode: FhsScalingMode::default(),
            measure: MarginMeasure::default(),
            quantile_method: QuantileMethod::default(),
            confidence: DEFAULT_FHS_CONFIDENCE,
            mpor_days: DEFAULT_CCP_MPOR_DAYS,
            vol_floor: None,
            vol_floor_smoothing_eps: 0.0,
            apc_tool: ApcTool::None,
            buffer_dynamics: MarginBufferDynamics::default(),
        }
    }
}

impl<T: Real> FhsCcpMarginConfig<T> {
    /// Sets the conditional variance filter.
    pub fn with_filter(mut self, filter: VolFilterSpec<T>) -> Self {
        self.filter = filter;
        self
    }

    /// Sets the GARCH(1,1) initialization mode.
    pub fn with_garch_init_mode(mut self, garch_init_mode: GarchInitMode) -> Self {
        self.garch_init_mode = garch_init_mode;
        self
    }

    /// Sets the volatility scaling mode (`FactorLevel` or `PortfolioLevel`).
    pub fn with_scaling_mode(mut self, scaling_mode: FhsScalingMode) -> Self {
        self.scaling_mode = scaling_mode;
        self
    }

    /// Sets the margin risk measure (`Var` or `ExpectedShortfall`).
    pub fn with_measure(mut self, measure: MarginMeasure) -> Self {
        self.measure = measure;
        self
    }

    /// Sets the quantile/ES estimator (`Empirical` or `HarrellDavis`).
    pub fn with_quantile_method(mut self, quantile_method: QuantileMethod) -> Self {
        self.quantile_method = quantile_method;
        self
    }

    /// Sets the confidence level $\alpha \in (0, 1)$.
    pub fn with_confidence(mut self, confidence: f64) -> Self {
        self.confidence = confidence;
        self
    }

    /// Sets the Margin Period of Risk horizon in trading days (`> 0.0`).
    pub fn with_mpor_days(mut self, mpor_days: f64) -> Self {
        self.mpor_days = mpor_days;
        self
    }

    /// Sets an optional non-negative volatility floor.
    pub fn with_vol_floor(mut self, vol_floor: Option<T>) -> Self {
        self.vol_floor = vol_floor;
        self
    }

    /// Sets the relative smooth-max parameter in `[0, 1)` for `vol_floor`.
    pub fn with_vol_floor_smoothing_eps(mut self, vol_floor_smoothing_eps: f64) -> Self {
        self.vol_floor_smoothing_eps = vol_floor_smoothing_eps;
        self
    }

    /// Sets the EMIR Art. 28 anti-procyclicality overlay tool.
    pub fn with_apc_tool(mut self, apc_tool: ApcTool<T>) -> Self {
        self.apc_tool = apc_tool;
        self
    }

    /// Sets the dynamic buffer exhaustion and rebuilding parameters.
    pub fn with_buffer_dynamics(mut self, buffer_dynamics: MarginBufferDynamics) -> Self {
        self.buffer_dynamics = buffer_dynamics;
        self
    }
}

/// Output of filtering a single 1D return or loss time series.
#[derive(Clone, Debug, PartialEq)]
pub struct FilteredSeries<T: Real = f64> {
    /// Volatility-rescaled series $\tilde{x}_t = x_t \cdot (\sigma_{\mathrm{eff}, T} / \sigma_t)$.
    pub scaled_series: Vec<T>,
    /// Standardized residuals $z_t = x_t / \sigma_t$.
    pub standardized_residuals: Vec<T>,
    /// Historical filtered volatilities $\sigma_t$ for $t = 0, \dots, N-1$.
    pub historical_vols: Vec<T>,
    /// One-step-ahead effective forecast volatility $\sigma_{\mathrm{eff}, T} = \max(\sigma_T, \sigma_{\mathrm{floor}})$
    /// conditioned on all $N$ observations.
    pub forecast_vol: T,
}

/// Output of filtering all risk factors independently in factor-level FHS mode.
#[derive(Clone, Debug, PartialEq)]
pub struct FactorVolFilterResult<T: Real = f64> {
    /// Volatility-rescaled factor return matrix $\tilde{R} \in T^{N \times d}$.
    pub scaled_returns: Vec<Vec<T>>,
    /// Standardized residual matrix $Z \in T^{N \times d}$ ($z_{t, i} = r_{t, i} / \sigma_{t, i}$).
    pub standardized_residuals: Vec<Vec<T>>,
    /// Per-factor historical filtered volatilities (`[factor][date]`).
    pub historical_vols: Vec<Vec<T>>,
    /// Per-factor one-step-ahead effective forecast volatilities $\sigma_{\mathrm{eff}, T, i}$.
    pub forecast_vols: Vec<T>,
}

/// Single-date FHS CCP initial margin report with Euler allocation and diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct FhsMarginReport<T: Real = f64> {
    /// Raw pre-APC FHS initial margin $\mathrm{IM}_{\mathrm{FHS}}$.
    pub raw_initial_margin: T,
    /// Post-APC initial margin $\mathrm{IM}_{\mathrm{APC}}$ (equals `raw_initial_margin` when `ApcTool::None`).
    pub apc_initial_margin: T,
    /// Incremental APC add-on $\mathrm{IM}_{\mathrm{APC}} - \mathrm{IM}_{\mathrm{FHS}}$.
    pub apc_addon: T,
    /// Auxiliary stressed margin (`StressedWeight`) or lookback floor margin (`LookbackFloor`), if any.
    pub stressed_or_floor_margin: Option<T>,
    /// Marginal initial margin sensitivity $\partial \mathrm{IM}_{\mathrm{APC}} / \partial \Delta_i$ per risk factor.
    pub marginal_im: Vec<T>,
    /// Exact Euler component allocations $\mathrm{IM}_i = \Delta_i \frac{\partial \mathrm{IM}_{\mathrm{APC}}}{\partial \Delta_i}$.
    pub euler_allocations: Vec<T>,
    /// Raw pre-APC Euler component allocations summing to `raw_initial_margin` (for degree-1 homogeneous specs).
    pub raw_euler_allocations: Vec<T>,
    /// Effective forecast volatilities (`n_factors` entries in `FactorLevel`, `1` entry in `PortfolioLevel`).
    pub forecast_volatilities: Vec<T>,
    /// Final scenario L-estimator weights $w_t$ (in original chronological order, summing to `1.0`).
    pub scenario_weights: Vec<f64>,
    /// Applied horizon scaling factor $\sqrt{\mathrm{mpor\_days}}$.
    pub mpor_scale: f64,
}

/// Procyclicality and backtesting summary metrics for a rolling margin time series.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProcyclicalityMetrics {
    /// Ratio $\max_t \mathrm{IM}_t / \min_t \mathrm{IM}_t$ (`1.0` if identically zero, `inf` if min $\le 0 <$ max).
    pub peak_to_trough_ratio: f64,
    /// Minimum margin over the rolling path.
    pub min_margin: f64,
    /// Maximum margin over the rolling path.
    pub max_margin: f64,
    /// Mean margin over the rolling path (cost-of-margin measure).
    pub average_margin: f64,
    /// Maximum 1-day relative margin increase $\max_t (\mathrm{IM}_{t+1} - \mathrm{IM}_t)/\mathrm{IM}_t$.
    pub max_1d_relative_increase: Option<f64>,
    /// Maximum 5-day relative margin increase $\max_t (\mathrm{IM}_{t+5} - \mathrm{IM}_t)/\mathrm{IM}_t$.
    pub max_5d_relative_increase: Option<f64>,
    /// Maximum 20-day relative margin increase $\max_t (\mathrm{IM}_{t+20} - \mathrm{IM}_t)/\mathrm{IM}_t$.
    pub max_20d_relative_increase: Option<f64>,
    /// Fraction of forward MPOR realized portfolio losses exceeding posted margin.
    pub margin_breach_rate: f64,
    /// Number of realized MPOR loss breaches.
    pub breach_count: usize,
    /// Number of rolling dates with a complete forward MPOR realization window.
    pub backtest_observations: usize,
}

/// Rolling-window margin path report with APC dynamics and procyclicality metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct FhsMarginPathReport<T: Real = f64> {
    /// Ending historical observation index $t = k + \mathrm{window} - 1$ for each rolling date.
    pub date_indices: Vec<usize>,
    /// Raw pre-APC FHS margin trajectory across rolling dates.
    pub raw_margins: Vec<T>,
    /// Post-APC margin trajectory across rolling dates.
    pub apc_margins: Vec<T>,
    /// Active buffer fraction $B_t$ per date (non-zero for [`ApcTool::MarginBuffer`], zero otherwise).
    pub effective_buffer_fractions: Vec<T>,
    /// Realized forward MPOR-day cumulative portfolio losses aligned with the leading dates of the path.
    pub realized_mpor_losses: Vec<T>,
    /// Procyclicality and backtest metrics evaluated on `apc_margins`.
    pub procyclicality: ProcyclicalityMetrics,
    /// Procyclicality and backtest metrics evaluated on `raw_margins` for direct comparison.
    pub raw_procyclicality: ProcyclicalityMetrics,
}

impl<T: Real> FhsMarginPathReport<T> {
    /// Computes the maximum `n`-day relative increase on the post-APC margin series.
    pub fn max_n_day_relative_increase(&self, n: usize) -> Option<f64> {
        let primal: Vec<f64> = self.apc_margins.iter().map(|x| x.val()).collect();
        max_n_day_relative_increase(&primal, n)
    }

    /// Computes the maximum `n`-day relative increase on the raw pre-APC margin series.
    pub fn raw_max_n_day_relative_increase(&self, n: usize) -> Option<f64> {
        let primal: Vec<f64> = self.raw_margins.iter().map(|x| x.val()).collect();
        max_n_day_relative_increase(&primal, n)
    }
}

/// Filtered Historical Simulation CCP Initial Margin engine.
#[derive(Clone, Debug, PartialEq)]
pub struct FhsCcpMarginModel<T: Real = f64> {
    config: FhsCcpMarginConfig<T>,
    returns: Vec<Vec<f64>>,
    n_factors: usize,
}

// ---------------------------------------------------------------------------
// Homogeneous Smooth-Max Primitives
// ---------------------------------------------------------------------------

/// Evaluates the degree-1 positively homogeneous smooth maximum of `(a, b)`:
///
/// $$h_\varepsilon(a, b) = \frac{1}{2}\!\left(a + b + \sqrt{(a - b)^2 + 4\varepsilon^2 a_+ b_+}\right)$$
///
/// where $a_+ = \max(a, 0)$ and $b_+ = \max(b, 0)$, for relative smoothing parameter
/// `eps` $\in [0, 1)$, reducing to exact piecewise `max(a, b)` (with canonical symmetric
/// tie subgradient `(0.5, 0.5)` at `a == b`) when `eps == 0.0` or when $a \le 0$ or $b \le 0$.
///
/// For all $a, b \in \mathbb{R}$ and $\varepsilon \in (0, 1)$:
/// - $h_\varepsilon(c a, c b) = c\, h_\varepsilon(a, b)$ for all $c > 0$ (exact Euler additivity),
/// - $h_\varepsilon(a, b) \ge \max(a, b)$ everywhere, with $h_\varepsilon(a, b) = b$ whenever $a \le 0 < b$,
/// - $h_\varepsilon(a, a) = (1 + \varepsilon)a$ for $a > 0$,
/// - globally convex, monotone ($\partial_a h_\varepsilon, \partial_b h_\varepsilon \in [0, 1]$),
///   and $C^\infty$ on $(0, \infty)^2$.
pub fn smooth_homogeneous_max<T: Real>(a: T, b: T, eps: f64) -> Result<T, FhsMarginError> {
    TapeScope::rollback_on_err(|| {
        if !a.all_lanes_finite() || !b.all_lanes_finite() {
            return Err(FhsMarginError::NonFiniteValue {
                context: "smooth_homogeneous_max operands".into(),
            });
        }
        if !eps.is_finite() || !(0.0..1.0).contains(&eps) {
            return Err(FhsMarginError::InvalidApcSpec {
                reason: format!("smoothing eps must be finite and in [0, 1), got {eps}"),
            });
        }
        let val = smooth_max_with_partials(a, b, eps).0;
        ensure_finite(val, "smooth_homogeneous_max")?;
        Ok(val)
    })
}

#[inline]
fn ensure_finite<T: Real>(x: T, context: &str) -> Result<(), FhsMarginError> {
    if !x.all_lanes_finite() {
        return Err(FhsMarginError::NumericalFailure {
            context: format!("non-finite output in {context}"),
        });
    }
    Ok(())
}

#[inline]
fn ensure_slice_finite<T: Real>(xs: &[T], context: &str) -> Result<(), FhsMarginError> {
    for (i, x) in xs.iter().enumerate() {
        if !x.all_lanes_finite() {
            return Err(FhsMarginError::NumericalFailure {
                context: format!("non-finite output in {context}[{i}]"),
            });
        }
    }
    Ok(())
}

/// Computes `(h_eps(a, b), dh/da, dh/db)` in scale-safe `<T: Real>` arithmetic.
#[inline]
fn smooth_max_with_partials<T: Real>(a: T, b: T, eps: f64) -> (T, T, T) {
    let av = a.val();
    let bv = b.val();
    if eps == 0.0 || av <= 0.0 || bv <= 0.0 {
        return if av > bv {
            (a, T::one(), T::zero())
        } else if bv > av {
            (b, T::zero(), T::one())
        } else {
            let half = T::from_f64(0.5);
            let midpoint = if av.abs() > f64::MAX * 0.5 {
                a * 0.5 + b * 0.5
            } else {
                (a + b) * 0.5
            };
            (midpoint, half, half)
        };
    }

    let scale = av.max(bv);
    let ua = a / scale;
    let ub = b / scale;
    let diff = ua - ub;
    let sum = ua + ub;
    let e2 = eps * eps;
    let one_minus_e2 = 1.0 - e2;
    if av == bv {
        // The root and both partials need only their quadratic terms at an exact tie.
        // This avoids squaring tiny eps and differentiating its reciprocal.
        let base = sum * eps;
        let correction = (diff * diff * (0.5 * one_minus_e2)) / base;
        let r = base + correction;
        let slope = (diff * one_minus_e2) / base;
        let common = T::from_f64(1.0 + eps) - correction / sum;
        return (
            (sum + r) * 0.5 * scale,
            (common + slope) * 0.5,
            (common - slope) * 0.5,
        );
    }
    // On (0, inf)^2, (1 - eps^2)(a - b)^2 + eps^2(a + b)^2 == (a - b)^2 + 4 eps^2 a b > 0.
    let q = diff * diff * one_minus_e2 + sum * sum * e2;
    let r = q.sqrt();
    let val = (sum + r) * 0.5 * scale;
    let inv_r = T::one() / r;
    let da = (T::one() + (diff * one_minus_e2 + sum * e2) * inv_r) * 0.5;
    let db = (T::one() + (sum * e2 - diff * one_minus_e2) * inv_r) * 0.5;
    (val, da, db)
}

// ---------------------------------------------------------------------------
// Quantile & Expected Shortfall L-Estimator Weights
// ---------------------------------------------------------------------------

fn weight_buffer(n: usize, confidence: f64) -> Result<Vec<f64>, FhsMarginError> {
    if n < 2 {
        return Err(FhsMarginError::InsufficientObservations {
            got: n,
            min_required: 2,
        });
    }
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(FhsMarginError::InvalidConfidence { confidence });
    }
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(n)
        .map_err(|_| FhsMarginError::NumericalFailure {
            context: format!("cannot allocate {n} order-statistic weights"),
        })?;
    weights.resize(n, 0.0);
    Ok(weights)
}

/// Computes order-statistic weights (ascending order $L_{(1)} \le \dots \le L_{(n)}$)
/// for Type-7 linear-interpolated empirical VaR at confidence level `confidence`.
pub fn empirical_var_weights(n: usize, confidence: f64) -> Result<Vec<f64>, FhsMarginError> {
    let mut w = weight_buffer(n, confidence)?;
    let p = confidence * ((n - 1) as f64);
    let k0 = (p.floor() as usize).min(n - 2);
    let k1 = k0 + 1;
    let gamma = (p - (k0 as f64)).clamp(0.0, 1.0);
    w[k0] = 1.0 - gamma;
    w[k1] = gamma;
    Ok(w)
}

/// Computes exact Acerbi–Tasche (2002) empirical Expected Shortfall weights on
/// ascending order statistics $L_{(1)} \le \dots \le L_{(n)}$:
///
/// $$\mathrm{ES}_\alpha = \frac{1}{1-\alpha}\int_\alpha^1 F_n^{-1}(u)\,du = \sum_{k=0}^{n-1} w_k L_{(k+1)}.$$
///
/// The resulting weights are non-negative, non-decreasing ($0 \le w_0 \le \dots \le w_{n-1}$),
/// sum to `1.0`, satisfy $\mathrm{ES}_\alpha \ge \mathrm{VaR}_\alpha^{\text{Type-7}}$ for all
/// $n \ge 2$ and $\alpha \in (0, 1)$, and define a coherent (subadditive) risk measure.
pub fn empirical_es_weights(n: usize, confidence: f64) -> Result<Vec<f64>, FhsMarginError> {
    let mut w = weight_buffer(n, confidence)?;
    let nf = n as f64;
    let tail_mass = nf * (1.0 - confidence);
    let na = nf * confidence;
    let m = (na.floor() as usize).min(n - 1);
    let frac = ((m as f64) + 1.0 - na).clamp(0.0, 1.0);
    let inv_tail = 1.0 / tail_mass;

    w[m] = frac * inv_tail;
    for wk in &mut w[(m + 1)..n] {
        *wk = inv_tail;
    }
    let sum: f64 = w.iter().sum();
    if sum > 0.0 {
        for wk in &mut w {
            *wk /= sum;
        }
    }
    Ok(w)
}

/// Evaluates regularized incomplete beta $I_x(a, b)$ using `ql_math::try_incomplete_beta_f64`,
/// short-circuiting far-tail underflow (`log_bt < -745.0`) to exact `0.0` or `1.0` without
/// invoking the continued fraction.
#[inline]
fn reg_inc_beta_fast(a: f64, b: f64, x: f64, log_beta_norm: f64) -> Result<f64, FhsMarginError> {
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x >= 1.0 {
        return Ok(1.0);
    }
    let log_bt = log_beta_norm + a * x.ln() + b * (-x).ln_1p();
    if log_bt < -745.0 {
        return Ok(if x < (a + 1.0) / (a + b + 2.0) {
            0.0
        } else {
            1.0
        });
    }
    try_incomplete_beta_f64(a, b, x).map_err(|e| FhsMarginError::NumericalFailure {
        context: format!("incomplete beta I_{x:.6}({a:.4}, {b:.4}): {e}"),
    })
}

/// Accumulates `scale * W_k(u)` into `out[0..n]` where $W_k(u)$ are exact Harrell–Davis
/// weights at quantile level `u` with upper-tail complement `q = 1 - u`, expanding outward
/// from $k_0 = \lfloor n u \rfloor$ and using $I_{1-x}(b, a)$ for full 53-bit precision near `1.0`.
fn accumulate_harrell_davis_weights(
    n: usize,
    u: f64,
    q: f64,
    scale: f64,
    out: &mut [f64],
) -> Result<(), FhsMarginError> {
    debug_assert_eq!(out.len(), n);
    let nf = n as f64;
    let np1 = (n + 1) as f64;
    let a = np1 * u;
    let b = np1 * q;
    let log_beta_norm = lgamma_f64(a + b) - lgamma_f64(a) - lgamma_f64(b);

    let k0 = ((nf * u).floor() as usize).min(n - 1);
    let c_right = if k0 > 0 {
        reg_inc_beta_fast(a, b, (k0 as f64) / nf, log_beta_norm)?
    } else {
        0.0
    };
    let s_left = if k0 + 1 < n {
        reg_inc_beta_fast(b, a, ((n - 1 - k0) as f64) / nf, log_beta_norm)?
    } else {
        0.0
    };
    out[k0] += scale * (1.0 - c_right - s_left).max(0.0);

    let mut cur_c = c_right;
    for k in (0..k0).rev() {
        if cur_c == 0.0 {
            break;
        }
        let prev_c = if k > 0 {
            reg_inc_beta_fast(a, b, (k as f64) / nf, log_beta_norm)?
        } else {
            0.0
        };
        out[k] += scale * (cur_c - prev_c).max(0.0);
        cur_c = prev_c;
    }

    let mut cur_s = s_left;
    for (k, slot) in out.iter_mut().enumerate().skip(k0 + 1) {
        if cur_s == 0.0 {
            break;
        }
        let next_s = if k + 1 < n {
            reg_inc_beta_fast(b, a, ((n - 1 - k) as f64) / nf, log_beta_norm)?
        } else {
            0.0
        };
        *slot += scale * (cur_s - next_s).max(0.0);
        cur_s = next_s;
    }
    Ok(())
}

/// Computes exact Harrell–Davis (1982, Biometrika) quantile L-estimator weights
/// $W_k = I_{k/n}((n+1)\alpha, (n+1)(1-\alpha)) - I_{(k-1)/n}((n+1)\alpha, (n+1)(1-\alpha))$
/// on ascending order statistics $L_{(1)} \le \dots \le L_{(n)}$.
pub fn harrell_davis_var_weights(n: usize, confidence: f64) -> Result<Vec<f64>, FhsMarginError> {
    let mut w = weight_buffer(n, confidence)?;
    accumulate_harrell_davis_weights(n, confidence, 1.0 - confidence, 1.0, &mut w)?;
    let sum: f64 = w.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(FhsMarginError::NumericalFailure {
            context: format!("Harrell-Davis VaR weights sum non-positive ({sum})"),
        });
    }
    for wk in &mut w {
        *wk /= sum;
    }
    Ok(w)
}

/// Projects `w` onto the non-decreasing cone $0 \le w_0 \le \dots \le w_{n-1}$ via
/// Pool Adjacent Violators (PAVA), preserving $\sum_k w_k$ identically while eliminating
/// floating-point jitter on flat spectral plateaus so subadditivity holds bit-for-bit.
fn pava_non_decreasing(w: &mut [f64]) {
    let n = w.len();
    if n <= 1 {
        return;
    }
    // Each block stores (start_idx, count, block_sum).
    let mut blocks: Vec<(usize, usize, f64)> = Vec::with_capacity(n);
    for (i, &val) in w.iter().enumerate() {
        blocks.push((i, 1, val.max(0.0)));
        while blocks.len() >= 2 {
            let len = blocks.len();
            let (_, c1, s1) = blocks[len - 2];
            let (_, c2, s2) = blocks[len - 1];
            // Compare means s1/c1 > s2/c2 using cross-multiplication to avoid division jitter.
            if s1 * (c2 as f64) > s2 * (c1 as f64) {
                blocks.pop();
                let prev = blocks.last_mut().unwrap();
                prev.1 += c2;
                prev.2 += s2;
            } else {
                break;
            }
        }
    }
    for (start, count, sum) in blocks {
        let mean = sum / (count as f64);
        for slot in &mut w[start..(start + count)] {
            *slot = mean;
        }
    }
}

/// Computes smooth coherent Harrell–Davis Expected Shortfall weights on ascending order
/// statistics $L_{(1)} \le \dots \le L_{(n)}$:
///
/// $$\widetilde{W}_k(\alpha) = \frac{1}{1-\alpha}\int_\alpha^1 W_k(u)\,du,$$
///
/// integrated via adaptive composite Gauss–Legendre quadrature (`ql_math::quadrature::gauss_legendre(24)`)
/// with boundary-layer grading near $u = 1$, followed by isotonic PAVA projection and normalization.
///
/// Guaranteed properties for all $n \ge 2$ and $\alpha \in (0, 1)$:
/// - $0 \le \widetilde{W}_0 \le \widetilde{W}_1 \le \dots \le \widetilde{W}_{n-1}$ (strict coherence / subadditivity),
/// - $\sum_{k=0}^{n-1} \widetilde{W}_k = 1.0$,
/// - $\mathrm{ES}_{\mathrm{HD}}(\alpha) \ge \mathrm{VaR}_{\mathrm{HD}}(\alpha)$ for all loss vectors.
pub fn harrell_davis_es_weights(n: usize, confidence: f64) -> Result<Vec<f64>, FhsMarginError> {
    let mut w = weight_buffer(n, confidence)?;
    let d = 1.0 - confidence;
    let nf = n as f64;
    // Integrate in the upper-tail complement q = 1 - u in [0, 1 - confidence] so
    // confidence values down to 1.0_f64.next_down() retain full 53-bit node resolution.
    let n_bulk = ((d * nf.sqrt() / 1.5).ceil() as usize).clamp(4, 64);
    let boundary_width = (0.05 * d).min(5.0 / nf);

    let mut q_edges = Vec::with_capacity(n_bulk + 5);
    q_edges.push(0.0);
    q_edges.push(0.005 * boundary_width);
    q_edges.push(0.05 * boundary_width);
    q_edges.push(0.25 * boundary_width);
    q_edges.push(boundary_width);
    for i in 1..=n_bulk {
        q_edges.push(boundary_width + (d - boundary_width) * ((i as f64) / (n_bulk as f64)));
    }

    let rule = gauss_legendre(24);
    let gl_x = rule.nodes();
    let gl_w = rule.weights();

    let inv_d = 1.0 / d;
    for pair in q_edges.windows(2) {
        let q_lo = pair[0];
        let q_hi = pair[1];
        if q_hi <= q_lo {
            continue;
        }
        let mid_q = 0.5 * (q_lo + q_hi);
        let half_q = 0.5 * (q_hi - q_lo);
        for (&gx, &gw) in gl_x.iter().zip(gl_w.iter()) {
            let q = mid_q + half_q * gx;
            if q <= 0.0 || q >= 1.0 {
                continue;
            }
            let u = 1.0 - q;
            accumulate_harrell_davis_weights(n, u, q, half_q * gw * inv_d, &mut w)?;
        }
    }

    pava_non_decreasing(&mut w);
    let sum: f64 = w.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(FhsMarginError::NumericalFailure {
            context: format!("Harrell-Davis ES weights sum non-positive ({sum})"),
        });
    }
    for wk in &mut w {
        *wk /= sum;
    }
    Ok(w)
}

fn compute_order_weights(
    n: usize,
    confidence: f64,
    measure: MarginMeasure,
    method: QuantileMethod,
) -> Result<Vec<f64>, FhsMarginError> {
    match (measure, method) {
        (MarginMeasure::Var, QuantileMethod::Empirical) => empirical_var_weights(n, confidence),
        (MarginMeasure::ExpectedShortfall, QuantileMethod::Empirical) => {
            empirical_es_weights(n, confidence)
        }
        (MarginMeasure::Var, QuantileMethod::HarrellDavis) => {
            harrell_davis_var_weights(n, confidence)
        }
        (MarginMeasure::ExpectedShortfall, QuantileMethod::HarrellDavis) => {
            harrell_davis_es_weights(n, confidence)
        }
    }
}

/// Chronological weighted average of the scenarios carrying nonzero mass.
fn scenario_average<T: Real>(weights: &[f64], sample: impl Fn(usize) -> T) -> T {
    let active = weights
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, w)| w != 0.0);
    let (lo, hi) = active
        .clone()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), (i, _)| {
            let x = sample(i).val();
            (lo.min(x), hi.max(x))
        });
    if lo == hi {
        // Centering pins an exact tie to its primal while retaining all AD lanes.
        return active.fold(T::from_f64(lo), |sum, (i, w)| sum + (sample(i) - lo) * w);
    }
    let scale = lo.abs().max(hi.abs());
    if scale > f64::MAX * 0.5 {
        // Rounded weights can sum slightly above one. Normalize before rescaling.
        let mut sum = T::zero();
        let mut mass = 0.0;
        for (i, w) in active {
            sum += (sample(i) / scale) * w;
            mass += w;
        }
        return sum / mass * scale;
    }
    active.fold(T::zero(), |sum, (i, w)| sum + sample(i) * w)
}

/// Evaluates the L-estimator $\sum_{t=0}^{n-1} w_t L_t$ in `<T: Real>` by sorting
/// primal losses ascending and averaging `order_weights` symmetrically across exact
/// primal tie groups so permutation symmetry holds for all AD derivative lanes.
fn evaluate_l_estimator_with_tie_symmetry<T: Real>(
    losses: &[T],
    order_weights: &[f64],
) -> Result<(T, Vec<f64>), FhsMarginError> {
    let n = losses.len();
    debug_assert_eq!(n, order_weights.len());
    for (t, loss) in losses.iter().enumerate() {
        if !loss.all_lanes_finite() {
            return Err(FhsMarginError::NumericalFailure {
                context: format!("non-finite filtered loss at observation {t}"),
            });
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        losses[a]
            .val()
            .total_cmp(&losses[b].val())
            .then_with(|| a.cmp(&b))
    });

    let mut scenario_weights = vec![0.0_f64; n];
    let mut start = 0;
    while start < n {
        let v = losses[order[start]].val();
        let mut end = start + 1;
        while end < n && losses[order[end]].val() == v {
            end += 1;
        }
        let group_len = (end - start) as f64;
        let avg_w = order_weights[start..end].iter().sum::<f64>() / group_len;
        for &orig_idx in &order[start..end] {
            scenario_weights[orig_idx] = avg_w;
        }
        start = end;
    }

    let value = scenario_average(&scenario_weights, |i| losses[i]);
    ensure_finite(value, "L-estimator value")?;
    Ok((value, scenario_weights))
}

// ---------------------------------------------------------------------------
// Scale-Safe Variance Filtering & Exact Reverse-Mode Sensitivity Sweep
// ---------------------------------------------------------------------------

/// Internal representation retaining scaled recursion intermediates for exact $O(N)$
/// reverse-mode marginal IM differentiation in `PortfolioLevel` mode.
struct DetailedFilteredSeries<T: Real> {
    pub scaled_series: Vec<T>,
    pub standardized_residuals: Vec<T>,
    pub historical_vols: Vec<T>,
    pub forecast_vol: T,
    /// Return-scale normalized series $u_t = x_t / r_{\text{scale}}$ (empty for `Unfiltered` / all-zero).
    pub u_series: Vec<T>,
    /// Return normalization scale $r_{\text{scale}} = \max_t |x_t|$.
    pub r_scale: f64,
    /// Variance recursion std-dev scale $S_v$ ($\hat{\sigma}_k = \sigma_k / S_v$).
    pub var_scale: f64,
    /// Normalized raw volatilities $\hat{\sigma}_k = \sigma_k / S_v$ for $k = 0 \dots N$ (empty if unfiltered).
    pub sigma_hat: Vec<T>,
    /// Derivative $\partial \sigma_{\mathrm{eff}, T} / \partial \sigma_T$ through the forecast `vol_floor`.
    pub forecast_floor_partial: T,
    /// Scaling ratios $s_t = \sigma_{\mathrm{eff}, T} / \sigma_t$ ($t = 0 \dots N-1$).
    pub ratios: Vec<T>,
    /// Effective initialization window $m$ if $v_0 = \frac{1}{m}\sum_{j=0}^{m-1} x_j^2$, else `None`.
    pub sample_init_window: Option<usize>,
    /// Scaled recursion coefficient $\hat{\alpha} = \alpha_{\mathrm{rec}} (r_{\text{scale}} / S_v)^2$.
    pub alpha_hat: T,
    /// Recursion coefficient $\beta_{\mathrm{rec}}$ multiplying $\hat{v}_{t-1}$.
    pub beta_rec: T,
}

fn validate_filter_spec<T: Real>(
    filter: &VolFilterSpec<T>,
    garch_init_mode: GarchInitMode,
    vol_floor: Option<T>,
    vol_floor_smoothing_eps: f64,
) -> Result<(), FhsMarginError> {
    match *filter {
        VolFilterSpec::Ewma {
            lambda,
            init_window,
        } => {
            if !lambda.all_lanes_finite() {
                return Err(FhsMarginError::NonFiniteValue {
                    context: "EWMA lambda".into(),
                });
            }
            let lv = lambda.val();
            if lv <= 0.0 || lv > 1.0 {
                return Err(FhsMarginError::InvalidFilterSpec {
                    reason: format!("EWMA lambda must lie in (0, 1], got {lv}"),
                });
            }
            if init_window == 0 {
                return Err(FhsMarginError::InvalidFilterSpec {
                    reason: "EWMA init_window must be >= 1".into(),
                });
            }
        }
        VolFilterSpec::Garch11 { omega, alpha, beta } => {
            if !omega.all_lanes_finite() || !alpha.all_lanes_finite() || !beta.all_lanes_finite() {
                return Err(FhsMarginError::NonFiniteValue {
                    context: "GARCH(1,1) parameters".into(),
                });
            }
            let ov = omega.val();
            let av = alpha.val();
            let bv = beta.val();
            if ov <= 0.0 {
                return Err(FhsMarginError::InvalidFilterSpec {
                    reason: format!("GARCH(1,1) omega must be > 0, got {ov}"),
                });
            }
            if av < 0.0 || bv < 0.0 || av + bv >= 1.0 {
                return Err(FhsMarginError::InvalidFilterSpec {
                    reason: format!(
                        "GARCH(1,1) requires alpha >= 0, beta >= 0, alpha + beta < 1; got alpha={av}, beta={bv}"
                    ),
                });
            }
            if let GarchInitMode::SampleVariance { init_window } = garch_init_mode
                && init_window == 0
            {
                return Err(FhsMarginError::InvalidFilterSpec {
                    reason: "GARCH(1,1) SampleVariance init_window must be >= 1".into(),
                });
            }
        }
        VolFilterSpec::Unfiltered => {}
    }

    if let Some(vf) = vol_floor {
        if !vf.all_lanes_finite() {
            return Err(FhsMarginError::NonFiniteValue {
                context: "vol_floor".into(),
            });
        }
        if vf.val() < 0.0 {
            return Err(FhsMarginError::InvalidFilterSpec {
                reason: format!("vol_floor must be >= 0, got {}", vf.val()),
            });
        }
    }
    if !vol_floor_smoothing_eps.is_finite() || !(0.0..1.0).contains(&vol_floor_smoothing_eps) {
        return Err(FhsMarginError::InvalidFilterSpec {
            reason: format!(
                "vol_floor_smoothing_eps must be finite and in [0, 1), got {vol_floor_smoothing_eps}"
            ),
        });
    }
    Ok(())
}

/// Filters a 1D return or loss series using the specified conditional variance model
/// with scale-safe normalization and optional volatility floor.
pub fn filter_variance_series<T: Real>(
    series: &[T],
    filter: &VolFilterSpec<T>,
    garch_init_mode: GarchInitMode,
    vol_floor: Option<T>,
    vol_floor_smoothing_eps: f64,
) -> Result<FilteredSeries<T>, FhsMarginError> {
    TapeScope::rollback_on_err(|| {
        if series.len() < 2 {
            return Err(FhsMarginError::InsufficientObservations {
                got: series.len(),
                min_required: 2,
            });
        }
        for (t, x) in series.iter().enumerate() {
            if !x.all_lanes_finite() {
                return Err(FhsMarginError::NonFiniteValue {
                    context: format!("series observation at index {t}"),
                });
            }
        }
        validate_filter_spec(filter, garch_init_mode, vol_floor, vol_floor_smoothing_eps)?;
        let detailed = filter_variance_series_detailed(
            series,
            filter,
            garch_init_mode,
            vol_floor,
            vol_floor_smoothing_eps,
            "series",
            true,
        )?;
        Ok(FilteredSeries {
            scaled_series: detailed.scaled_series,
            standardized_residuals: detailed.standardized_residuals,
            historical_vols: detailed.historical_vols,
            forecast_vol: detailed.forecast_vol,
        })
    })
}

fn filter_variance_series_detailed<T: Real>(
    series: &[T],
    filter: &VolFilterSpec<T>,
    garch_init_mode: GarchInitMode,
    vol_floor: Option<T>,
    vol_floor_smoothing_eps: f64,
    context_label: &str,
    compute_residuals: bool,
) -> Result<DetailedFilteredSeries<T>, FhsMarginError> {
    let n = series.len();
    debug_assert!(n >= 2);

    if matches!(filter, VolFilterSpec::Unfiltered) {
        return Ok(DetailedFilteredSeries {
            scaled_series: series.to_vec(),
            standardized_residuals: if compute_residuals {
                series.to_vec()
            } else {
                Vec::new()
            },
            historical_vols: vec![T::one(); n],
            forecast_vol: T::one(),
            u_series: Vec::new(),
            r_scale: 1.0,
            var_scale: 1.0,
            sigma_hat: Vec::new(),
            forecast_floor_partial: T::zero(),
            ratios: vec![T::one(); n],
            sample_init_window: None,
            alpha_hat: T::zero(),
            beta_rec: T::zero(),
        });
    }

    let r_scale = series.iter().fold(0.0_f64, |acc, x| acc.max(x.val().abs()));
    let vf_val = vol_floor.map_or(0.0, |vf| vf.val());
    let has_positive_floor = vf_val > 0.0;

    // Identically zero primal return series.
    if r_scale == 0.0 {
        if let VolFilterSpec::Garch11 { omega, alpha, beta } = *filter
            && garch_init_mode == GarchInitMode::UnconditionalVariance
        {
            let denom = T::one() - alpha - beta;
            let s_omega = omega.val().sqrt() / denom.val().sqrt();
            if !s_omega.is_finite() || s_omega <= 0.0 {
                return Err(FhsMarginError::NumericalFailure {
                    context: format!("{context_label}: degenerate GARCH unconditional scale"),
                });
            }
            let sigma_raw = (((omega / s_omega) / s_omega) / denom).sqrt() * s_omega;
            let forecast_vol = if let (true, Some(vf)) = (has_positive_floor, vol_floor) {
                smooth_max_with_partials(sigma_raw, vf, vol_floor_smoothing_eps).0
            } else {
                sigma_raw
            };
            let ratio = forecast_vol / sigma_raw;
            let scaled_series: Vec<T> = series.iter().map(|&x| x * ratio).collect();
            let standardized_residuals = if compute_residuals {
                series.iter().map(|&x| x / sigma_raw).collect()
            } else {
                Vec::new()
            };
            ensure_finite(forecast_vol, &format!("{context_label}.forecast_vol"))?;
            ensure_slice_finite(&scaled_series, &format!("{context_label}.scaled_series"))?;
            ensure_slice_finite(
                &standardized_residuals,
                &format!("{context_label}.standardized_residuals"),
            )?;
            return Ok(DetailedFilteredSeries {
                scaled_series,
                standardized_residuals,
                historical_vols: vec![sigma_raw; n],
                forecast_vol,
                u_series: Vec::new(),
                r_scale: 0.0,
                var_scale: s_omega,
                sigma_hat: Vec::new(),
                forecast_floor_partial: T::zero(),
                ratios: vec![ratio; n],
                sample_init_window: None,
                alpha_hat: T::zero(),
                beta_rec: T::zero(),
            });
        }
        if let (true, Some(vf)) = (has_positive_floor, vol_floor) {
            let standardized_residuals = if compute_residuals {
                series.iter().map(|&x| x / vf).collect()
            } else {
                Vec::new()
            };
            ensure_slice_finite(
                &standardized_residuals,
                &format!("{context_label}.standardized_residuals"),
            )?;
            return Ok(DetailedFilteredSeries {
                scaled_series: series.to_vec(),
                standardized_residuals,
                historical_vols: vec![vf; n],
                forecast_vol: vf,
                u_series: Vec::new(),
                r_scale: 0.0,
                var_scale: vf_val,
                sigma_hat: Vec::new(),
                forecast_floor_partial: T::zero(),
                ratios: vec![T::one(); n],
                sample_init_window: None,
                alpha_hat: T::zero(),
                beta_rec: T::zero(),
            });
        }
        return Err(FhsMarginError::ZeroFilteredVolatility {
            context: format!("{context_label}: identically zero observations"),
        });
    }

    // Decouple return normalization strictly from vol_floor and GARCH intercept.
    let u_series: Vec<T> = series.iter().map(|&x| x / r_scale).collect();
    let mut v_hat = Vec::with_capacity(n + 1);

    let (var_scale, sample_init_window, alpha_hat, beta_rec) = match *filter {
        VolFilterSpec::Ewma {
            lambda,
            init_window,
        } => {
            let m = init_window.min(n);
            let inv_m = 1.0 / (m as f64);
            let mut v0 = T::zero();
            for &u in &u_series[..m] {
                v0 += u * u;
            }
            v0 = v0 * inv_m;
            v_hat.push(v0);
            let one_minus_lambda = T::one() - lambda;
            let mut prev = v0;
            for &u in &u_series {
                let next = lambda * prev + one_minus_lambda * (u * u);
                v_hat.push(next);
                prev = next;
            }
            (r_scale, Some(m), one_minus_lambda, lambda)
        }
        VolFilterSpec::Garch11 { omega, alpha, beta } => {
            let denom_val = 1.0 - alpha.val() - beta.val();
            let s_omega = omega.val().sqrt() / denom_val.sqrt();
            let s_alpha = alpha.val().sqrt() * r_scale;
            let s_init = match garch_init_mode {
                GarchInitMode::UnconditionalVariance => 0.0,
                GarchInitMode::SampleVariance { init_window } => {
                    let m = init_window.min(n);
                    series[..m]
                        .iter()
                        .fold(0.0_f64, |acc, x| acc.max(x.val().abs()))
                }
            };
            let sv = s_omega.max(s_alpha).max(s_init);
            if !sv.is_finite() || sv <= 0.0 {
                return Err(FhsMarginError::NumericalFailure {
                    context: format!("{context_label}: degenerate GARCH variance scale"),
                });
            }
            // Sequential division avoids squaring `sv` near 1e150 / 1e-150.
            let omega_hat = (omega / sv) / sv;
            let alpha_hat = if alpha.val() > 0.0 {
                let a0 = alpha.val();
                let c = (a0.sqrt() * r_scale) / sv;
                (alpha / a0) * (c * c)
            } else {
                let k = r_scale / sv;
                if k.is_finite() {
                    (alpha * k) * k
                } else if alpha.has_nonzero_derivative_lanes() {
                    alpha * f64::INFINITY
                } else {
                    T::zero()
                }
            };

            let (v0, init_w) = match garch_init_mode {
                GarchInitMode::UnconditionalVariance => {
                    let denom = T::one() - alpha - beta;
                    (omega_hat / denom, None)
                }
                GarchInitMode::SampleVariance { init_window } => {
                    let m = init_window.min(n);
                    let inv_m = 1.0 / (m as f64);
                    let mut acc = T::zero();
                    for &x in &series[..m] {
                        let y = x / sv;
                        acc += y * y;
                    }
                    (acc * inv_m, Some(m))
                }
            };
            v_hat.push(v0);
            let mut prev = v0;
            for &u in &u_series {
                let next = omega_hat + alpha_hat * (u * u) + beta * prev;
                v_hat.push(next);
                prev = next;
            }
            (sv, init_w, alpha_hat, beta)
        }
        VolFilterSpec::Unfiltered => unreachable!(),
    };

    let mut sigma_hat = Vec::with_capacity(n + 1);
    for (t, &vt) in v_hat[..n].iter().enumerate() {
        if !vt.all_lanes_finite() {
            return Err(FhsMarginError::NumericalFailure {
                context: format!("{context_label}: non-finite filtered variance at step {t}"),
            });
        }
        if vt.val() <= 0.0 {
            return Err(FhsMarginError::ZeroFilteredVolatility {
                context: format!("{context_label}: non-positive variance at step {t}"),
            });
        }
        sigma_hat.push(vt.sqrt());
    }

    let vn = v_hat[n];
    if !vn.all_lanes_finite() {
        return Err(FhsMarginError::NumericalFailure {
            context: format!("{context_label}: non-finite forecast variance at step {n}"),
        });
    }
    if vn.val() <= 0.0 {
        return Err(FhsMarginError::ZeroFilteredVolatility {
            context: format!("{context_label}: non-positive forecast variance"),
        });
    }
    let sigma_hat_n = vn.sqrt();
    sigma_hat.push(sigma_hat_n);

    // Effective forecast volatility sigma_{eff, T} = max(sigma_T, vol_floor) in volatility space.
    let sigma_t_raw = sigma_hat_n * var_scale;
    let (forecast_vol, forecast_floor_partial) =
        if let (true, Some(vf)) = (has_positive_floor, vol_floor) {
            let (mval, da, _) = smooth_max_with_partials(sigma_t_raw, vf, vol_floor_smoothing_eps);
            (mval, da)
        } else {
            (sigma_t_raw, T::one())
        };
    ensure_finite(forecast_vol, &format!("{context_label}.forecast_vol"))?;
    if forecast_vol.val() <= 0.0 {
        return Err(FhsMarginError::ZeroFilteredVolatility {
            context: format!("{context_label}: non-positive forecast volatility"),
        });
    }

    let same_scale = (var_scale - r_scale).abs() == 0.0;
    let forecast_over_sv = forecast_vol / var_scale;
    let ratio_scale_finite = forecast_over_sv.all_lanes_finite();

    let mut ratios = Vec::with_capacity(n);
    let mut scaled_series = Vec::with_capacity(n);
    let mut standardized_residuals = Vec::with_capacity(if compute_residuals { n } else { 0 });
    let mut historical_vols = Vec::with_capacity(n);

    for t in 0..n {
        let sh = sigma_hat[t];
        let hist_vol = sh * var_scale;
        ensure_finite(hist_vol, &format!("{context_label}.historical_vols[{t}]"))?;

        let scaled = if same_scale {
            let z = u_series[t] / sh;
            if compute_residuals {
                ensure_finite(z, &format!("{context_label}.standardized_residuals[{t}]"))?;
                standardized_residuals.push(z);
            }
            z * forecast_vol
        } else {
            if compute_residuals {
                let z = (series[t] / var_scale) / sh;
                ensure_finite(z, &format!("{context_label}.standardized_residuals[{t}]"))?;
                standardized_residuals.push(z);
            }
            if ratio_scale_finite {
                series[t] * (forecast_over_sv / sh)
            } else {
                ((series[t] / var_scale) / sh) * forecast_vol
            }
        };
        ensure_finite(scaled, &format!("{context_label}.scaled_series[{t}]"))?;

        ratios.push(forecast_over_sv / sh);
        scaled_series.push(scaled);
        historical_vols.push(hist_vol);
    }

    Ok(DetailedFilteredSeries {
        scaled_series,
        standardized_residuals,
        historical_vols,
        forecast_vol,
        u_series,
        r_scale,
        var_scale,
        sigma_hat,
        forecast_floor_partial,
        ratios,
        sample_init_window,
        alpha_hat,
        beta_rec,
    })
}

/// Exact $O(N + Nd)$ reverse-mode sensitivity $\partial \mathrm{IM}_{\mathrm{raw}} / \partial \Delta_i$
/// for unit-normalized `PortfolioLevel` FHS, fully generic in `<T: Real>` and scale-safe across all magnitudes.
fn compute_portfolio_level_marginal_im<T: Real>(
    returns: &[Vec<f64>],
    unit_pos: &[T],
    unit_losses: &[T],
    unit_im_1d: T,
    detailed: &DetailedFilteredSeries<T>,
    scenario_weights: &[f64],
    mpor_scale: f64,
) -> Result<Vec<T>, FhsMarginError> {
    let n = returns.len();
    let n_factors = unit_pos.len();
    let mut unit_grad = vec![T::zero(); n_factors];
    if detailed.u_series.is_empty() {
        for (i, gi) in unit_grad.iter_mut().enumerate() {
            *gi = T::from_f64(-scenario_average(scenario_weights, |t| returns[t][i]));
        }
    } else {
        // Direct term: d(w_t * l_t * s_t) / d(l_t) = w_t * s_t.
        let mut l_bar = vec![T::zero(); n];
        for t in 0..n {
            if scenario_weights[t] != 0.0 {
                l_bar[t] = detailed.ratios[t] * scenario_weights[t];
            }
        }

        // Indirect term through volatility ratios s_t = sigma_{eff, T} / sigma_t.
        let r_scale = detailed.r_scale;
        let var_scale = detailed.var_scale;
        let mut q_obj = T::zero();
        let mut v_bar = vec![T::zero(); n + 1];
        for t in 0..n {
            let wt = scenario_weights[t];
            if wt != 0.0 {
                let q_t = detailed.scaled_series[t] / r_scale;
                let term = q_t * wt;
                q_obj += term;
                let sigma_t = detailed.sigma_hat[t];
                v_bar[t] = -term / (sigma_t * sigma_t * 2.0);
            }
        }
        let sigma_n = detailed.sigma_hat[n];
        let sv_over_fvol = T::from_f64(var_scale) / detailed.forecast_vol;
        v_bar[n] = (q_obj * sv_over_fvol * detailed.forecast_floor_partial) / (sigma_n * 2.0);

        let two_alpha_hat = detailed.alpha_hat * 2.0;
        let beta = detailed.beta_rec;
        let mut acc = v_bar[n];
        for k in (0..n).rev() {
            l_bar[k] += two_alpha_hat * detailed.u_series[k] * acc;
            acc = v_bar[k] + beta * acc;
        }
        if let Some(m) = detailed.sample_init_window {
            let coeff = 2.0 / (m as f64);
            let r_over_sv = r_scale / var_scale;
            for ((lb, &ell), &u) in l_bar[..m]
                .iter_mut()
                .zip(unit_losses[..m].iter())
                .zip(detailed.u_series[..m].iter())
            {
                if (var_scale - r_scale).abs() == 0.0 {
                    *lb += u * acc * coeff;
                } else {
                    *lb += ((ell / var_scale) * acc) * r_over_sv * coeff;
                }
            }
        }

        // Unit-direction gradient dg / d(unit_pos_i) = -sum_t l_bar[t] * r_{t, i}.
        for (lb, row) in l_bar.iter().zip(returns.iter()) {
            for (gi, &r) in unit_grad.iter_mut().zip(row.iter()) {
                *gi -= *lb * r;
            }
        }
    }

    // Project through unit_pos = pos / ||pos||_2 and ||pos||_2 scaling:
    // d(||pos||_2 * g(unit_pos)) / d(pos_i) = unit_grad_i + unit_pos_i * (g - sum_j unit_pos_j * unit_grad_j).
    let mut dot = T::zero();
    for (&up, &gi) in unit_pos.iter().zip(unit_grad.iter()) {
        dot += up * gi;
    }
    let radial = unit_im_1d - dot;

    let mut marginal = Vec::with_capacity(n_factors);
    for (&up, &gi) in unit_pos.iter().zip(unit_grad.iter()) {
        marginal.push((gi + up * radial) * mpor_scale);
    }
    ensure_slice_finite(&marginal, "PortfolioLevel.marginal_im")?;
    Ok(marginal)
}

// ---------------------------------------------------------------------------
// Core Raw FHS Margin + Euler Allocation Engine
// ---------------------------------------------------------------------------

struct RawMarginEval<T: Real> {
    initial_margin: T,
    marginal_im: Vec<T>,
    euler_allocations: Vec<T>,
    forecast_volatilities: Vec<T>,
    scenario_weights: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_raw_fhs_slice<T: Real>(
    returns: &[Vec<f64>],
    n_factors: usize,
    positions: &[T],
    filter: &VolFilterSpec<T>,
    garch_init_mode: GarchInitMode,
    scaling_mode: FhsScalingMode,
    vol_floor: Option<T>,
    vol_floor_smoothing_eps: f64,
    order_weights: &[f64],
    mpor_scale: f64,
    compute_allocations: bool,
) -> Result<RawMarginEval<T>, FhsMarginError> {
    let n = returns.len();
    match scaling_mode {
        FhsScalingMode::FactorLevel => {
            let mut scaled_by_factor: Vec<Vec<T>> = Vec::with_capacity(n_factors);
            let mut forecast_vols = Vec::with_capacity(n_factors);
            let mut raw_col = Vec::with_capacity(n);

            for i in 0..n_factors {
                raw_col.clear();
                for row in returns {
                    raw_col.push(T::from_f64(row[i]));
                }
                let detailed = filter_variance_series_detailed(
                    &raw_col,
                    filter,
                    garch_init_mode,
                    vol_floor,
                    vol_floor_smoothing_eps,
                    &format!("factor[{i}]"),
                    false,
                )?;
                scaled_by_factor.push(detailed.scaled_series);
                forecast_vols.push(detailed.forecast_vol);
            }

            let mut losses = vec![T::zero(); n];
            for (&pos, col) in positions.iter().zip(scaled_by_factor.iter()) {
                for (loss, &r) in losses.iter_mut().zip(col.iter()) {
                    *loss -= pos * r;
                }
            }

            let (im_1d, scenario_weights) =
                evaluate_l_estimator_with_tie_symmetry(&losses, order_weights)?;
            let initial_margin = im_1d * mpor_scale;
            ensure_finite(initial_margin, "FactorLevel.initial_margin")?;

            let (marginal_im, euler_allocations) = if compute_allocations {
                let mut marginal = vec![T::zero(); n_factors];
                let mut allocs = vec![T::zero(); n_factors];
                for ((mi, ai), (&pos, col)) in marginal
                    .iter_mut()
                    .zip(allocs.iter_mut())
                    .zip(positions.iter().zip(scaled_by_factor.iter()))
                {
                    let sum_w_r = scenario_average(&scenario_weights, |t| col[t]);
                    let m_val = -sum_w_r * mpor_scale;
                    *mi = m_val;
                    *ai = pos * m_val;
                }
                ensure_slice_finite(&marginal, "FactorLevel.marginal_im")?;
                ensure_slice_finite(&allocs, "FactorLevel.euler_allocations")?;
                (marginal, allocs)
            } else {
                (Vec::new(), Vec::new())
            };

            Ok(RawMarginEval {
                initial_margin,
                marginal_im,
                euler_allocations,
                forecast_volatilities: forecast_vols,
                scenario_weights,
            })
        }
        FhsScalingMode::PortfolioLevel => {
            let pos_scale = positions
                .iter()
                .fold(0.0_f64, |acc, p| acc.max(p.val().abs()));

            let zero_portfolio_eval = || {
                let mut raw = evaluate_unfiltered(
                    returns,
                    positions,
                    order_weights,
                    mpor_scale,
                    compute_allocations,
                )?;
                let forecast = if matches!(filter, VolFilterSpec::Unfiltered) {
                    T::one()
                } else {
                    vol_floor.unwrap_or_else(T::zero)
                };
                raw.forecast_volatilities.push(forecast);
                Ok(raw)
            };

            if pos_scale == 0.0 {
                return zero_portfolio_eval();
            }

            // Scale-safe Euclidean norm ||Delta||_2 and unit exposure vector unit_pos = Delta / ||Delta||_2.
            let mut sum_sq = T::zero();
            let mut scaled_pos = Vec::with_capacity(n_factors);
            for &p in positions {
                let u = p / pos_scale;
                sum_sq += u * u;
                scaled_pos.push(u);
            }
            let unit_norm = sum_sq.sqrt();
            let norm = unit_norm * pos_scale;
            ensure_finite(norm, "PortfolioLevel.position_norm")?;
            let unit_pos: Vec<T> = scaled_pos.iter().map(|&u| u / unit_norm).collect();
            ensure_slice_finite(&unit_pos, "PortfolioLevel.unit_positions")?;

            let mut unit_losses = Vec::with_capacity(n);
            let mut max_abs_loss = 0.0_f64;
            for row in returns {
                let mut loss = T::zero();
                for (&up, &r) in unit_pos.iter().zip(row.iter()) {
                    loss -= up * r;
                }
                max_abs_loss = max_abs_loss.max(loss.val().abs());
                unit_losses.push(loss);
            }
            if max_abs_loss == 0.0 {
                return zero_portfolio_eval();
            }

            let detailed = filter_variance_series_detailed(
                &unit_losses,
                filter,
                garch_init_mode,
                vol_floor,
                vol_floor_smoothing_eps,
                "portfolio_losses",
                false,
            )?;
            let (unit_im_1d, scenario_weights) =
                evaluate_l_estimator_with_tie_symmetry(&detailed.scaled_series, order_weights)?;
            let initial_margin = norm * unit_im_1d * mpor_scale;
            ensure_finite(initial_margin, "PortfolioLevel.initial_margin")?;

            let (marginal_im, euler_allocations) = if compute_allocations {
                let marginal = compute_portfolio_level_marginal_im(
                    returns,
                    &unit_pos,
                    &unit_losses,
                    unit_im_1d,
                    &detailed,
                    &scenario_weights,
                    mpor_scale,
                )?;
                let allocs: Vec<T> = positions
                    .iter()
                    .zip(marginal.iter())
                    .map(|(&p, &m)| p * m)
                    .collect();
                ensure_slice_finite(&allocs, "PortfolioLevel.euler_allocations")?;
                (marginal, allocs)
            } else {
                (Vec::new(), Vec::new())
            };

            Ok(RawMarginEval {
                initial_margin,
                marginal_im,
                euler_allocations,
                forecast_volatilities: vec![detailed.forecast_vol],
                scenario_weights,
            })
        }
    }
}

/// Shared by degenerate portfolios, stressed scenarios and lookback floors.
fn evaluate_unfiltered<T: Real>(
    returns: &[Vec<f64>],
    positions: &[T],
    order_weights: &[f64],
    mpor_scale: f64,
    compute_allocations: bool,
) -> Result<RawMarginEval<T>, FhsMarginError> {
    let mut losses = Vec::with_capacity(returns.len());
    for row in returns {
        let mut loss = T::zero();
        for (&pos, &r) in positions.iter().zip(row) {
            loss -= pos * r;
        }
        losses.push(loss);
    }
    let (im_1d, scenario_weights) = evaluate_l_estimator_with_tie_symmetry(&losses, order_weights)?;
    let initial_margin = im_1d * mpor_scale;
    ensure_finite(initial_margin, "unfiltered.initial_margin")?;

    let mut marginal_im = Vec::new();
    let mut euler_allocations = Vec::new();
    if compute_allocations {
        for (i, &position) in positions.iter().enumerate() {
            let mean = scenario_average(&scenario_weights, |t| returns[t][i]);
            let marginal = T::from_f64(-mean) * mpor_scale;
            marginal_im.push(marginal);
            euler_allocations.push(position * marginal);
        }
        ensure_slice_finite(&marginal_im, "unfiltered.marginal_im")?;
        ensure_slice_finite(&euler_allocations, "unfiltered.euler_allocations")?;
    }
    Ok(RawMarginEval {
        initial_margin,
        marginal_im,
        euler_allocations,
        forecast_volatilities: Vec::new(),
        scenario_weights,
    })
}

// ---------------------------------------------------------------------------
// Input Validation Helpers
// ---------------------------------------------------------------------------

fn validate_return_matrix(
    returns: &[Vec<f64>],
    expected_factors: Option<usize>,
    label: &str,
) -> Result<usize, FhsMarginError> {
    if returns.len() < 2 {
        return Err(FhsMarginError::InsufficientObservations {
            got: returns.len(),
            min_required: 2,
        });
    }
    let n_factors = returns[0].len();
    if n_factors == 0 {
        return Err(FhsMarginError::EmptyRiskFactors);
    }
    if let Some(exp) = expected_factors
        && n_factors != exp
    {
        return Err(FhsMarginError::InvalidApcSpec {
            reason: format!(
                "{label} factor count mismatch: expected {exp} factors, got {n_factors}"
            ),
        });
    }
    for (row_idx, row) in returns.iter().enumerate() {
        if row.len() != n_factors {
            return Err(FhsMarginError::RaggedReturns {
                row: row_idx,
                expected: n_factors,
                got: row.len(),
            });
        }
        for (col_idx, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(FhsMarginError::NonFiniteValue {
                    context: format!("{label}[{row_idx}][{col_idx}]"),
                });
            }
        }
    }
    Ok(n_factors)
}

fn validate_buffer_dynamics(dyn_cfg: MarginBufferDynamics) -> Result<(), FhsMarginError> {
    if !dyn_cfg.exhaustion_trigger.is_finite() || dyn_cfg.exhaustion_trigger < 0.0 {
        return Err(FhsMarginError::InvalidApcSpec {
            reason: format!(
                "buffer exhaustion_trigger must be finite and >= 0, got {}",
                dyn_cfg.exhaustion_trigger
            ),
        });
    }
    if !dyn_cfg.rebuild_rate.is_finite()
        || dyn_cfg.rebuild_rate <= 0.0
        || dyn_cfg.rebuild_rate > 1.0
    {
        return Err(FhsMarginError::InvalidApcSpec {
            reason: format!(
                "buffer rebuild_rate must be finite and in (0, 1], got {}",
                dyn_cfg.rebuild_rate
            ),
        });
    }
    if !dyn_cfg.baseline_ema_decay.is_finite()
        || dyn_cfg.baseline_ema_decay <= 0.0
        || dyn_cfg.baseline_ema_decay >= 1.0
    {
        return Err(FhsMarginError::InvalidApcSpec {
            reason: format!(
                "buffer baseline_ema_decay must be finite and in (0, 1), got {}",
                dyn_cfg.baseline_ema_decay
            ),
        });
    }
    Ok(())
}

fn validate_apc_tool<T: Real>(
    apc: &ApcTool<T>,
    n_factors: usize,
    buffer_dynamics: MarginBufferDynamics,
) -> Result<(), FhsMarginError> {
    validate_buffer_dynamics(buffer_dynamics)?;
    match apc {
        ApcTool::None => Ok(()),
        ApcTool::MarginBuffer { buffer_fraction } => {
            if !buffer_fraction.all_lanes_finite() {
                return Err(FhsMarginError::NonFiniteValue {
                    context: "APC MarginBuffer buffer_fraction".into(),
                });
            }
            if buffer_fraction.val() < 0.0 {
                return Err(FhsMarginError::InvalidApcSpec {
                    reason: format!(
                        "MarginBuffer buffer_fraction must be >= 0, got {}",
                        buffer_fraction.val()
                    ),
                });
            }
            Ok(())
        }
        ApcTool::StressedWeight {
            stressed_weight,
            stressed_returns,
        } => {
            if !stressed_weight.all_lanes_finite() {
                return Err(FhsMarginError::NonFiniteValue {
                    context: "APC StressedWeight stressed_weight".into(),
                });
            }
            let wv = stressed_weight.val();
            if !(0.0..=1.0).contains(&wv) {
                return Err(FhsMarginError::InvalidApcSpec {
                    reason: format!("StressedWeight must lie in [0, 1], got {wv}"),
                });
            }
            validate_return_matrix(stressed_returns, Some(n_factors), "stressed_returns")?;
            Ok(())
        }
        ApcTool::LookbackFloor {
            lookback_returns,
            floor_smoothing_eps,
        } => {
            if !floor_smoothing_eps.is_finite() || !(0.0..1.0).contains(floor_smoothing_eps) {
                return Err(FhsMarginError::InvalidApcSpec {
                    reason: format!(
                        "LookbackFloor floor_smoothing_eps must be finite and in [0, 1), got {floor_smoothing_eps}"
                    ),
                });
            }
            validate_return_matrix(lookback_returns, Some(n_factors), "lookback_returns")?;
            Ok(())
        }
    }
}

fn validate_config<T: Real>(
    config: &FhsCcpMarginConfig<T>,
    n_factors: usize,
) -> Result<(), FhsMarginError> {
    if !config.confidence.is_finite() || config.confidence <= 0.0 || config.confidence >= 1.0 {
        return Err(FhsMarginError::InvalidConfidence {
            confidence: config.confidence,
        });
    }
    if !config.mpor_days.is_finite() || config.mpor_days <= 0.0 {
        return Err(FhsMarginError::InvalidMpor {
            mpor_days: config.mpor_days,
        });
    }
    validate_filter_spec(
        &config.filter,
        config.garch_init_mode,
        config.vol_floor,
        config.vol_floor_smoothing_eps,
    )?;
    validate_apc_tool(&config.apc_tool, n_factors, config.buffer_dynamics)?;
    Ok(())
}

fn validate_positions<T: Real>(positions: &[T], n_factors: usize) -> Result<(), FhsMarginError> {
    if positions.len() != n_factors {
        return Err(FhsMarginError::DimensionMismatch {
            expected: n_factors,
            got: positions.len(),
        });
    }
    for (i, pos) in positions.iter().enumerate() {
        if !pos.all_lanes_finite() {
            return Err(FhsMarginError::NonFiniteValue {
                context: format!("positions[{i}]"),
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Procyclicality Metrics
// ---------------------------------------------------------------------------

/// Computes the maximum `n`-day relative margin increase
/// $\max_{0 \le t < K - n} (\mathrm{IM}_{t+n} - \mathrm{IM}_t) / \mathrm{IM}_t$.
///
/// Returns `None` if `n == 0` or `margins.len() <= n`.
pub fn max_n_day_relative_increase(margins: &[f64], n: usize) -> Option<f64> {
    if n == 0 || margins.len() <= n {
        return None;
    }
    let mut best = f64::NEG_INFINITY;
    for t in 0..(margins.len() - n) {
        let m0 = margins[t];
        let m1 = margins[t + n];
        let rel = if m0 > 0.0 {
            let change = m1 - m0;
            if change.is_finite() {
                change / m0
            } else {
                m1 / m0 - 1.0
            }
        } else if m0 == 0.0 && m1 == 0.0 {
            0.0
        } else if m1 > m0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
        if rel > best {
            best = rel;
        }
    }
    Some(best)
}

/// Computes procyclicality and backtesting metrics for a rolling margin series and
/// aligned forward MPOR realized losses (`realized_mpor_losses.len() <= margins.len()`).
pub fn procyclicality_metrics(
    margins: &[f64],
    realized_mpor_losses: &[f64],
) -> Result<ProcyclicalityMetrics, FhsMarginError> {
    if margins.is_empty() {
        return Err(FhsMarginError::InsufficientObservations {
            got: 0,
            min_required: 1,
        });
    }
    for (i, &m) in margins.iter().enumerate() {
        if !m.is_finite() {
            return Err(FhsMarginError::NonFiniteValue {
                context: format!("margins[{i}]"),
            });
        }
    }
    for (i, &l) in realized_mpor_losses.iter().enumerate() {
        if !l.is_finite() {
            return Err(FhsMarginError::NonFiniteValue {
                context: format!("realized_mpor_losses[{i}]"),
            });
        }
    }
    if realized_mpor_losses.len() > margins.len() {
        return Err(FhsMarginError::InvalidApcSpec {
            reason: format!(
                "realized_mpor_losses length ({}) exceeds margins length ({})",
                realized_mpor_losses.len(),
                margins.len()
            ),
        });
    }

    let mut min_margin = f64::INFINITY;
    let mut max_margin = f64::NEG_INFINITY;
    let mut sum_margin = 0.0_f64;
    for &m in margins {
        if m < min_margin {
            min_margin = m;
        }
        if m > max_margin {
            max_margin = m;
        }
        sum_margin += m;
    }
    let count = margins.len() as f64;
    let average_margin = if sum_margin.is_finite() {
        sum_margin / count
    } else {
        let scale = min_margin.abs().max(max_margin.abs());
        (margins.iter().map(|m| m / scale).sum::<f64>() / count) * scale
    };
    let peak_to_trough_ratio = if min_margin > 0.0 {
        max_margin / min_margin
    } else if min_margin == 0.0 && max_margin == 0.0 {
        1.0
    } else {
        f64::INFINITY
    };

    let backtest_observations = realized_mpor_losses.len();
    let mut breach_count = 0usize;
    for (&m, &loss) in margins.iter().zip(realized_mpor_losses.iter()) {
        if loss > m {
            breach_count += 1;
        }
    }
    let margin_breach_rate = if backtest_observations > 0 {
        (breach_count as f64) / (backtest_observations as f64)
    } else {
        0.0
    };

    Ok(ProcyclicalityMetrics {
        peak_to_trough_ratio,
        min_margin,
        max_margin,
        average_margin,
        max_1d_relative_increase: max_n_day_relative_increase(margins, 1),
        max_5d_relative_increase: max_n_day_relative_increase(margins, 5),
        max_20d_relative_increase: max_n_day_relative_increase(margins, 20),
        margin_breach_rate,
        breach_count,
        backtest_observations,
    })
}

/// Computes forward MPOR-day cumulative portfolio losses for backtesting.
fn compute_realized_mpor_losses<T: Real>(
    returns: &[Vec<f64>],
    positions: &[T],
    window: usize,
    mpor_days: f64,
) -> Vec<T> {
    let n_obs = returns.len();
    if !mpor_days.is_finite() || mpor_days <= 0.0 || mpor_days >= (n_obs as f64) {
        return Vec::new();
    }
    let full_days = mpor_days.floor() as usize;
    let frac = mpor_days - (full_days as f64);
    let has_frac = frac > 1e-12;
    let Some(span_days) = (if has_frac {
        full_days.checked_add(1)
    } else {
        Some(full_days.max(1))
    }) else {
        return Vec::new();
    };
    let Some(min_obs) = window.checked_add(span_days) else {
        return Vec::new();
    };
    if min_obs > n_obs {
        return Vec::new();
    }

    // Precompute daily portfolio losses L_t = -sum_i Delta_i r_{t, i}.
    let daily_losses: Vec<T> = returns
        .iter()
        .map(|row| {
            let mut loss = T::zero();
            for (&pos, &r) in positions.iter().zip(row.iter()) {
                loss -= pos * r;
            }
            loss
        })
        .collect();

    let n_backtest = n_obs - min_obs + 1;
    let mut realized = Vec::with_capacity(n_backtest);
    for k in 0..n_backtest {
        let start = k + window;
        let mut cum = T::zero();
        for &dl in &daily_losses[start..(start + full_days)] {
            cum += dl;
        }
        if has_frac {
            cum += daily_losses[start + full_days] * frac;
        } else if full_days == 0 {
            cum = daily_losses[start] * mpor_days;
        }
        realized.push(cum);
    }
    realized
}

// ---------------------------------------------------------------------------
// FhsCcpMarginModel Implementation
// ---------------------------------------------------------------------------

impl<T: Real> FhsCcpMarginModel<T> {
    fn evaluate_auxiliary(
        &self,
        returns: &[Vec<f64>],
        positions: &[T],
        mpor_scale: f64,
        compute_allocations: bool,
    ) -> Result<RawMarginEval<T>, FhsMarginError> {
        let weights = compute_order_weights(
            returns.len(),
            self.config.confidence,
            self.config.measure,
            self.config.quantile_method,
        )?;
        evaluate_unfiltered(
            returns,
            positions,
            &weights,
            mpor_scale,
            compute_allocations,
        )
    }

    /// Constructs and validates a new FHS CCP initial margin model.
    ///
    /// Wrapped in [`ql_ad::TapeScope::rollback_on_err`] so error paths leak zero
    /// active tape operations.
    pub fn new(
        config: FhsCcpMarginConfig<T>,
        returns: Vec<Vec<f64>>,
    ) -> Result<Self, FhsMarginError> {
        TapeScope::rollback_on_err(|| {
            let n_factors = validate_return_matrix(&returns, None, "returns")?;
            validate_config(&config, n_factors)?;
            Ok(Self {
                config,
                returns,
                n_factors,
            })
        })
    }

    /// Returns the model configuration.
    pub fn config(&self) -> &FhsCcpMarginConfig<T> {
        &self.config
    }

    /// Returns the stored historical return matrix (`[date][factor]`).
    pub fn returns(&self) -> &[Vec<f64>] {
        &self.returns
    }

    /// Returns the number of historical observation dates.
    pub fn n_observations(&self) -> usize {
        self.returns.len()
    }

    /// Returns the number of risk factors.
    pub fn n_factors(&self) -> usize {
        self.n_factors
    }

    /// Filters each risk factor's conditional volatility independently and returns
    /// historical volatilities, forecast volatilities, and volatility-rescaled returns.
    pub fn filter_factor_volatilities(&self) -> Result<FactorVolFilterResult<T>, FhsMarginError> {
        TapeScope::rollback_on_err(|| {
            let n = self.returns.len();
            let mut scaled_returns = vec![vec![T::zero(); self.n_factors]; n];
            let mut standardized_residuals = vec![vec![T::zero(); self.n_factors]; n];
            let mut historical_vols = Vec::with_capacity(self.n_factors);
            let mut forecast_vols = Vec::with_capacity(self.n_factors);
            let mut col = Vec::with_capacity(n);

            for i in 0..self.n_factors {
                col.clear();
                for row in &self.returns {
                    col.push(T::from_f64(row[i]));
                }
                let detailed = filter_variance_series_detailed(
                    &col,
                    &self.config.filter,
                    self.config.garch_init_mode,
                    self.config.vol_floor,
                    self.config.vol_floor_smoothing_eps,
                    &format!("factor[{i}]"),
                    true,
                )?;
                for (t, (&sr, &z)) in detailed
                    .scaled_series
                    .iter()
                    .zip(detailed.standardized_residuals.iter())
                    .enumerate()
                {
                    scaled_returns[t][i] = sr;
                    standardized_residuals[t][i] = z;
                }
                historical_vols.push(detailed.historical_vols);
                forecast_vols.push(detailed.forecast_vol);
            }

            Ok(FactorVolFilterResult {
                scaled_returns,
                standardized_residuals,
                historical_vols,
                forecast_vols,
            })
        })
    }

    /// Evaluates single-date FHS initial margin, EMIR Art. 28 APC overlay, marginal
    /// sensitivities $\partial \mathrm{IM}_{\mathrm{APC}} / \partial \Delta_i$, and
    /// exact Euler component allocations $\mathrm{IM}_i = \Delta_i \frac{\partial \mathrm{IM}_{\mathrm{APC}}}{\partial \Delta_i}$.
    pub fn evaluate(&self, positions: &[T]) -> Result<FhsMarginReport<T>, FhsMarginError> {
        TapeScope::rollback_on_err(|| {
            validate_positions(positions, self.n_factors)?;
            let mpor_scale = self.config.mpor_days.sqrt();
            let order_weights = compute_order_weights(
                self.returns.len(),
                self.config.confidence,
                self.config.measure,
                self.config.quantile_method,
            )?;

            let raw = evaluate_raw_fhs_slice(
                &self.returns,
                self.n_factors,
                positions,
                &self.config.filter,
                self.config.garch_init_mode,
                self.config.scaling_mode,
                self.config.vol_floor,
                self.config.vol_floor_smoothing_eps,
                &order_weights,
                mpor_scale,
                true,
            )?;

            let (apc_im, stressed_or_floor, marginal_im, euler_allocations) = match &self
                .config
                .apc_tool
            {
                ApcTool::None => (
                    raw.initial_margin,
                    None,
                    raw.marginal_im,
                    raw.euler_allocations.clone(),
                ),
                ApcTool::MarginBuffer { buffer_fraction } => {
                    let b = *buffer_fraction;
                    let pos_raw = raw.initial_margin.max_val(T::zero());
                    let apc = raw.initial_margin + b * pos_raw;
                    let mult = if raw.initial_margin.val() >= 0.0 {
                        T::one() + b
                    } else {
                        T::one()
                    };
                    let marginal: Vec<T> = raw.marginal_im.iter().map(|&m| m * mult).collect();
                    let allocs: Vec<T> = raw.euler_allocations.iter().map(|&a| a * mult).collect();
                    (apc, None, marginal, allocs)
                }
                ApcTool::StressedWeight {
                    stressed_weight,
                    stressed_returns,
                } => {
                    let aux =
                        self.evaluate_auxiliary(stressed_returns, positions, mpor_scale, true)?;
                    let im_s = aux.initial_margin;
                    let ws = *stressed_weight;
                    let one_minus_ws = T::one() - ws;
                    let apc = one_minus_ws * raw.initial_margin + ws * im_s;
                    let marginal: Vec<T> = raw
                        .marginal_im
                        .iter()
                        .zip(aux.marginal_im.iter())
                        .map(|(&ml, &ms)| one_minus_ws * ml + ws * ms)
                        .collect();
                    let allocs: Vec<T> = raw
                        .euler_allocations
                        .iter()
                        .zip(aux.euler_allocations.iter())
                        .map(|(&al, &as_)| one_minus_ws * al + ws * as_)
                        .collect();
                    (apc, Some(im_s), marginal, allocs)
                }
                ApcTool::LookbackFloor {
                    lookback_returns,
                    floor_smoothing_eps,
                } => {
                    let aux =
                        self.evaluate_auxiliary(lookback_returns, positions, mpor_scale, true)?;
                    let im_10y = aux.initial_margin;
                    let (apc, alpha_live, alpha_floor) =
                        smooth_max_with_partials(raw.initial_margin, im_10y, *floor_smoothing_eps);
                    let marginal: Vec<T> = raw
                        .marginal_im
                        .iter()
                        .zip(aux.marginal_im.iter())
                        .map(|(&ml, &mf)| alpha_live * ml + alpha_floor * mf)
                        .collect();
                    let allocs: Vec<T> = raw
                        .euler_allocations
                        .iter()
                        .zip(aux.euler_allocations.iter())
                        .map(|(&al, &af)| alpha_live * al + alpha_floor * af)
                        .collect();
                    (apc, Some(im_10y), marginal, allocs)
                }
            };

            let apc_addon = apc_im - raw.initial_margin;
            ensure_finite(raw.initial_margin, "evaluate.raw_initial_margin")?;
            ensure_finite(apc_im, "evaluate.apc_initial_margin")?;
            ensure_finite(apc_addon, "evaluate.apc_addon")?;
            if let Some(sf) = stressed_or_floor {
                ensure_finite(sf, "evaluate.stressed_or_floor_margin")?;
            }
            ensure_slice_finite(&marginal_im, "evaluate.marginal_im")?;
            ensure_slice_finite(&euler_allocations, "evaluate.euler_allocations")?;
            ensure_slice_finite(&raw.euler_allocations, "evaluate.raw_euler_allocations")?;
            ensure_slice_finite(&raw.forecast_volatilities, "evaluate.forecast_volatilities")?;

            Ok(FhsMarginReport {
                raw_initial_margin: raw.initial_margin,
                apc_initial_margin: apc_im,
                apc_addon,
                stressed_or_floor_margin: stressed_or_floor,
                marginal_im,
                euler_allocations,
                raw_euler_allocations: raw.euler_allocations,
                forecast_volatilities: raw.forecast_volatilities,
                scenario_weights: raw.scenario_weights,
                mpor_scale,
            })
        })
    }

    /// Computes a rolling-window margin path across historical observation dates
    /// `returns[k .. k + window]` ($k = 0, \dots, N - \mathrm{window}$), including
    /// dynamic Art. 28(1)(a) buffer exhaustion/rebuilding, forward MPOR backtesting,
    /// and procyclicality metrics for both post-APC and raw FHS trajectories.
    pub fn margin_path(
        &self,
        positions: &[T],
        window: usize,
    ) -> Result<FhsMarginPathReport<T>, FhsMarginError> {
        TapeScope::rollback_on_err(|| {
            validate_positions(positions, self.n_factors)?;
            let n_obs = self.returns.len();
            if window < 2 || window > n_obs {
                return Err(FhsMarginError::InvalidWindow {
                    window,
                    available: n_obs,
                });
            }

            let mpor_scale = self.config.mpor_days.sqrt();
            let live_order_weights = compute_order_weights(
                window,
                self.config.confidence,
                self.config.measure,
                self.config.quantile_method,
            )?;

            // Precompute static auxiliary margin once for StressedWeight or LookbackFloor.
            let static_aux_im: Option<T> = match &self.config.apc_tool {
                ApcTool::StressedWeight {
                    stressed_returns: returns,
                    ..
                }
                | ApcTool::LookbackFloor {
                    lookback_returns: returns,
                    ..
                } => Some(
                    self.evaluate_auxiliary(returns, positions, mpor_scale, false)?
                        .initial_margin,
                ),
                _ => None,
            };

            let n_dates = n_obs - window + 1;
            let mut date_indices = Vec::with_capacity(n_dates);
            let mut raw_margins = Vec::with_capacity(n_dates);
            let mut apc_margins = Vec::with_capacity(n_dates);
            let mut effective_buffer_fractions = Vec::with_capacity(n_dates);

            let dyn_cfg = self.config.buffer_dynamics;
            let mut cur_buf = T::zero();
            let mut buf_fill = 1.0_f64;
            let mut prev_raw = T::zero();
            let mut prev_posted = T::zero();
            let mut ema_raw = T::zero();

            for k in 0..n_dates {
                let slice = &self.returns[k..(k + window)];
                let raw_eval = evaluate_raw_fhs_slice(
                    slice,
                    self.n_factors,
                    positions,
                    &self.config.filter,
                    self.config.garch_init_mode,
                    self.config.scaling_mode,
                    self.config.vol_floor,
                    self.config.vol_floor_smoothing_eps,
                    &live_order_weights,
                    mpor_scale,
                    false,
                )?;
                let m = raw_eval.initial_margin;
                ensure_finite(m, "margin_path.raw_margins")?;
                date_indices.push(k + window - 1);
                raw_margins.push(m);

                let (apc_m, active_buf) = match &self.config.apc_tool {
                    ApcTool::None => (m, T::zero()),
                    ApcTool::MarginBuffer { buffer_fraction } => {
                        let b = *buffer_fraction;
                        if k == 0 {
                            cur_buf = b;
                            buf_fill = 1.0;
                            let posted = m + cur_buf * m.max_val(T::zero());
                            prev_raw = m;
                            prev_posted = posted;
                            ema_raw = m;
                            (posted, cur_buf)
                        } else if m.val() <= 0.0 {
                            cur_buf = b;
                            buf_fill = 1.0;
                            let posted = m + cur_buf * m.max_val(T::zero());
                            ema_raw = ema_raw * dyn_cfg.baseline_ema_decay
                                + m * (1.0 - dyn_cfg.baseline_ema_decay);
                            prev_raw = m;
                            prev_posted = posted;
                            (posted, cur_buf)
                        } else {
                            let above_baseline =
                                m.val() > ema_raw.val() * (1.0 + dyn_cfg.exhaustion_trigger);
                            if above_baseline && m.val() > prev_raw.val() {
                                // Exhaust buffer to absorb margin surge down to raw FHS floor.
                                if b.val() == 0.0 {
                                    cur_buf = T::zero();
                                    buf_fill = 0.0;
                                } else {
                                    let absorbed = prev_posted / m - T::one();
                                    cur_buf = cur_buf.min_val(absorbed).max_val(T::zero());
                                }
                            } else if !above_baseline {
                                // Calm or receding regime: rebuild buffer smoothly without jumping
                                // posted margin upward while raw margin is falling.
                                if b.val() == 0.0 {
                                    buf_fill = (buf_fill + dyn_cfg.rebuild_rate).min(1.0);
                                    cur_buf = b * buf_fill;
                                } else {
                                    let target = b.min_val(cur_buf + b * dyn_cfg.rebuild_rate);
                                    if m.val() < prev_raw.val() {
                                        let cap = cur_buf.max_val(prev_posted / m - T::one());
                                        cur_buf = target.min_val(cap).max_val(T::zero());
                                    } else {
                                        cur_buf = target;
                                    }
                                }
                            }
                            let posted = m + cur_buf * m.max_val(T::zero());
                            ema_raw = ema_raw * dyn_cfg.baseline_ema_decay
                                + m * (1.0 - dyn_cfg.baseline_ema_decay);
                            prev_raw = m;
                            prev_posted = posted;
                            (posted, cur_buf)
                        }
                    }
                    ApcTool::StressedWeight {
                        stressed_weight, ..
                    } => {
                        let im_s = static_aux_im.unwrap();
                        let ws = *stressed_weight;
                        ((T::one() - ws) * m + ws * im_s, T::zero())
                    }
                    ApcTool::LookbackFloor {
                        floor_smoothing_eps,
                        ..
                    } => {
                        let im_10y = static_aux_im.unwrap();
                        let (floored, _, _) =
                            smooth_max_with_partials(m, im_10y, *floor_smoothing_eps);
                        (floored, T::zero())
                    }
                };

                ensure_finite(apc_m, "margin_path.apc_margins")?;
                ensure_finite(active_buf, "margin_path.effective_buffer_fractions")?;
                apc_margins.push(apc_m);
                effective_buffer_fractions.push(active_buf);
            }

            let realized_mpor_losses = compute_realized_mpor_losses(
                &self.returns,
                positions,
                window,
                self.config.mpor_days,
            );
            ensure_slice_finite(&realized_mpor_losses, "margin_path.realized_mpor_losses")?;
            let primal_apc: Vec<f64> = apc_margins.iter().map(|x| x.val()).collect();
            let primal_raw: Vec<f64> = raw_margins.iter().map(|x| x.val()).collect();
            let primal_realized: Vec<f64> = realized_mpor_losses.iter().map(|x| x.val()).collect();

            let procyclicality = procyclicality_metrics(&primal_apc, &primal_realized)?;
            let raw_procyclicality = procyclicality_metrics(&primal_raw, &primal_realized)?;

            Ok(FhsMarginPathReport {
                date_indices,
                raw_margins,
                apc_margins,
                effective_buffer_fractions,
                realized_mpor_losses,
                procyclicality,
                raw_procyclicality,
            })
        })
    }
}
