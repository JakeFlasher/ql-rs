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
//!   preserving the same-day pairing of standardized shocks, and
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
//! Each historical volatility uses the stipulated initialization sample and
//! the shocks strictly before that date. Local scaling keeps a later large
//! observation from erasing an earlier small variance.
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
//!   evaluated by composite Gauss–Legendre quadrature. Isotonic projection
//!   makes the ES weights non-decreasing, ensuring coherence,
//!   $\mathrm{ES} \ge \mathrm{VaR}$, and positive homogeneity of degree 1.
//!
//! Exact primal ties in sorted losses average their order-statistic weights
//! across each tie group so permutation symmetry holds identically across all
//! AD derivative lanes. Coherence here applies to ES on a fixed sample of
//! losses. Portfolio-dependent filtering and APC overlays can change those
//! properties.
//!
//! ## EMIR RTS 153/2013 Article 28 APC Tools
//!
//! These are configurable scenarios for linear exposures. See [`ApcTool`]
//! for minimum weights and data requirements.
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
//!   exact positive homogeneity, Euler additivity, and smooth `Dual2`
//!   Hessians across the positive-orthant floor kink.

use ql_ad::{Real, ScaledJetCoeff, TapeScope};
use ql_math::{
    quadrature::gauss_legendre,
    sample_moments::{AntitheticMean, OrderedRiskSum},
    scaled_math::{mul_ratio, scaled_mul_ratio, scaled_sqrt},
    try_incomplete_beta_f64,
};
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
    /// preserving the joint ranks of standardized residuals. The ranks of
    /// the original returns can change during standardization.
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
    /// Acerbi–Tasche empirical tail average for Expected Shortfall. Both
    /// retain fractional ranks for the supplied binary64 confidence.
    Empirical,
    /// Harrell–Davis (1982) smooth regularized-incomplete-beta L-estimator for VaR
    /// and an integrated, monotonically projected L-estimator for ES.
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

/// Configurable anti-procyclicality scenarios. Article 28(1) of EU 153/2013
/// prescribes a buffer of at least 25%, stressed observations with at least
/// 25% weight, or a ten-year lookback floor. Callers supply any applicable
/// minimums and history. The stressed scenario blends two margins without
/// reweighting individual observations. The model accepts illustrative inputs
/// and cannot verify the length of an undated history.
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
    /// Incremental APC add-on evaluated before rounding the two margin levels.
    /// $\mathrm{IM}_{\mathrm{APC}} - \mathrm{IM}_{\mathrm{FHS}}$.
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
    /// Live, pre-overlay scenario weights in chronological order. Displayed
    /// probabilities are rounded to binary64. Signed tail cash and risk can
    /// retain more precision than a dot product of these rounded values.
    pub scenario_weights: Vec<f64>,
    /// Applied horizon scaling factor $\sqrt{\mathrm{mpor\_days}}$.
    pub mpor_scale: f64,
}

/// Procyclicality and backtesting summary metrics for a rolling margin time series.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProcyclicalityMetrics {
    /// Ratio $\max_t \mathrm{IM}_t / \min_t \mathrm{IM}_t$ (`1.0` on a flat path, `inf` for a varying path with minimum $\le 0$).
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
        let val = smooth_max_with_partials(a, b, eps).value;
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

struct Floor<T> {
    value: T,
    addon: T,
    live_weight: T,
    floor_weight: T,
}

// For positive a,b, the larger root h satisfies (h-a)(h-b) = eps² a b.
// Compute each gap directly. h can round to a or b while the gap remains payable.
fn smooth_max_with_partials<T: Real>(a: T, b: T, eps: f64) -> Floor<T> {
    let (x, y) = (a.val(), b.val());
    if eps == 0.0 || x <= 0.0 || y <= 0.0 {
        let (value, live_weight) = if x > y {
            (a, T::one())
        } else if x < y {
            (b, T::zero())
        } else {
            let half = ScaledJetCoeff::from_f64(0.5);
            (
                T::sum_products(&[(half, [a]), (half, [b])]),
                T::from_f64(0.5),
            )
        };
        return Floor {
            value,
            addon: value - a,
            live_weight,
            floor_weight: T::one() - live_weight,
        };
    }
    let of = ScaledJetCoeff::from_f64;
    let [x, y] = [x, y].map(of);
    let z = of(eps) * eps;
    let d = x - y;
    let r = scaled_sqrt(d * d + z * x * y * 4.);
    let (u, v) = if a.val() >= b.val() {
        let gap = z * x * y * 2. / (r + d);
        (gap, gap + d)
    } else {
        let gap = z * x * y * 2. / (r - d);
        (gap - d, gap)
    };
    let gx = (v + z * y) / r;
    let gy = (u + z * x) / r;
    let complement = of(1. - eps) * (1. + eps);
    let h = x + u;
    let mut floor = Floor {
        value: T::from_f64(h.to_f64()),
        addon: T::from_f64(u.to_f64()),
        live_weight: T::from_f64(gx.to_f64()),
        floor_weight: T::from_f64(gy.to_f64()),
    };
    if T::derivative_order() == 0 {
        return floor;
    }

    // Write the root at the perturbed point as r + L + 2c, where L is
    // its linear part. Then c = k * transverse² - (L + c) c / r.
    // The correction starts at degree two. Each substitution gives one
    // more Taylor order and its differentiated form gives the allocations.
    let [da, db] = [a - a.val(), b - b.val()];
    let project = |p, q| T::sum_products(&[(p, [da]), (q, [db])]);
    let inv = of(1.) / r;
    let [lx, ly] = [(d + z * y * 2.) * inv * inv, (z * x * 2. - d) * inv * inv];
    let m = of(a.val().max(b.val()));
    let [tx, ty] = [-y / m, x / m];
    let transverse = project(tx, ty);
    let k = z * complement * m * m * inv * inv * inv;
    let mut c = T::zero();
    for _ in 1..T::derivative_order() {
        c = T::sum_products(&[
            (k, [transverse, transverse]),
            (-lx, [da, c]),
            (-ly, [db, c]),
            (-inv, [c, c]),
        ]);
    }
    let slope = |t: ScaledJetCoeff, l: ScaledJetCoeff| {
        let mut dc = T::zero();
        for _ in 0..T::derivative_order() {
            dc = T::sum_products(&[
                (k * t * 2., [transverse, T::one()]),
                (-l, [c, T::one()]),
                (-lx, [da, dc]),
                (-ly, [db, dc]),
                (-inv * 2., [c, dc]),
            ]);
        }
        dc
    };
    floor.value += project(gx, gy) + c;
    floor.addon += project(-u * complement * y / h / r, gy) + c;
    floor.live_weight += slope(tx, lx);
    floor.floor_weight += slope(ty, ly);
    floor
}

// Use the same signed blend for pricing, allocations and rolling paths.
fn blend<T: Real>(a: T, b: T, w: T) -> T {
    let one = ScaledJetCoeff::from_f64(1.);
    T::sum_products(&[(one, [a, T::one()]), (-one, [a, w]), (one, [b, w])])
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
    let (k, left, right) = order_cutoff(n - 1, confidence);
    w[k] = left;
    w[k + 1] = right;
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
    let (k, frac, _) = order_cutoff(n, confidence);
    if k == n - 1 {
        w[k] = 1.;
    } else {
        let nf = n as f64;
        let mass = (-nf).mul_add(confidence, nf);
        w[k] = frac / mass;
        w[k + 1..].fill(mass.recip());
    }
    Ok(w)
}

// The supplied binary64 confidence determines a fractional order statistic.
// Compute both distances independently even if n*p rounds to an integer.
fn order_cutoff(n: usize, p: f64) -> (usize, f64, f64) {
    let m = n as f64;
    let mut k = ((p * m).floor() as usize).min(n - 1);
    if m.mul_add(p, -(k as f64)) < 0. {
        k -= 1;
    }
    (
        k,
        (-m).mul_add(p, (k + 1) as f64),
        m.mul_add(p, -(k as f64)),
    )
}

// Walk from the central rank toward each endpoint. The upper side uses
// the reflected beta distribution to keep the small tail probability.
fn accumulate_beta_tail<'a>(
    bins: impl ExactSizeIterator<Item = &'a mut f64>,
    a: f64,
    b: f64,
    n: f64,
    scale: f64,
) -> Result<f64, FhsMarginError> {
    let cdf = |i: usize| {
        let x = i as f64 / n;
        try_incomplete_beta_f64(a, b, x).map_err(|e| FhsMarginError::NumericalFailure {
            context: format!("incomplete beta I_{x:.6}({a:.4}, {b:.4}): {e}"),
        })
    };
    let mass = cdf(bins.len())?;
    let mut remaining = mass;
    for (i, slot) in (0..bins.len()).rev().zip(bins) {
        if remaining == 0. {
            break;
        }
        let next = cdf(i)?;
        *slot += scale * (remaining - next).max(0.);
        remaining = next;
    }
    Ok(mass)
}

fn accumulate_harrell_davis_weights(
    u: f64,
    q: f64,
    scale: f64,
    out: &mut [f64],
) -> Result<(), FhsMarginError> {
    let n = out.len();
    let a = (n + 1) as f64 * u;
    let b = (n + 1) as f64 * q;
    let k = ((n as f64 * u) as usize).min(n - 1);
    let left = accumulate_beta_tail(out[..k].iter_mut().rev(), a, b, n as f64, scale)?;
    let right = accumulate_beta_tail(out[k + 1..].iter_mut(), b, a, n as f64, scale)?;
    out[k] += scale * (1. - left - right).max(0.);
    Ok(())
}

fn normalized_hd_weights(mut w: Vec<f64>) -> Result<Vec<f64>, FhsMarginError> {
    let sum: f64 = w.iter().sum();
    if !sum.is_finite() || sum <= 0. {
        return Err(FhsMarginError::NumericalFailure {
            context: format!("Harrell-Davis weights sum non-positive ({sum})"),
        });
    }
    for wk in &mut w {
        *wk /= sum;
    }
    Ok(w)
}

/// Computes exact Harrell–Davis (1982, Biometrika) quantile L-estimator weights
/// $W_k = I_{k/n}((n+1)\alpha, (n+1)(1-\alpha)) - I_{(k-1)/n}((n+1)\alpha, (n+1)(1-\alpha))$
/// on ascending order statistics $L_{(1)} \le \dots \le L_{(n)}$.
pub fn harrell_davis_var_weights(n: usize, confidence: f64) -> Result<Vec<f64>, FhsMarginError> {
    let mut w = weight_buffer(n, confidence)?;
    accumulate_harrell_davis_weights(confidence, 1. - confidence, 1., &mut w)?;
    normalized_hd_weights(w)
}

/// Projects `w` onto the non-decreasing cone $0 \le w_0 \le \dots \le w_{n-1}$ via
/// Pool Adjacent Violators (PAVA). The integrated weights may decrease
/// across some ranks, especially at low confidence. Pooling adjacent
/// violations keeps the resulting loss spectrum non-decreasing.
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

/// Computes normalized isotonic projections of integrated Harrell–Davis
/// weights on ascending losses. Before projection these are
///
/// $$\widetilde{W}_k(\alpha) = \frac{1}{1-\alpha}\int_\alpha^1 W_k(u)\,du,$$
///
/// evaluated by 24-point composite Gauss–Legendre quadrature with finer
/// intervals near $u = 1$.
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
            accumulate_harrell_davis_weights(u, q, half_q * gw * inv_d, &mut w)?;
        }
    }

    pava_non_decreasing(&mut w);
    normalized_hd_weights(w)
}

struct OrderWeights {
    probabilities: Vec<f64>,
    empirical_tail: Option<(usize, f64)>,
}

struct ScenarioWeights {
    probabilities: Vec<f64>,
    unit: ScaledJetCoeff,
    parts: Vec<(usize, f64)>,
}

fn compute_order_weights(
    n: usize,
    confidence: f64,
    measure: MarginMeasure,
    method: QuantileMethod,
) -> Result<OrderWeights, FhsMarginError> {
    let mut empirical_tail = None;
    let probabilities = match (measure, method) {
        (MarginMeasure::Var, QuantileMethod::Empirical) => empirical_var_weights(n, confidence),
        (MarginMeasure::ExpectedShortfall, QuantileMethod::Empirical) => {
            empirical_tail = Some((order_cutoff(n, confidence).0, confidence));
            empirical_es_weights(n, confidence)
        }
        (MarginMeasure::Var, QuantileMethod::HarrellDavis) => {
            harrell_davis_var_weights(n, confidence)
        }
        (MarginMeasure::ExpectedShortfall, QuantileMethod::HarrellDavis) => {
            harrell_davis_es_weights(n, confidence)
        }
    }?;
    Ok(OrderWeights {
        probabilities,
        empirical_tail,
    })
}

// Keep ordinary cash in caller order. Near full offset or for active risk,
// contract products before rounding. The portfolio norm divides the net,
// so normalizing individual positions cannot erase a residual loss.
fn net_products<T: Real>(
    cash: f64,
    peak: f64,
    active: bool,
    norm: T,
    unit: ScaledJetCoeff,
    terms: impl Iterator<Item = (T, T)>,
) -> T {
    let recover = !cash.is_finite() || (peak > 0. && cash.abs() <= f64::EPSILON.sqrt() * peak);
    if !recover && !active {
        return T::from_f64(cash);
    }
    let w = unit / norm.val();
    let terms: Vec<_> = terms.map(|(x, y)| (w, [x, y])).collect();
    let mut net = T::sum_products(&terms);
    if norm.has_nonzero_derivative_lanes() {
        net /= norm / norm.val();
    }
    if recover {
        net
    } else {
        T::from_f64(cash) + (net - net.val())
    }
}

/// Chronological weighted average of the scenarios carrying nonzero mass.
fn scenario_average<T: Real>(weights: &ScenarioWeights, sample: impl Fn(usize) -> T) -> T {
    let active = weights
        .probabilities
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, w)| w != 0.);
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut risk = false;
    for (i, _) in active.clone() {
        let x = sample(i);
        lo = lo.min(x.val());
        hi = hi.max(x.val());
        risk |= x.has_nonzero_derivative_lanes();
    }
    let scale = lo.abs().max(hi.abs());
    let cash = if lo == hi {
        // Pin an exact tie to its primal while retaining all AD lanes.
        lo
    } else if scale > f64::MAX * 0.5 {
        // Rounded weights can sum slightly above one. Normalize before rescaling.
        let (mut sum, mut mass) = (0., 0.);
        for (i, w) in active.clone() {
            sum += (sample(i).val() / scale) * w;
            mass += w;
        }
        sum / mass * scale
    } else {
        active
            .clone()
            .fold(0., |sum, (i, w)| sum + sample(i).val() * w)
    };
    let peak = if lo != hi && scale.is_subnormal() {
        f64::INFINITY
    } else if lo < 0. && hi > 0. {
        scale
    } else {
        0.
    };
    let pair = |(i, w)| {
        let x = sample(i);
        // An uncentered, rounded weight sum can overflow at a finite tie.
        let y = if peak == 0. && scale > f64::MAX * 0.5 {
            x - x.val()
        } else {
            x
        };
        (y, T::from_f64(w))
    };
    if weights.parts.is_empty() {
        net_products(cash, peak, risk, T::one(), weights.unit, active.map(pair))
    } else {
        net_products(
            cash,
            peak,
            risk,
            T::one(),
            weights.unit,
            weights.parts.iter().copied().map(pair),
        )
    }
}

/// Evaluates the L-estimator $\sum_{t=0}^{n-1} w_t L_t$ in `<T: Real>` by sorting
/// primal losses ascending and averaging `order_weights` symmetrically across exact
/// primal tie groups so permutation symmetry holds for all AD derivative lanes.
fn evaluate_l_estimator_with_tie_symmetry<T: Real>(
    losses: &[T],
    order_weights: &OrderWeights,
) -> Result<(T, ScenarioWeights), FhsMarginError> {
    let n = losses.len();
    debug_assert_eq!(n, order_weights.probabilities.len());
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

    let mut weights = ScenarioWeights {
        probabilities: vec![0.; n],
        unit: ScaledJetCoeff::from_f64(1.),
        parts: Vec::new(),
    };
    let mut start = 0;
    while start < n {
        let v = losses[order[start]].val();
        let mut end = start + 1;
        while end < n && losses[order[end]].val() == v {
            end += 1;
        }
        let mut group = OrderedRiskSum::default();
        for &w in &order_weights.probabilities[start..end] {
            group.add(w);
        }
        let avg_w = group.value() / ((end - start) as f64);
        for &orig_idx in &order[start..end] {
            weights.probabilities[orig_idx] = avg_w;
        }
        if let Some((cut, p)) = order_weights.empirical_tail
            && (start..end).contains(&cut)
        {
            // Preserve a common denominator for the whole tail. For a tied
            // cutoff of width m, each date contributes end - n*p units and
            // each strictly worse date contributes m. Split the former if
            // needed so neither a tiny atom nor a signed offset is rounded away.
            let of = ScaledJetCoeff::from_f64;
            let width = (end - start) as f64;
            let n = of(n as f64);
            let boundary = of(end as f64) - n * p;
            let high = boundary.to_f64();
            let low = (boundary - of(high)).to_f64();
            weights.unit = of(1.) / (n - n * p) / width;
            weights.parts.reserve(order.len() - start);
            for (i, &loss) in losses.iter().enumerate() {
                if loss.val() > v {
                    weights.parts.push((i, width));
                } else if loss.val() == v {
                    weights.parts.push((i, high));
                    if low != 0. {
                        weights.parts.push((i, low));
                    }
                }
            }
        }
        start = end;
    }

    let value = scenario_average(&weights, |i| losses[i]);
    ensure_finite(value, "L-estimator value")?;
    Ok((value, weights))
}

// ---------------------------------------------------------------------------
// Scale-Safe Variance Filtering & Exact Reverse-Mode Sensitivity Sweep
// ---------------------------------------------------------------------------

// Only the volatility path and recursion coefficients are needed for the
// O(N) reverse sweep in portfolio mode.
struct DetailedFilteredSeries<T: Real> {
    scaled_series: Vec<T>,
    standardized_residuals: Vec<T>,
    historical_vols: Vec<T>,
    forecast_vol: T,
    raw_forecast_vol: T,
    forecast_floor_partial: T,
    sample_init_window: Option<usize>,
    alpha: T,
    beta: T,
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

// Carry standard deviations between dates so the variance need not fit in
// binary64. Only the current shock may change the next date's scale.
fn next_volatility<T: Real>(omega: T, alpha: T, x: T, beta: T, prev: T) -> T {
    if omega.val() == 0. && beta.val() == 1. && !beta.has_nonzero_derivative_lanes() {
        return prev;
    }
    let ordinary = |v: f64| v == 0. || (1e-40..=1e40).contains(&v.abs());
    if ordinary(x.val()) && ordinary(prev.val()) && ordinary(omega.val()) && ordinary(beta.val()) {
        return (omega + alpha * (x * x) + beta * (prev * prev)).sqrt();
    }

    let [o, a, u, b, s] = [omega, alpha, x, beta, prev].map(|v| ScaledJetCoeff::from_f64(v.val()));
    let vol = scaled_sqrt(o + a * u * u + b * s * s);
    if vol.is_zero() {
        return T::zero();
    }
    if T::derivative_order() > 2 {
        let q = ScaledJetCoeff::from_f64(1.) / vol / vol;
        let one = T::one();
        return T::sum_products(&[
            (q, [omega, one, one]),
            (q, [alpha, x, x]),
            (q, [beta, prev, prev]),
        ])
        .sqrt()
            * vol.to_f64();
    }
    // For sigma = sqrt(V), sigma_ij = (V_ij/2 - sigma_i sigma_j)/sigma.
    let g = [
        ScaledJetCoeff::from_f64(0.5) / vol,
        u * u * 0.5 / vol,
        a * u / vol,
        s * s * 0.5 / vol,
        b * s / vol,
    ];
    T::lift_jet2_fn(
        &[omega, alpha, x, beta, prev],
        vol.to_f64(),
        |i| g[i],
        |i, j| {
            let half = match (i, j) {
                (1, 2) | (2, 1) => u,
                (3, 4) | (4, 3) => s,
                (2, 2) => return a * (o + b * s * s) / vol / vol / vol,
                (4, 4) => return b * (o + a * u * u) / vol / vol / vol,
                _ => ScaledJetCoeff::ZERO,
            };
            (half - g[i] * g[j]) / vol
        },
    )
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
    let floor = vol_floor.filter(|v| v.val() > 0.);
    let constant_vol = |sigma: T| {
        let standardized_residuals = if compute_residuals {
            series.iter().map(|&x| x / sigma).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        ensure_slice_finite(
            &standardized_residuals,
            &format!("{context_label}.standardized_residuals"),
        )?;
        Ok(DetailedFilteredSeries {
            scaled_series: series.to_vec(),
            standardized_residuals,
            historical_vols: vec![sigma; n],
            forecast_vol: sigma,
            raw_forecast_vol: sigma,
            forecast_floor_partial: T::zero(),
            sample_init_window: None,
            alpha: T::zero(),
            beta: T::zero(),
        })
    };
    let (omega, alpha, beta, sample_init_window) = match *filter {
        VolFilterSpec::Unfiltered => return constant_vol(T::one()),
        VolFilterSpec::Ewma {
            lambda,
            init_window,
        } => (
            T::zero(),
            T::one() - lambda,
            lambda,
            Some(init_window.min(n)),
        ),
        VolFilterSpec::Garch11 { omega, alpha, beta } => {
            let m = match garch_init_mode {
                GarchInitMode::SampleVariance { init_window } => Some(init_window.min(n)),
                GarchInitMode::UnconditionalVariance => None,
            };
            (omega, alpha, beta, m)
        }
    };
    let mut sigma = if let Some(m) = sample_init_window {
        let sample = &series[..m];
        let scale = sample.iter().fold(0.0_f64, |acc, x| acc.max(x.val().abs()));
        if scale == 0. {
            if let Some(v) = floor
                && series[m..].iter().all(|x| x.val() == 0.)
            {
                return constant_vol(v);
            }
            return Err(FhsMarginError::ZeroFilteredVolatility {
                context: format!("{context_label}: zero initial sample variance"),
            });
        }
        if m == 1 {
            sample[0].abs()
        } else {
            let sum = sample.iter().fold(T::zero(), |sum, &x| {
                let u = x / scale;
                sum + u * u
            });
            (sum / (m as f64)).sqrt() * scale
        }
    } else {
        omega.sqrt() / (T::one() - alpha - beta).sqrt()
    };
    let mut historical_vols = Vec::with_capacity(n);
    for (t, &x) in series.iter().enumerate() {
        if !sigma.all_lanes_finite() {
            return Err(FhsMarginError::NumericalFailure {
                context: format!("{context_label}: non-finite volatility at step {t}"),
            });
        }
        if sigma.val() <= 0. {
            return Err(FhsMarginError::ZeroFilteredVolatility {
                context: format!("{context_label}: non-positive volatility at step {t}"),
            });
        }
        historical_vols.push(sigma);
        let next = next_volatility(omega, alpha, x, beta, sigma);
        // Keep the EWMA fixed point and the stationary zero-ARCH case
        // exact. Even a one-ulp drift can split a tied group of scenarios.
        let fixed = if omega.val() == 0. {
            beta.val() == 1. || x.val().abs() == sigma.val()
        } else {
            sample_init_window.is_none() && alpha.val() == 0.
        };
        sigma = if fixed && next.val() != sigma.val() {
            T::from_f64(sigma.val()) + (next - next.val())
        } else {
            next
        };
    }
    ensure_finite(sigma, &format!("{context_label}.raw_forecast_vol"))?;
    if sigma.val() <= 0. {
        return Err(FhsMarginError::ZeroFilteredVolatility {
            context: format!("{context_label}: non-positive forecast volatility"),
        });
    }
    let (forecast_vol, forecast_floor_partial) = if let Some(f) = floor {
        let result = smooth_max_with_partials(sigma, f, vol_floor_smoothing_eps);
        (result.value, result.live_weight)
    } else {
        (sigma, T::one())
    };
    ensure_finite(forecast_vol, &format!("{context_label}.forecast_vol"))?;

    let mut scaled_series = Vec::with_capacity(n);
    let mut standardized_residuals = Vec::with_capacity(if compute_residuals { n } else { 0 });
    for (&x, &hist) in series.iter().zip(&historical_vols) {
        scaled_series.push(mul_ratio(x, forecast_vol, hist));
        if compute_residuals {
            standardized_residuals.push(x / hist);
        }
    }
    ensure_slice_finite(
        &standardized_residuals,
        &format!("{context_label}.standardized_residuals"),
    )?;
    ensure_slice_finite(&scaled_series, &format!("{context_label}.scaled_series"))?;
    Ok(DetailedFilteredSeries {
        scaled_series,
        standardized_residuals,
        historical_vols,
        forecast_vol,
        raw_forecast_vol: sigma,
        forecast_floor_partial,
        sample_init_window,
        alpha,
        beta,
    })
}

// Reverse sensitivities in log volatility coordinates. The carry between
// dates is beta * (sigma[t] / sigma[t+1])^2, which stays in [0,1].
fn portfolio_unit_gradient<T: Real>(
    returns: &[Vec<f64>],
    unit_losses: &[T],
    d: &DetailedFilteredSeries<T>,
    scenario_weights: &ScenarioWeights,
    unit_im: T,
) -> Vec<T> {
    let mut next = d.raw_forecast_vol;
    let mut adj = mul_ratio(unit_im, next, d.forecast_vol) * d.forecast_floor_partial;
    // Express each loss adjoint in that day's units before contracting
    // with returns. The unscaled derivative alone can overflow on a calm day.
    let scale: Vec<_> = returns
        .iter()
        .map(|row| {
            let s = row.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            if s == 0. || (1e-40..=1e40).contains(&s) {
                1.
            } else {
                s
            }
        })
        .collect();
    let mut l_bar = vec![T::zero(); returns.len()];
    // When the volatility is constant, project the signed returns before
    // scaling. Only a floor can leave sensitivity to the initial sample.
    let constant = d.alpha.val() == 0.
        && !d.alpha.has_nonzero_derivative_lanes()
        && (d.beta.val() == 1. || d.sample_init_window.is_none());
    if constant {
        adj -= unit_im;
    } else {
        for t in (0..returns.len()).rev() {
            let sigma = d.historical_vols[t];
            let w = scenario_weights.probabilities[t];
            let z = T::from_f64(scale[t]);
            let indirect = mul_ratio(mul_ratio(d.alpha, unit_losses[t], next), z, next) * adj;
            l_bar[t] = if w == 0. {
                indirect
            } else {
                indirect + scaled_mul_ratio(z, d.forecast_vol, sigma, ScaledJetCoeff::from_f64(w))
            };
            let carry = mul_ratio(mul_ratio(d.beta, sigma, next), sigma, next);
            adj = carry * adj - d.scaled_series[t] * w;
            next = sigma;
        }
    }
    if let Some(m) = d.sample_init_window {
        let wt = T::from_f64(1. / (m as f64));
        for t in 0..m {
            l_bar[t] += mul_ratio(
                mul_ratio(wt, unit_losses[t], next),
                T::from_f64(scale[t]),
                next,
            ) * adj;
        }
    }
    (0..returns[0].len())
        .map(|i| {
            let g = scenario_loss(&l_bar, |t| T::from_f64(returns[t][i] / scale[t]), None);
            if constant {
                let mean = scenario_average(scenario_weights, |t| returns[t][i]);
                g - mul_ratio(T::from_f64(mean), d.forecast_vol, d.raw_forecast_vol)
            } else {
                g
            }
        })
        .collect()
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

fn scenario_loss<T: Real>(
    positions: &[T],
    observation: impl Fn(usize) -> T,
    unit: Option<(&[T], T)>,
) -> T {
    let (scaled, norm) = unit.unwrap_or((positions, T::one()));
    let mut peak = 0_f64;
    let mut cash = 0.;
    let mut risk = norm.has_nonzero_derivative_lanes();
    for (i, &p) in scaled.iter().enumerate() {
        let r = observation(i);
        let term = p.val() * r.val();
        if term.abs() < f64::MIN_POSITIVE && positions[i].val() != 0. && r.val() != 0. {
            peak = f64::INFINITY;
        } else {
            peak = peak.max(term.abs());
        }
        cash -= term;
        risk |= positions[i].has_nonzero_derivative_lanes() || r.has_nonzero_derivative_lanes();
    }
    net_products(
        cash,
        peak,
        risk,
        norm,
        ScaledJetCoeff::from_f64(1.),
        positions
            .iter()
            .enumerate()
            .map(|(i, &p)| (-p, observation(i))),
    )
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
    order_weights: &OrderWeights,
    mpor_scale: f64,
    compute_allocations: bool,
) -> Result<RawMarginEval<T>, FhsMarginError> {
    let n = returns.len();
    if matches!(filter, VolFilterSpec::Unfiltered) {
        let mut raw = evaluate_unfiltered(
            returns,
            positions,
            order_weights,
            mpor_scale,
            compute_allocations,
        )?;
        let forecasts = match scaling_mode {
            FhsScalingMode::FactorLevel => n_factors,
            FhsScalingMode::PortfolioLevel => 1,
        };
        raw.forecast_volatilities.resize(forecasts, T::one());
        return Ok(raw);
    }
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

            let losses: Vec<_> = (0..n)
                .map(|t| scenario_loss(positions, |i| scaled_by_factor[i][t], None))
                .collect();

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
                scenario_weights: scenario_weights.probabilities,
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
                let forecast = vol_floor.unwrap_or_else(T::zero);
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
            // An EWMA volatility ratio cancels the position norm. Work in a
            // fixed unit N₀ and scale a floor F to F · ||p|| / N₀ instead.
            let ewma = matches!(filter, VolFilterSpec::Ewma { .. });
            let active_norm = sum_sq.sqrt();
            let unit_norm = if ewma {
                T::from_f64(active_norm.val())
            } else {
                active_norm
            };
            let norm = unit_norm * pos_scale;
            ensure_finite(norm, "PortfolioLevel.position_norm")?;
            let unit_pos: Vec<T> = scaled_pos.iter().map(|&u| u / unit_norm).collect();
            ensure_slice_finite(&unit_pos, "PortfolioLevel.unit_positions")?;

            let mut unit_losses = Vec::with_capacity(n);
            let mut max_abs_loss = 0.0_f64;
            for row in returns {
                let loss =
                    scenario_loss(positions, |i| T::from_f64(row[i]), Some((&unit_pos, norm)));
                max_abs_loss = max_abs_loss.max(loss.val().abs());
                unit_losses.push(loss);
            }
            if max_abs_loss == 0.0
                && !(matches!(filter, VolFilterSpec::Garch11 { .. })
                    && garch_init_mode == GarchInitMode::UnconditionalVariance)
            {
                return zero_portfolio_eval();
            }

            let floor = vol_floor.filter(|v| v.val() > 0.);
            let effective_floor = if ewma {
                floor.map(|v| v * (active_norm / unit_norm))
            } else {
                floor
            };
            let detailed = filter_variance_series_detailed(
                &unit_losses,
                filter,
                garch_init_mode,
                effective_floor,
                vol_floor_smoothing_eps,
                "portfolio_losses",
                false,
            )?;
            let (unit_im_1d, scenario_weights) =
                evaluate_l_estimator_with_tie_symmetry(&detailed.scaled_series, order_weights)?;
            let initial_margin = norm * unit_im_1d * mpor_scale;
            ensure_finite(initial_margin, "PortfolioLevel.initial_margin")?;

            // Report the volatility and floor partial in true unit-position
            // coordinates, preserving ties and binding-floor risk exactly.
            let (forecast, floor_slope) = if ewma {
                let sigma = detailed.raw_forecast_vol * (unit_norm / active_norm);
                if let Some(f) = floor {
                    let result = smooth_max_with_partials(sigma, f, vol_floor_smoothing_eps);
                    (result.value, result.floor_weight)
                } else {
                    (sigma, T::zero())
                }
            } else {
                (detailed.forecast_vol, T::zero())
            };
            ensure_finite(forecast, "PortfolioLevel.forecast_vol")?;

            let (marginal_im, euler_allocations) = if compute_allocations {
                let mut marginal = portfolio_unit_gradient(
                    returns,
                    &unit_losses,
                    &detailed,
                    &scenario_weights,
                    unit_im_1d,
                );
                let radial = if ewma {
                    // d(F · ||p|| / N₀)/dp_i = F · p_i / (N₀ · ||p||).
                    floor.map_or_else(T::zero, |f| {
                        unit_im_1d
                            * (f / detailed.forecast_vol)
                            * floor_slope
                            * (unit_norm / active_norm)
                    })
                } else {
                    // GARCH keeps the full derivative of ||p|| · g(p / ||p||).
                    let mut dot = OrderedRiskSum::default();
                    for (&up, &gi) in unit_pos.iter().zip(&marginal) {
                        dot.add(up * gi);
                    }
                    unit_im_1d - dot.value()
                };
                for (&up, gi) in unit_pos.iter().zip(&mut marginal) {
                    *gi = (*gi + up * radial) * mpor_scale;
                }
                ensure_slice_finite(&marginal, "PortfolioLevel.marginal_im")?;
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
                forecast_volatilities: vec![forecast],
                scenario_weights: scenario_weights.probabilities,
            })
        }
    }
}

/// Shared by degenerate portfolios, stressed scenarios and lookback floors.
fn evaluate_unfiltered<T: Real>(
    returns: &[Vec<f64>],
    positions: &[T],
    order_weights: &OrderWeights,
    mpor_scale: f64,
    compute_allocations: bool,
) -> Result<RawMarginEval<T>, FhsMarginError> {
    let losses: Vec<_> = returns
        .iter()
        .map(|row| scenario_loss(positions, |i| T::from_f64(row[i]), None))
        .collect();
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
        scenario_weights: scenario_weights.probabilities,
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
/// From a non-positive baseline a flat margin has zero increase and a
/// nonzero change has the infinity of its sign.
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
        } else if m0 == m1 {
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
    let mut mean = AntitheticMean::new(false);
    for &m in margins {
        if m < min_margin {
            min_margin = m;
        }
        if m > max_margin {
            max_margin = m;
        }
        mean.push(m);
    }
    let average_margin = mean
        .finish()
        .map_err(|e| FhsMarginError::NumericalFailure {
            context: format!("mean margin: {e}"),
        })?;
    let peak_to_trough_ratio = if min_margin > 0.0 {
        max_margin / min_margin
    } else if min_margin == max_margin {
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
    let future = &returns[window..];
    if !mpor_days.is_finite() || mpor_days <= 0.0 || mpor_days > future.len() as f64 {
        return Vec::new();
    }
    let full = mpor_days.floor() as usize;
    let fraction = mpor_days - full as f64;
    let span = mpor_days.ceil() as usize;
    let daily: Vec<_> = future
        .iter()
        .map(|row| scenario_loss(positions, |i| T::from_f64(row[i]), None))
        .collect();
    daily
        .windows(span)
        .map(|days| {
            let mut total = OrderedRiskSum::default();
            for &x in &days[..full] {
                total.add(x);
            }
            if fraction > 0. {
                total.add(days[full] * fraction);
            }
            total.value()
        })
        .collect()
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

            let (apc_im, apc_addon, stressed_or_floor, marginal_im, euler_allocations) = match &self
                .config
                .apc_tool
            {
                ApcTool::None => (
                    raw.initial_margin,
                    T::zero(),
                    None,
                    raw.marginal_im,
                    raw.euler_allocations.clone(),
                ),
                ApcTool::MarginBuffer { buffer_fraction } => {
                    let b = *buffer_fraction;
                    let pos_raw = raw.initial_margin.max_val(T::zero());
                    let addon = b * pos_raw;
                    let apc = raw.initial_margin + addon;
                    let mult = if raw.initial_margin.val() >= 0.0 {
                        T::one() + b
                    } else {
                        T::one()
                    };
                    let marginal: Vec<T> = raw.marginal_im.iter().map(|&m| m * mult).collect();
                    let allocs: Vec<T> = raw.euler_allocations.iter().map(|&a| a * mult).collect();
                    (apc, addon, None, marginal, allocs)
                }
                ApcTool::StressedWeight {
                    stressed_weight,
                    stressed_returns,
                } => {
                    let aux =
                        self.evaluate_auxiliary(stressed_returns, positions, mpor_scale, true)?;
                    let im_s = aux.initial_margin;
                    let ws = *stressed_weight;
                    let apc = blend(raw.initial_margin, im_s, ws);
                    let one = ScaledJetCoeff::from_f64(1.);
                    let addon =
                        T::sum_products(&[(one, [ws, im_s]), (-one, [ws, raw.initial_margin])]);
                    let marginal: Vec<T> = raw
                        .marginal_im
                        .iter()
                        .zip(aux.marginal_im.iter())
                        .map(|(&ml, &ms)| blend(ml, ms, ws))
                        .collect();
                    let allocs: Vec<T> = raw
                        .euler_allocations
                        .iter()
                        .zip(aux.euler_allocations.iter())
                        .map(|(&al, &as_)| blend(al, as_, ws))
                        .collect();
                    (apc, addon, Some(im_s), marginal, allocs)
                }
                ApcTool::LookbackFloor {
                    lookback_returns,
                    floor_smoothing_eps,
                } => {
                    let aux =
                        self.evaluate_auxiliary(lookback_returns, positions, mpor_scale, true)?;
                    let im_10y = aux.initial_margin;
                    let floor =
                        smooth_max_with_partials(raw.initial_margin, im_10y, *floor_smoothing_eps);
                    let marginal: Vec<T> = raw
                        .marginal_im
                        .iter()
                        .zip(aux.marginal_im.iter())
                        .map(|(&ml, &mf)| floor.live_weight * ml + floor.floor_weight * mf)
                        .collect();
                    let allocs: Vec<T> = raw
                        .euler_allocations
                        .iter()
                        .zip(aux.euler_allocations.iter())
                        .map(|(&al, &af)| floor.live_weight * al + floor.floor_weight * af)
                        .collect();
                    (floor.value, floor.addon, Some(im_10y), marginal, allocs)
                }
            };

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
    /// The caller supplies one fixed stress or lookback sample as of the first
    /// margin date. The model cannot infer publication dates for that sample.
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
            let mut prev_raw = 0.;
            let mut prev_posted = T::zero();
            let mut ema_raw = 0.;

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
                        if k == 0 || m.val() <= 0. {
                            cur_buf = b;
                            buf_fill = 1.;
                        } else {
                            let above_baseline =
                                m.val() > ema_raw * (1.0 + dyn_cfg.exhaustion_trigger);
                            if above_baseline && m.val() > prev_raw {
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
                                    if m.val() < prev_raw {
                                        let cap = cur_buf.max_val(prev_posted / m - T::one());
                                        cur_buf = target.min_val(cap).max_val(T::zero());
                                    } else {
                                        cur_buf = target;
                                    }
                                }
                            }
                        }
                        // The trailing baseline and previous raw margin only
                        // choose a branch. Keep their history off the AD tape.
                        let decay = dyn_cfg.baseline_ema_decay;
                        ema_raw = if k == 0 {
                            m.val()
                        } else {
                            ema_raw * decay + m.val() * (1. - decay)
                        };
                        prev_raw = m.val();
                        prev_posted = m + cur_buf * m.max_val(T::zero());
                        (prev_posted, cur_buf)
                    }
                    ApcTool::StressedWeight {
                        stressed_weight, ..
                    } => {
                        let im_s = static_aux_im.unwrap();
                        let ws = *stressed_weight;
                        (blend(m, im_s, ws), T::zero())
                    }
                    ApcTool::LookbackFloor {
                        floor_smoothing_eps,
                        ..
                    } => {
                        let im_10y = static_aux_im.unwrap();
                        let floored = smooth_max_with_partials(m, im_10y, *floor_smoothing_eps);
                        (floored.value, T::zero())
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
