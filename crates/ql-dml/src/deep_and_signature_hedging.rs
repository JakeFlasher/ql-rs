//! Deep hedging and path-signature optimization with transaction costs and
//! optimized certainty equivalent (OCE) objectives.
//!
//! The discrete-time trading model draws on [Buehler et al.](https://arxiv.org/abs/1802.03042)
//! and [Bank, Dolinsky and Gökay](https://arxiv.org/abs/1411.1229). It supports
//! smooth proportional costs, quadratic market impact, optional terminal
//! liquidation and smooth position limits. See [`OceRiskMeasure`] for the
//! objectives and their convexity assumptions.
//!
//! - [`SignatureHedgingEngine`]: time-augmented truncated Chen
//!   signature and Lyndon log-signature policies, solved via safeguarded damped Newton / L-BFGS
//!   with centered SVD-guarded
//!   optimality-Hessian IFT wrapped in `TapeScope::rollback_on_err`.
//! - [`DeepHedgingMlpEngine`]: semi-recurrent MLP policies trained via Adam / L-BFGS
//!   using 8-lane `ArenaTape<F64x8>` (`SimdTapeScope`, `TapeVar8`) prefix-checkpointed
//!   backpropagation, with analytical BSM / Leland modified-volatility and
//!   Whalley--Wilmott no-trade band benchmarks.

mod convex_solver;
mod deep_mlp;
mod signature_ift;

use convex_solver::{
    ConvexSignatureProblem, smooth_cvar_eta_ulp_floor, smooth_cvar_loss_scale,
    solve_convex_signature_problem,
};
pub use deep_mlp::{
    DeepHedgingMlp, DeepHedgingMlpConfig, DeepHedgingMlpEngine, DeepHedgingMlpReport,
    DeepHedgingOptimizer, MlpActivation,
};
pub use signature_ift::{
    IftPayoffKind, IftRiskKind, SignatureHedgingIftReport, SignatureHedgingIftSpec,
    try_solve_signature_hedging_ift,
};

use nalgebra::DMatrix;
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_math::{
    PhiloxRng,
    ou_moments::{decay_moment2, log_ratio},
    sample_moments::AntitheticMean,
};
use ql_mc::{
    LyndonBasis, compute_path_signatures_real, signature_dimension, simulate_rough_bergomi,
};
use thiserror::Error;

/// Errors returned by deep hedging, path-signature hedging, and optimality-IFT routines.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum DeepHedgingError {
    #[error("invalid hedging input: {0}")]
    InvalidInput(String),
    #[error("dimension mismatch in {context}: expected {expected}, got {actual}")]
    DimensionMismatch {
        expected: usize,
        actual: usize,
        context: &'static str,
    },
    #[error("non-finite value encountered in {0}")]
    NonFinite(&'static str),
    #[error("signature feature construction failed: {0}")]
    SignatureError(String),
    #[error("hedging optimization failed: {0}")]
    OptimizationFailed(String),
    #[error("implicit differentiation Hessian is singular or ill-conditioned: {0}")]
    SingularIftHessian(String),
}

/// Minimum positive smoothing width ensuring `eps^3` and `1 / eps^3` stay normal in binary64.
const MIN_SMOOTHING_WIDTH: f64 = 1e-100;

#[inline]
fn invalid(msg: impl Into<String>) -> DeepHedgingError {
    DeepHedgingError::InvalidInput(msg.into())
}

#[inline]
fn dim_err(expected: usize, actual: usize, context: &'static str) -> DeepHedgingError {
    DeepHedgingError::DimensionMismatch {
        expected,
        actual,
        context,
    }
}

// ---------------------------------------------------------------------------
// Core Market, Friction, Payoff, and OCE Risk Specifications
// ---------------------------------------------------------------------------

/// Basis on which proportional transaction costs are charged per unit of traded volume.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum ProportionalCostBasis {
    /// Price-scaled proportional cost $c_{\text{prop}, i} S_{t_k, i} \phi_\varepsilon(\Delta \delta_{k,i})$
    /// (Buehler et al. 2019 / Leland 1985 dimensionless one-way half-spread).
    #[default]
    Notional,
    /// Per-share fixed proportional cost $c_{\text{prop}, i} \phi_\varepsilon(\Delta \delta_{k,i})$.
    PerShare,
}

/// Market friction, terminal settlement, and position-limit specification.
#[derive(Clone, Debug, PartialEq)]
pub struct FrictionConfig {
    /// Per-asset proportional transaction cost rates $c_{\text{prop}} \in \mathbb{R}_{\ge 0}^d$.
    pub proportional_costs: Vec<f64>,
    /// Optional symmetric PSD quadratic impact matrix $\Lambda_{\text{quad}} \in \mathbb{R}^{d \times d}$ (empty = zero).
    pub quadratic_impact: Vec<Vec<f64>>,
    /// Hyperbolic smoothing width $\varepsilon > 0$ for $\sqrt{(\Delta \delta)^2 + \varepsilon^2} - \varepsilon$.
    pub smoothing_eps: f64,
    /// Whether proportional costs scale with spot (`Notional`) or share count (`PerShare`).
    pub cost_basis: ProportionalCostBasis,
    /// If `true`, liquidate $\delta_M = 0$ at $t_M$; if `false`, cash-settled hold ($\delta_M = \delta_{M-1}$).
    pub terminal_liquidation: bool,
    /// Optional per-asset smooth box limits $|\delta_{k,i}| \le \bar{\delta}_i$ ($\bar{\delta}_i > 0$).
    pub position_limits: Option<Vec<f64>>,
    /// Smooth convex soft-box penalty weight $\kappa_{\text{box}} \ge 0$ for `SignatureHedgingEngine`.
    pub box_penalty_weight: f64,
    /// Smoothing width $\eta_{\text{box}} > 0$ for the soft-box penalty.
    pub box_penalty_smoothing: f64,
}

impl FrictionConfig {
    /// Frictionless market with $d$ assets, no costs, and no position limits.
    pub fn frictionless(asset_dim: usize) -> Self {
        Self {
            proportional_costs: vec![0.0; asset_dim],
            quadratic_impact: Vec::new(),
            smoothing_eps: 1e-4,
            cost_basis: ProportionalCostBasis::Notional,
            terminal_liquidation: false,
            position_limits: None,
            box_penalty_weight: 50.0,
            box_penalty_smoothing: 0.02,
        }
    }

    /// Proportional transaction cost configuration with terminal liquidation enabled.
    pub fn proportional(proportional_costs: Vec<f64>, cost_basis: ProportionalCostBasis) -> Self {
        Self {
            proportional_costs,
            quadratic_impact: Vec::new(),
            smoothing_eps: 1e-4,
            cost_basis,
            terminal_liquidation: true,
            position_limits: None,
            box_penalty_weight: 50.0,
            box_penalty_smoothing: 0.02,
        }
    }

    /// Validate friction parameters against `asset_dim`.
    pub fn validate(&self, asset_dim: usize) -> Result<(), DeepHedgingError> {
        if asset_dim == 0 {
            return Err(invalid("asset dimension must be >= 1"));
        }
        if self.proportional_costs.len() != asset_dim {
            return Err(dim_err(
                asset_dim,
                self.proportional_costs.len(),
                "proportional_costs",
            ));
        }
        if self
            .proportional_costs
            .iter()
            .any(|&c| !c.is_finite() || c < 0.0)
        {
            return Err(invalid("proportional_costs must be finite and >= 0"));
        }
        if !self.smoothing_eps.is_finite() || self.smoothing_eps < MIN_SMOOTHING_WIDTH {
            return Err(invalid("smoothing_eps must be finite and >= 1e-100"));
        }
        if !self.quadratic_impact.is_empty() {
            if self.quadratic_impact.len() != asset_dim
                || self.quadratic_impact.iter().any(|r| r.len() != asset_dim)
            {
                return Err(dim_err(
                    asset_dim,
                    self.quadratic_impact.len(),
                    "quadratic_impact",
                ));
            }
            if self
                .quadratic_impact
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
            {
                return Err(DeepHedgingError::NonFinite("quadratic_impact"));
            }
            // Validate the same matrix the pathwise derivatives use, in normalized units.
            ql_math::covariance_factors(&self.quadratic_impact, true).map_err(
                |error| match error {
                    ql_math::CovarianceError::InvalidMatrix => {
                        invalid("quadratic_impact matrix must be symmetric")
                    }
                    _ => invalid("quadratic_impact matrix must be positive semi-definite"),
                },
            )?;
        }
        if let Some(limits) = &self.position_limits {
            if limits.len() != asset_dim {
                return Err(dim_err(asset_dim, limits.len(), "position_limits"));
            }
            if limits.iter().any(|&b| !b.is_finite() || b <= 0.0) {
                return Err(invalid("position_limits must be finite and > 0"));
            }
            if !self.box_penalty_weight.is_finite() || self.box_penalty_weight < 0.0 {
                return Err(invalid("box_penalty_weight must be finite and >= 0"));
            }
            if !self.box_penalty_smoothing.is_finite()
                || self.box_penalty_smoothing < MIN_SMOOTHING_WIDTH
            {
                return Err(invalid(
                    "box_penalty_smoothing must be finite and >= 1e-100",
                ));
            }
        }
        Ok(())
    }

    #[inline]
    fn has_quadratic(&self) -> bool {
        !self.quadratic_impact.is_empty()
    }

    // Charge ½ df uᵀ Q u. Keep the existing row-wise solver reduction
    // and the reporting reduction. Expand the products only near an offset.
    fn accrue_impact(
        &self,
        trade: &[f64],
        df: f64,
        cash: &mut f64,
        slope: &mut [f64],
    ) -> Result<(), DeepHedgingError> {
        let mut total = 0.0;
        let mut gross = 0.0;
        let mut value = *cash;
        let mut expand = false;
        for (i, row) in self.quadratic_impact.iter().enumerate() {
            let mut net = 0.0;
            let mut abs = 0.0;
            for (&q, &x) in row.iter().zip(trade) {
                let term = if slope.is_empty() {
                    trade[i] * q * x
                } else {
                    df * q * x
                };
                net += term;
                abs += term.abs();
                expand |= !term.is_normal()
                    && q != 0.0
                    && x != 0.0
                    && (trade[i] != 0.0 || !slope.is_empty());
            }
            expand |= abs > 0.0 && net.abs() <= 1e-4 * abs;
            if slope.is_empty() {
                total += net;
                gross += abs;
            } else {
                slope[i] = net;
                let v = 0.5 * trade[i] * net;
                value += v;
                total += v;
                gross += 0.5 * trade[i].abs() * abs;
            }
        }
        if slope.is_empty() {
            value += 0.5 * df * total;
        }
        if expand || !value.is_finite() || (gross > 0.0 && total <= 1e-4 * gross) {
            let scale = Wide::from_f64(df);
            let mut terms = Vec::with_capacity(trade.len() * trade.len());
            let mut row_terms = Vec::with_capacity(trade.len());
            for (i, row) in self.quadratic_impact.iter().enumerate() {
                row_terms.clear();
                for (&q, &x) in row.iter().zip(trade) {
                    terms.push((scale * 0.5, [trade[i], q, x]));
                    if !slope.is_empty() {
                        row_terms.push((scale, [q, x]));
                    }
                }
                if !slope.is_empty() {
                    slope[i] = f64::sum_products(&row_terms);
                }
            }
            let cost = f64::sum_products(&terms);
            if cost < 0.0 {
                return Err(invalid("negative quadratic transaction cost"));
            }
            value = *cash + cost;
        }
        *cash = value;
        Ok(())
    }

    #[inline]
    fn prop_scale(&self, asset: usize, spot: f64, df: f64) -> f64 {
        let c = self.proportional_costs[asset];
        match self.cost_basis {
            ProportionalCostBasis::Notional => df * c * spot,
            ProportionalCostBasis::PerShare => df * c,
        }
    }
}

/// Optimized certainty equivalent (OCE) objective
/// $\rho(X) = \inf_{w \in \mathbb{R}} \{ w + \mathbb{E}[v(-X - w)] \}$ applied to $X = W_T - Z_T$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum OceRiskMeasure {
    /// Entropic risk $\rho_\gamma(X) = \frac{1}{\gamma} \ln \mathbb{E}[e^{-\gamma X}]$ ($\gamma > 0$).
    Entropic { risk_aversion: f64 },
    /// Smooth Rockafellar--Uryasev CVaR $v_\alpha(u) = \frac{1}{1-\alpha}\text{softplus}_\eta(u)$ ($\alpha \in (0, 1)$, $\eta > 0$).
    SmoothCvar { alpha: f64, smoothing_eta: f64 },
    /// Cash-normalized Quadratic Mean--Variance / MSE OCE: $v(u) = u + \frac{\lambda}{2} u^2$ ($\lambda > 0$),
    /// yielding $w^* = \mathbb{E}[Z_T - W_T]$ and $\rho(W_T - Z_T) = \mathbb{E}[Z_T - W_T] + \frac{\lambda}{2}\operatorname{Var}(Z_T - W_T)$.
    /// The quadratic loss is nonmonotone for $u < -1/\lambda$. The objective
    /// is convex for affine path losses, but nonlinear frictions can break convexity.
    QuadraticMse { variance_weight: f64 },
}

impl OceRiskMeasure {
    pub fn validate(self) -> Result<(), DeepHedgingError> {
        match self {
            Self::Entropic { risk_aversion }
                if !risk_aversion.is_finite() || risk_aversion <= 0.0 =>
            {
                Err(invalid("Entropic risk_aversion must be finite and > 0"))
            }
            Self::SmoothCvar {
                alpha,
                smoothing_eta,
            } if !alpha.is_finite()
                || alpha <= 0.0
                || alpha >= 1.0
                || !smoothing_eta.is_finite()
                || smoothing_eta < MIN_SMOOTHING_WIDTH =>
            {
                Err(invalid(
                    "SmoothCvar requires alpha in (0, 1) and smoothing_eta >= 1e-100",
                ))
            }
            Self::QuadraticMse { variance_weight }
                if !variance_weight.is_finite() || variance_weight <= 0.0 =>
            {
                Err(invalid(
                    "QuadraticMse variance_weight must be finite and > 0",
                ))
            }
            _ => Ok(()),
        }
    }

    /// Exact OCE risk of zero wealth $\rho(0) = \inf_{w \in \mathbb{R}} \{ w + v(-w) \}$.
    ///
    /// Returns `0.0` for [`OceRiskMeasure::Entropic`] and [`OceRiskMeasure::QuadraticMse`], and
    /// $\frac{\eta}{1 - \alpha}\bigl(-\alpha \ln \alpha - (1 - \alpha)\ln(1 - \alpha)\bigr)$
    /// for [`OceRiskMeasure::SmoothCvar`].
    pub fn zero_wealth_risk(self) -> f64 {
        match self {
            Self::Entropic { .. } | Self::QuadraticMse { .. } => 0.0,
            Self::SmoothCvar {
                alpha,
                smoothing_eta,
            } => {
                let tail = 1.0 - alpha;
                let entropy = -alpha * alpha.ln() - tail * (-alpha).ln_1p();
                let scale = smoothing_eta / tail;
                if scale.is_finite() {
                    scale * entropy
                } else {
                    smoothing_eta * (entropy / tail)
                }
            }
        }
    }

    #[inline]
    fn zero_wealth_shift_w(self) -> f64 {
        match self {
            Self::Entropic { .. } | Self::QuadraticMse { .. } => 0.0,
            Self::SmoothCvar {
                alpha,
                smoothing_eta,
            } => smoothing_eta * (alpha / (1.0 - alpha)).ln(),
        }
    }
}

/// Zero-liability baseline convention for indifference pricing $p = \rho(W_T^* - Z_T) - \rho(W_T^{(0)})$.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum IndifferenceBaselineMode {
    /// Optimize $\rho(W_T^{(0)*}) = \inf_\delta \rho(W_T(\delta))$ (Buehler et al. 2019 Eq. 3.2).
    #[default]
    OptimalTrading,
    /// Passive zero-hedge baseline $\delta^{(0)} \equiv 0$ with vacuum risk $\rho(0)$
    /// ($0$ for `Entropic`/`QuadraticMse`, $\frac{\eta H_2(\alpha)}{1 - \alpha}$ for `SmoothCvar`).
    ZeroHedge,
}

/// Contingent terminal liability $Z_T$ on discrete paths $S_{t_0:t_M} \in \mathbb{R}^{(M+1) \times d}$.
#[derive(Clone, Debug, PartialEq)]
pub enum HedgingPayoff {
    /// European call $(S_{T, i} - K)^+$.
    EuropeanCall { strike: f64, asset_index: usize },
    /// European put $(K - S_{T, i})^+$.
    EuropeanPut { strike: f64, asset_index: usize },
    /// Arithmetic basket call $(\sum_{i=0}^{d-1} w_i S_{T, i} - K)^+$.
    BasketCall { strike: f64, weights: Vec<f64> },
    /// Discrete arithmetic Asian call $(\frac{1}{N_{\text{obs}}}\sum_k S_{t_k, i} - K)^+$.
    AsianCall {
        strike: f64,
        asset_index: usize,
        include_initial: bool,
    },
    /// Discrete up-and-out barrier call $(S_{T, i} - K)^+ \mathbf{1}_{\max_k S_{t_k, i} < B}$.
    BarrierUpOutCall {
        strike: f64,
        barrier: f64,
        asset_index: usize,
    },
}

#[inline]
fn smooth_pos_real<T: Real>(x: T, eps: f64) -> T {
    // At an exact unsmoothed tie the hedging policy retains the active spot.
    if eps <= 0. {
        x.max_val(T::zero())
    } else {
        ql_ad::smooth_positive_part(x, eps).0
    }
}

fn asian_average<T: Real>(path: impl ExactSizeIterator<Item = T> + Clone) -> T {
    let n = path.len() as f64;
    let bound = f64::MAX / n;
    if path.clone().any(|x| x.val().abs() >= bound) {
        let scale = path.len().next_power_of_two() as f64;
        path.fold(T::zero(), |sum, x| sum + x / scale) / (n / scale)
    } else {
        path.fold(T::zero(), |sum, x| sum + x) / n
    }
}

impl HedgingPayoff {
    pub fn validate(&self, asset_dim: usize) -> Result<(), DeepHedgingError> {
        let (asset_index, context) = match self {
            Self::EuropeanCall {
                strike,
                asset_index,
            }
            | Self::EuropeanPut {
                strike,
                asset_index,
            }
            | Self::AsianCall {
                strike,
                asset_index,
                ..
            } => {
                if !strike.is_finite() || *strike < 0.0 {
                    return Err(invalid("payoff strike must be finite and >= 0"));
                }
                (*asset_index, "HedgingPayoff::asset_index")
            }
            Self::BasketCall { strike, weights } => {
                if !strike.is_finite() || *strike < 0.0 {
                    return Err(invalid("BasketCall strike must be finite and >= 0"));
                }
                if weights.len() != asset_dim {
                    return Err(dim_err(asset_dim, weights.len(), "BasketCall::weights"));
                }
                if weights.iter().any(|w| !w.is_finite()) {
                    return Err(DeepHedgingError::NonFinite("BasketCall weights"));
                }
                return Ok(());
            }
            Self::BarrierUpOutCall {
                strike,
                barrier,
                asset_index,
            } => {
                if !strike.is_finite() || *strike < 0.0 || !barrier.is_finite() || *barrier <= 0.0 {
                    return Err(invalid(
                        "BarrierUpOutCall requires strike >= 0 and barrier > 0",
                    ));
                }
                (*asset_index, "BarrierUpOutCall::asset_index")
            }
        };
        if asset_index >= asset_dim {
            return Err(dim_err(asset_dim, asset_index.saturating_add(1), context));
        }
        Ok(())
    }

    /// Reference strike for log-moneyness normalization.
    pub fn reference_strike(&self) -> f64 {
        match self {
            Self::EuropeanCall { strike, .. }
            | Self::EuropeanPut { strike, .. }
            | Self::AsianCall { strike, .. }
            | Self::BarrierUpOutCall { strike, .. } => *strike,
            Self::BasketCall { strike, weights } => {
                let w_sum: f64 = weights.iter().map(|w| w.abs()).sum();
                if w_sum > 1e-12 {
                    *strike / w_sum
                } else {
                    *strike
                }
            }
        }
    }

    /// Evaluate terminal payoff $Z_T$ along a single path `path[0..=M][0..d]`.
    pub fn evaluate_path(
        &self,
        path: &[Vec<f64>],
        smoothing_eps: f64,
    ) -> Result<f64, DeepHedgingError> {
        if !smoothing_eps.is_finite()
            || smoothing_eps < 0.0
            || (smoothing_eps > 0.0 && smoothing_eps < MIN_SMOOTHING_WIDTH)
        {
            return Err(invalid(
                "payoff smoothing_eps must be 0 or finite >= 1e-100",
            ));
        }
        if path.is_empty() {
            return Err(invalid("payoff path must not be empty"));
        }
        let d = path[0].len();
        self.validate(d)?;
        for step in path {
            if step.len() != d {
                return Err(dim_err(d, step.len(), "HedgingPayoff::evaluate_path step"));
            }
            if step.iter().any(|v| !v.is_finite()) {
                return Err(DeepHedgingError::NonFinite("payoff path spot"));
            }
        }
        self.evaluate_valid_path(path, smoothing_eps)
    }

    fn evaluate_valid_path(
        &self,
        path: &[Vec<f64>],
        smoothing_eps: f64,
    ) -> Result<f64, DeepHedgingError> {
        let last = &path[path.len() - 1];
        let val = match self {
            Self::EuropeanCall {
                strike,
                asset_index,
            } => smooth_pos_real(last[*asset_index] - *strike, smoothing_eps),
            Self::EuropeanPut {
                strike,
                asset_index,
            } => smooth_pos_real(*strike - last[*asset_index], smoothing_eps),
            Self::BasketCall { strike, weights } => {
                let mut gross = 0.0;
                let b: f64 = last
                    .iter()
                    .zip(weights)
                    .map(|(&s, &w)| {
                        let term = s * w;
                        gross += term.abs();
                        term
                    })
                    .sum();
                let mut gap = b - *strike;
                if !gross.is_finite() || gap.abs() <= f64::EPSILON.sqrt() * gross {
                    // Both offsets between legs and the final strike enter before rounding.
                    let terms: Vec<_> = last
                        .iter()
                        .zip(weights)
                        .map(|(&s, &w)| (Wide::from_f64(w), [s]))
                        .chain([(Wide::from_f64(-1.0), [*strike])])
                        .collect();
                    gap = f64::sum_products(&terms);
                }
                smooth_pos_real(gap, smoothing_eps)
            }
            Self::AsianCall {
                strike,
                asset_index,
                include_initial,
            } => {
                let start = usize::from(!*include_initial).min(path.len() - 1);
                let sl = &path[start..];
                let avg = asian_average(sl.iter().map(|s| s[*asset_index]));
                smooth_pos_real(avg - *strike, smoothing_eps)
            }
            Self::BarrierUpOutCall {
                strike,
                barrier,
                asset_index,
            } => {
                if path.iter().any(|s| s[*asset_index] >= *barrier) {
                    0.0
                } else {
                    smooth_pos_real(last[*asset_index] - *strike, smoothing_eps)
                }
            }
        };
        if !val.is_finite() {
            return Err(DeepHedgingError::NonFinite("payoff evaluation"));
        }
        Ok(val)
    }
}

// ---------------------------------------------------------------------------
// Scenario Path Batch & Market Simulators (GBM, Heston, Rough Bergomi)
// ---------------------------------------------------------------------------

/// Batch of discrete hedging trajectories on a common rebalancing grid $0 = t_0 < \dots < t_M = T$.
#[derive(Clone, Debug, PartialEq)]
pub struct HedgingPathBatch {
    pub times: Vec<f64>,
    /// Spot paths indexed as `[path][step][asset]` ($N \times (M + 1) \times d$).
    pub spots: Vec<Vec<Vec<f64>>>,
    /// Optional stochastic variance paths `[path][step][var_dim]`.
    pub variances: Option<Vec<Vec<Vec<f64>>>>,
    pub risk_free_rate: f64,
    /// Continuous yields. Settle the interval's reinvested dividends in cash
    /// at the closing spot, so the traded share count is unchanged.
    pub dividend_yields: Vec<f64>,
    pub antithetic: bool,
}

impl HedgingPathBatch {
    /// Construct a batch from caller-supplied scenario paths with zero dividend yields.
    pub fn from_paths(
        times: Vec<f64>,
        spots: Vec<Vec<Vec<f64>>>,
        risk_free_rate: f64,
    ) -> Result<Self, DeepHedgingError> {
        let d = spots
            .first()
            .and_then(|p| p.first())
            .map(Vec::len)
            .unwrap_or(0);
        Self {
            times,
            spots,
            variances: None,
            risk_free_rate,
            dividend_yields: vec![0.0; d],
            antithetic: false,
        }
        .validated()
    }

    fn validated(self) -> Result<Self, DeepHedgingError> {
        self.validate()?;
        Ok(self)
    }

    /// Validate grid monotonicity, dimensions, positivity of spots, and finiteness.
    /// Returns `(n_paths, n_steps, asset_dim)`.
    pub fn validate(&self) -> Result<(usize, usize, usize), DeepHedgingError> {
        if self.times.len() < 2
            || !self.times.iter().all(|t| t.is_finite())
            || !self.times.windows(2).all(|w| w[1] > w[0])
        {
            return Err(invalid(
                "times must have length >= 2 and be finite and strictly increasing",
            ));
        }
        if !(self.times[self.times.len() - 1] - self.times[0]).is_finite() {
            return Err(DeepHedgingError::NonFinite("hedging time span"));
        }
        if !self.risk_free_rate.is_finite() {
            return Err(DeepHedgingError::NonFinite("risk_free_rate"));
        }
        let n_paths = self.spots.len();
        if n_paths < 2 {
            return Err(invalid("HedgingPathBatch requires at least 2 paths"));
        }
        let n_steps = self.times.len() - 1;
        let d = self.spots[0].first().map(Vec::len).unwrap_or(0);
        if d == 0 {
            return Err(invalid("asset_dim must be >= 1"));
        }
        if self.dividend_yields.len() != d {
            return Err(dim_err(d, self.dividend_yields.len(), "dividend_yields"));
        }
        if self.dividend_yields.iter().any(|q| !q.is_finite()) {
            return Err(DeepHedgingError::NonFinite("dividend_yields"));
        }
        for path in &self.spots {
            if path.len() != n_steps + 1 {
                return Err(dim_err(n_steps + 1, path.len(), "spots steps"));
            }
            for step in path {
                if step.len() != d {
                    return Err(dim_err(d, step.len(), "spots asset_dim"));
                }
                if step.iter().any(|&s| !s.is_finite() || s <= 0.0) {
                    return Err(invalid("all spot prices must be finite and > 0"));
                }
            }
        }
        if let Some(vars) = &self.variances {
            if vars.len() != n_paths {
                return Err(dim_err(n_paths, vars.len(), "variances paths"));
            }
            let vd = vars[0].first().map(Vec::len).unwrap_or(0);
            if vd == 0 {
                return Err(invalid("variances channel dim must be >= 1"));
            }
            for vp in vars {
                if vp.len() != n_steps + 1 {
                    return Err(dim_err(n_steps + 1, vp.len(), "variances steps"));
                }
                for vs in vp {
                    if vs.len() != vd {
                        return Err(dim_err(vd, vs.len(), "variances channel dim"));
                    }
                    if vs.iter().any(|v| !v.is_finite()) {
                        return Err(DeepHedgingError::NonFinite("variances"));
                    }
                }
            }
        }
        Ok((n_paths, n_steps, d))
    }

    pub fn evaluate_payoff(&self, payoff: &HedgingPayoff) -> Result<Vec<f64>, DeepHedgingError> {
        let (_, _, d) = self.validate()?;
        payoff.validate(d)?;
        self.spots
            .iter()
            .map(|path| payoff.evaluate_valid_path(path, 0.0))
            .collect()
    }

    pub fn evaluate_custom_payoff<F: Fn(&[Vec<f64>]) -> f64>(
        &self,
        payoff_fn: F,
    ) -> Result<Vec<f64>, DeepHedgingError> {
        let (n_paths, _, _) = self.validate()?;
        let mut out = Vec::with_capacity(n_paths);
        for path in &self.spots {
            let z = payoff_fn(path);
            if !z.is_finite() {
                return Err(DeepHedgingError::NonFinite("custom payoff"));
            }
            out.push(z);
        }
        Ok(out)
    }

    fn discounted_increments_and_dfs(&self) -> (Vec<f64>, Vec<Vec<Vec<f64>>>) {
        let t0 = self.times[0];
        let m = self.times.len() - 1;
        let d = self.dividend_yields.len();
        let dfs: Vec<f64> = self
            .times
            .iter()
            .map(|&t| (-self.risk_free_rate * (t - t0)).exp())
            .collect();
        let ds_all = self
            .spots
            .iter()
            .map(|path| {
                (0..m)
                    .map(|k| {
                        let dt = self.times[k + 1] - self.times[k];
                        (0..d)
                            .map(|i| {
                                discounted_gain(
                                    path[k][i],
                                    path[k + 1][i],
                                    dfs[k],
                                    dfs[k + 1] * (self.dividend_yields[i] * dt).exp(),
                                    (self.dividend_yields[i] - self.risk_free_rate) * dt,
                                )
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        (dfs, ds_all)
    }
}

// A small carry can move the cash result even if the two discount factors
// round to the same float. Retain the common mark through the subtraction.
#[inline]
fn discounted_gain<T: Real>(spot: T, next: T, df: T, cum_df: T, carry: T) -> T {
    let end = cum_df * next;
    let start = df * spot;
    let gain = end - start;
    if carry.val().abs() <= 0.5
        && (!gain.val().is_finite() || gain.val().abs() <= f64::EPSILON.sqrt() * start.val())
    {
        df * next.mul_add(carry.exp_m1(), next - spot)
    } else {
        gain
    }
}

#[inline]
fn wide_exp(x: f64) -> Wide {
    if x.abs() <= 0.5 {
        Wide::from_f64(1.0) + Wide::from_f64(x.exp_m1())
    } else {
        Wide::from_log_product(1.0, x)
    }
}

/// Multi-asset correlated geometric Brownian motion specification.
#[derive(Clone, Debug, PartialEq)]
pub struct GbmMarketSpec {
    pub spots: Vec<f64>,
    pub vols: Vec<f64>,
    pub drifts: Vec<f64>,
    pub dividend_yields: Vec<f64>,
    pub correlation: Option<Vec<Vec<f64>>>,
    pub risk_free_rate: f64,
    pub maturity: f64,
    pub n_steps: usize,
}

impl GbmMarketSpec {
    pub fn single_asset(
        spot: f64,
        vol: f64,
        rate: f64,
        dividend: f64,
        maturity: f64,
        n_steps: usize,
    ) -> Self {
        Self {
            spots: vec![spot],
            vols: vec![vol],
            drifts: vec![rate],
            dividend_yields: vec![dividend],
            correlation: None,
            risk_free_rate: rate,
            maturity,
            n_steps,
        }
    }
}

fn lower_cholesky_psd(mat: &[Vec<f64>]) -> Result<DMatrix<f64>, DeepHedgingError> {
    let n = mat.len();
    if n == 0 || mat.iter().any(|r| r.len() != n) {
        return Err(invalid("correlation matrix must be non-empty and square"));
    }
    for i in 0..n {
        if !mat[i][i].is_finite() || (mat[i][i] - 1.0).abs() > 1e-8 {
            return Err(invalid("correlation diagonal entries must equal 1"));
        }
        for j in 0..i {
            let v = mat[i][j];
            let vt = mat[j][i];
            if !v.is_finite() || !vt.is_finite() || (v - vt).abs() > 1e-8 {
                return Err(invalid("correlation matrix must be symmetric in [-1, 1]"));
            }
        }
    }
    if !ql_math::consistent_correlation_loadings(n, |i, j| mat[i][j]) {
        return Err(invalid("inconsistent correlation loadings"));
    }
    let rho = |i: usize, j: usize| mat[i][j].midpoint(mat[j][i]);
    let mut l = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        let mut diag_sq = mat[i][i];
        for k in 0..i {
            diag_sq -= l[(i, k)] * l[(i, k)];
        }
        if !diag_sq.is_finite() || diag_sq < -1e-12 {
            return Err(invalid("correlation matrix is not positive semi-definite"));
        }
        if diag_sq <= f64::EPSILON.sqrt() {
            // After losing half the mantissa, check the Schur bounds on the original entries.
            for j in 0..i {
                for k in j + 1..n {
                    if k != i && !ql_math::is_psd_correlation3(rho(i, j), rho(i, k), rho(j, k)) {
                        return Err(invalid("correlation matrix is not positive semi-definite"));
                    }
                }
            }
        }
        let tiny = diag_sq <= 1e-15;
        if tiny {
            // Keep the existing numerical rank and shock order when the column vanishes.
            let mut negligible = true;
            for j in i + 1..n {
                let mut s = rho(j, i);
                for k in 0..i {
                    s -= l[(j, k)] * l[(i, k)];
                }
                negligible &= s.abs() <= 1e-10;
            }
            if negligible {
                continue;
            }
            // A small positive pivot can support nonzero covariances. Refine both
            // residuals before dividing by its small standard deviation.
            diag_sq = mat[i][i];
            for k in 0..i {
                diag_sq = (-l[(i, k)]).mul_add(l[(i, k)], diag_sq);
            }
            if diag_sq <= 0.0 {
                return Err(invalid("correlation matrix is not positive semi-definite"));
            }
        }
        let diag = diag_sq.sqrt();
        l[(i, i)] = diag;
        for j in i + 1..n {
            let mut s = rho(j, i);
            for k in 0..i {
                s = if tiny {
                    (-l[(j, k)]).mul_add(l[(i, k)], s)
                } else {
                    s - l[(j, k)] * l[(i, k)]
                };
            }
            l[(j, i)] = s / diag;
        }
    }
    Ok(l)
}

#[inline]
fn antithetic_index(path_idx: usize, antithetic: bool) -> (u64, f64) {
    if antithetic {
        (
            (path_idx / 2) as u64,
            if path_idx.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            },
        )
    } else {
        (path_idx as u64, 1.0)
    }
}

fn uniform_times(maturity: f64, n_steps: usize) -> (f64, Vec<f64>) {
    let dt = maturity / (n_steps as f64);
    let times = (0..=n_steps)
        .map(|k| {
            if k == n_steps {
                maturity
            } else {
                (k as f64) * dt
            }
        })
        .collect();
    (dt, times)
}

fn check_simulation_size(
    n_paths: usize,
    n_steps: usize,
    blocks_per_step: usize,
) -> Result<(), DeepHedgingError> {
    let rows = n_steps.checked_add(1).and_then(|n| n.checked_mul(n_paths));
    if n_paths < 2 || rows.is_none_or(|n| n > isize::MAX as usize / size_of::<Vec<f64>>()) {
        return Err(invalid("invalid hedging path count or grid size"));
    }
    // Each path uses a fresh stream with zero-based u32 block counters.
    let last = n_steps
        .checked_mul(blocks_per_step)
        .and_then(|n| n.checked_sub(1));
    if last.is_none_or(|i| i > u32::MAX as usize) {
        return Err(invalid("invalid number of Philox blocks per path"));
    }
    Ok(())
}

/// Simulate exact multi-asset correlated GBM paths via `PhiloxRng`.
pub fn simulate_gbm_hedging_paths(
    spec: &GbmMarketSpec,
    n_paths: usize,
    antithetic: bool,
    seed: u64,
) -> Result<HedgingPathBatch, DeepHedgingError> {
    let d = spec.spots.len();
    if d == 0
        || spec.vols.len() != d
        || spec.drifts.len() != d
        || spec.dividend_yields.len() != d
        || spec.spots.iter().any(|&s| !s.is_finite() || s <= 0.0)
        || spec.vols.iter().any(|&v| !v.is_finite() || v < 0.0)
        || spec.drifts.iter().any(|&m| !m.is_finite())
        || spec.dividend_yields.iter().any(|&q| !q.is_finite())
        || !spec.risk_free_rate.is_finite()
        || !spec.maturity.is_finite()
        || spec.maturity <= 0.0
    {
        return Err(invalid("invalid GbmMarketSpec or path count"));
    }
    let chunks_per_step = d.div_ceil(4).max(64);
    check_simulation_size(n_paths, spec.n_steps, chunks_per_step)?;
    let chol = match &spec.correlation {
        Some(corr) if corr.len() != d => return Err(dim_err(d, corr.len(), "correlation")),
        Some(corr) => Some(lower_cholesky_psd(corr)?),
        None => None,
    };

    let (dt, times) = uniform_times(spec.maturity, spec.n_steps);
    let sqrt_dt = dt.sqrt();
    let drift_dt: Vec<f64> = (0..d)
        .map(|i| {
            (spec.drifts[i] - spec.dividend_yields[i] - 0.5 * spec.vols[i] * spec.vols[i]) * dt
        })
        .collect();
    let vol_sqrt_dt: Vec<f64> = spec.vols.iter().map(|&v| v * sqrt_dt).collect();
    let rng = PhiloxRng::new(seed);
    let mut spots = Vec::with_capacity(n_paths);
    let mut z_indep = vec![0.0_f64; d];

    for p in 0..n_paths {
        let (base_idx, sign) = antithetic_index(p, antithetic);
        let mut path = Vec::with_capacity(spec.n_steps + 1);
        let mut curr = spec.spots.clone();
        path.push(curr.clone());
        for k in 0..spec.n_steps {
            for (block, chunk) in z_indep.chunks_mut(4).enumerate() {
                let counter = (k * chunks_per_step + block) as u32;
                for (z, g) in chunk.iter_mut().zip(rng.normal4(base_idx, counter)) {
                    *z = g * sign;
                }
            }
            for i in 0..d {
                let zc = match &chol {
                    Some(l) => (0..=i).map(|j| l[(i, j)] * z_indep[j]).sum(),
                    None => z_indep[i],
                };
                curr[i] *= (drift_dt[i] + vol_sqrt_dt[i] * zc).exp();
            }
            path.push(curr.clone());
        }
        spots.push(path);
    }

    HedgingPathBatch {
        times,
        spots,
        variances: None,
        risk_free_rate: spec.risk_free_rate,
        dividend_yields: spec.dividend_yields.clone(),
        antithetic,
    }
    .validated()
}

/// Single-asset Heston stochastic volatility market specification.
#[derive(Clone, Debug, PartialEq)]
pub struct HestonMarketSpec {
    pub spot: f64,
    pub v0: f64,
    pub kappa: f64,
    pub theta: f64,
    pub xi: f64,
    pub rho: f64,
    pub drift: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub maturity: f64,
    pub n_steps: usize,
    pub sub_steps_per_rebalance: usize,
}

/// Simulate Heston stochastic volatility paths via full-truncation Euler discretization.
pub fn simulate_heston_hedging_paths(
    spec: &HestonMarketSpec,
    n_paths: usize,
    antithetic: bool,
    seed: u64,
) -> Result<HedgingPathBatch, DeepHedgingError> {
    if !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.v0.is_finite()
        || spec.v0 <= 0.0
        || !spec.kappa.is_finite()
        || spec.kappa < 0.0
        || !spec.theta.is_finite()
        || spec.theta <= 0.0
        || !spec.xi.is_finite()
        || spec.xi < 0.0
        || !spec.rho.is_finite()
        || !(-1.0..=1.0).contains(&spec.rho)
        || !spec.drift.is_finite()
        || !spec.risk_free_rate.is_finite()
        || !spec.dividend_yield.is_finite()
        || !spec.maturity.is_finite()
        || spec.maturity <= 0.0
    {
        return Err(invalid("invalid HestonMarketSpec or path count"));
    }
    let sub = spec.sub_steps_per_rebalance;
    check_simulation_size(n_paths, spec.n_steps, sub)?;
    let (dt_reb, times) = uniform_times(spec.maturity, spec.n_steps);
    let dt = dt_reb / (sub as f64);
    if dt == 0.0 {
        return Err(invalid("Heston sub-step length underflow"));
    }
    let sqrt_dt = dt.sqrt();
    let rho_perp = (1.0 - spec.rho * spec.rho).max(0.0).sqrt();
    let rng = PhiloxRng::new(seed);
    let log_s0 = spec.spot.ln();
    let mut spots = Vec::with_capacity(n_paths);
    let mut variances = Vec::with_capacity(n_paths);

    for p in 0..n_paths {
        let (base_idx, sign) = antithetic_index(p, antithetic);
        let mut p_spots = Vec::with_capacity(spec.n_steps + 1);
        let mut p_vars = Vec::with_capacity(spec.n_steps + 1);
        let (mut log_s, mut v) = (log_s0, spec.v0);
        p_spots.push(vec![spec.spot]);
        p_vars.push(vec![spec.v0]);
        for k in 0..spec.n_steps {
            for s_idx in 0..sub {
                let draws = rng.normal4(base_idx, (k * sub + s_idx) as u32);
                let z_v = draws[0] * sign;
                let z_s = spec.rho * z_v + rho_perp * (draws[1] * sign);
                let v_pos = v.max(0.0);
                let sv = v_pos.sqrt();
                log_s += (spec.drift - spec.dividend_yield - 0.5 * v_pos) * dt + sv * sqrt_dt * z_s;
                v += spec.kappa * (spec.theta - v_pos) * dt + spec.xi * sv * sqrt_dt * z_v;
                if !v.is_finite() {
                    return Err(DeepHedgingError::NonFinite("Heston variance"));
                }
            }
            p_spots.push(vec![log_s.exp()]);
            p_vars.push(vec![v.max(0.0)]);
        }
        spots.push(p_spots);
        variances.push(p_vars);
    }

    HedgingPathBatch {
        times,
        spots,
        variances: Some(variances),
        risk_free_rate: spec.risk_free_rate,
        dividend_yields: vec![spec.dividend_yield],
        antithetic,
    }
    .validated()
}

/// Rough Bergomi stochastic volatility market specification (wraps `ql_mc::simulate_rough_bergomi`).
#[derive(Clone, Debug, PartialEq)]
pub struct RoughBergomiMarketSpec {
    pub spot: f64,
    pub v0: f64,
    pub eta: f64,
    pub rho: f64,
    pub hurst: f64,
    pub risk_free_rate: f64,
    pub maturity: f64,
    pub n_steps: usize,
}

/// Simulate exact causal-Cholesky Rough Bergomi paths by delegating to `ql_mc::simulate_rough_bergomi`.
pub fn simulate_rough_bergomi_hedging_paths(
    spec: &RoughBergomiMarketSpec,
    n_paths: usize,
    antithetic: bool,
    seed: u64,
) -> Result<HedgingPathBatch, DeepHedgingError> {
    check_simulation_size(n_paths, spec.n_steps, 1)?;
    let raw = simulate_rough_bergomi(
        spec.spot,
        spec.v0,
        spec.eta,
        spec.rho,
        spec.hurst,
        spec.risk_free_rate,
        spec.n_steps,
        spec.maturity,
        n_paths,
        antithetic,
        seed,
    )
    .map_err(|e| invalid(e.to_string()))?;

    let mut spots = Vec::with_capacity(n_paths);
    let mut variances = Vec::with_capacity(n_paths);
    for path in raw.states {
        spots.push(path.iter().map(|st| vec![st[0]]).collect());
        variances.push(path.iter().map(|st| vec![st[1]]).collect());
    }
    HedgingPathBatch {
        times: raw.times,
        spots,
        variances: Some(variances),
        risk_free_rate: spec.risk_free_rate,
        dividend_yields: vec![0.0],
        antithetic: raw.antithetic,
    }
    .validated()
}

// ---------------------------------------------------------------------------
// Analytical BSM, Leland Modified-Volatility & Whalley--Wilmott Benchmarks
// ---------------------------------------------------------------------------

/// Analytical Black--Scholes--Merton European call/put `(price, delta, gamma)`.
pub fn bsm_european_price_delta_gamma(
    spot: f64,
    strike: f64,
    rate: f64,
    dividend: f64,
    vol: f64,
    tau: f64,
    is_call: bool,
) -> Result<(f64, f64, f64), DeepHedgingError> {
    if !spot.is_finite()
        || spot <= 0.0
        || !strike.is_finite()
        || strike < 0.0
        || !rate.is_finite()
        || !dividend.is_finite()
        || !vol.is_finite()
        || vol < 0.0
        || !tau.is_finite()
        || tau < 0.0
    {
        return Err(invalid("invalid BSM pricing parameters"));
    }
    if strike == 0.0 && !is_call {
        return Ok((0.0, 0.0, 0.0));
    }
    let [k, v, t, r, q] = [strike, vol, tau, rate, dividend].map(ql_ad::Dual::<1>::from_value);
    let s = ql_ad::Dual::variable(spot, 0);
    let delta = ql_vol::black_scholes_delta(s, k, v, t, r, q, is_call);
    let price = if strike == 0.0 && !delta.val.is_normal() {
        Wide::from_log_product(spot, -dividend * tau).to_f64()
    } else if strike == 0.0 {
        spot * delta.val
    } else {
        ql_vol::black_scholes_price(spot, strike, vol, tau, rate, dividend, is_call)
    };
    if !price.is_finite() || !delta.all_lanes_finite() {
        return Err(DeepHedgingError::NonFinite("BSM price or sensitivity"));
    }
    Ok((price, delta.val, delta.d[0]))
}

/// Analytical Black--Scholes, Leland (1985) modified-volatility, and Whalley--Wilmott (1997)
/// no-trade band benchmark for a short European option under proportional costs.
#[derive(Clone, Debug, PartialEq)]
pub struct LelandBenchmarkReport {
    pub bsm_price: f64,
    pub bsm_delta: f64,
    pub bsm_gamma: f64,
    /// Leland number $\text{Le} = \sqrt{8/\pi}\, c_{\text{prop}} / (\sigma \sqrt{\Delta t})$.
    pub leland_number: f64,
    /// Modified volatility $\hat{\sigma} = \sigma \sqrt{1 + \text{Le}}$.
    pub leland_volatility: f64,
    pub leland_price: f64,
    pub leland_delta: f64,
    /// Asymptotic Whalley--Wilmott half-width $(\frac{3}{2} e^{-rT} c_{\text{prop}} S_0 \Gamma_0^2 / \gamma)^{1/3}$.
    pub whalley_wilmott_band_half_width: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_leland_benchmark(
    spot: f64,
    strike: f64,
    rate: f64,
    dividend: f64,
    vol: f64,
    maturity: f64,
    n_steps: usize,
    is_call: bool,
    c_prop_one_way: f64,
    risk_aversion: f64,
) -> Result<LelandBenchmarkReport, DeepHedgingError> {
    if n_steps == 0
        || !maturity.is_finite()
        || maturity <= 0.0
        || !vol.is_finite()
        || vol <= 0.0
        || !c_prop_one_way.is_finite()
        || c_prop_one_way < 0.0
        || !risk_aversion.is_finite()
        || risk_aversion <= 0.0
    {
        return Err(invalid("invalid Leland benchmark parameters"));
    }
    let (bsm_price, bsm_delta, bsm_gamma) =
        bsm_european_price_delta_gamma(spot, strike, rate, dividend, vol, maturity, is_call)?;
    let dt = maturity / (n_steps as f64);
    let factor = (8.0 / std::f64::consts::PI).sqrt();
    let width = vol * dt.sqrt();
    let mut leland_number = factor * c_prop_one_way / width;
    if !leland_number.is_finite() || !dt.is_normal() || !width.is_normal() {
        let root_dt = Wide::from_f64(maturity.sqrt()) / (n_steps as f64).sqrt();
        leland_number = (Wide::from_f64(factor) * c_prop_one_way / (root_dt * vol)).to_f64();
    }
    let leland_volatility = vol * (1.0 + leland_number).sqrt();
    let (leland_price, leland_delta, _) = bsm_european_price_delta_gamma(
        spot,
        strike,
        rate,
        dividend,
        leland_volatility,
        maturity,
        is_call,
    )?;
    let cube = 1.5 * (-rate * maturity).exp() * c_prop_one_way * spot * bsm_gamma * bsm_gamma
        / risk_aversion;
    let ww = if c_prop_one_way == 0.0 || bsm_gamma == 0.0 {
        0.0
    } else if cube.is_normal() {
        cube.cbrt()
    } else {
        // The width can be representable even when its cube is not.
        let z = Wide::from_log_product(1.5, -rate * maturity)
            * c_prop_one_way
            * spot
            * bsm_gamma
            * bsm_gamma
            / risk_aversion;
        let e = z.exp2.div_euclid(3);
        Wide::from_f64(z.scale_exp2(-3 * e).to_f64().cbrt())
            .scale_exp2(e)
            .to_f64()
    };
    if !ww.is_finite() {
        return Err(DeepHedgingError::NonFinite("Whalley-Wilmott band"));
    }
    Ok(LelandBenchmarkReport {
        bsm_price,
        bsm_delta,
        bsm_gamma,
        leland_number,
        leland_volatility,
        leland_price,
        leland_delta,
        whalley_wilmott_band_half_width: ww,
    })
}

// ---------------------------------------------------------------------------
// Smooth Friction & OCE Risk Kernels
// ---------------------------------------------------------------------------

#[inline]
fn smooth_abs_real<T: Real>(u: T, eps: f64) -> T {
    let scale = u.val().abs().max(eps);
    let us = u / scale;
    let es = eps / scale;
    let rs = (us * us + T::from_f64(es * es)).sqrt();
    u * (us / (rs + es))
}

#[inline]
fn smooth_abs_deriv_real<T: Real>(u: T, eps: f64) -> T {
    let scale = u.val().abs().max(eps);
    let us = u / scale;
    let es = eps / scale;
    us / (us * us + T::from_f64(es * es)).sqrt()
}

#[inline]
fn smooth_abs_val_d1_d2(u: f64, eps: f64) -> (f64, f64, f64) {
    let scale = u.abs().max(eps);
    let us = u / scale;
    let es = eps / scale;
    let rs = (us * us + es * es).sqrt();
    let q = es / rs;
    (u * (us / (rs + es)), us / rs, (q * q) / (rs * scale))
}

/// Returns `(sig, tail, is_nonneg)` where `tail = 1 - sig` for `z.val() >= 0` and
/// `tail = sig` for `z.val() < 0`, avoiding subtractive cancellation in both tails.
#[inline]
fn sigmoid_and_tail_real<T: Real>(z: T) -> (T, T, bool) {
    if z.val() >= 0.0 {
        let e = (-z).exp();
        let denom = T::one() + e;
        (T::one() / denom, e / denom, true)
    } else {
        let e = z.exp();
        let sig = e / (T::one() + e);
        (sig, sig, false)
    }
}

#[inline]
fn softplus_val_d1_d2(u: f64, eta: f64) -> (f64, f64, f64) {
    let z = u / eta;
    let e = (-z.abs()).exp();
    let denom = 1.0 + e;
    let (val, sig) = if z >= 0.0 {
        (u + eta * e.ln_1p(), 1.0 / denom)
    } else {
        (eta * e.ln_1p(), e / denom)
    };
    let d2 = (e / (denom * denom)) / eta;
    (val, sig, d2)
}

#[inline]
fn soft_box_val_d1_d2(delta: f64, limit: f64, weight: f64, eta: f64) -> (f64, f64, f64) {
    if weight <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let (sp_hi, s_hi, d2_hi) = softplus_val_d1_d2(delta - limit, eta);
    let (sp_lo, s_lo, d2_lo) = softplus_val_d1_d2(-delta - limit, eta);
    (
        weight * (sp_hi * sp_hi + sp_lo * sp_lo),
        2.0 * weight * (sp_hi * s_hi - sp_lo * s_lo),
        2.0 * weight * (s_hi * s_hi + sp_hi * d2_hi + s_lo * s_lo + sp_lo * d2_lo),
    )
}

fn empirical_var_cvar(losses: &[f64], alpha: f64) -> (f64, f64) {
    if losses.is_empty() {
        return (0.0, 0.0);
    }
    let mut s = losses.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    let idx = ((alpha * (n as f64)).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let var = s[idx];
    let excess: f64 = s.iter().map(|&l| (l - var).max(0.0)).sum();
    let mass = (1.0 - alpha) * (n as f64);
    let mut es = var + excess / mass;
    if !es.is_finite() || es.abs() <= f64::EPSILON.sqrt() * var.abs() {
        let threshold = Wide::from_f64(var);
        let tail = s[idx..]
            .iter()
            .fold(Wide::ZERO, |acc, &l| acc + (Wide::from_f64(l) - threshold));
        let mass_w = Wide::from_f64(1.0 - alpha) * (n as f64);
        es = (threshold + tail / mass_w).to_f64();
    }
    (var, es)
}

// Measure the soft quantile relative to a nearby cash amount. In a narrow
// tail a remote path can move the mean by many ulps of every active loss.
// For broad smoothing separate the zero-wealth shift before adding cash.
#[derive(Clone, Copy, Default)]
struct CvarAxis {
    origin: f64,
    broad: bool,
}

impl CvarAxis {
    fn locate(losses: &[f64], alpha: f64, eta: f64, fixed: Option<f64>) -> (Self, f64) {
        let n = losses.len() as f64;
        let p = 1.0 - alpha;
        let (lo, hi) = losses
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &l| {
                (lo.min(l), hi.max(l))
            });
        if let Some(w) = fixed {
            let origin = w - eta * (alpha / p).ln();
            // A supplied w is a cash amount. Keep L-w intact when both
            // are large enough to swallow the zero-wealth shift.
            let broad = lo.abs().max(hi.abs()) <= 0.5 * eta
                && (lo - origin).abs().max((hi - origin).abs()) <= 0.5 * eta;
            return (
                Self {
                    origin: if broad { origin } else { w },
                    broad,
                },
                0.,
            );
        }
        let broad = hi - lo <= 0.5 * eta;
        let origin = if broad {
            wide_mean(losses).to_f64()
        } else {
            // Locate the quantile before rounding alpha*N to an integer.
            let mut j = (alpha * n) as usize;
            let rem = alpha.mul_add(n, -(j as f64));
            j -= usize::from(rem < 0.);
            let mut sorted = losses.to_vec();
            let (left, at, _) = sorted.select_nth_unstable_by(j, f64::total_cmp);
            if rem == 0. && j > 0 {
                let lower = left.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mid = lower.midpoint(*at);
                if (-((mid - lower).min(*at - mid)) / eta).exp() == 0. {
                    // Inside a wide gap both sigmoid tails vanish. Cancel
                    // their common exponential before balancing their masses.
                    let (mut below, mut above) = (0., 0.);
                    for &loss in losses {
                        if loss < mid {
                            below += ((loss - lower) / eta).exp();
                        } else {
                            above += ((*at - loss) / eta).exp();
                        }
                    }
                    return (
                        Self { origin: mid, broad },
                        0.5 * eta * (below / above).ln(),
                    );
                }
                mid
            } else {
                *at
            }
        };
        let axis = Self { origin, broad };
        if lo == hi {
            return (axis, 0.);
        }

        // Solve in units of eta. Beyond 800 widths the sigmoid tails are
        // smaller than any nonzero binary64 mass. Integer mass uses the
        // midpoint of the two neighboring order statistics as origin.
        let (mut a, mut b) = if broad {
            ((lo - origin) / eta, (hi - origin) / eta)
        } else {
            (-800., 800.)
        };
        let deviations: Vec<_> = losses
            .iter()
            .map(|&l| soft_exceedance_argument(l, origin, eta))
            .collect();
        let mut x = if broad { 0. } else { (alpha / p).ln() };
        for _ in 0..128 {
            let (mut above, mut pos, mut neg, mut slope) = (0usize, 0., 0., 0.);
            for &d in &deviations {
                let z = d - x;
                if broad {
                    let e = z.exp_m1();
                    let den = 1. + p * e;
                    neg += e / den;
                    slope += (1. + e) / (den * den);
                } else {
                    let e = (-z.abs()).exp();
                    let den = 1. + e;
                    if z >= 0. {
                        above += 1;
                        pos += e / den;
                    } else {
                        neg += e / den;
                    }
                    slope += e / (den * den);
                }
            }
            let f = if broad {
                neg
            } else {
                (neg - pos) - n.mul_add(-alpha, n - above as f64)
            };
            if f == 0. {
                break;
            }
            if f > 0. {
                a = x;
            } else {
                b = x;
            }
            let step = f / slope;
            let next = x + step;
            if next == x {
                break;
            }
            let candidate = if a < next
                && next < b
                && (b - a <= 4. || step.abs() <= 4. || step.abs() >= 0.05 * (b - a))
            {
                next
            } else {
                a.midpoint(b)
            };
            if !(a < candidate && candidate < b) {
                break;
            }
            x = candidate;
        }
        (axis, x * eta)
    }

    // eta times the curvature, with the path probability already included.
    fn curvature(self, z: f64, alpha: f64, inv_n: f64) -> f64 {
        let p = 1. - alpha;
        if self.broad {
            let e = z.exp_m1();
            let den = 1. + p * e;
            alpha * inv_n * (1. + e) / (den * den)
        } else {
            let e = (-z.abs()).exp();
            let den = 1. + e;
            inv_n / p * e / (den * den)
        }
    }

    fn evaluate<T: Real>(
        self,
        losses: &[T],
        offset: T,
        alpha: f64,
        eta: f64,
    ) -> (T, T, T, Vec<T>, T) {
        let n = losses.len() as f64;
        let p = 1. - alpha;
        let risk = OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta: eta,
        };
        let rho0 = risk.zero_wealth_risk();
        let mut weights = Vec::with_capacity(losses.len());
        let w = offset + self.origin;
        if self.broad {
            // With y=(L-w+w0)/eta, the excess over mean loss is eta/p
            // times log(alpha exp(-p y) + p exp(alpha y)). The linear
            // terms cancel. Keep the two exponential remainders scaled
            // before forming y², which can underflow at large eta.
            let wt = Wide::from_f64(1.) / n;
            let mut terms = Vec::with_capacity(2 * losses.len());
            let mut residual = T::zero();
            for &l in losses {
                let u = (l - self.origin) - offset;
                let y = u / eta;
                let m = decay_moment2(y * p) * p + decay_moment2(-y * alpha) * alpha;
                let ratio = log_ratio(y * y * (p * alpha) * m);
                terms.push((wt, [l, T::one(), T::one(), T::one()]));
                terms.push((wt * alpha, [u, y, m, ratio]));
                let e = y.exp_m1();
                let den = e * p + 1.;
                residual += e / den;
                weights.push((e + 1.) / den / n);
            }
            let excess = T::sum_products(&terms);
            return (
                excess,
                excess + rho0,
                w + risk.zero_wealth_shift_w(),
                weights,
                residual * (-alpha / n),
            );
        }

        let (mut above, mut pos, mut neg, mut sum) = (0usize, T::zero(), T::zero(), T::zero());
        let mass = n * p;
        for &l in losses {
            let u = (l - self.origin) - offset;
            let z = u / eta;
            let positive = z.val() >= 0.;
            let e = if positive { -z } else { z }.exp();
            let den = e + 1.;
            let correction = e.ln_1p() * eta;
            if positive {
                above += 1;
                pos += e / den;
                sum += u + correction;
                weights.push((T::one() / den) / mass);
            } else {
                let s = e / den;
                neg += s;
                sum += correction;
                weights.push(s / mass);
            }
        }
        let unfilled = n.mul_add(-alpha, n - above as f64);
        let d_w = (T::from_f64(unfilled) + (pos - neg)) / mass;
        let mut rho = w + sum / mass;
        if !rho.val().is_finite() || rho.val().abs() <= f64::EPSILON.sqrt() * w.val().abs() {
            // Collect the coefficient of w before summing large offsets.
            let wt = Wide::from_f64(1.) / n / p;
            let mut terms = vec![(wt * unfilled, [w])];
            for &l in losses {
                let z = ((l - self.origin) - offset) / eta;
                let neg_abs = if z.val() >= 0. {
                    terms.push((wt, [l]));
                    -z
                } else {
                    z
                };
                terms.push((wt * eta, [neg_abs.exp().ln_1p()]));
            }
            rho = T::sum_products(&terms);
        }
        (rho - rho0, rho, w, weights, d_w)
    }
}

#[inline]
fn soft_exceedance_argument(loss: f64, shift: f64, eta: f64) -> f64 {
    let delta = loss - shift;
    if delta.is_finite() {
        delta / eta
    } else {
        loss / eta - shift / eta
    }
}

#[inline]
fn soft_exceedance_curvature(loss: f64, shift: f64, eta: f64) -> f64 {
    let e = (-soft_exceedance_argument(loss, shift, eta).abs()).exp();
    let denom = 1.0 + e;
    (e / (denom * denom)) / eta
}

// Subtracting a rounded cash mean can swamp the dispersion of nearly equal paths.
fn narrow_sample(values: &[f64], mean: f64) -> bool {
    let tolerance = f64::EPSILON.sqrt() * mean.abs();
    mean != 0.0 && values.iter().all(|x| (x - mean).abs() <= tolerance)
}

fn wide_mean(values: &[f64]) -> Wide {
    values
        .iter()
        .fold(Wide::ZERO, |sum, &x| sum + Wide::from_f64(x))
        / values.len() as f64
}

fn centered_difference<T: Real>(value: T, mean: T) -> (T, f64) {
    if (value.val() - mean.val()).is_finite() {
        (value - mean, 1.0)
    } else {
        (value * 0.5 - mean * 0.5, 2.0)
    }
}

// Use the original reduction for ordinary samples. For small spreads, subtract
// a fixed origin before averaging. Retain the risk weight through each square.
fn quadratic_risk<T: Real>(losses: &[T], lambda: T) -> (T, T, Vec<T>) {
    let n = losses.len() as f64;
    let inv_n = 1.0 / n;
    let (lo, hi) = losses
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
            (lo.min(x.val()), hi.max(x.val()))
        });
    let spread = hi - lo;
    let near = spread <= f64::EPSILON.sqrt() * lo.abs().max(hi.abs());
    let bound = spread * spread * n;
    if (lo == 0.0 && hi == 0.0)
        || (!near
            && (spread * spread).is_normal()
            && (bound * lambda.val()).is_finite()
            && (spread * lambda.val()).is_finite())
    {
        let mean = losses.iter().copied().fold(T::zero(), |sum, x| sum + x) * inv_n;
        let mut ssq = T::zero();
        let weights = losses
            .iter()
            .map(|&x| {
                let d = x - mean;
                ssq += d * d;
                (T::one() + lambda * d) * inv_n
            })
            .collect();
        return (mean + lambda * ssq * (0.5 * inv_n), mean, weights);
    }
    let origin = if near { lo } else { 0.0 };
    let wt = Wide::from_f64(1.0) / n;
    let center = T::sum_products(
        &losses
            .iter()
            .map(|&x| (wt, [x - origin]))
            .collect::<Vec<_>>(),
    );
    let mean = center + origin;
    let one = T::one();
    let mut terms = Vec::with_capacity(losses.len() + 1);
    terms.push((Wide::from_f64(1.0), [mean, one, one]));
    let weights = losses
        .iter()
        .map(|&x| {
            let (d, scale) = centered_difference(x - origin, center);
            terms.push((wt * 0.5 * scale * scale, [lambda, d, d]));
            T::sum_products(&[(wt, [one, one]), (wt * scale, [lambda, d])])
        })
        .collect();
    (T::sum_products(&terms), mean, weights)
}

// The entropic OCE and the unnormalized tilt used by both the scalar and IFT gradients.
fn entropic_risk<T: Real>(losses: &[T], g: T) -> Result<(T, Vec<T>, T), DeepHedgingError> {
    let high = losses
        .iter()
        .map(|l| l.val())
        .fold(f64::NEG_INFINITY, f64::max);
    let shift = g.val() * high;
    let mut exps = Vec::with_capacity(losses.len());
    let mut sum = T::zero();
    for &l in losses {
        let e = if shift.is_finite() {
            (g * l - shift).exp()
        } else {
            (g * (l - high)).exp()
        };
        exps.push(e);
        sum += e;
    }
    if !sum.val().is_finite() || sum.val() <= 0.0 {
        return Err(DeepHedgingError::NonFinite("entropic log-sum-exp"));
    }
    let n = losses.len() as f64;
    let rho = if !shift.is_finite() {
        T::from_f64(high) + (sum * (1.0 / n)).ln() / g
    } else if shift.abs() <= 1.0 / 32.0
        && losses
            .iter()
            .all(|l| (g.val() * l.val()).abs() <= 1.0 / 32.0)
    {
        // With d=L−E[L], q=E[(exp(g d)−1−g d)/g]. Both ratios extend smoothly to g=0.
        let wt = Wide::from_f64(1.0) / n;
        let mean = T::sum_products(&losses.iter().map(|&l| (wt, [l])).collect::<Vec<_>>());
        let terms: Vec<_> = losses
            .iter()
            .map(|&l| {
                let (d, scale) = centered_difference(l, mean);
                let z = g * d * scale;
                (wt * scale, [d, z, decay_moment2(-z)])
            })
            .collect();
        let q = T::sum_products(&terms);
        mean + q * log_ratio(g * q)
    } else {
        (T::from_f64(shift) + (sum * (1.0 / n)).ln()) / g
    };
    Ok((rho, exps, sum))
}

/// Evaluate excess OCE risk $\tilde{\rho}(L) = \rho(L) - \rho(0)$, full OCE risk $\rho(L)$,
/// optimal/supplied shift $w$, per-path weights $a_p = \partial\rho/\partial L_p$,
/// and $\partial\rho/\partial w$.
fn evaluate_oce_excess_risk_and_weights(
    losses: &[f64],
    risk: OceRiskMeasure,
    fixed_w: Option<f64>,
    cvar_curvatures: Option<&mut Vec<(usize, f64)>>,
) -> Result<(f64, f64, f64, Vec<f64>, f64), DeepHedgingError> {
    let n = losses.len();
    if n == 0 || losses.iter().any(|l| !l.is_finite()) {
        return Err(DeepHedgingError::NonFinite("OCE loss vector"));
    }
    if fixed_w.is_some_and(|w| !w.is_finite()) {
        return Err(DeepHedgingError::NonFinite("OCE shift"));
    }
    let inv_n = 1.0 / (n as f64);
    if fixed_w.is_none() && losses.iter().all(|&l| l == losses[0]) {
        let excess_rho = losses[0];
        let rho = risk.zero_wealth_risk() + excess_rho;
        let w = risk.zero_wealth_shift_w() + excess_rho;
        if !rho.is_finite() || !w.is_finite() {
            return Err(DeepHedgingError::NonFinite("OCE value or shift"));
        }
        if let Some(active) = cvar_curvatures
            && let OceRiskMeasure::SmoothCvar {
                alpha,
                smoothing_eta,
            } = risk
        {
            let curvature = alpha * inv_n / smoothing_eta;
            if curvature > 0. {
                active.extend((0..n).map(|p| (p, curvature)));
            }
        }
        return Ok((excess_rho, rho, w, vec![inv_n; n], 0.0));
    }
    let result = match risk {
        OceRiskMeasure::Entropic { risk_aversion: g } => {
            let (rho, mut exps, sum_e) = entropic_risk(losses, g)?;
            let inv_s = 1.0 / sum_e;
            for e in &mut exps {
                *e *= inv_s;
            }
            (rho, rho, rho, exps, 0.0)
        }
        OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta: eta,
        } => {
            // Scale all cash units together so differences of finite endpoints fit.
            let scaled;
            let (losses, eta, fixed, unit) = if losses
                .iter()
                .chain(&fixed_w)
                .any(|l| l.abs() > 0.25 * f64::MAX)
            {
                scaled = losses.iter().map(|&l| l * 0.25).collect::<Vec<_>>();
                (scaled.as_slice(), eta * 0.25, fixed_w.map(|w| w * 0.25), 4.)
            } else {
                (losses, eta, fixed_w, 1.)
            };
            let (axis, offset) = CvarAxis::locate(losses, alpha, eta, fixed);
            let (excess, rho, w, weights, d_w) = axis.evaluate(losses, offset, alpha, eta);
            // The reduced Hessian must use the same local shift as the
            // gradient. Rounding the cash shift first changes sharp tails.
            if let Some(active) = cvar_curvatures {
                for (i, &l) in losses.iter().enumerate() {
                    let z = (l - axis.origin - offset) / eta;
                    let b = axis.curvature(z, alpha, inv_n) / eta / unit;
                    if b > 0. {
                        active.push((i, b));
                    }
                }
            }
            (
                unit * excess,
                unit * rho,
                fixed_w.unwrap_or(unit * w),
                weights,
                d_w,
            )
        }
        OceRiskMeasure::QuadraticMse {
            variance_weight: lam,
        } => {
            let (rho, mean, weights) = quadratic_risk(losses, lam);
            (rho, rho, mean, weights, 0.0)
        }
    };
    if !result.0.is_finite()
        || !result.1.is_finite()
        || !result.2.is_finite()
        || !result.4.is_finite()
        || result.3.iter().any(|w| !w.is_finite())
    {
        return Err(DeepHedgingError::NonFinite("OCE value or weights"));
    }
    Ok(result)
}

/// Evaluate OCE risk value, optimal/supplied shift $w$, per-path weights $a_p = \partial\rho/\partial L_p$,
/// and $\partial\rho/\partial w$.
fn evaluate_oce_risk_and_weights(
    losses: &[f64],
    risk: OceRiskMeasure,
    fixed_w: Option<f64>,
) -> Result<(f64, f64, Vec<f64>, f64), DeepHedgingError> {
    let (_, rho, w, weights, d_obj_dw) =
        evaluate_oce_excess_risk_and_weights(losses, risk, fixed_w, None)?;
    Ok((rho, w, weights, d_obj_dw))
}

// ---------------------------------------------------------------------------
// Out-of-Sample Evaluation Report & BSM Delta-Hedge Benchmark
// ---------------------------------------------------------------------------

/// Out-of-sample P&L distribution, indifference price, cost breakdown, and turnover diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct HedgingEvaluationReport {
    pub unfunded_pnl: Vec<f64>,
    pub funded_pnl: Vec<f64>,
    pub hedged_risk: f64,
    pub baseline_risk: f64,
    pub indifference_price: f64,
    pub oce_shift_w: f64,
    pub mean_hedging_error: f64,
    pub hedging_error_std: f64,
    pub hedging_error_rmse: f64,
    pub mean_payoff: f64,
    pub mean_trading_gains: f64,
    pub mean_proportional_cost: f64,
    pub mean_quadratic_cost: f64,
    pub mean_total_transaction_cost: f64,
    pub mean_turnover_shares: f64,
    pub mean_turnover_notional: f64,
    pub var_95: f64,
    pub cvar_95: f64,
    pub cvar_99: f64,
    pub funded_cvar_95: f64,
    pub initial_hedge: Vec<f64>,
    pub mean_abs_position: Vec<f64>,
    pub max_abs_position: Vec<f64>,
}

fn report_mean(total: AntitheticMean<f64>) -> Result<f64, DeepHedgingError> {
    total
        .finish_with_reciprocal()
        .ok()
        .filter(|m| m.is_finite())
        .ok_or(DeepHedgingError::NonFinite("hedging report mean"))
}

fn path_mean(values: impl Iterator<Item = f64>) -> Result<f64, DeepHedgingError> {
    let mut total = AntitheticMean::new(false);
    for v in values {
        total.push(v);
    }
    report_mean(total)
}

fn root_mean_square(values: &[f64], center: f64) -> f64 {
    let n = values.len() as f64;
    let precise = narrow_sample(values, center).then(|| wide_mean(values));
    let deviations = values.iter().map(|&x| match precise {
        Some(mean) => (Wide::from_f64(x) - mean).to_f64(),
        None => x - center,
    });
    let ms = deviations.clone().map(|x| x * x).sum::<f64>() * (1.0 / n);
    if ms.is_normal() || deviations.clone().all(|x| x == 0.0) {
        return ms.sqrt();
    }
    // Scale before squaring when the second moment cannot be stored in cash units.
    let scale = values.iter().map(|v| v.abs()).fold(center.abs(), f64::max);
    let ssq = values
        .iter()
        .zip(deviations)
        .map(|(&x, d)| {
            if d.is_finite() {
                d / scale
            } else {
                x / scale - center / scale
            }
        })
        .map(|d| d * d)
        .sum::<f64>();
    scale * (ssq / n).sqrt()
}

/// Evaluate per-path hedges `hedges[path][step][asset]` ($N \times M \times d$) on `batch`.
pub fn evaluate_hedging_strategy(
    batch: &HedgingPathBatch,
    payoffs: &[f64],
    hedges: &[Vec<Vec<f64>>],
    friction: &FrictionConfig,
    risk_measure: OceRiskMeasure,
    baseline_risk: f64,
) -> Result<HedgingEvaluationReport, DeepHedgingError> {
    evaluate_hedging_strategy_with_excess_baseline(
        batch,
        payoffs,
        hedges,
        friction,
        risk_measure,
        baseline_risk,
        None,
    )
}

fn evaluate_hedging_strategy_with_excess_baseline(
    batch: &HedgingPathBatch,
    payoffs: &[f64],
    hedges: &[Vec<Vec<f64>>],
    friction: &FrictionConfig,
    risk_measure: OceRiskMeasure,
    baseline_risk: f64,
    excess_baseline_override: Option<f64>,
) -> Result<HedgingEvaluationReport, DeepHedgingError> {
    let (n_paths, m, d) = batch.validate()?;
    friction.validate(d)?;
    risk_measure.validate()?;
    if payoffs.len() != n_paths {
        return Err(dim_err(
            n_paths,
            payoffs.len(),
            "evaluate_hedging_strategy payoffs",
        ));
    }
    if payoffs.iter().any(|z| !z.is_finite()) {
        return Err(DeepHedgingError::NonFinite("payoffs"));
    }
    if hedges.len() != n_paths {
        return Err(dim_err(
            n_paths,
            hedges.len(),
            "evaluate_hedging_strategy hedges",
        ));
    }
    if !baseline_risk.is_finite() || excess_baseline_override.is_some_and(|eb| !eb.is_finite()) {
        return Err(DeepHedgingError::NonFinite("baseline_risk"));
    }

    let (dfs, ds_all) = batch.discounted_increments_and_dfs();
    let df_t = dfs[m];
    let inv_n = 1.0 / (n_paths as f64);
    let (mut unfunded_pnl, mut losses) = (Vec::with_capacity(n_paths), Vec::with_capacity(n_paths));
    let mut totals: [_; 6] = std::array::from_fn(|_| AntitheticMean::new(false));
    let (mut s_prop, mut s_quad) = (0.0, 0.0);
    let (mut extra_shares, mut extra_notional) = (Wide::ZERO, Wide::ZERO);
    let (mut init_hedge, mut sum_abs, mut max_abs) =
        (vec![0.0_f64; d], vec![0.0_f64; d], vec![0.0_f64; d]);
    let mut trade = vec![0.0_f64; d];
    let mut prev = vec![0.0_f64; d];
    let build_gain_terms = |p: usize| -> Vec<(Wide, [f64; 2])> {
        let t0 = batch.times[0];
        let r = batch.risk_free_rate;
        let mut terms = Vec::with_capacity(2 * m * d + 3);
        for k in 0..m {
            let dt = batch.times[k + 1] - batch.times[k];
            let df_start = wide_exp(-r * (batch.times[k] - t0));
            for i in 0..d {
                let cur = hedges[p][k][i];
                if cur == 0.0 {
                    continue;
                }
                let df_end =
                    wide_exp(batch.dividend_yields[i] * dt - r * (batch.times[k + 1] - t0));
                terms.push((df_end, [cur, batch.spots[p][k + 1][i]]));
                terms.push((-df_start, [cur, batch.spots[p][k][i]]));
            }
        }
        terms
    };

    for p in 0..n_paths {
        if hedges[p].len() != m {
            return Err(dim_err(m, hedges[p].len(), "hedges steps"));
        }
        prev.fill(0.0);
        let (mut gain, mut gross_gain, mut prop_c, mut quad_c, mut t_sh, mut t_not) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for k in 0..=m {
            if k == m && !friction.terminal_liquidation {
                continue;
            }
            if k < m && hedges[p][k].len() != d {
                return Err(dim_err(d, hedges[p][k].len(), "hedge asset_dim"));
            }
            let s_k = &batch.spots[p][k];
            for i in 0..d {
                let cur = if k < m { hedges[p][k][i] } else { 0.0 };
                if !cur.is_finite() {
                    return Err(DeepHedgingError::NonFinite("hedge position"));
                }
                if k == 0 {
                    init_hedge[i] += cur;
                }
                if k < m {
                    sum_abs[i] += cur.abs();
                    max_abs[i] = max_abs[i].max(cur.abs());
                    let step_gain = cur * ds_all[p][k][i];
                    gain += step_gain;
                    gross_gain += step_gain.abs();
                }
                let du = cur - prev[i];
                trade[i] = du;
                let shares = t_sh + du.abs();
                let notional = t_not + s_k[i] * du.abs();
                if shares.is_finite() && notional.is_finite() {
                    t_sh = shares;
                    t_not = notional;
                } else {
                    // A single round trip can exceed the range of its path average.
                    let qty = Wide::from_f64(cur.max(prev[i])) - Wide::from_f64(cur.min(prev[i]));
                    extra_shares = extra_shares + qty;
                    extra_notional = extra_notional + qty * s_k[i];
                }
                let c_sc = friction.prop_scale(i, s_k[i], dfs[k]);
                if c_sc > 0.0 {
                    prop_c += c_sc * smooth_abs_val_d1_d2(du, friction.smoothing_eps).0;
                }
                prev[i] = cur;
            }
            if friction.has_quadratic() {
                friction.accrue_impact(&trade, dfs[k], &mut quad_c, &mut [])?;
            }
        }
        let mut gain_terms: Option<Vec<(Wide, [f64; 2])>> = None;
        if !gain.is_finite()
            || !gross_gain.is_finite()
            || (gross_gain > 0.0 && gain.abs() <= f64::EPSILON.sqrt() * gross_gain)
        {
            let terms = build_gain_terms(p);
            gain = f64::sum_products(&terms);
            gain_terms = Some(terms);
        }
        let disc_z = df_t * payoffs[p];
        if !disc_z.is_finite() {
            return Err(DeepHedgingError::NonFinite("payoffs"));
        }
        let mut pnl = gain - prop_c - quad_c - disc_z;
        let gross_pnl = gross_gain.max(gain.abs()) + prop_c + quad_c + disc_z.abs();
        if !pnl.is_finite()
            || !gross_pnl.is_finite()
            || (gross_pnl > 0.0 && pnl.abs() <= f64::EPSILON.sqrt() * gross_pnl)
        {
            let mut terms = gain_terms.unwrap_or_else(|| build_gain_terms(p));
            if prop_c != 0.0 {
                terms.push((Wide::from_f64(-1.0), [prop_c, 1.0]));
            }
            if quad_c != 0.0 {
                terms.push((Wide::from_f64(-1.0), [quad_c, 1.0]));
            }
            if payoffs[p] != 0.0 {
                let df_m = wide_exp(-batch.risk_free_rate * (batch.times[m] - batch.times[0]));
                terms.push((-df_m, [payoffs[p], 1.0]));
            }
            pnl = f64::sum_products(&terms);
        }
        unfunded_pnl.push(pnl);
        losses.push(-pnl);
        for (sum, v) in totals
            .iter_mut()
            .zip([disc_z, gain, prop_c, quad_c, t_sh, t_not])
        {
            sum.push(v);
        }
        s_prop += prop_c;
        s_quad += quad_c;
    }

    let (excess_hedged_risk, hedged_risk, oce_shift_w, _, _) =
        evaluate_oce_excess_risk_and_weights(&losses, risk_measure, None, None)?;
    let indifference_price = match excess_baseline_override {
        Some(eb) => excess_hedged_risk - eb,
        None => {
            let rho_0 = risk_measure.zero_wealth_risk();
            if rho_0 == 0.0 {
                hedged_risk - baseline_risk
            } else if (baseline_risk - rho_0).is_finite() {
                excess_hedged_risk - (baseline_risk - rho_0)
            } else {
                hedged_risk - baseline_risk
            }
        }
    };
    if !indifference_price.is_finite() {
        return Err(DeepHedgingError::NonFinite("indifference_price"));
    }
    let funded_pnl: Vec<f64> = unfunded_pnl
        .iter()
        .map(|&x| indifference_price + x)
        .collect();
    let funded_losses: Vec<f64> = funded_pnl.iter().map(|&x| -x).collect();
    let mean_u = path_mean(unfunded_pnl.iter().copied())?;
    let mean_hedging_error = path_mean(funded_pnl.iter().copied())?;
    let hedging_error_std = root_mean_square(&unfunded_pnl, mean_u);
    let hedging_error_rmse = root_mean_square(&funded_pnl, 0.0);
    let (var_95, cvar_95) = empirical_var_cvar(&losses, 0.95);
    let (_, cvar_99) = empirical_var_cvar(&losses, 0.99);
    let (_, funded_cvar_95) = empirical_var_cvar(&funded_losses, 0.95);
    for (i, v) in init_hedge.iter_mut().enumerate() {
        *v = if v.is_finite() {
            *v * inv_n
        } else {
            path_mean(hedges.iter().map(|p| p[0][i]))?
        };
    }
    for (i, v) in sum_abs.iter_mut().enumerate() {
        *v = if v.is_finite() {
            *v * (inv_n / m as f64)
        } else {
            path_mean(hedges.iter().flatten().map(|row| row[i].abs()))?
        };
    }
    let [pay, gains, prop, quad, shares, notional] = totals.map(report_mean);
    let (mean_proportional_cost, mean_quadratic_cost) = (prop?, quad?);
    let turnover = |mean, extra: Wide| (Wide::from_f64(mean) + extra / n_paths as f64).to_f64();
    let mean_turnover_shares = turnover(shares?, extra_shares);
    let mean_turnover_notional = turnover(notional?, extra_notional);
    let mean_total_transaction_cost = if (s_prop + s_quad).is_finite() {
        (s_prop + s_quad) * inv_n
    } else {
        mean_proportional_cost + mean_quadratic_cost
    };
    if [
        hedging_error_std,
        hedging_error_rmse,
        mean_total_transaction_cost,
        mean_turnover_shares,
        mean_turnover_notional,
        cvar_95,
        cvar_99,
        funded_cvar_95,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(DeepHedgingError::NonFinite("hedging report"));
    }

    Ok(HedgingEvaluationReport {
        mean_hedging_error,
        hedging_error_std,
        hedging_error_rmse,
        unfunded_pnl,
        funded_pnl,
        hedged_risk,
        baseline_risk,
        indifference_price,
        oce_shift_w,
        mean_payoff: if payoffs.iter().all(|&v| v == payoffs[0]) {
            df_t * payoffs[0]
        } else {
            pay?
        },
        mean_trading_gains: gains?,
        mean_proportional_cost,
        mean_quadratic_cost,
        mean_total_transaction_cost,
        mean_turnover_shares,
        mean_turnover_notional,
        var_95,
        cvar_95,
        cvar_99,
        funded_cvar_95,
        initial_hedge: init_hedge,
        mean_abs_position: sum_abs,
        max_abs_position: max_abs,
    })
}

fn evaluate_bsm_delta_hedge_benchmark_with_baseline(
    batch: &HedgingPathBatch,
    strike: f64,
    vol: f64,
    is_call: bool,
    friction: &FrictionConfig,
    risk_measure: OceRiskMeasure,
    baseline: (f64, f64),
) -> Result<HedgingEvaluationReport, DeepHedgingError> {
    let (n_paths, m, d) = batch.validate()?;
    if d != 1 {
        return Err(dim_err(
            1,
            d,
            "evaluate_bsm_delta_hedge_benchmark asset_dim",
        ));
    }
    friction.validate(d)?;
    let payoff = if is_call {
        HedgingPayoff::EuropeanCall {
            strike,
            asset_index: 0,
        }
    } else {
        HedgingPayoff::EuropeanPut {
            strike,
            asset_index: 0,
        }
    };
    let payoffs = batch.evaluate_payoff(&payoff)?;
    let (maturity, r, q) = (
        batch.times[m],
        batch.risk_free_rate,
        batch.dividend_yields[0],
    );
    let lim = friction.position_limits.as_ref().map(|v| v[0]);
    let mut hedges = Vec::with_capacity(n_paths);
    for p in 0..n_paths {
        let mut ph = Vec::with_capacity(m);
        for k in 0..m {
            let tau = (maturity - batch.times[k]).max(0.0);
            let (_, mut delta, _) = bsm_european_price_delta_gamma(
                batch.spots[p][k][0],
                strike,
                r,
                q,
                vol,
                tau,
                is_call,
            )?;
            if let Some(b) = lim {
                delta = delta.clamp(-b, b);
            }
            ph.push(vec![delta]);
        }
        hedges.push(ph);
    }
    evaluate_hedging_strategy_with_excess_baseline(
        batch,
        &payoffs,
        &hedges,
        friction,
        risk_measure,
        baseline.0,
        Some(baseline.1),
    )
}

/// Evaluate naive discrete-time BSM delta hedging on a single-asset `HedgingPathBatch`.
pub fn evaluate_bsm_delta_hedge_benchmark(
    batch: &HedgingPathBatch,
    strike: f64,
    vol: f64,
    is_call: bool,
    friction: &FrictionConfig,
    risk_measure: OceRiskMeasure,
) -> Result<HedgingEvaluationReport, DeepHedgingError> {
    risk_measure.validate()?;
    evaluate_bsm_delta_hedge_benchmark_with_baseline(
        batch,
        strike,
        vol,
        is_call,
        friction,
        risk_measure,
        (risk_measure.zero_wealth_risk(), 0.),
    )
}

// ---------------------------------------------------------------------------
// Policy Architecture 1: Path-Signature Optimal Hedging
// ---------------------------------------------------------------------------

/// Feature representation for [`SignatureHedgingEngine`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SignatureHedgingBasis {
    /// Time-augmented truncated Chen path signature via `ql_mc::compute_path_signatures`.
    TruncatedSignature,
    /// Canonical Lyndon Lie-algebra log-signature with intercept `1`.
    LogSignatureLyndon,
    /// Markovian spot-only polynomial basis `[1, x_i, ..., x_i^degree]` (baseline for non-Markovian comparisons).
    MarkovianSpotPoly { degree: usize },
}

/// Linear parameterization of the hedge in the policy weights.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum SignaturePolicyMode {
    /// Time-indexed $\delta_0 = \theta_0$, $\delta_k = \Theta_k \Phi_{\text{sig}}(t_k, \hat{X}_{0:t_k})$ for $k \ge 1$.
    #[default]
    TimeIndexed,
    /// Time-shared $\delta_k = \Theta \Phi_{\text{sig}}(t_k, \hat{X}_{0:t_k})$.
    SharedWeights,
}

/// Configuration for [`SignatureHedgingEngine`].
#[derive(Clone, Debug, PartialEq)]
pub struct SignatureHedgingConfig {
    pub basis: SignatureHedgingBasis,
    pub truncation_level: usize,
    pub policy_mode: SignaturePolicyMode,
    /// Convex exponential-smoothing recurrent inertia $\alpha \in [0, 1)$ for `SharedWeights`:
    /// $\delta_k = \alpha \delta_{k-1} + (1 - \alpha)\Theta \Phi_k$ (`0.0` = disabled).
    pub recurrent_inertia: f64,
    /// Add the variance paths as channels of the signature or log-signature.
    pub include_variance_channel: bool,
    pub ridge_lambda: f64,
    pub risk_measure: OceRiskMeasure,
    pub friction: FrictionConfig,
    pub baseline_mode: IndifferenceBaselineMode,
    pub grad_tol: f64,
    pub max_newton_iters: usize,
    pub lbfgs_dim_threshold: usize,
}

impl SignatureHedgingConfig {
    pub fn default_for_assets(asset_dim: usize, risk_measure: OceRiskMeasure) -> Self {
        Self {
            basis: SignatureHedgingBasis::TruncatedSignature,
            truncation_level: 2,
            policy_mode: SignaturePolicyMode::TimeIndexed,
            recurrent_inertia: 0.0,
            include_variance_channel: false,
            ridge_lambda: 1e-7,
            risk_measure,
            friction: FrictionConfig::frictionless(asset_dim),
            baseline_mode: IndifferenceBaselineMode::OptimalTrading,
            grad_tol: 1e-10,
            max_newton_iters: 80,
            lbfgs_dim_threshold: 1024,
        }
    }

    pub fn validate(&self, asset_dim: usize) -> Result<(), DeepHedgingError> {
        self.risk_measure.validate()?;
        self.friction.validate(asset_dim)?;
        if !self.recurrent_inertia.is_finite() || !(0.0..1.0).contains(&self.recurrent_inertia) {
            return Err(invalid("recurrent_inertia must lie in [0, 1)"));
        }
        if !self.ridge_lambda.is_finite() || self.ridge_lambda < 0.0 {
            return Err(invalid("ridge_lambda must be finite and >= 0"));
        }
        if !self.grad_tol.is_finite() || self.grad_tol <= 0.0 || self.max_newton_iters == 0 {
            return Err(invalid("grad_tol must be > 0 and max_newton_iters >= 1"));
        }
        match self.basis {
            SignatureHedgingBasis::TruncatedSignature
            | SignatureHedgingBasis::LogSignatureLyndon
                if self.truncation_level == 0 =>
            {
                return Err(invalid("truncation_level must be >= 1"));
            }
            SignatureHedgingBasis::MarkovianSpotPoly { degree: 0 } => {
                return Err(invalid("MarkovianSpotPoly degree must be >= 1"));
            }
            SignatureHedgingBasis::MarkovianSpotPoly { .. } if self.include_variance_channel => {
                return Err(invalid("MarkovianSpotPoly is a spot-only basis"));
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct SignatureFeatureLayout {
    policy_mode: SignaturePolicyMode,
    recurrent_inertia: f64,
    n_steps: usize,
    basis: SignatureHedgingBasis,
    truncation_level: usize,
    channels: usize,
    active_raw_indices: Vec<usize>,
    feature_dim: usize,
    spot_anchor: Vec<f64>,
    var_anchor: Option<Vec<f64>>,
    lyndon_basis: Option<LyndonBasis>,
}

fn build_signature_layout(
    batch: &HedgingPathBatch,
    config: &SignatureHedgingConfig,
) -> Result<SignatureFeatureLayout, DeepHedgingError> {
    let (_, n_steps, d) = batch.validate()?;
    let spot_anchor = batch.spots[0][0].clone();
    let var_anchor = if config.include_variance_channel {
        let vars = batch.variances.as_ref().ok_or_else(|| {
            invalid("requested variance channels are missing from the training paths")
        })?;
        Some(vars[0][0].clone())
    } else {
        None
    };
    let channels = 1 + d + var_anchor.as_ref().map_or(0, Vec::len);
    let drop_time = matches!(config.policy_mode, SignaturePolicyMode::TimeIndexed);
    let mut active = Vec::new();
    let mut lyndon_basis = None;
    let feature_dim = match config.basis {
        SignatureHedgingBasis::TruncatedSignature => {
            signature_dimension(channels, config.truncation_level)
                .map_err(|e| DeepHedgingError::SignatureError(e.to_string()))?;
            active.push(0);
            let mut off = 1;
            for m in 1..=config.truncation_level {
                let cnt = channels.pow(m as u32);
                // The first word at each level consists entirely of time increments.
                active.extend(off + usize::from(drop_time)..off + cnt);
                off += cnt;
            }
            active.len()
        }
        SignatureHedgingBasis::LogSignatureLyndon => {
            let basis = LyndonBasis::new(channels, config.truncation_level)
                .map_err(|e| DeepHedgingError::SignatureError(e.to_string()))?;
            // Only the single letter [0] is a pure-time Lyndon word.
            active.push(0);
            active.extend(1 + usize::from(drop_time)..=basis.dimension());
            lyndon_basis = Some(basis);
            active.len()
        }
        SignatureHedgingBasis::MarkovianSpotPoly { degree } => {
            let cross = if degree >= 2 {
                (d as u128) * (d - 1) as u128 / 2
            } else {
                0
            };
            let dim = 1 + u128::from(!drop_time) + d as u128 * degree as u128 + cross;
            if dim > (isize::MAX as usize / size_of::<f64>()) as u128 {
                return Err(DeepHedgingError::SignatureError(
                    "MarkovianSpotPoly dimension overflow".into(),
                ));
            }
            dim as usize
        }
    };
    Ok(SignatureFeatureLayout {
        policy_mode: config.policy_mode,
        recurrent_inertia: config.recurrent_inertia,
        n_steps,
        basis: config.basis,
        truncation_level: config.truncation_level,
        channels,
        active_raw_indices: active,
        feature_dim,
        spot_anchor,
        var_anchor,
        lyndon_basis,
    })
}

fn validate_prediction_path(
    times: &[f64],
    path_spots: &[Vec<f64>],
    d: usize,
) -> Result<(), DeepHedgingError> {
    if times.len() < 2 || path_spots.len() != times.len() {
        return Err(invalid(
            "times and path_spots must have matching length >= 2",
        ));
    }
    if times.iter().any(|t| !t.is_finite()) {
        return Err(DeepHedgingError::NonFinite("predict_path_hedges times"));
    }
    if !times.windows(2).all(|w| w[1] > w[0]) {
        return Err(invalid("times must be strictly increasing"));
    }
    if !(times[times.len() - 1] - times[0]).is_finite() {
        return Err(DeepHedgingError::NonFinite("hedging time span"));
    }
    for step in path_spots {
        if step.len() != d {
            return Err(dim_err(d, step.len(), "path_spots asset_dim"));
        }
        if step.iter().any(|s| !s.is_finite()) {
            return Err(DeepHedgingError::NonFinite("path_spots"));
        }
        if step.iter().any(|&s| s <= 0.0) {
            return Err(invalid("all spot prices must be > 0"));
        }
    }
    Ok(())
}

fn build_augmented_path_f64(
    layout: &SignatureFeatureLayout,
    times: &[f64],
    path_spots: &[Vec<f64>],
    path_vars: Option<&[Vec<f64>]>,
) -> Result<Vec<Vec<f64>>, DeepHedgingError> {
    let m = times.len() - 1;
    let d = layout.spot_anchor.len();
    let t0 = times[0];
    let span = times[m] - t0;
    if let Some(va) = &layout.var_anchor {
        let pv = path_vars.ok_or_else(|| {
            invalid(
                "model was trained with variance channels, but evaluation path has no variances",
            )
        })?;
        if pv.len() != times.len() {
            return Err(dim_err(times.len(), pv.len(), "path_vars steps"));
        }
        for row in pv {
            if row.len() != va.len() {
                return Err(dim_err(va.len(), row.len(), "path_vars channel dim"));
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(DeepHedgingError::NonFinite("path_vars"));
            }
        }
    }
    let mut out = Vec::with_capacity(m);
    for k in 0..m {
        if path_spots[k].len() != d {
            return Err(dim_err(d, path_spots[k].len(), "path_spots asset_dim"));
        }
        let mut row = Vec::with_capacity(layout.channels);
        row.push((times[k] - t0) / span);
        for i in 0..d {
            row.push((path_spots[k][i] - layout.spot_anchor[i]) / layout.spot_anchor[i]);
        }
        if let (Some(va), Some(pv)) = (&layout.var_anchor, path_vars) {
            for (j, &v0) in va.iter().enumerate() {
                row.push((pv[k][j] - v0) / v0.abs().max(1e-4));
            }
        }
        out.push(row);
    }
    Ok(out)
}

fn compute_path_features_f64(
    layout: &SignatureFeatureLayout,
    times: &[f64],
    path_spots: &[Vec<f64>],
    path_vars: Option<&[Vec<f64>]>,
) -> Result<Vec<Vec<f64>>, DeepHedgingError> {
    let augmented = build_augmented_path_f64(layout, times, path_spots, path_vars)?;
    compute_path_features(layout, &augmented)
}

fn compute_path_features<T: Real>(
    layout: &SignatureFeatureLayout,
    augmented: &[impl AsRef<[T]>],
) -> Result<Vec<Vec<T>>, DeepHedgingError> {
    let (recurrent_inertia, policy_mode) = (layout.recurrent_inertia, layout.policy_mode);
    let mut steps = Vec::with_capacity(augmented.len());
    match layout.basis {
        SignatureHedgingBasis::TruncatedSignature | SignatureHedgingBasis::LogSignatureLyndon => {
            let sigs = compute_path_signatures_real(augmented, layout.truncation_level)
                .map_err(|e| DeepHedgingError::SignatureError(e.to_string()))?;
            for sig in sigs {
                let indices = &layout.active_raw_indices;
                let features = if let Some(basis) = &layout.lyndon_basis {
                    let coords = basis
                        .extract_real(&sig)
                        .map_err(|e| DeepHedgingError::SignatureError(e.to_string()))?;
                    indices
                        .iter()
                        .map(|&i| if i == 0 { T::one() } else { coords[i - 1] })
                        .collect()
                } else {
                    indices.iter().map(|&i| sig[i]).collect()
                };
                steps.push(features);
            }
        }
        SignatureHedgingBasis::MarkovianSpotPoly { degree } => {
            let include_tau = !matches!(policy_mode, SignaturePolicyMode::TimeIndexed);
            for row in augmented {
                let row = row.as_ref();
                let xs = &row[1..];
                let mut feat = Vec::new();
                feat.try_reserve_exact(layout.feature_dim).map_err(|_| {
                    DeepHedgingError::SignatureError("MarkovianSpotPoly allocation failed".into())
                })?;
                feat.push(T::one());
                if include_tau {
                    feat.push(row[0]);
                }
                for &x in xs {
                    let mut xp = x;
                    for pd in 1..=degree {
                        feat.push(xp);
                        if pd < degree {
                            xp *= x;
                        }
                    }
                }
                if degree >= 2 {
                    for (i, &x) in xs.iter().enumerate() {
                        feat.extend(xs[i + 1..].iter().map(|&y| x * y));
                    }
                }
                if feat.iter().any(|v| !v.all_lanes_finite()) {
                    return Err(DeepHedgingError::NonFinite("MarkovianSpotPoly feature"));
                }
                steps.push(feat);
            }
        }
    }
    if recurrent_inertia > 0.0 && matches!(policy_mode, SignaturePolicyMode::SharedWeights) {
        let (a, b) = (recurrent_inertia, 1.0 - recurrent_inertia);
        for k in 1..steps.len() {
            for j in 0..layout.feature_dim {
                steps[k][j] = steps[k - 1][j] * a + steps[k][j] * b;
            }
        }
    }
    Ok(steps)
}

fn policy_dimension(mode: SignaturePolicyMode, m: usize, d: usize, f_dim: usize) -> Option<usize> {
    let len = match mode {
        SignaturePolicyMode::TimeIndexed => {
            (m - 1).checked_mul(d)?.checked_mul(f_dim)?.checked_add(d)?
        }
        SignaturePolicyMode::SharedWeights => d.checked_mul(f_dim)?,
    };
    (len <= isize::MAX as usize / size_of::<f64>()).then_some(len)
}

#[inline]
fn block_off_len(
    mode: SignaturePolicyMode,
    k: usize,
    asset: usize,
    d: usize,
    f_dim: usize,
) -> (usize, usize) {
    match mode {
        SignaturePolicyMode::TimeIndexed => {
            if k == 0 {
                (asset, 1)
            } else {
                (d + ((k - 1) * d + asset) * f_dim, f_dim)
            }
        }
        SignaturePolicyMode::SharedWeights => (asset * f_dim, f_dim),
    }
}

/// Fitted path-signature hedging model.
#[derive(Clone, Debug)]
pub struct SignatureHedgingModel {
    pub weights: Vec<f64>,
    pub oce_shift_w: f64,
    pub zero_liability_weights: Vec<f64>,
    pub zero_liability_w: f64,
    pub config: SignatureHedgingConfig,
    pub asset_dim: usize,
    pub n_steps: usize,
    pub feature_dim: usize,
    /// Gradient infinity norm at the fitted weights and OCE shift.
    pub train_kkt_grad_inf_norm: f64,
    /// Accepted Newton updates and L-BFGS iterations across training stages,
    /// including trial and polishing stages, excluding the baseline fit.
    /// A failed L-BFGS line search is charged the stage budget.
    pub train_iterations: usize,
    /// Includes machine-precision stopping criteria for sharp smoothing.
    /// Inspect [`Self::train_kkt_grad_inf_norm`] for the actual residual.
    pub train_converged: bool,
    layout: SignatureFeatureLayout,
}

impl SignatureHedgingModel {
    pub fn predict_path_hedges(
        &self,
        times: &[f64],
        path_spots: &[Vec<f64>],
        path_vars: Option<&[Vec<f64>]>,
    ) -> Result<Vec<Vec<f64>>, DeepHedgingError> {
        self.predict_with_weights(&self.weights, times, path_spots, path_vars)
    }

    fn predict_with_weights(
        &self,
        weights: &[f64],
        times: &[f64],
        path_spots: &[Vec<f64>],
        path_vars: Option<&[Vec<f64>]>,
    ) -> Result<Vec<Vec<f64>>, DeepHedgingError> {
        validate_prediction_path(times, path_spots, self.asset_dim)?;
        let (d, f_dim) = (self.asset_dim, self.feature_dim);
        if d == 0
            || f_dim == 0
            || d != self.layout.spot_anchor.len()
            || f_dim != self.layout.feature_dim
        {
            return Err(invalid("inconsistent SignatureHedgingModel dimensions"));
        }
        if self.config.policy_mode != self.layout.policy_mode
            || self.config.basis != self.layout.basis
            || self.config.truncation_level != self.layout.truncation_level
            || self.config.recurrent_inertia != self.layout.recurrent_inertia
            || self.config.include_variance_channel != self.layout.var_anchor.is_some()
            || self.n_steps != self.layout.n_steps
        {
            return Err(invalid("inconsistent signature policy or feature settings"));
        }
        let m = times.len() - 1;
        if matches!(self.config.policy_mode, SignaturePolicyMode::TimeIndexed) && m != self.n_steps
        {
            return Err(dim_err(self.n_steps, m, "predict_path_hedges n_steps"));
        }
        let expected_weights_len = policy_dimension(self.config.policy_mode, m, d, f_dim)
            .ok_or_else(|| invalid("SignatureHedgingModel weights dimension overflow"))?;
        if weights.len() != expected_weights_len {
            return Err(dim_err(
                expected_weights_len,
                weights.len(),
                "SignatureHedgingModel weights",
            ));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(DeepHedgingError::NonFinite("SignatureHedgingModel weights"));
        }
        let feats = compute_path_features_f64(&self.layout, times, path_spots, path_vars)?;
        let mut out = Vec::with_capacity(m);
        for (k, feat_k) in feats.iter().enumerate() {
            let mut row = Vec::with_capacity(d);
            for i in 0..d {
                let (off, len) = block_off_len(self.config.policy_mode, k, i, d, f_dim);
                let val = if len == 1 {
                    weights[off]
                } else {
                    (0..len).map(|j| weights[off + j] * feat_k[j]).sum()
                };
                if !val.is_finite() {
                    return Err(DeepHedgingError::NonFinite("predict_path_hedges output"));
                }
                row.push(val);
            }
            out.push(row);
        }
        Ok(out)
    }

    pub fn evaluate(
        &self,
        eval_paths: &HedgingPathBatch,
        payoffs: &[f64],
    ) -> Result<HedgingEvaluationReport, DeepHedgingError> {
        let (n_paths, _, d) = eval_paths.validate()?;
        self.config.risk_measure.validate()?;
        if d != self.asset_dim {
            return Err(dim_err(
                self.asset_dim,
                d,
                "SignatureHedgingModel::evaluate asset_dim",
            ));
        }
        let (baseline_risk, excess_baseline_risk) = match self.config.baseline_mode {
            IndifferenceBaselineMode::ZeroHedge => {
                (self.config.risk_measure.zero_wealth_risk(), 0.0)
            }
            IndifferenceBaselineMode::OptimalTrading => {
                let zeros = vec![0.0_f64; n_paths];
                let mut bh = Vec::with_capacity(n_paths);
                for p in 0..n_paths {
                    let pv = eval_paths.variances.as_ref().map(|v| v[p].as_slice());
                    bh.push(self.predict_with_weights(
                        &self.zero_liability_weights,
                        &eval_paths.times,
                        &eval_paths.spots[p],
                        pv,
                    )?);
                }
                let base_rep = evaluate_hedging_strategy(
                    eval_paths,
                    &zeros,
                    &bh,
                    &self.config.friction,
                    self.config.risk_measure,
                    self.config.risk_measure.zero_wealth_risk(),
                )?;
                (base_rep.hedged_risk, base_rep.indifference_price)
            }
        };
        let mut hedges = Vec::with_capacity(n_paths);
        for p in 0..n_paths {
            let pv = eval_paths.variances.as_ref().map(|v| v[p].as_slice());
            hedges.push(self.predict_path_hedges(&eval_paths.times, &eval_paths.spots[p], pv)?);
        }
        evaluate_hedging_strategy_with_excess_baseline(
            eval_paths,
            payoffs,
            &hedges,
            &self.config.friction,
            self.config.risk_measure,
            baseline_risk,
            Some(excess_baseline_risk),
        )
    }

    pub fn evaluate_payoff(
        &self,
        eval_paths: &HedgingPathBatch,
        payoff: &HedgingPayoff,
    ) -> Result<HedgingEvaluationReport, DeepHedgingError> {
        let payoffs = eval_paths.evaluate_payoff(payoff)?;
        self.evaluate(eval_paths, &payoffs)
    }
}

/// Path-signature optimal hedging engine. Entropic risk and smooth CVaR
/// preserve convexity under the supported convex trading costs. See
/// [`OceRiskMeasure::QuadraticMse`] for the mean–variance case.
pub struct SignatureHedgingEngine;

impl SignatureHedgingEngine {
    pub fn fit_with_payoffs(
        train_paths: &HedgingPathBatch,
        payoffs: &[f64],
        config: &SignatureHedgingConfig,
    ) -> Result<SignatureHedgingModel, DeepHedgingError> {
        let (n_paths, m, d) = train_paths.validate()?;
        config.validate(d)?;
        let layout = build_signature_layout(train_paths, config)?;
        let mut prob = ConvexSignatureProblem::new(train_paths, payoffs, &layout, config)?;
        let mut sol = solve_convex_signature_problem(&prob, false)?;

        let compute_shift_w = |p_ref: &ConvexSignatureProblem<'_>,
                               z_star: &[f64],
                               pay: &[f64]|
         -> Result<f64, DeepHedgingError> {
            if p_ref.has_cvar_w() {
                return Ok(z_star[p_ref.theta_dim]);
            }
            let w_theta = &z_star[..p_ref.theta_dim];
            let mut deltas = vec![0.0_f64; m * d];
            let hedges: Vec<Vec<Vec<f64>>> = (0..n_paths)
                .map(|p| {
                    p_ref.eval_path_deltas(w_theta, p, &mut deltas);
                    (0..m)
                        .map(|k| deltas[k * d..(k + 1) * d].to_vec())
                        .collect()
                })
                .collect();
            Ok(evaluate_hedging_strategy(
                train_paths,
                pay,
                &hedges,
                &config.friction,
                config.risk_measure,
                0.0,
            )?
            .oce_shift_w)
        };
        let oce_shift_w = compute_shift_w(&prob, &sol.z_star, payoffs)?;

        let (zero_liability_weights, zero_liability_w) = match config.baseline_mode {
            IndifferenceBaselineMode::ZeroHedge => {
                (Vec::new(), config.risk_measure.zero_wealth_shift_w())
            }
            IndifferenceBaselineMode::OptimalTrading => {
                // Only the liability changes. Keep the path features and discounted increments.
                prob.disc_payoffs.fill(0.0);
                let mut baseline = solve_convex_signature_problem(&prob, false)?;
                let shift = compute_shift_w(&prob, &baseline.z_star, &prob.disc_payoffs)?;
                baseline.z_star.truncate(prob.theta_dim);
                (baseline.z_star, shift)
            }
        };

        sol.z_star.truncate(prob.theta_dim);
        Ok(SignatureHedgingModel {
            weights: sol.z_star,
            oce_shift_w,
            zero_liability_weights,
            zero_liability_w,
            config: config.clone(),
            asset_dim: d,
            n_steps: m,
            feature_dim: layout.feature_dim,
            train_kkt_grad_inf_norm: sol.grad_inf_norm,
            train_iterations: sol.iterations,
            train_converged: sol.converged,
            layout,
        })
    }

    pub fn fit_payoff(
        train_paths: &HedgingPathBatch,
        payoff: &HedgingPayoff,
        config: &SignatureHedgingConfig,
    ) -> Result<SignatureHedgingModel, DeepHedgingError> {
        Self::fit_with_payoffs(train_paths, &train_paths.evaluate_payoff(payoff)?, config)
    }

    pub fn fit_and_evaluate(
        train_paths: &HedgingPathBatch,
        eval_paths: &HedgingPathBatch,
        payoff: &HedgingPayoff,
        config: &SignatureHedgingConfig,
    ) -> Result<(SignatureHedgingModel, HedgingEvaluationReport), DeepHedgingError> {
        let model = Self::fit_payoff(train_paths, payoff, config)?;
        let report = model.evaluate_payoff(eval_paths, payoff)?;
        Ok((model, report))
    }
}
