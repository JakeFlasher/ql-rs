//! Deep Hedging & Globally Convex Path-Signature Optimal Hedging under
//! Transaction Costs and Convex Optimized Certainty Equivalent (OCE) Risk Measures.
//!
//! Implements Buehler et al. (2019) and Bank--Dolinsky--Gokieli discrete-time
//! self-financing hedging markets with smooth proportional costs, quadratic market
//! impact, optional terminal liquidation, and smooth position limits under three
//! convex OCE objectives (Entropic risk / indifference pricing, Smooth
//! Rockafellar--Uryasev CVaR, and Quadratic Mean--Variance / MSE), featuring:
//! - [`SignatureHedgingEngine`]: globally convex time-augmented truncated Chen
//!   signature and Lyndon log-signature policies, solved via safeguarded damped Newton / L-BFGS
//!   with exact `<T: Real>` (`Dual`, `Dual2`, `TapeVar`) 1-/2-pass SVD-guarded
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
use ql_ad::Real;
use ql_math::{PhiloxRng, norm_cdf, norm_pdf};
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
            let mut mat = DMatrix::<f64>::zeros(asset_dim, asset_dim);
            for i in 0..asset_dim {
                for j in 0..asset_dim {
                    let v = self.quadratic_impact[i][j];
                    if !v.is_finite() {
                        return Err(DeepHedgingError::NonFinite("quadratic_impact"));
                    }
                    if (v - self.quadratic_impact[j][i]).abs() > 1e-10 * (1.0 + v.abs()) {
                        return Err(invalid("quadratic_impact matrix must be symmetric"));
                    }
                    mat[(i, j)] = 0.5 * (v + self.quadratic_impact[j][i]);
                }
            }
            if mat
                .symmetric_eigenvalues()
                .iter()
                .any(|&ev| !ev.is_finite() || ev < -1e-10)
            {
                return Err(invalid(
                    "quadratic_impact matrix must be positive semi-definite",
                ));
            }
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

    #[inline]
    fn prop_scale(&self, asset: usize, spot: f64, df: f64) -> f64 {
        let c = self.proportional_costs[asset];
        match self.cost_basis {
            ProportionalCostBasis::Notional => df * c * spot,
            ProportionalCostBasis::PerShare => df * c,
        }
    }
}

/// Convex Optimized Certainty Equivalent (OCE) risk measure
/// $\rho(X) = \inf_{w \in \mathbb{R}} \{ w + \mathbb{E}[v(-X - w)] \}$ applied to $X = W_T - Z_T$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum OceRiskMeasure {
    /// Entropic risk $\rho_\gamma(X) = \frac{1}{\gamma} \ln \mathbb{E}[e^{-\gamma X}]$ ($\gamma > 0$).
    Entropic { risk_aversion: f64 },
    /// Smooth Rockafellar--Uryasev CVaR $v_\alpha(u) = \frac{1}{1-\alpha}\text{softplus}_\eta(u)$ ($\alpha \in (0, 1)$, $\eta > 0$).
    SmoothCvar { alpha: f64, smoothing_eta: f64 },
    /// Cash-normalized Quadratic Mean--Variance / MSE OCE: $v(u) = u + \frac{\lambda}{2} u^2$ ($\lambda > 0$),
    /// yielding $w^* = \mathbb{E}[Z_T - W_T]$ and $\rho(W_T - Z_T) = \mathbb{E}[Z_T - W_T] + \frac{\lambda}{2}\operatorname{Var}(Z_T - W_T)$.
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
                (smoothing_eta / tail) * (-alpha * alpha.ln() - tail * (-alpha).ln_1p())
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
    /// Optimize $\rho(W_T^{(0)*}) = \inf_\delta \rho(W_T(\delta))$ (Buehler et al. 2019 Def. 2.4).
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
fn div_ieee_primal<T: Real>(a: T, b: T) -> T {
    let q = a / b;
    let p = a.val() / b.val();
    if q.val() == p || !p.is_finite() {
        q
    } else {
        T::from_f64(p) + (q - T::from_f64(q.val()))
    }
}

#[inline]
fn div_ieee_primal_f64<T: Real>(a: T, b: f64) -> T {
    let q = a / b;
    let p = a.val() / b;
    if q.val() == p || !p.is_finite() {
        q
    } else {
        T::from_f64(p) + (q - T::from_f64(q.val()))
    }
}

#[inline]
fn smooth_pos_real<T: Real>(x: T, eps: f64) -> T {
    if eps <= 0.0 {
        return x.max_val(T::zero());
    }
    let scale = x.val().abs().max(eps);
    let xs = div_ieee_primal_f64(x, scale);
    let es = eps / scale;
    let rs = (xs * xs + T::from_f64(es * es)).sqrt();
    if x.val() >= 0.0 {
        (x + rs * scale) * 0.5
    } else {
        div_ieee_primal(T::from_f64(0.5 * eps * es), rs - xs)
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
                let b: f64 = last.iter().zip(weights).map(|(&s, &w)| s * w).sum();
                smooth_pos_real(b - *strike, smoothing_eps)
            }
            Self::AsianCall {
                strike,
                asset_index,
                include_initial,
            } => {
                let start = usize::from(!*include_initial).min(path.len() - 1);
                let sl = &path[start..];
                let avg = sl.iter().map(|s| s[*asset_index]).sum::<f64>() / (sl.len() as f64);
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
                                dfs[k + 1] * (self.dividend_yields[i] * dt).exp() * path[k + 1][i]
                                    - dfs[k] * path[k][i]
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        (dfs, ds_all)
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
            if !v.is_finite() || !vt.is_finite() || (v - vt).abs() > 1e-8 || v.abs() > 1.0 + 1e-8 {
                return Err(invalid("correlation matrix must be symmetric in [-1, 1]"));
            }
        }
    }
    let mut l = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        let mut diag_sq = mat[i][i];
        for k in 0..i {
            diag_sq -= l[(i, k)] * l[(i, k)];
        }
        if !diag_sq.is_finite() || diag_sq < -1e-12 {
            return Err(invalid("correlation matrix is not positive semi-definite"));
        }
        if diag_sq <= 1e-15 {
            for j in (i + 1)..n {
                let mut s = 0.5 * (mat[j][i] + mat[i][j]);
                for k in 0..i {
                    s -= l[(j, k)] * l[(i, k)];
                }
                if !s.is_finite() || s.abs() > 1e-10 {
                    return Err(invalid("correlation matrix is not positive semi-definite"));
                }
            }
            continue;
        }
        let diag = diag_sq.sqrt();
        l[(i, i)] = diag;
        for j in (i + 1)..n {
            let mut s = 0.5 * (mat[j][i] + mat[i][j]);
            for k in 0..i {
                s -= l[(j, k)] * l[(i, k)];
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
    let (df_r, df_q) = ((-rate * tau).exp(), (-dividend * tau).exp());
    if tau <= 1e-15 || vol <= 1e-15 {
        let diff = spot * df_q - strike * df_r;
        return Ok(if is_call {
            (
                diff.max(0.0),
                if diff > 0.0 {
                    df_q
                } else if diff < 0.0 {
                    0.0
                } else {
                    0.5 * df_q
                },
                0.0,
            )
        } else {
            (
                (-diff).max(0.0),
                if diff < 0.0 {
                    -df_q
                } else if diff > 0.0 {
                    0.0
                } else {
                    -0.5 * df_q
                },
                0.0,
            )
        });
    }
    if strike <= 0.0 {
        return Ok(if is_call {
            (spot * df_q, df_q, 0.0)
        } else {
            (0.0, 0.0, 0.0)
        });
    }
    let s_rt = vol * tau.sqrt();
    let d1 = ((spot / strike).ln() + (rate - dividend + 0.5 * vol * vol) * tau) / s_rt;
    let d2 = d1 - s_rt;
    let nd1 = norm_cdf(d1);
    let gamma = df_q * norm_pdf(d1) / (spot * s_rt);
    if is_call {
        Ok((
            spot * df_q * nd1 - strike * df_r * norm_cdf(d2),
            df_q * nd1,
            gamma,
        ))
    } else {
        Ok((
            strike * df_r * norm_cdf(-d2) - spot * df_q * norm_cdf(-d1),
            df_q * (nd1 - 1.0),
            gamma,
        ))
    }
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
    let leland_number = (8.0 / std::f64::consts::PI).sqrt() * c_prop_one_way / (vol * dt.sqrt());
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
    let ww = (1.5 * (-rate * maturity).exp() * c_prop_one_way * spot * bsm_gamma * bsm_gamma
        / risk_aversion)
        .max(0.0)
        .cbrt();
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
    let us = div_ieee_primal_f64(u, scale);
    let es = eps / scale;
    let rs = (us * us + T::from_f64(es * es)).sqrt();
    u * div_ieee_primal(us, rs + es)
}

#[inline]
fn smooth_abs_deriv_real<T: Real>(u: T, eps: f64) -> T {
    let scale = u.val().abs().max(eps);
    let us = div_ieee_primal_f64(u, scale);
    let es = eps / scale;
    div_ieee_primal(us, (us * us + T::from_f64(es * es)).sqrt())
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

#[inline]
fn softplus_real<T: Real>(u: T, eta: f64) -> T {
    let z = div_ieee_primal_f64(u, eta);
    if z.val() >= 0.0 {
        u + (-z).exp().ln_1p() * eta
    } else {
        z.exp().ln_1p() * eta
    }
}

/// Returns `(sig, tail, is_nonneg)` where `tail = 1 - sig` for `z.val() >= 0` and
/// `tail = sig` for `z.val() < 0`, avoiding subtractive cancellation in both tails.
#[inline]
fn sigmoid_and_tail_real<T: Real>(z: T) -> (T, T, bool) {
    if z.val() >= 0.0 {
        let e = (-z).exp();
        let denom = T::one() + e;
        (
            div_ieee_primal(T::one(), denom),
            div_ieee_primal(e, denom),
            true,
        )
    } else {
        let e = z.exp();
        let sig = div_ieee_primal(e, T::one() + e);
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
    (var, var + excess / ((1.0 - alpha) * (n as f64)))
}

fn solve_optimal_smooth_cvar_w(losses: &[f64], alpha: f64, eta: f64) -> f64 {
    if losses.is_empty()
        || !alpha.is_finite()
        || alpha <= 0.0
        || alpha >= 1.0
        || !eta.is_finite()
        || eta <= 0.0
        || losses.iter().any(|l| !l.is_finite())
    {
        return f64::NAN;
    }
    let (var_init, _) = empirical_var_cvar(losses, alpha);
    let n_f = losses.len() as f64;
    let inv_n = 1.0 / n_f;
    let target = 1.0 - alpha;
    let logit_pad = (alpha / target).ln().abs() + 20.0;
    let min_l = losses.iter().copied().fold(f64::INFINITY, f64::min);
    let max_l = losses.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut lo = min_l - logit_pad * eta;
    let mut hi = max_l + logit_pad * eta;
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return var_init;
    }
    let eval_f_d = |w: f64| -> (f64, f64) {
        let (mut n_pos, mut pos_comp, mut neg_sig, mut deriv) = (0usize, 0.0, 0.0, 0.0);
        for &l in losses {
            let z = (l - w) / eta;
            let e = (-z.abs()).exp();
            let denom = 1.0 + e;
            if z >= 0.0 {
                n_pos += 1;
                pos_comp += e / denom;
            } else {
                neg_sig += e / denom;
            }
            deriv += (e / (denom * denom)) / eta;
        }
        let f = ((n_pos as f64 - n_f * target) + (neg_sig - pos_comp)) * inv_n;
        (f, deriv * inv_n)
    };
    let mut w = var_init.clamp(lo, hi);
    for _ in 0..128 {
        let (f, d) = eval_f_d(w);
        if f == 0.0 {
            if d == 0.0 {
                let mut max_below = f64::NEG_INFINITY;
                let mut min_above = f64::INFINITY;
                for &l in losses {
                    if l < w {
                        max_below = max_below.max(l);
                    } else {
                        min_above = min_above.min(l);
                    }
                }
                if max_below.is_finite() && min_above.is_finite() {
                    w = 0.5 * (max_below + min_above);
                }
            }
            break;
        }
        if f > 0.0 {
            lo = lo.max(w);
        } else {
            hi = hi.min(w);
        }
        let width = hi - lo;
        let w_tol = 2.0 * f64::EPSILON * w.abs().max(eta);
        if width <= w_tol || (d > 0.0 && (f / d).abs() <= w_tol) {
            break;
        }
        let mid = 0.5 * (lo + hi);
        let cand = if d > 0.0 {
            let step = f / d;
            let next = w + step;
            if next > lo && next < hi && (width <= 4.0 * eta || step.abs() >= 0.05 * width) {
                next
            } else {
                mid
            }
        } else {
            mid
        };
        if cand == w || !(cand > lo && cand < hi) {
            break;
        }
        w = cand;
    }
    if hi > lo && (hi - lo) <= 8.0 * f64::EPSILON * w.abs().max(eta) {
        let mut best_w = w;
        let mut best_abs_f = eval_f_d(w).0.abs();
        for cand in [lo, hi] {
            let af = eval_f_d(cand).0.abs();
            if af < best_abs_f {
                best_abs_f = af;
                best_w = cand;
            }
        }
        w = best_w;
    }
    w
}

/// Evaluate OCE risk value, optimal/supplied shift $w$, per-path weights $a_p = \partial\rho/\partial L_p$,
/// and $\partial\rho/\partial w$.
fn evaluate_oce_risk_and_weights(
    losses: &[f64],
    risk: OceRiskMeasure,
    fixed_w: Option<f64>,
) -> Result<(f64, f64, Vec<f64>, f64), DeepHedgingError> {
    let n = losses.len();
    if n == 0 || losses.iter().any(|l| !l.is_finite()) {
        return Err(DeepHedgingError::NonFinite("OCE loss vector"));
    }
    let inv_n = 1.0 / (n as f64);
    match risk {
        OceRiskMeasure::Entropic { risk_aversion: g } => {
            let m = losses
                .iter()
                .map(|&l| g * l)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut exps: Vec<f64> = losses.iter().map(|&l| (g * l - m).exp()).collect();
            let sum_e: f64 = exps.iter().sum();
            if !sum_e.is_finite() || sum_e <= 0.0 {
                return Err(DeepHedgingError::NonFinite("entropic log-sum-exp"));
            }
            let rho = (m + (sum_e * inv_n).ln()) / g;
            let inv_s = 1.0 / sum_e;
            for e in &mut exps {
                *e *= inv_s;
            }
            Ok((rho, rho, exps, 0.0))
        }
        OceRiskMeasure::SmoothCvar {
            alpha,
            smoothing_eta: eta,
        } => {
            let w = fixed_w.unwrap_or_else(|| solve_optimal_smooth_cvar_w(losses, alpha, eta));
            let inv_tail = 1.0 / (1.0 - alpha);
            let (mut sum_v, mut pos_comp_sum, mut neg_sig_sum) = (0.0, 0.0, 0.0);
            let mut n_pos = 0usize;
            let mut weights = Vec::with_capacity(n);
            for &l in losses {
                let u = l - w;
                let z = u / eta;
                let e = (-z.abs()).exp();
                let denom = 1.0 + e;
                let (sp, sig) = if z >= 0.0 {
                    n_pos += 1;
                    pos_comp_sum += e / denom;
                    (u + eta * e.ln_1p(), 1.0 / denom)
                } else {
                    let s = e / denom;
                    neg_sig_sum += s;
                    (eta * e.ln_1p(), s)
                };
                sum_v += inv_tail * sp;
                weights.push(inv_n * inv_tail * sig);
            }
            let count_diff = (n as f64) * (1.0 - alpha) - (n_pos as f64);
            let d_obj_dw = (count_diff + (pos_comp_sum - neg_sig_sum)) * (inv_n * inv_tail);
            Ok((w + inv_n * sum_v, w, weights, d_obj_dw))
        }
        OceRiskMeasure::QuadraticMse {
            variance_weight: lam,
        } => {
            let mean_l = losses.iter().sum::<f64>() * inv_n;
            let mut var_acc = 0.0;
            let weights: Vec<f64> = losses
                .iter()
                .map(|&l| {
                    let diff = l - mean_l;
                    var_acc += diff * diff;
                    inv_n * (1.0 + lam * diff)
                })
                .collect();
            Ok((mean_l + 0.5 * lam * var_acc * inv_n, mean_l, weights, 0.0))
        }
    }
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

/// Evaluate per-path hedges `hedges[path][step][asset]` ($N \times M \times d$) on `batch`.
pub fn evaluate_hedging_strategy(
    batch: &HedgingPathBatch,
    payoffs: &[f64],
    hedges: &[Vec<Vec<f64>>],
    friction: &FrictionConfig,
    risk_measure: OceRiskMeasure,
    baseline_risk: f64,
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
    if !baseline_risk.is_finite() {
        return Err(DeepHedgingError::NonFinite("baseline_risk"));
    }

    let (dfs, ds_all) = batch.discounted_increments_and_dfs();
    let df_t = dfs[m];
    let inv_n = 1.0 / (n_paths as f64);
    let (mut unfunded_pnl, mut losses) = (Vec::with_capacity(n_paths), Vec::with_capacity(n_paths));
    let (mut s_pay, mut s_gain, mut s_prop, mut s_quad, mut s_tsh, mut s_tnot) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut init_hedge, mut sum_abs, mut max_abs) =
        (vec![0.0_f64; d], vec![0.0_f64; d], vec![0.0_f64; d]);
    let mut trade = vec![0.0_f64; d];
    let mut prev = vec![0.0_f64; d];

    for p in 0..n_paths {
        if hedges[p].len() != m {
            return Err(dim_err(m, hedges[p].len(), "hedges steps"));
        }
        prev.fill(0.0);
        let (mut gain, mut prop_c, mut quad_c, mut t_sh, mut t_not) = (0.0, 0.0, 0.0, 0.0, 0.0);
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
                    gain += cur * ds_all[p][k][i];
                }
                let du = cur - prev[i];
                trade[i] = du;
                t_sh += du.abs();
                t_not += s_k[i] * du.abs();
                let c_sc = friction.prop_scale(i, s_k[i], dfs[k]);
                if c_sc > 0.0 {
                    prop_c += c_sc * smooth_abs_val_d1_d2(du, friction.smoothing_eps).0;
                }
                prev[i] = cur;
            }
            if friction.has_quadratic() {
                let q_term: f64 = (0..d)
                    .map(|i| {
                        (0..d)
                            .map(|j| trade[i] * friction.quadratic_impact[i][j] * trade[j])
                            .sum::<f64>()
                    })
                    .sum();
                quad_c += 0.5 * dfs[k] * q_term;
            }
        }
        let disc_z = df_t * payoffs[p];
        if !disc_z.is_finite() {
            return Err(DeepHedgingError::NonFinite("payoffs"));
        }
        let pnl = gain - prop_c - quad_c - disc_z;
        unfunded_pnl.push(pnl);
        losses.push(-pnl);
        s_pay += disc_z;
        s_gain += gain;
        s_prop += prop_c;
        s_quad += quad_c;
        s_tsh += t_sh;
        s_tnot += t_not;
    }

    let (hedged_risk, oce_shift_w, _, _) =
        evaluate_oce_risk_and_weights(&losses, risk_measure, None)?;
    let indifference_price = hedged_risk - baseline_risk;
    let funded_pnl: Vec<f64> = unfunded_pnl
        .iter()
        .map(|&x| indifference_price + x)
        .collect();
    let funded_losses: Vec<f64> = funded_pnl.iter().map(|&x| -x).collect();
    let mean_u = unfunded_pnl.iter().sum::<f64>() * inv_n;
    let std_u = (unfunded_pnl
        .iter()
        .map(|&x| (x - mean_u).powi(2))
        .sum::<f64>()
        * inv_n)
        .max(0.0)
        .sqrt();
    let (var_95, cvar_95) = empirical_var_cvar(&losses, 0.95);
    let (_, cvar_99) = empirical_var_cvar(&losses, 0.99);
    let (_, funded_cvar_95) = empirical_var_cvar(&funded_losses, 0.95);
    for v in &mut init_hedge {
        *v *= inv_n;
    }
    for v in &mut sum_abs {
        *v *= inv_n / (m as f64);
    }

    Ok(HedgingEvaluationReport {
        mean_hedging_error: funded_pnl.iter().sum::<f64>() * inv_n,
        hedging_error_std: std_u,
        hedging_error_rmse: (funded_pnl.iter().map(|&x| x * x).sum::<f64>() * inv_n).sqrt(),
        unfunded_pnl,
        funded_pnl,
        hedged_risk,
        baseline_risk,
        indifference_price,
        oce_shift_w,
        mean_payoff: s_pay * inv_n,
        mean_trading_gains: s_gain * inv_n,
        mean_proportional_cost: s_prop * inv_n,
        mean_quadratic_cost: s_quad * inv_n,
        mean_total_transaction_cost: (s_prop + s_quad) * inv_n,
        mean_turnover_shares: s_tsh * inv_n,
        mean_turnover_notional: s_tnot * inv_n,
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
    baseline_risk: f64,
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
    evaluate_hedging_strategy(
        batch,
        &payoffs,
        &hedges,
        friction,
        risk_measure,
        baseline_risk,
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
        risk_measure.zero_wealth_risk(),
    )
}

// ---------------------------------------------------------------------------
// Policy Architecture 1: Globally Convex Path-Signature Optimal Hedging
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

/// Linear parameterization mode preserving strict global convexity in $(\Theta, w)$.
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
            _ => {}
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct SignatureFeatureLayout {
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
    let (_, _, d) = batch.validate()?;
    let spot_anchor = batch.spots[0][0].clone();
    let var_anchor = if config.include_variance_channel
        && !matches!(
            config.basis,
            SignatureHedgingBasis::MarkovianSpotPoly { .. }
        ) {
        batch.variances.as_ref().map(|v| v[0][0].clone())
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

fn build_augmented_path_f64(
    layout: &SignatureFeatureLayout,
    times: &[f64],
    path_spots: &[Vec<f64>],
    path_vars: Option<&[Vec<f64>]>,
) -> Result<Vec<Vec<f64>>, DeepHedgingError> {
    let m = times.len() - 1;
    let d = layout.spot_anchor.len();
    let t0 = times[0];
    let span = (times[m] - t0).max(1e-12);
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
    recurrent_inertia: f64,
    policy_mode: SignaturePolicyMode,
) -> Result<Vec<Vec<f64>>, DeepHedgingError> {
    let augmented = build_augmented_path_f64(layout, times, path_spots, path_vars)?;
    compute_path_features(layout, &augmented, recurrent_inertia, policy_mode)
}

fn compute_path_features<T: Real>(
    layout: &SignatureFeatureLayout,
    augmented: &[impl AsRef<[T]>],
    recurrent_inertia: f64,
    policy_mode: SignaturePolicyMode,
) -> Result<Vec<Vec<T>>, DeepHedgingError> {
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
                let mut feat = Vec::with_capacity(layout.feature_dim);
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

/// Fitted globally convex path-signature hedging model.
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
    pub train_kkt_grad_inf_norm: f64,
    pub train_iterations: usize,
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
        let (d, f_dim) = (self.asset_dim, self.feature_dim);
        if d == 0
            || f_dim == 0
            || d != self.layout.spot_anchor.len()
            || f_dim != self.layout.feature_dim
        {
            return Err(invalid("inconsistent SignatureHedgingModel dimensions"));
        }
        let m = times.len() - 1;
        if matches!(self.config.policy_mode, SignaturePolicyMode::TimeIndexed) {
            if self.n_steps == 0 {
                return Err(invalid(
                    "TimeIndexed SignatureHedgingModel requires n_steps >= 1",
                ));
            }
            if m != self.n_steps {
                return Err(dim_err(self.n_steps, m, "predict_path_hedges n_steps"));
            }
        }
        let expected_weights_len = match self.config.policy_mode {
            SignaturePolicyMode::TimeIndexed => self
                .n_steps
                .saturating_sub(1)
                .checked_mul(d)
                .and_then(|v| v.checked_mul(f_dim))
                .and_then(|v| v.checked_add(d))
                .ok_or_else(|| invalid("SignatureHedgingModel weights dimension overflow"))?,
            SignaturePolicyMode::SharedWeights => d
                .checked_mul(f_dim)
                .ok_or_else(|| invalid("SignatureHedgingModel weights dimension overflow"))?,
        };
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
        let feats = compute_path_features_f64(
            &self.layout,
            times,
            path_spots,
            path_vars,
            self.config.recurrent_inertia,
            self.config.policy_mode,
        )?;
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
        let baseline_risk = match self.config.baseline_mode {
            IndifferenceBaselineMode::ZeroHedge => self.config.risk_measure.zero_wealth_risk(),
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
                evaluate_hedging_strategy(
                    eval_paths,
                    &zeros,
                    &bh,
                    &self.config.friction,
                    self.config.risk_measure,
                    0.0,
                )?
                .hedged_risk
            }
        };
        let mut hedges = Vec::with_capacity(n_paths);
        for p in 0..n_paths {
            let pv = eval_paths.variances.as_ref().map(|v| v[p].as_slice());
            hedges.push(self.predict_path_hedges(&eval_paths.times, &eval_paths.spots[p], pv)?);
        }
        evaluate_hedging_strategy(
            eval_paths,
            payoffs,
            &hedges,
            &self.config.friction,
            self.config.risk_measure,
            baseline_risk,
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

/// Globally convex path-signature optimal hedging engine.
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
        let prob = ConvexSignatureProblem::new(train_paths, payoffs, &layout, config)?;
        let sol = solve_convex_signature_problem(&prob, false)?;
        let weights = sol.z_star[..prob.theta_dim].to_vec();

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
                let zeros = vec![0.0_f64; n_paths];
                let bprob = ConvexSignatureProblem::new(train_paths, &zeros, &layout, config)?;
                let bsol = solve_convex_signature_problem(&bprob, false)?;
                let bshift = compute_shift_w(&bprob, &bsol.z_star, &zeros)?;
                (bsol.z_star[..bprob.theta_dim].to_vec(), bshift)
            }
        };

        Ok(SignatureHedgingModel {
            weights,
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
