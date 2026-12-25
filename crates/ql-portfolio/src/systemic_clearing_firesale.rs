//! Systemic clearing-network, overlapping-portfolio fire-sale, and CCP default-fund
//! waterfall contagion engine.
//!
//! Combines:
//! - Interbank clearing with bankruptcy deadweight costs (Eisenberg & Noe 2001;
//!   Rogers & Veraart 2013),
//! - Multi-asset overlapping-portfolio fire-sale price impact and leverage /
//!   cash-shortfall de-leveraging (Cifuentes, Ferrucci & Shin 2005; Feinstein 2017;
//!   Cont & Schaanning 2017),
//! - Central counterparty (CCP) default-fund waterfall coupling feeding member charges
//!   into liquid buffers,
//! - Order-preserving Tarski lattice computation of both the Pareto-dominant Greatest
//!   Clearing Equilibrium and worst-case Least Clearing Equilibrium to certify
//!   uniqueness versus self-fulfilling multiplicity, and
//! - Active-regime M-matrix fixed-Jacobian Newton--IFT differentiation across
//!   `f64`, `Dual<N>`, `Dual2<N>`, and reverse-mode `TapeVar<f64>` with zero
//!   iteration taping and [`TapeScope::rollback_on_err`] hygiene.

use ql_ad::{Dual2, Real, TapeScope};
use rayon::prelude::*;
use std::fmt;

/// Maximum supported number of financial institutions in a systemic clearing network.
pub const MAX_SYSTEMIC_INSTITUTIONS: usize = 512;

/// Maximum supported number of illiquid asset classes in overlapping portfolios.
pub const MAX_SYSTEMIC_ASSETS: usize = 256;

/// Maximum supported number of stress scenarios in a single parallel sweep.
pub const MAX_SYSTEMIC_STRESS_SCENARIOS: usize = 16_384;

/// Typed failure contract for the systemic clearing, fire-sale, and CCP waterfall engine.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SystemicClearingError {
    /// Structural or financial domain violation in the supplied specification or config.
    #[error("invalid systemic clearing input: {0}")]
    InvalidInput(&'static str),
    /// Problem dimension exceeds safety caps.
    #[error("dimension cap exceeded: {kind} ({actual} > {max})")]
    DimensionCapExceeded {
        /// Name of the bounded dimension.
        kind: &'static str,
        /// Supplied dimension length.
        actual: usize,
        /// Maximum supported length.
        max: usize,
    },
    /// Converged equilibrium lies on a non-differentiable regime-switching kink.
    #[error(
        "degenerate regime-switching boundary detected ({kind}, index={index}, margin={margin:.3e})"
    )]
    DegenerateRegimeBoundary {
        /// Description of the active-set switching boundary.
        kind: &'static str,
        /// Institution, asset, or tranche index.
        index: usize,
        /// Normalized distance to the kink.
        margin: f64,
    },
    /// Active-regime coupled Jacobian is singular or numerically rank-deficient.
    #[error("singular active-regime coupled Jacobian (min_pivot={min_pivot:.3e})")]
    SingularJacobian {
        /// Smallest pivot magnitude observed during LU factorization.
        min_pivot: f64,
    },
    /// Tarski fixed-point / Newton solver failed to meet tolerance within budget.
    #[error(
        "clearing equilibrium solver did not converge (residual={residual:.3e}, iterations={iterations})"
    )]
    ConvergenceFailed {
        /// Final infinity-norm fixed-point residual.
        residual: f64,
        /// Number of iterations performed.
        iterations: usize,
    },
    /// Non-finite primal or derivative lane encountered during evaluation or IFT lifting.
    #[error("non-finite value encountered during {stage}")]
    NonFiniteOutput {
        /// Pipeline stage where the non-finite value occurred.
        stage: &'static str,
    },
}

/// Inverse-demand price impact curve mapping aggregate liquidated volume `Q_m` to price `S_m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PriceImpactModel {
    /// Exponential inverse demand (Cifuentes--Ferrucci--Shin 2005):
    /// `S_m(Q_m) = S_{m,0} * exp(-gamma_m * Q_m)`.
    Exponential,
    /// Clipped linear inverse demand (Cont & Schaanning 2017):
    /// `S_m(Q_m) = S_{m,0} * max(linear_price_floor_fraction, 1 - gamma_m * Q_m)`.
    ClippedLinear,
}

/// Stage placement of Variation Margin Gains Haircutting (VMGH) in the CCP default waterfall.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VmghPlacement {
    /// Defaulter IM -> VMGH -> Defaulter DF -> CCP SITG -> Surviving DF -> Assessment Calls.
    #[default]
    AfterDefaulterIm,
    /// Defaulter IM -> Defaulter DF -> CCP SITG -> VMGH -> Surviving DF -> Assessment Calls.
    BeforeMutualization,
    /// Defaulter IM -> Defaulter DF -> CCP SITG -> Surviving DF -> Assessment Calls -> VMGH.
    AfterAssessmentCalls,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaterfallStage {
    Vmgh,
    DefaulterDfAndSitg,
    Mutualization,
}

impl VmghPlacement {
    #[inline]
    fn stage_order(self) -> [WaterfallStage; 3] {
        match self {
            Self::AfterDefaulterIm => [
                WaterfallStage::Vmgh,
                WaterfallStage::DefaulterDfAndSitg,
                WaterfallStage::Mutualization,
            ],
            Self::BeforeMutualization => [
                WaterfallStage::DefaulterDfAndSitg,
                WaterfallStage::Vmgh,
                WaterfallStage::Mutualization,
            ],
            Self::AfterAssessmentCalls => [
                WaterfallStage::DefaulterDfAndSitg,
                WaterfallStage::Mutualization,
                WaterfallStage::Vmgh,
            ],
        }
    }
}

/// Binding constraint driving interior partial liquidation for a solvent institution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiquidationDriver {
    /// Cash-flow shortfall liquidation (`bar_p_i + tau_i - e_i - (Pi^T p)_i > 0`).
    CashShortfall,
    /// Risk-weighted leverage / maintenance-margin cap de-leveraging (`lambda_max_i`).
    LeverageCap,
}

/// Active clearing-and-liquidation regime of an institution at equilibrium.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeRegime {
    /// Solvent (`xi_i = 1`) with zero asset liquidation (`theta_i = 0`).
    SolventNoLiquidation,
    /// Solvent (`xi_i = 1`) with strictly interior partial liquidation (`0 < theta_i < 1`).
    SolventPartialLiquidation {
        /// Binding liquidation constraint inside the interior regime.
        driver: LiquidationDriver,
    },
    /// Solvent (`xi_i = 1`) forced to liquidate its entire liquidatable slice (`theta_i = 1`).
    SolventFullLiquidation,
    /// Defaulting (`xi_i < 1`, `E_i = 0`) with full liquidation (`theta_i = 1`) and
    /// Rogers--Veraart recovery efficiencies `(alpha_i, beta_i)`.
    Defaulting,
}

impl fmt::Display for NodeRegime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SolventNoLiquidation => f.write_str("S_0"),
            Self::SolventPartialLiquidation {
                driver: LiquidationDriver::CashShortfall,
            } => f.write_str("S_liq(cash)"),
            Self::SolventPartialLiquidation {
                driver: LiquidationDriver::LeverageCap,
            } => f.write_str("S_liq(leverage)"),
            Self::SolventFullLiquidation => f.write_str("S_1"),
            Self::Defaulting => f.write_str("D_+"),
        }
    }
}

/// Extremal Tarski lattice clearing equilibrium branch selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClearingEquilibriumBranch {
    /// Pareto-dominant Greatest Clearing Equilibrium (iterating downward from `(bar_p, 0, S_0)`).
    Greatest,
    /// Worst-case self-fulfilling Least Clearing Equilibrium (iterating upward from `(0, 1, S_min)`).
    Least,
}

/// Central counterparty (CCP) default-fund waterfall specification coupled to the clearing network.
#[derive(Clone, Debug, PartialEq)]
pub struct CcpWaterfallSpec<T: Real = f64> {
    /// Close-out market loss incurred by the CCP upon default of member `i` (`>= 0`).
    pub member_default_loss: Vec<T>,
    /// Prefunded initial margin posted by member `i` (`>= 0`).
    pub initial_margin: Vec<T>,
    /// Prefunded default-fund contribution posted by member `i` (`>= 0`).
    pub default_fund: Vec<T>,
    /// Positive variation-margin gains of member `i` eligible for VMGH (`>= 0`; empty means all zero).
    pub vmgh_eligible_gains: Vec<T>,
    /// Maximum haircut fraction in `[0, 1]` applied to `vmgh_eligible_gains`.
    pub vmgh_haircut_cap: T,
    /// CCP skin-in-the-game equity tranche (`>= 0`).
    pub skin_in_the_game: T,
    /// Maximum capped assessment call on member `i` (`>= 0`; empty means all zero).
    pub assessment_caps: Vec<T>,
    /// Stage ordering of VMGH relative to defaulter DF and mutualization tranches.
    pub vmgh_placement: VmghPlacement,
}

/// Full input specification for the coupled clearing, fire-sale, and CCP contagion engine.
#[derive(Clone, Debug, PartialEq)]
pub struct SystemicClearingSpec<T: Real = f64> {
    /// Pre-shock liquid cash / reserve buffers `e_i >= 0` (length `N`).
    pub liquid_buffers: Vec<T>,
    /// Overlapping illiquid holdings `X_{im} >= 0` in physical units (shape `N x M`;
    /// may be empty when `M == 0`).
    pub illiquid_holdings: Vec<Vec<T>>,
    /// Pre-shock illiquid asset prices `S_{m,0} > 0` (length `M`).
    pub initial_prices: Vec<T>,
    /// Inter-institution nominal liability matrix `L_{ij} >= 0` owed by `i` to `j`,
    /// with zero diagonal `L_{ii} = 0` (shape `N x N`).
    pub interbank_liabilities: Vec<Vec<T>>,
    /// External nominal liabilities `l_i^{ext} >= 0` owed outside the `N`-institution network.
    pub external_liabilities: Vec<T>,
    /// Rogers--Veraart default recovery efficiencies on liquid inflows `alpha_i in (0, 1]`.
    pub liquid_recovery_alpha: Vec<T>,
    /// Rogers--Veraart default recovery efficiencies on illiquid holdings `beta_i in (0, 1]`.
    pub illiquid_recovery_beta: Vec<T>,
    /// Optional per-position liquidation slicing weights `w_{im}^{liq} in [0, 1]` (shape `N x M`;
    /// empty defaults to all `1.0`).
    pub liquidation_weights: Vec<Vec<T>>,
    /// Optional per-institution risky-asset leverage caps `lambda_{max, i} >= 1.0` (length `N`,
    /// or empty for unconstrained leverage).
    pub leverage_caps: Vec<Option<T>>,
    /// Risk weight `omega_ib in [0, 1]` assigned to interbank claims in the leverage constraint
    /// (Cifuentes--Ferrucci--Shin 2005 uses `1.0`).
    pub interbank_risk_weight: T,
    /// Inverse-demand price impact curve family.
    pub impact_model: PriceImpactModel,
    /// Non-negative asset price-impact coefficients `gamma_m >= 0` (length `M`).
    pub impact_gamma: Vec<T>,
    /// Price floor fraction in `[0, 1)` for [`PriceImpactModel::ClippedLinear`].
    pub linear_price_floor_fraction: T,
    /// Optional CCP default-fund waterfall coupled into members' liquid buffers.
    pub ccp_waterfall: Option<CcpWaterfallSpec<T>>,
}

/// Solver tolerances and differentiability enforcement settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SystemicClearingConfig {
    /// Infinity-norm fixed-point convergence tolerance (default `1e-13`).
    pub tol: f64,
    /// Maximum number of monotone Tarski lattice iterations per branch (default `10_000`).
    pub max_iterations: usize,
    /// Maximum damped Newton polish iterations per polish attempt (default `32`).
    pub max_newton_steps: usize,
    /// Normalized regime-switching boundary margin threshold for kink detection (default `1e-9`).
    pub regime_boundary_tol: f64,
    /// L1 gap threshold classifying distinct Greatest and Least equilibria (default `1e-10`).
    pub multiplicity_tol: f64,
    /// When `true`, reject [`SystemicClearingError::DegenerateRegimeBoundary`] even on pure
    /// primal `f64` evaluations. Automatically enforced whenever active AD inputs are present.
    pub require_smooth_regime: bool,
}

impl Default for SystemicClearingConfig {
    fn default() -> Self {
        Self {
            tol: 1e-13,
            max_iterations: 10_000,
            max_newton_steps: 32,
            regime_boundary_tol: 1e-9,
            multiplicity_tol: 1e-10,
            require_smooth_regime: false,
        }
    }
}

/// Realized CCP waterfall tranche consumption and per-member cash charges at equilibrium.
#[derive(Clone, Debug, PartialEq)]
pub struct CcpWaterfallOutcome<T: Real = f64> {
    /// Total close-out loss generated by defaulting members.
    pub total_defaulter_loss: T,
    /// Loss absorbed by defaulters' own initial margin.
    pub defaulter_im_used: T,
    /// Loss absorbed by Variation Margin Gains Haircutting across surviving members.
    pub vmgh_used: T,
    /// Loss absorbed by defaulters' own default-fund contributions.
    pub defaulter_df_used: T,
    /// Loss absorbed by the CCP's skin-in-the-game tranche.
    pub ccp_sitg_used: T,
    /// Loss mutualized across surviving members' default-fund contributions.
    pub surviving_df_mutualized: T,
    /// Loss covered by surviving members' capped assessment calls.
    pub assessment_calls_used: T,
    /// Residual uncovered CCP loss beyond all waterfall layers.
    pub uncovered_ccp_loss: T,
    /// Total CCP waterfall charge `tau_i^{ccp}` levied on each institution `i`.
    pub member_ccp_charges: Vec<T>,
}

/// Complete clearing, fire-sale, equity, and conservation report for one extremal equilibrium.
#[derive(Clone, Debug, PartialEq)]
pub struct SystemicClearingEquilibrium<T: Real = f64> {
    /// Clearing payments `p_i^* = xi_i^* * bar_p_i` toward original obligations (length `N`).
    pub payments: Vec<T>,
    /// Recovery / payment ratios `xi_i^* in [0, 1]` (length `N`).
    pub recovery_ratios: Vec<T>,
    /// Total external payments `p_i^{ext,*}` including cash CCP charges (length `N`).
    pub external_payments: Vec<T>,
    /// Interbank inflows `(Pi^T p^*)_i = sum_k L_{ki} xi_k^*` received by each institution `i`.
    pub interbank_inflows: Vec<T>,
    /// Post-CCP effective liquid buffers `e_i^{eff} = e_i - tau_i^{cash}` (length `N`).
    pub effective_buffers: Vec<T>,
    /// Total liquid inflows `inflow_i = e_i^{eff} + (Pi^T p^*)_i` (length `N`).
    pub total_liquid_inflows: Vec<T>,
    /// Mark-to-market illiquid holdings value `V_i(S^*) = sum_m X_{im} S_m^*` (length `N`).
    pub illiquid_portfolio_values: Vec<T>,
    /// Liquidation fractions `theta_i^* in [0, 1]` (length `N`).
    pub liquidation_fractions: Vec<T>,
    /// Aggregate liquidated asset volumes `Q_m^* = sum_i w_{im}^{liq} theta_i^* X_{im}` (length `M`).
    pub aggregate_liquidated_volumes: Vec<T>,
    /// Equilibrium clearing prices `S_m^*` (length `M`).
    pub clearing_prices: Vec<T>,
    /// Post-clearing institution equities `E_i^*` (`0` for defaulting nodes; length `N`).
    pub equities: Vec<T>,
    /// Active equilibrium regime partition across all `N` institutions.
    pub regimes: Vec<NodeRegime>,
    /// CCP default-fund waterfall realization if a CCP was coupled.
    pub ccp_outcome: Option<CcpWaterfallOutcome<T>>,
    /// Total payment shortfall `sum_i (bar_p_i - p_i^*)`.
    pub total_payment_shortfall: T,
    /// Total external creditor shortfall `sum_i (1 - xi_i^*) l_i^{ext}`.
    pub external_creditor_shortfall: T,
    /// Total fire-sale mark-to-market loss `sum_{i,m} X_{im} (S_{m,0} - S_m^*)`.
    pub fire_sale_mtm_loss: T,
    /// Total Rogers--Veraart bankruptcy deadweight loss across defaulting nodes.
    pub bankruptcy_deadweight_loss: T,
    /// Total cash/debt waterfall drain paid by institutions to the CCP.
    pub ccp_waterfall_drain: T,
    /// Total post-clearing equity `sum_i E_i^*`.
    pub total_post_clearing_equity: T,
    /// Aggregate systemic loss functional
    /// `L_sys = total_payment_shortfall + fire_sale_mtm_loss + ccp_waterfall_drain`.
    pub total_systemic_loss: T,
    /// Flow-of-funds conservation residual `LHS - RHS` (identically `0` up to floating-point rounding).
    pub flow_of_funds_residual: T,
    /// Final primal infinity-norm fixed-point residual.
    pub fixed_point_residual: f64,
    /// Number of monotone Tarski sweeps executed.
    pub iterations: usize,
    /// Number of damped Newton polish steps accepted.
    pub newton_polish_steps: usize,
    /// Minimum normalized margin to any active-set regime-switching kink.
    pub min_regime_margin: f64,
    /// `true` if `min_regime_margin <= config.regime_boundary_tol`.
    pub at_degenerate_regime_boundary: bool,
}

/// Dual-bound Tarski lattice report certifying Greatest and Least clearing equilibria and multiplicity.
#[derive(Clone, Debug, PartialEq)]
pub struct SystemicClearingReport<T: Real = f64> {
    /// Pareto-dominant Greatest Clearing Equilibrium `(p^*, theta^*, S^*)`.
    pub greatest: SystemicClearingEquilibrium<T>,
    /// Worst-case self-fulfilling Least Clearing Equilibrium `(p_*, theta_*, S_*)`.
    pub least: SystemicClearingEquilibrium<T>,
    /// Payment multiplicity gap `||p^* - p_*||_1`.
    pub payment_multiplicity_l1: T,
    /// Price multiplicity gap `||S^* - S_*||_1`.
    pub price_multiplicity_l1: T,
    /// Liquidation multiplicity gap `||theta^* - theta_*||_1`.
    pub liquidation_multiplicity_l1: T,
    /// Combined equilibrium multiplicity certificate `||p^* - p_*||_1 + ||S^* - S_*||_1`.
    pub multiplicity_gap_l1: T,
    /// `true` when `multiplicity_gap_l1 > config.multiplicity_tol`.
    pub has_multiple_equilibria: bool,
}

/// First- and second-order Differential DebtRank, fire-sale amplification multipliers, and CCP sensitivities.
#[derive(Clone, Debug, PartialEq)]
pub struct DifferentialDebtRankReport {
    /// Extremal equilibrium branch differentiated.
    pub branch: ClearingEquilibriumBranch,
    /// Converged primal equilibrium at which derivatives are evaluated.
    pub equilibrium: SystemicClearingEquilibrium<f64>,
    /// First-order Differential DebtRank `d(L_sys)/d(e_k)` (length `N`).
    pub d_systemic_loss_d_buffer: Vec<f64>,
    /// Second-order Differential DebtRank Hessian `d^2(L_sys)/(d(e_k) d(e_l))` (shape `N x N`).
    pub d2_systemic_loss_d_buffer2: Vec<Vec<f64>>,
    /// Marginal system equity response `d(sum_i E_i^*)/d(e_k)` (length `N`).
    pub d_equity_d_buffer: Vec<f64>,
    /// Fire-sale amplification multiplier matrix `d(S_m^*)/d(gamma_r)` (shape `M x M`).
    pub d_prices_d_impact_gamma: Vec<Vec<f64>>,
    /// Second-order fire-sale convexity `d^2(S_m^*)/d(gamma_r)^2` (shape `M x M`).
    pub d2_prices_d_impact_gamma2: Vec<Vec<f64>>,
    /// First-order sensitivity `d(L_sys)/d(IM_k)` when a CCP waterfall is present.
    pub d_systemic_loss_d_im: Option<Vec<f64>>,
    /// First-order sensitivity `d(L_sys)/d(DF_k)` when a CCP waterfall is present.
    pub d_systemic_loss_d_df: Option<Vec<f64>>,
    /// First-order sensitivity `d(L_sys)/d(SITG)` when a CCP waterfall is present.
    pub d_systemic_loss_d_sitg: Option<f64>,
}

/// Single stress-test shock scenario applied to a base [`SystemicClearingSpec<f64>`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SystemicStressScenario {
    /// Additive shocks to `liquid_buffers` (empty means zero shocks).
    pub buffer_shocks: Vec<f64>,
    /// Multiplicative shocks to `initial_prices` (empty means `1.0` for all assets).
    pub initial_price_multipliers: Vec<f64>,
    /// Multiplicative shocks to `impact_gamma` (empty means `1.0` for all assets).
    pub impact_gamma_multipliers: Vec<f64>,
    /// Optional additive shocks to CCP `member_default_loss` (empty means zero shocks).
    pub ccp_loss_shocks: Vec<f64>,
}

/// Per-scenario result produced by [`try_run_systemic_stress_sweep`].
#[derive(Clone, Debug, PartialEq)]
pub struct SystemicStressScenarioOutcome {
    /// Zero-based index matching the input scenario slice.
    pub scenario_index: usize,
    /// Full Greatest/Least clearing equilibrium report under the shocked scenario.
    pub report: SystemicClearingReport<f64>,
    /// Number of defaulting institutions in the Greatest equilibrium.
    pub greatest_default_count: usize,
    /// Number of defaulting institutions in the Least equilibrium.
    pub least_default_count: usize,
}

/// Aggregate multi-scenario parallel stress-sweep summary.
#[derive(Clone, Debug, PartialEq)]
pub struct SystemicStressSweepReport {
    /// Per-scenario outcomes in deterministic input order.
    pub outcomes: Vec<SystemicStressScenarioOutcome>,
    /// Maximum Greatest-equilibrium systemic loss across scenarios.
    pub worst_systemic_loss: f64,
    /// Scenario index attaining `worst_systemic_loss`.
    pub worst_scenario_index: usize,
    /// Arithmetic mean of Greatest-equilibrium systemic loss across scenarios.
    pub mean_systemic_loss: f64,
    /// Number of scenarios exhibiting multiple clearing equilibria.
    pub multiplicity_scenario_count: usize,
    /// Maximum multiplicity gap `||p^* - p_*||_1 + ||S^* - S_*||_1` observed.
    pub max_multiplicity_gap: f64,
    /// Maximum defaulting-institution count observed in the Greatest equilibrium.
    pub max_default_count: usize,
}

// ============================================================================
// Internal Primal Representation & Strict Validation
// ============================================================================

struct PrimalCcpData {
    member_default_loss: Vec<f64>,
    initial_margin: Vec<f64>,
    default_fund: Vec<f64>,
    vmgh_cap_pool: Vec<f64>,
    skin_in_the_game: f64,
    assessment_caps: Vec<f64>,
    vmgh_placement: VmghPlacement,
}

struct PrimalNetwork {
    n: usize,
    m: usize,
    e: Vec<f64>,
    x: Vec<Vec<f64>>,
    s0: Vec<f64>,
    l: Vec<Vec<f64>>,
    bar_p: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    w_liq: Vec<Vec<f64>>,
    v_liq_s0: Vec<f64>,
    leverage_caps: Vec<Option<f64>>,
    omega_ib: f64,
    impact_model: PriceImpactModel,
    gamma: Vec<f64>,
    floor_frac: f64,
    ccp: Option<PrimalCcpData>,
}

impl PrimalNetwork {
    fn ccp_charges(&self, in_default: &[bool]) -> Vec<f64> {
        match &self.ccp {
            Some(ccp) => eval_primal_member_ccp_charges(ccp, in_default),
            None => vec![0.0; self.n],
        }
    }
}

#[inline]
fn split_buffer_and_obligation_f64(e_i: f64, bar_p_i: f64, tau_i: f64) -> (f64, f64) {
    (e_i - tau_i.min(e_i), bar_p_i + (tau_i - e_i).max(0.0))
}

#[inline]
fn is_identically_zero_real<T: Real>(v: T) -> bool {
    v.val() == 0.0 && !v.has_nonzero_derivative_lanes()
}

#[inline]
fn liq_weight_real<T: Real>(spec: &SystemicClearingSpec<T>, i: usize, a: usize) -> T {
    if spec.liquidation_weights.is_empty() {
        T::one()
    } else {
        spec.liquidation_weights[i][a]
    }
}

fn compute_interbank_inflows_real<T: Real>(spec: &SystemicClearingSpec<T>, xi: &[T]) -> Vec<T> {
    let n = xi.len();
    let mut ib = vec![T::zero(); n];
    for k in 0..n {
        for i in 0..n {
            ib[i] += spec.interbank_liabilities[k][i] * xi[k];
        }
    }
    ib
}

#[inline]
fn invalid(msg: &'static str) -> SystemicClearingError {
    SystemicClearingError::InvalidInput(msg)
}

fn validate_config(config: &SystemicClearingConfig) -> Result<(), SystemicClearingError> {
    if !config.tol.is_finite() || config.tol <= 0.0 || config.tol > 1e-3 {
        return Err(invalid("config.tol must be finite and in (0, 1e-3]"));
    }
    if config.max_iterations == 0 {
        return Err(invalid("config.max_iterations must be at least 1"));
    }
    if !config.regime_boundary_tol.is_finite() || config.regime_boundary_tol < 0.0 {
        return Err(invalid(
            "config.regime_boundary_tol must be finite and non-negative",
        ));
    }
    if !config.multiplicity_tol.is_finite() || config.multiplicity_tol < 0.0 {
        return Err(invalid(
            "config.multiplicity_tol must be finite and non-negative",
        ));
    }
    Ok(())
}

fn check_scalar<T: Real>(v: T, any_ad: &mut bool) -> Result<f64, SystemicClearingError> {
    if !v.all_lanes_finite() {
        return Err(invalid("all input values and AD lanes must be finite"));
    }
    if v.has_nonzero_derivative_lanes() {
        *any_ad = true;
    }
    Ok(v.val())
}

fn check_vec_bounds<T: Real>(
    slice: &[T],
    len: usize,
    bounds: (f64, bool, f64),
    msg: &'static str,
    any_ad: &mut bool,
) -> Result<Vec<f64>, SystemicClearingError> {
    if slice.len() != len {
        return Err(invalid(msg));
    }
    let (lo, lo_strict, hi) = bounds;
    let mut out = Vec::with_capacity(len);
    for &v in slice {
        let x = check_scalar(v, any_ad)?;
        if !(if lo_strict { x > lo } else { x >= lo }) || x > hi {
            return Err(invalid(msg));
        }
        out.push(x);
    }
    Ok(out)
}

fn validate_and_extract_primal<T: Real>(
    spec: &SystemicClearingSpec<T>,
) -> Result<(PrimalNetwork, bool), SystemicClearingError> {
    let n = spec.liquid_buffers.len();
    if n == 0 {
        return Err(invalid("network must contain at least one institution"));
    }
    if n > MAX_SYSTEMIC_INSTITUTIONS {
        return Err(SystemicClearingError::DimensionCapExceeded {
            kind: "institutions",
            actual: n,
            max: MAX_SYSTEMIC_INSTITUTIONS,
        });
    }
    let m = spec.initial_prices.len();
    if m > MAX_SYSTEMIC_ASSETS {
        return Err(SystemicClearingError::DimensionCapExceeded {
            kind: "assets",
            actual: m,
            max: MAX_SYSTEMIC_ASSETS,
        });
    }

    let mut ad = false;
    let omega_ib = check_scalar(spec.interbank_risk_weight, &mut ad)?;
    if !(0.0..=1.0).contains(&omega_ib) {
        return Err(invalid("interbank_risk_weight must lie in [0, 1]"));
    }
    let floor_frac = check_scalar(spec.linear_price_floor_fraction, &mut ad)?;
    if !(0.0..1.0).contains(&floor_frac) {
        return Err(invalid("linear_price_floor_fraction must lie in [0, 1)"));
    }

    let nonneg = (0.0, false, f64::INFINITY);
    let pos = (0.0, true, f64::INFINITY);
    let unit_open = (0.0, true, 1.0);
    let unit = (0.0, false, 1.0);
    let mut chk = |s: &[T], len, b, msg| check_vec_bounds(s, len, b, msg, &mut ad);

    let e = chk(&spec.liquid_buffers, n, nonneg, "liquid_buffers invalid")?;
    let l_ext = chk(
        &spec.external_liabilities,
        n,
        nonneg,
        "external_liabilities invalid",
    )?;
    let alpha = chk(
        &spec.liquid_recovery_alpha,
        n,
        unit_open,
        "liquid_recovery_alpha invalid",
    )?;
    let beta = chk(
        &spec.illiquid_recovery_beta,
        n,
        unit_open,
        "illiquid_recovery_beta invalid",
    )?;
    let s0 = chk(&spec.initial_prices, m, pos, "initial_prices invalid")?;
    let gamma = chk(&spec.impact_gamma, m, nonneg, "impact_gamma invalid")?;

    if spec.interbank_liabilities.len() != n {
        return Err(invalid("interbank_liabilities must be square N x N"));
    }
    let mut l = vec![vec![0.0; n]; n];
    let mut bar_p = Vec::with_capacity(n);
    for i in 0..n {
        if spec.interbank_liabilities[i].len() != n {
            return Err(invalid("interbank_liabilities must be square N x N"));
        }
        let mut row_sum = l_ext[i];
        for j in 0..n {
            let lij = check_scalar(spec.interbank_liabilities[i][j], &mut ad)?;
            if lij < 0.0
                || (i == j
                    && (lij != 0.0
                        || spec.interbank_liabilities[i][j].has_nonzero_derivative_lanes()))
            {
                return Err(invalid(
                    "interbank_liabilities must be non-negative with identically zero diagonal",
                ));
            }
            l[i][j] = lij;
            row_sum += lij;
        }
        bar_p.push(row_sum);
    }

    if (m > 0 && spec.illiquid_holdings.len() != n)
        || (m == 0 && !spec.illiquid_holdings.is_empty() && spec.illiquid_holdings.len() != n)
    {
        return Err(invalid("illiquid_holdings must have shape N x M"));
    }
    let mut x = vec![vec![0.0; m]; n];
    for (i, row) in spec.illiquid_holdings.iter().enumerate() {
        x[i] = check_vec_bounds(row, m, nonneg, "illiquid_holdings invalid", &mut ad)?;
    }

    let mut w_liq = vec![vec![1.0; m]; n];
    if !spec.liquidation_weights.is_empty() {
        if spec.liquidation_weights.len() != n {
            return Err(invalid("liquidation_weights must be empty or shape N x M"));
        }
        for (i, row) in spec.liquidation_weights.iter().enumerate() {
            w_liq[i] = check_vec_bounds(row, m, unit, "liquidation_weights invalid", &mut ad)?;
        }
    }

    let mut leverage_caps = vec![None; n];
    if !spec.leverage_caps.is_empty() {
        if spec.leverage_caps.len() != n {
            return Err(invalid("leverage_caps must be empty or have length N"));
        }
        for (i, cap) in spec.leverage_caps.iter().enumerate() {
            if let Some(c) = *cap {
                let cv = check_scalar(c, &mut ad)?;
                if cv < 1.0 {
                    return Err(invalid("leverage_caps entries must be >= 1.0"));
                }
                leverage_caps[i] = Some(cv);
            }
        }
    }

    let ccp = if let Some(cs) = &spec.ccp_waterfall {
        let vmgh_cap = check_scalar(cs.vmgh_haircut_cap, &mut ad)?;
        if !(0.0..=1.0).contains(&vmgh_cap) {
            return Err(invalid("CCP vmgh_haircut_cap must lie in [0, 1]"));
        }
        let sitg = check_scalar(cs.skin_in_the_game, &mut ad)?;
        if sitg < 0.0 {
            return Err(invalid("CCP skin_in_the_game must be non-negative"));
        }
        let mut cchk = |s: &[T], msg| check_vec_bounds(s, n, nonneg, msg, &mut ad);
        let member_default_loss = cchk(&cs.member_default_loss, "CCP member_default_loss invalid")?;
        let initial_margin = cchk(&cs.initial_margin, "CCP initial_margin invalid")?;
        let default_fund = cchk(&cs.default_fund, "CCP default_fund invalid")?;
        let vmgh_cap_pool = if cs.vmgh_eligible_gains.is_empty() {
            vec![0.0; n]
        } else {
            cchk(&cs.vmgh_eligible_gains, "CCP vmgh_eligible_gains invalid")?
                .into_iter()
                .map(|g| vmgh_cap * g)
                .collect()
        };
        let assessment_caps = if cs.assessment_caps.is_empty() {
            vec![0.0; n]
        } else {
            cchk(&cs.assessment_caps, "CCP assessment_caps invalid")?
        };
        Some(PrimalCcpData {
            member_default_loss,
            initial_margin,
            default_fund,
            vmgh_cap_pool,
            skin_in_the_game: sitg,
            assessment_caps,
            vmgh_placement: cs.vmgh_placement,
        })
    } else {
        None
    };

    let mut v_liq_s0 = vec![0.0; n];
    for i in 0..n {
        let mut vl0 = 0.0;
        for a in 0..m {
            vl0 += w_liq[i][a] * x[i][a] * s0[a];
        }
        v_liq_s0[i] = vl0;
    }

    Ok((
        PrimalNetwork {
            n,
            m,
            e,
            x,
            s0,
            l,
            bar_p,
            alpha,
            beta,
            w_liq,
            v_liq_s0,
            leverage_caps,
            omega_ib,
            impact_model: spec.impact_model,
            gamma,
            floor_frac,
            ccp,
        },
        ad,
    ))
}

// ============================================================================
// Dense Partial-Pivoting LU Factorization (f64 primal + generic <T: Real> solve)
// ============================================================================

#[derive(Clone, Debug)]
struct LuFactorF64 {
    d: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
}

impl LuFactorF64 {
    fn factor(matrix: &[f64], d: usize) -> Result<Self, SystemicClearingError> {
        if d == 0 {
            return Ok(Self {
                d: 0,
                lu: Vec::new(),
                piv: Vec::new(),
            });
        }
        let mut max_abs = 0.0_f64;
        for &v in matrix {
            if !v.is_finite() {
                return Err(SystemicClearingError::NonFiniteOutput {
                    stage: "jacobian_lu",
                });
            }
            max_abs = max_abs.max(v.abs());
        }
        let piv_floor = 1e-13 * max_abs.max(1.0);
        let mut lu = matrix.to_vec();
        let mut piv: Vec<usize> = (0..d).collect();

        for k in 0..d {
            let mut best_row = k;
            let mut best_val = lu[k * d + k].abs();
            for r in (k + 1)..d {
                let v = lu[r * d + k].abs();
                if v > best_val {
                    best_val = v;
                    best_row = r;
                }
            }
            if best_val <= piv_floor || !best_val.is_finite() {
                return Err(SystemicClearingError::SingularJacobian {
                    min_pivot: best_val,
                });
            }
            if best_row != k {
                piv.swap(k, best_row);
                for c in 0..d {
                    lu.swap(k * d + c, best_row * d + c);
                }
            }
            let inv_diag = 1.0 / lu[k * d + k];
            for r in (k + 1)..d {
                let factor = lu[r * d + k] * inv_diag;
                lu[r * d + k] = factor;
                for c in (k + 1)..d {
                    lu[r * d + c] -= factor * lu[k * d + c];
                }
            }
        }
        Ok(Self { d, lu, piv })
    }

    fn solve_f64(&self, rhs: &[f64]) -> Vec<f64> {
        self.solve_real(rhs)
    }

    fn solve_real<T: Real>(&self, rhs: &[T]) -> Vec<T> {
        let d = self.d;
        if d == 0 {
            return Vec::new();
        }
        let mut y = vec![T::zero(); d];
        for i in 0..d {
            let mut acc = rhs[self.piv[i]];
            for j in 0..i {
                let lij = self.lu[i * d + j];
                if lij != 0.0 {
                    acc -= y[j] * lij;
                }
            }
            y[i] = acc;
        }
        let mut x = vec![T::zero(); d];
        for i in (0..d).rev() {
            let mut acc = y[i];
            for j in (i + 1)..d {
                let uij = self.lu[i * d + j];
                if uij != 0.0 {
                    acc -= x[j] * uij;
                }
            }
            x[i] = acc / self.lu[i * d + i];
        }
        x
    }
}

// ============================================================================
// CCP Default-Fund Waterfall (Monotone Primal f64 + Smooth Kink-Checked <T>)
// ============================================================================

#[inline]
fn apply_tranche_f64(residual: f64, pool: f64) -> (f64, f64, f64) {
    if residual <= 0.0 || pool <= 0.0 {
        (0.0, 0.0, residual.max(0.0))
    } else if residual < pool {
        (residual, residual / pool, 0.0)
    } else {
        (pool, 1.0, residual - pool)
    }
}

fn apply_defaulter_df_f64(
    ccp: &PrimalCcpData,
    in_default: &[bool],
    u1: &[f64],
    scale: f64,
) -> (f64, f64) {
    if scale <= 0.0 {
        return (0.0, 0.0);
    }
    let mut used = 0.0;
    let mut rem = 0.0;
    for i in 0..in_default.len() {
        if in_default[i] && u1[i] > 0.0 {
            let loss_i = scale * u1[i];
            used += loss_i.min(ccp.default_fund[i]);
            rem += (loss_i - ccp.default_fund[i]).max(0.0);
        }
    }
    (used, rem)
}

/// Evaluate monotone CCP waterfall ratios `(rho_vmgh, rho_df, rho_assess)` in `f64`.
fn eval_primal_waterfall_ratios(ccp: &PrimalCcpData, in_default: &[bool]) -> (f64, f64, f64) {
    let n = in_default.len();
    let mut u1 = vec![0.0; n];
    let mut u1_sum = 0.0;
    let mut vmgh_pool = 0.0;
    let mut surv_df_pool = 0.0;
    let mut assess_pool = 0.0;

    for i in 0..n {
        if in_default[i] {
            let rem = (ccp.member_default_loss[i] - ccp.initial_margin[i]).max(0.0);
            u1[i] = rem;
            u1_sum += rem;
        } else {
            vmgh_pool += ccp.vmgh_cap_pool[i];
            surv_df_pool += ccp.default_fund[i];
            assess_pool += ccp.assessment_caps[i];
        }
    }

    let mut rem = u1_sum;
    let mut scale = 1.0;
    let (mut rho_vmgh, mut rho_df, mut rho_assess) = (0.0, 0.0, 0.0);
    for stage in ccp.vmgh_placement.stage_order() {
        match stage {
            WaterfallStage::Vmgh => {
                let (_, rv, next) = apply_tranche_f64(rem, vmgh_pool);
                rho_vmgh = rv;
                if ccp.vmgh_placement == VmghPlacement::AfterDefaulterIm {
                    scale = if u1_sum > 0.0 { next / u1_sum } else { 0.0 };
                }
                rem = next;
            }
            WaterfallStage::DefaulterDfAndSitg => {
                let (_, u_df) = apply_defaulter_df_f64(ccp, in_default, &u1, scale);
                rem = apply_tranche_f64(u_df, ccp.skin_in_the_game).2;
            }
            WaterfallStage::Mutualization => {
                let (_, rd, u_post_df) = apply_tranche_f64(rem, surv_df_pool);
                let (_, ra, u_post_a) = apply_tranche_f64(u_post_df, assess_pool);
                rho_df = rd;
                rho_assess = ra;
                rem = u_post_a;
            }
        }
    }
    (rho_vmgh, rho_df, rho_assess)
}

/// Compute per-member monotone CCP charge `tau_j^{ccp} = charge_j(D \ {j})`.
fn eval_primal_member_ccp_charges(ccp: &PrimalCcpData, in_default: &[bool]) -> Vec<f64> {
    let n = in_default.len();
    let base = eval_primal_waterfall_ratios(ccp, in_default);
    let mut charges = vec![0.0; n];
    let mut excl = in_default.to_vec();
    for j in 0..n {
        let (rv, rd, ra) = if !in_default[j] {
            base
        } else {
            excl[j] = false;
            let r = eval_primal_waterfall_ratios(ccp, &excl);
            excl[j] = true;
            r
        };
        charges[j] =
            rv * ccp.vmgh_cap_pool[j] + rd * ccp.default_fund[j] + ra * ccp.assessment_caps[j];
    }
    charges
}

struct KinkTracker {
    enforce: bool,
    tol: f64,
    min_margin: f64,
}

impl KinkTracker {
    fn new(enforce: bool, tol: f64, initial_min: f64) -> Self {
        Self {
            enforce,
            tol,
            min_margin: initial_min,
        }
    }

    fn record(
        &mut self,
        kind: &'static str,
        index: usize,
        margin: f64,
    ) -> Result<(), SystemicClearingError> {
        if margin < self.min_margin {
            self.min_margin = margin;
        }
        if self.enforce && margin <= self.tol {
            return Err(SystemicClearingError::DegenerateRegimeBoundary {
                kind,
                index,
                margin,
            });
        }
        Ok(())
    }

    fn record_pair(
        &mut self,
        kind: &'static str,
        index: usize,
        a: f64,
        b: f64,
    ) -> Result<(), SystemicClearingError> {
        let scale = 1.0_f64.max(a.abs()).max(b.abs());
        self.record(kind, index, (a - b).abs() / scale)
    }
}

fn apply_sitg_real<T: Real>(
    residual: T,
    res_live: bool,
    sitg: T,
    sitg_active: bool,
    kinks: &mut KinkTracker,
) -> Result<(T, T, bool), SystemicClearingError> {
    if !res_live {
        return Ok((T::zero(), T::zero(), false));
    }
    if !sitg_active && sitg.val() == 0.0 {
        return Ok((T::zero(), residual, true));
    }
    kinks.record_pair("ccp_sitg", 0, residual.val(), sitg.val())?;
    if residual.val() < sitg.val() {
        Ok((residual, T::zero(), false))
    } else {
        Ok((sitg, residual - sitg, true))
    }
}

struct TranchePool<T: Real> {
    val: T,
    active: bool,
    kind: &'static str,
}

fn apply_tranche_real<T: Real>(
    residual: T,
    res_live: bool,
    pool: &TranchePool<T>,
    kinks: &mut KinkTracker,
) -> Result<(T, T, T, bool), SystemicClearingError> {
    if !res_live {
        return Ok((T::zero(), T::zero(), T::zero(), false));
    }
    if !pool.active && pool.val.val() == 0.0 {
        return Ok((T::zero(), T::zero(), residual, true));
    }
    kinks.record_pair(pool.kind, 0, residual.val(), pool.val.val())?;
    if residual.val() < pool.val.val() {
        Ok((residual, residual / pool.val, T::zero(), false))
    } else {
        Ok((pool.val, T::one(), residual - pool.val, true))
    }
}

fn apply_defaulter_df_real<T: Real>(
    ccp: &CcpWaterfallSpec<T>,
    in_default: &[bool],
    u1: &[T],
    u1_active: &[bool],
    scale: T,
    scale_live: bool,
    kinks: &mut KinkTracker,
) -> Result<(T, T, bool), SystemicClearingError> {
    if !scale_live {
        return Ok((T::zero(), T::zero(), false));
    }
    let mut used = T::zero();
    let mut rem = T::zero();
    let mut rem_live = false;
    for i in 0..in_default.len() {
        if in_default[i] && u1_active[i] {
            let loss_i = scale * u1[i];
            let df_i = ccp.default_fund[i];
            if df_i.val() > 0.0 || df_i.has_nonzero_derivative_lanes() {
                kinks.record_pair("ccp_defaulter_df", i, loss_i.val(), df_i.val())?;
            }
            if loss_i.val() > df_i.val() {
                used += df_i;
                rem += loss_i - df_i;
                rem_live = true;
            } else {
                used += loss_i;
            }
        }
    }
    Ok((used, rem, rem_live))
}

struct RealWaterfallEval<T: Real> {
    total_defaulter_loss: T,
    defaulter_im_used: T,
    vmgh_used: T,
    defaulter_df_used: T,
    ccp_sitg_used: T,
    surviving_df_mutualized: T,
    assessment_calls_used: T,
    uncovered_ccp_loss: T,
    rho_vmgh: T,
    rho_df: T,
    rho_assess: T,
}

fn eval_real_waterfall<T: Real>(
    ccp: &CcpWaterfallSpec<T>,
    in_default: &[bool],
    kinks: &mut KinkTracker,
) -> Result<RealWaterfallEval<T>, SystemicClearingError> {
    let n = in_default.len();
    let mut total_loss = T::zero();
    let mut im_used = T::zero();
    let mut u1 = vec![T::zero(); n];
    let mut u1_active = vec![false; n];
    let mut u1_sum = T::zero();
    let mut u1_any_live = false;

    let mut vmgh_pool = T::zero();
    let mut vmgh_active = false;
    let mut surv_df_pool = T::zero();
    let mut surv_df_active = false;
    let mut assess_pool = T::zero();
    let mut assess_active = false;

    for i in 0..n {
        if in_default[i] {
            let c_i = ccp.member_default_loss[i];
            let im_i = ccp.initial_margin[i];
            total_loss += c_i;
            if c_i.val() > 0.0
                || im_i.val() > 0.0
                || c_i.has_nonzero_derivative_lanes()
                || im_i.has_nonzero_derivative_lanes()
            {
                kinks.record_pair("ccp_defaulter_im", i, c_i.val(), im_i.val())?;
            }
            if c_i.val() > im_i.val() {
                im_used += im_i;
                u1[i] = c_i - im_i;
                u1_active[i] = true;
                u1_sum += u1[i];
                u1_any_live = true;
            } else {
                im_used += c_i;
            }
        } else {
            if !ccp.vmgh_eligible_gains.is_empty() {
                let g = ccp.vmgh_haircut_cap * ccp.vmgh_eligible_gains[i];
                vmgh_pool += g;
                vmgh_active |= g.val() > 0.0 || g.has_nonzero_derivative_lanes();
            }
            let df_i = ccp.default_fund[i];
            surv_df_pool += df_i;
            surv_df_active |= df_i.val() > 0.0 || df_i.has_nonzero_derivative_lanes();
            if !ccp.assessment_caps.is_empty() {
                let a_i = ccp.assessment_caps[i];
                assess_pool += a_i;
                assess_active |= a_i.val() > 0.0 || a_i.has_nonzero_derivative_lanes();
            }
        }
    }

    let vmgh = TranchePool {
        val: vmgh_pool,
        active: vmgh_active,
        kind: "ccp_vmgh_pool",
    };
    let surv_df = TranchePool {
        val: surv_df_pool,
        active: surv_df_active,
        kind: "ccp_surviving_df",
    };
    let assess = TranchePool {
        val: assess_pool,
        active: assess_active,
        kind: "ccp_assessment_cap",
    };
    let sitg = ccp.skin_in_the_game;
    let sitg_active = sitg.val() > 0.0 || sitg.has_nonzero_derivative_lanes();

    let mut rem = u1_sum;
    let mut rem_live = u1_any_live;
    let mut scale = T::one();
    let (mut vmgh_used, mut rho_vmgh) = (T::zero(), T::zero());
    let (mut ddf_u, mut ccp_sitg_used) = (T::zero(), T::zero());
    let (mut surviving_df_mutualized, mut rho_df) = (T::zero(), T::zero());
    let (mut assessment_calls_used, mut rho_assess) = (T::zero(), T::zero());

    for stage in ccp.vmgh_placement.stage_order() {
        match stage {
            WaterfallStage::Vmgh => {
                let (v_u, r_v, next, next_live) = apply_tranche_real(rem, rem_live, &vmgh, kinks)?;
                vmgh_used = v_u;
                rho_vmgh = r_v;
                if ccp.vmgh_placement == VmghPlacement::AfterDefaulterIm {
                    scale = if next_live && vmgh.active {
                        next / u1_sum
                    } else {
                        T::one()
                    };
                }
                rem = next;
                rem_live = next_live;
            }
            WaterfallStage::DefaulterDfAndSitg => {
                let (d_u, u_df, u_df_live) = apply_defaulter_df_real(
                    ccp, in_default, &u1, &u1_active, scale, rem_live, kinks,
                )?;
                let (s_u, u_sitg, u_sitg_live) =
                    apply_sitg_real(u_df, u_df_live, sitg, sitg_active, kinks)?;
                ddf_u = d_u;
                ccp_sitg_used = s_u;
                rem = u_sitg;
                rem_live = u_sitg_live;
            }
            WaterfallStage::Mutualization => {
                let (sdf_u, r_df, u_df, live_df) =
                    apply_tranche_real(rem, rem_live, &surv_df, kinks)?;
                let (a_u, r_a, u_a, live_a) = apply_tranche_real(u_df, live_df, &assess, kinks)?;
                surviving_df_mutualized = sdf_u;
                rho_df = r_df;
                assessment_calls_used = a_u;
                rho_assess = r_a;
                rem = u_a;
                rem_live = live_a;
            }
        }
    }

    Ok(RealWaterfallEval {
        total_defaulter_loss: total_loss,
        defaulter_im_used: im_used,
        vmgh_used,
        defaulter_df_used: ddf_u,
        ccp_sitg_used,
        surviving_df_mutualized,
        assessment_calls_used,
        uncovered_ccp_loss: rem,
        rho_vmgh,
        rho_df,
        rho_assess,
    })
}

fn eval_real_ccp_outcome<T: Real>(
    ccp: &CcpWaterfallSpec<T>,
    in_default: &[bool],
    kinks: &mut KinkTracker,
) -> Result<CcpWaterfallOutcome<T>, SystemicClearingError> {
    let n = in_default.len();
    let base = eval_real_waterfall(ccp, in_default, kinks)?;
    let mut charges = vec![T::zero(); n];
    let mut excl = in_default.to_vec();

    let member_charge = |tr: &RealWaterfallEval<T>, j: usize| -> T {
        let mut c = T::zero();
        if !is_identically_zero_real(tr.rho_df) && !is_identically_zero_real(ccp.default_fund[j]) {
            c += tr.rho_df * ccp.default_fund[j];
        }
        if !ccp.vmgh_eligible_gains.is_empty()
            && !is_identically_zero_real(tr.rho_vmgh)
            && !is_identically_zero_real(ccp.vmgh_haircut_cap)
            && !is_identically_zero_real(ccp.vmgh_eligible_gains[j])
        {
            c += tr.rho_vmgh * ccp.vmgh_haircut_cap * ccp.vmgh_eligible_gains[j];
        }
        if !ccp.assessment_caps.is_empty()
            && !is_identically_zero_real(tr.rho_assess)
            && !is_identically_zero_real(ccp.assessment_caps[j])
        {
            c += tr.rho_assess * ccp.assessment_caps[j];
        }
        c
    };

    for j in 0..n {
        if !in_default[j] {
            charges[j] = member_charge(&base, j);
        } else {
            excl[j] = false;
            let tr = eval_real_waterfall(ccp, &excl, kinks)?;
            excl[j] = true;
            charges[j] = member_charge(&tr, j);
        }
    }

    Ok(CcpWaterfallOutcome {
        total_defaulter_loss: base.total_defaulter_loss,
        defaulter_im_used: base.defaulter_im_used,
        vmgh_used: base.vmgh_used,
        defaulter_df_used: base.defaulter_df_used,
        ccp_sitg_used: base.ccp_sitg_used,
        surviving_df_mutualized: base.surviving_df_mutualized,
        assessment_calls_used: base.assessment_calls_used,
        uncovered_ccp_loss: base.uncovered_ccp_loss,
        member_ccp_charges: charges,
    })
}

// ============================================================================
// Primal Tarski Lattice Map, Safe FDA Linear Clearing, & Active-Regime Newton
// ============================================================================

#[derive(Clone)]
struct PrimalEquilibriumState {
    in_default: Vec<bool>,
    xi: Vec<f64>,
    theta: Vec<f64>,
    s: Vec<f64>,
    regimes: Vec<NodeRegime>,
    asset_unclipped: Vec<bool>,
    ccp_charges: Vec<f64>,
    fixed_point_residual: f64,
    iterations: usize,
    newton_polish_steps: usize,
}

#[inline]
fn price_from_volume_f64(net: &PrimalNetwork, m_idx: usize, q_m: f64) -> f64 {
    let g = net.gamma[m_idx];
    match net.impact_model {
        PriceImpactModel::Exponential => net.s0[m_idx] * (-g * q_m).exp(),
        PriceImpactModel::ClippedLinear => net.s0[m_idx] * (1.0 - g * q_m).max(net.floor_frac),
    }
}

fn compute_interbank_inflows_f64(net: &PrimalNetwork, xi: &[f64]) -> Vec<f64> {
    let mut ib = vec![0.0; net.n];
    for (k, &xik) in xi.iter().enumerate() {
        if xik != 0.0 {
            for (i, ib_i) in ib.iter_mut().enumerate() {
                *ib_i += net.l[k][i] * xik;
            }
        }
    }
    ib
}

fn compute_portfolio_values_f64(net: &PrimalNetwork, s: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut v_tot = vec![0.0; net.n];
    let mut v_liq = vec![0.0; net.n];
    for i in 0..net.n {
        let mut vt = 0.0;
        let mut vl = 0.0;
        for a in 0..net.m {
            let xsa = net.x[i][a] * s[a];
            vt += xsa;
            vl += net.w_liq[i][a] * xsa;
        }
        v_tot[i] = vt;
        v_liq[i] = vl;
    }
    (v_tot, v_liq)
}

#[inline]
fn liquidation_numerators_f64(
    net: &PrimalNetwork,
    i: usize,
    ib_i: f64,
    v_tot_i: f64,
    tau_i: f64,
) -> (f64, Option<f64>) {
    let num_cash = net.bar_p[i] + tau_i - (net.e[i] + ib_i);
    let num_lev = net.leverage_caps[i].map(|lam| {
        let equity = net.e[i] + ib_i + v_tot_i - net.bar_p[i] - tau_i;
        v_tot_i + net.omega_ib * ib_i - lam * equity
    });
    (num_cash, num_lev)
}

fn compute_liquidation_raw_f64(
    net: &PrimalNetwork,
    i: usize,
    ib_i: f64,
    v_tot_i: f64,
    v_liq_i: f64,
    tau_i: f64,
) -> (f64, LiquidationDriver, f64, Option<f64>) {
    if v_liq_i <= 0.0 && net.v_liq_s0[i] <= 0.0 {
        return (0.0, LiquidationDriver::CashShortfall, 0.0, None);
    }
    let (num_cash, num_lev_opt) = liquidation_numerators_f64(net, i, ib_i, v_tot_i, tau_i);
    let ratio = |num: f64| -> f64 {
        if v_liq_i > 0.0 {
            num / v_liq_i
        } else if num > 0.0 {
            f64::INFINITY
        } else if num < 0.0 {
            f64::NEG_INFINITY
        } else {
            0.0
        }
    };
    let th_cash = ratio(num_cash);
    if let Some(num_lev) = num_lev_opt {
        let th_lev = ratio(num_lev);
        if (v_liq_i > 0.0 && th_lev > th_cash) || (v_liq_i <= 0.0 && num_lev > num_cash) {
            (
                th_lev,
                LiquidationDriver::LeverageCap,
                th_cash,
                Some(th_lev),
            )
        } else {
            (
                th_cash,
                LiquidationDriver::CashShortfall,
                th_cash,
                Some(th_lev),
            )
        }
    } else {
        (th_cash, LiquidationDriver::CashShortfall, th_cash, None)
    }
}

/// Evaluate one Gauss--Seidel order-preserving Tarski lattice step and return the
/// updated state together with the infinity-norm fixed-point residual.
fn tarski_step_f64(
    net: &PrimalNetwork,
    in_default: &[bool],
    xi: &[f64],
    theta: &[f64],
    s: &[f64],
) -> (Vec<bool>, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let n = net.n;
    let m = net.m;
    let ccp_charges = net.ccp_charges(in_default);
    let ib = compute_interbank_inflows_f64(net, xi);
    let (v_tot, v_liq) = compute_portfolio_values_f64(net, s);

    let mut next_def = vec![false; n];
    let mut next_xi = vec![1.0; n];
    let mut next_theta = vec![0.0; n];

    for i in 0..n {
        let tau_i = ccp_charges[i];
        let (e_eff, bar_p_eff) = split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], tau_i);
        let equity = net.e[i] + ib[i] + v_tot[i] - net.bar_p[i] - tau_i;

        if bar_p_eff <= 0.0 || equity >= 0.0 {
            if v_liq[i] > 0.0 || net.v_liq_s0[i] > 0.0 {
                let (th_raw, _, _, _) =
                    compute_liquidation_raw_f64(net, i, ib[i], v_tot[i], v_liq[i], tau_i);
                next_theta[i] = th_raw.clamp(0.0, 1.0);
            }
        } else {
            next_def[i] = true;
            next_theta[i] = 1.0;
            next_xi[i] = ((net.alpha[i] * (e_eff + ib[i]) + net.beta[i] * v_tot[i]) / bar_p_eff)
                .clamp(0.0, 1.0);
        }
    }

    let mut next_s = vec![0.0; m];
    for a in 0..m {
        let mut q_a = 0.0;
        for i in 0..n {
            q_a += net.w_liq[i][a] * next_theta[i] * net.x[i][a];
        }
        next_s[a] = price_from_volume_f64(net, a, q_a);
    }

    let mut max_res = 0.0_f64;
    for i in 0..n {
        max_res = max_res
            .max((next_xi[i] - xi[i]).abs())
            .max((next_theta[i] - theta[i]).abs());
    }
    for a in 0..m {
        max_res = max_res.max((next_s[a] - s[a]).abs() / net.s0[a]);
    }
    (next_def, next_xi, next_theta, next_s, max_res)
}

/// Safe monotone linear FDA acceleration on the current defaulting block.
fn safe_fda_linear_accelerate(
    net: &PrimalNetwork,
    branch: ClearingEquilibriumBranch,
    in_default: &[bool],
    xi: &mut [f64],
    s: &[f64],
) {
    let n = net.n;
    let ccp_charges = net.ccp_charges(in_default);
    let (v_tot, _) = compute_portfolio_values_f64(net, s);

    let mut active_nodes = Vec::new();
    for i in 0..n {
        if !in_default[i] {
            continue;
        }
        let tau_i = ccp_charges[i];
        if split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], tau_i).1 <= 0.0 {
            continue;
        }
        match branch {
            ClearingEquilibriumBranch::Greatest => active_nodes.push(i),
            ClearingEquilibriumBranch::Least => {
                let max_ib_i: f64 = (0..n).map(|k| net.l[k][i]).sum();
                if net.e[i] + max_ib_i + v_tot[i] < net.bar_p[i] + tau_i - 1e-12 {
                    active_nodes.push(i);
                }
            }
        }
    }

    let d = active_nodes.len();
    if d == 0 {
        return;
    }
    let mut in_active = vec![false; n];
    for &idx in &active_nodes {
        in_active[idx] = true;
    }

    let mut mat = vec![0.0; d * d];
    let mut rhs = vec![0.0; d];
    for (row, &i) in active_nodes.iter().enumerate() {
        let tau_i = ccp_charges[i];
        let (e_eff, bar_p_eff) = split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], tau_i);
        let scale = net.alpha[i] / bar_p_eff;
        let ext_ib: f64 = xi
            .iter()
            .enumerate()
            .filter(|&(k, _)| !in_active[k])
            .map(|(k, &xik)| net.l[k][i] * xik)
            .sum();
        rhs[row] = (net.alpha[i] * (e_eff + ext_ib) + net.beta[i] * v_tot[i]) / bar_p_eff;
        for (col, &k) in active_nodes.iter().enumerate() {
            mat[row * d + col] = if row == col { 1.0 } else { 0.0 } - scale * net.l[k][i];
        }
    }

    let Ok(lu) = LuFactorF64::factor(&mat, d) else {
        return;
    };
    let sol = lu.solve_f64(&rhs);
    if sol
        .iter()
        .any(|&v| !v.is_finite() || !(-1e-12..=1.0 + 1e-12).contains(&v))
    {
        return;
    }
    for (row, &i) in active_nodes.iter().enumerate() {
        let v = sol[row].clamp(0.0, 1.0);
        let bad = match branch {
            ClearingEquilibriumBranch::Greatest => v > xi[i] + 1e-12,
            ClearingEquilibriumBranch::Least => v < xi[i] - 1e-12,
        };
        if bad {
            return;
        }
    }
    for (row, &i) in active_nodes.iter().enumerate() {
        let v = sol[row].clamp(0.0, 1.0);
        xi[i] = match branch {
            ClearingEquilibriumBranch::Greatest => xi[i].min(v),
            ClearingEquilibriumBranch::Least => xi[i].max(v),
        };
    }
}

fn classify_active_regime_f64(
    net: &PrimalNetwork,
    in_default: &[bool],
    xi: &[f64],
    s: &[f64],
    ccp_charges: &[f64],
) -> (Vec<NodeRegime>, Vec<bool>) {
    let ib = compute_interbank_inflows_f64(net, xi);
    let (v_tot, v_liq) = compute_portfolio_values_f64(net, s);
    let mut regimes = Vec::with_capacity(net.n);
    let mut theta_eval = vec![0.0; net.n];

    for i in 0..net.n {
        if in_default[i] {
            regimes.push(NodeRegime::Defaulting);
            theta_eval[i] = 1.0;
        } else if v_liq[i] <= 0.0 && net.v_liq_s0[i] <= 0.0 {
            regimes.push(NodeRegime::SolventNoLiquidation);
        } else {
            let (th_raw, driver, _, _) =
                compute_liquidation_raw_f64(net, i, ib[i], v_tot[i], v_liq[i], ccp_charges[i]);
            if th_raw <= 0.0 {
                regimes.push(NodeRegime::SolventNoLiquidation);
            } else if th_raw >= 1.0 {
                regimes.push(NodeRegime::SolventFullLiquidation);
                theta_eval[i] = 1.0;
            } else {
                regimes.push(NodeRegime::SolventPartialLiquidation { driver });
                theta_eval[i] = th_raw;
            }
        }
    }

    let mut asset_unclipped = vec![true; net.m];
    if net.impact_model == PriceImpactModel::ClippedLinear {
        for (a, unclipped) in asset_unclipped.iter_mut().enumerate() {
            let q_a: f64 = (0..net.n)
                .map(|i| net.w_liq[i][a] * theta_eval[i] * net.x[i][a])
                .sum();
            *unclipped = (1.0 - net.gamma[a] * q_a) > net.floor_frac;
        }
    }
    (regimes, asset_unclipped)
}

struct ActiveIndexMap {
    def_nodes: Vec<usize>,
    liq_nodes: Vec<(usize, LiquidationDriver)>,
    act_assets: Vec<usize>,
    d: usize,
}

impl ActiveIndexMap {
    fn from_regimes(regimes: &[NodeRegime], asset_unclipped: &[bool]) -> Self {
        let mut def_nodes = Vec::new();
        let mut liq_nodes = Vec::new();
        for (i, &r) in regimes.iter().enumerate() {
            match r {
                NodeRegime::Defaulting => def_nodes.push(i),
                NodeRegime::SolventPartialLiquidation { driver } => liq_nodes.push((i, driver)),
                NodeRegime::SolventNoLiquidation | NodeRegime::SolventFullLiquidation => {}
            }
        }
        let act_assets: Vec<usize> = asset_unclipped
            .iter()
            .enumerate()
            .filter_map(|(a, &u)| u.then_some(a))
            .collect();
        let d = def_nodes.len() + liq_nodes.len() + act_assets.len();
        Self {
            def_nodes,
            liq_nodes,
            act_assets,
            d,
        }
    }

    fn pack_f64(&self, xi: &[f64], theta: &[f64], s: &[f64], s0: &[f64]) -> Vec<f64> {
        let mut u = Vec::with_capacity(self.d);
        u.extend(self.def_nodes.iter().map(|&i| xi[i]));
        u.extend(self.liq_nodes.iter().map(|&(i, _)| theta[i]));
        u.extend(self.act_assets.iter().map(|&a| s[a] / s0[a]));
        u
    }

    fn unpack_real<T: Real>(
        &self,
        regimes: &[NodeRegime],
        s0: &[T],
        floor_frac: T,
        u: &[T],
    ) -> (Vec<T>, Vec<T>, Vec<T>, Vec<T>) {
        let n = regimes.len();
        let m = s0.len();
        let n_def = self.def_nodes.len();
        let n_liq = self.liq_nodes.len();

        let mut xi = vec![T::one(); n];
        for (pos, &i) in self.def_nodes.iter().enumerate() {
            xi[i] = u[pos];
        }
        let mut theta = vec![T::zero(); n];
        for (i, &r) in regimes.iter().enumerate() {
            if matches!(
                r,
                NodeRegime::SolventFullLiquidation | NodeRegime::Defaulting
            ) {
                theta[i] = T::one();
            }
        }
        for (pos, &(i, _)) in self.liq_nodes.iter().enumerate() {
            theta[i] = u[n_def + pos];
        }
        let mut s_tilde = vec![floor_frac; m];
        let mut s: Vec<T> = s0.iter().map(|&p0| p0 * floor_frac).collect();
        for (pos, &a) in self.act_assets.iter().enumerate() {
            let st = u[n_def + n_liq + pos];
            s_tilde[a] = st;
            s[a] = s0[a] * st;
        }
        (xi, theta, s, s_tilde)
    }
}

/// Evaluate active-regime coupled residual `F(u)` and analytical Jacobian `J_u = dF/du` in `f64`.
fn eval_active_residual_and_jacobian_f64(
    net: &PrimalNetwork,
    regimes: &[NodeRegime],
    idx: &ActiveIndexMap,
    ccp_charges: &[f64],
    u: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), SystemicClearingError> {
    let n_def = idx.def_nodes.len();
    let n_liq = idx.liq_nodes.len();
    let d = idx.d;
    let (xi, theta, s, s_tilde) = idx.unpack_real(regimes, &net.s0, net.floor_frac, u);
    let ib = compute_interbank_inflows_f64(net, &xi);
    let (v_tot, v_liq) = compute_portfolio_values_f64(net, &s);

    let mut res = vec![0.0; d];
    let mut jac = vec![0.0; d * d];

    // Block 1: Defaulting nodes xi_i
    for (row, &i) in idx.def_nodes.iter().enumerate() {
        let tau_i = ccp_charges[i];
        let (e_eff, bar_p_eff) = split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], tau_i);
        if bar_p_eff <= 0.0 {
            return Err(SystemicClearingError::SingularJacobian { min_pivot: 0.0 });
        }
        res[row] = xi[i] - (net.alpha[i] * (e_eff + ib[i]) + net.beta[i] * v_tot[i]) / bar_p_eff;
        for (col, &k) in idx.def_nodes.iter().enumerate() {
            jac[row * d + col] =
                if row == col { 1.0 } else { 0.0 } - (net.alpha[i] / bar_p_eff) * net.l[k][i];
        }
        for (col_a, &a) in idx.act_assets.iter().enumerate() {
            jac[row * d + n_def + n_liq + col_a] =
                -(net.beta[i] / bar_p_eff) * net.x[i][a] * net.s0[a];
        }
    }

    // Block 2: Interior partial-liquidation solvent nodes theta_i
    for (row_l, &(i, driver)) in idx.liq_nodes.iter().enumerate() {
        let row = n_def + row_l;
        let v_li = v_liq[i];
        if v_li <= 1e-300 {
            return Err(SystemicClearingError::SingularJacobian { min_pivot: v_li });
        }
        let tau_i = ccp_charges[i];
        let th_target = match driver {
            LiquidationDriver::CashShortfall => (net.bar_p[i] + tau_i - (net.e[i] + ib[i])) / v_li,
            LiquidationDriver::LeverageCap => {
                let lam = net.leverage_caps[i].ok_or(invalid(
                    "missing leverage cap for leverage liquidation node",
                ))?;
                let equity = net.e[i] + ib[i] + v_tot[i] - net.bar_p[i] - tau_i;
                (v_tot[i] + net.omega_ib * ib[i] - lam * equity) / v_li
            }
        };
        res[row] = theta[i] - th_target;
        jac[row * d + row] = 1.0;

        let xi_factor = match driver {
            LiquidationDriver::CashShortfall => 1.0 / v_li,
            LiquidationDriver::LeverageCap => {
                (net.leverage_caps[i].unwrap_or(1.0) - net.omega_ib) / v_li
            }
        };
        for (col, &k) in idx.def_nodes.iter().enumerate() {
            jac[row * d + col] = xi_factor * net.l[k][i];
        }
        for (col_a, &a) in idx.act_assets.iter().enumerate() {
            let coeff = match driver {
                LiquidationDriver::CashShortfall => th_target * net.w_liq[i][a],
                LiquidationDriver::LeverageCap => {
                    (net.leverage_caps[i].unwrap_or(1.0) - 1.0) + net.w_liq[i][a] * th_target
                }
            };
            jac[row * d + n_def + n_liq + col_a] = net.x[i][a] * net.s0[a] * coeff / v_li;
        }
    }

    // Block 3: Unclipped normalized asset prices s_tilde_a = S_a / S_{a,0}
    for (row_a, &a) in idx.act_assets.iter().enumerate() {
        let row = n_def + n_liq + row_a;
        let q_a: f64 = (0..net.n)
            .map(|i| net.w_liq[i][a] * theta[i] * net.x[i][a])
            .sum();
        let g = net.gamma[a];
        let (phi, neg_dphi_dq) = match net.impact_model {
            PriceImpactModel::Exponential => {
                let ex = (-g * q_a).exp();
                (ex, g * ex)
            }
            PriceImpactModel::ClippedLinear => (1.0 - g * q_a, g),
        };
        res[row] = s_tilde[a] - phi;
        jac[row * d + row] = 1.0;
        for (col_l, &(j, _)) in idx.liq_nodes.iter().enumerate() {
            jac[row * d + n_def + col_l] = neg_dphi_dq * net.w_liq[j][a] * net.x[j][a];
        }
    }

    Ok((res, jac))
}

struct NewtonPolishResult {
    xi: Vec<f64>,
    theta: Vec<f64>,
    s: Vec<f64>,
    steps: usize,
}

/// Safeguarded damped active-regime Newton polish with M-matrix local stability
/// and monotone Tarski ordering certification.
fn try_active_regime_newton_polish(
    net: &PrimalNetwork,
    branch: ClearingEquilibriumBranch,
    in_default: &[bool],
    xi_cur: &[f64],
    theta_cur: &[f64],
    s_cur: &[f64],
    config: &SystemicClearingConfig,
) -> Option<NewtonPolishResult> {
    if config.max_newton_steps == 0 {
        return None;
    }
    let ccp_charges = net.ccp_charges(in_default);
    let (regimes, asset_unclipped) =
        classify_active_regime_f64(net, in_default, xi_cur, s_cur, &ccp_charges);
    let idx = ActiveIndexMap::from_regimes(&regimes, &asset_unclipped);
    if idx.d == 0 {
        return None;
    }
    let (n_def, n_liq) = (idx.def_nodes.len(), idx.liq_nodes.len());

    let mut u = idx.pack_f64(xi_cur, theta_cur, s_cur, &net.s0);

    let mut accepted_steps = 0usize;
    for _ in 0..config.max_newton_steps {
        let (res, jac) =
            eval_active_residual_and_jacobian_f64(net, &regimes, &idx, &ccp_charges, &u).ok()?;
        let res_norm = res.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if !res_norm.is_finite() {
            return None;
        }
        if res_norm <= config.tol * 0.1 {
            break;
        }
        let lu = LuFactorF64::factor(&jac, idx.d).ok()?;
        let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
        let du = lu.solve_f64(&neg_res);
        if du.iter().any(|v| !v.is_finite()) {
            return None;
        }

        let mut step = 1.0;
        let mut improved = false;
        for _ in 0..16 {
            let u_try: Vec<f64> = (0..idx.d).map(|k| u[k] + step * du[k]).collect();
            let in_bounds = u_try.iter().all(|v| v.is_finite())
                && u_try[..n_def + n_liq]
                    .iter()
                    .all(|&v| (-1e-12..=1.0 + 1e-12).contains(&v))
                && u_try[n_def + n_liq..]
                    .iter()
                    .all(|&v| v > 0.0 && v <= 1.0 + 1e-12);
            if in_bounds
                && let Ok((res_try, _)) =
                    eval_active_residual_and_jacobian_f64(net, &regimes, &idx, &ccp_charges, &u_try)
            {
                let norm_try = res_try.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                if norm_try < res_norm * (1.0 - 1e-4 * step) || norm_try <= config.tol * 0.1 {
                    u = u_try;
                    accepted_steps += 1;
                    improved = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if !improved {
            return None;
        }
    }

    let (mut xi_cand, mut theta_cand, mut s_cand, _) =
        idx.unpack_real(&regimes, &net.s0, net.floor_frac, &u);
    xi_cand.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    theta_cand.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    s_cand
        .iter_mut()
        .enumerate()
        .for_each(|(a, v)| *v = v.clamp(0.0, net.s0[a]));

    let mono_tol = 1e-10;
    let is_greatest = branch == ClearingEquilibriumBranch::Greatest;
    for i in 0..net.n {
        let bad = if is_greatest {
            xi_cand[i] > xi_cur[i] + mono_tol || theta_cand[i] < theta_cur[i] - mono_tol
        } else {
            xi_cand[i] < xi_cur[i] - mono_tol || theta_cand[i] > theta_cur[i] + mono_tol
        };
        if bad {
            return None;
        }
    }
    for a in 0..net.m {
        let bad = if is_greatest {
            s_cand[a] > s_cur[a] + mono_tol * net.s0[a]
        } else {
            s_cand[a] < s_cur[a] - mono_tol * net.s0[a]
        };
        if bad {
            return None;
        }
    }

    // Berman--Plemmons M-matrix local stability certificate (rho(M_nonneg) < 1).
    let (_, jac_cand) =
        eval_active_residual_and_jacobian_f64(net, &regimes, &idx, &ccp_charges, &u).ok()?;
    let lu_cand = LuFactorF64::factor(&jac_cand, idx.d).ok()?;
    let mut rhs_sgn = vec![1.0; idx.d];
    rhs_sgn[n_def..n_def + n_liq].fill(-1.0);
    let w = lu_cand.solve_f64(&rhs_sgn);
    if (0..idx.d).any(|k| !w[k].is_finite() || w[k] * rhs_sgn[k] <= 0.0) {
        return None;
    }

    let (def_chk, _, _, _, fp_res) =
        tarski_step_f64(net, in_default, &xi_cand, &theta_cand, &s_cand);
    if def_chk != in_default || fp_res > config.tol {
        return None;
    }
    Some(NewtonPolishResult {
        xi: xi_cand,
        theta: theta_cand,
        s: s_cand,
        steps: accepted_steps,
    })
}

fn solve_extremal_primal(
    net: &PrimalNetwork,
    branch: ClearingEquilibriumBranch,
    config: &SystemicClearingConfig,
) -> Result<PrimalEquilibriumState, SystemicClearingError> {
    let (n, m) = (net.n, net.m);
    let (mut in_default, mut xi, mut theta, mut s) = match branch {
        ClearingEquilibriumBranch::Greatest => {
            (vec![false; n], vec![1.0; n], vec![0.0; n], net.s0.clone())
        }
        ClearingEquilibriumBranch::Least => {
            let s_min = (0..m)
                .map(|a| {
                    let q_max: f64 = (0..n).map(|i| net.w_liq[i][a] * net.x[i][a]).sum();
                    price_from_volume_f64(net, a, q_max)
                })
                .collect();
            (vec![true; n], vec![0.0; n], vec![1.0; n], s_min)
        }
    };

    let (mut iterations, mut newton_polish_steps, mut stable_def_streak) = (0usize, 0usize, 0usize);
    let mut last_res = f64::INFINITY;
    let mut prev_def = in_default.clone();

    let try_polish = |in_def: &[bool],
                      xi_s: &mut Vec<f64>,
                      th_s: &mut Vec<f64>,
                      s_s: &mut Vec<f64>,
                      res_out: &mut f64,
                      steps_out: &mut usize| {
        if let Some(p) =
            try_active_regime_newton_polish(net, branch, in_def, xi_s, th_s, s_s, config)
        {
            *xi_s = p.xi;
            *th_s = p.theta;
            *s_s = p.s;
            *steps_out += p.steps;
            *res_out = tarski_step_f64(net, in_def, xi_s, th_s, s_s).4;
        }
    };

    for iter in 0..config.max_iterations {
        iterations = iter + 1;
        let (next_def, next_xi, next_theta, next_s, res) =
            tarski_step_f64(net, &in_default, &xi, &theta, &s);
        if !res.is_finite() {
            return Err(SystemicClearingError::NonFiniteOutput {
                stage: "tarski_iteration",
            });
        }
        let def_changed = next_def != in_default;
        (in_default, xi, theta, s, last_res) = (next_def, next_xi, next_theta, next_s, res);

        if !def_changed && res <= config.tol {
            if res > 1e-15 {
                try_polish(
                    &in_default,
                    &mut xi,
                    &mut theta,
                    &mut s,
                    &mut last_res,
                    &mut newton_polish_steps,
                );
            }
            break;
        }
        if in_default == prev_def {
            stable_def_streak += 1;
        } else {
            prev_def.clone_from(&in_default);
            stable_def_streak = 0;
        }
        if stable_def_streak >= 1 && in_default.iter().any(|&d| d) {
            safe_fda_linear_accelerate(net, branch, &in_default, &mut xi, &s);
        }
        if stable_def_streak >= 6 && (stable_def_streak == 6 || stable_def_streak % 20 == 0) {
            try_polish(
                &in_default,
                &mut xi,
                &mut theta,
                &mut s,
                &mut last_res,
                &mut newton_polish_steps,
            );
            if last_res <= config.tol {
                break;
            }
        }
    }
    if last_res > config.tol {
        try_polish(
            &in_default,
            &mut xi,
            &mut theta,
            &mut s,
            &mut last_res,
            &mut newton_polish_steps,
        );
    }
    if last_res > config.tol {
        return Err(SystemicClearingError::ConvergenceFailed {
            residual: last_res,
            iterations,
        });
    }

    let ccp_charges = net.ccp_charges(&in_default);
    let (regimes, asset_unclipped) =
        classify_active_regime_f64(net, &in_default, &xi, &s, &ccp_charges);

    Ok(PrimalEquilibriumState {
        in_default,
        xi,
        theta,
        s,
        regimes,
        asset_unclipped,
        ccp_charges,
        fixed_point_residual: last_res,
        iterations,
        newton_polish_steps,
    })
}

// ============================================================================
// Regime-Boundary Detection, Active-Regime Newton-IFT, & Unified Assembly
// ============================================================================

fn check_regime_margins(
    net: &PrimalNetwork,
    primal: &PrimalEquilibriumState,
    enforce_smooth: bool,
    tol: f64,
) -> Result<f64, SystemicClearingError> {
    let ib = compute_interbank_inflows_f64(net, &primal.xi);
    let (v_tot, v_liq) = compute_portfolio_values_f64(net, &primal.s);
    let mut kinks = KinkTracker::new(enforce_smooth, tol, f64::INFINITY);

    for i in 0..net.n {
        let tau_i = primal.ccp_charges[i];
        if split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], tau_i).1 > 0.0 {
            let equity = net.e[i] + ib[i] + v_tot[i] - net.bar_p[i] - tau_i;
            let scale = 1.0_f64.max(net.bar_p[i] + tau_i);
            kinks.record("solvency_threshold", i, equity.abs() / scale)?;
        }
        if tau_i > 0.0 {
            kinks.record_pair("ccp_buffer_exhaustion", i, tau_i, net.e[i])?;
        }
        if !primal.in_default[i] {
            if v_liq[i] > 0.0 {
                let (th_raw, _, th_cash, th_lev_opt) =
                    compute_liquidation_raw_f64(net, i, ib[i], v_tot[i], v_liq[i], tau_i);
                kinks.record("liquidation_lower_bound", i, th_raw.abs())?;
                kinks.record("liquidation_upper_bound", i, (th_raw - 1.0).abs())?;
                if let (NodeRegime::SolventPartialLiquidation { .. }, Some(th_lev)) =
                    (primal.regimes[i], th_lev_opt)
                {
                    kinks.record("liquidation_driver_tie", i, (th_cash - th_lev).abs())?;
                }
            } else if net.v_liq_s0[i] > 0.0 {
                let (num_cash, num_lev_opt) =
                    liquidation_numerators_f64(net, i, ib[i], v_tot[i], tau_i);
                let num_max = num_lev_opt.map_or(num_cash, |nl| num_cash.max(nl));
                kinks.record(
                    "liquidation_lower_bound",
                    i,
                    num_max.abs() / net.v_liq_s0[i],
                )?;
            }
        }
    }

    if net.impact_model == PriceImpactModel::ClippedLinear {
        for a in 0..net.m {
            let q_a: f64 = (0..net.n)
                .map(|i| net.w_liq[i][a] * primal.theta[i] * net.x[i][a])
                .sum();
            kinks.record(
                "linear_price_floor",
                a,
                ((1.0 - net.gamma[a] * q_a) - net.floor_frac).abs(),
            )?;
        }
    }
    Ok(kinks.min_margin)
}

struct PrimalActiveIftCache {
    primal: PrimalEquilibriumState,
    idx: ActiveIndexMap,
    u_star: Vec<f64>,
    lu: Option<LuFactorF64>,
    min_regime_margin: f64,
}

fn prepare_primal_ift_cache(
    net: &PrimalNetwork,
    primal: PrimalEquilibriumState,
    enforce_smooth: bool,
    tol: f64,
) -> Result<PrimalActiveIftCache, SystemicClearingError> {
    let min_regime_margin = check_regime_margins(net, &primal, enforce_smooth, tol)?;
    let idx = ActiveIndexMap::from_regimes(&primal.regimes, &primal.asset_unclipped);
    let u_star = idx.pack_f64(&primal.xi, &primal.theta, &primal.s, &net.s0);

    let lu = if enforce_smooth {
        if idx.d > 0 {
            let (_, jac) = eval_active_residual_and_jacobian_f64(
                net,
                &primal.regimes,
                &idx,
                &primal.ccp_charges,
                &u_star,
            )?;
            Some(LuFactorF64::factor(&jac, idx.d)?)
        } else {
            Some(LuFactorF64 {
                d: 0,
                lu: Vec::new(),
                piv: Vec::new(),
            })
        }
    } else {
        None
    };
    Ok(PrimalActiveIftCache {
        primal,
        idx,
        u_star,
        lu,
        min_regime_margin,
    })
}

struct SplitCcpObligations<T: Real> {
    bar_p: Vec<T>,
    tau: Vec<T>,
    tau_cash: Vec<T>,
    e_eff: Vec<T>,
    tau_debt: Vec<T>,
    bar_p_eff: Vec<T>,
}

fn compute_split_ccp_obligations<T: Real>(
    spec: &SystemicClearingSpec<T>,
    primal_ccp_charges: &[f64],
    ccp_outcome: Option<&CcpWaterfallOutcome<T>>,
) -> SplitCcpObligations<T> {
    let n = spec.liquid_buffers.len();
    let mut bar_p = Vec::with_capacity(n);
    let mut tau = Vec::with_capacity(n);
    let mut tau_cash = Vec::with_capacity(n);
    let mut e_eff = Vec::with_capacity(n);
    let mut tau_debt = Vec::with_capacity(n);
    let mut bar_p_eff = Vec::with_capacity(n);

    for i in 0..n {
        let mut bp = spec.external_liabilities[i];
        for &lij in &spec.interbank_liabilities[i] {
            bp += lij;
        }
        let t_i = ccp_outcome.map_or_else(T::zero, |out| out.member_ccp_charges[i]);
        let (tc, ee, td, bpe) = if primal_ccp_charges[i] <= spec.liquid_buffers[i].val() {
            (t_i, spec.liquid_buffers[i] - t_i, T::zero(), bp)
        } else {
            let debt = t_i - spec.liquid_buffers[i];
            (spec.liquid_buffers[i], T::zero(), debt, bp + debt)
        };
        bar_p.push(bp);
        tau.push(t_i);
        tau_cash.push(tc);
        e_eff.push(ee);
        tau_debt.push(td);
        bar_p_eff.push(bpe);
    }
    SplitCcpObligations {
        bar_p,
        tau,
        tau_cash,
        e_eff,
        tau_debt,
        bar_p_eff,
    }
}

struct LiftedState<T: Real> {
    xi: Vec<T>,
    theta: Vec<T>,
    s: Vec<T>,
}

/// Unified equilibrium assembly from converged (or IFT-lifted) `(xi, theta, s)` in `<T: Real>`.
fn assemble_equilibrium<T: Real>(
    spec: &SystemicClearingSpec<T>,
    primal: &PrimalEquilibriumState,
    state: LiftedState<T>,
    ccp_outcome: Option<CcpWaterfallOutcome<T>>,
    split: &SplitCcpObligations<T>,
    kinks: (f64, f64),
) -> Result<SystemicClearingEquilibrium<T>, SystemicClearingError> {
    let LiftedState {
        xi: xi_t,
        theta: theta_t,
        s: s_t,
    } = state;
    let (min_margin, kink_tol) = kinks;
    let n = spec.liquid_buffers.len();
    let m = spec.initial_prices.len();

    let mut q_t = vec![T::zero(); m];
    for (a, q_a) in q_t.iter_mut().enumerate() {
        let mut acc = T::zero();
        for i in 0..n {
            acc += liq_weight_real(spec, i, a) * theta_t[i] * spec.illiquid_holdings[i][a];
        }
        *q_a = acc;
    }

    let ib_t = compute_interbank_inflows_real(spec, &xi_t);

    let mut payments = Vec::with_capacity(n);
    let mut external_payments = Vec::with_capacity(n);
    let mut total_liquid_inflows = Vec::with_capacity(n);
    let mut illiquid_portfolio_values = Vec::with_capacity(n);
    let mut equities = Vec::with_capacity(n);

    let mut total_payment_shortfall = T::zero();
    let mut external_creditor_shortfall = T::zero();
    let mut fire_sale_mtm_loss = T::zero();
    let mut bankruptcy_deadweight_loss = T::zero();
    let mut ccp_waterfall_drain = T::zero();
    let mut total_post_clearing_equity = T::zero();
    let mut sum_ext_payments = T::zero();
    let mut rhs_conservation = T::zero();

    for i in 0..n {
        let p_i = xi_t[i] * split.bar_p[i];
        let p_ext_i =
            xi_t[i] * (spec.external_liabilities[i] + split.tau_debt[i]) + split.tau_cash[i];
        let inflow_i = split.e_eff[i] + ib_t[i];

        let mut v_i = T::zero();
        for a in 0..m {
            v_i += spec.illiquid_holdings[i][a] * s_t[a];
            fire_sale_mtm_loss += spec.illiquid_holdings[i][a] * (spec.initial_prices[a] - s_t[a]);
        }

        let eq_i = if primal.in_default[i] {
            bankruptcy_deadweight_loss += (T::one() - spec.liquid_recovery_alpha[i]) * inflow_i
                + (T::one() - spec.illiquid_recovery_beta[i]) * v_i;
            T::zero()
        } else {
            inflow_i + v_i - split.bar_p_eff[i]
        };

        total_payment_shortfall += (T::one() - xi_t[i]) * split.bar_p[i];
        external_creditor_shortfall += (T::one() - xi_t[i]) * spec.external_liabilities[i];
        ccp_waterfall_drain += split.tau_cash[i] + xi_t[i] * split.tau_debt[i];
        total_post_clearing_equity += eq_i;
        sum_ext_payments += p_ext_i;
        rhs_conservation += spec.liquid_buffers[i] + v_i;

        payments.push(p_i);
        external_payments.push(p_ext_i);
        total_liquid_inflows.push(inflow_i);
        illiquid_portfolio_values.push(v_i);
        equities.push(eq_i);
    }

    let total_systemic_loss = total_payment_shortfall + fire_sale_mtm_loss + ccp_waterfall_drain;
    let flow_of_funds_residual =
        (total_post_clearing_equity + sum_ext_payments + bankruptcy_deadweight_loss)
            - rhs_conservation;

    let all_finite = payments.iter().all(|v| v.all_lanes_finite())
        && xi_t.iter().all(|v| v.all_lanes_finite())
        && theta_t.iter().all(|v| v.all_lanes_finite())
        && s_t.iter().all(|v| v.all_lanes_finite())
        && equities.iter().all(|v| v.all_lanes_finite())
        && total_systemic_loss.all_lanes_finite()
        && flow_of_funds_residual.all_lanes_finite();
    if !all_finite {
        return Err(SystemicClearingError::NonFiniteOutput {
            stage: "equilibrium_assembly",
        });
    }

    Ok(SystemicClearingEquilibrium {
        payments,
        recovery_ratios: xi_t,
        external_payments,
        interbank_inflows: ib_t,
        effective_buffers: split.e_eff.clone(),
        total_liquid_inflows,
        illiquid_portfolio_values,
        liquidation_fractions: theta_t,
        aggregate_liquidated_volumes: q_t,
        clearing_prices: s_t,
        equities,
        regimes: primal.regimes.clone(),
        ccp_outcome,
        total_payment_shortfall,
        external_creditor_shortfall,
        fire_sale_mtm_loss,
        bankruptcy_deadweight_loss,
        ccp_waterfall_drain,
        total_post_clearing_equity,
        total_systemic_loss,
        flow_of_funds_residual,
        fixed_point_residual: primal.fixed_point_residual,
        iterations: primal.iterations,
        newton_polish_steps: primal.newton_polish_steps,
        min_regime_margin: min_margin,
        at_degenerate_regime_boundary: min_margin <= kink_tol,
    })
}

/// Lift a converged primal equilibrium into `<T: Real>` using 1 (first-order) or 2
/// (second-order) fixed-Jacobian Newton--IFT sweeps against the cached primal LU factor.
fn lift_equilibrium_with_cache<T: Real>(
    spec: &SystemicClearingSpec<T>,
    net: &PrimalNetwork,
    cache: &PrimalActiveIftCache,
    enforce_smooth: bool,
    kink_tol: f64,
) -> Result<SystemicClearingEquilibrium<T>, SystemicClearingError> {
    let n = spec.liquid_buffers.len();
    let m = spec.initial_prices.len();
    let primal = &cache.primal;
    let idx = &cache.idx;

    let mut kinks = KinkTracker::new(enforce_smooth, kink_tol, cache.min_regime_margin);
    let ccp_outcome = match &spec.ccp_waterfall {
        Some(ccp_spec) => Some(eval_real_ccp_outcome(
            ccp_spec,
            &primal.in_default,
            &mut kinks,
        )?),
        None => None,
    };
    let split = compute_split_ccp_obligations(spec, &primal.ccp_charges, ccp_outcome.as_ref());

    // Check active-AD zero-boundary kinks skipped by primal-only checks.
    let has_active_liq_slice = |i: usize| -> bool {
        (0..m).any(|a| {
            let w = liq_weight_real(spec, i, a);
            let x = spec.illiquid_holdings[i][a];
            (w.val() > 0.0 && x.has_nonzero_derivative_lanes())
                || (x.val() > 0.0 && w.has_nonzero_derivative_lanes())
                || (w.has_nonzero_derivative_lanes() && x.has_nonzero_derivative_lanes())
        })
    };
    let mut needs_primal_flows = false;
    for i in 0..n {
        let tau_i = primal.ccp_charges[i];
        if split.tau[i].has_nonzero_derivative_lanes() {
            kinks.record_pair("ccp_buffer_exhaustion", i, tau_i, net.e[i])?;
        }
        let (_, primal_bar_p_eff) = split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], tau_i);
        if (primal_bar_p_eff <= 0.0 && split.bar_p_eff[i].has_nonzero_derivative_lanes())
            || (!primal.in_default[i] && net.v_liq_s0[i] <= 0.0 && has_active_liq_slice(i))
        {
            needs_primal_flows = true;
        }
    }
    if needs_primal_flows {
        let ib_f64 = compute_interbank_inflows_f64(net, &primal.xi);
        let (v_tot_f64, _) = compute_portfolio_values_f64(net, &primal.s);
        for i in 0..n {
            let tau_i = primal.ccp_charges[i];
            let (_, primal_bar_p_eff) =
                split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], tau_i);
            if primal_bar_p_eff <= 0.0 && split.bar_p_eff[i].has_nonzero_derivative_lanes() {
                let equity = net.e[i] + ib_f64[i] + v_tot_f64[i] - net.bar_p[i] - tau_i;
                let scale = 1.0_f64.max(net.bar_p[i] + tau_i);
                kinks.record("solvency_threshold", i, equity.abs() / scale)?;
            }
            if !primal.in_default[i] && net.v_liq_s0[i] <= 0.0 && has_active_liq_slice(i) {
                let (num_cash, num_lev_opt) =
                    liquidation_numerators_f64(net, i, ib_f64[i], v_tot_f64[i], tau_i);
                let num_max = num_lev_opt.map_or(num_cash, |nl| num_cash.max(nl));
                if num_max >= -kink_tol {
                    kinks.record("liquidation_lower_bound", i, 0.0)?;
                }
            }
        }
    }

    let state = if let Some(lu) = &cache.lu {
        let mut u_t: Vec<T> = cache.u_star.iter().copied().map(T::from_f64).collect();
        if idx.d > 0 {
            let eval_residual_t = |u_cur: &[T]| -> Vec<T> {
                let (xi_t, theta_t, s_t, s_tilde_t) = idx.unpack_real(
                    &primal.regimes,
                    &spec.initial_prices,
                    spec.linear_price_floor_fraction,
                    u_cur,
                );
                let ib_t = compute_interbank_inflows_real(spec, &xi_t);
                let mut v_tot_t = vec![T::zero(); n];
                let mut v_liq_t = vec![T::zero(); n];
                for i in 0..n {
                    let mut vt = T::zero();
                    let mut vl = T::zero();
                    for a in 0..m {
                        let xsa = spec.illiquid_holdings[i][a] * s_t[a];
                        vt += xsa;
                        vl += liq_weight_real(spec, i, a) * xsa;
                    }
                    v_tot_t[i] = vt;
                    v_liq_t[i] = vl;
                }

                let mut res = Vec::with_capacity(idx.d);
                for &i in &idx.def_nodes {
                    let numer = spec.liquid_recovery_alpha[i] * (split.e_eff[i] + ib_t[i])
                        + spec.illiquid_recovery_beta[i] * v_tot_t[i];
                    res.push(xi_t[i] - numer / split.bar_p_eff[i]);
                }
                for &(i, driver) in &idx.liq_nodes {
                    let target = match driver {
                        LiquidationDriver::CashShortfall => {
                            (split.bar_p[i] + split.tau[i] - (spec.liquid_buffers[i] + ib_t[i]))
                                / v_liq_t[i]
                        }
                        LiquidationDriver::LeverageCap => {
                            let lam = spec.leverage_caps[i].unwrap_or_else(T::one);
                            let equity = spec.liquid_buffers[i] + ib_t[i] + v_tot_t[i]
                                - split.bar_p[i]
                                - split.tau[i];
                            (v_tot_t[i] + spec.interbank_risk_weight * ib_t[i] - lam * equity)
                                / v_liq_t[i]
                        }
                    };
                    res.push(theta_t[i] - target);
                }
                for &a in &idx.act_assets {
                    let mut q_a = T::zero();
                    for i in 0..n {
                        q_a +=
                            liq_weight_real(spec, i, a) * theta_t[i] * spec.illiquid_holdings[i][a];
                    }
                    let phi = match spec.impact_model {
                        PriceImpactModel::Exponential => (-spec.impact_gamma[a] * q_a).exp(),
                        PriceImpactModel::ClippedLinear => T::one() - spec.impact_gamma[a] * q_a,
                    };
                    res.push(s_tilde_t[a] - phi);
                }
                res
            };

            let passes = if T::needs_second_order() { 2 } else { 1 };
            for _ in 0..passes {
                let neg_res: Vec<T> = eval_residual_t(&u_t).into_iter().map(|v| -v).collect();
                let du = lu.solve_real(&neg_res);
                for k in 0..idx.d {
                    let updated = u_t[k] + du[k];
                    let drift = updated.val() - cache.u_star[k];
                    u_t[k] = if drift != 0.0 {
                        updated - drift
                    } else {
                        updated
                    };
                }
            }
        }

        let (xi, theta, s, _) = idx.unpack_real(
            &primal.regimes,
            &spec.initial_prices,
            spec.linear_price_floor_fraction,
            &u_t,
        );
        LiftedState { xi, theta, s }
    } else {
        LiftedState {
            xi: primal.xi.iter().copied().map(T::from_f64).collect(),
            theta: primal.theta.iter().copied().map(T::from_f64).collect(),
            s: primal.s.iter().copied().map(T::from_f64).collect(),
        }
    };

    assemble_equilibrium(
        spec,
        primal,
        state,
        ccp_outcome,
        &split,
        (kinks.min_margin, kink_tol),
    )
}

fn lift_or_assemble<T: Real>(
    spec: &SystemicClearingSpec<T>,
    net: &PrimalNetwork,
    primal: PrimalEquilibriumState,
    needs_ad: bool,
    config: &SystemicClearingConfig,
) -> Result<SystemicClearingEquilibrium<T>, SystemicClearingError> {
    let enforce_smooth = needs_ad || config.require_smooth_regime;
    let cache = prepare_primal_ift_cache(net, primal, enforce_smooth, config.regime_boundary_tol)?;
    lift_equilibrium_with_cache(
        spec,
        net,
        &cache,
        enforce_smooth,
        config.regime_boundary_tol,
    )
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Solve a single extremal Tarski clearing-and-fire-sale equilibrium (`Greatest` or `Least`)
/// with Active-Regime M-matrix Newton--IFT sensitivities in `<T: Real>` and
/// [`TapeScope::rollback_on_err`] tape hygiene.
pub fn try_solve_systemic_clearing_branch<T: Real>(
    spec: &SystemicClearingSpec<T>,
    branch: ClearingEquilibriumBranch,
    config: &SystemicClearingConfig,
) -> Result<SystemicClearingEquilibrium<T>, SystemicClearingError> {
    TapeScope::rollback_on_err(|| {
        validate_config(config)?;
        let (net, any_ad) = validate_and_extract_primal(spec)?;
        let primal = solve_extremal_primal(&net, branch, config)?;
        lift_or_assemble(spec, &net, primal, any_ad, config)
    })
}

/// Solve BOTH the Pareto-dominant Greatest Clearing Equilibrium `(p^*, theta^*, S^*)`
/// and the worst-case Least Clearing Equilibrium `(p_*, theta_*, S_*)` on the Tarski
/// lattice, certifying uniqueness versus self-fulfilling multiplicity
/// `||p^* - p_*||_1 + ||S^* - S_*||_1`, and lifting exact 1st- and 2nd-order
/// Active-Regime Newton--IFT sensitivities in `<T: Real>`.
pub fn try_solve_systemic_clearing_firesale<T: Real>(
    spec: &SystemicClearingSpec<T>,
    config: &SystemicClearingConfig,
) -> Result<SystemicClearingReport<T>, SystemicClearingError> {
    TapeScope::rollback_on_err(|| {
        validate_config(config)?;
        let (net, any_ad) = validate_and_extract_primal(spec)?;
        let greatest_primal =
            solve_extremal_primal(&net, ClearingEquilibriumBranch::Greatest, config)?;
        let least_primal = solve_extremal_primal(&net, ClearingEquilibriumBranch::Least, config)?;

        let p_gap_f64: f64 = (0..net.n)
            .map(|i| (greatest_primal.xi[i] - least_primal.xi[i]).abs() * net.bar_p[i])
            .sum();
        let s_gap_f64: f64 = (0..net.m)
            .map(|a| (greatest_primal.s[a] - least_primal.s[a]).abs())
            .sum();
        let theta_gap_f64: f64 = (0..net.n)
            .map(|i| (greatest_primal.theta[i] - least_primal.theta[i]).abs())
            .sum();
        let same_equilibrium = (p_gap_f64 + s_gap_f64 + theta_gap_f64) <= config.tol.max(1e-12)
            && greatest_primal.regimes == least_primal.regimes
            && greatest_primal.asset_unclipped == least_primal.asset_unclipped;

        let greatest = lift_or_assemble(spec, &net, greatest_primal, any_ad, config)?;
        let least = if same_equilibrium {
            let mut cloned = greatest.clone();
            cloned.fixed_point_residual = least_primal.fixed_point_residual;
            cloned.iterations = least_primal.iterations;
            cloned.newton_polish_steps = least_primal.newton_polish_steps;
            cloned
        } else {
            lift_or_assemble(spec, &net, least_primal, any_ad, config)?
        };

        let mut payment_multiplicity_l1 = T::zero();
        let mut liquidation_multiplicity_l1 = T::zero();
        for i in 0..net.n {
            payment_multiplicity_l1 += greatest.payments[i] - least.payments[i];
            liquidation_multiplicity_l1 +=
                least.liquidation_fractions[i] - greatest.liquidation_fractions[i];
        }
        let mut price_multiplicity_l1 = T::zero();
        for a in 0..net.m {
            price_multiplicity_l1 += greatest.clearing_prices[a] - least.clearing_prices[a];
        }
        let multiplicity_gap_l1 = payment_multiplicity_l1 + price_multiplicity_l1;
        let has_multiple_equilibria = multiplicity_gap_l1.val().abs() > config.multiplicity_tol;

        Ok(SystemicClearingReport {
            greatest,
            least,
            payment_multiplicity_l1,
            price_multiplicity_l1,
            liquidation_multiplicity_l1,
            multiplicity_gap_l1,
            has_multiple_equilibria,
        })
    })
}

fn spec_f64_to_dual2<const K: usize>(
    spec: &SystemicClearingSpec<f64>,
) -> SystemicClearingSpec<Dual2<K>> {
    let mv = |v: &[f64]| -> Vec<Dual2<K>> { v.iter().copied().map(Dual2::from_f64).collect() };
    let mm = |m: &[Vec<f64>]| -> Vec<Vec<Dual2<K>>> { m.iter().map(|r| mv(r)).collect() };
    SystemicClearingSpec {
        liquid_buffers: mv(&spec.liquid_buffers),
        illiquid_holdings: mm(&spec.illiquid_holdings),
        initial_prices: mv(&spec.initial_prices),
        interbank_liabilities: mm(&spec.interbank_liabilities),
        external_liabilities: mv(&spec.external_liabilities),
        liquid_recovery_alpha: mv(&spec.liquid_recovery_alpha),
        illiquid_recovery_beta: mv(&spec.illiquid_recovery_beta),
        liquidation_weights: mm(&spec.liquidation_weights),
        leverage_caps: spec
            .leverage_caps
            .iter()
            .map(|opt| opt.map(Dual2::from_f64))
            .collect(),
        interbank_risk_weight: Dual2::from_f64(spec.interbank_risk_weight),
        impact_model: spec.impact_model,
        impact_gamma: mv(&spec.impact_gamma),
        linear_price_floor_fraction: Dual2::from_f64(spec.linear_price_floor_fraction),
        ccp_waterfall: spec.ccp_waterfall.as_ref().map(|c| CcpWaterfallSpec {
            member_default_loss: mv(&c.member_default_loss),
            initial_margin: mv(&c.initial_margin),
            default_fund: mv(&c.default_fund),
            vmgh_eligible_gains: mv(&c.vmgh_eligible_gains),
            vmgh_haircut_cap: Dual2::from_f64(c.vmgh_haircut_cap),
            skin_in_the_game: Dual2::from_f64(c.skin_in_the_game),
            assessment_caps: mv(&c.assessment_caps),
            vmgh_placement: c.vmgh_placement,
        }),
    }
}

/// Compute exact 1st- and 2nd-order Differential DebtRank (`dL_sys/de_k`,
/// `d^2 L_sys/(de_k de_l)`), equity buffer multipliers, fire-sale amplification
/// multipliers (`dS_m^*/dgamma_r`, `d^2 S_m^*/dgamma_r^2`), and CCP IM/DF/SITG
/// sensitivities via a single primal solve + cached LU Active-Regime Newton--IFT sweeps.
pub fn try_compute_differential_debtrank(
    spec: &SystemicClearingSpec<f64>,
    branch: ClearingEquilibriumBranch,
    config: &SystemicClearingConfig,
) -> Result<DifferentialDebtRankReport, SystemicClearingError> {
    TapeScope::rollback_on_err(|| {
        validate_config(config)?;
        let (net, _) = validate_and_extract_primal(spec)?;
        let primal = solve_extremal_primal(&net, branch, config)?;
        let cache = prepare_primal_ift_cache(&net, primal, true, config.regime_boundary_tol)?;
        let equilibrium =
            lift_equilibrium_with_cache(spec, &net, &cache, true, config.regime_boundary_tol)?;

        let (n, m) = (net.n, net.m);
        let base_d2: SystemicClearingSpec<Dual2<8>> = spec_f64_to_dual2(spec);
        let lift_d2 = |s: &SystemicClearingSpec<Dual2<8>>| {
            lift_equilibrium_with_cache(s, &net, &cache, true, config.regime_boundary_tol)
        };

        // 1. Batched block-pair Dual2<8> sweeps for full N x N buffer Hessian & gradients.
        const HALF: usize = 4;
        let mut d_loss_de = vec![0.0; n];
        let mut d2_loss_de2 = vec![vec![0.0; n]; n];
        let mut d_eq_de = vec![0.0; n];
        let blocks = n.div_ceil(HALF);

        for b1 in 0..blocks {
            let (s1, e1) = (b1 * HALF, ((b1 + 1) * HALF).min(n));
            for b2 in b1..blocks {
                let (s2, e2) = (b2 * HALF, ((b2 + 1) * HALF).min(n));
                let mut seeded = base_d2.clone();
                for (lane, k) in (s1..e1).enumerate() {
                    seeded.liquid_buffers[k] = Dual2::variable(spec.liquid_buffers[k], lane);
                }
                if b2 > b1 {
                    for (off, l) in (s2..e2).enumerate() {
                        seeded.liquid_buffers[l] =
                            Dual2::variable(spec.liquid_buffers[l], HALF + off);
                    }
                }
                let lifted = lift_d2(&seeded)?;
                let (loss_d2, eq_d2) = (
                    lifted.total_systemic_loss,
                    lifted.total_post_clearing_equity,
                );
                if b1 == b2 {
                    for (la, k) in (s1..e1).enumerate() {
                        (d_loss_de[k], d_eq_de[k]) = (loss_d2.d1[la], eq_d2.d1[la]);
                        for (lb, l) in (s1..e1).enumerate() {
                            d2_loss_de2[k][l] = loss_d2.d2[la][lb];
                        }
                    }
                } else {
                    for (la, k) in (s1..e1).enumerate() {
                        for (lb, l) in (s2..e2).enumerate() {
                            let h = loss_d2.d2[la][HALF + lb];
                            (d2_loss_de2[k][l], d2_loss_de2[l][k]) = (h, h);
                        }
                    }
                }
            }
        }

        // 2. Fire-sale amplification multipliers d(S_m^*)/d(gamma_r) and d^2(S_m^*)/d(gamma_r)^2.
        let mut d_prices_d_gamma = vec![vec![0.0; m]; m];
        let mut d2_prices_d_gamma2 = vec![vec![0.0; m]; m];
        for gb in 0..m.div_ceil(8) {
            let (start, end) = (gb * 8, ((gb + 1) * 8).min(m));
            let mut seeded = base_d2.clone();
            for (lane, r) in (start..end).enumerate() {
                seeded.impact_gamma[r] = Dual2::variable(spec.impact_gamma[r], lane);
            }
            let lifted = lift_d2(&seeded)?;
            for m_idx in 0..m {
                for (lane, r) in (start..end).enumerate() {
                    d_prices_d_gamma[m_idx][r] = lifted.clearing_prices[m_idx].d1[lane];
                    d2_prices_d_gamma2[m_idx][r] = lifted.clearing_prices[m_idx].d2[lane][lane];
                }
            }
        }

        // 3. CCP IM / DF / SITG sensitivities via batched Dual2<8> sweeps (4 IM + 4 DF per sweep).
        let (d_loss_d_im, d_loss_d_df, d_loss_d_sitg) = if let Some(ccp_f64) = &spec.ccp_waterfall {
            let (mut d_im, mut d_df) = (vec![0.0; n], vec![0.0; n]);
            for b in 0..n.div_ceil(HALF) {
                let (start, end) = (b * HALF, ((b + 1) * HALF).min(n));
                let mut seeded = base_d2.clone();
                if let Some(c) = seeded.ccp_waterfall.as_mut() {
                    for (lane, k) in (start..end).enumerate() {
                        c.initial_margin[k] = Dual2::variable(ccp_f64.initial_margin[k], lane);
                        c.default_fund[k] = Dual2::variable(ccp_f64.default_fund[k], HALF + lane);
                    }
                }
                let lifted = lift_d2(&seeded)?;
                for (lane, k) in (start..end).enumerate() {
                    (d_im[k], d_df[k]) = (
                        lifted.total_systemic_loss.d1[lane],
                        lifted.total_systemic_loss.d1[HALF + lane],
                    );
                }
            }
            let mut seeded_sitg = base_d2;
            if let Some(c) = seeded_sitg.ccp_waterfall.as_mut() {
                c.skin_in_the_game = Dual2::variable(ccp_f64.skin_in_the_game, 0);
            }
            (
                Some(d_im),
                Some(d_df),
                Some(lift_d2(&seeded_sitg)?.total_systemic_loss.d1[0]),
            )
        } else {
            (None, None, None)
        };

        Ok(DifferentialDebtRankReport {
            branch,
            equilibrium,
            d_systemic_loss_d_buffer: d_loss_de,
            d2_systemic_loss_d_buffer2: d2_loss_de2,
            d_equity_d_buffer: d_eq_de,
            d_prices_d_impact_gamma: d_prices_d_gamma,
            d2_prices_d_impact_gamma2: d2_prices_d_gamma2,
            d_systemic_loss_d_im: d_loss_d_im,
            d_systemic_loss_d_df: d_loss_d_df,
            d_systemic_loss_d_sitg: d_loss_d_sitg,
        })
    })
}

/// Execute parallel multi-scenario systemic stress sweeps via `rayon`, preserving
/// deterministic input scenario ordering and strict error contracts.
pub fn try_run_systemic_stress_sweep(
    base: &SystemicClearingSpec<f64>,
    scenarios: &[SystemicStressScenario],
    config: &SystemicClearingConfig,
    clamp_buffers_nonnegative: bool,
) -> Result<SystemicStressSweepReport, SystemicClearingError> {
    TapeScope::rollback_on_err(|| {
        validate_config(config)?;
        let (base_net, _) = validate_and_extract_primal(base)?;
        if scenarios.is_empty() {
            return Err(invalid("stress sweep requires at least one scenario"));
        }
        if scenarios.len() > MAX_SYSTEMIC_STRESS_SCENARIOS {
            return Err(SystemicClearingError::DimensionCapExceeded {
                kind: "stress_scenarios",
                actual: scenarios.len(),
                max: MAX_SYSTEMIC_STRESS_SCENARIOS,
            });
        }

        let (n, m) = (base_net.n, base_net.m);
        for sc in scenarios {
            if (!sc.buffer_shocks.is_empty() && sc.buffer_shocks.len() != n)
                || (!sc.initial_price_multipliers.is_empty()
                    && sc.initial_price_multipliers.len() != m)
                || (!sc.impact_gamma_multipliers.is_empty()
                    && sc.impact_gamma_multipliers.len() != m)
                || (!sc.ccp_loss_shocks.is_empty()
                    && (base.ccp_waterfall.is_none() || sc.ccp_loss_shocks.len() != n))
            {
                return Err(invalid("stress scenario shock vector length mismatch"));
            }
            if sc
                .initial_price_multipliers
                .iter()
                .any(|&mult| !mult.is_finite() || mult <= 0.0)
            {
                return Err(invalid(
                    "stress scenario initial_price_multipliers must be finite and strictly positive",
                ));
            }
            if sc
                .impact_gamma_multipliers
                .iter()
                .any(|&mult| !mult.is_finite() || mult < 0.0)
            {
                return Err(invalid(
                    "stress scenario impact_gamma_multipliers must be finite and non-negative",
                ));
            }
        }

        let count_defaults = |regimes: &[NodeRegime]| {
            regimes
                .iter()
                .filter(|&&r| r == NodeRegime::Defaulting)
                .count()
        };

        let results: Vec<Result<SystemicStressScenarioOutcome, SystemicClearingError>> = scenarios
            .par_iter()
            .enumerate()
            .map(|(scenario_index, sc)| {
                let mut shocked = base.clone();
                for (buf, &d) in shocked.liquid_buffers.iter_mut().zip(&sc.buffer_shocks) {
                    let shifted = *buf + d;
                    if !shifted.is_finite() {
                        return Err(invalid("non-finite shocked liquid buffer"));
                    }
                    *buf = if clamp_buffers_nonnegative {
                        shifted.max(0.0)
                    } else {
                        shifted
                    };
                }
                for (p, &mult) in shocked
                    .initial_prices
                    .iter_mut()
                    .zip(&sc.initial_price_multipliers)
                {
                    *p *= mult;
                }
                for (g, &mult) in shocked
                    .impact_gamma
                    .iter_mut()
                    .zip(&sc.impact_gamma_multipliers)
                {
                    *g *= mult;
                }
                if !sc.ccp_loss_shocks.is_empty()
                    && let Some(ccp) = shocked.ccp_waterfall.as_mut()
                {
                    for (loss, &d) in ccp.member_default_loss.iter_mut().zip(&sc.ccp_loss_shocks) {
                        *loss += d;
                    }
                }
                let report = try_solve_systemic_clearing_firesale(&shocked, config)?;
                let greatest_default_count = count_defaults(&report.greatest.regimes);
                let least_default_count = count_defaults(&report.least.regimes);
                Ok(SystemicStressScenarioOutcome {
                    scenario_index,
                    report,
                    greatest_default_count,
                    least_default_count,
                })
            })
            .collect();
        let outcomes: Vec<SystemicStressScenarioOutcome> =
            results.into_iter().collect::<Result<Vec<_>, _>>()?;

        let mut worst_systemic_loss = f64::NEG_INFINITY;
        let mut worst_scenario_index = 0usize;
        let mut loss_sum = 0.0;
        let mut multiplicity_scenario_count = 0usize;
        let mut max_multiplicity_gap = 0.0_f64;
        let mut max_default_count = 0usize;

        for out in &outcomes {
            let l = out.report.greatest.total_systemic_loss;
            loss_sum += l;
            if l > worst_systemic_loss {
                worst_systemic_loss = l;
                worst_scenario_index = out.scenario_index;
            }
            if out.report.has_multiple_equilibria {
                multiplicity_scenario_count += 1;
            }
            max_multiplicity_gap = max_multiplicity_gap.max(out.report.multiplicity_gap_l1.abs());
            max_default_count = max_default_count.max(out.greatest_default_count);
        }

        Ok(SystemicStressSweepReport {
            mean_systemic_loss: loss_sum / outcomes.len() as f64,
            outcomes,
            worst_systemic_loss,
            worst_scenario_index,
            multiplicity_scenario_count,
            max_multiplicity_gap,
            max_default_count,
        })
    })
}
