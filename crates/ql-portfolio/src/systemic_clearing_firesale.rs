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

use ql_ad::{Dual2, Real, ScaledJetCoeff, TapeScope};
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

struct PrimalNetwork {
    n: usize,
    m: usize,
    e: Vec<f64>,
    x: Vec<Vec<f64>>,
    s0: Vec<f64>,
    l: Vec<Vec<f64>>,
    external: Vec<f64>,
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
    ccp: Option<CcpWaterfallSpec<f64>>,
    fixed_price_en: bool,
    thin_external: bool,
}

// Revisit a net amount when a gross sum's rounding error could exceed
// 1e-12 of it. Count the two external legs as well as interbank loans.
fn cancellation_scale(n: usize) -> f64 {
    (n + 2) as f64 * (f64::EPSILON / 1e-12)
}

fn sensitive_debt(external: f64, nominal: f64, n: usize) -> bool {
    // Relative error can be amplified twice by second-order solves.
    nominal > 0. && external <= nominal * cancellation_scale(n).sqrt()
}

impl PrimalNetwork {
    // A column of diag(effective debt) − diag(alpha) L_DDᵀ sums to
    // outside claims plus the receiving banks' bankruptcy losses.
    fn column_outflow(&self, i: usize, active: &[bool], charge: f64) -> f64 {
        let mut out = self.external[i] + (charge - self.e[i]).max(0.);
        for (j, &loan) in self.l[i].iter().enumerate() {
            out += if active[j] {
                (1. - self.alpha[j]) * loan
            } else {
                loan
            };
        }
        out
    }

    fn ccp_charges(&self, in_default: &[bool]) -> Vec<f64> {
        match &self.ccp {
            Some(ccp) => {
                let Ok(out) = ccp.outcome(in_default, |_, _, _, _| {
                    Ok::<(), std::convert::Infallible>(())
                });
                out.member_ccp_charges
            }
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

// A rounded recovery can lose material cash when a creditor nets a large
// claim against its own loans. Keep a correction only for these transfers.
// Sensitivities of the full payment are carried by the active ratio.
#[derive(Clone, Copy)]
struct Recovery<T> {
    ratio: T,
    low: ScaledJetCoeff,
}

impl<T: Real> Recovery<T> {
    fn new(ratio: T) -> Self {
        Self {
            ratio,
            low: ScaledJetCoeff::ZERO,
        }
    }

    fn pay(self, nominal: T) -> T {
        if self.low.is_zero() {
            return self.ratio * nominal;
        }
        T::sum_products(&[
            (ScaledJetCoeff::from_f64(1.), [self.ratio, nominal]),
            (self.low, [T::one(), nominal]),
        ])
    }
}

// Settle the two directions of each loan in one contraction. Rounding gross
// receipts and payables separately can erase the entire external cash flow.
fn clearing_surplus<T: Real>(
    i: usize,
    loans: &[Vec<T>],
    ratios: &[Recovery<T>],
    (paid, external, recovery): (Recovery<T>, T, T),
    resources: [T; 2],
    holdings: &[T],
    prices: &[T],
) -> T {
    let one = T::one();
    let plus = ScaledJetCoeff::from_f64(1.);
    let minus = ScaledJetCoeff::from_f64(-1.);
    let mut terms = Vec::with_capacity(2 * loans.len() + holdings.len() + 3);
    for amount in resources {
        terms.push((plus, [amount, one, one]));
    }
    for (&x, &s) in holdings.iter().zip(prices) {
        terms.push((plus, [x, s, one]));
    }
    terms.push((minus, [external, paid.ratio, one]));
    if !paid.low.is_zero() {
        terms.push((-paid.low, [external, one, one]));
    }
    for (j, row) in loans.iter().enumerate() {
        if !is_identically_zero_real(row[i]) {
            terms.push((plus, [row[i], ratios[j].ratio, recovery]));
            if !ratios[j].low.is_zero() {
                terms.push((ratios[j].low, [row[i], one, recovery]));
            }
        }
        if !is_identically_zero_real(loans[i][j]) {
            terms.push((minus, [loans[i][j], paid.ratio, one]));
            if !paid.low.is_zero() {
                terms.push((-paid.low, [loans[i][j], one, one]));
            }
        }
    }
    T::sum_products(&terms)
}

#[derive(Clone, Copy)]
struct Funding<T> {
    shortfall: T,
    equity: T,
}

impl<T: Real> Funding<T> {
    fn leverage_sale(self, cap: T, omega: T, interbank: T) -> T {
        // V - cap E = shortfall - (cap - 1) E, including cap = 1.
        let plus = ScaledJetCoeff::from_f64(1.);
        T::sum_products(&[
            (plus, [self.shortfall, T::one()]),
            (plus, [omega, interbank]),
            (-plus, [cap - T::one(), self.equity]),
        ])
    }
}

// Use the same signed funding calculation for regime selection, Newton
// residuals, implicit differentiation and reported equity. Only revisit
// individual legs when the aggregate cash or marked value nearly nets out.
fn funding<T: Real>(
    i: usize,
    loans: &[Vec<T>],
    ratios: &[Recovery<T>],
    [cash, external, charge]: [T; 3],
    [nominal, inflow, value]: [T; 3],
    holdings: &[T],
    prices: &[T],
) -> Funding<T> {
    let payment = (Recovery::new(T::one()), external, T::one());
    let resources = [cash, -charge];
    let due = nominal + charge;
    let mut shortfall = due - (cash + inflow);
    let relative = cancellation_scale(loans.len());
    if due.val() > 0. && shortfall.val().abs() <= relative * due.val() {
        shortfall = -clearing_surplus(i, loans, ratios, payment, resources, &[], &[]);
    }
    let mut equity = value - shortfall;
    let relative = relative + holdings.len() as f64 * (f64::EPSILON / 1e-12);
    if value.val() > 0. && equity.val().abs() <= relative * value.val() {
        equity = clearing_surplus(i, loans, ratios, payment, resources, holdings, prices);
    }
    Funding { shortfall, equity }
}

impl PrimalNetwork {
    fn funding(
        &self,
        i: usize,
        xi: &[Recovery<f64>],
        s: &[f64],
        ib: f64,
        value: f64,
        charge: f64,
    ) -> Funding<f64> {
        funding(
            i,
            &self.l,
            xi,
            [self.e[i], self.external[i], charge],
            [self.bar_p[i], ib, value],
            &self.x[i],
            s,
        )
    }
}

impl<T: Real> SystemicClearingSpec<T> {
    fn funding(
        &self,
        i: usize,
        xi: &[Recovery<T>],
        s: &[T],
        ib: T,
        value: T,
        split: &SplitCcpObligations<T>,
    ) -> Funding<T> {
        funding(
            i,
            &self.interbank_liabilities,
            xi,
            [
                self.liquid_buffers[i],
                self.external_liabilities[i],
                split.tau[i],
            ],
            [split.bar_p[i], ib, value],
            self.illiquid_holdings.get(i).map_or(&[], Vec::as_slice),
            s,
        )
    }
}

#[inline]
fn liq_weight_real<T: Real>(spec: &SystemicClearingSpec<T>, i: usize, a: usize) -> T {
    if spec.liquidation_weights.is_empty() {
        T::one()
    } else {
        spec.liquidation_weights[i][a]
    }
}

fn compute_interbank_inflows_real<T: Real>(
    spec: &SystemicClearingSpec<T>,
    xi: &[Recovery<T>],
) -> Vec<T> {
    let n = xi.len();
    let mut ib = vec![T::zero(); n];
    for k in 0..n {
        for i in 0..n {
            ib[i] += xi[k].pay(spec.interbank_liabilities[k][i]);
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
        if !row_sum.is_finite() {
            return Err(SystemicClearingError::NonFiniteOutput {
                stage: "nominal liabilities",
            });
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
        let vmgh_eligible_gains = if cs.vmgh_eligible_gains.is_empty() {
            Vec::new()
        } else {
            cchk(&cs.vmgh_eligible_gains, "CCP vmgh_eligible_gains invalid")?
        };
        let assessment_caps = if cs.assessment_caps.is_empty() {
            Vec::new()
        } else {
            cchk(&cs.assessment_caps, "CCP assessment_caps invalid")?
        };
        Some(CcpWaterfallSpec {
            member_default_loss,
            initial_margin,
            default_fund,
            vmgh_eligible_gains,
            vmgh_haircut_cap: vmgh_cap,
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

    let fixed_price_en = ccp.as_ref().is_none_or(|ccp| {
        ccp.member_default_loss
            .iter()
            .zip(&ccp.initial_margin)
            .all(|(loss, margin)| loss <= margin)
    }) && alpha.iter().all(|&a| a == 1.)
        && (0..n).all(|i| {
            (0..m)
                .all(|a| x[i][a] == 0. || (beta[i] == 1. && (gamma[a] == 0. || w_liq[i][a] == 0.)))
        });
    Ok((
        PrimalNetwork {
            fixed_price_en,
            thin_external: (0..n).any(|i| sensitive_debt(l_ext[i], bar_p[i], n)),
            n,
            m,
            e,
            x,
            s0,
            l,
            external: l_ext,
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
        Self::factor_impl(matrix, d, None, None)
    }

    fn clearing_block(
        matrix: &[f64],
        d: usize,
        net: &PrimalNetwork,
        nodes: &[usize],
        charges: &[f64],
    ) -> Result<Self, SystemicClearingError> {
        if nodes.is_empty() || !(net.fixed_price_en || net.thin_external) {
            return Self::factor(matrix, d);
        }
        // The Jacobian divides each clearing row by its effective debt.
        // Weighting by debt restores the original column balance.
        let mut active = vec![false; net.n];
        for &i in nodes {
            active[i] = true;
        }
        let mut obligations = Vec::with_capacity(nodes.len());
        let mut outside = Vec::with_capacity(nodes.len());
        for &i in nodes {
            let unpaid_call = (charges[i] - net.e[i]).max(0.);
            obligations.push(net.bar_p[i] + unpaid_call);
            outside.push(net.column_outflow(i, &active, charges[i]));
        }
        Self::factor_impl(matrix, d, Some((&obligations, outside)), None)
    }

    fn factor_impl(
        matrix: &[f64],
        d: usize,
        mut balance: Option<(&[f64], Vec<f64>)>,
        mut sinks: Option<&mut Vec<usize>>,
    ) -> Result<Self, SystemicClearingError> {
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
        let block = balance.as_ref().map_or(0, |(v, _)| v.len());
        let mut lu = matrix.to_vec();
        let mut piv: Vec<usize> = (0..d).collect();

        for k in 0..d {
            // Only the remaining price and liquidation equations set the
            // pivot scale after eliminating the large interbank loans.
            if k == block && block > 0 {
                max_abs = lu[block * d..]
                    .chunks_exact(d)
                    .flat_map(|row| &row[block..])
                    .fold(0.0_f64, |m, v| m.max(v.abs()));
            }
            let mut best_row = k;
            let best_val = if k < block
                && let Some((v, w)) = &balance
            {
                // Transposed GTH elimination, Nguyen & Poloni, Algorithm 1.
                // Off-diagonal entries are nonpositive throughout elimination.
                let mut pivot = w[k];
                for r in k + 1..block {
                    pivot -= v[r] * lu[r * d + k];
                }
                if pivot == 0.
                    && let Some(sinks) = sinks.as_mut()
                {
                    // A closed class has no remaining outflow. Set an
                    // auxiliary diagonal for the lower primal solve only.
                    sinks.push(k);
                    pivot = v[k];
                }
                lu[k * d + k] = pivot / v[k];
                lu[k * d + k]
            } else {
                let mut largest = lu[k * d + k].abs();
                for r in (k + 1)..d {
                    let v = lu[r * d + k].abs();
                    if v > largest {
                        largest = v;
                        best_row = r;
                    }
                }
                largest
            };
            let piv_floor = if k < block {
                0.
            } else {
                1e-13 * max_abs.max(1.0)
            };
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
            let diag = lu[k * d + k];
            let inverse = 1. / diag;
            if k < block
                && let Some((_, w)) = &mut balance
                && w[k] != 0.
            {
                let residual = w[k] * inverse;
                for c in k + 1..block {
                    let loan = lu[k * d + c];
                    w[c] -= if residual.is_normal() {
                        residual * loan
                    } else {
                        (ScaledJetCoeff::from_f64(w[k]) * loan / diag).to_f64()
                    };
                }
            }
            for r in (k + 1)..d {
                let factor = if inverse.is_normal() {
                    lu[r * d + k] * inverse
                } else {
                    lu[r * d + k] / diag
                };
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
        let scale = a.abs().max(b.abs());
        self.record(
            kind,
            index,
            if scale == 0. {
                0.
            } else {
                (a - b).abs() / scale
            },
        )
    }
}

#[derive(Clone, Copy)]
enum Allocation<T> {
    Rate(T),
    Scaled { paid: T, pool: T, scale: f64 },
}

impl<T: Real> Allocation<T> {
    fn new(paid: T, pool: T, scale: f64) -> Self {
        if scale == 1.
            && [paid, pool]
                .iter()
                .all(|v| (1e-60..=1e60).contains(&v.val()))
        {
            Self::Rate(paid / pool)
        } else {
            Self::Scaled { paid, pool, scale }
        }
    }

    fn share(self, member: T) -> T {
        if is_identically_zero_real(member) {
            return T::zero();
        }
        match self {
            Self::Rate(rate) if is_identically_zero_real(rate) => T::zero(),
            Self::Rate(rate) => rate * member,
            Self::Scaled { paid, pool, scale } => ql_math::scaled_math::scaled_mul_ratio(
                member,
                paid,
                pool,
                ScaledJetCoeff::from_f64(scale),
            ),
        }
    }
}

struct TranchePool<T> {
    amount: T,
    scale: f64,
    active: bool,
    kind: &'static str,
}

impl<T: Real> TranchePool<T> {
    fn new(kind: &'static str) -> Self {
        Self {
            amount: T::zero(),
            scale: 1.,
            active: false,
            kind,
        }
    }

    fn add(&mut self, value: T) {
        if is_identically_zero_real(value) {
            return;
        }
        self.active = true;
        // A pool of finite caps can exceed f64::MAX. Keep the same units
        // through comparison and pro-rata allocation, including AD lanes.
        if self.scale == 1. && value.val() >= f64::MAX - self.amount.val() {
            self.scale = 0.5 / MAX_SYSTEMIC_INSTITUTIONS as f64;
            self.amount = self.amount * self.scale;
        }
        self.amount += if self.scale == 1. {
            value
        } else {
            value * self.scale
        };
    }

    fn absorb<E>(
        &self,
        residual: &mut Option<T>,
        check: &mut impl FnMut(&'static str, usize, f64, f64) -> Result<(), E>,
    ) -> Result<(T, Allocation<T>), E> {
        let Some(rem) = residual.filter(|_| self.active) else {
            return Ok((T::zero(), Allocation::Rate(T::zero())));
        };
        let scaled_rem = rem.val() * self.scale;
        check(self.kind, 0, scaled_rem, self.amount.val())?;
        if scaled_rem < self.amount.val() {
            *residual = None;
            Ok((rem, Allocation::new(rem, self.amount, self.scale)))
        } else {
            let used = if self.scale == 1. {
                self.amount
            } else {
                self.amount / self.scale
            };
            *residual = Some(rem - used);
            Ok((used, Allocation::Rate(T::one())))
        }
    }
}

impl<T: Real> CcpWaterfallSpec<T> {
    fn vmgh_cap(&self, i: usize) -> T {
        self.vmgh_eligible_gains
            .get(i)
            .map_or_else(T::zero, |&gain| self.vmgh_haircut_cap * gain)
    }

    fn assessment_cap(&self, i: usize) -> T {
        self.assessment_caps.get(i).copied().unwrap_or_else(T::zero)
    }

    fn waterfall<E>(
        &self,
        in_default: &[bool],
        check: &mut impl FnMut(&'static str, usize, f64, f64) -> Result<(), E>,
    ) -> Result<(CcpWaterfallOutcome<T>, [Allocation<T>; 3]), E> {
        let mut out = CcpWaterfallOutcome {
            total_defaulter_loss: T::zero(),
            defaulter_im_used: T::zero(),
            vmgh_used: T::zero(),
            defaulter_df_used: T::zero(),
            ccp_sitg_used: T::zero(),
            surviving_df_mutualized: T::zero(),
            assessment_calls_used: T::zero(),
            uncovered_ccp_loss: T::zero(),
            member_ccp_charges: Vec::new(),
        };
        let mut vmgh = TranchePool::new("ccp_vmgh_pool");
        let mut df = TranchePool::new("ccp_surviving_df");
        let mut assessment = TranchePool::new("ccp_assessment_cap");
        let mut sitg = TranchePool::new("ccp_sitg");
        sitg.add(self.skin_in_the_game);
        let mut after_im = Vec::with_capacity(in_default.len());
        let mut total = T::zero();
        for (i, &default) in in_default.iter().enumerate() {
            if default {
                let (loss, im) = (self.member_default_loss[i], self.initial_margin[i]);
                out.total_defaulter_loss += loss;
                if !is_identically_zero_real(loss) || !is_identically_zero_real(im) {
                    check("ccp_defaulter_im", i, loss.val(), im.val())?;
                }
                if loss.val() > im.val() {
                    out.defaulter_im_used += im;
                    let unpaid = loss - im;
                    after_im.push((i, unpaid));
                    total += unpaid;
                } else {
                    out.defaulter_im_used += loss;
                }
            } else {
                vmgh.add(self.vmgh_cap(i));
                df.add(self.default_fund[i]);
                assessment.add(self.assessment_cap(i));
            }
        }

        // None means no live residual. A zero left by an exact tie is
        // still live for subsequent boundary diagnostics.
        let mut residual = (!after_im.is_empty()).then_some(total);
        let mut rates = [Allocation::Rate(T::zero()); 3];
        for stage in self.vmgh_placement.stage_order() {
            match stage {
                WaterfallStage::Vmgh => {
                    (out.vmgh_used, rates[0]) = vmgh.absorb(&mut residual, check)?;
                }
                WaterfallStage::DefaulterDfAndSitg => {
                    let Some(rem) = residual.take() else { continue };
                    let scale =
                        if self.vmgh_placement == VmghPlacement::AfterDefaulterIm && vmgh.active {
                            Allocation::new(rem, total, 1.)
                        } else {
                            Allocation::Rate(T::one())
                        };
                    for &(i, unpaid) in &after_im {
                        let loss = scale.share(unpaid);
                        let fund = self.default_fund[i];
                        if !is_identically_zero_real(fund) {
                            check("ccp_defaulter_df", i, loss.val(), fund.val())?;
                        }
                        if loss.val() > fund.val() {
                            out.defaulter_df_used += fund;
                            *residual.get_or_insert_with(T::zero) += loss - fund;
                        } else {
                            out.defaulter_df_used += loss;
                        }
                    }
                    out.ccp_sitg_used = sitg.absorb(&mut residual, check)?.0;
                }
                WaterfallStage::Mutualization => {
                    (out.surviving_df_mutualized, rates[1]) = df.absorb(&mut residual, check)?;
                    (out.assessment_calls_used, rates[2]) =
                        assessment.absorb(&mut residual, check)?;
                }
            }
        }
        out.uncovered_ccp_loss = residual.unwrap_or_else(T::zero);
        Ok((out, rates))
    }

    /// Monotone per-member charge τ_j = charge_j(D \ {j}).
    fn outcome<E>(
        &self,
        in_default: &[bool],
        mut check: impl FnMut(&'static str, usize, f64, f64) -> Result<(), E>,
    ) -> Result<CcpWaterfallOutcome<T>, E> {
        let (mut out, base) = self.waterfall(in_default, &mut check)?;
        let mut excluded = in_default.to_vec();
        out.member_ccp_charges.reserve(in_default.len());
        for (j, &default) in in_default.iter().enumerate() {
            let [vmgh, df, assessment] = if default {
                excluded[j] = false;
                let (_, rates) = self.waterfall(&excluded, &mut check)?;
                excluded[j] = true;
                rates
            } else {
                base
            };
            out.member_ccp_charges.push(
                vmgh.share(self.vmgh_cap(j))
                    + df.share(self.default_fund[j])
                    + assessment.share(self.assessment_cap(j)),
            );
        }
        Ok(out)
    }
}

// ============================================================================
// Primal Tarski Lattice Map, Safe FDA Linear Clearing, & Active-Regime Newton
// ============================================================================

#[derive(Clone)]
struct PrimalEquilibriumState {
    in_default: Vec<bool>,
    xi: Vec<Recovery<f64>>,
    theta: Vec<f64>,
    s: Vec<f64>,
    regimes: Vec<NodeRegime>,
    asset_unclipped: Vec<bool>,
    ccp_charges: Vec<f64>,
    fixed_point_residual: f64,
    iterations: usize,
    newton_polish_steps: usize,
}

// With fixed prices and no bankruptcy costs, all clearing payments agree
// downstream of a positive endowment (Eisenberg–Noe, Theorems 1 and 2).
// The remaining nodes receive nothing from outside their set. Their least
// payment is zero even when they can sustain circular payments at the top.
fn least_fixed_price_en(
    net: &PrimalNetwork,
    mut state: PrimalEquilibriumState,
) -> PrimalEquilibriumState {
    let mut funded: Vec<bool> = (0..net.n)
        .map(|i| net.e[i] > 0. || net.x[i].iter().any(|&x| x > 0.))
        .collect();
    let mut pending: Vec<_> = (0..net.n).filter(|&i| funded[i]).collect();
    while let Some(i) = pending.pop() {
        for (j, &debt) in net.l[i].iter().enumerate() {
            if debt > 0. && !funded[j] {
                funded[j] = true;
                pending.push(j);
            }
        }
    }
    for (i, &positive) in funded.iter().enumerate() {
        if !positive && net.bar_p[i] > 0. {
            state.in_default[i] = true;
            state.xi[i] = Recovery::new(0.);
            state.theta[i] = 1.;
            state.regimes[i] = NodeRegime::Defaulting;
        }
    }
    state
}

#[inline]
fn price_from_volume_f64(net: &PrimalNetwork, m_idx: usize, q_m: f64) -> f64 {
    let g = net.gamma[m_idx];
    match net.impact_model {
        PriceImpactModel::Exponential => net.s0[m_idx] * (-g * q_m).exp(),
        PriceImpactModel::ClippedLinear => net.s0[m_idx] * (1.0 - g * q_m).max(net.floor_frac),
    }
}

fn compute_interbank_inflows_f64(net: &PrimalNetwork, xi: &[Recovery<f64>]) -> Vec<f64> {
    let mut ib = vec![0.0; net.n];
    for (k, &xik) in xi.iter().enumerate() {
        if !xik.low.is_zero() {
            for (i, ib_i) in ib.iter_mut().enumerate() {
                *ib_i += xik.pay(net.l[k][i]);
            }
        } else if xik.ratio != 0.0 {
            for (i, ib_i) in ib.iter_mut().enumerate() {
                *ib_i += net.l[k][i] * xik.ratio;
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
    funds: Funding<f64>,
) -> (f64, Option<f64>) {
    let leverage = net.leverage_caps[i].map(|lam| funds.leverage_sale(lam, net.omega_ib, ib_i));
    (funds.shortfall, leverage)
}

fn compute_liquidation_raw_f64(
    net: &PrimalNetwork,
    i: usize,
    ib_i: f64,
    v_liq_i: f64,
    funds: Funding<f64>,
) -> (f64, LiquidationDriver, f64, Option<f64>) {
    if v_liq_i <= 0.0 && net.v_liq_s0[i] <= 0.0 {
        return (0.0, LiquidationDriver::CashShortfall, 0.0, None);
    }
    let (num_cash, num_lev_opt) = liquidation_numerators_f64(net, i, ib_i, funds);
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

struct ClearingStep {
    in_default: Vec<bool>,
    xi: Vec<Recovery<f64>>,
    theta: Vec<f64>,
    s: Vec<f64>,
    residual: f64,
}

/// Evaluate one Gauss--Seidel order-preserving Tarski lattice step and return the
/// updated state together with the infinity-norm fixed-point residual.
fn tarski_step_f64(
    net: &PrimalNetwork,
    ccp_charges: &[f64],
    xi: &[Recovery<f64>],
    theta: &[f64],
    s: &[f64],
) -> ClearingStep {
    let n = net.n;
    let m = net.m;
    let ib = compute_interbank_inflows_f64(net, xi);
    let (v_tot, v_liq) = compute_portfolio_values_f64(net, s);

    let mut next_def = vec![false; n];
    let mut next_xi = vec![Recovery::new(1.0); n];
    let mut next_theta = vec![0.0; n];

    for i in 0..n {
        let tau_i = ccp_charges[i];
        let (e_eff, bar_p_eff) = split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], tau_i);
        let funds = net.funding(i, xi, s, ib[i], v_tot[i], tau_i);
        if bar_p_eff <= 0.0 || funds.equity >= 0.0 {
            if v_liq[i] > 0.0 || net.v_liq_s0[i] > 0.0 {
                let (th_raw, _, _, _) = compute_liquidation_raw_f64(net, i, ib[i], v_liq[i], funds);
                next_theta[i] = th_raw.clamp(0.0, 1.0);
            }
        } else {
            next_def[i] = true;
            next_theta[i] = 1.0;
            let inflow = e_eff + ib[i];
            let recovered =
                ((net.alpha[i] * inflow + net.beta[i] * v_tot[i]) / bar_p_eff).clamp(0.0, 1.0);
            next_xi[i] = Recovery::new(recovered);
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
            .max((next_xi[i].ratio - xi[i].ratio).abs())
            .max((next_theta[i] - theta[i]).abs());
    }
    for a in 0..m {
        max_res = max_res.max((next_s[a] - s[a]).abs() / net.s0[a]);
    }
    ClearingStep {
        in_default: next_def,
        xi: next_xi,
        theta: next_theta,
        s: next_s,
        residual: max_res,
    }
}

/// Safe monotone linear FDA acceleration on the current defaulting block.
fn safe_fda_linear_accelerate(
    net: &PrimalNetwork,
    branch: ClearingEquilibriumBranch,
    in_default: &[bool],
    ccp_charges: &[f64],
    xi: &mut [Recovery<f64>],
    s: &[f64],
) -> f64 {
    let n = net.n;
    let (v_tot, _) = compute_portfolio_values_f64(net, s);

    let active_nodes: Vec<_> = (0..n)
        .filter(|&i| {
            in_default[i]
                && split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], ccp_charges[i]).1 > 0.
        })
        .collect();
    let d = active_nodes.len();
    if d == 0 {
        return 0.;
    }
    let mut in_active = vec![false; n];
    for &idx in &active_nodes {
        in_active[idx] = true;
    }

    let mut mat = vec![0.; d * d];
    let mut rhs = Vec::with_capacity(d);
    let mut weights = Vec::with_capacity(d);
    let mut outflows = Vec::with_capacity(d);
    for (row, &i) in active_nodes.iter().enumerate() {
        let (cash, debt) = split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], ccp_charges[i]);
        let ext_ib: f64 = xi
            .iter()
            .enumerate()
            .filter(|&(k, _)| !in_active[k])
            .map(|(k, &xik)| xik.pay(net.l[k][i]))
            .sum();
        let source = net.alpha[i] * (cash + ext_ib) + net.beta[i] * v_tot[i];
        let out = net.column_outflow(i, &in_active, ccp_charges[i]);
        // Keep a row in cash when normalizing by gross debt would
        // underflow a positive claim or endowment.
        let weight = if [source, out]
            .iter()
            .any(|&v| v > 0. && v < debt * f64::MIN_POSITIVE)
        {
            1.
        } else {
            debt
        };
        rhs.push(source / weight);
        weights.push(weight);
        outflows.push(out);
        let row = &mut mat[row * d..(row + 1) * d];
        if net.alpha[i] == 1. {
            for (entry, &k) in row.iter_mut().zip(&active_nodes) {
                *entry = -net.l[k][i] / weight;
            }
        } else {
            let scale = ScaledJetCoeff::from_f64(net.alpha[i]) / weight;
            for (entry, &k) in row.iter_mut().zip(&active_nodes) {
                *entry = -(scale * net.l[k][i]).to_f64();
            }
        }
    }

    let upwards = branch == ClearingEquilibriumBranch::Least;
    let mut sinks = Vec::new();
    let Ok(lu) = LuFactorF64::factor_impl(
        &mat,
        d,
        Some((&weights, outflows)),
        upwards.then_some(&mut sinks),
    ) else {
        return 0.;
    };
    let mut sol = lu.solve_f64(&rhs);
    if sinks.iter().any(|&i| sol[i] > 0.) {
        // A funded closed class cannot clear entirely in default. Advance
        // towards one full payment. Empty classes stay at their lower zero.
        for i in sinks {
            if sol[i] > 0. {
                rhs[i] += 1.;
            }
        }
        sol = lu.solve_f64(&rhs);
    }
    let mut fraction = 1_f64;
    for (&i, &v) in active_nodes.iter().zip(&sol) {
        if !v.is_finite() || v < 0. {
            return 0.;
        }
        // On the lower branch, stop at the first contact with full payment.
        // The entire segment up to contact is a subsolution of the capped
        // linear map. A solvency switch can only increase payments further.
        if upwards && v > 1. {
            fraction = fraction.min((1. - xi[i].ratio) / (v - xi[i].ratio));
        }
    }
    let mut max_change = 0_f64;
    for (&i, &v) in active_nodes.iter().zip(&sol) {
        // A rounded lattice update can lie one or two ulps past the
        // linear solution. Keep the same solved payment on both branches,
        // even if another, disconnected class has distinct clearings.
        let next = if fraction == 1. && (v - xi[i].ratio).abs() <= (n + 2) as f64 * f64::EPSILON * v
        {
            v.min(1.)
        } else if upwards {
            let v = if fraction == 1. {
                v
            } else {
                (v - xi[i].ratio).mul_add(fraction, xi[i].ratio)
            };
            xi[i].ratio.max(v.min(1.))
        } else {
            xi[i].ratio.min(v)
        };
        max_change = max_change.max((next - xi[i].ratio).abs());
        xi[i] = Recovery::new(next);
    }
    // A block with a large payment to a closely netted creditor needs the
    // unrounded low parts as well as the displayed recovery fractions.
    if net.thin_external
        && fraction == 1.
        && active_nodes.iter().any(|&i| {
            net.l[i].iter().enumerate().any(|(j, &l)| {
                !in_active[j]
                    && l * cancellation_scale(n + 1)
                        > net.e[j] + net.external[j] + v_tot[j] + ccp_charges[j]
            })
        })
    {
        for _ in 0..2 {
            for (row, &i) in active_nodes.iter().enumerate() {
                let (cash, _) =
                    split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], ccp_charges[i]);
                let external = net.external[i] + (ccp_charges[i] - net.e[i]).max(0.);
                rhs[row] = clearing_surplus(
                    i,
                    &net.l,
                    xi,
                    (xi[i], external, net.alpha[i]),
                    [net.alpha[i] * cash, net.beta[i] * v_tot[i]],
                    &[],
                    &[],
                ) / weights[row];
            }
            let corrections = lu.solve_f64(&rhs);
            if corrections
                .iter()
                .any(|v| !v.is_finite() || v.abs() > 1e-12)
            {
                break;
            }
            for (&i, &delta) in active_nodes.iter().zip(&corrections) {
                xi[i].low = xi[i].low + ScaledJetCoeff::from_f64(delta);
            }
        }
    }
    max_change
}

fn classify_active_regime_f64(
    net: &PrimalNetwork,
    in_default: &[bool],
    xi: &[Recovery<f64>],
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
            let funds = net.funding(i, xi, s, ib[i], v_tot[i], ccp_charges[i]);
            let (th_raw, driver, _, _) =
                compute_liquidation_raw_f64(net, i, ib[i], v_liq[i], funds);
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
    xi_low: Vec<ScaledJetCoeff>,
    d: usize,
}

impl ActiveIndexMap {
    fn from_regimes(
        regimes: &[NodeRegime],
        asset_unclipped: &[bool],
        xi: &[Recovery<f64>],
    ) -> Self {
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
            xi_low: def_nodes.iter().map(|&i| xi[i].low).collect(),
            def_nodes,
            liq_nodes,
            act_assets,
            d,
        }
    }

    fn pack_f64(&self, xi: &[Recovery<f64>], theta: &[f64], s: &[f64], s0: &[f64]) -> Vec<f64> {
        let mut u = Vec::with_capacity(self.d);
        u.extend(self.def_nodes.iter().map(|&i| xi[i].ratio));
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
    ) -> (Vec<Recovery<T>>, Vec<T>, Vec<T>, Vec<T>) {
        let n = regimes.len();
        let m = s0.len();
        let n_def = self.def_nodes.len();
        let n_liq = self.liq_nodes.len();

        let mut xi = vec![Recovery::new(T::one()); n];
        for (pos, &i) in self.def_nodes.iter().enumerate() {
            xi[i] = Recovery {
                ratio: u[pos],
                low: self.xi_low[pos],
            };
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
        res[row] = if !xi[i].low.is_zero() {
            let outside = net.external[i] + (tau_i - net.e[i]).max(0.);
            -clearing_surplus(
                i,
                &net.l,
                &xi,
                (xi[i], outside, net.alpha[i]),
                [net.alpha[i] * e_eff, net.beta[i] * v_tot[i]],
                &[],
                &[],
            ) / bar_p_eff
        } else {
            xi[i].ratio - (net.alpha[i] * (e_eff + ib[i]) + net.beta[i] * v_tot[i]) / bar_p_eff
        };
        let scale = ScaledJetCoeff::from_f64(net.alpha[i]) / bar_p_eff;
        for (col, &k) in idx.def_nodes.iter().enumerate() {
            jac[row * d + col] =
                if row == col { 1.0 } else { 0.0 } - (scale * net.l[k][i]).to_f64();
        }
        for (col_a, &a) in idx.act_assets.iter().enumerate() {
            jac[row * d + n_def + n_liq + col_a] =
                -(ScaledJetCoeff::from_f64(net.beta[i]) * net.x[i][a] * net.s0[a] / bar_p_eff)
                    .to_f64();
        }
    }

    // Block 2: Interior partial-liquidation solvent nodes theta_i
    for (row_l, &(i, driver)) in idx.liq_nodes.iter().enumerate() {
        let row = n_def + row_l;
        let v_li = v_liq[i];
        if v_li <= 0. {
            return Err(SystemicClearingError::SingularJacobian { min_pivot: v_li });
        }
        let tau_i = ccp_charges[i];
        let funds = net.funding(i, &xi, &s, ib[i], v_tot[i], tau_i);
        let (cash, leverage) = liquidation_numerators_f64(net, i, ib[i], funds);
        let th_target = match driver {
            LiquidationDriver::CashShortfall => cash,
            LiquidationDriver::LeverageCap => leverage.ok_or(invalid(
                "missing leverage cap for leverage liquidation node",
            ))?,
        } / v_li;
        res[row] = theta[i] - th_target;
        jac[row * d + row] = 1.0;

        let xi_factor = ScaledJetCoeff::from_f64(match driver {
            LiquidationDriver::CashShortfall => 1.0,
            LiquidationDriver::LeverageCap => net.leverage_caps[i].unwrap_or(1.0) - net.omega_ib,
        }) / v_li;
        for (col, &k) in idx.def_nodes.iter().enumerate() {
            jac[row * d + col] = (xi_factor * net.l[k][i]).to_f64();
        }
        for (col_a, &a) in idx.act_assets.iter().enumerate() {
            let coeff = match driver {
                LiquidationDriver::CashShortfall => th_target * net.w_liq[i][a],
                LiquidationDriver::LeverageCap => {
                    (net.leverage_caps[i].unwrap_or(1.0) - 1.0) + net.w_liq[i][a] * th_target
                }
            };
            jac[row * d + n_def + n_liq + col_a] =
                (ScaledJetCoeff::from_f64(net.x[i][a]) * net.s0[a] * coeff / v_li).to_f64();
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

/// Safeguarded damped active-regime Newton polish with M-matrix local stability
/// and monotone Tarski ordering certification.
fn try_active_regime_newton_polish(
    net: &PrimalNetwork,
    branch: ClearingEquilibriumBranch,
    current: &ClearingStep,
    ccp_charges: &[f64],
    config: &SystemicClearingConfig,
) -> Option<(ClearingStep, usize)> {
    let ClearingStep {
        in_default,
        xi: xi_cur,
        theta: theta_cur,
        s: s_cur,
        ..
    } = current;
    if config.max_newton_steps == 0 {
        return None;
    }
    let (regimes, asset_unclipped) =
        classify_active_regime_f64(net, in_default, xi_cur, s_cur, ccp_charges);
    let mut idx = ActiveIndexMap::from_regimes(&regimes, &asset_unclipped, xi_cur);
    let compensated = idx.xi_low.iter().any(|r| !r.is_zero());
    if idx.d == 0 {
        return None;
    }
    let (n_def, n_liq) = (idx.def_nodes.len(), idx.liq_nodes.len());

    let mut u = idx.pack_f64(xi_cur, theta_cur, s_cur, &net.s0);

    let mut accepted_steps = 0usize;
    for _ in 0..config.max_newton_steps {
        let (res, jac) =
            eval_active_residual_and_jacobian_f64(net, &regimes, &idx, ccp_charges, &u).ok()?;
        let res_norm = res.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if !res_norm.is_finite() {
            return None;
        }
        if res_norm <= config.tol * 0.1 {
            break;
        }
        let lu = LuFactorF64::clearing_block(&jac, idx.d, net, &idx.def_nodes, ccp_charges).ok()?;
        let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
        let du = lu.solve_f64(&neg_res);
        if du.iter().any(|v| !v.is_finite()) {
            return None;
        }

        let base = compensated.then(|| idx.xi_low.clone());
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
            // The change to a defaulting bank's payment can be smaller
            // than an ulp of its ratio and still change a creditor's sale.
            if in_bounds && let Some(base) = &base {
                for j in 0..n_def {
                    let lost = du[j].mul_add(step, u[j] - u_try[j]);
                    idx.xi_low[j] = base[j] + ScaledJetCoeff::from_f64(lost);
                }
            }
            if in_bounds
                && let Ok((res_try, _)) =
                    eval_active_residual_and_jacobian_f64(net, &regimes, &idx, ccp_charges, &u_try)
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
    xi_cand
        .iter_mut()
        .for_each(|v| v.ratio = v.ratio.clamp(0.0, 1.0));
    theta_cand.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    s_cand
        .iter_mut()
        .enumerate()
        .for_each(|(a, v)| *v = v.clamp(0.0, net.s0[a]));

    // A changed price can alter cash below the displayed recovery.
    // Reprice the transfers before checking monotonicity and solvency.
    if compensated {
        safe_fda_linear_accelerate(net, branch, in_default, ccp_charges, &mut xi_cand, &s_cand);
    }
    let mono_tol = 1e-10;
    let is_greatest = branch == ClearingEquilibriumBranch::Greatest;
    for i in 0..net.n {
        let bad = if is_greatest {
            xi_cand[i].ratio > xi_cur[i].ratio + mono_tol || theta_cand[i] < theta_cur[i] - mono_tol
        } else {
            xi_cand[i].ratio < xi_cur[i].ratio - mono_tol || theta_cand[i] > theta_cur[i] + mono_tol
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
        eval_active_residual_and_jacobian_f64(net, &regimes, &idx, ccp_charges, &u).ok()?;
    let lu_cand =
        LuFactorF64::clearing_block(&jac_cand, idx.d, net, &idx.def_nodes, ccp_charges).ok()?;
    let mut rhs_sgn = vec![1.0; idx.d];
    rhs_sgn[n_def..n_def + n_liq].fill(-1.0);
    let w = lu_cand.solve_f64(&rhs_sgn);
    if (0..idx.d).any(|k| !w[k].is_finite() || w[k] * rhs_sgn[k] <= 0.0) {
        return None;
    }

    let check = tarski_step_f64(net, ccp_charges, &xi_cand, &theta_cand, &s_cand);
    if check.in_default != *in_default || !check.residual.is_finite() || check.residual > config.tol
    {
        return None;
    }
    Some((
        ClearingStep {
            in_default: check.in_default,
            xi: xi_cand,
            theta: theta_cand,
            s: s_cand,
            residual: check.residual,
        },
        accepted_steps,
    ))
}

fn solve_extremal_primal(
    net: &PrimalNetwork,
    branch: ClearingEquilibriumBranch,
    config: &SystemicClearingConfig,
) -> Result<PrimalEquilibriumState, SystemicClearingError> {
    let fixed_price_en = net.fixed_price_en;
    if fixed_price_en && branch == ClearingEquilibriumBranch::Least {
        let greatest = solve_extremal_primal(net, ClearingEquilibriumBranch::Greatest, config)?;
        return Ok(least_fixed_price_en(net, greatest));
    }
    let (n, m) = (net.n, net.m);
    let (in_default, xi, theta, s) = match branch {
        ClearingEquilibriumBranch::Greatest => (
            vec![false; n],
            vec![Recovery::new(1.0); n],
            vec![0.0; n],
            net.s0.clone(),
        ),
        ClearingEquilibriumBranch::Least => {
            let s_min = (0..m)
                .map(|a| {
                    let q_max: f64 = (0..n).map(|i| net.w_liq[i][a] * net.x[i][a]).sum();
                    price_from_volume_f64(net, a, q_max)
                })
                .collect();
            (
                vec![true; n],
                vec![Recovery::new(0.0); n],
                vec![1.0; n],
                s_min,
            )
        }
    };

    let mut current = ClearingStep {
        in_default,
        xi,
        theta,
        s,
        residual: f64::INFINITY,
    };
    let (mut iterations, mut newton_polish_steps, mut stable_def_streak) = (0usize, 0usize, 0usize);
    // Charges depend only on current defaults. Reuse them until a switch.
    let mut ccp_charges = net.ccp_charges(&current.in_default);
    for iter in 1..=config.max_iterations {
        iterations = iter;
        let last = iterations == config.max_iterations;
        let next = tarski_step_f64(net, &ccp_charges, &current.xi, &current.theta, &current.s);
        if !next.residual.is_finite() {
            return Err(SystemicClearingError::NonFiniteOutput {
                stage: "tarski_iteration",
            });
        }
        let changed = next.in_default != current.in_default;
        current = next;
        if changed {
            if net.ccp.is_some() {
                ccp_charges = net.ccp_charges(&current.in_default);
            }
            stable_def_streak = 0;
        } else {
            stable_def_streak += 1;
        }
        let accelerate = (fixed_price_en && changed)
            || (!changed && current.residual > config.tol)
            || (net.thin_external && (!last || !changed));
        if accelerate && current.in_default.iter().any(|&d| d) {
            let jump = safe_fda_linear_accelerate(
                net,
                branch,
                &current.in_default,
                &ccp_charges,
                &mut current.xi,
                &current.s,
            );
            current.residual = current.residual.max(jump);
        }
        let settled = !changed && current.residual <= config.tol;
        let periodic =
            stable_def_streak == 6 || (stable_def_streak > 0 && stable_def_streak % 20 == 0);
        let polish = if settled {
            current.residual > 1e-15
        } else {
            periodic || (last && current.residual > config.tol)
        };
        if polish
            && let Some((candidate, steps)) =
                try_active_regime_newton_polish(net, branch, &current, &ccp_charges, config)
        {
            current = candidate;
            newton_polish_steps = steps;
            break;
        }
        if settled || last {
            // A small recovery move can trigger a large change to the
            // waterfall. Check the new defaults with their own charges.
            let check = tarski_step_f64(net, &ccp_charges, &current.xi, &current.theta, &current.s);
            current.residual = if check.in_default == current.in_default {
                check.residual
            } else {
                check.residual.max(1.)
            };
            if current.residual <= config.tol {
                break;
            }
        }
    }
    let ClearingStep {
        in_default,
        xi,
        theta,
        s,
        residual: last_res,
    } = current;
    if !last_res.is_finite() {
        return Err(SystemicClearingError::NonFiniteOutput {
            stage: "clearing residual",
        });
    }
    if last_res > config.tol {
        return Err(SystemicClearingError::ConvergenceFailed {
            residual: last_res,
            iterations,
        });
    }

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
        let funds = net.funding(i, &primal.xi, &primal.s, ib[i], v_tot[i], tau_i);
        if split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], tau_i).1 > 0.0 {
            let scale = (net.e[i] + ib[i] + v_tot[i]).max(net.bar_p[i] + tau_i);
            kinks.record("solvency_threshold", i, funds.equity.abs() / scale)?;
        }
        if tau_i > 0.0 {
            kinks.record_pair("ccp_buffer_exhaustion", i, tau_i, net.e[i])?;
        }
        if !primal.in_default[i] {
            if v_liq[i] > 0.0 {
                let (th_raw, _, th_cash, th_lev_opt) =
                    compute_liquidation_raw_f64(net, i, ib[i], v_liq[i], funds);
                kinks.record("liquidation_lower_bound", i, th_raw.abs())?;
                kinks.record("liquidation_upper_bound", i, (th_raw - 1.0).abs())?;
                if let (NodeRegime::SolventPartialLiquidation { .. }, Some(th_lev)) =
                    (primal.regimes[i], th_lev_opt)
                {
                    kinks.record("liquidation_driver_tie", i, (th_cash - th_lev).abs())?;
                }
            } else if net.v_liq_s0[i] > 0.0 {
                let (num_cash, num_lev_opt) = liquidation_numerators_f64(net, i, ib[i], funds);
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
    let idx = ActiveIndexMap::from_regimes(&primal.regimes, &primal.asset_unclipped, &primal.xi);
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
            Some(LuFactorF64::clearing_block(
                &jac,
                idx.d,
                net,
                &idx.def_nodes,
                &primal.ccp_charges,
            )?)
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
    xi: Vec<Recovery<T>>,
    theta: Vec<T>,
    s: Vec<T>,
}

// Add a multiple of the default block's aggregate cash balance,
// which vanishes at clearing. In a nearly closed network this removes
// large opposing gross-payment sensitivities before they are rounded.
fn cash_conditioned_shortfall<T: Real>(
    spec: &SystemicClearingSpec<T>,
    def: &[bool],
    xi: &[Recovery<T>],
    split: &SplitCcpObligations<T>,
    v: &[T],
) -> Option<T> {
    let n = xi.len();
    if !(0..n).any(|i| {
        def[i] && sensitive_debt(spec.external_liabilities[i].val(), split.bar_p[i].val(), n)
    }) {
        return None;
    }
    let mut nominal = T::zero();
    let mut outside = T::zero();
    let mut legs = Vec::new();
    for (i, &failed) in def.iter().enumerate() {
        if !failed {
            continue;
        }
        nominal += split.bar_p[i];
        let mut leakage = spec.external_liabilities[i] + split.tau_debt[i];
        let mut cash = split.e_eff[i];
        for (j, &j_failed) in def.iter().enumerate() {
            if j_failed {
                leakage +=
                    (T::one() - spec.liquid_recovery_alpha[j]) * spec.interbank_liabilities[i][j];
            } else {
                leakage += spec.interbank_liabilities[i][j];
                cash += spec.interbank_liabilities[j][i];
            }
        }
        outside += leakage;
        legs.push((i, cash));
    }
    if outside.val() <= 0. || !sensitive_debt(outside.val(), nominal.val(), n) {
        return None;
    }
    // Sum B_i (1−r_i) + k (out_i r_i − source_i) over defaulting
    // institutions. k = ΣB / Σout cancels the common recovery component.
    let k = nominal / outside;
    if !k.all_lanes_finite() {
        return None;
    }
    let mut terms = Vec::new();
    let one = T::one();
    let plus = ScaledJetCoeff::from_f64(1.);
    let mut loss = T::zero();
    for (i, cash) in legs {
        let r = xi[i];
        let mut add = |amt: T, exit: T| {
            if is_identically_zero_real(amt) {
                return;
            }
            terms.push((plus, [amt, one, one, one]));
            terms.push((-plus, [r.ratio, amt, one, one]));
            terms.push((plus, [k, r.ratio, amt, exit]));
            if !r.low.is_zero() {
                terms.push((-r.low, [amt, one, one, one]));
                terms.push((r.low, [k, amt, exit, one]));
            }
        };
        add(spec.external_liabilities[i], one);
        for (j, &raw) in spec.interbank_liabilities[i].iter().enumerate() {
            add(
                raw,
                if def[j] {
                    one - spec.liquid_recovery_alpha[j]
                } else {
                    one
                },
            );
        }
        let ccp = split.tau_debt[i];
        terms.push((plus, [k, r.ratio, ccp, one]));
        if !r.low.is_zero() {
            terms.push((r.low, [k, ccp, one, one]));
        }
        terms.push((-plus, [k, spec.liquid_recovery_alpha[i], cash, one]));
        terms.push((-plus, [k, spec.illiquid_recovery_beta[i], v[i], one]));
        loss += T::sum_products(&terms);
        terms.clear();
    }
    Some(loss)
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

    // Keep the loss when a small impact rounds the clearing price back
    // to the initial price. The lifted quantities carry the same IFT risk.
    let price_drop: Vec<_> = (0..m)
        .map(|a| {
            let start = spec.initial_prices[a];
            if (start.val() - s_t[a].val()).abs() > 1e-5 * start.val() {
                return start - s_t[a];
            }
            let impact = spec.impact_gamma[a] * q_t[a];
            start
                * match spec.impact_model {
                    PriceImpactModel::Exponential => -(-impact).exp_m1(),
                    PriceImpactModel::ClippedLinear if primal.asset_unclipped[a] => impact,
                    PriceImpactModel::ClippedLinear => T::one() - spec.linear_price_floor_fraction,
                }
        })
        .collect();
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
        let p_i = xi_t[i].pay(split.bar_p[i]);
        let p_ext_i =
            xi_t[i].pay(spec.external_liabilities[i] + split.tau_debt[i]) + split.tau_cash[i];
        let inflow_i = split.e_eff[i] + ib_t[i];

        let mut v_i = T::zero();
        for a in 0..m {
            v_i += spec.illiquid_holdings[i][a] * s_t[a];
            fire_sale_mtm_loss += spec.illiquid_holdings[i][a] * price_drop[a];
        }

        let eq_i = if primal.in_default[i] {
            let deadweight = (T::one() - spec.liquid_recovery_alpha[i]) * inflow_i
                + (T::one() - spec.illiquid_recovery_beta[i]) * v_i;
            bankruptcy_deadweight_loss += deadweight;
            let unpaid = T::one() - xi_t[i].ratio;
            if unpaid.val() <= f64::EPSILON / 1e-12 {
                // Recovery can round to one despite a cash deficit. Split
                // that deficit pro rata, including the CCP debt tranche.
                let deficit = deadweight - spec.funding(i, &xi_t, &s_t, ib_t[i], v_i, split).equity;
                let debt = split.bar_p_eff[i];
                total_payment_shortfall += deficit * (split.bar_p[i] / debt);
                external_creditor_shortfall += deficit * (spec.external_liabilities[i] / debt);
            } else {
                total_payment_shortfall += unpaid * split.bar_p[i];
                external_creditor_shortfall += unpaid * spec.external_liabilities[i];
            }
            T::zero()
        } else {
            spec.funding(i, &xi_t, &s_t, ib_t[i], v_i, split).equity
        };

        ccp_waterfall_drain += split.tau_cash[i] + xi_t[i].pay(split.tau_debt[i]);
        total_post_clearing_equity += eq_i;
        sum_ext_payments += p_ext_i;
        rhs_conservation += spec.liquid_buffers[i] + v_i;

        payments.push(p_i);
        external_payments.push(p_ext_i);
        total_liquid_inflows.push(inflow_i);
        illiquid_portfolio_values.push(v_i);
        equities.push(eq_i);
    }

    if xi_t.iter().any(|r| r.ratio.has_nonzero_derivative_lanes())
        && let Some(loss) = cash_conditioned_shortfall(
            spec,
            &primal.in_default,
            &xi_t,
            split,
            &illiquid_portfolio_values,
        )
    {
        total_payment_shortfall = T::from_f64(total_payment_shortfall.val()) + (loss - loss.val());
    }
    let total_systemic_loss = total_payment_shortfall + fire_sale_mtm_loss + ccp_waterfall_drain;
    let flow_of_funds_residual =
        (total_post_clearing_equity + sum_ext_payments + bankruptcy_deadweight_loss)
            - rhs_conservation;

    let xi_t = xi_t.into_iter().map(|v| v.ratio).collect::<Vec<_>>();
    let all_finite = [
        &payments,
        &xi_t,
        &external_payments,
        &ib_t,
        &split.e_eff,
        &total_liquid_inflows,
        &illiquid_portfolio_values,
        &theta_t,
        &q_t,
        &s_t,
        &equities,
    ]
    .into_iter()
    .flatten()
    .all(|v| v.all_lanes_finite())
        && [
            total_payment_shortfall,
            external_creditor_shortfall,
            fire_sale_mtm_loss,
            bankruptcy_deadweight_loss,
            ccp_waterfall_drain,
            total_post_clearing_equity,
            total_systemic_loss,
            flow_of_funds_residual,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
        && ccp_outcome.as_ref().is_none_or(|o| {
            o.member_ccp_charges.iter().all(|v| v.all_lanes_finite())
                && [
                    o.total_defaulter_loss,
                    o.defaulter_im_used,
                    o.vmgh_used,
                    o.defaulter_df_used,
                    o.ccp_sitg_used,
                    o.surviving_df_mutualized,
                    o.assessment_calls_used,
                    o.uncovered_ccp_loss,
                ]
                .iter()
                .all(|v| v.all_lanes_finite())
        });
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

/// Each correction against the cached primal LU recovers one derivative order.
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
        Some(ccp) => Some(ccp.outcome(&primal.in_default, |kind, i, a, b| {
            kinks.record_pair(kind, i, a, b)
        })?),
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
                kinks.record_pair(
                    "solvency_threshold",
                    i,
                    net.e[i] + ib_f64[i] + v_tot_f64[i],
                    net.bar_p[i] + tau_i,
                )?;
            }
            if !primal.in_default[i] && net.v_liq_s0[i] <= 0.0 && has_active_liq_slice(i) {
                let funds = net.funding(i, &primal.xi, &primal.s, ib_f64[i], v_tot_f64[i], tau_i);
                let (num_cash, num_lev_opt) = liquidation_numerators_f64(net, i, ib_f64[i], funds);
                let num_max = num_lev_opt.map_or(num_cash, |nl| num_cash.max(nl));
                let scale = (net.e[i] + ib_f64[i] + v_tot_f64[i]).max(net.bar_p[i] + tau_i);
                if num_max >= -kink_tol * scale {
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
                    let alpha = spec.liquid_recovery_alpha[i];
                    let assets = spec.illiquid_recovery_beta[i] * v_tot_t[i];
                    if net.thin_external {
                        // The frozen denominator is the same row scaling as the
                        // primal Jacobian. Preserve small external terms in the lift.
                        res.push(
                            -clearing_surplus(
                                i,
                                &spec.interbank_liabilities,
                                &xi_t,
                                (
                                    xi_t[i],
                                    spec.external_liabilities[i] + split.tau_debt[i],
                                    alpha,
                                ),
                                [alpha * split.e_eff[i], assets],
                                &[],
                                &[],
                            ) / split.bar_p_eff[i].val(),
                        );
                    } else {
                        let numer = alpha * (split.e_eff[i] + ib_t[i]) + assets;
                        res.push(xi_t[i].ratio - numer / split.bar_p_eff[i]);
                    }
                }
                for &(i, driver) in &idx.liq_nodes {
                    let funds = spec.funding(i, &xi_t, &s_t, ib_t[i], v_tot_t[i], &split);
                    let target = match driver {
                        LiquidationDriver::CashShortfall => funds.shortfall,
                        LiquidationDriver::LeverageCap => {
                            let lam = spec.leverage_caps[i].unwrap_or_else(T::one);
                            funds.leverage_sale(lam, spec.interbank_risk_weight, ib_t[i])
                        }
                    } / v_liq_t[i];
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

            for _ in 0..T::derivative_order() {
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
            xi: primal
                .xi
                .iter()
                .map(|v| Recovery {
                    ratio: T::from_f64(v.ratio),
                    low: v.low,
                })
                .collect(),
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
        let least_primal = if net.fixed_price_en {
            least_fixed_price_en(&net, greatest_primal.clone())
        } else {
            solve_extremal_primal(&net, ClearingEquilibriumBranch::Least, config)?
        };
        // Compare in the solver's dimensionless state before measuring any
        // genuinely distinct branches in payment and price units.
        let same_equilibrium = greatest_primal.regimes == least_primal.regimes
            && greatest_primal.asset_unclipped == least_primal.asset_unclipped
            && (0..net.n).all(|i| {
                (greatest_primal.xi[i].ratio - least_primal.xi[i].ratio).abs() <= config.tol
                    && (greatest_primal.theta[i] - least_primal.theta[i]).abs() <= config.tol
            })
            && (0..net.m).all(|a| {
                (greatest_primal.s[a] - least_primal.s[a]).abs() / net.s0[a] <= config.tol
            });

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
            payment_multiplicity_l1 += (greatest.payments[i] - least.payments[i]).abs();
            liquidation_multiplicity_l1 +=
                (least.liquidation_fractions[i] - greatest.liquidation_fractions[i]).abs();
        }
        let mut price_multiplicity_l1 = T::zero();
        for a in 0..net.m {
            price_multiplicity_l1 += (greatest.clearing_prices[a] - least.clearing_prices[a]).abs();
        }
        let multiplicity_gap_l1 = payment_multiplicity_l1 + price_multiplicity_l1;
        if !multiplicity_gap_l1.all_lanes_finite()
            || !liquidation_multiplicity_l1.all_lanes_finite()
        {
            return Err(SystemicClearingError::NonFiniteOutput {
                stage: "clearing multiplicity",
            });
        }
        let has_multiple_equilibria = multiplicity_gap_l1.val() > config.multiplicity_tol;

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
        // A unit cash seed can overflow d²theta/de² while the monetary
        // Hessian is finite. Keep ratio derivatives below about 2^480
        // before squaring and undo the binary seed on reported outputs.
        let cash_seed = |denom: f64| {
            let exponent = ScaledJetCoeff::from_f64(denom).exp2 as i32;
            2f64.powi((exponent + 480).min(0))
        };
        let mut seeds = vec![1.; n];
        for &i in &cache.idx.def_nodes {
            let charge = cache.primal.ccp_charges[i];
            seeds[i] = cash_seed(split_buffer_and_obligation_f64(net.e[i], net.bar_p[i], charge).1);
        }
        for &(i, _) in &cache.idx.liq_nodes {
            let value = (0..m)
                .map(|a| net.w_liq[i][a] * (net.x[i][a] * cache.primal.s[a]))
                .sum();
            seeds[i] = cash_seed(value);
        }

        for b1 in 0..blocks {
            let (s1, e1) = (b1 * HALF, ((b1 + 1) * HALF).min(n));
            for b2 in b1..blocks {
                let (s2, e2) = (b2 * HALF, ((b2 + 1) * HALF).min(n));
                let mut seeded = base_d2.clone();
                for (lane, k) in (s1..e1).enumerate() {
                    seeded.liquid_buffers[k].d1[lane] = seeds[k];
                }
                if b2 > b1 {
                    for (off, l) in (s2..e2).enumerate() {
                        seeded.liquid_buffers[l].d1[HALF + off] = seeds[l];
                    }
                }
                let lifted = lift_d2(&seeded)?;
                let (loss_d2, eq_d2) = (
                    lifted.total_systemic_loss,
                    lifted.total_post_clearing_equity,
                );
                if b1 == b2 {
                    for (la, k) in (s1..e1).enumerate() {
                        d_loss_de[k] = loss_d2.d1[la] / seeds[k];
                        d_eq_de[k] = eq_d2.d1[la] / seeds[k];
                        for (lb, l) in (s1..e1).enumerate() {
                            d2_loss_de2[k][l] = loss_d2.d2[la][lb] / seeds[k] / seeds[l];
                        }
                    }
                } else {
                    for (la, k) in (s1..e1).enumerate() {
                        for (lb, l) in (s2..e2).enumerate() {
                            let h = loss_d2.d2[la][HALF + lb] / seeds[k] / seeds[l];
                            (d2_loss_de2[k][l], d2_loss_de2[l][k]) = (h, h);
                        }
                    }
                }
            }
        }

        if d_loss_de
            .iter()
            .chain(&d_eq_de)
            .chain(d2_loss_de2.iter().flatten())
            .any(|x| !x.is_finite())
        {
            return Err(SystemicClearingError::NonFiniteOutput {
                stage: "buffer sensitivities",
            });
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

        let count = outcomes.len() as f64;
        let mean_systemic_loss = if loss_sum.is_finite() {
            loss_sum / count
        } else {
            let scaled_sum: f64 = outcomes
                .iter()
                .map(|o| o.report.greatest.total_systemic_loss / worst_systemic_loss)
                .sum();
            (scaled_sum / count) * worst_systemic_loss
        };
        Ok(SystemicStressSweepReport {
            mean_systemic_loss,
            outcomes,
            worst_systemic_loss,
            worst_scenario_index,
            multiplicity_scenario_count,
            max_multiplicity_gap,
            max_default_count,
        })
    })
}
