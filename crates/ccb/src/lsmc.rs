//! Deterministic path-dependent Longstaff--Schwartz pricing for convertible
//! bonds.  The implementation is intentionally self contained so it shares
//! the contract/event representation with the lattice and PDE backends.

use crate::contract::{
    CorporateAction, DefaultResolutionPolicy, MissingObservationPolicy, TriggerDirection,
    TriggerRule,
};
use crate::diagnostics::{
    BoundaryDiagnostics, CapabilityReport, CapabilityStatus, ConvergenceReport, DiagnosticsRequest,
    ModelDiagnostics, ProbabilityDiagnostics,
};
use crate::errors::CbPricingError;
use crate::events::{EventKind, ExerciseConflictPriority, StoppingAction};
use crate::market::{ConvertibleMarketSnapshot, JdcevParams};
use crate::resolve::{
    ExerciseNode, ResolvedConvertibleBond, ScheduledExercise, corporate_action_spot,
    diluted_conversion_ratio, effective_put_floor_with_notice,
};
use crate::state::{FutureTriggerPathState, ObservationStatus, apply_corporate_action_terms};
use ql_math::{PhiloxRng, inv_norm_cdf_f64, norm_cdf};
use serde::{Deserialize, Serialize};

mod bounds_greeks_game;
mod delivery_amc;
mod payoffs_events;
mod pricing_engine;
mod sampling_basis;

pub use bounds_greeks_game::*;
pub use delivery_amc::*;
pub use pricing_engine::*;
pub use sampling_basis::*;

pub(crate) use pricing_engine::price_lsmc_cb_with_dynamics;
pub(crate) use sampling_basis::{
    LsmcDynamics, LsmcModelStep, default_and_survival, halton_normal, halton_prime,
    hybrid_continuation_basis, lsmc_time_grid, solve_scaled_stack,
};

use bounds_greeks_game::{
    LsmcRollback, compute_lsmc_dual_stats, compute_lsmc_pathwise_lr_stats,
    evaluate_reset_game_paths, fit_reset_game, lsmc_bump_discount, lsmc_bump_spot,
    reset_game_basis,
};
use payoffs_events::{
    active_put_window, apply_path_event, approximate_step_value, auto_reset_floor,
    clamp_auto_reset, conditional_discounted_next_value, discounted_bond_floor, exercise_action,
    recovery_bond_cash_at, recovery_value_at, reset_event_active, rolling_close_stats,
    step_obstacles, stopped_payoff_greeks, terminal_payoff, terminal_payoff_context,
    trigger_states, triggered, within_put_defense_horizon,
};
use pricing_engine::price_lsmc_cb_internal;
use sampling_basis::{
    CONTROL_LIMIT, ContinuationFit, EvaluatedPathSet, LsmcDualStats, LsmcPathwiseLrStats,
    LsmcStepSchedule, LsmcStoppingPolicy, MatchedControl, PathState, TerminalPayoffContext,
    cash_unit, chebyshev_basis_stack, continuation_basis, cross_fit_controls, halton_pair_normals,
    limited_log_mean, pair_mean_and_se, path_discount, path_mean, trigger_progress,
};
