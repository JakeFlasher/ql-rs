pub(crate) mod ift;

mod coupled_clause;
mod heston;
mod numerics_ctmc;
mod pde_core;
mod two_factor;

use crate::contract::{
    CorporateAction, DefaultResolutionPolicy, DilutionTerms, InstrumentClass,
    MandatoryConversionTerms, TriggerRule,
};
use crate::diagnostics::{
    ActionTraceSummary, BoundaryDiagnostics, CapabilityReport, CapabilityStatus, ConvergenceReport,
    DiagnosticsRequest, ModelDiagnostics, ProbabilityDiagnostics,
};
use crate::errors::CbPricingError;
use crate::events::EventKind;
use crate::lsmc::{CbPriceReport, ExerciseSummary};
use crate::market::{ConvertibleMarketSnapshot, JdcevParams};
use crate::resolve::{
    ResolvedConvertibleBond, adjusted_equity_terms, call_cash_component, conversion_terms_at,
    corporate_action_spot, default_settlement, diluted_conversion_ratio,
    effective_call_ceiling_with_notice, effective_put_floor_with_notice, exercise_priority,
    exercise_winner, put_cash_component, put_notice_days_on, put_trigger_is_active,
    trigger_event_probability_for_event,
};
use crate::state::{FutureTriggerMode, TriggerStateSpace};
use ql_ad::Real;
use ql_time::Date;
use serde::{Deserialize, Serialize};

pub use coupled_clause::*;
pub use heston::*;
pub use ift::{
    AfvPdeIftGreeksReport, price_afv_pde_with_ift_diagnostics, price_afv_pde_with_ift_greeks,
};
pub use numerics_ctmc::*;
pub use pde_core::*;
pub use two_factor::*;

pub(crate) use coupled_clause::validate_coupled_clause_inputs;
pub(crate) use heston::{
    add_heston_mixed_derivative, price_heston_cb_only, validate_heston_config,
};
pub(crate) use ift::{
    price_afv_pde_with_ift_from_origin, price_afv_pde_with_ift_greeks_and_bond_vega,
};
pub(crate) use numerics_ctmc::{
    IntervalPrincipal, PdeSubstep, afv_working_cells, apply_corporate_action_jump,
    apply_corporate_action_jumps, apply_ex_dividend_jump, continuation_action,
    conversion_eligibility_date, conversion_grid_times, dupire_variance_at, exact_event_date,
    numerical_date, pde_substeps, pde_time_grid, recovery_annuity,
};
pub(crate) use pde_core::{price_afv_pde_with_solve_count, price_afv_with_jumps};
pub(crate) use two_factor::{price_two_factor_cb_only, validate_two_factor_config};

pub(super) use numerics_ctmc::w17_peclet_gap;

use numerics_ctmc::{
    affine_boundary, boundary_row, interpolate_grid, interpolation_indices, resample_log_grid,
    smooth_max, smooth_min, solve_tridiagonal_factor, solve_tridiagonal_rhs, terminal_spot,
    uniform_log_operator,
};
use pde_core::{
    IftOutput, afv_max_trigger_states, price_afv_pde_core, price_afv_pde_with_log_grid,
};
use two_factor::{apply_two_factor_event_projection, implicit_rate_slice_solve};
