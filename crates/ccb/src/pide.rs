//! Resolved jump and multi-currency kernels. Prices and risks are cash per
//! contract unit; primary deltas are with respect to the raw primary share.
mod eb_panel;
pub use eb_panel::*;
pub(crate) mod eb_rolling_pledge;
pub mod price_cage_mm_arb;
pub mod regime_delisting_lending;
mod rolling_delivery;
mod vwap_rolling_reset;
use crate::afv::ift::Jet;
use crate::afv::{AfvPdeConfig, price_afv_with_jumps};
use crate::contract::{CorporateAction, TriggerRule};
use crate::diagnostics::{CapabilityStatus, DiagnosticsRequest};
use crate::errors::CbPricingError;
use crate::events::{EventKind, ResolvedEvent};
use crate::market::{ConvertibleMarketSnapshot, CurveSnapshot};
use crate::resolve::{
    ResolvedConvertibleBond, conversion_terms_at, corporate_action_spot, default_settlement,
    exercise_priority,
};
use crate::risk::{
    CbClauseAttributionReport, CbPricingRequest, ConvertibleBondReport, PriceComponents,
    RiskRequest, clause_attribution_with, price_with_callback,
};
use crate::state::TriggerStateSpace;
pub use eb_rolling_pledge::*;
#[doc(hidden)]
pub use price_cage_mm_arb as w17_k2_price_cage_mm_arb;
pub use price_cage_mm_arb::*;
use ql_ad::Real;
use ql_curves::{DiscountCurve, YieldTermStructure};
use ql_time::Date;
pub use regime_delisting_lending::*;
pub use rolling_delivery::*;
use serde::{Deserialize, Serialize};
pub use vwap_rolling_reset::*;
pub mod csdc_repo_solvency;
pub use crate::calibration::DeliveryDerivativeStatus;
pub use csdc_repo_solvency::*;

fn invalid(message: &str) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}
fn limit(message: &str) -> CbPricingError {
    CbPricingError::ResourceLimit(message.into())
}
fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}
fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}

mod ah_raw_afx;
mod conversion_delivery;
mod cross_currency_ah;
mod eb_two_name;
mod hybrid_delivery;
mod jump_afv;

pub use ah_raw_afx::*;
pub use conversion_delivery::*;
pub use cross_currency_ah::*;
pub use eb_two_name::*;
pub use hybrid_delivery::*;
pub use jump_afv::*;

pub(crate) use ah_raw_afx::{
    eval_pending_basis_bridge, raw_covariance_factor, raw_moment_row_nodes,
};
pub(crate) use conversion_delivery::{
    DeliveryDirection, PreparedJumpGeometry, PreparedJumpResult, delivery_passive_maps,
    guard_pending_delivery_theta, notice_deadline, pending_action_factor, pending_default_date,
    prepared_delivery_value, price_prepared_jump_core, resolve_delivery_election,
    validate_delivery_market, validate_delivery_policy,
};
pub(crate) use cross_currency_ah::{
    LegalLayers, TriggerLayer, effective_conversion_lag, require_immediate_conversion,
    root_reset_anchor,
};
pub(crate) use eb_two_name::{eb_price, eb_price_measured};
pub(crate) use hybrid_delivery::{PendingBasisBridge, prepare_pending_basis_bridge};
pub(crate) use jump_afv::{
    JumpLaw, charge_pide_work, jet_linear, price_eb_two_name_anchor_with_work, with_pide_work,
};

use conversion_delivery::{
    DeliveryBasis, DeliveryEngine, DeliveryEngineResult, DeliveryGrid, NoticeClaim, TermsStage,
    delivery_basis_cohort, delivery_components, delivery_engine_full, delivery_law, delivery_spots,
};
use cross_currency_ah::validate_curve;
use eb_two_name::{EbBasis, EbComponent, EbContext, eb_parameter_boundary, validate_eb_inputs};
use hybrid_delivery::{
    DeliveryTransport, HybridPendingBasis, action_floor_shadow, jets_differ,
    validate_hybrid_schedule,
};
use jump_afv::{
    JumpJet, annuity, jc, jet_annuity, jump_diffusion_row, stock_reconstruction,
    validate_diffusion_inputs, validate_jump_contract,
};
