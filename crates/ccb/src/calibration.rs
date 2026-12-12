pub mod bond_halt_queue_panel;
pub use bond_halt_queue_panel::*;
pub mod price_cage_mm_panel;
#[doc(hidden)]
pub use price_cage_mm_panel as price_cage_mm_panel_v17;
pub use price_cage_mm_panel::*;

mod core_lm;
mod delivery_panel;
mod eb_panel;
pub(crate) mod eb_rolling_panel;
mod hybrid_ah_panel;
mod joint_and_svd;
mod rolling_panel;
mod vwap_reset_panel;

pub use core_lm::*;
pub use delivery_panel::*;
pub use eb_panel::*;
pub use eb_rolling_panel::*;
pub use hybrid_ah_panel::*;
pub use joint_and_svd::*;
pub use rolling_panel::*;
pub use vwap_reset_panel::*;

pub(crate) use joint_and_svd::{DataSvd, huber_loss, merge_delivery_status, prior_loss};

// Re-imported for sibling panel submodules that use `super::*`.
use crate::errors::CbPricingError;
use crate::market::ConvertibleMarketSnapshot;
use crate::pide::DeliveryClauseConfig;
use crate::resolve::ResolvedConvertibleBond;
use core_lm::validate_joint_quote;
use delivery_panel::{
    DeliveryEvaluation, bounded_delivery_fit, bounded_delivery_fit_charted, delivery_fit_error,
    delivery_geometry, delivery_quote_inverse, delivery_trial, delivery_trial_checked,
    validate_delivery_fit_config, zero_jump,
};
use joint_and_svd::ordered_sum;
use ql_math::brent_solve;
