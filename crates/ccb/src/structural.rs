//! Event-book structural overlays, quoted per contract unit (not per issue).
//!
//! Dilution, price-limit and BPS overlays use positive, spot-linear interpolation
//! and TF cash/equity discounting; pledge/notice kernels use bounded exact paths
//! and step-end cash recovery. Comparisons use matched discretizations.
//! Short rolling windows and consecutive triggers are exact; general windows
//! longer than six closes use an exchangeable-oldest-observation count closure.
//! That closure is an approximation to rolling N-of-M, not an exact history DFA.
use crate::ChinaExchangeCalendar;
use crate::contract::{
    CorporateAction, InstrumentClass, MissingObservationPolicy, ResetRule, TriggerRule,
};
use crate::errors::{CbMarketError, CbPricingError};
use crate::events::{EventKind, ExerciseConflictPriority};
use crate::governance::{
    ActorIdV11, CertificateScopeV11, DeviationScope, ExactCertificateV11, ExactEdgeV11,
    ExactGameResultV11, ExactProfileV11, ExactRatio, ExactValueV11, ExactVerifyConfigV11, Fen,
    FrozenInstitutionalPolicy, InstValues, InstitutionalActor, InstitutionalCashParty,
    InstitutionalCashTransfer, InstitutionalDeviationConfig, InstitutionalDeviationReport,
    InstitutionalFiniteGame, InstitutionalHistoryStep, InstitutionalInstant, V11Game, V11Values,
    ValueInterval, inst_action, inst_add, inst_balance, inst_incomplete, inst_mul, inst_solve,
    inst_sub, inst_tree, inst_unique, inst_verify, v11_add, v11_numeric, v11_ratio_cmp, v11_solve,
    v11_sub, v11_sum, v11_tail, v11_unsigned_cmp, v11_verify,
};
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::{ResolvedConvertibleBond, conversion_terms_at, corporate_action_spot};
use crate::state::{TriggerStateSpace, apply_corporate_action_terms};
use ql_math::{brent_solve, norm_cdf};
use ql_time::{BusinessDayConvention, Date};
use std::collections::{BTreeMap, BTreeSet};

/// Structural-engine spelling of the crate's typed pricing error.
pub type CbError = CbPricingError;

fn invalid(message: &str) -> CbError {
    CbError::InvalidInput(message.into())
}

fn finite(values: &[f64]) -> Result<(), CbError> {
    if values.iter().any(|x| !x.is_finite()) {
        Err(CbError::NonFiniteResult)
    } else {
        Ok(())
    }
}

mod dilution_price_limit;
mod insolvency_waterfalls;
mod judicial_freeze_rollover;
mod judicial_freeze_v10;
mod pledge_lockup_notice;
mod pledge_pool_game;

pub use dilution_price_limit::*;
pub use insolvency_waterfalls::*;
pub use judicial_freeze_rollover::*;
pub use judicial_freeze_v10::*;
pub use pledge_lockup_notice::*;
pub use pledge_pool_game::*;

pub(crate) use dilution_price_limit::{interval_borrow_rate, legal_reset_tick};
pub(crate) use insolvency_waterfalls::{exact_largest_remainder, exact_weight_apportionment};
pub(crate) use judicial_freeze_v10::{advance_eb_judicial_registry_core_v13, eb10_count};
pub(crate) use pledge_lockup_notice::notice_window_with_cash_rate;

use insolvency_waterfalls::{reorg_allocate, reorg_protections, reorg_validate, reorg_votes};
use judicial_freeze_rollover::{judicial_claims, judicial_split};
use judicial_freeze_v10::{
    eb10_disjoint, eb10_inside, eb10_overlap, eb10_property, eb10_quantity, eb10_subtract,
    eb10_take, eb13_disposal_authority,
};
use pledge_pool_game::{
    advance_eb_pool_with_action_recorded, eb_add, eb_check_cure_edge, eb_entitlement,
    eb_game_terms, eb_mul, eb_reserved_cash, eb_validate_pricing, eb_waterfall,
};

pub mod reorg_execution;
pub use reorg_execution::*;

pub mod eb_trust_margin;
pub use eb_trust_margin::*;

pub mod eb_reorg_handoff;
#[doc(hidden)]
pub use eb_reorg_handoff as eb_reorg_handoff_v14;
pub use eb_reorg_handoff::*;

pub mod substantive_consolidation;
#[doc(hidden)]
pub use substantive_consolidation as substantive_consolidation_v15;
pub use substantive_consolidation::*;

pub mod listed_prereorg_cap_reserve;
#[doc(hidden)]
pub use listed_prereorg_cap_reserve as listed_prereorg_cap_reserve_v16;
pub use listed_prereorg_cap_reserve::*;

pub mod securities_misrep_spc2022;
#[doc(hidden)]
pub use securities_misrep_spc2022 as securities_misrep_spc2022_v17;
pub use securities_misrep_spc2022::*;
