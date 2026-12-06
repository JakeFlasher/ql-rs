//! Bounded, discrete-close reference games and self-financing hedge books.
//!
//! Histories are exact; the equity model is a lazy CRR chain (ordinary CRR for
//! equal time intervals). No independent trigger probabilities are multiplied.
//! Governance uses supplied legal floors/commitment lengths, not a legal calendar
//! approximation hidden in the solver. Prices and cashflows are per CB unit.
use crate::{
    CbPricingError, ConvertibleMarketSnapshot, CorporateAction, Date, EventKind,
    ExerciseConflictPriority, InstrumentClass, MissingObservationPolicy, ResolvedConvertibleBond,
    TriggerRule,
};
use std::collections::{BTreeMap, BTreeSet};

fn invalid(message: &str) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}

fn finite(values: &[f64]) -> Result<(), CbPricingError> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(CbPricingError::NonFiniteResult)
    }
}

mod clause_game;
mod control_and_refinancing;
mod hedge_replay;
mod institutional_game;
mod lending_and_arb;
mod multi_block_lending;

pub use clause_game::*;
pub use control_and_refinancing::*;
pub use hedge_replay::*;
pub use institutional_game::*;
pub use lending_and_arb::*;
pub use multi_block_lending::*;

pub(crate) use control_and_refinancing::{
    V11Game, V11Values, impl_v11_game_header, v11_add, v11_ceil, v11_gain, v11_mul, v11_numeric,
    v11_ratio_cmp, v11_solve, v11_sub, v11_sum, v11_tail, v11_unsigned_cmp, v11_verify,
};
pub(crate) use lending_and_arb::{
    InstValues, InstitutionalFiniteGame, inst_action, inst_add, inst_balance, inst_incomplete,
    inst_mul, inst_solve, inst_sub, inst_tree, inst_unique, inst_verify,
};

use clause_game::{Dyadic1074, ExactVoteCount, is_partial_redemption};
use hedge_replay::{cb_trade, replay_book, stock_trade};
use institutional_game::put_precedes_call;
use lending_and_arb::{
    inst_decimal, inst_gcd, is_infeasible_institutional, lending_cash, lending_maturity,
    lending_nominal_ratio, lending_position, lending_ratio, lending_resolved_cash, lending_shares,
    lending_validate,
};

pub mod cliff;
pub use cliff::*;

pub mod mna_compensation;
pub use mna_compensation::*;

pub use self::ActorIdV11 as ExactActorId;
pub type ExactGameValue = ExactValueV11;
pub type ExactHistoryStep = HistoryStepV11;
pub type ExactHistory = HistoryV11;
pub type ExactDecisionKey = DecisionKeyV11;
pub type ExactStrategyProfile = ExactProfileV11;
pub type ExactCertificateScope = CertificateScopeV11;
pub type ExactVerifyConfig = ExactVerifyConfigV11;
pub type ExactCoverage = ExactCoverageV11;
pub type ExactDeviation = ExactDeviationV11;
pub type ExactCertificate = ExactCertificateV11;
pub type ExactGameResult = ExactGameResultV11;
pub type ExactGameEdge = ExactEdgeV11;

pub mod ah_connect;
#[doc(hidden)]
pub use ah_connect as ah_connect_v14;
pub use ah_connect::*;

pub mod buyback_capital_reduction;
#[doc(hidden)]
pub use buyback_capital_reduction as buyback_capital_reduction_v15;
pub use buyback_capital_reduction::*;

pub mod short_swing_csrc219;
#[doc(hidden)]
pub use short_swing_csrc219 as short_swing_csrc219_v16;
pub use short_swing_csrc219::*;

pub mod bondholder_meeting_csrc180;
#[doc(hidden)]
pub use bondholder_meeting_csrc180 as bondholder_meeting_csrc180_v17;
pub use bondholder_meeting_csrc180::*;
