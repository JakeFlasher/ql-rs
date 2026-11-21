//! Streamed rolling VWAP reset PIDE with forward-mode JumpJet tangents.
//!
//! The accumulator axes are frozen during preparation.  Pricing then rolls the
//! stock/jump PIDE backwards while transporting the two VWAP numerators through
//! the future volume slices.  All sensitivities use forward-mode AD lanes.
#![forbid(unsafe_code)]

use super::*;
use crate::calibration::CbRollingObservationSession;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

// W15-K2 is deliberately kept as a sibling of this module.  `pide.rs`
// already re-exports this file, so the sibling remains visible without
// widening either of the crate-root module manifests.
#[path = "w15_k2_limit_vwap.rs"]
mod w15_k2_limit_vwap;
pub use w15_k2_limit_vwap::*;
#[path = "w16_k2_bond_halt_queue.rs"]
mod w16_k2_bond_halt_queue;
pub use w16_k2_bond_halt_queue::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbVwapRollingFixingAnchor {
    Article10ShareholdersMeeting { meeting_date: Date },
    ContractualDate { fixing_date: Date },
}

#[derive(Clone, Copy, Debug)]
pub struct CbVwapRollingRealizedSession {
    pub turnover_amount: f64,
    pub traded_volume: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct CbVwapRollingVolumeSlice {
    pub start_time: f64,
    pub end_time: f64,
    pub volume_rate: f64,
}

#[derive(Clone, Copy)]
pub struct CbVwapRollingSession<'a> {
    pub date: Date,
    pub realized: Option<CbVwapRollingRealizedSession>,
    pub future_volume: &'a [CbVwapRollingVolumeSlice],
}

#[derive(Clone, Copy, Debug)]
pub struct CbVwapRollingAffineRebase {
    pub effective_date: Date,
    pub price_multiplier: f64,
    pub price_shift: f64,
    pub volume_multiplier: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CbVwapRollingResetCandidate {
    AtFloor,
    FractionOfCurrent { fraction: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CbVwapRollingResetRounding {
    ContinuousModel,
    CeilingTick { tick_size: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CbVwapRollingResetApproval {
    Deterministic { approved: bool },
    ExogenousProbability { probability: f64 },
}

#[derive(Clone, Copy)]
pub struct CbVwapRollingResetFixing<'a> {
    pub reset_index: usize,
    pub board_notice_date: Date,
    pub anchor: CbVwapRollingFixingAnchor,
    pub effective_date: Date,
    pub sessions: &'a [CbVwapRollingSession<'a>],
    pub rebases: &'a [CbVwapRollingAffineRebase],
    pub audited_bps: f64,
    pub contractual_price_floor: f64,
    pub candidate: CbVwapRollingResetCandidate,
    pub rounding: CbVwapRollingResetRounding,
    pub approval: CbVwapRollingResetApproval,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbVwapRollingProjection {
    LinearInterp,
    CellAverage,
}

#[derive(Clone)]
pub struct CbVwapRollingResetNumerics {
    pub pide: JumpAfvPideConfig,
    pub positive_spot_bounds: (f64, f64),
    pub volatility_cap: f64,
    pub numerator19_nodes: Vec<f64>,
    pub numerator1_nodes: Vec<f64>,
    pub strike_nodes: Vec<f64>,
    pub frozen_floor_nodes: Vec<f64>,
    pub projection: CbVwapRollingProjection,
    pub poisson_tail_tolerance: f64,
    pub max_uniformization_terms: usize,
    pub max_tangent_lanes: usize,
}

pub struct CbVwapRollingResetProblem<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub jumps: Option<CcbJumpModel>,
    pub delivery: &'a ConversionDeliveryPolicy,
    pub clauses: &'a DeliveryClauseConfig,
    pub spreads: DeliverySpreads,
    pub future_sessions: &'a [CbRollingObservationSession],
    pub fixings: &'a [CbVwapRollingResetFixing<'a>],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbVwapRollingResetRiskParameter {
    Rolling(CbRollingDeliveryRiskParameter),
    InitialConversionPrice,
    AuditedBps { fixing: usize },
    ContractualPriceFloor { fixing: usize },
    CandidateFraction { fixing: usize },
    ApprovalProbability { fixing: usize },
    RealizedTurnover { fixing: usize, session: usize },
    RealizedVolume { fixing: usize, session: usize },
    FutureVolumeScale { fixing: usize, session: usize },
}

pub struct CbVwapRollingResetTangentRequest<'a> {
    pub parameters: &'a [CbVwapRollingResetRiskParameter],
}

#[derive(Clone, Debug)]
struct AccumulatorChart {
    terminal_min: f64,
    terminal_max: f64,
    normalized: Vec<f64>,
    /// Physical pre/post intervals encountered while streaming the slices.
    boundaries: Vec<(f64, f64)>,
    pad: f64,
}

#[derive(Clone, Debug)]
struct PreparedFixing {
    slice_counts: Vec<usize>,
    slice_times: Vec<Vec<(f64, f64)>>,
    numerator19: Option<AccumulatorChart>,
    numerator1: Option<AccumulatorChart>,
    numerator19_envelope: Option<(f64, f64)>,
    numerator1_envelope: Option<(f64, f64)>,
    floor_surface: Vec<f64>,
    floor_min: f64,
    floor_max: f64,
    u_active: bool,
    l_active: bool,
    volume20: f64,
    volume1: f64,
    historical_u: f64,
    historical_l: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct BoundResetFixing {
    reset_index: usize,
    board_notice_date: Date,
    anchor: CbVwapRollingFixingAnchor,
    effective_date: Date,
    rebases: Vec<(Date, f64, f64, f64)>,
    audited_bps: f64,
    contractual_price_floor: f64,
    candidate: CbVwapRollingResetCandidate,
    rounding: CbVwapRollingResetRounding,
    approval: CbVwapRollingResetApproval,
}

impl BoundResetFixing {
    fn new(fixing: &CbVwapRollingResetFixing<'_>) -> Self {
        Self {
            reset_index: fixing.reset_index,
            board_notice_date: fixing.board_notice_date,
            anchor: fixing.anchor,
            effective_date: fixing.effective_date,
            rebases: fixing.rebases.iter().map(Self::rebase).collect(),
            audited_bps: fixing.audited_bps,
            contractual_price_floor: fixing.contractual_price_floor,
            candidate: fixing.candidate,
            rounding: fixing.rounding,
            approval: fixing.approval,
        }
    }

    fn rebase(rebase: &CbVwapRollingAffineRebase) -> (Date, f64, f64, f64) {
        (
            rebase.effective_date,
            rebase.price_multiplier,
            rebase.price_shift,
            rebase.volume_multiplier,
        )
    }

    fn matches(&self, fixing: &CbVwapRollingResetFixing<'_>) -> bool {
        self.reset_index == fixing.reset_index
            && self.board_notice_date == fixing.board_notice_date
            && self.anchor == fixing.anchor
            && self.effective_date == fixing.effective_date
            && self
                .rebases
                .iter()
                .copied()
                .eq(fixing.rebases.iter().map(Self::rebase))
            && self.audited_bps == fixing.audited_bps
            && self.contractual_price_floor == fixing.contractual_price_floor
            && self.candidate == fixing.candidate
            && self.rounding == fixing.rounding
            && self.approval == fixing.approval
    }
}

pub struct PreparedCbVwapRollingReset {
    dates: Vec<Vec<Date>>,
    fixing_count: usize,
    reset_rules: Vec<crate::contract::ResetRule>,
    corporate_actions: Vec<CorporateAction>,
    bound_fixings: Vec<BoundResetFixing>,
    numerics: CbVwapRollingResetNumerics,
    spots: Vec<f64>,
    fixings: Vec<PreparedFixing>,
    peak_active_cells: usize,
    transport_work: usize,
}

pub struct CbVwapRollingResetSensitivity {
    pub parameter: CbVwapRollingResetRiskParameter,
    pub dirty_value: Option<f64>,
    pub cash_component: Option<f64>,
    pub status: DeliveryDerivativeStatus,
}

pub struct CbVwapRollingResetReport {
    pub dirty_value: f64,
    pub cash_component: f64,
    pub sensitivities: Vec<CbVwapRollingResetSensitivity>,
    pub history_states: usize,
    pub peak_active_cells: usize,
    pub transport_work: usize,
    pub pending_cohorts: usize,
    pub max_mass_residual: f64,
    pub max_stock_moment_residual: f64,
    pub max_accumulator_moment_residual: f64,
    pub poisson_series_error_bound: f64,
}

type VwapJet = JumpJet;
type HistGrid = Vec<Vec<VwapJet>>; // legal history -> 4 * spot nodes
type Tensor = Vec<Vec<HistGrid>>; // U axis -> L axis -> histories

type VwapResult = (VwapJet, VwapJet, VwapDiagnostics);

#[derive(Default, Clone, Copy)]
struct VwapDiagnostics {
    peak_cells: usize,
    transport_work: usize,
    pending_cohorts: usize,
    mass_residual: f64,
    accumulator_residual: f64,
    stock_residual: f64,
    poisson_tail: f64,
    kinks: [bool; 32],
    ties: [bool; 32],
}

fn invalid(message: impl Into<String>) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}

fn limit(message: impl Into<String>) -> CbPricingError {
    CbPricingError::ResourceLimit(message.into())
}

fn fixing_date(anchor: CbVwapRollingFixingAnchor) -> Date {
    match anchor {
        CbVwapRollingFixingAnchor::Article10ShareholdersMeeting { meeting_date }
        | CbVwapRollingFixingAnchor::ContractualDate {
            fixing_date: meeting_date,
        } => meeting_date,
    }
}

fn validate_session(session: &CbVwapRollingSession<'_>) -> Result<(), CbPricingError> {
    if let Some(realized) = session.realized {
        if !realized.turnover_amount.is_finite()
            || !realized.traded_volume.is_finite()
            || realized.turnover_amount < 0.0
            || realized.traded_volume < 0.0
        {
            return Err(invalid("invalid realized VWAP session"));
        }
        if realized.traded_volume == 0.0 && realized.turnover_amount != 0.0 {
            return Err(invalid("turnover without traded volume"));
        }
    }
    for slice in session.future_volume {
        if !slice.start_time.is_finite()
            || !slice.end_time.is_finite()
            || !slice.volume_rate.is_finite()
            || slice.end_time <= slice.start_time
            || slice.volume_rate < 0.0
        {
            return Err(invalid("invalid future volume slice"));
        }
    }
    Ok(())
}

fn joined_observation_status(
    statuses: &[CbRollingObservationSession],
    date: Date,
) -> crate::state::ObservationStatus {
    statuses
        .iter()
        .find(|session| session.date == date)
        .map_or(crate::state::ObservationStatus::Traded, |session| {
            session.status
        })
}

fn validate_vwap_status_join(
    contract: &ResolvedConvertibleBond,
    sessions: &[CbRollingObservationSession],
    fixing: &CbVwapRollingResetFixing<'_>,
) -> Result<(), CbPricingError> {
    for session in fixing.sessions {
        let status = joined_observation_status(sessions, session.date);
        if !matches!(
            status,
            crate::state::ObservationStatus::Suspended | crate::state::ObservationStatus::NoTrade
        ) {
            continue;
        }
        let positive_realized = session
            .realized
            .is_some_and(|realized| realized.traded_volume > 0.0 || realized.turnover_amount > 0.0);
        let positive_future = session
            .future_volume
            .iter()
            .any(|slice| slice.volume_rate * (slice.end_time - slice.start_time) > 0.0);
        if positive_realized || positive_future {
            return Err(invalid(format!(
                "VWAP session {:?} supplies turnover while status is {:?}",
                session.date, status
            )));
        }
    }
    if sessions
        .iter()
        .enumerate()
        .any(|(i, session)| sessions[..i].iter().any(|old| old.date == session.date))
    {
        return Err(invalid("duplicate rolling-observation status date"));
    }
    // The rolling validator rejects pre-valuation status rows; retain that
    // invariant here so a status cannot silently alter historical turnover.
    if sessions
        .iter()
        .any(|session| session.date <= contract.valuation_date)
    {
        return Err(invalid("rolling-observation status must be future-dated"));
    }
    Ok(())
}

fn validate_nodes(nodes: &[f64], name: &str) -> Result<(), CbPricingError> {
    if nodes.len() < 2
        || nodes.iter().any(|x| !x.is_finite())
        || nodes.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(invalid(format!(
            "{name} must be strictly increasing and finite"
        )));
    }
    Ok(())
}

fn session_volume(
    session: &CbVwapRollingSession<'_>,
    status: crate::state::ObservationStatus,
) -> f64 {
    if matches!(
        status,
        crate::state::ObservationStatus::Suspended | crate::state::ObservationStatus::NoTrade
    ) {
        0.0
    } else {
        session
            .future_volume
            .iter()
            .map(|s| s.volume_rate * (s.end_time - s.start_time))
            .sum()
    }
}

/// Compose explicit VWAP rebases with the passive corporate-action maps that
/// occurred after a session and before its fixing.  Reset/redemption actions
/// are legal events, not passive market-coordinate transforms, and are
/// intentionally excluded here.
fn session_rebase_factors_with_actions(
    contract: &ResolvedConvertibleBond,
    fixing: &CbVwapRollingResetFixing<'_>,
    session_date: Date,
) -> (f64, f64, f64) {
    let mut transforms = fixing
        .rebases
        .iter()
        .filter(|rebase| session_date < rebase.effective_date)
        .map(|rebase| {
            (
                rebase.effective_date,
                (
                    rebase.price_multiplier,
                    rebase.price_shift,
                    rebase.volume_multiplier,
                ),
                0u8,
            )
        })
        .collect::<Vec<_>>();
    let mut actions = contract
        .spec
        .spec
        .corporate_actions
        .iter()
        .filter(|action| action.date() > session_date && action.date() <= fixing.effective_date)
        .filter_map(|action| {
            passive_action_affine(action).map(|map| (action.date(), map, action.canonical_rank()))
        })
        .collect::<Vec<_>>();
    transforms.append(&mut actions);
    transforms.sort_by(|left, right| left.0.cmp(&right.0).then(left.2.cmp(&right.2)));
    let (mut alpha, mut beta, mut gamma) = (1.0, 0.0, 1.0);
    for (_, (price_multiplier, price_shift, volume_multiplier), _) in transforms {
        alpha = volume_multiplier * (price_multiplier * alpha);
        beta = volume_multiplier * (price_multiplier * beta + price_shift * gamma);
        gamma *= volume_multiplier;
    }
    (alpha, beta, gamma)
}

fn passive_action_affine(action: &CorporateAction) -> Option<(f64, f64, f64)> {
    let map = match action {
        CorporateAction::Dividend {
            amount_per_share, ..
        } if amount_per_share.is_finite() => (1.0, -*amount_per_share, 1.0),
        CorporateAction::EquityDistribution {
            cash_dividend_per_share,
            bonus_share_rate,
            new_share_rate,
            new_share_price,
            ..
        } if cash_dividend_per_share.is_finite()
            && bonus_share_rate.is_finite()
            && new_share_rate.is_finite()
            && new_share_price.is_finite()
            && *bonus_share_rate >= 0.0
            && *new_share_rate >= 0.0 =>
        {
            let denominator = 1.0 + *bonus_share_rate + *new_share_rate;
            (
                1.0 / denominator,
                (*new_share_rate * *new_share_price - *cash_dividend_per_share) / denominator,
                denominator,
            )
        }
        CorporateAction::RightsIssue {
            subscription_price,
            rights_ratio,
            ..
        } if subscription_price.is_finite() && rights_ratio.is_finite() && *rights_ratio >= 0.0 => {
            let denominator = 1.0 + *rights_ratio;
            (
                1.0 / denominator,
                *rights_ratio * *subscription_price / denominator,
                denominator,
            )
        }
        CorporateAction::AdditionalIssue {
            issue_price,
            additional_ratio,
            ..
        } if issue_price.is_finite()
            && additional_ratio.is_finite()
            && *additional_ratio >= 0.0 =>
        {
            let denominator = 1.0 + *additional_ratio;
            (
                1.0 / denominator,
                *additional_ratio * *issue_price / denominator,
                denominator,
            )
        }
        CorporateAction::BonusOrSplit { factor, .. }
        | CorporateAction::CapitalReduction { factor, .. }
            if factor.is_finite() && *factor > 0.0 =>
        {
            (1.0 / *factor, 0.0, *factor)
        }
        CorporateAction::PartialRedemption { .. } | CorporateAction::DownwardReset { .. } => {
            return None;
        }
        _ => return None,
    };
    (map.0.is_finite() && map.0 > 0.0 && map.1.is_finite() && map.2.is_finite() && map.2 > 0.0)
        .then_some(map)
}

fn validate_passive_action_maps(contract: &ResolvedConvertibleBond) -> Result<(), CbPricingError> {
    if contract.spec.spec.instrument_class == crate::contract::InstrumentClass::Exchangeable
        && contract.spec.spec.conversion.exchangeable_dividend_rule
            == crate::contract::ExchangeableDividendRule::ProportionalSpot
        && contract.spec.spec.corporate_actions.iter().any(|a| {
            a.date() > contract.valuation_date && matches!(a, CorporateAction::Dividend { amount_per_share, .. } if *amount_per_share != 0.0)
        })
    {
        return Err(CbPricingError::UnsupportedClause("rolling fixed-strike chart cannot represent a future node-dependent proportional dividend".into()));
    }
    let mut actions = contract
        .spec
        .spec
        .corporate_actions
        .iter()
        .filter_map(|action| passive_action_affine(action).map(|map| (action.date(), map)))
        .collect::<Vec<_>>();
    actions.sort_by_key(|(date, _)| *date);
    for window in actions.windows(2) {
        if window[0].0 == window[1].0
            && [
                (window[0].1.0, window[1].1.0),
                (window[0].1.1, window[1].1.1),
                (window[0].1.2, window[1].1.2),
            ]
            .into_iter()
            .any(|(left, right)| (left - right).abs() > 1e-12 * (1.0 + left.abs().max(right.abs())))
        {
            return Err(invalid("conflicting same-date VWAP action transforms"));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Reachable {
    lo: f64,
    hi: f64,
    volume: f64,
    active: bool,
    historical: f64,
}

fn reachable_chart(
    contract: &ResolvedConvertibleBond,
    statuses: &[CbRollingObservationSession],
    fixing: &CbVwapRollingResetFixing<'_>,
    spot_hi: f64,
    sessions: Range<usize>,
    nodes: &[f64],
) -> Result<(Option<AccumulatorChart>, Reachable), CbPricingError> {
    let mut lo = 0.0;
    let mut hi = 0.0;
    let mut volume = 0.0;
    let mut boundaries = Vec::new();
    let mut active = false;
    let mut historical = 0.0;
    for index in sessions {
        let session = &fixing.sessions[index];
        let status = joined_observation_status(statuses, session.date);
        let (alpha, beta, gamma) =
            session_rebase_factors_with_actions(contract, fixing, session.date);
        if let Some(realized) = session.realized {
            let delta = alpha * realized.turnover_amount + beta * realized.traded_volume;
            lo += delta;
            hi += delta;
            volume += gamma * realized.traded_volume;
            historical = hi;
            boundaries.push((lo, hi));
        } else if !matches!(
            status,
            crate::state::ObservationStatus::Suspended | crate::state::ObservationStatus::NoTrade
        ) {
            for slice in session.future_volume {
                boundaries.push((lo, hi));
                let dv = slice.volume_rate * (slice.end_time - slice.start_time);
                if dv > 0.0 {
                    active = true;
                }
                let e0 = dv * beta;
                let e1 = dv * (alpha * spot_hi + beta);
                lo += e0.min(e1);
                hi += e0.max(e1);
                volume += gamma * dv;
                boundaries.push((lo, hi));
            }
        }
    }
    if !active {
        historical = hi;
    }
    if !lo.is_finite() || !hi.is_finite() || !volume.is_finite() || lo > hi {
        return Err(invalid("future VWAP accumulator envelope is nonfinite"));
    }
    let reachable = Reachable {
        lo,
        hi,
        volume,
        active,
        historical,
    };
    if !active {
        return Ok((None, reachable));
    }
    if nodes.len() < 2 || nodes[0] > lo || *nodes.last().unwrap() < hi {
        return Err(invalid("accumulator nodes do not cover reachable envelope"));
    }
    let span = hi - lo;
    if span <= 0.0 {
        return Err(invalid("future VWAP accumulator envelope is degenerate"));
    }
    let node_span = *nodes.last().unwrap() - nodes[0];
    let normalized = nodes.iter().map(|x| (*x - nodes[0]) / node_span).collect();
    let pad = 0.05 * span.max(node_span).max(1.0);
    Ok((
        Some(AccumulatorChart {
            terminal_min: lo,
            terminal_max: hi,
            normalized,
            boundaries,
            pad,
        }),
        reachable,
    ))
}

fn chart_nodes(chart: &AccumulatorChart) -> Vec<f64> {
    chart
        .normalized
        .iter()
        .map(|x| chart.terminal_min + x * (chart.terminal_max - chart.terminal_min))
        .collect()
}

fn prepare_contract_market(
    problem: &CbVwapRollingResetProblem<'_>,
    numerics: &CbVwapRollingResetNumerics,
) -> Result<(), CbPricingError> {
    crate::resolve::validate_clause_owners(problem.contract)?;
    validate_passive_action_maps(problem.contract)?;
    validate_delivery_policy(problem.contract, problem.delivery)?;
    problem.market.validate_for_pricing()?;
    if problem.contract.valuation_date != problem.market.valuation_date
        || problem.contract.spec.spec.venue != problem.market.venue
        || problem.contract.spec.spec.currency != problem.market.currency
    {
        return Err(invalid("VWAP market identity mismatch"));
    }
    let surface = problem
        .market
        .equity_surface
        .ok_or_else(|| invalid("delivery volatility missing"))?;
    if !surface.flat_volatility.is_finite()
        || surface.flat_volatility < 0.0
        || surface.flat_volatility > numerics.volatility_cap
    {
        return Err(invalid("delivery volatility exceeds fixed geometry cap"));
    }
    let spec = &problem.contract.spec.spec;
    if !spec.resets.is_empty() && problem.fixings.len() != spec.resets.len() {
        return Err(CbPricingError::UnsupportedClause(
            "mixed non-VWAP and VWAP reset schedules".into(),
        ));
    }
    if numerics.pide.afv.smoothing_width != 0.0
        || numerics.pide.afv.future_trigger_mode
            != crate::state::FutureTriggerMode::ExactDiscreteState
        || numerics.pide.afv.jdcev.is_some()
        || numerics.pide.afv.use_volatility_smile
        || numerics.pide.afv.mandatory_terms.is_some()
        || numerics.pide.afv.dilution.is_some()
        || problem.market.cross_currency.is_some()
        || spec.make_whole.is_some()
        || !spec.default_terms.policy.deterministic_supported()
    {
        return Err(CbPricingError::UnsupportedClause(
            "VWAP rolling reset requires flat total-loss dynamics and deterministic clauses".into(),
        ));
    }
    if spec.resets.iter().any(|r| r.statutory_floor.is_some()) {
        return Err(invalid("VWAP fixing cannot use a statutory reset floor"));
    }
    Ok(())
}

fn validate_rebase(rebase: &CbVwapRollingAffineRebase) -> Result<(), CbPricingError> {
    if !rebase.price_multiplier.is_finite()
        || !rebase.price_shift.is_finite()
        || !rebase.volume_multiplier.is_finite()
        || rebase.price_multiplier <= 0.0
        || rebase.volume_multiplier <= 0.0
    {
        return Err(invalid("invalid affine VWAP rebase"));
    }
    Ok(())
}

fn rounded_floor(floor: f64, rounding: CbVwapRollingResetRounding) -> Result<f64, CbPricingError> {
    match rounding {
        CbVwapRollingResetRounding::ContinuousModel => Ok(floor),
        CbVwapRollingResetRounding::CeilingTick { tick_size }
            if tick_size.is_finite() && tick_size > 0.0 =>
        {
            Ok((floor / tick_size).ceil() * tick_size)
        }
        _ => Err(invalid("invalid VWAP reset tick")),
    }
}

fn validate_prepared_projection_ranges(
    problem: &CbVwapRollingResetProblem<'_>,
    fixing: &CbVwapRollingResetFixing<'_>,
    numerics: &CbVwapRollingResetNumerics,
    floor_lo: f64,
    floor_hi: f64,
) -> Result<(), CbPricingError> {
    let reset = problem
        .contract
        .spec
        .spec
        .resets
        .get(fixing.reset_index)
        .ok_or_else(|| invalid("VWAP reset index out of range"))?;
    let current =
        crate::resolve::conversion_terms_at(problem.contract, Some(fixing.effective_date), false).0;
    let lower = reset.lower_bound.max(0.0);
    let upper = reset.upper_bound.unwrap_or(current).min(current);
    let lo = floor_lo
        .max(fixing.contractual_price_floor)
        .max(fixing.audited_bps)
        .max(lower);
    let hi = floor_hi
        .max(fixing.contractual_price_floor)
        .max(fixing.audited_bps)
        .max(lower);
    let (strike_lo, strike_hi) = match fixing.candidate {
        CbVwapRollingResetCandidate::AtFloor => (lo.min(upper), hi.min(upper)),
        CbVwapRollingResetCandidate::FractionOfCurrent { fraction } => {
            let candidate = current * fraction;
            (lo.max(candidate).min(upper), hi.max(candidate).min(upper))
        }
    };
    let tol = 1e-12 * (1.0 + strike_lo.abs().max(strike_hi.abs()));
    if numerics.strike_nodes[0] > strike_lo + tol
        || *numerics.strike_nodes.last().unwrap() < strike_hi - tol
    {
        return Err(invalid(
            "strike_nodes do not cover reachable VWAP reset prices",
        ));
    }
    let checked_lo = lo.min(upper);
    let checked_hi = hi.min(upper);
    for floor in [
        checked_lo,
        checked_hi,
        rounded_floor(checked_lo, fixing.rounding)?,
        rounded_floor(checked_hi, fixing.rounding)?,
        crate::resolve::conversion_terms_at(problem.contract, None, false).0,
        current,
    ] {
        if floor < numerics.strike_nodes[0] - tol
            || floor > *numerics.strike_nodes.last().unwrap() + tol
        {
            return Err(invalid(
                "strike_nodes do not cover reachable VWAP reset prices",
            ));
        }
    }
    if (fixing.effective_date > fixing_date(fixing.anchor))
        && (floor_lo < numerics.frozen_floor_nodes[0] - tol
            || floor_hi > *numerics.frozen_floor_nodes.last().unwrap() + tol)
    {
        return Err(invalid(
            "frozen_floor_nodes do not cover reachable VWAP floor",
        ));
    }
    Ok(())
}

pub fn prepare_cb_vwap_rolling_reset(
    problem: &CbVwapRollingResetProblem<'_>,
    numerics: &CbVwapRollingResetNumerics,
) -> Result<PreparedCbVwapRollingReset, CbPricingError> {
    prepare_contract_market(problem, numerics)?;
    let (spot_lo, spot_hi) = numerics.positive_spot_bounds;
    if problem.fixings.is_empty()
        || !spot_lo.is_finite()
        || !spot_hi.is_finite()
        || spot_lo <= 0.0
        || spot_lo >= spot_hi
        || !numerics.volatility_cap.is_finite()
        || numerics.volatility_cap < 0.0
        || numerics.max_tangent_lanes > 32
        || numerics.pide.afv.spot_nodes < 3
        || numerics.pide.afv.time_steps == 0
        || numerics.pide.afv.max_working_cells == 0
        || numerics.pide.max_jump_work == 0
        || numerics.max_uniformization_terms == 0
        || !numerics.poisson_tail_tolerance.is_finite()
        || numerics.poisson_tail_tolerance <= 0.0
        || numerics.poisson_tail_tolerance >= 1.0
        || !problem.market.spot.is_finite()
        || problem.market.spot < 0.0
        || problem.market.spot > spot_hi
        || (problem.market.spot > 0.0 && problem.market.spot < spot_lo)
    {
        return Err(invalid("invalid VWAP rolling reset geometry"));
    }
    validate_nodes(&numerics.strike_nodes, "strike_nodes")?;
    if numerics.strike_nodes.iter().any(|x| *x <= 0.0) {
        return Err(invalid("strike_nodes must be positive"));
    }
    if !numerics.frozen_floor_nodes.is_empty() {
        validate_nodes(&numerics.frozen_floor_nodes, "frozen_floor_nodes")?;
    }
    validate_rolling_sessions(problem.contract, problem.future_sessions)?;
    if problem.future_sessions.len() > 1
        && problem
            .future_sessions
            .windows(2)
            .any(|w| w[0].date >= w[1].date)
    {
        return Err(invalid(
            "rolling-observation statuses must be chronological",
        ));
    }
    let spots: Vec<f64> = std::iter::once(0.0)
        .chain((0..numerics.pide.afv.spot_nodes).map(|i| {
            spot_lo + (spot_hi - spot_lo) * i as f64 / (numerics.pide.afv.spot_nodes - 1) as f64
        }))
        .collect();
    let mut dates = Vec::with_capacity(problem.fixings.len());
    let mut prepared_fixings = Vec::with_capacity(problem.fixings.len());
    let mut previous_key = None;
    let mut previous_effective = None;
    for fixing in problem.fixings {
        let anchor = fixing_date(fixing.anchor);
        let key = (anchor, fixing.reset_index);
        if previous_key.is_some_and(|old| key <= old) {
            return Err(invalid("VWAP fixings must be ordered by anchor date"));
        }
        previous_key = Some(key);
        if previous_effective.is_some_and(|old| fixing.effective_date <= old) {
            return Err(invalid("VWAP fixings must be ordered by effective date"));
        }
        if previous_effective
            .is_some_and(|old| !fixing.sessions.is_empty() && fixing.sessions[0].date <= old)
        {
            return Err(CbPricingError::UnsupportedClause(
                "overlapping VWAP twenty-session windows".into(),
            ));
        }
        let reset = problem
            .contract
            .spec
            .spec
            .resets
            .get(fixing.reset_index)
            .ok_or_else(|| invalid("VWAP reset index out of range"))?;
        if reset.effective_date != fixing.effective_date {
            return Err(invalid("VWAP fixing/reset effective dates disagree"));
        }
        if fixing.board_notice_date >= anchor
            || fixing.effective_date < anchor
            || fixing.effective_date > problem.contract.spec.spec.maturity_date
            || fixing.sessions.len() != 20
            || problem
                .fixings
                .iter()
                .filter(|x| x.reset_index == fixing.reset_index)
                .count()
                > 1
        {
            return Err(invalid("invalid VWAP fixing chronology or duplicate reset"));
        }
        if let CbVwapRollingResetCandidate::FractionOfCurrent { fraction } = fixing.candidate
            && (!fraction.is_finite() || fraction <= 0.0)
        {
            return Err(invalid("invalid VWAP candidate fraction"));
        }
        if let CbVwapRollingResetRounding::CeilingTick { tick_size } = fixing.rounding
            && (!tick_size.is_finite() || tick_size <= 0.0)
        {
            return Err(invalid("invalid VWAP reset tick"));
        }
        if let CbVwapRollingResetApproval::ExogenousProbability { probability } = fixing.approval
            && (!probability.is_finite() || !(0.0..=1.0).contains(&probability))
        {
            return Err(invalid("invalid VWAP reset approval probability"));
        }
        if !fixing.audited_bps.is_finite() || !fixing.contractual_price_floor.is_finite() {
            return Err(invalid("nonfinite VWAP contractual floor"));
        }
        for rebase in fixing.rebases {
            validate_rebase(rebase)?;
            if rebase.effective_date > anchor {
                return Err(invalid("VWAP rebase is after its fixing coordinate date"));
            }
        }
        let (rebase_alpha, rebase_beta, rebase_gamma) =
            session_rebase_factors_with_actions(problem.contract, fixing, fixing.sessions[0].date);
        if !rebase_alpha.is_finite()
            || rebase_alpha <= 0.0
            || !rebase_beta.is_finite()
            || !rebase_gamma.is_finite()
            || rebase_gamma <= 0.0
        {
            return Err(invalid("composed VWAP rebase is outside positive support"));
        }
        validate_vwap_status_join(problem.contract, problem.future_sessions, fixing)?;
        if fixing
            .rebases
            .windows(2)
            .any(|w| w[0].effective_date > w[1].effective_date)
        {
            return Err(invalid("VWAP rebases must be chronological"));
        }
        if fixing.rebases.windows(2).any(|w| {
            w[0].effective_date == w[1].effective_date
                && (w[0].price_multiplier != w[1].price_multiplier
                    || w[0].price_shift != w[1].price_shift
                    || w[0].volume_multiplier != w[1].volume_multiplier)
        }) {
            return Err(invalid("conflicting same-date VWAP rebases"));
        }
        let mut row = Vec::with_capacity(20);
        let mut seen = BTreeSet::new();
        let anchor_time = (anchor - problem.contract.valuation_date) as f64 / 365.0;
        for (s, session) in fixing.sessions.iter().enumerate() {
            if !problem.contract.calendar.is_business_day(session.date)?
                || session.date >= anchor
                || session.date > problem.contract.spec.spec.maturity_date
                || !seen.insert(session.date)
                || s > 0 && fixing.sessions[s - 1].date >= session.date
            {
                return Err(invalid(
                    "VWAP sessions must be distinct preceding exchange days",
                ));
            }
            validate_session(session)?;
            if session.date <= problem.contract.valuation_date {
                if session.realized.is_none() {
                    return Err(CbPricingError::Data(
                        crate::errors::CbDataError::MissingObservation { date: session.date },
                    ));
                }
                if !session.future_volume.is_empty() {
                    return Err(invalid("historical VWAP session has future volume"));
                }
            } else {
                if session.realized.is_some() {
                    return Err(invalid("future VWAP session has a realized observation"));
                }
                let day = (session.date - problem.contract.valuation_date) as f64;
                let lo = (day - 1.0) / 365.0;
                let hi = day / 365.0;
                let mut end = None;
                for slice in session.future_volume {
                    if slice.start_time < lo
                        || slice.end_time > hi
                        || slice.end_time >= anchor_time
                        || end.is_some_and(|x| slice.start_time < x)
                    {
                        return Err(invalid(
                            "future VWAP volume slice lies outside session window",
                        ));
                    }
                    end = Some(slice.end_time);
                }
            }
            row.push(session.date);
        }
        let (u_chart, u_reach) = reachable_chart(
            problem.contract,
            problem.future_sessions,
            fixing,
            spot_hi,
            0..19,
            &numerics.numerator19_nodes,
        )?;
        let (l_chart, l_reach) = reachable_chart(
            problem.contract,
            problem.future_sessions,
            fixing,
            spot_hi,
            19..20,
            &numerics.numerator1_nodes,
        )?;
        let u_active = u_reach.active;
        let l_active = l_reach.active;
        if u_active {
            validate_nodes(&numerics.numerator19_nodes, "numerator19_nodes")?;
        }
        if l_active {
            validate_nodes(&numerics.numerator1_nodes, "numerator1_nodes")?;
        }
        if u_reach.volume + l_reach.volume <= 0.0 || l_reach.volume <= 0.0 {
            return Err(invalid("VWAP denominator is zero"));
        }
        let u_range = if u_active {
            (u_reach.lo, u_reach.hi)
        } else {
            (u_reach.historical, u_reach.historical)
        };
        let l_range = if l_active {
            (l_reach.lo, l_reach.hi)
        } else {
            (l_reach.historical, l_reach.historical)
        };
        let volume20 = u_reach.volume + l_reach.volume;
        let volume1 = l_reach.volume;
        let floor_min = ((u_range.0 + l_range.0) / volume20)
            .max(l_range.0 / volume1)
            .max(fixing.contractual_price_floor)
            .max(fixing.audited_bps);
        let floor_max = ((u_range.1 + l_range.1) / volume20)
            .max(l_range.1 / volume1)
            .max(fixing.contractual_price_floor)
            .max(fixing.audited_bps);
        if !floor_min.is_finite() || !floor_max.is_finite() || floor_min > floor_max {
            return Err(invalid("nonfinite VWAP reset floor range"));
        }
        if (u_active || l_active)
            && fixing.effective_date > anchor
            && (numerics.frozen_floor_nodes.len() < 2
                || numerics.frozen_floor_nodes[0] > floor_min + 1e-12 * (1.0 + floor_min.abs())
                || *numerics.frozen_floor_nodes.last().unwrap()
                    < floor_max - 1e-12 * (1.0 + floor_max.abs()))
        {
            return Err(invalid(
                "frozen_floor_nodes do not cover reachable VWAP floor",
            ));
        }
        validate_prepared_projection_ranges(problem, fixing, numerics, floor_min, floor_max)?;
        let floor_surface = spots.iter().map(|_| floor_min).collect::<Vec<_>>();
        let numerator19_envelope = u_chart
            .as_ref()
            .map(|c| (c.terminal_min - c.pad, c.terminal_max + c.pad));
        let numerator1_envelope = l_chart
            .as_ref()
            .map(|c| (c.terminal_min - c.pad, c.terminal_max + c.pad));
        previous_effective = Some(fixing.effective_date);
        dates.push(row.clone());
        prepared_fixings.push(PreparedFixing {
            slice_counts: fixing
                .sessions
                .iter()
                .map(|s| s.future_volume.len())
                .collect(),
            slice_times: fixing
                .sessions
                .iter()
                .map(|s| {
                    s.future_volume
                        .iter()
                        .map(|x| (x.start_time, x.end_time))
                        .collect()
                })
                .collect(),
            numerator19: u_chart,
            numerator1: l_chart,
            numerator19_envelope,
            numerator1_envelope,
            floor_surface,
            floor_min,
            floor_max,
            u_active,
            l_active,
            volume20,
            volume1,
            historical_u: u_reach.historical,
            historical_l: l_reach.historical,
        });
    }
    let max_axis = prepared_fixings
        .iter()
        .map(|f| {
            f.numerator19.as_ref().map_or(1, |x| x.normalized.len())
                * f.numerator1.as_ref().map_or(1, |x| x.normalized.len())
        })
        .max()
        .unwrap_or(1);
    let history_bound =
        super::rolling_delivery::legal(problem.contract, numerics.pide.max_legal_states.max(1))?
            .count
            .max(1);
    let lanes = numerics.max_tangent_lanes.saturating_add(1);
    let peak_active_cells = spots
        .len()
        .checked_mul(4)
        .and_then(|x| x.checked_mul(history_bound))
        .and_then(|x| x.checked_mul(max_axis))
        .and_then(|x| x.checked_mul(lanes))
        .ok_or_else(|| limit("VWAP active-cell overflow"))?;
    if peak_active_cells > numerics.pide.afv.max_working_cells {
        return Err(limit("VWAP active cells exceed max_working_cells"));
    }
    let slices = problem
        .fixings
        .iter()
        .flat_map(|f| f.sessions.iter())
        .map(|s| s.future_volume.len())
        .sum::<usize>();
    let transport_work = numerics
        .pide
        .afv
        .time_steps
        .checked_mul(slices.saturating_add(problem.fixings.len()))
        .and_then(|x| x.checked_mul(peak_active_cells.max(1)))
        .and_then(|x| x.checked_mul(numerics.max_uniformization_terms))
        .ok_or_else(|| limit("VWAP transport-work overflow"))?;
    if transport_work > numerics.pide.max_jump_work {
        return Err(limit("VWAP transport work exceeds max_jump_work"));
    }
    Ok(PreparedCbVwapRollingReset {
        dates,
        fixing_count: problem.fixings.len(),
        reset_rules: problem.contract.spec.spec.resets.clone(),
        corporate_actions: problem.contract.spec.spec.corporate_actions.clone(),
        bound_fixings: problem.fixings.iter().map(BoundResetFixing::new).collect(),
        numerics: numerics.clone(),
        spots,
        fixings: prepared_fixings,
        peak_active_cells,
        transport_work,
    })
}

fn check_chart_envelope(
    problem: &CbVwapRollingResetProblem<'_>,
    fixing: &CbVwapRollingResetFixing<'_>,
    prepared: &PreparedFixing,
    numerics: &CbVwapRollingResetNumerics,
) -> Result<(), CbPricingError> {
    for (chart, envelope, range, nodes) in [
        (
            prepared.numerator19.as_ref(),
            prepared.numerator19_envelope,
            0..19,
            numerics.numerator19_nodes.as_slice(),
        ),
        (
            prepared.numerator1.as_ref(),
            prepared.numerator1_envelope,
            19..20,
            numerics.numerator1_nodes.as_slice(),
        ),
    ] {
        let Some((lo, hi)) = envelope else { continue };
        let probes = [lo, hi];
        let probe = reachable_chart(
            problem.contract,
            problem.future_sessions,
            fixing,
            numerics.positive_spot_bounds.1,
            range,
            &probes,
        )
        .map_err(|_| invalid("VWAP projection query outside prepared chart envelope"))?;
        if probe.0.is_none()
            || probe
                .0
                .is_some_and(|x| x.terminal_min < lo || x.terminal_max > hi)
        {
            return Err(invalid(
                "VWAP projection query outside prepared chart envelope",
            ));
        }
        if chart.is_none() || nodes.len() < 2 {
            return Err(invalid("VWAP prepared accumulator topology changed"));
        }
    }
    Ok(())
}

pub(crate) fn validate_cb_vwap_rolling_reset_binding(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
) -> Result<(), CbPricingError> {
    if problem.contract.spec.spec.resets != prepared.reset_rules
        || problem.contract.spec.spec.corporate_actions != prepared.corporate_actions
        || problem.fixings.len() != prepared.bound_fixings.len()
        || prepared
            .bound_fixings
            .iter()
            .zip(problem.fixings)
            .any(|(bound, fixing)| !bound.matches(fixing))
    {
        return Err(invalid("VWAP prepared reset geometry changed"));
    }
    validate_request(
        problem,
        prepared,
        &CbVwapRollingResetTangentRequest { parameters: &[] },
    )
}

fn validate_request(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    request: &CbVwapRollingResetTangentRequest<'_>,
) -> Result<(), CbPricingError> {
    prepare_contract_market(problem, &prepared.numerics)?;
    validate_rolling_sessions(problem.contract, problem.future_sessions)?;
    let max_lanes = prepared.numerics.max_tangent_lanes.min(32);
    if request.parameters.len() > max_lanes
        || request
            .parameters
            .iter()
            .enumerate()
            .any(|(i, p)| request.parameters[..i].contains(p))
    {
        return Err(invalid("invalid VWAP tangent lane request"));
    }
    if prepared.fixing_count != problem.fixings.len()
        || prepared.dates.len() != problem.fixings.len()
    {
        return Err(invalid("VWAP prepared topology changed"));
    }
    for (k, (dates, fixing)) in prepared.dates.iter().zip(problem.fixings).enumerate() {
        let pf = &prepared.fixings[k];
        if dates
            .iter()
            .copied()
            .ne(fixing.sessions.iter().map(|s| s.date))
            || pf.slice_counts
                != fixing
                    .sessions
                    .iter()
                    .map(|s| s.future_volume.len())
                    .collect::<Vec<_>>()
            || pf.slice_times
                != fixing
                    .sessions
                    .iter()
                    .map(|s| {
                        s.future_volume
                            .iter()
                            .map(|x| (x.start_time, x.end_time))
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            || fixing
                .sessions
                .iter()
                .any(|s| s.realized.is_some() != (s.date <= problem.contract.valuation_date))
        {
            return Err(invalid("VWAP prepared session topology changed"));
        }
        check_chart_envelope(problem, fixing, pf, &prepared.numerics)?;
        if pf.floor_surface.len() != prepared.spots.len()
            || !pf.volume20.is_finite()
            || !pf.volume1.is_finite()
            || !pf.historical_u.is_finite()
            || !pf.historical_l.is_finite()
            || pf.floor_min > pf.floor_max
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        for chart in [pf.numerator19.as_ref(), pf.numerator1.as_ref()]
            .into_iter()
            .flatten()
        {
            if chart
                .boundaries
                .iter()
                .any(|(lo, hi)| !lo.is_finite() || !hi.is_finite() || lo > hi)
            {
                return Err(CbPricingError::NonFiniteResult);
            }
        }
        for parameter in request.parameters {
            match *parameter {
                CbVwapRollingResetRiskParameter::AuditedBps { fixing: i }
                | CbVwapRollingResetRiskParameter::ContractualPriceFloor { fixing: i }
                | CbVwapRollingResetRiskParameter::CandidateFraction { fixing: i }
                | CbVwapRollingResetRiskParameter::ApprovalProbability { fixing: i }
                    if i >= problem.fixings.len() =>
                {
                    return Err(invalid("VWAP tangent fixing index out of range"));
                }
                CbVwapRollingResetRiskParameter::RealizedTurnover { fixing: i, session }
                | CbVwapRollingResetRiskParameter::RealizedVolume { fixing: i, session }
                | CbVwapRollingResetRiskParameter::FutureVolumeScale { fixing: i, session } => {
                    let s = problem
                        .fixings
                        .get(i)
                        .and_then(|f| f.sessions.get(session))
                        .ok_or_else(|| invalid("VWAP tangent session index out of range"))?;
                    if matches!(
                        parameter,
                        CbVwapRollingResetRiskParameter::RealizedTurnover { .. }
                            | CbVwapRollingResetRiskParameter::RealizedVolume { .. }
                    ) && s.realized.is_none()
                    {
                        return Err(invalid(
                            "realized VWAP tangent requires a historical observation",
                        ));
                    }
                    if matches!(
                        parameter,
                        CbVwapRollingResetRiskParameter::FutureVolumeScale { .. }
                    ) && s.realized.is_some()
                    {
                        return Err(invalid(
                            "future-volume tangent requires an unreleased session",
                        ));
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn validate_prepared_topology(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
) -> Result<(), CbPricingError> {
    if prepared.fixing_count != problem.fixings.len() || prepared.spots.len() < 4 {
        return Err(invalid("VWAP prepared topology changed"));
    }
    for (k, fixing) in problem.fixings.iter().enumerate() {
        check_chart_envelope(problem, fixing, &prepared.fixings[k], &prepared.numerics)?;
    }
    Ok(())
}

fn seed_param(
    value: f64,
    parameter: CbVwapRollingResetRiskParameter,
    request: &[CbVwapRollingResetRiskParameter],
) -> VwapJet {
    VwapJet {
        val: value,
        d: std::array::from_fn(|i| f64::from(request.get(i) == Some(&parameter))),
    }
}

fn initial_price_seed(
    contract: &ResolvedConvertibleBond,
    request: &[CbVwapRollingResetRiskParameter],
) -> VwapJet {
    seed_param(
        contract.spec.spec.conversion.initial_price,
        CbVwapRollingResetRiskParameter::InitialConversionPrice,
        request,
    )
}

fn max_tie(eb: &EbContext<'_>, a: VwapJet, b: VwapJet) -> VwapJet {
    if (a.val - b.val).abs() <= 1e-12 * (1.0 + a.val.abs().max(b.val.abs())) {
        if a.d != b.d {
            eb.mark(a - b);
        }
        if eb.left.get() { b } else { a }
    } else if a.val > b.val {
        a
    } else {
        b
    }
}

fn min_tie(eb: &EbContext<'_>, a: VwapJet, b: VwapJet) -> VwapJet {
    if (a.val - b.val).abs() <= 1e-12 * (1.0 + a.val.abs().max(b.val.abs())) {
        if a.d != b.d {
            eb.mark(a - b);
        }
        if eb.left.get() { b } else { a }
    } else if a.val < b.val {
        a
    } else {
        b
    }
}

/// Pull back a one-dimensional accumulator axis without clamping the query.
#[allow(clippy::too_many_arguments)]
fn interpolate_axis(
    grid: &[f64],
    pad: f64,
    projection: CbVwapRollingProjection,
    left_shadow: bool,
    eb: &EbContext<'_>,
    vals: &[VwapJet],
    target: VwapJet,
    cell_half: f64,
) -> Result<VwapJet, CbPricingError> {
    if grid.len() < 2 || vals.len() != grid.len() {
        return Err(invalid("invalid VWAP accumulator interpolation axis"));
    }
    if target.val < grid[0] - pad || target.val > *grid.last().unwrap() + pad {
        return Err(invalid(
            "VWAP projection query outside prepared chart envelope",
        ));
    }
    let point = projection == CbVwapRollingProjection::LinearInterp || cell_half <= 0.0;
    let point_value = |x: VwapJet| -> VwapJet {
        let hi = grid
            .partition_point(|g| *g < x.val)
            .clamp(1, grid.len() - 1);
        let lo = hi - 1;
        let knot = if lo > 0
            && lo + 1 < grid.len()
            && (x.val - grid[lo]).abs() <= 32.0 * f64::EPSILON * (1.0 + x.val.abs())
        {
            Some(lo)
        } else if hi > 0
            && hi + 1 < grid.len()
            && (x.val - grid[hi]).abs() <= 32.0 * f64::EPSILON * (1.0 + x.val.abs())
        {
            Some(hi)
        } else {
            None
        };
        if let Some(k) = knot {
            let left = (vals[k].val - vals[k - 1].val) / (grid[k] - grid[k - 1]);
            let right = (vals[k + 1].val - vals[k].val) / (grid[k + 1] - grid[k]);
            if (left - right).abs() > 1e-10 * (1.0 + left.abs() + right.abs())
                && (x - jc(grid[k])).d.iter().any(|d| *d != 0.0)
            {
                eb.mark(x - jc(grid[k]));
                if left_shadow {
                    return vals[k - 1]
                        + (x - jc(grid[k - 1])) / (grid[k] - grid[k - 1])
                            * (vals[k] - vals[k - 1]);
                }
                return vals[k]
                    + (x - jc(grid[k])) / (grid[k + 1] - grid[k]) * (vals[k + 1] - vals[k]);
            }
        }
        vals[lo] + (x - jc(grid[lo])) / (grid[hi] - grid[lo]) * (vals[hi] - vals[lo])
    };
    if point {
        return Ok(point_value(target));
    }
    let a = target - jc(cell_half);
    let b = target + jc(cell_half);
    if a.val < grid[0] - pad || b.val > *grid.last().unwrap() + pad {
        return Err(invalid(
            "VWAP projection query outside prepared chart envelope",
        ));
    }
    for knot in &grid[1..grid.len() - 1] {
        if ((a.val - *knot).abs() <= 32.0 * f64::EPSILON * (1.0 + a.val.abs())
            || (b.val - *knot).abs() <= 32.0 * f64::EPSILON * (1.0 + b.val.abs()))
            && target.d.iter().any(|d| *d != 0.0)
        {
            let Some(k) = grid.iter().position(|x| *x == *knot) else {
                continue;
            };
            let left = (vals[k].val - vals[k - 1].val) / (grid[k] - grid[k - 1]);
            let right = (vals[k + 1].val - vals[k].val) / (grid[k + 1] - grid[k]);
            if (left - right).abs() > 1e-10 * (1.0 + left.abs() + right.abs()) {
                eb.mark(target);
            }
        }
    }
    let mut cuts = vec![a];
    cuts.extend(
        grid[1..grid.len() - 1]
            .iter()
            .filter(|x| **x > a.val && **x < b.val)
            .map(|x| jc(*x)),
    );
    cuts.push(b);
    cuts.sort_by(|x, y| x.val.total_cmp(&y.val));
    let mut integral = jc(0.0);
    for pair in cuts.windows(2) {
        let left_x = pair[0];
        let right_x = pair[1];
        let mid = 0.5 * (left_x.val + right_x.val);
        let hi = grid.partition_point(|x| *x < mid).clamp(1, grid.len() - 1);
        let lo = hi - 1;
        let slope = (vals[hi] - vals[lo]) / (grid[hi] - grid[lo]);
        let l = left_x - jc(grid[lo]);
        let r = right_x - jc(grid[lo]);
        integral += vals[lo] * (right_x - left_x) + slope * (r * r - l * l) * 0.5;
    }
    Ok(integral / (2.0 * cell_half))
}

fn approval_jet(
    fixing: &CbVwapRollingResetFixing<'_>,
    index: usize,
    request: &[CbVwapRollingResetRiskParameter],
) -> VwapJet {
    match fixing.approval {
        CbVwapRollingResetApproval::Deterministic { approved } => jc(f64::from(approved)),
        CbVwapRollingResetApproval::ExogenousProbability { probability } => seed_param(
            probability,
            CbVwapRollingResetRiskParameter::ApprovalProbability { fixing: index },
            request,
        ),
    }
}

fn reset_price_for_floor(
    problem: &CbVwapRollingResetProblem<'_>,
    fixing_index: usize,
    floor: VwapJet,
    current: VwapJet,
    initial_price: VwapJet,
    eb: &EbContext<'_>,
    request: &[CbVwapRollingResetRiskParameter],
) -> Result<Option<VwapJet>, CbPricingError> {
    let fixing = &problem.fixings[fixing_index];
    let reset = problem
        .contract
        .spec
        .spec
        .resets
        .get(fixing.reset_index)
        .ok_or_else(|| invalid("VWAP reset index out of range"))?;
    let mut lower = max_tie(eb, floor, jc(reset.lower_bound.max(0.0)));
    if let Some(ratio) = reset.floor_ratio {
        lower = max_tie(eb, lower, initial_price * ratio);
    }
    let candidate = match fixing.candidate {
        CbVwapRollingResetCandidate::AtFloor => lower,
        CbVwapRollingResetCandidate::FractionOfCurrent { fraction } => {
            current
                * seed_param(
                    fraction,
                    CbVwapRollingResetRiskParameter::CandidateFraction {
                        fixing: fixing_index,
                    },
                    request,
                )
        }
    };
    let cap = reset
        .upper_bound
        .map_or(current, |ub| min_tie(eb, current, jc(ub)));
    let tol = 1e-12 * (1.0 + cap.val.abs());
    if lower.val > cap.val + tol {
        return Ok(None);
    }
    let mut rounded = min_tie(eb, max_tie(eb, candidate, lower), cap);
    if let CbVwapRollingResetRounding::CeilingTick { tick_size } = fixing.rounding {
        let q = rounded.val / tick_size;
        if (q - q.round()).abs() <= 1e-10 && rounded.d.iter().any(|x| *x != 0.0) {
            eb.mark(rounded);
            // A tangent request must not change the primary value.  The
            // shadow side only selects a deterministic one-sided slope; the
            // ceiling projection itself is always the mathematical ceiling.
            rounded = jc(q.ceil() * tick_size);
        } else {
            rounded = jc(q.ceil() * tick_size);
        }
    }
    if rounded.val > cap.val + tol {
        return Ok(None);
    }
    Ok(Some(rounded))
}

struct ChartFloorContext<'a> {
    fixing: &'a CbVwapRollingResetFixing<'a>,
    prepared: &'a PreparedFixing,
    request: &'a [CbVwapRollingResetRiskParameter],
    fixing_index: usize,
    eb: &'a EbContext<'a>,
}

fn chart_floor(
    context: ChartFloorContext<'_>,
    u: VwapJet,
    l: VwapJet,
    volume20: VwapJet,
    volume1: VwapJet,
) -> VwapJet {
    let v20 = (u + l) / volume20;
    let v1 = l / volume1;
    let contractual = seed_param(
        context.fixing.contractual_price_floor,
        CbVwapRollingResetRiskParameter::ContractualPriceFloor {
            fixing: context.fixing_index,
        },
        context.request,
    );
    let audited = seed_param(
        context.fixing.audited_bps,
        CbVwapRollingResetRiskParameter::AuditedBps {
            fixing: context.fixing_index,
        },
        context.request,
    );
    debug_assert!(context.prepared.floor_min <= context.prepared.floor_max);
    max_tie(
        context.eb,
        max_tie(context.eb, v20, v1),
        max_tie(context.eb, contractual, audited),
    )
}

fn parameter_status(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    parameter: CbVwapRollingResetRiskParameter,
) -> Result<DeliveryDerivativeStatus, CbPricingError> {
    let index = match parameter {
        CbVwapRollingResetRiskParameter::AuditedBps { fixing }
        | CbVwapRollingResetRiskParameter::ContractualPriceFloor { fixing }
        | CbVwapRollingResetRiskParameter::CandidateFraction { fixing }
        | CbVwapRollingResetRiskParameter::ApprovalProbability { fixing }
        | CbVwapRollingResetRiskParameter::RealizedTurnover { fixing, .. }
        | CbVwapRollingResetRiskParameter::RealizedVolume { fixing, .. }
        | CbVwapRollingResetRiskParameter::FutureVolumeScale { fixing, .. } => Some(fixing),
        _ => None,
    };
    for (k, fixing) in problem.fixings.iter().enumerate() {
        if index.is_some_and(|x| x != k) {
            continue;
        }
        // A deterministically rejected fixing never reaches the reset
        // election.  Its prepared floor/rounding topology therefore cannot
        // make a requested lane nondifferentiable.
        if matches!(
            fixing.approval,
            CbVwapRollingResetApproval::Deterministic { approved: false }
        ) {
            continue;
        }
        let p = &prepared.fixings[k];
        let components = [
            p.floor_min,
            fixing.contractual_price_floor,
            fixing.audited_bps,
        ];
        let max = components.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let tol = 1e-10 * (1.0 + max.abs());
        if let CbVwapRollingResetRounding::CeilingTick { tick_size } = fixing.rounding {
            let q = max / tick_size;
            if (q - q.round()).abs() <= 1e-10 {
                return Ok(DeliveryDerivativeStatus::InterpolationKnot);
            }
        }
        if matches!(
            parameter,
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot)
        ) {
            let spot = if problem.market.spot == 0.0 {
                prepared.numerics.positive_spot_bounds.0
            } else {
                problem.market.spot
            };
            if prepared.spots.iter().any(|x| (spot - *x).abs() <= tol) {
                return Ok(DeliveryDerivativeStatus::InterpolationKnot);
            }
        }
    }
    Ok(DeliveryDerivativeStatus::SmoothBranch)
}

fn fixing_is_active(fixing: &CbVwapRollingResetFixing<'_>) -> bool {
    !matches!(
        fixing.approval,
        CbVwapRollingResetApproval::Deterministic { approved: false }
    )
}

fn active_fixing_indices(problem: &CbVwapRollingResetProblem<'_>) -> Vec<usize> {
    problem
        .fixings
        .iter()
        .enumerate()
        .filter_map(|(index, fixing)| fixing_is_active(fixing).then_some(index))
        .collect()
}

fn active_reset_indices(
    problem: &CbVwapRollingResetProblem<'_>,
    active_indices: &[usize],
) -> BTreeSet<usize> {
    active_indices
        .iter()
        .filter_map(|index| problem.fixings.get(*index).map(|f| f.reset_index))
        .collect()
}

fn reset_only_date(
    contract: &ResolvedConvertibleBond,
    date: Date,
    active_resets: &BTreeSet<usize>,
) -> bool {
    let events = contract.events_on(date);
    !events.is_empty()
        && events.iter().all(|event| {
            matches!(event.kind, EventKind::Reset { .. })
                && crate::resolve::clause_owner(contract, event)
                    .ok()
                    .is_some_and(|owner| {
                        matches!(owner, crate::resolve::ClauseOwner::Reset(index) if !active_resets.contains(&index))
                    })
        })
}

fn filter_legal_for_active_resets(
    legal: LegalLayers,
    active_resets: &BTreeSet<usize>,
) -> LegalLayers {
    let old_initial = legal.initial;
    let mut filtered = LegalLayers {
        triggers: Vec::new(),
        count: 1,
        initial: 0,
    };
    for mut layer in legal.triggers {
        let keep = match layer.owner {
            crate::resolve::ClauseOwner::Reset(index) => active_resets.contains(&index),
            _ => true,
        };
        if !keep {
            continue;
        }
        // Project the original mixed-radix seed onto the retained layers.
        // This preserves historical trigger state while removing rejected
        // reset dimensions from every history row.
        let state = (old_initial / layer.stride) % layer.space.state_count;
        layer.stride = filtered.count;
        filtered.initial = filtered
            .initial
            .saturating_add(layer.stride.saturating_mul(state));
        filtered.count = filtered.count.saturating_mul(layer.space.state_count);
        filtered.triggers.push(layer);
    }
    filtered
}

struct EbParts<'a> {
    market: ConvertibleMarketSnapshot,
    model: EbTwoNameJumpModel,
    pending: EbTwoNameDeliveryPolicy,
    numerics: EbTwoNamePideConfig,
    legal: LegalLayers,
    erisk: Vec<EbTwoNameRiskParameter>,
    law: JumpLaw,
    maps: BTreeMap<Date, Vec<CorporateAction>>,
    times: Vec<f64>,
    projection_times: Vec<f64>,
    claims: Vec<(String, NoticeClaim)>,
    _marker: std::marker::PhantomData<&'a ()>,
}

fn make_eb_parts<'a>(
    problem: &'a CbVwapRollingResetProblem<'a>,
    prepared: &'a PreparedCbVwapRollingReset,
    request: &'a [CbVwapRollingResetRiskParameter],
) -> Result<EbParts<'a>, CbPricingError> {
    let mut market = problem.market.clone();
    if market.spot == 0.0 {
        market.spot = prepared.numerics.positive_spot_bounds.0;
        if let Some(surface) = &mut market.equity_surface {
            surface.spot = market.spot;
        }
    }
    let cfg = &prepared.numerics.pide;
    let state_budget = cfg
        .max_legal_states
        .min(cfg.afv.max_working_cells / (prepared.spots.len() * 4 * 33).max(1));
    if state_budget == 0 {
        return Err(limit("VWAP legal-state storage"));
    }
    let active_indices = active_fixing_indices(problem);
    let active_resets = active_reset_indices(problem, &active_indices);
    let legal = filter_legal_for_active_resets(
        super::rolling_delivery::legal(problem.contract, state_budget)?,
        &active_resets,
    );
    // With a live call/put DFA the canonical business-day grid already
    // contains every observation date.  Keep inert reset dates in that case
    // so weekend event partitions match the rolling delivery engine.
    let preserve_inactive_reset_dates = legal
        .triggers
        .iter()
        .any(|layer| !matches!(layer.owner, crate::resolve::ClauseOwner::Reset(_)));
    for parameter in request {
        if matches!(
            parameter,
            CbVwapRollingResetRiskParameter::Rolling(
                CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(i)
            ) if *i >= legal.triggers.len()
        ) {
            return Err(invalid("rolling threshold owner index out of bounds"));
        }
    }
    let mut directions = Vec::new();
    let mut erisk = Vec::with_capacity(request.len());
    let mut transport_lanes = Vec::new();
    for (lane, parameter) in request.iter().enumerate() {
        use CbRollingDeliveryRiskParameter as R;
        use EbTwoNameRiskParameter as E;
        let (risk, direction) = match *parameter {
            CbVwapRollingResetRiskParameter::Rolling(R::Spot) => (E::Spot, None),
            CbVwapRollingResetRiskParameter::Rolling(R::PendingRecovery) => (
                E::PendingCashRecovery,
                Some(DeliveryDirection::PendingRecovery),
            ),
            CbVwapRollingResetRiskParameter::Rolling(R::LiquidityOas) => {
                (E::LiquidityOas, Some(DeliveryDirection::LiquidityOas))
            }
            CbVwapRollingResetRiskParameter::Rolling(R::PendingBorrow) => (
                E::PendingBorrow,
                Some(DeliveryDirection::PendingBorrowShift),
            ),
            CbVwapRollingResetRiskParameter::Rolling(R::Market(m)) => {
                let risk = match m {
                    JumpRiskParameter::FlatVolatility => E::FlatVolatility,
                    JumpRiskParameter::ParallelRate => E::ParallelRate,
                    JumpRiskParameter::ParallelBorrow => E::Carry,
                    JumpRiskParameter::Recovery => E::LiveCashRecovery,
                    JumpRiskParameter::JumpIntensity => E::JumpIntensity,
                    JumpRiskParameter::MertonMean => E::MertonMean,
                    JumpRiskParameter::MertonStdDev => E::MertonStdDev,
                    JumpRiskParameter::KouUpProbability => E::KouUpProbability,
                    JumpRiskParameter::KouUpDecay => E::KouUpDecay,
                    JumpRiskParameter::KouDownDecay => E::KouDownDecay,
                    _ => E::CommonIntensityPillar(usize::MAX),
                };
                (risk, Some(DeliveryDirection::Market(m)))
            }
            _ => (E::CommonIntensityPillar(usize::MAX), None),
        };
        if let Some(direction) = direction {
            directions.push(direction);
            transport_lanes.push(lane);
        }
        erisk.push(risk);
    }
    let pide = *cfg;
    let mut law = delivery_law(
        problem.jumps.unwrap_or(CcbJumpModel::Merton {
            lambda: 0.0,
            mu_j: 0.0,
            sigma_j: 0.0,
        }),
        &market,
        &pide,
        problem.delivery,
        &directions,
        problem.spreads,
        None,
    )?;
    law.scatter_lanes(&transport_lanes, request.len());
    let (end_times, issuer_only) = problem
        .market
        .credit_curve
        .as_ref()
        .map_or((vec![1.0], vec![0.0]), |c| {
            (c.pillar_times.clone(), c.hazard_rates.clone())
        });
    let model = EbTwoNameJumpModel {
        intensities: EbMarkedIntensityCurve {
            underlying_only: vec![0.0; end_times.len()],
            common: vec![0.0; end_times.len()],
            end_times,
            issuer_only,
        },
        issuer_only_stock_loss: 1.0,
        nondefault_jumps: problem.jumps,
        live_default: EbLiveDefaultSettlement::CashFractionOfPrincipal {
            recovery: market
                .credit_recovery
                .unwrap_or(problem.contract.spec.spec.default_terms.recovery_rate),
        },
    };
    let pending = EbTwoNameDeliveryPolicy {
        issuer_default: match problem.delivery.default_settlement {
            PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(recovery) => {
                EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery }
            }
            _ => EbPendingIssuerDefault::CashFractionOfFrozenElectionValue { recovery: 0.0 },
        },
        dividend_entitlement: problem.delivery.dividend_entitlement,
        adjust_elected_shares_for_corporate_actions: problem
            .delivery
            .adjust_elected_shares_for_corporate_actions,
    };
    let maturity = problem.contract.calendar.adjust(
        problem.contract.spec.spec.maturity_date,
        ql_time::BusinessDayConvention::Following,
    )?;
    if problem
        .fixings
        .iter()
        .any(|fixing| fixing.effective_date > maturity)
    {
        return Err(invalid("VWAP fixing effective date exceeds maturity"));
    }
    let horizon = (maturity - problem.contract.valuation_date) as f64 / 365.0;
    let eb_numerics = EbTwoNamePideConfig {
        spot_nodes: cfg.afv.spot_nodes,
        log_half_width: 1.0,
        time_steps_per_year: (cfg.afv.time_steps as f64 / horizon.max(1.0 / 365.0)).ceil() as usize,
        jump_nodes: pide.jump_nodes,
        jump_tail_tolerance: pide.jump_tail_tolerance,
        poisson_tail_tolerance: prepared.numerics.poisson_tail_tolerance,
        max_uniformization_terms: prepared.numerics.max_uniformization_terms,
        max_legal_states: cfg.max_legal_states,
        max_working_cells: cfg.afv.max_working_cells,
        max_transport_work: cfg.max_jump_work,
        smoothing_width: 0.0,
        validate_refinement: false,
    };
    let mut claims = Vec::new();
    let mut end = maturity;
    for event in &problem.contract.event_book.events {
        if pending_default_date(problem.contract)?.is_some_and(|d| event.date >= d) {
            continue;
        }
        let (days, price, put) = match &event.kind {
            EventKind::IssuerCall {
                notice_days, price, ..
            } => (*notice_days, *price, false),
            EventKind::HolderPut { price, .. } => {
                let owner = crate::resolve::clause_owner(problem.contract, event)?;
                let crate::resolve::ClauseOwner::Put(i) = owner else {
                    return Err(invalid("invalid put owner"));
                };
                (
                    problem.contract.spec.spec.holder_puts[i].notice_days,
                    *price,
                    true,
                )
            }
            _ => continue,
        };
        if days == 0
            && (put || !problem.clauses.conversion_at_call_deadline)
            && !problem
                .clauses
                .resolved_deadlines
                .iter()
                .any(|(id, _)| id == &event.source_id)
        {
            continue;
        }
        let deadline = notice_deadline(problem.contract, event, days, problem.clauses)?;
        end = end.max(deadline);
        let claim = NoticeClaim {
            start: event.date,
            end: deadline,
            price,
            put,
        };
        if claim.end > claim.start
            && problem.clauses.resets_during_notice
            && problem.fixings.iter().any(|fixing| {
                fixing.effective_date > claim.start && fixing.effective_date <= claim.end
            })
        {
            return Err(CbPricingError::UnsupportedClause(
                "VWAP reset inside deferred notice period".into(),
            ));
        }
        claims.push((event.source_id.clone(), claim));
    }
    let mut maps = delivery_passive_maps(
        problem.contract,
        &market,
        problem.contract.valuation_date,
        end,
    )?;
    if !preserve_inactive_reset_dates {
        maps.retain(|date, _| !reset_only_date(problem.contract, *date, &active_resets));
    }
    let mut projection_times = vec![0.0, horizon];
    let nt = cfg.afv.time_steps.max(8);
    for j in 1..nt {
        projection_times.push(horizon * j as f64 / nt as f64);
    }
    for (index, time) in problem
        .contract
        .event_grid
        .times
        .iter()
        .copied()
        .enumerate()
    {
        if !(0.0..=horizon).contains(&time) {
            continue;
        }
        if preserve_inactive_reset_dates
            || problem
                .contract
                .event_grid
                .dates
                .get(index)
                .is_none_or(|date| !reset_only_date(problem.contract, *date, &active_resets))
        {
            projection_times.push(time);
        }
    }
    projection_times.extend(market.curve_knot_times(horizon));
    projection_times.extend(crate::afv::conversion_grid_times(problem.contract, horizon));
    projection_times.extend(
        maps.keys()
            .map(|d| (*d - problem.contract.valuation_date) as f64 / 365.0),
    );
    projection_times.extend(
        problem
            .contract
            .event_book
            .events
            .iter()
            .filter_map(|event| {
                (preserve_inactive_reset_dates
                    || !reset_only_date(problem.contract, event.date, &active_resets))
                .then_some((event.date - problem.contract.valuation_date) as f64 / 365.0)
            }),
    );
    for day in 1..=(end - problem.contract.valuation_date) {
        let date = problem.contract.valuation_date.add_days(day);
        if (effective_conversion_lag(problem.contract)? > 0 || !legal.triggers.is_empty())
            && problem.contract.calendar.is_business_day(date)?
        {
            projection_times.push(day as f64 / 365.0);
        }
    }
    projection_times.extend(
        claims
            .iter()
            .map(|(_, claim)| (claim.end - problem.contract.valuation_date) as f64 / 365.0),
    );
    projection_times.extend(active_indices.iter().flat_map(|index| {
        let fixing = &problem.fixings[*index];
        [
            (fixing.effective_date - problem.contract.valuation_date) as f64 / 365.0,
            (fixing_date(fixing.anchor) - problem.contract.valuation_date) as f64 / 365.0,
        ]
    }));
    projection_times.extend(
        model
            .intensities
            .end_times
            .iter()
            .copied()
            .filter(|t| *t >= 0.0 && *t <= horizon),
    );
    projection_times.sort_by(f64::total_cmp);
    projection_times.dedup();
    let projection_times = law.refine_times(
        &projection_times,
        prepared.spots.len(),
        cfg.afv.max_working_cells,
    )?;
    let substeps =
        crate::afv::pde_substeps(problem.contract, &market, &projection_times, cfg.afv.scheme);
    let mut times = projection_times.clone();
    times.extend(substeps.iter().flat_map(|step| [step.left, step.right]));
    times.sort_by(f64::total_cmp);
    times.dedup();
    Ok(EbParts {
        market,
        model,
        pending,
        numerics: eb_numerics,
        legal,
        erisk,
        law,
        maps,
        times,
        projection_times,
        claims,
        _marker: std::marker::PhantomData,
    })
}

fn current_conversion_seed(
    eb: &EbContext<'_>,
    contract: &ResolvedConvertibleBond,
    request: &[CbVwapRollingResetRiskParameter],
    reference_spot: f64,
) -> VwapJet {
    let p = contract.spec.spec.conversion.initial_price;
    let mut x = seed_param(
        p,
        CbVwapRollingResetRiskParameter::InitialConversionPrice,
        request,
    );
    let mut scalar = p;
    let mut actions = contract
        .spec
        .spec
        .corporate_actions
        .iter()
        .filter(|action| action.date() <= contract.valuation_date)
        .collect::<Vec<_>>();
    actions.sort_by(|a, b| {
        a.date()
            .cmp(&b.date())
            .then(a.canonical_rank().cmp(&b.canonical_rank()))
            .then(a.source_id().cmp(b.source_id()))
    });
    let had_actions = !actions.is_empty();
    for action in actions {
        let mut ratio = 1.0;
        crate::state::apply_corporate_action_terms_with_spot(
            &contract.spec,
            &mut scalar,
            &mut ratio,
            action,
            Some(reference_spot),
        );
        x = action_adjusted_strike(
            eb,
            contract,
            request,
            x,
            action,
            market_spot_jet(eb, request),
        );
    }
    if contract.state.conversion_price != scalar {
        // Historical non-action resets are already resolved in state.  Keep
        // their primal value but preserve the branch derivative convention.
        scalar = contract.state.conversion_price;
        if !had_actions && (scalar - p).abs() > 1e-12 * (1.0 + p.abs()) {
            x.d = [0.0; 32];
        }
    }
    x.val = scalar;
    x
}

pub(crate) fn is_nominal_ratio(contract: &ResolvedConvertibleBond) -> bool {
    let spec = &contract.spec.spec;
    spec.conversion.initial_ratio == spec.face_per_unit / spec.conversion.initial_price
        || (|| {
            let (rn, rd) = crate::state::decimal_ratio(spec.conversion.initial_ratio)?;
            let (kn, kd) = crate::state::decimal_ratio(spec.conversion.initial_price)?;
            let (fn_, fd) = crate::state::decimal_ratio(spec.face_per_unit)?;
            Some(rn.checked_mul(kn)?.checked_mul(fd)? == fn_.checked_mul(rd)?.checked_mul(kd)?)
        })()
        .unwrap_or(false)
}

fn ratio_multiplier_jet(
    contract: &ResolvedConvertibleBond,
    request: &[CbVwapRollingResetRiskParameter],
) -> VwapJet {
    if is_nominal_ratio(contract) {
        jc(1.0)
    } else {
        initial_price_seed(contract, request)
            * (contract.spec.spec.conversion.initial_ratio / contract.spec.spec.face_per_unit)
    }
}

fn reset_trigger_active(
    contract: &ResolvedConvertibleBond,
    legal: &LegalLayers,
    history: usize,
    reset_index: usize,
) -> bool {
    let Some(reset) = contract.spec.spec.resets.get(reset_index) else {
        return false;
    };
    let Some(rule) = reset.trigger else {
        return true;
    };
    legal
        .triggers
        .iter()
        .find(|layer| layer.owner == crate::resolve::ClauseOwner::Reset(reset_index))
        .is_some_and(|layer| {
            layer.active((history / layer.stride) % layer.space.state_count)
                && rule.threshold.is_finite()
        })
}

fn copy_basis(value: &EbBasis) -> EbBasis {
    EbBasis {
        share: value.share.clone(),
        share_cash: value.share_cash.clone(),
        cash: value.cash.clone(),
        recovery: value.recovery.clone(),
    }
}

/// Accrued conversion cash at an arbitrary election date.  Resolved coupon
/// amounts are often amortisation-scaled; reconstruct the full-face amount
/// before applying the date's remaining-principal factor so the scaling is
/// performed exactly once.  Ex-coupon dates remove the entitlement.
fn date_aware_conversion_accrued_cash(
    contract: &ResolvedConvertibleBond,
    date: Date,
    units: f64,
) -> f64 {
    if !units.is_finite() || units < 0.0 {
        return f64::NAN;
    }
    let remaining_principal = contract
        .outstanding_principal_after_events_at((date - contract.valuation_date) as f64 / 365.0);
    if !remaining_principal.is_finite() || remaining_principal <= 0.0 {
        return 0.0;
    }
    let face = contract.spec.spec.face_per_unit;
    if !face.is_finite() || face <= 0.0 {
        return f64::NAN;
    }
    let mut full_face_accrued = 0.0;
    for coupon in &contract.coupons {
        if date <= coupon.accrual_start
            || date >= coupon.payment_date
            || coupon.ex_coupon_date.is_some_and(|ex| date >= ex)
        {
            continue;
        }
        let Some(amount) = coupon.amount else {
            continue;
        };
        let payment_principal = contract.outstanding_principal_after_events_at(
            (coupon.payment_date - contract.valuation_date) as f64 / 365.0,
        );
        if !payment_principal.is_finite() || payment_principal <= 0.0 {
            continue;
        }
        let full_amount = amount * face / payment_principal;
        let full_coupon = crate::cashflows::ResolvedCoupon {
            amount: Some(full_amount),
            ..*coupon
        };
        full_face_accrued += crate::cashflows::accrued_interest(&full_coupon, date, face).amount;
    }
    units * (remaining_principal / face) * full_face_accrued
}

fn election_basis(
    eb: &EbContext<'_>,
    cache: &mut BTreeMap<(Date, Date), EbBasis>,
    date: Date,
    strike: VwapJet,
    contract: &ResolvedConvertibleBond,
    forced: bool,
    request: &[CbVwapRollingResetRiskParameter],
) -> Result<(ResolvedConversionDelivery, EbBasis), CbPricingError> {
    let ratio_multiplier = ratio_multiplier_jet(contract, request);
    let principal = contract
        .outstanding_principal_after_events_at((date - contract.valuation_date) as f64 / 365.0);
    let ratio = principal * ratio_multiplier.val / strike.val;
    let delivery_result = resolve_delivery_election(
        contract,
        date,
        1.0,
        eb.market.spot,
        &eb.pending_policy(),
        forced,
        Some((strike.val, ratio)),
    );
    let delivery = match delivery_result {
        Ok(delivery) => delivery,
        Err(CbPricingError::UnsupportedClause(ref message))
            if message.contains("future accrued conversion cash") =>
        {
            let (shares, residual) =
                crate::resolve::conversion_entitlement(contract, date, 1.0, strike.val)?;
            let lag = effective_conversion_lag(contract)?;
            let adjusted = contract
                .calendar
                .adjust(date, ql_time::BusinessDayConvention::Following)?;
            let settlement_date = if lag == 0 {
                date
            } else {
                contract.calendar.advance_business_days(adjusted, lag)?
            };
            let accrued = date_aware_conversion_accrued_cash(contract, date, 1.0);
            ResolvedConversionDelivery {
                election_date: date,
                settlement_date,
                shares,
                fixed_cash: residual + accrued,
                election_value_for_recovery: shares * eb.market.spot + residual + accrued,
            }
        }
        Err(error) => return Err(error),
    };
    let key = (date, delivery.settlement_date);
    let basis = if let Some(value) = cache.get(&key) {
        copy_basis(value)
    } else {
        let value = eb.pending(date, delivery.settlement_date)?;
        cache.insert(key, copy_basis(&value));
        value
    };
    Ok((delivery, basis))
}

fn choose_pair_hard(
    eb: &EbContext<'_>,
    a: VwapJet,
    ab: VwapJet,
    b: VwapJet,
    bb: VwapJet,
    maximum: bool,
) -> (VwapJet, VwapJet) {
    if (a.val - b.val).abs() <= 8.0 * f64::EPSILON * (1.0 + a.val.abs())
        && (a.d != b.d || ab.d != bb.d)
        && eb.reverse_exercise_tie(a, ab, b, bb)
    {
        return (b, bb);
    }
    if (b.val > a.val) == maximum && a.val != b.val {
        (b, bb)
    } else {
        (a, ab)
    }
}

fn conversion_delivery_terms(
    eb: &EbContext<'_>,
    contract: &ResolvedConvertibleBond,
    date: Date,
    strike: VwapJet,
    delivery: &ResolvedConversionDelivery,
    request: &[CbVwapRollingResetRiskParameter],
) -> (VwapJet, VwapJet) {
    let ratio_multiplier = ratio_multiplier_jet(contract, request);
    let principal = contract
        .outstanding_principal_after_events_at((date - contract.valuation_date) as f64 / 365.0);
    let claim_jet = ratio_multiplier * principal;
    let q_val = claim_jet.val / strike.val;
    let q_round = q_val.round();
    let knot_jet = claim_jet - strike * q_round;
    let knot_tol = 64.0 * f64::EPSILON * (1.0 + claim_jet.val.abs() + (q_round * strike.val).abs());
    let at_integer = q_round >= 0.0
        && (q_val - q_round).abs() <= 1e-10 * (1.0 + q_val.abs())
        && knot_jet.d[..request.len()]
            .iter()
            .any(|d| d.abs() > knot_tol);
    if at_integer {
        eb.mark(knot_jet);
    }
    let accrued = if contract.spec.spec.conversion.accrued_interest
        || contract
            .spec
            .spec
            .conversion_settlement
            .accrued_interest_on_conversion
    {
        date_aware_conversion_accrued_cash(contract, date, 1.0)
    } else {
        0.0
    };
    if contract.spec.spec.conversion.fractional_cash_in_lieu {
        if at_integer && eb.left.get() {
            let left_shares = (q_round - 1.0).max(0.0);
            (
                jc(left_shares),
                jc(accrued) + claim_jet - strike * left_shares,
            )
        } else if at_integer {
            (jc(q_round), jc(accrued) + claim_jet - strike * q_round)
        } else {
            (
                jc(delivery.shares),
                jc(delivery.fixed_cash) + (claim_jet - jc(claim_jet.val))
                    - (strike - jc(strike.val)) * delivery.shares,
            )
        }
    } else if at_integer && eb.left.get() {
        (jc((q_round - 1.0).max(0.0)), jc(accrued))
    } else {
        (jc(delivery.shares), jc(delivery.fixed_cash))
    }
}

struct HistEventContext<'a> {
    problem: &'a CbVwapRollingResetProblem<'a>,
    legal: &'a LegalLayers,
    request: &'a [CbVwapRollingResetRiskParameter],
    maps: &'a BTreeMap<Date, Vec<CorporateAction>>,
    projection_times: &'a [f64],
    times: &'a [f64],
    projection: CbVwapRollingProjection,
    notice: Option<&'a NoticeClaim>,
    notice_index: Option<usize>,
    notices: &'a BTreeMap<String, (HistGrid, HistGrid)>,
}

fn notice_grids<'a>(
    context: &'a HistEventContext<'_>,
    source_id: &str,
) -> Option<&'a (HistGrid, HistGrid)> {
    context
        .notice_index
        .and_then(|index| context.notices.get(&format!("{source_id}#{index}")))
        .or_else(|| context.notices.get(source_id))
}

#[allow(clippy::too_many_arguments)]
fn history_destination(
    contract: &ResolvedConvertibleBond,
    legal: &LegalLayers,
    history: usize,
    date: Date,
    spot: f64,
    strike: f64,
    status: crate::state::ObservationStatus,
    override_bit: Option<(usize, bool)>,
) -> Result<usize, CbPricingError> {
    let mut observed = history;
    if date == contract.valuation_date || !contract.calendar.is_business_day(date)? {
        return Ok(observed);
    }
    for (owner, layer) in legal.triggers.iter().enumerate() {
        let old = history / layer.stride % layer.space.state_count;
        let bit = if override_bit.is_some_and(|(i, _)| i == owner) {
            override_bit.unwrap().1
        } else {
            layer.space.rule.qualifies(spot, strike)
        };
        let new = if date >= layer.start
            && date <= layer.end
            && layer.protection.is_none_or(|p| date > p)
            && !layer.waivers.iter().any(|(a, b)| date >= *a && date <= *b)
        {
            if let Some(q) = layer.quotient.as_ref() {
                q.observation(old, bit, status, layer.space.rule.missing_policy)?
            } else {
                layer.space.transition(old, bit)
            }
        } else {
            old
        };
        observed = observed - old * layer.stride + new * layer.stride;
    }
    Ok(observed)
}

#[allow(clippy::too_many_arguments)]
fn conversion_election_hist(
    eb: &EbContext<'_>,
    legal: &LegalLayers,
    cache: &mut BTreeMap<(Date, Date), EbBasis>,
    contract: &ResolvedConvertibleBond,
    date: Date,
    strike: VwapJet,
    forced: bool,
    request: &[CbVwapRollingResetRiskParameter],
) -> Result<(HistGrid, HistGrid), CbPricingError> {
    let (delivery, basis) = election_basis(eb, cache, date, strike, contract, forced, request)?;
    let (shares, fixed_cash) =
        conversion_delivery_terms(eb, contract, date, strike, &delivery, request);
    let n = eb.spots.len();
    let mut values = vec![vec![jc(0.0); 4 * n]; legal.count];
    let mut cash = values.clone();
    for history in 0..legal.count {
        for i in 0..4 * n {
            let state = i / n;
            if state != 0 && state != 2 {
                continue;
            }
            let spot = if state == 0 { eb.stock(i % n) } else { jc(0.0) };
            let election = spot * shares + fixed_cash;
            let fixed = basis.cash[i] * fixed_cash + basis.recovery[i] * election;
            values[history][i] = basis.share[i] * shares + fixed;
            cash[history][i] = basis.share_cash[i] * shares + fixed;
        }
    }
    Ok((values, cash))
}

fn trigger_barriers(
    legal: &LegalLayers,
    request: &[CbVwapRollingResetRiskParameter],
    date: Date,
    strike: VwapJet,
    status: crate::state::ObservationStatus,
) -> Vec<(usize, VwapJet)> {
    if !matches!(
        status,
        crate::state::ObservationStatus::Traded | crate::state::ObservationStatus::LimitHit
    ) {
        return Vec::new();
    }
    legal
        .triggers
        .iter()
        .enumerate()
        .filter(|(_, layer)| {
            date >= layer.start
                && date <= layer.end
                && layer.protection.is_none_or(|p| date > p)
                && !layer.waivers.iter().any(|(a, b)| date >= *a && date <= *b)
        })
        .map(|(owner, layer)| {
            let alpha = seed_param(
                layer.space.rule.threshold,
                CbVwapRollingResetRiskParameter::Rolling(
                    CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(owner),
                ),
                request,
            );
            (owner, alpha * strike)
        })
        .collect()
}

fn hist_integral(
    eb: &EbContext<'_>,
    row: &[VwapJet],
    state: usize,
    a: VwapJet,
    b: VwapJet,
) -> VwapJet {
    let n = eb.spots.len();
    let mut cuts = vec![a];
    cuts.extend(
        eb.spots
            .iter()
            .filter(|s| **s > a.val && **s < b.val)
            .map(|s| jc(*s)),
    );
    cuts.push(b);
    let mut out = jc(0.0);
    for w in cuts.windows(2) {
        let mid = 0.5 * (w[0].val + w[1].val);
        let hi = eb.spots.partition_point(|s| *s < mid).clamp(1, n - 1);
        let lo = hi - 1;
        let slope = (row[state * n + hi] - row[state * n + lo]) / (eb.spots[hi] - eb.spots[lo]);
        let l = w[0] - eb.stock(lo);
        let r = w[1] - eb.stock(lo);
        out += row[state * n + lo] * (w[1] - w[0]) + slope * (r * r - l * l) * 0.5;
    }
    out
}

fn market_spot_jet(eb: &EbContext<'_>, request: &[CbVwapRollingResetRiskParameter]) -> VwapJet {
    let mut spot = jc(eb.market.spot);
    for (lane, parameter) in request.iter().enumerate() {
        if matches!(
            parameter,
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot)
        ) {
            spot.d[lane] = 1.0;
        }
    }
    spot
}

fn action_adjusted_strike(
    eb: &EbContext<'_>,
    contract: &ResolvedConvertibleBond,
    request: &[CbVwapRollingResetRiskParameter],
    strike: VwapJet,
    action: &CorporateAction,
    reference_spot: VwapJet,
) -> VwapJet {
    if matches!(action, CorporateAction::PartialRedemption { .. }) {
        return strike;
    }
    let mut price = strike.val;
    let mut ratio = 1.0;
    crate::state::apply_corporate_action_terms_with_spot(
        &contract.spec,
        &mut price,
        &mut ratio,
        action,
        Some(reference_spot.val),
    );
    let derivative = match action {
        CorporateAction::Dividend {
            amount_per_share, ..
        } if matches!(
            contract.spec.spec.instrument_class,
            crate::contract::InstrumentClass::Exchangeable
        ) && contract.spec.spec.conversion.exchangeable_dividend_rule
            == crate::contract::ExchangeableDividendRule::ProportionalSpot
            && reference_spot.val > 0.0 =>
        {
            (reference_spot.val - *amount_per_share).max(0.0) / reference_spot.val
        }
        CorporateAction::Dividend { .. } => 1.0,
        CorporateAction::BonusOrSplit { factor, .. }
        | CorporateAction::CapitalReduction { factor, .. }
            if factor.is_finite() && *factor > 0.0 =>
        {
            1.0 / *factor
        }
        CorporateAction::RightsIssue { rights_ratio, .. }
            if rights_ratio.is_finite() && *rights_ratio >= 0.0 =>
        {
            1.0 / (1.0 + *rights_ratio)
        }
        CorporateAction::AdditionalIssue {
            additional_ratio, ..
        } if additional_ratio.is_finite() && *additional_ratio >= 0.0 => {
            1.0 / (1.0 + *additional_ratio)
        }
        CorporateAction::EquityDistribution {
            bonus_share_rate,
            new_share_rate,
            ..
        } if bonus_share_rate.is_finite()
            && new_share_rate.is_finite()
            && *bonus_share_rate >= 0.0
            && *new_share_rate >= 0.0 =>
        {
            1.0 / (1.0 + *bonus_share_rate + *new_share_rate)
        }
        CorporateAction::DownwardReset { .. }
            if (price - strike.val).abs() > 1e-12 * (1.0 + strike.val.abs()) =>
        {
            0.0
        }
        CorporateAction::DownwardReset { .. } => 1.0,
        _ => 1.0,
    };
    if !price.is_finite() || !derivative.is_finite() {
        return strike;
    }
    let mut out = jc(price);
    out.d = strike.d.map(|d| d * derivative);
    if matches!(action, CorporateAction::Dividend { .. })
        && matches!(
            contract.spec.spec.instrument_class,
            crate::contract::InstrumentClass::Exchangeable
        )
        && contract.spec.spec.conversion.exchangeable_dividend_rule
            == crate::contract::ExchangeableDividendRule::ProportionalSpot
        && reference_spot.val > 0.0
        && let CorporateAction::Dividend {
            amount_per_share, ..
        } = action
    {
        let spot_sensitivity =
            strike.val * *amount_per_share / (reference_spot.val * reference_spot.val);
        for (lane, derivative) in reference_spot.d.iter().enumerate() {
            out.d[lane] += spot_sensitivity * derivative;
        }
    }
    let ideal = match action {
        CorporateAction::Dividend {
            amount_per_share, ..
        } => {
            if matches!(
                contract.spec.spec.instrument_class,
                crate::contract::InstrumentClass::Exchangeable
            ) && contract.spec.spec.conversion.exchangeable_dividend_rule
                == crate::contract::ExchangeableDividendRule::ProportionalSpot
                && reference_spot.val > 0.0
            {
                strike.val * (reference_spot.val - *amount_per_share).max(0.0) / reference_spot.val
            } else {
                strike.val - *amount_per_share
            }
        }
        CorporateAction::BonusOrSplit { factor, .. }
        | CorporateAction::CapitalReduction { factor, .. } => strike.val / *factor,
        CorporateAction::RightsIssue {
            subscription_price,
            rights_ratio,
            ..
        } => (strike.val + rights_ratio * subscription_price) / (1.0 + rights_ratio),
        CorporateAction::AdditionalIssue {
            issue_price,
            additional_ratio,
            ..
        } => (strike.val + additional_ratio * issue_price) / (1.0 + additional_ratio),
        CorporateAction::EquityDistribution {
            cash_dividend_per_share,
            bonus_share_rate,
            new_share_rate,
            new_share_price,
            ..
        } => {
            (strike.val + new_share_rate * new_share_price - cash_dividend_per_share)
                / (1.0 + bonus_share_rate + new_share_rate)
        }
        _ => price,
    };
    let _ = request;
    let units = ideal
        * 10.0_f64.powi(i32::from(
            contract.spec.spec.conversion_settlement.price_decimals,
        ));
    if (units - units.floor() - 0.5).abs() <= 8.0 * f64::EPSILON * units.abs().max(1.0) {
        eb.mark(out);
    }
    jc(price)
}

fn adjusted_strike_for_actions(
    eb: &EbContext<'_>,
    contract: &ResolvedConvertibleBond,
    request: &[CbVwapRollingResetRiskParameter],
    maps: &BTreeMap<Date, Vec<CorporateAction>>,
    date: Date,
    mut strike: VwapJet,
) -> VwapJet {
    let reference_spot = market_spot_jet(eb, request);
    for action in maps.get(&date).into_iter().flatten() {
        strike = action_adjusted_strike(eb, contract, request, strike, action, reference_spot);
    }
    strike
}

#[allow(clippy::too_many_arguments)]
fn close_observation_hist(
    eb: &EbContext<'_>,
    context: &mut HistEventContext<'_>,
    diag: &mut VwapDiagnostics,
    date: Date,
    mut strike: VwapJet,
    values: &mut HistGrid,
    cash: &mut HistGrid,
) -> Result<VwapJet, CbPricingError> {
    if date <= context.problem.contract.valuation_date
        || !context.problem.contract.calendar.is_business_day(date)?
    {
        return Ok(strike);
    }
    let status = context
        .problem
        .future_sessions
        .iter()
        .find(|session| session.date == date)
        .map_or(crate::state::ObservationStatus::Traded, |session| {
            session.status
        });
    let barriers = trigger_barriers(context.legal, context.request, date, strike, status);
    eb.affine.borrow_mut().clear();
    let old = values.clone();
    let old_cash = cash.clone();
    let n = eb.spots.len();
    for history in 0..context.legal.count {
        for state in 0..4 {
            for j in 0..n {
                let i = state * n + j;
                let spot = if state < 2 { eb.stock(j) } else { jc(0.0) };
                let hard = context.projection == CbVwapRollingProjection::LinearInterp
                    || state >= 2
                    || j == 0
                    || j + 1 == n
                    || !matches!(
                        status,
                        crate::state::ObservationStatus::Traded
                            | crate::state::ObservationStatus::LimitHit
                    );
                if hard {
                    let mut query = spot.val;
                    for (_, barrier) in &barriers {
                        if (query - barrier.val).abs() < 1e-12 * (1.0 + query.abs()) {
                            eb.mark(*barrier);
                            if eb.left.get() {
                                query -= 1e-10 * (1.0 + query.abs());
                            }
                        }
                    }
                    let dest = history_destination(
                        context.problem.contract,
                        context.legal,
                        history,
                        date,
                        query,
                        strike.val,
                        status,
                        None,
                    )?;
                    values[history][i] = old[dest][i];
                    cash[history][i] = old_cash[dest][i];
                    continue;
                }
                let half = 0.5 * (eb.spots[j] - eb.spots[j - 1]).min(eb.spots[j + 1] - eb.spots[j]);
                let a = spot.val - half;
                let b = spot.val + half;
                let mut cuts = vec![jc(a), jc(b)];
                for (_, barrier) in &barriers {
                    if barrier.val > a && barrier.val < b {
                        cuts.push(jc(barrier.val));
                    }
                }
                cuts.sort_by(|x, y| x.val.total_cmp(&y.val));
                cuts.dedup_by(|x, y| x.val == y.val);
                let boundary_tie = barriers.iter().any(|(_, barrier)| {
                    let tol = 1e-12 * (1.0 + barrier.val.abs());
                    (barrier.val - a).abs() <= tol || (barrier.val - b).abs() <= tol
                });
                if context.projection == CbVwapRollingProjection::CellAverage
                    && cuts.len() == 2
                    && !boundary_tie
                {
                    let mid = 0.5 * (a + b);
                    let dest = history_destination(
                        context.problem.contract,
                        context.legal,
                        history,
                        date,
                        mid,
                        strike.val,
                        status,
                        None,
                    )?;
                    values[history][i] = old[dest][i];
                    cash[history][i] = old_cash[dest][i];
                    continue;
                }
                let mut v = jc(0.0);
                let mut c = jc(0.0);
                let mut mass = 0.0;
                for w in cuts.windows(2) {
                    mass += (w[1].val - w[0].val) / (b - a);
                    let mid = 0.5 * (w[0].val + w[1].val);
                    let dest = history_destination(
                        context.problem.contract,
                        context.legal,
                        history,
                        date,
                        mid,
                        strike.val,
                        status,
                        None,
                    )?;
                    v += hist_integral(eb, &old[dest], state, w[0], w[1]) / (b - a);
                    c += hist_integral(eb, &old_cash[dest], state, w[0], w[1]) / (b - a);
                }
                for &(owner, barrier) in &barriers {
                    let tol = 1e-12 * (1.0 + barrier.val.abs());
                    if barrier.val < a - tol || barrier.val > b + tol {
                        continue;
                    }
                    let at_left = (barrier.val - a).abs() <= tol;
                    let at_right = (barrier.val - b).abs() <= tol;
                    let coincident = barriers
                        .iter()
                        .any(|(other, x)| *other != owner && (x.val - barrier.val).abs() <= tol);
                    if at_left || at_right || coincident {
                        eb.mark(barrier);
                    }
                    if at_left && eb.left.get() || at_right && !eb.left.get() {
                        continue;
                    }
                    let gap = barriers
                        .iter()
                        .map(|(_, x)| (x.val - barrier.val).abs())
                        .filter(|gap| *gap > tol)
                        .fold(1e-8 * (1.0 + barrier.val.abs()), f64::min)
                        * 0.25;
                    let query = barrier.val + if eb.left.get() { -gap } else { gap };
                    let layer = &context.legal.triggers[owner];
                    let left_bit = matches!(
                        layer.space.rule.direction,
                        crate::contract::TriggerDirection::AtMost
                            | crate::contract::TriggerDirection::Less
                    );
                    let left = history_destination(
                        context.problem.contract,
                        context.legal,
                        history,
                        date,
                        query,
                        strike.val,
                        status,
                        Some((owner, left_bit)),
                    )?;
                    let right = history_destination(
                        context.problem.contract,
                        context.legal,
                        history,
                        date,
                        query,
                        strike.val,
                        status,
                        Some((owner, !left_bit)),
                    )?;
                    let x = jc(barrier.val.clamp(a, b));
                    let dv = (eb.interpolate(&old[left], state, x)?.val
                        - eb.interpolate(&old[right], state, x)?.val)
                        / (b - a);
                    let dc = (eb.interpolate(&old_cash[left], state, x)?.val
                        - eb.interpolate(&old_cash[right], state, x)?.val)
                        / (b - a);
                    for lane in 0..context.request.len() {
                        v.d[lane] += barrier.d[lane] * dv;
                        c.d[lane] += barrier.d[lane] * dc;
                    }
                }
                diag.mass_residual = diag.mass_residual.max((mass - 1.0).abs());
                values[history][i] = v;
                cash[history][i] = c;
            }
        }
    }
    if let Some(actions) = context.maps.get(&date) {
        for action in actions.iter().rev() {
            let old = values.clone();
            let old_cash = cash.clone();
            for row in 0..context.legal.count {
                for i in 0..4 * n {
                    values[row][i] = eb.action_value(&old[row], i, action, 0)?;
                    cash[row][i] = eb.action_value(&old_cash[row], i, action, 0)?;
                }
            }
            strike = action_adjusted_strike(
                eb,
                context.problem.contract,
                context.request,
                strike,
                action,
                market_spot_jet(eb, context.request),
            );
        }
    }
    Ok(strike)
}

#[allow(clippy::too_many_arguments)]
fn post_action_hist(
    eb: &EbContext<'_>,
    context: &mut HistEventContext<'_>,
    cache: &mut BTreeMap<(Date, Date), EbBasis>,
    date: Date,
    strike: VwapJet,
    values: &mut HistGrid,
    cash: &mut HistGrid,
    terminal: bool,
) -> Result<VwapJet, CbPricingError> {
    eb.affine.borrow_mut().clear();
    let events = context.problem.contract.events_on(date);
    if let Some(default_date) = pending_default_date(context.problem.contract)?
        && default_date == date
    {
        let recovery = events
            .iter()
            .find(|event| matches!(event.kind, EventKind::Default))
            .map_or(
                context
                    .problem
                    .contract
                    .outstanding_principal_after_events_at(
                        (date - context.problem.contract.valuation_date) as f64 / 365.0,
                    )
                    * context
                        .problem
                        .contract
                        .spec
                        .spec
                        .default_terms
                        .recovery_rate,
                |event| {
                    crate::resolve::default_settlement(
                        context.problem.contract,
                        date,
                        event.cash_amount,
                    )
                },
            );
        let n = eb.spots.len();
        for row in values.iter_mut().chain(cash.iter_mut()) {
            for (i, value) in row.iter_mut().enumerate().take(4 * n) {
                *value = if i / n == 0 || i / n == 2 {
                    jc(recovery)
                } else {
                    jc(0.0)
                };
            }
        }
        return Ok(strike);
    }
    let conversion_strike = adjusted_strike_for_actions(
        eb,
        context.problem.contract,
        context.request,
        context.maps,
        date,
        strike,
    );
    let put_claim = context.notice.is_some_and(|claim| claim.put);
    let conversion_enabled = !put_claim
        && context
            .notice
            .is_none_or(|_| context.problem.clauses.conversion_during_notice);
    let mandatory = conversion_enabled
        && events
            .iter()
            .any(|event| matches!(event.kind, EventKind::MandatoryConversion));
    let lag = effective_conversion_lag(context.problem.contract)?;
    let legal_date = crate::afv::conversion_eligibility_date(
        context.problem.contract,
        (date - context.problem.contract.valuation_date) as f64 / 365.0,
    );
    let deadline = terminal && context.notice.is_some_and(|claim| !claim.put);
    let forced = mandatory || (deadline && context.problem.clauses.conversion_at_call_deadline);
    let voluntary = conversion_enabled
        && !mandatory
        && context.problem.contract.conversion_is_available(legal_date)
        && (lag == 0 || context.problem.contract.calendar.is_business_day(date)?);
    let conversion = if forced || voluntary {
        Some(conversion_election_hist(
            eb,
            context.legal,
            cache,
            context.problem.contract,
            legal_date,
            conversion_strike,
            forced,
            context.request,
        )?)
    } else {
        None
    };
    let n = eb.spots.len();
    let common = if put_claim || context.notice.is_some_and(|claim| claim.start == date) {
        0.0
    } else {
        events
            .iter()
            .filter(|event| {
                crate::resolve::is_common_due_cash(context.problem.contract, event)
                    && !(matches!(event.kind, EventKind::Redemption)
                        && event.source_id == "redemption")
            })
            .map(|event| event.cash_amount)
            .sum::<f64>()
    };
    let redemption = if context.notice.is_some() {
        0.0
    } else {
        events
            .iter()
            .filter(|event| {
                matches!(event.kind, EventKind::Redemption) && event.source_id == "redemption"
            })
            .map(|event| event.cash_amount)
            .sum::<f64>()
    };
    for history in 0..context.legal.count {
        for i in 0..4 * n {
            let state = i / n;
            if state != 0 && state != 2 {
                values[history][i] = jc(0.0);
                cash[history][i] = jc(0.0);
                continue;
            }
            let mut value = if terminal {
                jc(context.notice.map_or(redemption, |claim| claim.price))
            } else {
                values[history][i]
            };
            let mut cash_value = if terminal {
                jc(context.notice.map_or(redemption, |claim| claim.price))
            } else {
                cash[history][i]
            };
            let mut winner = None;
            for priority in &context.problem.contract.event_book.conflict_policy.priority {
                let active = events.iter().any(|event| {
                    if crate::resolve::exercise_priority(&event.kind).as_ref() != Some(priority) {
                        return false;
                    }
                    match &event.kind {
                        EventKind::IssuerCall { trigger, .. } => {
                            if context.notice.is_some() {
                                return false;
                            }
                            let Some(rule) = trigger else { return true };
                            crate::resolve::clause_owner(context.problem.contract, event)
                                .ok()
                                .and_then(|owner| {
                                    context
                                        .legal
                                        .triggers
                                        .iter()
                                        .find(|layer| layer.owner == owner)
                                })
                                .is_some_and(|layer| {
                                    layer.active((history / layer.stride) % layer.space.state_count)
                                        && rule.threshold.is_finite()
                                })
                        }
                        EventKind::HolderPut { trigger, .. } => {
                            if put_claim
                                || context
                                    .notice
                                    .is_some_and(|_| !context.problem.clauses.puts_during_notice)
                            {
                                return false;
                            }
                            let Some(rule) = trigger else { return true };
                            crate::resolve::clause_owner(context.problem.contract, event)
                                .ok()
                                .and_then(|owner| {
                                    context
                                        .legal
                                        .triggers
                                        .iter()
                                        .find(|layer| layer.owner == owner)
                                })
                                .is_some_and(|layer| {
                                    layer.active((history / layer.stride) % layer.space.state_count)
                                        && rule.threshold.is_finite()
                                })
                        }
                        EventKind::MandatoryConversion => mandatory,
                        _ => false,
                    }
                });
                if active {
                    winner = Some(*priority);
                    break;
                }
            }
            let active_election = conversion.as_ref().filter(|_| {
                voluntary
                    || deadline && context.problem.clauses.conversion_at_call_deadline
                    || winner == Some(crate::events::ExerciseConflictPriority::MandatoryConversion)
            });
            if winner == Some(crate::events::ExerciseConflictPriority::MandatoryConversion) {
                if let Some((ev, ec)) = &conversion {
                    value = ev[history][i];
                    cash_value = ec[history][i];
                }
            } else {
                for event in events {
                    if crate::resolve::exercise_priority(&event.kind) != winner {
                        continue;
                    }
                    match event.kind {
                        EventKind::IssuerCall { price, .. } => {
                            let ceiling =
                                if let Some((nv, nb)) = notice_grids(context, &event.source_id) {
                                    (nv[history][i], nb[history][i])
                                } else if let Some((ev, ec)) = active_election {
                                    choose_pair_hard(
                                        eb,
                                        jc(price),
                                        jc(price),
                                        ev[history][i],
                                        ec[history][i],
                                        true,
                                    )
                                } else {
                                    (jc(price), jc(price))
                                };
                            (value, cash_value) = choose_pair_hard(
                                eb, value, cash_value, ceiling.0, ceiling.1, false,
                            );
                        }
                        EventKind::HolderPut { price, .. } => {
                            let put = notice_grids(context, &event.source_id)
                                .map_or((jc(price), jc(price)), |(nv, nb)| {
                                    (nv[history][i], nb[history][i])
                                });
                            (value, cash_value) =
                                choose_pair_hard(eb, value, cash_value, put.0, put.1, true);
                        }
                        _ => {}
                    }
                }
                // Holder conversion remains available after an issuer call
                // or put unless mandatory conversion already won the conflict.
                if let Some((ev, ec)) = active_election {
                    (value, cash_value) = choose_pair_hard(
                        eb,
                        value,
                        cash_value,
                        ev[history][i],
                        ec[history][i],
                        true,
                    );
                }
            }
            let cashflow = common + if terminal { 0.0 } else { redemption };
            value += jc(cashflow);
            cash_value += jc(cashflow);
            let projected_value = value.max_val(jc(0.0));
            if value.val <= 0.0 && value.d != projected_value.d {
                eb.mark(value);
            }
            let projected_cash_floor = cash_value.max_val(jc(0.0));
            if cash_value.val <= 0.0 && cash_value.d != projected_cash_floor.d {
                eb.mark(cash_value);
            }
            let bounded_cash = projected_cash_floor.min_val(projected_value);
            if (projected_cash_floor.val - projected_value.val).abs()
                <= 8.0
                    * f64::EPSILON
                    * (1.0
                        + projected_cash_floor
                            .val
                            .abs()
                            .max(projected_value.val.abs()))
                && projected_cash_floor.d != projected_value.d
            {
                eb.mark(projected_cash_floor - projected_value);
            }
            values[history][i] = projected_value;
            cash[history][i] = bounded_cash;
        }
    }
    Ok(strike)
}

#[allow(clippy::too_many_arguments)]
fn terminal_grid(
    eb: &EbContext<'_>,
    problem: &CbVwapRollingResetProblem<'_>,
    legal: &LegalLayers,
    cache: &mut BTreeMap<(Date, Date), EbBasis>,
    strike: VwapJet,
    request: &[CbVwapRollingResetRiskParameter],
    maps: &BTreeMap<Date, Vec<CorporateAction>>,
    projection_times: &[f64],
    times: &[f64],
    projection: CbVwapRollingProjection,
    diag: &mut VwapDiagnostics,
) -> Result<(HistGrid, HistGrid), CbPricingError> {
    let n = eb.spots.len();
    let maturity = problem.contract.calendar.adjust(
        problem.contract.spec.spec.maturity_date,
        ql_time::BusinessDayConvention::Following,
    )?;
    let redemption_events = problem
        .contract
        .events_on(maturity)
        .iter()
        .filter(|event| {
            matches!(event.kind, EventKind::Redemption) && event.source_id == "redemption"
        })
        .map(|event| event.cash_amount)
        .sum::<f64>();
    let redemption = if redemption_events.is_finite() && redemption_events > 0.0 {
        redemption_events
    } else {
        problem.contract.outstanding_principal_after_events_at(
            (maturity - problem.contract.valuation_date) as f64 / 365.0,
        )
    };
    let mut values = vec![vec![jc(0.0); 4 * n]; legal.count];
    let mut cash = values.clone();
    for row in values.iter_mut().chain(cash.iter_mut()) {
        for (i, value) in row.iter_mut().enumerate() {
            let state = i / n;
            *value = jc(if state == 0 || state == 2 {
                redemption
            } else {
                0.0
            });
        }
    }
    let empty_notices = BTreeMap::new();
    let mut context = HistEventContext {
        problem,
        legal,
        request,
        maps,
        projection_times,
        times,
        projection,
        notice: None,
        notice_index: None,
        notices: &empty_notices,
    };
    let _ = post_action_hist(
        eb,
        &mut context,
        cache,
        maturity,
        strike,
        &mut values,
        &mut cash,
        true,
    )?;
    if pending_default_date(problem.contract)? != Some(maturity) {
        let _ = close_observation_hist(
            eb,
            &mut context,
            diag,
            maturity,
            strike,
            &mut values,
            &mut cash,
        )?;
    }
    Ok((values, cash))
}

#[allow(clippy::too_many_arguments)]
fn evolve_hist(
    eb: &EbContext<'_>,
    values: &mut HistGrid,
    cash: &mut HistGrid,
    left: f64,
    right: f64,
    strike: VwapJet,
    key: usize,
    contract: &ResolvedConvertibleBond,
    request: &[CbVwapRollingResetRiskParameter],
    diag: &mut VwapDiagnostics,
    context: &mut HistEventContext<'_>,
    cache: &mut BTreeMap<(Date, Date), EbBasis>,
    skip_close_date: Option<Date>,
) -> Result<VwapJet, CbPricingError> {
    if right <= left {
        return Ok(strike);
    }
    let mut grid = context
        .times
        .iter()
        .copied()
        .filter(|t| *t >= left && *t <= right)
        .collect::<Vec<_>>();
    grid.extend([left, right]);
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    let mut out_strike = strike;
    for pair in grid.windows(2).rev() {
        let l = pair[0];
        let r = pair[1];
        let principal = contract.outstanding_principal_after_events_at(l);
        let ratio = principal * ratio_multiplier_jet(contract, request).val / out_strike.val;
        for history in 0..values.len() {
            values[history] = eb.evolve(
                &values[history],
                (20 + key, history),
                l,
                r,
                EbComponent::Live {
                    principal,
                    ratio,
                    cash: false,
                },
                true,
            )?;
            cash[history] = eb.evolve(
                &cash[history],
                (40 + key, history),
                l,
                r,
                EbComponent::Live {
                    principal,
                    ratio,
                    cash: true,
                },
                true,
            )?;
        }
        let date = contract.valuation_date.add_days((l * 365.0).round() as i32);
        let exact = (date - contract.valuation_date) as f64 / 365.0 == l;
        if exact
            && context
                .projection_times
                .binary_search_by(|t| t.total_cmp(&l))
                .is_ok()
            && !context.notice.is_some_and(|claim| claim.start == date)
        {
            out_strike =
                post_action_hist(eb, context, cache, date, out_strike, values, cash, false)?;
            if skip_close_date != Some(date)
                && context.notice.is_none_or(|claim| claim.start != date)
            {
                out_strike =
                    close_observation_hist(eb, context, diag, date, out_strike, values, cash)?;
            }
        }
    }
    Ok(out_strike)
}

fn volume_jet(
    fixing: &CbVwapRollingResetFixing<'_>,
    fixing_index: usize,
    session_index: usize,
    slice: &CbVwapRollingVolumeSlice,
    request: &[CbVwapRollingResetRiskParameter],
) -> VwapJet {
    let base = slice.volume_rate * (slice.end_time - slice.start_time);
    let scale = seed_param(
        1.0,
        CbVwapRollingResetRiskParameter::FutureVolumeScale {
            fixing: fixing_index,
            session: session_index,
        },
        request,
    );
    debug_assert_eq!(fixing.sessions.len(), 20);
    scale * base
}

fn historical_amount_jet(
    contract: &ResolvedConvertibleBond,
    fixing: &CbVwapRollingResetFixing<'_>,
    fixing_index: usize,
    session_index: usize,
    request: &[CbVwapRollingResetRiskParameter],
) -> VwapJet {
    let session = &fixing.sessions[session_index];
    let Some(realized) = session.realized else {
        return jc(0.0);
    };
    let mut amount = seed_param(
        realized.turnover_amount,
        CbVwapRollingResetRiskParameter::RealizedTurnover {
            fixing: fixing_index,
            session: session_index,
        },
        request,
    );
    let volume = seed_param(
        realized.traded_volume,
        CbVwapRollingResetRiskParameter::RealizedVolume {
            fixing: fixing_index,
            session: session_index,
        },
        request,
    );
    let (alpha, beta, _) = session_rebase_factors_with_actions(contract, fixing, session.date);
    amount = alpha * amount + beta * volume;
    amount
}

fn session_volume_jet(
    contract: &ResolvedConvertibleBond,
    statuses: &[CbRollingObservationSession],
    fixing: &CbVwapRollingResetFixing<'_>,
    fixing_index: usize,
    session_index: usize,
    request: &[CbVwapRollingResetRiskParameter],
) -> VwapJet {
    let session = &fixing.sessions[session_index];
    let status = joined_observation_status(statuses, session.date);
    let volume = if let Some(realized) = session.realized {
        seed_param(
            realized.traded_volume,
            CbVwapRollingResetRiskParameter::RealizedVolume {
                fixing: fixing_index,
                session: session_index,
            },
            request,
        )
    } else {
        let raw_volume = session_volume(session, status);
        if raw_volume == 0.0 {
            jc(0.0)
        } else {
            session.future_volume.iter().fold(jc(0.0), |sum, slice| {
                sum + volume_jet(fixing, fixing_index, session_index, slice, request)
            })
        }
    };
    let (_, _, gamma) = session_rebase_factors_with_actions(contract, fixing, session.date);
    volume * gamma
}

fn total_volumes(
    contract: &ResolvedConvertibleBond,
    statuses: &[CbRollingObservationSession],
    fixing: &CbVwapRollingResetFixing<'_>,
    fixing_index: usize,
    request: &[CbVwapRollingResetRiskParameter],
) -> (VwapJet, VwapJet) {
    let mut v20 = jc(0.0);
    let mut v1 = jc(0.0);
    for (s, _) in fixing.sessions.iter().enumerate() {
        let v = session_volume_jet(contract, statuses, fixing, fixing_index, s, request);
        v20 += v;
        if s == 19 {
            v1 = v;
        }
    }
    (v20, v1)
}

fn historical_accumulations(
    contract: &ResolvedConvertibleBond,
    fixing: &CbVwapRollingResetFixing<'_>,
    fixing_index: usize,
    request: &[CbVwapRollingResetRiskParameter],
) -> (VwapJet, VwapJet) {
    let mut u = jc(0.0);
    let mut l = jc(0.0);
    for (s, session) in fixing.sessions.iter().enumerate() {
        let Some(_realized) = session.realized else {
            continue;
        };
        let amount = historical_amount_jet(contract, fixing, fixing_index, s, request);
        if s < 19 {
            u += amount;
        } else {
            l += amount;
        }
    }
    (u, l)
}

fn tensor_shape(upper: usize, lower: usize, legal: &LegalLayers, n: usize) -> Tensor {
    (0..upper)
        .map(|_| {
            (0..lower)
                .map(|_| vec![vec![jc(0.0); 4 * n]; legal.count])
                .collect()
        })
        .collect()
}

fn tensor_peak(values: &Tensor, lanes: usize, diag: &mut VwapDiagnostics) {
    let cells = values
        .iter()
        .map(|u| u.iter().map(|l| l.len()).sum::<usize>())
        .sum::<usize>();
    diag.peak_cells = diag.peak_cells.max(
        cells
            .saturating_mul(values.first().map_or(0, |u| {
                u.first().map_or(0, |l| l.first().map_or(0, |h| h.len()))
            }))
            .saturating_mul(lanes + 1),
    );
}

#[allow(clippy::too_many_arguments)]
fn evolve_tensor(
    eb: &EbContext<'_>,
    contract: &ResolvedConvertibleBond,
    values: &mut Tensor,
    cash: &mut Tensor,
    left: f64,
    right: f64,
    strike: VwapJet,
    key: &mut usize,
    diag: &mut VwapDiagnostics,
    request: &[CbVwapRollingResetRiskParameter],
    context: &mut HistEventContext<'_>,
    cache: &mut BTreeMap<(Date, Date), EbBasis>,
    skip_close_date: Option<Date>,
) -> Result<VwapJet, CbPricingError> {
    if right <= left {
        return Ok(strike);
    }
    let mut out_strike = strike;
    for u in 0..values.len() {
        for l in 0..values[u].len() {
            charge_pide_work(0, 1)?;
            diag.transport_work = diag.transport_work.saturating_add(1);
            out_strike = evolve_hist(
                eb,
                &mut values[u][l],
                &mut cash[u][l],
                left,
                right,
                strike,
                *key,
                contract,
                request,
                diag,
                context,
                cache,
                skip_close_date,
            )?;
            *key = key.saturating_add(1);
        }
    }
    Ok(out_strike)
}

fn axis_cell_half(grid: &[f64], q: usize, projection: CbVwapRollingProjection) -> f64 {
    if projection == CbVwapRollingProjection::CellAverage && q > 0 && q + 1 < grid.len() {
        0.5 * (grid[q] - grid[q - 1]).min(grid[q + 1] - grid[q])
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn pull_l_axis(
    eb: &EbContext<'_>,
    projection: CbVwapRollingProjection,
    values: &Tensor,
    cash: &Tensor,
    source_grid: &[f64],
    destination_grid: &[f64],
    pad: f64,
    dv: VwapJet,
    rebase_alpha: f64,
    rebase_beta: f64,
    initial: Option<VwapJet>,
    diag: &mut VwapDiagnostics,
) -> Result<(Tensor, Tensor), CbPricingError> {
    let nu = values.len();
    let n = eb.spots.len();
    let legal_count = values[0][0].len();
    let nl = destination_grid.len();
    let mut out = (0..nu)
        .map(|_| {
            (0..nl)
                .map(|_| vec![vec![jc(0.0); 4 * n]; legal_count])
                .collect::<Vec<_>>()
        })
        .collect::<Tensor>();
    let mut out_cash = out.clone();
    let coordinate: Vec<_> = source_grid.iter().map(|x| jc(*x)).collect();
    let unit = vec![jc(1.0); source_grid.len()];
    let mut line = vec![jc(0.0); source_grid.len()];
    let mut line_cash = vec![jc(0.0); source_grid.len()];
    for u in 0..nu {
        for q in 0..nl {
            let half = axis_cell_half(destination_grid, q, projection);
            for h in 0..legal_count {
                for i in 0..4 * n {
                    let state = i / n;
                    let j = i % n;
                    let spot = if state < 2 { eb.stock(j) } else { jc(0.0) };
                    let restated_spot = spot * rebase_alpha + jc(rebase_beta);
                    let base = initial.unwrap_or_else(|| jc(destination_grid[q]));
                    let target = base + dv * (0.5 * restated_spot);
                    let actual_coordinate = interpolate_axis(
                        source_grid,
                        pad,
                        projection,
                        eb.left.get(),
                        eb,
                        &coordinate,
                        target,
                        half,
                    )?;
                    let residual = (actual_coordinate.val - target.val).abs()
                        / (1.0 + target.val.abs() + (0.5 * dv.val * restated_spot.val).abs());
                    diag.accumulator_residual = diag.accumulator_residual.max(residual);
                    let mass = interpolate_axis(
                        source_grid,
                        pad,
                        projection,
                        eb.left.get(),
                        eb,
                        &unit,
                        target,
                        half,
                    )?;
                    diag.mass_residual = diag.mass_residual.max((mass.val - 1.0).abs());
                    for (r, value) in line.iter_mut().enumerate() {
                        *value = values[u][r][h][i];
                        line_cash[r] = cash[u][r][h][i];
                    }
                    out[u][q][h][i] = interpolate_axis(
                        source_grid,
                        pad,
                        projection,
                        eb.left.get(),
                        eb,
                        &line,
                        target,
                        half,
                    )?;
                    out_cash[u][q][h][i] = interpolate_axis(
                        source_grid,
                        pad,
                        projection,
                        eb.left.get(),
                        eb,
                        &line_cash,
                        target,
                        half,
                    )?;
                }
            }
        }
    }
    Ok((out, out_cash))
}

#[allow(clippy::too_many_arguments)]
fn pull_u_axis(
    eb: &EbContext<'_>,
    projection: CbVwapRollingProjection,
    values: &Tensor,
    cash: &Tensor,
    source_grid: &[f64],
    destination_grid: &[f64],
    pad: f64,
    dv: VwapJet,
    rebase_alpha: f64,
    rebase_beta: f64,
    initial: Option<VwapJet>,
    diag: &mut VwapDiagnostics,
) -> Result<(Tensor, Tensor), CbPricingError> {
    let nl = values[0].len();
    let n = eb.spots.len();
    let legal_count = values[0][0].len();
    let nu = destination_grid.len();
    let mut out = (0..nu)
        .map(|_| {
            (0..nl)
                .map(|_| vec![vec![jc(0.0); 4 * n]; legal_count])
                .collect::<Vec<_>>()
        })
        .collect::<Tensor>();
    let mut out_cash = out.clone();
    let coordinate: Vec<_> = source_grid.iter().map(|x| jc(*x)).collect();
    let unit = vec![jc(1.0); source_grid.len()];
    let mut line = vec![jc(0.0); source_grid.len()];
    let mut line_cash = vec![jc(0.0); source_grid.len()];
    for q in 0..nu {
        let half = axis_cell_half(destination_grid, q, projection);
        for l in 0..nl {
            for h in 0..legal_count {
                for i in 0..4 * n {
                    let state = i / n;
                    let j = i % n;
                    let spot = if state < 2 { eb.stock(j) } else { jc(0.0) };
                    let restated_spot = spot * rebase_alpha + jc(rebase_beta);
                    let base = initial.unwrap_or_else(|| jc(destination_grid[q]));
                    let target = base + dv * (0.5 * restated_spot);
                    let actual_coordinate = interpolate_axis(
                        source_grid,
                        pad,
                        projection,
                        eb.left.get(),
                        eb,
                        &coordinate,
                        target,
                        half,
                    )?;
                    let residual = (actual_coordinate.val - target.val).abs()
                        / (1.0 + target.val.abs() + (0.5 * dv.val * restated_spot.val).abs());
                    diag.accumulator_residual = diag.accumulator_residual.max(residual);
                    let mass = interpolate_axis(
                        source_grid,
                        pad,
                        projection,
                        eb.left.get(),
                        eb,
                        &unit,
                        target,
                        half,
                    )?;
                    diag.mass_residual = diag.mass_residual.max((mass.val - 1.0).abs());
                    for (u, value) in line.iter_mut().enumerate() {
                        *value = values[u][l][h][i];
                        line_cash[u] = cash[u][l][h][i];
                    }
                    out[q][l][h][i] = interpolate_axis(
                        source_grid,
                        pad,
                        projection,
                        eb.left.get(),
                        eb,
                        &line,
                        target,
                        half,
                    )?;
                    out_cash[q][l][h][i] = interpolate_axis(
                        source_grid,
                        pad,
                        projection,
                        eb.left.get(),
                        eb,
                        &line_cash,
                        target,
                        half,
                    )?;
                }
            }
        }
    }
    Ok((out, out_cash))
}

fn floor_interpolate(
    eb: &EbContext<'_>,
    projection: CbVwapRollingProjection,
    nodes: &[f64],
    values: &[HistGrid],
    floor: VwapJet,
    pad: f64,
) -> Result<HistGrid, CbPricingError> {
    let n = eb.spots.len();
    let legal_count = values[0].len();
    let mut out = vec![vec![jc(0.0); 4 * n]; legal_count];
    for h in 0..legal_count {
        for i in 0..4 * n {
            let line: Vec<_> = values.iter().map(|x| x[h][i]).collect();
            out[h][i] =
                interpolate_axis(nodes, pad, projection, eb.left.get(), eb, &line, floor, 0.0)?;
        }
    }
    Ok(out)
}

fn interpolate_strike_grid(
    eb: &EbContext<'_>,
    projection: CbVwapRollingProjection,
    strike_nodes: &[f64],
    values: &[HistGrid],
    cash_values: &[HistGrid],
    strike: VwapJet,
) -> Result<(HistGrid, HistGrid), CbPricingError> {
    let pad = 0.05 * (*strike_nodes.last().unwrap() - strike_nodes[0]).max(1.0);
    let n = eb.spots.len();
    let hcount = values[0].len();
    let mut out = vec![vec![jc(0.0); 4 * n]; hcount];
    let mut out_cash = out.clone();
    for h in 0..hcount {
        for i in 0..4 * n {
            let line: Vec<_> = values.iter().map(|v| v[h][i]).collect();
            let line_cash: Vec<_> = cash_values.iter().map(|v| v[h][i]).collect();
            out[h][i] = interpolate_axis(
                strike_nodes,
                pad,
                projection,
                eb.left.get(),
                eb,
                &line,
                strike,
                0.0,
            )?;
            out_cash[h][i] = interpolate_axis(
                strike_nodes,
                pad,
                projection,
                eb.left.get(),
                eb,
                &line_cash,
                strike,
                0.0,
            )?;
        }
    }
    Ok((out, out_cash))
}

fn first_future_slice(
    fixing: &CbVwapRollingResetFixing<'_>,
    range: Range<usize>,
) -> Option<(usize, usize)> {
    for s in range {
        for (m, slice) in fixing.sessions[s].future_volume.iter().enumerate() {
            if slice.volume_rate * (slice.end_time - slice.start_time) > 0.0 {
                return Some((s, m));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn stream_fixing_grid(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    fixing_index: usize,
    eb: &EbContext<'_>,
    legal: &LegalLayers,
    request: &[CbVwapRollingResetRiskParameter],
    strike_nodes: &[f64],
    post_values: &[HistGrid],
    post_cash: &[HistGrid],
    unreset: &HistGrid,
    unreset_cash: &HistGrid,
    incoming_strike: VwapJet,
    t_anchor: f64,
    t_effective: f64,
    t_stop: f64,
    diag: &mut VwapDiagnostics,
    key: &mut usize,
    maps: &BTreeMap<Date, Vec<CorporateAction>>,
    times: &[f64],
    projection_times: &[f64],
    cache: &mut BTreeMap<(Date, Date), EbBasis>,
    incoming_strike_out: &mut VwapJet,
    notices: &BTreeMap<String, (HistGrid, HistGrid)>,
    notice_index: Option<usize>,
) -> Result<(HistGrid, HistGrid), CbPricingError> {
    let fixing = &problem.fixings[fixing_index];
    let pf = &prepared.fixings[fixing_index];
    let reset = problem
        .contract
        .spec
        .spec
        .resets
        .get(fixing.reset_index)
        .ok_or_else(|| invalid("VWAP reset index out of range"))?;
    let mut context = HistEventContext {
        problem,
        legal,
        request,
        maps,
        projection_times,
        times,
        projection: prepared.numerics.projection,
        notice: None,
        notice_index,
        notices,
    };
    let upper0 = reset
        .upper_bound
        .map_or(incoming_strike.val, |x| x.min(incoming_strike.val));
    let approval_disabled = matches!(
        fixing.approval,
        CbVwapRollingResetApproval::Deterministic { approved: false }
    );
    let impossible = approval_disabled
        || reset
            .lower_bound
            .max(0.0)
            .max(fixing.audited_bps)
            .max(fixing.contractual_price_floor)
            >= upper0 - 1e-12 * (1.0 + upper0.abs());
    if impossible {
        let mut v = unreset.clone();
        let mut c = unreset_cash.clone();
        *incoming_strike_out = evolve_hist(
            eb,
            &mut v,
            &mut c,
            t_stop,
            t_effective,
            incoming_strike,
            *key,
            problem.contract,
            request,
            diag,
            &mut context,
            cache,
            None,
        )?;
        *key = key.saturating_add(1);
        return Ok((v, c));
    }
    let (v20, v1) = total_volumes(
        problem.contract,
        problem.future_sessions,
        fixing,
        fixing_index,
        request,
    );
    let (hist_u, hist_l) =
        historical_accumulations(problem.contract, fixing, fixing_index, request);
    let projection = prepared.numerics.projection;
    let mut unreset_for_blend = unreset.clone();
    let mut unreset_cash_for_blend = unreset_cash.clone();
    let mut incoming_at_anchor = incoming_strike;
    if t_effective > t_anchor {
        incoming_at_anchor = evolve_hist(
            eb,
            &mut unreset_for_blend,
            &mut unreset_cash_for_blend,
            t_anchor,
            t_effective,
            incoming_strike,
            *key,
            problem.contract,
            request,
            diag,
            &mut context,
            cache,
            Some(fixing_date(fixing.anchor)),
        )?;
        *key = key.saturating_add(1);
    }
    let mut app_at_floors: Vec<(HistGrid, HistGrid)> = Vec::new();
    if t_effective > t_anchor && (pf.u_active || pf.l_active) {
        for floor in &prepared.numerics.frozen_floor_nodes {
            let floor_jet = jc(*floor);
            let current = incoming_strike;
            let initial = initial_price_seed(problem.contract, request);
            let Some(new_strike) = reset_price_for_floor(
                problem,
                fixing_index,
                floor_jet,
                current,
                initial,
                eb,
                request,
            )?
            else {
                app_at_floors.push((unreset_for_blend.clone(), unreset_cash_for_blend.clone()));
                continue;
            };
            let (mut v, mut c) = interpolate_strike_grid(
                eb,
                projection,
                strike_nodes,
                post_values,
                post_cash,
                new_strike,
            )?;
            evolve_hist(
                eb,
                &mut v,
                &mut c,
                t_anchor,
                t_effective,
                new_strike,
                *key,
                problem.contract,
                request,
                diag,
                &mut context,
                cache,
                Some(fixing_date(fixing.anchor)),
            )?;
            *key = key.saturating_add(1);
            app_at_floors.push((v, c));
        }
    }
    let nu = if let Some(chart) = &pf.numerator19 {
        chart_nodes(chart).len()
    } else {
        1
    };
    let nl = if let Some(chart) = &pf.numerator1 {
        chart_nodes(chart).len()
    } else {
        1
    };
    let u_grid = pf
        .numerator19
        .as_ref()
        .map(chart_nodes)
        .unwrap_or_else(|| vec![hist_u.val]);
    let l_grid = pf
        .numerator1
        .as_ref()
        .map(chart_nodes)
        .unwrap_or_else(|| vec![hist_l.val]);
    let mut values = tensor_shape(nu, nl, legal, eb.spots.len());
    let mut cash = values.clone();
    let mut reset_current = incoming_at_anchor;
    for uq in 0..nu {
        for lq in 0..nl {
            let u = if pf.u_active { jc(u_grid[uq]) } else { hist_u };
            let l = if pf.l_active { jc(l_grid[lq]) } else { hist_l };
            let floor = chart_floor(
                ChartFloorContext {
                    fixing,
                    prepared: pf,
                    request,
                    fixing_index,
                    eb,
                },
                u,
                l,
                v20,
                v1,
            );
            let new_strike = reset_price_for_floor(
                problem,
                fixing_index,
                floor,
                reset_current,
                initial_price_seed(problem.contract, request),
                eb,
                request,
            )?;
            let Some(new_strike) = new_strike else {
                values[uq][lq].clone_from_slice(&unreset_for_blend);
                cash[uq][lq].clone_from_slice(&unreset_cash_for_blend);
                continue;
            };
            let (mut app, mut app_cash) = if t_effective > t_anchor && (pf.u_active || pf.l_active)
            {
                let floor_nodes = &prepared.numerics.frozen_floor_nodes;
                let app_values: Vec<_> = app_at_floors.iter().map(|x| x.0.clone()).collect();
                let app_cash_values: Vec<_> = app_at_floors.iter().map(|x| x.1.clone()).collect();
                (
                    floor_interpolate(
                        eb,
                        projection,
                        floor_nodes,
                        &app_values,
                        floor,
                        0.05 * (*floor_nodes.last().unwrap() - floor_nodes[0]).max(1.0),
                    )?,
                    floor_interpolate(
                        eb,
                        projection,
                        floor_nodes,
                        &app_cash_values,
                        floor,
                        0.05 * (*floor_nodes.last().unwrap() - floor_nodes[0]).max(1.0),
                    )?,
                )
            } else {
                interpolate_strike_grid(
                    eb,
                    projection,
                    strike_nodes,
                    post_values,
                    post_cash,
                    new_strike,
                )?
            };
            if t_effective > t_anchor && !(pf.u_active || pf.l_active) {
                evolve_hist(
                    eb,
                    &mut app,
                    &mut app_cash,
                    t_anchor,
                    t_effective,
                    new_strike,
                    *key,
                    problem.contract,
                    request,
                    diag,
                    &mut context,
                    cache,
                    Some(fixing_date(fixing.anchor)),
                )?;
                *key = key.saturating_add(1);
            }
            let p = approval_jet(fixing, fixing_index, request);
            let one = jc(1.0);
            let anchor_date = fixing_date(fixing.anchor);
            let anchor_status = problem
                .future_sessions
                .iter()
                .find(|session| session.date == anchor_date)
                .map_or(crate::state::ObservationStatus::Traded, |session| {
                    session.status
                });
            let observe_anchor = anchor_date > problem.contract.valuation_date
                && problem.contract.calendar.is_business_day(anchor_date)?;
            for h in 0..legal.count {
                let mut blended_values = unreset_for_blend[h].clone();
                let mut blended_cash = unreset_cash_for_blend[h].clone();
                for i in 0..blended_values.len() {
                    let state = i / eb.spots.len();
                    let spot = if state < 2 {
                        eb.stock(i % eb.spots.len()).val
                    } else {
                        0.0
                    };
                    let observed_h = if observe_anchor {
                        history_destination(
                            problem.contract,
                            legal,
                            h,
                            anchor_date,
                            spot,
                            reset_current.val,
                            anchor_status,
                            None,
                        )?
                    } else {
                        h
                    };
                    if reset_trigger_active(problem.contract, legal, observed_h, fixing.reset_index)
                    {
                        blended_values[i] = (one - p) * unreset_for_blend[h][i] + p * app[h][i];
                        blended_cash[i] =
                            (one - p) * unreset_cash_for_blend[h][i] + p * app_cash[h][i];
                    }
                }
                values[uq][lq][h] = blended_values;
                cash[uq][lq][h] = blended_cash;
            }
        }
    }
    // Forward-time close observation is deliberately applied only after the
    // approval/reset blend at the anchor.  PostAction at the anchor was
    // already consumed while preparing the two blend legs above.
    let anchor_date = fixing_date(fixing.anchor);
    let incoming_strike = reset_current;
    reset_current = close_observation_hist(
        eb,
        &mut context,
        diag,
        anchor_date,
        reset_current,
        &mut values[0][0],
        &mut cash[0][0],
    )?;
    for u in 0..values.len() {
        for l in 0..values[u].len() {
            if u == 0 && l == 0 {
                continue;
            }
            let _ = close_observation_hist(
                eb,
                &mut context,
                diag,
                anchor_date,
                incoming_strike,
                &mut values[u][l],
                &mut cash[u][l],
            )?;
        }
    }
    tensor_peak(&values, request.len(), diag);
    let anchor_time = t_anchor;
    let mut current = anchor_time;
    let mut first_l = first_future_slice(fixing, 19..20);
    let first_u = first_future_slice(fixing, 0..19);
    let l_chart = pf.numerator1.as_ref();
    if let Some(chart) = l_chart {
        let grid = chart_nodes(chart);
        if first_l.is_none() {
            first_l = Some((19, 0));
        }
        for (s, session) in fixing.sessions[19..20].iter().enumerate().rev() {
            let session_index = s + 19;
            for (m, slice) in session.future_volume.iter().enumerate().rev() {
                let dv = volume_jet(fixing, fixing_index, session_index, slice, request);
                if dv.val == 0.0 {
                    continue;
                }
                let b = slice.end_time;
                let a = slice.start_time;
                let (rebase_alpha, rebase_beta, _) =
                    session_rebase_factors_with_actions(problem.contract, fixing, session.date);
                reset_current = evolve_tensor(
                    eb,
                    problem.contract,
                    &mut values,
                    &mut cash,
                    b,
                    current,
                    reset_current,
                    key,
                    diag,
                    request,
                    &mut context,
                    cache,
                    Some(fixing_date(fixing.anchor)),
                )?;
                let (mid, mid_cash) = pull_l_axis(
                    eb,
                    projection,
                    &values,
                    &cash,
                    &grid,
                    &grid,
                    chart.pad,
                    dv,
                    rebase_alpha,
                    rebase_beta,
                    None,
                    diag,
                )?;
                values = mid;
                cash = mid_cash;
                eb.affine.borrow_mut().clear();
                reset_current = evolve_tensor(
                    eb,
                    problem.contract,
                    &mut values,
                    &mut cash,
                    a,
                    b,
                    reset_current,
                    key,
                    diag,
                    request,
                    &mut context,
                    cache,
                    Some(fixing_date(fixing.anchor)),
                )?;
                let is_first = first_l == Some((session_index, m));
                let destination = if is_first { vec![0.0] } else { grid.clone() };
                let initial = if is_first { Some(jc(0.0)) } else { None };
                let (pre, pre_cash) = pull_l_axis(
                    eb,
                    projection,
                    &values,
                    &cash,
                    &grid,
                    &destination,
                    chart.pad,
                    dv,
                    rebase_alpha,
                    rebase_beta,
                    initial,
                    diag,
                )?;
                values = pre;
                cash = pre_cash;
                eb.affine.borrow_mut().clear();
                current = a;
            }
        }
    }
    let u_chart = pf.numerator19.as_ref();
    if let Some(chart) = u_chart {
        let grid = chart_nodes(chart);
        for session_index in (0..19).rev() {
            let session = &fixing.sessions[session_index];
            for (m, slice) in session.future_volume.iter().enumerate().rev() {
                let dv = volume_jet(fixing, fixing_index, session_index, slice, request);
                if dv.val == 0.0 {
                    continue;
                }
                let b = slice.end_time;
                let a = slice.start_time;
                let (rebase_alpha, rebase_beta, _) =
                    session_rebase_factors_with_actions(problem.contract, fixing, session.date);
                reset_current = evolve_tensor(
                    eb,
                    problem.contract,
                    &mut values,
                    &mut cash,
                    b,
                    current,
                    reset_current,
                    key,
                    diag,
                    request,
                    &mut context,
                    cache,
                    Some(fixing_date(fixing.anchor)),
                )?;
                let (mid, mid_cash) = pull_u_axis(
                    eb,
                    projection,
                    &values,
                    &cash,
                    &grid,
                    &grid,
                    chart.pad,
                    dv,
                    rebase_alpha,
                    rebase_beta,
                    None,
                    diag,
                )?;
                values = mid;
                cash = mid_cash;
                eb.affine.borrow_mut().clear();
                reset_current = evolve_tensor(
                    eb,
                    problem.contract,
                    &mut values,
                    &mut cash,
                    a,
                    b,
                    reset_current,
                    key,
                    diag,
                    request,
                    &mut context,
                    cache,
                    Some(fixing_date(fixing.anchor)),
                )?;
                let is_first = first_u == Some((session_index, m));
                let destination = if is_first { vec![0.0] } else { grid.clone() };
                let initial = if is_first { Some(hist_u) } else { None };
                let (pre, pre_cash) = pull_u_axis(
                    eb,
                    projection,
                    &values,
                    &cash,
                    &grid,
                    &destination,
                    chart.pad,
                    dv,
                    rebase_alpha,
                    rebase_beta,
                    initial,
                    diag,
                )?;
                values = pre;
                cash = pre_cash;
                eb.affine.borrow_mut().clear();
                current = a;
            }
        }
    }
    let _ = evolve_tensor(
        eb,
        problem.contract,
        &mut values,
        &mut cash,
        t_stop,
        current,
        reset_current,
        key,
        diag,
        request,
        &mut context,
        cache,
        Some(fixing_date(fixing.anchor)),
    )?;
    *incoming_strike_out = reset_current;
    Ok((values[0][0].clone(), cash[0][0].clone()))
}

fn solve_vwap_pide(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    request: &[CbVwapRollingResetRiskParameter],
    left_shadow: bool,
) -> Result<VwapResult, CbPricingError> {
    validate_prepared_topology(problem, prepared)?;
    charge_pide_work(1, 0)?;
    let parts = make_eb_parts(problem, prepared, request)?;
    let eb = EbContext {
        contract: problem.contract,
        market: &parts.market,
        model: &parts.model,
        policy: &parts.pending,
        spreads: problem.spreads,
        numerics: &parts.numerics,
        risk: &parts.erisk,
        pledge: None,
        pledge_risk: &[],
        collateral_shares: Cell::new(None),
        segregated_fraction: Cell::new(None),
        geometry: None,
        rolling_law: Some(&parts.law),
        spots: prepared.spots.clone(),
        coordinates: prepared.spots.iter().map(|x| jc(*x)).collect(),
        left: Cell::new(left_shadow),
        exercise_ties: Cell::new([false; 32]),
        jumps: parts.law.tangent_bins.clone(),
        jump_rate: VwapJet {
            val: parts.law.lambda,
            d: std::array::from_fn(|j| {
                f64::from(matches!(
                    request.get(j),
                    Some(CbVwapRollingResetRiskParameter::Rolling(
                        CbRollingDeliveryRiskParameter::Market(JumpRiskParameter::JumpIntensity)
                    ))
                ))
            }),
        },
        affine: std::cell::RefCell::new(BTreeMap::new()),
        work: Cell::new(0),
        steps: Cell::new(0),
        peak: Cell::new(0),
        tail: Cell::new(0.0),
        martingale: Cell::new(0.0),
        kinks: Cell::new([false; 32]),
        cohorts: Cell::new(0),
    };
    let maturity = problem.contract.calendar.adjust(
        problem.contract.spec.spec.maturity_date,
        ql_time::BusinessDayConvention::Following,
    )?;
    let horizon = (maturity - problem.contract.valuation_date) as f64 / 365.0;
    let mut diag = VwapDiagnostics::default();
    let mut key = 0usize;
    let mut basis_cache = BTreeMap::new();
    let strike_nodes = &prepared.numerics.strike_nodes;
    let current0 = current_conversion_seed(&eb, problem.contract, request, problem.market.spot);
    // Continuation grids are kept at every contractual strike node.  Each
    // fixing consumes the continuation exactly once and leaves the grids at
    // the preceding fixing's effective time.
    let mut cont_grids = Vec::with_capacity(strike_nodes.len());
    let mut cont_strikes: Vec<VwapJet> = strike_nodes.iter().copied().map(jc).collect();
    for &strike in strike_nodes {
        cont_grids.push(terminal_grid(
            &eb,
            problem,
            &parts.legal,
            &mut basis_cache,
            jc(strike),
            request,
            &parts.maps,
            &parts.projection_times,
            &parts.times,
            prepared.numerics.projection,
            &mut diag,
        )?);
    }
    let mut cont_current0 = terminal_grid(
        &eb,
        problem,
        &parts.legal,
        &mut basis_cache,
        current0,
        request,
        &parts.maps,
        &parts.projection_times,
        &parts.times,
        prepared.numerics.projection,
        &mut diag,
    )?;
    let mut cont_current_strike = current0;
    let mut t_cont = horizon;
    let mut result = None;
    let mut notice_values: BTreeMap<String, (HistGrid, HistGrid)> = BTreeMap::new();
    let empty_notices = BTreeMap::new();
    let mut notice_strikes = strike_nodes.iter().copied().map(jc).collect::<Vec<_>>();
    notice_strikes.push(current0);
    for (id, claim) in &parts.claims {
        for (notice_index, notice_strike) in notice_strikes.iter().copied().enumerate() {
            let n = eb.spots.len();
            let mut notice_v = vec![vec![jc(0.0); 4 * n]; parts.legal.count];
            let mut notice_c = notice_v.clone();
            for history in 0..parts.legal.count {
                for i in 0..4 * n {
                    if i / n == 0 || i / n == 2 {
                        notice_v[history][i] = jc(claim.price);
                        notice_c[history][i] = jc(claim.price);
                    }
                }
            }
            let mut notice_context = HistEventContext {
                problem,
                legal: &parts.legal,
                request,
                maps: &parts.maps,
                projection_times: &parts.projection_times,
                times: &parts.times,
                projection: prepared.numerics.projection,
                notice: Some(claim),
                notice_index: Some(notice_index),
                notices: &empty_notices,
            };
            let start = (claim.start - problem.contract.valuation_date) as f64 / 365.0;
            let end = (claim.end - problem.contract.valuation_date) as f64 / 365.0;
            let mut notice_cache = BTreeMap::new();
            let _ = post_action_hist(
                &eb,
                &mut notice_context,
                &mut notice_cache,
                claim.end,
                notice_strike,
                &mut notice_v,
                &mut notice_c,
                true,
            )?;
            if !claim.put && pending_default_date(problem.contract)? != Some(claim.end) {
                let _ = close_observation_hist(
                    &eb,
                    &mut notice_context,
                    &mut diag,
                    claim.end,
                    notice_strike,
                    &mut notice_v,
                    &mut notice_c,
                )?;
            }
            let _ = evolve_hist(
                &eb,
                &mut notice_v,
                &mut notice_c,
                start,
                end,
                notice_strike,
                key,
                problem.contract,
                request,
                &mut diag,
                &mut notice_context,
                &mut notice_cache,
                None,
            )?;
            key = key.saturating_add(1);
            notice_values.insert(format!("{id}#{notice_index}"), (notice_v, notice_c));
        }
    }
    let mut event_context = HistEventContext {
        problem,
        legal: &parts.legal,
        request,
        maps: &parts.maps,
        projection_times: &parts.projection_times,
        times: &parts.times,
        projection: prepared.numerics.projection,
        notice: None,
        notice_index: None,
        notices: &notice_values,
    };
    if problem.fixings.is_empty() {
        return Err(invalid("VWAP fixing stream is empty"));
    }
    let active_indices = active_fixing_indices(problem);
    if active_indices.is_empty() {
        event_context.notice_index = Some(strike_nodes.len());
        evolve_hist(
            &eb,
            &mut cont_current0.0,
            &mut cont_current0.1,
            0.0,
            t_cont,
            cont_current_strike,
            key,
            problem.contract,
            request,
            &mut diag,
            &mut event_context,
            &mut basis_cache,
            None,
        )?;
        let root = eb.seed(problem.market.spot, EbTwoNameRiskParameter::Spot);
        let h = parts.legal.initial;
        result = Some((
            eb.interpolate(&cont_current0.0[h], 0, root)?,
            eb.interpolate(&cont_current0.1[h], 0, root)?,
        ));
    } else {
        for active_position in (0..active_indices.len()).rev() {
            let fixing_index = active_indices[active_position];
            let fixing = &problem.fixings[fixing_index];
            let t_eff = (fixing.effective_date - problem.contract.valuation_date) as f64 / 365.0;
            let t_anchor =
                (fixing_date(fixing.anchor) - problem.contract.valuation_date) as f64 / 365.0;
            if t_eff > t_cont + 1e-14 {
                return Err(invalid("VWAP fixing chronology is not backward compatible"));
            }
            // Roll every strike continuation to this fixing's effective date,
            // applying the post-action conversion obstacle on its own strike.
            for (m, _) in strike_nodes.iter().enumerate() {
                event_context.notice_index = Some(m);
                let (grid_v, grid_c) = &mut cont_grids[m];
                cont_strikes[m] = evolve_hist(
                    &eb,
                    grid_v,
                    grid_c,
                    t_eff,
                    t_cont,
                    cont_strikes[m],
                    key,
                    problem.contract,
                    request,
                    &mut diag,
                    &mut event_context,
                    &mut basis_cache,
                    None,
                )?;
                key = key.saturating_add(1);
            }
            event_context.notice_index = Some(strike_nodes.len());
            cont_current_strike = evolve_hist(
                &eb,
                &mut cont_current0.0,
                &mut cont_current0.1,
                t_eff,
                t_cont,
                cont_current_strike,
                key,
                problem.contract,
                request,
                &mut diag,
                &mut event_context,
                &mut basis_cache,
                None,
            )?;
            key = key.saturating_add(1);
            let t_stop = if active_position > 0 {
                let next = &problem.fixings[active_indices[active_position - 1]];
                (next.effective_date - problem.contract.valuation_date) as f64 / 365.0
            } else {
                0.0
            };
            if active_position > 0 {
                let mut next_grids = Vec::with_capacity(strike_nodes.len());
                let post_values: Vec<_> = cont_grids.iter().map(|x| x.0.clone()).collect();
                let post_cash: Vec<_> = cont_grids.iter().map(|x| x.1.clone()).collect();
                for (m, _) in strike_nodes.iter().enumerate() {
                    let incoming = cont_strikes[m];
                    next_grids.push(stream_fixing_grid(
                        problem,
                        prepared,
                        fixing_index,
                        &eb,
                        &parts.legal,
                        request,
                        strike_nodes,
                        &post_values,
                        &post_cash,
                        &cont_grids[m].0,
                        &cont_grids[m].1,
                        incoming,
                        t_anchor,
                        t_eff,
                        t_stop,
                        &mut diag,
                        &mut key,
                        &parts.maps,
                        &parts.times,
                        &parts.projection_times,
                        &mut basis_cache,
                        &mut cont_strikes[m],
                        &notice_values,
                        Some(m),
                    )?);
                }
                let next_current = stream_fixing_grid(
                    problem,
                    prepared,
                    fixing_index,
                    &eb,
                    &parts.legal,
                    request,
                    strike_nodes,
                    &post_values,
                    &post_cash,
                    &cont_current0.0,
                    &cont_current0.1,
                    cont_current_strike,
                    t_anchor,
                    t_eff,
                    t_stop,
                    &mut diag,
                    &mut key,
                    &parts.maps,
                    &parts.times,
                    &parts.projection_times,
                    &mut basis_cache,
                    &mut cont_current_strike,
                    &notice_values,
                    Some(strike_nodes.len()),
                )?;
                cont_grids = next_grids;
                cont_current0 = next_current;
                t_cont = t_stop;
            } else {
                let post_values: Vec<_> = cont_grids.iter().map(|x| x.0.clone()).collect();
                let post_cash: Vec<_> = cont_grids.iter().map(|x| x.1.clone()).collect();
                let (grid_v, grid_c) = stream_fixing_grid(
                    problem,
                    prepared,
                    fixing_index,
                    &eb,
                    &parts.legal,
                    request,
                    strike_nodes,
                    &post_values,
                    &post_cash,
                    &cont_current0.0,
                    &cont_current0.1,
                    cont_current_strike,
                    t_anchor,
                    t_eff,
                    0.0,
                    &mut diag,
                    &mut key,
                    &parts.maps,
                    &parts.times,
                    &parts.projection_times,
                    &mut basis_cache,
                    &mut cont_current_strike,
                    &notice_values,
                    Some(strike_nodes.len()),
                )?;
                let root = eb.seed(problem.market.spot, EbTwoNameRiskParameter::Spot);
                let h = parts.legal.initial;
                result = Some((
                    eb.interpolate(&grid_v[h], 0, root)?,
                    eb.interpolate(&grid_c[h], 0, root)?,
                ));
                t_cont = 0.0;
            }
        }
    }
    let (price, cash) = result.ok_or_else(|| invalid("VWAP fixing stream is empty"))?;
    diag.peak_cells = diag.peak_cells.max(eb.peak.get());
    diag.transport_work = diag.transport_work.max(eb.work.get());
    diag.pending_cohorts = eb.cohorts.get();
    Ok((
        price,
        cash,
        VwapDiagnostics {
            peak_cells: diag.peak_cells,
            transport_work: diag.transport_work,
            pending_cohorts: diag.pending_cohorts,
            mass_residual: diag.mass_residual,
            accumulator_residual: diag.accumulator_residual,
            stock_residual: eb.martingale.get(),
            poisson_tail: eb.tail.get(),
            kinks: eb.kinks.get(),
            ties: eb.exercise_ties.get(),
        },
    ))
}

pub fn price_cb_vwap_rolling_reset_with_tangents(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    request: &CbVwapRollingResetTangentRequest<'_>,
) -> Result<CbVwapRollingResetReport, CbPricingError> {
    validate_request(problem, prepared, request)?;
    let (price, cash, diagnostics) = solve_vwap_pide(problem, prepared, request.parameters, false)?;
    let mut transport_work = diagnostics.transport_work.max(prepared.transport_work);
    let mut sensitivities = Vec::with_capacity(request.parameters.len());
    let mut unavailable = [false; 32];
    for (lane, parameter) in request.parameters.iter().enumerate() {
        if diagnostics.kinks[lane] || diagnostics.ties[lane] {
            let (shadow_price, shadow_cash, shadow) =
                solve_vwap_pide(problem, prepared, std::slice::from_ref(parameter), true)?;
            transport_work = transport_work
                .checked_add(shadow.transport_work.max(prepared.transport_work))
                .ok_or_else(|| limit("VWAP shadow transport-work overflow"))?;
            unavailable[lane] = (price.val - shadow_price.val).abs()
                > 1e-10 * (1.0 + price.val.abs())
                || (price.d[lane] - shadow_price.d[0]).abs()
                    > 1e-10
                        * (1.0
                            + price.val.abs()
                            + price.d[lane].abs().max(shadow_price.d[0].abs()))
                || (cash.d[lane] - shadow_cash.d[0]).abs()
                    > 1e-10
                        * (1.0 + cash.val.abs() + cash.d[lane].abs().max(shadow_cash.d[0].abs()));
        }
    }
    for (lane, &parameter) in request.parameters.iter().enumerate() {
        let status = parameter_status(problem, prepared, parameter)?;
        let status = if unavailable[lane] {
            if diagnostics.ties[lane] || matches!(status, DeliveryDerivativeStatus::ExerciseTie) {
                DeliveryDerivativeStatus::ExerciseTie
            } else {
                DeliveryDerivativeStatus::InterpolationKnot
            }
        } else {
            status
        };
        sensitivities.push(CbVwapRollingResetSensitivity {
            parameter,
            dirty_value: (!unavailable[lane]).then_some(price.d[lane]),
            cash_component: (!unavailable[lane]).then_some(cash.d[lane]),
            status,
        });
    }
    if !price.val.is_finite() || !cash.val.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(CbVwapRollingResetReport {
        dirty_value: price.val,
        cash_component: cash.val,
        sensitivities,
        history_states: parts_history_states(problem, prepared)?,
        peak_active_cells: diagnostics.peak_cells.max(prepared.peak_active_cells),
        transport_work,
        pending_cohorts: diagnostics.pending_cohorts,
        max_mass_residual: diagnostics.mass_residual,
        max_stock_moment_residual: diagnostics.stock_residual,
        max_accumulator_moment_residual: diagnostics.accumulator_residual,
        poisson_series_error_bound: diagnostics.poisson_tail,
    })
}

fn parts_history_states(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
) -> Result<usize, CbPricingError> {
    let budget =
        prepared.numerics.pide.max_legal_states.min(
            prepared.numerics.pide.afv.max_working_cells / (prepared.spots.len() * 4 * 33).max(1),
        );
    Ok(super::rolling_delivery::legal(problem.contract, budget.max(1))?.count)
}
