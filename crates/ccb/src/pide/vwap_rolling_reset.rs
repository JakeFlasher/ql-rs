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

// Keep limit/VWAP and bond-halt queue kernels as sibling modules re-exported
// through `pide.rs` without widening the crate-root module manifest.
#[path = "limit_vwap.rs"]
pub mod limit_vwap;
pub use limit_vwap::*;
#[path = "bond_halt_queue.rs"]
pub mod bond_halt_queue;
pub use bond_halt_queue::*;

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
    pad: f64,
}

#[derive(Clone, Debug)]
struct PreparedFixing {
    dates: Vec<Date>,
    slice_times: Vec<Vec<(f64, f64)>>,
    numerator19: Option<AccumulatorChart>,
    numerator1: Option<AccumulatorChart>,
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

    fn same_schedule(&self, fixing: &CbVwapRollingResetFixing<'_>) -> bool {
        self.reset_index == fixing.reset_index
            && self.board_notice_date == fixing.board_notice_date
            && self.anchor == fixing.anchor
            && self.effective_date == fixing.effective_date
    }

    fn matches(&self, fixing: &CbVwapRollingResetFixing<'_>) -> bool {
        self.same_schedule(fixing)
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
    history: rolling_delivery::HistoryProjection,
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
            subscription_price: price,
            rights_ratio: ratio,
            ..
        }
        | CorporateAction::AdditionalIssue {
            issue_price: price,
            additional_ratio: ratio,
            ..
        } if price.is_finite() && ratio.is_finite() && *ratio >= 0.0 => {
            let denominator = 1.0 + *ratio;
            (
                1.0 / denominator,
                *ratio * *price / denominator,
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
}

fn reachable_range(
    contract: &ResolvedConvertibleBond,
    statuses: &[CbRollingObservationSession],
    fixing: &CbVwapRollingResetFixing<'_>,
    spot_hi: f64,
    sessions: Range<usize>,
) -> Result<Reachable, CbPricingError> {
    let mut lo = 0.0;
    let mut hi = 0.0;
    let mut volume = 0.0;
    let mut active = false;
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
        } else if !matches!(
            status,
            crate::state::ObservationStatus::Suspended | crate::state::ObservationStatus::NoTrade
        ) {
            for slice in session.future_volume {
                let dv = slice.volume_rate * (slice.end_time - slice.start_time);
                if dv > 0.0 {
                    active = true;
                }
                let e0 = dv * beta;
                let e1 = dv * (alpha * spot_hi + beta);
                lo += e0.min(e1);
                hi += e0.max(e1);
                volume += gamma * dv;
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() || !volume.is_finite() || lo > hi {
        return Err(invalid("future VWAP accumulator envelope is nonfinite"));
    }
    Ok(Reachable {
        lo,
        hi,
        volume,
        active,
    })
}

fn prepare_chart(
    reach: Reachable,
    nodes: &[f64],
    name: &str,
) -> Result<Option<AccumulatorChart>, CbPricingError> {
    if !reach.active {
        return Ok(None);
    }
    validate_nodes(nodes, name)?;
    let (lo, hi) = (reach.lo, reach.hi);
    if nodes[0] > lo || *nodes.last().unwrap() < hi {
        return Err(invalid("accumulator nodes do not cover reachable envelope"));
    }
    let span = hi - lo;
    if span <= 0.0 {
        return Err(invalid("future VWAP accumulator envelope is degenerate"));
    }
    let node_span = *nodes.last().unwrap() - nodes[0];
    if !node_span.is_finite() || !span.is_finite() {
        return Err(invalid("nonfinite VWAP accumulator width"));
    }
    let normalized = nodes.iter().map(|x| (*x - nodes[0]) / node_span).collect();
    Ok(Some(AccumulatorChart {
        terminal_min: lo,
        terminal_max: hi,
        normalized,
        pad: 0.05 * node_span,
    }))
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
    let (spot_lo, spot_hi) = numerics.positive_spot_bounds;
    if !problem.market.spot.is_finite()
        || problem.market.spot < 0.
        || problem.market.spot > spot_hi
        || (problem.market.spot > 0. && problem.market.spot < spot_lo)
    {
        return Err(invalid("invalid VWAP rolling reset geometry"));
    }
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
            // A decimal tick can have a binary quotient just above an integer.
            let overflow = || invalid("VWAP reset floor exceeds exact tick domain");
            let (n, d) = crate::state::decimal_ratio(floor).ok_or_else(overflow)?;
            let (tn, td) = crate::state::decimal_ratio(tick_size).ok_or_else(overflow)?;
            let ticks = n
                .checked_mul(td)
                .ok_or_else(overflow)?
                .div_ceil(d.checked_mul(tn).ok_or_else(overflow)?);
            Ok(ticks.checked_mul(tn).ok_or_else(overflow)? as f64 / td as f64)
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
        && (numerics.frozen_floor_nodes.len() < 2
            || floor_lo < numerics.frozen_floor_nodes[0] - tol
            || floor_hi > *numerics.frozen_floor_nodes.last().unwrap() + tol)
    {
        return Err(invalid(
            "frozen_floor_nodes do not cover reachable VWAP floor",
        ));
    }
    Ok(())
}

fn validate_fixing(
    problem: &CbVwapRollingResetProblem<'_>,
    numerics: &CbVwapRollingResetNumerics,
    fixing: &CbVwapRollingResetFixing<'_>,
    prepared: Option<&PreparedFixing>,
) -> Result<(Reachable, Reachable, f64), CbPricingError> {
    let anchor = fixing_date(fixing.anchor);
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
    validate_vwap_status_join(problem.future_sessions, fixing)?;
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
    let anchor_time = (anchor - problem.contract.valuation_date) as f64 / 365.0;
    for (s, session) in fixing.sessions.iter().enumerate() {
        if !problem.contract.calendar.is_business_day(session.date)?
            || session.date >= anchor
            || session.date > problem.contract.spec.spec.maturity_date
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
    }
    let range = |sessions| {
        reachable_range(
            problem.contract,
            problem.future_sessions,
            fixing,
            numerics.positive_spot_bounds.1,
            sessions,
        )
    };
    let (u, l) = (range(0..19)?, range(19..20)?);
    if let Some(p) = prepared {
        for (reach, chart) in [(u, &p.numerator19), (l, &p.numerator1)] {
            if reach.active != chart.is_some()
                || chart.as_ref().is_some_and(|chart| {
                    reach.lo < chart.terminal_min - chart.pad
                        || reach.hi > chart.terminal_max + chart.pad
                })
            {
                return Err(invalid(
                    "VWAP projection query outside prepared chart envelope",
                ));
            }
        }
    }
    let volume20 = u.volume + l.volume;
    if !volume20.is_finite() || volume20 <= 0. || l.volume <= 0. {
        return Err(invalid("VWAP denominator is zero or nonfinite"));
    }
    let floor = |first: f64, last: f64| {
        ((first + last) / volume20)
            .max(last / l.volume)
            .max(fixing.contractual_price_floor)
            .max(fixing.audited_bps)
    };
    let floor_min = floor(u.lo, l.lo);
    let floor_max = floor(u.hi, l.hi);
    if !floor_min.is_finite() || !floor_max.is_finite() || floor_min > floor_max {
        return Err(invalid("nonfinite VWAP reset floor range"));
    }
    validate_prepared_projection_ranges(problem, fixing, numerics, floor_min, floor_max)?;
    Ok((u, l, floor_min))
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
        let (u, l, _) = validate_fixing(problem, numerics, fixing, None)?;
        previous_effective = Some(fixing.effective_date);
        prepared_fixings.push(PreparedFixing {
            dates: fixing.sessions.iter().map(|session| session.date).collect(),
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
            numerator19: prepare_chart(u, &numerics.numerator19_nodes, "numerator19_nodes")?,
            numerator1: prepare_chart(l, &numerics.numerator1_nodes, "numerator1_nodes")?,
        });
    }
    let max_axis = prepared_fixings.iter().try_fold(1, |peak, f| {
        f.numerator19
            .as_ref()
            .map_or(1, |x| x.normalized.len())
            .checked_mul(f.numerator1.as_ref().map_or(1, |x| x.normalized.len()))
            .map(|axes| axes.max(peak))
            .ok_or_else(|| limit("VWAP accumulator size overflow"))
    })?;
    let history_bound =
        super::rolling_delivery::legal(problem.contract, numerics.pide.max_legal_states.max(1))?
            .count
            .max(1);
    let lanes = numerics.max_tangent_lanes.saturating_add(1);
    let spot_count = numerics
        .pide
        .afv
        .spot_nodes
        .checked_add(1)
        .ok_or_else(|| limit("VWAP spot grid overflow"))?;
    let peak_active_cells = spot_count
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
    let mut spots = Vec::new();
    spots
        .try_reserve_exact(spot_count)
        .map_err(|_| limit("VWAP spot grid allocation failed"))?;
    spots.push(0.);
    for i in 0..numerics.pide.afv.spot_nodes {
        let spot =
            spot_lo + (spot_hi - spot_lo) * i as f64 / (numerics.pide.afv.spot_nodes - 1) as f64;
        if !spot.is_finite() || spot <= spots[i] {
            return Err(invalid("VWAP spot grid must be increasing and finite"));
        }
        spots.push(spot);
    }
    Ok(PreparedCbVwapRollingReset {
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
    .map(|_| ())
}

fn validate_request(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    request: &CbVwapRollingResetTangentRequest<'_>,
) -> Result<Vec<f64>, CbPricingError> {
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
    if prepared.fixings.len() != problem.fixings.len() {
        return Err(invalid("VWAP prepared topology changed"));
    }
    let mut floors = Vec::new();
    for ((pf, bound), fixing) in prepared
        .fixings
        .iter()
        .zip(&prepared.bound_fixings)
        .zip(problem.fixings)
    {
        if !bound.same_schedule(fixing)
            || pf
                .dates
                .iter()
                .copied()
                .ne(fixing.sessions.iter().map(|session| session.date))
            || pf
                .slice_times
                .iter()
                .zip(fixing.sessions)
                .any(|(times, s)| {
                    s.realized.is_some() != (s.date <= problem.contract.valuation_date)
                        || times
                            .iter()
                            .copied()
                            .ne(s.future_volume.iter().map(|x| (x.start_time, x.end_time)))
                })
        {
            return Err(invalid("VWAP prepared session topology changed"));
        }
        let (_, _, floor) = validate_fixing(problem, &prepared.numerics, fixing, Some(pf))?;
        if !request.parameters.is_empty() {
            floors.push(floor);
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
    Ok(floors)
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
    if !target.val.is_finite()
        || !pad.is_finite()
        || target.val < grid[0] - pad
        || target.val > *grid.last().unwrap() + pad
    {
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
        }
        rounded = jc(rounded_floor(rounded.val, fixing.rounding)?);
    }
    if rounded.val > cap.val + tol {
        return Ok(None);
    }
    Ok(Some(rounded))
}

struct ChartFloorContext<'a> {
    fixing: &'a CbVwapRollingResetFixing<'a>,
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
    max_tie(
        context.eb,
        max_tie(context.eb, v20, v1),
        max_tie(context.eb, contractual, audited),
    )
}

fn parameter_status(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    floors: &[f64],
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
        let max = floors[k];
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

fn choose_pair_hard(
    eb: &EbContext<'_>,
    branches: &mut rolling_delivery::HistoryProjection,
    a: (VwapJet, VwapJet),
    b: (VwapJet, VwapJet),
    maximum: bool,
) -> (VwapJet, VwapJet) {
    if a.0.val == b.0.val {
        // Keep the first claim at equality. A directional repricing uses
        // the winning price slope, and takes its entire cash component.
        if a.0.d != b.0.d || a.1.d != b.1.d {
            eb.reverse_exercise_tie(a.0, a.1, b.0, b.1);
            branches.mark(eb, a.0 - b.0);
            if let Some((j, left)) = branches.side
                && a.0.d[j] != b.0.d[j]
                && (b.0.d[j] > a.0.d[j]) == (maximum != left)
            {
                return b;
            }
        }
        a
    } else if (b.0.val > a.0.val) == maximum {
        b
    } else {
        a
    }
}

fn conversion_delivery_terms(
    eb: &EbContext<'_>,
    contract: &ResolvedConvertibleBond,
    date: Date,
    strike: VwapJet,
    delivery: &ResolvedConversionDelivery,
    request: &[CbVwapRollingResetRiskParameter],
    branches: &mut rolling_delivery::HistoryProjection,
) -> Result<(VwapJet, VwapJet), CbPricingError> {
    let principal = contract
        .outstanding_principal_after_events_at((date - contract.valuation_date) as f64 / 365.0);
    let claim = ratio_multiplier_jet(contract, request) * principal;
    let spec = &contract.spec.spec;
    let mut shares = delivery.shares;
    // The resolver already floored the exact contractual decimal ratio.
    // Preserve both nominal amounts and differentiate only the residual.
    let mut cash = claim - strike * shares;
    cash.val = delivery.fixed_cash;
    if shares > 0.0 && cash.d.iter().any(|d| *d != 0.0) {
        let residual = if spec.conversion.accrued_interest
            || spec.conversion_settlement.accrued_interest_on_conversion
        {
            crate::resolve::conversion_entitlement(contract, date, 1.0, strike.val)?.1
        } else {
            delivery.fixed_cash
        };
        if residual == 0.0 {
            // A separately quoted ratio scales the claim with its initial
            // price. Here claim = shares * strike exactly, so differentiate
            // that scale without first rounding ratio / face * principal.
            if !is_nominal_ratio(contract)
                && let Some(j) = request
                    .iter()
                    .position(|p| *p == CbVwapRollingResetRiskParameter::InitialConversionPrice)
            {
                cash.d[j] = shares * (strike.val / spec.conversion.initial_price - strike.d[j]);
            }
            branches.mark(eb, cash);
            if let Some((j, left)) = branches.side
                && cash.d[j] != 0.0
                && (cash.d[j] > 0.0) == left
            {
                shares -= 1.0;
                cash += strike;
            }
        }
    }
    if !spec.conversion.fractional_cash_in_lieu
        || !spec.conversion_settlement.fractional_cash_in_lieu
    {
        cash = jc(delivery.fixed_cash);
    }
    Ok((jc(shares), cash))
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
fn conversion_election(
    eb: &EbContext<'_>,
    cache: &mut BTreeMap<(Date, Date), EbBasis>,
    contract: &ResolvedConvertibleBond,
    date: Date,
    strike: VwapJet,
    forced: bool,
    request: &[CbVwapRollingResetRiskParameter],
    branches: &mut rolling_delivery::HistoryProjection,
    quote: Option<rolling_delivery::ValuationQuote<'_>>,
) -> Result<(Vec<VwapJet>, Vec<VwapJet>), CbPricingError> {
    let ratio_multiplier = ratio_multiplier_jet(contract, request);
    let principal = contract
        .outstanding_principal_after_events_at((date - contract.valuation_date) as f64 / 365.0);
    let ratio = principal * ratio_multiplier.val / strike.val;
    let delivery = resolve_delivery_election(
        contract,
        date,
        1.0,
        quote.map_or(eb.market.spot, |q| q.spot.val),
        &eb.pending_policy(),
        forced,
        Some((strike.val, ratio)),
    )?;
    let (shares, fixed_cash) =
        conversion_delivery_terms(eb, contract, date, strike, &delivery, request, branches)?;
    let n = eb.spots.len();
    if let Some(q) = quote
        && delivery.settlement_date == date
    {
        return Ok(q.immediate(shares, fixed_cash, 4 * n));
    }
    // A given conversion strike has the same delivery in every history.
    let basis = match cache.entry((date, delivery.settlement_date)) {
        std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::btree_map::Entry::Vacant(e) => {
            e.insert(eb.pending(date, delivery.settlement_date)?)
        }
    };
    let mut values = vec![jc(0.0); 4 * n];
    let mut cash = values.clone();
    for i in 0..4 * n {
        let state = i / n;
        if state != 0 && state != 2 {
            continue;
        }
        let spot = if state == 0 { eb.stock(i % n) } else { jc(0.0) };
        let election = spot * shares + fixed_cash;
        let fixed = basis.cash[i] * fixed_cash + basis.recovery[i] * election;
        values[i] = basis.share[i] * shares + fixed;
        cash[i] = basis.share_cash[i] * shares + fixed;
    }
    if let Some(q) = quote {
        q.project(&mut values)?;
        q.project(&mut cash)?;
    }
    Ok((values, cash))
}

fn trigger_barrier(
    owner: usize,
    rule: TriggerRule,
    strike: VwapJet,
    request: &[CbVwapRollingResetRiskParameter],
) -> VwapJet {
    seed_param(
        rule.threshold,
        CbVwapRollingResetRiskParameter::Rolling(
            CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(owner),
        ),
        request,
    ) * strike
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
    let status = joined_observation_status(context.problem.future_sessions, date);
    let traded = matches!(
        status,
        crate::state::ObservationStatus::Traded | crate::state::ObservationStatus::LimitHit
    );
    let barrier = |owner, rule| trigger_barrier(owner, rule, strike, context.request);
    let barriers: Vec<_> = context
        .legal
        .triggers
        .iter()
        .enumerate()
        .filter(|(_, layer)| traded && layer.observes(date))
        .map(|(owner, layer)| (layer.space.rule.threshold, barrier(owner, layer.space.rule)))
        .collect();
    eb.affine.borrow_mut().clear();
    let old = (values.clone(), cash.clone());
    let n = eb.spots.len();
    let side = diag.history.side;
    let average = context.projection == CbVwapRollingProjection::CellAverage;
    for history in 0..context.legal.count {
        for i in 0..4 * n {
            (values[history][i], cash[history][i]) =
                diag.history
                    .cell(eb, &old, i, &barriers, strike.val, average, |piece| {
                        eb.observed_history(
                            context.problem.contract,
                            context.legal,
                            history,
                            date,
                            piece,
                            status,
                            side,
                            barrier,
                        )
                    })?;
        }
    }
    diag.mass_residual = diag.mass_residual.max(diag.history.mass_error);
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
    branches: &mut rolling_delivery::HistoryProjection,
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
    let quote = (date == context.problem.contract.valuation_date
        && (forced || voluntary || events.iter().any(|e| e.kind.is_exercise())))
    .then(|| rolling_delivery::ValuationQuote::new(eb, context.problem.market.spot, 0));
    if !terminal
        && !mandatory
        && let Some(q) = quote
    {
        q.project_grid(values, cash)?;
    }
    let conversion = if forced || voluntary {
        Some(conversion_election(
            eb,
            cache,
            context.problem.contract,
            legal_date,
            conversion_strike,
            forced,
            context.request,
            branches,
            quote,
        )?)
    } else {
        None
    };
    let n = eb.spots.len();
    let common = if put_claim || context.notice.is_some_and(|claim| claim.start == date) {
        0.0
    } else {
        crate::resolve::common_due_cash(context.problem.contract, events)
    };
    let redemption = if context.notice.is_some() {
        0.0
    } else {
        crate::resolve::final_redemption_cash(context.problem.contract, events)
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
            let active_election = conversion.as_ref();
            if mandatory {
                if let Some((ev, ec)) = &conversion {
                    value = ev[i];
                    cash_value = ec[i];
                }
            } else {
                for event in context.problem.contract.rollback_events(events) {
                    let trigger = match event.kind {
                        EventKind::IssuerCall { trigger, .. } if context.notice.is_none() => {
                            trigger
                        }
                        EventKind::HolderPut { trigger, .. }
                            if !put_claim
                                && context.notice.is_none_or(|cl| {
                                    cl.start < date && context.problem.clauses.puts_during_notice
                                }) =>
                        {
                            trigger
                        }
                        _ => continue,
                    };
                    if trigger.is_some() {
                        let owner = crate::resolve::clause_owner(context.problem.contract, event)?;
                        let layer = context
                            .legal
                            .triggers
                            .iter()
                            .find(|t| t.owner == owner)
                            .ok_or_else(|| invalid("missing VWAP exercise owner"))?;
                        if !layer.active((history / layer.stride) % layer.space.state_count) {
                            continue;
                        }
                    }
                    match event.kind {
                        EventKind::IssuerCall { price, .. } => {
                            let ceiling =
                                if let Some((nv, nb)) = notice_grids(context, &event.source_id) {
                                    (nv[history][i], nb[history][i])
                                } else if let Some((ev, ec)) = active_election {
                                    choose_pair_hard(
                                        eb,
                                        branches,
                                        (jc(price), jc(price)),
                                        (ev[i], ec[i]),
                                        true,
                                    )
                                } else {
                                    (jc(price), jc(price))
                                };
                            (value, cash_value) =
                                choose_pair_hard(eb, branches, (value, cash_value), ceiling, false);
                        }
                        EventKind::HolderPut { price, .. } => {
                            let put = notice_grids(context, &event.source_id)
                                .map_or((jc(price), jc(price)), |(nv, nb)| {
                                    (nv[history][i], nb[history][i])
                                });
                            (value, cash_value) =
                                choose_pair_hard(eb, branches, (value, cash_value), put, true);
                        }
                        _ => {}
                    }
                }
                // Holder conversion remains available after an issuer call
                // or put unless mandatory conversion already won the conflict.
                if let Some((ev, ec)) = active_election {
                    (value, cash_value) =
                        choose_pair_hard(eb, branches, (value, cash_value), (ev[i], ec[i]), true);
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
    // post_action_hist initializes every terminal state, including dated default.
    let mut values = vec![vec![jc(0.0); 4 * n]; legal.count];
    let mut cash = values.clone();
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
        &mut diag.history,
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
            out_strike = post_action_hist(
                eb,
                context,
                &mut diag.history,
                cache,
                date,
                out_strike,
                values,
                cash,
                false,
            )?;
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

fn tensor_shape(upper: usize, lower: usize, legal_count: usize, n: usize) -> Tensor {
    (0..upper)
        .map(|_| {
            (0..lower)
                .map(|_| vec![vec![jc(0.0); 4 * n]; legal_count])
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

#[derive(Clone, Copy)]
enum VwapAxis {
    First19,
    Last,
}

#[allow(clippy::too_many_arguments)]
fn pull_axis(
    axis: VwapAxis,
    eb: &EbContext<'_>,
    projection: CbVwapRollingProjection,
    values: &Tensor,
    cash: &Tensor,
    grid: &[f64],
    pad: f64,
    dv: VwapJet,
    rebase_alpha: f64,
    rebase_beta: f64,
    initial: Option<VwapJet>,
    diag: &mut VwapDiagnostics,
) -> Result<(Tensor, Tensor), CbPricingError> {
    // At the first future slice the incoming numerator is already known.
    let destination: &[f64] = if initial.is_some() { &[0.0] } else { grid };
    let (nu, nl) = match axis {
        VwapAxis::First19 => (destination.len(), values[0].len()),
        VwapAxis::Last => (values.len(), destination.len()),
    };
    let n = eb.spots.len();
    let legal_count = values[0][0].len();
    let mut out = tensor_shape(nu, nl, legal_count, n);
    let mut out_cash = out.clone();
    let coordinate: Vec<_> = grid.iter().map(|x| jc(*x)).collect();
    let unit = vec![jc(1.0); grid.len()];
    let mut line = vec![jc(0.0); grid.len()];
    let mut line_cash = vec![jc(0.0); grid.len()];
    for u in 0..nu {
        for l in 0..nl {
            let q = match axis {
                VwapAxis::First19 => u,
                VwapAxis::Last => l,
            };
            let half = axis_cell_half(destination, q, projection);
            let base = initial.unwrap_or_else(|| jc(destination[q]));
            for h in 0..legal_count {
                for i in 0..4 * n {
                    let state = i / n;
                    let j = i % n;
                    let spot = if state < 2 { eb.stock(j) } else { jc(0.0) };
                    let restated_spot = spot * rebase_alpha + jc(rebase_beta);
                    let increment = dv * (0.5 * restated_spot);
                    let target = base + increment;
                    // The initial balance is observed. All other pulls translate
                    // the entire grid, so its outer cells can extend beyond the
                    // terminal envelope by exactly one half-slice increment.
                    let extent = if initial.is_some() {
                        pad
                    } else {
                        increment.val.abs()
                    };
                    let sample = |line: &[VwapJet]| {
                        interpolate_axis(
                            grid,
                            extent,
                            projection,
                            eb.left.get(),
                            eb,
                            line,
                            target,
                            half,
                        )
                    };
                    let actual_coordinate = sample(&coordinate)?;
                    let residual = (actual_coordinate.val - target.val).abs()
                        / (1.0 + target.val.abs() + (0.5 * dv.val * restated_spot.val).abs());
                    diag.accumulator_residual = diag.accumulator_residual.max(residual);
                    let mass = sample(&unit)?;
                    diag.mass_residual = diag.mass_residual.max((mass.val - 1.0).abs());
                    for (r, value) in line.iter_mut().enumerate() {
                        let (row, col) = match axis {
                            VwapAxis::First19 => (r, l),
                            VwapAxis::Last => (u, r),
                        };
                        *value = values[row][col][h][i];
                        line_cash[r] = cash[row][col][h][i];
                    }
                    out[u][l][h][i] = sample(&line)?;
                    out_cash[u][l][h][i] = sample(&line_cash)?;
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
    if t_effective > t_anchor && (pf.numerator19.is_some() || pf.numerator1.is_some()) {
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
    let (nu, nl) = (u_grid.len(), l_grid.len());
    let mut values = tensor_shape(nu, nl, legal.count, eb.spots.len());
    let mut cash = values.clone();
    let mut reset_current = incoming_at_anchor;
    for uq in 0..nu {
        for lq in 0..nl {
            let u = if pf.numerator19.is_some() {
                jc(u_grid[uq])
            } else {
                hist_u
            };
            let l = if pf.numerator1.is_some() {
                jc(l_grid[lq])
            } else {
                hist_l
            };
            let floor = chart_floor(
                ChartFloorContext {
                    fixing,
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
            let (mut app, mut app_cash) = if t_effective > t_anchor
                && (pf.numerator19.is_some() || pf.numerator1.is_some())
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
            if t_effective > t_anchor && !(pf.numerator19.is_some() || pf.numerator1.is_some()) {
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
                        eb.observed_history(
                            problem.contract,
                            legal,
                            h,
                            anchor_date,
                            [jc(spot); 2],
                            anchor_status,
                            diag.history.side,
                            |owner, rule| {
                                let b = trigger_barrier(owner, rule, reset_current, request);
                                if b.val == spot
                                    && matches!(
                                        anchor_status,
                                        crate::state::ObservationStatus::Traded
                                            | crate::state::ObservationStatus::LimitHit
                                    )
                                {
                                    diag.history.mark(eb, b);
                                }
                                b
                            },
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
    // A volume slice can start exactly at valuation. Pull its opening
    // balance back before comparing the known claims at that close.
    context.projection_times = &projection_times[projection_times.partition_point(|t| *t <= 0.0)..];
    let mut current = t_anchor;
    // Roll back the last session first. Only the preceding 19 can have a
    // realized balance when their future volume begins.
    for (axis, chart, grid, sessions, opening) in [
        (VwapAxis::Last, &pf.numerator1, &l_grid, 19..20, jc(0.0)),
        (VwapAxis::First19, &pf.numerator19, &u_grid, 0..19, hist_u),
    ] {
        let Some(chart) = chart else { continue };
        let first = first_future_slice(fixing, sessions.clone());
        // The known opening balance excludes the price shifts of later
        // increments. The prepared terminal chart already includes them.
        let mut future_shift = 0.0_f64;
        for session_index in sessions.rev() {
            let session = &fixing.sessions[session_index];
            for (m, slice) in session.future_volume.iter().enumerate().rev() {
                let dv = volume_jet(fixing, fixing_index, session_index, slice, request);
                if dv.val == 0.0 {
                    continue;
                }
                let (rebase_alpha, rebase_beta, _) =
                    session_rebase_factors_with_actions(problem.contract, fixing, session.date);
                let initial = (first == Some((session_index, m))).then_some(opening);
                // Split the volume increment equally across the two endpoints.
                for (left, right, seed) in [
                    (slice.end_time, current, None),
                    (slice.start_time, slice.end_time, initial),
                ] {
                    reset_current = evolve_tensor(
                        eb,
                        problem.contract,
                        &mut values,
                        &mut cash,
                        left,
                        right,
                        reset_current,
                        key,
                        diag,
                        request,
                        &mut context,
                        cache,
                        Some(anchor_date),
                    )?;
                    (values, cash) = pull_axis(
                        axis,
                        eb,
                        projection,
                        &values,
                        &cash,
                        grid,
                        chart.pad + future_shift.abs(),
                        dv,
                        rebase_alpha,
                        rebase_beta,
                        seed,
                        diag,
                    )?;
                    future_shift += dv.val * (0.5 * rebase_beta);
                    eb.affine.borrow_mut().clear();
                }
                current = slice.start_time;
            }
        }
    }
    let at_stop = evolve_tensor(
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
    if t_stop == 0.0 && t_anchor > 0.0 {
        reset_current = post_action_hist(
            eb,
            &mut context,
            &mut diag.history,
            cache,
            problem.contract.valuation_date,
            at_stop,
            &mut values[0][0],
            &mut cash[0][0],
            false,
        )?;
    }
    *incoming_strike_out = reset_current;
    Ok((values[0][0].clone(), cash[0][0].clone()))
}

fn solve_vwap_pide(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    request: &[CbVwapRollingResetRiskParameter],
    shadow: Option<bool>,
) -> Result<VwapResult, CbPricingError> {
    charge_pide_work(1, 0)?;
    let parts = make_eb_parts(problem, prepared, request)?;
    let eb = EbContext {
        contract: Some(problem.contract),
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
        left: Cell::new(shadow.unwrap_or_default()),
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
    diag.history.side = shadow.map(|left| (0, left));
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
                &mut diag.history,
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
            if claim.start == problem.contract.valuation_date && claim.start < claim.end {
                rolling_delivery::ValuationQuote::new(&eb, problem.market.spot, 0)
                    .project_grid(&mut notice_v, &mut notice_c)?;
            }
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
            stock_residual: eb.martingale.get(),
            poisson_tail: eb.tail.get(),
            kinks: eb.kinks.get(),
            ties: eb.exercise_ties.get(),
            ..diag
        },
    ))
}

pub fn price_cb_vwap_rolling_reset_with_tangents(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedCbVwapRollingReset,
    request: &CbVwapRollingResetTangentRequest<'_>,
) -> Result<CbVwapRollingResetReport, CbPricingError> {
    let floors = validate_request(problem, prepared, request)?;
    let (mut price, mut cash, diagnostics) =
        solve_vwap_pide(problem, prepared, request.parameters, None)?;
    let mut transport_work = diagnostics.transport_work.max(prepared.transport_work);
    let mut sensitivities = Vec::with_capacity(request.parameters.len());
    let mut unavailable = [false; 32];
    for (lane, parameter) in request.parameters.iter().enumerate() {
        if diagnostics.kinks[lane] || diagnostics.ties[lane] {
            let mut replay = |left| {
                let (v, b, shadow) = solve_vwap_pide(
                    problem,
                    prepared,
                    std::slice::from_ref(parameter),
                    Some(left),
                )?;
                transport_work = transport_work
                    .checked_add(shadow.transport_work.max(prepared.transport_work))
                    .ok_or_else(|| limit("VWAP shadow transport-work overflow"))?;
                Ok::<_, CbPricingError>((v, b))
            };
            let (v, b) = replay(true)?;
            if diagnostics.history.knots[lane] {
                // Event ties and split cuts require both physical directions.
                // Keep the contractual primal independent of request order.
                let (right, floor) = replay(false)?;
                let changed =
                    |a: f64, b: f64| (a - b).abs() > 32.0 * f64::EPSILON * a.abs().max(b.abs());
                unavailable[lane] = changed(price.val, v.val)
                    || changed(price.val, right.val)
                    || changed(cash.val, b.val)
                    || changed(cash.val, floor.val);
                price.d[lane] = right.d[0];
                cash.d[lane] = floor.d[0];
            }
            let differs = |a: &VwapJet, b: &VwapJet| {
                (a.d[lane] - b.d[0]).abs()
                    > 1e-10 * (1.0 + a.val.abs() + a.d[lane].abs().max(b.d[0].abs()))
            };
            unavailable[lane] |= (price.val - v.val).abs() > 1e-10 * (1.0 + price.val.abs())
                || differs(&price, &v)
                || differs(&cash, &b);
        }
    }
    for (lane, &parameter) in request.parameters.iter().enumerate() {
        let status = parameter_status(problem, prepared, &floors, parameter)?;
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
